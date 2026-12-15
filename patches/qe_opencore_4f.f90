! Copyright (C) 2026 Quantum ESPRESSO GPU Acceleration & Magnetic DFPT Extensions
!
! Spherical Open-Core 4f Implementation inside Quantum ESPRESSO (pw.x):
!   1. opencore_4f_modify_upf(): freezes spherical 4f core density rho_4f^sph(r) into
!      upf(nt)%rho_atc (NLCC) + adds exact radial Hartree screening V_H[rho_4f](r) to
!      upf(nt)%vloc + reduces zv(nt) & upf(nt)%zp by n_4f + removes n_4f*|chi_4f|^2 from rho_at.
!   2. opencore_4f_h_psi(): applies exact rank-14 SO(3)xSU(2)-invariant Pauli orthogonalization
!      shift +Delta * sum_{I in RE, m=-3..3, s=up/dn} |Phi_{I,4f,m,s}><Phi_{I,4f,m,s}| on GPU.
!   3. opencore_4f_post_scf(): measures converged 4f valence leakage per RE site and exports
!      converged open-core V_eff(nr1,nr2,nr3,4) (Ry) + metadata JSON for Fourier-Bessel B_k^q /
!      B_ex^OC extraction & 14-orbital 4f^n multiplet CI (companion/qe_opencore_4f_ci.py).

MODULE qe_opencore_4f_mod
  USE, INTRINSIC :: ISO_C_BINDING
  USE kinds,            ONLY : DP
  USE constants,        ONLY : pi, tpi, fpi, e2
  USE io_global,        ONLY : stdout, ionode
  USE ions_base,        ONLY : nat, ntyp => nsp, ityp, tau, zv, atm
  USE cell_base,        ONLY : omega, tpiba, alat, at, bg
  USE uspp,             ONLY : nlcc_any
  USE uspp_param,       ONLY : upf
  USE gvect,            ONLY : ngm, g, mill, eigts1, eigts2, eigts3, ecutrho
  USE gvecw,            ONLY : ecutwfc
  USE fft_base,         ONLY : dfftp
  USE klist,            ONLY : nks, xk, wk, ngk, igk_k
  USE wvfct,            ONLY : npwx, nbnd, wg, current_k
  USE noncollin_module, ONLY : noncolin, npol, domag
  USE scf,              ONLY : vltot, v, rho
  USE ener,             ONLY : etot
  USE wavefunctions,    ONLY : evc
  USE io_files,         ONLY : iunwfc, nwordwfc
  USE buffers,          ONLY : get_buffer
  USE qe_gpu_accel_mod
  USE qe_gpu_wrappers
#if defined(__CUDA)
  USE cublas
#endif
  IMPLICIT NONE
  PRIVATE
  SAVE

  PUBLIC :: opencore_4f_modify_upf, opencore_4f_h_psi, opencore_4f_post_scf, opencore_4f_clean, &
            opencore_4f_get_p4f_dev

  INTEGER, PARAMETER :: NQ_TAB = 2000
  LOGICAL :: oc_active = .FALSE.
  LOGICAL :: oc_upf_done = .FALSE.
  INTEGER :: n_re_atoms = 0
  INTEGER :: n_4f_proj = 0
  INTEGER, ALLOCATABLE :: re_atom_idx(:)      ! (n_re_atoms) 1..nat
  REAL(DP) :: qmax_tab = 30.0_DP
  REAL(DP) :: dq_tab = 0.015_DP
  REAL(DP), ALLOCATABLE :: f4f_tab(:,:)       ! (0:NQ_TAB, ntyp) radial FT table (without 1/sqrt(omega))

  ! Saved radial 4f orbitals per species for JSON export to Fourier-Bessel CI
  INTEGER, ALLOCATABLE :: r4f_mesh(:)         ! (ntyp)
  REAL(DP), ALLOCATABLE :: r4f_grid(:,:)      ! (max_mesh, ntyp)
  REAL(DP), ALLOCATABLE :: chi4f_rad(:,:)     ! (max_mesh, ntyp) normalized int chi^2 dr = 1

  ! Cached GPU k-point projector matrix P4f(npwx, n_4f_proj)
  INTEGER :: cached_ik = -1
  INTEGER :: cached_npw = -1
  INTEGER :: cached_npwx = -1
  COMPLEX(DP), ALLOCATABLE, TARGET :: P4f(:,:)
  COMPLEX(DP), ALLOCATABLE :: ov_buf(:,:)

CONTAINS

  PURE REAL(DP) FUNCTION sph_j3( x )
    REAL(DP), INTENT(IN) :: x
    REAL(DP) :: x2, x3
    IF ( ABS(x) < 0.05_DP ) THEN
       x2 = x * x
       x3 = x2 * x
       sph_j3 = x3 * (1.0_DP/105.0_DP - x2/1890.0_DP + (x2*x2)/83160.0_DP)
    ELSE
       x2 = x * x
       sph_j3 = ((15.0_DP/(x2*x) - 6.0_DP/x)*SIN(x) - (15.0_DP/x2 - 1.0_DP)*COS(x)) / x
    END IF
  END FUNCTION sph_j3

  ! -------------------------------------------------------------------------
  ! 1. Modify UPF structures in-place BEFORE init_vloc / set_rhoc / setup nelec
  ! -------------------------------------------------------------------------
  SUBROUTINE opencore_4f_modify_upf()
    INTEGER :: nt, iw, ir, msh_nt, iq, max_msh, na, n_f_ch
    REAL(DP) :: n4f, norm2, dr, w_ch, w_sum, qval, acc, r_i, r_ip1, p_i, p_ip1
    REAL(DP), ALLOCATABLE :: chi2(:), chi_eff(:), q_cum(:), w_cum(:), vh_4f(:), rho_4f(:)

    CALL qe_accel_init_env()
    IF ( oc_upf_done ) RETURN
    IF ( .NOT. qe_opencore_4f_enabled ) RETURN

    ! Check if any species has opencore_n4f(nt) > 0
    oc_active = .FALSE.
    DO nt = 1, ntyp
       IF ( nt <= SIZE(qe_opencore_n4f) ) THEN
          IF ( qe_opencore_n4f(nt) > 1.0E-6_DP ) oc_active = .TRUE.
       END IF
    END DO
    IF ( .NOT. oc_active ) RETURN

    oc_upf_done = .TRUE.
    max_msh = 0
    DO nt = 1, ntyp
       max_msh = MAX(max_msh, upf(nt)%mesh)
    END DO
    ALLOCATE( f4f_tab(0:NQ_TAB, ntyp) )
    ALLOCATE( r4f_mesh(ntyp), r4f_grid(max_msh, ntyp), chi4f_rad(max_msh, ntyp) )
    f4f_tab = 0.0_DP
    r4f_mesh = 0
    r4f_grid = 0.0_DP
    chi4f_rad = 0.0_DP
    qmax_tab = 35.0_DP
    dq_tab = qmax_tab / DBLE(NQ_TAB)

    ! Count rare-earth atoms
    n_re_atoms = 0
    DO na = 1, nat
       nt = ityp(na)
       IF ( nt <= SIZE(qe_opencore_n4f) ) THEN
          IF ( qe_opencore_n4f(nt) > 1.0E-6_DP ) n_re_atoms = n_re_atoms + 1
       END IF
    END DO
    ALLOCATE( re_atom_idx(MAX(n_re_atoms, 1)) )
    n_re_atoms = 0
    DO na = 1, nat
       nt = ityp(na)
       IF ( nt <= SIZE(qe_opencore_n4f) ) THEN
          IF ( qe_opencore_n4f(nt) > 1.0E-6_DP ) THEN
             n_re_atoms = n_re_atoms + 1
             re_atom_idx(n_re_atoms) = na
          END IF
       END IF
    END DO
    n_4f_proj = 7 * n_re_atoms

    WRITE(stdout, '(/,5X,"========================================================================")')
    WRITE(stdout, '(5X,"  QE SPHERICAL OPEN-CORE 4f ACTIVE (Delta_Pauli =",F7.3," Ry)")') qe_opencore_shift_ry

    DO nt = 1, ntyp
       IF ( nt > SIZE(qe_opencore_n4f) ) CYCLE
       n4f = qe_opencore_n4f(nt)
       IF ( n4f <= 1.0E-6_DP ) CYCLE

       msh_nt = upf(nt)%mesh
       ALLOCATE( chi2(msh_nt), chi_eff(msh_nt), q_cum(msh_nt), w_cum(msh_nt), vh_4f(msh_nt), rho_4f(msh_nt) )

       ! Extract all l=3 (4f) atomic wavefunctions from PP_PSWFC and form j-averaged spherical |chi_4f|^2
       chi2 = 0.0_DP
       w_sum = 0.0_DP
       n_f_ch = 0
       DO iw = 1, upf(nt)%nwfc
          IF ( upf(nt)%lchi(iw) == 3 ) THEN
             n_f_ch = n_f_ch + 1
             w_ch = MAX(upf(nt)%oc(iw), 1.0_DP)
             chi2(:) = chi2(:) + w_ch * (upf(nt)%chi(1:msh_nt, iw)**2)
             w_sum = w_sum + w_ch
          END IF
       END DO
       IF ( n_f_ch == 0 ) CALL errore('opencore_4f_modify_upf', 'No l=3 (4f) PP_PSWFC found in UPF!', nt)
       chi2(:) = chi2(:) / w_sum

       ! Exact trapezoidal normalization on UPF r-grid: int_0^inf chi2(r) dr = 1
       norm2 = 0.0_DP
       DO ir = 1, msh_nt - 1
          dr = upf(nt)%r(ir+1) - upf(nt)%r(ir)
          norm2 = norm2 + 0.5_DP * (chi2(ir) + chi2(ir+1)) * dr
       END DO
       chi2(:) = chi2(:) / norm2
       chi_eff(:) = SQRT(MAX(chi2(:), 0.0_DP))

       ! Save radial 4f grid & normalized chi_4f(r) = r * R_4f(r) for export
       r4f_mesh(nt) = msh_nt
       r4f_grid(1:msh_nt, nt) = upf(nt)%r(1:msh_nt)
       chi4f_rad(1:msh_nt, nt) = chi_eff(1:msh_nt)

       ! 1. Exact spherical 4f density rho_4f^sph(r) = n4f * chi^2 / (4pi r^2) -> add to NLCC rho_atc
       DO ir = 1, msh_nt
          r_i = upf(nt)%r(ir)
          IF ( r_i > 1.0E-8_DP ) THEN
             rho_4f(ir) = n4f * chi2(ir) / (fpi * r_i * r_i)
          ELSE
             rho_4f(ir) = 0.0_DP
          END IF
       END DO
       IF ( .NOT. ALLOCATED(upf(nt)%rho_atc) ) THEN
          ALLOCATE( upf(nt)%rho_atc(msh_nt) )
          upf(nt)%rho_atc(:) = 0.0_DP
       END IF
       upf(nt)%rho_atc(1:msh_nt) = upf(nt)%rho_atc(1:msh_nt) + rho_4f(1:msh_nt)
       upf(nt)%nlcc = .TRUE.
       nlcc_any = .TRUE.

       ! 2. Exact radial Hartree potential V_H[rho_4f](r) in Rydberg:
       !    V_H(r) = 2 * ( (1/r) int_0^r p(r') dr' + int_r^inf p(r')/r' dr' ), p = n4f * chi^2
       q_cum(1) = 0.0_DP
       DO ir = 1, msh_nt - 1
          dr = upf(nt)%r(ir+1) - upf(nt)%r(ir)
          q_cum(ir+1) = q_cum(ir) + 0.5_DP * n4f * (chi2(ir) + chi2(ir+1)) * dr
       END DO
       w_cum(msh_nt) = 0.0_DP
       DO ir = msh_nt - 1, 1, -1
          r_i   = MAX(upf(nt)%r(ir),   1.0E-12_DP)
          r_ip1 = MAX(upf(nt)%r(ir+1), 1.0E-12_DP)
          dr = upf(nt)%r(ir+1) - upf(nt)%r(ir)
          p_i   = n4f * chi2(ir)   / r_i
          p_ip1 = n4f * chi2(ir+1) / r_ip1
          IF ( upf(nt)%r(ir) <= 1.0E-10_DP ) p_i = 0.0_DP
          w_cum(ir) = w_cum(ir+1) + 0.5_DP * (p_i + p_ip1) * dr
       END DO
       DO ir = 1, msh_nt
          r_i = upf(nt)%r(ir)
          IF ( r_i > 1.0E-10_DP ) THEN
             vh_4f(ir) = e2 * (q_cum(ir) / r_i + w_cum(ir))
          ELSE
             vh_4f(ir) = e2 * w_cum(ir)
          END IF
       END DO
       upf(nt)%vloc(1:msh_nt) = upf(nt)%vloc(1:msh_nt) + vh_4f(1:msh_nt)

       ! 3. Decrement valence charge Z_val -> Z_val - n4f and strip 4f from starting atomic rho_at
       upf(nt)%zp = upf(nt)%zp - n4f
       zv(nt) = upf(nt)%zp
       IF ( ALLOCATED(upf(nt)%rho_at) ) THEN
          upf(nt)%rho_at(1:msh_nt) = MAX(upf(nt)%rho_at(1:msh_nt) - n4f * chi2(1:msh_nt), 0.0_DP)
          norm2 = 0.0_DP
          DO ir = 1, msh_nt - 1
             dr = upf(nt)%r(ir+1) - upf(nt)%r(ir)
             norm2 = norm2 + 0.5_DP * (upf(nt)%rho_at(ir) + upf(nt)%rho_at(ir+1)) * dr
          END DO
          IF ( norm2 > 1.0E-8_DP ) upf(nt)%rho_at(1:msh_nt) = upf(nt)%rho_at(1:msh_nt) * (upf(nt)%zp / norm2)
       END IF

       ! 4. Zero out l=3 occupations in UPF atomic wavefunctions so starting atomic wfc doesn't seed 4f bands
       DO iw = 1, upf(nt)%nwfc
          IF ( upf(nt)%lchi(iw) == 3 ) upf(nt)%oc(iw) = 0.0_DP
       END DO

       ! 5. Precompute 1D radial Fourier transform table f4f(q) = 4pi * int r * chi_4f(r) * j_3(q*r) dr
       DO iq = 0, NQ_TAB
          qval = DBLE(iq) * dq_tab
          acc = 0.0_DP
          DO ir = 1, msh_nt - 1
             r_i   = upf(nt)%r(ir)
             r_ip1 = upf(nt)%r(ir+1)
             dr = r_ip1 - r_i
             p_i   = r_i   * chi_eff(ir)   * sph_j3(qval * r_i)
             p_ip1 = r_ip1 * chi_eff(ir+1) * sph_j3(qval * r_ip1)
             acc = acc + 0.5_DP * (p_i + p_ip1) * dr
          END DO
          f4f_tab(iq, nt) = fpi * acc
       END DO

       WRITE(stdout, '(5X,"  Species ",A3,": froze n_4f =",F6.2," -> Z_val_new =",F7.2,"  r_end*vloc_new =",F10.4)') &
             TRIM(atm(nt)), n4f, zv(nt), upf(nt)%r(msh_nt) * upf(nt)%vloc(msh_nt)
       DEALLOCATE( chi2, chi_eff, q_cum, w_cum, vh_4f, rho_4f )
    END DO
    WRITE(stdout, '(5X,"  Total RE sites =",I3,"  (rank-",I0," spatial / rank-",I0," spin-orbital Pauli shift)")') &
          n_re_atoms, n_4f_proj, 2 * n_4f_proj
    WRITE(stdout, '(5X,"========================================================================",/)')
  END SUBROUTINE opencore_4f_modify_upf

  ! -------------------------------------------------------------------------
  ! Build P4f(npwx, n_4f_proj) on GPU for current k-point ik
  ! -------------------------------------------------------------------------
  SUBROUTINE ensure_p4f_k( ik, npw )
    INTEGER, INTENT(IN) :: ik, npw
    INTEGER :: ig, iv, i_re, na, nt, m, lm, col, iq
    REAL(DP) :: q1, q2, q3, qg_val, u, fq, arg, nrm2, inv_sq_om
    REAL(DP), ALLOCATABLE :: gk(:,:), qg(:), ylm(:,:)
    COMPLEX(DP) :: sk, pref_l3

    IF ( cached_ik == ik .AND. cached_npw == npw .AND. cached_npwx == npwx .AND. ALLOCATED(P4f) ) RETURN

    IF ( ALLOCATED(P4f) ) THEN
       IF ( SIZE(P4f, 1) /= npwx .OR. SIZE(P4f, 2) /= n_4f_proj ) THEN
          !$acc exit data delete(P4f)
          DEALLOCATE( P4f )
       END IF
    END IF
    IF ( .NOT. ALLOCATED(P4f) ) THEN
       ALLOCATE( P4f(npwx, n_4f_proj) )
       !$acc enter data create(P4f)
    END IF

    ALLOCATE( gk(3, npw), qg(npw), ylm(npw, 16) )
    q1 = xk(1, ik); q2 = xk(2, ik); q3 = xk(3, ik)
    DO ig = 1, npw
       iv = igk_k(ig, ik)
       gk(1, ig) = q1 + g(1, iv)
       gk(2, ig) = q2 + g(2, iv)
       gk(3, ig) = q3 + g(3, iv)
       qg(ig) = gk(1, ig)**2 + gk(2, ig)**2 + gk(3, ig)**2
    END DO
    CALL ylmr2( 16, npw, gk, qg, ylm )

    P4f(:, :) = (0.0_DP, 0.0_DP)
    pref_l3 = (0.0_DP, 1.0_DP)  ! (-i)^3 = +i
    inv_sq_om = 1.0_DP / SQRT(omega)

    DO i_re = 1, n_re_atoms
       na = re_atom_idx(i_re)
       nt = ityp(na)
       arg = (q1*tau(1, na) + q2*tau(2, na) + q3*tau(3, na)) * tpi
       DO ig = 1, npw
          iv = igk_k(ig, ik)
          qg_val = SQRT(qg(ig)) * tpiba
          IF ( qg_val < qmax_tab ) THEN
             u = qg_val / dq_tab
             iq = MIN(INT(u), NQ_TAB - 1)
             u = u - DBLE(iq)
             fq = ((1.0_DP - u) * f4f_tab(iq, nt) + u * f4f_tab(iq + 1, nt)) * inv_sq_om
          ELSE
             fq = 0.0_DP
          END IF
          sk = eigts1(mill(1, iv), na) * eigts2(mill(2, iv), na) * eigts3(mill(3, iv), na) * &
               CMPLX(COS(arg), -SIN(arg), KIND=DP)
          DO m = 1, 7
             lm = 9 + m  ! l=3 spherical harmonics are indices 10..16 in QE ylmr2
             col = (i_re - 1) * 7 + m
             P4f(ig, col) = pref_l3 * fq * ylm(ig, lm) * sk
          END DO
       END DO
       ! Normalize each column on PW sphere (exact unit projection)
       DO m = 1, 7
          col = (i_re - 1) * 7 + m
          nrm2 = SUM(DBLE(P4f(1:npw, col))**2 + AIMAG(P4f(1:npw, col))**2)
          IF ( nrm2 > 1.0E-12_DP ) P4f(1:npw, col) = P4f(1:npw, col) / SQRT(nrm2)
       END DO
    END DO

    !$acc update device(P4f)
    cached_ik = ik
    cached_npw = npw
    cached_npwx = npwx
    DEALLOCATE( gk, qg, ylm )
  END SUBROUTINE ensure_p4f_k

  ! -------------------------------------------------------------------------
  ! 2. GPU Rank-14 SO(3)xSU(2)-Invariant Pauli Shift Projector inside h_psi_
  !    hpsi += Delta * P4f * (P4f^H * psi)
  ! -------------------------------------------------------------------------
  SUBROUTINE opencore_4f_h_psi( lda, n, m, psi, hpsi )
    INTEGER, INTENT(IN) :: lda, n, m
    COMPLEX(DP), INTENT(IN)    :: psi(lda*npol, m)
    COMPLEX(DP), INTENT(INOUT) :: hpsi(lda*npol, m)
    COMPLEX(DP) :: alpha_c, one_c, zero_c
    INTEGER :: ncols

    IF ( .NOT. oc_active .OR. n_4f_proj <= 0 .OR. qe_opencore_shift_ry <= 0.0_DP ) RETURN

    CALL ensure_p4f_k( current_k, n )
    ncols = npol * m
    IF ( ALLOCATED(ov_buf) ) THEN
       IF ( SIZE(ov_buf, 1) < n_4f_proj .OR. SIZE(ov_buf, 2) < ncols ) THEN
          !$acc exit data delete(ov_buf)
          DEALLOCATE( ov_buf )
       END IF
    END IF
    IF ( .NOT. ALLOCATED(ov_buf) ) THEN
       ALLOCATE( ov_buf(n_4f_proj, MAX(ncols, 64)) )
       !$acc enter data create(ov_buf)
    END IF

    alpha_c = CMPLX(qe_opencore_shift_ry, 0.0_DP, KIND=DP)
    one_c   = (1.0_DP, 0.0_DP)
    zero_c  = (0.0_DP, 0.0_DP)

    !$acc host_data use_device(P4f, psi, hpsi, ov_buf)
    CALL ZGEMM( 'C', 'N', n_4f_proj, ncols, n, one_c, P4f, npwx, psi, lda, zero_c, ov_buf, n_4f_proj )
    CALL ZGEMM( 'N', 'N', n, ncols, n_4f_proj, alpha_c, P4f, npwx, ov_buf, n_4f_proj, one_c, hpsi, lda )
    !$acc end host_data
  END SUBROUTINE opencore_4f_h_psi

  ! -------------------------------------------------------------------------
  ! Expose GPU device pointer to P4f(npwx, n_4f_proj) for collinear predictor
  ! -------------------------------------------------------------------------
  SUBROUTINE opencore_4f_get_p4f_dev( ik, npw, n_proj_out, shift_ry_out, p4f_cptr_out )
    INTEGER, INTENT(IN) :: ik, npw
    INTEGER, INTENT(OUT) :: n_proj_out
    REAL(DP), INTENT(OUT) :: shift_ry_out
    TYPE(C_PTR), INTENT(OUT) :: p4f_cptr_out

    n_proj_out = 0
    shift_ry_out = 0.0_DP
    p4f_cptr_out = C_NULL_PTR
    IF ( .NOT. oc_active .OR. n_4f_proj <= 0 .OR. qe_opencore_shift_ry <= 0.0_DP ) RETURN
    CALL ensure_p4f_k( ik, npw )
    n_proj_out = n_4f_proj
    shift_ry_out = qe_opencore_shift_ry
    !$acc host_data use_device(P4f)
    p4f_cptr_out = C_LOC(P4f(1, 1))
    !$acc end host_data
  END SUBROUTINE opencore_4f_get_p4f_dev

  ! -------------------------------------------------------------------------
  ! 3. Post-SCF: Measure 4f Valence Leakage + Export V_eff(nr1,nr2,nr3,4) & JSON
  ! -------------------------------------------------------------------------
  SUBROUTINE opencore_4f_post_scf()
    INTEGER :: ik, npw, i_re, na, nt, m, s, ib, col, ok_out, i, j, k, ir, iu, nr1, nr2, nr3, nr1x, nr2x, msh
    REAL(DP), ALLOCATABLE :: leak(:), v_pack(:,:,:,:)
    REAL(DP) :: m0(3)
    COMPLEX(DP), ALLOCATABLE :: ov_k(:,:)
    REAL(DP) :: dV, frac(3), cart(3), r_val, R4f_val
    CHARACTER(LEN=512) :: bin_path, meta_path, mkcmd
    COMPLEX(DP), PARAMETER :: ONE = (1.0_DP, 0.0_DP), ZERO = (0.0_DP, 0.0_DP)

    IF ( .NOT. oc_active .OR. n_4f_proj <= 0 ) RETURN

    ! 1. Measure exact valence 4f leakage per RE site
    ALLOCATE( leak(n_re_atoms), ov_k(n_4f_proj, npol*nbnd) )
    leak = 0.0_DP
    !$acc data create(ov_k)
    DO ik = 1, nks
       npw = ngk(ik)
       CALL ensure_p4f_k( ik, npw )
       ok_out = 0
       IF ( nks > 1 ) THEN
          IF ( qe_evc_cache_has( INT(ik, C_INT) ) == 1 ) CALL qe_call_evc_cache_get( ik, evc, ok_out )
          IF ( ok_out == 0 ) THEN
             CALL get_buffer( evc, nwordwfc, iunwfc, ik )
             !$acc update device(evc)
          END IF
       END IF
       !$acc host_data use_device(P4f, evc, ov_k)
       CALL ZGEMM( 'C', 'N', n_4f_proj, npol*nbnd, npw, ONE, P4f, npwx, evc, npwx, ZERO, ov_k, n_4f_proj )
       !$acc end host_data
       !$acc update self(ov_k)
       DO ib = 1, nbnd
          IF ( wg(ib, ik) <= 1.0E-16_DP ) CYCLE
          DO i_re = 1, n_re_atoms
             DO s = 1, npol
                DO m = 1, 7
                   col = (i_re - 1) * 7 + m
                   leak(i_re) = leak(i_re) + wg(ib, ik) * ( &
                        DBLE(ov_k(col, (ib-1)*npol + s))**2 + AIMAG(ov_k(col, (ib-1)*npol + s))**2 )
                END DO
             END DO
          END DO
       END DO
    END DO
    !$acc end data
    DEALLOCATE( ov_k )

    WRITE(stdout, '(/,5X,"[OPEN-CORE 4f] Converged valence 4f leakage per RE site:")')
    DO i_re = 1, n_re_atoms
       na = re_atom_idx(i_re)
       WRITE(stdout, '(5X,"    atom ",I3," (",A3,"):  n_4f_leak =",F10.6," e-")') &
             na, TRIM(atm(ityp(na))), leak(i_re)
    END DO
    FLUSH(stdout)

    ! 2. Export dense-grid V_eff(nr1,nr2,nr3,4) in Ry + metadata JSON if opencore_export_dir is set
    IF ( ionode .AND. LEN_TRIM(qe_opencore_export_dir) > 0 ) THEN
       mkcmd = 'mkdir -p ' // TRIM(qe_opencore_export_dir)
       CALL EXECUTE_COMMAND_LINE( TRIM(mkcmd) )

       nr1 = dfftp%nr1; nr2 = dfftp%nr2; nr3 = dfftp%nr3
       nr1x = dfftp%nr1x; nr2x = dfftp%nr2x
       ALLOCATE( v_pack(nr1, nr2, nr3, 4) )
       DO k = 1, nr3
          DO j = 1, nr2
             DO i = 1, nr1
                ir = i + (j - 1) * nr1x + (k - 1) * nr1x * nr2x
                v_pack(i, j, k, 1) = vltot(ir) + v%of_r(ir, 1)
                IF ( domag ) THEN
                   v_pack(i, j, k, 2) = v%of_r(ir, 2)
                   v_pack(i, j, k, 3) = v%of_r(ir, 3)
                   v_pack(i, j, k, 4) = v%of_r(ir, 4)
                ELSE
                   v_pack(i, j, k, 2:4) = 0.0_DP
                END IF
             END DO
          END DO
       END DO

       bin_path = TRIM(qe_opencore_export_dir) // '/veff_ry.bin'
       OPEN( NEWUNIT=iu, FILE=TRIM(bin_path), ACCESS='STREAM', FORM='UNFORMATTED', STATUS='REPLACE', ACTION='WRITE' )
       WRITE(iu) v_pack
       CLOSE(iu)
       DEALLOCATE( v_pack )

       dV = omega / DBLE(nr1 * nr2 * nr3)
       m0(1) = SUM(rho%of_r(:, 2)) * dV
       m0(2) = SUM(rho%of_r(:, 3)) * dV
       m0(3) = SUM(rho%of_r(:, 4)) * dV

       meta_path = TRIM(qe_opencore_export_dir) // '/opencore_meta.json'
       OPEN( NEWUNIT=iu, FILE=TRIM(meta_path), STATUS='REPLACE', ACTION='WRITE' )
       WRITE(iu, '(A)') '{'
       WRITE(iu, '(A)') '  "veff_file": "veff_ry.bin",'
       WRITE(iu, '(A,I0,A,I0,A,I0,A)') '  "nr1": ', nr1, ', "nr2": ', nr2, ', "nr3": ', nr3, ','
       WRITE(iu, '(A,F18.10,A)') '  "omega_bohr3": ', omega, ','
       WRITE(iu, '(A,F12.4,A,F12.4,A)') '  "ecutwfc_ry": ', ecutwfc, ', "ecutrho_ry": ', ecutrho, ','
       WRITE(iu, '(A,F18.10,A)') '  "total_energy_ry": ', etot, ','
       WRITE(iu, '(A,F14.8,A,F14.8,A,F14.8,A)') '  "total_mag_muB": [', m0(1), ', ', m0(2), ', ', m0(3), '],'
       WRITE(iu, '(A,F10.4,A)') '  "pauli_shift_ry": ', qe_opencore_shift_ry, ','
       ! Cell rows in bohr: QE at(:, 1..3) are column vectors in alat units -> row i = at(:, i) * alat
       WRITE(iu, '(A)') '  "cell_bohr": ['
       WRITE(iu, '(A,F18.12,A,F18.12,A,F18.12,A)') '    [', at(1,1)*alat, ', ', at(2,1)*alat, ', ', at(3,1)*alat, '],'
       WRITE(iu, '(A,F18.12,A,F18.12,A,F18.12,A)') '    [', at(1,2)*alat, ', ', at(2,2)*alat, ', ', at(3,2)*alat, '],'
       WRITE(iu, '(A,F18.12,A,F18.12,A,F18.12,A)') '    [', at(1,3)*alat, ', ', at(2,3)*alat, ', ', at(3,3)*alat, ']'
       WRITE(iu, '(A)') '  ],'
       WRITE(iu, '(A)') '  "re_sites": ['
       DO i_re = 1, n_re_atoms
          na = re_atom_idx(i_re)
          nt = ityp(na)
          ! tau(:, na) is in alat Cartesian; fractional = bg^T * tau
          frac(1) = bg(1,1)*tau(1,na) + bg(2,1)*tau(2,na) + bg(3,1)*tau(3,na)
          frac(2) = bg(1,2)*tau(1,na) + bg(2,2)*tau(2,na) + bg(3,2)*tau(3,na)
          frac(3) = bg(1,3)*tau(1,na) + bg(2,3)*tau(2,na) + bg(3,3)*tau(3,na)
          cart = tau(:, na) * alat
          WRITE(iu, '(A,I0,A,A,A,A,A,F8.4,A,F12.8,A,3(F16.10,A))') &
               '    {"site": ', na, ', "label": "', TRIM(atm(nt)), '", "species": "', TRIM(atm(nt)), &
               '", "n_4f": ', qe_opencore_n4f(nt), ', "leak_e": ', leak(i_re), ', "frac": [', &
               frac(1), ', ', frac(2), ', ', frac(3), ']'
          IF ( i_re < n_re_atoms ) THEN
             WRITE(iu, '(A)') '    },'
          ELSE
             WRITE(iu, '(A)') '    }'
          END IF
       END DO
       WRITE(iu, '(A)') '  ],'
       WRITE(iu, '(A)') '  "radial_4f": {'
       ! Write radial grid r_bohr and R_4f(r) = chi_4f(r)/r for each RE species
       col = 0
       DO nt = 1, ntyp
          IF ( r4f_mesh(nt) > 0 ) col = col + 1
       END DO
       i = 0
       DO nt = 1, ntyp
          msh = r4f_mesh(nt)
          IF ( msh <= 0 ) CYCLE
          i = i + 1
          WRITE(iu, '(A,A,A)') '    "', TRIM(atm(nt)), '": {'
          WRITE(iu, '(A)', ADVANCE='NO') '      "r_bohr": ['
          DO ir = 1, msh
             IF ( ir < msh ) THEN
                WRITE(iu, '(ES16.8,A)', ADVANCE='NO') r4f_grid(ir, nt), ','
             ELSE
                WRITE(iu, '(ES16.8,A)') r4f_grid(ir, nt), '],'
             END IF
          END DO
          WRITE(iu, '(A)', ADVANCE='NO') '      "R_4f": ['
          DO ir = 1, msh
             r_val = r4f_grid(ir, nt)
             IF ( r_val > 1.0E-10_DP ) THEN
                R4f_val = chi4f_rad(ir, nt) / r_val
             ELSE
                R4f_val = 0.0_DP
             END IF
             IF ( ir < msh ) THEN
                WRITE(iu, '(ES16.8,A)', ADVANCE='NO') R4f_val, ','
             ELSE
                WRITE(iu, '(ES16.8,A)') R4f_val, ']'
             END IF
          END DO
          IF ( i < col ) THEN
             WRITE(iu, '(A)') '    },'
          ELSE
             WRITE(iu, '(A)') '    }'
          END IF
       END DO
       WRITE(iu, '(A)') '  }'
       WRITE(iu, '(A)') '}'
       CLOSE(iu)
       WRITE(stdout, '(5X,"[OPEN-CORE 4f] Exported V_eff + metadata -> ",A)') TRIM(meta_path)
       FLUSH(stdout)
    END IF

    DEALLOCATE( leak )
  END SUBROUTINE opencore_4f_post_scf

  SUBROUTINE opencore_4f_clean()
    IF ( ALLOCATED(P4f) ) THEN
       !$acc exit data delete(P4f)
       DEALLOCATE( P4f )
    END IF
    IF ( ALLOCATED(ov_buf) ) THEN
       !$acc exit data delete(ov_buf)
       DEALLOCATE( ov_buf )
    END IF
    IF ( ALLOCATED(f4f_tab) ) DEALLOCATE( f4f_tab )
    IF ( ALLOCATED(re_atom_idx) ) DEALLOCATE( re_atom_idx )
    IF ( ALLOCATED(r4f_mesh) ) DEALLOCATE( r4f_mesh, r4f_grid, chi4f_rad )
    oc_active = .FALSE.
    oc_upf_done = .FALSE.
    cached_ik = -1
  END SUBROUTINE opencore_4f_clean

END MODULE qe_opencore_4f_mod
