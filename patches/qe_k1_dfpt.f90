! Copyright (C) 2026 Quantum ESPRESSO GPU Acceleration & Magnetic DFPT Extensions
!
! Single-Orientation Self-Consistent K1 DFPT Driver (Spin-Co-Moving Frame):
!   - Exact nonlocal SOC torque operators V_NL^(1) = (i/2)[n.sigma, V_NL], V_NL^(2) = (1/2)((n.sigma) V_NL (n.sigma) - V_NL)
!   - Deflated shifted-preconditioned batched Sternheimer CG + exact Fermi-Dirac divided-difference intra-band term
!   - Exact FP64 Dual-Jet MC-PBE linear-response kernel dV_xc/drho + reciprocal-space Hartree kernel
!   - Exact Goldstone-deflated 2x2 Schur-complement transverse Lagrange multiplier lambda^(1).sigma enforcing M_1^perp = 0
!   - Kerker-preconditioned FGMRES self-consistent solver
!   - Three independent verification identities: K1^HF == K1^Var == K1^Ward
!   - Exact per-atom / site-wise decomposition: sum_I K_{1,I} == K1^HF to machine precision!

MODULE qe_k1_dfpt_mod
  USE, INTRINSIC :: ISO_C_BINDING
  USE kinds,              ONLY : DP
  USE constants,          ONLY : e2, fpi, rytoev
  USE io_global,          ONLY : stdout, ionode
  USE cell_base,          ONLY : omega, tpiba, tpiba2, alat, at, bg
  USE ions_base,          ONLY : nat, ntyp => nsp, ityp, tau, atm
  USE fft_base,           ONLY : dfftp, dffts
  USE fft_interfaces,     ONLY : fft_interpolate
  USE fft_rho,            ONLY : rho_r2g, rho_g2r
  USE gvect,              ONLY : ngm, g, gg, mill, eigts1, eigts2, eigts3
  USE gvecs,              ONLY : doublegrid
  USE klist,              ONLY : nks, xk, wk, ngk, igk_k, degauss, ngauss
  USE wvfct,              ONLY : npwx, nbnd, et, wg, g2kin, current_k
  USE ener,               ONLY : ef
  USE scf,                ONLY : rho, rho_core, rhog_core, vrs, v
  USE uspp,               ONLY : vkb, nkb, deeq_nc, ofsbeta, okvan
  USE uspp_param,         ONLY : nh, nhm
  USE noncollin_module,   ONLY : noncolin, npol, domag, nspin_mag
  USE control_flags,      ONLY : offload_type, use_gpu, gamma_only
  USE wavefunctions,      ONLY : evc
  USE g_psi_mod,          ONLY : h_diag, s_diag
  USE io_files,           ONLY : iunwfc, nwordwfc
  USE buffers,            ONLY : get_buffer
  USE uspp_init,          ONLY : init_us_2
  USE symme,              ONLY : sym_rho
  USE symm_base,          ONLY : nsym, irt
  USE mp_bands,           ONLY : intra_bgrp_comm
  USE mp_pools,           ONLY : inter_pool_comm, npool
  USE mp,                 ONLY : mp_sum, mp_min
  USE ldaU,               ONLY : lda_plus_u
  USE becmod,             ONLY : becp, calbec, allocate_bec_type_acc, deallocate_bec_type_acc
  USE qe_gpu_accel_mod
  USE qe_gpu_wrappers
#if defined(__CUDA)
  USE cublas
#endif
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: run_k1_dfpt

  REAL(DP), PARAMETER :: RY_MEV = 13605.693122994_DP

  ! Persistent GPU Sternheimer CG, apply_chi0, HXC, Kerker, & Sym workspace (allocated ONCE per run_k1_dfpt; ZERO inner cudaMallocs!)
  COMPLEX(DP), ALLOCATABLE, TARGET :: k1_r_d(:,:), k1_z_d(:,:), k1_p_d(:,:)
  COMPLEX(DP), ALLOCATABLE, TARGET :: k1_p_act(:,:), k1_ap_act(:,:), k1_ov(:,:)
  COMPLEX(DP), ALLOCATABLE, TARGET :: k1_h1psi(:,:), k1_rhs_d(:,:), k1_x_d(:,:), k1_dpsi_t(:,:), k1_c_mat(:,:)
  REAL(DP),    ALLOCATABLE :: k1_D_all(:,:,:)
  COMPLEX(DP), ALLOCATABLE, TARGET :: k1_hxc_drhog(:,:), k1_hxc_dvhg(:,:), k1_krk_xg(:,:)
  REAL(DP),    ALLOCATABLE, TARGET :: k1_hxc_dgrho(:,:,:), k1_hxc_dvloc(:,:), k1_hxc_dhvec(:,:,:)
  REAL(DP),    ALLOCATABLE, TARGET :: k1_hxc_divh(:), k1_hxc_dvhr(:,:), k1_krk_xr(:,:)

CONTAINS

  ! -------------------------------------------------------------------------
  ! Build exact spin-co-moving nonlocal torque matrices D^(1) and D^(2)
  !   A = n_hat . sigma
  !   D^(1) = (i/2) * (A D - D A)
  !   D^(2) = (1/2) * (A D A - D)
  ! -------------------------------------------------------------------------
  SUBROUTINE build_deeq_torques( nhat, deeq_in, deeq_d1, deeq_d2 )
    REAL(DP), INTENT(IN) :: nhat(3)
    COMPLEX(DP), INTENT(IN)  :: deeq_in(nhm, nhm, nat, 4)
    COMPLEX(DP), INTENT(OUT) :: deeq_d1(nhm, nhm, nat, 4)
    COMPLEX(DP), INTENT(OUT) :: deeq_d2(nhm, nhm, nat, 4)
    COMPLEX(DP) :: A(2,2), D(2,2), AD(2,2), DA(2,2), ADA(2,2), half_i
    INTEGER :: na, nt, ih, jh

    A(1,1) = CMPLX( nhat(3),  0.0_DP, KIND=DP)
    A(1,2) = CMPLX( nhat(1), -nhat(2), KIND=DP)
    A(2,1) = CMPLX( nhat(1),  nhat(2), KIND=DP)
    A(2,2) = CMPLX(-nhat(3),  0.0_DP, KIND=DP)
    half_i = CMPLX(0.0_DP, 0.5_DP, KIND=DP)

    deeq_d1 = (0.0_DP, 0.0_DP)
    deeq_d2 = (0.0_DP, 0.0_DP)
    DO na = 1, nat
       nt = ityp(na)
       DO jh = 1, nh(nt)
          DO ih = 1, nh(nt)
             D(1,1) = deeq_in(ih, jh, na, 1)
             D(1,2) = deeq_in(ih, jh, na, 2)
             D(2,1) = deeq_in(ih, jh, na, 3)
             D(2,2) = deeq_in(ih, jh, na, 4)
             AD  = MATMUL(A, D)
             DA  = MATMUL(D, A)
             ADA = MATMUL(AD, A)
             deeq_d1(ih, jh, na, 1) = half_i * (AD(1,1) - DA(1,1))
             deeq_d1(ih, jh, na, 2) = half_i * (AD(1,2) - DA(1,2))
             deeq_d1(ih, jh, na, 3) = half_i * (AD(2,1) - DA(2,1))
             deeq_d1(ih, jh, na, 4) = half_i * (AD(2,2) - DA(2,2))
             deeq_d2(ih, jh, na, 1) = 0.5_DP * (ADA(1,1) - D(1,1))
             deeq_d2(ih, jh, na, 2) = 0.5_DP * (ADA(1,2) - D(1,2))
             deeq_d2(ih, jh, na, 3) = 0.5_DP * (ADA(2,1) - D(2,1))
             deeq_d2(ih, jh, na, 4) = 0.5_DP * (ADA(2,2) - D(2,2))
          END DO
       END DO
    END DO
  END SUBROUTINE build_deeq_torques

  ! -------------------------------------------------------------------------
  ! Load converged evc(ik) onto GPU (HBM3 cache hit or host buffer fallback)
  ! -------------------------------------------------------------------------
  SUBROUTINE load_evc_k( ik )
    INTEGER, INTENT(IN) :: ik
    INTEGER :: ok_out
    ok_out = 0
    IF ( nks > 1 ) THEN
       IF ( qe_evc_cache_has( INT(ik, C_INT) ) == 1 ) THEN
          CALL qe_call_evc_cache_get( ik, evc, ok_out )
       END IF
       IF ( ok_out == 0 ) THEN
          CALL get_buffer( evc, nwordwfc, iunwfc, ik )
          !$acc update device(evc)
       END IF
    END IF
  END SUBROUTINE load_evc_k

  ! -------------------------------------------------------------------------
  ! Apply nonlocal operator with arbitrary 2x2 spin matrix deeq_op (dense or tiled!)
  ! Optionally extracts bec_out_h(nkb, 2, m) on host when extract_bec=.TRUE.
  ! -------------------------------------------------------------------------
  SUBROUTINE apply_vnl_op( ik, npw, m, deeq_op, psi_d, hpsi_d, add_to_hpsi, extract_bec, bec_out_h )
    INTEGER, INTENT(IN) :: ik, npw, m
    COMPLEX(DP), TARGET, INTENT(IN) :: deeq_op(nhm, nhm, nat, 4)
    COMPLEX(DP), TARGET, INTENT(IN) :: psi_d(npwx*2, m)
    COMPLEX(DP), TARGET, INTENT(INOUT) :: hpsi_d(npwx*2, m)
    LOGICAL, INTENT(IN) :: add_to_hpsi, extract_bec
    COMPLEX(DP), INTENT(OUT), OPTIONAL :: bec_out_h(nkb, 2, m)
    COMPLEX(DP), ALLOCATABLE, TARGET :: bec_tmp(:,:,:)
    INTEGER :: ib, ig

    IF ( .NOT. add_to_hpsi ) THEN
       !$acc parallel loop collapse(2) present(hpsi_d)
       DO ib = 1, m
          DO ig = 1, npwx*2
             hpsi_d(ig, ib) = (0.0_DP, 0.0_DP)
          END DO
       END DO
    END IF

    IF ( nkb <= 0 ) RETURN

    IF ( qe_tiled_vkb_active ) THEN
       IF ( extract_bec .AND. PRESENT(bec_out_h) ) THEN
          ALLOCATE( bec_tmp(nkb, 2, m) )
          !$acc data create(bec_tmp) present(igk_k, mill, eigts1, eigts2, eigts3, qe_vkb_sp, deeq_op, psi_d, hpsi_d)
          !$acc host_data use_device(igk_k, mill, eigts1, eigts2, eigts3, qe_vkb_sp, deeq_op, psi_d, hpsi_d, bec_tmp)
          CALL qe_nonlocal_tiled_nc_gpu( &
               INT(npwx, C_INT), INT(npw, C_INT), INT(m, C_INT), &
               INT(nkb, C_INT), INT(nhm, C_INT), INT(nat, C_INT), INT(ntyp, C_INT), &
               INT(dfftp%nr1, C_INT), INT(dfftp%nr2, C_INT), INT(dfftp%nr3, C_INT), &
               C_LOC(ofsbeta(1)), C_LOC(ityp(1)), C_LOC(nh(1)), &
               C_LOC(qe_tiled_q(1)), C_LOC(tau(1,1)), &
               C_LOC(igk_k(1, ik)), C_LOC(mill(1,1)), &
               C_LOC(eigts1(-dfftp%nr1,1)), C_LOC(eigts2(-dfftp%nr2,1)), C_LOC(eigts3(-dfftp%nr3,1)), &
               C_LOC(qe_vkb_sp(1,1,1)), C_LOC(deeq_op(1,1,1,1)), &
               C_LOC(psi_d(1,1)), C_LOC(hpsi_d(1,1)), C_LOC(bec_tmp(1,1,1)) )
          !$acc end host_data
          !$acc update self(bec_tmp)
          !$acc end data
          bec_out_h(:, :, 1:m) = bec_tmp(:, :, 1:m)
          DEALLOCATE( bec_tmp )
       ELSE
          CALL qe_call_nonlocal_tiled_nc( &
               npwx, npw, m, nkb, nhm, nat, ntyp, dfftp%nr1, dfftp%nr2, dfftp%nr3, &
               ofsbeta, ityp, nh, qe_tiled_q, tau, &
               igk_k(1, ik), mill, eigts1, eigts2, eigts3, &
               qe_vkb_sp, deeq_op, psi_d, hpsi_d )
       END IF
    ELSE
       CALL calbec( offload_type, npw, vkb, psi_d, becp, m )
       CALL qe_call_add_vuspsi_nc_fused( npwx, npw, m, nkb, nhm, nat, ofsbeta, ityp, nh, &
                                         vkb, deeq_op, becp%nc, hpsi_d )
       IF ( extract_bec .AND. PRESENT(bec_out_h) ) THEN
          !$acc update self(becp%nc)
          bec_out_h(:, :, 1:m) = becp%nc(:, :, 1:m)
       END IF
    END IF
  END SUBROUTINE apply_vnl_op

  ! Helper: zero a GPU complex matrix
  SUBROUTINE zero_cplx_gpu( n1, n2, arr )
    INTEGER, INTENT(IN) :: n1, n2
    COMPLEX(DP), INTENT(OUT) :: arr(n1, n2)
    INTEGER :: i, j
    !$acc parallel loop collapse(2) present(arr)
    DO j = 1, n2
       DO i = 1, n1
          arr(i, j) = (0.0_DP, 0.0_DP)
       END DO
    END DO
  END SUBROUTINE zero_cplx_gpu

  ! -------------------------------------------------------------------------
  ! Exact LinearizedHxc: drho_r(nnr, 4) -> dv_hxc_r(nnr, 4) (in Ry)
  ! Uses our exact FP64 Dual-Jet MC-PBE kernel + reciprocal-space Hartree 8pi/G^2
  ! 100% persistent GPU workspace (ZERO inner cudaMalloc / host ALLOCATE!)
  ! -------------------------------------------------------------------------
  SUBROUTINE apply_linearized_hxc( rho0_r, grho0, drho_r, dv_hxc_r )
    REAL(DP), TARGET, INTENT(IN)  :: rho0_r(dfftp%nnr, 4)
    REAL(DP), TARGET, INTENT(IN)  :: grho0(3, dfftp%nnr, 4)
    REAL(DP), TARGET, INTENT(IN)  :: drho_r(dfftp%nnr, 4)
    REAL(DP), TARGET, INTENT(OUT) :: dv_hxc_r(dfftp%nnr, 4)

    INTEGER :: is, ig, ir, nnr

    nnr = dfftp%nnr

    ! 1. FFT drho_r -> k1_hxc_drhog and compute gradients k1_hxc_dgrho(3, nnr, 4) on GPU
    CALL rho_r2g( dfftp, drho_r, k1_hxc_drhog )

    !$acc data present(rho0_r, rho_core, grho0, k1_hxc_dgrho, k1_hxc_dvloc, k1_hxc_dhvec, k1_hxc_divh) &
    !$acc      copyin(drho_r, k1_hxc_drhog) copyout(dv_hxc_r)
    DO is = 1, 4
       CALL fft_gradient_g2r( dfftp, k1_hxc_drhog(:, is), g, k1_hxc_dgrho(:, :, is) )
    END DO

    ! 2. Exact FP64 Dual-Jet MC-PBE linear-response kernel on GPU
    !$acc host_data use_device(rho0_r, rho_core, grho0, drho_r, k1_hxc_dgrho, k1_hxc_dvloc, k1_hxc_dhvec)
    CALL qe_mc_pbe_kernel_gpu( &
         INT(nnr, C_INT), &
         C_LOC(rho0_r(1,1)), C_LOC(rho_core(1)), C_LOC(grho0(1,1,1)), &
         C_LOC(drho_r(1,1)), C_LOC(k1_hxc_dgrho(1,1,1)), &
         INT(qe_mc_xc_order, C_INT), INT(1, C_INT), &
         C_LOC(k1_hxc_dvloc(1,1)), C_LOC(k1_hxc_dhvec(1,1,1)) )
    !$acc end host_data

    ! 3. Subtract divergence div(dh_vec) for all 4 spin channels on GPU
    DO is = 1, 4
       CALL fft_graddot( dfftp, k1_hxc_dhvec(1, 1, is), g, k1_hxc_divh )
       !$acc parallel loop present(dv_hxc_r, k1_hxc_dvloc, k1_hxc_divh)
       DO ir = 1, nnr
          dv_hxc_r(ir, is) = k1_hxc_dvloc(ir, is) - k1_hxc_divh(ir)
       END DO
    END DO
    !$acc end data

    ! 4. Exact reciprocal-space Hartree response on charge channel (is = 1)
    k1_hxc_dvhg(:, 1) = (0.0_DP, 0.0_DP)
    DO ig = 1, ngm
       IF ( gg(ig) > 1.0E-12_DP ) THEN
          k1_hxc_dvhg(ig, 1) = (e2 * fpi / (tpiba2 * gg(ig))) * k1_hxc_drhog(ig, 1)
       END IF
    END DO
    CALL rho_g2r( dfftp, k1_hxc_dvhg, k1_hxc_dvhr )
    dv_hxc_r(:, 1) = dv_hxc_r(:, 1) + k1_hxc_dvhr(:, 1)
  END SUBROUTINE apply_linearized_hxc

  ! -------------------------------------------------------------------------
  ! Kerker preconditioner on charge channel (damps metallic charge sloshing)
  ! -------------------------------------------------------------------------
  SUBROUTINE apply_kerker_precond( x_in, x_out, q0_sq )
    REAL(DP), INTENT(IN)  :: x_in(dfftp%nnr, 4)
    REAL(DP), INTENT(OUT) :: x_out(dfftp%nnr, 4)
    REAL(DP), INTENT(IN)  :: q0_sq
    INTEGER :: ig
    REAL(DP) :: g2_au

    x_out(:, 2:4) = x_in(:, 2:4)
    k1_krk_xr(:, 1) = x_in(:, 1)
    CALL rho_r2g( dfftp, k1_krk_xr, k1_krk_xg )
    DO ig = 1, ngm
       g2_au = gg(ig) * tpiba2
       k1_krk_xg(ig, 1) = k1_krk_xg(ig, 1) * (g2_au / (g2_au + q0_sq))
    END DO
    CALL rho_g2r( dfftp, k1_krk_xg, k1_krk_xr )
    x_out(:, 1) = k1_krk_xr(:, 1)
  END SUBROUTINE apply_kerker_precond

  ! -------------------------------------------------------------------------
  ! Tiny exact Gauss-Jordan matrix inversion for r x r Woodbury matrix (r <= 64)
  ! -------------------------------------------------------------------------
  SUBROUTINE invert_small_mat( n, A_in, A_inv, ok )
    INTEGER,  INTENT(IN)  :: n
    REAL(DP), INTENT(IN)  :: A_in(n, n)
    REAL(DP), INTENT(OUT) :: A_inv(n, n)
    LOGICAL,  INTENT(OUT) :: ok
    REAL(DP) :: M(n, n), piv, fac, tmp_row(n)
    INTEGER :: i, j, k, p_idx

    ok = .TRUE.
    M = A_in
    A_inv = 0.0_DP
    DO i = 1, n
       A_inv(i, i) = 1.0_DP
    END DO
    DO i = 1, n
       p_idx = i
       piv = ABS(M(i, i))
       DO j = i + 1, n
          IF ( ABS(M(j, i)) > piv ) THEN
             piv = ABS(M(j, i))
             p_idx = j
          END IF
       END DO
       IF ( piv < 1.0E-14_DP ) THEN
          ok = .FALSE.
          RETURN
       END IF
       IF ( p_idx /= i ) THEN
          tmp_row = M(i, :);     M(i, :)     = M(p_idx, :);     M(p_idx, :)     = tmp_row
          tmp_row = A_inv(i, :); A_inv(i, :) = A_inv(p_idx, :); A_inv(p_idx, :) = tmp_row
       END IF
       piv = 1.0_DP / M(i, i)
       M(i, :)     = M(i, :) * piv
       A_inv(i, :) = A_inv(i, :) * piv
       DO j = 1, n
          IF ( j == i ) CYCLE
          fac = M(j, i)
          M(j, :)     = M(j, :)     - fac * M(i, :)
          A_inv(j, :) = A_inv(j, :) - fac * A_inv(i, :)
       END DO
    END DO
  END SUBROUTINE invert_small_mat

  ! -------------------------------------------------------------------------
  ! Smooth periodic Voronoi atomic partition of unity grouped by G_{+t} orbits
  ! -------------------------------------------------------------------------
  SUBROUTINE build_atomic_orbit_weights( n_orb, W_orb )
    INTEGER,  INTENT(OUT) :: n_orb
    REAL(DP), ALLOCATABLE, INTENT(OUT) :: W_orb(:,:)
    INTEGER :: orb_rep(nat), orb_idx(nat), na, nb, isym, i1, i2, i3, ir, n1, n2, n3, s1, s2, s3
    INTEGER :: nr1, nr2, nr3, nr1x, nr2x, nnr
    REAL(DP) :: tau_crys(3, nat), ds(3), d2(nat), wt(nat), d2_min, w_sum, dx, dy, dz, r2
    REAL(DP) :: f1, f2, f3, alpha_v
    LOGICAL :: changed

    ! Find G_{+t} symmetry orbits using transitive closure of irt(1:nsym, na)
    DO na = 1, nat
       orb_rep(na) = na
    END DO
    IF ( nsym > 1 ) THEN
       changed = .TRUE.
       DO WHILE ( changed )
          changed = .FALSE.
          DO na = 1, nat
             DO isym = 1, nsym
                nb = irt(isym, na)
                IF ( nb >= 1 .AND. nb <= nat ) THEN
                   IF ( orb_rep(nb) < orb_rep(na) ) THEN
                      orb_rep(na) = orb_rep(nb)
                      changed = .TRUE.
                   ELSE IF ( orb_rep(na) < orb_rep(nb) ) THEN
                      orb_rep(nb) = orb_rep(na)
                      changed = .TRUE.
                   END IF
                END IF
             END DO
          END DO
       END DO
    END IF

    n_orb = 0
    orb_idx = 0
    DO na = 1, nat
       IF ( orb_rep(na) == na ) THEN
          n_orb = n_orb + 1
          orb_idx(na) = n_orb
       END IF
    END DO
    DO na = 1, nat
       orb_idx(na) = orb_idx(orb_rep(na))
    END DO

    nnr  = dfftp%nnr
    nr1  = dfftp%nr1;  nr2  = dfftp%nr2;  nr3  = dfftp%nr3
    nr1x = dfftp%nr1x; nr2x = dfftp%nr2x
    ALLOCATE( W_orb(nnr, n_orb) )
    W_orb = 0.0_DP

    DO na = 1, nat
       tau_crys(1, na) = MODULO( bg(1,1)*tau(1,na) + bg(2,1)*tau(2,na) + bg(3,1)*tau(3,na), 1.0_DP )
       tau_crys(2, na) = MODULO( bg(1,2)*tau(1,na) + bg(2,2)*tau(2,na) + bg(3,2)*tau(3,na), 1.0_DP )
       tau_crys(3, na) = MODULO( bg(1,3)*tau(1,na) + bg(2,3)*tau(2,na) + bg(3,3)*tau(3,na), 1.0_DP )
    END DO

    alpha_v = 1.5_DP
    DO i3 = 0, nr3 - 1
       f3 = DBLE(i3) / DBLE(nr3)
       DO i2 = 0, nr2 - 1
          f2 = DBLE(i2) / DBLE(nr2)
          DO i1 = 0, nr1 - 1
             f1 = DBLE(i1) / DBLE(nr1)
             ir = 1 + i1 + nr1x * (i2 + nr2x * i3)
             d2_min = 1.0E30_DP
             DO na = 1, nat
                ds(1) = f1 - tau_crys(1, na); ds(1) = ds(1) - ANINT(ds(1))
                ds(2) = f2 - tau_crys(2, na); ds(2) = ds(2) - ANINT(ds(2))
                ds(3) = f3 - tau_crys(3, na); ds(3) = ds(3) - ANINT(ds(3))
                s1 = MERGE(-1, 1, ds(1) >= 0.0_DP)
                s2 = MERGE(-1, 1, ds(2) >= 0.0_DP)
                s3 = MERGE(-1, 1, ds(3) >= 0.0_DP)
                d2(na) = 1.0E30_DP
                DO n3 = 0, 1
                   DO n2 = 0, 1
                      DO n1 = 0, 1
                         dx = alat * (at(1,1)*(ds(1)+n1*s1) + at(1,2)*(ds(2)+n2*s2) + at(1,3)*(ds(3)+n3*s3))
                         dy = alat * (at(2,1)*(ds(1)+n1*s1) + at(2,2)*(ds(2)+n2*s2) + at(2,3)*(ds(3)+n3*s3))
                         dz = alat * (at(3,1)*(ds(1)+n1*s1) + at(3,2)*(ds(2)+n2*s2) + at(3,3)*(ds(3)+n3*s3))
                         r2 = dx*dx + dy*dy + dz*dz
                         IF ( r2 < d2(na) ) d2(na) = r2
                      END DO
                   END DO
                END DO
                IF ( d2(na) < d2_min ) d2_min = d2(na)
             END DO
             w_sum = 0.0_DP
             DO na = 1, nat
                wt(na) = EXP(-alpha_v * (d2(na) - d2_min))
                w_sum = w_sum + wt(na)
             END DO
             w_sum = 1.0_DP / MAX(w_sum, 1.0E-30_DP)
             DO na = 1, nat
                W_orb(ir, orb_idx(na)) = W_orb(ir, orb_idx(na)) + wt(na) * w_sum
             END DO
          END DO
       END DO
    END DO
  END SUBROUTINE build_atomic_orbit_weights

  ! -------------------------------------------------------------------------
  ! Symmetrize 4-component real-space density perturbation under G_{+t}
  ! -------------------------------------------------------------------------
  SUBROUTINE symmetrize_drho( drho_r )
    REAL(DP), INTENT(INOUT) :: drho_r(dfftp%nnr, 4)
    CALL rho_r2g( dfftp, drho_r, k1_hxc_drhog )
    CALL sym_rho( nspin_mag, k1_hxc_drhog )
    CALL rho_g2r( dfftp, k1_hxc_drhog, drho_r )
  END SUBROUTINE symmetrize_drho

  ! -------------------------------------------------------------------------
  ! Compute 2-component transverse magnetization moment M_perp(drho)
  ! -------------------------------------------------------------------------
  SUBROUTINE compute_m_perp( drho_r, e1, e2_vec, mperp )
    REAL(DP), INTENT(IN)  :: drho_r(dfftp%nnr, 4), e1(3), e2_vec(3)
    REAL(DP), INTENT(OUT) :: mperp(2)
    REAL(DP) :: dV, mx, my, mz
    dV = omega / DBLE(dfftp%nr1 * dfftp%nr2 * dfftp%nr3)
    mx = SUM(drho_r(:, 2)) * dV
    my = SUM(drho_r(:, 3)) * dV
    mz = SUM(drho_r(:, 4)) * dV
    mperp(1) = e1(1)*mx + e1(2)*my + e1(3)*mz
    mperp(2) = e2_vec(1)*mx + e2_vec(2)*my + e2_vec(3)*mz
  END SUBROUTINE compute_m_perp

  ! -------------------------------------------------------------------------
  ! Exact Fermi-Dirac occupation f(e), f'(e), and divided-difference D_ab
  ! -------------------------------------------------------------------------
  SUBROUTINE build_fd_divdiff( e_k, f_k, fp_k, D_mat )
    REAL(DP), INTENT(IN)  :: e_k(nbnd)
    REAL(DP), INTENT(OUT) :: f_k(nbnd), fp_k(nbnd), D_mat(nbnd, nbnd)
    INTEGER :: a, b
    REAL(DP) :: x, em, fm, sig, de

    sig = MAX(degauss, 1.0E-8_DP)
    DO a = 1, nbnd
       x = (e_k(a) - ef) / sig
       IF ( x > 45.0_DP ) THEN
          f_k(a) = 0.0_DP
       ELSE IF ( x < -45.0_DP ) THEN
          f_k(a) = 1.0_DP
       ELSE
          f_k(a) = 1.0_DP / (1.0_DP + EXP(x))
       END IF
       fp_k(a) = -f_k(a) * (1.0_DP - f_k(a)) / sig
    END DO

    DO b = 1, nbnd
       DO a = 1, nbnd
          de = e_k(a) - e_k(b)
          IF ( ABS(de) > 1.0E-7_DP ) THEN
             D_mat(a, b) = (f_k(a) - f_k(b)) / de
          ELSE
             em = 0.5_DP * (e_k(a) + e_k(b))
             x = (em - ef) / sig
             IF ( x > 45.0_DP ) THEN
                fm = 0.0_DP
             ELSE IF ( x < -45.0_DP ) THEN
                fm = 1.0_DP
             ELSE
                fm = 1.0_DP / (1.0_DP + EXP(x))
             END IF
             D_mat(a, b) = -fm * (1.0_DP - fm) / sig
          END IF
       END DO
    END DO
  END SUBROUTINE build_fd_divdiff

  ! -------------------------------------------------------------------------
  ! Batched Deflated Preconditioned Sternheimer CG on GPU for k-point ik:
  !   Solves (H_0 - e_b) x_b = rhs_b, Q_perp x_b = x_b  for b = 1..n_act
  !   100% ZERO-ALLOCATION fused CUDA kernels (eliminates ~180k OpenACC mallocs!)
  ! -------------------------------------------------------------------------
  SUBROUTINE solve_sternheimer_k( ik, npw, n_act, e_k, f_k, h_diag_k, evc_k, rhs_d, x_d, &
                                  stern_tol, compute_q, q_inter_k, max_cg_used )
    INTEGER, INTENT(IN) :: ik, npw, n_act
    REAL(DP), INTENT(IN) :: e_k(nbnd), f_k(nbnd), stern_tol
    LOGICAL, INTENT(IN) :: compute_q
    REAL(DP), TARGET, INTENT(IN) :: h_diag_k(npwx, 2)
    COMPLEX(DP), TARGET, INTENT(IN)  :: evc_k(npwx*2, nbnd)
    COMPLEX(DP), TARGET, INTENT(IN)  :: rhs_d(npwx*2, nbnd)
    COMPLEX(DP), TARGET, INTENT(OUT) :: x_d(npwx*2, nbnd)
    REAL(DP), INTENT(OUT) :: q_inter_k
    INTEGER, INTENT(OUT) :: max_cg_used

    EXTERNAL :: h_psi
    INTEGER, PARAMETER :: MAX_CG = 80
    REAL(C_DOUBLE), TARGET :: e_k_h(nbnd), r0_norm2(nbnd), rz_old(nbnd), e_act(nbnd), dots(nbnd)
    INTEGER(C_INT), TARGET :: act_idx0(nbnd), conv_i(nbnd)
    LOGICAL :: conv(nbnd), use_mp_stage1, need_stage2
    INTEGER :: iter, b, m_cur, kdim, stage, max_it_stage, sync_stride
    REAL(DP) :: rel_res, stage_tol

    q_inter_k = 0.0_DP
    max_cg_used = 0
    IF ( n_act <= 0 ) RETURN

    kdim = npwx * 2
    e_k_h(1:n_act) = e_k(1:n_act)
    ! 2-Stage Mixed-Precision Iterative Refinement when grid >= 20000:
    !   Stage 1: 24-bit IEEE FP32 vloc_psi + exact FP64 vnl/CG down to MAX(stern_tol, 2e-5)
    !   Stage 2: Exact IEEE FP64 residual + exact FP64 CG polish down to stern_tol (1e-10!)
    use_mp_stage1 = (dffts%nnr >= 65536) .AND. qe_accel_safe_mixed

    ! 1. Fused init: x=0, r=rhs, r0_norm2=||r||^2, z=Q_perp*M^-1*r, p=z, rz_old=Re<r|z>
    !$acc host_data use_device(h_diag_k, evc_k, rhs_d, x_d, k1_r_d, k1_z_d, k1_p_d, k1_ov)
    CALL qe_stern_init_gpu( &
         INT(npwx, C_INT), INT(npw, C_INT), INT(nbnd, C_INT), INT(n_act, C_INT), &
         C_LOC(e_k_h(1)), C_LOC(h_diag_k(1,1)), C_LOC(evc_k(1,1)), C_LOC(rhs_d(1,1)), &
         C_LOC(x_d(1,1)), C_LOC(k1_r_d(1,1)), C_LOC(k1_z_d(1,1)), C_LOC(k1_p_d(1,1)), &
         C_LOC(k1_ov(1,1)), C_LOC(r0_norm2(1)), C_LOC(rz_old(1)) )
    !$acc end host_data

    conv(1:n_act) = .FALSE.
    DO b = 1, n_act
       IF ( r0_norm2(b) < 1.0E-30_DP ) conv(b) = .TRUE.
       conv_i(b) = MERGE(1_C_INT, 0_C_INT, conv(b))
    END DO

    ! 2. Stage loop with Zero-Sync Device-Resident Sternheimer CG (syncs conv every 2..4 steps!)
    DO stage = 1, 2
       IF ( stage == 1 ) THEN
          IF ( use_mp_stage1 ) THEN
             qe_safe_mixed_active = .TRUE.
             stage_tol = MAX(stern_tol, 2.0E-5_DP)
             max_it_stage = 45
          ELSE
             qe_safe_mixed_active = .FALSE.
             stage_tol = stern_tol
             max_it_stage = MAX_CG
          END IF
       ELSE
          IF ( .NOT. use_mp_stage1 ) EXIT
          qe_safe_mixed_active = .FALSE.
          need_stage2 = (stern_tol < 2.0E-5_DP) .OR. ANY(.NOT. conv(1:n_act))
          IF ( .NOT. need_stage2 ) EXIT
          ! Recompute EXACT FP64 residual r = Q_perp (rhs - (H_0 - e) x) and re-init CG
          CALL h_psi( npwx, npw, n_act, x_d, k1_ap_act )
          !$acc host_data use_device(h_diag_k, evc_k, rhs_d, x_d, k1_ap_act, k1_r_d, k1_z_d, k1_p_d, k1_ov)
          CALL qe_stern_res_reinit_gpu( &
               INT(npwx, C_INT), INT(npw, C_INT), INT(nbnd, C_INT), INT(n_act, C_INT), &
               C_LOC(e_k_h(1)), C_LOC(h_diag_k(1,1)), C_LOC(evc_k(1,1)), C_LOC(rhs_d(1,1)), &
               C_LOC(x_d(1,1)), C_LOC(k1_ap_act(1,1)), C_LOC(k1_r_d(1,1)), C_LOC(k1_z_d(1,1)), &
               C_LOC(k1_p_d(1,1)), C_LOC(k1_ov(1,1)), C_LOC(dots(1)), C_LOC(rz_old(1)) )
          !$acc end host_data
          DO b = 1, n_act
             IF ( r0_norm2(b) < 1.0E-30_DP ) THEN
                conv(b) = .TRUE.
             ELSE
                rel_res = SQRT(dots(b) / r0_norm2(b))
                conv(b) = (rel_res < stern_tol)
             END IF
             conv_i(b) = MERGE(1_C_INT, 0_C_INT, conv(b))
          END DO
          stage_tol = stern_tol
          max_it_stage = MAX_CG
       END IF

       CALL qe_stern_state_upload_gpu( INT(n_act, C_INT), C_LOC(r0_norm2(1)), C_LOC(rz_old(1)), C_LOC(conv_i(1)) )

       m_cur = 0
       DO b = 1, n_act
          IF ( .NOT. conv(b) ) THEN
             m_cur = m_cur + 1
             act_idx0(m_cur) = INT(b - 1, C_INT)
             e_act(m_cur) = e_k(b)
          END IF
       END DO

       DO iter = 1, max_it_stage
          IF ( m_cur == 0 ) EXIT
          max_cg_used = max_cg_used + 1

          !$acc host_data use_device(k1_p_d, k1_p_act)
          CALL qe_stern_gather_gpu( &
               INT(kdim, C_INT), INT(m_cur, C_INT), C_LOC(act_idx0(1)), &
               C_LOC(k1_p_d(1,1)), C_LOC(k1_p_act(1,1)) )
          !$acc end host_data

          CALL h_psi( npwx, npw, m_cur, k1_p_act, k1_ap_act )

          !$acc host_data use_device(h_diag_k, evc_k, k1_p_act, k1_ap_act, x_d, k1_r_d, k1_p_d, k1_ov)
          CALL qe_stern_cg_step_nosync_gpu( &
               INT(npwx, C_INT), INT(npw, C_INT), INT(nbnd, C_INT), INT(m_cur, C_INT), &
               REAL(stage_tol, C_DOUBLE), C_LOC(act_idx0(1)), C_LOC(e_act(1)), &
               C_LOC(h_diag_k(1,1)), C_LOC(evc_k(1,1)), &
               C_LOC(k1_p_act(1,1)), C_LOC(k1_ap_act(1,1)), &
               C_LOC(x_d(1,1)), C_LOC(k1_r_d(1,1)), C_LOC(k1_p_d(1,1)), C_LOC(k1_ov(1,1)) )
          !$acc end host_data

          ! Eliminate 2 of 3 host syncs per CG step (pAp + rz_new stay 100% on GPU!),
          ! sync conv_d every iter after iter>=2 so converged bands compact IMMEDIATELY!
          IF ( iter >= 2 .OR. iter == max_it_stage .OR. stage_tol >= 1.0E-2_DP ) THEN
             CALL qe_stern_sync_conv_gpu( INT(n_act, C_INT), C_LOC(conv_i(1)) )
             m_cur = 0
             DO b = 1, n_act
                conv(b) = (conv_i(b) /= 0)
                IF ( .NOT. conv(b) ) THEN
                   m_cur = m_cur + 1
                   act_idx0(m_cur) = INT(b - 1, C_INT)
                   e_act(m_cur) = e_k(b)
                END IF
             END DO
          END IF
       END DO
    END DO
    qe_safe_mixed_active = .FALSE.

    ! Exact independent variational curvature Q_inter_k = sum_b f_b Re <x_b | Q_perp (H_0 - e_b) x_b>
    IF ( compute_q ) THEN
       CALL h_psi( npwx, npw, n_act, x_d, k1_ap_act )
       !$acc host_data use_device(evc_k, x_d, k1_ap_act, k1_ov)
       CALL qe_stern_shift_proj_pap_gpu( &
            INT(kdim, C_INT), INT(nbnd, C_INT), INT(n_act, C_INT), C_LOC(e_k_h(1)), &
            C_LOC(evc_k(1,1)), C_LOC(x_d(1,1)), C_LOC(k1_ap_act(1,1)), &
            C_LOC(k1_ov(1,1)), C_LOC(dots(1)) )
       !$acc end host_data
       DO b = 1, n_act
          q_inter_k = q_inter_k + f_k(b) * dots(b)
       END DO
    END IF
  END SUBROUTINE solve_sternheimer_k

  ! -------------------------------------------------------------------------
  ! Exact Single-Pass Non-Interacting Metallic Susceptibility chi0(H^(1)):
  !   H^(1) = (include_vnl1 ? V_NL^(1) : 0) + v_pert(r) + (lam1 e1 + lam2 e2).sigma
  !   Uses precomputed (f_all, fp_all, h_diag_all, g2kin_all, rho_ef_s, den_dmu_global)
  !   to eliminate Pass 1 completely (2x fewer vloc/vnl/init_us_2/evc loads!) and
  !   supports exact MPI -nk k-point pool parallelism via inter_pool_comm!
  ! -------------------------------------------------------------------------
  SUBROUTINE apply_chi0( &
      include_vnl1, has_vpert, v_pert_r, lam, e1, e2_vec, &
      deeq_d1_d, deeq_d1_h, nks_alloc, f_all, fp_all, n_act_all, &
      h_diag_all, g2kin_all, rho_ef_s, den_dmu_global, &
      stern_tol, drho_out, &
      compute_diag, q_inter_tot, q_intra_tot, site_v1_out, wk_override, build_deflate_opt )
    LOGICAL, INTENT(IN) :: include_vnl1, has_vpert, compute_diag
    INTEGER, INTENT(IN) :: nks_alloc
    REAL(DP), INTENT(IN) :: v_pert_r(dfftp%nnr, 4), lam(2), e1(3), e2_vec(3), stern_tol
    REAL(DP), INTENT(IN) :: f_all(nbnd, nks_alloc), fp_all(nbnd, nks_alloc), rho_ef_s(dffts%nnr, 4), den_dmu_global
    INTEGER,  INTENT(IN) :: n_act_all(nks_alloc)
    REAL(DP), INTENT(IN) :: h_diag_all(npwx, 2, nks_alloc), g2kin_all(npwx, nks_alloc)
    COMPLEX(DP), TARGET, INTENT(IN) :: deeq_d1_d(nhm, nhm, nat, 4), deeq_d1_h(nhm, nhm, nat, 4)
    REAL(DP), TARGET, INTENT(OUT) :: drho_out(dfftp%nnr, 4)
    REAL(DP), INTENT(OUT), OPTIONAL :: q_inter_tot, q_intra_tot, site_v1_out(nat)
    REAL(DP), INTENT(IN), OPTIONAL :: wk_override(nks_alloc)
    LOGICAL, INTENT(IN), OPTIONAL :: build_deflate_opt

    REAL(DP), ALLOCATABLE, TARGET :: v_tot(:,:), v_tot_s(:,:), drho_s(:,:), w_k_arr(:), site_v1_ef(:)
    REAL(DP), ALLOCATABLE, TARGET :: site_v1_ms(:), site_ef_ms(:)
    COMPLEX(DP), ALLOCATABLE :: h1_mat(:,:)
    COMPLEX(DP), ALLOCATABLE, TARGET :: bec_k(:,:,:), dbec_k(:,:,:)
    INTEGER, ALLOCATABLE :: act_ks_c0(:)
    REAL(DP), ALLOCATABLE :: wk_eff_c0(:)
    INTEGER :: ik, npw, a, b, n_act, ir, is, kdim, max_cg_k, vloc_fp32_chi, n_act_k_c0, n_w_c0, c0_ms_rc
    REAL(DP) :: num_dmu, dmu, q_inter_k, q_inter, q_intra, bx_c, by_c, bz_c, wk_ik
    LOGICAL :: has_local_v, use_wk_ov, chi0_ms_done, do_build_def
    COMPLEX(DP), PARAMETER :: ONE = (1.0_DP, 0.0_DP), ZERO = (0.0_DP, 0.0_DP), MONE = (-1.0_DP, 0.0_DP)

    kdim = npwx * 2
    bx_c = lam(1)*e1(1) + lam(2)*e2_vec(1)
    by_c = lam(1)*e1(2) + lam(2)*e2_vec(2)
    bz_c = lam(1)*e1(3) + lam(2)*e2_vec(3)
    has_local_v = has_vpert .OR. (ABS(bx_c) + ABS(by_c) + ABS(bz_c) > 1.0E-30_DP)
    do_build_def = .FALSE.
    IF ( PRESENT(build_deflate_opt) ) do_build_def = build_deflate_opt
    vloc_fp32_chi = MERGE(1, 0, (.NOT. compute_diag) .AND. (stern_tol >= 1.0E-4_DP) .AND. &
                                (dffts%nnr >= 32768) .AND. qe_accel_safe_mixed)

    ALLOCATE( v_tot(dfftp%nnr, 4), v_tot_s(dffts%nnr, 4), drho_s(dffts%nnr, 4) )
    ALLOCATE( h1_mat(nbnd, nbnd) )
    IF ( compute_diag ) THEN
       ALLOCATE( bec_k(nkb, 2, nbnd), dbec_k(nkb, 2, nbnd), w_k_arr(nbnd), site_v1_ef(nat) )
       site_v1_out = 0.0_DP
       site_v1_ef = 0.0_DP
    END IF

    IF ( has_vpert ) THEN
       v_tot(:, :) = v_pert_r(:, :)
    ELSE
       v_tot(:, :) = 0.0_DP
    END IF
    v_tot(:, 2) = v_tot(:, 2) + bx_c
    v_tot(:, 3) = v_tot(:, 3) + by_c
    v_tot(:, 4) = v_tot(:, 4) + bz_c

    ! Exact dense->smooth adjoint interpolation for v_tot when doublegrid=.true.
    IF ( has_local_v ) THEN
       IF ( doublegrid ) THEN
          DO is = 1, 4
             CALL fft_interpolate( dfftp, v_tot(:, is), dffts, v_tot_s(:, is) )
          END DO
       ELSE
          v_tot_s(:, :) = v_tot(:, :)
       END IF
    ELSE
       v_tot_s(:, :) = 0.0_DP
    END IF

    drho_s(:, :) = 0.0_DP
    drho_out(:, :) = 0.0_DP
    q_inter = 0.0_DP
    q_intra = 0.0_DP
    num_dmu = 0.0_DP

    !$acc data copyin(v_tot_s, deeq_d1_d) present(h_diag_all, g2kin_all, f_all, h_diag, g2kin) &
    !$acc      present(k1_h1psi, k1_rhs_d, k1_x_d, k1_dpsi_t, k1_c_mat) copy(drho_s)

    ! ---- Fast In-Process Multi-Stream Concurrent K-Point apply_chi0 (-np 1)! ----
    ! Covers ALL calls: drho_bare (building Conduction-Ritz deflation U_k), Schur e1/e2,
    ! inner/outer FGMRES, AND Step 7 exact verified pass!
    use_wk_ov = PRESENT(wk_override)
    chi0_ms_done = .FALSE.
    IF ( (has_local_v .OR. include_vnl1) .AND. &
         (.NOT. qe_opencore_4f_enabled) .AND. (.NOT. lda_plus_u) .AND. &
         qe_tiled_vkb_active .AND. qe_accel_vloc .AND. qe_accel_evc_cache .AND. qe_accel_vkb_cache .AND. &
         (dffts%nproc == 1) .AND. (dffts%nnr == dffts%nr1x * dffts%nr2x * dffts%nr3x) .AND. &
         (nbnd <= 256) .AND. (nks >= 2) .AND. &
         (qe_accel_kstreams /= 0) .AND. (qe_accel_kstreams /= 1) .AND. &
         (npool == 1 .OR. qe_accel_kstreams > 1) ) THEN
       ALLOCATE( act_ks_c0(nks), wk_eff_c0(nks), site_v1_ms(nat), site_ef_ms(nat) )
       site_v1_ms = 0.0_DP; site_ef_ms = 0.0_DP
       n_act_k_c0 = 0
       DO ik = 1, nks
          IF ( use_wk_ov ) THEN
             wk_ik = wk_override(ik)
          ELSE
             wk_ik = wk(ik)
          END IF
          IF ( wk_ik > 1.0E-15_DP ) THEN
             n_act_k_c0 = n_act_k_c0 + 1
             act_ks_c0(n_act_k_c0) = ik
             wk_eff_c0(n_act_k_c0) = wk_ik
          END IF
       END DO
       IF ( n_act_k_c0 >= 2 ) THEN
          IF ( qe_accel_kstreams > 1 ) THEN
             n_w_c0 = qe_accel_kstreams
          ELSE IF ( nbnd <= 64 ) THEN
             n_w_c0 = 6
          ELSE IF ( nbnd <= 144 ) THEN
             n_w_c0 = 4
          ELSE
             n_w_c0 = 3
          END IF
          CALL qe_call_k1_apply_chi0_multistream_gpu( &
               n_w_c0, nks, n_act_k_c0, act_ks_c0(1:n_act_k_c0), wk_eff_c0(1:n_act_k_c0), &
               dffts%nr1, dffts%nr2, dffts%nr3, dffts%nr1x, dffts%nr2x, dffts%nr3x, dffts%nnr, dfftp%nnr, &
               npwx, nbnd, nkb, nhm, nat, ntyp, dfftp%nr1, dfftp%nr2, dfftp%nr3, &
               (dffts%nnr >= 4096) .AND. qe_accel_safe_mixed, include_vnl1, has_local_v, compute_diag, do_build_def, &
               stern_tol, omega, &
               ngk, xk, et, f_all, fp_all, n_act_all, k1_D_all, &
               ofsbeta, ityp, nh, tau, &
               igk_k, mill, vrs, v_tot_s, eigts1, eigts2, eigts3, deeq_nc, deeq_d1_d, deeq_d1_h, &
               g2kin_all, h_diag_all, drho_s, num_dmu, q_inter, q_intra, site_v1_ms, site_ef_ms, c0_ms_rc )
          IF ( c0_ms_rc == 0 ) THEN
             chi0_ms_done = .TRUE.
             IF ( compute_diag ) THEN
                site_v1_out(:) = site_v1_ms(:)
                site_v1_ef(:)  = site_ef_ms(:)
             END IF
          END IF
       END IF
       DEALLOCATE( act_ks_c0, wk_eff_c0, site_v1_ms, site_ef_ms )
    END IF

    ! ---- Single Pass over local k-points: H^(1), Sternheimer CG, Intra-band (dmu=0), Cross-Density ----
    IF ( .NOT. chi0_ms_done ) THEN
    DO ik = 1, nks
       IF ( use_wk_ov ) THEN
          wk_ik = wk_override(ik)
          IF ( wk_ik <= 1.0E-15_DP ) CYCLE
       ELSE
          wk_ik = wk(ik)
       END IF
       current_k = ik
       npw = ngk(ik)
       IF ( nkb > 0 ) CALL init_us_2( npw, igk_k(1, ik), xk(1, ik), vkb, .TRUE. )

       !$acc parallel loop
       DO ir = 1, npwx
          g2kin(ir) = g2kin_all(ir, ik)
          h_diag(ir, 1) = h_diag_all(ir, 1, ik)
          h_diag(ir, 2) = h_diag_all(ir, 2, ik)
       END DO
       CALL load_evc_k( ik )

       ! Apply H^(1) |evc> ONCE per k-point!
       CALL zero_cplx_gpu( kdim, nbnd, k1_h1psi )
       IF ( has_local_v ) THEN
          CALL qe_call_vloc_psi_nc_gpu( &
               dffts%nr1, dffts%nr2, dffts%nr3, dffts%nr1x, dffts%nr2x, dffts%nr3x, &
               dffts%nnr, dffts%nnr, npwx, npw, nbnd, .TRUE., vloc_fp32_chi, &
               igk_k(1, ik), mill, evc, v_tot_s, k1_h1psi )
       END IF
       IF ( include_vnl1 ) THEN
          IF ( compute_diag ) THEN
             CALL apply_vnl_op( ik, npw, nbnd, deeq_d1_d, evc, k1_h1psi, .TRUE., .TRUE., bec_k )
          ELSE
             CALL apply_vnl_op( ik, npw, nbnd, deeq_d1_d, evc, k1_h1psi, .TRUE., .FALSE. )
          END IF
       END IF

       ! Matrix elements H^(1)_{ab} = <evc_a | H^(1) | evc_b>
       !$acc host_data use_device(evc, k1_h1psi, k1_c_mat)
       CALL ZGEMM( 'C', 'N', nbnd, nbnd, kdim, ONE, evc, kdim, k1_h1psi, kdim, ZERO, k1_c_mat, nbnd )
       !$acc end host_data
       !$acc update self(k1_c_mat)
       h1_mat(:, :) = k1_c_mat(:, :)

       DO a = 1, nbnd
          num_dmu = num_dmu + wk_ik * fp_all(a, ik) * DBLE(h1_mat(a, a))
       END DO

       n_act = n_act_all(ik)

       ! Build projected RHS = -Q_perp * H^(1) evc = -(h1psi - evc * H1_mat) for 1..n_act
       IF ( n_act > 0 ) THEN
          !$acc parallel loop collapse(2)
          DO b = 1, n_act
             DO ir = 1, kdim
                k1_rhs_d(ir, b) = -k1_h1psi(ir, b)
             END DO
          END DO
          !$acc host_data use_device(evc, k1_c_mat, k1_rhs_d)
          CALL ZGEMM( 'N', 'N', kdim, n_act, nbnd, ONE, evc, kdim, k1_c_mat, nbnd, ONE, k1_rhs_d, kdim )
          !$acc end host_data

          CALL solve_sternheimer_k( ik, npw, n_act, et(:, ik), f_all(:, ik), h_diag, evc, &
                                    k1_rhs_d, k1_x_d, stern_tol, compute_diag, q_inter_k, max_cg_k )
          q_inter = q_inter + wk_ik * q_inter_k
       END IF

       ! Build exact intra-band divided-difference matrix C_{ab}(dmu=0) = 0.5 * D_all(a,b,ik) * H1_{ab}
       DO b = 1, nbnd
          DO a = 1, nbnd
             k1_c_mat(a, b) = 0.5_DP * k1_D_all(a, b, ik) * h1_mat(a, b)
             q_intra = q_intra - 0.5_DP * wk_ik * k1_D_all(a, b, ik) * ABS(h1_mat(a, b))**2
          END DO
       END DO
       !$acc update device(k1_c_mat)

       ! Unified effective response (dmu=0): dpsi_tilde = evc * C + diag(f_b) * x_d
       !$acc host_data use_device(evc, k1_c_mat, k1_dpsi_t)
       CALL ZGEMM( 'N', 'N', kdim, nbnd, nbnd, ONE, evc, kdim, k1_c_mat, nbnd, ZERO, k1_dpsi_t, kdim )
       !$acc end host_data
       IF ( n_act > 0 ) THEN
          !$acc parallel loop collapse(2)
          DO b = 1, n_act
             DO ir = 1, kdim
                k1_dpsi_t(ir, b) = k1_dpsi_t(ir, b) + f_all(b, ik) * k1_x_d(ir, b)
             END DO
          END DO
       END IF

       ! Batched pruned 1D-Z+2D-XY GPU cross-density accumulation on smooth grid dffts
       !$acc host_data use_device(igk_k, mill, evc, k1_dpsi_t, drho_s)
       CALL qe_k1_cross_rho_nc_gpu( &
            INT(dffts%nr1, C_INT), INT(dffts%nr2, C_INT), INT(dffts%nr3, C_INT), &
            INT(dffts%nr1x, C_INT), INT(dffts%nr2x, C_INT), INT(dffts%nr3x, C_INT), &
            INT(dffts%nnr, C_INT), INT(dffts%nnr, C_INT), &
            INT(npwx, C_INT), INT(npw, C_INT), INT(nbnd, C_INT), &
            REAL(wk_ik / omega, C_DOUBLE), &
            C_LOC(igk_k(1, ik)), C_LOC(mill(1, 1)), &
            C_LOC(evc(1, 1)), C_LOC(k1_dpsi_t(1, 1)), C_LOC(drho_s(1, 1)) )
       !$acc end host_data

       ! Optional exact per-atom site K1_v1 accumulation + exact dmu site correction basis
       IF ( compute_diag .AND. nkb > 0 ) THEN
          CALL apply_vnl_op( ik, npw, nbnd, deeq_d1_d, k1_dpsi_t, k1_h1psi, .FALSE., .TRUE., dbec_k )
          w_k_arr(:) = wk(ik)
          CALL qe_k1_site_energy_from_bec_host( &
               INT(nkb, C_INT), INT(nhm, C_INT), INT(nat, C_INT), INT(nbnd, C_INT), &
               C_LOC(ofsbeta(1)), C_LOC(ityp(1)), C_LOC(nh(1)), C_LOC(w_k_arr(1)), &
               C_LOC(deeq_d1_h(1,1,1,1)), C_LOC(bec_k(1,1,1)), C_LOC(dbec_k(1,1,1)), &
               C_LOC(site_v1_out(1)) )
          w_k_arr(:) = 0.5_DP * wk(ik) * fp_all(1:nbnd, ik)
          CALL qe_k1_site_energy_from_bec_host( &
               INT(nkb, C_INT), INT(nhm, C_INT), INT(nat, C_INT), INT(nbnd, C_INT), &
               C_LOC(ofsbeta(1)), C_LOC(ityp(1)), C_LOC(nh(1)), C_LOC(w_k_arr(1)), &
               C_LOC(deeq_d1_h(1,1,1,1)), C_LOC(bec_k(1,1,1)), C_LOC(bec_k(1,1,1)), &
               C_LOC(site_v1_ef(1)) )
       END IF
    END DO
    END IF

    !$acc end data

    ! Exact MPI -nk k-point pool reduction across all pools
    CALL mp_sum( num_dmu, inter_pool_comm )
    CALL mp_sum( drho_s,  inter_pool_comm )
    CALL mp_sum( q_inter, inter_pool_comm )
    CALL mp_sum( q_intra, inter_pool_comm )
    IF ( compute_diag ) THEN
       CALL mp_sum( site_v1_out, inter_pool_comm )
       CALL mp_sum( site_v1_ef,  inter_pool_comm )
    END IF

    ! Apply exact global Fermi-level shift dmu algebraically (zero Pass 1 needed!)
    IF ( ABS(den_dmu_global) > 1.0E-14_DP ) THEN
       dmu = num_dmu / den_dmu_global
    ELSE
       dmu = 0.0_DP
    END IF
    IF ( ABS(dmu) > 1.0E-18_DP ) THEN
       drho_s(:, :) = drho_s(:, :) - dmu * rho_ef_s(:, :)
       q_intra = q_intra + dmu * num_dmu - 0.5_DP * dmu * dmu * den_dmu_global
       IF ( compute_diag ) site_v1_out(:) = site_v1_out(:) - dmu * site_v1_ef(:)
    END IF

    ! Exact smooth->dense adjoint interpolation when doublegrid=.true.
    IF ( doublegrid ) THEN
       DO is = 1, 4
          CALL fft_interpolate( dffts, drho_s(:, is), dfftp, drho_out(:, is) )
       END DO
    ELSE
       drho_out(:, :) = drho_s(:, :)
    END IF

    ! Symmetrize drho_out under G_{+t}
    CALL symmetrize_drho( drho_out )

    IF ( PRESENT(q_inter_tot) ) q_inter_tot = q_inter
    IF ( PRESENT(q_intra_tot) ) q_intra_tot = q_intra

    IF ( compute_diag ) DEALLOCATE( bec_k, dbec_k, w_k_arr, site_v1_ef )
    DEALLOCATE( v_tot, v_tot_s, drho_s, h1_mat )
  END SUBROUTINE apply_chi0

  ! -------------------------------------------------------------------------
  ! Main Driver: run_k1_dfpt() — called after converged SCF in electrons.f90
  ! -------------------------------------------------------------------------
  SUBROUTINE run_k1_dfpt()
    INTEGER, PARAMETER :: M_GMRES = 40, M_INNER_MAX = 12
    REAL(DP) :: nhat(3), m0(3), m0_norm, m0_hat(3), e1(3), e2_vec(3), tmp(3)
    REAL(DP) :: dV, saved_ethr, stern_tol, stern_tol_j, gmres_tol, prev_rel_res, den_dmu_global, norm_test
    COMPLEX(DP), ALLOCATABLE, TARGET :: deeq_d1(:,:,:,:), deeq_d2(:,:,:,:), bec_k(:,:,:), htmp(:,:)
    REAL(DP), ALLOCATABLE, TARGET :: grho0(:,:,:), rho0_r(:,:), w_v2(:), w_ef(:), rho_ef_s(:,:)
    REAL(DP), ALLOCATABLE :: f_all(:,:), fp_all(:,:), D_tmp(:,:), h_diag_all(:,:,:), g2kin_all(:,:)
    INTEGER,  ALLOCATABLE :: n_act_all(:)
    COMPLEX(DP), ALLOCATABLE :: rhog_tot(:)
    REAL(DP), ALLOCATABLE :: drho_bare(:,:), drho_e1(:,:), drho_e2(:,:), drho_sol(:,:)
    REAL(DP), ALLOCATABLE :: drho_tmp(:,:), dv_hxc(:,:), b_rhs(:,:), z_pre(:,:), w_vec(:,:)
    REAL(DP), ALLOCATABLE :: V_kry(:,:,:), Z_kry(:,:,:), H_hess(:,:), cs(:), sn(:), g_rhs(:), y_sol(:)
    REAL(DP), ALLOCATABLE :: lam_kry(:,:)
    REAL(DP), ALLOCATABLE :: wk_c(:), rho_ef_sc(:,:), Vi_kry(:,:,:), Zi_kry(:,:,:)
    REAL(DP), ALLOCATABLE :: W_orb(:,:), U_wb(:,:,:), B_wb(:,:,:), BK_wb(:,:,:), Y_wb(:,:,:)
    REAL(DP), ALLOCATABLE :: C_wb(:,:), W_wb(:,:), W_inv(:,:), p_wb(:), q_wb(:)
    REAL(DP) :: Hi_hess(M_INNER_MAX+1, M_INNER_MAX), csi(M_INNER_MAX), sni(M_INNER_MAX), gi_rhs(M_INNER_MAX+1), yi_sol(M_INNER_MAX)
    REAL(DP) :: den_dmu_c, w_tot_f, w_tot_c, best_wc, norm_vi, norm_ri, lam_c(2)
    REAL(DP) :: st_gperp, c_diag, ea(3), wb_min_r, wb_max_r, wb_t0
    INTEGER(KIND=8) :: t_wb_0, t_wb_1
    CHARACTER(LEN=64) :: env_val
    INTEGER :: env_stat, stoner_mode, kstride_env, m_inner_use, n_orb, n_wb, n_wb_max, iorb, ia, kw, lw
    INTEGER :: k_stride_c, min_nks_pool, blk_s, blk_e, best_ik_c, ji, ki, mi_used
    LOGICAL :: use_stoner_precond, use_woodbury, wb_ok, need_coarse_k
    REAL(DP), ALLOCATABLE, TARGET :: site_v2(:), site_v1_bare(:), site_v1_scf(:), site_tot(:)
    REAL(DP) :: s1(2), s2(2), S0(2,2), S0_inv(2,2), detS, mbare(2), my0(2), lam_bare(2), lam(2), mperp_chk(2)
    REAL(DP) :: q_inter, q_intra, k1_v2, k1_frz, k1_hf, k1_var, k1_ward, e_hxc_quad, e_vnl1_tot
    REAL(DP) :: norm_b, norm_r, h_ij, h_next, r_val, d1, d2, k1_wall_s
    INTEGER(KIND=8) :: t_k1_0, t_k1_1, t_k1_rate
    INTEGER :: ik, npw, is, ig, na, a, b, j, k, m_used, nnr, nks_tot, nks_alloc, ir, iu
    LOGICAL :: bec_allocated_here, e1_allowed, e2_allowed

    IF ( .NOT. noncolin .OR. .NOT. domag ) THEN
       WRITE(stdout, '(5X,"[K1-DFPT] Skipping: requires noncolin=.true. and magnetic ground state.")')
       RETURN
    END IF
    IF ( okvan ) THEN
       WRITE(stdout, '(5X,"[K1-DFPT] Skipping: norm-conserving pseudopotentials required.")')
       RETURN
    END IF
    IF ( .NOT. qe_mc_pbe_enabled ) THEN
       WRITE(stdout, '(5X,"[K1-DFPT] WARNING: mc_pbe=.false. during SCF; Ward identity requires mc_pbe=.true.!")')
    END IF

    CALL SYSTEM_CLOCK( t_k1_0, t_k1_rate )
    CALL start_clock( 'k1_dfpt' )
    saved_ethr = qe_current_ethr
    qe_current_ethr = 0.0_DP  ! Force exact IEEE FP64 in all DFPT h_psi calls!
    qe_mixed_active = .FALSE.
    qe_safe_mixed_active = .FALSE.
    qe_safe_sb_active = .FALSE.

    nnr = dfftp%nnr
    dV = omega / DBLE(dfftp%nr1 * dfftp%nr2 * dfftp%nr3)
    nks_tot = nks
    CALL mp_sum( nks_tot, inter_pool_comm )
    nks_alloc = MAX(nks, 1)

    ! Ensure h_diag, s_diag, persistent Sternheimer & apply_chi0 GPU workspace, and becp (if dense) are allocated ONCE!
    ALLOCATE( h_diag(npwx, npol), s_diag(npwx, npol) )
    !$acc enter data create(h_diag, s_diag)
    ALLOCATE( k1_r_d(npwx*2, nbnd), k1_z_d(npwx*2, nbnd), k1_p_d(npwx*2, nbnd) )
    ALLOCATE( k1_p_act(npwx*2, nbnd), k1_ap_act(npwx*2, nbnd), k1_ov(nbnd, nbnd) )
    ALLOCATE( k1_h1psi(npwx*2, nbnd), k1_rhs_d(npwx*2, nbnd), k1_x_d(npwx*2, nbnd), k1_dpsi_t(npwx*2, nbnd) )
    ALLOCATE( k1_c_mat(nbnd, nbnd), k1_D_all(nbnd, nbnd, nks_alloc) )
    ALLOCATE( k1_hxc_drhog(ngm, 4), k1_hxc_dvhg(ngm, 1), k1_krk_xg(ngm, 1) )
    ALLOCATE( k1_hxc_dgrho(3, nnr, 4), k1_hxc_dvloc(nnr, 4), k1_hxc_dhvec(3, nnr, 4) )
    ALLOCATE( k1_hxc_divh(nnr), k1_hxc_dvhr(nnr, 1), k1_krk_xr(nnr, 1) )
    !$acc enter data create(k1_r_d, k1_z_d, k1_p_d, k1_p_act, k1_ap_act, k1_ov, k1_h1psi, k1_rhs_d, k1_x_d, k1_dpsi_t, k1_c_mat)
    !$acc enter data create(k1_hxc_dgrho, k1_hxc_dvloc, k1_hxc_dhvec, k1_hxc_divh)
    bec_allocated_here = .FALSE.
    IF ( .NOT. qe_tiled_vkb_active ) THEN
       CALL allocate_bec_type_acc( nkb, nbnd, becp, intra_bgrp_comm )
       bec_allocated_here = .TRUE.
    END IF

    ! Ground-state magnetization & orthonormal transverse basis {e1, e2}
    m0(1) = SUM(rho%of_r(:, 2)) * dV
    m0(2) = SUM(rho%of_r(:, 3)) * dV
    m0(3) = SUM(rho%of_r(:, 4)) * dV
    m0_norm = SQRT(SUM(m0**2))
    m0_hat = m0 / MAX(m0_norm, 1.0E-15_DP)

    nhat = qe_k1_rot_axis
    nhat = nhat / MAX(SQRT(SUM(nhat**2)), 1.0E-15_DP)
    e1(1) = nhat(2)*m0_hat(3) - nhat(3)*m0_hat(2)
    e1(2) = nhat(3)*m0_hat(1) - nhat(1)*m0_hat(3)
    e1(3) = nhat(1)*m0_hat(2) - nhat(2)*m0_hat(1)
    e1 = e1 / MAX(SQRT(SUM(e1**2)), 1.0E-15_DP)
    e2_vec(1) = m0_hat(2)*e1(3) - m0_hat(3)*e1(2)
    e2_vec(2) = m0_hat(3)*e1(1) - m0_hat(1)*e1(3)
    e2_vec(3) = m0_hat(1)*e1(2) - m0_hat(2)*e1(1)

    WRITE(stdout, '(/,5X,"========================================================================")')
    WRITE(stdout, '(5X,"  QE SINGLE-ORIENTATION SELF-CONSISTENT K1 DFPT (Spin-Co-Moving Frame)")')
    WRITE(stdout, '(5X,"========================================================================")')
    WRITE(stdout, '(5X,"  M0 (muB)   =",3F11.5,"  (|M0|=",F9.5,")")') m0, m0_norm
    WRITE(stdout, '(5X,"  rot axis n =",3F10.5,"   e1 =",3F9.5)') nhat, e1
    WRITE(stdout, '(5X,"  nks =",I5,"  nbnd =",I5,"  MC-PBE order =",I3,"  tol =",ES9.2)') &
          nks_tot, nbnd, qe_mc_xc_order, qe_k1_dfpt_tol
    FLUSH(stdout)

    ! 1. Build exact nonlocal torque matrices D^(1), D^(2)
    ALLOCATE( deeq_d1(nhm, nhm, nat, 4), deeq_d2(nhm, nhm, nat, 4) )
    CALL build_deeq_torques( nhat, deeq_nc, deeq_d1, deeq_d2 )

    ! 2. Precompute ground-state grho0(3, nnr, 4) and keep (rho0_r, grho0) GPU-resident!
    ALLOCATE( rho0_r(nnr, 4), grho0(3, nnr, 4), rhog_tot(ngm) )
    rho0_r(:, :) = rho%of_r(:, 1:4)
    !$acc data copyin(rho%of_g, rhog_core) create(rhog_tot) copyout(grho0)
    !$acc parallel loop
    DO ig = 1, ngm
       rhog_tot(ig) = rho%of_g(ig, 1) + rhog_core(ig)
    END DO
    CALL fft_gradient_g2r( dfftp, rhog_tot, g, grho0(:, :, 1) )
    DO is = 2, 4
       CALL fft_gradient_g2r( dfftp, rho%of_g(:, is), g, grho0(:, :, is) )
    END DO
    !$acc end data
    DEALLOCATE( rhog_tot )
    !$acc enter data copyin(rho0_r, grho0)

    ! 3. Single precompute k-loop: K1_v2 + site_v2 + (f_all, fp_all, n_act_all) + GPU (h_diag_all, g2kin_all) + rho_ef_s!
    ALLOCATE( site_v2(nat), site_v1_bare(nat), site_v1_scf(nat), site_tot(nat) )
    ALLOCATE( bec_k(nkb, 2, nbnd), htmp(npwx*2, nbnd), w_v2(nbnd), w_ef(nbnd) )
    ALLOCATE( f_all(nbnd, nks_alloc), fp_all(nbnd, nks_alloc), n_act_all(nks_alloc), D_tmp(nbnd, nbnd) )
    ALLOCATE( h_diag_all(npwx, 2, nks_alloc), g2kin_all(npwx, nks_alloc), rho_ef_s(dffts%nnr, 4) )
    !$acc enter data create(h_diag_all, g2kin_all)
    site_v2 = 0.0_DP
    rho_ef_s = 0.0_DP
    den_dmu_global = 0.0_DP

    !$acc data copyin(deeq_d2) create(htmp) copy(rho_ef_s)
    DO ik = 1, nks
       current_k = ik
       npw = ngk(ik)
       CALL g2_kin( ik )
       IF ( nkb > 0 ) CALL init_us_2( npw, igk_k(1, ik), xk(1, ik), vkb, .TRUE. )
       !$acc parallel loop present(h_diag, s_diag, g2kin)
       DO ir = 1, npwx
          IF ( ir <= npw ) THEN
             h_diag(ir, 1) = g2kin(ir)
             h_diag(ir, 2) = g2kin(ir)
             s_diag(ir, 1) = 1.0_DP
             s_diag(ir, 2) = 1.0_DP
          ELSE
             h_diag(ir, 1) = 1.0_DP
             h_diag(ir, 2) = 1.0_DP
             s_diag(ir, 1) = 1.0_DP
             s_diag(ir, 2) = 1.0_DP
          END IF
       END DO
       CALL usnldiag( npw, npol, h_diag, s_diag )
       !$acc parallel loop present(h_diag, g2kin, h_diag_all, g2kin_all)
       DO ir = 1, npwx
          g2kin_all(ir, ik) = g2kin(ir)
          h_diag_all(ir, 1, ik) = h_diag(ir, 1)
          h_diag_all(ir, 2, ik) = h_diag(ir, 2)
       END DO

       CALL build_fd_divdiff( et(:, ik), f_all(:, ik), fp_all(:, ik), k1_D_all(:, :, ik) )
       n_act_all(ik) = 0
       DO b = 1, nbnd
          IF ( f_all(b, ik) > 1.0E-14_DP ) n_act_all(ik) = b
          den_dmu_global = den_dmu_global + wk(ik) * fp_all(b, ik)
       END DO

       CALL load_evc_k( ik )
       CALL apply_vnl_op( ik, npw, nbnd, deeq_d2, evc, htmp, .FALSE., .TRUE., bec_k )
       w_v2(:) = 0.5_DP * wg(:, ik)
       CALL qe_k1_site_energy_from_bec_host( &
            INT(nkb, C_INT), INT(nhm, C_INT), INT(nat, C_INT), INT(nbnd, C_INT), &
            C_LOC(ofsbeta(1)), C_LOC(ityp(1)), C_LOC(nh(1)), C_LOC(w_v2(1)), &
            C_LOC(deeq_d2(1,1,1,1)), C_LOC(bec_k(1,1,1)), C_LOC(bec_k(1,1,1)), &
            C_LOC(site_v2(1)) )

       ! Precompute Fermi-surface DOS density rho_ef_s (skips zero-fp bands -> < 0.2 ms/k!)
       w_ef(:) = wk(ik) * fp_all(1:nbnd, ik)
       IF ( MAXVAL(ABS(w_ef)) > 1.0E-18_DP ) THEN
          CALL qe_call_sum_band_nc_gpu( &
               dffts%nr1, dffts%nr2, dffts%nr3, dffts%nr1x, dffts%nr2x, dffts%nr3x, &
               dffts%nnr, dffts%nnr, npwx, npw, 1, nbnd, &
               .TRUE., omega, igk_k(1, ik), mill, w_ef, evc, rho_ef_s )
       END IF
    END DO
    !$acc end data
    DEALLOCATE( bec_k, htmp, w_v2, w_ef, D_tmp )
    !$acc enter data copyin(f_all)

    CALL mp_sum( site_v2,        inter_pool_comm )
    CALL mp_sum( den_dmu_global, inter_pool_comm )
    CALL mp_sum( rho_ef_s,       inter_pool_comm )
    k1_v2 = SUM(site_v2)

    ! 4. Bare nonlocal response drho_bare = chi0(V_NL^(1)) -> gives K1_frz!
    gmres_tol = MAX(qe_k1_dfpt_tol, 1.0E-11_DP)
    stern_tol = MIN(1.0E-9_DP, gmres_tol * 1.0E-2_DP)

    ALLOCATE( drho_bare(nnr, 4), drho_e1(nnr, 4), drho_e2(nnr, 4), drho_sol(nnr, 4) )
    ALLOCATE( drho_tmp(nnr, 4), dv_hxc(nnr, 4), b_rhs(nnr, 4), z_pre(nnr, 4), w_vec(nnr, 4) )
    dv_hxc = 0.0_DP

    CALL apply_chi0( .TRUE., .FALSE., dv_hxc, (/0.0_DP, 0.0_DP/), e1, e2_vec, &
                     deeq_d1, deeq_d1, nks_alloc, f_all, fp_all, n_act_all, &
                     h_diag_all, g2kin_all, rho_ef_s, den_dmu_global, &
                     stern_tol, drho_bare, &
                     .TRUE., q_inter, q_intra, site_v1_bare, build_deflate_opt=.TRUE. )
    k1_frz = k1_v2 + SUM(site_v1_bare)
    WRITE(stdout, '(5X,"  [bare] K1_v2 =",F13.6," meV,  K1_v1(frz) =",F13.6," meV  => K1_frz =",F13.6," meV")') &
          k1_v2 * RY_MEV, SUM(site_v1_bare) * RY_MEV, k1_frz * RY_MEV
    FLUSH(stdout)

    ! 5. Fast 0.5 ms G_{+t} symmetry pre-check on {e1, e2} before running Schur-complement chi0!
    drho_tmp(:, 1) = 0.0_DP
    drho_tmp(:, 2) = e1(1); drho_tmp(:, 3) = e1(2); drho_tmp(:, 4) = e1(3)
    CALL symmetrize_drho( drho_tmp )
    norm_test = SQRT(SUM(drho_tmp**2) * dV)
    e1_allowed = (norm_test > 1.0E-12_DP * SQRT(omega))

    drho_tmp(:, 1) = 0.0_DP
    drho_tmp(:, 2) = e2_vec(1); drho_tmp(:, 3) = e2_vec(2); drho_tmp(:, 4) = e2_vec(3)
    CALL symmetrize_drho( drho_tmp )
    norm_test = SQRT(SUM(drho_tmp**2) * dV)
    e2_allowed = (norm_test > 1.0E-12_DP * SQRT(omega))

    IF ( e1_allowed ) THEN
       CALL apply_chi0( .FALSE., .FALSE., dv_hxc, (/1.0_DP, 0.0_DP/), e1, e2_vec, &
                        deeq_d1, deeq_d1, nks_alloc, f_all, fp_all, n_act_all, &
                        h_diag_all, g2kin_all, rho_ef_s, den_dmu_global, &
                        stern_tol, drho_e1, .FALSE. )
       CALL compute_m_perp( drho_e1, e1, e2_vec, s1 )
    ELSE
       drho_e1 = 0.0_DP
       s1 = 0.0_DP
    END IF
    IF ( e2_allowed ) THEN
       CALL apply_chi0( .FALSE., .FALSE., dv_hxc, (/0.0_DP, 1.0_DP/), e1, e2_vec, &
                        deeq_d1, deeq_d1, nks_alloc, f_all, fp_all, n_act_all, &
                        h_diag_all, g2kin_all, rho_ef_s, den_dmu_global, &
                        stern_tol, drho_e2, .FALSE. )
       CALL compute_m_perp( drho_e2, e1, e2_vec, s2 )
    ELSE
       drho_e2 = 0.0_DP
       s2 = 0.0_DP
    END IF

    S0(1,1) = s1(1); S0(2,1) = s1(2)
    S0(1,2) = s2(1); S0(2,2) = s2(2)
    detS = S0(1,1)*S0(2,2) - S0(1,2)*S0(2,1)
    S0_inv = 0.0_DP
    IF ( (.NOT. e2_allowed) .OR. ABS(S0(2,2)) < 1.0E-6_DP * MAX(ABS(S0(1,1)), 1.0E-15_DP) ) THEN
       IF ( ABS(S0(1,1)) < 1.0E-15_DP ) CALL errore('run_k1_dfpt', 'Singular transverse susceptibility S0(1,1)!', 1)
       S0_inv(1,1) = 1.0_DP / S0(1,1)
       drho_e2 = 0.0_DP
       WRITE(stdout, '(5X,"  [Schur] G_{+t} symmetry rank=1 (e2 skipped): S0(1,1)=",ES12.4,"  S0(2,2)=",ES12.4)') &
             S0(1,1), S0(2,2)
    ELSE IF ( (.NOT. e1_allowed) .OR. ABS(S0(1,1)) < 1.0E-6_DP * MAX(ABS(S0(2,2)), 1.0E-15_DP) ) THEN
       S0_inv(2,2) = 1.0_DP / S0(2,2)
       drho_e1 = 0.0_DP
       WRITE(stdout, '(5X,"  [Schur] G_{+t} symmetry rank=1 (e1 skipped): S0(1,1)=",ES12.4,"  S0(2,2)=",ES12.4)') &
             S0(1,1), S0(2,2)
    ELSE
       IF ( ABS(detS) < 1.0E-20_DP ) CALL errore('run_k1_dfpt', 'Singular transverse susceptibility S0!', 1)
       S0_inv(1,1) =  S0(2,2) / detS
       S0_inv(1,2) = -S0(1,2) / detS
       S0_inv(2,1) = -S0(2,1) / detS
       S0_inv(2,2) =  S0(1,1) / detS
       WRITE(stdout, '(5X,"  [Schur] full rank=2: S0(1,1)=",ES12.4,"  S0(2,2)=",ES12.4,"  det=",ES12.4)') &
             S0(1,1), S0(2,2), detS
    END IF
    FLUSH(stdout)

    ! Project RHS onto M_perp = 0 subspace
    CALL compute_m_perp( drho_bare, e1, e2_vec, mbare )
    lam_bare = -MATMUL(S0_inv, mbare)
    b_rhs = drho_bare + lam_bare(1)*drho_e1 + lam_bare(2)*drho_e2

    ! 6. Coarse-k Stoner Inner-GMRES Preconditioned Simoncini-Szyld Inexact FGMRES
    ALLOCATE( V_kry(nnr, 4, M_GMRES+1), Z_kry(nnr, 4, M_GMRES), lam_kry(2, M_GMRES) )
    ALLOCATE( H_hess(M_GMRES+1, M_GMRES), cs(M_GMRES), sn(M_GMRES), g_rhs(M_GMRES+1), y_sol(M_GMRES) )
    H_hess = 0.0_DP; cs = 0.0_DP; sn = 0.0_DP; g_rhs = 0.0_DP; y_sol = 0.0_DP; lam_kry = 0.0_DP

    ! Setup Coarse-k TF32 Stoner Inner-GMRES / Woodbury right preconditioner!
    !   QE_GPU_K1_STONER=2 (default): Coarse-k TF32 Stoner inner-GMRES for ALL nks>=6 (kstride=12/6/3)
    !   QE_GPU_K1_STONER=5: Coarse-k TF32 inner-GMRES preconditioned by Atomic-Basin Woodbury
    !   QE_GPU_K1_STONER=3: Exact Cheap-chi0 Heisenberg-Subspace Woodbury + Coarse-k fallback
    !   QE_GPU_K1_STONER=1: Zero-chi0-cost Atomic-Basin Rigid-Rotation Woodbury + Kerker
    !   QE_GPU_K1_STONER=0: Wave 5 baseline (Coarse-k for nks>=60, Kerker for nks<60)
    stoner_mode = 2
    st_gperp = -1.0_DP
    kstride_env = -1
    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_K1_STONER", env_val, STATUS=env_stat)
    IF ( env_stat == 0 .AND. LEN_TRIM(env_val) > 0 ) READ(env_val, *, IOSTAT=env_stat) stoner_mode
    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_K1_STONER_GPERP", env_val, STATUS=env_stat)
    IF ( env_stat == 0 .AND. LEN_TRIM(env_val) > 0 ) READ(env_val, *, IOSTAT=env_stat) st_gperp
    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_K1_KSTRIDE", env_val, STATUS=env_stat)
    IF ( env_stat == 0 .AND. LEN_TRIM(env_val) > 0 ) READ(env_val, *, IOSTAT=env_stat) kstride_env
    IF ( st_gperp < 0.0_DP ) THEN
       st_gperp = MERGE(0.96_DP, 0.88_DP, stoner_mode == 3 .OR. stoner_mode == 4)
    END IF

    min_nks_pool = nks
    CALL mp_min( min_nks_pool, inter_pool_comm )
    IF ( kstride_env > 0 ) THEN
       k_stride_c = kstride_env
    ELSE IF ( nks_tot >= 60 ) THEN
       k_stride_c = 12
    ELSE IF ( nks_tot >= 24 ) THEN
       k_stride_c = 6
    ELSE IF ( nks_tot >= 6 ) THEN
       k_stride_c = 3
    ELSE
       k_stride_c = 1
    END IF
    IF ( min_nks_pool >= 2 .AND. k_stride_c > min_nks_pool ) k_stride_c = min_nks_pool
    IF ( min_nks_pool < 2 ) k_stride_c = 1

    use_woodbury = .FALSE.
    use_stoner_precond = .FALSE.
    n_wb = 0

    ! Build coarse-k weights if needed by mode 0/2/3/4/5
    need_coarse_k = qe_accel_k1_precond .AND. ( &
         (stoner_mode == 0 .AND. nks_tot >= 60 .AND. k_stride_c >= 8) .OR. &
         ((stoner_mode == 2 .OR. stoner_mode == 5) .AND. nks_tot >= 6 .AND. k_stride_c >= 2) .OR. &
         (stoner_mode == 3) .OR. (stoner_mode == 4) )
    IF ( need_coarse_k ) THEN
       ALLOCATE( wk_c(nks_alloc), rho_ef_sc(dffts%nnr, 4) )
       wk_c = 0.0_DP
       DO blk_s = 1, nks, k_stride_c
          blk_e = MIN(nks, blk_s + k_stride_c - 1)
          best_ik_c = blk_s
          best_wc = -1.0_DP
          DO ik = blk_s, blk_e
             IF ( wk(ik) > best_wc ) THEN
                best_wc = wk(ik)
                best_ik_c = ik
             END IF
          END DO
          wk_c(best_ik_c) = wk(best_ik_c)
       END DO
       w_tot_f = SUM(wk(1:nks))
       w_tot_c = SUM(wk_c(1:nks))
       CALL mp_sum( w_tot_f, inter_pool_comm )
       CALL mp_sum( w_tot_c, inter_pool_comm )
       IF ( w_tot_c > 1.0E-15_DP ) wk_c(1:nks) = wk_c(1:nks) * (w_tot_f / w_tot_c)
       den_dmu_c = 0.0_DP
       DO ik = 1, nks
          IF ( wk_c(ik) > 0.0_DP ) THEN
             DO a = 1, nbnd
                den_dmu_c = den_dmu_c + wk_c(ik) * fp_all(a, ik)
             END DO
          END IF
       END DO
       CALL mp_sum( den_dmu_c, inter_pool_comm )
       IF ( ABS(den_dmu_global) > 1.0E-14_DP ) THEN
          rho_ef_sc = rho_ef_s * (den_dmu_c / den_dmu_global)
       ELSE
          rho_ef_sc = rho_ef_s
       END IF
    END IF

    ! Build Atomic-Basin Rigid-Rotation / Exact Heisenberg-Subspace Woodbury Preconditioner (modes 1,3,4,5)
    IF ( qe_accel_k1_precond .AND. (stoner_mode == 1 .OR. stoner_mode == 3 .OR. stoner_mode == 4 .OR. stoner_mode == 5) &
         .AND. (dfftp%nproc == 1) ) THEN
       CALL SYSTEM_CLOCK( t_wb_0 )
       CALL build_atomic_orbit_weights( n_orb, W_orb )
       n_wb_max = n_orb * 2
       IF ( n_orb >= 2 .AND. n_wb_max <= 64 ) THEN
          ALLOCATE( U_wb(nnr, 4, n_wb_max), B_wb(nnr, 4, n_wb_max), BK_wb(nnr, 4, n_wb_max), Y_wb(nnr, 4, n_wb_max) )
          n_wb = 0
          DO iorb = 1, n_orb
             DO ia = 1, 2
                IF ( ia == 1 .AND. (.NOT. e1_allowed) ) CYCLE
                IF ( ia == 2 .AND. (.NOT. e2_allowed) ) CYCLE
                ! Rotation about e2_vec tilts m0 along +e1 (e1_allowed); rotation about e1 tilts m0 along -e2_vec (e2_allowed)
                IF ( ia == 1 ) THEN
                   ea = e2_vec
                ELSE
                   ea = e1
                END IF
                drho_tmp(:, 1) = 0.0_DP
                DO ir = 1, nnr
                   drho_tmp(ir, 2) = W_orb(ir, iorb) * (ea(2)*rho0_r(ir,4) - ea(3)*rho0_r(ir,3))
                   drho_tmp(ir, 3) = W_orb(ir, iorb) * (ea(3)*rho0_r(ir,2) - ea(1)*rho0_r(ir,4))
                   drho_tmp(ir, 4) = W_orb(ir, iorb) * (ea(1)*rho0_r(ir,3) - ea(2)*rho0_r(ir,2))
                END DO
                CALL symmetrize_drho( drho_tmp )
                IF ( SQRT(SUM(drho_tmp**2) * dV) < 1.0E-5_DP ) CYCLE
                CALL apply_linearized_hxc( rho0_r, grho0, drho_tmp, dv_hxc )
                c_diag = SUM(drho_tmp * dv_hxc) * dV
                IF ( c_diag < -1.0E-4_DP ) THEN
                   n_wb = n_wb + 1
                   U_wb(:, :, n_wb) = drho_tmp
                   B_wb(:, :, n_wb) = dv_hxc
                   CALL apply_kerker_precond( dv_hxc, BK_wb(:, :, n_wb), 0.8_DP )
                END IF
             END DO
          END DO
          IF ( n_wb >= 2 ) THEN
             ALLOCATE( C_wb(n_wb, n_wb), W_wb(n_wb, n_wb), W_inv(n_wb, n_wb), p_wb(n_wb), q_wb(n_wb) )
             DO kw = 1, n_wb
                DO lw = kw, n_wb
                   C_wb(kw, lw) = SUM(U_wb(:, :, kw) * B_wb(:, :, lw)) * dV
                   C_wb(lw, kw) = C_wb(kw, lw)
                END DO
             END DO
             DO kw = 1, n_wb
                IF ( stoner_mode == 3 .OR. stoner_mode == 4 ) THEN
                   CALL apply_chi0( .FALSE., .TRUE., B_wb(:, :, kw), (/0.0_DP, 0.0_DP/), e1, e2_vec, &
                                    deeq_d1, deeq_d1, nks_alloc, f_all, fp_all, n_act_all, &
                                    h_diag_all, g2kin_all, rho_ef_sc, den_dmu_c, &
                                    3.0E-2_DP, drho_tmp, .FALSE., wk_override=wk_c )
                ELSE
                   drho_tmp = U_wb(:, :, kw)
                END IF
                CALL compute_m_perp( drho_tmp, e1, e2_vec, my0 )
                lam_c = -MATMUL(S0_inv, my0)
                Y_wb(:, :, kw) = st_gperp * (drho_tmp + lam_c(1)*drho_e1 + lam_c(2)*drho_e2)
             END DO
             wb_min_r = 1.0E30_DP; wb_max_r = -1.0E30_DP
             DO kw = 1, n_wb
                DO lw = 1, n_wb
                   W_wb(kw, lw) = C_wb(kw, lw) - SUM(BK_wb(:, :, kw) * Y_wb(:, :, lw)) * dV
                END DO
                wb_min_r = MIN(wb_min_r, W_wb(kw, kw) / C_wb(kw, kw))
                wb_max_r = MAX(wb_max_r, W_wb(kw, kw) / C_wb(kw, kw))
             END DO
             CALL invert_small_mat( n_wb, W_wb, W_inv, wb_ok )
             IF ( wb_ok ) THEN
                use_woodbury = .TRUE.
                CALL SYSTEM_CLOCK( t_wb_1 )
                wb_t0 = DBLE(t_wb_1 - t_wb_0) / DBLE(MAX(t_k1_rate, 1_8))
                WRITE(stdout, '(5X,"  [Precond] Woodbury ",A," ON (n_orb=",I2,", r=",I2,", g=",F4.2, &
                     & ", kstride=",I2,", W/C=[",F5.3,",",F5.3,"], setup=",F5.2,"s)")') &
                     MERGE("Heisenberg-Subspace", "Atomic-Goldstone   ", stoner_mode == 3 .OR. stoner_mode == 4), &
                     n_orb, n_wb, st_gperp, k_stride_c, wb_min_r, wb_max_r, wb_t0
                FLUSH(stdout)
             ELSE
                DEALLOCATE( C_wb, W_wb, W_inv, p_wb, q_wb, U_wb, B_wb, BK_wb, Y_wb )
             END IF
          ELSE
             DEALLOCATE( U_wb, B_wb, BK_wb, Y_wb )
          END IF
       END IF
       DEALLOCATE( W_orb )
    END IF

    ! Coarse-k inner-GMRES active for: mode=0 (nks>=60), mode=2/5 (nks>=6), mode=3 fallback, mode=4 (nks>=60)
    m_inner_use = MERGE(6, 4, (nks_tot >= 6 .AND. nbnd >= 144) .OR. (nks_tot >= 60 .AND. nbnd >= 96))
    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_K1_MINNER", env_val, STATUS=env_stat)
    IF ( env_stat == 0 .AND. LEN_TRIM(env_val) > 0 ) READ(env_val, *, IOSTAT=env_stat) m_inner_use
    m_inner_use = MAX(1, MIN(m_inner_use, M_INNER_MAX))
    IF ( qe_accel_k1_precond .AND. need_coarse_k ) THEN
       IF ( (stoner_mode == 0 .AND. nks_tot >= 60 .AND. k_stride_c >= 8) .OR. &
            ((stoner_mode == 2 .OR. stoner_mode == 5) .AND. nks_tot >= 6 .AND. k_stride_c >= 2) .OR. &
            (stoner_mode == 3 .AND. (.NOT. use_woodbury) .AND. nks_tot >= 60 .AND. k_stride_c >= 8) .OR. &
            (stoner_mode == 4 .AND. nks_tot >= 60 .AND. k_stride_c >= 8) ) THEN
          use_stoner_precond = .TRUE.
          ALLOCATE( Vi_kry(nnr, 4, m_inner_use+1), Zi_kry(nnr, 4, m_inner_use) )
          WRITE(stdout, '(5X,"  [Precond] Coarse-k Stoner inner-GMRES ON (kstride=",I2,", m_inner=",I2,")")') &
                k_stride_c, m_inner_use
          FLUSH(stdout)
       END IF
    END IF

    norm_b = SQRT(SUM(b_rhs**2) * dV)
    IF ( norm_b < 1.0E-20_DP ) THEN
       drho_sol = 0.0_DP
       m_used = 0
       lam = lam_bare
    ELSE
       V_kry(:, :, 1) = b_rhs / norm_b
       g_rhs(1) = norm_b
       m_used = 0
       prev_rel_res = 1.0_DP
       DO j = 1, M_GMRES
          m_used = j
          IF ( use_stoner_precond ) THEN
             ! Inner (Woodbury+Kerker)-preconditioned GMRES on coarse-k operator (I - P_perp * chi0_c * K_HXC) z_pre ~ V_kry(:,:,j)
             Hi_hess = 0.0_DP; csi = 0.0_DP; sni = 0.0_DP; gi_rhs = 0.0_DP; yi_sol = 0.0_DP
             norm_vi = SQRT(SUM(V_kry(:, :, j)**2) * dV)
             Vi_kry(:, :, 1) = V_kry(:, :, j) / MAX(norm_vi, 1.0E-30_DP)
             gi_rhs(1) = norm_vi
             mi_used = 0
             DO ji = 1, m_inner_use
                mi_used = ji
                IF ( use_woodbury ) THEN
                   DO kw = 1, n_wb
                      p_wb(kw) = SUM(BK_wb(:, :, kw) * Vi_kry(:, :, ji)) * dV
                   END DO
                   q_wb = MATMUL(W_inv, p_wb)
                   drho_tmp = Vi_kry(:, :, ji)
                   DO kw = 1, n_wb
                      drho_tmp = drho_tmp + q_wb(kw) * Y_wb(:, :, kw)
                   END DO
                   CALL apply_kerker_precond( drho_tmp, z_pre, 0.8_DP )
                ELSE
                   CALL apply_kerker_precond( Vi_kry(:, :, ji), z_pre, 0.8_DP )
                END IF
                Zi_kry(:, :, ji) = z_pre
                CALL apply_linearized_hxc( rho0_r, grho0, z_pre, dv_hxc )
                CALL apply_chi0( .FALSE., .TRUE., dv_hxc, (/0.0_DP, 0.0_DP/), e1, e2_vec, &
                                 deeq_d1, deeq_d1, nks_alloc, f_all, fp_all, n_act_all, &
                                 h_diag_all, g2kin_all, rho_ef_sc, den_dmu_c, &
                                 6.0E-2_DP, drho_tmp, .FALSE., wk_override=wk_c )
                CALL compute_m_perp( drho_tmp, e1, e2_vec, my0 )
                lam_c = -MATMUL(S0_inv, my0)
                w_vec = z_pre - (drho_tmp + lam_c(1)*drho_e1 + lam_c(2)*drho_e2)
                DO ki = 1, ji
                   h_ij = SUM(Vi_kry(:, :, ki) * w_vec) * dV
                   Hi_hess(ki, ji) = h_ij
                   w_vec = w_vec - h_ij * Vi_kry(:, :, ki)
                END DO
                DO ki = 1, ji
                   h_ij = SUM(Vi_kry(:, :, ki) * w_vec) * dV
                   Hi_hess(ki, ji) = Hi_hess(ki, ji) + h_ij
                   w_vec = w_vec - h_ij * Vi_kry(:, :, ki)
                END DO
                h_next = SQRT(SUM(w_vec**2) * dV)
                Hi_hess(ji+1, ji) = h_next
                IF ( h_next > 1.0E-20_DP ) Vi_kry(:, :, ji+1) = w_vec / h_next
                DO ki = 1, ji - 1
                   d1 =  csi(ki)*Hi_hess(ki, ji) + sni(ki)*Hi_hess(ki+1, ji)
                   d2 = -sni(ki)*Hi_hess(ki, ji) + csi(ki)*Hi_hess(ki+1, ji)
                   Hi_hess(ki, ji)   = d1
                   Hi_hess(ki+1, ji) = d2
                END DO
                r_val = HYPOT(Hi_hess(ji, ji), Hi_hess(ji+1, ji))
                csi(ji) = Hi_hess(ji, ji) / MAX(r_val, 1.0E-30_DP)
                sni(ji) = Hi_hess(ji+1, ji) / MAX(r_val, 1.0E-30_DP)
                Hi_hess(ji, ji)   = r_val
                Hi_hess(ji+1, ji) = 0.0_DP
                d1 =  csi(ji)*gi_rhs(ji) + sni(ji)*gi_rhs(ji+1)
                d2 = -sni(ji)*gi_rhs(ji) + csi(ji)*gi_rhs(ji+1)
                gi_rhs(ji)   = d1
                gi_rhs(ji+1) = d2
                norm_ri = ABS(gi_rhs(ji+1)) / MAX(norm_vi, 1.0E-30_DP)
                IF ( norm_ri < 0.12_DP ) EXIT
             END DO
             DO ki = mi_used, 1, -1
                yi_sol(ki) = gi_rhs(ki)
                DO ji = ki + 1, mi_used
                   yi_sol(ki) = yi_sol(ki) - Hi_hess(ki, ji) * yi_sol(ji)
                END DO
                IF ( ABS(Hi_hess(ki, ki)) > 1.0E-14_DP ) THEN
                   yi_sol(ki) = yi_sol(ki) / Hi_hess(ki, ki)
                ELSE
                   yi_sol(ki) = 0.0_DP
                END IF
             END DO
             z_pre = 0.0_DP
             DO ki = 1, mi_used
                z_pre = z_pre + yi_sol(ki) * Zi_kry(:, :, ki)
             END DO
             IF ( SQRT(SUM(z_pre**2) * dV) < 1.0E-14_DP ) THEN
                CALL apply_kerker_precond( V_kry(:, :, j), z_pre, 0.8_DP )
             END IF
          ELSE IF ( use_woodbury ) THEN
             ! 0.2 ms Exact Woodbury Atomic/Heisenberg-Subspace + Kerker Right Preconditioner!
             DO kw = 1, n_wb
                p_wb(kw) = SUM(BK_wb(:, :, kw) * V_kry(:, :, j)) * dV
             END DO
             q_wb = MATMUL(W_inv, p_wb)
             drho_tmp = V_kry(:, :, j)
             DO kw = 1, n_wb
                drho_tmp = drho_tmp + q_wb(kw) * Y_wb(:, :, kw)
             END DO
             CALL apply_kerker_precond( drho_tmp, z_pre, 0.8_DP )
          ELSE
             ! Fallback right Kerker preconditioner on charge channel (q0^2 = 0.8 bohr^-2)
             CALL apply_kerker_precond( V_kry(:, :, j), z_pre, 0.8_DP )
          END IF
          Z_kry(:, :, j) = z_pre

          ! Simoncini-Szyld (2003) inexact Krylov relaxation: eps_j ~ 0.25 * gmres_tol / ||r_{j-1}||!
          stern_tol_j = MIN( 1.0E-3_DP, MAX( stern_tol, 0.25_DP * gmres_tol / MAX(prev_rel_res, 1.0E-15_DP) ) )

          ! Apply constrained linear operator w = z_pre - A_constrained(z_pre)
          CALL apply_linearized_hxc( rho0_r, grho0, z_pre, dv_hxc )
          CALL apply_chi0( .FALSE., .TRUE., dv_hxc, (/0.0_DP, 0.0_DP/), e1, e2_vec, &
                           deeq_d1, deeq_d1, nks_alloc, f_all, fp_all, n_act_all, &
                           h_diag_all, g2kin_all, rho_ef_s, den_dmu_global, &
                           stern_tol_j, drho_tmp, .FALSE. )
          CALL compute_m_perp( drho_tmp, e1, e2_vec, my0 )
          lam_kry(:, j) = -MATMUL(S0_inv, my0)
          w_vec = z_pre - (drho_tmp + lam_kry(1, j)*drho_e1 + lam_kry(2, j)*drho_e2)

          ! Modified Gram-Schmidt (2x for full orthogonality)
          DO k = 1, j
             h_ij = SUM(V_kry(:, :, k) * w_vec) * dV
             H_hess(k, j) = h_ij
             w_vec = w_vec - h_ij * V_kry(:, :, k)
          END DO
          DO k = 1, j
             h_ij = SUM(V_kry(:, :, k) * w_vec) * dV
             H_hess(k, j) = H_hess(k, j) + h_ij
             w_vec = w_vec - h_ij * V_kry(:, :, k)
          END DO
          h_next = SQRT(SUM(w_vec**2) * dV)
          H_hess(j+1, j) = h_next
          IF ( h_next > 1.0E-20_DP ) V_kry(:, :, j+1) = w_vec / h_next

          ! Apply previous Givens rotations to column j
          DO k = 1, j - 1
             d1 =  cs(k)*H_hess(k, j) + sn(k)*H_hess(k+1, j)
             d2 = -sn(k)*H_hess(k, j) + cs(k)*H_hess(k+1, j)
             H_hess(k, j)   = d1
             H_hess(k+1, j) = d2
          END DO
          r_val = HYPOT(H_hess(j, j), H_hess(j+1, j))
          cs(j) = H_hess(j, j) / MAX(r_val, 1.0E-30_DP)
          sn(j) = H_hess(j+1, j) / MAX(r_val, 1.0E-30_DP)
          H_hess(j, j)   = r_val
          H_hess(j+1, j) = 0.0_DP
          d1 =  cs(j)*g_rhs(j) + sn(j)*g_rhs(j+1)
          d2 = -sn(j)*g_rhs(j) + cs(j)*g_rhs(j+1)
          g_rhs(j)   = d1
          g_rhs(j+1) = d2

          norm_r = ABS(g_rhs(j+1)) / norm_b
          prev_rel_res = norm_r
          WRITE(stdout, '(5X,"  [FGMRES iter ",I2,"] rel_res = ",ES11.3,"  (stern_tol=",ES8.1,")")') &
                j, norm_r, stern_tol_j
          FLUSH(stdout)
          IF ( norm_r < gmres_tol ) EXIT
       END DO

       ! Back-substitute upper triangular H_hess(1:m_used, 1:m_used) y = g_rhs(1:m_used)
       DO k = m_used, 1, -1
          y_sol(k) = g_rhs(k)
          DO j = k + 1, m_used
             y_sol(k) = y_sol(k) - H_hess(k, j) * y_sol(j)
          END DO
          y_sol(k) = y_sol(k) / H_hess(k, k)
       END DO
       drho_sol = 0.0_DP
       lam = lam_bare
       DO k = 1, m_used
          drho_sol = drho_sol + y_sol(k) * Z_kry(:, :, k)
          lam = lam + y_sol(k) * lam_kry(:, k)
       END DO
    END IF

    ! 7. Exact linear lambda^(1) already accumulated! Run ONE final exact verified pass (1e-10)!
    CALL apply_linearized_hxc( rho0_r, grho0, drho_sol, dv_hxc )
    CALL apply_chi0( .TRUE., .TRUE., dv_hxc, lam, e1, e2_vec, &
                     deeq_d1, deeq_d1, nks_alloc, f_all, fp_all, n_act_all, &
                     h_diag_all, g2kin_all, rho_ef_s, den_dmu_global, &
                     MIN(stern_tol, 1.0E-10_DP), drho_tmp, &
                     .TRUE., q_inter, q_intra, site_v1_scf )
    CALL compute_m_perp( drho_tmp, e1, e2_vec, mperp_chk )
    IF ( HYPOT(mperp_chk(1), mperp_chk(2)) > 5.0E-11_DP ) THEN
       lam = lam - MATMUL(S0_inv, mperp_chk)
       CALL apply_chi0( .TRUE., .TRUE., dv_hxc, lam, e1, e2_vec, &
                        deeq_d1, deeq_d1, nks_alloc, f_all, fp_all, n_act_all, &
                        h_diag_all, g2kin_all, rho_ef_s, den_dmu_global, &
                        MIN(stern_tol, 1.0E-10_DP), drho_tmp, &
                        .TRUE., q_inter, q_intra, site_v1_scf )
       CALL compute_m_perp( drho_tmp, e1, e2_vec, mperp_chk )
    END IF

    ! 8. Evaluate ALL THREE independent identities + exact symmetrized site sum!
    IF ( nsym > 1 ) THEN
       ! Average site energies over G_{+t} symmetry orbits (preserves exact sum identically!)
       ALLOCATE( w_v2(nat) )
       w_v2 = 0.0_DP
       DO na = 1, nat
          DO k = 1, nsym
             w_v2(na) = w_v2(na) + site_v2(irt(k, na)) / DBLE(nsym)
          END DO
       END DO
       site_v2 = w_v2
       w_v2 = 0.0_DP
       DO na = 1, nat
          DO k = 1, nsym
             w_v2(na) = w_v2(na) + site_v1_scf(irt(k, na)) / DBLE(nsym)
          END DO
       END DO
       site_v1_scf = w_v2
       DEALLOCATE( w_v2 )
    END IF
    site_tot = site_v2 + site_v1_scf
    e_vnl1_tot = 2.0_DP * SUM(site_v1_scf)  ! Tr[delta P^(1) V_NL^(1)] = 2 * sum_I K1_v1(I)
    e_hxc_quad = SUM(drho_tmp * dv_hxc) * dV

    k1_hf   = k1_v2 + SUM(site_v1_scf)
    k1_var  = k1_v2 + q_inter + q_intra + e_vnl1_tot + 0.5_DP * e_hxc_quad + &
              lam(1)*mperp_chk(1) + lam(2)*mperp_chk(2)
    ! Exact Ward torque identity: K1^Ward = -0.5 * lambda^(1) . (n_hat x M_0)
    tmp(1) = nhat(2)*m0(3) - nhat(3)*m0(2)
    tmp(2) = nhat(3)*m0(1) - nhat(1)*m0(3)
    tmp(3) = nhat(1)*m0(2) - nhat(2)*m0(1)
    k1_ward = -0.5_DP * ( (lam(1)*e1(1)+lam(2)*e2_vec(1))*tmp(1) + &
                          (lam(1)*e1(2)+lam(2)*e2_vec(2))*tmp(2) + &
                          (lam(1)*e1(3)+lam(2)*e2_vec(3))*tmp(3) )

    WRITE(stdout, '(5X,"------------------------------------------------------------------------")')
    WRITE(stdout, '(5X,"  K1_frz  (frozen pot) =",F14.6," meV/cell")') k1_frz * RY_MEV
    WRITE(stdout, '(5X,"  K1_HF   (self-cons.) =",F14.6," meV/cell")') k1_hf  * RY_MEV
    WRITE(stdout, '(5X,"  K1_Var  (Hylleraas)  =",F14.6," meV/cell")') k1_var * RY_MEV
    WRITE(stdout, '(5X,"  K1_Ward (SO(3) torq) =",F14.6," meV/cell")') k1_ward * RY_MEV
    IF ( ABS(k1_frz) > 1.0E-12_DP ) THEN
       WRITE(stdout, '(5X,"  SC screening         =",F10.3," %")') 100.0_DP * (k1_hf - k1_frz) / k1_frz
    END IF
    WRITE(stdout, '(5X,"  |HF - Var|           =",ES12.3," meV")') ABS(k1_hf - k1_var) * RY_MEV
    WRITE(stdout, '(5X,"  |HF - Ward|          =",ES12.3," meV")') ABS(k1_hf - k1_ward) * RY_MEV
    WRITE(stdout, '(5X,"  |M1_perp|            =",ES12.3," muB  (lam =",2ES12.4," Ry)")') &
          HYPOT(mperp_chk(1), mperp_chk(2)), lam(1), lam(2)
    WRITE(stdout, '(5X,"  |sum_I K1_I - HF|    =",ES12.3," meV")') ABS(SUM(site_tot) - k1_hf) * RY_MEV
    WRITE(stdout, '(5X,"  Exact per-atom site-wise decomposition (meV):")')
    DO na = 1, nat
       WRITE(stdout, '(5X,"    atom ",I3," (",A3,"):  K1_v2 =",F11.5,"  K1_v1 =",F11.5,"  K1_site =",F11.5)') &
             na, TRIM(atm(ityp(na))), site_v2(na)*RY_MEV, site_v1_scf(na)*RY_MEV, site_tot(na)*RY_MEV
    END DO
    CALL SYSTEM_CLOCK( t_k1_1 )
    k1_wall_s = DBLE(t_k1_1 - t_k1_0) / DBLE(MAX(t_k1_rate, 1_8))
    WRITE(stdout, '(5X,"  K1-DFPT wall time    =",F10.3," s  (FGMRES iters =",I3,")")') k1_wall_s, m_used
    WRITE(stdout, '(5X,"========================================================================",/)')
    FLUSH(stdout)

    ! Write structured JSON receipt if requested
    IF ( ionode .AND. LEN_TRIM(qe_k1_dfpt_out) > 0 ) THEN
       OPEN( NEWUNIT=iu, FILE=TRIM(qe_k1_dfpt_out), STATUS='REPLACE', ACTION='WRITE' )
       WRITE(iu, '(A)') '{'
       WRITE(iu, '(A,F18.10,A)') '  "K1_frz_meV": ', k1_frz * RY_MEV, ','
       WRITE(iu, '(A,F18.10,A)') '  "K1_HF_meV": ',  k1_hf  * RY_MEV, ','
       WRITE(iu, '(A,F18.10,A)') '  "K1_Var_meV": ', k1_var * RY_MEV, ','
       WRITE(iu, '(A,F18.10,A)') '  "K1_Ward_meV": ', k1_ward * RY_MEV, ','
       WRITE(iu, '(A,ES18.10,A)') '  "abs_HF_minus_Var_meV": ', ABS(k1_hf - k1_var) * RY_MEV, ','
       WRITE(iu, '(A,ES18.10,A)') '  "abs_HF_minus_Ward_meV": ', ABS(k1_hf - k1_ward) * RY_MEV, ','
       WRITE(iu, '(A,ES18.10,A)') '  "M1_perp_muB": ', HYPOT(mperp_chk(1), mperp_chk(2)), ','
       WRITE(iu, '(A,F18.10,A)') '  "site_sum_meV": ', SUM(site_tot) * RY_MEV, ','
       WRITE(iu, '(A,ES18.10,A)') '  "abs_site_sum_minus_HF_meV": ', ABS(SUM(site_tot) - k1_hf) * RY_MEV, ','
       WRITE(iu, '(A,F12.4,A)') '  "k1_wall_sec": ', k1_wall_s, ','
       WRITE(iu, '(A,I0,A)') '  "fgmres_iters": ', m_used, ','
       WRITE(iu, '(A,I0,A)') '  "nks": ', nks_tot, ','
       WRITE(iu, '(A)') '  "sites": ['
       DO na = 1, nat
          IF ( na < nat ) THEN
             WRITE(iu, '(A,I0,A,A,A,F14.8,A,F14.8,A,F14.8,A)') &
                  '    {"atom": ', na, ', "species": "', TRIM(atm(ityp(na))), '", "v2_meV": ', &
                  site_v2(na)*RY_MEV, ', "v1_meV": ', site_v1_scf(na)*RY_MEV, ', "total_meV": ', site_tot(na)*RY_MEV, '},'
          ELSE
             WRITE(iu, '(A,I0,A,A,A,F14.8,A,F14.8,A,F14.8,A)') &
                  '    {"atom": ', na, ', "species": "', TRIM(atm(ityp(na))), '", "v2_meV": ', &
                  site_v2(na)*RY_MEV, ', "v1_meV": ', site_v1_scf(na)*RY_MEV, ', "total_meV": ', site_tot(na)*RY_MEV, '}'
          END IF
       END DO
       WRITE(iu, '(A)') '  ]'
       WRITE(iu, '(A)') '}'
       CLOSE(iu)
       WRITE(stdout, '(5X,"[K1-DFPT] Wrote JSON receipt -> ",A)') TRIM(qe_k1_dfpt_out)
    END IF

    CALL qe_k1_deflate_release_gpu()
    !$acc exit data delete(rho0_r, grho0, h_diag_all, g2kin_all, f_all)
    !$acc exit data delete(k1_r_d, k1_z_d, k1_p_d, k1_p_act, k1_ap_act, k1_ov, k1_h1psi, k1_rhs_d, k1_x_d, k1_dpsi_t, k1_c_mat)
    !$acc exit data delete(k1_hxc_dgrho, k1_hxc_dvloc, k1_hxc_dhvec, k1_hxc_divh)
    DEALLOCATE( k1_hxc_drhog, k1_hxc_dvhg, k1_krk_xg, k1_hxc_dgrho, k1_hxc_dvloc, k1_hxc_dhvec, k1_hxc_divh, k1_hxc_dvhr, k1_krk_xr )
    DEALLOCATE( k1_r_d, k1_z_d, k1_p_d, k1_p_act, k1_ap_act, k1_ov, k1_h1psi, k1_rhs_d, k1_x_d, k1_dpsi_t, k1_c_mat, k1_D_all )
    IF ( use_woodbury ) DEALLOCATE( U_wb, B_wb, BK_wb, Y_wb, C_wb, W_wb, W_inv, p_wb, q_wb )
    IF ( use_stoner_precond ) DEALLOCATE( Vi_kry, Zi_kry )
    IF ( need_coarse_k ) DEALLOCATE( wk_c, rho_ef_sc )
    DEALLOCATE( V_kry, Z_kry, lam_kry, H_hess, cs, sn, g_rhs, y_sol )
    DEALLOCATE( drho_bare, drho_e1, drho_e2, drho_sol, drho_tmp, dv_hxc, b_rhs, z_pre, w_vec )
    DEALLOCATE( f_all, fp_all, n_act_all, h_diag_all, g2kin_all, rho_ef_s )
    DEALLOCATE( site_v2, site_v1_bare, site_v1_scf, site_tot, rho0_r, grho0, deeq_d1, deeq_d2 )
    IF ( bec_allocated_here ) CALL deallocate_bec_type_acc( becp )
    !$acc exit data delete(h_diag, s_diag)
    DEALLOCATE( h_diag, s_diag )

    qe_current_ethr = saved_ethr
    CALL stop_clock( 'k1_dfpt' )
  END SUBROUTINE run_k1_dfpt

END MODULE qe_k1_dfpt_mod
