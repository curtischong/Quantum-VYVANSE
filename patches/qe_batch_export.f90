! Copyright (C) 2026 Quantum-VYVANSE True Tensor-Batched DFT Engine
!
! Exports an initialized Quantum ESPRESSO PWscf state (after iosys/setup/init_run)
! to a flat little-endian binary stream (`VYV2`) so the CUDA batched-B Kohn-Sham
! SCF & DFPT engine can pack B systems onto a single GPU with exact QE physics parity
! across NC, USPP/doublegrid, collinear, noncollinear+SOC, and hybrid EXX (HSE06/PBE0).

MODULE qe_batch_export_mod
  USE, INTRINSIC :: ISO_C_BINDING, ONLY : C_INT32_T, C_DOUBLE, C_DOUBLE_COMPLEX
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: run_pwscf_export

CONTAINS

  SUBROUTINE run_pwscf_export( bin_path, exit_status )
    USE kinds,                ONLY : DP
    USE constants,            ONLY : fpi, e2
    USE io_global,            ONLY : stdout, ionode
    USE io_files,             ONLY : nwordwfc, iunwfc
    USE buffers,              ONLY : get_buffer
    USE cell_base,            ONLY : alat, omega, tpiba, tpiba2, at, bg
    USE ions_base,            ONLY : nat, nsp, ityp, tau, zv, amass
    USE atom,                 ONLY : rgrid, msh
    USE start_k,              ONLY : nk1, nk2, nk3, k1, k2, k3
    USE fft_base,             ONLY : dfftp, dffts
    USE gvect,                ONLY : ngm, gstart, g, gg, mill, igtongl, ngl, gl, gcutm, ecutrho
    USE gvecs,                ONLY : ngms, doublegrid
    USE gvecw,                ONLY : ecutwfc
    USE klist,                ONLY : nks, xk, wk, ngk, igk_k, nelec, lgauss, degauss, ngauss
    USE wvfct,                ONLY : nbnd, npwx
    USE lsda_mod,             ONLY : nspin, isk
    USE noncollin_module,     ONLY : noncolin, domag, lspinorb, npol, colin_mag, lsign, ux
    USE uspp,                 ONLY : nkb, okvan, ofsbeta, deeq, deeq_nc, &
                                     dvan, dvan_so, qq_nt, qq_so, &
                                     indv, nhtol, nhtolm, nlx, lpx, lpl, ap
    USE uspp_param,           ONLY : nhm, nh, upf, lmaxq, nbetam, lmaxkb
    USE upf_params,           ONLY : lqmax
    USE qrad_mod,             ONLY : dq, tab_qrad, init_tab_qrad
    USE beta_mod,             ONLY : init_tab_beta, interp_beta
    USE vloc_mod,             ONLY : init_tab_vloc, vloc_of_g
    USE vlocal,               ONLY : strf, vloc
    USE scf,                  ONLY : rho, rho_core, rhog_core, vltot, vrs
    USE wavefunctions,        ONLY : evc
    USE control_flags,        ONLY : tr2, mixing_beta, niter, nmix, gamma_only, use_gpu
    USE check_stop,           ONLY : check_stop_init
    USE qmmm,                 ONLY : qmmm_initialization, qmmm_update_positions
    USE symm_base,            ONLY : nsym, s, sr, invs, ft, t_rev, sname, irt, d1, d2, d3
    USE rhoc_mod,             ONLY : init_tab_rhc, interp_rhc
    USE rhoat_mod,            ONLY : init_tab_rhoat, interp_rhoat
    USE mp_bands,             ONLY : intra_bgrp_comm
    USE xc_lib,               ONLY : xclib_get_ID, xclib_dft_is, xclib_get_exx_fraction, &
                                     get_screening_parameter, get_gau_parameter
    USE exx_base,             ONLY : nq1, nq2, nq3, nqs, nkqs, xkq_collect, &
                                     index_xkq, index_xk, index_sym, rir, d_spin, &
                                     exxdiv, grid_factor, x_gamma_extrapolation, &
                                     use_regularization, yukawa, erfc_scrlen, erf_scrlen, &
                                     gau_scrlen, exx_divergence, exx_set_symm
    USE qe_gpu_accel_mod,     ONLY : qe_accel_init_env, qe_accel_evc_cache
    USE qe_gpu_wrappers,      ONLY : init_us_2_sp_acc, qe_call_evc_cache_get

    IMPLICIT NONE

    CHARACTER(LEN=*), INTENT(IN)  :: bin_path
    INTEGER,          INTENT(OUT) :: exit_status

    REAL(DP), EXTERNAL :: ewald

    INTEGER(C_INT32_T) :: hdr_i(48)
    REAL(C_DOUBLE)     :: hdr_d(36)
    INTEGER(C_INT32_T) :: us_hdr(8), exx_hdr_i(8), dfpt_hdr_i(16)
    REAL(C_DOUBLE)     :: exx_hdr_d(8)
    INTEGER :: u, ik, nt, isym, ios, cache_ok, ig, ih, jh, ijh, iq, ir, ierr_tab
    INTEGER :: mx_lpl, nqxq, nb_tri, nh_tri, ap_n1, nqx_dfpt, nqx_rhc_exp, has_nlcc
    INTEGER(C_INT32_T) :: i32_tmp
    REAL(DP) :: ewld_val, exx_frac, exx_div_val, qmax_dfpt, qq_val, rr_val, v0_sr
    INTEGER(C_INT32_T), ALLOCATABLE :: ityp32(:), nh32(:), ofs32(:), nlcc32(:), nbeta32(:)
    INTEGER(C_INT32_T), ALLOCATABLE :: igtongl32(:), mill32(:,:), ngk32(:), isk32(:), igk32(:,:)
    INTEGER(C_INT32_T), ALLOCATABLE :: s32(:,:,:), invs32(:), trev32(:), isinv32(:)
    INTEGER(C_INT32_T), ALLOCATABLE :: tvanp32(:), indv32(:,:), nhtol32(:,:), nhtolm32(:,:), lpx32(:,:), lpl32(:,:,:)
    INTEGER(C_INT32_T), ALLOCATABLE :: ixkq32(:,:), ixk32(:), isym32(:), rir32(:,:), irt32(:,:)
    REAL(C_DOUBLE), ALLOCATABLE :: rhocg_at(:,:), rhocg_1(:), rhoat_at(:,:), qmod(:), ylmk0(:,:)
    REAL(C_DOUBLE), ALLOCATABLE :: qgrid_dfpt(:), q2grid_dfpt(:), tab_beta_exp(:,:,:)
    REAL(C_DOUBLE), ALLOCATABLE :: tab_vloc_exp(:,:), vloc_tmp(:), tab_rhc_exp(:,:), aux_r(:), dpqq_exp(:,:,:,:)
    COMPLEX(C_DOUBLE_COMPLEX), ALLOCATABLE :: vkb_sp_tmp(:,:,:), evc_h(:,:), qgm0(:,:,:)
    LOGICAL :: is_hyb

    exit_status = 0

    CALL qmmm_initialization()
    CALL iosys()
    CALL check_stop_init()
    CALL setup()
    CALL qmmm_update_positions()
    CALL init_run()

    is_hyb = xclib_dft_is('hybrid')

    ewld_val = ewald( alat, nat, nsp, ityp, zv, at, bg, tau, &
                      omega, g, gg, ngm, gcutm, gstart, gamma_only, strf )

    !$acc update self( deeq_nc ) IF_PRESENT
    !$acc update self( deeq ) IF_PRESENT

    hdr_i = 0
    hdr_i(1)  = INT(Z'56595631', C_INT32_T)  ! 'VYV1' magic
    hdr_i(2)  = 4                            ! format version 4 (USPP + EXX + DFPT radial tables + atomic charge)
    hdr_i(3)  = dfftp%nr1
    hdr_i(4)  = dfftp%nr2
    hdr_i(5)  = dfftp%nr3
    hdr_i(6)  = dfftp%nr1x
    hdr_i(7)  = dfftp%nr2x
    hdr_i(8)  = dfftp%nr3x
    hdr_i(9)  = dfftp%nnr
    hdr_i(10) = dffts%nr1
    hdr_i(11) = dffts%nr2
    hdr_i(12) = dffts%nr3
    hdr_i(13) = dffts%nr1x
    hdr_i(14) = dffts%nr2x
    hdr_i(15) = dffts%nr3x
    hdr_i(16) = dffts%nnr
    hdr_i(17) = ngm
    hdr_i(18) = ngms
    hdr_i(19) = gstart
    hdr_i(20) = ngl
    hdr_i(21) = nat
    hdr_i(22) = nsp
    hdr_i(23) = nspin
    hdr_i(24) = npol
    hdr_i(25) = MERGE(1, 0, domag)
    hdr_i(26) = MERGE(1, 0, noncolin)
    hdr_i(27) = MERGE(1, 0, lspinorb)
    hdr_i(28) = MERGE(1, 0, okvan)
    hdr_i(29) = MERGE(1, 0, gamma_only)
    hdr_i(30) = MERGE(1, 0, doublegrid)
    hdr_i(31) = nks
    hdr_i(32) = npwx
    hdr_i(33) = nbnd
    hdr_i(34) = nkb
    hdr_i(35) = nhm
    hdr_i(36) = MERGE(1, 0, lgauss)
    hdr_i(37) = ngauss
    hdr_i(38) = niter
    hdr_i(39) = nmix
    hdr_i(40) = nsym
    hdr_i(41) = xclib_get_ID('LDA', 'EXCH')
    hdr_i(42) = xclib_get_ID('LDA', 'CORR')
    hdr_i(43) = xclib_get_ID('GGA', 'EXCH')
    hdr_i(44) = xclib_get_ID('GGA', 'CORR')
    hdr_i(45) = MERGE(1, 0, is_hyb)
    hdr_i(46) = colin_mag
    hdr_i(47) = MERGE(1, 0, lsign)

    hdr_d = 0.0_C_DOUBLE
    hdr_d(1)  = alat
    hdr_d(2)  = omega
    hdr_d(3)  = tpiba
    hdr_d(4)  = tpiba2
    hdr_d(5)  = nelec
    hdr_d(6)  = degauss
    hdr_d(7)  = tr2
    hdr_d(8)  = mixing_beta
    hdr_d(9)  = ewld_val
    hdr_d(10) = ecutwfc
    hdr_d(11) = ecutrho
    hdr_d(12) = gcutm
    hdr_d(13:21) = RESHAPE( at(1:3, 1:3), (/ 9 /) )
    hdr_d(22:30) = RESHAPE( bg(1:3, 1:3), (/ 9 /) )
    hdr_d(31:33) = ux(1:3)

    ALLOCATE( ityp32(nat), nh32(nsp), ofs32(nat), nlcc32(nsp) )
    ityp32 = ityp(1:nat) - 1
    nh32   = nh(1:nsp)
    ofs32  = ofsbeta(1:nat)
    DO nt = 1, nsp
       nlcc32(nt) = MERGE(1, 0, upf(nt)%nlcc)
    END DO

    ALLOCATE( rhocg_at(ngl, nsp), rhocg_1(ngl) )
    rhocg_at = 0.0_C_DOUBLE
    DO nt = 1, nsp
       IF ( upf(nt)%nlcc ) THEN
          CALL interp_rhc( nt, ngl, gl, tpiba2, omega, rhocg_1 )
          rhocg_at(1:ngl, nt) = rhocg_1(1:ngl)
       END IF
    END DO

    ! Atomic charge per G-shell: the SCF correction to the forces (force_corr)
    ALLOCATE( rhoat_at(ngl, nsp) )
    CALL init_tab_rhoat( tpiba * SQRT(MAXVAL(gl)), intra_bgrp_comm, ierr_tab )
    DO nt = 1, nsp
       CALL interp_rhoat( nt, ngl, gl, tpiba2, omega, rhocg_1 )
       rhoat_at(1:ngl, nt) = rhocg_1(1:ngl)
    END DO

    ALLOCATE( igtongl32(ngm), mill32(3, ngm), ngk32(nks), isk32(nks), igk32(npwx, nks) )
    igtongl32 = igtongl(1:ngm) - 1
    mill32    = mill(1:3, 1:ngm)
    ngk32     = ngk(1:nks)
    isk32     = isk(1:nks) - 1
    igk32     = 0
    DO ik = 1, nks
       DO ig = 1, ngk(ik)
          igk32(ig, ik) = igk_k(ig, ik) - 1
       END DO
    END DO

    ! Extend radial interpolation tables to cover arbitrary q-points in DFPT (|q+G| up to sqrt(gcutm)+3)
    qmax_dfpt = (SQRT(gcutm) + 3.0_DP) * tpiba
    IF ( okvan ) CALL init_tab_qrad( qmax_dfpt, intra_bgrp_comm, ierr_tab )
    IF ( nkb > 0 ) CALL init_tab_beta( qmax_dfpt, intra_bgrp_comm, ierr_tab )
    CALL init_tab_vloc( qmax_dfpt, .FALSE., intra_bgrp_comm, ierr_tab )
    has_nlcc = 0
    DO nt = 1, nsp
       IF ( upf(nt)%nlcc ) has_nlcc = 1
    END DO
    IF ( has_nlcc == 1 ) CALL init_tab_rhc( qmax_dfpt, intra_bgrp_comm, ierr_tab )
    nqx_dfpt = INT( qmax_dfpt / dq ) + 1
    ALLOCATE( qgrid_dfpt(nqx_dfpt), q2grid_dfpt(nqx_dfpt) )
    DO iq = 1, nqx_dfpt
       qgrid_dfpt(iq)  = DBLE(iq - 1) * dq
       q2grid_dfpt(iq) = qgrid_dfpt(iq) * qgrid_dfpt(iq)
    END DO
    ALLOCATE( tab_beta_exp(nqx_dfpt, MAX(1, nbetam), nsp) )
    tab_beta_exp = 0.0_C_DOUBLE
    IF ( nkb > 0 .AND. nbetam > 0 ) THEN
       DO nt = 1, nsp
          CALL interp_beta( nt, nqx_dfpt, qgrid_dfpt, 1.0_DP, tab_beta_exp(1, 1, nt) )
       END DO
    END IF
    ALLOCATE( tab_vloc_exp(0:nqx_dfpt, nsp), vloc_tmp(nqx_dfpt) )
    tab_vloc_exp = 0.0_C_DOUBLE
    DO nt = 1, nsp
       CALL vloc_of_g( nt, nqx_dfpt, q2grid_dfpt, 1.0_DP, .FALSE., 1.0_DP, vloc_tmp )
       tab_vloc_exp(0, nt) = vloc_tmp(1)  ! G=0 term (alpha Z)
       ! Exact short-range q->0+ limit (tab_vloc(1, nt) in vloc_mod.f90:140)
       IF ( .NOT. upf(nt)%is_gth .AND. .NOT. upf(nt)%tcoulombp ) THEN
          ALLOCATE( aux_r(msh(nt)) )
          DO ir = 1, msh(nt)
             rr_val = rgrid(nt)%r(ir)
             aux_r(ir) = rr_val * ( rr_val * upf(nt)%vloc(ir) + upf(nt)%zp * e2 * ERF(rr_val) )
          END DO
          CALL simpson( msh(nt), aux_r, rgrid(nt)%rab, v0_sr )
          tab_vloc_exp(1, nt) = v0_sr * fpi
          DEALLOCATE( aux_r )
       ELSE
          tab_vloc_exp(1, nt) = vloc_tmp(1)
       END IF
       DO iq = 2, nqx_dfpt
          qq_val = q2grid_dfpt(iq)
          IF ( .NOT. upf(nt)%is_gth .AND. .NOT. upf(nt)%tcoulombp ) THEN
             tab_vloc_exp(iq, nt) = vloc_tmp(iq) + fpi * upf(nt)%zp * e2 * EXP(-qq_val * 0.25_DP) / qq_val
          ELSE
             tab_vloc_exp(iq, nt) = vloc_tmp(iq)
          END IF
       END DO
    END DO
    DEALLOCATE( vloc_tmp )
    nqx_rhc_exp = 0
    IF ( has_nlcc == 1 ) THEN
       nqx_rhc_exp = nqx_dfpt
       ALLOCATE( tab_rhc_exp(nqx_rhc_exp, nsp) )
       tab_rhc_exp = 0.0_C_DOUBLE
       DO nt = 1, nsp
          IF ( upf(nt)%nlcc ) THEN
             CALL interp_rhc( nt, nqx_rhc_exp, q2grid_dfpt, 1.0_DP, 1.0_DP, tab_rhc_exp(1, nt) )
          END IF
       END DO
    END IF
    IF ( okvan ) THEN
       ALLOCATE( dpqq_exp(nhm, nhm, 3, nsp) )
       dpqq_exp = 0.0_C_DOUBLE
       CALL compute_qdipol( dpqq_exp )
    END IF
    DEALLOCATE( qgrid_dfpt, q2grid_dfpt )

    ! Prepare EXX symmetry tables before opening binary stream (involves MPI/OpenACC helpers)
    IF ( is_hyb ) THEN
       erfc_scrlen = get_screening_parameter()
       gau_scrlen  = get_gau_parameter()
       IF ( xclib_get_ID('GGA','EXCH') /= 12 ) erfc_scrlen = 0.0_DP
       exx_div_val = exx_divergence()
       exx_frac    = xclib_get_exx_fraction()
       CALL exx_set_symm( dfftp%nr1, dfftp%nr2, dfftp%nr3, &
                          dfftp%nr1x, dfftp%nr2x, dfftp%nr3x )
       IF ( noncolin ) THEN
          DO isym = 1, nsym
             CALL find_u( sr(:,:,isym), d_spin(:,:,isym) )
          END DO
       END IF
    END IF

    IF ( ionode ) THEN
       OPEN( NEWUNIT=u, FILE=TRIM(bin_path), FORM='UNFORMATTED', ACCESS='STREAM', &
             STATUS='REPLACE', ACTION='WRITE', IOSTAT=ios )
       IF ( ios /= 0 ) THEN
          exit_status = 1
          RETURN
       END IF

       WRITE(u) hdr_i
       WRITE(u) hdr_d
       WRITE(u) ityp32
       WRITE(u) nh32
       WRITE(u) ofs32
       WRITE(u) zv(1:nsp)
       WRITE(u) tau(1:3, 1:nat)
       WRITE(u) nlcc32
       WRITE(u) vloc(1:ngl, 1:nsp)
       WRITE(u) rhocg_at(1:ngl, 1:nsp)
       WRITE(u) igtongl32
       WRITE(u) g(1:3, 1:ngm)
       WRITE(u) gg(1:ngm)
       WRITE(u) mill32
       WRITE(u) ngk32
       WRITE(u) isk32
       WRITE(u) xk(1:3, 1:nks)
       WRITE(u) wk(1:nks)
       WRITE(u) igk32
       WRITE(u) vltot(1:dfftp%nnr)
       WRITE(u) rho_core(1:dfftp%nnr)
       WRITE(u) rhog_core(1:ngm)
       WRITE(u) rho%of_r(1:dfftp%nnr, 1:nspin)
       WRITE(u) rho%of_g(1:ngm, 1:nspin)
       WRITE(u) vrs(1:dffts%nnr, 1:nspin)

       IF ( noncolin ) THEN
          WRITE(u) deeq_nc(1:nhm, 1:nhm, 1:nat, 1:4)
       ELSE
          WRITE(u) deeq(1:nhm, 1:nhm, 1:nat, 1:nspin)
       END IF

       ! Export compact species-only vkb_sp(npwx, nhm, nsp, nks)
       IF ( nkb > 0 ) THEN
          ALLOCATE( vkb_sp_tmp(npwx, nhm, nsp) )
          !$acc data create( vkb_sp_tmp ) copyin( igk_k )
          DO ik = 1, nks
             !$acc kernels
             vkb_sp_tmp = (0.0_DP, 0.0_DP)
             !$acc end kernels
             CALL init_us_2_sp_acc( ngk(ik), npwx, igk_k(1, ik), xk(1, ik), tpiba, g, vkb_sp_tmp )
             !$acc update self( vkb_sp_tmp )
             WRITE(u) vkb_sp_tmp
          END DO
          !$acc end data
          DEALLOCATE( vkb_sp_tmp )
       END IF

       ! Export initial wavefunctions evc(npwx*npol, nbnd, nks)
       ALLOCATE( evc_h(npwx * npol, nbnd) )
       CALL qe_accel_init_env()
       DO ik = 1, nks
          IF ( nks == 1 ) THEN
             !$acc update self( evc ) IF_PRESENT
             evc_h = evc
          ELSE
             cache_ok = 0
             IF ( qe_accel_evc_cache .AND. use_gpu ) THEN
                CALL qe_call_evc_cache_get( ik, evc, cache_ok )
                IF ( cache_ok /= 0 ) THEN
                   !$acc update self( evc ) IF_PRESENT
                   evc_h = evc
                END IF
             END IF
             IF ( cache_ok == 0 ) THEN
                CALL get_buffer( evc_h, nwordwfc, iunwfc, ik )
             END IF
          END IF
          WRITE(u) evc_h
       END DO
       DEALLOCATE( evc_h )

       ! Export symmetry operations
       IF ( nsym > 1 ) THEN
          ALLOCATE( s32(3, 3, nsym), invs32(nsym), trev32(nsym), isinv32(nsym) )
          s32    = s(1:3, 1:3, 1:nsym)
          invs32 = invs(1:nsym) - 1
          trev32 = t_rev(1:nsym)
          DO isym = 1, nsym
             IF ( sname(isym)(1:3) == 'inv' ) THEN
                isinv32(isym) = 1
             ELSE
                isinv32(isym) = 0
             END IF
          END DO
          WRITE(u) s32
          WRITE(u) invs32
          WRITE(u) ft(1:3, 1:nsym)
          WRITE(u) trev32
          WRITE(u) isinv32
          DEALLOCATE( s32, invs32, trev32, isinv32 )
       END IF

       ! -------------------------------------------------------------------
       ! Optional USPP Section (okvan == .TRUE.)
       ! -------------------------------------------------------------------
       IF ( okvan ) THEN
          nqxq   = SIZE(tab_qrad, 1)
          nb_tri = nbetam * (nbetam + 1) / 2
          nh_tri = nhm * (nhm + 1) / 2
          mx_lpl = SIZE(lpl, 3)
          ap_n1  = SIZE(ap, 1)

          us_hdr = 0
          us_hdr(1) = lmaxq
          us_hdr(2) = nbetam
          us_hdr(3) = nlx
          us_hdr(4) = nqxq
          us_hdr(5) = nb_tri
          us_hdr(6) = nh_tri
          us_hdr(7) = mx_lpl
          us_hdr(8) = ap_n1

          WRITE(u) us_hdr
          WRITE(u) dq

          ALLOCATE( tvanp32(nsp), indv32(nhm, nsp), nhtol32(nhm, nsp), nhtolm32(nhm, nsp) )
          ALLOCATE( lpx32(nlx, nlx), lpl32(nlx, nlx, mx_lpl) )
          DO nt = 1, nsp
             tvanp32(nt) = MERGE(1, 0, upf(nt)%tvanp)
          END DO
          indv32   = indv(1:nhm, 1:nsp) - 1
          nhtol32  = nhtol(1:nhm, 1:nsp)
          nhtolm32 = nhtolm(1:nhm, 1:nsp) - 1
          lpx32    = lpx(1:nlx, 1:nlx)
          lpl32    = lpl(1:nlx, 1:nlx, 1:mx_lpl) - 1

          WRITE(u) tvanp32
          WRITE(u) dvan(1:nhm, 1:nhm, 1:nsp)
          WRITE(u) qq_nt(1:nhm, 1:nhm, 1:nsp)
          IF ( lspinorb ) THEN
             WRITE(u) dvan_so(1:nhm, 1:nhm, 1:4, 1:nsp)
             WRITE(u) qq_so(1:nhm, 1:nhm, 1:4, 1:nsp)
          END IF
          WRITE(u) indv32
          WRITE(u) nhtol32
          WRITE(u) nhtolm32
          WRITE(u) lpx32
          WRITE(u) lpl32
          WRITE(u) ap(1:ap_n1, 1:nlx, 1:nlx)
          !$acc update self( tab_qrad ) IF_PRESENT
          WRITE(u) tab_qrad(1:nqxq, 1:nb_tri, 1:lmaxq, 1:nsp)

          ! Precompute exact Q_ij(G) at q=0 for fast GPU addusdens & newd
          ALLOCATE( qmod(ngm), ylmk0(ngm, lmaxq*lmaxq), qgm0(ngm, nh_tri, nsp) )
          qgm0 = (0.0_DP, 0.0_DP)
          CALL ylmr2( lmaxq*lmaxq, ngm, g, gg, ylmk0 )
          DO ig = 1, ngm
             qmod(ig) = SQRT(gg(ig)) * tpiba
          END DO
          DO nt = 1, nsp
             IF ( upf(nt)%tvanp ) THEN
                ijh = 0
                DO ih = 1, nh(nt)
                   DO jh = ih, nh(nt)
                      ijh = ijh + 1
                      CALL qvan2( ngm, ih, jh, nt, qmod, omega, qgm0(1, ijh, nt), ylmk0 )
                   END DO
                END DO
             END IF
          END DO
          WRITE(u) qgm0
          DEALLOCATE( qmod, ylmk0, qgm0, tvanp32, indv32, nhtol32, nhtolm32, lpx32, lpl32 )
       END IF

       ! -------------------------------------------------------------------
       ! Optional Hybrid EXX Section (is_hybrid == .TRUE.)
       ! -------------------------------------------------------------------
       IF ( is_hyb ) THEN
          exx_hdr_i = 0
          exx_hdr_i(1) = nq1
          exx_hdr_i(2) = nq2
          exx_hdr_i(3) = nq3
          exx_hdr_i(4) = nqs
          exx_hdr_i(5) = nkqs
          exx_hdr_i(6) = MERGE(1, 0, x_gamma_extrapolation)
          exx_hdr_i(7) = MERGE(1, 0, use_regularization)
          exx_hdr_i(8) = 0

          exx_hdr_d = 0.0_C_DOUBLE
          exx_hdr_d(1) = exx_frac
          exx_hdr_d(2) = erfc_scrlen
          exx_hdr_d(3) = erf_scrlen
          exx_hdr_d(4) = yukawa
          exx_hdr_d(5) = gau_scrlen
          exx_hdr_d(6) = exx_div_val
          exx_hdr_d(7) = grid_factor
          exx_hdr_d(8) = 0.0_C_DOUBLE

          WRITE(u) exx_hdr_i
          WRITE(u) exx_hdr_d

          ALLOCATE( ixkq32(nks, nqs), ixk32(nkqs), isym32(nkqs), rir32(dfftp%nnr, nsym) )
          ixkq32 = index_xkq(1:nks, 1:nqs) - 1
          ixk32  = index_xk(1:nkqs) - 1
          isym32 = index_sym(1:nkqs)            ! signed 1-based: +isym or -isym (time reversal)
          rir32  = rir(1:dfftp%nnr, 1:nsym) - 1

          WRITE(u) xkq_collect(1:3, 1:nkqs)
          WRITE(u) ixkq32
          WRITE(u) ixk32
          WRITE(u) isym32
          WRITE(u) rir32
          IF ( noncolin ) THEN
             WRITE(u) d_spin(1:2, 1:2, 1:nsym)
          END IF
          IF ( okvan ) THEN
             ALLOCATE( irt32(nsym, nat) )
             irt32 = irt(1:nsym, 1:nat) - 1
             WRITE(u) irt32
             WRITE(u) d1(1:3, 1:3, 1:nsym)
             WRITE(u) d2(1:5, 1:5, 1:nsym)
             WRITE(u) d3(1:7, 1:7, 1:nsym)
             DEALLOCATE( irt32 )
          END IF
          DEALLOCATE( ixkq32, ixk32, isym32, rir32 )
       END IF

       ! -------------------------------------------------------------------
       ! DFPT Metadata & Radial Interpolation Tables (VYV3)
       ! -------------------------------------------------------------------
       dfpt_hdr_i = 0
       dfpt_hdr_i(1)  = nk1
       dfpt_hdr_i(2)  = nk2
       dfpt_hdr_i(3)  = nk3
       dfpt_hdr_i(4)  = k1
       dfpt_hdr_i(5)  = k2
       dfpt_hdr_i(6)  = k3
       dfpt_hdr_i(7)  = lmaxkb
       dfpt_hdr_i(8)  = nbetam
       dfpt_hdr_i(9)  = nqx_dfpt
       dfpt_hdr_i(10) = nqx_dfpt
       dfpt_hdr_i(11) = nqx_rhc_exp
       dfpt_hdr_i(12) = has_nlcc
       WRITE(u) dfpt_hdr_i
       WRITE(u) dq
       WRITE(u) amass(1:nsp)
       ALLOCATE( nbeta32(nsp) )
       DO nt = 1, nsp
          nbeta32(nt) = upf(nt)%nbeta
       END DO
       WRITE(u) nbeta32
       DEALLOCATE( nbeta32 )
       IF ( nhm > 0 ) THEN
          ALLOCATE( indv32(nhm, nsp), nhtol32(nhm, nsp), nhtolm32(nhm, nsp) )
          indv32   = indv(1:nhm, 1:nsp) - 1
          nhtol32  = nhtol(1:nhm, 1:nsp)
          nhtolm32 = nhtolm(1:nhm, 1:nsp) - 1
          WRITE(u) indv32
          WRITE(u) nhtol32
          WRITE(u) nhtolm32
          DEALLOCATE( indv32, nhtol32, nhtolm32 )
       END IF
       IF ( nkb > 0 .AND. nbetam > 0 ) THEN
          WRITE(u) tab_beta_exp(1:nqx_dfpt, 1:nbetam, 1:nsp)
       END IF
       WRITE(u) tab_vloc_exp(0:nqx_dfpt, 1:nsp)
       IF ( has_nlcc == 1 .AND. nqx_rhc_exp > 0 ) THEN
          WRITE(u) tab_rhc_exp(1:nqx_rhc_exp, 1:nsp)
       END IF
       IF ( okvan ) THEN
          WRITE(u) dpqq_exp(1:nhm, 1:nhm, 1:3, 1:nsp)
       END IF

       WRITE(u) rhoat_at(1:ngl, 1:nsp)

       ! End sentinel
       i32_tmp = INT(Z'454E4434', C_INT32_T)  ! 'END4'
       WRITE(u) i32_tmp
       FLUSH(u)
       CLOSE(u)
    END IF

    DEALLOCATE( tab_beta_exp, tab_vloc_exp )
    IF ( ALLOCATED(tab_rhc_exp) ) DEALLOCATE( tab_rhc_exp )
    IF ( ALLOCATED(dpqq_exp) )    DEALLOCATE( dpqq_exp )
    DEALLOCATE( ityp32, nh32, ofs32, nlcc32, rhocg_at, rhocg_1, rhoat_at )
    DEALLOCATE( igtongl32, mill32, ngk32, isk32, igk32 )

  END SUBROUTINE run_pwscf_export

END MODULE qe_batch_export_mod
