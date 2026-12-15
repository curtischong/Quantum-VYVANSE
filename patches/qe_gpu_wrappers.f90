! Fortran TARGET-safe OpenACC wrappers around C/CUDA accelerators in qe_gpu_accel.cu (Wave 4)
! Lives in PW/src/qe_gpu_wrappers.f90 so every C_LOC() call is 100% standard Fortran 2008
! and nvfortran OpenACC host_data use_device(...) compliant.

MODULE qe_gpu_wrappers
  USE, INTRINSIC :: ISO_C_BINDING
  USE kinds,            ONLY : DP
  USE qe_gpu_accel_mod
  IMPLICIT NONE
  PUBLIC

CONTAINS

  SUBROUTINE qe_call_set_cell_gpu( alat_in, at_in, bg_in )
    REAL(DP), INTENT(IN) :: alat_in
    REAL(DP), TARGET, INTENT(IN) :: at_in(3, 3), bg_in(3, 3)
    CALL qe_set_cell_gpu( REAL(alat_in, C_DOUBLE), C_LOC(at_in(1,1)), C_LOC(bg_in(1,1)) )
  END SUBROUTINE qe_call_set_cell_gpu

  SUBROUTINE qe_call_vloc_psi_nc_gpu( &
      nr1, nr2, nr3, nr1x, nr2x, nr3x, nnr_s, nnr_v, lda, n, m, domag_in, use_fp32, &
      igk_in, mill_in, psi_in, v_in, hpsi_inout )
    INTEGER, INTENT(IN) :: nr1, nr2, nr3, nr1x, nr2x, nr3x, nnr_s, nnr_v, lda, n, m, use_fp32
    LOGICAL, INTENT(IN) :: domag_in
    INTEGER, TARGET, INTENT(IN) :: igk_in(n), mill_in(3,*)
    COMPLEX(DP), TARGET, INTENT(IN) :: psi_in(lda*2, m)
    REAL(DP), TARGET, INTENT(IN) :: v_in(nnr_v, 4)
    COMPLEX(DP), TARGET, INTENT(INOUT) :: hpsi_inout(lda*2, m)
    INTEGER :: dm
    dm = MERGE(1, 0, domag_in)
    !$acc data present_or_copyin(igk_in, mill_in, psi_in, v_in) present_or_copyout(hpsi_inout)
    !$acc host_data use_device(igk_in, mill_in, psi_in, v_in, hpsi_inout)
    CALL qe_vloc_psi_nc_gpu( &
        INT(nr1, C_INT), INT(nr2, C_INT), INT(nr3, C_INT), &
        INT(nr1x, C_INT), INT(nr2x, C_INT), INT(nr3x, C_INT), &
        INT(nnr_s, C_INT), INT(nnr_v, C_INT), &
        INT(lda, C_INT), INT(n, C_INT), INT(m, C_INT), &
        INT(dm, C_INT), INT(use_fp32, C_INT), &
        C_LOC(igk_in(1)), C_LOC(mill_in(1,1)), &
        C_LOC(psi_in(1,1)), C_LOC(v_in(1,1)), C_LOC(hpsi_inout(1,1)) )
    !$acc end host_data
    !$acc end data
  END SUBROUTINE qe_call_vloc_psi_nc_gpu

  ! TRUE Dual-Stream Concurrent h_psi_nc: kinetic + vloc_psi || 1D-tiled nonlocal (ZERO extra VRAM!)
  SUBROUTINE qe_call_h_psi_nc_fused( &
      nr1s, nr2s, nr3s, nr1xs, nr2xs, nr3xs, nnr_s, nnr_v, &
      lda, n, m, domag_in, use_fp32_vloc, mixed_vnl_mode, dual_stream_in, &
      nkb, nhm, nat, ntyp, nr1p, nr2p, nr3p, &
      ofsbeta_in, ityp_in, nh_in, q_in, tau_in, &
      igk_in, mill_in, g2kin_in, v_in, &
      eigts1_in, eigts2_in, eigts3_in, vkb_sp_in, deeq_nc_in, &
      psi_in, hpsi_out )
    INTEGER, INTENT(IN) :: nr1s, nr2s, nr3s, nr1xs, nr2xs, nr3xs, nnr_s, nnr_v
    INTEGER, INTENT(IN) :: lda, n, m, use_fp32_vloc, mixed_vnl_mode
    INTEGER, INTENT(IN) :: nkb, nhm, nat, ntyp, nr1p, nr2p, nr3p
    LOGICAL, INTENT(IN) :: domag_in, dual_stream_in
    INTEGER, TARGET, INTENT(IN) :: ofsbeta_in(nat), ityp_in(nat), nh_in(ntyp)
    REAL(DP), TARGET, INTENT(IN) :: q_in(3), tau_in(3, nat)
    INTEGER, TARGET, INTENT(IN) :: igk_in(n), mill_in(3, *)
    REAL(DP), TARGET, INTENT(IN) :: g2kin_in(n), v_in(nnr_v, 4)
    COMPLEX(DP), TARGET, INTENT(IN) :: eigts1_in(-nr1p:nr1p, nat)
    COMPLEX(DP), TARGET, INTENT(IN) :: eigts2_in(-nr2p:nr2p, nat)
    COMPLEX(DP), TARGET, INTENT(IN) :: eigts3_in(-nr3p:nr3p, nat)
    COMPLEX(DP), TARGET, INTENT(IN) :: vkb_sp_in(lda, nhm, ntyp)
    COMPLEX(DP), TARGET, INTENT(IN) :: deeq_nc_in(nhm, nhm, nat, 4)
    COMPLEX(DP), TARGET, INTENT(IN) :: psi_in(lda*2, m)
    COMPLEX(DP), TARGET, INTENT(OUT) :: hpsi_out(lda*2, m)
    INTEGER :: dm, ds
    dm = MERGE(1, 0, domag_in)
    ds = MERGE(1, 0, dual_stream_in)
    !$acc data present_or_copyin(igk_in, mill_in, g2kin_in, v_in, eigts1_in, eigts2_in, eigts3_in, vkb_sp_in, deeq_nc_in, psi_in) present_or_copyout(hpsi_out)
    !$acc host_data use_device(igk_in, mill_in, g2kin_in, v_in, eigts1_in, eigts2_in, eigts3_in, vkb_sp_in, deeq_nc_in, psi_in, hpsi_out)
    CALL qe_h_psi_nc_fused_gpu( &
        INT(nr1s, C_INT), INT(nr2s, C_INT), INT(nr3s, C_INT), &
        INT(nr1xs, C_INT), INT(nr2xs, C_INT), INT(nr3xs, C_INT), &
        INT(nnr_s, C_INT), INT(nnr_v, C_INT), &
        INT(lda, C_INT), INT(n, C_INT), INT(m, C_INT), &
        INT(dm, C_INT), INT(use_fp32_vloc, C_INT), INT(mixed_vnl_mode, C_INT), INT(ds, C_INT), &
        INT(nkb, C_INT), INT(nhm, C_INT), INT(nat, C_INT), INT(ntyp, C_INT), &
        INT(nr1p, C_INT), INT(nr2p, C_INT), INT(nr3p, C_INT), &
        C_LOC(ofsbeta_in(1)), C_LOC(ityp_in(1)), C_LOC(nh_in(1)), &
        C_LOC(q_in(1)), C_LOC(tau_in(1,1)), &
        C_LOC(igk_in(1)), C_LOC(mill_in(1,1)), C_LOC(g2kin_in(1)), C_LOC(v_in(1,1)), &
        C_LOC(eigts1_in(-nr1p,1)), C_LOC(eigts2_in(-nr2p,1)), C_LOC(eigts3_in(-nr3p,1)), &
        C_LOC(vkb_sp_in(1,1,1)), C_LOC(deeq_nc_in(1,1,1,1)), &
        C_LOC(psi_in(1,1)), C_LOC(hpsi_out(1,1)) )
    !$acc end host_data
    !$acc end data
  END SUBROUTINE qe_call_h_psi_nc_fused

  SUBROUTINE qe_call_sum_band_nc_ldos_gpu( &
      nr1, nr2, nr3, nr1x, nr2x, nr3x, nnr_s, nnr_rho, lda, n, &
      ibnd_start, ibnd_end, domag_in, omega_in, &
      igk_in, mill_in, wg_in, w_ldos_in, evc_in, rho_inout, use_fp32 )
    INTEGER, INTENT(IN) :: nr1, nr2, nr3, nr1x, nr2x, nr3x, nnr_s, nnr_rho
    INTEGER, INTENT(IN) :: lda, n, ibnd_start, ibnd_end, use_fp32
    LOGICAL, INTENT(IN) :: domag_in
    REAL(DP), INTENT(IN) :: omega_in
    INTEGER, TARGET, INTENT(IN) :: igk_in(n), mill_in(3,*)
    REAL(DP), TARGET, INTENT(IN) :: wg_in(*), w_ldos_in(*)
    COMPLEX(DP), TARGET, INTENT(IN) :: evc_in(lda*2, *)
    REAL(DP), TARGET, INTENT(INOUT) :: rho_inout(nnr_rho, 4)
    INTEGER :: dm
    dm = MERGE(1, 0, domag_in)
    !$acc data present_or_copyin(igk_in, mill_in, evc_in) present(rho_inout)
    !$acc host_data use_device(igk_in, mill_in, evc_in, rho_inout)
    CALL qe_sum_band_nc_ldos_gpu( &
        INT(nr1, C_INT), INT(nr2, C_INT), INT(nr3, C_INT), &
        INT(nr1x, C_INT), INT(nr2x, C_INT), INT(nr3x, C_INT), &
        INT(nnr_s, C_INT), INT(nnr_rho, C_INT), &
        INT(lda, C_INT), INT(n, C_INT), &
        INT(ibnd_start, C_INT), INT(ibnd_end, C_INT), &
        INT(dm, C_INT), REAL(omega_in, C_DOUBLE), &
        C_LOC(igk_in(1)), C_LOC(mill_in(1,1)), &
        C_LOC(wg_in(1)), C_LOC(w_ldos_in(1)), C_LOC(evc_in(1,1)), C_LOC(rho_inout(1,1)), INT(use_fp32, C_INT) )
    !$acc end host_data
    !$acc end data
  END SUBROUTINE qe_call_sum_band_nc_ldos_gpu

  SUBROUTINE qe_call_sum_band_nc_mixed_gpu( &
      nr1, nr2, nr3, nr1x, nr2x, nr3x, nnr_s, nnr_rho, lda, n, &
      ibnd_start, ibnd_end, domag_in, omega_in, &
      igk_in, mill_in, wg_in, evc_in, rho_inout, use_fp32 )
    INTEGER, INTENT(IN) :: nr1, nr2, nr3, nr1x, nr2x, nr3x, nnr_s, nnr_rho
    INTEGER, INTENT(IN) :: lda, n, ibnd_start, ibnd_end, use_fp32
    LOGICAL, INTENT(IN) :: domag_in
    REAL(DP), INTENT(IN) :: omega_in
    INTEGER, TARGET, INTENT(IN) :: igk_in(n), mill_in(3,*)
    REAL(DP), TARGET, INTENT(IN) :: wg_in(*)
    COMPLEX(DP), TARGET, INTENT(IN) :: evc_in(lda*2, *)
    REAL(DP), TARGET, INTENT(INOUT) :: rho_inout(nnr_rho, 4)
    INTEGER :: dm
    dm = MERGE(1, 0, domag_in)
    !$acc data present_or_copyin(igk_in, mill_in, evc_in) present(rho_inout)
    !$acc host_data use_device(igk_in, mill_in, evc_in, rho_inout)
    CALL qe_sum_band_nc_mixed_gpu( &
        INT(nr1, C_INT), INT(nr2, C_INT), INT(nr3, C_INT), &
        INT(nr1x, C_INT), INT(nr2x, C_INT), INT(nr3x, C_INT), &
        INT(nnr_s, C_INT), INT(nnr_rho, C_INT), &
        INT(lda, C_INT), INT(n, C_INT), &
        INT(ibnd_start, C_INT), INT(ibnd_end, C_INT), &
        INT(dm, C_INT), REAL(omega_in, C_DOUBLE), &
        C_LOC(igk_in(1)), C_LOC(mill_in(1,1)), &
        C_LOC(wg_in(1)), C_LOC(evc_in(1,1)), C_LOC(rho_inout(1,1)), INT(use_fp32, C_INT) )
    !$acc end host_data
    !$acc end data
  END SUBROUTINE qe_call_sum_band_nc_mixed_gpu

  SUBROUTINE qe_call_sum_band_nc_gpu( &
      nr1, nr2, nr3, nr1x, nr2x, nr3x, nnr_s, nnr_rho, lda, n, &
      ibnd_start, ibnd_end, domag_in, omega_in, &
      igk_in, mill_in, wg_in, evc_in, rho_inout )
    INTEGER, INTENT(IN) :: nr1, nr2, nr3, nr1x, nr2x, nr3x, nnr_s, nnr_rho
    INTEGER, INTENT(IN) :: lda, n, ibnd_start, ibnd_end
    LOGICAL, INTENT(IN) :: domag_in
    REAL(DP), INTENT(IN) :: omega_in
    INTEGER, TARGET, INTENT(IN) :: igk_in(n), mill_in(3,*)
    REAL(DP), TARGET, INTENT(IN) :: wg_in(*)
    COMPLEX(DP), TARGET, INTENT(IN) :: evc_in(lda*2, *)
    REAL(DP), TARGET, INTENT(INOUT) :: rho_inout(nnr_rho, 4)
    CALL qe_call_sum_band_nc_mixed_gpu( &
        nr1, nr2, nr3, nr1x, nr2x, nr3x, nnr_s, nnr_rho, lda, n, &
        ibnd_start, ibnd_end, domag_in, omega_in, &
        igk_in, mill_in, wg_in, evc_in, rho_inout, 0 )
  END SUBROUTINE qe_call_sum_band_nc_gpu

  SUBROUTINE qe_call_add_vuspsi_nc_fused( &
      lda, n, m, nkb, nhm, nat, ofsbeta_in, ityp_in, nh_in, &
      vkb_in, deeq_nc_in, bec_nc_in, hpsi_inout )
    INTEGER, INTENT(IN) :: lda, n, m, nkb, nhm, nat
    INTEGER, TARGET, INTENT(IN) :: ofsbeta_in(nat), ityp_in(nat), nh_in(*)
    COMPLEX(DP), TARGET, INTENT(IN) :: vkb_in(lda, nkb)
    COMPLEX(DP), TARGET, INTENT(IN) :: deeq_nc_in(nhm, nhm, nat, 4)
    COMPLEX(DP), TARGET, INTENT(IN) :: bec_nc_in(nkb, 2, *)
    COMPLEX(DP), TARGET, INTENT(INOUT) :: hpsi_inout(lda*2, m)
    !$acc data present(vkb_in, deeq_nc_in, bec_nc_in, hpsi_inout)
    !$acc host_data use_device(vkb_in, deeq_nc_in, bec_nc_in, hpsi_inout)
    CALL qe_add_vuspsi_nc_fused_gpu( &
        INT(lda, C_INT), INT(n, C_INT), INT(m, C_INT), &
        INT(nkb, C_INT), INT(nhm, C_INT), INT(nat, C_INT), &
        C_LOC(ofsbeta_in(1)), C_LOC(ityp_in(1)), C_LOC(nh_in(1)), &
        C_LOC(vkb_in(1,1)), C_LOC(deeq_nc_in(1,1,1,1)), &
        C_LOC(bec_nc_in(1,1,1)), C_LOC(hpsi_inout(1,1)) )
    !$acc end host_data
    !$acc end data
  END SUBROUTINE qe_call_add_vuspsi_nc_fused

  SUBROUTINE qe_call_nonlocal_tiled_nc( &
      lda, n, m, nkb, nhm, nat, ntyp, nr1, nr2, nr3, &
      ofsbeta_in, ityp_in, nh_in, q_in, tau_in, &
      igk_in, mill_in, eigts1_in, eigts2_in, eigts3_in, &
      vkb_sp_in, deeq_nc_in, psi_in, hpsi_inout )
    INTEGER, INTENT(IN) :: lda, n, m, nkb, nhm, nat, ntyp, nr1, nr2, nr3
    INTEGER, TARGET, INTENT(IN) :: ofsbeta_in(nat), ityp_in(nat), nh_in(ntyp)
    REAL(DP), TARGET, INTENT(IN) :: q_in(3), tau_in(3, nat)
    INTEGER, TARGET, INTENT(IN) :: igk_in(n), mill_in(3, *)
    COMPLEX(DP), TARGET, INTENT(IN) :: eigts1_in(-nr1:nr1, nat)
    COMPLEX(DP), TARGET, INTENT(IN) :: eigts2_in(-nr2:nr2, nat)
    COMPLEX(DP), TARGET, INTENT(IN) :: eigts3_in(-nr3:nr3, nat)
    COMPLEX(DP), TARGET, INTENT(IN) :: vkb_sp_in(lda, nhm, ntyp)
    COMPLEX(DP), TARGET, INTENT(IN) :: deeq_nc_in(nhm, nhm, nat, 4)
    COMPLEX(DP), TARGET, INTENT(IN) :: psi_in(lda*2, m)
    COMPLEX(DP), TARGET, INTENT(INOUT) :: hpsi_inout(lda*2, m)
    INTEGER :: mm
    mm = MERGE(qe_mixed_mode, 0, qe_mixed_active)
    !$acc data present_or_copyin(igk_in, mill_in, eigts1_in, eigts2_in, eigts3_in, vkb_sp_in, deeq_nc_in, psi_in) present_or_copyout(hpsi_inout)
    !$acc host_data use_device(igk_in, mill_in, eigts1_in, eigts2_in, eigts3_in, vkb_sp_in, deeq_nc_in, psi_in, hpsi_inout)
    CALL qe_nonlocal_tiled_nc_mixed_gpu( &
        INT(lda, C_INT), INT(n, C_INT), INT(m, C_INT), &
        INT(nkb, C_INT), INT(nhm, C_INT), INT(nat, C_INT), INT(ntyp, C_INT), &
        INT(nr1, C_INT), INT(nr2, C_INT), INT(nr3, C_INT), &
        C_LOC(ofsbeta_in(1)), C_LOC(ityp_in(1)), C_LOC(nh_in(1)), &
        C_LOC(q_in(1)), C_LOC(tau_in(1,1)), &
        C_LOC(igk_in(1)), C_LOC(mill_in(1,1)), &
        C_LOC(eigts1_in(-nr1,1)), C_LOC(eigts2_in(-nr2,1)), C_LOC(eigts3_in(-nr3,1)), &
        C_LOC(vkb_sp_in(1,1,1)), C_LOC(deeq_nc_in(1,1,1,1)), &
        C_LOC(psi_in(1,1)), C_LOC(hpsi_inout(1,1)), C_NULL_PTR, INT(mm, C_INT) )
    !$acc end host_data
    !$acc end data
  END SUBROUTINE qe_call_nonlocal_tiled_nc

  SUBROUTINE qe_call_usnldiag_sp_nc( &
      npw, lda, nhm, nat, ntyp, ityp_in, nh_in, vkb_sp_in, deeq_nc_in, h_diag_inout )
    INTEGER, INTENT(IN) :: npw, lda, nhm, nat, ntyp
    INTEGER, TARGET, INTENT(IN) :: ityp_in(nat), nh_in(ntyp)
    COMPLEX(DP), TARGET, INTENT(IN) :: vkb_sp_in(lda, nhm, ntyp)
    COMPLEX(DP), TARGET, INTENT(IN) :: deeq_nc_in(nhm, nhm, nat, 4)
    REAL(DP), TARGET, INTENT(INOUT) :: h_diag_inout(lda, 2)
    !$acc data present(vkb_sp_in, h_diag_inout)
    !$acc host_data use_device(vkb_sp_in, h_diag_inout)
    CALL qe_usnldiag_sp_nc_gpu( &
        INT(npw, C_INT), INT(lda, C_INT), INT(nhm, C_INT), INT(nat, C_INT), INT(ntyp, C_INT), &
        C_LOC(ityp_in(1)), C_LOC(nh_in(1)), &
        C_LOC(vkb_sp_in(1,1,1)), C_LOC(deeq_nc_in(1,1,1,1)), C_LOC(h_diag_inout(1,1)) )
    !$acc end host_data
    !$acc end data
  END SUBROUTINE qe_call_usnldiag_sp_nc

  SUBROUTINE qe_call_evc_cache_put( ik, evc_in, ok_out )
    INTEGER, INTENT(IN) :: ik
    COMPLEX(DP), TARGET, INTENT(IN) :: evc_in(*)
    INTEGER, INTENT(OUT) :: ok_out
    !$acc data present(evc_in)
    !$acc host_data use_device(evc_in)
    ok_out = INT(qe_evc_cache_put( INT(ik, C_INT), C_LOC(evc_in(1)) ))
    !$acc end host_data
    !$acc end data
  END SUBROUTINE qe_call_evc_cache_put

  SUBROUTINE qe_call_evc_cache_get( ik, evc_out, ok_out )
    INTEGER, INTENT(IN) :: ik
    COMPLEX(DP), TARGET, INTENT(INOUT) :: evc_out(*)
    INTEGER, INTENT(OUT) :: ok_out
    !$acc data present(evc_out)
    !$acc host_data use_device(evc_out)
    ok_out = INT(qe_evc_cache_get( INT(ik, C_INT), C_LOC(evc_out(1)) ))
    !$acc end host_data
    !$acc end data
  END SUBROUTINE qe_call_evc_cache_get

  SUBROUTINE qe_call_vkb_sp_cache_get( ik, npw, q_in, vkb_sp_out, ok_out )
    INTEGER, INTENT(IN) :: ik, npw
    REAL(DP), TARGET, INTENT(IN) :: q_in(3)
    COMPLEX(DP), TARGET, INTENT(INOUT) :: vkb_sp_out(*)
    INTEGER, INTENT(OUT) :: ok_out
    !$acc data present(vkb_sp_out)
    !$acc host_data use_device(vkb_sp_out)
    ok_out = INT(qe_vkb_sp_cache_get( INT(ik, C_INT), INT(npw, C_INT), C_LOC(q_in(1)), C_LOC(vkb_sp_out(1)) ))
    !$acc end host_data
    !$acc end data
  END SUBROUTINE qe_call_vkb_sp_cache_get

  SUBROUTINE qe_call_vkb_sp_cache_put( ik, npw, q_in, vkb_sp_in, ok_out )
    INTEGER, INTENT(IN) :: ik, npw
    REAL(DP), TARGET, INTENT(IN) :: q_in(3)
    COMPLEX(DP), TARGET, INTENT(IN) :: vkb_sp_in(*)
    INTEGER, INTENT(OUT) :: ok_out
    !$acc data present(vkb_sp_in)
    !$acc host_data use_device(vkb_sp_in)
    ok_out = INT(qe_vkb_sp_cache_put( INT(ik, C_INT), INT(npw, C_INT), C_LOC(q_in(1)), C_LOC(vkb_sp_in(1)) ))
    !$acc end host_data
    !$acc end data
  END SUBROUTINE qe_call_vkb_sp_cache_put

  ! Species-only beta projector evaluation for 1D-phase-tiled nonlocal mode (NO dense vkb!)
  SUBROUTINE init_us_2_sp_acc( npw_, npwx, igk_, q_, tpiba, g, vkb_sp_ )
    USE upf_kinds,  ONLY : DP_U => DP
    USE uspp,       ONLY : nhtol, nhtolm, indv
    USE uspp_param, ONLY : lmaxkb, nbetam, nhm, nh, nsp
    USE beta_mod,   ONLY : interp_beta
    INTEGER, INTENT(IN) :: npw_, npwx
    INTEGER, INTENT(IN) :: igk_(npw_)
    REAL(DP), INTENT(IN) :: q_(3), tpiba
    REAL(DP), INTENT(IN) :: g(3, *)
    COMPLEX(DP), INTENT(OUT) :: vkb_sp_(npwx, nhm, nsp)

    INTEGER :: ig, lm, nt, nb, ih, nhnt, iv_d
    REAL(DP) :: q1, q2, q3
    COMPLEX(DP) :: pref
    REAL(DP), ALLOCATABLE :: gk(:,:), qg(:), ylm(:,:), vq(:,:)

    IF (lmaxkb < 0) RETURN
    ALLOCATE( gk(3, npw_), qg(npw_), vq(npw_, nbetam), ylm(npw_, (lmaxkb+1)**2) )
    q1 = q_(1); q2 = q_(2); q3 = q_(3)

    !$acc data create(qg, gk, ylm, vq) &
    !$acc      present(g, igk_, vkb_sp_) &
    !$acc      copyin(nhtol, nhtolm, indv)
    !$acc parallel loop
    DO ig = 1, npw_
       iv_d = igk_(ig)
       gk(1, ig) = q1 + g(1, iv_d)
       gk(2, ig) = q2 + g(2, iv_d)
       gk(3, ig) = q3 + g(3, iv_d)
       qg(ig) = gk(1, ig)*gk(1, ig) + gk(2, ig)*gk(2, ig) + gk(3, ig)*gk(3, ig)
    END DO

    CALL ylmr2( (lmaxkb+1)**2, npw_, gk, qg, ylm )

    !$acc parallel loop
    DO ig = 1, npw_
       qg(ig) = SQRT(qg(ig)) * tpiba
    END DO

    DO nt = 1, nsp
       CALL interp_beta( nt, npw_, qg, vq )
       nhnt = nh(nt)
       !$acc parallel loop collapse(2)
       DO ih = 1, nhnt
          DO ig = 1, npw_
             nb = indv(ih, nt)
             lm = nhtolm(ih, nt)
             pref = (0.0_dp, -1.0_dp) ** nhtol(ih, nt)
             vkb_sp_(ig, ih, nt) = ylm(ig, lm) * vq(ig, nb) * pref
          END DO
       END DO
    END DO
    !$acc end data

    DEALLOCATE( gk, qg, vq, ylm )
  END SUBROUTINE init_us_2_sp_acc

  SUBROUTINE qe_call_mix_rho_blt_gpu( &
      ngm, ngms, nspin, gstart, iter, n_iter, imix, &
      nr1s, nr2s, nr3s, nr1xs, nr2xs, nr3xs, nnr_s, use_stoner_in, &
      alphamix, tr2, tr2_min, fac_c, fac_m, tpiba2, &
      gg_in, mill_in, rhout_g_in, rhoin_g_inout, dr2_out, conv_out, did_upd_out )
    INTEGER, INTENT(IN) :: ngm, ngms, nspin, gstart, iter, n_iter, imix
    INTEGER, INTENT(IN) :: nr1s, nr2s, nr3s, nr1xs, nr2xs, nr3xs, nnr_s
    LOGICAL, INTENT(IN) :: use_stoner_in
    REAL(DP), INTENT(IN) :: alphamix, tr2, tr2_min, fac_c, fac_m, tpiba2
    REAL(DP), TARGET, INTENT(IN) :: gg_in(ngm)
    INTEGER, TARGET, INTENT(IN) :: mill_in(3, ngm)
    COMPLEX(DP), TARGET, INTENT(IN) :: rhout_g_in(ngm, nspin)
    COMPLEX(DP), TARGET, INTENT(INOUT) :: rhoin_g_inout(ngm, nspin)
    REAL(DP), INTENT(OUT) :: dr2_out
    LOGICAL, INTENT(OUT) :: conv_out, did_upd_out
    REAL(C_DOUBLE), TARGET :: dr2_c
    INTEGER(C_INT), TARGET :: conv_c, upd_c
    INTEGER :: usm

    usm = MERGE(1, 0, use_stoner_in)
    !$acc data present_or_copyin(mill_in)
    !$acc host_data use_device(gg_in, mill_in, rhout_g_in, rhoin_g_inout)
    CALL qe_mix_rho_blt_gpu( &
        INT(ngm, C_INT), INT(ngms, C_INT), INT(nspin, C_INT), INT(gstart, C_INT), &
        INT(iter, C_INT), INT(n_iter, C_INT), INT(imix, C_INT), &
        INT(nr1s, C_INT), INT(nr2s, C_INT), INT(nr3s, C_INT), &
        INT(nr1xs, C_INT), INT(nr2xs, C_INT), INT(nr3xs, C_INT), INT(nnr_s, C_INT), INT(usm, C_INT), &
        REAL(alphamix, C_DOUBLE), REAL(tr2, C_DOUBLE), REAL(tr2_min, C_DOUBLE), &
        REAL(fac_c, C_DOUBLE), REAL(fac_m, C_DOUBLE), REAL(tpiba2, C_DOUBLE), &
        C_LOC(gg_in(1)), C_LOC(mill_in(1,1)), C_LOC(rhout_g_in(1,1)), C_LOC(rhoin_g_inout(1,1)), &
        C_LOC(dr2_c), C_LOC(conv_c), C_LOC(upd_c) )
    !$acc end host_data
    !$acc end data
    dr2_out = REAL(dr2_c, DP)
    conv_out = (conv_c /= 0_C_INT)
    did_upd_out = (upd_c /= 0_C_INT)
  END SUBROUTINE qe_call_mix_rho_blt_gpu

  ! 100% GPU-resident Broyden / Spin-Aware Kerker density mixer wrapper (eliminates 6s PCIe/disk churn!)
  SUBROUTINE qe_call_mix_rho_gpu( &
      ngm, ngms, nspin, gstart, iter, n_iter, imix, &
      alphamix, tr2, tr2_min, fac_c, fac_m, tpiba2, &
      gg_in, rhout_g_in, rhoin_g_inout, dr2_out, conv_out, did_upd_out )
    INTEGER, INTENT(IN) :: ngm, ngms, nspin, gstart, iter, n_iter, imix
    REAL(DP), INTENT(IN) :: alphamix, tr2, tr2_min, fac_c, fac_m, tpiba2
    REAL(DP), TARGET, INTENT(IN) :: gg_in(ngm)
    COMPLEX(DP), TARGET, INTENT(IN) :: rhout_g_in(ngm, nspin)
    COMPLEX(DP), TARGET, INTENT(INOUT) :: rhoin_g_inout(ngm, nspin)
    REAL(DP), INTENT(OUT) :: dr2_out
    LOGICAL, INTENT(OUT) :: conv_out, did_upd_out
    REAL(C_DOUBLE), TARGET :: dr2_c
    INTEGER(C_INT), TARGET :: conv_c, upd_c

    !$acc host_data use_device(gg_in, rhout_g_in, rhoin_g_inout)
    CALL qe_mix_rho_gpu( &
        INT(ngm, C_INT), INT(ngms, C_INT), INT(nspin, C_INT), INT(gstart, C_INT), &
        INT(iter, C_INT), INT(n_iter, C_INT), INT(imix, C_INT), &
        REAL(alphamix, C_DOUBLE), REAL(tr2, C_DOUBLE), REAL(tr2_min, C_DOUBLE), &
        REAL(fac_c, C_DOUBLE), REAL(fac_m, C_DOUBLE), REAL(tpiba2, C_DOUBLE), &
        C_LOC(gg_in(1)), C_LOC(rhout_g_in(1,1)), C_LOC(rhoin_g_inout(1,1)), &
        C_LOC(dr2_c), C_LOC(conv_c), C_LOC(upd_c) )
    !$acc end host_data
    dr2_out = REAL(dr2_c, DP)
    conv_out = (conv_c /= 0_C_INT)
    did_upd_out = (upd_c /= 0_C_INT)
  END SUBROUTINE qe_call_mix_rho_gpu

  SUBROUTINE qe_call_mg_downsample_v( &
      nr1f, nr2f, nr3f, nr1xf, nr2xf, nr3xf, nnr_vf, &
      nr1c, nr2c, nr3c, nnr_vc, domag_in, v_fine_in, v_coarse_out )
    INTEGER, INTENT(IN) :: nr1f, nr2f, nr3f, nr1xf, nr2xf, nr3xf, nnr_vf
    INTEGER, INTENT(IN) :: nr1c, nr2c, nr3c, nnr_vc
    LOGICAL, INTENT(IN) :: domag_in
    REAL(DP), TARGET, INTENT(IN) :: v_fine_in(nnr_vf, 4)
    REAL(DP), TARGET, INTENT(OUT) :: v_coarse_out(nnr_vc, 4)
    INTEGER :: dm
    dm = MERGE(1, 0, domag_in)
    !$acc data present(v_fine_in, v_coarse_out)
    !$acc host_data use_device(v_fine_in, v_coarse_out)
    CALL qe_mg_downsample_v_gpu( &
        INT(nr1f, C_INT), INT(nr2f, C_INT), INT(nr3f, C_INT), &
        INT(nr1xf, C_INT), INT(nr2xf, C_INT), INT(nr3xf, C_INT), INT(nnr_vf, C_INT), &
        INT(nr1c, C_INT), INT(nr2c, C_INT), INT(nr3c, C_INT), INT(nnr_vc, C_INT), &
        INT(dm, C_INT), C_LOC(v_fine_in(1,1)), C_LOC(v_coarse_out(1,1)) )
    !$acc end host_data
    !$acc end data
  END SUBROUTINE qe_call_mg_downsample_v

  SUBROUTINE qe_call_mg_prolongate_rho( &
      nr1c, nr2c, nr3c, nnr_rc, &
      nr1f, nr2f, nr3f, nr1xf, nr2xf, nr3xf, nnr_rf, &
      domag_in, rho_coarse_in, rho_fine_out )
    INTEGER, INTENT(IN) :: nr1c, nr2c, nr3c, nnr_rc
    INTEGER, INTENT(IN) :: nr1f, nr2f, nr3f, nr1xf, nr2xf, nr3xf, nnr_rf
    LOGICAL, INTENT(IN) :: domag_in
    REAL(DP), TARGET, INTENT(IN) :: rho_coarse_in(nnr_rc, 4)
    REAL(DP), TARGET, INTENT(OUT) :: rho_fine_out(nnr_rf, 4)
    INTEGER :: dm
    dm = MERGE(1, 0, domag_in)
    !$acc data present(rho_coarse_in, rho_fine_out)
    !$acc host_data use_device(rho_coarse_in, rho_fine_out)
    CALL qe_mg_prolongate_rho_gpu( &
        INT(nr1c, C_INT), INT(nr2c, C_INT), INT(nr3c, C_INT), INT(nnr_rc, C_INT), &
        INT(nr1f, C_INT), INT(nr2f, C_INT), INT(nr3f, C_INT), &
        INT(nr1xf, C_INT), INT(nr2xf, C_INT), INT(nr3xf, C_INT), INT(nnr_rf, C_INT), &
        INT(dm, C_INT), C_LOC(rho_coarse_in(1,1)), C_LOC(rho_fine_out(1,1)) )
    !$acc end host_data
    !$acc end data
  END SUBROUTINE qe_call_mg_prolongate_rho

  SUBROUTINE qe_call_mg_norm_evc( npwx, npw_c, nbnd, npol, evc_inout )
    INTEGER, INTENT(IN) :: npwx, npw_c, nbnd, npol
    COMPLEX(DP), TARGET, INTENT(INOUT) :: evc_inout(npwx*npol, nbnd)
    !$acc data present(evc_inout)
    !$acc host_data use_device(evc_inout)
    CALL qe_cegterg_norm_cols_gpu( &
        INT(npwx, C_INT), INT(npw_c, C_INT), INT(nbnd, C_INT), INT(npol, C_INT), &
        C_LOC(evc_inout(1,1)) )
    !$acc end host_data
    !$acc end data
  END SUBROUTINE qe_call_mg_norm_evc

  SUBROUTINE qe_call_cbands_multistream_gpu( &
      n_workers, nks, n_act_k, act_ks_in, &
      nr1s, nr2s, nr3s, nr1xs, nr2xs, nr3xs, nnr_s, nnr_v, &
      npwx, nbnd, nkb, nhm, nat, ntyp, nr1p, nr2p, nr3p, &
      domag_in, use_fp32_vloc, init_sc_is_id_in, maxter, &
      ethr, empty_ethr, tpiba2, &
      ngk_in, xk_in, btype_in, ofsbeta_in, ityp_in, nh_in, tau_in, &
      igk_k_in, mill_in, g_in, v_in, eigts1_in, eigts2_in, eigts3_in, deeq_nc_in, &
      et_inout, fail_k_out, avg_iter_out, rc_out )
    INTEGER, INTENT(IN) :: n_workers, nks, n_act_k
    INTEGER, TARGET, INTENT(IN) :: act_ks_in(n_act_k)
    INTEGER, INTENT(IN) :: nr1s, nr2s, nr3s, nr1xs, nr2xs, nr3xs, nnr_s, nnr_v
    INTEGER, INTENT(IN) :: npwx, nbnd, nkb, nhm, nat, ntyp, nr1p, nr2p, nr3p
    INTEGER, INTENT(IN) :: use_fp32_vloc, maxter
    LOGICAL, INTENT(IN) :: domag_in, init_sc_is_id_in
    REAL(DP), INTENT(IN) :: ethr, empty_ethr, tpiba2
    INTEGER, TARGET, INTENT(IN) :: ngk_in(nks), btype_in(nbnd, nks)
    INTEGER, TARGET, INTENT(IN) :: ofsbeta_in(nat), ityp_in(nat), nh_in(ntyp)
    REAL(DP), TARGET, INTENT(IN) :: xk_in(3, nks), tau_in(3, nat)
    INTEGER, TARGET, INTENT(IN) :: igk_k_in(npwx, nks), mill_in(3, *)
    REAL(DP), TARGET, INTENT(IN) :: g_in(3, *), v_in(nnr_v, 4)
    COMPLEX(DP), TARGET, INTENT(IN) :: eigts1_in(-nr1p:nr1p, nat)
    COMPLEX(DP), TARGET, INTENT(IN) :: eigts2_in(-nr2p:nr2p, nat)
    COMPLEX(DP), TARGET, INTENT(IN) :: eigts3_in(-nr3p:nr3p, nat)
    COMPLEX(DP), TARGET, INTENT(IN) :: deeq_nc_in(nhm, nhm, nat, 4)
    REAL(DP), TARGET, INTENT(INOUT) :: et_inout(nbnd, nks)
    INTEGER(C_INT), TARGET, INTENT(OUT) :: fail_k_out(n_act_k)
    REAL(DP), INTENT(OUT) :: avg_iter_out
    INTEGER, INTENT(OUT) :: rc_out
    COMPLEX(DP), ALLOCATABLE, TARGET :: deeq_host(:,:,:,:)
    REAL(C_DOUBLE), TARGET :: avg_c
    INTEGER :: dm, isid

    dm = MERGE(1, 0, domag_in)
    isid = MERGE(1, 0, init_sc_is_id_in)
    ALLOCATE( deeq_host(nhm, nhm, nat, 4) )
    deeq_host = deeq_nc_in
    !$acc data present_or_copyin(igk_k_in, mill_in, g_in, v_in, eigts1_in, eigts2_in, eigts3_in, deeq_nc_in)
    !$acc host_data use_device(igk_k_in, mill_in, g_in, v_in, eigts1_in, eigts2_in, eigts3_in, deeq_nc_in)
    rc_out = INT( qe_cbands_multistream_gpu( &
        INT(n_workers, C_INT), INT(nks, C_INT), INT(n_act_k, C_INT), C_LOC(act_ks_in(1)), &
        INT(nr1s, C_INT), INT(nr2s, C_INT), INT(nr3s, C_INT), &
        INT(nr1xs, C_INT), INT(nr2xs, C_INT), INT(nr3xs, C_INT), INT(nnr_s, C_INT), INT(nnr_v, C_INT), &
        INT(npwx, C_INT), INT(nbnd, C_INT), INT(nkb, C_INT), INT(nhm, C_INT), &
        INT(nat, C_INT), INT(ntyp, C_INT), INT(nr1p, C_INT), INT(nr2p, C_INT), INT(nr3p, C_INT), &
        INT(dm, C_INT), INT(use_fp32_vloc, C_INT), INT(isid, C_INT), INT(maxter, C_INT), &
        REAL(ethr, C_DOUBLE), REAL(empty_ethr, C_DOUBLE), REAL(tpiba2, C_DOUBLE), &
        C_LOC(ngk_in(1)), C_LOC(xk_in(1,1)), C_LOC(btype_in(1,1)), &
        C_LOC(ofsbeta_in(1)), C_LOC(ityp_in(1)), C_LOC(nh_in(1)), C_LOC(tau_in(1,1)), C_LOC(deeq_host(1,1,1,1)), &
        C_LOC(igk_k_in(1,1)), C_LOC(mill_in(1,1)), C_LOC(g_in(1,1)), C_LOC(v_in(1,1)), &
        C_LOC(eigts1_in(-nr1p,1)), C_LOC(eigts2_in(-nr2p,1)), C_LOC(eigts3_in(-nr3p,1)), C_LOC(deeq_nc_in(1,1,1,1)), &
        C_LOC(et_inout(1,1)), C_LOC(fail_k_out(1)), C_LOC(avg_c) ) )
    !$acc end host_data
    !$acc end data
    avg_iter_out = REAL(avg_c, DP)
    DEALLOCATE( deeq_host )
  END SUBROUTINE qe_call_cbands_multistream_gpu

  SUBROUTINE qe_call_sum_band_multistream_ldos_gpu( &
      n_workers, nks, n_act_k, act_ks_in, &
      nr1, nr2, nr3, nr1x, nr2x, nr3x, nnr_s, nnr_rho, &
      npwx, nbnd, ibnd_start, ibnd_end, domag_in, use_fp32, omega_in, &
      ngk_in, wg_in, w_ldos_in, igk_k_in, mill_in, rho_inout, rc_out )
    INTEGER, INTENT(IN) :: n_workers, nks, n_act_k
    INTEGER, TARGET, INTENT(IN) :: act_ks_in(n_act_k)
    INTEGER, INTENT(IN) :: nr1, nr2, nr3, nr1x, nr2x, nr3x, nnr_s, nnr_rho
    INTEGER, INTENT(IN) :: npwx, nbnd, ibnd_start, ibnd_end, use_fp32
    LOGICAL, INTENT(IN) :: domag_in
    REAL(DP), INTENT(IN) :: omega_in
    INTEGER, TARGET, INTENT(IN) :: ngk_in(nks), igk_k_in(npwx, nks), mill_in(3, *)
    REAL(DP), TARGET, INTENT(IN) :: wg_in(nbnd, nks), w_ldos_in(nbnd, nks)
    REAL(DP), TARGET, INTENT(INOUT) :: rho_inout(nnr_rho, 4)
    INTEGER, INTENT(OUT) :: rc_out
    INTEGER :: dm
    dm = MERGE(1, 0, domag_in)
    !$acc data present_or_copyin(igk_k_in, mill_in) present(rho_inout)
    !$acc host_data use_device(igk_k_in, mill_in, rho_inout)
    rc_out = INT( qe_sum_band_multistream_ldos_gpu( &
        INT(n_workers, C_INT), INT(nks, C_INT), INT(n_act_k, C_INT), C_LOC(act_ks_in(1)), &
        INT(nr1, C_INT), INT(nr2, C_INT), INT(nr3, C_INT), &
        INT(nr1x, C_INT), INT(nr2x, C_INT), INT(nr3x, C_INT), INT(nnr_s, C_INT), INT(nnr_rho, C_INT), &
        INT(npwx, C_INT), INT(nbnd, C_INT), INT(ibnd_start, C_INT), INT(ibnd_end, C_INT), &
        INT(dm, C_INT), INT(use_fp32, C_INT), REAL(omega_in, C_DOUBLE), &
        C_LOC(ngk_in(1)), C_LOC(wg_in(1,1)), C_LOC(w_ldos_in(1,1)), &
        C_LOC(igk_k_in(1,1)), C_LOC(mill_in(1,1)), C_LOC(rho_inout(1,1)) ) )
    !$acc end host_data
    !$acc end data
  END SUBROUTINE qe_call_sum_band_multistream_ldos_gpu

  SUBROUTINE qe_call_sum_band_multistream_gpu( &
      n_workers, nks, n_act_k, act_ks_in, &
      nr1, nr2, nr3, nr1x, nr2x, nr3x, nnr_s, nnr_rho, &
      npwx, nbnd, ibnd_start, ibnd_end, domag_in, use_fp32, omega_in, &
      ngk_in, wg_in, igk_k_in, mill_in, rho_inout, rc_out )
    INTEGER, INTENT(IN) :: n_workers, nks, n_act_k
    INTEGER, TARGET, INTENT(IN) :: act_ks_in(n_act_k)
    INTEGER, INTENT(IN) :: nr1, nr2, nr3, nr1x, nr2x, nr3x, nnr_s, nnr_rho
    INTEGER, INTENT(IN) :: npwx, nbnd, ibnd_start, ibnd_end, use_fp32
    LOGICAL, INTENT(IN) :: domag_in
    REAL(DP), INTENT(IN) :: omega_in
    INTEGER, TARGET, INTENT(IN) :: ngk_in(nks), igk_k_in(npwx, nks), mill_in(3, *)
    REAL(DP), TARGET, INTENT(IN) :: wg_in(nbnd, nks)
    REAL(DP), TARGET, INTENT(INOUT) :: rho_inout(nnr_rho, 4)
    INTEGER, INTENT(OUT) :: rc_out
    INTEGER :: dm
    dm = MERGE(1, 0, domag_in)
    !$acc data present_or_copyin(igk_k_in, mill_in) present(rho_inout)
    !$acc host_data use_device(igk_k_in, mill_in, rho_inout)
    rc_out = INT( qe_sum_band_multistream_gpu( &
        INT(n_workers, C_INT), INT(nks, C_INT), INT(n_act_k, C_INT), C_LOC(act_ks_in(1)), &
        INT(nr1, C_INT), INT(nr2, C_INT), INT(nr3, C_INT), &
        INT(nr1x, C_INT), INT(nr2x, C_INT), INT(nr3x, C_INT), INT(nnr_s, C_INT), INT(nnr_rho, C_INT), &
        INT(npwx, C_INT), INT(nbnd, C_INT), INT(ibnd_start, C_INT), INT(ibnd_end, C_INT), &
        INT(dm, C_INT), INT(use_fp32, C_INT), REAL(omega_in, C_DOUBLE), &
        C_LOC(ngk_in(1)), C_LOC(wg_in(1,1)), C_LOC(igk_k_in(1,1)), C_LOC(mill_in(1,1)), C_LOC(rho_inout(1,1)) ) )
    !$acc end host_data
    !$acc end data
  END SUBROUTINE qe_call_sum_band_multistream_gpu

  SUBROUTINE qe_call_k1_apply_chi0_multistream_gpu( &
      n_workers, nks, n_act_k, act_ks_in, wk_eff_in, &
      nr1s, nr2s, nr3s, nr1xs, nr2xs, nr3xs, nnr_s, nnr_v, &
      npwx, nbnd, nkb, nhm, nat, ntyp, nr1p, nr2p, nr3p, &
      use_mp_in, include_vnl1_in, has_local_v_in, compute_diag_in, build_deflate_in, &
      stern_tol, omega_in, &
      ngk_in, xk_in, et_in, f_all_in, fp_all_in, n_act_all_in, D_all_in, &
      ofsbeta_in, ityp_in, nh_in, tau_in, &
      igk_k_in, mill_in, v_in, v_tot_s_in, eigts1_in, eigts2_in, eigts3_in, &
      deeq_nc_in, deeq_d1_d_in, deeq_d1_h_in, &
      g2kin_all_in, h_diag_all_in, drho_s_inout, num_dmu_out, &
      q_inter_out, q_intra_out, site_v1_out, site_v1_ef_out, rc_out )
    INTEGER, INTENT(IN) :: n_workers, nks, n_act_k
    INTEGER, TARGET, INTENT(IN) :: act_ks_in(n_act_k)
    REAL(DP), TARGET, INTENT(IN) :: wk_eff_in(n_act_k)
    INTEGER, INTENT(IN) :: nr1s, nr2s, nr3s, nr1xs, nr2xs, nr3xs, nnr_s, nnr_v
    INTEGER, INTENT(IN) :: npwx, nbnd, nkb, nhm, nat, ntyp, nr1p, nr2p, nr3p
    LOGICAL, INTENT(IN) :: use_mp_in, include_vnl1_in, has_local_v_in, compute_diag_in, build_deflate_in
    REAL(DP), INTENT(IN) :: stern_tol, omega_in
    INTEGER, TARGET, INTENT(IN) :: ngk_in(nks), n_act_all_in(nks)
    INTEGER, TARGET, INTENT(IN) :: ofsbeta_in(nat), ityp_in(nat), nh_in(ntyp)
    REAL(DP), TARGET, INTENT(IN) :: xk_in(3, nks), et_in(nbnd, nks), f_all_in(nbnd, nks), fp_all_in(nbnd, nks)
    REAL(DP), TARGET, INTENT(IN) :: D_all_in(nbnd, nbnd, nks), tau_in(3, nat)
    INTEGER, TARGET, INTENT(IN) :: igk_k_in(npwx, nks), mill_in(3, *)
    REAL(DP), TARGET, INTENT(IN) :: v_in(nnr_v, 4), v_tot_s_in(nnr_s, 4)
    COMPLEX(DP), TARGET, INTENT(IN) :: eigts1_in(-nr1p:nr1p, nat)
    COMPLEX(DP), TARGET, INTENT(IN) :: eigts2_in(-nr2p:nr2p, nat)
    COMPLEX(DP), TARGET, INTENT(IN) :: eigts3_in(-nr3p:nr3p, nat)
    COMPLEX(DP), TARGET, INTENT(IN) :: deeq_nc_in(nhm, nhm, nat, 4)
    COMPLEX(DP), TARGET, INTENT(IN) :: deeq_d1_d_in(nhm, nhm, nat, 4), deeq_d1_h_in(nhm, nhm, nat, 4)
    REAL(DP), TARGET, INTENT(IN) :: g2kin_all_in(npwx, nks), h_diag_all_in(npwx, 2, nks)
    REAL(DP), TARGET, INTENT(INOUT) :: drho_s_inout(nnr_s, 4)
    REAL(DP), INTENT(OUT) :: num_dmu_out, q_inter_out, q_intra_out
    REAL(DP), TARGET, INTENT(INOUT) :: site_v1_out(nat), site_v1_ef_out(nat)
    INTEGER, INTENT(OUT) :: rc_out
    REAL(C_DOUBLE), TARGET :: num_c, qi_c, qa_c
    INTEGER :: ump, ivnl, hlv, cdiag, bdef

    ump   = MERGE(1, 0, use_mp_in)
    ivnl  = MERGE(1, 0, include_vnl1_in)
    hlv   = MERGE(1, 0, has_local_v_in)
    cdiag = MERGE(1, 0, compute_diag_in)
    bdef  = MERGE(1, 0, build_deflate_in)
    num_c = 0.0_C_DOUBLE; qi_c = 0.0_C_DOUBLE; qa_c = 0.0_C_DOUBLE
    !$acc data present_or_copyin(igk_k_in, mill_in, v_in, v_tot_s_in, eigts1_in, eigts2_in, eigts3_in, deeq_nc_in, deeq_d1_d_in, g2kin_all_in, h_diag_all_in) present(drho_s_inout)
    !$acc host_data use_device(igk_k_in, mill_in, v_in, v_tot_s_in, eigts1_in, eigts2_in, eigts3_in, deeq_nc_in, deeq_d1_d_in, g2kin_all_in, h_diag_all_in, drho_s_inout)
    rc_out = INT( qe_k1_apply_chi0_multistream_gpu( &
        INT(n_workers, C_INT), INT(nks, C_INT), INT(n_act_k, C_INT), C_LOC(act_ks_in(1)), C_LOC(wk_eff_in(1)), &
        INT(nr1s, C_INT), INT(nr2s, C_INT), INT(nr3s, C_INT), &
        INT(nr1xs, C_INT), INT(nr2xs, C_INT), INT(nr3xs, C_INT), INT(nnr_s, C_INT), INT(nnr_v, C_INT), &
        INT(npwx, C_INT), INT(nbnd, C_INT), INT(nkb, C_INT), INT(nhm, C_INT), &
        INT(nat, C_INT), INT(ntyp, C_INT), INT(nr1p, C_INT), INT(nr2p, C_INT), INT(nr3p, C_INT), &
        INT(ump, C_INT), INT(ivnl, C_INT), INT(hlv, C_INT), INT(cdiag, C_INT), INT(bdef, C_INT), &
        REAL(stern_tol, C_DOUBLE), REAL(omega_in, C_DOUBLE), &
        C_LOC(ngk_in(1)), C_LOC(xk_in(1,1)), C_LOC(et_in(1,1)), C_LOC(f_all_in(1,1)), &
        C_LOC(fp_all_in(1,1)), C_LOC(n_act_all_in(1)), C_LOC(D_all_in(1,1,1)), &
        C_LOC(ofsbeta_in(1)), C_LOC(ityp_in(1)), C_LOC(nh_in(1)), C_LOC(tau_in(1,1)), &
        C_LOC(igk_k_in(1,1)), C_LOC(mill_in(1,1)), C_LOC(v_in(1,1)), C_LOC(v_tot_s_in(1,1)), &
        C_LOC(eigts1_in(-nr1p,1)), C_LOC(eigts2_in(-nr2p,1)), C_LOC(eigts3_in(-nr3p,1)), &
        C_LOC(deeq_nc_in(1,1,1,1)), C_LOC(deeq_d1_d_in(1,1,1,1)), C_LOC(deeq_d1_h_in(1,1,1,1)), &
        C_LOC(g2kin_all_in(1,1)), C_LOC(h_diag_all_in(1,1,1)), &
        C_LOC(drho_s_inout(1,1)), C_LOC(num_c), &
        C_LOC(qi_c), C_LOC(qa_c), C_LOC(site_v1_out(1)), C_LOC(site_v1_ef_out(1)) ) )
    !$acc end host_data
    !$acc end data
    num_dmu_out = REAL(num_c, DP)
    q_inter_out = REAL(qi_c, DP)
    q_intra_out = REAL(qa_c, DP)
  END SUBROUTINE qe_call_k1_apply_chi0_multistream_gpu

  ! ---- Wave 6 Pillar 1: Spin-Decoupled Collinear-to-SOC Predictor Wrappers ----
  SUBROUTINE qe_call_col_build_v( nnr_s, nnr_v, m_hat_in, vrs_in, v_up_out, v_dn_out )
    INTEGER, INTENT(IN) :: nnr_s, nnr_v
    REAL(DP), TARGET, INTENT(IN) :: m_hat_in(3)
    REAL(DP), TARGET, INTENT(IN) :: vrs_in(nnr_v, 4)
    REAL(DP), TARGET, INTENT(OUT) :: v_up_out(nnr_s), v_dn_out(nnr_s)
    !$acc data present_or_copyin(vrs_in) present(v_up_out, v_dn_out)
    !$acc host_data use_device(vrs_in, v_up_out, v_dn_out)
    CALL qe_col_build_v_gpu( INT(nnr_s, C_INT), INT(nnr_v, C_INT), C_LOC(m_hat_in(1)), &
                             C_LOC(vrs_in(1,1)), C_LOC(v_up_out(1)), C_LOC(v_dn_out(1)) )
    !$acc end host_data
    !$acc end data
  END SUBROUTINE qe_call_col_build_v

  SUBROUTINE qe_call_col_split_evc( npwx, npw, nbnd, n_up, n_dn, chi_up_in, chi_dn_in, evc_inout )
    INTEGER, INTENT(IN) :: npwx, npw, nbnd, n_up, n_dn
    COMPLEX(DP), TARGET, INTENT(IN) :: chi_up_in(2), chi_dn_in(2)
    COMPLEX(DP), TARGET, INTENT(INOUT) :: evc_inout(npwx*2, nbnd)
    !$acc host_data use_device(evc_inout)
    CALL qe_col_split_evc_gpu( INT(npwx, C_INT), INT(npw, C_INT), INT(nbnd, C_INT), &
                               INT(n_up, C_INT), INT(n_dn, C_INT), &
                               C_LOC(chi_up_in(1)), C_LOC(chi_dn_in(1)), C_LOC(evc_inout(1,1)) )
    !$acc end host_data
  END SUBROUTINE qe_call_col_split_evc

  SUBROUTINE qe_call_col_lift_evc( npwx, npw, nbnd, n_up, n_dn, chi_up_in, chi_dn_in, spin_in, idx_in, evc_inout )
    INTEGER, INTENT(IN) :: npwx, npw, nbnd, n_up, n_dn
    COMPLEX(DP), TARGET, INTENT(IN) :: chi_up_in(2), chi_dn_in(2)
    INTEGER(C_INT), TARGET, INTENT(IN) :: spin_in(nbnd), idx_in(nbnd)
    COMPLEX(DP), TARGET, INTENT(INOUT) :: evc_inout(npwx*2, nbnd)
    !$acc host_data use_device(evc_inout)
    CALL qe_col_lift_evc_gpu( INT(npwx, C_INT), INT(npw, C_INT), INT(nbnd, C_INT), &
                              INT(n_up, C_INT), INT(n_dn, C_INT), &
                              C_LOC(chi_up_in(1)), C_LOC(chi_dn_in(1)), &
                              C_LOC(spin_in(1)), C_LOC(idx_in(1)), C_LOC(evc_inout(1,1)) )
    !$acc end host_data
  END SUBROUTINE qe_call_col_lift_evc

  SUBROUTINE qe_call_col_solve_k( &
      nr1s, nr2s, nr3s, nr1xs, nr2xs, nr3xs, nnr_s, &
      npwx, npw, n_up, n_dn, n_occ_up, n_occ_dn, &
      nkb, nhm, nat, ntyp, nr1p, nr2p, nr3p, &
      use_fp32_vloc, ozaki_mode, init_sc_is_id_in, dual_stream_in, maxter, &
      ethr, empty_ethr, &
      ofsbeta_in, ityp_in, nh_in, q_in, tau_in, &
      igk_in, mill_in, g2kin_in, v_up_in, v_dn_in, &
      eigts1_in, eigts2_in, eigts3_in, vkb_sp_in, deeq_up_in, deeq_dn_in, &
      n_4f_proj, oc_shift_ry, p4f_cptr, &
      evc_inout, e_up_out, e_dn_out, avg_iter_out, rc_out )
    INTEGER, INTENT(IN) :: nr1s, nr2s, nr3s, nr1xs, nr2xs, nr3xs, nnr_s
    INTEGER, INTENT(IN) :: npwx, npw, n_up, n_dn, n_occ_up, n_occ_dn
    INTEGER, INTENT(IN) :: nkb, nhm, nat, ntyp, nr1p, nr2p, nr3p
    INTEGER, INTENT(IN) :: use_fp32_vloc, ozaki_mode, maxter, n_4f_proj
    LOGICAL, INTENT(IN) :: init_sc_is_id_in, dual_stream_in
    REAL(DP), INTENT(IN) :: ethr, empty_ethr, oc_shift_ry
    INTEGER, TARGET, INTENT(IN) :: ofsbeta_in(nat), ityp_in(nat), nh_in(ntyp)
    REAL(DP), TARGET, INTENT(IN) :: q_in(3), tau_in(3, nat)
    INTEGER, TARGET, INTENT(IN) :: igk_in(npwx), mill_in(3, *)
    REAL(DP), TARGET, INTENT(IN) :: g2kin_in(npwx), v_up_in(nnr_s), v_dn_in(nnr_s)
    COMPLEX(DP), TARGET, INTENT(IN) :: eigts1_in(-nr1p:nr1p, nat)
    COMPLEX(DP), TARGET, INTENT(IN) :: eigts2_in(-nr2p:nr2p, nat)
    COMPLEX(DP), TARGET, INTENT(IN) :: eigts3_in(-nr3p:nr3p, nat)
    COMPLEX(DP), TARGET, INTENT(IN) :: vkb_sp_in(npwx, nhm, ntyp)
    COMPLEX(DP), TARGET, INTENT(IN) :: deeq_up_in(nhm, nhm, nat), deeq_dn_in(nhm, nhm, nat)
    TYPE(C_PTR), INTENT(IN) :: p4f_cptr
    COMPLEX(DP), TARGET, INTENT(INOUT) :: evc_inout(npwx*2, n_up + n_dn)
    REAL(DP), TARGET, INTENT(OUT) :: e_up_out(n_up), e_dn_out(n_dn)
    REAL(DP), INTENT(OUT) :: avg_iter_out
    INTEGER, INTENT(OUT) :: rc_out
    COMPLEX(DP), ALLOCATABLE, TARGET :: deeq_up_h(:,:,:), deeq_dn_h(:,:,:)
    REAL(C_DOUBLE), TARGET :: avg_c
    INTEGER :: isid, ds

    isid = MERGE(1, 0, init_sc_is_id_in)
    ds   = MERGE(1, 0, dual_stream_in)
    ALLOCATE( deeq_up_h(nhm, nhm, nat), deeq_dn_h(nhm, nhm, nat) )
    deeq_up_h = deeq_up_in
    deeq_dn_h = deeq_dn_in
    !$acc data present_or_copyin(igk_in, mill_in, g2kin_in, eigts1_in, eigts2_in, eigts3_in) &
    !$acc      present(v_up_in, v_dn_in, vkb_sp_in, deeq_up_in, deeq_dn_in, evc_inout)
    !$acc host_data use_device(igk_in, mill_in, g2kin_in, v_up_in, v_dn_in, eigts1_in, eigts2_in, eigts3_in, vkb_sp_in, deeq_up_in, deeq_dn_in, evc_inout)
    rc_out = INT( qe_col_solve_k_gpu( &
        INT(nr1s, C_INT), INT(nr2s, C_INT), INT(nr3s, C_INT), &
        INT(nr1xs, C_INT), INT(nr2xs, C_INT), INT(nr3xs, C_INT), INT(nnr_s, C_INT), &
        INT(npwx, C_INT), INT(npw, C_INT), INT(n_up, C_INT), INT(n_dn, C_INT), &
        INT(n_occ_up, C_INT), INT(n_occ_dn, C_INT), &
        INT(nkb, C_INT), INT(nhm, C_INT), INT(nat, C_INT), INT(ntyp, C_INT), &
        INT(nr1p, C_INT), INT(nr2p, C_INT), INT(nr3p, C_INT), &
        INT(use_fp32_vloc, C_INT), INT(ozaki_mode, C_INT), INT(isid, C_INT), INT(ds, C_INT), INT(maxter, C_INT), &
        REAL(ethr, C_DOUBLE), REAL(empty_ethr, C_DOUBLE), &
        C_LOC(ofsbeta_in(1)), C_LOC(ityp_in(1)), C_LOC(nh_in(1)), C_LOC(q_in(1)), C_LOC(tau_in(1,1)), &
        C_LOC(deeq_up_h(1,1,1)), C_LOC(deeq_dn_h(1,1,1)), &
        C_LOC(igk_in(1)), C_LOC(mill_in(1,1)), C_LOC(g2kin_in(1)), C_LOC(v_up_in(1)), C_LOC(v_dn_in(1)), &
        C_LOC(eigts1_in(-nr1p,1)), C_LOC(eigts2_in(-nr2p,1)), C_LOC(eigts3_in(-nr3p,1)), &
        C_LOC(vkb_sp_in(1,1,1)), C_LOC(deeq_up_in(1,1,1)), C_LOC(deeq_dn_in(1,1,1)), &
        INT(n_4f_proj, C_INT), REAL(oc_shift_ry, C_DOUBLE), p4f_cptr, &
        C_LOC(evc_inout(1,1)), C_LOC(e_up_out(1)), C_LOC(e_dn_out(1)), C_LOC(avg_c) ) )
    !$acc end host_data
    !$acc end data
    DEALLOCATE( deeq_up_h, deeq_dn_h )
    avg_iter_out = REAL(avg_c, DP)
  END SUBROUTINE qe_call_col_solve_k

  SUBROUTINE qe_call_sum_band_col( &
      nr1, nr2, nr3, nr1x, nr2x, nr3x, nnr_s, &
      npwx, npw, n_up, n_dn, use_fp32, omega_in, &
      igk_in, mill_in, wg_up_in, wg_dn_in, evc_in, rho_up_inout, rho_dn_inout )
    INTEGER, INTENT(IN) :: nr1, nr2, nr3, nr1x, nr2x, nr3x, nnr_s
    INTEGER, INTENT(IN) :: npwx, npw, n_up, n_dn, use_fp32
    REAL(DP), INTENT(IN) :: omega_in
    INTEGER, TARGET, INTENT(IN) :: igk_in(npwx), mill_in(3, *)
    REAL(DP), TARGET, INTENT(IN) :: wg_up_in(n_up), wg_dn_in(n_dn)
    COMPLEX(DP), TARGET, INTENT(IN) :: evc_in(npwx*2, n_up + n_dn)
    REAL(DP), TARGET, INTENT(INOUT) :: rho_up_inout(nnr_s), rho_dn_inout(nnr_s)
    !$acc data present_or_copyin(igk_in, mill_in) present(evc_in, rho_up_inout, rho_dn_inout)
    !$acc host_data use_device(igk_in, mill_in, evc_in, rho_up_inout, rho_dn_inout)
    CALL qe_sum_band_col_gpu( &
        INT(nr1, C_INT), INT(nr2, C_INT), INT(nr3, C_INT), &
        INT(nr1x, C_INT), INT(nr2x, C_INT), INT(nr3x, C_INT), INT(nnr_s, C_INT), &
        INT(npwx, C_INT), INT(npw, C_INT), INT(n_up, C_INT), INT(n_dn, C_INT), &
        INT(use_fp32, C_INT), REAL(omega_in, C_DOUBLE), &
        C_LOC(igk_in(1)), C_LOC(mill_in(1,1)), C_LOC(wg_up_in(1)), C_LOC(wg_dn_in(1)), &
        C_LOC(evc_in(1,1)), C_LOC(rho_up_inout(1)), C_LOC(rho_dn_inout(1)) )
    !$acc end host_data
    !$acc end data
  END SUBROUTINE qe_call_sum_band_col

  SUBROUTINE qe_call_col_combine_rho( nnr_s, nnr_rho, m_hat_in, rho_up_in, rho_dn_in, rho_out )
    INTEGER, INTENT(IN) :: nnr_s, nnr_rho
    REAL(DP), TARGET, INTENT(IN) :: m_hat_in(3)
    REAL(DP), TARGET, INTENT(IN) :: rho_up_in(nnr_s), rho_dn_in(nnr_s)
    REAL(DP), TARGET, INTENT(INOUT) :: rho_out(nnr_rho, 4)
    !$acc host_data use_device(rho_up_in, rho_dn_in, rho_out)
    CALL qe_col_combine_rho_gpu( INT(nnr_s, C_INT), INT(nnr_rho, C_INT), C_LOC(m_hat_in(1)), &
                                 C_LOC(rho_up_in(1)), C_LOC(rho_dn_in(1)), C_LOC(rho_out(1,1)) )
    !$acc end host_data
  END SUBROUTINE qe_call_col_combine_rho

END MODULE qe_gpu_wrappers
