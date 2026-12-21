! Copyright (C) 2026 Quantum ESPRESSO GPU Acceleration & Magnetic DFPT Extensions (Wave 4)
!
! Fortran ISO_C_BINDING interface module + runtime toggles + persistent GPU pools
! for custom CUDA kernels (qe_gpu_accel.cu) and smooth multicollinear XC (qe_mc_pbe.cu).
! Lives in UtilXlib so LAXlib, KS_Solvers, Modules, PW, and LR_Modules all share it cleanly.

MODULE qe_gpu_accel_mod
  USE, INTRINSIC :: ISO_C_BINDING
  IMPLICIT NONE
  SAVE

  ! Runtime environment toggles (initialized lazily on first query)
  LOGICAL :: qe_accel_inited     = .FALSE.
  LOGICAL :: qe_accel_vloc       = .TRUE.   ! QE_GPU_ACCEL_VLOC (default 1)
  LOGICAL :: qe_accel_sumband    = .TRUE.   ! QE_GPU_ACCEL_SUMBAND (default 1)
  LOGICAL :: qe_accel_vuspsi     = .TRUE.   ! QE_GPU_ACCEL_VUSPSI (default 1)
  LOGICAL :: qe_accel_tiled_vkb  = .TRUE.   ! QE_GPU_TILED_VKB (default 1: 1D-phase-tiled zero-vkb!)
  LOGICAL :: qe_accel_cegterg    = .TRUE.   ! QE_GPU_ACCEL_CEGTERG (default 1)
  LOGICAL :: qe_accel_fast_diag  = .TRUE.   ! QE_GPU_FAST_DIAG (default 1)
  LOGICAL :: qe_accel_evc_cache  = .TRUE.   ! QE_GPU_EVC_CACHE (default 1)
  LOGICAL :: qe_accel_vkb_cache  = .TRUE.   ! QE_GPU_VKB_CACHE (default 1)
  LOGICAL :: qe_accel_dual_stream = .TRUE.  ! QE_GPU_DUAL_STREAM (default 1: vloc || add_vuspsi)
  LOGICAL :: qe_accel_dav_lock    = .TRUE.  ! QE_GPU_DAV_LOCK (default 1: converged-band-locked + CGS2 Davidson!)
  LOGICAL :: qe_accel_safe_mixed  = .TRUE.  ! QE_GPU_SAFE_MIXED (default 1: 24-bit FP32 vloc/Cheevd while ethr>3e-5, sumband while dr2>1e-5!)
  REAL(C_DOUBLE) :: qe_safe_dr2_cut  = 1.0D-5 ! QE_GPU_SAFE_DR2_CUT
  REAL(C_DOUBLE) :: qe_safe_ethr_cut = 3.0D-5 ! QE_GPU_SAFE_ETHR_CUT
  LOGICAL :: qe_accel_fp16_search = .FALSE. ! QE_GPU_FP16_SEARCH (opt-in: 3M-FP16 only on Krylov psi_new when dr2>1e-2)
  LOGICAL :: qe_accel_mixed_scf   = .FALSE. ! QE_GPU_MIXED_SCF (opt-in: aggressive 3M-FP16/TF32 on hc/sc/vnl)
  INTEGER :: qe_mixed_mode        = 2       ! QE_GPU_MIXED_MODE (0=FP64, 1=3M-TF32, 2=Scaled 3M-FP16!)
  REAL(C_DOUBLE) :: qe_mixed_dr2_cut    = -1.0D0  ! QE_GPU_MIXED_DR2_CUT (<0 => auto MAX(1e4*conv_thr, 1e-5))
  REAL(C_DOUBLE) :: qe_mixed_ethr_floor = 5.0D-5  ! QE_GPU_MIXED_ETHR_FLOOR
  LOGICAL :: qe_accel_fp32_early = .TRUE.   ! QE_GPU_FP32_EARLY (default 1: decoupled 24-bit FP32 vloc on large grids while ethr>1e-7 & dr2>1e-6!)
  REAL(C_DOUBLE) :: qe_fp32_ethr_cut = 1.0D-7 ! QE_GPU_FP32_CUT (keeps Cheevd exact FP64 below 3e-5; exact FP64 vloc polish below 1e-7!)
  INTEGER :: qe_accel_david_ndim = 0        ! QE_GPU_DAVID_NDIM override (0 = use input default)
  INTEGER :: qe_accel_lowvram_dav = -1      ! QE_GPU_LOWVRAM_DAV (-1 = auto >12 GiB, 0 = off, 1 = on)
  REAL(C_DOUBLE) :: qe_accel_dav_win_frac = 0.50D0 ! QE_GPU_DAV_WIN_FRAC

  ! SCF dynamic precision latch state (reset at start of electrons_scf; latches FP64 permanently once cut reached!)
  REAL(C_DOUBLE) :: qe_current_ethr     = 0.0D0
  REAL(C_DOUBLE) :: qe_current_dr2      = 1.0D0
  REAL(C_DOUBLE) :: qe_current_conv_thr = 1.0D-8
  INTEGER        :: qe_scf_iter_cur     = 0
  LOGICAL :: qe_prev_iter_exact_fp64    = .FALSE.
  LOGICAL :: qe_fp64_locked             = .FALSE.
  LOGICAL :: qe_mixed_active            = .FALSE.
  LOGICAL :: qe_safe_fp64_locked        = .FALSE.
  LOGICAL :: qe_safe_ethr_locked        = .FALSE.
  LOGICAL :: qe_safe_mixed_active       = .FALSE.  ! vloc + cdiaghg safe 24-bit FP32 (ethr > 3e-5)
  LOGICAL :: qe_safe_sb_active          = .FALSE.  ! sum_band safe 24-bit FP32 (dr2 > 1e-3)

  ! 1D-phase-tiled nonlocal projector state (eliminates dense vkb(npwx, nkb)!)
  LOGICAL :: qe_tiled_vkb_active = .FALSE.
  COMPLEX(C_DOUBLE_COMPLEX), ALLOCATABLE, TARGET :: qe_vkb_sp(:,:,:) ! (npwx, nhm, ntyp)
  REAL(C_DOUBLE), TARGET :: qe_tiled_q(3) = 0.0D0
  INTEGER :: qe_tiled_npw = 0

  ! MC-PBE & K1-DFPT & Open-Core 4f global control state (populated from namelists/env)
  LOGICAL :: qe_mc_pbe_enabled = .FALSE.
  INTEGER :: qe_mc_xc_order    = 12
  LOGICAL :: qe_k1_dfpt_enabled = .FALSE.
  REAL(C_DOUBLE) :: qe_k1_rot_axis(3) = (/ 0.0D0, 1.0D0, 0.0D0 /)
  REAL(C_DOUBLE) :: qe_k1_dfpt_tol    = 1.0D-7
  CHARACTER(LEN=256) :: qe_k1_dfpt_out = ''
  LOGICAL :: qe_opencore_4f_enabled   = .FALSE.
  REAL(C_DOUBLE) :: qe_opencore_shift_ry = 2.5D0
  REAL(C_DOUBLE) :: qe_opencore_n4f(10)  = 0.0D0
  CHARACTER(LEN=256) :: qe_opencore_export_dir = ''
  LOGICAL :: qe_accel_gpu_mix = .TRUE.  ! QE_GPU_MIX (default 1: 100% GPU-resident Broyden mixer!)
  INTEGER :: qe_accel_stoner_mix = -1   ! QE_GPU_STONER_MIX (-1=auto nat>=24 BLT2 Stoner-LDOS, 0=off, 1=force on!)
  LOGICAL :: qe_accel_rs_vnl = .FALSE.  ! QE_GPU_REALSPACE_VNL (opt-in: fused GPU real-space V_NL for large vacuum / 200+ atom supercells!)
  LOGICAL :: qe_rs_vnl_locked = .FALSE. ! One-way latch: once dr2 <= cut, stay on exact reciprocal V_NL!
  REAL(C_DOUBLE) :: qe_rs_vnl_dr2_cut = 1.0D-3 ! QE_GPU_RS_DR2 (handoff threshold to exact reciprocal V_NL!)

  ! Wave 5 Step 4: Diag-PPCG (opt-in) + Exact Step-0 Orthogonal Residual Screening (default ON!)
  LOGICAL :: qe_accel_ppcg          = .FALSE. ! QE_GPU_PPCG (opt-in: 2x2 PPCG + single nvec RR)
  INTEGER :: qe_ppcg_max_inner      = 4       ! QE_GPU_PPCG_INNER
  INTEGER :: qe_ppcg_max_outer      = 2       ! QE_GPU_PPCG_OUTER
  INTEGER :: qe_ppcg_buf_max        = 384     ! QE_GPU_PPCG_BUF
  LOGICAL :: qe_accel_step0_screen  = .TRUE.  ! QE_GPU_STEP0_SCREEN (default 1: Cauchy-Schwarz Step-0 screening + zero-diag skip!)
  REAL(C_DOUBLE) :: qe_step0_tol_fac = 1.0D-2 ! QE_GPU_STEP0_FAC (r2_perp <= fac * ethr -> skip kter=1 expansion!)
  LOGICAL :: qe_accel_ozaki         = .TRUE.  ! QE_GPU_OZAKI (default 1: Ozaki-II INT8 CRT + 1-pass 2-split FP16 Tensor Core GEMMs!)
  LOGICAL :: qe_accel_k1_precond    = .TRUE.  ! QE_GPU_K1_PRECOND (default 1: Coarse-k Stoner inner-GMRES right preconditioner in K1 DFPT!)
  INTEGER :: qe_accel_kstreams      = -1      ! QE_GPU_KSTREAMS (-1=auto 4..6 concurrent k-point streams on -np 1, 0/1=off)
  INTEGER :: qe_accel_multi_slots   = 1       ! QE_GPU_MULTI_SLOTS (concurrent systems sharing this GPU; >1 activates shared-GPU tuning)
  INTEGER :: qe_accel_vram_budget_mb = 0      ! QE_GPU_VRAM_BUDGET_MB (0=auto; per-system VRAM cap in MiB for multi-system packing)

  ! Nested Multigrid Continuation SCF state (QE_GPU_MG_SCF=1)
  LOGICAL :: qe_accel_mg_scf      = .TRUE.  ! QE_GPU_MG_SCF (default 1: coarse-to-fine continuation SCF!)
  REAL(C_DOUBLE) :: qe_mg_efac    = -1.0D0  ! QE_GPU_MG_EFAC (<0 = auto: 1.0 if nks>=6 else 0.70)
  REAL(C_DOUBLE) :: qe_mg_dr2_cut = 1.0D-2  ! QE_GPU_MG_DR2 (handoff dr2 threshold)
  REAL(C_DOUBLE) :: qe_mg_handoff_ethr = 1.0D-3 ! QE_GPU_MG_ETHR (ethr reset on fine iter 1)
  INTEGER :: qe_mg_maxit          = 10      ! QE_GPU_MG_MAXIT (max coarse SCF iterations)
  INTEGER :: qe_mg_kstride_env    = 0       ! QE_GPU_MG_KSTRIDE (0 = auto)
  LOGICAL :: qe_mg_keep_jac       = .TRUE.  ! QE_GPU_MG_KEEP_JAC (default 1: Quasi-Newton Jacobian transfer!)
  LOGICAL :: qe_mg_active         = .FALSE. ! true while in coarse predictor phase
  LOGICAL :: qe_mg_k_only         = .FALSE. ! true when coarse phase uses exact fine cutoff/FFT (coarse-k only)
  INTEGER :: qe_mg_nr1c = 0, qe_mg_nr2c = 0, qe_mg_nr3c = 0, qe_mg_nnrc = 0
  INTEGER :: qe_mg_fine_start     = 1       ! 1-based iter where fine phase begins
  INTEGER :: qe_mg_coarse_iters   = 0       ! completed coarse iterations
  INTEGER, ALLOCATABLE :: qe_mg_npw_c(:)
  REAL(C_DOUBLE), ALLOCATABLE :: qe_mg_wk_orig(:)
  REAL(C_DOUBLE), ALLOCATABLE, TARGET :: qe_mg_vrs_c(:,:)
  REAL(C_DOUBLE), ALLOCATABLE, TARGET :: qe_mg_rho_c(:,:)

  ! Wave 6 Pillar 1: Spin-Decoupled Collinear-to-SOC Continuation Predictor (opt-in; default OFF on FR 3p semi-core pseudos)
  LOGICAL :: qe_accel_col_pred    = .FALSE.  ! QE_GPU_COL_PRED (opt-in: decoupled npol=1 spin-up/dn predictor -> exact SOC polish!)
  REAL(C_DOUBLE) :: qe_col_dr2_cut     = 5.0D-5  ! QE_GPU_COL_DR2 (handoff dr2 threshold to exact full-SOC npol=2 polish)
  REAL(C_DOUBLE) :: qe_col_handoff_ethr = 1.0D-4 ! QE_GPU_COL_ETHR (ethr floor on first full-SOC iter)
  INTEGER :: qe_col_maxit         = 30       ! QE_GPU_COL_MAXIT (max collinear predictor iters)
  INTEGER :: qe_col_min_nbnd      = 200      ! QE_GPU_COL_MIN_NBND (activate for nbnd >= 200; 128..144 already use 6-stream KStreamWorker)
  LOGICAL :: qe_col_active        = .FALSE.  ! true while in spin-decoupled collinear predictor phase
  INTEGER :: qe_col_nup           = 0        ! number of spin-up bands
  INTEGER :: qe_col_ndn           = 0        ! number of spin-down bands
  INTEGER :: qe_col_iters         = 0        ! completed collinear predictor iterations
  INTEGER :: qe_col_fine_start    = 1        ! 1-based iter where full-SOC polish begins
  REAL(C_DOUBLE), TARGET :: qe_col_mhat(3) = (/ 0.0D0, 0.0D0, 1.0D0 /)
  COMPLEX(C_DOUBLE_COMPLEX), TARGET :: qe_col_chi_up(2) = (/ (1.0D0, 0.0D0), (0.0D0, 0.0D0) /)
  COMPLEX(C_DOUBLE_COMPLEX), TARGET :: qe_col_chi_dn(2) = (/ (0.0D0, 0.0D0), (1.0D0, 0.0D0) /)
  LOGICAL, ALLOCATABLE :: qe_col_inited_k(:)           ! (nks) true once evc_k split into [psi_up | psi_dn]
  INTEGER(C_INT), ALLOCATABLE, TARGET :: qe_col_spin(:,:) ! (nbnd, nks) +1 or -1
  INTEGER(C_INT), ALLOCATABLE, TARGET :: qe_col_idx(:,:)  ! (nbnd, nks) 1..n_up or 1..n_dn
  REAL(C_DOUBLE), ALLOCATABLE, TARGET :: qe_col_v_up(:), qe_col_v_dn(:)
  REAL(C_DOUBLE), ALLOCATABLE, TARGET :: qe_col_rho_up(:), qe_col_rho_dn(:)
  COMPLEX(C_DOUBLE_COMPLEX), ALLOCATABLE, TARGET :: qe_col_deeq_up(:,:,:), qe_col_deeq_dn(:,:,:)

  INTERFACE
    SUBROUTINE qe_vloc_psi_nc_gpu( &
        nr1, nr2, nr3, nr1x, nr2x, nr3x, &
        nnr_s, nnr_v, lda, n, m, domag, use_fp32, &
        igk_d, mill_d, psi_d, v_d, hpsi_d ) BIND(C, NAME="qe_vloc_psi_nc_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: nr1, nr2, nr3, nr1x, nr2x, nr3x
      INTEGER(C_INT), VALUE :: nnr_s, nnr_v, lda, n, m, domag, use_fp32
      TYPE(C_PTR), VALUE :: igk_d, mill_d, psi_d, v_d, hpsi_d
    END SUBROUTINE qe_vloc_psi_nc_gpu

    SUBROUTINE qe_h_psi_nc_fused_gpu( &
        nr1s, nr2s, nr3s, nr1xs, nr2xs, nr3xs, nnr_s, nnr_v, &
        lda, n, m, domag, use_fp32_vloc, mixed_vnl_mode, dual_stream, &
        nkb, nhm, nat, ntyp, nr1p, nr2p, nr3p, &
        ofsbeta_h, ityp_h, nh_h, q_h, tau_h, &
        igk_d, mill_d, g2kin_d, v_d, &
        eigts1_d, eigts2_d, eigts3_d, vkb_sp_d, deeq_nc_d, &
        psi_d, hpsi_d ) BIND(C, NAME="qe_h_psi_nc_fused_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: nr1s, nr2s, nr3s, nr1xs, nr2xs, nr3xs, nnr_s, nnr_v
      INTEGER(C_INT), VALUE :: lda, n, m, domag, use_fp32_vloc, mixed_vnl_mode, dual_stream
      INTEGER(C_INT), VALUE :: nkb, nhm, nat, ntyp, nr1p, nr2p, nr3p
      TYPE(C_PTR), VALUE :: ofsbeta_h, ityp_h, nh_h, q_h, tau_h
      TYPE(C_PTR), VALUE :: igk_d, mill_d, g2kin_d, v_d
      TYPE(C_PTR), VALUE :: eigts1_d, eigts2_d, eigts3_d, vkb_sp_d, deeq_nc_d
      TYPE(C_PTR), VALUE :: psi_d, hpsi_d
    END SUBROUTINE qe_h_psi_nc_fused_gpu

    SUBROUTINE qe_sum_band_nc_gpu( &
        nr1, nr2, nr3, nr1x, nr2x, nr3x, &
        nnr_s, nnr_rho, lda, n, ibnd_start, ibnd_end, &
        domag, omega, igk_d, mill_d, wg_host, evc_d, rho_d ) BIND(C, NAME="qe_sum_band_nc_gpu")
      IMPORT :: C_INT, C_DOUBLE, C_PTR
      INTEGER(C_INT), VALUE :: nr1, nr2, nr3, nr1x, nr2x, nr3x
      INTEGER(C_INT), VALUE :: nnr_s, nnr_rho, lda, n, ibnd_start, ibnd_end, domag
      REAL(C_DOUBLE), VALUE :: omega
      TYPE(C_PTR), VALUE :: igk_d, mill_d, wg_host, evc_d, rho_d
    END SUBROUTINE qe_sum_band_nc_gpu

    SUBROUTINE qe_sum_band_nc_mixed_gpu( &
        nr1, nr2, nr3, nr1x, nr2x, nr3x, &
        nnr_s, nnr_rho, lda, n, ibnd_start, ibnd_end, &
        domag, omega, igk_d, mill_d, wg_host, evc_d, rho_d, use_fp32 ) BIND(C, NAME="qe_sum_band_nc_mixed_gpu")
      IMPORT :: C_INT, C_DOUBLE, C_PTR
      INTEGER(C_INT), VALUE :: nr1, nr2, nr3, nr1x, nr2x, nr3x
      INTEGER(C_INT), VALUE :: nnr_s, nnr_rho, lda, n, ibnd_start, ibnd_end, domag, use_fp32
      REAL(C_DOUBLE), VALUE :: omega
      TYPE(C_PTR), VALUE :: igk_d, mill_d, wg_host, evc_d, rho_d
    END SUBROUTINE qe_sum_band_nc_mixed_gpu

    SUBROUTINE qe_blt_ldos_reset_gpu( nnr_s, domag ) BIND(C, NAME="qe_blt_ldos_reset_gpu")
      IMPORT :: C_INT
      INTEGER(C_INT), VALUE :: nnr_s, domag
    END SUBROUTINE qe_blt_ldos_reset_gpu

    SUBROUTINE qe_blt_ldos_finalize_gpu( nnr_s ) BIND(C, NAME="qe_blt_ldos_finalize_gpu")
      IMPORT :: C_INT
      INTEGER(C_INT), VALUE :: nnr_s
    END SUBROUTINE qe_blt_ldos_finalize_gpu

    SUBROUTINE qe_blt_ldos_sync_pool_gpu( nnr_s, domag, host_buf, dir ) BIND(C, NAME="qe_blt_ldos_sync_pool_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: nnr_s, domag, dir
      TYPE(C_PTR), VALUE :: host_buf
    END SUBROUTINE qe_blt_ldos_sync_pool_gpu

    SUBROUTINE qe_set_cell_gpu( alat, at_h, bg_h ) BIND(C, NAME="qe_set_cell_gpu")
      IMPORT :: C_DOUBLE, C_PTR
      REAL(C_DOUBLE), VALUE :: alat
      TYPE(C_PTR), VALUE :: at_h, bg_h
    END SUBROUTINE qe_set_cell_gpu

    SUBROUTINE qe_set_rs_vnl_mode_gpu( active, use_tf32 ) BIND(C, NAME="qe_set_rs_vnl_mode_gpu")
      IMPORT :: C_INT
      INTEGER(C_INT), VALUE :: active, use_tf32
    END SUBROUTINE qe_set_rs_vnl_mode_gpu

    SUBROUTINE qe_sum_band_nc_ldos_gpu( &
        nr1, nr2, nr3, nr1x, nr2x, nr3x, &
        nnr_s, nnr_rho, lda, n, ibnd_start, ibnd_end, &
        domag, omega, igk_d, mill_d, wg_host, w_ldos_host, evc_d, rho_d, use_fp32 ) BIND(C, NAME="qe_sum_band_nc_ldos_gpu")
      IMPORT :: C_INT, C_DOUBLE, C_PTR
      INTEGER(C_INT), VALUE :: nr1, nr2, nr3, nr1x, nr2x, nr3x
      INTEGER(C_INT), VALUE :: nnr_s, nnr_rho, lda, n, ibnd_start, ibnd_end, domag, use_fp32
      REAL(C_DOUBLE), VALUE :: omega
      TYPE(C_PTR), VALUE :: igk_d, mill_d, wg_host, w_ldos_host, evc_d, rho_d
    END SUBROUTINE qe_sum_band_nc_ldos_gpu

    SUBROUTINE qe_add_vuspsi_nc_fused_gpu( &
        lda, n, m, nkb, nhm, nat, &
        ofsbeta_h, ityp_h, nh_h, &
        vkb_d, deeq_nc_d, becp_nc_d, hpsi_d ) BIND(C, NAME="qe_add_vuspsi_nc_fused_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: lda, n, m, nkb, nhm, nat
      TYPE(C_PTR), VALUE :: ofsbeta_h, ityp_h, nh_h
      TYPE(C_PTR), VALUE :: vkb_d, deeq_nc_d, becp_nc_d, hpsi_d
    END SUBROUTINE qe_add_vuspsi_nc_fused_gpu

    SUBROUTINE qe_nonlocal_tiled_nc_gpu( &
        lda, n, m, nkb, nhm, nat, ntyp, nr1, nr2, nr3, &
        ofsbeta_h, ityp_h, nh_h, q_h, tau_h, &
        igk_d, mill_d, eigts1_d, eigts2_d, eigts3_d, &
        vkb_sp_d, deeq_nc_d, psi_d, hpsi_d, becp_nc_out_d ) BIND(C, NAME="qe_nonlocal_tiled_nc_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: lda, n, m, nkb, nhm, nat, ntyp, nr1, nr2, nr3
      TYPE(C_PTR), VALUE :: ofsbeta_h, ityp_h, nh_h, q_h, tau_h
      TYPE(C_PTR), VALUE :: igk_d, mill_d, eigts1_d, eigts2_d, eigts3_d
      TYPE(C_PTR), VALUE :: vkb_sp_d, deeq_nc_d, psi_d, hpsi_d, becp_nc_out_d
    END SUBROUTINE qe_nonlocal_tiled_nc_gpu

    SUBROUTINE qe_nonlocal_tiled_nc_mixed_gpu( &
        lda, n, m, nkb, nhm, nat, ntyp, nr1, nr2, nr3, &
        ofsbeta_h, ityp_h, nh_h, q_h, tau_h, &
        igk_d, mill_d, eigts1_d, eigts2_d, eigts3_d, &
        vkb_sp_d, deeq_nc_d, psi_d, hpsi_d, becp_nc_out_d, mixed_mode ) BIND(C, NAME="qe_nonlocal_tiled_nc_mixed_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: lda, n, m, nkb, nhm, nat, ntyp, nr1, nr2, nr3, mixed_mode
      TYPE(C_PTR), VALUE :: ofsbeta_h, ityp_h, nh_h, q_h, tau_h
      TYPE(C_PTR), VALUE :: igk_d, mill_d, eigts1_d, eigts2_d, eigts3_d
      TYPE(C_PTR), VALUE :: vkb_sp_d, deeq_nc_d, psi_d, hpsi_d, becp_nc_out_d
    END SUBROUTINE qe_nonlocal_tiled_nc_mixed_gpu

    SUBROUTINE qe_usnldiag_sp_nc_gpu( &
        npw, lda, nhm, nat, ntyp, ityp_h, nh_h, &
        vkb_sp_d, deeq_nc_h, h_diag_d ) BIND(C, NAME="qe_usnldiag_sp_nc_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: npw, lda, nhm, nat, ntyp
      TYPE(C_PTR), VALUE :: ityp_h, nh_h, vkb_sp_d, deeq_nc_h, h_diag_d
    END SUBROUTINE qe_usnldiag_sp_nc_gpu

    SUBROUTINE qe_zgemm_fast_gpu( &
        transa, transb, m, n, k, alpha_re, beta_re, &
        a_d, lda, b_d, ldb, c_d, ldc, mixed_mode ) BIND(C, NAME="qe_zgemm_fast_gpu")
      IMPORT :: C_INT, C_DOUBLE, C_PTR
      INTEGER(C_INT), VALUE :: transa, transb, m, n, k, lda, ldb, ldc, mixed_mode
      REAL(C_DOUBLE), VALUE :: alpha_re, beta_re
      TYPE(C_PTR), VALUE :: a_d, b_d, c_d
    END SUBROUTINE qe_zgemm_fast_gpu

    SUBROUTINE qe_zgemm_herm_lower_gpu( &
        m, k, a_d, lda, b_d, ldb, c_d, ldc, mixed_mode ) BIND(C, NAME="qe_zgemm_herm_lower_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: m, k, lda, ldb, ldc, mixed_mode
      TYPE(C_PTR), VALUE :: a_d, b_d, c_d
    END SUBROUTINE qe_zgemm_herm_lower_gpu

    SUBROUTINE qe_set_identity_gpu( n, ldh, mat_d ) BIND(C, NAME="qe_set_identity_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: n, ldh
      TYPE(C_PTR), VALUE :: mat_d
    END SUBROUTINE qe_set_identity_gpu

    SUBROUTINE qe_cegterg_pack_unconv_gpu( &
        nvecx, nbase, notcnv, unconv_cols_h, vc_d, e_d, ew_d ) BIND(C, NAME="qe_cegterg_pack_unconv_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: nvecx, nbase, notcnv
      TYPE(C_PTR), VALUE :: unconv_cols_h, vc_d, e_d, ew_d
    END SUBROUTINE qe_cegterg_pack_unconv_gpu

    SUBROUTINE qe_cegterg_precond_norm_gpu( &
        npwx, npw, m_step, npol, h_diag_d, s_diag_d, ew_sub_d, psi_sub_d ) &
        BIND(C, NAME="qe_cegterg_precond_norm_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: npwx, npw, m_step, npol
      TYPE(C_PTR), VALUE :: h_diag_d, s_diag_d, ew_sub_d, psi_sub_d
    END SUBROUTINE qe_cegterg_precond_norm_gpu

    SUBROUTINE qe_cegterg_norm_cols_gpu( &
        npwx, npw, m_step, npol, psi_sub_d ) BIND(C, NAME="qe_cegterg_norm_cols_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: npwx, npw, m_step, npol
      TYPE(C_PTR), VALUE :: psi_sub_d
    END SUBROUTINE qe_cegterg_norm_cols_gpu

    SUBROUTINE qe_cegterg_check_conv_gpu( &
        nvec, ethr, empty_ethr, btype_h, in_batch_h, ew_d, e_d, conv_h, notcnv_out ) &
        BIND(C, NAME="qe_cegterg_check_conv_gpu")
      IMPORT :: C_INT, C_DOUBLE, C_PTR
      INTEGER(C_INT), VALUE :: nvec
      REAL(C_DOUBLE), VALUE :: ethr, empty_ethr
      TYPE(C_PTR), VALUE :: btype_h, in_batch_h, ew_d, e_d, conv_h, notcnv_out
    END SUBROUTINE qe_cegterg_check_conv_gpu

    SUBROUTINE qe_cegterg_partition_locked_gpu( &
        kdim, nvec, nbase, n_lock, n_act, kdmx, ldvc, &
        lock_cols_h, act_cols_h, evc_d, psi_d, vc_d ) &
        BIND(C, NAME="qe_cegterg_partition_locked_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: kdim, nvec, nbase, n_lock, n_act, kdmx, ldvc
      TYPE(C_PTR), VALUE :: lock_cols_h, act_cols_h, evc_d, psi_d, vc_d
    END SUBROUTINE qe_cegterg_partition_locked_gpu

    SUBROUTINE qe_cegterg_ortho_cgs2_gpu( &
        npwx, npw, npol, n_exist, m_new, kdmx, &
        psi_exist_d, psi_new_d, scratch_d, m_keep_out ) &
        BIND(C, NAME="qe_cegterg_ortho_cgs2_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: npwx, npw, npol, n_exist, m_new, kdmx
      TYPE(C_PTR), VALUE :: psi_exist_d, psi_new_d, scratch_d, m_keep_out
    END SUBROUTINE qe_cegterg_ortho_cgs2_gpu

    SUBROUTINE qe_cegterg_hermitize_gpu( nbase, nb1_0based, ldh, hc_d, sc_d ) &
        BIND(C, NAME="qe_cegterg_hermitize_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: nbase, nb1_0based, ldh
      TYPE(C_PTR), VALUE :: hc_d, sc_d
    END SUBROUTINE qe_cegterg_hermitize_gpu

    SUBROUTINE qe_cegterg_sort_assemble_gpu( kdim, nvec, kdmx, perm_h, psi_d, evc_d ) &
        BIND(C, NAME="qe_cegterg_sort_assemble_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: kdim, nvec, kdmx
      TYPE(C_PTR), VALUE :: perm_h, psi_d, evc_d
    END SUBROUTINE qe_cegterg_sort_assemble_gpu

    SUBROUTINE qe_d2d_copy_cols_gpu( kdmx, ncols, dst_d, src_d ) &
        BIND(C, NAME="qe_d2d_copy_cols_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: kdmx, ncols
      TYPE(C_PTR), VALUE :: dst_d, src_d
    END SUBROUTINE qe_d2d_copy_cols_gpu

    SUBROUTINE qe_zgemm_inplace_right_gpu( &
        kdim, nvec, nbase, kdmx, ldvc, a_d, v_d ) BIND(C, NAME="qe_zgemm_inplace_right_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: kdim, nvec, nbase, kdmx, ldvc
      TYPE(C_PTR), VALUE :: a_d, v_d
    END SUBROUTINE qe_zgemm_inplace_right_gpu

    SUBROUTINE qe_zgemm_inplace_right_mixed_gpu( &
        kdim, nvec, nbase, kdmx, ldvc, a_d, v_d, mixed_mode ) BIND(C, NAME="qe_zgemm_inplace_right_mixed_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: kdim, nvec, nbase, kdmx, ldvc, mixed_mode
      TYPE(C_PTR), VALUE :: a_d, v_d
    END SUBROUTINE qe_zgemm_inplace_right_mixed_gpu

    FUNCTION qe_cdiaghg_fast_gpu( n, m, ldh, h_d, s_d, e_d, v_d ) RESULT(rc) &
        BIND(C, NAME="qe_cdiaghg_fast_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: n, m, ldh
      TYPE(C_PTR), VALUE :: h_d, s_d, e_d, v_d
      INTEGER(C_INT) :: rc
    END FUNCTION qe_cdiaghg_fast_gpu

    FUNCTION qe_cdiaghg_fast_mixed_gpu( n, m, ldh, h_d, s_d, e_d, v_d, use_fp32 ) RESULT(rc) &
        BIND(C, NAME="qe_cdiaghg_fast_mixed_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: n, m, ldh, use_fp32
      TYPE(C_PTR), VALUE :: h_d, s_d, e_d, v_d
      INTEGER(C_INT) :: rc
    END FUNCTION qe_cdiaghg_fast_mixed_gpu

    FUNCTION qe_cdiaghg_std_mixed_gpu( n, m, ldh, h_d, e_d, v_d, use_fp32 ) RESULT(rc) &
        BIND(C, NAME="qe_cdiaghg_std_mixed_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: n, m, ldh, use_fp32
      TYPE(C_PTR), VALUE :: h_d, e_d, v_d
      INTEGER(C_INT) :: rc
    END FUNCTION qe_cdiaghg_std_mixed_gpu

    SUBROUTINE qe_evc_cache_init( nks, npwx_npol, nbnd ) BIND(C, NAME="qe_evc_cache_init")
      IMPORT :: C_INT
      INTEGER(C_INT), VALUE :: nks, npwx_npol, nbnd
    END SUBROUTINE qe_evc_cache_init

    SUBROUTINE qe_evc_cache_reset() BIND(C, NAME="qe_evc_cache_reset")
    END SUBROUTINE qe_evc_cache_reset

    FUNCTION qe_evc_cache_has( ik ) RESULT(ok) BIND(C, NAME="qe_evc_cache_has")
      IMPORT :: C_INT
      INTEGER(C_INT), VALUE :: ik
      INTEGER(C_INT) :: ok
    END FUNCTION qe_evc_cache_has

    FUNCTION qe_evc_cache_put( ik, evc_d ) RESULT(ok) BIND(C, NAME="qe_evc_cache_put")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: ik
      TYPE(C_PTR), VALUE :: evc_d
      INTEGER(C_INT) :: ok
    END FUNCTION qe_evc_cache_put

    FUNCTION qe_evc_cache_get( ik, evc_d ) RESULT(ok) BIND(C, NAME="qe_evc_cache_get")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: ik
      TYPE(C_PTR), VALUE :: evc_d
      INTEGER(C_INT) :: ok
    END FUNCTION qe_evc_cache_get

    SUBROUTINE qe_vkb_sp_cache_init( nks, npwx, nhm, ntyp ) BIND(C, NAME="qe_vkb_sp_cache_init")
      IMPORT :: C_INT
      INTEGER(C_INT), VALUE :: nks, npwx, nhm, ntyp
    END SUBROUTINE qe_vkb_sp_cache_init

    FUNCTION qe_vkb_sp_cache_get( ik, npw, q_h, vkb_sp_d ) RESULT(ok) BIND(C, NAME="qe_vkb_sp_cache_get")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: ik, npw
      TYPE(C_PTR), VALUE :: q_h, vkb_sp_d
      INTEGER(C_INT) :: ok
    END FUNCTION qe_vkb_sp_cache_get

    FUNCTION qe_vkb_sp_cache_put( ik, npw, q_h, vkb_sp_d ) RESULT(ok) BIND(C, NAME="qe_vkb_sp_cache_put")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: ik, npw
      TYPE(C_PTR), VALUE :: q_h, vkb_sp_d
      INTEGER(C_INT) :: ok
    END FUNCTION qe_vkb_sp_cache_put

    FUNCTION qe_vkb_sp_cache_has( npw, q_h ) RESULT(ok) BIND(C, NAME="qe_vkb_sp_cache_has")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: npw
      TYPE(C_PTR), VALUE :: q_h
      INTEGER(C_INT) :: ok
    END FUNCTION qe_vkb_sp_cache_has

    FUNCTION qe_cbands_multistream_gpu( &
        n_workers, nks, n_act_k, act_ks_h, &
        nr1s, nr2s, nr3s, nr1xs, nr2xs, nr3xs, nnr_s, nnr_v, &
        npwx, nbnd, nkb, nhm, nat, ntyp, nr1p, nr2p, nr3p, &
        domag, use_fp32_vloc, init_sc_is_id, maxter, &
        ethr, empty_ethr, tpiba2, &
        ngk_h, xk_h, btype_h, ofsbeta_h, ityp_h, nh_h, tau_h, deeq_nc_h, &
        igk_k_d, mill_d, g_d, v_d, eigts1_d, eigts2_d, eigts3_d, deeq_nc_d, &
        et_h, fail_k_h, avg_iter_out ) RESULT(rc) BIND(C, NAME="qe_cbands_multistream_gpu")
      IMPORT :: C_INT, C_DOUBLE, C_PTR
      INTEGER(C_INT), VALUE :: n_workers, nks, n_act_k
      INTEGER(C_INT), VALUE :: nr1s, nr2s, nr3s, nr1xs, nr2xs, nr3xs, nnr_s, nnr_v
      INTEGER(C_INT), VALUE :: npwx, nbnd, nkb, nhm, nat, ntyp, nr1p, nr2p, nr3p
      INTEGER(C_INT), VALUE :: domag, use_fp32_vloc, init_sc_is_id, maxter
      REAL(C_DOUBLE), VALUE :: ethr, empty_ethr, tpiba2
      TYPE(C_PTR), VALUE :: act_ks_h, ngk_h, xk_h, btype_h, ofsbeta_h, ityp_h, nh_h, tau_h, deeq_nc_h
      TYPE(C_PTR), VALUE :: igk_k_d, mill_d, g_d, v_d, eigts1_d, eigts2_d, eigts3_d, deeq_nc_d
      TYPE(C_PTR), VALUE :: et_h, fail_k_h, avg_iter_out
      INTEGER(C_INT) :: rc
    END FUNCTION qe_cbands_multistream_gpu

    FUNCTION qe_sum_band_multistream_gpu( &
        n_workers, nks, n_act_k, act_ks_h, &
        nr1, nr2, nr3, nr1x, nr2x, nr3x, nnr_s, nnr_rho, &
        npwx, nbnd, ibnd_start, ibnd_end, domag, use_fp32, omega, &
        ngk_h, wg_h, igk_k_d, mill_d, rho_d ) RESULT(rc) BIND(C, NAME="qe_sum_band_multistream_gpu")
      IMPORT :: C_INT, C_DOUBLE, C_PTR
      INTEGER(C_INT), VALUE :: n_workers, nks, n_act_k
      INTEGER(C_INT), VALUE :: nr1, nr2, nr3, nr1x, nr2x, nr3x, nnr_s, nnr_rho
      INTEGER(C_INT), VALUE :: npwx, nbnd, ibnd_start, ibnd_end, domag, use_fp32
      REAL(C_DOUBLE), VALUE :: omega
      TYPE(C_PTR), VALUE :: act_ks_h, ngk_h, wg_h, igk_k_d, mill_d, rho_d
      INTEGER(C_INT) :: rc
    END FUNCTION qe_sum_band_multistream_gpu

    FUNCTION qe_sum_band_multistream_ldos_gpu( &
        n_workers, nks, n_act_k, act_ks_h, &
        nr1, nr2, nr3, nr1x, nr2x, nr3x, nnr_s, nnr_rho, &
        npwx, nbnd, ibnd_start, ibnd_end, domag, use_fp32, omega, &
        ngk_h, wg_h, w_ldos_h, igk_k_d, mill_d, rho_d ) RESULT(rc) BIND(C, NAME="qe_sum_band_multistream_ldos_gpu")
      IMPORT :: C_INT, C_DOUBLE, C_PTR
      INTEGER(C_INT), VALUE :: n_workers, nks, n_act_k
      INTEGER(C_INT), VALUE :: nr1, nr2, nr3, nr1x, nr2x, nr3x, nnr_s, nnr_rho
      INTEGER(C_INT), VALUE :: npwx, nbnd, ibnd_start, ibnd_end, domag, use_fp32
      REAL(C_DOUBLE), VALUE :: omega
      TYPE(C_PTR), VALUE :: act_ks_h, ngk_h, wg_h, w_ldos_h, igk_k_d, mill_d, rho_d
      INTEGER(C_INT) :: rc
    END FUNCTION qe_sum_band_multistream_ldos_gpu

    SUBROUTINE qe_k1_deflate_release_gpu() BIND(C, NAME="qe_k1_deflate_release_gpu")
    END SUBROUTINE qe_k1_deflate_release_gpu

    FUNCTION qe_k1_apply_chi0_multistream_gpu( &
        n_workers, nks, n_act_k, act_ks_h, wk_eff_h, &
        nr1s, nr2s, nr3s, nr1xs, nr2xs, nr3xs, nnr_s, nnr_v, &
        npwx, nbnd, nkb, nhm, nat, ntyp, nr1p, nr2p, nr3p, &
        use_mp_stage1, include_vnl1, has_local_v, compute_diag, build_deflate, &
        stern_tol, omega, &
        ngk_h, xk_h, et_h, f_all_h, fp_all_h, n_act_all_h, D_all_h, &
        ofsbeta_h, ityp_h, nh_h, tau_h, &
        igk_k_d, mill_d, v_d, v_tot_s_d, eigts1_d, eigts2_d, eigts3_d, &
        deeq_nc_d, deeq_d1_d, deeq_d1_h, &
        g2kin_all_d, h_diag_all_d, drho_s_d, num_dmu_out, &
        q_inter_out, q_intra_out, site_v1_out_h, site_v1_ef_out_h ) RESULT(rc) &
        BIND(C, NAME="qe_k1_apply_chi0_multistream_gpu")
      IMPORT :: C_INT, C_DOUBLE, C_PTR
      INTEGER(C_INT), VALUE :: n_workers, nks, n_act_k
      INTEGER(C_INT), VALUE :: nr1s, nr2s, nr3s, nr1xs, nr2xs, nr3xs, nnr_s, nnr_v
      INTEGER(C_INT), VALUE :: npwx, nbnd, nkb, nhm, nat, ntyp, nr1p, nr2p, nr3p
      INTEGER(C_INT), VALUE :: use_mp_stage1, include_vnl1, has_local_v, compute_diag, build_deflate
      REAL(C_DOUBLE), VALUE :: stern_tol, omega
      TYPE(C_PTR), VALUE :: act_ks_h, wk_eff_h, ngk_h, xk_h, et_h, f_all_h, fp_all_h, n_act_all_h, D_all_h
      TYPE(C_PTR), VALUE :: ofsbeta_h, ityp_h, nh_h, tau_h
      TYPE(C_PTR), VALUE :: igk_k_d, mill_d, v_d, v_tot_s_d, eigts1_d, eigts2_d, eigts3_d
      TYPE(C_PTR), VALUE :: deeq_nc_d, deeq_d1_d, deeq_d1_h
      TYPE(C_PTR), VALUE :: g2kin_all_d, h_diag_all_d, drho_s_d, num_dmu_out
      TYPE(C_PTR), VALUE :: q_inter_out, q_intra_out, site_v1_out_h, site_v1_ef_out_h
      INTEGER(C_INT) :: rc
    END FUNCTION qe_k1_apply_chi0_multistream_gpu

    SUBROUTINE qe_k1_cross_rho_nc_gpu( &
        nr1, nr2, nr3, nr1x, nr2x, nr3x, nnr_s, nnr_rho, lda, n, m, &
        wk_over_omega, igk_d, mill_d, psi_d, dpsi_d, drho_d ) BIND(C, NAME="qe_k1_cross_rho_nc_gpu")
      IMPORT :: C_INT, C_DOUBLE, C_PTR
      INTEGER(C_INT), VALUE :: nr1, nr2, nr3, nr1x, nr2x, nr3x, nnr_s, nnr_rho, lda, n, m
      REAL(C_DOUBLE), VALUE :: wk_over_omega
      TYPE(C_PTR), VALUE :: igk_d, mill_d, psi_d, dpsi_d, drho_d
    END SUBROUTINE qe_k1_cross_rho_nc_gpu

    SUBROUTINE qe_k1_site_energy_from_bec_host( &
        nkb, nhm, nat, m, ofsbeta_h, ityp_h, nh_h, w_h, &
        deeq_op_h, bec1_h, bec2_h, site_e_h ) BIND(C, NAME="qe_k1_site_energy_from_bec_host")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: nkb, nhm, nat, m
      TYPE(C_PTR), VALUE :: ofsbeta_h, ityp_h, nh_h, w_h, deeq_op_h, bec1_h, bec2_h, site_e_h
    END SUBROUTINE qe_k1_site_energy_from_bec_host

    ! Fused zero-allocation Sternheimer CG kernels (K1-DFPT)
    SUBROUTINE qe_stern_init_gpu( &
        npwx, npw, nbnd, n_act, e_k_h, h_diag_d, evc_d, rhs_d, &
        x_d, r_d, z_d, p_d, ov_d, r0_out_h, rz_out_h ) BIND(C, NAME="qe_stern_init_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: npwx, npw, nbnd, n_act
      TYPE(C_PTR), VALUE :: e_k_h, h_diag_d, evc_d, rhs_d
      TYPE(C_PTR), VALUE :: x_d, r_d, z_d, p_d, ov_d, r0_out_h, rz_out_h
    END SUBROUTINE qe_stern_init_gpu

    SUBROUTINE qe_stern_gather_gpu( &
        kdim, m_cur, act_idx0_h, p_d, p_act_d ) BIND(C, NAME="qe_stern_gather_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: kdim, m_cur
      TYPE(C_PTR), VALUE :: act_idx0_h, p_d, p_act_d
    END SUBROUTINE qe_stern_gather_gpu

    SUBROUTINE qe_stern_shift_proj_pap_gpu( &
        kdim, nbnd, m_cur, e_act_h, evc_d, p_act_d, ap_act_d, ov_d, pap_out_h ) &
        BIND(C, NAME="qe_stern_shift_proj_pap_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: kdim, nbnd, m_cur
      TYPE(C_PTR), VALUE :: e_act_h, evc_d, p_act_d, ap_act_d, ov_d, pap_out_h
    END SUBROUTINE qe_stern_shift_proj_pap_gpu

    SUBROUTINE qe_stern_update_xr_gpu( &
        kdim, m_cur, act_idx0_h, alpha_h, p_act_d, ap_act_d, x_d, r_d, r2_out_h ) &
        BIND(C, NAME="qe_stern_update_xr_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: kdim, m_cur
      TYPE(C_PTR), VALUE :: act_idx0_h, alpha_h, p_act_d, ap_act_d, x_d, r_d, r2_out_h
    END SUBROUTINE qe_stern_update_xr_gpu

    SUBROUTINE qe_stern_precond_proj_rz_gpu( &
        npwx, npw, nbnd, m_cur, act_idx0_h, e_act_h, h_diag_d, evc_d, r_d, z_act_d, ov_d, rz_out_h ) &
        BIND(C, NAME="qe_stern_precond_proj_rz_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: npwx, npw, nbnd, m_cur
      TYPE(C_PTR), VALUE :: act_idx0_h, e_act_h, h_diag_d, evc_d, r_d, z_act_d, ov_d, rz_out_h
    END SUBROUTINE qe_stern_precond_proj_rz_gpu

    SUBROUTINE qe_stern_axpy_p_gpu( &
        kdim, m_cur, act_idx0_h, beta_h, z_act_d, p_d ) BIND(C, NAME="qe_stern_axpy_p_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: kdim, m_cur
      TYPE(C_PTR), VALUE :: act_idx0_h, beta_h, z_act_d, p_d
    END SUBROUTINE qe_stern_axpy_p_gpu

    SUBROUTINE qe_stern_res_reinit_gpu( &
        npwx, npw, nbnd, n_act, e_k_h, h_diag_d, evc_d, rhs_d, x_d, ap_d, &
        r_d, z_d, p_d, ov_d, r2_out_h, rz_out_h ) BIND(C, NAME="qe_stern_res_reinit_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: npwx, npw, nbnd, n_act
      TYPE(C_PTR), VALUE :: e_k_h, h_diag_d, evc_d, rhs_d, x_d, ap_d
      TYPE(C_PTR), VALUE :: r_d, z_d, p_d, ov_d, r2_out_h, rz_out_h
    END SUBROUTINE qe_stern_res_reinit_gpu

    SUBROUTINE qe_stern_state_upload_gpu( n_act, r0_norm2_h, rz_old_h, conv_h ) &
        BIND(C, NAME="qe_stern_state_upload_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: n_act
      TYPE(C_PTR), VALUE :: r0_norm2_h, rz_old_h, conv_h
    END SUBROUTINE qe_stern_state_upload_gpu

    SUBROUTINE qe_stern_cg_step_nosync_gpu( &
        npwx, npw, nbnd, m_cur, stage_tol, act_idx0_h, e_act_h, &
        h_diag_d, evc_d, p_act_d, ap_act_d, x_d, r_d, p_d, ov_d ) &
        BIND(C, NAME="qe_stern_cg_step_nosync_gpu")
      IMPORT :: C_INT, C_DOUBLE, C_PTR
      INTEGER(C_INT), VALUE :: npwx, npw, nbnd, m_cur
      REAL(C_DOUBLE), VALUE :: stage_tol
      TYPE(C_PTR), VALUE :: act_idx0_h, e_act_h
      TYPE(C_PTR), VALUE :: h_diag_d, evc_d, p_act_d, ap_act_d, x_d, r_d, p_d, ov_d
    END SUBROUTINE qe_stern_cg_step_nosync_gpu

    SUBROUTINE qe_stern_sync_conv_gpu( n_act, conv_h ) BIND(C, NAME="qe_stern_sync_conv_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: n_act
      TYPE(C_PTR), VALUE :: conv_h
    END SUBROUTINE qe_stern_sync_conv_gpu

    SUBROUTINE qe_mix_rho_reset_gpu() BIND(C, NAME="qe_mix_rho_reset_gpu")
    END SUBROUTINE qe_mix_rho_reset_gpu

    SUBROUTINE qe_mix_rho_handoff_gpu() BIND(C, NAME="qe_mix_rho_handoff_gpu")
    END SUBROUTINE qe_mix_rho_handoff_gpu

    SUBROUTINE qe_mix_rho_gpu( &
        ngm, ngms, nspin, gstart, iter, n_iter, imix, &
        alphamix, tr2, tr2_min, fac_c, fac_m, tpiba2, &
        gg_d, rhout_g_d, rhoin_g_d, dr2_out_h, conv_out_h, did_update_out_h ) &
        BIND(C, NAME="qe_mix_rho_gpu")
      IMPORT :: C_INT, C_DOUBLE, C_PTR
      INTEGER(C_INT), VALUE :: ngm, ngms, nspin, gstart, iter, n_iter, imix
      REAL(C_DOUBLE), VALUE :: alphamix, tr2, tr2_min, fac_c, fac_m, tpiba2
      TYPE(C_PTR), VALUE :: gg_d, rhout_g_d, rhoin_g_d, dr2_out_h, conv_out_h, did_update_out_h
    END SUBROUTINE qe_mix_rho_gpu

    SUBROUTINE qe_mix_rho_blt_gpu( &
        ngm, ngms, nspin, gstart, iter, n_iter, imix, &
        nr1s, nr2s, nr3s, nr1xs, nr2xs, nr3xs, nnr_s, use_stoner_mix, &
        alphamix, tr2, tr2_min, fac_c, fac_m, tpiba2, &
        gg_d, mill_d, rhout_g_d, rhoin_g_d, dr2_out_h, conv_out_h, did_update_out_h ) &
        BIND(C, NAME="qe_mix_rho_blt_gpu")
      IMPORT :: C_INT, C_DOUBLE, C_PTR
      INTEGER(C_INT), VALUE :: ngm, ngms, nspin, gstart, iter, n_iter, imix
      INTEGER(C_INT), VALUE :: nr1s, nr2s, nr3s, nr1xs, nr2xs, nr3xs, nnr_s, use_stoner_mix
      REAL(C_DOUBLE), VALUE :: alphamix, tr2, tr2_min, fac_c, fac_m, tpiba2
      TYPE(C_PTR), VALUE :: gg_d, mill_d, rhout_g_d, rhoin_g_d, dr2_out_h, conv_out_h, did_update_out_h
    END SUBROUTINE qe_mix_rho_blt_gpu

    SUBROUTINE qe_mg_set_spinor_npw_gpu( npw, npwx ) BIND(C, NAME="qe_mg_set_spinor_npw_gpu")
      IMPORT :: C_INT
      INTEGER(C_INT), VALUE :: npw, npwx
    END SUBROUTINE qe_mg_set_spinor_npw_gpu

    SUBROUTINE qe_mg_downsample_v_gpu( &
        nr1f, nr2f, nr3f, nr1xf, nr2xf, nr3xf, nnr_vf, &
        nr1c, nr2c, nr3c, nnr_vc, domag, v_fine_d, v_coarse_d ) &
        BIND(C, NAME="qe_mg_downsample_v_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: nr1f, nr2f, nr3f, nr1xf, nr2xf, nr3xf, nnr_vf
      INTEGER(C_INT), VALUE :: nr1c, nr2c, nr3c, nnr_vc, domag
      TYPE(C_PTR), VALUE :: v_fine_d, v_coarse_d
    END SUBROUTINE qe_mg_downsample_v_gpu

    SUBROUTINE qe_mg_prolongate_rho_gpu( &
        nr1c, nr2c, nr3c, nnr_rc, &
        nr1f, nr2f, nr3f, nr1xf, nr2xf, nr3xf, nnr_rf, &
        domag, rho_coarse_d, rho_fine_d ) &
        BIND(C, NAME="qe_mg_prolongate_rho_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: nr1c, nr2c, nr3c, nnr_rc
      INTEGER(C_INT), VALUE :: nr1f, nr2f, nr3f, nr1xf, nr2xf, nr3xf, nnr_rf, domag
      TYPE(C_PTR), VALUE :: rho_coarse_d, rho_fine_d
    END SUBROUTINE qe_mg_prolongate_rho_gpu

    SUBROUTINE qe_ppcg_init_e_r2_gpu( &
        npwx, npw, nvec, npol, evc_d, hx_d, e_d, r2_out_h ) &
        BIND(C, NAME="qe_ppcg_init_e_r2_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: npwx, npw, nvec, npol
      TYPE(C_PTR), VALUE :: evc_d, hx_d, e_d, r2_out_h
    END SUBROUTINE qe_ppcg_init_e_r2_gpu

    SUBROUTINE qe_ppcg_form_res_gpu( &
        npwx, npw, m_chk, npol, act_cols_h, e_d, evc_d, hx_d, w_d, ew_act_d ) &
        BIND(C, NAME="qe_ppcg_form_res_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: npwx, npw, m_chk, npol
      TYPE(C_PTR), VALUE :: act_cols_h, e_d, evc_d, hx_d, w_d, ew_act_d
    END SUBROUTINE qe_ppcg_form_res_gpu

    SUBROUTINE qe_ppcg_2x2_update_gpu( &
        npwx, npw, m_chk, npol, act_cols_h, evc_d, hx_d, w_d, hw_d, e_d, de_out_h ) &
        BIND(C, NAME="qe_ppcg_2x2_update_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: npwx, npw, m_chk, npol
      TYPE(C_PTR), VALUE :: act_cols_h, evc_d, hx_d, w_d, hw_d, e_d, de_out_h
    END SUBROUTINE qe_ppcg_2x2_update_gpu

    SUBROUTINE qe_ppcg_compute_rw_gpu( &
        npwx, npw, m_chk, npol, act_cols_h, e_d, evc_d, hx_d, w_d, rw_out_h ) &
        BIND(C, NAME="qe_ppcg_compute_rw_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: npwx, npw, m_chk, npol
      TYPE(C_PTR), VALUE :: act_cols_h, e_d, evc_d, hx_d, w_d, rw_out_h
    END SUBROUTINE qe_ppcg_compute_rw_gpu

    SUBROUTINE qe_ppcg_compact_cg_gpu( &
        npwx, npw, m_keep, npol, use_cg, src_j_h, dst_b_h, beta_h, w_d, p_prev_d ) &
        BIND(C, NAME="qe_ppcg_compact_cg_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: npwx, npw, m_keep, npol, use_cg
      TYPE(C_PTR), VALUE :: src_j_h, dst_b_h, beta_h, w_d, p_prev_d
    END SUBROUTINE qe_ppcg_compact_cg_gpu

    SUBROUTINE qe_cegterg_step0_norms_gpu( &
        npwx, npw, nvec, npol, ldh, hpsi_d, hc_d, off2_max_h, r2_max_h ) &
        BIND(C, NAME="qe_cegterg_step0_norms_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: npwx, npw, nvec, npol, ldh
      TYPE(C_PTR), VALUE :: hpsi_d, hc_d, off2_max_h, r2_max_h
    END SUBROUTINE qe_cegterg_step0_norms_gpu

    SUBROUTINE qe_cegterg_step0_screen_id_gpu( &
        nvec, ethr, empty_ethr, tol_fac, btype_h, e_d, conv_h, notcnv_out, max_ratio_out ) &
        BIND(C, NAME="qe_cegterg_step0_screen_id_gpu")
      IMPORT :: C_INT, C_DOUBLE, C_PTR
      INTEGER(C_INT), VALUE :: nvec
      REAL(C_DOUBLE), VALUE :: ethr, empty_ethr, tol_fac
      TYPE(C_PTR), VALUE :: btype_h, e_d, conv_h, notcnv_out, max_ratio_out
    END SUBROUTINE qe_cegterg_step0_screen_id_gpu

    SUBROUTINE qe_cegterg_step0_screen_vc_gpu( &
        nvec, ldh, ethr, empty_ethr, tol_fac, btype_h, vc_d, conv_h, notcnv_out, max_ratio_out ) &
        BIND(C, NAME="qe_cegterg_step0_screen_vc_gpu")
      IMPORT :: C_INT, C_DOUBLE, C_PTR
      INTEGER(C_INT), VALUE :: nvec, ldh
      REAL(C_DOUBLE), VALUE :: ethr, empty_ethr, tol_fac
      TYPE(C_PTR), VALUE :: btype_h, vc_d, conv_h, notcnv_out, max_ratio_out
    END SUBROUTINE qe_cegterg_step0_screen_vc_gpu

    SUBROUTINE qe_cegterg_step0_form_w_gpu( &
        npwx, npw, m_step, npol, act_cols_h, e_d, psi_d, hpsi_d, w_d, ew_out_d ) &
        BIND(C, NAME="qe_cegterg_step0_form_w_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: npwx, npw, m_step, npol
      TYPE(C_PTR), VALUE :: act_cols_h, e_d, psi_d, hpsi_d, w_d, ew_out_d
    END SUBROUTINE qe_cegterg_step0_form_w_gpu

    SUBROUTINE qe_ppcg_save_p_gpu( &
        npwx, npw, m_keep, npol, dst_b_h, w_d, p_prev_d ) &
        BIND(C, NAME="qe_ppcg_save_p_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: npwx, npw, m_keep, npol
      TYPE(C_PTR), VALUE :: dst_b_h, w_d, p_prev_d
    END SUBROUTINE qe_ppcg_save_p_gpu

    ! Wave 6 Pillar 1: Spin-Decoupled Collinear-to-SOC Continuation Predictor
    SUBROUTINE qe_col_build_v_gpu( nnr_s, nnr_v, m_hat_h, vrs_d, v_up_d, v_dn_d ) &
        BIND(C, NAME="qe_col_build_v_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: nnr_s, nnr_v
      TYPE(C_PTR), VALUE :: m_hat_h, vrs_d, v_up_d, v_dn_d
    END SUBROUTINE qe_col_build_v_gpu

    SUBROUTINE qe_col_split_evc_gpu( &
        npwx, npw, nbnd, n_up, n_dn, chi_up_h, chi_dn_h, evc_d ) &
        BIND(C, NAME="qe_col_split_evc_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: npwx, npw, nbnd, n_up, n_dn
      TYPE(C_PTR), VALUE :: chi_up_h, chi_dn_h, evc_d
    END SUBROUTINE qe_col_split_evc_gpu

    SUBROUTINE qe_col_lift_evc_gpu( &
        npwx, npw, nbnd, n_up, n_dn, chi_up_h, chi_dn_h, spin_h, idx_h, evc_d ) &
        BIND(C, NAME="qe_col_lift_evc_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: npwx, npw, nbnd, n_up, n_dn
      TYPE(C_PTR), VALUE :: chi_up_h, chi_dn_h, spin_h, idx_h, evc_d
    END SUBROUTINE qe_col_lift_evc_gpu

    FUNCTION qe_col_solve_k_gpu( &
        nr1s, nr2s, nr3s, nr1xs, nr2xs, nr3xs, nnr_s, &
        npwx, npw, n_up, n_dn, n_occ_up, n_occ_dn, &
        nkb, nhm, nat, ntyp, nr1p, nr2p, nr3p, &
        use_fp32_vloc, ozaki_mode, init_sc_is_id, dual_stream, maxter, &
        ethr, empty_ethr, &
        ofsbeta_h, ityp_h, nh_h, q_h, tau_h, deeq_up_h, deeq_dn_h, &
        igk_d, mill_d, g2kin_d, v_up_d, v_dn_d, &
        eigts1_d, eigts2_d, eigts3_d, vkb_sp_d, deeq_up_d, deeq_dn_d, &
        n_4f_proj, oc_shift_ry, p4f_d, &
        evc_d, e_up_h, e_dn_h, avg_iter_out ) RESULT(rc) &
        BIND(C, NAME="qe_col_solve_k_gpu")
      IMPORT :: C_INT, C_DOUBLE, C_PTR
      INTEGER(C_INT), VALUE :: nr1s, nr2s, nr3s, nr1xs, nr2xs, nr3xs, nnr_s
      INTEGER(C_INT), VALUE :: npwx, npw, n_up, n_dn, n_occ_up, n_occ_dn
      INTEGER(C_INT), VALUE :: nkb, nhm, nat, ntyp, nr1p, nr2p, nr3p
      INTEGER(C_INT), VALUE :: use_fp32_vloc, ozaki_mode, init_sc_is_id, dual_stream, maxter
      INTEGER(C_INT), VALUE :: n_4f_proj
      REAL(C_DOUBLE), VALUE :: ethr, empty_ethr, oc_shift_ry
      TYPE(C_PTR), VALUE :: ofsbeta_h, ityp_h, nh_h, q_h, tau_h, deeq_up_h, deeq_dn_h
      TYPE(C_PTR), VALUE :: igk_d, mill_d, g2kin_d, v_up_d, v_dn_d
      TYPE(C_PTR), VALUE :: eigts1_d, eigts2_d, eigts3_d, vkb_sp_d, deeq_up_d, deeq_dn_d
      TYPE(C_PTR), VALUE :: p4f_d, evc_d, e_up_h, e_dn_h, avg_iter_out
      INTEGER(C_INT) :: rc
    END FUNCTION qe_col_solve_k_gpu

    SUBROUTINE qe_sum_band_col_gpu( &
        nr1, nr2, nr3, nr1x, nr2x, nr3x, nnr_s, &
        npwx, npw, n_up, n_dn, use_fp32, omega, &
        igk_d, mill_d, wg_up_h, wg_dn_h, evc_d, rho_up_d, rho_dn_d ) &
        BIND(C, NAME="qe_sum_band_col_gpu")
      IMPORT :: C_INT, C_DOUBLE, C_PTR
      INTEGER(C_INT), VALUE :: nr1, nr2, nr3, nr1x, nr2x, nr3x, nnr_s
      INTEGER(C_INT), VALUE :: npwx, npw, n_up, n_dn, use_fp32
      REAL(C_DOUBLE), VALUE :: omega
      TYPE(C_PTR), VALUE :: igk_d, mill_d, wg_up_h, wg_dn_h, evc_d, rho_up_d, rho_dn_d
    END SUBROUTINE qe_sum_band_col_gpu

    SUBROUTINE qe_col_combine_rho_gpu( nnr_s, nnr_rho, m_hat_h, rho_up_d, rho_dn_d, rho_d ) &
        BIND(C, NAME="qe_col_combine_rho_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: nnr_s, nnr_rho
      TYPE(C_PTR), VALUE :: m_hat_h, rho_up_d, rho_dn_d, rho_d
    END SUBROUTINE qe_col_combine_rho_gpu

    SUBROUTINE qe_col_release_gpu() BIND(C, NAME="qe_col_release_gpu")
    END SUBROUTINE qe_col_release_gpu

    ! MC-PBE GPU & Host exports (from qe_mc_pbe.cu)
    SUBROUTINE qe_mc_pbe_eval_gpu( &
        nr, rho_d, rho_core_d, grho_d, order, mc_flag, &
        ex_out_d, v_out_d, h_out_d, n_clamped_host ) BIND(C, NAME="qe_mc_pbe_eval_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: nr, order, mc_flag
      TYPE(C_PTR), VALUE :: rho_d, rho_core_d, grho_d, ex_out_d, v_out_d, h_out_d, n_clamped_host
    END SUBROUTINE qe_mc_pbe_eval_gpu

    SUBROUTINE qe_mc_pbe_kernel_gpu( &
        nr, rho0_d, rho_core_d, grho0_d, drho_d, dgrho_d, order, mc_flag, &
        dv_out_d, dh_out_d ) BIND(C, NAME="qe_mc_pbe_kernel_gpu")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: nr, order, mc_flag
      TYPE(C_PTR), VALUE :: rho0_d, rho_core_d, grho0_d, drho_d, dgrho_d, dv_out_d, dh_out_d
    END SUBROUTINE qe_mc_pbe_kernel_gpu

    SUBROUTINE qe_mc_pbe_eval_host( &
        nr, rho_h, rho_core_h, grho_h, order, mc_flag, &
        ex_out_h, v_out_h, h_out_h, n_clamped_out ) BIND(C, NAME="qe_mc_pbe_eval_host")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: nr, order, mc_flag
      TYPE(C_PTR), VALUE :: rho_h, rho_core_h, grho_h, ex_out_h, v_out_h, h_out_h, n_clamped_out
    END SUBROUTINE qe_mc_pbe_eval_host

    SUBROUTINE qe_mc_pbe_kernel_host( &
        nr, rho0_h, rho_core_h, grho0_h, drho_h, dgrho_h, order, mc_flag, &
        dv_out_h, dh_out_h ) BIND(C, NAME="qe_mc_pbe_kernel_host")
      IMPORT :: C_INT, C_PTR
      INTEGER(C_INT), VALUE :: nr, order, mc_flag
      TYPE(C_PTR), VALUE :: rho0_h, rho_core_h, grho0_h, drho_h, dgrho_h, dv_out_h, dh_out_h
    END SUBROUTINE qe_mc_pbe_kernel_host
  END INTERFACE

CONTAINS

  SUBROUTINE qe_accel_init_env()
    CHARACTER(LEN=64) :: val
    INTEGER :: stat, ival
    REAL(C_DOUBLE) :: rval
    IF (qe_accel_inited) RETURN
    qe_accel_inited = .TRUE.

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_ACCEL_VLOC", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) ival
       IF (stat == 0) qe_accel_vloc = (ival /= 0)
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_ACCEL_SUMBAND", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) ival
       IF (stat == 0) qe_accel_sumband = (ival /= 0)
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_ACCEL_VUSPSI", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) ival
       IF (stat == 0) qe_accel_vuspsi = (ival /= 0)
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_TILED_VKB", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) ival
       IF (stat == 0) qe_accel_tiled_vkb = (ival /= 0)
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_ACCEL_CEGTERG", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) ival
       IF (stat == 0) qe_accel_cegterg = (ival /= 0)
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_FAST_DIAG", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) ival
       IF (stat == 0) qe_accel_fast_diag = (ival /= 0)
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_EVC_CACHE", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) ival
       IF (stat == 0) qe_accel_evc_cache = (ival /= 0)
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_VKB_CACHE", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) ival
       IF (stat == 0) qe_accel_vkb_cache = (ival /= 0)
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_DUAL_STREAM", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) ival
       IF (stat == 0) qe_accel_dual_stream = (ival /= 0)
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_DAV_LOCK", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) ival
       IF (stat == 0) qe_accel_dav_lock = (ival /= 0)
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_SAFE_MIXED", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) ival
       IF (stat == 0) qe_accel_safe_mixed = (ival /= 0)
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_SAFE_DR2_CUT", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) rval
       IF (stat == 0) qe_safe_dr2_cut = rval
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_SAFE_ETHR_CUT", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) rval
       IF (stat == 0) qe_safe_ethr_cut = rval
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_FP16_SEARCH", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) ival
       IF (stat == 0) qe_accel_fp16_search = (ival /= 0)
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_MIXED_SCF", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) ival
       IF (stat == 0) qe_accel_mixed_scf = (ival /= 0)
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_MIXED_MODE", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) ival
       IF (stat == 0 .AND. ival >= 0 .AND. ival <= 2) qe_mixed_mode = ival
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_MIXED_DR2_CUT", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) rval
       IF (stat == 0) qe_mixed_dr2_cut = rval
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_MIXED_ETHR_FLOOR", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) rval
       IF (stat == 0) qe_mixed_ethr_floor = rval
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_FP32_EARLY", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) ival
       IF (stat == 0) qe_accel_fp32_early = (ival /= 0)
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_FP32_CUT", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) rval
       IF (stat == 0) qe_fp32_ethr_cut = rval
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_DAVID_NDIM", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) ival
       IF (stat == 0 .AND. ival >= 2) qe_accel_david_ndim = ival
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_LOWVRAM_DAV", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) ival
       IF (stat == 0) qe_accel_lowvram_dav = ival
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_DAV_WIN_FRAC", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) rval
       IF (stat == 0 .AND. rval >= 0.10D0 .AND. rval <= 1.0D0) qe_accel_dav_win_frac = rval
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_MC_PBE", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) ival
       IF (stat == 0) qe_mc_pbe_enabled = (ival /= 0)
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_MC_XC_ORDER", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) ival
       IF (stat == 0 .AND. ival >= 4) qe_mc_xc_order = ival
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_MIX", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) ival
       IF (stat == 0) qe_accel_gpu_mix = (ival /= 0)
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_MG_SCF", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) ival
       IF (stat == 0) qe_accel_mg_scf = (ival /= 0)
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_MG_EFAC", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) rval
       IF (stat == 0 .AND. rval >= 0.20D0 .AND. rval <= 1.00D0) qe_mg_efac = rval
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_MG_KEEP_JAC", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) ival
       IF (stat == 0) qe_mg_keep_jac = (ival /= 0)
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_MG_DR2", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) rval
       IF (stat == 0 .AND. rval > 0.0D0) qe_mg_dr2_cut = rval
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_MG_ETHR", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) rval
       IF (stat == 0 .AND. rval > 0.0D0) qe_mg_handoff_ethr = rval
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_MG_MAXIT", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) ival
       IF (stat == 0 .AND. ival >= 1) qe_mg_maxit = ival
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_MG_KSTRIDE", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) ival
       IF (stat == 0 .AND. ival >= 0) qe_mg_kstride_env = ival
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_PPCG", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) ival
       IF (stat == 0) qe_accel_ppcg = (ival /= 0)
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_PPCG_INNER", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) ival
       IF (stat == 0 .AND. ival >= 1 .AND. ival <= 12) qe_ppcg_max_inner = ival
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_PPCG_OUTER", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) ival
       IF (stat == 0 .AND. ival >= 1 .AND. ival <= 8) qe_ppcg_max_outer = ival
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_PPCG_BUF", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) ival
       IF (stat == 0 .AND. ival >= 32) qe_ppcg_buf_max = ival
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_STEP0_SCREEN", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) ival
       IF (stat == 0) qe_accel_step0_screen = (ival /= 0)
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_STEP0_FAC", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) rval
       IF (stat == 0 .AND. rval > 0.0D0 .AND. rval <= 1.0D0) qe_step0_tol_fac = rval
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_OZAKI", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) ival
       IF (stat == 0) qe_accel_ozaki = (ival /= 0)
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_K1_PRECOND", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) ival
       IF (stat == 0) qe_accel_k1_precond = (ival /= 0)
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_KSTREAMS", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) ival
       IF (stat == 0) qe_accel_kstreams = ival
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_MULTI_SLOTS", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) ival
       IF (stat == 0 .AND. ival >= 1) qe_accel_multi_slots = ival
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_VRAM_BUDGET_MB", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) ival
       IF (stat == 0 .AND. ival >= 0) qe_accel_vram_budget_mb = ival
    END IF

    ! Adaptive shared-GPU k-stream capping when multiple systems share one GPU via MPS
    IF (qe_accel_kstreams == -1 .AND. qe_accel_multi_slots > 1) THEN
       IF (qe_accel_multi_slots >= 4 .OR. (qe_accel_vram_budget_mb > 0 .AND. qe_accel_vram_budget_mb < 8000)) THEN
          qe_accel_kstreams = 1
       ELSE
          qe_accel_kstreams = 2
       END IF
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_COL_PRED", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) ival
       IF (stat == 0) qe_accel_col_pred = (ival /= 0)
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_COL_DR2", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) rval
       IF (stat == 0 .AND. rval > 0.0D0) qe_col_dr2_cut = rval
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_COL_ETHR", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) rval
       IF (stat == 0 .AND. rval > 0.0D0) qe_col_handoff_ethr = rval
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_COL_MAXIT", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) ival
       IF (stat == 0 .AND. ival >= 1) qe_col_maxit = ival
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_COL_MIN_NBND", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) ival
       IF (stat == 0 .AND. ival >= 8) qe_col_min_nbnd = ival
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_STONER_MIX", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) ival
       IF (stat == 0) qe_accel_stoner_mix = ival
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_REALSPACE_VNL", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) ival
       IF (stat == 0) qe_accel_rs_vnl = (ival /= 0)
    END IF

    CALL GET_ENVIRONMENT_VARIABLE("QE_GPU_RS_DR2", val, STATUS=stat)
    IF (stat == 0 .AND. LEN_TRIM(val) > 0) THEN
       READ(val, *, IOSTAT=stat) rval
       IF (stat == 0 .AND. rval >= 0.0D0) qe_rs_vnl_dr2_cut = rval
    END IF
  END SUBROUTINE qe_accel_init_env

  SUBROUTINE qe_accel_reset_job()
    IMPLICIT NONE
    qe_scf_iter_cur = 0
    qe_current_ethr = 1.0D0
    qe_current_dr2 = 1.0D0
    qe_safe_ethr_locked = .FALSE.
    qe_fp64_locked = .FALSE.
    qe_prev_iter_exact_fp64 = .FALSE.
    qe_safe_mixed_active = .FALSE.
    qe_mixed_active = .FALSE.
    qe_safe_sb_active = .FALSE.
    qe_mg_active = .FALSE.
    qe_col_active = .FALSE.
    qe_tiled_vkb_active = .FALSE.
    qe_opencore_4f_enabled = .FALSE.
  END SUBROUTINE qe_accel_reset_job

  INTEGER FUNCTION qe_next_smooth_even( n_in ) RESULT(res)
    INTEGER, INTENT(IN) :: n_in
    INTEGER :: cand, t
    cand = MAX(2, n_in)
    IF ( MOD(cand, 2) /= 0 ) cand = cand + 1
    DO
       t = cand
       DO WHILE ( MOD(t, 2) == 0 )
          t = t / 2
       END DO
       DO WHILE ( MOD(t, 3) == 0 )
          t = t / 3
       END DO
       DO WHILE ( MOD(t, 5) == 0 )
          t = t / 5
       END DO
       IF ( t == 1 ) THEN
          res = cand
          RETURN
       END IF
       cand = cand + 2
    END DO
  END FUNCTION qe_next_smooth_even

  ! Update mixed-precision latches at each SCF iteration (called right before c_bands in electrons.f90)
  SUBROUTINE qe_update_scf_precision( iter, dr2, conv_thr )
    INTEGER, INTENT(IN) :: iter
    REAL(C_DOUBLE), INTENT(IN) :: dr2, conv_thr
    REAL(C_DOUBLE) :: cut, safe_cut
    CALL qe_accel_init_env()
    qe_current_conv_thr = conv_thr
    IF ( iter <= 1 ) THEN
       qe_fp64_locked = .FALSE.
       qe_rs_vnl_locked = .FALSE.
       qe_safe_fp64_locked = .FALSE.
       qe_safe_ethr_locked = .FALSE.
       qe_prev_iter_exact_fp64 = .FALSE.
       qe_current_dr2 = 1.0D0
    ELSE
       qe_current_dr2 = dr2
    END IF
    IF ( qe_mixed_dr2_cut > 0.0D0 ) THEN
       cut = qe_mixed_dr2_cut
    ELSE
       cut = MAX( conv_thr * 1.0D4, 1.0D-5 )
    END IF
    IF ( iter >= 2 .AND. dr2 <= cut ) THEN
       qe_fp64_locked = .TRUE.
    END IF
    qe_mixed_active = qe_accel_mixed_scf .AND. (qe_mixed_mode > 0) .AND. (.NOT. qe_fp64_locked)

    safe_cut = MAX( conv_thr * 1.0D5, qe_safe_dr2_cut )
    IF ( iter >= 2 .AND. dr2 <= safe_cut ) THEN
       qe_safe_fp64_locked = .TRUE.
       qe_safe_ethr_locked = .TRUE.
    END IF
    qe_safe_sb_active = qe_accel_safe_mixed .AND. (.NOT. qe_safe_fp64_locked)
    qe_safe_mixed_active = qe_accel_safe_mixed .AND. (.NOT. qe_safe_ethr_locked)
  END SUBROUTINE qe_update_scf_precision

  ! Latch vloc/cdiaghg FP32 permanently OFF as soon as Davidson ethr drops below safe FP32 noise floor (~3e-5)!
  SUBROUTINE qe_update_ethr_precision( ethr_in )
    REAL(C_DOUBLE), INTENT(IN) :: ethr_in
    qe_current_ethr = ethr_in
    IF ( ethr_in <= qe_safe_ethr_cut ) THEN
       qe_safe_ethr_locked = .TRUE.
    END IF
    qe_safe_mixed_active = qe_accel_safe_mixed .AND. (.NOT. qe_safe_ethr_locked) .AND. (.NOT. qe_safe_fp64_locked)
  END SUBROUTINE qe_update_ethr_precision

END MODULE qe_gpu_accel_mod
