#!/usr/bin/env python3
"""Apply Steps 3 & 4 GPU low-VRAM + high-throughput CUDA/Fortran acceleration patches to QE 7.6.

Idempotent and strict: verifies every target block matches uniquely before modifying.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path


def patch_once(path: Path, marker: str, old: str, new: str) -> None:
    text = path.read_text()
    if marker in text:
        print(f"[skip] {path}: already has {marker}")
        return
    cnt = text.count(old)
    if cnt != 1:
        raise RuntimeError(f"[FAIL] {path}: expected 1 match for {marker}, found {cnt}:\n---\n{old}\n---")
    path.write_text(text.replace(old, new, 1))
    print(f"[ok]   patched {path} ({marker})")


def main():
    qe_root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/opt/qe-work")
    patch_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/workspace/patches")

    # 1. Copy CUDA sources and Fortran interface/wrappers
    shutil.copy2(patch_dir / "qe_gpu_accel.cu", qe_root / "UtilXlib" / "qe_gpu_accel.cu")
    shutil.copy2(patch_dir / "qe_mc_pbe.cu", qe_root / "UtilXlib" / "qe_mc_pbe.cu")
    shutil.copy2(patch_dir / "qe_gpu_accel_mod.f90", qe_root / "UtilXlib" / "qe_gpu_accel_mod.f90")
    shutil.copy2(patch_dir / "qe_gpu_wrappers.f90", qe_root / "PW" / "src" / "qe_gpu_wrappers.f90")
    print("[ok]   copied CUDA + Fortran accelerator sources")

    # 2. make.inc: ensure -lstdc++ in CUDA_LIBS and TOPDIR/BUILDDIR point to qe_root
    make_inc = qe_root / "make.inc"
    mi = make_inc.read_text()
    if "/opt/qe-upstream" in mi and str(qe_root) != "/opt/qe-upstream":
        mi = mi.replace("/opt/qe-upstream", str(qe_root))
    if "-lstdc++" not in mi:
        mi = mi.replace(
            "CUDA_LIBS=-cudalib=cufft,cublas,cusolver,curand -L$(BUILDDIR)/devxlib/src -ldevXlib",
            "CUDA_LIBS=-cudalib=cufft,cublas,cusolver,curand -L$(BUILDDIR)/devxlib/src -ldevXlib -lstdc++",
        )
    if "-I$(BUILDDIR)/UtilXlib" not in mi:
        mi = mi.replace(
            "IFLAGS         =  -I. -I$(TOPDIR)/include",
            "IFLAGS         =  -I. -I$(TOPDIR)/include -I$(BUILDDIR)/UtilXlib",
        )
    make_inc.write_text(mi)
    print("[ok]   checked make.inc")

    # 3. UtilXlib/Makefile: compile qe_gpu_accel_mod.o, qe_gpu_accel.o, qe_mc_pbe.o into libutil.a
    util_mk = qe_root / "UtilXlib" / "Makefile"
    um = util_mk.read_text()
    if "qe_gpu_accel.o" not in um:
        if "util_param.o" not in um:
            raise RuntimeError("UtilXlib/Makefile: expected util_param.o")
        um = um.replace(
            "util_param.o",
            "util_param.o \\\nqe_gpu_accel_mod.o \\\nqe_gpu_accel.o \\\nqe_mc_pbe.o",
            1,
        )
        um += (
            "\n# Custom CUDA accelerator & smooth MC-PBE kernels\n"
            "qe_gpu_accel.o : qe_gpu_accel.cu\n"
            "\tnvcc -O3 -arch=sm_90 -std=c++14 -Xcompiler -fPIC -c $< -o $@\n\n"
            "qe_mc_pbe.o : qe_mc_pbe.cu\n"
            "\tnvcc -O3 -arch=sm_90 -std=c++14 -Xcompiler -fPIC -c $< -o $@\n"
        )
        util_mk.write_text(um)
        print("[ok]   patched UtilXlib/Makefile")
    else:
        print("[skip] UtilXlib/Makefile already patched")

    # 4. LAXlib/cdiaghg.f90: hybrid Zen4-CPU + GPU Cholesky-Cheevd/Zheevd + lwork_d bugfix + single-rank skip
    cdiag = qe_root / "LAXlib" / "cdiaghg.f90"
    patch_once(
        cdiag,
        "QE_GPU_ACCEL_CDIAGHG_USE",
        """#if defined(__CUDA)
  USE cudafor
  !
  USE cusolverdn
#endif""",
        """#if defined(__CUDA)
  USE cudafor
  !
  USE cusolverdn
#endif
  ! QE_GPU_ACCEL_CDIAGHG_USE
  USE, INTRINSIC :: ISO_C_BINDING, ONLY : C_INT, C_DOUBLE, C_DOUBLE_COMPLEX
  USE qe_gpu_accel_mod, ONLY : qe_accel_init_env, qe_accel_fast_diag, qe_mixed_active, qe_safe_mixed_active""",
    )
    patch_once(
        cdiag,
        "QE_GPU_ACCEL_CDIAGHG_DECL",
        """  INTEGER              :: lwork, info""",
        """  ! QE_GPU_ACCEL_CDIAGHG_DECL
  INTEGER              :: lwork, info, nproc_loc, fast_rc
  INTEGER(C_INT)       :: use_f32_c
#if defined(__CUDA)
  INTERFACE
    FUNCTION qe_cdiaghg_fast_mixed_gpu_c( n_c, m_c, ldh_c, h_c, s_c, e_c, v_c, use_f32 ) RESULT(rc) &
        BIND(C, NAME="qe_cdiaghg_fast_mixed_gpu")
      USE, INTRINSIC :: ISO_C_BINDING
      INTEGER(C_INT), VALUE :: n_c, m_c, ldh_c, use_f32
      COMPLEX(C_DOUBLE_COMPLEX), DEVICE :: h_c(*), s_c(*), v_c(*)
      REAL(C_DOUBLE), DEVICE :: e_c(*)
      INTEGER(C_INT) :: rc
    END FUNCTION qe_cdiaghg_fast_mixed_gpu_c
  END INTERFACE
#endif""",
    )
    patch_once(
        cdiag,
        "QE_GPU_ACCEL_CDIAGHG_BODY",
        """  IF ( me_bgrp == root_bgrp ) THEN
      !
      ! Keeping compatibility for both CUSolver and CustomEigensolver, CUSolver below
      !
#if defined(__CUDA)

#if ! defined(__USE_GLOBAL_BUFFER)""",
        """  CALL qe_accel_init_env()
  IF ( me_bgrp == root_bgrp ) THEN
      ! QE_GPU_ACCEL_CDIAGHG_BODY
#if defined(__CUDA)
      fast_rc = -1
      IF ( qe_accel_fast_diag ) THEN
         use_f32_c = MERGE(1_C_INT, 0_C_INT, qe_safe_mixed_active .OR. qe_mixed_active)
         fast_rc = INT( qe_cdiaghg_fast_mixed_gpu_c( INT(n,C_INT), INT(m,C_INT), INT(ldh,C_INT), h_d, s_d, e_d, v_d, use_f32_c ) )
      END IF
      IF ( fast_rc /= 0 ) THEN
#if ! defined(__USE_GLOBAL_BUFFER)""",
    )
    patch_once(
        cdiag,
        "QE_GPU_ACCEL_CDIAGHG_LWORK",
        """      info = cusolverDnZhegvdx(cuSolverHandle, CUSOLVER_EIG_TYPE_1, CUSOLVER_EIG_MODE_VECTOR, CUSOLVER_EIG_RANGE_I, CUBLAS_FILL_MODE_UPPER, &
                                  n, h_d, ldh, s_d, ldh, 0.D0, 0.D0, 1, m, h_meig, e_d, work_d, lwork, devInfo_d)""",
        """      ! QE_GPU_ACCEL_CDIAGHG_LWORK (fix upstream uninitialized lwork -> lwork_d)
      info = cusolverDnZhegvdx(cuSolverHandle, CUSOLVER_EIG_TYPE_1, CUSOLVER_EIG_MODE_VECTOR, CUSOLVER_EIG_RANGE_I, CUBLAS_FILL_MODE_UPPER, &
                                  n, h_d, ldh, s_d, ldh, 0.D0, 0.D0, 1, m, h_meig, e_d, work_d, lwork_d, devInfo_d)""",
    )
    patch_once(
        cdiag,
        "QE_GPU_ACCEL_CDIAGHG_ENDFALLBACK",
        """      CALL dev%release_buffer( s_bkp_d, info )
#endif
      !
      ! Keeping compatibility for both CUSolver and CustomEigensolver, CustomEigensolver below""",
        """      CALL dev%release_buffer( s_bkp_d, info )
#endif
      END IF  ! QE_GPU_ACCEL_CDIAGHG_ENDFALLBACK
      !
      ! Keeping compatibility for both CUSolver and CustomEigensolver, CustomEigensolver below""",
    )
    patch_once(
        cdiag,
        "QE_GPU_ACCEL_CDIAGHG_SKIPBCAST",
        """#else
  ALLOCATE(e_h(n), v_h(ldh,m))
  e_h(1:n) = e_d(1:n)
  v_h(1:ldh, 1:m) = v_d(1:ldh, 1:m)
  CALL MPI_BCAST( e_h, n, MPI_DOUBLE_PRECISION, root_bgrp, intra_bgrp_comm, info )
  IF ( info /= 0 ) &
        CALL lax_error__( 'cdiaghg', 'error broadcasting array e_d', ABS( info ) )
  CALL MPI_BCAST( v_h, ldh*m, MPI_DOUBLE_COMPLEX, root_bgrp, intra_bgrp_comm, info )
  IF ( info /= 0 ) &
        CALL lax_error__( 'cdiaghg', 'error broadcasting array v_d', ABS( info ) )
  e_d(1:n) = e_h(1:n)
  v_d(1:ldh, 1:m) = v_h(1:ldh, 1:m)
  DEALLOCATE(e_h, v_h)
#endif""",
        """#else
  ! QE_GPU_ACCEL_CDIAGHG_SKIPBCAST
  CALL MPI_COMM_SIZE( intra_bgrp_comm, nproc_loc, info )
  IF ( nproc_loc > 1 ) THEN
    ALLOCATE(e_h(n), v_h(ldh,m))
    e_h(1:n) = e_d(1:n)
    v_h(1:ldh, 1:m) = v_d(1:ldh, 1:m)
    CALL MPI_BCAST( e_h, n, MPI_DOUBLE_PRECISION, root_bgrp, intra_bgrp_comm, info )
    IF ( info /= 0 ) &
          CALL lax_error__( 'cdiaghg', 'error broadcasting array e_d', ABS( info ) )
    CALL MPI_BCAST( v_h, ldh*m, MPI_DOUBLE_COMPLEX, root_bgrp, intra_bgrp_comm, info )
    IF ( info /= 0 ) &
          CALL lax_error__( 'cdiaghg', 'error broadcasting array v_d', ABS( info ) )
    e_d(1:n) = e_h(1:n)
    v_d(1:ldh, 1:m) = v_h(1:ldh, 1:m)
    DEALLOCATE(e_h, v_h)
  END IF
#endif""",
    )

    # 5. KS_Solvers/Davidson/cegterg.f90: persistent GPU workspace + 3M-FP16/TF32 GEMMs + fused norm/conv + smart Low-VRAM Davidson!
    ceg = qe_root / "KS_Solvers" / "Davidson" / "cegterg.f90"
    patch_once(
        ceg,
        "QE_GPU_ACCEL_CEGTERG_USE",
        """  USE util_param,    ONLY : DP""",
        """  USE util_param,    ONLY : DP
  ! QE_GPU_ACCEL_CEGTERG_USE
  USE, INTRINSIC :: ISO_C_BINDING, ONLY : C_INT, C_DOUBLE, C_LOC
  USE qe_gpu_accel_mod, ONLY : qe_accel_init_env, qe_accel_cegterg, qe_accel_dav_lock, &
                               qe_accel_fast_diag, qe_scf_iter_cur, qe_prev_iter_exact_fp64, &
                               qe_accel_lowvram_dav, qe_accel_dav_win_frac, &
                               qe_mixed_active, qe_mixed_mode, qe_mixed_ethr_floor, qe_current_dr2, &
                               qe_safe_mixed_active, qe_accel_fp16_search, &
                               qe_accel_ppcg, qe_ppcg_max_inner, qe_ppcg_max_outer, qe_ppcg_buf_max, &
                               qe_accel_step0_screen, qe_step0_tol_fac, qe_accel_ozaki, &
                               qe_zgemm_fast_gpu, qe_zgemm_herm_lower_gpu, qe_set_identity_gpu, &
                               qe_cdiaghg_fast_mixed_gpu, qe_cdiaghg_std_mixed_gpu, qe_cegterg_pack_unconv_gpu, &
                               qe_cegterg_norm_cols_gpu, qe_cegterg_check_conv_gpu, &
                               qe_cegterg_partition_locked_gpu, qe_cegterg_ortho_cgs2_gpu, &
                               qe_cegterg_hermitize_gpu, qe_cegterg_sort_assemble_gpu, &
                               qe_d2d_copy_cols_gpu, qe_zgemm_inplace_right_mixed_gpu, &
                               qe_ppcg_init_e_r2_gpu, qe_ppcg_form_res_gpu, qe_ppcg_2x2_update_gpu, &
                               qe_ppcg_compute_rw_gpu, qe_ppcg_compact_cg_gpu, qe_ppcg_save_p_gpu, &
                               qe_cegterg_step0_norms_gpu, qe_cegterg_step0_screen_id_gpu, &
                               qe_cegterg_step0_screen_vc_gpu, qe_cegterg_step0_form_w_gpu""",
    )
    patch_once(
        ceg,
        "QE_GPU_ACCEL_CEGTERG_POOL",
        """  COMPLEX(DP), ALLOCATABLE :: hc(:,:), sc(:,:), vc(:,:)
  !$acc declare device_resident(hc, sc, vc)
    ! Hamiltonian on the reduced basis
    ! S matrix on the reduced basis
    ! the eigenvectors of the Hamiltonian
  REAL(DP), ALLOCATABLE :: ew(:)
    ! eigenvalues of the reduced hamiltonian (work space)
  COMPLEX(DP), ALLOCATABLE :: psi(:,:), hpsi(:,:), spsi(:,:)""",
        """  ! QE_GPU_ACCEL_CEGTERG_POOL: persistent GPU pools + Wave 5 Diag-PPCG-CG low-VRAM buffers
  COMPLEX(DP), ALLOCATABLE, SAVE, TARGET :: hc(:,:), sc(:,:), vc(:,:)
  REAL(DP), ALLOCATABLE, SAVE, TARGET :: ew(:)
  COMPLEX(DP), ALLOCATABLE, SAVE, TARGET :: psi(:,:), hpsi(:,:), spsi(:,:)
  COMPLEX(DP), ALLOCATABLE, SAVE, TARGET :: hx_p(:,:), w_p(:,:), hw_p(:,:), p_prev_p(:,:)
  COMPLEX(DP), ALLOCATABLE, SAVE, TARGET :: hc_p(:,:), sc_p(:,:), vc_p(:,:), ov_p(:,:)
  REAL(DP), ALLOCATABLE, SAVE, TARGET :: ew_p(:)
  INTEGER, ALLOCATABLE, TARGET :: unconv_cols(:), conv_i(:), in_batch_i(:)
  INTEGER, ALLOCATABLE, TARGET :: lock_cols(:), act_cols(:), btype_act(:), conv_act_i(:), ones_act(:), sort_perm(:)
  INTEGER, ALLOCATABLE, TARGET :: act_cols_p(:), conv_p(:), conv_rr_p(:), ones_p(:), src_j_p(:), keep_b_p(:)
  REAL(DP), ALLOCATABLE, TARGET :: e_lock_h(:), e_act_h(:), e_comb_h(:), r2_p(:), de_p(:), rw_p(:), rw_prev_p(:), beta_cg_p(:)
  INTEGER(C_INT), TARGET :: notcnv_c, m_orth_c
  REAL(C_DOUBLE), TARGET :: off2_max_c, r2_max_c, max_ratio_c
  LOGICAL, ALLOCATABLE :: in_batch(:), has_prev_p(:)
  INTEGER :: nvecx_loc, n_win, m_step, maxter_loc, rr_cursor, k_scan, idx_pick, nproc_bgrp, mm_loc, mm_search, mm_ovlp, mm_rot, std_rc
  INTEGER :: n_lock, n_act, nbase_act, nb1_act, nvecx_act, notcnv_act, m_orth, lock_it, max_lock_it, ii, jj, tmp_i
  INTEGER :: m_buf_p, i_out_p, max_out_p, i_in_p, m_act_p, c0_p, m_chk_p, m_keep_p, rr_rc_p, b_idx_p, use_cg_c
  REAL(DP) :: ethr_loc, empty_ethr_loc, tmp_e, thr_b_p
  LOGICAL :: use_lowvram_dav, init_sc_is_id, use_ppcg_loc, do_cg_p, step0_done, step0_skip_diag, can_screen_s0
  INTEGER(8) :: dav_bytes""",
    )
    patch_once(
        ceg,
        "QE_GPU_ACCEL_CEGTERG_EVC_TARGET",
        """  COMPLEX(DP), INTENT(INOUT) :: evc(npwx*npol,nvec)""",
        """  ! QE_GPU_ACCEL_CEGTERG_EVC_TARGET
  COMPLEX(DP), TARGET, INTENT(INOUT) :: evc(npwx*npol,nvec)""",
    )
    patch_once(
        ceg,
        "QE_GPU_ACCEL_CEGTERG_BTYPE_TARGET",
        """  INTEGER, INTENT(IN) :: btype(nvec)""",
        """  ! QE_GPU_ACCEL_CEGTERG_BTYPE_TARGET
  INTEGER, TARGET, INTENT(IN) :: btype(nvec)""",
    )
    patch_once(
        ceg,
        "QE_GPU_ACCEL_CEGTERG_E_TARGET",
        """  REAL(DP), INTENT(OUT) :: e(nvec)""",
        """  ! QE_GPU_ACCEL_CEGTERG_E_TARGET
  REAL(DP), TARGET, INTENT(OUT) :: e(nvec)""",
    )
    patch_once(
        ceg,
        "QE_GPU_ACCEL_CEGTERG_ALLOC",
        """  ALLOCATE(  psi( npwx*npol, nvecx ), STAT=ierr )
  IF( ierr /= 0 ) &
     CALL errore( ' cegterg ',' cannot allocate psi ', ABS(ierr) )
  ALLOCATE( hpsi( npwx*npol, nvecx ), STAT=ierr )
  IF( ierr /= 0 ) &
     CALL errore( ' cegterg ',' cannot allocate hpsi ', ABS(ierr) )
  !$acc enter data create(psi, hpsi)
  !
  IF ( uspp ) THEN
     ALLOCATE( spsi( npwx*npol, nvecx ), STAT=ierr )
     IF( ierr /= 0 ) &
        CALL errore( ' cegterg ',' cannot allocate spsi ', ABS(ierr) )
     !$acc enter data create(spsi)
  END IF
  !
  ALLOCATE( sc( nvecx, nvecx ), STAT=ierr )
  IF( ierr /= 0 ) &
     CALL errore( ' cegterg ',' cannot allocate sc ', ABS(ierr) )
  ALLOCATE( hc( nvecx, nvecx ), STAT=ierr )
  IF( ierr /= 0 ) &
     CALL errore( ' cegterg ',' cannot allocate hc ', ABS(ierr) )
  ALLOCATE( vc( nvecx, nvecx ), STAT=ierr )
  IF( ierr /= 0 ) &
     CALL errore( ' cegterg ',' cannot allocate vc ', ABS(ierr) )
  ALLOCATE( ew( nvecx ), STAT=ierr )
  IF( ierr /= 0 ) &
       CALL errore( ' cegterg ',' cannot allocate ew ', ABS(ierr) )
  !$acc enter data create(ew)""",
        """  ! QE_GPU_ACCEL_CEGTERG_ALLOC: smart Low-VRAM Davidson + persistent GPU buffers + Wave 4 mixed precision
  CALL qe_accel_init_env()
  nproc_bgrp = mp_size( intra_bgrp_comm )
  mm_loc = MERGE( qe_mixed_mode, 0, qe_mixed_active )
  IF ( qe_mixed_active ) THEN
     ethr_loc = MAX( ethr, MIN( qe_mixed_ethr_floor, 0.05D0 * qe_current_dr2 ) )
     empty_ethr_loc = MAX( ethr_loc * 5.0D0, 1.0D-4 )
  ELSE
     ethr_loc = ethr
     empty_ethr_loc = MAX( ethr * 5.0D0, 1.0D-5 )
  END IF
  mm_search = mm_loc
  mm_ovlp   = mm_loc
  mm_rot    = mm_loc
  IF ( mm_loc == 0 .AND. qe_accel_ozaki ) THEN
     ! Wave 5/6: Hybrid Ozaki-II INT8 CRT (CN) + 1-Pass Scaled 1/2-Split FP16 (NN)!
     IF ( qe_current_dr2 > 1.0D-2 .AND. ethr_loc > 1.0D-4 ) THEN
        mm_search = 3   ! 1-split FP16 (5.0x on Krylov search vector!)
     ELSE IF ( ethr_loc > 1.0D-10 ) THEN
        mm_search = 4   ! 1-pass 2-split FP16 (1.4e-6 -> 2e-12 Ritz error, 2.7x!)
     END IF
     IF ( qe_current_dr2 > 1.0D-3 ) THEN
        mm_ovlp = 5     ! Ozaki-II INT8 CRT S=8 (~1e-8, 1.65x!)
        mm_rot  = 4     ! 1-pass 2-split FP16 (1.4e-6, 2.7x!)
     ELSE IF ( qe_current_dr2 > 1.0D-6 ) THEN
        mm_ovlp = 6     ! Ozaki-II INT8 CRT S=10 (~5e-11, 1.35x!)
        mm_rot  = 0     ! Exact IEEE FP64 Zgemm3m!
     END IF
  ELSE IF ( mm_search == 0 .AND. qe_accel_fp16_search .AND. qe_safe_mixed_active .AND. &
            qe_current_dr2 > 1.0D-2 .AND. ethr_loc > 1.0D-4 ) THEN
     mm_search = 2
  END IF

  ! Wave 5 Step 4: Low-VRAM Diag-PPCG-CG (Pre-screened <r|P^-1 r> + Fletcher-Reeves CG + 2x2 Exact RR + Single nvec RR!)
  use_ppcg_loc = qe_accel_ppcg .AND. (.NOT. uspp) .AND. (nbgrp == 1) .AND. &
                 (nproc_bgrp == 1) .AND. (npol == 2) .AND. (nvec >= 4) .AND. (qe_scf_iter_cur >= 2)
  IF ( use_ppcg_loc ) THEN
     ! Release any oversized Davidson buffers first so PPCG & Davidson NEVER overlap in VRAM!
     IF ( ALLOCATED(psi) ) THEN
        !$acc exit data delete(psi, hpsi)
        DEALLOCATE( psi, hpsi )
     END IF
     m_buf_p = MIN( nvec, qe_ppcg_buf_max )
     do_cg_p = (INT(kdmx, 8) * INT(nvec, 8) * 16_8 <= 1500000000_8)  ! Full CG conjugacy when p_prev <= 1.5 GiB (<= ~600 bands); ultra-low-VRAM on giant cells!
     IF ( ALLOCATED(hx_p) ) THEN
        IF ( SIZE(hx_p,1) /= kdmx .OR. SIZE(hx_p,2) /= nvec ) THEN
           !$acc exit data delete(hx_p)
           DEALLOCATE( hx_p )
        END IF
     END IF
     IF ( .NOT. ALLOCATED(hx_p) ) THEN
        ALLOCATE( hx_p(kdmx, nvec), STAT=ierr )
        IF ( ierr /= 0 ) CALL errore( ' cegterg ',' cannot allocate hx_p ', ABS(ierr) )
        !$acc enter data create(hx_p)
     END IF
     IF ( ALLOCATED(w_p) ) THEN
        IF ( SIZE(w_p,1) /= kdmx .OR. SIZE(w_p,2) /= m_buf_p ) THEN
           !$acc exit data delete(w_p, hw_p)
           DEALLOCATE( w_p, hw_p )
        END IF
     END IF
     IF ( .NOT. ALLOCATED(w_p) ) THEN
        ALLOCATE( w_p(kdmx, m_buf_p), hw_p(kdmx, m_buf_p), STAT=ierr )
        IF ( ierr /= 0 ) CALL errore( ' cegterg ',' cannot allocate w_p ', ABS(ierr) )
        !$acc enter data create(w_p, hw_p)
     END IF
     IF ( do_cg_p ) THEN
        IF ( ALLOCATED(p_prev_p) ) THEN
           IF ( SIZE(p_prev_p,1) /= kdmx .OR. SIZE(p_prev_p,2) /= nvec ) THEN
              !$acc exit data delete(p_prev_p)
              DEALLOCATE( p_prev_p )
           END IF
        END IF
        IF ( .NOT. ALLOCATED(p_prev_p) ) THEN
           ALLOCATE( p_prev_p(kdmx, nvec), STAT=ierr )
           IF ( ierr /= 0 ) CALL errore( ' cegterg ',' cannot allocate p_prev_p ', ABS(ierr) )
           !$acc enter data create(p_prev_p)
        END IF
     ELSE
        IF ( ALLOCATED(p_prev_p) ) THEN
           !$acc exit data delete(p_prev_p)
           DEALLOCATE( p_prev_p )
        END IF
        ! Allocate tiny 1x1 dummy so acc host_data use_device(p_prev_p) is always valid
        ALLOCATE( p_prev_p(1, 1) )
        !$acc enter data create(p_prev_p)
     END IF
     IF ( ALLOCATED(hc_p) ) THEN
        IF ( SIZE(hc_p,1) /= nvec .OR. SIZE(ov_p,2) /= m_buf_p ) THEN
           !$acc exit data delete(hc_p, sc_p, vc_p, ew_p, ov_p)
           DEALLOCATE( hc_p, sc_p, vc_p, ew_p, ov_p )
        END IF
     END IF
     IF ( .NOT. ALLOCATED(hc_p) ) THEN
        ALLOCATE( hc_p(nvec, nvec), sc_p(nvec, nvec), vc_p(nvec, nvec), ew_p(nvec), ov_p(nvec, m_buf_p), STAT=ierr )
        IF ( ierr /= 0 ) CALL errore( ' cegterg ',' cannot allocate hc_p ', ABS(ierr) )
        !$acc enter data create(hc_p, sc_p, vc_p, ew_p, ov_p)
     END IF

     ALLOCATE( act_cols_p(nvec), conv_p(nvec), conv_rr_p(nvec), ones_p(nvec), src_j_p(m_buf_p), keep_b_p(m_buf_p) )
     ALLOCATE( r2_p(nvec), de_p(nvec), rw_p(m_buf_p), rw_prev_p(nvec), beta_cg_p(m_buf_p), has_prev_p(nvec) )
     ones_p = 1
     conv_p = 0
     notcnv = nvec

     CALL h_psi_ptr( npwx, npw, nvec, evc, hx_p ) ; nhpsi = nhpsi + nvec
     !$acc host_data use_device(evc, hx_p, e)
     CALL qe_ppcg_init_e_r2_gpu( INT(npwx,C_INT), INT(npw,C_INT), INT(nvec,C_INT), INT(npol,C_INT), &
                                 C_LOC(evc(1,1)), C_LOC(hx_p(1,1)), C_LOC(e(1)), C_LOC(r2_p(1)) )
     !$acc end host_data
     DO ii = 1, nvec
        thr_b_p = MERGE( ethr_loc, empty_ethr_loc, btype(ii) == 1 )
        IF ( r2_p(ii) < 0.5_DP * thr_b_p ) conv_p(ii) = 1
     END DO

     max_out_p = qe_ppcg_max_outer

     ppcg_outer: DO i_out_p = 1, max_out_p
        has_prev_p = .FALSE.
        rw_prev_p = 0.0_DP
        ppcg_inner: DO i_in_p = 1, qe_ppcg_max_inner
           m_act_p = 0
           DO ii = 1, nvec
              IF ( conv_p(ii) == 0 ) THEN
                 m_act_p = m_act_p + 1
                 act_cols_p(m_act_p) = ii - 1
              END IF
           END DO
           IF ( m_act_p == 0 ) EXIT ppcg_inner

           DO c0_p = 1, m_act_p, m_buf_p
              m_chk_p = MIN( m_buf_p, m_act_p - c0_p + 1 )
              !$acc host_data use_device(e, evc, hx_p, w_p, ew_p)
              CALL qe_ppcg_form_res_gpu( INT(npwx,C_INT), INT(npw,C_INT), INT(m_chk_p,C_INT), INT(npol,C_INT), &
                                         C_LOC(act_cols_p(c0_p)), C_LOC(e(1)), C_LOC(evc(1,1)), C_LOC(hx_p(1,1)), &
                                         C_LOC(w_p(1,1)), C_LOC(ew_p(1)) )
              !$acc end host_data

              CALL g_psi_ptr( npwx, npw, m_chk_p, npol, w_p, ew_p )

              ! Pre-h_psi exact <r | P^{-1} r> filter: skip already-converged bands BEFORE GEMMs & h_psi!
              !$acc host_data use_device(e, evc, hx_p, w_p)
              CALL qe_ppcg_compute_rw_gpu( INT(npwx,C_INT), INT(npw,C_INT), INT(m_chk_p,C_INT), INT(npol,C_INT), &
                                           C_LOC(act_cols_p(c0_p)), C_LOC(e(1)), C_LOC(evc(1,1)), &
                                           C_LOC(hx_p(1,1)), C_LOC(w_p(1,1)), C_LOC(rw_p(1)) )
              !$acc end host_data

              m_keep_p = 0
              use_cg_c = 0
              DO jj = 1, m_chk_p
                 b_idx_p = act_cols_p(c0_p + jj - 1) + 1
                 thr_b_p = MERGE( ethr_loc, empty_ethr_loc, btype(b_idx_p) == 1 )
                 IF ( rw_p(jj) < 0.5_DP * thr_b_p ) THEN
                    conv_p(b_idx_p) = 1
                 ELSE
                    m_keep_p = m_keep_p + 1
                    src_j_p(m_keep_p) = jj - 1
                    keep_b_p(m_keep_p) = b_idx_p - 1
                    IF ( do_cg_p .AND. has_prev_p(b_idx_p) .AND. rw_prev_p(b_idx_p) > 1.0D-30 ) THEN
                       beta_cg_p(m_keep_p) = MIN( 1.0_DP, rw_p(jj) / rw_prev_p(b_idx_p) )
                       use_cg_c = 1
                    ELSE
                       beta_cg_p(m_keep_p) = 0.0_DP
                    END IF
                    rw_prev_p(b_idx_p) = rw_p(jj)
                 END IF
              END DO
              IF ( m_keep_p == 0 ) CYCLE

              CALL start_clock( 'cegterg:update' )
              !$acc host_data use_device(evc, w_p, ov_p, p_prev_p)
              IF ( m_keep_p < m_chk_p .OR. use_cg_c /= 0 ) THEN
                 CALL qe_ppcg_compact_cg_gpu( INT(npwx,C_INT), INT(npw,C_INT), INT(m_keep_p,C_INT), INT(npol,C_INT), &
                                              INT(use_cg_c,C_INT), C_LOC(src_j_p(1)), C_LOC(keep_b_p(1)), &
                                              C_LOC(beta_cg_p(1)), C_LOC(w_p(1,1)), C_LOC(p_prev_p(1,1)) )
              END IF
              CALL qe_zgemm_fast_gpu( 2_C_INT, 0_C_INT, INT(nvec,C_INT), INT(m_keep_p,C_INT), INT(kdim,C_INT), &
                                      1.0_C_DOUBLE, 0.0_C_DOUBLE, C_LOC(evc(1,1)), INT(kdmx,C_INT), &
                                      C_LOC(w_p(1,1)), INT(kdmx,C_INT), C_LOC(ov_p(1,1)), INT(nvec,C_INT), INT(mm_loc,C_INT) )
              CALL qe_zgemm_fast_gpu( 0_C_INT, 0_C_INT, INT(kdim,C_INT), INT(m_keep_p,C_INT), INT(nvec,C_INT), &
                                      -1.0_C_DOUBLE, 1.0_C_DOUBLE, C_LOC(evc(1,1)), INT(kdmx,C_INT), &
                                      C_LOC(ov_p(1,1)), INT(nvec,C_INT), C_LOC(w_p(1,1)), INT(kdmx,C_INT), INT(mm_loc,C_INT) )
              IF ( do_cg_p .AND. i_in_p < qe_ppcg_max_inner ) THEN
                 CALL qe_ppcg_save_p_gpu( INT(npwx,C_INT), INT(npw,C_INT), INT(m_keep_p,C_INT), INT(npol,C_INT), &
                                          C_LOC(keep_b_p(1)), C_LOC(w_p(1,1)), C_LOC(p_prev_p(1,1)) )
              END IF
              CALL qe_cegterg_norm_cols_gpu( INT(npwx,C_INT), INT(npw,C_INT), INT(m_keep_p,C_INT), INT(npol,C_INT), C_LOC(w_p(1,1)) )
              !$acc end host_data
              CALL stop_clock( 'cegterg:update' )

              CALL h_psi_ptr( npwx, npw, m_keep_p, w_p, hw_p ) ; nhpsi = nhpsi + m_keep_p

              !$acc host_data use_device(evc, hx_p, w_p, hw_p, e)
              CALL qe_ppcg_2x2_update_gpu( INT(npwx,C_INT), INT(npw,C_INT), INT(m_keep_p,C_INT), INT(npol,C_INT), &
                                           C_LOC(keep_b_p(1)), C_LOC(evc(1,1)), C_LOC(hx_p(1,1)), &
                                           C_LOC(w_p(1,1)), C_LOC(hw_p(1,1)), C_LOC(e(1)), C_LOC(de_p(1)) )
              !$acc end host_data

              DO jj = 1, m_keep_p
                 b_idx_p = keep_b_p(jj) + 1
                 has_prev_p(b_idx_p) = .TRUE.
                 thr_b_p = MERGE( ethr_loc, empty_ethr_loc, btype(b_idx_p) == 1 )
                 IF ( de_p(jj) < thr_b_p ) conv_p(b_idx_p) = 1
              END DO
           END DO
        END DO ppcg_inner

        ! Single nvec x nvec exact Rayleigh-Ritz projection (8x-20x cheaper than 2*nvec Davidson!)
        CALL start_clock( 'cegterg:overlap' )
        !$acc host_data use_device(evc, hx_p, hc_p, sc_p)
        IF ( nvec >= 256 .AND. kdim >= 16000 ) THEN
           CALL qe_zgemm_herm_lower_gpu( INT(nvec,C_INT), INT(kdim,C_INT), &
                                         C_LOC(evc(1,1)), INT(kdmx,C_INT), C_LOC(hx_p(1,1)), INT(kdmx,C_INT), &
                                         C_LOC(hc_p(1,1)), INT(nvec,C_INT), INT(mm_loc,C_INT) )
           CALL qe_zgemm_herm_lower_gpu( INT(nvec,C_INT), INT(kdim,C_INT), &
                                         C_LOC(evc(1,1)), INT(kdmx,C_INT), C_LOC(evc(1,1)), INT(kdmx,C_INT), &
                                         C_LOC(sc_p(1,1)), INT(nvec,C_INT), INT(mm_loc,C_INT) )
           CALL qe_cegterg_hermitize_gpu( INT(nvec,C_INT), 0_C_INT, INT(nvec,C_INT), C_LOC(hc_p(1,1)), C_LOC(sc_p(1,1)) )
        ELSE
           CALL qe_zgemm_fast_gpu( 2_C_INT, 0_C_INT, INT(nvec,C_INT), INT(nvec,C_INT), INT(kdim,C_INT), &
                                   1.0_C_DOUBLE, 0.0_C_DOUBLE, C_LOC(evc(1,1)), INT(kdmx,C_INT), &
                                   C_LOC(hx_p(1,1)), INT(kdmx,C_INT), C_LOC(hc_p(1,1)), INT(nvec,C_INT), INT(mm_loc,C_INT) )
           CALL qe_zgemm_fast_gpu( 2_C_INT, 0_C_INT, INT(nvec,C_INT), INT(nvec,C_INT), INT(kdim,C_INT), &
                                   1.0_C_DOUBLE, 0.0_C_DOUBLE, C_LOC(evc(1,1)), INT(kdmx,C_INT), &
                                   C_LOC(evc(1,1)), INT(kdmx,C_INT), C_LOC(sc_p(1,1)), INT(nvec,C_INT), INT(mm_loc,C_INT) )
        END IF
        !$acc end host_data
        CALL stop_clock( 'cegterg:overlap' )

        CALL start_clock( 'cegterg:diag' )
        rr_rc_p = -1
        !$acc host_data use_device(hc_p, sc_p, ew_p, vc_p)
        IF ( qe_accel_fast_diag ) THEN
           rr_rc_p = INT( qe_cdiaghg_fast_mixed_gpu( INT(nvec,C_INT), INT(nvec,C_INT), INT(nvec,C_INT), &
                          C_LOC(hc_p(1,1)), C_LOC(sc_p(1,1)), C_LOC(ew_p(1)), C_LOC(vc_p(1,1)), &
                          MERGE(1_C_INT, 0_C_INT, qe_safe_mixed_active .OR. qe_mixed_active) ) )
        END IF
        IF ( rr_rc_p /= 0 ) THEN
           CALL diaghg( nvec, nvec, hc_p, sc_p, nvec, ew_p, vc_p, me_bgrp, root_bgrp, intra_bgrp_comm )
        END IF
        !$acc end host_data
        CALL stop_clock( 'cegterg:diag' )

        conv_rr_p = 0
        !$acc host_data use_device(ew_p, e)
        CALL qe_cegterg_check_conv_gpu( INT(nvec,C_INT), REAL(ethr_loc,C_DOUBLE), REAL(empty_ethr_loc,C_DOUBLE), &
                                        C_LOC(btype(1)), C_LOC(ones_p(1)), C_LOC(ew_p(1)), C_LOC(e(1)), &
                                        C_LOC(conv_rr_p(1)), C_LOC(notcnv_c) )
        !$acc end host_data
        notcnv = 0
        DO ii = 1, nvec
           IF ( conv_p(ii) == 1 .AND. conv_rr_p(ii) == 1 ) THEN
              conv_p(ii) = 1
           ELSE
              conv_p(ii) = 0
              notcnv = notcnv + 1
           END IF
        END DO

        CALL start_clock( 'cegterg:last' )
        !$acc host_data use_device(evc, hx_p, vc_p)
        CALL qe_zgemm_inplace_right_mixed_gpu( INT(kdim,C_INT), INT(nvec,C_INT), INT(nvec,C_INT), &
                                               INT(kdmx,C_INT), INT(nvec,C_INT), &
                                               C_LOC(evc(1,1)), C_LOC(vc_p(1,1)), INT(mm_loc,C_INT) )
        IF ( notcnv > 0 .AND. i_out_p < max_out_p ) THEN
           CALL qe_zgemm_inplace_right_mixed_gpu( INT(kdim,C_INT), INT(nvec,C_INT), INT(nvec,C_INT), &
                                                  INT(kdmx,C_INT), INT(nvec,C_INT), &
                                                  C_LOC(hx_p(1,1)), C_LOC(vc_p(1,1)), INT(mm_loc,C_INT) )
        END IF
        !$acc end host_data
        CALL stop_clock( 'cegterg:last' )

        IF ( notcnv == 0 ) THEN
           dav_iter = MAX( 1, (nhpsi + nvec - 1) / nvec )
           DEALLOCATE( act_cols_p, conv_p, conv_rr_p, ones_p, src_j_p, keep_b_p )
           DEALLOCATE( r2_p, de_p, rw_p, rw_prev_p, beta_cg_p, has_prev_p )
           !$acc update host(e)
           CALL stop_clock( 'cegterg' )
           RETURN
        END IF
     END DO ppcg_outer

     DEALLOCATE( act_cols_p, conv_p, conv_rr_p, ones_p, src_j_p, keep_b_p )
     DEALLOCATE( r2_p, de_p, rw_p, rw_prev_p, beta_cg_p, has_prev_p )
     ! Release PPCG pools before Davidson fallback so both NEVER coexist in VRAM!
     IF ( ALLOCATED(hx_p) ) THEN
        !$acc exit data delete(hx_p, w_p, hw_p, p_prev_p)
        DEALLOCATE( hx_p, w_p, hw_p, p_prev_p )
     END IF
  END IF

  dav_bytes = INT(npwx, 8) * INT(npol, 8) * INT(nvecx, 8) * 32_8
  use_lowvram_dav = (nbgrp == 1) .AND. (nvec >= 64) .AND. ( &
     (qe_accel_lowvram_dav == 1) .OR. &
     (qe_accel_lowvram_dav < 0 .AND. dav_bytes > 12884901888_8) )
  IF ( use_lowvram_dav ) THEN
     n_win = MAX( 32, MIN( nvec, NINT(DBLE(nvec) * qe_accel_dav_win_frac) ) )
     nvecx_loc = MIN( nvecx, nvec + n_win )
     maxter_loc = maxter * MAX( 1, (nvec + n_win - 1) / n_win )
  ELSE
     n_win = nvecx - nvec
     nvecx_loc = nvecx
     maxter_loc = maxter
  END IF
  IF ( ALLOCATED(psi) ) THEN
     IF ( SIZE(psi,1) /= npwx*npol .OR. SIZE(psi,2) /= nvecx_loc ) THEN
        !$acc exit data delete(psi, hpsi)
        DEALLOCATE( psi, hpsi )
     END IF
  END IF
  IF ( .NOT. ALLOCATED(psi) ) THEN
     ALLOCATE(  psi( npwx*npol, nvecx_loc ), STAT=ierr )
     IF( ierr /= 0 ) CALL errore( ' cegterg ',' cannot allocate psi ', ABS(ierr) )
     ALLOCATE( hpsi( npwx*npol, nvecx_loc ), STAT=ierr )
     IF( ierr /= 0 ) CALL errore( ' cegterg ',' cannot allocate hpsi ', ABS(ierr) )
     !$acc enter data create(psi, hpsi)
  END IF
  !
  IF ( uspp ) THEN
     IF ( ALLOCATED(spsi) ) THEN
        IF ( SIZE(spsi,1) /= npwx*npol .OR. SIZE(spsi,2) /= nvecx_loc ) THEN
           !$acc exit data delete(spsi)
           DEALLOCATE( spsi )
        END IF
     END IF
     IF ( .NOT. ALLOCATED(spsi) ) THEN
        ALLOCATE( spsi( npwx*npol, nvecx_loc ), STAT=ierr )
        IF( ierr /= 0 ) CALL errore( ' cegterg ',' cannot allocate spsi ', ABS(ierr) )
        !$acc enter data create(spsi)
     END IF
  END IF
  !
  IF ( ALLOCATED(hc) ) THEN
     IF ( SIZE(hc,1) /= nvecx_loc .OR. SIZE(hc,2) /= nvecx_loc ) THEN
        !$acc exit data delete(sc, hc, vc, ew)
        DEALLOCATE( sc, hc, vc, ew )
     END IF
  END IF
  IF ( .NOT. ALLOCATED(hc) ) THEN
     ALLOCATE( sc( nvecx_loc, nvecx_loc ), STAT=ierr )
     IF( ierr /= 0 ) CALL errore( ' cegterg ',' cannot allocate sc ', ABS(ierr) )
     ALLOCATE( hc( nvecx_loc, nvecx_loc ), STAT=ierr )
     IF( ierr /= 0 ) CALL errore( ' cegterg ',' cannot allocate hc ', ABS(ierr) )
     ALLOCATE( vc( nvecx_loc, nvecx_loc ), STAT=ierr )
     IF( ierr /= 0 ) CALL errore( ' cegterg ',' cannot allocate vc ', ABS(ierr) )
     ALLOCATE( ew( nvecx_loc ), STAT=ierr )
     IF( ierr /= 0 ) CALL errore( ' cegterg ',' cannot allocate ew ', ABS(ierr) )
     !$acc enter data create(sc, hc, vc, ew)
  END IF
  ALLOCATE( unconv_cols( nvec ), in_batch( nvec ), conv_i( nvec ), in_batch_i( nvec ) )
  ALLOCATE( lock_cols( nvec ), act_cols( nvec ), btype_act( nvec ), conv_act_i( nvec ), ones_act( nvec ), sort_perm( nvec ) )
  ALLOCATE( e_lock_h( nvec ), e_act_h( nvec ), e_comb_h( nvec ) )
  conv_i = 0
  rr_cursor = 1""",
    )
    patch_once(
        ceg,
        "QE_GPU_ACCEL_CEGTERG_INIT_LD",
        """  CALL mp_type_create_column_section(sc(1,1), 0, nbase, nvecx, column_section_type)
  my_n = n_end - n_start + 1; !write (*,*) nbase,n_start,n_end
  !
  if (n_start .le. n_end) &
  CALL ZGEMM( 'C','N', nbase, my_n, kdim, ONE, psi, kdmx, hpsi(1,n_start), kdmx, ZERO, hc(1,n_start), nvecx )
  !
  if (n_start .le. n_end) & 
#if defined(__CUDA)
        CALL mp_sum( hc, 1, nbase, n_start, n_end , intra_bgrp_comm )
#else
        CALL mp_sum( hc(1:nbase, n_start:n_end), intra_bgrp_comm )
#endif
  CALL mp_gather( hc, column_section_type, recv_counts, displs, root_bgrp_id, inter_bgrp_comm )
  !
  IF ( uspp ) THEN
     !
     if (n_start .le. n_end) &
     CALL ZGEMM( 'C','N', nbase, my_n, kdim, ONE, psi, kdmx, spsi(1,n_start), kdmx, &
                 ZERO, sc(1,n_start), nvecx )
     !
  ELSE
     !
     if (n_start .le. n_end) &
     CALL ZGEMM( 'C','N', nbase, my_n, kdim, ONE, psi, kdmx, psi(1,n_start), kdmx, &
                 ZERO, sc(1,n_start), nvecx )
     !
  END IF""",
        """  ! QE_GPU_ACCEL_CEGTERG_INIT_LD: Wave 4C Hermitian BlockTri Zgemm3m + orthonormal sc=I shortcut!
  CALL mp_type_create_column_section(sc(1,1), 0, nbase, nvecx_loc, column_section_type)
  my_n = n_end - n_start + 1
  init_sc_is_id = .FALSE.
  step0_done = .FALSE.
  step0_skip_diag = .FALSE.
  IF ( nbgrp == 1 .AND. nproc_bgrp == 1 .AND. n_start == 1 .AND. n_end == nbase ) THEN
     IF ( nbase >= 256 .AND. kdim >= 16000 ) THEN
        CALL qe_zgemm_herm_lower_gpu( INT(nbase,C_INT), INT(kdim,C_INT), &
                                      C_LOC(psi(1,1)), INT(kdmx,C_INT), &
                                      C_LOC(hpsi(1,1)), INT(kdmx,C_INT), &
                                      C_LOC(hc(1,1)), INT(nvecx_loc,C_INT), INT(mm_loc,C_INT) )
     ELSE
        CALL qe_zgemm_fast_gpu( 2_C_INT, 0_C_INT, INT(nbase,C_INT), INT(nbase,C_INT), INT(kdim,C_INT), &
                                1.0_C_DOUBLE, 0.0_C_DOUBLE, C_LOC(psi(1,1)), INT(kdmx,C_INT), &
                                C_LOC(hpsi(1,1)), INT(kdmx,C_INT), C_LOC(hc(1,1)), INT(nvecx_loc,C_INT), INT(mm_loc,C_INT) )
     END IF
     IF ( (.NOT. uspp) .AND. qe_scf_iter_cur >= 2 .AND. nbase == nvec .AND. &
          ((.NOT. qe_safe_mixed_active) .OR. nbase <= 256) .AND. (.NOT. qe_mixed_active) .AND. &
          (qe_prev_iter_exact_fp64 .OR. nbase <= 256) .AND. MOD(qe_scf_iter_cur, 5) /= 0 ) THEN
        CALL qe_set_identity_gpu( INT(nbase,C_INT), INT(nvecx_loc,C_INT), C_LOC(sc(1,1)) )
        init_sc_is_id = .TRUE.
     ELSE IF ( uspp ) THEN
        IF ( nbase >= 256 .AND. kdim >= 16000 ) THEN
           CALL qe_zgemm_herm_lower_gpu( INT(nbase,C_INT), INT(kdim,C_INT), &
                                         C_LOC(psi(1,1)), INT(kdmx,C_INT), &
                                         C_LOC(spsi(1,1)), INT(kdmx,C_INT), &
                                         C_LOC(sc(1,1)), INT(nvecx_loc,C_INT), INT(mm_loc,C_INT) )
        ELSE
           CALL qe_zgemm_fast_gpu( 2_C_INT, 0_C_INT, INT(nbase,C_INT), INT(nbase,C_INT), INT(kdim,C_INT), &
                                   1.0_C_DOUBLE, 0.0_C_DOUBLE, C_LOC(psi(1,1)), INT(kdmx,C_INT), &
                                   C_LOC(spsi(1,1)), INT(kdmx,C_INT), C_LOC(sc(1,1)), INT(nvecx_loc,C_INT), INT(mm_loc,C_INT) )
        END IF
     ELSE
        IF ( nbase >= 256 .AND. kdim >= 16000 ) THEN
           CALL qe_zgemm_herm_lower_gpu( INT(nbase,C_INT), INT(kdim,C_INT), &
                                         C_LOC(psi(1,1)), INT(kdmx,C_INT), &
                                         C_LOC(psi(1,1)), INT(kdmx,C_INT), &
                                         C_LOC(sc(1,1)), INT(nvecx_loc,C_INT), INT(mm_loc,C_INT) )
        ELSE
           CALL qe_zgemm_fast_gpu( 2_C_INT, 0_C_INT, INT(nbase,C_INT), INT(nbase,C_INT), INT(kdim,C_INT), &
                                   1.0_C_DOUBLE, 0.0_C_DOUBLE, C_LOC(psi(1,1)), INT(kdmx,C_INT), &
                                   C_LOC(psi(1,1)), INT(kdmx,C_INT), C_LOC(sc(1,1)), INT(nvecx_loc,C_INT), INT(mm_loc,C_INT) )
        END IF
     END IF
     IF ( nbase >= 256 .AND. kdim >= 16000 ) THEN
        CALL qe_cegterg_hermitize_gpu( INT(nbase,C_INT), 0_C_INT, INT(nvecx_loc,C_INT), C_LOC(hc(1,1)), C_LOC(sc(1,1)) )
     END IF
  ELSE
     if (n_start .le. n_end) &
     CALL qe_zgemm_fast_gpu( 2_C_INT, 0_C_INT, INT(nbase,C_INT), INT(my_n,C_INT), INT(kdim,C_INT), &
                             1.0_C_DOUBLE, 0.0_C_DOUBLE, C_LOC(psi(1,1)), INT(kdmx,C_INT), &
                             C_LOC(hpsi(1,n_start)), INT(kdmx,C_INT), C_LOC(hc(1,n_start)), INT(nvecx_loc,C_INT), INT(mm_loc,C_INT) )
     if (n_start .le. n_end) &
#if defined(__CUDA)
           CALL mp_sum( hc, 1, nbase, n_start, n_end , intra_bgrp_comm )
#else
           CALL mp_sum( hc(1:nbase, n_start:n_end), intra_bgrp_comm )
#endif
     CALL mp_gather( hc, column_section_type, recv_counts, displs, root_bgrp_id, inter_bgrp_comm )
     IF ( uspp ) THEN
        if (n_start .le. n_end) &
        CALL qe_zgemm_fast_gpu( 2_C_INT, 0_C_INT, INT(nbase,C_INT), INT(my_n,C_INT), INT(kdim,C_INT), &
                                1.0_C_DOUBLE, 0.0_C_DOUBLE, C_LOC(psi(1,1)), INT(kdmx,C_INT), &
                                C_LOC(spsi(1,n_start)), INT(kdmx,C_INT), C_LOC(sc(1,n_start)), INT(nvecx_loc,C_INT), INT(mm_loc,C_INT) )
     ELSE
        if (n_start .le. n_end) &
        CALL qe_zgemm_fast_gpu( 2_C_INT, 0_C_INT, INT(nbase,C_INT), INT(my_n,C_INT), INT(kdim,C_INT), &
                                1.0_C_DOUBLE, 0.0_C_DOUBLE, C_LOC(psi(1,1)), INT(kdmx,C_INT), &
                                C_LOC(psi(1,n_start)), INT(kdmx,C_INT), C_LOC(sc(1,n_start)), INT(nvecx_loc,C_INT), INT(mm_loc,C_INT) )
     END IF
  END IF""",
    )
    patch_once(
        ceg,
        "QE_GPU_ACCEL_CEGTERG_DIAG0",
        """     IF( my_bgrp_id == root_bgrp_id ) THEN
        CALL diaghg( nbase, nvec, hc, sc, nvecx, ew, vc, me_bgrp, root_bgrp, intra_bgrp_comm )
     END IF
     IF( nbgrp > 1 ) THEN
        CALL mp_bcast( vc, root_bgrp_id, inter_bgrp_comm )
        CALL mp_bcast( ew, root_bgrp_id, inter_bgrp_comm )
     ENDIF
     CALL stop_clock( 'cegterg:diag' )
     !
     CALL dev_memcpy (e, ew, (/ 1, nvec /), 1 )
     !$acc end host_data
     !
  END IF
  !
  ! ... iterate
  !
  iterate: DO kter = 1, maxter""",
        """     ! QE_GPU_ACCEL_CEGTERG_DIAG0: Wave 5 Step-0 Exact Cauchy-Schwarz Residual Screening + Zero-Diag Skip!
     can_screen_s0 = qe_accel_step0_screen .AND. (.NOT. uspp) .AND. nbgrp == 1 .AND. nproc_bgrp == 1 .AND. &
                     qe_scf_iter_cur >= 2 .AND. nbase == nvec .AND. nvec >= 96 .AND. (.NOT. qe_mixed_active) .AND. &
                     ((.NOT. qe_safe_mixed_active) .OR. nvec <= 256)
     IF ( can_screen_s0 ) THEN
        !$acc host_data use_device(hpsi)
        CALL qe_cegterg_step0_norms_gpu( INT(npwx,C_INT), INT(npw,C_INT), INT(nvec,C_INT), INT(npol,C_INT), &
                                         INT(nvecx_loc,C_INT), C_LOC(hpsi(1,1)), C_LOC(hc(1,1)), &
                                         C_LOC(off2_max_c), C_LOC(r2_max_c) )
        !$acc end host_data
        IF ( init_sc_is_id .AND. off2_max_c <= (0.05D0 * ethr_loc)**2 .AND. off2_max_c <= 1.0D-8 ) THEN
           CALL qe_cegterg_step0_screen_id_gpu( INT(nvec,C_INT), REAL(ethr_loc,C_DOUBLE), REAL(empty_ethr_loc,C_DOUBLE), &
                                                REAL(qe_step0_tol_fac,C_DOUBLE), C_LOC(btype(1)), C_LOC(e(1)), &
                                                C_LOC(conv_i(1)), C_LOC(notcnv_c), C_LOC(max_ratio_c) )
           IF ( notcnv_c == 0 .AND. max_ratio_c <= 1.0D-3 ) THEN
              IF ( off2_max_c > 1.0D-20 ) THEN
                 std_rc = INT( qe_cdiaghg_std_mixed_gpu( INT(nbase,C_INT), INT(nvec,C_INT), INT(nvecx_loc,C_INT), &
                               C_LOC(hc(1,1)), C_LOC(ew(1)), C_LOC(vc(1,1)), 0_C_INT ) )
                 IF ( std_rc /= 0 ) THEN
                    CALL diaghg( nbase, nvec, hc, sc, nvecx_loc, ew, vc, me_bgrp, root_bgrp, intra_bgrp_comm )
                 END IF
                 CALL dev_memcpy( e, ew, (/ 1, nvec /), 1 )
                 !$acc host_data use_device(psi, evc)
                 CALL qe_zgemm_fast_gpu( 0_C_INT, 0_C_INT, INT(kdim,C_INT), INT(nvec,C_INT), INT(nvec,C_INT), &
                                         1.0_C_DOUBLE, 0.0_C_DOUBLE, C_LOC(psi(1,1)), INT(kdmx,C_INT), &
                                         C_LOC(vc(1,1)), INT(nvecx_loc,C_INT), C_LOC(evc(1,1)), INT(kdmx,C_INT), 0_C_INT )
                 !$acc end host_data
              END IF
              conv(1:nvec) = .TRUE.
              notcnv = 0
              step0_done = .TRUE.
           ELSE
              IF ( notcnv_c == 0 ) THEN
                 CALL qe_cegterg_step0_screen_id_gpu( INT(nvec,C_INT), REAL(ethr_loc,C_DOUBLE), REAL(empty_ethr_loc,C_DOUBLE), &
                                                      1.0D-3, C_LOC(btype(1)), C_LOC(e(1)), &
                                                      C_LOC(conv_i(1)), C_LOC(notcnv_c), C_LOC(max_ratio_c) )
              END IF
              IF ( notcnv_c > 0 ) THEN
                 DO i = 1, nvec
                    conv(i) = (conv_i(i) /= 0)
                 END DO
                 notcnv = INT(notcnv_c)
              ELSE
                 conv(1:nvec) = .FALSE.
                 notcnv = nvec
              END IF
              step0_skip_diag = .TRUE.
           END IF
           CALL stop_clock( 'cegterg:diag' )
        ELSE
           std_rc = -1
           IF ( init_sc_is_id .AND. qe_accel_fast_diag ) THEN
              std_rc = INT( qe_cdiaghg_std_mixed_gpu( INT(nbase,C_INT), INT(nvec,C_INT), INT(nvecx_loc,C_INT), &
                            C_LOC(hc(1,1)), C_LOC(ew(1)), C_LOC(vc(1,1)), &
                            MERGE(1_C_INT, 0_C_INT, qe_safe_mixed_active .OR. qe_mixed_active) ) )
           END IF
           IF ( std_rc /= 0 ) THEN
              CALL diaghg( nbase, nvec, hc, sc, nvecx_loc, ew, vc, me_bgrp, root_bgrp, intra_bgrp_comm )
           END IF
           CALL stop_clock( 'cegterg:diag' )
           CALL dev_memcpy( e, ew, (/ 1, nvec /), 1 )
           CALL qe_cegterg_step0_screen_vc_gpu( INT(nvec,C_INT), INT(nvecx_loc,C_INT), REAL(ethr_loc,C_DOUBLE), &
                                                REAL(empty_ethr_loc,C_DOUBLE), REAL(qe_step0_tol_fac,C_DOUBLE), &
                                                C_LOC(btype(1)), C_LOC(vc(1,1)), C_LOC(conv_i(1)), C_LOC(notcnv_c), C_LOC(max_ratio_c) )
           IF ( notcnv_c == 0 .AND. max_ratio_c <= 1.0D-3 ) THEN
              !$acc host_data use_device(psi, evc)
              CALL qe_zgemm_fast_gpu( 0_C_INT, 0_C_INT, INT(kdim,C_INT), INT(nvec,C_INT), INT(nvec,C_INT), &
                                      1.0_C_DOUBLE, 0.0_C_DOUBLE, C_LOC(psi(1,1)), INT(kdmx,C_INT), &
                                      C_LOC(vc(1,1)), INT(nvecx_loc,C_INT), C_LOC(evc(1,1)), INT(kdmx,C_INT), 0_C_INT )
              !$acc end host_data
              conv(1:nvec) = .TRUE.
              notcnv = 0
              step0_done = .TRUE.
           ELSE
              IF ( notcnv_c == 0 ) THEN
                 CALL qe_cegterg_step0_screen_vc_gpu( INT(nvec,C_INT), INT(nvecx_loc,C_INT), REAL(ethr_loc,C_DOUBLE), &
                                                      REAL(empty_ethr_loc,C_DOUBLE), 1.0D-3, &
                                                      C_LOC(btype(1)), C_LOC(vc(1,1)), C_LOC(conv_i(1)), C_LOC(notcnv_c), C_LOC(max_ratio_c) )
              END IF
              IF ( notcnv_c > 0 ) THEN
                 DO i = 1, nvec
                    conv(i) = (conv_i(i) /= 0)
                 END DO
                 notcnv = INT(notcnv_c)
              END IF
           END IF
        END IF
     ELSE
        IF( my_bgrp_id == root_bgrp_id ) THEN
           std_rc = -1
           IF ( init_sc_is_id .AND. qe_accel_fast_diag ) THEN
              std_rc = INT( qe_cdiaghg_std_mixed_gpu( INT(nbase,C_INT), INT(nvec,C_INT), INT(nvecx_loc,C_INT), &
                            C_LOC(hc(1,1)), C_LOC(ew(1)), C_LOC(vc(1,1)), &
                            MERGE(1_C_INT, 0_C_INT, qe_safe_mixed_active .OR. qe_mixed_active) ) )
           END IF
           IF ( std_rc /= 0 ) THEN
              CALL diaghg( nbase, nvec, hc, sc, nvecx_loc, ew, vc, me_bgrp, root_bgrp, intra_bgrp_comm )
           END IF
        END IF
        IF( nbgrp > 1 ) THEN
           CALL mp_bcast( vc, root_bgrp_id, inter_bgrp_comm )
           CALL mp_bcast( ew, root_bgrp_id, inter_bgrp_comm )
        ENDIF
        CALL stop_clock( 'cegterg:diag' )
        !
        CALL dev_memcpy (e, ew, (/ 1, nvec /), 1 )
     END IF
     !$acc end host_data
     !
  END IF
  !
  ! ... iterate
  !
  iterate: DO kter = 1, maxter_loc""",
    )
    patch_once(
        ceg,
        "QE_GPU_ACCEL_CEGTERG_PACK",
        """     np = 0
     !
     DO n = 1, nvec
        !
        IF ( .NOT. conv(n) ) THEN
           !
           ! ... this root not yet converged ... 
           !
           np = np + 1
           !
           ! ... reorder eigenvectors so that coefficients for unconverged
           ! ... roots come first. This allows to use quick matrix-matrix 
           ! ... multiplications to set a new basis vector (see below)
           !
           IF ( np /= n ) THEN
             !$acc parallel loop 
             DO i = 1, nvecx
               vc(i,np) = vc(i,n)
             END DO 
           END IF 
           !
           ! ... for use in g_psi_ptr
           !
           !$acc kernels 
           ew(nbase+np) = e(n)
           !$acc end kernels 
           !
        END IF
        !
     END DO
     !
     nb1 = nbase + 1
     !
     ! ... expand the basis set with new basis vectors ( H - e*S )|psi> ...
     !
     CALL divide(inter_bgrp_comm,nbase,n_start,n_end)
     my_n = n_end - n_start + 1; !write (*,*) nbase,n_start,n_end
     !
     !$acc host_data use_device(psi, spsi, vc)
     IF ( uspp ) THEN
        !
        if (n_start .le. n_end) &
        CALL ZGEMM( 'N','N', kdim, notcnv, my_n, ONE, spsi(1,n_start), kdmx, vc(n_start,1), nvecx, &
                    ZERO, psi(1,nb1), kdmx )
        !     
     ELSE
        !
        if (n_start .le. n_end) &
        CALL ZGEMM( 'N','N', kdim, notcnv, my_n, ONE, psi(1,n_start), kdmx, vc(n_start,1), nvecx, &
                    ZERO, psi(1,nb1), kdmx )
        !
     END IF
     !$acc end host_data
! NB: must not call mp_sum over inter_bgrp_comm here because it is done later to the full correction
     !
#if defined(__CUDA)
     !$acc parallel loop collapse(3) 
     DO np=1,notcnv
        DO ipol = 1, npol
           DO k=1,npwx
             psi(k + (ipol-1)*npwx,nbase+np) = - ew(nbase+np)*psi(k + (ipol-1)*npwx,nbase+np)
           END DO
        END DO
     END DO
     !$acc end parallel 
#else
     !$omp parallel do collapse(3)
     DO n = 1, notcnv
        DO ipol = 1, npol
           DO m = 1, numblock
              psi( (m-1)*blocksize+(ipol-1)*npwx+1: &
                    MIN(npw, m*blocksize)+(ipol-1)*npwx,nbase+n) = &
                         - ew(nbase+n) * &
              psi( (m-1)*blocksize+(ipol-1)*npwx+1: &
                    MIN(npw, m*blocksize)+(ipol-1)*npwx,nbase+n)
           END DO
        END DO
     END DO
     !$omp end parallel do
#endif
     !
     !$acc host_data use_device(psi, hpsi, vc, ew)
     if (n_start .le. n_end) &
     CALL ZGEMM( 'N','N', kdim, notcnv, my_n, ONE, hpsi(1,n_start), kdmx, vc(n_start,1), nvecx, &
                 ONE, psi(1,nb1), kdmx )
     CALL mp_sum( psi(:,nb1:nbase+notcnv), inter_bgrp_comm )
     !
     ! clean up garbage if there is any
     IF (npw < npwx) CALL dev_memset(psi, ZERO, [npw+1,npwx], 1, [nb1, nbase+notcnv])
     IF (npol == 2)  CALL dev_memset(psi, ZERO, [npwx+npw+1,2*npwx], 1, [nb1, nbase+notcnv])
     !
     !$acc end host_data
     CALL stop_clock( 'cegterg:update' )
     !
     ! ... approximate inverse iteration
     !
     CALL g_psi_ptr( npwx, npw, notcnv, npol, psi(1,nb1), ew(nb1) )
     !
     ! ... "normalize" correction vectors psi(:,nb1:nbase+notcnv) in
     ! ... order to improve numerical stability of subspace diagonalization
     ! ... (cdiaghg) ew is used as work array :
     !
     ! ...         ew = <psi_i|psi_i>,  i = nbase + 1, nbase + notcnv
     !
     !$acc parallel vector_length(96) 
     !$acc loop gang private(nbn)
     DO n = 1, notcnv
        !
        nbn = nbase + n
        !
        ew(n) = MYDDOT_VECTOR_GPU( 2*npw, psi(1,nbn), psi(1,nbn) )
        !
     END DO
     !
     IF(npol.ne.1) THEN 
       !$acc loop gang private(nbn)
       DO n = 1, notcnv 
         nbn = nbase + n
         ew(n) = ew(n)  + MYDDOT_VECTOR_GPU( 2*npw, psi(npwx+1,nbn), psi(npwx+1,nbn) ) 
       END DO 
     END IF 
     !$acc end parallel 
     !
     !$acc host_data use_device(ew)
     CALL mp_sum( ew( 1:notcnv ), intra_bgrp_comm )
     !$acc end host_data
     !
#if defined(__CUDA)
     !$acc parallel loop collapse(3) 
     DO i = 1,notcnv
        DO ipol = 1,npol
           DO k=1,npw
             psi(k + (ipol-1)*npwx,nbase+i) = psi(k+(ipol-1)*npwx,nbase+i)/SQRT( ew(i) )
           END DO
        END DO
     END DO
#else
     !$omp parallel do collapse(3)
     DO n = 1, notcnv
        DO ipol = 1, npol
           DO m = 1, numblock
              psi( (m-1)*blocksize+(ipol-1)*npwx+1: &
                    MIN(npw, m*blocksize)+(ipol-1)*npwx,nbase+n) = &
              psi( (m-1)*blocksize+(ipol-1)*npwx+1: &
                    MIN(npw, m*blocksize)+(ipol-1)*npwx,nbase+n) / &
                    SQRT( ew(n) )
           END DO
        END DO
     END DO
     !$omp end parallel do
#endif
     !
     ! ... here compute the hpsi and spsi of the new functions
     !
     CALL h_psi_ptr( npwx, npw, notcnv, psi(1,nb1), hpsi(1,nb1) ) ; nhpsi = nhpsi + notcnv
     !
     IF ( uspp ) CALL s_psi_ptr( npwx, npw, notcnv, psi(1,nb1), spsi(1,nb1) )
     !
     ! ... update the reduced hamiltonian
     !
     CALL start_clock( 'cegterg:overlap' )
     !
     !$acc host_data use_device(psi, hpsi, spsi, hc, sc)
     CALL divide_all(inter_bgrp_comm,nbase+notcnv,n_start,n_end,recv_counts,displs)
     CALL mp_type_create_column_section(sc(1,1), nbase, notcnv, nvecx, column_section_type)
     my_n = n_end - n_start + 1; !write (*,*) nbase+notcnv,n_start,n_end
     !
     CALL ZGEMM( 'C','N', notcnv, my_n, kdim, ONE, hpsi(1,nb1), kdmx, psi(1,n_start), kdmx, &
                 ZERO, hc(nb1,n_start), nvecx )
     !
     if (n_start .le. n_end) &
#if defined(__CUDA)
       CALL mp_sum( hc, nb1, nbase+notcnv, n_start, n_end , intra_bgrp_comm )
#else
       CALL mp_sum( hc(nb1:nbase+notcnv, n_start:n_end) , intra_bgrp_comm )
#endif
     CALL mp_gather( hc, column_section_type, recv_counts, displs, root_bgrp_id, inter_bgrp_comm )
     !
     CALL divide(inter_bgrp_comm,nbase+notcnv,n_start,n_end)
     my_n = n_end - n_start + 1; !write (*,*) nbase+notcnv,n_start,n_end
     IF ( uspp ) THEN
        !
        CALL ZGEMM( 'C','N', notcnv, my_n, kdim, ONE, spsi(1,nb1), kdmx, psi(1,n_start), kdmx, &
                    ZERO, sc(nb1,n_start), nvecx )
        !     
     ELSE
        !
        CALL ZGEMM( 'C','N', notcnv, my_n, kdim, ONE, psi(1,nb1), kdmx, psi(1,n_start), kdmx, &
                    ZERO, sc(nb1,n_start), nvecx )
        !
     END IF
     !
     if (n_start .le. n_end) & 
#if defined(__CUDA)
         CALL mp_sum( sc, nb1, nbase+notcnv, n_start, n_end , intra_bgrp_comm )
#else
         CALL mp_sum( sc(nb1:nbase+notcnv, n_start:n_end) , intra_bgrp_comm )
#endif
     CALL mp_gather( sc, column_section_type, recv_counts, displs, root_bgrp_id, inter_bgrp_comm )
     !$acc end host_data
     !
     CALL mp_type_free( column_section_type )
     !
     CALL stop_clock( 'cegterg:overlap' )
     !
     nbase = nbase + notcnv""",
        """     ! QE_GPU_ACCEL_CEGTERG_PACK: Step-0 zero-kter exit + zero-GEMM Step-0 residual + windowed round-robin
     IF ( step0_done ) THEN
        dav_iter = 0
        CALL stop_clock( 'cegterg:update' )
        EXIT iterate
     END IF
     m_step = MIN( notcnv, nvecx_loc - nbase )
     in_batch(1:nvec) = .FALSE.
     IF ( m_step >= notcnv ) THEN
        DO n = 1, nvec
           IF ( .NOT. conv(n) ) in_batch(n) = .TRUE.
        END DO
     ELSE
        np = 0
        DO k_scan = 0, nvec - 1
           idx_pick = MOD( rr_cursor - 1 + k_scan, nvec ) + 1
           IF ( .NOT. conv(idx_pick) ) THEN
              in_batch(idx_pick) = .TRUE.
              np = np + 1
              IF ( np == m_step ) THEN
                 rr_cursor = MOD( idx_pick, nvec ) + 1
                 EXIT
              END IF
           END IF
        END DO
     END IF
     nb1 = nbase + 1
     IF ( step0_skip_diag ) THEN
        np = 0
        DO n = 1, nvec
           IF ( in_batch(n) ) THEN
              np = np + 1
              unconv_cols(np) = n - 1
           END IF
        END DO
        !$acc host_data use_device(psi, hpsi, e, ew)
        CALL qe_cegterg_step0_form_w_gpu( INT(npwx,C_INT), INT(npw,C_INT), INT(m_step,C_INT), INT(npol,C_INT), &
                                          C_LOC(unconv_cols(1)), C_LOC(e(1)), C_LOC(psi(1,1)), C_LOC(hpsi(1,1)), &
                                          C_LOC(psi(1,nb1)), C_LOC(ew(nb1)) )
        !$acc end host_data
        step0_skip_diag = .FALSE.
     ELSE
        np = 0
        IF ( qe_accel_cegterg ) THEN
           DO n = 1, nvec
              IF ( in_batch(n) ) THEN
                 np = np + 1
                 unconv_cols(np) = n - 1
              END IF
           END DO
           IF ( np > 0 ) THEN
              !$acc host_data use_device(vc, e, ew)
              CALL qe_cegterg_pack_unconv_gpu( INT(nvecx_loc, C_INT), INT(nbase, C_INT), INT(np, C_INT), &
                                               C_LOC(unconv_cols(1)), C_LOC(vc(1,1)), C_LOC(e(1)), C_LOC(ew(1)) )
              !$acc end host_data
           END IF
        ELSE
           DO n = 1, nvec
              IF ( in_batch(n) ) THEN
                 np = np + 1
                 IF ( np /= n ) THEN
                   !$acc parallel loop
                   DO i = 1, nvecx_loc
                     vc(i,np) = vc(i,n)
                   END DO
                 END IF
                 !$acc kernels
                 ew(nbase+np) = e(n)
                 !$acc end kernels
              END IF
           END DO
        END IF
        !
        ! ... expand the basis set with new basis vectors ( H - e*S )|psi> ...
        !
        CALL divide(inter_bgrp_comm,nbase,n_start,n_end)
        my_n = n_end - n_start + 1
        !
        !$acc host_data use_device(psi, spsi, vc)
        IF ( uspp ) THEN
           if (n_start .le. n_end) &
           CALL qe_zgemm_fast_gpu( 0_C_INT, 0_C_INT, INT(kdim,C_INT), INT(m_step,C_INT), INT(my_n,C_INT), &
                                   1.0_C_DOUBLE, 0.0_C_DOUBLE, C_LOC(spsi(1,n_start)), INT(kdmx,C_INT), &
                                   C_LOC(vc(n_start,1)), INT(nvecx_loc,C_INT), C_LOC(psi(1,nb1)), INT(kdmx,C_INT), INT(mm_search,C_INT) )
        ELSE
           if (n_start .le. n_end) &
           CALL qe_zgemm_fast_gpu( 0_C_INT, 0_C_INT, INT(kdim,C_INT), INT(m_step,C_INT), INT(my_n,C_INT), &
                                   1.0_C_DOUBLE, 0.0_C_DOUBLE, C_LOC(psi(1,n_start)), INT(kdmx,C_INT), &
                                   C_LOC(vc(n_start,1)), INT(nvecx_loc,C_INT), C_LOC(psi(1,nb1)), INT(kdmx,C_INT), INT(mm_search,C_INT) )
        END IF
        !$acc end host_data
        !
#if defined(__CUDA)
        !$acc parallel loop collapse(3)
        DO np=1,m_step
           DO ipol = 1, npol
              DO k=1,npw
                psi(k + (ipol-1)*npwx,nbase+np) = - ew(nbase+np)*psi(k + (ipol-1)*npwx,nbase+np)
              END DO
           END DO
        END DO
        !$acc end parallel
#else
        !$omp parallel do collapse(3)
        DO n = 1, m_step
           DO ipol = 1, npol
              DO m = 1, numblock
                 psi( (m-1)*blocksize+(ipol-1)*npwx+1: &
                       MIN(npw, m*blocksize)+(ipol-1)*npwx,nbase+n) = &
                            - ew(nbase+n) * &
                 psi( (m-1)*blocksize+(ipol-1)*npwx+1: &
                       MIN(npw, m*blocksize)+(ipol-1)*npwx,nbase+n)
              END DO
           END DO
        END DO
        !$omp end parallel do
#endif
        !
        !$acc host_data use_device(psi, hpsi, vc, ew)
        if (n_start .le. n_end) &
        CALL qe_zgemm_fast_gpu( 0_C_INT, 0_C_INT, INT(kdim,C_INT), INT(m_step,C_INT), INT(my_n,C_INT), &
                                1.0_C_DOUBLE, 1.0_C_DOUBLE, C_LOC(hpsi(1,n_start)), INT(kdmx,C_INT), &
                                C_LOC(vc(n_start,1)), INT(nvecx_loc,C_INT), C_LOC(psi(1,nb1)), INT(kdmx,C_INT), INT(mm_search,C_INT) )
        CALL mp_sum( psi(:,nb1:nbase+m_step), inter_bgrp_comm )
        !
        IF ( .NOT. (qe_accel_cegterg .AND. nproc_bgrp == 1) ) THEN
           IF (npw < npwx) CALL dev_memset(psi, ZERO, [npw+1,npwx], 1, [nb1, nbase+m_step])
           IF (npol == 2)  CALL dev_memset(psi, ZERO, [npwx+npw+1,2*npwx], 1, [nb1, nbase+m_step])
        END IF
        !
        !$acc end host_data
     END IF
     CALL stop_clock( 'cegterg:update' )
     !
     CALL g_psi_ptr( npwx, npw, m_step, npol, psi(1,nb1), ew(nb1) )
     !
     IF ( qe_accel_cegterg .AND. nproc_bgrp == 1 ) THEN
        !$acc host_data use_device(psi)
        CALL qe_cegterg_norm_cols_gpu( INT(npwx,C_INT), INT(npw,C_INT), INT(m_step,C_INT), INT(npol,C_INT), C_LOC(psi(1,nb1)) )
        !$acc end host_data
     ELSE
        !$acc parallel vector_length(96)
        !$acc loop gang private(nbn)
        DO n = 1, m_step
           nbn = nbase + n
           ew(n) = MYDDOT_VECTOR_GPU( 2*npw, psi(1,nbn), psi(1,nbn) )
        END DO
        IF(npol.ne.1) THEN
          !$acc loop gang private(nbn)
          DO n = 1, m_step
            nbn = nbase + n
            ew(n) = ew(n) + MYDDOT_VECTOR_GPU( 2*npw, psi(npwx+1,nbn), psi(npwx+1,nbn) )
          END DO
        END IF
        !$acc end parallel
        !$acc host_data use_device(ew)
        CALL mp_sum( ew( 1:m_step ), intra_bgrp_comm )
        !$acc end host_data
        !$acc parallel loop collapse(3)
        DO i = 1,m_step
           DO ipol = 1,npol
              DO k=1,npw
                psi(k + (ipol-1)*npwx,nbase+i) = psi(k+(ipol-1)*npwx,nbase+i)/SQRT( ew(i) )
              END DO
           END DO
        END DO
     END IF
     !
     CALL h_psi_ptr( npwx, npw, m_step, psi(1,nb1), hpsi(1,nb1) ) ; nhpsi = nhpsi + m_step
     IF ( uspp ) CALL s_psi_ptr( npwx, npw, m_step, psi(1,nb1), spsi(1,nb1) )
     !
     CALL start_clock( 'cegterg:overlap' )
     !$acc host_data use_device(psi, hpsi, spsi, hc, sc)
     IF ( nbgrp == 1 .AND. nproc_bgrp == 1 .AND. m_step >= 256 .AND. kdim >= 16000 ) THEN
        ! Wave 4C + Wave 5 Step 5: Split large overlap into Ozaki-II rectangular (1..nbase) + Herm-lower BlockTri!
        CALL qe_zgemm_fast_gpu( 2_C_INT, 0_C_INT, INT(m_step,C_INT), INT(nbase,C_INT), INT(kdim,C_INT), &
                                1.0_C_DOUBLE, 0.0_C_DOUBLE, C_LOC(hpsi(1,nb1)), INT(kdmx,C_INT), &
                                C_LOC(psi(1,1)), INT(kdmx,C_INT), C_LOC(hc(nb1,1)), INT(nvecx_loc,C_INT), INT(mm_ovlp,C_INT) )
        CALL qe_zgemm_herm_lower_gpu( INT(m_step,C_INT), INT(kdim,C_INT), &
                                      C_LOC(hpsi(1,nb1)), INT(kdmx,C_INT), &
                                      C_LOC(psi(1,nb1)), INT(kdmx,C_INT), &
                                      C_LOC(hc(nb1,nb1)), INT(nvecx_loc,C_INT), INT(mm_loc,C_INT) )
        IF ( uspp ) THEN
           CALL qe_zgemm_fast_gpu( 2_C_INT, 0_C_INT, INT(m_step,C_INT), INT(nbase,C_INT), INT(kdim,C_INT), &
                                   1.0_C_DOUBLE, 0.0_C_DOUBLE, C_LOC(spsi(1,nb1)), INT(kdmx,C_INT), &
                                   C_LOC(psi(1,1)), INT(kdmx,C_INT), C_LOC(sc(nb1,1)), INT(nvecx_loc,C_INT), INT(mm_ovlp,C_INT) )
           CALL qe_zgemm_herm_lower_gpu( INT(m_step,C_INT), INT(kdim,C_INT), &
                                         C_LOC(spsi(1,nb1)), INT(kdmx,C_INT), &
                                         C_LOC(psi(1,nb1)), INT(kdmx,C_INT), &
                                         C_LOC(sc(nb1,nb1)), INT(nvecx_loc,C_INT), INT(mm_loc,C_INT) )
        ELSE
           CALL qe_zgemm_fast_gpu( 2_C_INT, 0_C_INT, INT(m_step,C_INT), INT(nbase,C_INT), INT(kdim,C_INT), &
                                   1.0_C_DOUBLE, 0.0_C_DOUBLE, C_LOC(psi(1,nb1)), INT(kdmx,C_INT), &
                                   C_LOC(psi(1,1)), INT(kdmx,C_INT), C_LOC(sc(nb1,1)), INT(nvecx_loc,C_INT), INT(mm_ovlp,C_INT) )
           CALL qe_zgemm_herm_lower_gpu( INT(m_step,C_INT), INT(kdim,C_INT), &
                                         C_LOC(psi(1,nb1)), INT(kdmx,C_INT), &
                                         C_LOC(psi(1,nb1)), INT(kdmx,C_INT), &
                                         C_LOC(sc(nb1,nb1)), INT(nvecx_loc,C_INT), INT(mm_loc,C_INT) )
        END IF
     ELSE IF ( nbgrp == 1 .AND. nproc_bgrp == 1 ) THEN
        ! Small-m fast path: single fused Zgemm launch per matrix (zero extra launch overhead!)
        CALL qe_zgemm_fast_gpu( 2_C_INT, 0_C_INT, INT(m_step,C_INT), INT(nbase+m_step,C_INT), INT(kdim,C_INT), &
                                1.0_C_DOUBLE, 0.0_C_DOUBLE, C_LOC(hpsi(1,nb1)), INT(kdmx,C_INT), &
                                C_LOC(psi(1,1)), INT(kdmx,C_INT), C_LOC(hc(nb1,1)), INT(nvecx_loc,C_INT), INT(mm_loc,C_INT) )
        IF ( uspp ) THEN
           CALL qe_zgemm_fast_gpu( 2_C_INT, 0_C_INT, INT(m_step,C_INT), INT(nbase+m_step,C_INT), INT(kdim,C_INT), &
                                   1.0_C_DOUBLE, 0.0_C_DOUBLE, C_LOC(spsi(1,nb1)), INT(kdmx,C_INT), &
                                   C_LOC(psi(1,1)), INT(kdmx,C_INT), C_LOC(sc(nb1,1)), INT(nvecx_loc,C_INT), INT(mm_loc,C_INT) )
        ELSE
           CALL qe_zgemm_fast_gpu( 2_C_INT, 0_C_INT, INT(m_step,C_INT), INT(nbase+m_step,C_INT), INT(kdim,C_INT), &
                                   1.0_C_DOUBLE, 0.0_C_DOUBLE, C_LOC(psi(1,nb1)), INT(kdmx,C_INT), &
                                   C_LOC(psi(1,1)), INT(kdmx,C_INT), C_LOC(sc(nb1,1)), INT(nvecx_loc,C_INT), INT(mm_loc,C_INT) )
        END IF
     ELSE
        CALL divide_all(inter_bgrp_comm,nbase+m_step,n_start,n_end,recv_counts,displs)
        CALL mp_type_create_column_section(sc(1,1), nbase, m_step, nvecx_loc, column_section_type)
        my_n = n_end - n_start + 1
        !
        CALL qe_zgemm_fast_gpu( 2_C_INT, 0_C_INT, INT(m_step,C_INT), INT(my_n,C_INT), INT(kdim,C_INT), &
                                1.0_C_DOUBLE, 0.0_C_DOUBLE, C_LOC(hpsi(1,nb1)), INT(kdmx,C_INT), &
                                C_LOC(psi(1,n_start)), INT(kdmx,C_INT), C_LOC(hc(nb1,n_start)), INT(nvecx_loc,C_INT), INT(mm_loc,C_INT) )
        !
        if (n_start .le. n_end) &
#if defined(__CUDA)
          CALL mp_sum( hc, nb1, nbase+m_step, n_start, n_end , intra_bgrp_comm )
#else
          CALL mp_sum( hc(nb1:nbase+m_step, n_start:n_end) , intra_bgrp_comm )
#endif
        CALL mp_gather( hc, column_section_type, recv_counts, displs, root_bgrp_id, inter_bgrp_comm )
        !
        CALL divide(inter_bgrp_comm,nbase+m_step,n_start,n_end)
        my_n = n_end - n_start + 1
        IF ( uspp ) THEN
           CALL qe_zgemm_fast_gpu( 2_C_INT, 0_C_INT, INT(m_step,C_INT), INT(my_n,C_INT), INT(kdim,C_INT), &
                                   1.0_C_DOUBLE, 0.0_C_DOUBLE, C_LOC(spsi(1,nb1)), INT(kdmx,C_INT), &
                                   C_LOC(psi(1,n_start)), INT(kdmx,C_INT), C_LOC(sc(nb1,n_start)), INT(nvecx_loc,C_INT), INT(mm_loc,C_INT) )
        ELSE
           CALL qe_zgemm_fast_gpu( 2_C_INT, 0_C_INT, INT(m_step,C_INT), INT(my_n,C_INT), INT(kdim,C_INT), &
                                   1.0_C_DOUBLE, 0.0_C_DOUBLE, C_LOC(psi(1,nb1)), INT(kdmx,C_INT), &
                                   C_LOC(psi(1,n_start)), INT(kdmx,C_INT), C_LOC(sc(nb1,n_start)), INT(nvecx_loc,C_INT), INT(mm_loc,C_INT) )
        END IF
        !
        if (n_start .le. n_end) &
#if defined(__CUDA)
            CALL mp_sum( sc, nb1, nbase+m_step, n_start, n_end , intra_bgrp_comm )
#else
            CALL mp_sum( sc(nb1:nbase+m_step, n_start:n_end) , intra_bgrp_comm )
#endif
        CALL mp_gather( sc, column_section_type, recv_counts, displs, root_bgrp_id, inter_bgrp_comm )
        CALL mp_type_free( column_section_type )
     END IF
     !$acc end host_data
     CALL stop_clock( 'cegterg:overlap' )
     !
     nbase = nbase + m_step""",
    )
    patch_once(
        ceg,
        "QE_GPU_ACCEL_CEGTERG_REFRESH",
        """     IF( my_bgrp_id == root_bgrp_id ) THEN
        CALL diaghg( nbase, nvec, hc, sc, nvecx, ew, vc, me_bgrp, root_bgrp, intra_bgrp_comm )
     END IF
     IF( nbgrp > 1 ) THEN
        CALL mp_bcast( vc, root_bgrp_id, inter_bgrp_comm )
        CALL mp_bcast( ew, root_bgrp_id, inter_bgrp_comm )
     ENDIF
     CALL stop_clock( 'cegterg:diag' )
     !$acc end host_data
     !
     ! ... test for convergence
     !
     !$acc parallel loop copy(conv(1:nvec)) copyin(btype(1:nvec))
     DO i = 1, nvec
       IF(btype(i) == 1) THEN
         conv(i) = ( ( ABS( ew(i) - e(i) ) < ethr ) )
       ELSE
         conv(i) = ( ( ABS( ew(i) - e(i) ) < empty_ethr ) )
       END IF 
     END DO 
     !
     ! ... next line useful for band parallelization of exact exchange
     IF ( nbgrp > 1 ) CALL mp_bcast(conv,root_bgrp_id,inter_bgrp_comm)
     !
     notcnv = COUNT( .NOT. conv(:) )
     !
     !$acc host_data use_device(ew,e)
     CALL dev_memcpy (e, ew, (/ 1, nvec /) )
     !$acc end host_data
     !
     ! ... if overall convergence has been achieved, or the dimension of
     ! ... the reduced basis set is becoming too large, or in any case if
     ! ... we are at the last iteration refresh the basis set. i.e. replace
     ! ... the first nvec elements with the current estimate of the
     ! ... eigenvectors;  set the basis dimension to nvec.
     !
     IF ( notcnv == 0 .OR. &
          nbase+notcnv > nvecx .OR. dav_iter == maxter ) THEN
        !
        CALL start_clock( 'cegterg:last' )
        !
        CALL divide(inter_bgrp_comm,nbase,n_start,n_end)
        my_n = n_end - n_start + 1; !write (*,*) nbase,n_start,n_end
        !$acc host_data use_device(evc, psi, vc)
        CALL ZGEMM( 'N','N', kdim, nvec, my_n, ONE, psi(1,n_start), kdmx, vc(n_start,1), nvecx, &
                    ZERO, evc, kdmx )
        CALL mp_sum( evc, inter_bgrp_comm )
        !$acc end host_data
        !
        IF ( notcnv == 0 ) THEN
           !
           ! ... all roots converged: return
           !
           CALL stop_clock( 'cegterg:last' )
           !
           EXIT iterate
           !
        ELSE IF ( dav_iter == maxter ) THEN
           !
           ! ... last iteration, some roots not converged: return
           !
           !!!WRITE( stdout, '(5X,"WARNING: ",I5, &
           !!!     &   " eigenvalues not converged")' ) notcnv
           !
           CALL stop_clock( 'cegterg:last' )
           !
           EXIT iterate
           !
        END IF
        !
        ! ... refresh psi, H*psi and S*psi
        !
        !$acc host_data use_device(evc, psi, hpsi, spsi, vc)
        CALL dev_memcpy(psi, evc, (/ 1, npwx*npol /), 1, &
                                      (/ 1, nvec /), 1)
        !
        IF ( uspp ) THEN
           !
           CALL ZGEMM( 'N','N', kdim, nvec, my_n, ONE, spsi(1,n_start), kdmx, vc(n_start,1), nvecx, &
                       ZERO, psi(1,nvec+1), kdmx)
           CALL dev_memcpy(spsi, psi(:,nvec+1:), &
                                        (/1, npwx*npol/), 1, &
                                        (/1, nvec/), 1)
           CALL mp_sum( spsi(:,1:nvec), inter_bgrp_comm )
           !
        END IF
        !
        CALL ZGEMM( 'N','N', kdim, nvec, my_n, ONE, hpsi(1,n_start), kdmx, vc(n_start,1), nvecx, &
                    ZERO, psi(1,nvec+1), kdmx )
        CALL dev_memcpy(hpsi, psi(:,nvec+1:), &
                                        (/1, npwx*npol/), 1, &
                                        (/1, nvec/), 1)
        CALL mp_sum( hpsi(:,1:nvec), inter_bgrp_comm )
        !$acc end host_data""",
        """     ! QE_GPU_ACCEL_CEGTERG_REFRESH: safe in_batch convergence + row-tiled in-place refresh
     IF( my_bgrp_id == root_bgrp_id ) THEN
        CALL diaghg( nbase, nvec, hc, sc, nvecx_loc, ew, vc, me_bgrp, root_bgrp, intra_bgrp_comm )
     END IF
     IF( nbgrp > 1 ) THEN
        CALL mp_bcast( vc, root_bgrp_id, inter_bgrp_comm )
        CALL mp_bcast( ew, root_bgrp_id, inter_bgrp_comm )
     ENDIF
     CALL stop_clock( 'cegterg:diag' )
     !$acc end host_data
     !
     IF ( qe_accel_cegterg .AND. nbgrp == 1 ) THEN
        DO i = 1, nvec
           in_batch_i(i) = MERGE(1, 0, in_batch(i))
           conv_i(i)     = MERGE(1, 0, conv(i))
        END DO
        !$acc host_data use_device(ew, e)
        CALL qe_cegterg_check_conv_gpu( INT(nvec,C_INT), REAL(ethr_loc,C_DOUBLE), REAL(empty_ethr_loc,C_DOUBLE), &
                                        C_LOC(btype(1)), C_LOC(in_batch_i(1)), C_LOC(ew(1)), C_LOC(e(1)), &
                                        C_LOC(conv_i(1)), C_LOC(notcnv_c) )
        !$acc end host_data
        DO i = 1, nvec
           conv(i) = (conv_i(i) /= 0)
        END DO
        notcnv = INT(notcnv_c)
     ELSE
        !$acc parallel loop copy(conv(1:nvec)) copyin(btype(1:nvec), in_batch(1:nvec))
        DO i = 1, nvec
          IF ( in_batch(i) .OR. conv(i) ) THEN
            IF(btype(i) == 1) THEN
              conv(i) = ( ( ABS( ew(i) - e(i) ) < ethr_loc ) )
            ELSE
              conv(i) = ( ( ABS( ew(i) - e(i) ) < empty_ethr_loc ) )
            END IF
          END IF
        END DO
        IF ( nbgrp > 1 ) CALL mp_bcast(conv,root_bgrp_id,inter_bgrp_comm)
        notcnv = COUNT( .NOT. conv(:) )
        !$acc host_data use_device(ew,e)
        CALL dev_memcpy (e, ew, (/ 1, nvec /) )
        !$acc end host_data
     END IF
     !
     ! Wave 4B/4C: Converged-Band-Locked + CGS2 Orthogonalized Davidson for true straggler tails!
     ! Triggered once bulk bands survived >=3 full iterations and only <=24 stragglers remain!
     IF ( qe_accel_dav_lock .AND. (.NOT. uspp) .AND. nbgrp == 1 .AND. nproc_bgrp == 1 .AND. &
          nvec >= 64 .AND. notcnv > 0 .AND. notcnv <= MIN(48, nvec / 16) .AND. &
          kter >= 2 .AND. dav_iter < maxter_loc ) THEN
        CALL start_clock( 'cegterg:last' )
        !$acc host_data use_device(evc, psi, vc)
        CALL qe_zgemm_fast_gpu( 0_C_INT, 0_C_INT, INT(kdim,C_INT), INT(nvec,C_INT), INT(nbase,C_INT), &
                                1.0_C_DOUBLE, 0.0_C_DOUBLE, C_LOC(psi(1,1)), INT(kdmx,C_INT), &
                                C_LOC(vc(1,1)), INT(nvecx_loc,C_INT), C_LOC(evc(1,1)), INT(kdmx,C_INT), 0_C_INT )
        !$acc end host_data
        CALL stop_clock( 'cegterg:last' )

        !$acc update self(e(1:nvec))
        n_lock = 0
        n_act = 0
        DO i = 1, nvec
           IF ( conv(i) ) THEN
              n_lock = n_lock + 1
              lock_cols(n_lock) = i - 1
              e_lock_h(n_lock) = e(i)
           ELSE
              n_act = n_act + 1
              act_cols(n_act) = i - 1
              e_act_h(n_act) = e(i)
              btype_act(n_act) = btype(i)
              conv_act_i(n_act) = 0
              ones_act(n_act) = 1
           END IF
        END DO

        !$acc host_data use_device(evc, psi, hpsi, vc)
        CALL qe_cegterg_partition_locked_gpu( INT(kdmx,C_INT), INT(nvec,C_INT), INT(nbase,C_INT), &
                                              INT(n_lock,C_INT), INT(n_act,C_INT), INT(kdmx,C_INT), INT(nvecx_loc,C_INT), &
                                              C_LOC(lock_cols(1)), C_LOC(act_cols(1)), &
                                              C_LOC(evc(1,1)), C_LOC(psi(1,1)), C_LOC(vc(1,1)) )
        CALL qe_zgemm_fast_gpu( 0_C_INT, 0_C_INT, INT(kdim,C_INT), INT(n_act,C_INT), INT(nbase,C_INT), &
                                1.0_C_DOUBLE, 0.0_C_DOUBLE, C_LOC(hpsi(1,1)), INT(kdmx,C_INT), &
                                C_LOC(vc(1,1)), INT(nvecx_loc,C_INT), C_LOC(evc(1,1)), INT(kdmx,C_INT), 0_C_INT )
        CALL qe_d2d_copy_cols_gpu( INT(kdmx,C_INT), INT(n_act,C_INT), C_LOC(hpsi(1,1)), C_LOC(evc(1,1)) )
        !$acc end host_data

        nvecx_act = MIN( nvecx_loc - n_lock, MAX( 12 * n_act, 128 ) )
        nbase_act = n_act
        notcnv_act = n_act
        e(1:n_act) = e_act_h(1:n_act)
        !$acc update device(e(1:n_act))

        !$acc host_data use_device(psi, hpsi, hc, sc, ew, vc)
        CALL qe_zgemm_fast_gpu( 2_C_INT, 0_C_INT, INT(n_act,C_INT), INT(n_act,C_INT), INT(kdim,C_INT), &
                                1.0_C_DOUBLE, 0.0_C_DOUBLE, C_LOC(hpsi(1,1)), INT(kdmx,C_INT), &
                                C_LOC(psi(1,n_lock+1)), INT(kdmx,C_INT), C_LOC(hc(1,1)), INT(nvecx_loc,C_INT), 0_C_INT )
        CALL qe_zgemm_fast_gpu( 2_C_INT, 0_C_INT, INT(n_act,C_INT), INT(n_act,C_INT), INT(kdim,C_INT), &
                                1.0_C_DOUBLE, 0.0_C_DOUBLE, C_LOC(psi(1,n_lock+1)), INT(kdmx,C_INT), &
                                C_LOC(psi(1,n_lock+1)), INT(kdmx,C_INT), C_LOC(sc(1,1)), INT(nvecx_loc,C_INT), 0_C_INT )
        CALL qe_cegterg_hermitize_gpu( INT(n_act,C_INT), 0_C_INT, INT(nvecx_loc,C_INT), C_LOC(hc(1,1)), C_LOC(sc(1,1)) )
        CALL diaghg( nbase_act, n_act, hc, sc, nvecx_loc, ew, vc, me_bgrp, root_bgrp, intra_bgrp_comm )
        !$acc end host_data

        max_lock_it = MIN( 40, MAX( maxter_loc - dav_iter + 15, 20 ) )
        DO lock_it = 1, max_lock_it
           IF ( notcnv_act <= 0 ) EXIT
           dav_iter = dav_iter + 1
           np = 0
           DO i = 1, n_act
              IF ( conv_act_i(i) == 0 ) THEN
                 np = np + 1
                 unconv_cols(np) = i - 1
              END IF
           END DO
           IF ( np == 0 ) THEN
              notcnv_act = 0
              EXIT
           END IF
           IF ( nbase_act + np > nvecx_act ) THEN
              !$acc host_data use_device(psi, hpsi, evc, vc, hc, sc, ew)
              CALL qe_zgemm_fast_gpu( 0_C_INT, 0_C_INT, INT(kdim,C_INT), INT(n_act,C_INT), INT(nbase_act,C_INT), &
                                      1.0_C_DOUBLE, 0.0_C_DOUBLE, C_LOC(psi(1,n_lock+1)), INT(kdmx,C_INT), &
                                      C_LOC(vc(1,1)), INT(nvecx_loc,C_INT), C_LOC(evc(1,1)), INT(kdmx,C_INT), 0_C_INT )
              CALL qe_d2d_copy_cols_gpu( INT(kdmx,C_INT), INT(n_act,C_INT), C_LOC(psi(1,n_lock+1)), C_LOC(evc(1,1)) )
              CALL qe_zgemm_fast_gpu( 0_C_INT, 0_C_INT, INT(kdim,C_INT), INT(n_act,C_INT), INT(nbase_act,C_INT), &
                                      1.0_C_DOUBLE, 0.0_C_DOUBLE, C_LOC(hpsi(1,1)), INT(kdmx,C_INT), &
                                      C_LOC(vc(1,1)), INT(nvecx_loc,C_INT), C_LOC(evc(1,1)), INT(kdmx,C_INT), 0_C_INT )
              CALL qe_d2d_copy_cols_gpu( INT(kdmx,C_INT), INT(n_act,C_INT), C_LOC(hpsi(1,1)), C_LOC(evc(1,1)) )
              nbase_act = n_act
              CALL qe_zgemm_fast_gpu( 2_C_INT, 0_C_INT, INT(n_act,C_INT), INT(n_act,C_INT), INT(kdim,C_INT), &
                                      1.0_C_DOUBLE, 0.0_C_DOUBLE, C_LOC(hpsi(1,1)), INT(kdmx,C_INT), &
                                      C_LOC(psi(1,n_lock+1)), INT(kdmx,C_INT), C_LOC(hc(1,1)), INT(nvecx_loc,C_INT), 0_C_INT )
              CALL qe_zgemm_fast_gpu( 2_C_INT, 0_C_INT, INT(n_act,C_INT), INT(n_act,C_INT), INT(kdim,C_INT), &
                                      1.0_C_DOUBLE, 0.0_C_DOUBLE, C_LOC(psi(1,n_lock+1)), INT(kdmx,C_INT), &
                                      C_LOC(psi(1,n_lock+1)), INT(kdmx,C_INT), C_LOC(sc(1,1)), INT(nvecx_loc,C_INT), 0_C_INT )
              CALL qe_cegterg_hermitize_gpu( INT(n_act,C_INT), 0_C_INT, INT(nvecx_loc,C_INT), C_LOC(hc(1,1)), C_LOC(sc(1,1)) )
              CALL diaghg( nbase_act, n_act, hc, sc, nvecx_loc, ew, vc, me_bgrp, root_bgrp, intra_bgrp_comm )
              !$acc end host_data
           END IF

           !$acc host_data use_device(vc, e, ew)
           CALL qe_cegterg_pack_unconv_gpu( INT(nvecx_loc,C_INT), INT(nbase_act,C_INT), INT(np,C_INT), &
                                            C_LOC(unconv_cols(1)), C_LOC(vc(1,1)), C_LOC(e(1)), C_LOC(ew(1)) )
           !$acc end host_data

           nb1_act = nbase_act + 1
           !$acc host_data use_device(psi, vc)
           CALL qe_zgemm_fast_gpu( 0_C_INT, 0_C_INT, INT(kdim,C_INT), INT(np,C_INT), INT(nbase_act,C_INT), &
                                   1.0_C_DOUBLE, 0.0_C_DOUBLE, C_LOC(psi(1,n_lock+1)), INT(kdmx,C_INT), &
                                   C_LOC(vc(1,1)), INT(nvecx_loc,C_INT), C_LOC(psi(1,n_lock+nb1_act)), INT(kdmx,C_INT), 0_C_INT )
           !$acc end host_data
           !$acc parallel loop collapse(3)
           DO ii = 1, np
              DO ipol = 1, npol
                 DO k = 1, npw
                    psi(k + (ipol-1)*npwx, n_lock+nbase_act+ii) = -ew(nbase_act+ii) * psi(k + (ipol-1)*npwx, n_lock+nbase_act+ii)
                 END DO
              END DO
           END DO
           !$acc end parallel
           !$acc host_data use_device(psi, hpsi, vc)
           CALL qe_zgemm_fast_gpu( 0_C_INT, 0_C_INT, INT(kdim,C_INT), INT(np,C_INT), INT(nbase_act,C_INT), &
                                   1.0_C_DOUBLE, 1.0_C_DOUBLE, C_LOC(hpsi(1,1)), INT(kdmx,C_INT), &
                                   C_LOC(vc(1,1)), INT(nvecx_loc,C_INT), C_LOC(psi(1,n_lock+nb1_act)), INT(kdmx,C_INT), 0_C_INT )
           !$acc end host_data

           CALL g_psi_ptr( npwx, npw, np, npol, psi(1,n_lock+nb1_act), ew(nb1_act) )

           !$acc host_data use_device(psi, evc)
           CALL qe_cegterg_ortho_cgs2_gpu( INT(npwx,C_INT), INT(npw,C_INT), INT(npol,C_INT), &
                                           INT(n_lock+nbase_act,C_INT), INT(np,C_INT), INT(kdmx,C_INT), &
                                           C_LOC(psi(1,1)), C_LOC(psi(1,n_lock+nb1_act)), C_LOC(evc(1,1)), C_LOC(m_orth_c) )
           !$acc end host_data
           m_orth = INT(m_orth_c)
           IF ( m_orth <= 0 ) THEN
              notcnv_act = 0
              EXIT
           END IF

           CALL h_psi_ptr( npwx, npw, m_orth, psi(1,n_lock+nb1_act), hpsi(1,nb1_act) ) ; nhpsi = nhpsi + m_orth

           CALL start_clock( 'cegterg:overlap' )
           !$acc host_data use_device(psi, hpsi, hc, sc)
           CALL qe_zgemm_fast_gpu( 2_C_INT, 0_C_INT, INT(m_orth,C_INT), INT(nbase_act+m_orth,C_INT), INT(kdim,C_INT), &
                                   1.0_C_DOUBLE, 0.0_C_DOUBLE, C_LOC(hpsi(1,nb1_act)), INT(kdmx,C_INT), &
                                   C_LOC(psi(1,n_lock+1)), INT(kdmx,C_INT), C_LOC(hc(nb1_act,1)), INT(nvecx_loc,C_INT), 0_C_INT )
           CALL qe_zgemm_fast_gpu( 2_C_INT, 0_C_INT, INT(m_orth,C_INT), INT(nbase_act+m_orth,C_INT), INT(kdim,C_INT), &
                                   1.0_C_DOUBLE, 0.0_C_DOUBLE, C_LOC(psi(1,n_lock+nb1_act)), INT(kdmx,C_INT), &
                                   C_LOC(psi(1,n_lock+1)), INT(kdmx,C_INT), C_LOC(sc(nb1_act,1)), INT(nvecx_loc,C_INT), 0_C_INT )
           nbase_act = nbase_act + m_orth
           CALL qe_cegterg_hermitize_gpu( INT(nbase_act,C_INT), INT(nb1_act-1,C_INT), INT(nvecx_loc,C_INT), &
                                          C_LOC(hc(1,1)), C_LOC(sc(1,1)) )
           !$acc end host_data
           CALL stop_clock( 'cegterg:overlap' )

           CALL start_clock( 'cegterg:diag' )
           !$acc host_data use_device(hc, sc, ew, vc)
           CALL diaghg( nbase_act, n_act, hc, sc, nvecx_loc, ew, vc, me_bgrp, root_bgrp, intra_bgrp_comm )
           !$acc end host_data
           CALL stop_clock( 'cegterg:diag' )

           !$acc host_data use_device(ew, e)
           CALL qe_cegterg_check_conv_gpu( INT(n_act,C_INT), REAL(ethr_loc,C_DOUBLE), REAL(empty_ethr_loc,C_DOUBLE), &
                                           C_LOC(btype_act(1)), C_LOC(ones_act(1)), C_LOC(ew(1)), C_LOC(e(1)), &
                                           C_LOC(conv_act_i(1)), C_LOC(notcnv_c) )
           !$acc end host_data
           notcnv_act = INT(notcnv_c)
        END DO

        CALL start_clock( 'cegterg:last' )
        !$acc host_data use_device(psi, vc, evc)
        CALL qe_zgemm_fast_gpu( 0_C_INT, 0_C_INT, INT(kdim,C_INT), INT(n_act,C_INT), INT(nbase_act,C_INT), &
                                1.0_C_DOUBLE, 0.0_C_DOUBLE, C_LOC(psi(1,n_lock+1)), INT(kdmx,C_INT), &
                                C_LOC(vc(1,1)), INT(nvecx_loc,C_INT), C_LOC(evc(1,1)), INT(kdmx,C_INT), 0_C_INT )
        CALL qe_d2d_copy_cols_gpu( INT(kdmx,C_INT), INT(n_act,C_INT), C_LOC(psi(1,n_lock+1)), C_LOC(evc(1,1)) )
        !$acc end host_data

        !$acc update self(e(1:n_act))
        e_comb_h(1:n_lock) = e_lock_h(1:n_lock)
        e_comb_h(n_lock+1:nvec) = e(1:n_act)
        DO i = 1, nvec
           sort_perm(i) = i - 1
        END DO
        DO ii = 2, nvec
           tmp_e = e_comb_h(ii)
           tmp_i = sort_perm(ii)
           jj = ii - 1
           DO WHILE ( jj >= 1 )
              IF ( e_comb_h(jj) <= tmp_e ) EXIT
              e_comb_h(jj+1) = e_comb_h(jj)
              sort_perm(jj+1) = sort_perm(jj)
              jj = jj - 1
           END DO
           e_comb_h(jj+1) = tmp_e
           sort_perm(jj+1) = tmp_i
        END DO
        e(1:nvec) = e_comb_h(1:nvec)
        !$acc update device(e(1:nvec))
        !$acc host_data use_device(psi, evc)
        CALL qe_cegterg_sort_assemble_gpu( INT(kdmx,C_INT), INT(nvec,C_INT), INT(kdmx,C_INT), &
                                           C_LOC(sort_perm(1)), C_LOC(psi(1,1)), C_LOC(evc(1,1)) )
        !$acc end host_data
        notcnv = notcnv_act
        CALL stop_clock( 'cegterg:last' )
        EXIT iterate
     END IF
     !
     IF ( notcnv == 0 .OR. &
          nbase >= nvecx_loc .OR. &
          (nbase > nvec .AND. nbase + MIN(notcnv, n_win) > nvecx_loc) .OR. &
          dav_iter == maxter_loc ) THEN
        !
        CALL start_clock( 'cegterg:last' )
        CALL divide(inter_bgrp_comm,nbase,n_start,n_end)
        my_n = n_end - n_start + 1
        !$acc host_data use_device(evc, psi, vc)
        CALL qe_zgemm_fast_gpu( 0_C_INT, 0_C_INT, INT(kdim,C_INT), INT(nvec,C_INT), INT(my_n,C_INT), &
                                1.0_C_DOUBLE, 0.0_C_DOUBLE, C_LOC(psi(1,n_start)), INT(kdmx,C_INT), &
                                C_LOC(vc(n_start,1)), INT(nvecx_loc,C_INT), C_LOC(evc(1,1)), INT(kdmx,C_INT), INT(mm_rot,C_INT) )
        CALL mp_sum( evc, inter_bgrp_comm )
        !$acc end host_data
        !
        IF ( notcnv == 0 ) THEN
           CALL stop_clock( 'cegterg:last' )
           EXIT iterate
        ELSE IF ( dav_iter == maxter_loc ) THEN
           CALL stop_clock( 'cegterg:last' )
           EXIT iterate
        END IF
        !
        !$acc host_data use_device(evc, psi, hpsi, spsi, vc)
        CALL dev_memcpy(psi, evc, (/ 1, npwx*npol /), 1, (/ 1, nvec /), 1)
        !
        IF ( nvecx_loc >= 2 * nvec ) THEN
           IF ( uspp ) THEN
              CALL qe_zgemm_fast_gpu( 0_C_INT, 0_C_INT, INT(kdim,C_INT), INT(nvec,C_INT), INT(my_n,C_INT), &
                                      1.0_C_DOUBLE, 0.0_C_DOUBLE, C_LOC(spsi(1,n_start)), INT(kdmx,C_INT), &
                                      C_LOC(vc(n_start,1)), INT(nvecx_loc,C_INT), C_LOC(psi(1,nvec+1)), INT(kdmx,C_INT), INT(mm_rot,C_INT) )
              CALL dev_memcpy(spsi, psi(:,nvec+1:), (/1, npwx*npol/), 1, (/1, nvec/), 1)
              CALL mp_sum( spsi(:,1:nvec), inter_bgrp_comm )
           END IF
           CALL qe_zgemm_fast_gpu( 0_C_INT, 0_C_INT, INT(kdim,C_INT), INT(nvec,C_INT), INT(my_n,C_INT), &
                                   1.0_C_DOUBLE, 0.0_C_DOUBLE, C_LOC(hpsi(1,n_start)), INT(kdmx,C_INT), &
                                   C_LOC(vc(n_start,1)), INT(nvecx_loc,C_INT), C_LOC(psi(1,nvec+1)), INT(kdmx,C_INT), INT(mm_rot,C_INT) )
           CALL dev_memcpy(hpsi, psi(:,nvec+1:), (/1, npwx*npol/), 1, (/1, nvec/), 1)
           CALL mp_sum( hpsi(:,1:nvec), inter_bgrp_comm )
        ELSE
           ! Low-VRAM row-tiled in-place ZGEMM (works for any nvecx_loc > nvec!)
           IF ( uspp ) THEN
              CALL qe_zgemm_inplace_right_mixed_gpu( INT(kdim, C_INT), INT(nvec, C_INT), INT(nbase, C_INT), &
                                                     INT(kdmx, C_INT), INT(nvecx_loc, C_INT), &
                                                     C_LOC(spsi(1,1)), C_LOC(vc(1,1)), INT(mm_rot, C_INT) )
           END IF
           CALL qe_zgemm_inplace_right_mixed_gpu( INT(kdim, C_INT), INT(nvec, C_INT), INT(nbase, C_INT), &
                                                  INT(kdmx, C_INT), INT(nvecx_loc, C_INT), &
                                                  C_LOC(hpsi(1,1)), C_LOC(vc(1,1)), INT(mm_rot, C_INT) )
        END IF
        !$acc end host_data""",
    )
    patch_once(
        ceg,
        "QE_GPU_ACCEL_CEGTERG_FREE",
        """  DEALLOCATE( recv_counts )
  DEALLOCATE( displs )
  DEALLOCATE( conv )
  !$acc exit data delete(ew)
  DEALLOCATE( ew )
  DEALLOCATE( vc )
  DEALLOCATE( hc )
  DEALLOCATE( sc )
  !
  IF ( uspp ) THEN
     !$acc exit data delete(spsi)
     DEALLOCATE( spsi )
  END IF
  !
  !$acc exit data delete(psi, hpsi)
  DEALLOCATE( hpsi )
  DEALLOCATE( psi )""",
        """  ! QE_GPU_ACCEL_CEGTERG_FREE: keep persistent GPU pools allocated across k-points
  DEALLOCATE( unconv_cols, in_batch, conv_i, in_batch_i )
  DEALLOCATE( lock_cols, act_cols, btype_act, conv_act_i, ones_act, sort_perm )
  DEALLOCATE( e_lock_h, e_act_h, e_comb_h )
  DEALLOCATE( recv_counts )
  DEALLOCATE( displs )
  DEALLOCATE( conv )""",
    )

    # 6. PW/src/Makefile: add qe_gpu_wrappers.o to PWLIBS
    pw_mk = qe_root / "PW" / "src" / "Makefile"
    patch_once(
        pw_mk,
        "qe_gpu_wrappers.o",
        """PWLIBS += \\
  utils_gpu.o \\
  oscdft_functions_gpu.o""",
        """PWLIBS += \\
  qe_gpu_wrappers.o \\
  utils_gpu.o \\
  oscdft_functions_gpu.o""",
    )

    # 7. PW/src/allocate_wfc.f90: tiled vkb mode (eliminate dense vkb!) + init GPU evc cache
    awfc = qe_root / "PW" / "src" / "allocate_wfc.f90"
    patch_once(
        awfc,
        "QE_GPU_ACCEL_ALLOCATE_WFC",
        """  USE noncollin_module, ONLY : npol
  !
  IMPLICIT NONE""",
        """  USE noncollin_module, ONLY : npol, noncolin
  USE uspp,             ONLY : okvan
  USE uspp_param,       ONLY : nhm, nsp
  USE control_flags,    ONLY : gamma_only, use_gpu, lforce, tstress
  USE ldaU,             ONLY : lda_plus_u
  USE realus,           ONLY : real_space
  USE bp,               ONLY : lelfield
  USE io_global,        ONLY : stdout
  USE qe_gpu_accel_mod, ONLY : qe_accel_init_env, qe_accel_tiled_vkb, qe_tiled_vkb_active, &
                               qe_vkb_sp, qe_accel_evc_cache, qe_evc_cache_init, &
                               qe_accel_vkb_cache, qe_vkb_sp_cache_init
  USE, INTRINSIC :: ISO_C_BINDING, ONLY : C_INT
  ! QE_GPU_ACCEL_ALLOCATE_WFC
  IMPLICIT NONE""",
    )
    patch_once(
        awfc,
        "QE_GPU_ACCEL_TILED_VKB_ALLOC",
        """  !   beta functions
  !
  ALLOCATE( vkb(npwx,nkb) )
  !$acc enter data create(vkb) """,
        """  ! QE_GPU_ACCEL_TILED_VKB_ALLOC: optionally eliminate dense vkb(npwx, nkb) via 1D phase tiling
  CALL qe_accel_init_env()
  qe_tiled_vkb_active = qe_accel_tiled_vkb .AND. noncolin .AND. use_gpu .AND. (nkb > 0) .AND. &
                        (.NOT. okvan) .AND. (.NOT. lda_plus_u) .AND. (.NOT. real_space) .AND. &
                        (.NOT. lelfield) .AND. (.NOT. gamma_only) .AND. (.NOT. lforce) .AND. (.NOT. tstress)
  IF ( qe_tiled_vkb_active ) THEN
     ALLOCATE( vkb(1, 1) )
     !$acc enter data create(vkb)
     IF ( ALLOCATED(qe_vkb_sp) ) THEN
        !$acc exit data delete(qe_vkb_sp)
        DEALLOCATE( qe_vkb_sp )
     END IF
     ALLOCATE( qe_vkb_sp(npwx, MAX(nhm, 1), MAX(nsp, 1)) )
     !$acc enter data create(qe_vkb_sp)
     IF ( qe_accel_vkb_cache .AND. nks > 1 ) THEN
        CALL qe_vkb_sp_cache_init( INT(nks, C_INT), INT(npwx, C_INT), INT(MAX(nhm, 1), C_INT), INT(MAX(nsp, 1), C_INT) )
     END IF
     WRITE( stdout, '(5X,"[QE-GPU-ACCEL] 1D-phase-tiled projectors ACTIVE: eliminated dense vkb(",I0,"x",I0,") = ",F8.2," MiB")' ) &
            npwx, nkb, DBLE(npwx)*DBLE(nkb)*16.0D0/(1024.0D0*1024.0D0)
  ELSE
     ALLOCATE( vkb(npwx,nkb) )
     !$acc enter data create(vkb)
  END IF
  IF ( qe_accel_evc_cache .AND. use_gpu .AND. nks > 1 ) THEN
     CALL qe_evc_cache_init( INT(nks, C_INT), INT(npwx*npol, C_INT), INT(nbnd, C_INT) )
  END IF""",
    )

    # 8. PW/src/init_us_2.f90: species-only vkb_sp + persistent k-point vkb_sp cache when tiled mode is active
    ius2 = qe_root / "PW" / "src" / "init_us_2.f90"
    patch_once(
        ius2,
        "QE_GPU_ACCEL_INIT_US_2",
        """    USE fft_base ,    ONLY : dfftp
    !
    IMPLICIT NONE""",
        """    USE fft_base ,    ONLY : dfftp
    ! QE_GPU_ACCEL_INIT_US_2
    USE qe_gpu_accel_mod, ONLY : qe_tiled_vkb_active, qe_vkb_sp, qe_tiled_q, qe_tiled_npw, qe_accel_vkb_cache
    USE qe_gpu_wrappers,  ONLY : init_us_2_sp_acc, qe_call_vkb_sp_cache_get, qe_call_vkb_sp_cache_put
    !
    IMPLICIT NONE""",
    )
    patch_once(
        ius2,
        "QE_GPU_ACCEL_INIT_US_2_VAR",
        """    LOGICAL :: run_on_gpu""",
        """    LOGICAL :: run_on_gpu
    INTEGER :: vkb_hit ! QE_GPU_ACCEL_INIT_US_2_VAR""",
    )
    patch_once(
        ius2,
        "QE_GPU_ACCEL_INIT_US_2_BODY",
        """    CALL start_clock( 'init_us_2' )
    !
    !$acc data present_or_copyin ( igk_(1:npw_) ) &""",
        """    CALL start_clock( 'init_us_2' )
    ! QE_GPU_ACCEL_INIT_US_2_BODY
    IF ( qe_tiled_vkb_active .AND. run_on_gpu ) THEN
       qe_tiled_q(1:3) = q_(1:3)
       qe_tiled_npw = npw_
       vkb_hit = 0
       IF ( qe_accel_vkb_cache ) THEN
          CALL qe_call_vkb_sp_cache_get( 1, npw_, q_, qe_vkb_sp, vkb_hit )
       END IF
       IF ( vkb_hit == 0 ) THEN
          !$acc data present_or_copyin ( igk_(1:npw_) ) present ( g(:,:), qe_vkb_sp(:,:,:) )
          CALL init_us_2_sp_acc( npw_, npwx, igk_, q_, tpiba, g, qe_vkb_sp )
          !$acc end data
          IF ( qe_accel_vkb_cache ) THEN
             CALL qe_call_vkb_sp_cache_put( 1, npw_, q_, qe_vkb_sp, vkb_hit )
          END IF
       END IF
       CALL stop_clock( 'init_us_2' )
       RETURN
    END IF
    !
    !$acc data present_or_copyin ( igk_(1:npw_) ) &""",
    )

    # 9. PW/src/usnldiag.f90: fast species-aggregated diagonal using |S_na(G)|^2 = 1
    usnl = qe_root / "PW" / "src" / "usnldiag.f90"
    patch_once(
        usnl,
        "QE_GPU_ACCEL_USNLDIAG",
        """  SUBROUTINE usnldiag_nc ( ) 
    !-----------------------------------------------------------------------
    !
    COMPLEX(DP), ALLOCATABLE :: pc1(:,:,:), pc2(:,:,:)
    !$acc declare device_resident(pc1, pc2)
    COMPLEX(DP) :: ac
    INTEGER :: ig, ikb, jkb, ih, jh, na, nt, ipol, nhnt, offset
    !
    IF ( nhm == 0 ) RETURN""",
        """  SUBROUTINE usnldiag_nc ( ) 
    !-----------------------------------------------------------------------
    ! QE_GPU_ACCEL_USNLDIAG
    USE qe_gpu_accel_mod, ONLY : qe_tiled_vkb_active, qe_vkb_sp
    USE qe_gpu_wrappers,  ONLY : qe_call_usnldiag_sp_nc
    !
    COMPLEX(DP), ALLOCATABLE :: pc1(:,:,:), pc2(:,:,:)
    !$acc declare device_resident(pc1, pc2)
    COMPLEX(DP) :: ac
    INTEGER :: ig, ikb, jkb, ih, jh, na, nt, ipol, nhnt, offset
    !
    IF ( nhm == 0 ) RETURN
    IF ( qe_tiled_vkb_active ) THEN
       CALL qe_call_usnldiag_sp_nc( npw, npwx, nhm, nat, ntyp, ityp, nh, qe_vkb_sp, deeq_nc, h_diag )
       RETURN
    END IF""",
    )

    # 10. PW/src/vloc_psi_acc.f90: batched native 3D cuFFT + fused spin potential + optional early FP32
    vloc = qe_root / "PW" / "src" / "vloc_psi_acc.f90"
    patch_once(
        vloc,
        "QE_GPU_ACCEL_VLOC_USE",
        """  USE noncollin_module,    ONLY : npol, domag
  USE fft_helper_subroutines""",
        """  USE noncollin_module,    ONLY : npol, domag
  USE fft_helper_subroutines
  ! QE_GPU_ACCEL_VLOC_USE
  USE gvect,               ONLY : mill
  USE qe_gpu_accel_mod,    ONLY : qe_accel_init_env, qe_accel_vloc, qe_accel_fp32_early, &
                                  qe_fp32_ethr_cut, qe_current_ethr, qe_mixed_active, qe_safe_mixed_active
  USE qe_gpu_wrappers,     ONLY : qe_call_vloc_psi_nc_gpu""",
    )
    patch_once(
        vloc,
        "QE_GPU_ACCEL_VLOC_BODY",
        """  CALL start_clock ('vloc_psi')
  !
  incr = 1
  dffts_nnr = dffts%nnr""",
        """  CALL start_clock ('vloc_psi')
  ! QE_GPU_ACCEL_VLOC_BODY
  CALL qe_accel_init_env()
  IF ( qe_accel_vloc .AND. dffts%nproc == 1 .AND. &
       dffts%nnr == dffts%nr1x * dffts%nr2x * dffts%nr3x ) THEN
     idx = MERGE(1, 0, ((qe_safe_mixed_active .OR. qe_mixed_active) .AND. dffts%nnr >= 65536) .OR. &
                       (qe_accel_fp32_early .AND. (qe_current_ethr > qe_fp32_ethr_cut)))
     CALL qe_call_vloc_psi_nc_gpu( &
          dffts%nr1, dffts%nr2, dffts%nr3, dffts%nr1x, dffts%nr2x, dffts%nr3x, &
          dffts%nnr, dfftp%nnr, lda, n, m, domag, idx, &
          igk_k(1, current_k), mill, psi, v, hpsi )
     CALL stop_clock ('vloc_psi')
     RETURN
  END IF
  !
  incr = 1
  dffts_nnr = dffts%nnr""",
    )

    # 11. PW/src/add_vuspsi_acc.f90: single fused deeq_nc kernel + persistent ps buffer
    avus = qe_root / "PW" / "src" / "add_vuspsi_acc.f90"
    patch_once(
        avus,
        "QE_GPU_ACCEL_VUSPSI",
        """     SUBROUTINE add_vuspsi_nc_acc()
       !-----------------------------------------------------------------------
       !! NOn-colinear/spinorbit case, see add_vuspsi_gamma for comments
       !
       IMPLICIT NONE
       COMPLEX(DP), ALLOCATABLE :: ps (:,:,:)
       INTEGER :: ierr
       ! counters
       INTEGER :: na, nt, ibnd
       COMPLEX(DP), ALLOCATABLE :: becp_nc(:,:,:)
       !$acc declare device_resident(ps,becp_nc)
       !
       IF ( nkb == 0 ) RETURN""",
        """     SUBROUTINE add_vuspsi_nc_acc()
       !-----------------------------------------------------------------------
       !! NOn-colinear/spinorbit case, see add_vuspsi_gamma for comments
       ! QE_GPU_ACCEL_VUSPSI
       USE qe_gpu_accel_mod, ONLY : qe_accel_init_env, qe_accel_vuspsi
       USE qe_gpu_wrappers,  ONLY : qe_call_add_vuspsi_nc_fused
       IMPLICIT NONE
       COMPLEX(DP), ALLOCATABLE :: ps (:,:,:)
       INTEGER :: ierr
       ! counters
       INTEGER :: na, nt, ibnd
       COMPLEX(DP), ALLOCATABLE :: becp_nc(:,:,:)
       !$acc declare device_resident(ps,becp_nc)
       !
       IF ( nkb == 0 ) RETURN
       CALL qe_accel_init_env()
       IF ( qe_accel_vuspsi ) THEN
          CALL qe_call_add_vuspsi_nc_fused( lda, n, m, nkb, nhm, nat, ofsbeta, ityp, nh, &
                                            vkb, deeq_nc, becp%nc, hpsi )
          RETURN
       END IF""",
    )

    # 12. PW/src/h_psi.f90: TRUE dual-stream concurrent kinetic+vloc_psi || 1D-phase-tiled nonlocal operator!
    hpsi = qe_root / "PW" / "src" / "h_psi.f90"
    patch_once(
        hpsi,
        "QE_GPU_ACCEL_HPSI_USE",
        """  USE uspp,                    ONLY: vkb, nkb""",
        """  USE uspp,                    ONLY: vkb, nkb, deeq_nc, ofsbeta
  USE uspp_param,              ONLY: nh, nhm, nsp
  USE ions_base,               ONLY: nat, ityp, tau
  USE cell_base,               ONLY: rs_alat => alat, rs_at => at, rs_bg => bg
  USE gvect,                   ONLY: eigts1, eigts2, eigts3, mill
  USE fft_base,                ONLY: dfftp
  USE wvfct,                   ONLY: current_k
  USE klist,                   ONLY: igk_k
  ! QE_GPU_ACCEL_HPSI_USE
  USE, INTRINSIC :: ISO_C_BINDING, ONLY: C_INT
  USE qe_gpu_accel_mod,        ONLY: qe_accel_init_env, qe_accel_vloc, qe_accel_dual_stream, &
                                     qe_tiled_vkb_active, qe_vkb_sp, qe_tiled_q, &
                                     qe_mixed_active, qe_mixed_mode, qe_safe_mixed_active, qe_accel_fp32_early, &
                                     qe_current_ethr, qe_fp32_ethr_cut, qe_current_dr2, qe_accel_ozaki, &
                                     qe_accel_rs_vnl, qe_rs_vnl_locked, qe_rs_vnl_dr2_cut, qe_set_rs_vnl_mode_gpu, &
                                     qe_mg_active, qe_mg_k_only, qe_mg_nr1c, qe_mg_nr2c, qe_mg_nr3c, qe_mg_nnrc, qe_mg_vrs_c
  USE qe_gpu_wrappers,         ONLY: qe_call_h_psi_nc_fused, qe_call_set_cell_gpu
  USE qe_gpu_wrappers,         ONLY: qe_call_nonlocal_tiled_nc""",
    )
    patch_once(
        hpsi,
        "QE_GPU_ACCEL_HPSI_DOMAG",
        """  USE noncollin_module,        ONLY: npol, noncolin""",
        """  USE noncollin_module,        ONLY: npol, noncolin, domag ! QE_GPU_ACCEL_HPSI_DOMAG""",
    )
    patch_once(
        hpsi,
        "QE_GPU_ACCEL_HPSI_FUSED_START",
        """  ! ... Here we set the kinetic energy (k+G)^2 psi and clean up garbage
  !
#if defined(__CUDA)""",
        """  ! QE_GPU_ACCEL_HPSI_FUSED_START: TRUE dual-stream concurrent kinetic+vloc || 1D-tiled nonlocal!
  CALL qe_accel_init_env()
  IF ( noncolin .AND. use_gpu .AND. qe_tiled_vkb_active .AND. qe_accel_vloc .AND. &
       (.NOT. gamma_only) .AND. (.NOT. real_space) .AND. (.NOT. dffts%has_task_groups) .AND. &
       (dffts%nproc == 1) .AND. (dffts%nnr == dffts%nr1x * dffts%nr2x * dffts%nr3x) ) THEN
     CALL start_clock( 'h_psi:pot' )
     IF ( qe_mg_active .AND. (.NOT. qe_mg_k_only) ) THEN
        CALL qe_set_rs_vnl_mode_gpu( 0_C_INT, 0_C_INT )
        CALL qe_call_h_psi_nc_fused( &
             qe_mg_nr1c, qe_mg_nr2c, qe_mg_nr3c, qe_mg_nr1c, qe_mg_nr2c, qe_mg_nr3c, &
             qe_mg_nnrc, qe_mg_nnrc, lda, n, m, domag, 1, 0, &
             qe_accel_dual_stream, &
             nkb, nhm, nat, nsp, dfftp%nr1, dfftp%nr2, dfftp%nr3, &
             ofsbeta, ityp, nh, qe_tiled_q, tau, &
             igk_k(1, current_k), mill, g2kin, qe_mg_vrs_c, &
             eigts1, eigts2, eigts3, qe_vkb_sp, deeq_nc, psi, hpsi )
     ELSE
        IF ( qe_accel_rs_vnl .AND. (.NOT. qe_rs_vnl_locked) .AND. nat >= 16 .AND. n >= 16000 .AND. nkb >= 256 .AND. &
             qe_current_dr2 > qe_rs_vnl_dr2_cut ) THEN
           CALL qe_call_set_cell_gpu( rs_alat, rs_at, rs_bg )
           CALL qe_set_rs_vnl_mode_gpu( 1_C_INT, MERGE(1_C_INT, 0_C_INT, qe_current_ethr > 5.0D-5) )
        ELSE
           IF ( qe_accel_rs_vnl .AND. qe_current_dr2 <= qe_rs_vnl_dr2_cut ) qe_rs_vnl_locked = .TRUE.
           CALL qe_set_rs_vnl_mode_gpu( 0_C_INT, 0_C_INT )
        END IF
        CALL qe_call_h_psi_nc_fused( &
             dffts%nr1, dffts%nr2, dffts%nr3, dffts%nr1x, dffts%nr2x, dffts%nr3x, &
             dffts%nnr, dfftp%nnr, lda, n, m, domag, &
             MERGE(1, 0, ((qe_safe_mixed_active .OR. qe_mixed_active) .AND. dffts%nnr >= 65536) .OR. &
                         (qe_accel_fp32_early .AND. dffts%nnr >= 65536 .AND. &
                          (qe_current_ethr > qe_fp32_ethr_cut) .AND. (qe_current_dr2 > 1.0D-6))), &
             MERGE(qe_mixed_mode, &
                   MERGE(5, MERGE(6, 0, qe_accel_ozaki .AND. qe_current_dr2 > 1.0D-6), &
                         qe_accel_ozaki .AND. qe_current_dr2 > 1.0D-3), &
                   qe_mixed_active), &
             qe_accel_dual_stream, &
             nkb, nhm, nat, nsp, dfftp%nr1, dfftp%nr2, dfftp%nr3, &
             ofsbeta, ityp, nh, qe_tiled_q, tau, &
             igk_k(1, current_k), mill, g2kin, vrs, &
             eigts1, eigts2, eigts3, qe_vkb_sp, deeq_nc, psi, hpsi )
     END IF
     CALL stop_clock( 'h_psi:pot' )
  ELSE
  ! ... Here we set the kinetic energy (k+G)^2 psi and clean up garbage
  !
#if defined(__CUDA)""",
    )
    patch_once(
        hpsi,
        "QE_GPU_ACCEL_HPSI_TILED",
        """  IF ( nkb > 0 .AND. .NOT. real_space) THEN
     !
     CALL start_clock( 'h_psi:calbec' )
     CALL calbec(offload_type, n, vkb, psi, becp, m )
     CALL stop_clock( 'h_psi:calbec' )
     if (use_gpu) then
       CALL add_vuspsi_acc( lda, n, m, hpsi )
     else
       CALL add_vuspsi( lda, n, m, hpsi )
     end if 
     !
  ENDIF
  !
  CALL stop_clock( 'h_psi:pot' ); !write (*,*) 'stop h_psi:pot';FLUSH(6)""",
        """  ! QE_GPU_ACCEL_HPSI_TILED
  IF ( nkb > 0 .AND. .NOT. real_space) THEN
     IF ( qe_tiled_vkb_active .AND. noncolin .AND. use_gpu ) THEN
        CALL start_clock( 'add_vuspsi' )
        CALL qe_call_nonlocal_tiled_nc( &
             lda, n, m, nkb, nhm, nat, nsp, dfftp%nr1, dfftp%nr2, dfftp%nr3, &
             ofsbeta, ityp, nh, qe_tiled_q, tau, &
             igk_k(1, current_k), mill, eigts1, eigts2, eigts3, &
             qe_vkb_sp, deeq_nc, psi, hpsi )
        CALL stop_clock( 'add_vuspsi' )
     ELSE
        CALL start_clock( 'h_psi:calbec' )
        CALL calbec(offload_type, n, vkb, psi, becp, m )
        CALL stop_clock( 'h_psi:calbec' )
        if (use_gpu) then
          CALL add_vuspsi_acc( lda, n, m, hpsi )
        else
          CALL add_vuspsi( lda, n, m, hpsi )
        end if
     END IF
  ENDIF
  !
  CALL stop_clock( 'h_psi:pot' ); !write (*,*) 'stop h_psi:pot';FLUSH(6)
  END IF ! QE_GPU_ACCEL_HPSI_FUSED_END""",
    )

    # 13. PW/src/c_bands.f90: set qe_current_ethr, use GPU evc cache, skip becp alloc in tiled mode, MG coarse-k/npw
    cb = qe_root / "PW" / "src" / "c_bands.f90"
    patch_once(
        cb,
        "QE_GPU_ACCEL_CBANDS_USE",
        """  USE device_fbuff_m,       ONLY : dev_buf""",
        """  USE device_fbuff_m,       ONLY : dev_buf
  ! QE_GPU_ACCEL_CBANDS_USE
  USE, INTRINSIC :: ISO_C_BINDING, ONLY : C_INT, C_LOC, C_PTR, C_NULL_PTR
  USE cell_base,            ONLY : tpiba2
  USE ions_base,            ONLY : nat, ityp, tau
  USE uspp,                 ONLY : okvan, deeq_nc, ofsbeta
  USE uspp_param,           ONLY : nh, nhm, nsp
  USE gvect,                ONLY : mill, eigts1, eigts2, eigts3
  USE gvecw,                ONLY : qcutz
  USE fft_base,             ONLY : dffts, dfftp
  USE scf,                  ONLY : vrs
  USE wvfct,                ONLY : btype, g2kin
  USE control_flags,        ONLY : gamma_only
  USE klist,                ONLY : wk, nelec
  USE noncollin_module,     ONLY : npol, noncolin, domag
  USE mp_pools,             ONLY : nproc_pool
  USE qe_gpu_accel_mod,     ONLY : qe_accel_init_env, qe_current_ethr, qe_update_ethr_precision, qe_scf_iter_cur, &
                                   qe_prev_iter_exact_fp64, qe_safe_mixed_active, qe_mixed_active, &
                                   qe_accel_evc_cache, qe_evc_cache_has, qe_accel_vkb_cache, qe_vkb_sp_cache_has, &
                                   qe_tiled_vkb_active, qe_accel_vloc, qe_accel_fp32_early, qe_fp32_ethr_cut, &
                                   qe_current_dr2, qe_opencore_4f_enabled, qe_accel_kstreams, &
                                   qe_accel_dual_stream, qe_accel_ozaki, qe_vkb_sp, &
                                   qe_mg_active, qe_mg_k_only, qe_mg_npw_c, qe_mg_set_spinor_npw_gpu, &
                                   qe_col_active, qe_col_nup, qe_col_ndn, qe_col_inited_k, qe_col_spin, qe_col_idx, &
                                   qe_col_mhat, qe_col_chi_up, qe_col_chi_dn, qe_col_v_up, qe_col_v_dn, &
                                   qe_col_deeq_up, qe_col_deeq_dn
  USE qe_gpu_wrappers,      ONLY : qe_call_evc_cache_get, qe_call_evc_cache_put, qe_call_mg_norm_evc, &
                                   qe_call_cbands_multistream_gpu, qe_call_col_build_v, &
                                   qe_call_col_split_evc, qe_call_col_solve_k
  USE qe_opencore_4f_mod,   ONLY : opencore_4f_get_p4f_dev""",
    )
    patch_once(
        cb,
        "QE_GPU_ACCEL_CBANDS_VAR",
        """  INTEGER :: ierr
  !
  !
  CALL start_clock( 'c_bands' ); !write (*,*) 'start c_bands' ; FLUSH(6)""",
        """  INTEGER :: ierr, cache_ok, n_act_k_ms, n_w_ms, ms_rc, ms_fp32, a_ms
  INTEGER :: col_fp32, col_ozaki, col_rc, col_n4f, n_emp_col, n_occ_up, n_occ_dn, iu_m, id_m, ib_m
  REAL(DP) :: ms_avg_iter, empty_ethr_ms, ethr_col, empty_ethr_col, col_it_k, col_sh4f
  REAL(DP), TARGET :: q_ms(3)
  REAL(DP), ALLOCATABLE :: e_up_col(:), e_dn_col(:)
  TYPE(C_PTR) :: col_p4f_ptr
  INTEGER, ALLOCATABLE :: act_ks_ms(:)
  INTEGER(C_INT), ALLOCATABLE :: fail_k_ms(:)
  LOGICAL, ALLOCATABLE :: ms_done(:)
  LOGICAL :: use_evc_gpu_cache, can_ms_cb, col_all_ok
  ! QE_GPU_ACCEL_CBANDS_VAR
  CALL start_clock( 'c_bands' ); !write (*,*) 'start c_bands' ; FLUSH(6)
  CALL qe_accel_init_env()
  CALL qe_update_ethr_precision( ethr )
  use_evc_gpu_cache = qe_accel_evc_cache .AND. use_gpu .AND. (nks > 1) .AND. (.NOT. lelfield) .AND. (.NOT. dmft)""",
    )
    patch_once(
        cb,
        "QE_GPU_ACCEL_CBANDS_MS_LAUNCH",
        """  ! ... For each k point diagonalizes the hamiltonian
  !
  k_loop: DO ik = ik_+1, nks""",
        """  ! QE_GPU_ACCEL_CBANDS_MS_LAUNCH: Wave 6 Collinear Predictor + In-process Multi-Stream K-Point Davidson!
  ALLOCATE( ms_done(MAX(1, nks)) )
  ms_done = .FALSE.
  IF ( qe_col_active .AND. ik_ == 0 ) THEN
     CALL qe_call_col_build_v( dffts%nnr, dfftp%nnr, qe_col_mhat, vrs, qe_col_v_up, qe_col_v_dn )
     ethr_col = MAX( ethr, 2.0D-5 )
     empty_ethr_col = MAX( ethr_col * 5.0_DP, 2.0D-4 )
     col_fp32 = MERGE( 1, 0, dffts%nnr >= 65536 .AND. ethr_col >= 1.5D-5 )
     IF ( .NOT. qe_accel_ozaki ) THEN
        col_ozaki = 0
     ELSE IF ( qe_current_dr2 > 1.0D-2 .AND. ethr_col > 1.0D-4 ) THEN
        col_ozaki = 1
     ELSE IF ( qe_current_dr2 > 1.0D-3 ) THEN
        col_ozaki = 2
     ELSE
        col_ozaki = 3
     END IF
     n_emp_col = MAX( 0, nbnd - NINT(nelec) )
     n_occ_up = MAX( 1, qe_col_nup - n_emp_col / 2 )
     n_occ_dn = MAX( 1, qe_col_ndn - n_emp_col / 2 )
     ALLOCATE( e_up_col(qe_col_nup), e_dn_col(qe_col_ndn) )
     col_all_ok = .TRUE.
     DO ik = 1, nks
        IF ( qe_mg_active .AND. wk(ik) <= 0.0_DP ) CYCLE
        current_k = ik
        CALL g2_kin( ik )
        IF ( nkb > 0 ) CALL init_us_2( ngk(ik), igk_k(1, ik), xk(1, ik), vkb, .TRUE. )
        cache_ok = 0
        IF ( use_evc_gpu_cache ) THEN
           IF ( qe_evc_cache_has( INT(ik, C_INT) ) == 1 ) CALL qe_call_evc_cache_get( ik, evc, cache_ok )
        END IF
        IF ( cache_ok == 0 .AND. (nks > 1 .OR. lelfield) ) THEN
           CALL get_buffer( evc, nwordwfc, iunwfc, ik )
           !$acc update device(evc)
        END IF
        IF ( .NOT. qe_col_inited_k(ik) ) THEN
           CALL qe_call_col_split_evc( npwx, ngk(ik), nbnd, qe_col_nup, qe_col_ndn, qe_col_chi_up, qe_col_chi_dn, evc )
           qe_col_inited_k(ik) = .TRUE.
        END IF
        col_n4f = 0; col_sh4f = 0.0_DP; col_p4f_ptr = C_NULL_PTR
        IF ( qe_opencore_4f_enabled ) CALL opencore_4f_get_p4f_dev( ik, ngk(ik), col_n4f, col_sh4f, col_p4f_ptr )
        CALL qe_call_col_solve_k( &
             dffts%nr1, dffts%nr2, dffts%nr3, dffts%nr1x, dffts%nr2x, dffts%nr3x, dffts%nnr, &
             npwx, ngk(ik), qe_col_nup, qe_col_ndn, n_occ_up, n_occ_dn, &
             nkb, nhm, nat, nsp, dfftp%nr1, dfftp%nr2, dfftp%nr3, &
             col_fp32, col_ozaki, .TRUE., qe_accel_dual_stream, 20, &
             ethr_col, empty_ethr_col, &
             ofsbeta, ityp, nh, xk(1, ik), tau, &
             igk_k(1, ik), mill, g2kin, qe_col_v_up, qe_col_v_dn, &
             eigts1, eigts2, eigts3, qe_vkb_sp, qe_col_deeq_up, qe_col_deeq_dn, &
             col_n4f, col_sh4f, col_p4f_ptr, evc, e_up_col, e_dn_col, col_it_k, col_rc )
        IF ( col_rc /= 0 ) THEN
           col_all_ok = .FALSE.
           EXIT
        END IF
        iu_m = 1; id_m = 1
        DO ib_m = 1, nbnd
           IF ( iu_m <= qe_col_nup .AND. (id_m > qe_col_ndn .OR. e_up_col(iu_m) <= e_dn_col(id_m)) ) THEN
              et(ib_m, ik) = e_up_col(iu_m)
              qe_col_spin(ib_m, ik) = 1_C_INT
              qe_col_idx(ib_m, ik)  = INT(iu_m, C_INT)
              iu_m = iu_m + 1
           ELSE
              et(ib_m, ik) = e_dn_col(id_m)
              qe_col_spin(ib_m, ik) = -1_C_INT
              qe_col_idx(ib_m, ik)  = INT(id_m, C_INT)
              id_m = id_m + 1
           END IF
        END DO
        avg_iter = avg_iter + col_it_k
        cache_ok = 0
        IF ( use_evc_gpu_cache ) CALL qe_call_evc_cache_put( ik, evc, cache_ok )
        IF ( cache_ok == 0 .AND. (nks > 1 .OR. lelfield) ) THEN
           !$acc update self(evc)
           CALL save_buffer( evc, nwordwfc, iunwfc, ik )
        END IF
        ms_done(ik) = .TRUE.
     END DO
     DEALLOCATE( e_up_col, e_dn_col )
     IF ( .NOT. col_all_ok ) THEN
        CALL qe_col_handoff()
        ms_done = .FALSE.
        avg_iter = 0.0_DP
     END IF
  END IF
  can_ms_cb = (.NOT. qe_col_active) .AND. (ik_ == 0) .AND. (isolve == 0) .AND. use_gpu .AND. noncolin .AND. (.NOT. gamma_only) .AND. &
              (.NOT. okvan) .AND. (.NOT. lda_plus_u) .AND. (.NOT. lelfield) .AND. (.NOT. dmft) .AND. &
              (.NOT. qe_opencore_4f_enabled) .AND. (qcutz == 0.0_DP) .AND. &
              qe_tiled_vkb_active .AND. qe_accel_vloc .AND. use_evc_gpu_cache .AND. qe_accel_vkb_cache .AND. &
              (nproc_pool == 1) .AND. (dffts%nproc == 1) .AND. (.NOT. dffts%has_task_groups) .AND. &
              (dffts%nnr == dffts%nr1x * dffts%nr2x * dffts%nr3x) .AND. &
              (.NOT. (qe_mg_active .AND. (.NOT. qe_mg_k_only))) .AND. &
              (nbnd <= 256) .AND. (nks >= 4) .AND. &
              (qe_accel_kstreams /= 0) .AND. (qe_accel_kstreams /= 1) .AND. &
              (npool == 1 .OR. qe_accel_kstreams > 1)
  IF ( can_ms_cb ) THEN
     ALLOCATE( act_ks_ms(nks), fail_k_ms(nks) )
     n_act_k_ms = 0
     DO ik = 1, nks
        IF ( (.NOT. qe_mg_active) .OR. wk(ik) > 0.0_DP ) THEN
           IF ( qe_evc_cache_has( INT(ik, C_INT) ) == 1 ) THEN
              n_act_k_ms = n_act_k_ms + 1
              act_ks_ms(n_act_k_ms) = ik
           ELSE
              can_ms_cb = .FALSE.
              EXIT
           END IF
        END IF
     END DO
     IF ( can_ms_cb .AND. n_act_k_ms >= 2 ) THEN
        ! Populate any uncached species-only vkb_sp slots once (iter 1 / fine handoff)
        IF ( nkb > 0 ) THEN
           DO a_ms = 1, n_act_k_ms
              ik = act_ks_ms(a_ms)
              q_ms(1:3) = xk(1:3, ik)
              IF ( qe_vkb_sp_cache_has( INT(ngk(ik), C_INT), C_LOC(q_ms(1)) ) == 0 ) THEN
                 CALL init_us_2( ngk(ik), igk_k(1, ik), xk(1, ik), vkb, .TRUE. )
              END IF
           END DO
        END IF
        IF ( qe_accel_kstreams > 1 ) THEN
           n_w_ms = qe_accel_kstreams
        ELSE IF ( nbnd <= 144 ) THEN
           n_w_ms = 6
        ELSE
           n_w_ms = 2
        END IF
        ms_fp32 = MERGE(1, 0, ((qe_safe_mixed_active .OR. qe_mixed_active) .AND. dffts%nnr >= 65536) .OR. &
                              (qe_accel_fp32_early .AND. dffts%nnr >= 65536 .AND. &
                               (qe_current_ethr > qe_fp32_ethr_cut) .AND. (qe_current_dr2 > 1.0D-6)))
        empty_ethr_ms = MAX( ethr * 5.0_DP, 1.0D-5 )
        CALL qe_call_cbands_multistream_gpu( &
             n_w_ms, nks, n_act_k_ms, act_ks_ms(1:n_act_k_ms), &
             dffts%nr1, dffts%nr2, dffts%nr3, dffts%nr1x, dffts%nr2x, dffts%nr3x, dffts%nnr, dfftp%nnr, &
             npwx, nbnd, nkb, nhm, nat, nsp, dfftp%nr1, dfftp%nr2, dfftp%nr3, &
             domag, ms_fp32, qe_prev_iter_exact_fp64, 20, &
             ethr, empty_ethr_ms, tpiba2, &
             ngk, xk, btype, ofsbeta, ityp, nh, tau, &
             igk_k, mill, g, vrs, eigts1, eigts2, eigts3, deeq_nc, &
             et, fail_k_ms(1:n_act_k_ms), ms_avg_iter, ms_rc )
        IF ( ms_rc == 0 ) THEN
           avg_iter = avg_iter + ms_avg_iter
           DO a_ms = 1, n_act_k_ms
              IF ( fail_k_ms(a_ms) == 0_C_INT ) ms_done(act_ks_ms(a_ms)) = .TRUE.
           END DO
        END IF
     END IF
     DEALLOCATE( act_ks_ms, fail_k_ms )
  END IF
  !
  ! ... For each k point diagonalizes the hamiltonian
  !
  k_loop: DO ik = ik_+1, nks
     IF ( ms_done(ik) ) CYCLE k_loop""",
    )
    patch_once(
        cb,
        "QE_GPU_ACCEL_CBANDS_MS_FREE",
        """  ENDDO k_loop
  !
  CALL mp_sum( avg_iter, inter_pool_comm )
  avg_iter = avg_iter / nkstot
  !
  WRITE( stdout, &
       '( 5X,"ethr = ",1PE9.2,",  avg # of iterations =",0PF5.1 )' ) &
       ethr, avg_iter
  !
  CALL stop_clock( 'c_bands' )""",
        """  ENDDO k_loop
  ! QE_GPU_ACCEL_CBANDS_MS_FREE
  IF ( ALLOCATED(ms_done) ) DEALLOCATE( ms_done )
  !
  CALL mp_sum( avg_iter, inter_pool_comm )
  avg_iter = avg_iter / nkstot
  !
  WRITE( stdout, &
       '( 5X,"ethr = ",1PE9.2,",  avg # of iterations =",0PF5.1 )' ) &
       ethr, avg_iter
  !
  CALL stop_clock( 'c_bands' )""",
    )
    patch_once(
        cb,
        "QE_GPU_ACCEL_CBANDS_CACHE",
        """     IF (lda_plus_u .AND. lda_plus_u_kind.EQ.2) CALL phase_factor(ik)
     !
     IF ( lsda ) current_spin = isk(ik)
     !
     CALL g2_kin( ik )
     !
     ! ... More stuff needed by the hamiltonian: nonlocal projectors
     !
     IF ( nkb > 0 ) CALL init_us_2( ngk(ik), igk_k(1,ik), xk(1,ik), vkb, .true. )
     !
     ! ... read in wavefunctions from the previous iteration
     !
     IF ( nks > 1 .OR. lelfield ) THEN
          CALL get_buffer ( evc, nwordwfc, iunwfc, ik )
          !$acc update device(evc)
     END IF
     !
     ! ... Needed for DFT+Hubbard
     !
     IF ( nks > 1 .AND. lda_plus_u .AND. (Hubbard_projectors.NE.'pseudo') ) THEN
        CALL get_buffer ( wfcU, nwordwfcU, iunhub, ik )
        !$acc update device(wfcU)
     END IF
     !
     ! ... diagonalization of bands for k-point ik
     ! ... (skip only in charge self-consistent DFT+DMFT calculations)
     !
     IF (.NOT. ( dmft .AND. .NOT. dmft_updated ) ) THEN
        call diag_bands ( iter, ik, avg_iter )
        !sync evc here to allow later use of converged wavefunction on host
        !$acc update self(evc)
     END IF
     !
     ! ... save wave-functions to be used as input for the
     ! ... iterative diagonalization of the next scf iteration
     ! ... and for rho calculation
     !
     IF ( nks > 1 .OR. lelfield ) CALL save_buffer ( evc, nwordwfc, iunwfc, ik )""",
        """     ! QE_GPU_ACCEL_CBANDS_CACHE: GPU-resident HBM3 evc cache + MG coarse k-skip & npw_c prefix!
     IF ( (.NOT. qe_mg_active) .OR. wk(ik) > 0.0_DP ) THEN
     IF (lda_plus_u .AND. lda_plus_u_kind.EQ.2) CALL phase_factor(ik)
     !
     IF ( lsda ) current_spin = isk(ik)
     !
     CALL g2_kin( ik )
     !
     IF ( nkb > 0 ) CALL init_us_2( ngk(ik), igk_k(1,ik), xk(1,ik), vkb, .true. )
     !
     cache_ok = 0
     IF ( use_evc_gpu_cache ) THEN
        IF ( qe_evc_cache_has( INT(ik, C_INT) ) == 1 ) THEN
           CALL qe_call_evc_cache_get( ik, evc, cache_ok )
        END IF
     END IF
     IF ( cache_ok == 0 .AND. (nks > 1 .OR. lelfield) ) THEN
          CALL get_buffer ( evc, nwordwfc, iunwfc, ik )
          !$acc update device(evc)
     END IF
     !
     ! ... Needed for DFT+Hubbard
     !
     IF ( nks > 1 .AND. lda_plus_u .AND. (Hubbard_projectors.NE.'pseudo') ) THEN
        CALL get_buffer ( wfcU, nwordwfcU, iunhub, ik )
        !$acc update device(wfcU)
     END IF
     !
     IF (.NOT. ( dmft .AND. .NOT. dmft_updated ) ) THEN
        IF ( qe_mg_active .AND. (.NOT. qe_mg_k_only) ) THEN
           IF ( iter == 1 ) CALL qe_call_mg_norm_evc( npwx, qe_mg_npw_c(ik), nbnd, npol, evc )
           CALL qe_mg_set_spinor_npw_gpu( INT(qe_mg_npw_c(ik), C_INT), INT(npwx, C_INT) )
        END IF
        qe_scf_iter_cur = iter
        call diag_bands ( iter, ik, avg_iter )
        qe_scf_iter_cur = 0
        IF ( qe_mg_active .AND. (.NOT. qe_mg_k_only) ) CALL qe_mg_set_spinor_npw_gpu( 0_C_INT, 0_C_INT )
        cache_ok = 0
        IF ( use_evc_gpu_cache ) CALL qe_call_evc_cache_put( ik, evc, cache_ok )
        IF ( cache_ok == 0 ) THEN
           !$acc update self(evc)
           IF ( nks > 1 .OR. lelfield ) CALL save_buffer ( evc, nwordwfc, iunwfc, ik )
        END IF
     ELSE
        IF ( nks > 1 .OR. lelfield ) CALL save_buffer ( evc, nwordwfc, iunwfc, ik )
     END IF
     END IF""",
    )
    patch_once(
        cb,
        "QE_GPU_ACCEL_CBANDS_NOBARRIER",
        """     IF (ik <= nkdum) THEN
        IF (check_stop_now()) THEN
           CALL save_in_cbands( ik, ethr, avg_iter, et )
           RETURN
        ENDIF
     ENDIF""",
        """     ! QE_GPU_ACCEL_CBANDS_NOBARRIER: check_stop_now() does a global MPI_Bcast! Run once at end of k_loop (ik==nkdum) instead of lock-stepping every k-point across pools!
     IF (ik == nkdum) THEN
        IF (check_stop_now()) THEN
           CALL save_in_cbands( ik, ethr, avg_iter, et )
           RETURN
        ENDIF
     ENDIF""",
    )
    patch_once(
        cb,
        "QE_GPU_ACCEL_DIAGBANDS_BEC",
        """  USE diag_direct,          ONLY : diag_direct_run_k""",
        """  USE diag_direct,          ONLY : diag_direct_run_k
  ! QE_GPU_ACCEL_DIAGBANDS_BEC
  USE qe_gpu_accel_mod,     ONLY : qe_tiled_vkb_active, qe_safe_ethr_locked, qe_safe_mixed_active, &
                                   qe_fp64_locked, qe_mixed_active, qe_prev_iter_exact_fp64, &
                                   qe_mg_active, qe_mg_k_only, qe_mg_npw_c""",
    )
    patch_once(
        cb,
        "QE_GPU_ACCEL_DIAGBANDS_FP64_FALLBACK",
        """          ! ... exit condition
          !
          IF ( test_exit_cond() ) EXIT david_loop
          !
       ENDDO david_loop""",
        """          ! ... exit condition
          !
          IF ( test_exit_cond() ) EXIT david_loop
          ! QE_GPU_ACCEL_DIAGBANDS_FP64_FALLBACK: self-healing exact FP64 retry on ill-conditioned spectra
          IF ( qe_safe_mixed_active .OR. qe_mixed_active ) THEN
             qe_safe_ethr_locked = .TRUE.
             qe_safe_mixed_active = .FALSE.
             qe_fp64_locked = .TRUE.
             qe_mixed_active = .FALSE.
             qe_prev_iter_exact_fp64 = .FALSE.
          END IF
          !
       ENDDO david_loop""",
    )
    patch_once(
        cb,
        "QE_GPU_ACCEL_DIAGBANDS_SKIPBEC",
        """  CALL allocate_bec_type_acc( nkb, nbnd, becp, intra_bgrp_comm )
  !
  npw = ngk(ik)
  IF ( gamma_only ) THEN
     !
     CALL diag_bands_gamma()
     !
  ELSE
     !
     CALL diag_bands_k()
     !
  ENDIF
  !
  ! ... deallocate work space
  !
  CALL deallocate_bec_type_acc( becp )""",
        """  ! QE_GPU_ACCEL_DIAGBANDS_SKIPBEC: tiled nonlocal mode doesn't need dense becp
  IF ( .NOT. qe_tiled_vkb_active ) CALL allocate_bec_type_acc( nkb, nbnd, becp, intra_bgrp_comm )
  !
  npw = MERGE( qe_mg_npw_c(ik), ngk(ik), qe_mg_active .AND. (.NOT. qe_mg_k_only) )
  IF ( gamma_only ) THEN
     !
     CALL diag_bands_gamma()
     !
  ELSE
     !
     CALL diag_bands_k()
     !
  ENDIF
  !
  ! ... deallocate work space
  !
  IF ( .NOT. qe_tiled_vkb_active ) CALL deallocate_bec_type_acc( becp )""",
    )

    # 14. PW/src/sum_band.f90: batched 3D cuFFT + GPU evc cache + skip dead init_us_2 + MG coarse density + prolongate
    sb = qe_root / "PW" / "src" / "sum_band.f90"
    patch_once(
        sb,
        "QE_GPU_ACCEL_SUMBAND_USE",
        """  USE gvect,                ONLY : ngm, g""",
        """  USE gvect,                ONLY : ngm, g, mill
  ! QE_GPU_ACCEL_SUMBAND_USE
  USE, INTRINSIC :: ISO_C_BINDING, ONLY : C_INT, C_LOC
  USE ions_base,            ONLY : blt_nat => nat
  USE mp_pools,             ONLY : npool, blt_inter_pool => inter_pool_comm
  USE mp,                   ONLY : blt_mp_sum => mp_sum
  USE klist,                ONLY : blt_wk => wk, blt_lgauss => lgauss, blt_degauss => degauss
  USE ener,                 ONLY : blt_ef => ef
  USE wvfct,                ONLY : blt_et => et
  USE control_flags,        ONLY : use_gpu
  USE qe_gpu_accel_mod,     ONLY : qe_accel_init_env, qe_accel_sumband, qe_accel_evc_cache, &
                                   qe_evc_cache_has, qe_safe_sb_active, qe_accel_kstreams, &
                                   qe_accel_stoner_mix, qe_blt_ldos_reset_gpu, qe_blt_ldos_finalize_gpu, &
                                   qe_blt_ldos_sync_pool_gpu, &
                                   qe_mg_active, qe_mg_k_only, qe_mg_nr1c, qe_mg_nr2c, qe_mg_nr3c, qe_mg_nnrc, &
                                   qe_mg_npw_c, qe_mg_rho_c, &
                                   qe_col_active, qe_col_nup, qe_col_ndn, qe_col_spin, qe_col_idx, &
                                   qe_col_mhat, qe_col_rho_up, qe_col_rho_dn
  USE qe_gpu_wrappers,      ONLY : qe_call_sum_band_nc_mixed_gpu, qe_call_sum_band_nc_ldos_gpu, qe_call_evc_cache_get, &
                                   qe_call_mg_prolongate_rho, qe_call_sum_band_multistream_gpu, &
                                   qe_call_sum_band_multistream_ldos_gpu, &
                                   qe_call_sum_band_col, qe_call_col_combine_rho""",
    )
    patch_once(
        sb,
        "QE_GPU_ACCEL_SUMBAND_MG_ZERO",
        """  !$acc kernels
  rho%of_r(:,:) = 0.0_DP
  !$acc end kernels""",
        """  !$acc kernels
  rho%of_r(:,:) = 0.0_DP
  !$acc end kernels
  ! QE_GPU_ACCEL_SUMBAND_MG_ZERO
  IF ( qe_mg_active .AND. (.NOT. qe_mg_k_only) ) THEN
     !$acc kernels present(qe_mg_rho_c)
     qe_mg_rho_c(:,:) = 0.0_DP
     !$acc end kernels
  END IF""",
    )
    patch_once(
        sb,
        "QE_GPU_ACCEL_SUMBAND_MG_PROL",
        """  CALL stop_clock( 'sum_band:loop' )
  !
  !$acc exit data delete(psic)""",
        """  CALL stop_clock( 'sum_band:loop' )
  ! QE_GPU_ACCEL_SUMBAND_MG_PROL: exact zero-padded 3D FFT prolongation of coarse density onto dffts!
  IF ( qe_mg_active .AND. (.NOT. qe_mg_k_only) ) THEN
     CALL qe_call_mg_prolongate_rho( &
          qe_mg_nr1c, qe_mg_nr2c, qe_mg_nr3c, qe_mg_nnrc, &
          dffts%nr1, dffts%nr2, dffts%nr3, dffts%nr1x, dffts%nr2x, dffts%nr3x, &
          dfftp%nnr, domag, qe_mg_rho_c, rho%of_r )
  END IF
  !
  !$acc exit data delete(psic)""",
    )
    patch_once(
        sb,
        "QE_GPU_ACCEL_SUMBAND_BODY",
        """       INTEGER :: i, j, group_size, hm_vec(3)
       REAL(DP) :: kplusgi""",
        """       ! QE_GPU_ACCEL_SUMBAND_BODY
       INTEGER :: i, j, group_size, hm_vec(3), sb_cache_ok, sb_ms_rc, n_act_sb, n_w_sb, ib_c, ik_l, ib_l
       INTEGER, ALLOCATABLE :: act_ks_sb(:)
       REAL(DP), ALLOCATABLE :: wg_up_col(:), wg_dn_col(:), w_ldos_all(:,:)
       REAL(DP), ALLOCATABLE, TARGET :: ldos_h(:,:)
       LOGICAL :: use_fast_sb_nc, sb_ms_done, do_blt_ldos
       REAL(DP) :: kplusgi, x_l, f_l, inv_sig_l""",
    )
    patch_once(
        sb,
        "QE_GPU_ACCEL_SUMBAND_LOOP",
        """       k_loop: DO ik = 1, nks
          !
          IF ( lsda ) current_spin = isk(ik)
          npw = ngk (ik)
          !
          CALL start_clock( 'sum_band:buffer' )
          IF ( nks > 1 ) THEN
             CALL get_buffer( evc, nwordwfc, iunwfc, ik )
          ENDIF
          !$acc update device(evc)
          CALL stop_clock( 'sum_band:buffer' )
          !
          CALL start_clock( 'sum_band:init_us_2' )
          !
          IF ( nkb > 0 ) CALL init_us_2( npw, igk_k(1,ik), xk(1,ik), vkb, .TRUE. )
          !
          CALL stop_clock( 'sum_band:init_us_2' )""",
        """       ! QE_GPU_ACCEL_SUMBAND_LOOP: Multi-stream sum_band on -np 1 + GPU evc cache + FREE BLT LDOS(r) accumulation!
       CALL qe_accel_init_env()
       sb_ms_done = .FALSE.
       do_blt_ldos = .FALSE.
       use_fast_sb_nc = noncolin .AND. qe_accel_sumband .AND. use_gpu .AND. &
                        (.NOT. sic) .AND. (.NOT. (xclib_dft_is('meta') .OR. lxdm)) .AND. &
                        (dffts%nproc == 1) .AND. (dffts%nnr == dffts%nr1x * dffts%nr2x * dffts%nr3x)
       IF ( use_fast_sb_nc .AND. domag .AND. &
            (qe_accel_stoner_mix == 1 .OR. (qe_accel_stoner_mix < 0 .AND. blt_nat >= 24)) .AND. blt_lgauss .AND. &
            (blt_degauss > 1.0E-8_DP) .AND. (.NOT. qe_col_active) .AND. &
            (.NOT. (qe_mg_active .AND. (.NOT. qe_mg_k_only))) ) THEN
          do_blt_ldos = .TRUE.
          ALLOCATE( w_ldos_all(nbnd, MAX(nks, 1)) )
          w_ldos_all = 0.0_DP
          inv_sig_l = 1.0_DP / blt_degauss
          DO ik_l = 1, nks
             IF ( blt_wk(ik_l) <= 0.0_DP ) CYCLE
             DO ib_l = 1, nbnd
                x_l = (blt_et(ib_l, ik_l) - blt_ef) * inv_sig_l
                IF ( ABS(x_l) < 35.0_DP ) THEN
                   f_l = 1.0_DP / (1.0_DP + EXP(x_l))
                   w_ldos_all(ib_l, ik_l) = blt_wk(ik_l) * f_l * (1.0_DP - f_l) * inv_sig_l
                END IF
             END DO
          END DO
          CALL qe_blt_ldos_reset_gpu( INT(dffts%nnr, C_INT), 1_C_INT )
       ELSE
          CALL qe_blt_ldos_reset_gpu( 0_C_INT, 0_C_INT )
       END IF
       IF ( qe_col_active .AND. use_fast_sb_nc ) THEN
          !$acc kernels present(qe_col_rho_up, qe_col_rho_dn)
          qe_col_rho_up(:) = 0.0_DP
          qe_col_rho_dn(:) = 0.0_DP
          !$acc end kernels
          ALLOCATE( wg_up_col(qe_col_nup), wg_dn_col(qe_col_ndn) )
          DO ik = 1, nks
             IF ( qe_mg_active .AND. wk(ik) <= 0.0_DP ) CYCLE
             wg_up_col = 0.0_DP
             wg_dn_col = 0.0_DP
             DO ib_c = ibnd_start, ibnd_end
                IF ( qe_col_spin(ib_c, ik) > 0 ) THEN
                   wg_up_col(qe_col_idx(ib_c, ik)) = wg(ib_c, ik)
                ELSE
                   wg_dn_col(qe_col_idx(ib_c, ik)) = wg(ib_c, ik)
                END IF
             END DO
             sb_cache_ok = 0
             IF ( qe_accel_evc_cache .AND. use_gpu .AND. nks > 1 .AND. (.NOT. dmft) ) THEN
                IF ( qe_evc_cache_has( INT(ik, C_INT) ) == 1 ) CALL qe_call_evc_cache_get( ik, evc, sb_cache_ok )
             END IF
             IF ( sb_cache_ok == 0 .AND. nks > 1 ) THEN
                CALL get_buffer( evc, nwordwfc, iunwfc, ik )
                !$acc update device(evc)
             END IF
             CALL qe_call_sum_band_col( &
                  dffts%nr1, dffts%nr2, dffts%nr3, dffts%nr1x, dffts%nr2x, dffts%nr3x, dffts%nnr, &
                  npwx, ngk(ik), qe_col_nup, qe_col_ndn, MERGE(1, 0, dffts%nnr >= 65536), omega, &
                  igk_k(1, ik), mill, wg_up_col, wg_dn_col, evc, qe_col_rho_up, qe_col_rho_dn )
          END DO
          CALL qe_call_col_combine_rho( dffts%nnr, dfftp%nnr, qe_col_mhat, qe_col_rho_up, qe_col_rho_dn, rho%of_r )
          DEALLOCATE( wg_up_col, wg_dn_col )
          sb_ms_done = .TRUE.
       END IF
       IF ( (.NOT. sb_ms_done) .AND. use_fast_sb_nc .AND. (.NOT. okvan) .AND. (.NOT. dmft) .AND. qe_accel_evc_cache .AND. &
            (nks >= 4) .AND. (nbnd <= 256) .AND. (.NOT. (qe_mg_active .AND. (.NOT. qe_mg_k_only))) .AND. &
            (qe_accel_kstreams /= 0) .AND. (qe_accel_kstreams /= 1) .AND. &
            (npool == 1 .OR. qe_accel_kstreams > 1) ) THEN
          ALLOCATE( act_ks_sb(nks) )
          n_act_sb = 0
          DO ik = 1, nks
             IF ( (.NOT. qe_mg_active) .OR. wk(ik) > 0.0_DP ) THEN
                IF ( qe_evc_cache_has( INT(ik, C_INT) ) == 1 ) THEN
                   n_act_sb = n_act_sb + 1
                   act_ks_sb(n_act_sb) = ik
                ELSE
                   n_act_sb = -1
                   EXIT
                END IF
             END IF
          END DO
          IF ( n_act_sb >= 2 ) THEN
             n_w_sb = MERGE( qe_accel_kstreams, MERGE(6, 2, nbnd <= 144), qe_accel_kstreams > 1 )
             IF ( do_blt_ldos ) THEN
                CALL qe_call_sum_band_multistream_ldos_gpu( &
                     n_w_sb, nks, n_act_sb, act_ks_sb(1:n_act_sb), &
                     dffts%nr1, dffts%nr2, dffts%nr3, dffts%nr1x, dffts%nr2x, dffts%nr3x, dffts%nnr, dfftp%nnr, &
                     npwx, nbnd, ibnd_start, ibnd_end, domag, &
                     MERGE(1, 0, qe_safe_sb_active .AND. dffts%nnr >= 65536), omega, &
                     ngk, wg, w_ldos_all, igk_k, mill, rho%of_r, sb_ms_rc )
             ELSE
                CALL qe_call_sum_band_multistream_gpu( &
                     n_w_sb, nks, n_act_sb, act_ks_sb(1:n_act_sb), &
                     dffts%nr1, dffts%nr2, dffts%nr3, dffts%nr1x, dffts%nr2x, dffts%nr3x, dffts%nnr, dfftp%nnr, &
                     npwx, nbnd, ibnd_start, ibnd_end, domag, &
                     MERGE(1, 0, qe_safe_sb_active .AND. dffts%nnr >= 65536), omega, &
                     ngk, wg, igk_k, mill, rho%of_r, sb_ms_rc )
             END IF
             IF ( sb_ms_rc == 0 ) sb_ms_done = .TRUE.
          END IF
          DEALLOCATE( act_ks_sb )
       END IF
       k_loop: DO ik = 1, nks
          !
          IF ( sb_ms_done ) EXIT k_loop
          IF ( qe_mg_active .AND. wk(ik) <= 0.0_DP ) CYCLE k_loop
          IF ( lsda ) current_spin = isk(ik)
          npw = MERGE( qe_mg_npw_c(ik), ngk(ik), qe_mg_active .AND. (.NOT. qe_mg_k_only) )
          !
          CALL start_clock( 'sum_band:buffer' )
          sb_cache_ok = 0
          IF ( qe_accel_evc_cache .AND. use_gpu .AND. nks > 1 .AND. (.NOT. dmft) ) THEN
             IF ( qe_evc_cache_has( INT(ik, C_INT) ) == 1 ) THEN
                CALL qe_call_evc_cache_get( ik, evc, sb_cache_ok )
             END IF
          END IF
          IF ( sb_cache_ok == 0 ) THEN
             IF ( nks > 1 ) THEN
                CALL get_buffer( evc, nwordwfc, iunwfc, ik )
             ENDIF
             !$acc update device(evc)
          END IF
          CALL stop_clock( 'sum_band:buffer' )
          !
          CALL start_clock( 'sum_band:init_us_2' )
          ! Only ultrasoft/PAW sum_bec uses vkb inside sum_band_k!
          IF ( nkb > 0 .AND. okvan ) CALL init_us_2( npw, igk_k(1,ik), xk(1,ik), vkb, .TRUE. )
          !
          CALL stop_clock( 'sum_band:init_us_2' )""",
    )
    patch_once(
        sb,
        "QE_GPU_ACCEL_SUMBAND_FASTNC",
        """          DO ibnd = ibnd_start, ibnd_end, incr
             !
             w1 = wg(ibnd,ik) / omega
             !
             IF (noncolin) THEN
                !
                ! ... Noncollinear case without task groups""",
        """          ! QE_GPU_ACCEL_SUMBAND_FASTNC
          use_fast_sb_nc = noncolin .AND. qe_accel_sumband .AND. use_gpu .AND. &
                           (.NOT. sic) .AND. (.NOT. (xclib_dft_is('meta') .OR. lxdm)) .AND. &
                           (dffts%nproc == 1) .AND. (dffts%nnr == dffts%nr1x * dffts%nr2x * dffts%nr3x)
          IF ( use_fast_sb_nc ) THEN
             IF ( qe_mg_active .AND. (.NOT. qe_mg_k_only) ) THEN
                CALL qe_call_sum_band_nc_mixed_gpu( &
                     qe_mg_nr1c, qe_mg_nr2c, qe_mg_nr3c, qe_mg_nr1c, qe_mg_nr2c, qe_mg_nr3c, &
                     qe_mg_nnrc, qe_mg_nnrc, npwx, npw, ibnd_start, ibnd_end, &
                     domag, omega, igk_k(1, ik), mill, wg(1, ik), evc, qe_mg_rho_c, 1 )
             ELSE IF ( do_blt_ldos ) THEN
                CALL qe_call_sum_band_nc_ldos_gpu( &
                     dffts%nr1, dffts%nr2, dffts%nr3, dffts%nr1x, dffts%nr2x, dffts%nr3x, &
                     dffts%nnr, dfftp%nnr, npwx, npw, ibnd_start, ibnd_end, &
                     domag, omega, igk_k(1, ik), mill, wg(1, ik), w_ldos_all(1, ik), evc, rho%of_r, &
                     MERGE(1, 0, qe_safe_sb_active .AND. dffts%nnr >= 65536) )
             ELSE
                CALL qe_call_sum_band_nc_mixed_gpu( &
                     dffts%nr1, dffts%nr2, dffts%nr3, dffts%nr1x, dffts%nr2x, dffts%nr3x, &
                     dffts%nnr, dfftp%nnr, npwx, npw, ibnd_start, ibnd_end, &
                     domag, omega, igk_k(1, ik), mill, wg(1, ik), evc, rho%of_r, &
                     MERGE(1, 0, qe_safe_sb_active .AND. dffts%nnr >= 65536) )
             END IF
          ELSE
          DO ibnd = ibnd_start, ibnd_end, incr
             !
             w1 = wg(ibnd,ik) / omega
             !
             IF (noncolin) THEN
                !
                ! ... Noncollinear case without task groups""",
    )
    patch_once(
        sb,
        "QE_GPU_ACCEL_SUMBAND_ENDFASTNC",
        """                      CALL get_rho_k( rho%kin_r(:,current_spin), dffts%nnr, w1, psicd )
                   ENDDO
                   !$acc end data
                ENDIF
                !
             ENDIF
             !
          ENDDO
          !
          ! ... If we have a US pseudopotential we compute here the becsum term""",
        """                      CALL get_rho_k( rho%kin_r(:,current_spin), dffts%nnr, w1, psicd )
                   ENDDO
                   !$acc end data
                ENDIF
                !
             ENDIF
             !
          ENDDO
          END IF ! QE_GPU_ACCEL_SUMBAND_ENDFASTNC
          !
          ! ... If we have a US pseudopotential we compute here the becsum term""",
    )
    patch_once(
        sb,
        "QE_GPU_ACCEL_SUMBAND_BLT_FINALIZE",
        """       END DO k_loop
       !
       !$acc end data""",
        """       END DO k_loop
       ! QE_GPU_ACCEL_SUMBAND_BLT_FINALIZE: finalize smooth GPU LDOS(r, 1:4) for BLT mixer
       IF ( do_blt_ldos ) THEN
          IF ( npool > 1 ) THEN
             ALLOCATE( ldos_h(dffts%nnr, 4) )
             CALL qe_blt_ldos_sync_pool_gpu( INT(dffts%nnr, C_INT), 1_C_INT, C_LOC(ldos_h(1,1)), 0_C_INT )
             CALL blt_mp_sum( ldos_h, blt_inter_pool )
             CALL qe_blt_ldos_sync_pool_gpu( INT(dffts%nnr, C_INT), 1_C_INT, C_LOC(ldos_h(1,1)), 1_C_INT )
             DEALLOCATE( ldos_h )
          ELSE
             CALL qe_blt_ldos_finalize_gpu( INT(dffts%nnr, C_INT) )
          END IF
          DEALLOCATE( w_ldos_all )
       END IF
       !
       !$acc end data""",
    )

    # 15. PW/src/electrons.f90: MG continuation SCF + mixed-precision dr2 latch + flush GPU evc cache
    el = qe_root / "PW" / "src" / "electrons.f90"
    patch_once(
        el,
        "QE_GPU_ACCEL_ELECTRONS_LFORCE",
        """  USE mix,                  ONLY : open_mix_file, close_mix_file, mix_rho""",
        """  USE mix,                  ONLY : open_mix_file, close_mix_file, mix_rho
  USE fft_base,             ONLY : dffts
  USE control_flags,        ONLY : lforce, tstress ! QE_GPU_ACCEL_ELECTRONS_LFORCE
  USE qe_gpu_accel_mod,     ONLY : qe_update_scf_precision, qe_fp64_locked, qe_mixed_active, &
                                   qe_prev_iter_exact_fp64, &
                                   qe_safe_fp64_locked, qe_safe_ethr_locked, qe_safe_mixed_active, qe_safe_sb_active, &
                                   qe_mg_active, qe_mg_k_only, qe_mg_keep_jac, qe_mg_nr1c, qe_mg_nr2c, qe_mg_nr3c, &
                                   qe_mg_nnrc, qe_mg_vrs_c, qe_mg_dr2_cut, qe_mg_maxit, qe_mg_handoff_ethr, &
                                   qe_mg_fine_start, qe_mg_coarse_iters, qe_mix_rho_reset_gpu, qe_mix_rho_handoff_gpu, &
                                   qe_col_active, qe_col_dr2_cut, qe_col_maxit, qe_col_handoff_ethr, &
                                   qe_col_fine_start, qe_col_iters
  USE qe_gpu_wrappers,      ONLY : qe_call_mg_downsample_v""",
    )
    patch_once(
        el,
        "QE_GPU_ACCEL_ELECTRONS_MG_VARS",
        """  LOGICAL :: first, exst
  !! auxiliary variables for calculating and storing temporary copies of""",
        """  LOGICAL :: first, exst
  !! auxiliary variables for calculating and storing temporary copies of
  INTEGER :: iter_mix_loc ! QE_GPU_ACCEL_ELECTRONS_MG_VARS
  LOGICAL :: qe_mg_handoff_now, qe_col_handoff_now, qe_col_headroom_hit""",
    )
    patch_once(
        el,
        "QE_GPU_ACCEL_ELECTRONS_MG_INIT",
        """  CALL open_mix_file( iunmix, 'mix', exst )
  !
  !%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
  !%%%%%%%%%%%%%%%%%%%%          iterate !          %%%%%%%%%%%%%%%%%%%%%
  !%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
  !
  DO idum = 1, niter""",
        """  CALL open_mix_file( iunmix, 'mix', exst )
  ! QE_GPU_ACCEL_ELECTRONS_MG_INIT
  CALL qe_mg_init_coarse()
  qe_col_active = .FALSE.
  qe_col_iters = 0
  qe_col_fine_start = 1
  qe_mg_handoff_now = .FALSE.
  qe_col_handoff_now = .FALSE.
  !
  !%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
  !%%%%%%%%%%%%%%%%%%%%          iterate !          %%%%%%%%%%%%%%%%%%%%%
  !%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
  !
  DO idum = 1, niter""",
    )
    patch_once(
        el,
        "QE_GPU_ACCEL_ELECTRONS_MG_ETHR",
        """        ethr = MAX( ethr, 1.D-13 )
        !
     ENDIF
     !
     first = ( iter == 1 )""",
        """        ethr = MAX( ethr, 1.D-13 )
        !
     ENDIF
     ! QE_GPU_ACCEL_ELECTRONS_MG_ETHR: lift ethr cleanly on fine iter 1 after coarse->fine or col->SOC handoff!
     IF ( (.NOT. qe_mg_active) .AND. (qe_mg_fine_start > 1) .AND. (iter == qe_mg_fine_start) ) THEN
        ethr = MAX( ethr, qe_mg_handoff_ethr )
     END IF
     IF ( (.NOT. qe_col_active) .AND. (qe_col_fine_start > 1) .AND. (iter == qe_col_fine_start) ) THEN
        ethr = MAX( ethr, qe_col_handoff_ethr )
     END IF
     !
     first = ( iter == 1 )""",
    )
    patch_once(
        el,
        "QE_GPU_ACCEL_ELECTRONS_MIXED",
        """        IF ( lelfield ) THEN
           CALL c_bands_efield( iter )
        ELSE
           CALL c_bands( iter )
        ENDIF""",
        """        ! QE_GPU_ACCEL_ELECTRONS_MIXED: MG potential downsample + Wave 4C precision latch + orthonormal FP64 tracking!
        IF ( qe_mg_active .AND. (.NOT. qe_mg_k_only) ) THEN
           CALL qe_call_mg_downsample_v( &
                dffts%nr1, dffts%nr2, dffts%nr3, dffts%nr1x, dffts%nr2x, dffts%nr3x, dfftp%nnr, &
                qe_mg_nr1c, qe_mg_nr2c, qe_mg_nr3c, qe_mg_nnrc, domag, vrs, qe_mg_vrs_c )
        END IF
        CALL qe_update_scf_precision( MERGE(1, iter - MAX(qe_mg_fine_start, qe_col_fine_start) + 1, qe_mg_active .OR. qe_col_active), dr2, tr2 )
        IF ( lelfield ) THEN
           CALL c_bands_efield( iter )
        ELSE
           CALL c_bands( iter )
        ENDIF
        qe_prev_iter_exact_fp64 = (.NOT. qe_mg_active) .AND. (.NOT. qe_col_active) .AND. (.NOT. qe_safe_mixed_active) .AND. (.NOT. qe_mixed_active)""",
    )
    patch_once(
        el,
        "QE_GPU_ACCEL_ELECTRONS_MG_MIX",
        """        IF ( my_pool_id == root_pool ) THEN
            CALL mix_rho( rho, rhoin, &
                mixing_beta, dr2, tr2_min, iter, nmix, iunmix, conv_elec )
        END IF""",
        """        ! QE_GPU_ACCEL_ELECTRONS_MG_MIX: keep iter continuous when transferring Quasi-Newton Jacobian!
        IF ( qe_mg_keep_jac .OR. qe_mg_active ) THEN
           iter_mix_loc = iter
        ELSE
           iter_mix_loc = iter - qe_mg_fine_start + 1
        END IF
        IF ( my_pool_id == root_pool ) THEN
            CALL mix_rho( rho, rhoin, &
                mixing_beta, dr2, tr2_min, iter_mix_loc, nmix, iunmix, conv_elec )
        END IF""",
    )
    patch_once(
        el,
        "QE_GPU_ACCEL_ELECTRONS_MG_CONV",
        """        CALL mp_bcast( dr2, root_pool, inter_pool_comm )
        CALL mp_bcast( conv_elec, root_pool, inter_pool_comm )""",
        """        CALL mp_bcast( dr2, root_pool, inter_pool_comm )
        CALL mp_bcast( conv_elec, root_pool, inter_pool_comm )
        ! QE_GPU_ACCEL_ELECTRONS_MG_CONV: never exit during coarse/collinear predictor; trigger exact fine SOC polish!
        qe_mg_handoff_now = .FALSE.
        IF ( qe_mg_active ) THEN
           conv_elec = .FALSE.
           qe_mg_coarse_iters = qe_mg_coarse_iters + 1
           IF ( (qe_mg_coarse_iters >= 2 .AND. dr2 < qe_mg_dr2_cut) .OR. &
                qe_mg_coarse_iters >= qe_mg_maxit ) THEN
              qe_mg_handoff_now = .TRUE.
           END IF
        END IF
        qe_col_handoff_now = .FALSE.
        IF ( qe_col_active ) THEN
           conv_elec = .FALSE.
           qe_col_iters = qe_col_iters + 1
           CALL qe_col_check_headroom( qe_col_headroom_hit )
           IF ( qe_col_headroom_hit .OR. &
                ((.NOT. qe_mg_active) .AND. qe_col_iters >= 3 .AND. dr2 < qe_col_dr2_cut) .OR. &
                qe_col_iters >= qe_col_maxit ) THEN
              qe_col_handoff_now = .TRUE.
           END IF
        END IF""",
    )
    patch_once(
        el,
        "QE_GPU_ACCEL_ELECTRONS_MG_HANDOFF",
        """     CALL newd()
     !
     IF ( lelfield ) en_el =  calc_pol ( )""",
        """     CALL newd()
     ! QE_GPU_ACCEL_ELECTRONS_MG_HANDOFF: switch transparently to exact target fine grid, full k-mesh, and full SOC!
     IF ( qe_mg_handoff_now ) THEN
        CALL qe_mg_restore_wk()
        IF ( qe_mg_keep_jac ) THEN
           CALL qe_mix_rho_handoff_gpu()
        ELSE
           CALL qe_mix_rho_reset_gpu()
        END IF
        qe_mg_fine_start = iter + 1
        qe_mg_handoff_now = .FALSE.
        qe_prev_iter_exact_fp64 = .FALSE.
        qe_fp64_locked = .FALSE.
        qe_safe_fp64_locked = .FALSE.
        qe_safe_ethr_locked = .FALSE.
        WRITE( stdout, '(5X,"[QE-GPU-MG] Coarse phase finished in ",I0," iters (dr2=",1PE9.2, &
             & ") -> switching to EXACT fine-grid SCF polish (keep_jac=",L1,")!")' ) &
             qe_mg_coarse_iters, dr2, qe_mg_keep_jac
     END IF
     IF ( qe_col_handoff_now ) THEN
        IF ( qe_mg_active ) CALL qe_mg_restore_wk()
        CALL qe_col_handoff()
        CALL qe_mix_rho_handoff_gpu()
        qe_col_fine_start = iter + 1
        qe_col_handoff_now = .FALSE.
        qe_prev_iter_exact_fp64 = .FALSE.
        qe_fp64_locked = .FALSE.
        qe_safe_fp64_locked = .FALSE.
        qe_safe_ethr_locked = .FALSE.
        WRITE( stdout, '(5X,"[QE-GPU-COL] Collinear predictor finished in ",I0," iters (dr2=",1PE9.2, &
             & ") -> lifting spinors to EXACT full-SOC polish!")' ) qe_col_iters, dr2
     ELSE IF ( iter == 1 .AND. (.NOT. conv_elec) .AND. (.NOT. qe_col_active) ) THEN
        ! Activate collinear predictor AFTER Iter 1 using true physical Iter-1 output magnetization (rho%of_r)!
        CALL qe_col_init()
     END IF
     !
     IF ( lelfield ) en_el =  calc_pol ( )""",
    )
    patch_once(
        el,
        "QE_GPU_ACCEL_ELECTRONS_FLUSH",
        """  IF ( io_level > -2 ) CALL write_scf( rho, nspin )""",
        """  ! QE_GPU_ACCEL_ELECTRONS_FLUSH: restore wk, lift spinors if still col, lock FP64 post-SCF & flush GPU evc cache
  CALL qe_mg_restore_wk()
  IF ( qe_col_active ) CALL qe_col_handoff()
  qe_fp64_locked = .TRUE.
  qe_mixed_active = .FALSE.
  qe_safe_fp64_locked = .TRUE.
  qe_safe_ethr_locked = .TRUE.
  qe_safe_mixed_active = .FALSE.
  qe_safe_sb_active = .FALSE.
  IF ( io_level > 0 .OR. lforce .OR. tstress ) CALL qe_flush_evc_cache_to_buffer()
  IF ( io_level > -2 ) CALL write_scf( rho, nspin )""",
    )
    el_text = el.read_text()
    if "SUBROUTINE qe_flush_evc_cache_to_buffer" not in el_text:
        el_text += """
SUBROUTINE qe_flush_evc_cache_to_buffer()
  USE, INTRINSIC :: ISO_C_BINDING, ONLY : C_INT
  USE klist,            ONLY : nks
  USE io_files,         ONLY : iunwfc, nwordwfc
  USE buffers,          ONLY : save_buffer
  USE wavefunctions,    ONLY : evc
  USE qe_gpu_accel_mod, ONLY : qe_evc_cache_has
  USE qe_gpu_wrappers,  ONLY : qe_call_evc_cache_get
  IMPLICIT NONE
  INTEGER :: ik, ok_out
  IF ( nks <= 1 ) RETURN
  DO ik = 1, nks
     IF ( qe_evc_cache_has( INT(ik, C_INT) ) == 1 ) THEN
        CALL qe_call_evc_cache_get( ik, evc, ok_out )
        IF ( ok_out == 1 ) THEN
           !$acc update self(evc)
           CALL save_buffer( evc, nwordwfc, iunwfc, ik )
        END IF
     END IF
  END DO
END SUBROUTINE qe_flush_evc_cache_to_buffer

SUBROUTINE qe_mg_init_coarse()
  USE kinds,            ONLY : DP
  USE cell_base,        ONLY : tpiba2
  USE gvect,            ONLY : g, mill
  USE gvecw,            ONLY : ecutwfc
  USE klist,            ONLY : nks, wk, xk, ngk, igk_k, ltetra
  USE fixed_occ,        ONLY : tfixed_occ
  USE wvfct,            ONLY : nbnd
  USE fft_base,         ONLY : dffts
  USE noncollin_module, ONLY : noncolin
  USE control_flags,    ONLY : use_gpu, gamma_only, restart, niter, sic, lxdm
  USE uspp,             ONLY : okvan
  USE ldaU,             ONLY : lda_plus_u
  USE realus,           ONLY : real_space
  USE bp,               ONLY : lelfield
  USE add_dmft_occ,     ONLY : dmft
  USE xc_lib,           ONLY : xclib_dft_is
  USE mp_pools,         ONLY : inter_pool_comm
  USE mp,               ONLY : mp_min, mp_max, mp_sum
  USE io_global,        ONLY : stdout
  USE qe_gpu_accel_mod
  IMPLICIT NONE

  INTEGER :: ik, ig, iv, npwc, min_ngk, max_m1, max_m2, max_m3
  INTEGER :: kstride, nks_keep, nks_tot_check, npw1_c, npw1_f, blk_s, blk_e, best_ik, j
  REAL(DP) :: efac_eff, ecut_c, g2, w_orig, w_keep, scale_w, best_w
  LOGICAL :: can_mg

  CALL qe_accel_init_env()
  qe_mg_active = .FALSE.
  qe_mg_k_only = .FALSE.
  qe_mg_fine_start = 1
  qe_mg_coarse_iters = 0

  IF ( .NOT. qe_accel_mg_scf ) RETURN

  can_mg = use_gpu .AND. noncolin .AND. (.NOT. gamma_only) .AND. (.NOT. restart) .AND. &
           (.NOT. okvan) .AND. (.NOT. lda_plus_u) .AND. (.NOT. real_space) .AND. &
           (.NOT. lelfield) .AND. (.NOT. dmft) .AND. (.NOT. sic) .AND. &
           (.NOT. ltetra) .AND. (.NOT. tfixed_occ) .AND. &
           (.NOT. (xclib_dft_is('meta') .OR. lxdm)) .AND. &
           qe_tiled_vkb_active .AND. qe_accel_vloc .AND. qe_accel_sumband .AND. &
           (dffts%nproc == 1) .AND. (.NOT. dffts%has_task_groups) .AND. &
           (dffts%nnr == dffts%nr1x * dffts%nr2x * dffts%nr3x) .AND. (niter > 4)
  IF ( .NOT. can_mg ) RETURN

  IF ( nks > 0 ) THEN
     min_ngk = MINVAL(ngk(1:nks))
  ELSE
     min_ngk = 1000000000
  END IF
  CALL mp_min( min_ngk, inter_pool_comm )
  IF ( min_ngk <= 2 * nbnd + 64 ) RETURN

  nks_tot_check = nks
  CALL mp_sum( nks_tot_check, inter_pool_comm )
  min_ngk = nks
  CALL mp_min( min_ngk, inter_pool_comm )

  ! Auto k-stride & cutoff policy:
  !   - Multi-k systems (nkstot >= 6): exact fine cutoff (efac=1.0, ZERO 3s/3p core-tail jump!) + coarse-k continuation
  !     (also safe with open-core 4f since efac=1.0 preserves exact plane-wave cutoff & rank-14 Pauli projector!)
  !   - Small-k systems (nkstot < 6): skip MG unless explicitly requested via QE_GPU_MG_EFAC
  IF ( qe_mg_efac > 0.0_DP ) THEN
     efac_eff = qe_mg_efac
  ELSE IF ( nks_tot_check >= 6 ) THEN
     efac_eff = 1.0_DP
  ELSE
     RETURN
  END IF
  IF ( qe_opencore_4f_enabled ) RETURN

  ! Choose kstride globally from nks_tot_check and cap to min local nks per pool so ALL MPI pools match identically!
  IF ( qe_mg_kstride_env > 0 ) THEN
     kstride = qe_mg_kstride_env
  ELSE IF ( nks_tot_check >= 64 ) THEN
     kstride = 6
  ELSE IF ( nks_tot_check >= 24 ) THEN
     kstride = 4
  ELSE IF ( nks_tot_check >= 6 ) THEN
     kstride = 3
  ELSE
     kstride = 1
  END IF
  IF ( min_ngk >= 2 .AND. kstride > min_ngk ) kstride = min_ngk
  IF ( min_ngk < 2 ) kstride = 1

  qe_mg_k_only = (efac_eff >= 0.999_DP)
  IF ( qe_mg_k_only .AND. kstride <= 1 ) RETURN

  IF ( ALLOCATED(qe_mg_npw_c) ) DEALLOCATE( qe_mg_npw_c )
  IF ( ALLOCATED(qe_mg_wk_orig) ) DEALLOCATE( qe_mg_wk_orig )
  ALLOCATE( qe_mg_npw_c(MAX(1, nks)), qe_mg_wk_orig(MAX(1, nks)) )

  ecut_c = efac_eff * ecutwfc
  IF ( qe_mg_k_only ) THEN
     DO ik = 1, nks
        qe_mg_npw_c(ik) = ngk(ik)
     END DO
     qe_mg_nr1c = dffts%nr1; qe_mg_nr2c = dffts%nr2; qe_mg_nr3c = dffts%nr3
     qe_mg_nnrc = dffts%nnr
  ELSE
     max_m1 = 1; max_m2 = 1; max_m3 = 1
     DO ik = 1, nks
        npwc = 0
        DO ig = 1, ngk(ik)
           iv = igk_k(ig, ik)
           g2 = ( (xk(1,ik) + g(1,iv))**2 + (xk(2,ik) + g(2,iv))**2 + (xk(3,ik) + g(3,iv))**2 ) * tpiba2
           IF ( g2 <= ecut_c ) THEN
              npwc = ig
           ELSE IF ( ig > npwc + 16 ) THEN
              EXIT
           END IF
        END DO
        npwc = MAX( npwc, MIN(ngk(ik), MAX(2 * nbnd + 32, ngk(ik) / 4)) )
        npwc = MIN( npwc, ngk(ik) )
        qe_mg_npw_c(ik) = npwc
        DO ig = 1, npwc
           iv = igk_k(ig, ik)
           max_m1 = MAX( max_m1, ABS(mill(1, iv)) )
           max_m2 = MAX( max_m2, ABS(mill(2, iv)) )
           max_m3 = MAX( max_m3, ABS(mill(3, iv)) )
        END DO
     END DO

     CALL mp_max( max_m1, inter_pool_comm )
     CALL mp_max( max_m2, inter_pool_comm )
     CALL mp_max( max_m3, inter_pool_comm )

     qe_mg_nr1c = MIN( dffts%nr1, qe_next_smooth_even(MAX(16, 4 * max_m1 + 2)) )
     qe_mg_nr2c = MIN( dffts%nr2, qe_next_smooth_even(MAX(16, 4 * max_m2 + 2)) )
     qe_mg_nr3c = MIN( dffts%nr3, qe_next_smooth_even(MAX(16, 4 * max_m3 + 2)) )
     qe_mg_nnrc = qe_mg_nr1c * qe_mg_nr2c * qe_mg_nr3c

     IF ( ALLOCATED(qe_mg_vrs_c) ) THEN
        !$acc exit data delete(qe_mg_vrs_c, qe_mg_rho_c)
        DEALLOCATE( qe_mg_vrs_c, qe_mg_rho_c )
     END IF
     ALLOCATE( qe_mg_vrs_c(qe_mg_nnrc, 4), qe_mg_rho_c(qe_mg_nnrc, 4) )
     !$acc enter data create(qe_mg_vrs_c, qe_mg_rho_c)
  END IF

  ! Pick the highest-weight (interior BZ mean-value) k-point in each kstride block!
  w_orig = 0.0_DP
  DO ik = 1, nks
     qe_mg_wk_orig(ik) = wk(ik)
     w_orig = w_orig + wk(ik)
     IF ( kstride > 1 ) wk(ik) = 0.0_DP
  END DO
  w_keep = 0.0_DP
  nks_keep = 0
  IF ( kstride > 1 ) THEN
     DO blk_s = 1, nks, kstride
        blk_e = MIN( nks, blk_s + kstride - 1 )
        best_ik = blk_s
        best_w = qe_mg_wk_orig(blk_s)
        DO j = blk_s + 1, blk_e
           IF ( qe_mg_wk_orig(j) > best_w ) THEN
              best_w = qe_mg_wk_orig(j)
              best_ik = j
           END IF
        END DO
        wk(best_ik) = qe_mg_wk_orig(best_ik)
        w_keep = w_keep + wk(best_ik)
        nks_keep = nks_keep + 1
     END DO
  ELSE
     w_keep = w_orig
     nks_keep = nks
  END IF
  CALL mp_sum( w_orig, inter_pool_comm )
  CALL mp_sum( w_keep, inter_pool_comm )
  CALL mp_sum( nks_keep, inter_pool_comm )
  IF ( w_keep > 0.0_DP .AND. kstride > 1 ) THEN
     scale_w = w_orig / w_keep
     DO ik = 1, nks
        IF ( wk(ik) > 0.0_DP ) wk(ik) = wk(ik) * scale_w
     END DO
  END IF

  npw1_c = 0; npw1_f = 0
  IF ( nks > 0 ) THEN
     npw1_c = qe_mg_npw_c(1)
     npw1_f = ngk(1)
  END IF
  qe_mg_active = .TRUE.
  WRITE( stdout, '(5X,"[QE-GPU-MG] Coarse-to-fine continuation ACTIVE: ecut_c=",F5.1, &
       & " Ry (k_only=",L1,"), npw_c=",I0,"/",I0,", fft_c=",I0,"x",I0,"x",I0," (vs ",I0,"x",I0,"x",I0, &
       & "), k_c=",I0,"/",I0,", handoff dr2<",1PE8.1)' ) &
       ecut_c, qe_mg_k_only, npw1_c, npw1_f, &
       qe_mg_nr1c, qe_mg_nr2c, qe_mg_nr3c, dffts%nr1, dffts%nr2, dffts%nr3, &
       nks_keep, nks_tot_check, qe_mg_dr2_cut
END SUBROUTINE qe_mg_init_coarse

SUBROUTINE qe_mg_restore_wk()
  USE, INTRINSIC :: ISO_C_BINDING, ONLY : C_INT
  USE klist,            ONLY : nks, wk
  USE qe_gpu_accel_mod, ONLY : qe_mg_wk_orig, qe_mg_active, qe_mg_set_spinor_npw_gpu
  IMPLICIT NONE
  INTEGER :: ik
  IF ( ALLOCATED(qe_mg_wk_orig) ) THEN
     DO ik = 1, MIN(nks, SIZE(qe_mg_wk_orig))
        wk(ik) = qe_mg_wk_orig(ik)
     END DO
  END IF
  qe_mg_active = .FALSE.
  CALL qe_mg_set_spinor_npw_gpu( 0_C_INT, 0_C_INT )
END SUBROUTINE qe_mg_restore_wk

SUBROUTINE qe_mg_cleanup()
  USE qe_gpu_accel_mod, ONLY : qe_mg_vrs_c, qe_mg_rho_c, qe_mg_npw_c, qe_mg_wk_orig, &
                               qe_mg_nr1c, qe_mg_nr2c, qe_mg_nr3c, qe_mg_nnrc
  IMPLICIT NONE
  CALL qe_mg_restore_wk()
  IF ( ALLOCATED(qe_mg_vrs_c) ) THEN
     !$acc exit data delete(qe_mg_vrs_c, qe_mg_rho_c)
     DEALLOCATE( qe_mg_vrs_c, qe_mg_rho_c )
  END IF
  IF ( ALLOCATED(qe_mg_npw_c) ) DEALLOCATE( qe_mg_npw_c )
  IF ( ALLOCATED(qe_mg_wk_orig) ) DEALLOCATE( qe_mg_wk_orig )
  qe_mg_nr1c = 0; qe_mg_nr2c = 0; qe_mg_nr3c = 0; qe_mg_nnrc = 0
END SUBROUTINE qe_mg_cleanup

SUBROUTINE qe_col_init()
  USE kinds,            ONLY : DP
  USE cell_base,        ONLY : omega
  USE ions_base,        ONLY : nat, nsp, ityp
  USE uspp,             ONLY : okvan, deeq_nc
  USE uspp_param,       ONLY : nh, nhm
  USE fft_base,         ONLY : dffts, dfftp
  USE klist,            ONLY : nks, nelec, ltetra
  USE fixed_occ,        ONLY : tfixed_occ
  USE wvfct,            ONLY : nbnd
  USE scf,              ONLY : rho
  USE noncollin_module, ONLY : noncolin, domag
  USE control_flags,    ONLY : use_gpu, gamma_only, restart, niter, sic, lxdm
  USE ldaU,             ONLY : lda_plus_u
  USE realus,           ONLY : real_space
  USE bp,               ONLY : lelfield
  USE add_dmft_occ,     ONLY : dmft
  USE xc_lib,           ONLY : xclib_dft_is
  USE mp_bands,         ONLY : nproc_bgrp
  USE io_global,        ONLY : stdout
  USE qe_gpu_accel_mod
  IMPLICIT NONE

  LOGICAL :: can_col
  INTEGER :: ir, ir_max, na, ih, jh, n_emp, n_up_raw, n_min_up, n_min_dn
  REAL(DP) :: dV, m_tot(3), m_norm, m_abs, m_perp, mx, my, mz, m2, mp2, m_max2
  REAL(DP) :: ct, theta, phi, m_signed
  COMPLEX(DP) :: c1, c2, d1, d2, d3, d4

  CALL qe_accel_init_env()
  qe_col_active = .FALSE.
  qe_col_iters = 0
  qe_col_fine_start = 1

  IF ( .NOT. qe_accel_col_pred ) RETURN

  can_col = use_gpu .AND. noncolin .AND. domag .AND. (.NOT. gamma_only) .AND. (.NOT. restart) .AND. &
            (.NOT. okvan) .AND. (.NOT. lda_plus_u) .AND. (.NOT. real_space) .AND. &
            (.NOT. lelfield) .AND. (.NOT. dmft) .AND. (.NOT. sic) .AND. &
            (.NOT. ltetra) .AND. (.NOT. tfixed_occ) .AND. &
            (.NOT. (xclib_dft_is('meta') .OR. lxdm)) .AND. &
            qe_tiled_vkb_active .AND. qe_accel_vloc .AND. qe_accel_sumband .AND. &
            (dffts%nproc == 1) .AND. (.NOT. dffts%has_task_groups) .AND. &
            (dffts%nnr == dffts%nr1x * dffts%nr2x * dffts%nr3x) .AND. &
            (nproc_bgrp == 1) .AND. (nbnd >= qe_col_min_nbnd) .AND. (niter > 5)
  IF ( .NOT. can_col ) RETURN

  ! Check magnetization collinearity & physical moment from Iter-1 output rho%of_r(:, 2:4) (already host-resident!)
  dV = omega / DBLE(dfftp%nr1 * dfftp%nr2 * dfftp%nr3)
  m_tot(1) = SUM(rho%of_r(1:dfftp%nnr, 2)) * dV
  m_tot(2) = SUM(rho%of_r(1:dfftp%nnr, 3)) * dV
  m_tot(3) = SUM(rho%of_r(1:dfftp%nnr, 4)) * dV
  m_norm = SQRT(SUM(m_tot**2))
  IF ( m_norm > 1.0D-3 ) THEN
     qe_col_mhat = m_tot / m_norm
  ELSE
     ir_max = 1; m_max2 = 0.0_DP
     DO ir = 1, dfftp%nnr
        m2 = rho%of_r(ir,2)**2 + rho%of_r(ir,3)**2 + rho%of_r(ir,4)**2
        IF ( m2 > m_max2 ) THEN
           m_max2 = m2; ir_max = ir
        END IF
     END DO
     IF ( m_max2 < 1.0D-10 ) RETURN
     qe_col_mhat(1) = rho%of_r(ir_max, 2) / SQRT(m_max2)
     qe_col_mhat(2) = rho%of_r(ir_max, 3) / SQRT(m_max2)
     qe_col_mhat(3) = rho%of_r(ir_max, 4) / SQRT(m_max2)
  END IF

  m_abs = 0.0_DP; m_perp = 0.0_DP
  DO ir = 1, dfftp%nnr
     mx = rho%of_r(ir, 2); my = rho%of_r(ir, 3); mz = rho%of_r(ir, 4)
     m2 = mx*mx + my*my + mz*mz
     IF ( m2 > 1.0D-24 ) THEN
        mp2 = (mx*qe_col_mhat(1) + my*qe_col_mhat(2) + mz*qe_col_mhat(3))**2
        m_abs  = m_abs  + SQRT(m2)
        m_perp = m_perp + SQRT(MAX(0.0_DP, m2 - mp2))
     END IF
  END DO
  IF ( m_abs < 1.0D-8 .OR. m_perp > 0.05_DP * m_abs ) RETURN

  ! Build exact SU(2) spinor eigenvectors chi_up, chi_dn of (m_hat . sigma)
  ct = MAX(-1.0_DP, MIN(1.0_DP, qe_col_mhat(3)))
  theta = ACOS(ct)
  IF ( SQRT(qe_col_mhat(1)**2 + qe_col_mhat(2)**2) > 1.0D-12 ) THEN
     phi = ATAN2(qe_col_mhat(2), qe_col_mhat(1))
  ELSE
     phi = 0.0_DP
  END IF
  qe_col_chi_up(1) = CMPLX(COS(0.5_DP * theta), 0.0_DP, KIND=DP)
  qe_col_chi_up(2) = CMPLX(COS(phi) * SIN(0.5_DP * theta), SIN(phi) * SIN(0.5_DP * theta), KIND=DP)
  qe_col_chi_dn(1) = CMPLX(-COS(phi) * SIN(0.5_DP * theta), SIN(phi) * SIN(0.5_DP * theta), KIND=DP)
  qe_col_chi_dn(2) = CMPLX(COS(0.5_DP * theta), 0.0_DP, KIND=DP)

  ! Choose spin-up / spin-down band split (n_up + n_dn = nbnd) with symmetric empty-band headroom
  ! Iter-1 output moment slightly overshoots true moment (due to iter-0 starting_magnetization); damp by 0.85!
  m_signed = 0.85_DP * SUM(m_tot * qe_col_mhat)
  n_emp = MAX(0, nbnd - NINT(nelec))
  IF ( n_emp < 8 ) RETURN
  n_up_raw = NINT(0.5_DP * (nelec + m_signed)) + n_emp / 2
  n_min_up = MAX(8, NINT(0.5_DP * (nelec + m_signed)) + MIN(4, n_emp / 4))
  n_min_dn = MAX(8, NINT(0.5_DP * (nelec - m_signed)) + MIN(4, n_emp / 4))
  IF ( n_min_up + n_min_dn > nbnd ) RETURN
  qe_col_nup = MAX(n_min_up, MIN(nbnd - n_min_dn, n_up_raw))
  qe_col_ndn = nbnd - qe_col_nup

  CALL qe_col_cleanup()
  ALLOCATE( qe_col_inited_k(MAX(1, nks)) )
  ALLOCATE( qe_col_spin(nbnd, MAX(1, nks)), qe_col_idx(nbnd, MAX(1, nks)) )
  ALLOCATE( qe_col_v_up(dffts%nnr), qe_col_v_dn(dffts%nnr) )
  ALLOCATE( qe_col_rho_up(dffts%nnr), qe_col_rho_dn(dffts%nnr) )
  ALLOCATE( qe_col_deeq_up(MAX(nhm,1), MAX(nhm,1), nat), qe_col_deeq_dn(MAX(nhm,1), MAX(nhm,1), nat) )
  qe_col_inited_k = .FALSE.
  DO na = 1, MAX(1, nks)
     DO ih = 1, qe_col_nup
        qe_col_spin(ih, na) = 1_C_INT
        qe_col_idx(ih, na)  = INT(ih, C_INT)
     END DO
     DO ih = 1, qe_col_ndn
        qe_col_spin(qe_col_nup + ih, na) = -1_C_INT
        qe_col_idx(qe_col_nup + ih, na)  = INT(ih, C_INT)
     END DO
  END DO
  qe_col_deeq_up = (0.0_DP, 0.0_DP)
  qe_col_deeq_dn = (0.0_DP, 0.0_DP)

  ! Exact spin-projected diagonal SOC nonlocal matrices D_s = chi_s^H * D_nc * chi_s
  IF ( nhm > 0 ) THEN
     DO na = 1, nat
        DO jh = 1, nh(ityp(na))
           DO ih = 1, nh(ityp(na))
              d1 = deeq_nc(ih, jh, na, 1); d2 = deeq_nc(ih, jh, na, 2)
              d3 = deeq_nc(ih, jh, na, 3); d4 = deeq_nc(ih, jh, na, 4)
              c1 = CONJG(qe_col_chi_up(1)); c2 = CONJG(qe_col_chi_up(2))
              qe_col_deeq_up(ih, jh, na) = c1*(d1*qe_col_chi_up(1) + d2*qe_col_chi_up(2)) + &
                                           c2*(d3*qe_col_chi_up(1) + d4*qe_col_chi_up(2))
              c1 = CONJG(qe_col_chi_dn(1)); c2 = CONJG(qe_col_chi_dn(2))
              qe_col_deeq_dn(ih, jh, na) = c1*(d1*qe_col_chi_dn(1) + d2*qe_col_chi_dn(2)) + &
                                           c2*(d3*qe_col_chi_dn(1) + d4*qe_col_chi_dn(2))
           END DO
        END DO
     END DO
  END IF
  !$acc enter data copyin(qe_col_deeq_up, qe_col_deeq_dn) create(qe_col_v_up, qe_col_v_dn, qe_col_rho_up, qe_col_rho_dn)

  qe_col_active = .TRUE.
  WRITE( stdout, '(5X,"[QE-GPU-COL] Collinear-to-SOC continuation ACTIVE: m_hat=(",F5.2,",",F5.2,",",F5.2, &
       & "), split=(",I0," up + ",I0," dn = ",I0,"), handoff dr2<",1PE8.1)' ) &
       qe_col_mhat(1), qe_col_mhat(2), qe_col_mhat(3), qe_col_nup, qe_col_ndn, nbnd, qe_col_dr2_cut
END SUBROUTINE qe_col_init

SUBROUTINE qe_col_check_headroom( need_handoff )
  USE kinds,            ONLY : DP
  USE klist,            ONLY : nks, wk
  USE wvfct,            ONLY : nbnd, wg
  USE mp_pools,         ONLY : inter_pool_comm
  USE mp,               ONLY : mp_max
  USE qe_gpu_accel_mod, ONLY : qe_col_active, qe_col_nup, qe_col_ndn, qe_col_spin, qe_col_idx, qe_mg_active
  IMPLICIT NONE
  LOGICAL, INTENT(OUT) :: need_handoff
  INTEGER :: ik, ib
  REAL(DP) :: max_top, w_rel
  need_handoff = .FALSE.
  IF ( .NOT. qe_col_active ) RETURN
  max_top = 0.0_DP
  DO ik = 1, nks
     IF ( qe_mg_active .AND. wk(ik) <= 0.0_DP ) CYCLE
     DO ib = 1, nbnd
        w_rel = wg(ib, ik) / MAX(wk(ik), 1.0D-15)
        IF ( qe_col_spin(ib, ik) > 0 .AND. qe_col_idx(ib, ik) >= qe_col_nup - 1 ) max_top = MAX(max_top, w_rel)
        IF ( qe_col_spin(ib, ik) < 0 .AND. qe_col_idx(ib, ik) >= qe_col_ndn - 1 ) max_top = MAX(max_top, w_rel)
     END DO
  END DO
  CALL mp_max( max_top, inter_pool_comm )
  IF ( max_top > 1.0D-3 ) need_handoff = .TRUE.
END SUBROUTINE qe_col_check_headroom

SUBROUTINE qe_col_handoff()
  USE, INTRINSIC :: ISO_C_BINDING, ONLY : C_INT
  USE klist,            ONLY : nks, ngk
  USE wvfct,            ONLY : npwx, nbnd
  USE wavefunctions,    ONLY : evc
  USE io_files,         ONLY : iunwfc, nwordwfc
  USE buffers,          ONLY : get_buffer, save_buffer
  USE control_flags,    ONLY : use_gpu
  USE qe_gpu_accel_mod
  USE qe_gpu_wrappers,  ONLY : qe_call_evc_cache_get, qe_call_evc_cache_put, qe_call_col_lift_evc
  IMPLICIT NONE
  INTEGER :: ik, ok_out

  IF ( .NOT. qe_col_active ) RETURN
  IF ( ALLOCATED(qe_col_inited_k) ) THEN
     DO ik = 1, nks
        IF ( .NOT. qe_col_inited_k(ik) ) CYCLE
        ok_out = 0
        IF ( qe_accel_evc_cache .AND. use_gpu .AND. nks > 1 ) THEN
           IF ( qe_evc_cache_has( INT(ik, C_INT) ) == 1 ) CALL qe_call_evc_cache_get( ik, evc, ok_out )
        END IF
        IF ( ok_out == 0 .AND. nks > 1 ) THEN
           CALL get_buffer( evc, nwordwfc, iunwfc, ik )
           !$acc update device(evc)
        END IF
        CALL qe_call_col_lift_evc( npwx, ngk(ik), nbnd, qe_col_nup, qe_col_ndn, &
                                   qe_col_chi_up, qe_col_chi_dn, qe_col_spin(:, ik), qe_col_idx(:, ik), evc )
        ok_out = 0
        IF ( qe_accel_evc_cache .AND. use_gpu .AND. nks > 1 ) CALL qe_call_evc_cache_put( ik, evc, ok_out )
        IF ( ok_out == 0 .AND. nks > 1 ) THEN
           !$acc update self(evc)
           CALL save_buffer( evc, nwordwfc, iunwfc, ik )
        END IF
        qe_col_inited_k(ik) = .FALSE.
     END DO
  END IF
  qe_col_active = .FALSE.
  CALL qe_col_cleanup()
END SUBROUTINE qe_col_handoff

SUBROUTINE qe_col_cleanup()
  USE qe_gpu_accel_mod
  IMPLICIT NONE
  qe_col_active = .FALSE.
  IF ( ALLOCATED(qe_col_v_up) ) THEN
     !$acc exit data delete(qe_col_deeq_up, qe_col_deeq_dn, qe_col_v_up, qe_col_v_dn, qe_col_rho_up, qe_col_rho_dn)
     DEALLOCATE( qe_col_v_up, qe_col_v_dn, qe_col_rho_up, qe_col_rho_dn, qe_col_deeq_up, qe_col_deeq_dn )
  END IF
  IF ( ALLOCATED(qe_col_inited_k) ) DEALLOCATE( qe_col_inited_k )
  IF ( ALLOCATED(qe_col_spin) ) DEALLOCATE( qe_col_spin, qe_col_idx )
  CALL qe_col_release_gpu()
END SUBROUTINE qe_col_cleanup
"""
        el.write_text(el_text)
        print(f"[ok]   appended qe_flush_evc_cache_to_buffer + qe_mg_* to {el}")

    # 16. PW/src/mix_rho.f90: 100% GPU-resident Broyden / Spin-Aware Kerker density mixer!
    mr = qe_root / "PW" / "src" / "mix_rho.f90"
    patch_once(
        mr,
        "QE_GPU_ACCEL_MIXRHO_USE",
        """  USE buffers,        ONLY : open_buffer, close_buffer, get_buffer, save_buffer""",
        """  USE buffers,        ONLY : open_buffer, close_buffer, get_buffer, save_buffer
  ! QE_GPU_ACCEL_MIXRHO_USE
  USE constants,      ONLY : e2, fpi, tpi
  USE ions_base,      ONLY : mix_nat => nat
  USE cell_base,      ONLY : omega, tpiba2
  USE fft_base,       ONLY : dffts
  USE gvect,          ONLY : gg, gstart, mill
  USE control_flags,  ONLY : use_gpu, gamma_only
  USE extfield,       ONLY : dipfield
  USE mp_bands,       ONLY : nproc_bgrp
  USE qe_gpu_accel_mod, ONLY : qe_accel_init_env, qe_accel_gpu_mix, qe_accel_stoner_mix
  USE qe_gpu_wrappers,  ONLY : qe_call_mix_rho_blt_gpu""",
    )
    patch_once(
        mr,
        "QE_GPU_ACCEL_MIXRHO_BODY",
        """  CALL start_clock( 'mix_rho' )
  !
  ngm0 = ngms""",
        """  CALL start_clock( 'mix_rho' )
  !
  ngm0 = ngms
  ! QE_GPU_ACCEL_MIXRHO_BODY: 100% GPU-resident Broyden / Spin-Aware Kerker mixer (ZERO disk/PCIe history churn!)
  CALL qe_accel_init_env()
  IF ( use_gpu .AND. qe_accel_gpu_mix .AND. (.NOT. gamma_only) .AND. (nproc_bgrp == 1) .AND. &
       (.NOT. need_ked) .AND. (.NOT. lda_plus_u) .AND. (.NOT. okpaw) .AND. (.NOT. sic) .AND. &
       (.NOT. lgcscf) .AND. (.NOT. dipfield) .AND. (imix == 0 .OR. imix == 1) ) THEN
     BLOCK
       LOGICAL :: did_upd_gpu
       REAL(DP) :: fac_c_g, fac_m_g
       fac_c_g = 0.5_DP * omega * e2 * fpi / tpiba2
       fac_m_g = 0.5_DP * omega * e2 * fpi / (tpi * tpi)
       !$acc data present_or_copyin(gg, input_rhout%of_g) present_or_copy(rhoin%of_g, rhoin%of_r)
       CALL qe_call_mix_rho_blt_gpu( &
            ngm, ngms, nspin, gstart, iter, n_iter, imix, &
            dffts%nr1, dffts%nr2, dffts%nr3, dffts%nr1x, dffts%nr2x, dffts%nr3x, dffts%nnr, &
            (qe_accel_stoner_mix == 1 .OR. (qe_accel_stoner_mix < 0 .AND. mix_nat >= 24)), &
            alphamix, tr2, tr2_min, fac_c_g, fac_m_g, tpiba2, &
            gg, mill, input_rhout%of_g, rhoin%of_g, dr2, conv, did_upd_gpu )
       IF ( did_upd_gpu ) CALL rho_g2r( dfftp, rhoin%of_g, rhoin%of_r )
       !$acc end data
     END BLOCK
     IF ( dr2 < 0.0_DP ) CALL errore('mix_rho', 'negative dr2', 1)
     CALL stop_clock( 'mix_rho' )
     RETURN
  END IF""",
    )

    # 17. PW/src/clean_pw.f90: release qe_vkb_sp and GPU evc cache cleanly
    cpw = qe_root / "PW" / "src" / "clean_pw.f90"
    patch_once(
        cpw,
        "QE_GPU_ACCEL_CLEAN_PW",
        """  USE uspp,                 ONLY : deallocate_uspp""",
        """  USE uspp,                 ONLY : deallocate_uspp
  ! QE_GPU_ACCEL_CLEAN_PW
  USE qe_gpu_accel_mod,     ONLY : qe_vkb_sp, qe_tiled_vkb_active, qe_evc_cache_reset""",
    )
    patch_once(
        cpw,
        "QE_GPU_ACCEL_CLEAN_PW_BODY",
        """  CALL deallocate_uspp()""",
        """  CALL deallocate_uspp()
  ! QE_GPU_ACCEL_CLEAN_PW_BODY
  IF ( ALLOCATED(qe_vkb_sp) ) THEN
     !$acc exit data delete(qe_vkb_sp)
     DEALLOCATE( qe_vkb_sp )
  END IF
  qe_tiled_vkb_active = .FALSE.
  CALL qe_evc_cache_reset()
  CALL qe_mg_cleanup()
  CALL qe_col_cleanup()""",
    )

    # 18. PW/src/wfcinit.f90: cache starting evc directly in GPU evc cache (skip GPU->CPU->disk->CPU->GPU roundtrip!)
    wfci = qe_root / "PW" / "src" / "wfcinit.f90"
    patch_once(
        wfci,
        "QE_GPU_ACCEL_WFCINIT_USE",
        """  USE control_flags,        ONLY : use_gpu""",
        """  USE control_flags,        ONLY : use_gpu
  ! QE_GPU_ACCEL_WFCINIT_USE
  USE qe_gpu_accel_mod,     ONLY : qe_accel_init_env, qe_accel_evc_cache
  USE qe_gpu_wrappers,      ONLY : qe_call_evc_cache_put""",
    )
    patch_once(
        wfci,
        "QE_GPU_ACCEL_WFCINIT_VAR",
        """  INTEGER :: ik, ierr, exst_sum""",
        """  INTEGER :: ik, ierr, exst_sum, wfc_cache_ok ! QE_GPU_ACCEL_WFCINIT_VAR""",
    )
    patch_once(
        wfci,
        "QE_GPU_ACCEL_WFCINIT_SAVE",
        """     IF ( nks > 1 .OR. (io_level > 1) .OR. lelfield ) THEN
        !$acc update self(evc)
        CALL save_buffer ( evc, nwordwfc, iunwfc, ik )
     END IF""",
        """     ! QE_GPU_ACCEL_WFCINIT_SAVE: keep starting evc GPU-resident in qe_evc_cache!
     IF ( nks > 1 .OR. (io_level > 1) .OR. lelfield ) THEN
        CALL qe_accel_init_env()
        wfc_cache_ok = 0
        IF ( qe_accel_evc_cache .AND. use_gpu .AND. nks > 1 .AND. (.NOT. lelfield) .AND. (io_level <= 1) ) THEN
           CALL qe_call_evc_cache_put( ik, evc, wfc_cache_ok )
        END IF
        IF ( wfc_cache_ok == 0 ) THEN
           !$acc update self(evc)
           CALL save_buffer ( evc, nwordwfc, iunwfc, ik )
        END IF
     END IF""",
    )

    print("ALL Steps 3 & 4 GPU acceleration patches applied cleanly!")


if __name__ == "__main__":
    main()
