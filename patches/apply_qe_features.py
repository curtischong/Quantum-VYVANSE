#!/usr/bin/env python3
"""Apply Steps 5, 6, 7 physics feature patches to QE 7.6:
  - Feature 1: Smooth variational MC-PBE + Dual-Jet dV_xc/drho linear-response kernel
               (Modules/input_parameters.f90, PW/src/input.f90, PW/src/v_of_rho.f90, LR_Modules/dv_of_drho.f90)
  - Feature 2: Single-orientation self-consistent K1 DFPT driver + G_{+t} tilt-symmetry filter
               (PW/src/qe_k1_dfpt.f90, PW/src/symm_base.f90, PW/src/electrons.f90)
  - Feature 3: Spherical open-core 4f inside pw.x (vloc/NLCC/Z_val patch + rank-14 Pauli shift + V_eff export)
               (PW/src/qe_opencore_4f.f90, PW/src/setup.f90, PW/src/h_psi.f90, PW/src/electrons.f90, PW/src/clean_pw.f90)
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

    # 0. Copy new Fortran modules into PW/src/
    shutil.copy2(patch_dir / "qe_k1_dfpt.f90", qe_root / "PW" / "src" / "qe_k1_dfpt.f90")
    shutil.copy2(patch_dir / "qe_opencore_4f.f90", qe_root / "PW" / "src" / "qe_opencore_4f.f90")

    # 1. PW/src/Makefile: add qe_k1_dfpt.o & qe_opencore_4f.o
    pw_mk = qe_root / "PW" / "src" / "Makefile"
    patch_once(
        pw_mk,
        "qe_k1_dfpt.o",
        """PWLIBS += \\
  qe_gpu_wrappers.o \\
  utils_gpu.o \\
  oscdft_functions_gpu.o""",
        """PWLIBS += \\
  qe_gpu_wrappers.o \\
  qe_k1_dfpt.o \\
  qe_opencore_4f.o \\
  utils_gpu.o \\
  oscdft_functions_gpu.o
c_bands.o : qe_opencore_4f.o""",
    )

    # 2. Modules/input_parameters.f90: add &SYSTEM namelist parameters for MC-PBE, K1-DFPT, Open-Core 4f
    ip = qe_root / "Modules" / "input_parameters.f90"
    patch_once(
        ip,
        "QE_FEAT_NAMELIST_DECL",
        """        LOGICAL  :: no_t_rev = .FALSE.""",
        """        LOGICAL  :: no_t_rev = .FALSE.
        ! QE_FEAT_NAMELIST_DECL: Smooth MC-PBE, Single-Orientation K1-DFPT, Spherical Open-Core 4f
        LOGICAL  :: mc_pbe = .FALSE.
        INTEGER  :: mc_xc_order = 12
        LOGICAL  :: l_k1_dfpt = .FALSE.
        REAL(DP) :: k1_rot_axis(3) = (/ 0.0_DP, 1.0_DP, 0.0_DP /)
        REAL(DP) :: k1_dfpt_tol = 1.0E-7_DP
        CHARACTER(len=256) :: k1_dfpt_out = ''
        LOGICAL  :: opencore_4f = .FALSE.
        REAL(DP) :: opencore_n4f(nsx) = 0.0_DP
        REAL(DP) :: opencore_shift_ry = 2.5_DP
        CHARACTER(len=256) :: opencore_export_dir = ''""",
    )
    patch_once(
        ip,
        "QE_FEAT_NAMELIST_LIST",
        """             zgate, relaxz, block, block_1, block_2, block_height,            &
             nextffield""",
        """             zgate, relaxz, block, block_1, block_2, block_height,            &
             nextffield,                                                      &
             mc_pbe, mc_xc_order, l_k1_dfpt, k1_rot_axis, k1_dfpt_tol,        &
             k1_dfpt_out, opencore_4f, opencore_n4f, opencore_shift_ry,       &
             opencore_export_dir ! QE_FEAT_NAMELIST_LIST""",
    )

    # 3. PW/src/input.f90: copy namelist parameters into qe_gpu_accel_mod (and broadcast across MPI)
    inp = qe_root / "PW" / "src" / "input.f90"
    patch_once(
        inp,
        "QE_FEAT_INPUT_USE",
        """  USE input_parameters, ONLY : tot_magnetization, starting_magnetization,          &
                              lambda, angle1, angle2, constrained_magnetization,  &
                              B_field, fixed_magnetization, report, lspinorb,&
                              starting_spin_angle, noncolin, lforcet""",
        """  USE input_parameters, ONLY : tot_magnetization, starting_magnetization,          &
                              lambda, angle1, angle2, constrained_magnetization,  &
                              B_field, fixed_magnetization, report, lspinorb,&
                              starting_spin_angle, noncolin, lforcet, &
                              mc_pbe, mc_xc_order, l_k1_dfpt, k1_rot_axis, k1_dfpt_tol, &
                              k1_dfpt_out, opencore_4f, opencore_n4f, opencore_shift_ry, &
                              opencore_export_dir
  USE qe_gpu_accel_mod, ONLY : qe_accel_init_env, qe_mc_pbe_enabled, qe_mc_xc_order, &
                               qe_k1_dfpt_enabled, qe_k1_rot_axis, qe_k1_dfpt_tol, &
                               qe_k1_dfpt_out, qe_opencore_4f_enabled, qe_opencore_n4f, &
                               qe_opencore_shift_ry, qe_opencore_export_dir
  USE mp_world,         ONLY : world_comm
  USE io_global,        ONLY : ionode_id
  USE mp,               ONLY : mp_bcast
  ! QE_FEAT_INPUT_USE""",
    )
    patch_once(
        inp,
        "QE_FEAT_INPUT_COPY",
        """  noncolin_ = noncolin
  lspinorb_ = lspinorb
  lforcet_ = lforcet""",
        """  noncolin_ = noncolin
  lspinorb_ = lspinorb
  lforcet_ = lforcet
  ! QE_FEAT_INPUT_COPY
  CALL qe_accel_init_env()
  CALL mp_bcast( mc_pbe, ionode_id, world_comm )
  CALL mp_bcast( mc_xc_order, ionode_id, world_comm )
  CALL mp_bcast( l_k1_dfpt, ionode_id, world_comm )
  CALL mp_bcast( k1_rot_axis, ionode_id, world_comm )
  CALL mp_bcast( k1_dfpt_tol, ionode_id, world_comm )
  CALL mp_bcast( k1_dfpt_out, ionode_id, world_comm )
  CALL mp_bcast( opencore_4f, ionode_id, world_comm )
  CALL mp_bcast( opencore_n4f, ionode_id, world_comm )
  CALL mp_bcast( opencore_shift_ry, ionode_id, world_comm )
  CALL mp_bcast( opencore_export_dir, ionode_id, world_comm )
  IF ( mc_pbe ) qe_mc_pbe_enabled = .TRUE.
  IF ( mc_xc_order >= 4 ) qe_mc_xc_order = mc_xc_order
  IF ( l_k1_dfpt ) qe_k1_dfpt_enabled = .TRUE.
  qe_k1_rot_axis = k1_rot_axis
  qe_k1_dfpt_tol = k1_dfpt_tol
  IF ( LEN_TRIM(k1_dfpt_out) > 0 ) qe_k1_dfpt_out = k1_dfpt_out
  IF ( opencore_4f ) qe_opencore_4f_enabled = .TRUE.
  qe_opencore_n4f(1:MIN(10, SIZE(opencore_n4f))) = opencore_n4f(1:MIN(10, SIZE(opencore_n4f)))
  qe_opencore_shift_ry = opencore_shift_ry
  IF ( LEN_TRIM(opencore_export_dir) > 0 ) qe_opencore_export_dir = opencore_export_dir""",
    )

    # 4. PW/src/v_of_rho.f90: wire GPU smooth variational MC-PBE directly into v_xc!
    vor = qe_root / "PW" / "src" / "v_of_rho.f90"
    patch_once(
        vor,
        "QE_FEAT_MCPBE_USE",
        """  USE xc_lib,           ONLY : xc
  USE mp_bands,         ONLY : intra_bgrp_comm""",
        """  USE xc_lib,           ONLY : xc
  USE mp_bands,         ONLY : intra_bgrp_comm
  ! QE_FEAT_MCPBE_USE
  USE, INTRINSIC :: ISO_C_BINDING, ONLY : C_INT, C_LOC
  USE gvect,            ONLY : g
  USE qe_gpu_accel_mod, ONLY : qe_accel_init_env, qe_mc_pbe_enabled, qe_mc_xc_order, qe_mc_pbe_eval_gpu""",
    )
    patch_once(
        vor,
        "QE_FEAT_MCPBE_DECL",
        """  REAL(DP), ALLOCATABLE :: vx(:,:), vc(:,:)""",
        """  REAL(DP), ALLOCATABLE :: vx(:,:), vc(:,:)
  ! QE_FEAT_MCPBE_DECL
  REAL(DP), ALLOCATABLE, TARGET :: mc_rho(:,:), mc_rc(:), mc_grho(:,:,:), mc_exc(:), mc_v(:,:), mc_h(:,:,:), mc_dh(:)
  COMPLEX(DP), ALLOCATABLE :: mc_rhog1(:)
  INTEGER, TARGET :: mc_nclamped
  INTEGER :: mc_is""",
    )
    patch_once(
        vor,
        "QE_FEAT_MCPBE_BODY",
        """  !$acc data copyin( rho_core, rhog_core, rho ) copyout( v )
  !$acc data copyin( rho%of_r, rho%of_g )""",
        """  CALL qe_accel_init_env()
  ! QE_FEAT_MCPBE_BODY: Smooth Variational Multicollinear PBE (MC-PBE) on GPU
  IF ( nspin == 4 .AND. domag .AND. qe_mc_pbe_enabled ) THEN
     ALLOCATE( mc_rho(dfftp_nnr, 4), mc_rc(dfftp_nnr), mc_grho(3, dfftp_nnr, 4) )
     ALLOCATE( mc_exc(dfftp_nnr), mc_v(dfftp_nnr, 4), mc_h(3, dfftp_nnr, 4), mc_dh(dfftp_nnr), mc_rhog1(ngm) )
     !$acc data copyin( rho_core, rhog_core, rho ) copyout( v )
     !$acc data copyin( rho%of_r, rho%of_g ) create( mc_rho, mc_rc, mc_grho, mc_exc, mc_v, mc_h, mc_dh, mc_rhog1 )
     !$acc parallel loop
     DO ir = 1, dfftp_nnr
        mc_rho(ir, 1) = rho%of_r(ir, 1)
        mc_rho(ir, 2) = rho%of_r(ir, 2)
        mc_rho(ir, 3) = rho%of_r(ir, 3)
        mc_rho(ir, 4) = rho%of_r(ir, 4)
        mc_rc(ir) = rho_core(ir)
     END DO
     !$acc parallel loop
     DO ir = 1, ngm
        mc_rhog1(ir) = rho%of_g(ir, 1) + rhog_core(ir)
     END DO
     CALL fft_gradient_g2r( dfftp, mc_rhog1, g, mc_grho(:,:,1) )
     DO mc_is = 2, 4
        CALL fft_gradient_g2r( dfftp, rho%of_g(:, mc_is), g, mc_grho(:,:,mc_is) )
     END DO
     mc_nclamped = 0
     !$acc host_data use_device( mc_rho, mc_rc, mc_grho, mc_exc, mc_v, mc_h )
     CALL qe_mc_pbe_eval_gpu( INT(dfftp_nnr, C_INT), &
          C_LOC(mc_rho(1,1)), C_LOC(mc_rc(1)), C_LOC(mc_grho(1,1,1)), &
          INT(qe_mc_xc_order, C_INT), INT(1, C_INT), &
          C_LOC(mc_exc(1)), C_LOC(mc_v(1,1)), C_LOC(mc_h(1,1,1)), C_LOC(mc_nclamped) )
     !$acc end host_data
     DO mc_is = 1, 4
        CALL fft_graddot( dfftp, mc_h(1, 1, mc_is), g, mc_dh )
        !$acc parallel loop
        DO ir = 1, dfftp_nnr
           v(ir, mc_is) = mc_v(ir, mc_is) - mc_dh(ir)
        END DO
     END DO
     !$acc parallel loop reduction(+:etxc, vtxc)
     DO ir = 1, dfftp_nnr
        etxc = etxc + mc_exc(ir)
        vtxc = vtxc + v(ir,1)*mc_rho(ir,1) + v(ir,2)*mc_rho(ir,2) + v(ir,3)*mc_rho(ir,3) + v(ir,4)*mc_rho(ir,4)
     END DO
     !$acc end data
     !$acc end data
     DEALLOCATE( mc_rho, mc_rc, mc_grho, mc_exc, mc_v, mc_h, mc_dh, mc_rhog1 )
     etxc = omega * etxc / DBLE( dfftp%nr1 * dfftp%nr2 * dfftp%nr3 )
     vtxc = omega * vtxc / DBLE( dfftp%nr1 * dfftp%nr2 * dfftp%nr3 )
     CALL mp_sum( vtxc, intra_bgrp_comm )
     CALL mp_sum( etxc, intra_bgrp_comm )
     CALL stop_clock( 'v_xc' )
     RETURN
  END IF
  !
  !$acc data copyin( rho_core, rhog_core, rho ) copyout( v )
  !$acc data copyin( rho%of_r, rho%of_g )""",
    )

    # 5. LR_Modules/dv_of_drho.f90: wire exact Dual-Jet MC-PBE linear-response kernel into dv_of_drho_xc!
    dvdr = qe_root / "LR_Modules" / "dv_of_drho.f90"
    patch_once(
        dvdr,
        "QE_FEAT_LR_MCPBE_USE",
        """  USE gc_lr,             ONLY : grho, dvxc_rr, dvxc_sr, dvxc_ss, dvxc_s
  USE eqv,               ONLY : dmuxc""",
        """  USE gc_lr,             ONLY : grho, dvxc_rr, dvxc_sr, dvxc_ss, dvxc_s
  USE eqv,               ONLY : dmuxc
  ! QE_FEAT_LR_MCPBE_USE
  USE, INTRINSIC :: ISO_C_BINDING, ONLY : C_INT, C_LOC
  USE gvect,             ONLY : ngm
  USE fft_rho,           ONLY : rho_r2g
  USE scf,               ONLY : rhog_core
  USE qe_gpu_accel_mod,  ONLY : qe_accel_init_env, qe_mc_pbe_enabled, qe_mc_xc_order, qe_mc_pbe_kernel_gpu""",
    )
    patch_once(
        dvdr,
        "QE_FEAT_LR_MCPBE_BODY",
        """  tpnnr = dfftp%nnr
  ALLOCATE(drhotot(dfftp%nnr, nspin_mag))""",
        """  tpnnr = dfftp%nnr
  CALL qe_accel_init_env()
  ! QE_FEAT_LR_MCPBE_BODY: exact Dual-Jet MC-PBE linear-response kernel for complex drho (Re + i Im)
  IF ( nspin_mag == 4 .AND. qe_mc_pbe_enabled .AND. PRESENT(drho) ) THEN
     CALL dv_of_drho_xc_mcpbe( dv, drho )
     RETURN
  END IF
  ALLOCATE(drhotot(dfftp%nnr, nspin_mag))""",
    )
    dv_text = dvdr.read_text()
    if "SUBROUTINE dv_of_drho_xc_mcpbe" not in dv_text:
        dv_text = dv_text.replace(
            "END MODULE dv_of_drho_lr",
            """
SUBROUTINE dv_of_drho_xc_mcpbe( dv, drho )
  USE, INTRINSIC :: ISO_C_BINDING, ONLY : C_INT, C_LOC
  USE kinds,            ONLY : DP
  USE fft_base,         ONLY : dfftp
  USE fft_rho,          ONLY : rho_r2g
  USE gvect,            ONLY : ngm, g
  USE scf,              ONLY : rho, rho_core, rhog_core
  USE qe_gpu_accel_mod, ONLY : qe_mc_xc_order, qe_mc_pbe_kernel_gpu
  IMPLICIT NONE
  COMPLEX(DP), INTENT(INOUT) :: dv(dfftp%nnr, 4)
  COMPLEX(DP), INTENT(IN)    :: drho(dfftp%nnr, 4)
  REAL(DP), ALLOCATABLE, TARGET :: rho0_r(:,:), grho0(:,:,:), dr_part(:,:), dgr_part(:,:,:)
  REAL(DP), ALLOCATABLE, TARGET :: dv_loc(:,:), dh_vec(:,:,:), div_h(:), dv_re(:,:), dv_im(:,:)
  COMPLEX(DP), ALLOCATABLE :: rhog1(:), drhog(:,:)
  INTEGER :: nnr, is, ir, ig, ipart

  nnr = dfftp%nnr
  ALLOCATE( rho0_r(nnr, 4), grho0(3, nnr, 4), dr_part(nnr, 4), dgr_part(3, nnr, 4) )
  ALLOCATE( dv_loc(nnr, 4), dh_vec(3, nnr, 4), div_h(nnr), dv_re(nnr, 4), dv_im(nnr, 4) )
  ALLOCATE( rhog1(ngm), drhog(ngm, 4) )

  rho0_r = rho%of_r(:, 1:4)
  !$acc data copyin(rho%of_g, rhog_core) create(rhog1) copyout(grho0)
  !$acc parallel loop
  DO ig = 1, ngm
     rhog1(ig) = rho%of_g(ig, 1) + rhog_core(ig)
  END DO
  CALL fft_gradient_g2r( dfftp, rhog1, g, grho0(:,:,1) )
  DO is = 2, 4
     CALL fft_gradient_g2r( dfftp, rho%of_g(:, is), g, grho0(:,:,is) )
  END DO
  !$acc end data

  !$acc update self(drho)
  DO ipart = 1, 2
     IF ( ipart == 1 ) THEN
        dr_part = DBLE(drho)
     ELSE
        dr_part = AIMAG(drho)
     END IF
     IF ( MAXVAL(ABS(dr_part)) < 1.0E-30_DP ) THEN
        IF ( ipart == 1 ) dv_re = 0.0_DP
        IF ( ipart == 2 ) dv_im = 0.0_DP
        CYCLE
     END IF
     CALL rho_r2g( dfftp, dr_part, drhog )
     !$acc data copyin(rho0_r, rho_core, grho0, dr_part, drhog) create(dgr_part, dv_loc, dh_vec, div_h)
     DO is = 1, 4
        CALL fft_gradient_g2r( dfftp, drhog(:, is), g, dgr_part(:,:,is) )
     END DO
     !$acc host_data use_device(rho0_r, rho_core, grho0, dr_part, dgr_part, dv_loc, dh_vec)
     CALL qe_mc_pbe_kernel_gpu( INT(nnr, C_INT), &
          C_LOC(rho0_r(1,1)), C_LOC(rho_core(1)), C_LOC(grho0(1,1,1)), &
          C_LOC(dr_part(1,1)), C_LOC(dgr_part(1,1,1)), &
          INT(qe_mc_xc_order, C_INT), INT(1, C_INT), &
          C_LOC(dv_loc(1,1)), C_LOC(dh_vec(1,1,1)) )
     !$acc end host_data
     DO is = 1, 4
        CALL fft_graddot( dfftp, dh_vec(1, 1, is), g, div_h )
        !$acc parallel loop
        DO ir = 1, nnr
           dv_loc(ir, is) = dv_loc(ir, is) - div_h(ir)
        END DO
     END DO
     !$acc update self(dv_loc)
     !$acc end data
     IF ( ipart == 1 ) dv_re = dv_loc
     IF ( ipart == 2 ) dv_im = dv_loc
  END DO

  dv(:, 1:4) = CMPLX(dv_re, dv_im, KIND=DP)
  !$acc update device(dv)
  DEALLOCATE( rho0_r, grho0, dr_part, dgr_part, dv_loc, dh_vec, div_h, dv_re, dv_im, rhog1, drhog )
END SUBROUTINE dv_of_drho_xc_mcpbe

END MODULE dv_of_drho_lr""",
        )
        dvdr.write_text(dv_text)
        print(f"[ok]   added dv_of_drho_xc_mcpbe to {dvdr}")

    # 6. PW/src/h_psi.f90: add open-core 4f rank-14 Pauli shift hook right after vhpsi
    hpsi = qe_root / "PW" / "src" / "h_psi.f90"
    patch_once(
        hpsi,
        "QE_FEAT_OPENCORE_HPSI_USE",
        """  USE qe_gpu_wrappers,         ONLY: qe_call_nonlocal_tiled_nc""",
        """  USE qe_gpu_wrappers,         ONLY: qe_call_nonlocal_tiled_nc
  ! QE_FEAT_OPENCORE_HPSI_USE
  USE qe_opencore_4f_mod,      ONLY: opencore_4f_h_psi""",
    )
    patch_once(
        hpsi,
        "QE_FEAT_OPENCORE_HPSI_CALL",
        """  IF ( lda_plus_u ) CALL vhpsi( lda, n, m, psi, hpsi )""",
        """  IF ( lda_plus_u ) CALL vhpsi( lda, n, m, psi, hpsi )
  ! QE_FEAT_OPENCORE_HPSI_CALL: rank-14 SO(3)xSU(2)-invariant Pauli orthogonalization shift
  CALL opencore_4f_h_psi( lda, n, m, psi, hpsi )""",
    )

    # 7. PW/src/electrons.f90: call opencore_4f_post_scf() and run_k1_dfpt() after converged SCF
    el = qe_root / "PW" / "src" / "electrons.f90"
    patch_once(
        el,
        "QE_FEAT_ELECTRONS_USE",
        """  USE control_flags,        ONLY : lforce, tstress ! QE_GPU_ACCEL_ELECTRONS_LFORCE""",
        """  USE control_flags,        ONLY : lforce, tstress ! QE_GPU_ACCEL_ELECTRONS_LFORCE
  ! QE_FEAT_ELECTRONS_USE
  USE qe_gpu_accel_mod,     ONLY : qe_k1_dfpt_enabled, qe_opencore_4f_enabled
  USE qe_k1_dfpt_mod,       ONLY : run_k1_dfpt
  USE qe_opencore_4f_mod,   ONLY : opencore_4f_post_scf""",
    )
    patch_once(
        el,
        "QE_FEAT_ELECTRONS_POSTSCF",
        """  IF ( io_level > 0 .OR. lforce .OR. tstress ) CALL qe_flush_evc_cache_to_buffer()""",
        """  IF ( io_level > 0 .OR. lforce .OR. tstress ) CALL qe_flush_evc_cache_to_buffer()
  ! QE_FEAT_ELECTRONS_POSTSCF: open-core 4f export & single-orientation K1 DFPT driver
  IF ( conv_elec .AND. qe_opencore_4f_enabled ) CALL opencore_4f_post_scf()
  IF ( conv_elec .AND. qe_k1_dfpt_enabled ) CALL run_k1_dfpt()""",
    )

    # 8. PW/src/clean_pw.f90: release open-core 4f buffers cleanly
    cpw = qe_root / "PW" / "src" / "clean_pw.f90"
    patch_once(
        cpw,
        "QE_FEAT_CLEAN_OPENCORE",
        """  USE qe_gpu_accel_mod,     ONLY : qe_vkb_sp, qe_tiled_vkb_active, qe_evc_cache_reset""",
        """  USE qe_gpu_accel_mod,     ONLY : qe_vkb_sp, qe_tiled_vkb_active, qe_evc_cache_reset
  ! QE_FEAT_CLEAN_OPENCORE
  USE qe_opencore_4f_mod,   ONLY : opencore_4f_clean""",
    )
    patch_once(
        cpw,
        "QE_FEAT_CLEAN_OPENCORE_CALL",
        """  CALL qe_evc_cache_reset()""",
        """  CALL qe_evc_cache_reset()
  CALL opencore_4f_clean() ! QE_FEAT_CLEAN_OPENCORE_CALL""",
    )

    # 9. PW/src/setup.f90: apply spherical open-core 4f UPF patch BEFORE zv/nelec/init_run
    setup_f = qe_root / "PW" / "src" / "setup.f90"
    patch_once(
        setup_f,
        "QE_FEAT_SETUP_OPENCORE_USE",
        """  USE uspp_param,         ONLY : upf""",
        """  USE uspp_param,         ONLY : upf
  ! QE_FEAT_SETUP_OPENCORE_USE
  USE qe_opencore_4f_mod, ONLY : opencore_4f_modify_upf""",
    )
    patch_once(
        setup_f,
        "QE_FEAT_SETUP_OPENCORE_CALL",
        """  ! ... Compute the ionic charge for each atom type and the total ionic charge
  !
  zv(1:ntyp) = upf(1:ntyp)%zp""",
        """  ! QE_FEAT_SETUP_OPENCORE_CALL: freeze spherical 4f core into vloc/NLCC/Z_val before nelec
  CALL opencore_4f_modify_upf()
  !
  ! ... Compute the ionic charge for each atom type and the total ionic charge
  !
  zv(1:ntyp) = upf(1:ntyp)%zp""",
    )

    # 10. PW/src/symm_base.f90: filter magnetic symmetries to exact G_{+t} tilt subgroup when l_k1_dfpt=.true.
    symm_f = qe_root / "PW" / "src" / "symm_base.f90"
    patch_once(
        symm_f,
        "QE_FEAT_SYMM_K1_USE",
        """   SUBROUTINE find_sym( nat, tau, ityp, magnetic_sym, m_loc, no_z_inv )
     !-----------------------------------------------------------------------
     !! This routine finds the point group of the crystal, by eliminating
     !! the symmetries of the Bravais lattice which are not allowed
     !! by the atomic positions (or by the magnetization if present).
     !
     IMPLICIT NONE""",
        """   SUBROUTINE find_sym( nat, tau, ityp, magnetic_sym, m_loc, no_z_inv )
     !-----------------------------------------------------------------------
     !! This routine finds the point group of the crystal, by eliminating
     !! the symmetries of the Bravais lattice which are not allowed
     !! by the atomic positions (or by the magnetization if present).
     ! QE_FEAT_SYMM_K1_USE
     USE qe_gpu_accel_mod, ONLY : qe_k1_dfpt_enabled, qe_k1_rot_axis
     IMPLICIT NONE""",
    )
    patch_once(
        symm_f,
        "QE_FEAT_SYMM_K1_DECL",
        """     INTEGER :: i
     LOGICAL :: sym(48)""",
        """     ! QE_FEAT_SYMM_K1_DECL
     INTEGER :: i, k1_na
     LOGICAL :: sym(48)
     REAL(DP) :: k1_nhat(3), k1_mtilt(3, nat)""",
    )
    patch_once(
        symm_f,
        "QE_FEAT_SYMM_K1_FILTER",
        """       ! ... Here we check for magnetic symmetries
       IF ( magnetic_sym ) THEN
          CALL sgam_at_mag( nat, m_loc, sym )""",
        """       ! ... Here we check for magnetic symmetries
       ! QE_FEAT_SYMM_K1_FILTER: when K1-DFPT is active, preserve exact G_{+t} subgroup
       IF ( magnetic_sym ) THEN
          IF ( qe_k1_dfpt_enabled ) THEN
             k1_nhat = qe_k1_rot_axis / MAX(SQRT(SUM(qe_k1_rot_axis**2)), 1.0E-15_DP)
             DO k1_na = 1, nat
                k1_mtilt(1, k1_na) = m_loc(1, k1_na) + 0.37123_DP * (k1_nhat(2)*m_loc(3,k1_na) - k1_nhat(3)*m_loc(2,k1_na))
                k1_mtilt(2, k1_na) = m_loc(2, k1_na) + 0.37123_DP * (k1_nhat(3)*m_loc(1,k1_na) - k1_nhat(1)*m_loc(3,k1_na))
                k1_mtilt(3, k1_na) = m_loc(3, k1_na) + 0.37123_DP * (k1_nhat(1)*m_loc(2,k1_na) - k1_nhat(2)*m_loc(1,k1_na))
             END DO
             CALL sgam_at_mag( nat, k1_mtilt, sym )
          ELSE
             CALL sgam_at_mag( nat, m_loc, sym )
          END IF""",
    )

    print("ALL Steps 5, 6, 7 physics feature patches applied cleanly!")


if __name__ == "__main__":
    main()
