#!/usr/bin/env python3
"""Port GPU exxinit and batched device vexx to noncollinear+SOC (norm-conserving) in PW/src/exx_bp.f90."""

from __future__ import annotations

import sys
from pathlib import Path


def replace_once(src: str, old: str, new: str, label: str) -> str:
    c = src.count(old)
    if c != 1:
        raise RuntimeError(f"{label}: expected 1 match, got {c}")
    print(f"[ok] {label}")
    return src.replace(old, new, 1)


def main() -> None:
    p = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/opt/qe-unified/PW/src/exx_bp.f90")
    s = p.read_text()

    if "vexx_fast_main_nc_dp" in s:
        print("[skip] already patched:", p)
        return

    # -----------------------------------------------------------------------
    # PART 1: Noncollinear + SOC GPU exxinit_bp (2D batched spinor+symmetry fill)
    # -----------------------------------------------------------------------
    s = replace_once(
        s,
        "    ! device-side fill of exxbuff (collinear, one FFT process, one pool, no localization)\n"
        "    LOGICAL :: gpu_fill\n"
        "    CHARACTER(LEN=96) :: fill_why\n"
        "#if defined(__CUDA)\n"
        "    COMPLEX(DP), ALLOCATABLE :: temppsic_d(:), evc_exx_d(:,:)\n"
        "    INTEGER, ALLOCATABLE :: rir_d(:,:)\n"
        "    INTEGER, POINTER :: nlt_d(:), nlmt_d(:)\n"
        "    INTEGER :: jb1, jb2\n"
        "    attributes(DEVICE) :: temppsic_d, evc_exx_d, rir_d, nlt_d, nlmt_d\n"
        "#endif\n",
        "    ! device-side fill of exxbuff (collinear & noncollinear+SOC, one FFT process, one pool, no localization)\n"
        "    LOGICAL :: gpu_fill, nc_env_off\n"
        "    CHARACTER(LEN=96) :: fill_why\n"
        "    CHARACTER(LEN=16) :: nc_env_val\n"
        "    INTEGER :: nc_env_len, nc_env_stat\n"
        "#if defined(__CUDA)\n"
        "    COMPLEX(DP), ALLOCATABLE :: temppsic_d(:), temppsic_nc_d(:,:), evc_exx_d(:,:)\n"
        "    INTEGER, ALLOCATABLE :: rir_d(:,:)\n"
        "    INTEGER, POINTER :: nlt_d(:), nlmt_d(:)\n"
        "    INTEGER :: jb1, jb2, n_k_sym, jj, jr, cur_ikq, cur_isym, cur_sgn\n"
        "    INTEGER, ALLOCATABLE :: nc_ikq_h(:), nc_isym_h(:), nc_sgn_h(:)\n"
        "    INTEGER, ALLOCATABLE :: nc_ikq_d(:), nc_isym_d(:), nc_sgn_d(:)\n"
        "    COMPLEX(DP), ALLOCATABLE :: nc_u_h(:,:), nc_u_d(:,:)\n"
        "    COMPLEX(DP) :: p1_nc, p2_nc\n"
        "    attributes(DEVICE) :: temppsic_d, temppsic_nc_d, evc_exx_d, rir_d, nlt_d, nlmt_d, &\n"
        "                          nc_ikq_d, nc_isym_d, nc_sgn_d, nc_u_d\n"
        "#endif\n",
        "exxinit_bp device declarations",
    )

    s = replace_once(
        s,
        "    gpu_fill = .FALSE.\n"
        "#if defined(__CUDA)\n"
        "    gpu_fill = use_gpu .AND. (.NOT. noncolin) .AND. (local_thr <= 0.0_DP) .AND. &\n"
        "               (dfftt%nproc == 1) .AND. (npool == 1) .AND. (nrxxs == nxxs)\n"
        "    IF (gpu_fill) THEN\n"
        "       ALLOCATE( temppsic_d(nrxxs), evc_exx_d(SIZE(evc_exx,1),SIZE(evc_exx,2)) )\n"
        "       nlt_d => dfftt%nl_d\n"
        "       IF (gamma_only) THEN\n"
        "          ! no symmetry table at Gamma (exx_set_symm is not called)\n"
        "          nlmt_d => dfftt%nlm_d\n"
        "          ALLOCATE( rir_d(1,1) )\n"
        "       ELSE\n"
        "          ALLOCATE( rir_d(nxxs,nsym) )\n"
        "          rir_d = rir\n"
        "       ENDIF\n"
        "    ENDIF\n"
        "#endif\n",
        "    gpu_fill = .FALSE.\n"
        "    nc_env_off = .FALSE.\n"
        "#if defined(__CUDA)\n"
        "    IF (noncolin) THEN\n"
        "       CALL GET_ENVIRONMENT_VARIABLE( 'QE_EXX_FAST', nc_env_val, nc_env_len, nc_env_stat )\n"
        "       IF (nc_env_stat == 0 .AND. nc_env_len > 0 .AND. (nc_env_val(1:1) == '0' .OR. p14_is_off(nc_env_val))) nc_env_off = .TRUE.\n"
        "       CALL GET_ENVIRONMENT_VARIABLE( 'QE_EXX_NC_FAST', nc_env_val, nc_env_len, nc_env_stat )\n"
        "       IF (nc_env_stat == 0 .AND. nc_env_len > 0 .AND. (nc_env_val(1:1) == '0' .OR. p14_is_off(nc_env_val))) nc_env_off = .TRUE.\n"
        "    ENDIF\n"
        "    gpu_fill = use_gpu .AND. (.NOT. (noncolin .AND. (gamma_only .OR. nc_env_off))) .AND. (local_thr <= 0.0_DP) .AND. &\n"
        "               (dfftt%nproc == 1) .AND. (npool == 1) .AND. (nrxxs == nxxs)\n"
        "    IF (gpu_fill) THEN\n"
        "       IF (noncolin) THEN\n"
        "          ALLOCATE( temppsic_nc_d(nrxxs, npol), evc_exx_d(SIZE(evc_exx,1),SIZE(evc_exx,2)) )\n"
        "          ALLOCATE( nc_ikq_h(nkqs), nc_isym_h(nkqs), nc_sgn_h(nkqs), nc_u_h(4,nkqs) )\n"
        "          ALLOCATE( nc_ikq_d(nkqs), nc_isym_d(nkqs), nc_sgn_d(nkqs), nc_u_d(4,nkqs) )\n"
        "       ELSE\n"
        "          ALLOCATE( temppsic_d(nrxxs), evc_exx_d(SIZE(evc_exx,1),SIZE(evc_exx,2)) )\n"
        "       ENDIF\n"
        "       nlt_d => dfftt%nl_d\n"
        "       IF (gamma_only) THEN\n"
        "          ! no symmetry table at Gamma (exx_set_symm is not called)\n"
        "          nlmt_d => dfftt%nlm_d\n"
        "          ALLOCATE( rir_d(1,1) )\n"
        "       ELSE\n"
        "          ALLOCATE( rir_d(nxxs,nsym) )\n"
        "          rir_d = rir\n"
        "       ENDIF\n"
        "    ENDIF\n"
        "#endif\n",
        "exxinit_bp gpu_fill enable for noncolin",
    )

    s = replace_once(
        s,
        "       ELSE IF_GAMMA_ONLY\n"
        "          !\n"
        "          npw = ngk (ik)\n"
        "          IBND_LOOP_K : &\n",
        "       ELSE IF_GAMMA_ONLY\n"
        "          !\n"
        "          npw = ngk (ik)\n"
        "#if defined(__CUDA)\n"
        "          IF (noncolin .AND. gpu_fill) THEN\n"
        "             n_k_sym = 0\n"
        "             DO ikq = 1, nkqs\n"
        "                IF (index_xk(ikq) /= current_ik) CYCLE\n"
        "                n_k_sym = n_k_sym + 1\n"
        "                isym = ABS(index_sym(ikq))\n"
        "                nc_ikq_h(n_k_sym)  = ikq\n"
        "                nc_isym_h(n_k_sym) = isym\n"
        "                nc_sgn_h(n_k_sym)  = MERGE(1, -1, index_sym(ikq) > 0)\n"
        "                nc_u_h(1, n_k_sym) = CONJG(d_spin(1,1,isym))\n"
        "                nc_u_h(2, n_k_sym) = CONJG(d_spin(2,1,isym))\n"
        "                nc_u_h(3, n_k_sym) = CONJG(d_spin(1,2,isym))\n"
        "                nc_u_h(4, n_k_sym) = CONJG(d_spin(2,2,isym))\n"
        "             ENDDO\n"
        "             IF (n_k_sym > 0) THEN\n"
        "                nc_ikq_d(1:n_k_sym)  = nc_ikq_h(1:n_k_sym)\n"
        "                nc_isym_d(1:n_k_sym) = nc_isym_h(1:n_k_sym)\n"
        "                nc_sgn_d(1:n_k_sym)  = nc_sgn_h(1:n_k_sym)\n"
        "                nc_u_d(:, 1:n_k_sym) = nc_u_h(:, 1:n_k_sym)\n"
        "             ENDIF\n"
        "          ENDIF\n"
        "#endif\n"
        "          IBND_LOOP_K : &\n",
        "exxinit_bp pre-gather per-k symmetry list for noncolin GPU fill",
    )

    s = replace_once(
        s,
        "             IF (noncolin) THEN\n"
        "!$omp parallel do default(shared) private(ir) firstprivate(nrxxs)\n"
        "                DO ir = 1, nrxxs\n"
        "                   temppsic_nc(ir,1) = ( 0._DP, 0._DP )\n"
        "                   temppsic_nc(ir,2) = ( 0._DP, 0._DP )\n"
        "                ENDDO\n",
        "             IF (noncolin .AND. gpu_fill) THEN\n"
        "#if defined(__CUDA)\n"
        "                temppsic_nc_d = ( 0._DP, 0._DP )\n"
        "                !$cuf kernel do (1)\n"
        "                DO ig = 1, npw\n"
        "                   temppsic_nc_d( nlt_d(igk_exx_d(ig,ik)), 1 ) = evc_exx_d(ig,      ibnd-iexx_start+1)\n"
        "                   temppsic_nc_d( nlt_d(igk_exx_d(ig,ik)), 2 ) = evc_exx_d(ig+npwx, ibnd-iexx_start+1)\n"
        "                ENDDO\n"
        "                CALL invfft( 'Wave', temppsic_nc_d(:,1), dfftt )\n"
        "                CALL invfft( 'Wave', temppsic_nc_d(:,2), dfftt )\n"
        "                IF (n_k_sym > 0) THEN\n"
        "                   !$cuf kernel do (2)\n"
        "                   DO jj = 1, n_k_sym\n"
        "                      DO ir = 1, nrxxs\n"
        "                         cur_ikq  = nc_ikq_d(jj)\n"
        "                         cur_isym = nc_isym_d(jj)\n"
        "                         cur_sgn  = nc_sgn_d(jj)\n"
        "                         jr = rir_d(ir, cur_isym)\n"
        "                         p1_nc = nc_u_d(1,jj) * temppsic_nc_d(jr,1) + nc_u_d(2,jj) * temppsic_nc_d(jr,2)\n"
        "                         p2_nc = nc_u_d(3,jj) * temppsic_nc_d(jr,1) + nc_u_d(4,jj) * temppsic_nc_d(jr,2)\n"
        "                         IF (cur_sgn > 0) THEN\n"
        "                            exxbuff_d(ir,       ibnd, cur_ikq) = p1_nc\n"
        "                            exxbuff_d(ir+nrxxs, ibnd, cur_ikq) = p2_nc\n"
        "                         ELSE\n"
        "                            exxbuff_d(ir,       ibnd, cur_ikq) =  CONJG(p2_nc)\n"
        "                            exxbuff_d(ir+nrxxs, ibnd, cur_ikq) = -CONJG(p1_nc)\n"
        "                         ENDIF\n"
        "                      ENDDO\n"
        "                   ENDDO\n"
        "                ENDIF\n"
        "                CYCLE\n"
        "#endif\n"
        "             ELSE IF (noncolin) THEN\n"
        "!$omp parallel do default(shared) private(ir) firstprivate(nrxxs)\n"
        "                DO ir = 1, nrxxs\n"
        "                   temppsic_nc(ir,1) = ( 0._DP, 0._DP )\n"
        "                   temppsic_nc(ir,2) = ( 0._DP, 0._DP )\n"
        "                ENDDO\n",
        "exxinit_bp fused GPU noncolin scatter + invfft + 2D spinor rotation",
    )

    s = replace_once(
        s,
        "       DEALLOCATE( temppsic_d, rir_d, evc_exx_d )\n",
        "       IF (noncolin) THEN\n"
        "          DEALLOCATE( temppsic_nc_d, nc_ikq_h, nc_isym_h, nc_sgn_h, nc_u_h, nc_ikq_d, nc_isym_d, nc_sgn_d, nc_u_d )\n"
        "       ELSE\n"
        "          DEALLOCATE( temppsic_d )\n"
        "       ENDIF\n"
        "       DEALLOCATE( rir_d, evc_exx_d )\n",
        "exxinit_bp deallocate noncolin device buffers",
    )

    s = replace_once(
        s,
        "       IF ( gpu_fill ) THEN\n"
        '          WRITE( stdout, \'(5X,"EXX-GPU: exxinit fills the orbital buffer on the device")\' )\n'
        "       ELSE\n"
        "          fill_why = ''\n"
        "          IF ( noncolin ) fill_why = TRIM(fill_why) // ' noncolinear'\n",
        "       IF ( gpu_fill ) THEN\n"
        "          IF ( noncolin ) THEN\n"
        '             WRITE( stdout, \'(5X,"EXX-GPU: exxinit fills the orbital buffer on the device (noncollinear+SOC)")\' )\n'
        "          ELSE\n"
        '             WRITE( stdout, \'(5X,"EXX-GPU: exxinit fills the orbital buffer on the device")\' )\n'
        "          ENDIF\n"
        "       ELSE\n"
        "          fill_why = ''\n"
        "          IF ( noncolin .AND. nc_env_off ) fill_why = TRIM(fill_why) // ' QE_EXX_NC_FAST=0'\n"
        "          IF ( noncolin .AND. gamma_only ) fill_why = TRIM(fill_why) // ' noncolin-gamma'\n",
        "exxinit_bp banner update",
    )

    # -----------------------------------------------------------------------
    # PART 2: Batched GPU vexx_bp_k_gpu_fast for Noncollinear + SOC (NC pseudos)
    # -----------------------------------------------------------------------
    s = replace_once(
        s,
        "    vexx_fast_path = use_gpu .AND. (.NOT. env_off) .AND. (.NOT. p15_fast_disabled) .AND. (.NOT. gamma_only) .AND. (.NOT. noncolin) &\n",
        "    IF ( noncolin ) THEN\n"
        "       CALL GET_ENVIRONMENT_VARIABLE( 'QE_EXX_NC_FAST', val, lenv, stat )\n"
        "       IF ( stat == 0 .AND. lenv > 0 .AND. ( val(1:1) == '0' .OR. p14_is_off( val ) ) ) env_off = .TRUE.\n"
        "    ENDIF\n"
        "    vexx_fast_path = use_gpu .AND. (.NOT. env_off) .AND. (.NOT. p15_fast_disabled) .AND. (.NOT. gamma_only) .AND. (.NOT. (noncolin .AND. okvan)) &\n",
        "vexx_fast_path enable noncolin NC",
    )

    s = replace_once(
        s,
        "       IF ( vexx_fast_path ) THEN\n"
        '          WRITE( stdout, \'(5X,"EXX-GPU: vexx takes the batched fast path (P4/P6); QE_EXX_SP mode ",I0)\' ) p6_sp_mode\n',
        "       IF ( vexx_fast_path ) THEN\n"
        "          IF ( noncolin ) THEN\n"
        '             WRITE( stdout, \'(5X,"EXX-GPU: vexx takes the batched fast path (noncollinear+SOC); QE_EXX_SP mode ",I0)\' ) p6_sp_mode\n'
        "          ELSE\n"
        '             WRITE( stdout, \'(5X,"EXX-GPU: vexx takes the batched fast path (P4/P6); QE_EXX_SP mode ",I0)\' ) p6_sp_mode\n'
        "          ENDIF\n",
        "vexx_fast_path banner for noncolin",
    )

    s = replace_once(
        s,
        "          IF ( noncolin ) why = TRIM(why) // ' noncolin'\n",
        "          IF ( noncolin .AND. okvan ) why = TRIM(why) // ' noncolin-uspp'\n",
        "vexx_fast_path fallback reason",
    )

    nc_mains = """  !-----------------------------------------------------------------------
  SUBROUTINE vexx_fast_main_nc_dp( nrxxs, nbuf, nkqs, ebuf, m, psic, nocc, nqs, ikq, facb, xocc, &
                                   npairs, pblk, rhoc, res, plan_full, plan_tail, omega_inv, scale )
  !-----------------------------------------------------------------------
    !! Noncollinear+SOC batched GPU exchange operator (double precision):
    !!   rho_{j,i}(r) = (conjg(phi_{j,1})*psi_{i,1} + conjg(phi_{j,2})*psi_{i,2}) / omega
    !!   v_{j,i}(r)   = IFFT[ V_C(k-k'+G) * occ_{j,k+q}/N_q * FFT[rho_{j,i}] ]
    !!   res_{i,s}(r) += sum_{q,j} v_{j,i}(r) * phi_{j,s}(r),  s = 1, 2
    USE cufft
    IMPLICIT NONE
    INTEGER, INTENT(IN) :: nrxxs, nbuf, nkqs, m, nocc, nqs, npairs, pblk, plan_full, plan_tail
    COMPLEX(DP), DEVICE, INTENT(IN) :: ebuf(nrxxs*2,nbuf,nkqs), psic(nrxxs,m*2)
    INTEGER, DEVICE, INTENT(IN) :: ikq(nqs)
    REAL(DP), DEVICE, INTENT(IN) :: facb(nrxxs,nqs), xocc(nocc,nqs)
    COMPLEX(DP), DEVICE, INTENT(INOUT) :: rhoc(nrxxs,pblk), res(nrxxs,m*2)
    REAL(DP), INTENT(IN) :: omega_inv, scale
    INTEGER :: ibnd, p0, np_, ip, ir, ipg, iq, jb, plan, istat, ikq_cur
    COMPLEX(DP) :: acc1, acc2, vloc
    !
    DO ibnd = 1, m
       DO p0 = 1, npairs, pblk
          np_ = MIN( pblk, npairs - p0 + 1 )
          plan = plan_full
          IF ( np_ /= pblk ) plan = plan_tail
          !$cuf kernel do (2)
          DO ip = 1, np_
             DO ir = 1, nrxxs
                ipg = p0 + ip - 1
                iq  = (ipg-1)/nocc + 1
                jb  = MOD(ipg-1,nocc) + 1
                ikq_cur = ikq(iq)
                rhoc(ir,ip) = ( CONJG( ebuf(ir,       jb, ikq_cur) ) * psic(ir, ibnd) + &
                                CONJG( ebuf(ir+nrxxs, jb, ikq_cur) ) * psic(ir, m + ibnd) ) * omega_inv
             ENDDO
          ENDDO
          istat = cufftExecZ2Z( plan, rhoc(1,1), rhoc(1,1), CUFFT_FORWARD )
          IF ( istat /= 0 ) CALL errore( 'vexx_bp_k_gpu_fast', 'cuFFT exec failed (NC DP fwd)', ABS(istat) )
          !$cuf kernel do (2)
          DO ip = 1, np_
             DO ir = 1, nrxxs
                ipg = p0 + ip - 1
                iq  = (ipg-1)/nocc + 1
                jb  = MOD(ipg-1,nocc) + 1
                rhoc(ir,ip) = rhoc(ir,ip) * ( facb(ir,iq) * xocc(jb,iq) * scale )
             ENDDO
          ENDDO
          istat = cufftExecZ2Z( plan, rhoc(1,1), rhoc(1,1), CUFFT_INVERSE )
          IF ( istat /= 0 ) CALL errore( 'vexx_bp_k_gpu_fast', 'cuFFT exec failed (NC DP inv)', ABS(istat) )
          !$cuf kernel do (1)
          DO ir = 1, nrxxs
             acc1 = ( 0.0_DP, 0.0_DP )
             acc2 = ( 0.0_DP, 0.0_DP )
             DO ip = 1, np_
                ipg = p0 + ip - 1
                iq  = (ipg-1)/nocc + 1
                jb  = MOD(ipg-1,nocc) + 1
                ikq_cur = ikq(iq)
                vloc = rhoc(ir,ip)
                acc1 = acc1 + vloc * ebuf(ir,       jb, ikq_cur)
                acc2 = acc2 + vloc * ebuf(ir+nrxxs, jb, ikq_cur)
             ENDDO
             res(ir, ibnd)     = res(ir, ibnd)     + acc1
             res(ir, m + ibnd) = res(ir, m + ibnd) + acc2
          ENDDO
       ENDDO
    ENDDO
  END SUBROUTINE vexx_fast_main_nc_dp
  !
  !-----------------------------------------------------------------------
  SUBROUTINE vexx_fast_main_nc_sp( nrxxs, nbuf, nkqs, ebuf, m, psic, nocc, nqs, ikq, facb, xocc, &
                                   npairs, pblk, rhoc, res, plan_full, plan_tail, omega_inv, scale )
  !-----------------------------------------------------------------------
    !! Noncollinear+SOC batched GPU exchange operator (single-precision pair FFTs, FP64 accumulation).
    USE cufft
    IMPLICIT NONE
    INTEGER, INTENT(IN) :: nrxxs, nbuf, nkqs, m, nocc, nqs, npairs, pblk, plan_full, plan_tail
    COMPLEX(DP), DEVICE, INTENT(IN) :: ebuf(nrxxs*2,nbuf,nkqs), psic(nrxxs,m*2)
    INTEGER, DEVICE, INTENT(IN) :: ikq(nqs)
    REAL(DP), DEVICE, INTENT(IN) :: facb(nrxxs,nqs), xocc(nocc,nqs)
    COMPLEX(4), DEVICE, INTENT(INOUT) :: rhoc(nrxxs,pblk)
    COMPLEX(DP), DEVICE, INTENT(INOUT) :: res(nrxxs,m*2)
    REAL(DP), INTENT(IN) :: omega_inv, scale
    INTEGER :: ibnd, p0, np_, ip, ir, ipg, iq, jb, plan, istat, ikq_cur
    COMPLEX(DP) :: acc1, acc2, vloc
    !
    DO ibnd = 1, m
       DO p0 = 1, npairs, pblk
          np_ = MIN( pblk, npairs - p0 + 1 )
          plan = plan_full
          IF ( np_ /= pblk ) plan = plan_tail
          !$cuf kernel do (2)
          DO ip = 1, np_
             DO ir = 1, nrxxs
                ipg = p0 + ip - 1
                iq  = (ipg-1)/nocc + 1
                jb  = MOD(ipg-1,nocc) + 1
                ikq_cur = ikq(iq)
                rhoc(ir,ip) = CMPLX( ( CONJG( ebuf(ir,       jb, ikq_cur) ) * psic(ir, ibnd) + &
                                       CONJG( ebuf(ir+nrxxs, jb, ikq_cur) ) * psic(ir, m + ibnd) ) * omega_inv, KIND=4 )
             ENDDO
          ENDDO
          istat = cufftExecC2C( plan, rhoc(1,1), rhoc(1,1), CUFFT_FORWARD )
          IF ( istat /= 0 ) CALL errore( 'vexx_bp_k_gpu_fast', 'cuFFT exec failed (NC SP fwd)', ABS(istat) )
          !$cuf kernel do (2)
          DO ip = 1, np_
             DO ir = 1, nrxxs
                ipg = p0 + ip - 1
                iq  = (ipg-1)/nocc + 1
                jb  = MOD(ipg-1,nocc) + 1
                rhoc(ir,ip) = rhoc(ir,ip) * REAL( facb(ir,iq) * xocc(jb,iq) * scale, KIND=4 )
             ENDDO
          ENDDO
          istat = cufftExecC2C( plan, rhoc(1,1), rhoc(1,1), CUFFT_INVERSE )
          IF ( istat /= 0 ) CALL errore( 'vexx_bp_k_gpu_fast', 'cuFFT exec failed (NC SP inv)', ABS(istat) )
          !$cuf kernel do (1)
          DO ir = 1, nrxxs
             acc1 = ( 0.0_DP, 0.0_DP )
             acc2 = ( 0.0_DP, 0.0_DP )
             DO ip = 1, np_
                ipg = p0 + ip - 1
                iq  = (ipg-1)/nocc + 1
                jb  = MOD(ipg-1,nocc) + 1
                ikq_cur = ikq(iq)
                vloc = CMPLX( rhoc(ir,ip), KIND=DP )
                acc1 = acc1 + vloc * ebuf(ir,       jb, ikq_cur)
                acc2 = acc2 + vloc * ebuf(ir+nrxxs, jb, ikq_cur)
             ENDDO
             res(ir, ibnd)     = res(ir, ibnd)     + acc1
             res(ir, m + ibnd) = res(ir, m + ibnd) + acc2
          ENDDO
       ENDDO
    ENDDO
  END SUBROUTINE vexx_fast_main_nc_sp
  !
"""

    s = replace_once(
        s,
        "  END SUBROUTINE vexx_fast_main_sp\n  !\n",
        "  END SUBROUTINE vexx_fast_main_sp\n  !\n" + nc_mains,
        "add vexx_fast_main_nc_dp and vexx_fast_main_nc_sp",
    )

    s = replace_once(
        s,
        "    IF ( .NOT. ALLOCATED(p6_psic_d) )                p15_need = p15_need + 48_8 * INT(nrxxs,8) * INT(m,8)\n",
        "    IF ( .NOT. ALLOCATED(p6_psic_d) )                p15_need = p15_need + 48_8 * INT(nrxxs,8) * INT(m*npol,8)\n",
        "vexx_bp_k_gpu_fast p15_need for npol",
    )

    s = replace_once(
        s,
        "    IF ( ALLOCATED(p6_psic_d) ) THEN\n"
        "       IF ( SIZE(p6_psic_d,1) /= nrxxs .OR. SIZE(p6_psic_d,2) /= m ) DEALLOCATE( p6_psic_d, p6_res_d )\n"
        "    ENDIF\n"
        "    IF ( istat == 0 .AND. .NOT. ALLOCATED(p6_psic_d) ) ALLOCATE( p6_psic_d(nrxxs,m), p6_res_d(nrxxs,m), STAT=istat )\n",
        "    IF ( ALLOCATED(p6_psic_d) ) THEN\n"
        "       IF ( SIZE(p6_psic_d,1) /= nrxxs .OR. SIZE(p6_psic_d,2) /= m*npol ) DEALLOCATE( p6_psic_d, p6_res_d )\n"
        "    ENDIF\n"
        "    IF ( istat == 0 .AND. .NOT. ALLOCATED(p6_psic_d) ) ALLOCATE( p6_psic_d(nrxxs,m*npol), p6_res_d(nrxxs,m*npol), STAT=istat )\n",
        "vexx_bp_k_gpu_fast allocate p6_psic_d/p6_res_d for m*npol",
    )

    s = replace_once(
        s,
        "    plan_wave = vexx_fast_plan( nr1, nr2, nr3, m, .FALSE. );  p6_plan_pinned(3) = plan_wave\n",
        "    plan_wave = vexx_fast_plan( nr1, nr2, nr3, m*npol, .FALSE. );  p6_plan_pinned(3) = plan_wave\n",
        "vexx_bp_k_gpu_fast plan_wave batch m*npol",
    )

    s = replace_once(
        s,
        "    !$cuf kernel do (2)\n"
        "    DO ibnd = 1, m\n"
        "       DO ig = 1, n\n"
        "          p6_psic_d( dfftt__nl(igk_exx_d(ig,current_k)), ibnd ) = p6_psi_d(ig,ibnd)\n"
        "       ENDDO\n"
        "    ENDDO\n",
        "    IF ( noncolin ) THEN\n"
        "       !$cuf kernel do (2)\n"
        "       DO ibnd = 1, m\n"
        "          DO ig = 1, n\n"
        "             ir = dfftt__nl(igk_exx_d(ig,current_k))\n"
        "             p6_psic_d( ir, ibnd )     = p6_psi_d( ig,       ibnd )\n"
        "             p6_psic_d( ir, m + ibnd ) = p6_psi_d( lda + ig, ibnd )\n"
        "          ENDDO\n"
        "       ENDDO\n"
        "    ELSE\n"
        "       !$cuf kernel do (2)\n"
        "       DO ibnd = 1, m\n"
        "          DO ig = 1, n\n"
        "             p6_psic_d( dfftt__nl(igk_exx_d(ig,current_k)), ibnd ) = p6_psi_d(ig,ibnd)\n"
        "          ENDDO\n"
        "       ENDDO\n"
        "    ENDIF\n",
        "vexx_bp_k_gpu_fast noncolin scatter",
    )

    s = replace_once(
        s,
        "    ELSE IF ( sp ) THEN\n"
        "       CALL vexx_fast_main_sp( nrxxs, nbuf, nkqs_d, exxbuff_d, m, p6_psic_d, nocc, nqs, p6_ikq_d, &\n"
        "                               p6_facb_d, p6_xocc_d, npairs, pblk, p6_rhoc_s, p6_res_d, &\n"
        "                               plan_full, plan_tail, omega_inv, scale )\n"
        "    ELSE\n"
        "       CALL vexx_fast_main_dp( nrxxs, nbuf, nkqs_d, exxbuff_d, m, p6_psic_d, nocc, nqs, p6_ikq_d, &\n"
        "                               p6_facb_d, p6_xocc_d, npairs, pblk, p6_rhoc_d, p6_res_d, &\n"
        "                               plan_full, plan_tail, omega_inv, scale )\n"
        "    ENDIF\n",
        "    ELSE IF ( noncolin .AND. sp ) THEN\n"
        "       CALL vexx_fast_main_nc_sp( nrxxs, nbuf, nkqs_d, exxbuff_d, m, p6_psic_d, nocc, nqs, p6_ikq_d, &\n"
        "                                  p6_facb_d, p6_xocc_d, npairs, pblk, p6_rhoc_s, p6_res_d, &\n"
        "                                  plan_full, plan_tail, omega_inv, scale )\n"
        "    ELSE IF ( noncolin ) THEN\n"
        "       CALL vexx_fast_main_nc_dp( nrxxs, nbuf, nkqs_d, exxbuff_d, m, p6_psic_d, nocc, nqs, p6_ikq_d, &\n"
        "                                  p6_facb_d, p6_xocc_d, npairs, pblk, p6_rhoc_d, p6_res_d, &\n"
        "                                  plan_full, plan_tail, omega_inv, scale )\n"
        "    ELSE IF ( sp ) THEN\n"
        "       CALL vexx_fast_main_sp( nrxxs, nbuf, nkqs_d, exxbuff_d, m, p6_psic_d, nocc, nqs, p6_ikq_d, &\n"
        "                               p6_facb_d, p6_xocc_d, npairs, pblk, p6_rhoc_s, p6_res_d, &\n"
        "                               plan_full, plan_tail, omega_inv, scale )\n"
        "    ELSE\n"
        "       CALL vexx_fast_main_dp( nrxxs, nbuf, nkqs_d, exxbuff_d, m, p6_psic_d, nocc, nqs, p6_ikq_d, &\n"
        "                               p6_facb_d, p6_xocc_d, npairs, pblk, p6_rhoc_d, p6_res_d, &\n"
        "                               plan_full, plan_tail, omega_inv, scale )\n"
        "    ENDIF\n",
        "vexx_bp_k_gpu_fast dispatch to nc_dp / nc_sp",
    )

    s = replace_once(
        s,
        "    !$cuf kernel do (2)\n"
        "    DO ibnd = 1, m\n"
        "       DO ig = 1, n\n"
        "          p6_hpsi_d(ig,ibnd) = p6_hpsi_d(ig,ibnd) - exxalfa * scale * p6_res_d( dfftt__nl(igk_exx_d(ig,current_k)), ibnd )\n"
        "       ENDDO\n"
        "    ENDDO\n",
        "    IF ( noncolin ) THEN\n"
        "       !$cuf kernel do (2)\n"
        "       DO ibnd = 1, m\n"
        "          DO ig = 1, n\n"
        "             ir = dfftt__nl(igk_exx_d(ig,current_k))\n"
        "             p6_hpsi_d(ig,     ibnd) = p6_hpsi_d(ig,     ibnd) - exxalfa * scale * p6_res_d( ir, ibnd )\n"
        "             p6_hpsi_d(lda+ig, ibnd) = p6_hpsi_d(lda+ig, ibnd) - exxalfa * scale * p6_res_d( ir, m + ibnd )\n"
        "          ENDDO\n"
        "       ENDDO\n"
        "    ELSE\n"
        "       !$cuf kernel do (2)\n"
        "       DO ibnd = 1, m\n"
        "          DO ig = 1, n\n"
        "             p6_hpsi_d(ig,ibnd) = p6_hpsi_d(ig,ibnd) - exxalfa * scale * p6_res_d( dfftt__nl(igk_exx_d(ig,current_k)), ibnd )\n"
        "          ENDDO\n"
        "       ENDDO\n"
        "    ENDIF\n",
        "vexx_bp_k_gpu_fast noncolin gather",
    )

    p.write_text(s)
    print("Successfully patched", p)


if __name__ == "__main__":
    main()
