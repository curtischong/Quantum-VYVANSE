#pragma once
// ============================================================================
// Quantum-VYVANSE Batched-B Phonon DFPT & Macroscopic Dielectric Tensor Engine
// ============================================================================
// Solves ALL n_q q-points x 3*nat atomic displacement modes SIMULTANEOUSLY
// (M_tot = n_q * 3 * nat perturbations in ONE explicit GPU batch!), plus
// batched 3-polarization static E-field linear response (epsil = .true.).
//
// Supports:
//   - Norm-Conserving (NC) AND Ultrasoft (USPP + Double-Grid!)
//   - LDA (PW92) AND GGA (PBE / PBEsol) + NLCC
//   - Insulators (fixed occ) AND Metals (smearing)
//   - Gamma + epsil = .true. AND arbitrary q-points (full-BZ uniform k-mesh)
//
// Exact parity with Quantum ESPRESSO PHonon/PH (solve_e, dielec, dvqpsi_us,
// dvanqq, drho, compute_drhous, addusddens_pulay, dynmat_us, addusdynmat,
// d2ionq, dynmatcc, drhodvloc, drhodvnl, drhodvus, compute_nldyn, dynmat_nlcc).
// ============================================================================

namespace vyv_batch {

// Exact QE physical constants (Modules/constants.f90)
constexpr double DFPT_H_PLANCK_SI    = 6.62607015e-34;
constexpr double DFPT_ELECTRONMASS   = 9.1093837015e-31;
constexpr double DFPT_HARTREE_SI     = 4.3597447222071e-18;
constexpr double DFPT_AMU_SI         = 1.66053906660e-27;
constexpr double DFPT_C_SI           = 2.99792458e8;
constexpr double DFPT_AMU_RY         = (DFPT_AMU_SI / DFPT_ELECTRONMASS) * 0.5;
constexpr double DFPT_AU_PS          = (DFPT_H_PLANCK_SI / (TPI * DFPT_HARTREE_SI)) * 1.0e12;
constexpr double DFPT_RY_TO_THZ      = 1.0 / (DFPT_AU_PS * FPI);
constexpr double DFPT_RY_TO_CMM1     = 1.0e10 * DFPT_RY_TO_THZ / DFPT_C_SI;

// ----------------------------------------------------------------------------
// 1. Device Special Functions & Interpolation (exact QE upflib ports)
// ----------------------------------------------------------------------------

// Exact port of upflib/ylmr2.f90 (lmax <= 6 -> max 49 harmonics, 0-based ylm[0..(lmax+1)^2-1])
__device__ __forceinline__ void dev_ylmr2_dfpt(int lmax, double gx, double gy, double gz, double* ylm) {
    constexpr double eps = 1.0e-9;
    if (lmax <= 0) {
        ylm[0] = sqrt(1.0 / FPI);
        return;
    }
    double gmod = sqrt(gx * gx + gy * gy + gz * gz);
    double cost = (gmod < eps) ? 0.0 : (gz / gmod);
    double sent = sqrt(fmax(0.0, 1.0 - cost * cost));

    // Store Q(l,m) in 0-based slot (l*l + 2*m), matching Fortran lm = l^2 + 1 + 2*m
    ylm[0] = 1.0;
    ylm[1] = cost;
    ylm[3] = -sent / sqrt(2.0);
    for (int l = 2; l <= lmax; ++l) {
        for (int m = 0; m <= l - 2; ++m) {
            int lm  = l * l + 2 * m;
            int lm1 = (l - 1) * (l - 1) + 2 * m;
            int lm2 = (l - 2) * (l - 2) + 2 * m;
            double d = sqrt((double)(l * l - m * m));
            double d2 = sqrt((double)((l - 1) * (l - 1) - m * m));
            ylm[lm] = cost * (double)(2 * l - 1) / d * ylm[lm1] - (d2 / d) * ylm[lm2];
        }
        int lm  = l * l + 2 * l;
        int lm1 = l * l + 2 * (l - 1);
        int lm2 = (l - 1) * (l - 1) + 2 * (l - 1);
        ylm[lm1] = cost * sqrt((double)(2 * l - 1)) * ylm[lm2];
        ylm[lm]  = -sqrt((double)(2 * l - 1)) / sqrt((double)(2 * l)) * sent * ylm[lm2];
    }

    double phi;
    if (gx > eps) {
        phi = atan(gy / gx);
    } else if (gx < -eps) {
        phi = atan(gy / gx) + PI;
    } else {
        phi = (gy >= 0.0) ? (0.5 * PI) : (-0.5 * PI);
    }

    ylm[0] = ylm[0] / sqrt(FPI);
    int lm = 0;
    for (int l = 1; l <= lmax; ++l) {
        double c = sqrt((double)(2 * l + 1) / FPI);
        double cs2 = c * sqrt(2.0);
        lm += 1;
        ylm[lm] = c * ylm[lm];
        for (int m = 1; m <= l; ++m) {
            lm += 2;
            double qval = ylm[lm];
            ylm[lm - 1] = cs2 * qval * cos((double)m * phi);
            ylm[lm]     = cs2 * qval * sin((double)m * phi);
        }
    }
}

// Exact port of upflib/dylmr2.f90 (numerical central diff delta=1e-6, ipol in {0,1,2})
__device__ __forceinline__ void dev_dylmr2_dfpt(int lmax, double gx, double gy, double gz, int ipol, double* dylm) {
    constexpr double delta = 1.0e-6;
    constexpr double eps = 1.0e-9;
    int nylm = (lmax + 1) * (lmax + 1);
    double gg = gx * gx + gy * gy + gz * gz;
    if (gg <= eps || lmax <= 0) {
        for (int i = 0; i < nylm; ++i) dylm[i] = 0.0;
        return;
    }
    double dg = delta * sqrt(gg);
    double yp[49], ym[49];
    double gxp = gx + (ipol == 0 ? dg : 0.0);
    double gyp = gy + (ipol == 1 ? dg : 0.0);
    double gzp = gz + (ipol == 2 ? dg : 0.0);
    double gxm = gx - (ipol == 0 ? dg : 0.0);
    double gym = gy - (ipol == 1 ? dg : 0.0);
    double gzm = gz - (ipol == 2 ? dg : 0.0);
    dev_ylmr2_dfpt(lmax, gxp, gyp, gzp, yp);
    dev_ylmr2_dfpt(lmax, gxm, gym, gzm, ym);
    double inv2dg = 0.5 / dg;
    for (int i = 0; i < nylm; ++i) dylm[i] = (yp[i] - ym[i]) * inv2dg;
}

__device__ __forceinline__ double dev_cubic_interp(const double* tab, int nqx, double dq, double qgr) {
    double qd = qgr / dq;
    int i0 = (int)qd;
    if (i0 < 0 || i0 + 3 >= nqx) return 0.0;
    double px = qd - (double)i0;
    double ux = 1.0 - px, vx = 2.0 - px, wx = 3.0 - px;
    return tab[i0]     * (ux * vx * wx) / 6.0
         + tab[i0 + 1] * (px * vx * wx) / 2.0
         - tab[i0 + 2] * (px * ux * wx) / 2.0
         + tab[i0 + 3] * (px * ux * vx) / 6.0;
}

__device__ __forceinline__ double dev_cubic_dinterp(const double* tab, int nqx, double dq, double qgr) {
    double qd = qgr / dq;
    int i0 = (int)qd;
    if (i0 < 0 || i0 + 3 >= nqx) return 0.0;
    double px = qd - (double)i0;
    double ux = 1.0 - px, vx = 2.0 - px, wx = 3.0 - px;
    return (tab[i0]     * (-vx * wx - ux * wx - ux * vx) / 6.0
          + tab[i0 + 1] * (+vx * wx - px * wx - px * vx) / 2.0
          - tab[i0 + 2] * (+ux * wx - px * wx - px * ux) / 2.0
          + tab[i0 + 3] * (+ux * vx - px * vx - px * ux) / 6.0) / dq;
}

// Exact (-i)^l for l >= 0
__device__ __forceinline__ double2 dev_minus_i_pow(int l) {
    int r = l & 3;
    if (r == 0) return make_double2( 1.0,  0.0);
    if (r == 1) return make_double2( 0.0, -1.0);
    if (r == 2) return make_double2(-1.0,  0.0);
    return make_double2( 0.0,  1.0);
}

// Exact port of upflib/qvan2.f90 (returns Q_{ih,jh,nt}(q+G), divided by omega)
__device__ __forceinline__ double2 dev_qvan2_dfpt(
    int ih, int jh, int nt, int nhm, int nlx, int mx_lpl, int ap_n1,
    int nqxq, int nb_tri, int lmaxq, double dq, double omega,
    double qmod, const double* ylm,
    const int* indv, const int* nhtolm,
    const int* lpx, const int* lpl, const double* ap, const double* tab_qrad
) {
    int nb = indv[nt * nhm + ih];
    int mb = indv[nt * nhm + jh];
    int nmax = (nb >= mb) ? nb : mb;
    int nmin = (nb >= mb) ? mb : nb;
    int ijv = nmax * (nmax + 1) / 2 + nmin;
    int ivl = nhtolm[nt * nhm + ih];
    int jvl = nhtolm[nt * nhm + jh];
    int nl = lpx[jvl * nlx + ivl];

    double qd = qmod / dq;
    int i0 = (int)qd;
    double px = qd - (double)i0;
    double ux = 1.0 - px, vx = 2.0 - px, wx = 3.0 - px;
    double uvx = ux * vx * (1.0 / 6.0);
    double pwx = px * wx * 0.5;
    double inv_om = 1.0 / omega;

    double re = 0.0, im = 0.0;
    for (int lm = 0; lm < nl; ++lm) {
        int lp = lpl[(lm * nlx + jvl) * nlx + ivl];  // 0-based combined LM index
        int l = 0;
        while ((l + 1) * (l + 1) <= lp) ++l;
        if (l >= lmaxq || i0 < 0 || i0 + 3 >= nqxq) continue;
        const double* tr = tab_qrad + (((long long)nt * lmaxq + l) * nb_tri + ijv) * nqxq;
        double qrad_val = (tr[i0] * uvx * wx + tr[i0 + 1] * pwx * vx
                         - tr[i0 + 2] * pwx * ux + tr[i0 + 3] * px * uvx) * inv_om;
        double work = ap[(jvl * nlx + ivl) * ap_n1 + lp] * ylm[lp] * qrad_val;
        double2 pref = dev_minus_i_pow(l);
        re += pref.x * work;
        im += pref.y * work;
    }
    return make_double2(re, im);
}

// Pointwise unpolarized LDA + GGA (v1_tot, h_vec = E2*(v2x+v2c)*grad) for central-diff f_xc!
__device__ __forceinline__ void dev_eval_xc_point_unpol(
    double r, double gx, double gy, double gz,
    int has_gga, int is_pbesol,
    double& v1_out, double& hx_out, double& hy_out, double& hz_out
) {
    // 1. LDA (Slater + PW92), exact match to k_batched_lda_xc (nspin=1)
    double v_lda = 0.0;
    constexpr double pi34 = 0.6203504908994;
    if (fabs(r) > 1.0e-10) {
        double rs = pi34 / cbrt(fabs(r));
        double ex = 0.0, vx = 0.0, ec = 0.0, vc = 0.0;
        dev_slater(rs, ex, vx);
        dev_pw(rs, ec, vc);
        v_lda = E2 * (vx + vc);
    }
    double v1_gga = 0.0, f2 = 0.0;
    if (has_gga) {
        double gr2 = gx * gx + gy * gy + gz * gz;
        if (r > 1.0e-6 && gr2 > 1.0e-10) {
            double sx = 0.0, v1x = 0.0, v2x = 0.0;
            double sc = 0.0, v1c = 0.0, v2c = 0.0;
            dev_pbex(r, gr2, is_pbesol, sx, v1x, v2x);
            dev_pbec(r, gr2, is_pbesol, sc, v1c, v2c);
            v1_gga = E2 * (v1x + v1c);
            f2 = E2 * (v2x + v2c);
        }
    }
    v1_out = v_lda + v1_gga;
    hx_out = f2 * gx;
    hy_out = f2 * gy;
    hz_out = f2 * gz;
}

// ----------------------------------------------------------------------------
// 2. GPU Kernels for Batched DFPT
// ----------------------------------------------------------------------------

// Build vkb[N_k_tot, nkb, npwx] on GPU for ALL unique k-points (k and k+q) in ONE launch!
__global__ void k_dfpt_build_vkb(
    int N_k_tot, int npwx, int nkb, int nat, int nsp, int nhm, int lmaxkb,
    int nbetam, int nqx_beta, double dq, double omega, double tpiba,
    const double* __restrict__ xk_all,     // [N_k_tot * 3]
    const int* __restrict__ ngk_all,       // [N_k_tot]
    const int* __restrict__ igk_all,       // [N_k_tot * npwx]
    const double* __restrict__ g_vec,      // [ngm * 3]
    const double* __restrict__ tau,        // [nat * 3]
    const int* __restrict__ ityp,          // [nat]
    const int* __restrict__ nh,            // [nsp]
    const int* __restrict__ ofsbeta,       // [nat]
    const int* __restrict__ indv,          // [nsp * nhm]
    const int* __restrict__ nhtol,         // [nsp * nhm]
    const int* __restrict__ nhtolm,        // [nsp * nhm]
    const double* __restrict__ tab_beta,   // [nsp * nbetam * nqx_beta]
    double2* __restrict__ vkb_out          // [N_k_tot * nkb * npwx]
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)N_k_tot * npwx;
    if (tid >= total) return;

    int ig = (int)(tid % npwx);
    int ik = (int)(tid / npwx);
    int npw = ngk_all[ik];
    double2* vkb_k = vkb_out + (long long)ik * nkb * npwx;
    if (ig >= npw) {
        for (int ikb = 0; ikb < nkb; ++ikb) vkb_k[(long long)ikb * npwx + ig] = make_double2(0.0, 0.0);
        return;
    }

    int iig = igk_all[(long long)ik * npwx + ig];
    double gkx = xk_all[3 * ik + 0] + g_vec[3 * iig + 0];
    double gky = xk_all[3 * ik + 1] + g_vec[3 * iig + 1];
    double gkz = xk_all[3 * ik + 2] + g_vec[3 * iig + 2];
    double qgr = sqrt(gkx * gkx + gky * gky + gkz * gkz) * tpiba;
    double inv_sq_om = 1.0 / sqrt(omega);

    double ylm[49];
    dev_ylmr2_dfpt(lmaxkb, gkx, gky, gkz, ylm);

    for (int na = 0; na < nat; ++na) {
        int nt = ityp[na];
        int nh_a = nh[nt];
        int ofs = ofsbeta[na];
        double arg = TPI * (gkx * tau[3 * na + 0] + gky * tau[3 * na + 1] + gkz * tau[3 * na + 2]);
        double2 sk = make_double2(cos(arg), -sin(arg));
        for (int ih = 0; ih < nh_a; ++ih) {
            int nb = indv[nt * nhm + ih];
            int l  = nhtol[nt * nhm + ih];
            int lm = nhtolm[nt * nhm + ih];
            const double* tb = tab_beta + ((long long)nt * nbetam + nb) * nqx_beta;
            double vq = dev_cubic_interp(tb, nqx_beta, dq, qgr) * inv_sq_om;
            double2 pref = dev_minus_i_pow(l);
            double2 val = cmul(sk, pref);
            double s = vq * ylm[lm];
            vkb_k[(long long)(ofs + ih) * npwx + ig] = make_double2(val.x * s, val.y * s);
        }
    }
}

// Build commutator work[3, Nk, nkb, npwx] = dvkb_dy(ipol) + dvkb_dj * (k+G)_ipol / |k+G|
__global__ void k_dfpt_build_commutator_work(
    int Nk, int npwx, int nkb, int nat, int nsp, int nhm, int lmaxkb,
    int nbetam, int nqx_beta, double dq, double omega, double tpiba,
    const double* __restrict__ xk_all,     // [Nk * 3]
    const int* __restrict__ ngk_all,       // [Nk]
    const int* __restrict__ igk_all,       // [Nk * npwx]
    const double* __restrict__ g_vec,      // [ngm * 3]
    const double* __restrict__ tau,        // [nat * 3]
    const int* __restrict__ ityp,          // [nat]
    const int* __restrict__ nh,            // [nsp]
    const int* __restrict__ ofsbeta,       // [nat]
    const int* __restrict__ indv,          // [nsp * nhm]
    const int* __restrict__ nhtol,         // [nsp * nhm]
    const int* __restrict__ nhtolm,        // [nsp * nhm]
    const double* __restrict__ tab_beta,   // [nsp * nbetam * nqx_beta]
    double2* __restrict__ work_out         // [3 * Nk * nkb * npwx]
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)3 * Nk * npwx;
    if (tid >= total) return;

    int ig = (int)(tid % npwx);
    long long rem = tid / npwx;
    int ik = (int)(rem % Nk);
    int ipol = (int)(rem / Nk);
    int npw = ngk_all[ik];
    double2* wk_ptr = work_out + ((long long)(ipol * Nk + ik)) * nkb * npwx;
    if (ig >= npw) {
        for (int ikb = 0; ikb < nkb; ++ikb) wk_ptr[(long long)ikb * npwx + ig] = make_double2(0.0, 0.0);
        return;
    }

    int iig = igk_all[(long long)ik * npwx + ig];
    double gk[3] = {
        xk_all[3 * ik + 0] + g_vec[3 * iig + 0],
        xk_all[3 * ik + 1] + g_vec[3 * iig + 1],
        xk_all[3 * ik + 2] + g_vec[3 * iig + 2]
    };
    double g2 = gk[0] * gk[0] + gk[1] * gk[1] + gk[2] * gk[2];
    double gmod = sqrt(g2);
    double qgr = gmod * tpiba;
    double gk_hat = (g2 * tpiba * tpiba < 1.0e-10) ? 0.0 : (gk[ipol] / gmod);
    double inv_sq_om = 1.0 / sqrt(omega);
    double inv_tp = 1.0 / tpiba;

    double ylm[49], dylm[49];
    dev_ylmr2_dfpt(lmaxkb, gk[0], gk[1], gk[2], ylm);
    dev_dylmr2_dfpt(lmaxkb, gk[0], gk[1], gk[2], ipol, dylm);

    for (int na = 0; na < nat; ++na) {
        int nt = ityp[na];
        int nh_a = nh[nt];
        int ofs = ofsbeta[na];
        double arg = TPI * (gk[0] * tau[3 * na + 0] + gk[1] * tau[3 * na + 1] + gk[2] * tau[3 * na + 2]);
        double2 sk = make_double2(cos(arg), -sin(arg));
        for (int ih = 0; ih < nh_a; ++ih) {
            int nb = indv[nt * nhm + ih];
            int l  = nhtol[nt * nhm + ih];
            int lm = nhtolm[nt * nhm + ih];
            const double* tb = tab_beta + ((long long)nt * nbetam + nb) * nqx_beta;
            double vq  = dev_cubic_interp(tb, nqx_beta, dq, qgr) * inv_sq_om;
            double dvq = dev_cubic_dinterp(tb, nqx_beta, dq, qgr) * inv_sq_om;
            double2 pref = dev_minus_i_pow(l);
            double2 val = cmul(sk, pref);
            // gen_us_dy (divided by tpiba!) + gen_us_dj * gk_hat
            double s = vq * dylm[lm] * inv_tp + dvq * ylm[lm] * gk_hat;
            wk_ptr[(long long)(ofs + ih) * npwx + ig] = make_double2(val.x * s, val.y * s);
        }
    }
}

// Kinetic part of [H - eS, r_ipol] |evc> = -2i * tpiba * (k+G)_ipol * evc
__global__ void k_dfpt_commutator_kin(
    int Nk, int nocc, int nbnd, int npwx, double tpiba,
    const double* __restrict__ xk_all,
    const int* __restrict__ ngk_all,
    const int* __restrict__ igk_all,
    const double* __restrict__ g_vec,
    const double2* __restrict__ evc,   // [Nk * nbnd * npwx]
    double2* __restrict__ rhs_out      // [3 * Nk * nocc * npwx]
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)3 * Nk * nocc * npwx;
    if (tid >= total) return;

    int ig = (int)(tid % npwx);
    long long rem = tid / npwx;
    int ib = (int)(rem % nocc);
    rem /= nocc;
    int ik = (int)(rem % Nk);
    int ipol = (int)(rem / Nk);

    long long dst = (((long long)ipol * Nk + ik) * nocc + ib) * npwx + ig;
    if (ig >= ngk_all[ik]) {
        rhs_out[dst] = make_double2(0.0, 0.0);
        return;
    }
    int iig = igk_all[(long long)ik * npwx + ig];
    double gk_p = (xk_all[3 * ik + ipol] + g_vec[3 * iig + ipol]) * tpiba;
    double2 c = evc[((long long)ik * nbnd + ib) * npwx + ig];
    // (-2i * gk_p) * (c.x + i c.y) = (+2*gk_p*c.y, -2*gk_p*c.x)
    rhs_out[dst] = make_double2(2.0 * gk_p * c.y, -2.0 * gk_p * c.x);
}

// Build ps1[3*Nk, nocc, nkb] = -i * deff(e) * becp2 and ps2[3*Nk, nocc, nkb] = -i * deff(e) * becp1
__global__ void k_dfpt_commutator_nl_ps(
    int Nk, int nocc, int nbnd, int nkb, int nat, int nhm, int okvan,
    const int* __restrict__ ityp, const int* __restrict__ nh, const int* __restrict__ ofsbeta,
    const double* __restrict__ deeq,     // [nat * nhm * nhm]
    const double* __restrict__ qq_nt,    // [nsp * nhm * nhm] or nullptr
    const double* __restrict__ et,       // [Nk * nbnd]
    const double2* __restrict__ becp1,   // [Nk * nbnd * nkb]
    const double2* __restrict__ becp2,   // [3 * Nk * nocc * nkb]
    double2* __restrict__ ps1_out,       // [3 * Nk * nocc * nkb]
    double2* __restrict__ ps2_out        // [3 * Nk * nocc * nkb]
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)3 * Nk * nocc * nkb;
    if (tid >= total) return;

    int ikb = (int)(tid % nkb);
    long long rem = tid / nkb;
    int ib = (int)(rem % nocc);
    rem /= nocc;
    int ik = (int)(rem % Nk);
    int ipol = (int)(rem / Nk);

    int na = 0;
    for (int a = 0; a < nat; ++a) {
        if (ikb >= ofsbeta[a] && ikb < ofsbeta[a] + nh[ityp[a]]) { na = a; break; }
    }
    int nt = ityp[na], nh_a = nh[nt], ofs = ofsbeta[na], ih = ikb - ofs;
    double e_val = et[(long long)ik * nbnd + ib];
    const double* dq = deeq + (long long)na * nhm * nhm;
    const double* qq = okvan ? (qq_nt + (long long)nt * nhm * nhm) : nullptr;
    const double2* b1 = becp1 + ((long long)ik * nbnd + ib) * nkb + ofs;
    const double2* b2 = becp2 + (((long long)ipol * Nk + ik) * nocc + ib) * nkb + ofs;

    double2 s1 = make_double2(0.0, 0.0);
    double2 s2 = make_double2(0.0, 0.0);
    for (int jh = 0; jh < nh_a; ++jh) {
        double deff = dq[jh * nhm + ih] - (okvan ? (e_val * qq[jh * nhm + ih]) : 0.0);
        // -i * deff * z = (+deff * z.y, -deff * z.x)
        s1.x +=  deff * b2[jh].y; s1.y += -deff * b2[jh].x;
        s2.x +=  deff * b1[jh].y; s2.y += -deff * b1[jh].x;
    }
    long long dst = (((long long)ipol * Nk + ik) * nocc + ib) * nkb + ikb;
    ps1_out[dst] = s1;
    ps2_out[dst] = s2;
}

// Build ps_us[3*Nk, nocc, nkb] for adddvepsi_us: i * qq_nt * becp2 + dpqq * becp1
__global__ void k_dfpt_adddvepsi_us_ps(
    int Nk, int nocc, int nbnd, int nkb, int nat, int nhm,
    const int* __restrict__ ityp, const int* __restrict__ tvanp,
    const int* __restrict__ nh, const int* __restrict__ ofsbeta,
    const double* __restrict__ qq_nt,    // [nsp * nhm * nhm]
    const double* __restrict__ dpqq,     // [nsp * 3 * nhm * nhm]
    const double2* __restrict__ becp1,   // [Nk * nbnd * nkb]
    const double2* __restrict__ becp2,   // [3 * Nk * nocc * nkb]
    double2* __restrict__ ps_out         // [3 * Nk * nocc * nkb]
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)3 * Nk * nocc * nkb;
    if (tid >= total) return;

    int ikb = (int)(tid % nkb);
    long long rem = tid / nkb;
    int ib = (int)(rem % nocc);
    rem /= nocc;
    int ik = (int)(rem % Nk);
    int ipol = (int)(rem / Nk);

    int na = 0;
    for (int a = 0; a < nat; ++a) {
        if (ikb >= ofsbeta[a] && ikb < ofsbeta[a] + nh[ityp[a]]) { na = a; break; }
    }
    int nt = ityp[na], nh_a = nh[nt], ofs = ofsbeta[na], ih = ikb - ofs;
    long long dst = (((long long)ipol * Nk + ik) * nocc + ib) * nkb + ikb;
    if (!tvanp[nt]) {
        ps_out[dst] = make_double2(0.0, 0.0);
        return;
    }
    const double* qq = qq_nt + (long long)nt * nhm * nhm;
    const double* dp = dpqq + ((long long)nt * 3 + ipol) * nhm * nhm;
    const double2* b1 = becp1 + ((long long)ik * nbnd + ib) * nkb + ofs;
    const double2* b2 = becp2 + (((long long)ipol * Nk + ik) * nocc + ib) * nkb + ofs;

    double2 s = make_double2(0.0, 0.0);
    for (int jh = 0; jh < nh_a; ++jh) {
        double qv = qq[jh * nhm + ih];
        double dv = dp[jh * nhm + ih];
        // i * qv * b2 + dv * b1
        s.x += -qv * b2[jh].y + dv * b1[jh].x;
        s.y +=  qv * b2[jh].x + dv * b1[jh].y;
    }
    ps_out[dst] = s;
}

// Build vlocq[n_q, nsp, ngm], drc[n_q, nsp, ngm] (if nlcc), qgmq[n_q, nsp, nh_tri, ngm] (if okvan)
__global__ void k_dfpt_build_q_tables(
    int n_q, int ngm, int nsp, int nhm, int nh_tri, int okvan, int nlcc_any,
    int nqx_vloc, int nqx_rhc, int lmaxq, int nlx, int mx_lpl, int ap_n1, int nqxq, int nb_tri,
    double dq, double omega, double tpiba, double tpiba2,
    const double* __restrict__ q_all,       // [n_q * 3]
    const double* __restrict__ g_vec,       // [ngm * 3]
    const double* __restrict__ zv,          // [nsp]
    const int* __restrict__ nlcc_flag,      // [nsp]
    const int* __restrict__ tvanp,          // [nsp]
    const int* __restrict__ nh,             // [nsp]
    const double* __restrict__ tab_vloc,    // [nsp * (nqx_vloc + 1)]
    const double* __restrict__ tab_rhc,     // [nsp * nqx_rhc] or nullptr
    const int* __restrict__ indv, const int* __restrict__ nhtolm,
    const int* __restrict__ lpx, const int* __restrict__ lpl,
    const double* __restrict__ ap, const double* __restrict__ tab_qrad,
    double* __restrict__ vlocq_out,         // [n_q * nsp * ngm]
    double* __restrict__ drc_out,           // [n_q * nsp * ngm] or nullptr
    double2* __restrict__ qgmq_out          // [n_q * nsp * nh_tri * ngm] or nullptr
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)n_q * ngm;
    if (tid >= total) return;

    int ig = (int)(tid % ngm);
    int iq = (int)(tid / ngm);
    double qgx = q_all[3 * iq + 0] + g_vec[3 * ig + 0];
    double qgy = q_all[3 * iq + 1] + g_vec[3 * ig + 1];
    double qgz = q_all[3 * iq + 2] + g_vec[3 * ig + 2];
    double qg2 = qgx * qgx + qgy * qgy + qgz * qgz;
    double qmod = sqrt(qg2) * tpiba;
    double inv_om = 1.0 / omega;

    for (int nt = 0; nt < nsp; ++nt) {
        const double* tv = tab_vloc + (long long)nt * (nqx_vloc + 1);
        double vl;
        if (qg2 < 1.0e-8) {
            vl = tv[0] * inv_om;
        } else {
            vl = dev_cubic_interp(tv + 1, nqx_vloc, dq, qmod) * inv_om
               - (FPI * inv_om * zv[nt] * E2 / tpiba2) * exp(-qg2 * tpiba2 * 0.25) / qg2;
        }
        vlocq_out[((long long)iq * nsp + nt) * ngm + ig] = vl;

        if (nlcc_any && drc_out) {
            double rc = 0.0;
            if (nlcc_flag[nt]) {
                const double* tr = tab_rhc + (long long)nt * nqx_rhc;
                rc = dev_cubic_interp(tr, nqx_rhc, dq, qmod) * inv_om;
            }
            drc_out[((long long)iq * nsp + nt) * ngm + ig] = rc;
        }
    }

    if (okvan && qgmq_out) {
        double ylm[49];
        dev_ylmr2_dfpt(lmaxq - 1, qgx, qgy, qgz, ylm);
        for (int nt = 0; nt < nsp; ++nt) {
            if (!tvanp[nt]) continue;
            int nh_a = nh[nt];
            int ijh = 0;
            for (int ih = 0; ih < nh_a; ++ih) {
                for (int jh = ih; jh < nh_a; ++jh) {
                    double2 qv = dev_qvan2_dfpt(
                        ih, jh, nt, nhm, nlx, mx_lpl, ap_n1, nqxq, nb_tri, lmaxq,
                        dq, omega, qmod, ylm, indv, nhtolm, lpx, lpl, ap, tab_qrad);
                    qgmq_out[(((long long)iq * nsp + nt) * nh_tri + ijh) * ngm + ig] = qv;
                    ++ijh;
                }
            }
        }
    }
}

// Compute q-independent USPP int1[nat, 3, nhm, nhm] and int4[nat, 3, 3, nh_tri]
// Exact match to PHonon/PH/dvanqq.f90:244-266
__global__ void k_dfpt_dvanqq_int14(
    int ngm, int nat, int nsp, int nhm, int nh_tri, double omega, double tpiba, double tpiba2,
    const int* __restrict__ ityp, const int* __restrict__ tvanp, const int* __restrict__ nh,
    const double* __restrict__ tau, const double* __restrict__ g_vec,
    const double2* __restrict__ veff_g,     // [ngm] (already scaled by 1/nnr!)
    const double2* __restrict__ qgm0,       // [nsp * nh_tri * ngm]
    double2* __restrict__ int1_out,         // [nat * 3 * nhm * nhm]
    double2* __restrict__ int4_out          // [nat * 9 * nh_tri]
) {
    int idx = (int)blockIdx.x;  // one block per (nb, ijh)
    int nb = idx / nh_tri;
    int ijh_target = idx % nh_tri;
    if (nb >= nat) return;
    int nt = ityp[nb];
    if (!tvanp[nt]) return;
    int nh_a = nh[nt];
    int dim = nh_a * (nh_a + 1) / 2;
    if (ijh_target >= dim) return;

    // Decode (ih, jh) from ijh_target
    int ih = 0, jh = 0, cnt = 0;
    for (int i = 0; i < nh_a; ++i) {
        if (ijh_target < cnt + (nh_a - i)) {
            ih = i; jh = i + (ijh_target - cnt); break;
        }
        cnt += (nh_a - i);
    }

    __shared__ double sh_re[9][256];
    __shared__ double sh_im[9][256];
    double acc_re[9] = {}, acc_im[9] = {};
    const double2* qg = qgm0 + ((long long)nt * nh_tri + ijh_target) * ngm;
    double tx = tau[3 * nb + 0], ty = tau[3 * nb + 1], tz = tau[3 * nb + 2];

    for (int ig = threadIdx.x; ig < ngm; ig += blockDim.x) {
        double gx = g_vec[3 * ig + 0], gy = g_vec[3 * ig + 1], gz = g_vec[3 * ig + 2];
        double arg = TPI * (gx * tx + gy * ty + gz * tz);
        double2 sk = make_double2(cos(arg), -sin(arg));
        double2 aux1 = cmul(qg[ig], sk);
        double2 vc = cconj(veff_g[ig]);
        double2 p = cmul(vc, aux1);
        acc_re[0] += p.x * gx; acc_im[0] += p.y * gx;
        acc_re[1] += p.x * gy; acc_im[1] += p.y * gy;
        acc_re[2] += p.x * gz; acc_im[2] += p.y * gz;
        acc_re[3] += p.x * gx * gx; acc_im[3] += p.y * gx * gx;
        acc_re[4] += p.x * gx * gy; acc_im[4] += p.y * gx * gy;
        acc_re[5] += p.x * gx * gz; acc_im[5] += p.y * gx * gz;
        acc_re[6] += p.x * gy * gy; acc_im[6] += p.y * gy * gy;
        acc_re[7] += p.x * gy * gz; acc_im[7] += p.y * gy * gz;
        acc_re[8] += p.x * gz * gz; acc_im[8] += p.y * gz * gz;
    }
    for (int m = 0; m < 9; ++m) { sh_re[m][threadIdx.x] = acc_re[m]; sh_im[m][threadIdx.x] = acc_im[m]; }
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            for (int m = 0; m < 9; ++m) {
                sh_re[m][threadIdx.x] += sh_re[m][threadIdx.x + s];
                sh_im[m][threadIdx.x] += sh_im[m][threadIdx.x + s];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        // dvanqq.f90:257: int1 = -fact1 * conj(z9aux(1:3)), fact1 = (0, -tpiba*omega)
        // => -fact1 = (0, +tpiba*omega); (0, c) * (a, -b) = (+c*b, +c*a)
        double c1 = tpiba * omega;
        for (int ip = 0; ip < 3; ++ip) {
            double2 z = make_double2(c1 * sh_im[ip][0], c1 * sh_re[ip][0]);
            int1_out[((long long)nb * 3 + ip) * nhm * nhm + jh * nhm + ih] = z;
            int1_out[((long long)nb * 3 + ip) * nhm * nhm + ih * nhm + jh] = z;
        }
        // dvanqq.f90:256: int4 = -tpiba2 * omega * z9aux(4:9)
        double c4 = -tpiba2 * omega;
        const int map6[9] = {3, 4, 5, 4, 6, 7, 5, 7, 8};
        for (int p = 0; p < 9; ++p) {
            int k = map6[p];
            int4_out[((long long)nb * 9 + p) * nh_tri + ijh_target] = make_double2(c4 * sh_re[k][0], c4 * sh_im[k][0]);
        }
    }
}

// Compute q-dependent USPP int2[n_q, na, nb, 3, nhm, nhm] and int5[n_q, na, nb, 9, nh_tri]
// Exact match to PHonon/PH/dvanqq.f90:193-232
__global__ void k_dfpt_dvanqq_int25(
    int n_q, int ngm, int nat, int nsp, int nhm, int nh_tri, double omega, double tpiba, double tpiba2,
    const int* __restrict__ ityp, const int* __restrict__ tvanp, const int* __restrict__ nh,
    const double* __restrict__ tau, const double* __restrict__ q_all, const double* __restrict__ g_vec,
    const double* __restrict__ vlocq,       // [n_q * nsp * ngm]
    const double2* __restrict__ qgmq,       // [n_q * nsp * nh_tri * ngm]
    double2* __restrict__ int2_out,         // [n_q * nat * nat * 3 * nhm * nhm] (na_move, nb_Q)
    double2* __restrict__ int5_out          // [n_q * nat * nat * 9 * nh_tri]
) {
    int idx = (int)blockIdx.x;
    int per_q = nat * nat * nh_tri;
    int iq = idx / per_q;
    int rem = idx % per_q;
    int na = rem / (nat * nh_tri);
    rem %= (nat * nh_tri);
    int nb = rem / nh_tri;
    int ijh_target = rem % nh_tri;
    if (iq >= n_q) return;
    int nta = ityp[na], ntb = ityp[nb];
    if (!tvanp[ntb]) return;
    int nh_b = nh[ntb];
    int dim = nh_b * (nh_b + 1) / 2;
    if (ijh_target >= dim) return;

    int ih = 0, jh = 0, cnt = 0;
    for (int i = 0; i < nh_b; ++i) {
        if (ijh_target < cnt + (nh_b - i)) {
            ih = i; jh = i + (ijh_target - cnt); break;
        }
        cnt += (nh_b - i);
    }

    __shared__ double sh_re[9][256];
    __shared__ double sh_im[9][256];
    double acc_re[9] = {}, acc_im[9] = {};
    const double* vl = vlocq + ((long long)iq * nsp + nta) * ngm;
    const double2* qg = qgmq + (((long long)iq * nsp + ntb) * nh_tri + ijh_target) * ngm;
    double qx = q_all[3 * iq + 0], qy = q_all[3 * iq + 1], qz = q_all[3 * iq + 2];
    double dtx = tau[3 * na + 0] - tau[3 * nb + 0];
    double dty = tau[3 * na + 1] - tau[3 * nb + 1];
    double dtz = tau[3 * na + 2] - tau[3 * nb + 2];

    for (int ig = threadIdx.x; ig < ngm; ig += blockDim.x) {
        double gx = g_vec[3 * ig + 0], gy = g_vec[3 * ig + 1], gz = g_vec[3 * ig + 2];
        // conj(sk_na) * aux1_nb = vl * e^{+i 2pi G.tau_na} * qg * e^{-i 2pi G.tau_nb}
        //                       = vl * qg * e^{+i 2pi G.(tau_na - tau_nb)}
        double arg = TPI * (gx * dtx + gy * dty + gz * dtz);
        double2 ph = make_double2(cos(arg), sin(arg));
        double2 p = cmul(qg[ig], ph);
        double v = vl[ig];
        p.x *= v; p.y *= v;
        double qgx = qx + gx, qgy = qy + gy, qgz = qz + gz;
        acc_re[0] += p.x * qgx; acc_im[0] += p.y * qgx;
        acc_re[1] += p.x * qgy; acc_im[1] += p.y * qgy;
        acc_re[2] += p.x * qgz; acc_im[2] += p.y * qgz;
        acc_re[3] += p.x * qgx * qgx; acc_im[3] += p.y * qgx * qgx;
        acc_re[4] += p.x * qgx * qgy; acc_im[4] += p.y * qgx * qgy;
        acc_re[5] += p.x * qgx * qgz; acc_im[5] += p.y * qgx * qgz;
        acc_re[6] += p.x * qgy * qgy; acc_im[6] += p.y * qgy * qgy;
        acc_re[7] += p.x * qgy * qgz; acc_im[7] += p.y * qgy * qgz;
        acc_re[8] += p.x * qgz * qgz; acc_im[8] += p.y * qgz * qgz;
    }
    for (int m = 0; m < 9; ++m) { sh_re[m][threadIdx.x] = acc_re[m]; sh_im[m][threadIdx.x] = acc_im[m]; }
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            for (int m = 0; m < 9; ++m) {
                sh_re[m][threadIdx.x] += sh_re[m][threadIdx.x + s];
                sh_im[m][threadIdx.x] += sh_im[m][threadIdx.x + s];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        // fact = eigqts(na) * conj(eigqts(nb)) = exp(-i 2pi q . (tau_na - tau_nb))
        double argq = TPI * (qx * dtx + qy * dty + qz * dtz);
        double2 fact = make_double2(cos(argq), -sin(argq));
        // int2 = conj(z9aux(1:3)) * fact * (0, -tpiba * omega)
        double2 ff1 = make_double2(fact.y * tpiba * omega, -fact.x * tpiba * omega);
        for (int ip = 0; ip < 3; ++ip) {
            double2 zc = make_double2(sh_re[ip][0], -sh_im[ip][0]);
            double2 val = cmul(zc, ff1);
            long long base2 = ((((long long)iq * nat + na) * nat + nb) * 3 + ip) * nhm * nhm;
            int2_out[base2 + jh * nhm + ih] = val;
            int2_out[base2 + ih * nhm + jh] = val;
        }
        // int5 = conj(fact) * tpiba2 * omega * z9aux(4:9)
        double2 cf5 = make_double2(fact.x * tpiba2 * omega, -fact.y * tpiba2 * omega);
        const int map6[9] = {3, 4, 5, 4, 6, 7, 5, 7, 8};
        for (int p = 0; p < 9; ++p) {
            int k = map6[p];
            double2 z = make_double2(sh_re[k][0], sh_im[k][0]);
            int5_out[((((long long)iq * nat + na) * nat + nb) * 9 + p) * nh_tri + ijh_target] = cmul(cf5, z);
        }
    }
}

// Scatter bare dvloc(G) for ALL M_tot = n_q * 3 * nat modes onto smooth grid (before batched IFFT!)
__global__ void k_dfpt_dvloc_scatter(
    int n_q, int nat, int nsp, int ngms, int nnr_s, double tpiba,
    const int* __restrict__ ityp, const double* __restrict__ tau,
    const double* __restrict__ q_all, const double* __restrict__ g_vec,
    const int* __restrict__ g_idx3d_s, const double* __restrict__ vlocq, int ngm,
    double2* __restrict__ dvloc_fft  // [n_q * 3 * nat * nnr_s] (zeroed before)
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long M_tot = (long long)n_q * 3 * nat;
    long long total = M_tot * ngms;
    if (tid >= total) return;

    int ig = (int)(tid % ngms);
    long long p = tid / ngms;
    int iq = (int)(p / (3 * nat));
    int mu = (int)(p % (3 * nat));
    int na = mu / 3;
    int ipol = mu % 3;
    int nt = ityp[na];

    double qgx = q_all[3 * iq + 0] + g_vec[3 * ig + 0];
    double qgy = q_all[3 * iq + 1] + g_vec[3 * ig + 1];
    double qgz = q_all[3 * iq + 2] + g_vec[3 * ig + 2];
    double qg_p = (ipol == 0) ? qgx : ((ipol == 1) ? qgy : qgz);
    double arg = TPI * (qgx * tau[3 * na + 0] + qgy * tau[3 * na + 1] + qgz * tau[3 * na + 2]);
    // -i * tpiba * qg_p * vlocq * exp(-i * arg)
    // = (-i * (cos(arg) - i sin(arg))) * s = (-sin(arg) - i cos(arg)) * s
    double s = tpiba * qg_p * vlocq[((long long)iq * nsp + nt) * ngm + ig];
    dvloc_fft[p * nnr_s + g_idx3d_s[ig]] = make_double2(-sin(arg) * s, -cos(arg) * s);
}

// Scatter bare drhoc(G) for ALL M_tot = n_q * 3 * nat modes onto dense grid (if NLCC)
__global__ void k_dfpt_drhoc_scatter(
    int n_q, int nat, int nsp, int ngm, int nnr, double tpiba,
    const int* __restrict__ ityp, const int* __restrict__ nlcc_flag,
    const double* __restrict__ tau, const double* __restrict__ q_all,
    const double* __restrict__ g_vec, const int* __restrict__ g_idx3d,
    const double* __restrict__ drc,
    double2* __restrict__ drhoc_fft  // [M_tot * nnr] (zeroed before)
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long M_tot = (long long)n_q * 3 * nat;
    long long total = M_tot * ngm;
    if (tid >= total) return;

    int ig = (int)(tid % ngm);
    long long p = tid / ngm;
    int iq = (int)(p / (3 * nat));
    int mu = (int)(p % (3 * nat));
    int na = mu / 3;
    int ipol = mu % 3;
    int nt = ityp[na];
    if (!nlcc_flag[nt]) return;

    double qgx = q_all[3 * iq + 0] + g_vec[3 * ig + 0];
    double qgy = q_all[3 * iq + 1] + g_vec[3 * ig + 1];
    double qgz = q_all[3 * iq + 2] + g_vec[3 * ig + 2];
    double qg_p = (ipol == 0) ? qgx : ((ipol == 1) ? qgy : qgz);
    double arg = TPI * (qgx * tau[3 * na + 0] + qgy * tau[3 * na + 1] + qgz * tau[3 * na + 2]);
    double s = tpiba * qg_p * drc[((long long)iq * nsp + nt) * ngm + ig];
    drhoc_fft[p * nnr + g_idx3d[ig]] = make_double2(-sin(arg) * s, -cos(arg) * s);
}

// Multiply k+G (with i*tpiba) onto evc -> aux[3, N_k_tot, nbnd, npwx] for alphap / alpq!
__global__ void k_dfpt_mul_ikg(
    int N_k_tot, int nbnd_use, int nbnd_stride, int npwx, double tpiba,
    const double* __restrict__ xk_all,
    const int* __restrict__ ngk_all,
    const int* __restrict__ igk_all,
    const double* __restrict__ g_vec,
    const double2* __restrict__ psi,   // [N_k_tot * nbnd_stride * npwx]
    double2* __restrict__ out          // [3 * N_k_tot * nbnd_use * npwx]
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)3 * N_k_tot * nbnd_use * npwx;
    if (tid >= total) return;

    int ig = (int)(tid % npwx);
    long long rem = tid / npwx;
    int ib = (int)(rem % nbnd_use);
    rem /= nbnd_use;
    int ik = (int)(rem % N_k_tot);
    int ipol = (int)(rem / N_k_tot);

    long long dst = (((long long)ipol * N_k_tot + ik) * nbnd_use + ib) * npwx + ig;
    if (ig >= ngk_all[ik]) {
        out[dst] = make_double2(0.0, 0.0);
        return;
    }
    int iig = igk_all[(long long)ik * npwx + ig];
    double gk_p = (xk_all[3 * ik + ipol] + g_vec[3 * iig + ipol]) * tpiba;
    double2 c = psi[((long long)ik * nbnd_stride + ib) * npwx + ig];
    // i * gk_p * (c.x + i c.y) = (-gk_p * c.y, +gk_p * c.x)
    out[dst] = make_double2(-gk_p * c.y, gk_p * c.x);
}

// Multiply (k+q+G)_ipol onto vkb(k+q) for dvqpsi_us_only: vkb_kg[3, N_k_tot, nkb, npwx]
__global__ void k_dfpt_vkb_mul_kg(
    int N_k_tot, int nkb, int npwx,
    const double* __restrict__ xk_all,
    const int* __restrict__ ngk_all,
    const int* __restrict__ igk_all,
    const double* __restrict__ g_vec,
    const double2* __restrict__ vkb,   // [N_k_tot * nkb * npwx]
    double2* __restrict__ vkb_kg       // [3 * N_k_tot * nkb * npwx]
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)3 * N_k_tot * nkb * npwx;
    if (tid >= total) return;

    int ig = (int)(tid % npwx);
    long long rem = tid / npwx;
    int ikb = (int)(rem % nkb);
    rem /= nkb;
    int ik = (int)(rem % N_k_tot);
    int ipol = (int)(rem / N_k_tot);

    long long dst = (((long long)ipol * N_k_tot + ik) * nkb + ikb) * npwx + ig;
    if (ig >= ngk_all[ik]) {
        vkb_kg[dst] = make_double2(0.0, 0.0);
        return;
    }
    int iig = igk_all[(long long)ik * npwx + ig];
    double gk_p = xk_all[3 * ik + ipol] + g_vec[3 * iig + ipol];
    double2 v = vkb[((long long)ik * nkb + ikb) * npwx + ig];
    vkb_kg[dst] = make_double2(v.x * gk_p, v.y * gk_p);
}

// Build ps1[M_tot, Nk, nocc, nkb] and ps2[M_tot, Nk, nocc, nkb] for bare dvqpsi_us_only!
__global__ void k_dfpt_dvqpsi_bare_ps(
    int n_q, int nat, int Nk, int nocc, int nbnd, int nkb, int nhm, int okvan, double tpiba,
    const int* __restrict__ ityp, const int* __restrict__ nh, const int* __restrict__ ofsbeta,
    const double* __restrict__ deeq,     // [nat * nhm * nhm]
    const double* __restrict__ qq_nt,    // [nsp * nhm * nhm] or nullptr
    const double* __restrict__ et_base,  // [Nk * nbnd]
    const double2* __restrict__ becp1,   // [Nk * nbnd * nkb]
    const double2* __restrict__ alphap,  // [3 * Nk * nbnd * nkb]
    const double2* __restrict__ int1,    // [nat * 3 * nhm * nhm] or nullptr
    const double2* __restrict__ int2,    // [n_q * nat * nat * 3 * nhm * nhm] or nullptr
    double2* __restrict__ ps1_out,       // [M_tot * Nk * nocc * nkb]
    double2* __restrict__ ps2_out        // [M_tot * Nk * nocc * nkb]
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long M_tot = (long long)n_q * 3 * nat;
    long long total = M_tot * Nk * nocc * nkb;
    if (tid >= total) return;

    int ikb = (int)(tid % nkb);
    long long rem = tid / nkb;
    int ib = (int)(rem % nocc);
    rem /= nocc;
    int ik = (int)(rem % Nk);
    long long p = rem / Nk;
    int iq = (int)(p / (3 * nat));
    int mu = (int)(p % (3 * nat));
    int na_move = mu / 3;
    int ipol = mu % 3;

    // Atom nb owning projector ikb
    int nb = 0;
    for (int a = 0; a < nat; ++a) {
        if (ikb >= ofsbeta[a] && ikb < ofsbeta[a] + nh[ityp[a]]) { nb = a; break; }
    }
    int ntb = ityp[nb], nh_b = nh[ntb], ofs_b = ofsbeta[nb], ih = ikb - ofs_b;
    double e_val = et_base[(long long)ik * nbnd + ib];

    const double2* b1 = becp1 + ((long long)ik * nbnd + ib) * nkb + ofs_b;
    const double2* ap = alphap + (((long long)ipol * Nk + ik) * nbnd + ib) * nkb + ofs_b;

    double2 s1 = make_double2(0.0, 0.0);
    double2 s2 = make_double2(0.0, 0.0);

    if (nb == na_move) {
        const double* dq = deeq + (long long)nb * nhm * nhm;
        const double* qq = okvan ? (qq_nt + (long long)ntb * nhm * nhm) : nullptr;
        const double2* i1 = okvan ? (int1 + ((long long)nb * 3 + ipol) * nhm * nhm) : nullptr;
        for (int jh = 0; jh < nh_b; ++jh) {
            double deff = dq[jh * nhm + ih] - (okvan ? (e_val * qq[jh * nhm + ih]) : 0.0);
            s1.x += deff * ap[jh].x;
            s1.y += deff * ap[jh].y;
            if (okvan) {
                double2 v1 = i1[jh * nhm + ih];
                s1 = cadd(s1, cmul(v1, b1[jh]));
            }
            // ps2 = -i * tpiba * deff * becp1
            double f = tpiba * deff;
            s2.x +=  f * b1[jh].y;
            s2.y += -f * b1[jh].x;
        }
    }
    if (okvan) {
        const double2* i2 = int2 + ((((long long)iq * nat + na_move) * nat + nb) * 3 + ipol) * nhm * nhm;
        for (int jh = 0; jh < nh_b; ++jh) {
            s1 = cadd(s1, cmul(i2[jh * nhm + ih], b1[jh]));
        }
    }
    long long dst = ((p * Nk + ik) * nocc + ib) * nkb + ikb;
    ps1_out[dst] = s1;
    ps2_out[dst] = s2;
}

// Compute int3[M_act, nat, nhm, nhm] from dvscf_g[M_act, ngm] (exact LR_Modules/newdq.f90!)
__global__ void k_dfpt_newdq_int3(
    int M_act, int ngm, int nat, int nsp, int nhm, int nh_tri, double omega,
    const int* __restrict__ mode_iq,        // [M_act]
    const int* __restrict__ ityp, const int* __restrict__ tvanp, const int* __restrict__ nh,
    const double* __restrict__ tau, const double* __restrict__ q_all, const double* __restrict__ g_vec,
    const double2* __restrict__ qgmq,       // [n_q * nsp * nh_tri * ngm]
    const double2* __restrict__ dvscf_g,    // [M_act * ngm] (already scaled by 1/nnr)
    double2* __restrict__ int3_out          // [M_act * nat * nhm * nhm]
) {
    int idx = (int)blockIdx.x;
    int per_m = nat * nh_tri;
    int im = idx / per_m;
    int rem = idx % per_m;
    int na = rem / nh_tri;
    int ijh_target = rem % nh_tri;
    if (im >= M_act) return;
    int nt = ityp[na];
    if (!tvanp[nt]) return;
    int nh_a = nh[nt];
    int dim = nh_a * (nh_a + 1) / 2;
    if (ijh_target >= dim) return;

    int ih = 0, jh = 0, cnt = 0;
    for (int i = 0; i < nh_a; ++i) {
        if (ijh_target < cnt + (nh_a - i)) {
            ih = i; jh = i + (ijh_target - cnt); break;
        }
        cnt += (nh_a - i);
    }

    int iq = mode_iq[im];
    const double2* qg = qgmq + (((long long)iq * nsp + nt) * nh_tri + ijh_target) * ngm;
    const double2* dv = dvscf_g + (long long)im * ngm;
    double qx = q_all[3 * iq + 0], qy = q_all[3 * iq + 1], qz = q_all[3 * iq + 2];
    double tx = tau[3 * na + 0], ty = tau[3 * na + 1], tz = tau[3 * na + 2];

    __shared__ double sh_re[256], sh_im[256];
    double are = 0.0, aim = 0.0;
    for (int ig = threadIdx.x; ig < ngm; ig += blockDim.x) {
        double arg = TPI * ((qx + g_vec[3 * ig + 0]) * tx
                          + (qy + g_vec[3 * ig + 1]) * ty
                          + (qz + g_vec[3 * ig + 2]) * tz);
        // conj(qg * exp(-i arg)) = conj(qg) * exp(+i arg)
        double2 q_sk = cmul(cconj(qg[ig]), make_double2(cos(arg), sin(arg)));
        double2 p = cmul(q_sk, dv[ig]);
        are += p.x; aim += p.y;
    }
    sh_re[threadIdx.x] = are; sh_im[threadIdx.x] = aim;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sh_re[threadIdx.x] += sh_re[threadIdx.x + s];
            sh_im[threadIdx.x] += sh_im[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        double2 val = make_double2(omega * sh_re[0], omega * sh_im[0]);
        long long base = ((long long)im * nat + na) * nhm * nhm;
        int3_out[base + jh * nhm + ih] = val;
        int3_out[base + ih * nhm + jh] = val;
    }
}

// Compute ps_int3[M_act, Nk, nocc, nkb] = int3[im, na] @ becp1[ik, ib]
__global__ void k_dfpt_apply_int3(
    int M_act, int Nk, int nocc, int nbnd, int nkb, int nat, int nhm,
    const int* __restrict__ ityp, const int* __restrict__ tvanp,
    const int* __restrict__ nh, const int* __restrict__ ofsbeta,
    const double2* __restrict__ int3,    // [M_act * nat * nhm * nhm]
    const double2* __restrict__ becp1,   // [Nk * nbnd * nkb]
    double2* __restrict__ ps_out         // [M_act * Nk * nocc * nkb]
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)M_act * Nk * nocc * nkb;
    if (tid >= total) return;

    int ikb = (int)(tid % nkb);
    long long rem = tid / nkb;
    int ib = (int)(rem % nocc);
    rem /= nocc;
    int ik = (int)(rem % Nk);
    int im = (int)(rem / Nk);

    int na = 0;
    for (int a = 0; a < nat; ++a) {
        if (ikb >= ofsbeta[a] && ikb < ofsbeta[a] + nh[ityp[a]]) { na = a; break; }
    }
    int nt = ityp[na], nh_a = nh[nt], ofs = ofsbeta[na], ih = ikb - ofs;
    long long dst = (((long long)im * Nk + ik) * nocc + ib) * nkb + ikb;
    if (!tvanp[nt]) {
        ps_out[dst] = make_double2(0.0, 0.0);
        return;
    }
    const double2* i3 = int3 + ((long long)im * nat + na) * nhm * nhm;
    const double2* b1 = becp1 + ((long long)ik * nbnd + ib) * nkb + ofs;
    double2 s = make_double2(0.0, 0.0);
    for (int jh = 0; jh < nh_a; ++jh) {
        s = cadd(s, cmul(i3[jh * nhm + ih], b1[jh]));
    }
    ps_out[dst] = s;
}

// Multiply complex dvscf_s[M_act, nnr_s] * evc_r[Nk, nocc, nnr_s] -> fft_buf[M_act * Nk * nocc, nnr_s]
__global__ void k_dfpt_mul_dv_evcr(
    int M_act, int Nk, int nocc, int nnr_s,
    const double2* __restrict__ dv_s,     // [M_act * nnr_s]
    const double2* __restrict__ evc_r,    // [Nk * nocc * nnr_s]
    double2* __restrict__ out_fft         // [M_act * Nk * nocc * nnr_s]
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)M_act * Nk * nocc * nnr_s;
    if (tid >= total) return;

    int ir = (int)(tid % nnr_s);
    long long rem = tid / nnr_s;
    int ib = (int)(rem % nocc);
    rem /= nocc;
    int ik = (int)(rem % Nk);
    int im = (int)(rem / Nk);

    double2 v = dv_s[(long long)im * nnr_s + ir];
    double2 p = evc_r[((long long)ik * nocc + ib) * nnr_s + ir];
    out_fft[tid] = cmul(v, p);
}

// Gather from fft_buf[M_act * Nk * nocc, nnr_s] at igk(k+q) and add to dst[M_act * Nk * nocc, npwx]
__global__ void k_dfpt_gather_add_kpq(
    int M_act, int Nk, int nocc, int npwx, int nnr_s, double inv_Ns,
    const int* __restrict__ mode_kq_ofs,  // [M_act] -> k_idx offset for k+q (0 for gamma, (1+j)*Nk for non-gamma)
    const int* __restrict__ ngk_all,
    const int* __restrict__ igk_idx3d_s,  // [N_k_tot * npwx]
    const double2* __restrict__ fft_buf,  // [M_act * Nk * nocc * nnr_s]
    double2* __restrict__ dst             // [M_act * Nk * nocc * npwx]
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)M_act * Nk * nocc * npwx;
    if (tid >= total) return;

    int ig = (int)(tid % npwx);
    long long rem = tid / npwx;
    int ib = (int)(rem % nocc);
    rem /= nocc;
    int ik = (int)(rem % Nk);
    int im = (int)(rem / Nk);

    int ikq = mode_kq_ofs[im] + ik;
    if (ig >= ngk_all[ikq]) return;
    int idx3d = igk_idx3d_s[(long long)ikq * npwx + ig];
    double2 v = fft_buf[(((long long)im * Nk + ik) * nocc + ib) * nnr_s + idx3d];
    double2 cur = dst[tid];
    dst[tid] = make_double2(cur.x + v.x * inv_Ns, cur.y + v.y * inv_Ns);
}

// Zero padding entries (ig >= ngk[ikq]) and negate if sign < 0
__global__ void k_dfpt_mask_scale(
    int C, int nocc, int npwx, double scale,
    const int* __restrict__ item_ikq,
    const int* __restrict__ ngk_all,
    double2* __restrict__ vec
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)C * nocc * npwx;
    if (tid >= total) return;
    int ig = (int)(tid % npwx);
    long long rem = tid / npwx;
    int c = (int)(rem / nocc);
    int ikq = item_ikq[c];
    if (ig >= ngk_all[ikq]) {
        vec[tid] = make_double2(0.0, 0.0);
    } else if (scale != 1.0) {
        double2 v = vec[tid];
        vec[tid] = make_double2(v.x * scale, v.y * scale);
    }
}

// Scatter wavefunctions[C * nocc, npwx] onto fft_buf[C * nocc, nnr_s] using igk(ikq)
__global__ void k_dfpt_scatter_wfc(
    int C, int nocc, int npwx, int nnr_s,
    const int* __restrict__ item_ikq,
    const int* __restrict__ ngk_all,
    const int* __restrict__ igk_idx3d_s,
    const double2* __restrict__ psi,
    double2* __restrict__ fft_buf
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)C * nocc * npwx;
    if (tid >= total) return;
    int ig = (int)(tid % npwx);
    long long rem = tid / npwx;
    int ib = (int)(rem % nocc);
    int c = (int)(rem / nocc);
    int ikq = item_ikq[c];
    if (ig >= ngk_all[ikq]) return;
    int idx3d = igk_idx3d_s[(long long)ikq * npwx + ig];
    fft_buf[((long long)c * nocc + ib) * nnr_s + idx3d] = psi[tid];
}

// Apply real ground-state vrs[nnr_s] to fft_buf[N_wfc, nnr_s]
__global__ void k_dfpt_apply_vrs_real(
    int N_wfc, int nnr_s,
    const double* __restrict__ vrs,
    double2* __restrict__ fft_buf
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)N_wfc * nnr_s;
    if (tid >= total) return;
    int ir = (int)(tid % nnr_s);
    double v = vrs[ir];
    double2 c = fft_buf[tid];
    fft_buf[tid] = make_double2(v * c.x, v * c.y);
}

// Gather H_loc|psi> from fft_buf and add (g2kin(k+q) - e(k)) * psi -> out[C * nocc * npwx]
__global__ void k_dfpt_gather_kin_loc(
    int C, int nocc, int nbnd, int npwx, int nnr_s, double inv_Ns,
    const int* __restrict__ item_ikk,
    const int* __restrict__ item_ikq,
    const int* __restrict__ ngk_all,
    const int* __restrict__ igk_idx3d_s,
    const double* __restrict__ g2kin_all,
    const double* __restrict__ et_base,   // [Nk * nbnd]
    const double2* __restrict__ psi,
    const double2* __restrict__ fft_buf,
    double2* __restrict__ out
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)C * nocc * npwx;
    if (tid >= total) return;
    int ig = (int)(tid % npwx);
    long long rem = tid / npwx;
    int ib = (int)(rem % nocc);
    int c = (int)(rem / nocc);
    int ikk = item_ikk[c];
    int ikq = item_ikq[c];
    if (ig >= ngk_all[ikq]) {
        out[tid] = make_double2(0.0, 0.0);
        return;
    }
    int idx3d = igk_idx3d_s[(long long)ikq * npwx + ig];
    double2 vloc_p = fft_buf[((long long)c * nocc + ib) * nnr_s + idx3d];
    double kin = g2kin_all[(long long)ikq * npwx + ig] - et_base[(long long)ikk * nbnd + ib];
    double2 p = psi[tid];
    out[tid] = make_double2(kin * p.x + vloc_p.x * inv_Ns, kin * p.y + vloc_p.y * inv_Ns);
}

// Compute ps_deff[C, nocc, nkb] = (deeq - e(ikk) * qq_nt) @ becp for (H - eS)|p>
__global__ void k_dfpt_apply_deff_cg(
    int C, int nocc, int nbnd, int nkb, int nat, int nhm, int okvan,
    const int* __restrict__ item_ikk,
    const int* __restrict__ ityp, const int* __restrict__ nh, const int* __restrict__ ofsbeta,
    const double* __restrict__ deeq,
    const double* __restrict__ qq_nt,
    const double* __restrict__ et_base,
    const double2* __restrict__ becp,
    double2* __restrict__ ps_out
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)C * nocc * nkb;
    if (tid >= total) return;
    int ikb = (int)(tid % nkb);
    long long rem = tid / nkb;
    int ib = (int)(rem % nocc);
    int c = (int)(rem / nocc);
    int ikk = item_ikk[c];

    int na = 0;
    for (int a = 0; a < nat; ++a) {
        if (ikb >= ofsbeta[a] && ikb < ofsbeta[a] + nh[ityp[a]]) { na = a; break; }
    }
    int nt = ityp[na], nh_a = nh[nt], ofs = ofsbeta[na], ih = ikb - ofs;
    double e_val = et_base[(long long)ikk * nbnd + ib];
    const double* dq = deeq + (long long)na * nhm * nhm;
    const double* qq = okvan ? (qq_nt + (long long)nt * nhm * nhm) : nullptr;
    const double2* bp = becp + ((long long)c * nocc + ib) * nkb + ofs;

    double2 s = make_double2(0.0, 0.0);
    for (int jh = 0; jh < nh_a; ++jh) {
        double d = dq[jh * nhm + ih] - (okvan ? (e_val * qq[jh * nhm + ih]) : 0.0);
        s.x += d * bp[jh].x;
        s.y += d * bp[jh].y;
    }
    ps_out[tid] = s;
}

// Compute CG preconditioner z = h_diag * g, per-(c, ib) dot products <g|z> and ||g||^2,
// AND update conv_cb[cb] + atomicAdd(*n_unconv_out) directly on GPU (eliminates H2D/D2H every CG iter!)
__global__ void k_dfpt_cg_precond_dot(
    int C, int nocc, int nbnd, int npwx, double thr2,
    const int* __restrict__ item_ikk,
    const int* __restrict__ item_ikq,
    const int* __restrict__ ngk_all,
    const double* __restrict__ g2kin_all,
    const double* __restrict__ et_base,
    int* __restrict__ conv_cb,           // [C * nocc] (in/out)
    int* __restrict__ n_unconv_out,      // [1] (zeroed before)
    const double2* __restrict__ g_vec,   // [C * nocc * npwx]
    double2* __restrict__ z_vec,         // [C * nocc * npwx]
    double* __restrict__ rz_out,         // [C * nocc] = Re<g|z>
    double* __restrict__ r2_out          // [C * nocc] = <g|g>
) {
    int cb = (int)blockIdx.x;
    if (cb >= C * nocc) return;
    if (conv_cb[cb]) return;
    int c = cb / nocc, ib = cb % nocc;
    int ikk = item_ikk[c], ikq = item_ikq[c];
    int npw = ngk_all[ikq];
    double e_val = et_base[(long long)ikk * nbnd + ib];

    __shared__ double sh_rz[256], sh_r2[256];
    double arz = 0.0, ar2 = 0.0;
    const double2* gp = g_vec + (long long)cb * npwx;
    double2* zp = z_vec + (long long)cb * npwx;
    const double* g2k = g2kin_all + (long long)ikq * npwx;
    for (int ig = threadIdx.x; ig < npw; ig += blockDim.x) {
        double x = g2k[ig] - e_val;
        double inv_d = 1.0 / fmax(1.0, x);
        double2 g = gp[ig];
        double2 z = make_double2(g.x * inv_d, g.y * inv_d);
        zp[ig] = z;
        double n2 = g.x * g.x + g.y * g.y;
        ar2 += n2;
        arz += n2 * inv_d;
    }
    sh_rz[threadIdx.x] = arz; sh_r2[threadIdx.x] = ar2;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sh_rz[threadIdx.x] += sh_rz[threadIdx.x + s];
            sh_r2[threadIdx.x] += sh_r2[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        double r2 = sh_r2[0];
        rz_out[cb] = sh_rz[0];
        r2_out[cb] = r2;
        if (r2 < thr2) {
            conv_cb[cb] = 1;
        } else {
            atomicAdd(n_unconv_out, 1);
        }
    }
}

// CG direction update: p = z + beta * p (or p = z on iter 0)
__global__ void k_dfpt_cg_update_p(
    int C, int nocc, int npwx, int first_iter,
    const int* __restrict__ item_ikq, const int* __restrict__ ngk_all,
    const int* __restrict__ conv_cb,
    const double* __restrict__ rz_cur, const double* __restrict__ rz_prev,
    const double2* __restrict__ z_vec, double2* __restrict__ p_vec
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)C * nocc * npwx;
    if (tid >= total) return;
    int ig = (int)(tid % npwx);
    int cb = (int)(tid / npwx);
    int c = cb / nocc;
    if (conv_cb[cb] || ig >= ngk_all[item_ikq[c]]) {
        if (ig >= ngk_all[item_ikq[c]]) p_vec[tid] = make_double2(0.0, 0.0);
        return;
    }
    double2 z = z_vec[tid];
    if (first_iter) {
        p_vec[tid] = z;
    } else {
        double denom = rz_prev[cb];
        double beta = (denom > 1.0e-30) ? (rz_cur[cb] / denom) : 0.0;
        double2 p = p_vec[tid];
        p_vec[tid] = make_double2(z.x + beta * p.x, z.y + beta * p.y);
    }
}

// Compute per-(c, ib) pAp = Re<p | Ap>
__global__ void k_dfpt_cg_dot_pAp(
    int C, int nocc, int npwx,
    const int* __restrict__ item_ikq, const int* __restrict__ ngk_all,
    const int* __restrict__ conv_cb,
    const double2* __restrict__ p_vec, const double2* __restrict__ Ap_vec,
    double* __restrict__ pAp_out
) {
    int cb = (int)blockIdx.x;
    if (cb >= C * nocc) return;
    int c = cb / nocc;
    int npw = ngk_all[item_ikq[c]];
    __shared__ double sh[256];
    double acc = 0.0;
    if (!conv_cb[cb]) {
        const double2* pp = p_vec + (long long)cb * npwx;
        const double2* ap = Ap_vec + (long long)cb * npwx;
        for (int ig = threadIdx.x; ig < npw; ig += blockDim.x) {
            acc += pp[ig].x * ap[ig].x + pp[ig].y * ap[ig].y;
        }
    }
    sh[threadIdx.x] = acc;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) pAp_out[cb] = sh[0];
}

// CG step: x += alpha * p; r -= alpha * Ap
__global__ void k_dfpt_cg_step(
    int C, int nocc, int npwx,
    const int* __restrict__ item_ikq, const int* __restrict__ ngk_all,
    const int* __restrict__ conv_cb,
    const double* __restrict__ rz_cur, const double* __restrict__ pAp,
    const double2* __restrict__ p_vec, const double2* __restrict__ Ap_vec,
    double2* __restrict__ x_vec, double2* __restrict__ r_vec
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)C * nocc * npwx;
    if (tid >= total) return;
    int ig = (int)(tid % npwx);
    int cb = (int)(tid / npwx);
    int c = cb / nocc;
    if (conv_cb[cb] || ig >= ngk_all[item_ikq[c]]) return;
    double denom = pAp[cb];
    if (fabs(denom) < 1.0e-30) return;
    double alpha = rz_cur[cb] / denom;
    double2 p = p_vec[tid], ap = Ap_vec[tid];
    double2 x = x_vec[tid], r = r_vec[tid];
    x_vec[tid] = make_double2(x.x + alpha * p.x, x.y + alpha * p.y);
    r_vec[tid] = make_double2(r.x - alpha * ap.x, r.y - alpha * ap.y);
}

// Accumulate smooth response density drho_s[M_act, nnr_s] = sum_{k,v} (2*wk/omega) * conj(evc_r) * dpsi_r
__global__ void k_dfpt_accum_drhos(
    int M_act, int Nk, int nocc, int nnr_s, double omega,
    const double* __restrict__ wk_base,    // [Nk]
    const double2* __restrict__ evc_r,     // [Nk * nocc * nnr_s]
    const double2* __restrict__ dpsi_r,    // [M_act * Nk * nocc * nnr_s]
    double2* __restrict__ drho_s_out       // [M_act * nnr_s]
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)M_act * nnr_s;
    if (tid >= total) return;

    int ir = (int)(tid % nnr_s);
    int im = (int)(tid / nnr_s);
    double inv_om2 = 2.0 / omega;
    double re = 0.0, im_v = 0.0;
    for (int ik = 0; ik < Nk; ++ik) {
        double wgt = wk_base[ik] * inv_om2;
        for (int ib = 0; ib < nocc; ++ib) {
            double2 p0 = evc_r[((long long)ik * nocc + ib) * nnr_s + ir];
            double2 dp = dpsi_r[(((long long)im * Nk + ik) * nocc + ib) * nnr_s + ir];
            // conj(p0) * dp
            re   += wgt * (p0.x * dp.x + p0.y * dp.y);
            im_v += wgt * (p0.x * dp.y - p0.y * dp.x);
        }
    }
    drho_s_out[tid] = make_double2(re, im_v);
}

// Accumulate USPP dbecsum[M_act, nat, nh_tri] from becp1 & dbecq (exact LR_Modules/addusdbec.f90!)
__global__ void k_dfpt_addusdbec(
    int M_act, int Nk, int nocc, int nbnd, int nkb, int nat, int nh_tri,
    const double* __restrict__ wk_base,
    const int* __restrict__ ityp, const int* __restrict__ tvanp,
    const int* __restrict__ nh, const int* __restrict__ ofsbeta,
    const double2* __restrict__ becp1,    // [Nk * nbnd * nkb]
    const double2* __restrict__ dbecq,    // [M_act * Nk * nocc * nkb]
    double2* __restrict__ dbecsum_out     // [M_act * nat * nh_tri]
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)M_act * nat * nh_tri;
    if (tid >= total) return;

    int ijh_t = (int)(tid % nh_tri);
    long long rem = tid / nh_tri;
    int na = (int)(rem % nat);
    int im = (int)(rem / nat);
    int nt = ityp[na];
    if (!tvanp[nt]) {
        dbecsum_out[tid] = make_double2(0.0, 0.0);
        return;
    }
    int nh_a = nh[nt], ofs = ofsbeta[na];
    int dim = nh_a * (nh_a + 1) / 2;
    if (ijh_t >= dim) {
        dbecsum_out[tid] = make_double2(0.0, 0.0);
        return;
    }
    int ih = 0, jh = 0, cnt = 0;
    for (int i = 0; i < nh_a; ++i) {
        if (ijh_t < cnt + (nh_a - i)) { ih = i; jh = i + (ijh_t - cnt); break; }
        cnt += (nh_a - i);
    }

    double re = 0.0, im_v = 0.0;
    for (int ik = 0; ik < Nk; ++ik) {
        double w = wk_base[ik];
        for (int ib = 0; ib < nocc; ++ib) {
            const double2* b1 = becp1 + ((long long)ik * nbnd + ib) * nkb + ofs;
            const double2* db = dbecq + (((long long)im * Nk + ik) * nocc + ib) * nkb + ofs;
            double2 p1 = cmul(cconj(b1[ih]), db[jh]);
            if (ih == jh) {
                re += w * p1.x; im_v += w * p1.y;
            } else {
                double2 p2 = cmul(cconj(b1[jh]), db[ih]);
                re += w * (p1.x + p2.x); im_v += w * (p1.y + p2.y);
            }
        }
    }
    dbecsum_out[tid] = make_double2(re, im_v);
}

// Add USPP augmentation density in G-space (exact LR_Modules/lr_addusddens.f90!)
__global__ void k_dfpt_addusddens_g(
    int M_act, int ngm, int nnr, int nat, int nsp, int nh_tri,
    const int* __restrict__ mode_iq,
    const int* __restrict__ ityp, const int* __restrict__ tvanp, const int* __restrict__ nh,
    const double* __restrict__ tau, const double* __restrict__ q_all, const double* __restrict__ g_vec,
    const int* __restrict__ g_idx3d,
    const double2* __restrict__ qgmq,     // [n_q * nsp * nh_tri * ngm]
    const double2* __restrict__ dbecsum,  // [M_act * nat * nh_tri]
    double2* __restrict__ aux_fft         // [M_act * nnr] (zeroed before)
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)M_act * ngm;
    if (tid >= total) return;

    int ig = (int)(tid % ngm);
    int im = (int)(tid / ngm);
    int iq = mode_iq[im];
    double qgx = q_all[3 * iq + 0] + g_vec[3 * ig + 0];
    double qgy = q_all[3 * iq + 1] + g_vec[3 * ig + 1];
    double qgz = q_all[3 * iq + 2] + g_vec[3 * ig + 2];

    double re = 0.0, im_v = 0.0;
    for (int na = 0; na < nat; ++na) {
        int nt = ityp[na];
        if (!tvanp[nt]) continue;
        int dim = nh[nt] * (nh[nt] + 1) / 2;
        double arg = TPI * (qgx * tau[3 * na + 0] + qgy * tau[3 * na + 1] + qgz * tau[3 * na + 2]);
        double2 sk = make_double2(cos(arg), -sin(arg));
        const double2* qg_base = qgmq + ((long long)iq * nsp + nt) * nh_tri * ngm;
        const double2* db = dbecsum + ((long long)im * nat + na) * nh_tri;
        for (int ijh = 0; ijh < dim; ++ijh) {
            double2 q_sk = cmul(qg_base[(long long)ijh * ngm + ig], sk);
            double2 prod = cmul(q_sk, db[ijh]);
            re += 2.0 * prod.x; im_v += 2.0 * prod.y;
        }
    }
    aux_fft[(long long)im * nnr + g_idx3d[ig]] = make_double2(re, im_v);
}

// Add Pulay USPP augmentation density in G-space for ALL M_tot = n_q * 3 * nat modes!
// Exact PHonon/PH/addusddens_pulay.f90:203-245
__global__ void k_dfpt_addusddens_pulay_g(
    int n_q, int nat, int nsp, int ngm, int nnr, int nh_tri, double tpiba,
    const int* __restrict__ ityp, const int* __restrict__ tvanp, const int* __restrict__ nh,
    const double* __restrict__ tau, const double* __restrict__ q_all, const double* __restrict__ g_vec,
    const int* __restrict__ g_idx3d,
    const double2* __restrict__ qgmq,       // [n_q * nsp * nh_tri * ngm]
    const double2* __restrict__ dbec_orth,  // [M_tot * nat * nh_tri]
    const double* __restrict__ becsum,      // [nat * nh_tri]
    const double* __restrict__ alphasum,    // [nat * 3 * nh_tri]
    double2* __restrict__ aux_fft           // [M_tot * nnr] (zeroed before)
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long M_tot = (long long)n_q * 3 * nat;
    long long total = M_tot * ngm;
    if (tid >= total) return;

    int ig = (int)(tid % ngm);
    long long p = tid / ngm;
    int iq = (int)(p / (3 * nat));
    int mu = (int)(p % (3 * nat));
    int na_move = mu / 3;
    int ipol = mu % 3;

    double qgx = q_all[3 * iq + 0] + g_vec[3 * ig + 0];
    double qgy = q_all[3 * iq + 1] + g_vec[3 * ig + 1];
    double qgz = q_all[3 * iq + 2] + g_vec[3 * ig + 2];
    double qg_p = (ipol == 0) ? qgx : ((ipol == 1) ? qgy : qgz);

    double re = 0.0, im_v = 0.0;
    for (int na = 0; na < nat; ++na) {
        int nt = ityp[na];
        if (!tvanp[nt]) continue;
        int dim = nh[nt] * (nh[nt] + 1) / 2;
        double arg = TPI * (qgx * tau[3 * na + 0] + qgy * tau[3 * na + 1] + qgz * tau[3 * na + 2]);
        double2 sk = make_double2(cos(arg), -sin(arg));
        const double2* qg_base = qgmq + ((long long)iq * nsp + nt) * nh_tri * ngm;
        const double2* db = dbec_orth + (p * nat + na) * nh_tri;
        for (int ijh = 0; ijh < dim; ++ijh) {
            double2 zsum = db[ijh];
            if (na == na_move) {
                zsum.x += alphasum[((long long)na * 3 + ipol) * nh_tri + ijh];
                // fact = (0, -tpiba), add (-i * tpiba * qg_p * becsum)
                zsum.y += -tpiba * qg_p * becsum[(long long)na * nh_tri + ijh];
            }
            double2 q_sk = cmul(qg_base[(long long)ijh * ngm + ig], sk);
            double2 prod = cmul(q_sk, zsum);
            re += prod.x; im_v += prod.y;
        }
    }
    aux_fft[p * nnr + g_idx3d[ig]] = make_double2(re, im_v);
}

// Smooth <-> Dense complex 3D grid interpolation via G-space (exact fft_interpolate!)
__global__ void k_dfpt_interp_s2p_g(
    int M, int ngms, int nnr_s, int nnr, double inv_Ns,
    const int* __restrict__ g_idx3d_s, const int* __restrict__ g_idx3d,
    const double2* __restrict__ src_s_fft,  // [M * nnr_s] (after FWFFT)
    double2* __restrict__ dst_p_fft         // [M * nnr] (zeroed before, ready for INVFFT)
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)M * ngms;
    if (tid >= total) return;
    int ig = (int)(tid % ngms);
    int im = (int)(tid / ngms);
    double2 v = src_s_fft[(long long)im * nnr_s + g_idx3d_s[ig]];
    dst_p_fft[(long long)im * nnr + g_idx3d[ig]] = make_double2(v.x * inv_Ns, v.y * inv_Ns);
}

__global__ void k_dfpt_interp_p2s_g(
    int M, int ngms, int nnr, int nnr_s, double inv_Np,
    const int* __restrict__ g_idx3d, const int* __restrict__ g_idx3d_s,
    const double2* __restrict__ src_p_fft,  // [M * nnr] (after FWFFT)
    double2* __restrict__ dst_s_fft         // [M * nnr_s] (zeroed before, ready for INVFFT)
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)M * ngms;
    if (tid >= total) return;
    int ig = (int)(tid % ngms);
    int im = (int)(tid / ngms);
    double2 v = src_p_fft[(long long)im * nnr + g_idx3d[ig]];
    dst_s_fft[(long long)im * nnr_s + g_idx3d_s[ig]] = make_double2(v.x * inv_Np, v.y * inv_Np);
}

// Extract G-space vector [M, ngm] from 3D FFT [M, nnr] with scaling 1/nnr
__global__ void k_dfpt_extract_g(
    int M, int ngm, int nnr, double inv_Np,
    const int* __restrict__ g_idx3d,
    const double2* __restrict__ src_fft,
    double2* __restrict__ dst_g
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)M * ngm;
    if (tid >= total) return;
    int ig = (int)(tid % ngm);
    int im = (int)(tid / ngm);
    double2 v = src_fft[(long long)im * nnr + g_idx3d[ig]];
    dst_g[tid] = make_double2(v.x * inv_Np, v.y * inv_Np);
}

// Batched DFPT Hartree + GGA gradient scatter:
//   vh_fft[im, idx3d] = (4*pi*e2 / (|q+G|^2 * tpiba2)) * drho_g[im, ig]  (if |q+G|^2 > 1e-8)
//   grad_fft[im, d, idx3d] = i * tpiba * (q+G)_d * drho_tot_g[im, ig]    (if has_gga)
__global__ void k_dfpt_hartree_and_grad_g(
    int M, int ngm, int nnr, int has_gga, int do_hartree, double tpiba, double tpiba2,
    const int* __restrict__ mode_iq,
    const double* __restrict__ q_all, const double* __restrict__ g_vec,
    const int* __restrict__ g_idx3d,
    const double2* __restrict__ drho_g,      // [M * ngm] (valence only, for Hartree)
    const double2* __restrict__ drho_tot_g,  // [M * ngm] (valence + core, for GGA)
    double2* __restrict__ vh_fft,            // [M * nnr] (zeroed before)
    double2* __restrict__ grad_fft           // [M * 3 * nnr] (zeroed before, if has_gga)
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)M * ngm;
    if (tid >= total) return;
    int ig = (int)(tid % ngm);
    int im = (int)(tid / ngm);
    int iq = mode_iq[im];
    int idx3d = g_idx3d[ig];

    double qgx = q_all[3 * iq + 0] + g_vec[3 * ig + 0];
    double qgy = q_all[3 * iq + 1] + g_vec[3 * ig + 1];
    double qgz = q_all[3 * iq + 2] + g_vec[3 * ig + 2];
    double qg2 = (qgx * qgx + qgy * qgy + qgz * qgz) * tpiba2;

    if (do_hartree && qg2 > 1.0e-8) {
        double fac = FPI * E2 / qg2;
        double2 dg = drho_g[tid];
        vh_fft[(long long)im * nnr + idx3d] = make_double2(fac * dg.x, fac * dg.y);
    }
    if (has_gga) {
        double2 dt = drho_tot_g[tid];
        double tx = tpiba * qgx, ty = tpiba * qgy, tz = tpiba * qgz;
        // i * t * (dt.x + i dt.y) = (-t * dt.y, +t * dt.x)
        grad_fft[(long long)(im * 3 + 0) * nnr + idx3d] = make_double2(-tx * dt.y, tx * dt.x);
        grad_fft[(long long)(im * 3 + 1) * nnr + idx3d] = make_double2(-ty * dt.y, ty * dt.x);
        grad_fft[(long long)(im * 3 + 2) * nnr + idx3d] = make_double2(-tz * dt.y, tz * dt.x);
    }
}

// Precompute ground-state XC 2nd derivatives ONCE (exact QE dmuxc + XClib/dgcxc_unpol + setup_dgc!)
__global__ void k_dfpt_setup_dxc(
    int nnr, int has_gga, int is_pbesol,
    const double* __restrict__ rho0_tot,   // [nnr] (rho_0 + rho_core)
    const double* __restrict__ grho0,      // [3 * nnr] or nullptr
    double* __restrict__ dmuxc_out,        // [nnr]
    double* __restrict__ dvxc_rr_out,      // [nnr]
    double* __restrict__ dvxc_sr_out,      // [nnr]
    double* __restrict__ dvxc_ss_out,      // [nnr]
    double* __restrict__ dvxc_s_out        // [nnr]
) {
    int ir = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (ir >= nnr) return;

    double r = rho0_tot[ir];
    double dm = 0.0;
    constexpr double pi34 = 0.6203504908994;
    if (r > 1.0e-10) {
        double dr = fmin(1.0e-6, 1.0e-3 * r);
        double ex, vx_p, ec, vc_p, vx_m, vc_m;
        double rsp = pi34 / cbrt(r + dr);
        dev_slater(rsp, ex, vx_p); dev_pw(rsp, ec, vc_p);
        double rsm = pi34 / cbrt(r - dr);
        dev_slater(rsm, ex, vx_m); dev_pw(rsm, ec, vc_m);
        dm = E2 * 0.5 * ((vx_p + vc_p) - (vx_m + vc_m)) / dr;
    }
    dmuxc_out[ir] = dm;

    double rr = 0.0, sr = 0.0, ss = 0.0, vs = 0.0;
    if (has_gga) {
        double gx = grho0[0 * nnr + ir], gy = grho0[1 * nnr + ir], gz = grho0[2 * nnr + ir];
        double s2 = gx * gx + gy * gy + gz * gz;
        // Exact QE dgradcorr.f90:110 thresholds: epsr = 1e-6, epsg = 1e-10
        if (fabs(r) > 1.0e-6 && s2 > 1.0e-10) {
            double s = sqrt(s2);
            double dr = fmin(1.0e-4, 1.0e-2 * r);
            double ds = fmin(1.0e-4, 1.0e-2 * s);
            auto eval_gga = [&](double rv, double s2v, double& v1, double& v2) {
                double sx = 0.0, v1x = 0.0, v2x = 0.0, sc = 0.0, v1c = 0.0, v2c = 0.0;
                if (rv > 1.0e-6 && s2v > 1.0e-10) {
                    dev_pbex(rv, s2v, is_pbesol, sx, v1x, v2x);
                    dev_pbec(rv, s2v, is_pbesol, sc, v1c, v2c);
                }
                v1 = v1x + v1c;
                v2 = v2x + v2c;
            };
            double v1_rp, v2_rp, v1_rm, v2_rm, v1_sp, v2_sp, v1_sm, v2_sm, v1_0, v2_0;
            eval_gga(r + dr, s2, v1_rp, v2_rp);
            eval_gga(r - dr, s2, v1_rm, v2_rm);
            eval_gga(r, (s + ds) * (s + ds), v1_sp, v2_sp);
            eval_gga(r, (s - ds) * (s - ds), v1_sm, v2_sm);
            eval_gga(r, s2, v1_0, v2_0);
            // Exact XClib/qe_drivers_d_gga.f90:106-115 + setup_dgc.f90:165 (in Rydberg = E2 * Hartree!)
            rr = E2 * 0.5 * (v1_rp - v1_rm) / dr;
            sr = E2 * 0.25 * ((v2_rp - v2_rm) / dr + (v1_sp - v1_sm) / (ds * s));
            ss = E2 * 0.5 * (v2_sp - v2_sm) / (ds * s);
            vs = E2 * v2_0;
        }
    }
    dvxc_rr_out[ir] = rr;
    dvxc_sr_out[ir] = sr;
    dvxc_ss_out[ir] = ss;
    dvxc_s_out[ir]  = vs;
}

// Apply exact QE LDA dmuxc + GGA dgradcorr (LR_Modules/dgradcorr.f90:104-128)!
__global__ void k_dfpt_apply_dxc(
    int M, int nnr, int has_gga,
    const double* __restrict__ grho0,      // [3 * nnr] or nullptr
    const double* __restrict__ dmuxc,      // [nnr]
    const double* __restrict__ dvxc_rr,    // [nnr]
    const double* __restrict__ dvxc_sr,    // [nnr]
    const double* __restrict__ dvxc_ss,    // [nnr]
    const double* __restrict__ dvxc_s,     // [nnr]
    const double2* __restrict__ drho_tot,  // [M * nnr] (drho + drhoc)
    const double2* __restrict__ dgrad_r,   // [M * 3 * nnr] or nullptr
    double2* __restrict__ dv1_out,         // [M * nnr]
    double2* __restrict__ dh_out           // [M * 3 * nnr] or nullptr
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)M * nnr;
    if (tid >= total) return;

    int ir = (int)(tid % nnr);
    int im = (int)(tid / nnr);
    double2 dr = drho_tot[tid];
    double dm = dmuxc[ir];
    double2 v1 = make_double2(dm * dr.x, dm * dr.y);

    if (has_gga) {
        double rr = dvxc_rr[ir], sr = dvxc_sr[ir], ss = dvxc_ss[ir], vs = dvxc_s[ir];
        double g0x = grho0[0 * nnr + ir], g0y = grho0[1 * nnr + ir], g0z = grho0[2 * nnr + ir];
        double2 dgx = dgrad_r[(long long)(im * 3 + 0) * nnr + ir];
        double2 dgy = dgrad_r[(long long)(im * 3 + 1) * nnr + ir];
        double2 dgz = dgrad_r[(long long)(im * 3 + 2) * nnr + ir];
        // s1 = grho0 . gdrho
        double2 s1 = make_double2(g0x * dgx.x + g0y * dgy.x + g0z * dgz.x,
                                  g0x * dgx.y + g0y * dgy.y + g0z * dgz.y);
        v1.x += rr * dr.x + sr * s1.x;
        v1.y += rr * dr.y + sr * s1.y;
        double2 c_gr = make_double2(sr * dr.x + ss * s1.x, sr * dr.y + ss * s1.y);
        dh_out[(long long)(im * 3 + 0) * nnr + ir] = make_double2(c_gr.x * g0x + vs * dgx.x, c_gr.y * g0x + vs * dgx.y);
        dh_out[(long long)(im * 3 + 1) * nnr + ir] = make_double2(c_gr.x * g0y + vs * dgy.x, c_gr.y * g0y + vs * dgy.y);
        dh_out[(long long)(im * 3 + 2) * nnr + ir] = make_double2(c_gr.x * g0z + vs * dgz.x, c_gr.y * g0z + vs * dgz.y);
    }
    dv1_out[tid] = v1;
}

// Assemble exact ngm-filtered G-space dv_out = dv1_g - div_g + vh_g (matches LR_Modules/dv_of_drho.f90:219-247!)
__global__ void k_dfpt_assemble_dv_g(
    int M, int ngm, int nnr, int has_gga, int do_hartree, double tpiba, double tpiba2, double inv_Np,
    const int* __restrict__ mode_iq,
    const double* __restrict__ q_all, const double* __restrict__ g_vec,
    const int* __restrict__ g_idx3d,
    const double2* __restrict__ drho_g,     // [M * ngm] (valence only, for Hartree)
    const double2* __restrict__ dv1_fft,    // [M * nnr] (after FWFFT)
    const double2* __restrict__ dh_fft,     // [M * 3 * nnr] (after FWFFT) or nullptr
    double2* __restrict__ dv_out_fft        // [M * nnr] (zeroed before, ready for INVFFT!)
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)M * ngm;
    if (tid >= total) return;

    int ig = (int)(tid % ngm);
    int im = (int)(tid / ngm);
    int iq = mode_iq[im];
    int idx3d = g_idx3d[ig];

    double qgx = q_all[3 * iq + 0] + g_vec[3 * ig + 0];
    double qgy = q_all[3 * iq + 1] + g_vec[3 * ig + 1];
    double qgz = q_all[3 * iq + 2] + g_vec[3 * ig + 2];

    double2 v = dv1_fft[(long long)im * nnr + idx3d];
    double re = v.x * inv_Np;
    double im_v = v.y * inv_Np;

    if (has_gga) {
        double s = tpiba * inv_Np;
        double sx = s * qgx, sy = s * qgy, sz = s * qgz;
        double2 hx = dh_fft[(long long)(im * 3 + 0) * nnr + idx3d];
        double2 hy = dh_fft[(long long)(im * 3 + 1) * nnr + idx3d];
        double2 hz = dh_fft[(long long)(im * 3 + 2) * nnr + idx3d];
        // dh = i * (q+G) . h = (-dot_im, +dot_re); subtract dh!
        double dot_re = sx * hx.x + sy * hy.x + sz * hz.x;
        double dot_im = sx * hx.y + sy * hy.y + sz * hz.y;
        re   -= (-dot_im);
        im_v -= (+dot_re);
    }
    if (do_hartree) {
        double qg2 = (qgx * qgx + qgy * qgy + qgz * qgz) * tpiba2;
        if (qg2 > 1.0e-8) {
            double fac = FPI * E2 / qg2;
            double2 dg = drho_g[tid];
            re   += fac * dg.x;
            im_v += fac * dg.y;
        }
    }
    dv_out_fft[(long long)im * nnr + idx3d] = make_double2(re, im_v);
}

// Compute USPP orthogonalization ps1_orth[M_tot, Nk, nocc, nbnd] (exact PHonon/PH/incdrhous.f90:99)
__global__ void k_dfpt_incdrhous_ps1(
    int n_q, int nat, int Nk, int nocc, int nbnd, int nkb, int nhm,
    const int* __restrict__ ityp, const int* __restrict__ tvanp,
    const int* __restrict__ nh, const int* __restrict__ ofsbeta,
    const double* __restrict__ qq_nt,      // [nsp * nhm * nhm]
    const int* __restrict__ q_kq_ofs,      // [n_q]
    const double2* __restrict__ becp1,     // [Nk * nbnd * nkb]
    const double2* __restrict__ alphap,    // [3 * Nk * nbnd * nkb]
    const double2* __restrict__ becq_all,  // [N_k_tot * nbnd * nkb]
    const double2* __restrict__ alpq_all,  // [3 * N_k_tot * nbnd * nkb]
    int N_k_tot,
    double2* __restrict__ ps1_out          // [M_tot * Nk * nocc * nbnd] (stored [jbnd, ibnd] for evq @ ps1!)
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long M_tot = (long long)n_q * 3 * nat;
    long long total = M_tot * Nk * nocc * nbnd;
    if (tid >= total) return;

    // Layout per (p, ik): col-major [nbnd, nocc] -> col ib, row jb so evq[npwx, nbnd] @ ps1[nbnd, nocc] = dpsi[npwx, nocc]!
    int jb = (int)(tid % nbnd);
    long long rem = tid / nbnd;
    int ib = (int)(rem % nocc);
    rem /= nocc;
    int ik = (int)(rem % Nk);
    long long p = rem / Nk;
    int iq = (int)(p / (3 * nat));
    int mu = (int)(p % (3 * nat));
    int na = mu / 3;
    int ipol = mu % 3;

    // For insulators: wgg(ib, jb) = 1.0 iff ib < nocc && jb < nocc, else 0.0!
    if (jb >= nocc) {
        ps1_out[tid] = make_double2(0.0, 0.0);
        return;
    }
    int nt = ityp[na];
    if (!tvanp[nt]) {
        ps1_out[tid] = make_double2(0.0, 0.0);
        return;
    }
    int nh_a = nh[nt], ofs = ofsbeta[na];
    int ikq = q_kq_ofs[iq] + ik;
    const double* qq = qq_nt + (long long)nt * nhm * nhm;
    const double2* b1 = becp1 + ((long long)ik * nbnd + ib) * nkb + ofs;
    const double2* a1 = alphap + (((long long)ipol * Nk + ik) * nbnd + ib) * nkb + ofs;
    const double2* bq = becq_all + ((long long)ikq * nbnd + jb) * nkb + ofs;
    const double2* aq = alpq_all + (((long long)ipol * N_k_tot + ikq) * nbnd + jb) * nkb + ofs;

    double2 s = make_double2(0.0, 0.0);
    for (int ih = 0; ih < nh_a; ++ih) {
        for (int jh = 0; jh < nh_a; ++jh) {
            double qv = -qq[jh * nhm + ih];
            double2 t1 = cmul(a1[ih], cconj(bq[jh]));
            double2 t2 = cmul(b1[ih], cconj(aq[jh]));
            s.x += qv * (t1.x + t2.x);
            s.y += qv * (t1.y + t2.y);
        }
    }
    ps1_out[tid] = s;
}

// Elementwise complex add dst[i] += src[i]
__global__ void k_dfpt_zadd(long long n, const double2* __restrict__ src, double2* __restrict__ dst) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    dst[tid].x += src[tid].x;
    dst[tid].y += src[tid].y;
}

__global__ void k_dfpt_zsub(long long n, const double2* __restrict__ a, const double2* __restrict__ b, double2* __restrict__ dst) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    dst[tid].x = a[tid].x - b[tid].x;
    dst[tid].y = a[tid].y - b[tid].y;
}

// Real-to-complex pack for ground-state rho0_tot -> grad rho0
__global__ void k_dfpt_pack_rho0(int nnr, const double* __restrict__ rho_r, const double* __restrict__ rho_core,
                                 double* __restrict__ rho0_tot, double2* __restrict__ fft_buf) {
    int ir = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (ir >= nnr) return;
    double r = rho_r[ir] + rho_core[ir];
    rho0_tot[ir] = r;
    fft_buf[ir] = make_double2(r, 0.0);
}

__global__ void k_dfpt_grad_rho0_g(int ngm, int nnr, double tpiba, double inv_Np,
                                   const double* __restrict__ g_vec, const int* __restrict__ g_idx3d,
                                   const double2* __restrict__ rho0_fft, double2* __restrict__ grad_fft) {
    int ig = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (ig >= ngm) return;
    int idx3d = g_idx3d[ig];
    double2 rg = rho0_fft[idx3d];
    double s = tpiba * inv_Np;
    double gx = s * g_vec[3 * ig + 0], gy = s * g_vec[3 * ig + 1], gz = s * g_vec[3 * ig + 2];
    grad_fft[0 * nnr + idx3d] = make_double2(-gx * rg.y, gx * rg.x);
    grad_fft[1 * nnr + idx3d] = make_double2(-gy * rg.y, gy * rg.x);
    grad_fft[2 * nnr + idx3d] = make_double2(-gz * rg.y, gz * rg.x);
}

__global__ void k_dfpt_extract_grho0(int nnr, const double2* __restrict__ grad_fft, double* __restrict__ grho0) {
    int ir = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (ir >= nnr) return;
    grho0[0 * nnr + ir] = grad_fft[0 * nnr + ir].x;
    grho0[1 * nnr + ir] = grad_fft[1 * nnr + ir].x;
    grho0[2 * nnr + ir] = grad_fft[2 * nnr + ir].x;
}

// Davidson residual & preconditioner for DFPT full-BZ k-mesh initialization
__global__ void k_dfpt_dav_res_precond(
    int C, int nbnd, int nbndx, int npwx, int okvan,
    const int* __restrict__ ck_sub, const int* __restrict__ ngk_all,
    const double* __restrict__ hdiag_c, const double* __restrict__ sdiag_c,
    const double* __restrict__ ew_c, const double2* __restrict__ spsi_rot,
    double2* __restrict__ res_out, double* __restrict__ r2_out
) {
    int cb = (int)blockIdx.x;
    if (cb >= C * nbnd) return;
    int c = cb / nbnd, ib = cb % nbnd;
    int npw = ngk_all[ck_sub[c]];
    double ev = ew_c[(long long)c * nbndx + ib];
    double2* rp = res_out + ((long long)c * nbndx + ib) * npwx;
    const double2* sp = spsi_rot + ((long long)c * nbnd + ib) * npwx;
    const double* hd = hdiag_c + (long long)c * npwx;
    const double* sd = okvan ? (sdiag_c + (long long)c * npwx) : nullptr;

    __shared__ double sh[256];
    double acc = 0.0;
    for (int ig = threadIdx.x; ig < npw; ig += blockDim.x) {
        double rx = rp[ig].x - ev * sp[ig].x;
        double ry = rp[ig].y - ev * sp[ig].y;
        acc += rx * rx + ry * ry;
        double x = hd[ig] - ev * (okvan ? sd[ig] : 1.0);
        double inv_d = 1.0 / fmax(1.0, fabs(x));
        rp[ig] = make_double2(rx * inv_d, ry * inv_d);
    }
    for (int ig = npw + threadIdx.x; ig < npwx; ig += blockDim.x) {
        rp[ig] = make_double2(0.0, 0.0);
    }
    sh[threadIdx.x] = acc;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) r2_out[cb] = sh[0];
}

__global__ void k_dfpt_dav_normalize_cols(
    int C, int nbnd, int nbndx, int npwx, int seed_ofs,
    const int* __restrict__ ck_sub, const int* __restrict__ ngk_all,
    double2* __restrict__ cols
) {
    int cb = (int)blockIdx.x;
    if (cb >= C * nbnd) return;
    int c = cb / nbnd, ib = cb % nbnd;
    int npw = ngk_all[ck_sub[c]];
    double2* col = cols + ((long long)c * nbndx + ib) * npwx;
    __shared__ double sh[256];
    double acc = 0.0;
    for (int ig = threadIdx.x; ig < npw; ig += blockDim.x) acc += col[ig].x * col[ig].x + col[ig].y * col[ig].y;
    sh[threadIdx.x] = acc;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    double nrm = sqrt(sh[0]);
    if (nrm > 1.0e-7) {
        double inv = 1.0 / nrm;
        for (int ig = threadIdx.x; ig < npw; ig += blockDim.x) {
            col[ig].x *= inv; col[ig].y *= inv;
        }
    } else {
        int idx = (seed_ofs + ib * 7 + c * 3) % max(1, npw);
        for (int ig = threadIdx.x; ig < npw; ig += blockDim.x) {
            col[ig] = (ig == idx) ? make_double2(1.0, 0.0) : make_double2(0.0, 0.0);
        }
    }
}

// Intra-block 2-pass Modified Gram-Schmidt on nbnd columns [cols + ib*npwx] per k-point c
// Preserves S-orthogonality to psi_c[0..nbase-1] while guaranteeing strict linear independence!
__global__ void k_dfpt_dav_mgs_block(
    int C, int nbnd, int nbndx, int npwx,
    const int* __restrict__ ck_sub, const int* __restrict__ ngk_all,
    double2* __restrict__ cols
) {
    int c = (int)blockIdx.x;
    if (c >= C) return;
    int npw = ngk_all[ck_sub[c]];
    __shared__ double sh_re[256], sh_im[256];

    for (int ib = 0; ib < nbnd; ++ib) {
        double2* ci = cols + ((long long)c * nbndx + ib) * npwx;
        for (int pass = 0; pass < 2; ++pass) {
            for (int jb = 0; jb < ib; ++jb) {
                const double2* cj = cols + ((long long)c * nbndx + jb) * npwx;
                double dre = 0.0, dim = 0.0;
                for (int ig = threadIdx.x; ig < npw; ig += blockDim.x) {
                    dre += cj[ig].x * ci[ig].x + cj[ig].y * ci[ig].y;
                    dim += cj[ig].x * ci[ig].y - cj[ig].y * ci[ig].x;
                }
                sh_re[threadIdx.x] = dre; sh_im[threadIdx.x] = dim;
                __syncthreads();
                for (int s = blockDim.x / 2; s > 0; s >>= 1) {
                    if (threadIdx.x < s) {
                        sh_re[threadIdx.x] += sh_re[threadIdx.x + s];
                        sh_im[threadIdx.x] += sh_im[threadIdx.x + s];
                    }
                    __syncthreads();
                }
                double ore = sh_re[0], oim = sh_im[0];
                for (int ig = threadIdx.x; ig < npw; ig += blockDim.x) {
                    ci[ig].x -= (cj[ig].x * ore - cj[ig].y * oim);
                    ci[ig].y -= (cj[ig].x * oim + cj[ig].y * ore);
                }
                __syncthreads();
            }
        }
        double n2 = 0.0;
        for (int ig = threadIdx.x; ig < npw; ig += blockDim.x) n2 += ci[ig].x * ci[ig].x + ci[ig].y * ci[ig].y;
        sh_re[threadIdx.x] = n2;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) sh_re[threadIdx.x] += sh_re[threadIdx.x + s];
            __syncthreads();
        }
        double nrm = sqrt(sh_re[0]);
        if (nrm > 1.0e-12) {
            double inv = 1.0 / nrm;
            for (int ig = threadIdx.x; ig < npw; ig += blockDim.x) {
                ci[ig].x *= inv; ci[ig].y *= inv;
            }
        }
        __syncthreads();
    }
}

// Multiply i*tpiba*(k+q+G)_ipol onto dpsi[C_tot, nocc, npwx] for dalpq
__global__ void k_dfpt_mul_ikg_items(
    int C_tot, int nocc, int npwx, int ipol, double tpiba,
    const int* __restrict__ item_ikq, const double* __restrict__ xk_all,
    const int* __restrict__ ngk_all, const int* __restrict__ igk_all,
    const double* __restrict__ g_vec, const double2* __restrict__ dpsi,
    double2* __restrict__ out
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)C_tot * nocc * npwx;
    if (tid >= total) return;
    int ig = (int)(tid % npwx);
    long long rem = tid / npwx;
    int c = (int)(rem / nocc);
    int ikq = item_ikq[c];
    if (ig >= ngk_all[ikq]) { out[tid] = make_double2(0.0, 0.0); return; }
    int iig = igk_all[(long long)ikq * npwx + ig];
    double gk_p = (xk_all[3 * ikq + ipol] + g_vec[3 * iig + ipol]) * tpiba;
    double2 v = dpsi[tid];
    out[tid] = make_double2(-gk_p * v.y, gk_p * v.x);
}

// Multiply -tpiba2 * (k+G)_ic * (k+G)_jc onto base evc[Nk, nbnd, npwx] -> aux[Nk, nocc, npwx] for gammap
__global__ void k_dfpt_mul_neg_kk_base(
    int Nk, int nocc, int nbnd, int npwx, int ic, int jc, double tpiba2,
    const double* __restrict__ xk_all, const int* __restrict__ ngk_all,
    const int* __restrict__ igk_all, const double* __restrict__ g_vec,
    const double2* __restrict__ evc, double2* __restrict__ out
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)Nk * nocc * npwx;
    if (tid >= total) return;
    int ig = (int)(tid % npwx);
    long long rem = tid / npwx;
    int ib = (int)(rem % nocc);
    int ik = (int)(rem / nocc);
    if (ig >= ngk_all[ik]) { out[tid] = make_double2(0.0, 0.0); return; }
    int iig = igk_all[(long long)ik * npwx + ig];
    double ki = xk_all[3 * ik + ic] + g_vec[3 * iig + ic];
    double kj = xk_all[3 * ik + jc] + g_vec[3 * iig + jc];
    double fac = -tpiba2 * ki * kj;
    double2 v = evc[((long long)ik * nbnd + ib) * npwx + ig];
    out[tid] = make_double2(fac * v.x, fac * v.y);
}

// ----------------------------------------------------------------------------
// 3. Host Exact Dynamical Matrix Utilities (d2ionq, Hermitian eigensolver)
// ----------------------------------------------------------------------------

// Exact port of PHonon/PH/d2ionq.f90 (G-space + real-space Ewald 2nd derivative)
static void dfpt_compute_d2ionq_host(
    int nat, int nsp, int ngm, double alat, double omega, double gcutm,
    const int* ityp, const double* zv, const double* at, const double* bg,
    const double* tau, const double* g_vec, const double* gg,
    const double q[3], std::vector<double2>& dyn_out // [3*nat * 3*nat], row-major (nu_i * 3*nat + nu_j)
) {
    int nmodes = 3 * nat;
    double tpiba2 = (TPI / alat) * (TPI / alat);
    double charge = 0.0;
    for (int na = 0; na < nat; ++na) charge += zv[ityp[na]];

    double alpha = 2.9;
    while (alpha > 0.15) {
        alpha -= 0.1;
        double ub = 2.0 * charge * charge * sqrt(2.0 * alpha / TPI) * erfc(sqrt(tpiba2 * gcutm / (4.0 * alpha)));
        if (ub <= 1.0e-9) break;
    }

    std::vector<double> facq(ngm, 0.0), fac(ngm, 0.0);
    for (int ng = 0; ng < ngm; ++ng) {
        double qgx = g_vec[3 * ng + 0] + q[0];
        double qgy = g_vec[3 * ng + 1] + q[1];
        double qgz = g_vec[3 * ng + 2] + q[2];
        double gtq2 = (qgx * qgx + qgy * qgy + qgz * qgz) * tpiba2;
        if (fabs(gtq2) > 1.0e-8) {
            facq[ng] = -E2 * FPI * tpiba2 / omega * exp(-gtq2 / (4.0 * alpha)) / gtq2;
        }
        double gt2 = gg[ng] * tpiba2;
        if (fabs(gt2) > 1.0e-8) {
            fac[ng] = -E2 * FPI * tpiba2 / omega * exp(-gt2 / (4.0 * alpha)) / gt2;
        }
    }

    std::vector<double2> dy3((size_t)nmodes * nmodes, make_double2(0.0, 0.0));
    // Reciprocal space
    for (int na = 0; na < nat; ++na) {
        int nta = ityp[na];
        double dy2_re[3][3] = {};
        for (int nb = 0; nb < nat; ++nb) {
            int ntb = ityp[nb];
            double zvab = zv[nta] * zv[ntb];
            double dtau[3] = {
                tau[3 * na + 0] - tau[3 * nb + 0],
                tau[3 * na + 1] - tau[3 * nb + 1],
                tau[3 * na + 2] - tau[3 * nb + 2]
            };
            double argq = TPI * (q[0] * dtau[0] + q[1] * dtau[1] + q[2] * dtau[2]);
            double dy1_re[3][3] = {}, dy1_im[3][3] = {};
            for (int ng = 0; ng < ngm; ++ng) {
                double gx = g_vec[3 * ng + 0], gy = g_vec[3 * ng + 1], gz = g_vec[3 * ng + 2];
                double arg = TPI * (gx * dtau[0] + gy * dtau[1] + gz * dtau[2]);
                double fnat = fac[ng] * zvab * cos(arg);
                double fqc = facq[ng] * zvab * cos(arg + argq);
                double fqs = facq[ng] * zvab * sin(arg + argq);
                double qgv[3] = {q[0] + gx, q[1] + gy, q[2] + gz};
                double gv[3] = {gx, gy, gz};
                for (int ic = 0; ic < 3; ++ic) {
                    for (int jc = 0; jc < 3; ++jc) {
                        double qq = qgv[ic] * qgv[jc];
                        dy1_re[ic][jc] += fqc * qq;
                        dy1_im[ic][jc] += fqs * qq;
                        dy2_re[ic][jc] += fnat * gv[ic] * gv[jc];
                    }
                }
            }
            for (int ic = 0; ic < 3; ++ic) {
                for (int jc = 0; jc < 3; ++jc) {
                    dy3[(3 * na + ic) * nmodes + (3 * nb + jc)].x += dy1_re[ic][jc];
                    dy3[(3 * na + ic) * nmodes + (3 * nb + jc)].y += dy1_im[ic][jc];
                }
            }
        }
        for (int ic = 0; ic < 3; ++ic) {
            for (int jc = 0; jc < 3; ++jc) {
                dy3[(3 * na + ic) * nmodes + (3 * na + jc)].x -= dy2_re[ic][jc];
            }
        }
    }

    // Real space (exact port of d2ionq.f90:243-294)
    double rmax = 5.0 / sqrt(alpha) / alat;
    double rmax2 = rmax * rmax;
    int nm[3];
    for (int d = 0; d < 3; ++d) {
        double bn = sqrt(bg[3 * d + 0] * bg[3 * d + 0] + bg[3 * d + 1] * bg[3 * d + 1] + bg[3 * d + 2] * bg[3 * d + 2]);
        nm[d] = (int)ceil(rmax * bn) + 2;
    }
    double sqa = sqrt(alpha);
    double c_erfc = sqrt(8.0 / TPI);
    for (int na = 0; na < nat; ++na) {
        int nta = ityp[na];
        for (int nb = 0; nb < nat; ++nb) {
            int ntb = ityp[nb];
            double zvab = E2 * zv[nta] * zv[ntb];
            double dtau[3] = {
                tau[3 * na + 0] - tau[3 * nb + 0],
                tau[3 * na + 1] - tau[3 * nb + 1],
                tau[3 * na + 2] - tau[3 * nb + 2]
            };
            double ds0 = dtau[0] * bg[0] + dtau[1] * bg[1] + dtau[2] * bg[2];
            double ds1 = dtau[0] * bg[3] + dtau[1] * bg[4] + dtau[2] * bg[5];
            double ds2 = dtau[0] * bg[6] + dtau[1] * bg[7] + dtau[2] * bg[8];
            int c0 = (int)llround(ds0), c1 = (int)llround(ds1), c2 = (int)llround(ds2);
            for (int i0 = c0 - nm[0]; i0 <= c0 + nm[0]; ++i0) {
                for (int i1 = c1 - nm[1]; i1 <= c1 + nm[1]; ++i1) {
                    for (int i2 = c2 - nm[2]; i2 <= c2 + nm[2]; ++i2) {
                        // rgen: r = R - dtau, R = i0*a0 + i1*a1 + i2*a2
                        double Rx = i0 * at[0] + i1 * at[3] + i2 * at[6];
                        double Ry = i0 * at[1] + i1 * at[4] + i2 * at[7];
                        double Rz = i0 * at[2] + i1 * at[5] + i2 * at[8];
                        double rx = Rx - dtau[0], ry = Ry - dtau[1], rz = Rz - dtau[2];
                        double r2 = rx * rx + ry * ry + rz * rz;
                        if (r2 <= 1.0e-12 || r2 > rmax2) continue;
                        double rr = sqrt(r2) * alat;
                        double ar = sqa * rr;
                        double ear2 = exp(-ar * ar);
                        double ef = erfc(ar);
                        double rr3 = rr * rr * rr;
                        double rr5 = rr3 * rr * rr;
                        double d2f = (3.0 * ef + c_erfc * ar * (3.0 + 2.0 * ar * ar) * ear2) / rr5;
                        double df  = (-ef - c_erfc * ar * ear2) / rr3;
                        // qrg = 2*pi * q . (r + dtau) = 2*pi * q . R
                        double qrg = TPI * (q[0] * Rx + q[1] * Ry + q[2] * Rz);
                        double cq = cos(qrg), sq = sin(qrg);
                        double rv[3] = {alat * rx, alat * ry, alat * rz};
                        for (int ic = 0; ic < 3; ++ic) {
                            for (int jc = 0; jc < 3; ++jc) {
                                double t = zvab * d2f * rv[ic] * rv[jc];
                                dy3[(3 * na + ic) * nmodes + (3 * nb + jc)].x += t * cq;
                                dy3[(3 * na + ic) * nmodes + (3 * nb + jc)].y += t * sq;
                                dy3[(3 * na + ic) * nmodes + (3 * na + jc)].x -= t;
                            }
                            double td = zvab * df;
                            dy3[(3 * na + ic) * nmodes + (3 * nb + ic)].x += td * cq;
                            dy3[(3 * na + ic) * nmodes + (3 * nb + ic)].y += td * sq;
                            dy3[(3 * na + ic) * nmodes + (3 * na + ic)].x -= td;
                        }
                    }
                }
            }
        }
    }

    // d2ionq.f90:302: dy3 = -dy3
    for (int i = 0; i < nmodes * nmodes; ++i) {
        dyn_out[i].x -= dy3[i].x;
        dyn_out[i].y -= dy3[i].y;
    }
}

// Exact Hermitian eigensolver for small n x n complex matrix (via 2n x 2n real symmetric Jacobi)
static void dfpt_hermitian_eigenvalues(int n, const std::vector<double2>& H, std::vector<double>& evals_out) {
    int m = 2 * n;
    std::vector<double> A((size_t)m * m, 0.0);
    // [Re(H)  -Im(H); Im(H)  Re(H)] has exact doubly-degenerate real eigenvalues of H
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            double2 hij = H[(size_t)i * n + j];
            double2 hji = H[(size_t)j * n + i];
            double re = 0.5 * (hij.x + hji.x);
            double im = 0.5 * (hij.y - hji.y);
            A[(size_t)i * m + j]             =  re;
            A[(size_t)(i + n) * m + (j + n)] =  re;
            A[(size_t)i * m + (j + n)]       = -im;
            A[(size_t)(i + n) * m + j]       =  im;
        }
    }
    // Cyclic Jacobi sweeps to machine precision
    for (int sweep = 0; sweep < 100; ++sweep) {
        double off = 0.0;
        for (int p = 0; p < m; ++p) {
            for (int q = p + 1; q < m; ++q) {
                off = fmax(off, fabs(A[(size_t)p * m + q]));
            }
        }
        if (off < 1.0e-15) break;
        for (int p = 0; p < m; ++p) {
            for (int q = p + 1; q < m; ++q) {
                double apq = A[(size_t)p * m + q];
                if (fabs(apq) < 1.0e-16) continue;
                double app = A[(size_t)p * m + p];
                double aqq = A[(size_t)q * m + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;
                A[(size_t)p * m + p] = app - t * apq;
                A[(size_t)q * m + q] = aqq + t * apq;
                A[(size_t)p * m + q] = 0.0;
                A[(size_t)q * m + p] = 0.0;
                for (int r = 0; r < m; ++r) {
                    if (r == p || r == q) continue;
                    double arp = A[(size_t)r * m + p];
                    double arq = A[(size_t)r * m + q];
                    A[(size_t)r * m + p] = A[(size_t)p * m + r] = c * arp - s * arq;
                    A[(size_t)r * m + q] = A[(size_t)q * m + r] = s * arp + c * arq;
                }
            }
        }
    }
    std::vector<double> all_ev(m);
    for (int i = 0; i < m; ++i) all_ev[i] = A[(size_t)i * m + i];
    std::sort(all_ev.begin(), all_ev.end());
    evals_out.resize(n);
    for (int i = 0; i < n; ++i) evals_out[i] = 0.5 * (all_ev[2 * i] + all_ev[2 * i + 1]);
}

}  // namespace vyv_batch
