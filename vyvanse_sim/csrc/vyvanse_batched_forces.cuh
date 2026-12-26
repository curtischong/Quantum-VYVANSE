// ============================================================================
// Quantum-VYVANSE Batched Hellmann-Feynman Forces (kernels + host helpers)
// ============================================================================
// Forces of the systems that converge in one SCF iteration are computed together, before their
// slots are handed to the next systems. `f` indexes those finishing systems, `b` their slots.
// Every term follows PW/src of Quantum ESPRESSO: force_lc, force_cc, force_corr, force_ew,
// force_us and addusforce_g. Results are in Ry/bohr, cartesian axes.
// ============================================================================

namespace vyv_batch {

constexpr int FRC_LOC = 0, FRC_CC = 1, FRC_SCC = 2, FRC_EWG = 3, FRC_NL = 4, FRC_US = 5, FRC_NTERMS = 6;

// Sum 256 per-thread partials of one block: call from every thread, read the total on thread 0
__device__ __forceinline__ double block_sum(double v, double* sm) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = v;
    __syncthreads();
    double tot = 0.0;
    if (threadIdx.x == 0) for (int w = 0; w < (int)((blockDim.x + 31) >> 5); ++w) tot += sm[w];
    __syncthreads();
    return tot;
}

// Stack the potentials of one slot as complex fields for a single batched FFT:
// [0, nspin) V_Hxc[rho_out], [nspin, 2 nspin) V_Hxc[rho_in], then (with_vltot) the local potential
__global__ void k_force_pack_v(
    int nnr, int nspin, int with_vltot,
    const double* __restrict__ vhxc_out, const double* __restrict__ vhxc_in,  // [nspin * nnr] of this slot
    const double* __restrict__ vltot,                                        // [nnr] of this slot
    double2* __restrict__ out                                                // [(2 nspin + with_vltot) * nnr]
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= (long long)(2 * nspin + with_vltot) * nnr) return;
    int j = (int)(tid / nnr);
    long long ir = tid % nnr;
    double v = j < nspin ? vhxc_out[tid] : (j < 2 * nspin ? vhxc_in[tid - (long long)nspin * nnr] : vltot[ir]);
    out[tid] = make_double2(v, 0.0);
}

// Ewald G-space factor aux(G) = sum_na zv e^{+iG.tau} exp(-G^2/4 alpha) / G^2 (force_ew)
__global__ void k_force_ewald_aux(
    int F, int ngm, int nat, int nsp, int gstart,
    const int* __restrict__ fin_b,        // [F]
    const double* __restrict__ g_vec, const double* __restrict__ gg, const int* __restrict__ g_idx3d, int gst,
    const double* __restrict__ tau_all,   // [B * nat * 3]
    const int* __restrict__ ityp,
    const double* __restrict__ zv_f,      // [F * nsp]
    const double* __restrict__ alpha_f,   // [F]
    const double* __restrict__ tpiba2_b,  // [B]
    double2* __restrict__ aux             // [F * ngm]
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= (long long)F * ngm) return;
    int ig = (int)(tid % ngm);
    int f = (int)(tid / ngm);
    int b = fin_b[f];
    long long gi = (long long)b * gst + ig;
    aux[tid] = make_double2(0.0, 0.0);
    if (ig < gstart - 1 || g_idx3d[gi] < 0) return;

    const double* gv = g_vec + gi * 3;
    const double* tb = tau_all + (long long)b * nat * 3;
    double re = 0.0, im = 0.0;
    for (int na = 0; na < nat; ++na) {
        double z = zv_f[f * nsp + ityp[na]];
        double arg = TPI * (gv[0] * tb[3 * na + 0] + gv[1] * tb[3 * na + 1] + gv[2] * tb[3 * na + 2]);
        re += z * cos(arg);
        im += z * sin(arg);
    }
    double g2 = gg[gi] * tpiba2_b[b];
    double fac = exp(-g2 / (4.0 * alpha_f[f])) / g2;
    aux[tid] = make_double2(re * fac, im * fac);
}

// Local, core-correction, SCF-correction and Ewald G-space forces of one atom: block = (f, na).
// Each is sum_G G [A(G) sin(G.tau) + B(G) cos(G.tau)] with its own A, B.
__global__ void k_force_atoms_g(
    int F, int ngm, int nat, int nsp, int nspin, int ngl, int gstart, int nfft,
    const int* __restrict__ fin_b,
    const double* __restrict__ g_vec, const double* __restrict__ gg, const int* __restrict__ g_idx3d, int gst,
    const double* __restrict__ tau_all, const int* __restrict__ ityp,
    const double* __restrict__ omega_b, const double* __restrict__ tpiba_b, const double* __restrict__ tpiba2_b,
    const double* __restrict__ alat_f, const double* __restrict__ zv_f,
    const int* __restrict__ igtongl_f,    // [F * ngm]
    const double* __restrict__ vloc_f,    // [F * nsp * ngl]
    const double* __restrict__ rhocg_f,   // [F * nsp * ngl]
    const double* __restrict__ rhoat_f,   // [F * nsp * ngl]
    const double2* __restrict__ rho_g,    // [B * nspin * ngm] output density
    const double2* __restrict__ vg_f,     // [F * nfft * ngm] from k_force_pack_v
    const double2* __restrict__ ew_aux,   // [F * ngm]
    double* __restrict__ terms            // [F * FRC_NTERMS * nat * 3]
) {
    int na = blockIdx.x % nat;
    int f = blockIdx.x / nat;
    int b = fin_b[f];
    int nt = ityp[na];
    const double* tb = tau_all + ((long long)b * nat + na) * 3;
    const double* gv = g_vec + (long long)b * gst * 3;
    const double* ggb = gg + (long long)b * gst;
    const int* idx = g_idx3d + (long long)b * gst;
    const int* igl = igtongl_f + (long long)f * ngm;
    const double* vloc = vloc_f + ((long long)f * nsp + nt) * ngl;
    const double* rhocg = rhocg_f + ((long long)f * nsp + nt) * ngl;
    const double* rhoat = rhoat_f + ((long long)f * nsp + nt) * ngl;
    const double2* rho = rho_g + (long long)b * nspin * ngm;
    const double2* vg = vg_f + (long long)f * nfft * ngm;
    const double2* ew = ew_aux + (long long)f * ngm;
    const double vh_fac = E2 * FPI / tpiba2_b[b];
    const bool lsda = nspin == 2;

    double acc[4][3] = {};
    for (int ig = threadIdx.x; ig < ngm; ig += blockDim.x) {
        if (ig < gstart - 1 || idx[ig] < 0) continue;
        double gx = gv[3 * ig + 0], gy = gv[3 * ig + 1], gz = gv[3 * ig + 2];
        double arg = TPI * (gx * tb[0] + gy * tb[1] + gz * tb[2]);
        double s = sin(arg), c = cos(arg);
        double2 r = rho[ig];
        // Spin-averaged V_Hxc of rho_out and of rho_in
        double2 vo = vg[ig], vi = vg[(long long)nspin * ngm + ig];
        if (lsda) {
            double2 vo1 = vg[(long long)ngm + ig], vi1 = vg[(long long)(nspin + 1) * ngm + ig];
            vo = make_double2(0.5 * (vo.x + vo1.x), 0.5 * (vo.y + vo1.y));
            vi = make_double2(0.5 * (vi.x + vi1.x), 0.5 * (vi.y + vi1.y));
        }
        double vh = vh_fac / ggb[ig];
        int l = igl[ig];
        double w[4];
        w[FRC_LOC] = vloc[l] * (s * r.x + c * r.y);
        w[FRC_CC] = rhocg[l] * (s * (vo.x - vh * r.x) + c * (vo.y - vh * r.y));
        w[FRC_SCC] = rhoat[l] * (s * (vo.x - vi.x) + c * (vo.y - vi.y));
        w[FRC_EWG] = c * ew[ig].y - s * ew[ig].x;
        for (int t = 0; t < 4; ++t) {
            acc[t][0] += gx * w[t];
            acc[t][1] += gy * w[t];
            acc[t][2] += gz * w[t];
        }
    }

    __shared__ double sm[32];
    double scale[4];
    scale[FRC_LOC] = scale[FRC_CC] = scale[FRC_SCC] = omega_b[b] * tpiba_b[b];
    scale[FRC_EWG] = -zv_f[f * nsp + nt] * 2.0 * E2 * TPI * TPI / (omega_b[b] * alat_f[f]);
    for (int t = 0; t < 4; ++t) {
        for (int i = 0; i < 3; ++i) {
            double tot = block_sum(acc[t][i], sm);
            if (threadIdx.x == 0) terms[(((long long)f * FRC_NTERMS + t) * nat + na) * 3 + i] = scale[t] * tot;
        }
    }
}

// Ultrasoft terms of one (f, spin, atom, ih<=jh): block-wide G sums of Q_ij(G) against V_eff[rho_out](G).
// Writes the screened D of the output potential (newd) and adds dD/dtau . becsum to the force (addusforce_g).
__global__ void k_force_newd_addus(
    int F, int ngm, int nat, int nspin, int nhm, int nh_tri, int nfft,
    const int* __restrict__ fin_b,
    const double* __restrict__ g_vec, int gst,
    const double* __restrict__ tau_all, const int* __restrict__ ityp,
    const int* __restrict__ tvanp, const int* __restrict__ nh_all,
    const double* __restrict__ omega_b, const double* __restrict__ tpiba_b,
    const double* __restrict__ dvan,      // [nsp * nhm * nhm]
    const double2* __restrict__ qgm0, long long qst,
    const double2* __restrict__ vg_f,     // [F * nfft * ngm]; field 2 nspin is the local potential
    const double* __restrict__ becsum,    // [B * nspin * nat * nh_tri], (total, magnetization) for nspin = 2
    double* __restrict__ deeq_f,          // [F * nspin * nat * nhm * nhm]
    double* __restrict__ terms            // [F * FRC_NTERMS * nat * 3]
) {
    int blk = blockIdx.x;
    int ijh = blk % nh_tri; blk /= nh_tri;
    int na = blk % nat; blk /= nat;
    int is = blk % nspin;
    int f = blk / nspin;
    int b = fin_b[f];
    int nt = ityp[na];
    int nh_a = nh_all[nt];
    if (ijh >= nh_a * (nh_a + 1) / 2) return;
    int ih = 0, acc_n = 0;
    while (ih < nh_a && acc_n + (nh_a - ih) <= ijh) { acc_n += nh_a - ih; ih++; }
    int jh = ih + (ijh - acc_n);

    double* dq = deeq_f + (((long long)f * nspin + is) * nat + na) * nhm * nhm;
    double d0 = dvan[(long long)nt * nhm * nhm + jh * nhm + ih];
    if (!tvanp[nt]) {
        if (threadIdx.x == 0) dq[jh * nhm + ih] = dq[ih * nhm + jh] = d0;
        return;
    }

    const double* tb = tau_all + ((long long)b * nat + na) * 3;
    const double* gv = g_vec + (long long)b * gst * 3;
    const double2* vhxc = vg_f + ((long long)f * nfft + is) * ngm;
    const double2* vloc = vg_f + ((long long)f * nfft + 2 * nspin) * ngm;
    const double2* qg = qgm0 + (long long)b * qst + ((long long)nt * nh_tri + ijh) * ngm;

    double dsum = 0.0, fs[3] = {};
    for (int ig = threadIdx.x; ig < ngm; ig += blockDim.x) {
        double gx = gv[3 * ig + 0], gy = gv[3 * ig + 1], gz = gv[3 * ig + 2];
        double arg = TPI * (gx * tb[0] + gy * tb[1] + gz * tb[2]);
        double c = cos(arg), s = sin(arg);
        double2 v = make_double2(vhxc[ig].x + vloc[ig].x, vhxc[ig].y + vloc[ig].y);
        double vx = v.x * c - v.y * s, vy = v.x * s + v.y * c;  // V(G) e^{+iG.tau}
        double2 q = qg[ig];
        dsum += q.x * vx + q.y * vy;
        double w = q.x * vy - q.y * vx;                         // Re[conj(Q) (-i) V e^{+iG.tau}]
        fs[0] += gx * w; fs[1] += gy * w; fs[2] += gz * w;
    }

    __shared__ double sm[32];
    double tot = block_sum(dsum, sm);
    if (threadIdx.x == 0) dq[jh * nhm + ih] = dq[ih * nhm + jh] = d0 + omega_b[b] * tot;

    const double* bs = becsum + (long long)b * nspin * nat * nh_tri + (long long)na * nh_tri + ijh;
    double bsum = bs[0];
    if (nspin == 2) bsum = 0.5 * (bs[0] + (is == 0 ? 1.0 : -1.0) * bs[(long long)nat * nh_tri]);
    for (int i = 0; i < 3; ++i) {
        double ft = block_sum(fs[i], sm);
        if (threadIdx.x == 0)
            atomicAdd(&terms[(((long long)f * FRC_NTERMS + FRC_US) * nat + na) * 3 + i],
                      omega_b[b] * tpiba_b[b] * ft * bsum);
    }
}

// work = i G_ipol psi for the bands of C (b, k) pairs (G alone: the k part of k+G cancels in the force)
__global__ void k_force_ig_psi(
    int C, int nbnd, int npol, int npwx, int ipol,
    const int* __restrict__ chunk_b, const int* __restrict__ chunk_k,
    const int* __restrict__ ngk_all, int nks_stride,
    const int* __restrict__ igk_all, int shared_k,
    const double* __restrict__ g_all, int ngm_stride, int shared_g,
    const double2* __restrict__ psi,      // [C * nbnd * npol * npwx]
    double2* __restrict__ work
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= (long long)C * nbnd * npol * npwx) return;
    int i = (int)(tid % npwx);
    int c = (int)(tid / ((long long)nbnd * npol * npwx));
    int b = chunk_b[c], k = chunk_k[c];
    int bk = b * nks_stride + k;
    if (i >= ngk_all[bk]) { work[tid] = make_double2(0.0, 0.0); return; }
    int ig = igk_all[(long long)(shared_k ? k : bk) * npwx + i];
    double g = g_all[((long long)(shared_g ? 0 : b) * ngm_stride + ig) * 3 + ipol];
    double2 p = psi[tid];
    work[tid] = make_double2(-g * p.y, g * p.x);
}

// Nonlocal force of one atom from one (b, k): sum over bands of D_eff <psi|beta_i> <dbeta_j/dtau|psi>
__global__ void k_force_nl_accum(
    int C, int nbnd, int nkb, int nhm, int nat, int nspin, int npol, int lspinorb, int ipol, int nks,
    const int* __restrict__ chunk_b, const int* __restrict__ chunk_k,
    const int* __restrict__ chunk_f,      // [C] finishing index of the pair's slot
    const int* __restrict__ chunk_d,      // [C] index of the pair's slot in deeq / deeq_nc
    const int* __restrict__ isk_all,
    const int* __restrict__ ityp, const int* __restrict__ nh_all, const int* __restrict__ ofs_all,
    const double* __restrict__ wg_all,    // [B * nks * nbnd]
    const double* __restrict__ et_all,    // [B * nks * nbnd]
    const double* __restrict__ tpiba_b,
    const double* __restrict__ deeq,      // [* nspin * nat * nhm * nhm] (collinear)
    const double2* __restrict__ deeq_nc,  // [* 4 * nat * nhm * nhm] (noncollinear)
    const double* __restrict__ qq_nt,     // [nsp * nhm * nhm] or nullptr
    const double2* __restrict__ qq_so,    // [nsp * 4 * nhm * nhm] or nullptr
    const double2* __restrict__ becp,     // [C * (npol * nbnd) * nkb]
    const double2* __restrict__ becd,     // [C * (npol * nbnd) * nkb]
    double* __restrict__ terms            // [F * FRC_NTERMS * nat * 3]
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= (long long)C * nat) return;
    int na = (int)(tid % nat);
    int c = (int)(tid / nat);
    int b = chunk_b[c], k = chunk_k[c];
    int nt = ityp[na], nh_a = nh_all[nt], ofs = ofs_all[na];
    const double* wg = wg_all + ((long long)b * nks + k) * nbnd;
    const double* et = et_all + ((long long)b * nks + k) * nbnd;
    const long long nh2 = (long long)nhm * nhm;
    const double* qn = qq_nt ? qq_nt + nt * nh2 : nullptr;

    double fnl = 0.0;
    if (npol == 1) {
        int is = (nspin == 2) ? isk_all[b * nks + k] : 0;
        const double* dq = deeq + (((long long)chunk_d[c] * nspin + is) * nat + na) * nh2;
        for (int ib = 0; ib < nbnd; ++ib) {
            if (fabs(wg[ib]) <= 1e-14) continue;
            const double2* bp = becp + ((long long)c * nbnd + ib) * nkb + ofs;
            const double2* bd = becd + ((long long)c * nbnd + ib) * nkb + ofs;
            double sum = 0.0;
            for (int ih = 0; ih < nh_a; ++ih) {
                for (int jh = 0; jh < nh_a; ++jh) {
                    double deff = dq[jh * nhm + ih] - (qn ? et[ib] * qn[jh * nhm + ih] : 0.0);
                    sum += deff * (bp[ih].x * bd[jh].x + bp[ih].y * bd[jh].y);
                }
            }
            fnl += wg[ib] * sum;
        }
    } else {
        const double2* dnc = deeq_nc + (long long)chunk_d[c] * 4 * nat * nh2 + na * nh2;
        const double2* qs = (lspinorb && qq_so) ? qq_so + (long long)nt * 4 * nh2 : nullptr;
        for (int ib = 0; ib < nbnd; ++ib) {
            if (fabs(wg[ib]) <= 1e-14) continue;
            double sum = 0.0;
            for (int s1 = 0; s1 < 2; ++s1) {
                const double2* bp = becp + ((long long)c * 2 * nbnd + 2 * ib + s1) * nkb + ofs;
                for (int s2 = 0; s2 < 2; ++s2) {
                    const double2* bd = becd + ((long long)c * 2 * nbnd + 2 * ib + s2) * nkb + ofs;
                    int ijs = 2 * s1 + s2;
                    for (int ih = 0; ih < nh_a; ++ih) {
                        for (int jh = 0; jh < nh_a; ++jh) {
                            double2 d = dnc[ijs * (long long)nat * nh2 + jh * nhm + ih];
                            if (qs) {
                                double2 q = qs[ijs * nh2 + jh * nhm + ih];
                                d.x -= et[ib] * q.x; d.y -= et[ib] * q.y;
                            } else if (qn && s1 == s2) {
                                d.x -= et[ib] * qn[jh * nhm + ih];
                            }
                            double2 pr = cmul(cconj(bp[ih]), bd[jh]);
                            sum += d.x * pr.x - d.y * pr.y;
                        }
                    }
                }
            }
            fnl += wg[ib] * sum;
        }
    }
    atomicAdd(&terms[(((long long)chunk_f[c] * FRC_NTERMS + FRC_NL) * nat + na) * 3 + ipol],
              -2.0 * tpiba_b[b] * fnl);
}

// Ewald convergence parameter of force_ew
static double force_ewald_alpha(double tpiba2, double gcutm, int nat, const int32_t* ityp, const double* zv) {
    double charge = 0.0;
    for (int na = 0; na < nat; ++na) charge += zv[ityp[na]];
    double alpha = 1.1;
    while (true) {
        alpha -= 0.1;
        if (alpha <= 0.05) break;
        double ub = E2 * charge * charge * sqrt(2.0 * alpha / TPI) * erfc(sqrt(tpiba2 * gcutm / 4.0 / alpha));
        if (ub <= 1.0e-6) break;
    }
    return alpha;
}

// Real-space Ewald force (force_ew), added to force[nat * 3]
static void force_ewald_rspace(
    double alpha, double alat, int nat, const int32_t* ityp, const double* zv,
    const double* at, const double* bg, const double* tau, double* force
) {
    const double rmax = 5.0 / (sqrt(alpha) * alat), rmax2 = rmax * rmax, sqa = sqrt(alpha);
    int nm[3];
    for (int i = 0; i < 3; ++i)
        nm[i] = (int)(sqrt(bg[3 * i] * bg[3 * i] + bg[3 * i + 1] * bg[3 * i + 1] + bg[3 * i + 2] * bg[3 * i + 2]) * rmax) + 2;
    for (int na = 0; na < nat; ++na) {
        for (int nb = 0; nb < nat; ++nb) {
            if (nb == na) continue;
            const double zz = zv[ityp[na]] * zv[ityp[nb]];
            const double d[3] = {tau[3 * na] - tau[3 * nb], tau[3 * na + 1] - tau[3 * nb + 1], tau[3 * na + 2] - tau[3 * nb + 2]};
            for (int i = -nm[0]; i <= nm[0]; ++i) {
                for (int j = -nm[1]; j <= nm[1]; ++j) {
                    for (int k = -nm[2]; k <= nm[2]; ++k) {
                        double r[3], r2 = 0.0;
                        for (int p = 0; p < 3; ++p) {
                            r[p] = i * at[p] + j * at[3 + p] + k * at[6 + p] - d[p];
                            r2 += r[p] * r[p];
                        }
                        if (r2 > rmax2 || r2 <= 1.0e-10) continue;
                        const double rr = sqrt(r2) * alat;
                        const double fact = zz * E2 / (rr * rr)
                            * (erfc(sqa * rr) / rr + sqrt(8.0 * alpha / TPI) * exp(-alpha * rr * rr)) * alat;
                        for (int p = 0; p < 3; ++p) force[3 * na + p] -= fact * r[p];
                    }
                }
            }
        }
    }
}

// Symmetrize forces as QE symvector: f(na) = 1/nsym sum_S S f(irt(S, na)), in crystal axes.
// irt follows sgam_at: S maps atom na onto the like atom nb with S x(na) - x(nb) - ft = lattice vector.
static void symmetrize_forces(
    int nat, int nsym, const int32_t* ityp, const int32_t* sym_s, const double* sym_ft,
    const double* at, const double* bg, const double* tau, double* force
) {
    std::vector<double> xau((size_t)nat * 3), work((size_t)nat * 3), out((size_t)nat * 3, 0.0);
    for (int na = 0; na < nat; ++na) {
        for (int i = 0; i < 3; ++i) {
            xau[3 * na + i] = bg[3 * i] * tau[3 * na] + bg[3 * i + 1] * tau[3 * na + 1] + bg[3 * i + 2] * tau[3 * na + 2];
            work[3 * na + i] = force[3 * na] * at[3 * i] + force[3 * na + 1] * at[3 * i + 1] + force[3 * na + 2] * at[3 * i + 2];
        }
    }
    for (int isym = 0; isym < nsym; ++isym) {
        const int32_t* s = sym_s + 9 * isym;  // s(i, j) = s[3 * j + i]
        const double* ft = sym_ft + 3 * isym;
        for (int na = 0; na < nat; ++na) {
            double rau[3];
            for (int j = 0; j < 3; ++j)
                rau[j] = s[3 * j] * xau[3 * na] + s[3 * j + 1] * xau[3 * na + 1] + s[3 * j + 2] * xau[3 * na + 2];
            int nar = na;
            for (int nb = 0; nb < nat; ++nb) {
                if (ityp[nb] != ityp[na]) continue;
                bool same = true;
                for (int j = 0; j < 3; ++j) {
                    double d = rau[j] - xau[3 * nb + j] - ft[j];
                    same = same && fabs(d - nearbyint(d)) < 1.0e-5;
                }
                if (same) { nar = nb; break; }
            }
            for (int i = 0; i < 3; ++i)
                out[3 * na + i] += s[i] * work[3 * nar] + s[3 + i] * work[3 * nar + 1] + s[6 + i] * work[3 * nar + 2];
        }
    }
    for (int na = 0; na < nat; ++na)
        for (int i = 0; i < 3; ++i)
            force[3 * na + i] = (out[3 * na] * bg[i] + out[3 * na + 1] * bg[3 + i] + out[3 * na + 2] * bg[6 + i]) / nsym;
}

}  // namespace vyv_batch
