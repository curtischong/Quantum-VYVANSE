// ============================================================================
// Quantum-VYVANSE Batched Forces Driver (members of BatchedGPUEngine)
// ============================================================================

// Device views of the converged SCF state that the forces read
struct ForceView {
    int nr1, nr2, nr3, nnr, ngm, gstart, nat, nsp, nspin, npol, noncolin, lspinorb, okvan;
    int nks, npwx, nbnd, nkb, nhm, nh_tri, shared_k, hetero, gst;
    long long qst;
    const double *g, *gg, *tau, *omega, *tpiba, *tpiba2, *xk, *wg;
    const int *g_idx3d, *ityp, *nh, *ofs, *tvanp, *ngk, *isk, *igk;
    const double *vhxc_out, *vhxc_in, *vltot, *deeq, *dvan, *qq_nt, *becsum;
    const double2 *rho_out_g, *vkb_sp, *deeq_nc, *qq_so, *qgm0;
    double2* evc;
};

GpuBuf d_frc_fft, d_frc_vg, d_frc_ew, d_frc_terms, d_frc_deeq, d_frc_et, d_frc_work, d_frc_becd;
GpuBuf d_frc_fin, d_frc_igl, d_frc_vloc, d_frc_rhocg, d_frc_rhoat, d_frc_zv, d_frc_alat, d_frc_alpha;
GpuBuf d_frc_cf, d_frc_cd;

// Total forces [nat * 3] (Ry/bohr) of the systems in slots fin_b, read from the state the SCF loop
// leaves at convergence. fin_sys carries cell, positions and symmetry; fin_tbl the per-shell tables.
int batched_forces(
    const ForceView& v,
    const std::vector<int>& fin_b,
    const std::vector<const HostSystemState*>& fin_sys,
    const std::vector<const HostSystemState*>& fin_tbl,
    const std::vector<double>& et_all_h,
    std::vector<std::vector<double>>& forces
) {
    const int F = (int)fin_b.size();
    const int ngm = v.ngm, nat = v.nat, nsp = v.nsp, nspin = v.nspin, nnr = v.nnr;
    const int uspp = v.okvan && !v.noncolin;
    const int nfft = 2 * nspin + uspp;
    int ngl = 0;
    for (const auto* t : fin_tbl) ngl = std::max(ngl, t->ngl);

    // Per-shell tables, charges and Ewald parameters of the finishing systems
    std::vector<int> igl_h((size_t)F * ngm, 0);
    std::vector<double> vloc_h((size_t)F * nsp * ngl, 0.0), rhocg_h(vloc_h.size(), 0.0), rhoat_h(vloc_h.size(), 0.0);
    std::vector<double> zv_h((size_t)F * nsp), alat_h(F), alpha_h(F);
    for (int f = 0; f < F; ++f) {
        const auto& s = *fin_sys[f];
        const auto& t = *fin_tbl[f];
        std::copy(t.igtongl.begin(), t.igtongl.end(), igl_h.begin() + (size_t)f * ngm);
        for (int nt = 0; nt < nsp; ++nt) {
            const size_t src = (size_t)nt * t.ngl, dst = ((size_t)f * nsp + nt) * ngl;
            std::copy_n(t.vloc_at.begin() + src, t.ngl, vloc_h.begin() + dst);
            std::copy_n(t.rhocg_at.begin() + src, t.ngl, rhocg_h.begin() + dst);
            std::copy_n(t.rhoat_at.begin() + src, t.ngl, rhoat_h.begin() + dst);
        }
        std::copy(s.zv.begin(), s.zv.end(), zv_h.begin() + (size_t)f * nsp);
        alat_h[f] = s.alat;
        alpha_h[f] = force_ewald_alpha(s.tpiba2, s.gcutm, nat, s.ityp.data(), s.zv.data());
    }
    auto upload = [](GpuBuf& buf, const void* src, size_t bytes) {
        void* d = buf.ensure(bytes);
        CUDA_CHECK_VOID(cudaMemcpy(d, src, bytes, cudaMemcpyHostToDevice));
        return d;
    };
    int* fin_d = (int*)upload(d_frc_fin, fin_b.data(), (size_t)F * sizeof(int));
    int* igl_d = (int*)upload(d_frc_igl, igl_h.data(), igl_h.size() * sizeof(int));
    double* vloc_d = (double*)upload(d_frc_vloc, vloc_h.data(), vloc_h.size() * sizeof(double));
    double* rhocg_d = (double*)upload(d_frc_rhocg, rhocg_h.data(), rhocg_h.size() * sizeof(double));
    double* rhoat_d = (double*)upload(d_frc_rhoat, rhoat_h.data(), rhoat_h.size() * sizeof(double));
    double* zv_d = (double*)upload(d_frc_zv, zv_h.data(), zv_h.size() * sizeof(double));
    double* alat_d = (double*)upload(d_frc_alat, alat_h.data(), (size_t)F * sizeof(double));
    double* alpha_d = (double*)upload(d_frc_alpha, alpha_h.data(), (size_t)F * sizeof(double));
    double* et_d = (double*)upload(d_frc_et, et_all_h.data(), et_all_h.size() * sizeof(double));

    const size_t n_terms = (size_t)F * FRC_NTERMS * nat * 3;
    double* terms_d = (double*)d_frc_terms.ensure(n_terms * sizeof(double));
    CUDA_CHECK(cudaMemset(terms_d, 0, n_terms * sizeof(double)));

    // V_Hxc[rho_out](G), V_Hxc[rho_in](G) and (USPP) V_loc(G) of every finishing slot
    double2* fft_d = (double2*)d_frc_fft.ensure((size_t)nfft * nnr * sizeof(double2));
    double2* vg_d = (double2*)d_frc_vg.ensure((size_t)F * nfft * ngm * sizeof(double2));
    cufftHandle plan = get_plan3d(v.nr1, v.nr2, v.nr3, nfft);
    for (int f = 0; f < F; ++f) {
        const size_t b = fin_b[f];
        k_force_pack_v<<<(int)(((long long)nfft * nnr + 255) / 256), 256>>>(
            nnr, nspin, uspp, v.vhxc_out + b * nspin * nnr, v.vhxc_in + b * nspin * nnr, v.vltot + b * nnr, fft_d);
        CUFFT_CHECK_VOID(cufftExecZ2Z(plan, (cufftDoubleComplex*)fft_d, (cufftDoubleComplex*)fft_d, CUFFT_FORWARD));
        k_batched_extract_rhog<<<(int)(((long long)nfft * ngm + 255) / 256), 256>>>(
            nfft, ngm, nnr, 1.0 / (double)nnr, v.g_idx3d + b * v.gst, fft_d, vg_d + (size_t)f * nfft * ngm);
    }

    // Local, core-correction, SCF-correction and reciprocal-space Ewald terms
    double2* ew_d = (double2*)d_frc_ew.ensure((size_t)F * ngm * sizeof(double2));
    k_force_ewald_aux<<<(int)(((long long)F * ngm + 255) / 256), 256>>>(
        F, ngm, nat, nsp, v.gstart, fin_d, v.g, v.gg, v.g_idx3d, v.gst, v.tau, v.ityp,
        zv_d, alpha_d, v.tpiba2, ew_d);
    k_force_atoms_g<<<F * nat, 256>>>(
        F, ngm, nat, nsp, nspin, ngl, v.gstart, nfft, fin_d, v.g, v.gg, v.g_idx3d, v.gst, v.tau, v.ityp,
        v.omega, v.tpiba, v.tpiba2, alat_d, zv_d, igl_d, vloc_d, rhocg_d, rhoat_d,
        v.rho_out_g, vg_d, ew_d, terms_d);

    // Ultrasoft: screened D of the output potential and the augmentation force
    const double* deeq_d = v.deeq;
    if (uspp) {
        double* deeq_f = (double*)d_frc_deeq.ensure((size_t)F * nspin * nat * v.nhm * v.nhm * sizeof(double));
        CUDA_CHECK(cudaMemset(deeq_f, 0, (size_t)F * nspin * nat * v.nhm * v.nhm * sizeof(double)));
        k_force_newd_addus<<<F * nspin * nat * v.nh_tri, 256>>>(
            F, ngm, nat, nspin, v.nhm, v.nh_tri, nfft, fin_d, v.g, v.gst, v.tau, v.ityp, v.tvanp, v.nh,
            v.omega, v.tpiba, v.dvan, v.qgm0, v.qst, vg_d, v.becsum, deeq_f, terms_d);
        deeq_d = deeq_f;
    }

    // Nonlocal term over the (slot, k) pairs of the finishing systems
    if (v.nkb > 0) {
        std::vector<int> cb, ck, cf, cd;
        for (int f = 0; f < F; ++f) {
            for (int k = 0; k < fin_sys[f]->nks; ++k) {
                cb.push_back(fin_b[f]);
                ck.push_back(k);
                cf.push_back(f);
                cd.push_back(uspp ? f : fin_b[f]);
            }
        }
        const int M = (int)cb.size(), nm = v.npol * v.nbnd, kdim = v.npol * v.npwx;
        const size_t per_c = ((size_t)v.nkb * v.npwx + 2 * (size_t)v.nbnd * kdim + 2 * (size_t)nm * v.nkb) * sizeof(double2);
        const int C_max = std::max(1, (int)std::min<size_t>(M, (2ULL << 30) / per_c));
        const cuDoubleComplex one = make_cuDoubleComplex(1.0, 0.0), zero = make_cuDoubleComplex(0.0, 0.0);
        for (int c0 = 0; c0 < M; c0 += C_max) {
            const int C = std::min(C_max, M - c0);
            int* cb_d = (int*)upload(d_chunk_b, cb.data() + c0, (size_t)C * sizeof(int));
            int* ck_d = (int*)upload(d_chunk_k, ck.data() + c0, (size_t)C * sizeof(int));
            int* cf_d = (int*)upload(d_frc_cf, cf.data() + c0, (size_t)C * sizeof(int));
            int* cd_d = (int*)upload(d_frc_cd, cd.data() + c0, (size_t)C * sizeof(int));
            double2* vkb_d = (double2*)d_vkb_c.ensure((size_t)C * v.nkb * v.npwx * sizeof(double2));
            double2* psi_d = (double2*)d_psi.ensure((size_t)C * v.nbnd * kdim * sizeof(double2));
            double2* work_d = (double2*)d_frc_work.ensure((size_t)C * v.nbnd * kdim * sizeof(double2));
            double2* becp_d = (double2*)d_becp.ensure((size_t)C * nm * v.nkb * sizeof(double2));
            double2* becd_d = (double2*)d_frc_becd.ensure((size_t)C * nm * v.nkb * sizeof(double2));
            const int psi_blocks = (int)(((long long)C * v.nbnd * kdim + 255) / 256);
            k_batched_build_vkb<<<(int)(((long long)C * nat * v.npwx + 255) / 256), 256>>>(
                C, v.npwx, v.nkb, v.nhm, nat, nsp, cb_d, ck_d, v.ngk, v.nks,
                v.igk, v.shared_k, v.g, ngm, v.hetero ? 0 : 1, v.xk, v.tau, v.ityp, v.nh, v.ofs,
                v.vkb_sp, v.shared_k, vkb_d);
            k_batched_evc_transfer<<<psi_blocks, 256>>>(C, v.nbnd, kdim, v.nbnd, v.nks, 0, cb_d, ck_d, v.evc, psi_d);
            auto project = [&](const double2* x, double2* out) {
                CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
                    cublas, CUBLAS_OP_C, CUBLAS_OP_N, v.nkb, nm, v.npwx,
                    &one, (const cuDoubleComplex*)vkb_d, v.npwx, (long long)v.npwx * v.nkb,
                    (const cuDoubleComplex*)x, v.npwx, (long long)v.nbnd * kdim,
                    &zero, (cuDoubleComplex*)out, v.nkb, (long long)v.nkb * nm, C));
            };
            project(psi_d, becp_d);
            for (int ipol = 0; ipol < 3; ++ipol) {
                k_force_ig_psi<<<psi_blocks, 256>>>(
                    C, v.nbnd, v.npol, v.npwx, ipol, cb_d, ck_d, v.ngk, v.nks, v.igk, v.shared_k,
                    v.g, ngm, v.hetero ? 0 : 1, psi_d, work_d);
                project(work_d, becd_d);
                k_force_nl_accum<<<(int)(((long long)C * nat + 255) / 256), 256>>>(
                    C, v.nbnd, v.nkb, v.nhm, nat, nspin, v.npol, v.lspinorb, ipol, v.nks,
                    cb_d, ck_d, cf_d, cd_d, v.isk, v.ityp, v.nh, v.ofs, v.wg, et_d, v.tpiba,
                    deeq_d, v.deeq_nc, v.okvan ? v.qq_nt : nullptr, v.qq_so, becp_d, becd_d, terms_d);
            }
        }
    }

    std::vector<double> terms_h(n_terms);
    CUDA_CHECK(cudaMemcpy(terms_h.data(), terms_d, n_terms * sizeof(double), cudaMemcpyDeviceToHost));

    // Real-space Ewald, zero net force and symmetrization on the host
    forces.assign(F, std::vector<double>((size_t)nat * 3, 0.0));
    const bool debug = getenv("VYV_DEBUG") != nullptr;
    parallel_for(F, [&](int f) {
        const auto& s = *fin_sys[f];
        const auto& t = *fin_tbl[f];
        auto& fo = forces[f];
        for (int term = 0; term < FRC_NTERMS; ++term)
            for (int i = 0; i < nat * 3; ++i) fo[i] += terms_h[((size_t)f * FRC_NTERMS + term) * nat * 3 + i];
        force_ewald_rspace(alpha_h[f], s.alat, nat, s.ityp.data(), s.zv.data(), s.at, s.bg, s.tau.data(), fo.data());
        for (int i = 0; i < 3; ++i) {
            double net = 0.0;
            for (int na = 0; na < nat; ++na) net += fo[3 * na + i];
            for (int na = 0; na < nat; ++na) fo[3 * na + i] -= net / nat;
        }
        if (s.nsym > 1)
            symmetrize_forces(nat, s.nsym, s.ityp.data(), t.sym_s.data(), t.sym_ft.data(), s.at, s.bg, s.tau.data(), fo.data());
    });
    if (debug) {
        static const char* names[FRC_NTERMS] = {"local", "core", "scf", "ewald(G)", "nonlocal", "uspp"};
        for (int term = 0; term < FRC_NTERMS; ++term)
            for (int na = 0; na < nat; ++na) {
                const double* p = &terms_h[((size_t)term * nat + na) * 3];
                fprintf(stderr, "[force f=0 %-8s atom %d] %14.8f %14.8f %14.8f\n", names[term], na, p[0], p[1], p[2]);
            }
    }
    return 0;
}
