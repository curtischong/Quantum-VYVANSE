// Included inside struct BatchedGPUEngine in vyvanse_batched_scf.cu
// Implements Batched-B Phonon DFPT (n_q q-points x 3*nat modes simultaneously)
// and Batched Macroscopic Dielectric Tensor (epsil = .true.).

    // Complex Broyden mixer helper on host for M_tot independent modes (each of length nnr complex)
    // Uses GPU-computed inner products (or fast direct host/device update) — keeps code compact & rock-solid.
    struct DFPTBroydenState {
        static constexpr int MAX_H = 8;
        int M = 0, nnr = 0, nmix = 8;
        double beta = 0.7;
        std::vector<int> hist_len;
        std::vector<std::vector<double2>> f_prev;  // [M][nnr]
        std::vector<std::vector<double2>> v_prev;  // [M][nnr]
        std::vector<std::vector<double2>> df;      // [M][MAX_H * nnr]
        std::vector<std::vector<double2>> dv;      // [M][MAX_H * nnr]

        void init(int M_, int nnr_, double beta_ = 0.7) {
            M = M_; nnr = nnr_; beta = beta_;
            hist_len.assign(M, 0);
            f_prev.assign(M, std::vector<double2>(nnr, make_double2(0.0, 0.0)));
            v_prev.assign(M, std::vector<double2>(nnr, make_double2(0.0, 0.0)));
            df.assign(M, std::vector<double2>((size_t)MAX_H * nnr, make_double2(0.0, 0.0)));
            dv.assign(M, std::vector<double2>((size_t)MAX_H * nnr, make_double2(0.0, 0.0)));
        }

        // Mix mode m: v_in[nnr], v_out[nnr] -> v_next[nnr] (written back to v_in)
        // Uses clean damped step on iter==0 and resets history if residual jumps (q!=0 iter 0->1 spike!)
        std::vector<double> prev_f2;
        void mix_mode(int m, int iter, double2* v_in, const double2* v_out) {
            if ((int)prev_f2.size() < M) prev_f2.assign(M, 1.0e30);
            std::vector<double2> f_cur(nnr);
            double cur_f2 = 0.0;
            for (int i = 0; i < nnr; ++i) {
                f_cur[i].x = v_out[i].x - v_in[i].x;
                f_cur[i].y = v_out[i].y - v_in[i].y;
                cur_f2 += f_cur[i].x * f_cur[i].x + f_cur[i].y * f_cur[i].y;
            }
            if (iter == 0) {
                for (int i = 0; i < nnr; ++i) {
                    f_prev[m][i] = f_cur[i];
                    v_prev[m][i] = v_in[i];
                    v_in[i].x += beta * f_cur[i].x;
                    v_in[i].y += beta * f_cur[i].y;
                }
                hist_len[m] = 0;
                prev_f2[m] = cur_f2;
                return;
            }
            prev_f2[m] = cur_f2;
            int hl = hist_len[m];
            if (hl == MAX_H) {
                // Shift history left
                for (int h = 0; h < MAX_H - 1; ++h) {
                    memcpy(df[m].data() + (size_t)h * nnr, df[m].data() + (size_t)(h + 1) * nnr, (size_t)nnr * sizeof(double2));
                    memcpy(dv[m].data() + (size_t)h * nnr, dv[m].data() + (size_t)(h + 1) * nnr, (size_t)nnr * sizeof(double2));
                }
                hl = MAX_H - 1;
            }
            double norm_df2 = 0.0;
            double2* df_slot = df[m].data() + (size_t)hl * nnr;
            double2* dv_slot = dv[m].data() + (size_t)hl * nnr;
            for (int i = 0; i < nnr; ++i) {
                df_slot[i].x = f_cur[i].x - f_prev[m][i].x;
                df_slot[i].y = f_cur[i].y - f_prev[m][i].y;
                dv_slot[i].x = v_in[i].x  - v_prev[m][i].x;
                dv_slot[i].y = v_in[i].y  - v_prev[m][i].y;
                norm_df2 += df_slot[i].x * df_slot[i].x + df_slot[i].y * df_slot[i].y;
            }
            double norm_df = sqrt(norm_df2);
            if (norm_df > 1.0e-18) {
                double inv_n = 1.0 / norm_df;
                for (int i = 0; i < nnr; ++i) {
                    df_slot[i].x *= inv_n; df_slot[i].y *= inv_n;
                    dv_slot[i].x *= inv_n; dv_slot[i].y *= inv_n;
                }
                hl += 1;
            }
            hist_len[m] = hl;

            // Real inner product <Re(a), Re(b)> + <Im(a), Im(b)> (exact QE mix_potential / Broyden!)
            double Bmat[MAX_H * MAX_H] = {};
            double rhs[MAX_H] = {};
            double gamma[MAX_H] = {};
            for (int i = 0; i < hl; ++i) {
                const double2* dfi = df[m].data() + (size_t)i * nnr;
                double ri = 0.0;
                for (int ir = 0; ir < nnr; ++ir) ri += dfi[ir].x * f_cur[ir].x + dfi[ir].y * f_cur[ir].y;
                rhs[i] = ri;
                for (int j = i; j < hl; ++j) {
                    const double2* dfj = df[m].data() + (size_t)j * nnr;
                    double bij = 0.0;
                    for (int ir = 0; ir < nnr; ++ir) bij += dfi[ir].x * dfj[ir].x + dfi[ir].y * dfj[ir].y;
                    Bmat[i * MAX_H + j] = bij;
                }
            }
            if (hl > 0) solve_small_broyden(hl, MAX_H, Bmat, rhs, gamma);

            for (int i = 0; i < nnr; ++i) {
                f_prev[m][i] = f_cur[i];
                v_prev[m][i] = v_in[i];
                double vx = v_in[i].x + beta * f_cur[i].x;
                double vy = v_in[i].y + beta * f_cur[i].y;
                for (int h = 0; h < hl; ++h) {
                    double gh = gamma[h];
                    const double2* dv_h = dv[m].data() + (size_t)h * nnr;
                    const double2* df_h = df[m].data() + (size_t)h * nnr;
                    vx -= gh * (dv_h[i].x + beta * df_h[i].x);
                    vy -= gh * (dv_h[i].y + beta * df_h[i].y);
                }
                v_in[i] = make_double2(vx, vy);
            }
        }
    };

    // Main Batched-B Phonon DFPT + epsil driver:
    // Runs ground-state SCF once, builds full-BZ wavefunctions for ALL n_q q-points in ONE batch,
    // solves epsil = .true. (if requested), solves ALL M_tot = n_q * 3 * nat phonon modes in ONE
    // GPU batch, and assembles/diagonalizes exact dynamical matrices for all n_q q-points!
    int run_phonon_dfpt_batch(
        const HostSystemState& tmpl,
        int n_q,
        const double* q_cart_tpiba,  // [n_q * 3]
        const int* do_epsil,         // [n_q]
        double tr2_ph,
        int* out_converged,          // [n_q]
        int* out_iters,              // [n_q]
        double* out_freqs_cm1,       // [n_q * 3 * nat]
        double* out_eps_inf,         // [n_q * 9]
        double* out_wall_s           // [n_q]
    ) {
        auto t_start = std::chrono::steady_clock::now();
        CUDA_CHECK(cudaSetDevice(gpu_id));
        if (n_q <= 0 || tmpl.nspin != 1 || tmpl.noncolin != 0 || tmpl.gamma_only != 0) {
            fprintf(stderr, "[vyv_dfpt] Unsupported configuration (n_q=%d, nspin=%d, noncolin=%d, gamma=%d)\n",
                    n_q, tmpl.nspin, tmpl.noncolin, tmpl.gamma_only);
            return -3;
        }
        if (tmpl.nqx_beta <= 0 || tmpl.nqx_vloc <= 0) {
            fprintf(stderr, "[vyv_dfpt] VYV3 DFPT tables missing — re-export with VYV3 pw.x\n");
            return -4;
        }

        const int nr1 = tmpl.nr1, nr2 = tmpl.nr2, nr3 = tmpl.nr3, nnr = tmpl.nnr;
        const int nr1s = tmpl.nr1s, nr2s = tmpl.nr2s, nr3s = tmpl.nr3s, nnr_s = tmpl.nnr_s;
        const int ngm = tmpl.ngm, ngms = tmpl.ngms, nat = tmpl.nat, nsp = tmpl.nsp;
        const int nkb = tmpl.nkb, nhm = tmpl.nhm, okvan = tmpl.okvan, doublegrid = tmpl.doublegrid;
        const int nh_tri = okvan ? tmpl.nh_tri : 1;
        const int has_gga = (tmpl.igcx > 0 || tmpl.igcc > 0) ? 1 : 0;
        const int is_pbesol = (tmpl.igcx == 10 || tmpl.igcc == 8) ? 1 : 0;
        const int nlcc_any = tmpl.dfpt_nlcc_any;
        const int nmodes = 3 * nat;
        const double omega = tmpl.omega, tpiba = tmpl.tpiba, tpiba2 = tmpl.tpiba2;
        const double inv_Np = 1.0 / (double)nnr;
        const double inv_Ns = 1.0 / (double)nnr_s;
        const int nocc = (int)llround(tmpl.nelec * 0.5);
        const int nbnd = std::max(tmpl.nbnd, nocc);

        // ====================================================================
        // STEP 1: Ground-state SCF (via existing BatchedGPUEngine!)
        // ====================================================================
        std::vector<HostSystemState> gs_vec(1, tmpl);
        std::vector<ResultRecord> gs_recs;
        int rc = run_inflight_batch(1, 1, std::max(100, tmpl.niter), gs_vec, false, gs_recs);
        if (rc != 0 || !gs_recs[0].converged) {
            fprintf(stderr, "[vyv_dfpt] Ground-state SCF failed (rc=%d, conv=%d)\n", rc, gs_recs.empty() ? 0 : gs_recs[0].converged);
            return -5;
        }

        // Copy converged ground-state rho_r, rho_g, veff_p, vrs, deeq into dedicated DFPT buffers
        GpuBuf b_rho_r, b_rho_g, b_rho_core, b_vltot, b_veff_p, b_veff_g, b_vrs, b_deeq, b_vxc_p;
        double* df_rho_r    = (double*)b_rho_r.ensure((size_t)nnr * sizeof(double));
        double2* df_rho_g   = (double2*)b_rho_g.ensure((size_t)ngm * sizeof(double2));
        double* df_rho_core = (double*)b_rho_core.ensure((size_t)nnr * sizeof(double));
        double* df_vltot    = (double*)b_vltot.ensure((size_t)nnr * sizeof(double));
        double* df_veff_p   = (double*)b_veff_p.ensure((size_t)nnr * sizeof(double));
        double2* df_veff_g  = (double2*)b_veff_g.ensure((size_t)ngm * sizeof(double2));
        double* df_vrs      = (double*)b_vrs.ensure((size_t)nnr_s * sizeof(double));
        double* df_deeq     = (double*)b_deeq.ensure((size_t)std::max(1, nat * nhm * nhm) * sizeof(double));
        double* df_vxc_p    = (double*)b_vxc_p.ensure((size_t)nnr * sizeof(double));

        CUDA_CHECK(cudaMemcpy(df_rho_r, d_rho_in_r.ptr, (size_t)nnr * sizeof(double), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(df_rho_g, d_rho_in_g.ptr, (size_t)ngm * sizeof(double2), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(df_rho_core, tmpl.rho_core.data(), (size_t)nnr * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(df_vltot, tmpl.vltot.data(), (size_t)nnr * sizeof(double), cudaMemcpyHostToDevice));

        // Recompute self-consistent V_Hxc, V_eff, V_rs, and deeq from exact converged rho_r/rho_g!
        GpuBuf b_g, b_gg, b_g_idx3d, b_g_idx3d_s, b_tau, b_ityp, b_nh, b_ofs, b_zv, b_nlcc;
        double* df_g       = (double*)b_g.ensure((size_t)ngm * 3 * sizeof(double));
        double* df_gg      = (double*)b_gg.ensure((size_t)ngm * sizeof(double));
        int* df_g_idx3d    = (int*)b_g_idx3d.ensure((size_t)ngm * sizeof(int));
        int* df_g_idx3d_s  = (int*)b_g_idx3d_s.ensure((size_t)ngms * sizeof(int));
        double* df_tau     = (double*)b_tau.ensure((size_t)nat * 3 * sizeof(double));
        int* df_ityp       = (int*)b_ityp.ensure((size_t)nat * sizeof(int));
        int* df_nh         = (int*)b_nh.ensure((size_t)nsp * sizeof(int));
        int* df_ofs        = (int*)b_ofs.ensure((size_t)nat * sizeof(int));
        double* df_zv      = (double*)b_zv.ensure((size_t)nsp * sizeof(double));
        int* df_nlcc       = (int*)b_nlcc.ensure((size_t)nsp * sizeof(int));
        CUDA_CHECK(cudaMemcpy(df_g, tmpl.g.data(), (size_t)ngm * 3 * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(df_gg, tmpl.gg.data(), (size_t)ngm * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(df_g_idx3d, tmpl.g_idx3d.data(), (size_t)ngm * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(df_g_idx3d_s, tmpl.g_idx3d_s.data(), (size_t)ngms * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(df_tau, tmpl.tau.data(), (size_t)nat * 3 * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(df_ityp, tmpl.ityp.data(), (size_t)nat * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(df_nh, tmpl.nh.data(), (size_t)nsp * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(df_ofs, tmpl.ofsbeta.data(), (size_t)nat * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(df_zv, tmpl.zv.data(), (size_t)nsp * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(df_nlcc, tmpl.nlcc_flag.data(), (size_t)nsp * sizeof(int), cudaMemcpyHostToDevice));

        {
            // Set active=1 explicitly (run_inflight_batch sets active[0]=0 upon convergence!)
            int one_i = 1;
            CUDA_CHECK(cudaMemcpy(d_active.ptr, &one_i, sizeof(int), cudaMemcpyHostToDevice));
            double* vhxc_tmp = (double*)d_vhxc_out.ensure((size_t)nnr * sizeof(double));
            double* eh_tmp = (double*)d_ehart.ensure(sizeof(double));
            double* et_tmp = (double*)d_etxc.ensure(sizeof(double));
            batched_v_of_rho(
                1, nr1, nr2, nr3, nnr, ngm, tmpl.gstart, 1, 0, has_gga, is_pbesol,
                (int*)d_active.ptr, (int*)d_lsign.ptr, (double*)d_ux.ptr,
                (double*)d_omega.ptr, (double*)d_tpiba.ptr, (double*)d_tpiba2.ptr,
                df_g, df_gg, df_g_idx3d, df_rho_core, (double2*)d_rhog_core.ptr,
                df_rho_r, df_rho_g, vhxc_tmp, eh_tmp, et_tmp, tmpl.iexch, tmpl.icorr, tmpl.igcx, 0.0, 0.0, nullptr);
            // Save V_xc (vhxc - vh) for dynmatcc if NLCC!
            std::vector<double> vl_h(nnr), vhxc_h(nnr), veff_h(nnr);
            CUDA_CHECK(cudaMemcpy(vl_h.data(), df_vltot, (size_t)nnr * sizeof(double), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(vhxc_h.data(), vhxc_tmp, (size_t)nnr * sizeof(double), cudaMemcpyDeviceToHost));
            for (int ir = 0; ir < nnr; ++ir) veff_h[ir] = vl_h[ir] + vhxc_h[ir];
            CUDA_CHECK(cudaMemcpy(df_veff_p, veff_h.data(), (size_t)nnr * sizeof(double), cudaMemcpyHostToDevice));
            if (nlcc_any) {
                std::vector<double2> vh_h(nnr);
                CUDA_CHECK(cudaMemcpy(vh_h.data(), d_vh_fft.ptr, (size_t)nnr * sizeof(double2), cudaMemcpyDeviceToHost));
                std::vector<double> vxc_h(nnr);
                for (int ir = 0; ir < nnr; ++ir) vxc_h[ir] = vhxc_h[ir] - vh_h[ir].x;
                CUDA_CHECK(cudaMemcpy(df_vxc_p, vxc_h.data(), (size_t)nnr * sizeof(double), cudaMemcpyHostToDevice));
            }
            // FFT veff_p -> veff_g (and interpolate to vrs if doublegrid)
            double2* fft1 = (double2*)d_fft_buf.ensure((size_t)std::max(nnr, nnr_s) * sizeof(double2));
            k_batched_pack_real_to_cpx<<<(nnr + 255) / 256, 256>>>(1, nnr, df_veff_p, fft1);
            cufftHandle p1_d = get_plan3d(nr1, nr2, nr3, 1);
            CUFFT_CHECK_VOID(cufftExecZ2Z(p1_d, (cufftDoubleComplex*)fft1, (cufftDoubleComplex*)fft1, CUFFT_FORWARD));
            k_dfpt_extract_g<<<(ngm + 255) / 256, 256>>>(1, ngm, nnr, inv_Np, df_g_idx3d, fft1, df_veff_g);
            if (doublegrid) {
                double2* ffts = (double2*)d_vh_fft.ensure((size_t)nnr_s * sizeof(double2));
                CUDA_CHECK(cudaMemset(ffts, 0, (size_t)nnr_s * sizeof(double2)));
                k_dfpt_interp_p2s_g<<<(ngms + 255) / 256, 256>>>(1, ngms, nnr, nnr_s, inv_Np, df_g_idx3d, df_g_idx3d_s, fft1, ffts);
                cufftHandle p1_s = get_plan3d(nr1s, nr2s, nr3s, 1);
                CUFFT_CHECK_VOID(cufftExecZ2Z(p1_s, (cufftDoubleComplex*)ffts, (cufftDoubleComplex*)ffts, CUFFT_INVERSE));
                k_batched_cpx_to_real<<<(nnr_s + 255) / 256, 256>>>(1, nnr_s, ffts, df_vrs);
            } else {
                CUDA_CHECK(cudaMemcpy(df_vrs, df_veff_p, (size_t)nnr_s * sizeof(double), cudaMemcpyDeviceToDevice));
            }
            if (okvan) {
                k_batched_newd_us<<<nat * nh_tri, 256>>>(
                    1, ngm, 1, nat, nhm, nh_tri,
                    (int*)d_active.ptr, (double*)d_omega.ptr,
                    df_g, df_tau, df_ityp, (int*)d_tvanp.ptr, df_nh,
                    (double*)d_dvan.ptr, (double2*)d_qgm0.ptr, df_veff_g, df_deeq);
            } else if (nhm > 0) {
                CUDA_CHECK(cudaMemcpy(df_deeq, tmpl.deeq.data(), (size_t)nat * nhm * nhm * sizeof(double), cudaMemcpyHostToDevice));
            }
        }

        const bool dbg = (std::getenv("VYV_DFPT_DEBUG") != nullptr);
        if (dbg) {
            double vrs0[4] = {}, dq0[4] = {};
            cudaMemcpy(vrs0, df_vrs, std::min(4, nnr_s) * sizeof(double), cudaMemcpyDeviceToHost);
            if (nhm > 0) cudaMemcpy(dq0, df_deeq, std::min(4, nat * nhm * nhm) * sizeof(double), cudaMemcpyDeviceToHost);
            fprintf(stderr, "[DFPT DBG] GS Etot=%.10f, vrs[0..3]=%.4f %.4f %.4f %.4f, deeq[0..3]=%.4f %.4f %.4f %.4f\n",
                    gs_recs[0].etot_ry, vrs0[0], vrs0[1], vrs0[2], vrs0[3], dq0[0], dq0[1], dq0[2], dq0[3]);
        }

        // Upload DFPT radial & USPP tables
        GpuBuf b_indv, b_nhtol, b_nhtolm, b_tab_beta, b_tab_vloc, b_tab_rhc, b_dpqq;
        GpuBuf b_tvanp, b_qq_nt, b_lpx, b_lpl, b_ap, b_tab_qrad, b_qgm0;
        int* df_indv      = (int*)b_indv.ensure((size_t)std::max(1, nsp * nhm) * sizeof(int));
        int* df_nhtol     = (int*)b_nhtol.ensure((size_t)std::max(1, nsp * nhm) * sizeof(int));
        int* df_nhtolm    = (int*)b_nhtolm.ensure((size_t)std::max(1, nsp * nhm) * sizeof(int));
        double* df_tbeta  = (double*)b_tab_beta.ensure((size_t)std::max((size_t)1, tmpl.tab_beta.size()) * sizeof(double));
        double* df_tvloc  = (double*)b_tab_vloc.ensure((size_t)tmpl.tab_vloc.size() * sizeof(double));
        double* df_trhc   = nlcc_any ? (double*)b_tab_rhc.ensure((size_t)tmpl.tab_rhc.size() * sizeof(double)) : nullptr;
        double* df_dpqq   = okvan ? (double*)b_dpqq.ensure((size_t)tmpl.dpqq.size() * sizeof(double)) : nullptr;
        int* df_tvanp     = (int*)b_tvanp.ensure((size_t)nsp * sizeof(int));
        double* df_qq_nt  = okvan ? (double*)b_qq_nt.ensure((size_t)tmpl.qq_nt.size() * sizeof(double)) : nullptr;
        int* df_lpx       = okvan ? (int*)b_lpx.ensure((size_t)tmpl.lpx.size() * sizeof(int)) : nullptr;
        int* df_lpl       = okvan ? (int*)b_lpl.ensure((size_t)tmpl.lpl.size() * sizeof(int)) : nullptr;
        double* df_ap     = okvan ? (double*)b_ap.ensure((size_t)tmpl.ap.size() * sizeof(double)) : nullptr;
        double* df_qrad   = okvan ? (double*)b_tab_qrad.ensure((size_t)tmpl.tab_qrad.size() * sizeof(double)) : nullptr;
        double2* df_qgm0  = okvan ? (double2*)b_qgm0.ensure((size_t)tmpl.qgm0.size() * sizeof(double2)) : nullptr;

        if (!tmpl.dfpt_indv.empty()) {
            CUDA_CHECK(cudaMemcpy(df_indv, tmpl.dfpt_indv.data(), tmpl.dfpt_indv.size() * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(df_nhtol, tmpl.dfpt_nhtol.data(), tmpl.dfpt_nhtol.size() * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(df_nhtolm, tmpl.dfpt_nhtolm.data(), tmpl.dfpt_nhtolm.size() * sizeof(int), cudaMemcpyHostToDevice));
        }
        if (!tmpl.tab_beta.empty()) CUDA_CHECK(cudaMemcpy(df_tbeta, tmpl.tab_beta.data(), tmpl.tab_beta.size() * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(df_tvloc, tmpl.tab_vloc.data(), tmpl.tab_vloc.size() * sizeof(double), cudaMemcpyHostToDevice));
        if (nlcc_any) CUDA_CHECK(cudaMemcpy(df_trhc, tmpl.tab_rhc.data(), tmpl.tab_rhc.size() * sizeof(double), cudaMemcpyHostToDevice));
        if (okvan) {
            CUDA_CHECK(cudaMemcpy(df_tvanp, tmpl.tvanp.data(), (size_t)nsp * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(df_qq_nt, tmpl.qq_nt.data(), tmpl.qq_nt.size() * sizeof(double), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(df_lpx, tmpl.lpx.data(), tmpl.lpx.size() * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(df_lpl, tmpl.lpl.data(), tmpl.lpl.size() * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(df_ap, tmpl.ap.data(), tmpl.ap.size() * sizeof(double), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(df_qrad, tmpl.tab_qrad.data(), tmpl.tab_qrad.size() * sizeof(double), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(df_qgm0, tmpl.qgm0.data(), tmpl.qgm0.size() * sizeof(double2), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(df_dpqq, tmpl.dpqq.data(), tmpl.dpqq.size() * sizeof(double), cudaMemcpyHostToDevice));
        } else {
            std::vector<int> zt(nsp, 0);
            CUDA_CHECK(cudaMemcpy(df_tvanp, zt.data(), (size_t)nsp * sizeof(int), cudaMemcpyHostToDevice));
        }

        // Precompute ground-state rho0_tot, grad rho0_tot, and exact QE dmuxc / dvxc_{rr,sr,ss,s} ONCE!
        GpuBuf b_rho0_tot, b_grho0, b_dmuxc, b_dvxc_rr, b_dvxc_sr, b_dvxc_ss, b_dvxc_s;
        double* df_rho0_tot = (double*)b_rho0_tot.ensure((size_t)nnr * sizeof(double));
        double* df_grho0    = has_gga ? (double*)b_grho0.ensure((size_t)3 * nnr * sizeof(double)) : nullptr;
        double* df_dmuxc    = (double*)b_dmuxc.ensure((size_t)nnr * sizeof(double));
        double* df_dvxc_rr  = (double*)b_dvxc_rr.ensure((size_t)nnr * sizeof(double));
        double* df_dvxc_sr  = (double*)b_dvxc_sr.ensure((size_t)nnr * sizeof(double));
        double* df_dvxc_ss  = (double*)b_dvxc_ss.ensure((size_t)nnr * sizeof(double));
        double* df_dvxc_s   = (double*)b_dvxc_s.ensure((size_t)nnr * sizeof(double));
        {
            double2* rfft = (double2*)d_fft_buf.ensure((size_t)nnr * sizeof(double2));
            k_dfpt_pack_rho0<<<(nnr + 255) / 256, 256>>>(nnr, df_rho_r, df_rho_core, df_rho0_tot, rfft);
            if (has_gga) {
                cufftHandle p1_d = get_plan3d(nr1, nr2, nr3, 1);
                CUFFT_CHECK_VOID(cufftExecZ2Z(p1_d, (cufftDoubleComplex*)rfft, (cufftDoubleComplex*)rfft, CUFFT_FORWARD));
                double2* gfft = (double2*)d_grad_fft.ensure((size_t)3 * nnr * sizeof(double2));
                CUDA_CHECK(cudaMemset(gfft, 0, (size_t)3 * nnr * sizeof(double2)));
                k_dfpt_grad_rho0_g<<<(ngm + 255) / 256, 256>>>(ngm, nnr, tpiba, inv_Np, df_g, df_g_idx3d, rfft, gfft);
                cufftHandle p3_d = get_plan3d(nr1, nr2, nr3, 3);
                CUFFT_CHECK_VOID(cufftExecZ2Z(p3_d, (cufftDoubleComplex*)gfft, (cufftDoubleComplex*)gfft, CUFFT_INVERSE));
                k_dfpt_extract_grho0<<<(nnr + 255) / 256, 256>>>(nnr, gfft, df_grho0);
            }
            k_dfpt_setup_dxc<<<(nnr + 255) / 256, 256>>>(
                nnr, has_gga, is_pbesol, df_rho0_tot, df_grho0,
                df_dmuxc, df_dvxc_rr, df_dvxc_sr, df_dvxc_ss, df_dvxc_s);
        }

        // ====================================================================
        // STEP 2: Full-BZ k-mesh + shifted (k + q_iq) PW basis & Batched Davidson!
        // ====================================================================
        std::vector<double> xk_base;
        std::vector<double> wk_base;
        if (tmpl.nk1 > 0 && tmpl.nk2 > 0 && tmpl.nk3 > 0) {
            int Nk_grid = tmpl.nk1 * tmpl.nk2 * tmpl.nk3;
            xk_base.resize((size_t)Nk_grid * 3);
            wk_base.assign(Nk_grid, 2.0 / (double)Nk_grid);
            int idx = 0;
            for (int i1 = 0; i1 < tmpl.nk1; ++i1) {
                for (int i2 = 0; i2 < tmpl.nk2; ++i2) {
                    for (int i3 = 0; i3 < tmpl.nk3; ++i3) {
                        double c0 = (double)i1 / tmpl.nk1 + 0.5 * tmpl.k1_off / tmpl.nk1;
                        double c1 = (double)i2 / tmpl.nk2 + 0.5 * tmpl.k2_off / tmpl.nk2;
                        double c2 = (double)i3 / tmpl.nk3 + 0.5 * tmpl.k3_off / tmpl.nk3;
                        if (c0 >= 0.5) c0 -= 1.0;
                        if (c1 >= 0.5) c1 -= 1.0;
                        if (c2 >= 0.5) c2 -= 1.0;
                        xk_base[3 * idx + 0] = c0 * tmpl.bg[0] + c1 * tmpl.bg[3] + c2 * tmpl.bg[6];
                        xk_base[3 * idx + 1] = c0 * tmpl.bg[1] + c1 * tmpl.bg[4] + c2 * tmpl.bg[7];
                        xk_base[3 * idx + 2] = c0 * tmpl.bg[2] + c1 * tmpl.bg[5] + c2 * tmpl.bg[8];
                        ++idx;
                    }
                }
            }
        } else {
            xk_base = tmpl.xk;
            wk_base = tmpl.wk;
        }
        const int Nk = (int)wk_base.size();

        // Map each q-point to its shifted k+q block offset (0 if q == Gamma!)
        std::vector<int> q_kq_ofs(n_q, 0);
        std::vector<double> xk_all = xk_base;
        for (int iq = 0; iq < n_q; ++iq) {
            double q2 = q_cart_tpiba[3 * iq + 0] * q_cart_tpiba[3 * iq + 0]
                      + q_cart_tpiba[3 * iq + 1] * q_cart_tpiba[3 * iq + 1]
                      + q_cart_tpiba[3 * iq + 2] * q_cart_tpiba[3 * iq + 2];
            if (q2 < 1.0e-12) {
                q_kq_ofs[iq] = 0;
            } else {
                q_kq_ofs[iq] = (int)(xk_all.size() / 3);
                for (int ik = 0; ik < Nk; ++ik) {
                    xk_all.push_back(xk_base[3 * ik + 0] + q_cart_tpiba[3 * iq + 0]);
                    xk_all.push_back(xk_base[3 * ik + 1] + q_cart_tpiba[3 * iq + 1]);
                    xk_all.push_back(xk_base[3 * ik + 2] + q_cart_tpiba[3 * iq + 2]);
                }
            }
        }
        const int N_k_tot = (int)(xk_all.size() / 3);

        // Build exact PW lists igk_all[N_k_tot, npwx_d] (exact QE gk_sort criterion: |k+G|^2*tpiba2 <= ecutwfc)
        std::vector<std::vector<std::pair<double, int>>> gk_lists(N_k_tot);
        int npwx_d = 1;
        double ecut_lim = tmpl.ecutwfc + 1.0e-8;
        for (int ik = 0; ik < N_k_tot; ++ik) {
            double kx = xk_all[3 * ik + 0], ky = xk_all[3 * ik + 1], kz = xk_all[3 * ik + 2];
            auto& lst = gk_lists[ik];
            lst.reserve(tmpl.npwx + 32);
            for (int ig = 0; ig < ngm; ++ig) {
                double dx = kx + tmpl.g[3 * ig + 0];
                double dy = ky + tmpl.g[3 * ig + 1];
                double dz = kz + tmpl.g[3 * ig + 2];
                double g2 = (dx * dx + dy * dy + dz * dz) * tpiba2;
                if (g2 <= ecut_lim) lst.push_back({g2, ig});
            }
            std::sort(lst.begin(), lst.end(), [](const auto& a, const auto& b) {
                if (fabs(a.first - b.first) > 1.0e-12) return a.first < b.first;
                return a.second < b.second;
            });
            npwx_d = std::max(npwx_d, (int)lst.size());
        }

        std::vector<int> ngk_h(N_k_tot), igk_h((size_t)N_k_tot * npwx_d, 0), igk_idx3d_h((size_t)N_k_tot * npwx_d, 0);
        std::vector<double> g2kin_h((size_t)N_k_tot * npwx_d, 0.0);
        for (int ik = 0; ik < N_k_tot; ++ik) {
            int npw = (int)gk_lists[ik].size();
            ngk_h[ik] = npw;
            for (int i = 0; i < npw; ++i) {
                int ig = gk_lists[ik][i].second;
                igk_h[(size_t)ik * npwx_d + i] = ig;
                g2kin_h[(size_t)ik * npwx_d + i] = gk_lists[ik][i].first;
                int m1 = tmpl.mill[3 * ig + 0], m2 = tmpl.mill[3 * ig + 1], m3 = tmpl.mill[3 * ig + 2];
                int i1 = (m1 >= 0) ? m1 : (m1 + nr1s);
                int i2 = (m2 >= 0) ? m2 : (m2 + nr2s);
                int i3 = (m3 >= 0) ? m3 : (m3 + nr3s);
                igk_idx3d_h[(size_t)ik * npwx_d + i] = i1 + tmpl.nr1xs * (i2 + tmpl.nr2xs * i3);
            }
        }

        // Upload k-mesh tables and build vkb[N_k_tot, nkb, npwx_d] on GPU in ONE launch!
        GpuBuf b_xk, b_wk, b_ngk, b_igk, b_igk_idx3d, b_g2kin, b_vkb_all, b_q_all, b_q_kq_ofs;
        double* df_xk         = (double*)b_xk.ensure((size_t)N_k_tot * 3 * sizeof(double));
        double* df_wk         = (double*)b_wk.ensure((size_t)Nk * sizeof(double));
        int* df_ngk           = (int*)b_ngk.ensure((size_t)N_k_tot * sizeof(int));
        int* df_igk           = (int*)b_igk.ensure((size_t)N_k_tot * npwx_d * sizeof(int));
        int* df_igk_idx3d     = (int*)b_igk_idx3d.ensure((size_t)N_k_tot * npwx_d * sizeof(int));
        double* df_g2kin      = (double*)b_g2kin.ensure((size_t)N_k_tot * npwx_d * sizeof(double));
        double2* df_vkb_all   = (double2*)b_vkb_all.ensure((size_t)N_k_tot * std::max(1, nkb) * npwx_d * sizeof(double2));
        double* df_q_all      = (double*)b_q_all.ensure((size_t)n_q * 3 * sizeof(double));
        int* df_q_kq_ofs      = (int*)b_q_kq_ofs.ensure((size_t)n_q * sizeof(int));

        CUDA_CHECK(cudaMemcpy(df_xk, xk_all.data(), (size_t)N_k_tot * 3 * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(df_wk, wk_base.data(), (size_t)Nk * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(df_ngk, ngk_h.data(), (size_t)N_k_tot * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(df_igk, igk_h.data(), (size_t)N_k_tot * npwx_d * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(df_igk_idx3d, igk_idx3d_h.data(), (size_t)N_k_tot * npwx_d * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(df_g2kin, g2kin_h.data(), (size_t)N_k_tot * npwx_d * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(df_q_all, q_cart_tpiba, (size_t)n_q * 3 * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(df_q_kq_ofs, q_kq_ofs.data(), (size_t)n_q * sizeof(int), cudaMemcpyHostToDevice));

        if (nkb > 0) {
            long long tot = (long long)N_k_tot * npwx_d;
            k_dfpt_build_vkb<<<(int)((tot + 255) / 256), 256>>>(
                N_k_tot, npwx_d, nkb, nat, nsp, nhm, tmpl.lmaxkb, tmpl.dfpt_nbetam, tmpl.nqx_beta,
                tmpl.dfpt_dq, omega, tpiba, df_xk, df_ngk, df_igk, df_g, df_tau,
                df_ityp, df_nh, df_ofs, df_indv, df_nhtol, df_nhtolm, df_tbeta, df_vkb_all);
            if (dbg) {
                std::vector<double2> v0((size_t)nkb * npwx_d);
                cudaMemcpy(v0.data(), df_vkb_all, v0.size() * sizeof(double2), cudaMemcpyDeviceToHost);
                double vn = 0.0, tbn = 0.0;
                for (auto& z : v0) vn += z.x * z.x + z.y * z.y;
                for (double x : tmpl.tab_beta) tbn += x * x;
                fprintf(stderr, "[DFPT DBG] vkb(k=0) norm2=%.6f, tab_beta norm2=%.6f, lmaxkb=%d nbetam=%d nqx_beta=%d\n",
                        vn, tbn, tmpl.lmaxkb, tmpl.dfpt_nbetam, tmpl.nqx_beta);
            }
        }

        // Solve ALL N_k_tot ground-state eigenproblems (k and k+q) in ONE batched Davidson call!
        GpuBuf b_evc_all, b_et_all, b_s_evq_all;
        double2* df_evc_all   = (double2*)b_evc_all.ensure((size_t)N_k_tot * nbnd * npwx_d * sizeof(double2));
        double* df_et_all     = (double*)b_et_all.ensure((size_t)N_k_tot * nbnd * sizeof(double));
        double2* df_s_evq_all = (double2*)b_s_evq_all.ensure((size_t)N_k_tot * nocc * npwx_d * sizeof(double2));

        // Initialize evc_all with deterministic random low-G vectors (free-electron + small noise)
        {
            std::vector<double2> ev0((size_t)N_k_tot * nbnd * npwx_d, make_double2(0.0, 0.0));
            uint64_t seed = 0x9e3779b97f4a7c15ULL;
            auto rng = [&]() -> double {
                seed ^= seed >> 12; seed ^= seed << 25; seed ^= seed >> 27;
                return (double)(seed * 0x2545F4914F6CDD1DULL) / (double)UINT64_MAX - 0.5;
            };
            for (int ik = 0; ik < N_k_tot; ++ik) {
                int npw = ngk_h[ik];
                for (int ib = 0; ib < nbnd; ++ib) {
                    double2* col = ev0.data() + ((size_t)ik * nbnd + ib) * npwx_d;
                    if (ib < npw) col[ib] = make_double2(1.0, 0.0);
                    int ninit = std::min(npw, std::max(nbnd * 2, 32));
                    for (int ig = 0; ig < ninit; ++ig) {
                        col[ig].x += 0.05 * rng();
                        col[ig].y += 0.05 * rng();
                    }
                }
            }
            CUDA_CHECK(cudaMemcpy(df_evc_all, ev0.data(), ev0.size() * sizeof(double2), cudaMemcpyHostToDevice));
        }

        // Batched Davidson across ALL N_k_tot k-points simultaneously (fixed vrs & deeq, ethr=1e-13!)
        {
            std::vector<int> cb(N_k_tot, 0), ck(N_k_tot), isk0(N_k_tot, 0);
            for (int ik = 0; ik < N_k_tot; ++ik) ck[ik] = ik;
            int* cb_d = (int*)d_chunk_b.ensure((size_t)N_k_tot * sizeof(int));
            int* ck_d = (int*)d_chunk_k.ensure((size_t)N_k_tot * sizeof(int));
            int* isk_d = (int*)d_isk.ensure((size_t)N_k_tot * sizeof(int));
            double ethr_val = 1.0e-13;
            double* ethr_d = (double*)d_ethr.ensure(sizeof(double));
            CUDA_CHECK(cudaMemcpy(cb_d, cb.data(), (size_t)N_k_tot * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(ck_d, ck.data(), (size_t)N_k_tot * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(isk_d, isk0.data(), (size_t)N_k_tot * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(ethr_d, &ethr_val, sizeof(double), cudaMemcpyHostToDevice));

            // Call existing batched Davidson directly on chunks of k-points!
            const int dav_chunk = std::min(N_k_tot, 128);
            const int nbndx = 4 * nbnd;
            const double2 one_z = make_double2(1.0, 0.0), zero_z = make_double2(0.0, 0.0);
            // Helper lambda: run Davidson on chunk [k0, k0+C)
            double2* psi_c   = (double2*)d_psi.ensure((size_t)dav_chunk * nbndx * npwx_d * sizeof(double2));
            double2* hpsi_c  = (double2*)d_hpsi.ensure((size_t)dav_chunk * nbndx * npwx_d * sizeof(double2));
            double2* spsi_c  = (double2*)d_spsi.ensure((size_t)dav_chunk * nbndx * npwx_d * sizeof(double2));
            double* hdiag_c  = (double*)d_hdiag_c.ensure((size_t)dav_chunk * npwx_d * sizeof(double));
            double* sdiag_c  = (double*)d_sdiag_c.ensure((size_t)dav_chunk * npwx_d * sizeof(double));
            double2* hc_c    = (double2*)d_hc.ensure((size_t)dav_chunk * nbndx * nbndx * sizeof(double2));
            double2* vc_c    = (double2*)d_vc.ensure((size_t)dav_chunk * nbndx * nbndx * sizeof(double2));
            double2* gram_c  = (double2*)d_gram.ensure((size_t)dav_chunk * nbndx * nbndx * sizeof(double2));
            double* ew_c     = (double*)d_ew.ensure((size_t)dav_chunk * nbndx * sizeof(double));
            int* info_c      = (int*)d_dav_info.ensure((size_t)dav_chunk * sizeof(int));
            int* conv_c      = (int*)d_conv_flag.ensure((size_t)dav_chunk * nbnd * sizeof(int));
            double2* becp_c  = (double2*)d_becp.ensure((size_t)dav_chunk * nbndx * std::max(1, nkb) * sizeof(double2));
            double2* ps_c    = (double2*)d_ps.ensure((size_t)dav_chunk * nbndx * std::max(1, nkb) * sizeof(double2));

            for (int k0 = 0; k0 < N_k_tot; k0 += dav_chunk) {
                int C = std::min(dav_chunk, N_k_tot - k0);
                // Pack evc -> psi_c[C, nbndx, npwx_d]
                for (int c = 0; c < C; ++c) {
                    CUDA_CHECK(cudaMemcpy(psi_c + (size_t)c * nbndx * npwx_d,
                                          df_evc_all + (size_t)(k0 + c) * nbnd * npwx_d,
                                          (size_t)nbnd * npwx_d * sizeof(double2), cudaMemcpyDeviceToDevice));
                }
                const double2* vkb_sub = df_vkb_all + (size_t)k0 * nkb * npwx_d;
                const int* cb_sub = cb_d + k0;
                const int* ck_sub = ck_d + k0;

                // Diagonal preconditioner hdiag & sdiag
                {
                    long long tot = (long long)C * npwx_d;
                    k_batched_hdiag<<<(int)((tot + 255) / 256), 256>>>(
                        C, npwx_d, 1, nkb, nhm, nat, 1, cb_sub, ck_sub, df_ngk, isk_d, N_k_tot,
                        df_g2kin, 0, df_ityp, df_nh, df_ofs, vkb_sub, nullptr, df_deeq, hdiag_c);
                    if (okvan) {
                        k_batched_sdiag<<<(int)((tot + 255) / 256), 256>>>(
                            C, npwx_d, 1, nkb, nhm, nat, 0, cb_sub, ck_sub, df_ngk, N_k_tot,
                            df_ityp, df_tvanp, df_nh, df_ofs, vkb_sub, df_qq_nt, nullptr, sdiag_c);
                    }
                }

                // Helper to apply H and S to columns [col0, col0+m) of psi_c -> hpsi_c, spsi_c
                auto apply_hs = [&](int col0, int m) {
                    int n_it = C * m;
                    double2* fft_w = (double2*)d_fft_buf.ensure((size_t)n_it * nnr_s * sizeof(double2));
                    CUDA_CHECK_VOID(cudaMemset(fft_w, 0, (size_t)n_it * nnr_s * sizeof(double2)));
                    // Build item lists
                    std::vector<int> ic_h(n_it), iib_h(n_it);
                    for (int c = 0; c < C; ++c)
                        for (int ib = 0; ib < m; ++ib) { ic_h[c * m + ib] = c; iib_h[c * m + ib] = ib; }
                    int* ic_d = (int*)d_item_c.ensure((size_t)n_it * sizeof(int));
                    int* iib_d = (int*)d_item_ib.ensure((size_t)n_it * sizeof(int));
                    CUDA_CHECK_VOID(cudaMemcpy(ic_d, ic_h.data(), (size_t)n_it * sizeof(int), cudaMemcpyHostToDevice));
                    CUDA_CHECK_VOID(cudaMemcpy(iib_d, iib_h.data(), (size_t)n_it * sizeof(int), cudaMemcpyHostToDevice));

                    k_batched_kinetic<<<(int)(((long long)C * m * npwx_d + 255) / 256), 256>>>(
                        C, m, npwx_d, 1, nbndx, cb_sub, ck_sub, df_ngk, N_k_tot, df_g2kin, 0, psi_c, col0, hpsi_c);
                    k_batched_scatter_psi<<<(int)(((long long)n_it * npwx_d + 255) / 256), 256>>>(
                        n_it, npwx_d, 1, nnr_s, nbndx, col0, ic_d, iib_d, cb_sub, ck_sub,
                        df_ngk, N_k_tot, df_igk_idx3d, 0, psi_c, fft_w);
                    cufftHandle ps_plan = get_plan3d(nr1s, nr2s, nr3s, n_it);
                    CUFFT_CHECK_VOID(cufftExecZ2Z(ps_plan, (cufftDoubleComplex*)fft_w, (cufftDoubleComplex*)fft_w, CUFFT_INVERSE));
                    k_dfpt_apply_vrs_real<<<(int)(((long long)n_it * nnr_s + 255) / 256), 256>>>(n_it, nnr_s, df_vrs, fft_w);
                    CUFFT_CHECK_VOID(cufftExecZ2Z(ps_plan, (cufftDoubleComplex*)fft_w, (cufftDoubleComplex*)fft_w, CUFFT_FORWARD));
                    k_batched_gather_hpsi<<<(int)(((long long)n_it * npwx_d + 255) / 256), 256>>>(
                        n_it, npwx_d, 1, nnr_s, nbndx, col0, inv_Ns, ic_d, iib_d, cb_sub, ck_sub,
                        df_ngk, N_k_tot, df_igk_idx3d, 0, fft_w, hpsi_c);

                    if (okvan) {
                        for (int c = 0; c < C; ++c) {
                            CUDA_CHECK_VOID(cudaMemcpy(spsi_c + ((size_t)c * nbndx + col0) * npwx_d,
                                                       psi_c + ((size_t)c * nbndx + col0) * npwx_d,
                                                       (size_t)m * npwx_d * sizeof(double2), cudaMemcpyDeviceToDevice));
                        }
                    }
                    if (nkb > 0) {
                        CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
                            cublas, CUBLAS_OP_C, CUBLAS_OP_N, nkb, m, npwx_d,
                            &one_z, (const cuDoubleComplex*)vkb_sub, npwx_d, (long long)nkb * npwx_d,
                            (const cuDoubleComplex*)(psi_c + (size_t)col0 * npwx_d), npwx_d, (long long)nbndx * npwx_d,
                            &zero_z, (cuDoubleComplex*)becp_c, nkb, (long long)m * nkb, C));
                        k_batched_apply_deeq<<<(int)(((long long)C * m * nkb + 255) / 256), 256>>>(
                            C, m, nkb, nhm, nat, 1, 1, cb_sub, ck_sub, isk_d, N_k_tot,
                            df_ityp, df_nh, df_ofs, nullptr, df_deeq, becp_c, ps_c);
                        CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
                            cublas, CUBLAS_OP_N, CUBLAS_OP_N, npwx_d, m, nkb,
                            &one_z, (const cuDoubleComplex*)vkb_sub, npwx_d, (long long)nkb * npwx_d,
                            (const cuDoubleComplex*)ps_c, nkb, (long long)m * nkb,
                            &one_z, (cuDoubleComplex*)(hpsi_c + (size_t)col0 * npwx_d), npwx_d, (long long)nbndx * npwx_d, C));
                        if (okvan) {
                            k_batched_apply_qq<<<(int)(((long long)C * m * nkb + 255) / 256), 256>>>(
                                C, m, nkb, nhm, nat, 1, 0, df_ityp, df_tvanp, df_nh, df_ofs,
                                df_qq_nt, nullptr, becp_c, ps_c);
                            CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
                                cublas, CUBLAS_OP_N, CUBLAS_OP_N, npwx_d, m, nkb,
                                &one_z, (const cuDoubleComplex*)vkb_sub, npwx_d, (long long)nkb * npwx_d,
                                (const cuDoubleComplex*)ps_c, nkb, (long long)m * nkb,
                                &one_z, (cuDoubleComplex*)(spsi_c + (size_t)col0 * npwx_d), npwx_d, (long long)nbndx * npwx_d, C));
                        }
                    }
                };

                // Clean, breakdown-proof batched Davidson loop (per-c convergence tracking!)
                int nbase = nbnd;
                apply_hs(0, nbnd);
                GpuBuf b_ew_prev;
                double* ew_prev_d = (double*)b_ew_prev.ensure((size_t)C * nbndx * sizeof(double));
                std::vector<int> k_conv_h(C, 0);

                auto solve_subspace = [&](int nb_cur) -> int {
                    CUDA_CHECK_VOID(cudaMemcpy(ew_prev_d, ew_c, (size_t)C * nbndx * sizeof(double), cudaMemcpyDeviceToDevice));
                    const double2* s_src = okvan ? spsi_c : psi_c;
                    CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
                        cublas, CUBLAS_OP_C, CUBLAS_OP_N, nb_cur, nb_cur, npwx_d,
                        &one_z, (const cuDoubleComplex*)psi_c, npwx_d, (long long)nbndx * npwx_d,
                        (const cuDoubleComplex*)hpsi_c, npwx_d, (long long)nbndx * npwx_d,
                        &zero_z, (cuDoubleComplex*)hc_c, nbndx, (long long)nbndx * nbndx, C));
                    CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
                        cublas, CUBLAS_OP_C, CUBLAS_OP_N, nb_cur, nb_cur, npwx_d,
                        &one_z, (const cuDoubleComplex*)psi_c, npwx_d, (long long)nbndx * npwx_d,
                        (const cuDoubleComplex*)s_src, npwx_d, (long long)nbndx * npwx_d,
                        &zero_z, (cuDoubleComplex*)gram_c, nbndx, (long long)nbndx * nbndx, C));
                    CUDA_CHECK_VOID(cudaStreamSynchronize(0));
                    for (int c = 0; c < C; ++c) {
                        if (k_conv_h[c]) continue;
                        int st = c % N_SOLVER_STREAMS;
                        cuDoubleComplex* Hc = (cuDoubleComplex*)(hc_c + (size_t)c * nbndx * nbndx);
                        cuDoubleComplex* Sc = (cuDoubleComplex*)(gram_c + (size_t)c * nbndx * nbndx);
                        double* ewc = ew_c + (size_t)c * nbndx;
                        int lwork = 0;
                        CUSOLVER_CHECK_VOID(cusolverDnZhegvd_bufferSize(
                            solver_handles[st], CUSOLVER_EIG_TYPE_1, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
                            nb_cur, Hc, nbndx, Sc, nbndx, ewc, &lwork));
                        cuDoubleComplex* work = (cuDoubleComplex*)d_solver_work[st].ensure((size_t)std::max(1, lwork) * sizeof(cuDoubleComplex));
                        CUSOLVER_CHECK_VOID(cusolverDnZhegvd(
                            solver_handles[st], CUSOLVER_EIG_TYPE_1, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
                            nb_cur, Hc, nbndx, Sc, nbndx, ewc, work, lwork, info_c + c));
                    }
                    for (int st = 0; st < N_SOLVER_STREAMS; ++st) CUDA_CHECK_VOID(cudaStreamSynchronize(solver_streams[st]));
                    std::vector<int> info_h(C, 0);
                    CUDA_CHECK_VOID(cudaMemcpy(info_h.data(), info_c, (size_t)C * sizeof(int), cudaMemcpyDeviceToHost));
                    int bad = 0;
                    for (int c = 0; c < C; ++c) {
                        if (k_conv_h[c]) continue;
                        if (info_h[c] != 0) ++bad;
                    }
                    if (bad == 0) {
                        for (int c = 0; c < C; ++c) {
                            if (k_conv_h[c]) continue;
                            CUDA_CHECK_VOID(cudaMemcpy(vc_c + (size_t)c * nbndx * nbndx, hc_c + (size_t)c * nbndx * nbndx,
                                                       (size_t)nbndx * nbndx * sizeof(double2), cudaMemcpyDeviceToDevice));
                        }
                    } else {
                        // Restore ew_c for ALL c so nothing gets corrupted before restart!
                        CUDA_CHECK_VOID(cudaMemcpy(ew_c, ew_prev_d, (size_t)C * nbndx * sizeof(double), cudaMemcpyDeviceToDevice));
                    }
                    return bad;
                };

                solve_subspace(nbase);
                double2* w_tmp = (double2*)d_w_dir.ensure((size_t)C * nbnd * npwx_d * sizeof(double2));
                auto rotate_to_nbnd = [&](int nb_cur) {
                    CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
                        cublas, CUBLAS_OP_N, CUBLAS_OP_N, npwx_d, nbnd, nb_cur,
                        &one_z, (const cuDoubleComplex*)psi_c, npwx_d, (long long)nbndx * npwx_d,
                        (const cuDoubleComplex*)vc_c, nbndx, (long long)nbndx * nbndx,
                        &zero_z, (cuDoubleComplex*)w_tmp, npwx_d, (long long)nbnd * npwx_d, C));
                    for (int c = 0; c < C; ++c)
                        if (!k_conv_h[c])
                            CUDA_CHECK_VOID(cudaMemcpy(psi_c + (size_t)c * nbndx * npwx_d, w_tmp + (size_t)c * nbnd * npwx_d,
                                                       (size_t)nbnd * npwx_d * sizeof(double2), cudaMemcpyDeviceToDevice));
                    CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
                        cublas, CUBLAS_OP_N, CUBLAS_OP_N, npwx_d, nbnd, nb_cur,
                        &one_z, (const cuDoubleComplex*)hpsi_c, npwx_d, (long long)nbndx * npwx_d,
                        (const cuDoubleComplex*)vc_c, nbndx, (long long)nbndx * nbndx,
                        &zero_z, (cuDoubleComplex*)w_tmp, npwx_d, (long long)nbnd * npwx_d, C));
                    for (int c = 0; c < C; ++c)
                        if (!k_conv_h[c])
                            CUDA_CHECK_VOID(cudaMemcpy(hpsi_c + (size_t)c * nbndx * npwx_d, w_tmp + (size_t)c * nbnd * npwx_d,
                                                       (size_t)nbnd * npwx_d * sizeof(double2), cudaMemcpyDeviceToDevice));
                    if (okvan) {
                        CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
                            cublas, CUBLAS_OP_N, CUBLAS_OP_N, npwx_d, nbnd, nb_cur,
                            &one_z, (const cuDoubleComplex*)spsi_c, npwx_d, (long long)nbndx * npwx_d,
                            (const cuDoubleComplex*)vc_c, nbndx, (long long)nbndx * nbndx,
                            &zero_z, (cuDoubleComplex*)w_tmp, npwx_d, (long long)nbnd * npwx_d, C));
                        for (int c = 0; c < C; ++c)
                            if (!k_conv_h[c])
                                CUDA_CHECK_VOID(cudaMemcpy(spsi_c + (size_t)c * nbndx * npwx_d, w_tmp + (size_t)c * nbnd * npwx_d,
                                                           (size_t)nbnd * npwx_d * sizeof(double2), cudaMemcpyDeviceToDevice));
                    }
                };
                rotate_to_nbnd(nbase);
                nbase = nbnd;

                for (int dit = 0; dit < 60; ++dit) {
                    if (nbase + nbnd > nbndx) {
                        rotate_to_nbnd(nbase);
                        nbase = nbnd;
                    }
                    const double2* s_src = okvan ? spsi_c : psi_c;
                    if (nbase > nbnd) {
                        CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
                            cublas, CUBLAS_OP_N, CUBLAS_OP_N, npwx_d, nbnd, nbase,
                            &one_z, (const cuDoubleComplex*)hpsi_c, npwx_d, (long long)nbndx * npwx_d,
                            (const cuDoubleComplex*)vc_c, nbndx, (long long)nbndx * nbndx,
                            &zero_z, (cuDoubleComplex*)(psi_c + (size_t)nbase * npwx_d), npwx_d, (long long)nbndx * npwx_d, C));
                        CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
                            cublas, CUBLAS_OP_N, CUBLAS_OP_N, npwx_d, nbnd, nbase,
                            &one_z, (const cuDoubleComplex*)s_src, npwx_d, (long long)nbndx * npwx_d,
                            (const cuDoubleComplex*)vc_c, nbndx, (long long)nbndx * nbndx,
                            &zero_z, (cuDoubleComplex*)w_tmp, npwx_d, (long long)nbnd * npwx_d, C));
                    } else {
                        for (int c = 0; c < C; ++c) {
                            CUDA_CHECK_VOID(cudaMemcpy(psi_c + ((size_t)c * nbndx + nbase) * npwx_d,
                                                       hpsi_c + (size_t)c * nbndx * npwx_d,
                                                       (size_t)nbnd * npwx_d * sizeof(double2), cudaMemcpyDeviceToDevice));
                            CUDA_CHECK_VOID(cudaMemcpy(w_tmp + (size_t)c * nbnd * npwx_d,
                                                       s_src + (size_t)c * nbndx * npwx_d,
                                                       (size_t)nbnd * npwx_d * sizeof(double2), cudaMemcpyDeviceToDevice));
                        }
                    }
                    double* r2_d = (double*)d_descf.ensure((size_t)C * nbnd * sizeof(double));
                    k_dfpt_dav_res_precond<<<C * nbnd, 256>>>(
                        C, nbnd, nbndx, npwx_d, okvan, ck_sub, df_ngk,
                        hdiag_c, sdiag_c, ew_c, w_tmp,
                        psi_c + (size_t)nbase * npwx_d, r2_d);
                    std::vector<double> r2_h((size_t)C * nbnd);
                    CUDA_CHECK_VOID(cudaMemcpy(r2_h.data(), r2_d, r2_h.size() * sizeof(double), cudaMemcpyDeviceToHost));
                    double max_r2 = 0.0;
                    int n_unconv_k = 0;
                    for (int c = 0; c < C; ++c) {
                        if (k_conv_h[c]) continue;
                        double cr2 = 0.0;
                        for (int ib = 0; ib < nbnd; ++ib) cr2 = fmax(cr2, r2_h[(size_t)c * nbnd + ib]);
                        max_r2 = fmax(max_r2, cr2);
                        if (cr2 < 1.0e-12) {
                            // Rotate this newly converged k-point to columns [0..nbnd) and freeze it!
                            if (nbase > nbnd) {
                                CUBLAS_CHECK_VOID(cublasZgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, npwx_d, nbnd, nbase,
                                    &one_z, (const cuDoubleComplex*)(psi_c + (size_t)c * nbndx * npwx_d), npwx_d,
                                    (const cuDoubleComplex*)(vc_c + (size_t)c * nbndx * nbndx), nbndx,
                                    &zero_z, (cuDoubleComplex*)(w_tmp + (size_t)c * nbnd * npwx_d), npwx_d));
                                CUDA_CHECK_VOID(cudaMemcpy(psi_c + (size_t)c * nbndx * npwx_d, w_tmp + (size_t)c * nbnd * npwx_d,
                                                           (size_t)nbnd * npwx_d * sizeof(double2), cudaMemcpyDeviceToDevice));
                                if (okvan) {
                                    CUBLAS_CHECK_VOID(cublasZgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, npwx_d, nbnd, nbase,
                                        &one_z, (const cuDoubleComplex*)(spsi_c + (size_t)c * nbndx * npwx_d), npwx_d,
                                        (const cuDoubleComplex*)(vc_c + (size_t)c * nbndx * nbndx), nbndx,
                                        &zero_z, (cuDoubleComplex*)(w_tmp + (size_t)c * nbnd * npwx_d), npwx_d));
                                    CUDA_CHECK_VOID(cudaMemcpy(spsi_c + (size_t)c * nbndx * npwx_d, w_tmp + (size_t)c * nbnd * npwx_d,
                                                               (size_t)nbnd * npwx_d * sizeof(double2), cudaMemcpyDeviceToDevice));
                                }
                            }
                            k_conv_h[c] = 1;
                        } else {
                            ++n_unconv_k;
                        }
                    }
                    if (dbg && k0 == 0 && (dit < 10 || dit % 5 == 0 || n_unconv_k == 0)) {
                        fprintf(stderr, "[DFPT DBG] dav dit=%d nbase=%d max_r2=%.3e unconv_k=%d\n", dit, nbase, max_r2, n_unconv_k);
                    }
                    if (n_unconv_k == 0) break;

                    int seed_ofs = nbase + dit * 11 + 17;
                    k_dfpt_dav_normalize_cols<<<C * nbnd, 256>>>(C, nbnd, nbndx, npwx_d, seed_ofs, ck_sub, df_ngk, psi_c + (size_t)nbase * npwx_d);
                    double2 neg_one = make_double2(-1.0, 0.0);
                    for (int opass = 0; opass < 2; ++opass) {
                        CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
                            cublas, CUBLAS_OP_C, CUBLAS_OP_N, nbase, nbnd, npwx_d,
                            &one_z, (const cuDoubleComplex*)s_src, npwx_d, (long long)nbndx * npwx_d,
                            (const cuDoubleComplex*)(psi_c + (size_t)nbase * npwx_d), npwx_d, (long long)nbndx * npwx_d,
                            &zero_z, (cuDoubleComplex*)gram_c, nbndx, (long long)nbndx * nbndx, C));
                        CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
                            cublas, CUBLAS_OP_N, CUBLAS_OP_N, npwx_d, nbnd, nbase,
                            &neg_one, (const cuDoubleComplex*)psi_c, npwx_d, (long long)nbndx * npwx_d,
                            (const cuDoubleComplex*)gram_c, nbndx, (long long)nbndx * nbndx,
                            &one_z, (cuDoubleComplex*)(psi_c + (size_t)nbase * npwx_d), npwx_d, (long long)nbndx * npwx_d, C));
                    }
                    k_dfpt_dav_mgs_block<<<C, 256>>>(C, nbnd, nbndx, npwx_d, ck_sub, df_ngk, psi_c + (size_t)nbase * npwx_d);
                    k_dfpt_dav_normalize_cols<<<C * nbnd, 256>>>(C, nbnd, nbndx, npwx_d, seed_ofs + 41, ck_sub, df_ngk, psi_c + (size_t)nbase * npwx_d);
                    // One final projection against psi_c[0..nbase) in case any tiny column was refreshed
                    CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
                        cublas, CUBLAS_OP_C, CUBLAS_OP_N, nbase, nbnd, npwx_d,
                        &one_z, (const cuDoubleComplex*)s_src, npwx_d, (long long)nbndx * npwx_d,
                        (const cuDoubleComplex*)(psi_c + (size_t)nbase * npwx_d), npwx_d, (long long)nbndx * npwx_d,
                        &zero_z, (cuDoubleComplex*)gram_c, nbndx, (long long)nbndx * nbndx, C));
                    CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
                        cublas, CUBLAS_OP_N, CUBLAS_OP_N, npwx_d, nbnd, nbase,
                        &neg_one, (const cuDoubleComplex*)psi_c, npwx_d, (long long)nbndx * npwx_d,
                        (const cuDoubleComplex*)gram_c, nbndx, (long long)nbndx * nbndx,
                        &one_z, (cuDoubleComplex*)(psi_c + (size_t)nbase * npwx_d), npwx_d, (long long)nbndx * npwx_d, C));
                    k_dfpt_dav_mgs_block<<<C, 256>>>(C, nbnd, nbndx, npwx_d, ck_sub, df_ngk, psi_c + (size_t)nbase * npwx_d);

                    apply_hs(nbase, nbnd);
                    int bad = solve_subspace(nbase + nbnd);
                    if (dbg && k0 == 0 && (dit < 10 || bad > 0)) {
                        fprintf(stderr, "[DFPT DBG]   solve_subspace(%d) bad=%d\n", nbase + nbnd, bad);
                    }
                    if (bad == 0) {
                        nbase += nbnd;
                    } else {
                        rotate_to_nbnd(nbase);
                        nbase = nbnd;
                        if (dit >= 55 && max_r2 < 1.0e-11) break;
                    }
                }
                rotate_to_nbnd(nbase);

                // Save converged evc, et, and S*evc for chunk [k0, k0+C)
                for (int c = 0; c < C; ++c) {
                    CUDA_CHECK(cudaMemcpy(df_evc_all + (size_t)(k0 + c) * nbnd * npwx_d,
                                          psi_c + (size_t)c * nbndx * npwx_d,
                                          (size_t)nbnd * npwx_d * sizeof(double2), cudaMemcpyDeviceToDevice));
                    CUDA_CHECK(cudaMemcpy(df_et_all + (size_t)(k0 + c) * nbnd,
                                          ew_c + (size_t)c * nbndx,
                                          (size_t)nbnd * sizeof(double), cudaMemcpyDeviceToDevice));
                    const double2* s_out_src = okvan ? spsi_c : psi_c;
                    CUDA_CHECK(cudaMemcpy(df_s_evq_all + (size_t)(k0 + c) * nocc * npwx_d,
                                          s_out_src + (size_t)c * nbndx * npwx_d,
                                          (size_t)nocc * npwx_d * sizeof(double2), cudaMemcpyDeviceToDevice));
                }
            }
        }

        // Compute alpha_pv = 2.0 * (e_max - e_min) + 2.0 (strictly positive valence projector shift!)
        std::vector<double> et_all_h((size_t)N_k_tot * nbnd);
        CUDA_CHECK(cudaMemcpy(et_all_h.data(), df_et_all, et_all_h.size() * sizeof(double), cudaMemcpyDeviceToHost));
        double e_min = 1e30, e_max = -1e30;
        for (int ik = 0; ik < N_k_tot; ++ik) {
            for (int ib = 0; ib < nbnd; ++ib) {
                double e = et_all_h[(size_t)ik * nbnd + ib];
                e_min = fmin(e_min, e); e_max = fmax(e_max, e);
            }
        }
        const double alpha_pv = 2.0 * (e_max - e_min) + 2.0;
        if (dbg) {
            fprintf(stderr, "[DFPT DBG] Nk=%d, N_k_tot=%d, npwx_d=%d, nbnd=%d, nocc=%d, e_min=%.4f, e_max=%.4f, alpha_pv=%.4f\n",
                    Nk, N_k_tot, npwx_d, nbnd, nocc, e_min, e_max, alpha_pv);
            fprintf(stderr, "[DFPT DBG] et[k=0]:");
            for (int ib = 0; ib < nbnd; ++ib) fprintf(stderr, " %.6f", et_all_h[ib]);
            fprintf(stderr, "\n");
            if (N_k_tot > Nk) {
                fprintf(stderr, "[DFPT DBG] et[k+q=Nk]:");
                for (int ib = 0; ib < nbnd; ++ib) fprintf(stderr, " %.6f", et_all_h[(size_t)Nk * nbnd + ib]);
                fprintf(stderr, "\n");
            }
        }

        // Precompute real-space evc_r[Nk, nocc, nnr_s] on GPU (for drhos & dvscf * evc)
        GpuBuf b_evc_r;
        double2* df_evc_r = (double2*)b_evc_r.ensure((size_t)Nk * nocc * nnr_s * sizeof(double2));
        {
            std::vector<int> base_ik(Nk);
            for (int ik = 0; ik < Nk; ++ik) base_ik[ik] = ik;
            int* base_ik_d = (int*)d_item_k.ensure((size_t)Nk * sizeof(int));
            CUDA_CHECK(cudaMemcpy(base_ik_d, base_ik.data(), (size_t)Nk * sizeof(int), cudaMemcpyHostToDevice));
            // Pack base evc[Nk, nocc, npwx_d]
            GpuBuf b_tmp_evc;
            double2* tmp_e = (double2*)b_tmp_evc.ensure((size_t)Nk * nocc * npwx_d * sizeof(double2));
            for (int ik = 0; ik < Nk; ++ik) {
                CUDA_CHECK(cudaMemcpy(tmp_e + (size_t)ik * nocc * npwx_d,
                                      df_evc_all + (size_t)ik * nbnd * npwx_d,
                                      (size_t)nocc * npwx_d * sizeof(double2), cudaMemcpyDeviceToDevice));
            }
            CUDA_CHECK(cudaMemset(df_evc_r, 0, (size_t)Nk * nocc * nnr_s * sizeof(double2)));
            k_dfpt_scatter_wfc<<<(int)(((long long)Nk * nocc * npwx_d + 255) / 256), 256>>>(
                Nk, nocc, npwx_d, nnr_s, base_ik_d, df_ngk, df_igk_idx3d, tmp_e, df_evc_r);
            cufftHandle p_evc = get_plan3d(nr1s, nr2s, nr3s, Nk * nocc);
            CUFFT_CHECK_VOID(cufftExecZ2Z(p_evc, (cufftDoubleComplex*)df_evc_r, (cufftDoubleComplex*)df_evc_r, CUFFT_INVERSE));
        }

        // Precompute becq_all[N_k_tot, nbnd, nkb] and alpq_all[3, N_k_tot, nbnd, nkb] via batched ZGEMM!
        // Note: first Nk entries of becq_all/alpq_all ARE becp1[Nk, nbnd, nkb] and alphap[3, Nk, nbnd, nkb]!
        GpuBuf b_becq_all, b_alpq_all;
        double2* df_becq_all = (double2*)b_becq_all.ensure((size_t)N_k_tot * nbnd * std::max(1, nkb) * sizeof(double2));
        double2* df_alpq_all = (double2*)b_alpq_all.ensure((size_t)3 * N_k_tot * nbnd * std::max(1, nkb) * sizeof(double2));
        const double2 one_z = make_double2(1.0, 0.0), zero_z = make_double2(0.0, 0.0), neg_one_z = make_double2(-1.0, 0.0);
        if (nkb > 0) {
            CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
                cublas, CUBLAS_OP_C, CUBLAS_OP_N, nkb, nbnd, npwx_d,
                &one_z, (const cuDoubleComplex*)df_vkb_all, npwx_d, (long long)nkb * npwx_d,
                (const cuDoubleComplex*)df_evc_all, npwx_d, (long long)nbnd * npwx_d,
                &zero_z, (cuDoubleComplex*)df_becq_all, nkb, (long long)nbnd * nkb, N_k_tot));
            GpuBuf b_ikg_evc;
            double2* ikg_evc = (double2*)b_ikg_evc.ensure((size_t)3 * N_k_tot * nbnd * npwx_d * sizeof(double2));
            k_dfpt_mul_ikg<<<(int)(((long long)3 * N_k_tot * nbnd * npwx_d + 255) / 256), 256>>>(
                N_k_tot, nbnd, nbnd, npwx_d, tpiba, df_xk, df_ngk, df_igk, df_g, df_evc_all, ikg_evc);
            for (int ipol = 0; ipol < 3; ++ipol) {
                CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
                    cublas, CUBLAS_OP_C, CUBLAS_OP_N, nkb, nbnd, npwx_d,
                    &one_z, (const cuDoubleComplex*)df_vkb_all, npwx_d, (long long)nkb * npwx_d,
                    (const cuDoubleComplex*)(ikg_evc + (size_t)ipol * N_k_tot * nbnd * npwx_d), npwx_d, (long long)nbnd * npwx_d,
                    &zero_z, (cuDoubleComplex*)(df_alpq_all + (size_t)ipol * N_k_tot * nbnd * nkb), nkb, (long long)nbnd * nkb, N_k_tot));
            }
        }
        // Compact alphap_base[3, Nk, nbnd, nkb] for kernels indexing (ipol*Nk + ik)
        GpuBuf b_alphap_base;
        double2* df_alphap_base = (double2*)b_alphap_base.ensure((size_t)3 * Nk * nbnd * std::max(1, nkb) * sizeof(double2));
        if (nkb > 0) {
            for (int ipol = 0; ipol < 3; ++ipol) {
                CUDA_CHECK(cudaMemcpy(df_alphap_base + (size_t)ipol * Nk * nbnd * nkb,
                                      df_alpq_all + (size_t)ipol * N_k_tot * nbnd * nkb,
                                      (size_t)Nk * nbnd * nkb * sizeof(double2), cudaMemcpyDeviceToDevice));
            }
        }

        // Helper: Batched Sternheimer PCG solver for C = M_act * Nk items!
        // Solves (H(ikq) - e(ikk) S(ikq) + alpha_pv P_v(ikq)) |x> = |rhs>
        // where P_v = S|evq_occ><evq_occ|S!
        GpuBuf b_cg_r, b_cg_z, b_cg_p, b_cg_Ap, b_cg_ovl, b_cg_becp, b_cg_ps, b_cg_rz, b_cg_rz_prev, b_cg_r2, b_cg_pAp, b_cg_conv;
        auto batched_sternheimer_pcg = [&](
            int C, const int* item_ikk_d, const int* item_ikq_d, const std::vector<int>& item_ikq_h,
            const double2* rhs_d, double2* x_d, double thresh, int max_cg_iter, bool warm_start = false
        ) {
            long long total_wfc = (long long)C * nocc * npwx_d;
            double2* r_d   = (double2*)b_cg_r.ensure((size_t)total_wfc * sizeof(double2));
            double2* z_d   = (double2*)b_cg_z.ensure((size_t)total_wfc * sizeof(double2));
            double2* p_d   = (double2*)b_cg_p.ensure((size_t)total_wfc * sizeof(double2));
            double2* Ap_d  = (double2*)b_cg_Ap.ensure((size_t)total_wfc * sizeof(double2));
            double2* ovl_d = (double2*)b_cg_ovl.ensure((size_t)C * nocc * nocc * sizeof(double2));
            double2* bp_d  = (double2*)b_cg_becp.ensure((size_t)C * nocc * std::max(1, nkb) * sizeof(double2));
            double2* ps_d  = (double2*)b_cg_ps.ensure((size_t)C * nocc * std::max(1, nkb) * sizeof(double2));
            double* rz_d   = (double*)b_cg_rz.ensure((size_t)C * nocc * sizeof(double));
            double* rzp_d  = (double*)b_cg_rz_prev.ensure((size_t)C * nocc * sizeof(double));
            double* r2_d   = (double*)b_cg_r2.ensure((size_t)C * nocc * sizeof(double));
            double* pAp_d  = (double*)b_cg_pAp.ensure((size_t)C * nocc * sizeof(double));
            int* conv_d    = (int*)b_cg_conv.ensure((size_t)C * nocc * sizeof(int));

            // Build pointer arrays for cublasZgemmBatched (since item_ikq[c] can repeat/vary!)
            std::vector<const cuDoubleComplex*> ptr_vkb(C), ptr_sevq(C), ptr_p(C), ptr_bp(C), ptr_ps(C), ptr_Ap(C), ptr_ovl(C);
            for (int c = 0; c < C; ++c) {
                int ikq = item_ikq_h[c];
                ptr_vkb[c]  = (const cuDoubleComplex*)(df_vkb_all + (size_t)ikq * nkb * npwx_d);
                ptr_sevq[c] = (const cuDoubleComplex*)(df_s_evq_all + (size_t)ikq * nocc * npwx_d);
                ptr_p[c]    = (const cuDoubleComplex*)(p_d + (size_t)c * nocc * npwx_d);
                ptr_bp[c]   = (const cuDoubleComplex*)(bp_d + (size_t)c * nocc * nkb);
                ptr_ps[c]   = (const cuDoubleComplex*)(ps_d + (size_t)c * nocc * nkb);
                ptr_Ap[c]   = (const cuDoubleComplex*)(Ap_d + (size_t)c * nocc * npwx_d);
                ptr_ovl[c]  = (const cuDoubleComplex*)(ovl_d + (size_t)c * nocc * nocc);
            }
            GpuBuf b_ptrs;
            const cuDoubleComplex** ptrs_d = (const cuDoubleComplex**)b_ptrs.ensure((size_t)7 * C * sizeof(void*));
            auto d_ptr_vkb  = ptrs_d + 0 * C;
            auto d_ptr_sevq = ptrs_d + 1 * C;
            auto d_ptr_p    = ptrs_d + 2 * C;
            auto d_ptr_bp   = ptrs_d + 3 * C;
            auto d_ptr_ps   = ptrs_d + 4 * C;
            auto d_ptr_Ap   = ptrs_d + 5 * C;
            auto d_ptr_ovl  = ptrs_d + 6 * C;
            CUDA_CHECK_VOID(cudaMemcpy(d_ptr_vkb,  ptr_vkb.data(),  (size_t)C * sizeof(void*), cudaMemcpyHostToDevice));
            CUDA_CHECK_VOID(cudaMemcpy(d_ptr_sevq, ptr_sevq.data(), (size_t)C * sizeof(void*), cudaMemcpyHostToDevice));
            CUDA_CHECK_VOID(cudaMemcpy(d_ptr_p,    ptr_p.data(),    (size_t)C * sizeof(void*), cudaMemcpyHostToDevice));
            CUDA_CHECK_VOID(cudaMemcpy(d_ptr_bp,   ptr_bp.data(),   (size_t)C * sizeof(void*), cudaMemcpyHostToDevice));
            CUDA_CHECK_VOID(cudaMemcpy(d_ptr_ps,   ptr_ps.data(),   (size_t)C * sizeof(void*), cudaMemcpyHostToDevice));
            CUDA_CHECK_VOID(cudaMemcpy(d_ptr_Ap,   ptr_Ap.data(),   (size_t)C * sizeof(void*), cudaMemcpyHostToDevice));
            CUDA_CHECK_VOID(cudaMemcpy(d_ptr_ovl,  ptr_ovl.data(),  (size_t)C * sizeof(void*), cudaMemcpyHostToDevice));

            // Apply A = H(ikq) - e(ikk) S(ikq) + alpha_pv * S|evq><evq|S to p_d -> Ap_d
            auto apply_A = [&]() {
                // Chunk FFT if C * nocc * nnr_s is large
                int max_wfc_fft = std::max(nocc, (int)((256ULL * 1024ULL * 1024ULL) / ((size_t)nnr_s * sizeof(double2))));
                int c_chunk = std::max(1, max_wfc_fft / nocc);
                double2* fft_w = (double2*)d_fft_buf.ensure((size_t)std::min(C, c_chunk) * nocc * nnr_s * sizeof(double2));
                for (int c0 = 0; c0 < C; c0 += c_chunk) {
                    int cc = std::min(c_chunk, C - c0);
                    CUDA_CHECK_VOID(cudaMemset(fft_w, 0, (size_t)cc * nocc * nnr_s * sizeof(double2)));
                    k_dfpt_scatter_wfc<<<(int)(((long long)cc * nocc * npwx_d + 255) / 256), 256>>>(
                        cc, nocc, npwx_d, nnr_s, item_ikq_d + c0, df_ngk, df_igk_idx3d,
                        p_d + (size_t)c0 * nocc * npwx_d, fft_w);
                    cufftHandle pf = get_plan3d(nr1s, nr2s, nr3s, cc * nocc);
                    CUFFT_CHECK_VOID(cufftExecZ2Z(pf, (cufftDoubleComplex*)fft_w, (cufftDoubleComplex*)fft_w, CUFFT_INVERSE));
                    k_dfpt_apply_vrs_real<<<(int)(((long long)cc * nocc * nnr_s + 255) / 256), 256>>>(cc * nocc, nnr_s, df_vrs, fft_w);
                    CUFFT_CHECK_VOID(cufftExecZ2Z(pf, (cufftDoubleComplex*)fft_w, (cufftDoubleComplex*)fft_w, CUFFT_FORWARD));
                    k_dfpt_gather_kin_loc<<<(int)(((long long)cc * nocc * npwx_d + 255) / 256), 256>>>(
                        cc, nocc, nbnd, npwx_d, nnr_s, inv_Ns, item_ikk_d + c0, item_ikq_d + c0,
                        df_ngk, df_igk_idx3d, df_g2kin, df_et_all,
                        p_d + (size_t)c0 * nocc * npwx_d, fft_w, Ap_d + (size_t)c0 * nocc * npwx_d);
                }
                if (nkb > 0) {
                    CUBLAS_CHECK_VOID(cublasZgemmBatched(
                        cublas, CUBLAS_OP_C, CUBLAS_OP_N, nkb, nocc, npwx_d,
                        &one_z, d_ptr_vkb, npwx_d, d_ptr_p, npwx_d,
                        &zero_z, (cuDoubleComplex**)d_ptr_bp, nkb, C));
                    k_dfpt_apply_deff_cg<<<(int)(((long long)C * nocc * nkb + 255) / 256), 256>>>(
                        C, nocc, nbnd, nkb, nat, nhm, okvan, item_ikk_d,
                        df_ityp, df_nh, df_ofs, df_deeq, df_qq_nt, df_et_all, bp_d, ps_d);
                    CUBLAS_CHECK_VOID(cublasZgemmBatched(
                        cublas, CUBLAS_OP_N, CUBLAS_OP_N, npwx_d, nocc, nkb,
                        &one_z, d_ptr_vkb, npwx_d, d_ptr_ps, nkb,
                        &one_z, (cuDoubleComplex**)d_ptr_Ap, npwx_d, C));
                }
                // + alpha_pv * S|evq_occ> (<S evq_occ | p>)
                double2 apv_z = make_double2(alpha_pv, 0.0);
                CUBLAS_CHECK_VOID(cublasZgemmBatched(
                    cublas, CUBLAS_OP_C, CUBLAS_OP_N, nocc, nocc, npwx_d,
                    &one_z, d_ptr_sevq, npwx_d, d_ptr_p, npwx_d,
                    &zero_z, (cuDoubleComplex**)d_ptr_ovl, nocc, C));
                CUBLAS_CHECK_VOID(cublasZgemmBatched(
                    cublas, CUBLAS_OP_N, CUBLAS_OP_N, npwx_d, nocc, nocc,
                    &apv_z, d_ptr_sevq, npwx_d, d_ptr_ovl, nocc,
                    &one_z, (cuDoubleComplex**)d_ptr_Ap, npwx_d, C));
                // Ensure padded entries stay zero
                k_dfpt_mask_scale<<<(int)((total_wfc + 255) / 256), 256>>>(C, nocc, npwx_d, 1.0, item_ikq_d, df_ngk, Ap_d);
            };

            if (warm_start) {
                CUDA_CHECK_VOID(cudaMemcpy(p_d, x_d, (size_t)total_wfc * sizeof(double2), cudaMemcpyDeviceToDevice));
                apply_A();
                k_dfpt_zsub<<<(int)((total_wfc + 255) / 256), 256>>>(total_wfc, rhs_d, Ap_d, r_d);
            } else {
                CUDA_CHECK_VOID(cudaMemset(x_d, 0, (size_t)total_wfc * sizeof(double2)));
                CUDA_CHECK_VOID(cudaMemcpy(r_d, rhs_d, (size_t)total_wfc * sizeof(double2), cudaMemcpyDeviceToDevice));
            }
            CUDA_CHECK_VOID(cudaMemset(conv_d, 0, (size_t)C * nocc * sizeof(int)));

            int* n_unconv_d = (int*)d_tot_unconv.ensure(sizeof(int));
            double thr2 = thresh * thresh;

            for (int it = 0; it < max_cg_iter; ++it) {
                CUDA_CHECK_VOID(cudaMemset(n_unconv_d, 0, sizeof(int)));
                k_dfpt_cg_precond_dot<<<C * nocc, 256>>>(
                    C, nocc, nbnd, npwx_d, thr2, item_ikk_d, item_ikq_d, df_ngk, df_g2kin, df_et_all,
                    conv_d, n_unconv_d, r_d, z_d, rz_d, r2_d);
                if (it == 0 || (it & 3) == 3 || it == max_cg_iter - 1) {
                    int n_unconv = 0;
                    CUDA_CHECK_VOID(cudaMemcpy(&n_unconv, n_unconv_d, sizeof(int), cudaMemcpyDeviceToHost));
                    if (n_unconv == 0) break;
                }

                k_dfpt_cg_update_p<<<(int)((total_wfc + 255) / 256), 256>>>(
                    C, nocc, npwx_d, (it == 0) ? 1 : 0, item_ikq_d, df_ngk, conv_d, rz_d, rzp_d, z_d, p_d);
                apply_A();
                k_dfpt_cg_dot_pAp<<<C * nocc, 256>>>(C, nocc, npwx_d, item_ikq_d, df_ngk, conv_d, p_d, Ap_d, pAp_d);
                k_dfpt_cg_step<<<(int)((total_wfc + 255) / 256), 256>>>(
                    C, nocc, npwx_d, item_ikq_d, df_ngk, conv_d, rz_d, pAp_d, p_d, Ap_d, x_d, r_d);
                CUDA_CHECK_VOID(cudaMemcpy(rzp_d, rz_d, (size_t)C * nocc * sizeof(double), cudaMemcpyDeviceToDevice));
            }
        };

        // Helper: Apply -P_c^+ = -(I - S|evq_occ><evq_occ|) (or +P_c^+ if sign=+1) to vec_d[C, nocc, npwx_d]
        GpuBuf b_pc_ovl;
        auto apply_pc_plus = [&](int C, const int* item_ikq_d, const std::vector<int>& item_ikq_h,
                                 double2* vec_d, double final_sign) {
            double2* ovl_d = (double2*)b_pc_ovl.ensure((size_t)C * nocc * nocc * sizeof(double2));
            std::vector<const cuDoubleComplex*> ptr_evq(C), ptr_sevq(C), ptr_v(C), ptr_ovl(C);
            for (int c = 0; c < C; ++c) {
                int ikq = item_ikq_h[c];
                ptr_evq[c]  = (const cuDoubleComplex*)(df_evc_all + (size_t)ikq * nbnd * npwx_d);
                ptr_sevq[c] = (const cuDoubleComplex*)(df_s_evq_all + (size_t)ikq * nocc * npwx_d);
                ptr_v[c]    = (const cuDoubleComplex*)(vec_d + (size_t)c * nocc * npwx_d);
                ptr_ovl[c]  = (const cuDoubleComplex*)(ovl_d + (size_t)c * nocc * nocc);
            }
            GpuBuf bp;
            const cuDoubleComplex** pd = (const cuDoubleComplex**)bp.ensure((size_t)4 * C * sizeof(void*));
            CUDA_CHECK_VOID(cudaMemcpy(pd + 0 * C, ptr_evq.data(),  (size_t)C * sizeof(void*), cudaMemcpyHostToDevice));
            CUDA_CHECK_VOID(cudaMemcpy(pd + 1 * C, ptr_sevq.data(), (size_t)C * sizeof(void*), cudaMemcpyHostToDevice));
            CUDA_CHECK_VOID(cudaMemcpy(pd + 2 * C, ptr_v.data(),    (size_t)C * sizeof(void*), cudaMemcpyHostToDevice));
            CUDA_CHECK_VOID(cudaMemcpy(pd + 3 * C, ptr_ovl.data(),  (size_t)C * sizeof(void*), cudaMemcpyHostToDevice));
            CUBLAS_CHECK_VOID(cublasZgemmBatched(
                cublas, CUBLAS_OP_C, CUBLAS_OP_N, nocc, nocc, npwx_d,
                &one_z, pd + 0 * C, npwx_d, pd + 2 * C, npwx_d,
                &zero_z, (cuDoubleComplex**)(pd + 3 * C), nocc, C));
            CUBLAS_CHECK_VOID(cublasZgemmBatched(
                cublas, CUBLAS_OP_N, CUBLAS_OP_N, npwx_d, nocc, nocc,
                &neg_one_z, pd + 1 * C, npwx_d, pd + 3 * C, nocc,
                &one_z, (cuDoubleComplex**)(pd + 2 * C), npwx_d, C));
            k_dfpt_mask_scale<<<(int)(((long long)C * nocc * npwx_d + 255) / 256), 256>>>(
                C, nocc, npwx_d, final_sign, item_ikq_d, df_ngk, vec_d);
        };

        // Helper: Batched dv_of_drho(drho_p[M, nnr], drho_tot[M, nnr], mode_iq[M]) -> dv_out[M, nnr]
        // Exact port of QE LR_Modules/dv_of_drho.f90 + dgradcorr.f90 (with ngm G-space filtering!)
        GpuBuf b_dv_drhog, b_dv_dtotg, b_dv_vh, b_dv_grad, b_dv_dv1;
        auto batched_dv_of_drho = [&](
            int M, const int* mode_iq_d, const double2* drho_p_d, const double2* drho_tot_d,
            int do_hartree, double2* dv_out_d
        ) {
            double2* drho_g_d = (double2*)b_dv_drhog.ensure((size_t)M * ngm * sizeof(double2));
            double2* dtot_g_d = (double2*)b_dv_dtotg.ensure((size_t)M * ngm * sizeof(double2));
            double2* vh_d     = (double2*)b_dv_vh.ensure((size_t)M * nnr * sizeof(double2));
            double2* dv1_d    = (double2*)b_dv_dv1.ensure((size_t)M * nnr * sizeof(double2));
            double2* grad_d   = has_gga ? (double2*)b_dv_grad.ensure((size_t)M * 3 * nnr * sizeof(double2)) : nullptr;

            cufftHandle pm_d = get_plan3d(nr1, nr2, nr3, M);
            // Forward FFT drho_p -> drho_g (needed for Hartree and/or GGA)
            if (do_hartree || has_gga) {
                CUDA_CHECK_VOID(cudaMemcpy(vh_d, drho_p_d, (size_t)M * nnr * sizeof(double2), cudaMemcpyDeviceToDevice));
                CUFFT_CHECK_VOID(cufftExecZ2Z(pm_d, (cufftDoubleComplex*)vh_d, (cufftDoubleComplex*)vh_d, CUFFT_FORWARD));
                k_dfpt_extract_g<<<(int)(((long long)M * ngm + 255) / 256), 256>>>(M, ngm, nnr, inv_Np, df_g_idx3d, vh_d, drho_g_d);
            }
            if (has_gga) {
                if (drho_tot_d != drho_p_d) {
                    CUDA_CHECK_VOID(cudaMemcpy(dv1_d, drho_tot_d, (size_t)M * nnr * sizeof(double2), cudaMemcpyDeviceToDevice));
                    CUFFT_CHECK_VOID(cufftExecZ2Z(pm_d, (cufftDoubleComplex*)dv1_d, (cufftDoubleComplex*)dv1_d, CUFFT_FORWARD));
                    k_dfpt_extract_g<<<(int)(((long long)M * ngm + 255) / 256), 256>>>(M, ngm, nnr, inv_Np, df_g_idx3d, dv1_d, dtot_g_d);
                } else {
                    dtot_g_d = drho_g_d;
                }
                CUDA_CHECK_VOID(cudaMemset(grad_d, 0, (size_t)M * 3 * nnr * sizeof(double2)));
                k_dfpt_hartree_and_grad_g<<<(int)(((long long)M * ngm + 255) / 256), 256>>>(
                    M, ngm, nnr, 1, 0, tpiba, tpiba2, mode_iq_d, df_q_all, df_g, df_g_idx3d,
                    drho_g_d, dtot_g_d, vh_d, grad_d);
                cufftHandle pm3_d = get_plan3d(nr1, nr2, nr3, M * 3);
                CUFFT_CHECK_VOID(cufftExecZ2Z(pm3_d, (cufftDoubleComplex*)grad_d, (cufftDoubleComplex*)grad_d, CUFFT_INVERSE));
            }
            // Exact QE dmuxc + dgradcorr!
            k_dfpt_apply_dxc<<<(int)(((long long)M * nnr + 255) / 256), 256>>>(
                M, nnr, has_gga, df_grho0, df_dmuxc, df_dvxc_rr, df_dvxc_sr, df_dvxc_ss, df_dvxc_s,
                drho_tot_d, grad_d, dv1_d, grad_d);

            // Transform dv1 (and dh if GGA) to G-space, assemble ngm-filtered dv1 - div + vh, then ONE IFFT!
            CUFFT_CHECK_VOID(cufftExecZ2Z(pm_d, (cufftDoubleComplex*)dv1_d, (cufftDoubleComplex*)dv1_d, CUFFT_FORWARD));
            if (has_gga) {
                cufftHandle pm3_d = get_plan3d(nr1, nr2, nr3, M * 3);
                CUFFT_CHECK_VOID(cufftExecZ2Z(pm3_d, (cufftDoubleComplex*)grad_d, (cufftDoubleComplex*)grad_d, CUFFT_FORWARD));
            }
            CUDA_CHECK_VOID(cudaMemset(dv_out_d, 0, (size_t)M * nnr * sizeof(double2)));
            k_dfpt_assemble_dv_g<<<(int)(((long long)M * ngm + 255) / 256), 256>>>(
                M, ngm, nnr, has_gga, do_hartree, tpiba, tpiba2, inv_Np,
                mode_iq_d, df_q_all, df_g, df_g_idx3d, drho_g_d, dv1_d, grad_d, dv_out_d);
            CUFFT_CHECK_VOID(cufftExecZ2Z(pm_d, (cufftDoubleComplex*)dv_out_d, (cufftDoubleComplex*)dv_out_d, CUFFT_INVERSE));
        };

        // ====================================================================
        // STEP 3: Precompute per-q static tables (vlocq, drc, qgmq, int1/2/4/5)
        // ====================================================================
        GpuBuf b_vlocq, b_drc, b_qgmq, b_int1, b_int4, b_int2, b_int5;
        double* df_vlocq  = (double*)b_vlocq.ensure((size_t)n_q * nsp * ngm * sizeof(double));
        double* df_drc    = nlcc_any ? (double*)b_drc.ensure((size_t)n_q * nsp * ngm * sizeof(double)) : nullptr;
        double2* df_qgmq  = okvan ? (double2*)b_qgmq.ensure((size_t)n_q * nsp * nh_tri * ngm * sizeof(double2)) : nullptr;
        double2* df_int1  = okvan ? (double2*)b_int1.ensure((size_t)nat * 3 * nhm * nhm * sizeof(double2)) : nullptr;
        double2* df_int4  = okvan ? (double2*)b_int4.ensure((size_t)nat * 9 * nh_tri * sizeof(double2)) : nullptr;
        double2* df_int2  = okvan ? (double2*)b_int2.ensure((size_t)n_q * nat * nat * 3 * nhm * nhm * sizeof(double2)) : nullptr;
        double2* df_int5  = okvan ? (double2*)b_int5.ensure((size_t)n_q * nat * nat * 9 * nh_tri * sizeof(double2)) : nullptr;

        k_dfpt_build_q_tables<<<(int)(((long long)n_q * ngm + 255) / 256), 256>>>(
            n_q, ngm, nsp, nhm, nh_tri, okvan, nlcc_any,
            tmpl.nqx_vloc, tmpl.nqx_rhc, tmpl.lmaxq, tmpl.nlx, tmpl.mx_lpl, tmpl.ap_n1, tmpl.nqxq, tmpl.nb_tri,
            tmpl.dfpt_dq, omega, tpiba, tpiba2, df_q_all, df_g, df_zv, df_nlcc, df_tvanp, df_nh,
            df_tvloc, df_trhc, df_indv, df_nhtolm, df_lpx, df_lpl, df_ap, df_qrad,
            df_vlocq, df_drc, df_qgmq);

        if (okvan) {
            CUDA_CHECK(cudaMemset(df_int1, 0, (size_t)nat * 3 * nhm * nhm * sizeof(double2)));
            CUDA_CHECK(cudaMemset(df_int4, 0, (size_t)nat * 9 * nh_tri * sizeof(double2)));
            CUDA_CHECK(cudaMemset(df_int2, 0, (size_t)n_q * nat * nat * 3 * nhm * nhm * sizeof(double2)));
            CUDA_CHECK(cudaMemset(df_int5, 0, (size_t)n_q * nat * nat * 9 * nh_tri * sizeof(double2)));
            k_dfpt_dvanqq_int14<<<nat * nh_tri, 256>>>(
                ngm, nat, nsp, nhm, nh_tri, omega, tpiba, tpiba2,
                df_ityp, df_tvanp, df_nh, df_tau, df_g, df_veff_g, df_qgm0, df_int1, df_int4);
            k_dfpt_dvanqq_int25<<<n_q * nat * nat * nh_tri, 256>>>(
                n_q, ngm, nat, nsp, nhm, nh_tri, omega, tpiba, tpiba2,
                df_ityp, df_tvanp, df_nh, df_tau, df_q_all, df_g, df_vlocq, df_qgmq, df_int2, df_int5);
        }

        // ====================================================================
        // STEP 4: Batched Macroscopic Dielectric Tensor (epsil = .true. at Gamma)
        // ====================================================================
        memset(out_eps_inf, 0, (size_t)n_q * 9 * sizeof(double));
        int any_epsil = 0, gamma_iq = -1;
        for (int iq = 0; iq < n_q; ++iq) {
            if (do_epsil && do_epsil[iq] && q_kq_ofs[iq] == 0) { any_epsil = 1; gamma_iq = iq; break; }
        }
        if (any_epsil) {
            const int Ce = 3 * Nk;
            std::vector<int> e_ik_h(Ce), e_iq_h(3, gamma_iq), e_kq_ofs_h(3, 0);
            for (int ip = 0; ip < 3; ++ip)
                for (int ik = 0; ik < Nk; ++ik) e_ik_h[ip * Nk + ik] = ik;
            GpuBuf b_e_ik, b_e_iq, b_e_kqofs, b_e_work, b_e_bec2, b_e_ps1, b_e_ps2, b_e_rhs, b_e_xpsi, b_e_bar, b_e_dpsi;
            int* e_ik_d    = (int*)b_e_ik.ensure((size_t)Ce * sizeof(int));
            int* e_iq_d    = (int*)b_e_iq.ensure(3 * sizeof(int));
            int* e_kqofs_d = (int*)b_e_kqofs.ensure(3 * sizeof(int));
            CUDA_CHECK(cudaMemcpy(e_ik_d, e_ik_h.data(), (size_t)Ce * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(e_iq_d, e_iq_h.data(), 3 * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(e_kqofs_d, e_kq_ofs_h.data(), 3 * sizeof(int), cudaMemcpyHostToDevice));

            double2* e_rhs_d  = (double2*)b_e_rhs.ensure((size_t)Ce * nocc * npwx_d * sizeof(double2));
            double2* e_xpsi_d = (double2*)b_e_xpsi.ensure((size_t)Ce * nocc * npwx_d * sizeof(double2));
            double2* e_bar_d  = (double2*)b_e_bar.ensure((size_t)Ce * nocc * npwx_d * sizeof(double2));
            double2* e_dpsi_d = (double2*)b_e_dpsi.ensure((size_t)Ce * nocc * npwx_d * sizeof(double2));
            double2* e_bec2_d = (double2*)b_e_bec2.ensure((size_t)Ce * nocc * std::max(1, nkb) * sizeof(double2));

            // 4a. [H - eS, r_ipol] |evc> across ALL 3 * Nk simultaneously!
            k_dfpt_commutator_kin<<<(int)(((long long)Ce * nocc * npwx_d + 255) / 256), 256>>>(
                Nk, nocc, nbnd, npwx_d, tpiba, df_xk, df_ngk, df_igk, df_g, df_evc_all, e_rhs_d);
            if (nkb > 0) {
                double2* e_work_d = (double2*)b_e_work.ensure((size_t)Ce * nkb * npwx_d * sizeof(double2));
                double2* e_ps1_d  = (double2*)b_e_ps1.ensure((size_t)Ce * nocc * nkb * sizeof(double2));
                double2* e_ps2_d  = (double2*)b_e_ps2.ensure((size_t)Ce * nocc * nkb * sizeof(double2));
                k_dfpt_build_commutator_work<<<(int)(((long long)Ce * npwx_d + 255) / 256), 256>>>(
                    Nk, npwx_d, nkb, nat, nsp, nhm, tmpl.lmaxkb, tmpl.dfpt_nbetam, tmpl.nqx_beta,
                    tmpl.dfpt_dq, omega, tpiba, df_xk, df_ngk, df_igk, df_g, df_tau,
                    df_ityp, df_nh, df_ofs, df_indv, df_nhtol, df_nhtolm, df_tbeta, e_work_d);
                for (int ip = 0; ip < 3; ++ip) {
                    CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
                        cublas, CUBLAS_OP_C, CUBLAS_OP_N, nkb, nocc, npwx_d,
                        &one_z, (const cuDoubleComplex*)(e_work_d + (size_t)ip * Nk * nkb * npwx_d), npwx_d, (long long)nkb * npwx_d,
                        (const cuDoubleComplex*)df_evc_all, npwx_d, (long long)nbnd * npwx_d,
                        &zero_z, (cuDoubleComplex*)(e_bec2_d + (size_t)ip * Nk * nocc * nkb), nkb, (long long)nocc * nkb, Nk));
                }
                k_dfpt_commutator_nl_ps<<<(int)(((long long)Ce * nocc * nkb + 255) / 256), 256>>>(
                    Nk, nocc, nbnd, nkb, nat, nhm, okvan, df_ityp, df_nh, df_ofs,
                    df_deeq, df_qq_nt, df_et_all, df_becq_all, e_bec2_d, e_ps1_d, e_ps2_d);
                for (int ip = 0; ip < 3; ++ip) {
                    CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
                        cublas, CUBLAS_OP_N, CUBLAS_OP_N, npwx_d, nocc, nkb,
                        &one_z, (const cuDoubleComplex*)df_vkb_all, npwx_d, (long long)nkb * npwx_d,
                        (const cuDoubleComplex*)(e_ps1_d + (size_t)ip * Nk * nocc * nkb), nkb, (long long)nocc * nkb,
                        &one_z, (cuDoubleComplex*)(e_rhs_d + (size_t)ip * Nk * nocc * npwx_d), npwx_d, (long long)nocc * npwx_d, Nk));
                    CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
                        cublas, CUBLAS_OP_N, CUBLAS_OP_N, npwx_d, nocc, nkb,
                        &one_z, (const cuDoubleComplex*)(e_work_d + (size_t)ip * Nk * nkb * npwx_d), npwx_d, (long long)nkb * npwx_d,
                        (const cuDoubleComplex*)(e_ps2_d + (size_t)ip * Nk * nocc * nkb), nkb, (long long)nocc * nkb,
                        &one_z, (cuDoubleComplex*)(e_rhs_d + (size_t)ip * Nk * nocc * npwx_d), npwx_d, (long long)nocc * npwx_d, Nk));
                }
            }
            // Apply +P_c^+ and solve (H - eS + alpha_pv P_v) |x_psi> = P_c^+ [H - eS, r_ipol] |evc>
            apply_pc_plus(Ce, e_ik_d, e_ik_h, e_rhs_d, +1.0);
            batched_sternheimer_pcg(Ce, e_ik_d, e_ik_d, e_ik_h, e_rhs_d, e_xpsi_d, 1.0e-12, 120);

            // Build |bar_psi> = S |x_psi> + adddvepsi_us (if USPP) else |x_psi>
            CUDA_CHECK(cudaMemcpy(e_bar_d, e_xpsi_d, (size_t)Ce * nocc * npwx_d * sizeof(double2), cudaMemcpyDeviceToDevice));
            if (okvan && nkb > 0) {
                double2* bp_x = (double2*)b_e_ps1.ensure((size_t)Ce * nocc * nkb * sizeof(double2));
                double2* ps_x = (double2*)b_e_ps2.ensure((size_t)Ce * nocc * nkb * sizeof(double2));
                for (int ip = 0; ip < 3; ++ip) {
                    CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
                        cublas, CUBLAS_OP_C, CUBLAS_OP_N, nkb, nocc, npwx_d,
                        &one_z, (const cuDoubleComplex*)df_vkb_all, npwx_d, (long long)nkb * npwx_d,
                        (const cuDoubleComplex*)(e_xpsi_d + (size_t)ip * Nk * nocc * npwx_d), npwx_d, (long long)nocc * npwx_d,
                        &zero_z, (cuDoubleComplex*)(bp_x + (size_t)ip * Nk * nocc * nkb), nkb, (long long)nocc * nkb, Nk));
                }
                k_batched_apply_qq<<<(int)(((long long)Ce * nocc * nkb + 255) / 256), 256>>>(
                    Ce, nocc, nkb, nhm, nat, 1, 0, df_ityp, df_tvanp, df_nh, df_ofs, df_qq_nt, nullptr, bp_x, ps_x);
                for (int ip = 0; ip < 3; ++ip) {
                    CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
                        cublas, CUBLAS_OP_N, CUBLAS_OP_N, npwx_d, nocc, nkb,
                        &one_z, (const cuDoubleComplex*)df_vkb_all, npwx_d, (long long)nkb * npwx_d,
                        (const cuDoubleComplex*)(ps_x + (size_t)ip * Nk * nocc * nkb), nkb, (long long)nocc * nkb,
                        &one_z, (cuDoubleComplex*)(e_bar_d + (size_t)ip * Nk * nocc * npwx_d), npwx_d, (long long)nocc * npwx_d, Nk));
                }
                k_dfpt_adddvepsi_us_ps<<<(int)(((long long)Ce * nocc * nkb + 255) / 256), 256>>>(
                    Nk, nocc, nbnd, nkb, nat, nhm, df_ityp, df_tvanp, df_nh, df_ofs,
                    df_qq_nt, df_dpqq, df_becq_all, e_bec2_d, ps_x);
                for (int ip = 0; ip < 3; ++ip) {
                    CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
                        cublas, CUBLAS_OP_N, CUBLAS_OP_N, npwx_d, nocc, nkb,
                        &one_z, (const cuDoubleComplex*)df_vkb_all, npwx_d, (long long)nkb * npwx_d,
                        (const cuDoubleComplex*)(ps_x + (size_t)ip * Nk * nocc * nkb), nkb, (long long)nocc * nkb,
                        &one_z, (cuDoubleComplex*)(e_bar_d + (size_t)ip * Nk * nocc * npwx_d), npwx_d, (long long)nocc * npwx_d, Nk));
                }
            }

            // 4b. Self-consistent E-field Sternheimer loop across ALL 3 polarizations!
            GpuBuf b_e_dv_p, b_e_dv_out, b_e_dv_s, b_e_drho_s, b_e_drho_p, b_e_dbec, b_e_int3;
            double2* e_dv_p_d   = (double2*)b_e_dv_p.ensure((size_t)3 * nnr * sizeof(double2));
            double2* e_dv_out_d = (double2*)b_e_dv_out.ensure((size_t)3 * nnr * sizeof(double2));
            double2* e_dv_s_d   = (double2*)b_e_dv_s.ensure((size_t)3 * nnr_s * sizeof(double2));
            double2* e_drho_s_d = (double2*)b_e_drho_s.ensure((size_t)3 * nnr_s * sizeof(double2));
            double2* e_drho_p_d = (double2*)b_e_drho_p.ensure((size_t)3 * nnr * sizeof(double2));
            double2* e_dbec_d   = okvan ? (double2*)b_e_dbec.ensure((size_t)3 * nat * nh_tri * sizeof(double2)) : nullptr;
            double2* e_int3_d   = okvan ? (double2*)b_e_int3.ensure((size_t)3 * nat * nhm * nhm * sizeof(double2)) : nullptr;
            CUDA_CHECK(cudaMemset(e_dv_p_d, 0, (size_t)3 * nnr * sizeof(double2)));
            CUDA_CHECK(cudaMemset(e_dv_s_d, 0, (size_t)3 * nnr_s * sizeof(double2)));

            DFPTBroydenState e_broy;
            e_broy.init(3, nnr, 0.7);
            std::vector<double2> e_dv_in_h((size_t)3 * nnr, make_double2(0.0, 0.0));
            std::vector<double2> e_dv_out_h((size_t)3 * nnr), e_drho_h((size_t)3 * nnr), e_drho_prev_h((size_t)3 * nnr, make_double2(0.0, 0.0));

            double e_dr2 = 1.0;
            for (int iter = 0; iter < 100; ++iter) {
                CUDA_CHECK(cudaMemcpy(e_rhs_d, e_bar_d, (size_t)Ce * nocc * npwx_d * sizeof(double2), cudaMemcpyDeviceToDevice));
                if (iter > 0) {
                    // Add dv_ind_s * evc
                    double2* fft_w = (double2*)d_fft_buf.ensure((size_t)Ce * nocc * nnr_s * sizeof(double2));
                    k_dfpt_mul_dv_evcr<<<(int)(((long long)Ce * nocc * nnr_s + 255) / 256), 256>>>(
                        3, Nk, nocc, nnr_s, e_dv_s_d, df_evc_r, fft_w);
                    cufftHandle pf = get_plan3d(nr1s, nr2s, nr3s, Ce * nocc);
                    CUFFT_CHECK_VOID(cufftExecZ2Z(pf, (cufftDoubleComplex*)fft_w, (cufftDoubleComplex*)fft_w, CUFFT_FORWARD));
                    k_dfpt_gather_add_kpq<<<(int)(((long long)Ce * nocc * npwx_d + 255) / 256), 256>>>(
                        3, Nk, nocc, npwx_d, nnr_s, inv_Ns, e_kqofs_d, df_ngk, df_igk_idx3d, fft_w, e_rhs_d);
                    // Add USPP int3 * becp1 * vkb
                    if (okvan && nkb > 0) {
                        double2* dvg_tmp = (double2*)b_dv_drhog.ensure((size_t)3 * ngm * sizeof(double2));
                        double2* dvf_tmp = (double2*)b_dv_vh.ensure((size_t)3 * nnr * sizeof(double2));
                        CUDA_CHECK(cudaMemcpy(dvf_tmp, e_dv_p_d, (size_t)3 * nnr * sizeof(double2), cudaMemcpyDeviceToDevice));
                        cufftHandle p3d = get_plan3d(nr1, nr2, nr3, 3);
                        CUFFT_CHECK_VOID(cufftExecZ2Z(p3d, (cufftDoubleComplex*)dvf_tmp, (cufftDoubleComplex*)dvf_tmp, CUFFT_FORWARD));
                        k_dfpt_extract_g<<<(int)(((long long)3 * ngm + 255) / 256), 256>>>(3, ngm, nnr, inv_Np, df_g_idx3d, dvf_tmp, dvg_tmp);
                        CUDA_CHECK(cudaMemset(e_int3_d, 0, (size_t)3 * nat * nhm * nhm * sizeof(double2)));
                        k_dfpt_newdq_int3<<<3 * nat * nh_tri, 256>>>(
                            3, ngm, nat, nsp, nhm, nh_tri, omega, e_iq_d, df_ityp, df_tvanp, df_nh,
                            df_tau, df_q_all, df_g, df_qgmq, dvg_tmp, e_int3_d);
                        double2* ps_i3 = (double2*)b_e_ps1.ensure((size_t)Ce * nocc * nkb * sizeof(double2));
                        k_dfpt_apply_int3<<<(int)(((long long)Ce * nocc * nkb + 255) / 256), 256>>>(
                            3, Nk, nocc, nbnd, nkb, nat, nhm, df_ityp, df_tvanp, df_nh, df_ofs, e_int3_d, df_becq_all, ps_i3);
                        for (int ip = 0; ip < 3; ++ip) {
                            CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
                                cublas, CUBLAS_OP_N, CUBLAS_OP_N, npwx_d, nocc, nkb,
                                &one_z, (const cuDoubleComplex*)df_vkb_all, npwx_d, (long long)nkb * npwx_d,
                                (const cuDoubleComplex*)(ps_i3 + (size_t)ip * Nk * nocc * nkb), nkb, (long long)nocc * nkb,
                                &one_z, (cuDoubleComplex*)(e_rhs_d + (size_t)ip * Nk * nocc * npwx_d), npwx_d, (long long)nocc * npwx_d, Nk));
                        }
                    }
                }
                apply_pc_plus(Ce, e_ik_d, e_ik_h, e_rhs_d, -1.0);
                double cg_thr = (iter == 0) ? 1.0e-3 : fmin(1.0e-5, fmax(1.0e-13, 1.0e-3 * sqrt(e_dr2)));
                batched_sternheimer_pcg(Ce, e_ik_d, e_ik_d, e_ik_h, e_rhs_d, e_dpsi_d, cg_thr, 120, iter >= 1);

                // Accumulate smooth drho_s[3, nnr_s]
                double2* dpsi_r = (double2*)d_fft_buf.ensure((size_t)Ce * nocc * nnr_s * sizeof(double2));
                CUDA_CHECK(cudaMemset(dpsi_r, 0, (size_t)Ce * nocc * nnr_s * sizeof(double2)));
                k_dfpt_scatter_wfc<<<(int)(((long long)Ce * nocc * npwx_d + 255) / 256), 256>>>(
                    Ce, nocc, npwx_d, nnr_s, e_ik_d, df_ngk, df_igk_idx3d, e_dpsi_d, dpsi_r);
                cufftHandle pf = get_plan3d(nr1s, nr2s, nr3s, Ce * nocc);
                CUFFT_CHECK_VOID(cufftExecZ2Z(pf, (cufftDoubleComplex*)dpsi_r, (cufftDoubleComplex*)dpsi_r, CUFFT_INVERSE));
                k_dfpt_accum_drhos<<<(int)(((long long)3 * nnr_s + 255) / 256), 256>>>(
                    3, Nk, nocc, nnr_s, omega, df_wk, df_evc_r, dpsi_r, e_drho_s_d);

                // Interpolate drho_s -> dense grid e_drho_p_d
                if (doublegrid) {
                    double2* ts = (double2*)b_dv_vh.ensure((size_t)3 * nnr_s * sizeof(double2));
                    CUDA_CHECK(cudaMemcpy(ts, e_drho_s_d, (size_t)3 * nnr_s * sizeof(double2), cudaMemcpyDeviceToDevice));
                    cufftHandle p3s = get_plan3d(nr1s, nr2s, nr3s, 3);
                    CUFFT_CHECK_VOID(cufftExecZ2Z(p3s, (cufftDoubleComplex*)ts, (cufftDoubleComplex*)ts, CUFFT_FORWARD));
                    CUDA_CHECK(cudaMemset(e_drho_p_d, 0, (size_t)3 * nnr * sizeof(double2)));
                    k_dfpt_interp_s2p_g<<<(int)(((long long)3 * ngms + 255) / 256), 256>>>(
                        3, ngms, nnr_s, nnr, inv_Ns, df_g_idx3d_s, df_g_idx3d, ts, e_drho_p_d);
                    cufftHandle p3d = get_plan3d(nr1, nr2, nr3, 3);
                    CUFFT_CHECK_VOID(cufftExecZ2Z(p3d, (cufftDoubleComplex*)e_drho_p_d, (cufftDoubleComplex*)e_drho_p_d, CUFFT_INVERSE));
                } else {
                    CUDA_CHECK(cudaMemcpy(e_drho_p_d, e_drho_s_d, (size_t)3 * nnr * sizeof(double2), cudaMemcpyDeviceToDevice));
                }
                // Add USPP augmentation density (lr_addusddens)
                if (okvan && nkb > 0) {
                    double2* dbecq_e = (double2*)b_e_ps1.ensure((size_t)Ce * nocc * nkb * sizeof(double2));
                    for (int ip = 0; ip < 3; ++ip) {
                        CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
                            cublas, CUBLAS_OP_C, CUBLAS_OP_N, nkb, nocc, npwx_d,
                            &one_z, (const cuDoubleComplex*)df_vkb_all, npwx_d, (long long)nkb * npwx_d,
                            (const cuDoubleComplex*)(e_dpsi_d + (size_t)ip * Nk * nocc * npwx_d), npwx_d, (long long)nocc * npwx_d,
                            &zero_z, (cuDoubleComplex*)(dbecq_e + (size_t)ip * Nk * nocc * nkb), nkb, (long long)nocc * nkb, Nk));
                    }
                    k_dfpt_addusdbec<<<(int)(((long long)3 * nat * nh_tri + 255) / 256), 256>>>(
                        3, Nk, nocc, nbnd, nkb, nat, nh_tri, df_wk, df_ityp, df_tvanp, df_nh, df_ofs,
                        df_becq_all, dbecq_e, e_dbec_d);
                    double2* aux_p = (double2*)b_dv_vh.ensure((size_t)3 * nnr * sizeof(double2));
                    CUDA_CHECK(cudaMemset(aux_p, 0, (size_t)3 * nnr * sizeof(double2)));
                    k_dfpt_addusddens_g<<<(int)(((long long)3 * ngm + 255) / 256), 256>>>(
                        3, ngm, nnr, nat, nsp, nh_tri, e_iq_d, df_ityp, df_tvanp, df_nh,
                        df_tau, df_q_all, df_g, df_g_idx3d, df_qgmq, e_dbec_d, aux_p);
                    cufftHandle p3d = get_plan3d(nr1, nr2, nr3, 3);
                    CUFFT_CHECK_VOID(cufftExecZ2Z(p3d, (cufftDoubleComplex*)aux_p, (cufftDoubleComplex*)aux_p, CUFFT_INVERSE));
                    k_dfpt_zadd<<<(int)(((long long)3 * nnr + 255) / 256), 256>>>((long long)3 * nnr, aux_p, e_drho_p_d);
                }

                // dv_of_drho (Hartree G!=0 + exact f_xc)
                batched_dv_of_drho(3, e_iq_d, e_drho_p_d, e_drho_p_d, 1, e_dv_out_d);
                CUDA_CHECK(cudaMemcpy(e_dv_out_h.data(), e_dv_out_d, (size_t)3 * nnr * sizeof(double2), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(e_drho_h.data(), e_drho_p_d, (size_t)3 * nnr * sizeof(double2), cudaMemcpyDeviceToHost));

                double max_dr2 = 0.0;
                for (int ip = 0; ip < 3; ++ip) {
                    double dv2 = 0.0;
                    for (int ir = 0; ir < nnr; ++ir) {
                        double dx = e_dv_out_h[(size_t)ip * nnr + ir].x - e_dv_in_h[(size_t)ip * nnr + ir].x;
                        double dy = e_dv_out_h[(size_t)ip * nnr + ir].y - e_dv_in_h[(size_t)ip * nnr + ir].y;
                        dv2 += dx * dx + dy * dy;
                    }
                    max_dr2 = fmax(max_dr2, dv2 * omega * inv_Np);
                }
                e_dr2 = max_dr2;
                if (dbg && (iter < 10 || iter % 10 == 0)) {
                    fprintf(stderr, "[DFPT DBG] epsil iter=%d e_dr2=%.3e\n", iter, e_dr2);
                }
                if (iter > 0 && e_dr2 < tr2_ph) break;

                for (int ip = 0; ip < 3; ++ip) {
                    e_broy.mix_mode(ip, iter, e_dv_in_h.data() + (size_t)ip * nnr, e_dv_out_h.data() + (size_t)ip * nnr);
                }
                CUDA_CHECK(cudaMemcpy(e_dv_p_d, e_dv_in_h.data(), (size_t)3 * nnr * sizeof(double2), cudaMemcpyHostToDevice));
                if (doublegrid) {
                    double2* tp = (double2*)b_dv_vh.ensure((size_t)3 * nnr * sizeof(double2));
                    CUDA_CHECK(cudaMemcpy(tp, e_dv_p_d, (size_t)3 * nnr * sizeof(double2), cudaMemcpyDeviceToDevice));
                    cufftHandle p3d = get_plan3d(nr1, nr2, nr3, 3);
                    CUFFT_CHECK_VOID(cufftExecZ2Z(p3d, (cufftDoubleComplex*)tp, (cufftDoubleComplex*)tp, CUFFT_FORWARD));
                    CUDA_CHECK(cudaMemset(e_dv_s_d, 0, (size_t)3 * nnr_s * sizeof(double2)));
                    k_dfpt_interp_p2s_g<<<(int)(((long long)3 * ngms + 255) / 256), 256>>>(
                        3, ngms, nnr, nnr_s, inv_Np, df_g_idx3d, df_g_idx3d_s, tp, e_dv_s_d);
                    cufftHandle p3s = get_plan3d(nr1s, nr2s, nr3s, 3);
                    CUFFT_CHECK_VOID(cufftExecZ2Z(p3s, (cufftDoubleComplex*)e_dv_s_d, (cufftDoubleComplex*)e_dv_s_d, CUFFT_INVERSE));
                } else {
                    CUDA_CHECK(cudaMemcpy(e_dv_s_d, e_dv_p_d, (size_t)3 * nnr_s * sizeof(double2), cudaMemcpyDeviceToDevice));
                }
            }

            // 4c. Assemble exact dielectric tensor eps_inf(a, b) = delta_ab - 4*(4*pi/omega)*sum_{k,v} wk * Re<bar_a | dpsi_b>
            std::vector<double2> bar_h((size_t)Ce * nocc * npwx_d), dpsi_e_h((size_t)Ce * nocc * npwx_d);
            CUDA_CHECK(cudaMemcpy(bar_h.data(), e_bar_d, bar_h.size() * sizeof(double2), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(dpsi_e_h.data(), e_dpsi_d, dpsi_e_h.size() * sizeof(double2), cudaMemcpyDeviceToHost));
            double eps_mat[9] = {};
            for (int a = 0; a < 3; ++a) {
                for (int b = 0; b < 3; ++b) {
                    double acc = (a == b) ? 1.0 : 0.0;
                    for (int ik = 0; ik < Nk; ++ik) {
                        double w = 4.0 * FPI * wk_base[ik] / omega;
                        int npw = ngk_h[ik];
                        for (int ib = 0; ib < nocc; ++ib) {
                            const double2* ba = bar_h.data() + (((size_t)a * Nk + ik) * nocc + ib) * npwx_d;
                            const double2* db = dpsi_e_h.data() + (((size_t)b * Nk + ik) * nocc + ib) * npwx_d;
                            double dot = 0.0;
                            for (int ig = 0; ig < npw; ++ig) dot += ba[ig].x * db[ig].x + ba[ig].y * db[ig].y;
                            acc -= w * dot;
                        }
                    }
                    eps_mat[a * 3 + b] = acc;
                }
            }
            // Write eps_inf for every requested Gamma q-point
            for (int iq = 0; iq < n_q; ++iq) {
                if (do_epsil && do_epsil[iq] && q_kq_ofs[iq] == 0) {
                    memcpy(out_eps_inf + (size_t)iq * 9, eps_mat, 9 * sizeof(double));
                }
            }
        }

        // ====================================================================
        // STEP 5: Batched Multi-q Phonon DFPT (ALL M_tot = n_q * 3 * nat modes!)
        // ====================================================================
        const int M_tot = n_q * nmodes;
        const int C_tot = M_tot * Nk;

        std::vector<int> mode_iq_h(M_tot), mode_kq_ofs_h(M_tot);
        std::vector<int> item_ikk_h(C_tot), item_ikq_h(C_tot);
        for (int p = 0; p < M_tot; ++p) {
            int iq = p / nmodes;
            mode_iq_h[p] = iq;
            mode_kq_ofs_h[p] = q_kq_ofs[iq];
            for (int ik = 0; ik < Nk; ++ik) {
                item_ikk_h[p * Nk + ik] = ik;
                item_ikq_h[p * Nk + ik] = q_kq_ofs[iq] + ik;
            }
        }
        GpuBuf b_mode_iq, b_mode_kq_ofs, b_item_ikk, b_item_ikq;
        int* df_mode_iq     = (int*)b_mode_iq.ensure((size_t)M_tot * sizeof(int));
        int* df_mode_kq_ofs = (int*)b_mode_kq_ofs.ensure((size_t)M_tot * sizeof(int));
        int* df_item_ikk    = (int*)b_item_ikk.ensure((size_t)C_tot * sizeof(int));
        int* df_item_ikq    = (int*)b_item_ikq.ensure((size_t)C_tot * sizeof(int));
        CUDA_CHECK(cudaMemcpy(df_mode_iq, mode_iq_h.data(), (size_t)M_tot * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(df_mode_kq_ofs, mode_kq_ofs_h.data(), (size_t)M_tot * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(df_item_ikk, item_ikk_h.data(), (size_t)C_tot * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(df_item_ikq, item_ikq_h.data(), (size_t)C_tot * sizeof(int), cudaMemcpyHostToDevice));

        // 5a. Precompute bare dvloc_r[M_tot, nnr_s] & drhoc_r[M_tot, nnr] via ONE batched IFFT!
        GpuBuf b_dvloc_r, b_drhoc_r;
        double2* df_dvloc_r = (double2*)b_dvloc_r.ensure((size_t)M_tot * nnr_s * sizeof(double2));
        double2* df_drhoc_r = nlcc_any ? (double2*)b_drhoc_r.ensure((size_t)M_tot * nnr * sizeof(double2)) : nullptr;
        {
            CUDA_CHECK(cudaMemset(df_dvloc_r, 0, (size_t)M_tot * nnr_s * sizeof(double2)));
            k_dfpt_dvloc_scatter<<<(int)(((long long)M_tot * ngms + 255) / 256), 256>>>(
                n_q, nat, nsp, ngms, nnr_s, tpiba, df_ityp, df_tau, df_q_all, df_g, df_g_idx3d_s, df_vlocq, ngm, df_dvloc_r);
            cufftHandle pm_s = get_plan3d(nr1s, nr2s, nr3s, M_tot);
            CUFFT_CHECK_VOID(cufftExecZ2Z(pm_s, (cufftDoubleComplex*)df_dvloc_r, (cufftDoubleComplex*)df_dvloc_r, CUFFT_INVERSE));
            if (nlcc_any) {
                CUDA_CHECK(cudaMemset(df_drhoc_r, 0, (size_t)M_tot * nnr * sizeof(double2)));
                k_dfpt_drhoc_scatter<<<(int)(((long long)M_tot * ngm + 255) / 256), 256>>>(
                    n_q, nat, nsp, ngm, nnr, tpiba, df_ityp, df_nlcc, df_tau, df_q_all, df_g, df_g_idx3d, df_drc, df_drhoc_r);
                cufftHandle pm_d = get_plan3d(nr1, nr2, nr3, M_tot);
                CUFFT_CHECK_VOID(cufftExecZ2Z(pm_d, (cufftDoubleComplex*)df_drhoc_r, (cufftDoubleComplex*)df_drhoc_r, CUFFT_INVERSE));
            }
        }

        // 5b. Build bare dvpsi_bare[M_tot, Nk, nocc, npwx_d] (local + nonlocal + USPP int1/int2)
        GpuBuf b_dvpsi_bare;
        double2* df_dvpsi_bare = (double2*)b_dvpsi_bare.ensure((size_t)C_tot * nocc * npwx_d * sizeof(double2));
        CUDA_CHECK(cudaMemset(df_dvpsi_bare, 0, (size_t)C_tot * nocc * npwx_d * sizeof(double2)));
        {
            // Local bare term: dvloc_r * evc_r -> FWFFT -> gather at igk(k+q) (chunked over modes to cap FFT mem!)
            int m_chunk = std::max(1, std::min(M_tot, (int)((256ULL * 1024ULL * 1024ULL) / ((size_t)Nk * nocc * nnr_s * sizeof(double2)))));
            double2* fft_w = (double2*)d_fft_buf.ensure((size_t)m_chunk * Nk * nocc * nnr_s * sizeof(double2));
            for (int m0 = 0; m0 < M_tot; m0 += m_chunk) {
                int mc = std::min(m_chunk, M_tot - m0);
                k_dfpt_mul_dv_evcr<<<(int)(((long long)mc * Nk * nocc * nnr_s + 255) / 256), 256>>>(
                    mc, Nk, nocc, nnr_s, df_dvloc_r + (size_t)m0 * nnr_s, df_evc_r, fft_w);
                cufftHandle pf = get_plan3d(nr1s, nr2s, nr3s, mc * Nk * nocc);
                CUFFT_CHECK_VOID(cufftExecZ2Z(pf, (cufftDoubleComplex*)fft_w, (cufftDoubleComplex*)fft_w, CUFFT_FORWARD));
                k_dfpt_gather_add_kpq<<<(int)(((long long)mc * Nk * nocc * npwx_d + 255) / 256), 256>>>(
                    mc, Nk, nocc, npwx_d, nnr_s, inv_Ns, df_mode_kq_ofs + m0, df_ngk, df_igk_idx3d,
                    fft_w, df_dvpsi_bare + (size_t)m0 * Nk * nocc * npwx_d);
            }
            // Nonlocal + USPP bare term: vkb(k+q) @ ps1 + ((k+q+G)_ipol * vkb(k+q)) @ ps2
            if (nkb > 0) {
                GpuBuf b_vkb_kg, b_ps1, b_ps2;
                double2* vkb_kg_d = (double2*)b_vkb_kg.ensure((size_t)3 * N_k_tot * nkb * npwx_d * sizeof(double2));
                double2* ps1_d    = (double2*)b_ps1.ensure((size_t)C_tot * nocc * nkb * sizeof(double2));
                double2* ps2_d    = (double2*)b_ps2.ensure((size_t)C_tot * nocc * nkb * sizeof(double2));
                k_dfpt_vkb_mul_kg<<<(int)(((long long)3 * N_k_tot * nkb * npwx_d + 255) / 256), 256>>>(
                    N_k_tot, nkb, npwx_d, df_xk, df_ngk, df_igk, df_g, df_vkb_all, vkb_kg_d);
                k_dfpt_dvqpsi_bare_ps<<<(int)(((long long)C_tot * nocc * nkb + 255) / 256), 256>>>(
                    n_q, nat, Nk, nocc, nbnd, nkb, nhm, okvan, tpiba, df_ityp, df_nh, df_ofs,
                    df_deeq, df_qq_nt, df_et_all, df_becq_all, df_alphap_base, df_int1, df_int2, ps1_d, ps2_d);
                std::vector<const cuDoubleComplex*> p_vkb(C_tot), p_vkbkg(C_tot), p_ps1(C_tot), p_ps2(C_tot), p_dst(C_tot);
                for (int c = 0; c < C_tot; ++c) {
                    int p = c / Nk;
                    int ipol = (p % nmodes) % 3;
                    int ikq = item_ikq_h[c];
                    p_vkb[c]   = (const cuDoubleComplex*)(df_vkb_all + (size_t)ikq * nkb * npwx_d);
                    p_vkbkg[c] = (const cuDoubleComplex*)(vkb_kg_d + ((size_t)ipol * N_k_tot + ikq) * nkb * npwx_d);
                    p_ps1[c]   = (const cuDoubleComplex*)(ps1_d + (size_t)c * nocc * nkb);
                    p_ps2[c]   = (const cuDoubleComplex*)(ps2_d + (size_t)c * nocc * nkb);
                    p_dst[c]   = (const cuDoubleComplex*)(df_dvpsi_bare + (size_t)c * nocc * npwx_d);
                }
                GpuBuf bp;
                const cuDoubleComplex** pd = (const cuDoubleComplex**)bp.ensure((size_t)5 * C_tot * sizeof(void*));
                CUDA_CHECK(cudaMemcpy(pd + 0 * C_tot, p_vkb.data(),   (size_t)C_tot * sizeof(void*), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(pd + 1 * C_tot, p_vkbkg.data(), (size_t)C_tot * sizeof(void*), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(pd + 2 * C_tot, p_ps1.data(),   (size_t)C_tot * sizeof(void*), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(pd + 3 * C_tot, p_ps2.data(),   (size_t)C_tot * sizeof(void*), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(pd + 4 * C_tot, p_dst.data(),   (size_t)C_tot * sizeof(void*), cudaMemcpyHostToDevice));
                CUBLAS_CHECK_VOID(cublasZgemmBatched(
                    cublas, CUBLAS_OP_N, CUBLAS_OP_N, npwx_d, nocc, nkb,
                    &one_z, pd + 0 * C_tot, npwx_d, pd + 2 * C_tot, nkb,
                    &one_z, (cuDoubleComplex**)(pd + 4 * C_tot), npwx_d, C_tot));
                CUBLAS_CHECK_VOID(cublasZgemmBatched(
                    cublas, CUBLAS_OP_N, CUBLAS_OP_N, npwx_d, nocc, nkb,
                    &one_z, pd + 1 * C_tot, npwx_d, pd + 3 * C_tot, nkb,
                    &one_z, (cuDoubleComplex**)(pd + 4 * C_tot), npwx_d, C_tot));
            }
        }

        // 5c. Precompute ground-state becsum[nat, nh_tri], alphasum[nat, 3, nh_tri],
        //     and USPP drhous_s[M_tot, nnr_s] + drho_us_tot[M_tot, nnr] (if okvan!)
        std::vector<double2> becq_all_h, alpq_all_h;
        if (nkb > 0) {
            becq_all_h.resize((size_t)N_k_tot * nbnd * nkb);
            alpq_all_h.resize((size_t)3 * N_k_tot * nbnd * nkb);
            CUDA_CHECK(cudaMemcpy(becq_all_h.data(), df_becq_all, becq_all_h.size() * sizeof(double2), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(alpq_all_h.data(), df_alpq_all, alpq_all_h.size() * sizeof(double2), cudaMemcpyDeviceToHost));
        }

        std::vector<double> becsum_h((size_t)nat * nh_tri, 0.0);
        std::vector<double> alphasum_h((size_t)nat * 3 * nh_tri, 0.0);
        GpuBuf b_becsum_df, b_alphasum_df, b_drhous_s, b_drho_us_tot;
        double* df_becsum     = okvan ? (double*)b_becsum_df.ensure((size_t)nat * nh_tri * sizeof(double)) : nullptr;
        double* df_alphasum   = okvan ? (double*)b_alphasum_df.ensure((size_t)nat * 3 * nh_tri * sizeof(double)) : nullptr;
        double2* df_drhous_s  = okvan ? (double2*)b_drhous_s.ensure((size_t)M_tot * nnr_s * sizeof(double2)) : nullptr;
        double2* df_drho_us_p = okvan ? (double2*)b_drho_us_tot.ensure((size_t)M_tot * nnr * sizeof(double2)) : nullptr;

        if (okvan && nkb > 0) {
            // Exact PHonon/PH/compute_becsum_ph.f90 & compute_alphasum.f90 on full-BZ base mesh!
            for (int ik = 0; ik < Nk; ++ik) {
                double w = wk_base[ik];
                for (int na = 0; na < nat; ++na) {
                    int nt = tmpl.ityp[na];
                    if (!tmpl.tvanp[nt]) continue;
                    int nh_a = tmpl.nh[nt], ofs = tmpl.ofsbeta[na];
                    int ijh = 0;
                    for (int ih = 0; ih < nh_a; ++ih) {
                        for (int jh = ih; jh < nh_a; ++jh) {
                            double fac = (ih == jh) ? 1.0 : 2.0;
                            for (int ib = 0; ib < nocc; ++ib) {
                                const double2* b1 = becq_all_h.data() + ((size_t)ik * nbnd + ib) * nkb + ofs;
                                becsum_h[(size_t)na * nh_tri + ijh] += fac * w * (b1[ih].x * b1[jh].x + b1[ih].y * b1[jh].y);
                                for (int ip = 0; ip < 3; ++ip) {
                                    const double2* a1 = alpq_all_h.data() + (((size_t)ip * N_k_tot + ik) * nbnd + ib) * nkb + ofs;
                                    double t = a1[ih].x * b1[jh].x + a1[ih].y * b1[jh].y;
                                    if (ih != jh) t += b1[ih].x * a1[jh].x + b1[ih].y * a1[jh].y;
                                    alphasum_h[((size_t)na * 3 + ip) * nh_tri + ijh] += 2.0 * w * t;
                                }
                            }
                            ++ijh;
                        }
                    }
                }
            }
            CUDA_CHECK(cudaMemcpy(df_becsum, becsum_h.data(), becsum_h.size() * sizeof(double), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(df_alphasum, alphasum_h.data(), alphasum_h.size() * sizeof(double), cudaMemcpyHostToDevice));

            // Compute drhous_s[M_tot, nnr_s] & dbecsum_orth[M_tot, nat, nh_tri]
            GpuBuf b_ps1_orth, b_dpsi_orth, b_dbec_orth, b_dbecq_orth;
            double2* ps1_orth_d  = (double2*)b_ps1_orth.ensure((size_t)C_tot * nocc * nbnd * sizeof(double2));
            double2* dpsi_orth_d = (double2*)b_dpsi_orth.ensure((size_t)C_tot * nocc * npwx_d * sizeof(double2));
            double2* dbecq_o_d   = (double2*)b_dbecq_orth.ensure((size_t)C_tot * nocc * nkb * sizeof(double2));
            double2* dbec_o_d    = (double2*)b_dbec_orth.ensure((size_t)M_tot * nat * nh_tri * sizeof(double2));

            k_dfpt_incdrhous_ps1<<<(int)(((long long)C_tot * nocc * nbnd + 255) / 256), 256>>>(
                n_q, nat, Nk, nocc, nbnd, nkb, nhm, df_ityp, df_tvanp, df_nh, df_ofs, df_qq_nt,
                df_q_kq_ofs, df_becq_all, df_alphap_base, df_becq_all, df_alpq_all, N_k_tot, ps1_orth_d);

            // dpsi_orth = evq @ ps1_orth, dbecq_orth = vkb(k+q)^H @ dpsi_orth
            std::vector<const cuDoubleComplex*> p_evq(C_tot), p_vkb(C_tot), p_ps1(C_tot), p_dpo(C_tot), p_dbq(C_tot);
            for (int c = 0; c < C_tot; ++c) {
                int ikq = item_ikq_h[c];
                p_evq[c] = (const cuDoubleComplex*)(df_evc_all + (size_t)ikq * nbnd * npwx_d);
                p_vkb[c] = (const cuDoubleComplex*)(df_vkb_all + (size_t)ikq * nkb * npwx_d);
                p_ps1[c] = (const cuDoubleComplex*)(ps1_orth_d + (size_t)c * nocc * nbnd);
                p_dpo[c] = (const cuDoubleComplex*)(dpsi_orth_d + (size_t)c * nocc * npwx_d);
                p_dbq[c] = (const cuDoubleComplex*)(dbecq_o_d + (size_t)c * nocc * nkb);
            }
            GpuBuf bp;
            const cuDoubleComplex** pd = (const cuDoubleComplex**)bp.ensure((size_t)5 * C_tot * sizeof(void*));
            CUDA_CHECK(cudaMemcpy(pd + 0 * C_tot, p_evq.data(), (size_t)C_tot * sizeof(void*), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(pd + 1 * C_tot, p_vkb.data(), (size_t)C_tot * sizeof(void*), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(pd + 2 * C_tot, p_ps1.data(), (size_t)C_tot * sizeof(void*), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(pd + 3 * C_tot, p_dpo.data(), (size_t)C_tot * sizeof(void*), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(pd + 4 * C_tot, p_dbq.data(), (size_t)C_tot * sizeof(void*), cudaMemcpyHostToDevice));
            CUBLAS_CHECK_VOID(cublasZgemmBatched(
                cublas, CUBLAS_OP_N, CUBLAS_OP_N, npwx_d, nocc, nbnd,
                &one_z, pd + 0 * C_tot, npwx_d, pd + 2 * C_tot, nbnd,
                &zero_z, (cuDoubleComplex**)(pd + 3 * C_tot), npwx_d, C_tot));
            CUBLAS_CHECK_VOID(cublasZgemmBatched(
                cublas, CUBLAS_OP_C, CUBLAS_OP_N, nkb, nocc, npwx_d,
                &one_z, pd + 1 * C_tot, npwx_d, pd + 3 * C_tot, npwx_d,
                &zero_z, (cuDoubleComplex**)(pd + 4 * C_tot), nkb, C_tot));

            k_dfpt_addusdbec<<<(int)(((long long)M_tot * nat * nh_tri + 255) / 256), 256>>>(
                M_tot, Nk, nocc, nbnd, nkb, nat, nh_tri, df_wk, df_ityp, df_tvanp, df_nh, df_ofs,
                df_becq_all, dbecq_o_d, dbec_o_d);

            // FFT dpsi_orth -> drhous_s[M_tot, nnr_s] (chunked over modes)
            int m_chunk = std::max(1, std::min(M_tot, (int)((256ULL * 1024ULL * 1024ULL) / ((size_t)Nk * nocc * nnr_s * sizeof(double2)))));
            double2* fft_w = (double2*)d_fft_buf.ensure((size_t)m_chunk * Nk * nocc * nnr_s * sizeof(double2));
            for (int m0 = 0; m0 < M_tot; m0 += m_chunk) {
                int mc = std::min(m_chunk, M_tot - m0);
                CUDA_CHECK(cudaMemset(fft_w, 0, (size_t)mc * Nk * nocc * nnr_s * sizeof(double2)));
                k_dfpt_scatter_wfc<<<(int)(((long long)mc * Nk * nocc * npwx_d + 255) / 256), 256>>>(
                    mc * Nk, nocc, npwx_d, nnr_s, df_item_ikq + m0 * Nk, df_ngk, df_igk_idx3d,
                    dpsi_orth_d + (size_t)m0 * Nk * nocc * npwx_d, fft_w);
                cufftHandle pf = get_plan3d(nr1s, nr2s, nr3s, mc * Nk * nocc);
                CUFFT_CHECK_VOID(cufftExecZ2Z(pf, (cufftDoubleComplex*)fft_w, (cufftDoubleComplex*)fft_w, CUFFT_INVERSE));
                k_dfpt_accum_drhos<<<(int)(((long long)mc * nnr_s + 255) / 256), 256>>>(
                    mc, Nk, nocc, nnr_s, omega, df_wk, df_evc_r, fft_w, df_drhous_s + (size_t)m0 * nnr_s);
            }

            // Interpolate drhous_s -> dense grid df_drho_us_p, scale by 0.5 (exact drho.f90:289!), then add Pulay augmentation!
            if (doublegrid) {
                double2* ts = (double2*)b_dv_vh.ensure((size_t)M_tot * nnr_s * sizeof(double2));
                CUDA_CHECK(cudaMemcpy(ts, df_drhous_s, (size_t)M_tot * nnr_s * sizeof(double2), cudaMemcpyDeviceToDevice));
                cufftHandle pm_s = get_plan3d(nr1s, nr2s, nr3s, M_tot);
                CUFFT_CHECK_VOID(cufftExecZ2Z(pm_s, (cufftDoubleComplex*)ts, (cufftDoubleComplex*)ts, CUFFT_FORWARD));
                CUDA_CHECK(cudaMemset(df_drho_us_p, 0, (size_t)M_tot * nnr * sizeof(double2)));
                k_dfpt_interp_s2p_g<<<(int)(((long long)M_tot * ngms + 255) / 256), 256>>>(
                    M_tot, ngms, nnr_s, nnr, 0.5 * inv_Ns, df_g_idx3d_s, df_g_idx3d, ts, df_drho_us_p);
                cufftHandle pm_d = get_plan3d(nr1, nr2, nr3, M_tot);
                CUFFT_CHECK_VOID(cufftExecZ2Z(pm_d, (cufftDoubleComplex*)df_drho_us_p, (cufftDoubleComplex*)df_drho_us_p, CUFFT_INVERSE));
            } else {
                CUDA_CHECK(cudaMemcpy(df_drho_us_p, df_drhous_s, (size_t)M_tot * nnr * sizeof(double2), cudaMemcpyDeviceToDevice));
                double half = 0.5;
                CUBLAS_CHECK_VOID(cublasZdscal(cublas, M_tot * nnr, &half, (cuDoubleComplex*)df_drho_us_p, 1));
            }
            double2* aux_p = (double2*)b_dv_vh.ensure((size_t)M_tot * nnr * sizeof(double2));
            CUDA_CHECK(cudaMemset(aux_p, 0, (size_t)M_tot * nnr * sizeof(double2)));
            k_dfpt_addusddens_pulay_g<<<(int)(((long long)M_tot * ngm + 255) / 256), 256>>>(
                n_q, nat, nsp, ngm, nnr, nh_tri, tpiba, df_ityp, df_tvanp, df_nh,
                df_tau, df_q_all, df_g, df_g_idx3d, df_qgmq, dbec_o_d, df_becsum, df_alphasum, aux_p);
            cufftHandle pm_d = get_plan3d(nr1, nr2, nr3, M_tot);
            CUFFT_CHECK_VOID(cufftExecZ2Z(pm_d, (cufftDoubleComplex*)aux_p, (cufftDoubleComplex*)aux_p, CUFFT_INVERSE));
            k_dfpt_zadd<<<(int)(((long long)M_tot * nnr + 255) / 256), 256>>>((long long)M_tot * nnr, aux_p, df_drho_us_p);
        }

        // 5d. Self-Consistent Batched Phonon Sternheimer Loop across ALL M_tot = n_q * 3 * nat modes!
        GpuBuf b_ph_rhs, b_ph_dpsi, b_ph_dv_p, b_ph_dv_out, b_ph_dv_s, b_ph_drho_s, b_ph_drho_p, b_ph_drho_tot;
        GpuBuf b_ph_dbec, b_ph_int3, b_ph_psi3, b_ph_dbecq;
        double2* ph_rhs_d      = (double2*)b_ph_rhs.ensure((size_t)C_tot * nocc * npwx_d * sizeof(double2));
        double2* ph_dpsi_d     = (double2*)b_ph_dpsi.ensure((size_t)C_tot * nocc * npwx_d * sizeof(double2));
        double2* ph_dv_p_d     = (double2*)b_ph_dv_p.ensure((size_t)M_tot * nnr * sizeof(double2));
        double2* ph_dv_out_d   = (double2*)b_ph_dv_out.ensure((size_t)M_tot * nnr * sizeof(double2));
        double2* ph_dv_s_d     = (double2*)b_ph_dv_s.ensure((size_t)M_tot * nnr_s * sizeof(double2));
        double2* ph_drho_s_d   = (double2*)b_ph_drho_s.ensure((size_t)M_tot * nnr_s * sizeof(double2));
        double2* ph_drho_p_d   = (double2*)b_ph_drho_p.ensure((size_t)M_tot * nnr * sizeof(double2));
        double2* ph_drho_tot_d = nlcc_any ? (double2*)b_ph_drho_tot.ensure((size_t)M_tot * nnr * sizeof(double2)) : ph_drho_p_d;
        double2* ph_dbec_d     = okvan ? (double2*)b_ph_dbec.ensure((size_t)M_tot * nat * nh_tri * sizeof(double2)) : nullptr;
        double2* ph_int3_d     = okvan ? (double2*)b_ph_int3.ensure((size_t)M_tot * nat * nhm * nhm * sizeof(double2)) : nullptr;
        double2* ph_psi3_d     = (okvan && nkb > 0) ? (double2*)b_ph_psi3.ensure((size_t)C_tot * nocc * nkb * sizeof(double2)) : nullptr;
        double2* ph_dbecq_d    = (nkb > 0) ? (double2*)b_ph_dbecq.ensure((size_t)C_tot * nocc * nkb * sizeof(double2)) : nullptr;

        CUDA_CHECK(cudaMemset(ph_dv_p_d, 0, (size_t)M_tot * nnr * sizeof(double2)));
        CUDA_CHECK(cudaMemset(ph_dv_s_d, 0, (size_t)M_tot * nnr_s * sizeof(double2)));

        // Precompute batched ZGEMM pointer lists for C_tot (vkb, ps_i3, rhs, dpsi, dbecq)
        GpuBuf b_ph_ptrs;
        const cuDoubleComplex** ph_pd = (const cuDoubleComplex**)b_ph_ptrs.ensure((size_t)5 * C_tot * sizeof(void*));
        if (nkb > 0) {
            std::vector<const cuDoubleComplex*> pv(C_tot), p3(C_tot), pr(C_tot), pdp(C_tot), pdb(C_tot);
            for (int c = 0; c < C_tot; ++c) {
                int ikq = item_ikq_h[c];
                pv[c]  = (const cuDoubleComplex*)(df_vkb_all + (size_t)ikq * nkb * npwx_d);
                p3[c]  = (const cuDoubleComplex*)(ph_psi3_d ? (ph_psi3_d + (size_t)c * nocc * nkb) : nullptr);
                pr[c]  = (const cuDoubleComplex*)(ph_rhs_d + (size_t)c * nocc * npwx_d);
                pdp[c] = (const cuDoubleComplex*)(ph_dpsi_d + (size_t)c * nocc * npwx_d);
                pdb[c] = (const cuDoubleComplex*)(ph_dbecq_d + (size_t)c * nocc * nkb);
            }
            CUDA_CHECK(cudaMemcpy(ph_pd + 0 * C_tot, pv.data(),  (size_t)C_tot * sizeof(void*), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(ph_pd + 1 * C_tot, p3.data(),  (size_t)C_tot * sizeof(void*), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(ph_pd + 2 * C_tot, pr.data(),  (size_t)C_tot * sizeof(void*), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(ph_pd + 3 * C_tot, pdp.data(), (size_t)C_tot * sizeof(void*), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(ph_pd + 4 * C_tot, pdb.data(), (size_t)C_tot * sizeof(void*), cudaMemcpyHostToDevice));
        }

        DFPTBroydenState ph_broy;
        ph_broy.init(M_tot, nnr, 0.7);
        std::vector<double2> ph_dv_in_h((size_t)M_tot * nnr, make_double2(0.0, 0.0));
        std::vector<double2> ph_dv_out_h((size_t)M_tot * nnr);
        std::vector<int> mode_conv_h(M_tot, 0), q_iters_h(n_q, 0);

        double max_dr2_all = 1.0;
        double min_act_dr2 = 1.0;
        const int max_dfpt_iter = 100;
        for (int iter = 0; iter < max_dfpt_iter; ++iter) {
            // 1. Build RHS = -P_c^+ (dvpsi_bare + dv_ind_s * evc + int3 * becp1 * vkb)
            CUDA_CHECK(cudaMemcpy(ph_rhs_d, df_dvpsi_bare, (size_t)C_tot * nocc * npwx_d * sizeof(double2), cudaMemcpyDeviceToDevice));
            if (iter > 0) {
                int m_chunk = std::max(1, std::min(M_tot, (int)((256ULL * 1024ULL * 1024ULL) / ((size_t)Nk * nocc * nnr_s * sizeof(double2)))));
                double2* fft_w = (double2*)d_fft_buf.ensure((size_t)m_chunk * Nk * nocc * nnr_s * sizeof(double2));
                for (int m0 = 0; m0 < M_tot; m0 += m_chunk) {
                    int mc = std::min(m_chunk, M_tot - m0);
                    k_dfpt_mul_dv_evcr<<<(int)(((long long)mc * Nk * nocc * nnr_s + 255) / 256), 256>>>(
                        mc, Nk, nocc, nnr_s, ph_dv_s_d + (size_t)m0 * nnr_s, df_evc_r, fft_w);
                    cufftHandle pf = get_plan3d(nr1s, nr2s, nr3s, mc * Nk * nocc);
                    CUFFT_CHECK_VOID(cufftExecZ2Z(pf, (cufftDoubleComplex*)fft_w, (cufftDoubleComplex*)fft_w, CUFFT_FORWARD));
                    k_dfpt_gather_add_kpq<<<(int)(((long long)mc * Nk * nocc * npwx_d + 255) / 256), 256>>>(
                        mc, Nk, nocc, npwx_d, nnr_s, inv_Ns, df_mode_kq_ofs + m0, df_ngk, df_igk_idx3d,
                        fft_w, ph_rhs_d + (size_t)m0 * Nk * nocc * npwx_d);
                }
                if (okvan && nkb > 0) {
                    double2* dvg_tmp = (double2*)b_dv_drhog.ensure((size_t)M_tot * ngm * sizeof(double2));
                    double2* dvf_tmp = (double2*)b_dv_vh.ensure((size_t)M_tot * nnr * sizeof(double2));
                    CUDA_CHECK(cudaMemcpy(dvf_tmp, ph_dv_p_d, (size_t)M_tot * nnr * sizeof(double2), cudaMemcpyDeviceToDevice));
                    cufftHandle pm_d = get_plan3d(nr1, nr2, nr3, M_tot);
                    CUFFT_CHECK_VOID(cufftExecZ2Z(pm_d, (cufftDoubleComplex*)dvf_tmp, (cufftDoubleComplex*)dvf_tmp, CUFFT_FORWARD));
                    k_dfpt_extract_g<<<(int)(((long long)M_tot * ngm + 255) / 256), 256>>>(M_tot, ngm, nnr, inv_Np, df_g_idx3d, dvf_tmp, dvg_tmp);
                    CUDA_CHECK(cudaMemset(ph_int3_d, 0, (size_t)M_tot * nat * nhm * nhm * sizeof(double2)));
                    k_dfpt_newdq_int3<<<M_tot * nat * nh_tri, 256>>>(
                        M_tot, ngm, nat, nsp, nhm, nh_tri, omega, df_mode_iq, df_ityp, df_tvanp, df_nh,
                        df_tau, df_q_all, df_g, df_qgmq, dvg_tmp, ph_int3_d);
                    k_dfpt_apply_int3<<<(int)(((long long)C_tot * nocc * nkb + 255) / 256), 256>>>(
                        M_tot, Nk, nocc, nbnd, nkb, nat, nhm, df_ityp, df_tvanp, df_nh, df_ofs, ph_int3_d, df_becq_all, ph_psi3_d);
                    CUBLAS_CHECK_VOID(cublasZgemmBatched(
                        cublas, CUBLAS_OP_N, CUBLAS_OP_N, npwx_d, nocc, nkb,
                        &one_z, ph_pd + 0 * C_tot, npwx_d, ph_pd + 1 * C_tot, nkb,
                        &one_z, (cuDoubleComplex**)(ph_pd + 2 * C_tot), npwx_d, C_tot));
                }
            }
            apply_pc_plus(C_tot, df_item_ikq, item_ikq_h, ph_rhs_d, -1.0);

            // 2. Solve ALL C_tot = M_tot * Nk Sternheimer linear systems in ONE batched GPU PCG call!
            double cg_thr = (iter == 0) ? 1.0e-3 : fmin(1.0e-5, fmax(1.0e-13, 1.0e-3 * sqrt(min_act_dr2)));
            batched_sternheimer_pcg(C_tot, df_item_ikk, df_item_ikq, item_ikq_h, ph_rhs_d, ph_dpsi_d, cg_thr, 120, iter >= 2);

            // 3. Accumulate smooth drho_s[M_tot, nnr_s] (chunked FFT)
            {
                int m_chunk = std::max(1, std::min(M_tot, (int)((256ULL * 1024ULL * 1024ULL) / ((size_t)Nk * nocc * nnr_s * sizeof(double2)))));
                double2* fft_w = (double2*)d_fft_buf.ensure((size_t)m_chunk * Nk * nocc * nnr_s * sizeof(double2));
                for (int m0 = 0; m0 < M_tot; m0 += m_chunk) {
                    int mc = std::min(m_chunk, M_tot - m0);
                    CUDA_CHECK(cudaMemset(fft_w, 0, (size_t)mc * Nk * nocc * nnr_s * sizeof(double2)));
                    k_dfpt_scatter_wfc<<<(int)(((long long)mc * Nk * nocc * npwx_d + 255) / 256), 256>>>(
                        mc * Nk, nocc, npwx_d, nnr_s, df_item_ikq + m0 * Nk, df_ngk, df_igk_idx3d,
                        ph_dpsi_d + (size_t)m0 * Nk * nocc * npwx_d, fft_w);
                    cufftHandle pf = get_plan3d(nr1s, nr2s, nr3s, mc * Nk * nocc);
                    CUFFT_CHECK_VOID(cufftExecZ2Z(pf, (cufftDoubleComplex*)fft_w, (cufftDoubleComplex*)fft_w, CUFFT_INVERSE));
                    k_dfpt_accum_drhos<<<(int)(((long long)mc * nnr_s + 255) / 256), 256>>>(
                        mc, Nk, nocc, nnr_s, omega, df_wk, df_evc_r, fft_w, ph_drho_s_d + (size_t)m0 * nnr_s);
                }
            }

            // 4. Interpolate drho_s -> dense drho_p + USPP augmentation + drho_us_tot!
            if (doublegrid) {
                double2* ts = (double2*)b_dv_vh.ensure((size_t)M_tot * nnr_s * sizeof(double2));
                CUDA_CHECK(cudaMemcpy(ts, ph_drho_s_d, (size_t)M_tot * nnr_s * sizeof(double2), cudaMemcpyDeviceToDevice));
                cufftHandle pm_s = get_plan3d(nr1s, nr2s, nr3s, M_tot);
                CUFFT_CHECK_VOID(cufftExecZ2Z(pm_s, (cufftDoubleComplex*)ts, (cufftDoubleComplex*)ts, CUFFT_FORWARD));
                CUDA_CHECK(cudaMemset(ph_drho_p_d, 0, (size_t)M_tot * nnr * sizeof(double2)));
                k_dfpt_interp_s2p_g<<<(int)(((long long)M_tot * ngms + 255) / 256), 256>>>(
                    M_tot, ngms, nnr_s, nnr, inv_Ns, df_g_idx3d_s, df_g_idx3d, ts, ph_drho_p_d);
                cufftHandle pm_d = get_plan3d(nr1, nr2, nr3, M_tot);
                CUFFT_CHECK_VOID(cufftExecZ2Z(pm_d, (cufftDoubleComplex*)ph_drho_p_d, (cufftDoubleComplex*)ph_drho_p_d, CUFFT_INVERSE));
            } else {
                CUDA_CHECK(cudaMemcpy(ph_drho_p_d, ph_drho_s_d, (size_t)M_tot * nnr * sizeof(double2), cudaMemcpyDeviceToDevice));
            }
            if (okvan && nkb > 0) {
                CUBLAS_CHECK_VOID(cublasZgemmBatched(
                    cublas, CUBLAS_OP_C, CUBLAS_OP_N, nkb, nocc, npwx_d,
                    &one_z, ph_pd + 0 * C_tot, npwx_d, ph_pd + 3 * C_tot, npwx_d,
                    &zero_z, (cuDoubleComplex**)(ph_pd + 4 * C_tot), nkb, C_tot));
                k_dfpt_addusdbec<<<(int)(((long long)M_tot * nat * nh_tri + 255) / 256), 256>>>(
                    M_tot, Nk, nocc, nbnd, nkb, nat, nh_tri, df_wk, df_ityp, df_tvanp, df_nh, df_ofs,
                    df_becq_all, ph_dbecq_d, ph_dbec_d);
                double2* aux_p = (double2*)b_dv_vh.ensure((size_t)M_tot * nnr * sizeof(double2));
                CUDA_CHECK(cudaMemset(aux_p, 0, (size_t)M_tot * nnr * sizeof(double2)));
                k_dfpt_addusddens_g<<<(int)(((long long)M_tot * ngm + 255) / 256), 256>>>(
                    M_tot, ngm, nnr, nat, nsp, nh_tri, df_mode_iq, df_ityp, df_tvanp, df_nh,
                    df_tau, df_q_all, df_g, df_g_idx3d, df_qgmq, ph_dbec_d, aux_p);
                cufftHandle pm_d = get_plan3d(nr1, nr2, nr3, M_tot);
                CUFFT_CHECK_VOID(cufftExecZ2Z(pm_d, (cufftDoubleComplex*)aux_p, (cufftDoubleComplex*)aux_p, CUFFT_INVERSE));
                k_dfpt_zadd<<<(int)(((long long)M_tot * nnr + 255) / 256), 256>>>((long long)M_tot * nnr, aux_p, ph_drho_p_d);
                // Add fixed Pulay + orthogonalization USPP density!
                k_dfpt_zadd<<<(int)(((long long)M_tot * nnr + 255) / 256), 256>>>((long long)M_tot * nnr, df_drho_us_p, ph_drho_p_d);
            }
            if (nlcc_any) {
                CUDA_CHECK(cudaMemcpy(ph_drho_tot_d, ph_drho_p_d, (size_t)M_tot * nnr * sizeof(double2), cudaMemcpyDeviceToDevice));
                k_dfpt_zadd<<<(int)(((long long)M_tot * nnr + 255) / 256), 256>>>((long long)M_tot * nnr, df_drhoc_r, ph_drho_tot_d);
            }

            // 5. Batched dv_of_drho across ALL M_tot modes!
            batched_dv_of_drho(M_tot, df_mode_iq, ph_drho_p_d, ph_drho_tot_d, 1, ph_dv_out_d);
            CUDA_CHECK(cudaMemcpy(ph_dv_out_h.data(), ph_dv_out_d, (size_t)M_tot * nnr * sizeof(double2), cudaMemcpyDeviceToHost));

            // 6. Check per-mode convergence & Broyden mix
            max_dr2_all = 0.0;
            min_act_dr2 = 1.0e30;
            int all_conv = 1;
            for (int iq = 0; iq < n_q; ++iq) {
                double q_max = 0.0;
                for (int mu = 0; mu < nmodes; ++mu) {
                    int p = iq * nmodes + mu;
                    double dv2 = 0.0;
                    for (int ir = 0; ir < nnr; ++ir) {
                        double dx = ph_dv_out_h[(size_t)p * nnr + ir].x - ph_dv_in_h[(size_t)p * nnr + ir].x;
                        double dy = ph_dv_out_h[(size_t)p * nnr + ir].y - ph_dv_in_h[(size_t)p * nnr + ir].y;
                        dv2 += dx * dx + dy * dy;
                    }
                    double m_dr2 = dv2 * omega * inv_Np;
                    q_max = fmax(q_max, m_dr2);
                    if (m_dr2 >= tr2_ph) min_act_dr2 = fmin(min_act_dr2, m_dr2);
                    if (iter > 0 && m_dr2 < tr2_ph) mode_conv_h[p] = 1;
                }
                max_dr2_all = fmax(max_dr2_all, q_max);
                if (q_max >= tr2_ph || iter == 0) {
                    all_conv = 0;
                    q_iters_h[iq] = iter + 1;
                }
            }
            if (min_act_dr2 > 1.0e29) min_act_dr2 = max_dr2_all;
            if (dbg && (iter < 10 || iter % 10 == 0)) {
                fprintf(stderr, "[DFPT DBG] ph iter=%d max_dr2=%.3e\n", iter, max_dr2_all);
            }
            if (all_conv) break;

            for (int p = 0; p < M_tot; ++p) {
                ph_broy.mix_mode(p, iter, ph_dv_in_h.data() + (size_t)p * nnr, ph_dv_out_h.data() + (size_t)p * nnr);
            }
            CUDA_CHECK(cudaMemcpy(ph_dv_p_d, ph_dv_in_h.data(), (size_t)M_tot * nnr * sizeof(double2), cudaMemcpyHostToDevice));
            if (doublegrid) {
                double2* tp = (double2*)b_dv_vh.ensure((size_t)M_tot * nnr * sizeof(double2));
                CUDA_CHECK(cudaMemcpy(tp, ph_dv_p_d, (size_t)M_tot * nnr * sizeof(double2), cudaMemcpyDeviceToDevice));
                cufftHandle pm_d = get_plan3d(nr1, nr2, nr3, M_tot);
                CUFFT_CHECK_VOID(cufftExecZ2Z(pm_d, (cufftDoubleComplex*)tp, (cufftDoubleComplex*)tp, CUFFT_FORWARD));
                CUDA_CHECK(cudaMemset(ph_dv_s_d, 0, (size_t)M_tot * nnr_s * sizeof(double2)));
                k_dfpt_interp_p2s_g<<<(int)(((long long)M_tot * ngms + 255) / 256), 256>>>(
                    M_tot, ngms, nnr, nnr_s, inv_Np, df_g_idx3d, df_g_idx3d_s, tp, ph_dv_s_d);
                cufftHandle pm_s = get_plan3d(nr1s, nr2s, nr3s, M_tot);
                CUFFT_CHECK_VOID(cufftExecZ2Z(pm_s, (cufftDoubleComplex*)ph_dv_s_d, (cufftDoubleComplex*)ph_dv_s_d, CUFFT_INVERSE));
            } else {
                CUDA_CHECK(cudaMemcpy(ph_dv_s_d, ph_dv_p_d, (size_t)M_tot * nnr_s * sizeof(double2), cudaMemcpyDeviceToDevice));
            }
        }

        // ====================================================================
        // STEP 6: Exact Dynamical Matrix Assembly (all 7 QE terms) & Diagonalization
        // ====================================================================
        // Compute final dbecq[C_tot, nocc, nkb] & dalpq[3, C_tot, nocc, nkb] on GPU!
        std::vector<double2> dbecq_h, dalpq_h;
        if (nkb > 0) {
            CUBLAS_CHECK_VOID(cublasZgemmBatched(
                cublas, CUBLAS_OP_C, CUBLAS_OP_N, nkb, nocc, npwx_d,
                &one_z, ph_pd + 0 * C_tot, npwx_d, ph_pd + 3 * C_tot, npwx_d,
                &zero_z, (cuDoubleComplex**)(ph_pd + 4 * C_tot), nkb, C_tot));
            dbecq_h.resize((size_t)C_tot * nocc * nkb);
            CUDA_CHECK(cudaMemcpy(dbecq_h.data(), ph_dbecq_d, dbecq_h.size() * sizeof(double2), cudaMemcpyDeviceToHost));

            // dalpq(ipol, c) = <vkb(ikq) | i*tpiba*(k+q+G)_ipol * dpsi(c)>
            GpuBuf b_dalp_aux, b_dalpq;
            double2* daux = (double2*)b_dalp_aux.ensure((size_t)C_tot * nocc * npwx_d * sizeof(double2));
            double2* dalq = (double2*)b_dalpq.ensure((size_t)C_tot * nocc * nkb * sizeof(double2));
            dalpq_h.resize((size_t)3 * C_tot * nocc * nkb);
            std::vector<const cuDoubleComplex*> pa_ptr(C_tot), pdq_ptr(C_tot);
            for (int c = 0; c < C_tot; ++c) {
                pa_ptr[c]  = (const cuDoubleComplex*)(daux + (size_t)c * nocc * npwx_d);
                pdq_ptr[c] = (const cuDoubleComplex*)(dalq + (size_t)c * nocc * nkb);
            }
            GpuBuf bp2;
            const cuDoubleComplex** pd2 = (const cuDoubleComplex**)bp2.ensure((size_t)2 * C_tot * sizeof(void*));
            CUDA_CHECK(cudaMemcpy(pd2 + 0 * C_tot, pa_ptr.data(),  (size_t)C_tot * sizeof(void*), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(pd2 + 1 * C_tot, pdq_ptr.data(), (size_t)C_tot * sizeof(void*), cudaMemcpyHostToDevice));
            for (int ipol = 0; ipol < 3; ++ipol) {
                k_dfpt_mul_ikg_items<<<(int)(((long long)C_tot * nocc * npwx_d + 255) / 256), 256>>>(
                    C_tot, nocc, npwx_d, ipol, tpiba, df_item_ikq, df_xk, df_ngk, df_igk, df_g, ph_dpsi_d, daux);
                CUBLAS_CHECK_VOID(cublasZgemmBatched(
                    cublas, CUBLAS_OP_C, CUBLAS_OP_N, nkb, nocc, npwx_d,
                    &one_z, ph_pd + 0 * C_tot, npwx_d, pd2 + 0 * C_tot, npwx_d,
                    &zero_z, (cuDoubleComplex**)(pd2 + 1 * C_tot), nkb, C_tot));
                CUDA_CHECK(cudaMemcpy(dalpq_h.data() + (size_t)ipol * C_tot * nocc * nkb, dalq,
                                      (size_t)C_tot * nocc * nkb * sizeof(double2), cudaMemcpyDeviceToHost));
            }
        }

        // Compute gammap[6, Nk, nocc, nkb] for dynmat_us on GPU!
        // pidx: (0,0)->0, (0,1)->1, (0,2)->2, (1,1)->3, (1,2)->4, (2,2)->5
        std::vector<double2> gammap_h;
        if (nkb > 0) {
            GpuBuf b_gaux, b_gam;
            double2* gaux = (double2*)b_gaux.ensure((size_t)Nk * nocc * npwx_d * sizeof(double2));
            double2* gam  = (double2*)b_gam.ensure((size_t)Nk * nocc * nkb * sizeof(double2));
            gammap_h.resize((size_t)6 * Nk * nocc * nkb);
            const int ic_map[6] = {0, 0, 0, 1, 1, 2};
            const int jc_map[6] = {0, 1, 2, 1, 2, 2};
            for (int p6 = 0; p6 < 6; ++p6) {
                k_dfpt_mul_neg_kk_base<<<(int)(((long long)Nk * nocc * npwx_d + 255) / 256), 256>>>(
                    Nk, nocc, nbnd, npwx_d, ic_map[p6], jc_map[p6], tpiba2, df_xk, df_ngk, df_igk, df_g, df_evc_all, gaux);
                CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
                    cublas, CUBLAS_OP_C, CUBLAS_OP_N, nkb, nocc, npwx_d,
                    &one_z, (const cuDoubleComplex*)df_vkb_all, npwx_d, (long long)nkb * npwx_d,
                    (const cuDoubleComplex*)gaux, npwx_d, (long long)nocc * npwx_d,
                    &zero_z, (cuDoubleComplex*)gam, nkb, (long long)nocc * nkb, Nk));
                CUDA_CHECK(cudaMemcpy(gammap_h.data() + (size_t)p6 * Nk * nocc * nkb, gam,
                                      (size_t)Nk * nocc * nkb * sizeof(double2), cudaMemcpyDeviceToHost));
            }
        }

        // Copy compact arrays needed for exact host dynamical matrix assembly
        std::vector<double> deeq_h(std::max(1, nat * nhm * nhm), 0.0);
        if (nhm > 0) CUDA_CHECK(cudaMemcpy(deeq_h.data(), df_deeq, (size_t)nat * nhm * nhm * sizeof(double), cudaMemcpyDeviceToHost));
        std::vector<double2> rho_g_h(ngm);
        CUDA_CHECK(cudaMemcpy(rho_g_h.data(), df_rho_g, (size_t)ngm * sizeof(double2), cudaMemcpyDeviceToHost));
        std::vector<double2> dvloc_r_h((size_t)M_tot * nnr_s), drho_s_h((size_t)M_tot * nnr_s);
        CUDA_CHECK(cudaMemcpy(dvloc_r_h.data(), df_dvloc_r, dvloc_r_h.size() * sizeof(double2), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(drho_s_h.data(), ph_drho_s_d, drho_s_h.size() * sizeof(double2), cudaMemcpyDeviceToHost));

        std::vector<double2> drhous_s_h, drho_us_p_h, int1_h, int4_h, int2_h, int5_h;
        if (okvan) {
            drhous_s_h.resize((size_t)M_tot * nnr_s);
            drho_us_p_h.resize((size_t)M_tot * nnr);
            int1_h.resize((size_t)nat * 3 * nhm * nhm);
            int4_h.resize((size_t)nat * 9 * nh_tri);
            int2_h.resize((size_t)n_q * nat * nat * 3 * nhm * nhm);
            int5_h.resize((size_t)n_q * nat * nat * 9 * nh_tri);
            CUDA_CHECK(cudaMemcpy(drhous_s_h.data(), df_drhous_s, drhous_s_h.size() * sizeof(double2), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(drho_us_p_h.data(), df_drho_us_p, drho_us_p_h.size() * sizeof(double2), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(int1_h.data(), df_int1, int1_h.size() * sizeof(double2), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(int4_h.data(), df_int4, int4_h.size() * sizeof(double2), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(int2_h.data(), df_int2, int2_h.size() * sizeof(double2), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(int5_h.data(), df_int5, int5_h.size() * sizeof(double2), cudaMemcpyDeviceToHost));
        }

        // NLCC terms if any (dynmatcc + dynmat_nlcc)
        std::vector<double2> vxc_g_h, drc0_h, dvxc_nlcc_h, drhoc_r_h;
        if (nlcc_any) {
            // Compute vxc(G) for dynmatcc
            double2* f1 = (double2*)d_fft_buf.ensure((size_t)nnr * sizeof(double2));
            k_batched_pack_real_to_cpx<<<(nnr + 255) / 256, 256>>>(1, nnr, df_vxc_p, f1);
            cufftHandle p1d = get_plan3d(nr1, nr2, nr3, 1);
            CUFFT_CHECK_VOID(cufftExecZ2Z(p1d, (cufftDoubleComplex*)f1, (cufftDoubleComplex*)f1, CUFFT_FORWARD));
            double2* vg_d = (double2*)b_dv_drhog.ensure((size_t)ngm * sizeof(double2));
            k_dfpt_extract_g<<<(ngm + 255) / 256, 256>>>(1, ngm, nnr, inv_Np, df_g_idx3d, f1, vg_d);
            vxc_g_h.resize(ngm);
            CUDA_CHECK(cudaMemcpy(vxc_g_h.data(), vg_d, (size_t)ngm * sizeof(double2), cudaMemcpyDeviceToHost));
            // Compute XC-only dv_of_drho(drho_tot) for dynmat_nlcc!
            batched_dv_of_drho(M_tot, df_mode_iq, ph_drho_p_d, ph_drho_tot_d, 0, ph_dv_out_d);
            dvxc_nlcc_h.resize((size_t)M_tot * nnr);
            drhoc_r_h.resize((size_t)M_tot * nnr);
            CUDA_CHECK(cudaMemcpy(dvxc_nlcc_h.data(), ph_dv_out_d, dvxc_nlcc_h.size() * sizeof(double2), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(drhoc_r_h.data(), df_drhoc_r, drhoc_r_h.size() * sizeof(double2), cudaMemcpyDeviceToHost));
        }

        // Precompute q-independent dynmat_us (local + nonlocal + int1/int4 + dynmatcc) ONCE!
        std::vector<double2> dyn_q0_base((size_t)nmodes * nmodes, make_double2(0.0, 0.0));
        // (a) dynmat_us local term (dynmat_us.f90:156-173)
        for (int na = 0; na < nat; ++na) {
            int nt = tmpl.ityp[na];
            for (int ng = 0; ng < ngm; ++ng) {
                double gx = tmpl.g[3 * ng + 0], gy = tmpl.g[3 * ng + 1], gz = tmpl.g[3 * ng + 2];
                double gtau = TPI * (gx * tmpl.tau[3 * na + 0] + gy * tmpl.tau[3 * na + 1] + gz * tmpl.tau[3 * na + 2]);
                double vl = tmpl.vloc_at[(size_t)nt * tmpl.ngl + tmpl.igtongl[ng]];
                double fac = omega * vl * tpiba2 * (rho_g_h[ng].x * cos(gtau) - rho_g_h[ng].y * sin(gtau));
                double gv[3] = {gx, gy, gz};
                for (int ic = 0; ic < 3; ++ic)
                    for (int jc = 0; jc < 3; ++jc)
                        dyn_q0_base[(3 * na + ic) * nmodes + (3 * na + jc)].x -= fac * gv[ic] * gv[jc];
            }
        }
        // (b) dynmat_us nonlocal term (dynmat_us.f90:235-293)
        const int p6_idx[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};
        if (nkb > 0) {
            for (int ik = 0; ik < Nk; ++ik) {
                double w = wk_base[ik];
                for (int ib = 0; ib < nocc; ++ib) {
                    double e_val = et_all_h[(size_t)ik * nbnd + ib];
                    for (int na = 0; na < nat; ++na) {
                        int nt = tmpl.ityp[na], nh_a = tmpl.nh[nt], ofs = tmpl.ofsbeta[na];
                        for (int ic = 0; ic < 3; ++ic) {
                            for (int jc = 0; jc < 3; ++jc) {
                                int p6 = p6_idx[ic][jc];
                                double2 sum = make_double2(0.0, 0.0);
                                for (int ih = 0; ih < nh_a; ++ih) {
                                    int ikb = ofs + ih;
                                    for (int jh = 0; jh < nh_a; ++jh) {
                                        int jkb = ofs + jh;
                                        double deff = deeq_h[(size_t)na * nhm * nhm + jh * nhm + ih]
                                                    - (okvan ? (e_val * tmpl.qq_nt[(size_t)nt * nhm * nhm + jh * nhm + ih]) : 0.0);
                                        double2 gi = gammap_h[(((size_t)p6 * Nk + ik) * nocc + ib) * nkb + ikb];
                                        double2 gj = gammap_h[(((size_t)p6 * Nk + ik) * nocc + ib) * nkb + jkb];
                                        double2 bi = becq_all_h[((size_t)ik * nbnd + ib) * nkb + ikb];
                                        double2 bj = becq_all_h[((size_t)ik * nbnd + ib) * nkb + jkb];
                                        double2 ai_c = alpq_all_h[(((size_t)ic * N_k_tot + ik) * nbnd + ib) * nkb + ikb];
                                        double2 aj_c = alpq_all_h[(((size_t)jc * N_k_tot + ik) * nbnd + ib) * nkb + jkb];
                                        double2 ai_j = alpq_all_h[(((size_t)jc * N_k_tot + ik) * nbnd + ib) * nkb + ikb];
                                        double2 aj_i = alpq_all_h[(((size_t)ic * N_k_tot + ik) * nbnd + ib) * nkb + jkb];
                                        double2 t = cadd(cadd(cmul(cconj(gi), bj), cmul(cconj(bi), gj)),
                                                         cadd(cmul(cconj(ai_c), aj_c), cmul(cconj(ai_j), aj_i)));
                                        sum.x += deff * w * t.x;
                                        sum.y += deff * w * t.y;
                                    }
                                }
                                dyn_q0_base[(3 * na + ic) * nmodes + (3 * na + jc)].x += sum.x;
                                dyn_q0_base[(3 * na + ic) * nmodes + (3 * na + jc)].y += sum.y;
                            }
                        }
                    }
                }
            }
        }
        // (c) addusdynmat q-independent terms: int4 * becsum and conj(int1) * alphasum + transpose!
        if (okvan) {
            for (int na = 0; na < nat; ++na) {
                int nt = tmpl.ityp[na];
                if (!tmpl.tvanp[nt]) continue;
                int nh_a = tmpl.nh[nt];
                int dim = nh_a * (nh_a + 1) / 2;
                for (int ic = 0; ic < 3; ++ic) {
                    for (int jc = 0; jc < 3; ++jc) {
                        double2 s4 = make_double2(0.0, 0.0);
                        for (int ijh = 0; ijh < dim; ++ijh) {
                            double bs = becsum_h[(size_t)na * nh_tri + ijh];
                            double2 i4 = int4_h[((size_t)na * 9 + ic * 3 + jc) * nh_tri + ijh];
                            s4.x += i4.x * bs; s4.y += i4.y * bs;
                        }
                        dyn_q0_base[(3 * na + ic) * nmodes + (3 * na + jc)].x += s4.x;
                        dyn_q0_base[(3 * na + ic) * nmodes + (3 * na + jc)].y += s4.y;
                    }
                }
                double2 term[3][3] = {};
                for (int ic = 0; ic < 3; ++ic) {
                    for (int jc = 0; jc < 3; ++jc) {
                        int ijh = 0;
                        for (int ih = 0; ih < nh_a; ++ih) {
                            for (int jh = ih; jh < nh_a; ++jh) {
                                double2 ci1 = cconj(int1_h[((size_t)na * 3 + ic) * nhm * nhm + jh * nhm + ih]);
                                double al = alphasum_h[((size_t)na * 3 + jc) * nh_tri + ijh];
                                term[ic][jc].x += ci1.x * al;
                                term[ic][jc].y += ci1.y * al;
                                ++ijh;
                            }
                        }
                    }
                }
                for (int ic = 0; ic < 3; ++ic) {
                    for (int jc = 0; jc < 3; ++jc) {
                        dyn_q0_base[(3 * na + ic) * nmodes + (3 * na + jc)].x += term[ic][jc].x + term[jc][ic].x;
                        dyn_q0_base[(3 * na + ic) * nmodes + (3 * na + jc)].y += term[ic][jc].y + term[jc][ic].y;
                    }
                }
            }
        }
        // (d) dynmatcc (q-independent NLCC term, dynmatcc.f90:120-136)
        if (nlcc_any) {
            for (int na = 0; na < nat; ++na) {
                int nt = tmpl.ityp[na];
                if (!tmpl.nlcc_flag[nt]) continue;
                for (int ng = 0; ng < ngm; ++ng) {
                    double gx = tmpl.g[3 * ng + 0], gy = tmpl.g[3 * ng + 1], gz = tmpl.g[3 * ng + 2];
                    double arg = TPI * (gx * tmpl.tau[3 * na + 0] + gy * tmpl.tau[3 * na + 1] + gz * tmpl.tau[3 * na + 2]);
                    double rc = tmpl.rhocg_at[(size_t)nt * tmpl.ngl + tmpl.igtongl[ng]];
                    // dynmatcc.f90:127: drc * exp(-i arg) * conj(vxc(G)) * tpiba2 * omega
                    double2 w = cmul(make_double2(cos(arg), -sin(arg)), cconj(vxc_g_h[ng]));
                    double s = -tpiba2 * omega * rc;
                    double gv[3] = {gx, gy, gz};
                    for (int ic = 0; ic < 3; ++ic)
                        for (int jc = 0; jc < 3; ++jc) {
                            dyn_q0_base[(3 * na + ic) * nmodes + (3 * na + jc)].x += s * gv[ic] * gv[jc] * w.x;
                            dyn_q0_base[(3 * na + ic) * nmodes + (3 * na + jc)].y += s * gv[ic] * gv[jc] * w.y;
                        }
                }
            }
        }

        // Now assemble full dynamical matrix D(q_iq) and diagonalize for each iq = 0..n_q-1!
        if (dbg) {
            double max_qdiff = 0.0;
            if (okvan && q_kq_ofs[0] == 0) {
                std::vector<double2> qg0_h(tmpl.qgm0.size());
                cudaMemcpy(qg0_h.data(), df_qgmq, qg0_h.size() * sizeof(double2), cudaMemcpyDeviceToHost);
                for (size_t i = 0; i < qg0_h.size(); ++i) {
                    max_qdiff = fmax(max_qdiff, hypot(qg0_h[i].x - tmpl.qgm0[i].x, qg0_h[i].y - tmpl.qgm0[i].y));
                }
            }
            fprintf(stderr, "[DFPT DBG] nlcc_any=%d okvan=%d max|qgmq(G)-qgm0|=%.3e dyn_q0_base(0,0)=%.6f\n",
                    nlcc_any, okvan, max_qdiff, dyn_q0_base[0].x);
        }
        for (int iq = 0; iq < n_q; ++iq) {
            std::vector<double2> dyn = dyn_q0_base;
            auto log_term = [&](const char* label, double d00_before, double d03_before) {
                if (dbg && iq == 0) {
                    fprintf(stderr, "[DFPT DBG] term %-12s: dD(0,0)=%+.8f  dD(0,3)=%+.8f  sum=%+.8f\n",
                            label, dyn[0].x - d00_before, dyn[3].x - d03_before,
                            (dyn[0].x - d00_before) + (dyn[3].x - d03_before));
                }
            };
            double p00, p03;

            // (1) Ionic Ewald 2nd derivative (d2ionq)
            p00 = dyn[0].x; p03 = dyn[3].x;
            dfpt_compute_d2ionq_host(
                nat, nsp, ngm, tmpl.alat, omega, tmpl.gcutm,
                tmpl.ityp.data(), tmpl.zv.data(), tmpl.at, tmpl.bg,
                tmpl.tau.data(), tmpl.g.data(), tmpl.gg.data(),
                q_cart_tpiba + 3 * iq, dyn);
            log_term("d2ionq", p00, p03);

            // (2) addusdynmat q-dependent terms (int2 * alphasum + int5 * becsum, addusdynmat.f90:148-198)
            p00 = dyn[0].x; p03 = dyn[3].x;
            if (okvan) {
                std::vector<double2> dyn1((size_t)nmodes * nmodes, make_double2(0.0, 0.0));
                for (int na = 0; na < nat; ++na) {
                    int np = tmpl.ityp[na];
                    if (!tmpl.tvanp[np]) continue;
                    int nh_a = tmpl.nh[np];
                    for (int nb = 0; nb < nat; ++nb) {
                        for (int ip = 0; ip < 3; ++ip) {
                            int nu_i = 3 * nb + ip;
                            for (int jp = 0; jp < 3; ++jp) {
                                int nu_j = 3 * na + jp;
                                int ijh = 0;
                                double2 acc = make_double2(0.0, 0.0);
                                for (int ih = 0; ih < nh_a; ++ih) {
                                    for (int jh = ih; jh < nh_a; ++jh) {
                                        double2 ci2 = cconj(int2_h[((((size_t)iq * nat + nb) * nat + na) * 3 + ip) * nhm * nhm + jh * nhm + ih]);
                                        double al = alphasum_h[((size_t)na * 3 + jp) * nh_tri + ijh];
                                        double2 i5 = int5_h[((((size_t)iq * nat + nb) * nat + na) * 9 + ip * 3 + jp) * nh_tri + ijh];
                                        double bs = becsum_h[(size_t)na * nh_tri + ijh];
                                        acc.x += ci2.x * al + i5.x * bs;
                                        acc.y += ci2.y * al + i5.y * bs;
                                        ++ijh;
                                    }
                                }
                                dyn1[(size_t)nu_i * nmodes + nu_j] = cadd(dyn1[(size_t)nu_i * nmodes + nu_j], acc);
                            }
                        }
                    }
                }
                for (int i = 0; i < nmodes; ++i)
                    for (int j = 0; j < nmodes; ++j)
                        dyn[(size_t)i * nmodes + j] = cadd(dyn[(size_t)i * nmodes + j],
                                                           cadd(dyn1[(size_t)i * nmodes + j], cconj(dyn1[(size_t)j * nmodes + i])));
            }
            log_term("addus_q", p00, p03);

            // (3) drhodvloc (with drho_s + drhous_s!)
            p00 = dyn[0].x; p03 = dyn[3].x;
            double w_loc = omega * inv_Ns;
            for (int nu_i = 0; nu_i < nmodes; ++nu_i) {
                int pi = iq * nmodes + nu_i;
                const double2* drs = drho_s_h.data() + (size_t)pi * nnr_s;
                const double2* dru = okvan ? (drhous_s_h.data() + (size_t)pi * nnr_s) : nullptr;
                for (int nu_j = 0; nu_j < nmodes; ++nu_j) {
                    int pj = iq * nmodes + nu_j;
                    const double2* dvl = dvloc_r_h.data() + (size_t)pj * nnr_s;
                    double re = 0.0, im = 0.0;
                    for (int ir = 0; ir < nnr_s; ++ir) {
                        double rx = drs[ir].x + (dru ? dru[ir].x : 0.0);
                        double ry = drs[ir].y + (dru ? dru[ir].y : 0.0);
                        // dot_product(drho, dvloc) = conj(drho) * dvloc
                        re += rx * dvl[ir].x + ry * dvl[ir].y;
                        im += rx * dvl[ir].y - ry * dvl[ir].x;
                    }
                    dyn[(size_t)nu_i * nmodes + nu_j].x += w_loc * re;
                    dyn[(size_t)nu_i * nmodes + nu_j].y += w_loc * im;
                }
            }
            log_term("drhodvloc", p00, p03);

            // (4) drhodvnl (exact PHonon/PH/drhodvnl.f90!)
            p00 = dyn[0].x; p03 = dyn[3].x;
            if (nkb > 0) {
                for (int ik = 0; ik < Nk; ++ik) {
                    double w2 = 2.0 * wk_base[ik];
                    for (int ib = 0; ib < nocc; ++ib) {
                        double e_val = et_all_h[(size_t)ik * nbnd + ib];
                        std::vector<double2> ps1_k(nkb, make_double2(0.0, 0.0));
                        std::vector<double2> ps2_k((size_t)3 * nkb, make_double2(0.0, 0.0));
                        for (int na = 0; na < nat; ++na) {
                            int nt = tmpl.ityp[na], nh_a = tmpl.nh[nt], ofs = tmpl.ofsbeta[na];
                            const double2* b1 = becq_all_h.data() + ((size_t)ik * nbnd + ib) * nkb + ofs;
                            for (int ih = 0; ih < nh_a; ++ih) {
                                int ikb = ofs + ih;
                                for (int jh = 0; jh < nh_a; ++jh) {
                                    double deff = deeq_h[(size_t)na * nhm * nhm + jh * nhm + ih]
                                                - (okvan ? (e_val * tmpl.qq_nt[(size_t)nt * nhm * nhm + jh * nhm + ih]) : 0.0);
                                    ps1_k[ikb].x += deff * b1[jh].x;
                                    ps1_k[ikb].y += deff * b1[jh].y;
                                    for (int ip = 0; ip < 3; ++ip) {
                                        const double2* a1 = alpq_all_h.data() + (((size_t)ip * N_k_tot + ik) * nbnd + ib) * nkb + ofs;
                                        double2 v = make_double2(deff * a1[jh].x, deff * a1[jh].y);
                                        if (okvan) {
                                            double2 i1 = int1_h[((size_t)na * 3 + ip) * nhm * nhm + jh * nhm + ih];
                                            v = cadd(v, cmul(i1, b1[jh]));
                                        }
                                        ps2_k[(size_t)ip * nkb + ikb] = cadd(ps2_k[(size_t)ip * nkb + ikb], v);
                                    }
                                }
                            }
                        }
                        for (int na = 0; na < nat; ++na) {
                            int nt = tmpl.ityp[na], nh_a = tmpl.nh[nt], ofs = tmpl.ofsbeta[na];
                            for (int ip = 0; ip < 3; ++ip) {
                                int mu = 3 * na + ip;
                                for (int nu = 0; nu < nmodes; ++nu) {
                                    int c = (iq * nmodes + nu) * Nk + ik;
                                    const double2* db = dbecq_h.data() + ((size_t)c * nocc + ib) * nkb;
                                    const double2* da = dalpq_h.data() + (((size_t)ip * C_tot + c) * nocc + ib) * nkb;
                                    double2 acc = make_double2(0.0, 0.0);
                                    for (int ih = 0; ih < nh_a; ++ih) {
                                        int ikb = ofs + ih;
                                        acc = cadd(acc, cmul(ps2_k[(size_t)ip * nkb + ikb], cconj(db[ikb])));
                                        acc = cadd(acc, cmul(ps1_k[ikb], cconj(da[ikb])));
                                    }
                                    if (okvan) {
                                        for (int nb = 0; nb < nat; ++nb) {
                                            int ntb = tmpl.ityp[nb], nh_b = tmpl.nh[ntb], ofs_b = tmpl.ofsbeta[nb];
                                            const double2* b1b = becq_all_h.data() + ((size_t)ik * nbnd + ib) * nkb + ofs_b;
                                            for (int ih = 0; ih < nh_b; ++ih) {
                                                double2 ps = make_double2(0.0, 0.0);
                                                for (int jh = 0; jh < nh_b; ++jh) {
                                                    double2 i2 = int2_h[((((size_t)iq * nat + na) * nat + nb) * 3 + ip) * nhm * nhm + jh * nhm + ih];
                                                    ps = cadd(ps, cmul(i2, b1b[jh]));
                                                }
                                                acc = cadd(acc, cmul(ps, cconj(db[ofs_b + ih])));
                                            }
                                        }
                                    }
                                    dyn[(size_t)nu * nmodes + mu].x += w2 * acc.x;
                                    dyn[(size_t)nu * nmodes + mu].y += w2 * acc.y;
                                }
                            }
                        }
                    }
                }
            }
            log_term("drhodvnl", p00, p03);

            // (5) compute_nldyn + drhodvus (when okvan, exact PHonon/PH/compute_nldyn.f90 & drhodvus.f90!)
            p00 = dyn[0].x; p03 = dyn[3].x;
            if (okvan) {
                // drhodvus: dyn(nu_i, nu_j) += (omega/nnr) * <dv_ind(nu_i) | drho_us_tot(nu_j)>
                double w_d = omega * inv_Np;
                for (int nu_i = 0; nu_i < nmodes; ++nu_i) {
                    const double2* dv = ph_dv_in_h.data() + (size_t)(iq * nmodes + nu_i) * nnr;
                    for (int nu_j = 0; nu_j < nmodes; ++nu_j) {
                        const double2* dru = drho_us_p_h.data() + (size_t)(iq * nmodes + nu_j) * nnr;
                        double re = 0.0, im = 0.0;
                        for (int ir = 0; ir < nnr; ++ir) {
                            re += dv[ir].x * dru[ir].x + dv[ir].y * dru[ir].y;
                            im += dv[ir].x * dru[ir].y - dv[ir].y * dru[ir].x;
                        }
                        dyn[(size_t)nu_i * nmodes + nu_j].x += w_d * re;
                        dyn[(size_t)nu_i * nmodes + nu_j].y += w_d * im;
                    }
                }

                // compute_nldyn: orthogonality-constraint contribution to dyn00 (exact compute_nldyn.f90:162-399!)
                std::vector<double2> nld((size_t)nmodes * nmodes, make_double2(0.0, 0.0));
                for (int ik = 0; ik < Nk; ++ik) {
                    int ikq = q_kq_ofs[iq] + ik;
                    double w2 = 2.0 * wk_base[ik];
                    // Precompute ps3[nkb, nocc] = -qq @ becq, ps4[3, nkb, nocc] = -qq @ alpq
                    std::vector<double2> ps3((size_t)nocc * nkb, make_double2(0.0, 0.0));
                    std::vector<double2> ps4((size_t)3 * nocc * nkb, make_double2(0.0, 0.0));
                    for (int jb = 0; jb < nocc; ++jb) {
                        for (int na = 0; na < nat; ++na) {
                            int nt = tmpl.ityp[na], nh_a = tmpl.nh[nt], ofs = tmpl.ofsbeta[na];
                            const double2* bq = becq_all_h.data() + ((size_t)ikq * nbnd + jb) * nkb + ofs;
                            for (int ih = 0; ih < nh_a; ++ih) {
                                int ikb = ofs + ih;
                                for (int jh = 0; jh < nh_a; ++jh) {
                                    double qv = -tmpl.qq_nt[(size_t)nt * nhm * nhm + jh * nhm + ih];
                                    ps3[(size_t)jb * nkb + ikb].x += qv * bq[jh].x;
                                    ps3[(size_t)jb * nkb + ikb].y += qv * bq[jh].y;
                                    for (int ip = 0; ip < 3; ++ip) {
                                        const double2* aq = alpq_all_h.data() + (((size_t)ip * N_k_tot + ikq) * nbnd + jb) * nkb + ofs;
                                        ps4[((size_t)ip * nocc + jb) * nkb + ikb].x += qv * aq[jh].x;
                                        ps4[((size_t)ip * nocc + jb) * nkb + ikb].y += qv * aq[jh].y;
                                    }
                                }
                            }
                        }
                    }
                    for (int ib = 0; ib < nocc; ++ib) {
                        double e_val = et_all_h[(size_t)ik * nbnd + ib];
                        // ps1[nkb], ps2[3, nkb] for this ib
                        std::vector<double2> ps1(nkb, make_double2(0.0, 0.0));
                        std::vector<double2> ps2((size_t)3 * nkb, make_double2(0.0, 0.0));
                        for (int na = 0; na < nat; ++na) {
                            int nt = tmpl.ityp[na], nh_a = tmpl.nh[nt], ofs = tmpl.ofsbeta[na];
                            const double2* b1 = becq_all_h.data() + ((size_t)ik * nbnd + ib) * nkb + ofs;
                            for (int ih = 0; ih < nh_a; ++ih) {
                                int ikb = ofs + ih;
                                for (int jh = 0; jh < nh_a; ++jh) {
                                    double deff = deeq_h[(size_t)na * nhm * nhm + jh * nhm + ih]
                                                - e_val * tmpl.qq_nt[(size_t)nt * nhm * nhm + jh * nhm + ih];
                                    ps1[ikb].x += deff * b1[jh].x; ps1[ikb].y += deff * b1[jh].y;
                                    for (int ip = 0; ip < 3; ++ip) {
                                        const double2* a1 = alpq_all_h.data() + (((size_t)ip * N_k_tot + ik) * nbnd + ib) * nkb + ofs;
                                        double2 i1 = int1_h[((size_t)na * 3 + ip) * nhm * nhm + jh * nhm + ih];
                                        ps2[(size_t)ip * nkb + ikb].x += deff * a1[jh].x + (i1.x * b1[jh].x - i1.y * b1[jh].y);
                                        ps2[(size_t)ip * nkb + ikb].y += deff * a1[jh].y + (i1.x * b1[jh].y + i1.y * b1[jh].x);
                                    }
                                }
                            }
                        }
                        // Precompute aux2[nu, jb]
                        std::vector<double2> aux2((size_t)nmodes * nocc, make_double2(0.0, 0.0));
                        for (int nb = 0; nb < nat; ++nb) {
                            int ntb = tmpl.ityp[nb], nh_b = tmpl.nh[ntb], ofs_b = tmpl.ofsbeta[nb];
                            const double2* b1b = becq_all_h.data() + ((size_t)ik * nbnd + ib) * nkb + ofs_b;
                            for (int jp = 0; jp < 3; ++jp) {
                                int nu = 3 * nb + jp;
                                const double2* a1b = alpq_all_h.data() + (((size_t)jp * N_k_tot + ik) * nbnd + ib) * nkb + ofs_b;
                                for (int jb = 0; jb < nocc; ++jb) {
                                    double2 s = make_double2(0.0, 0.0);
                                    for (int ih = 0; ih < nh_b; ++ih) {
                                        int ikb = ofs_b + ih;
                                        s = cadd(s, cmul(cconj(a1b[ih]), ps3[(size_t)jb * nkb + ikb]));
                                        s = cadd(s, cmul(cconj(b1b[ih]), ps4[((size_t)jp * nocc + jb) * nkb + ikb]));
                                    }
                                    aux2[(size_t)nu * nocc + jb] = s;
                                }
                            }
                        }
                        // Compute aux1[mu, jb] and accumulate nld(nu, mu) += w2 * aux2(nu, jb) * aux1(mu, jb)
                        for (int na = 0; na < nat; ++na) {
                            int nt = tmpl.ityp[na], nh_a = tmpl.nh[nt], ofs = tmpl.ofsbeta[na];
                            for (int ip = 0; ip < 3; ++ip) {
                                int mu = 3 * na + ip;
                                std::vector<double2> aux1(nocc, make_double2(0.0, 0.0));
                                for (int jb = 0; jb < nocc; ++jb) {
                                    double2 s = make_double2(0.0, 0.0);
                                    const double2* bq_a = becq_all_h.data() + ((size_t)ikq * nbnd + jb) * nkb + ofs;
                                    const double2* aq_a = alpq_all_h.data() + (((size_t)ip * N_k_tot + ikq) * nbnd + jb) * nkb + ofs;
                                    for (int ih = 0; ih < nh_a; ++ih) {
                                        int ikb = ofs + ih;
                                        s = cadd(s, cmul(cconj(aq_a[ih]), ps1[ikb]));
                                        s = cadd(s, cmul(cconj(bq_a[ih]), ps2[(size_t)ip * nkb + ikb]));
                                    }
                                    for (int nb = 0; nb < nat; ++nb) {
                                        int ntb = tmpl.ityp[nb], nh_b = tmpl.nh[ntb], ofs_b = tmpl.ofsbeta[nb];
                                        const double2* b1b = becq_all_h.data() + ((size_t)ik * nbnd + ib) * nkb + ofs_b;
                                        const double2* bqb = becq_all_h.data() + ((size_t)ikq * nbnd + jb) * nkb + ofs_b;
                                        for (int ih = 0; ih < nh_b; ++ih) {
                                            double2 psv = make_double2(0.0, 0.0);
                                            for (int jh = 0; jh < nh_b; ++jh) {
                                                double2 i2 = int2_h[((((size_t)iq * nat + na) * nat + nb) * 3 + ip) * nhm * nhm + jh * nhm + ih];
                                                psv = cadd(psv, cmul(i2, b1b[jh]));
                                            }
                                            s = cadd(s, cmul(cconj(bqb[ih]), psv));
                                        }
                                    }
                                    aux1[jb] = s;
                                }
                                for (int nu = 0; nu < nmodes; ++nu) {
                                    double2 acc = make_double2(0.0, 0.0);
                                    for (int jb = 0; jb < nocc; ++jb) {
                                        acc = cadd(acc, cmul(aux2[(size_t)nu * nocc + jb], aux1[jb]));
                                    }
                                    nld[(size_t)nu * nmodes + mu].x += w2 * acc.x;
                                    nld[(size_t)nu * nmodes + mu].y += w2 * acc.y;
                                }
                            }
                        }
                    }
                }
                for (int i = 0; i < nmodes * nmodes; ++i) {
                    dyn[i].x += nld[i].x;
                    dyn[i].y += nld[i].y;
                }
            }
            log_term("nldyn+us", p00, p03);

            // (6) dynmat_nlcc (when nlcc_any): dyn(nu_i, nu_j) += (omega/nnr) * <dvxc(nu_i) | drhoc(nu_j)>
            p00 = dyn[0].x; p03 = dyn[3].x;
            if (nlcc_any) {
                double w_d = omega * inv_Np;
                for (int nu_i = 0; nu_i < nmodes; ++nu_i) {
                    const double2* dvx = dvxc_nlcc_h.data() + (size_t)(iq * nmodes + nu_i) * nnr;
                    for (int nu_j = 0; nu_j < nmodes; ++nu_j) {
                        const double2* drc_j = drhoc_r_h.data() + (size_t)(iq * nmodes + nu_j) * nnr;
                        double re = 0.0, im = 0.0;
                        for (int ir = 0; ir < nnr; ++ir) {
                            re += dvx[ir].x * drc_j[ir].x + dvx[ir].y * drc_j[ir].y;
                            im += dvx[ir].x * drc_j[ir].y - dvx[ir].y * drc_j[ir].x;
                        }
                        dyn[(size_t)nu_i * nmodes + nu_j].x += w_d * re;
                        dyn[(size_t)nu_i * nmodes + nu_j].y += w_d * im;
                    }
                }
            }
            log_term("nlcc1", p00, p03);
            if (dbg && iq == 0) {
                fprintf(stderr, "[DFPT DBG] TOTAL D(0,0)=%+.8f  D(0,3)=%+.8f  ASR=%+.8f\n",
                        dyn[0].x, dyn[3].x, dyn[0].x + dyn[3].x);
            }

            // (7) Hermitize, mass-weight by AMU_RY, diagonalize -> exact phonon frequencies (cm^-1)!
            std::vector<double2> W((size_t)nmodes * nmodes);
            for (int i = 0; i < nmodes; ++i) {
                double mi = tmpl.amass[tmpl.ityp[i / 3]] * DFPT_AMU_RY;
                for (int j = 0; j < nmodes; ++j) {
                    double mj = tmpl.amass[tmpl.ityp[j / 3]] * DFPT_AMU_RY;
                    double inv_m = 1.0 / sqrt(mi * mj);
                    double2 dij = dyn[(size_t)i * nmodes + j];
                    double2 dji = dyn[(size_t)j * nmodes + i];
                    W[(size_t)i * nmodes + j] = make_double2(0.5 * (dij.x + dji.x) * inv_m,
                                                             0.5 * (dij.y - dji.y) * inv_m);
                }
            }
            std::vector<double> evals;
            dfpt_hermitian_eigenvalues(nmodes, W, evals);
            for (int m = 0; m < nmodes; ++m) {
                double ev = evals[m];
                double w_ry = (ev >= 0.0) ? sqrt(ev) : -sqrt(-ev);
                out_freqs_cm1[(size_t)iq * nmodes + m] = w_ry * DFPT_RY_TO_CMM1;
            }
            int q_conv = 1;
            for (int mu = 0; mu < nmodes; ++mu) if (!mode_conv_h[iq * nmodes + mu]) q_conv = 0;
            out_converged[iq] = q_conv;
            out_iters[iq] = q_iters_h[iq];
        }

        double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        for (int iq = 0; iq < n_q; ++iq) out_wall_s[iq] = wall;
        return 0;
    }
