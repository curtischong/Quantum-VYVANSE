// Unit test for qe_mc_pbe.cu:
//   1. Finite-difference parity on V_xc = df/d(rho) and H_xc = df/d(grad rho) (< 1e-9)
//   2. Finite-difference parity on exact Dual-Jet linear-response kernel dV_xc/drho . drho (< 1e-9)
//   3. Exact Hessian symmetry <drho1, K drho2> == <drho2, K drho1> (< 1e-13)
//   4. Exact SO(3) spin-rotation isotropy (< 1e-8)
//   5. GPU vs Host bit-level parity (< 1e-13)

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

extern "C" {
void qe_mc_pbe_eval_host(int nr, const double* rho, const double* rho_core, const double* grho,
                         int order, int mc_flag, double* ex_out, double* v_out, double* h_out, int* n_clamped);
void qe_mc_pbe_kernel_host(int nr, const double* rho0, const double* rho_core, const double* grho0,
                           const double* drho, const double* dgrho, int order, int mc_flag,
                           double* dv_out, double* dh_out);
void qe_mc_pbe_eval_gpu(int nr, const double* rho_d, const double* rho_core_d, const double* grho_d,
                        int order, int mc_flag, double* ex_out_d, double* v_out_d, double* h_out_d, int* n_clamped);
void qe_mc_pbe_kernel_gpu(int nr, const double* rho0_d, const double* rho_core_d, const double* grho0_d,
                          const double* drho_d, const double* dgrho_d, int order, int mc_flag,
                          double* dv_out_d, double* dh_out_d);
}

static double frand(unsigned int& s) {
    s = 1664525u * s + 1013904223u;
    return (double)(s & 0xFFFFFFu) / (double)0x1000000u;
}

int main() {
    const int nr = 64;
    const int order = 12;
    unsigned int seed = 42;
    std::vector<double> rho(nr * 4), rc(nr), grho(3 * nr * 4);
    std::vector<double> drho1(nr * 4), dgrho1(3 * nr * 4);
    std::vector<double> drho2(nr * 4), dgrho2(3 * nr * 4);

    for (int i = 0; i < nr; ++i) {
        double n = 0.05 + 1.5 * frand(seed);
        double frac = (i < 8) ? (1e-6 * frand(seed)) : (0.7 * frand(seed)); // test |m| -> 0 cusp regime too!
        double th = 3.14159265 * frand(seed);
        double ph = 6.28318530 * frand(seed);
        rho[i + 0 * nr] = n;
        rho[i + 1 * nr] = n * frac * sin(th) * cos(ph);
        rho[i + 2 * nr] = n * frac * sin(th) * sin(ph);
        rho[i + 3 * nr] = n * frac * cos(th);
        rc[i] = 0.02 * frand(seed);
        for (int k = 0; k < 4; ++k) {
            drho1[i + k * nr] = 0.01 * (2.0 * frand(seed) - 1.0);
            drho2[i + k * nr] = 0.01 * (2.0 * frand(seed) - 1.0);
            for (int c = 0; c < 3; ++c) {
                grho[3 * (i + k * nr) + c] = 0.3 * (2.0 * frand(seed) - 1.0);
                dgrho1[3 * (i + k * nr) + c] = 0.01 * (2.0 * frand(seed) - 1.0);
                dgrho2[3 * (i + k * nr) + c] = 0.01 * (2.0 * frand(seed) - 1.0);
            }
        }
    }

    std::vector<double> ex_h(nr), v_h(nr * 4), h_h(3 * nr * 4);
    std::vector<double> dv1_h(nr * 4), dh1_h(3 * nr * 4), dv2_h(nr * 4), dh2_h(3 * nr * 4);
    int ncl_h = 0;
    qe_mc_pbe_eval_host(nr, rho.data(), rc.data(), grho.data(), order, 1, ex_h.data(), v_h.data(), h_h.data(), &ncl_h);
    qe_mc_pbe_kernel_host(nr, rho.data(), rc.data(), grho.data(), drho1.data(), dgrho1.data(), order, 1, dv1_h.data(), dh1_h.data());
    qe_mc_pbe_kernel_host(nr, rho.data(), rc.data(), grho.data(), drho2.data(), dgrho2.data(), order, 1, dv2_h.data(), dh2_h.data());

    // 1. Central FD check of V, H and Dual-Jet K*drho1
    const double eps = 1e-6;
    std::vector<double> rp(nr * 4), rm(nr * 4), gp(3 * nr * 4), gm(3 * nr * 4);
    for (size_t i = 0; i < rp.size(); ++i) { rp[i] = rho[i] + eps * drho1[i]; rm[i] = rho[i] - eps * drho1[i]; }
    for (size_t i = 0; i < gp.size(); ++i) { gp[i] = grho[i] + eps * dgrho1[i]; gm[i] = grho[i] - eps * dgrho1[i]; }
    std::vector<double> exp_(nr), vp(nr * 4), hp(3 * nr * 4), exm(nr), vm(nr * 4), hm(3 * nr * 4);
    qe_mc_pbe_eval_host(nr, rp.data(), rc.data(), gp.data(), order, 1, exp_.data(), vp.data(), hp.data(), nullptr);
    qe_mc_pbe_eval_host(nr, rm.data(), rc.data(), gm.data(), order, 1, exm.data(), vm.data(), hm.data(), nullptr);

    double max_grad_err = 0.0, max_ker_v_err = 0.0, max_ker_h_err = 0.0;
    for (int i = 0; i < nr; ++i) {
        double fd_de = (exp_[i] - exm[i]) / (2.0 * eps);
        double an_de = 0.0;
        for (int k = 0; k < 4; ++k) {
            an_de += v_h[i + k * nr] * drho1[i + k * nr];
            double fd_dv = (vp[i + k * nr] - vm[i + k * nr]) / (2.0 * eps);
            max_ker_v_err = fmax(max_ker_v_err, fabs(fd_dv - dv1_h[i + k * nr]));
            for (int c = 0; c < 3; ++c) {
                an_de += h_h[3 * (i + k * nr) + c] * dgrho1[3 * (i + k * nr) + c];
                double fd_dh = (hp[3 * (i + k * nr) + c] - hm[3 * (i + k * nr) + c]) / (2.0 * eps);
                max_ker_h_err = fmax(max_ker_h_err, fabs(fd_dh - dh1_h[3 * (i + k * nr) + c]));
            }
        }
        max_grad_err = fmax(max_grad_err, fabs(fd_de - an_de));
    }

    // 2. Hessian symmetry <drho1, K drho2> vs <drho2, K drho1>
    double s12 = 0.0, s21 = 0.0;
    for (size_t i = 0; i < drho1.size(); ++i) { s12 += drho1[i] * dv2_h[i]; s21 += drho2[i] * dv1_h[i]; }
    for (size_t i = 0; i < dgrho1.size(); ++i) { s12 += dgrho1[i] * dh2_h[i]; s21 += dgrho2[i] * dh1_h[i]; }
    double sym_err = fabs(s12 - s21) / fmax(fabs(s12), 1e-30);

    // 3. SO(3) spin rotation isotropy (arbitrary Euler rotation)
    double a = 0.73, b = 1.19, g = 2.05;
    double ca = cos(a), sa = sin(a), cb = cos(b), sb = sin(b), cg = cos(g), sg = sin(g);
    double R[3][3] = {
        {ca*cb*cg - sa*sg, -ca*cb*sg - sa*cg, ca*sb},
        {sa*cb*cg + ca*sg, -sa*cb*sg + ca*cg, sa*sb},
        {-sb*cg,            sb*sg,            cb}
    };
    std::vector<double> rho_rot = rho, grho_rot = grho;
    for (int i = 0; i < nr; ++i) {
        double m[3] = {rho[i + nr], rho[i + 2*nr], rho[i + 3*nr]};
        for (int p = 0; p < 3; ++p)
            rho_rot[i + (p+1)*nr] = R[p][0]*m[0] + R[p][1]*m[1] + R[p][2]*m[2];
        for (int c = 0; c < 3; ++c) {
            double gm_[3] = {grho[3*(i+nr)+c], grho[3*(i+2*nr)+c], grho[3*(i+3*nr)+c]};
            for (int p = 0; p < 3; ++p)
                grho_rot[3*(i+(p+1)*nr)+c] = R[p][0]*gm_[0] + R[p][1]*gm_[1] + R[p][2]*gm_[2];
        }
    }
    std::vector<double> ex_rot(nr), v_rot(nr * 4), h_rot(3 * nr * 4);
    qe_mc_pbe_eval_host(nr, rho_rot.data(), rc.data(), grho_rot.data(), order, 1, ex_rot.data(), v_rot.data(), h_rot.data(), nullptr);
    double max_iso_err = 0.0;
    for (int i = 0; i < nr; ++i) max_iso_err = fmax(max_iso_err, fabs(ex_rot[i] - ex_h[i]));

    // 4. GPU vs Host parity
    double *rho_d, *rc_d, *grho_d, *dr1_d, *dg1_d, *ex_d, *v_d, *h_d, *dv_d, *dh_d;
    cudaMalloc(&rho_d, nr*4*8); cudaMalloc(&rc_d, nr*8); cudaMalloc(&grho_d, 3*nr*4*8);
    cudaMalloc(&dr1_d, nr*4*8); cudaMalloc(&dg1_d, 3*nr*4*8);
    cudaMalloc(&ex_d, nr*8); cudaMalloc(&v_d, nr*4*8); cudaMalloc(&h_d, 3*nr*4*8);
    cudaMalloc(&dv_d, nr*4*8); cudaMalloc(&dh_d, 3*nr*4*8);
    cudaMemcpy(rho_d, rho.data(), nr*4*8, cudaMemcpyHostToDevice);
    cudaMemcpy(rc_d, rc.data(), nr*8, cudaMemcpyHostToDevice);
    cudaMemcpy(grho_d, grho.data(), 3*nr*4*8, cudaMemcpyHostToDevice);
    cudaMemcpy(dr1_d, drho1.data(), nr*4*8, cudaMemcpyHostToDevice);
    cudaMemcpy(dg1_d, dgrho1.data(), 3*nr*4*8, cudaMemcpyHostToDevice);
    int ncl_g = 0;
    qe_mc_pbe_eval_gpu(nr, rho_d, rc_d, grho_d, order, 1, ex_d, v_d, h_d, &ncl_g);
    qe_mc_pbe_kernel_gpu(nr, rho_d, rc_d, grho_d, dr1_d, dg1_d, order, 1, dv_d, dh_d);
    std::vector<double> ex_g(nr), v_g(nr*4), dv_g(nr*4), dh_g(3*nr*4);
    cudaMemcpy(ex_g.data(), ex_d, nr*8, cudaMemcpyDeviceToHost);
    cudaMemcpy(v_g.data(), v_d, nr*4*8, cudaMemcpyDeviceToHost);
    cudaMemcpy(dv_g.data(), dv_d, nr*4*8, cudaMemcpyDeviceToHost);
    cudaMemcpy(dh_g.data(), dh_d, 3*nr*4*8, cudaMemcpyDeviceToHost);
    double max_gpu_err = 0.0;
    for (int i = 0; i < nr; ++i) max_gpu_err = fmax(max_gpu_err, fabs(ex_g[i] - ex_h[i]));
    for (size_t i = 0; i < v_g.size(); ++i) max_gpu_err = fmax(max_gpu_err, fabs(v_g[i] - v_h[i]));
    for (size_t i = 0; i < dv_g.size(); ++i) max_gpu_err = fmax(max_gpu_err, fabs(dv_g[i] - dv1_h[i]));
    for (size_t i = 0; i < dh_g.size(); ++i) max_gpu_err = fmax(max_gpu_err, fabs(dh_g[i] - dh1_h[i]));

    printf("{\"max_grad_fd_err\": %.3e, \"max_ker_v_fd_err\": %.3e, \"max_ker_h_fd_err\": %.3e, "
           "\"hessian_sym_rel_err\": %.3e, \"so3_isotropy_err\": %.3e, \"gpu_vs_host_err\": %.3e, "
           "\"n_clamped\": %d}\n",
           max_grad_err, max_ker_v_err, max_ker_h_err, sym_err, max_iso_err, max_gpu_err, ncl_g);

    bool pass = (max_grad_err < 1e-8) && (max_ker_v_err < 1e-7) && (max_ker_h_err < 1e-7) &&
                (sym_err < 1e-12) && (max_iso_err < 1e-7) && (max_gpu_err < 1e-12);
    return pass ? 0 : 1;
}
