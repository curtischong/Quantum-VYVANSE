// ============================================================================
// Quantum-VYVANSE True Tensor-Batched Kohn-Sham DFT Engine (Explicit Batch Dim B)
// ============================================================================
// Executes B independent DFT systems simultaneously inside ONE CUDA context
// on 1 GPU using explicit [B, ...] GPU tensors across the ENTIRE SCF stack:
//   - Batched 3D cuFFT (cufftPlanMany over B * nks * m * npol)
//   - Batched Nonlocal V_NL & Davidson GEMMs (cublasZgemmStridedBatched)
//   - Batched Hermitian Eigensolver (cusolverDnZheevjBatched / cusolverDnXsyevBatched)
//   - Batched Weights & Fermi-level bisection (fd / mv / mp / gauss / fixed)
//   - Batched sum_band + exact G-space crystal/magnetic sym_rho
//   - Batched v_of_rho: Hartree + exact QE LDA (PW92) & GGA (PBE/PBEsol) + NLCC
//   - Batched Kerker-preconditioned Broyden mixer with per-slot dr2[B]
//   - TorchSim-style InFlight hot-swapping directly on the B batch axis
//   - GPU-native batched perturbation from a single template (tau[B], angles[B])
//
// Build:
//   nvcc -O3 -std=c++17 -arch=sm_90 -shared -Xcompiler -fPIC \
//        vyvanse_batched_scf.cu -o libvyvanse_batched.so \
//        -lcufft -lcublas -lcusolver
// ============================================================================

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cufft.h>
#include <cusolverDn.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace vyv_batch {

constexpr double PI = 3.141592653589793238462643383279502884;
constexpr double TPI = 2.0 * PI;
constexpr double FPI = 4.0 * PI;
constexpr double E2 = 2.0;  // Hartree -> Rydberg
constexpr double RY_TO_EV = 13.605693122994;

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t _e = (call);                                               \
        if (_e != cudaSuccess) {                                               \
            fprintf(stderr, "[vyv_batch] CUDA error %s:%d: %s\n", __FILE__,    \
                    __LINE__, cudaGetErrorString(_e));                         \
            return -1;                                                         \
        }                                                                      \
    } while (0)

#define CUDA_CHECK_VOID(call)                                                  \
    do {                                                                       \
        cudaError_t _e = (call);                                               \
        if (_e != cudaSuccess) {                                               \
            fprintf(stderr, "[vyv_batch] CUDA error %s:%d: %s\n", __FILE__,    \
                    __LINE__, cudaGetErrorString(_e));                         \
            std::abort();                                                      \
        }                                                                      \
    } while (0)

#define CUBLAS_CHECK_VOID(call)                                                \
    do {                                                                       \
        cublasStatus_t _s = (call);                                            \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                     \
            fprintf(stderr, "[vyv_batch] cuBLAS error %s:%d: %d\n", __FILE__,  \
                    __LINE__, (int)_s);                                        \
            std::abort();                                                      \
        }                                                                      \
    } while (0)

#define CUFFT_CHECK_VOID(call)                                                 \
    do {                                                                       \
        cufftResult _r = (call);                                               \
        if (_r != CUFFT_SUCCESS) {                                             \
            fprintf(stderr, "[vyv_batch] cuFFT error %s:%d: %d\n", __FILE__,   \
                    __LINE__, (int)_r);                                        \
            std::abort();                                                      \
        }                                                                      \
    } while (0)

#define CUSOLVER_CHECK_VOID(call)                                              \
    do {                                                                       \
        cusolverStatus_t _s = (call);                                          \
        if (_s != CUSOLVER_STATUS_SUCCESS) {                                   \
            fprintf(stderr, "[vyv_batch] cuSOLVER error %s:%d: %d\n",          \
                    __FILE__, __LINE__, (int)_s);                              \
            std::abort();                                                      \
        }                                                                      \
    } while (0)

// ============================================================================
// 1. VYV1 Binary State Structure (matches patches/qe_batch_export.f90)
// ============================================================================
struct HostSystemState {
    // Grid & dimensions
    int nr1 = 0, nr2 = 0, nr3 = 0, nr1x = 0, nr2x = 0, nr3x = 0, nnr = 0;
    int nr1s = 0, nr2s = 0, nr3s = 0, nr1xs = 0, nr2xs = 0, nr3xs = 0, nnr_s = 0;
    int ngm = 0, ngms = 0, gstart = 2, ngl = 0;
    int nat = 0, nsp = 0, nspin = 1, npol = 1, domag = 0, noncolin = 0, lspinorb = 0;
    int okvan = 0, gamma_only = 0, doublegrid = 0;
    int nks = 0, npwx = 0, nbnd = 0, nkb = 0, nhm = 0;
    int lgauss = 0, ngauss = 0, niter = 100, nmix = 8, nsym = 1;
    int iexch = 1, icorr = 4, igcx = 3, igcc = 4, is_hybrid = 0, colin_mag = 0, lsign = 0;

    // Scalars & cell
    double alat = 1.0, omega = 1.0, tpiba = 1.0, tpiba2 = 1.0;
    double nelec = 0.0, degauss = 0.0, conv_thr = 1e-8, mixing_beta = 0.7;
    double ewld = 0.0, ecutwfc = 50.0, ecutrho = 200.0, gcutm = 10.0;
    double at[9] = {};  // col-major 3x3: at[col*3 + row]
    double bg[9] = {};  // col-major 3x3: bg[col*3 + row]
    double ux[3] = {0.0, 0.0, 1.0};

    // Arrays
    std::vector<int32_t> ityp;      // [nat] 0-based
    std::vector<int32_t> nh;        // [nsp]
    std::vector<int32_t> ofsbeta;   // [nat] 0-based
    std::vector<double> zv;         // [nsp]
    std::vector<double> tau;        // [nat * 3]
    std::vector<int32_t> nlcc_flag; // [nsp]
    std::vector<double> vloc_at;    // [nsp * ngl] (Fortran (ngl, nsp))
    std::vector<double> rhocg_at;   // [nsp * ngl] (Fortran (ngl, nsp))
    std::vector<double> rhoat_at;   // [nsp * ngl] atomic charge / omega (VYV4, for forces)
    std::vector<int32_t> igtongl;   // [ngm] 0-based
    std::vector<double> g;          // [ngm * 3]
    std::vector<double> gg;         // [ngm]
    std::vector<int32_t> mill;      // [ngm * 3]
    std::vector<int32_t> ngk;       // [nks]
    std::vector<int32_t> isk;       // [nks] 0-based
    std::vector<double> xk;         // [nks * 3]
    std::vector<double> wk;         // [nks]
    std::vector<int32_t> igk_k;     // [nks * npwx] 0-based
    std::vector<double> vltot;      // [nnr]
    std::vector<double> rho_core;   // [nnr]
    std::vector<double2> rhog_core; // [ngm]
    std::vector<double> rho_r;      // [nspin * nnr]
    std::vector<double2> rho_g;     // [nspin * ngm]
    std::vector<double> vrs;        // [nspin * nnr_s]
    std::vector<double2> deeq_nc;   // [4 * nat * nhm * nhm] if noncolin
    std::vector<double> deeq;       // [nspin * nat * nhm * nhm] if !noncolin
    std::vector<double2> vkb_sp;    // [nks * nsp * nhm * npwx]
    std::vector<double2> evc;       // [nks * nbnd * npol * npwx]

    // Symmetry ops
    std::vector<int32_t> sym_s;     // [nsym * 9]
    std::vector<int32_t> sym_invs;  // [nsym] 0-based
    std::vector<double> sym_ft;     // [nsym * 3]
    std::vector<int32_t> sym_trev;  // [nsym]
    std::vector<int32_t> sym_isinv; // [nsym]

    // Optional USPP tables (VYV2, when okvan == 1)
    int lmaxq = 0, nbetam = 0, nlx = 0, nqxq = 0, nb_tri = 0, nh_tri = 0, mx_lpl = 0, ap_n1 = 0;
    double dq = 0.01;
    std::vector<int32_t> tvanp;      // [nsp]
    std::vector<double> dvan;        // [nsp * nhm * nhm]
    std::vector<double> qq_nt;       // [nsp * nhm * nhm]
    std::vector<double2> dvan_so;    // [nsp * 4 * nhm * nhm] if lspinorb
    std::vector<double2> qq_so;      // [nsp * 4 * nhm * nhm] if lspinorb
    std::vector<int32_t> indv;       // [nsp * nhm] 0-based
    std::vector<int32_t> nhtol;      // [nsp * nhm]
    std::vector<int32_t> nhtolm;     // [nsp * nhm] 0-based
    std::vector<int32_t> lpx;        // [nlx * nlx]
    std::vector<int32_t> lpl;        // [mx_lpl * nlx * nlx] 0-based
    std::vector<double> ap;          // [nlx * nlx * ap_n1]
    std::vector<double> tab_qrad;    // [nsp * lmaxq * nb_tri * nqxq]
    std::vector<double2> qgm0;       // [nsp * nh_tri * ngm]

    // Optional Hybrid EXX tables (VYV2, when is_hybrid == 1)
    int nq1 = 1, nq2 = 1, nq3 = 1, nqs = 1, nkqs = 0;
    int x_gamma_extrap = 1, use_regularization = 1;
    double exx_fraction = 0.0, erfc_scrlen = 0.0, erf_scrlen = 0.0;
    double yukawa = 0.0, gau_scrlen = 0.0, exxdiv = 0.0, grid_factor = 1.0;
    std::vector<double> xkq;         // [nkqs * 3]
    std::vector<int32_t> index_xkq;  // [nqs * nks] (Fortran (nks, nqs)) 0-based
    std::vector<int32_t> index_xk;   // [nkqs] 0-based
    std::vector<int32_t> index_sym;  // [nkqs] signed 1-based (+isym or -isym)
    std::vector<int32_t> rir;        // [nsym * nnr] 0-based (on EXX grid dfftp!)
    std::vector<double2> d_spin;     // [nsym * 4] if noncolin
    std::vector<int32_t> irt;        // [nat * nsym] if okvan && is_hybrid
    std::vector<double> d1, d2, d3;  // Wigner D-matrices if okvan && is_hybrid

    // Optional DFPT Metadata & Radial Tables (VYV3)
    int nk1 = 0, nk2 = 0, nk3 = 0, k1_off = 0, k2_off = 0, k3_off = 0;
    int lmaxkb = 0, dfpt_nbetam = 0, nqx_beta = 0, nqx_vloc = 0, nqx_rhc = 0, dfpt_nlcc_any = 0;
    double dfpt_dq = 0.01;
    std::vector<double> amass;       // [nsp] (AMU)
    std::vector<int32_t> nbeta_nt;   // [nsp]
    std::vector<int32_t> dfpt_indv;  // [nsp * nhm] 0-based
    std::vector<int32_t> dfpt_nhtol; // [nsp * nhm]
    std::vector<int32_t> dfpt_nhtolm;// [nsp * nhm] 0-based
    std::vector<double> tab_beta;    // [nsp * dfpt_nbetam * nqx_beta]
    std::vector<double> tab_vloc;    // [nsp * (nqx_vloc + 1)]
    std::vector<double> tab_rhc;     // [nsp * nqx_rhc] if dfpt_nlcc_any
    std::vector<double> dpqq;        // [nsp * 3 * nhm * nhm] if okvan

    // Precomputed G-space symmetry maps (for fast GPU sym_rho)
    std::vector<int32_t> sym_irot_g; // [nsym * ngm]: index isg = S^{-1}(G)
    std::vector<double> sym_mag_mat; // [nsym * 9]: 3x3 Cartesian spin rotation for S^{-1}
    std::vector<double2> sym_phase;  // [nsym * ngm]: exp(-2pi i G_isg . ft_cart(ns))

    // Precomputed 3D FFT index maps
    std::vector<int32_t> g_idx3d;    // [ngm] -> idx in [0..nnr)
    std::vector<int32_t> g_idx3d_s;  // [ngms] -> idx in [0..nnr_s)
    std::vector<int32_t> igk_idx3d;  // [nks * npwx] -> idx in [0..nnr_s)
    std::vector<int32_t> igk_idx3d_p;// [nks * npwx] -> idx in [0..nnr) (for EXX on dfftp!)
    std::vector<double> g2kin;       // [nks * npwx]
};

// Run fn(i) for i in [0, n) on up to 16 host threads
template <typename F>
static void parallel_for(int n, F fn) {
    std::atomic<int> next{0};
    auto work = [&] { for (int i; (i = next.fetch_add(1)) < n;) fn(i); };
    int n_threads = std::min({n, 16, std::max(1, (int)std::thread::hardware_concurrency())});
    std::vector<std::thread> pool;
    for (int t = 1; t < n_threads; ++t) pool.emplace_back(work);
    work();
    for (auto& th : pool) th.join();
}

// FFT index maps (and g2kin) of the current nr* boxes
static void build_grid_maps(HostSystemState& st) {
    st.g_idx3d.resize(st.ngm);
    for (int ig = 0; ig < st.ngm; ++ig) {
        int m1 = st.mill[3 * ig + 0];
        int m2 = st.mill[3 * ig + 1];
        int m3 = st.mill[3 * ig + 2];
        int i1 = (m1 >= 0) ? m1 : (m1 + st.nr1);
        int i2 = (m2 >= 0) ? m2 : (m2 + st.nr2);
        int i3 = (m3 >= 0) ? m3 : (m3 + st.nr3);
        st.g_idx3d[ig] = i1 + st.nr1x * (i2 + st.nr2x * i3);
    }
    st.g_idx3d_s.resize(st.ngms);
    for (int ig = 0; ig < st.ngms; ++ig) {
        int m1 = st.mill[3 * ig + 0];
        int m2 = st.mill[3 * ig + 1];
        int m3 = st.mill[3 * ig + 2];
        int i1 = (m1 >= 0) ? m1 : (m1 + st.nr1s);
        int i2 = (m2 >= 0) ? m2 : (m2 + st.nr2s);
        int i3 = (m3 >= 0) ? m3 : (m3 + st.nr3s);
        st.g_idx3d_s[ig] = i1 + st.nr1xs * (i2 + st.nr2xs * i3);
    }

    st.igk_idx3d.resize((size_t)st.nks * st.npwx, 0);
    st.igk_idx3d_p.resize((size_t)st.nks * st.npwx, 0);
    st.g2kin.resize((size_t)st.nks * st.npwx, 0.0);
    for (int ik = 0; ik < st.nks; ++ik) {
        int npw = st.ngk[ik];
        double qx = st.xk[3 * ik + 0];
        double qy = st.xk[3 * ik + 1];
        double qz = st.xk[3 * ik + 2];
        for (int i = 0; i < npw; ++i) {
            int ig = st.igk_k[(size_t)ik * st.npwx + i];
            int m1 = st.mill[3 * ig + 0];
            int m2 = st.mill[3 * ig + 1];
            int m3 = st.mill[3 * ig + 2];
            int i1 = (m1 >= 0) ? m1 : (m1 + st.nr1s);
            int i2 = (m2 >= 0) ? m2 : (m2 + st.nr2s);
            int i3 = (m3 >= 0) ? m3 : (m3 + st.nr3s);
            st.igk_idx3d[(size_t)ik * st.npwx + i] = i1 + st.nr1xs * (i2 + st.nr2xs * i3);
            st.igk_idx3d_p[(size_t)ik * st.npwx + i] = st.g_idx3d[ig];
            double kx = qx + st.g[3 * ig + 0];
            double ky = qy + st.g[3 * ig + 1];
            double kz = qz + st.g[3 * ig + 2];
            st.g2kin[(size_t)ik * st.npwx + i] = (kx * kx + ky * ky + kz * kz) * st.tpiba2;
        }
    }
}

static bool load_vyv1_file(const char* path, HostSystemState& st) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    auto rd = [&](void* dst, size_t bytes) -> bool {
        if (bytes == 0) return true;
        return static_cast<bool>(f.read(reinterpret_cast<char*>(dst), bytes));
    };

    int32_t hi[48];
    double hd[36];
    if (!rd(hi, sizeof(hi)) || !rd(hd, sizeof(hd))) return false;
    int fmt_ver = hi[1];
    if (hi[0] != 0x56595631 || fmt_ver < 1 || fmt_ver > 4) return false;

    st.nr1 = hi[2];  st.nr2 = hi[3];  st.nr3 = hi[4];
    st.nr1x = hi[5]; st.nr2x = hi[6]; st.nr3x = hi[7]; st.nnr = hi[8];
    st.nr1s = hi[9]; st.nr2s = hi[10]; st.nr3s = hi[11];
    st.nr1xs = hi[12]; st.nr2xs = hi[13]; st.nr3xs = hi[14]; st.nnr_s = hi[15];
    st.ngm = hi[16]; st.ngms = hi[17]; st.gstart = hi[18]; st.ngl = hi[19];
    st.nat = hi[20]; st.nsp = hi[21]; st.nspin = hi[22]; st.npol = hi[23];
    st.domag = hi[24]; st.noncolin = hi[25]; st.lspinorb = hi[26];
    st.okvan = hi[27]; st.gamma_only = hi[28]; st.doublegrid = hi[29];
    st.nks = hi[30]; st.npwx = hi[31]; st.nbnd = hi[32]; st.nkb = hi[33]; st.nhm = hi[34];
    st.lgauss = hi[35]; st.ngauss = hi[36]; st.niter = hi[37]; st.nmix = hi[38]; st.nsym = hi[39];
    st.iexch = hi[40]; st.icorr = hi[41]; st.igcx = hi[42]; st.igcc = hi[43];
    st.is_hybrid = hi[44]; st.colin_mag = hi[45]; st.lsign = hi[46];

    st.alat = hd[0]; st.omega = hd[1]; st.tpiba = hd[2]; st.tpiba2 = hd[3];
    st.nelec = hd[4]; st.degauss = hd[5]; st.conv_thr = hd[6]; st.mixing_beta = hd[7];
    st.ewld = hd[8]; st.ecutwfc = hd[9]; st.ecutrho = hd[10]; st.gcutm = hd[11];
    memcpy(st.at, hd + 12, 9 * sizeof(double));
    memcpy(st.bg, hd + 21, 9 * sizeof(double));
    memcpy(st.ux, hd + 30, 3 * sizeof(double));

    st.ityp.resize(st.nat);
    st.nh.resize(st.nsp);
    st.ofsbeta.resize(st.nat);
    st.zv.resize(st.nsp);
    st.tau.resize((size_t)st.nat * 3);
    st.nlcc_flag.resize(st.nsp);
    st.vloc_at.resize((size_t)st.ngl * st.nsp);
    st.rhocg_at.resize((size_t)st.ngl * st.nsp);
    st.igtongl.resize(st.ngm);
    st.g.resize((size_t)st.ngm * 3);
    st.gg.resize(st.ngm);
    st.mill.resize((size_t)st.ngm * 3);
    st.ngk.resize(st.nks);
    st.isk.resize(st.nks);
    st.xk.resize((size_t)st.nks * 3);
    st.wk.resize(st.nks);
    st.igk_k.resize((size_t)st.nks * st.npwx);
    st.vltot.resize(st.nnr);
    st.rho_core.resize(st.nnr);
    st.rhog_core.resize(st.ngm);
    st.rho_r.resize((size_t)st.nnr * st.nspin);
    st.rho_g.resize((size_t)st.ngm * st.nspin);
    st.vrs.resize((size_t)st.nnr_s * st.nspin);

    if (!rd(st.ityp.data(), st.ityp.size() * sizeof(int32_t))) return false;
    if (!rd(st.nh.data(), st.nh.size() * sizeof(int32_t))) return false;
    if (!rd(st.ofsbeta.data(), st.ofsbeta.size() * sizeof(int32_t))) return false;
    if (!rd(st.zv.data(), st.zv.size() * sizeof(double))) return false;
    if (!rd(st.tau.data(), st.tau.size() * sizeof(double))) return false;
    if (!rd(st.nlcc_flag.data(), st.nlcc_flag.size() * sizeof(int32_t))) return false;
    if (!rd(st.vloc_at.data(), st.vloc_at.size() * sizeof(double))) return false;
    if (!rd(st.rhocg_at.data(), st.rhocg_at.size() * sizeof(double))) return false;
    if (!rd(st.igtongl.data(), st.igtongl.size() * sizeof(int32_t))) return false;
    if (!rd(st.g.data(), st.g.size() * sizeof(double))) return false;
    if (!rd(st.gg.data(), st.gg.size() * sizeof(double))) return false;
    if (!rd(st.mill.data(), st.mill.size() * sizeof(int32_t))) return false;
    if (!rd(st.ngk.data(), st.ngk.size() * sizeof(int32_t))) return false;
    if (!rd(st.isk.data(), st.isk.size() * sizeof(int32_t))) return false;
    if (!rd(st.xk.data(), st.xk.size() * sizeof(double))) return false;
    if (!rd(st.wk.data(), st.wk.size() * sizeof(double))) return false;
    if (!rd(st.igk_k.data(), st.igk_k.size() * sizeof(int32_t))) return false;
    if (!rd(st.vltot.data(), st.vltot.size() * sizeof(double))) return false;
    if (!rd(st.rho_core.data(), st.rho_core.size() * sizeof(double))) return false;
    if (!rd(st.rhog_core.data(), st.rhog_core.size() * sizeof(double2))) return false;
    if (!rd(st.rho_r.data(), st.rho_r.size() * sizeof(double))) return false;
    if (!rd(st.rho_g.data(), st.rho_g.size() * sizeof(double2))) return false;
    if (!rd(st.vrs.data(), st.vrs.size() * sizeof(double))) return false;

    if (st.noncolin) {
        st.deeq_nc.resize((size_t)st.nhm * st.nhm * st.nat * 4);
        if (!rd(st.deeq_nc.data(), st.deeq_nc.size() * sizeof(double2))) return false;
    } else {
        st.deeq.resize((size_t)st.nhm * st.nhm * st.nat * st.nspin);
        if (!rd(st.deeq.data(), st.deeq.size() * sizeof(double))) return false;
    }

    if (st.nkb > 0) {
        st.vkb_sp.resize((size_t)st.nks * st.nsp * st.nhm * st.npwx);
        if (!rd(st.vkb_sp.data(), st.vkb_sp.size() * sizeof(double2))) return false;
    }

    st.evc.resize((size_t)st.nks * st.nbnd * st.npol * st.npwx);
    if (!rd(st.evc.data(), st.evc.size() * sizeof(double2))) return false;

    if (st.nsym > 1) {
        st.sym_s.resize((size_t)st.nsym * 9);
        st.sym_invs.resize(st.nsym);
        st.sym_ft.resize((size_t)st.nsym * 3);
        st.sym_trev.resize(st.nsym);
        st.sym_isinv.resize(st.nsym);
        if (!rd(st.sym_s.data(), st.sym_s.size() * sizeof(int32_t))) return false;
        if (!rd(st.sym_invs.data(), st.sym_invs.size() * sizeof(int32_t))) return false;
        if (!rd(st.sym_ft.data(), st.sym_ft.size() * sizeof(double))) return false;
        if (!rd(st.sym_trev.data(), st.sym_trev.size() * sizeof(int32_t))) return false;
        if (!rd(st.sym_isinv.data(), st.sym_isinv.size() * sizeof(int32_t))) return false;
    }

    if (fmt_ver >= 2 && st.okvan) {
        int32_t us_hdr[8];
        if (!rd(us_hdr, sizeof(us_hdr))) return false;
        st.lmaxq  = us_hdr[0]; st.nbetam = us_hdr[1]; st.nlx    = us_hdr[2];
        st.nqxq   = us_hdr[3]; st.nb_tri = us_hdr[4]; st.nh_tri = us_hdr[5];
        st.mx_lpl = us_hdr[6]; st.ap_n1  = us_hdr[7];
        if (!rd(&st.dq, sizeof(double))) return false;
        st.tvanp.resize(st.nsp);
        st.dvan.resize((size_t)st.nhm * st.nhm * st.nsp);
        st.qq_nt.resize((size_t)st.nhm * st.nhm * st.nsp);
        if (!rd(st.tvanp.data(), st.tvanp.size() * sizeof(int32_t))) return false;
        if (!rd(st.dvan.data(), st.dvan.size() * sizeof(double))) return false;
        if (!rd(st.qq_nt.data(), st.qq_nt.size() * sizeof(double))) return false;
        if (st.lspinorb) {
            st.dvan_so.resize((size_t)st.nhm * st.nhm * 4 * st.nsp);
            st.qq_so.resize((size_t)st.nhm * st.nhm * 4 * st.nsp);
            if (!rd(st.dvan_so.data(), st.dvan_so.size() * sizeof(double2))) return false;
            if (!rd(st.qq_so.data(), st.qq_so.size() * sizeof(double2))) return false;
        }
        st.indv.resize((size_t)st.nhm * st.nsp);
        st.nhtol.resize((size_t)st.nhm * st.nsp);
        st.nhtolm.resize((size_t)st.nhm * st.nsp);
        st.lpx.resize((size_t)st.nlx * st.nlx);
        st.lpl.resize((size_t)st.nlx * st.nlx * st.mx_lpl);
        st.ap.resize((size_t)st.ap_n1 * st.nlx * st.nlx);
        st.tab_qrad.resize((size_t)st.nqxq * st.nb_tri * st.lmaxq * st.nsp);
        st.qgm0.resize((size_t)st.ngm * st.nh_tri * st.nsp);
        if (!rd(st.indv.data(), st.indv.size() * sizeof(int32_t))) return false;
        if (!rd(st.nhtol.data(), st.nhtol.size() * sizeof(int32_t))) return false;
        if (!rd(st.nhtolm.data(), st.nhtolm.size() * sizeof(int32_t))) return false;
        if (!rd(st.lpx.data(), st.lpx.size() * sizeof(int32_t))) return false;
        if (!rd(st.lpl.data(), st.lpl.size() * sizeof(int32_t))) return false;
        if (!rd(st.ap.data(), st.ap.size() * sizeof(double))) return false;
        if (!rd(st.tab_qrad.data(), st.tab_qrad.size() * sizeof(double))) return false;
        if (!rd(st.qgm0.data(), st.qgm0.size() * sizeof(double2))) return false;
    }

    if (fmt_ver >= 2 && st.is_hybrid) {
        int32_t eh_i[8];
        double eh_d[8];
        if (!rd(eh_i, sizeof(eh_i)) || !rd(eh_d, sizeof(eh_d))) return false;
        st.nq1 = eh_i[0]; st.nq2 = eh_i[1]; st.nq3 = eh_i[2];
        st.nqs = eh_i[3]; st.nkqs = eh_i[4];
        st.x_gamma_extrap = eh_i[5]; st.use_regularization = eh_i[6];
        st.exx_fraction = eh_d[0]; st.erfc_scrlen = eh_d[1]; st.erf_scrlen = eh_d[2];
        st.yukawa = eh_d[3]; st.gau_scrlen = eh_d[4]; st.exxdiv = eh_d[5]; st.grid_factor = eh_d[6];
        st.xkq.resize((size_t)st.nkqs * 3);
        st.index_xkq.resize((size_t)st.nks * st.nqs);
        st.index_xk.resize(st.nkqs);
        st.index_sym.resize(st.nkqs);
        st.rir.resize((size_t)st.nnr * st.nsym);
        if (!rd(st.xkq.data(), st.xkq.size() * sizeof(double))) return false;
        if (!rd(st.index_xkq.data(), st.index_xkq.size() * sizeof(int32_t))) return false;
        if (!rd(st.index_xk.data(), st.index_xk.size() * sizeof(int32_t))) return false;
        if (!rd(st.index_sym.data(), st.index_sym.size() * sizeof(int32_t))) return false;
        if (!rd(st.rir.data(), st.rir.size() * sizeof(int32_t))) return false;
        if (st.noncolin) {
            st.d_spin.resize((size_t)4 * st.nsym);
            if (!rd(st.d_spin.data(), st.d_spin.size() * sizeof(double2))) return false;
        }
        if (st.okvan) {
            st.irt.resize((size_t)st.nsym * st.nat);
            st.d1.resize((size_t)9 * st.nsym);
            st.d2.resize((size_t)25 * st.nsym);
            st.d3.resize((size_t)49 * st.nsym);
            if (!rd(st.irt.data(), st.irt.size() * sizeof(int32_t))) return false;
            if (!rd(st.d1.data(), st.d1.size() * sizeof(double))) return false;
            if (!rd(st.d2.data(), st.d2.size() * sizeof(double))) return false;
            if (!rd(st.d3.data(), st.d3.size() * sizeof(double))) return false;
        }
    }

    if (fmt_ver >= 3) {
        int32_t dh_i[16];
        if (!rd(dh_i, sizeof(dh_i))) return false;
        st.nk1 = dh_i[0]; st.nk2 = dh_i[1]; st.nk3 = dh_i[2];
        st.k1_off = dh_i[3]; st.k2_off = dh_i[4]; st.k3_off = dh_i[5];
        st.lmaxkb = dh_i[6]; st.dfpt_nbetam = dh_i[7];
        st.nqx_beta = dh_i[8]; st.nqx_vloc = dh_i[9];
        st.nqx_rhc = dh_i[10]; st.dfpt_nlcc_any = dh_i[11];
        if (!rd(&st.dfpt_dq, sizeof(double))) return false;
        st.amass.resize(st.nsp);
        st.nbeta_nt.resize(st.nsp);
        if (!rd(st.amass.data(), st.amass.size() * sizeof(double))) return false;
        if (!rd(st.nbeta_nt.data(), st.nbeta_nt.size() * sizeof(int32_t))) return false;
        if (st.nhm > 0) {
            st.dfpt_indv.resize((size_t)st.nhm * st.nsp);
            st.dfpt_nhtol.resize((size_t)st.nhm * st.nsp);
            st.dfpt_nhtolm.resize((size_t)st.nhm * st.nsp);
            if (!rd(st.dfpt_indv.data(), st.dfpt_indv.size() * sizeof(int32_t))) return false;
            if (!rd(st.dfpt_nhtol.data(), st.dfpt_nhtol.size() * sizeof(int32_t))) return false;
            if (!rd(st.dfpt_nhtolm.data(), st.dfpt_nhtolm.size() * sizeof(int32_t))) return false;
        }
        if (st.nkb > 0 && st.dfpt_nbetam > 0) {
            st.tab_beta.resize((size_t)st.nqx_beta * st.dfpt_nbetam * st.nsp);
            if (!rd(st.tab_beta.data(), st.tab_beta.size() * sizeof(double))) return false;
        }
        st.tab_vloc.resize((size_t)(st.nqx_vloc + 1) * st.nsp);
        if (!rd(st.tab_vloc.data(), st.tab_vloc.size() * sizeof(double))) return false;
        if (st.dfpt_nlcc_any && st.nqx_rhc > 0) {
            st.tab_rhc.resize((size_t)st.nqx_rhc * st.nsp);
            if (!rd(st.tab_rhc.data(), st.tab_rhc.size() * sizeof(double))) return false;
        }
        if (st.okvan) {
            st.dpqq.resize((size_t)st.nhm * st.nhm * 3 * st.nsp);
            if (!rd(st.dpqq.data(), st.dpqq.size() * sizeof(double))) return false;
        }
    }

    if (fmt_ver >= 4) {
        st.rhoat_at.resize((size_t)st.ngl * st.nsp);
        if (!rd(st.rhoat_at.data(), st.rhoat_at.size() * sizeof(double))) return false;
    }

    int32_t end_magic = 0;
    int32_t expect_end = 0x454E4430 + fmt_ver;  // 'END1' .. 'END4'
    if (!rd(&end_magic, sizeof(end_magic)) || end_magic != expect_end) return false;

    build_grid_maps(st);

    // Precompute exact G-space symmetry lookup table (matches QE sym_rho_serial)
    if (st.nsym > 1) {
        std::vector<int32_t> lut((size_t)st.nr1 * st.nr2 * st.nr3, -1);
        for (int ig = 0; ig < st.ngm; ++ig) {
            int m1 = st.mill[3 * ig + 0];
            int m2 = st.mill[3 * ig + 1];
            int m3 = st.mill[3 * ig + 2];
            int i1 = (m1 >= 0) ? m1 : (m1 + st.nr1);
            int i2 = (m2 >= 0) ? m2 : (m2 + st.nr2);
            int i3 = (m3 >= 0) ? m3 : (m3 + st.nr3);
            lut[(size_t)i1 + st.nr1 * ((size_t)i2 + st.nr2 * i3)] = ig;
        }
        st.sym_irot_g.resize((size_t)st.nsym * st.ngm);
        st.sym_phase.resize((size_t)st.nsym * st.ngm);
        st.sym_mag_mat.resize((size_t)st.nsym * 9, 0.0);

        for (int ns = 0; ns < st.nsym; ++ns) {
            int inv_ns = st.sym_invs[ns];
            const int32_t* sinv = st.sym_s.data() + 9 * inv_ns;
            // Fractional translation in cartesian (a0 units): ft_c = at * ft
            double ft_c[3] = {0.0, 0.0, 0.0};
            for (int r = 0; r < 3; ++r) {
                ft_c[r] = st.at[0 * 3 + r] * st.sym_ft[3 * ns + 0]
                        + st.at[1 * 3 + r] * st.sym_ft[3 * ns + 1]
                        + st.at[2 * 3 + r] * st.sym_ft[3 * ns + 2];
            }
            bool nonsym = (fabs(st.sym_ft[3 * ns + 0]) > 1e-12 ||
                           fabs(st.sym_ft[3 * ns + 1]) > 1e-12 ||
                           fabs(st.sym_ft[3 * ns + 2]) > 1e-12);

            // Cartesian spin-rotation matrix M(ns) mapping mag(S^{-1} G) -> mag_contrib(G):
            // In QE sym_rho_serial (lines 943-951, 998-1006):
            //   mag_crys = bg^T * mag_cart
            //   magrot = s^T(inv_ns) * mag_crys * sign(inv_ns)
            //   (after averaging over ns, rotate back by s(identity)=I? Wait: for G itself,
            //    each term is rotated into G's frame directly via R_cart = at * (s^T(inv_ns)*sgn) * bg^T!)
            // Wait: double-check! In sym_rho_serial:
            //   step 1: magsum += s^T(inv_ns) * bg^T * mag(S^{-1} G) * sgn(inv_ns) * phase_ns
            //   step 2 for G itself (where ns0 is identity): mag_out(G) = at * (I * magsum) = at * magsum!
            // So M_cart[ns] = sgn(inv_ns) * at * (s(inv_ns)^T) * bg^T !
            double sgn = 1.0;
            if (st.sym_isinv[inv_ns]) sgn = -sgn;
            if (st.sym_trev[inv_ns] == 1) sgn = -sgn;
            // T[a, b] = sum_k sinv[k*3 + a]? Careful with Fortran s(i, j, isym):
            // In Fortran s(1:3, 1:3, inv_ns), column-major means s(i, j) = sinv[(j-1)*3 + (i-1)].
            // Line 947: magrot(j) = sum_i s(i, j, inv_ns) * mag(i) -> (S^T)_{j, i} = s(i, j) = sinv[j*3 + i].
            // Line 943: mag(i) = sum_c bg(c, i) * rhog(c) -> bg is col-major bg(c, i) = bg[i*3 + c].
            // Line 1004: mag_out(r) = sum_j at(r, j) * magrot(j) -> at(r, j) = at[j*3 + r].
            // Therefore M(r, c) = sgn * sum_{j,i} at(r, j) * s(i, j, inv_ns) * bg(c, i)
            double* M = st.sym_mag_mat.data() + 9 * ns;
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    double acc = 0.0;
                    for (int j = 0; j < 3; ++j) {
                        for (int i = 0; i < 3; ++i) {
                            double at_rj = st.at[j * 3 + r];
                            double s_ij = (double)sinv[j * 3 + i];
                            double bg_ci = st.bg[i * 3 + c];
                            acc += at_rj * s_ij * bg_ci;
                        }
                    }
                    M[r * 3 + c] = sgn * acc;
                }
            }

            for (int ig = 0; ig < st.ngm; ++ig) {
                int m1 = st.mill[3 * ig + 0];
                int m2 = st.mill[3 * ig + 1];
                int m3 = st.mill[3 * ig + 2];
                // Line 918: sg(i) = s(i,1,inv)*m1 + s(i,2,inv)*m2 + s(i,3,inv)*m3
                int r1 = sinv[0 * 3 + 0] * m1 + sinv[1 * 3 + 0] * m2 + sinv[2 * 3 + 0] * m3;
                int r2 = sinv[0 * 3 + 1] * m1 + sinv[1 * 3 + 1] * m2 + sinv[2 * 3 + 1] * m3;
                int r3 = sinv[0 * 3 + 2] * m1 + sinv[1 * 3 + 2] * m2 + sinv[2 * 3 + 2] * m3;
                int i1 = ((r1 % st.nr1) + st.nr1) % st.nr1;
                int i2 = ((r2 % st.nr2) + st.nr2) % st.nr2;
                int i3 = ((r3 % st.nr3) + st.nr3) % st.nr3;
                int isg = lut[(size_t)i1 + st.nr1 * ((size_t)i2 + st.nr2 * i3)];
                if (isg < 0) isg = ig;  // safety
                st.sym_irot_g[(size_t)ns * st.ngm + ig] = isg;
                if (nonsym) {
                    double arg = TPI * (st.g[3 * isg + 0] * ft_c[0] +
                                        st.g[3 * isg + 1] * ft_c[1] +
                                        st.g[3 * isg + 2] * ft_c[2]);
                    st.sym_phase[(size_t)ns * st.ngm + ig] = make_double2(cos(arg), -sin(arg));
                } else {
                    st.sym_phase[(size_t)ns * st.ngm + ig] = make_double2(1.0, 0.0);
                }
            }
        }
    }
    return true;
}

// Common tensor strides for a bucket whose systems differ in lattice / G-sphere / k-count
struct PadDims {
    int ngm = 0, ngms = 0, npwx = 0, nks = 0;
    bool hetero = false;
};

static PadDims pad_dims(const std::vector<HostSystemState>& systems) {
    PadDims p;
    const auto& r = systems[0];
    for (const auto& s : systems) {
        p.ngm = std::max(p.ngm, s.ngm);
        p.ngms = std::max(p.ngms, s.ngms);
        p.npwx = std::max(p.npwx, s.npwx);
        p.nks = std::max(p.nks, s.nks);
        p.hetero |= s.ngm != r.ngm || s.ngms != r.ngms || s.npwx != r.npwx || s.nks != r.nks
                 || s.alat != r.alat || memcmp(s.at, r.at, sizeof(r.at)) != 0;
    }
    return p;
}

// Grow v from [outer, old_n, w] to [outer, new_n, w], filling the new tail of every row
template <typename T>
static void restride(std::vector<T>& v, size_t outer, size_t old_n, size_t new_n, size_t w, T fill) {
    if (v.empty() || old_n == new_n) return;
    std::vector<T> out(outer * new_n * w, fill);
    for (size_t o = 0; o < outer; ++o)
        std::copy_n(v.begin() + o * old_n * w, old_n * w, out.begin() + o * new_n * w);
    v.swap(out);
}

// Pad one system to the bucket strides. Padded G-vectors carry g_idx3d = -1 (kernels skip them) and
// gg = 1 (never a divide by zero); padded k-points carry ngk = 0 and are never scheduled.
// s.nks keeps the true k-count.
static void pad_system(HostSystemState& s, const PadDims& p) {
    const double2 z = make_double2(0.0, 0.0);
    const size_t nks = s.nks, npwx = s.npwx, ngm = s.ngm, nsym = s.nsym;

    restride(s.g, 1, ngm, p.ngm, 3, 0.0);
    restride(s.gg, 1, ngm, p.ngm, 1, 1.0);
    restride(s.g_idx3d, 1, ngm, p.ngm, 1, -1);
    restride(s.g_idx3d_s, 1, s.ngms, p.ngms, 1, -1);
    restride(s.rhog_core, 1, ngm, p.ngm, 1, z);
    restride(s.rho_g, s.nspin, ngm, p.ngm, 1, z);
    restride(s.qgm0, (size_t)s.nsp * s.nh_tri, ngm, p.ngm, 1, z);
    restride(s.sym_irot_g, nsym, ngm, p.ngm, 1, 0);
    restride(s.sym_phase, nsym, ngm, p.ngm, 1, z);

    const size_t vkb_rows = (size_t)s.nsp * s.nhm, evc_rows = (size_t)s.nbnd * s.npol;
    restride(s.igk_k, nks, npwx, p.npwx, 1, 0);
    restride(s.igk_idx3d, nks, npwx, p.npwx, 1, 0);
    restride(s.g2kin, nks, npwx, p.npwx, 1, 0.0);
    restride(s.vkb_sp, nks * vkb_rows, npwx, p.npwx, 1, z);
    restride(s.evc, nks * evc_rows, npwx, p.npwx, 1, z);

    restride(s.igk_k, 1, nks, p.nks, p.npwx, 0);
    restride(s.igk_idx3d, 1, nks, p.nks, p.npwx, 0);
    restride(s.g2kin, 1, nks, p.nks, p.npwx, 0.0);
    restride(s.vkb_sp, 1, nks, p.nks, vkb_rows * p.npwx, z);
    restride(s.evc, 1, nks, p.nks, evc_rows * p.npwx, z);
    restride(s.ngk, 1, nks, p.nks, 1, 0);
    restride(s.isk, 1, nks, p.nks, 1, 0);
    restride(s.xk, 1, nks, p.nks, 3, 0.0);

    s.ngm = p.ngm; s.ngms = p.ngms; s.npwx = p.npwx;
}

// ============================================================================
// 2. CUDA Kernels — Every kernel carries explicit Batch Dimension B!
// ============================================================================

__host__ __device__ __forceinline__ double2 cmul(double2 a, double2 b) {
    return make_double2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

__host__ __device__ __forceinline__ double2 cconj(double2 a) {
    return make_double2(a.x, -a.y);
}
__host__ __device__ __forceinline__ double2 cadd(double2 a, double2 b) {
    return make_double2(a.x + b.x, a.y + b.y);
}

}  // namespace vyv_batch

#include "vyvanse_batched_exx.cuh"

namespace vyv_batch {

// ----------------------------------------------------------------------------
// 2a. Batched VKB reconstruction from vkb_sp + tau[B] across C_batch (b, k) pairs
// ----------------------------------------------------------------------------
__global__ void k_batched_build_vkb(
    int C, int npwx, int nkb, int nhm, int nat, int nsp,
    const int* __restrict__ chunk_b,       // [C] system slot b
    const int* __restrict__ chunk_k,       // [C] k-point index k
    const int* __restrict__ ngk_all,       // [B * nks]
    int nks_stride,
    const int* __restrict__ igk_all,       // [B * nks * npwx] (or shared if same_k)
    int shared_k_grid,
    const double* __restrict__ g_all,      // [ngm_stride * 3] (or [B * ngm_stride * 3])
    int ngm_stride,
    int shared_g_grid,
    const double* __restrict__ xk_all,     // [(shared?1:B) * nks * 3]
    const double* __restrict__ tau_all,    // [B * nat * 3]
    const int* __restrict__ ityp_all,      // [nat]
    const int* __restrict__ nh_all,        // [nsp]
    const int* __restrict__ ofs_all,       // [nat]
    const double2* __restrict__ vkb_sp_all,// [(shared?1:B) * nks * nsp * nhm * npwx]
    int shared_vkb_sp,
    double2* __restrict__ vkb_out          // [C * nkb * npwx] (col-major per c: (npwx, nkb))
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)C * nat * npwx;
    if (tid >= total) return;

    int ig_loc = (int)(tid % npwx);
    long long rem = tid / npwx;
    int na = (int)(rem % nat);
    int c = (int)(rem / nat);

    int b = chunk_b[c];
    int k = chunk_k[c];
    int bk = b * nks_stride + k;
    int npw = ngk_all[bk];
    int nt = ityp_all[na];
    int nh_a = nh_all[nt];
    int ofs = ofs_all[na];

    double2* dst_base = vkb_out + ((long long)c * nkb + ofs) * npwx;

    if (ig_loc >= npw) {
        for (int ih = 0; ih < nh_a; ++ih) {
            dst_base[(long long)ih * npwx + ig_loc] = make_double2(0.0, 0.0);
        }
        return;
    }

    int k_slot = shared_k_grid ? k : bk;
    int ig = igk_all[(long long)k_slot * npwx + ig_loc];
    const double* g_ptr = g_all + ((long long)(shared_g_grid ? 0 : b) * ngm_stride + ig) * 3;
    const double* q_ptr = xk_all + (long long)k_slot * 3;
    const double* t_ptr = tau_all + ((long long)b * nat + na) * 3;

    double arg = TPI * ((q_ptr[0] + g_ptr[0]) * t_ptr[0]
                      + (q_ptr[1] + g_ptr[1]) * t_ptr[1]
                      + (q_ptr[2] + g_ptr[2]) * t_ptr[2]);
    double2 sk = make_double2(cos(arg), -sin(arg));

    long long vsp_k = shared_vkb_sp ? k : bk;
    const double2* sp_base = vkb_sp_all + ((vsp_k * nsp + nt) * nhm) * npwx;
    for (int ih = 0; ih < nh_a; ++ih) {
        double2 v = sp_base[(long long)ih * npwx + ig_loc];
        dst_base[(long long)ih * npwx + ig_loc] = cmul(v, sk);
    }
}

// ----------------------------------------------------------------------------
// 2b. Batched H_diag (kinetic + nonlocal diagonal) across C_batch
// ----------------------------------------------------------------------------
__global__ void k_batched_hdiag(
    int C, int npwx, int npol, int nkb, int nhm, int nat, int nspin,
    const int* __restrict__ chunk_b,
    const int* __restrict__ chunk_k,
    const int* __restrict__ ngk_all,
    const int* __restrict__ isk_all,
    int nks_stride,
    const double* __restrict__ g2kin_all,
    int shared_k_grid,
    const int* __restrict__ ityp_all,
    const int* __restrict__ nh_all,
    const int* __restrict__ ofs_all,
    const double2* __restrict__ vkb_c,       // [C * nkb * npwx]
    const double2* __restrict__ deeq_nc_all, // [B * 4 * nat * nhm * nhm] or nullptr
    const double* __restrict__ deeq_all,     // [B * nspin * nat * nhm * nhm] or nullptr
    double* __restrict__ hdiag_out           // [C * npol * npwx]
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)C * npwx;
    if (tid >= total) return;

    int ig = (int)(tid % npwx);
    int c = (int)(tid / npwx);
    int b = chunk_b[c];
    int k = chunk_k[c];
    int bk = b * nks_stride + k;
    int npw = ngk_all[bk];

    if (ig >= npw) {
        for (int s = 0; s < npol; ++s) {
            hdiag_out[(long long)(c * npol + s) * npwx + ig] = 1.0;
        }
        return;
    }

    int k_slot = shared_k_grid ? k : bk;
    double g2 = g2kin_all[(long long)k_slot * npwx + ig];

    if (npol == 2) {
        double d0 = g2, d1 = g2;
        if (nkb > 0 && deeq_nc_all != nullptr) {
            const double2* vkb_k = vkb_c + (long long)c * nkb * npwx;
            const double2* dnc_b = deeq_nc_all + (long long)b * 4 * nat * nhm * nhm;
            long long d_spin = (long long)nat * nhm * nhm;
            for (int na = 0; na < nat; ++na) {
                int nh_a = nh_all[ityp_all[na]];
                int ofs = ofs_all[na];
                long long d_atom = (long long)na * nhm * nhm;
                for (int ih = 0; ih < nh_a; ++ih) {
                    double2 bi = vkb_k[(long long)(ofs + ih) * npwx + ig];
                    double bi2 = bi.x * bi.x + bi.y * bi.y;
                    d0 += dnc_b[0 * d_spin + d_atom + ih * nhm + ih].x * bi2;
                    d1 += dnc_b[3 * d_spin + d_atom + ih * nhm + ih].x * bi2;
                    for (int jh = ih + 1; jh < nh_a; ++jh) {
                        double2 bj = vkb_k[(long long)(ofs + jh) * npwx + ig];
                        // 2 Re(conj(bi) * d_ij * bj)
                        double2 bibj = make_double2(bi.x * bj.x + bi.y * bj.y,
                                                    bi.x * bj.y - bi.y * bj.x);
                        double2 d0ij = dnc_b[0 * d_spin + d_atom + jh * nhm + ih];
                        double2 d3ij = dnc_b[3 * d_spin + d_atom + jh * nhm + ih];
                        d0 += 2.0 * (d0ij.x * bibj.x - d0ij.y * bibj.y);
                        d1 += 2.0 * (d3ij.x * bibj.x - d3ij.y * bibj.y);
                    }
                }
            }
        }
        hdiag_out[(long long)(c * 2 + 0) * npwx + ig] = d0;
        hdiag_out[(long long)(c * 2 + 1) * npwx + ig] = d1;
    } else {
        double d0 = g2;
        if (nkb > 0 && deeq_all != nullptr) {
            int is = (nspin == 2) ? isk_all[bk] : 0;
            const double2* vkb_k = vkb_c + (long long)c * nkb * npwx;
            const double* dq_b = deeq_all + ((long long)b * nspin + is) * nat * nhm * nhm;
            for (int na = 0; na < nat; ++na) {
                int nh_a = nh_all[ityp_all[na]];
                int ofs = ofs_all[na];
                long long d_atom = (long long)na * nhm * nhm;
                for (int ih = 0; ih < nh_a; ++ih) {
                    double2 bi = vkb_k[(long long)(ofs + ih) * npwx + ig];
                    d0 += dq_b[d_atom + ih * nhm + ih] * (bi.x * bi.x + bi.y * bi.y);
                    for (int jh = ih + 1; jh < nh_a; ++jh) {
                        double2 bj = vkb_k[(long long)(ofs + jh) * npwx + ig];
                        d0 += 2.0 * dq_b[d_atom + jh * nhm + ih] * (bi.x * bj.x + bi.y * bj.y);
                    }
                }
            }
        }
        hdiag_out[(long long)c * npwx + ig] = d0;
    }
}

// ----------------------------------------------------------------------------
// 2c. Batched Kinetic + Scatter / Local Potential / Gather for H|psi>
// ----------------------------------------------------------------------------
__global__ void k_batched_kinetic(
    int C, int m, int npwx, int npol, int ld_cols,
    const int* __restrict__ chunk_b,
    const int* __restrict__ chunk_k,
    const int* __restrict__ ngk_all,
    int nks_stride,
    const double* __restrict__ g2kin_all,
    int shared_k_grid,
    const double2* __restrict__ psi,   // [C, ld_cols, npol*npwx]
    int col_offset,
    double2* __restrict__ hpsi         // [C, ld_cols, npol*npwx]
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int kdim = npol * npwx;
    long long total = (long long)C * m * kdim;
    if (tid >= total) return;

    int rem = (int)(tid % kdim);
    long long cm = tid / kdim;
    int ib = (int)(cm % m);
    int c = (int)(cm / m);
    int ig = rem % npwx;

    int b = chunk_b[c];
    int k = chunk_k[c];
    int bk = b * nks_stride + k;
    int npw = ngk_all[bk];
    long long idx = ((long long)c * ld_cols + (col_offset + ib)) * kdim + rem;

    if (ig < npw) {
        int k_slot = shared_k_grid ? k : bk;
        double g2 = g2kin_all[(long long)k_slot * npwx + ig];
        double2 p = psi[idx];
        hpsi[idx] = make_double2(g2 * p.x, g2 * p.y);
    } else {
        hpsi[idx] = make_double2(0.0, 0.0);
    }
}

// Scatter wavefunctions of S_items (c, ib) pairs into batched 3D FFT buffer [S_items * npol, nnr_s]
__global__ void k_batched_scatter_psi(
    int n_items, int npwx, int npol, int nnr_s, int ld_cols, int col_offset,
    const int* __restrict__ item_c,
    const int* __restrict__ item_ib,
    const int* __restrict__ chunk_b,
    const int* __restrict__ chunk_k,
    const int* __restrict__ ngk_all,
    int nks_stride,
    const int* __restrict__ igk_idx3d_all,
    int shared_k_grid,
    const double2* __restrict__ psi,
    double2* __restrict__ fft_buf
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)n_items * npol * npwx;
    if (tid >= total) return;

    int ig = (int)(tid % npwx);
    long long rem = tid / npwx;
    int s = (int)(rem % npol);
    int it = (int)(rem / npol);

    int c = item_c[it];
    int ib = item_ib[it];
    int b = chunk_b[c];
    int k = chunk_k[c];
    int bk = b * nks_stride + k;
    int npw = ngk_all[bk];
    if (ig >= npw) return;

    int k_slot = shared_k_grid ? k : bk;
    int idx3d = igk_idx3d_all[(long long)k_slot * npwx + ig];
    int kdim = npol * npwx;
    double2 val = psi[((long long)c * ld_cols + (col_offset + ib)) * kdim + s * npwx + ig];
    fft_buf[(long long)(it * npol + s) * nnr_s + idx3d] = val;
}

// Apply batched local potential V_eff[b, :, r] in real space across [n_items, nnr_s]
__global__ void k_batched_apply_vloc(
    int n_items, int nnr_s, int nspin, int npol, int domag,
    const int* __restrict__ item_c,
    const int* __restrict__ chunk_b,
    const int* __restrict__ chunk_k,
    const int* __restrict__ isk_all,
    int nks_stride,
    const double* __restrict__ vrs_all, // [B * nspin * nnr_s]
    double2* __restrict__ fft_buf       // [n_items * npol * nnr_s]
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)n_items * nnr_s;
    if (tid >= total) return;

    int ir = (int)(tid % nnr_s);
    int it = (int)(tid / nnr_s);
    int c = item_c[it];
    int b = chunk_b[c];

    if (npol == 2) {
        const double* vb = vrs_all + (long long)b * nspin * nnr_s;
        double2 p0 = fft_buf[(long long)(it * 2 + 0) * nnr_s + ir];
        double2 p1 = fft_buf[(long long)(it * 2 + 1) * nnr_s + ir];
        if (domag) {
            double v0 = vb[0 * nnr_s + ir];
            double vx = vb[1 * nnr_s + ir];
            double vy = vb[2 * nnr_s + ir];
            double vz = vb[3 * nnr_s + ir];
            double v11 = v0 + vz;
            double v22 = v0 - vz;
            // v12 = vx - i*vy, v21 = vx + i*vy
            double2 q0 = make_double2(v11 * p0.x + vx * p1.x + vy * p1.y,
                                      v11 * p0.y + vx * p1.y - vy * p1.x);
            double2 q1 = make_double2(vx * p0.x - vy * p0.y + v22 * p1.x,
                                      vx * p0.y + vy * p0.x + v22 * p1.y);
            fft_buf[(long long)(it * 2 + 0) * nnr_s + ir] = q0;
            fft_buf[(long long)(it * 2 + 1) * nnr_s + ir] = q1;
        } else {
            double v0 = vb[ir];
            fft_buf[(long long)(it * 2 + 0) * nnr_s + ir] = make_double2(v0 * p0.x, v0 * p0.y);
            fft_buf[(long long)(it * 2 + 1) * nnr_s + ir] = make_double2(v0 * p1.x, v0 * p1.y);
        }
    } else {
        int is = (nspin == 2) ? isk_all[b * nks_stride + chunk_k[c]] : 0;
        double v0 = vrs_all[((long long)b * nspin + is) * nnr_s + ir];
        double2 p = fft_buf[(long long)it * nnr_s + ir];
        fft_buf[(long long)it * nnr_s + ir] = make_double2(v0 * p.x, v0 * p.y);
    }
}

// Gather FFT result * inv_N and add to hpsi
__global__ void k_batched_gather_hpsi(
    int n_items, int npwx, int npol, int nnr_s, int ld_cols, int col_offset,
    double inv_N,
    const int* __restrict__ item_c,
    const int* __restrict__ item_ib,
    const int* __restrict__ chunk_b,
    const int* __restrict__ chunk_k,
    const int* __restrict__ ngk_all,
    int nks_stride,
    const int* __restrict__ igk_idx3d_all,
    int shared_k_grid,
    const double2* __restrict__ fft_buf,
    double2* __restrict__ hpsi
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)n_items * npol * npwx;
    if (tid >= total) return;

    int ig = (int)(tid % npwx);
    long long rem = tid / npwx;
    int s = (int)(rem % npol);
    int it = (int)(rem / npol);

    int c = item_c[it];
    int ib = item_ib[it];
    int b = chunk_b[c];
    int k = chunk_k[c];
    int bk = b * nks_stride + k;
    int npw = ngk_all[bk];
    if (ig >= npw) return;

    int k_slot = shared_k_grid ? k : bk;
    int idx3d = igk_idx3d_all[(long long)k_slot * npwx + ig];
    double2 v = fft_buf[(long long)(it * npol + s) * nnr_s + idx3d];
    int kdim = npol * npwx;
    long long idx = ((long long)c * ld_cols + (col_offset + ib)) * kdim + s * npwx + ig;
    double2 cur = hpsi[idx];
    hpsi[idx] = make_double2(cur.x + v.x * inv_N, cur.y + v.y * inv_N);
}

// FP32 fast early-iteration vloc_psi kernels (used while ethr > 3e-5; exact FP64 below 3e-5!)
__global__ void k_batched_scatter_psi_f32(
    int n_items, int npwx, int npol, int nnr_s, int ld_cols, int col_offset,
    const int* __restrict__ item_c,
    const int* __restrict__ item_ib,
    const int* __restrict__ chunk_b,
    const int* __restrict__ chunk_k,
    const int* __restrict__ ngk_all,
    int nks_stride,
    const int* __restrict__ igk_idx3d_all,
    int shared_k_grid,
    const double2* __restrict__ psi,
    float2* __restrict__ fft_buf
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)n_items * npol * npwx;
    if (tid >= total) return;

    int ig = (int)(tid % npwx);
    long long rem = tid / npwx;
    int s = (int)(rem % npol);
    int it = (int)(rem / npol);

    int c = item_c[it];
    int ib = item_ib[it];
    int b = chunk_b[c];
    int k = chunk_k[c];
    int bk = b * nks_stride + k;
    if (ig >= ngk_all[bk]) return;

    int k_slot = shared_k_grid ? k : bk;
    int idx3d = igk_idx3d_all[(long long)k_slot * npwx + ig];
    int kdim = npol * npwx;
    double2 val = psi[((long long)c * ld_cols + (col_offset + ib)) * kdim + s * npwx + ig];
    fft_buf[(long long)(it * npol + s) * nnr_s + idx3d] = make_float2((float)val.x, (float)val.y);
}

__global__ void k_batched_apply_vloc_f32(
    int n_items, int nnr_s, int nspin, int npol, int domag,
    const int* __restrict__ item_c,
    const int* __restrict__ chunk_b,
    const int* __restrict__ chunk_k,
    const int* __restrict__ isk_all,
    int nks_stride,
    const double* __restrict__ vrs_all,
    float2* __restrict__ fft_buf
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)n_items * nnr_s;
    if (tid >= total) return;

    int ir = (int)(tid % nnr_s);
    int it = (int)(tid / nnr_s);
    int c = item_c[it];
    int b = chunk_b[c];

    if (npol == 2) {
        const double* vb = vrs_all + (long long)b * nspin * nnr_s;
        float2 p0 = fft_buf[(long long)(it * 2 + 0) * nnr_s + ir];
        float2 p1 = fft_buf[(long long)(it * 2 + 1) * nnr_s + ir];
        if (domag) {
            float v0 = (float)vb[0 * nnr_s + ir];
            float vx = (float)vb[1 * nnr_s + ir];
            float vy = (float)vb[2 * nnr_s + ir];
            float vz = (float)vb[3 * nnr_s + ir];
            float v11 = v0 + vz, v22 = v0 - vz;
            fft_buf[(long long)(it * 2 + 0) * nnr_s + ir] = make_float2(v11 * p0.x + vx * p1.x + vy * p1.y,
                                                                        v11 * p0.y + vx * p1.y - vy * p1.x);
            fft_buf[(long long)(it * 2 + 1) * nnr_s + ir] = make_float2(vx * p0.x - vy * p0.y + v22 * p1.x,
                                                                        vx * p0.y + vy * p0.x + v22 * p1.y);
        } else {
            float v0 = (float)vb[ir];
            fft_buf[(long long)(it * 2 + 0) * nnr_s + ir] = make_float2(v0 * p0.x, v0 * p0.y);
            fft_buf[(long long)(it * 2 + 1) * nnr_s + ir] = make_float2(v0 * p1.x, v0 * p1.y);
        }
    } else {
        int is = (nspin == 2) ? isk_all[b * nks_stride + chunk_k[c]] : 0;
        float v0 = (float)vrs_all[((long long)b * nspin + is) * nnr_s + ir];
        float2 p = fft_buf[(long long)it * nnr_s + ir];
        fft_buf[(long long)it * nnr_s + ir] = make_float2(v0 * p.x, v0 * p.y);
    }
}

__global__ void k_batched_gather_hpsi_f32(
    int n_items, int npwx, int npol, int nnr_s, int ld_cols, int col_offset,
    double inv_N,
    const int* __restrict__ item_c,
    const int* __restrict__ item_ib,
    const int* __restrict__ chunk_b,
    const int* __restrict__ chunk_k,
    const int* __restrict__ ngk_all,
    int nks_stride,
    const int* __restrict__ igk_idx3d_all,
    int shared_k_grid,
    const float2* __restrict__ fft_buf,
    double2* __restrict__ hpsi
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)n_items * npol * npwx;
    if (tid >= total) return;

    int ig = (int)(tid % npwx);
    long long rem = tid / npwx;
    int s = (int)(rem % npol);
    int it = (int)(rem / npol);

    int c = item_c[it];
    int ib = item_ib[it];
    int b = chunk_b[c];
    int k = chunk_k[c];
    int bk = b * nks_stride + k;
    if (ig >= ngk_all[bk]) return;

    int k_slot = shared_k_grid ? k : bk;
    int idx3d = igk_idx3d_all[(long long)k_slot * npwx + ig];
    float2 v = fft_buf[(long long)(it * npol + s) * nnr_s + idx3d];
    int kdim = npol * npwx;
    long long idx = ((long long)c * ld_cols + (col_offset + ib)) * kdim + s * npwx + ig;
    double2 cur = hpsi[idx];
    hpsi[idx] = make_double2(cur.x + (double)v.x * inv_N, cur.y + (double)v.y * inv_N);
}

// ----------------------------------------------------------------------------
// 2d. Batched Nonlocal deeq / deeq_nc application across C_batch * m
//     becp layout per c: [2*m, nkb] for npol=2 (col 2*ib = spin0, 2*ib+1 = spin1)
//                        [m, nkb] for npol=1
// ----------------------------------------------------------------------------
__global__ void k_batched_apply_deeq(
    int C, int m, int nkb, int nhm, int nat, int nspin, int npol,
    const int* __restrict__ chunk_b,
    const int* __restrict__ chunk_k,
    const int* __restrict__ isk_all,
    int nks_stride,
    const int* __restrict__ ityp_all,
    const int* __restrict__ nh_all,
    const int* __restrict__ ofs_all,
    const double2* __restrict__ deeq_nc_all,
    const double* __restrict__ deeq_all,
    const double2* __restrict__ becp,  // [C * (npol*m) * nkb]
    double2* __restrict__ ps           // [C * (npol*m) * nkb]
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)C * m * nkb;
    if (tid >= total) return;

    int ikb = (int)(tid % nkb);
    long long cm = tid / nkb;
    int ib = (int)(cm % m);
    int c = (int)(cm / m);
    int b = chunk_b[c];

    // Find atom owning ikb
    int na = 0;
    for (int a = 0; a < nat; ++a) {
        int ofs = ofs_all[a];
        int nh_a = nh_all[ityp_all[a]];
        if (ikb >= ofs && ikb < ofs + nh_a) { na = a; break; }
    }
    int ofs = ofs_all[na];
    int nh_a = nh_all[ityp_all[na]];
    int ih = ikb - ofs;

    if (npol == 2) {
        long long col0 = ((long long)c * (2 * m) + (2 * ib + 0)) * nkb;
        long long col1 = ((long long)c * (2 * m) + (2 * ib + 1)) * nkb;
        const double2* dnc_b = deeq_nc_all + (long long)b * 4 * nat * nhm * nhm;
        long long d_spin = (long long)nat * nhm * nhm;
        long long d_atom = (long long)na * nhm * nhm;
        double2 s0 = make_double2(0.0, 0.0);
        double2 s1 = make_double2(0.0, 0.0);
        for (int jh = 0; jh < nh_a; ++jh) {
            double2 b0 = becp[col0 + ofs + jh];
            double2 b1 = becp[col1 + ofs + jh];
            // Fortran deeq_nc(ih, jh, na, 1..4) -> col-major index jh*nhm + ih
            double2 d00 = dnc_b[0 * d_spin + d_atom + jh * nhm + ih];
            double2 d01 = dnc_b[1 * d_spin + d_atom + jh * nhm + ih];
            double2 d10 = dnc_b[2 * d_spin + d_atom + jh * nhm + ih];
            double2 d11 = dnc_b[3 * d_spin + d_atom + jh * nhm + ih];
            s0 = cadd(s0, cadd(cmul(d00, b0), cmul(d01, b1)));
            s1 = cadd(s1, cadd(cmul(d10, b0), cmul(d11, b1)));
        }
        ps[col0 + ikb] = s0;
        ps[col1 + ikb] = s1;
    } else {
        int is = (nspin == 2) ? isk_all[b * nks_stride + chunk_k[c]] : 0;
        long long col = ((long long)c * m + ib) * nkb;
        const double* dq_b = deeq_all + ((long long)b * nspin + is) * nat * nhm * nhm + (long long)na * nhm * nhm;
        double2 s0 = make_double2(0.0, 0.0);
        for (int jh = 0; jh < nh_a; ++jh) {
            double d = dq_b[jh * nhm + ih];
            double2 bv = becp[col + ofs + jh];
            s0.x += d * bv.x;
            s0.y += d * bv.y;
        }
        ps[col + ikb] = s0;
    }
}

// ----------------------------------------------------------------------------
// 2d-US. Batched Ultrasoft Pseudopotential (USPP) Kernels:
//        sdiag, apply_qq (S|psi>), becsum_accum, addusdens_g, newd_us
// ----------------------------------------------------------------------------
__global__ void k_batched_sdiag(
    int C, int npwx, int npol, int nkb, int nhm, int nat, int lspinorb,
    const int* __restrict__ chunk_b,
    const int* __restrict__ chunk_k,
    const int* __restrict__ ngk_all,
    int nks_stride,
    const int* __restrict__ ityp_all,
    const int* __restrict__ tvanp_all,
    const int* __restrict__ nh_all,
    const int* __restrict__ ofs_all,
    const double2* __restrict__ vkb_c,    // [C * nkb * npwx]
    const double* __restrict__ qq_nt,     // [nsp * nhm * nhm]
    const double2* __restrict__ qq_so,    // [nsp * 4 * nhm * nhm] or nullptr
    double* __restrict__ sdiag_c          // [C * npol * npwx]
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)C * npwx;
    if (tid >= total) return;

    int ig = (int)(tid % npwx);
    int c = (int)(tid / npwx);
    int b = chunk_b[c];
    int k = chunk_k[c];
    int npw = ngk_all[b * nks_stride + k];
    int kdim = npol * npwx;
    if (ig >= npw) {
        for (int s = 0; s < npol; ++s) sdiag_c[(long long)c * kdim + s * npwx + ig] = 1.0;
        return;
    }
    const double2* vk = vkb_c + (long long)c * nkb * npwx;
    if (npol == 2 && lspinorb && qq_so != nullptr) {
        double s0 = 1.0, s1 = 1.0;
        for (int na = 0; na < nat; ++na) {
            int nt = ityp_all[na];
            if (!tvanp_all[nt]) continue;
            int nh_a = nh_all[nt], ofs = ofs_all[na];
            const double2* qs = qq_so + (long long)nt * 4 * nhm * nhm;
            for (int ih = 0; ih < nh_a; ++ih) {
                double2 bi = vk[(long long)(ofs + ih) * npwx + ig];
                for (int jh = 0; jh < nh_a; ++jh) {
                    double2 bj = vk[(long long)(ofs + jh) * npwx + ig];
                    double2 pr = cmul(cconj(bi), bj);
                    double2 q00 = qs[0 * nhm * nhm + jh * nhm + ih];
                    double2 q11 = qs[3 * nhm * nhm + jh * nhm + ih];
                    s0 += pr.x * q00.x - pr.y * q00.y;
                    s1 += pr.x * q11.x - pr.y * q11.y;
                }
            }
        }
        sdiag_c[(long long)c * kdim + 0 * npwx + ig] = s0;
        sdiag_c[(long long)c * kdim + 1 * npwx + ig] = s1;
    } else {
        double sd = 1.0;
        for (int na = 0; na < nat; ++na) {
            int nt = ityp_all[na];
            if (!tvanp_all[nt]) continue;
            int nh_a = nh_all[nt], ofs = ofs_all[na];
            const double* qn = qq_nt + (long long)nt * nhm * nhm;
            for (int ih = 0; ih < nh_a; ++ih) {
                double2 bi = vk[(long long)(ofs + ih) * npwx + ig];
                for (int jh = 0; jh < nh_a; ++jh) {
                    double2 bj = vk[(long long)(ofs + jh) * npwx + ig];
                    sd += qn[jh * nhm + ih] * (bi.x * bj.x + bi.y * bj.y);
                }
            }
        }
        for (int s = 0; s < npol; ++s) sdiag_c[(long long)c * kdim + s * npwx + ig] = sd;
    }
}

__global__ void k_batched_apply_qq(
    int C, int m, int nkb, int nhm, int nat, int npol, int lspinorb,
    const int* __restrict__ ityp_all,
    const int* __restrict__ tvanp_all,
    const int* __restrict__ nh_all,
    const int* __restrict__ ofs_all,
    const double* __restrict__ qq_nt,     // [nsp * nhm * nhm]
    const double2* __restrict__ qq_so,    // [nsp * 4 * nhm * nhm] or nullptr
    const double2* __restrict__ becp,     // [C * (npol*m) * nkb]
    double2* __restrict__ ps              // [C * (npol*m) * nkb]
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)C * m * nkb;
    if (tid >= total) return;

    int ikb = (int)(tid % nkb);
    long long cm = tid / nkb;
    int ib = (int)(cm % m);
    int c = (int)(cm / m);

    int na = 0;
    for (int a = 0; a < nat; ++a) {
        int ofs = ofs_all[a];
        int nh_a = nh_all[ityp_all[a]];
        if (ikb >= ofs && ikb < ofs + nh_a) { na = a; break; }
    }
    int nt = ityp_all[na];
    int ofs = ofs_all[na];
    int nh_a = nh_all[nt];
    int ih = ikb - ofs;

    if (!tvanp_all[nt]) {
        if (npol == 2) {
            ps[((long long)c * (2 * m) + (2 * ib + 0)) * nkb + ikb] = make_double2(0.0, 0.0);
            ps[((long long)c * (2 * m) + (2 * ib + 1)) * nkb + ikb] = make_double2(0.0, 0.0);
        } else {
            ps[((long long)c * m + ib) * nkb + ikb] = make_double2(0.0, 0.0);
        }
        return;
    }

    if (npol == 2 && lspinorb && qq_so != nullptr) {
        long long col0 = ((long long)c * (2 * m) + (2 * ib + 0)) * nkb;
        long long col1 = ((long long)c * (2 * m) + (2 * ib + 1)) * nkb;
        const double2* qs = qq_so + (long long)nt * 4 * nhm * nhm;
        double2 s0 = make_double2(0.0, 0.0), s1 = make_double2(0.0, 0.0);
        for (int jh = 0; jh < nh_a; ++jh) {
            double2 b0 = becp[col0 + ofs + jh];
            double2 b1 = becp[col1 + ofs + jh];
            double2 q00 = qs[0 * nhm * nhm + jh * nhm + ih];
            double2 q01 = qs[1 * nhm * nhm + jh * nhm + ih];
            double2 q10 = qs[2 * nhm * nhm + jh * nhm + ih];
            double2 q11 = qs[3 * nhm * nhm + jh * nhm + ih];
            s0 = cadd(s0, cadd(cmul(q00, b0), cmul(q01, b1)));
            s1 = cadd(s1, cadd(cmul(q10, b0), cmul(q11, b1)));
        }
        ps[col0 + ikb] = s0;
        ps[col1 + ikb] = s1;
    } else if (npol == 2) {
        long long col0 = ((long long)c * (2 * m) + (2 * ib + 0)) * nkb;
        long long col1 = ((long long)c * (2 * m) + (2 * ib + 1)) * nkb;
        const double* qn = qq_nt + (long long)nt * nhm * nhm;
        double2 s0 = make_double2(0.0, 0.0), s1 = make_double2(0.0, 0.0);
        for (int jh = 0; jh < nh_a; ++jh) {
            double q = qn[jh * nhm + ih];
            double2 b0 = becp[col0 + ofs + jh];
            double2 b1 = becp[col1 + ofs + jh];
            s0.x += q * b0.x; s0.y += q * b0.y;
            s1.x += q * b1.x; s1.y += q * b1.y;
        }
        ps[col0 + ikb] = s0;
        ps[col1 + ikb] = s1;
    } else {
        long long col = ((long long)c * m + ib) * nkb;
        const double* qn = qq_nt + (long long)nt * nhm * nhm;
        double2 s0 = make_double2(0.0, 0.0);
        for (int jh = 0; jh < nh_a; ++jh) {
            double q = qn[jh * nhm + ih];
            double2 bv = becp[col + ofs + jh];
            s0.x += q * bv.x;
            s0.y += q * bv.y;
        }
        ps[col + ikb] = s0;
    }
}

// Accumulate becsum[B, nspin, nat, nh_tri] from becp[C, npol*nbnd, nkb] across active (b, k)
__global__ void k_batched_becsum_accum(
    int C, int nbnd, int nkb, int nh_tri, int nat, int nspin, int npol, int domag, int nks,
    const int* __restrict__ chunk_b,
    const int* __restrict__ chunk_k,
    const int* __restrict__ isk_all,
    const int* __restrict__ ityp_all,
    const int* __restrict__ tvanp_all,
    const int* __restrict__ nh_all,
    const int* __restrict__ ofs_all,
    const double* __restrict__ wg_all,     // [B * nks * nbnd]
    const double2* __restrict__ becp,      // [C * (npol*nbnd) * nkb]
    double* __restrict__ becsum            // [B * nspin * nat * nh_tri] (zeroed before)
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)C * nat * nh_tri;
    if (tid >= total) return;

    int ijh = (int)(tid % nh_tri);
    long long rem = tid / nh_tri;
    int na = (int)(rem % nat);
    int c = (int)(rem / nat);

    int nt = ityp_all[na];
    if (!tvanp_all[nt]) return;
    int nh_a = nh_all[nt];
    int nij = nh_a * (nh_a + 1) / 2;
    if (ijh >= nij) return;

    // Decode (ih, jh) with 0 <= ih <= jh < nh_a
    int ih = 0, acc_n = 0;
    while (ih < nh_a && acc_n + (nh_a - ih) <= ijh) {
        acc_n += (nh_a - ih);
        ih++;
    }
    int jh = ih + (ijh - acc_n);
    double fac = (jh > ih) ? 2.0 : 1.0;

    int b = chunk_b[c];
    int k = chunk_k[c];
    int ofs = ofs_all[na];
    const double* wg_bk = wg_all + ((long long)b * nks + k) * nbnd;

    if (npol == 1) {
        double sum = 0.0;
        for (int ib = 0; ib < nbnd; ++ib) {
            double w = wg_bk[ib];
            if (fabs(w) <= 1e-14) continue;
            long long col = ((long long)c * nbnd + ib) * nkb;
            double2 bi = becp[col + ofs + ih];
            double2 bj = becp[col + ofs + jh];
            sum += w * (bi.x * bj.x + bi.y * bj.y);
        }
        double val = fac * sum;
        if (nspin == 1) {
            atomicAdd(&becsum[((long long)b * 1 + 0) * nat * nh_tri + na * nh_tri + ijh], val);
        } else {
            int is = isk_all[b * nks + k];
            atomicAdd(&becsum[((long long)b * 2 + 0) * nat * nh_tri + na * nh_tri + ijh], val);
            atomicAdd(&becsum[((long long)b * 2 + 1) * nat * nh_tri + na * nh_tri + ijh], (is == 0) ? val : -val);
        }
    } else {
        double s0 = 0.0, sx = 0.0, sy = 0.0, sz = 0.0;
        for (int ib = 0; ib < nbnd; ++ib) {
            double w = wg_bk[ib];
            if (fabs(w) <= 1e-14) continue;
            long long c0 = ((long long)c * (2 * nbnd) + (2 * ib + 0)) * nkb;
            long long c1 = ((long long)c * (2 * nbnd) + (2 * ib + 1)) * nkb;
            double2 bi0 = becp[c0 + ofs + ih], bj0 = becp[c0 + ofs + jh];
            double2 bi1 = becp[c1 + ofs + ih], bj1 = becp[c1 + ofs + jh];
            double r00 = bi0.x * bj0.x + bi0.y * bj0.y;
            double r11 = bi1.x * bj1.x + bi1.y * bj1.y;
            s0 += w * (r00 + r11);
            if (domag) {
                double2 c01 = cmul(cconj(bi0), bj1);
                double2 c10 = cmul(cconj(bi1), bj0);
                sx += w * (c01.x + c10.x);
                sy += w * (c01.y - c10.y);
                sz += w * (r00 - r11);
            }
        }
        long long base = (long long)b * nspin * nat * nh_tri + (long long)na * nh_tri + ijh;
        long long sp_str = (long long)nat * nh_tri;
        atomicAdd(&becsum[base + 0 * sp_str], fac * s0);
        if (domag) {
            atomicAdd(&becsum[base + 1 * sp_str], fac * sx);
            atomicAdd(&becsum[base + 2 * sp_str], fac * sy);
            atomicAdd(&becsum[base + 3 * sp_str], fac * sz);
        }
    }
}

// Batched addusdens in G-space: rho_out_g[b, is, ig] += sum_{na, ijh} eigts(G, tau) * becsum * qgm0
__global__ void k_batched_addusdens_g(
    int B, int ngm, int nspin, int nat, int nh_tri,
    const int* __restrict__ active_b,
    const double* __restrict__ g_vec,       // [ngm * 3]
    const double* __restrict__ tau_all,     // [B * nat * 3]
    const int* __restrict__ ityp_all,       // [nat]
    const int* __restrict__ tvanp_all,      // [nsp]
    const int* __restrict__ nh_all,         // [nsp]
    const double2* __restrict__ qgm0,       // [nsp * nh_tri * ngm]
    const double* __restrict__ becsum,      // [B * nspin * nat * nh_tri]
    double2* __restrict__ rho_out_g,  // [B * nspin * ngm]
    int gst = 0,                            // per-slot stride of g_vec (0: one lattice shared by all b)
    long long qst = 0                       // per-slot stride of qgm0 (0: shared)
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)B * nspin * ngm;
    if (tid >= total) return;

    int ig = (int)(tid % ngm);
    long long bs = tid / ngm;
    int is = (int)(bs % nspin);
    int b = (int)(bs / nspin);
    if (!active_b[b]) return;

    const double* gv = g_vec + ((long long)b * gst + ig) * 3;
    double gx = gv[0], gy = gv[1], gz = gv[2];
    const double2* qgm_b = qgm0 + (long long)b * qst;
    const double* tb = tau_all + (long long)b * nat * 3;
    const double* bs_ptr = becsum + ((long long)b * nspin + is) * nat * nh_tri;

    double2 add = make_double2(0.0, 0.0);
    for (int na = 0; na < nat; ++na) {
        int nt = ityp_all[na];
        if (!tvanp_all[nt]) continue;
        int nh_a = nh_all[nt];
        int nij = nh_a * (nh_a + 1) / 2;
        double arg = TPI * (gx * tb[3 * na + 0] + gy * tb[3 * na + 1] + gz * tb[3 * na + 2]);
        double2 sk = make_double2(cos(arg), -sin(arg));
        double2 qsum = make_double2(0.0, 0.0);
        const double* bna = bs_ptr + (long long)na * nh_tri;
        for (int ijh = 0; ijh < nij; ++ijh) {
            double w = bna[ijh];
            if (w == 0.0) continue;
            double2 q = qgm_b[((long long)nt * nh_tri + ijh) * ngm + ig];
            qsum.x += w * q.x;
            qsum.y += w * q.y;
        }
        add = cadd(add, cmul(sk, qsum));
    }
    double2 cur = rho_out_g[tid];
    rho_out_g[tid] = make_double2(cur.x + add.x, cur.y + add.y);
}

// Batched newd for USPP: computes deeq[b, is, na, ih, jh] = dvan + omega * sum_G Re(conj(qgm0) * veff_g * conj(eigts))
// Launch grid: B * nspin * nat * nh_tri blocks, 256 threads per block!
__global__ void k_batched_newd_us(
    int B, int ngm, int nspin, int nat, int nhm, int nh_tri,
    const int* __restrict__ active_b,
    const double* __restrict__ omega_b,
    const double* __restrict__ g_vec,       // [ngm * 3]
    const double* __restrict__ tau_all,     // [B * nat * 3]
    const int* __restrict__ ityp_all,       // [nat]
    const int* __restrict__ tvanp_all,      // [nsp]
    const int* __restrict__ nh_all,         // [nsp]
    const double* __restrict__ dvan,        // [nsp * nhm * nhm]
    const double2* __restrict__ qgm0,       // [nsp * nh_tri * ngm]
    const double2* __restrict__ veff_g,     // [B * nspin * ngm]
    double* __restrict__ deeq_all,  // [B * nspin * nat * nhm * nhm]
    int gst = 0,                            // per-slot stride of g_vec (0: one lattice shared by all b)
    long long qst = 0                       // per-slot stride of qgm0 (0: shared)
) {
    int blk = blockIdx.x;
    int ijh = blk % nh_tri;
    int rem = blk / nh_tri;
    int na = rem % nat;
    rem /= nat;
    int is = rem % nspin;
    int b = rem / nspin;
    if (b >= B || !active_b[b]) return;

    int nt = ityp_all[na];
    int nh_a = nh_all[nt];
    int nij = nh_a * (nh_a + 1) / 2;
    if (ijh >= nij) return;

    int ih = 0, acc_n = 0;
    while (ih < nh_a && acc_n + (nh_a - ih) <= ijh) {
        acc_n += (nh_a - ih);
        ih++;
    }
    int jh = ih + (ijh - acc_n);

    double* dq_dst = deeq_all + ((long long)b * nspin + is) * nat * nhm * nhm + (long long)na * nhm * nhm;
    double d0 = dvan[(long long)nt * nhm * nhm + jh * nhm + ih];
    if (!tvanp_all[nt]) {
        if (threadIdx.x == 0) {
            dq_dst[jh * nhm + ih] = d0;
            dq_dst[ih * nhm + jh] = d0;
        }
        return;
    }

    const double* tb = tau_all + (long long)b * nat * 3;
    double tx = tb[3 * na + 0], ty = tb[3 * na + 1], tz = tb[3 * na + 2];
    const double2* vg = veff_g + ((long long)b * nspin + is) * ngm;
    const double* gv = g_vec + (long long)b * gst * 3;
    const double2* qg = qgm0 + (long long)b * qst + ((long long)nt * nh_tri + ijh) * ngm;

    double lsum = 0.0;
    for (int ig = threadIdx.x; ig < ngm; ig += blockDim.x) {
        double arg = TPI * (gv[3 * ig + 0] * tx + gv[3 * ig + 1] * ty + gv[3 * ig + 2] * tz);
        double c = cos(arg), s = sin(arg); // conj(eigts) = exp(+i 2pi G.tau)
        double2 v = vg[ig];
        double vx = v.x * c - v.y * s;
        double vy = v.x * s + v.y * c;
        double2 q = qg[ig];
        lsum += q.x * vx + q.y * vy;
    }
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_down_sync(0xffffffff, lsum, off);
    __shared__ double sm[32];
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = lsum;
    __syncthreads();
    if (threadIdx.x == 0) {
        double tot = 0.0;
        int nw = (blockDim.x + 31) >> 5;
        for (int w = 0; w < nw; ++w) tot += sm[w];
        double val = d0 + omega_b[b] * tot;
        dq_dst[jh * nhm + ih] = val;
        dq_dst[ih * nhm + jh] = val;
    }
}

// Noncollinear newd (QE newd_nc): deeq_nc[b, 4, na, ih, jh] from the four spin components of deeq.
// deeq holds dvan + integral for every component (k_batched_newd_us); only the charge part keeps dvan.
__global__ void k_batched_newd_nc(
    int B, int nat, int nhm, int domag,
    const int* __restrict__ active_b,
    const int* __restrict__ ityp_all,       // [nat]
    const double* __restrict__ dvan,        // [nsp * nhm * nhm]
    const double* __restrict__ deeq_all,    // [B * 4 * nat * nhm * nhm]
    double2* __restrict__ deeq_nc_all       // [B * 4 * nat * nhm * nhm]
) {
    long long nh2 = (long long)nhm * nhm;
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= (long long)B * nat * nh2) return;
    long long e = tid % nh2;
    int na = (int)((tid / nh2) % nat);
    int b = (int)(tid / (nh2 * nat));
    if (!active_b[b]) return;
    double d0 = dvan[(long long)ityp_all[na] * nh2 + e];
    const double* dq = deeq_all + (long long)b * 4 * nat * nh2 + (long long)na * nh2 + e;
    double2* dn = deeq_nc_all + (long long)b * 4 * nat * nh2 + (long long)na * nh2 + e;
    long long sp = (long long)nat * nh2;
    double v = dq[0];
    double bx = domag ? dq[1 * sp] - d0 : 0.0;
    double by = domag ? dq[2 * sp] - d0 : 0.0;
    double bz = domag ? dq[3 * sp] - d0 : 0.0;
    dn[0 * sp] = make_double2(v + bz, 0.0);
    dn[1 * sp] = make_double2(bx, -by);
    dn[2 * sp] = make_double2(bx, by);
    dn[3 * sp] = make_double2(v - bz, 0.0);
}

// Extract smooth rhog[B*nspin, ngms] -> dense rhog[B*nspin, ngm] (zero-padded for ig >= ngms)
__global__ void k_batched_extract_rhogs_to_dense(
    int B_s, int ngms, int ngm, int nnr_s, double inv_Ns,
    const int* __restrict__ g_idx3d_s,
    const double2* __restrict__ fft_s,
    double2* __restrict__ rho_g_dense,
    int spins = 1, int gst = 0              // bs = b * spins + is; per-slot stride of g_idx3d (0: shared)
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)B_s * ngm;
    if (tid >= total) return;
    int ig = (int)(tid % ngm);
    int bs = (int)(tid / ngm);
    int idx3d = (ig < ngms) ? g_idx3d_s[(long long)(bs / spins) * gst + ig] : -1;
    if (idx3d >= 0) {
        double2 v = fft_s[(long long)bs * nnr_s + idx3d];
        rho_g_dense[tid] = make_double2(v.x * inv_Ns, v.y * inv_Ns);
    } else {
        rho_g_dense[tid] = make_double2(0.0, 0.0);
    }
}

// Scatter dense veff_g[B*nspin, ngm] (first ngms modes) -> smooth FFT grid [B*nspin, nnr_s]
__global__ void k_batched_scatter_g_to_smooth(
    int B_s, int ngms, int ngm, int nnr_s,
    const int* __restrict__ g_idx3d_s,
    const double2* __restrict__ g_dense,
    double2* __restrict__ fft_s,
    int spins = 1, int gst = 0              // bs = b * spins + is; per-slot stride of g_idx3d (0: shared)
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)B_s * ngms;
    if (tid >= total) return;
    int ig = (int)(tid % ngms);
    int bs = (int)(tid / ngms);
    int idx3d = g_idx3d_s[(long long)(bs / spins) * gst + ig];
    if (idx3d < 0) return;
    fft_s[(long long)bs * nnr_s + idx3d] = g_dense[(long long)bs * ngm + ig];
}

// ----------------------------------------------------------------------------
// 2e. Batched Davidson Kernels (Residuals, Convergence Mask, Preconditioning,
//     Gram-eigensolve scaling, Hermitian matrix sanitization)
// ----------------------------------------------------------------------------
// Compact unconverged W columns per c into contiguous 0..m_c-1 (and count per-c unconverged bands!)
// Supports BOTH NC (spsi == psi, sdiag_c == nullptr) AND USPP (spsi == S|psi>, sdiag_c == diag(S))!
__global__ void k_batched_dav_residual_precond_compact(
    int C, int nbnd, int npwx, int npol, int ld_cols,
    const int* __restrict__ chunk_b,
    const int* __restrict__ chunk_k,
    const int* __restrict__ ngk_all,
    int nks_stride,
    const double* __restrict__ ethr_b,     // [B]
    const int* __restrict__ nocc_b,        // [B]
    const double* __restrict__ ew_c,       // [C * ld_ew]
    int ld_ew,
    const double* __restrict__ hdiag_c,    // [C * npol * npwx]
    const double* __restrict__ sdiag_c,    // [C * npol * npwx] or nullptr (NC)
    const double2* __restrict__ spsi,      // [C * ld_cols * kdim] (psi for NC, S*psi for USPP)
    const double2* __restrict__ hpsi,      // [C * ld_cols * kdim]
    double2* __restrict__ w_out,           // [C * nbnd * kdim]
    int* __restrict__ unconv_per_c,        // [C] (zeroed before)
    int* __restrict__ unconv_cols_c        // [C * nbnd]: packed list of unconverged ib per c
) {
    int idx_cb = blockIdx.x;
    if (idx_cb >= C * nbnd) return;
    int ib = idx_cb % nbnd;
    int c = idx_cb / nbnd;
    int b = chunk_b[c];
    int k = chunk_k[c];
    int npw = ngk_all[b * nks_stride + k];
    int kdim = npol * npwx;

    double e_val = ew_c[(long long)c * ld_ew + ib];
    double thr = ethr_b[b];
    if (ib >= nocc_b[b]) thr = fmax(100.0 * thr, 1.0e-5);

    const double2* p_col = spsi + ((long long)c * ld_cols + ib) * kdim;
    const double2* hp_col = hpsi + ((long long)c * ld_cols + ib) * kdim;
    const double* hd = hdiag_c + (long long)c * kdim;
    const double* sd = sdiag_c ? (sdiag_c + (long long)c * kdim) : nullptr;

    // Pass 1: residual norm^2 and preconditioned search norm^2
    double lsum_r = 0.0, lsum_w = 0.0;
    for (int idx = threadIdx.x; idx < kdim; idx += blockDim.x) {
        int ig = idx % npwx;
        if (ig < npw) {
            double2 pv = p_col[idx];
            double2 hv = hp_col[idx];
            double rx = hv.x - e_val * pv.x;
            double ry = hv.y - e_val * pv.y;
            lsum_r += rx * rx + ry * ry;
            double sv = sd ? sd[idx] : 1.0;
            double x = hd[idx] - e_val * sv;
            double d = 0.5 * (1.0 + x + sqrt(1.0 + (x - 1.0) * (x - 1.0)));
            double inv_d = 1.0 / d;
            double wx = rx * inv_d, wy = ry * inv_d;
            lsum_w += wx * wx + wy * wy;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        lsum_r += __shfl_down_sync(0xffffffff, lsum_r, off);
        lsum_w += __shfl_down_sync(0xffffffff, lsum_w, off);
    }
    __shared__ double sm_r[32], sm_w[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) { sm_r[wid] = lsum_r; sm_w[wid] = lsum_w; }
    __syncthreads();
    __shared__ int dst_col_s;
    __shared__ double inv_wnorm_s;
    if (threadIdx.x == 0) {
        double tot_r = 0.0, tot_w = 0.0;
        int nw = (blockDim.x + 31) >> 5;
        for (int w = 0; w < nw; ++w) { tot_r += sm_r[w]; tot_w += sm_w[w]; }
        if (tot_r < thr || tot_w < 1.0e-30) {
            dst_col_s = -1;
            inv_wnorm_s = 0.0;
        } else {
            int pos = atomicAdd(&unconv_per_c[c], 1);
            unconv_cols_c[(long long)c * nbnd + pos] = ib;
            dst_col_s = pos;
            inv_wnorm_s = rsqrt(tot_w);
        }
    }
    __syncthreads();

    if (dst_col_s >= 0) {
        double2* w_dst = w_out + ((long long)c * nbnd + dst_col_s) * kdim;
        double sc = inv_wnorm_s;
        for (int idx = threadIdx.x; idx < kdim; idx += blockDim.x) {
            int ig = idx % npwx;
            if (ig < npw) {
                double2 pv = p_col[idx];
                double2 hv = hp_col[idx];
                double rx = hv.x - e_val * pv.x;
                double ry = hv.y - e_val * pv.y;
                double sv = sd ? sd[idx] : 1.0;
                double x = hd[idx] - e_val * sv;
                double d = 0.5 * (1.0 + x + sqrt(1.0 + (x - 1.0) * (x - 1.0)));
                double inv_d = sc / d;
                w_dst[idx] = make_double2(rx * inv_d, ry * inv_d);
            } else {
                w_dst[idx] = make_double2(0.0, 0.0);
            }
        }
    }
}

// Re-normalize columns 0..m_max-1 of W[C, ld_w, kdim] (in Euclidean or S-metric if sw_mat != nullptr)
__global__ void k_batched_renorm_w(
    int C, int m_max, int ld_w, int kdim,
    const int* __restrict__ unconv_per_c,
    double2* __restrict__ w_mat,
    double2* __restrict__ sw_mat = nullptr
) {
    int idx_cm = blockIdx.x;
    if (idx_cm >= C * m_max) return;
    int col_i = idx_cm % m_max;
    int c = idx_cm / m_max;
    double2* col = w_mat + ((long long)c * ld_w + col_i) * kdim;
    double2* scol = sw_mat ? (sw_mat + ((long long)c * ld_w + col_i) * kdim) : nullptr;
    if (col_i >= unconv_per_c[c]) {
        for (int i = threadIdx.x; i < kdim; i += blockDim.x) {
            col[i] = make_double2(0.0, 0.0);
            if (scol) scol[i] = make_double2(0.0, 0.0);
        }
        return;
    }
    double lsum = 0.0;
    for (int i = threadIdx.x; i < kdim; i += blockDim.x) {
        double2 v = col[i];
        double2 sv = scol ? scol[i] : v;
        lsum += v.x * sv.x + v.y * sv.y;
    }
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_down_sync(0xffffffff, lsum, off);
    __shared__ double sm[32];
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = lsum;
    __syncthreads();
    __shared__ double sc;
    if (threadIdx.x == 0) {
        double tot = 0.0;
        int nw = (blockDim.x + 31) >> 5;
        for (int w = 0; w < nw; ++w) tot += sm[w];
        sc = (tot > 1.0e-14) ? rsqrt(tot) : 0.0;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < kdim; i += blockDim.x) {
        double2 v = col[i];
        col[i] = make_double2(v.x * sc, v.y * sc);
        if (scol) {
            double2 sv = scol[i];
            scol[i] = make_double2(sv.x * sc, sv.y * sc);
        }
    }
}

// Copy single active slot src_c -> dst_c across psi, hpsi, spsi, xi_c, hdiag, sdiag, vkb, ew
__global__ void k_batched_move_chunk_slots(
    int n_mv, long long mv_n,              // mv_n = max(nbnd * kdim, nkb * npwx) elements per move
    const int* __restrict__ src_list, const int* __restrict__ dst_list, // [n_mv], disjoint
    int nbnd, int kdim, int nvecx, int npwx, int nkb, int ld_ew,
    double2* __restrict__ psi, double2* __restrict__ hpsi, double2* __restrict__ spsi,
    double2* __restrict__ w_dir, double2* __restrict__ xi_c,
    double* __restrict__ hdiag, double* __restrict__ sdiag,
    double2* __restrict__ vkb_c, double* __restrict__ ew_c
) {
    long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n_mv * mv_n) return;
    long long src_c = src_list[gid / mv_n], dst_c = dst_list[gid / mv_n], tid = gid % mv_n;
    if (tid < (long long)nbnd * kdim) {
        long long d = dst_c * nvecx * kdim + tid, s = src_c * nvecx * kdim + tid;
        long long dn = dst_c * nbnd * kdim + tid, sn = src_c * nbnd * kdim + tid;
        psi[d] = psi[s];
        hpsi[d] = hpsi[s];
        if (spsi) spsi[d] = spsi[s];
        w_dir[dn] = w_dir[sn];
        if (xi_c) xi_c[dn] = xi_c[sn];
    }
    if (tid < kdim) {
        hdiag[dst_c * kdim + tid] = hdiag[src_c * kdim + tid];
        if (sdiag) sdiag[dst_c * kdim + tid] = sdiag[src_c * kdim + tid];
    }
    long long vkb_n = (long long)nkb * npwx;
    if (vkb_c && tid < vkb_n) vkb_c[dst_c * vkb_n + tid] = vkb_c[src_c * vkb_n + tid];
    if (tid < ld_ew) ew_c[dst_c * ld_ew + tid] = ew_c[src_c * ld_ew + tid];
}

// Scale eigenvectors U of Gram matrix G = W^H W by 1/sqrt(lambda) (zeroing lambda < 1e-12)
// and record valid_mask[c, j] = (lambda >= 1e-12)
__global__ void k_batched_gram_invsqrt(
    int C, int m,
    const double* __restrict__ evals, // [C * m]
    double2* __restrict__ U,          // [C * m * m] (col-major per c)
    int* __restrict__ valid_mask      // [C * m]
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)C * m * m;
    if (tid >= total) return;

    int row = (int)(tid % m);
    long long cj = tid / m;
    int col = (int)(cj % m);
    int c = (int)(cj / m);

    double lam = evals[(long long)c * m + col];
    double scale = (lam > 1.0e-12) ? rsqrt(lam) : 0.0;
    if (row == 0) valid_mask[(long long)c * m + col] = (lam > 1.0e-12) ? 1 : 0;
    double2 u = U[tid];
    U[tid] = make_double2(u.x * scale, u.y * scale);
}

// Hermitize Hc[C, n, n] and set invalid/dummy basis columns (j >= nbnd with valid_mask==0)
// to decoupled +1e4 diagonal entries: above every wanted band, but small enough that the
// eigensolver's norm-relative error stays far below the Davidson threshold.
__global__ void k_batched_sanitize_hc(
    int C, int n, int nbnd,
    const int* __restrict__ valid_mask, // [C * (n - nbnd)] or nullptr
    double2* __restrict__ Hc            // [C * n * n]
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)C * n * n;
    if (tid >= total) return;

    int i = (int)(tid % n);
    long long cj = tid / n;
    int j = (int)(cj % n);
    int c = (int)(cj / n);

    if (i > j) return;  // handle pair (i, j) and (j, i) together

    int vi = (i < nbnd || valid_mask == nullptr) ? 1 : valid_mask[(long long)c * (n - nbnd) + (i - nbnd)];
    int vj = (j < nbnd || valid_mask == nullptr) ? 1 : valid_mask[(long long)c * (n - nbnd) + (j - nbnd)];
    long long base = (long long)c * n * n;

    if (!vi || !vj) {
        if (i == j) {
            Hc[base + (long long)j * n + i] = make_double2(1.0e4 + (double)i, 0.0);
        } else {
            Hc[base + (long long)j * n + i] = make_double2(0.0, 0.0);
            Hc[base + (long long)i * n + j] = make_double2(0.0, 0.0);
        }
    } else if (i == j) {
        double2 v = Hc[base + (long long)i * n + i];
        Hc[base + (long long)i * n + i] = make_double2(v.x, 0.0);
    } else {
        double2 a = Hc[base + (long long)j * n + i];
        double2 b = Hc[base + (long long)i * n + j];
        double re = 0.5 * (a.x + b.x);
        double im = 0.5 * (a.y - b.y);
        Hc[base + (long long)j * n + i] = make_double2(re, im);
        Hc[base + (long long)i * n + j] = make_double2(re, -im);
    }
}

// Copy [C, m, kdim] between strided layouts (ld_src -> ld_dst)
__global__ void k_batched_copy_cols(
    int C, int m, int kdim,
    const double2* __restrict__ src, int ld_src, int off_src,
    double2* __restrict__ dst, int ld_dst, int off_dst
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)C * m * kdim;
    if (tid >= total) return;
    int r = (int)(tid % kdim);
    long long cm = tid / kdim;
    int j = (int)(cm % m);
    int c = (int)(cm / m);
    dst[((long long)c * ld_dst + (off_dst + j)) * kdim + r] =
        src[((long long)c * ld_src + (off_src + j)) * kdim + r];
}

// Move the G-sphere of n_f fields from one FFT box to another (dst zeroed beforehand)
__global__ void k_regrid_sphere(
    int n_f, int ngm, int nnr_src, int nnr_dst,
    const int* __restrict__ idx_src, const int* __restrict__ idx_dst, // [ngm]
    const double2* __restrict__ src, double2* __restrict__ dst        // [n_f * nnr]
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= (long long)n_f * ngm) return;
    int ig = (int)(tid % ngm);
    long long f = tid / ngm;
    double2 v = src[f * nnr_src + idx_src[ig]];
    dst[f * nnr_dst + idx_dst[ig]] = make_double2(v.x / nnr_src, v.y / nnr_src);
}

// Copy evc_all[b, k] <-> psi_c[c]
__global__ void k_batched_evc_transfer(
    int C, int nbnd, int kdim, int ld_psi, int nks_stride, int dir, // 0: evc->psi, 1: psi->evc
    const int* __restrict__ chunk_b,
    const int* __restrict__ chunk_k,
    double2* __restrict__ evc_all, // [B * nks * nbnd * kdim]
    double2* __restrict__ psi_c,   // [C * ld_psi * kdim]
    const int* __restrict__ row_c = nullptr // [C] row of psi_c per entry (nullptr: identity)
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)C * nbnd * kdim;
    if (tid >= total) return;
    int r = (int)(tid % kdim);
    long long cm = tid / kdim;
    int j = (int)(cm % nbnd);
    int c = (int)(cm / nbnd);
    int bk = chunk_b[c] * nks_stride + chunk_k[c];
    long long e_idx = ((long long)bk * nbnd + j) * kdim + r;
    long long p_idx = ((long long)(row_c ? row_c[c] : c) * ld_psi + j) * kdim + r;
    if (dir == 0) psi_c[p_idx] = evc_all[e_idx];
    else evc_all[e_idx] = psi_c[p_idx];
}

// ----------------------------------------------------------------------------
// 2f. Batched sum_band Accumulation Kernel
// ----------------------------------------------------------------------------
__global__ void k_batched_accum_rho(
    int n_items, int nnr_s, int nspin, int npol, int domag, int nks_stride, int nbnd,
    const int* __restrict__ item_b,
    const int* __restrict__ item_k,
    const int* __restrict__ item_ib,
    const int* __restrict__ isk_all,
    const double* __restrict__ wg_all,     // [B * nks * nbnd]
    const double* __restrict__ omega_b,    // [B]
    const double2* __restrict__ fft_buf,   // [n_items * npol * nnr_s]
    double* __restrict__ rho_r_out         // [B * nspin * nnr_s]
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)n_items * nnr_s;
    if (tid >= total) return;

    int ir = (int)(tid % nnr_s);
    int it = (int)(tid / nnr_s);
    int b = item_b[it];
    int k = item_k[it];
    int ib = item_ib[it];
    double w = wg_all[((long long)b * nks_stride + k) * nbnd + ib] / omega_b[b];
    if (fabs(w) < 1e-18) return;

    if (npol == 2) {
        double2 p0 = fft_buf[(long long)(it * 2 + 0) * nnr_s + ir];
        double2 p1 = fft_buf[(long long)(it * 2 + 1) * nnr_s + ir];
        double n0 = p0.x * p0.x + p0.y * p0.y;
        double n1 = p1.x * p1.x + p1.y * p1.y;
        double* rb = rho_r_out + (long long)b * nspin * nnr_s;
        atomicAdd(&rb[0 * nnr_s + ir], w * (n0 + n1));
        if (domag) {
            double mx = 2.0 * (p0.x * p1.x + p0.y * p1.y);
            double my = 2.0 * (p0.x * p1.y - p0.y * p1.x);
            double mz = n0 - n1;
            atomicAdd(&rb[1 * nnr_s + ir], w * mx);
            atomicAdd(&rb[2 * nnr_s + ir], w * my);
            atomicAdd(&rb[3 * nnr_s + ir], w * mz);
        }
    } else {
        double2 p = fft_buf[(long long)it * nnr_s + ir];
        double val = w * (p.x * p.x + p.y * p.y);
        double* rb = rho_r_out + (long long)b * nspin * nnr_s;
        if (nspin == 1) {
            atomicAdd(&rb[ir], val);
        } else {
            int is = isk_all[b * nks_stride + k];
            // QE nspin=2 convention: rho(:,0) = rho_up + rho_dn, rho(:,1) = rho_up - rho_dn
            atomicAdd(&rb[0 * nnr_s + ir], val);
            atomicAdd(&rb[1 * nnr_s + ir], (is == 0) ? val : -val);
        }
    }
}

// ----------------------------------------------------------------------------
// 2g. Batched Real <-> G-space FFT Pack/Unpack & Exact G-space sym_rho
// ----------------------------------------------------------------------------
__global__ void k_batched_pack_real_to_cpx(
    int B_nspin, int nnr,
    const double* __restrict__ r_in,
    double2* __restrict__ c_out
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)B_nspin * nnr;
    if (tid >= total) return;
    c_out[tid] = make_double2(r_in[tid], 0.0);
}

__global__ void k_batched_extract_rhog(
    int B_nspin, int ngm, int nnr, double inv_N,
    const int* __restrict__ g_idx3d,
    const double2* __restrict__ c_in,
    double2* __restrict__ g_out,
    int spins = 1, int gst = 0              // bs = b * spins + is; per-slot stride of g_idx3d (0: shared)
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)B_nspin * ngm;
    if (tid >= total) return;
    int ig = (int)(tid % ngm);
    int bs = (int)(tid / ngm);
    int idx3d = g_idx3d[(long long)(bs / spins) * gst + ig];
    double2 v = (idx3d >= 0) ? c_in[(long long)bs * nnr + idx3d] : make_double2(0.0, 0.0);
    g_out[tid] = make_double2(v.x * inv_N, v.y * inv_N);
}

__global__ void k_batched_scatter_rhog(
    int B_nspin, int ngm, int nnr,
    const int* __restrict__ g_idx3d,
    const double2* __restrict__ g_in,
    double2* __restrict__ c_out,
    int spins = 1, int gst = 0              // bs = b * spins + is; per-slot stride of g_idx3d (0: shared)
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)B_nspin * ngm;
    if (tid >= total) return;
    int ig = (int)(tid % ngm);
    int bs = (int)(tid / ngm);
    int idx3d = g_idx3d[(long long)(bs / spins) * gst + ig];
    if (idx3d < 0) return;
    c_out[(long long)bs * nnr + idx3d] = g_in[tid];
}

__global__ void k_batched_cpx_to_real(
    int B_nspin, int nnr,
    const double2* __restrict__ c_in,
    double* __restrict__ r_out
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)B_nspin * nnr;
    if (tid >= total) return;
    r_out[tid] = c_in[tid].x;
}

// Exact batched G-space crystal + magnetic spin-rotation symmetrization
__global__ void k_batched_sym_rho_g(
    int B, int ngm, int nspin, int max_nsym, int colin_mag,
    const int* __restrict__ active_b,
    const int* __restrict__ nsym_b,          // [B]
    const int* __restrict__ sym_irot_b,      // [B * max_nsym * ngm] (or shared)
    const double2* __restrict__ sym_phase_b, // [B * max_nsym * ngm]
    const double* __restrict__ sym_mag_b,    // [B * max_nsym * 9]
    const int* __restrict__ sym_trev_inv_b,  // [B * max_nsym] (t_rev(invs(ns)))
    int shared_sym,
    const double2* __restrict__ rhog_in,     // [B * nspin * ngm]
    double2* __restrict__ rhog_out           // [B * nspin * ngm]
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)B * ngm;
    if (tid >= total) return;

    int ig = (int)(tid % ngm);
    int b = (int)(tid / ngm);
    if (!active_b[b]) return;

    int ns_cnt = nsym_b[b];
    const double2* gin = rhog_in + (long long)b * nspin * ngm;
    double2* gout = rhog_out + (long long)b * nspin * ngm;

    if (ns_cnt <= 1) {
        for (int is = 0; is < nspin; ++is) gout[(long long)is * ngm + ig] = gin[(long long)is * ngm + ig];
        return;
    }

    int sb = shared_sym ? 0 : b;
    const int* irot = sym_irot_b + (long long)sb * max_nsym * ngm;
    const double2* phs = sym_phase_b + (long long)sb * max_nsym * ngm;
    const double* mm = sym_mag_b + (long long)sb * max_nsym * 9;
    const int* trev_inv = sym_trev_inv_b + (long long)sb * max_nsym;
    double inv_ns = 1.0 / (double)ns_cnt;

    if (nspin == 1) {
        double2 sum0 = make_double2(0.0, 0.0);
        for (int ns = 0; ns < ns_cnt; ++ns) {
            int isg = irot[(long long)ns * ngm + ig];
            double2 ph = phs[(long long)ns * ngm + ig];
            sum0 = cadd(sum0, cmul(gin[isg], ph));
        }
        gout[ig] = make_double2(sum0.x * inv_ns, sum0.y * inv_ns);
    } else if (nspin == 2) {
        double2 sum0 = make_double2(0.0, 0.0);
        double2 sum1 = make_double2(0.0, 0.0);
        for (int ns = 0; ns < ns_cnt; ++ns) {
            int isg = irot[(long long)ns * ngm + ig];
            double2 ph = phs[(long long)ns * ngm + ig];
            double2 r0 = cmul(gin[0 * ngm + isg], ph);
            double2 r1 = cmul(gin[1 * ngm + isg], ph);
            if (colin_mag == 2 && trev_inv[ns] == 1) {
                r1 = make_double2(-r1.x, -r1.y);
            }
            sum0 = cadd(sum0, r0);
            sum1 = cadd(sum1, r1);
        }
        gout[0 * ngm + ig] = make_double2(sum0.x * inv_ns, sum0.y * inv_ns);
        gout[1 * ngm + ig] = make_double2(sum1.x * inv_ns, sum1.y * inv_ns);
    } else {
        // nspin == 4: charge + 3D rotated magnetization
        double2 s0 = make_double2(0.0, 0.0);
        double2 sx = make_double2(0.0, 0.0);
        double2 sy = make_double2(0.0, 0.0);
        double2 sz = make_double2(0.0, 0.0);
        for (int ns = 0; ns < ns_cnt; ++ns) {
            int isg = irot[(long long)ns * ngm + ig];
            double2 ph = phs[(long long)ns * ngm + ig];
            const double* M = mm + 9 * ns;
            s0 = cadd(s0, cmul(gin[0 * ngm + isg], ph));
            double2 m0 = cmul(gin[1 * ngm + isg], ph);
            double2 m1 = cmul(gin[2 * ngm + isg], ph);
            double2 m2 = cmul(gin[3 * ngm + isg], ph);
            sx.x += M[0] * m0.x + M[1] * m1.x + M[2] * m2.x;
            sx.y += M[0] * m0.y + M[1] * m1.y + M[2] * m2.y;
            sy.x += M[3] * m0.x + M[4] * m1.x + M[5] * m2.x;
            sy.y += M[3] * m0.y + M[4] * m1.y + M[5] * m2.y;
            sz.x += M[6] * m0.x + M[7] * m1.x + M[8] * m2.x;
            sz.y += M[6] * m0.y + M[7] * m1.y + M[8] * m2.y;
        }
        gout[0 * ngm + ig] = make_double2(s0.x * inv_ns, s0.y * inv_ns);
        gout[1 * ngm + ig] = make_double2(sx.x * inv_ns, sx.y * inv_ns);
        gout[2 * ngm + ig] = make_double2(sy.x * inv_ns, sy.y * inv_ns);
        gout[3 * ngm + ig] = make_double2(sz.x * inv_ns, sz.y * inv_ns);
    }
}

// ----------------------------------------------------------------------------
// 2h. Batched Hartree Potential + Energy (in G-space) across B
// ----------------------------------------------------------------------------
__global__ void k_batched_v_hartree(
    int B, int ngm, int nspin, int nnr, int gstart,
    const int* __restrict__ active_b,
    const double* __restrict__ tpiba2_b,
    const double* __restrict__ omega_b,
    const double* __restrict__ gg,
    const int* __restrict__ g_idx3d,
    const double2* __restrict__ rho_g, // [B * nspin * ngm]
    double2* __restrict__ vh_fft,      // [B * nnr] (must be zeroed before)
    double* __restrict__ ehart_b,  // [B] (must be zeroed before)
    int gst = 0                             // per-slot stride of the G tables (0: one lattice shared by all b)
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)B * ngm;
    if (tid >= total) return;

    int ig = (int)(tid % ngm);
    int b = (int)(tid / ngm);
    if (!active_b[b]) return;
    if (ig < gstart - 1) return;  // skip G=0

    long long gi = (long long)b * gst + ig;
    if (g_idx3d[gi] < 0) return;  // padding

    double fac = (E2 * FPI / tpiba2_b[b]) / gg[gi];
    double2 rg = rho_g[(long long)b * nspin * ngm + ig];
    vh_fft[(long long)b * nnr + g_idx3d[gi]] = make_double2(rg.x * fac, rg.y * fac);

    double e_contrib = 0.5 * omega_b[b] * fac * (rg.x * rg.x + rg.y * rg.y);
    atomicAdd(&ehart_b[b], e_contrib);
}

// ----------------------------------------------------------------------------
// 2i. Exact QE LDA (Slater + PW92) & GGA (PBE / PBEsol) Device Functions
//     Matches /opt/qe-vyvanse/XClib/ to machine precision (~1e-15)!
// ----------------------------------------------------------------------------
__device__ __forceinline__ void dev_slater(double rs, double& ex, double& vx) {
    constexpr double f = -0.687247939924714;
    constexpr double alpha = 2.0 / 3.0;
    ex = f * alpha / rs;
    vx = (4.0 / 3.0) * ex;
}

__device__ __forceinline__ void dev_slater_spin(double rho, double zeta, double& ex, double& vx_up, double& vx_dw) {
    constexpr double f = -1.10783814957303361;
    constexpr double alpha = 2.0 / 3.0;
    constexpr double p43 = 4.0 / 3.0;
    double r_up = cbrt(fmax(0.0, (1.0 + zeta) * rho));
    double r_dw = cbrt(fmax(0.0, (1.0 - zeta) * rho));
    double exup = f * alpha * r_up;
    double exdw = f * alpha * r_dw;
    vx_up = p43 * exup;
    vx_dw = p43 * exdw;
    ex = 0.5 * ((1.0 + zeta) * exup + (1.0 - zeta) * exdw);
}

__device__ __forceinline__ void dev_pw(double rs, double& ec, double& vc) {
    constexpr double a = 0.031091, a1 = 0.21370;
    constexpr double b1 = 7.5957, b2 = 3.5876, b3 = 1.6382, b4 = 0.49294;
    double rs12 = sqrt(rs);
    double rs32 = rs * rs12;
    double rs2 = rs * rs;
    double om = 2.0 * a * (b1 * rs12 + b2 * rs + b3 * rs32 + b4 * rs2);
    double dom = 2.0 * a * (0.5 * b1 * rs12 + b2 * rs + 1.5 * b3 * rs32 + 2.0 * b4 * rs2);
    double olog = log(1.0 + 1.0 / om);
    ec = -2.0 * a * (1.0 + a1 * rs) * olog;
    vc = -2.0 * a * (1.0 + (2.0 / 3.0) * a1 * rs) * olog
         - (2.0 / 3.0) * a * (1.0 + a1 * rs) * dom / (om * (om + 1.0));
}

__device__ __forceinline__ void dev_pw_spin(double rs, double zeta, double& ec, double& vc_up, double& vc_dw) {
    constexpr double a = 0.031091, a1 = 0.21370, b1 = 7.5957, b2 = 3.5876, b3 = 1.6382, b4 = 0.49294;
    constexpr double ap = 0.015545, a1p = 0.20548, b1p = 14.1189, b2p = 6.1977, b3p = 3.3662, b4p = 0.62517;
    constexpr double aa = 0.016887, a1a = 0.11125, b1a = 10.357, b2a = 3.6231, b3a = 0.88026, b4a = 0.49671;
    constexpr double fz0 = 1.709921;

    double z2 = zeta * zeta, z3 = z2 * zeta, z4 = z3 * zeta;
    double rs12 = sqrt(rs), rs32 = rs * rs12, rs2 = rs * rs;

    double om = 2.0 * a * (b1 * rs12 + b2 * rs + b3 * rs32 + b4 * rs2);
    double dom = 2.0 * a * (0.5 * b1 * rs12 + b2 * rs + 1.5 * b3 * rs32 + 2.0 * b4 * rs2);
    double olog = log(1.0 + 1.0 / om);
    double epwc = -2.0 * a * (1.0 + a1 * rs) * olog;
    double vpwc = -2.0 * a * (1.0 + (2.0 / 3.0) * a1 * rs) * olog
                  - (2.0 / 3.0) * a * (1.0 + a1 * rs) * dom / (om * (om + 1.0));

    double omp = 2.0 * ap * (b1p * rs12 + b2p * rs + b3p * rs32 + b4p * rs2);
    double domp = 2.0 * ap * (0.5 * b1p * rs12 + b2p * rs + 1.5 * b3p * rs32 + 2.0 * b4p * rs2);
    double ologp = log(1.0 + 1.0 / omp);
    double epwcp = -2.0 * ap * (1.0 + a1p * rs) * ologp;
    double vpwcp = -2.0 * ap * (1.0 + (2.0 / 3.0) * a1p * rs) * ologp
                   - (2.0 / 3.0) * ap * (1.0 + a1p * rs) * domp / (omp * (omp + 1.0));

    double oma = 2.0 * aa * (b1a * rs12 + b2a * rs + b3a * rs32 + b4a * rs2);
    double doma = 2.0 * aa * (0.5 * b1a * rs12 + b2a * rs + 1.5 * b3a * rs32 + 2.0 * b4a * rs2);
    double ologa = log(1.0 + 1.0 / oma);
    double alpha = 2.0 * aa * (1.0 + a1a * rs) * ologa;
    double vpwca = 2.0 * aa * (1.0 + (2.0 / 3.0) * a1a * rs) * ologa
                   + (2.0 / 3.0) * aa * (1.0 + a1a * rs) * doma / (oma * (oma + 1.0));

    double p1 = pow(fmax(0.0, 1.0 + zeta), 1.0 / 3.0);
    double m1 = pow(fmax(0.0, 1.0 - zeta), 1.0 / 3.0);
    double denom_f = pow(2.0, 4.0 / 3.0) - 2.0;
    double fz = (p1 * (1.0 + zeta) + m1 * (1.0 - zeta) - 2.0) / denom_f;
    double dfz = (p1 - m1) * (4.0 / (3.0 * denom_f));

    ec = epwc + alpha * fz * (1.0 - z4) / fz0 + (epwcp - epwc) * fz * z4;
    double common = vpwc + vpwca * fz * (1.0 - z4) / fz0 + (vpwcp - vpwc) * fz * z4;
    double dterm = (alpha / fz0) * (dfz * (1.0 - z4) - 4.0 * fz * z3)
                 + (epwcp - epwc) * (dfz * z4 + 4.0 * fz * z3);
    vc_up = common + dterm * (1.0 - zeta);
    vc_dw = common - dterm * (1.0 + zeta);
}

__device__ __forceinline__ void dev_pbex(double rho, double grho2, int is_pbesol,
                                         double& sx, double& v1x, double& v2x) {
    constexpr double third = 1.0 / 3.0;
    constexpr double c1 = 0.75 / PI;
    constexpr double c2 = 3.093667726280136;
    constexpr double c5 = 4.0 * third;
    const double kap = 0.804;
    const double mu = is_pbesol ? 0.12345679012345679 : 0.2195149727645171;

    double agrho = sqrt(grho2);
    double kf = c2 * cbrt(rho);
    double dsg = 0.5 / kf;
    double s1 = agrho * dsg / rho;
    double s2 = s1 * s1;
    double f1 = s2 * mu / kap;
    double f2 = 1.0 + f1;
    double f3 = kap / f2;
    double fx = kap - f3;
    double exunif = -c1 * kf;
    double sx_s = exunif * fx;
    double dxunif = exunif * third;
    double ds = -c5 * s1;
    double dfx = 2.0 * mu * s1 / (f2 * f2);
    v1x = sx_s + dxunif * fx + exunif * dfx * ds;
    v2x = exunif * dfx * dsg / agrho;
    sx = sx_s * rho;
}

__device__ __forceinline__ void dev_pbec(double rho, double grho2, int is_pbesol,
                                         double& sc, double& v1c, double& v2c) {
    constexpr double ga = 0.0310906908696548950;
    constexpr double pi34 = 0.6203504908994;
    constexpr double xkf = 1.919158292677513;
    constexpr double xks = 1.128379167095513;
    const double be = is_pbesol ? 0.046 : 0.06672455060314922;

    double rs = pi34 / cbrt(rho);
    double ec, vc;
    dev_pw(rs, ec, vc);
    double kf = xkf / rs;
    double ks = xks * sqrt(kf);
    double t = sqrt(grho2) / (2.0 * ks * rho);
    double expe = exp(-ec / ga);
    double af = (be / ga) / (expe - 1.0);
    double bf = expe * (vc - ec);
    double y = af * t * t;
    double denom = 1.0 + y + y * y;
    double xy = (1.0 + y) / denom;
    double qy = y * y * (2.0 + y) / (denom * denom);
    double s1 = 1.0 + (be / ga) * t * t * xy;
    double h0 = ga * log(s1);
    double dh0 = be * t * t / s1 * (-(7.0 / 3.0) * xy - qy * (af * bf / be - 7.0 / 3.0));
    double ddh0 = be / (2.0 * ks * ks * rho) * (xy - qy) / s1;
    sc = rho * h0;
    v1c = h0 + dh0;
    v2c = ddh0;
}

__device__ __forceinline__ void dev_pbec_spin(double rho, double zeta, double grho2, int is_pbesol,
                                              double& sc, double& v1c_up, double& v1c_dw, double& v2c) {
    constexpr double ga = 0.031091;
    constexpr double pi34 = 0.6203504908994;
    constexpr double xkf = 1.919158292677513;
    constexpr double xks = 1.128379167095513;
    const double be = is_pbesol ? 0.046 : 0.06672455060314922;

    double rs = pi34 / cbrt(rho);
    double ec, vc_up, vc_dn;
    dev_pw_spin(rs, zeta, ec, vc_up, vc_dn);
    double kf = xkf / rs;
    double ks = xks * sqrt(kf);

    double zp = fmax(1e-14, 1.0 + zeta);
    double zm = fmax(1e-14, 1.0 - zeta);
    double fz = 0.5 * (pow(zp, 2.0 / 3.0) + pow(zm, 2.0 / 3.0));
    double fz2 = fz * fz, fz3 = fz2 * fz;
    double dfz = (pow(zp, -1.0 / 3.0) - pow(zm, -1.0 / 3.0)) / 3.0;

    double t = sqrt(grho2) / (2.0 * fz * ks * rho);
    double expe = exp(-ec / (fz3 * ga));
    double af = (be / ga) / (expe - 1.0);
    double bfup = expe * (vc_up - ec) / fz3;
    double bfdw = expe * (vc_dn - ec) / fz3;
    double y = af * t * t;
    double denom = 1.0 + y + y * y;
    double xy = (1.0 + y) / denom;
    double qy = y * y * (2.0 + y) / (denom * denom);
    double s1 = 1.0 + (be / ga) * t * t * xy;
    double h0 = fz3 * ga * log(s1);
    double dh0up = be * t * t * fz3 / s1 * (-(7.0 / 3.0) * xy - qy * (af * bfup / be - 7.0 / 3.0));
    double dh0dw = be * t * t * fz3 / s1 * (-(7.0 / 3.0) * xy - qy * (af * bfdw / be - 7.0 / 3.0));
    double zterm = (3.0 * h0 / fz - be * t * t * fz2 / s1 *
                    (2.0 * xy - qy * (3.0 * af * expe * ec / (fz3 * be) + 2.0))) * dfz;
    double dh0zup = zterm * (1.0 - zeta);
    double dh0zdw = -zterm * (1.0 + zeta);
    double ddh0 = be * fz / (2.0 * ks * ks * rho) * (xy - qy) / s1;

    sc = rho * h0;
    v1c_up = h0 + dh0up + dh0zup;
    v1c_dw = h0 + dh0dw + dh0zdw;
    v2c = ddh0;
}

}  // namespace vyv_batch

#include "vyvanse_batched_dfpt.cuh"

namespace vyv_batch {

// Batched LDA XC + prepare rhoaux(r) for GGA across [B, nnr]
// Supports exact hybrid LDA scaling (PBE0 iexch==6 -> (1-alpha)*slater; HF iexch==5 -> 0; HSE iexch==1 -> 1.0)
// icorr==0 (HF) has no correlation; every other supported functional uses PW92
__global__ void k_batched_lda_xc(
    int B, int nnr, int nspin, int domag, int iexch, int icorr, double exx_fraction,
    const int* __restrict__ active_b,
    const int* __restrict__ exx_started_b, // [B] or nullptr
    const int* __restrict__ lsign_b,       // [B]
    const double* __restrict__ ux_b,       // [B * 3]
    const double* __restrict__ omega_b,
    const double* __restrict__ rho_r,      // [B * nspin * nnr]
    const double* __restrict__ rho_core,   // [B * nnr]
    double* __restrict__ v_xc_out,         // [B * nspin * nnr]
    double* __restrict__ rhoaux_out,       // [B * nspin0 * nnr] (with core included, for GGA)
    double* __restrict__ etxc_b            // [B] (zeroed before)
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)B * nnr;
    if (tid >= total) return;

    int ir = (int)(tid % nnr);
    int b = (int)(tid / nnr);
    if (!active_b[b]) return;

    int exx_on = (exx_started_b && exx_started_b[b]) ? 1 : 0;
    double x_fac = 1.0;
    if (exx_on) {
        if (iexch == 4 || iexch == 5) x_fac = 0.0;
        else if (iexch == 6) x_fac = 1.0 - exx_fraction;
    }
    const double c_fac = icorr == 0 ? 0.0 : 1.0;

    constexpr double pi34 = 0.6203504908994;
    constexpr double vanishing_charge = 1.0e-10;
    constexpr double vanishing_mag = 1.0e-20;

    const double* rb = rho_r + (long long)b * nspin * nnr;
    double* vb = v_xc_out + (long long)b * nspin * nnr;
    double rc = rho_core[(long long)b * nnr + ir];
    double dV = omega_b[b] / (double)nnr;

    if (nspin == 1 || (nspin == 4 && !domag)) {
        double rtot = rb[ir] + rc;
        double arho = fabs(rtot);
        double ex = 0.0, ec = 0.0, vx = 0.0, vc = 0.0;
        if (arho > vanishing_charge) {
            double rs = pi34 / cbrt(arho);
            dev_slater(rs, ex, vx);
            dev_pw(rs, ec, vc);
            ex *= x_fac; vx *= x_fac;
            ec *= c_fac; vc *= c_fac;
        }
        vb[ir] = E2 * (vx + vc);
        if (nspin == 4) {
            vb[1 * nnr + ir] = 0.0; vb[2 * nnr + ir] = 0.0; vb[3 * nnr + ir] = 0.0;
        }
        if (rhoaux_out) rhoaux_out[(long long)b * nnr + ir] = rtot;
        atomicAdd(&etxc_b[b], dV * E2 * (ex + ec) * rtot);
    } else if (nspin == 2) {
        double r0 = rb[0 * nnr + ir] + rc;
        double r1 = rb[1 * nnr + ir];
        double arho = fabs(r0);
        double ex = 0.0, ec = 0.0, vx_u = 0.0, vx_d = 0.0, vc_u = 0.0, vc_d = 0.0;
        if (arho > vanishing_charge) {
            double zeta = fmax(-1.0, fmin(1.0, r1 / arho));
            double rs = pi34 / cbrt(arho);
            dev_slater_spin(arho, zeta, ex, vx_u, vx_d);
            dev_pw_spin(rs, zeta, ec, vc_u, vc_d);
            ex *= x_fac; vx_u *= x_fac; vx_d *= x_fac;
            ec *= c_fac; vc_u *= c_fac; vc_d *= c_fac;
        }
        vb[0 * nnr + ir] = E2 * (vx_u + vc_u);
        vb[1 * nnr + ir] = E2 * (vx_d + vc_d);
        if (rhoaux_out) {
            rhoaux_out[(long long)(b * 2 + 0) * nnr + ir] = 0.5 * (rb[0 * nnr + ir] + r1) + 0.5 * rc;
            rhoaux_out[(long long)(b * 2 + 1) * nnr + ir] = 0.5 * (rb[0 * nnr + ir] - r1) + 0.5 * rc;
        }
        atomicAdd(&etxc_b[b], dV * E2 * (ex + ec) * r0);
    } else {
        // nspin == 4 && domag
        double r0 = rb[0 * nnr + ir] + rc;
        double mx = rb[1 * nnr + ir];
        double my = rb[2 * nnr + ir];
        double mz = rb[3 * nnr + ir];
        double amag = sqrt(mx * mx + my * my + mz * mz);
        double arho = fabs(r0);
        if (arho < vanishing_charge) {
            vb[0 * nnr + ir] = 0.0; vb[1 * nnr + ir] = 0.0;
            vb[2 * nnr + ir] = 0.0; vb[3 * nnr + ir] = 0.0;
        } else {
            double zeta = fmin(1.0, amag / arho);
            double rs = pi34 / cbrt(arho);
            double ex, ec, vx_u, vx_d, vc_u, vc_d;
            dev_slater_spin(arho, zeta, ex, vx_u, vx_d);
            dev_pw_spin(rs, zeta, ec, vc_u, vc_d);
            ex *= x_fac; vx_u *= x_fac; vx_d *= x_fac;
            ec *= c_fac; vc_u *= c_fac; vc_d *= c_fac;
            double v0 = E2 * 0.5 * (vx_u + vc_u + vx_d + vc_d);
            double vs = 0.5 * (vx_u + vc_u - vx_d - vc_d);
            vb[0 * nnr + ir] = v0;
            if (amag > vanishing_mag) {
                double f = E2 * vs / amag;
                vb[1 * nnr + ir] = f * mx;
                vb[2 * nnr + ir] = f * my;
                vb[3 * nnr + ir] = f * mz;
            } else {
                vb[1 * nnr + ir] = 0.0; vb[2 * nnr + ir] = 0.0; vb[3 * nnr + ir] = 0.0;
            }
            atomicAdd(&etxc_b[b], dV * E2 * (ex + ec) * arho);
        }
        if (rhoaux_out) {
            double segni = 1.0;
            if (lsign_b && lsign_b[b]) {
                double mdot = mx * ux_b[3 * b + 0] + my * ux_b[3 * b + 1] + mz * ux_b[3 * b + 2];
                segni = (mdot >= 0.0) ? 1.0 : -1.0;
            }
            rhoaux_out[(long long)(b * 2 + 0) * nnr + ir] = 0.5 * (rb[0 * nnr + ir] + segni * amag) + 0.5 * rc;
            rhoaux_out[(long long)(b * 2 + 1) * nnr + ir] = 0.5 * (rb[0 * nnr + ir] - segni * amag) + 0.5 * rc;
        }
    }
}

// Multiply rhog_aux[B * nspin0, ngm] by i * tpiba * g_alpha and scatter into [B * nspin0 * 3, nnr]
__global__ void k_batched_grad_g_scatter(
    int B, int nspin0, int ngm, int nnr,
    const int* __restrict__ active_b,
    const double* __restrict__ tpiba_b,
    const double* __restrict__ g_vec,       // [ngm * 3]
    const int* __restrict__ g_idx3d,        // [ngm]
    const double2* __restrict__ rhog_aux,   // [B * nspin0 * ngm]
    double2* __restrict__ grad_fft,  // [B * nspin0 * 3 * nnr] (zeroed before)
    int gst = 0                             // per-slot stride of the G tables (0: one lattice shared by all b)
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)B * nspin0 * ngm;
    if (tid >= total) return;

    int ig = (int)(tid % ngm);
    long long bs = tid / ngm;
    int is = (int)(bs % nspin0);
    int b = (int)(bs / nspin0);
    if (!active_b[b]) return;

    double tp = tpiba_b[b];
    double2 rg = rhog_aux[tid];
    long long gi = (long long)b * gst + ig;
    int idx3d = g_idx3d[gi];
    if (idx3d < 0) return;  // padding
    double gx = tp * g_vec[3 * gi + 0];
    double gy = tp * g_vec[3 * gi + 1];
    double gz = tp * g_vec[3 * gi + 2];
    // i * g_alpha * (re + i im) = (-g_alpha * im, +g_alpha * re)
    long long base = (long long)(b * nspin0 + is) * 3;
    grad_fft[(base + 0) * nnr + idx3d] = make_double2(-gx * rg.y, gx * rg.x);
    grad_fft[(base + 1) * nnr + idx3d] = make_double2(-gy * rg.y, gy * rg.x);
    grad_fft[(base + 2) * nnr + idx3d] = make_double2(-gz * rg.y, gz * rg.x);
}

// Evaluate PBE / PBEsol / HSE06 / PBE0 GGA across [B, nnr]
__global__ void k_batched_gga_pbe(
    int B, int nnr, int nspin0, int is_pbesol, int igcx, double exx_fraction, double erfc_scrlen,
    const int* __restrict__ active_b,
    const int* __restrict__ exx_started_b, // [B] or nullptr
    const double* __restrict__ omega_b,
    const double* __restrict__ rhoaux,    // [B * nspin0 * nnr]
    const double2* __restrict__ grho_fft, // [B * nspin0 * 3 * nnr] (real part = grad)
    double* __restrict__ v1_gga,          // [B * nspin0 * nnr]
    double2* __restrict__ h_fft,          // [B * nspin0 * 3 * nnr] (real part = h)
    double* __restrict__ etxc_b           // [B] (accumulated)
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)B * nnr;
    if (tid >= total) return;

    int ir = (int)(tid % nnr);
    int b = (int)(tid / nnr);
    if (!active_b[b]) return;

    int exx_on = (exx_started_b && exx_started_b[b]) ? 1 : 0;
    constexpr double rho_thr_gga = 1.0e-6;
    constexpr double grho_thr_gga = 1.0e-10;
    double dV = omega_b[b] / (double)nnr;

    if (nspin0 == 1) {
        double r = rhoaux[(long long)b * nnr + ir];
        double gx = grho_fft[(long long)(b * 3 + 0) * nnr + ir].x;
        double gy = grho_fft[(long long)(b * 3 + 1) * nnr + ir].x;
        double gz = grho_fft[(long long)(b * 3 + 2) * nnr + ir].x;
        double gr2 = gx * gx + gy * gy + gz * gz;
        double sx = 0.0, v1x = 0.0, v2x = 0.0;
        double sc = 0.0, v1c = 0.0, v2c = 0.0;
        if (r > rho_thr_gga && gr2 > grho_thr_gga) {
            dev_pbex(r, gr2, is_pbesol, sx, v1x, v2x);
            if (exx_on && igcx == 8) {
                double f = 1.0 - exx_fraction;
                sx *= f; v1x *= f; v2x *= f;
            } else if (exx_on && igcx == 12) {
                double sxsr = 0.0, v1sr = 0.0, v2sr = 0.0;
                dev_pbexsr(r, gr2, erfc_scrlen, sxsr, v1sr, v2sr);
                sx  -= exx_fraction * sxsr;
                v1x -= exx_fraction * v1sr;
                v2x -= exx_fraction * v2sr;
            }
            dev_pbec(r, gr2, is_pbesol, sc, v1c, v2c);
        }
        v1_gga[(long long)b * nnr + ir] = E2 * (v1x + v1c);
        double f2 = E2 * (v2x + v2c);
        h_fft[(long long)(b * 3 + 0) * nnr + ir] = make_double2(f2 * gx, 0.0);
        h_fft[(long long)(b * 3 + 1) * nnr + ir] = make_double2(f2 * gy, 0.0);
        h_fft[(long long)(b * 3 + 2) * nnr + ir] = make_double2(f2 * gz, 0.0);
        atomicAdd(&etxc_b[b], dV * E2 * (sx + sc));
    } else {
        double r_up = rhoaux[(long long)(b * 2 + 0) * nnr + ir];
        double r_dw = rhoaux[(long long)(b * 2 + 1) * nnr + ir];
        long long base_u = (long long)(b * 2 + 0) * 3;
        long long base_d = (long long)(b * 2 + 1) * 3;
        double gux = grho_fft[(base_u + 0) * nnr + ir].x;
        double guy = grho_fft[(base_u + 1) * nnr + ir].x;
        double guz = grho_fft[(base_u + 2) * nnr + ir].x;
        double gdx = grho_fft[(base_d + 0) * nnr + ir].x;
        double gdy = grho_fft[(base_d + 1) * nnr + ir].x;
        double gdz = grho_fft[(base_d + 2) * nnr + ir].x;
        double gru2 = gux * gux + guy * guy + guz * guz;
        double grd2 = gdx * gdx + gdy * gdy + gdz * gdz;
        double gtx = gux + gdx, gty = guy + gdy, gtz = guz + gdz;
        double grt2 = gtx * gtx + gty * gty + gtz * gtz;

        constexpr double small_sp = 1.0e-10;
        double sx_tot = 0.0, v1x_u = 0.0, v1x_d = 0.0, v2x_u = 0.0, v2x_d = 0.0;
        if (r_up + r_dw > small_sp) {
            if (r_up > small_sp && sqrt(gru2) > small_sp) {
                double sxu, v1u, v2u;
                dev_pbex(2.0 * r_up, 4.0 * gru2, is_pbesol, sxu, v1u, v2u);
                if (exx_on && igcx == 8) {
                    double f = 1.0 - exx_fraction;
                    sxu *= f; v1u *= f; v2u *= f;
                } else if (exx_on && igcx == 12) {
                    double sxsr = 0.0, v1sr = 0.0, v2sr = 0.0;
                    dev_pbexsr(2.0 * r_up, 4.0 * gru2, erfc_scrlen, sxsr, v1sr, v2sr);
                    sxu -= exx_fraction * sxsr;
                    v1u -= exx_fraction * v1sr;
                    v2u -= exx_fraction * v2sr;
                }
                sx_tot += 0.5 * sxu;
                v1x_u = v1u;
                v2x_u = 2.0 * v2u;
            }
            if (r_dw > small_sp && sqrt(grd2) > small_sp) {
                double sxd, v1d, v2d;
                dev_pbex(2.0 * r_dw, 4.0 * grd2, is_pbesol, sxd, v1d, v2d);
                if (exx_on && igcx == 8) {
                    double f = 1.0 - exx_fraction;
                    sxd *= f; v1d *= f; v2d *= f;
                } else if (exx_on && igcx == 12) {
                    double sxsr = 0.0, v1sr = 0.0, v2sr = 0.0;
                    dev_pbexsr(2.0 * r_dw, 4.0 * grd2, erfc_scrlen, sxsr, v1sr, v2sr);
                    sxd -= exx_fraction * sxsr;
                    v1d -= exx_fraction * v1sr;
                    v2d -= exx_fraction * v2sr;
                }
                sx_tot += 0.5 * sxd;
                v1x_d = v1d;
                v2x_d = 2.0 * v2d;
            }
        }

        double sc = 0.0, v1c_u = 0.0, v1c_d = 0.0, v2c = 0.0;
        double r_tot = r_up + r_dw;
        if (r_tot > small_sp && sqrt(grt2) > small_sp) {
            double zeta = (r_up - r_dw) / r_tot;
            if (fabs(zeta) <= 1.0) {
                double az = fmin(fabs(zeta), 1.0 - 1.0e-10);
                zeta = (zeta >= 0.0) ? az : -az;
                dev_pbec_spin(r_tot, zeta, grt2, is_pbesol, sc, v1c_u, v1c_d, v2c);
            }
        }

        v1_gga[(long long)(b * 2 + 0) * nnr + ir] = E2 * (v1x_u + v1c_u);
        v1_gga[(long long)(b * 2 + 1) * nnr + ir] = E2 * (v1x_d + v1c_d);
        double fu = E2 * (v2x_u + v2c);
        double fd = E2 * (v2x_d + v2c);
        double fud = E2 * v2c;
        h_fft[(base_u + 0) * nnr + ir] = make_double2(fu * gux + fud * gdx, 0.0);
        h_fft[(base_u + 1) * nnr + ir] = make_double2(fu * guy + fud * gdy, 0.0);
        h_fft[(base_u + 2) * nnr + ir] = make_double2(fu * guz + fud * gdz, 0.0);
        h_fft[(base_d + 0) * nnr + ir] = make_double2(fd * gdx + fud * gux, 0.0);
        h_fft[(base_d + 1) * nnr + ir] = make_double2(fd * gdy + fud * guy, 0.0);
        h_fft[(base_d + 2) * nnr + ir] = make_double2(fd * gdz + fud * guz, 0.0);
        atomicAdd(&etxc_b[b], dV * E2 * (sx_tot + sc));
    }
}

// Divergence in G-space: div_fft[b, is, idx3d] = sum_alpha (i * tpiba * g_alpha) * h_fft_g[b, is, alpha, idx3d] * inv_N
__global__ void k_batched_div_g_assemble(
    int B, int nspin0, int ngm, int nnr, double inv_N,
    const int* __restrict__ active_b,
    const double* __restrict__ tpiba_b,
    const double* __restrict__ g_vec,
    const int* __restrict__ g_idx3d,
    const double2* __restrict__ h_fft_g, // [B * nspin0 * 3 * nnr]
    double2* __restrict__ div_fft,  // [B * nspin0 * nnr] (zeroed before)
    int gst = 0                             // per-slot stride of the G tables (0: one lattice shared by all b)
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)B * nspin0 * ngm;
    if (tid >= total) return;

    int ig = (int)(tid % ngm);
    long long bs = tid / ngm;
    int is = (int)(bs % nspin0);
    int b = (int)(bs / nspin0);
    if (!active_b[b]) return;

    long long gi = (long long)b * gst + ig;
    int idx3d = g_idx3d[gi];
    if (idx3d < 0) return;  // padding
    double tp = tpiba_b[b] * inv_N;
    double gx = tp * g_vec[3 * gi + 0];
    double gy = tp * g_vec[3 * gi + 1];
    double gz = tp * g_vec[3 * gi + 2];

    long long base = (long long)(b * nspin0 + is) * 3;
    double2 hx = h_fft_g[(base + 0) * nnr + idx3d];
    double2 hy = h_fft_g[(base + 1) * nnr + idx3d];
    double2 hz = h_fft_g[(base + 2) * nnr + idx3d];
    // i * (g . h) = (-(gx*hx.y + gy*hy.y + gz*hz.y), +(gx*hx.x + gy*hy.x + gz*hz.x))
    double re = -(gx * hx.y + gy * hy.y + gz * hz.y);
    double im = +(gx * hx.x + gy * hy.x + gz * hz.x);
    div_fft[(long long)(b * nspin0 + is) * nnr + idx3d] = make_double2(re, im);
}

// Combine V_Hxc = V_H + V_xc_lda + V_xc_gga, and also optionally add vltot -> v_eff
__global__ void k_batched_combine_vhxc(
    int B, int nnr, int nspin, int domag, int has_gga,
    const int* __restrict__ active_b,
    const int* __restrict__ lsign_b,     // [B]
    const double* __restrict__ ux_b,     // [B * 3]
    const double* __restrict__ rho_r,    // [B * nspin * nnr]
    const double2* __restrict__ vh_r,    // [B * nnr]
    const double* __restrict__ v1_gga,   // [B * nspin0 * nnr] or nullptr
    const double2* __restrict__ div_r,   // [B * nspin0 * nnr] or nullptr
    double* __restrict__ vhxc_out        // [B * nspin * nnr] (contains v_xc_lda on entry)
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)B * nnr;
    if (tid >= total) return;

    int ir = (int)(tid % nnr);
    int b = (int)(tid / nnr);
    if (!active_b[b]) return;

    double vh = vh_r[(long long)b * nnr + ir].x;
    double* vb = vhxc_out + (long long)b * nspin * nnr;

    if (nspin == 1 || (nspin == 4 && !domag)) {
        double vgg = has_gga ? (v1_gga[(long long)b * nnr + ir] - div_r[(long long)b * nnr + ir].x) : 0.0;
        vb[0 * nnr + ir] += vh + vgg;
        if (nspin == 4) {
            vb[1 * nnr + ir] = 0.0; vb[2 * nnr + ir] = 0.0; vb[3 * nnr + ir] = 0.0;
        }
    } else if (nspin == 2) {
        double vu = has_gga ? (v1_gga[(long long)(b * 2 + 0) * nnr + ir] - div_r[(long long)(b * 2 + 0) * nnr + ir].x) : 0.0;
        double vd = has_gga ? (v1_gga[(long long)(b * 2 + 1) * nnr + ir] - div_r[(long long)(b * 2 + 1) * nnr + ir].x) : 0.0;
        vb[0 * nnr + ir] += vh + vu;
        vb[1 * nnr + ir] += vh + vd;
    } else {
        // nspin == 4 && domag
        vb[0 * nnr + ir] += vh;
        if (has_gga) {
            double vu = v1_gga[(long long)(b * 2 + 0) * nnr + ir] - div_r[(long long)(b * 2 + 0) * nnr + ir].x;
            double vd = v1_gga[(long long)(b * 2 + 1) * nnr + ir] - div_r[(long long)(b * 2 + 1) * nnr + ir].x;
            vb[0 * nnr + ir] += 0.5 * (vu + vd);
            const double* rb = rho_r + (long long)b * nspin * nnr;
            double mx = rb[1 * nnr + ir], my = rb[2 * nnr + ir], mz = rb[3 * nnr + ir];
            double amag = sqrt(mx * mx + my * my + mz * mz);
            if (amag > 1.0e-12) {
                double segni = 1.0;
                if (lsign_b && lsign_b[b]) {
                    double mdot = mx * ux_b[3 * b + 0] + my * ux_b[3 * b + 1] + mz * ux_b[3 * b + 2];
                    segni = (mdot >= 0.0) ? 1.0 : -1.0;
                }
                double f = segni * 0.5 * (vu - vd) / amag;
                vb[1 * nnr + ir] += f * mx;
                vb[2 * nnr + ir] += f * my;
                vb[3 * nnr + ir] += f * mz;
            }
        }
    }
}

// Set v_eff = vltot + v_Hxc
__global__ void k_batched_set_veff(
    int B, int nnr, int nspin,
    const int* __restrict__ active_b,
    const double* __restrict__ vltot,  // [B * nnr]
    const double* __restrict__ vhxc,   // [B * nspin * nnr]
    double* __restrict__ veff          // [B * nspin * nnr]
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)B * nnr;
    if (tid >= total) return;
    int ir = (int)(tid % nnr);
    int b = (int)(tid / nnr);
    if (!active_b[b]) return;
    double vl = vltot[(long long)b * nnr + ir];
    const double* vh = vhxc + (long long)b * nspin * nnr;
    double* ve = veff + (long long)b * nspin * nnr;
    if (nspin == 1) {
        ve[ir] = vl + vh[ir];
    } else if (nspin == 2) {
        ve[0 * nnr + ir] = vl + vh[0 * nnr + ir];
        ve[1 * nnr + ir] = vl + vh[1 * nnr + ir];
    } else {
        ve[0 * nnr + ir] = vl + vh[0 * nnr + ir];
        ve[1 * nnr + ir] = vh[1 * nnr + ir];
        ve[2 * nnr + ir] = vh[2 * nnr + ir];
        ve[3 * nnr + ir] = vh[3 * nnr + ir];
    }
}

// Compute batched deband[b] = -int (v_hxc_in . rho_out) and descf[b] = -int ((v_hxc_out - v_hxc_in) . rho_out)
// plus total & absolute magnetization per system b!
// Note: in QE electrons.f90, deband = -int v_Hxc_in * rho_out (NOT vltot!), because
// eband = T_s + E_loc_ion + E_nl + int v_Hxc_in * rho_out, so eband + deband = E_1el!
__global__ void k_batched_energy_and_mag_integrals(
    int B, int nnr, int nspin,
    const int* __restrict__ active_b,
    const double* __restrict__ omega_b,
    const double* __restrict__ rho_out,   // [B * nspin * nnr]
    const double* __restrict__ vhxc_in,   // [B * nspin * nnr]
    const double* __restrict__ vhxc_out,  // [B * nspin * nnr]
    double* __restrict__ deband_b,        // [B]
    double* __restrict__ descf_b,         // [B]
    double* __restrict__ mag_out_b        // [B * 4]: [mx, my, mz, absmag]
) {
    int b = blockIdx.y;
    if (b >= B || !active_b[b]) return;
    int ir = blockIdx.x * blockDim.x + threadIdx.x;
    double dV = omega_b[b] / (double)nnr;
    double l_deb = 0.0, l_dscf = 0.0;
    double l_mx = 0.0, l_my = 0.0, l_mz = 0.0, l_abs = 0.0;

    if (ir < nnr) {
        const double* r = rho_out + (long long)b * nspin * nnr;
        const double* vi = vhxc_in + (long long)b * nspin * nnr;
        const double* vo = vhxc_out + (long long)b * nspin * nnr;
        if (nspin == 1) {
            double rv = r[ir];
            l_deb = -vi[ir] * rv;
            l_dscf = -(vo[ir] - vi[ir]) * rv;
        } else if (nspin == 2) {
            double r0 = r[0 * nnr + ir]; // up + dn
            double r1 = r[1 * nnr + ir]; // up - dn
            double rup = 0.5 * (r0 + r1), rdn = 0.5 * (r0 - r1);
            l_deb = -(vi[0 * nnr + ir] * rup + vi[1 * nnr + ir] * rdn);
            l_dscf = -((vo[0 * nnr + ir] - vi[0 * nnr + ir]) * rup +
                       (vo[1 * nnr + ir] - vi[1 * nnr + ir]) * rdn);
            l_mz = r1;
            l_abs = fabs(r1);
        } else {
            double r0 = r[0 * nnr + ir], mx = r[1 * nnr + ir], my = r[2 * nnr + ir], mz = r[3 * nnr + ir];
            l_deb = -(vi[0 * nnr + ir] * r0 + vi[1 * nnr + ir] * mx +
                      vi[2 * nnr + ir] * my + vi[3 * nnr + ir] * mz);
            l_dscf = -((vo[0 * nnr + ir] - vi[0 * nnr + ir]) * r0 +
                       (vo[1 * nnr + ir] - vi[1 * nnr + ir]) * mx +
                       (vo[2 * nnr + ir] - vi[2 * nnr + ir]) * my +
                       (vo[3 * nnr + ir] - vi[3 * nnr + ir]) * mz);
            l_mx = mx; l_my = my; l_mz = mz;
            l_abs = sqrt(mx * mx + my * my + mz * mz);
        }
    }

    auto warp_red = [](double v) {
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        return v;
    };
    l_deb = warp_red(l_deb);
    l_dscf = warp_red(l_dscf);
    l_mx = warp_red(l_mx);
    l_my = warp_red(l_my);
    l_mz = warp_red(l_mz);
    l_abs = warp_red(l_abs);

    if ((threadIdx.x & 31) == 0) {
        atomicAdd(&deband_b[b], dV * l_deb);
        atomicAdd(&descf_b[b], dV * l_dscf);
        atomicAdd(&mag_out_b[4 * b + 0], dV * l_mx);
        atomicAdd(&mag_out_b[4 * b + 1], dV * l_my);
        atomicAdd(&mag_out_b[4 * b + 2], dV * l_mz);
        atomicAdd(&mag_out_b[4 * b + 3], dV * l_abs);
    }
}

// ----------------------------------------------------------------------------
// 2j. Batched Kerker-Preconditioned Broyden Density Mixing across [B, nspin, ngm]
// ----------------------------------------------------------------------------
__global__ void k_batched_dr2_and_residual(
    int B, int ngm, int nspin, int gstart,
    const int* __restrict__ active_b,
    const double* __restrict__ omega_b,
    const double* __restrict__ tpiba2_b,
    const double* __restrict__ gg,
    const double2* __restrict__ rho_in_g,   // [B * nspin * ngm]
    const double2* __restrict__ rho_out_g,  // [B * nspin * ngm]
    double2* __restrict__ fcur_g,           // [B * nspin * ngm] = rho_out - rho_in
    double* __restrict__ dr2_b,  // [B] (zeroed before)
    int gst = 0                             // per-slot stride of the G tables (0: one lattice shared by all b)
) {
    int b = blockIdx.y;
    if (b >= B || !active_b[b]) return;
    int ig = blockIdx.x * blockDim.x + threadIdx.x;
    double lsum = 0.0;
    if (ig < ngm) {
        double fac_c = (ig >= gstart - 1) ? (E2 * FPI / (tpiba2_b[b] * gg[(long long)b * gst + ig])) : 0.0;
        double fac_m = E2 * FPI / (TPI * TPI);  // exact QE rho_ddot: e2*fpi / tpi^2
        for (int is = 0; is < nspin; ++is) {
            long long idx = ((long long)b * nspin + is) * ngm + ig;
            double2 ri = rho_in_g[idx];
            double2 ro = rho_out_g[idx];
            double dx = ro.x - ri.x, dy = ro.y - ri.y;
            fcur_g[idx] = make_double2(dx, dy);
            double w = (is == 0) ? fac_c : fac_m;
            lsum += w * (dx * dx + dy * dy);
        }
    }
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_down_sync(0xffffffff, lsum, off);
    if ((threadIdx.x & 31) == 0 && lsum != 0.0) {
        atomicAdd(&dr2_b[b], 0.5 * omega_b[b] * lsum);
    }
}

// Compute Broyden Gram matrix B_mat[b, i, j] = <df_i, df_j>_W and rhs[b, i] = <df_i, fcur>_W
__global__ void k_batched_broyden_dots(
    int B, int ngm, int nspin, int gstart, int max_hist,
    const int* __restrict__ active_b,
    const int* __restrict__ hist_len_b,     // [B]
    const double* __restrict__ tpiba2_b,
    const double* __restrict__ gg,
    const double2* __restrict__ df_hist,    // [B * max_hist * nspin * ngm]
    const double2* __restrict__ fcur_g,     // [B * nspin * ngm]
    double* __restrict__ beta_mat,          // [B * max_hist * max_hist] (zeroed before)
    double* __restrict__ rhs_vec,  // [B * max_hist] (zeroed before)
    int gst = 0                             // per-slot stride of the G tables (0: one lattice shared by all b)
) {
    int b = blockIdx.y;
    if (b >= B || !active_b[b]) return;
    int nh = hist_len_b[b];
    if (nh <= 0) return;

    int ig = blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)nspin * ngm;
    const double2* df_b = df_hist + (long long)b * max_hist * stride;
    const double2* fc_b = fcur_g + (long long)b * stride;

    double w_c = 0.0, w_m = 0.0;
    if (ig < ngm) {
        // QE metric weight: 1/(gg*tpiba2) for charge (G>0), 1/tpiba2 for mag
        w_c = (ig >= gstart - 1) ? (1.0 / (tpiba2_b[b] * gg[(long long)b * gst + ig])) : 0.0;
        w_m = 1.0 / (TPI * TPI);
    }

    for (int i = 0; i < nh; ++i) {
        double r_dot = 0.0;
        if (ig < ngm) {
            for (int is = 0; is < nspin; ++is) {
                double w = (is == 0) ? w_c : w_m;
                double2 a = df_b[(long long)i * stride + (long long)is * ngm + ig];
                double2 c = fc_b[(long long)is * ngm + ig];
                r_dot += w * (a.x * c.x + a.y * c.y);
            }
        }
        for (int off = 16; off > 0; off >>= 1) r_dot += __shfl_down_sync(0xffffffff, r_dot, off);
        if ((threadIdx.x & 31) == 0 && r_dot != 0.0) {
            atomicAdd(&rhs_vec[b * max_hist + i], r_dot);
        }
        for (int j = i; j < nh; ++j) {
            double ij_dot = 0.0;
            if (ig < ngm) {
                for (int is = 0; is < nspin; ++is) {
                    double w = (is == 0) ? w_c : w_m;
                    double2 a = df_b[(long long)i * stride + (long long)is * ngm + ig];
                    double2 d = df_b[(long long)j * stride + (long long)is * ngm + ig];
                    ij_dot += w * (a.x * d.x + a.y * d.y);
                }
            }
            for (int off = 16; off > 0; off >>= 1) ij_dot += __shfl_down_sync(0xffffffff, ij_dot, off);
            if ((threadIdx.x & 31) == 0 && ij_dot != 0.0) {
                atomicAdd(&beta_mat[(b * max_hist + i) * max_hist + j], ij_dot);
            }
        }
    }
}

// Apply Broyden update + shift history ring buffer in ONE fused batched kernel across [B, nspin, ngm]
__global__ void k_batched_broyden_update(
    int B, int ngm, int nspin, int gstart, int max_hist,
    const int* __restrict__ active_b,
    const int* __restrict__ hist_len_b,     // [B]
    const int* __restrict__ write_slot_b,   // [B]: ring slot to store new (df, dv) (or -1 on iter 0)
    const double* __restrict__ beta_mix_b,  // [B]
    const double* __restrict__ gamma_b,     // [B * max_hist] (Broyden weights)
    const double2* __restrict__ fcur_g,     // [B * nspin * ngm]
    double2* __restrict__ fprev_g,          // [B * nspin * ngm]
    double2* __restrict__ rprev_g,          // [B * nspin * ngm]
    double2* __restrict__ df_hist,          // [B * max_hist * nspin * ngm]
    double2* __restrict__ dv_hist,          // [B * max_hist * nspin * ngm]
    double2* __restrict__ rho_in_g          // [B * nspin * ngm] (updated in place)
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)nspin * ngm;
    long long total = (long long)B * stride;
    if (tid >= total) return;

    int pos = (int)(tid % stride);
    int b = (int)(tid / stride);
    if (!active_b[b]) return;

    int nh = hist_len_b[b];
    double alpha = beta_mix_b[b];

    double2 rin = rho_in_g[tid];
    double2 fcur = fcur_g[tid];
    double2* df_b = df_hist + (long long)b * max_hist * stride;
    double2* dv_b = dv_hist + (long long)b * max_hist * stride;

    // Save df = fcur - fprev, dv = rin - rprev into wslot?
    // Wait: we already pushed (df, dv) BEFORE computing dots! So here just apply update & record prev!
    double2 r_bar = rin;
    double2 f_bar = fcur;
    for (int i = 0; i < nh; ++i) {
        double g = gamma_b[b * max_hist + i];
        double2 dvi = dv_b[(long long)i * stride + pos];
        double2 dfi = df_b[(long long)i * stride + pos];
        r_bar.x -= g * dvi.x; r_bar.y -= g * dvi.y;
        f_bar.x -= g * dfi.x; f_bar.y -= g * dfi.y;
    }

    fprev_g[tid] = fcur;
    rprev_g[tid] = rin;
    rho_in_g[tid] = make_double2(r_bar.x + alpha * f_bar.x, r_bar.y + alpha * f_bar.y);
}

// Push (df = fcur - fprev, dv = rin - rprev) into history slot wslot[b]
__global__ void k_batched_broyden_push_hist(
    int B, int ngm, int nspin, int max_hist,
    const int* __restrict__ active_b,
    const int* __restrict__ write_slot_b,   // [B]: >=0 if we should push
    const double2* __restrict__ rho_in_g,
    const double2* __restrict__ rprev_g,
    const double2* __restrict__ fcur_g,
    const double2* __restrict__ fprev_g,
    double2* __restrict__ df_hist,
    double2* __restrict__ dv_hist
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)nspin * ngm;
    long long total = (long long)B * stride;
    if (tid >= total) return;

    int pos = (int)(tid % stride);
    int b = (int)(tid / stride);
    if (!active_b[b]) return;
    int ws = write_slot_b[b];
    if (ws < 0) return;

    double2 df = make_double2(fcur_g[tid].x - fprev_g[tid].x, fcur_g[tid].y - fprev_g[tid].y);
    double2 dv = make_double2(rho_in_g[tid].x - rprev_g[tid].x, rho_in_g[tid].y - rprev_g[tid].y);
    df_hist[((long long)b * max_hist + ws) * stride + pos] = df;
    dv_hist[((long long)b * max_hist + ws) * stride + pos] = dv;
}

// ----------------------------------------------------------------------------
// 2k. GPU-Native Batched Perturbation Kernels (1 Template -> B Displaced/Rotated Systems!)
// ----------------------------------------------------------------------------
__global__ void k_batched_perturb_vltot_rhoc(
    int B, int ngm, int nnr, int nat, int nsp, int ngl,
    const double* __restrict__ g_vec,       // [ngm * 3]
    const int* __restrict__ g_idx3d,        // [ngm]
    const int* __restrict__ igtongl,        // [ngm]
    const int* __restrict__ ityp,           // [nat]
    const int* __restrict__ nlcc_flag,      // [nsp]
    const double* __restrict__ vloc_at,     // [nsp * ngl]
    const double* __restrict__ rhocg_at,    // [nsp * ngl]
    const double* __restrict__ tau_all,     // [B * nat * 3]
    double2* __restrict__ vltot_fft,        // [B * nnr] (zeroed before)
    double2* __restrict__ rhog_core_all,    // [B * ngm]
    double2* __restrict__ rhoc_fft          // [B * nnr] (zeroed before)
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)B * ngm;
    if (tid >= total) return;

    int ig = (int)(tid % ngm);
    int b = (int)(tid / ngm);
    int gl_i = igtongl[ig];
    int idx3d = g_idx3d[ig];
    double gx = g_vec[3 * ig + 0];
    double gy = g_vec[3 * ig + 1];
    double gz = g_vec[3 * ig + 2];

    double2 v_sum = make_double2(0.0, 0.0);
    double2 rc_sum = make_double2(0.0, 0.0);
    const double* tb = tau_all + (long long)b * nat * 3;
    for (int na = 0; na < nat; ++na) {
        int nt = ityp[na];
        double arg = TPI * (gx * tb[3 * na + 0] + gy * tb[3 * na + 1] + gz * tb[3 * na + 2]);
        double c = cos(arg), s = -sin(arg);
        double vl = vloc_at[(long long)nt * ngl + gl_i];
        v_sum.x += vl * c;
        v_sum.y += vl * s;
        if (nlcc_flag[nt]) {
            double rc = rhocg_at[(long long)nt * ngl + gl_i];
            rc_sum.x += rc * c;
            rc_sum.y += rc * s;
        }
    }
    vltot_fft[(long long)b * nnr + idx3d] = v_sum;
    rhog_core_all[(long long)b * ngm + ig] = rc_sum;
    rhoc_fft[(long long)b * nnr + idx3d] = rc_sum;
}

// Rotate initial magnetization vector (mx, my, mz) -> |m| * (sin(th)cos(ph), sin(th)sin(ph), cos(th))
__global__ void k_batched_rotate_init_mag(
    int B, int nnr,
    const double* __restrict__ tmpl_rho_r, // [4 * nnr]
    const double* __restrict__ angles_b,   // [B * 2]: (theta_rad, phi_rad)
    double* __restrict__ rho_r_all         // [B * 4 * nnr]
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)B * nnr;
    if (tid >= total) return;

    int ir = (int)(tid % nnr);
    int b = (int)(tid / nnr);
    double th = angles_b[2 * b + 0];
    double ph = angles_b[2 * b + 1];
    double ux = sin(th) * cos(ph);
    double uy = sin(th) * sin(ph);
    double uz = cos(th);

    double r0 = tmpl_rho_r[0 * nnr + ir];
    double mx = tmpl_rho_r[1 * nnr + ir];
    double my = tmpl_rho_r[2 * nnr + ir];
    double mz = tmpl_rho_r[3 * nnr + ir];
    double amag = sqrt(mx * mx + my * my + mz * mz);

    double* dst = rho_r_all + (long long)b * 4 * nnr;
    dst[0 * nnr + ir] = r0;
    dst[1 * nnr + ir] = amag * ux;
    dst[2 * nnr + ir] = amag * uy;
    dst[3 * nnr + ir] = amag * uz;
}

// ============================================================================
// 3. Host Helper Functions: Exact QE Smearing, Ewald, and Small Broyden Solver
// ============================================================================

static double host_wgauss(double x, int n) {
    constexpr double maxarg = 200.0;
    if (n == -99) {
        if (x < -maxarg) return 0.0;
        if (x > maxarg) return 1.0;
        return 1.0 / (1.0 + exp(-x));
    }
    if (n == -1) {
        double xp = x - 1.0 / sqrt(2.0);
        double arg = fmin(maxarg, xp * xp);
        return 0.5 * erf(xp) + (1.0 / sqrt(2.0 * PI)) * exp(-arg) + 0.5;
    }
    double arg = -x;
    double w = (arg < sqrt(maxarg)) ? 0.5 * erfc(arg) : 0.0;
    if (n == 0) return w;
    double hd = 0.0;
    double hp = exp(-fmin(maxarg, x * x));
    int ni = 0;
    double a = 1.0 / sqrt(PI);
    for (int i = 1; i <= n; ++i) {
        hd = 2.0 * x * hp - 2.0 * ni * hd;
        ni++;
        a = -a / (double(i) * 4.0);
        w -= a * hd;
        hp = 2.0 * x * hd - 2.0 * ni * hp;
        ni++;
    }
    return w;
}

static double host_w1gauss(double x, int n) {
    if (n == -99) {
        if (fabs(x) <= 36.0) {
            double f = 1.0 / (1.0 + exp(-x));
            double omf = 1.0 - f;
            return f * log(f) + omf * log(omf);
        }
        return 0.0;
    }
    if (n == -1) {
        double xp = x - 1.0 / sqrt(2.0);
        double arg = fmin(200.0, xp * xp);
        return (1.0 / sqrt(2.0 * PI)) * xp * exp(-arg);
    }
    double arg = fmin(200.0, x * x);
    double w1 = -0.5 * exp(-arg) / sqrt(PI);
    if (n == 0) return w1;
    double hd = 0.0;
    double hp = exp(-arg);
    int ni = 0;
    double a = 1.0 / sqrt(PI);
    for (int i = 1; i <= n; ++i) {
        hd = 2.0 * x * hp - 2.0 * ni * hd;
        ni++;
        double hpm1 = hp;
        hp = 2.0 * x * hd - 2.0 * ni * hp;
        ni++;
        a = -a / (double(i) * 4.0);
        w1 -= a * (0.5 * hp + double(ni) * hpm1);
    }
    return w1;
}

// Compute weights, ef, demet, eband for system b
static void compute_weights_one(
    int nks, int nbnd, int lgauss, int ngauss, double degauss, double nelec,
    const double* wk, const double* et, double* wg,
    double& ef_out, double& demet_out, double& eband_out
) {
    demet_out = 0.0;
    eband_out = 0.0;

    if (!lgauss) {
        // Insulator / fixed occupations
        double wsum = 0.0;
        for (int k = 0; k < nks; ++k) wsum += wk[k];
        // wk sums to 2 (unpolarized) or 1 (polarized/noncollinear)
        double occ_per_band = wsum;  // 2.0 for nspin=1, 1.0 for nspin=2/4
        int nocc = (int)llround(nelec / occ_per_band);
        double ef_max = -1e10;
        for (int k = 0; k < nks; ++k) {
            for (int ib = 0; ib < nbnd; ++ib) {
                double w = (ib < nocc) ? wk[k] : 0.0;
                wg[k * nbnd + ib] = w;
                eband_out += w * et[k * nbnd + ib];
                if (w > 0.0 && et[k * nbnd + ib] > ef_max) ef_max = et[k * nbnd + ib];
            }
        }
        ef_out = ef_max;
        return;
    }

    // Metallic smearing bisection (matches QE efermig)
    double elw = 1e30, eup = -1e30;
    for (int k = 0; k < nks; ++k) {
        for (int ib = 0; ib < nbnd; ++ib) {
            double e = et[k * nbnd + ib];
            if (e < elw) elw = e;
            if (e > eup) eup = e;
        }
    }
    elw -= 2.0 * degauss;
    eup += 2.0 * degauss;

    auto sumkg = [&](double ef_try) {
        double s = 0.0;
        for (int k = 0; k < nks; ++k) {
            double w = wk[k];
            for (int ib = 0; ib < nbnd; ++ib) {
                s += w * host_wgauss((ef_try - et[k * nbnd + ib]) / degauss, ngauss);
            }
        }
        return s;
    };

    double ef = 0.5 * (elw + eup);
    for (int it = 0; it < 300; ++it) {
        ef = 0.5 * (elw + eup);
        double s = sumkg(ef);
        if (fabs(s - nelec) < 1e-13) break;
        if (s < nelec) elw = ef;
        else eup = ef;
    }
    ef_out = ef;
    for (int k = 0; k < nks; ++k) {
        double w = wk[k];
        for (int ib = 0; ib < nbnd; ++ib) {
            double x = (ef - et[k * nbnd + ib]) / degauss;
            double occ = w * host_wgauss(x, ngauss);
            wg[k * nbnd + ib] = occ;
            eband_out += occ * et[k * nbnd + ib];
            demet_out += w * degauss * host_w1gauss(x, ngauss);
        }
    }
}

// Exact QE Ewald energy for arbitrary atomic positions tau (in alat units)
static double compute_ewald_host(
    double alat, double omega, double tpiba2, double gcutm, int gstart,
    int nat, int nsp, int ngm,
    const int32_t* ityp, const double* zv, const double* at, const double* bg,
    const double* tau, const double* g, const double* gg
) {
    double charge = 0.0;
    for (int na = 0; na < nat; ++na) charge += zv[ityp[na]];
    double alpha = 2.9;
    while (true) {
        alpha -= 0.1;
        if (alpha <= 0.05) { alpha = 0.1; break; }
        double ub = 2.0 * charge * charge * sqrt(2.0 * alpha / TPI)
                  * erfc(sqrt(tpiba2 * gcutm / (4.0 * alpha)));
        if (ub <= 1.0e-7) break;
    }
    double ewaldg = (gstart == 2) ? (-charge * charge / (4.0 * alpha)) : 0.0;
    for (int ig = gstart - 1; ig < ngm; ++ig) {
        double gx = g[3 * ig + 0], gy = g[3 * ig + 1], gz = g[3 * ig + 2];
        double re = 0.0, im = 0.0;
        for (int na = 0; na < nat; ++na) {
            double z = zv[ityp[na]];
            double arg = TPI * (gx * tau[3 * na + 0] + gy * tau[3 * na + 1] + gz * tau[3 * na + 2]);
            // conj(strf) = exp(+i 2pi g.tau)
            re += z * cos(arg);
            im += z * sin(arg);
        }
        double rhon2 = re * re + im * im;
        ewaldg += rhon2 * exp(-gg[ig] * tpiba2 / (4.0 * alpha)) / (gg[ig] * tpiba2);
    }
    ewaldg *= (2.0 * TPI / omega);
    if (gstart == 2) {
        double fself = sqrt(8.0 * alpha / TPI);
        for (int na = 0; na < nat; ++na) {
            double z = zv[ityp[na]];
            ewaldg -= z * z * fself;
        }
    }

    // R-space sum
    double rmax = 4.0 / sqrt(alpha) / alat;
    double rmax2 = rmax * rmax;
    int nm[3];
    for (int i = 0; i < 3; ++i) {
        double bn = sqrt(bg[i * 3 + 0] * bg[i * 3 + 0] + bg[i * 3 + 1] * bg[i * 3 + 1] + bg[i * 3 + 2] * bg[i * 3 + 2]);
        nm[i] = (int)ceil(bn * rmax) + 2;
    }
    double ewaldr = 0.0;
    double sqa = sqrt(alpha);
    for (int na = 0; na < nat; ++na) {
        double za = zv[ityp[na]];
        for (int nb = 0; nb < nat; ++nb) {
            double zb = zv[ityp[nb]];
            double d0 = tau[3 * na + 0] - tau[3 * nb + 0];
            double d1 = tau[3 * na + 1] - tau[3 * nb + 1];
            double d2 = tau[3 * na + 2] - tau[3 * nb + 2];
            // Shift dtau into nearest unit cell in crystal coords
            double ds0 = d0 * bg[0] + d1 * bg[1] + d2 * bg[2];
            double ds1 = d0 * bg[3] + d1 * bg[4] + d2 * bg[5];
            double ds2 = d0 * bg[6] + d1 * bg[7] + d2 * bg[8];
            int c0 = -(int)llround(ds0), c1 = -(int)llround(ds1), c2 = -(int)llround(ds2);
            for (int i0 = c0 - nm[0]; i0 <= c0 + nm[0]; ++i0) {
                for (int i1 = c1 - nm[1]; i1 <= c1 + nm[1]; ++i1) {
                    for (int i2 = c2 - nm[2]; i2 <= c2 + nm[2]; ++i2) {
                        double rx = d0 + i0 * at[0] + i1 * at[3] + i2 * at[6];
                        double ry = d1 + i0 * at[1] + i1 * at[4] + i2 * at[7];
                        double rz = d2 + i0 * at[2] + i1 * at[5] + i2 * at[8];
                        double r2 = rx * rx + ry * ry + rz * rz;
                        if (r2 > 1e-12 && r2 <= rmax2) {
                            double rr = sqrt(r2) * alat;
                            ewaldr += za * zb * erfc(sqa * rr) / rr;
                        }
                    }
                }
            }
        }
    }
    return 0.5 * E2 * (ewaldg + ewaldr);
}

// Small nh x nh Gaussian elimination with partial pivoting (nh <= 8) for Broyden weights
static void solve_small_broyden(int nh, int ld, const double* B_sym, const double* rhs, double* gamma_out) {
    double A[16][16];
    double x[16];
    double diag_max = 0.0;
    for (int i = 0; i < nh; ++i) {
        if (B_sym[i * ld + i] > diag_max) diag_max = B_sym[i * ld + i];
    }
    double reg = fmax(1e-14, 1e-10 * diag_max);
    for (int i = 0; i < nh; ++i) {
        x[i] = rhs[i];
        for (int j = 0; j < nh; ++j) {
            int ii = (i <= j) ? i : j;
            int jj = (i <= j) ? j : i;
            A[i][j] = B_sym[ii * ld + jj];
        }
        A[i][i] += reg;
    }
    for (int k = 0; k < nh; ++k) {
        int piv = k;
        double mx = fabs(A[k][k]);
        for (int i = k + 1; i < nh; ++i) {
            if (fabs(A[i][k]) > mx) { mx = fabs(A[i][k]); piv = i; }
        }
        if (mx < 1e-30) {
            for (int i = 0; i < nh; ++i) gamma_out[i] = 0.0;
            return;
        }
        if (piv != k) {
            for (int j = k; j < nh; ++j) std::swap(A[k][j], A[piv][j]);
            std::swap(x[k], x[piv]);
        }
        double inv_p = 1.0 / A[k][k];
        for (int i = k + 1; i < nh; ++i) {
            double f = A[i][k] * inv_p;
            x[i] -= f * x[k];
            for (int j = k + 1; j < nh; ++j) A[i][j] -= f * A[k][j];
        }
    }
    for (int i = nh - 1; i >= 0; --i) {
        double s = x[i];
        for (int j = i + 1; j < nh; ++j) s -= A[i][j] * gamma_out[j];
        gamma_out[i] = s / A[i][i];
    }
}

}  // namespace vyv_batch

#include "vyvanse_batched_forces.cuh"

namespace vyv_batch {

// ============================================================================
// 4. Persistent Single-GPU Batched Engine Context (ONE CUDA Context!)
// ============================================================================

struct ResultRecord {
    int converged = 0;
    int scf_iters = 0;
    double etot_ry = 0.0;
    double ef_ev = 0.0;
    double dr2 = 0.0;
    double mag_x = 0.0;
    double mag_y = 0.0;
    double mag_z = 0.0;
    double abs_mag = 0.0;
    double wall_s = 0.0;
    std::vector<double> force;  // [nat * 3] Ry/bohr, when forces were requested
};

struct GpuBuf {
    void* ptr = nullptr;
    size_t cap = 0;
    void* ensure(size_t bytes) {
        if (bytes > cap) {
            if (ptr) CUDA_CHECK_VOID(cudaFree(ptr));
            size_t sz = std::max(bytes, (size_t)4096);
            CUDA_CHECK_VOID(cudaMalloc(&ptr, sz));
            cap = sz;
        }
        return ptr;
    }
    void release() {
        if (ptr) { cudaFree(ptr); ptr = nullptr; cap = 0; }
    }
    ~GpuBuf() { release(); }
};

struct BatchedGPUEngine {
    int gpu_id = 0;
    cublasHandle_t cublas = nullptr;
    cusolverDnHandle_t cusolver = nullptr;
    syevjInfo_t syevj_params = nullptr;
    cusolverDnParams_t syev_params = nullptr;
    static constexpr int N_SOLVER_STREAMS = 8;  // DFPT generalized eigensolves
    cudaStream_t solver_streams[N_SOLVER_STREAMS] = {};
    cusolverDnHandle_t solver_handles[N_SOLVER_STREAMS] = {};
    GpuBuf d_solver_work[N_SOLVER_STREAMS];
    std::vector<char> syev_host_work;

    // Cached 3D cuFFT plans keyed by (nr1, nr2, nr3, batch, use_fp32)
    struct PlanKey {
        int n1, n2, n3, batch, fp32;
        bool operator==(const PlanKey& o) const {
            return n1 == o.n1 && n2 == o.n2 && n3 == o.n3 && batch == o.batch && fp32 == o.fp32;
        }
    };
    struct PlanHash {
        size_t operator()(const PlanKey& k) const {
            return ((size_t)k.n1 * 1315423911ULL) ^ ((size_t)k.n2 * 2654435761ULL)
                 ^ ((size_t)k.n3 * 97531ULL) ^ ((size_t)k.batch * 31ULL) ^ ((size_t)k.fp32 * 7ULL);
        }
    };
    std::unordered_map<PlanKey, cufftHandle, PlanHash> fft_plans;
    GpuBuf d_tmpl_evc;

    static int quant_pow2(int x, int cap) {
        int p = 1;
        while (p < x && p < cap) p <<= 1;
        return std::min(p, cap);
    }

    // Persistent GPU scratch pools (reused across batches!)
    GpuBuf d_evc, d_vkb_sp, d_vltot, d_rho_core, d_rhog_core;
    GpuBuf d_rho_in_r, d_rho_in_g, d_rho_out_r, d_rho_out_rs, d_rho_out_g, d_rho_sym_g;
    GpuBuf d_vhxc_in, d_vhxc_out, d_veff_in, d_vrs_in, d_veff_g;
    GpuBuf d_deeq_nc, d_deeq, d_tau, d_g, d_gg, d_g_idx3d, d_g_idx3d_s, d_igk, d_igk_idx3d, d_g2kin, d_xk;
    GpuBuf d_ngk, d_isk, d_ityp, d_nh, d_ofs, d_wg, d_omega, d_tpiba, d_tpiba2, d_ethr, d_active;
    GpuBuf d_lsign, d_ux, d_nocc;
    GpuBuf d_sym_nsym, d_sym_irot, d_sym_phase, d_sym_mag, d_sym_trev_inv;
    // USPP persistent buffers
    GpuBuf d_tvanp, d_dvan, d_qq_nt, d_qq_so, d_qgm0, d_becsum;
    GpuBuf d_indv, d_nhtol, d_nhtolm, d_lpx, d_lpl, d_ap, d_tab_qrad;
    // Hybrid EXX + ACE persistent buffers
    GpuBuf d_igk_idx3d_p, d_exx_started, d_xkq, d_index_xkq, d_index_xk, d_index_sym, d_rir, d_d_spin;
    GpuBuf d_irt, d_wigner_d1, d_wigner_d2, d_wigner_d3;
    GpuBuf d_exx_psi_r, d_exx_buff, d_exx_res_r, d_exx_vxpsi, d_ace_xi, d_ace_xi_c, d_ace_tmp;
    GpuBuf d_exx_rhoc, d_exx_vc, d_exx_xocc, d_exx_fock, d_exx_mexx, d_exx_ew;
    GpuBuf d_exx_pb, d_exx_pk, d_exx_pi, d_exx_pikq, d_exx_pm, d_exx_pqslot;
    GpuBuf d_exx_becpsi, d_exx_becxx, d_exx_deexx, d_exx_qgm_q;
    // Davidson chunk workspaces
    GpuBuf d_psi, d_hpsi, d_spsi, d_w_dir, d_sw_dir, d_hw_dir, d_vkb_c, d_hdiag_c, d_sdiag_c, d_becp, d_ps;
    GpuBuf d_hc, d_vc, d_gram, d_ew, d_dav_info, d_dav_work, d_conv_flag, d_valid_mask, d_tot_unconv;
    GpuBuf d_evict, d_chunk_b, d_chunk_k, d_item_c, d_item_ib, d_item_b, d_item_k;
    // FFT & XC & Mixing workspaces
    GpuBuf d_fft_buf, d_vh_fft, d_rhoaux, d_grad_fft, d_v1_gga, d_div_fft;
    GpuBuf d_ehart, d_etxc, d_deband, d_descf, d_mag_out;
    GpuBuf d_fcur, d_fprev, d_rprev, d_df_hist, d_dv_hist;
    GpuBuf d_dr2, d_hist_len, d_wslot, d_beta_mix, d_bmat, d_brhs, d_bgamma;
    // Perturbation buffers
    GpuBuf d_igtongl, d_nlcc, d_vloc_at, d_rhocg_at, d_tmpl_rho_r, d_angles;

    explicit BatchedGPUEngine(int gid) : gpu_id(gid) {
        CUDA_CHECK_VOID(cudaSetDevice(gpu_id));
        CUBLAS_CHECK_VOID(cublasCreate(&cublas));
        CUSOLVER_CHECK_VOID(cusolverDnCreate(&cusolver));
        CUSOLVER_CHECK_VOID(cusolverDnCreateSyevjInfo(&syevj_params));
        CUSOLVER_CHECK_VOID(cusolverDnXsyevjSetTolerance(syevj_params, 1.0e-11));
        CUSOLVER_CHECK_VOID(cusolverDnXsyevjSetMaxSweeps(syevj_params, 40));
        CUSOLVER_CHECK_VOID(cusolverDnXsyevjSetSortEig(syevj_params, 1));
        CUSOLVER_CHECK_VOID(cusolverDnCreateParams(&syev_params));
        for (int s = 0; s < N_SOLVER_STREAMS; ++s) {
            CUDA_CHECK_VOID(cudaStreamCreateWithFlags(&solver_streams[s], cudaStreamNonBlocking));
            CUSOLVER_CHECK_VOID(cusolverDnCreate(&solver_handles[s]));
            CUSOLVER_CHECK_VOID(cusolverDnSetStream(solver_handles[s], solver_streams[s]));
        }
    }

    ~BatchedGPUEngine() {
        cudaSetDevice(gpu_id);
        for (auto& kv : fft_plans) cufftDestroy(kv.second);
        fft_plans.clear();
        for (int s = 0; s < N_SOLVER_STREAMS; ++s) {
            if (solver_handles[s]) cusolverDnDestroy(solver_handles[s]);
            if (solver_streams[s]) cudaStreamDestroy(solver_streams[s]);
        }
        if (syev_params) cusolverDnDestroyParams(syev_params);
        if (syevj_params) cusolverDnDestroySyevjInfo(syevj_params);
        if (cusolver) cusolverDnDestroy(cusolver);
        if (cublas) cublasDestroy(cublas);
    }

    cufftHandle get_plan3d(int nr1, int nr2, int nr3, int batch, int use_fp32 = 0) {
        PlanKey key{nr1, nr2, nr3, batch, use_fp32};
        auto it = fft_plans.find(key);
        if (it != fft_plans.end()) return it->second;
        cufftHandle plan = 0;
        int n[3] = {nr3, nr2, nr1};
        int dist = nr1 * nr2 * nr3;
        cufftType ctype = use_fp32 ? CUFFT_C2C : CUFFT_Z2Z;
        CUFFT_CHECK_VOID(cufftPlanMany(&plan, 3, n, nullptr, 1, dist, nullptr, 1, dist, ctype, batch));
        fft_plans[key] = plan;
        return plan;
    }

    // Batched Hermitian eigensolve: solves C_batch matrices A[c] (n x n, col-major, lower) in-place.
    // Jacobi wins for small n; the batched tridiagonal solver wins (and is more accurate) beyond.
    void batched_zheev(int C, int n, double2* A_d, double* ew_d) {
        if (C <= 0 || n <= 0) return;
        int* info_d = (int*)d_dav_info.ensure((size_t)C * sizeof(int));
        auto* A = (cuDoubleComplex*)A_d;
        if (n < 48) {
            int lwork = 0;
            CUSOLVER_CHECK_VOID(cusolverDnZheevjBatched_bufferSize(
                cusolver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER,
                n, A, n, ew_d, &lwork, syevj_params, C));
            auto* work_d = (cuDoubleComplex*)d_dav_work.ensure((size_t)lwork * sizeof(cuDoubleComplex));
            CUSOLVER_CHECK_VOID(cusolverDnZheevjBatched(
                cusolver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER,
                n, A, n, ew_d, work_d, lwork, info_d, syevj_params, C));
            return;
        }
        // Workspace is a few MB per matrix, so bound the matrices per call
        const int C_call = 256;
        for (int c0 = 0; c0 < C; c0 += C_call) {
            int Cc = std::min(C_call, C - c0);
            auto* Ac = A + (size_t)c0 * n * n;
            double* wc = ew_d + (size_t)c0 * n;
            size_t dev_bytes = 0, host_bytes = 0;
            CUSOLVER_CHECK_VOID(cusolverDnXsyevBatched_bufferSize(
                cusolver, syev_params, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER,
                n, CUDA_C_64F, Ac, n, CUDA_R_64F, wc, CUDA_C_64F, &dev_bytes, &host_bytes, Cc));
            void* work_d = d_dav_work.ensure(dev_bytes);
            if (syev_host_work.size() < host_bytes) syev_host_work.resize(host_bytes);
            CUSOLVER_CHECK_VOID(cusolverDnXsyevBatched(
                cusolver, syev_params, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER,
                n, CUDA_C_64F, Ac, n, CUDA_R_64F, wc, CUDA_C_64F,
                work_d, dev_bytes, syev_host_work.data(), host_bytes, info_d + c0, Cc));
        }
    }

    // Batched H|psi> for C_batch (b, k) pairs, m bands starting at col_offset.
    // Optional valid_mask_h [C * m]: if non-null, ONLY runs 3D FFTs on columns with valid_mask_h[c*m+ib] != 0!
    void batched_h_psi(
        int C, int m, int col_offset, int ld_cols,
        int nr1s, int nr2s, int nr3s, int nnr_s,
        int npwx, int npol, int nspin, int domag, int nkb, int nhm, int nat, int nks,
        int shared_k_grid,
        const int* chunk_b_d, const int* chunk_k_d,
        const int* ngk_d, const int* isk_d, const int* igk_idx3d_d, const double* g2kin_d,
        const double* vrs_d, const int* ityp_d, const int* nh_d, const int* ofs_d,
        const double2* vkb_c_d, const double2* deeq_nc_d, const double* deeq_d,
        const double2* psi_d, double2* hpsi_d,
        const int* valid_mask_h = nullptr,
        int use_fp32_vloc = 0,
        // Optional USPP S|psi> output reusing the exact same becp = VKB^H @ psi!
        double2* spsi_d = nullptr,
        int lspinorb = 0,
        const int* tvanp_d = nullptr,
        const double* qq_nt_d = nullptr,
        const double2* qq_so_d = nullptr,
        // Optional Hybrid EXX ACE projector xi_c[C, nbnd_ace, kdim]
        const double2* xi_c_d = nullptr,
        int nbnd_ace = 0
    ) {
        int kdim = npol * npwx;
        // 1. Kinetic term across all C * m * kdim
        {
            long long tot = (long long)C * m * kdim;
            int blk = (int)((tot + 255) / 256);
            k_batched_kinetic<<<blk, 256>>>(
                C, m, npwx, npol, ld_cols, chunk_b_d, chunk_k_d, ngk_d, nks,
                g2kin_d, shared_k_grid, psi_d, col_offset, hpsi_d);
        }

        // 2. Local potential V_eff via large batched 3D cuFFT — compacted to ONLY active/valid columns
        //    with power-of-2 plan quantization (zero per-iter plan churn!) + safe early FP32!
        std::vector<int> h_ic, h_iib;
        h_ic.reserve((size_t)C * m);
        h_iib.reserve((size_t)C * m);
        for (int c = 0; c < C; ++c) {
            for (int ib = 0; ib < m; ++ib) {
                if (valid_mask_h && valid_mask_h[(size_t)c * m + ib] == 0) continue;
                h_ic.push_back(c);
                h_iib.push_back(ib);
            }
        }
        int total_items = (int)h_ic.size();
        if (total_items > 0) {
            size_t elem_sz = use_fp32_vloc ? sizeof(float2) : sizeof(double2);
            size_t bytes_per_item = (size_t)npol * nnr_s * elem_sz;
            // Choose power-of-2 cap fitting ~512 MiB
            int raw_cap = std::max(1, (int)((512ULL * 1024ULL * 1024ULL) / std::max(bytes_per_item, (size_t)1)));
            int max_fft_items = 1;
            while ((max_fft_items << 1) <= raw_cap && max_fft_items < 1024) max_fft_items <<= 1;
            int plan_max = quant_pow2(std::min(max_fft_items, total_items), max_fft_items);
            void* fft_raw = d_fft_buf.ensure((size_t)plan_max * bytes_per_item);

            int* item_c_d = (int*)d_item_c.ensure((size_t)total_items * sizeof(int));
            int* item_ib_d = (int*)d_item_ib.ensure((size_t)total_items * sizeof(int));
            CUDA_CHECK_VOID(cudaMemcpy(item_c_d, h_ic.data(), (size_t)total_items * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK_VOID(cudaMemcpy(item_ib_d, h_iib.data(), (size_t)total_items * sizeof(int), cudaMemcpyHostToDevice));

            double inv_N = 1.0 / (double)nnr_s;
            for (int it0 = 0; it0 < total_items; it0 += max_fft_items) {
                int n_it = std::min(max_fft_items, total_items - it0);
                int n_p = quant_pow2(n_it, max_fft_items);
                cufftHandle plan = get_plan3d(nr1s, nr2s, nr3s, n_p * npol, use_fp32_vloc);
                CUDA_CHECK_VOID(cudaMemset(fft_raw, 0, (size_t)n_p * bytes_per_item));
                if (use_fp32_vloc) {
                    float2* fft_buf = (float2*)fft_raw;
                    long long tot_pw = (long long)n_it * npol * npwx;
                    k_batched_scatter_psi_f32<<<(int)((tot_pw + 255) / 256), 256>>>(
                        n_it, npwx, npol, nnr_s, ld_cols, col_offset,
                        item_c_d + it0, item_ib_d + it0, chunk_b_d, chunk_k_d,
                        ngk_d, nks, igk_idx3d_d, shared_k_grid, psi_d, fft_buf);
                    CUFFT_CHECK_VOID(cufftExecC2C(plan, (cufftComplex*)fft_buf, (cufftComplex*)fft_buf, CUFFT_INVERSE));
                    long long tot_r = (long long)n_it * nnr_s;
                    k_batched_apply_vloc_f32<<<(int)((tot_r + 255) / 256), 256>>>(
                        n_it, nnr_s, nspin, npol, domag, item_c_d + it0, chunk_b_d, chunk_k_d,
                        isk_d, nks, vrs_d, fft_buf);
                    CUFFT_CHECK_VOID(cufftExecC2C(plan, (cufftComplex*)fft_buf, (cufftComplex*)fft_buf, CUFFT_FORWARD));
                    k_batched_gather_hpsi_f32<<<(int)((tot_pw + 255) / 256), 256>>>(
                        n_it, npwx, npol, nnr_s, ld_cols, col_offset, inv_N,
                        item_c_d + it0, item_ib_d + it0, chunk_b_d, chunk_k_d,
                        ngk_d, nks, igk_idx3d_d, shared_k_grid, fft_buf, hpsi_d);
                } else {
                    double2* fft_buf = (double2*)fft_raw;
                    long long tot_pw = (long long)n_it * npol * npwx;
                    k_batched_scatter_psi<<<(int)((tot_pw + 255) / 256), 256>>>(
                        n_it, npwx, npol, nnr_s, ld_cols, col_offset,
                        item_c_d + it0, item_ib_d + it0, chunk_b_d, chunk_k_d,
                        ngk_d, nks, igk_idx3d_d, shared_k_grid, psi_d, fft_buf);
                    CUFFT_CHECK_VOID(cufftExecZ2Z(plan, (cufftDoubleComplex*)fft_buf, (cufftDoubleComplex*)fft_buf, CUFFT_INVERSE));
                    long long tot_r = (long long)n_it * nnr_s;
                    k_batched_apply_vloc<<<(int)((tot_r + 255) / 256), 256>>>(
                        n_it, nnr_s, nspin, npol, domag, item_c_d + it0, chunk_b_d, chunk_k_d,
                        isk_d, nks, vrs_d, fft_buf);
                    CUFFT_CHECK_VOID(cufftExecZ2Z(plan, (cufftDoubleComplex*)fft_buf, (cufftDoubleComplex*)fft_buf, CUFFT_FORWARD));
                    k_batched_gather_hpsi<<<(int)((tot_pw + 255) / 256), 256>>>(
                        n_it, npwx, npol, nnr_s, ld_cols, col_offset, inv_N,
                        item_c_d + it0, item_ib_d + it0, chunk_b_d, chunk_k_d,
                        ngk_d, nks, igk_idx3d_d, shared_k_grid, fft_buf, hpsi_d);
                }
            }
        }

        // 3. Nonlocal potential V_NL via TWO cublasZgemmStridedBatched calls across all C!
        if (nkb > 0) {
            int nm = npol * m;
            double2* becp_d = (double2*)d_becp.ensure((size_t)C * nm * nkb * sizeof(double2));
            double2* ps_d = (double2*)d_ps.ensure((size_t)C * nm * nkb * sizeof(double2));
            const cuDoubleComplex one = make_cuDoubleComplex(1.0, 0.0);
            const cuDoubleComplex zero = make_cuDoubleComplex(0.0, 0.0);

            // Because psi(npwx, npol, m) has stride npwx between spin-up and spin-down,
            // treating psi as (npwx, npol*m) gives becp(nkb, npol*m) in ONE batched ZGEMM!
            const cuDoubleComplex* psi_off = (const cuDoubleComplex*)(psi_d + (size_t)col_offset * kdim);
            cuDoubleComplex* hpsi_off = (cuDoubleComplex*)(hpsi_d + (size_t)col_offset * kdim);
            long long strideA = (long long)npwx * nkb;
            long long strideB = (long long)ld_cols * kdim;
            long long strideC = (long long)nkb * nm;

            CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
                cublas, CUBLAS_OP_C, CUBLAS_OP_N,
                nkb, nm, npwx,
                &one,
                (const cuDoubleComplex*)vkb_c_d, npwx, strideA,
                psi_off, npwx, strideB,
                &zero,
                (cuDoubleComplex*)becp_d, nkb, strideC,
                C));

            long long tot = (long long)C * m * nkb;
            k_batched_apply_deeq<<<(int)((tot + 255) / 256), 256>>>(
                C, m, nkb, nhm, nat, nspin, npol, chunk_b_d, chunk_k_d, isk_d, nks,
                ityp_d, nh_d, ofs_d, deeq_nc_d, deeq_d, becp_d, ps_d);

            CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
                cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                npwx, nm, nkb,
                &one,
                (const cuDoubleComplex*)vkb_c_d, npwx, strideA,
                (const cuDoubleComplex*)ps_d, nkb, strideC,
                &one,
                hpsi_off, npwx, strideB,
                C));

            // Optional USPP S|psi> = |psi> + VKB @ (qq @ becp), reusing becp_d!
            if (spsi_d != nullptr) {
                k_batched_copy_cols<<<(int)(((long long)C * m * kdim + 255) / 256), 256>>>(
                    C, m, kdim, psi_d, ld_cols, col_offset, spsi_d, ld_cols, col_offset);
                k_batched_apply_qq<<<(int)((tot + 255) / 256), 256>>>(
                    C, m, nkb, nhm, nat, npol, lspinorb, ityp_d, tvanp_d, nh_d, ofs_d,
                    qq_nt_d, qq_so_d, becp_d, ps_d);
                cuDoubleComplex* spsi_off = (cuDoubleComplex*)(spsi_d + (size_t)col_offset * kdim);
                CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
                    cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    npwx, nm, nkb,
                    &one,
                    (const cuDoubleComplex*)vkb_c_d, npwx, strideA,
                    (const cuDoubleComplex*)ps_d, nkb, strideC,
                    &one,
                    spsi_off, npwx, strideB,
                    C));
            }
        } else if (spsi_d != nullptr) {
            k_batched_copy_cols<<<(int)(((long long)C * m * kdim + 255) / 256), 256>>>(
                C, m, kdim, psi_d, ld_cols, col_offset, spsi_d, ld_cols, col_offset);
        }

        // 4. Hybrid EXX ACE operator: hpsi -= Xi_c @ (Xi_c^H @ psi) via 2 batched ZGEMMs!
        if (xi_c_d != nullptr && nbnd_ace > 0) {
            const cuDoubleComplex one = make_cuDoubleComplex(1.0, 0.0);
            const cuDoubleComplex mone = make_cuDoubleComplex(-1.0, 0.0);
            const cuDoubleComplex zero = make_cuDoubleComplex(0.0, 0.0);
            double2* ace_tmp = (double2*)d_ace_tmp.ensure((size_t)C * nbnd_ace * m * sizeof(double2));
            const cuDoubleComplex* psi_off = (const cuDoubleComplex*)(psi_d + (size_t)col_offset * kdim);
            cuDoubleComplex* hpsi_off = (cuDoubleComplex*)(hpsi_d + (size_t)col_offset * kdim);
            CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
                cublas, CUBLAS_OP_C, CUBLAS_OP_N, nbnd_ace, m, kdim,
                &one, (const cuDoubleComplex*)xi_c_d, kdim, (long long)nbnd_ace * kdim,
                psi_off, kdim, (long long)ld_cols * kdim,
                &zero, (cuDoubleComplex*)ace_tmp, nbnd_ace, (long long)nbnd_ace * m, C));
            CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
                cublas, CUBLAS_OP_N, CUBLAS_OP_N, kdim, m, nbnd_ace,
                &mone, (const cuDoubleComplex*)xi_c_d, kdim, (long long)nbnd_ace * kdim,
                (const cuDoubleComplex*)ace_tmp, nbnd_ace, (long long)nbnd_ace * m,
                &one, hpsi_off, kdim, (long long)ld_cols * kdim, C));
        }
    }

    // Standalone batched S|psi> = |psi> + VKB @ (qq @ (VKB^H @ psi))
    void batched_s_psi(
        int C, int m, int col_offset, int ld_cols,
        int npwx, int npol, int nkb, int nhm, int nat, int lspinorb,
        const int* ityp_d, const int* tvanp_d, const int* nh_d, const int* ofs_d,
        const double2* vkb_c_d, const double* qq_nt_d, const double2* qq_so_d,
        const double2* psi_d, double2* spsi_d
    ) {
        int kdim = npol * npwx;
        k_batched_copy_cols<<<(int)(((long long)C * m * kdim + 255) / 256), 256>>>(
            C, m, kdim, psi_d, ld_cols, col_offset, spsi_d, ld_cols, col_offset);
        if (nkb <= 0) return;
        int nm = npol * m;
        double2* becp_d = (double2*)d_becp.ensure((size_t)C * nm * nkb * sizeof(double2));
        double2* ps_d = (double2*)d_ps.ensure((size_t)C * nm * nkb * sizeof(double2));
        const cuDoubleComplex one = make_cuDoubleComplex(1.0, 0.0);
        const cuDoubleComplex zero = make_cuDoubleComplex(0.0, 0.0);
        const cuDoubleComplex* psi_off = (const cuDoubleComplex*)(psi_d + (size_t)col_offset * kdim);
        cuDoubleComplex* spsi_off = (cuDoubleComplex*)(spsi_d + (size_t)col_offset * kdim);
        long long strideA = (long long)npwx * nkb;
        long long strideB = (long long)ld_cols * kdim;
        long long strideC = (long long)nkb * nm;
        CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
            cublas, CUBLAS_OP_C, CUBLAS_OP_N, nkb, nm, npwx,
            &one, (const cuDoubleComplex*)vkb_c_d, npwx, strideA,
            psi_off, npwx, strideB, &zero, (cuDoubleComplex*)becp_d, nkb, strideC, C));
        long long tot = (long long)C * m * nkb;
        k_batched_apply_qq<<<(int)((tot + 255) / 256), 256>>>(
            C, m, nkb, nhm, nat, npol, lspinorb, ityp_d, tvanp_d, nh_d, ofs_d,
            qq_nt_d, qq_so_d, becp_d, ps_d);
        CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
            cublas, CUBLAS_OP_N, CUBLAS_OP_N, npwx, nm, nkb,
            &one, (const cuDoubleComplex*)vkb_c_d, npwx, strideA,
            (const cuDoubleComplex*)ps_d, nkb, strideC, &one, spsi_off, npwx, strideB, C));
    }

    // Interpolate dense veff_in[B, nspin, nnr] -> smooth vrs_in[B, nspin, nnr_s] (when doublegrid)
    // AND recompute USPP deeq[B, nspin, nat, nhm, nhm] via newd_us (when okvan)!
    void batched_update_vrs_and_deeq(
        int B, int nr1, int nr2, int nr3, int nnr,
        int nr1s, int nr2s, int nr3s, int nnr_s,
        int ngm, int ngms, int nspin, int nat, int nhm, int nh_tri,
        int doublegrid, int okvan,
        const int* active_d, const double* omega_d,
        const double* g_d, const int* g_idx3d_d, const int* g_idx3d_s_d,
        const double* tau_d, const int* ityp_d, const int* tvanp_d, const int* nh_d,
        const double* dvan_d, const double2* qgm0_d,
        const double* veff_dense_d,
        double* vrs_smooth_d,
        double* deeq_d,
        int gst = 0, int gst_s = 0, long long qst = 0,  // per-slot strides of the G tables (0: shared)
        double2* deeq_nc_d = nullptr, int domag = 0     // noncollinear: rebuild deeq_nc from deeq
    ) {
        if (!doublegrid && !okvan) return;
        int B_s = B * nspin;
        double inv_N = 1.0 / (double)nnr;
        double2* vfft = (double2*)d_fft_buf.ensure((size_t)B_s * std::max(nnr, nnr_s) * sizeof(double2));
        double2* veff_g_d = (double2*)d_veff_g.ensure((size_t)B_s * ngm * sizeof(double2));

        // 1. Forward FFT of veff_dense -> veff_g[B, nspin, ngm]
        k_batched_pack_real_to_cpx<<<(int)(((long long)B_s * nnr + 255) / 256), 256>>>(B_s, nnr, veff_dense_d, vfft);
        cufftHandle plan_p = get_plan3d(nr1, nr2, nr3, B_s);
        CUFFT_CHECK_VOID(cufftExecZ2Z(plan_p, (cufftDoubleComplex*)vfft, (cufftDoubleComplex*)vfft, CUFFT_FORWARD));
        k_batched_extract_rhog<<<(int)(((long long)B_s * ngm + 255) / 256), 256>>>(
            B_s, ngm, nnr, inv_N, g_idx3d_d, vfft, veff_g_d, nspin, gst);

        // 2. If doublegrid, interpolate veff_g[0..ngms-1] -> vrs_smooth on dffts
        if (doublegrid) {
            CUDA_CHECK_VOID(cudaMemset(vfft, 0, (size_t)B_s * nnr_s * sizeof(double2)));
            k_batched_scatter_g_to_smooth<<<(int)(((long long)B_s * ngms + 255) / 256), 256>>>(
                B_s, ngms, ngm, nnr_s, g_idx3d_s_d, veff_g_d, vfft, nspin, gst_s);
            cufftHandle plan_s = get_plan3d(nr1s, nr2s, nr3s, B_s);
            CUFFT_CHECK_VOID(cufftExecZ2Z(plan_s, (cufftDoubleComplex*)vfft, (cufftDoubleComplex*)vfft, CUFFT_INVERSE));
            k_batched_cpx_to_real<<<(int)(((long long)B_s * nnr_s + 255) / 256), 256>>>(B_s, nnr_s, vfft, vrs_smooth_d);
        }

        // 3. If okvan, update deeq[B, nspin, nat, nhm, nhm] via batched newd_us!
        if (okvan && deeq_d != nullptr) {
            int nblk = B * nspin * nat * nh_tri;
            k_batched_newd_us<<<nblk, 256>>>(
                B, ngm, nspin, nat, nhm, nh_tri, active_d, omega_d, g_d, tau_d,
                ityp_d, tvanp_d, nh_d, dvan_d, qgm0_d, veff_g_d, deeq_d, gst, qst);
            if (deeq_nc_d != nullptr) {
                k_batched_newd_nc<<<(int)(((long long)B * nat * nhm * nhm + 255) / 256), 256>>>(
                    B, nat, nhm, domag, active_d, ityp_d, dvan_d, deeq_d, deeq_nc_d);
            }
        }
    }

    // Batched v_of_rho: rho_r[B, nspin, nnr] & rho_g[B, nspin, ngm] -> vhxc_out[B, nspin, nnr], ehart[B], etxc[B]
    void batched_v_of_rho(
        int B, int nr1, int nr2, int nr3, int nnr, int ngm, int gstart,
        int nspin, int domag, int has_gga, int is_pbesol,
        const int* active_d, const int* lsign_d, const double* ux_d,
        const double* omega_d, const double* tpiba_d, const double* tpiba2_d,
        const double* g_d, const double* gg_d, const int* g_idx3d_d,
        const double* rho_core_d, const double2* rhog_core_d,
        const double* rho_r_d, const double2* rho_g_d,
        double* vhxc_out_d, double* ehart_d, double* etxc_d,
        int iexch = 1, int icorr = 4, int igcx = 3, double exx_fraction = 0.0, double erfc_scrlen = 0.0,
        const int* exx_started_d = nullptr,
        int gst = 0  // per-slot stride of g/gg/g_idx3d (0: one lattice shared by all b)
    ) {
        double inv_N = 1.0 / (double)nnr;
        int nspin0 = (nspin == 4) ? (domag ? 2 : 1) : nspin;

        CUDA_CHECK_VOID(cudaMemset(ehart_d, 0, (size_t)B * sizeof(double)));
        CUDA_CHECK_VOID(cudaMemset(etxc_d, 0, (size_t)B * sizeof(double)));

        // 1. Batched Hartree in G-space -> batched 3D IFFT (B grids in ONE cuFFT!)
        double2* vh_fft = (double2*)d_vh_fft.ensure((size_t)B * nnr * sizeof(double2));
        CUDA_CHECK_VOID(cudaMemset(vh_fft, 0, (size_t)B * nnr * sizeof(double2)));
        {
            long long tot = (long long)B * ngm;
            k_batched_v_hartree<<<(int)((tot + 255) / 256), 256>>>(
                B, ngm, nspin, nnr, gstart, active_d, tpiba2_d, omega_d, gg_d, g_idx3d_d,
                rho_g_d, vh_fft, ehart_d, gst);
        }
        cufftHandle plan_b = get_plan3d(nr1, nr2, nr3, B);
        CUFFT_CHECK_VOID(cufftExecZ2Z(plan_b, (cufftDoubleComplex*)vh_fft, (cufftDoubleComplex*)vh_fft, CUFFT_INVERSE));

        // 2. Batched LDA XC (+ fill rhoaux for GGA)
        double* rhoaux_d = has_gga ? (double*)d_rhoaux.ensure((size_t)B * nspin0 * nnr * sizeof(double)) : nullptr;
        {
            long long tot = (long long)B * nnr;
            k_batched_lda_xc<<<(int)((tot + 255) / 256), 256>>>(
                B, nnr, nspin, domag, iexch, icorr, exx_fraction, active_d, exx_started_d,
                lsign_d, ux_d, omega_d, rho_r_d, rho_core_d, vhxc_out_d, rhoaux_d, etxc_d);
        }

        // 3. Batched GGA (PBE / PBEsol / HSE06 / PBE0) across ALL B systems simultaneously!
        double* v1_gga_d = nullptr;
        double2* div_fft_d = nullptr;
        if (has_gga) {
            int B_s0 = B * nspin0;
            double2* aux_fft = (double2*)d_fft_buf.ensure((size_t)B_s0 * nnr * sizeof(double2));
            double2* rhog_aux = (double2*)d_div_fft.ensure((size_t)B_s0 * std::max(ngm, nnr) * sizeof(double2));
            {
                long long tot = (long long)B_s0 * nnr;
                k_batched_pack_real_to_cpx<<<(int)((tot + 255) / 256), 256>>>(B_s0, nnr, rhoaux_d, aux_fft);
            }
            cufftHandle plan_bs0 = get_plan3d(nr1, nr2, nr3, B_s0);
            CUFFT_CHECK_VOID(cufftExecZ2Z(plan_bs0, (cufftDoubleComplex*)aux_fft, (cufftDoubleComplex*)aux_fft, CUFFT_FORWARD));
            {
                long long tot = (long long)B_s0 * ngm;
                k_batched_extract_rhog<<<(int)((tot + 255) / 256), 256>>>(B_s0, ngm, nnr, inv_N, g_idx3d_d, aux_fft, rhog_aux, nspin0, gst);
            }

            double2* grad_fft = (double2*)d_grad_fft.ensure((size_t)B_s0 * 3 * nnr * sizeof(double2));
            CUDA_CHECK_VOID(cudaMemset(grad_fft, 0, (size_t)B_s0 * 3 * nnr * sizeof(double2)));
            {
                long long tot = (long long)B_s0 * ngm;
                k_batched_grad_g_scatter<<<(int)((tot + 255) / 256), 256>>>(
                    B, nspin0, ngm, nnr, active_d, tpiba_d, g_d, g_idx3d_d, rhog_aux, grad_fft, gst);
            }
            cufftHandle plan_bs0_3 = get_plan3d(nr1, nr2, nr3, B_s0 * 3);
            CUFFT_CHECK_VOID(cufftExecZ2Z(plan_bs0_3, (cufftDoubleComplex*)grad_fft, (cufftDoubleComplex*)grad_fft, CUFFT_INVERSE));

            v1_gga_d = (double*)d_v1_gga.ensure((size_t)B_s0 * nnr * sizeof(double));
            {
                long long tot = (long long)B * nnr;
                k_batched_gga_pbe<<<(int)((tot + 255) / 256), 256>>>(
                    B, nnr, nspin0, is_pbesol, igcx, exx_fraction, erfc_scrlen,
                    active_d, exx_started_d, omega_d, rhoaux_d, grad_fft,
                    v1_gga_d, grad_fft, etxc_d);
            }

            CUFFT_CHECK_VOID(cufftExecZ2Z(plan_bs0_3, (cufftDoubleComplex*)grad_fft, (cufftDoubleComplex*)grad_fft, CUFFT_FORWARD));
            div_fft_d = (double2*)d_div_fft.ensure((size_t)B_s0 * nnr * sizeof(double2));
            CUDA_CHECK_VOID(cudaMemset(div_fft_d, 0, (size_t)B_s0 * nnr * sizeof(double2)));
            {
                long long tot = (long long)B_s0 * ngm;
                k_batched_div_g_assemble<<<(int)((tot + 255) / 256), 256>>>(
                    B, nspin0, ngm, nnr, inv_N, active_d, tpiba_d, g_d, g_idx3d_d, grad_fft, div_fft_d, gst);
            }
            CUFFT_CHECK_VOID(cufftExecZ2Z(plan_bs0, (cufftDoubleComplex*)div_fft_d, (cufftDoubleComplex*)div_fft_d, CUFFT_INVERSE));
        }

        // 4. Combine V_H + V_xc_lda + V_xc_gga into vhxc_out_d
        {
            long long tot = (long long)B * nnr;
            k_batched_combine_vhxc<<<(int)((tot + 255) / 256), 256>>>(
                B, nnr, nspin, domag, has_gga, active_d, lsign_d, ux_d, rho_r_d, vh_fft, v1_gga_d, div_fft_d, vhxc_out_d);
        }
    }

    // Batched Hybrid EXX + ACE Builder across active slots where build_mask_h[b] == 1!
    // Builds Xi[B, nks, nbnd, kdim] on GPU and outputs exact fock2[B] = sum_{k,i} wg * <psi|V_X|psi>!
    void batched_exx_build_ace(
        int B, const HostSystemState& ref,
        const std::vector<int>& build_mask_h,
        const std::vector<double>& wg_all_h,
        const std::vector<HostSystemState>& systems,
        const std::vector<int>& slot_sys,
        int shared_k,
        const int* ngk_d, const int* igk_d, const int* igk_idx3d_p_d,
        const double* g_d, const int* g_idx3d_d, const double* xk_d, const double* tau_d,
        const double* omega_d, const double* tpiba2_d, const double* wg_d,
        const int* ityp_d, const int* tvanp_d, const int* nh_d, const int* ofs_d,
        const double2* vkb_sp_d,
        const int* indv_d, const int* nhtol_d, const int* nhtolm_d,
        const int* lpx_d, const int* lpl_d, const double* ap_d, const double* tab_qrad_d,
        const double* xkq_d, const int* index_xk_d, const int* index_sym_d,
        const int* rir_d, const double2* d_spin_d,
        const int* irt_d, const double* w_d1_d, const double* w_d2_d, const double* w_d3_d,
        const double2* evc_d,
        double2* ace_xi_d,          // [B * nks * nbnd * kdim] (updated ONLY for build_mask_h[b]==1)
        std::vector<double>& fock2_out
    ) {
        const int nr1 = ref.nr1, nr2 = ref.nr2, nr3 = ref.nr3, nnr = ref.nnr;
        const int ngm = ref.ngm, nat = ref.nat, nsp = ref.nsp, npol = ref.npol;
        const int nks = ref.nks, npwx = ref.npwx, nbnd = ref.nbnd, nkb = ref.nkb, nhm = ref.nhm;
        const int kdim = npol * npwx, okvan = ref.okvan, nkqs = ref.nkqs, nqs = ref.nqs;
        const int nh_tri = okvan ? ref.nh_tri : 1;

        std::vector<int> b_list;
        for (int b = 0; b < B; ++b) if (build_mask_h[b]) b_list.push_back(b);
        if (b_list.empty()) return;

        // Compute x_occ[B, nks, nbnd] = wg / wk and upper bound nocc across active slots
        int nocc = 0;
        std::vector<double> xocc_full((size_t)B * nks * nbnd, 0.0);
        for (int b : b_list) {
            const auto& s = systems[slot_sys[b]];
            for (int k = 0; k < nks; ++k) {
                double w = s.wk[k];
                if (fabs(w) <= 1e-12) continue;
                for (int ib = 0; ib < nbnd; ++ib) {
                    double o = wg_all_h[((size_t)b * nks + k) * nbnd + ib] / w;
                    xocc_full[((size_t)b * nks + k) * nbnd + ib] = o;
                    if (fabs(o) > 1e-10 && ib + 1 > nocc) nocc = ib + 1;
                }
            }
        }
        if (nocc <= 0) return;

        std::vector<double> xocc_h((size_t)B * nks * nocc, 0.0);
        for (int b : b_list)
            for (int k = 0; k < nks; ++k)
                for (int m = 0; m < nocc; ++m)
                    xocc_h[((size_t)b * nks + k) * nocc + m] = xocc_full[((size_t)b * nks + k) * nbnd + m];

        double* xocc_d = (double*)d_exx_xocc.ensure(xocc_h.size() * sizeof(double));
        CUDA_CHECK_VOID(cudaMemcpy(xocc_d, xocc_h.data(), xocc_h.size() * sizeof(double), cudaMemcpyHostToDevice));
        int* bmask_d = (int*)d_active.ensure((size_t)B * sizeof(int));
        CUDA_CHECK_VOID(cudaMemcpy(bmask_d, build_mask_h.data(), (size_t)B * sizeof(int), cudaMemcpyHostToDevice));

        // 1. IFFT all evc[B, nks, nbnd, npol] onto EXX grid dfftp (nr1, nr2, nr3) -> psi_r_all
        double2* psi_r_all = (double2*)d_exx_psi_r.ensure((size_t)B * nks * nbnd * npol * nnr * sizeof(double2));
        CUDA_CHECK_VOID(cudaMemset(psi_r_all, 0, (size_t)B * nks * nbnd * npol * nnr * sizeof(double2)));
        {
            long long tot = (long long)B * nks * nbnd * npol * npwx;
            k_batched_exx_scatter_evc<<<(int)((tot + 255) / 256), 256>>>(
                B, nks, nbnd, nbnd, npol, npwx, nnr, bmask_d, ngk_d, igk_idx3d_p_d, shared_k, evc_d, psi_r_all);
            int total_wf = B * nks * nbnd * npol;
            int chunk_wf = std::max(1, std::min(total_wf, (int)((512ULL * 1024ULL * 1024ULL) / ((size_t)nnr * sizeof(double2)))));
            for (int w0 = 0; w0 < total_wf; w0 += chunk_wf) {
                int nw = std::min(chunk_wf, total_wf - w0);
                cufftHandle plan = get_plan3d(nr1, nr2, nr3, nw);
                CUFFT_CHECK_VOID(cufftExecZ2Z(plan, (cufftDoubleComplex*)(psi_r_all + (size_t)w0 * nnr),
                                              (cufftDoubleComplex*)(psi_r_all + (size_t)w0 * nnr), CUFFT_INVERSE));
            }
        }

        // 2. Rotate occupied bands -> exxbuff[B, nkqs, nocc, npol, nnr]
        //    (Note: psi_r_all has stride nbnd, so pass psi_r_occ compactly if nocc < nbnd, or copy nocc)
        double2* exxbuff_d = (double2*)d_exx_buff.ensure((size_t)B * nkqs * nocc * npol * nnr * sizeof(double2));
        // Compact occupied psi_r into scratch if nocc < nbnd, else reuse psi_r_all directly!
        double2* psi_ibz_occ = psi_r_all;
        if (nocc < nbnd) {
            psi_ibz_occ = (double2*)d_exx_res_r.ensure((size_t)B * nks * nocc * npol * nnr * sizeof(double2));
            for (int b : b_list) {
                for (int k = 0; k < nks; ++k) {
                    CUDA_CHECK_VOID(cudaMemcpy(
                        psi_ibz_occ + (size_t)(b * nks + k) * nocc * npol * nnr,
                        psi_r_all + (size_t)(b * nks + k) * nbnd * npol * nnr,
                        (size_t)nocc * npol * nnr * sizeof(double2), cudaMemcpyDeviceToDevice));
                }
            }
        }
        {
            long long tot = (long long)B * nkqs * nocc * nnr;
            k_batched_exx_rotate_wfc<<<(int)((tot + 255) / 256), 256>>>(
                B, nks, nkqs, nocc, npol, nnr, bmask_d, index_xk_d, index_sym_d, rir_d, d_spin_d,
                psi_ibz_occ, exxbuff_d);
        }

        // 3. If USPP: compute becpsi[B, nks, nbnd, nkb] and rotate -> becxx[B, nkqs, nocc, nkb]
        double2* becpsi_d = nullptr;
        double2* becxx_d = nullptr;
        double2* deexx_d = nullptr;
        double2* qgm_q_d = nullptr;
        const cuDoubleComplex one = make_cuDoubleComplex(1.0, 0.0);
        const cuDoubleComplex zero = make_cuDoubleComplex(0.0, 0.0);
        if (okvan && nkb > 0) {
            becpsi_d = (double2*)d_exx_becpsi.ensure((size_t)B * nks * nbnd * nkb * sizeof(double2));
            becxx_d = (double2*)d_exx_becxx.ensure((size_t)B * nkqs * nocc * nkb * sizeof(double2));
            deexx_d = (double2*)d_exx_deexx.ensure((size_t)B * nks * nbnd * nkb * sizeof(double2));
            qgm_q_d = (double2*)d_exx_qgm_q.ensure((size_t)nsp * nh_tri * ngm * sizeof(double2));
            CUDA_CHECK_VOID(cudaMemset(deexx_d, 0, (size_t)B * nks * nbnd * nkb * sizeof(double2)));

            // Build VKB & becpsi = VKB^H @ evc for all active (b, k)
            std::vector<int> cb_v, ck_v;
            for (int b : b_list) for (int k = 0; k < nks; ++k) { cb_v.push_back(b); ck_v.push_back(k); }
            int C_all = (int)cb_v.size();
            int* cb_d = (int*)d_chunk_b.ensure((size_t)C_all * sizeof(int));
            int* ck_d = (int*)d_chunk_k.ensure((size_t)C_all * sizeof(int));
            CUDA_CHECK_VOID(cudaMemcpy(cb_d, cb_v.data(), (size_t)C_all * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK_VOID(cudaMemcpy(ck_d, ck_v.data(), (size_t)C_all * sizeof(int), cudaMemcpyHostToDevice));
            double2* vkb_c_d = (double2*)d_vkb_c.ensure((size_t)C_all * nkb * npwx * sizeof(double2));
            double2* evc_c_d = (double2*)d_psi.ensure((size_t)C_all * nbnd * kdim * sizeof(double2));
            k_batched_build_vkb<<<(int)(((long long)C_all * nat * npwx + 255) / 256), 256>>>(
                C_all, npwx, nkb, nhm, nat, nsp, cb_d, ck_d, ngk_d, nks,
                igk_d, shared_k, g_d, ngm, 1, xk_d, tau_d, ityp_d, nh_d, ofs_d, vkb_sp_d, shared_k, vkb_c_d);
            k_batched_evc_transfer<<<(int)(((long long)C_all * nbnd * kdim + 255) / 256), 256>>>(
                C_all, nbnd, kdim, nbnd, nks, 0, cb_d, ck_d, (double2*)evc_d, evc_c_d);
            double2* bec_c_d = (double2*)d_becp.ensure((size_t)C_all * nbnd * nkb * sizeof(double2));
            CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
                cublas, CUBLAS_OP_C, CUBLAS_OP_N, nkb, nbnd, npwx,
                &one, (const cuDoubleComplex*)vkb_c_d, npwx, (long long)npwx * nkb,
                (const cuDoubleComplex*)evc_c_d, npwx, (long long)nbnd * kdim,
                &zero, (cuDoubleComplex*)bec_c_d, nkb, (long long)nkb * nbnd, C_all));
            for (int idx = 0; idx < C_all; ++idx) {
                int b = cb_v[idx], k = ck_v[idx];
                CUDA_CHECK_VOID(cudaMemcpy(
                    becpsi_d + (size_t)(b * nks + k) * nbnd * nkb,
                    bec_c_d + (size_t)idx * nbnd * nkb,
                    (size_t)nbnd * nkb * sizeof(double2), cudaMemcpyDeviceToDevice));
            }
            // Extract occupied becxx0[B, nks, nocc, nkb] and rotate -> becxx[B, nkqs, nocc, nkb]
            double2* becxx0_d = (double2*)d_ps.ensure((size_t)B * nks * nocc * nkb * sizeof(double2));
            for (int b : b_list) {
                for (int k = 0; k < nks; ++k) {
                    CUDA_CHECK_VOID(cudaMemcpy(
                        becxx0_d + (size_t)(b * nks + k) * nocc * nkb,
                        becpsi_d + (size_t)(b * nks + k) * nbnd * nkb,
                        (size_t)nocc * nkb * sizeof(double2), cudaMemcpyDeviceToDevice));
                }
            }
            long long tot_rb = (long long)B * nkqs * nocc * nat;
            k_batched_exx_rotate_becxx<<<(int)((tot_rb + 255) / 256), 256>>>(
                B, nks, nkqs, nocc, nkb, nat, nhm, ref.nsym, bmask_d,
                index_xk_d, index_sym_d, xk_d, xkq_d, tau_d, ityp_d, nh_d, ofs_d,
                nhtol_d, nhtolm_d, irt_d, w_d1_d, w_d2_d, w_d3_d, becxx0_d, becxx_d);
        }

        // 4. Batched Pair-Density Convolution across ALL active (b, k, i, iq, m)!
        double2* res_r_d = (double2*)d_exx_res_r.ensure((size_t)B * nks * nbnd * npol * nnr * sizeof(double2));
        CUDA_CHECK_VOID(cudaMemset(res_r_d, 0, (size_t)B * nks * nbnd * npol * nnr * sizeof(double2)));

        size_t pair_bytes = (size_t)nnr * 2ULL * sizeof(double2);
        int raw_p = std::max(1, (int)((512ULL * 1024ULL * 1024ULL) / std::max(pair_bytes, (size_t)1)));
        int max_pairs = 1;
        while ((max_pairs << 1) <= raw_p && max_pairs < 2048) max_pairs <<= 1;

        double2* rhoc_d = (double2*)d_exx_rhoc.ensure((size_t)max_pairs * nnr * sizeof(double2));
        double2* vc_d = (double2*)d_exx_vc.ensure((size_t)max_pairs * nnr * sizeof(double2));
        double inv_N = 1.0 / (double)nnr;

        auto flush_pairs = [&](const std::vector<int>& pb, const std::vector<int>& pk,
                               const std::vector<int>& pi, const std::vector<int>& pikq,
                               const std::vector<int>& pm, const double2* qgm_cur) {
            int np_tot = (int)pb.size();
            if (np_tot == 0) return;
            int* pb_d = (int*)d_exx_pb.ensure((size_t)np_tot * sizeof(int));
            int* pk_d = (int*)d_exx_pk.ensure((size_t)np_tot * sizeof(int));
            int* pi_d = (int*)d_exx_pi.ensure((size_t)np_tot * sizeof(int));
            int* pikq_d = (int*)d_exx_pikq.ensure((size_t)np_tot * sizeof(int));
            int* pm_d = (int*)d_exx_pm.ensure((size_t)np_tot * sizeof(int));
            int* pqs_d = (int*)d_exx_pqslot.ensure((size_t)np_tot * sizeof(int));
            CUDA_CHECK_VOID(cudaMemcpy(pb_d, pb.data(), (size_t)np_tot * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK_VOID(cudaMemcpy(pk_d, pk.data(), (size_t)np_tot * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK_VOID(cudaMemcpy(pi_d, pi.data(), (size_t)np_tot * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK_VOID(cudaMemcpy(pikq_d, pikq.data(), (size_t)np_tot * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK_VOID(cudaMemcpy(pm_d, pm.data(), (size_t)np_tot * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK_VOID(cudaMemset(pqs_d, 0, (size_t)np_tot * sizeof(int)));

            for (int p0 = 0; p0 < np_tot; p0 += max_pairs) {
                int np = std::min(max_pairs, np_tot - p0);
                int np_plan = quant_pow2(np, max_pairs);
                cufftHandle plan = get_plan3d(nr1, nr2, nr3, np_plan);

                long long tot_r = (long long)np * nnr;
                k_batched_exx_pair_rho<<<(int)((tot_r + 255) / 256), 256>>>(
                    np, nnr, npol, nks, nkqs, nbnd, nocc,
                    pb_d + p0, pk_d + p0, pi_d + p0, pikq_d + p0, pm_d + p0,
                    omega_d, psi_r_all, exxbuff_d, rhoc_d);
                if (np < np_plan) CUDA_CHECK_VOID(cudaMemset(rhoc_d + (size_t)np * nnr, 0, (size_t)(np_plan - np) * nnr * sizeof(double2)));
                CUFFT_CHECK_VOID(cufftExecZ2Z(plan, (cufftDoubleComplex*)rhoc_d, (cufftDoubleComplex*)rhoc_d, CUFFT_FORWARD));

                CUDA_CHECK_VOID(cudaMemset(vc_d, 0, (size_t)np_plan * nnr * sizeof(double2)));
                long long tot_g = (long long)np * ngm;
                k_batched_exx_addusxx_and_coulomb<<<(int)((tot_g + 255) / 256), 256>>>(
                    np, ngm, nnr, nks, nkqs, nbnd, nocc, nkb, nat, nh_tri,
                    okvan, ref.nq1, ref.nq2, ref.nq3, nqs, ref.x_gamma_extrap,
                    ref.erfc_scrlen, ref.erf_scrlen, ref.yukawa, ref.gau_scrlen, ref.exxdiv, ref.grid_factor,
                    inv_N,
                    ref.at[0], ref.at[1], ref.at[2], ref.at[3], ref.at[4], ref.at[5], ref.at[6], ref.at[7], ref.at[8],
                    pb_d + p0, pk_d + p0, pi_d + p0, pikq_d + p0, pm_d + p0,
                    index_xk_d, xk_d, xkq_d, tpiba2_d, g_d, g_idx3d_d, xocc_d,
                    tau_d, ityp_d, tvanp_d, nh_d, ofs_d, becpsi_d, becxx_d, qgm_cur, pqs_d + p0,
                    rhoc_d, vc_d);

                if (okvan && qgm_cur != nullptr) {
                    k_batched_exx_newdxx_g<<<np * nkb, 256>>>(
                        np, ngm, nnr, nks, nkqs, nbnd, nocc, nkb, nat, nh_tri,
                        pb_d + p0, pk_d + p0, pi_d + p0, pikq_d + p0, pm_d + p0,
                        omega_d, xk_d, xkq_d, g_d, g_idx3d_d, tau_d,
                        ityp_d, tvanp_d, nh_d, ofs_d, becxx_d, qgm_cur, vc_d, deexx_d);
                }

                CUFFT_CHECK_VOID(cufftExecZ2Z(plan, (cufftDoubleComplex*)vc_d, (cufftDoubleComplex*)vc_d, CUFFT_INVERSE));
                long long tot_acc = (long long)np * npol * nnr;
                k_batched_exx_accum_vx<<<(int)((tot_acc + 255) / 256), 256>>>(
                    np, nnr, npol, nks, nkqs, nbnd, nocc,
                    pb_d + p0, pk_d + p0, pi_d + p0, pikq_d + p0, pm_d + p0,
                    vc_d, exxbuff_d, res_r_d);
            }
        };

        if (!okvan) {
            std::vector<int> pb, pk, pi, pikq, pm;
            for (int b : b_list) {
                for (int k = 0; k < nks; ++k) {
                    for (int iq = 0; iq < nqs; ++iq) {
                        int ikq = ref.index_xkq[(size_t)iq * nks + k];
                        int ik_occ = ref.index_xk[ikq];
                        for (int m = 0; m < nocc; ++m) {
                            if (fabs(xocc_h[((size_t)b * nks + ik_occ) * nocc + m]) <= 1e-10) continue;
                            for (int i = 0; i < nbnd; ++i) {
                                pb.push_back(b); pk.push_back(k); pi.push_back(i);
                                pikq.push_back(ikq); pm.push_back(m);
                            }
                        }
                    }
                }
            }
            flush_pairs(pb, pk, pi, pikq, pm, nullptr);
        } else {
            // USPP: group by unique (k, iq) so qgm_q(k - xkq + G) is computed ONCE and shared across ALL B, i, m!
            for (int k = 0; k < nks; ++k) {
                for (int iq = 0; iq < nqs; ++iq) {
                    int ikq = ref.index_xkq[(size_t)iq * nks + k];
                    int ik_occ = ref.index_xk[ikq];
                    std::vector<int> pb, pk, pi, pikq, pm;
                    for (int b : b_list) {
                        for (int m = 0; m < nocc; ++m) {
                            if (fabs(xocc_h[((size_t)b * nks + ik_occ) * nocc + m]) <= 1e-10) continue;
                            for (int i = 0; i < nbnd; ++i) {
                                pb.push_back(b); pk.push_back(k); pi.push_back(i);
                                pikq.push_back(ikq); pm.push_back(m);
                            }
                        }
                    }
                    if (pb.empty()) continue;
                    double qx = ref.xk[3 * k + 0] - ref.xkq[3 * ikq + 0];
                    double qy = ref.xk[3 * k + 1] - ref.xkq[3 * ikq + 1];
                    double qz = ref.xk[3 * k + 2] - ref.xkq[3 * ikq + 2];
                    k_batched_exx_qgm_q<<<(ngm + 255) / 256, 256>>>(
                        nsp, ngm, nhm, nh_tri, ref.lmaxq, ref.nlx, ref.nqxq, ref.nb_tri, ref.mx_lpl, ref.ap_n1,
                        ref.tpiba, ref.omega, ref.dq, qx, qy, qz, g_d, tvanp_d, nh_d,
                        indv_d, nhtolm_d, lpx_d, lpl_d, ap_d, tab_qrad_d, qgm_q_d);
                    flush_pairs(pb, pk, pi, pikq, pm, qgm_q_d);
                }
            }
        }

        // 5. Forward FFT res_r -> G-space & gather into vxpsi[B, nks, nbnd, kdim] (scaled by -exx_fraction / nnr)
        {
            int total_wf = B * nks * nbnd * npol;
            int chunk_wf = std::max(1, std::min(total_wf, (int)((512ULL * 1024ULL * 1024ULL) / ((size_t)nnr * sizeof(double2)))));
            for (int w0 = 0; w0 < total_wf; w0 += chunk_wf) {
                int nw = std::min(chunk_wf, total_wf - w0);
                cufftHandle plan = get_plan3d(nr1, nr2, nr3, nw);
                CUFFT_CHECK_VOID(cufftExecZ2Z(plan, (cufftDoubleComplex*)(res_r_d + (size_t)w0 * nnr),
                                              (cufftDoubleComplex*)(res_r_d + (size_t)w0 * nnr), CUFFT_FORWARD));
            }
        }
        double2* vxpsi_d = (double2*)d_exx_vxpsi.ensure((size_t)B * nks * nbnd * kdim * sizeof(double2));
        {
            long long tot = (long long)B * nks * nbnd * npol * npwx;
            k_batched_exx_gather_vx<<<(int)((tot + 255) / 256), 256>>>(
                B, nks, nbnd, npol, npwx, nnr, -ref.exx_fraction * inv_N,
                bmask_d, ngk_d, igk_idx3d_p_d, shared_k, res_r_d, vxpsi_d);
        }

        // USPP: add_nlxx_pot: vxpsi[b, k] += (-exx_fraction) * VKB[b, k] @ deexx[b, k]
        if (okvan && nkb > 0) {
            std::vector<int> cb_v, ck_v;
            for (int b : b_list) for (int k = 0; k < nks; ++k) { cb_v.push_back(b); ck_v.push_back(k); }
            int C_all = (int)cb_v.size();
            int* cb_d = (int*)d_chunk_b.ensure((size_t)C_all * sizeof(int));
            int* ck_d = (int*)d_chunk_k.ensure((size_t)C_all * sizeof(int));
            CUDA_CHECK_VOID(cudaMemcpy(cb_d, cb_v.data(), (size_t)C_all * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK_VOID(cudaMemcpy(ck_d, ck_v.data(), (size_t)C_all * sizeof(int), cudaMemcpyHostToDevice));
            double2* vkb_c_d = (double2*)d_vkb_c.ensure((size_t)C_all * nkb * npwx * sizeof(double2));
            k_batched_build_vkb<<<(int)(((long long)C_all * nat * npwx + 255) / 256), 256>>>(
                C_all, npwx, nkb, nhm, nat, nsp, cb_d, ck_d, ngk_d, nks,
                igk_d, shared_k, g_d, ngm, 1, xk_d, tau_d, ityp_d, nh_d, ofs_d, vkb_sp_d, shared_k, vkb_c_d);
            cuDoubleComplex neg_alpha = make_cuDoubleComplex(-ref.exx_fraction, 0.0);
            for (int idx = 0; idx < C_all; ++idx) {
                int b = cb_v[idx], k = ck_v[idx];
                CUBLAS_CHECK_VOID(cublasZgemm(
                    cublas, CUBLAS_OP_N, CUBLAS_OP_N, npwx, nbnd, nkb,
                    &neg_alpha,
                    (const cuDoubleComplex*)(vkb_c_d + (size_t)idx * npwx * nkb), npwx,
                    (const cuDoubleComplex*)(deexx_d + (size_t)(b * nks + k) * nbnd * nkb), nkb,
                    &one,
                    (cuDoubleComplex*)(vxpsi_d + (size_t)(b * nks + k) * nbnd * kdim), npwx));
            }
        }

        // 6. Build ACE projector Xi[b, k] = vxpsi[b, k] @ M^{-1/2} and exact fock2[b]!
        double2* mexx_d = (double2*)d_exx_mexx.ensure((size_t)B * nks * nbnd * nbnd * sizeof(double2));
        double* exx_ew_d = (double*)d_exx_ew.ensure((size_t)B * nks * nbnd * sizeof(double));
        int* exx_vm_d = (int*)d_valid_mask.ensure((size_t)B * nks * nbnd * sizeof(int));
        double* fock_d = (double*)d_exx_fock.ensure((size_t)B * sizeof(double));
        CUDA_CHECK_VOID(cudaMemset(fock_d, 0, (size_t)B * sizeof(double)));

        CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
            cublas, CUBLAS_OP_C, CUBLAS_OP_N, nbnd, nbnd, kdim,
            &one, (const cuDoubleComplex*)evc_d, kdim, (long long)nbnd * kdim,
            (const cuDoubleComplex*)vxpsi_d, kdim, (long long)nbnd * kdim,
            &zero, (cuDoubleComplex*)mexx_d, nbnd, (long long)nbnd * nbnd, B * nks));

        k_batched_ace_prepare_m<<<(int)(((long long)B * nks * nbnd * nbnd + 255) / 256), 256>>>(
            B, nks, nbnd, bmask_d, wg_d, mexx_d, fock_d);
        batched_zheev(B * nks, nbnd, mexx_d, exx_ew_d);
        k_batched_gram_invsqrt<<<(int)(((long long)B * nks * nbnd * nbnd + 255) / 256), 256>>>(
            B * nks, nbnd, exx_ew_d, mexx_d, exx_vm_d);

        // Compute Xi for ONLY build_mask_h[b] == 1 slots!
        for (int b : b_list) {
            CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
                cublas, CUBLAS_OP_N, CUBLAS_OP_N, kdim, nbnd, nbnd,
                &one, (const cuDoubleComplex*)(vxpsi_d + (size_t)b * nks * nbnd * kdim), kdim, (long long)nbnd * kdim,
                (const cuDoubleComplex*)(mexx_d + (size_t)b * nks * nbnd * nbnd), nbnd, (long long)nbnd * nbnd,
                &zero, (cuDoubleComplex*)(ace_xi_d + (size_t)b * nks * nbnd * kdim), kdim, (long long)nbnd * kdim, nks));
        }

        std::vector<double> fock_tmp(B, 0.0);
        CUDA_CHECK_VOID(cudaMemcpy(fock_tmp.data(), fock_d, (size_t)B * sizeof(double), cudaMemcpyDeviceToHost));
        for (int b : b_list) fock2_out[b] = fock_tmp[b];
    }

    // Core Batched-B In-Flight SCF Runner!
    // Move systems onto a common FFT box (nr1, nr2, nr3, nr1s, nr2s, nr3s). The local potential, core
    // charge and starting density are band-limited to the G-sphere, so this Fourier interpolation is
    // exact: the result is the state pw.x builds when given these nr* in its input.
    int regrid_systems(std::vector<HostSystemState>& systems, const int* box) {
        CUDA_CHECK(cudaSetDevice(gpu_id));
        for (auto& s : systems) {
            const int old_box[6] = {s.nr1, s.nr2, s.nr3, s.nr1s, s.nr2s, s.nr3s};
            if (std::equal(box, box + 6, old_box)) continue;
            for (int i = 0; i < 6; ++i) {
                if (s.is_hybrid || box[i] < old_box[i]) {
                    fprintf(stderr, "[vyv_batch] Cannot move system to FFT box axis %d: %d -> %d (hybrid=%d)\n",
                            i, old_box[i], box[i], s.is_hybrid);
                    return -4;
                }
            }
            const int nnr_old = s.nnr, n_f = 2 + s.nspin;
            const std::vector<int32_t> idx_old = s.g_idx3d;
            s.nr1 = s.nr1x = box[0]; s.nr2 = s.nr2x = box[1]; s.nr3 = s.nr3x = box[2];
            s.nr1s = s.nr1xs = box[3]; s.nr2s = s.nr2xs = box[4]; s.nr3s = s.nr3xs = box[5];
            s.nnr = box[0] * box[1] * box[2];
            s.nnr_s = box[3] * box[4] * box[5];
            build_grid_maps(s);
            s.vrs.clear();
            if (s.nnr == nnr_old && s.g_idx3d == idx_old) continue;

            std::vector<double2> host((size_t)n_f * std::max(nnr_old, s.nnr));
            for (int ir = 0; ir < nnr_old; ++ir) {
                host[ir] = make_double2(s.vltot[ir], 0.0);
                host[(size_t)nnr_old + ir] = make_double2(s.rho_core[ir], 0.0);
            }
            for (size_t i = 0; i < s.rho_r.size(); ++i) host[2 * (size_t)nnr_old + i] = make_double2(s.rho_r[i], 0.0);

            auto* src_d = (cufftDoubleComplex*)d_fft_buf.ensure((size_t)n_f * nnr_old * sizeof(double2));
            auto* dst_d = (cufftDoubleComplex*)d_vh_fft.ensure((size_t)n_f * s.nnr * sizeof(double2));
            int* idx_d = (int*)d_g_idx3d.ensure((size_t)2 * s.ngm * sizeof(int));
            CUDA_CHECK(cudaMemcpy(src_d, host.data(), (size_t)n_f * nnr_old * sizeof(double2), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(idx_d, idx_old.data(), (size_t)s.ngm * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(idx_d + s.ngm, s.g_idx3d.data(), (size_t)s.ngm * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(dst_d, 0, (size_t)n_f * s.nnr * sizeof(double2)));
            CUFFT_CHECK_VOID(cufftExecZ2Z(get_plan3d(old_box[0], old_box[1], old_box[2], n_f), src_d, src_d, CUFFT_FORWARD));
            k_regrid_sphere<<<(int)(((long long)n_f * s.ngm + 255) / 256), 256>>>(
                n_f, s.ngm, nnr_old, s.nnr, idx_d, idx_d + s.ngm, src_d, dst_d);
            CUFFT_CHECK_VOID(cufftExecZ2Z(get_plan3d(box[0], box[1], box[2], n_f), dst_d, dst_d, CUFFT_INVERSE));
            CUDA_CHECK(cudaMemcpy(host.data(), dst_d, (size_t)n_f * s.nnr * sizeof(double2), cudaMemcpyDeviceToHost));

            s.vltot.resize(s.nnr);
            s.rho_core.resize(s.nnr);
            s.rho_r.resize((size_t)s.nspin * s.nnr);
            for (int ir = 0; ir < s.nnr; ++ir) {
                s.vltot[ir] = host[ir].x;
                s.rho_core[ir] = host[(size_t)s.nnr + ir].x;
            }
            for (size_t i = 0; i < s.rho_r.size(); ++i) s.rho_r[i] = host[2 * (size_t)s.nnr + i].x;
        }
        return 0;
    }

    // Runs N_total systems through B active GPU tensor slots with zero-barrier hot-swapping!
    int run_inflight_batch(
        int N_total, int B_req, int max_scf_iter,
        std::vector<HostSystemState>& systems,
        bool shared_template_mode,
        std::vector<ResultRecord>& results,
        const HostSystemState* tmpl_evc_ref = nullptr,
        bool want_forces = false
    ) {
        if (N_total <= 0) return 0;
        CUDA_CHECK(cudaSetDevice(gpu_id));
        results.assign(N_total, ResultRecord{});

        // Perturbed systems leave their per-shell tables and symmetry operations on the template
        auto tables_of = [&](const HostSystemState& s) { return s.igtongl.empty() ? tmpl_evc_ref : &s; };
        if (systems[0].okvan && systems[0].noncolin && (systems[0].lspinorb || systems[0].is_hybrid)) {
            fprintf(stderr, "[vyv_batch] Ultrasoft noncollinear runs with spin-orbit or a hybrid functional are not implemented\n");
            return -4;
        }
        if (want_forces) {
            if (systems[0].okvan && (systems[0].noncolin || systems[0].is_hybrid)) {
                fprintf(stderr, "[vyv_batch] Forces are not implemented for ultrasoft noncollinear or hybrid runs\n");
                return -4;
            }
            for (const auto& s : systems) {
                if (tables_of(s)->rhoat_at.empty()) {
                    fprintf(stderr, "[vyv_batch] Forces need a VYV4 state file (re-export with the current pw.x)\n");
                    return -5;
                }
            }
        }

        // Systems may differ in lattice, G-sphere and k-count: pad them to common tensor strides
        const PadDims pad = pad_dims(systems);
        const bool hetero = pad.hetero;
        if (hetero) {
            if (systems[0].is_hybrid) {
                fprintf(stderr, "[vyv_batch] Hybrid EXX requires one shared lattice per batch\n");
                return -3;
            }
            shared_template_mode = false;
            parallel_for(N_total, [&](int i) { pad_system(systems[i], pad); });
        }

        // Dimensions (shared FFT box across bucket)
        const auto& ref = systems[0];
        const int nr1 = ref.nr1, nr2 = ref.nr2, nr3 = ref.nr3, nnr = ref.nnr;
        const int nr1s = ref.nr1s, nr2s = ref.nr2s, nr3s = ref.nr3s, nnr_s = ref.nnr_s;
        const int ngm = pad.ngm, ngms = pad.ngms, gstart = ref.gstart;
        const int nat = ref.nat, nsp = ref.nsp, nspin = ref.nspin, npol = ref.npol;
        const int domag = ref.domag, noncolin = ref.noncolin, lspinorb = ref.lspinorb;
        const int okvan = ref.okvan, doublegrid = ref.doublegrid;
        const int nh_tri = okvan ? ref.nh_tri : 1;
        const int nks = pad.nks, npwx = pad.npwx, nbnd = ref.nbnd, nkb = ref.nkb, nhm = ref.nhm;
        const int kdim = npol * npwx;
        const int is_hybrid = ref.is_hybrid;
        const int has_gga = (ref.igcx == 3 || ref.igcx == 10 || ref.igcx == 12 || ref.igcx == 8 || ref.igcc == 4 || ref.igcc == 8) ? 1 : 0;
        const int is_pbesol = (ref.igcx == 10 || ref.igcc == 8) ? 1 : 0;
        const int max_hist = std::max(1, std::min(8, ref.nmix));

        // Check max nsym across systems
        int max_nsym = 1;
        for (int i = 0; i < N_total; ++i) max_nsym = std::max(max_nsym, systems[i].nsym);

        int B = std::max(1, std::min(B_req, N_total));

        // Grid arrays (g, gg, g_idx3d, g_idx3d_s, qgm0): one shared copy when all lattices match,
        // else one copy per slot (filled by load_slot) addressed through these strides
        const int g_slots = hetero ? B : 1;
        const int gst = hetero ? ngm : 0;
        const int gst_s = hetero ? ngms : 0;
        const long long qst = hetero ? (long long)nsp * nh_tri * ngm : 0;
        double* g_d = (double*)d_g.ensure((size_t)g_slots * ngm * 3 * sizeof(double));
        double* gg_d = (double*)d_gg.ensure((size_t)g_slots * ngm * sizeof(double));
        int* g_idx3d_d = (int*)d_g_idx3d.ensure((size_t)g_slots * ngm * sizeof(int));
        int* g_idx3d_s_d = (int*)d_g_idx3d_s.ensure((size_t)g_slots * ngms * sizeof(int));
        int* ityp_d = (int*)d_ityp.ensure((size_t)nat * sizeof(int));
        int* nh_d = (int*)d_nh.ensure((size_t)nsp * sizeof(int));
        int* ofs_d = (int*)d_ofs.ensure((size_t)nat * sizeof(int));
        CUDA_CHECK(cudaMemcpy(ityp_d, ref.ityp.data(), (size_t)nat * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(nh_d, ref.nh.data(), (size_t)nsp * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ofs_d, ref.ofsbeta.data(), (size_t)nat * sizeof(int), cudaMemcpyHostToDevice));

        // Optional USPP static species tables
        int* tvanp_d = nullptr;
        double* dvan_d = nullptr;
        double* qq_nt_d = nullptr;
        double2* qq_so_d = nullptr;
        double2* qgm0_d = nullptr;
        double* becsum_d = nullptr;
        int* indv_d = nullptr;
        int* nhtol_d = nullptr;
        int* nhtolm_d = nullptr;
        int* lpx_d = nullptr;
        int* lpl_d = nullptr;
        double* ap_d = nullptr;
        double* tab_qrad_d = nullptr;
        if (okvan) {
            tvanp_d = (int*)d_tvanp.ensure((size_t)nsp * sizeof(int));
            dvan_d = (double*)d_dvan.ensure((size_t)nsp * nhm * nhm * sizeof(double));
            qq_nt_d = (double*)d_qq_nt.ensure((size_t)nsp * nhm * nhm * sizeof(double));
            qgm0_d = (double2*)d_qgm0.ensure((size_t)g_slots * nsp * nh_tri * ngm * sizeof(double2));
            becsum_d = (double*)d_becsum.ensure((size_t)B * nspin * nat * nh_tri * sizeof(double));
            CUDA_CHECK(cudaMemcpy(tvanp_d, ref.tvanp.data(), (size_t)nsp * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dvan_d, ref.dvan.data(), (size_t)nsp * nhm * nhm * sizeof(double), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(qq_nt_d, ref.qq_nt.data(), (size_t)nsp * nhm * nhm * sizeof(double), cudaMemcpyHostToDevice));
            if (lspinorb && !ref.qq_so.empty()) {
                qq_so_d = (double2*)d_qq_so.ensure((size_t)nsp * 4 * nhm * nhm * sizeof(double2));
                CUDA_CHECK(cudaMemcpy(qq_so_d, ref.qq_so.data(), (size_t)nsp * 4 * nhm * nhm * sizeof(double2), cudaMemcpyHostToDevice));
            }
            if (is_hybrid) {
                indv_d = (int*)d_indv.ensure(ref.indv.size() * sizeof(int));
                nhtol_d = (int*)d_nhtol.ensure(ref.nhtol.size() * sizeof(int));
                nhtolm_d = (int*)d_nhtolm.ensure(ref.nhtolm.size() * sizeof(int));
                lpx_d = (int*)d_lpx.ensure(ref.lpx.size() * sizeof(int));
                lpl_d = (int*)d_lpl.ensure(ref.lpl.size() * sizeof(int));
                ap_d = (double*)d_ap.ensure(ref.ap.size() * sizeof(double));
                tab_qrad_d = (double*)d_tab_qrad.ensure(ref.tab_qrad.size() * sizeof(double));
                CUDA_CHECK(cudaMemcpy(indv_d, ref.indv.data(), ref.indv.size() * sizeof(int), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(nhtol_d, ref.nhtol.data(), ref.nhtol.size() * sizeof(int), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(nhtolm_d, ref.nhtolm.data(), ref.nhtolm.size() * sizeof(int), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(lpx_d, ref.lpx.data(), ref.lpx.size() * sizeof(int), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(lpl_d, ref.lpl.data(), ref.lpl.size() * sizeof(int), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(ap_d, ref.ap.data(), ref.ap.size() * sizeof(double), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(tab_qrad_d, ref.tab_qrad.data(), ref.tab_qrad.size() * sizeof(double), cudaMemcpyHostToDevice));
            }
        }

        auto load_g_tables = [&](int slot, const HostSystemState& s) {
            CUDA_CHECK_VOID(cudaMemcpy(g_d + (size_t)slot * ngm * 3, s.g.data(),
                                       (size_t)ngm * 3 * sizeof(double), cudaMemcpyHostToDevice));
            CUDA_CHECK_VOID(cudaMemcpy(gg_d + (size_t)slot * ngm, s.gg.data(),
                                       (size_t)ngm * sizeof(double), cudaMemcpyHostToDevice));
            CUDA_CHECK_VOID(cudaMemcpy(g_idx3d_d + (size_t)slot * ngm, s.g_idx3d.data(),
                                       (size_t)ngm * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK_VOID(cudaMemcpy(g_idx3d_s_d + (size_t)slot * ngms, s.g_idx3d_s.data(),
                                       (size_t)ngms * sizeof(int), cudaMemcpyHostToDevice));
            if (okvan) {
                CUDA_CHECK_VOID(cudaMemcpy(qgm0_d + (size_t)slot * nsp * nh_tri * ngm, s.qgm0.data(),
                                           (size_t)nsp * nh_tri * ngm * sizeof(double2), cudaMemcpyHostToDevice));
            }
        };
        if (!hetero) load_g_tables(0, ref);

        // Optional Hybrid EXX static tables & ACE projector buffer
        double* xkq_d = nullptr;
        int* index_xk_d = nullptr;
        int* index_sym_d = nullptr;
        int* rir_d = nullptr;
        double2* d_spin_d = nullptr;
        int* irt_d = nullptr;
        double* w_d1_d = nullptr;
        double* w_d2_d = nullptr;
        double* w_d3_d = nullptr;
        int* exx_started_d = nullptr;
        double2* ace_xi_d = nullptr;
        if (is_hybrid) {
            xkq_d = (double*)d_xkq.ensure(ref.xkq.size() * sizeof(double));
            index_xk_d = (int*)d_index_xk.ensure(ref.index_xk.size() * sizeof(int));
            index_sym_d = (int*)d_index_sym.ensure(ref.index_sym.size() * sizeof(int));
            rir_d = (int*)d_rir.ensure(ref.rir.size() * sizeof(int));
            CUDA_CHECK(cudaMemcpy(xkq_d, ref.xkq.data(), ref.xkq.size() * sizeof(double), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(index_xk_d, ref.index_xk.data(), ref.index_xk.size() * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(index_sym_d, ref.index_sym.data(), ref.index_sym.size() * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(rir_d, ref.rir.data(), ref.rir.size() * sizeof(int), cudaMemcpyHostToDevice));
            if (noncolin && !ref.d_spin.empty()) {
                d_spin_d = (double2*)d_d_spin.ensure(ref.d_spin.size() * sizeof(double2));
                CUDA_CHECK(cudaMemcpy(d_spin_d, ref.d_spin.data(), ref.d_spin.size() * sizeof(double2), cudaMemcpyHostToDevice));
            }
            if (okvan && !ref.irt.empty()) {
                irt_d = (int*)d_irt.ensure(ref.irt.size() * sizeof(int));
                w_d1_d = (double*)d_wigner_d1.ensure(ref.d1.size() * sizeof(double));
                w_d2_d = (double*)d_wigner_d2.ensure(ref.d2.size() * sizeof(double));
                w_d3_d = (double*)d_wigner_d3.ensure(ref.d3.size() * sizeof(double));
                CUDA_CHECK(cudaMemcpy(irt_d, ref.irt.data(), ref.irt.size() * sizeof(int), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(w_d1_d, ref.d1.data(), ref.d1.size() * sizeof(double), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(w_d2_d, ref.d2.data(), ref.d2.size() * sizeof(double), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(w_d3_d, ref.d3.data(), ref.d3.size() * sizeof(double), cudaMemcpyHostToDevice));
            }
            exx_started_d = (int*)d_exx_started.ensure((size_t)B * sizeof(int));
            ace_xi_d = (double2*)d_ace_xi.ensure((size_t)B * nks * nbnd * kdim * sizeof(double2));
            CUDA_CHECK(cudaMemset(exx_started_d, 0, (size_t)B * sizeof(int)));
            CUDA_CHECK(cudaMemset(ace_xi_d, 0, (size_t)B * nks * nbnd * kdim * sizeof(double2)));
        }

        // K-point arrays (shared if template mode, else [B, nks, ...])
        int shared_k = shared_template_mode ? 1 : 0;
        int k_slots = shared_k ? 1 : B;
        int* igk_d = (int*)d_igk.ensure((size_t)k_slots * nks * npwx * sizeof(int));
        int* igk_idx3d_d = (int*)d_igk_idx3d.ensure((size_t)k_slots * nks * npwx * sizeof(int));
        int* igk_idx3d_p_d = is_hybrid ? (int*)d_igk_idx3d_p.ensure((size_t)k_slots * nks * npwx * sizeof(int)) : igk_idx3d_d;
        double* g2kin_d = (double*)d_g2kin.ensure((size_t)k_slots * nks * npwx * sizeof(double));
        double* xk_d = (double*)d_xk.ensure((size_t)k_slots * nks * 3 * sizeof(double));
        double2* vkb_sp_d = (nkb > 0) ? (double2*)d_vkb_sp.ensure((size_t)k_slots * nks * nsp * nhm * npwx * sizeof(double2)) : nullptr;
        if (shared_k) {
            CUDA_CHECK(cudaMemcpy(igk_d, ref.igk_k.data(), (size_t)nks * npwx * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(igk_idx3d_d, ref.igk_idx3d.data(), (size_t)nks * npwx * sizeof(int), cudaMemcpyHostToDevice));
            if (is_hybrid) {
                CUDA_CHECK(cudaMemcpy(igk_idx3d_p_d, ref.igk_idx3d_p.data(), (size_t)nks * npwx * sizeof(int), cudaMemcpyHostToDevice));
            }
            CUDA_CHECK(cudaMemcpy(g2kin_d, ref.g2kin.data(), (size_t)nks * npwx * sizeof(double), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(xk_d, ref.xk.data(), (size_t)nks * 3 * sizeof(double), cudaMemcpyHostToDevice));
            if (nkb > 0) {
                CUDA_CHECK(cudaMemcpy(vkb_sp_d, ref.vkb_sp.data(), (size_t)nks * nsp * nhm * npwx * sizeof(double2), cudaMemcpyHostToDevice));
            }
        }

        // Batched [B, ...] GPU state tensors!
        double2* evc_d = (double2*)d_evc.ensure((size_t)B * nks * nbnd * kdim * sizeof(double2));
        double* vltot_d = (double*)d_vltot.ensure((size_t)B * nnr * sizeof(double));
        double* rho_core_d = (double*)d_rho_core.ensure((size_t)B * nnr * sizeof(double));
        double2* rhog_core_d = (double2*)d_rhog_core.ensure((size_t)B * ngm * sizeof(double2));
        double* rho_in_r_d = (double*)d_rho_in_r.ensure((size_t)B * nspin * nnr * sizeof(double));
        double2* rho_in_g_d = (double2*)d_rho_in_g.ensure((size_t)B * nspin * ngm * sizeof(double2));
        double* rho_out_r_d = (double*)d_rho_out_r.ensure((size_t)B * nspin * nnr * sizeof(double));
        double* rho_out_rs_d = doublegrid ? (double*)d_rho_out_rs.ensure((size_t)B * nspin * nnr_s * sizeof(double)) : rho_out_r_d;
        double2* rho_out_g_d = (double2*)d_rho_out_g.ensure((size_t)B * nspin * ngm * sizeof(double2));
        double2* rho_sym_g_d = (double2*)d_rho_sym_g.ensure((size_t)B * nspin * ngm * sizeof(double2));
        double* vhxc_in_d = (double*)d_vhxc_in.ensure((size_t)B * nspin * nnr * sizeof(double));
        double* vhxc_out_d = (double*)d_vhxc_out.ensure((size_t)B * nspin * nnr * sizeof(double));
        double* veff_in_d = (double*)d_veff_in.ensure((size_t)B * nspin * nnr * sizeof(double));
        double* vrs_in_d = doublegrid ? (double*)d_vrs_in.ensure((size_t)B * nspin * nnr_s * sizeof(double)) : veff_in_d;
        double* tau_d = (double*)d_tau.ensure((size_t)B * nat * 3 * sizeof(double));
        double2* deeq_nc_d = noncolin ? (double2*)d_deeq_nc.ensure((size_t)B * 4 * nat * nhm * nhm * sizeof(double2)) : nullptr;
        double* deeq_d = (!noncolin || okvan) ? (double*)d_deeq.ensure((size_t)B * nspin * nat * nhm * nhm * sizeof(double)) : nullptr;

        int* ngk_d = (int*)d_ngk.ensure((size_t)B * nks * sizeof(int));
        int* isk_d = (int*)d_isk.ensure((size_t)B * nks * sizeof(int));
        double* wg_d = (double*)d_wg.ensure((size_t)B * nks * nbnd * sizeof(double));
        double* omega_d = (double*)d_omega.ensure((size_t)B * sizeof(double));
        double* tpiba_d = (double*)d_tpiba.ensure((size_t)B * sizeof(double));
        double* tpiba2_d = (double*)d_tpiba2.ensure((size_t)B * sizeof(double));
        double* ethr_d = (double*)d_ethr.ensure((size_t)B * sizeof(double));
        int* active_d = (int*)d_active.ensure((size_t)B * sizeof(int));
        int* lsign_d = (int*)d_lsign.ensure((size_t)B * sizeof(int));
        double* ux_d = (double*)d_ux.ensure((size_t)B * 3 * sizeof(double));
        int* nocc_d = (int*)d_nocc.ensure((size_t)B * sizeof(int));

        // Symmetry tables per slot
        int* nsym_d = (int*)d_sym_nsym.ensure((size_t)B * sizeof(int));
        int* sym_irot_d = (max_nsym > 1) ? (int*)d_sym_irot.ensure((size_t)B * max_nsym * ngm * sizeof(int)) : nullptr;
        double2* sym_phase_d = (max_nsym > 1) ? (double2*)d_sym_phase.ensure((size_t)B * max_nsym * ngm * sizeof(double2)) : nullptr;
        double* sym_mag_d = (max_nsym > 1) ? (double*)d_sym_mag.ensure((size_t)B * max_nsym * 9 * sizeof(double)) : nullptr;
        int* sym_trev_inv_d = (max_nsym > 1) ? (int*)d_sym_trev_inv.ensure((size_t)B * max_nsym * sizeof(int)) : nullptr;

        // Energy & Mixing tensors [B, ...]
        double* ehart_d = (double*)d_ehart.ensure((size_t)B * sizeof(double));
        double* etxc_d = (double*)d_etxc.ensure((size_t)B * sizeof(double));
        double* deband_d = (double*)d_deband.ensure((size_t)B * sizeof(double));
        double* descf_d = (double*)d_descf.ensure((size_t)B * sizeof(double));
        double* mag_out_d = (double*)d_mag_out.ensure((size_t)B * 4 * sizeof(double));

        size_t mix_stride = (size_t)nspin * ngm;
        double2* fcur_d = (double2*)d_fcur.ensure((size_t)B * mix_stride * sizeof(double2));
        double2* fprev_d = (double2*)d_fprev.ensure((size_t)B * mix_stride * sizeof(double2));
        double2* rprev_d = (double2*)d_rprev.ensure((size_t)B * mix_stride * sizeof(double2));
        double2* df_hist_d = (double2*)d_df_hist.ensure((size_t)B * max_hist * mix_stride * sizeof(double2));
        double2* dv_hist_d = (double2*)d_dv_hist.ensure((size_t)B * max_hist * mix_stride * sizeof(double2));
        double* dr2_d = (double*)d_dr2.ensure((size_t)B * sizeof(double));
        int* hist_len_d = (int*)d_hist_len.ensure((size_t)B * sizeof(int));
        int* wslot_d = (int*)d_wslot.ensure((size_t)B * sizeof(int));
        double* beta_mix_d = (double*)d_beta_mix.ensure((size_t)B * sizeof(double));
        double* bmat_d = (double*)d_bmat.ensure((size_t)B * max_hist * max_hist * sizeof(double));
        double* brhs_d = (double*)d_brhs.ensure((size_t)B * max_hist * sizeof(double));
        double* bgamma_d = (double*)d_bgamma.ensure((size_t)B * max_hist * sizeof(double));

        // Slot management (TorchSim InFlight hot-swap!)
        std::vector<int> slot_sys(B, -1);       // global system index in slot b
        std::vector<int> slot_active(B, 0);
        std::vector<int> slot_iter(B, 0);
        std::vector<int> slot_hist_len(B, 0);
        std::vector<int> slot_hist_next(B, 0);
        std::vector<double> slot_ethr(B, 1.0e-2);
        std::vector<double> slot_omega(B, ref.omega);
        std::vector<double> slot_tpiba(B, ref.tpiba);
        std::vector<double> slot_tpiba2(B, ref.tpiba2);
        std::vector<double> slot_beta(B, ref.mixing_beta);
        std::vector<int> slot_nsym(B, 1);
        std::vector<int> slot_lsign(B, 0);
        std::vector<double> slot_ux(B * 3, 0.0);
        std::vector<int> slot_nocc(B, nbnd);
        std::vector<int> slot_exx_started(B, 0);
        std::vector<int> slot_exx_iter(B, 0);
        std::vector<int> slot_tot_iter(B, 0);
        std::vector<double> slot_fock0(B, 0.0);
        std::vector<double> slot_fock2(B, 0.0);
        std::vector<std::chrono::steady_clock::time_point> slot_t0(B);

        std::vector<double> et_all_h((size_t)B * nks * nbnd, 0.0);
        std::vector<double> wg_all_h((size_t)B * nks * nbnd, 0.0);
        std::vector<double> eband_h(B, 0.0), ef_h(B, 0.0), demet_h(B, 0.0);
        std::vector<double> ehart_h(B, 0.0), etxc_h(B, 0.0), deband_h(B, 0.0), descf_h(B, 0.0);
        std::vector<double> dr2_h(B, 0.0), mag_h(B * 4, 0.0);

        // Optional GPU-resident template evc for zero-copy D2D hot-swap!
        double2* tmpl_evc_d = nullptr;
        if (tmpl_evc_ref != nullptr && !tmpl_evc_ref->evc.empty()) {
            tmpl_evc_d = (double2*)d_tmpl_evc.ensure((size_t)nks * nbnd * kdim * sizeof(double2));
            CUDA_CHECK(cudaMemcpy(tmpl_evc_d, tmpl_evc_ref->evc.data(),
                                  (size_t)nks * nbnd * kdim * sizeof(double2), cudaMemcpyHostToDevice));
        }

        auto load_slot = [&](int b, int sys_idx) {
            const auto& s = systems[sys_idx];
            slot_sys[b] = sys_idx;
            slot_active[b] = 1;
            slot_iter[b] = 0;
            slot_tot_iter[b] = 0;
            slot_exx_started[b] = 0;
            slot_exx_iter[b] = 0;
            slot_fock0[b] = 0.0;
            slot_fock2[b] = 0.0;
            slot_hist_len[b] = 0;
            slot_hist_next[b] = 0;
            slot_ethr[b] = std::min(1.0e-2, std::max(1.0e-4, 1.0e4 * s.conv_thr));
            slot_omega[b] = s.omega;
            slot_tpiba[b] = s.tpiba;
            slot_tpiba2[b] = s.tpiba2;
            slot_beta[b] = s.mixing_beta;
            slot_nsym[b] = s.nsym;
            slot_lsign[b] = s.lsign;
            slot_ux[3 * b + 0] = s.ux[0];
            slot_ux[3 * b + 1] = s.ux[1];
            slot_ux[3 * b + 2] = s.ux[2];
            double occ_per = (s.nspin == 1) ? 2.0 : 1.0;
            slot_nocc[b] = is_hybrid ? nbnd : std::min(nbnd, (int)ceil(s.nelec / occ_per) + 2);
            slot_t0[b] = std::chrono::steady_clock::now();
            // Weights of padded k-points must stay zero (the previous occupant may have had more)
            std::fill_n(wg_all_h.begin() + (size_t)b * nks * nbnd, (size_t)nks * nbnd, 0.0);
            if (hetero) load_g_tables(b, s);

            if (tmpl_evc_d != nullptr && s.evc.empty()) {
                CUDA_CHECK_VOID(cudaMemcpy(evc_d + (size_t)b * nks * nbnd * kdim, tmpl_evc_d,
                                           (size_t)nks * nbnd * kdim * sizeof(double2), cudaMemcpyDeviceToDevice));
            } else {
                CUDA_CHECK_VOID(cudaMemcpy(evc_d + (size_t)b * nks * nbnd * kdim, s.evc.data(),
                                           (size_t)nks * nbnd * kdim * sizeof(double2), cudaMemcpyHostToDevice));
            }
            CUDA_CHECK_VOID(cudaMemcpy(vltot_d + (size_t)b * nnr, s.vltot.data(),
                                       (size_t)nnr * sizeof(double), cudaMemcpyHostToDevice));
            CUDA_CHECK_VOID(cudaMemcpy(rho_core_d + (size_t)b * nnr, s.rho_core.data(),
                                       (size_t)nnr * sizeof(double), cudaMemcpyHostToDevice));
            CUDA_CHECK_VOID(cudaMemcpy(rhog_core_d + (size_t)b * ngm, s.rhog_core.data(),
                                       (size_t)ngm * sizeof(double2), cudaMemcpyHostToDevice));
            CUDA_CHECK_VOID(cudaMemcpy(rho_in_r_d + (size_t)b * nspin * nnr, s.rho_r.data(),
                                       (size_t)nspin * nnr * sizeof(double), cudaMemcpyHostToDevice));
            CUDA_CHECK_VOID(cudaMemcpy(rho_in_g_d + (size_t)b * nspin * ngm, s.rho_g.data(),
                                       (size_t)nspin * ngm * sizeof(double2), cudaMemcpyHostToDevice));
            CUDA_CHECK_VOID(cudaMemcpy(tau_d + (size_t)b * nat * 3, s.tau.data(),
                                       (size_t)nat * 3 * sizeof(double), cudaMemcpyHostToDevice));
            CUDA_CHECK_VOID(cudaMemcpy(ngk_d + (size_t)b * nks, s.ngk.data(),
                                       (size_t)nks * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK_VOID(cudaMemcpy(isk_d + (size_t)b * nks, s.isk.data(),
                                       (size_t)nks * sizeof(int), cudaMemcpyHostToDevice));
            if (noncolin) {
                CUDA_CHECK_VOID(cudaMemcpy(deeq_nc_d + (size_t)b * 4 * nat * nhm * nhm, s.deeq_nc.data(),
                                           (size_t)4 * nat * nhm * nhm * sizeof(double2), cudaMemcpyHostToDevice));
            } else {
                CUDA_CHECK_VOID(cudaMemcpy(deeq_d + (size_t)b * nspin * nat * nhm * nhm, s.deeq.data(),
                                           (size_t)nspin * nat * nhm * nhm * sizeof(double), cudaMemcpyHostToDevice));
            }
            if (!shared_k) {
                CUDA_CHECK_VOID(cudaMemcpy(igk_d + (size_t)b * nks * npwx, s.igk_k.data(),
                                           (size_t)nks * npwx * sizeof(int), cudaMemcpyHostToDevice));
                CUDA_CHECK_VOID(cudaMemcpy(igk_idx3d_d + (size_t)b * nks * npwx, s.igk_idx3d.data(),
                                           (size_t)nks * npwx * sizeof(int), cudaMemcpyHostToDevice));
                if (is_hybrid) {
                    CUDA_CHECK_VOID(cudaMemcpy(igk_idx3d_p_d + (size_t)b * nks * npwx, s.igk_idx3d_p.data(),
                                               (size_t)nks * npwx * sizeof(int), cudaMemcpyHostToDevice));
                }
                CUDA_CHECK_VOID(cudaMemcpy(g2kin_d + (size_t)b * nks * npwx, s.g2kin.data(),
                                           (size_t)nks * npwx * sizeof(double), cudaMemcpyHostToDevice));
                CUDA_CHECK_VOID(cudaMemcpy(xk_d + (size_t)b * nks * 3, s.xk.data(),
                                           (size_t)nks * 3 * sizeof(double), cudaMemcpyHostToDevice));
                if (nkb > 0) {
                    CUDA_CHECK_VOID(cudaMemcpy(vkb_sp_d + (size_t)b * nks * nsp * nhm * npwx, s.vkb_sp.data(),
                                               (size_t)nks * nsp * nhm * npwx * sizeof(double2), cudaMemcpyHostToDevice));
                }
            }
            if (max_nsym > 1 && s.nsym > 1) {
                CUDA_CHECK_VOID(cudaMemcpy(sym_irot_d + (size_t)b * max_nsym * ngm, s.sym_irot_g.data(),
                                           (size_t)s.nsym * ngm * sizeof(int), cudaMemcpyHostToDevice));
                CUDA_CHECK_VOID(cudaMemcpy(sym_phase_d + (size_t)b * max_nsym * ngm, s.sym_phase.data(),
                                           (size_t)s.nsym * ngm * sizeof(double2), cudaMemcpyHostToDevice));
                CUDA_CHECK_VOID(cudaMemcpy(sym_mag_d + (size_t)b * max_nsym * 9, s.sym_mag_mat.data(),
                                           (size_t)s.nsym * 9 * sizeof(double), cudaMemcpyHostToDevice));
                std::vector<int> trev_inv(s.nsym, 0);
                for (int ns = 0; ns < s.nsym; ++ns) trev_inv[ns] = s.sym_trev[s.sym_invs[ns]];
                CUDA_CHECK_VOID(cudaMemcpy(sym_trev_inv_d + (size_t)b * max_nsym, trev_inv.data(),
                                           (size_t)s.nsym * sizeof(int), cudaMemcpyHostToDevice));
            }
        };

        int next_sys = 0;
        for (int b = 0; b < B && next_sys < N_total; ++b) {
            load_slot(b, next_sys++);
        }

        auto sync_slot_meta = [&]() {
            CUDA_CHECK_VOID(cudaMemcpy(active_d, slot_active.data(), (size_t)B * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK_VOID(cudaMemcpy(omega_d, slot_omega.data(), (size_t)B * sizeof(double), cudaMemcpyHostToDevice));
            CUDA_CHECK_VOID(cudaMemcpy(tpiba_d, slot_tpiba.data(), (size_t)B * sizeof(double), cudaMemcpyHostToDevice));
            CUDA_CHECK_VOID(cudaMemcpy(tpiba2_d, slot_tpiba2.data(), (size_t)B * sizeof(double), cudaMemcpyHostToDevice));
            CUDA_CHECK_VOID(cudaMemcpy(ethr_d, slot_ethr.data(), (size_t)B * sizeof(double), cudaMemcpyHostToDevice));
            CUDA_CHECK_VOID(cudaMemcpy(beta_mix_d, slot_beta.data(), (size_t)B * sizeof(double), cudaMemcpyHostToDevice));
            CUDA_CHECK_VOID(cudaMemcpy(nsym_d, slot_nsym.data(), (size_t)B * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK_VOID(cudaMemcpy(lsign_d, slot_lsign.data(), (size_t)B * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK_VOID(cudaMemcpy(ux_d, slot_ux.data(), (size_t)B * 3 * sizeof(double), cudaMemcpyHostToDevice));
            CUDA_CHECK_VOID(cudaMemcpy(nocc_d, slot_nocc.data(), (size_t)B * sizeof(int), cudaMemcpyHostToDevice));
            if (is_hybrid) {
                CUDA_CHECK_VOID(cudaMemcpy(exx_started_d, slot_exx_started.data(), (size_t)B * sizeof(int), cudaMemcpyHostToDevice));
            }
        };

        // Initial batched v_of_rho on rho_in -> vhxc_in, veff_in (+ smooth vrs_in & USPP deeq!)
        sync_slot_meta();
        batched_v_of_rho(
            B, nr1, nr2, nr3, nnr, ngm, gstart, nspin, domag, has_gga, is_pbesol,
            active_d, lsign_d, ux_d, omega_d, tpiba_d, tpiba2_d, g_d, gg_d, g_idx3d_d,
            rho_core_d, rhog_core_d, rho_in_r_d, rho_in_g_d, vhxc_in_d, ehart_d, etxc_d,
            ref.iexch, ref.icorr, ref.igcx, ref.exx_fraction, ref.erfc_scrlen, exx_started_d, gst);
        k_batched_set_veff<<<(int)(((long long)B * nnr + 255) / 256), 256>>>(
            B, nnr, nspin, active_d, vltot_d, vhxc_in_d, veff_in_d);
        batched_update_vrs_and_deeq(
            B, nr1, nr2, nr3, nnr, nr1s, nr2s, nr3s, nnr_s, ngm, ngms,
            nspin, nat, nhm, nh_tri, doublegrid, okvan,
            active_d, omega_d, g_d, g_idx3d_d, g_idx3d_s_d, tau_d,
            ityp_d, tvanp_d, nh_d, dvan_d, qgm0_d, veff_in_d, vrs_in_d, deeq_d, gst, gst_s, qst,
            noncolin ? deeq_nc_d : nullptr, domag);

        if (getenv("VYV_DEBUG") && !ref.vrs.empty()) {
            std::vector<double> veff_chk((size_t)nspin * nnr);
            CUDA_CHECK(cudaMemcpy(veff_chk.data(), veff_in_d, veff_chk.size() * sizeof(double), cudaMemcpyDeviceToHost));
            double max_diff[4] = {0, 0, 0, 0};
            for (int is = 0; is < nspin; ++is) {
                for (int ir = 0; ir < nnr; ++ir) {
                    double d = fabs(veff_chk[(size_t)is * nnr + ir] - ref.vrs[(size_t)is * nnr + ir]);
                    if (d > max_diff[is]) max_diff[is] = d;
                }
            }
            double e0_h = 0, e0_xc = 0;
            CUDA_CHECK(cudaMemcpy(&e0_h, ehart_d, sizeof(double), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&e0_xc, etxc_d, sizeof(double), cudaMemcpyDeviceToHost));
            fprintf(stderr, "[DEBUG iter0] max|veff-vrs_qe| = (%.3e, %.3e, %.3e, %.3e) eh0=%.8f exc0=%.8f\n",
                    max_diff[0], max_diff[1], max_diff[2], max_diff[3], e0_h, e0_xc);
        }

        // Compute optimal Davidson chunk size C_max fitting comfortably within ~8 GiB scratch
        size_t per_c_bytes = (size_t)kdim * (6ULL * nbnd) * sizeof(double2)
                           + (size_t)npwx * std::max(1, nkb) * sizeof(double2)
                           + (size_t)(2 * nbnd) * (2 * nbnd) * 4ULL * sizeof(double2);
        int C_max = std::max(1, (int)((8ULL * 1024ULL * 1024ULL * 1024ULL) / std::max(per_c_bytes, (size_t)1)));
        C_max = std::min(C_max, B * nks);
        C_max = std::min(C_max, 2048);

        ForceView fview;
        fview.nr1 = nr1; fview.nr2 = nr2; fview.nr3 = nr3; fview.nnr = nnr; fview.ngm = ngm; fview.gstart = gstart;
        fview.nat = nat; fview.nsp = nsp; fview.nspin = nspin; fview.npol = npol; fview.noncolin = noncolin;
        fview.lspinorb = lspinorb; fview.okvan = okvan; fview.nks = nks; fview.npwx = npwx; fview.nbnd = nbnd;
        fview.nkb = nkb; fview.nhm = nhm; fview.nh_tri = nh_tri; fview.shared_k = shared_k; fview.hetero = hetero;
        fview.gst = gst; fview.qst = qst;
        fview.g = g_d; fview.gg = gg_d; fview.tau = tau_d; fview.omega = omega_d; fview.tpiba = tpiba_d;
        fview.tpiba2 = tpiba2_d; fview.xk = xk_d; fview.wg = wg_d;
        fview.g_idx3d = g_idx3d_d; fview.ityp = ityp_d; fview.nh = nh_d; fview.ofs = ofs_d; fview.tvanp = tvanp_d;
        fview.ngk = ngk_d; fview.isk = isk_d; fview.igk = igk_d;
        fview.vhxc_out = vhxc_out_d; fview.vhxc_in = vhxc_in_d; fview.vltot = vltot_d; fview.deeq = deeq_d;
        fview.dvan = dvan_d; fview.qq_nt = qq_nt_d; fview.becsum = becsum_d;
        fview.rho_out_g = rho_out_g_d; fview.vkb_sp = vkb_sp_d; fview.deeq_nc = deeq_nc_d; fview.qq_so = qq_so_d;
        fview.qgm0 = qgm0_d; fview.evc = evc_d;

        int n_finished = 0;
        const cuDoubleComplex one = make_cuDoubleComplex(1.0, 0.0);
        const cuDoubleComplex mone = make_cuDoubleComplex(-1.0, 0.0);
        const cuDoubleComplex zero = make_cuDoubleComplex(0.0, 0.0);

        // ====================================================================
        // MAIN BATCHED-B IN-FLIGHT SCF LOOP
        // ====================================================================
        while (n_finished < N_total) {
            // Collect all active (b, k) pairs across currently running slots!
            std::vector<int> all_cb, all_ck;
            all_cb.reserve((size_t)B * nks);
            all_ck.reserve((size_t)B * nks);
            for (int b = 0; b < B; ++b) {
                if (!slot_active[b]) continue;
                for (int k = 0; k < systems[slot_sys[b]].nks; ++k) {
                    all_cb.push_back(b);
                    all_ck.push_back(k);
                }
            }
            int M_total = (int)all_cb.size();
            if (M_total == 0) break;

            sync_slot_meta();

            // ----------------------------------------------------------------
            // STEP A: Batched Davidson Eigensolver across ALL active (b, k)
            // ----------------------------------------------------------------
            for (int c0 = 0; c0 < M_total; c0 += C_max) {
                int C = std::min(C_max, M_total - c0);
                int* chunk_b_d = (int*)d_chunk_b.ensure((size_t)C * sizeof(int));
                int* chunk_k_d = (int*)d_chunk_k.ensure((size_t)C * sizeof(int));
                CUDA_CHECK(cudaMemcpy(chunk_b_d, all_cb.data() + c0, (size_t)C * sizeof(int), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(chunk_k_d, all_ck.data() + c0, (size_t)C * sizeof(int), cudaMemcpyHostToDevice));

                int nvecx = 2 * nbnd;
                double2* psi_d = (double2*)d_psi.ensure((size_t)C * nvecx * kdim * sizeof(double2));
                double2* hpsi_d = (double2*)d_hpsi.ensure((size_t)C * nvecx * kdim * sizeof(double2));
                double2* spsi_d = okvan ? (double2*)d_spsi.ensure((size_t)C * nvecx * kdim * sizeof(double2)) : nullptr;
                double2* xi_c_d = is_hybrid ? (double2*)d_ace_xi_c.ensure((size_t)C * nbnd * kdim * sizeof(double2)) : nullptr;
                double2* w_dir_d = (double2*)d_w_dir.ensure((size_t)C * nbnd * kdim * sizeof(double2));
                double2* sw_dir_d = okvan ? (double2*)d_sw_dir.ensure((size_t)C * nbnd * kdim * sizeof(double2)) : nullptr;
                double2* vkb_c_d = (nkb > 0) ? (double2*)d_vkb_c.ensure((size_t)C * nkb * npwx * sizeof(double2)) : nullptr;
                double* hdiag_d = (double*)d_hdiag_c.ensure((size_t)C * kdim * sizeof(double));
                double* sdiag_d = okvan ? (double*)d_sdiag_c.ensure((size_t)C * kdim * sizeof(double)) : nullptr;
                double2* hc_d = (double2*)d_hc.ensure((size_t)C * nvecx * nvecx * sizeof(double2));
                double2* gram_d = (double2*)d_gram.ensure((size_t)C * nbnd * nbnd * sizeof(double2));
                double* ew_d = (double*)d_ew.ensure((size_t)C * nvecx * sizeof(double));
                int* conv_d = (int*)d_conv_flag.ensure((size_t)C * nbnd * sizeof(int));
                int* valid_d = (int*)d_valid_mask.ensure((size_t)C * nbnd * sizeof(int));
                int* unconv_d = (int*)d_tot_unconv.ensure(sizeof(int));

                // Build VKB[C] from compact vkb_sp + tau[b]
                if (nkb > 0) {
                    long long tot = (long long)C * nat * npwx;
                    k_batched_build_vkb<<<(int)((tot + 255) / 256), 256>>>(
                        C, npwx, nkb, nhm, nat, nsp, chunk_b_d, chunk_k_d, ngk_d, nks,
                        igk_d, shared_k, g_d, ngm, hetero ? 0 : 1, xk_d, tau_d, ityp_d, nh_d, ofs_d,
                        vkb_sp_d, shared_k, vkb_c_d);
                }
                // Build H_diag[C] (and S_diag[C] for USPP)
                {
                    long long tot = (long long)C * npwx;
                    k_batched_hdiag<<<(int)((tot + 255) / 256), 256>>>(
                        C, npwx, npol, nkb, nhm, nat, nspin, chunk_b_d, chunk_k_d,
                        ngk_d, isk_d, nks, g2kin_d, shared_k, ityp_d, nh_d, ofs_d,
                        vkb_c_d, deeq_nc_d, deeq_d, hdiag_d);
                    if (okvan) {
                        k_batched_sdiag<<<(int)((tot + 255) / 256), 256>>>(
                            C, npwx, npol, nkb, nhm, nat, lspinorb, chunk_b_d, chunk_k_d,
                            ngk_d, nks, ityp_d, tvanp_d, nh_d, ofs_d, vkb_c_d, qq_nt_d, qq_so_d, sdiag_d);
                    }
                }

                // Load evc -> psi[:, 0:nbnd] (and ACE xi_c if hybrid EXX!)
                {
                    long long tot = (long long)C * nbnd * kdim;
                    k_batched_evc_transfer<<<(int)((tot + 255) / 256), 256>>>(
                        C, nbnd, kdim, nvecx, nks, 0, chunk_b_d, chunk_k_d, evc_d, psi_d);
                    if (is_hybrid) {
                        k_batched_gather_ace_chunk<<<(int)((tot + 255) / 256), 256>>>(
                            C, nbnd, kdim, nks, chunk_b_d, chunk_k_d, exx_started_d, ace_xi_d, xi_c_d);
                    }
                }

                // Safe early-iter FP32 vloc FFTs while ALL active slots in chunk have ethr > 3e-5 and !exx_started
                double min_ethr_chunk = 1.0;
                bool any_exx_chunk = false;
                for (int c = 0; c < C; ++c) {
                    int b_c = all_cb[c0 + c];
                    min_ethr_chunk = std::min(min_ethr_chunk, slot_ethr[b_c]);
                    if (slot_exx_started[b_c]) any_exx_chunk = true;
                }
                int use_fp32_vloc = (!any_exx_chunk && min_ethr_chunk > 3.0e-5) ? 1 : 0;

                // Initial H|psi> (and S|psi> for USPP, and ACE -Xi Xi^H psi for Hybrid EXX) for all C * nbnd
                batched_h_psi(
                    C, nbnd, 0, nvecx, nr1s, nr2s, nr3s, nnr_s,
                    npwx, npol, nspin, domag, nkb, nhm, nat, nks, shared_k,
                    chunk_b_d, chunk_k_d, ngk_d, isk_d, igk_idx3d_d, g2kin_d,
                    vrs_in_d, ityp_d, nh_d, ofs_d, vkb_c_d, deeq_nc_d, deeq_d,
                    psi_d, hpsi_d, nullptr, use_fp32_vloc,
                    spsi_d, lspinorb, tvanp_d, qq_nt_d, qq_so_d,
                    any_exx_chunk ? xi_c_d : nullptr, any_exx_chunk ? nbnd : 0);

                // For USPP: S-orthonormalize initial psi[:, 0:nbnd] so displaced templates satisfy psi^H S psi = I!
                if (okvan) {
                    CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
                        cublas, CUBLAS_OP_C, CUBLAS_OP_N, nbnd, nbnd, kdim,
                        &one, (cuDoubleComplex*)psi_d, kdim, (long long)nvecx * kdim,
                        (cuDoubleComplex*)spsi_d, kdim, (long long)nvecx * kdim,
                        &zero, (cuDoubleComplex*)gram_d, nbnd, (long long)nbnd * nbnd, C));
                    k_batched_sanitize_hc<<<(int)(((long long)C * nbnd * nbnd + 255) / 256), 256>>>(
                        C, nbnd, nbnd, nullptr, gram_d);
                    batched_zheev(C, nbnd, gram_d, ew_d);
                    k_batched_gram_invsqrt<<<(int)(((long long)C * nbnd * nbnd + 255) / 256), 256>>>(
                        C, nbnd, ew_d, gram_d, valid_d);
                    // Rotate psi, hpsi, spsi by X = U * Lambda^{-1/2}
                    for (double2* arr : {psi_d, hpsi_d, spsi_d}) {
                        CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
                            cublas, CUBLAS_OP_N, CUBLAS_OP_N, kdim, nbnd, nbnd,
                            &one, (cuDoubleComplex*)arr, kdim, (long long)nvecx * kdim,
                            (cuDoubleComplex*)gram_d, nbnd, (long long)nbnd * nbnd,
                            &zero, (cuDoubleComplex*)w_dir_d, kdim, (long long)nbnd * kdim, C));
                        k_batched_copy_cols<<<(int)(((long long)C * nbnd * kdim + 255) / 256), 256>>>(
                            C, nbnd, kdim, w_dir_d, nbnd, 0, arr, nvecx, 0);
                    }
                }

                // Step 0 Rayleigh-Ritz: Hc = psi^H @ hpsi (nbnd x nbnd, batchCount = C)
                CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
                    cublas, CUBLAS_OP_C, CUBLAS_OP_N, nbnd, nbnd, kdim,
                    &one, (cuDoubleComplex*)psi_d, kdim, (long long)nvecx * kdim,
                    (cuDoubleComplex*)hpsi_d, kdim, (long long)nvecx * kdim,
                    &zero, (cuDoubleComplex*)hc_d, nbnd, (long long)nbnd * nbnd, C));
                k_batched_sanitize_hc<<<(int)(((long long)C * nbnd * nbnd + 255) / 256), 256>>>(
                    C, nbnd, nbnd, nullptr, hc_d);
                batched_zheev(C, nbnd, hc_d, ew_d);

                // Rotate psi[:,0:nbnd], hpsi[:,0:nbnd] (and spsi[:,0:nbnd] if USPP) into Ritz basis
                for (double2* arr : {psi_d, hpsi_d, spsi_d}) {
                    if (!arr) continue;
                    CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
                        cublas, CUBLAS_OP_N, CUBLAS_OP_N, kdim, nbnd, nbnd,
                        &one, (cuDoubleComplex*)arr, kdim, (long long)nvecx * kdim,
                        (cuDoubleComplex*)hc_d, nbnd, (long long)nbnd * nbnd,
                        &zero, (cuDoubleComplex*)w_dir_d, kdim, (long long)nbnd * kdim, C));
                    k_batched_copy_cols<<<(int)(((long long)C * nbnd * kdim + 255) / 256), 256>>>(
                        C, nbnd, kdim, w_dir_d, nbnd, 0, arr, nvecx, 0);
                }

                // Block Davidson(2) Krylov iterations with COMPACT m_max & BATCHED eviction of converged (b,k)!
                std::vector<int> act_cb(all_cb.begin() + c0, all_cb.begin() + c0 + C);
                std::vector<int> act_ck(all_ck.begin() + c0, all_ck.begin() + c0 + C);
                int C_act = C;
                int cur_ew_stride = nbnd;
                int* unconv_per_c_d = (int*)d_tot_unconv.ensure((size_t)C * sizeof(int));

                const int max_dav_iter = 20;
                int dav_done_k = 0;
                int last_unconv = 0;
                for (int kter = 0; kter < max_dav_iter && C_act > 0; ++kter) {
                    CUDA_CHECK(cudaMemset(unconv_per_c_d, 0, (size_t)C_act * sizeof(int)));
                    k_batched_dav_residual_precond_compact<<<C_act * nbnd, 256>>>(
                        C_act, nbnd, npwx, npol, nvecx, chunk_b_d, chunk_k_d, ngk_d, nks,
                        ethr_d, nocc_d, ew_d, cur_ew_stride, hdiag_d, sdiag_d,
                        okvan ? spsi_d : psi_d, hpsi_d,
                        w_dir_d, unconv_per_c_d, conv_d);

                    std::vector<int> uc_h(C_act);
                    CUDA_CHECK(cudaMemcpy(uc_h.data(), unconv_per_c_d, (size_t)C_act * sizeof(int), cudaMemcpyDeviceToHost));

                    // Evict any converged c (uc_h[c] == 0) immediately, all in one kernel!
                    int tot_uc = 0;
                    int m_max = 0;
                    std::vector<int> done_list;
                    for (int c = 0; c < C_act; ++c) {
                        if (uc_h[c] == 0) done_list.push_back(c);
                        else { tot_uc += uc_h[c]; m_max = std::max(m_max, uc_h[c]); }
                    }
                    last_unconv = tot_uc;

                    if (!done_list.empty()) {
                        // Copy out converged evc & eigenvalues before swapping!
                        std::vector<double> ew_tmp((size_t)C_act * cur_ew_stride);
                        CUDA_CHECK(cudaMemcpy(ew_tmp.data(), ew_d, ew_tmp.size() * sizeof(double), cudaMemcpyDeviceToHost));
                        int n_done = (int)done_list.size();
                        std::vector<int> evict(3 * (size_t)n_done);  // [c | b | k]
                        for (int i = 0; i < n_done; ++i) {
                            int c = done_list[i], b = act_cb[c], k = act_ck[c];
                            evict[i] = c;
                            evict[n_done + i] = b;
                            evict[2 * n_done + i] = k;
                            std::copy_n(ew_tmp.data() + (size_t)c * cur_ew_stride, nbnd,
                                        et_all_h.data() + ((size_t)b * nks + k) * nbnd);
                        }
                        int* evict_d = (int*)d_evict.ensure((size_t)3 * C * sizeof(int));
                        CUDA_CHECK(cudaMemcpy(evict_d, evict.data(), evict.size() * sizeof(int), cudaMemcpyHostToDevice));
                        k_batched_evc_transfer<<<(int)(((long long)n_done * nbnd * kdim + 255) / 256), 256>>>(
                            n_done, nbnd, kdim, nvecx, nks, 1, evict_d + n_done, evict_d + 2 * n_done,
                            evc_d, psi_d, evict_d);
                        if (tot_uc == 0) { C_act = 0; break; }

                        // Compact survivors into [0..new_C-1]: tail survivors fill the evicted holes
                        int new_C = C_act - n_done;
                        std::vector<int> mv_src, mv_dst;
                        for (int c = new_C; c < C_act; ++c) if (uc_h[c] != 0) mv_src.push_back(c);
                        for (int c : done_list) if (c < new_C) mv_dst.push_back(c);
                        int n_mv = (int)mv_src.size();
                        if (n_mv > 0) {
                            for (int i = 0; i < n_mv; ++i) {
                                act_cb[mv_dst[i]] = act_cb[mv_src[i]];
                                act_ck[mv_dst[i]] = act_ck[mv_src[i]];
                                uc_h[mv_dst[i]] = uc_h[mv_src[i]];
                            }
                            CUDA_CHECK(cudaMemcpy(evict_d, mv_src.data(), (size_t)n_mv * sizeof(int), cudaMemcpyHostToDevice));
                            CUDA_CHECK(cudaMemcpy(evict_d + n_mv, mv_dst.data(), (size_t)n_mv * sizeof(int), cudaMemcpyHostToDevice));
                            long long mv_n = std::max((long long)nbnd * kdim, (long long)nkb * npwx);
                            k_batched_move_chunk_slots<<<(int)((n_mv * mv_n + 255) / 256), 256>>>(
                                n_mv, mv_n, evict_d, evict_d + n_mv, nbnd, kdim, nvecx, npwx, nkb, cur_ew_stride,
                                psi_d, hpsi_d, spsi_d, w_dir_d, xi_c_d, hdiag_d, sdiag_d, vkb_c_d, ew_d);
                        }
                        C_act = new_C;
                        CUDA_CHECK(cudaMemcpy(chunk_b_d, act_cb.data(), (size_t)C_act * sizeof(int), cudaMemcpyHostToDevice));
                        CUDA_CHECK(cudaMemcpy(chunk_k_d, act_ck.data(), (size_t)C_act * sizeof(int), cudaMemcpyHostToDevice));
                        CUDA_CHECK(cudaMemcpy(unconv_per_c_d, uc_h.data(), (size_t)C_act * sizeof(int), cudaMemcpyHostToDevice));
                    }
                    if (C_act == 0 || m_max == 0) break;
                    dav_done_k = kter + 1;

                    // All GEMMs & eigensolves now use COMPACT width m_max (<= nbnd) and n_sub = nbnd + m_max!
                    int n_sub = nbnd + m_max;

                    // Batched CGS2 orthonormalization of w_dir[0..m_max-1] against psi[:, 0:nbnd]
                    // For USPP: (S*psi)^H @ w = psi^H S w (exact S-orthogonalization without extra S*w!)
                    const double2* orth_ref_d = okvan ? spsi_d : psi_d;
                    for (int pass = 0; pass < 2; ++pass) {
                        CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
                            cublas, CUBLAS_OP_C, CUBLAS_OP_N, nbnd, m_max, kdim,
                            &one, (const cuDoubleComplex*)orth_ref_d, kdim, (long long)nvecx * kdim,
                            (cuDoubleComplex*)w_dir_d, kdim, (long long)nbnd * kdim,
                            &zero, (cuDoubleComplex*)gram_d, nbnd, (long long)nbnd * m_max, C_act));
                        CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
                            cublas, CUBLAS_OP_N, CUBLAS_OP_N, kdim, m_max, nbnd,
                            &mone, (cuDoubleComplex*)psi_d, kdim, (long long)nvecx * kdim,
                            (cuDoubleComplex*)gram_d, nbnd, (long long)nbnd * m_max,
                            &one, (cuDoubleComplex*)w_dir_d, kdim, (long long)nbnd * kdim, C_act));
                    }

                    // For USPP: compute sw_dir = S @ w_dir once for S-norm & S-Gram!
                    if (okvan) {
                        batched_s_psi(
                            C_act, m_max, 0, nbnd, npwx, npol, nkb, nhm, nat, lspinorb,
                            ityp_d, tvanp_d, nh_d, ofs_d, vkb_c_d, qq_nt_d, qq_so_d,
                            w_dir_d, sw_dir_d);
                    }

                    // Re-normalize surviving W[0..m_max-1] columns (and SW for USPP)
                    k_batched_renorm_w<<<C_act * m_max, 256>>>(
                        C_act, m_max, nbnd, kdim, unconv_per_c_d, w_dir_d, sw_dir_d);

                    // Compact m_max x m_max Gram eigendecomp: G = W^H W (NC) or G = W^H (SW) (USPP)
                    CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
                        cublas, CUBLAS_OP_C, CUBLAS_OP_N, m_max, m_max, kdim,
                        &one, (cuDoubleComplex*)w_dir_d, kdim, (long long)nbnd * kdim,
                        (cuDoubleComplex*)(okvan ? sw_dir_d : w_dir_d), kdim, (long long)nbnd * kdim,
                        &zero, (cuDoubleComplex*)gram_d, m_max, (long long)m_max * m_max, C_act));
                    k_batched_sanitize_hc<<<(int)(((long long)C_act * m_max * m_max + 255) / 256), 256>>>(
                        C_act, m_max, m_max, nullptr, gram_d);
                    batched_zheev(C_act, m_max, gram_d, ew_d);
                    k_batched_gram_invsqrt<<<(int)(((long long)C_act * m_max * m_max + 255) / 256), 256>>>(
                        C_act, m_max, ew_d, gram_d, valid_d);

                    std::vector<int> valid_h((size_t)C_act * m_max);
                    CUDA_CHECK(cudaMemcpy(valid_h.data(), valid_d, valid_h.size() * sizeof(int), cudaMemcpyDeviceToHost));

                    // psi[:, nbnd : nbnd + m_max] = w_dir[:, 0:m_max] @ gram_invsqrt
                    CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
                        cublas, CUBLAS_OP_N, CUBLAS_OP_N, kdim, m_max, m_max,
                        &one, (cuDoubleComplex*)w_dir_d, kdim, (long long)nbnd * kdim,
                        (cuDoubleComplex*)gram_d, m_max, (long long)m_max * m_max,
                        &zero, (cuDoubleComplex*)(psi_d + (size_t)nbnd * kdim), kdim, (long long)nvecx * kdim, C_act));
                    if (okvan) {
                        CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
                            cublas, CUBLAS_OP_N, CUBLAS_OP_N, kdim, m_max, m_max,
                            &one, (cuDoubleComplex*)sw_dir_d, kdim, (long long)nbnd * kdim,
                            (cuDoubleComplex*)gram_d, m_max, (long long)m_max * m_max,
                            &zero, (cuDoubleComplex*)(spsi_d + (size_t)nbnd * kdim), kdim, (long long)nvecx * kdim, C_act));
                    }

                    // Batched H|W> on ONLY C_act * m_max columns (with FFTs compacted to valid_h)!
                    batched_h_psi(
                        C_act, m_max, nbnd, nvecx, nr1s, nr2s, nr3s, nnr_s,
                        npwx, npol, nspin, domag, nkb, nhm, nat, nks, shared_k,
                        chunk_b_d, chunk_k_d, ngk_d, isk_d, igk_idx3d_d, g2kin_d,
                        vrs_in_d, ityp_d, nh_d, ofs_d, vkb_c_d, deeq_nc_d, deeq_d,
                        psi_d, hpsi_d, valid_h.data(), use_fp32_vloc,
                        nullptr, 0, nullptr, nullptr, nullptr,
                        any_exx_chunk ? xi_c_d : nullptr, any_exx_chunk ? nbnd : 0);

                    // Compact Subspace Hamiltonian Hc (n_sub x n_sub, batchCount = C_act)
                    CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
                        cublas, CUBLAS_OP_C, CUBLAS_OP_N, n_sub, n_sub, kdim,
                        &one, (cuDoubleComplex*)psi_d, kdim, (long long)nvecx * kdim,
                        (cuDoubleComplex*)hpsi_d, kdim, (long long)nvecx * kdim,
                        &zero, (cuDoubleComplex*)hc_d, n_sub, (long long)n_sub * n_sub, C_act));
                    k_batched_sanitize_hc<<<(int)(((long long)C_act * n_sub * n_sub + 255) / 256), 256>>>(
                        C_act, n_sub, nbnd, valid_d, hc_d);
                    batched_zheev(C_act, n_sub, hc_d, ew_d);
                    cur_ew_stride = n_sub;

                    // Ritz update: psi, hpsi (and spsi for USPP) = [0:n_sub] @ V[:, 0:nbnd]
                    for (double2* arr : {psi_d, hpsi_d, spsi_d}) {
                        if (!arr) continue;
                        CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
                            cublas, CUBLAS_OP_N, CUBLAS_OP_N, kdim, nbnd, n_sub,
                            &one, (cuDoubleComplex*)arr, kdim, (long long)nvecx * kdim,
                            (cuDoubleComplex*)hc_d, n_sub, (long long)n_sub * n_sub,
                            &zero, (cuDoubleComplex*)w_dir_d, kdim, (long long)nbnd * kdim, C_act));
                        k_batched_copy_cols<<<(int)(((long long)C_act * nbnd * kdim + 255) / 256), 256>>>(
                            C_act, nbnd, kdim, w_dir_d, nbnd, 0, arr, nvecx, 0);
                    }
                }

                // Store any remaining (max_dav_iter) active slots back to evc_d and et_all_h
                if (C_act > 0) {
                    long long tot = (long long)C_act * nbnd * kdim;
                    k_batched_evc_transfer<<<(int)((tot + 255) / 256), 256>>>(
                        C_act, nbnd, kdim, nvecx, nks, 1, chunk_b_d, chunk_k_d, evc_d, psi_d);
                    std::vector<double> ew_chunk((size_t)C_act * cur_ew_stride);
                    CUDA_CHECK(cudaMemcpy(ew_chunk.data(), ew_d, ew_chunk.size() * sizeof(double), cudaMemcpyDeviceToHost));
                    for (int c = 0; c < C_act; ++c) {
                        int b = act_cb[c], k = act_ck[c];
                        for (int ib = 0; ib < nbnd; ++ib) {
                            et_all_h[((size_t)b * nks + k) * nbnd + ib] = ew_chunk[(size_t)c * cur_ew_stride + ib];
                        }
                    }
                }
                if (getenv("VYV_DEBUG") && c0 == 0) {
                    fprintf(stderr, "[DEBUG dav] C=%d dav_iters=%d rem_unconv=%d\n", C, dav_done_k, last_unconv);
                }
            }

            // ----------------------------------------------------------------
            // STEP B: Batched Weights & Fermi Energy across B
            // ----------------------------------------------------------------
            for (int b = 0; b < B; ++b) {
                if (!slot_active[b]) continue;
                const auto& s = systems[slot_sys[b]];
                compute_weights_one(
                    s.nks, nbnd, s.lgauss, s.ngauss, s.degauss, s.nelec,
                    s.wk.data(),
                    et_all_h.data() + (size_t)b * nks * nbnd,
                    wg_all_h.data() + (size_t)b * nks * nbnd,
                    ef_h[b], demet_h[b], eband_h[b]);
            }
            CUDA_CHECK(cudaMemcpy(wg_d, wg_all_h.data(), (size_t)B * nks * nbnd * sizeof(double), cudaMemcpyHostToDevice));

            // ----------------------------------------------------------------
            // STEP C: Batched sum_band -> rho_out_rs[B, nspin, nnr_s] (+ USPP becsum!)
            // ----------------------------------------------------------------
            CUDA_CHECK(cudaMemset(rho_out_rs_d, 0, (size_t)B * nspin * nnr_s * sizeof(double)));
            {
                // Collect occupied (b, k, ib) items with |wg| > 1e-14 across ALL active B slots!
                std::vector<int> sb_b, sb_k, sb_ib;
                sb_b.reserve((size_t)M_total * nbnd);
                sb_k.reserve((size_t)M_total * nbnd);
                sb_ib.reserve((size_t)M_total * nbnd);
                for (int b = 0; b < B; ++b) {
                    if (!slot_active[b]) continue;
                    for (int k = 0; k < nks; ++k) {
                        for (int ib = 0; ib < nbnd; ++ib) {
                            if (fabs(wg_all_h[((size_t)b * nks + k) * nbnd + ib]) > 1e-14) {
                                sb_b.push_back(b);
                                sb_k.push_back(k);
                                sb_ib.push_back(ib);
                            }
                        }
                    }
                }
                int n_occ_tot = (int)sb_b.size();
                size_t bytes_per_item = (size_t)npol * nnr_s * sizeof(double2);
                int raw_sb = std::max(1, (int)((512ULL * 1024ULL * 1024ULL) / std::max(bytes_per_item, (size_t)1)));
                int max_sb_items = 1;
                while ((max_sb_items << 1) <= raw_sb && max_sb_items < 1024) max_sb_items <<= 1;
                int sb_plan_max = quant_pow2(std::min(max_sb_items, std::max(1, n_occ_tot)), max_sb_items);
                double2* fft_buf = (double2*)d_fft_buf.ensure((size_t)sb_plan_max * bytes_per_item);

                int* sb_b_d = (int*)d_item_b.ensure((size_t)std::max(1, n_occ_tot) * sizeof(int));
                int* sb_k_d = (int*)d_item_k.ensure((size_t)std::max(1, n_occ_tot) * sizeof(int));
                int* sb_ib_d = (int*)d_item_ib.ensure((size_t)std::max(1, n_occ_tot) * sizeof(int));
                if (n_occ_tot > 0) {
                    CUDA_CHECK(cudaMemcpy(sb_b_d, sb_b.data(), (size_t)n_occ_tot * sizeof(int), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(sb_k_d, sb_k.data(), (size_t)n_occ_tot * sizeof(int), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(sb_ib_d, sb_ib.data(), (size_t)n_occ_tot * sizeof(int), cudaMemcpyHostToDevice));
                }

                // Reuse k_batched_scatter_psi by mapping each item to c = b*nks + k inside evc_d (ld_cols = nbnd)!
                std::vector<int> sb_bk(n_occ_tot);
                for (int i = 0; i < n_occ_tot; ++i) sb_bk[i] = sb_b[i] * nks + sb_k[i];
                int* sb_bk_d = (int*)d_item_c.ensure((size_t)std::max(1, n_occ_tot) * sizeof(int));
                if (n_occ_tot > 0) {
                    CUDA_CHECK(cudaMemcpy(sb_bk_d, sb_bk.data(), (size_t)n_occ_tot * sizeof(int), cudaMemcpyHostToDevice));
                }
                // Build trivial chunk_b, chunk_k for all B*nks
                std::vector<int> full_b(B * nks), full_k(B * nks);
                for (int b = 0; b < B; ++b)
                    for (int k = 0; k < nks; ++k) { full_b[b * nks + k] = b; full_k[b * nks + k] = k; }
                int* full_b_d = (int*)d_chunk_b.ensure((size_t)B * nks * sizeof(int));
                int* full_k_d = (int*)d_chunk_k.ensure((size_t)B * nks * sizeof(int));
                CUDA_CHECK(cudaMemcpy(full_b_d, full_b.data(), (size_t)B * nks * sizeof(int), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(full_k_d, full_k.data(), (size_t)B * nks * sizeof(int), cudaMemcpyHostToDevice));

                for (int it0 = 0; it0 < n_occ_tot; it0 += max_sb_items) {
                    int n_it = std::min(max_sb_items, n_occ_tot - it0);
                    int n_p = quant_pow2(n_it, max_sb_items);
                    cufftHandle plan = get_plan3d(nr1s, nr2s, nr3s, n_p * npol, 0);
                    CUDA_CHECK(cudaMemset(fft_buf, 0, (size_t)n_p * bytes_per_item));
                    {
                        long long tot = (long long)n_it * npol * npwx;
                        k_batched_scatter_psi<<<(int)((tot + 255) / 256), 256>>>(
                            n_it, npwx, npol, nnr_s, nbnd, 0,
                            sb_bk_d + it0, sb_ib_d + it0, full_b_d, full_k_d,
                            ngk_d, nks, igk_idx3d_d, shared_k, evc_d, fft_buf);
                    }
                    CUFFT_CHECK_VOID(cufftExecZ2Z(plan, (cufftDoubleComplex*)fft_buf, (cufftDoubleComplex*)fft_buf, CUFFT_INVERSE));
                    {
                        long long tot = (long long)n_it * nnr_s;
                        k_batched_accum_rho<<<(int)((tot + 255) / 256), 256>>>(
                            n_it, nnr_s, nspin, npol, domag, nks, nbnd,
                            sb_b_d + it0, sb_k_d + it0, sb_ib_d + it0, isk_d,
                            wg_d, omega_d, fft_buf, rho_out_rs_d);
                    }
                }

                // USPP: accumulate becsum[B, nspin, nat, nh_tri] from VKB^H @ evc across all active (b, k)!
                if (okvan && nkb > 0) {
                    CUDA_CHECK(cudaMemset(becsum_d, 0, (size_t)B * nspin * nat * nh_tri * sizeof(double)));
                    int nm = npol * nbnd;
                    for (int c0 = 0; c0 < M_total; c0 += C_max) {
                        int C = std::min(C_max, M_total - c0);
                        int* cb_d = (int*)d_chunk_b.ensure((size_t)C * sizeof(int));
                        int* ck_d = (int*)d_chunk_k.ensure((size_t)C * sizeof(int));
                        CUDA_CHECK(cudaMemcpy(cb_d, all_cb.data() + c0, (size_t)C * sizeof(int), cudaMemcpyHostToDevice));
                        CUDA_CHECK(cudaMemcpy(ck_d, all_ck.data() + c0, (size_t)C * sizeof(int), cudaMemcpyHostToDevice));
                        double2* vkb_c_d = (double2*)d_vkb_c.ensure((size_t)C * nkb * npwx * sizeof(double2));
                        double2* evc_c_d = (double2*)d_psi.ensure((size_t)C * nbnd * kdim * sizeof(double2));
                        double2* becp_d = (double2*)d_becp.ensure((size_t)C * nm * nkb * sizeof(double2));
                        k_batched_build_vkb<<<(int)(((long long)C * nat * npwx + 255) / 256), 256>>>(
                            C, npwx, nkb, nhm, nat, nsp, cb_d, ck_d, ngk_d, nks,
                            igk_d, shared_k, g_d, ngm, hetero ? 0 : 1, xk_d, tau_d, ityp_d, nh_d, ofs_d,
                            vkb_sp_d, shared_k, vkb_c_d);
                        k_batched_evc_transfer<<<(int)(((long long)C * nbnd * kdim + 255) / 256), 256>>>(
                            C, nbnd, kdim, nbnd, nks, 0, cb_d, ck_d, evc_d, evc_c_d);
                        CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
                            cublas, CUBLAS_OP_C, CUBLAS_OP_N, nkb, nm, npwx,
                            &one, (const cuDoubleComplex*)vkb_c_d, npwx, (long long)npwx * nkb,
                            (const cuDoubleComplex*)evc_c_d, npwx, (long long)nbnd * kdim,
                            &zero, (cuDoubleComplex*)becp_d, nkb, (long long)nkb * nm, C));
                        long long tot_bs = (long long)C * nat * nh_tri;
                        k_batched_becsum_accum<<<(int)((tot_bs + 255) / 256), 256>>>(
                            C, nbnd, nkb, nh_tri, nat, nspin, npol, domag, nks,
                            cb_d, ck_d, isk_d, ityp_d, tvanp_d, nh_d, ofs_d, wg_d, becp_d, becsum_d);
                    }
                }
            }

            // ----------------------------------------------------------------
            // STEP D: Batched FFT rho_out_rs -> rho_out_g (+ addusdens_g) + sym_rho + dense IFFT
            // ----------------------------------------------------------------
            {
                int B_s = B * nspin;
                double inv_Ns = 1.0 / (double)nnr_s;
                double2* rfft = (double2*)d_fft_buf.ensure((size_t)B_s * std::max(nnr, nnr_s) * sizeof(double2));
                k_batched_pack_real_to_cpx<<<(int)(((long long)B_s * nnr_s + 255) / 256), 256>>>(B_s, nnr_s, rho_out_rs_d, rfft);
                cufftHandle plan_bs_s = get_plan3d(nr1s, nr2s, nr3s, B_s);
                CUFFT_CHECK_VOID(cufftExecZ2Z(plan_bs_s, (cufftDoubleComplex*)rfft, (cufftDoubleComplex*)rfft, CUFFT_FORWARD));
                if (doublegrid) {
                    k_batched_extract_rhogs_to_dense<<<(int)(((long long)B_s * ngm + 255) / 256), 256>>>(
                        B_s, ngms, ngm, nnr_s, inv_Ns, g_idx3d_s_d, rfft, rho_out_g_d, nspin, gst_s);
                } else {
                    k_batched_extract_rhog<<<(int)(((long long)B_s * ngm + 255) / 256), 256>>>(
                        B_s, ngm, nnr, inv_Ns, g_idx3d_d, rfft, rho_out_g_d, nspin, gst);
                }

                if (okvan) {
                    long long tot_au = (long long)B_s * ngm;
                    k_batched_addusdens_g<<<(int)((tot_au + 255) / 256), 256>>>(
                        B, ngm, nspin, nat, nh_tri, active_d, g_d, tau_d,
                        ityp_d, tvanp_d, nh_d, qgm0_d, becsum_d, rho_out_g_d, gst, qst);
                }

                if (max_nsym > 1) {
                    k_batched_sym_rho_g<<<(int)(((long long)B * ngm + 255) / 256), 256>>>(
                        B, ngm, nspin, max_nsym, ref.colin_mag, active_d, nsym_d,
                        sym_irot_d, sym_phase_d, sym_mag_d, sym_trev_inv_d, 0,
                        rho_out_g_d, rho_sym_g_d);
                    CUDA_CHECK(cudaMemcpy(rho_out_g_d, rho_sym_g_d, (size_t)B_s * ngm * sizeof(double2), cudaMemcpyDeviceToDevice));
                }

                // Bring dense rho_out_g -> rho_out_r_d whenever symmetrized, USPP, or doublegrid!
                if (max_nsym > 1 || okvan || doublegrid) {
                    cufftHandle plan_bs_p = get_plan3d(nr1, nr2, nr3, B_s);
                    CUDA_CHECK(cudaMemset(rfft, 0, (size_t)B_s * nnr * sizeof(double2)));
                    k_batched_scatter_rhog<<<(int)(((long long)B_s * ngm + 255) / 256), 256>>>(
                        B_s, ngm, nnr, g_idx3d_d, rho_out_g_d, rfft, nspin, gst);
                    CUFFT_CHECK_VOID(cufftExecZ2Z(plan_bs_p, (cufftDoubleComplex*)rfft, (cufftDoubleComplex*)rfft, CUFFT_INVERSE));
                    k_batched_cpx_to_real<<<(int)(((long long)B_s * nnr + 255) / 256), 256>>>(B_s, nnr, rfft, rho_out_r_d);
                }
            }

            // ----------------------------------------------------------------
            // STEP E: Batched v_of_rho(rho_out) & Total Energy E_tot[B]
            // ----------------------------------------------------------------
            batched_v_of_rho(
                B, nr1, nr2, nr3, nnr, ngm, gstart, nspin, domag, has_gga, is_pbesol,
                active_d, lsign_d, ux_d, omega_d, tpiba_d, tpiba2_d, g_d, gg_d, g_idx3d_d,
                rho_core_d, rhog_core_d, rho_out_r_d, rho_out_g_d, vhxc_out_d, ehart_d, etxc_d,
                ref.iexch, ref.icorr, ref.igcx, ref.exx_fraction, ref.erfc_scrlen, exx_started_d, gst);

            CUDA_CHECK(cudaMemset(deband_d, 0, (size_t)B * sizeof(double)));
            CUDA_CHECK(cudaMemset(descf_d, 0, (size_t)B * sizeof(double)));
            CUDA_CHECK(cudaMemset(mag_out_d, 0, (size_t)B * 4 * sizeof(double)));
            {
                dim3 grid((nnr + 255) / 256, B);
                k_batched_energy_and_mag_integrals<<<grid, 256>>>(
                    B, nnr, nspin, active_d, omega_d, rho_out_r_d, vhxc_in_d, vhxc_out_d,
                    deband_d, descf_d, mag_out_d);
            }

            // ----------------------------------------------------------------
            // STEP F: Batched dr2[B] & Kerker-Preconditioned Broyden Mixing
            // ----------------------------------------------------------------
            CUDA_CHECK(cudaMemset(dr2_d, 0, (size_t)B * sizeof(double)));
            {
                dim3 grid((ngm + 255) / 256, B);
                k_batched_dr2_and_residual<<<grid, 256>>>(
                    B, ngm, nspin, gstart, active_d, omega_d, tpiba2_d, gg_d,
                    rho_in_g_d, rho_out_g_d, fcur_d, dr2_d, gst);
            }

            CUDA_CHECK(cudaMemcpy(dr2_h.data(), dr2_d, (size_t)B * sizeof(double), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ehart_h.data(), ehart_d, (size_t)B * sizeof(double), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(etxc_h.data(), etxc_d, (size_t)B * sizeof(double), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(deband_h.data(), deband_d, (size_t)B * sizeof(double), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(descf_h.data(), descf_d, (size_t)B * sizeof(double), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(mag_h.data(), mag_out_d, (size_t)B * 4 * sizeof(double), cudaMemcpyDeviceToHost));

            // Check convergence & prepare Broyden history push for unconverged slots
            std::vector<int> need_mix(B, 0);
            std::vector<int> need_exx_init(B, 0);
            std::vector<int> need_exx_step(B, 0);
            std::vector<int> push_slot(B, -1);
            std::vector<int> newly_swapped;
            std::vector<int> finished;

            for (int b = 0; b < B; ++b) {
                if (!slot_active[b]) continue;
                slot_iter[b]++;
                slot_tot_iter[b]++;
                int sidx = slot_sys[b];
                const auto& s = systems[sidx];
                double etot = eband_h[b] + deband_h[b] + ehart_h[b] + etxc_h[b] + s.ewld + demet_h[b];
                if (is_hybrid && slot_exx_started[b]) etot -= 0.5 * slot_fock2[b];
                // For pre-EXX PBE convergence, QE uses conv_thr (or slightly looser if huge, here exact conv_thr)
                bool conv = (dr2_h[b] < s.conv_thr);
                bool hit_max = (slot_iter[b] >= std::min(max_scf_iter, s.niter));
                if (getenv("VYV_DEBUG") && b == 0) {
                    fprintf(stderr,
                            "[b=%d exx=%d/%d iter=%2d] etot=%14.8f 1el=%13.8f eh=%12.8f exc=%13.8f ew=%12.8f fk2=%12.8f dr2=%.2e ethr=%.2e mz=%.4f\n",
                            b, slot_exx_started[b], slot_exx_iter[b], slot_iter[b], etot,
                            eband_h[b] + deband_h[b], ehart_h[b], etxc_h[b], s.ewld,
                            slot_fock2[b], dr2_h[b], slot_ethr[b], mag_h[4 * b + 2]);
                }

                if (conv || hit_max) {
                    if (is_hybrid && slot_exx_started[b] == 0) {
                        // Phase 1 (pre-EXX PBE) finished -> switch ON EXX + build first ACE operator!
                        need_exx_init[b] = 1;
                        slot_exx_started[b] = 1;
                        slot_exx_iter[b] = 0;
                        slot_iter[b] = 0;
                        slot_hist_len[b] = 0;
                        slot_hist_next[b] = 0;
                        slot_ethr[b] = std::min(1.0e-5, std::max(1.0e-10, 100.0 * s.conv_thr));
                        // Copy converged rho_out -> rho_in as clean starting point for first ACE inner SCF
                        CUDA_CHECK(cudaMemcpy(rho_in_r_d + (size_t)b * nspin * nnr,
                                              rho_out_r_d + (size_t)b * nspin * nnr,
                                              (size_t)nspin * nnr * sizeof(double), cudaMemcpyDeviceToDevice));
                        CUDA_CHECK(cudaMemcpy(rho_in_g_d + (size_t)b * nspin * ngm,
                                              rho_out_g_d + (size_t)b * nspin * ngm,
                                              (size_t)nspin * ngm * sizeof(double2), cudaMemcpyDeviceToDevice));
                    } else if (is_hybrid && slot_exx_started[b] == 1) {
                        // Inner ACE SCF converged -> trigger outer EXX update & dexx convergence check!
                        need_exx_step[b] = 1;
                    } else {
                        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - slot_t0[b]).count();
                        ResultRecord rec;
                        rec.converged = conv ? 1 : 0;
                        rec.scf_iters = slot_tot_iter[b];
                        rec.etot_ry = etot;
                        rec.ef_ev = ef_h[b] * RY_TO_EV;
                        rec.dr2 = dr2_h[b];
                        rec.mag_x = mag_h[4 * b + 0];
                        rec.mag_y = mag_h[4 * b + 1];
                        rec.mag_z = mag_h[4 * b + 2];
                        rec.abs_mag = mag_h[4 * b + 3];
                        rec.wall_s = dt;
                        results[sidx] = rec;
                        n_finished++;
                        finished.push_back(b);
                    }
                } else {
                    need_mix[b] = 1;
                    if (slot_iter[b] > 1) {
                        int ws = slot_hist_next[b];
                        push_slot[b] = ws;
                        slot_hist_next[b] = (ws + 1) % max_hist;
                        if (slot_hist_len[b] < max_hist) slot_hist_len[b]++;
                    }
                    // Adaptive QE ethr schedule: min(ethr, 0.1 * dr2 / nelec), floored at 1e-13
                    double ethr_next = std::max(1.0e-13, 0.1 * dr2_h[b] / std::max(1.0, s.nelec));
                    if (slot_iter[b] == 1 && !slot_exx_started[b]) slot_ethr[b] = std::min(1.0e-2, std::max(1.0e-5, ethr_next));
                    else slot_ethr[b] = std::min(slot_ethr[b], ethr_next);
                }
            }

            // ----------------------------------------------------------------
            // STEP F2: Batched Outer Hybrid EXX + ACE Update across B!
            // ----------------------------------------------------------------
            bool any_exx_init = false, any_exx_step = false;
            std::vector<int> need_exx_any(B, 0);
            for (int b = 0; b < B; ++b) {
                if (need_exx_init[b]) { any_exx_init = true; need_exx_any[b] = 1; }
                if (need_exx_step[b]) { any_exx_step = true; need_exx_any[b] = 1; }
            }
            if (is_hybrid && (any_exx_init || any_exx_step)) {
                std::vector<double> fock1_h(B, 0.0);
                if (any_exx_step) {
                    // fock1[b] = -sum_{k, i} wg * ||Xi_old^H @ evc_new||^2
                    double2* proj_d = (double2*)d_exx_mexx.ensure((size_t)B * nks * nbnd * nbnd * sizeof(double2));
                    double* f1_d = (double*)d_exx_fock.ensure((size_t)B * sizeof(double));
                    CUDA_CHECK(cudaMemset(f1_d, 0, (size_t)B * sizeof(double)));
                    CUDA_CHECK(cudaMemcpy(active_d, need_exx_step.data(), (size_t)B * sizeof(int), cudaMemcpyHostToDevice));
                    CUBLAS_CHECK_VOID(cublasZgemmStridedBatched(
                        cublas, CUBLAS_OP_C, CUBLAS_OP_N, nbnd, nbnd, kdim,
                        &one, (const cuDoubleComplex*)ace_xi_d, kdim, (long long)nbnd * kdim,
                        (const cuDoubleComplex*)evc_d, kdim, (long long)nbnd * kdim,
                        &zero, (cuDoubleComplex*)proj_d, nbnd, (long long)nbnd * nbnd, B * nks));
                    k_batched_ace_energy_from_proj<<<(int)(((long long)B * nks * nbnd * nbnd + 255) / 256), 256>>>(
                        B, nks, nbnd, active_d, wg_d, proj_d, f1_d);
                    CUDA_CHECK(cudaMemcpy(fock1_h.data(), f1_d, (size_t)B * sizeof(double), cudaMemcpyDeviceToHost));
                }

                // Rebuild exact V_X|psi> and ACE Xi[b] for all need_exx_any slots in ONE batched pass!
                std::vector<double> fock2_new(B, 0.0);
                batched_exx_build_ace(
                    B, ref, need_exx_any, wg_all_h, systems, slot_sys, shared_k,
                    ngk_d, igk_d, igk_idx3d_p_d, g_d, g_idx3d_d, xk_d, tau_d,
                    omega_d, tpiba2_d, wg_d, ityp_d, tvanp_d, nh_d, ofs_d, vkb_sp_d,
                    indv_d, nhtol_d, nhtolm_d, lpx_d, lpl_d, ap_d, tab_qrad_d,
                    xkq_d, index_xk_d, index_sym_d, rir_d, d_spin_d,
                    irt_d, w_d1_d, w_d2_d, w_d3_d, evc_d, ace_xi_d, fock2_new);

                for (int b = 0; b < B; ++b) {
                    if (need_exx_init[b]) {
                        slot_fock0[b] = fock2_new[b];
                        slot_fock2[b] = fock2_new[b];
                        if (getenv("VYV_DEBUG") && b == 0) {
                            fprintf(stderr, "[b=%d EXX INIT] fock2=%.10f\n", b, fock2_new[b]);
                        }
                    } else if (need_exx_step[b]) {
                        int sidx = slot_sys[b];
                        const auto& s = systems[sidx];
                        slot_exx_iter[b]++;
                        double dexx = fabs(fock1_h[b] - 0.5 * (fock2_new[b] + slot_fock0[b]));
                        double etot_final = eband_h[b] + deband_h[b] + ehart_h[b] + etxc_h[b]
                                          + s.ewld + demet_h[b] - fock1_h[b] + 0.5 * fock2_new[b];
                        if (getenv("VYV_DEBUG") && b == 0) {
                            fprintf(stderr, "[b=%d EXX outer=%d] fock0=%.10f fock1=%.10f fock2=%.10f dexx=%.3e etot=%.10f\n",
                                    b, slot_exx_iter[b], slot_fock0[b], fock1_h[b], fock2_new[b], dexx, etot_final);
                        }
                        bool exx_conv = (dexx < s.conv_thr);
                        bool exx_max = (slot_exx_iter[b] >= 100);
                        if (exx_conv || exx_max) {
                            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - slot_t0[b]).count();
                            ResultRecord rec;
                            rec.converged = exx_conv ? 1 : 0;
                            rec.scf_iters = slot_tot_iter[b];
                            rec.etot_ry = etot_final;
                            rec.ef_ev = ef_h[b] * RY_TO_EV;
                            rec.dr2 = dexx;
                            rec.mag_x = mag_h[4 * b + 0];
                            rec.mag_y = mag_h[4 * b + 1];
                            rec.mag_z = mag_h[4 * b + 2];
                            rec.abs_mag = mag_h[4 * b + 3];
                            rec.wall_s = dt;
                            results[sidx] = rec;
                            n_finished++;
                            finished.push_back(b);
                        } else {
                            slot_fock0[b] = fock2_new[b];
                            slot_fock2[b] = fock2_new[b];
                            slot_iter[b] = 0;
                            slot_hist_len[b] = 0;
                            slot_hist_next[b] = 0;
                            double ethr_next = std::max(1.0e-12, 0.01 * std::min(dexx, s.conv_thr) / std::max(1.0, s.nelec));
                            slot_ethr[b] = std::min(slot_ethr[b], ethr_next);
                            CUDA_CHECK(cudaMemcpy(rho_in_r_d + (size_t)b * nspin * nnr,
                                                  rho_out_r_d + (size_t)b * nspin * nnr,
                                                  (size_t)nspin * nnr * sizeof(double), cudaMemcpyDeviceToDevice));
                            CUDA_CHECK(cudaMemcpy(rho_in_g_d + (size_t)b * nspin * ngm,
                                                  rho_out_g_d + (size_t)b * nspin * ngm,
                                                  (size_t)nspin * ngm * sizeof(double2), cudaMemcpyDeviceToDevice));
                        }
                    }
                }
            }

            // Forces read the converged state of a slot, so they come before its hot-swap
            if (want_forces && !finished.empty()) {
                std::vector<const HostSystemState*> fin_sys, fin_tbl;
                for (int b : finished) {
                    fin_sys.push_back(&systems[slot_sys[b]]);
                    fin_tbl.push_back(tables_of(systems[slot_sys[b]]));
                }
                std::vector<std::vector<double>> forces;
                int rc = batched_forces(fview, finished, fin_sys, fin_tbl, et_all_h, forces);
                if (rc != 0) return rc;
                for (size_t f = 0; f < finished.size(); ++f) results[slot_sys[finished[f]]].force = std::move(forces[f]);
            }
            // TorchSim-style InFlight Hot-Swap right on the B batch dimension!
            for (int b : finished) {
                if (next_sys < N_total) {
                    load_slot(b, next_sys++);
                    newly_swapped.push_back(b);
                } else {
                    slot_active[b] = 0;
                    slot_sys[b] = -1;
                }
            }

            // Run batched Broyden update on all `need_mix[b] == 1` slots
            bool any_mix = false;
            for (int b = 0; b < B; ++b) if (need_mix[b]) any_mix = true;

            if (any_mix) {
                CUDA_CHECK(cudaMemcpy(active_d, need_mix.data(), (size_t)B * sizeof(int), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(wslot_d, push_slot.data(), (size_t)B * sizeof(int), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(hist_len_d, slot_hist_len.data(), (size_t)B * sizeof(int), cudaMemcpyHostToDevice));

                // Push (df, dv) into ring buffer
                {
                    long long tot = (long long)B * mix_stride;
                    k_batched_broyden_push_hist<<<(int)((tot + 255) / 256), 256>>>(
                        B, ngm, nspin, max_hist, active_d, wslot_d,
                        rho_in_g_d, rprev_d, fcur_d, fprev_d, df_hist_d, dv_hist_d);
                }

                // Compute Broyden normal equations across all B
                CUDA_CHECK(cudaMemset(bmat_d, 0, (size_t)B * max_hist * max_hist * sizeof(double)));
                CUDA_CHECK(cudaMemset(brhs_d, 0, (size_t)B * max_hist * sizeof(double)));
                {
                    dim3 grid((ngm + 255) / 256, B);
                    k_batched_broyden_dots<<<grid, 256>>>(
                        B, ngm, nspin, gstart, max_hist, active_d, hist_len_d,
                        tpiba2_d, gg_d, df_hist_d, fcur_d, bmat_d, brhs_d, gst);
                }
                std::vector<double> bmat_h((size_t)B * max_hist * max_hist);
                std::vector<double> brhs_h((size_t)B * max_hist);
                std::vector<double> bgam_h((size_t)B * max_hist, 0.0);
                CUDA_CHECK(cudaMemcpy(bmat_h.data(), bmat_d, bmat_h.size() * sizeof(double), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(brhs_h.data(), brhs_d, brhs_h.size() * sizeof(double), cudaMemcpyDeviceToHost));

                for (int b = 0; b < B; ++b) {
                    if (!need_mix[b] || slot_hist_len[b] <= 0) continue;
                    solve_small_broyden(slot_hist_len[b], max_hist,
                                        bmat_h.data() + (size_t)b * max_hist * max_hist,
                                        brhs_h.data() + (size_t)b * max_hist,
                                        bgam_h.data() + (size_t)b * max_hist);
                }
                CUDA_CHECK(cudaMemcpy(bgamma_d, bgam_h.data(), bgam_h.size() * sizeof(double), cudaMemcpyHostToDevice));

                // Update rho_in_g in place via Broyden step
                {
                    long long tot = (long long)B * mix_stride;
                    k_batched_broyden_update<<<(int)((tot + 255) / 256), 256>>>(
                        B, ngm, nspin, gstart, max_hist, active_d, hist_len_d, wslot_d,
                        beta_mix_d, bgamma_d, fcur_d, fprev_d, rprev_d, df_hist_d, dv_hist_d, rho_in_g_d);
                }

                // IFFT updated rho_in_g -> rho_in_r (only overwrite need_mix slots; wait: FFT all B*nspin then copy?
                // Even cleaner: newly_swapped slots already have their fresh rho_in_g & rho_in_r loaded!
                // Doing IFFT on all B*nspin of rho_in_g reproduces newly_swapped slots' exact rho_in_r too!)
                int B_s = B * nspin;
                double2* rfft = (double2*)d_fft_buf.ensure((size_t)B_s * nnr * sizeof(double2));
                CUDA_CHECK(cudaMemset(rfft, 0, (size_t)B_s * nnr * sizeof(double2)));
                k_batched_scatter_rhog<<<(int)(((long long)B_s * ngm + 255) / 256), 256>>>(
                    B_s, ngm, nnr, g_idx3d_d, rho_in_g_d, rfft, nspin, gst);
                cufftHandle plan_bs = get_plan3d(nr1, nr2, nr3, B_s);
                CUFFT_CHECK_VOID(cufftExecZ2Z(plan_bs, (cufftDoubleComplex*)rfft, (cufftDoubleComplex*)rfft, CUFFT_INVERSE));
                k_batched_cpx_to_real<<<(int)(((long long)B_s * nnr + 255) / 256), 256>>>(B_s, nnr, rfft, rho_in_r_d);
            }

            // Recompute v_eff_in (+ smooth vrs_in & USPP deeq!) for all currently active slots
            if (any_mix || !newly_swapped.empty() || any_exx_init || any_exx_step) {
                sync_slot_meta();
                batched_v_of_rho(
                    B, nr1, nr2, nr3, nnr, ngm, gstart, nspin, domag, has_gga, is_pbesol,
                    active_d, lsign_d, ux_d, omega_d, tpiba_d, tpiba2_d, g_d, gg_d, g_idx3d_d,
                    rho_core_d, rhog_core_d, rho_in_r_d, rho_in_g_d, vhxc_in_d, ehart_d, etxc_d,
                    ref.iexch, ref.icorr, ref.igcx, ref.exx_fraction, ref.erfc_scrlen, exx_started_d, gst);
                k_batched_set_veff<<<(int)(((long long)B * nnr + 255) / 256), 256>>>(
                    B, nnr, nspin, active_d, vltot_d, vhxc_in_d, veff_in_d);
                batched_update_vrs_and_deeq(
                    B, nr1, nr2, nr3, nnr, nr1s, nr2s, nr3s, nnr_s, ngm, ngms,
                    nspin, nat, nhm, nh_tri, doublegrid, okvan,
                    active_d, omega_d, g_d, g_idx3d_d, g_idx3d_s_d, tau_d,
                    ityp_d, tvanp_d, nh_d, dvan_d, qgm0_d, veff_in_d, vrs_in_d, deeq_d, gst, gst_s, qst,
            noncolin ? deeq_nc_d : nullptr, domag);
            }
        }

        CUDA_CHECK(cudaDeviceSynchronize());
        return 0;
    }

    // GPU-Native Perturbation from 1 template -> N displaced / angle-rotated HostSystemStates
    // Computes vltot[N], rho_core[N], rhog_core[N], ewld[N], and rotated rho_r/rho_g[N] on GPU!
    int generate_perturbed_systems(
        const HostSystemState& tmpl, int N,
        const double* tau_batch_h,     // [N * nat * 3] in alat units (or nullptr to keep tmpl.tau)
        const double* angles_batch_h,  // [N * 2] in radians (theta, phi) (or nullptr)
        int disable_sym_on_disp,
        std::vector<HostSystemState>& out_systems
    ) {
        CUDA_CHECK(cudaSetDevice(gpu_id));
        const int nr1 = tmpl.nr1, nr2 = tmpl.nr2, nr3 = tmpl.nr3, nnr = tmpl.nnr;
        const int ngm = tmpl.ngm, nat = tmpl.nat, nsp = tmpl.nsp, ngl = tmpl.ngl, nspin = tmpl.nspin;

        // Lightweight shallow clone: DO NOT duplicate huge evc & vkb_sp N times on host!
        out_systems.resize(N);
        for (int i = 0; i < N; ++i) {
            auto& dst = out_systems[i];
            // Copy metadata & compact arrays only (leave dst.evc and dst.vkb_sp empty; GPU broadcasts from tmpl!)
            dst.nr1 = tmpl.nr1; dst.nr2 = tmpl.nr2; dst.nr3 = tmpl.nr3;
            dst.nr1x = tmpl.nr1x; dst.nr2x = tmpl.nr2x; dst.nr3x = tmpl.nr3x; dst.nnr = tmpl.nnr;
            dst.nr1s = tmpl.nr1s; dst.nr2s = tmpl.nr2s; dst.nr3s = tmpl.nr3s;
            dst.nr1xs = tmpl.nr1xs; dst.nr2xs = tmpl.nr2xs; dst.nr3xs = tmpl.nr3xs; dst.nnr_s = tmpl.nnr_s;
            dst.ngm = tmpl.ngm; dst.ngms = tmpl.ngms; dst.gstart = tmpl.gstart; dst.ngl = tmpl.ngl;
            dst.nat = tmpl.nat; dst.nsp = tmpl.nsp; dst.nspin = tmpl.nspin; dst.npol = tmpl.npol;
            dst.domag = tmpl.domag; dst.noncolin = tmpl.noncolin; dst.lspinorb = tmpl.lspinorb;
            dst.okvan = tmpl.okvan; dst.gamma_only = tmpl.gamma_only; dst.doublegrid = tmpl.doublegrid;
            dst.nks = tmpl.nks; dst.npwx = tmpl.npwx; dst.nbnd = tmpl.nbnd; dst.nkb = tmpl.nkb; dst.nhm = tmpl.nhm;
            dst.lgauss = tmpl.lgauss; dst.ngauss = tmpl.ngauss; dst.niter = tmpl.niter; dst.nmix = tmpl.nmix;
            dst.nsym = tmpl.nsym; dst.iexch = tmpl.iexch; dst.icorr = tmpl.icorr;
            dst.igcx = tmpl.igcx; dst.igcc = tmpl.igcc; dst.is_hybrid = tmpl.is_hybrid;
            dst.colin_mag = tmpl.colin_mag; dst.lsign = tmpl.lsign;
            dst.alat = tmpl.alat; dst.omega = tmpl.omega; dst.tpiba = tmpl.tpiba; dst.tpiba2 = tmpl.tpiba2;
            dst.nelec = tmpl.nelec; dst.degauss = tmpl.degauss; dst.conv_thr = tmpl.conv_thr;
            dst.mixing_beta = tmpl.mixing_beta; dst.ewld = tmpl.ewld;
            dst.ecutwfc = tmpl.ecutwfc; dst.ecutrho = tmpl.ecutrho; dst.gcutm = tmpl.gcutm;
            memcpy(dst.at, tmpl.at, sizeof(dst.at));
            memcpy(dst.bg, tmpl.bg, sizeof(dst.bg));
            memcpy(dst.ux, tmpl.ux, sizeof(dst.ux));
            dst.ityp = tmpl.ityp; dst.nh = tmpl.nh; dst.ofsbeta = tmpl.ofsbeta; dst.zv = tmpl.zv;
            dst.tau = tmpl.tau;
            dst.ngk = tmpl.ngk; dst.isk = tmpl.isk; dst.wk = tmpl.wk;
            dst.vltot = tmpl.vltot; dst.rho_core = tmpl.rho_core; dst.rhog_core = tmpl.rhog_core;
            dst.rho_r = tmpl.rho_r; dst.rho_g = tmpl.rho_g;
            dst.deeq_nc = tmpl.deeq_nc; dst.deeq = tmpl.deeq;
            if (i == 0) {
                dst.g = tmpl.g; dst.gg = tmpl.gg; dst.g_idx3d = tmpl.g_idx3d; dst.g_idx3d_s = tmpl.g_idx3d_s;
                dst.igk_k = tmpl.igk_k; dst.igk_idx3d = tmpl.igk_idx3d; dst.igk_idx3d_p = tmpl.igk_idx3d_p;
                dst.g2kin = tmpl.g2kin; dst.xk = tmpl.xk;
                dst.vkb_sp = tmpl.vkb_sp;
                // Copy shared static USPP & EXX tables onto systems[0]
                dst.lmaxq = tmpl.lmaxq; dst.nbetam = tmpl.nbetam; dst.nlx = tmpl.nlx;
                dst.nqxq = tmpl.nqxq; dst.nb_tri = tmpl.nb_tri; dst.nh_tri = tmpl.nh_tri;
                dst.mx_lpl = tmpl.mx_lpl; dst.ap_n1 = tmpl.ap_n1; dst.dq = tmpl.dq;
                dst.tvanp = tmpl.tvanp; dst.dvan = tmpl.dvan; dst.qq_nt = tmpl.qq_nt;
                dst.dvan_so = tmpl.dvan_so; dst.qq_so = tmpl.qq_so;
                dst.indv = tmpl.indv; dst.nhtol = tmpl.nhtol; dst.nhtolm = tmpl.nhtolm;
                dst.lpx = tmpl.lpx; dst.lpl = tmpl.lpl; dst.ap = tmpl.ap;
                dst.tab_qrad = tmpl.tab_qrad; dst.qgm0 = tmpl.qgm0;
                dst.nq1 = tmpl.nq1; dst.nq2 = tmpl.nq2; dst.nq3 = tmpl.nq3;
                dst.nqs = tmpl.nqs; dst.nkqs = tmpl.nkqs;
                dst.x_gamma_extrap = tmpl.x_gamma_extrap; dst.use_regularization = tmpl.use_regularization;
                dst.exx_fraction = tmpl.exx_fraction; dst.erfc_scrlen = tmpl.erfc_scrlen;
                dst.erf_scrlen = tmpl.erf_scrlen; dst.yukawa = tmpl.yukawa;
                dst.gau_scrlen = tmpl.gau_scrlen; dst.exxdiv = tmpl.exxdiv; dst.grid_factor = tmpl.grid_factor;
                dst.xkq = tmpl.xkq; dst.index_xkq = tmpl.index_xkq; dst.index_xk = tmpl.index_xk;
                dst.index_sym = tmpl.index_sym; dst.rir = tmpl.rir; dst.d_spin = tmpl.d_spin;
                dst.irt = tmpl.irt; dst.d1 = tmpl.d1; dst.d2 = tmpl.d2; dst.d3 = tmpl.d3;
            }
            if (tau_batch_h != nullptr) {
                memcpy(dst.tau.data(), tau_batch_h + (size_t)i * nat * 3, (size_t)nat * 3 * sizeof(double));
                if (disable_sym_on_disp) dst.nsym = 1;
            }
            if (angles_batch_h != nullptr && disable_sym_on_disp) {
                dst.nsym = 1;
            }
            if (dst.nsym > 1) {
                dst.sym_irot_g = tmpl.sym_irot_g;
                dst.sym_phase = tmpl.sym_phase;
                dst.sym_mag_mat = tmpl.sym_mag_mat;
                dst.sym_trev = tmpl.sym_trev;
                dst.sym_invs = tmpl.sym_invs;
            }
        }

        // Batch-recompute vltot, rho_core, rhog_core on GPU in ONE batched cuFFT call!
        if (tau_batch_h != nullptr) {
            double* g_d = (double*)d_g.ensure((size_t)ngm * 3 * sizeof(double));
            int* g_idx3d_d = (int*)d_g_idx3d.ensure((size_t)ngm * sizeof(int));
            int* igtongl_d = (int*)d_igtongl.ensure((size_t)ngm * sizeof(int));
            int* ityp_d = (int*)d_ityp.ensure((size_t)nat * sizeof(int));
            int* nlcc_d = (int*)d_nlcc.ensure((size_t)nsp * sizeof(int));
            double* vloc_at_d = (double*)d_vloc_at.ensure((size_t)nsp * ngl * sizeof(double));
            double* rhocg_at_d = (double*)d_rhocg_at.ensure((size_t)nsp * ngl * sizeof(double));
            double* tau_d = (double*)d_tau.ensure((size_t)N * nat * 3 * sizeof(double));

            CUDA_CHECK(cudaMemcpy(g_d, tmpl.g.data(), (size_t)ngm * 3 * sizeof(double), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(g_idx3d_d, tmpl.g_idx3d.data(), (size_t)ngm * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(igtongl_d, tmpl.igtongl.data(), (size_t)ngm * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(ityp_d, tmpl.ityp.data(), (size_t)nat * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(nlcc_d, tmpl.nlcc_flag.data(), (size_t)nsp * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(vloc_at_d, tmpl.vloc_at.data(), (size_t)nsp * ngl * sizeof(double), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(rhocg_at_d, tmpl.rhocg_at.data(), (size_t)nsp * ngl * sizeof(double), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(tau_d, tau_batch_h, (size_t)N * nat * 3 * sizeof(double), cudaMemcpyHostToDevice));

            // Chunk N to keep FFT buffer reasonable
            int chunk = std::max(1, std::min(N, (int)((512ULL * 1024ULL * 1024ULL) / ((size_t)nnr * 2ULL * sizeof(double2)))));
            double2* vltot_fft = (double2*)d_fft_buf.ensure((size_t)chunk * nnr * sizeof(double2));
            double2* rhoc_fft = (double2*)d_vh_fft.ensure((size_t)chunk * nnr * sizeof(double2));
            double2* rhog_c_d = (double2*)d_rhog_core.ensure((size_t)chunk * ngm * sizeof(double2));
            double* real_tmp = (double*)d_vltot.ensure((size_t)chunk * nnr * sizeof(double));

            for (int i0 = 0; i0 < N; i0 += chunk) {
                int nc = std::min(chunk, N - i0);
                CUDA_CHECK(cudaMemset(vltot_fft, 0, (size_t)nc * nnr * sizeof(double2)));
                CUDA_CHECK(cudaMemset(rhoc_fft, 0, (size_t)nc * nnr * sizeof(double2)));
                k_batched_perturb_vltot_rhoc<<<(int)(((long long)nc * ngm + 255) / 256), 256>>>(
                    nc, ngm, nnr, nat, nsp, ngl, g_d, g_idx3d_d, igtongl_d, ityp_d, nlcc_d,
                    vloc_at_d, rhocg_at_d, tau_d + (size_t)i0 * nat * 3,
                    vltot_fft, rhog_c_d, rhoc_fft);
                cufftHandle plan = get_plan3d(nr1, nr2, nr3, nc);
                CUFFT_CHECK_VOID(cufftExecZ2Z(plan, (cufftDoubleComplex*)vltot_fft, (cufftDoubleComplex*)vltot_fft, CUFFT_INVERSE));
                CUFFT_CHECK_VOID(cufftExecZ2Z(plan, (cufftDoubleComplex*)rhoc_fft, (cufftDoubleComplex*)rhoc_fft, CUFFT_INVERSE));

                k_batched_cpx_to_real<<<(int)(((long long)nc * nnr + 255) / 256), 256>>>(nc, nnr, vltot_fft, real_tmp);
                std::vector<double> vl_h((size_t)nc * nnr);
                CUDA_CHECK(cudaMemcpy(vl_h.data(), real_tmp, vl_h.size() * sizeof(double), cudaMemcpyDeviceToHost));

                k_batched_cpx_to_real<<<(int)(((long long)nc * nnr + 255) / 256), 256>>>(nc, nnr, rhoc_fft, real_tmp);
                std::vector<double> rc_h((size_t)nc * nnr);
                CUDA_CHECK(cudaMemcpy(rc_h.data(), real_tmp, rc_h.size() * sizeof(double), cudaMemcpyDeviceToHost));

                std::vector<double2> rgc_h((size_t)nc * ngm);
                CUDA_CHECK(cudaMemcpy(rgc_h.data(), rhog_c_d, rgc_h.size() * sizeof(double2), cudaMemcpyDeviceToHost));

                for (int c = 0; c < nc; ++c) {
                    auto& dst = out_systems[i0 + c];
                    memcpy(dst.vltot.data(), vl_h.data() + (size_t)c * nnr, (size_t)nnr * sizeof(double));
                    memcpy(dst.rho_core.data(), rc_h.data() + (size_t)c * nnr, (size_t)nnr * sizeof(double));
                    memcpy(dst.rhog_core.data(), rgc_h.data() + (size_t)c * ngm, (size_t)ngm * sizeof(double2));
                    dst.ewld = compute_ewald_host(
                        dst.alat, dst.omega, dst.tpiba2, dst.gcutm, dst.gstart,
                        dst.nat, dst.nsp, dst.ngm, dst.ityp.data(), dst.zv.data(),
                        dst.at, dst.bg, dst.tau.data(), tmpl.g.data(), tmpl.gg.data());
                }
            }
        }

        // Batch-rotate initial magnetization direction on GPU (if noncollinear + angles provided)
        if (angles_batch_h != nullptr && nspin == 4 && tmpl.domag) {
            double* tmpl_rr_d = (double*)d_tmpl_rho_r.ensure((size_t)4 * nnr * sizeof(double));
            int* g_idx3d_d = (int*)d_g_idx3d.ensure((size_t)ngm * sizeof(int));
            double* ang_d = (double*)d_angles.ensure((size_t)N * 2 * sizeof(double));
            CUDA_CHECK(cudaMemcpy(tmpl_rr_d, tmpl.rho_r.data(), (size_t)4 * nnr * sizeof(double), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(g_idx3d_d, tmpl.g_idx3d.data(), (size_t)ngm * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(ang_d, angles_batch_h, (size_t)N * 2 * sizeof(double), cudaMemcpyHostToDevice));

            int chunk = std::max(1, std::min(N, (int)((512ULL * 1024ULL * 1024ULL) / ((size_t)4 * nnr * sizeof(double2)))));
            double* rr_c_d = (double*)d_rho_in_r.ensure((size_t)chunk * 4 * nnr * sizeof(double));
            double2* rfft = (double2*)d_fft_buf.ensure((size_t)chunk * 4 * nnr * sizeof(double2));
            double2* rg_c_d = (double2*)d_rho_in_g.ensure((size_t)chunk * 4 * ngm * sizeof(double2));
            double inv_N = 1.0 / (double)nnr;

            for (int i0 = 0; i0 < N; i0 += chunk) {
                int nc = std::min(chunk, N - i0);
                k_batched_rotate_init_mag<<<(int)(((long long)nc * nnr + 255) / 256), 256>>>(
                    nc, nnr, tmpl_rr_d, ang_d + 2 * i0, rr_c_d);
                k_batched_pack_real_to_cpx<<<(int)(((long long)nc * 4 * nnr + 255) / 256), 256>>>(nc * 4, nnr, rr_c_d, rfft);
                cufftHandle plan = get_plan3d(nr1, nr2, nr3, nc * 4);
                CUFFT_CHECK_VOID(cufftExecZ2Z(plan, (cufftDoubleComplex*)rfft, (cufftDoubleComplex*)rfft, CUFFT_FORWARD));
                k_batched_extract_rhog<<<(int)(((long long)nc * 4 * ngm + 255) / 256), 256>>>(
                    nc * 4, ngm, nnr, inv_N, g_idx3d_d, rfft, rg_c_d);

                std::vector<double> rr_h((size_t)nc * 4 * nnr);
                std::vector<double2> rg_h((size_t)nc * 4 * ngm);
                CUDA_CHECK(cudaMemcpy(rr_h.data(), rr_c_d, rr_h.size() * sizeof(double), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(rg_h.data(), rg_c_d, rg_h.size() * sizeof(double2), cudaMemcpyDeviceToHost));
                for (int c = 0; c < nc; ++c) {
                    memcpy(out_systems[i0 + c].rho_r.data(), rr_h.data() + (size_t)c * 4 * nnr, (size_t)4 * nnr * sizeof(double));
                    memcpy(out_systems[i0 + c].rho_g.data(), rg_h.data() + (size_t)c * 4 * ngm, (size_t)4 * ngm * sizeof(double2));
                    double th = angles_batch_h[2 * (i0 + c) + 0];
                    double ph = angles_batch_h[2 * (i0 + c) + 1];
                    out_systems[i0 + c].lsign = 1;
                    out_systems[i0 + c].ux[0] = sin(th) * cos(ph);
                    out_systems[i0 + c].ux[1] = sin(th) * sin(ph);
                    out_systems[i0 + c].ux[2] = cos(th);
                }
            }
        }
        return 0;
    }
#include "vyvanse_batched_dfpt_driver.cuh"
#include "vyvanse_batched_forces_driver.cuh"
};

}  // namespace vyv_batch

// ============================================================================
// 5. C ABI for Python ctypes / Multi-GPU Pool Integration
// ============================================================================
extern "C" {

void* vyvanse_batch_create(int gpu_id) {
    return static_cast<void*>(new vyv_batch::BatchedGPUEngine(gpu_id));
}

void vyvanse_batch_destroy(void* handle) {
    delete static_cast<vyv_batch::BatchedGPUEngine*>(handle);
}

// Run N_total VYV1 binary state files on 1 GPU with true batch width B and InFlight hot-swapping
int vyvanse_batch_run_files(
    void* handle,
    int N_total,
    const char** vyv_paths,
    int batch_width_B,
    int max_scf_iter,
    int shared_template_mode,
    const int* fft_box,      // [6] common (nr1, nr2, nr3, nr1s, nr2s, nr3s) for this batch
    int* out_converged,
    int* out_scf_iters,
    double* out_etot_ry,
    double* out_ef_ev,
    double* out_dr2,
    double* out_mag_xyz_abs, // [N_total * 4]
    double* out_wall_s,
    double* out_forces       // [N_total * nat * 3] Ry/bohr, or nullptr to skip forces
) {
    auto* eng = static_cast<vyv_batch::BatchedGPUEngine*>(handle);
    if (!eng || N_total <= 0) return -1;

    std::vector<vyv_batch::HostSystemState> systems(N_total);
    std::vector<char> loaded(N_total, 0);
    vyv_batch::parallel_for(N_total, [&](int i) {
        loaded[i] = vyv_batch::load_vyv1_file(vyv_paths[i], systems[i]);
    });
    for (int i = 0; i < N_total; ++i) {
        if (!loaded[i]) {
            fprintf(stderr, "[vyv_batch] Failed to load VYV1 file: %s\n", vyv_paths[i]);
            return -2;
        }
    }

    int rc = eng->regrid_systems(systems, fft_box);
    if (rc != 0) return rc;

    std::vector<vyv_batch::ResultRecord> recs;
    rc = eng->run_inflight_batch(N_total, batch_width_B, max_scf_iter, systems,
                                     shared_template_mode != 0, recs, nullptr, out_forces != nullptr);
    if (rc != 0) return rc;

    for (int i = 0; i < N_total; ++i) {
        out_converged[i] = recs[i].converged;
        out_scf_iters[i] = recs[i].scf_iters;
        out_etot_ry[i] = recs[i].etot_ry;
        out_ef_ev[i] = recs[i].ef_ev;
        out_dr2[i] = recs[i].dr2;
        out_mag_xyz_abs[4 * i + 0] = recs[i].mag_x;
        out_mag_xyz_abs[4 * i + 1] = recs[i].mag_y;
        out_mag_xyz_abs[4 * i + 2] = recs[i].mag_z;
        out_mag_xyz_abs[4 * i + 3] = recs[i].abs_mag;
        out_wall_s[i] = recs[i].wall_s;
        if (out_forces) std::copy(recs[i].force.begin(), recs[i].force.end(), out_forces + (size_t)i * recs[i].force.size());
    }
    return 0;
}

// TorchSim-style Batched Perturbation + InFlight SCF:
// Loads ONE VYV1 template, generates N displaced / spin-rotated structures on GPU,
// and solves all N in true batch width B inside ONE CUDA context!
int vyvanse_batch_run_perturbed(
    void* handle,
    const char* template_vyv_path,
    int N_total,
    const double* tau_batch_alat,   // [N_total * nat * 3] or nullptr
    const double* angles_batch_rad, // [N_total * 2] or nullptr
    int disable_sym_on_disp,
    int batch_width_B,
    int max_scf_iter,
    int* out_converged,
    int* out_scf_iters,
    double* out_etot_ry,
    double* out_ef_ev,
    double* out_dr2,
    double* out_mag_xyz_abs,
    double* out_wall_s,
    double* out_setup_s,
    double* out_forces              // [N_total * nat * 3] Ry/bohr, or nullptr to skip forces
) {
    auto* eng = static_cast<vyv_batch::BatchedGPUEngine*>(handle);
    if (!eng || N_total <= 0) return -1;

    auto t0 = std::chrono::steady_clock::now();
    vyv_batch::HostSystemState tmpl;
    if (!vyv_batch::load_vyv1_file(template_vyv_path, tmpl)) {
        fprintf(stderr, "[vyv_batch] Failed to load template VYV1 file: %s\n", template_vyv_path);
        return -2;
    }
    std::vector<vyv_batch::HostSystemState> systems;
    int rc = eng->generate_perturbed_systems(tmpl, N_total, tau_batch_alat, angles_batch_rad,
                                             disable_sym_on_disp, systems);
    if (rc != 0) return rc;
    if (out_setup_s) {
        *out_setup_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }

    std::vector<vyv_batch::ResultRecord> recs;
    rc = eng->run_inflight_batch(N_total, batch_width_B, max_scf_iter, systems, true, recs, &tmpl, out_forces != nullptr);
    if (rc != 0) return rc;

    for (int i = 0; i < N_total; ++i) {
        out_converged[i] = recs[i].converged;
        out_scf_iters[i] = recs[i].scf_iters;
        out_etot_ry[i] = recs[i].etot_ry;
        out_ef_ev[i] = recs[i].ef_ev;
        out_dr2[i] = recs[i].dr2;
        out_mag_xyz_abs[4 * i + 0] = recs[i].mag_x;
        out_mag_xyz_abs[4 * i + 1] = recs[i].mag_y;
        out_mag_xyz_abs[4 * i + 2] = recs[i].mag_z;
        out_mag_xyz_abs[4 * i + 3] = recs[i].abs_mag;
        out_wall_s[i] = recs[i].wall_s;
        if (out_forces) std::copy(recs[i].force.begin(), recs[i].force.end(), out_forces + (size_t)i * recs[i].force.size());
    }
    return 0;
}

// Batched-B Phonon DFPT & Macroscopic Dielectric Tensor (epsil = .true.):
// Solves n_q q-points x 3*nat modes SIMULTANEOUSLY in ONE GPU batch!
int vyvanse_batch_run_phonon_dfpt(
    void* handle,
    const char* vyv_path,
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
    auto* eng = static_cast<vyv_batch::BatchedGPUEngine*>(handle);
    if (!eng || !vyv_path || n_q <= 0) return -1;
    vyv_batch::HostSystemState tmpl;
    if (!vyv_batch::load_vyv1_file(vyv_path, tmpl)) {
        fprintf(stderr, "[vyv_dfpt] Failed to load VYV3 file: %s\n", vyv_path);
        return -2;
    }
    return eng->run_phonon_dfpt_batch(
        tmpl, n_q, q_cart_tpiba, do_epsil, tr2_ph,
        out_converged, out_iters, out_freqs_cm1, out_eps_inf, out_wall_s);
}

}  // extern "C"
