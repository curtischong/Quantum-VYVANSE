// Smooth Variational Signed-Projection Multicollinear PBE (MC-PBE)
// + Exact Analytic Linear-Response Kernel (dV_xc / drho * delta_rho) via FP64 Dual-Jet AD.
//
// Zero non-analytic |m| -> 0 cusp; strictly C^infinity on the open PSD cone n > |m|.
// Consumes Quantum ESPRESSO's native column-major SoA arrays directly on GPU/CPU:
//   rho(nr, 4)        : [n, mx, my, mz] in e/bohr^3
//   rho_core(nr)      : NLCC core density in e/bohr^3 (may be nullptr)
//   grho(3, nr, 4)    : grad_j(n+core, mx, my, mz), j=0..2
// Outputs (in Rydberg):
//   ex_out(nr)        : energy density e_xc(r) in Ry/bohr^3 (integrate * dV for E_xc in Ry)
//   v_out(nr, 4)      : local potential partial derivatives df/d(rho_k) in Ry
//   h_out(3, nr, 4)   : gradient derivatives df/d(grad_j rho_k) in Ry*bohr
//   Final potential: V_xc(r, k) = v_out(r, k) - div_j h_out(j, r, k).
//
// Linear response (dV_xc / drho)[rho0] * drho:
//   dv_out(nr, 4)     : exact analytic delta(df/d(rho_k)) in Ry
//   dh_out(3, nr, 4)  : exact analytic delta(df/d(grad_j rho_k)) in Ry*bohr
//   Final response: dV_xc(r, k) = dv_out(r, k) - div_j dh_out(j, r, k).

#include <cmath>
#include <cstdint>
#include <cstdio>

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#define HD __host__ __device__ __forceinline__
#else
#define HD inline
#endif

namespace qe_mcpbe {

constexpr double PI = 3.141592653589793238462643383279502884;
constexpr double DENS_FLOOR = 2.0e-12;

// ---------------------------------------------------------------------------
// 1. Scalar Dual Number for Exact Analytic Fréchet Derivative (dV_xc/drho . drho)
// ---------------------------------------------------------------------------
struct Dual {
    double v;  // primal value
    double d;  // directional tangent along delta_rho
    HD Dual(double val = 0.0, double dot = 0.0) : v(val), d(dot) {}
};

HD Dual operator+(Dual a, Dual b) { return Dual(a.v + b.v, a.d + b.d); }
HD Dual operator-(Dual a) { return Dual(-a.v, -a.d); }
HD Dual operator-(Dual a, Dual b) { return Dual(a.v - b.v, a.d - b.d); }
HD Dual operator*(Dual a, Dual b) { return Dual(a.v * b.v, a.d * b.v + a.v * b.d); }
HD Dual operator/(Dual a, Dual b) {
    double inv = 1.0 / b.v;
    return Dual(a.v * inv, (a.d - a.v * inv * b.d) * inv);
}
HD Dual operator+(Dual a, double b) { return Dual(a.v + b, a.d); }
HD Dual operator+(double a, Dual b) { return Dual(a + b.v, b.d); }
HD Dual operator-(Dual a, double b) { return Dual(a.v - b, a.d); }
HD Dual operator-(double a, Dual b) { return Dual(a - b.v, -b.d); }
HD Dual operator*(Dual a, double b) { return Dual(a.v * b, a.d * b); }
HD Dual operator*(double a, Dual b) { return Dual(a * b.v, a * b.d); }
HD Dual operator/(Dual a, double b) { return Dual(a.v / b, a.d / b); }
HD Dual operator/(double a, Dual b) {
    double inv = 1.0 / b.v;
    return Dual(a * inv, -a * inv * inv * b.d);
}

HD double s_pow(double x, double p) { return pow(x, p); }
HD Dual s_pow(Dual a, double p) {
    double val = pow(a.v, p);
    return Dual(val, (p * val / a.v) * a.d);
}
HD double s_log1p(double x) { return log1p(x); }
HD Dual s_log1p(Dual a) { return Dual(log1p(a.v), a.d / (1.0 + a.v)); }
HD double s_expm1(double x) { return expm1(x); }
HD Dual s_expm1(Dual a) { return Dual(expm1(a.v), exp(a.v) * a.d); }
HD double s_exp(double x) { return exp(x); }
HD Dual s_exp(Dual a) { double e = exp(a.v); return Dual(e, e * a.d); }

// ---------------------------------------------------------------------------
// 2. Templated Mixed-Directional Jet J<T, D> (exact variational MC-PBE AD)
//    v: f, t: df/d_eps (MC scale), g[i]: df/dx_i, h[i]: d^2f/(d_eps dx_i)
// ---------------------------------------------------------------------------
template <typename T, int D>
struct Jet {
    T v, t;
    T g[D], h[D];
    HD Jet(T val = T(0.0), T tan = T(0.0)) : v(val), t(tan) {
        for (int i = 0; i < D; ++i) { g[i] = T(0.0); h[i] = T(0.0); }
    }
    HD static Jet var(T val, T tan, int j) {
        Jet a(val, tan);
        a.g[j] = T(1.0);
        return a;
    }
};

template <typename T, int D>
HD Jet<T, D> operator+(const Jet<T, D>& a, const Jet<T, D>& b) {
    Jet<T, D> r(a.v + b.v, a.t + b.t);
    for (int i = 0; i < D; ++i) { r.g[i] = a.g[i] + b.g[i]; r.h[i] = a.h[i] + b.h[i]; }
    return r;
}
template <typename T, int D>
HD Jet<T, D> operator-(const Jet<T, D>& a) {
    Jet<T, D> r(-a.v, -a.t);
    for (int i = 0; i < D; ++i) { r.g[i] = -a.g[i]; r.h[i] = -a.h[i]; }
    return r;
}
template <typename T, int D>
HD Jet<T, D> operator-(const Jet<T, D>& a, const Jet<T, D>& b) { return a + (-b); }

template <typename T, int D>
HD Jet<T, D> operator*(const Jet<T, D>& a, const Jet<T, D>& b) {
    Jet<T, D> r(a.v * b.v, a.t * b.v + a.v * b.t);
    for (int i = 0; i < D; ++i) {
        r.g[i] = a.g[i] * b.v + a.v * b.g[i];
        r.h[i] = a.h[i] * b.v + a.g[i] * b.t + a.t * b.g[i] + a.v * b.h[i];
    }
    return r;
}

template <typename T, int D>
HD Jet<T, D> unary_j(const Jet<T, D>& a, T v, T f, T ff) {
    Jet<T, D> r(v, f * a.t);
    for (int i = 0; i < D; ++i) {
        r.g[i] = f * a.g[i];
        r.h[i] = f * a.h[i] + ff * a.t * a.g[i];
    }
    return r;
}

template <typename T, int D>
HD Jet<T, D> pw_j(const Jet<T, D>& a, double p) {
    T val = s_pow(a.v, p);
    T inv = T(1.0) / a.v;
    return unary_j(a, val, (p * val) * inv, (p * (p - 1.0) * val) * inv * inv);
}

template <typename T, int D>
HD Jet<T, D> operator/(const Jet<T, D>& a, const Jet<T, D>& b) {
    return a * pw_j(b, -1.0);
}

template <typename T, int D> HD Jet<T, D> operator+(const Jet<T, D>& a, double b) { return a + Jet<T, D>(T(b)); }
template <typename T, int D> HD Jet<T, D> operator+(double a, const Jet<T, D>& b) { return Jet<T, D>(T(a)) + b; }
template <typename T, int D> HD Jet<T, D> operator-(const Jet<T, D>& a, double b) { return a - Jet<T, D>(T(b)); }
template <typename T, int D> HD Jet<T, D> operator-(double a, const Jet<T, D>& b) { return Jet<T, D>(T(a)) - b; }
template <typename T, int D> HD Jet<T, D> operator*(const Jet<T, D>& a, double b) { return a * Jet<T, D>(T(b)); }
template <typename T, int D> HD Jet<T, D> operator*(double a, const Jet<T, D>& b) { return Jet<T, D>(T(a)) * b; }
template <typename T, int D> HD Jet<T, D> operator/(const Jet<T, D>& a, double b) { return a * (1.0 / b); }
template <typename T, int D> HD Jet<T, D> operator/(double a, const Jet<T, D>& b) { return Jet<T, D>(T(a)) / b; }

template <typename T, int D>
HD Jet<T, D> log1p_j(const Jet<T, D>& a) {
    T v1 = T(1.0) + a.v;
    T inv = T(1.0) / v1;
    return unary_j(a, s_log1p(a.v), inv, -inv * inv);
}

template <typename T, int D>
HD Jet<T, D> expm1_j(const Jet<T, D>& a) {
    T ev = s_exp(a.v);
    return unary_j(a, s_expm1(a.v), ev, ev);
}

template <typename T, int D>
HD Jet<T, D> pw92(const Jet<T, D>& rs, double A, double a, double b1, double b2, double b3, double b4) {
    auto den = (2.0 * A) * (b1 * pw_j(rs, 0.5) + b2 * rs + b3 * pw_j(rs, 1.5) + b4 * (rs * rs));
    return (-2.0 * A) * (1.0 + a * rs) * log1p_j(1.0 / den);
}

template <typename T>
HD Jet<T, 3> pbe_corr(const Jet<T, 3>& n, const Jet<T, 3>& z, const Jet<T, 3>& s) {
    auto rs = pw_j((3.0 / (4.0 * PI)) / n, 1.0 / 3.0);
    auto e0 = pw92(rs, 0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294);
    auto e1 = pw92(rs, 0.01554535, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517);
    auto ac = -pw92(rs, 0.0168869, 0.11125, 10.357, 3.6231, 0.88026, 0.49671);
    const double c = 0.5198420997897463295344212145565;  // 2^(4/3) - 2
    auto f = (pw_j(1.0 + z, 4.0 / 3.0) + pw_j(1.0 - z, 4.0 / 3.0) - 2.0) / c;
    const double fpp = 8.0 / (9.0 * c);
    auto z2 = z * z;
    auto z4 = z2 * z2;
    auto ec = e0 + ac * f * (1.0 - z4) / fpp + (e1 - e0) * f * z4;
    const double gamma = 0.0310906908696548950349408637127;  // (1 - ln 2)/pi^2
    const double beta = 0.06672455060314922;
    auto phi = (pw_j(1.0 + z, 2.0 / 3.0) + pw_j(1.0 - z, 2.0 / 3.0)) * 0.5;
    auto phi2 = phi * phi;
    auto phi3 = phi2 * phi;
    auto kf = pw_j((3.0 * PI * PI) * n, 1.0 / 3.0);
    auto ks2 = (4.0 / PI) * kf;
    auto t = s / (4.0 * phi2 * ks2 * (n * n));
    auto A = (beta / gamma) / expm1_j((-ec) / (gamma * phi3));
    auto at = A * t;
    auto H = gamma * phi3 * log1p_j((beta / gamma) * t * (1.0 + at) / (1.0 + at + at * at));
    return n * (ec + H);
}

template <typename T>
HD Jet<T, 2> pbe_exch(const Jet<T, 2>& n, const Jet<T, 2>& sigma) {
    const double C = 0.930525736349100025002010218071667;    // 0.75 * (6/pi)^(1/3)
    const double mu = 0.2195149727645171;
    const double kappa = 0.804;
    const double den_c = 4.0 * 15.16102935613332908605;    // 4 * (6*pi^2)^(2/3)
    auto s = sigma / (den_c * pw_j(n, 8.0 / 3.0));
    return (-C) * pw_j(n, 4.0 / 3.0) * (1.0 + kappa - kappa / (1.0 + (mu / kappa) * s));
}

template <typename T>
HD void voxel_eval(const T x[16], const double* dirs, int nd, double mc, T out[17]) {
    for (int i = 0; i < 17; ++i) out[i] = T(0.0);
    T N = x[0];
    T sn = x[4] * x[4] + x[8] * x[8] + x[12] * x[12];
    for (int a = 0; a < nd; ++a) {
        const double* e = dirs + 4 * a;
        const double w = 2.0 * e[3];  // Hartree -> Ry
        T s = e[0] * x[1] + e[1] * x[2] + e[2] * x[3];
        T gs[3];
        for (int j = 0; j < 3; ++j) {
            gs[j] = e[0] * x[5 + 4 * j] + e[1] * x[6 + 4 * j] + e[2] * x[7 + 4 * j];
        }
        T z = s / N;
        auto c = pbe_corr(
            Jet<T, 3>::var(N, T(0.0), 0),
            Jet<T, 3>::var(z, mc * z, 1),
            Jet<T, 3>::var(sn, T(0.0), 2)
        );
        T cz = (1.0 + mc) * c.g[1] + c.h[1];
        T E = c.v + c.t;
        T vN = c.g[0] + c.h[0] - cz * z / N;
        T vs = cz / N;
        T gn[3];
        T gss[3];
        for (int j = 0; j < 3; ++j) {
            gn[j] = 2.0 * (c.g[2] + c.h[2]) * x[4 + 4 * j];
            gss[j] = T(0.0);
        }
        for (int sign = -1; sign <= 1; sign += 2) {
            double sd = static_cast<double>(sign);
            T u = 0.5 * (N + sd * s);
            T du = (0.5 * sd * mc) * s;
            T gu[3], dgu[3];
            T sig = T(0.0), dsig = T(0.0);
            for (int j = 0; j < 3; ++j) {
                gu[j] = 0.5 * (x[4 + 4 * j] + sd * gs[j]);
                dgu[j] = (0.5 * sd * mc) * gs[j];
                sig = sig + gu[j] * gu[j];
                dsig = dsig + 2.0 * gu[j] * dgu[j];
            }
            auto f = pbe_exch(Jet<T, 2>::var(u, du, 0), Jet<T, 2>::var(sig, dsig, 1));
            E = E + f.v + f.t;
            vN = vN + 0.5 * (f.g[0] + f.h[0]);
            vs = vs + (0.5 * sd) * ((1.0 + mc) * f.g[0] + f.h[0]);
            for (int j = 0; j < 3; ++j) {
                T A = (f.g[1] + f.h[1]) * gu[j] + f.g[1] * dgu[j];
                gn[j] = gn[j] + A;
                gss[j] = gss[j] + sd * (A + mc * f.g[1] * gu[j]);
            }
        }
        out[0] = out[0] + w * E;
        out[1] = out[1] + w * vN;
        out[2] = out[2] + (w * e[0]) * vs;
        out[3] = out[3] + (w * e[1]) * vs;
        out[4] = out[4] + (w * e[2]) * vs;
        for (int j = 0; j < 3; ++j) {
            out[5 + 4 * j] = out[5 + 4 * j] + w * gn[j];
            out[6 + 4 * j] = out[6 + 4 * j] + (w * e[0]) * gss[j];
            out[7 + 4 * j] = out[7 + 4 * j] + (w * e[1]) * gss[j];
            out[8 + 4 * j] = out[8 + 4 * j] + (w * e[2]) * gss[j];
        }
    }
}

// Guard tiny Gibbs-ringing excursions outside PSD cone during early SCF
HD int sanitize_psd(double& N, double& mx, double& my, double& mz) {
    int clamped = 0;
    if (N < DENS_FLOOR) {
        N = DENS_FLOOR;
        clamped = 1;
    }
    double m2 = mx * mx + my * my + mz * mz;
    double m_lim = (1.0 - 1.0e-7) * N;
    if (m2 > m_lim * m_lim) {
        double scale = m_lim / sqrt(m2);
        mx *= scale;
        my *= scale;
        mz *= scale;
        clamped = 1;
    }
    return clamped;
}

#if defined(__CUDACC__)
__global__ void k_mc_pbe_eval(
    int nr, const double* __restrict__ rho, const double* __restrict__ rho_core,
    const double* __restrict__ grho, const double* __restrict__ dirs, int nd, double mc,
    double* __restrict__ ex_out, double* __restrict__ v_out, double* __restrict__ h_out,
    int* __restrict__ n_clamped
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nr) return;
    double x[16];
    double c = (rho_core != nullptr) ? rho_core[i] : 0.0;
    x[0] = rho[i] + c + DENS_FLOOR;
    x[1] = rho[i + 1LL * nr];
    x[2] = rho[i + 2LL * nr];
    x[3] = rho[i + 3LL * nr];
    int cl = sanitize_psd(x[0], x[1], x[2], x[3]);
    if (cl && n_clamped != nullptr) atomicAdd(n_clamped, 1);
    for (int k = 0; k < 4; ++k) {
        const double* gcol = grho + 3LL * (i + static_cast<long long>(k) * nr);
        x[4 + k]  = gcol[0];
        x[8 + k]  = gcol[1];
        x[12 + k] = gcol[2];
    }
    double y[17];
    voxel_eval<double>(x, dirs, nd, mc, y);
    ex_out[i] = y[0];
    for (int k = 0; k < 4; ++k) {
        v_out[i + static_cast<long long>(k) * nr] = y[1 + k];
        double* hcol = h_out + 3LL * (i + static_cast<long long>(k) * nr);
        hcol[0] = y[5 + k];
        hcol[1] = y[9 + k];
        hcol[2] = y[13 + k];
    }
}

__global__ void k_mc_pbe_kernel(
    int nr,
    const double* __restrict__ rho0, const double* __restrict__ rho_core,
    const double* __restrict__ grho0,
    const double* __restrict__ drho, const double* __restrict__ dgrho,
    const double* __restrict__ dirs, int nd, double mc,
    double* __restrict__ dv_out, double* __restrict__ dh_out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nr) return;
    double n0 = rho0[i] + ((rho_core != nullptr) ? rho_core[i] : 0.0) + DENS_FLOOR;
    double m0x = rho0[i + 1LL * nr];
    double m0y = rho0[i + 2LL * nr];
    double m0z = rho0[i + 3LL * nr];
    sanitize_psd(n0, m0x, m0y, m0z);

    Dual x[16];
    x[0] = Dual(n0,  drho[i]);
    x[1] = Dual(m0x, drho[i + 1LL * nr]);
    x[2] = Dual(m0y, drho[i + 2LL * nr]);
    x[3] = Dual(m0z, drho[i + 3LL * nr]);
    for (int k = 0; k < 4; ++k) {
        const double* g0 = grho0 + 3LL * (i + static_cast<long long>(k) * nr);
        const double* dg = dgrho + 3LL * (i + static_cast<long long>(k) * nr);
        x[4 + k]  = Dual(g0[0], dg[0]);
        x[8 + k]  = Dual(g0[1], dg[1]);
        x[12 + k] = Dual(g0[2], dg[2]);
    }
    Dual y[17];
    voxel_eval<Dual>(x, dirs, nd, mc, y);
    for (int k = 0; k < 4; ++k) {
        dv_out[i + static_cast<long long>(k) * nr] = y[1 + k].d;
        double* dhcol = dh_out + 3LL * (i + static_cast<long long>(k) * nr);
        dhcol[0] = y[5 + k].d;
        dhcol[1] = y[9 + k].d;
        dhcol[2] = y[13 + k].d;
    }
}
#endif

// Cached Gauss-Legendre / uniform-azimuth hemisphere quadrature on host & device
static int g_cached_order = -1;
static int g_cached_nd = 0;
static double* g_dirs_host = nullptr;
#if defined(__CUDACC__)
static double* g_dirs_dev = nullptr;
#endif

// Exact n-point Gauss-Legendre nodes/weights on [-1, 1] via Newton-Raphson
static void gauss_legendre(int n, double* x_out, double* w_out) {
    int m = (n + 1) / 2;
    for (int i = 0; i < m; ++i) {
        double z = cos(PI * (i + 0.75) / (n + 0.5));
        double pp = 0.0;
        for (int it = 0; it < 64; ++it) {
            double p1 = 1.0, p2 = 0.0;
            for (int j = 1; j <= n; ++j) {
                double p3 = p2;
                p2 = p1;
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j;
            }
            pp = n * (z * p1 - p2) / (z * z - 1.0);
            double dz = p1 / pp;
            z -= dz;
            if (fabs(dz) < 1.0e-15) break;
        }
        x_out[i] = -z;
        x_out[n - 1 - i] = z;
        double w = 2.0 / ((1.0 - z * z) * pp * pp);
        w_out[i] = w;
        w_out[n - 1 - i] = w;
    }
}

static void ensure_dirs(int order) {
    if (order < 2) order = 2;
    if (order % 2 != 0) order += 1;
    if (order == g_cached_order && g_dirs_host != nullptr) return;
    if (g_dirs_host != nullptr) { delete[] g_dirs_host; g_dirs_host = nullptr; }
#if defined(__CUDACC__)
    if (g_dirs_dev != nullptr) { cudaFree(g_dirs_dev); g_dirs_dev = nullptr; }
#endif
    double* z = new double[order];
    double* w = new double[order];
    gauss_legendre(order, z, w);
    int half = order / 2;
    int nphi = 2 * order;
    int nd = half * nphi;
    g_dirs_host = new double[4 * nd];
    int idx = 0;
    for (int iz = half; iz < order; ++iz) {
        double t = z[iz];
        double r = sqrt(fmax(0.0, 1.0 - t * t));
        double wt = w[iz] / static_cast<double>(nphi);
        for (int ip = 0; ip < nphi; ++ip) {
            double phi = static_cast<double>(ip) * PI / static_cast<double>(order);
            g_dirs_host[4 * idx + 0] = r * cos(phi);
            g_dirs_host[4 * idx + 1] = r * sin(phi);
            g_dirs_host[4 * idx + 2] = t;
            g_dirs_host[4 * idx + 3] = wt;
            ++idx;
        }
    }
    delete[] z;
    delete[] w;
    g_cached_order = order;
    g_cached_nd = nd;
#if defined(__CUDACC__)
    cudaMalloc(&g_dirs_dev, static_cast<size_t>(4 * nd) * sizeof(double));
    cudaMemcpy(g_dirs_dev, g_dirs_host, static_cast<size_t>(4 * nd) * sizeof(double), cudaMemcpyHostToDevice);
#endif
}

}  // namespace qe_mcpbe

// ---------------------------------------------------------------------------
// 3. C / Fortran ISO_C_BINDING Entry Points
// ---------------------------------------------------------------------------
extern "C" {

void qe_mc_pbe_eval_host(
    int nr, const double* rho, const double* rho_core, const double* grho,
    int order, int mc_flag,
    double* ex_out, double* v_out, double* h_out, int* n_clamped_out
) {
    qe_mcpbe::ensure_dirs(order);
    const double* dirs = qe_mcpbe::g_dirs_host;
    const int nd = qe_mcpbe::g_cached_nd;
    const double mc = mc_flag ? 1.0 : 0.0;
    int clamped = 0;
    #pragma omp parallel for reduction(+:clamped) schedule(static)
    for (int i = 0; i < nr; ++i) {
        double x[16];
        double c = (rho_core != nullptr) ? rho_core[i] : 0.0;
        x[0] = rho[i] + c + qe_mcpbe::DENS_FLOOR;
        x[1] = rho[i + 1LL * nr];
        x[2] = rho[i + 2LL * nr];
        x[3] = rho[i + 3LL * nr];
        clamped += qe_mcpbe::sanitize_psd(x[0], x[1], x[2], x[3]);
        for (int k = 0; k < 4; ++k) {
            const double* gcol = grho + 3LL * (i + static_cast<long long>(k) * nr);
            x[4 + k]  = gcol[0];
            x[8 + k]  = gcol[1];
            x[12 + k] = gcol[2];
        }
        double y[17];
        qe_mcpbe::voxel_eval<double>(x, dirs, nd, mc, y);
        ex_out[i] = y[0];
        for (int k = 0; k < 4; ++k) {
            v_out[i + static_cast<long long>(k) * nr] = y[1 + k];
            double* hcol = h_out + 3LL * (i + static_cast<long long>(k) * nr);
            hcol[0] = y[5 + k];
            hcol[1] = y[9 + k];
            hcol[2] = y[13 + k];
        }
    }
    if (n_clamped_out != nullptr) *n_clamped_out = clamped;
}

void qe_mc_pbe_kernel_host(
    int nr, const double* rho0, const double* rho_core, const double* grho0,
    const double* drho, const double* dgrho,
    int order, int mc_flag,
    double* dv_out, double* dh_out
) {
    qe_mcpbe::ensure_dirs(order);
    const double* dirs = qe_mcpbe::g_dirs_host;
    const int nd = qe_mcpbe::g_cached_nd;
    const double mc = mc_flag ? 1.0 : 0.0;
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < nr; ++i) {
        double n0 = rho0[i] + ((rho_core != nullptr) ? rho_core[i] : 0.0) + qe_mcpbe::DENS_FLOOR;
        double m0x = rho0[i + 1LL * nr];
        double m0y = rho0[i + 2LL * nr];
        double m0z = rho0[i + 3LL * nr];
        qe_mcpbe::sanitize_psd(n0, m0x, m0y, m0z);
        qe_mcpbe::Dual x[16];
        x[0] = qe_mcpbe::Dual(n0,  drho[i]);
        x[1] = qe_mcpbe::Dual(m0x, drho[i + 1LL * nr]);
        x[2] = qe_mcpbe::Dual(m0y, drho[i + 2LL * nr]);
        x[3] = qe_mcpbe::Dual(m0z, drho[i + 3LL * nr]);
        for (int k = 0; k < 4; ++k) {
            const double* g0 = grho0 + 3LL * (i + static_cast<long long>(k) * nr);
            const double* dg = dgrho + 3LL * (i + static_cast<long long>(k) * nr);
            x[4 + k]  = qe_mcpbe::Dual(g0[0], dg[0]);
            x[8 + k]  = qe_mcpbe::Dual(g0[1], dg[1]);
            x[12 + k] = qe_mcpbe::Dual(g0[2], dg[2]);
        }
        qe_mcpbe::Dual y[17];
        qe_mcpbe::voxel_eval<qe_mcpbe::Dual>(x, dirs, nd, mc, y);
        for (int k = 0; k < 4; ++k) {
            dv_out[i + static_cast<long long>(k) * nr] = y[1 + k].d;
            double* dhcol = dh_out + 3LL * (i + static_cast<long long>(k) * nr);
            dhcol[0] = y[5 + k].d;
            dhcol[1] = y[9 + k].d;
            dhcol[2] = y[13 + k].d;
        }
    }
}

#if defined(__CUDACC__)
void qe_mc_pbe_eval_gpu(
    int nr, const double* rho_d, const double* rho_core_d, const double* grho_d,
    int order, int mc_flag,
    double* ex_out_d, double* v_out_d, double* h_out_d, int* n_clamped_host
) {
    qe_mcpbe::ensure_dirs(order);
    const int threads = 128;
    const int blocks = (nr + threads - 1) / threads;
    int* cl_d = nullptr;
    if (n_clamped_host != nullptr) {
        cudaMalloc(&cl_d, sizeof(int));
        cudaMemset(cl_d, 0, sizeof(int));
    }
    qe_mcpbe::k_mc_pbe_eval<<<blocks, threads>>>(
        nr, rho_d, rho_core_d, grho_d, qe_mcpbe::g_dirs_dev, qe_mcpbe::g_cached_nd,
        mc_flag ? 1.0 : 0.0, ex_out_d, v_out_d, h_out_d, cl_d
    );
    cudaDeviceSynchronize();
    if (n_clamped_host != nullptr) {
        cudaMemcpy(n_clamped_host, cl_d, sizeof(int), cudaMemcpyDeviceToHost);
        cudaFree(cl_d);
    }
}

void qe_mc_pbe_kernel_gpu(
    int nr, const double* rho0_d, const double* rho_core_d, const double* grho0_d,
    const double* drho_d, const double* dgrho_d,
    int order, int mc_flag,
    double* dv_out_d, double* dh_out_d
) {
    qe_mcpbe::ensure_dirs(order);
    const int threads = 128;
    const int blocks = (nr + threads - 1) / threads;
    qe_mcpbe::k_mc_pbe_kernel<<<blocks, threads>>>(
        nr, rho0_d, rho_core_d, grho0_d, drho_d, dgrho_d,
        qe_mcpbe::g_dirs_dev, qe_mcpbe::g_cached_nd, mc_flag ? 1.0 : 0.0,
        dv_out_d, dh_out_d
    );
    cudaDeviceSynchronize();
}
#endif

}  // extern "C"
