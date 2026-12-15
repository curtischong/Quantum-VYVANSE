// Standalone H100 microbenchmark V3:
// Hopper 228 KiB SRAM In-Place Mixed-Radix {2,3,4,5} Fused 2D-XY FFT + Spin Potential
// - Exact mixed-radix digit reversal absorbed into stick_xy_rev
// - Precomputed twiddle table in SRAM (zero sincos!)
// - Barrett fast integer division (__umulhi, zero hardware div/mod!)
// - Dual-spin fused butterflies (1 index + 1 twiddle load for BOTH spin-up and spin-down!)
// - Compile-time specialized radix-{2,3,4,5} + bank-conflict-free nx_pad!
#include <cuda_runtime.h>
#include <cufft.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <vector>
#include <algorithm>

#define CHECK_CUDA(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  printf("CUDA err %d (%s) at %s:%d\n", (int)e, cudaGetErrorString(e), __FILE__, __LINE__); fflush(stdout); exit(1); } } while(0)
#define CHECK_CUFFT(x) do { cufftResult e = (x); if (e != CUFFT_SUCCESS) { \
  printf("cuFFT err %d at %s:%d\n", (int)e, __FILE__, __LINE__); fflush(stdout); exit(1); } } while(0)

struct FastDiv {
    uint32_t d, mul, sh;
};
static FastDiv make_fastdiv(uint32_t d) {
    FastDiv fd{d, 0, 0};
    if (d <= 1) { fd.mul = 0; fd.sh = 0; return fd; }
    uint32_t l = 0;
    while ((1u << l) < d) ++l;
    // q = (x + ((umulhi(x, m) - x) >> 1)) ... simpler: exact for x < 2^24 with 32+l bits:
    // m = ceil(2^(32 + sh) / d) where sh = l - 1 -> if m >= 2^32 use 2^32 trick; even simpler:
    // for x < 65536 and d <= 65536: m = (uint32_t)(((1ULL << (32 + (l - 1))) + d - 1) / d) if l>=1!
    // Check overflow: (2^(32+l-1) + d - 1)/d <= 2^32 because d > 2^(l-1) -> 2^(l-1)/d < 1 -> < 2^32!
    // Wait: if d == 2^l, l-1 gives 2^(32+l-1)/2^l = 2^31 < 2^32 (exact!).
    // If d = 2^(l-1) + 1, (2^(32+l-1) + d - 1)/d < 2^32 (fits in uint32_t!).
    uint32_t sh = (l > 0) ? (l - 1) : 0;
    uint64_t m64 = ((1ULL << (32 + sh)) + (uint64_t)d - 1ULL) / (uint64_t)d;
    fd.mul = (uint32_t)m64;
    fd.sh  = sh;
    return fd;
}
__device__ __forceinline__ int fast_div(int x, const FastDiv& fd) {
    if (fd.d <= 1) return x;
    return (int)(__umulhi((uint32_t)x, fd.mul) >> fd.sh);
}

static bool factor_radix(int N, int* rads, int* nstages) {
    int n = N, k = 0;
    while (n % 4 == 0 && k < 8) { rads[k++] = 4; n /= 4; }
    while (n % 2 == 0 && k < 8) { rads[k++] = 2; n /= 2; }
    while (n % 3 == 0 && k < 8) { rads[k++] = 3; n /= 3; }
    while (n % 5 == 0 && k < 8) { rads[k++] = 5; n /= 5; }
    *nstages = k;
    return (n == 1 && k > 0);
}

static void build_digit_rev(int N, const int* rads, int ns, std::vector<int>& rev) {
    rev.resize(N);
    for (int n = 0; n < N; ++n) {
        int tmp = n, pos = 0;
        for (int s = ns - 1; s >= 0; --s) {
            int r = rads[s];
            int d = tmp % r;
            tmp /= r;
            pos = pos * r + d;
        }
        rev[n] = pos;
    }
}

template<typename T> struct Cplx;
template<> struct Cplx<float>  { using T2 = float2; };
template<> struct Cplx<double> { using T2 = double2; };

template<typename T> __host__ __device__ __forceinline__ typename Cplx<T>::T2 mk2(T x, T y);
template<> __host__ __device__ __forceinline__ float2  mk2<float>(float x, float y)   { return make_float2(x, y); }
template<> __host__ __device__ __forceinline__ double2 mk2<double>(double x, double y) { return make_double2(x, y); }

template<typename T> __device__ __forceinline__ typename Cplx<T>::T2 cmul(typename Cplx<T>::T2 a, typename Cplx<T>::T2 b) {
    return mk2<T>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
template<typename T> __device__ __forceinline__ typename Cplx<T>::T2 cmul_conj(typename Cplx<T>::T2 a, typename Cplx<T>::T2 b) {
    return mk2<T>(a.x * b.x + a.y * b.y, a.y * b.x - a.x * b.y);
}
template<typename T> __device__ __forceinline__ typename Cplx<T>::T2 cadd(typename Cplx<T>::T2 a, typename Cplx<T>::T2 b) {
    return mk2<T>(a.x + b.x, a.y + b.y);
}
template<typename T> __device__ __forceinline__ typename Cplx<T>::T2 csub(typename Cplx<T>::T2 a, typename Cplx<T>::T2 b) {
    return mk2<T>(a.x - b.x, a.y - b.y);
}

template<typename T, int SIGN>
__device__ __forceinline__ void bf_r2(typename Cplx<T>::T2* x) {
    using T2 = typename Cplx<T>::T2;
    T2 a = x[0], b = x[1];
    x[0] = cadd<T>(a, b); x[1] = csub<T>(a, b);
}
template<typename T, int SIGN>
__device__ __forceinline__ void bf_r4(typename Cplx<T>::T2* x) {
    using T2 = typename Cplx<T>::T2;
    T2 a0 = cadd<T>(x[0], x[2]), a1 = csub<T>(x[0], x[2]);
    T2 a2 = cadd<T>(x[1], x[3]), a3 = csub<T>(x[1], x[3]);
    T2 ia3 = (SIGN > 0) ? mk2<T>(-a3.y, a3.x) : mk2<T>(a3.y, -a3.x);
    x[0] = cadd<T>(a0, a2); x[2] = csub<T>(a0, a2);
    x[1] = cadd<T>(a1, ia3); x[3] = csub<T>(a1, ia3);
}
template<typename T, int SIGN>
__device__ __forceinline__ void bf_r3(typename Cplx<T>::T2* x) {
    using T2 = typename Cplx<T>::T2;
    const T c1 = (T)(-0.5), s1 = (T)(SIGN * 0.86602540378443864676);
    T2 t1 = cadd<T>(x[1], x[2]), t2 = csub<T>(x[1], x[2]), a0 = x[0];
    T2 m1 = mk2<T>(a0.x + c1 * t1.x, a0.y + c1 * t1.y);
    T2 m2 = mk2<T>(-s1 * t2.y, s1 * t2.x);
    x[0] = cadd<T>(a0, t1); x[1] = cadd<T>(m1, m2); x[2] = csub<T>(m1, m2);
}
template<typename T, int SIGN>
__device__ __forceinline__ void bf_r5(typename Cplx<T>::T2* x) {
    using T2 = typename Cplx<T>::T2;
    const T c1 = (T)(0.30901699437494742410), c2 = (T)(-0.80901699437494742410);
    const T s1 = (T)(SIGN * 0.95105651629515357212), s2 = (T)(SIGN * 0.58778525229247312917);
    T2 a0 = x[0];
    T2 t1 = cadd<T>(x[1], x[4]), t2 = cadd<T>(x[2], x[3]);
    T2 t3 = csub<T>(x[1], x[4]), t4 = csub<T>(x[2], x[3]);
    x[0] = cadd<T>(a0, cadd<T>(t1, t2));
    T2 m1 = mk2<T>(a0.x + c1 * t1.x + c2 * t2.x, a0.y + c1 * t1.y + c2 * t2.y);
    T2 m2 = mk2<T>(a0.x + c2 * t1.x + c1 * t2.x, a0.y + c2 * t1.y + c1 * t2.y);
    T2 n1 = mk2<T>(-(s1 * t3.y + s2 * t4.y), (s1 * t3.x + s2 * t4.x));
    T2 n2 = mk2<T>(-(s2 * t3.y - s1 * t4.y), (s2 * t3.x - s1 * t4.x));
    x[1] = cadd<T>(m1, n1); x[4] = csub<T>(m1, n1);
    x[2] = cadd<T>(m2, n2); x[3] = csub<T>(m2, n2);
}

struct FftPlan1D {
    int N, ns;
    int rads[8], m_arr[8], nbf_arr[8], tw_step[8];
    FastDiv fd_nbf[8], fd_m[8];
};

static void init_plan1d(int N, FftPlan1D& p) {
    p.N = N;
    if (!factor_radix(N, p.rads, &p.ns)) { printf("Cannot factor %d\n", N); exit(1); }
    int m = 1;
    for (int st = 0; st < p.ns; ++st) {
        int r = p.rads[st];
        p.m_arr[st] = m;
        p.nbf_arr[st] = N / r;
        p.fd_nbf[st] = make_fastdiv((uint32_t)(N / r));
        p.fd_m[st]   = make_fastdiv((uint32_t)m);
        int mr = m * r;
        p.tw_step[st] = N / mr;
        m = mr;
    }
}

// Dual-Spin Fused Stage: 1 index calc + 1 twiddle load -> processes BOTH spin-up and spin-down!
template<typename T, int AXIS, int R, int IS_DIT>
__device__ __forceinline__ void sram_stage_dual_r(
    typename Cplx<T>::T2* __restrict__ sm,
    const typename Cplx<T>::T2* __restrict__ tw_lut,
    int nx_pad, int other, int nxy_pad, int n_bf_line, int m, int tw_step,
    FastDiv fd_nbf, FastDiv fd_m
) {
    using T2 = typename Cplx<T>::T2;
    const int mr = m * R;
    const int tot_bf = other * n_bf_line;
    const int elem_stride = (AXIS == 0) ? 1 : nx_pad;
    const int line_stride = (AXIS == 0) ? nx_pad : 1;
    const int step_p = m * elem_stride;

    for (int idx = threadIdx.x; idx < tot_bf; idx += blockDim.x) {
        int line = fast_div(idx, fd_nbf);
        int bf   = idx - line * n_bf_line;
        int grp  = (m == 1) ? bf : fast_div(bf, fd_m);
        int j    = (m == 1) ? 0  : (bf - grp * m);
        int pos_u = line * line_stride + (grp * mr + j) * elem_stride;
        int pos_d = pos_u + nxy_pad;

        T2 vu[R], vd[R];
        if (IS_DIT) {
            vu[0] = sm[pos_u];
            vd[0] = sm[pos_d];
            if (j == 0) {
                #pragma unroll
                for (int k = 1; k < R; ++k) {
                    vu[k] = sm[pos_u + k * step_p];
                    vd[k] = sm[pos_d + k * step_p];
                }
            } else {
                int jstep = j * tw_step;
                #pragma unroll
                for (int k = 1; k < R; ++k) {
                    T2 tw = tw_lut[k * jstep];
                    vu[k] = cmul<T>(sm[pos_u + k * step_p], tw);
                    vd[k] = cmul<T>(sm[pos_d + k * step_p], tw);
                }
            }
            if (R == 2)      { bf_r2<T, +1>(vu); bf_r2<T, +1>(vd); }
            else if (R == 4) { bf_r4<T, +1>(vu); bf_r4<T, +1>(vd); }
            else if (R == 3) { bf_r3<T, +1>(vu); bf_r3<T, +1>(vd); }
            else             { bf_r5<T, +1>(vu); bf_r5<T, +1>(vd); }
            #pragma unroll
            for (int k = 0; k < R; ++k) {
                sm[pos_u + k * step_p] = vu[k];
                sm[pos_d + k * step_p] = vd[k];
            }
        } else {
            #pragma unroll
            for (int k = 0; k < R; ++k) {
                vu[k] = sm[pos_u + k * step_p];
                vd[k] = sm[pos_d + k * step_p];
            }
            if (R == 2)      { bf_r2<T, -1>(vu); bf_r2<T, -1>(vd); }
            else if (R == 4) { bf_r4<T, -1>(vu); bf_r4<T, -1>(vd); }
            else if (R == 3) { bf_r3<T, -1>(vu); bf_r3<T, -1>(vd); }
            else             { bf_r5<T, -1>(vu); bf_r5<T, -1>(vd); }
            sm[pos_u] = vu[0];
            sm[pos_d] = vd[0];
            if (j == 0) {
                #pragma unroll
                for (int k = 1; k < R; ++k) {
                    sm[pos_u + k * step_p] = vu[k];
                    sm[pos_d + k * step_p] = vd[k];
                }
            } else {
                int jstep = j * tw_step;
                #pragma unroll
                for (int k = 1; k < R; ++k) {
                    T2 tw = tw_lut[k * jstep];
                    sm[pos_u + k * step_p] = cmul_conj<T>(vu[k], tw);
                    sm[pos_d + k * step_p] = cmul_conj<T>(vd[k], tw);
                }
            }
        }
    }
    __syncthreads();
}

template<typename T, int AXIS>
__device__ __forceinline__ void sram_fft_dispatch(
    typename Cplx<T>::T2* __restrict__ sm,
    const typename Cplx<T>::T2* __restrict__ tw_lut,
    int nx_pad, int other, int nxy_pad, const FftPlan1D& p, int is_dit
) {
    if (is_dit) {
        for (int st = 0; st < p.ns; ++st) {
            int r = p.rads[st], m = p.m_arr[st], nbf = p.nbf_arr[st], ts = p.tw_step[st];
            if (r == 4)      sram_stage_dual_r<T, AXIS, 4, 1>(sm, tw_lut, nx_pad, other, nxy_pad, nbf, m, ts, p.fd_nbf[st], p.fd_m[st]);
            else if (r == 5) sram_stage_dual_r<T, AXIS, 5, 1>(sm, tw_lut, nx_pad, other, nxy_pad, nbf, m, ts, p.fd_nbf[st], p.fd_m[st]);
            else if (r == 3) sram_stage_dual_r<T, AXIS, 3, 1>(sm, tw_lut, nx_pad, other, nxy_pad, nbf, m, ts, p.fd_nbf[st], p.fd_m[st]);
            else             sram_stage_dual_r<T, AXIS, 2, 1>(sm, tw_lut, nx_pad, other, nxy_pad, nbf, m, ts, p.fd_nbf[st], p.fd_m[st]);
        }
    } else {
        for (int st = p.ns - 1; st >= 0; --st) {
            int r = p.rads[st], m = p.m_arr[st], nbf = p.nbf_arr[st], ts = p.tw_step[st];
            if (r == 4)      sram_stage_dual_r<T, AXIS, 4, 0>(sm, tw_lut, nx_pad, other, nxy_pad, nbf, m, ts, p.fd_nbf[st], p.fd_m[st]);
            else if (r == 5) sram_stage_dual_r<T, AXIS, 5, 0>(sm, tw_lut, nx_pad, other, nxy_pad, nbf, m, ts, p.fd_nbf[st], p.fd_m[st]);
            else if (r == 3) sram_stage_dual_r<T, AXIS, 3, 0>(sm, tw_lut, nx_pad, other, nxy_pad, nbf, m, ts, p.fd_nbf[st], p.fd_m[st]);
            else             sram_stage_dual_r<T, AXIS, 2, 0>(sm, tw_lut, nx_pad, other, nxy_pad, nbf, m, ts, p.fd_nbf[st], p.fd_m[st]);
        }
    }
}

template<typename T>
__global__ void k_sram_fused_xy_vloc_v3(
    int nx, int ny, int nz, int nx_pad, int n_sticks, int B,
    FastDiv fd_nx, FftPlan1D px, FftPlan1D py,
    const int* __restrict__ stick_xy_rev_pad,
    const typename Cplx<T>::T2* __restrict__ tw_x_g,
    const typename Cplx<T>::T2* __restrict__ tw_y_g,
    const T* __restrict__ v,
    typename Cplx<T>::T2* __restrict__ zbuf
) {
    using T2 = typename Cplx<T>::T2;
    extern __shared__ unsigned char sm_raw[];
    const int nxy = nx * ny;
    const int nxy_pad = nx_pad * ny;
    const int nnr = nxy * nz;
    T2* sm   = (T2*)sm_raw;
    T2* tw_x = sm + 2 * nxy_pad;
    T2* tw_y = tw_x + nx;

    const int i3 = blockIdx.x;
    const int b  = blockIdx.y;
    const long long zbase_u = ((long long)(2 * b + 0) * n_sticks) * nz + i3;
    const long long zbase_d = ((long long)(2 * b + 1) * n_sticks) * nz + i3;

    for (int i = threadIdx.x; i < nx; i += blockDim.x) tw_x[i] = tw_x_g[i];
    for (int i = threadIdx.x; i < ny; i += blockDim.x) tw_y[i] = tw_y_g[i];
    for (int i = threadIdx.x; i < 2 * nxy_pad; i += blockDim.x) sm[i] = mk2<T>((T)0, (T)0);
    __syncthreads();

    for (int st = threadIdx.x; st < n_sticks; st += blockDim.x) {
        int rxy = stick_xy_rev_pad[st];
        sm[rxy]           = zbuf[zbase_u + (long long)st * nz];
        sm[nxy_pad + rxy] = zbuf[zbase_d + (long long)st * nz];
    }
    __syncthreads();

    sram_fft_dispatch<T, 0>(sm, tw_x, nx_pad, ny, nxy_pad, px, 1);
    sram_fft_dispatch<T, 1>(sm, tw_y, nx_pad, nx, nxy_pad, py, 1);

    long long voff = (long long)i3 * nxy;
    for (int xy = threadIdx.x; xy < nxy; xy += blockDim.x) {
        int y = fast_div(xy, fd_nx);
        int x = xy - y * nx;
        int pxy = y * nx_pad + x;
        long long ir = voff + xy;
        T v0 = v[ir];
        T bx = v[ir + 1LL * nnr];
        T by = v[ir + 2LL * nnr];
        T bz = v[ir + 3LL * nnr];
        T2 u = sm[pxy];
        T2 d = sm[nxy_pad + pxy];
        T vp = v0 + bz, vm = v0 - bz;
        sm[pxy]           = mk2<T>(vp * u.x + bx * d.x + by * d.y, vp * u.y + bx * d.y - by * d.x);
        sm[nxy_pad + pxy] = mk2<T>(bx * u.x - by * u.y + vm * d.x, bx * u.y + by * u.x + vm * d.y);
    }
    __syncthreads();

    sram_fft_dispatch<T, 1>(sm, tw_y, nx_pad, nx, nxy_pad, py, 0);
    sram_fft_dispatch<T, 0>(sm, tw_x, nx_pad, ny, nxy_pad, px, 0);

    for (int st = threadIdx.x; st < n_sticks; st += blockDim.x) {
        int rxy = stick_xy_rev_pad[st];
        zbuf[zbase_u + (long long)st * nz] = sm[rxy];
        zbuf[zbase_d + (long long)st * nz] = sm[nxy_pad + rxy];
    }
}

// Reference 5-kernel cuFFT pruned XY kernels
template<typename T>
__global__ void k_ref_unpack(int nxy, int nz, int nnr, int n_sticks, int nb2, const int* xy_to_stick, const typename Cplx<T>::T2* zbuf, typename Cplx<T>::T2* xybuf) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long tot = (long long)nxy * nz * nb2;
    if (tid >= tot) return;
    int xy = (int)(tid % nxy);
    long long rem = tid / nxy;
    int i3 = (int)(rem % nz);
    int col = (int)(rem / nz);
    int st = xy_to_stick[xy];
    xybuf[(long long)col * nnr + (long long)i3 * nxy + xy] =
        (st >= 0) ? zbuf[((long long)col * n_sticks + st) * nz + i3] : mk2<T>((T)0, (T)0);
}
template<typename T>
__global__ void k_ref_spinpot(int nnr, int B, const T* v, typename Cplx<T>::T2* buf) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= (long long)nnr * B) return;
    int ir = (int)(tid % nnr), b = (int)(tid / nnr);
    long long ou = (long long)(2 * b) * nnr + ir, od = ou + nnr;
    auto u = buf[ou], d = buf[od];
    T v0 = v[ir], bx = v[ir + nnr], by = v[ir + 2LL * nnr], bz = v[ir + 3LL * nnr];
    T vp = v0 + bz, vm = v0 - bz;
    buf[ou] = mk2<T>(vp * u.x + bx * d.x + by * d.y, vp * u.y + bx * d.y - by * d.x);
    buf[od] = mk2<T>(bx * u.x - by * u.y + vm * d.x, bx * u.y + by * u.x + vm * d.y);
}
template<typename T>
__global__ void k_ref_pack(int nxy, int nz, int nnr, int n_sticks, int nb2, const int* stick_xy, const typename Cplx<T>::T2* xybuf, typename Cplx<T>::T2* zbuf) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long tot = (long long)n_sticks * nz * nb2;
    if (tid >= tot) return;
    int i3 = (int)(tid % nz);
    long long rem = tid / nz;
    int st = (int)(rem % n_sticks);
    int col = (int)(rem / n_sticks);
    zbuf[tid] = xybuf[(long long)col * nnr + (long long)i3 * nxy + stick_xy[st]];
}

template<typename T>
static void run_case(const char* name, int nx, int ny, int nz, int B, int nthr) {
    using T2 = typename Cplx<T>::T2;
    const int nx_pad = (nx % 2 == 0) ? (nx + 1) : nx;
    const int nxy = nx * ny, nxy_pad = nx_pad * ny, nnr = nxy * nz, nb2 = 2 * B;
    size_t smem_bytes = ((size_t)2 * nxy_pad + nx + ny) * sizeof(T2);
    if (smem_bytes > 224 * 1024) {
        printf("[%s %s] SKIP smem=%zu KB > 224 KB\n", name, sizeof(T)==4?"FP32":"FP64", smem_bytes/1024);
        return;
    }
    FftPlan1D px, py;
    init_plan1d(nx, px); init_plan1d(ny, py);
    FastDiv fd_nx = make_fastdiv((uint32_t)nx);
    std::vector<int> rx, ry;
    build_digit_rev(nx, px.rads, px.ns, rx);
    build_digit_rev(ny, py.rads, py.ns, ry);

    std::vector<T2> twx_h(nx), twy_h(ny);
    for (int i = 0; i < nx; ++i) {
        double a = 6.283185307179586476925286766559 * (double)i / (double)nx;
        twx_h[i] = mk2<T>((T)cos(a), (T)sin(a));
    }
    for (int i = 0; i < ny; ++i) {
        double a = 6.283185307179586476925286766559 * (double)i / (double)ny;
        twy_h[i] = mk2<T>((T)cos(a), (T)sin(a));
    }

    std::vector<int> stick_xy, stick_xy_rev_pad, xy_to_stick(nxy, -1);
    for (int y = 0; y < ny; ++y) {
        int my = (y <= ny/2) ? y : y - ny;
        for (int x = 0; x < nx; ++x) {
            int mx = (x <= nx/2) ? x : x - nx;
            double r2 = (double)(mx*mx)/(double)((nx/4.0)*(nx/4.0)) + (double)(my*my)/(double)((ny/4.0)*(ny/4.0));
            if (r2 <= 1.0) {
                int id = (int)stick_xy.size();
                xy_to_stick[x + y*nx] = id;
                stick_xy.push_back(x + y*nx);
                stick_xy_rev_pad.push_back(rx[x] + ry[y]*nx_pad);
            }
        }
    }
    int n_sticks = (int)stick_xy.size();

    size_t z_cnt = (size_t)nb2 * n_sticks * nz;
    std::vector<T2> z_h(z_cnt);
    for (size_t i = 0; i < z_cnt; ++i) z_h[i] = mk2<T>((T)sin(0.013*(double)i), (T)cos(0.017*(double)i));
    std::vector<T> v_h(4ULL * nnr);
    for (size_t i = 0; i < v_h.size(); ++i) v_h[i] = (T)(0.3 * sin(0.007*(double)i) - 0.1);

    T2 *z_ref_d, *z_sram_d, *xybuf_d, *twx_d, *twy_d;
    T *v_d;
    int *sxy_d, *sxy_rev_d, *xy2s_d;
    CHECK_CUDA(cudaMalloc(&z_ref_d, z_cnt * sizeof(T2)));
    CHECK_CUDA(cudaMalloc(&z_sram_d, z_cnt * sizeof(T2)));
    CHECK_CUDA(cudaMalloc(&xybuf_d, (size_t)nb2 * nnr * sizeof(T2)));
    CHECK_CUDA(cudaMalloc(&twx_d, nx * sizeof(T2)));
    CHECK_CUDA(cudaMalloc(&twy_d, ny * sizeof(T2)));
    CHECK_CUDA(cudaMalloc(&v_d, 4ULL * nnr * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&sxy_d, n_sticks * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&sxy_rev_d, n_sticks * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&xy2s_d, nxy * sizeof(int)));
    CHECK_CUDA(cudaMemcpy(z_ref_d, z_h.data(), z_cnt * sizeof(T2), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(z_sram_d, z_h.data(), z_cnt * sizeof(T2), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(twx_d, twx_h.data(), nx * sizeof(T2), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(twy_d, twy_h.data(), ny * sizeof(T2), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(v_d, v_h.data(), 4ULL * nnr * sizeof(T), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(sxy_d, stick_xy.data(), n_sticks * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(sxy_rev_d, stick_xy_rev_pad.data(), n_sticks * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(xy2s_d, xy_to_stick.data(), nxy * sizeof(int), cudaMemcpyHostToDevice));

    int n2[2] = {ny, nx};
    cufftHandle plan_xy;
    CHECK_CUFFT(cufftPlanMany(&plan_xy, 2, n2, n2, 1, nxy, n2, 1, nxy, sizeof(T)==4?CUFFT_C2C:CUFFT_Z2Z, nb2 * nz));

    auto run_ref = [&](T2* zb) {
        int b_u = (int)(((long long)nxy * nz * nb2 + 255) / 256);
        int b_v = (int)(((long long)nnr * B + 255) / 256);
        int b_p = (int)(((long long)n_sticks * nz * nb2 + 255) / 256);
        k_ref_unpack<T><<<b_u, 256>>>(nxy, nz, nnr, n_sticks, nb2, xy2s_d, zb, xybuf_d);
        if (sizeof(T)==4) CHECK_CUFFT(cufftExecC2C(plan_xy, (cufftComplex*)xybuf_d, (cufftComplex*)xybuf_d, CUFFT_INVERSE));
        else CHECK_CUFFT(cufftExecZ2Z(plan_xy, (cufftDoubleComplex*)xybuf_d, (cufftDoubleComplex*)xybuf_d, CUFFT_INVERSE));
        k_ref_spinpot<T><<<b_v, 256>>>(nnr, B, v_d, xybuf_d);
        if (sizeof(T)==4) CHECK_CUFFT(cufftExecC2C(plan_xy, (cufftComplex*)xybuf_d, (cufftComplex*)xybuf_d, CUFFT_FORWARD));
        else CHECK_CUFFT(cufftExecZ2Z(plan_xy, (cufftDoubleComplex*)xybuf_d, (cufftDoubleComplex*)xybuf_d, CUFFT_FORWARD));
        k_ref_pack<T><<<b_p, 256>>>(nxy, nz, nnr, n_sticks, nb2, sxy_d, xybuf_d, zb);
    };

    CHECK_CUDA(cudaFuncSetAttribute(k_sram_fused_xy_vloc_v3<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes));
    dim3 grid(nz, B);
    auto run_sram = [&](T2* zb) {
        k_sram_fused_xy_vloc_v3<T><<<grid, nthr, smem_bytes>>>(nx, ny, nz, nx_pad, n_sticks, B, fd_nx, px, py, sxy_rev_d, twx_d, twy_d, v_d, zb);
    };

    run_ref(z_ref_d);
    run_sram(z_sram_d);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<T2> o_ref(z_cnt), o_sram(z_cnt);
    CHECK_CUDA(cudaMemcpy(o_ref.data(), z_ref_d, z_cnt * sizeof(T2), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(o_sram.data(), z_sram_d, z_cnt * sizeof(T2), cudaMemcpyDeviceToHost));
    double max_err = 0.0, max_ref = 0.0;
    for (size_t i = 0; i < z_cnt; ++i) {
        double e = hypot((double)o_ref[i].x - (double)o_sram[i].x, (double)o_ref[i].y - (double)o_sram[i].y);
        double m = hypot((double)o_ref[i].x, (double)o_ref[i].y);
        if (e > max_err) max_err = e;
        if (m > max_ref) max_ref = m;
    }

    const int nrep = 40;
    for (int i = 0; i < 5; ++i) { run_ref(z_ref_d); run_sram(z_sram_d); }
    CHECK_CUDA(cudaDeviceSynchronize());
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int i = 0; i < nrep; ++i) run_ref(z_ref_d);
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms_ref = 0; cudaEventElapsedTime(&ms_ref, e0, e1);

    cudaEventRecord(e0);
    for (int i = 0; i < nrep; ++i) run_sram(z_sram_d);
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms_sram = 0; cudaEventElapsedTime(&ms_sram, e0, e1);

    printf("[%-12s %s T=%3d] (%3dx%3dx%3d B=%2d smem=%3zuKB) ref=%6.3fms sram=%6.3fms SPEEDUP=%.2fx rel_err=%.2e\n",
           name, sizeof(T)==4?"FP32":"FP64", nthr, nx, ny, nz, B, smem_bytes/1024,
           ms_ref/nrep, ms_sram/nrep, ms_ref/ms_sram, max_err/std::max(max_ref, 1e-30));
    fflush(stdout);

    cufftDestroy(plan_xy);
    cudaFree(z_ref_d); cudaFree(z_sram_d); cudaFree(xybuf_d); cudaFree(twx_d); cudaFree(twy_d); cudaFree(v_d);
    cudaFree(sxy_d); cudaFree(sxy_rev_d); cudaFree(xy2s_d);
}

int main() {
    run_case<float>("hcp_co_12",  32,  32,  32, 32, 256);
    run_case<double>("hcp_co_12", 32,  32,  32, 32, 256);
    run_case<float>("yco5_6",     45,  45,  45, 32, 256);
    run_case<double>("yco5_6",    45,  45,  45, 32, 256);
    run_case<float>("yfe11ti",    50,  50,  40, 32, 256);
    run_case<double>("yfe11ti",   50,  50,  40, 32, 256);
    run_case<float>("fe32_soc",   64,  64, 125, 16, 512);
    run_case<double>("fe32_soc",  64,  64, 125, 16, 512);
    run_case<float>("fe64_soc",  125,  64, 125, 16, 512);
    run_case<float>("fe64_T1024",125,  64, 125, 16, 1024);
    run_case<float>("nd2fe14b",   90,  90, 120, 16, 512);
    run_case<float>("nd_T1024",   90,  90, 120, 16, 1024);
    return 0;
}
