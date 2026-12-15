// Standalone H100 microbenchmark:
// Hopper FP8 (CUDA_R_8F_E4M3) cublasLtMatmul multi-slice Ozaki vs INT8 Tensor Core vs cublasZgemm3m
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_fp8.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK_CUDA(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  fprintf(stderr, "CUDA err %d at %d\n", (int)e, __LINE__); exit(1); } } while(0)
#define CHECK_CUBLAS(x) do { cublasStatus_t e = (x); if (e != CUBLAS_STATUS_SUCCESS) { \
  fprintf(stderr, "cuBLAS err %d at %d\n", (int)e, __LINE__); exit(1); } } while(0)

static void bench_shape(cublasHandle_t bh, cublasLtHandle_t lt, const char* name, int M, int N, int K) {
    // Compare complex Zgemm3m (1x CN M x N x K) vs real INT8 IMMA (3x * S slices) vs real FP8 E4M3 (3x * n_prod)
    cuDoubleComplex *dA, *dB, *dC;
    CHECK_CUDA(cudaMalloc(&dA, (size_t)K * M * sizeof(cuDoubleComplex)));
    CHECK_CUDA(cudaMalloc(&dB, (size_t)K * N * sizeof(cuDoubleComplex)));
    CHECK_CUDA(cudaMalloc(&dC, (size_t)M * N * sizeof(cuDoubleComplex)));
    CHECK_CUDA(cudaMemset(dA, 0, (size_t)K * M * sizeof(cuDoubleComplex)));
    CHECK_CUDA(cudaMemset(dB, 0, (size_t)K * N * sizeof(cuDoubleComplex)));
    CHECK_CUDA(cudaMemset(dC, 0, (size_t)M * N * sizeof(cuDoubleComplex)));

    cuDoubleComplex z1 = make_cuDoubleComplex(1.0, 0.0), z0 = make_cuDoubleComplex(0.0, 0.0);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int i = 0; i < 3; ++i)
        CHECK_CUBLAS(cublasZgemm3m(bh, CUBLAS_OP_C, CUBLAS_OP_N, M, N, K, &z1, dA, K, dB, K, &z0, dC, M));
    CHECK_CUDA(cudaDeviceSynchronize());
    cudaEventRecord(e0);
    for (int i = 0; i < 10; ++i)
        CHECK_CUBLAS(cublasZgemm3m(bh, CUBLAS_OP_C, CUBLAS_OP_N, M, N, K, &z1, dA, K, dB, K, &z0, dC, M));
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms_z3m = 0; cudaEventElapsedTime(&ms_z3m, e0, e1); ms_z3m /= 10.0f;

    // Raw INT8 real GEMM (opA=T, opB=N): M x N x K -> 3 * 8 = 24 calls for Ozaki-II S=8
    int8_t *iA, *iB; int32_t *iC;
    CHECK_CUDA(cudaMalloc(&iA, (size_t)K * M));
    CHECK_CUDA(cudaMalloc(&iB, (size_t)K * N));
    CHECK_CUDA(cudaMalloc(&iC, (size_t)M * N * sizeof(int32_t)));
    int32_t i1 = 1, i0 = 0;
    for (int i = 0; i < 3; ++i)
        CHECK_CUBLAS(cublasGemmEx(bh, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &i1, iA, CUDA_R_8I, K, iB, CUDA_R_8I, K, &i0, iC, CUDA_R_32I, M, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    CHECK_CUDA(cudaDeviceSynchronize());
    cudaEventRecord(e0);
    for (int i = 0; i < 24; ++i)
        CHECK_CUBLAS(cublasGemmEx(bh, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &i1, iA, CUDA_R_8I, K, iB, CUDA_R_8I, K, &i0, iC, CUDA_R_32I, M, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms_i8_24 = 0; cudaEventElapsedTime(&ms_i8_24, e0, e1);

    // Hopper FP8 E4M3 via cublasLtMatmul (requires TN: A is KxM col-major -> opA=T, B is KxN -> opB=N; Hopper FP8 TN requires opA=T, opB=N!)
    __nv_fp8_e4m3 *fA, *fB; float *fC, *dScale; void *ws;
    CHECK_CUDA(cudaMalloc(&fA, (size_t)K * M));
    CHECK_CUDA(cudaMalloc(&fB, (size_t)K * N));
    CHECK_CUDA(cudaMalloc(&fC, (size_t)M * N * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dScale, sizeof(float)));
    CHECK_CUDA(cudaMalloc(&ws, 32ULL * 1024 * 1024));
    float onef = 1.0f, zerof = 0.0f;
    CHECK_CUDA(cudaMemcpy(dScale, &onef, sizeof(float), cudaMemcpyHostToDevice));

    cublasLtMatmulDesc_t desc;
    CHECK_CUBLAS(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dScale, sizeof(dScale)));
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dScale, sizeof(dScale)));
    cublasLtMatrixLayout_t lA, lB, lC;
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&lA, CUDA_R_8F_E4M3, K, M, K));
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&lB, CUDA_R_8F_E4M3, K, N, K));
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&lC, CUDA_R_32F, M, N, M));
    cublasLtMatmulPreference_t pref;
    CHECK_CUBLAS(cublasLtMatmulPreferenceCreate(&pref));
    size_t ws_sz = 32ULL * 1024 * 1024;
    CHECK_CUBLAS(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz, sizeof(ws_sz)));
    cublasLtMatmulHeuristicResult_t heur; int ret = 0;
    CHECK_CUBLAS(cublasLtMatmulAlgoGetHeuristic(lt, desc, lA, lB, lC, lC, pref, 1, &heur, &ret));
    float ms_fp8_1 = -1.0f;
    if (ret > 0) {
        for (int i = 0; i < 3; ++i)
            CHECK_CUBLAS(cublasLtMatmul(lt, desc, &onef, fA, lA, fB, lB, &zerof, fC, lC, fC, lC, &heur.algo, ws, ws_sz, 0));
        CHECK_CUDA(cudaDeviceSynchronize());
        cudaEventRecord(e0);
        for (int i = 0; i < 30; ++i)
            CHECK_CUBLAS(cublasLtMatmul(lt, desc, &onef, fA, lA, fB, lB, &zerof, fC, lC, fC, lC, &heur.algo, ws, ws_sz, 0));
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        cudaEventElapsedTime(&ms_fp8_1, e0, e1); ms_fp8_1 /= 30.0f;
    }
    // Note: FP8 e4m3 has 3-bit mantissa -> needs ~7-slice Ozaki-I (28 real products * 3 Gauss = 84 calls for 1e-11) or 5-slice (15*3=45 calls for ~1e-7)!
    printf("[%-14s M=%4d N=%4d K=%6d] Zgemm3m=%6.2fms | INT8x24(S=8)=%6.2fms (%.2fx) | FP8x1=%5.3fms -> 45x(5sl)=%6.2fms (%.2fx) 84x(7sl)=%6.2fms (%.2fx)\n",
           name, M, N, K, ms_z3m, ms_i8_24, ms_z3m/ms_i8_24, ms_fp8_1,
           ms_fp8_1*45.0f, ms_z3m/(ms_fp8_1*45.0f), ms_fp8_1*84.0f, ms_z3m/(ms_fp8_1*84.0f));

    cublasLtMatmulPreferenceDestroy(pref); cublasLtMatrixLayoutDestroy(lA); cublasLtMatrixLayoutDestroy(lB); cublasLtMatrixLayoutDestroy(lC); cublasLtMatmulDescDestroy(desc);
    cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(iA); cudaFree(iB); cudaFree(iC); cudaFree(fA); cudaFree(fB); cudaFree(fC); cudaFree(dScale); cudaFree(ws);
}

int main() {
    cublasHandle_t bh; cublasCreate(&bh);
    cublasLtHandle_t lt; cublasLtCreate(&lt);
    bench_shape(bh, lt, "fe64_ovlp",  1152, 1152, 122880);
    bench_shape(bh, lt, "fe64_vnl",    544, 2304,  61440);
    bench_shape(bh, lt, "nd_ovlp",    1120, 1120,  58000);
    cublasDestroy(bh); cublasLtDestroy(lt);
    return 0;
}
