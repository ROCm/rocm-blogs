/***************************************************************************
 Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
***************************************************************************/

// Benchmark and accuracy driver for the Ozaki-I emulated GEMM.
//
// Where the FP8 post checked a single kernel against B = I (an exact, indexing-only check),
// the Ozaki wrapper is an *approximation* of an FP32 product, so the check here is a
// tolerance one against a real reference. A and B carry random FP32 values; the host
// computes C = A * B^T in FP64 as ground truth, and each configuration reports the maximum
// and mean relative error of its output against that reference.
//
// The sweep varies the slice count. One slice is the raw substrate precision — the L0
// result the paper starts from — and its error is large; each added slice peels off another
// plane of the residual and the error falls. That monotone drop is the demonstration that
// the Ozaki composition recovers precision the substrate alone does not have.
//
// hipBLASLt runs the same shapes in FP32 as the performance reference, so the emulation
// overhead (about S_A * S_B inner GEMMs) is visible next to a tuned library GEMM. Its output
// is checked against the same FP64 reference, so native FP32 error sits next to the emulated.
//
// Build with `bash build.sh <arch>` and run ./gemm_ozaki.
#include "configs.hpp"
#include "gemm_common.hpp"

#if defined(OZAKI_INT8)
#error "main.hip is built with an Ozaki I gate (OZAKI_FP8 or OZAKI_FP16); the rest is linked in"
#endif

#include <hipblaslt/hipblaslt.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace
{
bool is_gfx1x(const char* prefix)
{
    hipDeviceProp_t properties{};
    HIP_CHECK(hipGetDeviceProperties(&properties, 0));
    return std::string(properties.gcnArchName).rfind(prefix, 0) == 0;
}

/// Host FP64 reference: C[m][n] = sum_k A[m][k] * B[n][k].
/// A is [M][K] row-major, B is [N][K] column-major, so both index [row * K + k].
void reference_gemm(const std::vector<float>& A,
                    const std::vector<float>& B,
                    std::vector<double>&      C,
                    int                       M,
                    int                       N,
                    int                       K)
{
    for(int m = 0; m < M; ++m)
    {
        for(int n = 0; n < N; ++n)
        {
            double sum = 0.0;
            for(int k = 0; k < K; ++k)
            {
                sum += static_cast<double>(A[static_cast<size_t>(m) * K + k])
                       * static_cast<double>(B[static_cast<size_t>(n) * K + k]);
            }
            C[static_cast<size_t>(m) * N + n] = sum;
        }
    }
}

/// Relative error of `result` against the FP64 reference, normalised by the reference's
/// largest-magnitude entry so a large K does not inflate the numbers.
struct ErrorStats
{
    double max_rel;
    double mean_rel;
};

ErrorStats relative_error(const std::vector<float>& result, const std::vector<double>& reference)
{
    double max_abs   = 0.0;
    double sum_abs   = 0.0;
    double ref_scale = 0.0;
    for(size_t i = 0; i < reference.size(); ++i)
    {
        const double diff = std::fabs(static_cast<double>(result[i]) - reference[i]);
        max_abs           = std::fmax(max_abs, diff);
        sum_abs += diff;
        ref_scale = std::fmax(ref_scale, std::fabs(reference[i]));
    }
    const double denom = ref_scale > 0.0 ? ref_scale : 1.0;
    return {max_abs / denom, (sum_abs / reference.size()) / denom};
}

/// Runs the reference, the accuracy sweep, and the timing at one problem shape.
void run(int M, int N, int K, hipblasLtHandle_t handle)
{
    const size_t elements_a = static_cast<size_t>(M) * K;
    const size_t elements_b = static_cast<size_t>(N) * K;
    const size_t elements_c = static_cast<size_t>(M) * N;

    std::vector<float> host_a(elements_a);
    std::vector<float> host_b(elements_b);

    std::mt19937                          generator(42);
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
    for(auto& value : host_a)
    {
        value = distribution(generator);
    }
    for(auto& value : host_b)
    {
        value = distribution(generator);
    }

    // Each scheme picks its own tile, large or small, so print every choice.
    const auto describe = [](const char* scheme, TileChoice choice, auto large, auto small)
    {
        using Large      = decltype(large);
        using Small      = decltype(small);
        const bool is_sm = choice == TileChoice::small;
        return std::string(scheme) + (is_sm ? " small " : " large ")
               + std::to_string(is_sm ? Small::block_m : Large::block_m) + "x"
               + std::to_string(is_sm ? Small::block_n : Large::block_n) + " K"
               + std::to_string(is_sm ? Small::block_k : Large::block_k);
    };
    std::string tiles;
#if defined(OZAKI_RDNA4)
    tiles += describe("fp8", ozaki_fp8::ozaki_tile_choice(M, N), OZAKI_FP8_TILE_LARGE{},
                      OZAKI_FP8_TILE_SMALL{})
             + ", ";
#endif
    tiles += describe("fp16", ozaki_fp16::ozaki_tile_choice(M, N), OZAKI_FP16_TILE_LARGE{},
                      OZAKI_FP16_TILE_SMALL{})
             + ", ";
    tiles += describe("bf16", ozaki_bf16::ozaki_tile_choice(M, N), OZAKI_BF16_TILE_LARGE{},
                      OZAKI_BF16_TILE_SMALL{})
             + ", ";
    tiles += describe("bf16-fused", ozaki_bf16::fused_tile_choice(M, N),
                      OZAKI_BF16_FUSED_TILE_LARGE{}, OZAKI_BF16_FUSED_TILE_SMALL{})
             + ", ";
    tiles += describe("int8", ozaki2_tile_choice(M, N), OZAKI2_TILE_LARGE{}, OZAKI2_TILE_SMALL{});
    std::printf("=== M=%d N=%d K=%d ===\n   tiles: %s\n", M, N, K, tiles.c_str());

    // FP64 ground truth on the host. Skip for the largest shapes, where the O(MNK) host
    // loop would dominate the run; those are timed only.
    const bool          check   = static_cast<size_t>(M) * N * K <= (size_t{1} << 34);
    std::vector<double> host_ref;
    if(check)
    {
        host_ref.resize(elements_c);
        reference_gemm(host_a, host_b, host_ref, M, N, K);
    }
    else
    {
        std::printf("   (accuracy check skipped: shape too large for host FP64 reference)\n");
    }

    float* device_a = nullptr;
    float* device_b = nullptr;
    float* device_c = nullptr;
    HIP_CHECK(hipMalloc(&device_a, elements_a * sizeof(float)));
    HIP_CHECK(hipMalloc(&device_b, elements_b * sizeof(float)));
    HIP_CHECK(hipMalloc(&device_c, elements_c * sizeof(float)));
    HIP_CHECK(hipMemcpy(device_a, host_a.data(), elements_a * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(device_b, host_b.data(), elements_b * sizeof(float), hipMemcpyHostToDevice));

    std::vector<float> host_c(elements_c);

    auto time_launch = [&](auto launch) -> float
    {
        // Warm up for at least 10 launches and at least 200 ms. On a small problem ten
        // launches can finish before the GPU clocks leave their idle state, which would make
        // the timed launches below depend on how long the GPU had been idle.
        using steady               = std::chrono::steady_clock;
        const auto warm_up_start   = steady::now();
        const auto warm_up_minimum = std::chrono::milliseconds(200);
        for(int i = 0; i < 10 || steady::now() - warm_up_start < warm_up_minimum; ++i)
        {
            launch();
            HIP_CHECK(hipDeviceSynchronize());
        }

        hipEvent_t start;
        hipEvent_t stop;
        HIP_CHECK(hipEventCreate(&start));
        HIP_CHECK(hipEventCreate(&stop));

        float total = 0.0f;
        for(int i = 0; i < 30; ++i)
        {
            float elapsed = 0.0f;
            HIP_CHECK(hipEventRecord(start));
            launch();
            HIP_CHECK(hipEventRecord(stop));
            HIP_CHECK(hipEventSynchronize(stop));
            HIP_CHECK(hipEventElapsedTime(&elapsed, start, stop));
            total += elapsed;
        }
        HIP_CHECK(hipEventDestroy(start));
        HIP_CHECK(hipEventDestroy(stop));
        return total / 30.0f;
    };

    auto tflops = [&](float ms) { return 2.0 * M * N * K / (ms * 1e-3) / 1e12; };

    // hipBLASLt FP32 reference, the tuned-library throughput the emulation is measured
    // against. A is [M][K] row-major and B is [N][K] column-major, so op(A) is transposed
    // with lda = K, op(B) is untransposed with ldb = K, and C is column-major with ldc = M.
    {
        const float alpha = 1.0f;
        const float beta  = 0.0f;

        hipblasLtMatmulDesc_t   operation = nullptr;
        hipblasLtMatrixLayout_t layout_a  = nullptr;
        hipblasLtMatrixLayout_t layout_b  = nullptr;
        hipblasLtMatrixLayout_t layout_c  = nullptr;
        HIPBLASLT_CHECK(hipblasLtMatmulDescCreate(&operation, HIPBLAS_COMPUTE_32F, HIP_R_32F));

        const hipblasOperation_t transpose_a = HIPBLAS_OP_T;
        const hipblasOperation_t transpose_b = HIPBLAS_OP_N;
        HIPBLASLT_CHECK(hipblasLtMatmulDescSetAttribute(
            operation, HIPBLASLT_MATMUL_DESC_TRANSA, &transpose_a, sizeof(transpose_a)));
        HIPBLASLT_CHECK(hipblasLtMatmulDescSetAttribute(
            operation, HIPBLASLT_MATMUL_DESC_TRANSB, &transpose_b, sizeof(transpose_b)));

        HIPBLASLT_CHECK(hipblasLtMatrixLayoutCreate(&layout_a, HIP_R_32F, K, M, K));
        HIPBLASLT_CHECK(hipblasLtMatrixLayoutCreate(&layout_b, HIP_R_32F, K, N, K));
        HIPBLASLT_CHECK(hipblasLtMatrixLayoutCreate(&layout_c, HIP_R_32F, M, N, M));

        constexpr int                    requested_solutions = 1;
        hipblasLtMatmulPreference_t      preference          = nullptr;
        hipblasLtMatmulHeuristicResult_t heuristic[requested_solutions];
        int                              returned_solutions = 0;
        HIPBLASLT_CHECK(hipblasLtMatmulPreferenceCreate(&preference));

        constexpr uint64_t workspace_bytes = 32 * 1024 * 1024;
        HIPBLASLT_CHECK(hipblasLtMatmulPreferenceSetAttribute(
            preference, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes,
            sizeof(workspace_bytes)));

        HIPBLASLT_CHECK(hipblasLtMatmulAlgoGetHeuristic(handle, operation, layout_a, layout_b,
                                                        layout_c, layout_c, preference,
                                                        requested_solutions, heuristic,
                                                        &returned_solutions));
        if(returned_solutions > 0)
        {
            void* workspace = nullptr;
            HIP_CHECK(hipMalloc(&workspace, workspace_bytes));
            auto call_reference = [&]()
            {
                HIPBLASLT_CHECK(hipblasLtMatmul(handle, operation, &alpha, device_a, layout_a,
                                                device_b, layout_b, &beta, device_c, layout_c,
                                                device_c, layout_c, &heuristic[0].algo, workspace,
                                                workspace_bytes, nullptr));
            };
            const float ms = time_launch(call_reference);
            if(check)
            {
                // Every timed launch writes the same C, so the last one is the result. It is
                // column-major, and the FP64 reference is row-major: transpose before comparing.
                HIP_CHECK(hipMemcpy(
                    host_c.data(), device_c, elements_c * sizeof(float), hipMemcpyDeviceToHost));
                std::vector<float> row_major(elements_c);
                for(int m = 0; m < M; ++m)
                {
                    for(int n = 0; n < N; ++n)
                    {
                        row_major[static_cast<size_t>(m) * N + n]
                            = host_c[static_cast<size_t>(n) * M + m];
                    }
                }
                const ErrorStats err = relative_error(row_major, host_ref);
                std::printf("   %-22s %2s GEMM  %8.2f TFLOPS  max %8.2e  mean %8.2e  (reference)\n",
                            "hipBLASLt FP32",
                            "-",
                            tflops(ms),
                            err.max_rel,
                            err.mean_rel);
            }
            else
            {
                std::printf("   %-22s %2s GEMM  %8.2f TFLOPS  (reference)\n", "hipBLASLt FP32", "-",
                            tflops(ms));
            }
            HIP_CHECK(hipFree(workspace));
        }
        else
        {
            std::printf("   hipBLASLt returned no FP32 solution\n");
        }

        HIPBLASLT_CHECK(hipblasLtMatmulPreferenceDestroy(preference));
        HIPBLASLT_CHECK(hipblasLtMatrixLayoutDestroy(layout_c));
        HIPBLASLT_CHECK(hipblasLtMatrixLayoutDestroy(layout_b));
        HIPBLASLT_CHECK(hipblasLtMatrixLayoutDestroy(layout_a));
        HIPBLASLT_CHECK(hipblasLtMatmulDescDestroy(operation));
    }

    // One Ozaki configuration: accuracy against the reference, then throughput.
    auto benchmark = [&](const char* name,
                         void (*launch_fn)(const float*, const float*, float*, int, int, int),
                         int inner_gemms)
    {
        auto launch = [&]() { launch_fn(device_a, device_b, device_c, M, N, K); };

        HIP_CHECK(hipMemset(device_c, 0, elements_c * sizeof(float)));
        launch();
        const hipError_t launch_status = hipGetLastError();
        if(launch_status != hipSuccess)
        {
            std::printf("   %-28s did not launch (%s)\n", name, hipGetErrorString(launch_status));
            return;
        }
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(
            hipMemcpy(host_c.data(), device_c, elements_c * sizeof(float), hipMemcpyDeviceToHost));

        const float ms = time_launch(launch);
        if(check)
        {
            const ErrorStats err = relative_error(host_c, host_ref);
            std::printf("   %-22s %2d GEMM  %8.2f TFLOPS  max %8.2e  mean %8.2e\n",
                        name,
                        inner_gemms,
                        tflops(ms),
                        err.max_rel,
                        err.mean_rel);
        }
        else
        {
            std::printf("   %-22s %2d GEMM  %8.2f TFLOPS\n", name, inner_gemms, tflops(ms));
        }
    };

    // Ozaki I, once per substrate the generation supports. Each substrate is built in its own
    // translation units and only declared here, in its own namespace. BF16 at S = 3x3 is
    // BF16x9: three slices hold all of FP32's significand bits.
    // TILE arrives already expanded to Config<...>, whose commas would split it into several
    // arguments if it were passed on to another macro, so each run macro is written out.
#define RUN_FP8(TILE, SA, SB)                                          \
    benchmark("ozaki-I fp8 S=" #SA "x" #SB,                            \
              ozaki_fp8::launch_ozaki<OzakiConfig<TILE, SA, SB>>,      \
              OzakiConfig<TILE, SA, SB>::inner_gemms);
#define RUN_FP16(TILE, SA, SB)                                         \
    benchmark("ozaki-I fp16 S=" #SA "x" #SB,                           \
              ozaki_fp16::launch_ozaki<OzakiConfig<TILE, SA, SB>>,     \
              OzakiConfig<TILE, SA, SB>::inner_gemms);
#define RUN_BF16(TILE, SA, SB)                                         \
    benchmark("ozaki-I bf16 S=" #SA "x" #SB,                           \
              ozaki_bf16::launch_ozaki<OzakiConfig<TILE, SA, SB>>,     \
              OzakiConfig<TILE, SA, SB>::inner_gemms);
#if defined(OZAKI_RDNA4)
    OZAKI_FP8_CONFIGS(RUN_FP8)
#endif
    OZAKI_FP16_CONFIGS(RUN_FP16)
    OZAKI_BF16_CONFIGS(RUN_BF16)
#undef RUN_BF16
#undef RUN_FP16
#undef RUN_FP8

    // The same BF16 scheme in one kernel: the split happens as the tiles are loaded, so there
    // is no split pass and no plane workspace.
#define RUN_BF16_FUSED(TILE)                                           \
    static_assert(FusedConfig<TILE>::slices == 3, "the label says 3x3"); \
    benchmark("bf16 fused S=3x3",                                      \
              ozaki_bf16::launch_fused<FusedConfig<TILE>>,             \
              FusedConfig<TILE>::inner_gemms);
    OZAKI_BF16_FUSED_CONFIGS(RUN_BF16_FUSED)
#undef RUN_BF16_FUSED

    // Ozaki II (INT8 / CRT) runs in the same harness on both generations. Its entry points are
    // built in the INT8 translation units and only declared here. Its inner_gemms count is r,
    // not S_A*S_B, so the GEMM column shows the linear-vs-quadratic difference directly.
#define RUN_CONFIG2(TILE, R)                                           \
    benchmark("ozaki-II r=" #R,                                        \
              launch_ozaki2<OzakiIIConfig<TILE, R>>,                   \
              OzakiIIConfig<TILE, R>::inner_gemms);
    OZAKI2_CONFIGS(RUN_CONFIG2)
#undef RUN_CONFIG2

    HIP_CHECK(hipFree(device_a));
    HIP_CHECK(hipFree(device_b));
    HIP_CHECK(hipFree(device_c));
}
} // namespace

int main()
{
    hipDeviceProp_t properties{};
    HIP_CHECK(hipGetDeviceProperties(&properties, 0));
    // HIP counts work-group processors on RDNA; each holds two compute units.
    // The PCI address tells which GPU ran when a system has more than one.
    std::printf("Device: %s (%s), %d WGPs (%d CUs), PCI %04x:%02x:%02x\n",
                properties.name,
                properties.gcnArchName,
                properties.multiProcessorCount,
                2 * properties.multiProcessorCount,
                properties.pciDomainID,
                properties.pciBusID,
                properties.pciDeviceID);

#if defined(OZAKI_RDNA4)
    const char* want = "gfx12";
    std::printf("Substrates: Ozaki I on FP8 E4M3, FP16 and BF16, Ozaki II on INT8 (RDNA4)\n");
#else
    const char* want = "gfx11";
    std::printf("Substrates: Ozaki I on FP16 and BF16, Ozaki II on INT8 (RDNA3)\n");
#endif
#if defined(OZAKI_TRIANGULAR)
    std::printf("Ozaki I slice products: pairs with p + q <= S + 1 only (OZAKI_TRIANGULAR)\n");
#else
    std::printf("Ozaki I slice products: all S_A x S_B pairs\n");
#endif
    if(!is_gfx1x(want))
    {
        std::cerr << "This build targets " << want << "; device " << properties.gcnArchName
                  << " does not match. Rebuild for this device's architecture." << std::endl;
        return error_exit_code;
    }

    hipblasLtHandle_t handle = nullptr;
    HIPBLASLT_CHECK(hipblasLtCreate(&handle));

    // Square shapes small enough for the host FP64 reference, so accuracy is checked, then
    // a larger LLM-layer shape that is timed only.
    run(1024, 1024, 1024, handle);
    run(2048, 2048, 2048, handle);
    run(8192, 8192, 8192, handle); // attention output projection (timed only)

    HIPBLASLT_CHECK(hipblasLtDestroy(handle));
#if defined(OZAKI_RDNA4)
    ozaki_fp8::ozaki_release_workspace();
#endif
    ozaki_fp16::ozaki_release_workspace();
    ozaki_bf16::ozaki_release_workspace();
    ozaki2_release_workspace();
    return 0;
}
