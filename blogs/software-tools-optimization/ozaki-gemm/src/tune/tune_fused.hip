/***************************************************************************
 Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
***************************************************************************/

// Times one fused BF16 tile shape, for the tuning sweep driven by tune.py.
//
// tune.py builds this file once per candidate, with the tile shape on the command line
//
//   -DTUNE_BM=128 -DTUNE_BN=128 -DTUNE_BK=32 -DTUNE_WM=2 -DTUNE_WN=4
//
// plus the generation gate and OZAKI_BF16. It times exactly that tile, with no automatic tile
// choice, and prints one CSV line per problem shape given as MxNxK arguments, in the same
// format as tune_plane.hip:
//
//   M,N,K,median_ms,tflops,max_rel_err
//
// The inputs are FP32, as the fused kernel takes them. The error column spot-checks 256 output
// entries against a host FP64 dot product, normalized by the largest reference magnitude among
// them, so it shows whether a tile keeps the fused kernel's FP32-level accuracy.
#define OZAKI_KERNEL_ONLY
#include "../fused_bf16.hip"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#if !defined(TUNE_SLICES)
#define TUNE_SLICES 3
#endif

using TuneTile = FusedTile<TUNE_BM, TUNE_BN, TUNE_BK, TUNE_WM, TUNE_WN, TUNE_SLICES>;

namespace
{
/// Times the candidate at one shape and spot-checks its output.
void run_shape(int M, int N, int K, int iterations, int repeats)
{
    const size_t elements_a = static_cast<size_t>(M) * K;
    const size_t elements_b = static_cast<size_t>(N) * K;
    const size_t elements_c = static_cast<size_t>(M) * N;

    std::mt19937                          generator(42);
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
    std::vector<float>                    host_a(elements_a);
    std::vector<float>                    host_b(elements_b);
    for(auto& value : host_a)
    {
        value = distribution(generator);
    }
    for(auto& value : host_b)
    {
        value = distribution(generator);
    }

    float* device_a = nullptr;
    float* device_b = nullptr;
    float* device_c = nullptr;
    HIP_CHECK(hipMalloc(&device_a, elements_a * sizeof(float)));
    HIP_CHECK(hipMalloc(&device_b, elements_b * sizeof(float)));
    HIP_CHECK(hipMalloc(&device_c, elements_c * sizeof(float)));
    HIP_CHECK(hipMemcpy(device_a, host_a.data(), elements_a * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(device_b, host_b.data(), elements_b * sizeof(float), hipMemcpyHostToDevice));

    const auto launch
        = [&] { ozaki_bf16::launch_tile<TuneTile>(device_a, device_b, device_c, M, N, K); };

    // Warm up, and report a launch failure (for example, too many resources) as a result.
    for(int i = 0; i < 3; ++i)
    {
        launch();
    }
    const hipError_t status = hipGetLastError();
    if(status != hipSuccess)
    {
        std::printf("%d,%d,%d,error,%s\n", M, N, K, hipGetErrorString(status));
        HIP_CHECK(hipFree(device_a));
        HIP_CHECK(hipFree(device_b));
        HIP_CHECK(hipFree(device_c));
        return;
    }
    HIP_CHECK(hipDeviceSynchronize());

    // Median over repeats of the mean time of a batch of back-to-back launches.
    hipEvent_t start;
    hipEvent_t stop;
    HIP_CHECK(hipEventCreate(&start));
    HIP_CHECK(hipEventCreate(&stop));
    std::vector<float> batch_ms;
    for(int r = 0; r < repeats; ++r)
    {
        HIP_CHECK(hipEventRecord(start));
        for(int i = 0; i < iterations; ++i)
        {
            launch();
        }
        HIP_CHECK(hipEventRecord(stop));
        HIP_CHECK(hipEventSynchronize(stop));
        float ms = 0.0f;
        HIP_CHECK(hipEventElapsedTime(&ms, start, stop));
        batch_ms.push_back(ms / iterations);
    }
    std::sort(batch_ms.begin(), batch_ms.end());
    const double median_ms = batch_ms[batch_ms.size() / 2];
    const double tflops    = 2.0 * M * N * static_cast<double>(K) / (median_ms * 1e-3) / 1e12;

    // Spot check against a host FP64 dot product. A is [M][K] row-major, B is [N][K].
    std::vector<float> host_c(elements_c);
    HIP_CHECK(hipMemcpy(host_c.data(), device_c, elements_c * sizeof(float), hipMemcpyDeviceToHost));
    double max_abs_err = 0.0;
    double max_abs_ref = 0.0;
    for(int sample = 0; sample < 256; ++sample)
    {
        const int m   = static_cast<int>(generator() % M);
        const int n   = static_cast<int>(generator() % N);
        double    ref = 0.0;
        for(int k = 0; k < K; ++k)
        {
            ref += static_cast<double>(host_a[static_cast<size_t>(m) * K + k])
                   * static_cast<double>(host_b[static_cast<size_t>(n) * K + k]);
        }
        const double got = static_cast<double>(host_c[static_cast<size_t>(m) * N + n]);
        max_abs_err      = std::max(max_abs_err, std::fabs(got - ref));
        max_abs_ref      = std::max(max_abs_ref, std::fabs(ref));
    }
    const double rel_err = max_abs_err / (max_abs_ref > 0.0 ? max_abs_ref : 1.0);

    std::printf("%d,%d,%d,%.4f,%.2f,%.3e\n", M, N, K, median_ms, tflops, rel_err);

    HIP_CHECK(hipEventDestroy(start));
    HIP_CHECK(hipEventDestroy(stop));
    HIP_CHECK(hipFree(device_a));
    HIP_CHECK(hipFree(device_b));
    HIP_CHECK(hipFree(device_c));
}
} // namespace

int main(int argc, char** argv)
{
    const char* iterations_env = std::getenv("TUNE_ITERS");
    const char* repeats_env    = std::getenv("TUNE_REPEATS");
    const int   iterations     = iterations_env != nullptr ? std::atoi(iterations_env) : 10;
    const int   repeats        = repeats_env != nullptr ? std::atoi(repeats_env) : 5;

    for(int i = 1; i < argc; ++i)
    {
        int M = 0;
        int N = 0;
        int K = 0;
        if(std::sscanf(argv[i], "%dx%dx%d", &M, &N, &K) != 3 || M <= 0 || N <= 0 || K <= 0)
        {
            std::fprintf(stderr, "bad shape '%s', expected MxNxK\n", argv[i]);
            return error_exit_code;
        }
        run_shape(M, N, K, iterations, repeats);
    }
    return 0;
}
