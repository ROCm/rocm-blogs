/***************************************************************************
 Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
***************************************************************************/

// Times one inner-GEMM tile shape, for the tuning sweep driven by tune.py.
//
// tune.py builds this file once per candidate, with the tile shape on the command line
//
//   -DTUNE_BM=192 -DTUNE_BN=192 -DTUNE_BK=128 -DTUNE_WM=2 -DTUNE_WN=4 -DTUNE_SINGLE=1
//
// plus the same generation and element gates build.sh uses. It times exactly that tile, with
// no automatic tile choice, and prints one CSV line per problem shape given as MxNxK arguments:
//
//   M,N,K,median_ms,tflops,max_rel_err
//
// The error column spot-checks 256 output entries against a host FP64 dot product, normalized
// by the largest reference magnitude among them. INT8 residue products are exact, so any
// nonzero error there is a bug; floating-point substrates differ only by accumulation order.
#define OZAKI_KERNEL_ONLY
#include "../kernel.hip"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using TuneTile = Config<TUNE_BM, TUNE_BN, TUNE_BK, TUNE_WM, TUNE_WN, TUNE_SINGLE != 0>;

#if defined(OZAKI_INT8)
using TunePolicy = Int8Policy;
#else
using TunePolicy = SubstratePolicy;
#endif
using Output = typename TunePolicy::Output;

namespace
{
#if defined(OZAKI_INT8)
/// Residues of the moduli below 128, as the Ozaki II split produces them.
substrate random_value(std::mt19937& generator)
{
    return static_cast<substrate>(generator() % 127);
}
double value_of(substrate s)
{
    return static_cast<double>(s);
}
#elif defined(OZAKI_FP16)
substrate random_value(std::mt19937& generator)
{
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
    return static_cast<substrate>(distribution(generator));
}
double value_of(substrate s)
{
    return static_cast<double>(static_cast<float>(s));
}
#elif defined(OZAKI_BF16)
/// A BF16 value is the upper 16 bits of an FP32 encoding.
substrate random_value(std::mt19937& generator)
{
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
    const float                           value = distribution(generator);
    unsigned int                          bits  = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return static_cast<substrate>(bits >> 16);
}
double value_of(substrate s)
{
    const unsigned int bits  = static_cast<unsigned int>(s) << 16;
    float              value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return static_cast<double>(value);
}
#else // OZAKI_FP8: OCP E4M3 bytes, skipping the two NaN encodings
substrate random_value(std::mt19937& generator)
{
    unsigned char byte = static_cast<unsigned char>(generator() & 0xFF);
    if((byte & 0x7F) == 0x7F)
    {
        byte ^= 1;
    }
    return byte;
}
double value_of(substrate s)
{
    const unsigned char byte     = static_cast<unsigned char>(s);
    const int           exponent = (byte >> 3) & 0xF;
    const int           mantissa = byte & 0x7;
    const double        magnitude
        = exponent == 0 ? std::ldexp(mantissa / 8.0, -6)
                        : std::ldexp(1.0 + mantissa / 8.0, exponent - 7);
    return (byte & 0x80) ? -magnitude : magnitude;
}
#endif

/// Times the candidate at one shape and spot-checks its output.
void run_shape(int M, int N, int K, int iterations, int repeats)
{
    const size_t elements_a = static_cast<size_t>(M) * K;
    const size_t elements_b = static_cast<size_t>(N) * K;
    const size_t elements_c = static_cast<size_t>(M) * N;

    std::mt19937           generator(42);
    std::vector<substrate> host_a(elements_a);
    std::vector<substrate> host_b(elements_b);
    for(auto& value : host_a)
    {
        value = random_value(generator);
    }
    for(auto& value : host_b)
    {
        value = random_value(generator);
    }

    substrate* device_a = nullptr;
    substrate* device_b = nullptr;
    Output*    device_c = nullptr;
    HIP_CHECK(hipMalloc(&device_a, elements_a * sizeof(substrate)));
    HIP_CHECK(hipMalloc(&device_b, elements_b * sizeof(substrate)));
    HIP_CHECK(hipMalloc(&device_c, elements_c * sizeof(Output)));
    HIP_CHECK(hipMemcpy(
        device_a, host_a.data(), elements_a * sizeof(substrate), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(
        device_b, host_b.data(), elements_b * sizeof(substrate), hipMemcpyHostToDevice));

    const auto launch = [&]
    { launch_plane<TunePolicy, TuneTile, false>(device_a, device_b, device_c, M, N, K); };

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
    std::vector<Output> host_c(elements_c);
    HIP_CHECK(hipMemcpy(host_c.data(), device_c, elements_c * sizeof(Output), hipMemcpyDeviceToHost));
    double max_abs_err = 0.0;
    double max_abs_ref = 0.0;
    for(int sample = 0; sample < 256; ++sample)
    {
        const int m   = static_cast<int>(generator() % M);
        const int n   = static_cast<int>(generator() % N);
        double    ref = 0.0;
        for(int k = 0; k < K; ++k)
        {
            ref += value_of(host_a[static_cast<size_t>(m) * K + k])
                   * value_of(host_b[static_cast<size_t>(n) * K + k]);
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
