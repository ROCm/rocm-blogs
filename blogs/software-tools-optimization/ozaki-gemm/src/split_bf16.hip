/***************************************************************************
 Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
***************************************************************************/

// BF16 split pre-pass, for the BF16 Ozaki I path that runs the inner GEMM once per slice pair.
//
// BF16 shares FP32's exponent range, so unlike the FP8 and FP16 split (split_fp8_fp16.hip)
// this one needs no per-row scale and leaves nothing to reconstruct. Each value is cut into
// three BF16 parts by truncation (split_to_bf16 in substrate_bf16.hpp), which holds all 24
// significand bits of a normal FP32 value. The fused kernel (fused_bf16.hip) does the same
// split as it loads its tiles, and needs no pre-pass at all.
#include "configs.hpp"
#include "gemm_common.hpp"

#if !defined(OZAKI_BF16)
#error "split_bf16.hip is the BF16 split; compile it with OZAKI_BF16"
#endif

namespace OZAKI_NS
{
namespace
{
/// Threads per block of the elementwise split.
constexpr int split_threads = 256;

/// Splits every element into `slices` BF16 planes, plane-major.
__global__ void split_kernel(const float* __restrict__ in,
                             substrate* __restrict__ planes,
                             size_t count,
                             int    slices)
{
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for(size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < count;
        index += stride)
    {
        substrate parts[max_slices];
        split_to_bf16(in[index], parts, slices);
        for(int s = 0; s < slices; ++s)
        {
            planes[s * count + index] = parts[s];
        }
    }
}
} // namespace

/// The BF16 split ignores `scale_e2`: there is no row scaling to record.
void split_operand(const float* in,
                   substrate*   planes,
                   int* /*scale_e2*/,
                   int rows,
                   int K,
                   int slices)
{
    const size_t count  = static_cast<size_t>(rows) * K;
    const size_t blocks = (count + split_threads - 1) / split_threads;
    // A grid-stride loop covers what a capped grid does not reach.
    const dim3 grid(static_cast<unsigned>(blocks < 65536 ? blocks : 65536));
    const dim3 block(split_threads);
    split_kernel<<<grid, block>>>(in, planes, count, slices);
}
} // namespace OZAKI_NS
