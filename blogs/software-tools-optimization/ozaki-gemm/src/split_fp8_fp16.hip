/***************************************************************************
 Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
***************************************************************************/

// Ozaki-I split pre-pass and reconstruction epilogue.
//
// The split is the error-free transform at the heart of the Ozaki scheme (the mantissa slicing
// of arXiv:2606.06510, section 2.2, equations 1 and 2): an FP32 operand is scaled by a power
// of two and then decomposed into a sum of substrate-precision planes,
//
//     scaled = 2^e * x,   scaled = plane[0] + plane[1] + ... + plane[S-1] + residual,
//
// where each plane is a valid substrate float and `residual` is below the last plane's
// round-off. Composing the planes with the inner tensor-core GEMM and summing the partial
// products (kernel.hip) reproduces the FP32 product to within the residual the slice count
// leaves behind; more slices, less residual.
//
// The scale is stored as its base-2 exponent so reconstruction divides it back exactly.
//
// This file serves the FP8 and FP16 substrates. BF16 needs no scaling and has its own
// split, in split_bf16.hip.
#include "configs.hpp"
#include "gemm_common.hpp"

#if !defined(OZAKI_FP8) && !defined(OZAKI_FP16)
#error "split_fp8_fp16.hip is the FP8 and FP16 split; compile it with OZAKI_FP8 or OZAKI_FP16"
#endif

namespace OZAKI_NS
{
namespace
{
/// One block handles one row. Threads in the block stride across the K columns.
constexpr int split_threads = 256;

/// Largest finite magnitude the substrate represents, used to guard the scaled value
/// before the first rounding so a large row cannot saturate.
#if defined(OZAKI_FP8)
constexpr float substrate_max = 448.0f;
#else
constexpr float substrate_max = 65504.0f;
#endif

/// Reduces `value` to the maximum across the block into shared memory, returning it to
/// every thread. A plain shared-memory tree; the row length dwarfs the reduction cost.
__device__ float block_max(float value)
{
    __shared__ float scratch[split_threads];
    const int        t = threadIdx.x;
    scratch[t]         = value;
    __syncthreads();
    for(int stride = split_threads / 2; stride > 0; stride >>= 1)
    {
        if(t < stride)
        {
            scratch[t] = fmaxf(scratch[t], scratch[t + stride]);
        }
        __syncthreads();
    }
    return scratch[0];
}

/// Splits one row into `slices` planes plus a per-row power-of-two scale exponent.
__global__ void split_kernel(const float* __restrict__ in,
                             substrate* __restrict__ planes,
                             int* __restrict__ scale_e2,
                             int rows,
                             int K,
                             int slices)
{
    const int row = blockIdx.x;
    if(row >= rows)
    {
        return;
    }
    const float* row_in  = in + static_cast<size_t>(row) * K;
    const size_t plane_stride = static_cast<size_t>(rows) * K;

    // Largest magnitude in the row sets the scale: bring it to substrate_split_target so
    // the low-order planes stay representable. frexpf splits |max| into m*2^e with
    // m in [0.5, 1); choosing the exponent as a power of two keeps the scale exact.
    float local_max = 0.0f;
    for(int k = threadIdx.x; k < K; k += split_threads)
    {
        local_max = fmaxf(local_max, fabsf(row_in[k]));
    }
    const float row_max = block_max(local_max);

    int exponent = 0;
    if(row_max > 0.0f)
    {
        int   e   = 0;
        (void)frexpf(row_max, &e); // row_max in [2^(e-1), 2^e)
        // Scale so row_max * 2^exponent lands just below substrate_split_target.
        int target_e = 0;
        (void)frexpf(substrate_split_target, &target_e);
        exponent = target_e - e;
    }
    if(threadIdx.x == 0)
    {
        scale_e2[row] = exponent;
    }
    // ldexpf(1, e) forms the exact power of two 2^e directly, which the scaling relies on.
    const float scale = ldexpf(1.0f, exponent);

    for(int k = threadIdx.x; k < K; k += split_threads)
    {
        // Scale into the substrate's sweet spot, clamped so the first plane cannot saturate.
        float residual = row_in[k] * scale;
        residual       = fminf(fmaxf(residual, -substrate_max), substrate_max);

        for(int s = 0; s < slices; ++s)
        {
            const substrate plane = to_substrate(residual);
            planes[s * plane_stride + static_cast<size_t>(row) * K + k] = plane;
            // Peel this plane off; the remainder is what the next plane must represent.
            residual -= from_substrate(plane);
        }
    }
}

/// Divides each C entry by the product of its row's and column's power-of-two scales.
/// C is row-major [M][N]; A contributed the row scale, B the column scale.
__global__ void reconstruct_kernel(float* __restrict__ C,
                                   const int* __restrict__ scale_a_e2,
                                   const int* __restrict__ scale_b_e2,
                                   int M,
                                   int N)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if(index >= M * N)
    {
        return;
    }
    const int row = index / N;
    const int col = index % N;
    // C held 2^(dA_row + eB_col) * true; undo it exactly with a power-of-two divide.
    C[index] = ldexpf(C[index], -(scale_a_e2[row] + scale_b_e2[col]));
}

} // namespace

void split_operand(const float* in,
                   substrate*   planes,
                   int*         scale_e2,
                   int          rows,
                   int          K,
                   int          slices)
{
    const dim3 grid(rows);
    const dim3 block(split_threads);
    split_kernel<<<grid, block>>>(in, planes, scale_e2, rows, K, slices);
}

void reconstruct(float* C, const int* scale_a_e2, const int* scale_b_e2, int M, int N)
{
    constexpr int threads = 256;
    const dim3     grid((static_cast<long long>(M) * N + threads - 1) / threads);
    const dim3     block(threads);
    reconstruct_kernel<<<grid, block>>>(C, scale_a_e2, scale_b_e2, M, N);
}

} // namespace OZAKI_NS
