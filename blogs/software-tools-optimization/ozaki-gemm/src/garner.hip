/***************************************************************************
 Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
***************************************************************************/

// Ozaki-II pre-pass and reconstruction: integer scaling into residue planes, and the
// Chinese Remainder Theorem (Garner's algorithm) that rebuilds the exact product.
//
// The scheme (arXiv:2606.06510, section 2.3) is:
//
//   1. Scale each operand row/column by a power of two so its largest magnitude lands just
//      below 2^int_bits, and round to the nearest integer. The integer product then fits in
//      the modulus product M = prod(m_i), which the driver sizes so M > 2*max|product|.
//   2. Reduce each scaled integer modulo each of the r moduli, giving r INT8 residue planes.
//   3. One INT8 modular GEMM per modulus (kernel.hip) yields r INT32 residue products.
//   4. Garner's algorithm recombines the r residues of each output into the exact signed
//      integer, which a power-of-two divide returns to FP32.
//
// Only this file's integer scaling and reconstruction are new; the modular GEMM is the same
// tensor-core kernel the FP8 path uses, retyped to INT8/INT32.
//
// This file is Ozaki II only. build.sh compiles it under OZAKI_INT8, on RDNA3 and RDNA4.
#include "configs.hpp"
#include "gemm_common.hpp"

#if !defined(OZAKI_INT8)
#error "garner.hip is the Ozaki II pre-pass and reconstruction; compile it with -DOZAKI_INT8"
#endif

namespace
{
constexpr int split_threads = 256;

/// Reduces `value` to the maximum across the block, returning it to every thread.
__device__ float block_max_crt(float value)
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

/// Non-negative remainder of a signed integer: `((v % m) + m) % m`, so residues stay in
/// [0, m) and fit the unsigned INT8 the tensor core consumes.
__device__ __forceinline__ int nonneg_mod(int v, int m)
{
    const int r = v % m;
    return r < 0 ? r + m : r;
}

/// Scales one row to integers and writes its r residue planes.
///
/// The scale is a power of two bringing the row's largest magnitude just below 2^int_bits:
/// with the max in [2^(int_bits-1), 2^int_bits), every rounded integer has at most int_bits
/// significant bits, which is what bounds the product below M/2.
__global__ void split_crt_kernel(const float* __restrict__ in,
                                 residue_t* __restrict__ planes,
                                 int* __restrict__ scale_e2,
                                 const int* __restrict__ moduli,
                                 int rows,
                                 int K,
                                 int r,
                                 int int_bits)
{
    const int row = blockIdx.x;
    if(row >= rows)
    {
        return;
    }
    const float* row_in       = in + static_cast<size_t>(row) * K;
    const size_t plane_stride = static_cast<size_t>(rows) * K;

    float local_max = 0.0f;
    for(int k = threadIdx.x; k < K; k += split_threads)
    {
        local_max = fmaxf(local_max, fabsf(row_in[k]));
    }
    const float row_max = block_max_crt(local_max);

    // Land the max in [2^(int_bits-1), 2^int_bits): exponent = int_bits - (floor(log2 max)+1).
    int exponent = 0;
    if(row_max > 0.0f)
    {
        int e = 0;
        (void)frexpf(row_max, &e); // row_max in [2^(e-1), 2^e), so floor(log2)+1 == e
        exponent = int_bits - e;
    }
    if(threadIdx.x == 0)
    {
        scale_e2[row] = exponent;
    }
    // ldexpf(1, e) forms 2^e by setting the exponent field directly: exact and cheaper than
    // a general exp2f, and exactness is required so the reconstruction divide is lossless.
    const float scale     = ldexpf(1.0f, exponent);
    const int   int_limit = (1 << int_bits);

    for(int k = threadIdx.x; k < K; k += split_threads)
    {
        // Scale and round to the nearest integer, clamped to the representable width so a
        // rounding tie at the top cannot exceed the bound the modulus product assumes.
        int scaled = static_cast<int>(lrintf(row_in[k] * scale));
        scaled     = max(min(scaled, int_limit), -int_limit);

        const size_t base = static_cast<size_t>(row) * K + k;
        for(int i = 0; i < r; ++i)
        {
            planes[i * plane_stride + base] = static_cast<residue_t>(nonneg_mod(scaled, moduli[i]));
        }
    }
}

/// Rebuilds each output from its r residues by Garner's algorithm, then rescales to FP32.
///
/// Garner computes mixed-radix digits v_i so that value = v_0 + v_1 m_0 + v_2 m_0 m_1 + ....
/// Digit i is found by peeling off the digits already known, one modulus at a time:
/// starting from res_i, for each j < i replace t with (t - v_j) * (m_j)^-1 (mod m_i). The
/// pairwise inverses (m_j)^-1 mod m_i are precomputed on the host in `garner_inv[i*r + j]`.
/// The reconstructed value is mapped from [0, M) to the signed range and divided by the
/// power-of-two scale the split applied.
__global__ void garner_kernel(const int* __restrict__ residues,
                              float* __restrict__ C,
                              const int* __restrict__ moduli,
                              const int* __restrict__ garner_inv,
                              const int* __restrict__ scale_a_e2,
                              const int* __restrict__ scale_b_e2,
                              int M,
                              int N,
                              int r)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if(index >= M * N)
    {
        return;
    }
    const size_t plane_stride = static_cast<size_t>(M) * N;

    // Mixed-radix digits. r <= max_moduli, so the small fixed arrays live in registers.
    //
    // The whole recurrence stays in INT32. The raw modular-GEMM output is a sum of K products
    // of values below 127, so it is at most K*127^2 ~ 1.3e8 for K up to 8192 — well inside
    // INT32; the initial reduction brings it to [0, m). After that each digit v_j is below its
    // modulus and every product is below max_modulus^2 = 127*126 < 2^14. Only the final
    // positional sum needs 64 bits, since the radix grows past 2^31.
    int v[max_moduli];
    for(int i = 0; i < r; ++i)
    {
        const int m = moduli[i];
        int       t = residues[static_cast<size_t>(i) * plane_stride + index] % m;
        for(int j = 0; j < i; ++j)
        {
            t = (t - v[j]) % m;
            if(t < 0)
            {
                t += m;
            }
            t = (t * garner_inv[i * r + j]) % m;
        }
        v[i] = t;
    }

    // Reconstruct the integer in 64-bit: M can reach ~2^54, past FP32 and INT32 range.
    long long value = 0;
    long long radix = 1;
    long long Mprod = 1;
    for(int i = 0; i < r; ++i)
    {
        value += static_cast<long long>(v[i]) * radix;
        radix *= moduli[i];
        Mprod *= moduli[i];
    }
    if(value >= Mprod / 2)
    {
        value -= Mprod;
    }

    // Undo the power-of-two scaling exactly: C = value / 2^(dA_row + eB_col).
    const int row = index / N;
    const int col = index % N;
    C[index]      = ldexpf(static_cast<float>(value), -(scale_a_e2[row] + scale_b_e2[col]));
}
} // namespace

void split_operand_crt(const float* in,
                       residue_t*   planes,
                       int*         scale_e2,
                       const int*   moduli,
                       int          rows,
                       int          K,
                       int          r,
                       int          int_bits)
{
    const dim3 grid(rows);
    const dim3 block(split_threads);
    split_crt_kernel<<<grid, block>>>(in, planes, scale_e2, moduli, rows, K, r, int_bits);
}

void garner_reconstruct(const int* residues,
                        float*     C,
                        const int* moduli,
                        const int* garner_inv,
                        const int* scale_a_e2,
                        const int* scale_b_e2,
                        int        M,
                        int        N,
                        int        r)
{
    constexpr int threads = 256;
    const dim3     grid((static_cast<long long>(M) * N + threads - 1) / threads);
    const dim3     block(threads);
    garner_kernel<<<grid, block>>>(
        residues, C, moduli, garner_inv, scale_a_e2, scale_b_e2, M, N, r);
}

