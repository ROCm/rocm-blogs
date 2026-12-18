/***************************************************************************
 Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
***************************************************************************/

// BF16 substrate: BF16x9 (Ozaki I on BF16 slices) on RDNA3 and RDNA4.
//
// Included by gemm_common.hpp under OZAKI_BF16. Not meant to be included on its own.
#pragma once

/// One BF16 element, held as its 16 bits: the upper half of the FP32 encoding. The WMMA
/// builtins take BF16 operands as 16-bit integer vectors, so no arithmetic type is needed.
using substrate = unsigned short;
/// The same width as FP16, so the copy and padding constants match the FP16 build.
constexpr int elems_per_b128 = 8;
constexpr int lds_pad        = 8;

// The shared layout reads `substrate` tiles, so it comes after the type is defined.
#include "wmma_16bit.hpp"

/// BF16 has FP32's exponent range, so the split needs no scaling and no reconstruction.
constexpr bool split_scales_rows = false;

/// Splits one FP32 value into `slices` BF16 parts, without scaling. Used by the split pass
/// (split_bf16.hip) and by the fused kernel (fused_bf16.hip).
///
/// A BF16 value is the upper 16 bits of an FP32 encoding, so masking off the lower 16 bits
/// truncates a value to BF16. Subtracting the truncated value is exact, because the
/// difference has at most 16 significant bits, and the remainder is split the same way.
/// Three parts hold all 24 significand bits of a normal FP32 value. Near the bottom of
/// FP32's range the low parts fall below BF16's normal range and lose bits. Infinities and
/// NaNs go into the first part whole, with NaN kept as a quiet-NaN pattern, which truncation
/// alone could turn into infinity.
__device__ __forceinline__ void split_to_bf16(float value, substrate* parts, int slices)
{
    if(!isfinite(value))
    {
        parts[0] = static_cast<substrate>(isnan(value) ? 0x7FC0u : __float_as_uint(value) >> 16);
        for(int s = 1; s < slices; ++s)
        {
            parts[s] = 0;
        }
        return;
    }
    for(int s = 0; s < slices; ++s)
    {
        const unsigned bits = __float_as_uint(value) & 0xFFFF0000u;
        parts[s]            = static_cast<substrate>(bits >> 16);
        value -= __uint_as_float(bits);
    }
}

/// BF16 operands, FP32 accumulate. The builtins take BF16 operands as 16-bit integer vectors.
struct SubstratePolicy : Wmma16Layout<short>
{
    /// Each builtin sits behind its own device macro, so the host pass, which defines
    /// neither, sees an empty body rather than an unknown builtin.
    __device__ static void mma(Accumulator& acc, const FragmentA& a, const FragmentB& b)
    {
#if defined(OZAKI_DEVICE_RDNA4)
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, acc);
#elif defined(OZAKI_DEVICE_RDNA3)
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc);
#endif
    }
};
