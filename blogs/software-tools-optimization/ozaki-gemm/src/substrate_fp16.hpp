/***************************************************************************
 Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
***************************************************************************/

// FP16 substrate: Ozaki I slices on RDNA3 and RDNA4.
//
// Included by gemm_common.hpp under OZAKI_FP16. Not meant to be included on its own.
#pragma once

/// One FP16 element.
using substrate = _Float16;
/// FP16 elements moved by one 128-bit access: 128 bits / 16 bits per value.
constexpr int elems_per_b128 = 8;
/// Elements appended to each LDS tile row so consecutive rows start in different bank groups.
constexpr int lds_pad = 8;

// The shared layout reads `substrate` tiles, so it comes after the type is defined.
#include "wmma_16bit.hpp"

// ---------------------------------------------------------------------------
// Round-trip, used by the split pass (split_fp8_fp16.hip).
//
// A slice is the input rounded to FP16. The residual carried to the next slice is the input
// minus that slice read back to FP32, which is exact. FP16 does not cover FP32's exponent
// range, so the split scales each row by a power of two first.
// ---------------------------------------------------------------------------

/// The split scales rows, and the result needs that scale divided back out.
constexpr bool split_scales_rows = true;

/// FP16 spans FP32's whole normal range at the magnitudes here, so the target only needs
/// to leave headroom for the accumulation. A power of two keeps the scale exact.
constexpr float substrate_split_target = 4096.0f;

__device__ __forceinline__ substrate to_substrate(float v)
{
    return static_cast<_Float16>(v);
}

__device__ __forceinline__ float from_substrate(substrate s)
{
    return static_cast<float>(s);
}

/// FP16 operands, FP32 accumulate. The builtins take _Float16 vectors.
struct SubstratePolicy : Wmma16Layout<_Float16>
{
    /// Each builtin sits behind its own device macro, so the host pass, which defines
    /// neither, sees an empty body rather than an unknown builtin.
    __device__ static void mma(Accumulator& acc, const FragmentA& a, const FragmentB& b)
    {
#if defined(OZAKI_DEVICE_RDNA4)
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, acc);
#elif defined(OZAKI_DEVICE_RDNA3)
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
#endif
    }
};
