/***************************************************************************
 Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
***************************************************************************/

// FP8 E4M3 substrate: Ozaki I slices on RDNA4 (RDNA3 has no FP8 WMMA).
//
// Included by gemm_common.hpp under OZAKI_FP8. Not meant to be included on its own.
#pragma once

/// One FP8 element. E4M3 is the format all slices use.
using substrate = __hip_fp8_storage_t;
/// FP8 elements moved by one 128-bit access: 128 bits / 8 bits per value.
constexpr int elems_per_b128 = 16;
/// Elements appended to each LDS tile row so consecutive rows start in different bank groups.
constexpr int lds_pad = 16;

// ---------------------------------------------------------------------------
// Round-trip, used by the split pass (split_fp8_fp16.hip).
//
// A slice is the input rounded to E4M3. The residual carried to the next slice is the input
// minus that slice read back to FP32, so `to_substrate` then `from_substrate` must round-trip
// an E4M3 value exactly.
//
// E4M3's four exponent bits leave little room below 1.0, so the split first scales each row
// to bring its largest magnitude near the top of the range, keeping the low-order slices
// representable.
// ---------------------------------------------------------------------------

/// The split scales rows, and the result needs that scale divided back out.
constexpr bool split_scales_rows = true;

/// Scale target for a row's largest magnitude. frexpf puts the scaled max in
/// [target, 2*target), so target must be a power of two with 2*target <= E4M3's 448 max:
/// 128 lands the max in [128, 256), clear of saturation.
constexpr float substrate_split_target = 128.0f;

__device__ __forceinline__ substrate to_substrate(float v)
{
    return __hip_cvt_float_to_fp8(v, __HIP_SATFINITE, __HIP_E4M3);
}

__device__ __forceinline__ float from_substrate(substrate s)
{
    const __half_raw raw = __hip_cvt_fp8_to_halfraw(s, __HIP_E4M3);
    return __half2float(__half(raw));
}

/// RDNA4 FP8: 8 elements per lane, packed into two 32-bit registers, FP32 accumulate.
struct SubstratePolicy
{
    using FragmentA   = int [[clang::ext_vector_type(2)]];
    using FragmentB   = int [[clang::ext_vector_type(2)]];
    using Accumulator = float [[clang::ext_vector_type(8)]];
    /// Element type of the output matrix C the policy writes.
    using Output = float;

    /// FP8 values a lane holds for one fragment.
    static constexpr int fragment_elems = 8;

    /// Lanes 0-15 read K values 0-7, lanes 16-31 read 8-15.
    __device__ static int k_offset(int lane)
    {
        return fragment_elems * (lane / wmma_tile);
    }

    __device__ static int lane_base(int lane, int stride)
    {
        return (lane % wmma_tile) * stride + k_offset(lane);
    }

    __device__ static void
        load_a(FragmentA& fragment, const substrate* tile, int row, int k, int lane, int stride)
    {
        const int offset = (row + lane % wmma_tile) * stride + k + k_offset(lane);
        __builtin_memcpy(&fragment, &tile[offset], sizeof(fragment));
    }

    __device__ static void
        load_b(FragmentB& fragment, const substrate* tile, int col, int k, int lane, int stride)
    {
        const int offset = (col + lane % wmma_tile) * stride + k + k_offset(lane);
        __builtin_memcpy(&fragment, &tile[offset], sizeof(fragment));
    }

    template<typename Fragment>
    __device__ static void load_at(Fragment& fragment, const substrate* at)
    {
        __builtin_memcpy(&fragment, at, sizeof(fragment));
    }

    __device__ static void mma(Accumulator& acc, const FragmentA& a, const FragmentB& b)
    {
#if defined(OZAKI_DEVICE_RDNA4)
        acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, acc);
#endif
    }

    /// Lane L holds column L % 16 and rows 8 * (L / 16) + i of the 16x16 output tile.
    template<bool Accumulate>
    __device__ static void store_c(
        const Accumulator& acc, Output* C, int tile_row, int tile_col, int M, int N, int lane)
    {
        const int col = tile_col + lane % wmma_tile;
        if(col >= N)
        {
            return;
        }
        const int first_row = tile_row + acc_rows_per_lane * (lane / wmma_tile);
        for(int i = 0; i < acc_rows_per_lane; ++i)
        {
            const int row = first_row + i;
            if(row < M)
            {
                Output* out = &C[row * N + col];
                *out        = Accumulate ? *out + acc[i] : acc[i];
            }
        }
    }
};
