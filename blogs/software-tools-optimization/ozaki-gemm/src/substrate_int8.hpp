/***************************************************************************
 Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
***************************************************************************/

// INT8 substrate: Ozaki II residues on RDNA3 and RDNA4.
//
// Included by gemm_common.hpp under OZAKI_INT8. Not meant to be included on its own. The
// split is integer scaling rather than mantissa slicing, so it lives in garner.hip.
#pragma once

/// One INT8 residue. The same width as an FP8 element, so the copy and padding constants
/// match the FP8 build and the INT8 kernel is the one that ran there.
using substrate = residue_t;
constexpr int elems_per_b128 = 16;
constexpr int lds_pad        = 16;

// Residues are non-negative and below 128, so the instruction reads both operands as
// unsigned (the two sign flags are false) and accumulates exactly in INT32. Clamping is off:
// the modulus bound keeps every partial sum well inside INT32, so wrap-around cannot occur.
//
// The two generations lay the operands out differently, exactly as the FP8 and FP16
// policies do. On RDNA4 a lane holds eight K values, packed into two 32-bit registers, and
// lanes 16-31 take the second eight. On RDNA3 a lane holds all sixteen, in four registers.
// The 32-bit result layout differs in the same way, so store_c follows the generation too.
struct Int8Policy
{
#if defined(OZAKI_RDNA4)
    using FragmentA = int [[clang::ext_vector_type(2)]];
    using FragmentB = int [[clang::ext_vector_type(2)]];
    /// INT8 values a lane holds for one fragment: half of the 16-value K step.
    static constexpr int fragment_elems = 8;
#else
    using FragmentA = int [[clang::ext_vector_type(4)]];
    using FragmentB = int [[clang::ext_vector_type(4)]];
    /// INT8 values a lane holds for one fragment: the whole 16-value K step.
    static constexpr int fragment_elems = 16;
#endif
    using Accumulator = int [[clang::ext_vector_type(8)]];
    using Output      = int;

    /// RDNA4: lanes 0-15 read K values 0-7 and lanes 16-31 read 8-15. RDNA3: every lane
    /// reads all sixteen, so there is no per-lane offset.
    __device__ static int k_offset(int lane)
    {
#if defined(OZAKI_RDNA4)
        return fragment_elems * (lane / wmma_tile);
#else
        (void)lane;
        return 0;
#endif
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

    /// Each builtin sits behind its own device macro, so the host pass, which defines
    /// neither, sees an empty body rather than an unknown builtin.
    __device__ static void mma(Accumulator& acc, const FragmentA& a, const FragmentB& b)
    {
#if defined(OZAKI_DEVICE_RDNA4)
        acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(/*a_signed=*/false,
                                                               a,
                                                               /*b_signed=*/false,
                                                               b,
                                                               acc,
                                                               /*clamp=*/false);
#elif defined(OZAKI_DEVICE_RDNA3)
        acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(/*a_signed=*/false,
                                                         a,
                                                         /*b_signed=*/false,
                                                         b,
                                                         acc,
                                                         /*clamp=*/false);
#endif
    }

    /// RDNA4: lane L holds column L % 16 and rows 8 * (L / 16) + i, as in the FP8 policy.
    /// RDNA3: lane L holds column L % 16 and rows (L / 16) + 2 * i, as in the FP16 policy.
    /// Writes INT32 rather than FP32. The modular reduction happens later, in Garner.
    template<bool Accumulate>
    __device__ static void store_c(
        const Accumulator& acc, Output* C, int tile_row, int tile_col, int M, int N, int lane)
    {
        const int col = tile_col + lane % wmma_tile;
        if(col >= N)
        {
            return;
        }
#if defined(OZAKI_RDNA4)
        const int     first_row = tile_row + acc_rows_per_lane * (lane / wmma_tile);
        constexpr int row_step  = 1;
#else
        const int     first_row = tile_row + lane / wmma_tile;
        constexpr int row_step  = 2;
#endif
        for(int i = 0; i < acc_rows_per_lane; ++i)
        {
            const int row = first_row + row_step * i;
            if(row < M)
            {
                Output* out = &C[row * N + col];
                *out        = Accumulate ? *out + acc[i] : acc[i];
            }
        }
    }
};
