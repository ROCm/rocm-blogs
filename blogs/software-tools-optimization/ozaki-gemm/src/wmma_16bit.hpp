/***************************************************************************
 Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
***************************************************************************/

// Fragment layout shared by the 16-bit substrates, FP16 and BF16, on RDNA3 and RDNA4.
//
// Included by substrate_fp16.hpp and substrate_bf16.hpp, after each defines `substrate`,
// which the fragment loads read. Each derives its SubstratePolicy from Wmma16Layout and adds
// only `mma`, the one part that differs between them.
//
// Both instructions lay their operands out the same way. On RDNA3 a lane holds all sixteen
// K values of its row. On RDNA4 lanes 0-15 hold K values 0-7 and lanes 16-31 hold 8-15.
// The FP32 result follows the generation: on RDNA3 a lane holds column lane % 16 and rows
// (lane / 16) + 2 * i (per the matrix-instruction calculator, gfx1100
// v_wmma_f32_16x16x16_f16), on RDNA4 rows 8 * (lane / 16) + i, as in the FP8 policy.
#pragma once

/// \tparam Element  the vector element type the WMMA builtins take for this substrate.
template<typename Element>
struct Wmma16Layout
{
#if defined(OZAKI_RDNA4)
    using FragmentA = Element [[clang::ext_vector_type(8)]];
    using FragmentB = Element [[clang::ext_vector_type(8)]];
    /// Values a lane holds for one fragment: half of the 16-value K step.
    static constexpr int fragment_elems = 8;
#else
    using FragmentA = Element [[clang::ext_vector_type(16)]];
    using FragmentB = Element [[clang::ext_vector_type(16)]];
    /// Values a lane holds for one fragment: the whole 16-value K step.
    static constexpr int fragment_elems = 16;
#endif
    using Accumulator = float [[clang::ext_vector_type(8)]];
    using Output      = float;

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

    /// RDNA4: lane L holds column L % 16 and rows 8 * (L / 16) + i.
    /// RDNA3: lane L holds column L % 16 and rows (L / 16) + 2 * i.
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
