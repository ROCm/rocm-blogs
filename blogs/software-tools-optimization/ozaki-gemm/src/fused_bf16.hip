/***************************************************************************
 Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
***************************************************************************/

// Fused BF16 GEMM: BF16x9 (or BF16x6 with OZAKI_TRIANGULAR) in a single kernel.
//
// The BF16 Ozaki I path in kernel.hip splits A and B into three BF16 planes in a workspace,
// then runs the inner GEMM once per slice pair. This kernel does the same arithmetic in one
// launch. Each block loads FP32 tiles of A and B, splits every value into three BF16 parts
// while writing them to LDS (split_to_bf16 in substrate_bf16.hpp), and multiplies the slice
// pairs into FP32 accumulators. The FP32 operands are read once, nothing is written back
// between products, and no workspace is needed.
//
// BF16 shares FP32's exponent range, so there is no per-row scaling and no reconstruction:
// the accumulator holds the result directly.
//
// The kernel keeps the inner GEMM's structure, but is simpler than the fold in kernel.hip:
//
//   - the next K tile's FP32 values are loaded into registers while the current one is
//     multiplied, then split and written to a single LDS buffer between two barriers;
//   - for each 16-wide K step a wave reads all B fragments of all planes, then one A plane
//     at a time, and issues every slice-pair product it uses (uses_slice_pair in configs.hpp);
//   - each output tile has two accumulators, one for the leading product A0*B0 and one for
//     every other pair, added once at the end.
//
// The second accumulator is for accuracy. The other products are smaller than A0*B0 by a
// factor of 2^7 or more. Added into the accumulator that holds the A0*B0 sum, each matrix
// instruction rounds them against that sum's much larger exponent, and the error builds up
// over K. In their own accumulator they keep their bits, as they do in the pipeline, where
// every slice pair is a separate GEMM.
//
// Loops over fragments, accumulators and planes run through static_for, which hands each
// iteration a compile-time index, so those values stay in registers.
//
// A is [M][K] row-major, B is [N][K] column-major, C is [M][N] row-major, as elsewhere. K must
// be a multiple of the tile's K depth: a K tile that ran past the end of a row would read the
// start of the next one.
//
// tune/tune_fused.hip includes this file with OZAKI_KERNEL_ONLY defined, to time one tile
// shape on its own. That drops the entry points at the end, which name the default tiles.
#include "configs.hpp"
#include "gemm_common.hpp"

#include <cstdio>
#include <cstdlib>
#include <utility>

#if !defined(OZAKI_BF16)
#error "fused_bf16.hip is the fused BF16 kernel; compile it with OZAKI_BF16"
#endif

static_assert(OZAKI_BF16_FUSED_TILE_LARGE::slices == OZAKI_BF16_FUSED_TILE_SMALL::slices,
              "the large and small fused tiles must split into the same number of slices");

namespace ozaki_bf16
{
namespace
{
/// Four FP32 values, what one 128-bit global load moves.
using float4_vec = float [[clang::ext_vector_type(4)]];
/// Four BF16 values, what one 64-bit LDS store moves.
using bf16x4_vec = substrate [[clang::ext_vector_type(4)]];

/// Calls `body(std::integral_constant<int, I>{})` for I = 0 .. Count-1. Each iteration sees
/// its index as a compile-time constant, so an array indexed by it stays in registers.
template<typename Body, int... I>
__device__ __forceinline__ void static_for_impl(Body& body, std::integer_sequence<int, I...>)
{
    (body(std::integral_constant<int, I>{}), ...);
}

template<int Count, typename Body>
__device__ __forceinline__ void static_for(Body body)
{
    static_for_impl(body, std::make_integer_sequence<int, Count>{});
}

/// Splits four FP32 values into `Slices` BF16 parts each and stores part s of all four into
/// LDS plane s, at element `offset`.
template<int Slices, int PlaneElements>
__device__ __forceinline__ void
    store_split(const float4_vec& values, substrate (*planes)[PlaneElements], int offset)
{
    bf16x4_vec parts[Slices];
    static_for<4>(
        [&](auto e)
        {
            constexpr int element = decltype(e)::value;
            substrate     split[Slices];
            split_to_bf16(values[element], split, Slices);
            static_for<Slices>([&](auto s) { parts[s][element] = split[s]; });
        });
    static_for<Slices>([&](auto s)
                       { *reinterpret_cast<bf16x4_vec*>(&planes[s][offset]) = parts[s]; });
}

template<int BlockM, int BlockN, int BlockK, int WavesM, int WavesN, int Slices>
__global__ __launch_bounds__(wave_grid_threads(WavesM, WavesN)) void
    fused_gemm(const float* __restrict__ A,
               const float* __restrict__ B,
               float* __restrict__ C,
               int M,
               int N,
               int K)
{
    using Tile   = FusedTile<BlockM, BlockN, BlockK, WavesM, WavesN, Slices>;
    using Policy = SubstratePolicy;

    constexpr int stride        = Tile::stride;
    constexpr int tiles_m       = Tile::tiles_m;
    constexpr int tiles_n       = Tile::tiles_n;
    constexpr int k_steps       = BlockK / wmma_tile;
    constexpr int rows_per_pass = Tile::threads * Tile::floats_per_access / BlockK;

    // Aligned for the 8-byte stores in store_split.
    __shared__ substrate planes_a[Slices][BlockM * stride] __attribute__((aligned(16)));
    __shared__ substrate planes_b[Slices][BlockN * stride] __attribute__((aligned(16)));

    const int thread = threadIdx.x;
    const int lane   = thread % wave_size;
    const int wave   = thread / wave_size;

    int block_row;
    int block_col;
    map_block_swizzled<BlockM, BlockN>(blockIdx.x,
                                       (M + BlockM - 1) / BlockM,
                                       (N + BlockN - 1) / BlockN,
                                       &block_row,
                                       &block_col);

    const int wave_row = (wave / WavesN) * (BlockM / WavesM);
    const int wave_col = (wave % WavesN) * (BlockN / WavesN);

    // Loads past the end of A or B return zero, which covers tiles that overhang M or N.
    const __amdgpu_buffer_rsrc_t buffer_a
        = make_buffer(A, static_cast<unsigned>(M) * K * sizeof(float));
    const __amdgpu_buffer_rsrc_t buffer_b
        = make_buffer(B, static_cast<unsigned>(N) * K * sizeof(float));

    // This thread's first chunk of a tile. Chunk c sits c * rows_per_pass rows below it.
    const int load_row = thread * Tile::floats_per_access / BlockK;
    const int load_k   = thread * Tile::floats_per_access % BlockK;

    float4_vec staged_a[Tile::loads_a];
    float4_vec staged_b[Tile::loads_b];

    // Loads one 128-bit chunk of FP32 values, the four starting at (row, k) of a K-contiguous
    // matrix with leading dimension K.
    const auto load_floats = [&](float4_vec& into, __amdgpu_buffer_rsrc_t buffer, int row, int k)
    {
        const int      offset = (row * K + k) * static_cast<int>(sizeof(float));
        const b128_raw raw    = __builtin_amdgcn_raw_buffer_load_b128(buffer, offset, 0, 0);
        __builtin_memcpy(&into, &raw, sizeof(raw));
    };

    const auto load_tiles = [&](int k_origin)
    {
        static_for<Tile::loads_a>(
            [&](auto c)
            {
                const int row = block_row + load_row + c * rows_per_pass;
                load_floats(staged_a[c], buffer_a, row, k_origin + load_k);
            });
        static_for<Tile::loads_b>(
            [&](auto c)
            {
                const int row = block_col + load_row + c * rows_per_pass;
                load_floats(staged_b[c], buffer_b, row, k_origin + load_k);
            });
    };

    const auto split_into_lds = [&]()
    {
        static_for<Tile::loads_a>(
            [&](auto c)
            {
                const int offset = (load_row + c * rows_per_pass) * stride + load_k;
                store_split<Slices>(staged_a[c], planes_a, offset);
            });
        static_for<Tile::loads_b>(
            [&](auto c)
            {
                const int offset = (load_row + c * rows_per_pass) * stride + load_k;
                store_split<Slices>(staged_b[c], planes_b, offset);
            });
    };

    // A0*B0 alone, and every other slice pair. See the header for the split.
    typename Policy::Accumulator lead[tiles_m][tiles_n] = {};
    typename Policy::Accumulator rest[tiles_m][tiles_n] = {};

    const int k_tiles = (K + BlockK - 1) / BlockK;
    load_tiles(0);
    for(int k_tile = 0; k_tile < k_tiles; ++k_tile)
    {
        split_into_lds();
        __syncthreads();

        // The next tile's global loads overlap the products below.
        if(k_tile + 1 < k_tiles)
        {
            load_tiles((k_tile + 1) * BlockK);
        }

        static_for<k_steps>(
            [&](auto step)
            {
                const int k = step * wmma_tile;

                typename Policy::FragmentB b[Slices][tiles_n];
                static_for<Slices>(
                    [&](auto q)
                    {
                        static_for<tiles_n>(
                            [&](auto n)
                            {
                                Policy::load_b(b[q][n],
                                               planes_b[q],
                                               wave_col + n * wmma_tile,
                                               k,
                                               lane,
                                               stride);
                            });
                    });

                static_for<Slices>(
                    [&](auto p)
                    {
                        typename Policy::FragmentA a[tiles_m];
                        static_for<tiles_m>(
                            [&](auto m)
                            {
                                Policy::load_a(a[m],
                                               planes_a[p],
                                               wave_row + m * wmma_tile,
                                               k,
                                               lane,
                                               stride);
                            });
                        static_for<Slices>(
                            [&](auto q)
                            {
                                constexpr int  plane_a = decltype(p)::value;
                                constexpr int  plane_b = decltype(q)::value;
                                constexpr bool leading = plane_a == 0 && plane_b == 0;
                                if constexpr(uses_slice_pair(plane_a, plane_b, Slices, Slices))
                                {
                                    auto& acc = leading ? lead : rest;
                                    static_for<tiles_m>(
                                        [&](auto m)
                                        {
                                            static_for<tiles_n>(
                                                [&](auto n)
                                                { Policy::mma(acc[m][n], a[m], b[q][n]); });
                                        });
                                }
                            });
                    });
            });

        // Every wave must finish reading this tile before the next one overwrites it.
        __syncthreads();
    }

    static_for<tiles_m>(
        [&](auto m)
        {
            static_for<tiles_n>(
                [&](auto n)
                {
                    const int row = block_row + wave_row + m * wmma_tile;
                    const int col = block_col + wave_col + n * wmma_tile;
                    const typename Policy::Accumulator sum = lead[m][n] + rest[m][n];
                    Policy::template store_c</*Accumulate=*/false>(sum, C, row, col, M, N, lane);
                });
        });
}

/// Launches the fused kernel with one tile shape.
template<typename Tile>
void launch_tile(const float* A, const float* B, float* C, int M, int N, int K)
{
    // A K tile that ran past the end of a row would read the next row rather than zeros.
    if(K % Tile::block_k != 0)
    {
        std::fprintf(stderr, "K = %d is not a multiple of the tile's K depth %d\n", K, Tile::block_k);
        std::exit(EXIT_FAILURE);
    }
    const int blocks
        = ((M + Tile::block_m - 1) / Tile::block_m) * ((N + Tile::block_n - 1) / Tile::block_n);
    fused_gemm<Tile::block_m,
               Tile::block_n,
               Tile::block_k,
               Tile::waves_m,
               Tile::waves_n,
               Tile::slices><<<dim3(blocks), dim3(Tile::threads)>>>(A, B, C, M, N, K);
}

/// One fused tile's footprint for choose_tile: its LDS, and whether the compiled kernel
/// spills registers to scratch. Read once.
template<typename Tile>
const TileFootprint& fused_footprint()
{
    static const TileFootprint value = []
    {
        hipFuncAttributes attributes{};
        HIP_CHECK(hipFuncGetAttributes(
            &attributes,
            reinterpret_cast<const void*>(&fused_gemm<Tile::block_m,
                                                      Tile::block_n,
                                                      Tile::block_k,
                                                      Tile::waves_m,
                                                      Tile::waves_n,
                                                      Tile::slices>)));
        return TileFootprint{
            Tile::block_m, Tile::block_n, Tile::lds_bytes, attributes.localSizeBytes > 0};
    }();
    return value;
}
} // namespace

#if !defined(OZAKI_KERNEL_ONLY)
TileChoice fused_tile_choice(int M, int N)
{
    return choose_tile(M,
                       N,
                       fused_footprint<OZAKI_BF16_FUSED_TILE_LARGE>(),
                       fused_footprint<OZAKI_BF16_FUSED_TILE_SMALL>());
}

/// The large tile comes from the configuration, the small one from OZAKI_BF16_FUSED_TILE_SMALL.
template<typename Cfg>
void launch_fused(const float* A, const float* B, float* C, int M, int N, int K)
{
    if(fused_tile_choice(M, N) == TileChoice::small)
    {
        launch_tile<OZAKI_BF16_FUSED_TILE_SMALL>(A, B, C, M, N, K);
    }
    else
    {
        launch_tile<typename Cfg::Tile>(A, B, C, M, N, K);
    }
}

#define INSTANTIATE_FUSED(TILE)                                                            \
    template void launch_fused<FusedConfig<TILE>>(const float*,                            \
                                                  const float*,                            \
                                                  float*,                                  \
                                                  int,                                     \
                                                  int,                                     \
                                                  int);
OZAKI_BF16_FUSED_CONFIGS(INSTANTIATE_FUSED)
#undef INSTANTIATE_FUSED
#endif // !OZAKI_KERNEL_ONLY
} // namespace ozaki_bf16
