/***************************************************************************
 Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
***************************************************************************/

// Tile-shape configuration for the Ozaki-I emulated GEMM.
//
// The inner kernel takes its tile shape as template parameters, exactly as the FP8 post
// did, so a configuration is a type rather than a runtime argument. The Ozaki wrapper adds
// one axis on top of the tile shape: the slice counts S_A and S_B, which set how many
// substrate-precision planes each operand is split into and therefore how many inner GEMMs
// the composition runs (S_A * S_B).
//
// A tile configuration must satisfy the same four constraints the FP8 kernel checked, all
// via static_assert in Config:
//
//   1. The wave grid divides the tile into whole WMMA tiles.
//   2. A chunk fits inside one row of the K tile.
//   3. The chunk spacing is a whole number of tile rows.
//   4. There are enough matrix instructions in the fold to carry every prefetch chunk.
//
// block_k must divide K: the buffer descriptor bounds reads against the whole allocation,
// so a K tile that runs past the end of a row reads the next row rather than zeros.
#pragma once

#include "gemm_common.hpp"

#include <algorithm>
#include <cstdlib>
#include <string>

/// One tile shape, as a type. `SingleBuffer` selects one LDS buffer or two.
template<int BlockM, int BlockN, int BlockK, int WavesM, int WavesN, bool SingleBuffer>
struct Config
{
    static constexpr int  block_m       = BlockM;
    static constexpr int  block_n       = BlockN;
    static constexpr int  block_k       = BlockK;
    static constexpr int  waves_m       = WavesM;
    static constexpr int  waves_n       = WavesN;
    static constexpr bool single_buffer = SingleBuffer;

    static constexpr int threads = wave_grid_threads(WavesM, WavesN);
    static constexpr int tiles_m = BlockM / WavesM / wmma_tile;
    static constexpr int tiles_n = BlockN / WavesN / wmma_tile;

    /// Elements one pass of the whole thread block moves, and the passes each tile needs.
    static constexpr int pass     = threads * elems_per_b128;
    static constexpr int chunks_a = (BlockM * BlockK + pass - 1) / pass;
    static constexpr int chunks_b = (BlockN * BlockK + pass - 1) / pass;
    static constexpr int steps    = (BlockK / wmma_tile) * tiles_m * tiles_n;

    /// LDS bytes one block occupies, with the row padding included.
    static constexpr int lds_bytes
        = (BlockM + BlockN) * (BlockK + lds_pad) * static_cast<int>(sizeof(substrate))
          * (SingleBuffer ? 1 : 2);

    static_assert(BlockM % (WavesM * wmma_tile) == 0 && BlockN % (WavesN * wmma_tile) == 0,
                  "the wave grid must divide the tile into whole WMMA tiles");
    static_assert(BlockK % elems_per_b128 == 0, "a chunk must fit inside one row of the K tile");
    static_assert(pass % BlockK == 0, "chunk spacing must be a whole number of tile rows");
    static_assert(2 * chunks_a <= steps && 2 * chunks_b <= steps,
                  "the fold needs at least two steps per chunk to interleave the prefetch");
};

enum class TileChoice
{
    large,
    small
};

/// What choose_tile needs to know about the kernel one tile shape compiles to.
struct TileFootprint
{
    int  block_m;
    int  block_n;
    int  lds_bytes;
    bool spills; ///< the kernel keeps values in scratch memory because it ran out of registers
};

/// LDS one CU offers a block in CU mode. With every block LDS-bound, it sets how many blocks a
/// CU holds at once: one 40 KB block, or three 20 KB ones.
constexpr int cu_lds_bytes = 64 * 1024;

/// Fill fractions closer than this count as a tie.
constexpr double fill_tolerance = 0.05;

/// Picks the large output tile or the small one for an M x N problem.
///
/// Blocks run in rounds of as many as the GPU holds at once, and the last round is usually
/// partly empty. Each tile is scored by the fraction of block slots its rounds keep busy, and
/// the busier one wins. When both fill the GPU about equally, as on large problems, the large
/// tile is used unless its kernel spills registers and the small tile's does not.
///
/// OZAKI_TILE_CHOICE=large or OZAKI_TILE_CHOICE=small in the environment overrides the choice,
/// so the two can be timed against each other on a new device.
inline TileChoice
    choose_tile(int M, int N, const TileFootprint& large, const TileFootprint& small)
{
    // Read once: "large" or "small" forces that tile; anything else leaves the choice automatic.
    static const std::string forced = []
    {
        const char* value = std::getenv("OZAKI_TILE_CHOICE");
        return std::string(value != nullptr ? value : "");
    }();
    if(forced == "large")
    {
        return TileChoice::large;
    }
    if(forced == "small")
    {
        return TileChoice::small;
    }

    // HIP counts work-group processors on RDNA. A WGP is two CUs, and the kernels run in CU
    // mode, so each CU holds blocks on its own.
    static const int compute_units = []
    {
        int wgps = 0;
        HIP_CHECK(hipDeviceGetAttribute(&wgps, hipDeviceAttributeMultiprocessorCount, 0));
        return 2 * wgps;
    }();

    const auto fill = [&](const TileFootprint& tile)
    {
        const long long blocks = static_cast<long long>((M + tile.block_m - 1) / tile.block_m)
                                 * ((N + tile.block_n - 1) / tile.block_n);
        const long long per_cu = std::max(1, cu_lds_bytes / tile.lds_bytes);
        const long long slots  = per_cu * compute_units;
        const long long rounds = (blocks + slots - 1) / slots;
        return static_cast<double>(blocks) / static_cast<double>(rounds * slots);
    };
    const double large_fill = fill(large);
    const double small_fill = fill(small);
    if(small_fill > large_fill + fill_tolerance)
    {
        return TileChoice::small;
    }
    if(large_fill > small_fill + fill_tolerance)
    {
        return TileChoice::large;
    }
    return large.spills && !small.spills ? TileChoice::small : TileChoice::large;
}

/// The maximum number of slices any configuration in the sweep asks for. Bounds the size
/// of the slice-array tables the driver allocates and the split kernel fills.
constexpr int max_slices = 6;

/// Whether the composition multiplies slice pair (p, q), counted from 0.
///
/// By default every pair is used, S_A * S_B inner GEMMs, the form in the Matsuoka analysis.
/// With -DOZAKI_TRIANGULAR only pairs with p + q < S are used, where S is the larger slice
/// count: S(S+1)/2 products, the triangular set of the earlier Ozaki scheme as summarized in
/// arXiv:2504.08009, section 2.2, equations (3) and (5). Its error bound is equations (11) to
/// (14) of K. Ozaki, J. Phys.: Conf. Ser. 1490, 012062 (2020). A slice sits a fixed number of
/// bits below the one before it, so the dropped products lie at or below the precision the
/// S-slice split already gives up.
constexpr bool uses_slice_pair(int p, int q, int slices_a, int slices_b)
{
#if defined(OZAKI_TRIANGULAR)
    return p + q < (slices_a > slices_b ? slices_a : slices_b);
#else
    (void)p;
    (void)q;
    (void)slices_a;
    (void)slices_b;
    return true;
#endif
}

/// Number of slice pairs uses_slice_pair admits, so the driver reports the GEMMs actually run.
constexpr int slice_pair_count(int slices_a, int slices_b)
{
    int count = 0;
    for(int p = 0; p < slices_a; ++p)
    {
        for(int q = 0; q < slices_b; ++q)
        {
            count += uses_slice_pair(p, q, slices_a, slices_b) ? 1 : 0;
        }
    }
    return count;
}

/// One Ozaki configuration: a tile shape plus its slice counts.
///
/// \tparam TileCfg  a Config specialisation (the inner-GEMM tile shape).
/// \tparam SlicesA  substrate planes A is split into.
/// \tparam SlicesB  substrate planes B is split into.
template<typename TileCfg, int SlicesA, int SlicesB>
struct OzakiConfig
{
    using Tile = TileCfg;

    static constexpr int slices_a = SlicesA;
    static constexpr int slices_b = SlicesB;
    /// Inner GEMMs the composition runs: one per (A-slice, B-slice) pair it uses.
    static constexpr int inner_gemms = slice_pair_count(SlicesA, SlicesB);

    static_assert(SlicesA >= 1 && SlicesB >= 1, "need at least one slice per operand");
    static_assert(SlicesA <= max_slices && SlicesB <= max_slices,
                  "raise max_slices to admit this configuration");
};

// ---------------------------------------------------------------------------
// Ozaki I substrates. Each one is built in its own translation units (split_fp8_fp16.hip or
// split_bf16.hip, and kernel.hip, under its element gate) and keeps its entry points in its
// own namespace:
//
//   ozaki_fp8   E4M3 slices, RDNA4 only (RDNA3 has no FP8 WMMA).
//   ozaki_fp16  FP16 slices, RDNA3 and RDNA4.
//   ozaki_bf16  BF16 slices, RDNA3 and RDNA4. Three slices of BF16's 8 significand bits
//               hold all 24 of FP32's, so S = 3x3, nine products, is BF16x9.
//
// The driver names every substrate's configurations from one translation unit, so the
// tiles and slice lists below depend only on the generation, never on the element gate.
// ---------------------------------------------------------------------------

#if defined(OZAKI_NS)
namespace OZAKI_NS
{
/// Splits one operand into `slices` substrate planes. FP8 and FP16 first scale each row by
/// a power of two and return its base-2 exponent in `scale_e2`. BF16 needs no scaling and
/// ignores `scale_e2`, which may be null. Defined in split_fp8_fp16.hip (FP8, FP16) and
/// split_bf16.hip (BF16).
///
/// \param in       FP32 operand, [rows][K], K-contiguous (A is [M][K], B is [N][K]).
/// \param planes   output, `slices` arrays of `rows * K` substrate values, plane-major.
/// \param scale_e2 output, one base-2 scale exponent per row (FP8 and FP16 only).
void split_operand(const float* in,
                   substrate*   planes,
                   int*         scale_e2,
                   int          rows,
                   int          K,
                   int          slices);

/// Divides each entry of C by 2^(dA_i + eB_j), undoing the split's row scaling. FP8 and
/// FP16 only. Defined in split_fp8_fp16.hip.
void reconstruct(float* C, const int* scale_a_e2, const int* scale_b_e2, int M, int N);
} // namespace OZAKI_NS
#endif

namespace ozaki_fp8
{
/// Runs one Ozaki I configuration end to end (split, compose, and for FP8 and FP16
/// reconstruct). Defined in kernel.hip, instantiated once per configuration listed below.
template<typename Cfg>
void launch_ozaki(const float* A, const float* B, float* C, int M, int N, int K);

/// The tile the inner GEMMs use at this size. Defined in kernel.hip; the driver prints it.
TileChoice ozaki_tile_choice(int M, int N);

/// Frees the scratch buffers launch_ozaki keeps across calls. Call before exit.
void ozaki_release_workspace();
} // namespace ozaki_fp8

namespace ozaki_fp16
{
template<typename Cfg>
void       launch_ozaki(const float* A, const float* B, float* C, int M, int N, int K);
TileChoice ozaki_tile_choice(int M, int N);
void       ozaki_release_workspace();
} // namespace ozaki_fp16

namespace ozaki_bf16
{
template<typename Cfg>
void       launch_ozaki(const float* A, const float* B, float* C, int M, int N, int K);
TileChoice ozaki_tile_choice(int M, int N);
void       ozaki_release_workspace();
} // namespace ozaki_bf16

// ---------------------------------------------------------------------------
// Fused BF16 (fused_bf16.hip): the BF16 scheme in a single kernel. Each block loads FP32
// tiles of A and B, splits every value into BF16 parts as it writes them to LDS, and runs
// all the slice-pair products into FP32 accumulators. There is no split pass, no plane
// workspace and one launch per GEMM. With three slices this is BF16x9, or BF16x6 when
// OZAKI_TRIANGULAR drops the three smallest products.
// ---------------------------------------------------------------------------

/// One fused-kernel tile shape. Unlike Config it describes FP32 global loads: a block moves
/// four floats per 128-bit access and keeps `Slices` BF16 planes of each operand in LDS.
template<int BlockM, int BlockN, int BlockK, int WavesM, int WavesN, int Slices>
struct FusedTile
{
    static constexpr int block_m = BlockM;
    static constexpr int block_n = BlockN;
    static constexpr int block_k = BlockK;
    static constexpr int waves_m = WavesM;
    static constexpr int waves_n = WavesN;
    static constexpr int slices  = Slices;

    static constexpr int threads = wave_grid_threads(WavesM, WavesN);
    static constexpr int tiles_m = BlockM / WavesM / wmma_tile;
    static constexpr int tiles_n = BlockN / WavesN / wmma_tile;

    /// FP32 values one 128-bit access moves, and the accesses each thread makes per tile.
    static constexpr int floats_per_access = 4;
    static constexpr int loads_a = BlockM * BlockK / floats_per_access / threads;
    static constexpr int loads_b = BlockN * BlockK / floats_per_access / threads;

    /// LDS row stride in BF16 elements, padded like the 16-bit substrates, and the LDS one
    /// block occupies: `Slices` planes of each operand tile, two bytes per element.
    static constexpr int stride    = BlockK + 8;
    static constexpr int lds_bytes = Slices * (BlockM + BlockN) * stride * 2;

    static_assert(BlockM % (WavesM * wmma_tile) == 0 && BlockN % (WavesN * wmma_tile) == 0,
                  "the wave grid must divide the tile into whole WMMA tiles");
    static_assert(BlockK % wmma_tile == 0, "the K depth must be whole WMMA steps");
    static_assert((threads * floats_per_access) % BlockK == 0,
                  "one pass of the block's loads must cover whole tile rows");
    static_assert(BlockM * BlockK % (threads * floats_per_access) == 0
                      && BlockN * BlockK % (threads * floats_per_access) == 0,
                  "every thread must load the same number of 128-bit chunks");
    static_assert(lds_bytes <= 64 * 1024, "the BF16 planes must fit in a CU's 64 KB of LDS");
};

/// One fused configuration: a tile, whose slice count sets the products per K step.
template<typename TileCfg>
struct FusedConfig
{
    using Tile = TileCfg;

    static constexpr int slices = TileCfg::slices;
    /// Slice-pair products per K step: nine for three slices, six with OZAKI_TRIANGULAR.
    static constexpr int inner_gemms = slice_pair_count(slices, slices);
};

namespace ozaki_bf16
{
/// Runs the fused BF16 GEMM: one launch, no workspace. Defined in fused_bf16.hip.
template<typename Cfg>
void launch_fused(const float* A, const float* B, float* C, int M, int N, int K);

/// The tile the fused kernel uses at this size. Defined in fused_bf16.hip.
TileChoice fused_tile_choice(int M, int N);
} // namespace ozaki_bf16

// Fused tiles. Chosen with tune/tune.py --substrate bf16-fused, under the all-pairs build:
//
//   RDNA4, Radeon RX 9070 XT:   large 256x128, K=16, 4x4 waves
//                                small 128x128, K=16, 4x4 waves
//
// Every tile near the top of that sweep ran 16 waves per block. A block's three-plane tiles
// fill most of a CU's LDS, so one block runs per CU, and its waves are what keeps the matrix
// units busy across the barriers. K=16 halves the LDS and registers of K=32 at no cost.
//
// RDNA3 keeps the first tiles: 128x128 on a 2x4 wave grid with K=32, three planes of which
// take 60 KB of LDS, and 64x64 on a 2x2 grid. On the Radeon PRO W7800 the same sweep ranked
// the same shape on a 4x4 grid slightly ahead of the first tile, and the RDNA4 large tile
// spills registers there, since RDNA3 fragments are twice as wide.
#if !defined(OZAKI_BF16_FUSED_TILE_LARGE)
#if defined(OZAKI_RDNA4)
#define OZAKI_BF16_FUSED_TILE_LARGE FusedTile<256, 128, 16, 4, 4, 3>
#else
#define OZAKI_BF16_FUSED_TILE_LARGE FusedTile<128, 128, 32, 2, 4, 3>
#endif
#endif
#if !defined(OZAKI_BF16_FUSED_TILE_SMALL)
#if defined(OZAKI_RDNA4)
#define OZAKI_BF16_FUSED_TILE_SMALL FusedTile<128, 128, 16, 4, 4, 3>
#else
#define OZAKI_BF16_FUSED_TILE_SMALL FusedTile<64, 64, 32, 2, 2, 3>
#endif
#endif

// The fused kernel runs only the three-slice split, BF16x9 or BF16x6, so there is one entry.
#define OZAKI_BF16_FUSED_CONFIGS(X) X(OZAKI_BF16_FUSED_TILE_LARGE)

// ---------------------------------------------------------------------------
// The configurations compared in the post. The sweep varies the slice count so the
// accuracy/cost trade-off is visible. Each added slice extends the mantissa by about the
// substrate's payload width (E4M3 about 4 bits, BF16 8, FP16 11), so error falls by about
// that many bits per slice until FP32 accumulation becomes the limit.
//
//   1 slice   raw substrate precision, the accuracy Ozaki improves on.
//   2 slices  a first correction plane. Enough for FP16, whose two slices already reach the
//             FP32 accumulation limit.
//   3 slices  a second correction plane, for E4M3 and BF16. For BF16 this covers all of
//             FP32's significand (BF16x9).
//
// Each entry is symmetric (S_A == S_B). Asymmetric splits are legal but not swept here.
// ---------------------------------------------------------------------------
// Output tiles. Each substrate has a large tile for big problems and a small tile for problems
// that cannot fill the GPU with the large one; choose_tile picks between them per problem.
// The tiles were chosen with tune/tune.py, which times every legal shape and ranks the
// (large, small) combinations under choose_tile's own rule:
//
//   RDNA4, Radeon RX 9070 XT (FP8):   large 256x256, K=64, 4x4 waves
//                                      small 128x64, K=128, 2x4 waves
//   RDNA3, Radeon PRO W7800 (FP16):   large 128x160, K=64, 4x2 waves
//                                      small 256x64, K=64, 4x2 waves
//
// FP16 on RDNA4 and BF16 everywhere use the FP16 tiles of the matching RDNA3 GPU, since
// they move the same two-byte elements. They have not been tuned on their own yet.
//
// Any tile can be overridden at build time, for example
//   EXTRA_CXXFLAGS='-DOZAKI_FP16_TILE_LARGE=Config<128,96,64,2,2,true>' ./build.sh gfx1100
// OZAKI_TILE_LARGE and OZAKI_TILE_SMALL override the generation's main Ozaki I substrate,
// FP8 on RDNA4 and FP16 on RDNA3.
#if defined(OZAKI_RDNA4)
#if defined(OZAKI_TILE_LARGE) && !defined(OZAKI_FP8_TILE_LARGE)
#define OZAKI_FP8_TILE_LARGE OZAKI_TILE_LARGE
#endif
#if defined(OZAKI_TILE_SMALL) && !defined(OZAKI_FP8_TILE_SMALL)
#define OZAKI_FP8_TILE_SMALL OZAKI_TILE_SMALL
#endif
#else
#if defined(OZAKI_TILE_LARGE) && !defined(OZAKI_FP16_TILE_LARGE)
#define OZAKI_FP16_TILE_LARGE OZAKI_TILE_LARGE
#endif
#if defined(OZAKI_TILE_SMALL) && !defined(OZAKI_FP16_TILE_SMALL)
#define OZAKI_FP16_TILE_SMALL OZAKI_TILE_SMALL
#endif
#endif

#if !defined(OZAKI_FP8_TILE_LARGE)
#define OZAKI_FP8_TILE_LARGE Config<256, 256, 64, 4, 4, true>
#endif
#if !defined(OZAKI_FP8_TILE_SMALL)
#define OZAKI_FP8_TILE_SMALL Config<128, 64, 128, 2, 4, true>
#endif

#if !defined(OZAKI_FP16_TILE_LARGE)
#define OZAKI_FP16_TILE_LARGE Config<128, 160, 64, 4, 2, true>
#endif
#if !defined(OZAKI_FP16_TILE_SMALL)
#define OZAKI_FP16_TILE_SMALL Config<256, 64, 64, 4, 2, true>
#endif

#if !defined(OZAKI_BF16_TILE_LARGE)
#define OZAKI_BF16_TILE_LARGE Config<128, 160, 64, 4, 2, true>
#endif
#if !defined(OZAKI_BF16_TILE_SMALL)
#define OZAKI_BF16_TILE_SMALL Config<256, 64, 64, 4, 2, true>
#endif

#define OZAKI_FP8_CONFIGS(X)                 \
    /*        Tile               SA  SB */   \
    X(OZAKI_FP8_TILE_LARGE, 1, 1)            \
    X(OZAKI_FP8_TILE_LARGE, 2, 2)            \
    X(OZAKI_FP8_TILE_LARGE, 3, 3)

// Two FP16 slices already reach the accuracy FP32 accumulation allows: on RDNA3, S = 3x3
// returned exactly S = 2x2's error for five more GEMMs. The FP16 sweep therefore stops at two.
#define OZAKI_FP16_CONFIGS(X)                \
    /*        Tile               SA  SB */   \
    X(OZAKI_FP16_TILE_LARGE, 1, 1)           \
    X(OZAKI_FP16_TILE_LARGE, 2, 2)

#define OZAKI_BF16_CONFIGS(X)                \
    /*        Tile               SA  SB */   \
    X(OZAKI_BF16_TILE_LARGE, 1, 1)           \
    X(OZAKI_BF16_TILE_LARGE, 2, 2)           \
    X(OZAKI_BF16_TILE_LARGE, 3, 3)

// The tiles and configurations of this translation unit's own substrate, for kernel.hip.
#if defined(OZAKI_FP8)
#define OZAKI_SUBSTRATE_TILE_LARGE OZAKI_FP8_TILE_LARGE
#define OZAKI_SUBSTRATE_TILE_SMALL OZAKI_FP8_TILE_SMALL
#define OZAKI_SUBSTRATE_CONFIGS    OZAKI_FP8_CONFIGS
#elif defined(OZAKI_FP16)
#define OZAKI_SUBSTRATE_TILE_LARGE OZAKI_FP16_TILE_LARGE
#define OZAKI_SUBSTRATE_TILE_SMALL OZAKI_FP16_TILE_SMALL
#define OZAKI_SUBSTRATE_CONFIGS    OZAKI_FP16_CONFIGS
#elif defined(OZAKI_BF16)
#define OZAKI_SUBSTRATE_TILE_LARGE OZAKI_BF16_TILE_LARGE
#define OZAKI_SUBSTRATE_TILE_SMALL OZAKI_BF16_TILE_SMALL
#define OZAKI_SUBSTRATE_CONFIGS    OZAKI_BF16_CONFIGS
#endif

// ===========================================================================
// Ozaki II: the CRT / modular-arithmetic scheme, on the INT8 substrate.
//
// Where Ozaki I slices the mantissa and pays S_A * S_B inner GEMMs, Ozaki II decomposes the
// integer-scaled operands over r pairwise-coprime moduli and pays only r GEMMs — one per
// modulus — then reconstructs the exact integer product with the Chinese Remainder Theorem
// (Garner's algorithm). The cost is linear in r rather than quadratic in the slice count.
//
// Both RDNA3 and RDNA4 have the INT8 WMMA, so this path is built on both. It is compiled
// in its own translation units, under OZAKI_INT8, rather than alongside the Ozaki I sources:
// its residues are one byte wide, and on RDNA3 the Ozaki I slices are two. Everything below
// is therefore declared in every translation unit, so the Ozaki I driver can call into it.
// ===========================================================================

/// The moduli: the largest primes below 128, so each residue fits a signed INT8 and the
/// products stay pairwise coprime. Their running product M must exceed 2*max|integer product|
/// for the CRT reconstruction to be unique; `moduli_for(r)` uses the first r of these.
constexpr int max_moduli    = 8;
constexpr int ozaki2_moduli[max_moduli] = {127, 113, 109, 107, 103, 101, 97, 89};

/// One Ozaki II configuration: a tile shape plus the number of moduli.
///
/// \tparam TileCfg  a Config specialisation (the inner INT8 GEMM tile shape).
/// \tparam R        moduli count — also the number of inner GEMMs.
template<typename TileCfg, int R>
struct OzakiIIConfig
{
    using Tile = TileCfg;

    static constexpr int moduli      = R;
    /// Inner GEMMs the composition runs: exactly one per modulus (linear, not quadratic).
    static constexpr int inner_gemms = R;

    static_assert(R >= 2 && R <= max_moduli, "moduli count must be in [2, max_moduli]");
};

/// Splits one FP32 operand into r INT8 residue planes plus a per-row power-of-two scale.
///
/// Each row is scaled by 2^e so its largest magnitude lands just below 2^int_bits, rounded
/// to the nearest integer, then reduced modulo each of the r moduli. `int_bits` is chosen by
/// the driver so the integer products cannot overflow the modulus product M.
///
/// \param in        FP32 operand, [rows][K], K-contiguous.
/// \param planes    output, r arrays of `rows * K` INT8 residues, plane-major.
/// \param scale_e2  output, one base-2 scale exponent per row.
/// \param moduli    the r moduli, on the device.
/// \param int_bits  target integer width: the scaled max lands in [2^(int_bits-1), 2^int_bits).
void split_operand_crt(const float* in,
                       residue_t*   planes,
                       int*         scale_e2,
                       const int*   moduli,
                       int          rows,
                       int          K,
                       int          r,
                       int          int_bits);

/// Reconstructs C from r INT32 residue-GEMM outputs by the CRT (Garner's algorithm), then
/// rescales by 2^-(dA_i + eB_j) to FP32.
///
/// \param residues     r arrays of `M * N` INT32 modular products, plane-major.
/// \param C            output FP32 [M][N].
/// \param moduli       the r moduli.
/// \param garner_inv   precomputed pairwise inverses: garner_inv[i*r + j] = (m_j)^-1 mod m_i,
///                     for j < i (the other entries are unused).
/// \param scale_a_e2   per-row A scale exponents; scale_b_e2 per-column B scale exponents.
void garner_reconstruct(const int* residues,
                        float*     C,
                        const int* moduli,
                        const int* garner_inv,
                        const int* scale_a_e2,
                        const int* scale_b_e2,
                        int        M,
                        int        N,
                        int        r);

/// Runs one Ozaki II configuration end to end. Defined in kernel.hip, built under OZAKI_INT8.
template<typename Cfg>
void launch_ozaki2(const float* A, const float* B, float* C, int M, int N, int K);

/// The tile the Ozaki II modular GEMMs use at this size. Defined in kernel.hip, built under
/// OZAKI_INT8.
TileChoice ozaki2_tile_choice(int M, int N);

/// Frees the Ozaki II scratch buffers and constant tables, which launch_ozaki2 keeps across
/// calls. Call before exit.
void ozaki2_release_workspace();

// The Ozaki II sweep. More moduli means a larger CRT product and therefore more integer bits
// recovered, so accuracy climbs with r until the modulus product covers the full integer
// product; past that point extra moduli do not help (unlike Ozaki I slices). r = 5 to 8
// brackets the FP32-competitive range at these problem sizes, and r = 8 uses every modulus
// in ozaki2_moduli.
//
// The Ozaki II tiles depend only on the generation, never on the Ozaki I element type: the
// driver names these configurations from an Ozaki I translation unit and kernel.hip
// instantiates them from an INT8 one, so both must see the same type. Chosen with
// tune/tune.py, like the Ozaki I tiles:
//
//   RDNA4, Radeon RX 9070 XT (INT8):  large 128x256, K=128, 2x4 waves
//                                      small 128x64, K=128, 4x2 waves
//   RDNA3, Radeon PRO W7800 (INT8):   large 192x256, K=128, 4x4 waves
//                                      small 64x128, K=128, 2x2 waves
#if !defined(OZAKI2_TILE_LARGE)
#if defined(OZAKI_RDNA4)
#define OZAKI2_TILE_LARGE Config<128, 256, 128, 2, 4, true>
#else
#define OZAKI2_TILE_LARGE Config<192, 256, 128, 4, 4, true>
#endif
#endif
#if !defined(OZAKI2_TILE_SMALL)
#if defined(OZAKI_RDNA4)
#define OZAKI2_TILE_SMALL Config<128, 64, 128, 4, 2, true>
#else
#define OZAKI2_TILE_SMALL Config<64, 128, 128, 2, 2, true>
#endif
#endif

#define OZAKI2_CONFIGS(X)            \
    /*        Tile           R */    \
    X(OZAKI2_TILE_LARGE, 5)          \
    X(OZAKI2_TILE_LARGE, 6)          \
    X(OZAKI2_TILE_LARGE, 7)          \
    X(OZAKI2_TILE_LARGE, 8)
