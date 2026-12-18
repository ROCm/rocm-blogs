/***************************************************************************
 Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
***************************************************************************/

// Shared definitions for the Ozaki emulated GEMM kernels.
//
// This composes an FP32-accurate matrix product out of low-precision tensor-core matrix
// multiplies, following the two Ozaki schemes: Ozaki I, mantissa slicing (arXiv:2606.06510,
// section 2.2), and Ozaki II, the CRT scheme of arXiv:2504.08009.
// The inner GEMM is carried over unchanged from the RDNA FP8 and FP16 posts; only the
// element type, the FP32 accumulation, and the accumulating store differ.
//
// This header holds the build gates and what every substrate shares. Each substrate's
// element type, split helpers and WMMA policy live in its own header, included below:
// substrate_fp8.hpp, substrate_fp16.hpp, substrate_bf16.hpp and substrate_int8.hpp, with
// the FP16 and BF16 fragment layout shared through wmma_16bit.hpp.
//
// Two build-time gates select what a translation unit compiles.
//
// The element gate, exactly one per translation unit, picks the type an operand plane is
// stored in, and with it the policy the inner kernel runs:
//
//   OZAKI_FP8   Ozaki I, 1-byte E4M3 slices, wmma_*_fp8_fp8. RDNA4 only.
//   OZAKI_FP16  Ozaki I, 2-byte FP16 slices, wmma_f32_*_f16. RDNA3 and RDNA4.
//   OZAKI_BF16  BF16x9, Ozaki I on 2-byte BF16 slices, wmma_f32_*_bf16. RDNA3 and RDNA4.
//   OZAKI_INT8  Ozaki II, 1-byte INT8 residues, wmma_i32_*_iu8. RDNA3 and RDNA4.
//
// The generation gate, exactly one per build, picks the WMMA operand and result layout:
//
//   OZAKI_RDNA3  gfx11. A lane holds all 16 K values of its row.
//   OZAKI_RDNA4  gfx12. Lanes 0-15 hold K values 0-7 and lanes 16-31 hold 8-15.
//
// A program is built from one translation-unit group per element gate, all sharing one
// generation gate: the Ozaki I sources once per substrate (FP8, FP16 and BF16 on RDNA4,
// FP16 and BF16 on RDNA3) and the Ozaki II sources under OZAKI_INT8. They have to be
// separate because the inner kernel sizes its LDS tiles, 128-bit copies and row padding from
// the element type, and because each translation unit has exactly one `substrate` type.
// Each Ozaki I substrate keeps its entry points in its own namespace (OZAKI_NS below), so
// the groups link into one program.
//
// A is row-major [M][K], B is column-major [N][K]. Both are contiguous along K, so LDS
// tiles are K-contiguous and a WMMA fragment is a contiguous run of K values per lane.
#pragma once

#include <cstdlib>
#include <hip/hip_fp16.h>
#include <hip/hip_fp8.h>
#include <hip/hip_runtime.h>

#include <iostream>

// Default to the FP8 substrate when nothing is specified, matching the RDNA4 post.
#if !defined(OZAKI_FP8) && !defined(OZAKI_FP16) && !defined(OZAKI_BF16) && !defined(OZAKI_INT8)
#define OZAKI_FP8
#endif
#if defined(OZAKI_FP8) + defined(OZAKI_FP16) + defined(OZAKI_BF16) + defined(OZAKI_INT8) != 1
#error "select exactly one element type: OZAKI_FP8, OZAKI_FP16, OZAKI_BF16 or OZAKI_INT8"
#endif

// Infer the generation from the Ozaki I substrate when it is not given, so a build that
// sets only OZAKI_FP8 or OZAKI_FP16 keeps working.
#if !defined(OZAKI_RDNA3) && !defined(OZAKI_RDNA4)
#if defined(OZAKI_FP16)
#define OZAKI_RDNA3
#else
#define OZAKI_RDNA4
#endif
#endif
#if defined(OZAKI_RDNA3) && defined(OZAKI_RDNA4)
#error "select exactly one generation: OZAKI_RDNA3 or OZAKI_RDNA4"
#endif
#if defined(OZAKI_FP8) && defined(OZAKI_RDNA3)
#error "RDNA3 has no FP8 WMMA; build Ozaki I on RDNA3 with OZAKI_FP16 or OZAKI_BF16"
#endif

// The namespace a translation unit's Ozaki I entry points live in, one per substrate.
#if defined(OZAKI_FP8)
#define OZAKI_NS ozaki_fp8
#elif defined(OZAKI_FP16)
#define OZAKI_NS ozaki_fp16
#elif defined(OZAKI_BF16)
#define OZAKI_NS ozaki_bf16
#endif

// The device targets each generation covers. Only defined in a device pass: the host pass
// sees neither, so nothing here may be required outside device code.
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) \
    || defined(__gfx1151__) || defined(__gfx1152__)
#define OZAKI_DEVICE_RDNA3
#endif
#if defined(__gfx1200__) || defined(__gfx1201__)
#define OZAKI_DEVICE_RDNA4
#endif

// Catch a generation gate that disagrees with --offload-arch. The fragment types follow the
// gate, so a mismatch would otherwise reach the WMMA builtin with the wrong operand width.
#if defined(__HIP_DEVICE_COMPILE__)
#if defined(OZAKI_RDNA3) && !defined(OZAKI_DEVICE_RDNA3)
#error "OZAKI_RDNA3 is set, but the device target is not a supported gfx11 part"
#endif
#if defined(OZAKI_RDNA4) && !defined(OZAKI_DEVICE_RDNA4)
#error "OZAKI_RDNA4 is set, but the device target is not a supported gfx12 part"
#endif
#endif

constexpr int error_exit_code = -1;

#define HIP_CHECK(condition)                                                                \
    {                                                                                       \
        const hipError_t error = condition;                                                 \
        if(error != hipSuccess)                                                             \
        {                                                                                   \
            std::cerr << "An error encountered: \"" << hipGetErrorString(error) << "\" at " \
                      << __FILE__ << ':' << __LINE__ << std::endl;                          \
            std::exit(error_exit_code);                                                     \
        }                                                                                   \
    }

#define HIPBLASLT_CHECK(condition)                                                             \
    {                                                                                          \
        const hipblasStatus_t status = condition;                                              \
        if(status != HIPBLAS_STATUS_SUCCESS)                                                   \
        {                                                                                      \
            std::cerr << "hipBLASLt error encountered: " << static_cast<int>(status) << " at " \
                      << __FILE__ << ':' << __LINE__ << std::endl;                             \
            std::exit(error_exit_code);                                                        \
        }                                                                                      \
    }

/// One Ozaki II residue. Residues lie in [0, 127), so they are stored unsigned. Declared in
/// every translation unit, unlike `substrate`, so the residue-plane entry points have one
/// signature wherever they are declared.
using residue_t = unsigned char;

/// The raw return of the buffer load intrinsic, before reinterpreting.
using b128_raw = unsigned int [[clang::ext_vector_type(4)]];

/// Size of the WMMA instruction's output tile, and of its K step.
constexpr int wmma_tile = 16;
/// Lanes in a wave32 wavefront.
constexpr int wave_size = 32;
/// Rows of a 16x16 output tile one lane holds (half the tile, two lane groups).
constexpr int acc_rows_per_lane = wmma_tile / 2;

/// Threads in a block holding a WavesM x WavesN grid of waves.
constexpr int wave_grid_threads(int waves_m, int waves_n)
{
    return waves_m * waves_n * wave_size;
}

// ---------------------------------------------------------------------------
// Substrate. Each element gate has its own header, which defines:
//
//   substrate               the low-precision element type an operand plane is stored in
//   elems_per_b128, lds_pad the 128-bit copy width and LDS row padding for that width
//   split helpers           what the substrate's split pass needs (Ozaki I only)
//   compute policy          SubstratePolicy (Ozaki I) or Int8Policy (Ozaki II)
//
// The inner kernel is written against the policy interface (FragmentA/B, Accumulator,
// Output, k_offset, lane_base, load_a, load_b, load_at, mma, store_c), so the same kernel
// serves every substrate. Fragment reads use __builtin_memcpy: a vector register cannot be
// indexed dynamically, so an indexed loop over the elements forces the fragment to scratch.
// store_c takes an `Accumulate` flag: the Ozaki I composition sums the slice-pair products
// into the same C, so every product after the first adds into what is already there.
// ---------------------------------------------------------------------------
#if defined(OZAKI_FP8)
#include "substrate_fp8.hpp"
#elif defined(OZAKI_FP16)
#include "substrate_fp16.hpp"
#elif defined(OZAKI_BF16)
#include "substrate_bf16.hpp"
#else
#include "substrate_int8.hpp"
#endif

/// A full 128-bit vector of substrate values: what a single 128-bit access moves.
using substrate_vec = substrate [[clang::ext_vector_type(elems_per_b128)]];

/// Loads one 128-bit chunk of substrate values from a buffer resource into a register.
__device__ __forceinline__ void
    load_chunk(substrate_vec& into, __amdgpu_buffer_rsrc_t resource, int byte_offset)
{
    const b128_raw raw = __builtin_amdgcn_raw_buffer_load_b128(resource, byte_offset, 0, 0);
    __builtin_memcpy(&into, &raw, sizeof(raw));
}


/// Where one thread's chunks of a tile live, in LDS and in global memory.
///
/// Chunks are `Threads * elems_per_b128` elements apart, which is a whole number of tile
/// rows, so chunk `c` sits `c * rows_per_chunk` rows below chunk 0 at the same K offset.
/// The divide and remainder converting a flat index to (row, k) therefore depend only on
/// the thread and are evaluated once here, leaving each chunk a fixed stride away.
template<int BlockK, int Threads, int Stride>
struct CopyAddress
{
    /// Rows of the tile between one chunk and the next.
    static constexpr int rows_per_chunk = (Threads * elems_per_b128) / BlockK;

    static_assert((Threads * elems_per_b128) % BlockK == 0,
                  "chunk spacing must be a whole number of tile rows");

    /// This thread's position in the tile, shared by all of its chunks.
    int row;
    int k;

    __device__ __forceinline__ explicit CopyAddress(int thread)
        : row(thread * elems_per_b128 / BlockK), k(thread * elems_per_b128 % BlockK)
    {}

    /// Element offset of chunk `chunk` within an LDS tile.
    __device__ __forceinline__ int lds(int chunk) const
    {
        return (row + chunk * rows_per_chunk) * Stride + k;
    }

    /// Element offset of chunk `chunk` in a K-contiguous matrix with leading dimension
    /// `K`, for a tile starting at row `origin` and K position `k_origin`.
    __device__ __forceinline__ int global(int chunk, int origin, int k_origin, int K) const
    {
        return (origin + row + chunk * rows_per_chunk) * K + k_origin + k;
    }
};

/// The reads one operand needs during an interleaved fold, as base-plus-constant.
///
/// Each read has a thread-dependent part and a fragment- or chunk-dependent part. This
/// holds the first and takes the second as a template argument, leaving nothing to
/// compute at the point of use.
template<typename Policy, int BlockK, int Threads, int Stride>
struct OperandReader
{
    using Address = CopyAddress<BlockK, Threads, Stride>;

    /// One substrate element is one or two bytes; sizeof gives the byte offset scale.
    static constexpr int element_bytes = static_cast<int>(sizeof(substrate));

    /// This wave's first element within an LDS tile, and the LDS tile it currently
    /// reads from. Every fragment sits a compile-time distance from `tile`.
    int              lane_offset;
    const substrate* tile;

    /// The matrix in global memory, this thread's byte offset into the tile being
    /// prefetched, and the distance from one chunk of it to the next.
    __amdgpu_buffer_rsrc_t resource;
    int                    offset;
    int                    chunk_bytes;

    __device__ __forceinline__ OperandReader(int                    wave_offset,
                                             int                    lane,
                                             __amdgpu_buffer_rsrc_t resource,
                                             const Address&         address,
                                             int                    origin,
                                             int                    K)
        : lane_offset(wave_offset * Stride + Policy::lane_base(lane, Stride))
        , tile(nullptr)
        , resource(resource)
        , offset(address.global(0, origin, BlockK, K) * element_bytes)
        , chunk_bytes(Address::rows_per_chunk * K * element_bytes)
    {}

    /// Points the reader at one of the LDS buffers.
    __device__ __forceinline__ void read_from(const substrate* lds)
    {
        tile = lds + lane_offset;
    }

    /// Moves the prefetch on to the next K tile.
    __device__ __forceinline__ void advance()
    {
        offset += BlockK * element_bytes;
    }

    /// Element offset of the fragment at tile row `Row` of K slice `Slice`.
    template<int Row, int Slice>
    static constexpr int fragment_offset()
    {
        return Row * wmma_tile * Stride + Slice * wmma_tile;
    }

    template<int Row, int Slice, typename Fragment>
    __device__ __forceinline__ void read_fragment(Fragment& fragment) const
    {
        Policy::load_at(fragment, tile + fragment_offset<Row, Slice>());
    }

    template<int Index>
    __device__ __forceinline__ void prefetch(substrate_vec* into) const
    {
        load_chunk(into[Index], resource, offset + Index * chunk_bytes);
    }
};

/// Config word for a raw buffer on gfx11 and gfx12: an untyped buffer, bounds-checked
/// against the size given below. The field layout is in the ISA guides, under the buffer
/// resource descriptor.
constexpr unsigned buffer_config_word = 0x31004000;

/// Wraps a pointer in a buffer resource descriptor. Loads against it return zero for
/// out-of-bounds addresses instead of faulting, which allows block tiles that do not
/// divide the matrix evenly.
///
/// \param bytes  the size the hardware clamps against, so it must be the whole allocation.
__device__ __forceinline__ __amdgpu_buffer_rsrc_t make_buffer(const void* ptr, unsigned bytes)
{
    return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(ptr),
                                             /*stride=*/0,
                                             bytes,
                                             buffer_config_word);
}

/// Maps a 1D block index onto an output tile, grouping concurrent blocks so they share
/// rows of A and columns of B in L2.
///
/// This is composable_kernel's BlockToCTileMap_M00_N0_M01Adapt reduced to the one case
/// needed here. `tiles_m` and `tiles_n` are the tile counts in each dimension.
template<int BlockM, int BlockN, int GroupSize = 8>
__device__ __forceinline__ void
    map_block_swizzled(int block, int tiles_m, int tiles_n, int* tile_row, int* tile_col)
{
    if(tiles_m == 1 || tiles_n == 1)
    {
        *tile_row = (block / tiles_n) * BlockM;
        *tile_col = (block % tiles_n) * BlockN;
        return;
    }

    const int index_n = block % tiles_n;
    const int index_m = block / tiles_n;

    const int group_rows
        = (index_m < tiles_m - tiles_m % GroupSize) ? GroupSize : tiles_m % GroupSize;

    const int group = index_m / GroupSize;
    const int local = index_n + (index_m % GroupSize) * tiles_n;

    *tile_row = (local % group_rows + group * GroupSize) * BlockM;
    *tile_col = (local / group_rows) * BlockN;
}
