/***************************************************************************
 Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
***************************************************************************/

// Ozaki-I inner GEMM and composition for RDNA3 and RDNA4.
//
// The inner kernel is the FP8 post's final kernel with two changes:
//
//   - the element type and WMMA instruction come from the substrate policy, so the same
//     body runs FP8, FP16 and BF16 slices on gfx12 and FP16 and BF16 slices on gfx11;
//   - store_c takes an Accumulate flag, so the S_A*S_B partial products of the Ozaki
//     composition sum into C instead of overwriting it.
//
// Everything else — buffer descriptors, the deep-K LDS slice, the cache-reusing block
// order, the copy interleaved into the fold, one LDS buffer or two — is carried over
// unchanged. The fold's per-step indices are compile-time constants supplied by a
// recursive template so the fragment and accumulator registers never spill to scratch.
//
// launch_ozaki drives the whole scheme: split A and B into substrate planes, run one inner
// GEMM per (A-plane, B-plane) pair accumulating into C, then, for FP8 and FP16, undo the
// split's row scaling.
//
// build.sh compiles this file once per element gate. Under OZAKI_FP8, OZAKI_FP16 or
// OZAKI_BF16 it yields that substrate's Ozaki I entry points, in its own namespace; under
// OZAKI_INT8 it yields the Ozaki II ones. The inner kernel sits in an anonymous namespace, so
// each compilation keeps its own copy, sized for its own element width, and only the
// explicit instantiations below are visible to the linker.
#include "configs.hpp"
#include "gemm_common.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace
{
/// Everything one step of the fold needs, gathered so the recursion carries a single
/// reference rather than a long parameter list.
template<typename Policy, int BlockM, int BlockN, int BlockK, int WavesM, int WavesN>
struct FoldContext
{
    static constexpr int threads = wave_grid_threads(WavesM, WavesN);

    static constexpr int tiles_m  = BlockM / WavesM / wmma_tile;
    static constexpr int tiles_n  = BlockN / WavesN / wmma_tile;
    static constexpr int k_slices = BlockK / wmma_tile;
    static constexpr int stride   = BlockK + lds_pad;
    static constexpr int pass     = threads * elems_per_b128;
    static constexpr int whole_a  = (BlockM * BlockK) / pass;
    static constexpr int whole_b  = (BlockN * BlockK) / pass;
    static constexpr int chunks_a = (BlockM * BlockK + pass - 1) / pass;
    static constexpr int chunks_b = (BlockN * BlockK + pass - 1) / pass;
    static constexpr int steps    = k_slices * tiles_m * tiles_n;

    using Reader = OperandReader<Policy, BlockK, threads, stride>;

    Reader reader_a;
    Reader reader_b;

    typename Policy::FragmentA* a;
    typename Policy::FragmentB* b;
    typename Policy::Accumulator (*acc)[tiles_n];

    substrate_vec* staged_a;
    substrate_vec* staged_b;
};

/// Writes staged chunks of one operand into its LDS tile.
template<typename Addr, int Rows, int Chunks, int Whole>
__device__ __forceinline__ void
    commit_chunks(substrate* tile, const Addr& address, const substrate_vec* staged)
{
    for(int chunk = 0; chunk < Whole; ++chunk)
    {
        *reinterpret_cast<substrate_vec*>(&tile[address.lds(chunk)]) = staged[chunk];
    }
    if constexpr(Chunks > Whole)
    {
        if(address.row + Whole * Addr::rows_per_chunk < Rows)
        {
            *reinterpret_cast<substrate_vec*>(&tile[address.lds(Whole)]) = staged[Whole];
        }
    }
}

/// The (m, n, slice) position step `Step` occupies in the traversal.
/// n runs fastest within each (slice, m) pair.
template<int Step, int TilesM, int TilesN>
struct FoldPosition
{
    static constexpr int outer = Step / TilesN;

    static constexpr int m = outer % TilesM;
    static constexpr int n = Step % TilesN;

    static constexpr int slice = outer / TilesM;

    static constexpr int a_index = slice * TilesM + m;
    static constexpr int b_index = slice * TilesN + n;
};

template<typename Policy,
         int  Step,
         int  BlockM,
         int  BlockN,
         int  BlockK,
         int  WavesM,
         int  WavesN,
         bool Prefetch>
struct FoldStep
{
    using Context = FoldContext<Policy, BlockM, BlockN, BlockK, WavesM, WavesN>;

    static constexpr int tiles_m = Context::tiles_m;
    static constexpr int tiles_n = Context::tiles_n;

    using here = FoldPosition<Step, tiles_m, tiles_n>;
    using next = FoldPosition<Step + 1 < Context::steps ? Step + 1 : Step, tiles_m, tiles_n>;

    __device__ static void run(const Context& ctx)
    {
        // One chunk of the next tile per instruction, alternating operands.
        if constexpr(Prefetch)
        {
            constexpr int piece = Step / 2;
            if constexpr(Step % 2 == 0)
            {
                if constexpr(piece < Context::chunks_a)
                {
                    ctx.reader_a.template prefetch<piece>(ctx.staged_a);
                }
            }
            else if constexpr(piece < Context::chunks_b)
            {
                ctx.reader_b.template prefetch<piece>(ctx.staged_b);
            }
        }

        // Each fragment is read one step ahead of the instruction that consumes it.
        if constexpr(Step + 1 < Context::steps)
        {
            if constexpr(next::a_index != here::a_index)
            {
                ctx.reader_a.template read_fragment<next::m, next::slice>(ctx.a[next::a_index]);
            }
            if constexpr(next::m == 0)
            {
                ctx.reader_b.template read_fragment<next::n, next::slice>(ctx.b[next::b_index]);
            }
        }

        __builtin_amdgcn_s_setprio(1);
        Policy::mma(ctx.acc[here::m][here::n], ctx.a[here::a_index], ctx.b[here::b_index]);
        __builtin_amdgcn_s_setprio(0);

        if constexpr(Step + 1 < Context::steps)
        {
            FoldStep<Policy, Step + 1, BlockM, BlockN, BlockK, WavesM, WavesN, Prefetch>::run(ctx);
        }
    }

    /// Reads the operands the first step multiplies.
    __device__ static void prologue(const Context& ctx)
    {
        ctx.reader_a.template read_fragment<here::m, here::slice>(ctx.a[here::a_index]);
        ctx.reader_b.template read_fragment<here::n, here::slice>(ctx.b[here::b_index]);
    }
};

/// One inner GEMM over a single A-plane and B-plane. `Accumulate` chooses whether the
/// output adds into C (every partial product after the first) or overwrites it (the first).
///
/// \tparam BlockM, BlockN  output tile computed by one block
/// \tparam BlockK          K values held in LDS at a time
/// \tparam SingleBuffer    one LDS buffer instead of two
/// \tparam Accumulate      C += tile instead of C = tile
template<typename Policy,
         int  BlockM,
         int  BlockN,
         int  BlockK,
         int  WavesM,
         int  WavesN,
         bool SingleBuffer,
         bool Accumulate>
__global__ __launch_bounds__(wave_grid_threads(WavesM, WavesN)) void gemm_plane(
    const substrate* __restrict__ A,
    const substrate* __restrict__ B,
    typename Policy::Output* __restrict__ C,
    int M,
    int N,
    int K)
{
    using Context = FoldContext<Policy, BlockM, BlockN, BlockK, WavesM, WavesN>;

    constexpr int threads = Context::threads;

    constexpr int tiles_m  = Context::tiles_m;
    constexpr int tiles_n  = Context::tiles_n;
    constexpr int k_slices = Context::k_slices;
    constexpr int stride   = Context::stride;
    constexpr int chunks_a = Context::chunks_a;
    constexpr int chunks_b = Context::chunks_b;
    constexpr int whole_a  = Context::whole_a;
    constexpr int whole_b  = Context::whole_b;
    constexpr int buffers  = SingleBuffer ? 1 : 2;

    constexpr int other = SingleBuffer ? 0 : 1;

    __shared__ substrate tile_a[buffers][BlockM * stride];
    __shared__ substrate tile_b[buffers][BlockN * stride];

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

    const __amdgpu_buffer_rsrc_t buffer_a
        = make_buffer(A, static_cast<unsigned>(M) * K * sizeof(substrate));
    const __amdgpu_buffer_rsrc_t buffer_b
        = make_buffer(B, static_cast<unsigned>(K) * N * sizeof(substrate));

    using CopyAddr = CopyAddress<BlockK, threads, stride>;
    const CopyAddr address(thread);

    typename Policy::Accumulator acc[tiles_m][tiles_n] = {};
    typename Policy::FragmentA   a[k_slices * tiles_m];
    typename Policy::FragmentB   b[k_slices * tiles_n];

    substrate_vec staged_a[chunks_a];
    substrate_vec staged_b[chunks_b];

    const int num_k_tiles = (K + BlockK - 1) / BlockK;
    int       buffer      = 0;

    constexpr int element_bytes = static_cast<int>(sizeof(substrate));
    for(int chunk = 0; chunk < chunks_a; ++chunk)
    {
        const int offset = address.global(chunk, block_row, 0, K);
        load_chunk(staged_a[chunk], buffer_a, offset * element_bytes);
    }
    for(int chunk = 0; chunk < chunks_b; ++chunk)
    {
        const int offset = address.global(chunk, block_col, 0, K);
        load_chunk(staged_b[chunk], buffer_b, offset * element_bytes);
    }
    commit_chunks<CopyAddr, BlockM, chunks_a, whole_a>(&tile_a[buffer][0], address, staged_a);
    commit_chunks<CopyAddr, BlockN, chunks_b, whole_b>(&tile_b[buffer][0], address, staged_b);
    __syncthreads();

    typename Context::Reader reader_a(wave_row, lane, buffer_a, address, block_row, K);
    typename Context::Reader reader_b(wave_col, lane, buffer_b, address, block_col, K);

    auto context_for = [&]()
    {
        reader_a.read_from(&tile_a[buffer][0]);
        reader_b.read_from(&tile_b[buffer][0]);
        return Context{reader_a, reader_b, a, b, acc, staged_a, staged_b};
    };

    for(int k_tile = 0; k_tile < num_k_tiles - 1; ++k_tile)
    {
        FoldStep<Policy, 0, BlockM, BlockN, BlockK, WavesM, WavesN, true>::prologue(context_for());
        FoldStep<Policy, 0, BlockM, BlockN, BlockK, WavesM, WavesN, true>::run(context_for());

        if constexpr(SingleBuffer)
        {
            __syncthreads();
        }
        commit_chunks<CopyAddr, BlockM, chunks_a, whole_a>(&tile_a[buffer ^ other][0],
                                                           address,
                                                           staged_a);
        commit_chunks<CopyAddr, BlockN, chunks_b, whole_b>(&tile_b[buffer ^ other][0],
                                                           address,
                                                           staged_b);
        __syncthreads();
        buffer ^= other;
        reader_a.advance();
        reader_b.advance();
    }

    FoldStep<Policy, 0, BlockM, BlockN, BlockK, WavesM, WavesN, false>::prologue(context_for());
    FoldStep<Policy, 0, BlockM, BlockN, BlockK, WavesM, WavesN, false>::run(context_for());

    for(int m = 0; m < tiles_m; ++m)
    {
        for(int n = 0; n < tiles_n; ++n)
        {
            Policy::template store_c<Accumulate>(acc[m][n],
                                                 C,
                                                 block_row + wave_row + m * wmma_tile,
                                                 block_col + wave_col + n * wmma_tile,
                                                 M,
                                                 N,
                                                 lane);
        }
    }
}

/// Launches one inner GEMM over the given plane pair with one fixed tile shape.
template<typename Policy, typename Tile, bool Accumulate>
void launch_plane(
    const substrate* A, const substrate* B, typename Policy::Output* C, int M, int N, int K)
{
    // The buffer descriptors bound reads against the whole allocation, so a K tile that ran
    // past the end of a row would read the next row rather than zeros (see configs.hpp).
    if(K % Tile::block_k != 0)
    {
        std::fprintf(stderr, "K = %d is not a multiple of the tile's K depth %d\n", K, Tile::block_k);
        std::exit(EXIT_FAILURE);
    }
    const int blocks
        = ((M + Tile::block_m - 1) / Tile::block_m) * ((N + Tile::block_n - 1) / Tile::block_n);
    const dim3 grid(blocks);
    const dim3 block(Tile::threads);
    gemm_plane<Policy,
               Tile::block_m,
               Tile::block_n,
               Tile::block_k,
               Tile::waves_m,
               Tile::waves_n,
               Tile::single_buffer,
               Accumulate><<<grid, block>>>(A, B, C, M, N, K);
}

/// One tile shape's footprint, read once: its LDS from the tile shape, and from the runtime
/// whether the compiled kernel spills registers to scratch. The overwriting variant stands in
/// for both, since the accumulating one differs only in the final store.
template<typename Policy, typename Tile>
const TileFootprint& footprint()
{
    static const TileFootprint value = []
    {
        hipFuncAttributes attributes{};
        HIP_CHECK(hipFuncGetAttributes(&attributes,
                                       reinterpret_cast<const void*>(&gemm_plane<Policy,
                                                                                 Tile::block_m,
                                                                                 Tile::block_n,
                                                                                 Tile::block_k,
                                                                                 Tile::waves_m,
                                                                                 Tile::waves_n,
                                                                                 Tile::single_buffer,
                                                                                 false>)));
        return TileFootprint{Tile::block_m,
                             Tile::block_n,
                             Tile::lds_bytes,
                             attributes.localSizeBytes > 0};
    }();
    return value;
}

/// Chooses between the large and the small tile for an M x N inner GEMM.
template<typename Policy, typename Large, typename Small>
TileChoice tile_choice(int M, int N)
{
    return choose_tile(M, N, footprint<Policy, Large>(), footprint<Policy, Small>());
}

/// Launches one inner GEMM over the given plane pair, on the given substrate policy, with the
/// large or the small tile, whichever tile_choice picks for this problem size. Every tile
/// accumulates each output's 16-wide K steps in ascending order, so the choice changes speed,
/// not the result.
template<typename Policy, typename Large, typename Small, bool Accumulate>
void run_plane(
    const substrate* A, const substrate* B, typename Policy::Output* C, int M, int N, int K)
{
    if(tile_choice<Policy, Large, Small>(M, N) == TileChoice::small)
    {
        launch_plane<Policy, Small, Accumulate>(A, B, C, M, N, K);
    }
    else
    {
        launch_plane<Policy, Large, Accumulate>(A, B, C, M, N, K);
    }
}

/// A device scratch buffer that is allocated on first use, grown only when a call needs more,
/// and kept across calls. Repeated calls at one problem size then allocate nothing, so a timed
/// call measures GPU work rather than hipMalloc and hipFree. It is released explicitly, at
/// exit, rather than in a destructor, which could run after the HIP runtime has shut down.
class ScratchBuffer
{
public:
    template<typename T>
    T* reserve(size_t count)
    {
        const size_t bytes = count * sizeof(T);
        if(bytes > bytes_)
        {
            release();
            HIP_CHECK(hipMalloc(&ptr_, bytes));
            bytes_ = bytes;
        }
        return static_cast<T*>(ptr_);
    }

    void release()
    {
        if(ptr_ != nullptr)
        {
            HIP_CHECK(hipFree(ptr_));
        }
        ptr_   = nullptr;
        bytes_ = 0;
    }

private:
    void*  ptr_   = nullptr;
    size_t bytes_ = 0;
};
} // namespace

// tune/tune_plane.hip includes this file with OZAKI_KERNEL_ONLY defined, to time the inner GEMM
// alone. The Ozaki entry points below are then left out, along with their split and
// reconstruction dependencies.
#if defined(OZAKI_NS) && !defined(OZAKI_KERNEL_ONLY)

// Ozaki I, once per substrate: FP8, FP16 or BF16, in that substrate's namespace.
namespace OZAKI_NS
{
namespace
{
/// Ozaki I scratch: the substrate planes and, for FP8 and FP16, the per-row scale
/// exponents, kept across calls.
ScratchBuffer planes_a_scratch;
ScratchBuffer planes_b_scratch;
ScratchBuffer scale_a_scratch;
ScratchBuffer scale_b_scratch;
} // namespace

/// One instantiation per Ozaki configuration in the sweep.
///
/// A is [M][K] row-major, B is [N][K] column-major; both split the same way. The plane
/// arrays and scale vectors are scratch, kept across calls (see ScratchBuffer) so the driver
/// stays a plain (A, B, C) call that allocates nothing once warmed up. BF16 needs no scale
/// vectors and no reconstruction (see split_scales_rows).
template<typename Cfg>
void launch_ozaki(const float* A, const float* B, float* C, int M, int N, int K)
{
    using Tile = typename Cfg::Tile;

    const size_t a_plane = static_cast<size_t>(M) * K;
    const size_t b_plane = static_cast<size_t>(N) * K;

    substrate* planes_a = planes_a_scratch.reserve<substrate>(Cfg::slices_a * a_plane);
    substrate* planes_b = planes_b_scratch.reserve<substrate>(Cfg::slices_b * b_plane);
    int*       scale_a
        = split_scales_rows ? scale_a_scratch.reserve<int>(static_cast<size_t>(M)) : nullptr;
    int* scale_b
        = split_scales_rows ? scale_b_scratch.reserve<int>(static_cast<size_t>(N)) : nullptr;

    split_operand(A, planes_a, scale_a, M, K, Cfg::slices_a);
    split_operand(B, planes_b, scale_b, N, K, Cfg::slices_b);

    // Compose: sum the (A-plane, B-plane) partial products into C, every pair or, with
    // OZAKI_TRIANGULAR, the leading ones (see uses_slice_pair). The first pair, (0, 0), is always
    // used and writes C, and the rest accumulate. The scaled result carries 2^(dA_i + eB_j) per
    // entry.
    bool first = true;
    for(int p = 0; p < Cfg::slices_a; ++p)
    {
        for(int q = 0; q < Cfg::slices_b; ++q)
        {
            if(!uses_slice_pair(p, q, Cfg::slices_a, Cfg::slices_b))
            {
                continue;
            }
            const substrate* ap = planes_a + static_cast<size_t>(p) * a_plane;
            const substrate* bq = planes_b + static_cast<size_t>(q) * b_plane;
            if(first)
            {
                run_plane<SubstratePolicy, Tile, OZAKI_SUBSTRATE_TILE_SMALL, /*Accumulate=*/false>(
                    ap, bq, C, M, N, K);
                first = false;
            }
            else
            {
                run_plane<SubstratePolicy, Tile, OZAKI_SUBSTRATE_TILE_SMALL, /*Accumulate=*/true>(
                    ap, bq, C, M, N, K);
            }
        }
    }

#if !defined(OZAKI_BF16)
    reconstruct(C, scale_a, scale_b, M, N);
#endif
}

void ozaki_release_workspace()
{
    planes_a_scratch.release();
    planes_b_scratch.release();
    scale_a_scratch.release();
    scale_b_scratch.release();
}

#define INSTANTIATE(TILE, SA, SB)                                                          \
    template void launch_ozaki<OzakiConfig<TILE, SA, SB>>(const float*,                    \
                                                          const float*,                    \
                                                          float*,                          \
                                                          int,                             \
                                                          int,                             \
                                                          int);
OZAKI_SUBSTRATE_CONFIGS(INSTANTIATE)
#undef INSTANTIATE

TileChoice ozaki_tile_choice(int M, int N)
{
    return tile_choice<SubstratePolicy, OZAKI_SUBSTRATE_TILE_LARGE, OZAKI_SUBSTRATE_TILE_SMALL>(M,
                                                                                            N);
}
} // namespace OZAKI_NS

#endif // OZAKI_NS && !OZAKI_KERNEL_ONLY

#if defined(OZAKI_INT8) && !defined(OZAKI_KERNEL_ONLY)

namespace
{
/// Widest integer, in bits, whose products over a length-K reduction stay below M/2, where
/// M is the product of the r moduli. From K * (2^b)^2 < M/2, i.e. b < (log2(M/2/K)) / 2,
/// with one bit of safety margin. This is the target width the split scales each row into.
int crt_int_bits(const int* moduli, int r, int K)
{
    double log2_m = 0.0;
    for(int i = 0; i < r; ++i)
    {
        log2_m += std::log2(static_cast<double>(moduli[i]));
    }
    const double bound = 0.5 * (log2_m - 1.0 - std::log2(static_cast<double>(K)));
    int          bits  = static_cast<int>(std::floor(bound)) - 1;
    // A fixed cap for the sample (the residue GEMMs only ever see values below 127, so the
    // INT32 accumulator is not the limit), and a sane minimum.
    if(bits > 20)
    {
        bits = 20;
    }
    if(bits < 1)
    {
        bits = 1;
    }
    return bits;
}

/// Modular inverse of a mod m by the extended Euclidean algorithm, result in [0, m).
int mod_inverse(int a, int m)
{
    int t = 0, new_t = 1, r = m, new_r = a % m;
    while(new_r != 0)
    {
        const int quotient = r / new_r;
        int       tmp      = t - quotient * new_t;
        t                  = new_t;
        new_t              = tmp;
        tmp                = r - quotient * new_r;
        r                  = new_r;
        new_r              = tmp;
    }
    if(t < 0)
    {
        t += m;
    }
    return t;
}

/// Ozaki II scratch: residue planes, INT32 residue products and scale exponents, kept across
/// calls like the Ozaki I scratch.
ScratchBuffer residue_a_scratch;
ScratchBuffer residue_b_scratch;
ScratchBuffer products_scratch;
ScratchBuffer scale2_a_scratch;
ScratchBuffer scale2_b_scratch;

/// The moduli and, per moduli count r, the pairwise Garner inverses on the device. Both are
/// constants, so each is uploaded once rather than copied on every call.
int* device_moduli                   = nullptr;
int* device_inverses[max_moduli + 1] = {};

const int* moduli_on_device()
{
    if(device_moduli == nullptr)
    {
        HIP_CHECK(hipMalloc(&device_moduli, max_moduli * sizeof(int)));
        HIP_CHECK(hipMemcpy(
            device_moduli, ozaki2_moduli, max_moduli * sizeof(int), hipMemcpyHostToDevice));
    }
    return device_moduli;
}

/// Garner inverses for r moduli, laid out as garner_reconstruct expects:
/// garner_inv[i*r + j] = (m_j)^-1 mod m_i for j < i.
const int* inverses_on_device(int r)
{
    if(device_inverses[r] == nullptr)
    {
        int host_inv[max_moduli * max_moduli] = {};
        for(int i = 0; i < r; ++i)
        {
            for(int j = 0; j < i; ++j)
            {
                host_inv[i * r + j] = mod_inverse(ozaki2_moduli[j], ozaki2_moduli[i]);
            }
        }
        HIP_CHECK(hipMalloc(&device_inverses[r], r * r * sizeof(int)));
        HIP_CHECK(hipMemcpy(
            device_inverses[r], host_inv, r * r * sizeof(int), hipMemcpyHostToDevice));
    }
    return device_inverses[r];
}
} // namespace

/// Runs one Ozaki II configuration end to end: integer split into residue planes, one
/// modular INT8 GEMM per modulus, then CRT (Garner) reconstruction to FP32.
template<typename Cfg>
void launch_ozaki2(const float* A, const float* B, float* C, int M, int N, int K)
{
    using Tile             = typename Cfg::Tile;
    constexpr int r        = Cfg::moduli;
    const size_t  a_plane  = static_cast<size_t>(M) * K;
    const size_t  b_plane  = static_cast<size_t>(N) * K;
    const size_t  c_plane  = static_cast<size_t>(M) * N;

    const int int_bits = crt_int_bits(ozaki2_moduli, r, K);

    residue_t* planes_a = residue_a_scratch.reserve<residue_t>(r * a_plane);
    residue_t* planes_b = residue_b_scratch.reserve<residue_t>(r * b_plane);
    int*       residues = products_scratch.reserve<int>(r * c_plane);
    int*       scale_a  = scale2_a_scratch.reserve<int>(static_cast<size_t>(M));
    int*       scale_b  = scale2_b_scratch.reserve<int>(static_cast<size_t>(N));
    const int* dev_mod  = moduli_on_device();
    const int* dev_inv  = inverses_on_device(r);

    split_operand_crt(A, planes_a, scale_a, dev_mod, M, K, r, int_bits);
    split_operand_crt(B, planes_b, scale_b, dev_mod, N, K, r, int_bits);

    // One INT8 modular GEMM per modulus, each writing its own INT32 residue plane. There is
    // no cross-plane accumulation: the r products are independent and combined only in Garner.
    for(int i = 0; i < r; ++i)
    {
        const residue_t* ai = planes_a + static_cast<size_t>(i) * a_plane;
        const residue_t* bi = planes_b + static_cast<size_t>(i) * b_plane;
        int*             ci = residues + static_cast<size_t>(i) * c_plane;
        run_plane<Int8Policy, Tile, OZAKI2_TILE_SMALL, /*Accumulate=*/false>(ai, bi, ci, M, N, K);
    }

    garner_reconstruct(residues, C, dev_mod, dev_inv, scale_a, scale_b, M, N, r);
}

void ozaki2_release_workspace()
{
    residue_a_scratch.release();
    residue_b_scratch.release();
    products_scratch.release();
    scale2_a_scratch.release();
    scale2_b_scratch.release();
    if(device_moduli != nullptr)
    {
        HIP_CHECK(hipFree(device_moduli));
        device_moduli = nullptr;
    }
    for(int*& table : device_inverses)
    {
        if(table != nullptr)
        {
            HIP_CHECK(hipFree(table));
            table = nullptr;
        }
    }
}

#define INSTANTIATE2(TILE, R)                                                              \
    template void launch_ozaki2<OzakiIIConfig<TILE, R>>(const float*,                      \
                                                        const float*,                      \
                                                        float*,                            \
                                                        int,                               \
                                                        int,                               \
                                                        int);
OZAKI2_CONFIGS(INSTANTIATE2)
#undef INSTANTIATE2

TileChoice ozaki2_tile_choice(int M, int N)
{
    return tile_choice<Int8Policy, OZAKI2_TILE_LARGE, OZAKI2_TILE_SMALL>(M, N);
}

#endif // OZAKI_INT8 && !OZAKI_KERNEL_ONLY
