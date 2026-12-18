---
blogpost: true
blog_title: "FP32-Accurate GEMM from Low-Precision Matrix Cores on AMD GPUs"
date: "18 Dec 2026"
author: "Istvan Kiss, Adel Johar, Jan Stephan"
thumbnail: 'ozaki-gemm-thumbnail.jpg'
tags: "Performance, Optimization, C++, Linear Algebra, HPC"
category: "Software tools & optimizations"
target_audience: "GPU compute and HPC developers, AI/ML performance engineers, and numerical-computing practitioners working with mixed-precision GEMM on AMD GPUs. Assumes familiarity with HIP, matrix-core (WMMA/MFMA) programming, and basic floating-point numerics."
key_value_propositions: "Shows how to recover FP32-accurate matrix multiplication from low-precision matrix-core instructions using both Ozaki schemes, FP8, FP16, and BF16 mantissa slicing (Ozaki I, including a single-kernel BF16x9) and INT8 CRT modular arithmetic (Ozaki II), reusing the GEMM kernels of the earlier posts for GPUs of RDNA architecture. Measures both on an RX 9070 XT GPU and a Radeon PRO W7800 GPU to compare FP32 emulation methods on GPUs of RDNA architecture: Ozaki I on FP16 or BF16 slices for FP32, with Ozaki II reserved for FP64."
language: English
myst:
    html_meta:
        "author": "Istvan Kiss, Adel Johar, Jan Stephan"
        "description lang=en": "Recover FP32-accurate GEMM from FP8, FP16, BF16, and INT8 matrix cores on AMD GPUs using the Ozaki schemes, with measured accuracy and throughput."
        "keywords": "Ozaki scheme, Ozaki II, CRT, Chinese Remainder Theorem, FP8, FP16, BF16, BF16x9, INT8, GEMM, mixed precision, matrix cores, WMMA, AMD RDNA 4, RDNA 3, RX 9070 XT, Radeon PRO W7800, ROCm, HPC, error-free transformation"
        "vertical": "HPC, Developers"
        "amd_category": "Developer Resources"
        "amd_asset_type": "Blog"
        "amd_technical_blog_type": "Tools, Features, and Optimizations"
        "amd_blog_hardware_platforms": "Radeon Graphics"
        "amd_blog_development_tools": "ROCm Software"
        "amd_blog_applications": "Design, Simulation & Modeling"
        "amd_blog_topic_categories": "Software & Ecosystem"
        "amd_blog_authors": "Istvan Kiss, Adel Johar, Jan Stephan"
        "property=og:locale": "en_US"
---
<!---
Copyright (c) 2026 Advanced Micro Devices, Inc. (AMD)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
--->

# FP32-Accurate GEMM from Low-Precision Matrix Cores on AMD GPUs

Across GPU generations, low-precision matrix throughput has grown faster than
native FP32 and FP64 throughput. Emulation can convert that surplus into
effective high-precision results, pushing the matrix-core path on GPUs of AMD
RDNA™ architecture with kernels from earlier blog posts.

This post complements rather than replaces native FP32. The goal is to
demonstrate what the low-precision path can achieve when paired with a method
that assembles accurate results from low-precision primitives.

The Ozaki scheme[^ozaki] is that method. It splits each operand into parts the
hardware represents exactly, multiplies the parts at low precision, and
recombines the products to meet a chosen accuracy target. The sample implements
both forms of the Ozaki scheme on the general matrix-matrix multiplication
(GEMM) kernel from the previous posts, reused almost unchanged. A complete
implementation is in the [accompanying
repository](https://github.com/ROCm/rocm-blogs/tree/release/blogs/software-tools-optimization/ozaki-gemm).

The earlier posts in this series built a GEMM kernel and made it fast:

- [RDNA FP16 GEMM](../rdna-fp16-gemm/README.md) derived an FP16 kernel step by
  step on GPUs of RDNA 3 and RDNA 4 architecture.
- [RDNA FP8 GEMM](../rdna-fp8-gemm/README.md) ported it to FP8 on RDNA 4 architecture and
  used the smaller element size to open up larger tiles.

The focus here is different. The GPUs of RDNA 3 and RDNA 4 architecture in this
post have no FP32 matrix instruction, so the question is how the emulation
methods compare for FP32-accurate GEMM on the matrix cores of these GPUs. The
candidates are Ozaki I on FP8, FP16, or BF16 slices, and Ozaki II on INT8
residues. This post measures the accuracy and throughput of each on an AMD
Radeon™ RX 9070 XT GPU (RDNA 4 architecture) and an AMD Radeon PRO W7800 GPU
(RDNA 3 architecture), against FP32 hipBLASLt on the same GPU. For FP64 accuracy
the choice is already Ozaki II, whose cost grows linearly with the precision
recovered. The companion post
[FP64 and FP32 Emulation in hipBLASLt on AMD GPUs](https://rocm.blogs.amd.com/software-tools-optimization/fp-emulation-hipblaslt/README.html)
covers FP64 emulation with Ozaki II.

To work through the examples, you need a ROCm™ platform installation with the
hipBLASLt development package, a GPU of RDNA 3 or RDNA 4 architecture, and
familiarity with [RDNA FP16 GEMM](../rdna-fp16-gemm/README.md) and [RDNA FP8
GEMM](../rdna-fp8-gemm/README.md).

## The Ozaki Scheme

The Ozaki scheme recovers a high-precision matrix product from a low-precision
matrix instruction. It decomposes each operand into parts the instruction can
represent exactly, multiplies the parts, and reassembles the result. It takes
two forms, which differ in how they decompose the operands and therefore in how
their cost grows: quadratically with the precision recovered for Ozaki I,
linearly for Ozaki II. Ozaki I relies on floating-point multiplies with a wider
accumulation than the multiply itself, so it maps to FP8, FP16, or BF16
instructions with FP32 accumulation. Ozaki II works on integers, so INT8 with
INT32 accumulation is its natural fit.

The difference in cost matters most at the FP64 target. Reaching the accuracy of
native double-precision GEMM (DGEMM) typically takes 14 to 15 Ozaki II passes
with 8-bit moduli, more with the smaller moduli this sample uses, and at that
count the quadratic growth of Ozaki I is no longer practical. In this sample,
FP32 targets need about half as many.

Whether emulation is worthwhile ultimately depends on hardware throughput at
each precision. If low-precision matrix throughput (INT8 or FP8) is
substantially higher than the throughput of the available FP32 or FP64 paths, emulation can
deliver better time to solution at matched accuracy. If not, the native higher
precision path is preferable. As in this post's sample, the baseline for that
comparison is the FP32 GEMM on the vector arithmetic logic units (ALUs).

### Ozaki I

Ozaki I splits each operand's mantissa into a sum of low-precision slices. The
first slice holds the leading bits of each element, the second holds the leading
bits of what remains, and so on, so every slice is a value the matrix
instruction's input type represents exactly. With $S_A$ slices of $A$ and $S_B$
slices of $B$, each operand is the sum of its slices, up to the bits the last
slice leaves out:

$$ A \approx \sum_{p=1}^{S_A} A^{(p)}, \qquad B \approx \sum_{q=1}^{S_B} B^{(q)} $$

Matrix multiplication distributes over these sums, so the product of the two
operands is the sum of all slice-pair products. Each pair product is an ordinary
low-precision GEMM, and the wider accumulator adds the pair products without
losing the bits the slices carried. Ozaki, Ogita, Oishi, and Rump introduced
this formulation[^ozaki]:

$$ AB \approx \sum_{p=1}^{S_A} \sum_{q=1}^{S_B} A^{(p)} B^{(q)} $$

Accuracy improves with the slice count, but the number of inner GEMMs grows
quadratically with it. Multiplying every slice pair, as in the preceding
equation and in this post's sample, costs $S_A \cdot S_B$ GEMMs: 4 for two
slices per operand and 9 for three.

A cheaper set pairs only the slices with $p + q \le S + 1$, which needs
$S(S+1)/2$ products: 3 for two slices, 6 for three, and 55 for ten. That set is
exact only when each product on the last anti-diagonal, $p + q = S + 1$, uses
the full remainder of the other operand, which is wider than a slice. With
slices alone, as in this sample, dropping the remainder terms leaves an
approximation whose error shrinks geometrically with each added slice[^tri]. The
sample can build that form too, as described in [Triangular slice
products](#triangular-slice-products).

```{note}
**Scaling by powers of two.** For FP8 and FP16, the split first scales each
row of $A$ and column of $B$ by a power of two so the largest magnitude lands
near the top of the format's range. FP8 E4M3 (4 exponent bits, 3 mantissa
bits) has little dynamic range below 1.0, so unscaled small values would lose
low slices to underflow. Power-of-two scaling is exactly reversible, so the
reconstruction step divides it out with no rounding.

**FP32 accumulation.** The FP32-output wave matrix multiply-accumulate (WMMA)
instruction accumulates the slice products in FP32, so the summation doesn't
discard the precision recovered by slicing.
```

### Ozaki II

Ozaki II applies diagonal power-of-two scaling to each operand and rounds the
result to integer matrices $\tilde{A}$ and $\tilde{B}$. It then works modulo a
set of pairwise coprime moduli $m_1, \dots, m_r$ whose product is
$M = \prod_{i=1}^{r} m_i$. The sample uses the largest primes below 128,
$\{127, 113, 109, 107, 103, 101, 97, 89\}$, and takes the first $r$ of them.
Every residue then lies in $[0, 126]$ and fits in an INT8. Reducing the scaled
operands modulo each $m_i$ gives one INT8 GEMM per modulus, accumulated exactly
in INT32:

$$ C_i \equiv \tilde{A}_i \tilde{B}_i \pmod{m_i}, \qquad \tilde{A}_i \equiv \tilde{A} \pmod{m_i}, \qquad \tilde{B}_i \equiv \tilde{B} \pmod{m_i} $$

The Chinese Remainder Theorem (CRT) then reassembles the exact integer product
from the residues:

$$ C \equiv \sum_{i=1}^{r} C_i M_i N_i \pmod{M}, \qquad M_i = \frac{M}{m_i}, \qquad N_i \equiv M_i^{-1} \pmod{m_i} $$

Because the scaling is by powers of two, undoing it to return $C$ to floating
point is exact. Each modulus adds exactly one inner GEMM, so the cost grows
linearly with the precision recovered. Ozaki, Uchino, and Imamura proposed this
formulation[^ozaki].

## Matrix cores on GPUs of RDNA architecture

The GPUs of RDNA architecture in this post expose their matrix cores through
WMMA instructions. All 32 lanes of a wave cooperate on one 16×16×16
multiply-accumulate. The [RDNA FP16
GEMM](../rdna-fp16-gemm/README.md#wave-matrix-multiply-accumulate-on-rdna) post
covers how the operands map to registers and how that differs between the RDNA 3
and RDNA 4 architectures. The instructions accept only low-precision inputs
(FP16, BF16, FP8, and INT8), as the [matrix core support
table](https://rocm.docs.amd.com/en/develop/reference/precision-support.html?model=composable-kernel#matrix-core-support)
in the ROCm precision support reference lists for each architecture. The GPUs of
RDNA 3 and RDNA 4 architecture measured here have no native FP32 or FP64 matrix
instruction to compare against. A plain FP32 GEMM runs on the vector ALUs
instead, as the hipBLASLt reference in [Accuracy and cost](#accuracy-and-cost)
does. On GPUs of RDNA architecture, emulation is therefore not about beating a
matrix-core baseline. It is a way to run FP32-accurate work on matrix cores that
have no FP32 instruction.

Two properties of these instructions matter for the rest of the post. First, the
accumulator is wider than the inputs: the FP16, BF16, and FP8 instructions
accumulate in FP32, and the INT8 instruction in INT32. Both schemes depend on
that width to sum their slice or residue products without discarding the
precision the decomposition recovers. Second, the paths built on these
instructions differ in throughput. The results tables include rows with a single
slice per operand, labeled raw FP8 and raw FP16. Those rows run each path with
one slice, so their error is that of the slice type, and their throughput is the
cost of the path by itself on the Radeon RX 9070 XT GPU: one inner GEMM plus the
split and reconstruction passes around it[^testing]. A substrate with fewer
mantissa bits needs more products to reach a target accuracy. The choice between
Ozaki I and Ozaki II on a given GPU therefore comes down to the number of GEMMs
each needs against the measured rate of each GEMM.

## Example code of Ozaki I and II

Both schemes are substrate-agnostic: Matsuoka's analysis of FP8-based
emulation[^matsuoka] compares FP16, FP8, and INT8 as substrates for the same
schemes. What decides the substrate on GPUs of RDNA architecture is which matrix
instruction the generation provides. The sample reaches each instruction through
the LLVM builtin listed here:

| Scheme | Architecture | Substrate | HIP builtin |
| --- | --- | --- | --- |
| Ozaki I | RDNA 4 (`gfx12`) | FP8 E4M3 | `__builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12` |
| Ozaki I | RDNA 4 (`gfx12`) | FP16 | `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12` |
| Ozaki I | RDNA 4 (`gfx12`) | BF16 | `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12` |
| Ozaki I | RDNA 3 (`gfx11`) | FP16 | `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32` |
| Ozaki I | RDNA 3 (`gfx11`) | BF16 | `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32` |
| Ozaki II | RDNA 4 (`gfx12`) | INT8 | `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12` |
| Ozaki II | RDNA 3 (`gfx11`) | INT8 | `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32` |

GPUs of RDNA 4 architecture have an FP8 WMMA instruction, and those of RDNA 3
architecture do not, so on RDNA 3 architecture the same slicing runs on the
16-bit instructions instead. FP16's wider mantissa means it needs fewer slices
than FP8 to reach a given accuracy, which the results in [Accuracy and
cost](#accuracy-and-cost) show directly. BF16 has fewer mantissa bits than FP16
but FP32's exponent range, which changes how it is split (see [BF16
slices](#bf16-slices)). Both 16-bit instructions, and the INT8 instruction that
Ozaki II uses, are present on both generations, so the sample builds them on
both.

Each substrate gets its own set of translation units, with its own element type.
The inner kernel forces that separation, because it sizes its local data share
(LDS) tiles, its 128-bit copies, and its row padding from the element width: the
FP8 slices and the INT8 residues are one byte, the FP16 and BF16 slices two.
[build.sh](src/build.sh) compiles the kernel source once for each substrate and
links them into one binary.

Despite decomposing differently, both schemes have the same three-phase shape:
split the operands, compose the product from inner GEMMs, and reconstruct the
result. Only the first and last phase differ between them. The following diagram
shows the buffers each scheme writes between its kernels, with their element
types and sizes. $S$ is the number of mantissa slices per operand in Ozaki I,
and $r$ the number of CRT moduli in Ozaki II:

![Data-flow diagram of Ozaki I and Ozaki II. S is the number of mantissa slices per operand and r the number of CRT moduli. Ozaki I splits A and B into S slice planes and accumulates the slice-pair GEMMs in FP32 into C. Ozaki II reduces the scaled integer operands to r INT8 residue planes, runs one INT8 GEMM per modulus into INT32 product planes, and recombines them with Garner's algorithm.](images/ozaki-gemm-data-flow.png)

The sample's sources, all under `src/`:

- Inner GEMM and both compositions: [kernel.hip](src/kernel.hip), with the
  tile shapes in [configs.hpp](src/configs.hpp) and shared definitions in
  [gemm_common.hpp](src/gemm_common.hpp).
- Substrates: one policy header per input type,
  [substrate_fp8.hpp](src/substrate_fp8.hpp),
  [substrate_fp16.hpp](src/substrate_fp16.hpp),
  [substrate_bf16.hpp](src/substrate_bf16.hpp), and
  [substrate_int8.hpp](src/substrate_int8.hpp), each giving the inner GEMM
  its fragment layout, loads, store, and WMMA builtin.
  [wmma_16bit.hpp](src/wmma_16bit.hpp) holds the layout FP16 and BF16 share.
- Ozaki I split and reconstruct: [split_fp8_fp16.hip](src/split_fp8_fp16.hip)
  and [split_bf16.hip](src/split_bf16.hip), plus the fused BF16 kernel in
  [fused_bf16.hip](src/fused_bf16.hip).
- Ozaki II split and reconstruct: [garner.hip](src/garner.hip).
- Driver, build, and tuning: [main.hip](src/main.hip),
  [build.sh](src/build.sh), [run.sh](src/run.sh), and the tuner under
  [tune/](src/tune/).

The middle phase is the core of both schemes. In both cases it is the
matrix-core kernel from the [RDNA FP8 GEMM](../rdna-fp8-gemm/README.md) post,
reused almost unchanged. Ozaki II retypes it to INT8, and Ozaki I gives it an
accumulate flag so the first product writes $C$ and the rest add into it. All
the new code lives in the phases around it, which the sample keeps as separate
passes over global memory so each step of the numerics can be checked on its
own. For BF16 the sample also fuses all three phases into one kernel (see
[A fused BF16 kernel](#a-fused-bf16-kernel)).

Because the sample reuses the inner GEMM verbatim, everything the earlier posts
established carries over: the TN layout (A row-major, B column-major) with
K-contiguous operands, buffer resource descriptors for bounded loads, the LDS
pad, the block swizzle for L2 reuse, and the interleaved prefetch fold. Those
posts derive these choices, so this post doesn't repeat them.

The sections that follow cover that one kernel change, then the split kernel for
Ozaki I, the BF16 slices and the fused BF16 kernel, then the modular path and
CRT reconstruction for Ozaki II.

### The one-line kernel change

The inner kernel differs from the FP8 GEMM post's version in one place, apart
from its type parameters. The store either writes or accumulates, chosen by a
template flag so there is no runtime branch. `Output` is `float` for the
floating-point substrates and `int` for INT8:

```cpp
template<bool Accumulate>
__device__ static void store_c(
    const Accumulator& acc, Output* C, int tile_row, int tile_col, int M, int N, int lane)
{
    // ... address computation unchanged from the FP8 GEMM post ...
    Output* out = &C[row * N + col];
    *out        = Accumulate ? *out + acc[i] : acc[i];
}
```

The composition drives it from the host: the first slice pair writes, the rest
accumulate. `uses_slice_pair` admits every pair by default, and only the leading
ones in the triangular build (see
[Triangular slice products](#triangular-slice-products)). `run_plane` launches
the inner kernel with the large or the small output tile, whichever suits the
problem size (see [Tuning the sample](#tuning-the-sample)):

```cpp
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
reconstruct(C, scale_a, scale_b, M, N); // FP8 and FP16 only
```

### The split kernel

For FP8 and FP16, the split kernel holds all of the new arithmetic: the inner
GEMM is reused as it is, and the reconstruction only divides out the
power-of-two scales. Each block owns one row. Its threads first reduce the row
to its largest magnitude to fix the scale, then walk the row writing one slice
at a time, carrying the residual forward:

```cpp
float residual = row_in[k] * scale;                 // scaled into the substrate's range
residual       = fminf(fmaxf(residual, -substrate_max), substrate_max);

for(int s = 0; s < slices; ++s)
{
    const substrate plane = to_substrate(residual);           // round to the substrate
    planes[s * plane_stride + static_cast<size_t>(row) * K + k] = plane; // store this slice
    residual -= from_substrate(plane);                        // carry the remainder on
}
```

`to_substrate` and `from_substrate` are the substrate's round and read-back. The
residual after each slice is exactly the rounding error the previous slice left,
which is what the next slice represents. The scale is stored as its base-2
exponent so reconstruction can undo it with `ldexpf` and no rounding.

### BF16 slices

A BF16 value is the upper half of an FP32 encoding: the same sign, the same
8-bit exponent, and the top 8 bits of the significand. That makes BF16 a
different kind of substrate from FP8 and FP16, in three ways.

- **No scaling.** BF16 covers FP32's exponent range, so the split needs no
  per-row power-of-two scale and the result needs no reconstruction pass. Every
  element keeps its own exponent, however far it sits below the largest value in
  its row, where an FP8 or FP16 slice of it could fall below the format's range.
  The driver's uniform inputs do not exercise that case.
- **Split by truncation.** Masking off the lower 16 bits of an FP32 value
  truncates it to BF16, and subtracting the truncated value leaves an exact
  remainder. The split is a few integer operations per slice, with no rounding
  or conversion
  ([substrate_bf16.hpp](src/substrate_bf16.hpp)):

  ```cpp
  for(int s = 0; s < slices; ++s)
  {
      const unsigned bits = __float_as_uint(value) & 0xFFFF0000u; // truncate to BF16
      parts[s]            = static_cast<substrate>(bits >> 16);   // keep the upper half
      value -= __uint_as_float(bits);                              // exact remainder
  }
  ```

- **Three slices cover FP32.** Three BF16 slices carry 3 × 8 = 24 significand
  bits, all of FP32's, so they represent a normal FP32 operand exactly. With
  every pair, $S = 3 \times 3$ is nine products, known as BF16x9. With the
  triangular set it is six, BF16x6. The products themselves are exact in FP32,
  so the error that remains comes from the FP32 accumulation.

The cost is the element size. A BF16 slice is two bytes against FP8's one, and
in the tuner's single-GEMM timing on the RX 9070 XT GPU a BF16 GEMM runs at
about two thirds of the FP8 rate at $8192^3$. BF16x9 therefore runs nine GEMMs
at the slower 16-bit rate, plus a split pass over both operands. The [fused
kernel](#a-fused-bf16-kernel) removes the split pass and the traffic between the
GEMMs.

### A fused BF16 kernel

The BF16 split needs nothing from the rest of the row, so a block can split its
own tiles as it loads them. The sample does that in
[fused_bf16.hip](src/fused_bf16.hip), which runs BF16x9, or BF16x6 in the
triangular build, as one kernel. Each block loads FP32 tiles of $A$ and $B$ into
registers, splits every value into three BF16 parts as it writes them to LDS,
and multiplies the slice pairs from there. The FP32 operands are read once,
there is no split pass and no plane workspace, and one launch computes the whole
product. The following code shows one 16-wide K step, simplified from the
kernel, in which the loops are unrolled at compile time:

```cpp
// The B fragments of all three planes are loaded first.
for(int p = 0; p < 3; ++p)
{
    load_a(a, planes_a[p]);
    for(int q = 0; q < 3; ++q)
    {
        if(uses_slice_pair(p, q, 3, 3))
        {
            mma(p == 0 && q == 0 ? lead : rest, a, b[q]);
        }
    }
}
// After the last K step, C = lead + rest.
```

The two accumulators are there for accuracy. The first version summed all nine
products into one accumulator per output tile, and on the RX 9070 XT GPU its
mean error at $1024^3$ was 1.4e-6, against 2.7e-8 for the same nine products as
separate GEMMs. The other products are smaller than $A_0 B_0$ by a factor of
$2^7$ or more, and summing them into the accumulator that holds the large $A_0
B_0$ sum cost that accuracy. Keeping $A_0 B_0$ in one accumulator and every
other product in a second restores the separate-GEMM error at a small cost in
throughput.

The fused kernel has its own tiles, since it keeps three BF16 planes of both
operands in LDS, and `tune.py --substrate bf16-fused` sweeps them. On the RX
9070 XT GPU the best pair is 256×128 for large problems and 128×128 for small
ones, both with K=16 on a 4×4 wave grid. Every tile near the top of the sweep
ran 16 waves per block. Against the first tiles, 128×128 with K=32 on a 2×4 grid
and 64×64, the geometric mean of the tuner's throughput measurements over the three problem
sizes rose from 12.8 to 14.5 TFLOPS[^testing]. On the W7800 GPU the sweep's
winner was 128×128 with K=16 on a 4×4 grid, about 2% ahead of the first tiles,
which the sample keeps there. The large tile for GPUs of RDNA 4 architecture
spills registers on the W7800 GPU.

### Ozaki II and the Chinese Remainder Theorem

Ozaki I pays $S_A \cdot S_B$ inner GEMMs, quadratic in the slice count, because
every slice of $A$ must meet every slice of $B$. Ozaki II removes the quadratic
factor. Instead of splitting the mantissa, it scales each operand to integers
and works modulo a set of pairwise-coprime moduli $m_1, \dots, m_r$. One modular
GEMM per modulus gives the product's residue modulo $m_i$. The CRT, through
Garner's algorithm, then reassembles the exact integer product from those
residues. The cost is $r$ GEMMs for $r$ moduli, *linear* in the precision
recovered.

Because modular reduction is integer arithmetic, Ozaki II's natural substrate is
the INT8 matrix instruction (`v_wmma_i32_16x16x16_iu8`), which accumulates in
INT32. Each operand element, scaled to an integer, is reduced modulo each $m_i$
(chosen below 128 so the residues fit an INT8). The INT8 GEMM then computes the
residue of the product exactly, since INT32 holds the full sum without rounding
for $K$ up to about 135,000 ($K \cdot 126^2 < 2^{31}$). Garner reconstruction (a
short mixed-radix loop per output element, using inverses precomputed on the
host) recovers the integer, and the same power-of-two rescale returns FP32. The
number of moduli $r$ sets how many integer bits the reconstruction covers. More
moduli mean a larger product $M = \prod_{i=1}^{r} m_i$ and more accuracy, until
$M$ exceeds twice the largest integer product, after which extra moduli add
nothing. Ozaki I slices reach the same kind of limit once they hold all 24 bits
of the FP32 input.

Using INT8 here has a side benefit: it implements the *original* Ozaki
II[^ozaki] directly, sidestepping the FP8 quantization that Ozaki II needs on an
FP8 substrate[^matsuoka]. The trade is that it rides the INT8 pipe, not the FP8
one, and in this sample the FP8 path ran slightly faster per GEMM on the RX 9070
XT GPU.

Where Ozaki I controls accuracy through the slice count, Ozaki II controls it
through the number of moduli, and the exchange rate is favorable at the
high-precision end. In the Ozaki II paper's experiments, reaching DGEMM-level
(FP64) accuracy on matrices with a representative dynamic range takes about 14
to 15 moduli, that is 14 to 15 INT8 GEMMs[^ozaki]. Ozaki I reaches the same
accuracy with fewer planes per operand, about a dozen FP8 slices against 14 to
15 residue planes, and it needs less memory overall. Its slices take $S$ bytes
per input element for FP8, or $2S$ for the 16-bit types, and its inner GEMMs
accumulate straight into $C$. Ozaki II stores $r$ residue bytes per input
element and, until the Garner pass, $r$ INT32 product planes, which is $4r$
bytes per output element. On a Radeon GPU with 16 to 48 GB of memory, Ozaki II
therefore reaches the memory limit at a smaller matrix size than Ozaki I, or
needs to split the product into passes over a bounded workspace, as hipBLASLt
does. Ozaki I pays in GEMMs instead: every slice of $A$ meets every slice of
$B$, so its GEMM count grows quadratically with the number of slices, while the
cost of Ozaki II grows linearly with the number of moduli. For the FP32 target
in this post the gap is smaller, because only a few moduli or slices are needed,
but it widens as the accuracy target approaches FP64.

The standalone Ozaki II path ([garner.hip](src/garner.hip)) follows the same
split/compose/reconstruct shape as Ozaki I, but the split and reconstruct are
integer-modular rather than mantissa-slicing:

1. **Scale to integers** ([garner.hip](src/garner.hip)).
   One block per row of $A$ (and column of $B$) scales the row by a power of two
   so its largest magnitude lands slightly below $2^{b}$, where $b$ is the
   integer bit budget (`int_bits` in the code), then rounds to the nearest
   integer. The scale exponent is stored per row for the final divide. With that
   bound, every rounded integer has at most $b$ significant bits, which keeps
   the integer product below $M/2$, where $M = \prod_{i=1}^{r} m_i$ is the
   product of the moduli (the driver sizes $b$ from $M$ and $K$ so the product
   stays below $M/2$).
2. **Reduce modulo each modulus** ([garner.hip](src/garner.hip)).
   Each scaled integer is reduced modulo each of the $r$ moduli, producing $r$
   INT8 residue planes per operand. The moduli are chosen below 128 so each
   residue fits the INT8 the matrix core consumes.
3. **Modular GEMMs** ([kernel.hip](src/kernel.hip)).
   Run one INT8 modular GEMM per modulus, giving $r$ INT32 residue products.
   This is the same matrix-core kernel the FP8 path uses, retyped to INT8 input
   and INT32 accumulation. INT32 holds the full dot-product sum without rounding,
   so each residue product is exact.
4. **CRT reconstruction** ([garner.hip](src/garner.hip)).
   Garner's algorithm (a short mixed-radix loop per output element, using
   modular inverses precomputed on the host) recombines the $r$ residues of each
   output into the exact signed integer, and the same power-of-two divide
   returns it to FP32.

Only the integer scaling and the reconstruction are new. The modular GEMM in the
middle is the same kernel retyped, exactly as Ozaki I reuses it for the slice
products.

## Accuracy and cost

The driver ([main.hip](src/main.hip)) fills $A$ and $B$ with random FP32 values
uniform in $[-1, 1)$, computes $\hat{C} = A B^{\mathsf{T}}$ in FP64 on the host
as ground truth, and reports each configuration's error against it. The error of
element $(i, j)$ is the absolute difference normalized by the largest-magnitude entry of
the reference:

$$ e_{ij} = \frac{|C_{ij} - \hat{C}_{ij}|}{\max_{k,l} |\hat{C}_{kl}|} $$

Normalizing by one global value rather than by each $\hat{C}_{ij}$ keeps entries
of the product that happen to be near zero from dominating the measure. The
driver prints the maximum and the mean of $e_{ij}$ over all $M \times N$
elements, and the tables report the mean. It sweeps Ozaki I over $S = 1 \times
1$, $2 \times 2$, and $3 \times 3$ slices of each substrate (FP16 stops at $2
\times 2$, as explained in [AMD Radeon PRO W7800 GPU with RDNA 3
architecture](#amd-radeon-pro-w7800-gpu-with-rdna-3-architecture)), runs the
fused BF16 kernel, and sweeps Ozaki II over $r = 5$ to $8$ moduli. It also runs
hipBLASLt in FP32 as the reference for both throughput and error. The following
tables show the FP8 sweep on the GPU of RDNA 4 architecture, the FP16 sweep and
BF16 at three slices on both GPUs, and Ozaki II. Build and run:

```bash
cd src
# Pass your GPU's architecture: gfx1201 or gfx1100
bash build.sh gfx1201
./gemm_ozaki
# The triangular products, with the same architecture:
EXTRA_CXXFLAGS=-DOZAKI_TRIANGULAR bash build.sh gfx1201
./gemm_ozaki
```

Throughput is measured at $1024^3$, $2048^3$, and $8192^3$. Error is measured at
$1024^3$ and $2048^3$, where the host FP64 reference is affordable, and the
tables report the $1024^3$ figure. Rows marked triangular, and the BF16x6 rows,
skip the smallest slice products, as described in
[Triangular slice products](#triangular-slice-products).

The following figure compares the throughput of the configurations closest to
FP32 accuracy on both GPUs at each size. Each GPU's section adds a figure of
throughput against error, and the tables list every configuration.

![Two line charts of TFLOPS against matrix size, one per GPU. On the RX 9070 XT GPU the emulated paths pass the hipBLASLt FP32 line only at 8192 cubed, while fused BF16x6 stays flat near 19 TFLOPS. On the W7800 GPU every emulated path is above the hipBLASLt FP32 line at 1024 cubed, and FP16 with two slices at every size.](images/ozaki-gemm-throughput-by-size.png)

### Sources of error

Native FP32 and the two schemes round in different places, which explains the
error each one reaches:

- **Native FP32 (hipBLASLt).** The inputs enter unchanged, each with a 24-bit
  significand and its own exponent. The only error is FP32 rounding in the
  multiply-adds along the $K$-length sum. On both GPUs that gives a mean error
  of 8.1e-8 at $1024^3$.
- **Ozaki I.** Each slice GEMM accumulates in FP32 on the matrix cores, so it
  carries the same rounding as native FP32. Adding the slice-pair products into
  $C$ rounds again. A split into too few narrow slices also truncates the
  operands: two or three FP8 slices hold far fewer than 24 bits, and that
  truncation dominates FP8's error. An FP16 slice product has up to 22
  significant bits, which leaves only two bits of headroom in an FP32 sum, so
  for FP16 the accumulation sets the limit. Three BF16 slices hold all 24 bits,
  so BF16x9 loses nothing in the split, and its error comes from the FP32 sums
  alone.
- **Ozaki II.** The INT8 GEMMs and the Garner reconstruction are exact integer
  arithmetic, so the sum adds no error. All of the error comes from rounding
  each input to an integer, with one power-of-two scale per row of $A$ and
  column of $B$. The product of the moduli, together with $K$, sets the integer
  width: at $1024^3$ it is 10, 13, 17, and 20 bits for $r = 5$ to $8$, against
  24 bits per element in FP32. Each added modulus adds three or four bits and
  divides the error by 8 to 16.

On the W7800 GPU no configuration in the sample is more accurate than native
FP32. The closest are BF16x9 at 1.0e-7, and fused BF16x6 and Ozaki II $r = 8$ at
1.1e-7, all slightly above its 8.1e-8. On the RX 9070 XT GPU, BF16x9 and BF16x6
reach 2.7e-8 and 2.8e-8, below the native error, while FP16 $S = 2 \times 2$ and
Ozaki II $r = 8$ stay above it at 1.2e-7 and 1.1e-7. The sample runs the same
FP16 and BF16 code on both GPUs, and the configurations whose error comes from
the FP32 accumulation inside the FP16 and BF16 matrix instructions are the ones
that differ between them. The fused BF16 kernel shows the same difference, and
it shares only the WMMA instruction with the separate-GEMM path. A possible
cause is the instruction itself: the RDNA 3 and RDNA 4 WMMA instructions both take
FP16 or BF16 inputs and produce FP32, but the ISA does not specify how the
sixteen products of one 16×16×16 step are summed, so the two generations may
round differently. This post does not investigate further. Ozaki II could pass
native FP32 on both GPUs, because its sum is exact and more moduli give more
integer bits. The sample stops at eight moduli and 20 integer bits (`max_moduli`
in [configs.hpp](src/configs.hpp) and `crt_int_bits` in
[kernel.hip](src/kernel.hip)).

To keep the code simple, the sample leaves out three refinements that would
improve accuracy without adding moduli or slices:

- **Blocking the $K$ reduction in Ozaki II.** Splitting the sum into blocks,
  each reconstructed on its own and accumulated in FP64, shortens the sum that
  the integer width must leave room for, so each element can carry more integer
  bits.
- **Larger moduli in Ozaki II.** The sample already drives the INT8 instruction
  unsigned, so moduli up to 255 would carry about one more bit each. The exact
  INT32 sum would then hold $K$ up to about 33,000 instead of 135,000.
- **FP64 accumulation in Ozaki I.** For FP16 and BF16, where the FP32 sums set
  the error, accumulating the slice-pair products into $C$ in FP64 removes the
  second rounding. Blocking $K$ with FP64 partial sums shortens the FP32
  accumulation inside each GEMM, which is the limit that caps FP16 at two
  slices.

FP8's error comes from the slice truncation, which only more slices fix.

### AMD Radeon RX 9070 XT GPU with RDNA 4 architecture

Measured on an AMD Radeon RX 9070 XT GPU (`gfx1201`) with ROCm platform
10.2.0[^testing],
including Ozaki II with $r = 8$ and the error of the hipBLASLt reference. The
following figure plots throughput against mean error for every configuration
of the table at $1024^3$ and $2048^3$, the two sizes where the driver checks
the error. The left column holds Ozaki I on FP8 and FP16 slices, the right
column the BF16 slices next to Ozaki II, on the same axes. The horizontal line
is the hipBLASLt throughput, and the dashed vertical line its error:

![Four scatter plots of TFLOPS against mean relative error on the RX 9070 XT GPU at 1024 cubed and 2048 cubed: FP8 and FP16 slices on the left, BF16 slices and Ozaki II on the right. Filled circles are every slice pair, hollow circles the triangular set, squares the fused kernel. Each added slice or modulus lowers the error and the throughput.](images/ozaki-gemm-accuracy-throughput-rx-9070-xt.png)

The table lists every configuration, with throughput at all three sizes:

| Scheme | Inner<br>GEMMs | TFLOPS<br>$1024^3$ | TFLOPS<br>$2048^3$ | TFLOPS<br>$8192^3$ | Mean rel.<br>error[^error] |
| --- | :---: | :---: | :---: | :---: | :---: |
| hipBLASLt FP32 (reference) | n/a | 16.2 | 24.8 | 24.4 | 8.1e-8 |
| Ozaki I FP8 $S = 1 \times 1$ (raw FP8) | 1 | 27.0 | 84.5 | 152.1 | 5.4e-3 |
| Ozaki I FP8 $S = 2 \times 2$ | 4 | 14.9 | 31.6 | 44.7 | 1.3e-4 |
| Ozaki I FP8 $S = 2 \times 2$, triangular | 3 | 17.2 | 39.3 | 58.0 | 1.6e-4 |
| Ozaki I FP8 $S = 3 \times 3$ | 9 | 8.7 | 15.5 | 20.7 | 3.0e-6 |
| Ozaki I FP8 $S = 3 \times 3$, triangular | 6 | 11.4 | 21.2 | 30.2 | 4.3e-6 |
| Ozaki I FP16 $S = 1 \times 1$ (raw FP16) | 1 | 25.4 | 61.7 | 89.8 | 4.2e-5 |
| Ozaki I FP16 $S = 2 \times 2$ | 4 | 12.1 | 18.3 | 24.4 | 1.2e-7 |
| Ozaki I FP16 $S = 2 \times 2$, triangular | 3 | 14.5 | 23.2 | 31.9 | 1.2e-7 |
| Ozaki I BF16x9, separate GEMMs | 9 | 6.8 | 9.0 | 11.3 | 2.7e-8 |
| Ozaki I BF16x6 (triangular), separate GEMMs | 6 | 9.8 | 12.8 | 16.8 | 2.8e-8 |
| Ozaki I BF16x9, fused kernel | 9 | 13.6 | 14.8 | 14.8 | 2.7e-8 |
| Ozaki I BF16x6 (triangular), fused kernel | 6 | 18.3 | 19.3 | 19.4 | 2.8e-8 |
| Ozaki II $r = 5$ | 5 | 9.8 | 17.7 | 33.9 | 1.1e-4 |
| Ozaki II $r = 6$ | 6 | 8.1 | 14.3 | 27.9 | 1.4e-5 |
| Ozaki II $r = 7$ | 7 | 6.9 | 11.7 | 23.6 | 8.7e-7 |
| Ozaki II $r = 8$ | 8 | 5.9 | 10.0 | 20.4 | 1.1e-7 |

Key takeaways on the RX 9070 XT GPU:

- **FP8 and INT8 close most of the accuracy gap but rarely outrun native
  FP32.** Raw FP8 starts at 5.4e-3 error, and both FP8 Ozaki I and INT8 Ozaki II
  bring it below 1e-5. Ozaki II needs fewer GEMMs than the full $S \times S$ FP8
  set and is faster at $8192^3$. At the smaller sizes FP8 wins, because Ozaki
  II's residue and Garner passes weigh more on a small problem. Of the 8-bit
  configurations near 1e-6, only triangular FP8 $S = 3 \times 3$ beats the FP32
  reference, and only at $8192^3$.
- **FP16 slices are the fastest high-accuracy path at large sizes.** Two FP16
  slices reach 1.2e-7 in three or four GEMMs, run faster than both 8-bit paths
  at every size, and in the triangular form pass the FP32 reference by 1.3 times
  at $8192^3$.
- **Three BF16 slices beat native FP32 accuracy, and the fused kernel passes the
  reference at $1024^3$.** BF16x9 and BF16x6 reach 2.7e-8, a third of the native
  FP32 error. As separate GEMMs they are the slowest rows in the table. The fused
  BF16x6 kernel doubles their throughput at $1024^3$, enough to pass the
  reference, then flattens near 19 TFLOPS at the larger sizes.

### AMD Radeon PRO W7800 GPU with RDNA 3 architecture

Measured on an AMD Radeon PRO W7800 GPU (`gfx1100`) with ROCm platform
10.2.0[^testing], including Ozaki II with $r = 8$ and the error of the hipBLASLt
reference. Ozaki I runs on FP16 and BF16 slices here, and Ozaki II on the same
INT8 residues as on the GPU of RDNA 4 architecture. The following figure plots
throughput against mean error for every configuration of the table at $1024^3$
and $2048^3$. The left column holds Ozaki I on FP16 slices, the right column the
BF16 slices next to Ozaki II, on the same axes. The horizontal line is the
hipBLASLt throughput, and the dashed vertical line its error:

![Four scatter plots of TFLOPS against mean relative error on the PRO W7800 GPU at 1024 cubed and 2048 cubed: FP16 slices on the left, BF16 slices and Ozaki II on the right, with the same markers as the RX 9070 XT GPU figure. Every configuration is above the hipBLASLt throughput at 1024 cubed, and every one sits right of its error.](images/ozaki-gemm-accuracy-throughput-w7800.png)

The table lists every configuration, with throughput at all three sizes:

| Scheme | Inner<br>GEMMs | TFLOPS<br>$1024^3$ | TFLOPS<br>$2048^3$ | TFLOPS<br>$8192^3$ | Mean rel.<br>error[^error] |
| --- | :---: | :---: | :---: | :---: | :---: |
| hipBLASLt FP32 (reference) | n/a | 2.5 | 7.8 | 6.8 | 8.1e-8 |
| Ozaki I FP16 $S = 1 \times 1$ (raw FP16) | 1 | 23.6 | 43.2 | 52.0 | 4.2e-5 |
| Ozaki I FP16 $S = 2 \times 2$ | 4 | 7.4 | 10.9 | 13.6 | 5.1e-7 |
| Ozaki I FP16 $S = 2 \times 2$, triangular | 3 | 9.4 | 13.7 | 17.7 | 5.1e-7 |
| Ozaki I BF16x9, separate GEMMs | 9 | 3.6 | 5.1 | 6.2 | 1.0e-7 |
| Ozaki I BF16x6 (triangular), separate GEMMs | 6 | 5.1 | 7.4 | 9.1 | 1.0e-7 |
| Ozaki I BF16x9, fused kernel | 9 | 7.1 | 7.3 | 7.8 | 1.1e-7 |
| Ozaki I BF16x6 (triangular), fused kernel | 6 | 9.6 | 10.1 | 10.7 | 1.1e-7 |
| Ozaki II $r = 5$ | 5 | 6.0 | 8.2 | 13.0 | 1.1e-4 |
| Ozaki II $r = 6$ | 6 | 4.9 | 6.7 | 10.8 | 1.4e-5 |
| Ozaki II $r = 7$ | 7 | 4.1 | 5.6 | 9.1 | 8.7e-7 |
| Ozaki II $r = 8$ | 8 | 3.5 | 4.8 | 7.9 | 1.1e-7 |

Key takeaways on the PRO W7800 GPU:

- **Ozaki II errors match the GPU of RDNA 4 architecture.** Ozaki II is exact integer arithmetic once
  the operands are scaled to integers, so the GPU generation changes throughput,
  not accuracy.
- **FP16 stops at two slices and beats Ozaki II $r = 7$ at every size.** Two
  FP16 slices reach 5.1e-7 in four GEMMs, faster and more accurate than $r = 7$
  throughout. A third slice did not reduce the error. The likely cause is FP32
  accumulation: a 22-bit FP16 product leaves two bits of headroom in an FP32
  sum, while a 16-bit BF16 product leaves eight, and BF16x9 reaches 1.0e-7 with
  the same accumulation.
- **Fused BF16x6 is the fastest accurate configuration at $1024^3$ and beats
  Ozaki II $r = 8$ at the same error.** Fusing doubles BF16 throughput at
  $1024^3$, just ahead of triangular FP16 there, and runs faster than $r = 8$ at
  every size, at an error about a third above native FP32.
- **At $2048^3$ the error roughly doubles below 1e-6.** Ozaki I accumulates
  more FP32 rounding over the longer reduction, and Ozaki II narrows its integer
  width by one bit to stay within the modulus product. The native reference
  grows less, from 8.1e-8 to 1.1e-7.
- **The FP32 reference runs well below peak on this GPU.** Native FP32 runs on
  the vector ALUs at 6.8 TFLOPS at $8192^3$, about 15% of the theoretical FP32
  peak against about half on the RX 9070 XT GPU. The companion post on hipBLASLt
  emulation saw the same lower share of peak on the W7800 GPU for certain shapes and
  layouts, so part of the speedup over the reference reflects that baseline.

The results at $1024^3$ and $2048^3$ depended on tuning the kernels for small
problems, which the next section describes.

## Tuning the sample

The kernels from the earlier posts were tuned for one large square GEMM, and the
first version of this sample reused the FP8 post's 256×256 output tile for every
substrate and problem size. That left most of the GPU idle on a $1024^3$
problem, spilled registers on the GPU of RDNA 3 architecture, and at the smallest
size spent more time allocating buffers than multiplying. Four changes, each
found by measurement, lead to the results in [Accuracy and
cost](#accuracy-and-cost):

1. A second, smaller tile. A 256×256 tile gives a $1024^3$ problem 16 blocks
   for the W7800 GPU's 70 compute units, so each substrate now has a large and a
   small tile, and the driver picks, per problem size, the one that keeps more
   block slots busy ([configs.hpp](src/configs.hpp)).
2. A tile that does not spill on the GPU of RDNA 3 architecture. The compiler's resource report
   (`-Rpass-analysis=kernel-resource-usage`) showed the 256×256 FP16 tile,
   tuned for FP8 on the GPU of RDNA 4 architecture, spilling registers to scratch memory on the
   W7800 GPU.
   The sample uses a tile that fits the register budget instead.
3. A sweep of tile shapes. The tuning script [tune.py](src/tune/tune.py) times
   every legal tile shape for a substrate, a few hundred of them, and ranks
   tile pairs under the driver's selection rule. The pairs in `configs.hpp`
   come from that sweep. Most 8-bit tiles use a K depth of 128, twice the
   earlier posts' 64, because one-byte elements leave LDS room for the deeper
   slice.
4. Scratch buffers kept across calls. The first version allocated and freed
   every slice and residue buffer on each call, which at $1024^3$ cost more
   than the GEMMs themselves. The sample now allocates them once per problem
   size and uploads the Ozaki II moduli and Garner inverses once.

None of them changes the numerics. The rest of this section covers the
[triangular slice products](#triangular-slice-products), a build option that
skips the smallest slice products to cut the GEMM count, and
[running the tuner](#running-the-tuner) on another GPU.

### Triangular slice products

The sample multiplies every slice pair by default. Building with
`EXTRA_CXXFLAGS=-DOZAKI_TRIANGULAR` switches Ozaki I, the separate GEMMs and the
fused BF16 kernel alike, to the triangular form, which skips the pairs with
$p + q > S + 1$[^tri]. Each slice sits a fixed number of bits below the one
before it, so for FP8 and FP16 the skipped products lie at about the level the
$S$-slice split already truncates, and for three BF16 slices below FP32
resolution[^testing]:

| GPU, configuration | Inner<br>GEMMs | TFLOPS<br>$1024^3$ | TFLOPS<br>$2048^3$ | TFLOPS<br>$8192^3$ | Mean rel.<br>error[^error] |
| --- | :---: | :---: | :---: | :---: | :---: |
| PRO W7800, Ozaki I FP16 $S = 2 \times 2$ | 4 → 3 | 7.4 → 9.4 | 10.9 → 13.7 | 13.6 → 17.7 | 5.1e-7 → 5.1e-7 |
| PRO W7800, Ozaki I BF16 $S = 3 \times 3$ | 9 → 6 | 3.6 → 5.1 | 5.1 → 7.4 | 6.2 → 9.1 | 1.0e-7 → 1.0e-7 |
| PRO W7800, Ozaki I BF16 fused kernel | 9 → 6 | 7.1 → 9.6 | 7.3 → 10.1 | 7.8 → 10.7 | 1.1e-7 → 1.1e-7 |
| RX 9070 XT, Ozaki I FP16 $S = 2 \times 2$ | 4 → 3 | 12.1 → 14.5 | 18.3 → 23.2 | 24.4 → 31.9 | 1.2e-7 → 1.2e-7 |
| RX 9070 XT, Ozaki I FP8 $S = 2 \times 2$ | 4 → 3 | 14.9 → 17.2 | 31.6 → 39.3 | 44.7 → 58.0 | 1.3e-4 → 1.6e-4 |
| RX 9070 XT, Ozaki I FP8 $S = 3 \times 3$ | 9 → 6 | 8.7 → 11.4 | 15.5 → 21.2 | 20.7 → 30.2 | 3.0e-6 → 4.3e-6 |
| RX 9070 XT, Ozaki I BF16 $S = 2 \times 2$ | 4 → 3 | 14.3 → 18.0 | 19.2 → 24.6 | 25.2 → 33.2 | 2.5e-6 → 3.7e-6 |
| RX 9070 XT, Ozaki I BF16 $S = 3 \times 3$ | 9 → 6 | 6.8 → 9.8 | 9.0 → 12.8 | 11.3 → 16.8 | 2.7e-8 → 2.8e-8 |
| RX 9070 XT, Ozaki I BF16 fused kernel | 9 → 6 | 13.6 → 18.3 | 14.8 → 19.3 | 14.8 → 19.4 | 2.7e-8 → 2.8e-8 |

How much the skipped products matter depends on how many bits a slice carries.
On both GPUs the one product skipped at FP16 $S = 2 \times 2$ leaves the error
unchanged, and throughput rises by 20% to 31%. FP8 slices carry about four bits
each, so on the RX 9070 XT GPU the skipped products still count: the error rises
by about a quarter at $S = 2 \times 2$ and two fifths at $S = 3 \times 3$, for
15% to 46% more throughput.

BF16 with three slices is the case where the triangular form costs nothing. Each
BF16 slice is smaller than the one before by a factor of $2^7$ or more, so every
skipped product is below $2^{-21} |a| |b|$, within a few units in the last place
of an FP32 result. On both GPUs BF16x6 returns the error of BF16x9 for two
thirds of the GEMMs, and in the fused kernel it adds 30% to 38% throughput at
every size. With two BF16 slices, as with FP8, the skipped product still carries
information and the error rises by half. The results tables earlier in this post
include the triangular form as separate rows.

### Running the tuner

To tune for another GPU, you need a ROCm platform installation with `amdclang++`
and `rocminfo`, and a GPU that nothing else is using. Other processes, and
clocks still ramping up from idle, distort the timings: the script warms the GPU
up first, re-times its first candidate at the end, and warns when the two differ
by more than 10%.

Each run tunes one substrate. To tune everything the sample builds, run:

```bash
cd src/tune
python3 tune.py --substrate fp8          # Ozaki I inner GEMM, RDNA 4 GPUs only
python3 tune.py --substrate fp16         # Ozaki I inner GEMM
python3 tune.py --substrate bf16         # Ozaki I inner GEMM
python3 tune.py --substrate int8         # Ozaki II inner GEMM
python3 tune.py --substrate bf16-fused   # fused BF16 kernel, every slice pair
EXTRA_CXXFLAGS=-DOZAKI_TRIANGULAR python3 tune.py --substrate bf16-fused \
    --build-dir build_tri                # fused BF16 kernel, triangular set
```

The triangular build only changes the fused kernel, because the other runs time
a single inner GEMM. Its own build folder keeps the two fused results apart.
Other options shorten or reuse a run:

```bash
python3 tune.py --substrate int8 --presets-only   # only the current and earlier-post tiles
python3 tune.py --substrate int8 --compile-only --arch gfx1100   # resource report only, no GPU needed
python3 tune.py --substrate int8 --analyze build/results_int8_gfx1100.csv   # re-rank a CSV
```

The script compiles each candidate's kernel first and skips those that spill
registers, then builds and times the rest one at a time at $1024^3$, $2048^3$
and $8192^3$ (`--shapes` sets others). It also recomputes 256 randomly chosen
output elements on the host in FP64, each as a dot product of a row of $A$ and a
row of $B$, because a tile shape that compiles can still produce wrong values,
and a broken kernel is often a fast one. Without the check, the ranking could
name a tile that computes incorrect results. It prints, in order:

1. The number of candidates, how many spill and are skipped, and the drift
   check.
2. For each problem size, the ten fastest tiles with their TFLOPS (TOPS for
   INT8), time, LDS, vector registers (VGPRs), spilled bytes, occupancy, and
   correctness check, followed by the fastest tile as `best: Config<...>`.
3. A ranking by the geometric mean over the problem sizes, ending in
   `best overall:`. Tiles that fail the correctness check at any size are left
   out.
4. The path of a CSV with every result, `build/results_<substrate>_<arch>.csv`.
5. Two rankings of tile pairs under the driver's large-or-small rule: each
   tile with its half-size sibling, ending in `best pair:`, and any two tiles,
   with the best single tile per size as an upper bound, ending in
   `best combination:`.

The last line names the pair to use. On the RX 9070 XT GPU the fused sweep
printed:

```text
best combination: large FusedTile<256, 128, 16, 4, 4, 3>, small FusedTile<128, 128, 16, 4, 4, 3>
```

The driver chooses between the large and the small tile by problem size. If the
same tile wins at every measured size, the other slot of the pair never runs, so
the sweep cannot rank it and the `best combination:` line fills that slot with
an arbitrary tile. That happened on the W7800 GPU: the small tile won
everywhere, and the line named a large tile that spills registers. In that case
use the overall winner as the large tile and its half as the small one, as the
`best pair:` line gives them.

Paste the pair into `configs.hpp`, or try it without editing the source:

```bash
cd ..   # build.sh runs from src
EXTRA_CXXFLAGS='-DOZAKI_FP16_TILE_LARGE=Config<128,96,64,2,2,true>' bash build.sh gfx1100
```

Each substrate has its own pair of macros, `OZAKI_FP8_TILE_LARGE` and
`OZAKI_FP8_TILE_SMALL`, and likewise for `FP16` and `BF16`. The fused kernel's
are `OZAKI_BF16_FUSED_TILE_LARGE` and `OZAKI_BF16_FUSED_TILE_SMALL`, which take
`FusedTile<...>` types, and `OZAKI2_TILE_LARGE` and `OZAKI2_TILE_SMALL` set the
Ozaki II tiles. `OZAKI_TILE_LARGE` and `OZAKI_TILE_SMALL` remain as shorthand
for the generation's main Ozaki I substrate, FP8 on GPUs of RDNA 4 architecture
and FP16 on GPUs of RDNA 3 architecture.

## Scope and limitations

This post implements both Ozaki schemes at an FP32-accuracy target: Ozaki I on
the FP8, FP16, and BF16 substrates, Ozaki II on INT8. Together they show that
low-precision matrix cores, wrapped in a decomposition, deliver a much
higher-precision product than the raw instruction. They are a concrete instance
of the "compose precision from a low-precision primitive" idea, with the cost of
each decomposition measured on the same GPUs.

The code here is a from-scratch, standalone sample meant to make the method
transparent, not a drop-in library.

Several larger pieces are deliberately left out:

- **FP8-substrate Ozaki II.** Matsuoka's analysis runs Ozaki II on FP8 through
  an FP8 quantization step[^matsuoka], which matters on hardware without an
  INT8 matrix instruction. Because GPUs of RDNA 4 architecture have one, this post takes the exact
  integer route[^ozaki] instead. An FP8 Ozaki II is a separate exercise.
- **Full FP64 accuracy.** Reaching FP64 needs many more moduli (and INT64
  scaling), which is exactly where Ozaki II's linear cost dominates Ozaki I's
  quadratic cost. The FP32 target here needs only a handful, so the two schemes
  stay close. FP64 emulation with Ozaki II is the subject of the companion
  post.
- **Fusing the scaled paths.** For FP8, FP16, and INT8 the split, GEMMs, and
  reconstruction run as separate passes over global memory. Their splits scale
  each row by its largest magnitude, which a block sees only after reading the
  whole row, so only BF16, whose split needs no scale, is fused here.
  Matsuoka's efficiency argument depends on fusing Ozaki II so the residues
  stay on chip. That fused Ozaki II kernel is the natural next step.
- **AMD Instinct™ GPUs (AMD CDNA™).** The kernels target the WMMA instructions of GPUs of RDNA architecture. The same
  schemes map onto the CDNA matrix fused multiply-add (MFMA) instructions, which
  include INT8. Implementing the schemes on CDNA is follow-up work.
- **Shapes.** $K$ must be a multiple of the tile's K depth, 16 to 128 depending
  on the substrate and tile. The launch functions stop with a message otherwise,
  because a K tile that ran past the end of a row would read the next row
  instead of zeros.

## Summary

This post walked through both forms of the Ozaki scheme on the GEMM kernel of
the earlier posts. Ozaki I slices each FP32 operand into low-precision values
and sums the slice-pair products, at a cost quadratic in the slice count. Ozaki
II scales the operands to integers, runs one INT8 GEMM per modulus, and rebuilds
the product with the Chinese Remainder Theorem, at a cost linear in the number
of moduli. Both recover near-FP32 accuracy from matrix cores that have no FP32
instruction, and three BF16 slices reach it. Both leave the inner kernel almost
untouched: the new work is in the split and reconstruction passes around it.

The sample is a guide to how emulation works, not a production library, and its
measurements point at directions rather than settle them. At an FP32 target on
GPUs of RDNA architecture, 16-bit slices are the natural substrate: three BF16
slices match the accuracy of native FP32, and two FP16 slices come within a
small factor of it, both in a handful of GEMMs. FP8 slices carry too few bits,
and Ozaki II needs more passes than the throughput gap can pay for. Three
further takeaways stand out. The triangular set of slice products drops the
smallest terms at little or no cost in error. Fusing the split into the GEMM
removes the slice planes from memory and helps most at small sizes. And the
choice of substrate depends on the GPU rather than the scheme: a substrate pays
off when its matrix peak divided by the number of GEMMs it needs is higher than
the native throughput of the target precision. Wider mantissas need fewer GEMMs,
which is why the 16-bit slices win on GPUs of RDNA architecture. None of the
emulated configurations reaches the theoretical vector FP32 peak of either GPU,
and they beat the hipBLASLt FP32 reference only at sizes where the native kernel
runs below its peak.

FP64 accuracy takes Ozaki II about 14 to 15 INT8 GEMMs, one per 8-bit modulus.
Ozaki I needs roughly a dozen FP8 slices per operand and 100 or more GEMMs, or
about 30 with INT8 slices in the triangular form. Ozaki II is therefore the
method for FP64 emulation, and hipBLASLt ships it as a production path. The
companion post covers that path. With either scheme, the low-precision GEMM
kernel of the earlier posts becomes a building block for higher precision than
its matrix instruction provides.

## Additional resources

The scheme and the hardware:

- [Katsuhisa Ozaki, Takeshi Ogita, Shin'ichi Oishi, Siegfried M. Rump, "Error-free transformations of matrix multiplication by using fast routines of matrix multiplication and its applications," 2012](https://doi.org/10.1007/s11075-011-9478-1): the original Ozaki scheme (Ozaki I)
- [Katsuhisa Ozaki, Takeshi Ogita, Shin'ichi Oishi, Siegfried M. Rump, "Generalization of error-free transformation for matrix multiplication and its application," NOLTA, IEICE, 2013](https://doi.org/10.1587/nolta.4.2): different slice counts for the two operands, chosen to minimize the number of products
- [Katsuhisa Ozaki, "An Error-Free Transformation for Matrix Multiplication with Reproducible Algorithms and Divide and Conquer Methods," J. Phys.: Conf. Ser. 1490, 2020](https://doi.org/10.1088/1742-6596/1490/1/012062): the error bound of the triangular set of slice products
- [Katsuhisa Ozaki, Yuki Uchino, Toshiyuki Imamura, "Ozaki Scheme II: A GEMM-oriented emulation of floating-point matrix multiplication using an integer modular technique," 2025](https://arxiv.org/abs/2504.08009): the CRT-based scheme (Ozaki II), with a summary of the earlier Ozaki scheme and its triangular set of products in Section 2.2
- [Using the Matrix Cores of AMD RDNA 4 architecture GPUs](https://gpuopen.com/learn/using_matrix_core_amd_rdna4/)
- [RDNA 4 instruction set architecture reference guide](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/rdna4-instruction-set-architecture.pdf)
- [AMD Matrix Instruction Calculator](https://github.com/ROCm/amd_matrix_instruction_calculator): used here to confirm the FP32-output WMMA register layouts

HIP types and the hardware model:

- [ROCm precision support, matrix core support](https://rocm.docs.amd.com/en/develop/reference/precision-support.html?model=composable-kernel#matrix-core-support): the data types the matrix cores of each AMD GPU architecture accept
- [HIP low-precision floating-point types](https://rocm.docs.amd.com/projects/HIP/en/latest/reference/low_fp_types.html)
- [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/latest/)
- [HIP hardware implementation](https://rocm.docs.amd.com/projects/HIP/en/latest/understand/hardware_implementation.html)

Related posts:

- [FP16 GEMM Optimization on AMD RDNA 3 and RDNA 4 Architecture](../rdna-fp16-gemm/README.md): Part 1
- [FP8 GEMM Optimization on AMD RDNA 4 Architecture](../rdna-fp8-gemm/README.md): Part 2
- [FP64 and FP32 Emulation in hipBLASLt on AMD GPUs](https://rocm.blogs.amd.com/software-tools-optimization/fp-emulation-hipblaslt/README.html): the production Ozaki II path in hipBLASLt
- [AMD matrix cores](../matrix-cores/README.md)

[^ozaki]: The mantissa-slicing decomposition (Ozaki I) and its error bound are
due to Ozaki, Ogita, Oishi, and Rump. The integer modular scheme (Ozaki II)
reconstructed by the Chinese Remainder Theorem is due to Ozaki, Uchino, and
Imamura. The substrate-specific scaling and slice/moduli-count behavior
summarized here, including the relationship between maximum relative error and slice count and the roughly 14-to-15 moduli needed for DGEMM-level accuracy, follow the treatment in
the Ozaki Scheme II analysis.

[^matsuoka]: Satoshi Matsuoka, "FP8 is All You Need (Part 1): Debunking
Hardware FP64 as the HPC Holy Grail," arXiv:2606.06510, 2026. Section 2.2
compares FP16, INT8, and FP8 as substrates for the Ozaki scheme, and its FP8
Ozaki II builds on the FP8 quantization of Uchino, Ozaki, and Imamura and of
Mukunoki.

[^testing]: Testing done by the authors on the AMD Radeon RX 9070 XT GPU on
November 25, 2026, and on the AMD Radeon PRO W7800 GPU on December 8, 2026,
both with ROCm platform 10.2.0. Results may vary based on configuration, usage, software
version, and optimizations.

[^error]: Relative error is the elementwise absolute difference from a host FP64
reference, normalized by the reference's largest-magnitude entry. Mean is
averaged over all output elements, and the driver also reports the maximum. The
companion post on the hipBLASLt emulation reports a maximum relative error, so its
figures are not comparable with these. The tables give the $1024^3$ value. At
$8192^3$ Ozaki II uses one to two fewer integer bits per element, so its error
there is higher than the column shows.

[^tri]: The set of $S(S+1)/2$ products follows Section 2.2 of the Ozaki
Scheme II paper by Ozaki, Uchino, and Imamura (linked under Additional
resources), which summarizes the earlier Ozaki scheme. Its equation (3) is the
exact form with the remainder slices, which it attributes to Ozaki et al.
(2012). Its equation (5) is the matrix-core form, used by Mukunoki et al. on
FP16 and by Ootomo et al. on INT8, and its Table 2 lists the product counts.
The error bound of the approximation is given in equations (11) to (14) in Ozaki, "An
Error-Free Transformation for Matrix Multiplication with Reproducible Algorithms
and Divide and Conquer Methods," 2020 (also linked under Additional resources).

## System configuration

- GPUs: AMD Radeon RX 9070 XT (`gfx1201`, RDNA 4 architecture) and AMD Radeon
  PRO W7800 (`gfx1100`, RDNA 3 architecture)
- Host systems: the RX 9070 XT GPU in a system with an AMD Ryzen™ Threadripper™ PRO
  7955WX CPU, and the PRO W7800 GPU in a system with an Intel Core i7-8700 CPU. The
  RX 9070 XT system holds two RX 9070 XT GPUs, and the measurements ran on the
  one without a display attached
- OS: Ubuntu 24.04.5 LTS, Linux kernel 7.0.0-44-generic (RX 9070 XT) and
  7.0.0-43-generic (PRO W7800)
- GPU driver: amdgpu 7.2.3.31700000, on both systems
- ROCm platform: version 10.2.0 with the hipBLASLt development package, on both
  GPUs
- Test dates: November 25, 2026 (RX 9070 XT) and December 8, 2026 (PRO W7800)
- Compiler: `amdclang++` with `-O3 -std=c++17 -mcumode` and the generation and
  element-type macros from [build.sh](src/build.sh)
- Workload: FP32-accurate GEMM, A row-major and B column-major (TN). Ozaki I
  with $S = 1 \times 1, 2 \times 2, 3 \times 3$ slices of FP8 (RDNA 4 architecture) and BF16
  (both GPUs), $S = 1 \times 1, 2 \times 2$ slices of FP16 (both GPUs), and the
  fused BF16 kernel. Ozaki II with $r = 5$ to $8$ INT8 moduli on both GPUs. Each
  GPU ran once with every slice pair and once with the triangular set
  (`-DOZAKI_TRIANGULAR`). Square shapes $1024^3$ and $2048^3$ (accuracy-checked
  against a host FP64 reference) and $8192^3$ (timed only)
- Tiles: a large and a small output tile per substrate, chosen per problem by
  how full they keep the GPU. On the RX 9070 XT GPU, FP8 uses 256×256 (K 64) and
  128×64 (K 128), FP16 and BF16 use 128×160 and 256×64 (K 64), the fused BF16
  kernel uses 256×128 and 128×128 (K 16), and INT8 uses 128×256 and 128×64
  (K 128). On the PRO W7800 GPU, FP16 and BF16 use 128×160 and 256×64 (K 64), the
  fused BF16 kernel uses 128×128 and 64×64 (K 32), and INT8 uses 192×256 and
  64×128 (K 128)
- Reference: hipBLASLt called directly in FP32 (`HIPBLAS_COMPUTE_32F`), with
  ground truth from a host FP64 matrix multiply, against which the error of the
  hipBLASLt result is measured as well
- Methodology: warm-up launches for at least 200 ms and at least 10 launches,
  then the mean of 30 timed launches, with TFLOPS computed as `2MNK/t`. The split and residue
  buffers are allocated once per problem size and reused across launches

## Disclaimers

The information presented in this document is for informational purposes only
and may contain technical inaccuracies, omissions, and typographical errors. The
information contained herein is subject to change and may be rendered inaccurate
for many reasons, including but not limited to product and roadmap changes,
component and motherboard version changes, new model and/or product releases,
product differences between differing manufacturers, software changes, BIOS
flashes, firmware upgrades, or the like. Any computer system has risks of
security vulnerabilities that cannot be completely prevented or mitigated. AMD
assumes no obligation to update or otherwise correct or revise this information.
However, AMD reserves the right to revise this information and to make changes
from time to time to the content hereof without obligation of AMD to notify any
person of such revisions or changes.

THIS INFORMATION IS PROVIDED “AS IS.” AMD MAKES NO REPRESENTATIONS OR WARRANTIES
WITH RESPECT TO THE CONTENTS HEREOF AND ASSUMES NO RESPONSIBILITY FOR ANY
INACCURACIES, ERRORS, OR OMISSIONS THAT MAY APPEAR IN THIS INFORMATION. AMD
SPECIFICALLY DISCLAIMS ANY IMPLIED WARRANTIES OF NON-INFRINGEMENT,
MERCHANTABILITY, OR FITNESS FOR ANY PARTICULAR PURPOSE. IN NO EVENT WILL AMD BE
LIABLE TO ANY PERSON FOR ANY RELIANCE, DIRECT, INDIRECT, SPECIAL, OR OTHER
CONSEQUENTIAL DAMAGES ARISING FROM THE USE OF ANY INFORMATION CONTAINED HEREIN,
EVEN IF AMD IS EXPRESSLY ADVISED OF THE POSSIBILITY OF SUCH DAMAGES.

Third-party content is licensed to you directly by the third party that owns the
content and is not licensed to you by AMD. ALL LINKED THIRD-PARTY CONTENT IS
PROVIDED “AS IS” WITHOUT A WARRANTY OF ANY KIND. USE OF SUCH THIRD-PARTY CONTENT
IS DONE AT YOUR SOLE DISCRETION AND UNDER NO CIRCUMSTANCES WILL AMD BE LIABLE TO
YOU FOR ANY THIRD-PARTY CONTENT. YOU ASSUME ALL RISK AND ARE SOLELY RESPONSIBLE
FOR ANY DAMAGES THAT MAY ARISE FROM YOUR USE OF THIRD-PARTY CONTENT.

AMD, the AMD Arrow logo, AMD CDNA, AMD Instinct, AMD RDNA, Radeon, ROCm, Ryzen,
Threadripper, and combinations thereof are trademarks of Advanced Micro Devices,
Inc. Other product names used in this publication are for identification
purposes only and may be trademarks of their respective companies.

Linux® is the registered trademark of Linus Torvalds in the U.S. and other
countries.

Ubuntu is a trademark of Canonical Ltd.

© 2026 Advanced Micro Devices, Inc. All rights reserved
