---
blogpost: true
blog_title: "FP64 and FP32 Emulation in hipBLASLt on AMD GPUs"
date: "18 Dec 2026"
author: "Istvan Kiss, Pieter Ghysels, Naveen Kumar Elumalai, Adel Johar, Jan Stephan"
thumbnail: 'fp-emulation-hipblaslt-thumbnail.jpg'
tags: "HPC, Linear Algebra, hipBLASLt, Performance"
category: "Software tools & optimizations"
target_audience: "HPC and scientific-computing developers running FP64 or FP32 matrix multiplication on AMD GPUs through hipBLASLt, on both Instinct GPUs and GPUs of RDNA architecture. Assumes familiarity with GEMM and basic floating-point numerics."
key_value_propositions: "Explains how hipBLASLt emulates FP64 and FP32 GEMM on the INT8 matrix cores of AMD GPUs using Ozaki Scheme II, where emulation pays and where it does not, and how to enable and tune it. Shows measured results on MI350X, RX 9070 XT, W7800, and Ryzen AI Max+ 395, including about 1.9x native DGEMM throughput at full FP64 accuracy on MI350X."
language: English
myst:
    html_meta:
        "author": "Istvan Kiss, Pieter Ghysels, Naveen Kumar Elumalai, Adel Johar, Jan Stephan"
        "description lang=en": "Emulate FP64 and FP32 GEMM on the INT8 matrix cores of AMD GPUs with hipBLASLt, measured on MI350X, RX 9070 XT, W7800, and Ryzen AI Max+ 395."
        "keywords": "FP64 emulation, FP32 emulation, Ozaki scheme, Ozaki II, CRT, Chinese Remainder Theorem, INT8, GEMM, DGEMM, hipBLASLt, AMD Instinct, MI350X, MI355X, RDNA 4, RDNA 3, RX 9070 XT, W7800, Ryzen AI Max+ 395, ROCm, HPC"
        "vertical": "HPC, Developers"
        "amd_category": "Developer Resources"
        "amd_asset_type": "Blog"
        "amd_technical_blog_type": "Tools, Features, and Optimizations"
        "amd_blog_hardware_platforms": "Instinct GPUs, Radeon Graphics"
        "amd_blog_development_tools": "ROCm Software"
        "amd_blog_applications": "Design, Simulation & Modeling"
        "amd_blog_topic_categories": "HPC & Scientific Computing, Software & Ecosystem"
        "amd_blog_authors": "Istvan Kiss, Pieter Ghysels, Naveen Kumar Elumalai, Adel Johar, Jan Stephan"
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

# FP64 and FP32 Emulation in hipBLASLt on AMD GPUs

Across accelerator generations, low-precision matrix throughput has grown faster
than native FP64 and FP32 throughput. Emulation converts that surplus throughput
into effective high-precision results: several low-precision matrix passes,
combined, can reproduce a high-precision pass at lower cost than running it
natively. This post introduces the floating-point emulation support in
hipBLASLt, which runs FP64 and FP32 matrix multiplication on the INT8 matrix
cores of AMD GPUs.

The method behind this emulation is Ozaki Scheme II[^1]. It scales each operand
to integers, reduces them modulo a set of small pairwise-coprime integers (the
moduli), runs one INT8 general matrix multiply (GEMM) per modulus, and
reassembles the exact product with the Chinese Remainder Theorem (CRT). Each
modulus adds one INT8 GEMM, so the cost grows linearly with the precision
recovered, and reaching the accuracy of a native double-precision GEMM (DGEMM)
takes 14 to 15 moduli. The post
[FP32-Accurate GEMM from Low-Precision Matrix Cores on AMD GPUs](https://rocm.blogs.amd.com/software-tools-optimization/ozaki-gemm/README.html)
derives both Ozaki schemes in full and measures them on AMD Radeon™ GPUs,
including worked HIP kernel code for each phase. This post covers the production
path: where emulation pays off on AMD Instinct™ and Radeon GPUs, how it
performs, and how to turn it on.

To use emulation, you need an AMD ROCm™ platform installation whose hipBLASLt
includes the fixed-point emulation support. At the time of writing the feature is in the
`ROCm/rocm-libraries` development branch (merged in PR #12383, it needs
`hipblas-common` 1.5.0 or later). Check the hipBLASLt release notes for the
ROCm platform release that includes it. You also need a supported AMD GPU: an AMD
Instinct MI350X or MI355X GPU, or a GPU of AMD RDNA™ 3, RDNA 3.5, or RDNA 4
architecture such as a Radeon PRO W7800 GPU, a Radeon RX 9070 XT GPU, or the Radeon
8060S graphics of an AMD Ryzen™ AI Max+ 395 APU.

## Hardware Trends

The case for emulation is strongest where the ratio of low-precision to FP64
throughput is highest. On Instinct GPUs that ratio has widened across
generations; on Radeon GPUs it holds for a structural reason — the hardware has
no FP64 or FP32 matrix instructions at all.

### AMD Instinct GPUs

On Instinct GPUs the disparity has been growing across generations, which is
what makes trading several INT8 passes for one FP64 pass worthwhile.

The following table sets each GPU's published peak throughput against what Ozaki
II could in principle deliver on its INT8 pipe[^2]. The emulated columns are
derived, not measured: they divide INT8 peak throughput by the number of INT8
GEMMs the scheme needs, 16 for an FP64 target and 8 for an FP32 target. The
figure in parentheses compares that emulated throughput against the GPU's own
native throughput at the same precision.

| Device | Native FP64 TFLOP/s | Native FP32 TFLOP/s | INT8 TOP/s | Emulated FP64 TFLOP/s | Emulated FP32 TFLOP/s |
| --- | --- | --- | --- | --- | --- |
| MI300X | 163 | 163 | 2600 | 163 (1.0x) | 325 (2.0x) |
| MI350X | 72.1 | 144 | 4600 | 288 (4.0x) | 575 (4.0x) |
| MI355X | 78.6 | 157 | 5000 | 313 (4.0x) | 625 (4.0x) |

The FP64 column shows the trend. On the MI300X GPU, native FP64 matrix throughput
already matches what emulation could reach, so hipBLASLt does not enable
emulation on MI300X GPUs and the native path is the right choice. The MI350X and
MI355X GPUs grew the INT8 pipe while native FP64 matrix throughput fell, and the
ratio opens to roughly 4x.

FP32 follows the same trend with a smaller spread, because no GPU has cut its
FP32 rate the way some have cut their FP64 rate: the ceiling is the same 4x on
MI350X and MI355X GPUs, and even the MI300X GPU keeps a 2x margin.

From the MI300X GPU to the MI350X and MI355X GPUs, INT8 and native FP64
throughput moved in opposite directions, so whether emulation pays off must be
decided per device.

These emulated figures are ceilings, not expected speedups. They count only the
INT8 GEMMs and ignore the scaling, extraction and reconstruction passes around
them, all of which are bandwidth-bound. Only large GEMMs with high arithmetic
intensity come close, which is why hipBLASLt gates emulation behind a
performance model instead of enabling it unconditionally.

### AMD Radeon GPUs

On Radeon GPUs the advantage of emulation comes from the hardware design rather
than from a generational trend. The matrix cores of GPUs of RDNA 3, RDNA 3.5 and
RDNA 4 architecture accept FP16, BF16, and INT8 inputs, and FP8 on RDNA 4
architecture, but they have no FP32 or FP64 matrix instructions[^3]. Native FP64
and FP32 GEMMs therefore can't use the matrix cores at all. hipBLASLt runs them
as vector kernels: the kernels it
selects for these types on Radeon GPUs have matrix instructions disabled and
compute the product with the vector multiply-add instructions of the shader
cores. The INT8 GEMMs that emulation issues, in contrast, run on the matrix
cores.

The same arithmetic as for the Instinct GPUs gives the following ceilings[^4].
AMD doesn't publish FP64 peaks for the RX 9070 XT GPU or the Radeon 8060S GPU,
so their FP64 figures apply the 1:32 FP64 rate of the RDNA 3 and RDNA 4 shader
cores to the FP32 peak (matching the published 1.41 TFLOP/s FP64 peak of the
Radeon PRO W7800 GPU), and the Radeon 8060S GPU figures are computed from its 40
compute units at 2.9 GHz on the same dual-issue FP32 convention. The INT8
figures are the dense matrix rates.

| Device | Native FP64 TFLOP/s | Native FP32 TFLOP/s | INT8 TOP/s | Emulated FP64 TFLOP/s | Emulated FP32 TFLOP/s |
| --- | --- | --- | --- | --- | --- |
| Radeon RX 9070 XT | 1.5 | 48.7 | 389 | 24 (16x) | 49 (1.0x) |
| Radeon PRO W7800 | 1.4 | 45.2 | 90.4 | 5.7 (4.0x) | 11 (0.25x) |
| Ryzen AI Max+ 395 (Radeon 8060S) | 0.93 | 29.7 | 59.4 | 3.7 (4.0x) | 7.4 (0.25x) |

For FP64 the gap between the two paths is large, because the vector FP64 rate of
Radeon GPUs is low: the ceilings run from 4x to 16x, against 4x at best on
Instinct GPUs.
Emulation moves the work from that vector path onto the INT8 matrix cores. The
measured effect is shown in
[Measured throughput on Radeon GPUs](#measured-throughput-on-radeon-gpus) later
in this post. The measured W7800 and Radeon 8060S GPU speedups land above their
4.0x ceiling, because native DGEMM on those GPUs reaches less than half of its
FP64 peak while emulation reaches a larger fraction of the INT8 peak.

FP32 is a different case. The vector FP32 rate of Radeon GPUs is far higher than
their FP64 rate, so several INT8 passes rarely beat one native FP32 pass. The
table shows it: the FP32 ceiling is break-even against peak native FP32 on the
RX 9070 XT GPU and below peak on the other two.
On the RX 9070 XT GPU, emulated FP32 was slower than native FP32 in every case
measured[^5]. On the W7800 GPU it was faster only where the native FP32 kernel for
that layout and size was poorly tuned. With the default `performant` strategy,
hipBLASLt uses a performance model to decide whether to emulate FP32 GEMMs on
the Radeon RX 9070 XT and Radeon 8060S GPUs (selecting native on every shape we
measured on the W7800 and 8060S GPUs, even where eager emulation was faster on
the 8060S GPU[^5]), and always runs FP32 natively on other supported Radeon GPUs. The
`eager` strategy emulates FP32 on all of them.

## Emulation in hipBLASLt

hipBLASLt emulates FP64 (`HIP_R_64F`) and FP32 (`HIP_R_32F`) GEMM on an INT8
substrate using Ozaki Scheme II. The measurements that follow were taken on an
MI350X GPU[^6] and on three Radeon GPUs[^7], all at an FP64 target.

The following sections first measure the resulting accuracy and throughput —
including the small-matrix regime where emulation doesn't pay off — then show
how to turn emulation on, control it per call, and size its workspace.

The library runs the scheme as a pipeline of GPU phases, the ones the time
breakdowns later in this post name. A coarse extraction scales each row of $A$
and each column of $B$ by a power of two and rounds it to INT8. A preliminary
INT8 GEMM on those coarse operands gives the row and column maxima of the
product, and the shift refinement uses them to tighten the per-row and
per-column scales. The CRT budget is then split between the two operands
according to what the product needs, rather than a worst-case bound on the
inputs, which lowers the number of moduli that Automatic Dynamic Precision
(ADP) has to pick. Scaling then produces
the residue planes, one INT8 GEMM per modulus multiplies them, and the CRT
accumulation combines the residue products before a single rounding to FP64.
That accumulation is exact or close to it. On the Instinct GPUs it runs in
double-double arithmetic, about 106 bits. On the Radeon GPUs, whose FP64 rate
is low, it runs in integer arithmetic instead and, when all moduli fit in one
pass, sums the residue products exactly in 16-bit limbs. The reconstruction
therefore adds no error of its own beyond the final rounding, which is why the
accuracy-versus-moduli curves in the next section flatten at FP64's precision
floor rather than above it.

### Accuracy against the moduli count

At an FP32 target, a handful of moduli suffice. Pushing to FP64 shows the
scheme's defining property: accuracy improves geometrically with the number of
moduli, and the cost of each step is exactly one more INT8 GEMM. The following
two figures show the same sweep on an AMD Instinct MI350X GPU and on the AMD
Radeon 8060S graphics of an AMD Ryzen AI Max+ 395 APU.

![Four panels, one per matrix size from 256 to 16384, of maximum relative error
against the number of moduli on the MI350X GPU. The emulated error falls in a
straight line on the log axis and flattens at FP64 epsilon, 2.2e-16, from
fifteen to sixteen moduli, crossing the dotted native DGEMM error at fourteen
or fifteen.](images/ozaki2-accuracy-vs-moduli.png)

![Four panels, one per matrix size from 256 to 16384, of maximum relative error
against the number of moduli on the Radeon 8060S graphics of the Ryzen AI Max+
395 APU. The emulated error falls in a straight line on the log axis, crosses the
dotted native DGEMM error at fourteen or fifteen moduli, and flattens at half
of FP64 epsilon, 1.1e-16, from
sixteen.](images/ozaki2-accuracy-vs-moduli-ryzen-ai-max-395.png)

The error falls by more than an order of magnitude per modulus, about 15x — a
straight line on the log axis — until it reaches FP64 machine epsilon at fifteen
to sixteen moduli and flattens there: at 2.2e-16 on the MI350X GPU and at about
1.1e-16, half an ulp, on the Radeon GPUs. The horizontal dotted lines are native
DGEMM's own error at each size: emulation crosses them at fourteen or fifteen
moduli, so at sixteen the emulated result is at least as accurate as the
hardware's double-precision path. Larger matrices sit slightly higher, as
accumulating more terms costs a little accuracy, but the curves are close and
the crossing point barely moves.

The curve barely depends on the GPU. Up to 14 moduli the Radeon 8060S GPU errors
agree with the MI350X GPU sweep to within 2 percent, and the Radeon PRO W7800
GPU returns the same values as the Radeon 8060S GPU to the last digit. All three
sweeps multiplied the same matrices, generated from the same seed. The W7800 and
8060S GPUs run identical integer paths and so return identical bits, while the
MI350X GPU differs in the last digits only where its path differs, in the FP64
residue arithmetic and the double-double reconstruction. Ozaki II is integer
arithmetic once the scaling is fixed: the INT8 GEMMs are exact, so the GPU
changes how fast the scheme runs, not what it computes. The two floors come from
the reconstruction. On the MI350X GPU the CRT accumulation runs in double-double
arithmetic and its result is then rounded to FP64, which leaves an error of up
to one ulp, 2.2e-16. On the Radeon GPUs the accumulation is an exact integer sum
followed by a single correctly rounded conversion, so the error stays within
half an ulp, 1.1e-16. Both sit below native DGEMM, which rounds at every step of
its accumulation. hipBLASLt exposes the trade-off between moduli and accuracy as
an accuracy target: a lower target uses fewer moduli and proportionally fewer
INT8 passes.

### Measured throughput on Instinct GPUs

The following roofline plots measured FP64 throughput against arithmetic
intensity, one panel per accuracy target: native DGEMM as a fixed baseline, and
emulation at that target. The gold dots are emulated FP64 GEMM shapes, the gray
dots are the same shapes run with native DGEMM, and the lines are rolling
medians over the 31 shapes nearest in
arithmetic intensity, averaged over 15 neighboring shapes.

![Four panels, one per accuracy target, of FP64 throughput against arithmetic
intensity for 400 GEMM shapes on the MI350X GPU. Native DGEMM levels off near 57
TFLOP/s. The emulated medians over the compute-bound shapes reach 107 TFLOP/s
at 1e-16 (1.9x native), 130 at 1e-12, 180 at 1e-8 and 256 at 1e-4
(4.5x).](images/ozaki2-mi350x-roofline.png)

At full FP64 accuracy, the `1e-16` curve levels off near 107 TFLOP/s against
native DGEMM's 57, so roughly 1.9x, well short of the 4.0x ceiling in the table
above. The shortfall has two parts. The INT8 GEMMs themselves run at about 44
percent of the INT8 peak at the largest sizes, a smaller fraction than the 79
percent of its FP64 peak that native DGEMM reaches, and everything that is not
an INT8 GEMM costs time on top. Relaxing the target recovers much of it: about
130 TFLOP/s at `1e-12`, 180 at `1e-8`, and 256 at `1e-4`, where far fewer
moduli are needed than the 16 assumed by the full-precision 288 TFLOP/s
ceiling. Those throughputs are 2.3x, 3.2x, and 4.5x the measured native
baseline. The last exceeds the 4.0x full-precision ratio in the table both
because `1e-4` uses fewer moduli and because native DGEMM itself levels off near
57 TFLOP/s against its 72.1 TFLOP/s specification. A relaxed target does not
change the data types: the input matrices and the result stay FP64, with the
full FP64 exponent range, and only the precision of the arithmetic inside the
GEMM is reduced. The `1e-4` target keeps 14 significant bits, between the 11 of
FP16 and the 24 of FP32, a precision that no native low-precision GEMM can
offer on FP64 data without converting it first.

Below roughly 100 operations per byte every emulated curve stays on the native
line, and at full FP64 accuracy emulation pulls ahead only from about 170. For
these smaller problems the `performant` strategy keeps the native path, and
emulation brings no gain at any accuracy target.

### Measured throughput on Radeon GPUs

The same roofline measurement on three Radeon GPUs shows a larger gain than on
the MI350X GPU, because native FP64 on these GPUs runs on the vector units[^7].
The following figures use the same layout as the MI350X GPU roofline, under the
default `performant` strategy.

![Four panels, one per accuracy target, of FP64 throughput against arithmetic
intensity for 400 GEMM shapes on the Radeon RX 9070 XT GPU. Native DGEMM stays flat
near 0.83 TFLOP/s. The emulated medians over the compute-bound shapes reach 9.4
TFLOP/s at 1e-16 (11x native) and 21.5 at 1e-4
(26x).](images/ozaki2-rx9070xt-roofline.png)

![Four panels, one per accuracy target, of FP64 throughput against arithmetic
intensity for 400 GEMM shapes on the Radeon PRO W7800 GPU. Native DGEMM stays flat
near 0.64 TFLOP/s. The emulated medians over the compute-bound shapes reach 2.8
TFLOP/s at 1e-16 (4.4x native) and 6.5 at 1e-4
(10x).](images/ozaki2-w7800-roofline.png)

![Four panels, one per accuracy target, of FP64 throughput against arithmetic
intensity for 400 GEMM shapes on the Radeon 8060S graphics of the Ryzen AI Max+
395 APU. Native DGEMM stays flat near 0.38 TFLOP/s. The emulated medians over the
compute-bound shapes reach 1.9 TFLOP/s at 1e-16 (5.2x native) and 4.5 at 1e-4
(12x).](images/ozaki2-ryzen-ai-max-395-roofline.png)

The following table lists the median throughput in TFLOP/s over the
compute-bound shapes - those with an arithmetic intensity of at least 300
operations per byte for the emulated columns, and at least 100 for native FP64,
which is flat from there on:

| Device | Native<br>FP64 | Emulated<br>1e-16 | Emulated<br>1e-12 | Emulated<br>1e-8 | Emulated<br>1e-4 | Speedup<br>at 1e-16 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Radeon RX 9070 XT | 0.83 | 9.4 | 11.8 | 15.5 | 21.5 | 11x |
| Radeon PRO W7800 | 0.64 | 2.8 | 3.5 | 4.6 | 6.5 | 4.4x |
| Ryzen AI Max+ 395 (Radeon 8060S) | 0.38 | 1.9 | 2.4 | 3.1 | 4.5 | 5.2x |

At full FP64 accuracy, emulation runs 4.4x to 11x faster than native DGEMM on
these GPUs, against about 1.9x on the MI350X GPU. Relaxing the accuracy target
adds more: at `1e-4` the median speedup on the RX 9070 XT GPU is 26x. The
accuracy itself matches the MI350X GPU results, as the accuracy sweep above
showed: on the W7800 GPU and Ryzen AI Max+ 395 APU, emulation reaches native
DGEMM error at 14 to 15 moduli.

Below an arithmetic intensity of about 15 on the RX 9070 XT GPU, 25 on the W7800
GPU, and 30 on the Ryzen AI Max+ 395 APU, the emulated lines fall onto the
native line, because the `performant` strategy keeps those problems native. A
square FP64 GEMM of size `n` has an arithmetic intensity of `n / 12`, so these
thresholds correspond to square sizes of roughly 180³, 300³, and 360³. GEMMs
with a small inner dimension `k` stay native longer. In addition to the
`m x n x k` multiply-adds, emulation writes and reads an `m x n` INT32 product
plane for every modulus. When `k` is small, there is too little multiply-add
work per output element to hide that `m x n` memory traffic, so a wide GEMM with
a small `k` stays faster natively however large `m` and `n` are.

### Performance at small matrix sizes

The time breakdown explains why emulation's throughput advantage collapses at
low arithmetic intensity, the behavior shown in the Instinct and Radeon GPU
throughput rooflines. The INT8 GEMMs are O(N³), and so is the single coarse
INT8 GEMM inside the preliminary extraction, but the shift refinement and ADP,
scaling, and CRT accumulation passes around them are all O(N²) for square
matrices. The following two figures show the share of each phase on the MI350X
GPU and on the Radeon 8060S graphics of the Ryzen AI Max+ 395 APU.

![Stacked bars of the share of time per phase for square sizes from N = 1024 to
16384 at sixteen moduli on the MI350X GPU. The INT8 GEMM share grows from 16
percent at N = 1024 to 82 percent at N = 16384, while the other phases and the
unattributed gray segment shrink.](images/ozaki2-mi350x-time-breakdown.png)

![Stacked bars of the share of time per phase for square sizes from N = 1024 to
16384 at sixteen moduli on the Radeon 8060S graphics of the Ryzen AI Max+ 395 APU.
The INT8 GEMM share grows from 53 percent at N = 1024 to 88 percent at
N = 16384. The workspace grows from 0.2 GiB to 16.0 GiB, where the GEMM was
split in two.](images/ozaki2-ryzen-ai-max-395-time-breakdown.png)

At `N = 1024` the INT8 GEMMs are under a fifth of the runtime. The rest goes on
preparing operands and reassembling the result, work that buys no arithmetic.
The light gray segment is a fixed cost of about 0.1 ms per call that the profile
does not assign to any phase: the gaps between kernel launches and the stream
synchronizations that read back the Inf/NaN check and the ADP moduli count. It
is the same 0.1 ms at every size, so it is 39 percent of a 0.3 ms call at
`N = 1024` and negligible by `N = 16384`. By `N = 16384` the same GEMMs are
about four fifths of the runtime, and the overhead keeps shrinking as `N` grows.
As `N` grows, the cubic GEMM cost dominates the quadratic overhead, so the
decomposition pays only once the matrix is large enough for the INT8 GEMMs to
outweigh the passes around them.

On the Radeon 8060S GPU a smaller INT8 pipe moves the balance. There the INT8
GEMMs take 53 percent of the time at N = 1024 and 88 percent at N = 16384,
against 16 and 82 percent on the MI350X GPU. The phases around the GEMMs cost
about the same fraction on both, and the fixed 0.1 ms of unattributed time is
only 4 percent of the 2.3 ms call at N = 1024 here. At N = 16384, holding all 16
residues and INT32 product planes at once would exceed the 16 GiB workspace
budget, so hipBLASLt split the GEMM into two sub-problems to stay within it (see
[Workspace and fallbacks](#workspace-and-fallbacks)).

hipBLASLt therefore defaults to a performance-gated strategy instead of
emulating whenever emulation is enabled. The library predicts whether emulation
beats the native path for the problem at hand, and takes the native path when
emulation would not win.

### Turning emulation on

Turning emulation on needs no changes to your matmul descriptors. Set an
environment variable, and `hipblasLtMatmul` handles the scaling, moduli
selection, and performance gating internally.

```bash
export HIPBLAS_EMULATE_DOUBLE_PRECISION=1   # FP64; HIPBLAS_EMULATE_SINGLE_PRECISION=1 for FP32
```

Emulation still requires a workspace buffer from the application: hipBLASLt
does not allocate one, and without a workspace larger than its 128 MiB reserve
the call runs natively (see [Workspace and fallbacks](#workspace-and-fallbacks)).

Two settings matter most. The first is the strategy, which decides whether the
performance gate applies:

```bash
# performant (default): emulate only when the model predicts a win.
# eager: always emulate, which is useful for accuracy testing.
export HIPBLAS_EMULATION_STRATEGY=performant
```

The second is the accuracy target, expressed in mantissa bits. This is the knob
behind the four curves in the roofline above: fewer bits means fewer moduli,
which means fewer INT8 passes:

```bash
# 52 (default) = full FP64 precision. 26 trades accuracy for roughly 1e-8.
export HIPBLAS_FIXEDPOINT_EMULATION_FP64_MANTISSA_BIT_COUNT=26
```

You do not choose the moduli count yourself. ADP inspects the dynamic range of
the actual input and picks the smallest number of moduli that still meets the
target, so well-conditioned data costs fewer passes than badly-scaled data at
the same requested accuracy. From the preliminary GEMM, ADP derives three lower
bounds on the CRT capacity needed for every row of $A$ and column of $B$: enough
bits to resolve the requested precision, enough to hold the scaled inner
products without wrap-around, and enough to clear the INT8 quantization floor.
The largest bound over all rows and columns sets the moduli count, from 2 to 20
for FP64 (up to 12 for FP32).
If even 20 moduli, about 155 bits of CRT capacity, cannot hold the input, the
call falls back to native DGEMM.

### The emulation API

The environment variables in the preceding section switch emulation on for the
whole process. The API offers the same control per matmul, which is what an
application needs when only some of its GEMMs should emulate. There are two ways
to request emulation:

| Scope | How to request emulation |
| --- | --- |
| Process | `HIPBLAS_EMULATE_DOUBLE_PRECISION=1` or `HIPBLAS_EMULATE_SINGLE_PRECISION=1` (no descriptor change, workspace still required) |
| One matmul | Create the matmul descriptor with the compute type `HIPBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT` or `HIPBLAS_COMPUTE_32F_EMULATED_FIXEDPOINT` |

Three settings tune an emulated call. Each has an environment variable and an
attribute on an emulation descriptor, an opaque `hipblasLtEmulationDesc_t` that
you attach to the matmul descriptor:

| Setting | Environment variable | Descriptor attribute |
| --- | --- | --- |
| Strategy | `HIPBLAS_EMULATION_STRATEGY` | `HIPBLASLT_EMULATION_DESC_STRATEGY` |
| Precision target | `HIPBLAS_FIXEDPOINT_EMULATION_FP64_MANTISSA_BIT_COUNT`, `HIPBLAS_FIXEDPOINT_EMULATION_FP32_MANTISSA_BIT_COUNT` | `HIPBLASLT_EMULATION_DESC_FIXEDPOINT_MAX_MANTISSA_BIT_COUNT` |
| Inf and NaN detection | `HIPBLAS_EMULATION_SPECIAL_VALUES_SUPPORT_MASK` | `HIPBLASLT_EMULATION_DESC_SPECIAL_VALUES_SUPPORT` |

The settings take the following values:

- Strategy: `performant` (default) or `eager`, as
  `HIPBLAS_EMULATION_STRATEGY_PERFORMANT` and `HIPBLAS_EMULATION_STRATEGY_EAGER`
  in the API.
- Precision target: 1 to 52 mantissa bits for FP64 (default 52), 1 to 23 for
  FP32 (default 23).
- Inf and NaN detection: a bit mask, bit 0 for Inf and bit 1 for NaN, default 3
  (both), 0 disables detection.

If both are set, the descriptor attribute wins for that matmul. Neither setting
turns emulation on by itself: that takes `HIPBLAS_EMULATE_*` or an emulated
compute type. The following code snippet runs one
FP64 GEMM through emulation with the `eager` strategy and a 26-bit precision
target. Layouts, the algorithm heuristic, and the matmul call itself are the
same as for a native GEMM:

```cpp
// Request FP64 emulation through the compute type.
hipblasLtMatmulDesc_t matmul;
hipblasLtMatmulDescCreate(&matmul, HIPBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT, HIP_R_64F);

// Tune this matmul: always emulate, with a precision target of 26 mantissa bits.
hipblasLtEmulationDesc_t emulation;
hipblasLtEmulationDescCreate(&emulation);
int32_t strategy = HIPBLAS_EMULATION_STRATEGY_EAGER;
hipblasLtEmulationDescSetAttribute(emulation, HIPBLASLT_EMULATION_DESC_STRATEGY,
                                   &strategy, sizeof(strategy));
int32_t mantissa_bits = 26;
hipblasLtEmulationDescSetAttribute(emulation,
                                   HIPBLASLT_EMULATION_DESC_FIXEDPOINT_MAX_MANTISSA_BIT_COUNT,
                                   &mantissa_bits, sizeof(mantissa_bits));
hipblasLtMatmulDescSetAttribute(matmul, HIPBLASLT_MATMUL_DESC_EMULATION_DESCRIPTOR,
                                &emulation, sizeof(emulation));

// Size the workspace. 0 means emulation can't apply, or performant picks native.
size_t ws_bytes = hipblasLtEmulationWorkspaceSize(handle, matmul, HIP_R_64F, m, n, k, 1);
void*  workspace = nullptr;
if(ws_bytes > 0)
    hipMalloc(&workspace, ws_bytes);

hipblasLtMatmul(handle, matmul, &alpha, dA, layoutA, dB, layoutB, &beta, dD, layoutD,
                dD, layoutD, &heuristic.algo, workspace, ws_bytes, stream);

// The matmul descriptor holds a pointer to the emulation descriptor, not a copy:
// destroy it only after the last matmul that uses it has completed.
hipblasLtEmulationDescDestroy(emulation);
```

The [hipBLASLt documentation](https://rocm.docs.amd.com/projects/hipBLASLt/en/develop/how-to/fp-emulation.html)
covers the rest: the full precedence rules, the per-call profile that
`HIPBLASLT_EMULATION_PROFILE` writes, running emulation from `hipblaslt-bench`,
and porting code that uses the cuBLAS emulation API.

### Workspace and fallbacks

Emulation needs scratch memory for the residue planes, and the natural size
grows with the problem: a 65536³ GEMM would require hundreds of gigabytes if
every plane were held at once. Rather than demanding that, the implementation
splits the GEMM recursively into sub-problems that fit whatever budget it is
given (above a fixed 128 MiB INT8 GEMM reserve), so on MI350X and MI355X GPUs a
fixed 16 GB to 32 GB buffer is enough to stay near peak across the whole size
range, while on Radeon GPUs you size the buffer to fit available memory. Query
the requirement with `hipblasLtEmulationWorkspaceSize` and pass the buffer to
`hipblasLtMatmul` as usual. Allocating once and reusing the buffer across calls
is the intended pattern.

The workspace size follows from everything that must be resident in memory at
the same time. With $c$ moduli processed per chunk, a GEMM of size
$m \times n \times k$ needs the 128 MiB INT8 reserve plus $c\,k\,(m + n)$ bytes
for the INT8 residue planes, $4\,c\,m\,n$ bytes for the INT32 product planes,
and, when one chunk does not cover all moduli, $16\,m\,n$ bytes for the
double-double accumulators that carry the sum from one chunk to the next. A
smaller chunk needs less memory but writes and reads those accumulators once
per chunk — a cost that shows up in the CRT accumulation segment of the
breakdown figures. When one chunk covers every modulus, accumulation and
finalization merge into one kernel and the accumulators never reach memory.

The library also declines to emulate rather than returning a wrong answer. It
falls back to the native path when no workspace (or one too small for the
reserve and a minimal tile) is passed, when the problem is batched, when a
non-default epilogue is requested, when alpha and beta are passed as device
pointers rather than host scalars, when Inf or NaN is detected in the input,
and when the input's dynamic range is too wide for any supported moduli count
to hit the accuracy target. The fallback is transparent: the call still returns
the right result, just by the native route.

The emulated path does not promise IEEE 754 compliance. At the default target
its results are as accurate as native DGEMM, and sometimes more so, but rounding
behavior can differ, so bit-identical reproducibility against the native path is
not guaranteed.

For details, see
[hipBLASLt FP32/FP64 fixed-point emulation documentation](https://rocm.docs.amd.com/projects/hipBLASLt/en/develop/how-to/fp-emulation.html).

## Summary

In this post, you explored how hipBLASLt uses Ozaki Scheme II to turn AMD GPU
INT8 matrix cores into an FP64 and FP32 GEMM engine. The library scales operands
to integers, runs one INT8 GEMM per modulus, and reassembles the product with
the Chinese Remainder Theorem. You reviewed hardware throughput ceilings
alongside measured accuracy and roofline results on AMD Instinct and AMD Radeon
GPUs. You also learned how to enable emulation, tune accuracy targets, and size
the workspace using environment variables and the hipBLASLt API.

This workflow gives you a practical path to higher FP64 GEMM throughput on
compute-bound workloads without rewriting your application. On AMD Instinct
MI350X GPUs, large GEMMs reach about 1.9x native DGEMM throughput at full FP64
accuracy and up to 4.5x at relaxed accuracy targets. On AMD Instinct MI300X GPUs,
hipBLASLt keeps the native FP64 path because native hardware already matches the
emulation ceiling. On AMD Radeon GPUs, which lack FP64 and FP32 matrix
instructions, emulation moves FP64 GEMMs from the vector units onto the INT8
matrix cores. At full FP64 accuracy, median throughput over the compute-bound
GEMM shapes reaches 11x native FP64 on the AMD Radeon RX 9070 XT GPU. The same
workloads reach 4.4x on the AMD Radeon PRO W7800 GPU and 5.2x on the AMD Ryzen AI
Max+ 395 APU. Small problems see no gain at any accuracy target, and native FP32
vector kernels remain faster on AMD Radeon GPUs in most cases. Because hipBLASLt gates emulation per call
behind a performance model and falls back transparently, you can enable it and
let the library choose the faster path.

To explore the kernels behind these methods, read the companion post
[FP32-Accurate GEMM from Low-Precision Matrix Cores on AMD GPUs](https://rocm.blogs.amd.com/software-tools-optimization/ozaki-gemm/README.html),
which builds both Ozaki schemes from scratch in HIP. Looking ahead, our team
continues to work in
[ROCm/rocm-libraries](https://github.com/ROCm/rocm-libraries) to refine INT8
kernel tuning and performance-model coverage. As future work, we can explore
additional FP32 emulation options, such as fused BF16 kernels, to help you match
the method to your workload and GPU. Follow
[AMD ROCm Tech Blogs](https://rocm.blogs.amd.com/) for upcoming posts on
mixed-precision linear algebra, FP32 and FP64 emulation, and ROCm library
optimization.

## Additional resources

- [Katsuhisa Ozaki, Yuki Uchino, Toshiyuki Imamura, "Ozaki Scheme II: A
  GEMM-oriented emulation of floating-point matrix multiplication using an
  integer modular technique," 2025](https://arxiv.org/abs/2504.08009): the
  CRT-based scheme (Ozaki II)
- [hipBLASLt documentation](https://rocm.docs.amd.com/projects/hipBLASLt/en/latest/)
- [hipBLASLt FP32/FP64 emulation pull request](https://github.com/ROCm/rocm-libraries/pull/12383):
  the production Ozaki II path in the library
- [FP32-Accurate GEMM from Low-Precision Matrix Cores on AMD
  GPUs](https://rocm.blogs.amd.com/software-tools-optimization/ozaki-gemm/README.html): both Ozaki schemes implemented from scratch
- [AMD matrix cores](../matrix-cores/README.md)

[^1]: Ozaki Scheme II, the integer modular scheme reconstructed by the Chinese
Remainder Theorem, is due to Ozaki, Uchino, and Imamura
([arXiv:2504.08009](https://arxiv.org/abs/2504.08009)). The hipBLASLt
implementation follows the accurate mode of the authors' GEMMul8 reference
code. The moduli counts needed for DGEMM-level accuracy follow their analysis.
The first form of the scheme, mantissa slicing, is due to Ozaki, Ogita, Oishi,
and Rump.

[^2]: Peak FP64, FP32 and INT8 figures are theoretical maximums taken from the
published AMD Instinct product specifications, not measured results. The
emulated columns are arithmetic from those figures, dividing INT8 peak
throughput by the 16 INT8 GEMMs an FP64 target needs and the 8 an FP32 target
needs. They are upper bounds that exclude the scaling, extraction and
reconstruction work around the INT8 GEMMs. Actual throughput depends on problem
size, arithmetic intensity, the workspace available, and the kernels selected.

[^3]: Matrix core data type support for each architecture is listed in
[Data types and precision support](https://rocm.docs.amd.com/en/develop/reference/precision-support.html).
In the hipBLASLt kernel configuration for the Radeon targets (gfx1100,
gfx1150, gfx1151, gfx1200, gfx1201), every FP64 and FP32 GEMM kernel has
matrix instructions disabled, while the INT8 kernels use them.

[^4]: Peak FP32 and INT8 figures for the Radeon RX 9070 XT and Radeon PRO W7800
GPUs are from the published AMD product specifications, using the dense INT8
matrix rate without structured sparsity. AMD publishes an FP64 peak of 1.41
TFLOP/s for the Radeon PRO W7800 GPU, and doesn't publish FP64 peaks for the RX
9070 XT GPU or the Radeon 8060S GPU. The RX 9070 XT GPU FP64 figure applies the
1:32 FP64 rate of the RDNA 3 and RDNA 4 shader cores, the rate listed in the
Radeon PRO W7700 and W7600 GPU data sheets, to its FP32 peak. The Radeon 8060S
GPU figures are computed from its 40 compute units at 2900 MHz on the same
dual-issue FP32 convention as the W7800 and RX 9070 XT GPUs: 29.7 TFLOP/s FP32,
0.93 TFLOP/s FP64, and 59.4 TOP/s INT8, where the matrix INT8 rate equals the
matrix FP16 rate as on the W7800 GPU and matches the published 60 TFLOPS of FP16
AI compute. The emulated columns divide INT8 by 16 for an FP64 target and by 8
for an FP32 target, as in the Instinct GPUs table, and exclude the passes around
the INT8 GEMMs.

[^5]: Testing done by the author on 2026-11-03 and 2026-11-04 on the Radeon RX
9070 XT GPU, on 2026-11-27 on the Radeon PRO W7800 GPU, and on 2026-11-28 on the
Ryzen AI Max+ 395 APU. The RX 9070 XT GPU observation comes from square and
small-`k` FP32 sweeps from 1024³ to 8192³ in all four transpose layouts,
measured with hipBLASLt built with the Radeon GPU emulation support from
[ROCm/rocm-libraries#14837](https://github.com/ROCm/rocm-libraries/pull/14837)
and [#14859](https://github.com/ROCm/rocm-libraries/pull/14859), using
`hipblaslt-bench`, a single run per configuration, and the eager strategy for
the emulated runs. The W7800 GPU and Ryzen AI Max+ 395 APU observations come
from FP32 sweeps of the same 400 random `transA=T, transB=N` shapes as the FP64
roofline, run once with the `eager` and once with the `performant` strategy at
accuracy targets of 23, 20, 17 and 14 mantissa bits, with hipBLASLt built from
source at commit `9f67881` on the systems listed in the FP64 roofline note. On
the W7800 GPU, eager emulation was slower than native FP32 on 381 of the 400
shapes and on every shape with all dimensions of 4096 or more, and the
`performant` strategy took the native path on every shape. On the Ryzen AI Max+
395 APU the `performant` strategy also took the native path on every shape,
while native FP32 throughput in this sweep fell below 1 TFLOP/s on most shapes
with all dimensions of 4096 or more, where eager emulation ran at 3 to 4.5
TFLOP/s. Results may vary based on configuration, usage, software version, and
optimizations.

[^6]: Testing done by the author on 2026-11-27 on an AMD Instinct MI350X GPU
with an AMD EPYC™ 9655 host CPU, Ubuntu 24.04.4 LTS (kernel 6.8.0-137-generic),
amdgpu driver 6.19.14, AMD ROCm platform 7.14.0, and hipBLASLt built from source
at PR-branch commit `9f67881` (merged to `develop` as `8006942fbf` in PR #12383)
of [ROCm/rocm-libraries](https://github.com/ROCm/rocm-libraries). The roofline
uses `hipblaslt-bench` with `transA=T, transB=N`, the `performant` strategy, 400
random FP64 GEMM shapes with each dimension between 64 and 65536, two warm-up
and five timed iterations per configuration, and accuracy targets of 52, 40, 27
and 14 mantissa bits. Throughputs quoted in the text are medians over the shapes
with an arithmetic intensity of at least 2000 operations per byte. The accuracy
sweep uses `A, B ~ U(0,1)` and forces the moduli count from 2 to 20, measuring
the maximum relative error against a double-double reference over every output
entry up to `n = 4096` and over 65536 random entries at `n = 16384`. The time
breakdown uses square GEMMs with `transA=T, transB=N`, the eager strategy and
sixteen moduli, with phase times from the library's profiling output, the median
of seven calls per size, and the workspace noted next to each bar. Results may
vary based on configuration, usage, software version, and optimizations.

[^7]: Testing done by the author on 2026-11-15 on the Radeon RX 9070 XT GPU, on
2026-11-27 on the Radeon PRO W7800 GPU, and on 2026-11-28 on the Ryzen AI Max+
395 APU. FP64 roofline measured with hipBLASLt built from source from
[ROCm/rocm-libraries](https://github.com/ROCm/rocm-libraries) at PR-branch
commits `091426e` on the RX 9070 XT GPU and `9f67881` on the W7800 GPU and the
Ryzen AI Max+ 395 APU (merged to `develop` as `8006942fbf` in PR #12383), using
`hipblaslt-bench` with `transA=T, transB=N`, the `performant` strategy, 400
random FP64 GEMM shapes with each dimension between 64 and 16384, two warm-up
and five timed iterations per configuration (one warm-up and three timed on the
Ryzen AI Max+ 395 APU), and accuracy targets of 52, 40, 27 and 14 mantissa bits
for the `1e-16`, `1e-12`, `1e-8` and `1e-4` curves. Throughput is `2 x m x n x k`
floating-point operations divided by the measured GEMM time. The table reports
the median over the shapes with an arithmetic intensity of at least 300
operations per byte, and at least 100 for native FP64. The accuracy comparison
uses `A, B ~ U(0,1)` for `n` from 256 to 16384. System configurations:
Radeon RX 9070 XT GPU with an AMD Ryzen™ Threadripper™ PRO 5975WX host CPU,
Ubuntu 24.04.5 LTS (kernel 7.0.0-38-generic), amdgpu driver 7.1.9, AMD ROCm
platform 10.1.0.
Radeon PRO W7800 GPU with an Intel Core i7-8700 host CPU, Ubuntu 24.04.5 LTS
(kernel 7.0.0-44-generic), amdgpu driver 7.2.3, AMD ROCm platform 10.2.0.
Ryzen AI Max+ 395 APU (Radeon 8060S graphics), Ubuntu 26.04.1 LTS (kernel
7.0.0-42-generic), AMD ROCm platform 10.2.0, with the system set to its
performance power mode.
Results may vary based on configuration, usage, software version, and
optimizations.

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

AMD, the AMD Arrow logo, AMD EPYC, AMD Instinct, AMD RDNA, Radeon, ROCm, Ryzen,
Threadripper, and combinations thereof are trademarks of Advanced Micro Devices,
Inc. Other product names used in this publication are for identification
purposes only and may be trademarks of their respective companies.

Linux® is the registered trademark of Linus Torvalds in the U.S. and other
countries.

Ubuntu is a trademark of Canonical Ltd.

© 2026 Advanced Micro Devices, Inc. All rights reserved
