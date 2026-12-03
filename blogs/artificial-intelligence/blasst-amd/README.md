---

blogpost: true
blog_title: "Sparsity Is Not Speedup: Porting BLASST Block-Sparse Attention to AMD Instinct MI350X and MI355X"
date: 3 December 2026
author: Sonali Singh, TODO
thumbnail: 'TODO.png'
tags: AI/ML, GenAI, LLM, Performance, Optimization
category: Software tools & optimizations
target_audience: GPU kernel developers, ML systems developers, and performance engineers
key_value_propositions: Learn how BLASST prefill was ported to the unified attention kernels on AMD Instinct MI350X and MI355X, why data-dependent block skipping exposed chiplet-level load imbalance, and how the fixes turned skipped attention blocks into measured speedups.
language: English
myst:
    html_meta:
        "author": "Sonali Singh, TODO"
        "description lang=en": "Porting BLASST prefill to the unified attention kernels on AMD Instinct MI350X and MI355X: diagnosis of chiplet load imbalance, optimizations, and accuracy/sparsity tradeoffs."
        "keywords": "BLASST, sparse attention, block sparsity, softmax thresholding, FlashAttention, long context, prefill, unified attention, Triton, AITER, ATOM, ROCm, MI350X, MI355X, AMD Instinct"
        "property=og:locale": "en_US"
        "vertical": "AI"
        "amd_category": "Developer Resources"
        "amd_asset_type": "Blog"
        "amd_technical_blog_type": "Software Tools and Optimizations"
        "amd_blog_hardware_platforms": "Instinct GPUs"
        "amd_blog_development_tools": "ROCm Software"
        "amd_blog_applications": "AI Inference, Generative AI"
        "amd_blog_topic_categories": "AI & Intelligent Systems"
    "amd_blog_authors": "Sonali Singh, TODO"

---

> **TODO (title and metadata):** every measurement on the Triton path in this post was taken on
> **MI355X**. MI350X appears in the title, the metadata and the summary only. Either the Gluon
> path supplies MI350X results, or MI350X should be dropped before publication from
> `blog_title`, the H1, `html_meta` description and keywords, and `key_value_propositions`.
> `key_value_propositions` needs attention either way: it currently ties MI350X to "the unified
> attention kernels", which is the Triton path, and that path is MI355X-only.

# Sparsity Is Not Speedup: Porting BLASST Block-Sparse Attention to AMD Instinct MI350X and MI355X

Long-context inference is increasingly dominated by attention. For a sequence of length $n$, attention performs $O(n^2)$ work, and even with FlashAttention-style tiling the kernel still computes every query-key interaction. **BLASST** (BLocked Attention Sparsity via Softmax Thresholding) [[1](#references)] is a training-free, drop-in technique that reuses statistics already computed by FlashAttention's online softmax to detect attention blocks whose contribution to the output is negligible, and skips the work for those blocks at run time. The original BLASST work provides optimized CUDA kernels for NVIDIA Hopper and Blackwell GPUs, integrated into TensorRT-LLM and FlashInfer [[1](#references), [2](#references)].

In this blog, we describe our experience bringing BLASST **prefill** to AMD Instinct GPUs on ROCm.
The algorithm itself ported with few changes. Turning skipped blocks into wall-clock speedup did not. A straightforward port of the skip rule left a large part of the expected speedup unrealized, and in some configurations was slower than the dense kernel. Diagnosing why exposed dependencies between the sparse-attention algorithm, the compiler, the kernel's data layout, and the way work is scheduled across the chiplets of the GPU.
This post provides an overview of how we systematically analyzed and solved each of these challenges to unlock considerable speedups for attention prefill in both Triton [[7](#references)] and Gluon [[8](#references)].

On the Triton path, evaluated on the 13 tasks of the RULER benchmark [[9](#references)] at a 32K context across all layers of Qwen3-8B, Qwen3-32B and Llama-3.1-8B, the final kernels reach **45.0%-50.9% tile elision** and a **1.24x-1.26x attention-kernel speedup** over their dense baselines on MI355X, with no detectable change in RULER accuracy.

On the Gluon path, evaluated on the same benchmark and context length across all layers of Qwen3-8B, the final kernel reaches **55.2% tile elision** and a **1.30x attention-kernel speedup** over its dense baseline on MI350X, again with no detectable change in RULER accuracy.

The [results](#performance-results) section provides more details.

The rest of this article walks through the two implementations of blocked attention sparsity on AMD Instinct MI350x and MI355x, the encountered challenges and the associated fixes, as well as the measured outcome for attention prefill.

## Background

### FlashAttention and online softmax

For a query block $Q_i$, attention computes

$$
O_i = \mathrm{softmax}\!\left(\frac{Q_i K^{\mathsf{T}}}{\sqrt{d_k}}\right) V .
$$

FlashAttention [[5](#references)] avoids materializing the full score matrix by splitting the keys and values into $T_c = \lceil N / B_c \rceil$ blocks $K_j, V_j$ of $B_c$ tokens each, for a key length $N$, and processing them one at a time. For each query row it keeps a running maximum $m_i^{(j)}$, a running softmax denominator $l_i^{(j)}$, and an unnormalized output accumulator $O_i^{(j)}$. For each key/value block $j = 1, \ldots, T_c$ the kernel:

1. Computes the scores $S_{ij} = Q_i K_j^{\mathsf{T}}$ (the first matrix multiply, often called BMM1 or QK).
2. Computes the block-local row maximum $\tilde{m}_i^{(j)} = \mathrm{rowmax}(S_{ij})$ and updates the running maximum $m_i^{(j)} = \max(m_i^{(j-1)}, \tilde{m}_i^{(j)})$.
3. Exponentiates, $\tilde{P}_{ij} = \exp(S_{ij} - m_i^{(j)})$, and rescales and updates $l_i$ and $O_i$, including the second matrix multiply $\tilde{P}_{ij} V_j$ (BMM2 or PV).

After the last block $(T_c)$, the output is normalized, $O_i = O_i^{(T_c)} / l_i^{(T_c)}$.

### The BLASST skip rule

BLASST adds one test between steps 2 and 3. If a block's local maximum is far below the running maximum,

$$
\tilde{m}_i^{(j)} - m_i^{(j)} < \ln \lambda ,
$$

then every score in that block satisfies $\exp(S_{ij} - m_i^{(j)}) < \lambda$, so the block's post-softmax weights are negligible and the kernel skips the rest of the iteration [[1](#references)]. A skipped prefill block avoids:

- the exponentials and row-sum reduction for $\tilde{P}_{ij}$, and
- the $\tilde{P}_{ij} V_j$ matrix multiply.

The scores $S_{ij}$ for every block are still computed, because the skip decision needs them. Only work after the decision can be saved, so the maximum possible kernel speedup depends on how much of each iteration's cost comes after the test.

![The BLASST skip test inside the FlashAttention inner loop](figures/blasst-skip-rule.png)

The skip decision is made per tile, not per element. In the FlashAttention kernel, a tile covers several query rows, and the block is skipped only if all rows in the tile agree. This means the tile shape chosen by a kernel directly affects how many blocks can be skipped at a given threshold. 
> **TODO** support this claim in a later section.
<!--, and in the kernel we targeted it turns out to be worth roughly 12 points of sparsity, as described under [the AITER Triton kernels](#aiter-triton-attention-kernels). -->

#### Threshold calibration

A fixed $\lambda$ does not give a fixed sparsity. For the same threshold, longer sequences produce much higher sparsity, because softmax weights are spread over more keys and each one is smaller on average. The kernel speedup is mainly a function of observed sparsity, and the threshold for a given target sparsity scales inversely with context length $L$ [[1](#references)]:

$$
\lambda = \frac{a}{L} .
$$

This threshold value is calibrated by sweeping candidate thresholds over a calibration set, recording the observed sparsity $s$ for each, and fitting the equation $\lambda \cdot L = \alpha \, e^{\beta s}$,
so that at inference time the threshold for a target sparsity $S$ is $\lambda = \alpha e^{\beta S} / L$ [[1](#references)]. The fitted parameters depend on the model, the sequence length and, in our experience, also on the kernel's tile geometry.
Tile geometry enters because the skip decision is made per tile and a tile is skipped only when every row in it agrees, so a coarser tile needs a larger threshold to reach the same elision. This is why the calibration tool described later takes the consuming kernel's tile dimensions as required inputs rather than defaulting them.

<!--
Our measurements support the last point in two ways. First, the Qwen3-8B threshold $\lambda = 0.02878$ used throughout this post comes from an offline calibration that counts per-head blocks of 64 query positions by 64 keys, fitted at a 50% target ($\alpha = 7.4142$, $\beta = 9.6915$). Fed to a kernel whose 128-row tile spans four query heads, the same $\lambda$ delivers 45.0% tile elision rather than 50%. Second, the packing factor follows the GQA ratio, and the calibrated threshold moves with it: Qwen3-32B packs eight heads into a tile instead of four, and its calibrated $\lambda = 0.0667$ is 2.3x that of Qwen3-8B at a similar elision target. Our practical conclusion is that a threshold is only meaningful for the kernel geometry it was calibrated against; the Qwen3-32B and Llama-3.1-8B thresholds in this post were found by sweeping $\lambda$ against the target kernel's own skip counter. -->

### Terminology used in this post

The following terms are commonly used in this text:

| Term | Meaning in this post |
| --- | --- |
| Threshold $\lambda$ | The scalar passed to the kernel that sets the skip test. |
| Target sparsity | The sparsity that calibration aims for when choosing $\lambda$. |
| Tile elision (observed sparsity) | The fraction of K/V tiles the kernel actually skipped on a given input, read from the kernel's own counter. |
| Kernel speedup | Total dense attention-kernel time divided by total BLASST attention-kernel time over all points in an experiment, that is, `sum(dense) / sum(BLASST)`. |
| Overhead floor | Kernel speedup at $\lambda = 10^{-9}$, where nothing is skipped. It isolates the fixed cost of carrying the skip test. |

### AMD Instinct MI350 Series and the ROCm software stack

The MI350 Series is built on the AMD CDNA 4 architecture [[10](#references), [11](#references)]. Each MI350X and MI355X GPU integrates eight accelerator complex dies (XCDs, or chiplets) and two I/O dies connected by AMD Infinity Fabric, with 32 active compute units per XCD for a total of 256 compute units per GPU. Each XCD has its own 4 MB L2 cache, with the 256 MB AMD Infinity Cache behind it in the I/O dies, so locality within a chiplet is worth preserving. The hardware deals workgroups to chiplets round-robin in launch order, so with eight XCDs a workgroup lands on `workgroup_id % 8` [[12](#references)]. That last fact is the one the diagnosis in this post turns on.  
Further, MI350X and MI355X are the same part in different power and cooling envelopes, air-cooled at 1000 W and direct liquid-cooled at 1400 W respectively, with the same eight XCDs, 256 CUs, 288 GB of HBM3E and 8 TB/s of peak theoretical bandwidth [[10](#references), [12](#references)]. Because the chiplet count and the dispatch rule are identical the imbalance mechanism described below is structural rather than specific to one part.

The software components involved are **ROCm** [[6](#references)], AMD's GPU software stack; **Triton** [[7](#references)], the kernel language and compiler; **AITER** [[3](#references)], AMD's library of optimized AI operators, whose `unified_`* Triton attention kernels we target; **Gluon** [[8](#references)], a lower-level layout-explicit language built on the Triton compiler, used for the Gluon-based block skipping implementation; and **ATOM** [[4](#references)], the inference engine whose prefill call path selects the `unified_`* kernels. Exact versions, branches and pull requests are in [Reproducing the Triton results](#reproducing-the-triton-results).

## Implementing BLASST on AMD GPUs

We implemented blocked attention sparsity twice: in TokenSpeed, as a Gluon kernel, and in AITER [[3](#references)], as a Triton kernel. The two paths target different kernels and make different engineering choices as detailed below.

### Gluon attention kernel

> **OWNER:** Hiroaki Yoshida (MI350X experiments). Do not rewrite this subsection.

BLASST lives in `mha/prefill.py`, under `tokenspeed_kernel_amd/ops/gfx950/attention/`. This is the Gluon MHA prefill kernel TokenSpeed [[13](#references)] selects on gfx950, and every Gluon-path measurement in this post is on MI350X. Its entry point gains one argument:

```python
gluon_mha_prefill_gfx950(..., skip_softmax_threshold=0.0)
```

where `skip_softmax_threshold` is the calibrated $\lambda$. At its default of 0.0 the kernel is exact dense attention, bit-identical to the kernel before this work. Dispatch is gated on a `support_skip_softmax` kernel trait, so a nonzero threshold on a kernel that does not implement it raises rather than quietly running dense.

The decision sits in `AttentionProgram.softmax`, between the block-local row maximum and the exponentiation:

```python
row_max  = gl.max(qk, axis=1)                            # over keys: stays within a warp
m_new    = gl.maximum(m_i, row_max)
skip     = (row_max - m_i) * SM_SCALE < log2_threshold   # m_i excludes this block
skip    |= offs_m >= seq_len                             # padding rows vote to skip
all_skip = gl.sum(skip.to(gl.int32), axis=0) == BLOCK_M  # over query rows: crosses warps
if all_skip:
    m_new = m_i                                          # leave the running max alone
```

`all_skip` is then both used in place, to guard the exponentials and the running-sum update, and returned to the caller, which is where the $\tilde{P}_{ij} V_j$ matrix multiply is guarded. Those two sites are what a skipped block saves, together with the value load described below. $Q_i K_j^\top$ is never skipped, because the decision reads its row maximum, so roughly half of each iteration's matrix-multiply work is unavailable to save whatever the elision rate.

The skip rule is defined per query row, but this kernel votes over all 128 rows of a tile and skips only on unanimity. The two reductions above fall on different axes, and the layout puts the warps along the query dimension, so the row maximum stays inside a warp while the vote has to cross all four of them through LDS on every K/V block. A tile here is 128 query positions of a *single* query head, so a GQA group never has to agree with itself before a tile can be dropped.

That is the whole of the straightforward port. On real model activations it **elided more than half of all K/V blocks** and still **ran slower than dense attention**.

### AITER Triton attention kernels

BLASST lives in `kernel_unified_attention_2d`, in `aiter/ops/triton/_triton_kernels/attention/unified_attention.py`. 
This is the paged attention kernel that ATOM selects for Triton prefill. Its public entry point gains two optional arguments:

```python
unified_attention(..., block_skip_threshold=0.0, skip_counter=None)
```

where `block_skip_threshold` is the calibrated $\lambda$. `skip_counter` is an optional `int32[2]` buffer that accumulates `[tiles visited, tiles elided]`, and is used to calculate the tile elision ratio (achieved sparsity).

The skip decision itself is a helper function, `blasst_tile_elided`, called from both tile loops:

```python
skip     = (s_max - M) < log2_threshold   # M = running max BEFORE this tile
all_skip = tl.sum(skip.to(tl.int32)) == BLOCK_M
if not (ENABLE_BLOCK_SKIP and all_skip):
    ...  # exp2, rescale, L/M update, V load, P@V: exactly as dense
```

The decision is per tile rather than per row: a tile is dropped only if all `BLOCK_M = 128` rows agree, and a tile that survives is computed exactly as dense computes it, so at zero elision the output matches dense up to rounding. 
The comparison uses the running maximum from *before* the tile, which is equivalent to using the updated maximum for
$\lambda < 1$ but not above it, where the test degenerates to $0 < \log_2 \lambda$ and skips every
tile including the one holding the maximum. 
The V load is deferred behind the decision (`PRELOAD_V = False`), so an elided tile never touches V, and the whole online-softmax update is skipped, in addition to V and P@V.

<!--
With BLASST off the dense path is untouched. `ENABLE_BLOCK_SKIP` and `PRELOAD_V` are
`tl.constexpr`, so at threshold 0 the mechanism folds away at compile time. We checked that at the
instruction level rather than by timing: the emitted AMDGCN is identical to the pre-change kernel
(1,181 lines, 100 SGPR / 206 VGPR, zero spills), differing only in the kernarg segment, 184 to 192
bytes, for the two new runtime scalars. `log2_threshold` is a runtime scalar rather than a
constexpr so that threshold sweeps do not trigger recompilation.
-->

The `unified_attention` that BLASST was ported to has a uniqueness in that unlike a vanilla MHA flash-attention
kernel, where a 128-row tile is 128 query positions of a single head, `unified_attention` packs
the query heads that share a KV head into the tile: for Qwen3-8B that is 32 query positions across
4 heads. This is a win for dense attention, since one K/V load and one GEMM serve all four heads,
but it raises the bar for skipping, because all four heads must find the same tile negligible at
once. Measured against AITER's Triton MHA kernel on the same activations, the same $\lambda$ and
the same 128x64 tiles, per-row skip decisions agree within 1% while tile elision differs by 11.9
points (44.6% versus 56.5%) purely because of which rows share a tile.
> **TODO** provide path to the AITER MHA kernel
The lower achieved sparsity can affect the resulting speedups.

### Baseline performance after porting

With the port in place and no further optimization, the kernel skipped a large fraction of its
work and ran slower than dense on every layer we measured.

![The straight port is slower than dense despite 44.8% tile elision](figures/triton/port-baseline.png)

The figure above shows BLASST performance on MI355X compared to the dense baseline kernel on which it is built with the following configuration: 
Qwen3-8B in bf16, layers 0, 7, 18, 27 and 35, the first prompt of each of the 13 RULER tasks at a 32K context (29,319 to 32,695 tokens) length,
$\lambda = 0.02878$, with each measurement taken twice.

The following observations were made:

- **Every layer is slower than dense**, despite 44.8% of tiles skipped on average. Only 11 of 130
  (layer, task, repeat) points reach 1.0x.
- **The overhead floor is 0.864x.** At $\lambda = 10^{-9}$ nothing is skipped at all, and the
  kernel still runs at 0.864x of dense. Carrying the skip test costs about 14% even when it never
  fires.
- **Elision barely moves the result.** Tile elision ranges from 0.6% to 71.9% across these five
  layers, and speedup ranges only from 0.863x to 0.934x. Almost none of the skipped work is
  turning into saved time.
- **Layer 7 is the clearest symptom.** It elides 71.9% of tiles, more than any other layer we
  measured, and still only reaches 0.934x. On a kernel that converted elision to speedup at
  anything like the rate the ceiling analysis allows, that layer should have been the easy win.

#### Gluon path

Qwen3-8B over all 13 RULER tasks at a 32768-token context and `skip_softmax_threshold = 0.03` on MI350X, per-layer attention time against dense in the same run, as the mean of the per-layer speedups:

| | mean tile elision | speedup |
| --- | --- | --- |
| skipping | 54.7% | 0.980x |

Every one of the 13 tasks was at or below the dense baseline. More than half of all K/V blocks were genuinely being skipped: the skipping worked, it just did not turn into time.

## Profiling and diagnosis: why skipping did not become speedup

> **OWNER:** TBD. The analysis below is from the Triton path; the Gluon author should add or
> amend anything specific to that implementation.

The overhead floor explains a constant 14%, but not why layer 7 ended up at 0.934x while eliding
71.9% of its tiles. A constant per-tile cost would have been swamped by that much skipping.
Something was preventing the saved work from shortening the kernel. Two independent causes turned
out to be responsible: one in how work maps to chiplets, one in the compiler.

### Chiplet-level workload imbalance

Elision is not uniform across the kernel. Replaying the skip rule offline on captured activations,
it varies strongly between KV heads within a layer, and most of the per-workgroup variance in
layer 7 lies between heads rather than within them. That suggests a hypothesis: if the work of a
given KV head is confined to one chiplet, head-to-head variation in elision becomes
chiplet-to-chiplet variation in finishing time, and the launch ends when the slowest chiplet ends.

That is exactly what the kernel's launch grid does. The hardware deals workgroups to XCDs round-robin, so
`XCD = workgroup_id % 8` [[12](#references)]. Triton flattens a 2D grid dimension-0-fastest, and
the kernel's grid is `(num_kv_heads, total_num_q_blocks)`. For a model with 8 KV heads those two
facts compose into the following:

```
workgroup_id = kv_head + num_kv_heads * q_block
XCD          = (kv_head + 8 * q_block) % 8 = kv_head      # with 8 KV heads
```

So every workgroup of KV head *h* runs on chiplet *h*. 
We confirmed it on hardware by having each of the 8,192 workgroups read
`HW_REG_XCC_ID` and report where it ran: all 8,192 agreed with the formula on MI355X. With 4 KV
heads the same arithmetic pins each head to 2 chiplets instead.

Dense attention is agnostic to this chiplet-to-head mapping, because every head does the same amount of work and the eight
chiplets finish together. However, for blocked attention sparsity, elision is data-dependent and differs by head, so the
chiplet holding the least-sparse head finishes last, while the chiplets that finished sit idle.

![Per-chiplet work under BLASST, and what ticket placement does to it](figures/triton/chiplet-imbalance.png)

In the worst case we measured, layer 7 on RULER task `fwe`, the busiest chiplet computed 2.72x the
mean chiplet's tiles. Layer 7 is the most head-skewed layer on every task: 83% to 88% of the
per-workgroup variance in elision lies *between* heads rather than within them. 
That is why the layer that skipped the most work was still slower than dense: the
skipping was concentrated in a few heads, and so was the idling that resulted from it. Across the
broader set (13 tasks, layers
0, 7, 18 and 35, two thresholds), imbalance is 1.18x at the median and 1.43x at p90, using a cost
model in which an elided tile still costs half of a computed one. These per-chiplet figures come
from an offline replay of the kernel's skip rule on captured Q and K, so they are
GPU-independent counts; the XCD mapping they are combined with was verified on MI355X.

Causal masking compounds this. Query block *i* attends key tiles 0 through *i*, so the cost of a
workgroup grows with its block index, and the default launch order issues the heaviest blocks
last. The GPU retires everything cheap and then waits on long blocks that have only just started.
Simulating the measured per-workgroup costs, grid order gives a makespan of 1.095x the lower bound
on average and 1.239x in the worst case; issuing longest-job-first gives 1.001x.
> **TODO** double check last sentence

### Gluon path: inter-head workload imbalance

The Gluon kernel reaches the same problem by a different route. It is persistent: a fixed pool of workgroups each loop over many work items, rather than drawing one and exiting. What it did at launch was pin every workgroup to a single query head, and a workgroup only ever advanced within that head.

Elision is not distributed evenly across attention heads. Over all 13 RULER tasks the **average head elides 54.7% of its blocks, while the least-sparse head in the same layer elides only 5.6%**. Every task has a worst head below 16%, and in five of the thirteen it is around 1% or less. The spread is within a layer, not merely between layers: on `niah_single_1`, layer 30 averages 86.9% elision and **still contains a head that skips nothing at all**.

![Per-head tile elision on the Gluon path: per-layer spread for niah_single_1, and average against least-sparse head for all 13 RULER tasks](figures/gluon/head-imbalance.png)

That distribution only costs time because of the work assignment. The kernel gave one head to one workgroup, at launch, permanently:

```text
worker 1   ############........
worker 2   ##..................   <- sparse head, finished, now idle
worker 3   ####################   <- dense head, everyone waits for it
                                ^ the layer finishes here
```

A layer cannot finish before its least-sparse head finishes, so the elision that converts into time is closer to the worst head's rate than to the average.

### Triton compiler limitation: chain-dot detection fails

The second cause showed up as register pressure: the BLASST kernel spills heavily where the dense
kernel does not, and it does so even at zero elision. 

Triton's AMD backend has a flash-attention fast path. When it recognises that a QK dot feeds a P@V
dot (`isChainDotHead` / `isChainDotTail`), it chooses `warpsPerCTA = [num_warps, 1]`, a layout
that keeps each softmax row inside a single warp and so removes both the inter-warp row reduction
and the `#mma` to `#dot_op` conversion between the two dots. Detection walks the def-use chain and
requires every operation on it to be in the same MLIR region. BLASST's `if not all_skip:` puts P@V
one `scf.if` level down, detection fails, and the compiler falls back to the generic `[2, 2]` warp layout. 
The cost is fixed at compile time and hurts performance on every launch, whether or not anything is skipped. 

<!--
For the Qwen3-8B layer 0 shape at 32K on Triton `71d121b06`, the
BLASST kernel reports `vgpr_spill_count` 92 against 38 for dense, and 260 bytes of scratch against
156. Against upstream Triton with and without the fix described below, the layouts are visible
directly: `[4,1],[2,2],[2,2]` becomes `[4,1],[4,1],[4,1]`.
-->

## Optimizations: Gluon path

> **OWNER:** Hiroaki Yoshida (MI350X experiments). Do not rewrite this section.

Three optimizations took the kernel from slower than dense to 1.283x, and they are given here in the order we made them. The first two only pay off together, and the third claims work the port had been doing on every block, skipped or not. All figures are Qwen3-8B over all 13 RULER tasks at a 32768-token context and `skip_softmax_threshold = 0.03` on MI350X, against the dense kernel measured in the same run.

### Wasted value traffic on skipped blocks

This is the one place the kernel goes beyond the paper [[1](#references)], which keeps value blocks loaded from HBM in its own prefill kernel. If a block is going to be skipped, its $V_j$ never gets used, so the load can be withheld until the decision is made.

The explicit asynchronous copies make the cost of doing so visible. Normally K and V are issued together, so the wait for K to arrive also covers V's flight. Deferring V puts its load after the decision instead, where nothing else covers it. A wave-level trace of the kernel showed little real overlap being given up, which is what made the trade worth trying. The two causal boundary tiles keep V co-issued regardless, on the assumption that a diagonal tile is rarely skipped unanimously.

On its own, against the original work assignment, this **made the kernel slower**, from 0.980x to 0.942x. We read that against the previous section. Deferring the load pays off on blocks that are skipped and costs on blocks that are not, so the gain should land on the sparse heads and the cost on the dense one. With a head pinned to each workgroup, the sparse heads were already finishing early and waiting, so their gain changed nothing, while the dense head paid the cost on nearly every block and set the pace for the whole layer.

### Fixing inter-head imbalance with a shared atomic work counter

Replacing the fixed head assignment with a single shared counter removes the idle time directly. All work items go into one numbered pile, and each workgroup repeatedly takes the next number, does that item, and comes back:

```text
shared counter:  [ 0 1 2 3 4 5 6 7 8 9 ... ]
                    ^ workgroups take from here, one at a time

worker 1   ####..####..####..##
worker 2   ##..##..####..######
worker 3   ######..##..####..##
                                ^ everyone finishes together
```

An intermediate design is worth reporting, because it shows how much of the gain is simply load balance. Rotating which head each workgroup owns, so that no workgroup draws all of its work from one head, is a static scheme that needs no atomics:

| work assignment | speedup |
| --- | --- |
| one head pinned per workgroup | 0.942x |
| static rotation across heads | 1.052x |
| shared atomic counter | 1.133x |

Static rotation already crosses from a net loss to a net gain, which is consistent with the diagnosis. The counter then takes the rest, because the distribution of elision across heads is data-dependent and a fixed rotation cannot anticipate it. The counter changes only which workgroup runs which tile, so output is bit-identical with it disabled, and it costs about 2% when skipping is off, which is why it is enabled only at a nonzero threshold.

Ordering the tickets matters as much as sharing them: query blocks are issued in descending order, since causal masking makes later blocks more expensive and whichever is issued last sets the total time. Query heads are interleaved in groups the size of the GQA ratio. That is what a sweep of the group size picked out on this model's 32-query-head, 8-KV-head shape, where the ratio and the best group size happen to coincide at 4; the heads in such a group share a KV head, so interleaving inside it costs no extra cache footprint. We have not separated the two on a shape where they differ.

With work balanced, the deferred value load changes sign and becomes a gain, which fits the same reading: a fully skipped block only stops costing time once no other work is waiting behind it.

### The softmax arithmetic left on skipped blocks

With scheduling fixed, a gap in the port itself came to light. On a skipped block it was taking only two of the paper's three savings: it dropped the $\tilde{P}_{ij} V_j$ matrix multiply and, with the change above, the value load, but it still ran the exponentials, the row sum, and the accumulator rescale for every block, skipped or not.

Two attempts failed before one worked. Reading the kernel did not show it: the vote is consulted in the softmax routine and again by the caller that guards the matrix multiply, so nothing looks unguarded until you ask which lines in between are covered. Disassembly did not either, because the generated control flow is dense enough that almost every instruction sits under some forward branch; the same check scored near 100% on a build compiled with no skip guard at all. What settled it was counting the instructions the GPU actually issued and checking whether each count falls as elision rises. The table below is that measurement after the fix, taken with `rocprofv3` on MI350X at an 8192-token context, 8 query heads and 2 KV heads, restricted to the prefill kernel and normalised against the dense build.

| tiles elided | `exp2` issued | MFMA issued |
| --- | --- | --- |
| 0% | 100% | 100% |
| 50% | 50.0% | 75.0% |
| 86% | 13.6% | 56.8% |

After the fix the exponential count tracks elision almost exactly, which is what the gap had been hiding. The matrix-multiply count falls only half as fast because $Q_i K_j^\top$ runs on every block regardless.

| | speedup |
| --- | --- |
| after load balancing | 1.133x |
| after eliding the softmax update | **1.283x** |

![Attention-kernel speedup after each Gluon-path change, against the dense kernel](figures/gluon/optimizations.png)

**A note on aggregation.** Two definitions appear in this section. The port and deferred-load figures are the mean of the per-layer speedups; the scheduling figures are the mean over tasks of each task's total attention time. Where both can be computed they differ by under 0.01x, but the gap grows with the spread of the per-layer speedups, which is why the final figure reads 1.283x here and 1.303x in the results section, where the per-layer mean is used throughout.

## Optimizations: Triton path

> **OWNER:** Sonali Singh
>
> **Evidence:** `figures/triton/`, AITER PR #5868, Triton PR #12133.
<!--
Everything in this section applies to prefill in the `unified_`* kernels, and every measurement
was taken on MI355X. Both optimizations are gated on `ENABLE_BLOCK_SKIP`, which is a constexpr, so
the dense path compiles and runs unchanged.
-->

### Fixing chiplet imbalance with atomic-ticket scheduling and descending query-block order

The diagnosis suggests two separate corrections: spread each head's work across all chiplets, and
start the expensive query blocks first. We applied both.

In this technique, the launch itself is unchanged: same grid, same number of workgroups, same hardware placement. A
workgroup's chiplet is fixed by its launch index before any of its code runs -- what the ticket changes is *which work item* a workgroup
computes. Each workgroup draws one ticket and then exits.

```python
ticket      = tl.atomic_add(sched_counter_ptr, 1, sem="relaxed", scope="gpu")
kv_head_idx = ticket // num_q_blocks      # head on the high factor
q_block_raw = ticket %  num_q_blocks
q_block     = num_q_blocks - 1 - q_block_raw          # longest job first
```

Tickets are drawn in roughly launch order, so `chiplet ~= ticket % 8 = q_block % 8`. The KV-head
term drops out of the chiplet assignment entirely, and each head's blocks spread evenly across all
eight chiplets. Simulated on the measured per-workgroup work, the `fwe` layer 7 worst case falls
from 2.72x to 1.01x, and every high-skew case we examined lands between 1.01x and 1.06x. The last
line reverses the query-block order, which turns grid order into longest-job-first under causal
masking.

The two changes only pay off together. Ticket placement alone hands out *ascending* q-blocks,
which is shortest-job-first, the worst greedy order, after having already given up head locality.
A 2x2 factorial over three RULER tasks makes this unambiguous:

![The two scheduling changes only pay off together](figures/triton/scheduling-factorial.png)
> **TODO**: double check above

The ticket's marginal gain given descending-q is 1.199x on BLASST, while on its own it is a 13%
regression on dense. 

The two optimization halves also respond to different inputs. Ticket placement fixes *head-correlated*
variation in cost, so its speedup follows how many tiles are being elided: 0.876x on layers eliding 0-10%,
1.174x on layers eliding 40-70%. Descending-q fixes the causal ramp, which every causal input has,
so it is flat across elision (1.077x to 1.080x) and helps the dense kernel as much as the sparse
one. 

**Corollary**: on random inputs every head is i.i.d., all heads
elide alike, there is no data-driven workload imbalance to fix, and the ticket's cost is pure overhead. On a
random-input sweep (MI355X, 64q / 4kv) the scheduled arm measured 1.661x speedup vs dense against 1.734x on the
unscheduled arm at $\lambda = 10$. Random-input benchmarks cannot evaluate a scheduling change at all.
> **TODO**: double check above result

### Triton compiler optimization

The fix for chain-dot detection: relax the region check so that `isChainDotHead` and
`isChainDotTail` accept two regions related by exactly one level of `scf.if`, in either direction.
One shared helper serves both functions so that head and tail stay consistent, and the existing
layout logic then fires unmodified. 
<!--
The change is opt-in behind `TRITON_HIP_FORCE_CHAIN_DOT_ACROSS_IF`. All three call sites write
layout attributes only, so a false positive costs performance rather than correctness, and
Triton's AMD lit tests pass 75 of 75 both with the gate off and with the change built
unconditionally.
-->

Measured on the BLASST kernel against upstream Triton with and without the patch, on MI355X with
random inputs, 32 query / 8 KV heads, 16,384 sequence length:

- `warpsPerCTA` is recovered: `[4,1],[2,2],[2,2]` becomes `[4,1],[4,1],[4,1]`.
- The patch is worth about 1.09x, and is constant across elision rates from 0% to 71% elision. At $\lambda = 0.02878$ it moves BLASST from 0.912x of dense
  to 0.996x.
- Neither arm spills in that configuration, so in this case the gain comes from the row reduction
  moving back inside a single warp, not from relieving register pressure. The spill difference
  reported in the diagnosis is a separate symptom of the same missing layout, in a different
  configuration.

### Model and kernel considerations

Two properties of the `unified_`* kernels bound what BLASST can deliver there.
The first is a ceiling well below 2x: over half of the per-tile work (Q@K, the running row
maximum, masking, and the paged block-table bookkeeping) must execute before the skip decision and
so can never be saved. On random-input sweeps (MI355X, 64q / 4kv, head dimension 128, causal, 16K
and 64K sequence lengths, chain-dot patch on, before scheduling existed), fitting speedup against
elision puts the irreducible share of per-tile work at 0.547, a ceiling of 1.83x. The measured
curve agrees: even 96% to 98% elision only reaches about 1.78x. 

The second is that a layer needs roughly 20% elision to break even, because
the skip check costs about 11% latency when nothing elides. 
Qwen3-8B layers 0 through 2 have diffuse attention
and stay below break-even; layer 0 elides 0.6% and runs at 0.98x even with both optimizations
applied. This is a property of the model rather than of the port, and it motivates the
layer-dependent switching discussed under
[Additional insights](#additional-insights-and-future-directions).

## Performance results

Prefill only. Every number names its GPU, model, sequence length, threshold, observed tile
elision, and dense baseline. All speedups are **attention-kernel time**, summed over layers, not
end-to-end model time.

### Gluon path

> **OWNER:** Hiroaki Yoshida (MI350X experiments). Do not rewrite this subsection.

Qwen3-8B, all 13 RULER tasks, a 32768-token context and `skip_softmax_threshold = 0.03`, per-layer attention timed over 36 layers against dense measured in the same run on MI350X. Mean tile elision is 55.2%, and both figures are the mean of the 36 per-layer speedups.

| configuration | per-layer mean speedup |
| --- | --- |
| skipping | 1.168x |
| skipping + `defer_v_load` | **1.303x** |

Per task, elision ranges from 45.3% to 61.0% and speedup from 1.181x to 1.424x, and 438 of the 468 (task, layer) pairs are at or above dense.

A nonzero threshold has to be calibrated per model and per sequence length; `skip_softmax_threshold = 0.0` is the default and is exact dense attention, bit-identical to the kernel without this work.

#### Accuracy

Qwen3-8B, RULER, 13 tasks by 50 samples, a 32768-token context and the same threshold, over a full forward pass with each layer feeding its approximated output to the next:

| | 13-task aggregate |
| --- | --- |
| dense | 91.58% |
| BLASST | 91.72% |

Eleven of 13 tasks are unchanged, two lose (`fwe` by 2.0, `cwe` by 0.6) and three gain (`niah_multivalue` by 0.5, `qa_1` and `qa_2` by 2.0 each). At 50 samples per task a 2-percentage-point move is one prompt, so the aggregate is within the resolution of the measurement. We do not claim an improvement, only that no degradation is measurable at this threshold.

#### Reproducing the Gluon results

The kernel work described above is merged upstream as [pull request 1359](https://github.com/lightseekorg/tokenspeed/pull/1359) in TokenSpeed [[13](#references)], so the measured code is the shipped code. All Gluon-path timing and accuracy in this post comes from one container on one MI350X, one GPU per run:

| Component | Version |
| --- | --- |
| GPU | AMD Instinct MI350X (gfx950) |
| ROCm | 7.2.4 |
| PyTorch | 2.11.0+rocm7.2 |
| Triton | tokenspeed-triton 3.8.10.post20260721 |
| Kernel | TokenSpeed Gluon MHA prefill, `gluon_mha_prefill_gfx950`, at pull request 1359 |
| Model | Qwen3-8B, bf16 |
| Workload | RULER at 32K, 13 tasks; accuracy over 50 prompts per task with greedy decoding |
| Kernel config | `BLOCK_M = 128`, `BLOCK_N = 64`, 4 warps, causal, `skip_softmax_threshold = 0.03` |

The instruction counts in [the softmax arithmetic left on skipped blocks](#the-softmax-arithmetic-left-on-skipped-blocks) were taken outside that workload and are labelled where they appear. A ROCm 7.0 and PyTorch 2.10 toolchain was also measured and agreed with the table above.

### Triton path

The following figure shows the speedups for the same 5 layers of Qwen3-8B as above and reports the speedup caused by each of the optimizations.

![Both fixes are needed to turn elision into speedup](figures/triton/ablation-by-layer.png)

Ticket scheduling is worth 1.285x in aggregate (0.893x to 1.147x), which is what turns the port
from a net loss into a net win, and its gain is largest exactly where the diagnosis predicted, on
layers with high and head-uneven elision: layer 7 goes from 0.934x to 1.362x. The chain-dot fix
adds a further 1.081x (1.147x to 1.240x), and because its cost is compile-time, it helps even when
nothing is skipped: the floor rises from 0.923x to 0.981x.

The count of net wins tells the same story. The 5 layers cover 130 measured points. The port beats
dense on only 11 of them. Ticket scheduling raises that to 102, and the chain-dot fix to 104.

At 0% elision ticket scheduling still gains 1.068x (0.864x to 0.923x). With nothing skipped there
is no head imbalance to fix, so that is the descending-q ordering acting on the causal ramp alone,
in line with the 1.081x it gives the dense kernel in the factorial.
Tile elision is identical in all three arms, as it must be, and layer 0 loses in every arm: at
0.6% elision there is nothing to skip and the check is pure cost.

With both optimizations enabled, on all layers of three models, each over 20 prompts of each of the
13 RULER tasks:

![Kernel-level result with both optimizations, all layers](figures/triton/final-models.png)

| Model | $\lambda$ | q / kv heads | `BLOCK_Q` | Layers | Tile elision | Kernel speedup |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3-8B | 0.02878 | 32 / 8 | 32 | 36 | 45.0% | 1.2433x |
| Qwen3-32B | 0.0667 | 64 / 8 | 16 | 64 | 50.3% | 1.2395x |
| Llama-3.1-8B | 0.00286 | 32 / 8 | 32 | 32 | 50.9% | 1.2564x |

A larger Qwen3-8B sweep confirms these numbers. Running 50 prompts of each task across all 36
layers, 23,400 points in all, gives 1.2475x at 45.0% tile elision, and 90.8% of the individual
measurements are at or above 1.0x.
Numerical agreement was checked on a subset, the first prompt of each task (468 rows): relative
difference against the dense kernel's output is 0.0349 on average and 0.2340 at maximum, with no
non-finite values. That is the size of the approximation BLASST makes, not an error against a
ground truth. The same sweep driven through ATOM's own benchmark harness gives
1.2315x at 45.0% elision, per task ranging from 1.1303x (`niah_multikey_2`, 28.9% elision) to
1.3199x (`qa_2`, 56.9%). The five-layer ablation aggregate, 1.240x at 44.8%, matches the full
sweep closely.

For reference, the same kernel on random inputs at a different configuration (MI355X, random
normal Q/K/V, 32 query / 8 KV heads, head dimension 128, **16K** sequence length, a sweep of
$\lambda$ from $10^{-9}$ to 4) reaches 0.90x at 0% elision, 1.27x at 55% and 1.68x at 90%. These
are not comparable to the 32K real-activation rows above, and the deployed
$\lambda = 0.02878$ elides **0.0%** on that random input, so the random figures are a property of
the sweep, not of the shipped setting.

### Reproducing the Triton results

The work described above sits in three changes, all in review at the time of writing:

| Change | Repository | What it does |
| --- | --- | --- |
| AITER #5868 | `ROCm/aiter`, branch `blasst-unified-2d` | BLASST in `kernel_unified_attention_2d`, plus ticket scheduling |
| Triton #12133 | `triton-lang/triton` | Chain-dot detection across one `scf.if` level |
| ATOM #2511 | `ROCm/ATOM`, branch `blasst-v2` | Threshold resolution and wiring through ATOM's Triton prefill path; depends on #5868 |

All real-activation timing in this post comes from one container on one MI355X (gfx950), one GPU
per run:

| Component | Version |
| --- | --- |
| GPU | AMD Instinct MI355X (gfx950) |
| ROCm | 7.2.4 |
| PyTorch | 2.10.0+rocm7.2.4 |
| Triton | built from commit `71d121b06` (self-reports 3.8.0), chain-dot patch compiled in |
| AITER | from source on `blasst-unified-2d`; the five-layer ablation used head `60492db32` |
| ATOM | `blasst-v2` (PR #2511) for the accuracy and ATOM-benchmark numbers |
| Model | Qwen3-8B / Qwen3-32B / Llama-3.1-8B, bf16 |
| Workload | RULER at 32K, 13 tasks, prompts of 29K-33K tokens, generated with each model's own tokenizer |
| Kernel config | 2D path, `BLOCK_M = 128`, `BLOCK_Q = 128 / heads_per_kv`, `TILE_SIZE = 64`, causal |

Two sets of numbers in this post come from outside that container and are labelled where they
appear:

- The **chain-dot A/B** in [Triton compiler optimization](#triton-compiler-optimization) was run
  against *upstream* Triton, commit `6c14a3d5e8` (later rebased onto `b1c34b00c7`), stock versus
  patched, on random inputs at 16K. It is deliberately not the AITER container build, because the
  point was to isolate the compiler change.
- The **random-input sweeps** used for the ceiling analysis and the scheduling corollary use
  random normal Q/K/V at 16K and 64K, with the head configurations named at each use. They are
  not RULER measurements.

Switches:

| Switch | Effect |
| --- | --- |
| `block_skip_threshold` | 0 for the dense arm, $\lambda$ for the BLASST arm |
| `TRITON_HIP_FORCE_CHAIN_DOT_ACROSS_IF` | Enables the chain-dot patch. Each setting needs its own Triton cache so a binary compiled for one is never reused for the other |
| `AITER_UA_BLASST_SCHED` | `0` disables the ticket and descending-q ordering while leaving skipping on |
| `AITER_TRITON_ONLY` | `1`, with AITER on `PYTHONPATH`, to run AITER from source |

The timing method is capture and replay. A HuggingFace forward pass over a RULER prompt records
each layer's Q, K and V through a hook; those tensors are rewritten into AITER's paged layout
(KV page size 16, identity block table) and fed to `unified_attention` directly, with causal
masking. Both arms call the same kernel and differ only in the threshold. Each (prompt, layer,
arm) point is 3 warm-up launches followed by 10 timed launches. Tile elision is read from the
kernel's counter on a separate, untimed launch so that the counter's atomics never enter the
timing.

> **TODO:** add the exact benchmark command lines from `atom/benchmarks/blasst/` once #5868 and
> #2511 are merged and the entry points are stable.

## Accuracy and calibration results

> **OWNER:** TBD

### ATOM path

BLASST reaches ATOM only on the Triton prefill path, selected with `ATOM_USE_UNIFIED_ATTN=1`.
The kernel itself lives in AITER; what ATOM adds is threshold resolution and wiring:

- `atom/utils/blasst.py` resolves $\lambda$, either as a fixed `ATOM_BLASST_THRESHOLD` or as
  $\alpha e^{\beta S}/L$ from `ATOM_BLASST_ALPHA`, `ATOM_BLASST_BETA` and `ATOM_BLASST_SPARSITY`,
  evaluated per call on the KV length actually being attended over. 
- `attention_mha.py` passes `block_skip_threshold` to `unified_attention` on prefill. 
- `atom/benchmarks/blasst/` provides random and RULER-replay benchmark modes, reporting tile
  elision from the kernel's own counter alongside every speedup.

Running the same ATOM engine at threshold 0 (baseline dense attention) and at the calibrated $\lambda$, on RULER at 32K, 13
tasks x 50 prompts per model, greedy decoding, prefix caching disabled:

![RULER accuracy through ATOM, dense versus BLASST](figures/atom/accuracy.png)

BLASST is an approximation technique that skips tiles that don't contribute much to the overall attenion scores.
The above figure shows that at the calibrated $\lambda$ the accuracy gaps between BLASST prefill and dense attention are tiny and non-negative: +0.28 pp for Qwen3-8B, +0.06 pp for Qwen3-32B, and
+0.00 pp for Llama-3.1-8B. Thus, there is no detectable change in the model quality while still yielding considerable performance benefits.

### Quark path

> **OWNER:** Hiroaki Yoshida.

Everything above takes $\lambda$ as given. Calibration is what produces it, and it is the one part of this work that is not a kernel.

It is implemented in AMD Quark [[14](#references)] as `quark.contrib.attention_sparsity`, an offline step that fits per-model, per-phase coefficients for $\text{scale factor} = a\,e^{b S}$ so that a serving kernel can be given a human-meaningful target sparsity $S$ and derive its own runtime threshold, instead of someone hand-tuning a raw threshold per model and per context length.

It deliberately does not run a production kernel. It puts the model in eager attention and wraps `forward` on attention-named modules only, patching `F.softmax` for the scope of that module's own call, so that an MoE router's gating softmax is never mistaken for attention. The BLASST skip rule is then evaluated on the intercepted pre-softmax scores in pure PyTorch across a sweep of candidate thresholds. No queries, keys or values are captured. Calibration therefore runs at eager speed, but the result is a property of the model rather than of any one kernel, and the fitted coefficients are written into the checkpoint's `config.json` in a form structurally compatible with NVIDIA Model Optimizer's own schema.

Because a tile is elided only when every row in it agrees, the fit belongs to a tile shape. Both tile dimensions are required arguments with no default, since a plausible-looking default would under-count the elision lost to tile granularity while still producing a fit whose $R^2$ looks healthy. A fitted pair therefore belongs to a kernel, not to a model alone. Two calibrations of the same model against different tile geometries will disagree, and neither is wrong; coefficients quoted without the geometry they were fitted for are what make them look inconsistent.

#### Calibrated parameters

Base checkpoints, 8 RULER samples at each of six context lengths from 4096 to 131072, round-robined across all 13 tasks independently at each bin, fitted in log space with a 64 by 128 tile:

| model | $a$ | $b$ | $R^2$ |
| --- | --- | --- | --- |
| Qwen3-8B | 1.331873 | 11.245634 | 0.913 |
| Qwen3-32B | 0.642108 | 11.779660 | 0.912 |
| Llama-3.1-8B | 0.209495 | 9.693106 | 0.918 |

Two cautions on reading a table like this. The rows are not strictly comparable, because Qwen3-32B needed a smaller calibration chunk size to fit its larger per-layer score tensor in memory at the longest context, and chunk size does move the fit. And $a$ on its own is not interpretable, because the fit is in log space: for that model the chunk-size difference shifts $a$ by about 20% but changes the runtime threshold predicted at the production target of 0.5 by only 1.3%. What matters is always the threshold predicted at the target sparsity actually used.

Feeding the Llama-3.1-8B fit back to the Gluon prefill kernel in this post, at a target sparsity of 0.5 and a 32768-token context, the kernel reports 46.4% measured tile elision, 3.6 percentage points below the target and so on the conservative side of it.

## Additional insights and future directions

> **OWNER:** TBD

A few lessons generalized beyond this port.

- Index results by achieved tile elision, never by threshold. $\lambda$ is a calibration output, not
a workload-independent setting: the calibrated $\lambda = 0.02878$ elides 45% of tiles on real
Qwen3-8B activations at 32K and 0.0% on random normal inputs of the same head configuration at
16K. (Sequence length differs between those two, and $\lambda$ is normalized by it, so the
comparison is indicative rather than controlled; the point stands that a threshold alone tells you
nothing about how much will actually be skipped.)

- Relatedly, random inputs are not a proxy for real activations. They miss head-dependent sparsity,
so they cannot show GQA packing loss or chiplet imbalance, and they convert elision into speedup
differently. At roughly 55% elision before scheduling, the same kernel on the same shape measured
1.297x on random inputs and 1.018x on real ones (MI355X, 32q / 8kv, 32K).

- Descending-q ordering helps the dense kernel too, because every causal input has the same rising
cost per query block. It gained 1.081x and 1.114x in two experiments on MI355X, so it is a
candidate for its own upstream change, independent of BLASST.

- Two directions follow directly from the results. The break-even analysis says some layers always
lose, which argues for **layer-dependent switching**: enable BLASST only on layers whose elision
clears the break-even point, decided once per model at calibration time. Further, since the calibration
fit is tied to tile geometry, a **grid search over threshold per kernel variant** is likely a
better route to a target elision than reusing a fit from a differently shaped kernel.

> **TODO:** add measurements for layer-dependent switching and the per-variant grid search once
> those experiments are run.

## Summary

BLASST ports to AMD Instinct GPUs cleanly as an algorithm and poorly as a performance win, at
least at first. On MI355X, inserting the skip test into AITER's `unified_attention` 2D kernel
elided 44.8% of K/V tiles across a five-layer Qwen3-8B ablation at a 32K RULER context, and left
the kernel running at 0.893x of dense.

Two main causes explained the gap. First, the kernel's
launch grid happened to pin each KV head to one chiplet on an 8-KV-head model, so head-to-head
variation in sparsity became chiplet-to-chiplet load imbalance, with the busiest chiplet doing up
to 2.72x the mean chiplet's work. Second, placing the second matrix multiply inside a conditional
broke the Triton AMD backend's chain-dot pattern match, resulting in a sub-optimal warp layout compared to the dense attention kernel.
The first issue was fixed using an atomic work ticket with descending query-block ordering.
The second issue was solved by a one-level relaxation of the compiler's region check, and together they took the
same five-layer ablation from a slowdown of 0.893x to a speedup of 1.240x over the dense kernel.

Across all layers of three models, the final kernels reach 45.0% to 50.9% tile elision and 1.24x
to 1.26x attention-kernel speedup on MI355X, with no detectable change in RULER accuracy through
ATOM. 

The Gluon path on MI350X arrived at the same place by a different route. The port elided 54.7% of K/V blocks across all 36 layers of Qwen3-8B at the same 32K RULER context and ran at 0.942x of dense, because a persistent kernel that pins each workgroup to one query head finishes no earlier than its least-sparse head, and the average head elided 54.7% while the least-sparse head elided 5.6%. Replacing the fixed assignment with a shared atomic work counter, and then claiming the softmax arithmetic that was still running on skipped blocks, took it to 1.30x at 55.2% elision, again with no measurable change in RULER accuracy.

The broader lesson is sparsity is a property of the algorithm, the data and the threshold;
whereas speedup is a property of the kernel, the compiler, and the hardware. 
Removed work translates to saved time only if whatever is left is spread evenly over the machine, and both kernels had to be told how to do that in a different way.

## References

1. [J. Yuan, C. Shinn, et al. *BLASST: Dynamic BLocked Attention Sparsity via Softmax Thresholding.* MLSys 2026. arXiv:2512.12087.](https://arxiv.org/abs/2512.12087)
2. [NVIDIA Technical Blog. *Accelerating Long-Context Inference with Skip Softmax in NVIDIA TensorRT-LLM.*](https://developer.nvidia.com/blog/accelerating-long-context-inference-with-skip-softmax-in-nvidia-tensorrt-llm/)
3. [AITER: AI Tensor Engine for ROCm.](https://github.com/ROCm/aiter)
4. [ATOM.](https://github.com/ROCm/ATOM)
5. [T. Dao, D. Y. Fu, S. Ermon, A. Rudra, C. Ré. *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness.* NeurIPS 2022.](https://arxiv.org/abs/2205.14135)
6. [ROCm documentation.](https://rocm.docs.amd.com)
7. [Triton.](https://github.com/triton-lang/triton)
8. [Gluon: a lower-level programming model in Triton.](https://triton-lang.org/main/gluon/index.html)
9. [C.-P. Hsieh, S. Sun, S. Kriman, et al. *RULER: What's the Real Context Size of Your Long-Context Language Models?* arXiv:2404.06654.](https://arxiv.org/abs/2404.06654)
10. [AMD Instinct MI350 Series microarchitecture.](https://rocm.docs.amd.com/en/latest/reference/gpu-arch/mi350.html)
11. [AMD CDNA 4 architecture white paper.](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/white-papers/amd-cdna-4-architecture-whitepaper.pdf)
12. [AMD Instinct MI300 Series / MI350 Series workload optimization, including XCD-aware workgroup scheduling.](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/optimization/workload-optimization.html#xcd-aware-workgroup-scheduling)
13. [TokenSpeed.](https://github.com/lightseekorg/tokenspeed) The skip-softmax prefill work described here is [pull request 1359](https://github.com/lightseekorg/tokenspeed/pull/1359).
14. [AMD Quark.](https://github.com/amd/Quark) TODO: the attention-sparsity calibration lands in the public repository in early December; add the example path once it does.

> **TODO:** Add links to the Gluon, AITER, ATOM, and Triton pull requests once their final numbers and status are confirmed.

## Disclaimers

The information presented in this document is for informational purposes only and may contain technical inaccuracies, omissions, and typographical errors. The information contained herein is subject to change and may be rendered inaccurate for many reasons, including but not limited to product and roadmap changes, component and motherboard version changes, new model and/or product releases, product differences between differing manufacturers, software changes, BIOS flashes, firmware upgrades, or the like. Any computer system has risks of security vulnerabilities that cannot be completely prevented or mitigated. AMD assumes no obligation to update or otherwise correct or revise this information. However, AMD reserves the right to revise this information and to make changes from time to time to the content hereof without obligation of AMD to notify any person of such revisions or changes. THIS INFORMATION IS PROVIDED "AS IS." AMD MAKES NO REPRESENTATIONS OR WARRANTIES WITH RESPECT TO THE CONTENTS HEREOF AND ASSUMES NO RESPONSIBILITY FOR ANY INACCURACIES, ERRORS, OR OMISSIONS THAT MAY APPEAR IN THIS INFORMATION. AMD SPECIFICALLY DISCLAIMS ANY IMPLIED WARRANTIES OF NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR ANY PARTICULAR PURPOSE. IN NO EVENT WILL AMD BE LIABLE TO ANY PERSON FOR ANY RELIANCE, DIRECT, INDIRECT, SPECIAL, OR OTHER CONSEQUENTIAL DAMAGES ARISING FROM THE USE OF ANY INFORMATION CONTAINED HEREIN, EVEN IF AMD IS EXPRESSLY ADVISED OF THE POSSIBILITY OF SUCH DAMAGES.

Third-party content is licensed to you directly by the third party that owns the content and is not licensed to you by AMD. ALL LINKED THIRD-PARTY CONTENT IS PROVIDED "AS IS" WITHOUT A WARRANTY OF ANY KIND. USE OF SUCH THIRD-PARTY CONTENT IS DONE AT YOUR SOLE DISCRETION AND UNDER NO CIRCUMSTANCES WILL AMD BE LIABLE TO YOU FOR ANY THIRD-PARTY CONTENT. YOU ASSUME ALL RISK AND ARE SOLELY RESPONSIBLE FOR ANY DAMAGES THAT MAY ARISE FROM YOUR USE OF THIRD-PARTY CONTENT.

AMD, the AMD Arrow logo, AMD Instinct, ROCm, and combinations thereof are trademarks of Advanced Micro Devices, Inc. Other product names used in this publication are for identification purposes only and may be trademarks of their respective companies. © 2026 Advanced Micro Devices, Inc. All rights reserved
