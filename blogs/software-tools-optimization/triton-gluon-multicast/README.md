---
blogpost: true
blog_title: "Accelerating GEMM with Multicast on MI455X: A Gluon Walkthrough"
date: "08 Dec 2026"
author: "Alexander Weinrauch, Lixun Zhang"
thumbnail: '00-multicast-teaser.png'
tags: "Performance, AI/ML, Compiler, Optimization"
category: "Software tools & optimizations"
target_audience: "GPU kernel developers and ML compiler engineers"
key_value_propositions: "Learn how Gluon exposes workgroup clusters and multicast to reduce redundant memory traffic and improve GEMM throughput through tensor layouts and synchronization."
language: English
myst:
    html_meta:
        "author": "Alexander Weinrauch, Lixun Zhang"
        "description lang=en": "Learn when to try multicast on MI455X and how to adapt a Gluon kernel, with a BF16 GEMM case study showing up to 12% higher throughput."
        "keywords": "Triton, Gluon, Workgroup-Cluster, multi-CTA, multicast, shared memory, layouts"
        "vertical": "Developers"
        "amd_category": "Developer Resources"
        "amd_asset_type": "Blog"
        "amd_technical_blog_type": "Tools, Features, and Optimizations"
        "amd_blog_hardware_platforms": "Instinct GPUs"
        "amd_blog_development_tools": "ROCm Software, Open-Source Tools"
        "amd_blog_applications": "AI Inference, AI Training"
        "amd_blog_topic_categories": "Software & Ecosystem"
        "amd_blog_authors": "Alexander Weinrauch, Lixun Zhang"
        "property=og:locale": "en_US"
---

<!---
Copyright (c) 2026 Advanced Micro Devices, Inc. (AMD)

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
--->

# Accelerating GEMM with Multicast on MI455X: A Gluon Walkthrough

In tiled matrix multiplication (GEMM), neighboring workgroups often load the same input tile.
Even when these loads hit in L2, the cache sends the same data to each workgroup.
AMD Instinct MI455X GPUs support workgroup clusters and multicast loads, which let workgroups share the transfer from L2 to a Shader Engine.

In this walkthrough, you'll use Triton's experimental Gluon language to adapt [AITER's compute-bound bfloat16 (BF16) GEMM](https://github.com/ROCm/aiter/blob/ab20344c453da3b35b33f6f422447021d318f949/aiter/ops/triton/_gluon_kernels/gfx1250/gemm/basic/gemm_a16w16.py) for multicast.
You'll identify which workgroups reuse each input tile, express that reuse with Gluon layouts, and use a cluster barrier to help matching load requests arrive together.

In our tests, a 4x4 workgroup cluster increased throughput by 8.2–12.0% at two square GEMM sizes, reaching 2893 TFLOPS.
Each workgroup retained its 256x256 output tile and local matrix computation.
You can use the [standalone example](https://github.com/ROCm/triton/blob/aweinrau/gluon-bf16-multicast-blog/third_party/amd/python/examples/gluon/bf16_gemm_multicast.py) to compare throughput across cluster sizes for your own GEMM shapes, then use L2 hit and miss counts to check whether multicast reduces repeated cache accesses.

## Reuse Across a 4x4 Tile

For a matrix multiplication $C_{M\times N} = A_{M\times K} B_{K\times N}$, a workgroup typically computes one output tile and iterates over K.
At each step, it loads an A tile and a B tile, multiplies them, and accumulates into an FP32 output tile.

Our configuration uses a 256x256 output tile per workgroup and advances through K in steps of 64.
Each K step needs a 256x64 A tile and a 64x256 B tile.
With BF16 inputs, each operand tile contains 32 KiB of data.

In a 4x4 arrangement, 16 workgroups cover a 1024x1024 output tile.
The tile diagram below highlights four workgroups in one row that share an A tile and four in one column that share a B tile.

```{figure} ./images/02-cluster-tile-reuse.png
---
align: center
alt: >-
  A four-by-four grid of output tiles, with workgroup ID equal to the row plus four times the column.
  The green row shares A2 across workgroups 2, 6, 10, and 14; the blue column shares B1 across workgroups 4, 5, 6, and 7.
---

The highlighted row reuses A2, and the highlighted column reuses B1.
Their intersection, workgroup 6, computes its own 256x256 output tile using both shared operands.
The workgroup IDs follow the cluster layout introduced below.
```

Together, these workgroups need four distinct A tiles and four distinct B tiles per K step, for a total of 256 KiB of unique input data.
Each of the 16 workgroups loads two operand tiles, so they collectively request 32 tiles, or 1 MiB.
Every input tile is requested by four workgroups, each of which uses it to compute a different output tile.
This pattern repeats as all 16 workgroups advance through the same K dimension.

Multicast can take advantage of this reuse by sharing part of the transfer path between workgroups that load the same tile.

## Workgroup Clusters and the MI455X Memory Transfer Path

A workgroup executes on a Workgroup Processor (WGP).
Its waves use registers for computation and share the WGP's Local Data Share (LDS) memory.
In our GEMM, the Tensor Data Mover (TDM) moves input tiles asynchronously from global memory to LDS.
The operands are then read into registers for Wave Matrix Multiply-Accumulate (WMMA) instructions.
This software pipeline hides memory latency by letting TDM load a future K tile while WMMA computes with an earlier one.

WGPs are grouped into Shader Engines (SEs), with 16 WGPs per SE on MI455X.
A cluster contains up to 16 workgroups (members) that execute concurrently within one SE, with hardware support for synchronization between them.
Each member of the same cluster runs on a different WGP, so our 16-workgroup cluster uses all 16 WGPs in one SE.
Multiple smaller clusters can share an SE when resources, such as registers and LDS, permit.
This placement supports multicast and synchronization through cluster barriers within one SE.

The shared L2 cache sits between high-bandwidth memory (HBM) and the SEs.
Without multicast, it sends a separate response for each workgroup's load.
Even when repeated loads hit in L2, their responses still carry duplicate data from L2 to the SE.
With multicast, matching requests from workgroups in the same cluster can be combined before accessing L2.
Each combined request therefore produces one L2 access instead of a separate access for every participating workgroup.
As the hierarchy diagram below shows, L2 can then send one shared response to the SE, which broadcasts the data to the participating WGPs.
Sharing the response reduces traffic on the return path as well.
HBM traffic and the amount of data delivered to each workgroup's LDS stay the same.
Each workgroup owns its LDS allocation and cannot directly access another member's LDS.

```{figure} ./images/01-device-hierarchy.png
---
align: center
alt: >-
  Conceptual MI455X hierarchy showing HBM, shared L2, and two Shader Engines.
  One Shader Engine contains a cluster with two detailed WGPs separated by an ellipsis representing up to 16 workgroups.
  Another Shader Engine contains other clusters.
  Each detailed WGP has four SIMD32 units, TDM, and local LDS.
  Matching requests from a cluster combine before accessing L2, and a shared response returns to the Shader Engine.
  HBM traffic is unchanged.
---

The cluster's workgroups occupy distinct WGPs within one Shader Engine.
Matching requests can combine before accessing L2, allowing one L2 access and a shared response to that SE, while each workgroup retains its own LDS allocation.
```

In the 4x4 example, combining all four requests for each shared tile reduces the operand payload sent from L2 to the SE from 1 MiB to 256 KiB per K step.
This can reduce traffic on that path by 75%.
The actual saving depends on how many requests the hardware combines.
The aggregate operand payload written into the 16 local LDS allocations is still 1 MiB, and every workgroup performs the same LDS reads and WMMA operations as before.
The benefit comes only from sharing delivery of those inputs across WGPs.

Gluon expresses this distribution through tensor layouts within Triton's tile-based single-program, multiple-data (SPMD) model.
A layout describes how elements are distributed across registers, lanes, waves, and now also workgroups of the same cluster (members).
The API uses the following names:

| Triton Concept | MI455X Concept |
| --- | --- |
| Warp | Wavefront |
| CTA | Workgroup |
| CGA / Multi-CTA | Workgroup cluster |

With Multi-CTA enabled, each logical tensor tile spans all workgroups in one cluster, and the layout assigns elements to each member.

The snippets below target CDNA5 (`gfx1250`) and illustrate the AITER cluster adaptation.
They assume familiarity with Gluon; [From Naive to Near-Peak: Building High-Performance GEMM Kernels with Gluon](../gluon-gemm-tutorial/README.md) provides an introduction.

## Mapping the GEMM to a Cluster

We keep AITER's per-workgroup tile, wave distribution, and software-pipelined loop structure, but extend its layouts across the cluster.
The output layout determines which C elements each workgroup owns.
The partition of C determines which workgroups share A and B.
We use the same workgroup distribution in the TDM shared-memory layouts so each workgroup receives the operands its WMMA instructions need.

### Distribute the Output Tile

The accumulator represents the full 1024x1024 cluster tile, split into 256x256 partitions.
Its `cga_layout` assigns those partitions using one basis per workgroup-ID bit:

```python
# Workgroup-ID bits 0 and 1 select M.
# Workgroup-ID bits 2 and 3 select N.
cga_c = [[1, 0], [2, 0], [0, 1], [0, 2]]
```

These bases describe workgroup coordinates within the 4x4 arrangement, rather than element offsets in the matrix.
The low two workgroup-ID bits choose M, and the next two choose N.

For example, workgroup 6 has binary ID `0110`, so its M coordinate is 2 and its N coordinate is 1.
Within the logical cluster tile, it computes rows 512–767 and columns 256–511 of C.
Adding the cluster tile's origin gives the corresponding global coordinates.

We attach `cga_c` to the WMMA layout, which combines this workgroup split with the element distribution inside each workgroup.
The kernel indexes logical cluster-wide coordinate tensors; the compiler maps them to the workgroups through the layout.
Both dot operands use the WMMA layout as their parent:

```python
import triton.experimental.gluon.language as gl

wmma_layout = gl.amd.AMDWMMALayout(
    version=3,
    transposed=True,
    warp_bases=[[0, 1], [1, 0]],  # four warps per workgroup
    instr_shape=[16, 16, 32],
    cga_layout=cga_c,
)

operand_a = gl.DotOperandLayout(
    operand_index=0, parent=wmma_layout, k_width=8,
)
operand_b = gl.DotOperandLayout(
    operand_index=1, parent=wmma_layout, k_width=8,
)
```

The `warp_bases` and `instr_shape` describe the computation within a workgroup, while `cga_layout` adds the distribution across workgroups.
Expanding the logical accumulator to 1024x1024 therefore preserves each workgroup's 256x256 register tile.
The cluster increases the area covered by one logical program without increasing the matrix computation assigned to each member.

### Replicate the Input Tiles

A's coordinates are `(M, K)`, so moving across output columns changes N without changing the A tile we need.
Its layout keeps the M split and zeros the N-selecting bases:

```python
cga_a = [[1, 0], [2, 0], [0, 0], [0, 0]]
```

B's coordinates are `(K, N)`, so moving down output rows changes M without changing the B tile:

```python
cga_b = [[0, 0], [0, 0], [0, 1], [0, 2]]
```

A zero basis expresses replication: flipping the corresponding workgroup-ID bit leaves the tensor coordinates unchanged.
For A, workgroup IDs 0, 4, 8, and 12 share one logical operand partition; for B, workgroup IDs 0, 1, 2, and 3 share one partition.

`DotOperandLayout` derives these layouts from the parent accumulator layout automatically.
It zeros the parent output dimension that becomes K in the operand's coordinate system: N for A and M for B.
We will use the same `cga_a` and `cga_b` distributions for the shared-memory layouts.

These zero bases are the information Triton needs to identify multicast groups.
They represent multiple workgroups holding the same logical elements, with a separate physical copy in each workgroup's storage.
The shared-memory layouts must carry the same distribution as the dot operands so that a multicast load populates the local buffers expected by the computation.

### Connect TDM Loads to WMMA Operands

The dataflow diagram below traces an input tile through AITER's kernel.
TDM loads the tile into LDS, then the workgroup reads it into operand registers for WMMA to consume it.
We need to preserve the workgroup partition along that path.

```{figure} ./images/03-gemm-dataflow.png
---
align: center
alt: >-
  GEMM input tiles move from global memory through TDM into each workgroup's buffered LDS, then through LDS reads into operand registers and WMMA computation.
  Multicast shares the L2-to-SE part of the input transfer; LDS reads and WMMA computation remain local to each workgroup.
---

Each workgroup follows this path for successive K tiles and accumulates its output in FP32.
Multicast shares the L2-to-SE portion of the input transfer.
```

For A stored as `(M, K)`, we use its operand workgroup layout directly:

```python
shared_a = gl.PaddedSharedLayout.with_identity_for(
    [[64, 8]],
    [1024, 64],
    [1, 0],
    cga_a,
)
```

Here, `[1024, 64]` is the logical cluster shape, and `[1, 0]` makes K the contiguous dimension.
The padding pair `[[64, 8]]` inserts eight padding elements after every 64 tensor elements in local storage.
This avoids bank conflicts during LDS reads.
With `cga_a`, this gives each workgroup a padded 256x64 tile, replicated across the four N coordinates.

In the example AITER GEMM configuration, the weight matrix is stored as `(N, K)` and transposed for the multiplication.
B's shared-memory coordinates therefore differ from its WMMA operand coordinates, so we swap the workgroup bases to follow the storage order:

```python
shared_b = gl.PaddedSharedLayout.with_identity_for(
    [[64, 8]],
    [1024, 64],
    [1, 0],
    [[n, k] for k, n in cga_b],
)
```

After loading, a shared-memory descriptor permutation presents B as `(K, N)` to the dot operand layout.
The permutation changes the logical view of the local tile; it does not transfer data between workgroups.
For other transpose combinations, apply the same coordinate change to the workgroup bases.

Padding follows the local tile size.
If a padding interval depends on a dimension expanded for the cluster, compute it from the per-workgroup size.
This preserves the local storage pattern.

The loads themselves use the usual TDM calls:

```python
gl.amd.gfx1250.tdm.async_load(a_desc, [0, 0], a_buffer)
gl.amd.gfx1250.tdm.async_load(b_desc, [0, 0], b_buffer)
```

These snippets assume the descriptors are already positioned at the current cluster tile and K step, so `[0, 0]` adds no further offset.
The pipeline advances their positions with `tdm.update_tensor_descriptor` as it moves through K.
The descriptor origin identifies the logical tile, and the shared layout supplies each workgroup's partition within it.
This is why the source can use the same load call for the whole cluster while the lowering computes the addresses and multicast mask for each member.

### Configure the Cluster Launch

Gluon's launch wrapper still takes tile sizes in per-workgroup units:

```python
BLOCK_M = 256
BLOCK_N = 256
CTAS_M = 4
CTAS_N = 4
```

It multiplies them by the cluster dimensions to get the logical tile size used for the grid:

```python
cluster_m = BLOCK_M * CTAS_M
cluster_n = BLOCK_N * CTAS_N
num_ctas = CTAS_M * CTAS_N

grid = (
    triton.cdiv(M, cluster_m) * triton.cdiv(N, cluster_n),
    1,
)
```

The kernel launch wrapper exposes `num_ctas=16` to define the number of workgroups per cluster, which must match the number of workgroups in the layouts.
Both pieces are needed: the launch establishes the cluster size, and the layouts specify how its members partition or replicate each tensor.
The grid counts cluster tiles, so `gl.program_id(0)` returns the cluster index along axis 0.

For an 8192x8192 output, the single-workgroup configuration has 32x32 logical tiles, while the 4x4 cluster arrangement has 8x8 (cluster) tiles containing 16 workgroups each.
Both cover the same 1024 workgroup-sized output partitions.
Each workgroup traverses the full K dimension for its partition, so there is no reduction of partial sums across the cluster.

## From Operand Layouts to Multicast Masks

Neither the TDM calls nor the layouts above specify an explicit multicast argument.
The compiler derives that information from the replicated operand layouts.
For each load, it generates the mask required by the hardware instruction.

### Derive the Multicast Mask

The program needs to tell the hardware which members are part of the same memory load.
This is done via a workgroup membership bit mask, with one bit set for each member of the group.

For a TDM global-to-local load, Triton finds the workgroup-ID bits that leave the descriptor's shared-layout coordinates unchanged.
These are the free variable bits of the `block` input in the compiler's linear-layout representation.
For A in our 4x4 cluster, bits 2 and 3 are free; for B, bits 0 and 1 are free.
These directly describe the 4x4 reuse pattern across rows and columns as shown above.

The compiler turns those free bits into group membership patterns.
Starting with workgroup 0 gives:

| Operand | Free workgroup-ID bits | Members | Mask |
| --- | --- | --- | --- |
| A | 2, 3 | 0, 4, 8, 12 | `0x1111` |
| B | 0, 1 | 0, 1, 2, 3 | `0x000f` |

The free-bit list refers to bits of a workgroup ID; the multicast mask has one bit per workgroup.
A's free bits 2 and 3 generate IDs 0, 4, 8, and 12, so the compiler sets those four positions in the mask to produce `0x1111`.

For workgroup 6, we keep its M coordinate fixed at 2 when finding the A group and its N coordinate fixed at 1 when finding the B group.
That produces `{2, 6, 10, 14}` with mask `0x4444` for A, and `{4, 5, 6, 7}` with mask `0x00f0` for B.
The lowering obtains these masks by shifting the workgroup-0 pattern according to the ID bits that are not free.
For A, clearing the free bits leaves `6 & 0b0011 = 2`, giving `0x1111 << 2 = 0x4444`.
For B, it leaves `6 & 0b1100 = 4`, giving `0x000f << 4 = 0x00f0`.
The mask diagram below shows how the row and column from the earlier tile-reuse diagram map to the two masks for workgroup 6.
Each workgroup in the highlighted row corresponds to a set bit in the A mask, and each workgroup in the highlighted column corresponds to a set bit in the B mask.

```{figure} ./images/04-layout-to-multicast-mask.png
---
align: center
alt: >-
  Two panels derive multicast groups for workgroup 6 at output-tile coordinates M equals 2 and N equals 1.
  For A, the N-selecting workgroup-ID bits vary, selecting workgroups 2, 6, 10, and 14 and multicast mask 0x4444.
  For B, the M-selecting bits vary, selecting workgroups 4, 5, 6, and 7 and multicast mask 0x00f0.
  The mask displays bit 15 on the left and bit 0 on the right, with one set bit per participating workgroup.
---

Workgroup 6 belongs to both operand groups.
For each operand, the zero bases determine which ID bits can vary, and the resulting IDs select the set bits in the multicast mask.
```

Triton places the resulting 16-bit workgroup membership mask in the TDM instruction's descriptor.
The load destination remains the issuing workgroup's local LDS allocation and every member still dispatches a separate TDM instruction.
The compiler also rewrites ordinary pointer-based loads and asynchronous copies into their corresponding multicast variants using the same layout information.

The hardware can combine up to five requests, but Gluon's groups have power-of-two sizes, which limits them to four workgroups.
Each free ID bit doubles the group size, so the compiler keeps at most two free bits and splits larger replicated sets into subgroups of four.
Using more than four workgroups along a cluster dimension does not increase multicast bandwidth savings along that dimension.
Therefore cluster sizes like 4x4 are more efficient than 16x1 for GEMMs.

### Combine Matching Requests

Group membership alone does not guarantee that requests combine before accessing L2.
Each workgroup issues its own TDM loads.
The hardware can combine matching requests from the SE when they arrive close enough together, then issue the combined request to L2.
To share a response, requests for the same data must come from the same cluster, and each requesting workgroup's ID must be included in the multicast mask.
The requests must have matching multicast masks and arrive within the combining window.
L2 sends the response once to the SE, which broadcasts it to the participating workgroups' local LDS destinations.
Requests that miss the window require a separate L2 access and response.
Keeping cluster members at similar points in the loop makes shared transfers more likely.

## Aligning K-Loop Iterations with a Cluster Barrier

Consider workgroups 2, 6, 10, and 14, which share an A tile at each K step.
Their multicast masks match throughout the loop, but their requested addresses match only when they load the same K tile.
If workgroup 6 runs ahead, the combining window for its request may close before the other three request the same tile.
The layouts still describe the right sharing group, but the requests miss the opportunity to combine.

A cluster barrier can limit this drift.
The measured kernel uses one in the K loop to keep workgroups, and the waves within them, in roughly the same K iteration.
Gluon exposes it as an arrive/wait pair:

```python
gl.amd.gfx1250.cluster.arrive()
gl.amd.gfx1250.cluster.wait()
```

`arrive()` signals the workgroup's arrival, and `wait()` waits until every workgroup in the cluster has arrived.
For our 4x4 cluster, this synchronizes all 16 workgroups, even though each A or B multicast group contains only four.

The split form allows work between arrival and waiting.
In the Gluon example kernel, an initial arrival starts the first phase after the prologue.
Each main-loop iteration waits before executing its WMMA and issuing the next A/B loads, then signals the next phase after updating the descriptors.
The local TDM wait, LDS reads, and buffer-index updates run between that arrival and the next cluster wait.
A final wait immediately after the main loop completes the last phase before the remaining computation and pipeline drain.

```python
# After the prologue, before the main loop.
if gl.num_ctas() > 1:
    gl.amd.gfx1250.cluster.arrive()
for _ in range(num_k_tiles - NUM_BUFFERS - 1):
    if gl.num_ctas() > 1:
        gl.amd.gfx1250.cluster.wait()
    accumulator = gl.amd.gfx1250.wmma(cur_a, cur_b, accumulator)
    gl.amd.gfx1250.tdm.async_load(a_desc, [0, 0], a_buffer.index(load_idx % NUM_BUFFERS))
    gl.amd.gfx1250.tdm.async_load(b_desc, [0, 0], b_buffer.index(load_idx % NUM_BUFFERS))
    # Advance a_desc and b_desc to the next K tile.
    ...
    if gl.num_ctas() > 1:
        gl.amd.gfx1250.cluster.arrive()
    gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 2) * 2)
    # Read the next operands from LDS and advance the buffer indices.
    ...
if gl.num_ctas() > 1:
    gl.amd.gfx1250.cluster.wait()
# Continue with the remaining computation and pipeline drain.
```

The cluster barrier improves request timing; it neither guarantees that requests combine nor replaces local synchronization.
For this GEMM, removing it preserves correctness as long as the existing local synchronization (TDM wait) is kept.

## Measuring the Cluster GEMM

We compare the 4x4 cluster adaptation against the original single-workgroup AITER BF16 GEMM on MI455X at two square GEMM sizes.

### Evaluation Setup

The experimental cluster kernel and [AITER's single-workgroup baseline](https://github.com/ROCm/aiter/blob/ab20344c453da3b35b33f6f422447021d318f949/aiter/ops/triton/_gluon_kernels/gfx1250/gemm/basic/gemm_a16w16.py) were evaluated with a compiler based on Triton commit [`2a514c0f887b`](https://github.com/ROCm/triton/commit/2a514c0f887bf2cab52feee681eab94a797e0cdb).

We used the following kernel settings:

| Setting | Value |
| --- | --- |
| Input and output data type | BF16 |
| Accumulator data type | FP32 |
| GEMM dimensions (M = N = K) | 8192, 16384 |
| Output tile per workgroup | 256x256 |
| K tile | 64 |
| LDS buffers (pipeline depth) | 4 |
| Waves per workgroup | 4 |
| Cluster shapes | 1x1 baseline, 4x4 cluster |
| Cluster synchronization | Cluster barrier in the K loop for the 4x4 configuration |

We kept the per-workgroup tile, wave count, and pipeline depth fixed.
The matrix arithmetic and the amount of operand data delivered to each workgroup stay the same.
Timing uses Triton's GPU-event benchmark with preallocated output and L2 cleared before each measured sample.
Throughput is computed as `2 * M * N * K` divided by execution time.

### GEMM Throughput Results

The throughput chart below shows that the 4x4 cluster improves on the single-workgroup baseline at both sizes, with the larger relative gain at M=N=K=8192.

```{figure} ./images/06-bf16-throughput.png
---
align: center
alt: >-
  BF16 GEMM throughput on MI455X. At M=N=K=8192, the single-workgroup baseline
  reaches 2583 TFLOPS and the 4x4 cluster reaches 2893 TFLOPS, a 12.0 percent gain.
  At M=N=K=16384, throughput rises from 2479 to 2682 TFLOPS, an 8.2 percent gain.
---

Throughput for the single-workgroup and 4x4 cluster configurations.
Both use the same per-workgroup tile, wave count, and pipeline depth.
```

| GEMM Shape (M x N x K) | Single Workgroup | 16-Workgroup Cluster | Throughput Gain |
| --- | ---: | ---: | ---: |
| 8192x8192x8192 | 0.425720 ms / 2583 TFLOPS | 0.380 ms / **2893 TFLOPS** | **12.0%** |
| 16384x16384x16384 | 3.547590 ms / 2479 TFLOPS | 3.280 ms / **2682 TFLOPS** | **8.2%** |

The cluster improves throughput at both sizes, saving 45.7 microseconds for the 8192 case and 267.6 microseconds for the 16384 case.

The workgroup cluster variant leaves the arithmetic count and local LDS traffic unchanged, and the software pipeline already hides most of the TDM load latency behind computation.
Since both variants spend little time waiting for memory, reduced traffic alone does not explain the speedup.
We next look at L2 activity and shader cycle counts.

## Relating Cache Activity to Throughput

We profiled the `M = N = K = 8192` configuration with rocprofv3, collecting the L2 hit and miss counters `GL2C_HIT` and `GL2C_MISS`.
Each capture contained ten dispatches; we report medians over those dispatches.
We cleared the 256 MiB L2 before each dispatch, matching the benchmark's behaviour.

| Metric | Single workgroup | 4x4 multicast cluster | Change vs. single workgroup |
| --- | ---: | ---: | ---: |
| Median L2 hit events/dispatch | 62,178,889 | 15,026,323.5 | −75.83% |
| Median L2 miss events/dispatch | 2,635,758 | 2,612,079 | −0.90% |
| Median L2 hit + miss events/dispatch | 64,814,490 | 17,619,682.5 | −72.82% |
| L2 event hit rate | 95.93% | 85.20% | −10.73 pp |
| L2 event miss rate | 4.07% | 14.80% | +10.73 pp |

Event-count changes are relative to the single-workgroup baseline; changes in hit and miss rates are in percentage points (pp).
The hit rate is the median of each dispatch's `GL2C_HIT / (GL2C_HIT + GL2C_MISS)`, and the miss rate is its complement.
Hit, miss, and hit-plus-miss counts are reported medians over all 10 runs.
The counters describe cache-access events over the full dispatch, including output traffic and kernel parameter reads; they do not measure operand traffic alone.
<!-- The summarized measurements are available in the {download}`counter data <./data/bf16-cluster-study.csv>`. -->

### Why the Hit Rate Falls

As the L2 chart below shows, the cluster records about a quarter as many hits as the baseline and nearly the same number of misses.
Total L2 hit-plus-miss events fall by 72.82%.
L2 handles fewer repeated accesses.

Hit events alone fall by 75.83%, slightly more than the 75% reduction expected from combining four requests into one.
These percentages describe different quantities.
For example, four independent requests to the same address could produce one miss and three hits, while a combined request produces one miss and no hits.
In that example, total events fall by 75% and hits fall by 100%.
Our full-dispatch counters also include traffic outside the multicast operand loads, so their reduction is not an exact measurement of operand multicast efficiency.

```{figure} ./images/05-bf16-l2-traffic.png
---
align: center
alt: >-
  L2 hit, miss, and total event counts for the AITER-derived 8192-cubed BF16 GEMM.
  Each metric is normalized to its single-workgroup median of 100 percent.
  The 4x4 cluster retains 24.17 percent of hit events, 99.10 percent of miss events, and 27.18 percent of total events.
  Its event hit rate falls from 95.93 to 85.20 percent.
---

Each metric is normalized independently to its single-workgroup median.
The cluster eliminates roughly three quarters of L2 hits while leaving misses nearly unchanged.
The total uses the reported median of per-dispatch hit-plus-miss counts, rather than a sum of the two marginal medians.
```

This shows why cache hit rate alone is a poor measure of multicast's benefit.
A high hit rate can reflect repeatedly serving the same inputs, and combining those requests can reduce cache work while lowering that rate.
Here, the counts show fewer repeated L2 accesses, with little change in misses.

The event reduction is consistent with the expected savings from shared L2-to-SE transfers, but these counters do not directly measure bytes on that path.
To investigate why a compute-bound kernel also runs faster, we next compare cycle counts and execution time.

## Effective Shader Clock and the Power Hypothesis

Lower memory-system activity may leave more of the device's power budget available for computation.
This could allow the shaders to run at a higher clock.
To investigate that possibility, we collected Advanced Thread Trace data with rocprofv3 after 600 warmup iterations to reduce startup effects.

| Measurement | Multicast relative to single workgroup |
| --- | ---: |
| Shader cycle count | +1.54% |
| Runtime | −2.64% |
| Inferred effective shader clock | Approximately +4.3% |

These measurements show that runtime decreased by 2.64%, while the cycle count increased by 1.54%.
This means that our effective clock speed needs to be around 4% higher to explain the runtime difference.
Note that those numbers do not directly reflect our benchmark numbers since profiling adds additional overhead and might influence the power budget.
Still they provide very strong evidence that a large part of the speedup comes from freeing up power budget.

## Summary

In AITER's BF16 GEMM, each row of our 4x4 cluster reused one A tile and each column reused one B tile at every K step.
We expressed that pattern in Gluon layouts so the compiler could generate the multicast masks, then added a cluster barrier to help matching load requests reach L2 at about the same time.
On MI455X, the 4x4 cluster improved throughput by 8.2–12.0% over the single-workgroup baseline across the two square GEMM sizes we tested, with each workgroup still computing a 256x256 output tile.

When you find similar reuse in your own GEMM kernel, use the [standalone example](https://github.com/ROCm/triton/blob/aweinrau/gluon-bf16-multicast-blog/third_party/amd/python/examples/gluon/bf16_gemm_multicast.py) to compare cluster shapes against a single-workgroup baseline, and check absolute L2 hit and miss counts alongside throughput.
At `M = N = K = 8192`, the cluster reduced the median combined L2 hit and miss count per dispatch by 72.82%.

Once you've used a workgroup cluster to cut redundant loads, follow the tile through LDS in our [LDS optimization guide](../mi450-lds-optimization/README.md) to see how to keep the matrix cores fed.
If you want to see what else workgroups can do together, our [MI450 attention decode guide](../gluon-attention-decode-mi450/README.md#parallelize-with-split-k) walks through using Multi-CTA to combine split-K partial results inside a single kernel.
In future ROCm Blogs walkthroughs, we'll explore more ways to use Multi-CTA to speed up Triton and Gluon kernels on MI455X GPUs.

## Additional Resources

- [From Naive to Near-Peak: Building High-Performance GEMM Kernels with Gluon](../gluon-gemm-tutorial/README.md)
- [Attention Decode on AMD MI450 GPUs: A Gluon Kernel Optimization Guide](../gluon-attention-decode-mi450/README.md)
- [A Deep Dive into LDS Optimizations on AMD Instinct MI450 GPUs](../mi450-lds-optimization/README.md)
- [Gluon Programming Guide](https://triton-lang.org/main/gluon/index.html)
- [AMD Gluon Kernel Examples](https://github.com/triton-lang/triton/tree/main/third_party/amd/python/examples/gluon)

## Disclaimers

The information presented in this document is for informational purposes only and may contain technical inaccuracies, omissions, and typographical errors.
The information contained herein is subject to change and may be rendered inaccurate for many reasons, including but not limited to product and roadmap changes, component and motherboard version changes, new model and/or product releases, product differences between differing manufacturers, software changes, BIOS flashes, firmware upgrades, or the like.
Any computer system has risks of security vulnerabilities that cannot be completely prevented or mitigated.
AMD assumes no obligation to update or otherwise correct or revise this information.
However, AMD reserves the right to revise this information and to make changes from time to time to the content hereof without obligation of AMD to notify any person of such revisions or changes.
THIS INFORMATION IS PROVIDED ‘AS IS.”
AMD MAKES NO REPRESENTATIONS OR WARRANTIES WITH RESPECT TO THE CONTENTS HEREOF AND ASSUMES NO RESPONSIBILITY FOR ANY INACCURACIES, ERRORS, OR OMISSIONS THAT MAY APPEAR IN THIS INFORMATION.
AMD SPECIFICALLY DISCLAIMS ANY IMPLIED WARRANTIES OF NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR ANY PARTICULAR PURPOSE.
IN NO EVENT WILL AMD BE LIABLE TO ANY PERSON FOR ANY RELIANCE, DIRECT, INDIRECT, SPECIAL, OR OTHER CONSEQUENTIAL DAMAGES ARISING FROM THE USE OF ANY INFORMATION CONTAINED HEREIN, EVEN IF AMD IS EXPRESSLY ADVISED OF THE POSSIBILITY OF SUCH DAMAGES.
AMD, the AMD Arrow logo, and combinations thereof are trademarks of Advanced Micro Devices, Inc.
Other product names used in this publication are for identification purposes only and may be trademarks of their respective companies.
© 2026 Advanced Micro Devices, Inc.
All rights reserved

## Cautionary Statement

This blog may contain forward-looking statements concerning Advanced Micro Devices, Inc. (AMD), which are made pursuant to the Safe Harbor provisions of the Private Securities Litigation Reform Act of 1995. Forward-looking statements are commonly identified by words such as "would," "may," "expects," "believes," "plans," "intends," "projects" and other terms with similar meaning. Investors are cautioned that any forward-looking statements in this blog are based on current beliefs, assumptions and expectations, speak only as of the date of this blog and involve risks and uncertainties that could cause actual results to differ materially from current expectations. Such statements are subject to certain known and unknown risks and uncertainties, many of which are difficult to predict and generally beyond AMD's control, that could cause actual results and other future events to differ materially from those expressed in, or implied or projected by, the forward-looking information and statements. Investors are urged to review in detail the risks and uncertainties in AMD’s Securities and Exchange Commission filings, including but not limited to AMD’s most recent reports on Forms 10-K and 10-Q.

AMD does not assume, and hereby disclaims, any obligation to update forward-looking statements made in this blog, except as may be required by law.
