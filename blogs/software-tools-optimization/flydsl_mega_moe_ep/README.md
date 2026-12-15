---
blogpost: true
blog_title: "FlyDSL MegaMoE EP Kernel on AMD Instinct MI355X: Fusing Communication and Compute in One FlyDSL Kernel"
date: "15 Dec 2026"
author: "Bin Ding, Felix Li, Guoliang Hu, Yaowu Xiong, Lirong Zhang, Yanbo Shao, Xinger Zhu, Dai Yan, Jiahao Zhou, Hattie Wu, Lingpeng Jin, Carlus Huang, Gilbert Lei, Zhong Cai, Peng Sun, Emad Barsoum"
thumbnail: 'flydsl-megamoe-thumbnail.jpg'
tags: "AI/ML, Optimization"
category: "Software tools & optimizations"
target_audience: "GPU kernel developers and LLM inference engineers"
key_value_propositions: "MegaMoE EP in AITER takes a different approach on AMD Instinct™ MI355X GPUs. Dispatch, GEMM1, GEMM2, the return path and the combine run inside one FlyDSL kernel per GPU, and the kernels on all GPUs cooperate by writing directly to peer GPU memory. Communication and compute are scheduled together at the granularity of a tile, a row and a token."
language: English
myst:
    html_meta:
        "author": "Bin Ding, Felix Li, Guoliang Hu, Yaowu Xiong, Lirong Zhang, Yanbo Shao, Xinger Zhu, Dai Yan, Jiahao Zhou, Hattie Wu, Lingpeng Jin, Carlus Huang, Gilbert Lei, Zhong Cai, Peng Sun, Emad Barsoum"
        "description lang=en": "FlyDSL MegaMoE EP fuses dispatch, GEMM1, GEMM2, the return path and the combine into one FlyDSL kernel per GPU on AMD Instinct MI355X."
        "keywords": "FlyDSL, MegaMoE, Mixture-of-Experts, expert parallelism, AITER, MoRI, DeepSeek-V4.1-Flash, ROCm, AMD Instinct MI355X, LLM inference, decode, prefill"
        "vertical": "AI, Developers"
        "amd_category": "Developer Resources"
        "amd_asset_type": "Blog"
        "amd_technical_blog_type": "Tools, Features, and Optimizations"
        "amd_blog_hardware_platforms": "Instinct GPUs"
        "amd_blog_development_tools": "ROCm Software"
        "amd_blog_applications": "AI Inference"
        "amd_blog_topic_categories": "Enterprise & Data Center Trends"
        "amd_blog_authors": "Bin Ding, Felix Li, Guoliang Hu, Yaowu Xiong, Lirong Zhang, Yanbo Shao, Xinger Zhu, Dai Yan, Jiahao Zhou, Hattie Wu, Lingpeng Jin, Carlus Huang, Gilbert Lei, Zhong Cai, Peng Sun, Emad Barsoum"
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

# FlyDSL MegaMoE EP Kernel on AMD Instinct MI355X: Fusing Communication and Compute in One FlyDSL Kernel

Mixture-of-Experts (MoE) layers account for a large share of the cost of serving today's large language
models. With expert
parallelism (EP), each GPU holds a slice of the experts, so every MoE layer has to move token rows to the GPUs
that own their experts, run two GEMMs there, and move the results back. In a conventional implementation these
are separate steps: the GPUs wait for the transfers, then compute, then wait again.

MegaMoE EP in [AITER](https://github.com/ROCm/aiter) takes a different approach on AMD Instinct™ MI355X GPUs.
Dispatch, GEMM1, GEMM2, the return path and the combine run inside **one FlyDSL kernel per GPU**, and the
kernels on all GPUs cooperate by writing directly to peer GPU memory. Communication and compute
are scheduled together at the granularity of a tile, a row and a token.

In this blog, you will see:

- how one kernel fuses cross-GPU communication with the GEMMs, and which MI355X features it relies on;
- how a model's shared expert can be fused into the same kernel;
- the main optimizations, grouped by the hardware effect they address;
- measured results against the non-fused path for decode and prefill shapes, using DeepSeek-V4.1-Flash as
  the example model;
- where the remaining time goes, compared with bounds measured on the same hardware.

All numbers below come from the test configuration in the [Disclaimers](#disclaimers) section. Results are
based on specific test configurations and may vary.

## The Problem: An MoE Layer Is a Distributed Program

For one MoE layer on 8 GPUs (EP8), each GPU ("rank") must:

1. quantize its token rows and decide, from the top-k expert ids, which rank owns each route;
2. tell every destination how many rows to expect per expert, so the destination can lay out its work;
3. send the rows;
4. run GEMM1 (the gate and up projections) on the rows it received,
   apply the activation, and requantize;
5. run GEMM2 (the down projection);
6. send each result row back to the rank that owns the token;
7. sum the top-k weighted results per token.

The reference "staged" path in AITER runs this as a small number of kernels with full synchronization between
them. It is simple and robust, but at decode batch sizes a large part of every layer is spent waiting: for
counts, for rows, for the last GEMM1 tile, for the last return row.

The fused path removes those global waits. The rest of this blog describes the large-input kernel (513 or
more rows per rank by default; the cut-over is tuned per layout); a small-input kernel with the same ideas
serves smaller calls and is summarized later.

The kernels are generated from a layout: number of ranks, experts per rank, model and intermediate
dimensions, top-k, quantization and activation. The fused routes currently serve DeepSeek-V4-Pro (EP8),
DeepSeek-V4.1-Flash (EP2, EP4 and EP8, including layouts with EPLB redundant experts), Kimi-K2.6 (EP8) and
MiniMax-M3.1 (EP4, small-input route), each with its own tune; any other layout or call takes the staged
path. The mechanisms below are common to all of them. Where a concrete shape helps, we use the EP8
DeepSeek-V4.1-Flash layout as the running example, and the measurements at the end are for that model.

## One Kernel, 256 Workgroups, Three Roles

An MI355X has 8 XCDs of 32 compute units (CUs) each. The large-input kernel launches exactly 256 workgroups,
one per CU, each with 8 waves (512 threads). For the running example (DeepSeek-V4.1-Flash, EP8) the geometry is:

| Item | Value |
| --- | --- |
| Layout | 8 ranks × 48 experts, model dim 5120, intermediate dim 2304, top-6 |
| GEMM1 tile | 128 rows × 512 gate/up columns, K step 256 (20 steps) |
| GEMM2 unit | 64 or 128 rows × 256 output columns |
| Workgroups | 256 (one per CU), 8 waves each |
| MFMA | scaled 16×16×128, MXFP8 or MXFP4 activations × MXFP4 weights, E8M0 block scales |
| LDS per workgroup | about 154 KiB of the 160 KiB a CU provides |

Thread 0 of each workgroup takes a ticket with one atomic add. Ticket 0 is the **owner** (launch handshake and
plan), the next tickets are **producers** (histogram and row sends), and the rest are **consumers**. The roles
only describe the first phase. Every workgroup ends in the same loop: claim a GEMM1 tile, then GEMM2 units,
then combine blocks. Figure 1 shows how the roles overlap within one rank's kernel.

![Schematic timeline of one rank's kernel. The owner opens the launch gate and builds the plan. Producers build a histogram, send counts and then send rows. Consumers run shared-expert units and presend rows, then start GEMM1 tile by tile. Every workgroup ends in GEMM1, GEMM2 and the combine, while the links carry counts, dispatched rows and return rows.](images/megamoe-roles-timeline.svg)

*Figure 1. Roles inside one rank's kernel. Sends, GEMMs and the combine overlap; no phase waits for the whole
previous phase. The timeline is schematic and not to scale.*

## A Send Is a Store

Every buffer that ranks exchange lives in symmetric memory provided by [MoRI](https://github.com/ROCm/mori)
(Modular RDMA Interface), the ROCm communication framework, and the host passes each kernel a table of
peer-to-peer pointers to the same buffer on every other GPU. MoRI's collective communication object,
[MORI-CCO](https://rocm.github.io/mori/MORI-CCO-GUIDE.html), is designed for this kind of
compute-communication fusion: it provides the communicator, symmetric-memory windows and device-side APIs
that let a GPU kernel address a peer GPU's memory directly. Inside the kernel, sending a token row is a load
of the peer pointer followed by ordinary buffer stores that travel over the GPU-to-GPU links. There is no
separate transport kernel and no host involvement during the layer.

Two details keep the bytes on the links low:

- **A token row is sent once per (token, destination)**, not once per route. Each route adds only an 8-byte
  header: the route weight and a source-map word that GEMM1 uses to gather the row.
- **Return rows are sent quantized**, as 8-bit values with one block scale per 32 values, with the route weight
  already multiplied in. The combine is then a plain sum.

## Arrival Is Signaled per Row, per Tile and per Token

The key to overlapping communication with compute is that nothing waits for "the dispatch" as a whole.

- **Rows.** After a sender's stores have drained, it stamps the launch epoch into a per-row word on the
  destination.
- **GEMM1 tiles.** Each sender adds 1 to a per-tile counter on the destination. A tile is ready when its
  counter equals the number of sends the plan expects for it. A consumer that claims a tile waits only for
  that tile.
- **GEMM2 units.** A unit waits only for the completion counter of the GEMM1 tile that feeds it.
- **Tokens.** The GEMM2 unit that closes a block adds 1 to a per-token counter on the token's home rank. A
  combine wave waits only until its own token has all of its top-k rows.

Counts carry the launch epoch in their upper bits, so a count word is its own "arrived" flag and no separate
handshake is needed for it.

The effect is the overlap shown in Table 1.

*Table 1. What runs concurrently on one rank.*

| Phase | On the links | On the other workgroups |
| --- | --- | --- |
| Before the launch gate | launch words, tagged counts | histogram, state clears, shared-expert GEMM units |
| Plan in flight | rows sent ahead of the plan | shared-expert units |
| Dispatch | rows, headers, tile counters | GEMM1 on every tile that is already complete |
| GEMM1 tail | return rows from workgroups that left GEMM1 early | GEMM1 on the remaining tiles |
| GEMM2 | return rows, token counters | GEMM2, and the combine of tokens that are complete |

Waits are short spin loops on one word by thread 0; the other waves of the workgroup park at a barrier. The
next unit is claimed while the current one finishes, so the claim's round trip is hidden under work the
workgroup is already doing.

## What the Kernel Uses from the MI355X

**Scaled MFMA on MX formats.** Every GEMM uses the scaled 16×16×128 MFMA. Activations are MXFP8 (A8W4) or
MXFP4 (A4W4), weights are MXFP4, and the E8M0 block scales are applied inside the instruction. GEMM1's
epilogue applies the SwiGLU activation and requantizes to MXFP8 in registers, which is exactly GEMM2's input
format, so no BF16 intermediate tensor exists.

**Eight XCDs, eight L2 caches.** A weight slab read by one XCD is cached in that XCD's L2 only. Claim orders
are therefore XCD-aware: the kernel reads the XCD id from a hardware register and gives each XCD one column
stripe of an expert's weights across consecutive tiles, so the stripe is fetched from HBM once per XCD instead
of once per tile.

**Memory scopes and L2 write-back.** On this architecture, a "release" at device scope implies writing back
the dirty L2 of the XCD and waiting for it. Code comments in the kernel put one such release at about 6 µs per
launch. The kernel avoids them: data stores that another CU or GPU must see are issued write-through, drained
with `s_waitcnt`, ordered with a workgroup-scope fence and a barrier, and then announced by a single atomic.
Atomics use the cheapest scope that is correct: LDS inside a workgroup, device-local between CUs, and
cross-GPU only where a peer has to see the value.

**LDS and direct-to-LDS loads.** Activation rows are copied from global memory straight into LDS without a
register hop, two K steps deep. The 128×512 tile uses about 154 KiB of LDS, which is why the large kernel runs
one workgroup per CU.

**Software pipelining in the K loop.** The weights of step k+1 are loaded between the MFMA groups of step k
and stay in flight across the single barrier that ends a step.

## The Small-Input Route

Calls of up to 512 rows per rank (fewer where a layout's tune says the large-input kernel is faster) take a second
kernel with the same structure and three differences. Quantization is fused in as well. Roles are assigned by
workgroup index, with no launch gate. Cross-rank state is double-buffered by launch parity, so a rank can
start the next layer while a peer is still finishing the previous one. Each workgroup builds the plan in its
own LDS, so no plan has to be published.

One plan, computed from the EP-wide row bound that every rank passes, picks the staged, small-input or
large-input route, so all ranks take the same route for a call.

## Fusing the Shared Expert

Some MoE models add a shared expert that every token passes through in addition to its routed experts.
DeepSeek-V4.1-Flash is one of them; its shared expert is in FP8 with 32×32 block scales. Run
separately, it is two more dense GEMM launches per layer on every rank, serialized with the routed MoE call.
With `forward(..., shared_in=...)` the kernel computes it itself and returns `routed + shared`.

**Tiles sized for one workgroup.** The shared expert is cut into GEMM1 and GEMM2 units that one workgroup
runs alone: 64 or 128 rows by 256 or 512 columns, using the same scaled 16×16×128 MFMA with FP8 on both
operands. GEMM1's epilogue applies the clamped SwiGLU and writes the MXFP8 activation in the order GEMM2
reads it.

**Claimed where a workgroup would otherwise wait.** A fused kernel has several windows in which some
workgroups have nothing to do but spin on a word:

| Window | Who is idle | What it claims |
| --- | --- | --- |
| Before the launch gate opens | consumers | shared GEMM1 units |
| After the histogram, until the peers' plans arrive | producers | shared GEMM1 units |
| Before this rank's own plan is ready | consumers | shared GEMM1 units |
| Between a workgroup's routed GEMM1 and GEMM2 (optional) | workgroups that stay in GEMM1 | one shared unit |
| After routed GEMM2, before the combine | everyone | whatever is left |

All of the shared expert's synchronization is rank-local: the claim heads, the per-tile ready flags and the
done words never cross a link.

**XCD-aware claims.** There is one claim head per XCD and per stage. XCD *y* walks the column tiles *y*,
*y* + 8, … over every row tile, so the units that read one slice of the shared weights run on one XCD and
its L2 fetches the slice once. The heads are read first as one batch of loads, so an exhausted head costs no
atomic.

**Visible across XCDs without a release.** The activation and the output rows are stored write-through,
because their readers may run on another XCD. At the end of a launch the heads are rewound with plain stores
and a single release, instead of one release per head.

**The combine waits per token.** Without further care, the combine would wait for the whole shared expert.
Instead, the last shared GEMM2 unit of each row tile sets a per-tile word, and a token's combine waits only
for the tile that covers it. On the busiest rank this lets the combine start before that rank's last shared
unit has finished.

**The schedule follows the routing.** Under skewed routing the links are the scarce resource early in the
layer, so producers skip their shared units and send rows instead; the remaining units run in the tail, where
the busiest rank's early workgroups would otherwise idle. Under uniform routing the consumers ahead of the
gate cover most of the shared expert before the first routed tile is ready. The choice is made per launch,
from the same gate word that carries the send schedule.

**Bit-exact with the dense path.** The tiles round to BF16 at the same four points as the dense sequence
(GEMM1 output, activation input, MXFP8 quantization, GEMM2 output), accumulate in the same order, including
the dense kernel's split-K order, and the combine adds the shared row as `bf16(f32(bf16(sum)) + f32(shared))`,
which is what adding two BF16 tensors gives. In every `shared_in` cell of the runs below, the output was
bit-identical to the result of running the routed kernel and then the separate dense shared expert.

On the small-input route the shared expert is always computed in the kernel. Its GEMM1 units run during the
dispatch wait on CUs (or whole XCDs) that hold no producer, so they do not share an XCD's memory path with
the sends.

## Key Optimizations

Building one kernel was the first step. Most of the speedup on real routing came from scheduling inside it.
Table 2 lists the main techniques; the sections after it explain the ones that mattered most.

*Table 2. Main optimizations in the fused kernels.*

| Area | Technique | Effect it targets |
| --- | --- | --- |
| Dispatch | One row per (token, destination) plus 8-byte route headers | fewer bytes on the links |
| Dispatch | Rows sent before the plan exists | links busy while the plan is computed |
| Dispatch | Rows leave in the order the destination consumes them | GEMM1 starts on complete tiles under skew |
| Dispatch | Per-launch skew gate | uniform routing keeps its faster schedule |
| Protocol | Counts tagged with the launch epoch; no launch handshake | fewer round trips before the first tile |
| Protocol | Launch gate published by a producer from LDS counts | shorter wait at the gate |
| Protocol | One atomic per wave for routes to the same expert | hot experts no longer hold the gate |
| Protocol | Write-through stores, workgroup-scope ordering, one atomic | no L2 write-back per publication |
| GEMM1 | XCD-affine claims by column stripe | weights served from the XCD's L2 |
| GEMM1 | Short, mid and folded tail tiles | no full tile for a padded tail |
| GEMM1 | Claim and tile classification under the last K step | no serial wait at the loop head |
| GEMM1 | Batched claim and prologue loads, first weights issued early | fewer load round trips per tile |
| GEMM1/2 | Leaner epilogues (integer block max, 4-instruction scale, per-lane row decode) | fewer instructions per unit |
| GEMM2 | 128-row units, claim-ahead, class bytes in LDS | half the claims, closes and drains per row |
| GEMM2 | Some workgroups leave GEMM1 early | return rows use links that dispatch left idle |
| Combine | Per-token wait, several waves per token | the last tokens finish sooner |
| Small route | Device-local slot counters, counts before row stores | no cross-GPU atomic per route |
| Small route | Pair units, cached GEMM1 output | one weight read per two tiles; one write-back per tile |
| Small route | K loop unrolled at trace time, weights two steps ahead | real lookahead for weight loads |
| Shared expert | Units claimed in idle windows, per-tile combine wait | no separate dense launches |
| Routing | Large-input kernel from 409 rows, also for EPLB layouts | faster kernel for 409–512 rows |

### Make the Links Carry the Right Rows First

With real routing, a few experts receive many more rows than the average. If rows are sent in token order, a
destination's first GEMM1 tiles wait for rows queued behind rows of other experts.

- **Ordered rows.** Sender workgroups claim, per destination, the next 8 rows of that destination's lowest
  unfinished expert. The claim is a device-local atomic, so nothing crosses a link to coordinate. Rows arrive
  expert by expert, and GEMM1 starts on complete tiles while later rows are in flight.
- **Skew gate.** Ordered sends cost uniform routing a few percent, so each launch decides from its own bucket
  counts which schedule to use. The decision is packed into the launch gate word that every workgroup already
  waits on.
- **Ordered presend for decode.** On a small skewed rank, a few consumer workgroups sort the rows by the
  class of their lowest expert and send them in batches; each row is stamped as soon as its own stores return.

### Keep One Weight Stripe on One XCD

- **XCD-affine claims** for GEMM1, GEMM2 and the shared expert give each XCD one stripe of an expert's weights
  across tiles, so a hot expert's weights are not fetched from HBM once per tile.
- **Pair units** on the small route run the same column of two consecutive tiles of one expert as one
  double-height unit, so the weight stripe is loaded once.
- **128-row GEMM2 units** read the W2 slab once per 128 rows and halve the claims, closes and store drains
  per row.

### Move Atomics and Releases off the Critical Path

- **Launch gate.** One producer workgroup counts all of the rank's routes in LDS and publishes the gate
  itself; the owner's state words are stored write-through instead of behind two release fences. In our
  traces the wait at the gate went from 12–16 µs to about 7 µs per layer.
- **No launch handshake.** Every cross-rank word a launch waits on carries the launch epoch, so the explicit
  ready exchange between ranks is not needed at the decode capacity.
- **Hot experts.** The lanes of a wave that route to the same expert issue one atomic for the group instead
  of one each, so a hot expert's counter does not hold the launch gate.
- **Local counters on the small route.** A route's slot comes from a device-local counter instead of an atomic
  on the destination GPU.
- **Claims under existing waits.** Thread 0 claims the next GEMM1 tile before the last K-step barrier of the
  current one, and the next GEMM2 unit while the peer stores of the current one drain.

### Trim the Instruction-Bound Parts

Outside the K loops, the per-unit work (claim, prologue, epilogue, close) behaves as instruction-throughput
bound: time tracks the number of instructions at about 2.3 ns each in our traces. The epilogues were therefore
shortened instruction by instruction: integer max instead of float compare chains for the block maximum, a
four-instruction E8M0 scale, per-lane decode of the destination row once per unit, and out-of-bounds offsets
instead of per-row branches for invalid rows. Loads that used to be issued one by one behind their own waits
(claim words, source-map words, the first step's weights) are issued in batches.

### Decode-Specific Refinements

At decode sizes a layer takes a few hundred microseconds, so costs of a few microseconds per launch or per
unit matter. The most recent pull request ([#9352](https://github.com/ROCm/aiter/pull/9352)) is a set of such
refinements for the EP8 DeepSeek-V4.1-Flash decode capacity. All of them keep the output bit-exact for a
given route. The effects quoted are from our tests on recorded decode routing unless stated otherwise.

- **Launch gate from LDS counts.** The last producer workgroup counts the rank's routes per expert with LDS
  atomics, sends the counts, makes the send-schedule choice and opens the gate; waiters read the choice from
  the gate word itself. Gate wait: 12–16 µs → about 7 µs.
- **Ordered presend.** On a skewed rank only the last 40–48 consumer workgroups send rows, sorted into 8
  classes by the row's lowest expert at the destination, one or two rows per batch (an FP8 row contains twice as many bytes as an FP4 row). The other consumers go straight to the plan wait.
- **Ordered sends for small launches with the shared expert.** For launches with up to 768 rows per rank, the consumers that send no rows reach GEMM1 as soon as the plan is ready, about 20 µs earlier on uniform routing.
- **Claim under the K loop.** The next tile's claim is issued before the last K-step barrier, and its kind is
  resolved before the epilogue's LDS barrier when its rows have already arrived.
- **Fresh address vectors per unit.** A per-unit opaque zero stops the compiler from hoisting lane address
  vectors out of the persistent loop, where they were spilled and reloaded for every tile.
- **Leaner epilogues.** GEMM1's requantization and GEMM2's row scatter were shortened as described above; on
  the small route the exponent path of the activation and the 1×32 block maximum were tightened as well
  (about 1–2.5 µs per layer).
- **Small route: local counters, counts before rows.** A route takes its slot from a device-local counter;
  only an expert's first 16 routes touch the remote counter. The count and slot are published before the
  token's row stores so they do not wait behind them (A8W4: about 7 µs per layer, 11 µs with the shared
  expert in the kernel; uniform routing within 0.4 µs).
- **Small route: cached GEMM1 output.** GEMM1's output goes through the cache and the tile's ready word is
  published with one release, so one write-back replaces a write-through per store (2–5 µs per layer).
- **Small route: FP8 pair units.** The double-height unit was extended to A8W4 within the register and LDS
  budget (3-stage activation ring, weights one step ahead, one operand live at a time), and a hot rank's
  workgroups claim their first units in pairs.
- **Shared expert under skew.** Producers read the gate's choice before claiming shared units; a token's
  combine waits for its own shared tile; and workgroups that stay in GEMM1 may take one shared unit between
  routed GEMM1 and GEMM2 (for A4W4, a GEMM2-only copy for launches of at most 768 rows, about 5 µs per layer
  on uniform routing).
- **Combine and early GEMM2 per quantization.** For A4W4, four waves share a token's reduce and early
  workgroups leave GEMM1 after 3/16 of it, because FP4 GEMM1 units are short; A8W4 keeps 5/16.
- **Route threshold.** The large-input kernel takes calls from 409 rows per rank, including layouts with EPLB
  redundant experts (next section).

### Choose the Route by Measurement

For the EP8 DeepSeek-V4.1-Flash layout at capacity 1024, the large-input kernel is faster than the small-input
one from 409 rows per rank, so the plan switches there. The same threshold applies to layouts with EPLB
redundant experts (392, 400 and 416 experts). Figure 2 shows both kernels on the same calls
([data](data/route-threshold.csv)).

![Four line charts, for A4W4 and A8W4 with and without the shared expert, comparing the small-input and large-input kernels at 416, 448, 480 and 512 rows per rank. The large-input kernel is faster at every size, and the gap grows with the row count.](images/megamoe-route-threshold.png)

*Figure 2. Small-input and large-input kernels on the same calls (392 experts, uniform routing, µs per layer,
single runs).*

The two kernels return rows in different formats, so the route choice changes the last bits of the output
(relative L2 error against an FP32 reference 0.1807 → 0.1809 for A4W4 and 0.0520 → 0.0525 for A8W4).

## Results on DeepSeek-V4.1-Flash

"Staged" is the non-fused path of the same code: separate kernels with full synchronization between them.
"Fused" is the path described above. Both run from the same build, on the same inputs.

### Decode, EP8

We replayed recorded routing from a serving run at 630, 720 and 384 rows per rank (40 MoE layers back to
back, instance capacity 1024) and compared it with uniform routing at the same sizes. Figure 3 shows the
results in µs per layer, means of two alternating rounds ([data](data/decode-ep8.csv)).

![Paired bar charts of decode latency per MoE layer for recorded and uniform routing, A8W4 and A4W4, at 384, 630 and 720 rows per rank. The left panel compares the staged path with the fused kernel for the routed experts. The right panel compares the staged path followed by the separate dense shared expert with the fused kernel that computes the shared expert inside. Labels give the latency in microseconds and the speedup.](images/megamoe-decode-ep8.png)

*Figure 3. Decode latency per layer. Left: routed experts only. Right: with the shared expert, where the
baseline is the staged path followed by the separate dense shared expert ("staged + dense") and the fused
kernel computes the shared expert inside. Labels show µs per layer and the speedup over the baseline.*

Two things stand out in these tests. The speedup was larger on recorded routing than on uniform routing,
because the staged path pays for skew with longer global waits while the fused path schedules around it. And
fusing the shared expert cost little: at 630 rows of recorded A8W4 routing, the fused layer took 343.5 µs with
the shared expert and 332.2 µs without it, where the separate dense shared expert added 57.7 µs to the staged
path.

### Prefill, EP4

Prefill calls are much larger, so the large-input kernel serves them. We swept 2048 to 32768 rows per rank
on EP4 (4 GPUs; the instance capacity equals the row count) with three synthetic routings: uniform, "hot"
(4 hot experts chosen with probability 0.75, balanced across ranks) and zipf with exponent 1.0. Values are
milliseconds per layer call (quantization included), means of two alternating rounds; the two rounds differed
by at most 1.8%. Figure 4 shows every combination ([data](data/prefill-ep4.csv)).

![Two grids, for A8W4 and A4W4, with one cell per row count from 2048 to 32768 rows per rank and per routing: uniform, hot experts and zipf 1.0. Each cell gives the speedup of the fused path over the staged path and the two latencies in milliseconds. Darker cells mark a larger speedup.](images/megamoe-prefill-ep4.png)

*Figure 4. Prefill, EP4, routed experts only. Each cell shows the speedup and the staged → fused latency in
ms per call; darker cells mark a larger speedup.*

For 16384 rows per rank we also replayed routing recorded from a serving run (2 steps × 20 MoE layers, each
layer timed on its own; physical expert ids after the framework's expert placement). Figure 5 shows the result.

![Paired bar chart for prefill with recorded routing at 16384 rows per rank. A8W4 takes 9.896 ms staged and 4.235 ms fused, a 2.34 times speedup. A4W4 takes 8.476 ms staged and 3.479 ms fused, a 2.44 times speedup.](images/megamoe-prefill-recorded.png)

*Figure 5. Prefill, EP4, 16384 rows per rank, recorded routing (ms per layer, mean of 40 layer cases, two
rounds).*

In these tests the fused path was 1.6–2.5× faster than the staged path at every size from 2048 to 32768 rows
per rank. As in decode, the recorded routing gained more than uniform routing (2.34× against 1.91× for A8W4
at 16384 rows). Zipf routing at this exponent loads one rank about 2.7 times as much as the next, and the
layer ends with the busiest rank, which limits what scheduling inside the kernel can recover.

At these sizes the layer is no longer dominated by fixed costs. The prefill tune therefore adds two
link-oriented techniques that decode does not use: a token's first routes to one remote rank return as one
summed row (fewer bytes on the links), and the shared expert can be split between the kernel and dense
launches by row count.

## How Close Is the Kernel to What the Hardware Can Do?

We measured three bounds on the same GPUs and compared the kernel against them. None of these comparisons is
a claim that the bound has been reached.

**MFMA cadence.** In a loop of back-to-back scaled MFMAs with no memory access, a 16×16×128 MFMA with an FP8
operand took 13.5–13.7 ns; with both operands in FP4 it took 7.2–7.4 ns. A full GEMM1 tile issues 128 MFMAs
per SIMD per K step, which gives a floor of about 1.74 µs per step for A8W4 and 0.93 µs for A4W4. In
instruction traces of the busiest rank (which run about 3–5% slow), a hot full tile took about 1.98 µs per
step for A8W4 and 1.16 µs for A4W4. For A8W4 the K loops are therefore close to the MFMA rate, and further
gains there would need fewer or cheaper MFMAs rather than better scheduling.

**Cold weight reads.** A microbenchmark showed that cold reads are limited by how fast a wave can issue load
instructions (about 110 ns per 64-lane load for one wave, 150–175 ns with 8 waves in a CU), almost
independent of the bytes per load up to 16 cache lines, and not by page size or allocation. With all 256
workgroups reading, the device reached about 5.9 TB/s. Tiles with at most 32 rows issue 11 loads per wave
per K step and spend 1.75–2.1 µs per step for 0.2–0.4 µs of MFMA work; on a median layer of the recorded
A4W4 trace they account for about 16% of the busiest rank's workgroup time. This is the largest remaining
kernel-side item we know of on recorded routing.

**The busiest rank sets the layer time.** With recorded routing the ranks' loads range from 0.25 to 1.00 times the busiest rank's load, and the layer ends when that rank finishes. In the traces the other seven ranks spent
145–187 µs per workgroup of a hot layer spinning in the combine. Balancing expert placement across ranks
(EPLB) is done by the serving framework, outside the kernel, and this kernel accepts such layouts. Figure 6
breaks down a workgroup's time on the busiest rank ([data](data/busiest-rank-breakdown.csv)).

![Horizontal bar chart of a workgroup's time on the busiest rank, in kernel order: entry and launch gate 5.3 µs, dispatch 33.7 µs, plan and wait 3.3 µs, shared-expert units 31.7 µs, GEMM1 claim, row wait and prologue 36.2 µs, GEMM1 K loop 137.1 µs, GEMM1 epilogue 16.9 µs, GEMM2 claim and prologue 18.6 µs, GEMM2 K loop 78.1 µs, GEMM2 epilogue and close 27.6 µs, and combine and tail 23.7 µs, for a total of 412.2 µs.](images/megamoe-busiest-rank-time.png)

*Figure 6. Where a workgroup's time goes on the busiest rank (A8W4, 630 rows per rank, recorded routing,
`shared_in`, hottest layer; µs per workgroup from instruction traces).*

The two K loops are 52% of the busiest rank's time and run near the MFMA rate; the remaining 48% is spread
over many items of a few percent each, which is why the later commits gained through many small changes
rather than one large one.

## Scope and Costs

- **Shapes.** The fused design is not specific to one model, but each layout has its own tune. The
  decode-specific refinements and the decode measurements in this blog are for the EP8 DeepSeek-V4.1-Flash layout
  (and its EPLB layouts), and the prefill measurements are for the EP4 DeepSeek-V4.1-Flash layout; the other fused layouts keep their own tunes and were not re-measured here. The staged path remains the fallback
  for any call the fused routes do not cover.
- **Decode and prefill are tuned separately.** The decode-specific schedules (launch gate, ordered presend,
  leaner epilogues) are enabled for the decode capacity only; in our tests they neither helped nor hurt the
  EP4 16384-row prefill shape, which keeps its own tune.
- **Per-shape tuning.** Schedules that help skewed routing can cost uniform routing a few percent, so several
  knobs are chosen per launch from the routing itself, and others per quantization and capacity. Each tune
  carries a maintenance cost.
- **Resource pressure.** The large kernel uses nearly all of a CU's LDS and the full vector register budget.
  Several ideas we built (deeper weight lookahead on full tiles, a 4-step unrolled scale load) lost because
  they spilled registers.
- **Numerics.** Within a route, the optimizations in the branch commits are bit-exact against the previous
  commit. Choosing a different route for a row count changes the return-row format and therefore the last bits
  of the output.

## Reproducing the Measurements

1. Build AITER at the commit under test with FlyDSL 0.5.5 on a node with 8 MI355X GPUs.
2. Decode: run the EP8 real-routing replay harness with `--mtpr 1024`, the recorded routing files for 630,
   720 and 384 rows per rank, and the shared-expert modes `off`, `sep` and `in`; the harness reports µs per
   layer over 40 layers and compares `in` against `sep` bit for bit.
3. Prefill: run `op_tests/multigpu_tests/test_mega_moe_v2.py` with `--network v41_flash --max-tok-per-rank N
   --bs-list N --expect-large-m` on 4 GPUs for N from 2048 to 32768 with uniform, hot-expert and zipf routing
   (20 timed graph replays per case), and the recorded-prefill replay script for recorded routing. For the
   staged path, call `forward()` without `max_tokens`.
4. Alternate the trees under test between rounds and report the mean; on this shared node, run-to-run
   differences of about 1% are common.

## Summary

In this blog you explored how MegaMoE EP in AITER runs the dispatch, both GEMMs, the return path and the
combine of an MoE layer as one FlyDSL kernel per GPU on AMD Instinct MI355X GPUs. You saw how rows are sent with
ordinary stores into peer GPU memory, how readiness is tracked per row, tile and token so that every workgroup
moves from sending to GEMM1, GEMM2 and the combine without waiting for a global phase boundary, and how the shared
expert can be computed inside the same kernel. You also saw which MI355X features the design relies on: scaled
MFMA over MX formats, XCD-aware work orders, write-through stores in place of releases, and direct-to-LDS loads.

In our tests on DeepSeek-V4.1-Flash EP8 decode, the fused kernel with the shared expert inside ran 2.0–2.5×
faster than the staged path with a separate shared expert; on EP4 prefill from 2048 to 32768 rows per rank it
ran 1.6–2.5× faster. The gains were larger on recorded routing than on uniform routing. The K loops now run near
the measured MFMA rate for A8W4; the remaining kernel-side time is spread over short tiles, per-unit fixed costs
and the imbalance between ranks.

These techniques are not specific to MoE. Readiness counters per unit of work, counts tagged with the launch
epoch, write-through stores published with a single atomic, and XCD-aware claim orders can also help other fused
kernels that overlap cross-GPU communication with compute. The kernels are open source in AITER under
[`aiter/ops/flydsl/kernels/mega_moe`](https://github.com/ROCm/aiter/tree/main/aiter/ops/flydsl/kernels/mega_moe),
and [Reproducing the Measurements](#reproducing-the-measurements) lists the test script and the settings we used,
so you can run the fused and staged paths yourself and compare them. For another example of fusing the stages of
a model layer into one FlyDSL kernel, see our blog on
[FlyDSL mono kernels in ATOM](https://rocm.blogs.amd.com/software-tools-optimization/flydsl-mono-atom/README.html).

Next, we plan to extend MegaMoE EP to more frontier models and to larger expert-parallel configurations, such as
EP16 and EP32 across multiple nodes. Follow the AITER repository and the ROCm blogs for updates on this work.

## Additional Resources

1. [AITER](https://github.com/ROCm/aiter).
2. [FlyDSL](https://github.com/ROCm/FlyDSL).
3. [MoRI (Modular RDMA Interface)](https://github.com/ROCm/mori).
4. [MORI-CCO guide](https://rocm.github.io/mori/MORI-CCO-GUIDE.html).
5. [MegaMoE EP kernels in AITER](https://github.com/ROCm/aiter/tree/main/aiter/ops/flydsl/kernels/mega_moe).
6. [ATOM](https://github.com/ROCm/ATOM).
7. [FlyDSL mono kernels in ATOM](https://rocm.blogs.amd.com/software-tools-optimization/flydsl-mono-atom/README.html).

## Disclaimers

Testing conducted by AMD as of 2026-12-07. Test system: 8× AMD Instinct™ MI355X (gfx950, 288 GB HBM3E
each), 2× AMD EPYC™ 9575F 64-core processors, 2.7 TiB system memory, Ubuntu 24.04.4 LTS (Linux kernel
6.8.12), amdgpu driver 6.16.13, ROCm 7.2.4, PyTorch 2.10.0, FlyDSL 0.5.5. The node is shared; measurements
were taken on idle GPUs. Model shape: DeepSeek-V4.1-Flash MoE layer, 384 routed experts, top-6, model
dimension 5120, intermediate dimension 2304, weights in MXFP4, activations in MXFP8 (A8W4) or MXFP4 (A4W4),
shared expert in FP8. Decode: EP8, instance capacity 1024 rows per rank, 40 layers per step, recorded
routing from a serving run and uniform routing, two alternating rounds unless stated otherwise. Prefill: EP4 (4 GPUs), 2048 to 32768 rows per
rank with instance capacity equal to the row count, synthetic routing (uniform, 4 hot experts with probability 0.75, zipf
1.0) and, at 16384 rows, routing recorded from a serving run; two alternating rounds. Software revision: AITER commit `931643ec1`, the head of pull request #9352 at the time of testing, which
was open and not part of a release; the staged and fused paths were
measured from this same build. These are kernel-level measurements of the MoE layer, not end-to-end serving
results.

Third-party content is licensed to you directly by the third party that owns the content and is not licensed
to you by AMD. ALL LINKED THIRD-PARTY CONTENT IS PROVIDED "AS IS" WITHOUT A WARRANTY OF ANY KIND. USE OF SUCH
THIRD-PARTY CONTENT IS DONE AT YOUR SOLE DISCRETION AND UNDER NO CIRCUMSTANCES WILL AMD BE LIABLE TO YOU FOR
ANY THIRD-PARTY CONTENT. YOU ASSUME ALL RISK AND ARE SOLELY RESPONSIBLE FOR ANY DAMAGES THAT MAY ARISE FROM
YOUR USE OF THIRD-PARTY CONTENT.

Results are based on specific test configurations and may vary based on workload, model, and system
configuration.

The information contained herein is for informational purposes only and is subject to change without notice.
While every precaution has been taken in the preparation of this document, it may contain technical
inaccuracies, omissions and typographical errors, and AMD is under no obligation to update or otherwise
correct this information. Advanced Micro Devices, Inc. makes no representations or warranties with respect to
the accuracy or completeness of the contents of this document, and assumes no liability of any kind,
including the implied warranties of noninfringement, merchantability or fitness for particular purposes, with
respect to the operation or use of AMD hardware, software or other products described herein.

AMD, the AMD Arrow logo, AMD Instinct, AMD EPYC, AMD ROCm, and combinations thereof are trademarks of Advanced
Micro Devices, Inc. Other product names used in this publication are for identification purposes only and may
be trademarks of their respective companies. Linux is the registered trademark of Linus Torvalds in the U.S.
and other countries. PyTorch, the PyTorch logo, and any related marks are trademarks of The Linux Foundation.
Ubuntu is a registered trademark of Canonical Ltd. All other trademarks and product names referenced in this
publication, including DeepSeek, Kimi, and MiniMax, are the property of their respective owners.

© 2026 Advanced Micro Devices, Inc. All rights reserved.
