---
blogpost: true
blog_title: "DI Series: Serve More Long-Context Users on AMD Instinct MI355X with Octave KV, a 3-bit KV Cache at Stock Accuracy"
date: "14 Dec 2026"
author: "Ravi Gupta, Doug Lehr, Miguel Ángel Hidalgo Mora, Tun Jian Tan, Chuan (Richard) Li, Aswin Mathews, Peng Sun, Emad Barsoum"
thumbnail: 'octavekv-thumbnail.png'
tags: "AI/ML, LLM, Performance, Serving, Optimization, Memory"
category: "Software tools & optimizations"
target_audience: "AI developers, inference performance engineers and solutions architects who serve large MoE models at long context on AMD Instinct GPUs with vLLM, and want more concurrent users per node without giving up accuracy."
key_value_propositions: "A 3-bit rotated KV-cache format (Octave KV) in vLLM for AMD Instinct MI355X gives 1.6-2.2x more KV capacity on GLM-5.3, Kimi-K3.1 and MiniMax-M3, matching stock accuracy on the benchmarks tested (GSM8K, long-context needle retrieval), and up to 77% more AgentX throughput in 1P1D disaggregated serving where stock KV runs out. Reproducible with a ROCm/MAD recipe."
language: English
myst:
    html_meta:
        "author": "Ravi Gupta, Doug Lehr, Miguel Ángel Hidalgo Mora, Tun Jian Tan, Chuan (Richard) Li, Aswin Mathews, Peng Sun, Emad Barsoum"
        "description lang=en": "Octave KV stores the KV cache as rotated 3-bit codes: 1.6-2.2x more tokens per GPU, stock accuracy on tested benchmarks, up to 77% more AgentX throughput on MI355X."
        "keywords": "Octave KV, KV cache quantization, 3-bit KV cache, MI355X, AMD Instinct, gfx950, CDNA4, ROCm, vLLM, AITER, disaggregated serving, prefill decode disaggregation, MoRI-IO, decode context parallelism, DCP, MLA, sparse attention, GLM-5.3, Kimi-K3.1, MiniMax-M3, AgentX, long context, LLM inference"
        "vertical": "AI, Systems"
        "amd_category": "Developer Resources"
        "amd_asset_type": "Blog"
        "amd_technical_blog_type": "Tools, Features, and Optimizations"
        "amd_blog_hardware_platforms": "Instinct GPUs"
        "amd_blog_development_tools": "ROCm Software, Open-Source Tools"
        "amd_blog_applications": "AI Inference, Deploying AI at Scale"
        "amd_blog_topic_categories": "AI & Intelligent Systems"
        "amd_blog_authors": "Ravi Gupta, Doug Lehr, Miguel Ángel Hidalgo Mora, Tun Jian Tan, Chuan (Richard) Li, Aswin Mathews, Peng Sun, Emad Barsoum"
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

# DI Series: Serve More Long-Context Users on AMD Instinct MI355X with Octave KV, a 3-bit KV Cache at Stock Accuracy

In long-context serving, the KV cache, not compute, usually decides how many users a node can hold. Once the decode GPUs' KV pool is full, new requests wait for memory, time to first token climbs into minutes, and throughput falls even though the GPUs have compute to spare.

[Octave KV](https://rocm.blogs.amd.com/software-tools-optimization/octave-kv/README.html) is a native 3-bit KV-cache format for AMD GPUs in vLLM. This post extends it to large sparse-attention MoE models on AMD Instinct™ MI355X GPUs. It stores each token's KV entry as rotated 3-bit codes, so the same HBM holds 1.6× to 2.2× more tokens. On GLM-5.3, Kimi-K3.1 and MiniMax-M3, served disaggregated (one prefill node and one decode node, 1P1D), it matches stock accuracy on the benchmarks we tested:

- GSM8K (5-shot) within one point of the stock KV cache;
- a RULER-style magic-number needle test at 100% for both KV formats, at lengths up to 967k tokens for GLM-5.3 and Kimi-K3.1 and up to 508k tokens for MiniMax-M3 ([endnotes 1–3](#endnotes)).

It converts the extra capacity into throughput where stock KV runs out:

- **+77%** AgentX throughput for GLM-5.3 at 256k context and 64 users ([endnote 5](#endnotes));
- **+29%** for Kimi-K3.1 at 512k context and 32 users ([endnote 6](#endnotes));
- **+59%** for MiniMax-M3 at 256k context and 128 users ([endnote 7](#endnotes)).

In this blog you will learn:

- how the Octave formats are laid out;
- where they plug into vLLM's sparse-attention and disaggregated-serving paths;
- what the results look like, including where Octave does *not* help;
- how to reproduce everything with a ready-made [ROCm/MAD](https://github.com/ROCm/MAD/pull/352) recipe.

The code is open as vLLM pull requests [#74174–#74182](https://github.com/vllm-project/vllm/pull/74174).

The narrated animation below (about two minutes, with captions) walks through how Octave KV works, step by step with the math, and what it adds:

```{video} videos/octavekv_explained.mp4
:alt: Narrated animated walkthrough in seven acts. The problem: the decode GPU's HBM holds the model weights and a KV pool; as many long sessions arrive the pool fills, requests wait and time to first token climbs into minutes, because tokens that fit equal KV memory divided by bytes per token. Bytes per token: a stock fp8_ds_mla row for GLM-5.3 and Kimi-K3.1 is 512 bytes of fp8 latent plus 16 bytes of scales plus 64 rope dimensions in bf16 (128 bytes), 656 bytes; an octave3_mla row is 512 times 3 bits, 192 bytes of codes stored as a 2-bit plane of 128 bytes and a 1-bit plane of 64 bytes, plus one fp16 scale per 64 dimensions (16 bytes), plus 64 rope dimensions in fp8 (64 bytes) and one fp32 rope scale (4 bytes), 276 bytes, 2.38 times smaller. Rotate: y equals R x with R equal to H times D over the square root of n, D random plus or minus one signs and H the Walsh-Hadamard matrix; R transpose R is the identity, so R q dot R k equals q dot k and attention scores are unchanged, while a 16-value vector with one outlier of 4.0 spreads to values no larger than about 1.6. Quantize: each value snaps to the nearest of eight Lloyd-Max levels for a unit Gaussian, plus or minus 0.245, 0.756, 1.344 and 2.152, and the index is a 3-bit code, shown for six example values; one fp16 scale s per 64 values, s equal to the squared norm of x over x dot the levels, makes x dot x-hat equal the squared norm of x so dot products stay unbiased. Fold into weights: the score q dot W_UK c equals q dot W_UK R transpose times R c, so the cache stores R c as 3-bit codes and W_UK R transpose and W_UV R transpose are precomputed once, with no inverse rotation at decode. P/D and DCP8: the prefill node holds consecutive tokens per block, and MoRI-IO WRITE sends token runs of four 276-byte rows to the decode rank that owns them, rank r owning token groups r, r plus 8, r plus 16; each rank returns an output o_r and a log-sum-exp lse_r, and with lse equal to log of the sum of exp lse_r, the output is the sum of exp of lse_r minus lse times o_r, an exact softmax over all selected tokens. Value: decode KV capacity grows 2.2 times for GLM-5.3, 1.77 times for Kimi-K3.1 and 1.57 times for MiniMax-M3; on the benchmarks tested GSM8K is within one point of stock and needle retrieval is 100 percent for both formats up to 967K tokens for GLM-5.3 and Kimi-K3.1 and up to 508K tokens for MiniMax-M3; where stock KV runs out AgentX throughput rises 77 percent for GLM-5.3 at 256K and 64 users, 29 percent for Kimi-K3.1 at 512K and 32 users and 59 percent for MiniMax-M3 at 256K and 128 users, with time to first token 20 to 55 percent lower depending on the model, while at light load the formats tie or Octave trails by up to 10 percent on MiniMax-M3.
:width: 1100
:controls:
:loop:
```

## What This Work Adds to Octave KV

The [original Octave KV post](https://rocm.blogs.amd.com/software-tools-optimization/octave-kv/README.html) introduced the format for dense grouped-query attention (`k3v3` / `k3v4`) on AMD Radeon™ and AMD Instinct™ MI300X GPUs, single node. This work keeps that core and builds four layers on top of it, shown in blue below:

- **Kernels:** gfx950 (MI355X) MFMA paths, a fused store, and a split-K decode that reads packed rows in place.
- **Format:** `octave3_mla` for MLA latents, with the rotation folded into the model weights and the rope dimensions kept in fp8.
- **Model integration:** sparse MLA (GLM-5.3, Kimi-K3.1) and block-sparse GQA (MiniMax-M3), with prefill routed through AITER.
- **Serving:** 1P1D over MoRI-IO, DCP8 decode, and a reproducible ROCm/MAD recipe.

![What this work adds to Octave KV](images/octavekv-whats-new.png)

## Why KV Capacity Sets the Ceiling at Long Context

In prefill/decode (P/D) disaggregated serving, a prefill node processes each prompt and transfers its KV cache to a decode node, which then generates tokens. The decode node has to keep the KV of every active request resident.

The large MoE models in this post use most of the HBM for weights, which leaves limited room for KV. Without DCP, a GLM-5.3 TP8 decode node holds about 2.7M tokens of fp8 KV, roughly ten 256k-token agentic sessions, because the MLA latent is replicated on every tensor-parallel rank.

Decode context parallelism (DCP) helps by sharding each request's KV across the decode GPUs instead of replicating it: DCP8 raises that node to 21.5M tokens. But once the pool is full, the scheduler can only queue: time to first token (TTFT) grows and throughput falls.

Shrinking the bytes per token moves that wall. The question is whether you can do it without hurting accuracy, and without slower kernels eating the gain.

## The Octave KV Formats

Octave KV applies one recipe to two attention styles:

1. **Rotate:** apply a fixed random-sign Walsh-Hadamard rotation to the vector being stored. This spreads outliers evenly across dimensions.
2. **Quantize:** map each dimension to the nearest 3-bit Lloyd-Max code for a unit Gaussian.
3. **Scale:** store one fp16 scale per 64 dimensions, chosen so that the dot product with the original is preserved.

| Model (attention) | Stock KV | Octave KV | Bytes per token |
| :--- | :--- | :--- | ---: |
| GLM-5.3 (sparse MLA + DSA indexer) | `fp8_ds_mla` | `octave3_mla` | 656 → 276 |
| Kimi-K3.1 (sparse MLA + KDA) | `fp8_ds_mla` | `octave3_mla` | 656 → 276 |
| MiniMax-M3 (block-sparse MSA, GQA, head 128) | `fp8` | `octave_k3v3` | 256 → 112 per KV head |

- **`octave3_mla`:** stores the 512-dimension MLA latent as 3-bit codes (192 B) plus scales (16 B). The 64 rope dimensions stay in fp8 with one fp32 scale (68 B), for 276 B per token. Because the rotation is orthogonal and the MLA value is the latent itself, the rotation is folded into `W_UK` and `W_UV`, so decode needs no inverse rotation.
- **`octave_k3v3`:** applies to MiniMax-M3's sparse layers. Per KV head, the rotary part of K is stored at 4 bits, the rest of K and all of V at 3 bits, plus scales: 112 B against 256 B for fp8.

Three things stay in their stock form:

- the sparse-attention indexer caches;
- MiniMax-M3's three dense layers;
- Kimi-K3.1's linear-attention state.

That is why the end-to-end capacity gain (1.57× to 2.2×) is smaller than the raw byte ratio.

![Architecture of 1P1D serving with Octave KV, and the Octave row layouts](images/octavekv-pd-architecture.png)

## Where Octave KV Plugs In

The figure above shows the serving path. A vllm-router splits each request into a prefill phase and a decode phase:

1. **Prefill node:** runs tensor parallelism across 8 GPUs (TP8) with expert parallelism, prefix caching and chunked prefill. A fused Triton store kernel rotates, quantizes and packs each token's row directly into the paged cache.
2. **Transfer:** [MoRI-IO](https://github.com/ROCm/mori) pushes the packed rows to the decode node over RDMA in WRITE mode, as token runs routed to the owning decode rank (see [Moving Octave KV Between Nodes](#moving-octave-kv-between-nodes-with-mori-io)).
3. **Decode node:** for the MLA models, adds decode context parallelism across all 8 GPUs (DCP8). Each rank owns an interleaved one-eighth of every request's tokens, attends over its own shard with a split-K Octave decode kernel that reads packed rows directly, and merges partial results across ranks with their log-sum-exp.

The figure below shows the DCP8 decode step for the MLA models:

1. The indexer picks the top-k tokens for each query.
2. Each rank attends only the selected tokens it owns, reading its own 276-byte rows.
3. One log-sum-exp merge recovers the exact softmax over all the selected tokens.

![DCP8 decode with Octave rows](images/octavekv-dcp-decode.png)

Prefill takes a different route from decode. Each prefill step expands the context pages it needs once to BF16 (MLA) or fp8 (MiniMax) and runs the stock [AITER](https://github.com/ROCm/aiter) sparse-attention kernels. That keeps prefill on stock-quality kernels, and the step's own new tokens are always attended exactly rather than through their 3-bit copy.

## Moving Octave KV Between Nodes with MoRI-IO

Disaggregation only works if the decode node receives every token's KV exactly where its kernels expect it. For the MLA models the two nodes lay that KV out differently:

- **Prefill node** (TP8, no DCP): each KV block holds consecutive tokens.
- **Decode node** (DCP8, interleave 4): rank *r* owns token groups *r*, *r*+8, *r*+16, … of every request.

A block on the prefill node therefore maps to eight different decode ranks, and whole-block copies can't deliver it.

![MoRI-IO transfer of Octave rows from a TP8 prefill node to a DCP8 decode node](images/octavekv-moriio-transfer.png)

MoRI-IO handles this with **token runs**. It splits each block into runs of consecutive token rows and writes each run over RDMA straight into the slots of the decode rank that owns those tokens. Four pieces make this work end to end with Octave KV:

1. **Packed rows travel as token runs.** MoRI-IO previously sent packed latent caches only as whole blocks. Octave rows are a fixed 276 bytes per token, so they can be split and routed like fp8 rows ([#74181](https://github.com/vllm-project/vllm/pull/74181)). This is the change that lets an Octave prefill node feed a DCP8 decode node.
2. **WRITE mode.** The prefill node pushes into slots the decode node has pre-allocated. MoRI-IO's READ mode refuses to pair instances with different DCP sizes.
3. **The indexer cache stays aligned.** GLM-5.3's DSA indexer cache stays in fp8 and can only move as whole blocks. Setting the DCP interleave to 4, the same as the 4-token KV block, makes every decode block correspond to one contiguous prefill run.
4. **MiniMax-M3 needs nothing extra.** It runs TP8 on both nodes, so the layouts match and its packed `octave_k3v3` pages and fp8 index cache are copied as whole blocks, with no transfer-layout change.

## Setup

### Serving Configuration

| Model | Prefill node | Decode node | Notes |
| :--- | :--- | :--- | :--- |
| GLM-5.3-FP8 | TP8 + EP | TP8 + EP + DCP8, `--cp-kv-cache-interleave-size 4` | interleave 4 because the DSA indexer cache is whole-block |
| Kimi-K3.1-Pro | TP8 + EP | TP8 + EP + DCP8 | |
| MiniMax-M3-MXFP8 | TP8 + EP | TP8 + EP (no DCP) | 4 KV heads cap DCP at `tp // kv_heads = 2`; AMD-qualified sparse path (shuffled HND KV layout, fp8 MSA indexer) |

In every stock/Octave pair the two arms differ only in `--kv-cache-dtype`. For example, this is the GLM-5.3 decode node as started by the ROCm/MAD `vllm_disagg` scripts (the router and MoRI-IO addresses are filled in by the launcher):

```bash
vllm serve /models/GLM-5.3-FP8 --trust-remote-code --language-model-only \
  --tensor-parallel-size 8 --enable-expert-parallel --dp-sync-interval 1 \
  --decode-context-parallel-size 8 --cp-kv-cache-interleave-size 4 \
  --block-size 4 --kv-cache-dtype octave3_mla \
  --sparse-indexer-topk-backend aiter \
  --max-model-len 524288 --max-num-seqs 64 --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.85 \
  --compilation-config '{"custom_ops":["+quant_fp8"]}' \
  --kv-transfer-config '{"kv_connector":"MoRIIOConnector","kv_role":"kv_consumer",
    "kv_connector_extra_config":{"read_mode":false, "proxy_ip":"<router>", ...}}'
```

The prefill node uses the same model flags without DCP, with `"kv_role":"kv_producer"` and graphs disabled. The stock arm replaces `octave3_mla` with `fp8_ds_mla`. The MAD entry uses `--max-model-len 524288`; the GLM-5.3 and Kimi-K3.1 measurements in this post used 1048576 to cover the 967k needle test.

The full hardware and software pins are listed under [System Configuration](#system-configuration).

### Workloads

- **AgentX:** the InferenceX `inferencex-agentx-mvp` scenario, replaying the 256k and 512k conformance corpora of multi-turn agentic coding sessions.
  - Each concurrency level runs 900 s after a 300 s cache warmup, with seed 42.
  - Prefix caching is on. The vllm-router runs in P/D mode; the MAD-launched repeat used its cache-aware prefill policy and agreed with our runs within 2%.
  - Throughput is total tokens per second per GPU, counted over all 16 GPUs.
- **Accuracy:**
  - GSM8K, 5-shot, as raw completions. This is a parity check, not the model-card score.
  - A RULER-style needle test: a 7-digit "magic number" hidden in natural-sentence filler at several depths between 0% and 100% (see the endnotes), with the question at the end and the model's thinking mode disabled.

## Accuracy: Stock Parity

| Model | Decode KV tokens (stock → Octave) | GSM8K (stock / Octave) | Needle test (stock / Octave) |
| :--- | ---: | :--- | :--- |
| GLM-5.3 | 21.5M → 47.7M (2.2×) | 0.917 / 0.911 (mean of 7 runs) | 100% / 100% at 8k–967k ([endnote 1](#endnotes)) |
| Kimi-K3.1 | 20.9M → 36.9M (1.77×) | 0.953 / 0.956 | 100% / 100% at 8k–967k ([endnote 2](#endnotes)) |
| MiniMax-M3 | 8.77M → 13.75M (1.57×) | 0.863 / 0.869 (mean of 3 runs) | 100% / 100% at 8k–508k ([endnote 3](#endnotes)) |

Single GSM8K runs vary by up to about one point on the same deployment. That's why GLM-5.3 and MiniMax-M3 are reported as means over repeated runs. These two benchmarks, at the lengths, depths and seeds listed in the endnotes, are the scope of the accuracy claim: MiniMax-M3 was served at up to 524k tokens and tested up to 508k, and tasks beyond GSM8K and needle retrieval were not evaluated.

One lesson from the accuracy work: put the question *after* the haystack. An instruction-only-at-the-start word-list haystack under-reports block-sparse models like MiniMax-M3, whose sparse attention need not revisit the first block. Once the question was moved to the end, that apparent failure turned out to be a test artifact.

Decode-node KV capacity comes from vLLM's own report at startup ([endnote 4](#endnotes)):

![Decode-node KV capacity, stock vs Octave KV](images/octavekv-kv-capacity.png)

## Throughput: Where Stock KV Runs Out

![AgentX throughput, stock vs Octave KV, 1P1D on MI355X](images/octavekv-agentx-results.png)

The table lists every measured cell ([endnotes 5–7](#endnotes)):

| Model | Corpus | Users | Stock (tok/s/GPU; TTFT p50) | Octave (tok/s/GPU; TTFT p50) |
| :--- | :--- | ---: | :--- | :--- |
| GLM-5.3 | 512k | 16 | 1409; 29 s | 1407; 33 s |
| GLM-5.3 | 512k | 32 | 1181; 131 s | **1410 (+19%); 102 s** |
| GLM-5.3 | 256k | 32 | 1741; 40 s | **1859 (+7%); 28 s** |
| GLM-5.3 | 256k | 64 | 974; 289 s | **1728 (+77%); 129 s** |
| Kimi-K3.1 | 512k | 16 | 1024; 55 s | 1018; 50 s |
| Kimi-K3.1 | 512k | 32 | 758; 212 s | **975 (+29%); 170 s** |
| Kimi-K3.1 | 256k | 32 | 1056; 105 s | **1133 (+7%); 84 s** |
| Kimi-K3.1 | 256k | 64 | 841; 346 s | 827; 329 s |
| MiniMax-M3 | 256k | 32 | 4957; 3.7 s | 4469; 3.2 s |
| MiniMax-M3 | 256k | 64 | 5250; 33.8 s | 5238; 26.5 s |
| MiniMax-M3 | 256k | 128 | 3037; 190 s | **4824 (+59%); 98 s** |

The pattern is the same for all three models. At low concurrency both arms have spare KV, and Octave ties or trails slightly. Once stock's decode pool fills, stock throughput drops and its TTFT climbs into minutes, while Octave holds near its peak and reaches the first token sooner. How much sooner depends on the model: the median TTFT in the highlighted cells drops by 55% for GLM-5.3 (289 s to 129 s), 48% for MiniMax-M3 (190 s to 98 s) and 20% for Kimi-K3.1 (212 s to 170 s).

GLM-5.3 shows it most clearly: at 256k and 64 users, stock falls to 974 tokens/s per GPU with a 289 s median TTFT, while Octave sustains 1728 tokens/s per GPU at 129 s. The final image reproduced that GLM-5.3 cell within 2% across our own launch scripts, MAD's unmodified `vllm_disagg.sh`, and a final re-check.

## Where Octave KV Does Not Pay

- **Spare stock KV:** when stock's decode pool still has room, the two arms are within about 1% for GLM-5.3 and Kimi-K3.1 (512k at 16 users). Kimi-K3.1's DCP8 decode node already holds about 21M tokens, so its gain appears only at 32 users.
- **MiniMax-M3 at lower load:** Octave is about 10% slower at 32 users, because its Triton decode path is not yet as fast as stock's AITER path. It draws level at 64 users and pulls ahead once stock's KV fills at 128 users.
- **Prefill-bound regimes:** Kimi-K3.1 at 256k with 64 users is limited by the single prefill node for both arms, and they tie. Octave enlarges the *decode* pool, so it helps when that pool, not prefill, is the bottleneck.
- **GQA models with few KV heads:** MiniMax-M3's four KV heads limit DCP to 2 at TP8. That model runs TP8 → TP8 here.

## Reproduce It

The ROCm/MAD pull request [#352](https://github.com/ROCm/MAD/pull/352) adds a ready-made `vllm_disagg` recipe with three parts:

- a pinned Dockerfile that builds the image from vLLM main plus the vendored Octave patch series, for gfx950;
- stock and Octave entries for all three models;
- the launch commands.

```bash
git clone https://github.com/ROCm/MAD && cd MAD   # with PR #352 applied
docker build --ulimit nofile=1048576:1048576 \
  -f docker/vllm_disagg_inference.octavekv.gfx950.ubuntu.amd.Dockerfile -t octavekv:gfx950 .

cd scripts/vllm_dissag
export DOCKER_IMAGE_NAME=octavekv:gfx950 CONNECTOR=moriio WIDE_EP=0 xP=1 yD=1
MODEL_NAME=GLM-5.3-FP8-gfx950-octavekv MODEL_WEIGHTS_NAME=GLM-5.3-FP8 \
BENCHMARK_SCRIPT=agentic AGENTIC_WORKLOAD=conformance_256k \
  sbatch -N 2 -n 2 --nodelist=<prefill_node,decode_node> run_xPyD_models.slurm
```

Swap `-octavekv` for the stock entry (`GLM-5.3-FP8-gfx950`) to run the baseline on the same nodes. The vLLM changes are split by feature:

- gfx950 kernels: [#74175](https://github.com/vllm-project/vllm/pull/74175);
- the `octave3_mla` format and its rope variant: [#74177](https://github.com/vllm-project/vllm/pull/74177) and [#74179](https://github.com/vllm-project/vllm/pull/74179);
- the MoRI-IO packed-row transfer: [#74181](https://github.com/vllm-project/vllm/pull/74181);
- DCP: [#74182](https://github.com/vllm-project/vllm/pull/74182);
- MiniMax-M3: [#74176](https://github.com/vllm-project/vllm/pull/74176);
- the sparse-MLA bug fixes they build on: [#74174](https://github.com/vllm-project/vllm/pull/74174).

## Summary

In this blog you saw how a 3-bit rotated KV format changes the economics of long-context, high-concurrency serving on AMD Instinct MI355X GPUs.

- **Capacity:** Octave KV gives 2.2× (GLM-5.3), 1.77× (Kimi-K3.1) and 1.57× (MiniMax-M3) more decode-node KV.
- **Accuracy:** on the benchmarks tested, GSM8K within one point of stock and 100% magic-number needle retrieval for both formats, up to 967k tokens on GLM-5.3 and Kimi-K3.1 and 508k on MiniMax-M3. Other tasks and longer MiniMax-M3 contexts were not evaluated.
- **Throughput:** up to 77% more AgentX throughput, with 20–55% lower median time to first token in the highlighted results (varying by model), in exactly the regime where stock KV runs out.
- **Cost:** within about 1% for GLM-5.3 and Kimi-K3.1 where stock still has room, and up to 10% for MiniMax-M3 at lower load. The breakdown above shows where that line falls for each model.

Next we plan to:

- close the remaining low-concurrency gap with faster MiniMax-M3 decode kernels;
- bring decode context parallelism to few-KV-head GQA models;
- extend the format to more model families.

Follow the [ROCm blogs](https://rocm.blogs.amd.com/) for those results.

## Additional Resources

- [Octave KV: A Native 3-bit KV Cache for AMD GPUs in vLLM](https://rocm.blogs.amd.com/software-tools-optimization/octave-kv/README.html): the blog that introduced Octave KV
- [vLLM PRs #74174–#74182](https://github.com/vllm-project/vllm/pull/74174): Octave KV for AMD Instinct GPUs
- [ROCm/MAD PR #352](https://github.com/ROCm/MAD/pull/352): reproducible `vllm_disagg` recipe and Dockerfile
- [vLLM](https://github.com/vllm-project/vllm): high-throughput LLM serving engine
- [AITER](https://github.com/ROCm/aiter): AI Tensor Engine for ROCm
- [MoRI](https://github.com/ROCm/mori): RDMA communication library used for KV transfer

## System Configuration

The following sections list the hardware, serving settings, and software pins used for every measurement
in this post.

### Hardware

| Component | MI355X |
| --- | --- |
| Accelerator | AMD Instinct MI355X (gfx950) |
| HBM per GPU | 288 GB HBM3E |
| GPUs per node | 8 |
| Nodes per deployment | 2 (1 prefill, 1 decode) |
| Host CPU | 2× AMD EPYC™ 9575F (236 vCPUs per node, cloud VM) |
| System memory | 2.4 TiB |
| Operating system | Ubuntu 24.04.5 LTS, Linux 6.8.12 |
| GPU driver | amdgpu 31.70 |
| Fabric | AMD Pensando™ 400G RDMA NICs (`ionic`), 8 rails per node |
| Intra-node | xGMI |

### Serving Configuration

- **GLM-5.3-FP8 and Kimi-K3.1-Pro:**
  - prefill TP8 + EP;
  - decode TP8 + EP + DCP8 (GLM-5.3 with `--cp-kv-cache-interleave-size 4`);
  - MoRI-IO WRITE mode, no MTP, max-model-len 1048576.
- **MiniMax-M3-MXFP8:**
  - prefill TP8 + EP, decode TP8 + EP;
  - the AMD-qualified sparse path: `VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT=1`, `VLLM_KV_CACHE_LAYOUT=HND`, block 128, fp8 MSA indexer;
  - max-model-len 262144 (524288 for the final-image check).
- **Stock vs Octave arms:** each pair differs only in `--kv-cache-dtype`: `fp8_ds_mla` vs `octave3_mla`, and `fp8` vs `octave_k3v3`.

### Software

| Component | Pin |
| --- | --- |
| vLLM | `vllm-project/vllm` main `88e8042d` + the Octave KV series ([#74174](https://github.com/vllm-project/vllm/pull/74174)–[#74182](https://github.com/vllm-project/vllm/pull/74182)), built for gfx950 |
| AITER | `amd-aiter 0.1.30.post2` (custom all-reduce FileStore fix from 0.1.31.post1 backported), FlyDSL 0.5.3 |
| MoRI | `amd-mori 1.2.4` (as shipped in the base image) |
| vllm-router | `vllm/vllm-router` nightly, pinned by digest `sha256:a658297e…` |
| Base image | `vllm/vllm-openai-rocm` nightly, pinned by digest `sha256:ae33d5e7…` |
| Dockerfile | `docker/vllm_disagg_inference.octavekv.gfx950.ubuntu.amd.Dockerfile` in ROCm/MAD PR #352 |
| Models | [`zai-org/GLM-5.3`](https://huggingface.co/zai-org/GLM-5.3) (FP8 e4m3, 128×128 blocks), [`moonshotai/Kimi-K3.1-Pro`](https://huggingface.co/moonshotai/Kimi-K3.1-Pro), [`MiniMaxAI/MiniMax-M3-MXFP8`](https://huggingface.co/MiniMaxAI/MiniMax-M3-MXFP8) |

## Endnotes

1. Testing as of December 2026 by AMD on 16 AMD Instinct™ MI355X GPUs (288 GB HBM3E per GPU) across two 8-GPU nodes, running a 1-prefill / 1-decode disaggregated setup (prefill TP8 + EP, decode TP8 + EP + DCP8) with vLLM, AITER and AMD MoRI (MoRIIO). Model tested: GLM-5.3-FP8 with stock `fp8_ds_mla` and Octave `octave3_mla` KV caches. Benchmarks: the full GSM8K set (1,319 questions, 5-shot, strict match), seven runs per KV format (four in this 1P1D setup and three on a single 8-GPU node with the same TP8 + DCP8 decode configuration); and a RULER-style magic-number needle test at 8K, 98K, 254K, 508K and 967K tokens, depths 0/50/100%, two seeds, identical for both formats. System manufacturers may vary configurations, yielding different results.

2. Testing as of December 2026 by AMD on 16 AMD Instinct™ MI355X GPUs (288 GB HBM3E per GPU) across two 8-GPU nodes, running a 1-prefill / 1-decode disaggregated setup (prefill TP8 + EP, decode TP8 + EP + DCP8) with vLLM, AITER and AMD MoRI (MoRIIO). Model tested: Kimi-K3.1-Pro with stock `fp8_ds_mla` and Octave `octave3_mla` KV caches. Benchmarks: the full GSM8K set (1,319 questions, 5-shot, strict match), one run per KV format; and a RULER-style magic-number needle test at 8K, 98K, 254K, 508K and 967K tokens, depths 0/50/100%, two seeds. System manufacturers may vary configurations, yielding different results.

3. Testing as of December 2026 by AMD on 16 AMD Instinct™ MI355X GPUs (288 GB HBM3E per GPU) across two 8-GPU nodes, running a 1-prefill / 1-decode disaggregated setup (TP8 + EP on both nodes) with vLLM, AITER and AMD MoRI (MoRIIO). Model tested: MiniMax-M3-MXFP8 with stock `fp8` and Octave `octave_k3v3` KV caches. Benchmarks: the full GSM8K set (1,319 questions, 5-shot, strict match), three runs per KV format across development and final images with the same code; and a RULER-style magic-number needle test from 8K to 508K tokens, depths 0/25/50/75/100% (60 probes per format). System manufacturers may vary configurations, yielding different results.

4. Testing as of December 2026 by AMD on 16 AMD Instinct™ MI355X GPUs (288 GB HBM3E per GPU) across two 8-GPU nodes in the 1-prefill / 1-decode setups of endnotes 1–3. Measurement: decode-node KV-cache capacity in tokens as reported by vLLM at startup, stock against Octave KV, at max-model-len 1048576 (GLM-5.3, Kimi-K3.1) and 524288 (MiniMax-M3). System manufacturers may vary configurations, yielding different results.

5. Testing as of December 2026 by AMD on 16 AMD Instinct™ MI355X GPUs (288 GB HBM3E per GPU) across two 8-GPU nodes, running the setup of endnote 1. Model tested: GLM-5.3-FP8, stock `fp8_ds_mla` against Octave `octave3_mla`. Benchmark: AgentX replay of recorded multi-turn coding-agent sessions (InferenceX `inferencex-agentx-mvp` scenario, 256K and 512K conformance profiles) at concurrency 16, 32 and 64, 900 measured seconds per step after a 300-second cache warmup, seed 42, prefix caching on. Throughput is total tokens per second per GPU over all 16 GPUs. The 256K concurrency-64 cell was repeated on deployments started by the ROCm/MAD `vllm_disagg` scripts and in a final re-check, agreeing within 2%. System manufacturers may vary configurations, yielding different results.

6. Testing as of December 2026 by AMD on 16 AMD Instinct™ MI355X GPUs (288 GB HBM3E per GPU) across two 8-GPU nodes, running the setup of endnote 2. Model tested: Kimi-K3.1-Pro, stock `fp8_ds_mla` against Octave `octave3_mla`. Benchmark: AgentX replay as in endnote 5, 256K and 512K conformance profiles at concurrency 16, 32 and 64. System manufacturers may vary configurations, yielding different results.

7. Testing as of December 2026 by AMD on 16 AMD Instinct™ MI355X GPUs (288 GB HBM3E per GPU) across two 8-GPU nodes, running the setup of endnote 3. Model tested: MiniMax-M3-MXFP8, stock `fp8` against Octave `octave_k3v3`. Benchmark: AgentX replay as in endnote 5, 256K conformance profile at concurrency 32, 64 and 128. The concurrency-128 cell was measured on the final image; the 32 and 64 cells on development images with the same code. System manufacturers may vary configurations, yielding different results.

## Disclaimers

The information presented in this document is for informational purposes only and may contain technical
inaccuracies, omissions, and typographical errors. The information contained herein is subject to change
and may be rendered inaccurate for many reasons, including but not limited to product and roadmap changes,
component and motherboard version changes, new model and/or product releases, product differences between
differing manufacturers, software changes, BIOS flashes, firmware upgrades, or the like. Any computer
system has risks of security vulnerabilities that cannot be completely prevented or mitigated. AMD assumes
no obligation to update or otherwise correct or revise this information. However, AMD reserves the right
to revise this information and to make changes from time to time to the content hereof without obligation
of AMD to notify any person of such revisions or changes. THIS INFORMATION IS PROVIDED “AS IS.” AMD MAKES
NO REPRESENTATIONS OR WARRANTIES WITH RESPECT TO THE CONTENTS HEREOF AND ASSUMES NO RESPONSIBILITY FOR ANY
INACCURACIES, ERRORS, OR OMISSIONS THAT MAY APPEAR IN THIS INFORMATION. AMD SPECIFICALLY DISCLAIMS ANY
IMPLIED WARRANTIES OF NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR ANY PARTICULAR PURPOSE. IN NO
EVENT WILL AMD BE LIABLE TO ANY PERSON FOR ANY RELIANCE, DIRECT, INDIRECT, SPECIAL, OR OTHER CONSEQUENTIAL
DAMAGES ARISING FROM THE USE OF ANY INFORMATION CONTAINED HEREIN, EVEN IF AMD IS EXPRESSLY ADVISED OF THE
POSSIBILITY OF SUCH DAMAGES. AMD, the AMD Arrow logo, AMD CDNA, AMD EPYC, ROCm, Instinct, and combinations
thereof are trademarks of Advanced Micro Devices, Inc. Broadcom is a trademark of Broadcom Inc. NVIDIA and ConnectX
are trademarks of NVIDIA Corporation. Intel and Xeon are trademarks of Intel Corporation. Other product names used in this publication are for
identification purposes only and may be trademarks of their respective companies. © 2026 Advanced Micro
Devices, Inc. All rights reserved.

Third-party content is licensed to you directly by the third party that owns it and is not licensed to you
by AMD. Benchmark results are measured on AMD Instinct™ MI355X (gfx950); actual
performance may vary based on configuration, software versions, drivers, and optimizations.
