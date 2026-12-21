---
blogpost: true
blog_title: "Optimizing MiniMax-M3.1 Serving on AMD Instinct™ MI355X GPUs with Pipeline Parallelism in SGLang"
date: "21 Dec 2026"
author: "Minchao Sun, Sabre Shao, Ning Ding, Qili Huang, Lily Liang"
thumbnail: 'minimax-m31-sglang-pp-thumbnail.png'
tags: "LLM, Serving, AI/ML, Optimization, Performance"
category: "Software tools & optimizations"
target_audience: "Inference engineers serving long-context, agentic workloads on AMD Instinct GPUs"
key_value_propositions: "Shows how pipeline-parallel prefill, gfx950 kernel work and a disaggregated prefill/decode layout raise MiniMax-M3.1 prefill and decode throughput on one AMD Instinct™ MI355X node over the day-0 SGLang recipe."
language: English
myst:
    html_meta:
        "author": "Minchao Sun, Sabre Shao, Ning Ding, Qili Huang, Lily Liang"
        "description lang=en": "Learn how pipeline parallelism and kernel work speed up MiniMax-M3.1 prefill and decode on AMD Instinct™ MI355X GPUs with SGLang."
        "keywords": "MiniMax-M3.1, MI355X, SGLang, prefill, pipeline parallelism, PD disaggregation, MXFP4, NVFP4 KV cache"
        "vertical": "AI"
        "amd_category": "Developer Resources"
        "amd_asset_type": "Blog"
        "amd_technical_blog_type": "Tools, Features, and Optimizations"
        "amd_blog_hardware_platforms": "Instinct GPUs"
        "amd_blog_development_tools": "ROCm Software"
        "amd_blog_applications": "AI Inference"
        "amd_blog_topic_categories": "AI & Intelligent Systems"
        "amd_blog_authors": "Minchao Sun, Sabre Shao, Ning Ding, Qili Huang, Lily Liang"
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

# Optimizing MiniMax-M3.1 Serving on AMD Instinct™ MI355X GPUs with Pipeline Parallelism in SGLang

On day 0, MiniMax-M3.1 ran on AMD Instinct™ MI355X GPUs in vLLM and ATOM, as described in [MiniMax-M3.1 on AMD Instinct GPUs: Day-0 support and optimization](https://www.amd.com/en/developer/resources/technical-articles/2026/minimax-m3-1-on-amd-instinct-gpus.html), and in SGLang through the [SGLang MiniMax-M3.1 cookbook](https://docs.sglang.io/cookbook/autoregressive/MiniMax/MiniMax-M3.1). This post covers what we optimized in SGLang since then, with a focus on prefill, which dominates agentic serving. Coding agents re-send a long, mostly shared context every turn, so most of the GPU time goes to prefilling it.

In this blog, you will learn how to serve MiniMax-M3.1 faster on AMD Instinct™ MI355X GPUs: pipeline-parallel prefill, kernels tuned for the shapes it creates, and changes to the decode server more than double its prefill throughput and speed up decode. You will also learn how to reproduce the prefill and decode results.

On one 8-GPU AMD Instinct™ MI355X node serving prefill and decode as separate servers, the changes in this post raise peak prefill throughput from 146.3k to 322.1k input tokens/s per prefill GPU (2.20×) and cut mean time to first token at 50 concurrent requests from 6.44 s to 2.90 s, compared with the day-0 SGLang recipe in the same layout. On the decode side of the same deployment, a full batch of 50 requests generates 11.2% more tokens per second per decode GPU, and the time per output token drops from 7.67 to 6.89 ms. We measured peak prefill and peak decode separately; this post does not report a single end-to-end number for a mixed load.

The prefill gain comes from two places:

- **Pipeline-parallel prefill.** The prefill server runs as four pipeline stages of one GPU each (PP4) instead of tensor parallelism over four GPUs (TP4), which removes the per-layer all-reduces from the prefill path.
- **Kernels for the shapes PP4 creates.** With one GPU per stage, every GEMM, MoE and attention call has new shapes, for which we tuned and rewrote kernels on gfx950: dense GEMMs, the routed-expert MoE, the MSA index branch, and sparse attention over an NVFP4 KV cache.

On the decode server, four changes shorten every decode and verify step, with gains that grow with the batch size: the NVFP4 KV cache in decode and verify, a vocabulary-sharded DSpark draft, row-wise FP8 GEMMs at verify sizes, and context parallelism for the index branch.

## Results at a Glance

Peak prefill on one 8× AMD Instinct™ MI355X node, prefill server on four GPUs and decode server on the other four, behind the SGLang router, both with DSpark speculative decoding and the NVFP4 KV cache:

| Concurrency | Day 0 (TP4 prefill), tok/s per prefill GPU | This post (PP4 prefill), tok/s per prefill GPU | Speed-up | Day 0 mean / P99 TTFT (s) | This post mean / P99 TTFT (s) |
| --- | --- | --- | --- | --- | --- |
| 10 | 131,686 | 165,434 | 1.26× | 1.43 / 1.96 | 1.12 / 1.54 |
| 20 | 143,090 | 254,944 | 1.78× | 2.55 / 3.70 | 1.50 / 1.87 |
| 30 | 145,070 | 321,878 | 2.22× | 3.93 / 5.28 | 1.76 / 2.52 |
| 40 | 145,990 | 321,920 | 2.21× | 5.02 / 7.91 | 2.34 / 2.93 |
| 50 | 146,326 | 322,060 | 2.20× | 6.44 / 10.96 | 2.90 / 3.57 |

Per prefill GPU = total input tokens/s divided by the 4 prefill GPUs. Each request has a 67.5k-token prefix shared within its group and 7.5k unique tokens. About 90% of input tokens hit the prefix cache, and input tokens/s counts the cached tokens, so only about a tenth of the counted tokens are actually prefilled. The full setup is in [Test configuration](#test-configuration). Figure 1 shows the same results as a chart.

![Figure 1. MiniMax-M3.1 peak prefill throughput per prefill GPU and mean time to first token versus concurrency, day-0 SGLang recipe versus this post, on one 8× AMD Instinct™ MI355X node](images/prefill_peak_pd.png)

Figure 1. Peak prefill throughput per prefill GPU (left) and mean time to first token (right) on one 8× AMD Instinct™ MI355X node, day-0 recipe (TP4 prefill) versus this post (PP4 prefill), both feeding a TP4 decode server.

Peak decode in the same deployment, decode server on four GPUs with a full batch of N requests (75k-token prompts, 600 output tokens, 355 s of cool-down cycles per N), simulated accept length 3.5 in every row:

| Batch size N | Day 0, tok/s per decode GPU | This post, tok/s per decode GPU | Speed-up | Day 0 TPOT (ms) | This post TPOT (ms) |
| --- | --- | --- | --- | --- | --- |
| 10 | 607 | 622 | +2.5% | 4.12 | 4.02 |
| 20 | 917 | 996 | +8.6% | 5.45 | 5.02 |
| 30 | 1,232 | 1,330 | +8.0% | 6.09 | 5.64 |
| 40 | 1,484 | 1,599 | +7.7% | 6.74 | 6.25 |
| 50 | 1,630 | 1,813 | +11.2% | 7.67 | 6.89 |

Per decode GPU = total decode tokens/s divided by the 4 decode GPUs. The day-0 decode numbers were measured on a second node of the same type. The decode benchmark simulates the DSpark acceptance, as explained in [Decode Optimizations](#decode-optimizations).

Both tables come from the single-node PD deployment (method 2 in [How to Reproduce](#how-to-reproduce)), with the prefill and the decode peaks measured separately.

## Prefill Optimizations

### Where Prefill Time Goes

MiniMax-M3.1-Flash has 60 layers. Every layer runs MiniMax Sparse Attention (MSA): a lightweight index branch scores the KV cache in 128-token blocks, and each of the four KV-head groups then attends over only its top-16 blocks. After the first three dense layers, the MLP is a mixture of 128 routed experts (4 active per token) plus a shared expert. The routed experts run in MXFP4 and the attention and dense linear layers in FP8.

For a 75k-token prompt with a 67.5k-token cached prefix, each prefill chunk of new tokens still attends to the whole context, so a prefill step is dominated by four parts: the dense and attention GEMMs, the MoE experts, sparse attention, and the index branch, which scores every block of the context for every new token.

The day-0 recipe serves prefill with TP4. At TP4 every layer ends in an all-reduce across the four GPUs. In a profile of the optimized code at 20 concurrent requests, all-reduce time that is not hidden behind compute is 33% of all GPU time at TP4. With pipeline parallelism, each GPU owns 15 whole layers and only hands one hidden state per token to the next stage. This handoff overlaps with compute. PP4 needs 55% less GPU time per prefilled token than TP4 with the same code: 27.9 instead of 61.8 GPU-ms per 1,000 new tokens. About 60% of the difference is the all-reduce, which drops to 0.6% exposed communication. The rest is compute: each GPU runs whole layers on four times larger GEMM and MoE shapes, which run more efficiently (MoE 8.8 instead of 14.9 GPU-ms per 1,000 new tokens). Figure 2 breaks this GPU time down by module.

![Figure 2. GPU time per 1,000 new prefill tokens by module, TP4 versus PP4 with the optimized code at 20 concurrent requests](images/tp4_vs_pp4_gpu_time.png)

Figure 2. GPU time per 1,000 new prefill tokens, summed over four GPUs, by module, for TP4 and PP4 prefill servers with the same code (torch-profiler trace, steady window of 6 forward steps, 20 concurrent requests).

### 1. Pipeline-Parallel Prefill

The prefill server runs as PP4: four stages of 15 layers, one GPU each, with chunked prefill at 32,768 tokens so that several chunks are in flight across the stages. Three changes make this layout work and run at full speed:

- **Several KV heads per rank in the Gluon sparse attention kernel.** At TP1 each rank holds all four KV heads, and the KV heads select different blocks, so the Gluon sparse attention path, written for one KV head per rank, did not apply. Each (query, KV head) pair now runs as its own Gluon sequence that reads and writes its slices in place through strides, with the metadata built once per layer and the FP8 output for the output projection written directly. The output is bit-identical. The Gluon sparse attention kernel itself comes with the day-0 code, but only for one KV head per rank, so the day-0 code at PP4 falls back to the Triton sparse attention kernel. Running Gluon at TP1 adds 24.2% / 23.1% at 20 / 40 concurrent requests in the [step table](#prefill-step-by-step-from-the-day-0-recipe-at-tp4-to-the-optimized-pp4-server).
- **Stage-to-stage handoff over SDMA.** Hidden states and the residual go to the next stage as SDMA copies into its IPC-mapped buffer, signalled through a flag that the receiver waits on with `hipStreamWaitValue32`, instead of RCCL send/receive kernels. The transfer then no longer occupies compute units. In the step table it adds 4.2% / 6.6% at 20 / 40 concurrent requests.
- **Communication off the compute queue.** Transfers run on their own stream with one extra micro-batch in flight, and `GPU_MAX_HW_QUEUES=16` gives the compute and communication streams separate hardware queues so they do not serialize. In the step table this adds 10.9% / 12.1% at 20 / 40 concurrent requests.

PP4 also keeps the DSpark draft working: the draft reads target hidden states from five layers spread over all four stages, and those are relayed along the pipeline to the last stage.

### 2. Dense GEMMs

The attention and dense-MLP linear layers ship as MXFP8 (one E8M0 scale per 32 elements) and are served as block-scaled FP8. At TP1 their shapes are four times wider than at TP4 and were not in the tuned GEMM tables, so they fell back to a default 64×64 kernel.

- **Tuned TP1 tables.** Tuned rows for every token bucket from 144 to 32,768. In the step table they add 11–13%. The fused QKV+index weight (N = 9,856) is zero-padded to 9,984 at load so that it can use the fastest 192×256 tile, another 4–6%. Outputs are bit-identical to those from the default kernel. With the optimized code the QKV+index GEMM runs on the FlyDSL kernel below, and the padding no longer changes the throughput.
- **Power-of-two block-FP8 with a FlyDSL GEMM.** The MXFP8 → block-FP8 weight conversion now uses power-of-two scales, which is lossless for the weights. What changes is the activation quantization: the norm, SwiGLU and attention kernels that feed these GEMMs now emit FP8 activations with power-of-two 1×128 scales, and a FlyDSL GEMM applies both scales inside the gfx950 scaled MFMA instruction. This is 1.25–1.37× faster per GEMM than the tuned block-FP8 kernels at 23,200 tokens, and GEMM error against FP32 drops from 0.035 to 0.027. In traces of the benchmark load the dense GEMMs take 837 instead of 1,034 µs per call (median over all calls, 1.24×). In the step table it adds 7.2% / 7.8% at 20 / 40 concurrent requests.
- **Fused epilogue.** The shared expert's SwiGLU and FP8 quantization run in the epilogue of its gate/up GEMM (bit-identical).

### 3. Routed Experts (MXFP4 MoE)

The routed experts (128 experts, top-4, intermediate size 3,072 at TP1) run on AITER's MXFP4 fused MoE.

- **Stage-2 tile order.** At TP1, the second stage of the fused MoE runs its tiles in a two-group spatial order, which shortens the stage at prefill chunk sizes with unchanged error against an FP32 reference.
- **Fused input quantization.** The FFN norm emits the MXFP4 activations of the MoE's first stage directly.

### 4. MSA Index Branch

The index branch scores every 128-token block of the context for every new token and selects the top 16 per KV head, so its cost grows with context length. At TP1 one rank runs it for all four index heads.

- **Hand-scheduled HIP partial top-k kernel.** The partial top-k stage of the index branch runs as a hand-scheduled HIP kernel on gfx950, in which two heads per program share the staged index K: 1,723 → 1,441 µs per call, with bit-identical top-k indices. In traces of the benchmark load, on the NVFP4 index K, it takes 1,257 µs per call against 1,716 µs for the Triton kernel (median). In the step table it adds 3.6% / 5.4% at 20 / 40 concurrent requests, together with the MoE stage-2 tile order and fusions.
- **NVFP4 index K.** With the NVFP4 KV cache the same kernel reads the packed NVFP4 index K directly, with a stream-K schedule: 1,702 → 1,281 µs per call.

### 5. NVFP4 KV Cache in Prefill

The day-0 recipe stores the main KV cache in packed NVFP4 when DSpark is on, which holds 1.65× the tokens of an FP8 cache. We made prefill fast on it:

- Sparse prefill attention reads the packed NVFP4 KV for all KV heads in one launch: 2,545 µs per layer with an FP8 KV cache → 2,312 µs with NVFP4. In traces of the benchmark load the FP8 cache needs four per-head launches per layer, about 2,600 µs together, against one 2,501 µs NVFP4 launch (medians).
- 64-bit offsets in the decode and verify kernels remove a 2 GiB per-layer cache limit, which at TP1 capped a stage at about 3.7M tokens. Each PP4 stage now holds 18.16M KV tokens, 1.78× as many as it holds with an FP8 cache.

In the step table the NVFP4 KV cache adds 3.0% / 2.5% at 20 / 40 concurrent requests; its main benefit is the 1.78× KV capacity. GSM8K is unchanged.

### 6. Tokenization

At about 350k input tokens/s per prefill GPU, tokenization of 75k-token prompts becomes a bottleneck of its own. In a PD deployment both servers tokenize every request. We enabled the [fastokens](https://github.com/crusoecloud/fastokens) tokenizer backend (`--tokenizer-backend fastokens`) in the ROCm image. It encodes a 75k-token prompt in 12 ms instead of 196 ms with the Hugging Face tokenizer (16×) and produces identical token IDs, so one tokenizer process per server is enough. On the optimized PP4 server, compared with the Hugging Face tokenizer and 8 tokenizer workers, fastokens gives +48% at 10 concurrent requests (243k vs 164k input tokens/s per prefill GPU, median of four runs; mean TTFT 0.77 vs 1.15 s), +6.7% at 20 and +1.4% at 40, where the forward pass is the limit.

On the PD pair, where both servers tokenize every request, fastokens takes prefill at 10 concurrent requests from 140.7k to 163.6k input tokens/s per prefill GPU (+16%), and one tokenizer process per server replaces the 8 tokenizer workers that the Hugging Face tokenizer needed. Two fastokens-specific points are handled in the launch scripts:

- **Version.** Use fastokens 0.3.5, which the ROCm image pins. In 0.3.3 and 0.3.4 the HTTP process can deadlock when an image request changes the configuration of the shared tokenizer while a text request is being encoded.
- **Long chat prompts.** SGLang's parallel prompt encoder, used for chat prompts of 32k characters and more, calls `num_special_tokens_to_add`, which fastokens does not implement, so the request fails with HTTP 500. The scripts set `SGLANG_PARALLEL_PROMPT_ENCODE=0`, which costs about 1 ms per 75k-token chat prompt with fastokens.

### ROCm Deployment Note: Keep Tokenizer Workers Off the Scheduler's GPU

KFD maps at most 24 user compute queues per GPU; beyond that, queues are time-sliced. A PP4 stage with `GPU_MAX_HW_QUEUES=16` uses 17, and tokenizer workers that preprocessed images on the GPU each opened two more on the first GPU, which stalled the first stage and halved prefill throughput. On ROCm, SGLang now preprocesses images in the tokenizer on the CPU (`SGLANG_ROCM_MM_PREPROCESS_ON_GPU=1` restores the GPU path).

### Prefill Step by Step: From the Day-0 Recipe at TP4 to the Optimized PP4 Server

The prefill server alone on four GPUs (method 1 in [How to Reproduce](#how-to-reproduce), not PD), starting from the day-0 recipe at TP4. Each row adds one change, all measured in one session on the same node with the same load: per prefill GPU = total ÷ 4, about 90% prefix hit. The day-0 recipe runs DSpark, which turns on the NVFP4 KV cache; here DSpark is off in every row, so the KV cache is FP8 until the NVFP4 KV row (with DSpark on, the day-0 TP4 prefill server is about 1.5% slower). Up to the fastokens row the servers use the Hugging Face tokenizer with 8 tokenizer workers.

| Step | 20 concurrent, tok/s per prefill GPU | 40 concurrent, tok/s per prefill GPU |
| --- | --- | --- |
| Day-0 recipe, TP4 | 149.8k | 151.6k |
| Day-0 code as PP4 (Triton sparse attention) | 171.4k (+14.4%) | 172.7k (+13.9%) |
| + Gluon sparse attention | 212.9k (+24.2%) | 212.6k (+23.1%) |
| + PP communication overlap | 236.1k (+10.9%) | 238.4k (+12.1%) |
| + TP1 GEMM tables | 263.1k (+11.4%) | 269.6k (+13.1%) |
| + QKV+index padding | 277.6k (+5.5%) | 280.2k (+3.9%) |
| + HIP index partial top-k, MoE stage-2 tile order, fusions | 287.6k (+3.6%) | 295.5k (+5.4%) |
| + FlyDSL power-of-two FP8 GEMMs | 308.5k (+7.2%) | 318.6k (+7.8%) |
| + SDMA stage handoff | 321.5k (+4.2%) | 339.6k (+6.6%) |
| + NVFP4 KV cache | 331.3k (+3.0%) | 348.2k (+2.5%) |
| + fastokens | 353.6k (+6.7%) | 353.1k (+1.4%) |

Together the changes give 2.36× / 2.33× the day-0 TP4 prefill throughput at 20 / 40 concurrent requests. The percentage in each cell is the gain over the row above. The PP communication row also switches from the day-0 launch arguments to those of the PP4 recipe and includes the tokenizer fix from the [ROCm deployment note](#rocm-deployment-note-keep-tokenizer-workers-off-the-schedulers-gpu), which 16 hardware queues require. Each step's gain depends on the steps before it, so the individual gains should not be added or applied out of order. Figure 3 plots the 40-concurrent-request column of the table.

![Figure 3. Prefill throughput per prefill GPU at 40 concurrent requests, from the day-0 recipe at TP4 to the optimized PP4 server, one change at a time](images/pp4_prefill_steps.png)

Figure 3. The prefill server alone at 40 concurrent requests, from the day-0 recipe at TP4 to the optimized PP4 server, one change at a time (data of the table above).

## Prefill and Decode on One Node

In the PD layout a PP4 prefill server hands each request's KV cache to a TP4 decode server through Mooncake on the same node. Every prefill stage holds all four KV heads of its 15 layers, while each decode rank holds one KV head of all 60 layers, so the transfer is sliced by KV head. The prefill side gathers each decode rank's heads on the GPU and sends runs of consecutive pages, and with DSpark the decode server keeps its prefix cache, so a shared prefix it already holds is not transferred again. Figure 4 shows this layout.

![Figure 4. Single-node PD layout: a PP4 prefill server on GPUs 4–7 hands each request's KV cache, sliced by KV head, to a TP4 decode server on GPUs 0–3](images/pd_layout.png)

Figure 4. The single-node PD layout. Each prefill stage holds all four KV heads of its 15 layers; each decode rank holds one KV head of all 60 layers.

The PD pair reaches less prefill throughput per prefill GPU than the same PP4 server alone (method 1):

| Concurrency | PP4 prefill alone, tok/s per prefill GPU | PD pair, tok/s per prefill GPU | PD vs alone |
| --- | --- | --- | --- |
| 10 | 240,956 | 163,618 | 68% |
| 20 | 353,330 | 249,321 | 71% |
| 30 | 353,764 | 313,692 | 89% |
| 40 | 353,955 | 314,110 | 89% |

Both columns use the fastokens tokenizer and about 90% prefix hit. The PD column was measured in a separate run on the same node, so it differs by a few percent from the peak numbers in [Results at a Glance](#results-at-a-glance). In PD each request also passes through the router, goes through tokenization on both servers and has its KV transferred, and the prefill server also runs the prefill of the DSpark draft; we did not measure how much each of these costs.

### Where the PD Gain Comes From

Prefill per prefill GPU (total ÷ 4) at 40 concurrent requests, PD on one node, same benchmark:

| Prefill server | tok/s per prefill GPU | vs Day 0 |
| --- | --- | --- |
| Day 0, TP4 | 145,990 | 1.00× |
| This post's code, TP4 | 152,144 | 1.04× |
| This post's code, PP4 | 321,919 | 2.21× |

With the prefill server kept at TP4, the kernel and tokenizer changes add 4%. Almost all of the gain needs the PP4 layout, together with the TP1 kernels that make it fast. The same holds for a prefill server on its own: with all of this post's code, TP4 saturates at 165k input tokens/s per prefill GPU and PP4 reaches 353k (2.14×).

### Under Continuous Load, Once the KV Caches Evict

All numbers above flush both caches and warm the level's prefixes first, so every level starts from the same state and nothing is evicted. Under a continuous load without flushes, once the radix caches fill, a request's decode pages end up scattered, the number of copies per request grows, and KV transfer becomes the bottleneck: peak prefill drops well below the numbers above. We are working on a transfer path that does not depend on page fragmentation.

## Decode Optimizations

Prefill sets time to first token, but a PD deployment is only as good as its decode server, which has to keep up with the KV cache that the faster prefill server produces. The decode server runs TP4 with DSpark speculative decoding and the NVFP4 KV cache. Four changes, described below, shorten every decode and verify step, and their gains grow with the batch size: at 50 concurrent requests, turning them off one at a time raises the time per output token (TPOT) by 1.6% to 10.7%. Compared with day 0, peak decode in the PD deployment is 2.5% to 11.2% higher per decode GPU ([Results at a Glance](#results-at-a-glance)). We measure each change by turning it off on one decode server ([One feature off at a time](#one-feature-off-at-a-time-in-decode)).

> **How the decode numbers were measured.** The DSpark accept length, the number of tokens a verify step emits (the accepted draft tokens plus the token the target model produces itself), depends on the text being generated. To keep the decode measurements reproducible, the decode benchmark simulates acceptance with `SGLANG_SIMULATE_ACC_LEN=3.5`: the draft and target forward passes run as served, but each verify step keeps 2 or 3 of the 7 draft tokens with equal probability, so every step emits 3 or 4 tokens. That is a mean accept length of 3.5 tokens per step, or 2.5 of 7 draft tokens accepted (acceptance rate 0.36). The generated text in these runs is not meaningful. Of the prefill numbers above, only the PD ones run DSpark, with real acceptance; the single-server prefill measurements run without DSpark.

With real acceptance, the accept length depends on the content and is the same for every serving layout. Mean tokens per verify step on the same build, DSpark with 7 draft tokens, greedy decoding:

| Dataset | PD, PP4 → TP4 | PD, TP4 → TP4 | Colocated TP4 |
| --- | --- | --- | --- |
| GSM8K, first 200 questions (5-shot chat) | 4.74 | 4.68 | 4.67 |
| ShareGPT, first turns of 40 conversations | 2.87 | 2.84 | 2.76 |

Compared prompt by prompt, PP4 → TP4 and TP4 → TP4 differ by +0.07 ± 0.04 tokens per step on GSM8K and +0.02 ± 0.05 on ShareGPT (mean ± standard error), so neither pipeline-parallel prefill nor PD disaggregation changes the acceptance. The simulated 3.5 sits between the two: for content like GSM8K, whose real accept length is 4.7, the decode throughput reported in this post is conservative, and a real deployment would emit more tokens per verify step and decode faster; for open-ended chat like the ShareGPT turns (2.8) it would decode slower.

### 1. Indexer Context Parallelism for the DSpark Verify

The MSA index branch scores the whole KV cache for every query row, so at long context it dominates the attention part of a decode step, and DSpark makes it worse because each request verifies a block of 8 rows (the draft block of 7 plus one). On the TP4 decode server we run the index branch with context parallelism (`SGLANG_MINIMAX_M3_INDEXER_CP=1`): the index cache is replicated on the four ranks, each rank scores a slice of the context, and the ranks exchange only their top-k candidates over IPC before selecting the final 16 blocks. The index-value layers keep using TP. It applies to decode on gfx950 with TP4 and requires the static verify schedule, in which every request verifies its whole draft block (`SGLANG_RAGGED_VERIFY_MODE=static`).

With the NVFP4 index cache, each rank scores its quarter of a request's index-K blocks for all four index heads in one tile, and writes its candidates straight into the IPC receive buffer of the rank that owns the head instead of an all-gather. CP engages from 12 verify requests up; smaller batches keep the per-rank selector.

CP is aimed at long contexts: the index work it splits grows linearly with the context length. At the 75k-token prompts of our decode benchmark, turning CP off changes TPOT by −0.5% to +1.6%, within run-to-run spread (at 10 concurrent requests CP does not engage).

### 2. Row-Wise FP8 Dense GEMM for Decode-Sized M

A DSpark verify of 17 or more requests gives the dense linear layers 144 to 1,024 tokens per step. Above 128 tokens these layers used to leave the row-wise (per-token, per-channel FP8) FlyDSL GEMM for the block-scaled FP8 GEMM, which runs these shapes at only 1–1.5 TB/s. We added tuned FlyDSL rows for the eight TP4 dense shapes at every verify size from 144 to 1,024 and raised the row-wise limit to M = 1,024 (`SGLANG_MXFP8_DENSE_PTPC_MAX_M`, controlled by `SGLANG_OPT_MINIMAX_M3_AMD_ROWWISE_DENSE_DECODE`). Summed over the eight shapes, GEMM time drops by about 30% at every M (M = 256: 125 → 90 µs; M = 1,024: 260 → 183 µs). Decode with 1 to 16 requests and prefill chunks above 1,024 tokens keep their existing kernels. On the decode server, turning it off raises TPOT by 1.4% at 30 and 3.3% at 50 concurrent requests; with 10 requests (80 verify rows) the dense linear layers stay on the row-wise path either way, and the difference is within noise.

### 3. DSpark Draft: Vocab-Sharded Markov Steps

The DSpark draft used to project its block through the target `lm_head` shard and all-gather the full `[batch × block, vocab]` base logits, which cost about 0.8 ms per step at 64 requests on TP4. It then ran every Markov step over the whole vocabulary. Now the base and step logits stay sharded over the vocabulary across the TP ranks: each rank adds the step bias from its own rows to its `lm_head` slice, and each Markov step exchanges only per-block candidates. The kept step logits are gathered once for a sampled accept and never for an all-greedy batch. It applies when the target `lm_head` splits the vocabulary into equal TP slices, so not under PP, DP attention or TP1, which is the case for the TP4 decode server (`SGLANG_OPT_MINIMAX_M3_AMD_DRAFT_VOCAB_SHARD`). Turning it off raises TPOT by 0.8%, 1.7% and 4.5% at 10, 30 and 50 concurrent requests: the all-gather and the full-vocabulary Markov steps grow with the batch.

### 4. NVFP4 KV in Decode and Verify, and a Decode Prefix Cache

The 64-bit offsets from [prefill section 5](#5-nvfp4-kv-cache-in-prefill) also apply to the decode and verify kernels, which lets the decode server hold the same large NVFP4 cache as the prefill stages. With DSpark, the decode server also keeps its radix cache on (`--disaggregation-decode-enable-radix-cache`), as described in [Prefill and Decode on One Node](#prefill-and-decode-on-one-node), so a shared prefix is held in decode memory and does not have to be transferred again.

NVFP4 KV also reads roughly half the KV bytes of FP8 (4-bit values plus one FP8 scale per 16) in every decode and verify step. With the FP8 KV cache instead, TPOT rises by 3.0%, 5.8% and 10.7% at 10, 30 and 50 concurrent requests, the largest of the four decode changes.

### One Feature Off at a Time in Decode

These measurements use method 1 from [How to Reproduce](#how-to-reproduce): one TP4 server with the decode settings of the PD deployment (DSpark with 7 draft tokens, static verify, NVFP4 KV cache, simulated accept length 3.5) and a long-prompt decode benchmark: The prompts in each of the four groups share a 67.5k-token prefix. Each request adds 7.5k unique input tokens and generates 600 output tokens. The benchmark flushes the cache, sends the load once to fill it, and measures the identical second pass, whose prompts are 99.8% cached, so the measured time is almost all decode. Each row turns one feature off; the optimized server runs 3 times and each variant 2 times.

| Feature turned off | TPOT, 10 concurrent | TPOT, 30 concurrent | TPOT, 50 concurrent |
| --- | --- | --- | --- |
| None (optimized server) | 4.04 ms | 5.77 ms | 7.44 ms |
| NVFP4 KV cache (FP8 KV instead) | +3.0% | +5.8% | +10.7% |
| Vocab-sharded DSpark draft | +0.8% | +1.7% | +4.5% |
| Row-wise FP8 GEMM up to M = 1,024 | −0.8% | +1.4% | +3.3% |
| Indexer context parallelism | −0.5% | −0.2% | +1.6% |

Run-to-run TPOT spread is at most 2.7% for any row and concurrency. Output throughput of the optimized server is 475, 913 and 1,417 tokens/s per decode GPU (total divided by 4) at 10, 30 and 50 concurrent requests. This closed-loop benchmark makes throughput noisier than TPOT, so we compare TPOT. Figure 5 plots the increases of the table.

![Figure 5. Increase in time per output token when one feature of the optimized TP4 decode server is turned off, at 10, 30 and 50 concurrent requests](images/decode_ablation.png)

Figure 5. Increase in time per output token when one feature of the optimized TP4 decode server is turned off (data of the table above).

## Accuracy

Pipeline parallelism splits the same layers across GPUs and does not change the arithmetic. The GEMM, indexer and attention changes in this post are either bit-identical to the kernels they replace or lower-error against an FP32 reference, as noted in each section. The weight conversion to power-of-two block-FP8 is lossless, but the power-of-two activation scales and the NVFP4 KV cache do change numerics, so we checked task accuracy.

On the first 200 GSM8K questions (chat), the day-0 PD recipe scores 0.97 and this post's PD recipe 0.96–0.975 over its runs. With all of this post's optimizations, greedy decoding and real DSpark acceptance, the same questions score 0.975 on PD with PP4 prefill and TP4 decode, 0.98 on PD with TP4 prefill and TP4 decode, and 0.99 on a colocated TP4 server.

## How to Reproduce

The commands below need the `MiniMaxAI/MiniMax-M3.1-Flash` checkpoint on an 8× AMD Instinct™ MI355X node and the image `sabreshao/sglang:v0.5.20-rocm720-mi35x-minimax-m31-flash-opt-20261117` (digest `sha256:0bc72579d1dc66d37d9756bb4f6364780d56bf44a64c3a50a3869b4464f2d9f6`), which contains the code of this post and fastokens 0.3.5. [TBD: upstream pull request links.]

We measure in two ways:

- **Method 1, one server at a time.** A PP4 prefill server or a TP4 decode server runs alone on four GPUs, and the load exercises only its phase: prefill requests ask for one output token, and decode requests reuse prompts that are already in the prefix cache. Without KV transfer, router or a second server, runs are short and repeat within a few percent, so we used this method while optimizing and for the per-feature numbers: the step-by-step table, the trace comparison and the decode sections, including the decode one-feature-off table.
- **Method 2, single-node PD.** The prefill server, the decode server and the router run together on one node, as in a deployment, and we measure the peak prefill and the peak decode of that deployment separately. These numbers include the KV transfer, the router, tokenization on both servers and, with DSpark, the draft's prefill on the prefill server, so prefill throughput is lower than in method 1. Results at a Glance, Figure 1, the peak decode table and [Where the PD gain comes from](#where-the-pd-gain-comes-from) use this method.

### 1. Start the Container

```bash
docker pull sabreshao/sglang:v0.5.20-rocm720-mi35x-minimax-m31-flash-opt-20261117
docker run -it --rm \
  --device=/dev/kfd --device=/dev/dri --group-add video \
  --ipc=host --shm-size 64g --network host \
  -v $HOME/.cache/huggingface:/root/.cache/huggingface \
  sabreshao/sglang:v0.5.20-rocm720-mi35x-minimax-m31-flash-opt-20261117 bash
```

### 2. Method 1: Prefill on One PP4 Server

The server runs on the first four visible GPUs:

```bash
export SGLANG_USE_AITER=1
export GPU_MAX_HW_QUEUES=16                      # separate hardware queues for compute and PP communication
export SGLANG_PP_COMM_OVERLAP=1                  # PP send/receive on its own stream
export SGLANG_PP_SDMA=1                          # hand hidden states to the next stage over SDMA
export SGLANG_MINIMAX_M3_AMD_KV_FORMAT=nvfp4     # NVFP4 KV cache
export SGLANG_OPT_MINIMAX_M3_AMD_PAD_QKV_INDEX=1 # pad QKV+index N from 9,856 to 9,984
export SGLANG_PARALLEL_PROMPT_ENCODE=0           # required with fastokens

python3 -m sglang.launch_server \
  --model-path MiniMaxAI/MiniMax-M3.1-Flash --trust-remote-code \
  --tp-size 1 --pp-size 4 --pp-async-batch-depth 1 \
  --fp8-gemm-backend aiter \
  --chunked-prefill-size 32768 \
  --mem-fraction-static 0.8 \
  --tokenizer-backend fastokens
```

The FlyDSL kernels compile just in time on the first long prefill of each rank, which takes 10–17 s once, so send one request of at least 1,024 tokens before you benchmark.

Each request has a 67,500-token prefix shared within its group of 50, 7,500 unique tokens and one output token. Before each concurrency level, flush the cache and send one request per group, so that only the unique tokens are prefilled (about 90% of the prompt tokens hit the cache):

```bash
gsp() {  # <prompts per group> <concurrency>
  python3 -m sglang.benchmark.serving --backend sglang --dataset-name generated-shared-prefix \
    --model MiniMaxAI/MiniMax-M3.1-Flash --base-url http://127.0.0.1:30000 \
    --num-prompts $((20 * $1)) --max-concurrency $2 --request-rate inf \
    --gsp-num-groups 20 --gsp-prompts-per-group $1 --gsp-system-prompt-len 67500 --gsp-question-len 7500 \
    --gsp-output-len 1 --gsp-range-ratio 1.0 --seed 42 --disable-tqdm
}
for c in 20 40; do
  curl -s -X POST http://127.0.0.1:30000/flush_cache
  gsp 1 20    # warm-up, not measured
  gsp 50 $c   # measured: input token throughput, divided by 4 for per prefill GPU
done
```

The benchmark's input token throughput counts the cached prefix tokens.

### 3. Method 1: Decode on One TP4 Server

The decode server runs the settings of the PD decode server without disaggregation, with DSpark and the NVFP4 KV cache, on the first four visible GPUs:

```bash
export SGLANG_USE_AITER=1
export SGLANG_MINIMAX_M3_INDEXER_CP=1      # indexer context parallelism for the DSpark verify
export SGLANG_SIMULATE_ACC_LEN=3.5         # benchmarking only, see below
export SGLANG_PARALLEL_PROMPT_ENCODE=0     # required with fastokens

python3 -m sglang.launch_server \
  --model-path MiniMaxAI/MiniMax-M3.1-Flash --trust-remote-code \
  --tp-size 4 \
  --speculative-algorithm DSPARK --speculative-dspark-block-size 7 --speculative-use-block-verification \
  --kv-cache-dtype fp8_e4m3 \
  --disable-shared-experts-fusion \
  --max-running-requests 128 --cuda-graph-max-bs-decode 128 --mem-fraction-static 0.8 \
  --chunked-prefill-size 32768 --fp8-gemm-backend aiter \
  --tokenizer-backend fastokens \
  --reasoning-parser minimax-m3 --tool-call-parser minimax-m3
```

With DSpark the KV cache defaults to NVFP4. `SGLANG_SIMULATE_ACC_LEN=3.5` makes every verify step emit 3 or 4 tokens with equal probability, a mean of 3.5 tokens (2.5 of 7 draft tokens accepted), whatever the draft proposes. The decode cost then no longer depends on the generated text, and runs are reproducible (see [Decode Optimizations](#decode-optimizations)). The generated text is meaningless in this mode, so do not serve real traffic with it.

The load is 4 groups of prompts with a 67,500-token shared prefix, 7,500 unique tokens and 600 output tokens. At each concurrency, flush the cache, send the load once to fill it, and measure the identical second pass, whose prompts are about 99.8% cached, so it is almost all decode:

```bash
for c in 10 30 50; do
  ppg=$(( (c + 1) / 2 )); [ $ppg -lt 16 ] && ppg=16
  curl -s -X POST http://127.0.0.1:30000/flush_cache
  for pass in fill measure; do
    python3 -m sglang.benchmark.serving --backend sglang --dataset-name generated-shared-prefix \
      --model MiniMaxAI/MiniMax-M3.1-Flash --base-url http://127.0.0.1:30000 \
      --num-prompts $((4 * ppg)) --max-concurrency $c --request-rate inf \
      --gsp-num-groups 4 --gsp-prompts-per-group $ppg --gsp-system-prompt-len 67500 --gsp-question-len 7500 \
      --gsp-output-len 600 --gsp-range-ratio 1.0 --gsp-fast-prepare --seed 42 --disable-tqdm
  done
done
```

We report the mean TPOT of the second pass.

### 4. Method 2: Serve Prefill and Decode on One Node

A PP4 prefill server on GPUs 4–7 and a TP4 decode server on GPUs 0–3 run behind the SGLang router. KV moves between them over Mooncake with intra-node HIP IPC, so no RDMA NIC is needed. Make all eight GPUs visible:

```bash
export SGLANG_USE_AITER=1
export GPU_MAX_HW_QUEUES=16
export SGLANG_PP_COMM_OVERLAP=1
export SGLANG_PP_SDMA=1
export SGLANG_PP_SDMA_BUF_MB=2048          # room for the DSpark draft's captures in each PP handoff
export SGLANG_OPT_MINIMAX_M3_AMD_PAD_QKV_INDEX=1
export SGLANG_MINIMAX_M3_INDEXER_CP=1
export SGLANG_PARALLEL_PROMPT_ENCODE=0
export MC_TCP_ENABLE_CONNECTION_POOL=1     # reuse Mooncake TCP connections for the aux buffers
export MC_HIP_NUM_STREAMS=1                # one Mooncake copy stream per GPU
SIM=0                                      # 3.5 for the decode measurement

COMMON="--model-path MiniMaxAI/MiniMax-M3.1-Flash --trust-remote-code \
  --kv-cache-dtype fp8_e4m3 --disable-shared-experts-fusion --tokenizer-backend fastokens --enable-metrics \
  --disaggregation-transfer-backend mooncake --speculative-algorithm DSPARK --speculative-dspark-block-size 7"

python3 -m sglang.launch_server $COMMON --port 30001 --base-gpu-id 4 \
  --tp-size 1 --pp-size 4 --pp-async-batch-depth 1 \
  --disaggregation-mode prefill --disaggregation-bootstrap-port 30003 \
  --chunked-prefill-size 32768 --fp8-gemm-backend aiter --mem-fraction-static 0.8 &
SGLANG_SIMULATE_ACC_LEN=$SIM python3 -m sglang.launch_server $COMMON --port 30002 --base-gpu-id 0 \
  --tp-size 4 --speculative-use-block-verification \
  --disaggregation-mode decode --disaggregation-decode-enable-radix-cache \
  --max-running-requests 128 --cuda-graph-max-bs-decode 128 --mem-fraction-static 0.8 \
  --reasoning-parser minimax-m3 --tool-call-parser minimax-m3 --decode-log-interval 10 &

# start the router once both servers answer /health
python3 -m sglang_router.launch_router --pd-disaggregation \
  --prefill http://127.0.0.1:30001 30003 --decode http://127.0.0.1:30002 --port 30000
```

The decode server keeps its radix cache (`--disaggregation-decode-enable-radix-cache`), so a prefix it already holds is not transferred again. With `SIM=0` the decode server uses real DSpark acceptance.

### 5. Method 2: Peak Prefill

Launch with `SIM=0`. The benchmark is a closed loop through the router. Each request has a 67,500-token prefix shared within its group, 7,500 unique tokens and one output token. Flush both servers' caches and warm the level's four prefixes before each concurrency level:

```bash
for c in 10 20 30 40 50; do
  curl -s -X POST http://127.0.0.1:30001/flush_cache   # prefill server
  curl -s -X POST http://127.0.0.1:30002/flush_cache   # decode server
  # warm-up: one request per prefix group with the same seed (not timed)
  python3 -m sglang.benchmark.serving --backend sglang --dataset-name generated-shared-prefix \
    --model MiniMaxAI/MiniMax-M3.1-Flash --base-url http://127.0.0.1:30000 \
    --num-prompts 4 --max-concurrency 4 --request-rate inf \
    --gsp-num-groups 4 --gsp-prompts-per-group 1 --gsp-system-prompt-len 67500 --gsp-question-len 7500 \
    --gsp-output-len 1 --gsp-range-ratio 1.0 --seed $c --disable-tqdm
  # measured run
  python3 -m sglang.benchmark.serving --backend sglang --dataset-name generated-shared-prefix \
    --model MiniMaxAI/MiniMax-M3.1-Flash --base-url http://127.0.0.1:30000 \
    --num-prompts 1000 --max-concurrency $c --request-rate inf \
    --gsp-num-groups 4 --gsp-prompts-per-group 250 --gsp-system-prompt-len 67500 --gsp-question-len 7500 \
    --gsp-output-len 1 --gsp-range-ratio 1.0 --seed $c --disable-tqdm
done
```

Input tokens/s is the increase of the prefill server's `sglang:prompt_tokens_total` counter (from `/metrics` on port 30001) over the run, divided by the benchmark duration. It counts cached prefix tokens. Divide by 4 for per prefill GPU.

### 6. Method 2: Peak Decode

Launch with `SIM=3.5`. In a closed loop the decode batch is rarely full, because requests join one at a time as their prefill and KV transfer finish. To measure a full batch of exactly N requests, repeat this cycle for about six minutes per N:

1. Slow the decode server down so that each step sleeps 1 s: `curl -X POST http://127.0.0.1:30002/slow_down -d '{"forward_sleep_time": 1}'`.
2. Send N requests through the router with the 75k-token prompts above, `max_new_tokens` 600, `ignore_eos` and temperature 0.
3. Poll `sglang:num_running_reqs` on `http://127.0.0.1:30002/metrics` until it reaches N.
4. Release the decode server with `-d '{"forward_sleep_time": null}'` and wait for the N responses.

Decode throughput is the mean `gen throughput` of the decode server's `Decode batch` log lines with `#running-req` equal to N, written after the release (drop the first one of each cycle, which can include a slowed step). Divide by 4 for per decode GPU. TPOT is N divided by that throughput.

## Test Configuration

- **Hardware and software:** one 8× AMD Instinct™ MI355X node, ROCm 7.2, image `sabreshao/sglang:v0.5.20-rocm720-mi35x-minimax-m31-flash-opt-20261117` (digest `sha256:0bc72579d1dc66d37d9756bb4f6364780d56bf44a64c3a50a3869b4464f2d9f6`): the day-0 image `lmsysorg/sglang:dev-minimax-m31-flash-mi35x` with the SGLang Python package of our pre-release development branch and fastokens 0.3.5 [TBD: SGLang, AITER and FlyDSL versions], measured in early November 2026. All numbers in this post come from this pre-release build.
- **Model:** `MiniMaxAI/MiniMax-M3.1-Flash`, with the NVFP4 routed experts converted to MXFP4 at load, DSpark with block size 7 and block verification, and the NVFP4 KV cache. The index top-k is shared by adjacent sparse layers, which is the day-0 default, in both the baseline and this post's runs.
- **Day-0 baseline:** the day-0 SGLang image with TP4 prefill and TP4 decode, the cookbook arguments, and the Hugging Face tokenizer with 8 tokenizer workers. Two fixes are applied on top: the tuned AITER tables that the day-0 code snapshot left out, and a Mooncake memory-registration workaround on ROCm ([kvcache-ai/Mooncake#3546](https://github.com/kvcache-ai/Mooncake/issues/3546)), without which PD with DSpark writes every layer of the NVFP4 KV into the first layer on the decode server and returns wrong answers. The baseline numbers are the day-0 measurements for the same model, DSpark and NVFP4 KV settings. Its cache warm-up before each level is 100 requests, ours is one request per prefix group, and its decode numbers were measured on a second node of the same type.
- **Method 1, prefill (single PP4 server):** closed loop, 1,000 requests per concurrency level in 20 prefix groups, 67.5k shared and 7.5k unique tokens per request, 1 output token, cache flushed and each group's prefix warmed before each level (about 90% prefix hit). No DSpark. Per prefill GPU is the benchmark's input throughput divided by 4. Each step-by-step row is one run, except the last two, which are the means of 2 and 3 runs.
- **Method 1, decode (single TP4 server):** DSpark with simulated acceptance, 4 prefix groups of 67.5k shared and 7.5k unique tokens, 600 output tokens; at each concurrency the cache is flushed and filled, and the second, 99.8% cached pass is measured. The optimized server ran 3 times and each one-feature-off variant 2 times.
- **Method 2, peak prefill (single-node PD):** closed loop through the SGLang router, 1,000 requests per concurrency level in 4 prefix groups, 67.5k shared and 7.5k unique tokens per request, 1 output token. Both caches are flushed and the level's prefixes warmed before each level, which gives about 90% prefix hit and no eviction. Real DSpark acceptance. Input tokens/s is the prefill server's prompt-token counter divided by the benchmark duration; per prefill GPU is divided by 4.
- **Method 2, peak decode (single-node PD):** full batches of 10 to 50 requests with 75k-token prompts and 600 output tokens, built with the slow-down and release cycle above, 355 s of cycles per batch size, simulated acceptance. Per decode GPU is divided by 4.
- **Simulated acceptance:** `SGLANG_SIMULATE_ACC_LEN=3.5`, each verify step emits 3 or 4 tokens with equal probability, 2.5 of 7 draft tokens accepted on average.
- **Traces:** PyTorch Profiler traces of the method 1 prefill server at 20 concurrent requests, six steady-state steps; per-kernel times are medians over calls.

Results on other hardware, software versions, settings or workloads will differ.

## Summary

In this blog, you explored how to serve MiniMax-M3.1 faster with SGLang on a single 8× AMD Instinct™ MI355X node. You saw how running the prefill server as four pipeline stages (PP4) instead of TP4 removes the per-layer all-reduces from the prefill path, and how overlapped PP communication and an SDMA stage handoff hide the stage-to-stage transfers behind compute. Kernels tuned and rewritten for the shapes PP4 creates make that layout fast: Gluon sparse attention with several KV heads per rank, FlyDSL power-of-two FP8 GEMMs, a hand-scheduled index top-k kernel and the NVFP4 KV cache. Compared with the day-0 SGLang recipe in the same disaggregated layout, peak prefill throughput rises from 146.3k to 322.1k input tokens/s per prefill GPU (2.20×), and mean TTFT at 50 concurrent requests falls from 6.44 s to 2.90 s. Almost all of the prefill gain needs PP4 together with these kernels; at TP4 the kernel and tokenizer changes alone add only 4%. On the decode server, the NVFP4 KV cache in decode and verify, a vocabulary-sharded DSpark draft, row-wise FP8 GEMMs and indexer context parallelism raise peak decode by 2.5% to 11.2% per decode GPU.

The same approach can help other long-context and agentic workloads on AMD Instinct GPUs. When per-layer all-reduces dominate a tensor-parallel prefill, pipeline parallelism can remove them, provided the kernels are tuned for the new per-GPU shapes. Measuring prefill and decode separately, with a simulated accept length for speculative decoding, gives reproducible numbers to optimize against. You can reproduce the results in this post with the public image and the commands in [How to Reproduce](#how-to-reproduce).

Next, we plan to finish the work on KV transfer under continuous load, once the caches start to evict and pages fragment, and to upstream these changes to SGLang, AITER and FlyDSL. Try it on your own long-context workloads and tell us what you see.

## Acknowledgements

We thank the MiniMax model team for MiniMax-M3.1 and for their support on day 0, the SGLang community and SGLang AMD maintainers for the serving framework and reviews, the [Mooncake](https://github.com/kvcache-ai/Mooncake) team for the KV transfer engine, the [AITER](https://github.com/ROCm/aiter) and [FlyDSL](https://github.com/ROCm/FlyDSL) developers for the kernel libraries this work builds on, and the [fastokens](https://github.com/crusoecloud/fastokens) authors for the fast tokenizer backend. [TBD: confirm names and wording with each team.]

## Disclaimers

The information presented in this document is for informational purposes only
and may contain technical inaccuracies, omissions, and typographical errors.
The information contained herein is subject to change and may be rendered
inaccurate for many reasons, including but not limited to product and roadmap
changes, component and motherboard version changes, new model and/or product
releases, product differences between differing manufacturers, software
changes, BIOS flashes, firmware upgrades, or the like. Any computer system has
risks of security vulnerabilities that cannot be completely prevented or
mitigated. AMD assumes no obligation to update or otherwise correct or revise
this information. However, AMD reserves the right to revise this information
and to make changes from time to time to the content hereof without obligation
of AMD to notify any person of such revisions or changes. THIS INFORMATION IS
PROVIDED "AS IS." AMD MAKES NO REPRESENTATIONS OR WARRANTIES WITH RESPECT TO
THE CONTENTS HEREOF AND ASSUMES NO RESPONSIBILITY FOR ANY INACCURACIES, ERRORS,
OR OMISSIONS THAT MAY APPEAR IN THIS INFORMATION. AMD SPECIFICALLY DISCLAIMS
ANY IMPLIED WARRANTIES OF NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR
ANY PARTICULAR PURPOSE. IN NO EVENT WILL AMD BE LIABLE TO ANY PERSON FOR ANY
RELIANCE, DIRECT, INDIRECT, SPECIAL, OR OTHER CONSEQUENTIAL DAMAGES ARISING
FROM THE USE OF ANY INFORMATION CONTAINED HEREIN, EVEN IF AMD IS EXPRESSLY
ADVISED OF THE POSSIBILITY OF SUCH DAMAGES.

Third-party content is licensed to you directly by the third party that owns
the content and is not licensed to you by AMD. ALL LINKED THIRD-PARTY CONTENT
IS PROVIDED "AS IS" WITHOUT A WARRANTY OF ANY KIND. USE OF SUCH THIRD-PARTY
CONTENT IS DONE AT YOUR SOLE DISCRETION AND UNDER NO CIRCUMSTANCES WILL AMD BE
LIABLE TO YOU FOR ANY THIRD-PARTY CONTENT. YOU ASSUME ALL RISK AND ARE SOLELY
RESPONSIBLE FOR ANY DAMAGES THAT MAY ARISE FROM YOUR USE OF SUCH THIRD-PARTY
CONTENT.

AMD, the AMD Arrow logo, AMD Instinct, ROCm, and combinations thereof are
trademarks of Advanced Micro Devices, Inc. Other product names used in this
publication are for identification purposes only and may be trademarks of
their respective companies. © 2026 Advanced Micro Devices, Inc. All rights
reserved.
