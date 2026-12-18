---

blogpost: true
blog_title: "One Model, Two Service-Level Objectives: Wide Expert Parallelism for GLM-5.3-FP8 on AMD Instinct™ MI300X GPU"
date: "18 Dec 2026"
author: "Mohit Deopujari, Pradeep Sakhamoori, Janet Tseng, Ravi Gupta, Shiksha Patel, Eliot Li"
thumbnail: 'glm53-wideep-thumbnail.png'
tags: "AI/ML, LLM, Performance, Serving, Optimization"
category: "Applications & models"
target_audience: "AI infrastructure, ML, and performance engineers serving large MoE LLMs on AMD Instinct GPUs"
key_value_propositions: "Two production expert-parallel recipes for GLM-5.3-FP8 on MI300X, one tuned for aggregate throughput and one for interactive agentic latency, and the evidence for choosing between them."
language: English
myst:
    html_meta:
        "author": "Mohit Deopujari, Pradeep Sakhamoori, Janet Tseng, Ravi Gupta, Shiksha Patel, Eliot Li"
        "description lang=en": "Serve GLM-5.3-FP8 on AMD Instinct™ MI300X GPU with wide expert parallelism: one recipe for peak throughput, one for interactive agentic latency."
        "keywords": "GLM-5.3, WideEP, expert parallelism, MoRI, MoRI-IO, prefill-decode disaggregation, MTP, speculative decoding, prefix caching, session affinity, vLLM, MI300X, AgentX"
        "vertical": "AI, Systems"
        "amd_category": "Developer Resources"
        "amd_asset_type": "Blog"
        "amd_technical_blog_type": "Tools, Features, and Optimizations"
        "amd_blog_hardware_platforms": "Instinct GPUs"
        "amd_blog_development_tools": "ROCm Software, Open-Source Tools"
        "amd_blog_applications": "AI Inference, Deploying AI at Scale"
        "amd_blog_topic_categories": "AI & Intelligent Systems"
        "amd_blog_authors": "Mohit Deopujari, Pradeep Sakhamoori, Janet Tseng, Ravi Gupta, Shiksha Patel, Eliot Li"

---

# One Model, Two Service-Level Objectives: Wide Expert Parallelism for GLM-5.3-FP8 on AMD Instinct™ MI300X GPU

We served GLM-5.3-FP8 on AMD Instinct™ MI300X GPUs for two different workloads with different needs. Each type of workload is benchmarked and judged against its own set of target metrics, also known as service-level objectives (SLOs). The key takeaway is that a setup tuned for one type of workload does not necessarily meet the SLO of the other.

In batched-throughput workloads, long independent requests are sent to the servers and the main concern is the throughput - total output tokens per second per GPU. On the other hand, in agentic workloads, multi-turn coding-agent sessions are sent to the GPUs and the main success metric is how fast each user sees the first token and then the rest of the reply.

In this post we explore two reproducible recipes serving these two workloads while running the same model on two MI300X nodes (16 GPUs). We also look at the reasoning behind each recipe, its results, and its limits:

- **[The batched-throughput recipe (Recipe A)](#batched-throughput-recipe-recipe-a-colocated-wideep)** section shows how and when to scale a single-node DP8 + EP8 server to two-node DP16 + EP16 (WideEP) so more requests can fit in KV cache at higher concurrencies. In our tests, the two-node instance delivered 1.10× to 1.30× the total throughput of two single-node instances (deployed in parallel) once the single node runs out of KV cache. We also note that this same two-node instance is 17–19% slower when the single-node instance's KV cache size is sufficient at relatively lower concurrencies.
- **[The agentic-workload recipe (Recipe B)](#agentic-workload-recipe-recipe-b-disaggregated-dp8--ep8)** exists because the above colocated (not disaggregated) two-node DP16 + EP16 (WideEP) instance serves agentic traffic poorly: a long new prompt stalls other users' decode, and every turn re-sends a growing context that colocated serving recomputes instead of reusing. This recipe splits prefill and decode onto separate nodes (PD Disaggregation), routes each session to the prefill GPU that already caches it (session-affinity), which in our tests cut median TTFT by 61–73%, and adds multi-token prediction (MTP), which roughly doubled per-user speed.

## Background and Key Concepts

This post builds on two earlier AMD ROCm™ blogs:

- [Long Context, One Node: Serving GLM-5.3-FP8 on MI300X with DP8+EP8](https://rocm.blogs.amd.com/artificial-intelligence/glm53-mi300x-vllm/README.html)
covers the GLM-5.3 architecture (MLA, DeepSeek Sparse Attention, 256 routed experts), the single-node DP8 + EP8 layout, and the AITER patches needed on MI300X (gfx942).
- [DI Series: Scaling GLM-5.1-FP8 to 64 MI300X GPUs](https://rocm.blogs.amd.com/software-tools-optimization/di-glm-wideep/README.html)
covers prefill-decode disaggregation, the AMD MoRI communication stack, and a KV-capacity model for decode.

Key terms:

- **DP + EP**: In inference, data parallelism (DP) here means data-parallel attention: each GPU runs attention for its own requests and keeps its own KV cache, while expert parallelism (EP) spreads the 256 experts across all GPUs. This differs from DP in training, where every GPU holds a full copy of the model and gradients are averaged.
- **WideEP:** When the experts in EP are spread "wide" across more than one node, here DP16 + EP16 on two 8-GPU nodes.
- **KV cache**: The attention state a request keeps for every token. Its size per GPU limits how many requests a
GPU can decode at once.
- **Colocated vs PD disaggregated**: Colocated serving runs prefill and decode on the same GPUs. PD disaggregated
serving runs them on separate nodes and moves the KV cache between them with MoRI-IO over RDMA.
- **TTFT, ITL, and P50/P90**: Time to first token (TTFT) is how long a user waits for the first token of a reply;
inter-token latency (ITL) is the gap between later tokens. P50 is the median; P90 is the value that 90% of
requests stay under.

## Two Workloads, Two SLOs

The two workloads send different requests and have different responses, so each has its own SLO and
benchmark.

As you can see in Figure 1, the batched-throughput recipe runs one colocated DP16 + EP16 engine across both nodes,
while the agentic-workload recipe splits prefill and decode onto separate nodes behind a session router.

![Two ways to serve on the same 2 nodes and 16 MI300X GPUs. Left, the batched-throughput recipe, colocated: client requests go to one DP16 + EP16 engine spanning Node 1 and Node 2; every GPU does both prefill and decode, and the nodes exchange expert all-to-all traffic. Right, the agentic-workload recipe, disaggregated: client requests go through a session router to a prefill node whose GPUs only prefill and a decode node whose GPUs only decode, each running DP8 + EP8; the prefill node sends the KV cache to the decode node.](images/fig1_two_recipes.png)

*Figure 1. The two serving topologies, each catering to a specific workload and SLO.*

|                            | Batched-throughput workload (Recipe A)                                                                                                             | Agentic workload (Recipe B)                                                                                                                                                                                                                                                                                                                                  |
| -------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Use case                   | Offline batch jobs with long, independent requests                                                                                                 | Multi-turn coding-agent sessions whose context grows every turn                                                                                                                                                                                                                                                                                              |
| Input / output per request | 32k / 8k and 96k / 32k tokens                                                                                                                      | 72K–82K input and 0.7K–0.8K output tokens per turn on average, within a 128K window                                                                                                                                                                                                                                                                          |
| Concurrency                | Requests in flight on the server at once; a new one starts as soon as one finishes. Tested 64 to 1,024.                                            | Agent sessions running at once; each sends its next turn after the previous reply and a short pause. Tested 2, 4, and 8.                                                                                                                                                                                                                                     |
| SLO target                 | Highest output tokens per second per GPU                                                                                                           | TTFT P50 ≤ 2.5 s and ≥ 55 output tokens per second per user                                                                                                                                                                                                                                                                                                  |
| Why                        | Cost per token decides a batch job; nobody waits on a single request                                                                               | A user waits on every turn, for the first token and then for the reply                                                                                                                                                                                                                                                                                       |
| Benchmark                  | `vllm bench serve`, random prompts, `--ignore-eos`; prompts = 2× concurrency at 32k/8k, 1× at 96k/32k; a run counts only if every request succeeds | Real traces from the [SemiAnalysis InferenceX AgentX benchmark](https://inferencex.semianalysis.com/agentx) ([dataset](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126-256k)), replayed with the [AgentX harness in ROCm/MAD](https://github.com/ROCm/MAD/tree/develop/scripts/common/agentx) at concurrency 2, 4, and 8 for 900 s each |

Each recipe must pass a correctness gate before it is benchmarked: coherence prompts and a short gsm8k check for
the batched-throughput recipe, and needle-in-a-haystack and gsm8k for the agentic-workload recipe. For instance, it was noticed that multi-node
expert parallelism can return fast but wrong answers, so it is necessary to run the correctness gate before benchmarking the recipe.

## Results at a Glance

In our tests:

|                 | Batched-throughput recipe (Recipe A)                                         | Agentic-workload recipe (Recipe B)                                                                                                                                     |
| --------------- | ---------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Topology        | Colocated DP16 + EP16 on 2 nodes                                             | PD Disaggregated: 1 prefill node (DP8 + EP8) + 1 decode node (DP8 + EP8)                                                                                               |
| Headline        | 1.10× (32k/8k) and 1.30× (96k/32k) the throughput of two single-node servers | TTFT P50 2.1–2.9 s and 52–61 tok/s per user on real agentic traces                                                                                                     |
| Against the SLO | 211 (32k/8k) and 153 (96k/32k) output tok/s per GPU at peak                  | The recipe meets both targets at concurrency 2 (TTFT P50 2.26 s, 60.7 tok/s per user) and 4 (2.11 s, 55.8 tok/s) but misses both at concurrency 8 (2.92 s, 52.0 tok/s) |

## Batched-Throughput Recipe (Recipe A): Colocated WideEP

**Workload:** offline batch jobs with long, independent requests (32k/8k and 96k/32k tokens), judged on output
tokens per second per GPU.  

Let us take a look at how we arrived at this scaled up recipe by first identifying the shortcomings of the DP8+EP8 instance.

### Spot a KV-Bound Server

Start with one node: DP8 + EP8 on 8 GPUs. Raise concurrency and watch three signals: **throughput**, **KV-cache
usage**, and **preemptions**.

| Row | Shape   | Concurrency | Output tok/s (per GPU) | Peak KV use | Preemptions | Median TTFT |
| --- | ------- | ----------- | ---------------------- | ----------- | ----------- | ----------- |
| 1   | 32k/8k  | 64          | 917 (115)              | 32%         | 0           | 40 s        |
| 2   | 32k/8k  | 128         | 1,434 (179)            | 63%         | 0           | 55 s        |
| 3   | 32k/8k  | 256         | 1,540 (193)            | 100%        | 64          | 97 s        |
| 4   | 96k/32k | 64          | 922 (115)              | 100%        | 2           | 217 s       |
| 5   | 96k/32k | 128         | 943 (118)              | 100%        | 24          | 397 s       |
| 6   | 96k/32k | 256         | 871 (109)              | 100%        | 64          | 2,744 s     |

Here are the key observations:

1. **Throughput stops scaling.** At 32k/8k, going from row 2 to row 3 adds only 7%. At 96k/32k, throughput is
  flat from row 4 and drops in row 6, while TTFT explodes.
2. **KV-cache usage pins at 100%** in the same rows: row 3 at 32k/8k and rows 4–6 at 96k/32k. Read
  `vllm:kv_cache_usage_perc` from `/metrics` (`vllm:gpu_cache_usage_perc` on older vLLM).
3. **Preemptions start** in rows 3–6: vLLM evicts running requests when KV blocks run out and recomputes them
  later. Read `vllm:num_preemptions_total` from `/metrics`.

To predict where this happens, compute the KV-resident capacity, the number of requests that fit for their whole
lifetime: `floor(KV tokens per GPU / tokens per request) × GPUs`. vLLM prints the KV tokens per GPU at startup
(`GPU KV cache size`).

### Buy KV Capacity by Widening Expert Parallelism

Spread the same server across two nodes as DP16 + EP16. Each GPU now holds 16 of the 256 experts instead of 32, which frees 42 GiB of HBM per GPU for the KV cache. The model weights per GPU do not halve because EP splits only the experts; attention and the other non-expert weights stay whole on every GPU. In the table below, the first row shows how the model weights split across the GPUs,  which is derived from the two measured totals.

|                                              | DP8 + EP8 (1 node)                   | DP16 + EP16 (2 nodes)               |
| -------------------------------------------- | ------------------------------------ | ----------------------------------- |
| Model weights per GPU = non-expert + experts | 107.8 GiB = 23.4 + 84.4 (32 experts) | 65.6 GiB = 23.4 + 42.2 (16 experts) |
| KV cache memory per GPU                      | 52.0 GiB                             | 94.3 GiB                            |
| KV tokens per GPU                            | 1.17M                                | 2.12M                               |
| Requests that fit at 32k/8k                  | 224                                  | 816                                 |
| Requests that fit at 96k/32k                 | 64                                   | 256                                 |

DP16 fits about four times as many requests because it has twice as many GPUs, and each GPU holds nearly twice as many requests.

Figure 2 shows the per-GPU effect: DP16 + EP16 nearly doubles the KV cache each GPU holds, from 52.0 GiB (1.17M
tokens) to 94.3 GiB (2.12M tokens).

![Two bars of KV cache per MI300X GPU. DP8 + EP8 on 1 node: 52.0 GiB, 1.17M tokens, which fits 28 requests per GPU at 32k/8k or 8 at 96k/32k. DP16 + EP16 on 2 nodes: 94.3 GiB, 2.12M tokens, which fits 51 requests per GPU at 32k/8k or 16 at 96k/32k.](images/fig2_kv_cache_per_gpu.png)

*Figure 2. KV cache per GPU: DP16 + EP16 nearly doubles it, so each GPU holds nearly twice as many requests.*

To verify these numbers on your own server, read the KV tokens per GPU from the startup log line
`GPU KV cache size: ... tokens`, then raise concurrency and watch `vllm:kv_cache_usage_perc` on `/metrics`. It
reaches 100% at the request counts in Figure 2, as the table in "Spot a KV-Bound Server" shows for DP8.

Compare DP16 with two independent DP8 servers on the same 16 GPUs, using the same image, flags, and prompt
count:

| Shape                          | Two DP8 servers                    | DP16                          | DP16 vs two DP8 |
| ------------------------------ | ---------------------------------- | ----------------------------- | --------------- |
| 32k/8k, each at its peak       | 3,080 tok/s (concurrency 256 each) | 3,381 tok/s (concurrency 512) | **1.10×**       |
| 96k/32k, each at its peak      | 1,887 tok/s (concurrency 128 each) | 2,450 tok/s (concurrency 512) | **1.30×**       |
| 32k/8k, same requests per GPU  | 2,868 tok/s (concurrency 128 each) | 2,336 tok/s (concurrency 256) | **0.81×**       |
| 96k/32k, same requests per GPU | 1,844 tok/s (concurrency 64 each)  | 1,532 tok/s (concurrency 128) | **0.83×**       |

The table tells one story:

- **With the same number of requests per GPU, DP16 is 17–19% slower.** That is the cost of the expert
all-to-all crossing nodes on every layer.
- **DP16 comes out ahead once DP8 runs out of KV.** Its KV pool holds nearly twice as many requests per GPU (51 vs
28 at 32k/8k, 16 vs 8 at 96k/32k), so more requests keep decoding before preemptions start, and that
outweighs the cross-node cost.
- **The gain is largest where DP8 is most KV-starved:** 1.30× at 96k/32k, where DP8 fits only 64 requests.

The "two DP8 servers" column is one server's result doubled, not a separate run.

Figure 3 shows the same comparison across every concurrency we tested: DP16 trails two DP8 servers while both fit
their requests in KV cache, then pulls ahead once DP8 runs out of KV and starts preempting.

![Two line charts of output tokens per second per GPU against concurrent requests on 16 GPUs, comparing two DP8 servers with one DP16 server. At 32k input and 8k output, two DP8 servers reach 115, 179 and 193 tok/s per GPU at 128, 256 and 512 requests, with 128 preemptions at 512, past their KV limit of 448 requests. DP16 reaches 146, 211 and 189 tok/s per GPU at 256, 512 and 1024 requests, with 435 preemptions at 1024, past its KV limit of 816. At 96k input and 32k output, two DP8 servers stay flat at 115, 118 and 109 tok/s per GPU at 128, 256 and 512 requests, with 48 and 128 preemptions past their KV limit of 128. DP16 rises from 96 to 125 to 153 tok/s per GPU at 128, 256 and 512 requests, with 80 preemptions at 512, past its KV limit of 256.](images/fig3_dp16_vs_2xdp8.png)

*Figure 3. Output throughput per GPU as concurrency grows. Dashed lines show how many requests fit in the KV
cache; red labels count preemptions past that point.*

Note:

- Peak throughput costs latency: at 96k/32k and concurrency 512, median TTFT hits 936 s, so run lower concurrency if TTFT matters.
- We kept this workload colocated: disaggregation would make the KV cache and decode work on only half the GPUs.

### Run the Batched-Throughput Recipe

The [appendix](./APPENDIX.md) has every command to build the image, start both nodes, and run the benchmark
cells, and [`src/recipe_a`](https://github.com/ROCm/rocm-blogs/tree/release/blogs/artificial-intelligence/glm53-wideep-mi300x/src/recipe_a) has the Dockerfile, patches, and launch scripts. Start both nodes at
the same time; a sequential start fails with `DistStoreError`. The appendix also lists the required patches and the key flags.

## Agentic-Workload Recipe (Recipe B): Disaggregated DP8 + EP8

**Workload:** multi-turn coding-agent sessions whose context grows every turn (72K–82K input and 0.7K–0.8K output
tokens per turn), judged on TTFT P50 ≤ 2.5 s and ≥ 55 output tokens per second per user.

The above mentioned batched-throughput recipe does not fit this kind of agentic traffic, for three reasons:

- **Each turn re-sends a growing context.** Speed depends on reusing the cached prefix, so every turn of a
session must reach the GPU that cached it. That needs session-aware routing.
- **Long cold prefills stall decode.** On colocated GPUs, a new long prompt holds up decode for the other users
on the same GPU.
- **Per-user speed needs small-batch decode.** At low concurrency, CUDA graphs and MTP tuned for small batches
pay off; settings tuned for a peak batch do not.

PD disaggregation moves prefill to its own node, so a long prompt no longer holds up other users' decode. A session-affinity router sends every turn of a session to the same prefill GPU. That GPU already holds the session's earlier turns in its prefix cache, so it prefills only the new tokens instead of the whole history. In our tests, that raised the prefix-cache hit rates, which in turn cut median TTFT and raised total output (details in "Keep Each Session on One GPU").

### The Shape

The agentic-workload recipe runs one prefill node and one decode node, each as DP8 + EP8, with MTP (3 draft tokens), prefix caching, block size 1, and a 128K window on both. Here are the key settings that differ from the batched-throughput recipe:

- **KV transfer:** MoRI-IO in WRITE mode; the prefill node writes KV blocks directly into the decode node.
- **CUDA graphs:** decode uses `FULL_AND_PIECEWISE` with capture sizes 1 to 256; prefill runs in eager mode.

The image also backports vLLM v0.28's default FlyDSL indexer kernel ([ROCm/aiter #3913](https://github.com/ROCm/aiter/pull/3913)) to v0.27.1 for faster prefills.

Needle-in-a-haystack passed up to 512K tokens on one prefill-decode pair, where the decode KV cache tops out near
640K tokens; longer contexts are untested.

The [appendix](./APPENDIX.md) has the commands to build the agentic-workload recipe, start the prefill node, decode node, and
router, and run every comparison in this section; the files are in [`src/recipe_b`](https://github.com/ROCm/rocm-blogs/tree/release/blogs/artificial-intelligence/glm53-wideep-mi300x/src/recipe_b).

### Keep Each Session on One GPU: Session Affinity

Agentic turns reuse most of the previous context, so every turn of a session should reach the prefill GPU that
already caches it. Two router PRs, under review at the time of publication, make that possible, and you need
both: [vllm-project/router #313](https://github.com/vllm-project/router/pull/313) puts every data-parallel prefill rank
on the consistent-hash ring, and [#243](https://github.com/vllm-project/router/pull/243) hashes the client's
`X-Session-ID` header instead of the request body. Run the router with `consistent_hash` for prefill and
`round_robin` for decode.

The performance improvement against a round-robin baseline (session affinity off, everything else the same) is summarized in the table below:

| Concurrency | TTFT P50, baseline → affinity | TTFT P90, baseline → affinity | Prefix-cache hit | Output tok/s     |
| ----------- | ----------------------------- | ----------------------------- | ---------------- | ---------------- |
| 2           | 5.75 → 2.26 s (−61%)          | 16.4 → 4.8 s (−71%)           | 76% → 95%        | 78 → 88 (+12%)   |
| 4           | 7.81 → 2.11 s (−73%)          | 23.7 → 5.5 s (−77%)           | 71% → 94%        | 141 → 195 (+38%) |
| 8           | 9.82 → 2.92 s (−70%)          | 34.8 → 7.7 s (−78%)           | 65% → 93%        | 210 → 276 (+32%) |

In our tests, session affinity cut median TTFT by 61–73% and TTFT P90 by 71–78%, and raised total output by
12–38%. Per-user decode speed stayed at 52–61 tokens per second either way.

Figure 4 shows why affinity helps: with router #313, every prefill rank has its own entry on the hash ring, so all
turns of a session land on the rank that already caches them. At concurrency 4, this raises the prefix-cache hit
rate from 71% to 94%.

![Before router PR 313, the router sees the prefill node as one address, host:port, so vLLM's internal DP balancer inside the node spreads turns 1, 2 and 3 of a conversation to ranks 0, 3 and 6, and each turn re-prefills the context. With PRs 313 and 243, the router's hash ring holds one entry per prefill rank, host:port@0 to @7; the hash of the session ID picks @3, and the router sends the request with the header X-data-parallel-rank: 3, so every turn lands on rank 3, which already caches it. Bar charts below: with session routing off (round-robin) the prefix-cache hit rate is 71% and median time to first token is 7.81 s; with it on, 94% and 2.11 s, on real agentic traces at concurrency 4.](images/fig4_session_affinity.png)

*Figure 4. Router #313 puts every prefill rank on the hash ring, so a session's turns stay on the rank that
caches them.*

### Speed Up Decode With MTP

MTP drafts extra tokens per step and verifies them in one pass, so each user gets more tokens per second. With
and without MTP, everything else the same:

| Concurrency | Per-user tok/s, without → with MTP | Inter-token latency P50, without → with MTP | TTFT P50, without → with MTP |
| ----------- | ---------------------------------- | ------------------------------------------- | ---------------------------- |
| 2           | 30.2 → 60.7 (+101%)                | 33.1 → 16.5 ms                              | 1.56 → 2.26 s                |
| 4           | 28.6 → 55.8 (+95%)                 | 34.9 → 17.9 ms                              | 1.75 → 2.11 s                |
| 8           | 27.7 → 52.0 (+88%)                 | 36.1 → 19.2 ms                              | 2.16 → 2.92 s                |

In our tests, MTP roughly doubled per-user speed and raised total output by 45–64%, but added up to 0.8 s of median
TTFT. Without MTP, median TTFT meets its target, but per-user speed misses 55 tok/s. MTP works well here because
each decode GPU serves about one user at a time, so checking the draft tokens costs almost nothing.

The batched-throughput recipe is different. There, concurrency counts requests in flight on the server rather than
agent sessions, so each GPU decodes 8 to 32 requests at once, against about one session per decode GPU here. Only
about half the draft tokens are accepted, so drafting adds more work than it saves. With the same MTP settings,
throughput rose to 1.61× its value without MTP at the lowest concurrency we tested (96k/32k, concurrency 128), but when we compared each shape's
peak throughput, MTP gave 0.71× (32k/8k) and 1.02× (96k/32k), so that recipe runs without it. These results apply
to the configurations we tested.

Under PD disaggregation, MTP needs one fix. The prefill side reserves KV blocks for draft tokens, but the decode side does not reserve those blocks, so the first KV write fails with `local_block_ids longer than remote_block_ids`.
[vLLM #55053](https://github.com/vllm-project/vllm/pull/55053) (merged) trims those blocks before the prefill side saves its KV. Colocated serving in the previous recipe does not move KV between nodes, so it does not need this fix.

Figure 5 puts both MTP results side by side. The left panel shows the prefill and decode KV block lists before
and after #55053, and the right panel shows per-user speed with and without MTP at each concurrency.

![Left: a label notes that the issue affects PD disaggregation only. The prefill node and decode node are drawn as separate boxes of KV blocks, linked by a KV transfer arrow over RDMA (MoRI-IO). Before vLLM PR 55053, the prefill node holds 8 prompt KV blocks plus 3 KV blocks reserved for MTP draft tokens, while the decode node holds only the 8 prompt KV blocks, so the KV block lists differ and the KV write fails. After vLLM PR 55053, the 3 draft KV blocks are trimmed before the write, so both lists have 8 blocks and the KV write succeeds. A note states that colocated serving does not move KV between prefill and decode, so MTP works there without this fix. Right: in the agentic-workload recipe, with and without MTP and everything else the same, per-user output tokens per second rise from 30 to 61 (+101%) at concurrency 2, from 29 to 56 (+95%) at concurrency 4, and from 28 to 52 (+88%) at concurrency 8.](images/fig5_mtp_blocks.png)

*Figure 5. Left: vLLM #55053 trims the draft KV blocks so MTP works under PD disaggregation. Right: per-user speed
with and without MTP in the agentic-workload recipe.*

## Choosing Your Recipe

We have shown that two workloads can need very different recipes to meet their SLOs. To choose a recipe for your
workload:

1. **Match the workload.** Independent long requests: the batched-throughput recipe. Multi-turn sessions with
  shared context: the agentic-workload recipe.
2. **Compute your KV-resident capacity** for your longest request at your target concurrency, with the formula in
  "Spot a KV-Bound Server".
3. **Batched throughput:** if one node's capacity covers your concurrency, run DP8 + EP8 per node and scale out
  with more servers; going cross-node only adds the 17–19% all-to-all cost. If not, run DP16 + EP16.
4. **Agentic workloads:** run one prefill node and one decode node with both router fixes and MTP, and keep concurrency below the decode node's KV-resident capacity.
5. **Gate on correctness before you measure:** coherence prompts, gsm8k, and needle-in-a-haystack at your context
  window.

The [appendix](./APPENDIX.md) has the commands for both recipes and a troubleshooting list of common pitfalls.

## Summary

In this blog, you explored how one model, GLM-5.3-FP8, can need two very different deployments on the same 16 AMD Instinct MI300X GPUs:

- **Batched throughput is limited by KV-cache capacity.** In our tests, widening DP8 + EP8 to DP16 + EP16 delivered
  1.10× (32k/8k) and 1.30× (96k/32k) the throughput of two single-node servers once one node ran out of KV cache, at
  a 17–19% cost while it had not.
- **Agentic workloads depend on prefix reuse and prefill isolation.** In our tests, PD disaggregation with session
  affinity made median TTFT up to 3.7× lower, and MTP roughly doubled per-user speed.
- **Not every lever fits both workloads.** The batched-throughput recipe relies on wider EP and runs without PD
  disaggregation, prefix caching, session routing, or MTP. The agentic-workload recipe uses all four of those and
  stays at DP8 + EP8 per node, because concurrency 2–8 fits one decode node.
- **You can apply the same approach to your own deployment.** Start from the SLO that matters to you, check whether
  your server is KV-bound with the three signals in "Spot a KV-Bound Server", and pick the recipe that fits. The
  appendix has every command to reproduce our results.
- **The upstream fixes help beyond this model.** vLLM #56073 and #55053, plus router PRs #313 and #243 (under review
  at the time of publication), can help other DP + EP deployments on AMD Instinct GPUs.

Follow the [AMD ROCm blogs](https://rocm.blogs.amd.com/) for upcoming posts on serving large MoE models on AMD Instinct GPUs.

## Acknowledgments

We thank the AMD MoRI, AITER, and vLLM-on-ROCm engineering teams for the fixes this work builds on, and the
AMD cluster operations team for the test systems.

## Appendix

The [appendix](./APPENDIX.md) has the commands to build both images, start the servers, reproduce the measurements
in this post, and troubleshoot common problems.

## Additional Resources

- [Long Context, One Node: Serving GLM-5.3-FP8 on MI300X with DP8+EP8](https://rocm.blogs.amd.com/artificial-intelligence/glm53-mi300x-vllm/README.html)
- [DI Series: Scaling GLM-5.1-FP8 to 64 MI300X GPUs](https://rocm.blogs.amd.com/software-tools-optimization/di-glm-wideep/README.html)
- [DI Series: Kimi-K3 MXFP4 Wide-EP Disaggregated on MI300X and MI325X](https://rocm.blogs.amd.com/software-tools-optimization/di-kimi-k3-mxfp4/README.html)
- [MoRI in llm-d: P/D Disaggregation and Expert Parallelism for Long Context with GLM-5.3 on MI355X](https://llm-d.ai/blog/serving-long-context-workloads-with-llm-d-and-mori)
- [vLLM #56073](https://github.com/vllm-project/vllm/pull/56073): cross-node MoRI combine routing
- [vLLM #55053](https://github.com/vllm-project/vllm/pull/55053): MoRI-IO KV block offset under MTP
- [vllm-project/router #313](https://github.com/vllm-project/router/pull/313) (open): per-rank prefill routing
- [vllm-project/router #243](https://github.com/vllm-project/router/pull/243) (open): session-header forwarding
- [ROCm/mori #475](https://github.com/ROCm/mori/issues/475) and [#546](https://github.com/ROCm/mori/pull/546): cross-node combine routing issue and row-count check
- [ROCm/aiter #4365](https://github.com/ROCm/aiter/pull/4365) (open), [#5563](https://github.com/ROCm/aiter/pull/5563) (open), and [#3913](https://github.com/ROCm/aiter/pull/3913)
- [AgentX harness in ROCm/MAD](https://github.com/ROCm/MAD/tree/develop/scripts/common/agentx)
- [SemiAnalysis InferenceX AgentX benchmark](https://inferencex.semianalysis.com/agentx) and its [trace dataset](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126-256k)
- [ROCm/MoRI](https://github.com/ROCm/mori)

## System Configuration

| Component           | Batched-throughput recipe (A)                        | Agentic-workload recipe (B)                                 |
| ------------------- | ---------------------------------------------------- | ----------------------------------------------------------- |
| GPUs                | 16 × AMD Instinct MI300X GPU, 2 nodes                | 16 × AMD Instinct MI300X GPU: 1 prefill node, 1 decode node |
| Server              | Oracle Server X10-2c, 8 GPUs per node                | Oracle Server X10-2c, 8 GPUs per node                       |
| Host CPU            | 2 × Intel Xeon Platinum 8480+ (56 cores each)        | 2 × Intel Xeon Platinum 8480+ (56 cores each)               |
| System memory       | 2 TB per node                                        | 2 TB per node                                               |
| OS                  | Ubuntu 22.04.5 LTS, kernel 5.15.0-1074-oracle        | Ubuntu 22.04.5 LTS, kernel 5.15.0-1074-oracle               |
| GPU driver          | amdgpu 6.14.14                                       | amdgpu 6.14.14                                              |
| Parallelism         | TP1, DP16, EP16                                      | TP1, DP8, EP8 on each node                                  |
| vLLM                | v0.28.0 + #56073                                     | v0.27.1 + #55053                                            |
| AITER               | bundled, + #4365 and #5563 (open PRs)                | 0.1.19, + FlyDSL indexer from vLLM v0.28                    |
| MoRI                | `42e895472b08`                                       | `42e895472b08`                                              |
| KV transfer         | none                                                 | MoRI-IO, WRITE mode                                         |
| Router              | none                                                 | vllm-router v0.1.15 + #313 + #243 (open PRs)                |
| Decode CUDA graphs  | `FULL_AND_PIECEWISE`, sizes up to 128                | `FULL_AND_PIECEWISE`, sizes 1–256                           |
| MTP                 | off                                                  | 3 draft tokens                                              |
| Prefix caching      | off                                                  | on                                                          |
| Context window      | 139,264 tokens                                       | 131,072 tokens                                              |
| Network             | RoCEv2, 8 × NVIDIA ConnectX-7 400 Gb/s NICs per node | RoCEv2, 8 × NVIDIA ConnectX-7 400 Gb/s NICs per node        |
| ROCm (in container) | 7.2.3                                                | 7.2.3                                                       |

Both recipes depend on changes that are not yet merged upstream at the time of publication: vllm-project/router #313 and #243, and ROCm/aiter #4365
and #5563.

## Disclaimers

Third-party content is licensed to you directly by the third party that owns the content and is not licensed to you by AMD. ALL LINKED THIRD-PARTY CONTENT IS PROVIDED “AS IS” WITHOUT A WARRANTY OF ANY KIND. USE OF SUCH THIRD-PARTY CONTENT IS DONE AT YOUR SOLE DISCRETION AND UNDER NO CIRCUMSTANCES WILL AMD BE LIABLE TO YOU FOR ANY THIRD-PARTY CONTENT. YOU ASSUME ALL RISK AND ARE SOLELY RESPONSIBLE FOR ANY DAMAGES THAT MAY ARISE FROM YOUR USE OF THIRD-PARTY CONTENT.

The information presented in this document is for informational purposes only and may contain technical inaccuracies, omissions, and typographical errors. The information contained herein is subject to change and may be rendered inaccurate for many reasons, including but not limited to product and roadmap changes, component and motherboard version changes, new model and/or product releases, product differences between differing manufacturers, software changes, BIOS flashes, firmware upgrades, or the like. Any computer system has risks of security vulnerabilities that cannot be completely prevented or mitigated. AMD assumes no obligation to update or otherwise correct or revise this information. However, AMD reserves the right to revise this information and to make changes from time to time to the content hereof without obligation of AMD to notify any person of such revisions or changes. THIS INFORMATION IS PROVIDED "AS IS." AMD MAKES NO REPRESENTATIONS OR WARRANTIES WITH RESPECT TO THE CONTENTS HEREOF AND ASSUMES NO RESPONSIBILITY FOR ANY INACCURACIES, ERRORS, OR OMISSIONS THAT MAY APPEAR IN THIS INFORMATION. AMD SPECIFICALLY DISCLAIMS ANY IMPLIED WARRANTIES OF NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR ANY PARTICULAR PURPOSE. IN NO EVENT WILL AMD BE LIABLE TO ANY PERSON FOR ANY RELIANCE, DIRECT, INDIRECT, SPECIAL, OR OTHER CONSEQUENTIAL DAMAGES ARISING FROM THE USE OF ANY INFORMATION CONTAINED HEREIN, EVEN IF AMD IS EXPRESSLY ADVISED OF THE POSSIBILITY OF SUCH DAMAGES. AMD, the AMD Arrow logo, AMD Instinct, ROCm, and combinations thereof are trademarks of Advanced Micro Devices, Inc. Other product names used in this publication are for identification purposes only and may be trademarks of their respective companies. © 2026 Advanced Micro Devices, Inc. All rights reserved.

Performance testing conducted by AMD as of October–November 2026 on AMD Instinct™ MI300X GPUs using vLLM v0.27.1 and v0.28.0 and ROCm 7.2.3. Results are based on specific test configurations and may vary. Factors include hardware configuration, software versions, and workload characteristics.
