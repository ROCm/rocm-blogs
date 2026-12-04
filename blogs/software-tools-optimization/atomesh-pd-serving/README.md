---
blogpost: true
blog_title: "Compute Less, Hold More: Prefill/Decode Disaggregation for Coding Agents with ATOMesh on AMD Instinct MI355X GPUs"
date: "04 Dec 2026"
author: "Hattie Wu, Yajie Zhang, Mengqing Cao, Yi Gan, Yuhua Zhu, Zhiwei Yan, Yuechao Guo, Zhen Wan, Honglie Yi, Lirong Zhang, Lingpeng Jin, Felix Li, Shengnan Xu, Carlus Huang, Seungrok Jung, Andy Luo, Chuan Li, Peng Sun, Emad Barsoum"
thumbnail: 'atomesh-pd-serving-thumbnail.jpg'
tags: "AI/ML, LLM, Performance, Serving"
category: "Software tools & optimizations"
target_audience: "AI infrastructure and performance engineers deploying prefill/decode-disaggregated LLM serving for agentic workloads on AMD Instinct GPUs"
key_value_propositions: "See how ATOMesh, ATOM's prefill/decode serving stack, serves coding-agent traffic from InferenceX AgentX on AMD Instinct MI355X GPUs: a chunked pipeline-parallel prefill, a TP or decode-context-parallel decode, a prefix pool that keeps paused histories, and KV transfer that streams KV to decode, using GLM-5.2/GLM-5.3 as the example."
language: English
myst:
    html_meta:
        "author": "Hattie Wu, Yajie Zhang, Mengqing Cao, Yi Gan, Yuhua Zhu, Zhiwei Yan, Yuechao Guo, Zhen Wan, Honglie Yi, Lirong Zhang, Lingpeng Jin, Felix Li, Shengnan Xu, Carlus Huang, Seungrok Jung, Andy Luo, Chuan Li, Peng Sun, Emad Barsoum"
        "description lang=en": "Learn how ATOMesh disaggregates prefill and decode for coding agents on AMD Instinct™ MI355X GPUs, with GLM-5.2 on InferenceX AgentX."
        "keywords": "prefill/decode disaggregation, agentic inference, AgentX, InferenceX, ATOM, ATOMesh, GLM-5.2, GLM-5.3, pipeline parallelism, decode context parallelism, prefix caching, Mooncake, KV transfer, ROCm, AMD Instinct MI355X"
        "vertical": "AI, Developers"
        "amd_category": "Developer Resources"
        "amd_asset_type": "Blog"
        "amd_technical_blog_type": "Tools, Features, and Optimizations"
        "amd_blog_hardware_platforms": "Instinct GPUs"
        "amd_blog_development_tools": "ROCm Software"
        "amd_blog_applications": "AI Inference"
        "amd_blog_topic_categories": "AI & Intelligent Systems"
        "amd_blog_authors": "Hattie Wu, Yajie Zhang, Mengqing Cao, Yi Gan, Yuhua Zhu, Zhiwei Yan, Yuechao Guo, Zhen Wan, Honglie Yi, Lirong Zhang, Lingpeng Jin, Felix Li, Shengnan Xu, Carlus Huang, Seungrok Jung, Andy Luo, Chuan Li, Peng Sun, Emad Barsoum"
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

# Compute Less, Hold More: Prefill/Decode Disaggregation for Coding Agents with ATOMesh on AMD Instinct MI355X GPUs

Coding agents load a server in an unusual way. Each turn resends a long conversation, prefills only the new part and generates a few hundred tokens; between turns, sessions pause for tools and subagents, then come back expecting the server to still hold their history. [InferenceX](https://inferencex.semianalysis.com/), SemiAnalysis's open benchmark for comparing inference systems across hardware vendors, measures this with [AgentX](https://github.com/SemiAnalysisAI/agentx-harness): it replays a [public corpus](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126) of 393 recorded Claude Code sessions, 98,827 model calls in all, with their shared prefixes and subagent fan-out, against a live server. The median request carries 142K input tokens, of which a perfect prefix cache leaves about 1.7K to compute, and the median answer is 444 tokens.

Serving this traffic with prefill and decode on the same GPUs runs into three problems:

- **Prefill interrupts decode.** New sessions, subagent spawns and evicted histories each bring 100K tokens or more of prefill, and every prefill step pauses or stretches the decode of every running agent. Holding prefill back only moves the cost into time to first token (TTFT).
- **No single parallelism suits both roles.** Under agent load, both need more KV than one GPU holds, but they spend a step differently. A prefill step computes thousands of tokens, so a fixed delay per step matters little, but per-token overheads, such as work repeated on every GPU or data exchanged between them, add up. A decode step computes one token per running agent, so the reverse holds: per-token overheads stay small, but any delay added to a step lands on every agent's next token. On one engine, one of the two always pays.
- **Histories fall out of cache.** While a session pauses, its history waits in HBM, but running sessions need that HBM for their own contexts, so under load the paused histories are the ones evicted. When the session returns, the server recomputes its whole history rather than only the new tokens, in one more long prefill that stalls every running agent.

ATOMesh, ATOM's prefill/decode (P/D) serving stack, runs the two roles on separate engines. A new prefill then no longer pauses the agents that are generating, each role can run the parallelism its bottleneck asks for, and paused histories no longer compete with running contexts for HBM. The price is that each request's KV must move from prefill to decode without stalling either side.

We use GLM-5.2/GLM-5.3 on AMD Instinct MI355X GPUs as the example to show how to optimize P/D disaggregation for agentic workloads, and point out where a choice depends on the model's attention; the InferenceX results are measured on GLM-5.2. On InferenceX AgentX, our ATOMesh deployment reaches up to 42.1K total tokens/s per GPU with one decode per prefill (1P1D), and up to 150 tokens/s per user at p90 with three (1P3D). In this blog, you will learn:

- **How to choose each role's parallelism.** Prefill runs chunked pipeline parallelism; decode runs tensor parallelism at low load and decode context parallelism beyond it.
- **How many decodes each prefill should feed.** With a high prefix-cache hit rate, one prefill keeps up with several decodes, and the ratio trades tokens per GPU for interactivity.
- **How to keep histories and move KV.** Paused histories spill from prefill HBM into a Mooncake Store pool in host DRAM, which can also draw on the decode side's idle host DRAM, and each request's KV reaches its decode in a few large writes.

## Solutions

### ATOMesh Architecture

ATOMesh is built from three parts (Figure 1):

- **Router** ([`atom/mesh`](https://github.com/ROCm/ATOM/tree/main/atom/mesh)). A Rust service in front of the workers that picks one prefill and one decode for each request. Its cache-aware policy sends a session's next turn to the worker that already holds most of its prefix; it also provides the usual serving features, such as retries, rate limiting and metrics.
- **Prefill and decode workers.** Each is an independent ATOM engine. The two pools are sized separately and parallelized separately: both can run tensor or decode context parallelism, a prefill can also run pipeline parallelism, and either can add data-parallel attention with expert parallelism for MoE models. The prefill-to-decode ratio and each role's parallelism are deployment choices, not fixed by the stack.
- **KV connector.** It moves KV along two paths: it saves histories to a prefix pool and loads them back on the next turn, and it moves each request's KV from its prefill to its decode, re-laying it out when the two sides' parallelism differs. The pool and the transport under it are pluggable: Mooncake Store or LMCache for the pool, with a MoRI-UMBP connector in progress, and Mooncake Transfer Engine or MoRI-IO for the transport.

```{figure} images/atomesh-stack.svg
:width: 100%
:align: center
:alt: ATOMesh architecture: a router over ATOM prefill and decode engines, each sized and parallelized separately; between them, a KV connector moves KV over a pluggable RDMA transport and saves and loads prefixes in a pluggable prefix pool in the host DRAM of prefill nodes, and optionally of decode nodes

Figure 1. ATOMesh architecture. The prefix pool can span prefill and decode nodes; the deployments measured in this post place it on the prefill node.
```

### Parallelism for Prefill and Decode

With each role free to pick its own parallelism, what matters most for agent workloads is how it splits the KV: that sets how much KV the role can hold, how evenly it fills, and what each step costs. The table compares the common parallelisms on N GPUs:

| Parallelism | How the KV is split | Strengths | Weaknesses |
| --- | --- | --- | --- |
| Tensor parallelism (TP) | By KV head, but MLA has a single KV head, so every GPU holds the full KV | Lowest latency per step | No more KV than one GPU, and an all-reduce in every layer |
| Data-parallel attention (DPA) | By request: each GPU keeps the KV of its own requests | About N times the KV, in N private pools | Balances requests, not work or bytes, so one long request leaves the other GPUs waiting or their pools half empty |
| Decode context parallelism (DCP) | By token: 1/N of every context on each GPU | About N times the KV, in one pool that fills evenly | Repeats work on every GPU and adds a data exchange in every layer. Both costs grow with the number of tokens per step. |
| Pipeline parallelism (PP) | By layer: 1/N of the layers on each GPU | About N times the KV, with no work repeated | Every token crosses the stages in turn, so a single request is slower and the stages stay busy only with many requests in flight |

#### Prefill: Chunked Pipeline Parallelism

For prefill, computing less matters more than computing fast, so the parallelism that keeps the most KV as prefix cache without repeating work wins. TP gives the fastest first token, but it keeps a full copy of the KV on every GPU, so it caches only as much history as one GPU holds, and agent histories exceed that even at low concurrency. DPA holds N times as much, but agent prompts range from a few new tokens to a whole uncached history, and one long cache miss makes the other GPUs wait. DCP holds as much and would match a DCP decode, sparing the re-layout, but a prefill step carries a whole chunk, so its repeated work and exchanges slow the whole prefill (see Results). PP holds as much with no work repeated, but processing a long prompt in one piece delays the first token. Our prefills therefore run chunked pipeline parallelism (CPP), with each GPU as one pipeline stage.

The chunks are what recover the first token. Sent whole, a long prompt occupies one stage at a time while the other three wait, and its first token comes only after each stage has processed the whole prompt in turn (Figure 2, top). ATOMesh instead streams it in chunks: once the pipeline is full, all four stages work on different chunks at the same time, and the first token comes as soon as the last chunk clears the final stage (Figure 2, bottom). Each chunk is one step's token budget, a deployment setting (`--max-num-batched-tokens` in ATOM). Short requests, which are most AgentX turns, are packed into the same budget and fill the room a long prompt's last chunk leaves.

```{figure} images/cpp-chunk-pipeline.svg
:width: 100%
:align: center
:alt: One long prompt running alone on four pipeline stages, sent whole so that one stage works while three wait, and streamed in chunks so that all four stages overlap and the first token comes sooner; the last chunk shares its step with short requests

Figure 2. A long prompt sent whole and streamed in chunks through four pipeline stages.
```

Under load, chunks also keep the stages in step: every step carries the same token budget, so no stage waits on a neighbor that is still working through a whole long prompt. That holds only if equal budgets cost about the same, and GLM-5.2/GLM-5.3's DeepSeek sparse attention (DSA) provides it: each query attends to at most 2,048 selected tokens, and only the lightweight indexer that selects them scans the whole context. A chunk therefore costs about the same wherever it sits in a long prompt, which makes CPP a natural fit.

#### Decode: TP at Low Load, DCP Beyond

Decode holds every running context in HBM, so its parallelism must hold the most KV, fill it evenly, and still step fast. While the running contexts fit on one GPU, TP gives the fastest step. Beyond that, the other three hold N times as much. PP slows every step, and DPA's pools fill unevenly because agent contexts span two orders of magnitude and grow within a session (see Results). DCP fills its pool evenly, and with only a few tokens per step its repeated work stays small, so our decodes switch to DCP once the contexts outgrow one GPU, on attention only, with the MoE layers staying on TP.

DCP pays for its pool with an exchange in every layer on every decode step. For GLM-5.2/GLM-5.3, one change makes that exchange cheaper and another keeps DSA exact. First, every GPU computes all query heads and projects each head's output before the merge, which cuts three collectives per layer to one all-to-all (Figure 3). Second, DSA's top-2,048 selection stays exact on a sharded KV: each GPU keeps a local top-2,048, and a small, fixed-size exchange of candidates gives every GPU the global selection.

```{figure} images/dcp-decode-layer.svg
:width: 100%
:align: center
:alt: One DCP decode layer before and after the collective redesign

Figure 3. One GLM-5.2/GLM-5.3 attention layer on a TP4 × DCP4 decode, before and after the collective redesign.
```

#### Deployment: One Prefill Feeding M Decodes

Each deployment pairs one CPP prefill with M decodes (Figure 4). With a high prefix-cache hit rate, prefill computes little per turn, so one prefill can keep up with several decodes: more decodes split the same load into smaller batches and raise interactivity; fewer raise tokens per GPU. Workloads with lower hit rates or shorter outputs shift the ratio toward prefill.

```{figure} images/pd-layouts.svg
:width: 100%
:align: center
:alt: GLM-5.2 deployment: a TP1 x PP4 CPP prefill that splits KV by layers feeds M TP4 x DCP4 decodes, as at 1P1D and 1P2D, that split KV by tokens, with the KV connector re-laying KV out between them

Figure 4. Our GLM-5.2 deployment at 1P1D and 1P2D: one CPP prefill feeds M DCP decodes.
```

### KV Cache Storage and Transfer

Each role's parallelism decides where KV sits on its side; between the two sides and across turns, it travels the connector's two paths. Our earlier post, [ATOM Meets Mooncake](https://kvcache.ai/blog/atom-meets-mooncake/), follows both through Mooncake in detail; here we summarize them and add what ATOMesh builds on top: routing each turn to the decode that already holds its history, and streaming KV to decode while prefill is still computing.

#### KV Cache Storage

Disaggregation keeps running contexts from evicting paused histories, but prefill HBM alone still fills up: each paused session holds history its next turn will reuse, so the KV worth keeping grows with every concurrent session. The next tier is host DRAM, and disaggregation leaves the decode side's share nearly idle, since decode keeps its KV in HBM. Pooling both sides' host DRAM into one store can give the prefix cache a much larger second tier. In the deployments measured here, the Store runs on the prefill node; only the 1P1D deployment, which places both roles on one node, also uses the decode role's share. Three pools hold KV in ATOMesh, and each keeps what it is placed for:

- **Prefill HBM** keeps recent histories, the first tier, enlarged by CPP's split of KV by layer.
- **Mooncake Store** keeps the histories of paused sessions.
- **Decode HBM** keeps every running context, plus recent histories as space allows.

On the next turn, prefill looks up the history in its HBM, and for what is not there, each pipeline stage loads only its own layers from the Store over RDMA. Prefill then computes only the new tokens.

Decode HBM also shrinks the next turn's handoff. A decode keeps recent histories as space allows, and only KV blocks it does not already hold are transferred, so when a session returns to the decode that served its previous turn, the transfer carries little more than the new tokens' KV. With several decodes, the router therefore routes by cache affinity: it keeps a prefix tree of the prompts it has sent to each worker and sends each request to the worker that matches most of its prompt, falling back to the least-loaded worker when queues become unbalanced.

#### KV Cache Transfer

On its way from prefill to decode, each request's KV changes layout: a prefill stage holds every token for its own layers, while a DCP decode GPU holds every Nth token for all layers (Figure 4). Copying the KV directly requires one 576-byte RDMA write per token per layer. Each write is far too small to keep the network busy. The KV connector instead gathers the rows bound for each decode GPU into contiguous buffers, sends them in a few large RDMA writes and scatters them into the decode's KV pages: 12 writes rather than 163,840 for 8K tokens of one 20-layer stage (detailed in [ATOM Meets Mooncake](https://kvcache.ai/blog/atom-meets-mooncake/)).

Large writes make each transfer efficient, but on the default relay path, ATOMesh sends a request to decode only after prefill finishes, so the transfer waits for the whole prefill and a round trip through the router (Figure 5, top).

Chunked transfer sends each request to prefill and decode at once. Decode reserves space for the whole prompt before prefill starts the request, which keeps the two sides from deadlocking, and each pipeline stage then sends a chunk's KV as soon as it finishes computing that chunk, while it computes the next one (Figure 5, bottom). A chunk's transfer can still queue behind earlier transfers, such as the history's or the previous chunk's, so when prefill ends, the last chunk and any transfers still queued remain in flight.

The cost is decode memory held for the whole prompt while prefill is still computing, so chunked transfer is opt-in for now (see Results).

```{figure} images/chunked-transfer.svg
:width: 100%
:align: center
:alt: Timeline of one request under the relay path and under chunked transfer

Figure 5. One request under the relay path and under chunked transfer.
```

## Results

```{figure} images/inferencex-tokens-per-dollar.png
:width: 80%
:align: center
:alt: InferenceX GLM-5.2 AgentX total tokens per dollar of TCO against p90 interactivity, with the MI355X ATOM curve whose points from c24 up are ATOMesh deployments

Figure 6. GLM-5.2 AgentX tokens per dollar of TCO against p90 interactivity. Data from the public InferenceX dashboard, updated November 24, 2026. InferenceX results change over time as new runs are published, so the live dashboard may differ from this snapshot.
```

Figure 6 shows our official InferenceX run ([InferenceX #5120](https://github.com/SemiAnalysisAI/InferenceX/pull/5120), [run 45336404306](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/45336404306/attempts/2)): eight points, each one hour of AgentX with no failed request. Six are ATOMesh deployments, from three decodes per prefill at c24 to one at the high-throughput end. Below c24, a single node decodes faster than any prefill/decode split, so the c1 and c2 points run one TP8 ATOM server with ATOM's GLM-5.2 mono decode ([ATOM #3266](https://github.com/ROCm/ATOM/pull/3266)), which is why the dashboard labels the curve ATOM. Here, cN means N sessions in flight, and throughput per GPU counts all prompt tokens, cached or not, plus generated tokens, over every GPU in the deployment.

The six ATOMesh points share a base recipe: 8,192-token prefill chunks; weights as shipped in `amd/GLM-5.2-MXFP4`, with MXFP4 experts; FP8 KV and indexer caches; MTP at the acceptance length InferenceX fixes; and Mooncake Transfer Engine with chunked transfer off. They also share ATOM and AITER work for GLM-5.2/GLM-5.3: an MTP layer with its own indexer, kernels tuned for each parallelism, and fused all-reduce, RMSNorm and FP8 quantization. The rest changes with concurrency:

| Concurrency | P:D | GPUs | MTP draft tokens | Prefill | Decode | Placement | Decode routing | Prefix tier |
| --- | --- | ---: | ---: | --- | --- | --- | --- | --- |
| 24 | 1P3D | 16 | 5 | TP1 × PP4 | three TP4 | one node per worker | cache-aware | four per-NIC Store pools, 349 GiB each |
| 56 | 1P2D | 12 | 4 | TP1 × PP4 | two TP4 × DCP4 | one node per worker | cache-aware | four per-NIC Store pools, 349 GiB each |
| 56–112 | 1P1D | 8 | 3 | TP1 × PP4 | one TP4 × DCP4 | one node, one NUMA node per role | round-robin | one Store pool, 2 × 768 GiB |

Interactivity rises with the number of decodes per prefill, up to 150 tokens/s per user at p90 with 1P3D at c24; the single-node TP8 point reaches 284 tokens/s per user at c1. At c56, 1P2D gives each user 41% faster tokens than 1P1D for 21% fewer tokens per GPU, as each decode runs half the batch, though the table shows the two differ in more than the ratio.

1P1D peaks at 42.1K tokens/s per GPU at c96, with the decode's KV pool near full (p90 99%). Beyond that, new sessions only queue: at c112, throughput falls to 39.1K tokens/s per GPU and median TTFT climbs from 2.9 s to 12.3 s. The prefix cache is not the cause: in an earlier sweep of this recipe on [InferenceX #4045](https://github.com/SemiAnalysisAI/InferenceX/pull/4045), the prefix-cache hit rate stayed at 94–97% up to c128, with Mooncake Store's share rising from 16% at c56 to 68% at c128 ([ATOM Meets Mooncake](https://kvcache.ai/blog/atom-meets-mooncake/) analyzes those points). Up to each deployment's peak, one prefill kept up, and the decodes, through their batch size and KV pool, set the result.

### Prefill Performance with Different Parallelisms

```{figure} images/pp-queue-drain.svg
:width: 100%
:align: center
:alt: Total tokens/s and TTFT p50 against concurrency for TP1 x PP4 and TP4 prefill

Figure 7. TP1 × PP4 against TP4 prefill on four MI355X GPUs, synthetic 8K-in/1K-out load.
```

Prefix-cache hits leave prefill little to compute, and the pipeline drains the rest. The A/B in [ATOM #1552](https://github.com/ROCm/ATOM/pull/1552) tests the pipeline alone: no prompt shares a prefix, and both prefills feed the same decode. TP4 flattens near 29K tokens/s from c128, and its median TTFT reaches 37.9 s at c256, while the pipeline keeps scaling to 46.0K tokens/s with a median TTFT of 1.6 s (Figure 7). TP4's ceiling is KV capacity: the pipeline holds 3.68× as many KV-cache blocks, short of 4× because the largest stage holds 20 of the 78 layers and each pipeline GPU has about 6% less memory left for KV. TP4 still answers first at low load, up to c32 (484 vs 704 ms at c4), and deep into a long prompt a chunk barely costs more: at 85K tokens of context, the next 8K chunk costs about 1.4% more than the one before.

A DCP prefill falls behind as well. In c96 AgentX runs on 16 GPUs in ATOM CI, both with a TP8 × DCP8 decode, a PP8 prefill delivered 410.5K tokens/s at a median TTFT of 2.4 s, against 284.1K tokens/s and 18.7 s for a TP8 × DCP8 prefill ([run 36581829947](https://github.com/ROCm/ATOM/actions/runs/36581829947), [run 36580420350](https://github.com/ROCm/ATOM/actions/runs/36580420350)). Both runs predate the DCP prefill fixes in [ATOM #2437](https://github.com/ROCm/ATOM/pull/2437), [#2506](https://github.com/ROCm/ATOM/pull/2506) and [#2496](https://github.com/ROCm/ATOM/pull/2496).

### Decode Performance with Different Parallelisms

On four decode GPUs, the decode servers' startup logs show about 3.1M tokens of GLM-5.2/GLM-5.3 KV under TP4 and one pool of about 12.6M under TP4 × DCP4. The capacity pays off even though each step does more work. In the 8-GPU long-context test in [ATOM #2001](https://github.com/ROCm/ATOM/pull/2001) (32K-token prompts, 8K-token answers, 256 requests, no MTP), TP8 held 53 such requests in KV and TP8 × DCP8 held 413, so all 256 stayed resident; on a second pass over the same prompts, which only the DCP pool still held, TP8 × DCP8 delivered 2.74× the throughput of TP8. The exchange DCP adds to every layer is what the single-exchange redesign (Figure 3) targets, and it won back another 11–16% of throughput. AgentX needs the capacity because its decode runs out of KV before it runs out of compute, as 1P1D's peak showed.

```{figure} images/dpa-vs-dcp-kv.svg
:width: 70%
:align: center
:alt: KV needed by each decode GPU's sessions under DPA4 at c32, as a share of its KV pool, with the mean that DCP4 would put on every GPU

Figure 8. KV needed by each decode GPU's sessions under DPA4 at c32, as a share of its KV pool; the blue line is the mean, which DCP4 would put on every GPU.
```

Capacity alone does not separate DCP from DPA, which also holds four GPUs' worth of KV; balance does. In a c32 AgentX run with a CPP prefill and a DPA4 decode, the four GPUs received almost equal numbers of sessions, yet one GPU's sessions needed about half its pool while the other three needed more than theirs (Figure 8). Every request that waited for KV would have fit on the least-loaded GPU; DCP spreads each session over all four GPUs, so every GPU would hold the mean and none would overflow.

### KV Transfer Performance with Different Optimizations

Both transfer changes were tested as A/Bs of 1P1D AgentX on one MI355X node, with a TP1 × PP4 prefill, a TP4 × DCP4 decode and an LMCache CPU cache, not Mooncake Store, as the prefill's prefix tier.

Large writes ([ATOM #2431](https://github.com/ROCm/ATOM/pull/2431)) were measured against a baseline that already gathered rows on prefill but still sent each decode page as its own write. At c72 they raised throughput 3.9% and cut mean TTFT 20.6%: the decode's KV pool was full, and a request holds its decode pages until its KV arrives, so a shorter transfer left fewer requests waiting for pages.

The chunked-transfer A/B ([ATOM #2425](https://github.com/ROCm/ATOM/pull/2425)) ran one hour of AgentX at each point, and its two arms differ only in `"enable_chunked_transfer": true` in the prefill's KV connector config. That flag changes more than the overlap: the chunked path skips the large writes above and has idle pipeline stages poll every millisecond, so the A/B measures chunked transfer as a whole.

| Metric | c32 relay | c32 chunked | Change | c48 relay | c48 chunked | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TTFT mean (ms) | 1,201 | 1,056 | −12.1% | 2,271 | 1,516 | −33.2% |
| p90 interactivity (tok/s/user) | 45.06 | 46.62 | +3.5% | 29.61 | 35.48 | +19.8% |
| Output tokens/s | 1,057 | 1,060 | +0.3% | 1,501 | 1,530 | +1.9% |

The gain grows with load, as the relay path's wait grows with it, while output throughput barely moves. Interactivity here covers each request's whole time, first token included, so it is not comparable with the InferenceX points.

Chunked transfer stays opt-in: at 1P1D's peak, decode has no KV to spare for reserving whole prompts, and in later runs at c64, 0.59% of requests failed when KV handoffs timed out, for a reason still under investigation. We recommend it at low to moderate concurrency, with decode KV to spare.

## Summary

In this blog, you explored how ATOMesh serves coding-agent traffic from InferenceX AgentX on AMD Instinct MI355X GPUs by running prefill and decode on separate engines. You saw why prefill runs chunked pipeline parallelism and decode runs TP at low load and DCP beyond it, how one prefill can feed several decodes, how a Mooncake Store prefix pool keeps paused histories out of the way of running contexts, and how large writes and chunked transfer move each request's KV to its decode. With these choices, our deployment reached up to 42.1K total tokens/s per GPU at 1P1D and up to 150 tokens/s per user at p90 at 1P3D.

Decode KV, which bounds chunked transfer, ran through every choice in this post. Four lessons carry over beyond GLM-5.2/GLM-5.3 and can help you plan your own disaggregated deployment for agentic workloads:

- **For prefill, skipping work matters more than doing it fast.** Most of an agent's prompt is history the prefix cache already holds, so the prefill that keeps the most cache does the least work. CPP stores each KV block once and repeats no computation, which is why one prefill kept up with several decodes.
- **A decode KV pool must be large and fill evenly.** DCP beat TP not by stepping faster but by holding more contexts at once. DPA holds as much KV as DCP in total, but it ties each session to one GPU, so one GPU overflows while another sits half empty; DCP spreads every session over all its GPUs, so none overflows first.
- **Size decode KV first.** Decode KV ran out before anything else did. 1P1D stopped scaling when the decode's KV pool filled, not when prefill fell behind. Larger writes raised throughput because a request holds its decode pages until its KV arrives, so a faster transfer frees them sooner. Chunked transfer must reserve decode KV for the whole prompt up front, so it pays off only when decode has KV to spare.
- **Choose the P:D ratio after the parallelism.** Once the parallelism lets one prefill keep up with several decodes, the ratio no longer decides whether the system keeps up, only how the same sessions are spread. More decodes per prefill mean a smaller batch on each decode and more KV in total, so each user gets tokens faster while each GPU produces fewer. The ratio is the choice between the two.

Our work on ATOMesh continues. Next, we plan to make chunked transfer robust enough to turn on by default, finish the MoRI-UMBP prefix-pool connector, and revisit DCP prefill with the fixes now in ATOM. Follow the [ATOM repository](https://github.com/ROCm/ATOM) for these updates, and stay tuned to ROCm Blogs for future posts on serving agentic workloads on AMD Instinct GPUs.

## Acknowledgments

The designs and measurements in this post come from the ATOM pull requests linked throughout and their authors. We thank AMD's ATOM, AITER, FlyDSL and ROCm teams for the serving engine, kernels and software this work builds on; the Mooncake community for Transfer Engine and Store; and the LMCache community for the CPU cache in our early runs. We also thank the SemiAnalysis InferenceX team for InferenceX and AgentX, the benchmark this post is built around.

## Additional Resources

- ATOM: [https://github.com/ROCm/ATOM](https://github.com/ROCm/ATOM)
- AITER: [https://github.com/ROCm/aiter](https://github.com/ROCm/aiter)
- ATOMesh router: [https://github.com/ROCm/ATOM/tree/main/atom/mesh](https://github.com/ROCm/ATOM/tree/main/atom/mesh)
- ATOM Meets Mooncake: [https://kvcache.ai/blog/atom-meets-mooncake/](https://kvcache.ai/blog/atom-meets-mooncake/)
- Mooncake project: [https://github.com/kvcache-ai/Mooncake](https://github.com/kvcache-ai/Mooncake)
- InferenceX: [https://inferencex.semianalysis.com/](https://inferencex.semianalysis.com/)
- AgentX benchmark: [https://github.com/SemiAnalysisAI/agentx-harness](https://github.com/SemiAnalysisAI/agentx-harness)
- AgentX trace corpus: [https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126)
- InferenceX results for this deployment: [https://github.com/SemiAnalysisAI/InferenceX/pull/5120](https://github.com/SemiAnalysisAI/InferenceX/pull/5120) (current points) and [https://github.com/SemiAnalysisAI/InferenceX/pull/4045](https://github.com/SemiAnalysisAI/InferenceX/pull/4045) (first submission)

## Disclaimers

Performance results are based on the specific test configurations described in this blog, including hardware, software versions, model, and benchmark settings. Actual results may vary. Testing was conducted between July and November 2026: the InferenceX AgentX results in Figure 6 were measured on November 24, 2026 ([run 45336404306, attempt 2](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/45336404306/attempts/2)); the PP8 and TP8 × DCP8 prefill comparison in ATOM CI on September 29, 2026; and the A/B tests in [ATOM #1552](https://github.com/ROCm/ATOM/pull/1552), [#2001](https://github.com/ROCm/ATOM/pull/2001), [#2431](https://github.com/ROCm/ATOM/pull/2431) and [#2425](https://github.com/ROCm/ATOM/pull/2425) between July and October 2026.

The information presented in this document is for informational purposes only and may contain technical inaccuracies, omissions, and typographical errors. The information contained herein is subject to change and may be rendered inaccurate for many reasons, including but not limited to product and roadmap changes, component and motherboard version changes, new model and/or product releases, product differences between differing manufacturers, software changes, BIOS flashes, firmware upgrades, or the like. Any computer system has risks of security vulnerabilities that cannot be completely prevented or mitigated. AMD assumes no obligation to update or otherwise correct or revise this information.
However, AMD reserves the right to revise this information and to make changes from time to time to the content hereof without obligation of AMD to notify any person of such revisions or changes.
THIS INFORMATION IS PROVIDED "AS IS." AMD MAKES NO REPRESENTATIONS OR WARRANTIES WITH RESPECT TO THE CONTENTS HEREOF AND ASSUMES NO RESPONSIBILITY FOR ANY INACCURACIES, ERRORS, OR OMISSIONS THAT MAY APPEAR IN THIS INFORMATION. AMD SPECIFICALLY DISCLAIMS ANY IMPLIED WARRANTIES OF NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR ANY PARTICULAR PURPOSE. IN NO EVENT WILL AMD BE LIABLE TO ANY PERSON FOR ANY RELIANCE, DIRECT, INDIRECT, SPECIAL, OR OTHER CONSEQUENTIAL DAMAGES ARISING FROM THE USE OF ANY INFORMATION CONTAINED HEREIN, EVEN IF AMD IS EXPRESSLY ADVISED OF THE POSSIBILITY OF SUCH DAMAGES.
AMD, the AMD Arrow logo, AMD Instinct, ROCm and combinations thereof are trademarks of Advanced Micro Devices, Inc. Other product names used in this publication are for identification purposes only and may be trademarks of their respective companies.
© 2026 Advanced Micro Devices, Inc. All rights reserved
