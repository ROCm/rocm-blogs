---
blogpost: true
blog_title: "Accelerating MoE Inference on AMD Instinct GPUs with Petit MegaMoE"
date: "07 Dec 2026"
author: "Zihao Mu, Maohua Zhu, Stanley Winata, Haohui Mai, Dimple Prajapati, Lei Zhang antiagainst, Ning Zhang, George Wang"
thumbnail: "petit-megamoe-cover.png"
tags: "AI/ML, Partner Applications, LLM, Optimization, Performance, Serving"
category: "Ecosystems and Partners"
target_audience: "LLM inference engineers, GPU kernel developers, and performance engineers building or optimizing expert-parallel Mixture-of-Experts inference with ROCm and vLLM on AMD Instinct GPUs."
key_value_propositions: "Showcases CausalFlow's Petit MegaMoE in the ROCm ecosystem and explains how direct xGMI communication, fine-grained synchronization, and persistent GPU workers accelerate expert-parallel MoE inference on AMD Instinct MI350X GPUs. Combines architecture analysis, token-count benchmarks, and controlled vLLM graph-execution experiments to help developers evaluate optimizations from GPU kernels through end-to-end serving."
language: English
myst:
    html_meta:
        "author": "Zihao Mu, Maohua Zhu, Stanley Winata, Haohui Mai, Dimple Prajapati, Lei Zhang, Ning Zhang, George Wang"
        "description lang=en": "Explore Petit MegaMoE on AMD Instinct MI350X GPUs, with xGMI communication, expert parallelism, and vLLM performance analysis."
        "keywords": "Petit MegaMoE, CausalFlow, AMD Instinct MI350X, ROCm, AMD CDNA 4, mixture of experts, MoE inference, expert parallelism, xGMI, vLLM, GPU optimization"
        "vertical": "AI, Developers"
        "amd_category": "Developer Resources"
        "amd_asset_type": "Blog"
        "amd_technical_blog_type": "Ecosystem and Partners"
        "amd_blog_hardware_platforms": "Instinct GPUs"
        "amd_blog_development_tools": "ROCm Software, Open-Source Tools"
        "amd_blog_applications": "AI Inference, Generative AI"
        "amd_blog_topic_categories": "AI & Intelligent Systems"
        "amd_blog_authors": "Zihao Mu, Maohua Zhu, Stanley Winata, Haohui Mai, Dimple Prajapati, Lei Zhang, Ning Zhang, George Wang"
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

# Accelerating MoE Inference on AMD Instinct GPUs with Petit MegaMoE

Expert parallelism distributes a Mixture-of-Experts (MoE) model across GPUs, but distributing the weights is only the beginning. Each token must reach the GPUs that own its selected experts, and the results must return promptly enough to keep decoding moving. As expert computation becomes faster, the cost of moving data and coordinating work becomes harder to hide.

Petit MegaMoE addresses this problem on AMD Instinct™ GPUs by designing the communication and compute paths together. Developed by CausalFlow.ai, it combines a linear peer-memory layout, direct xGMI transfers, fine-grained synchronization, and persistent GPU workers. These choices connect the capabilities of AMD CDNA™ 4 to the small, irregular expert workloads encountered during inference.

In this blog, you will explore how Petit MegaMoE uses AMD CDNA 4 memory access and peer communication, trace its latency across token counts, and evaluate graph execution and output-projection tuning in vLLM. Use these measurements to decide which kernel changes merit testing in serving.

The table summarizes local MoE latency and serving measurements for DeepSeek V4 Pro workloads on eight MI350X GPUs.

| Measurement | Result | Workload |
| --- | --- | --- |
| Petit A4W4 full-call latency | **0.915 ms** | 1,024 tokens per rank, eight MI350X GPUs, uniform routing, BF16 input and output |
| Graph execution configuration | **36.0% lower time per output token** | Three paired restarts at concurrency 128, comparing two configurations of the same Petit build |

The first row measures a single MoE call. The second measures the effect of a graph-execution setting during serving.[^results] The following sections trace Petit's data path, show how latency changes with token count, and examine which kernel improvements carry over to serving.

The original architecture and published results are described in CausalFlow's [Petit MegaMoE engineering article](https://www.causalflow.ai/blogs/2026-09-engineering-efficient-multi-gpu-moe-kernels-amd/). This article extends that discussion with the available local measurements.

## How Expert Parallel MoE Executes

For each token, an MoE router selects a small set of experts. A gated expert performs gate and up projections, applies an activation and elementwise multiplication, and projects the intermediate representation back to the model's hidden dimension:

```text
intermediate_i(x) = SiLU(x W_gate_i) ⊙ (x W_up_i)
expert_i(x)       = intermediate_i(x) W_down_i
MoE(x)            = Σ_i∈topk(x) routing_weight_i(x) × expert_i(x)
```

The final multiplication is the **expert output projection**, also called the **down projection** or, when the gate/up projections are grouped as the first GEMM, **GEMM2**. [Petit names the corresponding implementation stage `Stage2`](https://github.com/causalflow-ai/petit-kernel/blob/master/lib/moe/rocm/mega_moe/mega_moe_two_stage_kernel.cuh). Here, output-projection kernel refers to that implementation, including its input-readiness checks, data loads, and output processing—not just the matrix multiplication.

With expert parallelism (EP), each GPU rank owns part of the expert pool. The layer routes tokens, dispatches their activations, executes the experts, and combines the returned outputs. During decode, a small batch leaves little computation over which to amortize communication, synchronization, and kernel launches.

Figure 1 outlines this dataflow and shows how persistent workers can process ready token groups while other transfers continue.

![MoE dataflow and execution overlap](images/petit-megamoe-execution.png)

*Figure 1. Conceptual MoE dataflow. Petit makes ready token groups available to persistent workers. The rows illustrate execution dependencies rather than measured timelines; the full layer can contain multiple kernels.*

The goal is to shorten the slowest rank's critical path. A transfer helps when it makes useful inputs available sooner. A compute optimization helps when the saved time remains visible after communication and scheduling are included.

## Designing the Data Path for AMD CDNA 4

MI350X and MI355X use AMD CDNA 4 and the `gfx950` target. The architecture provides 256 active compute units (CUs), 160 KB of local data share (LDS) per CU, and native microscaling formats, as documented in AMD's [workload optimization guide](https://rocm.docs.amd.com/en/docs-7.2.4/how-to/rocm-for-ai/inference-optimization/workload.html). The measurements in this article use **eight MI350X GPUs**.

### Linear Peer Addressing

A symmetric heap makes memory from peer GPUs accessible to a kernel. Instead of looking up a separate base pointer for each destination rank, Petit's layout places peer buffers into a linear virtual address range. A remote location can then be expressed as

```text
remote_address = heap_base + destination_rank × rank_stride + local_offset
```

This layout fits AMD buffer instructions, which use a compact resource descriptor and offsets to address data. CausalFlow's design describes descriptor ranges of up to 4 GiB, hardware bounds checking, and per-access cache control. The 4 GiB range belongs to the descriptor's addressing mechanism; the application can manage a larger memory space.

Cache policy also matters. Streaming expert weights with little reuse can favor bypassing L2, while other traffic benefits from retained cache capacity. Where the selected data path permits it, buffer instructions can support asynchronous transfers into LDS. The memory layout gives the kernel access to these mechanisms while keeping address calculation simple.

Virtual address layout and physical allocation remain separate concerns. HIP provides distinct operations for reserving addresses, creating allocations, mapping them, and granting peer access. The [HIP virtual memory guide](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_runtime_api/memory_management/virtual_memory.html) describes this sequence.

### Direct xGMI Dispatch

Petit pushes activations from their source GPUs to the ranks that own the selected experts. This distributes transfer initiation across the senders and lets work advance over the peer fabric as inputs become available.

The original authors evaluated a tradeoff: pushing inputs gives up an opportunity to load remote memory asynchronously into LDS, but avoids an additional receive-side wait in the pull path. For their workload, the complete push path was faster. This is a scheduling decision as much as an instruction choice: the useful quantity is the time until an expert can consume its inputs.

### Fine-Grained Synchronization and Persistent Workers

Petit groups tokens in units of 32 and uses ticketed readiness counters to coordinate work. A ready group can begin expert execution while unrelated traffic continues. Distributing readiness information also reduces contention on a single global flag.

The publication order is essential. Payload writes must complete with the visibility required by the protocol before a producer publishes readiness. The consumer must observe that readiness under matching ordering rules before loading the payload. Petit uses buffer-instruction cache controls to support this protocol without making a full L1/L2 flush the default operation.

Figure 2 connects the linear peer-memory layout to this payload-to-readiness sequence, making the producer and consumer dependencies explicit.

![Linear peer memory and readiness publication](images/petit-megamoe-peer-readiness.png)

*Figure 2. Linear peer addressing and the payload-to-readiness dependency. The sequence expresses the protocol invariant; the implementation supplies the required memory ordering and visibility operations.*

Persistent workers stay available to process successive work items, reducing repeated launches and allowing dynamic scheduling. Communication and computation still share CUs, registers, and LDS, so the worker allocation and matrix tile shape must match the available work.

## Routing Imbalance Determines the Busiest Rank

Uniform routing is useful for comparing kernels, but serving rarely distributes work perfectly. In CausalFlow's DeepSeek V4 Pro profiling over GSM8K, the busiest rank received approximately **44%** of token-expert assignments in some layers. Uniform EP8 routing would assign **12.5%** to each rank.

Figure 3 shows how the maximum rank share varies across the profiled MoE layers and compares it with the uniform EP8 share.

![Routing imbalance across MoE layers](images/petit-megamoe-routing-skew.png)

*Figure 3. Maximum rank share across 61 MoE layers in [CausalFlow's routing experiment](https://www.causalflow.ai/blogs/2026-09-engineering-efficient-multi-gpu-moe-kernels-amd/). Prefill and decode values are approximate, reconstructed from the published chart. The dashed line marks the uniform EP8 share.*

That 44% share represents about **3.5× the uniform load share**. A busy rank must absorb more activation traffic and execute more expert work while other ranks may run out of useful tasks. Petit responds by adjusting communication CU allocation and matrix tile choices to the available work.

The local benchmark shape helps put this granularity in context. It uses eight ranks, 384 experts, top-k 6, hidden dimension 7,168, and expert intermediate dimension 3,072. If each rank originates M tokens and routing is uniform, the average assignments per expert are

```text
average assignments per expert = 8 × M × 6 / 384 = M / 8
```

At 256 tokens per rank, that is only 32 assignments per expert; at 512, it is 64. Many small expert matrices can therefore coexist with a substantial total workload. Both the token count and the rank distribution matter when selecting tiles and scheduling workers. The 3.5× load concentration is not itself a measured slowdown.

## Performance Across Token Counts and Serving Concurrency

CausalFlow evaluated Petit with expert parallelism across eight GPUs (EP8). Its microbenchmark uses uniform routing, while its serving benchmark runs DeepSeek V4 Pro on all 1,319 GSM8K questions.

### MoE Latency and Throughput Across Token Counts

Figure 4 shows Petit's effective throughput as the number of tokens per rank increases in CausalFlow's published microbenchmark.

![Published Petit effective throughput across eight token counts](images/petit-megamoe-source-microbenchmark.png)

*Figure 4. Effective throughput for Petit, redrawn with permission from [CausalFlow's published benchmark](https://www.causalflow.ai/blogs/2026-09-engineering-efficient-multi-gpu-moe-kernels-amd/). Values were estimated from the original SVG and retain the source's FLOP convention.*

In the published curve, Petit reaches approximately 420 effective TFLOPS at 256 tokens per rank and 840 at 1,024.

Figure 5 shows the elapsed time for a complete Petit MoE call at the same eight token counts. Each call starts with BF16 hidden states, uses 4-bit activations and weights (A4W4) for expert computation, and returns a combined BF16 output. The timing includes routing, communication, and expert computation.

![Local Petit A4W4 full-call latency across eight token counts](images/petit-megamoe-clang24-microbenchmark.png)

*Figure 5. Local Petit A4W4 latency from BF16 input to combined BF16 output. Each point is the median of three independent sweeps on an idle system using the same Clang 24 build.*

| Tokens per rank | Median Petit A4W4 latency (ms) |
| ---: | ---: |
| 8 | 0.273 |
| 16 | 0.360 |
| 32 | 0.381 |
| 64 | 0.390 |
| 128 | 0.406 |
| 256 | 0.461 |
| 512 | 0.649 |
| 1,024 | **0.915** |

Median full-call latency ranges from 0.273 ms at 8 tokens per rank to 0.915 ms at 1,024. The spread between the fastest and slowest sweep at a given token count ranges from 0.26 to 4.76 μs.

### End-to-End Serving

Time per output token (TPOT) measures the average decode interval after the first token. Figure 6 shows how that interval changes with serving concurrency for Petit running DeepSeek V4 Pro.

![Published Petit time per output token at five serving concurrency levels](images/petit-megamoe-source-serving.png)

*Figure 6. Petit serving DeepSeek V4 Pro on GSM8K with EP8, redrawn with permission from [CausalFlow's published serving benchmark](https://www.causalflow.ai/blogs/2026-09-engineering-efficient-multi-gpu-moe-kernels-amd/). Values were estimated from the original SVG. Lower TPOT is better.*

| Concurrency | Estimated Petit TPOT (ms) |
| ---: | ---: |
| 8 | 48.98 |
| 16 | 48.45 |
| 32 | 63.20 |
| 64 | 83.73 |
| 128 | 100.06 |

The published Petit curve stays near 49 ms per output token at concurrency 8 and 16, then rises to about 100 ms at concurrency 128.

The local serving experiments below hold concurrency at 128 to study graph execution and a change to the expert output projection in separate experiments.

## Integrating with vLLM Graph Execution

Kernel efficiency is one part of the serving stack. Framework compilation, graph capture, batching, and scheduling determine how those kernels are invoked. A controlled Petit experiment at concurrency 128 illustrates the size of this integration opportunity.

The comparison holds the reference Petit build, checkpoint, prompts, async scheduling, 512-token batching limit, `FULL_AND_PIECEWISE` graph mode, FP8 KV cache, and all substantive command and environment values fixed. Within each pair, only `VLLM_USE_BREAKABLE_CUDAGRAPH` changes. The pairs are fresh server restarts, not different configurations: pair 1 runs disabled then enabled, pair 2 reverses the order, and pair 3 runs disabled then enabled. Ports, paths, and restart identity differ by construction.

Figure 7 shows TPOT and time to first token (TTFT) for all three restart pairs, so you can compare the two graph configurations and the variation across restarts.

![Paired graph execution results](images/petit-megamoe-graph-execution.png)

*Figure 7. Three independent server-restart pairs under the same substantive configuration. Each point is a run's mean TPOT or TTFT. Horizontal offsets identify restart pairs, not different configurations. Within each pair, only `VLLM_USE_BREAKABLE_CUDAGRAPH` changes; the order is reversed in pair 2 to reduce ordering bias.*

| Concurrency 128 metric | Option disabled | Option enabled |
| --- | ---: | ---: |
| TPOT, median of run means | 109.61 ms | **70.05 ms** |
| TPOT range across restarts | 109.05–109.83 ms | 69.80–70.48 ms |
| TTFT, median of run means | 423.57 ms | **288.12 ms** |
| GSM8K exact match, median | 96.21% | 96.36% |
| Output-cap hits, three runs total | 3 | 2 |

TPOT improves in every pair, with reductions of 35.70–36.22% and a paired median of **36.00%**. Diagnostic subsets with identical generated text retain roughly 35–36% reductions. Those subsets support the interpretation that output length alone does not explain the result.

The graph-enabled configuration serves as the reference for the output-projection experiment at concurrency 128.

## Tuning the Expert Output Projection

The output projection consumes each expert's intermediate activations and multiplies them by its output weights. Its launch grid controls how many thread blocks, or persistent workgroups, are launched to consume Stage 2 tickets. More workgroups can expose additional parallelism, but only an occupancy-limited subset can reside at once, and each workgroup can consume multiple tickets through the existing persistent loop.

The local tuning experiment specializes one shape: EP8, 384 experts, top-k 6, hidden 7,168, intermediate 3,072, and **exactly 512 input tokens per rank**. It increases the Stage 2 launch grid from **1,280 to 3,584 workgroups**, equivalent to grid factors of 5 and 14 over 256 CUs. In that broad sense it increases the number of persistent workers launched, but it does not change threads per block, tile shape, the persistent ticket loop, numerical operations, or weight layout. The 256-token shape keeps the reference 1,280-workgroup grid as a control.

Figure 8 separates the profiled output-projection intervals from the unprofiled complete-MoE timings, helping you distinguish a kernel-level change from its effect on the full call.

![Output-projection profiling and complete MoE latency](images/petit-megamoe-output-projection.png)

*Figure 8. Left: output-projection kernel intervals for three grid factors, using the same later 48 calls per rank and averaging eight ranks. Right: unprofiled complete-MoE timings for 512 tokens per rank across three independent restart groups.*

The profile identifies a promising change: the output-projection interval falls from **240.71 to 215.48 μs**, about **10.5%**. Unprofiled full-call measurements then establish the actual microbenchmark benefit: **692.13 to 661.65 μs**, with a median paired latency reduction of **4.40%**.

The complete-call improvement is smaller because other work remains on the path, and profiling changes timing conditions. The unchanged 256-token control shows no benefit, with a paired reduction of −0.45%. Recorded mean clocks at the 512-token shape are about 2,138 MHz for the reference build and 2,097 MHz for the tuned build. This provides context for the result without claiming a clock-normalized gain or an occupancy measurement.

### Serving Check for the Local Output-Projection Variant

We also evaluated this experimental local Stage 2 grid variant in the graph-enabled concurrency-128 serving configuration. Across three restart pairs, TPOT changes were −0.17%, +0.21%, and −2.26%, so the experiment established neither stable serving acceleration nor a causal regression. The records do not quantify how often the exact-512 branch executes, and output-length tails differ between builds. We therefore retain the reference Petit build with the breakable option enabled for serving.

## Summary

In this blog, you explored how Petit MegaMoE combines AMD-specific memory access, direct xGMI communication, and persistent expert workers. You examined how Petit performs across token counts and serving concurrencies, evaluated its vLLM graph configuration, and traced an output-projection change from a fixed-shape microbenchmark to serving.

For developers building on this approach:

1. **Validate the peer-memory protocol.** Check mapping, permissions, payload visibility, and synchronization progress separately.
2. **Measure the intended workload.** Include token-count and concurrency sweeps, and account for routing imbalance when selecting worker allocations and tiles.
3. **Establish framework execution first.** Keep graph mode, batching, and scheduling fixed while evaluating a kernel change.
4. **Make the serving decision from serving data.** Review TPOT, TTFT, throughput, answer quality, and output tails together.

Future evaluations can extend the paired serving measurements across concurrency levels, measure how often the specialized 512-token shape executes, and test worker allocations under imbalanced routing. These follow-ups would help establish how the observed behavior changes with the workload. Follow the [Petit repository](https://github.com/causalflow-ai/petit-kernel) for implementation updates and current requirements, and explore [ROCm Blogs](https://rocm.blogs.amd.com/) for related AMD Instinct inference and optimization articles.

## Test Configuration and Performance Notes

The local tests ran on eight AMD Instinct MI350X GPUs (`gfx950`, 256 compute units per GPU). The host reported ROCm `7.1.1`. The test container used ROCm `7.2.3`, Python `3.12`, PyTorch `2.11.0+gitd0c8b1f`, and PyTorch HIP `7.2.53211`. The local software stack also included MORI `1.2.0`. The container is available on [Docker Hub](https://hub.docker.com/r/maohuazhu07/vllm-openai-rocm) as `maohuazhu07/vllm-openai-rocm:v0.27.1-petit-integration`.

The October 12–13 graph-execution and output-projection experiments used [Petit](https://github.com/causalflow-ai/petit-kernel) builds compiled with AMD Clang 23. For the October 21 microbenchmark in Figure 5, we rebuilt Petit with Ubuntu Clang `24.0.0`. Each Petit point is the median of three independent sweeps on an idle system. All 24 measurements span the full call from BF16 hidden states to the combined BF16 output.

For the local serving experiments, we calculate the percentage change within each restart pair and report the median across pairs. Figures 4 and 6 use approximate values from CausalFlow's published charts. The October 21 measurements cover the Petit microbenchmark in Figure 5.

[^results]: Zihao Mu (AMD) ran the local tests in October 2026 and completed the final Petit microbenchmark sweeps on October 21. Haohui Mai, Maohua Zhu, and Xiangyun Ding of CausalFlow.ai reported the original results shown in Figures 3, 4, and 6. The 35.9953% TPOT reduction is the median across three paired comparisons with the breakable graph option disabled and enabled for the same Petit build at concurrency 128.

```{update} Dec 8, 2026
We removed the performance comparisons with FlyDSL and vLLM/AITER and updated the text, tables, and figures to report only Petit MegaMoE results.
```

## Disclaimers

The information presented in this document is for informational purposes only and may contain technical inaccuracies, omissions, and typographical errors. The information contained herein is subject to change and may be rendered inaccurate for many reasons, including but not limited to product and roadmap changes, component and motherboard version changes, new model and/or product releases, product differences between differing manufacturers, software changes, BIOS flashes, firmware upgrades, or the like. Any computer system has risks of security vulnerabilities that cannot be completely prevented or mitigated. AMD assumes no obligation to update or otherwise correct or revise this information.
However, AMD reserves the right to revise this information and to make changes from time to time to the content hereof without obligation of AMD to notify any person of such revisions or changes.
THIS INFORMATION IS PROVIDED "AS IS." AMD MAKES NO REPRESENTATIONS OR WARRANTIES WITH RESPECT TO THE CONTENTS HEREOF AND ASSUMES NO RESPONSIBILITY FOR ANY INACCURACIES, ERRORS, OR OMISSIONS THAT MAY APPEAR IN THIS INFORMATION. AMD SPECIFICALLY DISCLAIMS ANY IMPLIED WARRANTIES OF NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR ANY PARTICULAR PURPOSE. IN NO EVENT WILL AMD BE LIABLE TO ANY PERSON FOR ANY RELIANCE, DIRECT, INDIRECT, SPECIAL, OR OTHER CONSEQUENTIAL DAMAGES ARISING FROM THE USE OF ANY INFORMATION CONTAINED HEREIN, EVEN IF AMD IS EXPRESSLY ADVISED OF THE POSSIBILITY OF SUCH DAMAGES.
AMD, the AMD Arrow logo, AMD Instinct, AMD CDNA, ROCm, and combinations thereof are trademarks of Advanced Micro Devices, Inc. Other product names used in this publication are for identification purposes only and may be trademarks of their respective companies.
© 2026 Advanced Micro Devices, Inc. All rights reserved
