---
blogpost: true
blog_title: "Hyperloom on AMD Radeon GPUs and Ryzen AI Max"
date: "15 Dec 2026"
author: "Mehdi Saeedi, Chaojun Hou, Mark Wevers, Zhenyu Gu, Emad Barsoum"
thumbnail: 'hyperloom-radeon-thumbnail.jpg'
tags: "Serving, Optimization, AI/ML, Hyperloom, LLM"
category: "Software tools & optimizations"
target_audience: "AI developers, workstation and local-inference users, and teams deploying LLMs on AMD Radeon GPUs and Ryzen AI Max."
key_value_propositions: "Hyperloom now optimizes vLLM on the Radeon AI PRO R9700 and R9600D, the Radeon PRO W7900 and the Ryzen AI Max+ 395 out of the box. Each GPU is read from the machine, with no setup, and results are A/B-confirmed against stock configurations on all four GPUs."
language: English
myst:
    html_meta:
        "author": "Mehdi Saeedi, Chaojun Hou, Mark Wevers, Zhenyu Gu, Emad Barsoum"
        "description lang=en": "Learn how Hyperloom autonomously optimizes vLLM on AMD Radeon GPUs and Ryzen AI Max, with A/B-confirmed gains on four GPUs."
        "keywords": "Hyperloom, Radeon, Ryzen AI Max, RDNA, vLLM, KernelForge, GEAK, TraceLens, inference optimization"
        "vertical": "AI, Developers"
        "amd_category": "Developer Resources"
        "amd_asset_type": "Blog"
        "amd_technical_blog_type": "Tools, Features, and Optimizations"
        "amd_blog_hardware_platforms": "Radeon Graphics, Ryzen Processors"
        "amd_blog_development_tools": "ROCm Software"
        "amd_blog_applications": "AI Inference"
        "amd_blog_topic_categories": "AI & Intelligent Systems"
        "amd_blog_authors": "Mehdi Saeedi, Chaojun Hou, Mark Wevers, Zhenyu Gu, Emad Barsoum"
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

# Hyperloom on AMD Radeon GPUs and Ryzen AI Max

ROCm™ [Hyperloom](https://github.com/AMD-AGI/Hyperloom) is an open-source system that takes an AI model, a serving framework and a GPU, and then spends hours, unattended, making that model serve faster. It tunes the server's settings, edits the framework's source code where that helps, and rewrites the GPU code underneath, measuring and validating every change before it keeps it. Our [previous Hyperloom post](https://rocm.blogs.amd.com/software-tools-optimization/hyperloom-optimization/README.html) showed it at work on AMD Instinct™ data center GPUs. In this post we take the same system to AMD Radeon™ graphics cards and to the Ryzen™ AI Max+ 395, explain what it took to get it running there, and share what it found when we left it alone on four of these GPUs for twenty hours at a time.

## Takeaways

- Hyperloom now optimizes [vLLM](https://github.com/vllm-project/vllm) on the Radeon AI PRO R9700 and R9600D, the Radeon PRO W7900 and the Ryzen AI Max+ 395 (with its built-in Radeon 8060S GPU), out of the box.
- There is nothing to register: Hyperloom reads each GPU's architecture, compute units, memory and clocks from the machine it runs on.
- We ran twelve unattended 20-hour vLLM sessions on these GPUs and then re-measured every result outside Hyperloom; the numbers are in the results section.

## Hyperloom in Brief

Anyone who has tuned an inference server knows the routine: profile the workload, find where the time goes, change something, and measure again. Done by hand, that loop takes a specialist's time for every model, every framework release and every new GPU. Hyperloom automates it with a team of AI agents built for long, unattended runs: a coordinator keeps the whole run focused on its goal over many hours, a knowledge base lets every run build on what earlier runs learned, and clear limits on what each agent may change keep the source tree safe.

A session starts from a model, a serving framework, a GPU, a description of the workload to optimize and a time budget, and then runs a closed loop of optimizing, validating and learning (Figure 1).

```{figure} ./images/fig1-session.png
:align: center
:width: 50%
:alt: Flowchart of a Hyperloom session: inputs feed a prelude, then framework optimization, kernel optimization and a sweep, which loops back while budget and headroom remain, then a close stage that writes to the recipe knowledge base used for warm starts.

*Figure 1: A Hyperloom session.*
```

The session opens with a **prelude** that measures the stock configuration as a baseline, replays the closest recipe that worked on a similar setup before, and profiles the workload. Part of that profile is a roofline: a comparison of how fast each piece of GPU code runs against the most the GPU could deliver, given its compute throughput and memory bandwidth, which tells Hyperloom where the remaining headroom is. Then comes **framework optimization**, where Hyperloom works on how the model is served: server flags and environment variables, the numeric precision of the weights and of the KV cache (the memory that holds what the model has already read), the attention implementation, how requests are batched, and speculative decoding, which we come back to in the results. When no setting does the job, an agent writes a patch to the framework's own source code.

**Kernel optimization** goes one level deeper. A kernel is a small program that runs on the GPU and does one piece of the model's math, such as a matrix multiplication or the attention step; a model's speed on a given GPU largely comes down to how well its handful of busiest kernels fit that GPU. Hyperloom hands those busiest kernels to one of two AMD kernel optimization tools, which proposes faster versions. [GEAK](https://github.com/AMD-AGI/GEAK), Hyperloom's default, runs its own search over which kernels to optimize and how, and [KernelForge](https://github.com/AMD-AGI/Hyperloom/tree/main/src/kernelforge) works through a sequence of focused passes such as tuning, fusing several kernels into one, and rewriting a kernel from scratch. Whichever tool proposes a kernel, Hyperloom keeps it only after measuring the whole server again and confirming that throughput went up and accuracy did not go down. Finally, a **sweep** re-measures the accumulated changes across different loads, and if there is time left and still headroom, the session goes around the loop again before it **closes**, writes its report and records what it learned.

Four kinds of agents share the work. An orchestration agent plans the whole run, a critic weighs in on every keep-or-revert decision, a robustness agent keeps the run moving forward, and specialist agents write each patch in an isolated copy of the source tree. None of them is trusted with numbers: the coordinator runs every benchmark itself, so nothing is kept on an agent's say-so.

## Bringing Hyperloom to Radeon

On Radeon, Hyperloom works across every layer it touches, from identifying the GPU to profiling the workload and rewriting its kernels (Figure 2).

```{figure} ./images/fig2-stack.png
:align: center
:width: 70%
:alt: Layered diagram of Hyperloom on Radeon: Hyperloom agents and measurement on top of vLLM 0.34, the KernelForge, GEAK and TraceLens backends, the ROCm 10.0 stack, and the R9700, R9600D, W7900 and Ryzen AI Max+ 395 GPUs.

*Figure 2: The layers Hyperloom uses on Radeon, and what each supports today.*
```

### The GPUs

| GPU | Architecture | Memory |
| --- | --- | --- |
| Radeon AI PRO R9700 | RDNA 4, gfx1201 | 32 GB GDDR6 |
| Radeon AI PRO R9600D | RDNA 4, gfx1201 | 32 GB GDDR6 |
| Radeon PRO W7900 | RDNA 3, gfx1100 | 48 GB GDDR6 |
| Ryzen AI Max+ 395 (Radeon 8060S) | RDNA 3.5, gfx1151 | Up to 128 GB unified LPDDR5X |

Table 1: The GPUs in this post.

All four GPUs are built on AMD's RDNA architecture, which runs its threads in groups of 32, has its own matrix instructions, and has its own balance of fast on-chip memory and registers. [AITER](https://github.com/ROCm/aiter), AMD's library of hand-optimized AI operators, supports RDNA, and vLLM 0.34 uses it on these GPUs. How fast a model runs comes down to how well its busiest kernels fit these details, so the kernel tools learn each architecture they write for and shape their code around the chip it will run on.

### GPU Identity

You do not need to tell Hyperloom which GPU you have. It reads the architecture, the number of compute units, the memory size and the clock speeds directly from the machine and names the GPU by the product name it reports, so a Radeon card works out of the box. For the rare GPU that reports no product name, you can name it on the command line with `--gpu-type`.

### vLLM

vLLM runs on all four GPUs from the [`vllm/vllm-openai-rocm:v0.34.0-rocm100`](https://hub.docker.com/r/vllm/vllm-openai-rocm) image. Starting with vLLM 0.34, AITER registers its operators on RDNA as well, and every session in this post started from the same RDNA launch: AITER turned on (`VLLM_ROCM_USE_AITER=1`, with `VLLM_ROCM_USE_AITER_RMSNORM=0`) and AITER's unified attention backend selected with `--attention-backend ROCM_AITER_UNIFIED_ATTN`.

### Teaching the Kernel Tools About RDNA

GEAK has serving policies for RDNA 4 and RDNA 3.5 and keeps its knowledge organized by architecture, so a kernel search on a Radeon GPU draws on what fits that GPU. For KernelForge, supporting a new GPU means giving it an architecture profile, a description of the chip's instruction set, matrix instructions and memory hierarchy that its passes use to write code for that chip. KernelForge has profiles for all three architectures in this post: gfx1201 for the R9700 and R9600D, gfx1100 for the W7900, and gfx1151 for the Ryzen AI Max.

### Profiling and the Roofline

Profiling and roofline analysis work on all four GPUs. Hyperloom records a profile of the running server and analyzes it with [TraceLens](https://github.com/AMD-AGI/TraceLens), which ranks the kernels by how much time they take and shows how close each one gets to what the GPU's compute and memory bandwidth allow. That tells Hyperloom where the time goes and how much headroom is left, so it spends its effort on the kernels that matter. When a GPU's peak figures are not already known, Hyperloom measures them on the machine in a few minutes and reuses them, so every Radeon GPU gets the same analysis without any setup from you.

### Memory on Ryzen AI Max

The Radeon 8060S inside the Ryzen AI Max has no memory of its own; it shares the system's memory with the CPU. Firmware can set part of that memory aside as dedicated GPU memory, and the GPU reaches the rest through a mapping called GTT. vLLM sizes itself from the dedicated portion when it is large and from GTT when it is small, and we ran both arrangements: one system with 64 GiB set aside for the GPU, and another with only 2 GiB set aside and about 62 GiB reachable through GTT. Because the memory is shared, any other process holding GPU memory on the same chip takes from the same pool.

## Results

### What We Ran

We ran twelve sessions, each on a single GPU and each left alone for 20 hours. All of them used Hyperloom ([`6ed4c302`](https://github.com/AMD-AGI/Hyperloom/commit/6ed4c30268026146b0bb6776673c707d612fb20e)) on vLLM 0.34 with [ROCm 10.0](https://rocm.docs.amd.com/en/docs-10.0.0/) ([`vllm/vllm-openai-rocm:v0.34.0-rocm100`](https://hub.docker.com/layers/vllm/vllm-openai-rocm/v0.34.0-rocm100/images/sha256-2a6642bc2e5a76f42145d816031dc518258902e22ebdf2b74f71ecf78a9f5574), PyTorch 2.13, Triton 3.8), used KernelForge for the kernel stage, and started from the RDNA launch described above. The agents ran on Claude Opus 5.5 through Claude Code in ten sessions, and on GPT-5.6 Sol through Codex in the other two (Qwen3.5-9B on the R9600D and Qwen3.5-35B-A3B on the W7900). The workload was the same everywhere: random prompts of 512 tokens, 128 tokens generated per request with greedy decoding, and 15 requests in flight at a time, with a GSM8K accuracy check on every change a session kept.

The models, at pinned revisions, cover dense and mixture-of-experts (MoE) models across several number formats: [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B), [Qwen3.5-35B-A3B-GPTQ-Int4](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-GPTQ-Int4), [Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct), [gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b) and [Qwen3-14B-FP8](https://huggingface.co/Qwen/Qwen3-14B-FP8), in BF16, FP8, int4 and MXFP4. Four sessions ran on the R9700, three on the R9600D, three on the W7900 and two on Ryzen AI Max+ 395 systems; the full system configuration is at the end of this post.

### How We Checked Every Number

Hyperloom measures every change it keeps, and for this post we went one step further and measured every session's result again, outside Hyperloom, on the same machine and GPU it ran on and in a fresh container of the same image. Each comparison pitted the stock launch against Hyperloom's final configuration, with all of its server flags, environment settings and source changes; for the sessions that kept rewritten kernels, a third arm ran the final configuration with those kernels taken out. Every launch got a fresh server and a warm-up, the arms took turns in a different order in each of three rounds, and each reported number is the median of the three. Accuracy was checked with [GSM8K](https://huggingface.co/datasets/openai/gsm8k), through the same [evaluation harness](https://github.com/EleutherAI/lm-evaluation-harness) Hyperloom uses, on all 1,319 questions (400 on Ryzen AI Max), and the stock and final answers were compared question by question.

### Throughput and Accuracy

| GPU | Model | Type | Precision | Throughput gain (c=15) | Single-user gain (c=1) | GSM8K, final / stock |
| --- | --- | --- | --- | --- | --- | --- |
| Ryzen AI Max+ 395 | Qwen3.5-35B-A3B | MoE, 3B active | int4 | 2.73× | 2.31× | 0.840 / 0.850 |
| Radeon AI PRO R9600D | gpt-oss-20b | MoE, 3.6B active | MXFP4 | 1.81× | 4.22× | 0.941 / 0.942 |
| Ryzen AI Max+ 395 | Qwen3.5-9B | dense | BF16 | 1.70× | 2.58× | 0.828 / 0.840 |
| Radeon AI PRO R9700 | Qwen3.5-9B | dense | BF16 | 1.69× | 2.17× | 0.831 / 0.816 |
| Radeon PRO W7900 | Qwen3.5-9B | dense | BF16 | 1.68× | 2.55× | 0.829 / 0.827 |
| Radeon AI PRO R9600D | Qwen3.5-35B-A3B | MoE, 3B active | int4 | 1.63× | 2.26× | 0.842 / 0.838 |
| Radeon AI PRO R9700 | Llama-3.1-8B-Instruct | dense | BF16 | 1.63× | 1.83× | 0.842 / 0.847 |
| Radeon PRO W7900 | Llama-3.1-8B-Instruct | dense | BF16 | 1.61× | 2.83× | 0.844 / 0.841 |
| Radeon AI PRO R9700 | Qwen3.5-35B-A3B | MoE, 3B active | int4 | 1.50× | 1.56× | 0.845 / 0.842 |
| Radeon PRO W7900 | Qwen3.5-35B-A3B | MoE, 3B active | int4 | 1.36× | 1.27× | 0.835 / 0.847 |
| Radeon AI PRO R9600D | Qwen3.5-9B | dense | BF16 | 1.36× | 1.54× | 0.827 / 0.831 |
| Radeon AI PRO R9700 | Qwen3-14B-FP8 | dense | FP8 | 1.12× | 1.03× | 0.932 / 0.932 |

Table 2: A/B-confirmed results, one GPU each. Throughput is output tokens per second at concurrency 15 with random prompts, 512/128 tokens; single-user throughput is also measured in output tokens per second, at concurrency 1. GSM8K is strict-match accuracy on all 1,319 questions (400 on Ryzen AI Max); no question-by-question comparison (McNemar's test) shows a significant change.

Across the twelve sessions, throughput with 15 requests in flight improved by 1.12× to 2.73×, with a median of 1.63×, and the speed a single user sees improved by 1.03× to 4.22×. Accuracy did not move: no question-by-question comparison found a significant difference between the stock and final configurations.

Speculative decoding powers much of this, and Hyperloom put it to work on every model family in the study. A language model normally produces one token per step, and each step reads all of its weights from memory. With speculative decoding, a small, fast draft guesses several tokens ahead and the full model checks the whole guess in a single step, so every correct guess saves a step. Hyperloom found the right draft for each model: the multi-token prediction heads that Qwen3.5 ships with, an [EAGLE3 draft model](https://huggingface.co/RedHatAI/gpt-oss-20b-speculator.eagle3) for gpt-oss-20b, and [DFlash](https://huggingface.co/z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat) and PARD draft models for Llama-3.1-8B. Several sessions went further and wrote patches to vLLM that make the draft itself even lighter on these GPUs, for example by storing the draft's output layer in int4 or FP8.

This is also where single users benefit the most. With a single request, each new token requires reading the model's weights from memory, and speculative decoding turns each of those reads into several tokens. On the Ryzen AI Max, Qwen3.5-35B-A3B went from 31 to 73 tokens per second for a single user, the kind of difference you feel when the model is running on your own desk. On the MoE models, rewritten kernels made the other big difference, as the next two sections show.

### Following a Single Session

To make this concrete, here is one session from start to finish: Qwen3.5-35B-A3B-GPTQ-Int4 on a Ryzen AI Max+ 395, served by vLLM 0.34 with int4 weights, 512 tokens in and 128 out, and 15 requests in flight (Table 3).

| Stage | Change applied | Throughput (tok/s) | This stage (percentage points) | Cumulative |
| --- | --- | --- | --- | --- |
| Baseline | Stock vLLM 0.34 launch | 111.1 | N/A | N/A |
| Framework optimization | MTP speculative decoding with two draft tokens; a source patch that quantizes the draft's LM head to int4 | 190.2 | +71.2 | +71.2% |
| Kernel optimization | KernelForge rewrites of the int4 fused-MoE Triton kernel and the fused GDN decode kernel | 275.4 | +76.7 | +147.9% |
| ↻ Second cycle opens | | | | |
| Framework optimization (2nd cycle) | Source patches to the MTP draft (an int4 path for its MoE layers) and to the Qwen GDN linear-attention layer | 288.2 | +11.5 | +159.4% |
| Kernel optimization (2nd cycle) | Rewrites of the fused-MoE dispatch and the W4A16 skinny GEMM | 304.5 | +14.7 | +174.1% |
| Validated end to end (A/B) | Everything above, re-measured against stock in three interleaved rounds | 111.4 → 304.4 | | +173% (2.73×) |

Table 3: One session, stage by stage, as Hyperloom measured it; the last row is the A/B.

The kernel stages carried about half of the gain. In Hyperloom's own measurements, the two kernel stages added 91 of the 174 percentage points, and the separate A/B agrees: with the rewritten fused-MoE and W4A16 kernels swapped back for vLLM's originals and everything else left in place, the configuration runs at 195.7 tokens per second, and the rewritten kernels take it to 304.6, a gain of 55.6% on their own. It is also worth noticing that the session did not stop after its first pass. When the first sweep finished with budget to spare and headroom left, Hyperloom went around the loop a second time, patched the draft model and rewrote two more kernels, and gained another 26 percentage points.

### Kernel Contribution

Four sessions kept kernels that KernelForge rewrote for RDNA. To measure what those kernels add by themselves, the A/B compared each final configuration with the same configuration after swapping the rewritten kernel files back for vLLM's originals, keeping every flag, environment setting and framework patch in place (Table 4).

| GPU | Model | Kernels kept | Without kernels → final (c=15, tok/s) | Kernels' gain (c=15) | Kernels' gain (single user) |
| --- | --- | --- | --- | --- | --- |
| Ryzen AI Max+ 395 | Qwen3.5-35B-A3B int4 | Int4 fused-MoE (GPTQ), fused-MoE dispatch, W4A16 skinny GEMM | 195.7 → 304.6 | **+55.6%** | +76.8% |
| Radeon AI PRO R9600D | gpt-oss-20b | RDNA fused decode MoE, MXFP4 matmul | 380.1 → 577.8 | **+52.0%** | +184% |
| Radeon AI PRO R9600D | Qwen3.5-35B-A3B int4 | Int4 fused-MoE | 361.0 → 508.2 | **+40.8%** | +34.7% |

Table 4: Kernel contribution, median of three interleaved rounds. On the Ryzen AI Max run, a fused GDN decode kernel stays in both arms because a framework patch depends on it; in the session it was worth about 1%.

The gains come from the quantized MoE path, where shaping kernels around the architecture pays off the most. A mixture-of-experts model routes each token through a few of its many "expert" sub-networks, and when those experts are stored in a compact 4-bit format, the kernels that unpack and multiply them do much of the work. On the two R9600D workloads that kept rewritten kernels, those kernels added more than all of the framework changes put together: the framework changes alone took gpt-oss-20b from 320 to 380 tokens per second and Qwen3.5-35B-A3B from 311 to 361. On gpt-oss-20b, a rewritten MXFP4 matrix multiplication and a new fused decode kernel for the MoE layers nearly tripled single-user speed, from 36 to 103 tokens per second. On the Ryzen AI Max, the rewritten kernels raised throughput by about 1.56×, within the session's 2.73× gain over stock. The dense Qwen3.5-9B model is a useful contrast: the one kernel Hyperloom kept for it on the Ryzen AI Max, a fused gated delta-rule update, added only about 1%.

### What to Keep in Mind

Each session optimized for one operating point, 15 requests in flight, and its choices are tuned for that point. Other operating points have their own settings: on four workloads (Llama-3.1-8B on the R9700 and W7900, and Qwen3.5-9B on the R9700 and R9600D) the stock launch reaches a higher maximum throughput at 64 requests, since speculative decoding and the request limits the sessions chose are tuned for moderate load, and a session aimed at high load would choose differently.

## Reproduce It

You can run the same kind of session on your own Radeon GPU with Hyperloom at commit [`6ed4c302`](https://github.com/AMD-AGI/Hyperloom/commit/6ed4c30268026146b0bb6776673c707d612fb20e), the version used in this post:

```bash
python3 -m hyperloom optimize --model /models/Qwen3.5-9B --framework vllm --gpu-type r9700 \
  --reference-script ref.sh --tp 1 --conc 15 --isl 512 --osl 128 --precision bf16 \
  --max-model-len 4096 --max-hours 20
```

Save the following RDNA launch script as `ref.sh`:

```bash
export VLLM_ROCM_USE_AITER=1
export VLLM_ROCM_USE_AITER_RMSNORM=0
export FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE
vllm serve /models/Qwen3.5-9B --trust-remote-code --attention-backend ROCM_AITER_UNIFIED_ATTN
```

## Summary

In this blog you saw what it took to bring Hyperloom to Radeon GPUs and Ryzen AI Max: identifying the GPU from the machine itself, running vLLM on all four GPUs, teaching both kernel optimization tools about the RDNA architectures, and giving TraceLens a working roofline on RDNA. You also saw what Hyperloom found when we left it alone on those GPUs: across twelve workloads, a median 1.63× gain in throughput and even larger gains in single-user speed, each confirmed by an independent measurement with accuracy unchanged.

We will keep extending Hyperloom across AMD GPUs, from Instinct™ to Radeon™ and Ryzen™ AI Max, to more serving frameworks, more GPUs and more models, and we will write about that work as it lands. If you run into issues or would like to collaborate, we would love to hear from you.

## Additional Resources

- Hyperloom: [AMD-AGI/Hyperloom](https://github.com/AMD-AGI/Hyperloom)
- GEAK: [AMD-AGI/GEAK](https://github.com/AMD-AGI/GEAK)
- TraceLens: [AMD-AGI/TraceLens](https://github.com/AMD-AGI/TraceLens)
- [Hyperloom documentation on ROCm Docs](https://rocm.docs.amd.com/projects/hyperloom/en/latest/index.html)
- Our previous Hyperloom post: [Hyperloom: A Multi-Agent Harness for Autonomous Inference Optimization on AMD GPUs](https://rocm.blogs.amd.com/software-tools-optimization/hyperloom-optimization/README.html)

## System Configuration

All results: vLLM 0.34.0 (`vllm/vllm-openai-rocm:v0.34.0-rocm100@sha256:3cb773d23f063afa86291ef75773cdd486154ddea94c213300f4ed7cc42b7af1`), PyTorch 2.13.0 with ROCm 10.0, Triton 3.8.0; Hyperloom `6ed4c30268026146b0bb6776673c707d612fb20e`; one GPU per workload. Testing by AMD in November 2026.

| GPUs | Host | CPU | System memory | OS and kernel |
| --- | --- | --- | --- | --- |
| Radeon AI PRO R9700 (Qwen3.5-35B-A3B, Qwen3.5-9B, Llama-3.1-8B) | Desktop workstations | AMD Ryzen 9 9950X | 94–125 GiB | Ubuntu 24.04, Linux 6.17–7.0 |
| Radeon AI PRO R9700 (Qwen3-14B-FP8) | Desktop workstation | AMD Ryzen 9 3950X | 126 GiB | Ubuntu 24.04, Linux 6.17 |
| Radeon AI PRO R9600D (Qwen3.5-35B-A3B, gpt-oss-20b) | Server | AMD EPYC 9755 | 1.5 TiB | Ubuntu 24.04, Linux 7.0 |
| Radeon AI PRO R9600D (Qwen3.5-9B), Radeon PRO W7900 (Qwen3.5-35B-A3B) | Workstation | AMD Ryzen Threadripper PRO 3975WX | 126 GiB | Ubuntu 24.04, Linux 6.8 |
| Radeon PRO W7900 (Qwen3.5-9B, Llama-3.1-8B) | Desktop workstation | AMD Ryzen 7 7700 | 63 GiB | Ubuntu 22.04, Linux 6.8 |
| Ryzen AI Max+ 395, Radeon 8060S (Qwen3.5-9B) | GMKtec EVO-X2 mini PC | AMD Ryzen AI Max+ 395 | 128 GB unified, 64 GiB as VRAM | Ubuntu 24.04, Linux 7.0 |
| Ryzen AI Max+ 395, Radeon 8060S (Qwen3.5-35B-A3B) | Minisforum MS-S1 MAX | AMD Ryzen AI Max+ 395 | 128 GB unified, 2 GiB VRAM plus GTT | Ubuntu 24.04, Linux 6.17 |

Model checkpoints and revisions: Qwen/Qwen3.5-9B `c2022362`, Qwen/Qwen3.5-35B-A3B-GPTQ-Int4 `3af5ca29`, Qwen/Qwen3-14B-FP8 `9a283b4a`, openai/gpt-oss-20b `6cee5e81`, meta-llama/Llama-3.1-8B-Instruct `0e9e39f2`. Performance may vary based on hardware configuration, software versions, and optimizations.

## Disclaimers

The information presented in this document is for informational purposes only and may contain technical inaccuracies, omissions, and typographical errors. The information contained herein is subject to change and may be rendered inaccurate for many reasons, including but not limited to product and roadmap changes, component and motherboard version changes, new model and/or product releases, product differences between differing manufacturers, software changes, BIOS flashes, firmware upgrades, or the like. Any computer system has risks of security vulnerabilities that cannot be completely prevented or mitigated. AMD assumes no obligation to update or otherwise correct or revise this information. However, AMD reserves the right to revise this information and to make changes from time to time to the content hereof without obligation of AMD to notify any person of such revisions or changes. THIS INFORMATION IS PROVIDED "AS IS." AMD MAKES NO REPRESENTATIONS OR WARRANTIES WITH RESPECT TO THE CONTENTS HEREOF AND ASSUMES NO RESPONSIBILITY FOR ANY INACCURACIES, ERRORS, OR OMISSIONS THAT MAY APPEAR IN THIS INFORMATION. AMD SPECIFICALLY DISCLAIMS ANY IMPLIED WARRANTIES OF NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR ANY PARTICULAR PURPOSE. IN NO EVENT WILL AMD BE LIABLE TO ANY PERSON FOR ANY RELIANCE, DIRECT, INDIRECT, SPECIAL, OR OTHER CONSEQUENTIAL DAMAGES ARISING FROM THE USE OF ANY INFORMATION CONTAINED HEREIN, EVEN IF AMD IS EXPRESSLY ADVISED OF THE POSSIBILITY OF SUCH DAMAGES. AMD, the AMD Arrow logo, Radeon, Ryzen, Threadripper, EPYC, RDNA, ROCm, Instinct, and combinations thereof are trademarks of Advanced Micro Devices, Inc. Other product names used in this publication are for identification purposes only and may be trademarks of their respective companies. © 2026 Advanced Micro Devices, Inc. All rights reserved.

Third-party content is licensed to you directly by the third party that owns the content and is not licensed to you by AMD. ALL LINKED THIRD-PARTY CONTENT IS PROVIDED "AS IS" WITHOUT A WARRANTY OF ANY KIND. USE OF SUCH THIRD-PARTY CONTENT IS DONE AT YOUR SOLE DISCRETION AND UNDER NO CIRCUMSTANCES WILL AMD BE LIABLE TO YOU FOR ANY THIRD-PARTY CONTENT. YOU ASSUME ALL RISK AND ARE SOLELY RESPONSIBLE FOR ANY DAMAGES THAT MAY ARISE FROM YOUR USE OF THIRD-PARTY CONTENT.
