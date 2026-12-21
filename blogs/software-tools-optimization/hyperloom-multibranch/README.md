---
blogpost: true
blog_title: "Hyperloom Multi-Branch: Parallel Search for Autonomous Inference Optimization on AMD Instinct™ GPUs"
date: "21 Dec 2026"
author: "Xiaofei Zheng, Yihan Wang, Siliang Chen, Zheng Gong, Qiang Han, Jiawei Chen, Huasha Zhao, Chaojun Hou, Zhenyu Gu"
thumbnail: 'hyperloom-multibranch-cover.png'
tags: "Serving, System-Tuning, AI/ML, Optimization"
category: "Software tools & optimizations"
target_audience: "ML performance and inference engineers who tune LLM serving on AMD Instinct GPUs, and teams building or evaluating autonomous optimization agents."
key_value_propositions: "Hyperloom Multi-Branch searches many verified optimization paths at once on AMD Instinct™ GPUs and keeps the gains that still hold when measured together. In one run with a 12-hour budget it raised Qwen3-14B-FP8 output throughput per GPU by 65% over the default SGLang launch, for under USD 100 of LLM usage."
language: English
myst:
    html_meta:
        "author": "Xiaofei Zheng, Yihan Wang, Siliang Chen, Zheng Gong, Qiang Han, Jiawei Chen, Huasha Zhao, Chaojun Hou, Zhenyu Gu"
        "description lang=en": "Hyperloom Multi-Branch searches many inference optimizations in parallel on AMD Instinct GPUs and keeps the gains that hold when measured together."
        "keywords": "Hyperloom, Multi-Branch, ROCm, AMD Instinct, inference optimization, multi-agent system, parallel search, SGLang"
        "vertical": "AI, Developers, Systems"
        "amd_category": "Developer Resources"
        "amd_asset_type": "Blog"
        "amd_technical_blog_type": "Tools, Features, and Optimizations"
        "amd_blog_hardware_platforms": "Instinct GPUs"
        "amd_blog_development_tools": "ROCm Software, Open-Source Tools"
        "amd_blog_applications": "AI Inference"
        "amd_blog_topic_categories": "AI & Intelligent Systems"
        "amd_blog_authors": "Xiaofei Zheng, Yihan Wang, Siliang Chen, Zheng Gong, Qiang Han, Jiawei Chen, Huasha Zhao, Chaojun Hou, Zhenyu Gu"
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

# Hyperloom Multi-Branch: Parallel Search for Autonomous Inference Optimization on AMD Instinct™ GPUs

[Hyperloom Multi-Branch](https://github.com/AMD-AGI/Hyperloom) lets an autonomous optimizer pursue many inference optimizations at once on AMD Instinct™ GPUs and keeps the changes that still hold when they are measured together. In a session tested by AMD, with a 12-hour budget, it raised the output throughput per GPU of Qwen3-14B-FP8 on an eight-GPU AMD Instinct™ MI355X node by 65% over a default SGLang launch. Each merged step was remeasured on top of the steps before it, and the final recipe passed an accuracy check.

Our earlier [Hyperloom blog](https://rocm.blogs.amd.com/software-tools-optimization/hyperloom-optimization/README.html) introduced the closed optimization loop, its agent roles, and the Recipe KB. In this blog, you will learn why several parallel branches find more than a single chain of changes, how Multi-Branch runs those branches on the CPU and the GPUs, and how to read one complete run, so you can try it on your own workload.

## Takeaways

- **65% more output throughput in one run with a 12-hour budget.** In AMD testing on Qwen3-14B-FP8, the selected recipe measured 65% above the default SGLang launch and kept its accuracy.
- **Gains are measured together.** A change joins the integration branch after it is remeasured on top of the changes merged before it, and the final phase measures the leading candidates again from a cold start.
- **Bring your own optimizer.** A pluggable autonomous optimizer can drive a branch through `--autonomous-agent` and is held to the same measurement rules as the built-in agents.
- **Low search cost.** The run used 45.5 GPU-hours of measurement and under USD 100 of LLM usage.
- **Results reach upstream projects.** Optimizations found by Hyperloom sessions have been merged into SGLang and AITER.

## Why Parallel Branches Find More

```{figure} images/hyperloom-concept.png
:alt: Two search shapes side by side. On the left, a single chain in which each kept change becomes the parent of the next test. On the right, several branches grow from the starting recipe and from later integration points, and an integration branch collects the changes that still help when measured together.

Figure 1: A single chain keeps one line of changes. Multi-Branch keeps several branches and merges what still helps into one integration branch.
```

A single optimization chain is simple. It tests a change, keeps it if it helps, and builds the next test on top of it. Multi-Branch replaces that chain with several branches and one integration branch, as Figure 1 shows, so the search follows many verified paths instead of one lucky one. Four observations explain why the tree finds more than the chain. Each can be checked against the run described later in this post.

**A single chain inherits its first choices.** Each change a chain keeps becomes the parent of the tests that follow it, so an early choice of backend, kernel, or patch shapes the rest of the search, even when another path would have led further. Keeping several lines alive at once is the idea behind beam search, and deciding how much effort goes to proven directions versus untried ones is the exploration and exploitation trade-off. The scheduler makes this trade-off as the run goes. It gives tests to branches that are still rising, stops branches that fall behind, and opens new branches from the integration head. In the run, 37 branches opened and the scheduler stopped 23 of them as they fell behind. Six branches supplied the eight merged changes, including Branch F, which opened from a later integration head and supplied the last merged step, +5.65%. The recipe that the final phase selected came from a seventh branch, which added one more change on top of them. One branch's first commit was merged about two and a half hours after that branch had stopped, so useful work outlived the line that produced it.

**Gains do not simply add up.** A change that helps one parent can be flat or harmful on another, because two changes may touch the same kernel, the same memory budget, or the same source file. The reliable way to know is to measure the combination. In the run, 33 changes passed the test on their own branch, and each was then tried on the integration branch. Counting retries, the 33 commits produced 58 merge attempts. Eight merged. Fifteen combination tests measured between −6.89% and +1.00%, none above the decision bar. In 23 other attempts, the changes could not be combined, mostly because both sides replaced the same GEMM tuning table. In 11 attempts, the change had already been merged. One attempt was superseded when another candidate merged first in the same round.

**The top pick from many noisy measurements looks better than it is.** Measurements carry some noise. When many candidates are tested and the highest result is kept, the winner is often a candidate whose noise happened to be favorable, so a second measurement tends to come in lower. Decision analysis calls this the [optimizer's curse](https://doi.org/10.1287/mnsc.1050.0451). Multi-Branch is designed around it. A gain must exceed twice the measured spread between sandboxes, a positive result is confirmed on another sandbox, and the final phase measures the leading candidates again from a cold start. In the run, the recorded gains of the integration branch compounded to 67.05%, and the final phase measured the same recipe at 64.5% above the starting point.

**Time to a result has two levers.** The time to reach a target is the number of tests the search needs divided by the rate at which tests run. Better proposals reduce the first number. Keeping the GPUs busy while agents read profiles, write patches, and build images raises the second. A single chain keeps few tests in flight, because each test builds on the verdict of the one before. With M branches, each allowed K tests in flight, up to M × K tests can wait for a GPU while agents work. The run allowed up to 10 open branches, each with up to two tests in flight, on eight measurement slots. [Little's law](https://doi.org/10.1287/opre.9.3.383) ties the rate to the hardware. The average number of tests running equals the start rate multiplied by the average test duration. In the run, the integration branch reached 30% after 43 started tests, 49% after 67, and 50% after 95. Until the last merge, about 31 tests started per hour, and with tests of about nine minutes, about five of the eight GPUs were running a test at any moment. After the last merge, the rate fell to about 10 tests per hour.

## How Multi-Branch Works

```{figure} images/hyperloom-multibranch-architecture.png
:alt: Multi-Branch architecture. On the CPU host, agents work on branches and submit recipe changes to one benchmark queue. The queue sends each test to a fresh GPU sandbox and returns the result. Changes that pass are committed, the integration branch remeasures them on top of earlier merges, and the final phase remeasures the leading candidates before one recipe is selected.

Figure 2: Agents and scheduling run on the CPU host. Measurements run through one benchmark queue on the GPUs.
```

A Multi-Branch session has two sides, as Figure 2 shows. On the CPU host, agents propose and implement changes, and a scheduler decides which branches run. On the GPUs, one shared benchmark queue runs the measurements in the same way. The CPU side does not decide results, and the GPU side does not decide what to try. A session moves through four phases. The prelude measures the starting recipe and sets the noise bar from its repeated baseline, exploration runs the branches in parallel, the final phase remeasures the leading candidates, and the close archives what the session learned. The figures label these phases PRELUDE, EXPLORE, FINAL, and CLOSE.

### Agents and Branches on the CPU Host

A branch is one line of changes owned by one agent. The agent can be one of Hyperloom's built-in specialists or a pluggable autonomous optimizer. Each commit on a branch stores a declarative recipe with launch arguments and environment variables, source patches, kernel tuning tables, and the container image. Because the recipe, its measurements, and the branch history live outside the agent's conversation, an agent can restart without losing its branch.

The scheduler opens and stops branches within limits set by tensor parallelism and the remaining time. A new branch starts from the latest integration head, so it inherits the gains and fixes merged so far. Before an agent changes a recipe, it records what it intends to try, which keeps two branches from testing the same change on the same parent.

An autonomous optimizer runs its own plan and local experiments inside the resources granted to it. Its local benchmarks guide its next step, and a gain that an agent predicts or measures on its own does not decide a commit. Hyperloom keeps the GPU lease, the session deadline, the benchmark of record, the merge decision, and the final selection, and candidates that may reach the final recipe return through the benchmark queue.

### One Benchmark Queue on the GPUs

Tests go through one queue on the CPU host, which sends each test to a fresh GPU sandbox sized for the model's tensor parallelism. Confirmation and reproduction tests run first, then integration, baseline, and final-phase tests, then profiling and accuracy checks, and new explorations last. A per-branch limit keeps one branch from filling the queue, and decision tests do not count against that limit, so queued exploration does not hold back a confirmation.

Measurement works as a frozen referee. Agents write proposals and lessons, measurements come from the sandboxes, and verdicts come from the decision bar and the accuracy check, which no agent can change. The search can get smarter, but the score cannot get easier. Branches cannot change what is being measured. The workload shape, the evaluation task and its limit, the benchmark script, and the model's configuration and tokenizer files are fixed for the session. Their hash is recorded in each test's signed manifest, and a request whose test would change any of them is refused before it is queued. In the run described below, each of the 286 signed test attempts carried the same hash.

The workload in this post uses the [InferenceX](https://github.com/SemiAnalysisAI/InferenceX) benchmark client. For InferenceX workloads, the decision bar is twice the sandbox-to-sandbox spread of the starting recipe's repeated baseline, with a floor. A gain is accepted after a second sandbox confirms it, and a change must also pass an accuracy check on [GSM8K](https://arxiv.org/abs/2110.14168) before it is committed.

### The Integration Branch

The integration branch collects the commits that still help when they are combined. The integrator takes each new commit, applies it to the current integration head, and sends the combined recipe through the same benchmark queue. It tries first merge attempts before retries, and within each group it orders correctness fixes before performance candidates and then sorts by branch gain.

A proven correctness fix, called a foundation fix, can merge even when the target metric stays flat, provided the commit passes the accuracy check and the integration regression set and contains just the fix. Later merges cannot remove a patch that a foundation fix brought in, so correctness becomes part of the integration state. A commit can still be merged after its branch stops.

### Final Selection

The final phase is designed to remeasure the integration head and the strongest unmerged branch side by side, so a single integration test that fails to confirm a gain does not remove a candidate from consideration. Each candidate gets a sweep at the target concurrency, a cold-start reproduction, an accuracy check, and a regression check at neighboring concurrencies, and the phase selects one recipe. At the close, the session archives its search tree, costs, and lessons, so a later session can brief its agents with what has already been tried.

## Multi-Branch in Practice: Qwen3-14B-FP8 on AMD Instinct MI355X

```{figure} images/hyperloom-run-anatomy.png
:alt: Timeline of the Qwen3-14B-FP8 session, which took about 11 hours. Labeled lanes show the branches that contributed merges, opening and stopping in parallel, with test and commit markers. Dashed connectors show eight merges raising the integration head step by step. A band summarizes the other branches, and a bottom strip shows how busy the measurement GPUs were in each ten-minute window.

Figure 3: The whole run in one view. Branches open and stop in parallel, accepted commits raise the integration head step by step, and the bottom strip shows how busy the GPUs were.
```

The run optimized Qwen3-14B-FP8 serving with SGLang on one node with eight AMD Instinct MI355X GPUs, at tensor parallelism 1, concurrency 64, and 1,024 input and output tokens. It started from a default SGLang launch on MI355X, with no changes beyond the context-length cap and watchdog timeout that Hyperloom adds to each launch. The baseline was measured three times and averaged 4,558 output tokens per second per GPU. The Recipe KB was turned off, and the session had a 12-hour budget; it took 685 minutes from the prelude through the final phase.

**Test configuration.** Testing was conducted by AMD on 23 October 2026 on one eight-GPU node, a KVM virtual machine with eight AMD Instinct MI355X GPUs, 236 virtual CPUs on AMD EPYC™ 9575F processors, and about 2.7 TiB of system memory. The tests ran in a container from the `lmsysorg/sglang-rocm:v0.5.21-rocm720-mi35x-20261008` image, with Ubuntu 22.04.5 LTS, ROCm™ 7.2.0, PyTorch 2.9.1, and SGLang 0.5.21.dev20261008, on Linux kernel 6.8.0-107. Each measurement used 320 fixed-length synthetic prompts after 8 warm-up requests, and output throughput is output tokens per second per GPU. The specialists ran Anthropic Claude Sonnet 5.5. Results are based on specific test configurations and may vary.

Each lane in Figure 3 is one branch. Branches A, B, C, and E opened from the starting recipe in the first batch. D and F opened later from integration heads that had already moved. Branch E's first commit, made at minute 81, was merged at minute 275, about two and a half hours after the branch stopped. The branch that the final phase selected opened from the final integration head near hour 8 and replaced the AITER GEMM tuning table with a re-tuned one. That change measured +1.35% on its own branch but +0.05% when the integration branch remeasured it, so it was not merged, and the final phase kept both candidates in play.

### Search Efficiency

```{figure} images/hyperloom-lineage-comparison.png
:alt: Cumulative gain over the starting recipe against time. A step line shows the integration head rising through eight merges. Thinner lines show how far each contributing branch's own line of commits reached on its own.

Figure 4: No single branch got close to the integration head. Each branch shared the eight GPUs with the others, so a branch line is not the same as a single-chain session that has the node to itself.
```

Figure 4 shows why the integration branch matters. The four first-batch branches started from the same recipe. On its own, the strongest of them, Branch A, reached 22.98% above the start, and the other three stayed between 4.99% and 11.11%. Branch A's 22.98% comes from its two commits as measured on its own branch, +16.90% and then +5.20%; the integration branch remeasured the same two commits at +15.93% and +6.86%, the second on top of changes from branches B and C. The integration head combined their commits with the work of branches D and F, which started from the integration head at 53.85% and 58.12%, and reached 67.05%. Each branch line shows the value recorded for that branch's latest commit, the mean of its exploration test and its confirmation test, and the lines for D and F end where they merged.

The integration head reached 30.69% at minute 64.7 after 43 started tests and 49.06% at minute 105.1 after 67. It crossed 50% at minute 158.5 after 95. Measurement GPUs were busy 50.1% of the exploration time on average. Several early ten-minute windows ran close to full, and the load fell after the last merge at minute 383.8 of the 652-minute exploration phase, as the bottom strip of Figure 3 shows.

### Search Space

```{figure} images/hyperloom-search-funnel.png
:alt: Search funnel of the Qwen3-14B-FP8 run. 178 distinct changes from 190 exploration tests produced 33 commits, 8 accepted merges, and 1 recipe selected by the final phase. Source patches, launch flags, kernel tuning tables, and environment changes are broken out by tried, committed, and merged counts.

Figure 5: Most attempts did not survive. 178 distinct changes produced 33 commits and 8 accepted merges.
```

Figure 5 shows how the search narrowed. Across 190 exploration tests, the branches tried 178 distinct changes, counting a repeated change on the same parent once. 33 passed the decision bar and the accuracy check and were committed. Of the other exploration tests, 109 measured below the bar, 24 were withdrawn before they started, 13 failed, 7 failed the GSM8K check, and 4 led to repair branches. Source patches were the largest part of the search, with 86 changes, 22 commits, and five of the eight merges. The merges came from six branches:

- **Branch A** added two model-specific AITER GEMM tuning tables, for +15.93% at minute 44.8 and +6.86% at minute 105.1.
- **Branch B** enabled an FP8 KV cache, for +12.73% at minute 64.7. This changes KV-cache numerics, and the accuracy results below cover it.
- **Branch C** added a fused Triton QK-norm and RoPE kernel to the Qwen3 model code, for +6.73% at minute 87.2, and then a Triton kernel that fuses SiLU-and-mul with FP8 quantization in the MLP, for +3.22% at minute 158.5.
- **Branch D** fused RMSNorm with the FP8 quantization of the linear layer that follows it, for +1.42%.
- **Branch E** switched Qwen3 decode to AITER's fused QK-norm, RoPE, and KV-cache write, for +1.33%.
- **Branch F** switched to AITER unified attention with a vectorized KV-cache layout and a model-code patch, for +5.65% at minute 383.8.

### Result, Accuracy, and Cost

Each step was measured against the head before it, so the eight recorded gains compound to 67.05%, or 7,614.82 output tokens per second per GPU. The final phase measured again at concurrency 64. The integration head measured 7,496.94 and a later branch built on it measured 7,535.37, 64.5% and 65.3% above the starting recipe. The two differed by 0.5%, below the 1% decision bar, so the final choice between them was a tie-break. Both passed the GSM8K check. On cold reproduction, the integration head scored 0.944 strict match and the selected branch 0.942, against 0.942 for the starting recipe, and both stayed between 0.942 and 0.946 across the sweep. Both also passed the regression set, and neither lost more than 5% at concurrency 32 or 128. The run used 45.5 GPU-hours of measurement and under USD 100 of LLM usage, counted from the recorded token usage at the per-token rates in effect on the test date. LLM costs depend on provider pricing and may vary.

Five of the eight merged steps change SGLang source code, and the selected branch added a GEMM tuning table, so reproducing the final recipe takes those patches and tuning tables as well as the launch settings. Upstream SGLang includes merged pull requests that cover four of the five, such as the fused QK-norm, RoPE, and KV-cache write for the vectorized KV-cache layout ([sgl-project/sglang#48406](https://github.com/sgl-project/sglang/pull/48406)).

### Upstream Contributions

Optimizations found by Hyperloom sessions have been merged upstream. Each pull request carries its benchmark commands and accuracy results, so maintainers can reproduce the claim. Three examples, with the gains measured in the pull requests:

- Two AITER pull requests added tuned GEMM rows for Qwen3-14B-FP8 on MI355X to the table that SGLang uses, the same table Branch A tuned in the run above. The first filled shapes that had no tuned rows, and the second added split-K rows for decode. On the workload of this post, each raised SGLang output throughput by 8.8% in its own measurement, with GSM8K accuracy unchanged or slightly higher ([ROCm/aiter#6862](https://github.com/ROCm/aiter/pull/6862), [ROCm/aiter#6898](https://github.com/ROCm/aiter/pull/6898)).
- SGLang buckets decode paged-attention partitions by sequence length. On one MI355X GPU, Llama-3.1-8B-Instruct output throughput rose 45.9% at concurrency 256 ([sgl-project/sglang#47042](https://github.com/sgl-project/sglang/pull/47042)).
- SGLang added an opt-in AITER CK GEMM for block-FP8 linear layers on MI300X. On one MI300X GPU, Qwen3-14B-FP8 output throughput rose from 103 to 388 tokens per second at concurrency 4 ([sgl-project/sglang#41071](https://github.com/sgl-project/sglang/pull/41071)).

## Getting Started

Multi-Branch is installed with Hyperloom, and `hyperloom run` starts a session. A local run needs a host with AMD Instinct GPUs, the model, and an SGLang or vLLM ROCm image named by `HYPERLOOM_ACTIVE_IMAGE_REF` and `HYPERLOOM_ACTIVE_IMAGE_DIGEST`. It also needs the agent CLI that the specialists run (with credentials for its LLM), the InferenceX client staged by Hyperloom's install script, and a writable cross-session archive in `HYPERLOOM_RSI_ARCHIVE`. The example below uses the workload shape of the run in this post:

```bash
export HYPERLOOM_RSI_ARCHIVE=/mnt/shared/hyperloom/rsi-archive

hyperloom run \
  --model /models/Qwen3-14B-FP8 \
  --framework sglang \
  --gpu-type mi355x \
  --workload inferencex \
  --tp 1 \
  --conc 64 \
  --isl 1024 \
  --osl 1024 \
  --precision fp8 \
  --max-branches 10 \
  --max-hours 12
```

Use `--max-parallel-tests` and `--max-k-per-branch` to bound measurement concurrency, and `--max-gpu-hours` and `--max-llm-usd` to cap resources. To add a pluggable autonomous branch, pass `--autonomous-agent SOURCE`. The [Multi-Branch run guide](https://github.com/AMD-AGI/Hyperloom/blob/main/docs/how-to/run-multibranch.md) lists the options, the environment variables, and how to resume a stopped session.

## Summary

In this blog, you explored how Hyperloom Multi-Branch turns autonomous optimization from one greedy chain into several branches that share one benchmark queue, so the search follows many verified paths instead of one lucky one. You saw the four observations behind the design. A single chain inherits its first choices, gains do not simply add up, the top pick from many noisy measurements looks better than it is, and time to a result depends on both the number of tests and their rate.

You also followed one run on Qwen3-14B-FP8, in which six of 37 branches supplied eight merged steps and the final phase measured the selected recipe 65% above a default SGLang launch, with accuracy checked. The full run used 45.5 GPU-hours for measurement and incurred under USD 100 in LLM costs.

To try Multi-Branch on your own model, start with the [Multi-Branch run guide](https://github.com/AMD-AGI/Hyperloom/blob/main/docs/how-to/run-multibranch.md). To learn how the single-chain loop and its agents work, read the earlier [Hyperloom blog](https://rocm.blogs.amd.com/software-tools-optimization/hyperloom-optimization/README.html).

## Additional Resources

- [Hyperloom on GitHub](https://github.com/AMD-AGI/Hyperloom)
- [Hyperloom documentation](https://rocm.docs.amd.com/projects/hyperloom/en/latest/index.html)
- [Hyperloom: A Multi-Agent Harness for Autonomous Inference Optimization on AMD GPUs](https://rocm.blogs.amd.com/software-tools-optimization/hyperloom-optimization/README.html)
- [PrimusClaw: An Open-Source Managed Agent Runtime for AMD Instinct GPU Clusters](https://rocm.blogs.amd.com/software-tools-optimization/primusclaw/README.html)

## AI Usage Disclosure

The figures and the thumbnail image in this blog: Created by humans. Assisted by AI.

## Disclaimers

The information presented in this document is for informational purposes only and may contain technical inaccuracies, omissions, and typographical errors. The information contained herein is subject to change and may be rendered inaccurate for many reasons, including but not limited to product and roadmap changes, component and motherboard version changes, new model and/or product releases, product differences between differing manufacturers, software changes, BIOS flashes, firmware upgrades, or the like. Any computer system has risks of security vulnerabilities that cannot be completely prevented or mitigated. AMD assumes no obligation to update or otherwise correct or revise this information. However, AMD reserves the right to revise this information and to make changes from time to time to the content hereof without obligation of AMD to notify any person of such revisions or changes. THIS INFORMATION IS PROVIDED “AS IS.” AMD MAKES NO REPRESENTATIONS OR WARRANTIES WITH RESPECT TO THE CONTENTS HEREOF AND ASSUMES NO RESPONSIBILITY FOR ANY INACCURACIES, ERRORS, OR OMISSIONS THAT MAY APPEAR IN THIS INFORMATION. AMD SPECIFICALLY DISCLAIMS ANY IMPLIED WARRANTIES OF NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR ANY PARTICULAR PURPOSE. IN NO EVENT WILL AMD BE LIABLE TO ANY PERSON FOR ANY RELIANCE, DIRECT, INDIRECT, SPECIAL, OR OTHER CONSEQUENTIAL DAMAGES ARISING FROM THE USE OF ANY INFORMATION CONTAINED HEREIN, EVEN IF AMD IS EXPRESSLY ADVISED OF THE POSSIBILITY OF SUCH DAMAGES. AMD, the AMD Arrow logo, EPYC, Instinct, ROCm, and combinations thereof are trademarks of Advanced Micro Devices, Inc. GitHub is a trademark of GitHub, Inc. Anthropic and Claude are trademarks of Anthropic, PBC. Other product names used in this publication are for identification purposes only and may be trademarks of their respective companies. © 2026 Advanced Micro Devices, Inc. All rights reserved.

Third-party content is licensed to you directly by the third party that owns the content and is not licensed to you by AMD. ALL LINKED THIRD-PARTY CONTENT IS PROVIDED "AS IS" WITHOUT A WARRANTY OF ANY KIND. USE OF SUCH THIRD-PARTY CONTENT IS DONE AT YOUR SOLE DISCRETION AND UNDER NO CIRCUMSTANCES WILL AMD BE LIABLE TO YOU FOR ANY THIRD-PARTY CONTENT. YOU ASSUME ALL RISK AND ARE SOLELY RESPONSIBLE FOR ANY DAMAGES THAT MAY ARISE FROM YOUR USE OF THIRD-PARTY CONTENT.
