---
blogpost: true
blog_title: "Analyzing Speculative Draft Models with UltraQuant on AMD Instinct MI355X: MTP, DSpark, and DFlash2"
date: "10 Dec 2026"
author: "Preetesh Shah, Aditi Rana, Bowen Bao, Spandan Tiwari, Ashish Sirasao"
thumbnail: 'ultraquant-spec-decode-mi355x.jpg'
tags: "Performance, AI/ML, LLM, Serving"
category: "Software tools & optimizations"
target_audience: "General Public"
key_value_propositions: "Introduces speculative decoding draft heads performance with 4 bit quantized KV on AMD GPUs"
language: English
myst:
    html_meta:
        "author": "Preetesh Shah, Aditi Rana, Bowen Bao, Spandan Tiwari, Ashish Sirasao"
        "description lang=en": "Learn how a 4-bit UltraQuant KV cache speeds up MTP, DSpark, and DFlash2 at high concurrency on AMD Instinct MI355X, with accuracy within noise."
        "keywords": "GPUs, speculative decoding, KV cache quantization, UltraQuant, 4-bit KV cache, FP8 KV cache, multi-token prediction, MTP, DSpark, DFlash2, draft acceptance length, LLM inference, vLLM, ROCm, AMD Instinct, Qwen3.5-397B, Qwen3.8-27B"
        "vertical": "AI, Developers, Systems"
        "amd_category": "Developer Resources"
        "amd_asset_type": "Blog"
        "amd_technical_blog_type": "Tools, Features, and Optimizations"
        "amd_blog_hardware_platforms": "Instinct GPUs"
        "amd_blog_development_tools": "ROCm Software, Open-Source Tools"
        "amd_blog_applications": "AI Inference, Deploying AI at Scale"
        "amd_blog_topic_categories": "AI & Intelligent Systems"
        "amd_blog_authors": "Preetesh Shah, Aditi Rana, Bowen Bao, Spandan Tiwari, Ashish Sirasao"
---

<!--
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
-->

<!-- markdownlint-disable MD036 -->

# Analyzing Speculative Draft Models with UltraQuant on AMD Instinct MI355X: MTP, DSpark, and DFlash2

Speculative decoding and KV-cache quantization attack different costs. We ask whether a 4-bit UltraQuant KV cache can serve MTP, DSpark, and DFlash2 drafters on the same target as well as an FP8 cache does: at agentic concurrency, and without changing accuracy.

In this blog you will learn how a 4-bit UltraQuant KV cache compares with an FP8 cache for three speculative decoding methods on Qwen3.8-27B, where the 4-bit cache is faster, and whether its accuracy changes.

Long-context agent workloads are bound by the KV cache. Each request carries a large prefix, many requests run at once, and every decode step reads the cached keys and values of the whole context. A smaller cache holds more requests and moves fewer bytes per step. Speculative decoding then changes how many target steps are needed: a lightweight drafter proposes several tokens, and the target verifies them together.

The two techniques meet at verification. A target that stores its cache in 4 bits needs a verify path that can score several draft tokens against that cache without reading it once per token. This post measures that combination on AMD Instinct GPUs.

The goal of this study is narrow and practical. We keep the target model, the drafter, and the workload fixed, and change only the KV cache:

- **FP8 KV:** the target stores its cache in fp8 and attends with `ROCM_AITER_FA`.
- **UltraQuant (UQ) 4-bit KV:** the target stores its cache in UltraQuant's 4-bit format and attends with the UltraQuant FlyDSL kernels, including an improved verify decode.

We do this for three speculative methods on the same Qwen3.8-27B target:

- **Multi-Token Prediction (MTP)**, using the prediction module built into the target checkpoint.
- **DSpark**, a block drafter with a lightweight sequential head and confidence estimates.
- **DFlash2**, a parallel block drafter with local dynamic convolution and a low-rank path selector.

Each method was benchmarked on its own pull request branch, so this report compares FP8 with UQ inside each method. It does not rank the three methods against each other (see the methodology and the notes at the end).

**The main results are:**

- **High concurrency (C=32 and C=40):** UQ is faster for all three methods. MTP is 26.6% and 46.5% faster, DSpark is 15.5% and 56.8% faster, and DFlash2 is 5.9% and 19.7% faster.
- **Low concurrency (C=8 to C=24):** No meaningful difference. DSpark is within 0.7% of FP8 at every lane. DFlash2 is 2.2% lower at C=8, 0.8% lower at C=16, and 1.1% higher at C=24. For MTP, the packed-verify arm is 1.5% to 2.4% lower at C=8 to C=24, which is within run-to-run noise with one run per cell.
- **MTP packed verify:** Scoring one verify token per launch leaves UQ 15% to 19% behind FP8 at C=8 to C=24, and roughly level with FP8 at C=32. The packed verify is 9% to 23% faster than that arm at every lane, and 23% faster at C=32.
- **KV capacity:** The UQ arms hold 6.1 to 6.3 million KV tokens against 3.8 to 3.9 million for FP8, and no MTP cell records a preemption. The MTP differences therefore come from cache and kernel cost.
- **Accuracy:** Unchanged within noise. On 27B, UQ minus FP8 is −0.67 to +0.51 GPQA points and −0.35 to +0.18 GSM8K points, averaged over three seeds.

## What UltraQuant Is

UltraQuant is a 4-bit KV-cache format. Keys and values are stored as FP4 (E2M1) codes with UE8M0 per-group scales, and keys are Hadamard-rotated before quantization. Before accounting for scales, UltraQuant uses half as many bits per cached element as an FP8 cache. The format is described in [*UltraQuant: 4-bit KV Caching for Context-Heavy Agents*](https://arxiv.org/pdf/2606.20474).

On AMD Instinct, the target's decode runs on a FlyDSL kernel for head size 256. Qwen3.8-27B is query group 6 at that head size, and UltraQuant uses 64-token kernel blocks.

## Why Speculative Decoding Needs a Packed Verify

A speculative step verifies k+1 tokens at once. If the verify were handled as k+1 separate decodes, every token would re-read the same cache. The UQ path avoids that: query widths 2 to 8 take one four-wave FlyDSL kernel pass, and a single read of each KV tile scores the whole verify. MTP at k=5 has a verify width of 6. DSpark and DFlash2 at k=7 have width 8, the largest the kernel scores in one pass. Figure 1 shows the difference.

<img src="images/fig0_packed_verify.png" alt="How one verify step reads the 4-bit KV cache: one launch per verify token vs. packed verify" width="100%" />

*Figure 1. One launch per verify token reads the 4-bit KV cache once for each token. Packed verify scores the whole verify with one launch and one read of each KV tile.*

The verify batch also must stay on the decode path. On current vLLM main the TurboQuant metadata builder classifies a k-token verify as a prefill, so it would never reach the UltraQuant decode kernel. The MTP pull request opts UltraQuant back into spec-as-decode.

## What Changes Between the FP8 and UQ Arms

The UQ arms quantize the target cache. For MTP, the draft layer lives inside the target checkpoint and shares the target's KV cache, so the MTP UQ arm also quantizes the draft cache to `ultraquant_4bit`, and the MTP FP8 arm uses fp8. DSpark and DFlash2 have separate draft models with their own cache: their UQ arms keep the draft cache unquantized (bf16, `auto`), and their FP8 arms use fp8. Draft pages must also fit inside an UltraQuant target page, which is why the DSpark and DFlash2 UQ arms use their own draft attention backends.

| Method | Arm | Target attention | Target KV | Draft attention | Draft KV |
| --- | --- | --- | --- | --- | --- |
| MTP | FP8 | ROCM_AITER_FA | fp8 | target setting (not set separately) | target setting |
| MTP | UQ | ULTRAQUANT | ultraquant_4bit | target setting (not set separately) | target setting |
| DSpark | FP8 | ROCM_AITER_FA | fp8 | ROCM_AITER_FA_DSPARK | fp8 |
| DSpark | UQ | ULTRAQUANT_SPEC_COMPAT | ultraquant_4bit | ROCM_AITER_FA_DSPARK | auto (bf16) |
| DFlash2 | FP8 | ROCM_AITER_FA | fp8 | TRITON_ATTN | fp8 |
| DFlash2 | UQ | ULTRAQUANT_SPEC_COMPAT | ultraquant_4bit | TRITON_ATTN_UQ_DENSE | auto (bf16) |

## How the Three Drafters Differ

All three share the same verification principle. They generate proposals differently.

**MTP: the draft module already inside the target.** Multi-token prediction trains a model to predict several future tokens. In serving, a checkpoint with native MTP support acts as its own drafter, so no separate draft checkpoint is needed. The Qwen3.8-27B checkpoint carries an MTP module that is invoked autoregressively: each additional proposal adds a sequential draft step. We run it at k=5, so a verify step covers 6 tokens.

**DSpark: parallel backbone, sequential correction.** DSpark proposes a block with a parallel draft backbone, then corrects it with a low-rank sequential Markov head, so tokens late in the block know which tokens were chosen earlier in it. It also trains a confidence head that estimates conditional acceptance at each position; that head enables adaptive verification, which these runs do not use. We run DSpark from `RadixArk/Qwen3.8-27B-DSpark` at k=7 with probabilistic draft sampling.

In this stack the DSpark draft attends to a bounded span: a 4-token sink plus the most recent 2048 tokens, with the sink rounded up to whole KV pages. The draft KV therefore stays bounded at long context, while the target still verifies against the full context.

**DFlash2: keep the block parallel.** DFlash2 proposes a token block in one non-causal forward pass. DFlash2 keeps that parallel structure and adds two inexpensive mechanisms: grouped dynamic convolutions around the attention and MLP sublayers, and a low-rank candidate selector that scores adjacent transitions in parallel, followed by a lightweight sequential path walk. We run `z-lab/Qwen3.8-27B-DFlash2` at k=7, so a block is 8 positions.

| Method | Draft execution | Separate checkpoint | Main source of proposal quality | Runtime setting studied here |
| --- | --- | --- | --- | --- |
| MTP | Autoregressive | No | Native one-layer MTP module | k=5 (verify width 6) |
| DSpark | Parallel backbone plus sequential Markov head | Yes | Intra-block correction and confidence prediction | k=7 (verify width 8) |
| DFlash2 | Parallel backbone plus sequential path walk | Yes | Dynamic local convolution and path selection | k=7 (verify width 8) |

## Benchmark Methodology

Every server used one AMD Instinct gfx950 GPU to serve Qwen3.8-27B in language-model-only mode, with tensor parallelism set to one. The FP8 and UQ arms differ only in the KV cache and the attention backends that go with it.

| Component | Configuration |
| --- | --- |
| Target | Qwen3.8-27B, language-model-only serving |
| Hardware | 1x AMD Instinct gfx950 GPU per server, TP=1 |
| Maximum model length | 262,144 tokens (32,768 for the acceptance-pinning runs) |
| Maximum batched tokens | 8,192 |
| GPU memory utilization | 0.7 |
| Reasoning parser | qwen3 |
| Sampling (AgentX and accuracy) | Model-card setting: temperature 1.0, top_p 0.95, top_k 20, thinking on |
| AgentX concurrency | 8, 16, 24, 32, and 40 |
| Repetitions | One run per AgentX cell |

The checkpoints are:

| Artifact | Identity used for this study |
| --- | --- |
| Target & native MTP | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) |
| DSpark | [RadixArk/Qwen3.8-27B-DSpark](https://huggingface.co/RadixArk/Qwen3.8-27B-DSpark) |
| DFlash2 | [z-lab/Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) |

We used three workloads:

- **SPEED-Bench coding:** used only to measure each arm's acceptance length.
  - AgentX replays recorded agent sessions, but the published corpus contains no prompts or code. AIPerf replaces every request's content with deterministic synthetic coding and tool-use tokens. These keep the input length and prefix structure, but they are not natural text. A draft model's tokens are therefore accepted at a rate that doesn't reflect real use.
  - An acceptance length measured on the AgentX replay would be meaningless and would depend on the synthetic payload. The AgentX methodology handles this by taking a measured acceptance length from the coding category of SPEED-Bench and forcing it during the replay. The cells compare cache and kernel cost at equal acceptance. They do not measure draft quality or how real acceptance would differ between FP8 and UQ.
  - Acceptance depends on the KV cache format and attention path, so each arm gets its own measurement on its own stack. The number is used only as the pin for AgentX. We don't report it as a result.
- **AgentX:** a replay of agentic coding traces, 600 s per cell. This is the throughput workload.
  - We used a closed-loop AgentX replay of an agentic trace with long shared prefixes (prompts in the tens to hundreds of thousands of tokens), short outputs, and many turns per session. Recorded ordering, inter-turn delays, branch overlap, and prefix reuse are preserved. The workload is KV-heavy, with prefix caching on.
  - Concurrency counts live agent clients, since one client can fan out into several subagent requests. We run lanes C = 8, 16, 24, 32, 40 with seed 43 and 600 s per cell, for MTP, DSpark, and DFlash2.
  - Throughput is output tokens divided by duration, reported with median inter-token latency. Each method's and arm's acceptance length is passed as the SPEED-Bench coding pin. The server forces the accepted-draft count to match that mean.
- **GPQA Diamond and GSM8K:** accuracy.
  - GPQA Diamond has 198 graduate-level multiple-choice science questions, written by domain experts in biology, physics, and chemistry. It tests hard reasoning, where small numeric errors in attention could change answers.
  - GSM8K has 1,319 test questions: grade-school math problems with a single numeric answer. It tests multi-step arithmetic reasoning.
  - We ran each benchmark on seeds 7, 8, and 9, with model-card sampling at temperature 1.0 and thinking on. Sampling is noisy, so a single run can move by a point or more. We report the three seeds pooled by correct answers, with the per-seed numbers beside them.
  - These runs use real acceptance and no pin. They check whether the UQ 4-bit cache, on either verify path, changes answer quality compared with FP8 MTP.

The metrics used are mean output tokens/s over the cell, inter-token latency (ITL) p50, and the number of completed requests. Acceptance length is the number of accepted draft tokens per step plus one for the target bonus token. Throughput ratios are UQ divided by FP8 within the same method and concurrency.

## Throughput Results: Qwen3.8-27B

Before each AgentX run, we measured every arm's acceptance length on the SPEED-Bench coding set with real rejection sampling, and Table 1 lists the resulting pinned values for Qwen3.8-27B.

**Table 1: Qwen3.8-27B SPEED-Bench pinned acceptance**

| Method | KV | Pinned SPEED acceptance |
| --- | --- | --- |
| MTP (k=5) | FP8 | 3.3269 |
| MTP (k=5) | UltraQuant 4-bit, verify | 3.2651 |
| MTP (k=5) | UltraQuant 4-bit, one launch per verify token | 2.2058 |
| DSpark (k=7) | FP8 | 3.6383 |
| DSpark (k=7) | UltraQuant 4-bit verify | 3.6763 |
| DFlash2 (k=7) | FP8 | 3.8838 |
| DFlash2 (k=7) | UltraQuant 4-bit verify | 3.8788 |

Figure 2 shows mean output throughput by concurrency for each method, with FP8 and UltraQuant KV on the same axes. The pattern is the same across methods: the two caches track each other through C=24 and separate at C=32 and C=40. With one run per cell, gaps of a percent or two should be read as ties.

<img src="images/fig1_27b_throughput.png" alt="Figure 2: Qwen3.8-27B spec decode, output throughput by concurrency. FP8 KV vs UltraQuant 4-bit KV, TP=1, 600 s per cell." width="100%" />

*Figure 2. Each method has its own k, seed, and pinned acceptance, so compare the two lines within a panel, not panels against each other.*

**Table 2.1: MTP AgentX output throughput (tokens/s)**

| Method and KV cache | k | C=8 | C=16 | C=24 | C=32 | C=40 |
| --- | --- | --- | --- | --- | --- | --- |
| MTP, FP8 KV | 5 | 162.5 | 184.0 | 255.2 | 273.2 | 218.8 |
| MTP, UltraQuant KV (verify) | 5 | 160.1 (0.99x) | 179.6 (0.98x) | 250.5 (0.98x) | 345.8 (1.27x) | 320.5 (1.46x) |
| MTP, UQ, one launch per verify token | 5 | 134.8 (0.83x) | 155.6 (0.85x) | 208.0 (0.82x) | 280.7 (1.03x) | 294.8 (1.35x) |

**Table 2.2: DSpark AgentX output throughput (tokens/s)**

| Method and KV cache | k | C=8 | C=16 | C=24 | C=32 | C=40 |
| --- | --- | --- | --- | --- | --- | --- |
| DSpark, FP8 KV | 7 | 174.4 | 190.3 | 271.5 | 302.5 | 209.1 |
| DSpark, UltraQuant KV | 7 | 173.2 (0.99x) | 190.1 (1.00x) | 270.5 (1.00x) | 349.3 (1.15x) | 327.8 (1.57x) |

**Table 2.3: DFlash2 AgentX output throughput (tokens/s)**

| Method and KV cache | k | C=8 | C=16 | C=24 | C=32 | C=40 |
| --- | --- | --- | --- | --- | --- | --- |
| DFlash2, FP8 KV | 7 | 180.0 | 194.3 | 277.7 | 326.6 | 293.6 |
| DFlash2, UltraQuant KV | 7 | 176.0 (0.98x) | 192.7 (0.99x) | 280.7 (1.01x) | 345.9 (1.06x) | 351.3 (1.20x) |

### MTP (k=5, 27B)

- Packed verify (UQ) is within 2.5% of FP8 at C=8 to C=24 (−1.5%, −2.4%, −1.8%). It leads by 26.6% at C=32 and by 46.5% at C=40.
- One-launch UQ trails FP8 by 15–19% at C=8 to C=24, is about even at C=32 (+2.7%), and leads by 34.7% at C=40.
- Packed verify beats one-launch at every lane, by 9–23% (+18.8%, +15.4%, +20.4%, +23.2%, +8.7%).

### DSpark (k=7, 27B)

- UQ and FP8 are within 1% at C=8 to C=24 (−0.7%, −0.1%, −0.4%).
- UQ leads by 15.5% at C=32 (349.3 vs 302.5 tok/s) and by 56.8% at C=40 (327.8 vs 209.1 tok/s).
- Most of the C=40 lead comes from FP8 falling: FP8 drops 31% from C=32 to C=40, while UQ drops 6%. Holding FP8 at its C=32 value gives a C=40 lead of 8.4%.

### DFlash2 (k=7, 27B)

- UQ and FP8 are within 2.2% at C=8 to C=24 (−2.2%, −0.8%, +1.1%).
- UQ leads by 5.9% at C=32 (345.9 vs 326.6 tok/s) and by 19.6% at C=40 (351.3 vs 293.6 tok/s).

At C=40, UQ completes more turns than FP8 in the same 600 s window (DSpark 365 vs 244, MTP 358 vs 262, DFlash2 374 vs 336). Both arms serve identical turns with identical output lengths, so UQ's throughput gain comes from its faster decode speed. FP8 keeps pace with UQ at C=24 and C=32, but at C=40 it is 8–20% slower per token, and up to twice as slow in the periods with the most context in flight. Its p90 time to first token is also longer (10–30 s vs 6–8 s), and because each session waits for its previous turn, these delays compound. The cause is that FP8 reads about twice the KV bytes per token at high context. The same packed-verify path gives UQ its clearest high-concurrency advantage: at C=32 it delivers 27% more output throughput than FP8 on MTP and 15% more on DSpark, rising to 47% and 57% at C=40.

Figure 3 plots the same runs against median inter-token latency.

<img src="images/fig2_27b_throughput_vs_itl.png" alt="Figure 3: Qwen3.8-27B spec decode, output throughput vs inter-token latency (p50). TP=1, 600 s per cell." width="100%" />

*Figure 3. Output throughput against median inter-token latency (p50) by concurrency for Qwen3.8-27B. TP=1, 600 s per cell.*

**Table 3.1: MTP AgentX inter-token latency p50 (ms)**

| Method and KV cache | k | C=8 | C=16 | C=24 | C=32 | C=40 |
| --- | --- | --- | --- | --- | --- | --- |
| MTP, FP8 KV | 5 | 6.23 | 6.50 | 10.11 | 16.60 | 22.17 |
| MTP, UltraQuant KV | 5 | 6.39 (+2.6%) | 6.55 (+0.8%) | 10.27 (+1.6%) | 15.02 (-9.6%) | 26.67 (+20.3%) |
| MTP, UQ, one launch per verify token | 5 | 9.12 (+46.4%) | 9.64 (+48.3%) | 13.89 (+37.4%) | 18.91 (+13.9%) | 32.65 (+47.2%) |

**Table 3.2: DSpark AgentX inter-token latency p50 (ms)**

| Method and KV cache | k | C=8 | C=16 | C=24 | C=32 | C=40 |
| --- | --- | --- | --- | --- | --- | --- |
| DSpark, FP8 KV | 7 | 5.31 | 5.40 | 7.96 | 14.24 | 18.30 |
| DSpark, UltraQuant KV | 7 | 5.54 (+4.3%) | 5.63 (+4.3%) | 8.43 (+5.9%) | 14.29 (+0.4%) | 22.57 (+23.3%) |

**Table 3.3: DFlash2 AgentX inter-token latency p50 (ms)**

| Method and KV cache | k | C=8 | C=16 | C=24 | C=32 | C=40 |
| --- | --- | --- | --- | --- | --- | --- |
| DFlash2, FP8 KV | 7 | 4.92 | 5.08 | 6.93 | 13.18 | 19.11 |
| DFlash2, UltraQuant KV | 7 | 4.83 (−1.8%) | 5.00 (−1.6%) | 6.62 (−4.5%) | 11.11 (−15.7%) | 20.80 (+8.8%) |

For DFlash2, UQ's median ITL is 2–16% lower than FP8's from C=8 to C=32 and 8.8% higher at C=40. For DSpark and MTP, UQ's median ITL is within 10% of FP8's from C=8 to C=32 (MTP is 9.6% lower at C=32), but 20–23% higher at C=40.

## Practical Conclusions

- **The UQ advantage appears at the highest concurrencies.** At C=32 and C=40, UQ leads FP8 for every method. From C=8 to C=24 the arms are within about 2.5%, so don't expect a gain at low concurrency.
- **A 4-bit cache needs a verify path that reads it once per step.** The earlier one-launch-per-token path trails FP8 by 15–19% at C=8 to C=24. Packed verify is within 2.5% of FP8 at C=8 to C=24 and leads at C=32 and C=40.
- **Median ITL alone can mislead at the top lane.** At C=40, DSpark and DFlash2 UQ have a higher median ITL than FP8 but deliver more tokens per second and complete more requests.

## Accuracy Results: Qwen3.8-27B

Accuracy runs use real acceptance, model-card sampling, and three seeds (7, 8, and 9). For each benchmark, the mean is the average of the three per-seed accuracy scores. It equals the total number of correct answers divided by the total number of questions across the three runs.

**Table 4.1: MTP accuracy results**

| Method | Arm | GPQA Diamond 7 / 8 / 9 (%) | GPQA mean (%) | GSM8K 7 / 8 / 9 (%) | GSM8K mean (%) | GPQA correct | GSM8K correct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MTP (k=5) | UQ prod FlyDSL | 89.39 / 87.88 / 88.89 | 88.72 | 97.27 / 97.27 / 96.97 | 97.17 | 527 of 594 | 3,845 of 3,957 |
| MTP (k=5) | UQ MTP verify | 88.38 / 88.89 / 89.39 | 88.89 | 97.65 / 97.50 / 97.57 | 97.57 | 528 of 594 | 3,861 of 3,957 |
| MTP (k=5) | FP8 | 87.37 / 89.90 / 87.88 | 88.38 | 97.65 / 97.50 / 97.42 | 97.52 | 525 of 594 | 3,859 of 3,957 |

**Table 4.2: DSpark accuracy results**

| Method | Arm | GPQA Diamond 7 / 8 / 9 (%) | GPQA mean (%) | GSM8K 7 / 8 / 9 (%) | GSM8K mean (%) | GPQA correct | GSM8K correct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DSpark (k=7) | UQ | 88.38 / 88.38 / 87.88 | 88.22 | 97.73 / 97.42 / 97.19 | 97.45 | 524 of 594 | 3,856 of 3,957 |
| DSpark (k=7) | FP8 | 89.90 / 89.39 / 87.37 | 88.89 | 97.50 / 97.57 / 97.65 | 97.57 | 528 of 594 | 3,861 of 3,957 |

**Table 4.3: DFlash2 accuracy results**

| Method | Arm | GPQA Diamond 7/8/9 (%) | GPQA mean (%) | GSM8K 7/8/9 (%) | GSM8K mean (%) | GPQA correct | GSM8K correct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DFlash2 (k=7) | UQ | 88.38 / 90.40 / 88.38 | 89.05 | 97.65 / 97.73 / 97.57 | 97.65 | 529 of 594 | 3,864 of 3,957 |
| DFlash2 (k=7) | FP8 | 87.88 / 88.38 / 90.40 | 88.89 | 97.42 / 97.42 / 97.57 | 97.47 | 528 of 594 | 3,857 of 3,957 |

## Throughput Results: Qwen3.5-397B-A17B

Before each AgentX run, we measured every arm's acceptance length on the SPEED-Bench coding set with real rejection sampling, and Table 5 lists the resulting pinned values for Qwen3.5-397B-A17B.

**Table 5: Qwen3.5-397B-A17B SPEED-Bench pinned acceptance**

| Method | KV | Pinned SPEED acceptance |
| --- | --- | --- |
| MTP (k=5) | FP8 | 4.1564 |
| MTP (k=5) | UltraQuant 4-bit, verify | 4.0778 |
| MTP (k=5) | UltraQuant 4-bit, one launch per verify token | 3.7459 |

Figure 4 shows output throughput by concurrency for Qwen3.5-397B-A17B.

<img src="images/fig3_397b_throughput.png" alt="Figure 4: Qwen3.5-397B-A17B spec decode, output throughput by concurrency. FP8 KV vs UltraQuant 4-bit KV." width="100%" />

*Figure 4. Qwen3.5-397B-A17B spec decode, output throughput by concurrency, FP8 KV vs UltraQuant 4-bit KV.*

**Table 6: MTP AgentX output throughput (tokens/s)**

| Method and KV cache | k | C=8 | C=16 | C=24 | C=32 |
| --- | --- | --- | --- | --- | --- |
| MTP, FP8 KV | 5 | 191.4 | 232.9 | 285.6 | 554.3 |
| MTP, UltraQuant KV | 5 | 184.3 | 230.5 | 290.3 | 582.9 |
| MTP, UQ, one launch per verify token | 5 | 188.7 | 229.1 | 287.4 | 558.4 |

**Table 7: MTP AgentX inter-token latency p50 (ms)**

| Method and KV cache | k | C=8 | C=16 | C=24 | C=32 |
| --- | --- | --- | --- | --- | --- |
| MTP, FP8 KV | 5 | 4.21 | 4.59 | 4.67 | 9.26 |
| MTP, UltraQuant KV | 5 | 4.58 | 4.68 | 4.87 | 9.32 |
| MTP, UQ, one launch per verify token | 5 | 4.49 | 4.76 | 5.07 | 9.51 |

Figure 5 shows the same comparison against inter-token latency.

<img src="images/fig4_397b_throughput_vs_itl.png" alt="Figure 5: Qwen3.5-397B-A17B spec decode, output throughput vs inter-token latency (p50)." width="100%" />

*Figure 5. Qwen3.5-397B-A17B spec decode, output throughput against inter-token latency (p50).*

As seen, in C=8 to C=24: The three arms are within about 4% of each other. Packed verify is 3.7% below FP8 at C=8 and 1.6% above it at C=24, so there is no clear winner at these concurrencies. At C=32, packed verify is highest in Table 6 (582.9 tok/s, +5.2% over FP8's 554.3), and one-launch is 558.4 (+0.7%).

## Accuracy Results: Qwen3.5-397B-A17B

**Table 8: MTP accuracy results**

| Method | Arm | GPQA Diamond 7 / 8 / 9 (%) | GPQA mean (%) | GSM8K 7 / 8 / 9 (%) | GSM8K mean (%) | GPQA correct | GSM8K correct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MTP (k=5) | UQ prod FlyDSL | 85.86 / 89.39 / 89.39 | 88.22 | 97.27 / 97.27 / 97.42 | 97.32 | 524 of 594 | 3,851 of 3,957 |
| MTP (k=5) | UQ MTP verify | 89.39 / 87.37 / 85.35 | 87.37 | 97.19 / 97.57 / 97.42 | 97.40 | 519 of 594 | 3,854 of 3,957 |
| MTP (k=5) | FP8 | 87.37 / 88.38 / 83.84 | 86.53 | 97.80 / 97.73 / 97.50 | 97.68 | 514 of 594 | 3,865 of 3,957 |

Accuracy runs use real acceptance, model-card sampling, and three seeds (7, 8, and 9). For each benchmark, the mean is the average of the three per-seed accuracy scores. It equals the total number of correct answers divided by the total number of questions across the three runs. Across three seeds, the UltraQuant arms and FP8 are within noise on both benchmarks: GPQA differs by at most about 1.7 points and GSM8K by at most about 0.4 points, and the per-seed ranges overlap.

## ROCm Implementation Observations

- **Verify must stay a decode.** The UltraQuant metadata builder opts into spec-as-decode, so a pure verify batch is not classified as a prefill. Widths 2 to 8 then use one four-wave FlyDSL pass with one KV read per tile. A width outside 2 to 8, or an ineligible batch, falls back to one launch per verify token.
- **Draft pages must fit the target page.** In the UQ arms the draft block is 784 tokens against a 3,136-token manager block (a 3,211,264-byte draft page inside a 3,411,968-byte UQ page, from the DFlash2 server log). The DSpark FP8 draft page is 1,664 tokens. A draft page larger than the UQ page would pad every target page up to it.
- **Backends are split on purpose.** DSpark's draft runs `ROCM_AITER_FA_DSPARK`, which reads the bounded sink-plus-window span. With an fp8 draft cache it uses a Triton split-KV non-causal decode kernel on pure-decode steps, because the parent AITER path rejects a bf16 query against an fp8 cache. DFlash2 uses `TRITON_ATTN` (FP8) and `TRITON_ATTN_UQ_DENSE` (UQ) for the draft, and its UQ target uses `ULTRAQUANT_SPEC_COMPAT` with 64-token kernel blocks.
- **Rotate verify queries in a separate GPU operation.** The attention kernel used to apply the Walsh-Hadamard rotation to each query itself, and every KV partition repeated it, costing about 13% of verify time. Now a separate GPU op rotates each query once, before the attention kernel launches. This applies to multi-token verify only. Output is bit-identical, and at batch 6 and 98k context the verify kernel dropped from about 434 μs to 390 μs.
- **Layer configs need the worker config.** Building the KV layer configs under the worker's vLLM config lets a draft backend that sizes its pages from config see the UQ target page.

## Reproducibility

### Versions

- Checkpoint:
  - Qwen3.8-27B for the DSpark, MTP, and DFlash2 results.
  - Qwen3.5-397B-A17B-FP8 for the 397B runs.
- DSpark: vLLM PR #69606, commit `cff9332556`
- MTP (27B and 397B): PR #67327, commit `e2cd193052`
- DFlash2: PR #70677, commit `b07b62f2c4`
- Software: ROCm 7.2.3, PyTorch 2.12.0, AITER v0.1.29, FlyDSL 0.4.2

*Note: Readers should use the most recent commit on each PR.*

We ran everything in one container with fixed component versions: ROCm 7.2.3, PyTorch 2.12.0, AITER v0.1.29, and FlyDSL 0.4.2. The 27B runs use one Python venv, and the 397B runs use a second venv with FlyDSL 0.4.2. The vLLM trees are the PR heads listed under Versions, with the 397B runs on TP=4 across four GPUs.

### Run Options

- `SPEED_SEED`: seed for the pinned acceptance run (43 for the pinned runs)
- `PIN_UTIL`: GPU memory utilization for the pinned acceptance run (0.6)
- `TP`: 397B runs use TP=4; 27B uses TP=1
- `ARMS`: `fp8_mtp`, `uq_mtp_verify`, `uq_mtp_prod`
- `VLLM_ROOT`: vLLM tree for each arm (the PR heads under Versions)
- `CONCS_OVERRIDE`: concurrency levels (8 16 24 32 40)
- `SEED_OVERRIDE`: seed for the serving runs (43 for the pinned runs)
- `PORT`: server port

Before counting a packed-verify cell, check the server log for `UltraQuant verify decode is enabled.` Throughput is output tokens divided by benchmark duration from `benchmark.log`. Accuracy uses GPQA Diamond and GSM8K with model-card sampling and seeds 7, 8, and 9.

## Choosing a Configuration

For this checkpoint, hardware, and software version, the results suggest the following starting points:

- **Choose UQ when you run at high concurrency on long agentic contexts.**
  - UQ matched FP8 within 2.4% at C=8–24 (MTP packed verify, DSpark, DFlash2).
  - It led at C=32 (+6% to +27%) and C=40 (+20% to +57%) for all three methods.
- **Choose FP8 or UQ freely at low concurrency.**
  - Throughput ties at C=8 (within 2.2%), so the decision is about KV memory headroom, not speed.
- **Use the packed verify with MTP on UQ.**
  - Packed verify stays within 2.4% of FP8 at C=8–24 and leads by 27% at C=32 and 46% at C=40.

These are not universal rankings. A different target, draft checkpoint, context-length mix, or acceptance length can change the result. Measure the trade-off on your own workload.

## Summary

In this blog you explored how an FP8 KV cache compares with UltraQuant's 4-bit KV cache on Qwen3.8-27B under three speculative methods: MTP, DSpark, and DFlash2. On AgentX with a pinned acceptance length, the two caches tie from C=8 to C=24 (within 2.5%). UQ leads at C=32 (+6% to +27%) and C=40 (+20% to +57%) for every method. The enabling piece is a packed verify that scores up to eight draft tokens per read of the 4-bit cache, together with draft attention backends that size their pages to fit the UQ target page. Accuracy on GPQA Diamond and GSM8K is unchanged within noise.

On Qwen3.5-397B-A17B, UQ improved throughput at higher concurrency, and the accuracy differences between UQ and FP8 on GPQA Diamond and GSM8K were within noise.

The broader lesson is that KV-cache format and speculative method must be designed together. The cache format sets what verification costs, and the drafter sets how many tokens each verification buys.

Future work will extend this study in four directions. We plan to expand support to other model families beyond head size 256 and GQA 6/8/16. We will try adaptive draft length for DSpark using its unused confidence head. We will sweep verify widths and draft lengths, including widths beyond 8. We will also test drafter-free methods such as n-gram or suffix lookup, and EAGLE-style drafters.

## Additional Resources

- [UltraQuant: 4-bit KV Caching for Context-Heavy Agents](https://arxiv.org/pdf/2606.20474)
- [vLLM PR #67327: UltraQuant MTP verify decode](https://github.com/vllm-project/vllm/pull/67327)
- [vLLM PR #69606: Packed UltraQuant verify and windowed AITER draft for DSpark](https://github.com/vllm-project/vllm/pull/69606)
- [vLLM PR #70677: UltraQuant DFlash2 draft backends and packed verify](https://github.com/vllm-project/vllm/pull/70677)

## Acknowledgements

We thank our colleagues across the AMD Quark, kernel, quantization, and inference-serving teams, and the open-source vLLM communities, whose upstream work and technical discussions made this study possible.

## Disclaimers

Testing by AMD as of 12/03/2026 on MI355X GPUs.

Third-party content is licensed to you directly by the third party that owns the content and is not licensed to you by AMD. ALL LINKED THIRD-PARTY CONTENT IS PROVIDED "AS IS" WITHOUT A WARRANTY OF ANY KIND. USE OF SUCH THIRD-PARTY CONTENT IS DONE AT YOUR SOLE DISCRETION AND UNDER NO CIRCUMSTANCES WILL AMD BE LIABLE TO YOU FOR ANY THIRD-PARTY CONTENT. YOU ASSUME ALL RISK AND ARE SOLELY RESPONSIBLE FOR ANY DAMAGES THAT MAY ARISE FROM YOUR USE OF THIRD-PARTY CONTENT.

The information presented in this document is for informational purposes only and may contain technical inaccuracies, omissions, and typographical errors. The information contained herein is subject to change and may be rendered inaccurate for many reasons, including but not limited to product and roadmap changes, component and motherboard version changes, new model and/or product releases, product differences between differing manufacturers, software changes, BIOS flashes, firmware upgrades, or the like. Any computer system has risks of security vulnerabilities that cannot be completely prevented or mitigated. AMD assumes no obligation to update or otherwise correct or revise this information. However, AMD reserves the right to revise this information and to make changes from time to time to the content hereof without obligation of AMD to notify any person of such revisions or changes. THIS INFORMATION IS PROVIDED "AS IS." AMD MAKES NO REPRESENTATIONS OR WARRANTIES WITH RESPECT TO THE CONTENTS HEREOF AND ASSUMES NO RESPONSIBILITY FOR ANY INACCURACIES, ERRORS, OR OMISSIONS THAT MAY APPEAR IN THIS INFORMATION. AMD SPECIFICALLY DISCLAIMS ANY IMPLIED WARRANTIES OF NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR ANY PARTICULAR PURPOSE. IN NO EVENT WILL AMD BE LIABLE TO ANY PERSON FOR ANY RELIANCE, DIRECT, INDIRECT, SPECIAL, OR OTHER CONSEQUENTIAL DAMAGES ARISING FROM THE USE OF ANY INFORMATION CONTAINED HEREIN, EVEN IF AMD IS EXPRESSLY ADVISED OF THE POSSIBILITY OF SUCH DAMAGES. AMD, the AMD Arrow logo, AMD Instinct, ROCm, and combinations thereof are trademarks of Advanced Micro Devices, Inc. Other product names used in this publication are for identification purposes only and may be trademarks of their respective companies. vLLM is a trademark of vLLM Project. All other trademarks and product names referenced in this publication, including PyTorch, Qwen, TurboQuant, and AgentX, are the property of their respective owners. © 2026 Advanced Micro Devices, Inc. All rights reserved.
