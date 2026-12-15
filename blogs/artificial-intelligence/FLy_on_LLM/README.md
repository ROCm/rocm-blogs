---
blogpost: true
blog_title: "Pushing the Frontier Drafter Further with FLy — Training-Free Loose Verification Across Three Frontier MoE Deployments"
date: "15 Dec 2026"
author: "Yixing Xu, Guanchen Li, Xuanwu Yin, Dong Li, Emad Barsoum"
thumbnail: 'thumbnail_fly.png'
tags: "AI/ML"
category: "Applications & models"
target_audience: "ML/AI engineers deploying LLM inference with speculative decoding on AMD Instinct GPUs using vLLM or SGLang."
key_value_propositions: "Applying the training-free speculative decoding method FLy to large language models ranging from 750B to 2.8T parameters."
language: English
myst:
    html_meta:
        "author": "Yixing Xu, Guanchen Li, Xuanwu Yin, Dong Li, Emad Barsoum"
        "description lang=en": "Applying the training-free speculative decoding method FLy to large language models ranging from 750B to 2.8T parameters."
        "keywords": "Speculative decoding, DSpark, DFlash, FLy, GLM, KimiK3, vLLM, SGLang, ROCm, AMD Instinct MI355X, LLM inference, training-free"
        "vertical": "AI"
        "amd_category": "Developer Resources"
        "amd_asset_type": "Blog"
        "amd_technical_blog_type": "Applications and Models"
        "amd_blog_hardware_platforms": "Instinct GPUs"
        "amd_blog_development_tools": "ROCm Software"
        "amd_blog_applications": "AI Inference"
        "amd_blog_topic_categories": "AI & Intelligent Systems"
        "amd_blog_authors": "Yixing Xu, Guanchen Li, Xuanwu Yin, Dong Li, Emad Barsoum"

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

# Pushing the Frontier Drafter Further with FLy — Training-Free Loose Verification Across Three Frontier MoE Deployments

Our [earlier post](https://rocm.blogs.amd.com/artificial-intelligence/fly/README.html) introduced **FLy** ([Training-Free **L**oosel**y** Speculative Decoding](https://arxiv.org/abs/2511.22972), ICLR 2026),  which loosens the exact-match verification criterion in speculative decoding without any training. The evaluation there stopped at Llama-3.1-70B and 405B dense models, and the most common question we got afterwards was the practical one: *does this still hold on the state-of-the-art super large LLM models (usually mixture-of-experts models) people actually serve, at production concurrency?*

This blog answers that. We ran FLy on three deployments of two frontier MoE models on AMD Instinct™ MI355X GPUs — **GLM-5.3 with DFlash2**, **Kimi-K3 with DFlash**, and **Kimi-K3 with DSpark** — each against its own strong speculative-decoding baseline, across different datasets, draft depths and concurrency levels. FLy delivers up to **18% additional throughput on top of an already-optimized SPD baseline** — a gain that grows with draft depth on both GLM-5.3 + DFlash2 and Kimi-K3 + DSpark, that is positive in every one of the 46 (dataset, concurrency) cells we measured on Kimi-K3 + DFlash, and that still pays at the concurrency where the baseline drafter has stopped earning its keep.

The FLy method is already upstreamed to [vLLM](https://github.com/vllm-project/vllm/blob/main/docs/features/speculative_decoding/fly.md).

## What Is Speculative Decoding (SPD)?

Autoregressive decoding generates one token per forward pass, so latency is bounded by the number of sequential passes through a very large model. SPD breaks that bound: a lightweight **drafter** proposes several tokens ahead, and the large **target** model verifies them all in a single parallel pass. Every accepted draft token is a forward pass saved. The key metric is the **acceptance length τ** — the mean number of tokens committed per target pass. The higher the acceptance length (τ), the fewer target model calls are required per generated token, thereby reducing the average generation latency.

## FLy in Brief

Standard SPD accepts a draft token only if it is *exactly* the token the target would have produced. That rule discards continuations that are merely worded differently but semantically identical. FLy relaxes it with a two-tier test, using signals already present in the target's logits — no extra forward pass, no training:

- **Entropy-level gate** — if the target distribution at a position is near-deterministic (low entropy, e.g., the next digit of an arithmetic result), a mismatch is considered a real error and is rejected immediately. If the position is genuinely ambiguous (several plausible continuations), judgment is deferred.
- **Token-level deferred window** — a deferred mismatch is provisionally accepted and the next *W* tokens are watched. LLMs self-correct when conditioned on a genuinely wrong token, so a second mismatch inside the window is evidence of a real error and triggers retroactive rejection.

Three knobs control the trade-off: window length **W**, entropy threshold **θ**, and the **top-k** truncation used when the entropy is computed. The paper's claim that FLy generalizes without re-tuning is what we test below. On Kimi-K3, a single small region covers all seven datasets with W ∈ {2, 3} and θ ∈ {0.4, 0.5, 0.6} — and the configuration we use with the second Kimi-K3 drafter, DSpark, falls inside that same region (W = 2, θ = 0.4), so the band transfers across drafters as well as across datasets. On GLM-5.3 the per-depth optima all sit at W = 2 and θ ∈ {0.1, 0.2}. Within each model nothing had to be retuned per dataset or per draft depth beyond the entropy top-k, but the useful θ band does shift between the two models, so a configuration is worth re-checking rather than transplanting blindly.

## Why Frontier MoE Models Are a Harder Test

Two things change when moving from a 70B dense model to a production MoE deployment:

1. **The SPD baseline is already strong.** Each deployment ships with a purpose-built drafter (DFlash2, DFlash and DSpark), tuned by its authors. FLy has to add value *on top of* that, not on top of plain autoregressive decoding.
2. **Concurrency matters more than single-stream latency.** At high batch sizes, the GPU is compute-bound rather than memory-bound, which is exactly where speculative decoding's advantage normally collapses. So we report multiple concurrency levels rather than a single-stream number.

All three case studies below therefore give three arms: **no SPD**, the **model's own SPD baseline**, and **FLy** on top of that same baseline.

## Case Study 1 — GLM-5.3 + DFlash2

We start with the cleanest setting: a single stream, one workload, and the drafter proposing progressively deeper. We ran the official single-stream **golden-AL protocol** following [InferenceX](https://inferencex.semianalysis.com/inference), sweeping the draft depth *k* from 3 to 8. This isolates how the FLy gain scales with the number of draft positions, before concurrency enters the picture.

**Setting.** We use **[`zai-org/GLM-5.3`](https://huggingface.co/zai-org/GLM-5.3)** as the target model, and **[`incoai/GLM-5.3-DFlash2`](https://huggingface.co/incoai/GLM-5.3-DFlash2)** as the baseline drafter. The inference process is conducted with TP8 on 8× AMD Instinct MI355X using SGLang, at temperature T = 1.0 with top-p = 0.95, thinking mode on, and output length 4096 within a 16384-token context. Following the golden-AL protocol, we serve a single stream at concurrency 1 and evaluate on the full 80-prompt **coding** subset, sweeping the draft depth k from 3 to 8 rather than fixing it. In Table 1, the **DFlash2 / FLy** columns are total throughput in **tokens/s/GPU**, interactivity is per-user output speed in **tokens/s**, and τ is the acceptance length.

***Table 1. GLM-5.3 + DFlash2 — draft-depth sweep under the single-stream golden-AL protocol***

| k    | DFlash2 total tput | DFlash2 + FLy (vs DFlash2) | DFlash2 interactivity | DFlash2 + FLy (vs DFlash2) | DFlash2 τ | FLy (vs DFlash2 τ) |
| ---- | ------------------ | -------------------------- | --------------------- | -------------------------- | --------- | ------------------ |
| 8    | 28.84              | 33.38 (**1.16×**)          | 222.2                 | 257.1 (**1.16×**)          | 4.424     | 5.168 (**1.17×**)  |
| 7    | 27.55              | 32.37 (**1.17×**)          | 213.0                 | 248.6 (**1.17×**)          | 4.195     | 4.944 (**1.18×**)  |
| 6    | 25.51              | 28.94 (**1.13×**)          | 195.8                 | 222.2 (**1.13×**)          | 3.909     | 4.484 (**1.15×**)  |
| 5    | 23.70              | 26.02 (**1.10×**)          | 181.7                 | 199.0 (**1.10×**)          | 3.596     | 3.967 (**1.10×**)  |
| 4    | 23.19              | 24.36 (**1.05×**)          | 177.1                 | 185.3 (**1.05×**)          | 3.151     | 3.375 (**1.07×**)  |
| 3    | 19.49              | 19.81 (**1.02×**)          | 147.9                 | 150.4 (**1.02×**)          | 2.594     | 2.693 (**1.04×**)  |

Two things stand out. **The gain grows monotonically with draft depth** — 2–4% at k = 3, rising to 16–18% at k = 7–8 — because deeper drafts expose more positions where a semantically equivalent continuation can be forgiven. **Throughput, interactivity and τ move together to within a point** (at k = 7: τ +17.9%, throughput +17%, interactivity +17%), confirming that the gain comes from accepting more tokens rather than from any kernel-level difference. Accuracy over the same sweep is tabulated in the next section.

## Case Study 2 — Kimi-K3 + DFlash

**Setting.** We use **[`moonshotai/Kimi-K3`](https://huggingface.co/moonshotai/Kimi-K3)** (MXFP4) as the target model, and **[`modal-labs/Kimi-K3-DFlash`](https://huggingface.co/modal-labs/Kimi-K3-DFlash)** as the baseline drafter. The inference process is conducted with TP8 on 8× AMD Instinct MI355X using vLLM, at temperature T = 1.0 with top-p = 0.95, and output length 4096. The SPD baseline is DFlash with k = 4 draft positions. We evaluate on seven datasets with concurrency 1 → 128 where the context length permits. In every table below, the **No SPD / DFlash / FLy** columns are total throughput in **tokens/s/GPU**, and τ is the acceptance length (mean tokens committed per target forward pass).

Case Study 1 holds the workload fixed and sweeps draft depth. Production serving asks the opposite question, so this deployment fixes the draft depth and sweeps concurrency instead, across seven datasets — which is where the interesting structure shows up.

***Table 2. Kimi-K3 + DFlash -- DFlash + FLy relative to DFlash alone across the seven workloads***

| Dataset                   | Concurrency          | Total throughput | Interactivity | Acceptance length | GSM8K relative acc |
| ------------------------- | -------------------- | ---------------- | ------------- | ----------------- | ------------------ |
| MT-Bench                  | 1,2,4,8,16,32,64,128 | 102%~109%        | 103%~109%     | 112.6%            | 99.4%              |
| Spec-Bench                | 1,2,4,8,16,32,64,128 | 103%~107%        | 102%~109%     | 113.1%            | 99.3%              |
| SpeedBench-Qualitative    | 1,2,4,8,16,32,64,128 | 103%~110%        | 103%~106%     | 109.7%            | 99.3%              |
| SpeedBench-Throughput-1k  | 1,2,4,8,16,32,64,128 | 105%~109%        | 103%~109%     | 109.6%            | 99.3%              |
| SpeedBench-Throughput-8k  | 1,2,4,8,16,32,64     | 102%~110%        | 103%~109%     | 108.0%            | 99.3%              |
| SpeedBench-Throughput-16k | 1,2,4,8              | 105%~110%        | 105%~109%     | 108.5%            | 99.3%              |
| SpeedBench-Throughput-32k | 1,2,4                | 102%~112%        | 103%~112%     | 108.0%            | 99.3%              |

Throughput and interactivity are given as the range over the concurrency levels listed; acceptance length is the ratio of the two arms' means over those levels. The GSM8K column reports the accuracy of the DFlash + FLy configuration relative to the unaccelerated model (97.27% strict-match). The seven figures below show the same data per concurrency level, with no SPD as the reference.

![MT-Bench](images/blog_case2_mtbench_total.png)

***Figure 1. Kimi-K3 on MT-Bench -- no SPD vs DFlash vs DFlash + FLy, throughput vs interactivity at concurrency 1..128; labels are the speedup over no SPD at the same concurrency***

![Spec-Bench](images/blog_case2_specbench_total.png)

***Figure 2. Kimi-K3 on Spec-Bench -- no SPD vs DFlash vs DFlash + FLy, throughput vs interactivity at concurrency 1..128; labels are the speedup over no SPD at the same concurrency***

![SpeedBench-Qualitative](images/blog_case2_qualitative_total.png)

***Figure 3. Kimi-K3 on SpeedBench-Qualitative -- no SPD vs DFlash vs DFlash + FLy, throughput vs interactivity at concurrency 1..128; labels are the speedup over no SPD at the same concurrency***

![SpeedBench-Throughput-1k](images/blog_case2_1k_total.png)

***Figure 4. Kimi-K3 on SpeedBench-Throughput-1k -- no SPD vs DFlash vs DFlash + FLy, throughput vs interactivity at concurrency 1..128; labels are the speedup over no SPD at the same concurrency***

![SpeedBench-Throughput-8k](images/blog_case2_8k_total.png)

***Figure 5. Kimi-K3 on SpeedBench-Throughput-8k -- no SPD vs DFlash vs DFlash + FLy, throughput vs interactivity at concurrency 1..64; labels are the speedup over no SPD at the same concurrency***

![SpeedBench-Throughput-16k](images/blog_case2_16k_total.png)

***Figure 6. Kimi-K3 on SpeedBench-Throughput-16k -- no SPD vs DFlash vs DFlash + FLy, throughput vs interactivity at concurrency 1..8; labels are the speedup over no SPD at the same concurrency***

![SpeedBench-Throughput-32k](images/blog_case2_32k_total.png)

***Figure 7. Kimi-K3 on SpeedBench-Throughput-32k -- no SPD vs DFlash vs DFlash + FLy, throughput vs interactivity at concurrency 1..4; labels are the speedup over no SPD at the same concurrency***

**Summary of Case Study 2.** Across 46 (dataset, concurrency) cells spanning seven workloads and concurrency 1 → 128, FLy is faster than the DFlash baseline in every single one, by **1.02–1.12×**, and raises acceptance length by **1.04–1.15×**. Three patterns are worth calling out.

1. The headline speculative-decoding speedup decays steeply with load. As load grows, decoding shifts from memory-bound to compute-bound, so the extra computation spent on drafting and verification is less and less amortized. This trade-off is common to speculative-decoding methods in general and is not specific to DFlash. The FLy increment, by contrast, stays essentially flat, because relaxing the verification rule costs nothing per step.
2. At the highest load a workload permits, the baseline can even fall below no-SPD: Throughput-8k at concurrency 64 (0.97×) and Throughput-32k at concurrency 4 (0.97×). This is a known limit of speculative decoding rather than an artifact of our setup. For example, the official InferenceX recipe for Kimi-K3 + DSpark enables speculative decoding only up to concurrency 16 and serves concurrency 24–70 without it. FLy matters most exactly here: it pulls both cells back above break-even, to 1.03× and 1.09×.
3. The gain is largest on the harder, more open-ended workloads — Qualitative, Throughput-16k and Throughput-32k each reach 1.10× or more — and smallest on Spec-Bench, where the drafter already matches the target closely and there is little left to forgive.

## Case Study 3 — Kimi-K3 + DSpark

The two case studies above pair each target model with one drafter. A natural follow-up is whether the FLy gain is a property of the *drafter* it was tuned against or of the target model, so this third deployment keeps Kimi-K3 fixed and swaps the drafter.

**Setting.** We keep **[`moonshotai/Kimi-K3`](https://huggingface.co/moonshotai/Kimi-K3)** (MXFP4) as the target model and replace the drafter with **[`RedHatAI/Kimi-K3-speculator.dspark`](https://huggingface.co/RedHatAI/Kimi-K3-speculator.dspark)**, run with greedy draft sampling and standard rejection. The inference process is conducted with TP8 on 8× AMD Instinct MI355X using vLLM, at temperature T = 1.0 with top-p = 0.95, thinking mode on, and output length 4096. We report two complementary views: a draft-depth sweep on a single workload, where each depth uses the best FLy configuration measured at that depth, and a concurrency sweep at fixed depth k = 8 with a single configuration, W = 2, θ = 0.4, top-k = 10.

Table 3 sweeps the draft depth on the full 80-prompt **coding** subset at concurrency 64, with three repetitions per cell. The **DSpark / FLy** columns are total throughput in **tokens/s/GPU**, interactivity is per-user output speed in **tokens/s**, and τ is the acceptance length.

***Table 3. Kimi-K3 + DSpark — draft-depth sweep on the coding subset at concurrency 64 (n = 3 per cell)***

| k    | DSpark total tput | DSpark + FLy (vs DSpark) | DSpark interactivity | DSpark + FLy (vs DSpark) | DSpark τ | FLy (vs DSpark τ) |
| ---- | ----------------- | ------------------------ | -------------------- | ------------------------ | -------- | ----------------- |
| 3    | 201.8             | 213.4 (**1.06×**)        | 40.5                 | 40.6 (**1.00×**)         | 2.461    | 2.588 (**1.05×**) |
| 4    | 215.1             | 228.6 (**1.06×**)        | 45.3                 | 45.6 (**1.01×**)         | 2.969    | 3.197 (**1.08×**) |
| 5    | 202.7             | 234.0 (**1.15×**)        | 45.2                 | 48.6 (**1.07×**)         | 3.261    | 3.723 (**1.14×**) |
| 6    | 208.2             | 231.7 (**1.11×**)        | 46.9                 | 50.2 (**1.07×**)         | 3.641    | 4.088 (**1.12×**) |
| 7    | 196.0             | 218.9 (**1.12×**)        | 47.9                 | 52.9 (**1.10×**)         | 3.726    | 4.393 (**1.18×**) |
| 8    | 197.7             | 229.4 (**1.16×**)        | 47.8                 | 53.4 (**1.12×**)         | 3.941    | 4.639 (**1.18×**) |
| 9    | 187.6             | 209.8 (**1.12×**)        | 47.4                 | 54.5 (**1.15×**)         | 4.076    | 4.878 (**1.20×**) |

The shape matches Case Study 1 on a different model, drafter, and inference stack: **the acceptance-length gain grows with draft depth**, from 5% at k=3 to 20% at k=9, and interactivity tracks it, rising from parity at the shallowest depth to 1.15× at the deepest.

Figure 8 fixes the draft depth at k=9 and sweeps concurrency on SpeedBench-Qualitative instead.

![SpeedBench-Qualitative, Kimi-K3 + DSpark](images/blog_case2_k3dspark_qual_t1_total.png)

***Figure 8. Kimi-K3 + DSpark on SpeedBench-Qualitative -- no SPD vs DSpark vs DSpark + FLy, throughput vs interactivity at concurrency 2..64; labels are the speedup over no SPD at the same concurrency***

**Summary of Case Study 3.** FLy adds **1.16–1.18× throughput** and **1.08–1.16× interactivity** over the DSpark baseline at every concurrency level from 2 to 64, lifting mean acceptance length from 2.80 to 3.33 (**1.19×**). The concurrency story is the sharper one here. DSpark's own throughput advantage over no-SPD decays from 1.77× at concurrency 2 to **0.99×** at 64 — at the highest load it has stopped paying for itself — whereas DSpark + FLy still delivers **1.17×** there. As in Case Study 2, the FLy increment is flat in concurrency while the underlying speculative-decoding gain is not, and that flatness is what keeps speculation worthwhile at the point where the baseline alone would be abandoned.

## What the Three Deployments Agree On

The three case studies above are independent experiments across different models, drafters, inference stacks and workloads — GLM-5.3 + DFlash2 on SGLang single-stream on the coding subset, Kimi-K3 + DFlash on vLLM across seven datasets and eight concurrency levels, and Kimi-K3 + DSpark on vLLM across draft depth and concurrency. Their absolute numbers are not comparable. What transfers is the direction and size of the FLy-over-baseline gain. We also summarize what the three deployments agree on.

**1. The speedup over no-SPD decoding falls as concurrency rises — the FLy gain over the SPD baseline does not.** On Kimi-K3 Qualitative, DFlash drops from 1.81× at concurrency 1 to 1.09× at 128, while FLy's advantage over DFlash stays in a 1.03–1.10× band throughout. Every one of the seven datasets shows the same shape, and so does the DSpark deployment on the same workload: DSpark falls from 1.77× at concurrency 2 to 0.99× at 64 while the FLy increment holds at 1.16–1.18× across that entire range. This is the practically important result: speculative decoding loses its edge as the GPU becomes compute-bound, but *loosening the verification rule keeps paying* because it costs nothing extra per step.

**2. FLy can rescue a baseline that has stopped helping.** On Throughput-8k at concurrency 64, DFlash is **0.97×** — slower than not speculating at all, because long prompts make prefill dominate and the drafter's overhead is no longer amortized. FLy at the same point is **1.03×**, back above break-even. The DSpark deployment reaches the same crossing from the other direction, through load rather than context length: at concurrency 64 on Qualitative, DSpark alone is **0.99×** while DSpark + FLy is **1.17×**.

**3. The gain grows with draft depth, on both deployments that sweep it.** GLM-5.3 + DFlash2 goes from 1.04× in τ at k = 3 to 1.18× at k = 7, and Kimi-K3 + DSpark from 1.05× at k=3 to 1.18–1.20× at k=9 — two different target models, drafters and inference stacks, the same slope. Deeper drafts expose more positions at which a semantically equivalent continuation can be forgiven, and they also give the deferred window more room to close, so shallow drafts are where FLy has the least to work with.

**4. Long contexts compress the end-to-end speedup but not the net gain.** On Kimi-K3, Throughput-32k shows the smallest no-SPD speedups (1.06–1.20×) because prefill dominates and speculation only accelerates decode. Yet FLy's gain over the SPD baseline there is the largest measured (1.02–1.12×), and at concurrency 4 it is the only thing keeping speculation worthwhile at all: DFlash alone is 0.97×, FLy is 1.09×.

## Synthetic Speedup Test on AgentX

The case studies above serve short, single-turn prompts. Agentic coding traffic looks very different: long multi-turn sessions whose every turn re-sends a growing context, here 125K–260K input tokens per request on average with about 97% of them served from the prefix cache. To check that FLy's gain survives this regime, we replay the public AgentX workload on both target models.

**Setting.** We follow the [InferenceX](https://inferencex.semianalysis.com/inference) AgentX methodology, which uses **synthetic acceptance**: the server runs the real draft and verify computation on the real traces, but the number of accepted tokens per step is pinned to a golden τ measured on SpeedBench coding. The measured speed therefore answers "how fast does this serving stack run at acceptance length τ". We pin each arm to the τ reported earlier in this blog: DFlash2 4.424 and FLy 5.168 for GLM-5.3 (Table 1, k = 8); DSpark 4.076 / 3.261 and FLy 4.878 / 3.723 for Kimi-K3 (Table 3, k = 9 / k = 5). The serving configurations are the InferenceX MI355X AgentX recipes, with TP8, FP8 KV cache, and prefix caching:

- **GLM-5.3 + DFlash2** runs on SGLang with chunked prefill 32768 and k = 8.
- **Kimi-K3 + DSpark** runs on vLLM with decode context parallelism over the 8 GPUs and the recipe's per-concurrency settings, which use k = 9 at concurrency 1 and 4 and k = 5 from concurrency 10 on.

Every point is a 3600-second run. Throughput is total tokens/s/GPU and interactivity is the median per-user output speed in tokens/s.

![GLM-5.3 + DFlash2 on AgentX](images/blog_agentx_glm53.png)

***Figure 9. GLM-5.3 + DFlash2 on AgentX -- no SPD vs DFlash2 vs DFlash2 + FLy, throughput vs interactivity at concurrency 1..10; labels are the speedup over no SPD at the same concurrency***

![Kimi-K3 + DSpark on AgentX](images/blog_agentx_k3dspark.png)

***Figure 10. Kimi-K3 + DSpark on AgentX -- no SPD vs DSpark vs DSpark + FLy, throughput vs interactivity at concurrency 1..32; labels are the speedup over no SPD at the same concurrency***

**GLM-5.3 + DFlash2.** FLy is faster than DFlash2 at every concurrency from 1 to 10, by **1.16–1.19×** in interactivity, which is the τ ratio of 1.17×, and by **1.05–1.10×** in throughput. Against no SPD, DFlash2 delivers 2.69–3.31× interactivity and FLy raises that to 3.12–3.88×.

**Kimi-K3 + DSpark.** FLy lifts interactivity over DSpark by **1.19–1.21×** at k = 9 and **1.12–1.16×** at k = 5, tracking the τ ratios of 1.20× and 1.14×, and throughput by **1.04–1.12×**. DSpark's advantage over no SPD narrows with load, from 3.33× interactivity and 2.21× throughput at concurrency 1 to 1.65× and 1.40× at concurrency 32, and FLy adds its increment on top at every point, ending at 1.85× and 1.49×.

On both models, the throughput gain is smaller than the interactivity gain. AgentX requests are dominated by input tokens, which are mostly prefix-cache hits that speculation does not accelerate, so total throughput dilutes a decode-side speedup that per-user output speed shows in full.

## Accuracy Preservation

Speedup only matters if the output stays correct, so we measured all three deployments against their own baselines. On GLM-5.3 we evaluated GSM8K together with GPQA-Diamond, a harder reasoning benchmark, using the same Pareto-optimal arm reported in Table 1 at each draft depth. Note that the two benchmarks were run under different sampling settings: GSM8K was evaluated greedily at T = 0, while GPQA-Diamond used T = 1.0 with top-p = 0.95 and answer extraction in A/B/C/D form. Both settings are consistent with the official inference protocol.

***Table 4. GLM-5.3 + DFlash2 — accuracy of the per-depth Pareto arm***

| k    | DFlash2 + FLy GSM8K | vs DFlash2 | DFlash2 + FLy GPQA-Diamond | vs DFlash2 |
| ---- | ------------------- | ---------- | -------------------------- | ---------- |
| 8    | 0.9757              | 100.07%    | 0.8864                     | 99.04%     |
| 7    | 0.9719              | 99.68%     | 0.8939                     | 99.90%     |
| 6    | 0.9727              | 99.76%     | 0.8788                     | 98.40%     |
| 5    | 0.9735              | 99.85%     | 0.8813                     | 98.96%     |
| 4    | 0.9757              | 100.07%    | 0.8889                     | 98.50%     |
| 3    | 0.9757              | 100.07%    | 0.9040                     | 100.84%    |

GSM8K stays within **99.68–100.07%** of the DFlash2 baseline and GPQA-Diamond within **98.40–100.84%** of the same-depth baseline — including at k = 7 and k = 8, where FLy extracts its largest throughput gains. Loosening the verification rule therefore does not trade accuracy for speed at any draft depth.

On Kimi-K3 we evaluated GSM8K (strict-match, 1319 questions) across the FLy parameter grid, inside the parameter region quoted earlier — W ∈ {2, 3} and θ ∈ {0.4, 0.5, 0.6} — swept over the entropy top-k and over draft depths k = 4 to 7, for 76 configurations in total. We select the configurations that achieve higher speedups in the previous tables. Table 5 reports the 9 configurations that were run at every depth — W = 2 with θ ∈ {0.4, 0.5, 0.6} and top-k ∈ {4, 5, 10} — giving 36 evaluations on an identical configuration set.

***Table 5. Kimi-K3 + DFlash — GSM8K (strict-match) on the configuration set common to all four depths (W = 2, θ ∈ {0.4, 0.5, 0.6}, top-k ∈ {4, 5, 10})***

| Draft depth k | Configs | DFlash + FLy mean (absolute acc) | DFlash + FLy min (absolute acc) | DFlash + FLy max (absolute acc) | Mean vs no SPD (relative acc) | Worst case vs no SPD (relative acc) |
| ------------- | ------- | -------------------------------- | ------------------------------- | ------------------------------- | ----------------------------- | ----------------------------------- |
| 4             | 9       | 0.9627                           | 0.9560                          | 0.9674                          | 99.0%                         | 98.3%                               |
| 5             | 9       | 0.9649                           | 0.9591                          | 0.9719                          | 99.2%                         | 98.6%                               |
| 6             | 9       | 0.9638                           | 0.9454                          | 0.9712                          | 99.1%                         | 97.2%                               |
| 7             | 9       | 0.9628                           | 0.9553                          | 0.9689                          | 99.0%                         | 98.2%                               |

Reference points measured on the same backend: no SPD 97.27%, DFlash 96.89%. Two things are worth noting. First, every configuration retains at least **97.2%** of the unaccelerated model's accuracy, and the per-depth means sit at **99.0–99.2%** — consistent with the >99% recovery reported in the paper. Second, accuracy is **flat in the draft depth**: holding the configuration set fixed, the mean moves by 0.2 points between k = 4 and k = 7 with no trend, even though the throughput gain over DFlash grows substantially over that range. Depth can therefore be chosen on throughput grounds without paying for it in answer quality.

On the DSpark deployment of Case Study 3 we evaluated GSM8K (strict-match, 1319 questions) greedily at T = 0, three repetitions per cell, on the same per-depth arms reported in Table 3. The reference is the DSpark baseline measured the same way, 96.21%.

***Table 6. Kimi-K3 + DSpark — GSM8K (strict-match, T = 0) of the per-depth arm, n = 3***

| k    | DSpark + FLy GSM8K | vs DSpark |
| ---- | ------------------ | --------- |
| 3    | 0.9654             | 100.34%   |
| 4    | 0.9676             | 100.57%   |
| 5    | 0.9649             | 100.29%   |
| 6    | 0.9603             | 99.81%    |
| 7    | 0.9588             | 99.66%    |
| 8    | 0.9550             | 99.26%    |
| 9    | 0.9530             | 99.06%    |

Accuracy stays within **99.06–100.57%** of the DSpark baseline across the whole depth sweep. There is a mild downward drift with depth — the three shallowest depths land at or above the baseline, the three deepest 0.3–0.9 pp below it. Together with Tables 4 and 5, accuracy is preserved across both models, both Kimi-K3 drafters, and all three benchmarks we ran.

## Summary

In this blog, we explored whether our training-free loose-verification method FLy carries over from 70B dense models to frontier MoE deployments. Across GLM-5.3 + DFlash2, Kimi-K3 + DFlash, and Kimi-K3 + DSpark on AMD Instinct™ MI355X GPUs, FLy adds up to 18% throughput on top of each tuned speculative decoder and lifts acceptance length by 1.04–1.20×, while keeping GSM8K accuracy at 99.0–100.6% of the reference. FLy's gain holds as concurrency rises and grows with draft depth. On Kimi-K3 + DSpark at concurrency 64, FLy still delivers 1.17× over no-SPD, where the drafter alone has fallen to 0.99×. On the long-context agentic AgentX workload, FLy raises per-user interactivity by 1.16–1.19× over DFlash2 on GLM-5.3 and 1.12–1.21× over DSpark on Kimi-K3, tracking the acceptance-length gain. FLy is already upstreamed to vLLM, so you can try it on your own deployment. In upcoming blogs, we plan to combine FLy with fine-tuned drafters. Stay tuned to the ROCm Blogs for more.

## Disclaimers

The information presented in this document is for informational purposes only and may contain technical inaccuracies, omissions, and typographical errors. The information contained herein is subject to change and may be rendered inaccurate for many reasons, including but not limited to product and roadmap changes, component and motherboard version changes, new model and/or product releases, product differences between differing manufacturers, software changes, BIOS flashes, firmware upgrades, or the like. Any computer system has risks of security vulnerabilities that cannot be completely prevented or mitigated. AMD assumes no obligation to update or otherwise correct or revise this information.
However, AMD reserves the right to revise this information and to make changes from time to time to the content hereof without obligation of AMD to notify any person of such revisions or changes.
THIS INFORMATION IS PROVIDED ‘AS IS.” AMD MAKES NO REPRESENTATIONS OR WARRANTIES WITH RESPECT TO THE CONTENTS HEREOF AND ASSUMES NO RESPONSIBILITY FOR ANY INACCURACIES, ERRORS, OR OMISSIONS THAT MAY APPEAR IN THIS INFORMATION. AMD SPECIFICALLY DISCLAIMS ANY IMPLIED WARRANTIES OF NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR ANY PARTICULAR PURPOSE. IN NO EVENT WILL AMD BE LIABLE TO ANY PERSON FOR ANY RELIANCE, DIRECT, INDIRECT, SPECIAL, OR OTHER CONSEQUENTIAL DAMAGES ARISING FROM THE USE OF ANY INFORMATION CONTAINED HEREIN, EVEN IF AMD IS EXPRESSLY ADVISED OF THE POSSIBILITY OF SUCH DAMAGES.
AMD, the AMD Arrow logo, and combinations thereof are trademarks of Advanced Micro Devices, Inc. Other product names used in this publication are for identification purposes only and may be trademarks of their respective companies.
© 2026 Advanced Micro Devices, Inc. All rights reserved
