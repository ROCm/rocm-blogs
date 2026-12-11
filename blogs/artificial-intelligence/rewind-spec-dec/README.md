---
blogpost: true
blog_title: "ReWiND: Speculative Decoding at 4M Tokens with Existing Short-Context Drafters on a Single AMD Instinct™ MI355X Node"
date: "11 Dec 2026"
author: "Aref Jafari, Vansh Bhatia, Matt Qin, Subhajit Dutta Chowdhury, Ben Lee, Vikram Appia, Mehdi Rezagholizadeh"
thumbnail: 'rewind-speculative-decoding-thumbnail.png'
tags: "LLM, AI/ML, GenAI, Serving, Performance"
category: "Applications & models"
target_audience: "AI researchers, AI developers and inference engineers serving long-context LLMs"
key_value_propositions: "ReWiND lets existing short-context speculative-decoding drafters deliver up to 2.60x decode speedup at 4M tokens on a single AMD Instinct MI355X node, with no retraining, using windowed draft attention and rotary index re-basing in vLLM"
language: English
myst:
    html_meta:
        "author": "Aref Jafari, Vansh Bhatia, Matt Qin, Subhajit Dutta Chowdhury, Ben Lee, Vikram Appia, Mehdi Rezagholizadeh"
        "description lang=en": "Up to 2.60x faster decoding at 4M tokens on one AMD Instinct MI355X node with ReWiND, reusing frozen short-context drafters in vLLM."
        "keywords": "rocm, speculative decoding, long context, rewind, vllm, kimi-k3, dspark, eagle-3, rope, MI355X"
        "property=og:locale": "en_US"
        "vertical": "AI"
        "amd_category": "Developer Resources"
        "amd_asset_type": "Blog"
        "amd_technical_blog_type": "Applications and Models"
        "amd_blog_hardware_platforms": "Instinct GPUs"
        "amd_blog_development_tools": "ROCm Software, Open-Source Tools"
        "amd_blog_applications": "AI Inference, Generative AI"
        "amd_blog_topic_categories": "AI & Intelligent Systems"
        "amd_blog_authors": "Aref Jafari, Vansh Bhatia, Matt Qin, Subhajit Dutta Chowdhury, Ben Lee, Vikram Appia, Mehdi Rezagholizadeh"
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

# ReWiND: Speculative Decoding at 4M Tokens with Existing Short-Context Drafters on a Single AMD Instinct™ MI355X Node

In this blog you will learn how to reach up to **2.60× decode speedup at 4 million tokens of context on
a single node of eight AMD Instinct™ MI355X GPUs**[^1], using speculative-decoding drafters that were
trained at only 4k–16k tokens and are never retrained. The technique is **ReWiND** (**Rebased Window
Drafting**), the inference-time recipe from our paper *Long-Context Drafting Does Not Require
Long-Context Drafters*[^2]. You will see why existing drafters stop paying off at long context,
how ReWiND fixes them, what the results look like across several target models, and how to reproduce
the headline experiment in vLLM.

The central takeaway is simple. Windowed draft attention, combined with rotary index re-basing, lets
existing target-conditioned drafters stay useful at million-token contexts without any additional
training. Windowing keeps the drafter's cost flat as the context grows, re-basing keeps its positions
inside the range it was trained on, and the target model still verifies every token against the full
prefix, so its output rule is preserved.

## Why Existing Drafters Struggle at Long Context

Long-context models are changing what a prompt can be. A single request can now contain a codebase, a
long chat history, a collection of documents, or the working memory of an agent. Once that much
context is in the KV cache, the bottleneck is often no longer whether the model fits, but whether it
can keep generating quickly.

Speculative decoding is one of the standard answers to that question[^3][^4]. A small
drafter proposes $K$ next tokens, and the target model verifies all $K$ in one parallel pass. When the
guesses are right, the system emits several tokens for roughly the cost of one target step; when they
are wrong, the target corrects them. A useful way to track this is the mean accepted length (MAL),
which counts the accepted draft tokens per round plus the one token the target always emits after
verification. With $K=3$, MAL is at most 4.

At short context, the drafter is cheap enough that a high MAL turns directly into high throughput. At
long context, existing drafters run into two failure modes:

- **Full-context drafting becomes expensive.** A drafter that attends over the whole prefix performs
  $K$ sequential reads over a KV cache of length $N$ every round, while target verification reads that
  prefix only once. The drafter that was supposed to be cheap becomes a second long-context decoder.
- **Windowing alone leaves the position problem unresolved.** Restricting the drafter to recent tokens
  bounds its cost, but many released drafters use rotary position embeddings (RoPE) with a finite
  position table. Once the absolute position runs past that table, the drafter is asked to evaluate
  positions it has never seen.

Both failures are quiet, because verification still protects the final output. A broken drafter simply
looks like a system that stopped speeding up. The unmodified drafters in our experiments show exactly
this. On Kimi-K3[^5] at 4M tokens, the two released DSpark drafters[^6] attending over the
full prefix run at only 40% and 6% of the target-only speed, well below break-even. On
Qwen3.5-35B-A3B, a public EAGLE-3 drafter[^7] used as shipped falls to 1.09× at 248k tokens.
Windowing the Kimi-K3 drafters without fixing their positions bounds the cost, but at 2M tokens their
MAL drops to about 1.1, which means almost every draft is rejected.

The usual response is to build a long-context drafter: train one for long context[^8][^9],
fine-tune a released drafter so that it extrapolates further[^10], adapt a drafter at test
time[^11], or rely on a native multi-token-prediction (MTP) head shipped inside the target
checkpoint[^12]. These approaches can work well, but training adds extra work, and native MTP heads
exist only for models that ship them. Many useful targets, including Kimi-K3, do not.

## How ReWiND Solves the Problem

ReWiND starts from an observation about target-conditioned drafters such as EAGLE and
DSpark[^13][^7][^6]. These drafters do not only read token embeddings; at each position
they also receive hidden states computed by the target model, and those hidden states have already
seen the full prefix. A short window over target-conditioned features is therefore not the same as a
short window over raw tokens. Information from distant context still reaches the drafter through the
target's features, even when the drafter's own attention is local.

ReWiND turns that observation into two inference-time changes, neither of which updates model weights.
The figure below shows how they fit together:

```{figure} ./images/figure-2-method-overview.svg
:align: center
:alt: ReWiND method overview showing a full-context target and a frozen drafter attending over a short window
Figure 1: ReWiND keeps the target full-context while the frozen drafter attends over a small window
of target-conditioned features. Rotary index re-basing keeps the drafter inside its trained position
range while preserving the relative distances it actually uses.
```

- **Windowing bounds the draft attention cost.** The drafter attends only over the most recent $W$
  positions of its own KV cache, so its cost per round no longer grows with the context length. The
  target still predicts from, and verifies against, the full prefix. In the Kimi-K3 runs, we use
  $W=4096$ and $K=3$.
- **Re-basing preserves relative positions within the drafter's RoPE table.** Attention scores under
  RoPE depend only on the distance between a query and a key, not on their absolute positions. ReWiND
  therefore subtracts a running offset from every position the drafter sees, so that the indices it
  evaluates stay inside its trained table while every in-window distance is unchanged. When the
  window reaches the end of the table, ReWiND shifts the whole window back to the start in a single
  step, which happens rarely enough to add only about 0.4% rotary work.

The [appendix](#appendix-math-and-implementation-details) at the end of this post gives the RoPE derivation and the details of rotating the cached
keys at the table boundary.

## Results

All experiments use greedy decoding, batch size 1, $K=3$, $W=4096$, no sink tokens and $n=5$ samples
per context length. We served the models with vLLM[^14] on one node of eight AMD Instinct MI355X GPUs. The Kimi-K3
experiments use two released DSpark drafters:

- **Inferact**, with five MLA draft layers, trained at 16,384 tokens[^15].
- **RadixArk**, with five GQA draft layers, trained at 4,096 tokens[^16].

### Decoding at 4M Tokens on a Single MI355X Node

The headline experiment serves Kimi-K3 with both frozen drafters on PG19[^17] up to 4M tokens, using
an FP8 KV cache and a 4,194,304-token engine. Over this range, the drafters' rotary tables run out and
ReWiND's table-end shift happens more than once. As you can see in the figure below, ReWiND stays
profitable all the way to 4M tokens, while both unmodified alternatives fail:

```{figure} ./images/figure-3-4m-pg19-eos.svg
:align: center
:alt: Speedup of ReWiND, unwindowed and windowed-only drafting on Kimi-K3 up to 4M tokens with an FP8 KV cache
Figure 2: PG19 with EOS-stopped generation, FP8 KV cache and $n=5$, served from one 4M-token engine.
ReWiND remains profitable up to 4M tokens. Unwindowed drafting falls below target-only decoding, and
windowed-only drafting collapses once positions exceed the rotary table.
```

The table below lists selected points from the same sweep:

| Context | Target tok/s |  Inferact ReWiND | Inferact unwindowed |  RadixArk ReWiND | RadixArk unwindowed |
| ------- | -----------: | ---------------: | ------------------: | ---------------: | ------------------: |
| 8k      |         47.5 | 2.05× (MAL 2.67) |               1.91× | 1.94× (MAL 2.48) |               1.94× |
| 128k    |         46.2 |            2.22× |               1.20× |            1.78× |               1.22× |
| 1M      |         41.9 |            1.96× |               0.66× |            1.60× |               0.30× |
| 2M      |         37.8 |            2.20× |               0.52× |            1.88× |               0.13× |
| 4M      |         32.0 | 2.60× (MAL 3.73) |               0.40× | 1.87× (MAL 2.65) |               0.06× |

Table 1: Decode speedup over target-only decoding on Kimi-K3 with PG19 and an FP8 KV cache. Target
tok/s is the target-only decode throughput.

At 4M tokens, Inferact runs at 2.60× and RadixArk at 1.87× over target-only decoding, while the
unwindowed drafters are far below break-even. On BEAM-10M long conversations, both ReWiND drafters run
at 2.02× at 4M tokens. None of these drafters was trained beyond 16k tokens, and their own attention
window is 4,096 tokens.

### Why Both Components Matter

To isolate the two components, we ran a controlled sweep on Kimi-K3 up to 2M tokens with a bf16 KV
cache. Because the KV cache precision differs, these numbers should not be compared directly with the
4M-token sweep above. We compare three settings:

- **Unwindowed:** the drafter attends over the full prefix.
- **Windowed only:** the drafter attends over $W$ positions but uses raw absolute positions.
- **ReWiND:** windowed drafting plus rotary index re-basing.

The figure below shows that only the combination keeps its speedup past the drafters' rotary-table
limit:

```{figure} ./images/figure-1-2m-speedup.svg
:align: center
:alt: Decode-phase speedup of unwindowed, windowed-only and ReWiND drafting on Kimi-K3 up to 2M tokens
Figure 3: Decode-phase speedup on Kimi-K3 with DSpark drafters up to 2M tokens. The dotted horizontal
line is target-only decoding. The dotted vertical line marks the drafter rotary-table limit,
$P_{\max}=1{,}048{,}576$.
```

ReWiND keeps the speedup nearly flat up to 2M tokens. Inferact goes from 2.51× at 8k to 2.25× at 2M,
retaining 90% of its short-context speedup. RadixArk goes from 1.75× to 2.08×, retaining 119%; the
value above 100% comes from a low 8k measurement rather than an upward trend.

Each component fails on its own. Without a window, the drafter becomes too expensive: at 2M, Inferact
falls to 0.56× and RadixArk to 0.14×. RadixArk still accepts a meaningful number of tokens at
intermediate lengths, but each draft step reads too much of the KV cache. Without re-basing, the
windowed drafter works until the rotary table ends, and then its MAL drops to about 1.1. The window
fixes cost and re-basing fixes position.

Re-basing is also not the only way to keep positions valid, so we checked that it gives up nothing in
acceptance. We compared it on Kimi-K3 with the Inferact drafter at 2M tokens, twice the drafter's
rotary-table length, against an extended RoPE table that computes true positions, against
cache-relative positions that re-rotate keys as the cache slides, following the approach used for
streaming attention[^18], and against windowed-only drafting. The figure below shows the mean
accepted length of each scheme:

```{figure} ./images/figure-5-position-schemes.svg
:align: center
:alt: Mean accepted length of four rotary position schemes on Kimi-K3 at 2M tokens
Figure 4: At 2M tokens, the schemes that preserve in-window relative offsets reach the same acceptance,
while windowed-only drafting collapses.
```

The three valid schemes reach the same MAL within the resolution of $n=5$ samples: 3.22 for re-basing,
3.15 for extended RoPE and 3.07 for cache-relative positions, compared with 1.14 for windowed-only
drafting. When generation crosses the table boundary directly, re-basing gives a MAL of 3.47, matching
the 3.45 obtained with true positions. The difference between the valid schemes lies in their cost,
which the [appendix](#appendix-math-and-implementation-details) discusses.

### Results Across Other Target Models

We next checked that the result is not specific to Kimi-K3 or to DSpark.

On **Qwen2.5-7B-Instruct-1M**[^19] with an EAGLE-3 head, windowed drafting keeps MAL between 1.61
and 1.81 from 2k to 512k tokens. At 512k, it retains 122% of its 2k speedup. The unwindowed drafter
retains 91% and stays near 1.1–1.2× over much of the range, because it pays the full-context draft cost
every round.

On **MiniMax-M3**[^20] with EAGLE-3.1[^21], the test is harder. The target uses block-sparse
attention, and its own decode speed falls only modestly with context, so a windowed drafter cannot win
merely because target-only decoding collapses. It still wins: from 4k to 1M tokens, the windowed arm
runs at 2.08–2.62× and retains 111% of its 4k speedup, while the unwindowed arm retains 74%.

We also checked retrieval-style behavior. On RULER[^22] single-needle tasks from 8k to 1M tokens,
the windowed arm answers all 120 prompts exactly as the target does, even when the needle lies outside
the drafter's visible window. Distant information reaches the drafter through the target's features
even though the drafter's own attention is local.

### Comparison with Alternative Methods

Windowing has appeared before, especially for native MTP heads and self-speculation[^12][^23].
To compare against these alternatives in the same setting, we used Qwen3.5-35B-A3B, which has a native
MTP head and a public EAGLE-3 drafter trained on at most 8,192 tokens. The figure below compares the
options up to 248k tokens:

```{figure} ./images/figure-4-qwen-baselines.svg
:align: center
:alt: Speedup of EAGLE-3, windowed EAGLE-3, native MTP, Windowed-MTP and MagicDec on Qwen3.5-35B-A3B
Figure 5: Baselines on Qwen3.5-35B-A3B with PG19, $K=3$ and $W=4096$, up to 248k tokens. Windowing the
frozen public EAGLE-3 head keeps the speedup high at long context. Native MTP and Windowed-MTP are
strong when the target ships an MTP head.
```

With a window, the same frozen EAGLE-3 drafter that fell to 1.09× as shipped reaches 3.05× at 248k.
Native MTP reaches 2.87×, and Windowed-MTP reaches 3.33×. Windowed-MTP is faster here because the
provider-trained MTP head is a stronger drafter, an advantage that is already present at 8k, before
long-context position handling matters. The approaches are complementary: if the target ships a strong
native head, use it; if it does not, an external target-conditioned drafter with ReWiND can still
deliver a large speedup.

MagicDec reaches 1.40× at 248k in this comparison. Its acceptance is high, but each draft token runs
the target layers, so a draft round costs more than one from a lightweight external drafter.

## Reproducing the Headline Experiment

### Environment

ReWiND is implemented as a patch to vLLM v0.34.0. The repository contains the patch, option
documentation, tests and experiment folders. Clone the
[ReWiND repository](https://github.com/AMD-AGI/ReWiND), start the pinned vLLM ROCm image and apply
the patch in place:

```bash
git clone https://github.com/AMD-AGI/ReWiND.git
cd ReWiND

docker run --rm -it --ipc=host --network=host \
  --device=/dev/kfd --device=/dev/dri --group-add video \
  -v "$PWD":/work -w /work \
  vllm/vllm-openai-rocm:v0.34.0 bash

bash patch/apply_patch.sh
```

Run the test suite in the same image to confirm that the patch applied correctly:

```bash
bash tests/run_in_container.sh unit      # or config | stock | e2e | all
```

### Checkpoints and Configuration

The headline experiment uses the Kimi-K3 target with either of the two released Kimi-K3 DSpark
drafters, Inferact or RadixArk, both available on Hugging Face. The table below summarizes the
configuration:

| Setting                   | Value used in the Kimi-K3 experiments      |
| ------------------------- | ------------------------------------------ |
| Target                    | Kimi-K3                                    |
| Drafters                  | Inferact DSpark, RadixArk DSpark           |
| Hardware                  | 1 node, 8× AMD Instinct™ MI355X GPUs, TP=8 |
| Decoding                  | Greedy, batch size 1                       |
| Speculative block size    | $K=3$                                      |
| Drafter window            | $W=4096$                                   |
| Sink tokens               | $s=0$                                      |
| 4M-token sweep            | FP8 KV cache, `max_model_len=4,194,304`    |
| Controlled 2M-token sweep | bf16 KV cache                              |

Table 2: Configuration of the Kimi-K3 experiments.

ReWiND is enabled through `--speculative-config`. The table below describes the options that control
it:

| Option                          | Meaning                                                                                                                       |
| ------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| `draft_mode: "win_rebasing"`    | Turns on ReWiND: drafter windowing plus fixed RoPE re-basing.                                                                 |
| `draft_window`                  | The number of recent tokens $W$ the drafter attends to. We use 4096 for Kimi-K3 with DSpark.                                  |
| `draft_sinks`                   | Optional leading sink tokens. We use 0 in the Kimi-K3 runs.                                                                   |
| `draft_position_mode: "rebase"` | The explicit position-mode switch, which `draft_mode` sets automatically.                                                     |
| `draft_rope_max`                | Optional override for the drafter RoPE table length, useful for boundary tests.                                               |
| `kv_cache_dtype: "auto"`        | Keeps the draft KV cache unquantized, as required for exact in-place key rotation, even when the target uses an FP8 KV cache. |

Table 3: Speculative-configuration options for ReWiND.

### Commands

Serve Kimi-K3 across the eight GPUs with an FP8 target KV cache, a 4M-token context and ReWiND enabled
on the drafter:

```bash
vllm serve <KIMI_K3_CHECKPOINT> \
  --tensor-parallel-size 8 \
  --max-model-len 4194304 \
  --kv-cache-dtype fp8 \
  --speculative-config '{
    "method": "dspark",
    "model": "<KIMI_K3_DSPARK_DRAFTER_CHECKPOINT>",
    "num_speculative_tokens": 3,
    "draft_mode": "win_rebasing",
    "draft_window": 4096,
    "kv_cache_dtype": "auto"
  }' \
  --no-enable-prefix-caching
```

For the target-only baseline, serve the same target without `--speculative-config`. The experiment
index in `experiments/README.md` maps each table and figure in the paper to its target, drafter,
corpus, context range and settings. The repository also includes a ready-made harness for the Qwen3.5
comparison shown in Figure 5:

```bash
# One serving arm on one GPU.
TARGET=<QWEN3_5_35B_A3B_PATH> \
EAGLE3=<QWEN3_5_EAGLE3_PATH> \
ARM=ours GPU=0 PORT=8540 \
  bash experiments/qwen35_35b/serve.sh

# Or let a worker claim jobs from experiments/qwen35_35b/jobs.txt.
PROMPTS=<PROMPT_DIR> LCD_RESULTS=<RESULT_DIR> \
  bash experiments/qwen35_35b/worker.sh 0
```

## Summary

In this blog you explored how ReWiND makes long-context speculative decoding work with existing
short-context drafters. For target-conditioned drafters, the target has already done the full-context
work before the drafter sees its features, so the drafter can remain local as long as the verifier
remains full-context. The recipe is small: keep the target full-context, window the drafter so that its
cost does not grow with the context length, and re-base its rotary indices so that it only evaluates
positions inside its trained table while preserving relative offsets.

On Kimi-K3, ReWiND lets frozen DSpark drafters trained at 4k–16k tokens reach up to 2.60× decode
speedup at 4M tokens on a single AMD Instinct MI355X node. Removing the window makes the drafter too
expensive, removing re-basing makes acceptance collapse at the table boundary, and keeping both lets
existing short-context drafters serve long-context targets.

Now try it on your own long-context workload. Apply the vLLM patch, enable `win_rebasing` in your
speculative configuration, and compare the speedup against target-only decoding at your context
lengths. Table 2 and the serving command in the Reproducing the Headline Experiment section give the
full configuration of the Kimi-K3 runs at 4M tokens. Watch for follow-up posts on
[ROCm Blogs](https://rocm.blogs.amd.com/).

(appendix-math-and-implementation-details)=

## Appendix: Math and Implementation Details

### Mean Accepted Length

In one speculative round, the drafter proposes $K$ tokens and the target verifies them in parallel. The
mean accepted length is:

$$
\mathrm{MAL} = 1 + \text{accepted draft tokens per round}.
$$

The extra $1$ is the target token emitted after verification: either the correction token after the
first rejection, or the bonus token when all $K$ proposals are accepted.

### Windowed Drafting

At decode step $t$, the target predicts from the full prefix:

$$
p(\cdot \mid x_1,\ldots,x_t).
$$

The drafter, however, only attends over the most recent $W$ positions:

$$
\{x_{t-W+1},\ldots,x_t\}.
$$

The target verifies every draft against the full prefix, so the output rule of the target is
unchanged.

### Rotary Index Re-Basing

Windowing makes the visible distances small, $|n-m| \le W$, but a rotary implementation often indexes a
finite table using the absolute position. At a true position of $m=2{,}000{,}000$, a short-context
drafter may be asked to evaluate a table row it does not have. RoPE offers a clean way out[^24]. For
a query at position $m$ and a key at position $n$:

$$
\begin{aligned}
\langle R(m)\mathbf{q}_m, R(n)\mathbf{k}_n\rangle
&= \mathbf{q}_m^\top R(m)^\top R(n)\mathbf{k}_n \\
&= \mathbf{q}_m^\top R(-m)R(n)\mathbf{k}_n \\
&= \mathbf{q}_m^\top R(n-m)\mathbf{k}_n.
\end{aligned}
$$

The score depends on the relative offset $n-m$, not on the absolute positions separately, so shifting
the query and all visible keys by the same constant leaves the attention scores unchanged. ReWiND keeps
an offset $o$ and assigns the drafter index $\tilde m = m-o$. For any visible key $n$:

$$
\tilde n - \tilde m = (n-o)-(m-o)=n-m.
$$

### Rotating Cached Keys at the Table Boundary

When the next query would reach the end of the table, moving only the query back would break its
offsets to the cached keys. Instead, ReWiND moves the whole visible window together:

$$
\mathbf{k}_j \leftarrow R(-\delta)\mathbf{k}_j,\qquad
o \leftarrow o+\delta,\qquad
\delta=P_{\max}-W.
$$

This rotates the $W$ cached keys back to the start of the table in one step, and every relative offset
remains exact. The operation happens once every $P_{\max}-W$ generated tokens, so for $W=4096$ and
$P_{\max}=1{,}048{,}576$ the amortized rotary work is about 0.4%. Because the keys are rotated in place,
the draft KV cache must stay unquantized; the `kv_cache_dtype: "auto"` option keeps it that way even
when the target uses an FP8 KV cache.

### Cost of the Position Schemes

The valid position schemes compared in the results reach the same acceptance, because they preserve the
same in-window relative offsets and therefore give the same attention scores in exact arithmetic. Their
system costs differ. An extended RoPE table grows with the context. Cache-relative positions re-rotate
the window every step, adding about 10% to drafter time in our implementation. Re-basing uses the
shipped table and shifts the window only at the table end, adding about 1% to drafter time.

## Citation

If you use ReWiND or build on the paper, please cite:

```bibtex
@article{jafari2026longcontext,
  title   = {Long-Context Drafting Does Not Require Long-Context Drafters},
  author  = {Jafari, Aref and Bhatia, Vansh and Qin, Matt and Dutta Chowdhury, Subhajit and Lee, Ben and Appia, Vikram and Ghodsi, Ali and Rezagholizadeh, Mehdi},
  journal = {arXiv preprint arXiv:2610.20865},
  year    = {2026}
}
```

## Additional Resources

- **Paper:** [Long-Context Drafting Does Not Require Long-Context Drafters](https://arxiv.org/abs/2610.20865)
- **Code:** [AMD-AGI/ReWiND](https://github.com/AMD-AGI/ReWiND), with the vLLM patch, tests and experiment harnesses
- **Serving engine:** [vLLM](https://github.com/vllm-project/vllm) and the [`vllm/vllm-openai-rocm`](https://hub.docker.com/r/vllm/vllm-openai-rocm) image on Docker Hub
- **Related ROCm Blogs:** [Accelerating Large-Scale LLM Inference on AMD Instinct™ MI350X/MI355X with Eagle3 and AMD Quark](https://rocm.blogs.amd.com/artificial-intelligence/eagle3-speculative-decoding/README.html) and [DFlash Speculative Decoding on AMD Instinct MI355X](https://rocm.blogs.amd.com/artificial-intelligence/dflash-on-MI355x/README.html)

[^1]: Measurements by AMD on one node of eight AMD Instinct MI355X GPUs with tensor parallelism 8, using vLLM v0.34.0 with the ReWiND patch. The 4M-token sweep used Kimi-K3 with the Inferact and RadixArk DSpark drafters, EOS-stopped PG19 continuations, greedy decoding, batch size 1, $K=3$, $W=4096$, $n=5$, an FP8 KV cache and a maximum model length of 4,194,304 tokens. The controlled 2M-token sweep used the same setup with a bf16 KV cache, decode-phase counters and paired target-only baselines. Server manufacturers may vary configurations, yielding different results. Performance may vary based on driver versions, engine build, graph-capture settings and serving-stack patches.

[^2]: Jafari, A., Bhatia, V., Qin, M., Dutta Chowdhury, S., Lee, B., Appia, V., Ghodsi, A., and Rezagholizadeh, M. "Long-Context Drafting Does Not Require Long-Context Drafters." [arXiv:2610.20865](https://arxiv.org/abs/2610.20865) (2026).

[^3]: Leviathan, Y., Kalman, M., and Matias, Y. "Fast inference from transformers via speculative decoding." ICML (2023).

[^4]: Chen, C., Borgeaud, S., Irving, G., Lespiau, J.-B., Sifre, L., and Jumper, J. "Accelerating large language model decoding with speculative sampling." [arXiv:2302.01318](https://arxiv.org/abs/2302.01318) (2023).

[^5]: Kimi Team. "Kimi K3: Open frontier intelligence." [arXiv:2607.24653](https://arxiv.org/abs/2607.24653) (2026).

[^6]: Cheng, X., Yu, X., Shao, C., Li, J., Xiong, Y., Qian, Y., et al. "DSpark: Confidence-scheduled speculative decoding with semi-autoregressive generation." [arXiv:2607.05147](https://arxiv.org/abs/2607.05147) (2026).

[^7]: Li, Y., Wei, F., Zhang, C., and Zhang, H. "EAGLE-3: Scaling up inference acceleration of large language models via training-time test." NeurIPS (2025).

[^8]: Yang, P., Du, C., Zhang, F., Wang, H., Pang, T., Du, C., and An, B. "LongSpec: Long-context lossless speculative decoding with efficient drafting and verification." ACL (2026).

[^9]: Lee et al. "OWL: Overcoming Window Length-Dependence in Speculative Decoding for Long-Context Inputs." [arXiv:2510.07535](https://arxiv.org/abs/2510.07535) (2025).

[^10]: Tan, Z., Zhang, X., Hu, C., Peng, J., and Xia, K. "SpecPV: Improving self-speculative decoding for long-context generation via partial verification." [arXiv:2512.02337](https://arxiv.org/abs/2512.02337) (2025).

[^11]: Kumar, S., Sanghavi, S., and Das, A. "Test-Time Speculation." NeurIPS (2026).

[^12]: Valliappan, A. "Windowed-MTP: Removing the full-context draft-KV tax at million-token context." [arXiv:2607.21535](https://arxiv.org/abs/2607.21535) (2026).

[^13]: Li, Y., Wei, F., Zhang, C., and Zhang, H. "EAGLE: Speculative sampling requires rethinking feature uncertainty." ICML (2024).

[^14]: Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H., and Stoica, I. "Efficient memory management for large language model serving with PagedAttention." SOSP (2023).

[^15]: Inferact. "Kimi-K3-DSpark: an MLA-native DSpark draft model for Kimi-K3." Hugging Face model repository (2026).

[^16]: RadixArk. "Kimi-K3-DSpark: a DSpark speculator for Kimi-K3 with GQA draft layers." Hugging Face model repository (2026).

[^17]: Rae, J. W., Potapenko, A., Jayakumar, S. M., Hillier, C., and Lillicrap, T. P. "Compressive transformers for long-range sequence modelling." ICLR (2020).

[^18]: Xiao, G., Tian, Y., Chen, B., Han, S., and Lewis, M. "Efficient streaming language models with attention sinks." ICLR (2024).

[^19]: Yang, A., Yu, B., Li, C., Liu, D., Huang, F., et al. "Qwen2.5-1M technical report." [arXiv:2501.15383](https://arxiv.org/abs/2501.15383) (2025).

[^20]: Lai, X., Xu, W., Yang, Y., Chen, Q., Xu, Y., Zeng, L., Li, X., et al. "MiniMax sparse attention." [arXiv:2606.13392](https://arxiv.org/abs/2606.13392) (2026).

[^21]: Eldenk, D., Mohapatra, P., Comlek, Y., Oktay, K., Zhang, H., and Xia, S. "Attention drift: What autoregressive speculative decoding models learn." [arXiv:2605.09992](https://arxiv.org/abs/2605.09992) (2026).

[^22]: Hsieh, C.-P., Sun, S., Kriman, S., Acharya, S., Rekesh, D., Jia, F., Yang, Z., and Ginsburg, B. "RULER: What's the real context size of your long-context language models?" COLM (2024).

[^23]: Sadhukhan, R., Chen, J., Chen, Z., Tiwari, V., Lai, R., Shi, J., Yen, I. E.-H., May, A., Chen, T., and Chen, B. "MagicDec: Breaking the latency-throughput tradeoff for long context generation with speculative decoding." ICLR (2025).

[^24]: Su, J., Ahmed, M., Lu, Y., Pan, S., Bo, W., and Liu, Y. "RoFormer: Enhanced transformer with rotary position embedding." Neurocomputing (2024).

## Disclaimers

The information presented in this document is for informational purposes only and may contain technical inaccuracies, omissions, and typographical errors. The information contained herein is subject to change and may be rendered inaccurate for many reasons, including but not limited to product and roadmap changes, component and motherboard version changes, new model and/or product releases, product differences between differing manufacturers, software changes, BIOS flashes, firmware upgrades, or the like. Any computer system has risks of security vulnerabilities that cannot be completely prevented or mitigated. AMD assumes no obligation to update or otherwise correct or revise this information. However, AMD reserves the right to revise this information and to make changes from time to time to the content hereof without obligation of AMD to notify any person of such revisions or changes. THIS INFORMATION IS PROVIDED ‘AS IS.” AMD MAKES NO REPRESENTATIONS OR WARRANTIES WITH RESPECT TO THE CONTENTS HEREOF AND ASSUMES NO RESPONSIBILITY FOR ANY INACCURACIES, ERRORS, OR OMISSIONS THAT MAY APPEAR IN THIS INFORMATION. AMD SPECIFICALLY DISCLAIMS ANY IMPLIED WARRANTIES OF NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR ANY PARTICULAR PURPOSE. IN NO EVENT WILL AMD BE LIABLE TO ANY PERSON FOR ANY RELIANCE, DIRECT, INDIRECT, SPECIAL, OR OTHER CONSEQUENTIAL DAMAGES ARISING FROM THE USE OF ANY INFORMATION CONTAINED HEREIN, EVEN IF AMD IS EXPRESSLY ADVISED OF THE POSSIBILITY OF SUCH DAMAGES. AMD, the AMD Arrow logo, Instinct, ROCm, and combinations thereof are trademarks of Advanced Micro Devices, Inc. Other product names used in this publication are for identification purposes only and may be trademarks of their respective companies. © 2026 Advanced Micro Devices, Inc. All rights reserved

Third-party content is licensed to you directly by the third party that owns the
content and is not licensed to you by AMD. ALL LINKED THIRD-PARTY CONTENT IS
PROVIDED "AS IS" WITHOUT A WARRANTY OF ANY KIND. USE OF SUCH THIRD-PARTY CONTENT
IS DONE AT YOUR SOLE DISCRETION AND UNDER NO CIRCUMSTANCES WILL AMD BE LIABLE TO
YOU FOR ANY THIRD-PARTY CONTENT. YOU ASSUME ALL RISK AND ARE SOLELY RESPONSIBLE
FOR ANY DAMAGES THAT MAY ARISE FROM YOUR USE OF THIRD-PARTY CONTENT.
