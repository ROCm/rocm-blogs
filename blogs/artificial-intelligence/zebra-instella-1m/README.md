---
blogpost: true
blog_title: "Zebra-Instella-1M: Million-Token Context for Upcycled Hybrid MoE Models on AMD Instinct™ MI355X GPUs"
date: "18 Dec 2026"
author: "Vansh Bhatia, Aref Jafari, Mehdi Rezagholizadeh, Vikram Appia, Zhenyu Gu, Emad Barsoum"
thumbnail: 'zebra-instella-million-token-thumbnail.png'
tags: "LLM, PyTorch, AI/ML, Fine-Tuning"
category: "Applications & models"
target_audience: "AI researchers, AI developers and engineers training or serving long-context LLMs"
key_value_propositions: "Upcycle Instella-MoE-16B-A3B into MLA and Gated DeltaNet hybrids that reach a 1M-token context on AMD Instinct MI355X GPUs, with NoPE hybrids leading RULER at 1M and faster, leaner serving in vLLM"
language: English
myst:
    html_meta:
        "author": "Vansh Bhatia, Aref Jafari, Mehdi Rezagholizadeh, Vikram Appia, Zhenyu Gu, Emad Barsoum"
        "description lang=en": "Extend upcycled hybrid MoE models to 1M-token context on AMD Instinct MI355X GPUs, with four open Zebra-Instella checkpoints and recipes."
        "keywords": "rocm, hybrid models, long context, 1M context, instella-moe, MLA, gated deltanet, NoPE, context parallelism, vllm, MI355X"
        "property=og:locale": "en_US"
        "vertical": "AI"
        "amd_category": "Developer Resources"
        "amd_asset_type": "Blog"
        "amd_technical_blog_type": "Applications and Models"
        "amd_blog_hardware_platforms": "Instinct GPUs"
        "amd_blog_development_tools": "ROCm Software, Open-Source Tools"
        "amd_blog_applications": "AI Training, AI Inference, Generative AI"
        "amd_blog_topic_categories": "AI & Intelligent Systems"
        "amd_blog_authors": "Vansh Bhatia, Aref Jafari, Mehdi Rezagholizadeh, Vikram Appia, Zhenyu Gu, Emad Barsoum"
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

# Zebra-Instella-1M: Million-Token Context for Upcycled Hybrid MoE Models on AMD Instinct™ MI355X GPUs

In this blog you will learn how to extend an upcycled hybrid mixture-of-experts (MoE) model to a
context of one million tokens on AMD Instinct™ MI355X GPUs. You will see how the Zebra pipeline takes the pretrained Instella-MoE-16B-A3B Transformer[^1] and turns it into hybrids that keep Multi-head Latent
Attention (MLA)[^2] in 14 or 7 of its 27 layers and use Gated DeltaNet (GDN)[^3] everywhere else, how one
1M-token sequence is split across eight GPUs with context parallelism, and how a hybrid with no
positional encoding (NoPE) and two small inference-time adjustments goes further than scaling rotary
position embeddings (RoPE)[^4]. You also get the four released checkpoints, the exact configuration
behind each, and the numbers to compare against.

A single 500-step training stage at 1M tokens raises RULER[^5] at 1M by 12 to 30 points over each
starting checkpoint, while short-context quality holds. The two NoPE hybrids, built with the
position-free upcycling recipe from our companion paper, Gordian[^6], score 57.0 and 53.6 on RULER at
1M, and in vLLM the 7-MLA hybrid generates 1.55× as many tokens per second as an all-MLA model of the
same size with eight 64K-token prompts[^7]. As you can see in the figure below, all four models
improve long-context retrieval while keeping or improving their math reasoning (left), and the
hybrids train, serve and fit in memory more efficiently than the all-MLA model (right):

```{figure} ./images/figure-1-overview.svg
:align: center
:alt: Long-context retrieval against math reasoning for the four released models, and efficiency gains of the hybrids over the all-MLA model
Figure 1: Left: RULER averaged over 4K, 16K, 64K, 256K and 1M against GSM8K 8-shot, for the four released models. Hollow markers are the starting checkpoints, and arrows lead to the models after the 1M stage. Circles are RoPE hybrids, stars NoPE hybrids; purple is the 7-MLA layout, blue the 14-MLA layout. Total training tokens for each model are in brackets. Right: gains of each layer layout over the all-MLA Instella-MoE-16B-A3B (dashed line) on AMD Instinct MI355X GPUs: training speed is the inverse of the median 1M step time (Table 3); output throughput uses eight 64K-token prompts in vLLM, with the 14-MLA bar at the mid-point of its RoPE and NoPE hybrids; prefill speed is the inverse of the time to first token for one 1M-token prompt; and capacity is the number of 64K-token requests that fit in GPU memory (Table 7).
```

## Why Hybrid Models for Million-Token Context

A million tokens is roughly a dozen novels, a mid-sized code repository, or a long-running agent's entire working memory. Reading that much text is no longer exotic, but it is still expensive: an attention model keeps keys and values for every token in every layer, so the KV cache, the prefill time, and the per-token decode cost all grow with the context. Hybrid models that replace most attention layers with a linear-recurrent block are the usual answer, and in our earlier work on Zebra-Llama[^8] and Zebra-HyLo[^9] we showed that such hybrids do not have to be pretrained from scratch. They can be *upcycled* from an existing Transformer and then trained for long context.

This post takes that recipe to a 16B mixture-of-experts (MoE) model and to 1,048,576 tokens. We start from **Instella-MoE-16B-A3B**[^1], AMD's fully open MoE language model with 2.8B active parameters per token, and upcycle it into hybrids that keep its Multi-head Latent Attention (MLA)[^2] in 14 or 7 of its 27 layers and use Gated DeltaNet (GDN)[^3] everywhere else. Each hybrid comes in two versions: one that keeps rotary position embeddings (RoPE)[^4] and one with no positional encoding at all (NoPE), built with the position-free upcycling recipe from our companion paper, Gordian[^6]. All four go through the same 1M-token stage on two nodes of eight AMD Instinct™ MI355X GPUs.

Instella-MoE-16B-A3B already uses MLA, which caches a low-rank latent per token instead of full keys and values[^2]. That makes each attention layer cheap, but at 1M tokens 27 of them still add up.

The Zebra hybrids replace most of those layers with Gated DeltaNet[^3], a linear-recurrent block with a gated delta-rule update. A GDN layer keeps a fixed-size state per head, so its memory does not grow with the context, and its compute is linear in sequence length. The MLA layers that remain give exact token-to-token retrieval, which a fixed-size state cannot guarantee.

Only the token mixer changes. The MoE MLPs, the router and the norms are Instella-MoE's, copied verbatim, so the expert weights, most of the 16B parameters, never need to be relearned. Table 1 lists the layers that keep MLA in each model.

## The Released Models

All four checkpoints share Instella-MoE-16B-A3B's body: 27 layers, MoE MLPs with 64 routed and 2 shared experts (6 routed experts active per token), and 2.8B active parameters per token. They differ in which layers keep MLA and in positional encoding. "KV cache" is the share of an all-MLA model's KV cache the hybrid keeps at the same sequence length; GDN layers keep a fixed-size state instead.

| Model                                                                                                                           | Layers          | MLA at layers                                       | Positions      | Starting checkpoint        | RULER at 1M | KV cache |
| ------------------------------------------------------------------------------------------------------------------------------- | --------------- | --------------------------------------------------- | -------------- | -------------------------- | ----------: | -------: |
| [`Zebra-Instella-MoE-Base-7MLA20GDN-1M`](https://huggingface.co/amd/Zebra-Instella-MoE-Base-7MLA20GDN-1M)                       | 7 MLA + 20 GDN  | 1, 10, 14, 15, 21, 22, 24                           | RoPE, YaRN 256 | the 7-MLA 256K hybrid      |        27.8 |      26% |
| [`Zebra-Instella-MoE-Base-14MLA13GDN-1M-From64K`](https://huggingface.co/amd/Zebra-Instella-MoE-Base-14MLA13GDN-1M-From64K)     | 14 MLA + 13 GDN | 0, 1, 2, 4, 6, 10, 11, 13, 14, 15, 17, 21, 22, 24   | RoPE, YaRN 256 | the 14-MLA 64K hybrid      |        34.9 |      52% |
| [`Zebra-Instella-MoE-Base-7MLA20GDN-NoPE-1M-GDN4`](https://huggingface.co/amd/Zebra-Instella-MoE-Base-7MLA20GDN-NoPE-1M-GDN4)   | 7 MLA + 20 GDN  | 4, 10, 14, 15, 21, 22, 24                           | NoPE           | the 7-MLA NoPE 64K hybrid  |    **57.0** |      26% |
| [`Zebra-Instella-MoE-Base-14MLA13GDN-NoPE-1M-GDN4`](https://huggingface.co/amd/Zebra-Instella-MoE-Base-14MLA13GDN-NoPE-1M-GDN4) | 14 MLA + 13 GDN | 4, 6, 8, 10, 11, 13, 14, 15, 16, 17, 18, 21, 22, 24 | NoPE           | the 14-MLA NoPE 64K hybrid |        53.6 |      52% |

Table 1: The four 1M checkpoints: for each attention budget (26% and 52% of the KV cache), the RoPE and the NoPE hybrid with the best RULER scores. All are base models (not instruction-tuned) in bfloat16, with the MoE router biases in float32.

Names follow the Zebra convention: `14MLA13GDN` is 14 MLA layers plus 13 GDN layers, and the suffix gives the trained context. `-From64K` marks the RoPE hybrid that went from 64K straight to the 1M stage. `GDN4` marks the NoPE layout in which layers 0-3 are all GDN, so that the first attention layer sits above four GDN layers (see the NoPE section).

RULER at 1M uses 50 samples per task, so each 1M average has a standard error of about 2 points.

### Which Model to Use

- **For the longest contexts:** [`Zebra-Instella-MoE-Base-7MLA20GDN-NoPE-1M-GDN4`](https://huggingface.co/amd/Zebra-Instella-MoE-Base-7MLA20GDN-NoPE-1M-GDN4), with the highest RULER at 1M and the smallest KV cache.
- **For a balance across lengths:** [`Zebra-Instella-MoE-Base-14MLA13GDN-NoPE-1M-GDN4`](https://huggingface.co/amd/Zebra-Instella-MoE-Base-14MLA13GDN-NoPE-1M-GDN4), the highest at 256K (68.0) and within 3.4 points of the best released model at every length.
- **For contexts up to 64K:** [`Zebra-Instella-MoE-Base-14MLA13GDN-1M-From64K`](https://huggingface.co/amd/Zebra-Instella-MoE-Base-14MLA13GDN-1M-From64K), the highest on RULER from 4K to 64K and on LongBench.

Both NoPE models need the two inference settings described in the Getting Started section.

Each checkpoint ships with its modeling code in `code/` and a `hybrid_config.json` that records the layer plan, so it loads without you having to describe its architecture. The models are released under Instella-MoE's ResearchRAIL license; part of the hybrids' distillation data (ChatQA2-Long-SFT[^10]) is non-commercial, so treat them as research artifacts.

## How the Models Are Built

Each 1M model is the last stage of a pipeline that starts from the pretrained Instella-MoE. Stages 1 to 3 are the Zebra-HyLo recipe[^9], with RoPE removed in stage 2 for the NoPE models[^6]; stages 4 and 5 are used only by the 7-MLA RoPE model; stage 6 is the subject of this post.

| Stage                  | What happens                                                                                                                                                                              | Context | Tokens | Models     |
| ---------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------: | -----: | ---------- |
| 1. Enhanced-ILD        | All 27 layers become GDN, initialized from Instella-MoE's attention weights; each GDN mixer is trained to match its attention layer's output (layer-wise L2 distillation)                 |      2K |  ~1.3B | all        |
| 2. KL distillation     | The chosen layers are restored to MLA, and the whole hybrid is distilled end to end from Instella-MoE's next-token distribution. NoPE models drop RoPE during the first 30% of this stage |      8K |  ~9.8B | all        |
| 3. KL distillation     | The same distillation on long documents (ProLong-64K[^11]) plus the stage-2 mix                                                                                                           |     64K |  ~1.8B | all        |
| 4. Next-token training | Plain cross-entropy on long documents                                                                                                                                                     |    128K |  ~2.4B | 7-MLA RoPE |
| 5. Next-token training | The same at 256K, on different ProLong-512K documents                                                                                                                                     |    256K |  ~2.4B | 7-MLA RoPE |
| 6. **1M stage**        | Next-token training at 1,048,576 tokens (below)                                                                                                                                           |      1M |  ~2.1B | all        |

Table 2: The pipeline: about 15B tokens for the three models that go from 64K to 1M, and about 20B for the 7-MLA RoPE model.

### The 1M Stage

The 1M stage is deliberately simple, and it is identical for all four models, which see the same data in the same order:

- **Length.** Straight to 1,048,576 tokens, no intermediate lengths. RoPE models use YaRN[^12] with factor 256 over the original 4,096 positions.
- **Steps.** 500 steps of 4 sequences of 1M tokens (4.2M tokens per step). Every 12th step is instead a short step of 1,024 sequences of 4K tokens, the same token count. About 2.1B tokens in total.
- **Long data.** ProLong-512K[^11] documents, re-tokenized with the Instella tokenizer and packed to 1M:
  - books 33%, code repositories 33% and textbooks 2%;
  - 32% short web and domain text (FineWeb-Edu[^13], Wikipedia, Stack Exchange, OpenWebMath[^14], arXiv), also packed to 1M.

  There is no cross-document attention mask.
- **Short data.** 53% math SFT text (OpenMathInstruct-2[^15], OpenR1-Math[^16], OpenThoughts[^17]), flattened to plain text with loss on every token, and 47% pretraining text from the same sources as the long data.
- **Optimizer.** AdamW (0.9, 0.95), weight decay 0.1, gradient clipping 1.0. The learning rate warms up over 10 steps to 1e-5, stays constant, and decays linearly to 1e-6 over the last 15% of steps.
- **Precision.** bfloat16 compute with float32 gradient reduction and activation checkpointing on every layer.

Going straight to the target length with the RoPE scale set for it follows UltraLong[^18]. Mixing short steps into long-context training, and the choice of long data, follow ProLong[^11].

## NoPE: Dropping Positions Instead of Stretching Them

RoPE models need their rotary frequencies rescaled (YaRN) to reach lengths they never saw, and the best factor changes with the length. A NoPE hybrid has nothing to extrapolate: Transformers without positional encoding still learn token order[^19][^20], and in a hybrid the recurrent GDN layers carry it. Upcycled NoPE hybrids used to break past their trained length[^9]; our companion paper, Gordian[^6], shows why and how to fix it. We use its recipe:

- **Drop RoPE early.** In stage 2, each step runs without RoPE with a probability that rises from 0 to 1 over the first 30% of steps. The teacher keeps RoPE.
- **Memory floor.** Past 64K, the GDN layers below the first attention layer (layers 0-3 in the GDN4 layout) are kept from remembering much more than 16K tokens back.
- **Attention temperature.** Past 64K, each MLA query at position $n$ has its logits scaled by $t(n) = (0.1 \ln(n/T) + 1)^2$, with $T$ = 64K, YaRN's attention scale[^12] computed per token.

The floor and the temperature are training-free and change nothing up to 64K. We also keep them on during the 1M stage, so the models train as they are evaluated.

## Training a Million Tokens on One Node

The training code is based on the Zebra-Llama codebase in the [AMD-Hybrid-Models](https://github.com/AMD-AGI/AMD-Hybrid-Models) repository. The activations of a 1M-token sequence are too large for one GPU, so each node treats its eight GPUs as one context-parallel group:

- **FSDP2 inside a node.** Parameters, gradients and optimizer state are sharded over the eight GPUs[^21].
- **Context parallelism.** Each 1M sequence is split into eight contiguous 128K slices, one per GPU.
  - MLA layers attend over the full sequence through Ulysses all-to-all[^22]: heads are redistributed so each GPU computes full-length attention for a subset of heads.
  - GDN layers pass their recurrent state from one slice to the next with flash-linear-attention's context-parallel kernels[^23].
- **Nodes as replicas.** Each node is a full data-parallel replica processing its own 1M sequences. Gradients are averaged across nodes once per step, and a parameter checksum verifies every step that the replicas still agree. The global batch is fixed in sequences, so a run can resume on a different number of nodes without changing the optimization.

We trained each model on two nodes of eight MI355X GPUs. Step time scales with the number of attention layers; GDN costs little even at 1M:

| Layers                                | 1M step time | 4K step time |
| ------------------------------------- | -----------: | -----------: |
| 27 MLA (all-attention, for reference) |        1.00× |        1.00× |
| 14 MLA + 13 GDN                       |        0.55× |        0.94× |
| 7 MLA + 20 GDN                        |        0.32× |        1.00× |

Table 3: Median step time on the same two MI355X nodes, relative to the same model with all 27 layers MLA. NoPE and RoPE hybrids with the same layer counts step at the same speed.

At 1M, a 14-MLA step takes 0.55× the time of an all-MLA step and a 7-MLA step 0.32×, while the short 4K steps take about the same time for every layout.

The same recipe and starting checkpoint as `14MLA13GDN-1M-From64K`, trained earlier on AMD Instinct MI300X GPUs, scored 74.5 / 67.4 / 30.0 on RULER at 64K / 256K / 1M at step 175 of 500. The released MI355X checkpoint scores 73.9 / 67.0 / 34.9: within noise up to 256K, and higher at 1M after the remaining 325 steps.

## Getting Started

Each checkpoint ships with the modeling code it needs. The hybrid layer types are not part of `transformers`, so load the checkpoints with the bundled `HybridModelWrapper`:

```python
import sys, torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

repo = "amd/Zebra-Instella-MoE-Base-7MLA20GDN-NoPE-1M-GDN4"
path = snapshot_download(repo)
sys.path.insert(0, f"{path}/code")
from hybrid.hybrid_wrapper import HybridModelWrapper
from hybrid.ss_extend import install_clamp, install_ss

model = HybridModelWrapper.from_pretrained(path, torch_dtype=torch.bfloat16).cuda().eval()
tokenizer = AutoTokenizer.from_pretrained(path)

# NoPE models only: the two long-context settings they were trained with
install_ss(model.model, 65536, temp=True, stretch=False)               # attention temperature past 64K
install_clamp(model.model, 65536, 4, scope="early", mode="floor")      # memory floor on GDN layers 0-3

prompt = open("long_document.txt").read() + "\n\nQuestion: Who wrote the letter in chapter 3?\nAnswer:"
input_ids = tokenizer(prompt, return_tensors="pt").input_ids.cuda()
out = model.generate(input_ids, max_new_tokens=64, do_sample=False,
                     eos_token_id=tokenizer.eos_token_id,
                     stop_strings=["<doc>", "\n"], tokenizer=tokenizer)
print(tokenizer.decode(out[0][input_ids.shape[1]:], skip_special_tokens=True))
```

The RoPE models load at their trained YaRN factor 256 from `hybrid_config.json` and need no extra settings. These are base models: plain-text prompts are their native format, and every number in this post uses them.

**Stop at `<doc>`.** The 1M packing joins documents with the plain-text separator `<doc>` rather than an end-of-sequence token. The trained models learned it: they end a document by writing `<doc>` and then start an unrelated one. Pass `"<doc>"` in `stop_strings` as above, or cut the output at the first `<doc>`.

**Stop short answers yourself.** Like other base models, these do not end a short answer on their own; they answer and then keep writing until the token limit. For short answers, add `"\n"` to `stop_strings` as above or keep `max_new_tokens` small. For long-form output, drop the `"\n"`.

## Results

All numbers are measured on AMD Instinct MI355X GPUs in bfloat16 with BOS added to every prompt. Evaluations use the EleutherAI lm-evaluation-harness[^24], with its RULER tasks patched to run past 128K; NoPE models are evaluated with the attention temperature and memory floor applied.

- **RULER** is the 13-task average, with 100 samples per task at 4K-256K and 50 at 1M, so a 1M average has a standard error of about 2 points.
- **Trained models** are evaluated with the settings they were trained with: YaRN 256 for RoPE, temperature and floor for NoPE.
- **Each starting checkpoint** is evaluated at the better of its own YaRN factor and 256 at every length, which is the stricter baseline.

### RULER

| Model                             |       4K |      16K |      64K |     256K |       1M |
| --------------------------------- | -------: | -------: | -------: | -------: | -------: |
| 7MLA20GDN, start (256K)           |     88.7 |     77.3 |     62.5 |     53.0 |     15.9 |
| 7MLA20GDN-1M                      |     87.4 |     75.5 |     65.2 |     54.2 |     27.8 |
| 14MLA13GDN, start (64K)           |     91.9 |     81.0 |     65.3 |     43.2 |      5.0 |
| 14MLA13GDN-1M-From64K             | **89.9** | **82.5** | **73.9** |     67.0 |     34.9 |
| 7MLA20GDN NoPE GDN4, start (64K)  |     88.7 |     76.9 |     55.6 |     49.2 |     44.8 |
| 7MLA20GDN-NoPE-1M-GDN4            |     89.1 |     80.3 |     67.3 |     67.0 | **57.0** |
| 14MLA13GDN NoPE GDN4, start (64K) |     88.3 |     77.5 |     58.5 |     53.5 |     40.0 |
| 14MLA13GDN-NoPE-1M-GDN4           |     89.1 |     81.9 |     72.1 | **68.0** |     53.6 |

Table 4: RULER before and after the 1M stage. Bold: the best trained model per length.

The figure below plots the same RULER scores across all five lengths:

```{figure} ./images/figure-2-ruler-before-after.svg
:align: center
:alt: RULER before and after the 1M stage
Figure 2: RULER (13-task average) from 4K to 1M for the four released models, at their starting checkpoints (left) and after the 1M stage (right). Before the stage, both RoPE hybrids fall off past the length they were trained at (64K or 256K). After it, all four hold up to 256K, and the two NoPE hybrids stay above 50 at 1M.
```

The next figure isolates the 1M column, where the gap between RoPE and NoPE is largest:

```{figure} ./images/figure-3-ruler-1m.svg
:align: center
:alt: RULER at 1M before and after the 1M stage
Figure 3: RULER at 1M for each released model, at its starting checkpoint (grey) and after the 1M stage.
```

What the table shows:

- **Every model gains at long context.** RULER at 1M rises by 12 to 30 points, and at 256K by up to 24 points (the 14-MLA RoPE hybrid, from 43.2 to 67.0).
- **NoPE leads at 1M.** With the same attention layers, the NoPE hybrid is 18.7 points ahead at 14 MLA layers and 29.2 at 7. Both NoPE hybrids start the 1M stage above where the RoPE hybrids finish.
- **Inside 64K, NoPE costs little.** The 14-MLA NoPE hybrid is within 1.8 points of the 14-MLA RoPE hybrid from 4K to 64K. The 7-MLA NoPE hybrid is 1.7 to 4.8 points ahead of the 7-MLA RoPE hybrid there.
- **With NoPE, 7 attention layers are enough.** The 7-MLA NoPE hybrid is within 5 points of the 14-MLA one at every length, and ahead at 1M (within noise). With RoPE, the 7-MLA hybrid trails the 14-MLA one by 7 to 13 points from 16K up.
- **Short context costs at most 2 points, and only for RoPE.** The RoPE models lose 1.3 to 2.0 points at 4K against their native-factor start; most of that is the YaRN factor itself. The NoPE models gain 0.4 and 0.8 points at 4K.

### LongBench

| Model                   | English (16 tasks) | All 21 tasks    | Single-doc QA   | Multi-doc QA    | Few-shot        | Synthetic      | Code            |
| ----------------------- | ------------------ | --------------- | --------------- | --------------- | --------------- | -------------- | --------------- |
| 7MLA20GDN-1M            | 30.3 → 32.0        | 29.0 → 30.5     | 23.3 → 26.0     | 20.8 → 27.8     | 57.6 → 57.2     | 6.2 → 4.3      | 42.8 → **43.5** |
| 14MLA13GDN-1M-From64K   | 34.1 → **38.1**    | 31.8 → **35.3** | 24.6 → 35.3     | 30.7 → **38.3** | 60.0 → 60.4     | 10.3 → **7.1** | 37.8 → 42.5     |
| 7MLA20GDN-NoPE-1M-GDN4  | 33.7 → 37.8        | 31.6 → 35.0     | 25.4 → **36.6** | 31.5 → 38.0     | 58.5 → 59.4     | 7.4 → 5.3      | 40.3 → 43.0     |
| 14MLA13GDN-NoPE-1M-GDN4 | 32.9 → 36.7        | 31.3 → 34.3     | 26.2 → 35.1     | 32.1 → 35.0     | 58.3 → **60.6** | 8.9 → 7.0      | 32.2 → 38.9     |

Table 5: LongBench v1[^25], starting checkpoint → after the 1M stage; all 21 tasks at up to 128K, so no prompt is truncated. Starting checkpoints use their native YaRN factor.

The figure below shows the English average for each model:

```{figure} ./images/figure-4-longbench.svg
:align: center
:alt: LongBench English before and after the 1M stage
Figure 4: LongBench English (16 tasks) for each released model, at its starting checkpoint (grey) and after the 1M stage.
```

LongBench contexts are mostly under 32K, so this is a test of realistic document QA rather than extreme length.

- **Gains.** The 1M stage adds 1.7 to 4.1 points on the English tasks for every model, mostly in single- and multi-document QA (+2.7 to +11.2).
- **Ranking.** The 14-MLA RoPE hybrid scores highest (38.1), closely followed by the 7-MLA NoPE hybrid (37.8). At 7 MLA layers, NoPE is 5.8 points ahead of RoPE.
- **Summarization** (not shown) stays within a point.
- **Synthetic tasks** (passage counting and retrieval) drop by 1.9 to 3.2 points. They need exact counting over about 10K tokens, the kind of work that relies on attention layers.

**Scoring.** lm-eval's LongBench tasks mostly generate with no stop sequence, so a base model's answer runs on to the token limit and the extra text dilutes the score. We therefore:

- score the short-answer QA and synthetic tasks on the first non-empty line, the way the few-shot tasks already stop;
- score code on its first line, as lm-eval already does;
- keep the full answer for summarization;
- cut every answer at the first `<doc>`.

### Other Evaluations

| Model                   | lm-eval avg (9 tasks) | GSM8K           |
| ----------------------- | --------------------- | --------------- |
| 7MLA20GDN-1M            | 59.8 → 60.4           | 66.6 → 73.0     |
| 14MLA13GDN-1M-From64K   | 61.3 → 61.2           | 71.9 → **74.0** |
| 7MLA20GDN-NoPE-1M-GDN4  | 61.2 → **61.3**       | 68.8 → 70.1     |
| 14MLA13GDN-NoPE-1M-GDN4 | 61.1 → 61.2           | 69.8 → 71.0     |

Table 6: Starting checkpoint → after the 1M stage.

- **lm-eval** is 0-shot accuracy averaged over MMLU, ARC-Challenge, ARC-Easy, HellaSwag, OpenBookQA, PIQA, PubMedQA, RACE and WinoGrande.
- **GSM8K**[^26] is 8-shot, flexible-extract.
- None of these use a chat template.

The 1M stage leaves general knowledge and commonsense where they were (-0.1 to +0.6 points). It improves GSM8K by 1.2 to 6.4 points, which we attribute to the math text in the 4K steps.

### Inference at Long Context

We serve the models in vLLM[^27] through an out-of-tree plugin built on the AMD-Hybrid-Models codebase, on the latest AMD vLLM image for ROCm, with HIP graphs and torch.compile.

- **Kernels.** The plugin only uses kernels that already ship with vLLM and AITER[^28]: MLA attention, GDN and fused MoE.
- **Weights.** It reads the released checkpoints directly, with no weight conversion.
- **Correctness.** Its outputs match our Hugging Face implementation to bfloat16 rounding: the loss on a 20K-token prompt agrees to about 0.001.

The figure below compares serving speed and capacity against the all-MLA model[^7]:

```{figure} ./images/figure-5-inference-vllm.svg
:align: center
:alt: Inference in vLLM
Figure 5: Serving in vLLM on one MI355X GPU, relative to the all-MLA model (dashed line, 1.00×). Left: output throughput for 8 or 64 requests sent together. Middle: time to first token for one request, from 128K to 1M tokens. Right: how many 64K-token requests fit in GPU memory. The 14-MLA bars show the mid-point and range of its RoPE and NoPE hybrids.
```

| Workload                            | Metric                     | 14 MLA + 13 GDN | 7 MLA + 20 GDN |
| ----------------------------------- | -------------------------- | --------------: | -------------: |
| 8 requests × 4K                     | Output throughput          |      1.14-1.15× |      **1.20×** |
| 8 requests × 64K                    | Output throughput          |      1.27-1.32× |      **1.55×** |
| 8 requests × 64K                    | Time per output token      |      0.76-0.80× |      **0.66×** |
| 8 requests × 64K                    | Time to first token (mean) |           0.75× |      **0.62×** |
| 64 requests × 64K                   | Output throughput          |      1.39-1.42× |      **1.77×** |
| 8 requests × 128K                   | Output throughput          |      1.47-1.50× |      **1.95×** |
| 1 request × 1M                      | Time to first token        |           0.58× |      **0.31×** |
| 1 request × 1M                      | Time per output token      |           0.67× |      **0.49×** |
| 64K requests that fit in GPU memory |                            |            1.9× |      **3.75×** |

Table 7: vLLM on one MI355X GPU per model, relative to the all-MLA Instella-MoE-16B-A3B.

- **Precision and cache.** bfloat16 weights, fp32 GDN state, prefix caching off.
- **Requests.** Random-token prompts sent together, each generating 1,024 new tokens (256 for the single 1M request). Each value is the median of 2-5 repeats; the 1M runs are single runs.
- **Which checkpoints.** Speed depends only on the layer layout, so it is the same before and after the 1M stage. The 14-MLA range covers its RoPE and NoPE hybrids. For the 1M request, the all-MLA and 7-MLA models run with YaRN factor 256 so that they accept 1M positions; that row measures speed only.

What this shows:

- **The gain grows with context and load.** The 7-MLA hybrid's throughput advantage rises from 1.20× with 4K prompts to 1.55× at 8 × 64K, 1.77× at 64 × 64K and 1.95× at 8 × 128K.
- **Long prompts are read much faster.** A 1M-token prompt is read 3.2× as fast by the 7-MLA hybrid and 1.7× as fast by the 14-MLA one. An attention layer's prefill cost grows faster than linearly with the prompt, while a GDN layer's grows linearly.
- **Generation slows down less with length.** From 128K to 1M, the time per output token grows by 84% for the all-MLA model, 54% for the 14-MLA hybrid and 32% for the 7-MLA hybrid.
- **Memory follows the attention-layer count.** Only MLA layers keep a cache that grows with the context, so capacity scales close to 27/14 and 27/7. The 7-MLA hybrid's 3.75× is a little under 27/7 because its GDN states take some memory too.
- **Short prompts gain less.** At 4K most of the time goes to the MoE layers, which are the same in every model, so the gains are smaller, but they are still gains.

Two pieces are still missing in vLLM:

- **The GDN memory floor.** It needs statistics over the whole prompt, and vLLM reads long prompts in chunks. Until it is added, the NoPE GDN4 models run in vLLM without the floor, not exactly as trained; the attention temperature is implemented. Use the Hugging Face path above to reproduce our NoPE results past 64K.
- **A fused GDN decode kernel** that supports Instella's output gate. Decode uses vLLM's unfused recurrent kernel for now, so the hybrids should get faster still.

## What We Learned

The first lesson is that a short 1M stage is enough once a hybrid is already good at 64K to 256K. Five
hundred steps and 2.1B tokens extended every hybrid we trained. The expensive part of the pipeline is the
distillation that makes the hybrid good in the first place.

At 1M tokens, positional encoding turned out to be the bottleneck rather than attention capacity. With
the same layers, the NoPE hybrids lead the RoPE ones by 19 to 29 points at 1M. Removing RoPE early in
distillation, against a teacher that keeps it, costs little at short context and removes the
extrapolation problem altogether.

NoPE also makes fewer attention layers cheap. With RoPE, cutting from 14 to 7 MLA layers costs 7 to 13
points from 16K up; with NoPE the gap stays under 5 points, so the 7-MLA layout keeps its speed and
memory advantage at little cost in quality.

On the systems side, context parallelism makes the cost of the GDN layers nearly free. At 1M, a 14-MLA
hybrid steps in 0.55× the time of an all-MLA model and a 7-MLA hybrid in 0.32×, on the same two nodes.

Finally, it pays to know what your data packing taught the model. A plain-text document separator is
harmless during training and invisible to RULER, but the trained models learn to emit it, so generation
should stop at it.

## Summary

In this blog you extended upcycled hybrid MoE models to a million tokens on AMD Instinct MI355X GPUs. Starting from Instella-MoE-16B-A3B, you followed the Zebra pipeline from layer-wise distillation at 2K to next-token training at 1M. You trained one million tokens per sequence on a single node with FSDP2 and context parallelism, and saw how removing positional encoding outperforms stretching it.

Across the four released hybrids, RULER at 1M rose by 12 to 30 points while short-context quality
held. The NoPE hybrids reached 57.0 and 53.6 at 1M with 26% and 52% of an all-MLA model's KV cache. In
vLLM, the 7-MLA hybrid generates 1.55× as many tokens per second as the all-MLA model with eight
64K-token prompts, fits 3.75× as many requests in memory, and reads a 1M-token prompt 3.2× as fast. The
four checkpoints are available on Hugging Face, with the modeling code needed to load them.

Now try it on your own long documents. Pull a checkpoint, remember the stop strings, and compare against the numbers here. Our team is continuing this line of work, including the GDN memory floor and a fused GDN decode kernel in vLLM. For the upcycling recipe these models build on, see the companion blog
[Zebra-HyLo: Upcycling Transformers into Long-Context Hybrid LLMs on AMD Instinct™ GPUs](https://rocm.blogs.amd.com/artificial-intelligence/hylo-long-context/README.html).
Watch for follow-up posts on [ROCm Blogs](https://rocm.blogs.amd.com/).

## Citation

```bibtex
@article{yang2025zebra,
  title   = {Zebra-Llama: Towards Extremely Efficient Hybrid Models},
  author  = {Yang, Mingyu and Rezagholizadeh, Mehdi and Li, Guihong and Appia, Vikram and Barsoum, Emad},
  journal = {arXiv preprint arXiv:2505.17272},
  year    = {2025}
}

@article{fashi2026hylo,
  title   = {Long-Context Aware Upcycling: A New Frontier for Hybrid LLM Scaling},
  author  = {Ashrafi Fashi, Parsa and Saxena, Utkarsh and Rezagholizadeh, Mehdi and Jafari, Aref
             and Haridas, Akash and Yang, Mingyu and Bhatia, Vansh and Li, Guihong
             and Appia, Vikram and Barsoum, Emad},
  journal = {arXiv preprint arXiv:2604.24715},
  year    = {2026}
}

@article{gordian2026,
  title   = {Gordian: Cutting the Knot to Upcycle Transformers into Position-Free Long-Context Hybrids},
  author  = {Authors pending},
  journal = {arXiv preprint (identifier pending)},
  year    = {2026}
}
```

## Additional Resources

- Code: the training code is based on the Zebra-Llama codebase in [AMD-AGI/AMD-Hybrid-Models](https://github.com/AMD-AGI/AMD-Hybrid-Models)
- Weights:
  - [`amd/Zebra-Instella-MoE-Base-7MLA20GDN-1M`](https://huggingface.co/amd/Zebra-Instella-MoE-Base-7MLA20GDN-1M)
  - [`amd/Zebra-Instella-MoE-Base-14MLA13GDN-1M-From64K`](https://huggingface.co/amd/Zebra-Instella-MoE-Base-14MLA13GDN-1M-From64K)
  - [`amd/Zebra-Instella-MoE-Base-7MLA20GDN-NoPE-1M-GDN4`](https://huggingface.co/amd/Zebra-Instella-MoE-Base-7MLA20GDN-NoPE-1M-GDN4)
  - [`amd/Zebra-Instella-MoE-Base-14MLA13GDN-NoPE-1M-GDN4`](https://huggingface.co/amd/Zebra-Instella-MoE-Base-14MLA13GDN-NoPE-1M-GDN4)
- Base model: [`amd/Instella-MoE-16B-A3B-Base`](https://huggingface.co/amd/Instella-MoE-16B-A3B-Base)
- Companion blogs: [Zebra-HyLo: Upcycling Transformers into Long-Context Hybrid LLMs on AMD Instinct™ GPUs](https://rocm.blogs.amd.com/artificial-intelligence/hylo-long-context/README.html) and [Pre-Training Hybrid LLMs from Scratch in Primus on AMD Instinct™ GPUs](https://rocm.blogs.amd.com/artificial-intelligence/primus-hybrid-llm/README.html)

[^1]: Liu, J., Ranjan, S., Mishra, P., Dukler, Y., Ramesh, G., Wu, J., Sun, X., Xie, W., Hou, C., Appia, V., Gu, Z., Liu, Z., and Barsoum, E. Instella-MoE (title pending confirmation). [arXiv:2609.00791](https://arxiv.org/abs/2609.00791), 2026.

[^2]: DeepSeek-AI. DeepSeek-V2: A strong, economical, and efficient mixture-of-experts language model. [arXiv:2405.04434](https://arxiv.org/abs/2405.04434), 2024.

[^3]: Yang, S., Kautz, J., and Hatamizadeh, A. Gated delta networks: Improving Mamba2 with delta rule. In The Thirteenth International Conference on Learning Representations (ICLR), 2025.

[^4]: Su, J., Ahmed, M., Lu, Y., Pan, S., Bo, W., and Liu, Y. RoFormer: Enhanced transformer with rotary position embedding. Neurocomputing, 568, 2024.

[^5]: Hsieh, C.-P., Sun, S., Kriman, S., Acharya, S., Rekesh, D., Jia, F., Zhang, Y., and Ginsburg, B. RULER: What's the real context size of your long-context language models? In First Conference on Language Modeling (COLM), 2024.

[^6]: Gordian: Cutting the knot to upcycle Transformers into position-free long-context hybrids. arXiv preprint, 2026 (authors and identifier pending).

[^7]: Measurements by AMD on AMD Instinct MI355X GPUs in bfloat16. Training: two nodes of eight MI355X GPUs, FSDP2 with eight-way context parallelism per node, median step time relative to the same model with all 27 layers MLA. Inference: vLLM on the latest AMD vLLM image for ROCm with HIP graphs and torch.compile, one MI355X GPU per model, bfloat16 weights, fp32 GDN state, prefix caching off, random-token prompts sent together, 1,024 generated tokens per request (256 for the single 1M-token request), median of 2-5 repeats (1M-token runs are single runs), relative to the all-MLA Instella-MoE-16B-A3B. Server manufacturers may vary configurations, yielding different results. Performance may vary based on use of latest drivers and optimizations.

[^8]: Yang, M., Rezagholizadeh, M., Li, G., Appia, V., and Barsoum, E. Zebra-Llama: Towards extremely efficient hybrid models. [arXiv:2505.17272](https://arxiv.org/abs/2505.17272), 2025.

[^9]: Ashrafi Fashi, P., Saxena, U., Rezagholizadeh, M., Jafari, A., Haridas, A., Yang, M., Bhatia, V., Li, G., Appia, V., and Barsoum, E. Long-context aware upcycling: A new frontier for hybrid LLM scaling. [arXiv:2604.24715](https://arxiv.org/abs/2604.24715), 2026.

[^10]: Xu, P., Ping, W., Wu, X., Xu, C., Liu, Z., Shoeybi, M., and Catanzaro, B. ChatQA 2: Bridging the gap to proprietary LLMs in long context and RAG capabilities. [arXiv:2407.14482](https://arxiv.org/abs/2407.14482), 2024.

[^11]: Gao, T., Wettig, A., Yen, H., and Chen, D. How to train long-context language models (effectively). [arXiv:2410.02660](https://arxiv.org/abs/2410.02660), 2024.

[^12]: Peng, B., Quesnelle, J., Fan, H., and Shippole, E. YaRN: Efficient context window extension of large language models. In The Twelfth International Conference on Learning Representations (ICLR), 2024.

[^13]: Penedo, G., Kydlíček, H., Ben Allal, L., Lozhkov, A., Mitchell, M., Raffel, C., Von Werra, L., and Wolf, T. The FineWeb datasets: Decanting the web for the finest text data at scale. In Advances in Neural Information Processing Systems Datasets and Benchmarks Track, 2024.

[^14]: Paster, K., Dos Santos, M., Azerbayev, Z., and Ba, J. OpenWebMath: An open dataset of high-quality mathematical web text. [arXiv:2310.06786](https://arxiv.org/abs/2310.06786), 2023.

[^15]: Toshniwal, S., Du, W., Moshkov, I., Kisacanin, B., Ayrapetyan, A., and Gitman, I. OpenMathInstruct-2: Accelerating AI for math with massive open-source instruction data. [arXiv:2410.01560](https://arxiv.org/abs/2410.01560), 2024.

[^16]: Hugging Face. Open R1: A fully open reproduction of DeepSeek-R1. GitHub repository `huggingface/open-r1`, 2025.

[^17]: Guha, E., et al. OpenThoughts: Data recipes for reasoning models. [arXiv:2506.04178](https://arxiv.org/abs/2506.04178), 2025.

[^18]: Xu, C., Ping, W., Xu, P., Liu, Z., Wang, B., Shoeybi, M., Li, B., and Catanzaro, B. From 128K to 4M: Efficient training of ultra-long context large language models. [arXiv:2504.06214](https://arxiv.org/abs/2504.06214), 2025.

[^19]: Haviv, A., Ram, O., Press, O., Izsak, P., and Levy, O. Transformer language models without positional encodings still learn positional information. In Findings of the Association for Computational Linguistics: EMNLP 2022.

[^20]: Kazemnejad, A., Padhi, I., Natesan Ramamurthy, K., Das, P., and Reddy, S. The impact of positional encoding on length generalization in transformers. In Advances in Neural Information Processing Systems (NeurIPS), 2023.

[^21]: Zhao, Y., Gu, A., Varma, R., Luo, L., Huang, C.-C., Xu, M., Wright, L., Shojanazeri, H., Ott, M., Shleifer, S., Desmaison, A., Balioglu, C., Damania, P., Nguyen, B., Chauhan, G., Hao, Y., Mathews, A., and Li, S. PyTorch FSDP: Experiences on scaling fully sharded data parallel. Proceedings of the VLDB Endowment, 16(12), 2023.

[^22]: Jacobs, S. A., Tanaka, M., Zhang, C., Zhang, M., Song, S. L., Rajbhandari, S., and He, Y. DeepSpeed Ulysses: System optimizations for enabling training of extreme long sequence Transformer models. [arXiv:2309.14509](https://arxiv.org/abs/2309.14509), 2023.

[^23]: Yang, S., and Zhang, Y. FLA: A Triton-based library for hardware-efficient implementations of linear attention mechanism. GitHub repository `fla-org/flash-linear-attention`, 2024.

[^24]: Gao, L., et al. A framework for few-shot language model evaluation. Zenodo, 2024.

[^25]: Bai, Y., Lv, X., Zhang, J., Lyu, H., Tang, J., Huang, Z., Du, Z., Liu, X., Zeng, A., Hou, L., Dong, Y., Tang, J., and Li, J. LongBench: A bilingual, multitask benchmark for long context understanding. In Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (ACL), 2024.

[^26]: Cobbe, K., Kosaraju, V., Bavarian, M., Chen, M., Jun, H., Kaiser, L., Plappert, M., Tworek, J., Hilton, J., Nakano, R., Hesse, C., and Schulman, J. Training verifiers to solve math word problems. [arXiv:2110.14168](https://arxiv.org/abs/2110.14168), 2021.

[^27]: Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H., and Stoica, I. Efficient memory management for large language model serving with PagedAttention. In Proceedings of the 29th Symposium on Operating Systems Principles (SOSP), 2023.

[^28]: AMD. AITER: AI Tensor Engine for ROCm. GitHub repository `ROCm/aiter`, 2025.

## Disclaimers

The information presented in this document is for informational purposes only and may contain technical inaccuracies, omissions, and typographical errors. The information contained herein is subject to change and may be rendered inaccurate for many reasons, including but not limited to product and roadmap changes, component and motherboard version changes, new model and/or product releases, product differences between differing manufacturers, software changes, BIOS flashes, firmware upgrades, or the like. Any computer system has risks of security vulnerabilities that cannot be completely prevented or mitigated. AMD assumes no obligation to update or otherwise correct or revise this information. However, AMD reserves the right to revise this information and to make changes from time to time to the content hereof without obligation of AMD to notify any person of such revisions or changes. THIS INFORMATION IS PROVIDED ‘AS IS.” AMD MAKES NO REPRESENTATIONS OR WARRANTIES WITH RESPECT TO THE CONTENTS HEREOF AND ASSUMES NO RESPONSIBILITY FOR ANY INACCURACIES, ERRORS, OR OMISSIONS THAT MAY APPEAR IN THIS INFORMATION. AMD SPECIFICALLY DISCLAIMS ANY IMPLIED WARRANTIES OF NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR ANY PARTICULAR PURPOSE. IN NO EVENT WILL AMD BE LIABLE TO ANY PERSON FOR ANY RELIANCE, DIRECT, INDIRECT, SPECIAL, OR OTHER CONSEQUENTIAL DAMAGES ARISING FROM THE USE OF ANY INFORMATION CONTAINED HEREIN, EVEN IF AMD IS EXPRESSLY ADVISED OF THE POSSIBILITY OF SUCH DAMAGES. AMD, the AMD Arrow logo, Instinct, ROCm, and combinations thereof are trademarks of Advanced Micro Devices, Inc. Other product names used in this publication are for identification purposes only and may be trademarks of their respective companies. © 2026 Advanced Micro Devices, Inc. All rights reserved

Third-party content is licensed to you directly by the third party that owns the
content and is not licensed to you by AMD. ALL LINKED THIRD-PARTY CONTENT IS
PROVIDED "AS IS" WITHOUT A WARRANTY OF ANY KIND. USE OF SUCH THIRD-PARTY CONTENT
IS DONE AT YOUR SOLE DISCRETION AND UNDER NO CIRCUMSTANCES WILL AMD BE LIABLE TO
YOU FOR ANY THIRD-PARTY CONTENT. YOU ASSUME ALL RISK AND ARE SOLELY RESPONSIBLE
FOR ANY DAMAGES THAT MAY ARISE FROM YOUR USE OF THIRD-PARTY CONTENT.

Created by humans. Assisted by AI.
