---
blogpost: true
blog_title: "Multi-Node MXFP4 MoE Training in JAX with JAX-AITER"
date: "29 Dec 2026"
author: "Ruturaj Kiran Vaidya, Kamil Nasyrov, Arati Ganesh, Shekhar Pandey, Liz Li, Tushar Swamy, Jehandad Khan, Jason Furmanek, Wen Chen, Andy Ye, Gabriel Weisz"
thumbnail: 'jax-aiter-mxfp4-moe-thumbnail.png'
tags: "AI/ML, JAX, LLM, Optimization, Performance"
category: "Software tools & optimizations"
target_audience: "JAX researchers, ML engineers, and framework developers training large Mixture-of-Experts models on AMD Instinct™ GPUs."
key_value_propositions: "Shows how JAX-AITER brings open-source MXFP4 expert kernels and FLA Gated DeltaNet kernels into MaxText for full-model DeepSeek-V3 671B, Qwen3.5-397B-A17B, and GPT-OSS-120B training on 64 MI355X GPUs, measures training throughput against a BF16 baseline that uses no JAX-AITER kernels, profiles where the step time goes, and compares loss over up to 1,000 steps."
language: English
myst:
    html_meta:
        "author": "Ruturaj Kiran Vaidya, Kamil Nasyrov, Arati Ganesh, Shekhar Pandey, Liz Li, Tushar Swamy, Jehandad Khan, Jason Furmanek, Wen Chen, Andy Ye, Gabriel Weisz"
        "description lang=en": "See how JAX-AITER accelerates full-model JAX MoE training with MXFP4 expert kernels on 64 AMD Instinct™ MI355X GPUs."
        "keywords": "JAX, JAX-AITER, MXFP4, MaxText, DeepSeek-V3, Qwen3.5, GPT-OSS, Gated DeltaNet, FLA, attention sinks, Mixture of Experts, MoE, DeepEP, Transformer Engine, MI355X, ROCm, multi-node training, AI training"
        "vertical": "AI, Developers"
        "amd_category": "Developer Resources"
        "amd_asset_type": "Blog"
        "amd_technical_blog_type": "Benchmarks and Testing"
        "amd_blog_hardware_platforms": "Instinct GPUs"
        "amd_blog_development_tools": "ROCm Software, Open-Source Tools"
        "amd_blog_applications": "AI Training, Generative AI"
        "amd_blog_topic_categories": "AI & Intelligent Systems"
        "amd_blog_authors": "Ruturaj Kiran Vaidya, Kamil Nasyrov, Arati Ganesh, Shekhar Pandey, Liz Li, Tushar Swamy, Jehandad Khan, Jason Furmanek, Wen Chen, Andy Ye, Gabriel Weisz"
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

# Multi-Node MXFP4 MoE Training in JAX with JAX-AITER

Mixture-of-Experts (MoE) models run only a few experts for each token, but under fully sharded data parallelism, training still moves every expert's weights between GPUs at every step, and the expert matrix multiplications (GEMMs) are a large part of each step's computation. MXFP4, a block-scaled 4-bit number format, can reduce both costs: it runs the expert GEMMs with 4-bit inputs, and it cuts the bytes that the expert-weight gathers move.

[JAX-AITER](https://github.com/ROCm/jax-aiter) is an open-source library for AMD ROCm™ software that lets compiled JAX programs call optimized AMD GPU kernels, and it now supports MXFP4 for MoE training. It brings the open-source MXFP4 grouped GEMMs and fused quantizer of [Primus-Turbo](https://github.com/AMD-AGI/Primus-Turbo) into compiled JAX and adds the other quantizers that training needs, so MaxText can run its routed experts in MXFP4. The same mechanism gives MaxText other kernels as well, such as the Gated DeltaNet kernels of [flash-linear-attention (FLA)](https://github.com/fla-org/flash-linear-attention) for Qwen3.5.

This post helps JAX developers evaluate MXFP4 MoE training by explaining how JAX-AITER applies MXFP4 to routed-expert GEMMs and comparing throughput and training loss with BF16 across three models.

We used this stack to train three MoE models of different designs: DeepSeek-V3 671B, Qwen3.5-397B-A17B, and GPT-OSS-120B. The main comparisons train every parameter of the full models on eight nodes of eight AMD Instinct™ MI355X GPUs each (64 GPUs in total).[[1]](#endnote-1) The baseline is MaxText in BF16 without JAX-AITER kernels: its routed experts run Transformer Engine's BF16 grouped GEMM. Each main comparison replaces only that routed-expert layer with JAX-AITER's MXFP4 path ([Figure 1](#mxfp4-flow)), and keeps attention, DeepEP token dispatch, the data, and every other setting the same.

With JAX-AITER's MXFP4 expert path, training throughput at batch 4 per GPU on packed C4 text is 1.54–1.80× that of the BF16 baseline ([Table 1](#table-1)). At batch 9, the ratios are 1.51× for DeepSeek-V3 and 1.45× for GPT-OSS-120B (Tables [4](#table-4) and [6](#table-6)).

After 750–1,000 training steps, MXFP4 loss is 0.7–1.4% higher than BF16 loss at the same step. Because MXFP4 steps are shorter, however, the BF16 runs take 1.32–1.75× as long to reach the same loss.

<a id="table-1"></a>Table 1. The BF16 baseline and JAX-AITER's MXFP4 expert path, packed C4, batch 4 per GPU, from the paired long runs in [Table 7](#table-7). Loss differences are 20-step means at the last compared step. Time to target is the training time to first reach the MXFP4 run's final 20-step mean loss. Steps are numbered from 0, and the DeepSeek-V3 pair is compared over steps 0–749 only.[[2]](#endnote-2)

| Model | MXFP4 throughput speedup | Same-step loss difference (MXFP4 − BF16) | Training time to target loss (BF16 vs. MXFP4) |
| --- | ---: | ---: | ---: |
| DeepSeek-V3 671B | 1.80× | +0.041 at step 749 | 3.88 h vs. 2.21 h |
| Qwen3.5-397B-A17B | 1.54× | +0.079 at step 999 | 2.91 h vs. 2.19 h |
| GPT-OSS-120B | 1.69× | +0.042 at step 999 | 0.94 h vs. 0.61 h |

We also measured two further improvements to MXFP4 throughput. For Qwen3.5, adding JAX-AITER's FLA Gated DeltaNet kernels to the MXFP4 configuration raises throughput to 1.97× that of its BF16 baseline on packed C4 at batch 4 ([Table 5](#table-5)). Enabling a selected-saves policy improves MXFP4 throughput by another 8–13% on synthetic data ([Table 8](#table-8)).

## How the JAX-AITER MXFP4 Expert Path Works

In an MoE layer, a router selects a few experts for each token. In these runs, expert parallelism (EP) distributes the experts across the eight GPUs in each node, while fully sharded data parallelism (FSDP) shards their weights across eight nodes.

MXFP4, defined by the [Open Compute Project (OCP) Microscaling Formats (MX) specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf), stores 4-bit values in blocks of 32 that share an 8-bit scale. In these runs, only the routed experts' gate, up, and down projections use MXFP4. Everything else—including shared experts, attention, and the router—keeps BF16 inputs and weights.

[Figure 1](#mxfp4-flow) follows the weight and token paths through one MoE layer and marks the stages MXFP4 changes. Select the forward or backward view, then a stage, to compare the BF16 baseline with the MXFP4 path.

```{raw} html
:file: figure1.html
```

In [Figure 1](#mxfp4-flow)'s forward view, two inputs meet at the expert GEMMs. The weight path uses an FSDP all-gather across nodes to rebuild the weights for each GPU's local experts. Independently, [DeepEP](https://github.com/deepseek-ai/DeepEP) dispatches each token's BF16 activations within the node to the GPUs holding its selected experts. After the GEMMs, DeepEP returns the BF16 outputs to the token's source GPU.

The BF16 baseline gathers the weight shards in BF16 and runs BF16 grouped GEMMs. The MXFP4 path changes both inputs to the expert GEMMs. It quantizes each BF16 weight shard before the all-gather, so the collective moves packed MXFP4 weights and their scales. DeepEP still dispatches token activations in BF16; the destination GPU quantizes those activations before running JAX-AITER's MXFP4 grouped GEMMs. DeepEP's dispatch and combine operations are unchanged.

The backward pass follows the same boundary. Full rematerialization gathers the expert weights again, and DeepEP sends BF16 output gradients to the expert GPUs. JAX-AITER quantizes the required activations and gradients and runs the MXFP4 input- and weight-gradient GEMMs. DeepEP returns the input gradients, while FSDP reduce-scatters the BF16 weight gradients.

The quantizers run separately from the GEMMs. [Primus-Turbo](https://github.com/AMD-AGI/Primus-Turbo) supplies the grouped GEMMs and the fused dual quantizer that prepares an output gradient once for both backward GEMMs. JAX-AITER adds the single-layout and gather-aware quantizers needed for the remaining weights, activations, and gradients, reusing Primus-Turbo's MXFP4 scaling and conversion logic.[[3]](#endnote-3)

The quantizers and grouped GEMMs are [FlyDSL](https://github.com/ROCm/FlyDSL) kernels that JAX-AITER compiles during lowering and exposes through the [JAX foreign function interface (FFI)](https://docs.jax.dev/en/latest/ffi.html). Our MaxText integration composes them into the expert forward and backward computations with `jax.custom_vjp`. On MI355X, the grouped GEMMs use scaled matrix instructions from the [AMD CDNA™ 4 architecture](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-cdna4-instruction-set-architecture.pdf) to consume packed values and scales directly, accumulate in FP32, and write BF16 results. Each launch processes all experts held by a GPU, even when they receive different numbers of tokens.

## Experimental Setup

### Models

We evaluate MXFP4 on three models with different expert shapes ([Table 2](#table-2)). Larger expert GEMMs give MXFP4 more work to accelerate, while attention, dense layers, and shared experts remain in BF16. The JAX-AITER grouped GEMMs used here require feature dimensions divisible by 256. DeepSeek-V3 and Qwen3.5 meet this requirement; for GPT-OSS-120B, MaxText zero-pads both feature dimensions from 2,880 to 3,072 for the GEMMs, then slices the results back.

<a id="table-2"></a>Table 2. Model sizes and architectures used in these runs.

| | DeepSeek-V3 671B | Qwen3.5-397B-A17B | GPT-OSS-120B |
| --- | --- | --- | --- |
| Parameters | 671.0B | 396.3B | 116.8B |
| Layers | 61: 3 dense, 58 MoE | 60, all MoE | 36, all MoE |
| Attention | MLA in every layer | Gated DeltaNet in 45 layers, gated full attention in 15 | Grouped-query attention with sinks: 128-token sliding window in 18 layers, full attention in 18 |
| Hidden size | 7,168 | 4,096 | 2,880 |
| Routed experts per layer | 256, top 8 | 512, top 10 | 128, top 4 |
| Expert hidden size | 2,048 | 1,024 | 2,880 |
| Shared experts per layer | 1 | 1 | None |
| Vocabulary | 129,280 | 248,320 | 201,088 |

### Comparison and Measurement

Every run uses eight nodes of eight MI355X GPUs each, with expert parallelism 8 (EP8) within each node and FSDP 8 across nodes.[[1]](#endnote-1) MaxText runs one process per GPU.

The main paired comparisons differ only in the routed-expert implementation. The BF16 baseline runs [Transformer Engine](https://github.com/ROCm/TransformerEngine)'s BF16 grouped GEMM through hipBLASLt. The MXFP4 configuration instead uses JAX-AITER's FlyDSL kernels and gathers the expert weights in MXFP4. Within each pair, both runs use the same container, MaxText revision, JAX 0.11.2, XLA and network settings, data order, seed, and training recipe ([Table 3](#table-3)).

Both configurations also use BF16 fused attention through Transformer Engine (`attention=cudnn_flash_te`), the same deduplicated and dropless [DeepEP token dispatch](https://rocm.blogs.amd.com/software-tools-optimization/maxtext-dropless-moe/README.html), and full rematerialization, which recomputes layer activations during the backward pass. For the Qwen3.5 comparisons that isolate the MXFP4 expert path, both the BF16 and MXFP4 runs use MaxText's JAX Gated DeltaNet implementation.

The throughput ratios therefore compare the complete BF16 and MXFP4 routed-expert paths, including both the GEMMs and weight communication, rather than numerical precision in isolation. Runs that additionally enable JAX-AITER's FLA Gated DeltaNet kernels or the selected-saves policy are labeled separately ([Further speedups beyond the expert layer](#further-speedups-beyond-the-expert-layer)).

Throughput is in tokens per second per GPU, the mean of steps 25–29 of a 30-step run, after compilation and warm-up. Synthetic data reuses one fixed random batch, which isolates training speed from the data loader. Packed C4 uses real text from the [C4 dataset](https://huggingface.co/datasets/allenai/c4), read in order and packed into 4,096-token sequences. Loss values are compared only between paired runs with the same model, dataset, batch size, and training step.

All runs use a learning-rate schedule sized for 2,000 steps, including the 30-step measurements, so short runs stay on the same early schedule as longer runs. [Table 3](#table-3) gives the remaining training settings shared by each pair.

<a id="table-3"></a>Table 3. Training recipe for every run in this post: MaxText's defaults for these models, except the schedule length, the sequence and data settings, and BF16 weights.

| Setting | DeepSeek-V3 671B | Qwen3.5-397B-A17B | GPT-OSS-120B |
| --- | --- | --- | --- |
| Optimizer | AdamW, β1 0.9, β2 0.95, ε 1e-8, weight decay 0.1 | Same | Same |
| Gradient clipping | 1.0 | Same | Same |
| Learning rate | Peak 3e-5, 10% warmup, cosine decay over 2,000 steps to 10% of peak | Same | Same |
| Router | Sigmoid scores, top 8 of 256 experts, no expert groups | Softmax scores, top 10 of 512 experts, top-10 weights renormalized | Top 4 of 128 experts by router logit, with router bias; softmax over the 4 selected logits |
| Load balancing | Auxiliary loss weight 0, bias update rate 0 | Auxiliary loss weight 0 | Auxiliary loss weight 0 |
| Position encoding | YaRN, scaling factor 40, 163,840 maximum positions | RoPE on a quarter of each full-attention head, base 10,000,000 | YaRN, scaling factor 32, base 150,000, 131,072 maximum positions |
| Sequences | 4,096 tokens, up to 32 packed documents each | Same | Same |
| C4 data | 64 of the 1,024 C4 English training files, in order | Same | Same |
| Tokenizer | DeepSeek-V3-Base | Qwen3.5-397B-A17B | GPT-OSS |
| Weights and Adam moments | BF16 | BF16 | BF16 |

## Throughput Across Three Models

Across all three models, the MXFP4 runs are faster at every tested batch size, with the largest gains at smaller batches ([Figure 2](#figure-2)).

<a id="figure-2"></a>![Three dumbbell panels of tokens per second per GPU, the BF16 baseline and JAX-AITER MXFP4 routed experts, by batch per GPU. DeepSeek-V3, synthetic data: 2.02 times at batch 4, 1.80 at batch 7, 1.62 at batch 8, 1.59 at batch 9; packed C4: 1.80 at batch 4, 1.51 at batch 9. Qwen3.5 with JAX Gated DeltaNet in both configurations, synthetic data: 1.55 times at batch 4 and 1.39 at batch 8; diamonds mark MXFP4 runs that also use JAX-AITER's FLA Gated DeltaNet kernels, at batches 4, 7, 8, and 9 and on packed C4. GPT-OSS-120B, synthetic data: 1.80 times at batch 4, 1.61 at batch 7, 1.56 at batch 8, 1.47 at batch 9, 1.34 at batch 16; packed C4: 1.70 at batch 4, 1.45 at batch 9.](images/mxfp4-throughput-by-batch.png)

*Figure 2. Full-model training throughput with the BF16 baseline and JAX-AITER's MXFP4 routed-expert path on 64 MI355X GPUs. Labels show throughput relative to the BF16 baseline. For Qwen3.5, circles use MaxText's JAX Gated DeltaNet in both configurations; diamonds add JAX-AITER's FLA Gated DeltaNet kernels to the MXFP4 configuration.*

### DeepSeek-V3

<a id="table-4"></a>Table 4. DeepSeek-V3 training throughput in tokens/s/GPU on 64 MI355X GPUs and step-29 training loss.

| Data | Batch per GPU | BF16 | MXFP4 | MXFP4 ÷ BF16 | Loss, BF16 | Loss, MXFP4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Synthetic | 4 | 968.9 | 1,958.3 | 2.02× | 12.144 | 12.144 |
| Synthetic | 7 | 1,333.2 | 2,399.9 | 1.80× | 12.169 | 12.169 |
| Synthetic | 8 | 1,407.0 | 2,274.5 | 1.62× | 12.174 | 12.174 |
| Synthetic | 9 | 1,491.7 | 2,376.4 | 1.59× | 12.177 | 12.177 |
| Packed C4 | 4 | 876.8 | 1,575.9 | 1.80× | 10.104 | 10.105 |
| Packed C4 | 9 | 1,272.0 | 1,921.9 | 1.51× | 10.107 | 10.107 |

MXFP4 reaches 2.02× BF16 on synthetic data and 1.80× on packed C4 at batch 4, while the paired runs end with closely matched losses at step 29.

### Qwen3.5

Qwen3.5's Gated DeltaNet layers are a large part of its step in both configurations, and every Qwen3.5 run, BF16 and MXFP4, uses the same JAX implementation of them from the MaxText code in [Table 9](#table-9). [Table 5](#table-5) separates the MXFP4 expert-path gain from a further Gated DeltaNet change. The `MXFP4, JAX Gated DeltaNet` column changes only the routed-expert layer. The `MXFP4, JAX-AITER FLA` column also runs Gated DeltaNet with [FLA's](https://github.com/fla-org/flash-linear-attention) open-source kernels through JAX-AITER, an option that was not part of ROCm/MaxText's `rocm-main` or upstream MaxText at the time of testing. FLA is independent of MXFP4, and we did not run BF16 with FLA, so that column's ratio reflects both changes together.

<a id="table-5"></a>Table 5. Qwen3.5-397B-A17B training throughput in tokens/s/GPU on 64 MI355X GPUs and step-29 training loss. The first ratio changes only the routed-expert layer; the second also runs Gated DeltaNet through JAX-AITER's FLA kernels.

| Data | Batch per GPU | BF16, JAX Gated DeltaNet | MXFP4, JAX Gated DeltaNet | Ratio, experts only | MXFP4, JAX-AITER FLA | Ratio, experts and FLA | Loss, BF16 | Loss, MXFP4 with FLA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Synthetic | 4 | 1,277.3 | 1,982.3 | 1.55× | 2,607.2 | 2.04× | 12.900 | 12.900 |
| Synthetic | 7 | 1,605.9 | — | — | 2,963.4 | 1.85× | 12.902 | 12.902 |
| Synthetic | 8 | 1,790.8 | 2,494.1 | 1.39× | 3,052.5 | 1.70× | 12.902 | 12.902 |
| Synthetic | 9 | 1,876.1 | — | — | 3,069.6 | 1.64× | 12.903 | 12.903 |
| Packed C4 | 4 | 1,264.2 | — | — | 2,493.9 | 1.97× | 12.746 | 12.746 |
| Packed C4 | 9 | 1,793.6 | — | — | 2,900.8 | 1.62× | 12.745 | 12.745 |

With only the routed-expert layer changed, MXFP4 reaches 1.55× the BF16 baseline at batch 4 and 1.39× at batch 8 on synthetic data, less than for DeepSeek-V3. Qwen3.5's expert GEMMs are smaller (4,096 → 1,024 features), and Gated DeltaNet is a large part of every step: JAX-AITER's FLA kernels raise MXFP4 throughput at batch 4 by another 32%, to 2.04× the baseline. Every pair ends with the same loss at step 29.

### GPT-OSS-120B

<a id="table-6"></a>Table 6. GPT-OSS-120B training throughput in tokens/s/GPU on 64 MI355X GPUs and step-29 training loss.

| Data | Batch per GPU | BF16 | MXFP4 | MXFP4 ÷ BF16 | Loss, BF16 | Loss, MXFP4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Synthetic | 4 | 5,498.1 | 9,919.5 | 1.80× | 12.667 | 12.668 |
| Synthetic | 7 | 7,493.6 | 12,029.2 | 1.61× | 12.680 | 12.680 |
| Synthetic | 8 | 8,004.2 | 12,469.0 | 1.56× | 12.683 | 12.683 |
| Synthetic | 9 | 8,406.7 | 12,360.3 | 1.47× | 12.685 | 12.686 |
| Synthetic | 16 | 10,479.3 | 14,042.1 | 1.34× | 12.694 | 12.694 |
| Packed C4 | 4 | 4,530.2 | 7,680.7 | 1.70× | 12.400 | 12.403 |
| Packed C4 | 9 | 6,482.8 | 9,413.4 | 1.45× | 12.393 | 12.396 |

MXFP4 reaches 1.80× BF16 on synthetic data and 1.70× on packed C4 at batch 4, and 1.34× at batch 16. The paired runs end with closely matched losses at step 29.

## Why the Gain Narrows at Larger Batches

The time for one training step has two parts: a fixed part that is the same at every batch size, and a part that grows with each sequence added to the batch. We estimate both from a straight line through the step times at the smallest and largest batch that both configurations ran ([Figure 3](#figure-3)): the line's value at batch 0 is the fixed part, and its slope is the cost per sequence.

MXFP4 mainly shrinks the fixed part. Across the three models, the fixed part is 2.2–4.0× smaller with MXFP4, while each added sequence is only 8–11% cheaper. The fixed saving stays the same as the batch grows, so it becomes a smaller share of a longer step, and the speedup falls. For GPT-OSS-120B, the lines predict the measured ratios at batches 7–9 to within 3%.

<a id="figure-3"></a>![Left three panels: step time against batch per GPU for each model, with straight lines through the smallest and largest batch that both configurations ran. DeepSeek-V3: BF16 10.67 seconds plus 1.56 seconds per sequence, MXFP4 2.65 seconds plus 1.43 seconds; the fixed part is 4.0 times smaller and each sequence 8% cheaper. Qwen3.5 with JAX Gated DeltaNet in both configurations: BF16 7.36 plus 1.37 seconds, MXFP4 3.39 plus 1.22 seconds; 2.2 times smaller and 11% cheaper. GPT-OSS-120B: BF16 1.89 plus 0.273 seconds, MXFP4 0.65 plus 0.251 seconds; 2.9 times smaller and 8% cheaper. Right panel: the MXFP4 to BF16 ratio implied by each pair of lines falls with batch toward its limit, the ratio of the per-sequence costs.](images/step-time-fixed-and-per-sequence.png)

*Figure 3. Linear fits separate step time into a fixed component and a cost per sequence, using the synthetic-data runs in Tables [4](#table-4)–[6](#table-6). Qwen3.5 uses MaxText's JAX Gated DeltaNet in both configurations, and its MXFP4 line is determined by only two points, batches 4 and 8. In the right panel, dots are measured ratios and curves are the ratios the lines imply, extended beyond the largest measured batch.*

We profiled kernels only for GPT-OSS-120B, so the rest of this section uses that model to show what makes up each part.

### Where the Time Goes in GPT-OSS-120B

We traced every GPU kernel on one GPU at batches 4 and 8 on synthetic data. [Figure 4](#figure-4) draws one step from each trace as two lanes. The upper lane is filled whenever any kernel other than an RCCL collective is running, so it covers the layer computation and DeepEP's token exchange; we call that time computation. The lower lane shows the RCCL collectives. RCCL, the collective communication library in ROCm software, runs FSDP's weight gathers and gradient reductions. A collective that runs while the upper lane is filled adds nothing to the step time. One that runs alone leaves a gap in the upper lane. Those gaps are almost entirely collectives running alone, and we call their total uncovered communication.

<a id="figure-4"></a>![One training step of GPT-OSS-120B on GPU 0 of 64 on synthetic data, BF16 above MXFP4, at batch 4 (top) and batch 8 (bottom). Each configuration has a computation lane and an RCCL lane on a shared time axis. At batch 4, BF16 takes 2.98 s, 1.35 s with computation running plus 1.63 s of uncovered communication; MXFP4 takes 1.65 s, 1.20 s plus 0.45 s, so it is 1.81 times faster and saves 1,331 ms. At batch 8, BF16 takes 4.10 s, 2.45 s plus 1.64 s; MXFP4 takes 2.63 s, 2.15 s plus 0.48 s, so it is 1.56 times faster and saves 1,465 ms. Most BF16 RCCL time is exposed, while most MXFP4 RCCL time runs during computation.](images/gpt-oss-120b-step-timeline-b4-b8.png)

*Figure 4. One GPT-OSS-120B step at batches 4 and 8, from kernel traces on one of 64 GPUs, with BF16 above MXFP4. For each configuration, the upper lane shows when any non-RCCL kernel is running, and the lower lane shows RCCL collectives, split into time hidden behind other kernels and exposed time. Ticks mark DeepEP dispatches.[[4]](#endnote-4)*

Most of MXFP4's gain is uncovered communication. At batch 4, it takes 1.63 s of BF16's 2.98 s step but only 0.45 s of MXFP4's 1.65 s step. Of the 1,331 ms that MXFP4 saves, 1,182 ms is uncovered communication and 149 ms is computation. At batch 8, computation has grown in both configurations, but MXFP4 still removes about the same amount of uncovered communication, 1.16 s. This saving does not grow with the batch, and it accounts for most of the difference between the two fixed parts in [Figure 3](#figure-3). DeepEP's dispatch kernels take the same time in both configurations, which confirms that both exchange tokens the same way.

MXFP4 does not remove the collectives; it shortens them and hides more of them. At batch 4, RCCL kernels run for 1,796 ms of the BF16 step and 1,346 ms of the MXFP4 step, only 25% less. But 67% of that time overlaps other kernels with MXFP4, against 12% with BF16. At batch 8, the overlap is 70% with MXFP4 and 19% with BF16.

Part of that overlap difference may come from how XLA schedules the two configurations rather than from precision. The batch-4 trace shows it in one two-layer backward block: about half of BF16's block is RCCL with nothing else running, against under a third of MXFP4's, whose RCCL kernels are already running when the block starts. The two configurations express the weight gather differently in MaxText: MXFP4 gathers inside the expert layer's `shard_map`, so its gradient is an explicit reduce-scatter, while BF16 gathers before it. We have not yet tested whether giving BF16 the same structure closes the gap, so part of the GPT-OSS-120B gain might be available to BF16 as well.[[4]](#endnote-4)

## Training Quality Over Up to 1,000 Steps

The throughput runs end with closely matched BF16 and MXFP4 losses after 30 steps. That is a necessary check, not evidence of equal training quality. We therefore ran paired 1,000-step runs on packed C4 at batch 4. Each pair starts from the same initialization, reads the same batches in the same order, uses the 2,000-step learning-rate schedule in [Table 3](#table-3), and differs only in the routed-expert layer; Qwen3.5 uses MaxText's JAX Gated DeltaNet in both configurations. Because of time constraints, we compare both DeepSeek-V3 runs over their first 750 steps, steps 0–749 ([Figure 5](#figure-5) and [Table 7](#table-7)).

<a id="figure-5"></a>![Three rows of three panels compare paired BF16 and MXFP4 runs on packed C4 at batch 4 per GPU, one row each for Qwen3.5-397B-A17B, GPT-OSS-120B, and DeepSeek-V3 671B, the last over its first 750 steps. On the left, the loss curves by step overlap closely; in the middle, MXFP4 minus BF16 loss on the same batches has 100-step means between 0.02 and 0.08 from step 300 on, each with a 95% interval above zero. On the right, by training time, BF16 needs 2.91, 0.94, and 3.88 hours to reach MXFP4's final loss, which MXFP4 reaches after 2.19, 0.61, and 2.21 hours.](images/mxfp4-convergence-c4-b4.png)

*Figure 5. Paired BF16 and MXFP4 runs on packed C4 at batch 4: loss by step, MXFP4 minus BF16 loss on the same batches, and loss by training time after the first step. In the middle column, each dot is one step, and each bar is a 100-step mean with its 95% interval; a hollow gray box marks an interval that includes zero. The intervals cover noise within one run, not the variation between random seeds. The dashed target is the MXFP4 run's 20-step mean loss at the last step shown.[[2]](#endnote-2)*

<a id="table-7"></a>Table 7. Paired runs on packed C4 at batch 4 per GPU. Losses are 20-step means, ending at the last compared step unless another step is given. Training time excludes step 0, which includes compilation.[[2]](#endnote-2)

| | Qwen3.5-397B-A17B | GPT-OSS-120B | DeepSeek-V3 671B |
| --- | ---: | ---: | ---: |
| Steps compared | 0–999 | 0–999 | 0–749 |
| Throughput from step 50, BF16 / MXFP4, tokens/s/GPU | 1,294.8 / 1,988.7 (1.54×) | 4,418.2 / 7,453.7 (1.69×) | 854.4 / 1,538.1 (1.80×) |
| Final loss, BF16 / MXFP4 | 5.543 / 5.622 | 5.558 / 5.600 | 5.520 / 5.561 |
| MXFP4 − BF16 | +0.079 (+1.4%) | +0.042 (+0.8%) | +0.041 (+0.7%) |
| Training time for the compared steps, BF16 / MXFP4 | 3.52 h / 2.29 h | 1.03 h / 0.61 h | 4.00 h / 2.21 h |
| BF16 when MXFP4 finishes | Step 646, loss 5.771 | Step 583, loss 5.925 | Step 411, loss 6.074 |
| Time to MXFP4's final loss, BF16 | 2.91 h, at step 823 | 0.94 h, at step 914 | 3.88 h, at step 727 |
| Time to MXFP4's final loss, MXFP4 | 2.19 h, at step 957 | 0.61 h, at step 999 | 2.21 h, at step 749 |
| Step efficiency, BF16 step ÷ MXFP4 step | 0.86 | 0.91 | 0.97 |
| MXFP4 reaches it sooner by | 1.32× | 1.55× | 1.75× |

The last row is roughly the product of two factors: MXFP4's steps are faster, which is the throughput ratio, but each makes slightly less progress, which is the step efficiency. For Qwen3.5, 1.54 × 0.86 ≈ 1.32.

Step for step, MXFP4 is close to BF16 but not identical. Measured on 20-step means, the gap behaves differently for each model:

- **Qwen3.5.** The curves agree to within 0.002 for the first 140 steps. After step 200, MXFP4 stays higher, and the gap grows slowly to 0.079 by step 999.
- **GPT-OSS-120B.** The gap separates earlier, reaching 0.019 at step 100 and 0.059 at step 200, but does not keep drifting: from step 200 to step 999 it averages 0.050, peaks at 0.083 near step 736, and ends at 0.042.
- **DeepSeek-V3.** The gap is noisier early, swinging from 0.049 at step 100 to −0.089 near step 181. From step 350 to step 749, MXFP4 stays above BF16; the gap peaks at 0.076 near step 456 and is 0.041 at step 749.

The middle column of [Figure 5](#figure-5) checks whether these gaps are larger than step-to-step noise. Both runs of a pair read the same batches, so a batch that is harder for one run is harder for the other, and the per-step difference cancels most of that variation. Of the 100-step means, only three have a 95% interval that includes zero: Qwen3.5's steps 100–199 and DeepSeek-V3's steps 100–199 and 200–299. These intervals describe noise within one run only; they say nothing about how much a different random seed would move the gap.

The learning-rate warmup ends at step 200, 10% into the 2,000-step schedule. The Qwen3.5 and GPT-OSS-120B gaps rise sharply around that step, and DeepSeek-V3's largest swings come just before it. This is an observation from one run per configuration; we have not tested whether the learning rate causes it, for example with a longer warmup.

At step 749, the last step that all three pairs reach, the gaps are 0.058 (1.0%) for Qwen3.5, 0.063 (1.1%) for GPT-OSS-120B, and 0.041 (0.7%) for DeepSeek-V3. Because the Qwen3.5 gap widens after step 749 and the GPT-OSS-120B gap narrows, the DeepSeek-V3 gap at step 1,000 cannot be inferred from these runs.

## Further Speedups Beyond the Expert Layer

[Table 5](#table-5) showed one optimization beyond the MXFP4 expert path: FLA Gated DeltaNet for Qwen3.5. We also measured a gathered-weight retention policy in the tagged MaxText revision, called selected saves here, on top of the MXFP4 configurations. The BF16 baseline uses neither.

**Selected saves.** Full rematerialization repeats each layer's weight all-gathers in the backward pass. The selected-saves policy keeps the gathered MXFP4 expert weights, the dense weights, and the expert down-projection weight in its input-gradient layout, and recomputes everything else. Saving MXFP4 weights costs 8.5 bits per value, against 16 for BF16. We did not tune a BF16 equivalent, so we cannot say how much of this gain BF16 would also get. [Table 8](#table-8) shows what selected saves alone add.

<a id="table-8"></a>Table 8. Selected saves alone, on synthetic data: MXFP4 runs from Tables [4](#table-4)–[6](#table-6), which use full rematerialization, against the same runs with the selected-saves policy, in tokens/s/GPU. Ratios are over the BF16 baseline at the same batch. The step-29 losses of each pair are identical.

| Model | Batch per GPU | MXFP4, full rematerialization | MXFP4, selected saves | Gain | Ratio over BF16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| DeepSeek-V3 | 4 | 1,958.3 | 2,142.1 | +9.4% | 2.21× |
| Qwen3.5, with FLA Gated DeltaNet | 8 | 3,052.5 | 3,318.0 | +8.7% | 1.85× |
| GPT-OSS-120B | 4 | 9,919.5 | 11,180.1 | +12.7% | 2.03× |
| GPT-OSS-120B | 8 | 12,469.0 | 13,460.2 | +7.9% | 1.68× |

## Limitations

- Every configuration ran once, and each short-run throughput value averages five steady-state steps.
- Every run uses eight nodes, 64 GPUs. We did not measure how throughput changes with the number of nodes.
- Every run starts from random initialization, and the runs of up to 1,000 steps measure early training behavior, not complete pretraining or final model quality.
- Only GPT-OSS-120B has a kernel trace. The fixed and per-sequence interpretation for DeepSeek-V3 and Qwen3.5 comes from straight lines through the step times of two batches.
- The BF16 baseline uses no JAX-AITER kernels, and we did not run BF16 with JAX-AITER's FLA kernels or with the MXFP4 path's weight-gather structure.

## Reproduce the Result

JAX-AITER contains the recipe for the container image and a launch script, `docker/mxfp4/run_maxtext_moe.sh`, whose defaults are the settings of this post. [Table 9](#table-9) lists the software of the measured runs, which the recipe installs. The measured runs used an internal image that held this software; the recipe builds it from public sources.

<a id="table-9"></a>Table 9. Software of the measured runs and of the image.

| Component | Repository | Revision |
| --- | --- | --- |
| JAX-AITER, including the vendored Primus-Turbo MXFP4 kernels, the FLA Gated DeltaNet binding, and the image recipe | [ROCm/jax-aiter](https://github.com/ROCm/jax-aiter), tag `mxfp4-moe-blog-20261116` | `d428e66`, which adds the recipe to the library code of `cbbff58` that the measured runs used |
| AITER | [ROCm/aiter](https://github.com/ROCm/aiter) | `a3158e4` |
| flash-linear-attention | [fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention) | `c92725e` |
| MaxText with the JAX-AITER MXFP4 MoE path | [ROCm/maxtext](https://github.com/ROCm/maxtext), tag `mxfp4-moe-blog-20261025-gptoss` | `c886bb4` |
| Primus-Turbo, for DeepEP and the vendored MXFP4 kernels | [AMD-AGI/Primus-Turbo](https://github.com/AMD-AGI/Primus-Turbo) | `e2d9f1d` |
| Transformer Engine | [ROCm/TransformerEngine](https://github.com/ROCm/TransformerEngine), last commit of [pull request #742](https://github.com/ROCm/TransformerEngine/pull/742) | 2.18.0.dev0, `9d36d50` |
| JAX | [ROCm JAX](https://github.com/ROCm/rocm-jax), release `rocm-jax-v0.11.2` | 0.11.2 |
| ROCm software | [TheRock](https://github.com/ROCm/TheRock) ROCm SDK, from the recipe's base image `ghcr.io/rocm/jax-dev-ubu24.therock-10.0:10.0`, pinned by digest | 10.0.0 |

The DeepSeek-V3 and Qwen3.5 runs used MaxText `7cc4f21` and `da8c885`, two ancestors of `c886bb4`; the two later commits change only code that GPT-OSS-120B reaches.

To build the image from a JAX-AITER checkout:

```bash
git clone --branch mxfp4-moe-blog-20261116 https://github.com/ROCm/jax-aiter.git
cd jax-aiter
docker build -f docker/mxfp4/Dockerfile --build-arg JAX_AITER_REF="$(git rev-parse HEAD)" \
  --build-arg AITER_JIT_LIBS_TAG=jit-libs-26a4ef9da0d91247 -t jax-aiter-mxfp4:local .
docker build -f docker/mxfp4/Dockerfile.te --build-arg BASE_IMAGE=jax-aiter-mxfp4:local \
  -t jax-aiter-mxfp4:local-te .
docker build -f docker/mxfp4/Dockerfile.deepep --build-arg BASE_IMAGE=jax-aiter-mxfp4:local-te \
  -t jax-aiter-mxfp4:local-moe .
```

The first build compiles JAX-AITER and downloads the AITER libraries that it builds against, prebuilt, from a JAX-AITER release: the same files as in the software of the measured runs, checked against their SHA-256 hashes. Without `AITER_JIT_LIBS_TAG`, it compiles them, which takes hours. The second build compiles Transformer Engine, and the third Primus-Turbo's DeepEP. Multi-node runs also need the RDMA user-space libraries of the cluster's network adapters, which these images do not contain; for AMD Pensando Pollara adapters, `docker/mxfp4/Dockerfile.ainic` adds them, and `docker/mxfp4/README.md` shows where it goes in the build order.

To train, start the image on every node and run the launch script once on each node. The measured runs used a privileged container with host networking. For example, DeepSeek-V3 with MXFP4 experts on packed C4 at batch 4:

```bash
docker run -it --rm --privileged --network=host --ipc=host --shm-size=256G \
  -v /data:/data jax-aiter-mxfp4:local-moe

# Inside the container on every node; NODE_RANK is 0 on the coordinator node.
export NCCL_NET=IB NCCL_IB_HCA=<RDMA devices> NCCL_IB_GID_INDEX=<GID index> NCCL_SOCKET_IFNAME=<interface>
MODEL=deepseek PRECISION=mxfp4 DATASET=c4 \
  C4_FILES='/data/c4/en/c4-train.*-of-01024.json.gz' TOKENIZER=/data/DeepSeek-V3-Base \
  NNODES=8 NODE_RANK=<0 to 7> COORDINATOR=<address of node 0> OUTPUT_DIR=/data/runs/ds-mxfp4-c4-b4 \
  bash /opt/jax-aiter/docker/mxfp4/run_maxtext_moe.sh
```

Packed C4 uses the 64 files `c4-train.00000-of-01024.json.gz` to `c4-train.00063-of-01024.json.gz` from the `en` directory of [allenai/c4](https://huggingface.co/datasets/allenai/c4), with the tokenizer files of [DeepSeek-V3-Base](https://huggingface.co/deepseek-ai/DeepSeek-V3-Base), [Qwen3.5-397B-A17B](https://huggingface.co/Qwen/Qwen3.5-397B-A17B), or [gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b). Without `DATASET=c4`, a run uses synthetic data. Each process logs to `OUTPUT_DIR/rank-<N>/train.log`; the throughput of a 30-step run is the mean `Tokens/s/device` of steps 25–29 in the log of rank 0. [Table 10](#table-10) lists the environment-variable settings for the other configurations; the script adds the remaining model-specific settings.

<a id="table-10"></a>Table 10. Launch-script environment variables for the configurations in this post.

| Configuration | Setting |
| --- | --- |
| Model | `MODEL=deepseek`, `MODEL=qwen`, or `MODEL=gptoss` |
| BF16 baseline or MXFP4 routed experts | `PRECISION=bf16` or `PRECISION=mxfp4` |
| Batch per GPU and steps | `BATCH`, 4 by default, and `STEPS`, 30 by default and 1000 for Tables [1](#table-1) and [7](#table-7) |
| FLA Gated DeltaNet, Qwen3.5 only | `GDN_KERNEL=jax_aiter_fla` |
| Selected saves | `SAVES=selected` |

With `DRY_RUN=1`, the script writes the command and environment of a run to `OUTPUT_DIR` without training.

## Summary

This post showed how JAX-AITER applies MXFP4 to routed-expert GEMMs and measured throughput, communication, and training loss across three full-scale MoE models on 64 MI355X GPUs. These results give JAX developers a reference for evaluating MXFP4 MoE training.

- **MXFP4 improves end-to-end throughput.** Across all measured batch sizes, throughput reaches 1.34–2.02× the BF16 baseline. GPT-OSS profiling shows that the path shortens communication and overlaps more of it with computation.
- **Further optimizations add to these gains.** FLA Gated DeltaNet raises Qwen3.5 to 1.62–2.04× the baseline, while a selected-saves policy adds 8–13% to MXFP4 throughput.
- **Shorter steps reduce time to target loss.** After 750–1,000 steps, MXFP4 loss is 0.7–1.4% above BF16 at the same step, but the BF16 runs take 1.32–1.75× as long to reach the MXFP4 run's final 20-step mean loss.

We plan to extend the convergence study to longer training runs and continue developing JAX-AITER optimizations for end-to-end MoE training. Explore the current implementation in [JAX-AITER](https://github.com/ROCm/jax-aiter).

## Additional Resources

- [Dropless MoE Training in JAX with Primus-Turbo](https://rocm.blogs.amd.com/software-tools-optimization/maxtext-dropless-moe/README.html), on the dropless BF16 DeepEP path for DeepSeek-V3 in MaxText
- [OCP Microscaling Formats (MX) v1.0 specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)
- [AMD Instinct MI355X GPU specifications](https://www.amd.com/en/products/accelerators/instinct/mi350/mi355x.html)
- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)
- [Qwen3.5-397B-A17B](https://huggingface.co/Qwen/Qwen3.5-397B-A17B) and [Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/abs/2412.06464)
- [GPT-OSS-120B](https://huggingface.co/openai/gpt-oss-120b) and the [gpt-oss model card](https://arxiv.org/abs/2508.10925)
- [JAX-AITER](https://github.com/ROCm/jax-aiter), [AITER](https://github.com/ROCm/aiter), [FlyDSL](https://github.com/ROCm/FlyDSL), and [flash-linear-attention](https://github.com/fla-org/flash-linear-attention)
- [MaxText](https://github.com/AI-Hypercomputer/maxtext) and its [ROCm fork](https://github.com/ROCm/maxtext)
- [Primus-Turbo](https://github.com/AMD-AGI/Primus-Turbo), [DeepEP](https://github.com/deepseek-ai/DeepEP), and [Transformer Engine for ROCm](https://github.com/ROCm/TransformerEngine)

## Endnotes

Performance may vary based on configuration, usage, software version, and optimizations.

<a id="endnote-1"></a>[1] Testing conducted by AMD, October 24–26, 2026, on eight nodes, each with two 64-core AMD EPYC™ 9575F processors, eight AMD Instinct MI355X GPUs, and eight AMD Pensando™ Pollara network adapters. The hosts ran Ubuntu 22.04.5 LTS, and the containers ran the software in [Table 9](#table-9).

<a id="endnote-2"></a>[2] Long runs used the system in [endnote 1](#endnote-1), packed C4 at batch 4 per GPU, and MaxText's JAX Gated DeltaNet for Qwen3.5. Each pair read identical batches, verified by target-token counts. Values come from the first GPU's log; throughput averages step 50 through the last compared step, and training time sums step times after compilation. Step efficiency is the BF16 step that first reached MXFP4's final 20-step mean loss divided by the MXFP4 step that first reached it. [Figure 5](#figure-5)'s 95% intervals are the 2.5th and 97.5th percentiles of 4,000 moving-block bootstrap resamples, using 10-step blocks within each 100-step bin; DeepSeek-V3's last bin covers steps 700–749.

<a id="endnote-3"></a>[3] The quantizers reuse Primus-Turbo's E8M0 scaling and FP4 conversion. JAX-AITER adds gather indexing and MI355X tuning; the column decomposition follows [`pytorch/ao` pull request #4357](https://github.com/pytorch/ao/pull/4357).

<a id="endnote-4"></a>[4] GPT-OSS-120B profiling used synthetic batches 4 and 8 on the system in [endnote 1](#endnote-1). rocprofv3 traced 10 steps on one GPU; values are medians over five steady steps. RCCL overlap is the share of RCCL time concurrent with another kernel. In the batch-4 backward block discussed above, BF16 exposes 62 ms of RCCL in 113 ms versus MXFP4's 20 ms in 63 ms; RCCL begins 43 ms into the BF16 block and is already active in MXFP4.

## AI Disclosure

Created by humans. Assisted by AI.

## Disclaimers

Third-party content is licensed to you directly by the third party that owns the content and is not licensed to you by AMD. ALL LINKED THIRD-PARTY CONTENT IS PROVIDED “AS IS” WITHOUT A WARRANTY OF ANY KIND. USE OF SUCH THIRD-PARTY CONTENT IS DONE AT YOUR SOLE DISCRETION AND UNDER NO CIRCUMSTANCES WILL AMD BE LIABLE TO YOU FOR ANY THIRD-PARTY CONTENT. YOU ASSUME ALL RISK AND ARE SOLELY RESPONSIBLE FOR ANY DAMAGES THAT MAY ARISE FROM YOUR USE OF THIRD-PARTY CONTENT.

The information presented in this document is for informational purposes only and may contain technical inaccuracies, omissions, and typographical errors. The information contained herein is subject to change and may be rendered inaccurate for many reasons, including but not limited to product and roadmap changes, component and motherboard version changes, new model and/or product releases, product differences between differing manufacturers, software changes, BIOS flashes, firmware upgrades, or the like. Any computer system has risks of security vulnerabilities that cannot be completely prevented or mitigated. AMD assumes no obligation to update or otherwise correct or revise this information.

However, AMD reserves the right to revise this information and to make changes from time to time to the content hereof without obligation of AMD to notify any person of such revisions or changes.

THIS INFORMATION IS PROVIDED “AS IS.” AMD MAKES NO REPRESENTATIONS OR WARRANTIES WITH RESPECT TO THE CONTENTS HEREOF AND ASSUMES NO RESPONSIBILITY FOR ANY INACCURACIES, ERRORS, OR OMISSIONS THAT MAY APPEAR IN THIS INFORMATION. AMD SPECIFICALLY DISCLAIMS ANY IMPLIED WARRANTIES OF NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR ANY PARTICULAR PURPOSE. IN NO EVENT WILL AMD BE LIABLE TO ANY PERSON FOR ANY RELIANCE, DIRECT, INDIRECT, SPECIAL, OR OTHER CONSEQUENTIAL DAMAGES ARISING FROM THE USE OF ANY INFORMATION CONTAINED HEREIN, EVEN IF AMD IS EXPRESSLY ADVISED OF THE POSSIBILITY OF SUCH DAMAGES.

AMD, the AMD Arrow logo, AMD CDNA, AMD EPYC, AMD Instinct, AMD Pensando, AMD ROCm, and combinations thereof are trademarks of Advanced Micro Devices, Inc.

Docker and the Docker logo are trademarks or registered trademarks of Docker, Inc.

Git and the Git logo are either registered trademarks or trademarks of Software Freedom Conservancy, Inc., corporate home of the Git Project, in the United States and/or other countries.

Hugging Face is a registered trademark of Hugging Face, Inc.

PyTorch, the PyTorch logo and any related marks are trademarks of The Linux Foundation.

Other product names used in this publication are for identification purposes only and may be trademarks of their respective companies.

© 2026 Advanced Micro Devices, Inc. All rights reserved
