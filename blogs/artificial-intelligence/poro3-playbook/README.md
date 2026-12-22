---
blogpost: true
blog_title: "Poro 3: A Complete Playbook for Language-Specific Model Adaptation"
date: "22 Dec 2026"
author: "Kai Hakala, Elaine Zosa, Risto Luukkonen, Jouni Luoma, Mikhail Melnik, Rahul Aralikatte, Mika Koistinen, Antti Virtanen, Adam Hrin, Tapani Toivonen, Daniel Zautner, Maria Barrett, Jonathan Burdge"
thumbnail: "poro3-playbook-thumbnail.png"
tags: "AI/ML, LLM"
category: "Applications & models"
target_audience: "LLM researchers and developers"
key_value_propositions: "An end-to-end recipe for adapting a large Mixture-of-Experts model to a lower-resource language on AMD hardware, covering continued pretraining, context extension, supervised finetuning and multi-stage reinforcement learning."
language: English
myst:
    html_meta:
        "author": "Kai Hakala, Elaine Zosa, Risto Luukkonen, Jouni Luoma, Mikhail Melnik, Rahul Aralikatte, Mika Koistinen, Antti Virtanen, Adam Hrin, Tapani Toivonen, Daniel Zautner, Maria Barrett, Jonathan Burdge"
        "description lang=en": "How we adapted Qwen3.5-35B-A3B-Base to Finnish with continued pretraining, context extension, SFT and RL on AMD Instinct GPUs."
        "keywords": "LLM, mixture of experts, continued pretraining, reinforcement learning, reasoning, multilingual, sovereign AI"
        "vertical": "Data Science"
        "amd_category": "Developer Resources"
        "amd_asset_type": "Blog"
        "amd_technical_blog_type": "Applications and Models"
        "amd_blog_hardware_platforms": "Instinct GPUs"
        "amd_blog_development_tools": "Open-Source Tools"
        "amd_blog_applications": "Data Science"
        "amd_blog_topic_categories": "AI & Intelligent Systems"
        "amd_blog_authors": "Kai Hakala, Elaine Zosa, Risto Luukkonen, Jouni Luoma, Mikhail Melnik, Rahul Aralikatte, Mika Koistinen, Antti Virtanen, Adam Hrin, Tapani Toivonen, Daniel Zautner, Maria Barrett, Jonathan Burdge"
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

# Poro 3: A Complete Playbook for Language-Specific Model Adaptation

Large language models acquire capability largely in proportion to how well a domain is represented in their training corpora. Domains that are underrepresented, such as lower-resource languages, specialized registers, or proprietary corpora, are consequently served poorly. Training a dedicated model from scratch would address this issue, but the compute required places this option beyond the reach of most organizations. Domain adaptation offers a practical alternative: a strong general model is taken as the starting point and specialized toward the target distribution through a combination of continued pretraining, supervised finetuning, and reinforcement learning, at a fraction of the cost of the original training run. A central difficulty is that often the target capability must be acquired without displacing the capabilities the model already possesses, a trade-off that recurs at every stage of the process.

We introduce Poro 3, the latest addition to our multilingual Poro language models, which demonstrate language acquisition, an extreme form of domain adaptation. Poro models are bilingual with strong Finnish and English capabilities.

Poro 3 introduces several advancements over the previous Poro generations:

1. Poro 3 is built on top of a strong Mixture-of-Experts model, **[Qwen/Qwen3.5-35B-A3B-Base](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-Base)**, offering fast inference speed with 3B active parameters and a hybrid attention architecture called Gated Delta Networks.

1. Continued pretraining and checkpoint merging introduce strong Finnish capabilities while recovering general ability lost late in training. A subsequent three-stage 64k→128k→256k curriculum restores the long-context retrieval weakened by 8k-token continued pretraining.

1. Supervised finetuning leverages our newly introduced [synthetic data pipeline](https://rocm.blogs.amd.com/artificial-intelligence/silo-sft-pipeline/README.html) for wide-coverage reasoning.

1. Our reinforcement learning pipeline has been expanded from verifiable math problems to more complex instruction-following (IF) and LLM-as-a-judge-based broad reasoning tasks.

1. We steer the model's behavior toward token-efficiency, while maintaining its capabilities.

Taken together, these changes produce a model that is competitive with Qwen3.5-35B-A3B — the official post-trained model built from the same base — while being substantially cheaper to run. [Figure 1](#figure-1) shows the full pipeline: continued pretraining and checkpoint merging, a three-stage context extension, supervised finetuning, and four reinforcement learning stages. On our English evaluation suite ([Figure 2](#figure-2)), Poro 3 is competitive with Qwen across instruction-following, math, reasoning, coding, and chat. The Finnish results ([Figure 4](#figure-4)) follow the same pattern, and on INCLUDE-FI, which measures Finnish cultural knowledge, Poro 3 improves over Qwen by 4.8 points. The clearest gain is in token usage ([Figure 3](#figure-3) and [Figure 5](#figure-5)): on Multi-IF, Poro 3 uses 8.9× fewer tokens than Qwen in English and 9.0× fewer in Finnish, while benchmark scores hold or improve.

(figure-1)=

![Flow diagram of the Poro 3 training pipeline: continued pretraining, merging and context extension, then supervised finetuning, then four reinforcement learning stages — repetition RL pre-stage, reasoning RL, repetition RL post-stage and length penalty.](images/poro3-training-pipeline.png)

Figure 1: The Poro 3 training pipeline, from continued pretraining through to the final length-penalty stage.

All this work was carried out on 64 AMD Instinct™ MI325X accelerators, and we release all the training recipes, pipelines, newly created datasets, and models under open licenses. While the work targets Finnish, the methodology and the released resources serve as a foundation for domain adaptation more broadly, wherever a strong general model must be specialized toward an underrepresented domain — an enterprise's proprietary data and internal terminology, a specialized industrial or scientific field, or a language that today's frontier models underserve.

Released model checkpoints and datasets:  
[https://huggingface.co/collections/LumiOpen/poro-3](https://huggingface.co/collections/LumiOpen/poro-3)  
Training recipes:  
[https://github.com/OpenEuroLLM/NVIDIA-Megatron-LM/tree/poro3-training/examples/poro3](https://github.com/OpenEuroLLM/NVIDIA-Megatron-LM/tree/poro3-training/examples/poro3)  
[https://github.com/LumiOpen/prime-rl/tree/poro3](https://github.com/LumiOpen/prime-rl/tree/poro3)

(figure-2)=

![Paired bar chart comparing Qwen3.5-35B-A3B and Poro 3 on fourteen English benchmarks. Poro 3 leads on IFEval 94.8 against 83.7, IFBench 81.7 against 61.7, Multi-IF 89.7 against 81.0 and LiveCodeBench v6 63.7 against 49.4, and trails on GPQA Diamond 73.2 against 84.3 and AIME25 78.4 against 85.1.](images/poro3-vs-qwen-english.png)

Figure 2: Poro 3 against Qwen3.5-35B-A3B on the English evaluation suite.

(figure-3)=

![Dumbbell chart of mean output tokens on the English benchmarks, Qwen3.5-35B-A3B against Poro 3 with the length penalty. Multi-IF falls 8.9 times from 22.3k to 2.5k tokens, MTBench 5.1 times, IFEval 4.9 times and LiveCodeBench v6 2.6 times, while HumanEval+ and BFCL live rise slightly.](images/length-efficiency-english.png)

Figure 3: Mean output tokens on the English benchmarks, Qwen3.5-35B-A3B against the final Poro 3 checkpoint.

(figure-4)=

![Paired bar chart comparing Qwen3.5-35B-A3B and Poro 3 on eight Finnish benchmarks. Poro 3 leads on IFEval-FI 79.9 against 73.6, MultiIF-FI 75.3 against 66.8, MATH500-FI 99.8 against 97.6 and INCLUDE-FI 65.2 against 60.4, and trails on GPQA Diamond-FI 76.8 against 83.8.](images/poro3-vs-qwen-finnish.png)

Figure 4: Poro 3 against Qwen3.5-35B-A3B on the Finnish evaluation suite.

(figure-5)=

![Dumbbell chart of mean output tokens on the Finnish benchmarks, Qwen3.5-35B-A3B against Poro 3 with the length penalty. MultiIF-FI falls 9.0 times from 27.8k to 3.1k tokens, MTBench-FI 6.7 times and IFEval-FI 4.8 times, while the AIME variants fall only 1.2 times.](images/length-efficiency-finnish.png)

Figure 5: Mean output tokens on the Finnish benchmarks, Qwen3.5-35B-A3B against the final Poro 3 checkpoint.

## Continued Pretraining

Continued pretraining (CPT) continues the original next-token pretraining objective on an already pretrained model, using a mixture of the new domain data and a replay portion of the pretraining data. It is much cheaper than a full pretraining run, and it lets the model build on existing knowledge while adding new capabilities. Because the new data can cause catastrophic forgetting of skills, CPT typically mixes in data from the original domains and uses a moderate learning rate so the model adapts without losing what it already knows.

### Motivation and Setup

We use [Qwen3.5-35B-A3B-Base](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-Base) as a basis for Poro 3 as it is a strong general model, yet lacks Finnish capabilities. The goal of our continued pretraining is to improve on Finnish knowledge and fluency, while retaining the existing English, code, and mathematical capabilities. Training is executed with Megatron-LM for 223B tokens, using an 8,192-token sequence length, a global batch of 512 samples, and a warmup-stable-decay schedule with peak learning rate 3e-5. The router uses learning rate 1e-5. The training loss trajectory is smooth, and we observe no instabilities. The data mixture is described in the following section. Qwen3.5-35B-A3B-Base is a vision-language model, but we detach the visual encoder and train the language model alone, focusing strictly on textual performance.

### Dataset Selection

Our selected data mix reuses Poro 2's proportions of 30% Finnish, 30% English, 30% code, and 10% math, which has proven efficient in our previous experiments. We use the Finnish subsection of HPLT 4.0, which was scored best in our ablations against its earlier versions HPLT2 and HPLT3. For English we use a well-established, strong training corpus, DCLM-baseline. For math and code we use Nemotron-CC-Math-v1 and Stack-Edu.

(table-1)=

| **Category** | **Dataset** | **Description** | **Weight** |
| --- | --- | --- | --- |
| Finnish | [HPLT 4.0](https://hplt-project.org/datasets/v4.0) | Open multilingual web corpus from Internet Archive and Common Crawl. | 30% |
| English | [DCLM-baseline](https://huggingface.co/datasets/mlfoundations/dclm-baseline-1.0) | Quality-filtered English web text from Common Crawl. | 30% |
| Math | [Nemotron-CC-Math v1](https://huggingface.co/datasets/nvidia/Nemotron-CC-Math-v1) | Math web corpus built to preserve and surface high-value mathematical and code content. | 10% |
| Code | [Stack-Edu](https://huggingface.co/datasets/HuggingFaceTB/stack-edu) | Educational-quality subset of The Stack v2 (14 languages). | 30% |

Table 1: Continued-pretraining data mix.

We also conduct fine-grained data mixture selection experiments following the [RegMix](https://arxiv.org/abs/2407.01492) approach. Instead of manual data proportion adjustment, RegMix trains a large swarm of small proxy models with varying data mixtures and computes validation loss for each model. This data is then used to train a regression model, which is subsequently used for predicting the data mix with the lowest validation loss. Since our goal is to improve Finnish performance while preserving the original English performance, we modify the validation loss accordingly: English is scored one-sidedly against the base model, so that regressions are penalized while improvements earn no credit. However, we were not able to find stronger data mixes than the original manually selected data mix, as meaningful differences were hard to distinguish from noise.

### Selecting the Training Method

To select optimal training hyperparameters, we run experiments up to 10B tokens with varying learning rates and router training methods. A model learning rate of 1e-4 lowers training loss but causes severe gradient spikes, makes the router overconfident in its expert choices (its routing scores grow about four times larger than at 3e-5), and results in weaker downstream performance. The most stable results are acquired with LR 3e-5. Scores fall steadily for every rate above 3e-5, tested up to 2e-4.

Router freezing is common in finetuning and other small-budget adaptation, whereas [large-scale CPT experiments](https://arxiv.org/abs/2503.05029) suggest that trained MoE routers can remain balanced under substantial distribution shifts. We therefore compared freezing all routers with training them at either the model learning rate of 3e-5 or a reduced rate of 1e-5. In our 10B-token sweeps, all three settings performed within noise, while router entropy and load balance remained healthy. We use 1e-5 for the full training as a compromise: low enough to remain close to the pretrained routing while allowing adaptation over the much longer run.

### Pretraining Evaluation

We evaluate the Base model and the CPT checkpoints throughout training at approximately 20B token intervals. The goal is to measure both Finnish adaptation and retention of existing English, mathematical, and knowledge capabilities. All evaluations use the LM Evaluation Harness ([LumiOpen fork](https://github.com/LumiOpen/lm-evaluation-harness)) with vLLM. Each task uses the same few-shot count and generation settings at every checkpoint, so changes can be read as a trajectory rather than as isolated scores.  
  
The core battery covers English and Finnish reasoning with ARC Challenge (25-shot) and commonsense with GoldenSwag (Finnish variant human-translated from FinBench v2, five prompt variants; 10-shot), English knowledge with MMLU (5-shot), Finnish truthfulness, grammar, and fluency with TruthfulQA MC2, MultiBLiMP, and [LFBx](https://huggingface.co/datasets/openeurollm/multilingual-lingsoft-fluency-benchmark) (cloze, 0-shot), Finnish reading with Belebele (5-shot), English-to-Finnish and Finnish-to-English translation with Flores-200 (5-shot), and grade-school mathematics in both languages with GSM8K (5-shot). We also inspect generated answers: earlier training runs sometimes end GSM8K generations immediately, and the Base model often omits the required final-answer marker, so Base-to-CPT GSM8K differences are not treated as fully controlled comparisons.

#### Training Trajectory and Results

(table-2)=

| Task | Base | CPT 20B | CPT 223B | CPT merge |
| --- | --- | --- | --- | --- |
| ARC English | 0.736 | 0.725 | 0.718 | **0.742** |
| ARC Finnish | 0.641 | 0.679 | 0.685 | **0.699** |
| GoldenSwag English | 0.882 | 0.879 | 0.881 | **0.889** |
| GoldenSwag Finnish | 0.694 | 0.748 | **0.792** | 0.782 |
| MMLU | 0.826 | 0.825 | 0.800 | **0.831** |
| INCLUDE Finnish (accuracy) | 0.644 | 0.710 | 0.711 | **0.721** |
| Flores EN→FI (BLEU) | 23.17 | 27.34 | **28.31** | 28.15 |
| Flores FI→EN (BLEU) | 36.88 | 37.88 | 38.00 | **38.63** |
| GSM8K | 0.896\* | 0.908 | 0.876 | **0.915** |
| GSM8K Finnish | 0.526\* | 0.797 | 0.793 | **0.831** |
| MultiBLiMP Finnish | 0.949 | 0.983 | **0.989** | 0.983 |
| TruthfulQA Finnish | **0.524** | 0.511 | 0.496 | 0.502 |
| LFBx | 0.471 | 0.498 | 0.547 | **0.561** |
| Belebele Finnish | 0.931 | 0.926 | 0.931 | **0.937** |

Table 2: Pretraining evaluation of the Base model, CPT checkpoints at 20B and 223B tokens, and the selected CPT merge (50% 223B checkpoint, 40% 20B checkpoint, 10% Base), which is the starting point for context extension. \*Base GSM8K scores partly reflect answer formatting, because the Base model often omits the required final-answer marker; Base-to-CPT GSM8K differences are not fully controlled.

Most of the Finnish improvements are gained early. At about 20B tokens, Finnish GoldenSwag had already risen from 0.694 to 0.748, INCLUDE from 0.644 to 0.710 and Flores English→Finnish from 23.17 to 27.34 BLEU, while MMLU remained near Base (0.825 versus 0.826). By the final 223B-token checkpoint, Finnish GoldenSwag reached 0.792 and Flores 28.31 BLEU, but MMLU fell to 0.800 and Finnish TruthfulQA from 0.524 to 0.496. TruthfulQA declined in every CPT run we trained, in both languages, including the 10B-token sweeps and earlier 150B-token exploratory runs. We track it as a retention signal but do not optimize for it or use it to select checkpoints. Finnish GSM8K remained broadly flat across CPT (0.76–0.80). The largest MMLU drop occurred between 120B and 140B tokens, before the final learning-rate anneal. The anneal improved several metrics but did not recover that loss. The detailed impact of CPT progression is visualized in [Figure 6](#figure-6) and [Figure 7](#figure-7).

(figure-6)=

![Thirteen line plots, one per evaluation task, showing the change relative to Qwen3.5-35B-A3B-Base across the continued-pretraining run, plus a panel for the average change.](images/cpt-trajectory-per-task.png)

Figure 6: Change relative to Qwen3.5-35B-A3B-Base along the continued-pretraining trajectory, per task and on average.

(figure-7)=

![Two lines over training tokens showing average change for Finnish tasks rising to about +3.4 points while English tasks fall to about -1.6 points at 223B tokens, with the merged checkpoints marked.](images/cpt-trajectory-en-fi-average.png)

Figure 7: English and Finnish average change along the continued-pretraining trajectory. Finnish gains arrive early; English degrades slowly.

### Checkpoint Selection

Because the early checkpoint retains more general ability whereas the final checkpoint captures more Finnish adaptation, we use checkpoint merging to evaluate weight averages along the trajectory. We also speculate that this might counter the potential shortcomings of our data distribution, retaining some of the base model diversity.

The selected checkpoint combines 50% of the final checkpoint, 40% of the 20B-token checkpoint, and 10% of Base. This merge successfully recovers the English performance of the base model and even improves the Finnish performance of the final CPT checkpoint.

We experiment across 33 pairwise 50/50 merges and notice that different metrics peak on different pairs. For example, Base peaks with the 100B-token checkpoint for MMLU (0.840), showing that merged scores are not simple interpolations of their endpoints. Averaging all twelve saved checkpoints did not improve over the best pairwise or the selected merge. The strongest pairwise merge came from a 50/50 merge of the 20B and the final 223B token checkpoints.

We also experiment with merging in the base model. Adding 10% of the Base model improves the evaluation balance. This also seems to improve adaptability in subsequent context-extension and post-training experiments.

#### Fisher Analysis

We investigate whether our training causes loss of plasticity, where the learning rate annealing converges the model to a sharp and fragile loss landscape. Approaches to detect such sharp minima exist and are widely used. We estimate local curvature using the empirical Fisher trace, which computes the sum of squared gradients. The scalar tells us how sensitive the training loss is to small parameter changes on a given dataset (so-called *anchor*). A low Fisher trace means that the model sits in a flat and forgiving region where its weights can be adjusted without losing its capabilities. This helps against catastrophic forgetting as it can point out the fragile skills and layers. On top of that, it can be used to analyze which data can steer the model out of its minima or when training has moved into a safer region. This information is useful before merging weights as well.

Fisher trace analysis of our CPT run shows that the trace behaves well: it fell on most anchor texts in comparison to the base model. The trace rose during the annealing phase, mostly on Finnish and math anchor texts, but did not exceed the base model's trace. Thus, we concluded that merging is indeed possible. The minima where the model is sitting need to be flat when we average in the weights, which causes the weights to move a long way. Steep curvature on the loss landscape prevents the model from maintaining its learned capabilities as it could jump off its minima. After the merge, the model also sits in flatter minima than the base model on English and Finnish text.

### Finnish Factual Knowledge (fiwiki-mcq)

Standard pretraining benchmarks mostly test general reasoning, translation, and fluency in Finnish, leaving long-tail Finnish factual recall largely unmeasured. To get an indicative signal of how much Finland-specific knowledge our continued pretraining added, we built an internal closed-book multiple-choice evaluation (fiwiki-mcq) from Finnish Wikipedia. All questions are asked in Finnish across topics ranging from global facts to obscure local Finnish subjects, so comparing performance across specificity tiers separates Finnish factual knowledge from Finnish language ability. We sampled 6,507 articles across four strata of cross-lingual Wikipedia coverage (0, 1–5, 6–20, and 21+ other-language editions via Wikidata sitelinks), topped up with Finland-linked articles that have six or more other editions, so internationally known Finnish topics are represented. Claude Sonnet 5.5 generated 1 to 3 four-option questions per article, and Claude Opus 5.5 audited each question against its source article with shuffled options and without seeing the answer key, discarding items that failed blind answering, single-correctness, self-containment, or answer-leakage checks. Opus also rated each kept question on a 1 to 5 Finland-specificity scale, grouped into Global (1), International (2–3), National (4), and Local (5), leaving 7,885 test questions across 5,825 articles. Because the questions and specificity scores are model-generated and have not yet been human-validated, these results should be treated as indicative.

(table-3)=

| **Model** | **Global (n=3,628)** | **International (n=368)** | **National (n=2,838)** | **Local (n=1,051)** | **Macro avg** |
| --- | --- | --- | --- | --- | --- |
| Qwen3.5-35B-A3B-Base | 71.7 | 60.3 | 46.7 | 41.4 | 55.0 |
| Poro 3 Base (Stage 3m) | 74.6 | 73.4 | 63.0 | 51.4 | 65.6 |

Table 3: 5-shot log-likelihood accuracy (%) on fiwiki-mcq (chance = 25%), grouped by Finland-specificity. Macro avg is the unweighted mean across the four tiers. Poro 3 Base (Stage 3m) is the merged, 256k context-extended base checkpoint used as the starting point for SFT.

Poro 3 Base improves over Qwen3.5-35B-A3B-Base by 10.6 points on the macro average, and the gains concentrate in Finland-specific knowledge. A separate split based only on cross-lingual Wikipedia coverage, without model-generated specificity ratings, shows the same pattern: an 11.2-point gain on Finnish-only topics compared with 6.0 points on widely covered topics.

We also run this evaluation across the complete checkpoint lineage and observe continuous improvement on national and local tasks (see [Figure 8](#figure-8)). Whereas checkpoint merging degrades these capabilities, the context-extension stage described in the following section recovers them.

(figure-8)=

![fiwiki-mcq accuracy by knowledge scope across the checkpoint lineage, with a bar panel showing the change against the base model.](images/fiwiki-mcq-knowledge-scope.png)

Figure 8: fiwiki-mcq accuracy by knowledge scope across the checkpoint lineage. The gains concentrate in Finland-specific knowledge.

## Context Extension

Qwen3.5-35B-A3B-Base natively handles a 256k token sequence length. Our continued pretraining is conducted with a sequence length of 8k tokens, which weakens the model’s long-context ability. The CPT checkpoint performs well on sequences of up to 8k tokens, but at 16k tokens it already performs considerably worse than the base model. The goal of this stage is to restore the 256k context length capability while maintaining the capabilities acquired during CPT.

### Approach

We use a three-stage curriculum (64k, then 128k, then 256k) trained with Megatron-LM. The data is sampled from the CPT collection, and every stage keeps a share of short documents. The three stages use 23B tokens in total, and we evaluate the long-context capability with a subset of tasks from the RULER evaluation benchmark.

As attention on long sequences is compute- and memory-heavy, and the best parallel layout shifts with sequence length, we probe the optimal configuration with short runs. We tune attention tensor parallelism, expert tensor parallelism, expert parallelism, context parallelism, and activation recomputation per stage, resulting in 2.1× faster overall training than our starting layout.

#### Curriculum

(table-4)=

| | **Stage 1** | **Stage 2** | **Stage 3** |
| --- | --- | --- | --- |
| Sequence length | 64k | 128k | 256k |
| Tokens | 11.2B | 7.2B | 5.0B |
| Peak LR | 8e-6 | 6e-6 | 4e-6 |

Table 4: Context-extension curriculum. Sequence length rises stage by stage as the token budget and peak learning rate fall.

We keep the number of tokens per step constant at 4M, i.e., the number of samples per training batch decreases as sequence lengths grow. Each stage also gets its own bounded LR peak. With our step counts, a single cosine schedule across all stages would start the 256k stage at only about 1e-6. Instead, each stage partially resets to a peak below the previous one but above the previous stage's end, then anneals (see [Table 4](#table-4)). Only the last stage anneals to a true floor. Small-scale experiments on a 1.4B dense model support this decision: a schedule whose later stages run at a very low LR scores worse. The MoE router uses a learning rate of one-third of the general LR following the CPT stage.

The main benefit of dividing context extension into three stages is the saved compute, as the whole training is not carried out with the full 256k sequence length.

#### Data

All training data comes from the CPT collection plus [FinePDFs-Edu](https://huggingface.co/datasets/HuggingFaceFW/finepdfs-edu), [HPLT 4.0 English](https://hplt-project.org/datasets/v4.0), and [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu). We select documents by length and language, so that each stage matches the curriculum in [Table 4](#table-4).

Long Finnish documents are a scarce resource, with documents of at least 128k tokens totaling a mere billion tokens. Each stage draws its long documents from its own length band: 32k–64k, 64k–128k, and 128k and above. This way, the longest documents are saved for the 256k stage. Shorter data may overlap between stages by design as each stage contains a replay of shorter sequences to retain the performance on them. We then supplement the data mix with other languages and domains to align with the CPT mix of 30% Finnish, 30% English, 30% code, and 10% math.

#### Evaluation

Long-context ability is measured with a subset of the RULER benchmark from 4k to 256k token context lengths during development. We use the mean of the six needle-in-a-haystack (NIAH) tasks as the main signal (single_1, multikey_1/2/3, multiquery, multivalue). General and Finnish capability is checked with selected English benchmarks, their Finnish counterparts, and the FinBench v2 aggregate (short-context only).

### Context Extension Results

#### Long-Context (RULER, Mean of the Six NIAH Tasks)

(figure-9)=

![Heatmap of RULER needle-in-a-haystack accuracy, six checkpoints by five context lengths from 4k to 256k. The base model holds throughout, the two continued-pretraining checkpoints collapse early, and each extension stage repairs the next length.](images/ruler-niah-heatmap.svg)

Figure 9: RULER, mean of the six needle-in-a-haystack tasks, by context length. Shading runs red to green across the range; blank cells were not evaluated.

[Figure 9](#figure-9) shows our long context evaluations for various context lengths. Each stage progressively repairs the next length category: models show strong performance up to their trained length and degrade beyond it. The latter stages also maintain the performance on shorter context lengths.

#### General and Finnish Capability

To verify that our context extension is not harmful to the capabilities acquired and maintained during CPT, we also evaluate the context-extended checkpoint on various pretraining benchmarks. The scores show no degradation and in fact improve slightly. [Table 5](#table-5) contains detailed evaluation scores.

(table-5)=

| Task | Base | CPT | Stage 3 |
| --- | --- | --- | --- |
| MMLU (5-shot) | .827 | .800 | .820 |
| gsm8k | .870 | .854 | .877 |
| hellaswag | .856 | .844 | .855 |
| MMLUX-fi | .779 | .774 | .789 |
| FinBench v2 aggregate | .697 | .706 | .740 |

Table 5: General and Finnish capability before and after context extension.

#### Merging Before or After Extension

To test whether context extension is best introduced before or after checkpoint merging, we train both the unmerged final checkpoint of the CPT stage and the selected merged checkpoint through Stages 1 and 2 of context extension. Starting from the merged checkpoint results in better performance on every long-context and headline metric we compare (see [Table 6](#table-6)). Only the merged lineage is extended to 256k. We also tested merging after context extension but were not able to see a similar increase in performance.

(table-6)=

| | **Unmerged start** | **Merged start** |
| --- | --- | --- |
| Stage 2, RULER NIAH mean at 128k | .886 | .921 |
| Stage 2, MMLU (5-shot) | .795 | .824 |
| Stage 2, FinBench v2 aggregate | .715 | .735 |

Table 6: Starting context extension from the merged rather than the unmerged checkpoint.

## Supervised Finetuning

Since our continued pretraining starts from the Qwen base model, we inherit none of Qwen's post-training: the context-extended checkpoint is a pure language model with no instruction-following, chat, or tool-use behavior of its own. The entire post-training stack therefore has to be rebuilt, covering a broad mixture of capabilities rather than a narrow language adaptation.

We finetune the context-extended checkpoint with supervised finetuning (SFT) to train the model to respond to user queries. We train on reasoning datasets covering math, coding, general knowledge, instruction-following, tool calling, and chat.

### Data Mix

We use [Silo SFT v1](https://huggingface.co/datasets/LumiOpen/Silo-SFT-v1), our novel reasoning SFT data seeded with prompts from existing datasets. To generate this dataset, we built our own [synthetic data pipeline](https://rocm.blogs.amd.com/artificial-intelligence/silo-sft-pipeline/README.html). We decontaminate the dataset and remove samples from sources that do not have permissive licenses. We translate the SFT data mix to Finnish using [Gemma4-31B](https://huggingface.co/google/gemma-4-31B-it). We run heuristic checks on the translations before adding them to the Finnish set. These checks include comparing each translation’s length with the length of its source text and filtering out repetitive translations. [Figure 10](#figure-10) shows the domain coverage of our SFT data mix.

(figure-10)=

![Pie chart of the supervised finetuning data mix over 9,851,978 samples, 5,097,844 English and 4,754,134 Finnish: math 25.3 percent, code 22.5 percent, knowledge 11.1 percent, writing 10.8 percent, reasoning 9.1 percent, science 7.0 percent, language 6.3 percent, instruction 5.9 percent and other 2.1 percent.](images/sft-data-mix.png)

Figure 10: Supervised finetuning data mix, as a share of samples per domain across English and Finnish.

### Data Preprocessing

For the Finnish samples, we use the Finnish prompt and final answer but keep the untranslated (English) reasoning trace. Our early experiments show that reasoning in Finnish significantly underperforms compared to English and leads to more degenerate looping behavior during inference. We plan to explore non-English reasoning further in future work. We repeat the Finnish portion twice and use the English portion once. Thus in one epoch the model sees each Finnish sample twice and each English sample once.

### Hyperparameters

We run finetuning with [Megatron-LM](https://github.com/OpenEuroLLM/NVIDIA-Megatron-LM/tree/poro3-sft) using a sequence length of 32,768 with packing and router weights frozen. Our hyperparameters are detailed in [Table 7](#table-7).

(table-7)=

| **Hyperparameter** | **Value** |
| --- | --- |
| Precision | bf16 |
| Sequence length | 32,768 |
| Global batch size | 128 |
| Epochs | 1 |
| Optimizer | Adam |
| LR scheduler | Linear warmup, linear decay |
| Gradient clipping | 1.0 |
| Min learning rate | 1e-6 |
| Peak learning rate | 1e-5 |

Table 7: Supervised finetuning hyperparameters.

### Post-Training Evaluation Suite

We evaluate our post-trained checkpoints on an extensive suite of English and Finnish post-training benchmarks. We evaluate all our post-trained checkpoints as reasoning models with a token budget of 32,768, temperature of 0.6 and top_p of 0.95. We report avg@64 for the AIME benchmarks.

We run most of our evaluations with [lighteval](https://github.com/huggingface/lighteval). For tasks that are not included in lighteval, we migrate the benchmarks to our [lighteval fork](https://github.com/LumiOpen/lighteval).

[Table 8](#table-8) lists our post-training evaluation set:

(table-8)=

- **Reasoning**
  - GPQA Diamond
  - GPQA Diamond-FI
  - BigBenchHard
- **Instruction-following\***
  - IFEval
  - IFEval-FI
  - IFBench
  - Multi-IF
- **Math**
  - AIME25
  - AIME25-FI
  - AIME26
  - AIME26-FI
  - MATH500
  - MATH500-FI
- **Coding**
  - HumanEval+
  - MBPP+
  - LiveCodeBench v6
- **Tool calling**
  - BFCL\*\*
- **Chat**
  - MTBench\*\*\*
  - MTBench-FI\*\*\*
- **Cultural knowledge**
  - INCLUDE-FI
- **Long-context**
  - LongBench v2

Table 8: Post-training evaluation set.

\* We report prompt-loose accuracy on instruction-following benchmarks; for Multi-IF, we average prompt-loose accuracy across all turns.

\*\* For BFCL, we use the single-turn AST live and non-live portions.

\*\*\* For MTBench English and Finnish, we use Qwen3.6-35B-A3B as judge on a scoring scale of 1–5 (higher is better).

### SFT Results

The numbers in this section come from the SFT checkpoint, an intermediate stage of the Poro 3 pipeline rather than the final model. Qwen3.5-35B-A3B, the reference it is compared against, is a fully post-trained release. SFT establishes the reasoning format and the Finnish capabilities that our reinforcement learning stage then builds on, so the comparisons below mark a midpoint in the pipeline rather than its outcome. For the final Poro 3 results, see the RL results section at the end of the Reinforcement Learning chapter.

#### English

##### English Math

(table-9)=

| | MATH500 | AIME25 avg@64 | AIME26 avg@64 |
| --- | --- | --- | --- |
| **Poro 3 SFT (ours)** | 98.6 | 71.7 | 76.2 |
| Qwen3.5-35B-A3B | **99.0** | **85.1** | **86.0** |
| Olmo-3-7B-Think | 96.4 | 65.7 | 66.3 |
| Poro 2 Long Math SFT | 94.8 | 48.1 | 60.3 |

Table 9: English math results for Poro 3 SFT, our checkpoint before the reinforcement learning stage.

##### Instruction-Following

(table-10)=

| | IFEval | IFBench | Multi-IF |
| --- | --- | --- | --- |
| **Poro 3 SFT (ours)** | **88.7** | 57.7 | **85.0** |
| Qwen3.5-35B-A3B | 83.7 | **62.7** | 81.0 |
| Olmo-3-7B-Think | 85.4 | 42.7 | 78.9 |

Table 10: English instruction-following results for Poro 3 SFT, our checkpoint before the reinforcement learning stage.

##### Reasoning and Code

(table-11)=

| | GPQA Diamond | HumanEval+ | MBPP+ | LiveCodeBench v6 |
| --- | --- | --- | --- | --- |
| **Poro 3 SFT (ours)** | 68.2 | 92.9 | **80.7** | **57.3** |
| Qwen3.5-35B-A3B | **82.8** | **93.1** | 79.7 | 49.3 |
| Olmo-3-7B-Think | 40.9 | 90.8 | 78.9 | 47.0 |

Table 11: English reasoning and code results for Poro 3 SFT, our checkpoint before the reinforcement learning stage.

##### Long-Context, Tool-Calling, and Chat

(table-12)=

| | LongBench v2 | BFCL | MTBench |
| --- | --- | --- | --- |
| **Poro 3 SFT (ours)** | 51.7 | **81.2** | **4.17** |
| Qwen3.5-35B-A3B | **55.3** | 80.9 | 3.62 |
| Olmo-3-7B-Think | 33.2 | 72.1 | 3.61 |

Table 12: English long-context, tool-calling and chat results for Poro 3 SFT, our checkpoint before the reinforcement learning stage.

Tables [9](#table-9), [10](#table-10), [11](#table-11), and [12](#table-12) show our evaluation results for English capabilities. In math, Qwen outperforms our SFT checkpoint on the AIME benchmarks but considering that our checkpoint has not yet been through RL, these are encouraging results. We also compare our current SFT checkpoint with our previous release, Poro 2 Long Math SFT, which was trained on top of a Poro 2 base (derived from Llama 3.1 8B Base) with data from Llama Nemotron Math. Our math scores, especially in the AIME benchmarks, have improved dramatically from our previous release.

In instruction-following, coding, reasoning, tool-calling, chat, and long-context, Poro 3 SFT is on par with Qwen or even exceeds it in some benchmarks. LiveCodeBench is a notable example of this, where Poro 3 SFT outscores Qwen by 8 percentage points. This is due to Qwen's long reasoning traces that exceed the maximum context length of 32,768 in our evaluations. We found that on LiveCodeBench, Qwen reaches the context length limit before it can generate the answer 47.3% of the time compared to Poro 3 where this happens only 4.2% of the time.

Overall, these results show the strength of our SFT data mix and training pipeline on a broad range of capabilities. These remain intermediate results. Our reinforcement learning stage addresses the identified gaps — Finnish instruction-following above all — and [Figure 16](#figure-16) and [Figure 17](#figure-17) in the next section show where each benchmark ends up after the full pipeline.

#### Finnish

##### Finnish Math

(table-13)=

| | MATH500-FI | AIME25-FI avg@64 | AIME26-FI avg@64 |
| --- | --- | --- | --- |
| **Poro 3 SFT (ours)** | **97.6** | 69.3 | 75.2 |
| Qwen3.5-35B-A3B | **97.6** | **77.6** | **83.3** |
| Olmo-3-7B-Think | 81.2 | 43.8 | 38.3 |
| Poro 2 Long Math SFT | 92.0 | 39.2 | 46.2 |

Table 13: Finnish math results for Poro 3 SFT, our checkpoint before the reinforcement learning stage.

##### Instruction-Following, Reasoning, and Chat

(table-14)=

| | IFEval-FI | GPQA Diamond-FI | MTBench-FI |
| --- | --- | --- | --- |
| **Poro 3 SFT (ours)** | 51.4 | 70.7 | 3.62 |
| Qwen3.5-35B-A3B | **73.6** | **78.3** | **3.74** |
| Olmo-3-7B-Think | 44.4 | 40.4 | 0.73 |

Table 14: Finnish instruction-following, reasoning and chat results for Poro 3 SFT, our checkpoint before the reinforcement learning stage.

In the Finnish math benchmarks ([Table 13](#table-13)), Poro 3 SFT scores are below Qwen's, but as with the English math results, these are encouraging for a model that has only been through SFT. Similar to the English math scores, Poro 3 SFT shows significant improvement on Finnish math compared to our previous release, Poro 2 Long Math SFT. Olmo has weak Finnish capabilities in general and often responds to Finnish prompts in English.

Qwen significantly outperforms our SFT checkpoint in Finnish instruction-following. We think this is because translating precise instruction-following data without post-translation validation produces samples where the responses violate the constraints. This suggests that obtaining multilingual precise instruction-following data requires a more sophisticated translation pipeline with post-translation validation. Alternatively, an AutoIF-like pipeline for generating multilingual constraints and responses might be more suitable for high-quality instruction-following data in a target language.

## Reinforcement Learning

Following our [Poro 2 Long](https://rocm.blogs.amd.com/artificial-intelligence/rl-training-playbook/README.html) release, we finalize our training with a reinforcement learning (RL) stage. Whereas our previous RL pipeline focused only on math capabilities with verifiable rewards, this time we extend our RL environments to instruction-following and general answer quality. These new RL environments follow the approach described in the [Olmo 3 paper](https://arxiv.org/abs/2512.13961) and utilize their [Dolci-Think-RL-7B](https://huggingface.co/datasets/allenai/Dolci-Think-RL-7B) dataset. For RL training we use our fork of [Prime-RL](https://github.com/LumiOpen/prime-rl/tree/poro3).

Our math environment has remained identical to that of Poro 2 Long, relying on the [math-verify](https://github.com/huggingface/Math-Verify) library for validating the correctness of the generated answers with the prompts sourced from the [KlearReasoner-MathSub-30K](https://huggingface.co/datasets/Kwai-Klear/KlearReasoner-MathSub-30K) dataset.

Our newly introduced instruction-following environment implements the same constraint set and verification functions as the [open-instruct](https://github.com/allenai/open-instruct) framework used in Olmo 3 training. Identical behavior is critical to ensure compatibility with the Dolci-Think-RL-7B dataset.

Whereas these math and instruction-following environments are based on verifiable rewards, such programmatic verification is often not possible for more complex tasks. To this end, our third RL environment utilizes an LLM judge prompted to evaluate the overall quality of the generated response, including aspects such as helpfulness, accuracy, and appropriate level of detail.

To assess the impact of judge capabilities, we conduct experiments with [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B), [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), and [GLM-5.2](https://huggingface.co/zai-org/GLM-5.2) as the judges. Across downstream evaluations, Qwen3.8-27B and GLM-5.2 produce comparable results, while the smaller Qwen3.5-4B judge offers no meaningful improvement over the unjudged baseline. Given that Qwen3.8-27B matches GLM-5.2 in quality at a fraction of the computational cost, we select it as our judge model for subsequent experiments.

### Multilinguality in RL

For multilingual RL support, we translate the Dolci-Think-RL-7B dataset into Finnish using [Gemma4-31B](https://huggingface.co/google/gemma-4-31B-it). For the LLM judge environment this process is trivial as the conversations can be directly machine translated. For the IF environment, however, a more complex process is required due to the prompts containing constraints that have to align with the verification code.

The IF subset of Dolci-Think-RL-7B is created by first sourcing a collection of prompts from various chat datasets and subsequently adding synthetic constraints into the prompts. Metadata describing these constraints is also stored so that the correct verification can be executed on the generations. Mistranslations in these constraints would result in false-negative verifications, introducing noise into the training signal. To circumvent this issue, we create a Finnish equivalent of the code base for creating and verifying these constraints. We then strip the constraints from the original English prompts, translate only the stripped prompt and resynthesize the Finnish constraints into the translations based on the constraint metadata. In rare cases the metadata is also altered to align with the translation. An example of this process is presented in [Table 15](#table-15).

(table-15)=

| **Component** | **English** | **Finnish** | **Action** |
| --- | --- | --- | --- |
| **Question** | Write a Python function to remove duplicate words from a string while maintaining the original order. | Kirjoita Python-funktio, joka poistaa duplikaattisanat merkkijonosta säilyttäen sanojen alkuperäisen järjestyksen. | Machine translated |
| **Constraint 1** | The first word of each sentence should be the word **relation**. | Jokaisen lauseen ensimmäisen sanan tulee olla sana **suhde**. | Resynthesized (keyword adapted) |
| **Constraint 2** | In your entire response, refrain from the use of . (dots) as punctuation. | Koko vastauksessasi vältä . (eli pisteiden) käyttöä välimerkkinä. | Resynthesized |
| **Verifier metadata** | first_word: 'relation' | first_word: 'suhde' | Adapted |

Table 15: How one English instruction-following sample is adapted into Finnish, component by component.

We further target the multilingual capabilities with a language consistency penalty, which is added into the IF and general environments. We use the [FastText Language Identification](https://fasttext.cc/docs/en/language-identification.html) model to detect the language of the original prompt and the generated rollout. The language confidence of the rollout for the detected prompt language is used as the language score. This language score is added into the actual environment reward in a multiplicative manner with an adjustable weight:

```text
reward = reward * (1.0 - w + w * language_score)
```

The weight controls the maximal penalty for a wrong language answer.

To validate our language score penalty, we conduct experiments using our own Qwen3.5-4B SFT checkpoint and 2 English and 2 Finnish RL environments. We track two primary signals throughout training: the per-environment reward and the language consistency score. Language score is applied only for the Finnish versions of environments with weights 0.01, 0.2, and 0.9. [Figure 11](#figure-11) illustrates the evolution of these metrics over training.

(figure-11)=

![Six panels showing reward and language score over training steps for the rubric_judge, rubric_judge_fi and dolci_ifeval_fi environments at language-penalty weights 0.9, 0.2 and 0.01.](images/rl-language-penalty-weights.png)

Figure 11: Reward and language score under three language-consistency penalty weights. A weight of 0.9 maximizes language score at the cost of reward; 0.01 lets Finnish prompts drift to English.

The plots show a tradeoff controlled by the language score weight. A higher weight of 0.9 produces the best language scores but lower rewards, since correct answers in the wrong language are penalized more heavily. A lower weight of 0.01 starts strong on rewards, but as training progresses the model begins answering in English rather than Finnish, causing language scores and eventually rewards to drop.

Downstream evaluation on IFEval-FI confirms these trends. All weight settings improve instruction-following over the SFT base, but at 0.01 nearly one in four responses drifts to English, whereas weight 0.2 leads to a strong enough penalty to maintain language consistency without constraining the task reward. Based on these results, we select a language penalty weight in the 0.1–0.2 range for subsequent experiments.

### Repetition Penalty

During development we test our RL pipeline with smaller 4B SFT models. One observation we made is the tendency of these models to get stuck in repetition loops, in particular with lower temperature settings. Although this issue is at least partially related to the small model size, we remedy it with a targeted RL environment. This environment detects repeated blocks of 30 words in the rollouts. We only focus on these very long repetitions as short repetitions appear naturally in healthy reasoning traces. The reward is then computed based on the coverage of repetitions in the full rollouts, which lets us detect even small differences within a group of rollouts. Whereas the other environments use temperature 1.0 for rollout sampling, this environment uses temperature 0.6 to amplify this looping behavior. No additional data is needed for this environment as we can utilize the same prompts used in the other environments.

We experiment with this environment independently to verify whether such a penalty has detrimental side effects. To this end, we evaluate the impact of this RL training after 100 steps. The results are in [Figure 12](#figure-12). The repetition environment is successful at removing undesired repetition as is evident from the generation budget cap-hit rates. On AIME25 and GPQA Diamond the cap-hit rates drop dramatically from 13.4% to 2.2% and from 19.7% to 0.0%, respectively. On instruction-following benchmarks the impact is not as drastic, but still considerable. Moreover, this penalty does not seem to have a detrimental effect on the evaluation scores, instead occasionally improving them as the cap-hit samples tend to produce zero scores.

(figure-12)=

![Connected dot plot of four benchmarks before and after 100 steps of repetition-penalty RL. Cap-hit rates fall on every benchmark, most steeply on GPQA Diamond, while the scores beside them hold level or rise.](images/repetition-penalty.svg)

Figure 12: Impact of repetition penalty RL after 100 steps. Cap-hit rates fall on every benchmark; scores hold or improve.

### Experimental Setup

Each run uses GRPO with DPPO-style advantage masking (mask_low=0.2, mask_high=0.2), a constant learning rate of 1e-6, and gradient clipping at max_norm=1.0. No reference policy KL anchor is used (kl_tau=0). The sequence length is 32,768 tokens throughout. We allow an async level of at most 8 training steps between the trainer and inference engine.

Each step samples a batch of 128 prompts and 8 rollouts per prompt, totaling 1,024 rollouts (64 prompts for the length penalty experiment). A zero-advantage filter is applied to maintain a constant effective batch size for every training step and an oversampling factor of 2 is used to maintain a consistent workload on the inference engines. The policy runs at temperature 1.0. Compute is split across 8 nodes: one for the trainer, one for the judge, and six for rollout generation. The trainer uses FSDP, whereas the inference relies on plain data parallelization.

### Training Stages

#### Stage 1. Repetition Pre-Stage (100 Steps)

As the first RL stage, we run a short 100-step pass with the repetition penalty environment on math prompts only, starting from our SFT checkpoint. The repetition environment reduces loop rate by 50–80% across all tasks — from 19.7% to 10.7% on IFBench and from 5.2% to 1.7% on AIME25 — with no measurable change in task scores (see [Figure 13](#figure-13)).

(figure-13)=

![Connected dot plot of six benchmarks before and after the Stage 1 repetition pre-stage pass. Loop rates fall on every task, by roughly half or more, while the scores beside them stay put apart from a rise on IFBench.](images/repetition-stage1.svg)

Figure 13: Stage 1 repetition pre-stage. Loop rates fall by 50–80% on every task while benchmark scores stay put.

#### Stage 2. Reasoning RL (Up to 2,000 Steps)

The second RL stage focuses on the actual model reasoning capabilities and utilizes math, IF, and judge environments for both languages. The training batch splits evenly across all six environments. The four non-math environments additionally apply a language-consistency reward with weight 0.2, scored on the final answer only; the reasoning trace language is not penalized. The overall training progress is visualized in [Figure 14](#figure-14).

(figure-14)=

![Reward rising and mean output tokens rising over roughly 1,750 steps of reasoning reinforcement learning, shown across three run segments.](images/rl-reasoning-reward-output-tokens.png)

Figure 14: Stage 2 reasoning RL. Reward improves across all six environments while mean output length grows several-fold.

All six environments improve throughout training. Across all task families, Finnish environments improve faster than their English counterparts — starting further from the ceiling, they benefit more from the RL signal. The EN–FI reward gap narrows consistently across all three families over the course of training.

A consistent side effect is a substantial increase in mean output length — 5–6× for reasoning and instruction-following tasks, 2–3× for open-ended generation — despite length never being a training objective.

#### Stage 3. Repetition Post-Stage

We expect residual looping to account for the output-length increase seen in Stage 2, so we re-run the repetition environment on the resulting checkpoint. The second repetition pass, however, has almost no effect on output length or loop rate, indicating that the verbosity at this stage is not loop-driven. We thus target excess reasoning directly, in a further stage with an explicit length penalty.

#### Stage 4. Reasoning Length Penalty

As the repetition environment did not reduce output length in Stage 3, we apply a direct within-group length penalty during RL training. Each rollout's reward is reduced by `0.05 × pass_rate × (rollout_len / group_max_len)`. Only the within-group spread affects the advantage, so the shortest rollout in a group is effectively unpenalized; the longest is penalized by at most 2.5% of its reward at a 50% group pass rate.

Early experiments with this penalty show quick regression in multi-turn performance. We alleviate this by creating new multi-turn IF environments to broaden instruction-following coverage during training. Training reward stays flat throughout the run while output length continues to decrease, reaching around 1.8k tokens per response toward the end of training (see [Figure 15](#figure-15)). We evaluate checkpoints throughout the run and select step 600 as the best trade-off between token efficiency and task score retention. The following section discusses the evaluation results in detail.

(figure-15)=

![Reward holding flat at about 0.76 while mean output tokens fall from roughly 12,000 to 1,500 over about 1,550 training steps.](images/rl-length-penalty-reward-output-tokens.png)

Figure 15: The within-group length penalty cuts mean output length by roughly 8x while reward stays flat.

### RL Results

The full RL pipeline — SFT → repetition pre-stage → reasoning RL → repetition post-stage → length penalty — produces consistent improvements on every benchmark, with the largest gains in instruction-following and the smallest on the MBPP+ coding benchmark. Most of these gains emerge during the reasoning RL stage, which focuses solely on the capabilities of the model. The improvements remain consistent on all Finnish evals as well, although the RL pipeline relies solely on machine-translated and synthetic Finnish data.

During the length penalty stage instruction-following output length drops by 75–90% while scores across all IF benchmarks stay at the same level or improve slightly — IFBench, Multi-IF, and Multi-IF-FI all increase. Math output length falls by 27–30%, with scores remaining close to the base. This pattern shows the model correctly distinguishes between tasks that benefit from extended reasoning and tasks that do not, producing longer outputs where they help and writing concisely where they do not. Overall, a mild length penalty with appropriate training coverage is enough to recover inference efficiency without giving up task performance.

[Figure 16](#figure-16) and [Figure 17](#figure-17) trace one representative benchmark per task family across SFT and the four RL stages, in English and Finnish, against the Qwen3.5-35B-A3B reference. [Figure 2](#figure-2) and [Figure 4](#figure-4) at the start of this post give the complete picture for the final checkpoint.

(figure-16)=

![Six line plots, one English benchmark per task family, tracking SFT, repetition pre-stage, reasoning RL, repetition post-stage and length penalty against a dashed Qwen3.5-35B-A3B reference. IFBench ends 20.0 points above Qwen and LiveCodeBench v6 14.3 above, while GPQA Diamond ends 11.1 below.](images/post-training-stages-english.png)

Figure 16: One representative English benchmark per task family across the post-training stages. The dashed line is Qwen3.5-35B-A3B.

(figure-17)=

![Four line plots, one Finnish benchmark per task family, tracking SFT, repetition pre-stage, reasoning RL, repetition post-stage and length penalty against a dashed Qwen3.5-35B-A3B reference. MultiIF-FI jumps during reasoning RL to end 8.5 points above Qwen, INCLUDE-FI ends 4.8 above, and GPQA Diamond-FI ends 7.0 below.](images/post-training-stages-finnish.png)

Figure 17: One representative Finnish benchmark per task family across the post-training stages. The dashed line is Qwen3.5-35B-A3B.

We also measure language consistency using fastText language identification on the model's answer portion, excluding the reasoning trace. Finnish consistency stays at 99–100% on both AIME26-FI and GPQA Diamond-FI throughout all training stages, confirming that the model answers in Finnish reliably regardless of the training phase. The fraction of responses hitting the maximum token limit starts near zero at the base model and remains low throughout. These results show that post-training does not affect the model's ability to produce complete, well-formed Finnish responses.

## Summary

This playbook presents a complete training pipeline for the Poro 3 model family. Poro 3 shows that a strong multilingual base model can be specialized toward a lower-resource language with continued pretraining, checkpoint merging, and post-training. The final model exceeds the model it was adapted from across Finnish benchmarks while maintaining its original English capabilities.

Continued pretraining remains effective even on a base model that already has substantial Finnish exposure. Over 223B tokens, Finnish GoldenSwag rises from 69.4% to 79.2%, English-to-Finnish translation from 23.17 to 28.31 BLEU, and Finnish fluency from 47.1% to 54.7%. Our results also suggest that most of these improvements arrive early: even an additional 20B training tokens can provide considerable gains. Rather than selecting a single CPT endpoint, we merge a weighted combination of the final checkpoint, the 20B checkpoint, and the base model. Merging provides an efficient tool for balancing domain adaptation and catastrophic forgetting and substantially reduces how precisely the data mixture has to be tuned.

Our post-training relies on supervised finetuning, carried out entirely on synthetically generated data, as well as on a multi-stage reinforcement learning pipeline, resulting in considerable improvements in Finnish instruction-following and reasoning performance. The final model finishes ahead of Qwen3.5-35B-A3B on instruction-following in both languages — on IFEval by 11.1 points in English and by 6.3 points in Finnish — and ahead on Finnish cultural knowledge.

Reinforcement learning is also a practical instrument for shaping generation behavior, not only task accuracy. A dedicated repetition environment, rewarding only the absence of long repeated blocks, cuts loop rates by 50–80%. Separately, a conservative length penalty reduces output length by 62% on average across all benchmarks, while maintaining the model's ability to distinguish correctly between tasks that need extended reasoning and tasks that do not.

Several directions remain open. Qwen3.5-35B-A3B is a vision-language model, and our pipeline operates on the language model alone: the visual encoder is detached before continued pretraining and is neither trained nor evaluated at any later stage. We therefore make no claim that the original multimodal behavior survives the language-only adaptation, and reattaching the encoder to the adapted weights is untested. Preserving or restoring visual capability is left for future work.

A second direction concerns the Finnish instruction-following data. As noted in the post-training evaluation, translating precise instruction-following samples without post-translation validation produces responses that violate the very constraints they are meant to satisfy, and this is the clearest weakness in our SFT mix. A translation pipeline with constraint-level verification after translation, or an AutoIF-style pipeline that generates constraints and responses natively in the target language, is the natural next step and is the single change we expect to move Finnish instruction-following the most.

Finally, the length penalty buys its token efficiency at a small but consistent cost in mathematics. Preliminary on-policy distillation (OPD) experiments recover the mathematical accuracy without affecting other capabilities. These runs are not yet mature enough to form part of the released pipeline, so we leave distillation as a post-RL repair step to future work.

The full pipeline adapts a state-of-the-art base model to a new language at a small fraction of the cost of training one from scratch. The models, the training data, and the code are released openly, and this playbook documents the decisions behind them to support the reproduction, inspection, and redirection of the pipeline to other domains.

## Disclaimers

The information presented in this document is for informational purposes only and may contain technical inaccuracies, omissions, and typographical errors. The information contained herein is subject to change and may be rendered inaccurate for many reasons, including but not limited to product and roadmap changes, component and motherboard version changes, new model and/or product releases, product differences between differing manufacturers, software changes, BIOS flashes, firmware upgrades, or the like. Any computer system has risks of security vulnerabilities that cannot be completely prevented or mitigated. AMD assumes no obligation to update or otherwise correct or revise this information.  However, AMD reserves the right to revise this information and to make changes from time to time to the content hereof without obligation of AMD to notify any person of such revisions or changes.

THIS INFORMATION IS PROVIDED ‘AS IS.” AMD MAKES NO REPRESENTATIONS OR WARRANTIES WITH RESPECT TO THE CONTENTS HEREOF AND ASSUMES NO RESPONSIBILITY FOR ANY INACCURACIES, ERRORS, OR OMISSIONS THAT MAY APPEAR IN THIS INFORMATION. AMD SPECIFICALLY DISCLAIMS ANY IMPLIED WARRANTIES OF NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR ANY PARTICULAR PURPOSE. IN NO EVENT WILL AMD BE LIABLE TO ANY PERSON FOR ANY RELIANCE, DIRECT, INDIRECT, SPECIAL, OR OTHER CONSEQUENTIAL DAMAGES ARISING FROM THE USE OF ANY INFORMATION CONTAINED HEREIN, EVEN IF AMD IS EXPRESSLY ADVISED OF THE POSSIBILITY OF SUCH DAMAGES.

AMD, the AMD Arrow logo and combinations thereof are trademarks of Advanced Micro Devices, Inc. Other product names used in this publication are for identification purposes only and may be trademarks of their respective companies.

© 2026 Advanced Micro Devices, Inc. All rights reserved.
