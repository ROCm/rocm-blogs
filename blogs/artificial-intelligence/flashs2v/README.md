---
blogpost: true
blog_title: "Hummingbird-S2V: Efficient Streaming Speech-to-Video Generation on AMD GPUs"
date: "11 Dec 2026"
author: "Mengmeng Ge, Takashi Isobe, Dong Zhou, Dong Li, Emad Barsoum"
thumbnail: 'hummingbird_s2v.jpg'
tags: "AI/ML"
category: "Applications & models"
target_audience: "Video Generation AI Developers, AI Model Optimization Developers, Open-Source Project Contributors"
key_value_propositions: "Hummingbird-S2V, a streaming speech-to-video generation framework that combines 4-step distillation, frame-packed motion history, and multi-person audio conditioning for real-time generation on AMD Instinct™ GPUs."
language: English
myst:
    html_meta:
        "author": "Mengmeng Ge, Takashi Isobe, Dong Zhou, Dong Li, Emad Barsoum"
        "description lang=en": "Learn how Hummingbird-S2V delivers real-time streaming speech-to-video for single- and multi-person conversations on AMD Instinct GPUs."
        "keywords": "Speech-to-Video, Audio-Driven Video Generation, Real-time Streaming Generation, Diffusion Models, Instinct GPU Accelerators"
        "vertical": "AI"
        "amd_category": "Developer Resources"
        "amd_asset_type": "Blog"
        "amd_technical_blog_type": "Applications and Models"
        "amd_blog_hardware_platforms": "Instinct GPUs"
        "amd_blog_development_tools": "Open-Source Tools"
        "amd_blog_applications": "Generative AI, AI Training, AI Inference"
        "amd_blog_topic_categories": "AI & Intelligent Systems"
        "amd_blog_authors": "Mengmeng Ge, Takashi Isobe, Dong Zhou, Dong Li, Emad Barsoum"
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

# Hummingbird-S2V: Efficient Streaming Speech-to-Video Generation on AMD GPUs

Speech-to-video generation turns a reference image and an audio track into a character performance. Speech sets the timing of mouth movements and contributes cues for expression and gesture; the image anchors the character and scene; a text prompt can describe the broader action. Recent large video models show that this task can extend beyond a close-up talking face to body movement, character interaction, and changing camera views [1].

In an interactive conversation, the generation model must produce the next segment promptly while keeping the character recognizable and the motion continuous over time. Large diffusion models make this difficult because each segment requires repeated denoising, and errors in appearance or motion can become visible as segments accumulate [2]. Conversation adds a different form of control. With two or more people in the reference image, each person has a separate audio track, speaks at different times, and may react while listening. A single audio condition does not establish which face should move; mismatched speaker–face binding can make several people appear to speak together or animate the wrong person. The scene prompt must still govern the overall interaction [3]. These requirements converge on a unified streaming generation pipeline: given a reference image and streaming speech, the system must continuously generate temporally coherent video segments in real time, with accurate audio–lip synchronization, coordinated motion, and correct speaker–voice correspondence in both single-person and multi-person scenarios.

In this blog, we introduce **Hummingbird-S2V**, a streaming speech-to-video generation framework that addresses these challenges on AMD Instinct™ GPUs.
Hummingbird-S2V combines 4-step diffusion sampling with inference and deployment optimizations to enable real-time generation. Frame-packed motion history preserves motion context across streaming segments to maintain consistent visual and audio-visual timing. Person-aware audio conditioning explicitly associates each speech stream with its corresponding person in multi-person conversations. Hummingbird-S2V supports **real-time streaming speech-to-video generation** for both single-person and multi-person scenarios, with **1.3B and 14B model variants**. On 4x AMD Instinct™ MI300X GPUs, Hummingbird-S2V-14B generates each 5-second video chunk in under 5 seconds.

Key takeaways:

- **Few-step speech-to-video generation.** We adapt distribution matching distillation to an audio-conditioned video generator, reducing the number of denoising steps to 4 steps while retaining reference-image, speech, and motion-history conditioning.
- **Streaming generation through compressed motion history.** We compress the recently generated frames into a compact motion history and propagate it to the next chunk, enabling chunk-by-chunk generation with explicit cross-chunk temporal context while keeping the denoiser’s visual context bounded.
- **Two complementary routes to multi-person talking videos.** **Hummingbird-S2V-CFG** extends single-person speech-to-video generation to multi-person settings via spatially controlled audio guidance, without additional training. **Hummingbird-S2V-Multi** pairs multiple visible persons with their corresponding audio streams, and injects these associations into the denoising backbone via **person-aware attention**.
- **A practical framework across model sizes.** The toolkit supports 1.3B and 14B variants, multi-GPU training, inference, and a vLLM-Omni inference optimization path for the step-distilled S2V model.

## Streaming Speech-to-Video Generation in Real Time

Hummingbird-S2V takes a reference image, speech audio, and a text prompt describing the scene. Generation proceeds in short segments. The reference image anchors appearance, the current audio interval drives speech, and the text prompt controls scene and motion. Hummingbird-S2V uses a step-distilled diffusion transformer to generate the current latent segment in 4 denoising steps, and compacts recent frames into a context representation for generating the next segment.

```{figure} ./images/figure1_pipeline_v4.png
:align: center
:alt: Hummingbird-S2V streaming pipeline, FramePack motion history, and DMD distillation
Figure 1: Overview of Hummingbird-S2V. (a) Streaming inference: a 4-step student generates each video chunk from the reference image, audio, prompt, and packed motion history. (b) FramePack [5] compresses the recent motion history into a fixed token budget. \(c) DMD2-style distillation of the 4-step student from the frozen Wan2.2-S2V teacher with a trainable critic.
```

### Four-Step Generation with Distribution Matching Distillation

A large video diffusion model may require many denoising iterations to turn random noise into a coherent video. Each iteration runs the transformer again, making step count an important source of latency. Our objective is to learn a generator that produces useful speech-conditioned video segments with only four iterations.

Distribution matching provides supervision at the level of generated samples. A frozen teacher estimates the target distribution, while a trainable auxiliary score model tracks the distribution of the student's outputs. Comparing their predictions provides a direction for improving the student. For few-step training, intermediate inputs are generated by rolling out the student itself, exposing it to the states encountered along its own sampling trajectory [4].

In Hummingbird-S2V, the conditioning includes the reference image, text, audio features, and motion latents. Training starts from noise and follows a short denoising schedule up to a sampled step. Earlier rollout steps run without gradients, while the selected step receives the distribution-matching update. This keeps the training cost manageable for a large video transformer.

The implementation operates with a flow-matching backbone. For a noisy latent $x_t$, noise level $\sigma_t$, and predicted velocity $v_\theta$, the corresponding clean-latent estimate is

$$
\hat{x}_0 = x_t - \sigma_t v_\theta(x_t, t, c),
$$

where $c$ denotes the conditioning. Student outputs are re-noised, and the teacher and auxiliary network produce clean-latent estimates at the same noise level. Their difference, normalized by the student's discrepancy from the teacher estimate, supplies the student update. The auxiliary network is separately trained to denoise generated samples, so its estimate follows the changing student distribution.

Our training configuration updates the auxiliary network more frequently than the generator: the default performs one generator update for every five auxiliary updates. Teacher guidance is applied during distillation. At inference, the distilled single-person model uses `cfg=1.0`, which removes the extra unconditional denoiser branch.

Both full-parameter and LoRA distillation are supported. The provided LoRA recipe uses rank 128 and alpha 64, targeting attention projections and feed-forward layers.

### Streaming with Frame-Packed Motion History

Fast sampling alone does not provide continuity across a long recording. If each segment is generated independently, facial expression, posture, or background details can jump at the boundary. Conversely, conditioning on every previously generated frame would continually enlarge the visual context.

Hummingbird-S2V uses a bounded history of recent motion frames. Frame packing represents that history at multiple resolutions: the newest context retains more detail, while older context is compressed more strongly. The resulting tokens carry motion information into the next segment without expanding the denoiser's history with the total video length [1,5].

In the Hummingbird-S2V implementation, the rolling buffer contains 73 pixel frames, corresponding to 19 temporal latent positions. The packer divides these positions into groups of 1, 2, and 16, from newest to oldest, and uses progressively larger spatiotemporal patches. The reference image remains a separate appearance condition. After decoding a segment, the latest frames refresh the rolling buffer and are encoded for the next segment.

Conceptually, segment $k$ is generated as

$$
V_k = \mathrm{Decode}\left(G_\theta^{(4)}\left(z_k; I, p, A_k, \mathrm{Pack}(H_k)\right)\right),
$$

where $I$ is the reference image, $p$ is the prompt, $A_k$ contains the aligned audio features, and $H_k$ is the recent motion history. The superscript denotes four denoising steps for each segment.

The default segment setting is 81 frames at 16 frames per second, a nominal five-second window. The configuration can be flexibly adjusted to accommodate different first-frame latency requirements. This design bounds the denoiser's visual context per segment, so per-segment computation does not grow with the number of generated segments.

## Multi-Person Speech-to-Video Generation

For a multi-person scene, the input additionally specifies one audio track and one spatial mask for each person. The tracks share a common timeline and contain silence whenever that person is not speaking. Hummingbird-S2V provides two complementary routes for binding each voice to the right face, shown in Figure 2: Hummingbird-S2V-CFG composes per-person audio guidance at the denoiser output without any training, while Hummingbird-S2V-Multi learns the binding inside the denoiser through person-aware attention.

```{figure} images/figure2_multiperson_pipeline_v6.png
:align: center
:alt: Hummingbird-S2V-CFG and Hummingbird-S2V-Multi multi-person pipelines
Figure 2: Two routes to multi-person generation. (a) Hummingbird-S2V-CFG: training-free mask-guided CFG that adds each person's audio residual inside that person's mask. (b) Hummingbird-S2V-Multi: training-based person-aware cross-attention that injects each person's face–audio tokens inside the DiT.
```

### Training-Free Multi-Person Control with Mask-Guided CFG

**Hummingbird-S2V-CFG** routes each audio track to its speaker at sampling time, so the single-person Hummingbird-S2V weights can animate a shared scene without multi-person data or architectural changes. We follow the Mask-CFG formulation of Playmate2 [6]. Classifier-free guidance expresses the effect of a condition as the difference between a conditional and an unconditional prediction; if each audio track depends only on the image region of its own speaker, the audio guidance term for the full set of tracks decomposes into one term per person, restricted to that person's region. Multi-person control therefore reduces to computing one audio residual per speaker and applying it only inside that speaker's mask.

As shown in Figure 2(a), the reference latents $z_{\mathrm{ref}}$, the text tokens $c$, and the packed motion history are shared by all branches, while each person contributes audio features $a_i$ and a mask $M_i$ resized to the latent grid. At each denoising step, the frozen denoiser $v_\theta$ is evaluated once with zero audio and once with each person's audio,

$$
v_0 = v_\theta(z_t, t \mid z_{\mathrm{ref}}, c, \mathbf{0}), \qquad
v_i = v_\theta(z_t, t \mid z_{\mathrm{ref}}, c, a_i), \quad i = 1, \dots, N,
$$

and the predictions are composed as

$$
\hat{v} = v_0 + s_a \sum_{i=1}^{N} M_i \odot (v_i - v_0),
$$

where $s_a$ is the audio guidance scale. Outside all masks, $\hat{v} = v_0$, so the background follows the shared text-conditioned prediction; inside $M_i$, only the residual of person $i$'s own audio is added, so a listener's mouth does not follow the other voice. The scheduler updates $z_t$ to $z_{t-1}$ with $\hat{v}$, and after four steps $z_0$ is decoded into the current segment.

Compared with Playmate2, which assigns silent audio to an explicit background mask, we leave the region outside all person masks to $v_0$ directly, and $v_0$ is text-conditioned with zero audio so that the prompt still governs the whole scene. When text CFG is enabled, the first term becomes the usual text-guided combination of unconditional and text-conditioned predictions, while each audio residual is still measured against $v_0$. The cost is extra denoiser computation: at `cfg=1.0`, $N$ speakers require $N+1$ branches per step, which are batched into one forward pass.

### Training-Based Multi-Person Generation with Person-Aware Attention

**Hummingbird-S2V-Multi** moves speaker binding into the denoiser, following the Audio-Face Cross Attention of AnyTalker [7]. As shown in Figure 2(b), the reference image $I$ provides reference latents $z_{\mathrm{ref}}$ through the VAE encoder and reference tokens $r$ through CLIP, and the prompt is encoded by T5 into text tokens $c$. For each person $i$, a face crop is encoded by the CLIP face encoder into face tokens $f_i$, the audio track is encoded by Wav2Vec2 and projected into audio tokens $a_i$, and the two are concatenated into person tokens $[f_i; a_i]$: $f_i$ identifies who the person is, and $a_i$ carries what that person says.

Each person-aware DiT block keeps self-attention, text cross-attention over $c$, and reference cross-attention over $r$, and adds a person-aware cross-attention in which the video tokens $H$ query each person's tokens:

$$
\Delta H = \sum_{i=1}^{N} M_i \odot \mathrm{Attn}\left(Q(H),\, K([f_i; a_i]),\, V([f_i; a_i])\right).
$$

The projections $Q$, $K$, and $V$ are shared across people, so the same layer is applied once per identity–audio pair, and the masked outputs are summed into $H$. The spatial mask $M_i$, flattened to token resolution, confines person $i$'s update to that person's region. Temporal alignment makes face tokens visible to every video token, while each latent frame attends only to the audio tokens of its own time window, so mouth motion follows the speaker's timing. Hummingbird-S2V-Multi is trained with full-parameter or LoRA fine-tuning in 1.3B and 14B variants.

Because all speakers are handled within one denoiser evaluation per step, Hummingbird-S2V-Multi avoids duplicating the full DiT per speaker as Hummingbird-S2V-CFG does. The person-aware attention still grows with the number of people, but its shared parameters mean the speaker count is not fixed by the architecture.

## Experiments

### Experimental Settings

**Data.** Following Wan-S2V [1], we evaluate single-person generation on EMTD [8], a half-body benchmark of solo-talking videos with visible hand gestures, and on two talking-head datasets, HDTF [9] and CelebV-HQ [10], in which only the head is visible. We sample 100 clips from each dataset and use EMTD at two durations: 5-second clips, and 20–40-second clips (EMTD-long) for long-video continuity. Each clip provides the reference image (its first frame), the driving audio, and a caption as the text prompt. For multi-person generation, we follow AnyTalker [7] and use its two-person InteractiveEyes benchmark. All videos are generated at 480×832 with 81 frames per segment.

**Models.** We evaluate our proposed **Hummingbird-S2V-14B** which is trained from Wan2.2-S2V-14B. The baselines are three open-source speech-to-video models of similar scale: **Wan2.2-S2V-14B** [1], our backbone and distillation teacher, sampled with 50 steps and CFG and, in two-person scenes, the same mask-guided audio CFG; **LiveAvatar** [2], which distills the same backbone into a causal four-step streaming model; and **LongCat-Video-Avatar 1.5** [11], built on LongCat-Video with a Whisper-large audio encoder and 8-step DMD distillation, which also accepts multi-stream audio and serves as a multi-person baseline.

**Metrics.** Following Wan-S2V [1], we report FID, SSIM, and PSNR for frame quality, FVD for video coherence, Sync-C [12] for lip synchronization, CSIM (ArcFace similarity to the reference face) for identity, and E-FID for expression fidelity. Following LiveAvatar [2], we add the SyncNet distance Sync-D, the DINOv2 reference similarity Dino-S, and the Q-Align quality and aesthetic scores IQA and ASE. For two-person videos, following AnyTalker [7], Sync-C<sup>\*</sup> and Sync-D<sup>\*</sup> evaluate each face against its own audio only within its speaking intervals, so animating the wrong person is penalized, and Interactivity measures eye-keypoint motion while a person is listening.

### Video Demonstrations

Watch the clips below to see Hummingbird-S2V handle short speech segments, longer motion continuation, and multi-person turn-taking.

::::{grid} 1 2 3 3
:gutter: 2

:::{grid-item}

```{video} ./asset_videos/single_case_1.mp4
:width: 100%
:loop:
:playsinline:
```

Hummingbird-S2V-14B, single-person

:::

:::{grid-item}

```{video} ./asset_videos/long_case.mp4
:width: 100%
:loop:
:playsinline:
```

Hummingbird-S2V-14B, single-person

:::

:::{grid-item}

```{video} ./asset_videos/long_case_2.mp4
:width: 100%
:loop:
:playsinline:
```

Hummingbird-S2V-14B, single-person

:::

:::{grid-item}

```{video} ./asset_videos/multi_case_1.mp4
:width: 100%
:loop:
:playsinline:
```

Hummingbird-S2V-CFG-14B, multi-person

:::

:::{grid-item}

```{video} ./asset_videos/multi_case_2.mp4
:width: 100%
:loop:
:playsinline:
```

Hummingbird-S2V-Multi-1.3B, multi-person

:::

:::{grid-item}

```{video} ./asset_videos/multi_case_3.mp4
:width: 100%
:loop:
:playsinline:
```

Hummingbird-S2V-Multi-14B, multi-person

:::

::::

### Quality Metrics and Comparisons

| Dataset | Method | FID↓ | FVD↓ | SSIM↑ | PSNR↑ | Sync-C↑ | Sync-D↓ | E-FID↓ | CSIM↑ | Dino-S↑ | IQA↑ | ASE↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **EMTD** | LiveAvatar | 29.49 | 449.15 | 0.690 | 16.52 | 6.83 | 8.50 | 1.056 | 0.756 | 0.926 | 4.43 | 2.84 |
| | LongCat-Video-Avatar | 25.22 | 151.31 | 0.809 | 19.88 | **7.83** | **7.56** | 2.110 | 0.738 | 0.891 | **4.63** | **3.01** |
| | Wan2.2-S2V | **16.78** | **132.16** | <ins>0.833</ins> | <ins>20.50</ins> | 6.84 | 8.29 | **0.397** | **0.872** | <ins>0.941</ins> | <ins>4.61</ins> | 2.89 |
| | Hummingbird-S2V (Ours) | <ins>18.14</ins> | <ins>142.09</ins> | **0.839** | **20.86** | <ins>7.60</ins> | <ins>7.84</ins> | <ins>0.442</ins> | <ins>0.842</ins> | **0.942** | 4.60 | <ins>2.91</ins> |
| **EMTD-long (20–40s)** | LiveAvatar | 28.09 | 447.93 | 0.636 | 16.37 | 6.80 | 8.39 | 0.923 | 0.668 | 0.903 | 4.59 | 2.88 |
| | LongCat-Video-Avatar | 42.48 | 161.99 | 0.710 | 17.62 | **7.75** | **7.49** | 1.684 | 0.605 | 0.855 | **4.88** | 2.96 |
| | Wan2.2-S2V | **17.89** | <ins>130.66</ins> | **0.816** | <ins>20.02</ins> | 6.67 | 8.49 | **0.460** | **0.754** | <ins>0.905</ins> | 4.76 | <ins>2.97</ins> |
| | Hummingbird-S2V (Ours) | <ins>20.72</ins> | **129.96** | <ins>0.815</ins> | **20.38** | <ins>7.33</ins> | <ins>7.97</ins> | <ins>0.540</ins> | <ins>0.732</ins> | **0.908** | <ins>4.79</ins> | **3.02** |
| **HDTF** | LiveAvatar | 24.55 | 102.84 | 0.704 | 19.62 | 7.56 | 8.50 | 1.305 | 0.808 | 0.959 | 3.58 | 2.07 |
| | LongCat-Video-Avatar | 46.28 | 176.71 | 0.698 | 19.36 | **8.37** | **7.40** | 1.297 | 0.779 | 0.930 | **3.83** | **2.28** |
| | Wan2.2-S2V | **16.40** | **60.20** | <ins>0.727</ins> | <ins>20.25</ins> | 6.82 | 8.78 | **0.348** | **0.903** | **0.972** | 3.61 | 2.07 |
| | Hummingbird-S2V (Ours) | <ins>19.49</ins> | <ins>71.84</ins> | **0.728** | **20.27** | <ins>7.81</ins> | <ins>8.14</ins> | <ins>0.499</ins> | <ins>0.868</ins> | <ins>0.965</ins> | <ins>3.70</ins> | <ins>2.16</ins> |
| **CelebV-HQ** | LiveAvatar | 35.37 | <ins>192.26</ins> | 0.638 | 18.76 | 4.53 | 8.98 | 0.828 | 0.804 | <ins>0.943</ins> | 3.75 | 2.45 |
| | LongCat-Video-Avatar | 42.66 | 221.24 | 0.622 | 18.27 | **4.89** | **8.13** | 1.071 | 0.785 | 0.905 | **3.97** | **2.68** |
| | Wan2.2-S2V | **32.92** | **179.72** | <ins>0.642</ins> | <ins>18.85</ins> | 3.93 | 8.82 | **0.530** | **0.849** | **0.945** | 3.69 | 2.40 |
| | Hummingbird-S2V (Ours) | <ins>35.01</ins> | 197.65 | **0.649** | **19.03** | <ins>4.66</ins> | <ins>8.40</ins> | <ins>0.632</ins> | <ins>0.826</ins> | 0.938 | <ins>3.81</ins> | <ins>2.52</ins> |

<p align="center">Table 1. Quantitative comparison on single-person benchmarks. Best results are in <b>bold</b> and second best are <ins>underlined</ins>.</p>

Step distillation does not cost Hummingbird-S2V its visual quality. Compared with its teacher Wan2.2-S2V, Hummingbird-S2V achieves the best SSIM and PSNR and higher ASE on all four benchmarks, stays second only to the teacher in FID, CSIM, and E-FID, and improves Sync-C on every dataset (for example, from 6.82 to 7.81 on HDTF) with lower Sync-D. LongCat-Video-Avatar obtains the best Sync-C and Sync-D because it tends to generate more pronounced lip movements, which SyncNet rewards but which can look less natural; its FID and CSIM lag well behind. On EMTD-long, Hummingbird-S2V achieves the best FVD, Dino-S, and ASE, showing that the packed motion history keeps long videos coherent.

| Method | FID↓ | FVD↓ | E-FID↓ | Sync-C↑ | Sync-D↓ | Sync-C<sup>\*</sup>↑ | Sync-D<sup>\*</sup>↓ | Interactivity↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| LongCat-Video-Avatar | **145.66** | **844.99** | 1.552 | <ins>4.14</ins> | <ins>10.77</ins> | <ins>6.78</ins> | <ins>8.40</ins> | 0.768 |
| Wan2.2-S2V (multi-CFG) | 149.07 | 910.74 | **1.281** | 3.64 | 11.49 | 6.08 | 8.95 | <ins>0.881</ins> |
| Hummingbird-S2V (Ours) | <ins>146.09</ins> | <ins>849.59</ins> | <ins>1.343</ins> | **4.28** | **10.62** | **6.97** | **8.04** | **1.089** |

<p align="center">Table 2. Quantitative comparison on the multi-person benchmark InteractiveEyes. Sync-C<sup>*</sup> / Sync-D<sup>*</sup> are computed only within each speaker's speaking periods. Best results are in <b>bold</b> and second best are <ins>underlined</ins>.</p>

On InteractiveEyes, four-step Hummingbird-S2V achieves the best synchronization and Interactivity among all methods. Compared with Wan2.2-S2V under the similar mask-guided CFG, it raises Sync-C<sup>\*</sup> from 6.08 to 6.97 and lowers Sync-D<sup>\*</sup> from 8.95 to 8.04 while also improving FID and FVD; since Sync-C<sup>\*</sup> scores each face only against its own audio, this gain reflects correct speaker binding. Hummingbird-S2V also surpasses LongCat-Video-Avatar on every synchronization metric and achieves comparable FID and FVD metrics. Its Interactivity of 1.089 shows that listeners keep reacting instead of freezing while the other person speaks.

### Runtime and Pipeline Profiling

| Model | Steps | DiT Latency (4×MI300X) | VAE Latency (4×MI300X) | DiT Latency (1×MI300X) | VAE Latency (1×MI300X) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| LiveAvatar-14B | 4 | <ins>4.82s</ins> | <ins>2.57s</ins> | <ins>16.15s</ins> | <ins>2.64s</ins> |
| LongCat-Video-Avatar 1.5 | 8 | 18.57s | 2.98s | 59.06s | 3.22s |
| Wan2.2-S2V-14B | 50 | 103.9s | 3.07s | 329.8s | 3.53s |
| Hummingbird-S2V-14B (Ours) | 4 | **4.19s** | **0.64s** | **14.91s** | **1.02s** |

<p align="center">Table 3. Latency of generating one 5-second streaming chunk of 480×832, 16 fps video on AMD Instinct™ MI300X GPUs. Best results are in <b>bold</b> and second best are <ins>underlined</ins>.</p>

In streaming generation, the cost of each chunk is dominated by DiT denoising and VAE decoding, since text and audio encoding run only for the first chunk or take little time. When a chunk is generated faster than its chunk playback, the stream plays in real time without stalls, leaving only the first-chunk latency. With four-step sampling, vLLM-Omni acceleration [13], and a lightweight VAE decoder trained for the Wan2.1 VAE following Hummingbird-XT [14], Hummingbird-S2V has the lowest DiT and VAE latency in every setting. On 4 MI300X GPUs, generating a 5-second chunk takes 4.83s in total, within the 5-second budget, whereas LiveAvatar needs 7.39s. On a single GPU, Hummingbird-S2V remains the fastest at 15.93s per 5-second chunk.

## Summary

In this blog, you explored how Hummingbird-S2V turns a large speech-to-video diffusion model into a real-time streaming generator on AMD Instinct™ GPUs. You learned how distribution matching distillation reduces sampling to four CFG-free steps, how frame-packed motion history keeps consecutive segments coherent while keeping the visual context bounded, and how two complementary multi-person routes, training-free mask-guided CFG and training-based person-aware attention, bind each voice to the right face. You also saw that on four AMD Instinct™ MI300X GPUs, Hummingbird-S2V-14B generates each 5-second chunk in under 5 seconds while preserving the visual quality of its 50-step teacher and improving lip synchronization. The toolkit is built on VideoX-Fun [15] and supports full-parameter and LoRA training, multi-GPU inference, and vLLM-Omni deployment, so you can adapt the recipes in this blog to your own speech-driven avatar and conversational video applications.

Looking ahead, our team plans to further reduce first-chunk latency, extend streaming generation to longer and more interactive conversations with more speakers, and bring efficient speech-to-video generation to a wider range of AMD hardware, building on our Hummingbird-XT work on consumer-grade platforms [14]. Stay tuned for upcoming ROCm blogs that explore these directions in more depth.

## References

1. Gao X, Hu L, Hu S, et al. Wan-S2V: Audio-driven cinematic video generation[J]. arXiv preprint arXiv:2508.18621, 2025.

2. Huang Y, Guo H, Wu F, et al. Live Avatar: Streaming real-time audio-driven avatar generation with infinite length[J]. arXiv preprint arXiv:2512.04677, 2025.

3. Kong Z, Gao F, Zhang Y, et al. Let them talk: Audio-driven multi-person conversational video generation[J]. Advances in Neural Information Processing Systems, 2025.

4. Yin T, Gharbi M, Park T, et al. Improved distribution matching distillation for fast image synthesis[J]. Advances in Neural Information Processing Systems, 2024, 37.

5. Zhang L, Agrawala M. Packing input frame context in next-frame prediction models for video generation[J]. arXiv preprint arXiv:2504.12626, 2025.

6. Ma X, Huang S, Cai J, et al. Playmate2: Training-free multi-character audio-driven animation via diffusion transformer with reward feedback[J]. arXiv preprint arXiv:2510.12089, 2025.

7. Zhong Z, Ji Y, Kong Z, et al. AnyTalker: Scaling multi-person talking video generation with interactivity refinement[J]. arXiv preprint arXiv:2511.23475, 2025.

8. Meng R, Zhang X, Li Y, et al. EchoMimicV2: Towards striking, simplified, and semi-body human animation[C]//Proceedings of the Computer Vision and Pattern Recognition Conference. 2025.

9. Zhang Z, Li L, Ding Y, et al. Flow-guided one-shot talking face generation with a high-resolution audio-visual dataset[C]//Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. 2021.

10. Zhu H, Wu W, Zhu W, et al. CelebV-HQ: A large-scale video facial attributes dataset[C]//European Conference on Computer Vision. 2022.

11. LongCat Team. LongCat-Video-Avatar 1.5 technical report[J]. arXiv preprint arXiv:2605.26486, 2026.

12. Chung J S, Zisserman A. Out of time: Automated lip sync in the wild[C]//Asian Conference on Computer Vision Workshops. 2016.

13. vLLM-Omni. https://github.com/vllm-project/vllm-omni, 2025.

14. Isobe T, Cui H, Ge M, et al. Bridging the last mile: Deploying Hummingbird-XT for efficient video generation on AMD consumer-grade platforms. https://rocm.blogs.amd.com/artificial-intelligence/hummingbirdxt/README.html, 2026.

15. VideoX-Fun. https://github.com/aigc-apps/VideoX-Fun, 2025.

## Disclaimers

The information presented in this document is for informational purposes only and may contain technical inaccuracies, omissions, and typographical errors. The information contained herein is subject to change and may be rendered inaccurate for many reasons, including but not limited to product and roadmap changes, component and motherboard version changes, new model and/or product releases, product differences between differing manufacturers, software changes, BIOS flashes, firmware upgrades, or the like. Any computer system has risks of security vulnerabilities that cannot be completely prevented or mitigated. AMD assumes no obligation to update or otherwise correct or revise this information.
However, AMD reserves the right to revise this information and to make changes from time to time to the content hereof without obligation of AMD to notify any person of such revisions or changes.
THIS INFORMATION IS PROVIDED "AS IS." AMD MAKES NO REPRESENTATIONS OR WARRANTIES WITH RESPECT TO THE CONTENTS HEREOF AND ASSUMES NO RESPONSIBILITY FOR ANY INACCURACIES, ERRORS, OR OMISSIONS THAT MAY APPEAR IN THIS INFORMATION. AMD SPECIFICALLY DISCLAIMS ANY IMPLIED WARRANTIES OF NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR ANY PARTICULAR PURPOSE. IN NO EVENT WILL AMD BE LIABLE TO ANY PERSON FOR ANY RELIANCE, DIRECT, INDIRECT, SPECIAL, OR OTHER CONSEQUENTIAL DAMAGES ARISING FROM THE USE OF ANY INFORMATION CONTAINED HEREIN, EVEN IF AMD IS EXPRESSLY ADVISED OF THE POSSIBILITY OF SUCH DAMAGES.
AMD, the AMD Arrow logo, ROCm, and combinations thereof are trademarks of Advanced Micro Devices, Inc. Other product names used in this publication are for identification purposes only and may be trademarks of their respective companies.
© 2026 Advanced Micro Devices, Inc. All rights reserved
