---
blogpost: true
blog_title: "Hyperloom Enablement: Bringing Up New Models on AMD GPUs From Upstream Code"
date: "21 Dec 2026"
author: "Zheng Gong, Siliang Chen, Xiaofei Zheng, Yihan Wang, Chaojun Hou, Zhenyu Gu"
thumbnail: 'hyperloom-enablement-thumbnail.png'
tags: "AI/ML, Optimization, LLM"
category: "Software tools & optimizations"
target_audience: "ML engineers and inference platform teams who serve open LLMs with vLLM or SGLang on AMD Instinct GPUs and want a newly released model running from upstream code."
key_value_propositions: "Learn how the ENABLEMENT phase of Hyperloom is designed to take a model that does not run on the installed ROCm software stack to an accuracy-checked, recorded baseline. It places each boot on a stage ladder, escalates fixes from launch flags to compiled builds of upstream pull requests, and keeps a fix when the server serves requests and passes an accuracy gate. In AMD testing, 3 bring-ups on AMD Instinct MI355X GPUs reached revalidated baselines, 2 of them from upstream code."
language: English
myst:
    html_meta:
        "author": "Zheng Gong, Siliang Chen, Xiaofei Zheng, Yihan Wang, Chaojun Hou, Zhenyu Gu"
        "description lang=en": "Learn how Hyperloom brings up new models on AMD Instinct MI355X GPUs from upstream code, from a failed boot to an accuracy-checked baseline."
        "keywords": "Hyperloom, ENABLEMENT, model bring-up, LLM inference, vLLM, SGLang, AITER, ROCm, MI355X, AI agents, agentic optimization, GLM-5.3-Flash, DeepSeek-V4.1-Flash, escalation ladder, targeted build"
        "vertical": "AI, Developers, Systems"
        "amd_category": "Developer Resources"
        "amd_asset_type": "Blog"
        "amd_technical_blog_type": "Tools, Features, and Optimizations"
        "amd_blog_hardware_platforms": "Instinct GPUs"
        "amd_blog_development_tools": "ROCm Software"
        "amd_blog_applications": "AI Inference"
        "amd_blog_topic_categories": "Software & Ecosystem"
        "amd_blog_authors": "Zheng Gong, Siliang Chen, Xiaofei Zheng, Yihan Wang, Chaojun Hou, Zhenyu Gu"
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

# Hyperloom Enablement: Bringing Up New Models on AMD GPUs From Upstream Code

When a new open model is released, each serving framework and hardware backend adds support on its own schedule. Support usually appears first as an upstream pull request (PR), then in a merged commit, and later in a release and a container image. A team that wants to serve the model on AMD Instinct™ GPUs before that image exists has to find the missing pieces, build them, and check that the server answers accurately.

[AMD ROCm™ Hyperloom](https://rocm.blogs.amd.com/software-tools-optimization/hyperloom-optimization/README.html) is designed to do this work unattended. Its ENABLEMENT phase takes a model that does not run on the installed software stack, finds what is missing, and brings in a fix: a launch flag, a source patch, a newer framework version installed beside the old one, or a compiled build of an upstream pull request. Specialized AI agents diagnose each failure and propose fixes. A deterministic Coordinator applies them, starts compiled builds on its own when the evidence calls for one, measures whether each step made progress, and checks the final server against an accuracy gate. The session ends on a revalidated baseline, with a reproducer script and a replay recipe for a person to inspect.

This blog traces 3 bring-ups on AMD Instinct™ MI355X GPUs from the first failed boot to the revalidated baseline. In AMD testing, Hyperloom served GLM-5.3-Flash on vLLM and DeepSeek-V4.1-Flash on SGLang from upstream code that no published AMD ROCm™ container image of either framework contained at the time ([Endnote 3](#endnote-3)). GLM-5.3-Flash on SGLang needed no upstream fix: Hyperloom wired up the missing ROCm path with launch flags and patches. The 3 sessions started from the software stack installed in their container images, and no operator selected a fix ([Endnote 5](#endnote-5)). Terms such as specialist, round, rung, and gate are defined in the [Appendix: Definitions](#appendix-definitions).

```{figure} ./images/figure-01-timeline.png
:align: center
:alt: Upstream timeline from 1 September to 20 October 2026, with release markers at the publication of each ROCm container image. vLLM lane, GLM-5.3-Flash: PR 53906 merged on 3 September; v0.30.0 on 22 September has that PR but not the later commits the session ran; Hyperloom served the model in AMD testing on 3 October; v0.31.0, the first release with that code, published its ROCm image on 4 October. SGLang lane, DeepSeek-V4.1-Flash: PR 41308 opened on 26 September and merged on 30 September; v0.5.21 on 1 October does not include it; Hyperloom served the model in AMD testing on 14 October; v0.5.22, the first release with the PR, published its ROCm image on 16 October.

*Figure 1: The 2 sessions that ran upstream code, on the release timeline. Release markers sit at the publication of each release's ROCm container image ([Endnote 3](#endnote-3)).*
```

## Takeaways

- **Fixes chosen by Hyperloom.** In the 3 sessions, AI specialists diagnosed the failures and proposed fixes round by round until the model served, and no operator selected a fix ([Endnote 5](#endnote-5)). On vLLM, the Coordinator also started, on its own, the from-source build the model ran on.
- **Served from upstream code.** In AMD testing, GLM-5.3-Flash ran on vLLM, and DeepSeek-V4.1-Flash on SGLang, before a ROCm container image of a release with that code was published (Figure 1, [Endnote 3](#endnote-3)).
- **Checked for accuracy, not just running.** The 3 sessions ended on revalidated baselines that served 320 benchmark requests and scored 0.9704 to 0.9765 on gsm8k strict-match (Table 2, [Endnote 1](#endnote-1)).
- **Time to baseline.** From the first failed boot to the revalidated baseline, GLM-5.3-Flash took 3.97 hours on SGLang and 7.70 hours of running time on vLLM, and DeepSeek-V4.1-Flash took 2.88 hours on SGLang (Table 8, [Endnote 2](#endnote-2)).
- **Measured and gated.** Each boot is placed on the boot-stage ladder (Figure 3), and a round is kept when the server serves real requests and passes the accuracy gate (Table 5).
- **Escalation as needed.** Fixes start at the cheapest rung that could work and climb toward a compiled build when the next failure requires it (Table 4). Attempt runtimes and builds are designed to keep the image's ROCm PyTorch pinned (Figure 12).
- **Recorded.** Each session leaves a reproducer script and a replay recipe that a person can inspect (Figure 10).

## When to Use ENABLEMENT

ENABLEMENT runs when the baseline cannot be established: the server does not start, or it starts but answers wrongly. A new model is the most common reason, but there are others (Table 1).

| Situation | What ENABLEMENT does | In this blog |
| ------------------------------------------- | ------------------------------------------- | ------------------------------------------- |
| A new model is out, and no release of your framework supports it on ROCm | Finds the upstream fix, merged or open, and builds or installs it beside your stack | GLM-5.3-Flash on vLLM, DeepSeek-V4.1-Flash on SGLang |
| The framework recognizes the model, but its ROCm path is incomplete | Switches to ROCm code paths and patches what is missing | GLM-5.3-Flash on SGLang |
| The server runs, but the answers are wrong | Diagnoses against the failing eval: chat template, reasoning parser, missing end-of-sequence | The reasoning parser in GLM-5.3-Flash on vLLM |
| A framework upgrade breaks a model that used to run | The same boot diagnosis and repair loop | Same mechanism; not shown |
| A new GPU generation or numeric format is missing a kernel | Builds AITER or sgl-kernel for the target architecture | Same mechanism; not shown |
| A fine-tuned or modified in-house model | Patches the installed tree for the model’s own changes | Same mechanism; not shown |

**Table 1:** Six situations ENABLEMENT is designed to handle, from a new model to a fine-tuned in-house model.

You choose the model, framework, GPU type, and workload, as for any Hyperloom run; the steps after the first failed boot are designed to run unattended. Hyperloom supports SGLang, vLLM, and ATOM on AMD Instinct™ MI300X, MI325X, and MI355X GPUs [12]. The sessions in this blog used vLLM and SGLang on MI355X. Bracketed numbers refer to the References section.

## Results at a Glance

The 3 sessions below ran on 4 MI355X GPUs at tensor parallelism 4, with 1024 input tokens and 1024 output tokens at concurrency 64, and accuracy measured on gsm8k [10], [11]. The 2 SGLang sessions started from the same SGLang 0.5.19 container image. [Endnote 1](#endnote-1) lists the containers, software versions, agent model, and measurement details.

| Model and stack | What was missing | Rungs that moved the boot forward | Upstream fix at test time | Revalidated baseline |
| -------------------------------- | -------------------------------------- | ------------------ | ------------------------------------------- | ------------------------- |
| GLM-5.3-Flash, SGLang 0.5.19 | A complete ROCm path for a model SGLang already recognized | 1, 2 | Not needed | 3411.89 tok/s, gsm8k 0.9765 |
| GLM-5.3-Flash, vLLM 0.25.1 | Model code that needs compiling | 2, 5, 1 | On main; v0.31.0 ROCm image published on 4 October | 2683.77 tok/s, gsm8k 0.9735 |
| DeepSeek-V4.1-Flash, SGLang 0.5.19 | Model and attention code from a merged PR, and 1 kernel argument | 2, 3, 1 | Merged; v0.5.22 ROCm image published on 16 October | 5950.79 tok/s, gsm8k 0.9704 |

**Table 2:** Three bring-ups on 4 MI355X GPUs, each ending on a revalidated baseline. Throughput and gsm8k strict-match are single runs ([Endnote 1](#endnote-1)); dates are in 2026 ([Endnote 3](#endnote-3)).

The same model needed different fixes on 2 frameworks, and the same framework needed different fixes for 2 models. In each case, the session found its own way to a measured baseline that passed the accuracy gate.

## How It Works

Asking an AI agent to “make this model run” is easy. Running it unattended takes 3 more things:

- A measure of whether a change helped, so that the loop does not retry blindly.
- A check of the server's answers against an accuracy eval, not just a check that it runs.
- A record of what was changed, which a person can inspect and rerun.

ENABLEMENT pairs the specialists with 3 deterministic pieces, one for each: a measure of boot progress, a gate on accuracy, and a recorded configuration. The rest of this section walks through them.

### A Phase of Its Own

Hyperloom runs a session as a chain of phases:

```text
PRELUDE -> ENABLEMENT -> FRAMEWORK_AGENT -> KERNEL_AGENT -> SWEEP -> CLOSE
```

PRELUDE measures the stock baseline. If the baseline boots and passes its accuracy eval, the session goes straight to optimization. If it fails, the Coordinator enters ENABLEMENT (Figure 2).

```{figure} ./images/figure-02-phase-flow.png
:align: center
:alt: ENABLEMENT is entered from a failed PRELUDE baseline, loops over rounds of diagnose, author, and boot-and-judge until a revalidated baseline exists, and hands off to framework optimization; 3 terminal exits end the session instead.

*Figure 2: ENABLEMENT loops over rounds until a revalidated baseline exists, then hands off. Three terminal conditions end the session instead.*
```

The flag `--enablement {off,launch,eval,all}` (default `all`) selects which failures the phase handles. The boot lane covers a server that cannot start. The eval lane covers a server that starts but scores below the floor, produces no score, or returns most of its responses at the length limit without an end-of-sequence token.

The phase ends normally when a revalidated baseline with nonzero throughput exists. That baseline becomes the reference that FRAMEWORK_AGENT optimizes against. The phase ends early in 3 cases:

- The framework’s own parser rejects the launch command (`server_argv_invalid`).
- The host is the problem (`environment_fault`).
- Eight rounds fail with no booted or advanced round in between (`enablement_attempts_exhausted`).

### Measuring Progress

Diagnosis runs in a retry loop. To measure progress, the loop needs the same failure to give the same reading each time, so ENABLEMENT classifies each boot with deterministic code rather than with a model.

Before any GPU time is spent, a static check reads the checkpoint config and stops models that cannot work on the hardware. The installed framework’s own argument parser validates each launch command. An environment check separates “cannot work”, such as a missing checkpoint, from “can be fixed”, such as a missing compiled extension that a later round can build.

Server boots pass through the same milestones. ENABLEMENT ranks 11 of them as stages, from 10 (ARGV_PARSE) to 110 (ACCURACY_OK), and uses log lines the frameworks already print to place each boot on the resulting ladder (Figure 3). A boot that reached rank 70 got further than one that stopped at rank 40.

```{figure} ./images/figure-03-boot-stage-ladder.png
:align: center
:alt: Eleven ranked boot stages, from ARGV_PARSE at rank 10 to ACCURACY_OK at rank 110, drawn as bars of increasing length, with the log markers that prove five of them.

*Figure 3: The boot-stage ladder. A failure is placed at the stage its kind belongs to, and not below a milestone the log already shows.*
```

Each failed boot is classified into a failure signature: one of 16 kinds (15 when these sessions ran, [Endnote 4](#endnote-4)), or unknown if none matches; the layer where the gap is (framework, ROCm/HIP, or build); and the file and symbol nearest the error. There is one rule per kind, and the rules are ordered, so that a stacked traceback resolves to the most specific cause.

The signature also yields a failure digest: a hash over the stage the boot failed at, the exception type, module, and file of the failing frame, and the failure message with paths and numbers masked. Two boots that fail the same way have the same digest. A boot counts as progress in either of 2 cases: it reached a deeper stage, or it stopped at the same stage with a new digest (Figure 4).

```{figure} ./images/figure-04-failure-signature.png
:align: center
:alt: A vLLM boot log that fails on an unrecognized glm5_next model type passes through ordered rules into a failure signature (kind missing_model_arch, stage CONFIG_VALIDATE, layer framework, entry rung 2), and then into a digest over stage, exception type, module, file, and message template.

*Figure 4: The same boot log gives the same reading each time. The digest tells “same wall” from “new wall”.*
```

| Kind | Typical evidence | Stage | Layer |
| --------------------------------- | ------------------------------------------- | ----------------- | ---------- |
| `serve_flag` | `unrecognized arguments`, `invalid choice` | ARGV_PARSE | framework |
| `import_error` | `ModuleNotFoundError`, `cannot import name` | IMPORT | build |
| `missing_model_arch` | `Model architecture … is not supported` | CONFIG_VALIDATE | framework |
| `shape_mismatch` / `missing_weight` | `size mismatch`, missing state-dict keys | WEIGHTS_LOADING | framework |
| `hip_kernel_missing` | `no kernel image is available`, `hipErrorNoBinaryForGpu`, `undefined symbol` | ENGINE_INIT | rocm_hip |
| `hip_runtime_error` | `hipErrorIllegalAddress`, `hipErrorStreamCaptureInvalidated`, or another `hipError…` | ENGINE_INIT | rocm_hip |
| `unsupported_dtype` | fp8 / fp4 / bf16 “not supported” | CONFIG_VALIDATE | framework |
| `accuracy_below_floor` | eval score under the floor | ACCURACY_OK | — |
| `eval_generation_pathology` | most responses hit the length limit without EOS | ACCURACY_OK | — |

**Table 3:** Representative failure kinds and the boot stage each one maps to.

The specialist receives 4 pieces of evidence: the failure kind with a suggested entry rung, the error excerpt, the source around the failing line, and a ranked list of upstream pull requests. The list comes from the framework and from the repositories for the failure’s layer, such as AITER for a ROCm/HIP failure.

### The Escalation Ladder

A failed boot can be fixed at very different depths, and deeper fixes cost more. A flag takes seconds to try, while a compiled build is given a budget of 40 to 90 minutes. ENABLEMENT orders fixes into 6 rungs. The specialist diagnoses which capability is missing, starts at the lowest rung that could work, and climbs when the next failure requires it.

| Rung | What may change | What it produces |
| --------------------- | ------------------------------------------- | ---------------------------------- |
| 0 — Diagnose | Nothing; read-only | The missing layer and the entry rung |
| 1 — Launch flag | A serve flag, environment variable, tokenizer mode or registration alias | Launch levers |
| 2 — In-tree patch | A unified diff against the installed source tree | A patch |
| 3 — Attempt runtime | A different framework version in an isolated virtual environment | A runtime |
| 4 — Source localization | The Python closure of a merged upstream PR, applied to the source tree | A patch derived from the PR |
| 5 — Compiled build | AITER kernels, sgl-kernel or vLLM built from source, off the main loop | A built runtime |

**Table 4:** The escalation ladder.

The specialist decides how far to climb. A Rung 3 runtime is requested by the specialist, which names the release, tag, pull request, or package version that carries the fix.

The Coordinator handles the deterministic parts. It prepares Rung 4 localizations. It also starts a Rung 5 build without a specialist request when the evidence calls for one: a failure that points at a compiled component, or a vLLM model whose architecture remains missing after a round of patches. It takes the build’s ref from its own ranked search of upstream pull requests. A pull request that touches `.cu`, `.cpp`, `.hip`, or build files cannot be applied as Python, so it goes to Rung 5.

Rung 3 is designed to keep the installed stack intact. An SGLang runtime can be an editable checkout of a tag, branch, commit, or pull request head, or a set of pinned packages. A vLLM runtime takes packages, because a vLLM checkout must be compiled at Rung 5. Each runtime goes into a fresh virtual environment that pins the image’s ROCm builds of PyTorch, Triton, and other ROCm packages. The runtime is checked to be a ROCm build before use, and once kept, it is used for later rounds.

### Anatomy of a Round

A round is one attempt to move the model forward: diagnose, author, integrate, boot, judge. Rounds run one at a time, because each fix changes what the next round sees.

```{figure} ./images/figure-05-two-ladders.png
:align: center
:alt: The fix ladder from Rung 0, Diagnose, to Rung 5, Compiled build, on the left, the boot-stage ladder on the right, and 3 example rounds between them; one is reverted, one advances, and one is kept.

*Figure 5: Each round picks a rung on the left and is judged by where it lands on the right.*
```

The Coordinator dispatches an enablement specialist for each round. The specialist works in an isolated worktree with web search and read-only access to upstream pull requests. Its instructions are short:

- Write the smallest change that moves the boot forward, as a diff that applies cleanly.
- Record each package install.
- Do not modify the eval.

Clearing one failure to reveal the next counts as a real result. When a fix needs a compiled component, the specialist files a build request rather than a stub.

The Coordinator, not the specialist, applies the work. It stashes local changes and checks the patch with `git apply --check`. It then replays recorded installs through an allowlist, installs any requested runtime, boots the server, and runs the benchmark. An accepted round is committed, so that the tree’s HEAD is the accepted stack. A rejected round is reset.

Two questions decide each round. Did the server serve? The benchmark client must complete requests; a readiness line in the log is not enough. Did it pass the accuracy eval? The session’s eval score must not fall below a floor, 0.5 by default ([Endnote 1](#endnote-1)).

| Served | Accuracy | Boot-lane round | Eval-lane round |
| ------- | --------- | ------------------------------------------- | ------------------------------------------- |
| Yes | ≥ floor | Kept | Kept, if the score carries its eval task and metric |
| Yes | < floor | Reverted | Reverted |
| Yes | No score | Kept, provisional | Reverted |
| No | — | Advanced if the boot reached a deeper stage or a new failure; otherwise reverted | Same as the boot lane |

**Table 5:** The enablement gate.

When a change is reverted, its round is marked as failed. A patch that does not apply, or a Critic rejection, fails the round the same way. A round that gets an answer settles as booted (a result was kept), advanced, or failed, and each failed round is a stall that adds one to the stall count. A round that closes without an answer, for example because its specialist exited without reporting, is marked expired or abandoned and counts neither way. In the 2 SGLang sessions, other specialists, such as the framework-rewrite specialist, also worked in this phase, and their results passed through the same gate (Figure 6).

```{figure} ./images/figure-06-round-settlement.png
:align: center
:alt: Rounds are serialized while specialists run in parallel; a kept or advanced result settles the held round whoever wrote it, a stall settles its own round, and a specialist queued for a settled round is cancelled.

*Figure 6: Rounds are serialized; specialists are not. A kept or advanced result settles the current round. A specialist queued for a settled round is cancelled, because its failure is gone.*
```

An advanced round is committed like a kept one. Its flags carry into later rounds, the next round starts from the new failure, and the stall count resets.

A kept round does not end the phase. The Coordinator then runs a real baseline that replays the accepted configuration from scratch. The phase succeeds when that baseline serves and does not score below the floor.

### Compiled Builds Under Bounded Autonomy

A compiled build can run long, and a misconfigured one can replace ROCm PyTorch with a build for another platform. Rung 5 is designed so that a long build does not stall the session and a wrong build does not change the installed stack (Figure 7).

```{figure} ./images/figure-07-build-lane.png
:align: center
:alt: The build lane runs one build at a time, with one task row per build key. Each build gets its own virtual environment, pinned ROCm PyTorch, a private JIT cache, and a target architecture. A verified build is launched through a probe and the gate, and a failed one is reported to the next round. Budgets are 40 minutes for AITER, 60 for sgl-kernel, and 90 for vLLM and framework extensions.

*Figure 7: Builds run on their own lane while the Coordinator keeps working.*
```

Builds run one at a time as detached processes, each with a wall-clock budget:

- AITER: 40 minutes.
- sgl-kernel: 60 minutes.
- vLLM and framework extensions: 90 minutes.

Each build gets its own virtual environment and kernel cache, and ROCm PyTorch is pinned. `PYTORCH_ROCM_ARCH` comes from the GPU: gfx942 for MI300X and MI325X, and gfx950 for MI355X.

When the code a model needs exists in an open pull request, the build checks out that PR’s head and records the PR and the commit it built as provenance. An identical build request returns the existing build instead of compiling again. A failed build goes back to the specialist as evidence for the next round. A successful build must also boot the real model through the gate before it is kept.

### What a Session Leaves Behind

Many fixes are launch changes rather than code. ENABLEMENT has 5 launch levers:

- Server arguments to add.
- Environment variables to set.
- Arguments to remove.
- Environment variables to unset.
- Append or replace mode for arguments.

They pass through one path that builds the launch command, so that the declared command is the one that runs (Figure 8).

```{figure} ./images/figure-08-launch-levers.png
:align: center
:alt: Five launch levers (server arguments to add, environment variables to set, arguments to remove, environment variables to unset, and append or replace mode) merge into one server command and one environment.

*Figure 8: One path builds the launch command.*
```

The next phase inherits the committed patches, the kept runtime, and the revalidated baseline. Later speedups are measured from that baseline and are not credited to enablement.

The session writes 2 records. For people, it writes a reproducer script, `enablement_setting.sh`, which replays the installs, activates the runtime, applies the patches in order, and launches the server. For machines, it writes a replay recipe that also states whether the recipe is sufficient to rebuild the stack. Each kept patch is a validated diff against a named framework version that can be proposed upstream.

## Three Sessions

### GLM-5.3-Flash on SGLang: Flags and Patches

This is the simplest case. SGLang already recognized GLM-5.3-Flash [1]: the configuration and weights loaded and the engine initialized. What it lacked was a complete ROCm path. The first boot stopped at graph capture on a DeepGEMM call with no ROCm implementation.

From there the session cleared one wall after another:

- The DeepGEMM path.
- A sparse-attention indexer with no ROCm path in the installed build.
- A rotary-embedding shape error.
- A divide-by-zero in a TileLang kernel.
- A type error at the first generated token.

Each wall was cleared at Rung 1 or Rung 2. At Rung 1, the specialists made 3 kinds of change:

- They turned off 6 fast paths that have no ROCm implementation in the installed build: TileLang and DeepGEMM kernels for hyper-connections, multi-stream overlap, a newer top-k, and JIT indexer metadata.
- They turned on 6 ROCm-side settings, among them AITER, the AITER indexer, the ROCm indexer pool with its HIP fallback, and torch FP8 paged attention logits.
- They selected Triton backends for sparse-attention prefill and decode.

At Rung 2, the specialists wrote 4 patches: to the model hook, to the indexer pool and its decode kernel, to the hyper-connection and TileLang kernels, and to the ROCm attention forward path. The last patch, 7 added lines and 1 removed, cleared the final wall. The session also prepared Rung 4 localizations and ran a Rung 5 build that failed; neither is part of the final configuration.

The kept round served at 3423.27 tok/s with a gsm8k strict-match of 0.9727. The revalidated baseline served 320 requests in 96.04 seconds. It reached 3411.89 tok/s, a mean time to first token of 1177.44 ms, a mean time per output token of 17.62 ms, and a gsm8k strict-match of 0.9765 over 1319 test problems ([Endnote 1](#endnote-1)). The bring-up took 3.97 hours ([Endnote 2](#endnote-2)), without keeping a compiled build and without changing the SGLang version.

### GLM-5.3-Flash on vLLM: A Build From an Open Pull Request

The same model on vLLM needed a deeper fix. The session started from a stock vLLM 0.25.1 ROCm container image, which predates the model’s architecture. GLM-5.3-Flash combines KDA linear attention, a sparse indexer, a `kpool_compress` path, mHC hyper-connections, and an MTP (multi-token prediction) draft head. Its model code landed upstream in [vllm-project/vllm#53906](https://github.com/vllm-project/vllm/pull/53906) [3], and the session ran it together with later commits from vLLM main.

PRELUDE failed before reading any weight, with kind `missing_model_arch` at CONFIG_VALIDATE (the boot log at the top of Figure 4). The first round started at Rung 2. It called `get_config` on the checkpoint and found that the config class for `glm5_next` was missing: the checkpoint declares `transformers` 5.16.0, and the image has 5.13.1.

The specialist found that upgrading `transformers` would not work, because the newer version needs a `tokenizers` release that conflicts with vLLM’s compiled tokenizer. So the round ported the 3 `Glm5Next` config classes into vLLM’s registry. The boot stopped at the same stage with a new error: `vllm/models/glm5next/` does not exist. The round advanced and named the remaining gap: compiled code.

That is a Rung 5 case. The Coordinator built vLLM from source at `PR:56983` [4], a pull request that was open at the time and whose branch carried vLLM main as of 27 September 2026, with `PYTORCH_ROCM_ARCH=gfx950`. The build ran in its own virtual environment within the 90-minute budget and produced `vllm-0.30.1rc1.dev222+g8a1cf967f.rocm723-cp312-cp312-linux_x86_64.whl`. Three levers then made the model serve, and each was found from a boot that failed without it (Table 6).

| Lever | Value | Without it |
| ------------------ | ---------------------------------------- | ------------------------------------------- |
| Setup command | `pip install --no-deps --no-index <wheel>` | the installed 0.25.1 has no `glm5_next` |
| Environment variable | `VLLM_ROCM_USE_AITER=1` | worker init fails: `Sparse attention indexer ROCm path is only supported on AITER` |
| Server argument | `--reasoning-parser glm47` | the chat template opens a `<think>` span, which stays in the answer and breaks eval extraction |

**Table 6:** The accepted recipe for GLM-5.3-Flash on vLLM.

The last lever is what a throughput-only check would miss. Asked for the capital of France, the server without the parser answered `...one word as requested.</think>Paris`. With the parser, it answered `Paris`. Both servers ran; the eval could extract the answer from the second.

Table 7 and Figure 9 trace the steps on the path from the failed baseline to the revalidated one. The session also ran other rounds and 4 other compiled builds that failed; they are not shown ([Endnote 5](#endnote-5)).

| Step | Boot stage reached | Rung | What changed | Outcome |
| -------------- | ------------------------- | ----- | ------------------------------------------- | ------------------------------- |
| PRELUDE baseline | CONFIG_VALIDATE | — | Stock vLLM 0.25.1 | Failed |
| Rung 2 round | CONFIG_VALIDATE, new digest | 2 | Port of the 3 `Glm5Next` config classes | Advanced |
| Rung 5 build | — | 5 | vLLM from source at `PR:56983` | Wheel built |
| Rung 5 round | ACCURACY_OK | 5, 1 | Wheel, `VLLM_ROCM_USE_AITER=1`, `--reasoning-parser glm47` | Kept: 2677.94 tok/s, gsm8k 0.9750 |
| Revalidation | ACCURACY_OK | — | Accepted stack on a fresh baseline | 2683.77 tok/s, gsm8k 0.9735 |

**Table 7:** The path from the failed baseline to the revalidated one. Throughput and gsm8k strict-match are single runs ([Endnote 1](#endnote-1)).

```{figure} ./images/figure-09-session-ladder.png
:align: center
:alt: Boot stage reached by each step of the GLM-5.3-Flash session on vLLM. The PRELUDE baseline and the Rung 2 round stop at CONFIG_VALIDATE, the Rung 5 build boots nothing, and the Rung 5 round and the revalidation reach ACCURACY_OK.

*Figure 9: The Rung 2 round stops at the same stage as the baseline with a different digest, which counts as progress.*
```

The revalidated baseline served 320 requests in 122.10 seconds. It reached 2683.77 tok/s, a mean time to first token of 913.47 ms, a mean time per output token of 22.96 ms, and a gsm8k strict-match of 0.9735 over 1319 test problems ([Endnote 1](#endnote-1)). Figure 10 shows a simplified view of the reproducer the session wrote. The session served the model on 3 October 2026. Apart from the pull request’s own draft-model changes, which the session did not use, the code it ran first shipped in v0.31.0, whose ROCm container image was published on 4 October [6], [7] ([Endnote 3](#endnote-3)).

```{figure} ./images/figure-10-reproducer-script.png
:align: center
:alt: A simplified view of the reproducer script for the GLM-5.3-Flash session on vLLM, in four bands. The install band installs the built wheel, the patches band is empty because the wheel carries the stack, the levers band exports the workload settings and VLLM_ROCM_USE_AITER=1, and the serve band runs vllm serve with --reasoning-parser glm47.

*Figure 10: A simplified view of the reproducer script, grouped into the four bands it replays. Paths are placeholders ([Endnote 5](#endnote-5)).*
```

### DeepSeek-V4.1-Flash on SGLang: A Newer Runtime, Plus a Patch

The third session used the same SGLang 0.5.19 image as the first. DeepSeek-V4.1-Flash [2] is a sparse mixture-of-experts model with 384 routed experts and 6 active per token. Its 40 layers compress a single latent KV head at ratios 0, 1, or 2, with FP8 weights and FP4 experts.

The installed tree had DeepSeek-V4 code but 3 gaps for V4.1: no V4.1 configuration class, no `DeepseekV41ForCausalLM`, and a ROCm attention backend written for DeepSeek-V4’s compression ratios. Support for V4.1 on gfx950 merged upstream in [sgl-project/sglang#41308](https://github.com/sgl-project/sglang/pull/41308) [5] on 30 September 2026. SGLang v0.5.21, published on 1 October, did not include it; the first release that did was v0.5.22, whose ROCm container image was published on 16 October [8], [9] ([Endnote 3](#endnote-3)).

PRELUDE stopped at CONFIG_VALIDATE with `missing_model_arch`. A first round requested the PR’s code as a Rung 3 runtime, but the install failed because `cargo` was missing from the host’s `PATH` ([Endnote 5](#endnote-5)). Figure 11 shows the 4 rounds that followed.

```{figure} ./images/figure-11-dsv41-ladder.png
:align: center
:alt: Boot stage reached by each step of the DeepSeek-V4.1-Flash session on SGLang. The PRELUDE baseline stops at CONFIG_VALIDATE, Rounds 1 and 2 stop at GRAPH_CAPTURE with different digests, Round 3 stops at HTTP_READY, and Round 4 and the revalidation reach ACCURACY_OK. Round 4 served 6007.7 tok/s at gsm8k 0.9689 and the revalidation 5950.8 tok/s at gsm8k 0.9704, single runs on 4 MI355X GPUs with DSPARK speculative decoding.

*Figure 11: Each failed boot is labeled with its digest. Rounds 1 and 2 stop at the same stage with different digests, and both count as progress. Throughput and gsm8k strict-match are single runs on 4 MI355X GPUs ([Endnote 1](#endnote-1)).*
```

**Round 1.** A framework-rewrite specialist found that the V4.1 configuration and model class were missing while the code around them was present. It also found that an upstream branch carried the feature. It merged that branch (116 files, 3 conflicts), and the boot moved from CONFIG_VALIDATE to GRAPH_CAPTURE. There it stopped on an `UnboundLocalError` for `get_exec`.

**Round 2.** The next specialist traced that error to the merge itself: a local import inside a constructor had made `get_exec` a local name for the whole function. It deleted the one line and verified the fix with a real 4-GPU boot. Before handing off, it reported the next error: `No indexer pool for compression ratio 4`.

**Round 3.** The specialist diagnosed that the installed ROCm backend, written for DeepSeek-V4’s compression ratios, had no indexer pool for the ratio V4.1-Flash asked for. The fix was in PR 41308, but it could not be applied as a patch to the installed tree, because it needs 3 kernel modules the tree does not have. So the specialist wrote no patch.

Instead, it requested PR 41308 as a Rung 3 runtime, with 2 AITER environment variables from the PR’s MI350 Series recipe and DSPARK speculative-decoding arguments. It also noted a risk: sgl-kernel and AITER are not pinned, so the newer code might expect a newer compiled kernel. With the runtime installed, the boot moved to HTTP_READY. There it stopped on that risk: `deepseek_v4_topk_transform_512() expected at most 6 argument(s) but received 7`.

**Round 4.** The specialist had 2 options: rebuild sgl-kernel at Rung 5, or work around the missing argument at Rung 2. It chose the cheaper one. The patch checks the installed op’s schema and uses the 7-argument call when it exists. Otherwise, it calls the 6-argument op and sorts each row in a small Triton kernel (abridged):

```python
@functools.lru_cache(maxsize=1)
def _aot_topk_has_sort_output() -> bool:
    schema = torch.ops.sgl_kernel.deepseek_v4_topk_transform_512.default._schema
    return any(arg.name == "sort_output" for arg in schema.arguments)


def topk_transform_paged_sorted(scores, seq_lens, page_table, page_indices, page_size, raw_indices):
    if _aot_topk_has_sort_output():
        torch.ops.sgl_kernel.deepseek_v4_topk_transform_512(
            scores, seq_lens, page_table, page_indices, page_size, raw_indices, True
        )
        return
    # Older AOT build: select unsorted, then establish the row order here. One
    # extra launch, no host sync, so a captured decode step still replays.
    topk_transform_paged(scores, seq_lens, page_table, page_indices, page_size, raw_indices)
    rows, topk = page_indices.shape
    _sort_selection_kernel[(rows,)](page_indices, raw_indices, ...)
```

The sort runs as a GPU kernel so that the captured decode graph can replay. The patch was committed on top of the PR’s head in the runtime checkout (Figure 12). The stack then served at 6007.67 tok/s with a gsm8k strict-match of 0.9689.

```{figure} ./images/figure-12-runtime-stack.png
:align: center
:alt: The Round 4 stack. SGLang 0.5.19 stays unchanged in the shared environment. Rung 3 fetches the head of PR 41308 into an isolated virtual environment in four steps, with ROCm PyTorch 2.11 pinned. The Round 4 patch is committed on top, and the stack served at gsm8k 0.9689 in a single run on 4 MI355X GPUs.

*Figure 12: Rung 3 installed the PR’s head in its own virtual environment with ROCm PyTorch pinned, and Rung 2 added a fallback on top. The session needed both to serve.*
```

The patches from Rounds 1 and 2 are not in the final stack, because the server imports the runtime’s checkout once a runtime is kept. They moved the session forward nonetheless: they let the boot reach the indexer, and the indexer failure is what pointed Round 3 to a newer version rather than another patch.

The revalidated baseline replayed the runtime, the patch, 2 environment variables, and 3 server arguments from scratch; the server arguments turn on DSPARK speculative decoding with a block size of 5 and set a memory fraction. It served 320 requests in 55.06 seconds. It reached 5950.79 tok/s, a mean time to first token of 420.08 ms, a mean time per output token of 9.26 ms, and a gsm8k strict-match of 0.9704 over 1319 test problems ([Endnote 1](#endnote-1)). From the first failed boot to the revalidated baseline took 2.88 hours ([Endnote 2](#endnote-2)). The session served the model on 14 October 2026 ([Endnote 3](#endnote-3)).

### Three Missing Pieces, Three Paths

The 3 sessions show why the escalation ladder matters. The first failure did not reveal how deep the fix was; each round’s diagnosis did.

- SGLang had the model but not its ROCm path, so the session changed flags and patched source.
- vLLM lacked the model code, and that code needed compiling, so the session compiled an open pull request.
- SGLang lacked code that existed in a newer version, so the session installed that version beside the old one and patched what remained missing.

In each case, the session stopped at the cheapest fix it tried that worked and checked the result against the accuracy gate before moving on.

## What the Bring-Ups Cost

The cost of a bring-up is GPU time plus model calls. Table 8 counts both from the first failed boot to the end of the revalidated baseline ([Endnote 2](#endnote-2)).

| Session | Time to revalidated baseline | GPU-hours (4 GPUs) | Model calls (Claude Opus 5) | Output tokens |
| ------------------------- | -------------------------- | ---------------- | ------------------------- | -------------- |
| GLM-5.3-Flash, SGLang | 3.97 h | 15.9 | 3,137 | 3.0 million |
| GLM-5.3-Flash, vLLM | 7.70 h of running time | 30.8 | 811 | 0.8 million |
| DeepSeek-V4.1-Flash, SGLang | 2.88 h | 11.5 | 1,012 | 0.9 million |

**Table 8:** GPU time and model calls for each bring-up ([Endnote 2](#endnote-2)).

GPU-hours count the 4 GPUs a session held for that time. Model calls cover the orchestration, specialist, and critic calls in PRELUDE and ENABLEMENT, made to Claude Opus 5. Most of their input came from the prompt cache: 385, 85, and 123 million cached input tokens for the 3 sessions, 94% to 97% of their input tokens. Readers can price these figures at their own GPU and model rates.

## Scope and Limits

- **Single node.** ENABLEMENT runs on single-node sessions.
- **Runtime coverage.** Rung 3 runtimes are available for vLLM (packages) and SGLang (packages or source checkouts).
- **Accuracy eval.** Accuracy is judged by the eval in the session’s workload, gsm8k strict-match in these runs. A model-specific quality check belongs in that workload. In these sessions, the gate’s floor was recorded as 0.0 ([Endnote 1](#endnote-1)).
- **Stop condition.** A session stops after 8 failed rounds with no booted or advanced round in between, with a record of what it tried.
- **Sample size.** The 3 sessions ran on 4 MI355X GPUs, each with 1 revalidated baseline measured in a single run. They do not give a success rate across models.
- **Rungs.** In these sessions, the rounds that moved a boot forward used Rungs 1, 2, 3, and 5. The SGLang sessions also prepared Rung 4 localizations, and the GLM-5.3-Flash session on SGLang ran a Rung 5 build that failed; neither moved a boot forward.
- **Comparisons.** Throughput is not comparable across models, and the DeepSeek-V4.1-Flash baseline uses speculative decoding.

## Getting Started

ENABLEMENT is part of each Hyperloom optimization run and is on by default (`--enablement all`). Open a clean workspace directory in Claude Code or Codex, install the published release into it, and run the setup skill:

```bash
pip install hyperloom-inference-optimizer==1.1.5 --target .
```

```text
/hyperloom-setup
```

Then start a session from the agent chat with your model and workload. If the PRELUDE baseline fails, the session enters ENABLEMENT:

```text
@hyperloom/inference_optimizer/SKILL.md

Optimize inference for this workload:
- Model: /path/to/your/model
- Framework: vllm
- GPU: MI355X
- TP: 4
- CONC: 64
- ISL: 1024
- OSL: 1024

Before launch, run exactly:
export REPO_ROOT="$(pwd -P)"
export USER_DATA_PATH='/path/to/hyperloom-run'
bash "$REPO_ROOT/hyperloom/inference_optimizer/assets/install.sh"
```

The [installation guide](https://rocm.docs.amd.com/projects/hyperloom/en/latest/install/install.html) covers the Docker and bare-metal setups, and [Run a Hyperloom optimization](https://rocm.docs.amd.com/projects/hyperloom/en/latest/how-to/optimize.html) explains each prompt field and how to monitor and resume a session.

## Summary

New models reach each framework and backend on their own schedule. ENABLEMENT is designed to let a team on AMD Instinct™ GPUs serve a model from upstream code, merged or in review, without waiting for a release or rebuilding the container image.

ENABLEMENT pairs AI specialists with deterministic checks: each boot is measured, each fix climbs as far as the failures require, each kept result must serve and pass the accuracy gate, and each session leaves a recorded configuration for a person to inspect.

In the 3 sessions in this blog, ENABLEMENT took 2 new models on 2 frameworks from a failed boot to revalidated baselines that passed the gsm8k accuracy gate ([Endnote 1](#endnote-1)):

- GLM-5.3-Flash on SGLang, with flags and patches: 3411.89 tok/s at gsm8k 0.9765, in 3.97 hours.
- GLM-5.3-Flash on vLLM, built from upstream source: 2683.77 tok/s at gsm8k 0.9735, in 7.70 hours of running time.
- DeepSeek-V4.1-Flash on SGLang, with a newer runtime and a patch: 5950.79 tok/s at gsm8k 0.9704, in 2.88 hours.

Hyperloom is open source, and issues and pull requests are welcome in the [Hyperloom repository](https://github.com/AMD-AGI/Hyperloom).

## Acknowledgments

We thank the developers of the ENABLEMENT phase in Hyperloom: Zheng Gong, Yunkai Bao, Shaoyi Feng, Chen Luo, Chenyi Yang, Haishuo Kong, Yuedong Wu, Shuoshuo Li, Leixin Zeng, and Meina Li.

## Additional Resources

### Code

- Hyperloom: [https://github.com/AMD-AGI/Hyperloom](https://github.com/AMD-AGI/Hyperloom)
- AITER: [https://github.com/ROCm/aiter](https://github.com/ROCm/aiter)

### Documentation

- Hyperloom documentation, the enablement escalation ladder: [https://rocm.docs.amd.com/projects/hyperloom/en/latest/conceptual/optimization-loop.html#enablement-escalation-ladder](https://rocm.docs.amd.com/projects/hyperloom/en/latest/conceptual/optimization-loop.html#enablement-escalation-ladder)
- Hyperloom documentation, targeted builds (Rung 5): [https://rocm.docs.amd.com/projects/hyperloom/en/latest/reference/environment-variables.html#targeted-builds-rung-5](https://rocm.docs.amd.com/projects/hyperloom/en/latest/reference/environment-variables.html#targeted-builds-rung-5)
- vLLM on AMD ROCm: [https://docs.vllm.ai/en/latest/getting_started/installation/gpu/](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/)
- SGLang on AMD GPUs: [https://docs.sglang.ai/platforms/amd_gpu.html](https://docs.sglang.ai/platforms/amd_gpu.html)

### Related Blogs

- Hyperloom: A Multi-Agent Harness for Autonomous Inference Optimization on AMD GPUs: [https://rocm.blogs.amd.com/software-tools-optimization/hyperloom-optimization/README.html](https://rocm.blogs.amd.com/software-tools-optimization/hyperloom-optimization/README.html)

## References

All references accessed 9 November 2026.

1. zai-org, "GLM-5.3-Flash," Hugging Face model card, [https://huggingface.co/zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash)
2. deepseek-ai, "DeepSeek-V4.1-Flash," Hugging Face model card, [https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)
3. vLLM, "[Model] add GLM-5.3-Flash support," pull request #53906, [https://github.com/vllm-project/vllm/pull/53906](https://github.com/vllm-project/vllm/pull/53906)
4. vLLM, "\[Spec Decode\]\[Model\] Support DFlash2 draft models with GLM-5.3-Flash," pull request #56983, [https://github.com/vllm-project/vllm/pull/56983](https://github.com/vllm-project/vllm/pull/56983)
5. SGLang, "dsv4.1-amd: serve DeepSeek-V4.1 on gfx950," pull request #41308, [https://github.com/sgl-project/sglang/pull/41308](https://github.com/sgl-project/sglang/pull/41308)
6. vLLM, "Release v0.31.0," [https://github.com/vllm-project/vllm/releases/tag/v0.31.0](https://github.com/vllm-project/vllm/releases/tag/v0.31.0)
7. vLLM, "vllm/vllm-openai-rocm," Docker Hub tags, [https://hub.docker.com/r/vllm/vllm-openai-rocm/tags](https://hub.docker.com/r/vllm/vllm-openai-rocm/tags)
8. SGLang, "Release v0.5.22," [https://github.com/sgl-project/sglang/releases/tag/v0.5.22](https://github.com/sgl-project/sglang/releases/tag/v0.5.22)
9. SGLang, "lmsysorg/sglang," Docker Hub tags, [https://hub.docker.com/r/lmsysorg/sglang/tags](https://hub.docker.com/r/lmsysorg/sglang/tags)
10. K. Cobbe et al., "Training Verifiers to Solve Math Word Problems," arXiv:2110.14168, 2021, [https://arxiv.org/abs/2110.14168](https://arxiv.org/abs/2110.14168)
11. EleutherAI, "lm-evaluation-harness," GitHub repository, [https://github.com/EleutherAI/lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)
12. AMD, "Hyperloom compatibility matrix," Hyperloom documentation, [https://rocm.docs.amd.com/projects/hyperloom/en/latest/compatibility.html](https://rocm.docs.amd.com/projects/hyperloom/en/latest/compatibility.html)

## Endnotes

1. <a id="endnote-1"></a>**Test configuration.** Testing conducted by AMD between 2 and 14 October 2026 (UTC). Each session ran on one cloud virtual machine with 8 AMD Instinct™ MI355X GPUs (gfx950) and used 4 of them at tensor parallelism 4. Node configuration, read on 10 November 2026 on 2 nodes of the same type in the same cluster: 2 AMD EPYC™ 9575F 64-core processors, of which the virtual machine sees 118 cores (236 hardware threads with SMT) in 2 NUMA nodes; about 2.69 TiB of memory visible to the virtual machine; Linux kernel 6.8.12-322, a build by the cloud provider; and amdgpu driver 6.16.13. The operating system user space and the ROCm version are those of each session’s container image. Software:
   - *GLM-5.3-Flash on SGLang and DeepSeek-V4.1-Flash on SGLang:* container image `lmsysorg/sglang-rocm:v0.5.19-rocm724-mi35x-20260917` with ROCm 7.2.4, PyTorch 2.11.0+rocm7.2, SGLang 0.5.19.dev20260917+ga9fb1c3238, and AITER 4ad99832. The DeepSeek-V4.1-Flash runtime was sgl-project/sglang#41308 at commit `15eafd03`.
   - *GLM-5.3-Flash on vLLM:* container image `vllm/vllm-openai-rocm:v0.25.1` with ROCm 7.2.3, PyTorch 2.11.0+gitd0c8b1f, vLLM 0.25.1+rocm723, and AITER 0.1.16.post2. The Rung 5 build produced vLLM 0.30.1rc1.dev222+g8a1cf967f from vllm-project/vllm#56983.
   - *Agent model:* Claude Opus 5 (`claude-opus-5`) for orchestration, specialists, and the critic.

   Workload: synthetic random prompts of 1024 input tokens and 1024 output tokens (range ratio 1), concurrency 64, maximum model length 6144, and 320 requests per measurement. Each throughput, time-to-first-token, and time-per-output-token figure comes from a single measurement run of 320 requests; the revalidated baselines ran for 96.04 s (GLM-5.3-Flash on SGLang), 122.10 s (GLM-5.3-Flash on vLLM), and 55.06 s (DeepSeek-V4.1-Flash on SGLang). Accuracy: gsm8k [10] with lm-evaluation-harness 0.4.9.2 [11], 5-shot, through the server’s chat completions endpoint, scored by strict-match over the 1319 test problems in a single run per measurement on the same server as the benchmark. The gate’s accuracy floor, 0.5 by default, was recorded as 0.0 in these sessions. The DeepSeek-V4.1-Flash configuration uses DSPARK speculative decoding with a block size of 5. The terms used in these figures are defined in the [Appendix: Definitions](#appendix-definitions). Results are based on specific test configurations and may vary.

2. <a id="endnote-2"></a>**Time and cost.** Time to revalidated baseline runs from the start of the first failed boot, the PRELUDE baseline, to the end of the revalidated baseline: on 13 October 2026 from 10:18 to 14:16 UTC for GLM-5.3-Flash on SGLang, and on 14 October 2026 from 11:46 to 14:39 UTC for DeepSeek-V4.1-Flash on SGLang. The GLM-5.3-Flash session on vLLM ran in 2 periods, on 2 October from 10:49 to 14:13 UTC and on 3 October from 03:47 to 08:05 UTC; its time is the sum of both periods, and 21.27 hours elapsed from start to end. GPU-hours multiply that time by the 4 GPUs a session held. Model calls and tokens count the calls each session made in PRELUDE and ENABLEMENT through the end of its revalidated baseline, from the session’s model-call log. The cached share is prompt-cache reads divided by the sum of uncached input tokens, cache reads, and cache writes. The terms are defined in the [Appendix: Definitions](#appendix-definitions). Results are based on specific test configurations and may vary.

3. <a id="endnote-3"></a>**Release dates.** Dates and times are UTC, from the GitHub, PyPI, and Docker Hub records of each project. vLLM: pull request #53906 [3] merged on 3 September 2026 and first shipped in v0.30.0, published on 22 September. The GLM-5.3-Flash session ran vLLM main as of 27 September plus the 6 draft-model commits of pull request #56983 [4], which the session did not use. Apart from those 6 commits, that code first shipped in v0.31.0: its git tag was created on 2 October at 22:18, its ROCm container image `vllm/vllm-openai-rocm:v0.31.0` was published on 4 October at 00:45, and its PyPI package on 5 October [6], [7]. The session served the model on 3 October at 08:05, after the v0.31.0 tag and before its ROCm image. Pull request #56983 merged on 8 October. SGLang: pull request #41308 [5] merged on 30 September 2026. v0.5.21, published on 1 October, does not include it. v0.5.22 does: its PyPI package was published on 16 October at 00:25 and its ROCm container image `lmsysorg/sglang:v0.5.22-rocm724-mi35x` on 16 October at 02:26 [8], [9]. The session served the model on 14 October at 14:39.

4. <a id="endnote-4"></a>**Hyperloom revisions.** The sessions ran Hyperloom development revisions recorded in their manifests: `50667742c` for GLM-5.3-Flash on vLLM, merged into main in [pull request #1746](https://github.com/AMD-AGI/Hyperloom/pull/1746) (`c54b2be154`); `2e1ed683b` for GLM-5.3-Flash on SGLang, merged into main in [pull request #1858](https://github.com/AMD-AGI/Hyperloom/pull/1858) (`3a7d667d1c`); and `190604fb9` for DeepSeek-V4.1-Flash on SGLang, the merge of [pull request #1882](https://github.com/AMD-AGI/Hyperloom/pull/1882) into main. The mechanism descriptions in this blog follow the Hyperloom main branch at commit `45f2fc48c0` (9 November 2026). Release 1.1.5, used in Getting Started, classifies 15 failure kinds; the 16th, `hip_runtime_error`, was added on main after that release.

5. <a id="endnote-5"></a>**Operator actions and session records.** No operator selected, wrote, or edited a launch lever, patch, runtime, or build in these sessions. During ENABLEMENT of the DeepSeek-V4.1-Flash session, Hyperloom did not save the runtime record of an advanced round because of a defect, which was then fixed; an operator recomputed that record with Hyperloom’s own code, wrote it back to the session state, and resumed the session. In the same session, a first round requested sgl-project/sglang#41308 as a runtime, and its install failed because `cargo` was missing from the host’s `PATH`. The GLM-5.3-Flash session on vLLM also ran rounds and 4 compiled builds that failed and are not shown in Table 7; 3 of its 5 builds were started by the Coordinator and 2 at a specialist’s request. The replay recipe of each session reports that it is not sufficient on its own to rebuild the stack. Figure 10 is a simplified view of the reproducer script, not a verbatim copy.

## Appendix: Definitions

<a id="appendix-definitions"></a>

- *Specialist:* an AI agent that handles one task in a round, such as diagnosing a failure or writing a patch. Several kinds of specialist work in ENABLEMENT; two of them appear in this blog: the enablement specialist and the framework-rewrite specialist.
- *Coordinator:* the deterministic controller that dispatches specialists, applies their work, boots the server, and judges the result.
- *Round:* one attempt to move the model forward: diagnose, author, integrate, boot, judge.
- *Rung:* one step of the escalation ladder. The 6 rungs, numbered 0 to 5, run from read-only diagnosis (Rung 0) to a compiled build (Rung 5); Table 4 lists them.
- *Lane:* the kind of failure the phase takes on. The boot lane handles a server that cannot start, and the eval lane handles a server that starts but answers wrongly. The build lane in Figure 7 is a different thing: a single slot where compiled builds run while the Coordinator keeps working.
- *Baseline:* a benchmark and accuracy measurement of a server started from a given configuration.
- *Revalidated baseline:* a baseline that replays the accepted configuration from scratch, serves, and does not score below the accuracy floor.
- *Digest:* a hash of a failure’s stage, exception type, module, file, and normalized message. The same failure produces the same digest.
- *Wall:* a failure that stops a boot. A boot that stops at the same stage with a new digest has hit a new wall.
- *Gate:* the check that decides whether a round is kept, advanced, or reverted. A round is kept when the server serves real requests and does not score below the accuracy floor; Table 5 lists each case.
- *AITER:* AMD’s AI Tensor Engine for ROCm, a library of ROCm kernels.
- *tok/s:* output tokens per second across the 4 GPUs: 320 requests × 1024 output tokens, divided by the duration of the measurement.
- *Time to first token* and *time per output token:* means over the 320 requests of a measurement, as reported by the benchmark client.
- *gsm8k strict-match:* the share of the 1319 gsm8k test problems whose answer, extracted by the harness’s strict-match filter, equals the reference answer.
- *Time to revalidated baseline:* the running time from the start of the first failed boot to the end of the revalidated baseline.
- *GPU-hours:* time to revalidated baseline multiplied by the 4 GPUs a session held.
- *Model calls* and *output tokens:* the model API calls a session made in PRELUDE and ENABLEMENT, and the tokens they generated, through the end of the revalidated baseline.
- *Cached input tokens:* input tokens served from the model provider’s prompt cache.

## Disclaimers

The information presented in this document is for informational purposes only and may contain technical inaccuracies, omissions, and typographical errors. The information contained herein is subject to change and may be rendered inaccurate for many reasons, including but not limited to product and roadmap changes, component and motherboard version changes, new model and/or product releases, product differences between differing manufacturers, software changes, BIOS flashes, firmware upgrades, or the like. Any computer system has risks of security vulnerabilities that cannot be completely prevented or mitigated. AMD assumes no obligation to update or otherwise correct or revise this information. However, AMD reserves the right to revise this information and to make changes from time to time to the content hereof without obligation of AMD to notify any person of such revisions or changes. THIS INFORMATION IS PROVIDED ‘AS IS.” AMD MAKES NO REPRESENTATIONS OR WARRANTIES WITH RESPECT TO THE CONTENTS HEREOF AND ASSUMES NO RESPONSIBILITY FOR ANY INACCURACIES, ERRORS, OR OMISSIONS THAT MAY APPEAR IN THIS INFORMATION. AMD SPECIFICALLY DISCLAIMS ANY IMPLIED WARRANTIES OF NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR ANY PARTICULAR PURPOSE. IN NO EVENT WILL AMD BE LIABLE TO ANY PERSON FOR ANY RELIANCE, DIRECT, INDIRECT, SPECIAL, OR OTHER CONSEQUENTIAL DAMAGES ARISING FROM THE USE OF ANY INFORMATION CONTAINED HEREIN, EVEN IF AMD IS EXPRESSLY ADVISED OF THE POSSIBILITY OF SUCH DAMAGES. AMD, the AMD Arrow logo, EPYC, Instinct, ROCm, and combinations thereof are trademarks of Advanced Micro Devices, Inc. Other product names used in this publication are for identification purposes only and may be trademarks of their respective companies. © 2026 Advanced Micro Devices, Inc. All rights reserved

Anthropic, Claude, and Claude Code are trademarks of Anthropic, PBC. Codex is a trademark of OpenAI. PyTorch, the PyTorch logo and any related marks are trademarks of The Linux Foundation. Docker is a trademark or registered trademark of Docker, Inc. in the United States and/or other countries. Hugging Face is a trademark of Hugging Face, Inc. Other names are trademarks of their respective owners.

Third-party content is licensed to you directly by the third party that owns the content and is not licensed to you by AMD. ALL LINKED THIRD-PARTY CONTENT IS PROVIDED "AS IS" WITHOUT A WARRANTY OF ANY KIND. USE OF SUCH THIRD-PARTY CONTENT IS DONE AT YOUR SOLE DISCRETION AND UNDER NO CIRCUMSTANCES WILL AMD BE LIABLE TO YOU FOR ANY THIRD-PARTY CONTENT. YOU ASSUME ALL RISK AND ARE SOLELY RESPONSIBLE FOR ANY DAMAGES THAT MAY ARISE FROM YOUR USE OF THIRD-PARTY CONTENT.
