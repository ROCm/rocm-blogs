---
blogpost: true
blog_title: "Improving Training Reliability: A Four-Step Workflow for Intermittent NaN"
date: "09 Dec 2026"
author: "Qiang Han, Huasha Zhao, Chi Keung Luk, Zhenyu Gu"
thumbnail: 'non-deterministic-training-nan-thumbnail.png'
tags: "AI/ML"
category: "Applications & models"
target_audience: "AI training practitioners, ML infrastructure engineers"
key_value_propositions: "shows how AMD makes large-scale training on Instinct GPUs more reliable: two timing-sensitive cases found and improved upstream, a reusable four-step workflow to find such cases, and clear guidance on which releases include the improvements"
language: English
myst:
    html_meta:
        "author": "Qiang Han, Huasha Zhao, Chi Keung Luk, Zhenyu Gu"
        "description lang=en": "How we improved training reliability on AMD Instinct GPUs: a four-step workflow that traces an intermittent NaN in large-scale training down to a single assembly instruction, the two upstream improvements it produced, and how to keep your training runs reliable."
        "keywords": "training reliability, large-scale training, GPU debugging, kernel debugging, NaN, numeric issue, non-deterministic, race condition, ROCm"
        "vertical": "AI"
        "amd_category": "Developer Resources"
        "amd_asset_type": "Blog"
        "amd_technical_blog_type": "Applications and Models"
        "amd_blog_hardware_platforms": "Instinct GPUs"
        "amd_blog_development_tools": "ROCm Software"
        "amd_blog_applications": "AI Training"
        "amd_blog_topic_categories": "AI & Intelligent Systems"
        "amd_blog_authors": "Qiang Han, Huasha Zhao, Chi Keung Luk, Zhenyu Gu"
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

# Improving Training Reliability: A Four-Step Workflow for Intermittent NaN

Large-scale training jobs run for a long time, so every step must produce correct numbers. This
blog shows how we made training on AMD Instinct GPUs more reliable. At its center is a four-step
workflow that narrows a non-deterministic NaN from an end-to-end training job down to a single
instruction. Each step keeps everything constant, changes one thing, and checks whether the NaN
still appears. With this workflow, we found two timing-sensitive cases and made two reliability
improvements upstream.

We found the first case in a large-scale training job that intermittently produced NaN gradients
without crashing or reporting an error. The same script and data usually worked when rerun, and
instrumentation made the NaN harder to reproduce. These clues pointed to a race condition, but not
to where in the code the race was. The workflow turned a NaN that took hours of training to appear
into a one-minute reproducer, and traced it to one wait instruction in a precompiled TF32 general
matrix multiplication (GEMM) kernel. With the same workflow, we then found a second, unrelated case
in an attention kernel. The two cases needed different improvements because their races operated
at different scopes: a stricter wait count resolved the first case, inside one wave (a group of
threads that execute together), while a workgroup barrier resolved the second, between waves. Both
improvements are now upstream in hipBLASLt and Composable Kernel.

In this blog, you will learn how to:

- **Recognize a race condition** behind an intermittent training NaN
- **Narrow a non-deterministic NaN** from an end-to-end training job down to a single
  instruction, using a four-step workflow
- **Choose the right synchronization** by determining whether the race occurs within one wave or
  between waves
- **Keep your training runs reliable** by moving to a release that includes the improvements, or by
  switching away from the affected code path, and verifying the result

## Recognizing a Race Condition

An intermittent NaN is non-deterministic: the same inputs do not always produce the same result. A
race condition is one cause of non-determinism, and it is the cause that the workflow in this blog
is designed for. Before you apply the workflow, check that your NaN comes from a race. We used two
conditions to decide:

- **The same inputs produce different results.** If a given input produces the NaN every time, the
  cause is deterministic, and the standard debugging approach applies.
- **The NaN rate changes when only the timing changes.** Timing changes include the number of
  processes, memory pressure, stream concurrency, and launch order.

Other signs are hints, not proof. A race often becomes harder to reproduce as the problem gets
smaller, changes behavior under instrumentation, or depends on concurrency, but it can also occur
inside a single process, on an idle machine, between waves of one kernel. A wave is a group of
threads that execute the same instruction at the same time. Also rule out other non-deterministic
causes, such as uninitialized memory, buffer reuse across streams, and run-to-run variation in
reduction order, because they need different remedies than a race does.

We checked the second condition with a reproducer that called only the responsible kernel. The
following sections describe how we isolated that kernel. For each configuration, we ran 5,120,000
GEMM calls and checked their accumulated outputs for NaN or infinity (Inf):

| Worker processes sharing the GPU | GEMMs with NaN/Inf | Total calls | Per-call rate |
| --- | --- | --- | --- |
| 1 | 0 | 5,120,000 | 0 (95% upper bound 5.9e-7) |
| 2 | 41 | 5,120,000 | 8.0e-6 |
| 4 | 81 | 5,120,000 | 1.6e-5 |

The trend in the table matters more than the exact numbers. The code, the inputs, and the GPU stay
the same, while the NaN/Inf rate changes with *timing*. That is the second condition above.
One process produced no NaN/Inf outputs in 5,120,000 calls, and two processes produced 41. A zero
count does not show a zero rate. It only limits how high the rate can be. For each zero in this
blog, we give the one-sided 95% upper bound on the per-call rate from the exact Poisson method,
which is 3.0 divided by the number of calls. For one process, this bound is 5.9e-7, more than 10
times below the two-process rate. From two processes to four, the rate roughly doubles. At 1.6e-5,
a NaN/Inf output is too rare to notice in any single call, but a kernel that runs continuously
still produces enough of them to affect the result of a long training run.

The zero in the first row is specific to this reproducer. It does not mean that single-process
training is unaffected. The reproducer runs one kernel at a time, so the number of processes is its
only source of contention. A training job that keeps many kernels in flight can create the same
contention within one process.

Two observations supported the conclusion that the cause is a race: the NaN/Inf rate tracked the
contention level, and, as described later in this blog, the NaN/Inf outputs disappeared when one
synchronization instruction was tightened.

## A Four-Step Workflow for Finding the Cause

The standard procedure for a numerical issue in a GPU kernel is to shrink the problem until one
workgroup reproduces it, use constant inputs so the correct answer is obvious, attach a debugger,
and trace the data flow backward until the values stop making sense. This procedure works well for
deterministic issues, as shown in [A rocgdb Detective
Story](https://rocm.blogs.amd.com/software-tools-optimization/rocgdb-ck-tile/README.html).

For a race condition, we replaced that procedure with a four-step workflow. Each step applies the
same idea at a different scale, from the training script down to a single instruction: keep
everything constant, change one thing, and check whether the NaN still appears. Figure 1 below shows
the four steps and how each one narrows the search.

![The four-step debugging workflow](images/non-deterministic-training-nan-pipeline.png)
*Figure 1: The four-step workflow, from an intermittent end-to-end training NaN to a root cause and
a one-minute reproducer.*

### Step 1: Amplify the Failure

**Goal:** turn a rare, intermittent NaN into one that appears reliably in every test run.

Later steps cannot start until the NaN appears on demand, because a clean run can mean either
that the cause is gone or that the run was only lucky. Shrinking the problem, the usual first step,
works against this. The race needs heavy contention on the GPU, so a test with one workgroup in one
process did not reproduce the NaN in our tests. The first task is therefore to raise the NaN rate.
In this reproducer, we did that by running several processes on one GPU, as in the table above.

Raising contention is a good general first choice for amplifying a race. It does not change the
code under test, and a race needs one operation to fall behind another, which contention makes more
likely.

### Step 2: Swap the Code Path

**Goal:** find out which code path contains the cause of the NaN.

Once the NaN rate is high enough, the cheapest useful question is not *where* in the code the
cause is, but *which code path* contains it. Switch the entire path while keeping the
workload, the data, the GPU, and the process count identical, and check whether the NaN follows the
path.

For the GEMM, the switch was TF32: with TF32 disabled, the NaN disappeared, and with TF32 enabled,
it returned. Both runs used the same driver, PyTorch, data pipeline, and surrounding code, so only
the code path changed, and the NaN followed it. This step is also the easiest one to reuse on
another problem, because it usually needs only a configuration switch, not low-level binary tools.

The TF32 switch is useful in two ways. A switch that shows where the cause lives can also be used
to avoid it, which is why the same switch appears again in the Keeping Your Training Runs Reliable
section.

### Step 3: Identify the Kernel

**Goal:** narrow many candidate kernels down to the one where the incorrect values originate.

A code path still contains a large number of kernels. To narrow it to one, find where the
incorrect values first appear, not where they are eventually noticed. By the time a NaN reaches the
loss, it has passed through many operations, and the tensor where it shows up is not where the
problem started.

We listed the kernels that the affected code path actually called. A single kernel in a single
process did not reproduce the NaN on its own, so we tested each candidate under contention. We put
the candidate in its own job and ran several identical copies of that job at the same time on one
GPU. Those copies create the heavy GPU contention the timing issue needs. We kept the kernels that
reproduced the same NaN/Inf outputs and discarded the rest. This is the setup behind the table in
the Recognizing a Race Condition section.

This investigation led hipBLASLt to add a built-in numerics scanner. It detects NaN values in a GEMM
output and reports the shape, data type, and solution of the affected GEMM. For details, see
[Detecting NaN in hipBLASLt GEMM
Output](https://rocm.docs.amd.com/projects/hipBLASLt/en/latest/how-to/how-to-detect-nan.html). We
did not use the scanner, so we cannot say how much of this step it saves. If your NaN comes from a
GEMM, try the scanner first. It is the cheapest check.

The output of this step is an identifier specific enough to act on. In our case, it was a single
hipBLASLt solution index, the ID of one precompiled GEMM kernel.

### Step 4: Patch One Instruction

**Goal:** change one instruction at a time, rerun, and restore it.

At this level, the usual approach of inspecting the code does not work, for two reasons. First,
there is no source to inspect in the training environment. The kernel is a precompiled code object
(a compiled GPU binary) in hipBLASLt, and rebuilding the library from upstream source for each
hypothesis costs more than the hypothesis is worth. Second, inspection changes the behavior being
measured. A breakpoint in device code changes wave scheduling, and so does `printf`-style
instrumentation. For a timing issue in which one instruction runs ahead of its own data, any change
in timing can alter the result you are trying to measure.

Instead, we changed exactly one instruction, reran, and changed it back. Restoring the original
after every experiment keeps each run independent of the previous one, and changing one site at a
time shows exactly which change made the NaN disappear.

Keep two caveats in mind. First, a change that removes the NaN might resolve the root cause, or it
might only shift the timing enough to hide the problem. Telling the two apart requires understanding
why the instruction produces incorrect values, as the next section shows. Second, we patched the
binary only long enough to name that instruction. Leave the precompiled hipBLASLt library as it
shipped. Do not patch it in production.

The final output of the four steps is a single self-verifying reproducer. It uses random tensors of
the right shape, data type, and magnitude, with no data from the original workload. It includes the
trigger conditions, a NaN count against a stated number of calls, and a printed result. It
reproduces the NaN in about one minute, compared with hours or longer for the full training job. We
used this file, rather than a written analysis, to drive the upstream change. A kernel developer is
far more likely to run a reproducer that takes a minute than to act on a description of a NaN that
takes many hours to reproduce.

## Reliability Improvement 1: An LDS Wait Count in a TF32 GEMM Kernel

The workflow ended at one hipBLASLt solution: `solution_index=483257`, a TF32 GEMM with compute type
`c_xf32_r`.

The relevant sequence spans one iteration of the kernel's main loop. It involves local data share
(LDS) reads and a pack instruction that converts two 32-bit floating-point (FP32) values into brain
floating-point (BF16) values:

```text
label_LoopBeginL:
  s_waitcnt          lgkmcnt(2)                    ; two LDS reads may still be in flight
  ...
  v_cvt_pk_bf16_f32  v86, v148, v149               ; consumes v148/v149
  ...
  ds_read_b128       v[148:151], v13 offset:1056   ; issued late; feeds the next iteration
  ...
  s_cbranch_scc0     label_LoopBeginL
```

`lgkmcnt(2)` lets the kernel continue while up to two LDS reads are still unfinished. The loop works
one iteration ahead. Late in an iteration, `ds_read_b128` starts loading the next iteration's values
into `v[148:151]`. Early in the next iteration, `v_cvt_pk_bf16_f32` reads `v148` and `v149`. When
the GPU is busy, that load has not finished, and the pack instruction uses whatever is already in
those registers. This is a read-after-write dependency that the wait does not cover. LDS is usually
fast enough that the load finishes first, so the effect almost never shows up.

The improvement tightens the wait count to zero, so that execution waits until no LDS operations are
in flight:

```text
label_LoopBeginL:
  s_waitcnt          lgkmcnt(0)                    ; wait for all outstanding LDS operations
```

The wait count is stored inside the instruction itself, so changing it from 2 to 0 changes one byte
(`0xC2` → `0xC0`) and nothing else; the other wait counters in the same instruction stay the same.
The same instruction appears at three places in this kernel, so the patched library differs from
the original by exactly three bytes in an 86 MB code object. We checked that nothing else in the
code object changed.

In the disassembly of the original kernel, shown in Figure 2 below, the wait at the top of the loop
is encoded as `BF8CC27F`, and `C2` is the byte that the patch changes.

![Disassembly of solution 483257 before the patch](images/non-deterministic-training-nan-disassembly.png)
*Figure 2: Solution 483257 before the patch. The wait at the top of the loop lets two LDS reads stay
in flight. The pack reads registers that an LDS read writes late in the previous iteration.*

We ran the experiment with four worker processes on one GPU:

| Configuration | GEMMs with NaN/Inf | Total calls | Per-call rate |
| --- | --- | --- | --- |
| Original kernel | 8 | 640,000 | 1.3e-5 |
| Same kernel, three bytes changed, `lgkmcnt(2)` → `lgkmcnt(0)` | 0 | 640,000 | 0 (95% upper bound 4.7e-6) |

The wait count was the only difference, so this result points at that instruction. The table is one
pair of runs with the same number of calls. If both kernels had the same rate, all 8 outputs would
fall in the original-kernel run with a probability of 0.5^8, or about 0.004. On its own, the zero
bounds the patched rate only below 4.7e-6, about 3 times below the original rate. We therefore use
five other matched pairs of runs of the same two kernels, with one, two, and four worker processes.
In those runs, the original kernel produced 33 NaN/Inf outputs in 2,400,000 calls, and the patched
kernel produced 0 in 2,400,000 calls. This bounds the patched rate below 1.3e-6 (95% upper bound),
about 11 times below the original kernel's 1.4e-5 in the same runs.

Each of the three bytes changes by a single bit. The synchronization instructions were already
present; only their wait count changed. The upstream change addresses the same wait in the source
that generates this kernel.

## Reliability Improvement 2: A Workgroup Barrier in an Attention Kernel

A single success does not show that a method generalizes. To check, we applied the same four steps,
without changes, to a different workload, where we found an unrelated case: NaN values in the
scaled dot-product attention (SDPA) backward gradients, mostly in the query gradient (`grad_q`).

The first three steps went quickly. In Step 1, setting `HSA_DISABLE_CACHE=1`, which makes the
Heterogeneous System Architecture (HSA) runtime map GPU memory allocations as uncached, raised the
NaN rate by 10 to 50 times, and the NaN still occurred without it, only less often. On the
GEMM, the same flag had the opposite effect, as the next paragraph shows, so amplifiers other than
contention have to be chosen by measurement. In Step 2, routing SDPA to AOTriton, the ahead-of-time
Triton attention backend in PyTorch, removed the NaN, while the Composable Kernel (CK) path still
reproduced it. In Step 3, the NaN values appeared in the backward gradients, but testing the CK
kernels one at a time under the amplified conditions traced the NaN back to the CK forward attention
kernel.

For the GEMM, we tested the flag in a separate matched pair of four-process runs, each with
5,120,000 calls. The run without the flag produced 98 NaN/Inf outputs, and the run with the flag
produced 41. The difference is about 4.8 times its Poisson standard deviation. A smaller matched
pair from another run showed the same direction: 11 outputs without the flag and 2 with it, in
640,000 calls each. Two notes on these numbers. First, this 41 is not the two-process count in the
table in the Recognizing a Race Condition section. The two runs are different, and the equal values
are a coincidence. Second, the 98 here and the 81 in the four-process row of that table come from
two runs of the same configuration. Their difference of 17 is about 1.3 standard deviations, which
is normal run-to-run variation for counts of this size.

Step 4 took more work. Most of the hypotheses were wrong, but each one ruled out a class of
explanations:

- Toggling the cache-policy bits on the memory instructions had no effect, so the problem was not
  stale cache data.
- Strengthening `s_waitcnt` at suspect sites lowered the rate but never eliminated it. This showed
  that the timing issue was real and nearby, but that a wait was the wrong kind of synchronization
  for it.
- Replacing every `s_waitcnt` in the region with `s_barrier` caused a deadlock. Some waves in the
  region take different branches, so a barrier on every path can hang. That result rules out
  replacing every wait. It does not by itself show where a barrier belongs.

These results pointed to an LDS handoff in the CK forward kernel. The kernel reuses one LDS buffer
for two tiles: it reads the last key (K) tile from the buffer and then writes the first value (V)
tile into it, with no workgroup barrier between the two. Under contention, fast waves start writing
V while slow waves are still reading K. This race makes the per-row normalizer that the forward pass
saves for the backward pass, the log-sum-exp (`LSE`), too small. The backward pass then computes
`exp(S - LSE)` for an attention score `S`. The exponential overflows FP32, producing Inf, which
subsequently leads to NaN.

Because CK is open source, we could verify the change by rebuilding the library rather than patching
the binary. The change is one line, `__builtin_amdgcn_s_barrier()`, at the K-to-V handoff. We ran
six worker processes on one GPU for 12,000 iterations each and checked `grad_q` for NaN after every
iteration. The results were:

*Measured with `HSA_DISABLE_CACHE=1` (the Step 1 amplifier) and large attention scores, the
conditions that trigger the NaN. These are not rates under default settings.*

| Configuration | `grad_q` NaN | Total SDPA calls | Per-call rate |
| --- | --- | --- | --- |
| Original library | 161 | 72,000 | 0.224% |
| Local rebuild, original source | 191 | 72,000 | 0.265% |
| Local rebuild, with the barrier | 0 | 72,000 | 0% (95% upper bound 0.0042%) |

The middle row is the control. A rebuild can change compiler flags and instruction scheduling, and
either can shift a timing-sensitive case, so the rebuild of the original source must still produce
NaN at a comparable rate, which it does, leaving the barrier as the only difference between the last
two rows. The zero in the last row bounds the per-call rate with the barrier below 0.0042% (95%
upper bound), more than 50 times below the rates in the first two rows. All three rows were measured
with `HSA_DISABLE_CACHE=1`, the amplifier from Step 1, and with input magnitudes that match the
affected training step, because the NaN needs large attention scores.

In upstream PyTorch, SDPA uses this kernel only when CK is the preferred attention backend, for
example with `TORCH_ROCM_FA_PREFER_CK=1`. The change is now in upstream Composable Kernel. As a
mitigation, unset the variable or set it to 0, which routes SDPA to AOTriton and avoids this kernel
entirely.

## Why the Two Improvements Differ

The two cases have the same symptom, but they are different kinds of races. This distinction is
the most widely applicable lesson in this blog. The following paragraphs contrast the two races and
the change that each one needs.

The GEMM case is an **intra-wave** timing issue: a wave used data that its own outstanding memory
operations had not yet delivered. A wait count controls a wave's own pending operations, so
`s_waitcnt` is the right tool, and the improvement is to make the wait stricter.

The attention case is an **inter-wave** timing issue: two waves in the same workgroup accessed the
same LDS buffer with nothing to order them. A wait count cannot resolve this, because a wait says
nothing about what another wave is doing. Resolving it needs a barrier, which keeps one wave from
overwriting data that another wave is still reading, or separate storage for the two tiles.

This is why adding more waits in the second case lowered the NaN rate but did not resolve it.
Synchronization was the right idea, but a wait count works at the wrong scope for this case.

## Keeping Your Training Runs Reliable

The three actions below address the two timing issues described in this blog. Results depend on
your workload and configuration. The switches in this section worked because we had already
determined which code path caused each NaN. If you apply them as remedies without that knowledge,
they cost throughput and may not help.

**Upgrade to a release that includes the improvements.** ROCm 7.14.0 and later include the changes
described in this blog.

- **GEMM:** the improvement is available starting in ROCm 7.14.0. On earlier releases, use the TF32
  switch below.
- **Attention:** the improvement is available in Composable Kernel starting in ROCm 7.14. Note that
  PyTorch builds this kernel from its own bundled copy of Composable Kernel rather than from the
  ROCm installation, so upgrading ROCm alone may not change which code your PyTorch build uses.
  Confirm that your build includes the change, or use the switch below.

**Switch away from the suspect code path.** Once you know, or have good reason to suspect, which
code path causes the NaN, look for a supported way to avoid it. For the GEMM in this blog,
the switch is to turn TF32 off in PyTorch, for example with
`torch.set_float32_matmul_precision("highest")`, so that the GEMM runs in full FP32. For the
attention kernel, the switch is to unset `TORCH_ROCM_FA_PREFER_CK` or set it to 0, which routes SDPA
to AOTriton. Your case will likely need a different switch. The question to ask is which switch
takes the suspect code path out of use.

**Confirm the workaround under the conditions that used to produce the NaN.** These NaN values are
rare, so a clean run on its own is not evidence of a resolution: a configuration that never
reproduced the NaN looks the same as one where it is resolved. Reuse the amplified setup from Step 1
and confirm that the NaN no longer appears there.

## Summary

In this blog, we showed how we improved training reliability on AMD Instinct GPUs. The tool for this
work is a four-step workflow for debugging non-deterministic numerical issues in GPU kernels. The
four steps are to amplify the failure, swap the code path, identify the kernel where the incorrect
values start, and change one instruction at a time. No step requires knowing what the cause is.
Each step only checks whether the NaN survives one controlled change, which is why the same four
steps worked on both a TF32 GEMM and an attention kernel.

Both cases were races, and both are resolved upstream. The scope of the race is what decided the
change. The GEMM case was inside one wave: `s_waitcnt lgkmcnt(2)` let a pack instruction read
registers before its own LDS load finished, and changing that wait count from 2 to 0 removed the
NaN/Inf outputs. The attention case was between waves: a workgroup barrier was needed where one
tile handed its LDS buffer to the next, and a wait count cannot order two waves. Before you look for
the responsible instruction, determine the scope of the race. A race inside one wave needs a
stricter wait, and a race between waves needs a barrier.

The workflow located a three-byte difference in an 86 MB code object that decided whether the run
produced NaN gradients. A reproducer that shows the NaN in about a minute is what made that search
possible. Both changes are upstream, and ROCm 7.14.0 and later include them. Results depend on the
workload and configuration. Detecting timing issues like this automatically is the next step for
this work.

## Additional Resources

- [Debugging NaN Results in CK Tile GEMM: A rocgdb Detective
  Story](https://rocm.blogs.amd.com/software-tools-optimization/rocgdb-ck-tile/README.html):
  demonstrates how to debug a deterministic numerical error when source code is available.
- [Detecting NaN in hipBLASLt GEMM
  Output](https://rocm.docs.amd.com/projects/hipBLASLt/en/latest/how-to/how-to-detect-nan.html):
  explains how to use the built-in hipBLASLt numerics scanner.
- [Avoiding LDS Bank Conflicts on AMD GPUs Using CK-Tile
  Framework](https://rocm.blogs.amd.com/software-tools-optimization/lds-bank-conflict/README.html):
  explains how to identify and reduce LDS bank conflicts.
- [ROCm/rocm-libraries](https://github.com/ROCm/rocm-libraries):
  provides the source for Composable Kernel and hipBLASLt.

## Disclaimers

The information presented in this document is for informational purposes only and may contain technical inaccuracies, omissions, and typographical errors. The information contained herein is subject to change and may be rendered inaccurate for many reasons, including but not limited to product and roadmap changes, component and motherboard version changes, new model and/or product releases, product differences between differing manufacturers, software changes, BIOS flashes, firmware upgrades, or the like. Any computer system has risks of security vulnerabilities that cannot be completely prevented or mitigated. AMD assumes no obligation to update or otherwise correct or revise this information. However, AMD reserves the right to revise this information and to make changes from time to time to the content hereof without obligation of AMD to notify any person of such revisions or changes. THIS INFORMATION IS PROVIDED "AS IS." AMD MAKES NO REPRESENTATIONS OR WARRANTIES WITH RESPECT TO THE CONTENTS HEREOF AND ASSUMES NO RESPONSIBILITY FOR ANY INACCURACIES, ERRORS, OR OMISSIONS THAT MAY APPEAR IN THIS INFORMATION. AMD SPECIFICALLY DISCLAIMS ANY IMPLIED WARRANTIES OF NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR ANY PARTICULAR PURPOSE. IN NO EVENT WILL AMD BE LIABLE TO ANY PERSON FOR ANY RELIANCE, DIRECT, INDIRECT, SPECIAL, OR OTHER CONSEQUENTIAL DAMAGES ARISING FROM THE USE OF ANY INFORMATION CONTAINED HEREIN, EVEN IF AMD IS EXPRESSLY ADVISED OF THE POSSIBILITY OF SUCH DAMAGES. AMD, the AMD Arrow logo, AMD Instinct, ROCm, and combinations thereof are trademarks of Advanced Micro Devices, Inc. PyTorch, the PyTorch logo and any related marks are trademarks of The Linux Foundation. Other product names used in this publication are for identification purposes only and may be trademarks of their respective companies. © 2026 Advanced Micro Devices, Inc. All rights reserved.

Third-party content is licensed to you directly by the third party that owns the
content and is not licensed to you by AMD. ALL LINKED THIRD-PARTY CONTENT IS
PROVIDED "AS IS" WITHOUT A WARRANTY OF ANY KIND. USE OF SUCH THIRD-PARTY CONTENT
IS DONE AT YOUR SOLE DISCRETION AND UNDER NO CIRCUMSTANCES WILL AMD BE LIABLE TO
YOU FOR ANY THIRD-PARTY CONTENT. YOU ASSUME ALL RISK AND ARE SOLELY RESPONSIBLE
FOR ANY DAMAGES THAT MAY ARISE FROM YOUR USE OF THIRD-PARTY CONTENT.
