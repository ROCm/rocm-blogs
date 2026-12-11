---
blogpost: true
blog_title: "MOAT: Porting 100+ CUDA Projects to ROCm with AI Agents"
date: "11 Dec 2026"
author: "Jeff Daily"
thumbnail: 'moat-thumbnail.jpg'
tags: "Agentic Coding, AI/ML, HPC, Scientific Computing, C++"
category: "Software tools & optimizations"
target_audience: "Developers and maintainers of CUDA open-source projects, and engineers curious how AI coding agents can carry real porting work to AMD GPUs"
key_value_propositions: "AI coding agents, held to a strict human-approval and real-hardware validation process, ported more than a hundred popular CUDA projects to ROCm and HIP; the ports and the porting knowledge are open"
language: English
myst:
    html_meta:
        "author": "Jeff Daily"
        "description lang=en": "How a pipeline of AI coding agents, with a person approving every public step, ported over 100 open-source CUDA projects to ROCm and HIP."
        "keywords": "MOAT, CUDA to HIP, HIP port, ROCm, AI agents, agentic coding, Claude Code, Codex, wavefront, wave64, wave32, open source, AMD-Ecosystem"
        "vertical": "AI, HPC, Developers"
        "amd_category": "Developer Resources"
        "amd_asset_type": "Blog"
        "amd_technical_blog_type": "Tools, Features, and Optimizations"
        "amd_blog_hardware_platforms": "Instinct GPUs, Radeon Graphics, Ryzen Processors"
        "amd_blog_development_tools": "ROCm Software, Open-Source Tools"
        "amd_blog_applications": "Computer Vision, Data Science, Generative AI"
        "amd_blog_topic_categories": "Software & Ecosystem"
        "amd_blog_authors": "Jeff Daily"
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

# MOAT: Porting 100+ CUDA Projects to ROCm with AI Agents

MOAT is expanding the software available to AMD GPU users through AI-assisted porting, hardware validation, and human review. As of November 30, 2026, the effort has completed 127 CUDA-to-HIP ports, with 119 upstream pull requests opened and 38 merged or landed.

[HIP](https://rocm.docs.amd.com/projects/HIP/en/latest/) is a portable C++ GPU programming model and runtime API: code written in HIP runs on AMD GPUs. HIP runs on ROCm, AMD's open software platform for GPU computing.

**[MOAT](https://github.com/AMD-Ecosystem/moat)**, short for *Migration Orchestration via Automated Translation*, started at the end of May 2026. Each port is a small job on its own, and AI coding agents make it practical to do hundreds of them. Agents screen a candidate, plan the port, write it, review it, and run the project's own test suite on real AMD GPUs. A person approves every pull request before it reaches a maintainer. In this post, you'll see how the pipeline works and what the agents learned about the portability bugs a second GPU architecture exposes. You'll also see the bugs they found in the projects, in ROCm and in LLVM, how to port a CUDA project of your own, and some fun numbers from the first six months.

## Highlights

The ports matter most where a project's maintainers took AMD support in and kept going with it. A few examples:

- **[COLMAP](https://github.com/colmap/colmap)** is the standard open-source tool for rebuilding 3D scenes from photos. Its lead maintainer reviewed the GPU SIFT port over several rounds, sent fixes to our fork, and [landed it](https://github.com/colmap/colmap/pull/4795) with every commit kept. COLMAP's README now says AMD GPUs are supported through HIP and ROCm when building from source.
- **[ALIEN](https://github.com/chrxh/alien)**, a GPU artificial-life simulator, had an open issue from users asking for AMD GPU support. The maintainer asked for one round of code reorganization, [merged the port](https://github.com/chrxh/alien/pull/710), and now ships an AMD build in the nightly Windows installer.
- **[k2](https://github.com/k2-fsa/k2)**, a speech-recognition library, [merged the port](https://github.com/k2-fsa/k2/pull/1353). Its maintainers then built ROCm wheels, a ROCm CI job, and an [installation page](https://k2-fsa.github.io/k2/rocm.html) themselves.
- **[TornadoVM](https://github.com/beehive-lab/TornadoVM)**, which runs Java code on GPUs, [merged a native HIP backend](https://github.com/beehive-lab/TornadoVM/pull/1327) after two maintainers approved it, one of them testing it on an AMD Radeon 890M laptop GPU. They then suggested their LLM engine as the next project to port.
- **[IBM aihwkit](https://github.com/IBM/aihwkit)**, an analog AI hardware simulation toolkit, has no AMD hardware to test on, so its maintainers added a README section that [points users to the AMD fork](https://github.com/IBM/aihwkit#running-on-amd-gpus-rocmhip), which MOAT keeps in sync with upstream.
- **[PyTorch3D](https://github.com/facebookresearch/pytorch3d)** at Meta added a ROCm build job to its CI along with the port.

Several maintainers also suggested other projects of theirs for MOAT to port next, and those are now in the pipeline.

## At a Glance

As of November 30, 2026:

- **587** candidate repositories screened, and **179** adopted and forked into the [AMD-Ecosystem](https://github.com/AMD-Ecosystem) GitHub organization.
- **127** ports built and passing their own test suites on AMD GPUs, **105** of them on both AMD wavefront widths and on Windows.
- **119** upstream pull requests opened, **38** merged or landed so far, including Meta's FAISS and NVIDIA's barney and cuBQL.
- About **111 million** agent tokens and **1,992** failed builds along the way.
- **At least 70** latent bugs found in the ported projects, **45** issues filed against ROCm and AMD GPU libraries, and **8** compiler bugs found in LLVM.
- **93** runtime fault patterns, among more than 330 entries, written down in an open AMD AI skill for the next porter, human or agent.

## How MOAT Works

MOAT is open-source tooling, in [AMD-Ecosystem/moat](https://github.com/AMD-Ecosystem/moat), that drives off-the-shelf coding agents (Claude Code or Codex) and records each project's state, so any machine can pick up where another left off. If you want the internals, [MOAT, visually](https://github.com/AMD-Ecosystem/moat/blob/main/VISUAL.md) walks through them in twelve diagrams.

Every project moves through five roles:

1. **Intake** checks the license, looks for an existing AMD port, judges whether the project is viable, and writes a recommendation. It never decides whether to adopt the project; a person makes that call by creating the fork.
2. **Planner** reads the build system and the CUDA surface, picks a porting strategy, and writes `plan.md`.
3. **Porter** implements the port on the fork's `moat-port` branch and builds it.
4. **Reviewer** reviews the fork diff and records findings. It can send the work back to the porter.
5. **Validator** builds the port and runs the project's real tests on one AMD GPU, recording the result against the exact commit it tested.

Validation is where most of the interesting work happens. A compile is not evidence. AMD calls a group of GPU threads that execute in lockstep a [wavefront](https://rocm.docs.amd.com/projects/HIP/en/latest/understand/hardware_implementation.html), the counterpart of a CUDA warp. Its width depends on the GPU family, so a port counts as done only after the project's own tests pass on three kinds of hardware, which MOAT calls *gates*:

- **wave64**: a GPU with a 64-lane wavefront. That covers AMD's GCN architecture and CDNA 1 through 4, which include every AMD Instinct™ GPU before the MI450 series. MOAT tests on Instinct MI200, MI300, and MI350 series GPUs.
- **wave32**: a GPU with a 32-lane wavefront. That covers AMD Radeon™ RX 5000 series and later GPUs (RDNA) and the AMD Instinct MI450 series (CDNA 5). MOAT tests on Radeon RX 7000 and RX 9000 series GPUs.
- **windows**: a Windows machine with an AMD GPU.

The wave64 gate catches the most bugs. CUDA code has assumed a 32-thread warp for its entire history, and plenty of it hard-codes that number in ways no compiler can flag.

A test result counts only for the exact code it tested. Change the port, and every platform validates it again.

## What a Person Decides

The agents work autonomously inside a fence, and the tooling enforces the fence; nobody relies on the agents to behave. A person decides:

- whether a project is adopted (an agent cannot create the fork),
- whether a license is cleared, beyond the ones approved in advance,
- whether to set a project aside,
- whether a gate may be waived,
- and anything visible on an upstream repository.

That last point matters most to maintainers. An agent writes every upstream pull request and says so in the description. Before it opens, a person reads and approves it on a review page in the AMD fork. MOAT sends at most one pull request per project. No bot follows up on a schedule; every reply to a maintainer is a separate decision by a person. A maintainer can tell us to stop with a comment or an opt-out issue. The tooling then enforces it in three places: the repository drops out of the candidate list, cannot be adopted, and cannot receive a pull request.

Maintainers have answered in more than one way: most merged the port or are reviewing it, and some, like IBM's aihwkit team, point their users at the AMD fork instead.

## How the Ports Are Built

The [HIP porting guide](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_porting_guide.html) covers the general approach. MOAT's planner sorts every project into one of two main strategies, with a catch-all for the rest:

- **Pure CMake projects** get a single compatibility header that maps CUDA names to HIP, plus `enable_language(HIP)`. The same source tree then builds with CUDA for NVIDIA GPUs and with HIP for AMD GPUs, so maintainers take on no second fork to maintain. Where possible, the port puts shadow headers on the HIP include path only, so the source tree stays identical to upstream and the diff stays small.
- **PyTorch extensions** rely on PyTorch's build-time hipify step, which translates CUDA source to HIP much like AMD's [HIPIFY](https://rocm.docs.amd.com/projects/HIPIFY/en/latest/) tools. The port fixes only what hipify cannot.
- **Everything else** includes runtime PTX with the CUDA driver API, qmake, Go with cgo, Java FFM, Rust `cc` builds, and code generators. All of these showed up.

For the CMake strategy, the start of a compatibility header looks like this. A real one covers every CUDA name the project uses. CMake adds it only to the HIP build, so the CUDA build never sees it.

```cpp
// cuda_to_hip.h: used only by the HIP build
#include <hip/hip_runtime.h>
#define cudaMalloc         hipMalloc
#define cudaMemcpyAsync    hipMemcpyAsync
#define cudaStream_t       hipStream_t
```

The goal is always the smallest complete port: keep the upstream structure, add AMD support, and change nothing else. Before a person sees a port, it is also compiled with `nvcc`, so every existing user keeps a working build. The median port diff is about 500 lines. The smallest, for the PyTorch extension FastGeodis, touched 2 files with 26 lines added and 2 removed; PyTorch's hipify step translated the rest.

## What the Agents Learned

When an agent hits a bug that would also catch someone porting a *different* project, the lesson goes into a shared skill, `cuda-to-rocm`, which every role reads before it starts. We review each lesson alongside the port that produced it, so nothing unreviewed lands in the shared knowledge. The skill is not tied to MOAT: AMD publishes it in the [AMD AI Skills](https://github.com/amd/skills) catalog as [`moat-cuda-to-rocm`](https://github.com/amd/skills/blob/main/skills/moat-cuda-to-rocm/SKILL.md), so you can load it into your own coding agent and port a CUDA project yourself. Every port MOAT finishes can make that skill better. It now holds more than 330 entries, 93 of them runtime fault patterns in four groups. Most share a theme: code that depends on behavior a language or API never promised, and that happens to work on one GPU. Porting to a second architecture exposes these bugs, and fixing them makes the code more correct everywhere. Some favorites:

- **Warp size is not 32.** It is 64 on GCN and CDNA 1 through 4, and 32 on RDNA and CDNA 5. Arrays sized *with* the warp size need the upper bound of 64. Arrays sized as `blockDim / warpSize` need the lower bound of 32. Getting it backwards writes out of bounds.
- **A compatibility `__ballot_sync` that casts the result to `uint32_t`** returns the wrong half of the lanes on wave64.
- **An over-wide `__shfl` width** silently clamps to the physical wavefront instead of failing. The symptom is a shifted metric, not a crash.
- **Out-of-bounds reads and uninitialized memory.** Testing across architectures exposed code that read one element past an allocation or assumed fresh device memory was zeroed. Neither is guaranteed on any GPU, so both needed fixing.
- **`-ffp-contract=fast`** is the clang default for HIP, and it forms fused multiply-adds *across* expressions, where nvcc only fuses within one. Tests with exact floating-point expectations notice.
- **`__HIP_PLATFORM_AMD__` is undefined until `hip_runtime.h` is included,** so a platform check placed above that include silently takes the CUDA branch.
- **AMD compute-capability values collide with NVIDIA architecture numbers,** so dispatch keyed on compute capability can pick the wrong code path.

The first of these is the one the wave64 gate catches most often. Here it is in code:

```cpp
// Before: assumes 32 lanes. On wave64, lanes 32-63 write past the end.
__shared__ float lane_vals[32];
lane_vals[threadIdx.x % warpSize] = v;

// After: size per-lane storage for the widest wavefront (64),
// and per-warp storage for the narrowest (32 lanes = most warps per block).
__shared__ float lane_vals[64];
__shared__ float warp_sums[1024 / 32];
```

## Bugs Found Along the Way

Running a project's real test suite on new hardware, with a new compiler, is a good way to shake out bugs. Not all of them are in the port. Counting conservatively, MOAT has turned up:

- **At least 70 latent bugs in the ported projects themselves.** These upstream defects span 40 projects. They either also affect the CUDA path or involve undefined behavior that nvcc happened to tolerate. Fixing them helps every user of the project, not just AMD users.
- **45 issues filed against ROCm and AMD GPU libraries,** covering math libraries, the HIP runtime, media decoders, packaging, HIP RT, and Orochi, and we're still reducing more to clean reproducers before filing them.
- **8 compiler bugs** in LLVM, one of which already has a [fix under review in LLVM](https://github.com/llvm/llvm-project/pull/240615).

A few favorites:

- In the quantum simulator **qrack**, a device-to-device copy ran in the wrong direction and ignored its offsets, so gates that touched paged qubits lost their amplitudes. It failed the same way on an NVIDIA GPU. The [fix merged upstream](https://github.com/unitaryfoundation/qrack/pull/1044).
- In **Leela Chess Zero**, a race between uploading the network weights and the first compute was hidden by CUDA's timing. The maintainers [fixed it upstream](https://github.com/LeelaChessZero/lc0/pull/2454).
- In **EnvGS**, NaN gradients that looked like a compiler bug turned out to be caused by `__device__` functions that could reach their end without returning a value. That is undefined behavior; nvcc and clang just handled it differently.
- In **HIP RT** and **Orochi**, 32-bit lane masks made BVH builds hang and radix sort corrupt data on 64-wide wavefronts.
- In ROCm itself, the [first HIP kernel launch silently reseeded the application's C `rand()`](https://github.com/ROCm/TheRock/issues/9865), which broke reproducible runs of a molecular-dynamics code.

## Fun Facts

These are numbers about the effort, not performance claims: every port is about making a project *work* on ROCm. They come from the telemetry MOAT records for every project as it goes: wall-clock time for every build and test command, session times, and the token counts each agent harness reports for a unit of work. Token counts are approximate. A few early ports have no token records, so treat every token total here as a lower bound.

**The funnel.** Discovery surfaced 587 candidate repositories. People screened them: 174 turned out not to be porting targets at all, 84 already supported AMD, someone else had already ported 32, and we did not pursue 31 in this effort, including projects whose dependencies need additional AMD enablement first. We forked 179 projects, and 127 of those are complete.

**Upstream pull requests.** 119 opened, 38 merged or landed, 77 still open, and 4 closed. Those merged or landed include Meta's [FAISS](https://github.com/facebookresearch/faiss/pull/5881), NVIDIA's [barney](https://github.com/NVIDIA/barney/pull/46) and [cuBQL](https://github.com/NVIDIA/cuBQL/pull/35), Meta's [PyTorch3D](https://github.com/facebookresearch/pytorch3d/pull/2039), [Leela Chess Zero](https://github.com/LeelaChessZero/lc0/pull/2420), [k2](https://github.com/k2-fsa/k2/pull/1353), [arbor](https://github.com/arbor-sim/arbor/pull/2512), [COLMAP](https://github.com/colmap/colmap/pull/4795), and [stdgpu](https://github.com/stotko/stdgpu/pull/484).

**Tokens.** The agents used about 111 million tokens across 137 projects. By role, validation took the most (about 48 million) because it runs on every platform and repeats whenever the port changes. Porting took about 32 million, review 12 million, and planning 7 million. The median complete port took about 710,000 tokens. The cheapest was tsne-cuda at about 67,000. The most expensive was opencv_contrib at about 3.7 million. Screening projects that we ended up declining cost about 2 million tokens, and we kept those in the totals.

**Failure is the job.** The agents ran 6,257 build commands, and 1,992 of them failed: about 16 failed builds for every complete port. They ran 6,411 test commands, and 1,760 of those exited with an error. Every failure was a step toward the fix. Builds took about 146 hours of wall-clock time in total, and tests about 299.

**Hardware.** We validated ports on nine GPU and operating-system combinations: AMD Instinct MI200, MI300, MI350, and MI450 series GPUs on Linux; AMD Radeon RX 7000 and RX 9000 series GPUs on Linux and Windows; and an AMD Ryzen™ AI Max laptop on Windows.

**Variety.** The 127 complete ports span 71 CMake projects, 30 PyTorch extensions, and builds in Make, qmake, Rust, Go, and Java.

## Port Your Own CUDA Project with AMD Skills

The porting guidance developed through MOAT is available in the [AMD Skills catalog](https://rocm.docs.amd.com/projects/amd-skills/en/latest/catalog.html#cross-stack) as the [`moat-cuda-to-rocm`](https://github.com/amd/skills/blob/main/skills/moat-cuda-to-rocm/SKILL.md) skill. It helps your coding agent inspect CUDA dependencies, add a HIP backend for AMD GPUs alongside the existing CUDA build, and validate the port. The guidance covers issues that can surface after API translation, including assumptions about GPU wavefront size and how to map CUDA libraries to ROCm libraries.

1. **Install the skill.** With [Node.js](https://nodejs.org) installed, run the following command from your project directory and select your coding agent when prompted:

   ```bash
   npx skills add amd/skills --skill moat-cuda-to-rocm
   ```

2. **Start with a porting plan.** Ask your coding agent:

   ```text
   Use moat-cuda-to-rocm to inspect this repository and propose a plan to add a HIP backend while preserving the CUDA build. Identify dependencies that need manual work and list the tests to run on the target AMD GPU.
   ```

3. **Pick a porting strategy.** For a CMake project, add a compatibility header and use `enable_language(HIP)` while keeping the existing CUDA sources. For a PyTorch extension, let PyTorch's build-time hipify step translate the code and fix what it misses. [HIPIFY](https://rocm.docs.amd.com/projects/HIPIFY/en/latest/) can also translate CUDA code in other projects.
4. **Validate the port on AMD hardware.** Run the project's test suite on the target AMD GPU and record the results, GPU model, and operating system. If you can, test on both wavefront widths. A port that passes on a Radeon GPU with wave32 can still fail on an Instinct MI300 series GPU with wave64, and vice versa.
5. **Check the common fault patterns.** If a test fails, use the skill to check for issues such as out-of-bounds reads, uninitialized memory, or hard-coded warp sizes.

If you would rather we did it, [file a port request](https://github.com/AMD-Ecosystem/moat/issues/new?template=port-request.yml).

## Try the Ports

Every port lives on the `moat-port` branch of its fork in the [AMD-Ecosystem](https://github.com/AMD-Ecosystem) organization. The fork's default branch stays an unmodified mirror of upstream. Once the upstream pull request merges, the project's own repository is the place to get it.

The [MOAT repository](https://github.com/AMD-Ecosystem/moat) lists every project and its status. If you maintain a project that MOAT has ported or might port, the MOAT repository's README has a section written for you, including how to opt out.

## Request a Port

Our discovery and intake are far from exhaustive. The 587 candidates came from searches and lists that are bound to miss projects people actually depend on. If there is a CUDA project you would like to run on AMD GPUs, **[file a port request](https://github.com/AMD-Ecosystem/moat/issues/new?template=port-request.yml)**. It lands in the same queue as our own discovery, and a person decides whether to take it up.

## Summary

In this post, you saw how MOAT uses a pipeline of AI coding agents (intake, planner, porter, reviewer, and validator) to port open-source CUDA projects to ROCm and HIP. You saw how tests on real wave64, wave32, and Windows hardware decide when a port is done, and how a person approves everything an upstream maintainer will see. In six months, the pipeline completed 127 ports, opened 119 upstream pull requests, and recorded what it learned in a skill with 93 runtime fault patterns that anyone porting CUDA code can use. Along the way, the agents found at least 70 latent bugs in the projects themselves, plus bugs in ROCm and LLVM. Load the `moat-cuda-to-rocm` skill to port your own CUDA project, or file a port request if you want us to take one on. Through AI-assisted porting, validation on real AMD hardware, and human review, MOAT keeps expanding the software available to AMD GPU users, one repository at a time.

## Additional Resources

- [Application portability with HIP](https://rocm.blogs.amd.com/software-tools-optimization/hipify/README.html), an earlier ROCm blog post on porting CUDA code with HIPIFY.
- [AgentKernelArena](https://rocm.blogs.amd.com/software-tools-optimization/agent-kernel-arena/README.html), on benchmarking AI coding agents for GPU kernel work on AMD GPUs.
- [HIP porting guide](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_porting_guide.html) and [HIPIFY documentation](https://rocm.docs.amd.com/projects/HIPIFY/en/latest/) in the ROCm docs.
- [`moat-cuda-to-rocm`](https://github.com/amd/skills/blob/main/skills/moat-cuda-to-rocm/SKILL.md) in the AMD AI Skills catalog.

## Acknowledgments

This post was drafted with the help of an AI coding agent from MOAT's own records, and then reviewed and edited by the author.

## Disclaimers

The information presented in this document is for informational purposes only and may contain technical inaccuracies, omissions, and typographical errors. The information contained herein is subject to change and may be rendered inaccurate for many reasons, including but not limited to product and roadmap changes, component and motherboard version changes, new model and/or product releases, product differences between differing manufacturers, software changes, BIOS flashes, firmware upgrades, or the like. Any computer system has risks of security vulnerabilities that cannot be completely prevented or mitigated. AMD assumes no obligation to update or otherwise correct or revise this information. However, AMD reserves the right to revise this information and to make changes from time to time to the content hereof without obligation of AMD to notify any person of such revisions or changes. THIS INFORMATION IS PROVIDED "AS IS." AMD MAKES NO REPRESENTATIONS OR WARRANTIES WITH RESPECT TO THE CONTENTS HEREOF AND ASSUMES NO RESPONSIBILITY FOR ANY INACCURACIES, ERRORS, OR OMISSIONS THAT MAY APPEAR IN THIS INFORMATION. AMD SPECIFICALLY DISCLAIMS ANY IMPLIED WARRANTIES OF NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR ANY PARTICULAR PURPOSE. IN NO EVENT WILL AMD BE LIABLE TO ANY PERSON FOR ANY RELIANCE, DIRECT, INDIRECT, SPECIAL, OR OTHER CONSEQUENTIAL DAMAGES ARISING FROM THE USE OF ANY INFORMATION CONTAINED HEREIN, EVEN IF AMD IS EXPRESSLY ADVISED OF THE POSSIBILITY OF SUCH DAMAGES. AMD, the AMD Arrow logo, Instinct, Radeon, Ryzen, ROCm, and combinations thereof are trademarks of Advanced Micro Devices, Inc. NVIDIA and CUDA are trademarks and/or registered trademarks of NVIDIA Corporation in the United States and other countries. Other product names used in this publication are for identification purposes only and may be trademarks of their respective companies. © 2026 Advanced Micro Devices, Inc. All rights reserved.

Third-party content is licensed to you directly by the third party that owns it and is not licensed to you by AMD.

Use or mention of third-party marks, logos, products, services, or solutions herein is for informational purposes only and no endorsement by AMD is intended or implied.
