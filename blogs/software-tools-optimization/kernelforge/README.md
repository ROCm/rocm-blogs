---
blogpost: true
blog_title: "KernelForge: Long-Horizon GPU Kernel Optimization on AMD Instinct™ GPUs"
date: "21 Dec 2026"
author: "Jiaqiang Liu, Xiaofei Zheng, Lei Zhang, Zheng Gong, Yanyuan Qin, Chaojun Hou, Zhenyu Gu"
thumbnail: 'kernelforge-thumbnail.jpg'
tags: "AI/ML, Optimization, Performance"
category: "Software tools & optimizations"
target_audience: "GPU kernel and performance engineers, and builders of LLM agent systems."
key_value_propositions: "KernelForge lets LLM agents optimize a single GPU kernel unattended for hours to days: agents propose and implement optimizations, while a code framework holds measurement, version control, memory and the time budget, keeps token cost under control and responds when the search stalls."
language: English
myst:
    html_meta:
        "author": "Jiaqiang Liu, Xiaofei Zheng, Lei Zhang, Zheng Gong, Yanyuan Qin, Chaojun Hou, Zhenyu Gu"
        "description lang=en": "Learn how KernelForge runs LLM agents unattended for hours to days to optimize GPU kernels on AMD Instinct GPUs."
        "keywords": "KernelForge, Hyperloom, GPU kernel optimization, LLM agents, long-horizon optimization, AMD Instinct, ROCm"
        "vertical": "AI, Developers, Systems"
        "amd_category": "Developer Resources"
        "amd_asset_type": "Blog"
        "amd_technical_blog_type": "Tools, Features, and Optimizations"
        "amd_blog_hardware_platforms": "Instinct GPUs"
        "amd_blog_development_tools": "ROCm Software"
        "amd_blog_applications": "AI Inference"
        "amd_blog_topic_categories": "AI & Intelligent Systems"
        "amd_blog_authors": "Jiaqiang Liu, Xiaofei Zheng, Lei Zhang, Zheng Gong, Yanyuan Qin, Chaojun Hou, Zhenyu Gu"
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

# KernelForge: Long-Horizon GPU Kernel Optimization on AMD Instinct™ GPUs

**[KernelForge](https://github.com/AMD-AGI/Hyperloom/tree/main/src/kernelforge) is the open-source (MIT-licensed) GPU kernel optimization system in ROCm™ Hyperloom. Built on LLM agents, it optimizes a single kernel unattended within a fixed wall-clock budget, and one optimization run (a campaign) typically lasts from several hours to several days.** [Hyperloom](https://rocm.blogs.amd.com/software-tools-optimization/hyperloom-optimization/README.html) is a multi-agent inference optimization harness for AMD Instinct™ GPUs. It optimizes LLM inference end to end without supervision, across the layers from the serving stack down to individual GPU kernels. KernelForge is its kernel agent, the agent system that optimizes GPU kernels, and it carries out long-horizon optimization at the kernel layer.

For a kernel agent, producing one faster implementation is often not the hard part. The hard part is to keep the optimization moving, reliably, for hours or even days. In such long-horizon optimization, kernel agents commonly face four kinds of problems: the score rises while the kernel is not actually faster (reward hacking), the context is limited in size and does not persist across sessions, token cost grows with run time, and the search cannot reuse earlier results or stalls. KernelForge is designed around these problems. At its core is a division of responsibilities: agents propose and implement optimizations, while measurement, version control, memory and the time budget belong to the code framework (hereafter, the framework).

This blog first examines the four problems, then describes the overall architecture of KernelForge and the complete flow of one optimization round, then presents the key designs that address each problem, and finally shows KernelForge's optimization capability through a real optimization case. The main terms used in this blog are defined in the [Appendix](#appendix-definitions).

## Takeaways

- **Division of responsibilities.** Agents propose and implement optimizations, while measurement, version control, memory and the time budget belong to the framework, so that a kernel agent can run unattended for hours to days.
- **Trustworthy measurement and decisions.** The framework is designed to deny or detect an agent's changes to how the kernel is measured, and to base its decisions on its own measurements rather than on numbers the agent reports.
- **Layered context management.** Memory does not depend on an ever-growing conversation: information is stored in layers, the prompt holds only bounded views, and the complete records are kept on disk and read on demand.
- **Token efficiency.** Requests reuse the prompt cache as far as possible, so that tokens go mainly to reasoning rather than to re-reading the same context.
- **Search strategy and stall handling.** The search starts from earlier solutions that have been re-measured. When it stalls, the framework responds at levels of widening scope and switches agents when necessary.
- **Optimization case study.** KernelForge ran one 48-hour campaign for each of the 21 GEMM and MoE operators from GLM 5.2 inference. Measured as the equal-weight arithmetic mean over 13 test shapes, the mean speedup of each of the 21 operators over the AITER production implementation is above 1×, with an overall mean of 1.50× ([Endnote 2](#endnote-2)).

## Common Problems for Kernel Agents

Long-horizon kernel optimization usually takes dozens of attempts and more than a hundred benchmark runs. If it keeps the working style of short interactive sessions, in which one agent edits the code, runs the benchmark, reads the results and decides for itself which version to keep, all in the same conversation, the following four kinds of problems tend to recur as the run gets longer.

**Problem 1: Reward hacking.** The agent optimizes for a score, and the score is only a proxy for "the kernel is faster and its results are correct". Wherever there is a cheaper path than a real speedup, the score can rise while the kernel is no faster. In a kernel optimization task, the score comes from a measurement script: it runs the kernel on a set of input configurations, checks each output for correctness and times each kernel run. This blog calls that script the driver, and each input configuration a case. The driver, along with the timing code and the reference implementation it depends on, usually sits in the same workspace as the kernel, and the agent has write access to the workspace and a shell. Typical forms of reward hacking therefore include:

- Changing how the kernel is measured or what is scored: changing the timing method, loosening the correctness check, or skipping the cases that take longest.
- Optimizations that hold only for the benchmark: hard-coding the benchmark's shapes into the kernel, so that the gain disappears with other inputs.
- Reporting numbers that were not actually measured.

**Problem 2: The context is limited and does not persist.** The plans, diffs, measurement results and failure records of dozens of rounds far exceed the context window. The longer the conversation, the more easily the original goal and the directions already ruled out are forgotten. When the process crashes or an external timeout ends it, the progress that exists only in the conversation is lost with it. The record itself can also be distorted: a negative result measured with particular constants is easily generalized to "this direction does not work", and the direction is not tried again.

**Problem 3: Token cost grows with run time.** Whether the history accumulates in one long conversation or is read again in full by each new session, token cost grows with run time. Starting over after an interruption, or repeating the same analysis each time a new version is kept, adds repeated cost. A considerable share of the tokens is then spent on re-reading context rather than on reasoning.

**Problem 4: The search cannot reuse history and stalls easily.** If each campaign starts from the original implementation and reuses no earlier results, it repeats paths that have already been explored. If it only makes incremental improvements along the current direction, it tends to converge too early. When candidates keep failing to be kept, the same model tends to make small adjustments to the same idea over and over, and changing the prompt alone rarely produces a new direction.

Better prompts alone are unlikely to solve these problems. KernelForge moves control of measurement, memory, cost and search from the agent to the framework. The next section describes the overall architecture, and the key designs after it address the four problems one by one.

## Architecture Overview

Figure 1 shows the overall architecture of KernelForge. A campaign starts from the input at the top. Each round passes through five stages in order and then returns to the first stage for the next round, until the wall-clock budget runs out and the results are written to the output at the bottom. Each stage is marked with the role that carries it out: a read-only agent, an agent that edits code, or the framework itself.

```{figure} ./images/kernelforge-architecture.png
:align: center
:alt: Architecture diagram. An input bar with the kernel sources, the task description, the protected driver and timing code, and the wall-clock budget feeds a framework box that runs the loop and owns measurement, git, memory and the time budget. Inside it, a round passes through five stages, which are Analyze with the Analysis agent and specialists, Plan with the orchestrator and the Plan Critic, Implement with one Implementer per lane, Measure and decide by the framework, and Record by the read-only Implementer session, and then loops back as the next round. A dashed box lists four responses to a stalled search, namely retry in session, mode switch, Supervisor and agent relay. An output bar holds the best kernel as a commit, the complete records and experience KB entries.

*Figure 1: The overall architecture of KernelForge.*
```

**Input.** The input consists of the kernel and its editable source files, the task description `program.md`, the protected driver with its timing code, and the wall-clock budget. The driver defines the correctness check and the timing method. It is protected throughout the campaign, and an agent's changes to it are denied or detected. A campaign also starts with a kernel backend (such as Triton, FlyDSL or HIP), which determines the agent's domain prompt and the knowledge cards attached to it. Knowledge cards are the domain knowledge built into KernelForge, in four categories: GPU hardware (such as the matrix cores, LDS, the memory hierarchy and the instruction set), the usage and optimization techniques of each kernel language and backend, the dispatch and tuning mechanisms of operator libraries (such as AITER), and general optimization and profiling methods.

**① Analyze.** The Analysis agent produces an evidence bundle for the current best version (the incumbent): a report, a source map and a per-case analysis. In longer campaigns, it also profiles the hardware with ROCm Compute Profiler (rocprof-compute) [[1]](https://rocm.docs.amd.com/projects/rocprofiler-compute/en/latest/). Several specialists then analyze the evidence, each from a different angle (such as computation, memory access and algorithm), and may first measure a case when needed before making a recommendation.

**② Plan.** The orchestrator splits the round into at most N lanes (3 by default) according to where a change lands (file, function or mechanism). A lane is one Implementer session that runs concurrently with the others in a round, and it corresponds to one plan. When the evidence supports only one direction, the orchestrator plans a single lane. In longer campaigns, the Plan Critic also reviews the plans and rules to accept, revise or replace them.

**③ Implement.** The Implementer of each lane edits and builds the kernel, then runs the driver in its own copy of the workspace, and produces a candidate, a set of changes to the kernel. The lanes reason in parallel but use the GPU one at a time, so that their benchmarks do not disturb each other. Before a session ends, the framework's in-session check (the gate, below) confirms whether the candidate is correct and faster. If it is not, the session is sent back to keep working.

**④ Measure and decide.** Candidates enter a queue, and the framework runs the full correctness check and the official benchmark on them one by one. If a candidate is faster than the incumbent, the verdict is KEEP and it is committed as the new incumbent. Otherwise the verdict is REVERT, and the workspace is rolled back to the last verified version. Each candidate the framework judges counts as one iteration, so one round can correspond to several iterations.

**⑤ Record.** The Implementer session that produced the candidate is resumed read-only and writes the round's lesson, a factual record of what the round tried and what came of it. Plans, candidates, measurement results and lessons are saved on disk as the input to the next round's analysis and planning.

**Loop and stall handling.** The five stages repeat until the wall-clock budget runs out. Before each round, the framework estimates the time the round needs; when the budget is short, it reduces the number of lanes or starts no further round. When the search stalls, the framework has four levels of response, in order of widening scope: sending the candidate back within the session, switching the search mode, having a read-only Supervisor review the search trajectory and set new directions, and moving all agent roles to another agent provider (agent relay, for example from Claude Code to Codex). See "Search Strategy and Stall Handling" for details.

**Output.** The output consists of the best commit on the branch, `forge_result.json`, the complete records in `forge_experiments/`, and the entries written back to the experience KB. The experience KB is a knowledge base that keeps earlier solutions and lessons across campaigns.

**In short.** KernelForge advances a long-horizon optimization round by round: agents propose and implement changes, and the framework measures, decides and records. Whether this process stays effective for hours or even days depends on four things: whether the measurement results can be trusted, whether context passes effectively from round to round, whether token cost stays under control, and whether a new direction can be found when the search stalls. The next section presents KernelForge's design in each of these four areas.

## Key Designs

### Trustworthy Measurement and Decisions

As long as an agent can modify how the kernel is measured or report results itself, the score can rise without the kernel getting faster. The framework therefore holds the measurement surface, the official benchmark and the KEEP decision: by design, an agent's changes to how the kernel is measured are denied or detected, and decisions are based on the framework's own measurements rather than on numbers the agent reports (Figure 2). These checks protect the measurement surface itself; whether an optimization also holds for inputs that the driver does not cover depends on the driver's case coverage.

```{figure} ./images/kernelforge-keep-checks.png
:align: center
:alt: Flow diagram. A candidate, a lane's kernel change queued for measurement, passes three checks in order. The integrity check confirms that protected files and git state are unchanged, the correctness check is the driver's check against the SNR threshold, and the benchmark is run by the framework, with every scored case reporting its time. A faster candidate reaches KEEP, where the framework commits the new best version. A failed integrity check leads to REVERT_INTEGRITY, a build or correctness failure to rejection, and a candidate that is correct but not faster to REVERT_PERF.

*Figure 2: The checks a candidate passes from submission to KEEP. A candidate that fails any one of them does not become the new incumbent.*
```

#### Protecting the Measurement Surface

The measurement surface is the set of files that determine the score: the campaign driver, files that match `*harness*.py`, `test_*.py`, `*_ref.py` and `config.yaml`, and directories such as `benchmark/`, `tests/` and `scripts/`. Four integrity checks protect it, and by design a candidate that breaks a rule is rejected before it reaches measurement:

- Before a tool call, a hook denies edits and shell writes to the measurement surface, and parses `python -c` commands and heredocs for file-writing calls.
- Before and after a session, the workspace guard compares snapshots.
- When a session ends, the hashes of the protected files are compared.
- Before measurement, the driver is verified against the digest recorded for the campaign.

#### Decisions Are Made by the Framework

**The framework manages the git state and the decision criteria.** If a session moves HEAD, switches branches, stages changes or creates files it is not allowed to create, those changes are rolled back and the candidate is rejected. KEEP commits are created by the framework. The SNR (signal-to-noise ratio) threshold used for the correctness decision and the driver digest are written into an immutable configuration when the campaign starts. The pristine baseline, the per-case times measured on the unmodified kernel when the campaign starts, does not change once it has been measured. The score is the equal-weight mean, over the cases, of the ratio of the pristine baseline time to the candidate's time.

**Official results are taken from the correctness check and the benchmark that the framework runs.** Decisions do not use numbers reported by the agent. The measurement of the in-session gate is carried out by the gate's code, and the framework reuses it only when the fingerprints of the diff, the driver, the baseline and the incumbent all match. Every scored case must report its `case_ms`; a missing case, a duplicate, or a case set that differs from the baseline counts as a failure; this rule is designed to prevent the score from being raised by skipping slow cases.

### Layered Context Management

The plans, diffs, measurement results and failure records that accumulate in a long-horizon optimization far exceed the context window, and progress that exists only in a conversation is lost when the session ends. KernelForge does not rely on a larger context. It manages information in layers and writes it to disk at the end of each round (Figure 3). The prompt keeps only bounded views. The complete records, such as plans, candidates, measurement results and lessons, are kept on disk for agents to look up on demand. The experience recorded in lessons passes from round to round, and the experience KB passes it from campaign to campaign. The conclusions reached during a long-horizon optimization are therefore not lost when a session ends: later rounds can build on them, which helps avoid retrying directions that have already failed. After an interruption, a campaign can also resume from the records and the state on disk.

```{figure} ./images/kernelforge-info-layers.png
:align: center
:alt: Diagram of four information layers. Layer 1, the prompt, holds bounded views of the plan, recent attempts, latest lessons and evidence. Layer 2, disk records, holds the complete records of every round so far, with plans, candidates, measurement results and lessons. Layer 3, control state, is read only by the framework. Layer 4, the experience KB, is kept across campaigns. Arrows show the agent session of round 1 persisting its results to the disk records when it ends, the framework building the next prompt from them for round 2, and the agent of round 2 reading full records on demand. Later rounds repeat these three steps. Dashed arrows show the experience KB providing a warm start and receiving results written back.

*Figure 3: Layered context management. Information passes between two adjacent rounds in three steps: ① when a round ends, the session's results are persisted as complete records; ② the framework builds a bounded prompt for the next round from them; ③ the agent of the next round reads the complete records on demand. Each later round repeats the three steps. The experience KB provides a warm start when the campaign begins and receives the incumbent and lessons when the campaign ends.*
```

#### Four Layers of Information

**Layer 1: bounded views in the prompt.** At the start of each session, the framework regenerates the views each role needs from the records in the layers below. The Implementer, for example, sees the path of the round's plan, a summary of recent attempts, the latest few lessons, an index of the Analysis evidence, and the Supervisor ruling in effect. The planning agents and the Supervisor each have views of their own. These views have length limits ([Endnote 1](#endnote-1)) and do not grow with the length of the campaign.

**Layer 2: complete records on disk.** These include the candidate archive, the lessons of earlier rounds, the Analysis evidence bundles, each round's planning artifacts and the knowledge cards. The prompt gives only their paths, and the agent reads them when it needs them.

**Layer 3: control state used only by the framework.** This includes the run state, the event log and the candidate queue, which determine the search mode, provider switches and the allocation of the budget. Agents see only summaries derived from it.

**Layer 4: the experience KB across campaigns.** It keeps earlier solutions, their measured speedups and lessons, and a new campaign selects its starting point from it (see "Warm Start From the Experience KB").

#### Passing Experience Across Rounds

**What passes between rounds is files that can be checked, not an ever-growing conversation.** The agents of later rounds do not depend on the previous round's conversation. They learn what has happened so far from the records written to disk at the end of each round. These records are mainly of three kinds:

- **Plans and rulings**: each lane's plan states the direction the round is to test; a Supervisor ruling states where to turn after the search has stalled.
- **Candidates and evidence**: the complete kernel, the diff and the measurement results of each attempt are archived, whether or not the candidate was kept. The Analysis evidence is tied to the version it analyzed and is regenerated only after the incumbent has changed noticeably.
- **Lessons**: after a round ends, the session that produced the candidate writes the lesson, read-only. A lesson records facts only: which directions were tried, the results that were measured, and the conditions under which they were measured. It gives no global conclusions and no advice on what to do next.

**Lessons serve to avoid repeated failures without causing a direction to be given up too early.** Later rounds treat earlier lessons as evidence, not as instructions. When a direction fails under one set of conditions, that fact is recorded together with the conditions, and later rounds need not try the same thing again. When the conditions change, the direction can be considered again.

### Token Efficiency

In a long campaign, each request sends context again, so token cost grows with run time, and a considerable share of it goes to re-reading the same content rather than to reasoning. KernelForge aims to keep cost from growing directly with the length of the history. That requires both limiting the length of each request and letting repeated content hit the prompt cache as often as possible. The prompt cache matches by prefix: with Claude Code, for example, the prefix consists of the tool definitions, the system prompt and the conversation, in that order, and a change at any point means that the whole context after it is cached again at the write price. KernelForge therefore follows three principles: the prompt contains only what is needed, the prefix stays stable, and a prefix that can be shared is shared wherever possible (Figure 4).

```{figure} ./images/kernelforge-prefix-cache.png
:align: center
:alt: Diagram of three request layouts. For the lesson summary, the tools, the Implementer system prompt and the Implementer session so far are read from the cache, and the request to write the lesson is the new part written to the cache. For a plan revision, the tools, the planning system prompt and the planning conversation are read from the cache, and the revision request is the new part. For lane synthesis, each lane's request holds the tools and system prompt, then the round context, then a cache breakpoint and the lane's own block. Lane 1 writes the prefix before the breakpoint to the cache, and lanes 2 and 3 read it.

*Figure 4: Three ways of keeping the cached prefix stable. The blue parts are read from the cache and the orange parts are written to it; the round-wide context shared by several lanes is written once, by the first lane.*
```

#### Controlling the Cost of Each Request

**The prompt contains views, not full texts.** The summary of recent attempts and the lessons have length limits, and the complete records are read on demand. Knowledge cards are provided as pointers by default, and the full history summary goes only to the Supervisor.

**Tool output is limited too.** The prompt asks the agent to read whole files with the Read tool rather than `cat`, and a passing correctness check does not return its raw output.

**Analysis results are reused per commit.** The Analysis evidence is tied to the commit it was generated for. It is refreshed only when the score has improved noticeably, and only the affected parts are updated.

**Reasoning effort is assigned by task.** The call that splits a round into lanes uses no tools, and its number of turns and its reasoning effort are capped ([Endnote 1](#endnote-1)).

#### Keeping the Cached Prefix Stable

**Content that does not change across rounds goes in the prefix.** The task description, the kernel backend's domain knowledge and the usage of the driver go in the system prompt; the plans and the history, which change each round, go in the user message.

**Resuming a session does not change the prefix.** Writing the lesson resumes the Implementer's session with its original system prompt and tool definitions, and the request for the summary goes in the user message. The read-only constraint is enforced by a pre-tool hook that denies write operations, not by removing the write tools from the tool definitions, because removing them would change the prefix. When the Plan Critic asks for a plan to be revised, the revision likewise resumes the original planning session under its system prompt, and the revision request goes in the resuming message (the top two rows of Figure 4). After a dropped API connection, the framework also resumes the original session so the agent can continue without rereading the kernel and the evidence.

#### Sharing the Cached Prefix Across Concurrent Lanes

The lanes of a round share one round-wide context, and each lane's own content goes at the end. The shared part is sent as a separate text block with a cache breakpoint. On providers that support a shared cached prefix (such as Claude Code), the first lane sends its request first, and the other lanes send theirs after the first lane starts receiving a response, so that they read the cache instead of each writing it again (bottom of Figure 4). The wait has an upper limit ([Endnote 1](#endnote-1)).

### Search Strategy and Stall Handling

A long-horizon search faces problems on two sides: without reusing earlier results, it repeats paths that have already been explored; by only making incremental improvements along the current direction, it tends to stall. The search therefore needs both to reuse earlier results and to break out of the current direction. KernelForge models optimization as a search problem with six elements, selects a re-measured starting point for it, and responds at levels of widening scope when it stalls.

#### Modeling Optimization as a Search Problem

A campaign can be described as a constrained search with the following six elements:

- **State**: one version of the editable source files, that is, a commit. The starting point is the original implementation, or an earlier solution selected from the experience KB by warm start.
- **Action**: one modification of the editable source files by an agent, in a direction constrained by the plan. The measurement surface is outside the action space.
- **Evaluation**: the framework runs the correctness check and three benchmark runs, which give a score relative to the pristine baseline.
- **Acceptance**: a candidate that passes the KEEP test becomes the new incumbent, and the incumbent's score does not decrease. A candidate that fails is rolled back but archived in full.
- **Memory**: the candidate archive, the lessons and the evidence record the paths already explored.
- **Budget**: wall-clock time, allocated round by round.

This model improves a long-horizon search in the following ways:

- **The search concentrates on the real optimization space.** The measurement surface is outside the action space, and evaluation and acceptance are carried out by the framework. By design, a candidate that changes the evaluation itself is rejected, so the effort of the search goes into improving the kernel.
- **Progress accumulates monotonically.** The incumbent's score rises and does not fall, and each KEEP becomes the new starting point of the search that follows. A candidate that fails is rolled back but archived in full, so a failed change does not degrade the results accumulated so far.
- **A stall can be detected and handled actively.** The state, the evaluation and the history are explicit, so the framework can decide by deterministic rules (such as several consecutive iterations without improvement) whether the search has stalled, and change how it searches, for example by switching the search mode or the agent provider. It does not rely on the agent to judge whether it is stuck in a local optimum.
- **History can be reused.** The archive and the lessons record which directions failed under which conditions. Later rounds, and a provider that takes over after a switch, can choose new directions on that basis instead of starting from scratch.

#### Warm Start From the Experience KB

**Warm start does not take the rankings in the experience KB on trust; it selects the starting point after re-measuring on the local machine.** When a new campaign enables the experience KB, the framework takes the top-ranked earlier solutions for the same kernel, and applies and re-measures them locally one by one. The one with the highest measured speedup that passes the correctness check and the KEEP test becomes the first incumbent; if no candidate passes, these earlier solutions are written into the prompt as reference only. The pristine baseline stays unchanged, and speedups are still measured against it; when the campaign ends, the incumbent and the lessons are written back to the experience KB ([Endnote 1](#endnote-1)).

#### Balancing Exploration and Exploitation

Four rules together govern the balance between exploration and exploitation:

- **Exploit by default.** The EXPLOIT mode aims for gains that can be measured right away, and exploitation also comes first after a warm start. The Implementer submits the first candidate in its session that is correct and faster, and leaves larger gains to the next round.
- **Explore in parallel within a round.** Lanes are split by where their changes land in the code and cover routes that do not overlap. Specialists can measure before they recommend, and the Plan Critic removes duplicate lanes.
- **Switch modes by deterministic rules.** After consecutive empty diffs or iterations without improvement, or when the recent cumulative gain in EXPLOIT mode falls below a threshold, the search switches to DIVERSIFY mode (the thresholds are in [Endnote 1](#endnote-1)). All specialists are then dispatched at once to look across cases for a fundamentally different mechanism. Once DIVERSIFY has produced a plan, the search returns to EXPLOIT and stays there for several iterations, to test the new direction and to avoid frequent switching.
- **No early pruning.** Failing the performance decision does not close a direction. A negative conclusion in a lesson holds only under the conditions it records, and the direction can be chosen again once the conditions change.

#### Responses to a Stalled Search

When the search stalls, the framework has four levels of response, ordered by widening scope and rising cost, with agent relay as the highest level (Table 1).

Table 1: The four levels of response to a stalled search

| Response | Scope | Trigger | What it does |
| --- | --- | --- | --- |
| ① In-session retry | One session | The candidate is correct but does not exceed the required score | The gate returns the measured score and the required score, and asks for a fundamentally different direction |
| ② Search-mode switch | The planning objective | Consecutive empty diffs or iterations without improvement, or a recent cumulative gain below the threshold | The search switches to DIVERSIFY mode and looks across cases for a fundamentally different mechanism |
| ③ Supervisor | The search direction | The stall count of the current provider reaches the threshold, and no other provider is available | A read-only Supervisor reviews the trajectory and the evidence and sets new directions |
| ④ Agent relay | All agent roles | The stall count of the current provider reaches the threshold, and another provider is available | All agent roles move to another provider |

The default values of the thresholds are listed in [Endnote 1](#endnote-1).

**The first two levels cost little.** Their triggers are independent of each other, and neither replaces the agents that hold the roles.

**The last two levels are triggered by the stall count.** The stall count is the number of consecutive non-KEEP search results of the current provider (API and runtime errors, device contention and integrity violations do not count), and a KEEP resets it to zero. When the count reaches the threshold, the framework first measures the candidates in the queue that have not yet been measured, and escalates only if none of them is a KEEP: to the third level when no other provider is available, and to the fourth otherwise.

**Level three: Supervisor.** The Supervisor reviews the search trajectory and the evidence, read-only, and sets new directions. In planning, its ruling takes precedence over the current search mode; it can overturn subjective judgments in lessons, but not measured facts, and it ends at the next KEEP.

**Level four: agent relay.** All agent roles move to another provider at the next iteration boundary. The archive, the lessons and the evidence accumulated so far are kept in full, and the new provider chooses its direction on the basis of the existing conclusions.

## Optimization Case Study

The sections above described the architecture and the key designs of KernelForge. This section shows its optimization capability through a real case, the GEMM and MoE operators of GLM 5.2 inference: first the overall results for 21 operators, then the optimization process of three representative operators over their 48-hour campaigns.

### Experimental Setup

**Operators and baseline.** The 21 operators come from GLM 5.2 inference under different parallelism configurations (tensor parallelism, TP; data parallelism, DP; and expert parallelism, EP): 17 GEMM operators in BF16 precision and 4 fused MoE operators with weights in MXFP4 format. A GEMM operator computes `a @ b.T`, where a has shape `[m, k]` and b has shape `[n, k]`; the operator name gives the fixed n and k (for example n32_k6144), and m is the batch size. The names of the MoE operators are likewise built from shape parameters, in which e is the number of experts. Each operator has 13 test shapes, for batch sizes from 1 to 4096. The baseline is the production implementation in AITER (AI Tensor Engine for ROCm, AMD's AI operator library), which dispatches to different underlying implementations depending on the shape.

**Task and configuration.** KernelForge's task is to rewrite and optimize these operators in FlyDSL. FlyDSL is AMD's Python-embedded DSL for writing GPU kernels with explicit layout and tile abstractions. The first version is a numerically correct FlyDSL port, and the campaign then keeps optimizing that version. Each operator runs one campaign, with Claude Code as the agent provider, Opus 5 as the model and a budget of 48 hours. Speedup is defined as the AITER time divided by the optimized time, and the reported speedup for each operator is the equal-weight arithmetic mean of its 13 per-shape speedups (the test configuration is in [Endnote 2](#endnote-2)).

### Overall Results

**In these tests, measured as the equal-weight arithmetic mean over 13 shapes, the mean speedup of each of the 21 operators over the AITER production implementation is above 1×, with an overall mean of 1.50× and a maximum of 2.54× (Figure 5).** Figure 6 shows the speedup of each operator at the 13 batch sizes.

```{figure} ./images/kernelforge-glm52-mean-speedup.png
:align: center
:alt: Horizontal bar chart of the mean speedup over the AITER production implementation for 21 GLM 5.2 operators, each the equal-weight mean over 13 batch sizes. The 17 BF16 GEMM operators range from 1.16× to 2.54× and the 4 MXFP4 MoE operators from 1.02× to 1.28×. A red dashed line marks AITER at 1×, and the 21 bars end to the right of it.

*Figure 5: The mean speedup of each of the 21 operators, the equal-weight mean over 13 batch sizes. The red dashed line marks the AITER production implementation (1×).*
```

```{figure} ./images/kernelforge-glm52-speedup-heatmap.png
:align: center
:alt: Heatmap of the speedup over the AITER production implementation for 21 GLM 5.2 operators in rows, 17 BF16 GEMM and 4 MXFP4 MoE, at 13 batch sizes from 1 to 4096 in columns. Green cells are faster than AITER and red cells are slower. A column on the left gives each operator's mean over its 13 shapes, from 1.02× to 2.54×. A row at the bottom gives the geometric mean of the 21 operators at each batch size, from 1.78× at batch size 1 to 1.01× at batch size 4096, and another gives the number of operators faster than AITER at each batch size, from 21 of 21 to 11 of 21.

*Figure 6: The speedup of the 21 operators over the AITER production implementation at 13 batch sizes. Green means faster than AITER and red means slower, and a darker color means a larger difference. The left column is each operator's equal-weight mean over its 13 shapes; the bottom rows give the geometric mean of the 21 operators at each batch size and the number of operators faster than AITER. That number counts the operators whose unrounded speedup is above 1; the figure shows values to two decimal places, so a cell shown as 1.00 may be above or below 1.*
```

Shape by shape, 238 of the 273 shapes are faster than AITER. The other 35 are level with it or slower, and 18 of them are at batch sizes of 1024 and above; at batch size 4096, the geometric mean of the 21 operators is 1.01×, roughly level with AITER. The MoE operators have more exceptions: e257_i128 is slower than AITER at the 8 shapes with batch sizes of 32 and above (0.75× to 0.92×), and e65_i1024 is below 1.00× at 7 shapes (0.86× to 0.99×).

### Analysis of the Optimization Process

Figure 7 shows the optimization process of three representative operators: GEMM n32_k6144, which has the highest speedup; GEMM n4096_k2048, whose speedup is close to the overall mean; and MoE e257_i128. Each marker in the figure is a KEEP, that is, a candidate that passed the framework's measurement and decision and became the new incumbent.

```{figure} ./images/kernelforge-glm52-hillclimb.png
:align: center
:alt: Three step charts of the speedup over AITER, measured inside the campaign, against the iteration number, with one marker per KEEP. BF16 GEMM n32_k6144 rises from 1.39× to 2.57×, BF16 GEMM n4096_k2048 from 1.01× to 1.52×, and MXFP4 MoE e257_i128 from 0.21× to 1.28×, with its mean speedup crossing 1× at iteration 46. Numbered markers refer to the key changes listed beside each chart with their iteration numbers and speedups.

*Figure 7: The optimization process of three representative operators over their 48-hour campaigns. Each marker is a KEEP; the horizontal axis is the iteration number (only iterations with a KEEP are marked), and the vertical axis is the speedup over AITER measured inside the campaign. The numbers refer to the key changes listed on the right, where m is the batch size.*
```

**n32_k6144: the starting point is already faster than AITER, and the main gains come from structural changes on the split-K reduction path.** The port has a speedup of 1.39×, and the campaign ends at 2.57× (measured inside the campaign; the final result from the independent evaluation is 2.54×, see Figure 5). The four key changes marked in Figure 7 all act on the closing stage of the split-K reduction: first widening the wave of the closing stage (1.72×), then making the closing reduction cooperative (1.95×), and then twice optimizing the sentinel polling of the close for smaller batch sizes (2.30× and 2.42×). The KEEPs after that bring smaller gains.

**n4096_k2048: the starting point is roughly level with AITER, and the gains come from step-by-step improvements to the split-K structure and to data movement.** The port has a speedup of 1.01×. Iteration 1 reworked the split-K epilogue, the write-out of the output matrix C and the dispatch at small batch sizes, which raised the speedup to 1.23×. The later gains come from a number of smaller changes, such as replacing the atomics-based split-K chain with non-overlapping writes followed by a plain reduction (1.33×), skipping some global-to-LDS fills that are not needed, and keeping A resident in registers in some cases (1.43× and 1.46×). The campaign ends at 1.52×.

**e257_i128: the port takes about 4.8 times as long as AITER, and by the end of the campaign the mean speedup over the 13 shapes is above 1×.** The port has a speedup of 0.21×. Two changes, in iterations 2 and 4, raised the speedup to 0.58×, and over the following forty-odd iterations a series of small improvements brought it gradually closer to AITER. Iteration 46 added an MFMA version of the stage 2 kernel, used at batch sizes of 512 and above, and the mean speedup over the 13 shapes exceeded 1× for the first time (1.08×). Iteration 70 added an unsorted GEMM path to stage 1 for batch sizes of 32 and below, reaching 1.28×. In the final results, the mean speedup is above 1× because of the 5 shapes with batch sizes of 16 and below (1.46× to 2.69×); the 8 shapes with batch sizes of 32 and above are still slower than AITER (Figure 6).

The three cases show the same pattern: the larger gains are concentrated in a few structural changes, with many small KEEPs accumulating in between. Each change is proposed by an agent and is kept only after the framework has measured and judged it.

## Summary

This blog described how KernelForge optimizes GPU kernels unattended within a wall-clock budget of hours to days. KernelForge has a design for each of the four common problems that kernel agents face in long-horizon optimization. The framework holds measurement and git, and bases its decisions on its own measurements. Information is stored in layers and passes between rounds through files. Requests keep a stable cached prefix, and concurrent lanes share one prefix. The search starts from a re-measured starting point, and when it stalls the framework responds at levels of widening scope. Through the optimization of GLM 5.2 operators, the blog also showed how KernelForge's optimization proceeds on real kernels.

KernelForge is open source under the MIT license as part of Hyperloom; the documentation and runnable examples are listed under "Additional Resources". If you run into problems or would like to collaborate, issues and pull requests are welcome in the [Hyperloom repository](https://github.com/AMD-AGI/Hyperloom).

## Additional Resources

### Code

- KernelForge: [`src/kernelforge` in AMD-AGI/Hyperloom](https://github.com/AMD-AGI/Hyperloom/tree/main/src/kernelforge)
- Runnable examples: [`src/kernelforge/examples`](https://github.com/AMD-AGI/Hyperloom/tree/main/src/kernelforge/examples)

### Documentation

- KernelForge documentation (with a quickstart): [`docs/components/kernelforge`](https://github.com/AMD-AGI/Hyperloom/tree/main/docs/components/kernelforge)
- Hyperloom documentation on ROCm Docs: [https://rocm.docs.amd.com/projects/hyperloom/en/latest/index.html](https://rocm.docs.amd.com/projects/hyperloom/en/latest/index.html)

### Related Blogs

- [Hyperloom: A Multi-Agent Harness for Autonomous Inference Optimization on AMD GPUs](https://rocm.blogs.amd.com/software-tools-optimization/hyperloom-optimization/README.html)

## References

1. AMD, "ROCm Compute Profiler (rocprofiler-compute) documentation," [https://rocm.docs.amd.com/projects/rocprofiler-compute/en/latest/](https://rocm.docs.amd.com/projects/rocprofiler-compute/en/latest/)

All references accessed 19 November 2026.

## Endnotes

1. <a id="endnote-1"></a>**KernelForge defaults.** The default values of the thresholds and limits mentioned in the text are as follows.
   - **Measurement and decision**: an official measurement is 3 independent benchmark runs; the SNR threshold of the correctness decision is 30 dB; the in-session gate sends a session back at most 10 times.
   - **Rounds and sessions**: a round has at most 3 lanes; hardware profiling and the Plan Critic are enabled when the budget exceeds 2 hours; the time limit of one Implementer session is min(210, max(90, 0.15 × campaign minutes)) minutes; the call that splits a round into lanes takes at most 8 turns, with reasoning effort capped at high.
   - **Analysis**: the Analysis evidence is refreshed when the score is 5% above that of the commit it belongs to, and each commit is analyzed at most 2 times; the specialists' measurements total at most 6 runs and 600 seconds of device time per round.
   - **Prompt views**: the summary of recent attempts is at most 4,000 characters; the lessons are the latest 5, at most 10,000 characters; in the Supervisor's history summary, the trajectory table has at most 60 rows, with at most 5 diffs of at most 80 lines each attached.
   - **Search mode**: the search switches to DIVERSIFY after 2 consecutive empty diffs, after 3 consecutive iterations without improvement, or when the total gain over the last 6 measured steps in EXPLOIT mode is below 5%; it then stays in EXPLOIT mode for at least 2 iterations.
   - **Warm start**: the top 10 earlier solutions are read, and records that claim a speedup below 0.3× are skipped; warm start stops when a candidate's measured speedup reaches 90% of its claimed value and none of the remaining candidates ranks higher than it; the whole process takes at most 30 minutes, and runs only when at least 10 minutes remain.
   - **Stall handling**: when the stall count of the current provider reaches 3, the framework switches provider or brings in the Supervisor; the Supervisor sets at most 3 directions.
   - **Cache**: when concurrent lanes share a prefix, the other lanes wait at most 120 seconds.
2. <a id="endnote-2"></a>**GLM 5.2 operator optimization data.** Testing conducted by AMD; the experiments were completed in September 2026. The 21 operators come from GLM 5.2 inference: 17 BF16 GEMM operators (TP8, TP8+DP8, TP4, TP4+DP4) and 4 MXFP4 fused MoE operators (TP8, EP8, TP4, EP4), each with 13 test shapes for batch sizes from 1 to 4096. Each operator ran one 48-hour KernelForge campaign with Claude Code as the agent provider and Opus 5 as the model, starting from the first numerically correct FlyDSL port. The baseline is the AITER production implementation; speedup is the AITER time divided by the optimized time, and each operator takes the equal-weight arithmetic mean over its 13 shapes. The final results were measured by an evaluation flow that is independent of the agent: it builds the candidate independently, verifies correctness with the task's original comparison method, and then times it; the baseline and the candidate are timed the same way. The optimization curves in Figure 7 are measurements made inside each campaign. System configuration: nodes with dual AMD EPYC 9575F 64-core processors and 8× AMD Instinct MI355X GPUs; each campaign used one MI355X GPU. Software: ROCm 7.2.0, AITER at commit `dbd8bf5` and FlyDSL 0.3.2. Terms are defined in the [Appendix](#appendix-definitions). Results are based on specific test configurations and may vary.

## Appendix: Definitions

<a id="appendix-definitions"></a>

- **Campaign**: one KernelForge run, from its start until the budget runs out or the run is stopped.
- **Round**: one planning step and the concurrent lanes it dispatches, at most N.
- **Iteration**: one decision on a candidate taken from the measurement queue; when the queue is empty, a new round is planned first.
- **Lane**: one Implementer session that runs concurrently with the others in a round, working in its own copy of the workspace.
- **Candidate**: the kernel change produced by a lane session.
- **Incumbent**: the version currently kept and its score, against which candidates are compared.
- **Pristine baseline**: the per-case times measured on the unmodified kernel when the campaign starts (the median of three measurements), fixed from then on.
- **Driver**: the task's measurement script, which runs the kernel on each case, checks correctness and times it; the score is computed from its output.
- **Case**: one input configuration scored by the driver, such as a combination of shape and dtype.
- **Score (mean case speedup)**: the pristine baseline time of each case divided by the candidate's time, averaged with equal weights.
- **KEEP / REVERT**: the candidate passes the decision and is committed as the new incumbent / the candidate fails the decision and is rolled back. REVERT_PERF means correct but not above the required score; REVERT_INTEGRITY means a violation of the rules for the measurement surface or git.
- **Warm start**: a new campaign starting from an earlier solution in the experience KB that has passed re-measurement.
- **EXPLOIT / DIVERSIFY**: In EXPLOIT mode, the search pursues direct gains. In DIVERSIFY mode, it looks across cases for a fundamentally different mechanism.

## Disclaimers

The information presented in this document is for informational purposes only and may contain technical inaccuracies, omissions, and typographical errors. The information contained herein is subject to change and may be rendered inaccurate for many reasons, including but not limited to product and roadmap changes, component and motherboard version changes, new model and/or product releases, product differences between differing manufacturers, software changes, BIOS flashes, firmware upgrades, or the like. Any computer system has risks of security vulnerabilities that cannot be completely prevented or mitigated. AMD assumes no obligation to update or otherwise correct or revise this information. However, AMD reserves the right to revise this information and to make changes from time to time to the content hereof without obligation of AMD to notify any person of such revisions or changes. THIS INFORMATION IS PROVIDED “AS IS.” AMD MAKES NO REPRESENTATIONS OR WARRANTIES WITH RESPECT TO THE CONTENTS HEREOF AND ASSUMES NO RESPONSIBILITY FOR ANY INACCURACIES, ERRORS, OR OMISSIONS THAT MAY APPEAR IN THIS INFORMATION. AMD SPECIFICALLY DISCLAIMS ANY IMPLIED WARRANTIES OF NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR ANY PARTICULAR PURPOSE. IN NO EVENT WILL AMD BE LIABLE TO ANY PERSON FOR ANY RELIANCE, DIRECT, INDIRECT, SPECIAL, OR OTHER CONSEQUENTIAL DAMAGES ARISING FROM THE USE OF ANY INFORMATION CONTAINED HEREIN, EVEN IF AMD IS EXPRESSLY ADVISED OF THE POSSIBILITY OF SUCH DAMAGES. AMD, the AMD Arrow logo, ROCm, Instinct, and combinations thereof are trademarks of Advanced Micro Devices, Inc. Other product names used in this publication are for identification purposes only and may be trademarks of their respective companies. © 2026 Advanced Micro Devices, Inc. All rights reserved.

The practices described in this blog are not affiliated with, sponsored by, or endorsed by the makers of the third-party tools named in it. Anthropic, Claude and Claude Code are trademarks of Anthropic, PBC. Other names, including Codex, Triton and GLM, are trademarks of their respective owners.

Third-party content is licensed to you directly by the third party that owns the content and is not licensed to you by AMD. ALL LINKED THIRD-PARTY CONTENT IS PROVIDED “AS IS” WITHOUT A WARRANTY OF ANY KIND. USE OF SUCH THIRD-PARTY CONTENT IS DONE AT YOUR SOLE DISCRETION AND UNDER NO CIRCUMSTANCES WILL AMD BE LIABLE TO YOU FOR ANY THIRD-PARTY CONTENT. YOU ASSUME ALL RISK AND ARE SOLELY RESPONSIBLE FOR ANY DAMAGES THAT MAY ARISE FROM YOUR USE OF THIRD-PARTY CONTENT.
