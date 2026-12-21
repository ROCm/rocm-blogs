---
blogpost: true
blog_title: "Kernel Source Mapping with TraceLens"
date: "21 Dec 2026"
author: "Ahmed Hasssan, Kyle Hoffmeyer, Tharun Adithya Srikrishnan, Deval Shah, Gabriel Weisz, Steven K. Reinhardt"
thumbnail: "kernel-tracelens-blog-thumbnail.png"
tags: "Performance, Profiling, Optimization, PyTorch, Serving"
category: "Software tools & optimizations"
target_audience: "AI/ML Performance Optimization Community"
key_value_propositions: "Fast kernel optimization/tuning"
language: English
myst:
    html_meta:
        "author": "Ahmed Hasssan, Kyle Hoffmeyer, Tharun Adithya Srikrishnan, Deval Shah, Gabriel Weisz, Steven K. Reinhardt"
        "description lang=en": "Discover how TraceLens connects GPU kernels to their source code, enabling faster performance optimization and eliminating manual kernel-to-source lookup"
        "keywords": "Kernel Source Mapping, PyTorch Profiling, Hyperloom, GPU Kernel Optimization and AI Performance Optimization"
        "vertical": "AI, HPC, Developers"
        "amd_category": "Developer Resources"
        "amd_asset_type": "Blog"
        "amd_technical_blog_type": "Tools, Features, and Optimizations"
        "amd_blog_hardware_platforms": "Instinct GPUs, Radeon Graphics"
        "amd_blog_development_tools": "ROCm Software, Open-Source Tools"
        "amd_blog_applications": "AI Inference, Deploying AI at Scale"
        "amd_blog_topic_categories": "Software & Ecosystem"
        "amd_blog_authors": "Ahmed Hasssan, Kyle Hoffmeyer, Tharun Adithya S, Deval Shah, Gabriel Weisz, Steven K. Reinhardt"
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

# Kernel Source Mapping with TraceLens

Optimizing GPU kernels in serving frameworks such as vLLM, SGLang, and ATOM with kernel libraries such as AITER, Triton, rocBLAS and hipBLASLt requires answering a simple question: *where does this kernel live in the source code?* Profilers report kernel names, but these often appear as mangled C++ symbols or opaque Triton-generated identifiers that are difficult to trace back to editable source files. Naively searching for the source implementation behind hundreds of kernels across different framework versions is time-consuming and error prone.

In this blog, we solve this problem and demonstrate a practical workflow for mapping profiler-reported GPU kernels to their source files and definitions across modern AI serving stacks. We built a kernel source mapping utility within [TraceLens](https://github.com/AMD-AGI/TraceLens). Given a kernel name from a profiler trace, it automatically identifies the corresponding source file and function definition line, allowing developers and optimization tools to jump directly to the implementation instead of spending time resolving kernel-to-source mappings. The utility supports both native GPU kernels written in C/C++ (.cu, .cuh, .hip, .h, .hpp) and Triton kernels implemented in Python (.py). It also flags non-patchable kernels and caches source indexes to make repeated lookups fast. Figure 1 illustrates the complete flow of kernel source resolution.

```{figure} ./images/figure1.png
:align: center

*Figure 1: Overview of the TraceLens kernel source utility, from a profiler kernel name to its resolved source file and code.*
```

## TraceLens

[TraceLens](https://github.com/AMD-AGI/TraceLens) is an open-source Python library for GPU performance analysis. It processes profiler traces from PyTorch, JAX, and rocprof, links each GPU kernel to the CPU op that launched it, and applies roofline analysis to identify performance bottlenecks. An autonomous analysis agent builds on top of these capabilities to detect expensive kernels, fusion opportunities, and system-level inefficiencies, producing a structured report that engineers and automated optimization tools can work on.

Kernel source mapping bridges the gap between identifying a problem and fixing it. TraceLens can tell you which kernels consume the most time and where performance is being lost, but optimization requires access to a kernel’s implementation. Given a kernel name from a profiler trace, the source mapping utility finds the corresponding source file and function, helping developers and agents quickly connect performance bottlenecks to the relevant code. This makes it easier to understand, optimize, and automatically fix performance issues.

## Why Kernel Source Mapping Is Hard

Going from a profiler-reported kernel name to its source implementation appears straightforward, but several practical challenges make reliable resolution difficult:

- **Mangled Kernel Names:** The names reported by GPU profilers are rarely the original function names. Native CUDA and HIP kernels often appear as mangled C++ symbols that encode namespaces, types, and overload information into a compiler-generated string. Resolving a kernel to its source, therefore, begins with demangling the symbol into a human-readable function name.

- **Rapidly Evolving Codebases:** Serving frameworks such as vLLM and SGLang evolve quickly. Source files may be renamed, relocated, or restructured between releases, making static mappings between kernel names and file paths fragile and difficult to maintain over time.

- **Heterogeneous Kernel Implementations:** Different kernel types require different resolution strategies. Native HIP and CUDA kernels are defined in compiled source files such as .cu, .hip, and header files, whereas Triton kernels originate from Python functions that are compiled at runtime. A single lookup mechanism is therefore insufficient for all kernel categories.

- **Non-Editable Kernels:** Not every kernel visible in a trace corresponds to source code that can be modified. A significant fraction of execution time may be spent in precompiled or auto-generated kernels, including Tensile GEMMs, MIOpen operators, Composable Kernels, and compiler-generated Triton kernels. Attempting to resolve these kernels to editable source code adds overhead while providing little value for optimization.

## TraceLens Kernel Source Utility

Figure 2 below shows how a kernel name is resolved. TraceLens first routes each kernel based on what the trace recorded: kernels with a Triton launcher (kernel_file) follow the Triton path, and all others follow the native path. Native kernels pass through a patchability gate, demangling and a source index lookup. Triton kernels go through launcher parsing, an editability check, and AST-based line pinning. The sections below walk through each step of our approach.

```{figure} ./images/figure2.png
:align: center

*Figure 2: Kernel source resolution flow for native and Triton kernels, covering the patchability gate, demangling, index lookup, and fallbacks.*
```

### Source Index

To map GPU kernels back to their implementation, TraceLens maintains two source indexes. These indexes act as lookup tables that connect a kernel name from a profiler trace to the file and line where that kernel is defined. The indexes are built lazily, the first time a kernel is resolved. At that point TraceLens automatically discovers installed inference frameworks such as vLLM, SGLang, AITER, and ATOM, and scans their source code to build the indexes. Additional packages that contain GPU kernel implementations are discovered automatically as well. For environments with custom source checkouts, users can explicitly point TraceLens to local framework repositories through the TRACELENS_FRAMEWORK_SOURCE_ROOTS environment variable. Discovery can also be restricted to a specific set of frameworks using TRACELENS_DISCOVER_ONLY.

The indexes cover two major classes of GPU kernels:

- **Native GPU kernels** are written in CUDA or HIP. TraceLens scans framework source directories and records the location of **global** kernel definitions, allowing profiler traces to be linked directly to the corresponding C++ or GPU source code.

- **Triton kernels** are written in Python. TraceLens identifies Triton-decorated functions, including those using @triton.jit, autotuning (@triton.autotune), heuristic (@triton.heuristics<u>)</u>, and Gluon-based (@gluon.jit) decorators, and records the source location of each kernel implementation.

By maintaining separate indexes for native and Triton kernels, TraceLens can provide consistent source mapping across both low-level framework kernels and higher-level Python-based GPU kernels.

Maintaining a static index is challenging because kernel sources continually change across framework versions and custom checkouts. TraceLens therefore builds indexes dynamically and caches them to keep the overhead low. Once an index has been built, subsequent runs can typically reuse the cached version rather than rescanning the source tree. The cache is maintained both in memory during execution and on disk across executions. If source files are added, removed, or modified, TraceLens automatically detects the change and rebuilds only the affected index, leaving the other unchanged.

Index construction is performed infrequently and typically takes only a few seconds. Each lookup only revalidates the cache with a lightweight check of file metadata (modification times and file counts), so its cost scales with the number of source files rather than with the cost of parsing them. This allows TraceLens to handle large profiler traces while still providing interactive source-level navigation from GPU kernels back to their implementations.

### Routing

For each kernel, resolve_kernel_source first decides which path to take based on what the trace recorded. Triton launches carry a kernel_file (the launcher's source path, which PyTorch 2.11 and later record on the launching CPU op). A kernel with a kernel_file, or one explicitly flagged as Triton, takes the Triton path. Every other kernel takes the native path. Each path falls back to the other only when it reaches no verdict at all, as described below.

### Patchability Gate (native path)

On the native path, TraceLens first performs a lightweight patchability check to determine whether a kernel is likely to have an editable implementation. The check relies only on information already present in the profiler trace: the kernel name and the launching operation, and optionally the call stack when the gate is called directly through classify_patchability. No filesystem scans or source lookups are performed by the gate itself.

The gate can identify kernels that are known to be non-editable and classify them accordingly. Otherwise, it returns an indeterminate result and allows normal source resolution to continue. Importantly, the gate never declares a kernel patchable because a kernel name alone cannot guarantee that editable source code exists on disk.

| **Category** | **Recognition** | **Classification** | **Why it is not patchable** |
| ---- | ---- | ---- | ---- |
| Tensile kernels | Kernel names beginning with Cijk\_ | tensile_precompiled | Implemented as precompiled GEMM assembly shipped inside ROCm code objects (.co files). |
| MIOpen kernels | Launching operation contains miopen | miopen_precompiled | Convolution kernels are compiled and distributed as part of the library. |
| Generated Triton kernels | Names matching TorchInductor-generated Triton patterns (for example triton_poi\_\*, triton_red\_\*, triton_mm\_\*) or call stacks containing torchinductor | triton_inductor_generated | Generated into compiler cache directories and recreated automatically during recompilation. |
| Composable Kernel (CK) | Kernel names associated with the ck:: or ck_tile:: namespaces | aiter_ck | Produced through C++ template instantiation rather than a single editable global kernel definition. |

When a kernel is classified as non-patchable, TraceLens reports the result with the method gate_non_patchable. The gate verdict does not skip the source lookup, though. Resolution still runs so that a useful location can be attached whenever it exists. These references provide context but remain non-patchable because editing them does not directly modify the deployed implementation.

### Demangling

A profiler trace does not always report a kernel using the same name that appears in the source code. Depending on the compiler and runtime, a kernel may be represented as a simple function name (for example, paged_attention), a fully qualified C++ signature (for example, vllm::attention::paged_attention_kernel<float, 128>(float*, float const*, float const*, float const*, int)), or a mangled symbol such as \_ZN4vllm9attention22paged_attention_kernelIfLi128EEEvPT_. C++ name mangling encodes namespaces, template parameters, types, and overload information into a linker-friendly representation. As a result, profiler-reported kernel names are often difficult to interpret and cannot be reliably mapped back to source files through a simple text search.

To reliably map kernels back to their implementations, the utility first normalizes these representations into a common form: the bare function name. For example, all the representations of a kernel are reduced to my_kernel before the lookup is performed against the source index. This is done by attempting to demangle C++ symbols using Python's itanium-demangler package (installed with the kernel_source extra). The utility removes namespace, template, and argument-type information, leaving only function names required for source resolution.

### Native Source Resolution

With the bare name in hand, TraceLens looks it up in the native index, which is built from \_\_global\_\_ kernel definitions found in .cu, .cuh, .hip, .h, and .hpp files. When several source files define the same name, TraceLens prefers the file whose path contains the target GPU architecture (i.e., gfx950). TraceLens then opens the top candidate and confirms the name appears in the file, which guards against a stale index, and checks that the path is an editable source.

If the native lookup finds nothing, the kernel is unresolved. When the caller did not say what kind of kernel it was, resolve_kernel_source then makes one more attempt: an exact-name lookup in the Triton index, in case the kernel is a @triton.jit function that the trace never tagged as Triton. Only exact normalized-name matches are accepted, preventing speculative matches to unrelated files.

### Triton Source Resolution

When the trace records a kernel_file, TraceLens parses it (the launcher may report forms such as a.py:12:foo, a.py(12): foo, or a.py#L12) and reduces it to a Python path. On this path, non-patchability comes from a path-based editability check rather than from the name-based gate. If the path points into a compile cache (torchinductor, inductor_cache, or torch_compile_cache) or under /tmp/, the kernel is marked non-patchable with the method gate_non_patchable, and the generated file location is still reported for reference. Otherwise, TraceLens parses the file with the AST to find the matching @triton.jit or @gluon.jit function and reports its definition line. In case the line cannot be pinned, the line from the trace is used instead.

### Usage

To use the TraceLens kernel source mapping, we call resolve_kernel_source with the kernel name from the trace:

```python
from TraceLens.TraceUtils.kernel_source import resolve_kernel_source

result = resolve_kernel_source(
kernel_name,
kernel_file=kernel_file,
op_name=op_name,
)

print(result.source_file, result.line, result.patchable, result.method)
```

The utility requires the kernel_source extra (pip install "tracelens\[kernel_source\]") and can also be run for a single kernel from the command line with TraceLens_resolve_kernel_source.

## Results

To evaluate the kernel source-mapping utility in a realistic setting, we analyzed GPU profiler traces collected from SGLang and vLLM while serving the DeepSeek-V4-Pro model on an AMD Instinct™ MI355X GPU.[^1] The goal was to determine how much of the observed GPU execution could be traced back to editable source code and how much originated from libraries or generated kernels. Across the two traces, the utility successfully classified every kernel it encountered, resolving all 169 unique kernels in SGLang and 79 unique kernels in vLLM with no unresolved kernels. We then measured each kernel's share of total GPU kernel time to understand where execution time was spent, rather than simply counting how many distinct kernels appeared.

In Figure 3, the results show that the difference between the workloads is driven by their execution mix rather than any gap in source resolution. In SGLang, 85% of kernel time maps to native CUDA/HIP sources and is heavily dominated by hand-written kernels. In contrast, vLLM distributes work more broadly across native kernels, Python-based Triton kernels, and library-provided implementations, with a significantly larger share of time spent on components such as Tensile GEMMs and PyTorch ATen. Overall, the study demonstrates that the mapper provides complete coverage of editable kernels, resolving them to specific files and lines, while correctly identifying and classifying non-patchable work originating from libraries and generated GPU code. This enables developers to distinguish optimization opportunities in framework source code from time spent in external runtime components and focus their efforts on the parts of the stack they can directly modify.

```{figure} ./images/figure3.png
:align: center

*Figure 3: Kernel sources in the SGLang and vLLM traces were resolved with 100% accuracy.*
```

## Summary

In this blog, we explored how TraceLens automatically maps profiler-reported GPU kernels back to their source implementations across modern AI serving frameworks and kernel libraries, including vLLM, SGLang, AITER, Triton, rocBLAS, and hipBLASLt. We showed how the kernel source mapping utility resolves mangled symbols and generated kernel names into source files and definition lines, helping developers move directly from performance traces to code-level analysis and optimization.

By automating a traditionally manual and error-prone process, the utility reduces the effort required to investigate performance bottlenecks, accelerates kernel optimization workflows, and enables optimization tools to reason directly about source code rather than profiler identifiers. On DeepSeek-V4-Pro traces, the utility successfully mapped all editable kernels to verified source locations while clearly identifying non-editable kernels and the reasons they could not be patched.

The capability is available as a standalone TraceLens component and has also been integrated with [Hyperloom](https://github.com/AMD-AGI/Hyperloom/tree/main), where it enriches optimization candidates with precise source-code locations and implementation context. Together, these capabilities provide a foundation for more automated GPU performance analysis and optimization workflows.

Looking ahead, we are extending TraceLens with deeper kernel-level analysis, automated optimization guidance, and tighter integration between profiling, source-code navigation, and optimization pipelines. Future blogs will explore how these capabilities can be used to accelerate root-cause analysis, identify optimization opportunities automatically, and streamline performance engineering across rapidly evolving AI workloads and serving frameworks.

## Disclaimers

The information presented in this document is for informational purposes only and may contain technical inaccuracies, omissions, and typographical errors. The information contained herein is subject to change and may be rendered inaccurate for many reasons, including but not limited to product and roadmap changes, component and motherboard version changes, new model and/or product releases, product differences between differing manufacturers, software changes, BIOS flashes, firmware upgrades, or the like. Any computer system has risks of security vulnerabilities that cannot be completely prevented or mitigated. AMD assumes no obligation to update or otherwise correct or revise this information.
However, AMD reserves the right to revise this information and to make changes from time to time to the content hereof without obligation of AMD to notify any person of such revisions or changes.
THIS INFORMATION IS PROVIDED ‘AS IS.” AMD MAKES NO REPRESENTATIONS OR WARRANTIES WITH RESPECT TO THE CONTENTS HEREOF AND ASSUMES NO RESPONSIBILITY FOR ANY INACCURACIES, ERRORS, OR OMISSIONS THAT MAY APPEAR IN THIS INFORMATION. AMD SPECIFICALLY DISCLAIMS ANY IMPLIED WARRANTIES OF NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR ANY PARTICULAR PURPOSE. IN NO EVENT WILL AMD BE LIABLE TO ANY PERSON FOR ANY RELIANCE, DIRECT, INDIRECT, SPECIAL, OR OTHER CONSEQUENTIAL DAMAGES ARISING FROM THE USE OF ANY INFORMATION CONTAINED HEREIN, EVEN IF AMD IS EXPRESSLY ADVISED OF THE POSSIBILITY OF SUCH DAMAGES.
AMD, the AMD Arrow logo, and combinations thereof are trademarks of Advanced Micro Devices, Inc. Other product names used in this publication are for identification purposes only and may be trademarks of their respective companies.
© 2026 Advanced Micro Devices, Inc. All rights reserved

## Endnotes

[^1]: **Experimental setup:** Tests conducted on 11-16-2026 using TraceLens v0.4.0, SGLang 0.5.23, vLLM 0.29.0, and ROCm 10.0. Both workloads served the DeepSeek-V4-Pro model on an AMD Instinct™ MI355X GPU.
