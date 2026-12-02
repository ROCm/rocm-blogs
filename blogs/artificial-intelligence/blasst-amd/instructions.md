# ROCm Blog Authoring Instructions

## Project

This blog describes our experience porting BLASST to AMD Instinct
MI355X GPUs.

The article should explain:

1. What BLASST is and why sparse attention is useful.
2. How we implemented BLASST on AMD GPUs.
3. Problems encountered while porting and optimizing the implementation.
4. How those problems were diagnosed.
5. The optimizations/fixes that resolved them.
6. Kernel-level and end-to-end performance results.
7. Accuracy/sparsity tradeoffs and practical lessons.

The intended audience is technical readers of ROCm Blogs, including
GPU developers, ML systems developers, and performance engineers.

final article: README.md   
article organization notes: working/blog_matrix.xlsx
writing notes: working/WRITING_CONTEXT.md

---

## Sources of truth

Technical claims must come from one of:

- working notes
- published BLASST material
- cited external sources
- information explicitly supplied by the authors

Do not invent benchmark numbers, hardware behavior, architectural
explanations, or causes of performance changes.

When evidence is missing, insert a TODO rather than guessing.

Example:

TODO: Verify whether this speedup is primarily due to reduced HBM
traffic or reduced matrix computation.

---

## Measurements vs. interpretation

Clearly distinguish measured behavior from our interpretation.

Good:

"Kernel latency decreased by 9% after the layout change. Profiling
suggests that the improvement comes from..."

Bad:

"The layout change improves performance because..."

unless that causal relationship has been established.

---

## Performance claims

For important performance results, preserve enough information to
identify the experiment:

- GPU
- model
- sequence length
- attention configuration
- sparsity
- baseline
- optimized implementation
- software/framework version where relevant

Do not compare results produced under materially different
configurations without explicitly stating the difference.

---

## Article style

Write concise technical prose suitable for ROCm Blogs.

Prefer:

Problem -> observation -> investigation -> solution -> result

over a chronological diary of development.

Explain GPU behavior concretely where useful.

Avoid marketing language and unsupported superlatives.

Do not unnecessarily remove technical detail that has already been
reviewed by an author.

Preserve existing technical content unless specifically asked to
rewrite or remove it.

---

## Figures

Figures intended for publication belong in the article's data
directory.

---

## Working material

Material working/ is research and authoring material, not necessarily publication-ready.
Use this material as evidence for README.md but do not copy working notes verbatim unless instructed.
Keep raw latency numbers out of the article as much as possible. Use relative numbers instead.

---

## Collaboration

Do not substantially rewrite sections explicitly marked as owned by
another contributor unless asked to do so.

Preserve TODO and OWNER markers.

When merging material written by different contributors, normalize
style and terminology without changing technical meaning.

---

## Current platform

Primary target:

AMD Instinct MI350X and MI355X

Software components may include:

- ROCm
- Triton
- AITER
- ATOM
- Gluon
- other explicitly identified components

Do not assume that an optimization or architectural observation
generalizes to NVIDIA GPUs or to other AMD GPU generations unless
there is evidence supporting that claim.

---

## Primary objective

Help the authors produce a technically accurate ROCm Blog article.

Optimize for:

correctness > reproducibility > clarity > brevity

When uncertain, preserve the source material and flag the uncertainty
rather than silently resolving it.