# CONTEXT {'gpu_vendor': 'AMD', 'guest_os': 'UBUNTU'}
# NOTE: no `# syntax=` directive on purpose — the daemon's built-in BuildKit
# frontend supports heredocs + COPY --from without pulling docker/dockerfile
# from Docker Hub (avoids the registry-auth 401 on locked-down build hosts).
# =============================================================================
# Recipe B — GLM-5.3-FP8 Disaggregated (WideEP) serving on AMD MI300X (gfx942)
# SINGLE build command — layers the WideEP stack on the single-node base.
#
# One `docker build` produces the full WideEP image. It does NOT rebuild
# PyTorch/vLLM/FlashAttention from source (~2-4 h). Instead it:
#   STAGE sn_base : reproduces the single-node aiter017 recipe INLINE
#                   (FROM vllm/vllm-openai-rocm:v0.25.1 + PR#47766 + aiter
#                    v0.1.17-longctx). This is the "base image" — built here if
#                    not supplied. Its layers are cached, so it is built ONCE and
#                    reused on every subsequent overlay rebuild.
#   STAGE triton  : rebuilds Triton (ROCm/triton@0f380657 + cherry-pick 555d04f
#                    = triton#8991, the AMD M=1 fix the base's stock 3.6.0 lacks).
#   STAGE mori    : builds amd_mori @ 42e895472b08 (the from-scratch recipe pin).
#   STAGE final   : installs those wheels + the WideEP Stage-9 overlay patches.
#
# The single-node base ships the exact expensive pins already (verified:
#   ROCm 7.2.3 · PyTorch 2.11.0+gitd0c8b1f · vLLM 0.25.1), so only Triton, MoRI,
#   the router, and the disagg patches are (re)built here. Total ~40-60 min vs
#   ~2-4 h from scratch.
#
# ── SINGLE BUILD COMMAND ─────────────────────────────────────────────────────
#   All vLLM-side patch scripts and the runtime sitecustomize are inlined via
#   heredocs. The ONLY host file this build needs is the router affinity patch
#   (patches/router_pd_session_affinity.patch), so run the build from this
#   directory (context "."):
#
#   DOCKER_BUILDKIT=1 docker build \
#     -t glm53-wideep-recipe-b:latest \
#     -f Dockerfile .
#
#   The router is built from OFFICIAL vllm-project/router @ v0.1.15 + the bundled
#   PD session-affinity patch (upstream PR vllm-project/router#313) — no personal
#   router fork. See README.md for the run recipe and the SLO results this
#   reproduces.
#
#   (Optional) skip building the base by reusing a prebuilt single-node image:
#     ... --build-arg SN_IMAGE=<your-single-node-aiter019-tag>
#   SN_IMAGE defaults to the internal `sn_base` stage, so with no override the
#   base is built inline; with an override the inline build is skipped entirely.
# =============================================================================

# ---- base / rebase selection ------------------------------------------------
# Recipe B — v0.27.1 WideEP disagg, bundled AITER 0.1.19 KEPT (not rebuilt) +
# Patch A (qh64 fold) + WideEP delta vLLM WideEP delta overlay. What this stage layers:
#   * BASE_IMAGE -> vllm/vllm-openai-rocm:v0.27.1
#   * AITER = the stock image's BUNDLED 0.1.19 (a verify gate asserts
#     amd-aiter == 0.1.19.x). 0.1.19 is where
#     PR#3188 added the gfx942 qh64 kernel, so Patch A's anchor still applies.
#   * PR#47766 (6-field sparse-MLA metadata key) is MERGED upstream in v0.27.1,
#     so the PR#47766 patchers below detect-and-skip (kept as verification gates).
#   * WideEP delta (raviguptaamd/vllm @ glm5.1-dsa-wideEP_on_vllm-v0.27,
#     HEAD 623fdc946 = upstream dedbf6be8b + 10 commits) is OVERLAID onto the
#     installed 0.27.1 site-packages in the final stage (pure-Python, no recompile).
#     Fixes the 32k MoRI-IO KV-transfer regression: net DSA sentinel=0, the mature
#     MoRIIO connector (transfers DSA indexer KV, carries remote_dp_rank_override),
#     MoRI-EP dispatch sizing env knobs, v0.27 compile/ABI/bounds-guard fixes, EP32
#     combine() topk_ids fix. The fork also hardens PR#47766 (renames seg_lengths ->
#     _seg_lengths_nr, sliced to num_reqs); the fork file is the source of truth.
#   * Patch B (force use_persistent=True) is OBSOLETE: v0.27.1 removed the
#     use_persistent gate and always passes work_meta_data (persistent path is
#     unconditional), so gqa64 fp8 is already safe. Replaced with a verify gate.
#   * MoRI @42e8954, Triton rebuild, vllm-router, Patch A (aiter qh64->qh16 fold),
#     scheduler stale-req guard, DSA indexer warmup, handshake-timeout + rocm.py
#     fixes are UNCHANGED (still required).
ARG BASE_IMAGE=vllm/vllm-openai-rocm:v0.27.1
# SN_IMAGE = what the triton/mori/final stages build FROM. Defaults to the
# internal `sn_base` stage (built inline below). Override with a prebuilt
# single-node aiter019 image tag to skip the inline base build.
ARG SN_IMAGE=sn_base

# ---- WideEP vLLM delta pins (overlaid in the final stage) ------------
ARG FORK_REPO="https://github.com/raviguptaamd/vllm.git"
ARG FORK_BRANCH="glm5.1-dsa-wideEP_on_vllm-v0.27"
ARG FORK_HEAD="623fdc946b21aae2201b8bc251813152ab0a6237"

# ---- WideEP-delta pins (match the from-scratch recipe) ----------------------
ARG TRITON_REPO="https://github.com/ROCm/triton.git"
ARG TRITON_BRANCH="0f380657"
ARG TRITON_CHERRYPICK="555d04f"
ARG MORI_REPO="https://github.com/ROCm/mori.git"
ARG MORI_REF="42e895472b08"

# =============================================================================
# STAGE sn_base — single-node base, built INLINE (the "base image").
#   Recipe B: vllm/vllm-openai-rocm:v0.27.1 with its BUNDLED aiter 0.1.19 KEPT
#   (the v0.1.17-longctx rebuild is removed). PR#47766 is upstream in 0.27.1
#   (verify/no-op). Skipped entirely if --build-arg SN_IMAGE=<prebuilt tag>.
# =============================================================================
FROM ${BASE_IMAGE} AS sn_base

# ── PR#47766 — sparse MLA metadata key fix (4->6 fields) ────────────────────
# Heredoc uses <<'PYEOF' with NO space before the delimiter (BuildKit rejects
# the spaced form with "unknown instruction: import").
RUN python3 - <<'PYEOF'
import importlib.util, os, sys
vllm_root = os.path.dirname(os.path.dirname(importlib.util.find_spec('vllm').origin))
f = os.path.join(vllm_root, 'vllm/v1/attention/backends/mla/rocm_aiter_mla_sparse.py')
with open(f) as fh:
    src = fh.read()
if 'clamped_context_lens.tobytes()' in src:
    print('[OK] PR#47766 already applied — skipping'); sys.exit(0)
old = '''        clamped_seq_lens = np.minimum(
            common_attn_metadata.seq_lens_cpu[:num_reqs].numpy(),
            self.topk_tokens,
        )
        metadata_key = (
            num_tokens,
            int(common_attn_metadata.max_query_len),
            self._num_attention_heads,
            clamped_seq_lens.tobytes(),
        )'''
new = '''        clamped_seq_lens = np.minimum(
            common_attn_metadata.seq_lens_cpu[:num_reqs].numpy(),
            self.topk_tokens,
        )
        seg_lengths = np.diff(
            np.asarray(common_attn_metadata.query_start_loc_cpu, dtype=np.int32)
        )
        clamped_context_lens = np.minimum(
            common_attn_metadata.seq_lens_cpu[:num_reqs].numpy() - seg_lengths,
            self.topk_tokens,
        )
        metadata_key = (
            num_tokens,
            int(common_attn_metadata.max_query_len),
            self._num_attention_heads,
            clamped_seq_lens.tobytes(),
            clamped_context_lens.tobytes(),
            seg_lengths.tobytes(),
        )'''
if old not in src:
    print('ERROR: PR#47766 anchor not found — base image file structure changed'); sys.exit(1)
open(f, 'w').write(src.replace(old, new, 1))
print('[OK] PR#47766 applied — 6-field metadata key')
PYEOF
RUN python3 -c "\
import importlib.util, os; \
vr = os.path.dirname(os.path.dirname(importlib.util.find_spec('vllm').origin)); \
s = open(os.path.join(vr,'vllm/v1/attention/backends/mla/rocm_aiter_mla_sparse.py')).read(); \
assert 'clamped_context_lens.tobytes()' in s and 'seg_lengths.tobytes()' in s, 'PR#47766 FAILED'; \
print('[OK] PR#47766 verified')"

# ── AITER = the stock image's BUNDLED 0.1.19 (KEPT — do NOT rebuild) ─────────
# Recipe B keeps the base's bundled amd-aiter 0.1.19. 0.1.19 is where PR#3188 added
# the gfx942 qh64 kernel, so Patch A's qh64->qh16 fold anchor still applies in
# the final stage. Assert the bundled version is 0.1.19 (accept 0.1.19.postN).
RUN python3 - <<'PYEOF'
import importlib.metadata as m, sys
v = m.version('amd-aiter')
print('[aiter] bundled amd-aiter version =', v)
if not (v == '0.1.19' or v.startswith('0.1.19.') or v.startswith('0.1.19')):
    print('ERROR: expected bundled amd-aiter 0.1.19(.postN), got', v, file=sys.stderr)
    sys.exit(1)
print('[OK] bundled amd-aiter 0.1.19 kept (not rebuilt)')
PYEOF

# =============================================================================
# STAGE triton — ROCm triton @ 0f380657 + cherry-pick 555d04f (triton#8991)
#   The base's upstream Triton 3.6.0 lacks the M=1 canonicalizePointers fix
#   (first in v3.7.0). Disagg decode is DP=8/TP=1 => qseqlen=1 => M=1, the exact
#   trigger, so rebuild the from-scratch triton with the fix.
# =============================================================================
FROM ${SN_IMAGE} AS triton_build
ARG TRITON_REPO
ARG TRITON_BRANCH
ARG TRITON_CHERRYPICK
RUN pip install -U "cmake<4" ninja wheel build packaging pybind11 2>&1 | tail -3
RUN git clone ${TRITON_REPO} /tmp/triton
RUN cd /tmp/triton \
    && git checkout ${TRITON_BRANCH} \
    && git config --global user.email "build@local" && git config --global user.name "build" \
    && git cherry-pick ${TRITON_CHERRYPICK} \
    && git log -1 --oneline \
    && if [ ! -f setup.py ]; then cd python; fi \
    && python3 setup.py bdist_wheel --dist-dir=/app/install \
    && ls -l /app/install/*.whl
RUN if [ -d /tmp/triton/python/triton_kernels ]; then \
      cd /tmp/triton/python/triton_kernels && python3 -m build --wheel \
      && cp dist/*.whl /app/install/ 2>/dev/null || true; \
    fi; ls -l /app/install/*.whl

# =============================================================================
# STAGE mori — amd_mori @ 42e895472b08 (the from-scratch recipe pin)
# =============================================================================
FROM ${SN_IMAGE} AS mori_build
ARG MORI_REPO
ARG MORI_REF
ENV MORI_GPU_ARCHS=gfx942 BUILD_UMBP=OFF BUILD_UMBP_SPDK=OFF
RUN pip install -U "cmake<4" ninja wheel "setuptools_scm[toml]>=6.2" 2>&1 | tail -3
RUN git clone --recursive ${MORI_REPO} /tmp/mori
RUN cd /tmp/mori \
    && git checkout ${MORI_REF} \
    && git fetch --tags --force \
    && git submodule update --init --recursive \
    && python3 setup.py bdist_wheel --dist-dir=/app/install \
    && ls -l /app/install/*.whl \
    && case "$(ls /app/install/*.whl)" in \
         *-0.0.0-*|*-0.1.0-*) echo "ERROR: mori scm version unresolved ($(ls /app/install/*.whl))" >&2; exit 1;; \
       esac

# =============================================================================
# STAGE final — base + rebuilt triton + pinned mori + WideEP Stage-9 overlay
# =============================================================================
FROM ${SN_IMAGE} AS final
ENTRYPOINT []
WORKDIR /app
# --- Recipe label (visible via `docker inspect`) ----------------------------
LABEL org.opencontainers.image.title="Recipe B — GLM-5.3-FP8 WideEP PD-disaggregated (MI300X/gfx942)" \
      recipe="Recipe B" \
      recipe.description="WideEP prefill/decode-disaggregated serving; MTP n=3 + FULL_AND_PIECEWISE decode; MoRIIO WRITE; session-affinity router" \
      recipe.model="GLM-5.3-FP8" \
      recipe.router="vllm-project/router@v0.1.15 + PD session-affinity patch (vllm-project/router#313)"
ARG MORI_REF
ARG TRITON_BRANCH
ARG TRITON_CHERRYPICK
RUN mkdir -p /app && echo "GLM-5.3-FP8 WideEP Recipe B — layered on vllm/vllm-openai-rocm:v0.27.1 (triton ${TRITON_BRANCH}+${TRITON_CHERRYPICK}/triton#8991, mori ${MORI_REF}); inherits vLLM0.27.1 / BUNDLED aiter 0.1.19 (not rebuilt); PR#47766 upstream (verified); WideEP delta overlaid; Patch B obsolete (persistent unconditional)" >> /app/versions.txt

# --- install the rebuilt triton (over the base's 3.6.0) + the pinned mori ------
# COPY --from (portable, no BuildKit syntax frontend needed) instead of --mount.
COPY --from=triton_build /app/install/ /tmp/wheels_t/
COPY --from=mori_build /app/install/ /tmp/wheels_m/
RUN pip install --no-deps --force-reinstall /tmp/wheels_t/*.whl \
    && pip install --no-deps --force-reinstall /tmp/wheels_m/*.whl \
    && python3 -c "import triton; print('triton', triton.__version__, '(rebuilt w/ triton#8991)')" \
    && python3 -c "import mori, mori.io, mori.ops; print('mori OK')" \
    && rm -rf /tmp/wheels_t /tmp/wheels_m \
    && echo "REBASE: triton ${TRITON_BRANCH}+${TRITON_CHERRYPICK} (triton#8991) + mori @ ${MORI_REF} installed" >> /app/versions.txt

# --- 0) MoRIIO KV-connector + WideEP proxy runtime deps -----------------------
RUN pip install --no-cache-dir --ignore-installed blinker \
    && pip install --no-cache-dir msgpack quart aiohttp pyzmq \
    && python3 -c "import msgpack, quart, aiohttp, zmq; print('MoRIIO proxy deps OK')" \
    && echo "PATCH: MoRIIO/WideEP runtime deps (msgpack quart aiohttp pyzmq blinker)" >> /app/versions.txt

# --- 0d) WideEP vLLM delta OVERLAY (the 32k MoRI-IO KV-transfer fix) ---
# Overlay the fork's version of the 8 touched pure-Python files onto the
# installed 0.27.1 site-packages (NO C++/CUDA recompile). Done FIRST so the
# PR#47766 verify/no-op below sees the fork file already correct. The fork is the
# SOURCE OF TRUTH for rocm_aiter_mla_sparse.py: it carries the disagg-hardened
# PR#47766 (renamed seg_lengths -> _seg_lengths_nr) AND the net DSA sentinel = 0
# (ef24 set -1, cda3 reverted to 0). Mature MoRIIO connector carries
# remote_dp_rank_override + transfers the DSA indexer KV cache.
ARG FORK_REPO
ARG FORK_BRANCH
ARG FORK_HEAD
RUN set -e && \
    VLLM_ROOT=$(python3 -c "import importlib.util,os;print(os.path.dirname(os.path.dirname(importlib.util.find_spec('vllm').origin)))") && \
    rm -rf /tmp/vllm-fork && \
    git clone --filter=blob:none "${FORK_REPO}" /tmp/vllm-fork && \
    git -C /tmp/vllm-fork checkout "${FORK_BRANCH}" && \
    HEAD_SHA=$(git -C /tmp/vllm-fork rev-parse HEAD) && \
    echo "[wideep-delta] fork HEAD=${HEAD_SHA} (expected ${FORK_HEAD})" && \
    case "${HEAD_SHA}" in "${FORK_HEAD}"*) : ;; *) echo "ERROR: fork HEAD ${HEAD_SHA} != expected ${FORK_HEAD}" >&2; exit 1;; esac && \
    for f in \
      vllm/v1/attention/backends/mla/rocm_aiter_mla_sparse.py \
      vllm/v1/attention/ops/rocm_aiter_mla_sparse.py \
      vllm/v1/attention/backend.py \
      vllm/config/compilation.py \
      vllm/envs.py \
      vllm/distributed/device_communicators/all2all.py \
      vllm/distributed/kv_transfer/kv_connector/v1/moriio/moriio_connector.py \
      vllm/model_executor/layers/fused_moe/prepare_finalize/mori.py ; do \
        test -f "/tmp/vllm-fork/$f" || { echo "ERROR: fork missing $f (branch drift)" >&2; exit 1; }; \
        test -f "${VLLM_ROOT}/$f"  || { echo "ERROR: target missing $f (site-packages layout drift)" >&2; exit 1; }; \
        install -m 644 "/tmp/vllm-fork/$f" "${VLLM_ROOT}/$f" && \
        python3 -m py_compile "${VLLM_ROOT}/$f" && \
        echo "  [wideep-delta] overlaid $f"; \
    done && \
    SPARSE_B="${VLLM_ROOT}/vllm/v1/attention/backends/mla/rocm_aiter_mla_sparse.py" && \
    grep -q 'clamped_context_lens.tobytes()' "$SPARSE_B" || { echo "ERROR: PR#47766 marker missing after overlay" >&2; exit 1; } && \
    grep -Eq '_?seg_lengths(_nr)?\.tobytes\(\)' "$SPARSE_B" || { echo "ERROR: seg-lengths metadata key missing after overlay" >&2; exit 1; } && \
    grep -q 'is_invalid_tok | (~valid_block), 0,' "$SPARSE_B" || { echo "ERROR: DSA invalid-slot sentinel is not 0 after overlay" >&2; exit 1; } && \
    MORIIO="${VLLM_ROOT}/vllm/distributed/kv_transfer/kv_connector/v1/moriio/moriio_connector.py" && \
    grep -q 'remote_dp_rank_override' "$MORIIO" || { echo "ERROR: mature MoRIIO connector missing remote_dp_rank_override" >&2; exit 1; } && \
    python3 -c "import vllm; print('[wideep-delta] vllm', vllm.__version__, 'imports OK after overlay')" && \
    echo "PATCH: WideEP vLLM delta overlaid (fork ${FORK_HEAD}; DSA sentinel=0, mature MoRIIO w/ remote_dp_rank_override, MoRI-EP env sizing, EP32 combine topk fix)" >> /app/versions.txt && \
    rm -rf /tmp/vllm-fork

# --- 1) PR#47766 (idempotent; upstream in 0.27.1 + fork overlay — verify/no-op)
# The fork's rocm_aiter_mla_sparse.py is the source of truth. It hardens PR#47766
# by renaming seg_lengths -> _seg_lengths_nr (sliced to num_reqs), so the literal
# 'seg_lengths.tobytes()' is absent — the verify accepts '_seg_lengths_nr.tobytes()'.
# The patcher itself keys on 'clamped_context_lens.tobytes()' and thus no-ops.
RUN cat > /tmp/patch_pr47766.py <<'PYEOF'
#!/usr/bin/env python3
"""
PR#47766 -- Complete sparse MLA metadata key fix for GLM DSA sparse-MLA.

Root cause: The sparse MLA metadata key was missing clamped_context_lens
and seg_lengths fields. With only 3 fields, the kernel reuses stale cached
metadata across decode steps when ISL > ~10K, causing the model to attend
to wrong KV positions and generate garbage output (repeating the prompt
template instead of answering).

Fix: Add clamped_context_lens.tobytes() and seg_lengths.tobytes() to make
the key unique per decode step at any context length.

Validated: v0.24.0 + this patch -> 10/10 DETERMINISTIC at 2K/8K/20K/96K,
NIAH retrieval score = 1.000.

(Vendored verbatim from the single-node build recipe for the
 WideEP-disagg image build. find_spec() locates vllm WITHOUT importing it, so
 this runs safely at Docker build time with no GPU.)
"""
import importlib.util, os, sys

vllm_root = os.path.dirname(os.path.dirname(importlib.util.find_spec('vllm').origin))
f = os.path.join(vllm_root, 'vllm/v1/attention/backends/mla/rocm_aiter_mla_sparse.py')

with open(f) as fh:
    src = fh.read()

# Check if already applied
if 'clamped_context_lens.tobytes()' in src:
    print('[OK] PR#47766 already fully applied -- skipping')
    sys.exit(0)

old = '''        clamped_seq_lens = np.minimum(
            common_attn_metadata.seq_lens_cpu[:num_reqs].numpy(),
            self.topk_tokens,
        )
        metadata_key = (
            num_tokens,
            int(common_attn_metadata.max_query_len),
            self._num_attention_heads,
            clamped_seq_lens.tobytes(),
        )'''

new = '''        clamped_seq_lens = np.minimum(
            common_attn_metadata.seq_lens_cpu[:num_reqs].numpy(),
            self.topk_tokens,
        )
        seg_lengths = np.diff(
            np.asarray(common_attn_metadata.query_start_loc_cpu, dtype=np.int32)
        )
        clamped_context_lens = np.minimum(
            common_attn_metadata.seq_lens_cpu[:num_reqs].numpy() - seg_lengths,
            self.topk_tokens,
        )
        metadata_key = (
            num_tokens,
            int(common_attn_metadata.max_query_len),
            self._num_attention_heads,
            clamped_seq_lens.tobytes(),
            clamped_context_lens.tobytes(),
            seg_lengths.tobytes(),
        )'''

if old not in src:
    print('ERROR: Pattern not found in rocm_aiter_mla_sparse.py')
    print('       The base image may have a different version of this file.')
    sys.exit(1)

src = src.replace(old, new, 1)

with open(f, 'w') as fh:
    fh.write(src)

print('[OK] PR#47766 applied -- metadata key now has 6 fields')
print(f'     File: {f}')
PYEOF
RUN python3 /tmp/patch_pr47766.py && \
    ROCM_SPARSE=$(python3 -c "import importlib.util,os;print(os.path.join(os.path.dirname(importlib.util.find_spec('vllm').origin),'v1/attention/backends/mla/rocm_aiter_mla_sparse.py'))") && \
    grep -q 'clamped_context_lens.tobytes()' "$ROCM_SPARSE" && grep -Eq '_?seg_lengths(_nr)?\.tobytes\(\)' "$ROCM_SPARSE" && \
    python3 -m py_compile "$ROCM_SPARSE" && \
    echo "PATCH: PR#47766 (6-field sparse-MLA metadata key; disagg-hardened via fork) present" >> /app/versions.txt && \
    rm -f /tmp/patch_pr47766.py

# --- 1b) cold-start fixes: DSA indexer boot-warmup + scheduler stale-req guard -
RUN cat > /tmp/patch_dsa_warmup.py <<'PYEOF'
#!/usr/bin/env python3
"""Force-compile the GLM DSA sparse-attention indexer Triton kernels at BOOT.

PROBLEM (root cause of the "first big prompt stalls the whole DP group" hang):
  The DSA indexer's Triton kernels are seq-length specialized:
    - v1/attention/ops/triton_fp8_mqa_logits.py flips `matrix_instr_nonkdim`
      at seq_len<=1024 and launches with grid=[(seq_len,)] (seq_len is a
      specialized kernel arg) -> a >1024-row prefill needs a *different* JIT
      specialization than a <=1024-row one.
  But the boot-time warmup never drives the indexer:
    - profile_run() calls _dummy_run(is_profile=True) with force_attention=False
      and cudagraph mode NONE -> attn_metadata stays None -> sparse_attn_indexer
      takes the `sparse_attn_indexer_fake` path (see the "careful! this will be
      None in dummy run" comment in layers/sparse_attn_indexer.py). The real
      kernels are never compiled.
    - _warmup_and_capture() only sets force_attention=True when the cudagraph
      runtime mode is FULL; the DSA indexer builder reports UNIFORM_BATCH, so on
      this ROCm/DP build the mixed prefill-decode graphs are PIECEWISE and
      force_attention stays False. Even when attention IS forced, capture uses
      uniform-decode / small mixed batches -- never a large prefill at
      max_num_batched_tokens -- so the >1024 specialization is still absent.
  Effect: the first >=8k prompt JIT-compiles the indexer kernel mid-inference on
  whichever DP rank happens to receive it. That rank falls out of the DP lockstep
  gloo all_reduce (coordinate_batch_across_dp) while it compiles -> the whole DP
  group collapses. It is also a general cold-cache robustness hole.

FIX (surgical, reuses vLLM's OWN metadata construction -- no hand-synthesized
tensors, so zero risk of a bad-input crash at boot):
  1. gpu_model_runner.py: add a `_maybe_warmup_dsa_indexer()` method. It is a
     strict NO-OP unless one of the runner's attention backends is (a subclass
     of) DeepseekV32IndexerBackend. When present, it runs
     `_dummy_run(..., force_attention=True, cudagraph_runtime_mode=NONE)` at TWO
     prefill-size regimes -- a small one (<=1024 rows) and a large one
     (max_num_batched_tokens, >1024) -- so BOTH Triton specializations compile.
     `force_attention=True` makes _dummy_run build a real
     DeepseekV32IndexerMetadata via the normal _build_attention_metadata path
     (num_prefills>0 because the default dummy batch is multi-token requests and
     the indexer decode_threshold is 1), which drives the real
     `sparse_attn_indexer` prefill kernels. The whole thing is wrapped in
     try/except that only WARNs -- a warmup failure must never crash boot.
  2. gpu_worker.py: call it from compile_or_warm_up_model, right after the
     existing warmup loop and before kernel_warmup(). At that point the KV cache
     is already allocated (initialize_from_config runs before
     compile_or_warm_up_model), which the forced-attention indexer path needs.

Idempotent + anchor-based (matches the other apply_glm_* patchers):
  * Each hunk self-detects if already applied (marker string present) -> no-op.
  * Missing anchor -> WARN and skip that hunk (safe across vllm revisions; the
    rebase may already warm the indexer natively or have refactored the site).
  * Anchor found but the file does not contain the applied marker and the
    replace produces no change -> hard error (would silently keep the bug).
  * py_compile at the end; hard error if the patched file won't compile.

Usage: apply_glm_dsa_indexer_warmup_fix.py <vllm_install_dir>
"""
import os
import sys

RUNNER_REL = "v1/worker/gpu_model_runner.py"
WORKER_REL = "v1/worker/gpu_worker.py"

MARKER = "glm-dsa-indexer-warmup"

# --- Hunk A: new method inserted immediately before `def capture_model` -------
# Anchor: the (unique) capture_model definition head in gpu_model_runner.py.
RUNNER_ANCHOR = "    def capture_model(self) -> int:\n"

RUNNER_METHOD = '''    def _maybe_warmup_dsa_indexer(self) -> None:
        """Force-compile the DSA sparse-attention indexer Triton kernels at boot.

        NO-OP unless this model actually has a DeepseekV32IndexerBackend (GLM
        DSA / DeepSeek V3.2). The indexer kernels are seq-length specialized
        (triton_fp8_mqa_logits flips matrix_instr_nonkdim at seq_len<=1024 and
        launches grid=[(seq_len,)]), and the normal profile/warmup passes never
        drive the indexer (attn_metadata is None -> the *_fake path). Without this
        the first large prompt JIT-compiles mid-inference and, under DP lockstep,
        stalls the whole group. We warm BOTH regimes: a small (<=1024) and a large
        (max_num_batched_tokens, >1024) prefill batch, using force_attention=True
        so _dummy_run builds a real indexer metadata via the standard path.
        """
        # {marker}
        try:
            from vllm.v1.attention.backends.mla.indexer import (
                DeepseekV32IndexerBackend,
            )
        except Exception:  # noqa: BLE001 -- backend module absent -> not a DSA build
            return

        has_indexer = False
        try:
            for attn_group in self._attn_group_iterator():
                backend = getattr(attn_group, "backend", None)
                if backend is not None and isinstance(backend, type) and issubclass(
                    backend, DeepseekV32IndexerBackend
                ):
                    has_indexer = True
                    break
        except Exception:  # noqa: BLE001 -- iterator shape changed -> stay a no-op
            return
        if not has_indexer:
            return

        # Two prefill-size regimes so both Triton specializations compile.
        # Small must be <=1024 rows; large must exceed 1024 (use the real max).
        max_tokens = int(self.max_num_tokens)
        small = min(512, max_tokens)
        sizes = []
        for s in (small, max_tokens):
            if s > 0 and s not in sizes:
                sizes.append(s)

        logger.info(
            "Warming up DSA indexer kernels at prefill sizes %s "
            "to avoid mid-inference JIT.",
            sizes,
        )
        for size in sizes:
            try:
                self._dummy_run(
                    size,
                    cudagraph_runtime_mode=CUDAGraphMode.NONE,
                    force_attention=True,
                    skip_eplb=True,
                    remove_lora=False,
                )
            except Exception as e:  # noqa: BLE001 -- warmup must NEVER crash boot
                logger.warning(
                    "DSA indexer warmup at size %d failed (%s); the kernel may "
                    "JIT-compile on first use instead.",
                    size,
                    e,
                )
        self._sync_device()

'''.replace("{marker}", MARKER)

# --- Hunk B: call site in gpu_worker.compile_or_warm_up_model -----------------
WORKER_ANCHOR = (
    "        self.model_runner.maybe_remove_all_loras("
    "self.model_runner.lora_config)\n"
    "\n"
    "        # Warmup and tune the kernels used during model execution before\n"
    "        # cuda graph capture.\n"
    "        kernel_warmup(self)\n"
)

WORKER_REPLACEMENT = (
    "        self.model_runner.maybe_remove_all_loras("
    "self.model_runner.lora_config)\n"
    "\n"
    "        # " + MARKER + ": force-compile the DSA sparse-attention indexer\n"
    "        # Triton kernels now (KV cache is allocated), so a large prompt\n"
    "        # never JIT-compiles them mid-inference and stalls DP lockstep.\n"
    "        # No-op unless this model has a DeepseekV32IndexerBackend.\n"
    "        if hasattr(self.model_runner, \"_maybe_warmup_dsa_indexer\"):\n"
    "            self.model_runner._maybe_warmup_dsa_indexer()\n"
    "\n"
    "        # Warmup and tune the kernels used during model execution before\n"
    "        # cuda graph capture.\n"
    "        kernel_warmup(self)\n"
)


def _patch_file(path, tag, anchor, apply_fn, already_marker):
    """Return 0 on success/no-op, 1 on hard error."""
    if not os.path.isfile(path):
        print(f"[{tag}] {path} not found -- skipping (layout differs).")
        return 0
    src = open(path).read()
    if already_marker in src:
        print(f"[{tag}] already applied ({already_marker} present) in {path} -- no-op.")
        return 0
    if anchor not in src:
        print(
            f"[{tag}] WARN: anchor not found in {path} -- skipping "
            "(assuming native warmup / refactor)."
        )
        return 0
    new_src = apply_fn(src)
    if new_src == src:
        print(
            f"[{tag}] ERROR: anchor found but patch produced no change in {path}.",
            file=sys.stderr,
        )
        return 1
    try:
        open(path, "w").write(new_src)
    except OSError as e:
        print(f"[{tag}] ERROR: failed to write patched {path}: {e}", file=sys.stderr)
        return 1
    if already_marker not in open(path).read():
        print(
            f"[{tag}] ERROR: post-write verification failed in {path}.",
            file=sys.stderr,
        )
        return 1
    print(f"[{tag}] patched {path} -- 1 hunk.")
    return 0


def main() -> int:
    if len(sys.argv) != 2:
        print(f"usage: {sys.argv[0]} <vllm_install_dir>", file=sys.stderr)
        return 2
    vllm_dir = sys.argv[1]

    runner_path = os.path.join(vllm_dir, RUNNER_REL)
    worker_path = os.path.join(vllm_dir, WORKER_REL)

    rc = 0

    # Hunk A: insert the method before capture_model.
    rc |= _patch_file(
        runner_path,
        "glm-dsa-warmup",
        RUNNER_ANCHOR,
        lambda s: s.replace(RUNNER_ANCHOR, RUNNER_METHOD + RUNNER_ANCHOR, 1),
        MARKER,
    )

    # Hunk B: call it from compile_or_warm_up_model.
    rc |= _patch_file(
        worker_path,
        "glm-dsa-warmup",
        WORKER_ANCHOR,
        lambda s: s.replace(WORKER_ANCHOR, WORKER_REPLACEMENT, 1),
        MARKER,
    )

    if rc:
        return 1

    # py-compile sanity for whichever files exist.
    try:
        import py_compile

        for p in (runner_path, worker_path):
            if os.path.isfile(p):
                py_compile.compile(p, doraise=True)
        print("[glm-dsa-warmup] py_compile OK")
    except Exception as e:  # noqa: BLE001
        print(
            f"[glm-dsa-warmup] ERROR: patched file fails to compile: {e}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
PYEOF
RUN VLLM_DIR=$(python3 -c "import importlib.util,os;print(os.path.dirname(importlib.util.find_spec('vllm').origin))") && \
    python3 /tmp/patch_dsa_warmup.py "$VLLM_DIR" \
      && echo "PATCH: GLM DSA indexer boot-warmup" >> /app/versions.txt \
      || echo "WARN: DSA indexer warmup patch did not apply" >> /app/versions.txt; \
    rm -f /tmp/patch_dsa_warmup.py
RUN cat > /tmp/patch_sched_guard.py <<'PYEOF'
#!/usr/bin/env python3
"""Harden vLLM scheduler against stale KV-transfer-finished req_ids.

PROBLEM: v1/core/sched/scheduler.py::_update_from_kv_xfer_finished asserts
`req_id in self.requests` for every finished_recving / finished_sending id the
KV connector reports. On a disagg (MoRIIO) deployment a transfer can complete
(or be reported) AFTER the scheduler already dropped/aborted the request
(e.g. a cold-start indexer JIT stall trips the 60s deferred-write timeout ->
the request aborts -> a late finished_sending id arrives). The bare assert then
kills the whole prefill EngineCore -> the router evicts the prefill -> 503.

FIX: replace the two `assert req_id in self.requests` with a skip-and-warn so a
stale/unknown id can never crash the engine core. Idempotent, anchor-based,
self-skipping. Usage: patch_glm_sched_kv_xfer_stale_guard.py [<vllm_dir>]
"""
import os, sys

if len(sys.argv) > 1:
    VLLM = sys.argv[1]
else:
    import importlib.util
    VLLM = os.path.dirname(importlib.util.find_spec("vllm").origin)

f = os.path.join(VLLM, "v1/core/sched/scheduler.py")
if not os.path.isfile(f):
    print(f"[glm-sched-guard] {f} not found -- skipping"); sys.exit(0)

s = open(f).read()
if "KV recv finished for unknown" in s or "KV send finished for unknown" in s:
    print("[glm-sched-guard] already patched -- no-op"); sys.exit(0)

recv_old = '''            logger.debug("Finished recving KV transfer for request %s", req_id)
            assert req_id in self.requests'''
recv_new = '''            logger.debug("Finished recving KV transfer for request %s", req_id)
            if req_id not in self.requests:
                logger.warning(
                    "KV recv finished for unknown/stale req %s; skipping", req_id
                )
                continue'''

send_old = '''            logger.debug("Finished sending KV transfer for request %s", req_id)
            assert req_id in self.requests'''
send_new = '''            logger.debug("Finished sending KV transfer for request %s", req_id)
            if req_id not in self.requests:
                logger.warning(
                    "KV send finished for unknown/stale req %s; skipping", req_id
                )
                continue'''

n = 0
for old, new in ((recv_old, recv_new), (send_old, send_new)):
    if old in s:
        s = s.replace(old, new, 1); n += 1
    else:
        print(f"[glm-sched-guard] WARN: anchor not found:\n{old[:80]}...", file=sys.stderr)

if n == 0:
    print("[glm-sched-guard] ERROR: no anchors matched (scheduler refactored)", file=sys.stderr)
    sys.exit(1)

open(f, "w").write(s)
import py_compile
py_compile.compile(f, doraise=True)
print(f"[glm-sched-guard] patched {n}/2 KV-xfer-finished asserts -> skip stale req_ids")
PYEOF
RUN python3 /tmp/patch_sched_guard.py \
      && echo "PATCH: scheduler KV-xfer stale-req guard" >> /app/versions.txt \
      || echo "WARN: scheduler stale-req guard did not apply" >> /app/versions.txt; \
    rm -f /tmp/patch_sched_guard.py

# --- 1c) cold-JIT multi-decode (2P2D+) bring-up: honor VLLM_HANDSHAKE_TIMEOUT_MINS
RUN VLLM_CORE=$(python3 -c "import importlib.util,os;print(os.path.join(os.path.dirname(importlib.util.find_spec('vllm').origin),'v1/engine/core.py'))") && \
    sed -i -E 's/^([[:space:]]*)HANDSHAKE_TIMEOUT_MINS[[:space:]]*=.*/\1HANDSHAKE_TIMEOUT_MINS = int(__import__("os").environ.get("VLLM_HANDSHAKE_TIMEOUT_MINS", "5"))/' "$VLLM_CORE" \
      && grep -q 'VLLM_HANDSHAKE_TIMEOUT_MINS' "$VLLM_CORE" && python3 -m py_compile "$VLLM_CORE" \
      && echo "PATCH: VLLM_HANDSHAKE_TIMEOUT_MINS env-configurable" >> /app/versions.txt \
      || echo "WARN: handshake-timeout patch did not apply" >> /app/versions.txt

# --- 2) vllm-router (WideEP disagg proxy) + PD session-affinity patch ----------
# Base: OFFICIAL vllm-project/router @ v0.1.15 (no personal forks).
# Patch: patches/router_pd_session_affinity.patch — per-DP-rank prefill selection,
#   X-Session-ID forwarding, and bounded-load prefill affinity. This is the exact
#   router used for the Recipe B results. Upstream PR: vllm-project/router#313.
ARG WITH_ROUTER=1
ARG ROUTER_REPO=https://github.com/vllm-project/router.git
ARG ROUTER_REF=v0.1.15
ARG RUST_TOOLCHAIN=1.88.0
COPY patches/router_pd_session_affinity.patch /tmp/router_pd_session_affinity.patch
RUN if [ "${WITH_ROUTER}" != "1" ]; then \
      echo "WITH_ROUTER=0: skipping vllm-router" | tee -a /app/versions.txt; \
    else set -e && \
      ( for F in /etc/apt/sources.list /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources; do \
          [ -f "$F" ] && sed -i -e 's|http://archive.ubuntu.com/ubuntu|https://iad-ad-1.clouds.archive.ubuntu.com/ubuntu|g' \
                                -e 's|http://security.ubuntu.com/ubuntu|https://security.ubuntu.com/ubuntu|g' "$F"; \
        done 2>/dev/null || true; \
        apt-get update -y || true; \
        apt-get install -y --no-install-recommends libssl-dev pkg-config || true; \
        rm -rf /var/lib/apt/lists/* ) && \
      export PATH="/root/.cargo/bin:${PATH}" && \
      if ! command -v cargo >/dev/null 2>&1; then \
        curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain "${RUST_TOOLCHAIN}"; \
      fi && \
      rm -rf /tmp/vllm-router-src && \
      git clone --filter=blob:none "${ROUTER_REPO}" /tmp/vllm-router-src && \
      cd /tmp/vllm-router-src && git checkout "${ROUTER_REF}" && \
      git apply --verbose /tmp/router_pd_session_affinity.patch && \
      echo "APPLIED: router PD session-affinity patch (vllm-project/router#313 + #243)" >> /app/versions.txt && \
      cargo build --release && \
      install -m 755 target/release/vllm-router /usr/local/bin/vllm-router && \
      vllm-router --help 2>&1 | grep -q moriio && \
      echo "VLLM_ROUTER_REF=${ROUTER_REF}+pd-session-affinity@$(git -C /tmp/vllm-router-src rev-parse HEAD)" >> /app/versions.txt && \
      rm -rf /tmp/vllm-router-src; \
    fi

# --- 2b) AgentX benchmark harness + aiperf (SLO reproduction)
# Bundle the UPSTREAM ROCm/MAD AgentX suite (pinned) at /opt/MAD + apply the MoRIIO
# router readiness patch, and pre-stage the pinned SemiAnalysis aiperf fork so the
# suite runs out-of-the-box via `benchmark_agentic_suite.sh` (real inferencex_preset).
ARG MAD_REPO="https://github.com/ROCm/MAD.git"
ARG MAD_REF="826f0872860dd4c17f2def08e98934ec07548235"
ARG INFERENCEX_REPO="https://github.com/SemiAnalysisAI/InferenceX.git"
ARG INFERENCEX_REF="ef8a17ecf0c3679dc12020eddab3c1a36d285b58"
COPY patches/agentx_readiness_moriio.patch /tmp/agentx_readiness_moriio.patch
RUN set -e && \
    git clone --filter=blob:none "${MAD_REPO}" /tmp/mad && \
    git -C /tmp/mad checkout "${MAD_REF}" && \
    git -C /tmp/mad apply --verbose /tmp/agentx_readiness_moriio.patch && \
    mkdir -p /opt/MAD && cp -a /tmp/mad/scripts /opt/MAD/scripts && \
    rm -rf /tmp/mad /tmp/agentx_readiness_moriio.patch && \
    test -f /opt/MAD/scripts/common/benchmark_agentic_suite.sh && \
    grep -q "chat/completions probe 200" /opt/MAD/scripts/common/agentic_lib.sh && \
    echo "APPLIED: AgentX harness ROCm/MAD@${MAD_REF} + MoRIIO /v1/models readiness patch -> /opt/MAD" >> /app/versions.txt
RUN set -e && \
    pip install --no-cache-dir uv 2>&1 | tail -2 && \
    git clone --filter=blob:none "${INFERENCEX_REPO}" /opt/InferenceX && \
    git -C /opt/InferenceX checkout "${INFERENCEX_REF}" && \
    git -C /opt/InferenceX submodule update --init --recursive utils/aiperf && \
    echo "APPLIED: SemiAnalysis InferenceX@${INFERENCEX_REF} pre-staged at /opt/InferenceX (aiperf fork)" >> /app/versions.txt
RUN uv venv --python "$(command -v python3)" /opt/aiperf-venv 2>&1 | tail -2 && \
    ( uv pip install --python /opt/aiperf-venv/bin/python \
        -r /opt/InferenceX/utils/agentic-benchmark/requirements.txt \
        -e /opt/InferenceX/utils/aiperf \
        "datasets>=4.7.0" "huggingface_hub>=0.25.0" urllib3 requests 2>&1 | tail -6 && \
      /opt/aiperf-venv/bin/aiperf --version && \
      echo "APPLIED: aiperf fork baked at /opt/aiperf-venv ($(/opt/aiperf-venv/bin/aiperf --version 2>&1 | head -1))" >> /app/versions.txt ) \
    || echo "WARN: aiperf venv prebuild failed; suite will uv-install at runtime from /opt/InferenceX" >> /app/versions.txt

# --- 3) rocm.py GCN-arch circular-import boot fix (best-effort) ---------------
RUN ROCM_PY=$(python3 -c "import importlib.util,os;print(os.path.join(os.path.dirname(importlib.util.find_spec('vllm').origin),'platforms/rocm.py'))") && \
    test -f "$ROCM_PY" && \
    sed -i 's/logger\.warning_once(/logger.warning(/g' "$ROCM_PY" && \
    sed -i 's#return torch\.cuda\.get_device_properties("cuda")\.gcnArchName#return __import__("os").environ.get("VLLM_GCN_ARCH", "gfx942")#' "$ROCM_PY" && \
    python3 -m py_compile "$ROCM_PY" && \
    echo "PATCH: rocm.py GCN-arch circular-import fix (best-effort)" >> /app/versions.txt

# --- 4) PATCH A — aiter MLA dispatch: fold gfx942 gqa64 fp8 decode qh64 -> qh16
RUN cat > /tmp/patch_aiter_qh64.py <<'PYEOF'
#!/usr/bin/env python3
"""Force GLM gqa64 fp8 decode off the broken native-qh64 asm-MLA kernel on gfx942.

ROOT CAUSE: aiter's native qh64 fp8 persistent MLA decode kernel (added in PR #3188),
  hsa/gfx942/mla/mla_a8w8_qh64_qseqlen1_gqaratio64_v3_ps.co, GPU memory-access-faults
  on gfx942 at the first disagg forward (confirmed on aiter e03fa6040+#3188, ac90d5c89,
  origin/main tip, and v0.1.18). In aiter/mla.py the persistent dispatch selects it via
  the "Natively support" branch for:
      get_gfx() in ("gfx942","gfx950") and nhead==64 and fp8/fp8 and max_seqlen_q==1
  Immediately below is the working fallback:
      elif nhead in range(32,128+1,16) and persistent_mode:  # fold gqa64 -> qh16
  which uses mla_a8w8_qh16_qseqlen1_gqaratio16_ps (the pre-#3188 path that ran 1P1D
  disagg fine on aiter 0.1.13.post1, job 204438).

FIX: narrow the native-qh64 clause from ("gfx942","gfx950") to ("gfx950",) so gfx942
  gqa64 fp8 qseqlen1 falls through to the qh16 fold. gfx950 behavior is unchanged.
  Trade-off: qh16 fold reintroduces the split-K run-to-run nondeterminism (+/-1 needle),
  but it RUNS (no GPU fault) -- required to get any disagg forward through.

Idempotent + anchor-based + self-locating (find_spec, GPU-free).

Usage: patch_aiter_mla_qh64_fold.py [<aiter_pkg_dir>]
"""
import os
import sys

if len(sys.argv) > 1:
    AITER = sys.argv[1]
else:
    import importlib.util
    spec = importlib.util.find_spec("aiter")
    AITER = os.path.dirname(spec.origin)

f = os.path.join(AITER, "mla.py")
if not os.path.isfile(f):
    print(f"[qh64-fold] {f} not found -- skipping (aiter layout differs).")
    sys.exit(0)

src = open(f).read()

if "GLM qh16-fold" in src:
    print("[qh64-fold] already patched -- no-op.")
    sys.exit(0)

OLD = (
    "            or (\n"
    "                get_gfx() in (\"gfx942\", \"gfx950\")\n"
    "                and nhead == 64\n"
    "                and q.dtype == dtypes.fp8\n"
    "                and kv_buffer.dtype == dtypes.fp8\n"
    "                and max_seqlen_q == 1\n"
    "            )"
)
NEW = (
    "            or (\n"
    "                get_gfx() == \"gfx950\"  # GLM qh16-fold: gfx942 native qh64 .co faults -> fold to qh16\n"
    "                and nhead == 64\n"
    "                and q.dtype == dtypes.fp8\n"
    "                and kv_buffer.dtype == dtypes.fp8\n"
    "                and max_seqlen_q == 1\n"
    "            )"
)

if OLD not in src:
    print("[qh64-fold] ERROR: gqa64 native-support anchor not found in aiter/mla.py "
          "(aiter version drift). Aborting.", file=sys.stderr)
    sys.exit(1)

src = src.replace(OLD, NEW, 1)
open(f, "w").write(src)

chk = open(f).read()
if "GLM qh16-fold" not in chk:
    print("[qh64-fold] ERROR: post-write verification failed.", file=sys.stderr)
    sys.exit(1)

import py_compile
try:
    py_compile.compile(f, doraise=True)
except Exception as e:  # noqa: BLE001
    print(f"[qh64-fold] ERROR: patched file fails to compile: {e}", file=sys.stderr)
    sys.exit(1)

print(f"[qh64-fold] patched {f}: gfx942 gqa64 fp8 decode now folds to qh16 (avoids broken native qh64 .co)")
PYEOF
RUN python3 /tmp/patch_aiter_qh64.py && \
    echo "PATCH A: aiter gfx942 gqa64 fp8 decode folds to qh16 (avoids #3188 qh64 page_size=1 OOB)" >> /app/versions.txt && \
    rm -f /tmp/patch_aiter_qh64.py

# --- 5) PATCH B obsolete on v0.27.1 — verify persistent path is unconditional -
# v0.25.1 needed Patch B to force use_persistent=True (gqa64 fp8 has NO
# non-persistent kernel: asm_mla.cu:949). v0.27.1 removed the use_persistent
# gate and always passes work_meta_data, so persistent is unconditional. Instead
# of patching, FAIL the build if a gate reappears that could pass None for a
# chunked-prefill continuation (which would crash gqa64 fp8).
RUN ROCM_SPARSE=$(python3 -c "import importlib.util,os;print(os.path.join(os.path.dirname(importlib.util.find_spec('vllm').origin),'v1/attention/backends/mla/rocm_aiter_mla_sparse.py'))") && \
    python3 - "$ROCM_SPARSE" <<'PYEOF'
import sys
s = open(sys.argv[1]).read()
if 'use_persistent = not is_chunked_continuation' in s or 'if use_persistent else None' in s:
    sys.exit('ERROR: use_persistent gate present on v0.27.1 — gqa64 fp8 could take the '
             'non-persistent path and crash (asm_mla.cu:949). Re-add Patch B.')
assert 'work_meta_data=self._mla_work_meta_data' in s, \
    'persistent work_meta_data not passed unconditionally — gqa64 fp8 unsafe'
print('[OK] v0.27.1 sparse-MLA persistent path unconditional (gqa64 fp8 safe; Patch B obsolete)')
PYEOF
RUN echo "VERIFY: sparse-MLA persistent unconditional on v0.27.1 (Patch B obsolete)" >> /app/versions.txt

# --- 6) cache locations + JIT scrub so kernels recompile against patched dispatch
ENV AITER_JIT_DIR=/opt/vllm_cache/aiter_jit \
    VLLM_CACHE_ROOT=/opt/vllm_cache/vllm \
    TRITON_CACHE_DIR=/opt/vllm_cache/triton \
    COMGR_CACHE_DIR=/opt/vllm_cache/comgr
RUN rm -rf /opt/vllm_cache/aiter_jit /root/.aiter /root/.mori /tmp/mori_jit_* /tmp/vllm_cache*/aiter_jit 2>/dev/null || true; \
    mkdir -p /root/.mori && echo "JIT_SCRUBBED" >> /app/versions.txt
# --- 7) BAKE the runtime sitecustomize into the image (no -v mount needed) -----
# Python auto-imports sitecustomize at every interpreter startup, so writing it
# to a directory on sys.path (the stdlib dir) has the SAME effect as the former
# runtime `-v .../recipe_b_fix.py:/usr/lib/python3.12/sitecustomize.py`
# mount. It carries the Q/K/V_SCALE_CONSTANT envs, fold_local_rank/pod_index,
# the ReqMeta fields, the PR#54301 READ-mode async KV-load fix, and the MTP
# block-offset clamp (the Recipe B enabler). Placed BEFORE the sanity import
# below so `import vllm` exercises the baked sitecustomize and FAILS the build if
# it errors.
RUN cat > /usr/lib/python3.12/sitecustomize.py <<'PYEOF'
"""
Startup fix for GLM-5.3-FP8 on Recipe B image.

Bugs fixed:
  1. vllm.envs missing Q/K/V_SCALE_CONSTANT
  2. moriio_common missing fold_local_rank / pod_index
  3. MoRIIO READ-mode scheduler req_id_to_index KeyError -- fixed by routing the
     READ remote KV load through vLLM's async path (WAITING_FOR_REMOTE_KVS) in
     the connector (get_num_new_matched_tokens->load_kv_async=True +
     get_finished->done_recving), NOT by wrapping Scheduler.update_from_output

All prints go to stderr to avoid contaminating compiler stdout.
"""
import os
import sys

# --- Issue-2 fix (stdout isolation) ------------------------------------------
# This file is baked as the SYSTEM-WIDE sitecustomize, so Python auto-imports it
# on EVERY `python3` startup in the container -- including the short-lived
# subprocesses AITER spawns to probe compiler / GPU-arch capabilities and whose
# STDOUT it captures to assemble `--offload-arch=` flags. The startup fixers
# below import the MoRIIO connector, and vLLM emits INFO logs ("MoRIIO is
# available") to STDOUT as a side effect of that import. Those lines corrupted
# AITER's captured arch list (`clang++: unsupported HIP gpu architecture: INFO`)
# and wedged cold start in a non-converging retry loop. Point sys.stdout at
# sys.stderr for the whole duration of the fixers so nothing imported here can
# write to real stdout; real stdout is restored (below) before the process
# continues. vLLM's logging binds to the stream at import time and thus stays on
# stderr for the process lifetime, which is the desired behavior.
_glm_saved_stdout = sys.stdout
sys.stdout = sys.stderr


def _fix_envs():
    try:
        import vllm.envs as _envs_mod
        ev = _envs_mod.environment_variables
        if "Q_SCALE_CONSTANT" not in ev:
            ev["Q_SCALE_CONSTANT"] = lambda: int(os.getenv("Q_SCALE_CONSTANT", "200"))
            ev["K_SCALE_CONSTANT"] = lambda: int(os.getenv("K_SCALE_CONSTANT", "200"))
            ev["V_SCALE_CONSTANT"] = lambda: int(os.getenv("V_SCALE_CONSTANT", "100"))
            print("[recipe-b-fix] patched Q/K/V_SCALE_CONSTANT", file=sys.stderr, flush=True)
    except Exception as e:
        print(f"[recipe-b-fix] WARNING: envs patch failed: {e}", file=sys.stderr, flush=True)


def _fix_moriio_common():
    try:
        import vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_common as _mc
        if not hasattr(_mc, "fold_local_rank"):
            def fold_local_rank(global_rank, dp_local):
                return global_rank % dp_local if dp_local > 0 else global_rank
            def pod_index(global_rank, dp_local):
                return global_rank // dp_local if dp_local > 0 else 0
            _mc.fold_local_rank = fold_local_rank
            _mc.pod_index = pod_index
            print("[recipe-b-fix] patched fold_local_rank + pod_index", file=sys.stderr, flush=True)
    except Exception as e:
        print(f"[recipe-b-fix] WARNING: moriio_common patch failed: {e}", file=sys.stderr, flush=True)


def _overlay_moriio_connector_prfile():
    """Overlay the image's OWN moriio_connector.py with EXACTLY the two PR #54301
    READ-branch hunks (HUNK-PATCH route) so the RUNNING vLLM loads the committed
    fix -- NOT the _fix_moriio_read_async runtime monkeypatch (disabled below).

    Route rationale (HUNK-PATCH, not full PR-HEAD overlay): the image ships vLLM
    0.27.1 whose moriio_connector.py differs from the PR base by ~122 lines
    ELSEWHERE (methods/fields absent in 0.27.1). A full PR-HEAD file overlay
    would risk import breakage. The two READ branches the fix touches are
    byte-identical to the PR base, so applying ONLY the two hunks onto the
    image's own file is safe and equivalent. The staged overlay file ==
    image-base + `git diff HEAD~1 HEAD` (the two hunks) and is compile-verified.

    Must run BEFORE vLLM imports the connector (sitecustomize => yes).

    Provenance: logs sha256 of (loaded file, staged patched ref, PR-HEAD file)
    and asserts both fix hunks are present and the old discarded
    `_pop_done_transfers()` call is gone.
    """
    import hashlib
    import re as _re
    import shutil

    INSTALLED = (
        "/usr/local/lib/python3.12/dist-packages/vllm/distributed/"
        "kv_transfer/kv_connector/v1/moriio/moriio_connector.py"
    )
    STAGED = (
        "/opt/staged/prfile_overlay/"
        "moriio_connector.PR54301.v027.py"
    )
    PR_HEAD = (
        "/opt/pr-head/vllm/distributed/kv_transfer/"
        "kv_connector/v1/moriio/moriio_connector.py"
    )
    EXPECTED_BASE_SHA = (
        "90938a8763211f066064872ef9c4563ba9878fc018ff60abb647da9fbaf85a51"
    )
    PATCHED_SHA = (
        "facd273a60ed7730ad3a97776e651b5fa372cf74125633e3a26d0f20f29b3181"
    )

    def _sha(p):
        try:
            with open(p, "rb") as f:
                return hashlib.sha256(f.read()).hexdigest()
        except Exception as e:
            return f"<err:{e}>"

    def _log(m):
        print(f"[recipe-b-fix][prfile-overlay] {m}", file=sys.stderr, flush=True)

    try:
        if not os.path.exists(INSTALLED):
            _log(f"WARNING: installed connector not found at {INSTALLED}; skip")
            return
        before = _sha(INSTALLED)
        staged = _sha(STAGED)
        prhead = _sha(PR_HEAD)

        if before == PATCHED_SHA:
            _log("already overlaid (installed sha == PATCHED_SHA); idempotent skip")
        elif staged != PATCHED_SHA:
            _log(
                f"WARNING: staged ref sha {staged} != expected PATCHED_SHA "
                f"{PATCHED_SHA}; REFUSING overlay (won't risk a bad file)"
            )
            return
        elif before == EXPECTED_BASE_SHA:
            tmp = INSTALLED + ".prfiletmp"
            shutil.copyfile(STAGED, tmp)
            os.replace(tmp, INSTALLED)
            _log(
                f"overlaid image base -> PR#54301 patched file "
                f"({before[:12]} -> {PATCHED_SHA[:12]})"
            )
        else:
            _log(
                f"WARNING: installed base sha {before} matches NEITHER "
                f"EXPECTED_BASE_SHA nor PATCHED_SHA. Image changed? "
                f"REFUSING overlay to avoid import breakage."
            )
            return

        after = _sha(INSTALLED)
        try:
            with open(INSTALLED, "r") as f:
                txt = f.read()
        except Exception as e:
            txt = ""
            _log(f"WARNING: could not re-read installed file: {e}")
        h1 = (
            "num_external_tokens = len(token_ids) - 1 - num_computed_tokens" in txt
            and "if num_external_tokens > 0:" in txt
        )
        h2 = "done_recving = self._pop_done_transfers()" in txt
        bare_gone = _re.search(
            r"^\s+self\._pop_done_transfers\(\)\s*$", txt, _re.M
        ) is None
        ok = (after == PATCHED_SHA) and h1 and h2 and bare_gone
        _log("=========== PR#54301 FILE PROVENANCE ===========")
        _log(f"installed path : {INSTALLED}")
        _log(f"sha BEFORE     : {before}")
        _log(f"sha AFTER      : {after}")
        _log(f"sha PATCHED exp: {PATCHED_SHA}  match={after == PATCHED_SHA}")
        _log(f"sha image-base : {EXPECTED_BASE_SHA}")
        _log(f"sha staged ref : {staged}")
        _log(f"sha PR-HEAD file (hunks derived from this): {prhead}")
        _log(f"HUNK1 present (get_num_new_matched_tokens READ async): {h1}")
        _log(f"HUNK2 present (get_finished done_recving=pop): {h2}")
        _log(f"old discarded bare _pop_done_transfers() gone: {bare_gone}")
        _log(
            f"PROVENANCE {'PASS' if ok else 'FAIL'}: running vLLM loads the "
            f"PR#54301 committed hunks (hunk-patch route); "
            f"_fix_moriio_read_async monkeypatch is DISABLED"
        )
        _log("================================================")
    except Exception as e:
        _log(f"WARNING: overlay failed: {e}")


def _fix_moriio_read_async():
    """Runtime twin of the connector-side READ-mode async KV-load fix (PR #54301).

    This is the runtime mirror of the source change in
    vllm/distributed/kv_transfer/kv_connector/v1/moriio/moriio_connector.py.

    THE FIX (connector behaviour, NOT a scheduler patch):
    MoRIIO PD-disagg decode requests carry the router compound request_id
    (___prefill_addr_...___decode_addr_..._<uuid>). Previously READ mode returned
    load_kv_async=False from get_num_new_matched_tokens, so the scheduler put the
    decode request straight into num_scheduled_tokens (RUNNING). For a step where
    the worker produced no output row for it, that compound req_id was absent from
    model_runner_output.req_id_to_index and the scheduler's unconditional index
    lookup in update_from_output raised KeyError -> EngineDeadError (observed on
    the first MoRIIO 1P1D inference request).

    We route the READ-mode remote KV load through vLLM's ASYNC path instead:
      1) MoRIIOConnectorScheduler.get_num_new_matched_tokens: READ returns
         (n, load_kv_async=True) when n>0, so the scheduler holds the request in
         WAITING_FOR_REMOTE_KVS -- OUT of num_scheduled_tokens -- until the load
         is reported done. It is therefore NEVER scheduled-but-unindexed.
      2) MoRIIOConnectorWorker.get_finished: READ consumer surfaces the
         transfer_ids whose RDMA reads have landed (from _pop_done_transfers,
         previously discarded) as finished_recving, so the scheduler promotes
         the request and schedules its forward. Mirrors WRITE-mode's consumer.

    We do NOT wrap Scheduler.update_from_output and do NOT touch scheduler.py.
    Both class methods are patched together (atomic): if either can't be patched
    we skip both, so the connector is never left half-async (which would hang the
    decode request forever in WAITING_FOR_REMOTE_KVS).
    """
    try:
        import functools

        from vllm.distributed.kv_transfer.kv_connector.v1.moriio import (
            moriio_connector as _mc,
        )
        from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_common import (
            MoRIIOMode,
        )

        Sched = getattr(_mc, "MoRIIOConnectorScheduler", None)
        Worker = getattr(_mc, "MoRIIOConnectorWorker", None)
        if Sched is None or Worker is None:
            print(
                "[recipe-b-fix] WARNING: moriio async-read patch skipped: "
                f"MoRIIOConnectorScheduler={Sched!r} MoRIIOConnectorWorker={Worker!r}",
                file=sys.stderr, flush=True,
            )
            return
        if not hasattr(Worker, "_pop_done_transfers"):
            print(
                "[recipe-b-fix] WARNING: moriio async-read patch skipped: "
                "MoRIIOConnectorWorker._pop_done_transfers missing (cannot "
                "signal done_recving; refusing to route READ async and hang)",
                file=sys.stderr, flush=True,
            )
            return

        already = getattr(
            Sched.get_num_new_matched_tokens, "_moriio_async_read", False
        ) and getattr(Worker.get_finished, "_moriio_async_read", False)
        if already:
            return  # idempotent

        # --- (1) scheduler side: READ -> async KV load --------------------------
        _orig_gnmt = Sched.get_num_new_matched_tokens
        _gnmt_marker = {"n": 0}

        @functools.wraps(_orig_gnmt)
        def _gnmt(self, request, num_computed_tokens):
            if not getattr(self, "is_producer", False) and (
                getattr(self, "mode", None) == MoRIIOMode.READ
            ):
                token_ids = request.prompt_token_ids or []
                n = len(token_ids) - 1 - num_computed_tokens
                if n > 0:
                    if _gnmt_marker["n"] < 8:
                        print(
                            "[recipe-b-fix][moriio-async-read] FIRED: READ decode "
                            f"req {getattr(request, 'request_id', '?')!s:.60} -> "
                            f"async KV load (load_kv_async=True, n_external={n})",
                            file=sys.stderr, flush=True,
                        )
                        _gnmt_marker["n"] += 1
                    return n, True
                # Nothing to load remotely: keep sync (scheduler asserts n>0 for
                # async loads).
                return n, False
            return _orig_gnmt(self, request, num_computed_tokens)

        _gnmt._moriio_async_read = True

        # --- (2) worker side: READ consumer reports done_recving ----------------
        _orig_gf = Worker.get_finished
        _gf_marker = {"n": 0}

        @functools.wraps(_orig_gf)
        def _gf(self):
            if getattr(self, "mode", None) == MoRIIOMode.READ and not getattr(
                self, "is_producer", False
            ):
                # Reimplement the READ-consumer branch of get_finished directly
                # (producer / WRITE branches don't apply to a READ consumer):
                # _pop_done_transfers() sends the release notify to prefill AND
                # cleans internal state (as before); we additionally MAP its
                # completed transfer_ids to request_ids and report them as
                # done_recving so the scheduler promotes the request out of
                # WAITING_FOR_REMOTE_KVS.
                done_xfer = self._pop_done_transfers()
                t2r = getattr(self, "transfer_id_to_request_id", {})
                done_recving = {t2r[x] for x in done_xfer if x in t2r}
                if done_recving and _gf_marker["n"] < 8:
                    print(
                        "[recipe-b-fix][moriio-async-read] FIRED: READ get_finished "
                        f"reporting {len(done_recving)} done_recving (async "
                        f"promote out of WAITING_FOR_REMOTE_KVS): {done_recving}",
                        file=sys.stderr, flush=True,
                    )
                    _gf_marker["n"] += 1
                return set(), done_recving
            return _orig_gf(self)

        _gf._moriio_async_read = True

        Sched.get_num_new_matched_tokens = _gnmt
        Worker.get_finished = _gf
        print(
            "[recipe-b-fix] patched MoRIIO READ-mode async KV load "
            "(get_num_new_matched_tokens->load_kv_async=True + "
            "get_finished->done_recving; NO scheduler.update_from_output wrap)",
            file=sys.stderr, flush=True,
        )
    except Exception as e:
        print(
            f"[recipe-b-fix] WARNING: moriio async-read patch failed: {e}",
            file=sys.stderr, flush=True,
        )


_fix_envs()
_fix_moriio_common()
# --- PR #54301 MoRIIO READ-mode async KV-load fix (runtime monkeypatch) ------
# Canonical, self-contained runtime fix: applies the PR #54301 READ-branch
# behaviour (get_num_new_matched_tokens READ -> load_kv_async=True; get_finished
# READ -> done_recving = _pop_done_transfers()) at runtime, with no external
# staged-file dependency. Validated on 1P1D READ mode (job 283523), and the
# committed PR file itself was separately validated via a hunk-patch overlay
# (job 357807).
_fix_moriio_read_async()
# NOTE: _overlay_moriio_connector_prfile() (the one-off PR-file provenance test
# used by job 357807) is intentionally NOT called; it depended on a scratch dir.


def _fix_reqmeta_multi_pod_hosts():
    """Add missing multi_pod_hosts and remote_dp_size_local fields to ReqMeta dataclass.

    moriio_connector.py accesses meta.multi_pod_hosts and meta.remote_dp_size_local
    but ReqMeta in moriio_common.py doesn't define these fields → AttributeError
    at first KV transfer (disagg path only).
    """
    try:
        import vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_common as _mc
        from dataclasses import fields as dc_fields
        field_names = {f.name for f in dc_fields(_mc.ReqMeta)}
        if "multi_pod_hosts" in field_names:
            return  # already patched

        # Patch: add missing optional fields with safe defaults
        _mc.ReqMeta.multi_pod_hosts = None       # list[str] | None
        _mc.ReqMeta.remote_dp_size_local = 0  # int | None; 0 means "unknown, use remote_dp_size"
        print("[recipe-b-fix] patched ReqMeta with multi_pod_hosts + remote_dp_size_local", file=sys.stderr, flush=True)
    except Exception as e:
        print(f"[recipe-b-fix] WARNING: ReqMeta patch failed: {e}", file=sys.stderr, flush=True)


_fix_reqmeta_multi_pod_hosts()


def _fix_moriio_mtp_spec_drop():
    """MTP + WideEP PD-disagg KV-transfer handling — REFACTORED (PR #55053 review).

    Replaces the earlier BLANKET clamp of moriio_layout.compute_block_transfer_offsets
    (which silently truncated ANY longer-local list at the geometry level) with the
    reviewer-requested behaviour, ported to the installed WideEP-fork connector:

      1. offset/geometry fn (moriio_layout.compute_block_transfer_offsets):
         left UNWRAPPED so it RAISES loudly on longer-local (a genuine READ-bug
         guard). The installed image file already contains the raise; we verify
         it by source inspection and log provenance. The old clamp wrapper is
         NOT installed anymore.
      2. WRITE producer SAVE path: at the point local_block_ids are recorded
         into connector metadata (MoRIIOConnectorMetadata.add_new_req with
         write_mode=True — i.e. the producer final-chunk saves in
         MoRIIOConnectorScheduler.build_connector_meta at lines ~841/864), drop
         the trailing num_speculative_tokens lookahead block ids so only the
         non-spec prompt KV is saved/recorded. Logs "dropped N trailing
         speculative lookahead block(s)" when it fires.
      3. WRITE transfer site (MoRIIOConnectorWorker._compute_block_transfer_offsets,
         shared by the READ reader and the WRITE writer via MoRIIOWriter):
         defensive belt-and-suspenders gated to WRITE — if local is longer than
         remote, assert surplus == num_speculative_tokens (else raise loud), then
         clamp local[:len(remote)]. With (2) trimming at save this normally never
         fires (local == remote at the writer).

    num_speculative_tokens is sourced from vllm_config.speculative_config in the
    scheduler/worker __init__ (0 when spec off). READ is unaffected.
    """
    try:
        import functools
        import inspect as _inspect
        from vllm.distributed.kv_transfer.kv_connector.v1.moriio import (
            moriio_connector as _mc,
        )
        from vllm.distributed.kv_transfer.kv_connector.v1.moriio import (
            moriio_common as _mcom,
        )
        from vllm.distributed.kv_transfer.kv_connector.v1.moriio import (
            moriio_layout as _ly,
        )
        from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_common import (
            MoRIIOMode,
        )

        # Static spec-token count (identical across all engine/worker procs);
        # captured from vllm_config in whichever __init__ runs first.
        _spec = {"n": 0}

        def _num_spec_from_cfg(vllm_config):
            try:
                sc = getattr(vllm_config, "speculative_config", None)
                if sc is not None and getattr(sc, "num_speculative_tokens", None):
                    return int(sc.num_speculative_tokens)
            except Exception:
                pass
            return 0

        Sched = getattr(_mc, "MoRIIOConnectorScheduler", None)
        Worker = getattr(_mc, "MoRIIOConnectorWorker", None)
        Meta = getattr(_mcom, "MoRIIOConnectorMetadata", None)
        if Sched is None or Worker is None or Meta is None:
            print(
                "[recipe-b-fix][mtp-drop] WARNING: skip — classes missing "
                f"(Sched={Sched!r} Worker={Worker!r} Meta={Meta!r})",
                file=sys.stderr, flush=True,
            )
            return

        # --- (1) provenance: confirm layout fn RAISES loud (no blanket clamp) ----
        try:
            _src = _inspect.getsource(_ly.compute_block_transfer_offsets)
            _raises = "raise ValueError(" in _src and "longer than remote_block_ids" in _src
            _clamps = "local_block_ids[: len(remote_block_ids)]" in _src
            _wrapped_flag = getattr(
                _ly.compute_block_transfer_offsets, "_glm_mtp_wrapped", False
            )
            print(
                "[recipe-b-fix][mtp-drop] LAYOUT PROVENANCE: "
                f"compute_block_transfer_offsets raises_on_longer_local={_raises} "
                f"blanket_clamps={_clamps} old_wrapper_installed={_wrapped_flag} "
                f"(expect raises=True clamps=False wrapper=False)",
                file=sys.stderr, flush=True,
            )
        except Exception as _e:
            print(
                f"[recipe-b-fix][mtp-drop] WARNING: layout provenance check failed: {_e}",
                file=sys.stderr, flush=True,
            )

        # --- capture num_speculative_tokens from scheduler/worker __init__ -------
        if not getattr(Sched.__init__, "_glm_spec_wrapped", False):
            _o_si = Sched.__init__

            @functools.wraps(_o_si)
            def _sched_init(self, vllm_config, engine_id, *a, **k):
                _o_si(self, vllm_config, engine_id, *a, **k)
                n = _num_spec_from_cfg(vllm_config)
                self.num_speculative_tokens = n
                _spec["n"] = n
                print(
                    f"[recipe-b-fix][mtp-drop] scheduler num_speculative_tokens={n}",
                    file=sys.stderr, flush=True,
                )

            _sched_init._glm_spec_wrapped = True
            Sched.__init__ = _sched_init

        if not getattr(Worker.__init__, "_glm_spec_wrapped", False):
            _o_wi = Worker.__init__

            @functools.wraps(_o_wi)
            def _worker_init(self, vllm_config, *a, **k):
                _o_wi(self, vllm_config, *a, **k)
                n = _num_spec_from_cfg(vllm_config)
                self.num_speculative_tokens = n
                _spec["n"] = n
                print(
                    f"[recipe-b-fix][mtp-drop] worker num_speculative_tokens={n}",
                    file=sys.stderr, flush=True,
                )

            _worker_init._glm_spec_wrapped = True
            Worker.__init__ = _worker_init

        # --- (2) WRITE producer save: drop trailing spec-lookahead blocks --------
        # add_new_req(write_mode=True) is called ONLY at the producer final-chunk
        # save sites in build_connector_meta, so trimming here == trimming at the
        # save site. READ recv saves use write_mode=False and are untouched.
        if not getattr(Meta.add_new_req, "_glm_spec_wrapped", False):
            _o_add = Meta.add_new_req
            _drop = {"n": 0}

            @functools.wraps(_o_add)
            def _add_new_req(
                self, request_id, local_block_ids, kv_transfer_params, write_mode=False
            ):
                n = _spec["n"]
                if (
                    write_mode
                    and n > 0
                    and local_block_ids is not None
                    and len(local_block_ids) > n
                ):
                    trimmed = list(local_block_ids)[:-n]
                    if _drop["n"] < 8:
                        print(
                            f"[recipe-b-fix][mtp-drop] MoRIIO WRITE producer: dropped {n} "
                            "trailing speculative lookahead block(s) from request "
                            f"{str(request_id)[:60]} save "
                            f"({len(local_block_ids)} -> {len(trimmed)} blocks)",
                            file=sys.stderr, flush=True,
                        )
                        _drop["n"] += 1
                    local_block_ids = trimmed
                return _o_add(self, request_id, local_block_ids, kv_transfer_params, write_mode)

            _add_new_req._glm_spec_wrapped = True
            Meta.add_new_req = _add_new_req

        # --- (3) WRITE transfer site: defensive exact-diff assert + clamp --------
        if not getattr(
            Worker._compute_block_transfer_offsets, "_glm_spec_wrapped", False
        ):
            _o_cbt = Worker._compute_block_transfer_offsets
            _clamp = {"n": 0}

            @functools.wraps(_o_cbt)
            def _cbt(self, layer_name, local_block_ids, remote_block_ids, *a, **k):
                if (
                    getattr(self, "mode", None) == MoRIIOMode.WRITE
                    and local_block_ids is not None
                    and remote_block_ids is not None
                    and len(local_block_ids) > len(remote_block_ids)
                ):
                    surplus = len(local_block_ids) - len(remote_block_ids)
                    n = getattr(self, "num_speculative_tokens", 0) or _spec["n"]
                    if surplus != n:
                        raise ValueError(
                            "MoRIIO WRITE local_block_ids longer than remote_block_ids "
                            f"by {surplus}, expected exactly num_speculative_tokens={n} "
                            f"(local {len(local_block_ids)} vs remote "
                            f"{len(remote_block_ids)})"
                        )
                    if _clamp["n"] < 8:
                        print(
                            "[recipe-b-fix][mtp-drop] WRITE transfer defensive clamp "
                            f"{len(local_block_ids)}->{len(remote_block_ids)} "
                            f"(surplus {surplus} == num_spec {n})",
                            file=sys.stderr, flush=True,
                        )
                        _clamp["n"] += 1
                    local_block_ids = list(local_block_ids)[: len(remote_block_ids)]
                return _o_cbt(self, layer_name, local_block_ids, remote_block_ids, *a, **k)

            _cbt._glm_spec_wrapped = True
            Worker._compute_block_transfer_offsets = _cbt

        print(
            "[recipe-b-fix] patched MoRIIO MTP spec-lookahead DROP (refactored PR#55053 "
            "behavior: WRITE-save drop-by-num_spec + WRITE-gated exact-diff "
            "assert/clamp; layout raises loud; READ unaffected)",
            file=sys.stderr, flush=True,
        )
    except Exception as e:
        print(
            f"[recipe-b-fix] WARNING: moriio MTP spec-drop patch failed: {e}",
            file=sys.stderr, flush=True,
        )


_fix_moriio_mtp_spec_drop()

# --- Issue-2 fix (stdout isolation): restore real stdout ---------------------
# All startup fixers (and their MoRIIO/vLLM imports) are done; hand real stdout
# back so the actual process -- and, crucially, any stdout AITER captures from
# this interpreter -- is clean.
sys.stdout = _glm_saved_stdout
PYEOF
RUN python3 -c "import sys; assert __import__('os').path.isfile('/usr/lib/python3.12/sitecustomize.py'); print('[OK] baked sitecustomize present')"

# GPU-less build node: import vllm + mori (both proven importable without a GPU);
# aiter is intentionally NOT imported here (it JIT-builds + shells to rocminfo).
# The `import vllm` below also auto-runs the baked sitecustomize (Python startup),
# so a broken sitecustomize FAILS the build here.
RUN python3 -c "import vllm, mori, mori.io, mori.ops; print('import OK: vllm', vllm.__version__, '+ MoRI (aiter@runtime)')"
RUN cat /app/versions.txt 2>/dev/null | tail -40 || true

# Runtime (set by the launcher):
#   VLLM_ROCM_USE_AITER=1  VLLM_GCN_ARCH=gfx942  VLLM_HANDSHAKE_TIMEOUT_MINS=30
#   Disagg: prefill DP=8 TP=1 + decode DP=8 TP=1 (EP8 per role; EP16 for 2P2D)
#   KV connector: MoRIIO (mori.io)   Router: vllm-router (DP-rank round-robin)
#   Serve containers must use --network host.
# =============================================================================

# =============================================================================
# FlyDSL fast-prefill reroute (ROCm/aiter#3913) — DEFAULT-ON in this productized drop,
# env-gated. Reroutes the gfx942 DSA prefill fp8-MQA-logits kernel from the shipped
# vendored Triton `fp8_mqa_logits_gfx942` to the bundled aiter `flydsl_fp8_mqa_logits`
# (already physically present in amd-aiter 0.1.19). Rides a separate .pth auto-import;
# the baked recipe-b-fix sitecustomize is NOT touched (both coexist).
#
# Output differs from the Triton kernel by at most 4 ULP (different MFMA reduction order and an
# e4m3 FN->FNUZ recast); the -inf window mask is exact.
#
# DEFAULT-ON: AITER_FP8_MQA_LOGITS_FLYDSL=1 (below). To revert to the shipped vendored
# kernel: set AITER_FP8_MQA_LOGITS_FLYDSL=0 at run time (the overlay goes INERT) OR omit
# the two COPY lines below. NOTE: confirm the dist-packages dir below is the one that
# contains vllm/ in this image.
# =============================================================================
COPY patches/flydsl_overlay/pth_dir/flydsl_reroute.py /opt/flydsl_overlay/pth_dir/flydsl_reroute.py
COPY patches/flydsl_overlay/zzz_flydsl_reroute.pth    /usr/local/lib/python3.12/dist-packages/zzz_flydsl_reroute.pth
ENV AITER_FP8_MQA_LOGITS_FLYDSL=1
