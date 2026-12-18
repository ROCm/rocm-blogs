# Recipe A: GLM-5.3-FP8 colocated DP16 + EP16 on AMD Instinct MI300X (gfx942).
# vLLM v0.28.0 + MoRI 42e895472b08 + ROCm/aiter #4365 and #5563 + vLLM #56073.
# Build from src/recipe_a:  docker build -t glm53-wideep-recipe-a:latest .

ARG BASE_IMAGE=vllm/vllm-openai-rocm:v0.28.0
ARG MORI_REPO=https://github.com/ROCm/mori.git
ARG MORI_REF=42e895472b08

# ---- MoRI wheel at the pinned commit ----------------------------------------
FROM ${BASE_IMAGE} AS mori_build
ARG MORI_REPO
ARG MORI_REF
ENV MORI_GPU_ARCHS=gfx942 BUILD_UMBP=OFF BUILD_UMBP_SPDK=OFF
RUN pip install -U "cmake<4" ninja wheel "setuptools_scm[toml]>=6.2"
RUN git clone --recursive ${MORI_REPO} /tmp/mori \
    && cd /tmp/mori \
    && git checkout ${MORI_REF} \
    && git fetch --tags --force \
    && git submodule update --init --recursive \
    && python3 setup.py bdist_wheel --dist-dir=/app/install \
    && ls -l /app/install/*.whl

# ---- serving image -----------------------------------------------------------
FROM ${BASE_IMAGE}
ARG MORI_REF
ENTRYPOINT []
WORKDIR /app
RUN echo "GLM-5.3-FP8 WideEP v0.28.0+rocm723 | mori ${MORI_REF}" > /app/versions.txt

COPY --from=mori_build /app/install/ /tmp/wheels_m/
RUN pip install --no-deps --force-reinstall /tmp/wheels_m/*.whl \
    && python3 -c "import mori, mori.io, mori.ops; print('mori OK')" \
    && rm -rf /tmp/wheels_m \
    && echo "mori @ ${MORI_REF} installed" >> /app/versions.txt

RUN pip install --no-cache-dir --ignore-installed blinker \
    && pip install --no-cache-dir msgpack quart aiohttp pyzmq \
    && echo "MoRIIO deps installed" >> /app/versions.txt

# vLLM v0.28.0 already carries vLLM #47766 (6-field sparse-MLA metadata key); fail if it does not.
RUN F=$(python3 -c "import importlib.util,os; print(os.path.join(os.path.dirname(importlib.util.find_spec('vllm').origin), 'v1/attention/backends/mla/rocm_aiter_mla_sparse.py'))") \
    && grep -q 'clamped_context_lens.tobytes()' "$F" \
    && grep -q 'seg_lengths.tobytes()' "$F" \
    && echo "PR#47766 confirmed (6-field sparse-MLA key present in v0.28.0)" >> /app/versions.txt

# ROCm/aiter #4365: gate the gfx942 qh64 FP8 MLA decode kernel to page_size 64.
COPY patch_aiter_pr4365_qh64_pagesize.py /tmp/pr4365.py
RUN python3 /tmp/pr4365.py && echo "PR#4365: qh64 page_size guard applied" >> /app/versions.txt && rm -f /tmp/pr4365.py

# ROCm/aiter #5563: fix cold-JIT __half build failures.
COPY patch_aiter_pr5563_half_flags.py /tmp/pr5563.py
RUN python3 /tmp/pr5563.py && echo "PR#5563: __half JIT flag fix applied" >> /app/versions.txt && rm -f /tmp/pr5563.py

# Make the engine handshake timeout configurable (VLLM_HANDSHAKE_TIMEOUT_MINS); two-node startup needs > 5 min.
RUN F=$(python3 -c "import importlib.util,os; print(os.path.join(os.path.dirname(importlib.util.find_spec('vllm').origin), 'v1/engine/core.py'))") \
    && sed -i -E 's/^([[:space:]]*)HANDSHAKE_TIMEOUT_MINS[[:space:]]*=.*/\1HANDSHAKE_TIMEOUT_MINS = int(__import__("os").environ.get("VLLM_HANDSHAKE_TIMEOUT_MINS", "5"))/' "$F" \
    && grep -q 'VLLM_HANDSHAKE_TIMEOUT_MINS' "$F" && python3 -m py_compile "$F" \
    && echo "VLLM_HANDSHAKE_TIMEOUT_MINS configurable" >> /app/versions.txt

# Read the GPU architecture from VLLM_GCN_ARCH instead of querying a device at import time.
RUN F=$(python3 -c "import importlib.util,os; print(os.path.join(os.path.dirname(importlib.util.find_spec('vllm').origin), 'platforms/rocm.py'))") \
    && sed -i 's/logger\.warning_once(/logger.warning(/g' "$F" \
    && sed -i 's#return torch\.cuda\.get_device_properties("cuda")\.gcnArchName#return __import__("os").environ.get("VLLM_GCN_ARCH", "gfx942")#' "$F" \
    && python3 -m py_compile "$F" \
    && echo "rocm.py GCN-arch fix applied" >> /app/versions.txt

ENV AITER_JIT_DIR=/opt/vllm_cache/aiter_jit VLLM_CACHE_ROOT=/opt/vllm_cache/vllm \
    TRITON_CACHE_DIR=/opt/vllm_cache/triton COMGR_CACHE_DIR=/opt/vllm_cache/comgr
RUN rm -rf /opt/vllm_cache/aiter_jit /root/.aiter /root/.mori /tmp/mori_jit_* 2>/dev/null || true; \
    mkdir -p /root/.mori

# vLLM #56073: pass this rank's own routing to MoRI combine(); required for correct cross-node EP.
COPY patch_vllm_pr56073_mori_combine_routing.py /tmp/pD.py
RUN python3 /tmp/pD.py && echo "APPLIED: vllm#56073 (MoRI combine routing)" >> /app/versions.txt && rm -f /tmp/pD.py

RUN python3 -c "import vllm, mori, mori.io, mori.ops; print('import OK: vllm', vllm.__version__, '+ MoRI')" \
    && python3 -c "import importlib.util,os,sys; a=os.path.dirname(importlib.util.find_spec('aiter').origin); s=open(os.path.join(a,'mla.py')).read(); sys.exit(0 if ('get_gfx() == \"gfx942\"' in s and 'page_size == 64' in s) else 1)" \
    && echo "PR#4365 gate verified in aiter/mla.py" >> /app/versions.txt \
    && cat /app/versions.txt
