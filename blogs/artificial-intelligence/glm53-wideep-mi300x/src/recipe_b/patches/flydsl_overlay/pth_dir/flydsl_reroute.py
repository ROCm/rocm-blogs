"""
FlyDSL reroute for the GLM-5.3-FP8 DSA prefill indexer (ROCm/aiter#3913).

Installed via a .pth auto-import line in site-packages so it runs at every Python
startup, independently of the image's baked /usr/lib/python3.12/sitecustomize.py
(the image's runtime fixes stay untouched).

Env-gated reroute of the gfx942 DSA prefill lightning-indexer FP8-MQA-logits branch:
    vllm.v1.attention.ops.triton_fp8_mqa_logits.fp8_mqa_logits_gfx942  (vendored Triton)
        -->  aiter.ops.flydsl.flydsl_fp8_mqa_logits  (ROCm/aiter#3913 FlyDSL kernel,
             present in the bundled amd-aiter 0.1.19)

AITER_FP8_MQA_LOGITS_FLYDSL=1 (with VLLM_ROCM_USE_AITER=1) engages FlyDSL; any other
value leaves the vendored Triton kernel in place.

Reroute point: vLLM re-imports fp8_mqa_logits_gfx942 from the module inside
rocm_fp8_mqa_logits() at call time, so swapping the module attribute reroutes the
executed kernel without editing any installed file. Both kernels take the same
positional arguments (q, k_fp8, kv_scales, weights, cu_starts, cu_ends) and return
[M, N] float32 with -inf outside the prefill window.
"""
import os
import sys

_TARGET_MOD = "vllm.v1.attention.ops.triton_fp8_mqa_logits"
_fired = {"count": 0}


def _log(msg):
    print(f"[flydsl-overlay] {msg}", file=sys.stderr, flush=True)


def _make_flydsl_wrapper(orig):
    def flydsl_fp8_mqa_logits_gfx942(q, k_fp8, kv_scales, weights, cu_starts, cu_ends):
        from aiter.ops.flydsl import flydsl_fp8_mqa_logits
        out = flydsl_fp8_mqa_logits(q, k_fp8, kv_scales, weights, cu_starts, cu_ends)
        if _fired["count"] == 0:
            try:
                _log(
                    "FIRED: flydsl_fp8_mqa_logits executed on gfx942 DSA prefill "
                    f"logits (seq_len={tuple(q.shape)[0]}, "
                    f"seq_len_kv={tuple(k_fp8.shape)[0]}, out={tuple(out.shape)}, "
                    f"dtype={out.dtype}) -- vendored fp8_mqa_logits_gfx942 BYPASSED"
                )
            except Exception:
                _log("FIRED: flydsl_fp8_mqa_logits executed (shape log failed)")
        _fired["count"] += 1
        return out

    flydsl_fp8_mqa_logits_gfx942._flydsl_rerouted = True
    flydsl_fp8_mqa_logits_gfx942._vendored_orig = orig
    return flydsl_fp8_mqa_logits_gfx942


def _apply_flydsl_patch(mod):
    try:
        orig = getattr(mod, "fp8_mqa_logits_gfx942", None)
        if orig is None:
            _log(f"WARNING: {_TARGET_MOD} has no fp8_mqa_logits_gfx942; skip")
            return
        if getattr(orig, "_flydsl_rerouted", False):
            return
        mod.fp8_mqa_logits_gfx942 = _make_flydsl_wrapper(orig)
        _log(
            "REROUTED gfx942 fp8_mqa_logits: vendored Triton fp8_mqa_logits_gfx942 "
            "-> aiter.ops.flydsl.flydsl_fp8_mqa_logits (AITER_FP8_MQA_LOGITS_FLYDSL=1)"
        )
    except Exception as e:
        _log(f"WARNING: flydsl patch failed: {e}")


class _FlydslFinder:
    def find_spec(self, name, path, target=None):
        if name != _TARGET_MOD:
            return None
        for finder in sys.meta_path:
            if finder is self:
                continue
            find = getattr(finder, "find_spec", None)
            if find is None:
                continue
            spec = find(name, path, target)
            if spec is None or spec.loader is None:
                continue
            loader = spec.loader
            orig_exec = loader.exec_module

            def exec_module(module, _orig=orig_exec):
                _orig(module)
                _apply_flydsl_patch(module)

            loader.exec_module = exec_module
            return spec
        return None


def install():
    if os.getenv("AITER_FP8_MQA_LOGITS_FLYDSL", "0") != "1":
        _log("INERT: AITER_FP8_MQA_LOGITS_FLYDSL!=1 -> vendored kernel path (no reroute)")
        return
    # Idempotent: don't double-install.
    for f in sys.meta_path:
        if isinstance(f, _FlydslFinder):
            return
    sys.meta_path.insert(0, _FlydslFinder())
    _log(
        "ARMED (.pth): AITER_FP8_MQA_LOGITS_FLYDSL=1 -> will reroute gfx942 DSA "
        f"prefill logits to FlyDSL on import of {_TARGET_MOD}"
    )
    if _TARGET_MOD in sys.modules:
        _apply_flydsl_patch(sys.modules[_TARGET_MOD])


install()
