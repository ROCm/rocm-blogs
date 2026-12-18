#!/usr/bin/env python3
"""PATCH D: pass this rank's own routing to mori's combine(), not dispatch()'s returned ids.

vLLM's MoriPrepareAndFinalize.finalize() hands mori_op.combine() the topk_ids argument it
receives. The modular FusedMoE kernel rebinds that argument to the ids RETURNED by dispatch()
before calling finalize(), so combine() gets a recv-slot-layout tensor with
num_dispatchers*max_tokens rows instead of this rank's [num_tokens, topk] routing.

mori's combine kernel has ALWAYS wanted this rank's own routing: EpCombineAll keys
tokenIndices by this rank's token id, the same key as interNodeDispSendMap, so a recv-slot
tensor makes the cross-node predicate answer from an unrelated token's routing. False
negatives drop the remote partial, false positives fold in a foreign slot -- ROCm/mori#475
measured ~0.5-2% of tokens wrong per rank at 256+ tokens/rank, with errors up to ~500x.
Single node is unaffected: nNodes==1 makes the predicate degenerate, which is why DP8/EP8
was clean and only cross-node DP16/EP16 was corrupted.

MoRI added a row-count guard in ROCm/mori#546, so newer MoRI raises
    combine() indices has N rows but this rank dispatched M tokens
instead of silently returning wrong aggregates. Older MoRI accepted the bad tensor without
complaint, which is why this went unnoticed here.

This is vllm-project/vllm#56073 (merged upstream, not included in v0.28.0). Applied here
against v0.28.0. Correct on both old and new MoRI: the kernel always expected this
argument, older versions just did not validate it.

Idempotent, anchor-based, hard-fails rather than guessing.
"""
import os
import sys

if len(sys.argv) > 1:
    VLLM = sys.argv[1]
else:
    import importlib.util
    spec = importlib.util.find_spec("vllm")
    if spec is None or spec.origin is None:
        print("[patch-D] ERROR: cannot locate vllm", file=sys.stderr)
        sys.exit(1)
    VLLM = os.path.dirname(spec.origin)

f = os.path.join(VLLM, "model_executor", "layers", "fused_moe",
                 "prepare_finalize", "mori.py")
if not os.path.isfile(f):
    print(f"[patch-D] ERROR: {f} not found", file=sys.stderr)
    sys.exit(1)

src = open(f).read()

MARKER = "_dispatch_topk_ids"
if MARKER in src:
    print("[patch-D] already applied (no-op).")
    sys.exit(0)

# --- 1. declare the stash in __init__ -------------------------------------------------
INIT_ANCHOR = "        self.use_fp8_dispatch = use_fp8_dispatch\n"
INIT_NEW = INIT_ANCHOR + "        self._dispatch_topk_ids: torch.Tensor | None = None\n"

# --- 2. stash the pre-dispatch routing in prepare() -----------------------------------
# Anchor on the dispatch call itself rather than the quant block: v0.27.1 has two
# quant_func(a1, ...) sites and only one dispatch.
PREP_ANCHOR = "        (\n            dispatch_a1,\n"
PREP_NEW = (
    "        # mori's combine() reduces over this rank's own [num_tokens, topk] routing.\n"
    "        # The modular kernel rebinds topk_ids to the dispatched ids returned below\n"
    "        # before it calls finalize(), so hold a reference to the pre-dispatch tensor\n"
    "        # (ROCm/mori#475, vllm-project/vllm#56073).\n"
    "        self._dispatch_topk_ids = topk_ids\n"
    "\n"
) + PREP_ANCHOR

# --- 3. use the stash in finalize() ---------------------------------------------------
FIN_ANCHOR = (
    "        result = self.mori_op.combine(\n"
    "            fused_expert_output,\n"
    "            None,\n"
    "            topk_ids,\n"
    "        )[0]\n"
)
FIN_NEW = (
    "        assert self._dispatch_topk_ids is not None, (\n"
    "            \"finalize() called before prepare(); mori combine() needs the \"\n"
    "            \"routing tensor that dispatch() was given\"\n"
    "        )\n"
    "        result = self.mori_op.combine(\n"
    "            fused_expert_output,\n"
    "            None,\n"
    "            self._dispatch_topk_ids,\n"
    "        )[0]\n"
)

for name, anchor in (("__init__ stash", INIT_ANCHOR),
                     ("prepare() dispatch", PREP_ANCHOR),
                     ("finalize() combine", FIN_ANCHOR)):
    if src.count(anchor) != 1:
        print(f"[patch-D] ERROR: anchor '{name}' found {src.count(anchor)} times, "
              f"expected exactly 1; {f} has drifted. Refusing to guess.", file=sys.stderr)
        sys.exit(1)

src = src.replace(INIT_ANCHOR, INIT_NEW, 1)
src = src.replace(PREP_ANCHOR, PREP_NEW, 1)
src = src.replace(FIN_ANCHOR, FIN_NEW, 1)
open(f, "w").write(src)

chk = open(f).read()
# declaration + prepare() stash + finalize() assert + finalize() combine arg
if chk.count(MARKER) != 4 or "            topk_ids,\n        )[0]" in chk:
    print("[patch-D] ERROR: post-write verification failed.", file=sys.stderr)
    sys.exit(1)

import py_compile
try:
    py_compile.compile(f, doraise=True)
except Exception as e:  # noqa: BLE001
    print(f"[patch-D] ERROR: patched file fails to compile: {e}", file=sys.stderr)
    sys.exit(1)

print(f"[patch-D] patched {f}: combine() now receives this rank's own pre-dispatch routing")
