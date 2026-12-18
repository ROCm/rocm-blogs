"""
Apply ROCm/aiter PR #5563 to the installed aiter package.

PR: https://github.com/ROCm/aiter/pull/5563
Title: [JIT] Undefine __HIP_NO_HALF_{OPERATORS,CONVERSIONS}__ in
       COMMON_HIPCC_FLAGS (fix cold-JIT __half build failures on gfx942)

Root cause:
  aiter/jit/utils/cpp_extension.py force-defines:
    -D__HIP_NO_HALF_OPERATORS__=1
    -D__HIP_NO_HALF_CONVERSIONS__=1
  This disables ALL implicit/explicit __half<->float conversions for JIT-
  compiled modules. On vllm/vllm-openai-rocm:v0.28.0 (cold JIT — no
  prebaked kernels for gfx942), this causes ModuleNotFoundError at first
  use for modules that legitimately convert __half<->float, including:
    - aiter_meta/csrc/kernels/quant_mxfp4.cu
    - composable_kernel include/ck/utility/math_v2.hpp

Fix:
  Replace -D__HIP_NO_HALF_*__=1 with -U__HIP_NO_HALF_*__ so the JIT build
  matches the intent of aiter/jit/core.py (which already appends -U flags).

Exit codes:
  0 — patch applied, already patched, or not applicable
  1 — unexpected error
"""
import importlib.util, os, sys

def find_cpp_extension():
    spec = importlib.util.find_spec("aiter")
    if spec is None:
        print("ERROR: aiter not found in Python path", file=sys.stderr)
        sys.exit(1)
    return os.path.join(os.path.dirname(spec.origin), "jit", "utils", "cpp_extension.py")

def main():
    cpp_ext = find_cpp_extension()
    print(f"PR#5563: patching {cpp_ext}")

    if not os.path.exists(cpp_ext):
        print("PR#5563: cpp_extension.py not found — different aiter layout. Skipping.")
        return

    with open(cpp_ext) as f:
        src = f.read()

    subs = [
        ('"-D__HIP_NO_HALF_OPERATORS__=1"',   '"-U__HIP_NO_HALF_OPERATORS__"'),
        ('"-D__HIP_NO_HALF_CONVERSIONS__=1"',  '"-U__HIP_NO_HALF_CONVERSIONS__"'),
    ]

    patched = src
    applied = 0
    already = 0
    for old, new in subs:
        if old in patched:
            patched = patched.replace(old, new, 1)
            applied += 1
        elif new in patched:
            already += 1

    if applied == 0 and already == len(subs):
        print("PR#5563: already applied (-U flags already present). No change needed.")
        return
    if applied == 0 and already == 0:
        print("PR#5563: anchors not found — different aiter version. Skipping.")
        return

    with open(cpp_ext, "w") as f:
        f.write(patched)
    print(f"PR#5563: applied __half flag undefines ({applied}/{len(subs)} subs) to {cpp_ext}")

if __name__ == "__main__":
    main()
