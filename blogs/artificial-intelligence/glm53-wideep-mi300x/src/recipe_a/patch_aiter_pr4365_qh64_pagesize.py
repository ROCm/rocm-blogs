"""
Apply ROCm/aiter PR #4365 (adapted) — gate gfx942 qh64 fp8 decode to page_size=64.
The installed aiter uses a combined gfx942+gfx950 clause; this splits it so
gfx942 only routes to qh64 when page_size==64 (page_size=1 falls to qh16 fold).
"""
import importlib.util, os, sys

def main():
    spec = importlib.util.find_spec("aiter")
    mla_py = os.path.join(os.path.dirname(spec.origin), "mla.py")
    print(f"PR#4365: patching {mla_py}")
    with open(mla_py) as f:
        src = f.read()

    if 'get_gfx() == "gfx942"' in src and 'page_size == 64' in src:
        print("PR#4365: already applied.")
        return

    OLD = (
        '            or (\n'
        '                get_gfx() in ("gfx942", "gfx950")\n'
        '                and nhead == 64\n'
        '                and q.dtype == dtypes.fp8\n'
        '                and kv_buffer.dtype == dtypes.fp8\n'
        '                and max_seqlen_q == 1\n'
        '            )'
    )
    NEW = (
        '            or (\n'
        '                get_gfx() == "gfx950"\n'
        '                and nhead == 64\n'
        '                and q.dtype == dtypes.fp8\n'
        '                and kv_buffer.dtype == dtypes.fp8\n'
        '                and max_seqlen_q == 1\n'
        '            )\n'
        '            or (\n'
        '                # PR#4365: gate gfx942 qh64 fp8 to page_size=64 only\n'
        '                get_gfx() == "gfx942"\n'
        '                and nhead == 64\n'
        '                and q.dtype == dtypes.fp8\n'
        '                and kv_buffer.dtype == dtypes.fp8\n'
        '                and max_seqlen_q == 1\n'
        '                and page_size == 64\n'
        '            )'
    )
    if OLD not in src:
        print("PR#4365: anchor not found — different aiter version. No change.")
        return
    patched = src.replace(OLD, NEW, 1)
    with open(mla_py, "w") as f:
        f.write(patched)
    print(f"PR#4365: applied gfx942 page_size==64 gate to {mla_py}")

if __name__ == "__main__":
    main()
