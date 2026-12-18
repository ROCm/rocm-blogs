#!/usr/bin/env python3
"""Sweep inner-GEMM tile shapes for the Ozaki sample and rank them by measured throughput.

Each candidate is a tile shape (output tile, K depth, wave grid, LDS buffers). The script

  1. generates candidates for the chosen substrate, keeping only shapes that satisfy the same
     constraints Config (or FusedTile, for bf16-fused) static-asserts in configs.hpp and fit
     the 64 KB LDS budget;
  2. compiles every candidate's kernel alone (device code only, fast) to read the compiler's
     resource report: VGPRs, scratch spills, occupancy, LDS;
  3. builds full binaries for the candidates that do not spill registers (all of them with
     --keep-spilling), in parallel;
  4. runs each binary in turn on the GPU at every shape, and prints the candidates ranked by
     median throughput per shape and overall, plus a CSV of everything.

The current defaults and the tiles from the RDNA FP16 and FP8 GEMM posts are always included,
so their rank is visible even when the generated set is limited with --max-candidates.

The bf16-fused substrate times the single-kernel BF16x9 GEMM (fused_bf16.hip, through
tune_fused.hip) instead of one inner GEMM: its inputs are FP32, and its tiles carry three
BF16 planes per operand in LDS. Its candidate names end in _fused.

Examples:
  python3 tune.py --substrate int8                       # INT8 (Ozaki II) on the local GPU
  python3 tune.py --substrate fp16 --shapes 2048x2048x2048,8192x8192x8192
  python3 tune.py --substrate bf16                       # BF16, the BF16x9 substrate
  python3 tune.py --substrate bf16-fused                 # the fused BF16x9 kernel
  EXTRA_CXXFLAGS=-DOZAKI_TRIANGULAR python3 tune.py --substrate bf16-fused   # fused BF16x6
  python3 tune.py --substrate int8 --arch gfx1100 --compile-only   # resource screen, no GPU
  python3 tune.py --substrate int8 --presets-only        # only the named tiles, quick
  python3 tune.py --substrate int8 --analyze build/results_int8_gfx1100.csv   # pairs, no run
  python3 tune.py --substrate int8 --candidates 128x128_k128_w2x2_1buf --repeats 15

Environment: CXX (default amdclang++), ROCM_PATH (default /opt/rocm) and EXTRA_CXXFLAGS, as
for build.sh.
"""
import argparse
import concurrent.futures
import csv
import itertools
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
LDS_BUDGET = 64 * 1024
WMMA_TILE = 16
WAVE_SIZE = 32

# Element size, 128-bit copy width in elements, and LDS row pad, per substrate (substrate_*.hpp).
SUBSTRATES = {
    "int8": {"gate": "-DOZAKI_INT8", "bytes": 1, "epb": 16, "pad": 16, "exact": True},
    "fp8": {"gate": "-DOZAKI_FP8", "bytes": 1, "epb": 16, "pad": 16, "exact": False},
    "fp16": {"gate": "-DOZAKI_FP16", "bytes": 2, "epb": 8, "pad": 8, "exact": False},
    "bf16": {"gate": "-DOZAKI_BF16", "bytes": 2, "epb": 8, "pad": 8, "exact": False},
    # The fused kernel loads FP32, four values per 128-bit access, and keeps FUSED_SLICES BF16
    # planes of each operand in LDS.
    "bf16-fused": {"gate": "-DOZAKI_BF16", "bytes": 2, "epb": 4, "pad": 8, "exact": False,
                   "fused": True},
}
FUSED_SLICES = 3

# Named tiles, always measured: (block_m, block_n, block_k, waves_m, waves_n, single_buffer).
PRESETS = {
    "int8": {
        "sample RDNA4 large (128x256 K128)": (128, 256, 128, 2, 4, True),
        "sample RDNA4 small (128x64 K128)": (128, 64, 128, 4, 2, True),
        "sample RDNA3 large (192x256 K128)": (192, 256, 128, 4, 4, True),
        "sample RDNA3 small (64x128 K128)": (64, 128, 128, 2, 2, True),
        "FP8 post config 1": (128, 96, 64, 2, 2, True),
        "FP8 post config 3": (256, 160, 128, 4, 2, True),
        "FP8 post config 4": (192, 192, 128, 2, 4, True),
    },
    "fp8": {
        "sample large (256x256 K64)": (256, 256, 64, 4, 4, True),
        "sample small (128x64 K128)": (128, 64, 128, 2, 4, True),
        "FP8 post config 1": (128, 96, 64, 2, 2, True),
        "FP8 post config 3": (256, 160, 128, 4, 2, True),
        "FP8 post config 4": (192, 192, 128, 2, 4, True),
    },
    "fp16": {
        "sample RDNA4 and RDNA3 large (128x160 K64)": (128, 160, 64, 4, 2, True),
        "sample RDNA4 and RDNA3 small (256x64 K64)": (256, 64, 64, 4, 2, True),
        "previous sample tile (256x256 K32)": (256, 256, 32, 4, 4, True),
        "FP16 post final (128x96 K64)": (128, 96, 64, 2, 2, True),
        "FP16 post half (64x48 K64)": (64, 48, 64, 1, 1, True),
    },
    # BF16 uses the FP16 tiles until it is tuned on its own.
    "bf16": {
        "sample RDNA4 and RDNA3 large (128x160 K64)": (128, 160, 64, 4, 2, True),
        "sample RDNA4 and RDNA3 small (256x64 K64)": (256, 64, 64, 4, 2, True),
        "FP16 post final (128x96 K64)": (128, 96, 64, 2, 2, True),
    },
    # The last field is unused for the fused kernel, which has one LDS buffer.
    "bf16-fused": {
        "sample RDNA4 large (256x128 K16)": (256, 128, 16, 4, 4, True),
        "sample RDNA4 small (128x128 K16)": (128, 128, 16, 4, 4, True),
        "sample RDNA3 large (128x128 K32 2x4)": (128, 128, 32, 2, 4, True),
        "sample RDNA3 small (64x64 K32)": (64, 64, 32, 2, 2, True),
    },
}


@dataclass
class Candidate:
    bm: int
    bn: int
    bk: int
    wm: int
    wn: int
    single: bool
    label: str = ""
    # Set once in main, for the substrate being tuned: names and configs are FusedTile ones.
    fused = False
    lds: int = 0
    vgprs: str = ""
    scratch: str = ""
    occupancy: str = ""
    build_error: str = ""
    results: dict = field(default_factory=dict)  # shape -> (ms, tflops, err) or error text

    @property
    def name(self):
        suffix = "fused" if self.fused else ("1buf" if self.single else "2buf")
        return f"{self.bm}x{self.bn}_k{self.bk}_w{self.wm}x{self.wn}_{suffix}"

    @property
    def config(self):
        if self.fused:
            return (f"FusedTile<{self.bm}, {self.bn}, {self.bk}, {self.wm}, {self.wn}, "
                    f"{FUSED_SLICES}>")
        return (f"Config<{self.bm}, {self.bn}, {self.bk}, {self.wm}, {self.wn}, "
                f"{'true' if self.single else 'false'}>")


def fused_ok(bm, bn, bk, wm, wn):
    """The FusedTile static_asserts from configs.hpp, plus the LDS budget. Returns LDS bytes
    or 0."""
    if bm % (wm * WMMA_TILE) or bn % (wn * WMMA_TILE) or bk % WMMA_TILE:
        return 0
    per_pass = wm * wn * WAVE_SIZE * SUBSTRATES["bf16-fused"]["epb"]
    if per_pass % bk or (bm * bk) % per_pass or (bn * bk) % per_pass:
        return 0
    lds = FUSED_SLICES * (bm + bn) * (bk + SUBSTRATES["bf16-fused"]["pad"]) * 2
    return lds if lds <= LDS_BUDGET else 0


def config_ok(bm, bn, bk, wm, wn, single, sub):
    """The Config static_asserts from configs.hpp, plus the LDS budget. Returns LDS bytes or 0."""
    s = SUBSTRATES[sub]
    if s.get("fused"):
        return fused_ok(bm, bn, bk, wm, wn)
    if bm % (wm * WMMA_TILE) or bn % (wn * WMMA_TILE):
        return 0
    threads = wm * wn * WAVE_SIZE
    pass_ = threads * s["epb"]
    if bk % s["epb"] or pass_ % bk:
        return 0
    tiles_m, tiles_n = bm // wm // WMMA_TILE, bn // wn // WMMA_TILE
    steps = (bk // WMMA_TILE) * tiles_m * tiles_n
    chunks_a = -(-bm * bk // pass_)
    chunks_b = -(-bn * bk // pass_)
    if 2 * chunks_a > steps or 2 * chunks_b > steps:
        return 0
    lds = (bm + bn) * (bk + s["pad"]) * s["bytes"] * (1 if single else 2)
    return lds if lds <= LDS_BUDGET else 0


def generate(sub, double_buffer):
    """Every tile in a coarse grid that is legal and plausibly register-feasible."""
    out = []
    fused = SUBSTRATES[sub].get("fused", False)
    # The fused kernel keeps three planes per operand in LDS, so its tiles are smaller and
    # shallower, and it holds two accumulators per output tile (fused_bf16.hip).
    sides = (32, 64, 96, 128, 160, 192, 256) if fused else (64, 96, 128, 160, 192, 224, 256)
    depths = (16, 32, 64) if fused else (32, 64, 128)
    min_tiles, max_tiles = (2, 12) if fused else (4, 24)
    waves = (1, 2, 4)
    buffers = (True, False) if double_buffer and not fused else (True,)
    for bm, bn, bk, wm, wn, single in itertools.product(sides, sides, depths, waves, waves, buffers):
        lds = config_ok(bm, bn, bk, wm, wn, single, sub)
        if not lds:
            continue
        per_wave = (bm // wm // WMMA_TILE) * (bn // wn // WMMA_TILE)
        # Too few output tiles per wave wastes the fragment reuse; too many cannot fit registers.
        if not min_tiles <= per_wave <= max_tiles or wm * wn > 16:
            continue
        out.append(Candidate(bm, bn, bk, wm, wn, single, lds=lds))
    return out


NAME_RE = re.compile(r"^(\d+)x(\d+)_k(\d+)_w(\d+)x(\d+)_(1buf|2buf|fused)$")


def parse_name(name):
    """Tile tuple from a candidate name such as 128x128_k128_w2x2_1buf or
    128x128_k32_w2x4_fused."""
    m = NAME_RE.match(name.strip())
    if not m:
        return None
    bm, bn, bk, wm, wn = (int(g) for g in m.groups()[:5])
    return (bm, bn, bk, wm, wn, m.group(6) != "2buf")


def half_of(tile):
    """A tile's half-size sibling: half the output tile and half the waves on each side."""
    bm, bn, bk, wm, wn, single = tile
    if wm < 2 or wn < 2:
        return None
    return (bm // 2, bn // 2, bk, wm // 2, wn // 2, single)


def detect_compute_units(rocm):
    """CU count of the first GPU agent, from rocminfo; None when unavailable."""
    try:
        text = subprocess.run([f"{rocm}/bin/rocminfo"], capture_output=True, text=True).stdout
    except OSError:
        return None
    for agent in text.split("*******")[1:]:
        if re.search(r"Name:\s+gfx", agent):
            m = re.search(r"Compute Unit:\s+(\d+)", agent)
            if m:
                return int(m.group(1))
    return None


# Mirrors choose_tile in configs.hpp.
CU_LDS_BYTES = 64 * 1024
FILL_TOLERANCE = 0.05


def rule_uses_second(shape, first_tile, first, second_tile, second, cus):
    """The sample's choose_tile: True when it would run `second` instead of `first` (the
    default tile) at this shape. Tiles are tuples; first/second are rows with lds and spills."""
    m, n = (int(x) for x in shape.split("x")[:2])

    def fill(t, lds):
        blocks = -(-m // t[0]) * -(-n // t[1])
        slots = max(1, CU_LDS_BYTES // lds) * cus
        return blocks / (-(-blocks // slots) * slots)

    f_first, f_second = fill(first_tile, first["lds"]), fill(second_tile, second["lds"])
    if f_second > f_first + FILL_TOLERANCE:
        return True
    if f_first > f_second + FILL_TOLERANCE:
        return False
    return first["spills"] and not second["spills"]


def combo_ranking(rows, shapes, cus, unit, top):
    """Rank every (large, small) pair of measured tiles under the sample's rule, without the
    half-tile restriction: the small tile can be any shape. Also prints the per-shape best as an
    upper bound no two-tile choice can beat."""
    complete = {n: r for n, r in rows.items()
                if parse_name(n) and all(s in r["shape"] for s in shapes)}
    if len(complete) < 2:
        return
    tiles = {n: parse_name(n) for n in complete}
    combos = []
    for large, lrow in complete.items():
        for small, srow in complete.items():
            if large == small:
                continue
            picks = []
            for s in shapes:
                use_small = rule_uses_second(s, tiles[large], lrow, tiles[small], srow, cus)
                chosen = srow["shape"][s] if use_small else lrow["shape"][s]
                other = lrow["shape"][s] if use_small else srow["shape"][s]
                mark = "*" if other > 1.05 * chosen else " "
                picks.append((("small" if use_small else "large") + mark, chosen))
            product = 1.0
            for _, value in picks:
                product *= value
            combos.append((product ** (1.0 / len(shapes)), large, small, picks))
    combos.sort(key=lambda c: -c[0])

    print(f"\n=== large + small tile, any shapes, chosen per shape by the sample's rule "
          f"({cus} CUs) ===")
    header = "  ".join(f"{s:>17s}" for s in shapes)
    print(f"{'#':>3s} {'large tile':26s} {'small tile':26s} {'geomean':>7s}  {header}")
    for rank, (mean, large, small, picks) in enumerate(combos[:top], 1):
        cells = "  ".join(f"{value:9.2f} ({which})" for which, value in picks)
        print(f"{rank:3d} {large:26s} {small:26s} {mean:7.2f}  {cells}")
    best_per_shape = []
    for s in shapes:
        name = max(complete, key=lambda n: complete[n]["shape"][s])
        best_per_shape.append((name, complete[name]["shape"][s]))
    product = 1.0
    for _, value in best_per_shape:
        product *= value
    cells = "  ".join(f"{value:9.2f}" for _, value in best_per_shape)
    print(f"    {'upper bound: best tile per shape':54s} "
          f"{product ** (1.0 / len(shapes)):7.2f}  {cells}")
    _, large, small, _ = combos[0]
    print(f"  best combination: large {Candidate(*tiles[large]).config}, "
          f"small {Candidate(*tiles[small]).config}")


def pair_ranking(rows, shapes, cus, unit, top, labels=None):
    """Rank each full tile together with its half, as the sample would run them.

    rows: name -> {"lds": int, "spills": bool, "shape": {shape: throughput}} for correct results.
    For each shape the sample's rule picks the full tile or the half; the pair's score is the
    geometric mean over the shapes of the picked member's throughput.
    """
    labels = labels or {}
    pairs = []
    for name, full in rows.items():
        tile = parse_name(name)
        half_tile = half_of(tile) if tile else None
        if not half_tile:
            continue
        half_name = Candidate(*half_tile).name
        half = rows.get(half_name)
        if not half or not all(s in full["shape"] and s in half["shape"] for s in shapes):
            continue
        picks = []
        for s in shapes:
            use_half = rule_uses_second(s, tile, full, half_tile, half, cus)
            chosen = half["shape"][s] if use_half else full["shape"][s]
            other = full["shape"][s] if use_half else half["shape"][s]
            # '*' marks a pick where the other tile was at least 5% faster: a rule miss.
            mark = "*" if other > 1.05 * chosen else " "
            picks.append((("half" if use_half else "full") + mark, chosen))
        product = 1.0
        for _, value in picks:
            product *= value
        pairs.append((product ** (1.0 / len(shapes)), name, half_name, picks))
    pairs.sort(key=lambda p: -p[0])
    if not pairs:
        print("\nNo complete full/half pairs in these results.")
        return
    print(f"\n=== pairs: full tile + its half, chosen per shape by the sample's rule ({cus} CUs) ===")
    header = "  ".join(f"{s:>16s}" for s in shapes)
    print(f"{'#':>3s} {'full tile':28s} {'half tile':26s} {'geomean':>7s}  {header}")
    for rank, (mean, name, half_name, picks) in enumerate(pairs, 1):
        if rank <= top or labels.get(name):
            cells = "  ".join(f"{value:9.2f} ({which})" for which, value in picks)
            print(f"{rank:3d} {name:28s} {half_name:26s} {mean:7.2f}  {cells}  {labels.get(name, '')}")
    best = parse_name(pairs[0][1])
    print(f"  best pair: full {Candidate(*best).config}, with its half as the small tile")
    print("  '*' after a pick: the pair's other tile was at least 5% faster at that shape")


def rows_from_csv(path, substrate):
    """Correct results from a tune.py CSV, in the shape pair_ranking expects, plus labels."""
    unit = "tops" if substrate == "int8" else "tflops"
    rows, labels, shapes = {}, {}, []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r.get("label"):
                labels[r["candidate"]] = r["label"]
            entry = rows.setdefault(r["candidate"], {
                "lds": int(r["lds_bytes"]),
                "spills": r["scratch_bytes_per_lane"] not in ("", "0"),
                "shape": {}})
            if r["shape"] and r["shape"] not in shapes:
                shapes.append(r["shape"])
            if r["status"] == "ok" and r.get(unit):
                entry["shape"][r["shape"]] = float(r[unit])
    return rows, labels, shapes


def detect_arch(rocm):
    try:
        text = subprocess.run([f"{rocm}/bin/rocminfo"], capture_output=True, text=True).stdout
    except OSError:
        return None
    match = re.search(r"\bgfx[0-9a-f]+\b", text)
    return match.group(0) if match else None


def compile_candidate(c, args, gen, build_dir, device_only):
    exe = build_dir / f"tune_{c.name}"
    source = HERE / ("tune_fused.hip" if c.fused else "tune_plane.hip")
    cmd = [args.cxx, "-O3", "-std=c++17", f"--offload-arch={args.arch}", "-mcumode", gen,
           SUBSTRATES[args.substrate]["gate"], f"-I{args.rocm}/include",
           f"-DTUNE_BM={c.bm}", f"-DTUNE_BN={c.bn}", f"-DTUNE_BK={c.bk}",
           f"-DTUNE_WM={c.wm}", f"-DTUNE_WN={c.wn}", f"-DTUNE_SINGLE={int(c.single)}",
           "-Rpass-analysis=kernel-resource-usage"] + args.extra_flags
    if device_only:
        cmd += ["--offload-device-only", "-c", str(source), "-o", os.devnull]
    else:
        cmd += [str(source), "-o", str(exe),
                f"-L{args.rocm}/lib", f"-Wl,-rpath,{args.rocm}/lib"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        errors = [l for l in proc.stderr.splitlines() if "error" in l]
        c.build_error = (errors[0] if errors else proc.stderr.strip()[-300:])[:300]
        return c
    # The first kernel remark block in the device pass belongs to this candidate's kernel.
    kernel = "fused_gemm" if c.fused else "gemm_plane"
    in_kernel = False
    for line in proc.stderr.splitlines():
        if "Function Name:" in line:
            in_kernel = kernel in line
            continue
        if not in_kernel:
            continue
        for key, attr in (("VGPRs:", "vgprs"), ("ScratchSize [bytes/lane]:", "scratch"),
                          ("Occupancy [waves/SIMD]:", "occupancy")):
            if key in line and not getattr(c, attr):
                value = line.split(key, 1)[1].split("[")[0].strip()
                setattr(c, attr, value)
    return c


def run_candidate(c, args, build_dir):
    exe = build_dir / f"tune_{c.name}"
    env = dict(os.environ, TUNE_ITERS=str(args.iters), TUNE_REPEATS=str(args.repeats))
    try:
        proc = subprocess.run([str(exe)] + args.shapes, capture_output=True, text=True,
                              timeout=args.timeout, env=env)
    except subprocess.TimeoutExpired:
        for shape in args.shapes:
            c.results[shape] = "timeout"
        return
    for line in proc.stdout.splitlines():
        parts = line.strip().split(",")
        if len(parts) < 5:
            continue
        shape = f"{parts[0]}x{parts[1]}x{parts[2]}"
        if parts[3] == "error":
            c.results[shape] = "launch error: " + ",".join(parts[4:])
        else:
            c.results[shape] = (float(parts[3]), float(parts[4]), float(parts[5]))
    for shape in args.shapes:
        c.results.setdefault(shape, f"no result (exit {proc.returncode})")


def drift_check(runnable, args, build_dir, limit=0.10):
    """Re-times the first candidate after all the others. A large change means the GPU's state
    moved during the sweep (another process, clocks, temperature), so the ranking is suspect."""
    if len(runnable) < 2:
        return
    first = runnable[0]
    before = dict(first.results)
    probe = Candidate(first.bm, first.bn, first.bk, first.wm, first.wn, first.single)
    run_candidate(probe, args, build_dir)
    drifted = []
    for shape in args.shapes:
        a, b = before.get(shape), probe.results.get(shape)
        if isinstance(a, tuple) and isinstance(b, tuple) and a[1] > 0:
            change = (b[1] - a[1]) / a[1]
            if abs(change) > limit:
                drifted.append(f"{shape}: {a[1]:.2f} -> {b[1]:.2f} ({change:+.0%})")
    if drifted:
        print(f"WARNING: {first.name} re-timed at the end differs by more than {limit:.0%}:")
        for line in drifted:
            print(f"  {line}")
        print("  Something else may be using the GPU (check rocm-smi --showpids); rerun before "
              "trusting this ranking.")
    else:
        print(f"drift check: {first.name} re-timed at the end within {limit:.0%} at every shape")


def correct(err, sub):
    return err == 0.0 if SUBSTRATES[sub]["exact"] else err < 1e-4


def report(cands, args, build_dir):
    unit = "TOPS" if args.substrate == "int8" else "TFLOPS"
    rows = []
    for c in cands:
        for shape in args.shapes or [""]:
            r = c.results.get(shape)
            ok = isinstance(r, tuple)
            rows.append({
                "candidate": c.name, "label": c.label, "config": c.config, "lds_bytes": c.lds,
                "vgprs": c.vgprs, "scratch_bytes_per_lane": c.scratch,
                "occupancy_waves_per_simd": c.occupancy, "shape": shape,
                "median_ms": r[0] if ok else "", unit.lower(): r[1] if ok else "",
                "max_rel_err": r[2] if ok else "",
                "status": c.build_error or ("ok" if ok and correct(r[2], args.substrate)
                                            else ("WRONG RESULT" if ok else (r or ""))),
            })
    csv_path = build_dir / f"results_{args.substrate}_{args.arch}.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    built = [c for c in cands if not c.build_error]
    failed = [c for c in cands if c.build_error]
    print(f"\n{len(built)} candidates built, {len(failed)} failed to build")
    for c in failed[:10]:
        print(f"  build failed: {c.name}: {c.build_error}")

    if args.compile_only:
        print(f"\nResource report ({args.substrate}, {args.arch}), spilling candidates last:")
        print(f"{'candidate':34s} {'LDS':>8s} {'VGPRs':>6s} {'spill':>6s} {'occ':>4s}  label")
        for c in sorted(built, key=lambda c: (c.scratch not in ("", "0"), -c.lds)):
            print(f"{c.name:34s} {c.lds:8d} {c.vgprs:>6s} {c.scratch:>6s} {c.occupancy:>4s}  {c.label}")
        print(f"\nCSV: {csv_path}")
        return csv_path

    for shape in args.shapes:
        ranked = sorted((c for c in built if isinstance(c.results.get(shape), tuple)),
                        key=lambda c: -c.results[shape][1])
        print(f"\n=== {shape}: top {args.top} of {len(ranked)} by median {unit} ===")
        print(f"{'#':>3s} {'candidate':34s} {unit:>7s} {'ms':>8s} {'LDS':>7s} {'VGPRs':>5s} "
              f"{'spill':>5s} {'occ':>3s} {'check':>7s}  label")
        shown = ranked[:args.top] + [c for c in ranked[args.top:] if c.label]
        for c in shown:
            ms, tf, err = c.results[shape]
            rank = ranked.index(c) + 1
            check = "ok" if correct(err, args.substrate) else "WRONG"
            print(f"{rank:3d} {c.name:34s} {tf:7.2f} {ms:8.3f} {c.lds:7d} {c.vgprs:>5s} "
                  f"{c.scratch:>5s} {c.occupancy:>3s} {check:>7s}  {c.label}")
        wrong = [c for c in ranked if not correct(c.results[shape][2], args.substrate)]
        if wrong:
            print(f"  {len(wrong)} candidate(s) produced wrong results; see the CSV.")
        if ranked:
            print(f"  best: {ranked[0].config}")
        failed_runs = [c for c in built
                       if c.results and not isinstance(c.results.get(shape), tuple)]
        if failed_runs:
            print(f"  {len(failed_runs)} candidate(s) did not run, for example "
                  f"{failed_runs[0].name}: {failed_runs[0].results.get(shape)}")

    # One full tile serves every size in the sample (its half is derived), so also rank by the
    # geometric mean over the shapes, among candidates correct at all of them.
    def all_ok(c):
        return all(isinstance(c.results.get(s), tuple) and correct(c.results[s][2], args.substrate)
                   for s in args.shapes)
    overall = []
    for c in built:
        if all_ok(c):
            product = 1.0
            for s in args.shapes:
                product *= c.results[s][1]
            overall.append((product ** (1.0 / len(args.shapes)), c))
    overall.sort(key=lambda x: -x[0])
    if overall:
        print(f"\n=== overall: geometric mean {unit} over {len(args.shapes)} shape(s) ===")
        for rank, (mean, c) in enumerate(overall, 1):
            if rank <= args.top or c.label:
                print(f"{rank:3d} {c.name:34s} {mean:7.2f}  {c.label}")
        print(f"  best overall: {overall[0][1].config}")
    print(f"\nCSV: {csv_path}")
    return csv_path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--substrate", choices=sorted(SUBSTRATES), default="int8")
    p.add_argument("--arch", help="gfx target; detected with rocminfo when omitted")
    p.add_argument("--shapes", default="1024x1024x1024,2048x2048x2048,8192x8192x8192",
                   help="comma-separated MxNxK list")
    p.add_argument("--presets-only", action="store_true", help="only the named tiles")
    p.add_argument("--candidates", default="",
                   help="comma-separated candidate names to time instead, for example "
                        "128x128_k128_w2x2_1buf; their halves are added")
    p.add_argument("--analyze", metavar="CSV",
                   help="rank full/half pairs from an earlier results CSV; runs nothing")
    p.add_argument("--cus", type=int, help="compute units for the pair ranking; "
                                          "read from rocminfo when omitted")
    p.add_argument("--double-buffer", action="store_true", help="also try two LDS buffers")
    p.add_argument("--max-candidates", type=int, default=0,
                   help="cap on generated candidates, largest LDS first (0: no cap)")
    p.add_argument("--keep-spilling", action="store_true",
                   help="also build and time candidates whose kernel spills registers")
    p.add_argument("--compile-only", action="store_true",
                   help="build and report resources without running; needs no GPU")
    p.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    p.add_argument("--iters", type=int, default=10, help="launches per timed batch")
    p.add_argument("--repeats", type=int, default=5, help="timed batches; the median is reported")
    p.add_argument("--timeout", type=int, default=600, help="seconds per candidate run")
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--build-dir", default=str(HERE / "build"))
    args = p.parse_args()

    args.rocm = os.environ.get("ROCM_PATH", "/opt/rocm")
    args.cxx = os.environ.get("CXX", "amdclang++")
    args.extra_flags = os.environ.get("EXTRA_CXXFLAGS", "").split()
    Candidate.fused = SUBSTRATES[args.substrate].get("fused", False)
    if shutil.which(args.cxx) is None and Path(f"{args.rocm}/bin/{args.cxx}").exists():
        args.cxx = f"{args.rocm}/bin/{args.cxx}"
    if args.analyze:
        rows, labels, shapes = rows_from_csv(args.analyze, args.substrate)
        cus = args.cus or detect_compute_units(args.rocm)
        if not cus:
            sys.exit("pass --cus: the CU count could not be read from rocminfo")
        unit = "TOPS" if args.substrate == "int8" else "TFLOPS"
        pair_ranking(rows, shapes, cus, unit, args.top, labels)
        combo_ranking(rows, shapes, cus, unit, args.top)
        return

    args.arch = args.arch or detect_arch(args.rocm)
    if not args.arch:
        sys.exit("could not detect the GPU architecture; pass --arch")
    if args.arch.startswith("gfx120"):
        gen = "-DOZAKI_RDNA4"
    elif args.arch.startswith("gfx11"):
        gen = "-DOZAKI_RDNA3"
    else:
        sys.exit(f"this sample targets gfx11 or gfx12; got {args.arch}")
    if args.substrate == "fp8" and gen != "-DOZAKI_RDNA4":
        sys.exit("FP8 needs RDNA4 (gfx12)")
    args.shapes = [s.strip() for s in args.shapes.split(",") if s.strip()]

    cands = {}
    for name in [n for n in args.candidates.split(",") if n.strip()]:
        t = parse_name(name)
        lds = config_ok(*t, args.substrate) if t else 0
        if not lds:
            sys.exit(f"candidate {name} is not a valid tile for {args.substrate}")
        cands[t] = Candidate(*t, label="requested", lds=lds)
    for label, t in ({} if cands else PRESETS[args.substrate]).items():
        lds = config_ok(*t, args.substrate)
        if lds:
            cands[t] = Candidate(*t, label=label, lds=lds)
        else:
            print(f"preset {label} {t} does not fit the constraints for {args.substrate}; skipped")
    if not args.presets_only and not args.candidates:
        generated = sorted(generate(args.substrate, args.double_buffer), key=lambda c: -c.lds)
        if args.max_candidates:
            generated = generated[:args.max_candidates]
        for c in generated:
            cands.setdefault((c.bm, c.bn, c.bk, c.wm, c.wn, c.single), c)
    # Add each tile's half-size sibling, so the full/half pair table has complete pairs.
    for t in list(cands):
        h = half_of(t)
        lds = config_ok(*h, args.substrate) if h else 0
        if lds and h not in cands:
            cands[h] = Candidate(*h, lds=lds)
    by_tile = cands
    cands = list(cands.values())

    for shape in args.shapes:
        k = int(shape.split("x")[2])
        bad = sorted({c.bk for c in cands if k % c.bk})
        if bad:
            sys.exit(f"K={k} is not a multiple of block_k {bad}; the kernel requires it")

    build_dir = Path(args.build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)
    def build(batch, device_only, what):
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures = [pool.submit(compile_candidate, c, args, gen, build_dir, device_only)
                       for c in batch]
            for i, _ in enumerate(concurrent.futures.as_completed(futures), 1):
                print(f"\r  {what} {i}/{len(batch)}", end="", flush=True)
        print()

    print(f"{len(cands)} candidates for {args.substrate} on {args.arch}, {args.jobs} jobs")
    build(cands, True, "resource screen")
    if not args.compile_only:
        def spills(c):
            return c.scratch not in ("", "0")
        keep = [c for c in cands if not c.build_error
                and (args.keep_spilling or c.label or not spills(c))]
        # A kept tile's half is timed even if it spills: the sample's rule may still pick it.
        for c in list(keep):
            h = by_tile.get(half_of((c.bm, c.bn, c.bk, c.wm, c.wn, c.single)) or ())
            if h and h not in keep and not h.build_error:
                keep.append(h)
        skipped = sum(1 for c in cands if not c.build_error and c not in keep)
        print(f"  {skipped} spilling candidates skipped (use --keep-spilling to time them)")
        build(keep, False, "full build")
        runnable = [c for c in keep if not c.build_error]
        if runnable:
            # An idle GPU starts at low clocks; without this the first candidate is understated.
            print("  warming up the GPU with one discarded pass")
            first = runnable[0]
            run_candidate(Candidate(first.bm, first.bn, first.bk, first.wm, first.wn, first.single),
                          args, build_dir)
        for i, c in enumerate(runnable, 1):
            print(f"\r  running {i}/{len(runnable)} {c.name:34s}", end="", flush=True)
            run_candidate(c, args, build_dir)
        print()
        drift_check(runnable, args, build_dir)

    csv_path = report(cands, args, build_dir)
    if not args.compile_only:
        rows, labels, shapes = rows_from_csv(csv_path, args.substrate)
        cus = args.cus or detect_compute_units(args.rocm)
        if cus:
            unit = "TOPS" if args.substrate == "int8" else "TFLOPS"
            pair_ranking(rows, shapes, cus, unit, args.top, labels)
            combo_ranking(rows, shapes, cus, unit, args.top)
        else:
            print("pair ranking skipped: pass --cus, the CU count could not be read from rocminfo")


if __name__ == "__main__":
    main()
