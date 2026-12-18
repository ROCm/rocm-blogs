#!/usr/bin/env python3
"""Prints the Recipe B table for one AgentX run: TTFT P50/P90, per-user tok/s, output tok/s,
prefill prefix-cache hit, requests, and errors.

The hit rate is hits / queries summed over the 8 prefill ranks, from the prefill-engine metrics that
AgentX records during each measured window (server_metrics_export.json, endpoint port 8100).

Usage: python3 src/recipe_b/summarize_agentx.py $RESULTS_DIR/recipe_b/<label>
"""
import glob
import json
import os
import sys

PREFILL_ENDPOINT = os.environ.get("PREFILL_METRICS_ENDPOINT", ":8100")


def stat(d, key, field):
    v = d.get(key)
    return v.get(field) if isinstance(v, dict) else None


def prefill_hit(conc_dir):
    files = glob.glob(f"{conc_dir}/**/server_metrics_export.json", recursive=True)
    if not files:
        return None
    metrics = json.load(open(files[0]))["metrics"]

    def total(name):
        return sum((s.get("stats", {}).get("total") or 0.0)
                   for s in metrics.get(name, {}).get("series", [])
                   if PREFILL_ENDPOINT in s.get("endpoint_url", ""))

    queries = total("vllm:prefix_cache_queries")
    return total("vllm:prefix_cache_hits") / queries if queries else None


root = sys.argv[1]
print("conc | TTFT P50 s | TTFT P90 s | per-user tok/s | output tok/s | prefix-cache hit | requests | errors")
for c in (2, 4, 8):
    files = glob.glob(f"{root}/**/conc{c}/**/profile_export_aiperf.json", recursive=True)
    if not files:
        print(f"{c} | missing")
        continue
    d = json.load(open(files[0]))
    conc_dir = files[0].split(f"/conc{c}/")[0] + f"/conc{c}"
    hit = prefill_hit(conc_dir)
    errors = sum(e.get("count", 0) for e in (d.get("error_summary") or []))
    print(f"{c} | {stat(d, 'time_to_first_token', 'p50') / 1000:.2f} | "
          f"{stat(d, 'time_to_first_token', 'p90') / 1000:.2f} | "
          f"{stat(d, 'output_token_throughput_per_user', 'p50'):.1f} | "
          f"{stat(d, 'output_token_throughput', 'avg'):.1f} | "
          f"{'n/a' if hit is None else f'{100 * hit:.0f}%'} | "
          f"{stat(d, 'request_count', 'avg'):.0f} | {errors}")
