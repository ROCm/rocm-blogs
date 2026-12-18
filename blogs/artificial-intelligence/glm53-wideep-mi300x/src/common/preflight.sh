#!/bin/bash
# Checks one node before a launch: GPUs idle, hostname resolution, model files, and RDMA NICs.
# Usage: bash src/common/preflight.sh
set -u
cd "$(dirname "$0")/.." && source ./env.sh
fail=0

used=$(rocm-smi --showmeminfo vram --csv 2>/dev/null | awk -F, 'NR>1{u=$3/1073741824; if(u>m)m=u} END{printf "%.1f", m+0}')
gpus=$(rocm-smi --showid --csv 2>/dev/null | grep -c '^card')
echo "GPUs: $gpus visible, max VRAM in use ${used} GiB"
[ "$gpus" = 8 ] || { echo "FAIL: expected 8 GPUs (is rocm-smi installed?)"; fail=1; }
awk -v u="$used" 'BEGIN{exit (u>4)?1:0}' || { echo "FAIL: a GPU is already in use"; fail=1; }

addr=$(getent hosts "$(hostname)" | awk '{print $1}' | head -1)
echo "hostname $(hostname) resolves to ${addr:-nothing}"
case "$addr" in 127.*|"") echo "FAIL: hostname must resolve to the node's $NET_IFACE address (fix /etc/hosts)"; fail=1;; esac

n=$(ls "$MODEL_DIR"/*.safetensors 2>/dev/null | wc -l)
echo "model: $n safetensors shards in $MODEL_DIR"
[ "$n" = 141 ] || { echo "FAIL: expected 141 shards"; fail=1; }

source ./common/detect_nics.sh || fail=1

[ "$fail" = 0 ] && echo "PREFLIGHT PASS" || { echo "PREFLIGHT FAIL"; exit 1; }
