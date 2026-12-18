#!/bin/bash
# Waits until an endpoint serves a real completion. /v1/models answers before the engine can serve.
# Usage: bash src/common/wait_ready.sh <base_url> <model_name> [timeout_s]
set -u
BASE=$1; MODEL=$2; MAX=${3:-7200}
for ((t = 0; t < MAX; t += 30)); do
  code=$(curl -s -o /dev/null -w '%{http_code}' -m 60 -X POST "$BASE/v1/completions" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"$MODEL\",\"prompt\":\"The capital of France is\",\"max_tokens\":4,\"temperature\":0}")
  [ "$code" = 200 ] && { echo "ready after ${t}s"; exit 0; }
  sleep 30
done
echo "not ready after ${MAX}s"; exit 1
