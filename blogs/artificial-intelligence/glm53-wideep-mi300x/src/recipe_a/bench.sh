#!/bin/bash
# Runs one Recipe A benchmark cell against the server on this node and prints the preemptions it caused.
# Prompt count: 2x concurrency for 32k/8k, 1x for 96k/32k, plus 1 warm-up, as in the blog.
# Usage: bash src/recipe_a/bench.sh <input_len> <output_len> <concurrency>
#   e.g. bash src/recipe_a/bench.sh 32768 8192 512
# Optional: PROMPTS=<file.jsonl> sends real-text prompts from build_text_prompts.py instead of random ones.
# Optional: TAG=<name> adds a suffix to the result file names so runs of the same cell do not overwrite each other.
set -euo pipefail
cd "$(dirname "$0")/.." && source ./env.sh
ISL=${1:?input_len}; OSL=${2:?output_len}; CON=${3:?concurrency}
NAME="isl${ISL}_osl${OSL}_c${CON}${TAG:+_$TAG}"
BASE=http://127.0.0.1:30000
if [ "$ISL" -ge 65536 ]; then NP=$CON; else NP=$((CON * 2)); fi

preempt() { curl -s "$BASE/metrics" | awk '/^vllm:num_preemptions_total/{s+=$2} END{printf "%d", s+0}'; }
p0=$(preempt)
mkdir -p "$RESULTS_DIR/recipe_a"
if [ -n "${PROMPTS:-}" ]; then
  DATA=( --dataset-name custom --dataset-path "/prompts/$(basename "$PROMPTS")" --custom-output-len "$OSL" )
  MOUNT=( -v "$(dirname "$(realpath "$PROMPTS")")":/prompts:ro )
else
  DATA=( --dataset-name random --random-input-len "$ISL" --random-output-len "$OSL" --random-range-ratio 0.0 )
  MOUNT=()
fi
docker run --rm --network host -v "$MODEL_DIR":"$MODEL_DIR":ro -v "$RESULTS_DIR/recipe_a":/results "${MOUNT[@]}" "$IMG_A" \
  vllm bench serve --backend vllm --model glm-5-3-fp8 --tokenizer "$MODEL_DIR" --base-url "$BASE" \
    "${DATA[@]}" \
    --max-concurrency "$CON" --num-prompts "$NP" --num-warmups 1 \
    --request-rate inf --ignore-eos --seed 0 \
    --save-result --result-dir /results --result-filename "$NAME.json" \
  | tee "$RESULTS_DIR/recipe_a/$NAME.log"
echo "preemptions during this cell: $(( $(preempt) - p0 ))"
