#!/bin/bash
# Correctness gate: run it before every benchmark. Multi-node expert parallelism can serve fast but wrong.
# Checks a coherent answer, no degenerate token-0 output, and 6 of 8 grade-school math answers.
# Usage: bash src/common/correctness_gate.sh <base_url> <model_name>
set -u
BASE=$1; MODEL=$2; DIR=$(dirname "$0")

P=$(curl -s -m 600 "$BASE/v1/chat/completions" -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"What is the capital of France? Answer in one short sentence.\"}],\"max_tokens\":512,\"temperature\":0}")
printf '%s' "$P" | grep -qi paris && PARIS=PASS || PARIS=FAIL

T=$(curl -s -m 120 "$BASE/v1/completions" -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL\",\"prompt\":\"The quick brown fox jumps over the lazy\",\"max_tokens\":48,\"temperature\":0}")
printf '%s' "$T" | grep -qE '!!!!' && TOKEN0=FAIL || TOKEN0=PASS

GATE_URL="$BASE/v1/chat/completions" GATE_MODEL="$MODEL" python3 "$DIR/gsm8k_probe.py" && GSM8K=PASS || GSM8K=FAIL

echo "PARIS=$PARIS TOKEN0=$TOKEN0 GSM8K=$GSM8K"
[ "$PARIS$TOKEN0$GSM8K" = PASSPASSPASS ] && echo "GATE=PASS" || { echo "GATE=FAIL: do not benchmark this server"; exit 1; }
