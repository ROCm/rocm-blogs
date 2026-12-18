#!/bin/bash
# Runs the AgentX suite (ROCm/MAD scripts/common, bundled in the Recipe B image at /opt/MAD) against the router.
# Each concurrency point (2, 4, 8) runs for 900 s; expect about 1 hour after the servers are ready.
# Results: $RESULTS_DIR/recipe_b/<label>/inferencex_preset/conc{2,4,8}/
# Usage (on the prefill node): bash src/recipe_b/run_agentx.sh <label>
set -euo pipefail
cd "$(dirname "$0")/.." && source ./env.sh
LABEL=${1:?label, e.g. baseline}
OUT=$RESULTS_DIR/recipe_b/$LABEL
mkdir -p "$OUT" "$CACHE_DIR/hf_home"

docker run --rm --network host \
  -v "$MODEL_DIR":"$MODEL_DIR":ro -v "$OUT":/results -v "$CACHE_DIR/hf_home":/hf_home \
  -v "$PWD/recipe_b/agentx_inferencex_c248_900s.yaml":/opt/agentx_cfg.yaml:ro \
  "$IMG_B" bash -lc "
    export AGENTX_DIR=/opt/MAD/scripts/common/agentx AGENTIC_LIB=/opt/MAD/scripts/common/agentic_lib.sh
    export AGENTIC_CONFIG=/opt/agentx_cfg.yaml AGENTIC_WORKLOAD=inferencex_preset AGENTIC_CONC='2 4 8' DURATION=900
    export MAX_MODEL_LEN=131072 AGENTIC_HF_ISL_TAIL=131072
    export AGENTIC_PORT=30000 AGENTIC_SERVER_METRICS=127.0.0.1:8100 MODEL=$MODEL_DIR
    export AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID=1
    export AGENTIC_WARMUP_GRACE_PERIOD=1800 AGENTIC_ROUTER_READY_TIMEOUT=900
    export AGENTIC_ALLOW_UV_INSTALL=1 INFMAX_WS=/opt/InferenceX HF_HOME=/hf_home HF_HUB_ENABLE_HF_TRANSFER=0
    export RESULT_DIR=/results
    bash /opt/MAD/scripts/common/benchmark_agentic_suite.sh"
echo "results in $OUT"
