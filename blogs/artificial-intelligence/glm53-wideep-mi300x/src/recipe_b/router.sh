#!/bin/bash
# Starts the Recipe B router on the prefill node (port 30000) in a detached container named glm53-recipe-b-router.
# Usage: bash src/recipe_b/router.sh [affinity|roundrobin]
#   affinity    consistent_hash on X-Session-ID across all 8 prefill ranks (Recipe B; default)
#   roundrobin  session affinity off: each turn goes to the next prefill rank
set -euo pipefail
cd "$(dirname "$0")/.." && source ./env.sh
MODE=${1:-affinity}
SERVE=8100 PING=30002

case "$MODE" in
  affinity)   POLICY="--policy consistent_hash --prefill-policy consistent_hash --decode-policy round_robin"; LOAD_AWARE=1 ;;
  roundrobin) POLICY="--policy round_robin --prefill-policy round_robin --decode-policy round_robin"; LOAD_AWARE=0 ;;
  *) echo "unknown mode $MODE"; exit 1 ;;
esac

docker run -d --name glm53-recipe-b-router --network host "$IMG_B" \
  bash -lc "PREFILL_LOAD_AWARE=$LOAD_AWARE vllm-router --host 0.0.0.0 --port 30000 \
    --vllm-pd-disaggregation --kv-connector moriio \
    --prefill http://$PREFILL_IP:$SERVE --decode http://$DECODE_IP:$SERVE \
    --vllm-discovery-address 0.0.0.0:$PING \
    --intra-node-data-parallel-size 8 \
    $POLICY --prometheus-port 29000"
echo "started glm53-recipe-b-router ($MODE). Log: docker logs -f glm53-recipe-b-router"
