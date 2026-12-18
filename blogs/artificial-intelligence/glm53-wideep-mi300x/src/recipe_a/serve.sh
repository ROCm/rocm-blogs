#!/bin/bash
# Starts the Recipe A vLLM server in a detached container named glm53-recipe-a.
# Usage: bash src/recipe_a/serve.sh head|peer|single
#   head    DP16 + EP16, ranks 0-7, serves the API on port 30000 (node 1)
#   peer    DP16 + EP16, ranks 8-15, headless (node 2); start it at the same time as head
#   single  DP8 + EP8 on one node (the single-node baseline)
# Optional: MTP=1 adds MTP with 3 draft tokens.
set -euo pipefail
cd "$(dirname "$0")/.." && source ./env.sh && source ./common/detect_nics.sh
ROLE=${1:?head|peer|single}

case "$ROLE" in
  head|peer) DP=16 ;;
  single)    DP=8 ;;
  *) echo "unknown role $ROLE"; exit 1 ;;
esac

CAPTURE='[1,2,4,8,16,24,32,40,48,56,64,80,96,112,128]'
SPEC=()
if [ "${MTP:-0}" = 1 ]; then
  CAPTURE='[1,2,4,8,16,24,32,40,48,56,64,80,96,112,128,160,192,224,256,320,384,448,512]'
  SPEC=( --speculative-config '{"method":"mtp","num_speculative_tokens":3}' )
fi

ARGS=( "$MODEL_DIR"
  --served-model-name glm-5-3-fp8
  --tensor-parallel-size 1
  --data-parallel-size "$DP" --data-parallel-size-local 8
  --enable-expert-parallel --all2all-backend mori_low_latency
  --trust-remote-code --quantization fp8 --kv-cache-dtype fp8
  --max-model-len 139264 --max-num-batched-tokens 8192
  --no-enable-prefix-caching
  --compilation-config "{\"cudagraph_capture_sizes\":$CAPTURE}"
  --no-disable-nccl-for-dp-synchronization
  --gpu-memory-utilization 0.9
  --distributed-timeout-seconds 7200
  --enable-auto-tool-choice --tool-call-parser glm47
  "${SPEC[@]}" )
[ "$DP" = 16 ] && ARGS+=( --data-parallel-address "$HEAD_IP" --data-parallel-rpc-port 29500 )
case "$ROLE" in
  peer) ARGS+=( --headless --data-parallel-start-rank 8 ) ;;
  *)    ARGS+=( --port 30000 ) ;;
esac

mkdir -p "$CACHE_DIR/recipe_a"
docker run -d --name glm53-recipe-a --network host --ipc host --shm-size 128g \
  --device /dev/kfd --device /dev/dri --device /dev/infiniband \
  --group-add video --group-add render --cap-add SYS_PTRACE --cap-add IPC_LOCK \
  --security-opt seccomp=unconfined --ulimit nofile=1048576:1048576 --ulimit memlock=-1 \
  -v "$MODEL_DIR":"$MODEL_DIR":ro -v "$CACHE_DIR/recipe_a":/opt/vllm_cache \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_GCN_ARCH=gfx942 \
  -e VLLM_USE_V2_MODEL_RUNNER=1 -e VLLM_ROCM_USE_AITER=1 -e VLLM_ROCM_USE_AITER_MOE=1 \
  -e VLLM_ROCM_USE_AITER_MLA=1 -e VLLM_ROCM_USE_AITER_FP8BMM=0 -e VLLM_ROCM_USE_AITER_FP4BMM=0 \
  -e HSA_NO_SCRATCH_RECLAIM=1 -e AITER_BATON_TIMEOUT=7200 -e VLLM_ENGINE_READY_TIMEOUT_S=21600 \
  -e VLLM_HANDSHAKE_TIMEOUT_MINS=30 -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=18000 \
  -e MORI_RDMA_DEVICES="$RDMA_NICS" -e NCCL_IB_HCA="$RDMA_NICS" -e NCCL_IB_TIMEOUT=22 -e NCCL_IB_RETRY_CNT=13 \
  -e NCCL_SOCKET_IFNAME="$NET_IFACE" -e GLOO_SOCKET_IFNAME="$NET_IFACE" \
  "$IMG_A" vllm serve "${ARGS[@]}"
echo "started glm53-recipe-a ($ROLE, DP$DP). Follow the log with: docker logs -f glm53-recipe-a"
