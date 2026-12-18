#!/bin/bash
# Starts one Recipe B engine (DP8 + EP8, MoRI-IO WRITE) in a detached container named glm53-recipe-b-<role>.
# Usage: bash src/recipe_b/serve.sh prefill|decode [agentic]
#   prefill   run on $PREFILL_IP: KV producer, eager (no CUDA graphs)
#   decode    run on $DECODE_IP: KV consumer, FULL_AND_PIECEWISE CUDA graphs
#   agentic   128K window, 32 sequences (AgentX runs; default)
# Optional: MTP=0 disables MTP, FLYDSL=0 switches the prefill indexer back to the Triton kernel.
set -euo pipefail
cd "$(dirname "$0")/.." && source ./env.sh && source ./common/detect_nics.sh
ROLE=${1:?prefill|decode}; PROFILE=${2:-agentic}

# Ports: HS and NOTIFY are base ports; DP rank r listens on HS+r and NOTIFY+r.
PROXY_PORT=30001 PING=30002 KV=30003 LPING=30006 SERVE=8100 RPC=30010 HS=30100 NOTIFY=30200

case "$PROFILE" in
  agentic)  MML=131072; SEQS=32; PREFILL_MEM=0.8;  DECODE_MEM=0.8; PREFILL_MNBT=8192 ;;
  *) echo "unknown profile $PROFILE"; exit 1 ;;
esac

case "$ROLE" in
  prefill)
    HOST=$PREFILL_IP; KV_ROLE=kv_producer; A2A=mori_high_throughput; MEM=$PREFILL_MEM
    ROLE_ARGS=( --max-num-batched-tokens "$PREFILL_MNBT"
      --compilation-config '{"cudagraph_mode":"NONE","custom_ops":["+quant_fp8"]}' ) ;;
  decode)
    HOST=$DECODE_IP; KV_ROLE=kv_consumer; A2A=mori_low_latency; MEM=$DECODE_MEM
    ROLE_ARGS=( --max-num-batched-tokens 2048
      --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","custom_ops":["+quant_fp8"]}'
      --cudagraph-capture-sizes 1 2 4 8 16 32 64 128 256 ) ;;
  *) echo "unknown role $ROLE"; exit 1 ;;
esac

SPEC=( --speculative-config '{"method":"mtp","num_speculative_tokens":3}' )
[ "${MTP:-1}" = 0 ] && SPEC=()

KVCFG='{"kv_connector":"MoRIIOConnector","kv_role":"'$KV_ROLE'","kv_port":"'$KV'","kv_connector_extra_config":{"proxy_ip":"'$PREFILL_IP'","proxy_port":"'$PROXY_PORT'","proxy_ping_port":"'$PING'","http_port":"'$SERVE'","local_ping_port":"'$LPING'","handshake_port":"'$HS'","notify_port":"'$NOTIFY'","defer_timeout":1800}}'

C=$CACHE_DIR/recipe_b
mkdir -p "$C"/aiter "$C"/triton "$C"/comgr "$C"/vllm
docker run -d --name "glm53-recipe-b-$ROLE" --network host --ipc host \
  --device /dev/kfd --device /dev/dri --device /dev/infiniband --ulimit memlock=-1 \
  --group-add video --group-add render \
  -v "$MODEL_DIR":"$MODEL_DIR":ro -v "$C":"$C" \
  -e VLLM_ROCM_USE_AITER=1 -e VLLM_GCN_ARCH=gfx942 -e GLM_SKIP_PATCHERS=1 \
  -e VLLM_HANDSHAKE_TIMEOUT_MINS=30 -e TVM_FFI_DISABLE_TORCH_C_DLPACK=1 -e VLLM_ENGINE_READY_TIMEOUT_S=21600 \
  -e AITER_BATON_TIMEOUT=7200 \
  -e VLLM_ROCM_USE_AITER_MOE=1 -e VLLM_ROCM_USE_AITER_MLA=1 -e VLLM_USE_V2_MODEL_RUNNER=1 -e HSA_NO_SCRATCH_RECLAIM=1 \
  -e PYTORCH_HIP_ALLOC_CONF=expandable_segments:False -e MORI_IO_SQ_BACKOFF_TIMEOUT_US=30000000 \
  -e MORI_RDMA_DEVICES="$RDMA_NICS" -e NCCL_IB_HCA="$RDMA_NICS" \
  -e MORI_IB_GID_INDEX="$IB_GID_INDEX" -e NCCL_IB_GID_INDEX="$IB_GID_INDEX" \
  -e NCCL_SOCKET_IFNAME="$NET_IFACE" -e GLOO_SOCKET_IFNAME="$NET_IFACE" -e MORI_SOCKET_IFNAME="$NET_IFACE" \
  -e AITER_JIT_DIR="$C/aiter" -e TRITON_CACHE_DIR="$C/triton" -e COMGR_CACHE_DIR="$C/comgr" -e VLLM_CACHE_ROOT="$C/vllm" \
  -e AITER_FP8_MQA_LOGITS_FLYDSL="${FLYDSL:-1}" \
  "$IMG_B" \
  vllm serve "$MODEL_DIR" -tp 1 --data-parallel-size 8 --data-parallel-size-local 8 \
    --data-parallel-address "$HOST" --data-parallel-rpc-port "$RPC" \
    --enable-expert-parallel --all2all-backend "$A2A" --port "$SERVE" \
    --gpu-memory-utilization "$MEM" --block-size 1 --kv-cache-dtype fp8 --enable-prefix-caching \
    --trust-remote-code --max-model-len "$MML" --max-num-seqs "$SEQS" \
    --distributed-timeout-seconds 7200 \
    "${ROLE_ARGS[@]}" "${SPEC[@]}" \
    --enable-auto-tool-choice --tool-call-parser glm47 --reasoning-parser glm45 \
    --chat-template-content-format string --api-server-count 8 \
    --kv-transfer-config "$KVCFG"
echo "started glm53-recipe-b-$ROLE ($PROFILE, MTP=${MTP:-1}, FLYDSL=${FLYDSL:-1}). Log: docker logs -f glm53-recipe-b-$ROLE"
