# Settings shared by every script in src/. Edit the values once, copy the same file to every node,
# and `source src/env.sh` in each shell before running a command from the appendix.

# Paths on each node. Put the model on local NVMe: loading it from network storage can take an hour.
export MODEL_DIR=/data/models/GLM-5.3-FP8       # zai-org/GLM-5.3 FP8 weights (141 safetensors shards)
export CACHE_DIR=/data/glm53-cache              # persistent AITER/Triton/vLLM JIT caches
export RESULTS_DIR=/data/glm53-results          # benchmark output

# Control-plane network: the interface that carries the node IPs below.
export NET_IFACE=eth0

# Every number in the blog was measured with 8 RDMA NICs per node.
export EXPECTED_NICS=8

# Recipe A (colocated DP16 + EP16): node 1 is the head, node 2 the peer.
export HEAD_IP=10.0.0.1                         # node 1's address on $NET_IFACE

# Recipe B (disaggregated DP8 + EP8): one prefill node and one decode node. Recipe B does not use HEAD_IP.
export PREFILL_IP=10.0.0.1                      # node 1's address on $NET_IFACE
export DECODE_IP=10.0.0.2                       # node 2's address on $NET_IFACE

# Image tags produced by the two Dockerfiles.
export IMG_A=glm53-wideep-recipe-a:latest
export IMG_B=glm53-wideep-recipe-b:latest
