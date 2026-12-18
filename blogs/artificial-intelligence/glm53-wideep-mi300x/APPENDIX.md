# Appendix: Reproduce the GLM-5.3-FP8 WideEP Results on AMD Instinct™ MI300X GPU

This appendix reproduces every measurement in the blog
[One Model, Two Service-Level Objectives: Wide Expert Parallelism for GLM-5.3-FP8 on AMD Instinct MI300X](./README.md).
Each step is a command you can copy and paste as is. All the files these commands use are in the
[`src`](https://github.com/ROCm/rocm-blogs/tree/release/blogs/artificial-intelligence/glm53-wideep-mi300x/src) folder on GitHub.

## What You Need

- **Two servers, each with 8 AMD Instinct™ MI300X GPUs.** Bare metal or VMs both work. A VM needs all 8 GPUs and its
RDMA NICs passed through (or exposed as SR-IOV functions). Both recipes span two nodes, so one server cannot
reproduce them.
- **8 RoCEv2 NICs per node** on the same subnet and leaf switch, with a lossless fabric (PFC on). All results in
the blog use 8 NICs per node.
- **Software on each node:** the amdgpu GPU driver (we used 6.14.14) with `rocm-smi`, Docker 20.10 or later, `git`,
`curl`, and `python3`. The ROCm 7.2.3 user space ships inside the Docker images.
Your user must be in the `docker`, `video`, and `render` groups.
- **Disk on each node:** about 760 GB on local NVMe for the model, 100 GB for the two images, and 20 GB for kernel
caches. Loading the model from network storage can take an hour per start.
- **Network access** to Docker Hub, GitHub, and Hugging Face for the builds, the model download, and the AgentX
dataset.

Commands are labeled with where to run them:

- **Both nodes** means run it on node 1 and node 2.
- **Node 1** is the batched-throughput head and the agentic-workload prefill node. **Node 2** is the batched-throughput peer and the agentic-workload
decode node.

## 1. Set Up Each Node

**Both nodes.** Download only this blog's folder from the AMD ROCm blogs repository:

```bash
git clone --depth 1 --filter=blob:none --sparse --branch release https://github.com/ROCm/rocm-blogs.git
cd rocm-blogs && git sparse-checkout set blogs/artificial-intelligence/glm53-wideep-mi300x
cd blogs/artificial-intelligence/glm53-wideep-mi300x
```

**Both nodes.** Edit the paths, control-plane interface, and node IPs in [`src/env.sh`](https://github.com/ROCm/rocm-blogs/blob/release/blogs/artificial-intelligence/glm53-wideep-mi300x/src/env.sh). Use the same
values on both nodes:

```bash
vi src/env.sh
```

**Both nodes.** Load the settings into your shell. Repeat this in every new shell before you run the commands below:

```bash
source src/env.sh
```

**Both nodes.** Download the model weights, about 760 GB. `zai-org/GLM-5.3` is already the FP8 checkpoint; there is
no separate `-FP8` repository. The weights are released under the
[GLM-5.3 License](https://huggingface.co/zai-org/GLM-5.3/blob/main/LICENSE); review its terms before you use them:

```bash
python3 -m venv ~/hf-venv && ~/hf-venv/bin/pip install -U huggingface_hub
~/hf-venv/bin/hf download zai-org/GLM-5.3 --local-dir "$MODEL_DIR"
```

**Both nodes.** Check the node before every launch. The preflight script confirms that the GPUs are idle, that the
hostname resolves to the node's real address, that all 141 model shards are present, and that it detects 8 active
RDMA NICs:

```bash
bash src/common/preflight.sh
```

Continue only when it prints `PREFLIGHT PASS` and `RDMA NICs: count=8`. A hostname that resolves to `127.0.1.1`
breaks the two-node startup, so fix `/etc/hosts` if the check flags it.

## 2. Batched-Throughput Recipe (Recipe A): Colocated DP16 + EP16

### Required Patches and PRs

The batched-throughput image applies three fixes on top of vLLM v0.28.0. The patch scripts are in
[`src/recipe_a`](https://github.com/ROCm/rocm-blogs/tree/release/blogs/artificial-intelligence/glm53-wideep-mi300x/src/recipe_a), and the Dockerfile applies them for you:

- [vLLM #56073](https://github.com/vllm-project/vllm/pull/56073): passes each rank's own routing tensor to MoRI's
combine step, which cross-node DP16 + EP16 needs. Merged upstream, but not in v0.28.0.
- [ROCm/aiter #4365](https://github.com/ROCm/aiter/pull/4365) (open PR): gates the gfx942 FP8 MLA decode kernel to
the page size it supports.
- [ROCm/aiter #5563](https://github.com/ROCm/aiter/pull/5563) (open PR): fixes `__half` build failures in AITER's
just-in-time kernel compilation.

The [single-node GLM-5.3 blog](https://rocm.blogs.amd.com/artificial-intelligence/glm53-mi300x-vllm/README.html)
explains the two AITER fixes in more detail.

Both recipes depend on changes that are not yet merged upstream: ROCm/aiter #4365 and #5563 here, and
vllm-project/router #313 and #243 in the agentic-workload image. Those changes may be revised or not merged, which can
change the results.

### Build the Batched-Throughput Image

**Both nodes.** Build the batched-throughput image: vLLM v0.28.0 with MoRI `42e895472b08`, ROCm/aiter #4365 and #5563, and
vLLM #56073. See [`src/recipe_a/Dockerfile`](https://github.com/ROCm/rocm-blogs/blob/release/blogs/artificial-intelligence/glm53-wideep-mi300x/src/recipe_a/Dockerfile). The build takes 5 to 15 minutes, mostly to
download the base image, and does not need a GPU:

```bash
DOCKER_BUILDKIT=1 docker build -t "$IMG_A" src/recipe_a
```

**Both nodes.** Check that every patch was applied. The output should list MoRI, PR#4365, PR#5563, and vllm#56073:

```bash
docker run --rm "$IMG_A" cat /app/versions.txt
```

### Run the Single-Node Baseline (DP8 + EP8)

**Node 1.** Start DP8 + EP8 on one node. See [`src/recipe_a/serve.sh`](https://github.com/ROCm/rocm-blogs/blob/release/blogs/artificial-intelligence/glm53-wideep-mi300x/src/recipe_a/serve.sh). Each start, including
the two-node start below, takes 20 to 30 minutes:

```bash
bash src/recipe_a/serve.sh single
```

**Node 1.** Wait until the server responds to a real completion request. `/v1/models` answers too early:

```bash
bash src/common/wait_ready.sh http://127.0.0.1:30000 glm-5-3-fp8
```

**Node 1.** Run the correctness gate: a coherent answer, no degenerate output, and 6 of 8 math answers correct.
Benchmark only after it prints `GATE=PASS`:

```bash
bash src/common/correctness_gate.sh http://127.0.0.1:30000 glm-5-3-fp8
```

**Node 1.** Run the six DP8 cells from the blog's tables. Each cell sends one warm-up request, then prints its output
throughput and preemptions; read peak KV-cache use from `vllm:kv_cache_usage_perc` at
`http://127.0.0.1:30000/metrics` while the cell runs. See [`src/recipe_a/bench.sh`](https://github.com/ROCm/rocm-blogs/blob/release/blogs/artificial-intelligence/glm53-wideep-mi300x/src/recipe_a/bench.sh). The
32k/8k cells take 25 to 40 minutes each, and the 96k/32k cells up to 3 hours each:

```bash
for c in 64 128 256; do bash src/recipe_a/bench.sh 32768 8192 $c; done
for c in 64 128 256; do bash src/recipe_a/bench.sh 98304 32768 $c; done
```

**Node 1.** Stop the server:

```bash
docker rm -f glm53-recipe-a
```

### Run the Batched-Throughput Recipe (DP16 + EP16 on Two Nodes)

The flags that matter most in [`src/recipe_a/serve.sh`](https://github.com/ROCm/rocm-blogs/blob/release/blogs/artificial-intelligence/glm53-wideep-mi300x/src/recipe_a/serve.sh):

| Setting | Why |
| --- | --- |
| `--all2all-backend mori_low_latency` | Routes each token only to the GPUs that hold its experts. |
| `--max-model-len 139264` | A 96k + 32k request needs 131,072 tokens; vLLM counts prompt plus output against this limit. |
| `--no-disable-nccl-for-dp-synchronization` | Moves the data-parallel sync to NCCL; with the Gloo default, the first batch hung in our runs. |
| `cudagraph_capture_sizes` up to 128 | Each GPU decodes at most 128 requests here; fewer sizes mean a much faster startup. |
| `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=18000` (env) | Prevents timeouts on 96k-input requests. |

**Node 1 and node 2 at the same time.** Start the head on node 1 and the peer on node 2 within a minute of each other.
A sequential start fails with `DistStoreError`:

```bash
bash src/recipe_a/serve.sh head    # node 1
bash src/recipe_a/serve.sh peer    # node 2
```

**Node 1.** Wait for the server, then run the correctness gate:

```bash
bash src/common/wait_ready.sh http://127.0.0.1:30000 glm-5-3-fp8
bash src/common/correctness_gate.sh http://127.0.0.1:30000 glm-5-3-fp8
```

**Node 1.** Run the six DP16 cells from the blog's tables and Figure 3:

```bash
for c in 256 512 1024; do bash src/recipe_a/bench.sh 32768 8192 $c; done
for c in 128 256 512; do bash src/recipe_a/bench.sh 98304 32768 $c; done
```

**Both nodes.** Stop the servers:

```bash
docker rm -f glm53-recipe-a
```

The "two DP8 servers" numbers in the blog are the DP8 baseline doubled. Divide output throughput by 8 (DP8) or
16 (DP16) for the per-GPU values.

### MTP in the Batched-Throughput Recipe

The blog's MTP section compares this recipe with and without MTP. Those runs used DP16 + EP16 on the
batched-throughput image, with `MTP=1` on both nodes (3 draft tokens) for the MTP side. Instead of random prompts,
which make draft acceptance meaningless, they sent real-text prompts. Each prompt packs whole conversations from the
[ShareGPT dataset](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered)
(`ShareGPT_V3_unfiltered_cleaned_split.json`) up to 32,768 or 98,304 input tokens.

| Shape   | Concurrency | Without MTP | With MTP    | Change | Draft acceptance |
| ------- | ----------- | ----------- | ----------- | ------ | ---------------- |
| 96k/32k | 128         | 1,566 tok/s | 2,516 tok/s | 1.61×  | 52%              |
| 96k/32k | 256         | 2,395 tok/s | 2,621 tok/s | 1.09×  | 49%              |
| 96k/32k | 512         | 2,574 tok/s | 1,655 tok/s | 0.64×  | 50%              |
| 32k/8k  | 256         | 2,503 tok/s | 1,941 tok/s | 0.78×  | 49%              |
| 32k/8k  | 512         | 3,741 tok/s | 2,661 tok/s | 0.71×  | 49%              |

Comparing each shape's peak: 0.71× at 32k/8k (both at concurrency 512) and 1.02× at 96k/32k (2,621 tok/s with MTP
at concurrency 256 against 2,574 tok/s without at 512).

**Node 1.** Build the prompt files once. See
[`src/recipe_a/build_text_prompts.py`](https://github.com/ROCm/rocm-blogs/blob/release/blogs/artificial-intelligence/glm53-wideep-mi300x/src/recipe_a/build_text_prompts.py):

```bash
mkdir -p "$RESULTS_DIR/prompts"
curl -L -o "$RESULTS_DIR/prompts/ShareGPT_V3_unfiltered_cleaned_split.json" \
  https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json
docker run --rm -v "$PWD/src":/src:ro -v "$RESULTS_DIR/prompts":/prompts -v "$MODEL_DIR":"$MODEL_DIR":ro "$IMG_A" \
  python3 /src/recipe_a/build_text_prompts.py /prompts/ShareGPT_V3_unfiltered_cleaned_split.json "$MODEL_DIR" \
  /prompts 32768:1040 98304:520
```

**Node 1 and node 2 at the same time.** Start DP16 + EP16 with MTP, then wait and gate as above:

```bash
MTP=1 bash src/recipe_a/serve.sh head    # node 1
MTP=1 bash src/recipe_a/serve.sh peer    # node 2
```

**Node 1.** Run the MTP cells with the real-text prompts. For the "without MTP" column, restart both nodes without
`MTP=1` and run the same commands with `TAG=nomtp`, so the results do not overwrite each other:

```bash
for c in 128 256 512; do
  TAG=mtp PROMPTS="$RESULTS_DIR/prompts/sharegpt_isl98304_n520.jsonl" bash src/recipe_a/bench.sh 98304 32768 $c
done
for c in 256 512; do
  TAG=mtp PROMPTS="$RESULTS_DIR/prompts/sharegpt_isl32768_n1040.jsonl" bash src/recipe_a/bench.sh 32768 8192 $c
done
```

The benchmark log reports draft acceptance under `Speculative Decoding`.

## 3. Agentic-Workload Recipe (Recipe B): Disaggregated DP8 + EP8

### Build the Agentic-Workload Image

**Both nodes.** Build the agentic-workload image: vLLM v0.27.1 with the WideEP and MoRI-IO fixes, vLLM #55053, the router
v0.1.15 with the session-affinity patch, the FlyDSL indexer kernel, and the AgentX harness. See
[`src/recipe_b/Dockerfile`](https://github.com/ROCm/rocm-blogs/blob/release/blogs/artificial-intelligence/glm53-wideep-mi300x/src/recipe_b/Dockerfile) and [`src/recipe_b/patches`](https://github.com/ROCm/rocm-blogs/tree/release/blogs/artificial-intelligence/glm53-wideep-mi300x/src/recipe_b/patches). The
build takes about 20 minutes:

```bash
DOCKER_BUILDKIT=1 docker build -t "$IMG_B" src/recipe_b
```

**Both nodes.** Check the build. The output should include the router session-affinity patch and the AgentX harness:

```bash
docker run --rm "$IMG_B" bash -lc 'grep -E "APPLIED|VLLM_ROUTER_REF" /app/versions.txt'
```

### Start the Agentic-Workload Recipe

**Node 1.** Start the prefill engine: DP8 + EP8, KV producer, MTP with 3 draft tokens, FlyDSL on. See
[`src/recipe_b/serve.sh`](https://github.com/ROCm/rocm-blogs/blob/release/blogs/artificial-intelligence/glm53-wideep-mi300x/src/recipe_b/serve.sh). The first start compiles kernels and can take about an hour;
later starts take about 6 minutes:

```bash
bash src/recipe_b/serve.sh prefill
```

**Node 2.** Start the decode engine: DP8 + EP8, KV consumer, `FULL_AND_PIECEWISE` CUDA graphs:

```bash
bash src/recipe_b/serve.sh decode
```

**Node 1.** Start the router with session affinity. See [`src/recipe_b/router.sh`](https://github.com/ROCm/rocm-blogs/blob/release/blogs/artificial-intelligence/glm53-wideep-mi300x/src/recipe_b/router.sh):

```bash
bash src/recipe_b/router.sh affinity
```

**Node 1.** Wait for the full path (router, prefill, KV transfer, decode), then run the correctness gate through
the router:

```bash
bash src/common/wait_ready.sh http://127.0.0.1:30000 "$MODEL_DIR"
bash src/common/correctness_gate.sh http://127.0.0.1:30000 "$MODEL_DIR"
```

### Run the AgentX Benchmark

**Node 1.** Replay the SemiAnalysis agentic traces at concurrency 2, 4, and 8 for 900 s each. With setup and warm-up,
the three runs take about 80 minutes. The first run downloads the dataset. See
[`src/recipe_b/run_agentx.sh`](https://github.com/ROCm/rocm-blogs/blob/release/blogs/artificial-intelligence/glm53-wideep-mi300x/src/recipe_b/run_agentx.sh) and its config
[`agentx_inferencex_c248_900s.yaml`](https://github.com/ROCm/rocm-blogs/blob/release/blogs/artificial-intelligence/glm53-wideep-mi300x/src/recipe_b/agentx_inferencex_c248_900s.yaml):

```bash
bash src/recipe_b/run_agentx.sh baseline
```

**Node 1.** Print the results table: TTFT P50 and P90, per-user and total output speed, prefix-cache hit, and errors:

```bash
python3 src/recipe_b/summarize_agentx.py "$RESULTS_DIR/recipe_b/baseline"
```

Compare it with the agentic-workload results table in the blog; all agentic-workload numbers there were measured with these scripts.

**Both nodes.** Stop everything before the next run, so each run starts with an empty prefix cache. Wait about 30
seconds for GPU memory to be freed before the next preflight:

```bash
docker rm -f glm53-recipe-b-router glm53-recipe-b-prefill   # node 1
docker rm -f glm53-recipe-b-decode                          # node 2
```

### Run the Comparisons

Each comparison changes one setting. Start the servers as shown, wait and gate as above, run AgentX with a new label,
summarize, and stop everything.

**Session affinity off** (the session-affinity table and Figure 4). Same engines, round-robin router:

```bash
bash src/recipe_b/serve.sh prefill               # node 1
bash src/recipe_b/serve.sh decode                # node 2
bash src/recipe_b/router.sh roundrobin           # node 1
bash src/recipe_b/run_agentx.sh affinity_off     # node 1, after wait_ready and the gate
python3 src/recipe_b/summarize_agentx.py "$RESULTS_DIR/recipe_b/affinity_off"
```

**MTP off** (the MTP table and Figure 5). Both engines without MTP:

```bash
MTP=0 bash src/recipe_b/serve.sh prefill         # node 1
MTP=0 bash src/recipe_b/serve.sh decode          # node 2
bash src/recipe_b/router.sh affinity             # node 1
bash src/recipe_b/run_agentx.sh mtp_off          # node 1, after wait_ready and the gate
python3 src/recipe_b/summarize_agentx.py "$RESULTS_DIR/recipe_b/mtp_off"
```

## 4. Troubleshooting

- `DistStoreError` **or a hang at startup (batched-throughput recipe).** Start the head and peer together, and check that
`HEAD_IP` is node 1's address on `$NET_IFACE`.
- `RuntimeError: no active RDMA device` **(agentic-workload recipe).** The container cannot see the NICs. Rerun
`bash src/common/preflight.sh` and check the RoCE ports are `ACTIVE`.
- **A restart hangs during kernel compilation.** A killed run can leave stale AITER lock files. Stop the containers,
then remove the lock files from the cache with the image you built (`$IMG_A` or `$IMG_B`): `docker run --rm -v "$CACHE_DIR":/c --entrypoint bash "$IMG_B" -c 'find /c -name "lock*" -delete'`.
- `TimeoutError: Timed out waiting for engine core processes to start` **(agentic-workload recipe).** The first start
ran out of time, usually because the model loads from slow storage. Move the model to local NVMe, stop the
containers, and start again; compiled kernels are cached, so the next start is faster.
- **Wrong rendezvous address (batched-throughput recipe).** A node that resolves its own hostname to `127.0.1.1`
breaks the data-parallel rendezvous. Fix `/etc/hosts`; `preflight.sh` checks this.
- **A server looks ready but cannot serve.** `/v1/models` answers before the engine can serve. Use `wait_ready.sh`,
which sends a real completion request.
- **No preemptions in the log.** vLLM may not log them. Read `vllm:num_preemptions_total` from `/metrics`.
- **Disaggregated decode stalls under load (agentic-workload recipe).** Past the decode node's KV-resident
capacity, KV transfers time out and decode can stall. Lower the concurrency.
- **Prefix-cache hit near 0% with affinity on.** The client is not sending a stable `X-Session-ID`. Use
`run_agentx.sh`, which sets it for every conversation.
