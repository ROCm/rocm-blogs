---
blogpost: true
blog_title: "Triton Inference Server 26.10 on AMD Instinct™ MI355X GPU: ViT-B/16 Benchmarks Against NVIDIA® B200 and GB300"
date: 18 Dec 2026
author: 'Satya Jandhyala, Nima Poulad, Yao Liu, Phani Vaddadi, Vish Vadlamani'
thumbnail: 'triton-inference-server-r26-10-thumbnail.jpg'
tags: AI/ML, Serving, Benchmarking, Performance, Computer Vision, PyTorch
category: Applications & models
target_audience: AI developers, MLOps engineers, and performance engineers
key_value_propositions: Benchmark ViT-B/16 on Triton Inference Server 26.10 with AMD Instinct MI355X against NVIDIA B200 and GB300, and reproduce every result with the included scripts.
language: English
myst:
    html_meta:
        "author": "Satya Jandhyala, Nima Poulad, Yao Liu, Phani Vaddadi, Vish Vadlamani"
        "description lang=en": "Benchmark ViT-B/16 on Triton Inference Server 26.10 on AMD Instinct MI355X against NVIDIA B200 and GB300, with steps to reproduce."
        "keywords": "Triton Inference Server, ROCm, AMD Instinct, MI355X, ViT-B/16, PyTorch, Inference Benchmark"
        "property=og:locale": "en_US"
        "vertical": "AI"
        "amd_category": "Developer Resources"
        "amd_asset_type": "Blog"
        "amd_technical_blog_type": "Benchmarks and Testing"
        "amd_blog_hardware_platforms": "Instinct GPUs"
        "amd_blog_development_tools": "ROCm Software"
        "amd_blog_applications": "AI Inference"
        "amd_blog_topic_categories": "AI & Intelligent Systems"
        "amd_blog_authors": "Satya Jandhyala, Nima Poulad, Yao Liu, Phani Vaddadi, Vish Vadlamani"
---

<!---
Copyright (c) 2026 Advanced Micro Devices, Inc. (AMD)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
--->

# Triton Inference Server 26.10 on AMD Instinct™ MI355X GPU: ViT-B/16 Benchmarks Against NVIDIA® B200 and GB300

A previous AMD ROCm blog post, ["Serving CTR Recommendation Models with Triton Inference Server using the ONNX Runtime Backend"](https://rocm.blogs.amd.com/artificial-intelligence/triton-inference-server/README.html), covered the Open Neural Network Exchange (ONNX) Runtime and Python backends in the ROCm build of Triton Inference Server, aligned with upstream release 25.12. The ROCm 10.2.0 release updates that build to upstream release **26.10** (Triton Inference Server upstream version 2.74.0).

Triton Inference Server 26.10 in ROCm 10.2.0 is delivered as a Debian 12 container image and supports AMD Instinct™ MI350X and MI355X GPUs (`gfx950`) and MI300X and MI325X GPUs (`gfx942`). The measurements in this post use MI355X. This post benchmarks the Vision Transformer (ViT) model ViT-B/16 on AMD Instinct MI355X against NVIDIA® B200 and GB300 using the PyTorch backend. For a ResNet-50 setup with the ONNX Runtime backend using the MIGraphX execution provider on AMD GPUs, see [From Build to Benchmark: ONNX Model Serving with Triton Inference Server on AMD GPUs](https://rocm.blogs.amd.com/software-tools-optimization/triton-server-onnx/README.html).

In this post, you will:

- See how the ROCm build of Triton Inference Server 26.10 performs on the open-source ViT-B/16 vision model (torchvision) served through the **PyTorch** backend.
- Compare throughput at **concurrency levels 8, 32, and 128** for the AMD Instinct MI355X against the NVIDIA B200 and GB300.
- **Reproduce every number** with the scripts and model details in the appendices.

## Triton Inference Server 26.10 on ROCm 10.2.0

The ROCm build of Triton Inference Server 26.10 used in this post comes from the `release/r26.10.amd0` branch.

- The container image is based on **Debian 12** and runs on any Linux host with Docker and the AMD ROCm driver.
- The server version is Triton Inference Server `2.74.0`, which is also bundled in the NVIDIA `nvcr.io/nvidia/tritonserver:26.10-py3` container.
- The **PyTorch (LibTorch)** backend is PyTorch 2.14.0+rocm10.2.0 and serves TorchScript models.
- The image also includes the **ONNX Runtime** (1.29.0), **Python** (3.12.7), and **TensorFlow** (2.23.0) backends. The benchmarks in this post do not use them.
- Supported GPUs are AMD Instinct MI350X and MI355X GPUs (`gfx950`), along with MI300X and MI325X GPUs (`gfx942`).

## Benchmark Methodology

### Model

ViT-B/16 is an open-source [torchvision](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.vit_b_16.html) model<sup>[1](#footnote-1)</sup> with pretrained ImageNet weights, served with dynamic batching and a maximum batch size of 128. The model name in Triton is the name of the model's directory in the model repository, and it is the name used in inference requests. See the [Triton model repository documentation](https://github.com/triton-inference-server/server/blob/main/docs/user_guide/model_repository.md).

| Model name in Triton | Model                  | Backend | Input           |
| -------------------- | ---------------------- | ------- | --------------- |
| `vit_b_16_pytorch`   | ViT-B/16 (TorchScript) | PyTorch | 3x224x224, FP32 |

### Hardware and Software

All runs use a single GPU per system.<sup>[3](#footnote-3)</sup>

|                         | AMD Instinct MI355X                                                                         | NVIDIA B200                                     | NVIDIA GB300                                                   |
| ----------------------- | ------------------------------------------------------------------------------------------- | ----------------------------------------------- | -------------------------------------------------------------- |
| GPU architecture        | AMD CDNA 4 (`gfx950`)                                                                       | Blackwell (`sm_100`)                            | Blackwell Ultra (`sm_103`)                                     |
| GPUs in the system      | 8                                                                                           | 8                                               | 4                                                              |
| GPUs used               | 1                                                                                           | 1                                               | 1                                                              |
| Triton Inference Server | 2.74.0 (ROCm build)                                                                         | 2.74.0, `nvcr.io/nvidia/tritonserver:26.10-py3` | 2.74.0, `nvcr.io/nvidia/tritonserver:26.10-py3`                |
| Container image         | Triton Inference Server 26.10 ROCm image, see [Additional Resources](#additional-resources) | `nvcr.io/nvidia/tritonserver:26.10-py3`         | `nvcr.io/nvidia/tritonserver:26.10-py3`                        |
| GPU driver              | 6.14.14 (amdgpu)                                                                            | 580.126.09                                      | 595.58.03                                                      |
| Server platform         | Supermicro AS -4126GS-NMR-LCC                                                               | QEMU virtual machine                            | Supermicro ARS-121GL-NB3-LCC-R1                                |
| CPU                     | 2 × AMD EPYC 9575F (64 cores each, 256 threads)                                             | AMD EPYC 9575F, 240 threads                     | 2 × NVIDIA Grace (ARM Neoverse-V2, 72 cores each, 144 threads) |
| Memory                  | 3,023 GiB                                                                                   | 1,339 GiB                                       | 957 GiB                                                        |
| OS and kernel           | Ubuntu 22.04.2 LTS, kernel 5.15.0-70-generic                                                | Ubuntu 24.04.4 LTS, kernel 6.17.0-19-generic    | Ubuntu 24.04.4 LTS, kernel 6.14.0-1013-nvidia-64k              |
| ROCm version            | 7.0.0 (host); ROCm 10.2.0 container build                                                   | n/a                                             | n/a                                                            |
| CUDA version            | n/a                                                                                         | 13.4.3 (26.10 image)                            | 13.4.3 (26.10 image)                                           |
| PyTorch version         | 2.14.0+rocm10.2.0 (26.10 image)                                                             | 2.15.0a0+875d815502 (26.10 image)               | 2.15.0a0+875d815502 (26.10 image)                              |

### Load Generation and Metrics

Load was generated with `perf_analyzer` from the Triton Inference Server SDK container, over HTTP, using zero-filled input data. Two sweeps were run for the model:

- **Batch sweep:** batch sizes 1, 2, 4, 8, 16, 32, 64, and 128 with a concurrency of 1.
- **Concurrency sweep:** concurrency levels 1, 2, 4, 8, 16, 32, 64, and 128 with a batch size of 1.

Each point was run for three trials with 15-second measurement windows, and the median of the trials is reported. The main metric is **throughput** in inferences per second (inf/s), where a request with batch size *b* counts as *b* inferences. The table below reports concurrency 8, 32, and 128. The complete concurrency and batch sweeps are in [Appendix F](#appendix-f-full-sweep-results).

**Note on the concurrency sweep:** each request carries one image. Triton's dynamic batcher combines concurrent requests into larger batches on the server, limited by the configured `max_queue_delay_microseconds`. The batch size is capped by the concurrency level and by the server maximum of 128, so throughput at higher concurrency reflects server-side batching.

In all comparisons below<sup>[2](#footnote-2)</sup>, the ratio is the AMD throughput divided by the NVIDIA throughput. A ratio above 1.00x means the AMD GPU is faster, and a ratio below 1.00x means the NVIDIA GPU is faster.

## AMD Instinct MI355X vs NVIDIA B200 and GB300

This section compares the ViT-B/16 throughput on the AMD Instinct MI355X with the the throughput on NVIDIA B200 and GB300, first as a chart and then as a table.

The chart (Figure 1, below) compares AMD Instinct MI355X (red) with NVIDIA B200 (light green) and GB300 (dark green) at concurrency 8, 32, and 128. Higher bars are better.

![ViT-B/16 PyTorch throughput on MI355X, B200, and GB300](images/throughput-mi355x-vs-b200-gb300-vit-b-16-pytorch.png)\
*Figure 1. ViT-B/16 PyTorch throughput, AMD Instinct MI355X vs NVIDIA B200 and GB300, at concurrency 8, 32, and 128 with batch size 1. Each bar is labeled with throughput in inferences per second. The percentage on each B200 or GB300 bar is that GPU’s throughput as a percentage of the MI355X’s throughput at the same concurrency.*

### Detailed Results for ViT-B/16

The following table lists the PyTorch backend throughput from the concurrency sweep at batch size 1.

| Concurrency | MI355X (inf/s) | B200 (inf/s) | MI355X / B200 | GB300 (inf/s) | MI355X / GB300 |
| ----------- | -------------- | ------------ | ------------- | ------------- | -------------- |
| 8           | 1,429.4        | 697.6        | 2.05x         | 774.7         | 1.84x          |
| 32          | 2,129.6        | 1,040.2      | 2.05x         | 1,173.2       | 1.82x          |
| 128         | 2,525.3        | 1,198.8      | 2.11x         | 1,292.4       | 1.95x          |

At concurrency 8, the MI355X reaches 1,429.4 inf/s, 2.05x the B200 (697.6 inf/s) and 1.84x the GB300 (774.7 inf/s). At concurrency 32, it reaches 2,129.6 inf/s, 2.05x the B200 (1,040.2 inf/s) and 1.82x the GB300 (1,173.2 inf/s). At concurrency 128, it reaches 2,525.3 inf/s, 2.11x the B200 (1,198.8 inf/s) and 1.95x the GB300 (1,292.4 inf/s).

## Reproducing the Results

The model comes from a public source ([Appendix A](#appendix-a-model-sources-and-details)). [Appendix B](#appendix-b-model-export-script) exports the model and writes the Triton configuration, [Appendix D](#appendix-d-sweep-script) runs the sweeps, and [Appendix E](#appendix-e-summary-script) summarizes the results. Start the server with the `docker run` commands in [Appendix C](#appendix-c-starting-the-triton-inference-server).

### Prerequisites

Before you start, make sure that you have the following:

- Linux with Docker, and permission to run `docker`. The ROCm 10.2.0 build of Triton Inference Server runs on Debian 12 inside the container, so the container OS does not need to match the host OS.
- **AMD:** a Linux host with the AMD ROCm driver and `/dev/kfd` and `/dev/dri` visible, and the ROCm build of Triton Inference Server 26.10 installed as described in [Additional Resources](#additional-resources).
- **NVIDIA:** the NVIDIA driver and the NVIDIA Container Toolkit (`docker run --gpus` must work). The images `nvcr.io/nvidia/tritonserver:26.10-py3` and `nvcr.io/nvidia/tritonserver:26.10-py3-sdk` are pulled from the NVIDIA GPU Cloud (NGC) catalog.
- Python 3.12 on the host. Alternatively, use the `python:3.12-slim` Docker container to export the model in Step 1. The export needs `torch` and `torchvision`, and it does not use a GPU.
- Internet access to pull the images and download the pretrained weights from `download.pytorch.org`.
- A GPU with no other workload during the run.

### Step 1: Export the Model

Save the scripts from the appendices as `export_models.py`, `run_sweep.py`, and `summarize.py` in one directory. Then download the public ViT-B/16 weights and export the model into a Triton model repository. The same model file and `config.pbtxt` are used on every GPU.

```bash
python3.12 -m venv venv && . venv/bin/activate
pip install 'torch==2.15.*' 'torchvision==0.29.*' --index-url https://download.pytorch.org/whl/cpu

python3 export_models.py weights --out model_repository
```

If you prefer not to install PyTorch on the host, or your host Python is not 3.12, run the export in a container instead:

```bash
docker run --rm --user $(id -u):$(id -g) -e HOME=/tmp -v $PWD:/work -w /work python:3.12-slim bash -c \
  "pip install --user -q --no-warn-script-location 'torch==2.15.*' 'torchvision==0.29.*' --index-url https://download.pytorch.org/whl/cpu \
   && python export_models.py weights --out model_repository"
```

The script writes `model_repository/vit_b_16_pytorch/1/model.pt` (TorchScript). On a machine without internet access, add `--random-weights` to build the same architecture with random weights. This is not a substitute for the pretrained weights in an accuracy test, but a dense vision model like this takes the same time to run with any weight values.

### Step 2: Write the Triton Configuration

The same `config.pbtxt` is used on AMD and NVIDIA GPUs. It serves ViT-B/16 with the PyTorch backend on one GPU. The `configs` command needs only the Python standard library, so run it on the host even if you exported the weights in the container above:

```bash
python3 export_models.py configs --out model_repository
```

### Step 3: Start the Server

Start Triton Inference Server with the `docker run` command for your platform in [Appendix C](#appendix-c-starting-the-triton-inference-server), and wait until the model reports `READY`.

### Step 4: Run the Sweeps

`run_sweep.py` runs `perf_analyzer` from the Triton Inference Server SDK container against the running server. It sweeps batch size (concurrency 1) and concurrency (batch size 1) for the model, with three trials per point and 15-second windows. Each run writes `results/<label>/<timestamp>__<label>/results.csv` and `perf_analyzer.log`.

Run the sweep once on each machine, after the server from Step 3 is `READY` on that machine. Use the command that matches the GPU in that machine.

On the AMD Instinct MI355X machine:

```bash
python3 run_sweep.py --label amd-MI355X
```

On the NVIDIA B200 machine:

```bash
python3 run_sweep.py --label nvidia-B200
```

On the NVIDIA GB300 machine:

```bash
python3 run_sweep.py --label nvidia-GB300
```

Stop the server when a run is finished (`docker rm -f tis_bench`).

### Step 5: Compare the Results

Copy the `results/<label>/` folders from all machines into one directory, then run:

```bash
python3 summarize.py results --baseline amd-MI355X --csv aggregate.csv
```

The report uses the newest run of each label and the median of the valid trials for each point. The `x` columns give each GPU's throughput relative to the baseline label, so with `--baseline amd-MI355X` a value below 1.00 means the MI355X is faster. These `x` values are the inverse of the MI355X / NVIDIA ratios in the tables above. Add `--model vit_b_16_pytorch` (repeatable) to limit the report to a model, and `--kind batch` or `--kind concurrency` to select a sweep.

### Reproduce a Single Point with `perf_analyzer`

To spot-check one point against a running server, run `perf_analyzer` from the SDK container. For example, ViT-B/16 at batch size 16 and concurrency 1:

```bash
docker run --rm --network=host --cap-add=SYS_PTRACE \
    nvcr.io/nvidia/tritonserver:26.10-py3-sdk \
    perf_analyzer -u localhost:8000 -m vit_b_16_pytorch -i http \
        --input-data zero --measurement-interval=15000 \
        --concurrency-range 1 -b 16
```

For concurrency 4 and batch size 1:

```bash
docker run --rm --network=host --cap-add=SYS_PTRACE \
    nvcr.io/nvidia/tritonserver:26.10-py3-sdk \
    perf_analyzer -u localhost:8000 -m vit_b_16_pytorch -i http \
        --input-data zero --measurement-interval=15000 \
        --concurrency-range 4 -b 1
```

### Notes for Matching These Results

Keep the following in mind when you compare your results with the results in this post:

- The ROCm server environment variables used for the results are listed in [Appendix C](#appendix-c-starting-the-triton-inference-server).
- The model export uses the PyTorch installed on the host, or the one in `python:3.12-slim`. That PyTorch is separate from the one inside the Triton container, and the two may differ. The post's export was checked with PyTorch 2.15 and torchvision 0.29 CPU wheels. The ROCm container loads the exported TorchScript file with its bundled PyTorch 2.14.0+rocm10.2.0, and the NVIDIA 26.10 image loads the same file with the PyTorch build bundled in that image. Other export versions may produce a slightly different exported graph.

## Summary

In this blog, you explored the ROCm 10.2 build of Triton Inference Server 26.10 (version 2.74.0) on AMD Instinct MI355X and compared its ViT-B/16 PyTorch backend throughput against NVIDIA B200 and GB300. At the highlighted concurrency levels of 8, 32, and 128, MI355X delivers 2.05x to 2.11x higher throughput than B200 and 1.82x to 1.95x higher throughput than GB300.

MI355X is also faster at every other concurrency level and batch size tested. At concurrency 1, 2, 4, 16, and 64, the ratios range from 1.53x to 2.17x against B200 and from 1.51x to 1.88x against GB300. Across the batch sweep (batch sizes 1 to 128 at concurrency 1), the ratios range from 1.37x to 1.77x against B200 and from 1.21x to 1.58x against GB300. [Appendix F](#appendix-f-full-sweep-results) lists every point.

With the model export, server launch, sweep, and summary scripts in the appendices, you can reproduce these measurements on your own systems and use the same workflow to evaluate other TorchScript models on AMD Instinct GPUs.

## Future Releases

We will continue aligning the ROCm build of Triton Inference Server with upcoming upstream releases and expanding our performance coverage across additional backends, model architectures, and AMD Instinct platforms. Follow the [ROCm Blogs](https://rocm.blogs.amd.com/) and the [ROCm Triton Inference Server repository](https://github.com/ROCm/triton-inference-server-server) for upcoming releases, deployment guides, and benchmark posts.

## Acknowledgement

The authors thank Venkataraman Gayathiri, Fabricio Flores, Pradeep Sakhamoori, Eliot Li, and Ted Maeurer for their contributions to this work.

## Appendix A: Model Sources and Details

The model is a standard architecture from the [torchvision model catalog](https://pytorch.org/vision/stable/models.html). Torchvision downloads the pretrained ImageNet-1k weights automatically from the public PyTorch model hub.

| Triton model       | torchvision builder                           | Pretrained weights               | Parameters | Weights file | Top-1 / Top-5 (ImageNet-1k) | Exported as                     |
| ------------------ | --------------------------------------------- | -------------------------------- | ---------- | ------------ | --------------------------- | ------------------------------- |
| `vit_b_16_pytorch` | [`torchvision.models.vit_b_16`][vit-b16-docs] | `ViT_B_16_Weights.IMAGENET1K_V1` | 86.6 M     | 346.3 MB     | 81.072% / 95.318%           | TorchScript (`torch.jit.trace`) |

[vit-b16-docs]: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.vit_b_16.html

The weights are pulled from this public URL. `export_models.py` downloads the weights for you, and torchvision caches it in `~/.cache/torch/hub/checkpoints/`:

- ViT-B/16: <https://download.pytorch.org/models/vit_b_16-c867db91.pth>

These are the torchvision `DEFAULT` weights for ViT-B/16. To download them without exporting anything, run:

```bash
python3 - <<'EOF'
from torchvision.models import vit_b_16, ViT_B_16_Weights
vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
EOF
```

Model and serving settings used in every run:

| Setting                       | Value                                                                                      |
| ----------------------------- | ------------------------------------------------------------------------------------------ |
| Input                         | `3x224x224`, `FP32`, NCHW (batch, channels, height, width), with a dynamic batch dimension |
| Output                        | 1000 ImageNet class logits, `FP32`                                                         |
| Maximum batch size            | 128                                                                                        |
| Instances                     | 1 instance per model, on a single GPU                                                      |
| Dynamic batching              | Enabled, with a maximum queue delay of 100 microseconds                                    |
| PyTorch model                 | Triton PyTorch backend, tensors named `INPUT__0` and `OUTPUT__0`                           |
| Input data in `perf_analyzer` | `--input-data zero`                                                                        |

Model loading is explicit (`--model-control-mode=explicit`), and each server loads only this model.

## Appendix B: Model Export Script

Save this script as `export_models.py`. It downloads the public weights through torchvision, exports the TorchScript model file into a Triton model repository, and writes the `config.pbtxt` file. The `weights` command needs `torch` and `torchvision`. The `configs` command needs only the Python standard library.

```python
#!/usr/bin/env python3
"""Build the Triton model repository for the ViT-B/16 benchmark.

  python3 export_models.py weights --out model_repository
  python3 export_models.py configs --out model_repository
"""
import argparse
from pathlib import Path

MAX_BATCH = 128
SHAPE = (3, 224, 224)

# Triton model name -> torchvision builder and pretrained weights (TorchScript)
MODELS = {
    "vit_b_16_pytorch": dict(arch="vit_b_16", weights="ViT_B_16_Weights.IMAGENET1K_V1"),
}


def build_weights(out: Path, names, random_weights: bool) -> None:
    import torch
    import torchvision

    torch.manual_seed(0)
    for name in names:
        spec = MODELS[name]
        builder = getattr(torchvision.models, spec["arch"])
        if random_weights:
            m = builder(weights=None)
        else:  # downloads from https://download.pytorch.org/models/
            enum, member = spec["weights"].split(".")
            m = builder(weights=getattr(getattr(torchvision.models, enum), member))
        model = m.eval()
        version_dir = out / name / "1"
        version_dir.mkdir(parents=True, exist_ok=True)
        path = version_dir / "model.pt"
        with torch.no_grad():
            traced = torch.jit.trace(model, torch.randn(1, *SHAPE), check_trace=False)
            x = torch.randn(5, *SHAPE)  # a batch-1 trace must still match the eager model at batch 5
            assert torch.allclose(model(x), traced(x), rtol=1e-3, atol=1e-3), name
            traced.save(str(path))
        print(f"{name}: {path} ({path.stat().st_size / 1e6:.0f} MB)")


def config_text(name: str) -> str:
    dims = ", ".join(map(str, SHAPE))
    lines = [f'name: "{name}"', 'backend: "pytorch"',
             f"max_batch_size: {MAX_BATCH}",
             f'input [ {{ name: "INPUT__0" data_type: TYPE_FP32 dims: [{dims}] }} ]',
             f'output [ {{ name: "OUTPUT__0" data_type: TYPE_FP32 dims: [1000] }} ]',
             "instance_group [ { count: 1 kind: KIND_GPU } ]",
             "dynamic_batching { max_queue_delay_microseconds: 100 }"]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in ("weights", "configs"):
        p = sub.add_parser(cmd)
        p.add_argument("--out", required=True, type=Path, help="model repository directory")
        if cmd == "weights":
            p.add_argument("--random-weights", action="store_true", help="skip the weight download")
    a = ap.parse_args()
    names = list(MODELS)
    if a.cmd == "weights":
        build_weights(a.out, names, a.random_weights)
    else:
        for n in names:
            (a.out / n).mkdir(parents=True, exist_ok=True)
            (a.out / n / "config.pbtxt").write_text(config_text(n))
            print(f"wrote {a.out / n / 'config.pbtxt'}")


if __name__ == "__main__":
    main()
```

## Appendix C: Starting the Triton Inference Server

Run the commands from the directory that contains `model_repository`. The cache directory must be outside the model repository, so that Triton does not treat cache files as models. Replace `0` with the index of the GPU to benchmark, and set `LOAD` to the model for this run.

```bash
mkdir -p cache
LOAD="--load-model=vit_b_16_pytorch"
```

### AMD Instinct GPUs (MI355X)

Set `TRITON_IMAGE` to the ROCm Triton Inference Server 26.10 image installed as described in [Additional Resources](#additional-resources).

```bash
TRITON_IMAGE=rocm/tritoninferenceserver:tritoninferenceserver-26.10.amd0_rocm10.2_debian12_py3.12

docker run -d --name tis_bench --net=host --ipc=host \
    --device=/dev/kfd --device=/dev/dri --group-add video --group-add $(stat -c %g /dev/kfd) \
    --security-opt seccomp=unconfined --cap-add=SYS_PTRACE --cap-add=CAP_SYS_ADMIN \
    -e ROCR_VISIBLE_DEVICES=0 \
    -e MIGRAPHX_MLIR_USE_SPECIFIC_OPS=attention,convolution,dot,fused \
    -e ORT_MIGRAPHX_MODEL_CACHE_PATH=/cache/ \
    -e ORT_MIGRAPHX_HIP_GRAPH_ENABLE=1 \
    -e ORT_MIGRAPHX_COALESCE_IO=1 \
    -e ORT_MIGRAPHX_COMPILE_BATCHES=1,2,4,8,16,32,64,128 \
    -v $PWD/model_repository:/models -v $PWD/cache:/cache \
    --entrypoint=/opt/tritonserver/bin/tritonserver \
    $TRITON_IMAGE \
    --model-repository=/models --model-control-mode=explicit --exit-on-error=false \
    --model-load-thread-count=1 --log-verbose=0 $LOAD
```

### NVIDIA GPUs (B200, GB300)

```bash
TRITON_IMAGE=nvcr.io/nvidia/tritonserver:26.10-py3

docker run -d --name tis_bench --net=host --ipc=host \
    --gpus '"device=0"' --ulimit memlock=-1 --ulimit stack=67108864 \
    -v $PWD/model_repository:/models -v $PWD/cache:/cache \
    --entrypoint=/opt/tritonserver/bin/tritonserver \
    $TRITON_IMAGE \
    --model-repository=/models --model-control-mode=explicit --exit-on-error=false \
    --model-load-thread-count=1 --log-verbose=0 $LOAD
```

### Check That the Model Is Ready

Triton opens its HTTP port only after the startup models have loaded or failed, so wait for the server and then check the state of the model:

```bash
until curl -sf localhost:8000/v2/health/live > /dev/null; do sleep 5; done
curl -s -X POST localhost:8000/v2/repository/index
```

The model must show `"state":"READY"`. If the container exits or hangs, check `docker logs tis_bench`. When you are done with a run, remove the container with `docker rm -f tis_bench`.

The AMD command includes the `ORT_MIGRAPHX_*` and `MIGRAPHX_*` variables from the measured runs. Those variables configure the ONNX Runtime MIGraphX execution provider. The ViT-B/16 benchmark in this post uses the PyTorch backend, so the variables do not affect it. They are included so the command matches the runs reported above.

## Appendix D: Sweep Script

Save this script as `run_sweep.py`. It runs the batch-size and concurrency sweeps with `perf_analyzer`, runs each point for the requested number of trials, and writes one CSV row per trial. It sends one unrecorded warm-up stream before the model's sweeps, so that lazy initialization does not distort the first point.

```python
#!/usr/bin/env python3
"""Batch-size and concurrency sweeps with perf_analyzer against a running Triton server.

  python3 run_sweep.py --label amd-MI355X

Writes results/<label>/<timestamp>__<label>/results.csv (one row per model, sweep point, and trial)
and perf_analyzer.log.
"""
import argparse
import csv
import datetime as dt
import re
import shlex
import subprocess
import uuid
from pathlib import Path

COLUMNS = ["label", "model", "kind", "trial", "concurrency", "batch", "throughput_infer_s",
           "avg_lat_us", "p50_lat_us", "p90_lat_us", "p95_lat_us", "p99_lat_us"]


def parse_perf(text: str):
    """Parse the last 'Request concurrency' block of perf_analyzer output."""
    blocks = text.split("Request concurrency:")
    if len(blocks) < 2:
        return None
    b = blocks[-1]

    def num(pattern):
        m = re.search(pattern, b)
        return float(m.group(1)) if m else None

    row = dict(throughput_infer_s=num(r"Throughput:\s*([\d.eE+]+)\s*infer/sec"),
               avg_lat_us=num(r"Avg latency:\s*(\d+)"), p50_lat_us=num(r"p50 latency:\s*(\d+)"),
               p90_lat_us=num(r"p90 latency:\s*(\d+)"), p95_lat_us=num(r"p95 latency:\s*(\d+)"),
               p99_lat_us=num(r"p99 latency:\s*(\d+)"))
    return row if row["throughput_infer_s"] is not None else None


def pow2_upto(n: int):
    out, b = [], 1
    while b <= n:
        out.append(b)
        b *= 2
    return out if out[-1] == n else out + [n]


def perf_once(args, model: str, batch: int, conc: int):
    pa = ["perf_analyzer", "-u", args.url, "-m", model, "-i", "http", "--input-data", args.input_data,
          f"--measurement-interval={args.interval}", "--concurrency-range", str(conc), "-b", str(batch),
          *shlex.split(args.pa_args)]
    name = None
    if args.local:
        cmd = pa
    else:
        name = f"tis_pa_{uuid.uuid4().hex[:12]}"  # unique name so a timed-out run can be removed
        cmd = ["docker", "run", "--rm", "--name", name, "--network=host", "--cap-add=SYS_PTRACE",
               args.sdk_image, *pa]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=12 * args.interval / 1000 + 90)
    except subprocess.TimeoutExpired:
        if name is not None:
            # The timeout only stops the docker CLI, not the container, which could keep sending
            # requests during later trials. Remove it, and abort the sweep if that fails.
            cleanup = subprocess.run(["docker", "rm", "-f", name], capture_output=True, text=True)
            if cleanup.returncode != 0 and "No such container" not in cleanup.stderr:
                raise RuntimeError(f"could not remove timed-out container {name}: {cleanup.stderr.strip()}")
        return None, "TIMEOUT"
    out = (r.stdout or "") + (r.stderr or "")
    return (parse_perf(out) if r.returncode == 0 else None), out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True, help="result label, e.g. amd-MI355X or nvidia-B200")
    ap.add_argument("--models", default="vit_b_16_pytorch")
    ap.add_argument("--kinds", default="batch,concurrency")
    ap.add_argument("--url", default="localhost:8000", help="Triton HTTP endpoint")
    ap.add_argument("--max-batch", type=int, default=128)
    ap.add_argument("--max-concurrency", type=int, default=128)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--interval", type=int, default=15000, help="measurement window in ms")
    ap.add_argument("--input-data", default="zero")
    ap.add_argument("--pa-args", default="", help="extra perf_analyzer arguments")
    ap.add_argument("--sdk-image", default="nvcr.io/nvidia/tritonserver:26.10-py3-sdk")
    ap.add_argument("--local", action="store_true", help="use perf_analyzer from PATH instead of docker")
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    args = ap.parse_args()
    if args.max_batch <= 0 or args.max_concurrency <= 0:
        ap.error("--max-batch and --max-concurrency must be greater than zero")

    out_dir = args.results_dir / args.label / f"{dt.datetime.now():%Y%m%d_%H%M%S}__{args.label}"
    out_dir.mkdir(parents=True)
    kinds = args.kinds.split(",")
    with open(out_dir / "results.csv", "w", newline="") as fh, open(out_dir / "perf_analyzer.log", "w") as raw:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        for model in args.models.split(","):
            points = []
            if "batch" in kinds:      # batch sweep: concurrency 1
                points += [("batch", b, 1) for b in pow2_upto(args.max_batch)]
            if "concurrency" in kinds:  # concurrency sweep: batch size 1
                points += [("concurrency", 1, c) for c in pow2_upto(args.max_concurrency)]
            perf_once(args, model, 1, 1)  # warm-up request stream, not recorded
            for trial in range(1, args.trials + 1):
                for kind, batch, conc in points:
                    res, text = perf_once(args, model, batch, conc)
                    raw.write(f"\n===== {model} {kind} trial {trial} batch {batch} concurrency {conc} =====\n{text}\n")
                    if res is None:
                        print(f"{model:18s} {kind:11s} t{trial} b{batch:<4d} c{conc:<4d} FAILED")
                        continue
                    writer.writerow(dict(label=args.label, model=model, kind=kind, trial=trial,
                                         concurrency=conc, batch=batch, **res))
                    fh.flush()
                    print(f"{model:18s} {kind:11s} t{trial} b{batch:<4d} c{conc:<4d} "
                          f"{res['throughput_infer_s']:>10.1f} inf/s  p99 {res['p99_lat_us']:>8.0f} us")
    print(f"results: {out_dir / 'results.csv'}")


if __name__ == "__main__":
    main()
```

Use `--local` to run a `perf_analyzer` binary from your `PATH` instead of the SDK container. Install it with `pip install perf-analyzer`. The `perf-analyzer` package has its own version numbers, separate from the Triton Inference Server version 2.74.0. The package needs Python 3.10 or newer and glibc 2.39 or newer, so on older hosts such as Ubuntu 22.04, use the SDK container instead.

## Appendix E: Summary Script

Save this script as `summarize.py`. It reads the `results.csv` files from one or more runs and prints the median throughput per point, with the ratio against a baseline label.

```python
#!/usr/bin/env python3
"""Median throughput per point and ratio against a baseline label.

  python3 summarize.py results --baseline amd-MI355X
  python3 summarize.py results --baseline amd-MI355X --model vit_b_16_pytorch --kind concurrency

Reads every results.csv under the given paths. For each label it uses the newest run, even if that
run has no results (missing points print "-"), and the median of the valid trials for each point.
A ratio below 1.00 means the baseline is faster.
"""
import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--baseline", required=True, help="label used as the 1.00x reference")
    ap.add_argument("--model", action="append", help="limit to a model (repeatable)")
    ap.add_argument("--kind", choices=["batch", "concurrency"])
    ap.add_argument("--csv", type=Path, help="also write the aggregated numbers here")
    args = ap.parse_args()

    files = sorted(f for p in args.paths for f in ([p] if p.is_file() else p.rglob("results.csv")))
    def run_label(f: Path) -> str:               # run directory: <timestamp>__<label>
        return f.parent.name.split("__", 1)[-1]

    newest = {}                                   # label -> newest run directory name, even if the run has no results
    for f in files:
        newest[run_label(f)] = max(newest.get(run_label(f), ""), f.parent.name)
    samples = defaultdict(list)                   # (label, model, kind, x) -> [throughput, ...]
    for f in files:
        for row in csv.DictReader(open(f)):
            if f.parent.name != newest[run_label(f)] or not row["throughput_infer_s"]:
                continue
            k = (row["label"], row["model"], row["kind"])
            x = int(row["batch"] if row["kind"] == "batch" else row["concurrency"])
            samples[k + (x,)].append(float(row["throughput_infer_s"]))

    labels = sorted(set(newest) | {k[0] for k in samples})
    others = [l for l in labels if l != args.baseline]
    out_rows = []
    for model in sorted({k[1] for k in samples}):
        for kind in ("batch", "concurrency"):
            if (args.model and model not in args.model) or (args.kind and kind != args.kind):
                continue
            xs = sorted({k[3] for k in samples if k[1] == model and k[2] == kind})
            if not xs:
                continue
            print(f"\n{model}, {kind} sweep   (inf/s; x = label / {args.baseline})")
            print(f"{kind:>12} {args.baseline:>24} " + " ".join(f"{l:>24} {'x':>6}" for l in others))
            for x in xs:
                base = samples.get((args.baseline, model, kind, x))
                base = statistics.median(base) if base else None
                cells, rec = [], {"model": model, "kind": kind, "x": x, args.baseline: base}
                for l in others:
                    v = samples.get((l, model, kind, x))
                    v = statistics.median(v) if v else None
                    rec[l] = v
                    ratio = f"{v / base:.2f}" if v and base else "-"
                    cells.append(f"{(f'{v:.1f}' if v else '-'):>24} {ratio:>6}")
                print(f"{x:>12} {(f'{base:.1f}' if base else '-'):>24} " + " ".join(cells))
                out_rows.append(rec)
    if args.csv and out_rows:
        with open(args.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["model", "kind", "x", args.baseline] + others)
            w.writeheader()
            w.writerows(out_rows)


if __name__ == "__main__":
    main()
```

## Appendix F: Full Sweep Results

These are the complete sweeps behind the Summary<sup>[2](#footnote-2)</sup>. Each value is the median of three 15-second trials, and the ratio is the MI355X throughput divided by the NVIDIA throughput. The MI355X is faster than both the B200 and the GB300 at every point.

### Batch Sweep (Concurrency 1)

| Batch size | MI355X (inf/s) | B200 (inf/s) | MI355X / B200 | GB300 (inf/s) | MI355X / GB300 |
| ---------- | -------------- | ------------ | ------------- | ------------- | -------------- |
| 1          | 421.6          | 275.1        | 1.53x         | 275.6         | 1.53x          |
| 2          | 587.2          | 429.6        | 1.37x         | 427.5         | 1.37x          |
| 4          | 840.2          | 577.6        | 1.45x         | 644.1         | 1.30x          |
| 8          | 980.9          | 705.1        | 1.39x         | 809.3         | 1.21x          |
| 16         | 1,291.7        | 819.3        | 1.58x         | 886.6         | 1.46x          |
| 32         | 1,368.1        | 773.4        | 1.77x         | 903.2         | 1.51x          |
| 64         | 1,401.3        | 871.0        | 1.61x         | 947.4         | 1.48x          |
| 128        | 1,503.8        | 878.5        | 1.71x         | 950.0         | 1.58x          |

### Concurrency Sweep (Batch Size 1)

| Concurrency | MI355X (inf/s) | B200 (inf/s) | MI355X / B200 | GB300 (inf/s) | MI355X / GB300 |
| ----------- | -------------- | ------------ | ------------- | ------------- | -------------- |
| 1           | 417.0          | 272.6        | 1.53x         | 276.1         | 1.51x          |
| 2           | 673.0          | 344.5        | 1.95x         | 369.6         | 1.82x          |
| 4           | 1,032.7        | 536.9        | 1.92x         | 588.5         | 1.75x          |
| 8           | 1,429.4        | 697.6        | 2.05x         | 774.7         | 1.84x          |
| 16          | 1,859.8        | 855.6        | 2.17x         | 1,019.8       | 1.82x          |
| 32          | 2,129.6        | 1,040.2      | 2.05x         | 1,173.2       | 1.82x          |
| 64          | 2,389.6        | 1,131.8      | 2.11x         | 1,268.5       | 1.88x          |
| 128         | 2,525.3        | 1,198.8      | 2.11x         | 1,292.4       | 1.95x          |

## Additional Resources

Image, installation steps, and source code for Triton Inference Server on ROCm:

- [Triton Inference Server on ROCm installation guide](https://rocm.docs.amd.com/projects/triton-inference-server/en/docs-26.11/install/triton-inference-server-install.html)
- [Triton Inference Server Docker images](https://hub.docker.com/r/rocm/tritoninferenceserver/tags)
- [Triton Inference Server on ROCm repository](https://github.com/ROCm/triton-inference-server-server)

## Footnotes

<a id="footnote-1"></a>**1.** Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., Dehghani, M., Minderer, M., Heigold, G., Gelly, S., Uszkoreit, J., & Houlsby, N. (2020). An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. *arXiv preprint* arXiv:2010.11929. <https://arxiv.org/abs/2010.11929>

<a id="footnote-2"></a>**2.** Based on testing by AMD engineering as of December 2026, measuring the inferencing throughput using the Triton Inference Server open-source software library (version 2.74.0, release 26.10) on an AMD Instinct MI355X 1x GPU platform powered by AMD CDNA™ 4 architecture, compared to NVIDIA B200 1x and NVIDIA GB300 1x GPU platforms, using the torchvision ViT-B/16 model (PyTorch backend), with concurrency levels 1, 2, 4, 8, 16, 32, 64, and 128 at batch size 1 and batch sizes 1, 2, 4, 8, 16, 32, 64, and 128 at concurrency 1. All tests ran at FP32 precision. For more details, see: <https://github.com/ROCm/triton-inference-server-server>. Server manufacturers may vary in configurations, yielding different results. Performance may vary based on the use of the latest drivers and optimizations.

<a id="footnote-3"></a>**3.** The host configuration of each system is listed in the [hardware and software table](#hardware-and-software). The NVIDIA B200 was tested in a virtual machine. The GB300 host details were collected from a system on the same platform as the system used for the benchmark. Each measurement uses one GPU.

## Disclaimers

The information contained herein is for informational purposes only and is subject to change without notice. While every precaution has been taken in the preparation of this document, it may contain technical inaccuracies, omissions and typographical errors, and AMD is under no obligation to update or otherwise correct this information. Advanced Micro Devices, Inc. makes no representations or warranties with respect to the accuracy or completeness of the contents of this document, and assumes no liability of any kind, including the implied warranties of noninfringement, merchantability or fitness for particular purposes, with respect to the operation or use of AMD hardware, software or other products described herein. No license, including implied or arising by estoppel, to any intellectual property rights is granted by this document. Terms and limitations applicable to the purchase or use of AMD products are set forth in a signed agreement between the parties or in AMD's Standard Terms and Conditions of Sale.

Third-party content is licensed to you directly by the third party that owns the content and is not licensed to you by AMD. ALL LINKED THIRD-PARTY CONTENT IS PROVIDED "AS IS" WITHOUT A WARRANTY OF ANY KIND. USE OF SUCH THIRD-PARTY CONTENT IS DONE AT YOUR SOLE DISCRETION AND UNDER NO CIRCUMSTANCES WILL AMD BE LIABLE TO YOU FOR ANY THIRD-PARTY CONTENT. YOU ASSUME ALL RISK AND ARE SOLELY RESPONSIBLE FOR ANY DAMAGES THAT MAY ARISE FROM YOUR USE OF THIRD-PARTY CONTENT.

© 2026 Advanced Micro Devices, Inc. All rights reserved. AMD, the AMD Arrow logo, AMD Instinct, AMD EPYC, ROCm, and combinations thereof are trademarks of Advanced Micro Devices, Inc. Docker and the Docker logo are trademarks or registered trademarks of Docker, Inc. Linux® is the registered trademark of Linus Torvalds in the U.S. and other countries. PyTorch, the PyTorch logo and any related marks are trademarks of The Linux Foundation. NVIDIA and related marks are trademarks of NVIDIA Corporation. Other product names used in this publication are for identification purposes only and may be trademarks of their respective owners.
