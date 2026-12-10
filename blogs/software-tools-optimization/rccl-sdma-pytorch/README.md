---
blogpost: true
blog_title: "Introducing DMA-Based Communication for PyTorch LLM Training Workloads"
date: "10 Dec 2026"
author: "Lorri Rao, Ghadeer Ahmed H Alabandi, Saleel Kudchadker, Nusrat Islam, Maria Garzaran, Thomas Huber, Su Ann Chong, Mahzabeen Islam, Pati Suchita, Shaizeen Aga, Fabio Mestre, Shweta Khatri, David Yat Sin, Donglai Dai, Mou Li, Zhen Huang, Xiaobo Chen, Wen Xie, Wenkai Du, Joyce Zhang, Yao Fu, Zhenyu Gu"
thumbnail: 'sdma-rccl-communication-thumbnail.png'
tags: "AI/ML, PyTorch, Profiling"
category: "Software tools & optimizations"
target_audience: "AI Customers"
key_value_propositions: "This enables the use of SDMA and RDMA hardware for AI training, which reduces cross-GPU communication costs"
language: English
myst:
    html_meta:
        "author": "Lorri Rao, Ghadeer Ahmed H Alabandi, Saleel Kudchadker, Nusrat Islam, Maria Garzaran, Thomas Huber, Su Ann Chong, Mahzabeen Islam, Pati Suchita, Shaizeen Aga, Fabio Mestre, Shweta Khatri, David Yat Sin, Donglai Dai, Mou Li, Zhen Huang, Xiaobo Chen, Wen Xie, Wenkai Du, Joyce Zhang, Yao Fu, Zhenyu Gu"
        "description lang=en": "AMD Instinct GPUs utilize the SDMA engine and RDMA to offload communication, which significantly reduces communication and computation overlap overhead."
        "keywords": "AI; SDMA; LLM; training; PyTorch; communication"
        "vertical": "AI"
        "amd_category": "Developer Resources"
        "amd_asset_type": "Blog"
        "amd_technical_blog_type": "Applications and Models"
        "amd_blog_hardware_platforms": "Instinct GPUs"
        "amd_blog_development_tools": "ROCm Software"
        "amd_blog_applications": "AI Training"
        "amd_blog_topic_categories": "AI & Intelligent Systems"
        "amd_blog_authors": "Lorri Rao, Ghadeer Ahmed H Alabandi, Saleel Kudchadker, Nusrat Islam, Maria Garzaran, Thomas Huber, Su Ann Chong, Mahzabeen Islam, Pati Suchita, Shaizeen Aga, Fabio Mestre, Shweta Khatri, David Yat Sin, Donglai Dai, Mou Li, Zhen Huang, Xiaobo Chen, Wen Xie, Wenkai Du, Joyce Zhang, Yao Fu, Zhenyu Gu"
---

# Introducing DMA-Based Communication for PyTorch LLM Training Workloads

In the traditional RCCL implementation, on MI355X, 64 compute units (CU) are used for data transfer. This effectively prevents 25% of the total 256 CUs from performing useful computation. For our hyperscaler customers, 1% of waste may mean millions of dollars stranded. For the past few years, we've received significant customer requests to squeeze every percent of performance out of the hardware. One major customer concern is the overhead of overlapping computation and communication.

AMD GPUs are equipped with dedicated units for data transfer between GPU chips. These hardware units are called System Direct Memory Access (SDMA) Engines. Since June 2026, SDMA features have been adopted into RCCL and PyTorch releases. We've also been using it in LLM training workloads and trained several models to convergence end to end. Another DMA-capable hardware we can leverage is the NIC, which can perform Remote DMA (RDMA) transfers between GPUs. We recently introduced communication collectives based on hierarchical DMA transfers using SDMA and RDMA in our ROCm develop branch.

In our tested scenarios, system DMA-based communication in LLM training led to on average 1.16x speedup for computation overlapped with communication. For more benchmarking results and detailed discussion, please refer to our [paper](https://arxiv.org/abs/2611.05751). The hierarchical DMA transfer based version is in early stage, and we've observed positive end to end performance gains of LLM training workload.

In this post, we will present our programming API and software layers for developers interested in implementing custom SDMA features at different ROCm and PyTorch levels.

## How to Enable DMA-Based Communication in PyTorch

To use this DMA feature in LLM training, before initiating those DMA transfers, we will first need to let the DMA engine know where the remote memory physically locates. To do this, we will first need to allocate local memory and obtain its handle, then we will need to transfer the handle to remote GPU and let the remote GPU map the address to its virtual address.

For user simplicity, all those processes are hidden under different ROCm and PyTorch stacks. PyTorch users will only need to register the memory buffer via the symmetric memory API, which would handle the underlying memory mapping. Then the DMA-based communication can be triggered for data write/read on those mapped remote memory.

For users who want to define their own parallelism and communication pattern, the whole process can be easily implemented via tens of lines of PyTorch code, as illustrated below.

```python
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
options = dist.ProcessGroupNCCL.Options()
cta_policy = 2 # zero-CTA
_SDMA_GROUP = dist.new_group(
            ranks=list(range(dist.get_world_size())),
            backend="nccl",
            pg_options=options,
            group_desc=f"SDMA␣demo",
        )
symm_mem.set_backend("NCCL")
symm_mem.enable_symm_mem_for_group(_SDMA_GROUP)
dist.barrier(group=group)
pool = symm_mem.get_mem_pool(device)
with torch.cuda.use_mem_pool(pool):
    storage = torch.empty(size_bytes, dtype=torch.uint8, device=device)
torch.distributed.all_gather_into_tensor(
                        output,
                        local_input,
                        group=group,
                        async_op=True,
                    )
```

For users who want to directly use the FSDP parallelism, this process has been fully integrated into the PyTorch framework and can be easily enabled by a few lines, as illustrated below. All the latest PyTorch release builds for AMD GPUs should have this function ready to use.

```python
from torch.distributed.fsdp._fully_shard._fsdp_collectives import SymmMemAllGather
fsdp_module.set_custom_all_gather(SymmMemAllGather(pg, backend))
```

## Dive Into PyTorch

At the backend, PyTorch performs the following steps:

* Symmetric memory creation: The entry point at the PyTorch level is through these APIs: `torch.distributed._symmetric_memory / get_mem_pool / empty()`
At this step, the underlying ROCm GPU memory allocation and mapping APIs are called so that GPUs within the scale-up domain can "see" each other's memory. [Related Code](https://github.com/pytorch/pytorch/blob/93c9d9ba2361008ade3c0938a84a394cea18fcee/torch/distributed/fsdp/_fully_shard/_fsdp_collectives.py#L81)

* RCCL communication window registration: Internally, with PyTorch-level symmetric memory `rendezvous()`, the underlying implementation calls the `ncclCommWindowRegister` API from RCCL.
[Related Code](https://github.com/pytorch/pytorch/tree/93c9d9ba2361008ade3c0938a84a394cea18fcee/torch/csrc/distributed/c10d/symm_mem)

* Call into the actual RCCL collective: The PyTorch-level `dist.all_gather_into_tensor` calls into the RCCL AllGather API, similar to the usual code path.

## Dive Into the ROCm Internal Stack

### RCCL & HIP Level

On the RCCL side, the specialized code to enable SDMA engine copy is here:

<https://github.com/ROCm/rccl/blob/develop/src/ce_coll.cc>

Internally, two key ROCm APIs are used:

* `hipMemcpyBatchAsync`: this API internally starts SDMA copy operations

* `hipStreamBatchMemOp`: this API is used to synchronize the SDMA copy

### ROCr

ROCr is the lower-level GPU runtime under the HIP API (Heterogeneous-Compute Interface for Portability). In AMD documentation, we call this lower level the HSA runtime, short for Heterogeneous System Architecture. Many important data transfer optimizations have been implemented at the HSA runtime level.

Based on the message size, different SDMA hardware mechanisms are used, such as broadcast / multicast, fan-out, which parallelizes data copy across SDMA engines, and back-to-back copy on a single engine.

[Related ROCr code](https://github.com/ROCm/rocm-systems/blob/452744f35053acf9a04106d71f8c2f94bb5bfcea/projects/rocr-runtime/runtime/hsa-runtime/core/runtime/amd_gpu_agent.cpp#L1895)

[Related research](https://arxiv.org/abs/2511.06605)

## Out-of-the-Box Reference for LLM Training Customers

### Customized Communication in Primus-Megatron

Primus, our AMD LLM training framework, customized the communication backend for Megatron backend. We added an SDMA-based distributed optimizer implementation.
For detailed implementation, please refer to:

<https://github.com/AMD-AGI/Primus/pull/1128/changes>

### PyTorch and TorchTitan

We integrate SDMA support through the `torch.distributed.fsdp._fully_shard` package. Specifically, we used `set_custom_all_gather` and `SymmMemAllGather` to override the default all-gather implementation. [Related Code](https://github.com/AMD-AGI/Primus/pull/740/changes#diff-35612d98c44439391835955d28b8e4edda446384b42bf6d118cefd608e938956)

Note: This feature is only available in PyTorch 2.12 and later.

## Known Issue for Older Releases: The hipDeviceGetAttribute Error

RCCL `allocator.cc` calls the `hipDeviceGetAttribute` API. On the NCCL side, a similar CUDA API is used to check for NVLink support. In older ROCm releases, this ROCm API returns an error status. This can lead to delayed and misleading diagnostic results from the PyTorch stack for symmetric memory usage, as this error status will not be checked and will be caught by the next HIP kernel operation. A temporary workaround patch is available in [this Primus pull request](
https://github.com/AMD-AGI/Primus/pull/740/changes#diff-151fc0a9de5ac3cc381833b2e591c6a5e1ecde4beecf236bc178588823ba12a4)

## Summary

In LLM training, communication and computation may compete for hardware resources, which may lead to performance degradation. In this blog, we shared our recent work on reducing such overhead by offloading communication to DMA engines on our GPU hardware. We also presented our software API at different layers for users to utilize this hardware feature.

Looking ahead, we are currently working on chained SDMA and RDMA, which will enable CU-free / low-CU cost communication collectives for scale-up and scale-out domains. Early implementations are available in the ROCm development branch.

## Additional Resources

For detailed hardware information, please refer to the background discussion in [this paper](https://arxiv.org/abs/2412.14335).

Many other use cases, such as cross-node SDMA and RDMA combined collectives and communication for expert parallelism, are currently supported by [mori](https://github.com/ROCm/mori/pull/441).

## Citation

For further discussion, we encourage you to check out our paper **Scheduling Data to Compute: Hierarchical Data Pipelining for LLM Training on AMD GPUs** and cite it if relevant to your work:

```text
@misc{rao2026schedulingdatacomputehierarchical,
      title={Scheduling Data to Compute: Hierarchical Data Pipelining for LLM Training on AMD GPUs}, 
      author={Gengyu Rao and Ghadeer Ahmed H Alabandi and Su Ann Chong and Thomas Huber and Kailash Gogineni and Subhajit Dutta Chowdhury and Saleel Kudchadker and Suchita Pati and Zirui Zhang and Zhen Huang and Yanyuan Qin and Xiaoming Peng and Lihuan Zhang and Botao Hu and Wei Huang and Yang Bo and Wen Xie and Xiangyu Zhao and Ruibin Zhang and Xiaobo Chen and Vidushi Goyal and Anshu Raina and Claire Songhyun Lee and Jiakun Yan and Yao Fu and Nusrat Islam and Ravi Dwivedula and Jie Zhang and Maria Garzaran and Zhenyu Gu and Emad Barsoum},
      year={2026},
      eprint={2611.05751},
      archivePrefix={arXiv},
      primaryClass={cs.AR},
      url={https://arxiv.org/abs/2611.05751}, 
}
```

## Disclaimers

The information presented in this document is for informational purposes only and may contain technical inaccuracies, omissions, and typographical errors. The information contained herein is subject to change and may be rendered inaccurate for many reasons, including but not limited to product and roadmap changes, component and motherboard version changes, new model and/or product releases, product differences between differing manufacturers, software changes, BIOS flashes, firmware upgrades, or the like. Any computer system has risks of security vulnerabilities that cannot be completely prevented or mitigated. AMD assumes no obligation to update or otherwise correct or revise this information.
However, AMD reserves the right to revise this information and to make changes from time to time to the content hereof without obligation of AMD to notify any person of such revisions or changes.
THIS INFORMATION IS PROVIDED "AS IS." AMD MAKES NO REPRESENTATIONS OR WARRANTIES WITH RESPECT TO THE CONTENTS HEREOF AND ASSUMES NO RESPONSIBILITY FOR ANY INACCURACIES, ERRORS, OR OMISSIONS THAT MAY APPEAR IN THIS INFORMATION. AMD SPECIFICALLY DISCLAIMS ANY IMPLIED WARRANTIES OF NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR ANY PARTICULAR PURPOSE. IN NO EVENT WILL AMD BE LIABLE TO ANY PERSON FOR ANY RELIANCE, DIRECT, INDIRECT, SPECIAL, OR OTHER CONSEQUENTIAL DAMAGES ARISING FROM THE USE OF ANY INFORMATION CONTAINED HEREIN, EVEN IF AMD IS EXPRESSLY ADVISED OF THE POSSIBILITY OF SUCH DAMAGES.
AMD, the AMD Arrow logo, and combinations thereof are trademarks of Advanced Micro Devices, Inc. Other product names used in this publication are for identification purposes only and may be trademarks of their respective companies.
© 2026 Advanced Micro Devices, Inc. All rights reserved
