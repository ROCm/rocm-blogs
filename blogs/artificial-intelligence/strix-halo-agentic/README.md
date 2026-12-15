---
blogpost: true
blog_title: "Agentic Coding in Your Lap: Running AI Locally on Strix Halo"
date: "15 Dec 2026"
author: "Clint Greene"
thumbnail: 'strix-halo-agentic-thumbnail.png'
tags: "LLM, AI/ML, GenAI, Serving"
category: "Applications & models"
target_audience: "Developers and AI practitioners with AMD Ryzen AI Max+ (Strix Halo) systems who want to run AI coding agents locally on Windows or Linux."
key_value_propositions: "A 128 GB Strix Halo system can serve Qwen4-35B-A3B with its full 1M-token context through Loom and power Pi or VS Code Agent mode, keeping inference local and avoiding per-token API fees."
language: English
myst:
    html_meta:
        "author": "Clint Greene"
        "description lang=en": "Run Qwen4-35B-A3B locally on AMD Strix Halo with Loom, then connect Pi or Visual Studio Code Agent mode for agentic coding"
        "keywords": "Strix Halo, Ryzen AI Max, ROCm, Loom, Qwen4, MTP, speculative decoding, Claude Code, Pi, Visual Studio Code, agentic AI, local AI, WSL, harness"
        "vertical": "AI"
        "amd_category": "Developer Resources"
        "amd_asset_type": "Blog"
        "amd_technical_blog_type": "Applications and Models"
        "amd_blog_hardware_platforms": "Ryzen Processors, Radeon Graphics"
        "amd_blog_development_tools": "ROCm Software, Open-Source Tools"
        "amd_blog_applications": "AI Inference, Generative AI"
        "amd_blog_topic_categories": "AI & Intelligent Systems"
        "amd_blog_authors": "Clint Greene"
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

# Agentic Coding in Your Lap: Running AI Locally on Strix Halo

Large language models can do more than answer questions. In an agentic coding workflow, you describe a task, and an agent harness lets the model inspect files, make edits, run commands, and decide what to do next based on the results.

This post shows how to run that loop on a single AMD Ryzen™ AI Max+ 395 (Strix Halo) system. We’ll serve Unsloth’s `UD-Q4_K_XL` quantization of **Qwen4-35B-A3B** with [AMD Loom](https://loom-fun.dev/), then connect two clients: **Pi** in the terminal and **Visual Studio Code** in Agent mode. Both use the same local OpenAI-compatible endpoint.

Loom is an experimental AMD project that includes a compiler and runtime for CPUs, GPUs, and NPUs. It also ships `loom-serve`, an inference server that loads model packages and exposes them over HTTP. In this walkthrough, `loom-serve` runs Qwen on Strix Halo’s integrated GPU.

Pi and VS Code each provide an agent harness: they assemble the prompt, advertise available tools, and execute the tool calls Qwen requests. On Windows, Loom, Pi, and VS Code can all run natively. WSL 2 is optional if your project and development tools already live there. The clients only need HTTP access to Loom; they don’t need direct GPU access.

## Why Local AI

Running a model locally offers several practical advantages:

- **Offline inference.** After you install the software and download the model files, inference does not need an internet connection. Any tools the agent invokes must also work offline.
- **More control over data.** Prompts, source code, and model responses go to a local endpoint instead of a hosted model API.
- **No per-token API charge.** There are no provider token fees or provider rate limits. You still pay for the hardware and electricity, and local throughput limits how quickly work completes.
- **Reproducible configuration.** You choose when to update the model, quantization, inference server, and settings.

Agentic workloads also demand more from local hardware than simple chat does. Long sessions accumulate conversation history, file excerpts, and tool output, so both model quality and context capacity matter.

## Why Strix Halo and Qwen4

The [Ryzen AI Max+ 395](https://www.amd.com/en/products/processors/laptop/ryzen/ai-300-series/amd-ryzen-ai-max-plus-395.html) combines 16 Zen 5 CPU cores with Radeon™ 8060S integrated graphics (RDNA™ 3.5, `gfx1151`) and supports up to 128 GB of unified LPDDR5X memory. This walkthrough uses the 128 GB configuration. The CPU and GPU share the same physical memory, but 128 GB of installed RAM is not the same as 128 GB available to Loom. On supported Windows systems, [AMD Variable Graphics Memory](https://www.amd.com/en/blogs/2025/amd-ryzen-ai-max-personal-ai-supercomputing-guide.html) can dedicate up to 96 GB of that pool to graphics.

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) has a 35-billion-parameter language backbone with about 3 billion active parameters per token. The model also includes a 20-billion-parameter n-gram embedding table and a separate 2-billion-parameter multi-token prediction (MTP) module. Its native context window is 1,048,576 tokens, shared by the prompt and the reply. Which part of that window you can use depends on the preset you load and the memory available to Loom.

## What You Need

- A Strix Halo system with a [supported AMD graphics driver](https://github.com/ROCm/hrx-system/tree/main/libamdf#native-drivers). The Loom install, fetch, and serve commands work on **Windows 11 x64** and **Linux x86-64** with a supported runtime. Use native PowerShell on Windows or your usual Linux shell. Ubuntu 24.04 meets the [Loom wheel’s Linux runtime requirements](https://rocm.github.io/hrx-system/loom/getting-started/acquiring-loom/).
- A **128 GB** configuration for the full `vision-mtp` preset used below. On Windows, set **Variable Graphics Memory to 96 GB and restart** before loading that preset. If your Windows system uses a 48 GB graphics allocation, select the smaller `vision-mtp-32k` preset instead.
- Python **3.12 or newer** and `pipx` on the machine running Loom. On Windows, install the [Microsoft Visual C++ v14 x64 Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist) if it isn’t already present.
- Disk space: Allow about 60 GB of free disk space for the model files and download cache. An SSD is recommended.

## Set Up Loom

### Install Loom

If you don't already have `pipx`, install it with pip. Make sure `pip --version` reports Python 3.12 or newer.

```sh
pip install pipx
python -m pipx ensurepath
```

For the second command, use `py` on Windows or `python3` on Linux if that's how you invoke the same Python. Running `ensurepath` as a module works even if the `pipx` command isn't on your `PATH` yet.

Ubuntu 24.04's system Python is [externally managed](https://packaging.python.org/en/latest/specifications/externally-managed-environments/), so it can reject direct `pip` installs. If you're using that Python, install `pipx` through `apt` instead:

```bash
sudo apt update
sudo apt install pipx
pipx ensurepath
```

If you already have `pipx`, just run `pipx ensurepath` if its installed commands aren't on your `PATH`. Open a **new terminal** after `ensurepath`. From here, the Loom commands are the same in PowerShell and Bash:

```sh
pipx install "hrx-loom[hf]==0.3.0"
loom-fetch --help
loom-serve --help
```

The `[hf]` extra adds Hugging Face download support. Loom uses the OS’s AMD GPU driver; the wheel doesn’t require a separate ROCm SDK installation.

### Fetch Qwen4-35B-A3B

The [Loom model card](https://huggingface.co/loom-fun/Qwen4-35B-A3B-UD-Q4_K_XL-loom) packages Loom programs for [Unsloth’s `UD-Q4_K_XL` GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF). `loom-fetch` uses the selected preset to download the programs, tokenizer, weights, and other assets it needs. There’s no need to extract or patch a chat template by hand.

Use the model card’s default `vision-mtp` preset for the full **1,048,576-token** window if your GPU memory budget can accommodate it. `vision` refers to image input support; the preset also handles text.

```sh
loom-fetch "huggingface:loom-fun/Qwen4-35B-A3B-UD-Q4_K_XL-loom:vision-mtp" --output=Qwen4-35B-A3B-UD-Q4_K_XL-loom
```

The model card reports that `vision-mtp` used about **67 GiB** of GPU memory with fixed backing in a text workload. If you have less GPU memory available, `vision-mtp-512k` offers 524,288 tokens at about **55 GiB** in the same test. The card suggests `vision-mtp-32k` for text workloads on a **48 GiB Windows graphics allocation**, not as a limit of Strix Halo or Qwen4.

To select one of those smaller presets, replace `vision-mtp` after the final colon in the fetch command. The client examples below assume the full preset. For `vision-mtp-512k`, set Pi’s `contextWindow` to `524288` and use VS Code input and output limits totaling no more than 524,288. For `vision-mtp-32k`, use a `32768` context window and a `16384` output limit in Pi, and set both VS Code limits to `16384`.

### Start Loom

Run this in the same operating system where you installed Loom and fetched the model. The installed model folder retains the selected preset.

```sh
loom-serve --model=Qwen4-35B-A3B-UD-Q4_K_XL-loom --device=amdgpu --pool_backing=fixed --listen=127.0.0.1:8080
```

`--pool_backing=fixed` reserves the serving pool up front. Leave this terminal running while you check the endpoint from another terminal.

### Verify the Endpoint

Run this in PowerShell or a Linux shell to list the text models Loom has prepared and their context windows. If your Python command is `python3`, use it in place of `python`.

```sh
python -c "import json, urllib.request as u; models = json.load(u.urlopen('http://127.0.0.1:8080/v1/models', timeout=5))['data']; print('\n'.join('{}: {:,} context tokens'.format(m['id'], m['context_length']) for m in models if 'context_length' in m) or 'No text models ready yet. Check /v1/status.')"
```

When the Loom Qwen4 model ID appears, note its context window for the client configuration. If it isn’t listed yet, give Loom time to load it or check the server log. This checks model availability; your first prompt in the client will verify generation.

If Loom runs on Windows and WSL can’t reach `127.0.0.1`, replace that address in the commands and client configuration with the Windows address reachable from WSL. Windows 11 mirrored networking supports loopback between the two; with default NAT, use the [Windows host address and an appropriate listener](https://learn.microsoft.com/en-us/windows/wsl/networking). Keep Loom on a trusted interface; the server does not provide its own authentication.

## Connect a Coding Client

Loom runs independently of the client. Choose Pi for a terminal workflow or VS Code for an editor workflow. You can also try both against the same running server.

### Pi CLI

Pi runs natively on Windows; it does not require Linux or WSL. In a PowerShell tab in Windows Terminal, use the [official Pi installer](https://docs.pi.dev/latest/quickstart):

```powershell
powershell -c "irm https://pi.dev/install.ps1 | iex"
```

Install [Git for Windows](https://gitforwindows.org/) if you want to use Pi’s default Bash tool for shell commands. Pi runs that tool through Git Bash on native Windows. It also offers an optional PowerShell tool; see [Pi’s Windows setup guide](https://docs.pi.dev/latest/windows).

On Linux or in WSL, use the shell installer instead:

```bash
curl -fsSL https://pi.dev/install.sh | sh
```

After installing, open a new terminal and run `pi --version` to verify it.

Create `%USERPROFILE%\.pi\agent\models.json` on native Windows, or `~/.pi/agent/models.json` on Linux or WSL. If the file exists, merge the `loom` entry into `providers`. This example uses the full `vision-mtp` preset:

```json
{
  "providers": {
    "loom": {
      "baseUrl": "http://127.0.0.1:8080/v1",
      "api": "openai-completions",
      "apiKey": "local",
      "models": [
        {
          "id": "loom-fun-Qwen4-35B-A3B-UD-Q4_K_XL-loom",
          "name": "Qwen4-35B-A3B (Loom)",
          "reasoning": true,
          "input": ["text", "image"],
          "thinkingLevelMap": {
            "off": "none",
            "minimal": null,
            "low": "low",
            "medium": null,
            "high": "high",
            "xhigh": "xhigh",
            "max": null
          },
          "contextWindow": 1048576,
          "maxTokens": 262144
        }
      ]
    }
  }
}
```

Pi takes a base URL ending in `/v1` and appends `/chat/completions` itself. Use `local` as a placeholder API key; Loom doesn’t require a credential.

Run `pi` from your project directory and use `/model` to select **Qwen4-35B-A3B (Loom)**. Use `/thinking` to choose **Off**, **Low**, **High**, or **Extra High** (`xhigh`). Start with **Off** or **Low** for the first test.

**Optional:** You don’t need to edit `settings.json`. If you want Pi to compact once context exceeds 786,432 tokens on the full preset, set a [model-specific compaction reserve](https://docs.pi.dev/latest/compaction#per-model-overrides) of `262144`. Pi doesn’t derive that threshold from `maxTokens`.

### Visual Studio Code Agent Mode

If you don’t already have [Visual Studio Code](https://code.visualstudio.com/download), install it first. In VS Code, run **Chat: Manage Language Models** from the Command Palette, then choose **Add Models → Custom Endpoint → Chat Completions**. If VS Code asks for an API key to configure a loopback endpoint, use a placeholder such as `local`. In the `chatLanguageModels.json` file it opens, configure the model like this:

```json
[
  {
    "name": "Loom",
    "vendor": "customendpoint",
    "apiType": "chat-completions",
    "apiKey": "local",
    "models": [
      {
        "id": "loom-fun-Qwen4-35B-A3B-UD-Q4_K_XL-loom",
        "name": "Qwen4-35B-A3B (Loom)",
        "url": "http://127.0.0.1:8080/v1/chat/completions",
        "toolCalling": true,
        "vision": true,
        "thinking": true,
        "maxInputTokens": 786432,
        "maxOutputTokens": 262144
      }
    ]
  }
]
```

Select **Qwen4-35B-A3B (Loom)** in the model picker for **Agent** mode. If the model doesn’t appear in a session using the Copilot harness, see Microsoft’s [Custom Endpoint guide](https://code.visualstudio.com/docs/agent-customization/model-providers) for the `chat.agentHost.byokModels.enabled` setting and related requirements. Use the Loom address reachable from the environment running the agent, especially when working in a remote workspace.

This matches the Pi example’s **1,048,576-token total window** and **262,144-token reply cap**. VS Code specifies input and output separately, so `maxInputTokens` is `1048576 − 262144 = 786432`. The input budget includes history, tool definitions, and tool results, not just what you type.

## Try a Coding Task

With either client connected, open a small project with an existing test suite. In a clean project or branch, give the agent this task:

> Read the README and test configuration. Find one untested edge case in a small function, add a focused regression test, and run the relevant tests. Report the changed files and test results.

Watch the tool calls and review the diff. If you try both clients, run the task from the same starting state. The model and endpoint stay the same; what differs is how each harness supplies context, invokes tools, and presents the results.

## Summary

In this blog, we showed how to turn a single Strix Halo system into a private, local agentic coding environment. You learned how to download and serve Qwen4-35B-A3B with AMD Loom, choose a preset that fits your available graphics memory, verify the OpenAI-compatible endpoint, and connect it to either Pi or Visual Studio Code Agent mode. This workflow gives developers greater control over their source code and prompts, supports offline inference after setup, avoids per-token API charges, and provides a reproducible environment for experimenting with local coding agents. As local model support evolves, this workflow provides a solid foundation for evaluating new models, presets, and performance improvements. Check back for additional configuration guidance and practical findings as new capabilities become available.

## Disclaimers

The information presented in this document is for informational purposes only and may contain technical inaccuracies, omissions, and typographical errors. The information contained herein is subject to change and may be rendered inaccurate for many reasons, including but not limited to product and roadmap changes, component and motherboard version changes, new model and/or product releases, product differences between differing manufacturers, software changes, BIOS flashes, firmware upgrades, or the like. Any computer system has risks of security vulnerabilities that cannot be completely prevented or mitigated. AMD assumes no obligation to update or otherwise correct or revise this information. However, AMD reserves the right to revise this information and to make changes from time to time to the content hereof without obligation of AMD to notify any person of such revisions or changes. THIS INFORMATION IS PROVIDED ‘AS IS.” AMD MAKES NO REPRESENTATIONS OR WARRANTIES WITH RESPECT TO THE CONTENTS HEREOF AND ASSUMES NO RESPONSIBILITY FOR ANY INACCURACIES, ERRORS, OR OMISSIONS THAT MAY APPEAR IN THIS INFORMATION. AMD SPECIFICALLY DISCLAIMS ANY IMPLIED WARRANTIES OF NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR ANY PARTICULAR PURPOSE. IN NO EVENT WILL AMD BE LIABLE TO ANY PERSON FOR ANY RELIANCE, DIRECT, INDIRECT, SPECIAL, OR OTHER CONSEQUENTIAL DAMAGES ARISING FROM THE USE OF ANY INFORMATION CONTAINED HEREIN, EVEN IF AMD IS EXPRESSLY ADVISED OF THE POSSIBILITY OF SUCH DAMAGES. AMD, the AMD Arrow logo, and combinations thereof are trademarks of Advanced Micro Devices, Inc. Other product names used in this publication are for identification purposes only and may be trademarks of their respective companies. © 2026 Advanced Micro Devices, Inc. All rights reserved.
