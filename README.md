<p align="center">
  <img src="docs/qalt_release_card.png" width="100%" alt="QALT · DeepSeek-V4.1-Flash-1214 · RTX 5090 Laptop 24 GB · 682.5 tok/s 4K prefill · 58.05 tok/s math decode">
</p>
<p align="center"><a href="README.md">English</a> | <a href="README_KO.md">한국어</a></p>
<p align="center">
  <a href="https://github.com/kea9997/QALT/blob/main/LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/License-MIT-ff2d87"></a>
  <a href="https://github.com/kea9997/QALT"><img alt="CUDA 13 sm_86 | sm_89 | sm_120" src="https://img.shields.io/badge/CUDA_13-sm__86_%7C_sm__89_%7C_sm__120-38f6d2"></a>
  <a href="https://github.com/kea9997/QALT"><img alt="OpenAI and Anthropic API" src="https://img.shields.io/badge/API-OpenAI_%26_Anthropic-ff2d87"></a>
  <a href="https://github.com/kea9997/QALT/blob/main/requirements.txt"><img alt="3 Runtime Deps" src="https://img.shields.io/badge/Runtime-3_deps-38f6d2"></a>
  <a href="https://github.com/kea9997/QALT"><img alt="Windows x64 + Linux Probe" src="https://img.shields.io/badge/Platform-Windows_x64_%2B_Linux_probe-7464c0"></a>
</p>

# QALT

> **DGX Spark / ASUS GX10** users with a built engine and a packed DeepSeek 1214 model can start the optimized server with `./qalt-start.sh`. See [launch options and decode results](docs/SPARK_DECODE.md) and [prefill benchmarks](docs/SPARK_PREFILL.md).

Run a **223 GB MoE model on one 24 GB laptop GPU**. With 64 GB of RAM and two NVMe drives, DeepSeek-V4.1-Flash-1214 reached **58.05 tok/s** on math and **682.5 tok/s** on 4K prefill. When the idle timer expires, QALT unloads the model, returns to **0 MiB of VRAM** and keeps the local API listening.

[Quick start](#quick-start) · [Benchmarks](#benchmarks) · [Hardware](#what-runs-on-your-hardware) · [Connect agents](#connect-agents--tools)

## Why QALT

Only **44.5%** of DeepSeek’s experts fit in VRAM and pinned RAM in this run. On the Korean workload, **97.4%** of expert requests hit VRAM. The difference comes from which experts the router uses repeatedly.

```mermaid
flowchart LR
    R[Request] --> A[Dual API / Web UI] --> E[Rust / CUDA engine]
    E <--> S[3-Tap MTP / Prompt Lookup]
    subgraph T[3-Tier Expert Storage]
        V[Hot VRAM cache] <--> P[Pinned RAM] <--> N[Parallel N-NVMe]
    end
    E <--> V
```

- **Three memory tiers.** A CUDA, C++17 and Rust core overlaps striped NVMe reads with execution and promotes frequently used experts into VRAM. The server and tray use `numpy`, `regex` and `jinja2`. Inference runs without PyTorch.
- **Speculative decoding.** A 168.5 MB three-tap draft head (`eagle_1214.bin`) predicts candidate tokens. Prompt lookup finds continuations already in the input. The target model verifies both.
- **Native low-bit kernels.** The Q3_K Engram decoder reads the original shard directly. IQ2_XXS and IQ3_XXS MoE kernels use Q8_1 and `__dp4a`. Tensor Cores accelerate prefill. FP8, NVFP4 and INT8 KV formats help fit 64K contexts, depending on architecture.
- **Three architectures in one binary.** `deepseek41` (DeepSeek-V4.1-Flash-1214 / 1017), `qwen_moe` (Qwen3.8-Flash-Next), `generic_gguf` (Llama, Qwen2, Qwen3, Qwen3.5 Hybrid, Qwen3-MoE, Qwen4-MoE).
- **Two native APIs.** OpenAI `/v1/chat/completions` and Anthropic `/v1/messages` support streaming and parallel tool calls. The client executes the tools.
- **Windows tray and [EN/KO dashboard](http://127.0.0.1:8089/).** Watch live VRAM, RAM and NVMe activity. The animated HUD shows the last completed turn’s MTP acceptance and expert hit rate. A new request wakes the sleeping model.

## Benchmarks

**ROG Zephyrus G16** · RTX 5090 Laptop 24 GB (`sm_120`) · Intel Core Ultra 9 285H · 64 GB DDR5 · Dual NVMe · 64K context


Decode excludes the first token. TTFT measures time to first token. Each row reports selected runs. Prompt content, routing policy and cache state matter.

### DeepSeek-V4.1-Flash-1214

`IQ2_XXS-Engram-Q3_K` · 222.88 GB · `eagle_1214.bin` + Prompt Lookup

| Workload | Result | Measurement |
|---|---:|---|
| 4K prefill | **682.5 tok/s** | 4,096 tokens |
| 8K prefill | **662.4 tok/s** | 8,192 tokens |
| Math | **58.05 tok/s** | 2.02× over 28.8 tok/s with lookup alone |
| Numbers | **48.48 tok/s** | 7.10 tok/step, 99.4% MTP acceptance in a separate run |
| Korean | **30.6–30.8 tok/s** | 97.4% VRAM hit rate |
| Code | **21.79–26.5 tok/s** | 512-token outputs |
| Anthropic parallel tools | **30.45 tok/s** | 464.2 tok/s prefill · 0.73s TTFT |
| Expert residency | **44.5%** | (1,839 VRAM + 4,997 RAM) / 15,360 |
| Held-out perplexity | **3.1491** | `exact` |
| Greedy parity | **PASS** | `exact` |

The six-workload test included four 512-token generations and two post-prefill runs. **+22.8%** is the pooled throughput gain for the four equal-length generations (total decoded tokens divided by decode time). With `mtp_max=1` and `spec_min_p=0.85`, prompt lookup supplied the proposals in the fastest math run.

### Same engine, two more model families

| Workload | Qwen3.8-Flash-Next | Generic GGUF · DeepSeek-V4.1-Distill-Qwen-9B |
|---|---:|---:|
| Format | IQ3_XXS · 70.91 GB | Q4_K_M · 5.38 GB |
| 1K prefill | — | 2,662.6 tok/s |
| 4K prefill | **1,943.3 tok/s** | **2,557.2 tok/s** |
| 7.85K prefill | 1,904.0 tok/s | — |
| Numbers | 118.5–122.0 tok/s | — |
| Math | 101.4 tok/s | — |
| Code decode | 89.0 tok/s | 80.5–80.6 tok/s |
| Sustained 2.5K | 82.4 tok/s | — |
| Korean | 65.8 tok/s | — |
| Warm PPL | 3.966–4.000 | — |
| Memory | 100% of experts in VRAM + RAM · 0 B SSD expert reads | 7,210 MiB VRAM · 64K INT8 KV |

The GB labels above use binary units (GiB) for model sizes. Qwen ran with `fast`, `vram-only`, native MTP and lookup. SSD reads here count expert fetches during inference. [Earlier measurements](docs/BENCHMARKS.md) cover other configurations.

## What runs on your hardware?

Sizing guidance for Windows x64. Only the last row describes the benchmark laptop.

| VRAM | RAM | NVMe | Starting point |
|---:|---:|---|---|
| 16 GB | 32 GB | Single | Try a small single-file GGUF. Reduce context if KV memory is tight. |
| 16 GB | 64 GB | Dual | Try MoE offload with smaller GPU cache limits. Expect SSD reads. |
| 24 GB | 32 GB | Single | Start with the 9B GGUF. Lower `ram_mib` before trying Qwen MoE. |
| 24 GB | 64 GB | Dual | DeepSeek 1214 with striped experts or Qwen3.8 with resident experts. |

## Quick start

### 1. Clone and build

Open **x64 Developer PowerShell for Visual Studio** with Git, MSVC C++17, CUDA 13 with cuBLAS (`CUDA_PATH`), Rust (`rustc`) and Python 3.12. Python 3.10 is the runtime minimum. Use 3.11+ for packing and draft verification. The Windows build uses CMake with Ninja when available and otherwise calls the compilers directly.

```powershell
git clone https://github.com/kea9997/QALT.git
cd QALT
.\setup.ps1 -Build
```

Setup creates `.venv`, installs the [three runtime packages](requirements.txt), copies [the example](qalt.example.json) only if `qalt.json` is absent and builds for `sm_86`, `sm_89` and `sm_120`. With existing binaries, omit `-Build`. For a specific interpreter use `-Python`. Use `-SkipVenv` to install into that interpreter directly.

### 2. Check the environment and choose a model

```powershell
.\qalt.cmd doctor
```

Doctor also runs before setup with `python src\doctor.py`. Missing weights are expected on a fresh clone. Choose **A or B** below. In `qalt.json`, set `default_model` at the top level, alongside `models`. Paths resolve from the repository root. You can remove unused examples.

**A · 60-second GGUF check with a file you already have**

Set `"default_model": "local-gguf"`. Under `models` → `local-gguf`, replace `shards` with a one-element list such as `["models/my-model.gguf"]` or an absolute path in the same list. Match `quant` to the file. The sample uses `Q4_K_M` and INT8 KV. Use a supported layout with a compatible tokenizer and tensor types. Download and load time depend on the model.

**B · DeepSeek-V4.1-Flash-1214 on dual NVMe**

Download the seven `IQ2_XXS-Engram-Q3_K` shards from [AtomicChat](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) with the optional `hf` CLI or manually. Reserve space for the download and packed weights. Enter a fresh directory on the other NVMe for stripe A. Stripe B and the core stay under `models/ds1214`.

```powershell
hf download AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF --include "IQ2_XXS-Engram-Q3_K/*.gguf" --local-dir downloads/ds1214
$a = Read-Host "Stripe A folder on second NVMe"
.\.venv\Scripts\python.exe src/qalt_pack.py pack-deepseek --shards downloads/ds1214/IQ2_XXS-Engram-Q3_K --out-a "$a" --out-b models/ds1214 --ratio 61:39
```

Set `"default_model": "deepseek-v4.1-flash-1214-iq2-xxs"`. Keep the original Engram shard in place. The pack manifest records its path and both stripes. For prompt lookup alone, set `"eagle_path": null`. The measured draft head and expert ranking are separate local assets.

### 3. Launch and open the dashboard

```powershell
.\qalt.cmd doctor --strict
.\qalt-tray.cmd
Start-Process http://127.0.0.1:8089/
```

**For B without `models/hot_experts_general.bin`, replace the tray command with `.\qalt-server.cmd --no-prewarm-ram`** and open [the dashboard](http://127.0.0.1:8089/) in your browser. For a foreground server with the default settings, run `.\qalt-server.cmd`. Run one launcher at a time.

The tray starts in standby. Click the pink Q and send a message. The first request waits for the model to load. Idle unload defaults to 20 minutes. Keep the unauthenticated API on loopback. Automatic KV snapshots in `cache/kv_snapshots/` can contain recoverable prompt text. Use `.\qalt-server.cmd --no-auto-snapshot` to disable automatic saves.

## Connect agents & tools

Use the active ID from `GET /v1/models`. Examples use `local-gguf`. In Cline, Cursor or Open WebUI, choose the OpenAI-compatible provider and enter `http://127.0.0.1:8089/v1` if the client can reach the host loopback interface. Keys below are placeholders.

**curl · OpenAI / Anthropic (Bash)**

```bash
curl http://127.0.0.1:8089/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"local-gguf","max_tokens":128,"messages":[{"role":"user","content":"Explain KV caching."}]}'
curl http://127.0.0.1:8089/v1/messages -H 'Content-Type: application/json' \
  -H 'anthropic-version: 2023-06-01' -H 'x-api-key: local' \
  -d '{"model":"local-gguf","max_tokens":128,"messages":[{"role":"user","content":"Explain KV caching."}]}'
```

**Claude Code · PowerShell**

```powershell
$env:ANTHROPIC_BASE_URL = "http://127.0.0.1:8089"
$env:ANTHROPIC_API_KEY = "local"
$env:ANTHROPIC_MODEL = "local-gguf"
$env:CLAUDE_CODE_MAX_CONTEXT_TOKENS = "65536"
claude
```

**Python · OpenAI SDK** (`python -m pip install openai`)

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8089/v1", api_key="local")
reply = client.chat.completions.create(
    model="local-gguf", max_tokens=128,
    messages=[{"role": "user", "content": "Explain KV caching."}],
)
print(reply.choices[0].message.content)
```

**Hermes Agent** · Merge this provider into `config.yaml` and select `custom:local-qalt`.

```yaml
providers:
  local-qalt:
    base_url: http://127.0.0.1:8089/v1
    api_mode: chat_completions
    api_key: local-only
    default_model: local-gguf
    context_length: 65536
    models:
      local-gguf:
        context_length: 65536
```

## Advanced settings

<details>
<summary>Pack models and tune storage</summary>

Run `.\qalt.cmd probe --drives X:,Y:` with your drive letters to measure reads. For [pack_deepseek](src/pack_deepseek.py), `--shards` takes a directory, `--out-a` and `--out-b` select destinations, and `--ratio` takes two positive percentages totaling 100. Resume an interrupted pack with identical arguments. A completed pack has `model.json`.

Qwen3.8 reads both GGUF shards in order. Set `mtp_dir` to the matching draft directory. Start with the sample’s `balanced` and `cap16` settings. Check residency in `/api/status` before trying `fast` with `vram-only`.

</details>

<details>
<summary>Train an MTP draft head</summary>

Install [training dependencies](eagle/requirements.txt) in a separate environment with `python -m pip install -r eagle/requirements.txt`. The [EAGLE guide](eagle/README.md) documents the 1017 experiment. For 1214, keep `eagle_1214.bin`, `shortlist_1214.i32` and `training_1214.json` together in `eagle/`. Use a matching head for each checkpoint.

</details>

<details>
<summary>Routing presets</summary>

- `exact` keeps all selected routes. Use it for parity checks.
- `balanced` prunes routes conservatively to reduce transfers.
- `fast` favors cached experts. Check quality on your own prompts before switching.

Change presets while idle in the dashboard or start with `.\qalt-server.cmd --preset exact`.

</details>

<details>
<summary>Linux and multi-GPU readiness</summary>

`bash build_linux.sh --universal` builds the [CUDA probe](docs/LINUX_MULTIGPU.md). Inference currently runs on one Windows GPU. Linux inference and GPU pooling remain unverified.

</details>

## Roadmap

Port the Windows storage and worker layers to Linux, verify single-GPU output parity, then measure peer transfers and failure recovery across devices.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for build checks. Include GPU, quantization, routing preset and prompt length with benchmark reports. **Star [QALT](https://github.com/kea9997/QALT)** to find the project again or share it with someone sizing a local inference rig.

## License

[MIT](LICENSE) · [ggml attribution](src/LICENSE-ggml.txt). Model and tokenizer licenses apply separately.
