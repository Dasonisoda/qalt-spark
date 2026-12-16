<p align="center"><a href="README.md">English</a> | <a href="README_KO.md">한국어</a></p>
<p align="center">
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/License-MIT-ff2d87"></a>
  <img alt="NVIDIA DGX Spark GB10 sm_121a" src="https://img.shields.io/badge/NVIDIA_DGX_Spark-GB10_sm__121a-76b900">
  <img alt="Linux aarch64 + CUDA 13.0" src="https://img.shields.io/badge/Linux_aarch64-CUDA_13.0-38f6d2">
  <img alt="OpenAI and Anthropic API" src="https://img.shields.io/badge/API-OpenAI_%26_Anthropic-ff2d87">
  <a href="requirements.txt"><img alt="3 Runtime Deps" src="https://img.shields.io/badge/Runtime-3_deps-38f6d2"></a>
</p>

# QALT-Spark

Linux `aarch64` / **NVIDIA DGX Spark (GB10, `sm_121a`)** port and optimization of [`kea9997/QALT`](https://github.com/kea9997/QALT).

Run the **223 GB `DeepSeek-V4.1-Flash-1214`** MoE model (`IQ2_XXS-Engram-Q3_K`) on a **single DGX Spark (128 GB unified memory, single NVMe)** with **1M (`1,048,576`) context**, **~1,044–1,453 tok/s** long-prompt prefill, and **~18–20.7 tok/s** decode — with no PyTorch runtime dependency.

[Overview](#overview) · [Benchmarks](#benchmarks-on-dgx-spark) · [Installation](#installation) · [Running the Server](#running-and-loading-the-server) · [Connect Clients](#connect-clients--agents) · [Uninstall](#uninstall--cleanup)

## Overview

Upstream [QALT](https://github.com/kea9997/QALT) is a Windows x64 3-tier CUDA MoE engine (`VRAM ↔ Pinned RAM ↔ Dual NVMe`). **QALT-Spark** ports the engine to Linux `aarch64` and redesigns its memory and compute paths for **NVIDIA Grace Blackwell GB10 (DGX Spark)**:

- **2-Tier Unified Memory Pool (`VRAM/Unified ↔ Single NVMe`)**: Eliminates redundant host-RAM expert copies (`ram_mib = 0`) and dedicates up to ~100 GiB (`gpu_mib = 100352`) directly as the GPU hot-expert pool — keeping ~80% of all 15,360 routed experts resident in unified memory (`99.4–99.9%` decode hit rate).
- **Native 1M (`1,048,576`) Context**: MLA compressed KV + NVFP4 LongKV fits the entire 1M context in **2.22 GiB**.
- **GB10 Prefill Optimizations (`server-prefill` / `server-fast`)**:
  - **INT8 Tensor Core Experts & Indexer** (`src/spark_expert_i8.cuh`, `src/spark_index_i8.cuh`): multiplies packed IQ experts directly on GB10 INT8 Tensor Cores without expanding weights to FP16 in LPDDR.
  - **CED Prefill & Encoder Cache**: skips layers 21–39 before the protected prompt tail and retains prefill experts in unused unified pool slots.
  - **Fused Norm/Mix & 64 In-Flight Engram Reads** (`src/spark_fused.cuh`): fuses mixing/normalization/rotation and overlaps 4 KiB random Engram reads with GPU compute.
- **GB10 Decode Optimizations (`server-fast`)**: Lossless F32→BF16 router compaction, specialized Q5_K dense kernels, shared-KV tile decode attention, compact long-context indexer, and guarded partial top-p sampling — bit-identical top-1 tokens and logits across verified evaluation streams.
- **Portable Linux Core**: POSIX `O_DIRECT`/`pread` async disk I/O (`src/async_disk.hpp`), ARM64 NEON + DotProd CPU worker (`src/worker.cpp`), and `/proc/meminfo` unified-memory budgeting.
- **Dual Native APIs + Web Dashboard**: OpenAI (`/v1/chat/completions`), Anthropic (`/v1/messages`), streaming, parallel tool calls, automatic idle unload to standby (`0 MiB` model memory), and KV disk snapshots.
- **Three Architectures in One Binary (`libv5090_core.so`)**: `deepseek41` (`DeepSeek-V4.1-Flash-1214`, fully verified and tuned on DGX Spark), `generic_gguf` (Llama, Qwen2/3/3.5/4, smoke-tested on DGX Spark), and `qwen_moe` (`Qwen3.8-Flash-Next`, compiled & ported to Linux unified memory / ARM64 NEON; not yet end-to-end benchmarked on DGX Spark).
- **Minimal Runtime Dependencies**: Python 3.10+ with only `numpy`, `regex`, and `jinja2` (no PyTorch).

> Upstream Windows x64 scripts (`setup.ps1`, `build.cmd`, `qalt*.cmd`) are preserved; for Windows usage and RTX 5090 benchmarks, see [`kea9997/QALT`](https://github.com/kea9997/QALT).

## Benchmarks on DGX Spark

Measured on a single **NVIDIA DGX Spark** (GB10, `sm_121a`, 128 GB unified memory / 121.6 GiB Linux usable, CUDA 13.0, single NVMe) with `DeepSeek-V4.1-Flash-1214` (`IQ2_XXS-Engram-Q3_K`, `1M` context allocated, `preset=fast`, `gpu_mib=100352`, `ram_mib=0`, Prompt Lookup ON):

| Metric | Baseline (initial port) | Phase 1 (`server-prefill` / `server-fast`) | Phase 2 (INT8 Tensor Core, current default) |
|---|---:|---:|---:|
| **6.5K Prefill TTFT** (cold after load) | 41.85 s (`156.9 tok/s`) | 23.01 s (`285.4 tok/s`) | **15.59 s (`421 tok/s`)** |
| **12.6K Prefill TTFT** | 73.99 s (`171.1 tok/s`) | 25.93 s (`488.2 tok/s`) | **12.13 s (`1,044 tok/s`)** |
| **32.4K Prefill TTFT** | — | 52.14 s (`621.5 tok/s`) | **23.17 s (`1,398 tok/s`)** |
| **152K Prefill TTFT** | — | 234.98 s (`646.7 tok/s`) | **104.57 s (`1,453 tok/s`)** |
| **Warm KV Reuse Follow-up** | 0.78 s | 0.33 s | **0.23–0.28 s** |
| **20K Context Decode** | 18.38–19.33 tok/s | **19.67–20.71 tok/s** (+7.0–7.5%) | **19.67–20.71 tok/s** |
| **Python Code Generation (506 tok)** | 19.10 tok/s | **19.96 tok/s** | **19.96 tok/s** |

Full methodology, perplexity parity checks, ablation tables, and flags:
- [Prefill Report (`docs/SPARK_PREFILL.md`)](docs/SPARK_PREFILL.md)
- [Decode & PPL Verification (`docs/SPARK_DECODE.md`)](docs/SPARK_DECODE.md)
- [Porting Architecture (`SPARK_PORT.md`)](SPARK_PORT.md)
- [Engineering Log (`ENGINEERING_LOG.md`)](ENGINEERING_LOG.md)

## Installation

### Prerequisites

- **Hardware**: NVIDIA DGX Spark (GB10, `aarch64`, 128 GB unified memory)
- **Software**: Linux (`aarch64`), CUDA 13.0 (`nvcc`, cuBLAS in `/usr/local/cuda`), CMake 3.24+, GCC/G++ (C++17), Python 3.11+ (3.10+ minimum for runtime), `curl`, `flock` (`util-linux`)
- **Disk space** (for `DeepSeek-V4.1-Flash-1214`): ~355 GiB during download + packing (~210 GiB after optionally deleting the 6 non-Engram raw shards)

### 1. Clone, create virtual environment, and build

```bash
git clone https://github.com/bjh1004/qalt-spark.git
cd qalt-spark

# Create Python venv and install the 3 runtime dependencies (no PyTorch)
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Copy the DGX Spark configuration template
cp qalt.spark.example.json qalt.json

# Build native sm_121a shared library (bin/libv5090_core.so)
./build_spark.sh

# Verify environment, GPU, unified memory budget, and library
./qalt-spark.sh doctor
```

### 2. Prepare a model

Choose **Option A** (full 223 GB DeepSeek-V4.1-Flash-1214) or **Option B** (any supported single-file GGUF).

**Option A · DeepSeek-V4.1-Flash-1214 (`IQ2_XXS-Engram-Q3_K`, single NVMe)**

```bash
# Install Hugging Face CLI if needed: .venv/bin/pip install huggingface_hub
hf download AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF \
  --include "IQ2_XXS-Engram-Q3_K/*.gguf" \
  --local-dir downloads/ds1214

# Pack into models/ds1214 for single-NVMe DGX Spark
./qalt-spark.sh pack-deepseek --single-drive \
  --shards downloads/ds1214/IQ2_XXS-Engram-Q3_K \
  --out-a models/ds1214
```

- `qalt.spark.example.json` already sets `"default_model": "deepseek-v4.1-flash-1214-iq2-xxs"` with `gpu_mib: 100352`, `ram_mib: 0`, and `ctx: 1048576`.
- **Keep Shard `00003` (Engram Q3_K table, ~78.7 GiB) in place** — the pack manifest references it directly without copying. Once packing finishes and is verified, you may optionally delete the other 6 raw shards (`00001`, `00002`, `00004`–`00007`) to reclaim ~129 GiB of disk space (re-packing later will require re-downloading them).

**Option B · Single-file GGUF (quick smoke test)**

Edit `qalt.json` to set `"default_model": "local-gguf"` and point `models.local-gguf.shards` to your `.gguf` file (e.g., `["models/your-model.gguf"]`), matching `quant` to the file.

Run strict preflight verification before launching:

```bash
./qalt-spark.sh doctor --strict
```

## Running and Loading the Server

> Stop other large GPU workloads before loading the 223 GB DeepSeek model so ~110 GiB of unified memory is available.

### Recommended: Background launcher (`qalt-start.sh`)

```bash
# Start DeepSeek-V4.1-Flash-1214 in background on port 8089
# (server-fast, 1M ctx, auto-load, 20-min idle unload)
./qalt-start.sh

# Check status / health
./qalt-start.sh status

# Inspect the exact server command without starting
./qalt-start.sh --dry-run

# Cleanly unload model (~108 GiB) and stop the server
./qalt-start.sh stop
```

- Logs and PID are written to `logs/qalt-ds1214.log` and `logs/qalt-ds1214.pid`.
- `qalt-start.sh` binds to `0.0.0.0:8089` without authentication — use only on a trusted LAN, or launch with `--host 127.0.0.1` below for localhost-only access.
- If the server is already running, re-running `./qalt-start.sh` checks `/health` and leaves the active session untouched.

### Direct foreground modes (`qalt-spark.sh`)

```bash
# Localhost-only, full prefill + decode optimizations (recommended)
./qalt-spark.sh server-fast --host 127.0.0.1 --port 8089 --snapshot-namespace spark-decode-v1

# Start in standby (0 MiB model memory; loads automatically on first API request)
./qalt-spark.sh server-fast --host 127.0.0.1 --port 8089 --standby --auto-load

# Prefill optimizations only (without decode optimizations)
./qalt-spark.sh server-prefill --host 127.0.0.1 --port 8089

# Baseline server / generic GGUF model
./qalt-spark.sh server --host 127.0.0.1 --port 8089 --no-prewarm-ram
```

### Manual model loading, unloading, and stopping

- **Web Dashboard**: Open `http://127.0.0.1:8089/` in a browser.
- **Health & Status**:
  ```bash
  curl http://127.0.0.1:8089/health
  curl http://127.0.0.1:8089/v1/models
  ```
- **Load / Unload model via API** (without exiting the HTTP server):
  ```bash
  curl -X POST http://127.0.0.1:8089/api/model/load
  curl -X POST http://127.0.0.1:8089/api/model/unload
  ```
- **Clean manual shutdown** (important: always unload the model before sending `SIGTERM` so the forked GPU worker releases unified memory cleanly):
  ```bash
  curl -sf -X POST http://127.0.0.1:8089/api/model/unload && kill "$(cat logs/qalt-ds1214.pid)"
  ```
  Wait 1–2 seconds after exit for the OS to reclaim memory before starting another GPU workload.

## Connect Clients & Agents

**curl (OpenAI & Anthropic APIs)**

```bash
# OpenAI Chat Completions
curl http://127.0.0.1:8089/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash-1214-iq2-xxs","max_tokens":128,"messages":[{"role":"user","content":"Explain KV caching briefly."}]}'

# Anthropic Messages API
curl http://127.0.0.1:8089/v1/messages \
  -H 'Content-Type: application/json' \
  -H 'anthropic-version: 2023-06-01' -H 'x-api-key: local' \
  -d '{"model":"deepseek-v4.1-flash-1214-iq2-xxs","max_tokens":128,"messages":[{"role":"user","content":"Explain KV caching briefly."}]}'
```

**Python (OpenAI SDK)**

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8089/v1", api_key="local")
reply = client.chat.completions.create(
    model="deepseek-v4.1-flash-1214-iq2-xxs",
    max_tokens=256,
    messages=[{"role": "user", "content": "Explain KV caching briefly."}],
)
print(reply.choices[0].message.content)
```

**Claude Code**

```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:8089"
export ANTHROPIC_API_KEY="local"
export ANTHROPIC_MODEL="deepseek-v4.1-flash-1214-iq2-xxs"
claude
```

## Uninstall & Cleanup

QALT-Spark is completely self-contained inside its repository directory (no system-wide binaries, systemd units, or global Python packages are installed).

1. **Stop the running server** (unload model first so unified memory is freed):
   ```bash
   cd /path/to/qalt-spark
   ./qalt-start.sh stop
   # Or, if started manually:
   # curl -sf -X POST http://127.0.0.1:8089/api/model/unload || true
   # pkill -f "src/server.py"
   ```
2. **Optional — partial cleanup** (keep the repo, remove caches/build/models):
   ```bash
   rm -rf build/ bin/libv5090_core.so cache/ logs/ runs/ .venv/
   # Also remove downloaded & packed weights if no longer needed:
   rm -rf downloads/ models/
   ```
3. **Full removal**:
   ```bash
   cd ..
   rm -rf qalt-spark
   ```
   *(If you used `hf download`, you may also clear `~/.cache/huggingface` if desired.)*

## Documentation

- [SPARK_PORT.md](SPARK_PORT.md) — Linux `aarch64` / DGX Spark porting summary & architecture
- [docs/SPARK_PREFILL.md](docs/SPARK_PREFILL.md) — Phase 1 & Phase 2 (INT8 Tensor Core) prefill optimizations, benchmarks, and feature flags
- [docs/SPARK_DECODE.md](docs/SPARK_DECODE.md) — Decode optimizations, perplexity parity verification, and shutdown notes
- [ENGINEERING_LOG.md](ENGINEERING_LOG.md) — Detailed engineering log and hardware analysis
- [CONTRIBUTING.md](CONTRIBUTING.md) — Build and verification checklist

## Acknowledgments

Huge thanks to **[`kea9997`](https://github.com/kea9997)** for creating and open-sourcing **[`QALT`](https://github.com/kea9997/QALT)**. Its PyTorch-free CUDA/C++17 MoE architecture, low-bit IQ/Q3_K Engram kernels, MLA/NVFP4 KV cache design, and clean single-binary multi-architecture engine made this NVIDIA DGX Spark port possible.

## License & Attribution

- [MIT License](LICENSE) · [ggml attribution](src/LICENSE-ggml.txt)
- Forked and ported from [`kea9997/QALT`](https://github.com/kea9997/QALT). Model and tokenizer licenses apply separately.
