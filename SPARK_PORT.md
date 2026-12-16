# QALT-Spark (NVIDIA DGX Spark / GB10 `sm_121a` Linux aarch64 Port)

For a built and configured DeepSeek 1214 installation, run `./qalt-start.sh` to launch the optimized API in the background on port 8089. Check it with `./qalt-start.sh status` and stop it cleanly with `./qalt-start.sh stop`. See the [decode report](docs/SPARK_DECODE.md) and [prefill report](docs/SPARK_PREFILL.md) for the current settings and measurements.

Fork/port of [`kea9997/QALT`](https://github.com/kea9997/QALT) optimized for **NVIDIA DGX Spark (Grace Blackwell GB10)** — `aarch64`, `sm_121a`, CUDA 13.0, **128 GB unified memory** (~121 GiB Linux usable), single NVMe.

## Key Porting Changes

1. **Shared Platform Abstraction (`src/platform.hpp`)**
   - Portable environment variables (`env_has`, `env_str`, `env_wstr`), UTF-32 `wchar_t*` ↔ UTF-8 path conversion (preserving the C ABI in `qalt_core.h`), aligned host allocations, and Linux `/proc/meminfo` unified-memory queries.
2. **CUDA Core & POSIX Async NVMe (`src/async_disk.hpp`, `src/stripes.hpp`, `src/core.cu`, `src/decoder.cuh`, `src/layer_prefill.cuh`, `src/expert_cache.hpp`, `src/CMakeLists.txt`, etc.)**
   - `OverlappedFile<lanes>` ported to POSIX `open(O_RDONLY | O_DIRECT)` (with automatic fallback) + `pread()` on a C++17 worker thread pool + `wait_any()` multi-drive completion waiting.
   - `TWIN_API` exports all 39 C symbols in `bin/libv5090_core.so`.
   - **GB10 Unified Memory 2-tier mode**: uses `std::max(cudaFree, MemAvailable)` for headroom checks, supports `gpu_mib` up to ~110,000 MiB, and runs with `ram_mib = 0` (eliminating redundant RAM expert-cache slabs on unified memory).
   - Native Linux CMake build for `v5090_core` (`sm_121a`, CUDA 13.0).
3. **ARM64 NEON + DotProd CPU Worker (`src/worker.cpp`, `src/worker_int8.hpp`, `src/qwen_cpu_moe.hpp`)**
   - Full ARM64 NEON + `vdotq_s32` (`__ARM_FEATURE_DOTPROD`) + portable scalar fallback across all supported quant types (`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, ternary type 42).
   - Verified **bit-for-bit identical** to x86 AVX2 kernels across all 24 single-row kernel tests.
4. **GB10 Prefill & Decode Kernels (`src/spark_expert_i8.cuh`, `src/spark_index_i8.cuh`, `src/spark_fused.cuh`, `src/decode_attention.cuh`, `src/spark_q5.cuh`, `src/router_pack.hpp`)**
   - INT8 Tensor Core packed IQ expert prefill, INT8 indexer scoring, fused norm/mix/RoPE, 64 in-flight Engram reads, CED prefill, and lossless BF16 router compaction + shared-KV decode attention.
5. **Python Runtime, GB10 Budgeting & Single-NVMe Packaging (`src/*.py`, `build_spark.sh`, `qalt-spark.sh`, `qalt-start.sh`, `qalt.spark.example.json`)**
   - Cross-platform `libv5090_core.so` loading, `/proc/meminfo` host/unified VRAM checks (`free_vram_mib()` GB10 fallback), automatic unified GPU pool budgeting (`ram_mib=0, QALT_UNIFIED_MEM=1`), and `--single-drive` NVMe packing.

## Verified on NVIDIA DGX Spark (`NVIDIA GB10`, `aarch64`, CUDA 13.0)

- `bin/libv5090_core.so` (39 exported `qalt_*`/`decoder_*` symbols) builds cleanly for `sm_121a`.
- `build/spark/qalt_cuda_probe`: `GPU 0: NVIDIA GB10 (sm_121) — cuBLAS and FP4/FP8 round trip passed`.
- `./qalt-spark.sh doctor`: Python 3.12, `numpy`, `regex`, `jinja2`, `nvcc`, `cmake`, `nvidia-smi`, `libv5090_core.so`, `qalt.json`, unified memory detection all **PASS**.
- `./qalt-spark.sh server-fast`: verified up to 151,953-token prefill (**1,453 tok/s**, 104.57 s TTFT) and ~19.7–20.7 tok/s 20K decode on `DeepSeek-V4.1-Flash-1214` (`1M` context allocated, 2.22 GiB KV cache).

## Build & Run on DGX Spark

```bash
# Build native sm_121a library
./build_spark.sh

# Preflight diagnostics
./qalt-spark.sh doctor

# Start optimized server in background (port 8089, 1M context, auto-load, 20-min idle unload)
./qalt-start.sh

# Or run foreground on localhost only
./qalt-spark.sh server-fast --host 127.0.0.1 --port 8089 --snapshot-namespace spark-decode-v1
```

## DeepSeek-V4.1-Flash-1214 (223 GB) on a Single DGX Spark

> **Disk note:** Downloading the 7 raw GGUF shards (`207.6 GiB`) and packing into `models/ds1214/` (`130 GiB`) temporarily requires ~355 GiB of free space. Shard `00003` (`78.7 GiB`, Engram Q3_K table) is referenced directly without copying and **must be kept in place**; after packing succeeds, the other 6 raw shards (`00001`, `00002`, `00004`–`00007`) can optionally be deleted to reclaim ~129 GiB.

Ensure no other large GPU server is occupying unified memory (~110 GiB free needed), then:

```bash
hf download AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF \
  --include "IQ2_XXS-Engram-Q3_K/*.gguf" --local-dir downloads/ds1214

./qalt-spark.sh pack-deepseek --single-drive \
  --shards downloads/ds1214/IQ2_XXS-Engram-Q3_K \
  --out-a models/ds1214

cp qalt.spark.example.json qalt.json
./qalt-start.sh
```
