# QALT-Spark (NVIDIA DGX Spark / GB10 `sm_121a` Linux aarch64 Port)

For a built and configured DeepSeek 1214 installation, run `./qalt-start.sh` to launch the optimized API in the background on port 8089. Check it with `./qalt-start.sh status`. See the [decode report](docs/SPARK_DECODE.md) and [prefill report](docs/SPARK_PREFILL.md) for the current settings and measurements.

Fork/port of [`kea9997/QALT`](https://github.com/kea9997/QALT) optimized for **NVIDIA Grace Blackwell GB10 (DGX Spark / ASUS Ascent GX10)** — `aarch64`, `sm_121a`, CUDA 13.0, **128 GB unified memory** (121 GiB Linux usable), single NVMe.

## Key Porting Changes

1. **Shared Platform Abstraction (`src/platform.hpp`)**
   - Portable environment variables (`env_has`, `env_str`, `env_wstr`), UTF-32 `wchar_t*` ↔ UTF-8 path conversion (preserving the C ABI in `qalt_core.h`), aligned host allocations, and Linux `/proc/meminfo` unified-memory queries.
2. **CUDA Core & POSIX Async NVMe (`src/async_disk.hpp`, `src/stripes.hpp`, `src/core.cu`, `src/decoder.cuh`, `src/layer_prefill.cuh`, `src/expert_cache.hpp`, `src/CMakeLists.txt`, etc.)**
   - `OverlappedFile<lanes>` ported to POSIX `open(O_RDONLY | O_DIRECT)` (with automatic fallback) + `pread()` on a 3-worker C++17 thread pool + `wait_any()` multi-drive completion waiting.
   - `TWIN_API` exports all 39 C symbols in `bin/libv5090_core.so`.
   - **GB10 Unified Memory 2-tier mode**: uses `std::max(cudaFree, MemAvailable)` for headroom checks, supports `gpu_mib` up to ~110,000 MiB, and runs with `ram_mib = 0` (eliminating redundant RAM expert-cache slabs on unified memory).
   - Native Linux CMake build for `v5090_core` (`sm_121a`, CUDA 13.0).
3. **ARM64 NEON + DotProd CPU Worker (`src/worker.cpp`, `src/worker_int8.hpp`, `src/qwen_cpu_moe.hpp`)**
   - Full ARM64 NEON + `vdotq_s32` (`__ARM_FEATURE_DOTPROD`) + portable scalar fallback across all supported quant types (`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, ternary type 42).
   - Verified **bit-for-bit identical** to x86 AVX2 kernels across all 24 single-row kernel tests.
4. **Python Runtime, GB10 Budgeting & Single-NVMe Packaging (`src/*.py`, `build_spark.sh`, `qalt-spark.sh`, `qalt.spark.example.json`)**
   - Cross-platform `libv5090_core.so` loading, `/proc/meminfo` host/unified VRAM checks (`free_vram_mib()` GB10 fallback), automatic unified GPU pool budgeting (`gpu_mib=98304, ram_mib=0, QALT_UNIFIED_MEM=1`), and `--single-drive` NVMe packing.

## Verified on GX10 (`NVIDIA GB10`, `aarch64`, CUDA 13.0)

- `bin/libv5090_core.so` (8.0 MB, 39 exported `qalt_*`/`decoder_*` symbols) built cleanly for `sm_121a`.
- `build/spark/qalt_cuda_probe`: `GPU 0: NVIDIA GB10 (sm_121) — cuBLAS and FP4/FP8 round trip passed`.
- `./qalt-spark.sh doctor`: Python 3.12, `numpy`, `regex`, `jinja2`, `nvcc`, `cmake`, `nvidia-smi`, `libv5090_core.so`, `qalt.json`, unified memory detection all **PASS**.
- `./qalt-spark.sh server --port 18089 --no-prewarm-ram`: booted in 2s at 0 MiB VRAM standby, `/api/status` & `/v1/models` HTTP 200, `free_vram_mib()` returns live `MemAvailable`.

## Build & Run on GX10

```bash
# Build native sm_121a library
ssh gx10 'cd ~/work2/qalt-spark && ./build_spark.sh'

# Preflight diagnostics
ssh gx10 'cd ~/work2/qalt-spark && ./qalt-spark.sh doctor'

# Start server (standby at 0 MiB VRAM, loads on first request)
ssh gx10 'cd ~/work2/qalt-spark && ./qalt-spark.sh server --port 18089 --no-prewarm-ram'
```

## Next Step: DeepSeek-V4.1-Flash-1214 (223 GB) on 1 Spark

> **Disk note:** GX10 currently has ~307 GiB free (`GLM-5.3-Flash` occupies 103 GiB). Downloading the 223 GB raw GGUF shards + packing into stripes requires either freeing ~150 GiB first (or adding an in-place / shard-deleting pack mode).
>
> Once space is ready and `glm53-heretic-stop.sh` is run to free ~115 GiB RAM:
> ```bash
> hf download AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF \
>   --include "IQ2_XXS-Engram-Q3_K/*.gguf" --local-dir ~/work2/qalt-spark/downloads/ds1214
> ./qalt-spark.sh pack-deepseek --single-drive \
>   --shards ~/work2/qalt-spark/downloads/ds1214/IQ2_XXS-Engram-Q3_K \
>   --out-a ~/work2/qalt-spark/models/ds1214
> ./qalt-spark.sh server --port 18300 --no-prewarm-ram
> ```
