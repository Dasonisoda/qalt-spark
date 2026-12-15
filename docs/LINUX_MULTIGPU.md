# QALT on Linux and two RTX 3090 GPUs

[English](../README.md) · [한국어](../README_KO.md)

**Sprint 23E readiness** covers a standalone CUDA build and device check. The inference engine still runs on Windows, with one active GPU. Linux inference, pooled VRAM, model sharding and multi-GPU speedups remain unverified. The Windows universal fatbin contains `sm_86` code, but a Windows DLL cannot be loaded as a Linux shared object.

## Build the probe

Use an available Linux x86-64 development host with Bash, CMake 3.24+, a C++17 host compiler supported by NVCC, Make or Ninja, and CUDA 13 with cuBLAS. Put `nvcc` on PATH or set `CUDACXX` before the first configure. A compatible NVIDIA driver and an available GPU are needed to run the executable. Building does not start inference or contact any other host.

From the repository root, choose one build. The default targets both RTX 3090 cards because each is `sm_86`. The universal option also builds for RTX 40 and RTX 50.

```bash
bash build_linux.sh               # 86-real
bash build_linux.sh --universal   # 86-real, 89-real, 120-real, 120-virtual
```

The script runs CMake against `src/` in `build/linux/`. On non-Windows hosts the [CMake project](../src/CMakeLists.txt) builds only [qalt_cuda_probe](../tests/linux_cuda_probe.cu). It links cuBLAS and compiles the production [FP4/FP8 helpers](../src/low_precision.cuh) without the Windows worker, MSVC options, `delayimp` or DLL delay loading. Windows still uses `.\build.cmd --universal`.

## Check devices when the host is available

Inspect the local device list and topology before selecting IDs. The commands below assume local GPUs 0 and 1 are available. With a multi-configuration CMake generator, look for the binary under `build/linux/Release/`.

```bash
nvidia-smi -L
nvidia-smi topo -m
CUDA_VISIBLE_DEVICES=0 ./build/linux/qalt_cuda_probe
CUDA_VISIBLE_DEVICES=1 ./build/linux/qalt_cuda_probe
CUDA_VISIBLE_DEVICES=0,1 ./build/linux/qalt_cuda_probe
```

- A single visible GPU is numbered 0 inside the process. Confirm each individual run reports the intended GPU, `sm_86`, cuBLAS initialization and a passing FP4/FP8 round trip.
- The combined run should list two GPUs and report peer-access capability for **both directions**. Missing devices, CUDA errors or failed conversions return a nonzero exit code. Confirm the device count separately. The probe accepts one device.
- Peer access can be unavailable even when both cards pass. The check does not enable peer access or measure transfer speed. Keep a pinned-host staging path in the design. Do not assume that two cards provide one contiguous allocation.
- If compilation fails, check `nvcc --version`, `cmake --version` and the selected host compiler. If the probe cannot launch a kernel, check the compiled architectures and the driver. Keep a separate build directory for a different toolkit or compiler.

## Port and validation roadmap

| Stage | Proposed work | Exit check |
|---|---|---|
| Linux host layer | Replace Win32 overlapped reads in `async_disk.hpp`, memory APIs in `expert_cache.hpp`, file handling in `hidden.hpp` and Windows worker dependencies in `worker.cpp`. Adapt `twin.h` exports, dynamic loading, process control and telemetry. | Build a native shared library and load it locally. Verify read offsets, cancellation, allocation failures and unload. |
| Single GPU | Bind the decoder to an explicit device. Keep allocations, streams, graphs, cuBLAS handles, KV slots and cleanup on their owning device. | Run the same inputs independently on each card. Compare exact logits, greedy output, rollback, recall and KV restoration. Test both API formats. |
| Two GPUs | First isolate one worker per card with distinct ports and cache namespaces. For one model across both cards, prototype expert partitioning with the KV timeline on the primary GPU. Measure peer copies and host staging separately. | Compare each approach with a single-card baseline at the same prompt lengths, preset, cache state and context. Report TTFT, prefill, decode, transfer volume and peak memory per device. |
| Recovery | Handle peer unavailability, out-of-memory conditions, failed worker startup and cancellation. | Confirm no stale KV, memory leaks or hung requests across reloads. Repeat the Windows universal build and regression checks. |

Until those checks pass, use the probe for readiness only. The [published benchmarks](../README.md#benchmarks) come from a single RTX 5090 Laptop GPU.
