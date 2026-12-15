#!/usr/bin/env bash
# Build bin/libv5090_core.so on NVIDIA DGX Spark (GB10, sm_121a).
# Linux/aarch64 only. On Windows use build.cmd instead.
set -euo pipefail

if [[ $(uname -s) != Linux ]]; then
    echo "Requires Linux (DGX Spark). On Windows run build.cmd." >&2
    exit 1
fi

export PATH=/usr/local/cuda/bin:$PATH

if ! command -v nvcc >/dev/null 2>&1; then
    echo "nvcc not found. Install CUDA 13.0 and ensure /usr/local/cuda/bin is on PATH." >&2
    exit 1
fi

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
build="$root/build/spark"

cmake -S "$root/src" -B "$build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=121a
cmake --build "$build" --config Release --target v5090_core --parallel 8

lib="$root/bin/libv5090_core.so"
if [[ ! -s $lib ]]; then
    echo "Build finished but $lib is missing." >&2
    exit 1
fi
echo "Built $lib"
