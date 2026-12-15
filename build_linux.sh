#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: bash build_linux.sh [--universal]"
    echo "Build the Linux CUDA readiness probe only (default sm_86)."
}
if (( $# > 1 )); then usage >&2; exit 2; fi
case "${1:-}" in
    '') arch=86-real ;;
    --universal) arch='86-real;89-real;120-real;120-virtual' ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac

if [[ $(uname -s) != Linux ]]; then
    echo "Requires Linux. On Windows run build.cmd --universal." >&2
    exit 1
fi
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
build="$root/build/linux"
cmake -S "$root/src" -B "$build" -DCMAKE_BUILD_TYPE=Release \
    "-DCMAKE_CUDA_ARCHITECTURES=$arch"
cmake --build "$build" --config Release --target qalt_cuda_probe --parallel
