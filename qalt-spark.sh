#!/usr/bin/env bash
# Linux CLI launcher for QALT-Spark on NVIDIA DGX Spark (GB10 unified memory).
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:$root/bin:${LD_LIBRARY_PATH:-}"
export QALT_UNIFIED_MEM=1
export PYTHONUTF8=1

PY="${QALT_PYTHON:-python3}"
if [ -x "$root/.venv/bin/python3" ]; then
    PY="$root/.venv/bin/python3"
fi

usage() {
    echo "Usage: qalt-spark.sh {doctor|server|server-prefill|server-fast|pack-deepseek|chat} [args...]"
    echo "  doctor        $PY src/doctor.py"
    echo "  server        $PY src/server.py --auto-snapshot"
    echo "  server-prefill  DeepSeek 1214 on GB10, unified pool, CED, INT8 index and experts, Engram read-ahead"
    echo "  server-fast     server-prefill plus lossless router packing, Q5, attention and sparse decode"
    echo "  pack-deepseek $PY src/qalt_pack.py pack-deepseek [--single-drive ...]"
    echo "  chat          $PY src/server.py chat passthrough (use server for HTTP)"
}

cmd=${1:-}
shift || true
case "$cmd" in
    doctor)
        exec "$PY" "$root/src/doctor.py" "$@"
        ;;
    server)
        exec "$PY" "$root/src/server.py" --auto-snapshot "$@"
        ;;
    server-fast|server-prefill)
        if [[ "$cmd" == server-fast ]]; then
            export QALT_SPARK_TOP_P="${QALT_SPARK_TOP_P:-1}"
            set -- --spark-router --spark-q5 --spark-compact-index --spark-attn \
                --spark-gpu-sample --spark-engram-cache --spark-decode-cache "$@"
        fi
        # Only matters with --no-spark-int8-experts: DP4A beats FP16 up to about 48 tokens per expert.
        export TC_FUSED_PREFILL_MAX="${TC_FUSED_PREFILL_MAX:-48}"
        exec "$PY" "$root/src/server.py" --auto-snapshot --tc-prefill --no-prewarm-ram \
            --spark-ced --spark-encoder-cache --spark-index --spark-index-tile --spark-read-ahead \
            --spark-engram-io 64 --spark-attn-tile 16 --spark-int8-index --spark-int8-experts --spark-fused-norm "$@"
        ;;
    pack-deepseek)
        exec "$PY" "$root/src/qalt_pack.py" pack-deepseek "$@"
        ;;
    chat)
        exec "$PY" "$root/src/server.py" --auto-snapshot "$@"
        ;;
    -h|--help|help|"")
        usage
        ;;
    *)
        echo "Unknown subcommand: $cmd" >&2
        usage >&2
        exit 2
        ;;
esac
