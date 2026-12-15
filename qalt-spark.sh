#!/usr/bin/env bash
# Linux CLI launcher for QALT on NVIDIA DGX Spark (GB10 unified memory).
# Replaces qalt.cmd / qalt-server.cmd on Linux. Windows batch files are untouched.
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
    echo "Usage: qalt-spark.sh {doctor|server|pack-deepseek|chat} [args...]"
    echo "  doctor        $PY src/doctor.py"
    echo "  server        $PY src/server.py --auto-snapshot"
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
