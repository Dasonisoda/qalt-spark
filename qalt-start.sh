#!/usr/bin/env bash
# DeepSeek 1214 on GX10, 1M context, optimized prefill and decode, port 8089.
set -euo pipefail

root=$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")
cd "$root"
model=deepseek-v4.1-flash-1214-iq2-xxs
port=8089
url="http://127.0.0.1:$port"
cmd=("$root/qalt-spark.sh" server-fast --model "$model" --preset fast --ctx 1048576
     --host 0.0.0.0 --port "$port" --auto-load --idle-unload-min 20
     --snapshot-namespace spark-decode-v1)

case "${1:-start}" in
    --dry-run) printf '%q ' "${cmd[@]}"; echo; exit 0 ;;
    start|status) ;;
    *) echo "Usage: $0 [start|status|--dry-run]" >&2; exit 2 ;;
esac

umask 077
mkdir -p logs
exec 9>logs/qalt-ds1214.lock
flock -w 90 9
log="$root/logs/qalt-ds1214.log"
pid=
for ((i=0; i<90; ++i)); do
    if [[ -n "$pid" ]] && ! kill -0 "$pid" 2>/dev/null; then
        echo "QALT failed to start. See $log" >&2
        tail -n 12 "$log" >&2
        exit 1
    fi
    if body=$(curl --noproxy '*' -s --max-time 2 "$url/health"); then
        state=$(python3 -c '
import json, sys
h = json.load(sys.stdin)
if h.get("engine_name") != "QALT" or h.get("model") != sys.argv[1]:
    sys.exit("Port 8089 is already in use by another service or model.")
print(h["status"])
' "$model" <<< "$body")
        case "$state" in
            ok|standby)
                echo "QALT $model [$state]  http://$(hostname):$port/v1"
                exit 0 ;;
            loading) ;;
            *) echo "QALT status: $state" >&2; exit 1 ;;
        esac
    else
        rc=$?
        # A timeout or failed health request is not a free port.
        if [[ "$rc" != 7 ]]; then
            echo "Cannot check $url/health (curl $rc)." >&2
            exit 1
        fi
        if [[ -n "$pid" ]]; then sleep 1; continue; fi
        if [[ "${1:-start}" == status ]]; then
            echo "QALT is not listening on port $port." >&2
            exit 1
        fi
        # Close the launch lock in the child. SSH can disconnect after readiness.
        nohup "${cmd[@]}" 9>&- </dev/null >>"$log" 2>&1 &
        pid=$!
        echo "$pid" >logs/qalt-ds1214.pid
        echo "Starting QALT (PID $pid). Log: $log"
    fi
    sleep 1
done
echo "QALT did not become ready. See $log" >&2
exit 1
