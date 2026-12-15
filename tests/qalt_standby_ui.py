"""Live local QALT lifecycle. Requires Windows, NVIDIA, Edge and Node 22+."""
import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.error import URLError

from dashboard_live import BASE, CHAT, DIAG, EDGE, ROOT, check_free, reject, request, status


def vram(stage):
    result = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=memory.used",
                                      "--format=csv,noheader,nounits"], text=True, timeout=8)
    used = int(result.strip())
    print(stage, used, "MiB", flush=True)
    return used


def verify(process, args):
    deadline = time.monotonic()+30
    while True:
        assert process.poll() is None and time.monotonic() < deadline
        try:
            s = status()
            if len(s["series"]) >= 3:
                break
        except URLError:
            pass
        time.sleep(.2)
    assert s["engine"]["state"] == "standby" and not s["engine"]["loaded"]
    assert s["gpu"]["name"] and s["host"]["cpu_pct"] is not None
    assert len(s["nvme"]["drives"]) == 2 and s["nvme"]["total_read_mb_s"] is not None
    assert 1.5 < s["series"][-1]["t"] - s["series"][-3]["t"] < 2.5
    assert b"QALT" in request("/")
    health = request("/health")
    assert health["status"] == "standby" and health["loaded"] is False
    model, = request("/v1/models")["data"]
    assert model["id"] == "deepseek-v4.1-flash-iq2-xs" and model["context_length"] == 65536
    assert reject(CHAT, 503)["error"]["code"] == "model_standby"
    readings = [vram("standby")]
    print("PASS HTTP, sensors, model catalog, manual-only standby", flush=True)
    peak, active, loaded = 0, False, False
    with tempfile.TemporaryDirectory(dir=DIAG, ignore_cleanup_errors=True) as profile:
        flags = ["--no-sandbox"] if args.isolated_edge else []
        browser = subprocess.Popen([EDGE, "--headless=new", *flags, "--disable-gpu", "--no-first-run",
            "--disable-background-networking", "--disable-extensions", "--no-default-browser-check",
            "--disable-sync", "--user-data-dir="+profile, "--remote-debugging-port=0", BASE+"/"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            with subprocess.Popen(["node", ROOT/"tests/dashboard_controls.mjs", profile, DIAG,
                                   "preview" if args.preview else "lifecycle"]) as cdp:
                deadline = time.monotonic()+470
                try:
                    while cdp.poll() is None:
                        assert time.monotonic() < deadline and process.poll() is None
                        s = status()
                        state = s["engine"]["state"]
                        assert state != "error", s["engine"]
                        if state == "loading":
                            peak = max(peak, s["nvme"]["total_read_mb_s"] or 0)
                        if state == "idle" and not loaded:
                            assert request("/health")["loaded"] and s["engine"]["gpu_cache_mib"] > 0
                            vram("loaded")
                            loaded = True
                        if s["active"] and not active:
                            reject("/api/model/unload", 409)
                            active = True
                        time.sleep(.12)
                    assert cdp.returncode == 0, "CDP checks failed"
                finally:
                    if cdp.poll() is None:
                        cdp.terminate()
        finally:
            if browser.poll() is None:
                browser.terminate()
            browser.wait(timeout=10)
    if not args.preview:
        readings.append(vram("unloaded, HTTP still running"))
        s = status()
        assert loaded and active and peak > 0 and s["recent_turns"][-1]["completion_tokens"] > 0
        assert s["engine"]["state"] == "standby" and not s["kv_slots"]
        assert s["engine"]["ram_actual_mib"] == s["engine"]["gpu_cache_mib"] == 0
        assert len(request("/api/kv-snapshot/list")["snapshots"]) == 1
        assert b"QALT" in request("/") and not request("/health")["loaded"]
        print("PASS busy 409, snapshot retained, HTTP alive. Peak read MB/s", round(peak, 1))
    return readings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--isolated-edge", action="store_true")
    parser.add_argument("--preview", action="store_true", help="standby UI only")
    args = parser.parse_args()
    check_free()
    DIAG.mkdir(exist_ok=True)
    os.environ["TMP"] = os.environ["TEMP"] = str(DIAG)
    root = ROOT/"cache/kv_snapshots"
    root.mkdir(parents=True, exist_ok=True)
    vram("before launch")
    with tempfile.TemporaryDirectory(dir=root) as folder, tempfile.TemporaryFile(dir=DIAG) as log:
        process = subprocess.Popen([sys.executable, "-u", "src/server.py", "--standby", "--no-auto-load", "--port", "8089",
            "--exit-on-stdin-eof", "--snapshot-namespace", Path(folder).name], cwd=ROOT,
            env=dict(os.environ, QALT_FAST_PREFILL="vram"), stdin=subprocess.PIPE,
            stdout=log, stderr=subprocess.STDOUT)
        try:
            readings = verify(process, args)
        finally:
            process.stdin.close()
            rc = process.wait(timeout=180)
            log.seek(0)
            output = log.read()
            if rc or sys.exc_info()[0]:
                print(output[-1800:].decode(errors="replace"))
            check_free()
            final = vram("shutdown")
            assert rc == 0
            print("PASS clean shutdown, port 8089 free")
        if not args.preview:
            assert b"Decoder closed" in output
            assert not any([*readings, final]), "GPU-wide usage above 0 MiB, see nvidia-smi readings"


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main()
