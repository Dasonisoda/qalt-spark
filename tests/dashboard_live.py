"""Run against an isolated launcher on 8089. Requires Edge, no Python test dependencies."""
import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import build_opener, ProxyHandler, Request

ROOT = Path(__file__).resolve().parents[1]
DIAG = ROOT / "scratch_diag"
BASE = "http://127.0.0.1:8089"
CHAT = "/v1/chat/completions"
EDGE = Path(os.environ.get("CHROME_BIN") or
            Path(os.environ["ProgramFiles(x86)"]) / "Microsoft/Edge/Application/msedge.exe")
http = build_opener(ProxyHandler({}))


def request(path, body=None, web=False):
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"}
    if web:
        headers["X-5090v24-Client"] = "web"
    with http.open(Request(BASE + path, data, headers), timeout=120 if path == CHAT else 3) as res:
        return json.load(res) if res.headers.get_content_type() == "application/json" else res.read()


def reject(path, code):
    try:
        request(path, {})
    except HTTPError as e:
        assert e.code == code, e
        return json.load(e)
    raise AssertionError(f"{path} accepted while unavailable")


def status():
    return request("/api/status")


def capture():
    target = DIAG / "dashboard_preview.png"
    with tempfile.TemporaryDirectory(dir=DIAG, ignore_cleanup_errors=True) as profile:
        image = Path(profile) / "preview.png"
        extra = ["--no-sandbox"] if args.isolated_edge else []
        subprocess.run([EDGE, "--headless=new", *extra, "--no-first-run", "--no-default-browser-check",
                        "--disable-background-networking", "--disable-extensions", "--disable-gpu",
                        "--disable-sync", "--window-size=1440,920", "--force-device-scale-factor=1",
                        "--user-data-dir=" + profile, "--screenshot=" + str(image),
                        "--virtual-time-budget=1800", BASE + "/"], check=True, timeout=45,
                       stderr=subprocess.PIPE)
        assert image.stat().st_size > 20000, "missing or blank Edge screenshot"
        # Inherit the workspace ACL instead of the browser profile's ACL.
        target.write_bytes(image.read_bytes())
    print("Edge", target)


def controls(mode=None):
    with tempfile.TemporaryDirectory(dir=DIAG, ignore_cleanup_errors=True) as profile:
        extra = ["--no-sandbox"] if args.isolated_edge else []
        browser = subprocess.Popen([EDGE, "--headless=new", *extra, "--disable-gpu",
            "--disable-background-networking", "--disable-extensions", "--no-first-run",
            "--no-default-browser-check", "--disable-sync", "--window-size=1440,920",
            "--user-data-dir="+profile, "--remote-debugging-port=0", BASE+"/"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            subprocess.run(["node", ROOT/"tests/dashboard_controls.mjs", profile, DIAG, *([mode] if mode else [])],
                           check=True, timeout=60)
        finally:
            if browser.poll() is None:
                browser.terminate()
            browser.wait(timeout=10)


def verify(server):
    deadline = time.monotonic() + 240
    while True:
        assert server.poll() is None and time.monotonic() < deadline
        try:
            current = status()
            break
        except URLError:
            time.sleep(.15)
    assert current["engine"]["state"] == "loading"
    assert request("/health")["status"] == "loading"
    assert b"5090v24" in request("/") == request("/chat")
    assert request("/v1/models")["data"][0]["context_length"] == 65536
    assert reject(CHAT, 503) == {"error": "Engine loading..."}
    reject("/api/reset-kv", 503)
    print("PASS loading page, health, status, model and 503")
    while current["engine"]["state"] == "loading":
        assert time.monotonic() < deadline and server.poll() is None
        time.sleep(.7)
        current = status()
    eng = current["engine"]
    print(eng, current["gpu"], current["host"])
    assert eng["state"] == "idle" and current["active"] is None
    assert eng["gpu_experts"] > 0 and eng["host_experts"] > 0 and eng["total_experts"] == 15360
    assert eng["prefill_mode"] == "vram-only" and eng["kv_bytes"] > 0 and eng["prewarm_s"] > 0
    assert current["gpu"]["vram_used_mib"] > 0 and current["gpu"]["temp_c"] > 0
    assert current["host"]["ram_used_mib"] > 0 and current["host"]["cpu_pct"] is not None
    assert 2 <= len(current["series"]) <= 60
    disks = current["nvme"]
    keys = {d["letter"][0].lower()+"_read_mb_s" for d in disks["drives"]}
    assert len(keys) == 2 and sorted(d["stripe_pct"] for d in disks["drives"]) == [39, 61]
    for drive in disks["drives"]:
        for key in ("read_mb_s", "write_mb_s", "active_pct", "queue_depth"):
            assert type(drive[key]) in (int, float) and drive[key] >= 0, drive
    for key in ("read_mb_s", "write_mb_s"):
        assert disks["total_" + key] == sum(d[key] for d in disks["drives"])
    assert disks["peak_read_mb_s"] >= disks["total_read_mb_s"] and disks["peak_read_mb_s"] > 0
    assert all(keys | {"nvme_read_mb_s"} <= sample.keys()
               for sample in current["series"])
    latest = current["series"][-1]
    assert latest["nvme_read_mb_s"] == sum(latest[k] for k in keys) == disks["total_read_mb_s"]
    print("PASS Dual NVMe", disks, flush=True)
    assert request("/health")["status"] == "ok"
    print("PASS live sensors and startup diagnostics")
    context = "Read the following log.\n" + "".join(f"Row {i}: status normal.\n" for i in range(80))
    prompt = dict(messages=[dict(role="user", content=context+"Count from 1 through 80, one number per line.")],
                  reasoning_effort="none", max_tokens=48, temperature=0)
    with ThreadPoolExecutor(1) as pool:
        call = pool.submit(request, CHAT, prompt)
        phases = set()
        while not call.done():
            active = status()["active"]
            if active:
                assert active["source"] == "api"
                if not phases:
                    reject("/api/reset-kv", 409)
                    reject("/api/config", 409)
                    reject("/api/kv-snapshot/save", 409)
                phases.add(active["phase"])
            time.sleep(.15)
        result = call.result()
        assert "generating" in phases and "prefilling" in phases, phases
    current = status()
    assert current["engine"]["cached_tokens"] == result["usage"]["total_tokens"] > 0
    assert current["recent_turns"][-1]["source"] == "api"
    followup = dict(prompt, messages=prompt["messages"] + [result["choices"][0]["message"],
                    dict(role="user", content=context+"Count again from 1 through 80.")])
    usage = request(CHAT, followup, web=True)["usage"]
    turns = status()["recent_turns"]
    assert [t["source"] for t in turns] == ["api", "web"]
    assert turns[-1]["cached_tokens"] == usage["prompt_tokens_details"]["cached_tokens"] > 0
    assert turns[-1]["completion_tokens"] == usage["completion_tokens"]
    print("PASS live phases, busy reset, API and WEB prefix hit", turns)
    if args.inspect:
        controls()
    else:
        capture()
    assert request("/api/reset-kv", {}) == {"status": "ok", "cached_tokens": 0}
    assert status()["engine"]["cached_tokens"] == request("/health")["cached_tokens"] == 0
    assert request(CHAT, dict(prompt, max_tokens=4))["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
    request("/api/reset-kv", {})
    assert status()["engine"]["cached_tokens"] == 0
    print("PASS reset cleared native prefix and reported count")


def check_free():
    with socket.socket() as sock:
        sock.settimeout(.5)
        assert sock.connect_ex(("127.0.0.1", 8089)) != 0, "port 8089 occupied"


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("--inspect", action="store_true", help="wait on stdin for additional browser checks")
    parser.add_argument("--isolated-edge", action="store_true",
                        help="only in an isolated test environment, run the local Edge snapshot without its inner sandbox")
    args = parser.parse_args()
    check_free()
    DIAG.mkdir(exist_ok=True)
    os.environ["TMP"] = os.environ["TEMP"] = str(DIAG)
    snapshots = ROOT/"cache/kv_snapshots"
    snapshots.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=snapshots) as folder, tempfile.TemporaryFile(dir=DIAG) as log:
        process = subprocess.Popen([str(ROOT / "qalt-server.cmd"), "--exit-on-stdin-eof",
                                    "--snapshot-namespace", Path(folder).name],
                                   cwd=ROOT, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT)
        try:
            verify(process)
            if args.inspect and sys.stdin.isatty():
                input("Press Enter to close the test server.")
        finally:
            process.stdin.close()
            rc = process.wait(timeout=180)
            log.seek(0)
            output = log.read()
            if rc or sys.exc_info()[0]:
                print(output[-2500:].decode(errors="replace"))
            assert rc == 0 and b"Decoder closed" in output
            check_free()
            print("PASS clean shutdown, port 8089 free")
