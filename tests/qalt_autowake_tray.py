"""Sprint 18. Uses the real HTTP handlers and an isolated mock decoder on busy GPUs."""
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from dashboard_live import BASE, CHAT, DIAG, EDGE, ROOT, check_free, request, status

sys.path.insert(0, str(ROOT / "src"))
import server
import tray

LOAD = "/api/model/load"
UNLOAD = "/api/model/unload"
CONFIG = "/api/config"
ARGS = ["--standby", "--auto-load", "--idle-unload-min", "0.05", "--port", "8089"]
PROMPT = {"messages": [{"role": "user", "content": "Reply OK"}], "max_tokens": 8,
          "reasoning_effort": "none", "temperature": 0}


def wait_for(state, timeout=10):
    deadline = time.monotonic()+timeout
    engine = None
    while time.monotonic() < deadline:
        try:
            engine = status()["engine"]
            if engine["state"] == state:
                return engine
            assert engine["state"] != "error", engine
        except URLError:
            pass
        time.sleep(.08)
    raise AssertionError((state, engine))


def rejected(path, body, code, reason=None):
    try:
        request(path, body)
    except HTTPError as error:
        with error:
            data = json.load(error)["error"]
        assert error.code == code, data
        if reason:
            assert data["code"] == reason, data
        if reason == "insufficient_vram":
            assert "Insufficient free GPU VRAM" in data["message"] and "need >= 10000 MiB" in data["message"]
            print(data["message"], flush=True)
        return
    raise AssertionError(f"{path} accepted")


def mock_decoder(pipe, cancel):
    args, env, policy, turns = pipe.recv()
    t = server.Telemetry(args, env)
    t.engine.update(state="idle", loaded=True, gpu_cache_mib=100, ram_actual_mib=200, **policy)
    session = server.DecoderSession(pipe, cancel, SimpleNamespace(telemetry=t))
    session.publish()
    while (command := pipe.recv()) is not None:
        path, body, source = command
        assert path == CHAT
        t.engine.update(state="generating")
        session.publish()
        if body.get("slow"):
            time.sleep(4.2)
        t.engine.update(state="idle")
        session.reply({"choices": [{"message": {"content": "OK"}}]})
        session.publish("done")


def ui(mode="automation"):
    with tempfile.TemporaryDirectory(dir=DIAG, ignore_cleanup_errors=True) as profile:
        flags = ["--no-sandbox"] if "--isolated-edge" in sys.argv else []
        browser = subprocess.Popen([EDGE, "--headless=new", *flags, "--disable-gpu", "--no-first-run",
            "--disable-background-networking", "--disable-extensions", "--no-default-browser-check",
            "--disable-sync", "--user-data-dir="+profile, "--remote-debugging-port=0", BASE+"/"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            subprocess.run(["node", ROOT/"tests/dashboard_controls.mjs", profile, DIAG, mode],
                           check=True, timeout=60)
        finally:
            if browser.poll() is None:
                browser.terminate()
            browser.wait(timeout=10)


def mock_checks():
    args, env = server.options(ARGS + ["--model-id", "qalt-test-mock"])
    with server.Server((args.host, args.port), server.Handler) as host, \
            patch.object(server, "decoder_worker", mock_decoder), \
            patch.object(server, "free_vram_mib", return_value=9999) as memory:
        host.initialize(args, env)
        threads = [threading.Thread(target=host.serve_forever), threading.Thread(target=host.watchdog),
                   threading.Thread(target=host.telemetry.monitor, args=(host.stopping,))]
        for thread in threads:
            thread.start()
        try:
            initial = wait_for("standby")
            assert initial["auto_load"] and initial["idle_unload_min"] == .05
            assert initial["idle_remaining_s"] is initial["last_unload_reason"] is None
            for body in [{"auto_load": 1}, {"idle_unload_min": -1}, {"idle_unload_min": True},
                         {"idle_unload_min": float("nan")}, {"idle_unload_min": "20"}]:
                rejected(CONFIG, body, 400)
            request(CONFIG, {"auto_load": False, "idle_unload_min": 0})
            e = status()["engine"]
            assert not e["auto_load"] and e["idle_unload_min"] == 0
            rejected(CHAT, PROMPT, 503, "model_standby")
            request(CONFIG, {"auto_load": True, "idle_unload_min": 20})
            rejected(CHAT, dict(PROMPT, force=True), 503, "insufficient_vram")
            rejected(LOAD, {}, 503, "insufficient_vram")
            rejected(LOAD, {"force": 1}, 400)
            assert host.worker is None
            ui()
            assert wait_for("standby")["last_unload_reason"] == "manual"
            memory.return_value = 10000
            request(CONFIG, {"idle_unload_min": .05})
            with ThreadPoolExecutor(1) as pool:
                result = pool.submit(request, CHAT, dict(PROMPT, slow=True))
                assert wait_for("generating")["idle_remaining_s"] is None
                rejected(UNLOAD, {}, 409)
                time.sleep(3.2)
                assert status()["engine"]["state"] == "generating"
                assert result.result()["choices"][0]["message"]["content"] == "OK"
            started = time.monotonic()
            assert 2.5 < wait_for("idle")["idle_remaining_s"] <= 3
            e = wait_for("standby")
            assert time.monotonic()-started >= 2.8
            assert e["last_unload_reason"] == "idle" and e["idle_remaining_s"] is None
            assert e["ram_actual_mib"] == e["gpu_cache_mib"] == 0 and host.worker is None
            print("PASS mock 503, auto-wake, busy protection, generation-end clock, idle worker exit")
        finally:
            host.stopping.set()
            host.shutdown()
            for thread in threads:
                thread.join()
            with host.gate:
                host.release_model()
    check_free()


def live_checks():
    free = server.free_vram_mib()
    print("Actual free GPU VRAM:", free, "MiB", flush=True)
    with tempfile.TemporaryFile(dir=DIAG) as log:
        child = subprocess.Popen([sys.executable, "-u", "src/server.py", *ARGS, "--exit-on-stdin-eof"],
                                 cwd=ROOT, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT)
        try:
            assert wait_for("standby")["auto_load"]
            if free < 18432:
                print("External VRAM usage detected. Skipping live CUDA load. Mock lifecycle tested separately.")
                if free < 10000:
                    rejected(LOAD, {}, 503, "insufficient_vram")
                    rejected(CHAT, PROMPT, 503, "insufficient_vram")
                    assert wait_for("standby")["gpu_cache_mib"] == 0
                    print("PASS real NVML safety guard")
            else:
                assert request(CHAT, PROMPT)["choices"]
                assert wait_for("idle")["loaded"]
                e = wait_for("standby", 30)
                assert e["last_unload_reason"] == "idle" and e["gpu_cache_mib"] == e["ram_actual_mib"] == 0
                print("PASS live auto-wake and unload, GPU free after:", server.free_vram_mib(), "MiB")
        finally:
            child.stdin.close()
            code = child.wait(timeout=180)
            log.seek(0)
            output = log.read()
            if code or sys.exc_info()[0]:
                print(output[-2000:])
            assert code == 0
        if free >= 18432:
            assert b"Decoder closed" in output and b"Idle auto-unload -> standby" in output
    check_free()


def launcher_checks():
    configured, _ = server.options([])
    assert configured.auto_load and configured.idle_unload_min == 20
    defaults, _ = server.options(["--no-auto-load", "--idle-unload-min", "0"])
    assert not defaults.auto_load and defaults.idle_unload_min == 0
    with subprocess.Popen([str(ROOT/"qalt-standby.cmd"), "--exit-on-stdin-eof"], cwd=ROOT,
                          stdin=subprocess.PIPE) as child:
        try:
            e = wait_for("standby")
            assert e["ctx"] == 65536 and e["auto_load"] and e["idle_unload_min"] == 20
            ui("trayStandby")
        finally:
            child.stdin.close()
            assert child.wait(timeout=30) == 0
    check_free()


def tray_checks():
    data = tray.ICON.read_bytes()
    assert struct.unpack_from("<HHH", data) == (0, 1, 3)
    for i, size in enumerate((16, 32, 48)):
        width, height, _, _, planes, bits, length, offset = struct.unpack_from("<BBBBHHII", data, 6+16*i)
        assert (width, height, planes, bits) == (size, size, 1, 32)
        assert data[offset:offset+8] == b"\x89PNG\r\n\x1a\n" and offset+length <= len(data)
    before = tray.STARTUP.read_bytes() if tray.STARTUP.exists() else None
    with tempfile.TemporaryDirectory(dir=DIAG) as folder:
        link = Path(folder)/"QALT.lnk"
        tray.toggle_startup(link)
        assert link.stat().st_size > 0
        tray.toggle_startup(link)
        assert not link.exists()
    for executable in (Path(sys.executable), Path(sys.executable).with_name("pythonw.exe")):
        subprocess.run([executable, "src/tray.py", "--self-test"], cwd=ROOT, timeout=60, check=True)
        check_free()
    assert before == (tray.STARTUP.read_bytes() if tray.STARTUP.exists() else None)
    print("PASS ICO frames, scratch shortcut, python/pythonw tray, Startup unchanged, 8089 free")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    DIAG.mkdir(exist_ok=True)
    os.environ.update(TMP=str(DIAG), TEMP=str(DIAG), QALT_FAST_PREFILL="vram", PYTHONUTF8="1")
    check_free()
    live_checks()
    launcher_checks()
    mock_checks()
    tray_checks()
