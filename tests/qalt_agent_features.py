"""Sprint 17. Run with eagle/.venv/Scripts/python.exe, with port 8089 free."""
import os
import statistics
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.error import HTTPError, URLError

from dashboard_live import request, status, check_free, ROOT, CHAT
import server_hermes_e2e as hermes
from server import Engine, Telemetry, options
from kv_cache import HostBuffer, validate_body
from array import array


def native():
    os.environ["QALT_FAST_PREFILL"] = "vram"
    a, env = options([])
    e = Engine(a, env, Telemetry(a, env))
    buf = HostBuffer(e.lib)
    try:
        print("Allocation", e.alloc)
        assert e.alloc["gpu_cache_mib"] >= 16400
        e.configure(dict(preset="exact"))
        ids = e.chat.encode(e.chat.render(dict(messages=hermes.history(), tools=hermes.TOOLS))[0])
        e.prefill(ids[:515], lambda: None, manual=True)
        for n in (515, 516):
            raw = buf.export(e)
            validate_body(raw, array("i", ids[:n]), 65536)
            assert e.lib.decoder_kv_export(e.ptr, buf.ptr, len(raw)-1) == -1
            for i in (0, 4, 8, 12):
                raw[i] ^= 1
                assert e.lib.decoder_kv_import(e.ptr, buf.ptr, len(raw)) == -1
                raw[i] ^= 1
            assert e.lib.decoder_kv_import(e.ptr, buf.ptr, len(raw)-1) == -1
            e.predict(ids[n])
            baseline = e.logits.tobytes()
            assert e.lib.decoder_reset(e.ptr) == 0
            # Overwrite the physical ring, index keys and pending pairs.
            e.prefill(ids[201:201+n], lambda: None, manual=True)
            assert e.lib.decoder_reset(e.ptr) == 0
            buf.restore(e)
            e.predict(ids[n])
            assert e.logits.tobytes() == baseline and len(baseline) == 129280*4
            print("PASS exact logits", n, "129280 floats and rejected malformed headers")
        e.configure(dict(preset="fast", prefill_mode="vram-only"))
        assert e.lib.decoder_reset(e.ptr) == 0
        e.prefill((ids*6)[:4096], lambda: None, manual=True)
        exports, imports = [], []
        for _ in range(11):
            t = time.perf_counter()
            buf.export(e)
            mid = time.perf_counter()
            buf.restore(e)
            end = time.perf_counter()
            exports.append((mid-t)*1000)
            imports.append((end-mid)*1000)
        print("4K bytes", buf.size, "median ms", statistics.median(exports), statistics.median(imports))
        assert max(statistics.median(exports), statistics.median(imports)) < 2
    finally:
        buf.close()
        e.kv.close()
        e.lib.decoder_close(e.ptr)
        e.native_log.close()


@contextmanager
def live(namespace):
    check_free()
    with tempfile.TemporaryFile(dir=ROOT/"scratch_diag") as log:
        p = subprocess.Popen([str(ROOT/"qalt-server.cmd"), "--exit-on-stdin-eof",
                              "--snapshot-namespace", namespace], cwd=ROOT, stdin=subprocess.PIPE,
                             stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic()+240
            while True:
                assert p.poll() is None and time.monotonic() < deadline
                try:
                    health = request("/health")
                    if health["status"] == "ok":
                        break
                except HTTPError:
                    raise
                except URLError:
                    pass
                time.sleep(.25)
            print("Ready", health)
            assert health["gpu_cache_mib"] >= 16400 and health["ctx"] == 65536
            yield
        finally:
            p.stdin.close()
            rc = p.wait(timeout=180)
            log.seek(0)
            output = log.read()
            if rc or sys.exc_info()[0]:
                print(output[-3000:].decode(errors="replace"))
            assert rc == 0 and b"Decoder closed" in output
            check_free()
            print("PASS clean shutdown")


def expect_error(path, obj):
    try:
        request(path, obj)
    except HTTPError as exc:
        assert exc.code == 400, exc
        return
    raise AssertionError("unexpected control success")


def chat(prompt, web=False):
    answer = request(CHAT, prompt, web=web)
    turn = status()["recent_turns"][-1]
    print(turn)
    assert answer["usage"]["prompt_tokens_details"]["cached_tokens"] == turn["cached_tokens"]
    return answer["choices"][0]["message"], turn


def agent(namespace):
    first = dict(messages=hermes.history(), tools=hermes.TOOLS, temperature=0,
                 reasoning_effort="low", max_tokens=512)
    web = dict(messages=[dict(role="user", content="What is 2 + 2? Reply with just the number.")],
               reasoning_effort="none", max_tokens=16, temperature=0)
    save = "/api/kv-snapshot/save"
    listing = "/api/kv-snapshot/list"
    with live(namespace):
        expect_error(save, {})
        msg, cold = chat(first)
        assert cold["prompt_tokens"] >= 788 and not cold["cached_tokens"]
        assert msg["tool_calls"][0]["function"]["name"] == "read_file"
        automatic, = request(listing)["snapshots"]
        assert automatic["tokens"] >= 128
        saved = request(save, dict(prefix_length=cold["prompt_tokens"], label="Turn 1"))
        assert saved["tokens"] == cold["prompt_tokens"]
        assert request(save, {})["tokens"] == cold["prompt_tokens"] + cold["completion_tokens"]
        answer, _ = chat(web, True)
        print("Web answer", repr(answer))
        assert "4" in answer["content"] and "<think>" not in answer["content"], answer
        slots = status()["kv_slots"]
        print(slots)
        assert len(slots) == 3 and sum(s["active"] for s in slots) == 1
        assert any(not s["active"] and s["tokens"] >= 788 for s in slots)
        call = msg["tool_calls"][0]
        tool = dict(role="tool", tool_call_id=call["id"], name="read_file",
                    content=hermes.fixtures(hermes.server.Template())[0])
        second = dict(first, messages=first["messages"]+[msg, tool])
        _, turn = chat(second)
        assert turn["kv_source"] == "ram" and turn["cached_tokens"] >= 780
        assert turn["cached_tokens"] == cold["prompt_tokens"] + cold["completion_tokens"]
        assert turn["ttft_s"] < 1.5
        print("PASS protected Hermes turn")
        expect_error("/api/config", dict(preset="unsafe"))
        expect_error("/api/config", dict(prefill_mode="cap17"))
        for preset, mode in (("balanced", "cap16"), ("balanced", "zero-ssd"),
                             ("exact", "zero-ssd"), ("fast", "vram-only")):
            result = request("/api/config", dict(preset=preset, prefill_mode=mode))
            print(result)
            assert result["prefill_mode"] == ("full" if preset == "exact" else mode)
            assert result["preset"] == preset and result["tc_prefill"] == (preset != "exact")
            for row in (status()["engine"], request("/health")):
                assert result.items() <= row.items()
            assert chat(web, True)[0]["content"]
        print("PASS hot configuration")
    with live(namespace):
        assert saved in request(listing)["snapshots"]
        _, restored = chat(dict(first, max_tokens=2))
        assert restored["kv_source"] == "disk" and restored["cached_tokens"] >= 780
        assert restored["restore_ms"] < 200 and restored["ttft_s"] < min(1, cold["ttft_s"])
        assert restored["cached_tokens"] == cold["prompt_tokens"]
        print("PASS cold restore")
    with live(namespace):
        changed = hermes.history()
        changed[-1]["content"] = "Inspect the service name only. Keep it short."
        _, partial = chat(dict(first, messages=changed, max_tokens=2))
        assert partial["kv_source"] == "disk" and partial["cached_tokens"] == automatic["tokens"]
        assert partial["restore_ms"] < 200 and partial["ttft_s"] < 1
        request("/api/kv-snapshot/clear", {})
        assert not request(listing)["snapshots"]
        print("PASS cold system prefix with changed user and clear")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    check_free()
    (ROOT/"scratch_diag").mkdir(exist_ok=True)
    os.environ["TMP"] = os.environ["TEMP"] = str(ROOT/"scratch_diag")
    if "--native" in sys.argv:
        native()
    else:
        if "--live-only" not in sys.argv:
            subprocess.run([sys.executable, "-u", __file__, "--native"], check=True)
        root = ROOT/"cache/kv_snapshots"
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root, prefix="features_") as folder:
            agent(Path(folder).name)
