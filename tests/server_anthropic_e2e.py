"""Dependency-free Messages protocol checks and an isolated, real CUDA session."""
import json
import os
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError
from urllib.request import Request

import dashboard_live as dash
from server_hermes_e2e import MODEL, SYSTEM, TOOLS
import messages_api as api
import server

PATH = "/v1/messages"
HEADERS = {"Content-Type": "application/json", "x-api-key": "local",
           "anthropic-version": "2023-06-01", "anthropic-beta": "tools-2024-04-04"}
TOOLS_A = [dict(name=f["name"], description=f["description"], input_schema=f["parameters"])
           for f in [t["function"] for t in TOOLS]]
PROMPT = dict(model=MODEL, system=[dict(type="text", text=SYSTEM)],
              messages=[dict(role="user", content="Read config/release.toml using read_file once. "
                             "Then return the exact release_key value only. No other files.")],
              tools=TOOLS_A, tool_choice={"type": "auto"}, temperature=0, top_p=1,
              thinking={"type": "enabled", "budget_tokens": 1024}, max_tokens=1536)


def unit():
    assert api.translate(dict(PROMPT, tool_choice={"type": "any"}))["tool_choice"] == "required"
    named = api.translate(dict(PROMPT, system=SYSTEM, tool_choice=dict(type="tool", name="read_file"),
                               thinking={"type": "disabled"}))
    assert named["tool_choice"]["function"]["name"] == "read_file" and named["reasoning_effort"] == "none"
    assert named["messages"][0]["content"] == SYSTEM
    out = server.Output(False, set(), ["HALT"], lambda d: None)
    out.feed("aHA")
    out.feed("LTb")
    assert out.stop_sequence == "HALT" and out.message()["content"] == "a"
    print("PASS translation, choice, thinking, split stop")


def send(body):
    req = Request(dash.BASE + PATH, json.dumps(body).encode(), HEADERS)
    return dash.http.open(req, timeout=240)


def reject(body, status=400):
    try:
        send(body)
    except HTTPError as exc:
        data = json.load(exc)
        assert exc.code == status and data["type"] == "error", data
        assert data["error"]["type"] == ("overloaded_error" if status == 503 else "invalid_request_error")
        return
    raise AssertionError("bad request accepted")


def stream(res):
    assert res.headers.get_content_type() == "text/event-stream"
    current = msg = event = None
    complete = final = False
    seen = []
    for raw in res:
        if not raw.strip() or raw.startswith(b":"):
            continue
        if raw.startswith(b"event: "):
            assert event is None
            event = raw[7:].decode().strip()
            continue
        assert raw.startswith(b"data: ") and not final
        item = json.loads(raw[6:])
        assert event == item["type"] and event != "error", item
        if event == "message_start":
            assert msg is None
            msg = item["message"]
            assert msg["content"] == [] and msg["stop_reason"] is None
        elif event == "content_block_start":
            assert not complete and current is None and item["index"] == len(msg["content"])
            current = item["content_block"]
            args = ""
        elif event == "content_block_delta":
            assert current and item["index"] == len(msg["content"])
            delta = item["delta"]
            kind = delta["type"]
            seen.append(kind)
            if kind == "input_json_delta":
                assert current["type"] == "tool_use"
                args += delta["partial_json"]
            elif kind == "signature_delta":
                assert current["type"] == "thinking" and delta["signature"]
                current["signature"] = delta["signature"]
            else:
                key = current["type"]
                assert kind == key + "_delta" and key in ("thinking", "text")
                current[key] += delta[key]
        elif event == "content_block_stop":
            assert current and item["index"] == len(msg["content"])
            if current["type"] == "tool_use":
                current["input"] = json.loads(args)
            if current["type"] == "thinking":
                assert current["signature"] and seen[-1] == "signature_delta"
            msg["content"].append(current)
            current = None
        elif event == "message_delta":
            assert msg and not current and not complete
            msg.update(item["delta"])
            assert msg["usage"]["cache_read_input_tokens"] == item["usage"]["cache_read_input_tokens"]
            msg["usage"].update(item["usage"])
            complete = True
        else:
            assert event == "message_stop" and complete
            final = True
        event = None
    assert final and not event
    return msg, seen


def message(body):
    with send(body) as res:
        msg, seen = stream(res) if body.get("stream") else (json.load(res), [])
    assert msg["type"] == "message" and msg["role"] == "assistant" and msg["id"].startswith("msg_")
    assert msg["model"] == body["model"]
    u = msg["usage"]
    assert u["input_tokens"] >= 0 and u["cache_creation_input_tokens"] == 0 and u["output_tokens"] > 0
    print("SSE" if seen else "JSON", msg["stop_reason"], u, sorted(set(seen)), flush=True)
    return msg, seen


def workflow(sse):
    body = dict(PROMPT, stream=sse)
    first, events = message(body)
    assert first["stop_reason"] == "tool_use", first["stop_reason"]
    call, = [b for b in first["content"] if b["type"] == "tool_use"]
    assert call["name"] == "read_file" and call["input"] == {"path": "config/release.toml"}, call
    if sse:
        assert events.index("thinking_delta") < events.index("input_json_delta")
        for web in (False, True):
            context = ("web editor " if web else "openai runner ") * 100
            other = dict(model=MODEL, messages=[dict(role="system", content=context),
                         dict(role="user", content="Reply OK.")], max_tokens=4, reasoning_effort="none")
            assert dash.request(dash.CHAT, other, web=web)["choices"]
        state = dash.status()
        assert [t["source"] for t in state["recent_turns"][-3:]] == ["anthropic", "api", "web"]
        assert len([s for s in state["kv_slots"] if s["tokens"]]) == 3, state["kv_slots"]
    key = "PINE-9628" if sse else "AMBER-4972"
    result = dict(type="tool_result", tool_use_id=call["id"],
                  content=[dict(type="text", text=f'release_key = "{key}"')])
    body["messages"] = body["messages"] + [dict(role="assistant", content=first["content"]),
                                           dict(role="user", content=[result])]
    last, events = message(body)
    assert last["stop_reason"] == "end_turn" and last["stop_sequence"] is None
    assert key in "".join(b.get("text", "") for b in last["content"])
    assert last["usage"]["cache_read_input_tokens"] > 0
    if sse:
        assert "text_delta" in events
        t = dash.status()["recent_turns"][-1]
        assert t["kv_source"] == "ram" and t["source"] == "anthropic", t
        print("PASS three clients, RAM restore", t["restore_ms"], "ms")
    print("PASS grounded", key)


def live():
    dash.check_free()
    root = dash.ROOT
    cache = root / "cache/kv_snapshots"
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        proc = subprocess.Popen([sys.executable, "-u", "src/server.py", "--standby", "--no-auto-load",
            "--auto-snapshot", "--snapshot-namespace", os.path.basename(tmp), "--exit-on-stdin-eof"],
            cwd=root, stdin=subprocess.PIPE, env=dict(os.environ, QALT_NO_HOOKS="1"))
        try:
            for _ in range(100):
                try:
                    if dash.status()["engine"]["state"] == "standby":
                        break
                except OSError:
                    time.sleep(.1)
            reject(PROMPT, 503)
            reject(dict(PROMPT, max_tokens=0))
            reject(dict(PROMPT, max_tokens=65537))
            reject(dict(PROMPT, messages=[dict(role="user", content=[dict(type="image")])]))
            dash.request("/api/config", dict(auto_load=True))
            workflow(False)
            state = dash.status()
            e = state["engine"]
            assert e["ctx"] == 65536 and e["preset"] == "fast" and e["tc_prefill"] and e["prefill_mode"] == "vram-only"
            assert state["snapshot_count"] and e["storage_mode"] in ("ram-resident", "3-tier-nvme")
            with dash.http.open(Request(dash.BASE+"/api/model/unload", b"{}", HEADERS), timeout=90) as res:
                assert json.load(res)["status"] == "standby"
            workflow(True)
            assert dash.status()["recent_turns"][-4]["kv_source"] == "disk"
            print("PASS disk snapshot after real unload and auto-wake")
            tiny = dict(model="claude-local", messages=[dict(role="user", content="Say HELLO and nothing else.")],
                        max_tokens=1, temperature=0, thinking=dict(type="disabled"))
            assert message(tiny)[0]["stop_reason"] == "max_tokens"
            stopped = message(dict(tiny, max_tokens=32, stop_sequences=["HELLO"]))[0]
            assert (stopped["stop_reason"], stopped["stop_sequence"]) == ("stop_sequence", "HELLO")
            reject(dict(PROMPT, max_tokens=65536))
            with send(dict(tiny, stream=True, max_tokens=256, messages=[
                    dict(role="user", content="Count to 200 without skipping numbers.")])) as pending:
                assert pending.readline().strip() == b"event: message_start"
                reject(tiny, 503)
            print("PASS busy error shape")
        finally:
            proc.stdin.close()
            assert proc.wait(timeout=180) == 0
    dash.check_free()
    print("PASS Messages API, clean shutdown")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    unit()
    if "--live" in sys.argv:
        live()
