"""Anthropic Messages wire adapter for the shared DeepSeek decoder."""
import base64
import hashlib
import json
import math
import re
import uuid


def check(ok, message):
    if not ok:
        raise ValueError(message)


def text(value):
    if isinstance(value, str):
        return value
    check(isinstance(value, list) and all(isinstance(b, dict) and b.get("type") == "text"
          and isinstance(b.get("text"), str) for b in value), "expected text blocks")
    return "\n".join(b["text"] for b in value)


def name(value):
    check(isinstance(value, str) and re.fullmatch(r"[\w-]{1,128}", value, re.ASCII), "invalid tool name")
    return value


def translate(body):
    """Normalize before auto-wake. Tool results become native tool-role turns."""
    model = body.get("model")
    check(isinstance(model, str) and model.strip(), "model required")
    limit = body.get("max_tokens")
    check(type(limit) is int and limit > 0, "max_tokens must be a positive integer")
    stream = body.get("stream", False)
    check(type(stream) is bool, "stream must be boolean")
    turns = body.get("messages")
    check(isinstance(turns, list) and turns, "messages required")
    messages = []
    if "system" in body:
        messages.append(dict(role="system", content=text(body["system"])))
    pending = set()
    for turn in turns:
        check(isinstance(turn, dict) and turn.get("role") in ("user", "assistant"), "invalid role")
        role, blocks = turn["role"], turn.get("content")
        if isinstance(blocks, str):
            blocks = [dict(type="text", text=blocks)]
        check(isinstance(blocks, list) and blocks, "expected content")
        parts, thinking, calls = [], [], []
        for block in blocks:
            check(isinstance(block, dict), "invalid block")
            kind = block.get("type")
            if kind == "text":
                parts.append(text([block]))
            elif role == "assistant" and kind == "thinking":
                check(isinstance(block.get("thinking"), str), "invalid thinking")
                thinking.append(block["thinking"])
            elif role == "assistant" and kind == "tool_use":
                key = block.get("id")
                check(isinstance(key, str) and key and key not in pending and
                      isinstance(block.get("input"), dict), "invalid tool_use")
                pending.add(key)
                calls.append(dict(id=key, type="function",
                                  function=dict(name=name(block.get("name")), arguments=block["input"])))
            elif role == "user" and kind == "tool_result":
                key = block.get("tool_use_id")
                check(isinstance(key, str) and key in pending, "unmatched tool_result")
                pending.remove(key)
                result = text(block.get("content", ""))
                if block.get("is_error"):
                    result = "Tool error: " + result
                messages.append(dict(role="tool", tool_call_id=key, content=result))
            else:
                raise ValueError("unsupported content block")
        if parts or calls or thinking:
            msg = dict(role=role, content="\n".join(parts))
            if calls:
                msg["tool_calls"] = calls
            if thinking:
                msg["reasoning_content"] = "".join(thinking)
            messages.append(msg)
    check(not pending, "missing tool_result")
    tools = body.get("tools", [])
    check(isinstance(tools, list), "tools must be a list")
    functions = []
    for tool in tools:
        check(isinstance(tool, dict) and isinstance(tool.get("input_schema"), dict)
              and isinstance(tool.get("description", ""), str), "invalid tool schema")
        functions.append(dict(type="function", function=dict(name=name(tool.get("name")),
            description=tool.get("description", ""), parameters=tool["input_schema"])))
    names = {f["function"]["name"] for f in functions}
    check(len(names) == len(functions), "duplicate tools")
    choice = body.get("tool_choice", "auto")
    kind = choice.get("type") if isinstance(choice, dict) else choice
    check(kind in ("auto", "any", "tool", "none"), "invalid tool_choice")
    if kind == "tool":
        check(isinstance(choice, dict) and name(choice.get("name")) in names, "unknown tool")
        choice = dict(type="function", function=dict(name=choice["name"]))
    elif kind == "any":
        check(functions, "any requires tools")
        choice = "required"
    else:
        choice = kind
    reasoning = body.get("thinking", {"type": "disabled"})
    check(isinstance(reasoning, dict) and reasoning.get("type") in ("enabled", "disabled", "adaptive"),
          "invalid thinking mode")
    budget = reasoning.get("budget_tokens", 1024)
    check(type(budget) is int and budget > 0, "invalid thinking budget")
    effort = "none" if reasoning["type"] == "disabled" else "high" if budget > 4096 else "low"
    stops = body.get("stop_sequences", [])
    check(isinstance(stops, list) and len(stops) <= 16 and
          all(isinstance(s, str) and 0 < len(s) <= 512 for s in stops), "invalid stop_sequences")
    for field in ("temperature", "top_p"):
        x = body.get(field, 1)
        check(type(x) in (int, float) and math.isfinite(x) and 0 <= x <= 1 and
              (field != "top_p" or x > 0), "invalid " + field)
    return dict(model=model, messages=messages, tools=functions, tool_choice=choice, max_tokens=limit,
                stream=stream, temperature=body.get("temperature", 0), top_p=body.get("top_p", 1),
                stop=stops, reasoning_effort=effort)


class Response:
    """Produce JSON and SSE from the same ordered blocks, without buffering text on the wire."""
    def __init__(self, model, send):
        self.send = send
        self.blocks = []
        self.current = None
        self.message = dict(id="msg_" + uuid.uuid4().hex, model=model, type="message", role="assistant",
                            stop_reason=None, stop_sequence=None, content=[])

    def event(self, kind, **data):
        if self.send:
            self.send(dict(type=kind, **data))

    def start(self, prompt, cached):
        self.usage = dict(input_tokens=prompt-cached, cache_read_input_tokens=cached,
                          cache_creation_input_tokens=0, output_tokens=0)
        self.event("message_start", message=dict(self.message, usage=self.usage.copy()))

    def open(self, kind, **values):
        self.close()
        self.current = dict(type=kind, **values)
        self.index = len(self.blocks)
        self.event("content_block_start", index=self.index, content_block=self.current.copy())
        self.blocks.append(self.current)

    def delta(self, kind, **values):
        self.event("content_block_delta", index=self.index, delta=dict(type=kind, **values))

    def close(self):
        if self.current is None:
            return
        if self.current["type"] == "thinking":
            # Local opaque replay identifier. No upstream signing key is involved.
            data = self.current["thinking"].encode()
            sig = base64.b64encode(hashlib.sha256(data).digest()).decode()
            self.current["signature"] = sig
            self.delta("signature_delta", signature=sig)
        self.event("content_block_stop", index=self.index)
        self.current = None

    def emit(self, delta):
        for key, kind in (("reasoning_content", "thinking"), ("content", "text")):
            if key in delta:
                if self.current is None or self.current["type"] != kind:
                    self.open(kind, **{kind: ""})
                self.current[kind] += delta[key]
                self.delta(kind + "_delta", **{kind: delta[key]})
        for call in delta.get("tool_calls", []):
            fn = call["function"]
            self.open("tool_use", id="toolu_" + call["id"].removeprefix("call_"), name=fn["name"], input={})
            args = fn["arguments"]
            self.current["input"] = json.loads(args)
            for i in range(0, len(args), 256):
                self.delta("input_json_delta", partial_json=args[i:i+256])
            self.close()

    def finish(self, finish, stop, count, timings=None):
        self.close()
        reason = "stop_sequence" if stop else {
            "stop": "end_turn", "length": "max_tokens", "tool_calls": "tool_use"}[finish]
        delta = dict(stop_reason=reason, stop_sequence=stop)
        self.usage["output_tokens"] = count
        extra = {"timings": timings} if timings is not None else {}
        self.event("message_delta", delta=delta, usage=self.usage, **extra)
        self.event("message_stop")
        return dict(self.message, **delta, usage=self.usage, content=self.blocks, **extra)
