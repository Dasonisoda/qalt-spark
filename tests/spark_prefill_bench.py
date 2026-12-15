"""Benchmark numeric retrieval on a local QALT server using synthetic Korean and code.
Keep seed and prompt order fixed between processes. Use --self-check for an offline test.
"""
import argparse
import json
import random
import sys
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOST = "127.0.0.1"
DEFAULT_PORT = 8089
DEFAULT_LINES = 120
DEFAULT_MAX_TOKENS = 16
MIN_MAX_TOKENS = 12
MAX_MAX_TOKENS = 24
TIMEOUT_S = 300

# Generic, non-private Korean filler words for synthetic code comments.
KO_WORDS = [
    "데이터", "처리", "함수", "반복", "계산", "결과", "값", "목록",
    "합계", "평균", "검사", "변환", "출력", "입력", "조건", "분기",
    "순서", "정렬", "탐색", "누적", "초기", "설정", "예시", "연습",
]


def make_needle(seed):
    """Deterministic unique numeric string derived from the seed."""
    rng = random.Random(seed ^ 0x9E3779B9)
    return "".join(str(rng.randrange(10)) for _ in range(12))


def build_prompt(seed, lines):
    """Build a deterministic prompt; returns (prompt, needle, needle_line)."""
    if lines < 3:
        raise ValueError("--lines must be >= 3")
    rng = random.Random(seed)
    needle = make_needle(seed)
    needle_line = lines // 2  # near the middle
    code_lines = []
    for i in range(lines):
        words = " ".join(rng.choice(KO_WORDS) for _ in range(6))
        filler = "".join(rng.choice("abcdefghijkmnopqrstuvwxyz0123456789_") for _ in range(90))
        if i == needle_line:
            # Numeric needle embedded near the middle of a long code line.
            line = (
                "def func_%04d(x):  # %s | %s | hidden=%s | %s | return x" % (
                    i, words, filler[:45], needle, filler[45:]))
        else:
            line = "def func_%04d(x):  # %s | %s | return x + %d" % (
                i, words, filler, rng.randrange(1000))
        code_lines.append(line)
    prompt = (
        "[RUN seed=%d]\n"
        "아래 코드 가운데 부분에 숨겨진 숫자 12자리를 찾아 마지막에 그 숫자만 출력하세요. "
        "생각 과정을 쓰지 말고 숫자만 출력하세요.\n"
        "%s\n"
        "질문: 숨겨진 12자리 숫자는 무엇입니까? 숫자만 출력하세요." % (
            seed, "\n".join(code_lines)))
    return prompt, needle, needle_line


def request(port, path, timeout, payload=None):
    body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode()
    req = urllib.request.Request(f"http://{HOST}:{port}/v1/{path}", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def resolve_model(port, override, timeout):
    if override:
        return override, "override"
    data = request(port, "models", timeout)
    return data["data"][0]["id"], "v1/models"


def run_once(port, model, prompt, max_tokens, timeout, label):
    payload = dict(model=model, messages=[dict(role="user", content=prompt)], temperature=0,
                   max_tokens=max_tokens, stream=False, enable_thinking=False, reasoning_effort="none")
    start = time.perf_counter()
    data = request(port, "chat/completions", timeout, payload)
    wall = time.perf_counter() - start
    choice, usage = data["choices"][0], data["usage"]
    return dict(label=label, ok=True, wall_s=round(wall, 6), completion=choice["message"].get("content") or "",
                finish_reason=choice.get("finish_reason"), prompt_tokens=usage["prompt_tokens"],
                completion_tokens=usage["completion_tokens"], total_tokens=usage.get("total_tokens"),
                cached_tokens=usage.get("prompt_tokens_details", {}).get("cached_tokens"),
                timings=data.get("timings") or data.get("metrics") or {}, usage=usage)


def run_bench(port, lines, seed, max_tokens, model_override, warm_suffix, timeout):
    prompt, needle, needle_line = build_prompt(seed, lines)
    model, source = resolve_model(port, model_override, timeout)
    requests = [run_once(port, model, prompt, max_tokens, timeout, "cold")]
    if warm_suffix is not None:
        requests.append(run_once(port, model, prompt + warm_suffix, max_tokens, timeout, "warm"))
        requests[-1]["suffix"] = warm_suffix
    for row in requests:
        row["match"] = needle in row["completion"]
        row["exact"] = needle == row["completion"].strip()
    return dict(host=HOST, port=port, model=model, model_source=source, seed=seed, lines=lines,
                needle=needle, needle_line=needle_line, max_tokens=max_tokens, temperature=0,
                enable_thinking=False, prompt_chars=len(prompt), requests=requests)


class _FakeHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, obj):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/v1/models":
            self._send({"object": "list", "data": [{"id": "fake-model"}]})
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
        # Verify the deterministic, non-thinking contract.
        assert req.get("temperature") == 0, "temperature must be 0"
        assert MIN_MAX_TOKENS <= req.get("max_tokens", 0) <= MAX_MAX_TOKENS
        assert req.get("enable_thinking") is False, "enable_thinking must be false"
        assert len(req.get("messages") or []) == 1, "one prompt per run"
        needle = self.server.expected_needle
        self._send({
            "id": "chatcmpl-fake",
            "object": "chat.completion",
            "model": "fake-model",
            "choices": [{"index": 0,
                         "message": {"role": "assistant", "content": needle},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 4,
                      "total_tokens": 1004,
                      "prompt_tokens_details": {"cached_tokens": 900}},
            "timings": {"ttft_s": 0.01, "prefill_tok_s": 100.0,
                        "decode_tok_s": 50.0, "cached": 900, "new": 100},
        })


def self_check():
    import threading

    seed, lines = 12345, 21
    prompt, needle, needle_line = build_prompt(seed, lines)
    assert needle_line == lines // 2, "needle must sit near the middle"
    assert "[RUN seed=%d]" % seed in prompt.splitlines()[0], "seed must lead the prompt"
    assert needle in prompt, "needle must be embedded in the prompt"
    assert all(isinstance(w, str) for w in KO_WORDS), "filler must be plain text"
    # Determinism: same seed -> same prompt.
    again, _, _ = build_prompt(seed, lines)
    assert again == prompt, "prompt must be repeatable for a fixed seed"

    server = ThreadingHTTPServer((HOST, 0), _FakeHandler)
    server.expected_needle = needle
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        model, source = resolve_model(port, None, 10)
        assert model == "fake-model" and source == "v1/models"
        rec = run_once(port, model, prompt, DEFAULT_MAX_TOKENS, 10, "cold")
        assert rec.get("ok"), rec
        assert rec["completion"] == needle, rec
        assert rec.get("prompt_tokens") == 1000, rec
        assert rec.get("cached_tokens") == 900, rec
        assert rec.get("timings", {}).get("cached") == 900, rec
        warm = run_once(port, model, prompt + " ", DEFAULT_MAX_TOKENS, 10, "warm")
        assert warm.get("ok") and warm["completion"] == needle
        full = run_bench(port, lines, seed, DEFAULT_MAX_TOKENS, None, " ", 10)
        assert full["needle"] == needle, full
        assert len(full["requests"]) == 2, full
        assert all(r["match"] for r in full["requests"]), full
    finally:
        server.shutdown()
        thread.join(timeout=10)
        server.server_close()
    assert not thread.is_alive(), "self-check server thread must exit"
    return {
        "self_check": "PASS",
        "seed": seed,
        "lines": lines,
        "needle_line": needle_line,
        "prompt_chars": len(prompt),
    }


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--lines", type=int, default=DEFAULT_LINES)
    p.add_argument("--seed", type=int, default=None,
                   help="unique seed per run (embedded at prompt front to "
                        "avoid prefix cache); defaults to current time in ms")
    p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    p.add_argument("--model", default=None,
                   help="model override; otherwise retrieved via GET /v1/models")
    p.add_argument("--warm-suffix", default=None,
                   help="optional suffix; when set, repeat the exact same "
                        "prompt with this suffix appended as a warm run")
    p.add_argument("--timeout", type=float, default=TIMEOUT_S)
    p.add_argument("--out", default=None, help="write JSON record to this file")
    p.add_argument("--self-check", action="store_true",
                   help="synthetic offline check with a fake local server")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.self_check:
        print(json.dumps(self_check(), ensure_ascii=False, indent=2))
        return 0
    if not (MIN_MAX_TOKENS <= args.max_tokens <= MAX_MAX_TOKENS):
        print("--max-tokens must be %d..%d" % (MIN_MAX_TOKENS, MAX_MAX_TOKENS),
              file=sys.stderr)
        return 2
    seed = args.seed
    if seed is None:
        seed = int(time.time() * 1000) % (2 ** 31)
    try:
        record = run_bench(args.port, args.lines, seed, args.max_tokens,
                           args.model, args.warm_suffix, args.timeout)
    except (ValueError, OSError, KeyError, IndexError, TypeError) as exc:
        print("error: %s" % (exc,), file=sys.stderr)
        return 1
    text = json.dumps(record, ensure_ascii=False, indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    print(text)
    ok = all(r.get("ok") and r.get("match") for r in record["requests"])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
