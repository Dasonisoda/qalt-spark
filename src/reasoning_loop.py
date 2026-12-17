"""Reasoning/answer loop guard and sampling penalties for QALT-Spark.

Ported from Infernix's Strata-based reasoning-loop guard (`--reasoning-loop conclude`):
- Detects circular thinking via repeated 8-word passages (coverage >= 15% over last 2000 words,
  or fast tight-loop >= 40% over last 400 words with >= 4 repeats) or periodic char tails.
- On detection during <think>, signals the generator to inject a brief closing message + </think>
  so the model immediately transitions to its final answer / tool call instead of spinning to max_tokens.
- Also guards against degenerate verbatim loops in final answer content (outside tool calls).
"""
from collections import Counter
import re
import numpy as np

CONCLUDE_MESSAGE = (
    "\n\nConsidering the limited time by the user, "
    "I have to give the solution based on the thinking directly now.\n"
    "</think>"
)

_WORD_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


class PenaltyTracker:
    """Fast O(unique_generated_tokens) OpenAI/HF logit penalties with C-array export."""

    def __init__(self, presence=0.0, frequency=0.0, repetition=1.0):
        self.presence = float(presence or 0.0)
        self.frequency = float(frequency or 0.0)
        self.repetition = float(1.0 if repetition is None else repetition)
        self.active = bool(self.presence or self.frequency or self.repetition != 1.0)
        self.counts = {}
        self._slot = {}
        self._cap = 256 if self.active else 0
        self._ids = np.empty(self._cap, dtype=np.int32) if self.active else None
        self._cnts = np.empty(self._cap, dtype=np.int32) if self.active else None
        self._size = 0

    def add(self, token):
        if not self.active:
            return
        t = int(token)
        idx = self._slot.get(t)
        if idx is None:
            idx = self._size
            if idx == self._cap:
                self._cap *= 2
                ids = np.empty(self._cap, dtype=np.int32)
                cnts = np.empty(self._cap, dtype=np.int32)
                ids[:idx] = self._ids
                cnts[:idx] = self._cnts
                self._ids, self._cnts = ids, cnts
            self._slot[t] = idx
            self._ids[idx] = t
            self._cnts[idx] = 1
            self._size = idx + 1
            self.counts[t] = 1
        else:
            c = self._cnts[idx] + 1
            self._cnts[idx] = c
            self.counts[t] = int(c)

    def export_arrays(self, draft=()):
        """Return (ids_i32, cnts_i32, count, new_draft_mask_u32) for GPU penalty kernel."""
        mask = 0
        if draft:
            seen_new = set()
            for j, tok in enumerate(draft):
                t = int(tok)
                if t not in self._slot and t not in seen_new:
                    seen_new.add(t)
                    mask |= (1 << j)
        return self._ids, self._cnts, self._size, mask

    def apply(self, logits, extra_tokens=()):
        if not self.active or (not self._size and not extra_tokens):
            return logits
        scores = logits.astype(np.float64, copy=True)
        if extra_tokens:
            merged = self.counts.copy()
            for tok in extra_tokens:
                t = int(tok)
                merged[t] = merged.get(t, 0) + 1
            ids = np.fromiter(merged.keys(), dtype=np.intp, count=len(merged))
            cnts = np.fromiter(merged.values(), dtype=np.float64, count=len(merged)) if self.frequency else None
        else:
            ids = self._ids[:self._size]
            cnts = self._cnts[:self._size] if self.frequency else None
        if self.presence:
            scores[ids] -= self.presence
        if self.frequency:
            scores[ids] -= self.frequency * cnts
        if self.repetition != 1.0:
            vals = scores[ids]
            scores[ids] = np.where(vals > 0, vals / self.repetition, vals * self.repetition)
        return scores


def periodic_tail(text, tail_chars=2048, max_period=64):
    """True when the last `tail_chars` characters are a repeating period <= `max_period`."""
    if len(text) < tail_chars:
        return False
    tail = text[-tail_chars:]
    for period in range(1, min(max_period, tail_chars // 2) + 1):
        if tail[period:] == tail[:-period]:
            return True
    return False


def repeated_passage_coverage(words, passage_words=8, repeats=3, window_words=2000):
    """Share of the last `window_words` words covered by `passage_words`-word passages seen >= `repeats` times."""
    n = len(words)
    if n < window_words or n < passage_words:
        return 0.0
    passages = n - passage_words + 1
    hashes = [hash(tuple(words[i:i + passage_words])) for i in range(passages)]
    counts = Counter(hashes)
    window_start = n - window_words
    delta = [0] * (window_words + 1)
    first = max(0, window_start - (passage_words - 1))
    for i in range(first, passages):
        if counts[hashes[i]] < repeats:
            continue
        begin = max(i, window_start) - window_start
        end = min(i + passage_words, n) - window_start
        delta[begin] += 1
        delta[end] -= 1
    covered = 0
    depth = 0
    for p in range(window_words):
        depth += delta[p]
        if depth > 0:
            covered += 1
    return covered / window_words


class _StreamLoopMonitor:
    def __init__(self, check_tokens=256, history_words=30000, tail_chars=2048, max_period=64,
                 checks=()):
        self.check_tokens = check_tokens
        self.history_words = history_words
        self.tail_chars = tail_chars
        self.max_period = max_period
        self.checks = checks  # list of (passage_words, repeats, window_words, threshold)
        self.tokens = 0
        self.next_check = check_tokens
        self.partial = ""
        self.words = []
        self.tail = ""
        self.detected = False
        self.detected_tokens = 0
        self.detected_coverage = 0.0

    def feed(self, piece, token_count=1):
        if self.detected or not piece:
            self.tokens += token_count
            return False
        self.tokens += token_count
        self.tail += piece
        if len(self.tail) > 3 * self.tail_chars:
            self.tail = self.tail[-2 * self.tail_chars:]

        buf = self.partial + piece
        tokens = _WORD_RE.findall(buf)
        if tokens and buf[-1].isalnum() or (tokens and buf[-1] == "_"):
            self.partial = tokens.pop()
        else:
            self.partial = ""
        if tokens:
            self.words.extend(t.lower() for t in tokens)
            if len(self.words) > self.history_words:
                del self.words[:len(self.words) - self.history_words]

        if self.tokens < self.next_check:
            return False
        self.next_check = (self.tokens // self.check_tokens + 1) * self.check_tokens

        if periodic_tail(self.tail, self.tail_chars, self.max_period):
            self.detected = True
            self.detected_tokens = self.tokens
            self.detected_coverage = 1.0
            return True

        for passage_words, repeats, window_words, threshold in self.checks:
            cov = repeated_passage_coverage(self.words, passage_words, repeats, window_words)
            if cov >= threshold:
                self.detected = True
                self.detected_tokens = self.tokens
                self.detected_coverage = round(cov, 4)
                return True
        return False


class ReasoningLoopGuard:
    """Monitors reasoning (<think>) and final answer streams separately."""

    def __init__(self, action="conclude"):
        self.action = action if action in ("off", "stop", "conclude") else "conclude"
        self.reasoning_triggered = False
        self.answer_triggered = False
        self.reasoning = _StreamLoopMonitor(
            check_tokens=256,
            history_words=30000,
            tail_chars=2048,
            max_period=64,
            checks=(
                (8, 4, 400, 0.40),
                (8, 3, 2000, 0.15),
            ),
        )
        self.answer = _StreamLoopMonitor(
            check_tokens=256,
            history_words=30000,
            tail_chars=2048,
            max_period=64,
            checks=(
                (12, 5, 500, 0.60),
                (12, 4, 2000, 0.35),
            ),
        )

    def feed(self, piece, in_thinking, in_tool_call=False):
        """Feed newly decoded text. Returns 'conclude', 'stop', or None."""
        if self.action == "off" or not piece:
            return None
        if in_thinking:
            if not self.reasoning_triggered and self.reasoning.feed(piece):
                self.reasoning_triggered = True
                return "conclude" if self.action == "conclude" else "stop"
            return None
        if not in_tool_call and not self.answer_triggered:
            if self.answer.feed(piece):
                self.answer_triggered = True
                return "stop"
        return None

    def metrics(self):
        out = {}
        if self.reasoning_triggered:
            out["reasoning_loop_detected"] = True
            out["reasoning_loop_tokens"] = self.reasoning.detected_tokens
            out["reasoning_loop_coverage"] = self.reasoning.detected_coverage
        if self.answer_triggered:
            out["answer_loop_detected"] = True
            out["answer_loop_tokens"] = self.answer.detected_tokens
            out["answer_loop_coverage"] = self.answer.detected_coverage
        return out
