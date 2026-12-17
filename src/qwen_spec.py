"""Per-turn suffix lookup and speculative sampling for Qwen."""
from collections import deque
import ctypes as c
import os
import numpy as np

_PARTIAL_TOP_P = os.environ.get("QALT_SPARK_TOP_P") == "1"
_TOP_P_CANDIDATES = 1024


class Lookup:
    """Index only observed continuations. Bound memory on long chats."""
    def __init__(self, prompt, window=8192):
        self.history = []
        self.index = {}
        self.queue = deque()
        self.window = window
        self.acceptance = .8
        self.cooldown = 0
        for token in prompt[-window:]:
            self.append(token)

    def append(self, token):
        h = self.history
        end = len(h)
        for n in range(3, min(6, end) + 1):
            key = tuple(h[-n:])
            self.index[key] = end
            self.queue.append((end, key))
        h.append(token)
        while self.queue and self.queue[0][0] <= end - self.window:
            pos, key = self.queue.popleft()
            if self.index[key] == pos:
                del self.index[key]

    def propose(self, cap):
        if self.cooldown:
            self.cooldown -= 1
            return []
        minimum = 5 if self.acceptance < .55 else 3
        for n in range(min(6, len(self.history)), minimum - 1, -1):
            pos = self.index.get(tuple(self.history[-n:]))
            if pos is not None:
                size = min(cap, 3) if self.acceptance < .65 else cap
                return self.history[pos:pos + size]
        return []

    def observe(self, accepted, proposed):
        self.acceptance = .75 * self.acceptance + .25 * accepted / proposed
        if self.acceptance < .35:
            self.cooldown = 8
            self.acceptance = .5


def distribution(logits, temperature, top_p):
    scores = logits.astype(np.float64)
    probs = np.exp((scores - scores.max()) / temperature)
    probs /= probs.sum()
    if top_p < 1:
        if _PARTIAL_TOP_P and temperature > 0 and _partial_top_p(probs, top_p):
            return probs
        order = np.argsort(-probs)
        probs[order[np.cumsum(probs[order]) - probs[order] >= top_p]] = 0
        probs /= probs.sum()
    return probs


def _partial_top_p(probs, top_p):
    k = _TOP_P_CANDIDATES
    n = probs.size
    if n <= k:
        return False
    # Partition once. Everything outside the candidates is no larger than
    # their minimum. A strict gap at the cutoff excludes any tie across it.
    candidates = np.argpartition(probs, -k)[-k:]
    order = candidates[np.argsort(-probs[candidates])]
    ranked = probs[order]
    prior = np.cumsum(ranked) - ranked
    if not prior[-1] > top_p:
        return False
    cut = int(np.argmax(prior >= top_p))
    if not cut or ranked[cut-1] == ranked[cut] or prior[cut] - top_p <= 1e-14:
        return False
    probs.fill(0)
    probs[order[:cut]] = ranked[:cut]
    probs /= probs.sum()
    return True


def draw(probs):
    return int(np.random.choice(len(probs), p=probs))


def reject_sample(p, q, token):
    # Lookup uses a point mass on its next proposed token.
    mass = 1. if q is None else q[token]
    if np.random.random() * mass < p[token]:
        return True, token
    residual = p.copy()
    if q is None:
        residual[token] = 0
    else:
        np.maximum(residual - q, 0, out=residual)
    return False, draw(residual / residual.sum())


class QaltPenalties(c.Structure):
    _fields_ = [
        ("ids", c.c_void_p),
        ("counts", c.c_void_p),
        ("count", c.c_int),
        ("new_draft_mask", c.c_uint32),
        ("presence", c.c_double),
        ("frequency", c.c_double),
        ("repetition", c.c_double),
    ]


class Speculator:
    def __init__(self, engine, ids, cfg, temp=0, top_p=1, penalties=None):
        self.lib, self.ptr, self.check = engine.lib, engine.ptr, engine.check
        self.cap = cfg.get("spec_max", 7)
        self.limit = cfg.get("mtp_max", 4)
        self.threshold = cfg.get("spec_min_p", .45)
        self.lookup = Lookup(ids) if cfg.get("prompt_lookup", False) else None
        self.temp, self.top_p = temp, top_p
        self.penalties = penalties
        self.need_logits = bool(temp or (penalties is not None and penalties.active))
        self.hits = c.c_uint64()
        self.routes = c.c_uint64()
        self.mtp = self.status() > 0 and self.limit > 0
        self.start = self.hits.value, self.routes.value
        self.vocab = getattr(engine, "draft_vocab", None)
        self.scores = np.empty(len(self.vocab), np.float32) if (self.mtp and temp and self.vocab is not None) else None
        self.logits = np.empty((8, len(engine.logits)), np.float32) if self.need_logits else None
        self.gpu_sample = (os.environ.get("QALT_SPARK_GPU_SAMPLE") == "1"
                           and hasattr(self.lib, "qalt_verify_sample"))
        self.drafts = self.accepted = self.steps = self.emitted = 0
        self.lookup_n = self.mtp_calls = 0

    def status(self):
        state = self.lib.qalt_draft_status(self.ptr, c.byref(self.hits), c.byref(self.routes))
        self.check(state >= 0)
        return state

    def batch(self, token, remaining):
        cap = min(self.cap, remaining - 1)
        if self.lookup:
            self.lookup.append(token)
        draft = self.lookup.propose(cap) if self.lookup else []
        self.from_lookup = bool(draft)
        qs = [None] * len(draft)
        if self.mtp and not draft and cap and self.status() == 2:
            confidence = c.c_float()
            for depth in range(min(cap, self.limit)):
                t = self.lib.qalt_draft(self.ptr, draft[-1] if draft else token, depth,
                                        self.scores.ctypes.data if self.scores is not None else None, c.byref(confidence))
                self.check(t >= 0)
                self.mtp_calls += 1
                if confidence.value < self.threshold:
                    break
                if self.temp and self.scores is not None:
                    q = np.zeros(self.logits.shape[1], np.float64)
                    q[self.vocab] = distribution(self.scores, self.temp, self.top_p)
                    qs.append(q)
                    t = draw(q)
                    draft.append(t)
                else:
                    qs.append(None)
                    draft.append(t)
        n = 1 + len(draft)
        inputs = (c.c_int * n)(token, *draft)
        pen = self.penalties if (self.penalties is not None and self.penalties.active) else None
        if self.gpu_sample and self.need_logits and all(q is None for q in qs):
            u = np.ascontiguousarray(np.random.random(n), dtype=np.float64) if self.temp else None
            c_pen = None
            pen_ids = pen_cnts = None
            if pen is not None:
                pen_ids, pen_cnts, pen_n, mask = pen.export_arrays(draft)
                c_pen = QaltPenalties(
                    pen_ids.ctypes.data if pen_n else None,
                    pen_cnts.ctypes.data if pen_n else None,
                    pen_n,
                    mask,
                    pen.presence,
                    pen.frequency,
                    pen.repetition,
                )
            emitted = (c.c_int * n)()
            matched = c.c_int()
            consumed = c.c_int()
            rc = self.lib.qalt_verify_sample(
                self.ptr, inputs, n, c.c_double(self.temp), c.c_double(self.top_p),
                u.ctypes.data if u is not None else None,
                c.byref(c_pen) if c_pen is not None else None,
                emitted, c.byref(matched), c.byref(consumed))
            if rc == -2:
                self.gpu_sample = False
            else:
                self.check(rc >= 1)
                self.steps += 1
                self.drafts += len(draft)
                if self.from_lookup:
                    self.lookup_n += len(draft)
                self.proposed = len(draft)
                self.matched = matched.value
                return [emitted[i] for i in range(rc)]
        choices = (c.c_int * n)()
        self.check(self.lib.qalt_verify(self.ptr, inputs, n,
                   self.logits.ctypes.data if self.need_logits else None, choices) == 0)
        self.steps += 1
        self.drafts += len(draft)
        if self.from_lookup:
            self.lookup_n += len(draft)
        self.proposed = len(draft)
        for i, t in enumerate(draft):
            if self.need_logits:
                scores = pen.apply(self.logits[i], draft[:i]) if pen else self.logits[i]
                if self.temp:
                    p = distribution(scores, self.temp, self.top_p)
                    ok, result = reject_sample(p, qs[i], t)
                else:
                    best = int(scores.argmax())
                    ok, result = (best == t), best
            else:
                ok, result = choices[i] == t, choices[i]
            if not ok:
                self.matched = i
                return draft[:i] + [result]
        self.matched = len(draft)
        if self.need_logits:
            scores = pen.apply(self.logits[n-1], draft) if pen else self.logits[n-1]
            bonus = draw(distribution(scores, self.temp, self.top_p)) if self.temp else int(scores.argmax())
        else:
            bonus = choices[n-1]
        return draft + [bonus]

    def commit(self, emitted):
        # The previous output was the first input. Leave the last new
        # output for the next call, including on EOS or a partial tool call.
        self.check(self.lib.qalt_accept(self.ptr, len(emitted)) == 0)
        accepted = min(self.matched, len(emitted))
        self.accepted += accepted
        self.emitted += len(emitted)
        if self.lookup:
            for t in emitted[:-1]:
                self.lookup.append(t)
            if self.from_lookup:
                self.lookup.observe(accepted, self.proposed)

    def metrics(self):
        self.status()
        hits, routes = self.hits.value - self.start[0], self.routes.value - self.start[1]
        return dict(draft_n=self.drafts, draft_accepted=self.accepted, spec_steps=self.steps,
                    acceptance_pct=100*self.accepted/self.drafts if self.drafts else None,
                    spec_tok_per_step=self.emitted / max(1, self.steps), mtp_calls=self.mtp_calls,
                    lookup_n=self.lookup_n, vram_hit_rate=hits/routes if routes else None)
