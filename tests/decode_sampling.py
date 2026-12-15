"""Bitwise tests for qwen_spec.distribution opt-in partial top-p.

Compares qwen_spec.distribution against the exact original full-argsort
reference across scales, ties, edge top_p and flat fallback. Run both as:
  python tests/decode_sampling.py
  QALT_SPARK_TOP_P=1 python tests/decode_sampling.py
Optional bench:
  python tests/decode_sampling.py --bench
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import qwen_spec

N = 129280


def reference_distribution(logits, temperature, top_p):
    scores = logits.astype(np.float64)
    probs = np.exp((scores - scores.max()) / temperature)
    probs /= probs.sum()
    if top_p < 1:
        order = np.argsort(-probs)
        probs[order[np.cumsum(probs[order]) - probs[order] >= top_p]] = 0
        probs /= probs.sum()
    return probs


def bitwise_equal(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        return False
    if np.isnan(a).any() or np.isnan(b).any():
        if not np.array_equal(np.isnan(a), np.isnan(b)):
            return False
        # compare non-nan bytes exactly
        aa = a.copy()
        bb = b.copy()
        aa[np.isnan(aa)] = 0
        bb[np.isnan(bb)] = 0
        return aa.tobytes() == bb.tobytes()
    return a.tobytes() == b.tobytes()


def check_case(name, logits, temperature, top_p):
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        ref = reference_distribution(logits, temperature, top_p)
        got = qwen_spec.distribution(logits, temperature, top_p)
    if not bitwise_equal(got, ref):
        bad = int((~(np.isnan(got) & np.isnan(ref)) & (got != ref)).sum()) if got.shape == ref.shape else -1
        raise AssertionError(f"bitwise mismatch: {name} temp={temperature} top_p={top_p} ndiff={bad}")
    # draw parity with fixed seed when probs valid
    if np.isfinite(got).all() and got.sum() > 0:
        s = sum(name.encode())
        np.random.seed(s)
        e1 = int(np.random.choice(len(ref), p=ref / ref.sum()))
        np.random.seed(s)
        e2 = int(np.random.choice(len(got), p=got / got.sum()))
        assert e1 == e2, f"draw mismatch: {name}"
    return True


def build_cases():
    rng = np.random.default_rng(0)
    cases = []
    # varying scales
    for i, scale in enumerate([0.5, 1.0, 3.0, 10.0]):
        lg = (rng.standard_normal(N) * scale).astype(np.float32)
        cases.append((f"scale-{scale}", lg, 0.8, 0.9))
    for temp in [0.5, 1.0, 1.5]:
        lg = rng.standard_normal(N).astype(np.float32) * 2.0
        cases.append((f"temp-{temp}", lg, temp, 0.9))
    for tp in [0.5, 0.9, 0.95, 0.99]:
        lg = rng.standard_normal(N).astype(np.float32) * 2.0
        cases.append((f"topp-{tp}", lg, 0.8, tp))
    # ties: top block tied
    lg = rng.standard_normal(N).astype(np.float32)
    lg[:10] = 5.0
    cases.append(("ties-top10", lg, 0.8, 0.9))
    # tie block straddling cutoff: 1 winner + 100 ties
    lg = np.zeros(N, np.float32)
    lg[0] = 10.0
    lg[1:101] = 5.0
    cases.append(("ties-cutoff-block", lg, 1.0, 0.9))
    # tie at candidate boundary: 2000 ties occupy ranks around 1024
    lg = np.zeros(N, np.float32)
    lg[0] = 10.0
    lg[1:2001] = 5.0
    cases.append(("ties-boundary-1024", lg, 1.0, 0.5))
    cases.append(("ties-boundary-1024-b", lg, 1.0, 0.9))
    # edge top_p around zero/one
    lg = rng.standard_normal(N).astype(np.float32) * 2.0
    for tp in [0.0, 1e-12, 1e-9, 0.01, 0.999999, 0.9999999, 1.0, 1.5]:
        cases.append((f"edge-topp-{tp}", lg, 0.8, tp))
    # flat fallback: uniform -> cutoff beyond 1024, must fall back
    lg = np.zeros(N, np.float32)
    cases.append(("flat-0.9", lg, 1.0, 0.9))
    cases.append(("flat-0.5", lg, 1.0, 0.5))
    # temperature == 0: no change expected
    lg = rng.standard_normal(N).astype(np.float32)
    cases.append(("temp-zero", lg, 0, 0.9))
    cases.append(("temp-zero-topp1", lg, 0, 1.0))
    # small vocab sanity (fast path must not trigger, still bitwise)
    lg_small = rng.standard_normal(1000).astype(np.float32)
    cases.append(("small-1000", lg_small, 0.8, 0.9))
    return cases


def run_tests():
    assert qwen_spec._PARTIAL_TOP_P == (os.environ.get("QALT_SPARK_TOP_P") == "1")
    peaked = np.ones(N) * (.05 / (N - 1))
    peaked[0] = .95
    assert qwen_spec._partial_top_p(peaked, .9)
    assert np.count_nonzero(peaked)==1 and peaked[0]==1
    for probs, threshold in [(np.ones(N)/N, .9), (np.ones(N)/N, .001)]:
        original = probs.copy()
        assert not qwen_spec._partial_top_p(probs, threshold)
        assert np.array_equal(original, probs)
    cases = build_cases()
    for name, lg, temp, tp in cases:
        check_case(name, lg, temp, tp)
    flag = os.environ.get("QALT_SPARK_TOP_P", "0")
    print(f"decode_sampling ok: {len(cases)} cases (QALT_SPARK_TOP_P={flag})")


def run_bench():
    rng = np.random.default_rng(1)
    lg = (rng.standard_normal(N) * 2.0).astype(np.float32)
    for temp in (.4, .8):
        for fn in (reference_distribution, qwen_spec.distribution):
            fn(lg, temp, .95)
            samples = []
            for _ in range(20):
                start = time.perf_counter()
                y = fn(lg, temp, .95)
                samples.append(1e3 * (time.perf_counter() - start))
            print(f"{fn.__name__} T={temp} retained={np.count_nonzero(y)} median={np.median(samples):.3f} ms")


if __name__ == "__main__":
    run_tests()
    if "--bench" in sys.argv:
        run_bench()
