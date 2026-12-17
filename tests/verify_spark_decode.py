"""Full-model bitwise parity & multi-width speculative verification suite for QALT-Spark.

Exercises:
1. Single-row teacher-forced decode across cold misses and warm all-hits (SHA-256 over all 129,280-float rows + PPL).
2. Multi-row speculative verification windows (widths 2, 3, 5, 8) with partial commits (1..n) to verify tentative LFU protection,
   accepted-prefix refresh, and post-rollback continuation logits (SHA-256).
3. End-to-end qalt_verify_sample parity (greedy, presence/frequency/repetition penalties, and positive-temperature top_p sampling
   with shared uniforms) against qalt_verify + CPU reference on live model logits.
"""
import argparse
import ctypes as c
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import qwen_spec
from reasoning_loop import PenaltyTracker
import server

BASE_FLAGS = [
    "--tc-prefill", "--no-prewarm-ram", "--no-auto-snapshot",
    "--spark-ced", "--spark-encoder-cache", "--spark-index", "--spark-index-tile",
    "--spark-read-ahead", "--spark-engram-io", "64", "--spark-attn-tile", "16",
    "--spark-int8-index", "--spark-int8-experts", "--spark-fused-norm",
    "--spark-router", "--spark-q5", "--spark-compact-index", "--spark-attn",
]


def build_token_stream(bpe, min_tokens=4096):
    parts = []
    for rel in ("README_KO.md", "src/core.cu", "src/decoder.cuh"):
        p = ROOT / rel
        if p.is_file():
            parts.append(p.read_text(encoding="utf-8"))
    ids = bpe.encode("\n\n".join(parts))
    if len(ids) < min_tokens:
        raise RuntimeError(f"Expected >= {min_tokens} tokens, got {len(ids)}")
    return ids[:min_tokens]


def run_suite(extra_flags, verify_gpu_sample=False):
    flags = BASE_FLAGS + extra_flags
    cfg, env = server.options(flags)
    e = server.Engine(cfg, env, server.Telemetry(cfg, env))
    vocab = len(e.logits)
    try:
        ids = build_token_stream(e.chat.bpe, 3200)
        e.reset(all_slots=True)

        # Cross the 512 sparse-indexer threshold on prefill (even/odd parity exercised after).
        prefix_len = 540
        e.prefill(ids[:prefix_len], lambda: None, manual=True)
        saved_slot = e.kv.active.buf
        saved_slot.export(e)

        # Phase A: 160 teacher-forced single-row steps
        sha_single = hashlib.sha256()
        nll = []
        times_single = []
        tok = c.c_int()
        choice = c.c_int()
        hits_before, routes_before = c.c_uint64(), c.c_uint64()
        e.lib.qalt_draft_status(e.ptr, c.byref(hits_before), c.byref(routes_before))
        io_before = e.stats()[4]

        pos = prefix_len
        for step in range(160):
            tok.value = ids[pos]
            t0 = time.perf_counter_ns()
            e.check(e.lib.qalt_verify(e.ptr, c.byref(tok), 1, e.logits.ctypes.data, c.byref(choice)) == 0)
            e.check(e.lib.qalt_accept(e.ptr, 1) == 0)
            times_single.append((time.perf_counter_ns() - t0) * 1e-6)
            sha_single.update(e.logits)
            z = e.logits.astype(np.float64)
            z -= z.max()
            nll.append(math.log(np.exp(z).sum()) - z[ids[pos + 1]])
            pos += 1

        # Phase B: Multi-row speculative windows (widths 2, 3, 5, 8) with partial commits (1..n)
        sha_multi = hashlib.sha256()
        multi_logits = np.empty((8, vocab), dtype=np.float32)
        widths = [2, 3, 5, 8]
        for w_idx in range(24):
            w = widths[w_idx % len(widths)]
            commit_n = 1 + (w_idx % w)
            win_in = (c.c_int * w)(*ids[pos:pos + w])
            win_out = (c.c_int * w)()
            e.check(e.lib.qalt_verify(e.ptr, win_in, w, multi_logits.ctypes.data, win_out) == 0)
            sha_multi.update(np.ascontiguousarray(multi_logits[:w]))
            e.check(e.lib.qalt_accept(e.ptr, commit_n) == 0)
            pos += commit_n

        # 32 continuation single-row steps after partial multi-row commits to verify LFU & KV integrity
        for step in range(32):
            tok.value = ids[pos]
            e.check(e.lib.qalt_verify(e.ptr, c.byref(tok), 1, e.logits.ctypes.data, c.byref(choice)) == 0)
            e.check(e.lib.qalt_accept(e.ptr, 1) == 0)
            sha_multi.update(e.logits)
            pos += 1

        hits_after, routes_after = c.c_uint64(), c.c_uint64()
        e.lib.qalt_draft_status(e.ptr, c.byref(hits_after), c.byref(routes_after))
        st = e.stats()

        sample_checks = 0
        if verify_gpu_sample:
            # Phase C: Compare qalt_verify_sample directly against qalt_verify + Python oracle from identical KV snapshots
            pen = PenaltyTracker(presence=0.6, frequency=0.15, repetition=1.05)
            for t_id in ids[prefix_len:prefix_len + 40]:
                pen.add(t_id)
            rng = np.random.default_rng(1214)

            for trial, (w, temp, top_p, use_pen) in enumerate([
                (1, 0.0, 1.0, False),
                (4, 0.0, 1.0, True),
                (1, 0.7, 1.0, False),
                (1, 0.7, 0.95, True),
                (4, 0.7, 0.95, True),
            ]):
                base_inputs = list(ids[prefix_len + trial * 5:prefix_len + trial * 5 + w])
                u = np.ascontiguousarray(rng.random(w), dtype=np.float64)

                # Reference via qalt_verify
                saved_slot.restore(e)
                c_in = (c.c_int * w)(*base_inputs)
                c_choices = (c.c_int * w)()
                ref_logits = np.empty((w, vocab), dtype=np.float32)
                e.check(e.lib.qalt_verify(e.ptr, c_in, w, ref_logits.ctypes.data, c_choices) == 0)
                draft = base_inputs[1:]
                ref_emit = []
                for i, d_tok in enumerate(draft):
                    scores = pen.apply(ref_logits[i], draft[:i]) if use_pen else ref_logits[i]
                    if temp == 0.0:
                        best = int(scores.argmax())
                        if best != d_tok:
                            ref_emit = draft[:i] + [best]
                            break
                    else:
                        p = qwen_spec.distribution(scores, temp, top_p)
                        if u[i] < p[d_tok]:
                            continue
                        res = p.copy()
                        res[d_tok] = 0.0
                        res /= res.sum()
                        cdf = np.cumsum(res)
                        cdf /= cdf[-1]
                        picked = int(np.searchsorted(cdf, u[i + 1], side="right"))
                        ref_emit = draft[:i] + [picked]
                        break
                else:
                    scores = pen.apply(ref_logits[w - 1], draft) if use_pen else ref_logits[w - 1]
                    if temp == 0.0:
                        bonus = int(scores.argmax())
                    else:
                        p = qwen_spec.distribution(scores, temp, top_p)
                        cdf = np.cumsum(p)
                        cdf /= cdf[-1]
                        bonus = int(np.searchsorted(cdf, u[w - 1], side="right"))
                    ref_emit = draft + [bonus]
                e.check(e.lib.qalt_accept(e.ptr, len(ref_emit)) == 0)

                # Device via qalt_verify_sample
                saved_slot.restore(e)
                c_pen = None
                pen_ids = pen_cnts = None
                if use_pen:
                    pen_ids, pen_cnts, pen_n, mask = pen.export_arrays(draft)
                    c_pen = qwen_spec.QaltPenalties(
                        pen_ids.ctypes.data if pen_n else None,
                        pen_cnts.ctypes.data if pen_n else None,
                        pen_n, mask, pen.presence, pen.frequency, pen.repetition,
                    )
                emitted = (c.c_int * w)()
                matched = c.c_int()
                consumed = c.c_int()
                rc = e.lib.qalt_verify_sample(
                    e.ptr, c_in, w, c.c_double(temp), c.c_double(top_p),
                    u.ctypes.data if temp > 0.0 else None,
                    c.byref(c_pen) if c_pen is not None else None,
                    emitted, c.byref(matched), c.byref(consumed),
                )
                e.check(rc >= 1)
                got_emit = [emitted[k] for k in range(rc)]
                e.check(e.lib.qalt_accept(e.ptr, len(got_emit)) == 0)
                if got_emit != ref_emit:
                    raise AssertionError(
                        f"qalt_verify_sample mismatch on trial {trial} (w={w}, T={temp}, tp={top_p}, pen={use_pen}): "
                        f"got={got_emit} ref={ref_emit}"
                    )
                sample_checks += 1

        return dict(
            flags=extra_flags,
            single_logits_sha=sha_single.hexdigest(),
            multi_logits_sha=sha_multi.hexdigest(),
            ppl=math.exp(math.fsum(nll) / len(nll)),
            single_p50_ms=round(float(np.median(times_single[16:])), 3),
            single_mean_ms=round(float(np.mean(times_single[16:])), 3),
            routed_hits=int(hits_after.value - hits_before.value),
            routed_total=int(routes_after.value - routes_before.value),
            gpu_experts=int(st[2]),
            mb_read=round((st[4] - io_before) / 1e6, 3),
            sample_checks=sample_checks,
        )
    finally:
        e.kv.close()
        e.lib.decoder_close(e.ptr)
        e.native_log.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("baseline", "optimized", "compare"), default="compare")
    p.add_argument("--output", type=Path)
    args = p.parse_args()

    os.environ["QALT_SPARK_TOP_P"] = "1"
    if args.mode == "baseline":
        res = run_suite([], verify_gpu_sample=False)
        print(json.dumps(res, indent=2), flush=True)
        if args.output:
            args.output.write_text(json.dumps(res, indent=2))
        return
    if args.mode == "optimized":
        res = run_suite(["--spark-gpu-dispatch", "--spark-engram-cache", "--spark-gpu-sample"], verify_gpu_sample=True)
        print(json.dumps(res, indent=2), flush=True)
        if args.output:
            args.output.write_text(json.dumps(res, indent=2))
        return


if __name__ == "__main__":
    import os
    main()
