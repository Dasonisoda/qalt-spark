"""Score the text that follows a tensor prefill, so errors in the prefill path show up as perplexity.

Run one fresh process per configuration, then compare two result files:
  prefill_eval.py run CORPUS --output a.npz [--flags ...]
  prefill_eval.py compare a.npz b.npz [...]
decode_eval.py covers the decode path only. It prefills a single token."""
import argparse
import ctypes as c
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

# What qalt-spark.sh server-fast passes, without snapshots. --baseline drops the INT8 stage.
PROFILE = ['--tc-prefill', '--no-prewarm-ram', '--no-auto-snapshot', '--spark-ced', '--spark-encoder-cache',
           '--spark-index', '--spark-index-tile', '--spark-read-ahead',
           '--spark-router', '--spark-q5', '--spark-compact-index', '--spark-attn']
INT8 = ['--spark-engram-io', '64', '--spark-attn-tile', '16', '--spark-int8-index', '--spark-int8-experts',
        '--spark-fused-norm']
DOMAINS = ('wikitext', 'pg19', 'zhwiki', 'ninfer')


def losses(logits, target):
    z = logits.astype(np.float64)
    z -= z.max()
    return math.log(np.exp(z).sum()) - z[target]


def run(args):
    import server
    manifest = json.loads((args.corpus/'manifest.json').read_text())
    if manifest['corpus_id'] != 'ninfer-ppl-1m-v1':
        sys.exit('Wrong evaluation corpus')
    flags = PROFILE + args.flags
    if not args.baseline:
        flags = PROFILE + INT8 + args.flags
        os.environ.setdefault('TC_FUSED_PREFILL_MAX', '48')
    cfg, env = server.options(flags)
    print(json.dumps(dict(settings={k: v for k, v in sorted(env.items()) if 'SPARK' in k or 'PREFILL' in k})), flush=True)
    assert cfg.arch == 'deepseek41' and cfg.tc_prefill
    e = server.Engine(cfg, env, server.Telemetry(cfg, env))
    names, sha, nll, top, first, seconds = [], [], [], [], [], []
    token, choice = c.c_int(), c.c_int()
    try:
        for w in range(args.windows):
            for stream in range(args.streams):
                for domain in DOMAINS:
                    raw = (args.corpus/'data'/domain/f'{stream:02}.txt').read_text(encoding='utf-8')
                    # Odd context sizes reach every chunk remainder and index tile shape.
                    context = args.context + 131*w + 37*stream
                    at = w*(len(raw)//args.windows)
                    ids = e.chat.bpe.encode(raw[at:at+8*(context+args.score)])[:context+args.score]
                    if len(ids) != context+args.score:
                        sys.exit(f'{domain}/{stream:02}: stream too short')
                    e.reset(all_slots=True)
                    start = time.perf_counter()
                    e.prefill(ids[:context], lambda: None, manual=True)
                    seconds.append(time.perf_counter()-start)
                    first.append(e.logits.astype(np.float16))
                    a, b = [], []
                    for i in range(context, len(ids)):
                        if i > context:
                            token.value = ids[i-1]
                            e.check(e.lib.qalt_verify(e.ptr, c.byref(token), 1, e.logits.ctypes.data, c.byref(choice)) == 0)
                            e.check(e.lib.qalt_accept(e.ptr, 1) == 0)
                        if not np.isfinite(e.logits).all():
                            sys.exit('non-finite logits')
                        a.append(losses(e.logits, ids[i]))
                        b.append(int(e.logits.argmax()))
                    names.append(f'{domain}/{stream:02}/{w}')
                    sha.append(hashlib.sha256(np.array([context, *ids], dtype='<i4')).hexdigest())
                    nll.append(a)
                    top.append(b)
                    print(json.dumps(dict(case=names[-1], context=context, ppl=round(math.exp(np.mean(a)), 4),
                                          prefill_s=round(seconds[-1], 3))), flush=True)
    finally:
        e.kv.close()
        e.lib.decoder_close(e.ptr)
        e.native_log.close()
    meta = dict(flags=flags, env={k: v for k, v in os.environ.items() if k.startswith('TC_')},
                library=hashlib.sha256(Path(server.core_lib_path()).read_bytes()).hexdigest())
    np.savez(args.output, meta=json.dumps(meta), names=names, sha=sha, nll=np.array(nll), top=np.array(top),
             first=np.array(first), seconds=np.array(seconds))
    print(json.dumps(dict(tokens=int(np.size(nll)), ppl=math.exp(np.mean(nll)), prefill_s=round(sum(seconds), 2))))


def compare(files):
    base = np.load(files[0])
    print(f'{files[0]}: ppl {math.exp(base["nll"].mean()):.5f}, {base["nll"].size} tokens, prefill {base["seconds"].sum():.1f} s')
    for name in files[1:]:
        other = np.load(name)
        if base['sha'].tolist() != other['sha'].tolist() or base['nll'].shape != other['nll'].shape:
            sys.exit(f'{name}: different inputs')
        # Tokens of one window share their prefill. Resample whole windows.
        delta = (other['nll']-base['nll']).mean(axis=1)
        picks = np.random.default_rng(1).integers(0, len(delta), (20000, len(delta)))
        low, high = np.percentile(delta[picks].mean(axis=1), [2.5, 97.5])
        p, q = (np.exp(x-x.max(axis=1, keepdims=True)) for x in (base['first'].astype(np.float64), other['first'].astype(np.float64)))
        p /= p.sum(axis=1, keepdims=True)
        q /= q.sum(axis=1, keepdims=True)
        kl = (p*(np.log(p+1e-30)-np.log(q+1e-30))).sum(axis=1)
        print(f'{name}: ppl {math.exp(other["nll"].mean()):.5f} ({100*(math.exp(delta.mean())-1):+.3f}%, '
              f'95% {100*(math.exp(low)-1):+.3f}..{100*(math.exp(high)-1):+.3f}), |d nll| {np.abs(other["nll"]-base["nll"]).mean():.4f}, '
              f'top-1 equal {100*(other["top"] == base["top"]).mean():.2f}%, '
              f'first-token KL mean {kl.mean():.2e} max {kl.max():.2e}, identical windows {(other["nll"] == base["nll"]).all(axis=1).sum()}/{len(delta)}, '
              f'prefill {other["seconds"].sum():.1f} s')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)
    r = sub.add_parser('run')
    r.add_argument('corpus', type=Path, help='root of ninfer-ppl-1m-v1')
    r.add_argument('--output', type=Path, required=True)
    r.add_argument('--context', type=int, default=4133, help='prefilled tokens of the first window')
    r.add_argument('--score', type=int, default=128, help='scored tokens, within the local attention window')
    r.add_argument('--streams', type=int, default=4, choices=range(1, 5), help='documents per domain')
    r.add_argument('--windows', type=int, default=4, help='windows per document')
    r.add_argument('--baseline', action='store_true', help='without the INT8 stage, TC_FUSED_PREFILL_MAX as inherited')
    r.add_argument('--flags', nargs=argparse.REMAINDER, default=[])
    q = sub.add_parser('compare')
    q.add_argument('files', nargs='+')
    args = p.parse_args()
    run(args) if args.mode == 'run' else compare(args.files)


if __name__ == '__main__':
    main()
