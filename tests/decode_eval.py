"""Single-process causal scoring and deterministic generation for the 1214 engine."""
import argparse
import ctypes as c
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from decode_quality import CASES, check, long_case

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import server

PROFILE = ['--tc-prefill', '--no-prewarm-ram', '--no-auto-snapshot',
           '--spark-ced', '--spark-encoder-cache', '--spark-index', '--spark-index-tile', '--spark-read-ahead']


def emit(data):
    print(json.dumps(data, ensure_ascii=False, allow_nan=False), flush=True)


def score(e, name, ids, profile=False):
    """Score token i+1 from exactly the first i+1 inputs. No lookahead or padding."""
    e.reset(all_slots=True)
    e.prefill(ids[:1], lambda: None, manual=True)
    h = hashlib.sha256()
    times, losses, top = [], [], []
    token, choice = c.c_int(), c.c_int()
    logits = e.logits
    reads = e.stats()[4]
    if profile:
        runtime = c.CDLL('libcudart.so')
    for i, target in enumerate(ids[1:]):
        if i:
            token.value = ids[i]
            if profile and i == len(ids)-17:
                runtime.cudaProfilerStart()
            start = time.perf_counter_ns()
            e.check(e.lib.qalt_verify(e.ptr, c.byref(token), 1, logits.ctypes.data, c.byref(choice)) == 0)
            e.check(e.lib.qalt_accept(e.ptr, 1) == 0)
            times.append((time.perf_counter_ns()-start)*1e-6)
        h.update(logits)
        top.append(int(logits.argmax()))
        if i and top[-1] != choice.value and logits[top[-1]] != logits[choice.value]:
            raise RuntimeError('Native choice disagrees with logits')
        z = logits.astype(np.float64)
        z -= z.max()
        losses.append(math.log(np.exp(z).sum()) - z[target])
    if profile:
        runtime.cudaProfilerStop()
    nll = math.fsum(losses)
    return dict(case=name, count=len(losses), nll=nll, ppl=math.exp(nll/len(losses)),
                input_sha=hashlib.sha256(np.array(ids, dtype='<i4')).hexdigest(),
                logits_sha=h.hexdigest(), top_sha=hashlib.sha256(np.array(top, dtype='<i4')).hexdigest(),
                mean_ms=float(np.mean(times)), p50_ms=float(np.median(times)), p95_ms=float(np.percentile(times,95)),
                mb_read=(e.stats()[4]-reads)/1e6, ms=times, losses=losses, top=top)


def generate(e, name, text, limit):
    e.reset(all_slots=True)
    req = dict(messages=[dict(role='user',content=text)], temperature=0,
               enable_thinking=False, reasoning_effort='none')
    prompt, thinking, allowed, prefix = e.chat.render(req)
    out = server.Output(thinking, allowed, [], lambda delta: None)
    if prefix:
        out.feed(prefix)
    finish, _, timings = e.generate(e.chat.encode(prompt), out, limit, 0, 1, lambda: None, 'api')
    answer = out.message()['content']
    return dict(case=name, answer=answer, finish=finish, correct=check(name,answer) if name!='code_speed' else None,
                timings=timings)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('corpus', type=Path, help='Root of ninfer-ppl-1m-v1, data/{domain}/00.txt')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--tokens', type=int, default=768, help='Scored positions per independent stream')
    p.add_argument('--profile', action='store_true')
    p.add_argument('--legacy', action='store_true', help='Use the pre-CED launcher flags')
    p.add_argument('--flags', nargs=argparse.REMAINDER, default=[])
    args = p.parse_args()
    if args.tokens < 32:
        p.error('At least 32 positions required')
    manifest = json.loads((args.corpus/'manifest.json').read_text())
    if manifest['corpus_id']!='ninfer-ppl-1m-v1':
        p.error('Wrong evaluation corpus')
    flags = (PROFILE[:3] if args.legacy else PROFILE) + args.flags
    cfg, env = server.options(flags)
    assert cfg.arch=='deepseek41' and cfg.quant=='IQ2_XXS'
    e = server.Engine(cfg, env, server.Telemetry(cfg, env))
    result = dict(flags=flags, library_sha=hashlib.sha256(Path(server.core_lib_path()).read_bytes()).hexdigest(),
                  model=cfg.model_id, preset=cfg.preset, ctx=cfg.ctx, scores=[], generations=[])
    def save():
        args.output.write_text(json.dumps(result, allow_nan=False, ensure_ascii=False))
    try:
        for domain in ('wikitext','pg19','zhwiki','ninfer'):
            raw = (args.corpus/'data'/domain/'00.txt').read_text(encoding='utf-8')
            ids = e.chat.bpe.encode(raw)[:args.tokens+1]
            if len(ids)!=args.tokens+1:
                raise ValueError('Insufficient stream length')
            item = score(e, domain, ids, args.profile)
            result['scores'].append(item)
            emit({k:v for k,v in item.items() if k not in ('ms','losses','top')})
            save()
            if args.profile:
                return
        rows = result['scores']
        result['ppl'] = math.exp(math.fsum(x['nll'] for x in rows)/sum(x['count'] for x in rows))
        emit({'pooled_ppl':result['ppl']})
        for case in [*CASES, long_case(), ('code_speed', 'Write a Python function to merge overlapping closed intervals. Include a short explanation and three assert tests.', 512)]:
            item = generate(e, *case)
            result['generations'].append(item)
            emit(dict(case=item['case'],correct=item['correct'],tokens=item['timings']['completion'],
                      tok_s=item['timings']['decode_tok_s'],finish=item['finish']))
            save()
    finally:
        e.kv.close()
        e.lib.decoder_close(e.ptr)
        e.native_log.close()


if __name__ == '__main__':
    main()
