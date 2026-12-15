"""Measure full-model teacher-forced decode after a long, deterministic prefill."""
import argparse
import ctypes as c
import hashlib
import math
from pathlib import Path
import time

import numpy as np

from decode_eval import PROFILE, emit, server


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('corpus', type=Path)
    p.add_argument('--context', type=int, default=20480)
    p.add_argument('--steps', type=int, default=256)
    p.add_argument('--rounds', type=int, default=3)
    p.add_argument('--flags', nargs=argparse.REMAINDER, default=[])
    a = p.parse_args()
    cfg, env = server.options(PROFILE+a.flags)
    e = server.Engine(cfg, env, server.Telemetry(cfg,env))
    try:
        ids = e.chat.bpe.encode((a.corpus/'data/wikitext/01.txt').read_text('utf8'))
        assert 1 <= a.context and a.context+a.steps+1 <= len(ids)
        data = ids[:a.context+a.steps+1]
        digest = hashlib.sha256(np.array(data,dtype='<i4')).hexdigest()
        e.prefill(data[:a.context],lambda:None,manual=True)
        slot = e.kv.active.buf
        slot.export(e)
        for r in range(a.rounds):
            if r:
                slot.restore(e)
            token, choice = c.c_int(), c.c_int()
            times, nll = [], []
            logits = hashlib.sha256()
            before = e.stats()[4]
            for i in range(a.context,a.context+a.steps):
                token.value=data[i]
                start=time.perf_counter_ns()
                e.check(e.lib.qalt_verify(e.ptr,c.byref(token),1,e.logits.ctypes.data,c.byref(choice))==0)
                e.check(e.lib.qalt_accept(e.ptr,1)==0)
                times.append((time.perf_counter_ns()-start)*1e-6)
                logits.update(e.logits)
                z=e.logits.astype('float64')
                z-=z.max()
                nll.append(math.log(np.exp(z).sum())-z[data[i+1]])
            emit(dict(round=r+1, context=a.context, steps=a.steps, token_sha=digest, logits_sha=logits.hexdigest(),
                      ppl=math.exp(math.fsum(nll)/a.steps), mean_ms=float(np.mean(times)),
                      median_ms=float(np.median(times)), p95_ms=float(np.percentile(times,95)),
                      tok_s=1000/float(np.mean(times)), mb_read=(e.stats()[4]-before)/1e6))
    finally:
        e.kv.close()
        e.lib.decoder_close(e.ptr)
        e.native_log.close()


if __name__ == '__main__':
    main()
