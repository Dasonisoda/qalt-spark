"""Offline acceptance on the locked IQ2_XS trajectories and standalone CUDA timing."""
import json,sys
import torch
import numpy as np
from extract import HERE,sha,row
from features_v2 import raw,check
from model import Frozen,restore
from evaluate import predict,metrics
from latency import measure

def main():
    # HiddenWriter opens its output exclusively. If extraction is still
    # finishing, wait for the writer to close before timing CUDA graphs.
    import time
    deadline=time.monotonic()+90
    while True:
        try:
            with (HERE/'eval_v2.raw').open('rb') as stream:
                data=np.fromfile(stream,raw)
            break
        except PermissionError:
            if time.monotonic()>=deadline:raise
            time.sleep(1)
    assert len(data)==1042
    check(data)
    version='v3' if '--v3' in sys.argv else 'v2'
    meta=json.loads((HERE/f'training_{version}.json').read_bytes())
    path=HERE/f'eagle_{version}.bin'
    assert meta['model_sha']==sha(path)
    assert meta['shortlist']['sha']==sha(HERE/f'shortlist_{version}.i32')
    frozen=Frozen()
    net=restore(path,frozen)
    assert net.multi
    shortlist=torch.from_numpy(np.fromfile(HERE/f'shortlist_{version}.i32','<i4')).cuda()
    assert shortlist.unique().numel()==32768 and 0<=shortlist.min() and shortlist.max()<129280
    docs=list(map(json.loads,(HERE/'corpus_v2.jsonl').read_text('utf8').splitlines()))
    d=next(d for d in docs if 'offset' in d and not d['validation'] and len(d['ids'])>256)
    rows=np.memmap(HERE/'teacher_v2.raw',raw,'r')[d['offset']:d['offset']+257]
    timings={}
    for name,ids in [('short',shortlist),('full',None)]:
        timings[name]=measure(frozen,net,ids,rows=rows)
        print(name,timings[name]['mean_ms'],'ms/step',flush=True)
    (HERE/f'latency_{version}.json').write_text(json.dumps(timings,indent=2),'utf8')
    p=np.fromfile(HERE/'prompts.bin',row)
    ref=np.fromfile(HERE/'eval_unseen.bin',row)
    assert sha(HERE/'eval_unseen.bin')=='6b2ee933bcfdcfb8c4758d6437f2600172f2ba613f4c131d1cbe8d0043a5c560'
    emb=frozen.unpack(frozen.emb.cuda())
    report={}
    for name,short in [('short',shortlist),('full',None)]:
        report[name]={}
        start=0
        for i,task in enumerate(('ko','code','math')):
            prompt=p[p['seq']==i]
            answer=ref[ref['seq']==i]
            n=len(prompt)
            a=data[start:start+n]
            b=data[start+n-1:start+n-1+len(answer)]
            start+=n-1+len(answer)
            for part,expected in [(a,prompt),(b,answer)]:
                for k in ['token','target']:assert np.array_equal(part[k],expected[k])
                assert np.array_equal(part['h'][:,10240:],expected['h'])
                assert np.array_equal(part['top'][:,:8],expected['top'])
            ids,probs=predict(net,frozen,emb,a,b,short)
            if short is not None:
                changed=b.copy()
                j=len(b)//2
                changed['h'][j:]=0
                changed['token'][j+1:]=63
                after,pr=predict(net,frozen,emb,a,changed,short)
                assert np.array_equal(after[:j+1],ids[:j+1]) and np.array_equal(pr[:j+1],probs[:j+1])
                assert (after[j+1:]!=ids[j+1:]).any()
            stats=metrics(ids,probs,b['target'])
            report[name][task]=stats
            print(name,task,stats['steps'][0],[(k,stats['fixed'][k]['expectation']) for k in (2,3,4)],flush=True)
        assert start==len(data)
    (HERE/f'acceptance_{version}.json').write_text(json.dumps(report,indent=2),'utf8')
if __name__=='__main__':main()
