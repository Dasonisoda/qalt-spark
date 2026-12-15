"""Sprint 10 multi-tap rows. Never mix the unseen trajectory into training."""
import json,subprocess,sys
import numpy as np
from extract import HERE,ROOT,row,package,sha
from teacher_v2 import tok,questions,clean,text

raw=np.dtype([('token','<i4'),('target','<i4'),('h','<f2',15360),
              ('top',[('id','<i4'),('score','<f4')],16)])
assert raw.itemsize==30856

def check(a):
    assert np.isfinite(a['h']).all() and (a['h'].reshape(-1,5120)!=0).any(1).all()
    top=a['top']
    assert np.isfinite(top['score']).all() and (np.diff(top['score'])<=0).all()
    assert (np.diff(np.sort(top['id']))>0).all() and (top['id']>=0).all() and (top['id']<129280).all()
    assert np.array_equal(top['id'][:,0],a['target'])

def capture(seqs,name):
    env=package()
    env['TC_MULTI_TAP']='1'
    assert len(seqs)<=200 and sum(map(len,seqs))<=50000
    payload=''.join(f"{len(s)} "+' '.join(map(str,s))+'\n' for s in seqs)
    path=HERE/(name+'.raw')
    with (HERE/(name+'.log')).open('x') as log:
        subprocess.run([HERE/'prefill.exe','--dump-prefill',path],input=payload.encode(),stderr=log,env=env,check=True,cwd=ROOT)
    a=np.fromfile(path,raw)
    assert np.array_equal(a['token'],np.concatenate(seqs))
    check(a)
    print(name,len(a),sha(path),flush=True)
    return a

def unseen():
    # Recreate full context including the prompt. Compare every legacy state/logit.
    ref=np.fromfile(HERE/'eval_unseen.bin',row)
    assert sha(HERE/'eval_unseen.bin')=='6b2ee933bcfdcfb8c4758d6437f2600172f2ba613f4c131d1cbe8d0043a5c560'
    p=np.fromfile(HERE/'prompts.bin',row)
    docs=[np.concatenate((p[p['seq']==i][:-1],ref[ref['seq']==i])) for i in range(3)]
    a=capture([d['token'] for d in docs],'eval_v2')
    b=np.concatenate(docs)
    for k in ['token','target']:assert np.array_equal(a[k],b[k])
    assert np.array_equal(a['h'][:,10240:],b['h'])
    assert np.array_equal(a['top'][:,:8],b['top'])
    print('all legacy logits, final states and labels identical',len(b))

def teacher():
    path=HERE/'teacher_v2.raw'
    a=np.memmap(path,raw,'r')
    offset=0
    for label,q in questions().items():
        r=json.loads((text.RUNS/f'run-s10teacher-{label}/result.json').read_bytes())
        assert r['prompt_ids']==tok.prompt(q)
        ids=r['ids']
        part=a[offset:offset+len(ids)]
        at=offset
        offset+=len(ids)
        check(part)
        assert part['target'].tolist()==ids and part['token'].tolist()==[r['prompt_ids'][-1]]+ids[:-1]
        # Never retokenize the teacher output. Trim only an incomplete final UTF-8 character.
        while True:
            try:
                answer=b''.join(tok.raw(x) for x in ids if x!=1).decode()
                break
            except UnicodeDecodeError as err:
                if err.end!=len(err.object):raise
                ids.pop()
        if not clean(q+'\n'+answer,tok.prompt(q)+ids):
            print('rejected',label)
            continue
        domain=label.rstrip('0123456789')
        yield dict(domain=domain,source='IQ2_XS fast',question=q,answer=answer,ids=ids,offset=at,
                   eos=ids[-1]==1,validation=label==domain+'17')
    assert offset==len(a)

def encode(d):
    ids=d.get('ids')
    if ids is None:ids=tok.prompt(d['answer'])[2:-2]+[1]
    return tok.prompt(d['question'])+ids

def audit(docs):
    stats={}
    assert len(set(d['answer'] for d in docs))==len(docs)
    for d in docs:
        ids=encode(d)
        assert 4<len(ids)<=1024 and clean(d['question']+'\n'+d['answer'],ids)
        k=d['domain']
        stats[k]=stats.get(k,0)+len(ids)
    print('0 prompt 5-grams, 0 deny matches',stats,len(docs),sum(stats.values()))
    return stats

def general():
    old=json.loads((HERE/'training.json').read_bytes())
    assert sha(HERE/'corpus_general.jsonl')==old['corpus_sha']
    for i,line in enumerate((HERE/'corpus_general.jsonl').read_text('utf8').splitlines()):
        d=json.loads(line)
        if clean(d['question']+'\n'+d['answer'],encode(d)):
            yield dict(d,legacy=i,validation=i in old['val_sequences'])
    from general_v2 import examples
    for domain,q,ans in examples():
        d=dict(domain=domain,source='original v2',question=q,answer=ans,validation=False)
        if clean(q+'\n'+ans,encode(d)):yield d

def build():
    docs=list(teacher())
    print('on-policy responses',len(docs),'tokens',sum(len(d['ids']) for d in docs),'EOS',sum(d['eos'] for d in docs))
    docs.extend(general())
    stats=audit(docs)
    assert 70000<=sum(stats.values())<=100000
    with (HERE/'corpus_v2.jsonl').open('x',encoding='utf8') as f:
        for d in docs:print(json.dumps(d,ensure_ascii=False),file=f)

def extract_all():
    docs=list(map(json.loads,(HERE/'corpus_v2.jsonl').read_text('utf8').splitlines()))
    audit(docs)
    # Bound residual and timeline allocations on the 24 GiB machine.
    for i in range(0,len(docs),90):
        capture([encode(d) for d in docs[i:i+90]],f'corpus_v2_{i}')

if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    {'unseen':unseen,'build':build,'all':extract_all,'general':lambda:audit(list(general()))}[sys.argv[1]]()
