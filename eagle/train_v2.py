"""Train v2 or --v3 using verified prefill shards. No evaluation inputs."""
import json,sys
import numpy as np
from extract import HERE,sha,row,check as legacy_check
from features_v2 import raw,check,encode,audit
from teacher_v2 import tok,clean,grams,forbidden
CORPUS=HERE/'corpus_v2.jsonl'
WEIGHTS=HERE/'eagle_v2.bin'
SHORT=HERE/'shortlist_v2.i32'
V=129280

def shortlist(docs,teacher_ids,path=SHORT):
    # Derive rank exclusively from train tokens and train teacher candidates.
    # Exclude individual marker pieces even when they are rare alternatives.
    counts=np.bincount([x for d in docs if not d['validation'] for x in encode(d)],minlength=V)
    soft=np.bincount(teacher_ids,minlength=V)
    rank=np.lexsort((np.arange(V),-soft,-counts))
    def safe(i):
        s=tok.raw(i).decode('utf8','replace')
        return clean(s,[]) and i<128800
    result=[]
    for i in rank:
        if safe(int(i)):result.append(int(i))
        if len(result)==32768:break
    ids=np.array(result,dtype='<i4')
    assert len(set(result))==32768 and all(map(safe,result)) and not (grams(result)&forbidden)
    with path.open('xb') as f:ids.tofile(f)
    return dict(observed=int((counts[ids]>0).sum()),seen_or_soft=int(((counts+soft)[ids]>0).sum()),
                sha=sha(path),markers=0,prompt_5grams=0)

def v3_rows(docs,expected=None):
    result={}
    for manifest in sorted(HERE.glob('v3_[0-9]*.json')):
        info=json.loads(manifest.read_bytes())
        if expected is not None and not set(info['indices']).intersection(expected):continue
        path=manifest.with_suffix('.raw')
        assert sha(path)==info['sha']
        bank=np.memmap(path,raw,'r')
        cursor=0
        for i in info['indices']:
            assert i not in result and 'offset' not in docs[i]
            ids=encode(docs[i])
            part=bank[cursor:cursor+len(ids)]
            check(part)
            assert part['token'].tolist()==ids
            result[i]=part
            cursor+=len(ids)
        assert cursor==len(bank)==info['rows']
    assert result
    return result

def dataset(complete=False,v3=False):
    from train_eagle import T,SEED
    import torch
    if v3:
        from extract_v3 import corpus
        docs=corpus()
        extra=v3_rows(docs)
    else:docs=list(map(json.loads,CORPUS.read_text('utf8').splitlines()))
    stats=audit(docs)
    splits=[[],[]]
    parts=[]
    offset=0
    fresh=legacy=validation=0
    soft=[]
    if not complete:
        teacher=np.memmap(HERE/'teacher_v2.raw',raw,'r')
        if not v3:
            path=HERE/'train_hidden.bin'
            assert sha(path)==json.loads((HERE/'training.json').read_bytes())['data_sha']
            old=np.memmap(path,row,'r')
    for i,d in enumerate(docs):
        ids=encode(d)
        if complete:
            if i%90==0:
                segment=np.memmap(HERE/f'corpus_v2_{i}.raw',raw,'r')
                cursor=0
            part=segment[cursor:cursor+len(ids)]
            cursor+=len(ids)
            check(part)
        elif 'offset' in d:
            ids=ids[-len(d['ids'])-1:]
            part=teacher[d['offset']:d['offset']+len(ids)-1]
            check(part)
            assert np.array_equal(part['target'],ids[1:])
            ids=ids[:-1]
        elif v3:
            if i not in extra:continue
            part=extra[i]
        elif 'legacy' in d:
            # Auxiliary loss with unavailable early taps masked out. Retain
            # the original eight probabilities without inventing new logits.
            a=old[old['seq']==d['legacy']]
            legacy_check(a)
            part=np.zeros(len(a),dtype=raw)
            part['token']=a['token']
            part['target']=a['target']
            part['h'][:,10240:]=a['h']
            part['top'][:,:8]=a['top']
            part['top']['score'][:,8:]=-np.inf
            legacy+=len(part)
        else:continue
        assert np.array_equal(part['token'],ids)
        if complete or v3 or 'offset' in d:fresh+=len(part)
        n=len(part)
        val=d['validation']
        if val:validation+=n
        else:soft.extend(part['top']['id'].flatten().tolist())
        parts.append(part)
        for j in range(0,n-1,T):splits[int(val)].append((offset+j,offset+n))
        offset+=n
    a=np.concatenate(parts)
    assert len(a)==offset and validation and fresh
    # Only use the vetted, non-evaluation vocabulary to filter teacher tails.
    blocked=np.array([not clean(tok.raw(i).decode('utf8','replace'),[]) for i in range(V)])
    idx=blocked[a['top']['id']]
    assert not idx[:,0].any() and not blocked[a['token']].any()
    a['top']['score'][idx]=-np.inf
    a['top']['id'][idx]=0
    sh=shortlist(docs,soft,HERE/'shortlist_v3.i32' if v3 else SHORT)
    meta=dict(seed=SEED,corpus_sha=sha(CORPUS),corpus_tokens=sum(stats.values()),multi_rows=fresh,
              auxiliary_rows=legacy,train_rows=offset-validation,validation_rows=validation,
              shortlist=sh,masked_candidates=int(idx.sum()),weight_decay=.05,dropout=.1,batch=8)
    if v3:meta.update(extracted_docs=sorted(extra),on_policy=sum(len(d['ids']) for d in docs if 'ids' in d))
    print(meta,flush=True)
    def gpu(x):return torch.from_numpy(x.copy()).cuda()
    data=(gpu(a['h']),gpu(a['token']).long(),gpu(a['top']['id']).long(),gpu(a['top']['score']))
    return data,splits,meta

if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    import train_eagle
    v3='--v3' in sys.argv
    weights=HERE/'eagle_v3.bin' if v3 else WEIGHTS
    assert not weights.exists() and not (v3 and '--complete' in sys.argv)
    train_eagle.main(lambda:dataset('--complete' in sys.argv,v3),multi=True,batch_size=8,
                     epochs=14 if v3 else 6,weights=weights,version=3 if v3 else 2)
