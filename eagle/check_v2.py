"""Read-only post-training verification of saved v2 artifacts."""
import json,sys
import numpy as np
from features_v2 import HERE,sha,audit,raw,check
from teacher_v2 import clean,tok,forbidden,grams

def main():
    if not __debug__:raise RuntimeError('assertions required')
    version='v3' if '--v3' in sys.argv else 'v2'
    meta=json.loads((HERE/f'training_{version}.json').read_bytes())
    corpus=HERE/'corpus_v2.jsonl'
    assert sha(corpus)==meta['corpus_sha'] and sha(HERE/f'eagle_{version}.bin')==meta['model_sha']
    docs=list(map(json.loads,corpus.read_text('utf8').splitlines()))
    assert sum(audit(docs).values())==meta['corpus_tokens']
    assert not set(d['question'] for d in docs if d['validation']).intersection(
        d['question'] for d in docs if not d['validation'])
    bank=np.memmap(HERE/'teacher_v2.raw',raw,'r')
    total=0
    for d in docs:
        if 'offset' not in d:continue
        ids=d['ids']
        data=bank[d['offset']:d['offset']+len(ids)]
        assert data['target'].tolist()==ids
        assert data['token'].tolist()==[tok.prompt(d['question'])[-1]]+ids[:-1]
        assert b''.join(tok.raw(x) for x in ids if x!=1).decode()==d['answer']
        check(data)
        total+=len(ids)
    assert total==meta['multi_rows'] or meta['auxiliary_rows']==0
    if version=='v3':
        from train_v2 import v3_rows
        extra=v3_rows(docs,meta['extracted_docs'])
        assert sorted(extra)==meta['extracted_docs'] and meta['auxiliary_rows']==0
        assert total+sum(map(len,extra.values()))==meta['multi_rows']==meta['train_rows']+meta['validation_rows']
    path=HERE/f'shortlist_{version}.i32'
    assert meta['shortlist']['sha']==sha(path)
    ids=np.fromfile(path,'<i4').tolist()
    assert len(ids)==len(set(ids))==32768 and min(ids)>=0 and max(ids)<129280
    assert not (grams(ids)&forbidden)
    assert all(clean(tok.raw(i).decode('utf8','replace'),[]) for i in ids)
    print(total,'on-policy tokens, disjoint validation questions, 32768 screened IDs and checkpoint SHA PASS')

if __name__=='__main__':main()
