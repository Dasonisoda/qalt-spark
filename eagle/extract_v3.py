"""Stratified complete-document shards for a time-bounded extraction."""
import json, random, sys
from features_v2 import HERE,sha,encode,audit,capture
def corpus():
    path=HERE/'corpus_v2.jsonl'
    assert sha(path)=='b8b4e86fdd10023e41ed394ff1f95b967eb9da2f1bc3e4c7b105d73a7da58632'
    return list(map(json.loads,path.read_text('utf8').splitlines()))
def main():
    docs=corpus()
    audit(docs)
    rng=random.Random(1101)
    previous=set()
    for i in range(int(sys.argv[1])):
        previous.update(json.loads((HERE/f'v3_{i}.json').read_bytes())['indices'])
    chosen=[]
    for domain in ('ko','python','math'):
        pool=[i for i,d in enumerate(docs) if i not in previous and d['domain']==domain and 'offset' not in d]
        rng.shuffle(pool)
        pool.sort(key=lambda i:not docs[i]['validation'])
        n=0
        for i in pool:
            size=len(encode(docs[i]))
            if n+size>7050:continue
            n+=size
            chosen.append(i)
        print(domain,n,flush=True)
    assert chosen
    name='v3_'+sys.argv[1]
    rows=capture([encode(docs[i]) for i in chosen],name)
    with (HERE/(name+'.json')).open('x') as f:
        json.dump(dict(indices=chosen,rows=len(rows),sha=sha(HERE/(name+'.raw'))),f)
if __name__=='__main__':main()
