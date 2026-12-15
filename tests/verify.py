"""Validate scalar, DSpark and EAGLE traces, including rejected candidates."""
import csv,json,sys,re
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'))
from audit import read
from text import RUNS
def run(tag,question):
    log=(RUNS/f'{tag}-{question}.log').read_text('utf-8-sig')
    path=Path(log.splitlines()[0])
    result,rows=read(path)
    stats=dict(re.findall(r'(\w+)=([\d.]+)',log))
    if 'eos=true' not in log or result['ids'][-1]!=1:raise ValueError('incomplete answer')
    if int(stats['tokens'])!=len(result['ids']):raise ValueError('tokens')
    if 'self_k' in stats:
        start=len(result['prompt_ids'])
        with (path/'windows.csv').open() as f:windows=[r for r in csv.DictReader(f) if int(r['position'])>=start]
        with (path/'self.csv').open() as f:spec=list(csv.DictReader(f))
        if len(windows)!=len(spec):raise ValueError('missing self rounds')
        for w,row in zip(windows,spec):
            pos,n,k=map(int,[w['position'],w['width'],w['kept']])
            ids=list(map(int,row['ids'].split()))
            probs=list(map(float,row['probabilities'].split()))
            if (int(row['position']),int(row['proposed']),int(row['accepted']))!=(pos,n-1,k-1):
                raise ValueError('self prefix accounting')
            lookup=int(row['lookup'])
            if (len(ids)!=n-1 or len(probs)!=int(row['steps']) or any(not 0<=p<=1 for p in probs)
                or any(i<0 or i>=129280 for i in ids) or not 0<=int(row['hits'])<=6*len(probs)*int(stats['self_layers'])):
                raise ValueError('bad self draft')
            if lookup:
                if lookup!=len(ids) or probs:raise ValueError('bad lookup')
            elif len(ids)!=sum(p>=float(stats['self_threshold']) for p in probs):
                raise ValueError('threshold mismatch')
            target=result['ids'][pos-start+1:pos-start+1+k]
            if ids[:k-1]!=target[:k-1] or (k<n and target[-1]!=1 and ids[k-1]==target[-1]):
                raise ValueError('wrong self acceptance')
        for key,field in [('proposed','proposed'),('accepted','accepted'),('self_steps','steps'),('self_hits','hits'),('lookup_tokens','lookup')]:
            if sum(int(r[field]) for r in spec)!=int(stats[key]):raise ValueError(key)
        for key,field in [('ffn_file_bytes','file_bytes'),('ffn_h2d_bytes','upload_bytes'),('decode_reuse','reused')]:
            if sum(int(w[field]) for w in windows)!=int(stats[key]):raise ValueError(key)
        if len(windows)+int(stats['accepted'])!=len(result['ids'])-1:raise ValueError('self coverage')
    eagle='eagle=true' in log
    if 'dspark=true' in log or eagle:
        pos=len(result['prompt_ids'])
        with (path/'windows.csv').open() as f:w=[r for r in csv.DictReader(f) if int(r['position'])>=pos]
        with (path/('eagle.csv' if eagle else 'dspark.csv')).open() as f:d=list(csv.DictReader(f))
        def total(values,key):return sum(int(r[key]) for r in values)
        counters={'dspark_steps':len(d),'rounds':len(w),'proposed':total(d,'included'),'accepted':total(d,'accepted'),
                  'ffn_file_bytes':total(w,'file_bytes'),'ffn_h2d_bytes':total(w,'upload_bytes'),
                  'mx_fp4_h2d_bytes':total(d,'bytes'),'decode_reuse':total(w,'reused'),
                  'shared_weight_bytes':total(w,'shared_weight_bytes'),
                  'rollbacks':sum(int(r['width'])!=int(r['kept']) for r in w)}
        if eagle:
            counters['eagle_calls']=counters.pop('dspark_steps')
            counters['eagle_steps']=total(d,'n')
            if counters.pop('mx_fp4_h2d_bytes') or any(not 1<=int(r['n'])<=int(stats['draft']) for r in d):
                raise ValueError('unexpected EAGLE trace')
            if abs(sum(float(r['ms']) for r in d)-float(stats['eagle_ms']))>.001*(len(d)+1):
                raise ValueError('EAGLE timing mismatch')
        for k,v in counters.items():
            if v!=int(stats[k]):raise ValueError(k)
        if len(d)<len(w)-1 or len(w)+counters['accepted']!=len(result['ids'])-1:raise ValueError('coverage')
        for r in d:
            for j in range(int(r['n'])):
                if not (0<=float(r[f'conf{j}'])<=1 and 0<=int(r[f'id{j}'])<129280):raise ValueError('bad draft')
        print('MTP calls',len(d),'rounds',len(w),'discarded positions',counters['proposed']-counters['accepted'])
    return result,rows
if __name__=='__main__':
    if len(sys.argv)<3:raise SystemExit('verify.py REFERENCE_TAG TEST_TAG [more tags]')
    for case in ('ko','code','math'):
        first=run(sys.argv[1],case)
        for tag in sys.argv[2:]:
            if run(tag,case)!=first:raise ValueError(f'{tag} {case} token or route mismatch')
        print(case,'PASS')
