"""Independent launch modes. Only the eval packer reads reference responses."""
import os, sys, json, subprocess, argparse, hashlib
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'src'))
import text

raw=np.dtype([('token','<i4'),('target','<i4'),('h','<f2',5120),
              ('top',[('id','<i4'),('score','<f4')],8)])
row=np.dtype(raw.descr+[('seq','<i4'),('pos','<i4'),('next','<i4')])
assert raw.itemsize==10312 and row.itemsize==10324
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def package():
    text.MODEL=text.BASE_MODEL.replace('IQ1_M','IQ2_XS')
    text.PACK=ROOT/'models'/text.MODEL
    env={k:v for k,v in os.environ.items() if not k.startswith('TC_')}
    text.validate(env,False)
    return env
def check(a):
    assert np.isfinite(a['h']).all() and (a['h']!=0).any(1).all()
    top=a['top']
    assert np.isfinite(top['score']).all() and (np.diff(top['score'])<=0).all()
    assert (np.diff(np.sort(top['id']))>0).all() and (top['id']>=0).all() and (top['id']<129280).all()
    assert (top['id'][:,0]==a['target']).all()
def indexed(a,seqs,dest,eval_mode=False):
    check(a)
    b=np.empty(len(a),dtype=row)
    for field in raw.names:b[field]=a[field]
    off=0
    for i,ids in enumerate(seqs):
        t=b[off:off+len(ids)]
        assert np.array_equal(t['token'],ids)
        t['seq']=i
        t['pos']=np.arange(len(ids))
        t['next'][:-1]=ids[1:]
        t['next'][-1]=1 if eval_mode else -1
        if eval_mode:assert np.array_equal(t['next'],t['target'])
        off+=len(ids)
    assert off==len(b)
    with dest.open('xb') as f:b.tofile(f)
    print(dest,len(b),sha(dest))
def evaluate(tag,dest):
    import goal40
    ids=[]
    for key,n in zip(goal40.QUESTIONS,[187,531,198]):
        r=json.loads((text.RUNS/f'run-{tag}-{key}/result.json').read_bytes())
        assert r['prompt_ids']==text.BPE().prompt(goal40.QUESTIONS[key])
        assert len(r['ids'])==n and r['ids'][-1]==1
        ids.append(r['prompt_ids'][-1:]+r['ids'][:-1])
    indexed(np.fromfile(HERE/'eval.raw',raw),ids,dest,True)
def prefill(seqs,dest,smoke):
    env=package()
    assert not dest.exists()
    path=dest.with_suffix('.rawtmp')
    data=''.join(f"{len(s)} "+' '.join(map(str,s))+'\n' for s in seqs)
    with dest.with_suffix('.log').open('x') as log:
        subprocess.run([HERE/'prefill.exe','--dump-prefill',path],cwd=ROOT,env=env,
                       input=data.encode(),stderr=log,check=True)
    a=np.fromfile(path,raw)
    if smoke:
        ref=np.fromfile(HERE/'smoke.raw',raw)
        b=a[-len(ref):]
        errs={}
        for name,x,y in [('hidden',b['h'],ref['h']),('logits',b['top']['score'],ref['top']['score'])]:
            x,y=x.astype(float),y.astype(float)
            errs[name]=float((np.linalg.norm(x-y,axis=1)/np.linalg.norm(y,axis=1)).max())
        print('max relL2',errs,'rows',len(ref))
        assert max(errs.values())<1e-5 and np.array_equal(b['top']['id'],ref['top']['id'])
        assert np.array_equal(b['target'],ref['target']) and np.array_equal(b['token'],ref['token'])
        print('byte equal',b.tobytes()==ref.tobytes())
    indexed(a,seqs,dest)
    path.unlink()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dump-prefill',type=Path,required=True)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--smoke',action='store_true')
    mode.add_argument('--eval-tag')
    mode.add_argument('--train',action='store_true')
    args=p.parse_args()
    if args.eval_tag:evaluate(args.eval_tag,args.dump_prefill)
    elif args.smoke:
        ref=np.fromfile(HERE/'smoke.raw',raw)
        prefill([text.BPE().prompt(text.SMOKE)+ref['target'][:-1].tolist()],args.dump_prefill,True)
    else:
        from corpus import audit
        prefill(audit(),args.dump_prefill,False)
