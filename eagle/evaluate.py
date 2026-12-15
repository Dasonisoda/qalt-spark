"""Frozen one-shot evaluation. Run after training, including prompt KV warm-up."""
import json
import numpy as np
import torch
from model import Frozen, restore, F
from extract import HERE, row, check, prefill, sha
from pathlib import Path
GATE=.5

def prompt_states():
    import goal40
    path=HERE/'prompts.bin'
    tok=goal40.BPE()
    prompts=[tok.prompt(q) for q in goal40.QUESTIONS.values()]
    if not path.exists():prefill(prompts,path,False)
    a=np.fromfile(path,row)
    check(a)
    for i,p in enumerate(prompts):assert a['token'][a['seq']==i].tolist()==p
    return a

@torch.inference_mode()
def predict(model,f,embedding,prompt,decode,short):
    # Query j starts from the predecessor state + last *known* input.
    # The first query thus uses the last prompt control and the penultimate
    # prompt hidden state. All later branch inputs are student predictions.
    n=len(decode)
    size=30856 if model.multi else 10312
    assert prompt[-1].tobytes()[:size]==decode[0].tobytes()[:size]
    anchors=np.concatenate((prompt[:-1],decode[:-1]))
    tokens=np.concatenate((prompt['token'][1:],decode['token'][1:]))
    h=torch.tensor(anchors['h'].copy(),device='cuda',dtype=torch.float32)[None]
    seed=torch.tensor(tokens.copy(),device='cuda',dtype=torch.long)
    m=len(anchors)
    pos=torch.arange(m,device='cuda')
    branch=pos[-n:]
    mask=pos[None,:]<=branch[:,None]
    diagonal=torch.eye(n,device='cuda',dtype=torch.bool)
    keys,values,guesses,confidence=[],[],[],[]
    for k in range(6):
        x,q,key,v=model.prepare(h,embedding[seed][None],pos if k==0 else branch+k)
        keys.append(key)
        values.append(v)
        if k:mask=torch.cat((mask,diagonal),1)
        att=F.scaled_dot_product_attention(q[:,:,-n:],torch.cat(keys,2),torch.cat(values,2),attn_mask=mask)
        h=model.finish(h[:,-n:],x[:,-n:],att)
        scores=f.logits(h.contiguous(),short)
        value,idx=scores.max(1)
        seed=idx if short is None else short[idx].long()
        guesses.append(seed)
        confidence.append((value-scores.logsumexp(1)).exp())
    return tuple(torch.stack(s,1).cpu().numpy() for s in (guesses,confidence))

def metrics(ids,probs,target):
    n=len(target)
    assert ids.shape==probs.shape==(n,6) and target[-1]==1
    assert np.isfinite(probs).all()
    ix=np.arange(n)[:,None]+np.arange(6)
    valid=ix<n
    equal=(ids==target[ix.clip(max=n-1)])&valid
    prefix=equal.cumprod(1)
    steps=[]
    for k in range(6):
        m=n-k
        prev=m if not k else int(prefix[:m,k-1].sum())
        steps.append(dict(n=m,raw=int(equal[:,k].sum()),prefix=int(prefix[:,k].sum()),prev=prev))
    out={}
    for dynamic in (False,True):
        label='dynamic' if dynamic else 'fixed'
        out[label]={}
        for K in range(2,7):
            allowed=probs[:,:K]>=GATE if dynamic else np.ones((n,K),bool)
            # Low confidence ends drafting. The computed low-confidence
            # token is not sent to verification. Stop after a proposed EOS.
            cont=(ids[:,:K]!=1)&allowed
            computed=np.ones((n,K),bool)
            computed[:,1:]=cont[:,:-1].cumprod(1)
            sent=allowed&computed
            hits=(sent&equal[:,:K]).cumprod(1).sum(1)
            # The production first token comes from prefill. Uniform start
            # estimates exclude that token. Also replay actual round starts.
            at=1
            rounds=[]
            while at<n:
                kept=min(1+int(hits[at]),n-at)
                rounds.append((at,kept,int(computed[at].sum()),int(sent[at].sum())))
                at+=kept
            r=np.asarray(rounds)
            assert r[:,1].sum()==n-1
            out[label][K]=dict(expectation=1+float(hits[1:].mean()),rounds=len(r),
                               replay_kept=float(r[:,1].mean()),calls=float(r[:,2].mean()),
                               sent=float(r[:,3].mean()),accepted=int(hits[r[:,0]].sum()),
                               widths=np.bincount(r[:,3]+1,minlength=8).tolist())
    return dict(tokens=n,steps=steps,**out)

def main():
    model_path=HERE/'eagle_v1.bin'
    meta=json.loads((HERE/'training.json').read_bytes())
    assert meta['model_sha']==sha(model_path)
    prompts=prompt_states()
    held=HERE/'eval_unseen.bin'
    assert sha(held)=='6b2ee933bcfdcfb8c4758d6437f2600172f2ba613f4c131d1cbe8d0043a5c560'
    a=np.fromfile(held,row)
    check(a)
    frozen=Frozen()
    model=restore(model_path,frozen)
    embedding=frozen.unpack(frozen.emb.cuda())
    shortlist=torch.tensor(np.fromfile(HERE/'shortlist.i32','<i4'),device='cuda')
    assert shortlist.unique().numel()==32768 and 0<=shortlist.min() and shortlist.max()<129280
    report={}
    for name,short in [('full',None),('short',shortlist)]:
        report[name]={}
        for i,(task,n) in enumerate(zip(('ko','code','math'),(187,531,198))):
            d=a[a['seq']==i]
            assert len(d)==n and np.array_equal(d['target'][:-1],d['token'][1:])
            ids,probs=predict(model,frozen,embedding,prompts[prompts['seq']==i],d,short)
            stats=metrics(ids,probs,d['target'])
            report[name][task]=stats
            print(name,task,stats['steps'][:4],flush=True)
            np.savez(HERE/f'{name}_{task}.npz',ids=ids,probs=probs)
    (HERE/'acceptance.json').write_text(json.dumps(report,indent=2),'utf8')
if __name__=='__main__':main()
