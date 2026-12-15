"""Train only on verified corpus rows. No benchmark file is opened here."""
import json, time, math, random
import torch
import numpy as np
from model import Draft, Frozen, export, D, BF, V, F
from extract import HERE, row, check, sha, text

T=96
BATCH=4
EPOCHS=24
SEED=817
DATA=HERE/'train_hidden.bin'
WEIGHTS=HERE/'eagle_v1.bin'
CORPUS=HERE/'corpus_general.jsonl'
CORPUS_SHA='450e066b93ee5570e6f297450cddff2be6c86d31fe3b0922a4d23d03dccee020'

def dataset():
    assert sha(CORPUS)==CORPUS_SHA
    a=np.fromfile(DATA,row)
    check(a)
    docs=list(map(json.loads,CORPUS.read_text('utf8').splitlines()))
    val=[i for i,d in enumerate(docs) if i in (3,14) or 60<=i<=65 or 'Lib/bisect.py' in d['source']]
    tok=text.BPE()
    splits=[[],[]]
    offset=0
    for i,d in enumerate(docs):
        ids=tok.prompt(d['question'])+tok.prompt(d['answer'])[2:-2]+[1]
        n=len(ids)
        r=a[offset:offset+n]
        assert (r['seq']==i).all() and np.array_equal(r['pos'],np.arange(n))
        assert np.array_equal(r['token'],ids) and np.array_equal(r['next'],ids[1:]+[-1])
        for j in range(0,n-1,T):
            splits[int(i in val)].append((offset+j,offset+n))
        offset+=n
    assert offset==len(a) and DATA.stat().st_size==offset*row.itemsize
    train=~np.isin(a['seq'],val)
    counts=np.bincount(a['token'][train],minlength=V)
    shortlist=np.argsort(-counts,kind='stable')[:32768].astype('<i4')
    shortlist.tofile(HERE/'shortlist.i32')
    meta=dict(seed=SEED,corpus_sha=CORPUS_SHA,data_sha=sha(DATA),val_sequences=val,
              train_rows=int(train.sum()),validation_rows=int((~train).sum()),docs=len(docs),
              shortlist_observed=int(np.count_nonzero(counts)))
    print(meta,flush=True)
    def gpu(x):return torch.from_numpy(x.copy()).cuda()
    tensors=(gpu(a['h']),gpu(a['token']).long(),gpu(a['top']['id']).long(),gpu(a['top']['score']))
    return tensors,splits,meta

def loss_batch(net,frozen,data,batch):
    hidden,tok,ids,score=data
    start,end=torch.tensor(batch,device='cuda').T
    index=start[:,None]+torch.arange(T+3,device='cuda')
    valid=index<end[:,None]
    index=index.minimum(end[:,None]-1)
    h=hidden[index].float()
    emb=frozen.emb[tok[index[:,1:]]]
    total=0.
    stats=[]
    for k,y in enumerate(net.rollout(h[:,:T],emb),1):
        j=index[:,k:k+T]
        mask=valid[:,k:k+T].flatten()
        top=ids[j].reshape(-1,ids.size(-1))
        prob=score[j].reshape_as(top).softmax(-1)
        logits=F.linear(y.flatten(0,1).to(BF),frozen.head).float()
        # Full-vocabulary normalization. Equal mass on greedy and soft targets.
        if net.multi:
            z=logits.log_softmax(1).gather(1,top)
            ce=-.5*(z[:,0]+(z*prob).sum(1))
        else:
            z=logits.gather(1,top)
            ce=torch.logsumexp(logits,1)-.5*(z[:,0]+(z*prob).sum(1))
        reg=F.smooth_l1_loss(y,h[:,k:k+T,-D:],reduction='none',beta=.1).mean(-1).flatten()
        combined=ce+5*reg
        total=total+(.8**(k-1))*(combined*mask).sum()/mask.sum().clamp_min(1)
        with torch.no_grad():
            hit=logits.argmax(1)==top[:,0]
            stats.append(torch.stack([mask.sum(),(ce*mask).sum(),(reg*mask).sum(),(hit&mask).sum()]))
    return total/2.44,torch.stack(stats)

def summary(s):
    vals=s.cpu().numpy()
    result={}
    avg=0
    for k,(n,ce,reg,hit) in enumerate(vals,1):
        result[f'k{k}']=dict(n=int(n),ce=float(ce/n),smooth=float(reg/n),accuracy=float(hit/n))
        avg+=float((ce+5*reg)/n)*.8**(k-1)
    result['loss']=avg/2.44
    return result

def main(loader=dataset,multi=False,batch_size=BATCH,epochs=EPOCHS,weights=WEIGHTS,version=2):
    random.seed(SEED)
    torch.manual_seed(SEED)
    assert torch.cuda.get_device_capability()==(12,0)
    print(torch.__version__,torch.cuda.get_device_name())
    data,(train,val),meta=loader()
    frozen=Frozen(training=True)
    net=Draft(frozen.norm,multi=multi).cuda()
    meta['params']=sum(x.numel() for x in net.parameters())
    print(meta['params'],'parameters',len(train),'training chunks')
    opt=torch.optim.AdamW(net.parameters(),lr=.00025,weight_decay=.05 if multi else .02,betas=(.9,.95),fused=True)
    best=float('inf')
    patience=0
    steps=math.ceil(len(train)/batch_size)
    start=time.perf_counter()
    suffix=f'_v{version}' if multi else ''
    limit=2 if multi and version==2 else 3
    meta.update(patience=limit,epoch_cap=epochs)
    with (HERE/f'curve{suffix}.jsonl').open('x',encoding='utf8') as curve:
        for epoch in range(1,epochs+1):
            random.shuffle(train)
            log={'epoch':epoch}
            for split,examples in [('train',train),('val',val)]:
                net.train(split=='train')
                totals=torch.zeros((3,4),device='cuda',dtype=torch.float64)
                for i in range(0,len(examples),batch_size):
                    if net.training:
                        s=(epoch-1)*steps+i//batch_size
                        lr=2.5e-4*min(1.,(s+1)/30)*(.55+.45*math.cos(math.pi*s/(steps*epochs)))
                        opt.param_groups[0]['lr']=lr
                        opt.zero_grad(set_to_none=True)
                    with torch.set_grad_enabled(net.training),torch.autocast('cuda',dtype=BF):
                        loss,stats=loss_batch(net,frozen,data,examples[i:i+batch_size])
                    if net.training:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                        opt.step()
                    totals+=stats
                    if epoch==1 and i==0:print(split,'first batch',loss.item(),time.perf_counter()-start,flush=True)
                log[split]=summary(totals)
            metric=log['val']['loss']
            assert math.isfinite(metric)
            patience=0 if metric<best-.005 else patience+1
            if metric<best:
                best=metric
                meta['best_epoch']=epoch
                export(net,weights)
            log.update(seconds=time.perf_counter()-start,lr=lr,peak_bytes=torch.cuda.max_memory_allocated())
            print(json.dumps(log),file=curve,flush=True)
            print(epoch,'train %.4f val %.4f k1 %.3f time %.1f'%(log['train']['loss'],metric,log['val']['k1']['accuracy'],log['seconds']),flush=True)
            if patience>=limit:break
    meta.update(seconds=log['seconds'],epochs=epoch,plateau=patience>=limit,model_sha=sha(weights),torch=torch.__version__,
                peak_bytes=log['peak_bytes'],best_loss=best)
    (HERE/f'training{suffix}.json').write_text(json.dumps(meta,indent=2),'utf8')
    print(meta)
if __name__=='__main__':main()
