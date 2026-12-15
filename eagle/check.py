"""Numerical checks on independent smoke data only."""
import torch, numpy as np
from model import Frozen, Draft, D, BF, F
from extract import HERE, row
@torch.inference_mode()
def main():
    f=Frozen()
    smoke=np.fromfile(HERE/'smoke.bin',row)
    h=torch.tensor(smoke['h'].copy(),device='cuda',dtype=torch.float32)
    logits=f.logits(h)
    val,ids=logits.topk(8)
    ref=torch.tensor(smoke['top']['score'].copy(),device='cuda')
    print('FP16 dump reprojection top1',np.mean(ids[:,0].cpu().numpy()==smoke['target']),
          'max abs top8 error',float((val-ref).abs().max()))
    assert np.array_equal(ids[:,0].cpu().numpy(),smoke['target'])
    assert (val-ref).abs().max()<.05
    s=torch.arange(0,129280,4,device='cuda',dtype=torch.int32)
    torch.testing.assert_close(f.logits(h,s),logits[:,::4],atol=0,rtol=0)
    token=torch.tensor([53],device='cuda',dtype=torch.int32)
    emb=f.lookup(token)
    assert emb.isfinite().all() and emb.abs().max()>0
    # Compare diagonal masked unroll to independent branch-by-branch attention.
    torch.manual_seed(8)
    net=Draft(f.norm).to('cuda',BF)
    net.final=f.norm
    e=torch.randn(1,10,D,device='cuda',dtype=BF)
    start=h[None,:8]
    ys=list(net.rollout(start,e))
    for j in (0,3,7):
        x=start[:,:j+1]
        for k in range(3):
            b,q,key,v=net.prepare(x,e[:,k:k+j+1] if not k else e[:,j+k:j+k+1],
                                  slice(0,j+1) if not k else slice(j+k,j+k+1))
            if k:key,v=torch.cat((pk,key),2),torch.cat((pv,v),2)
            pk,pv=key,v
            y=F.scaled_dot_product_attention(q[:,:,-1:],key,v)
            x=net.finish(x[:,-1:],b[:,-1:],y)
            rel=(x-ys[k][:,j:j+1]).norm()/x.norm()
            assert rel<.01,rel
    print('packed head, host lookup, diagonal causal branches PASS')
if __name__=='__main__':main()
