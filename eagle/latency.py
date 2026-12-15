"""One recurrent CUDA graph replay = one draft step. No target inference."""
import time, json
import torch, numpy as np
from model import Frozen, restore, F, BF, H, A, D, V
from extract import HERE, row, sha

@torch.inference_mode()
def measure(f,model,short,pos=255,rows=None):
    # Use an unrelated sequence as a fixed verified prefix. Each measured
    # invocation overwrites the current KV slot and feeds its own winner back.
    if rows is None:
        data=np.fromfile(HERE/'train_hidden.bin',row)
        rows=data[data['seq']==np.argmax(np.bincount(data['seq']))]
    assert len(rows)>pos+1
    cache=torch.empty((2,1,H,1024,A),device='cuda',dtype=BF)
    K,Val=cache.unbind()
    initial=torch.tensor(rows['h'][:pos+1].copy(),device='cuda',dtype=torch.float32)[None]
    idx=torch.from_numpy(rows['target' if model.multi else 'next'][:pos+1].astype(np.int64))
    em=f.emb.view(V,3520)[idx].contiguous().cuda()
    buf=torch.empty(pos+1,D,device='cuda',dtype=BF)
    from model import cuda_ok,stream
    cuda_ok(f.lib.expandQ5(em.data_ptr(),buf.data_ptr(),pos+1,None,stream()))
    _,_,kp,vp=model.prepare(initial,buf[None],slice(0,pos+1))
    K[:,:,:pos].copy_(kp[:,:,:pos])
    Val[:,:,:pos].copy_(vp[:,:,:pos])
    h=initial[:,-1:].clone()
    token=idx[-1:].to('cuda',torch.int32)
    prob=torch.empty(1,device='cuda')
    def step():
        e=f.lookup(token)
        x,q,k,v=model.prepare(h,e,slice(pos,pos+1))
        K[:,:,pos:pos+1].copy_(k)
        Val[:,:,pos:pos+1].copy_(v)
        att=F.scaled_dot_product_attention(q,K[:,:,:pos+1],Val[:,:,:pos+1])
        # Charge the verified three-tap projection every time for v2.
        # Later production steps could omit the two early taps.
        h[...,-D:].copy_(model.finish(h,x,att))
        logits=f.logits(h[...,-D:].contiguous(),short)
        value,winner=logits.max(1)
        token.copy_(winner if short is None else short[winner])
        prob.copy_((value-logits.logsumexp(1)).exp())
    stream_graph=torch.cuda.Stream()
    stream_graph.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream_graph):
        step()
        reference=(h.clone(),token.clone(),prob.clone())
        for _ in range(15):step()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream_graph):
            step()
        h.copy_(initial[:,-1:])
        token.copy_(idx[-1:])
        graph.replay()
        for a,b in zip((h,token,prob),reference):
            torch.testing.assert_close(a,b,rtol=0,atol=0)
        for _ in range(80):graph.replay()
        torch.cuda.synchronize()
        events=[torch.cuda.Event(enable_timing=True) for _ in range(51)]
        for e in events:e.record()
        torch.cuda.synchronize()
        start=time.perf_counter()
        events[0].record()
        for end in events[1:]:
            for _ in range(20):graph.replay()
            end.record()
        torch.cuda.synchronize()
        wall=time.perf_counter()-start
        groups=[x.elapsed_time(y)/20 for x,y in zip(events,events[1:])]
        assert h.isfinite().all() and 0<=token.item()<V and 0<prob.item()<=1.00001
    return dict(mean_ms=float(np.mean(groups)),median_ms=float(np.median(groups)),p95_ms=float(np.percentile(groups,95)),
                wall_ms=wall,groups_ms=groups,steps=1000,kv_length=pos+1,cache_bytes=cache.nbytes,
                weights_bytes=sum(p.nbytes for p in model.parameters()),shortlist_bytes=0 if short is None else short.nbytes)
def main():
    path=HERE/'eagle_v1.bin'
    assert sha(path)==json.loads((HERE/'training.json').read_bytes())['model_sha']
    f=Frozen()
    model=restore(path,f)
    short=torch.from_numpy(np.fromfile(HERE/'shortlist.i32','<i4')).cuda()
    assert short.numel()==32768 and 0<=short.min() and short.max()<V
    report={}
    for name,ids in [('full',None),('short',short)]:
        report[name]=measure(f,model,ids)
        print(name,{k:v for k,v in report[name].items() if k!='groups_ms'},flush=True)
    (HERE/'latency.json').write_text(json.dumps(report,indent=2),'utf8')
if __name__=='__main__':main()
