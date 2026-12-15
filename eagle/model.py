"""Single-block recurrent draft, shared frozen IQ2_XS tensors and binary I/O."""
import ctypes as C
import json, struct, math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from extract import HERE, package

D,W,M,V,H,A=5120,2048,5504,129280,16,128
BF=torch.bfloat16
P=C.c_void_p
I=C.c_int
def tensor_index(f):
    assert f.read(8)==b'5090V24\0'
    assert struct.unpack('<4I',f.read(16))==(1,1042,40,384)
    index={}
    for _ in range(1042):
        name=f.read(int.from_bytes(f.read(8),'little')).decode()
        q,r,remote,reserved,offset,size=struct.unpack('<4I2Q',f.read(32))
        shape=struct.unpack('<'+'Q'*r,f.read(8*r))
        if not remote:index[name]=(offset,q,shape,size)
    return index
def cuda_ok(rc):
    if rc:raise RuntimeError(f'head.dll CUDA error {rc}')
def stream():return torch.cuda.current_stream().cuda_stream

class Frozen:
    def __init__(self,training=False):
        from pathlib import Path
        root=Path(package()['TC_MODEL_DIR'])
        self.lib=C.CDLL(str(HERE/'head.dll'))
        self.lib.expandQ5.argtypes=[P,P,I,P,P]
        self.lib.outputQ5.argtypes=[P,P,P,P,I,I,P]
        with (root/(root.name+'.5090v24')).open('rb') as f:
            tensors=tensor_index(f)
            def load(key,q,shape,size):
                off,*info=tensors[key+'.weight']
                assert info==[q,shape,size]
                f.seek(off)
                buf=torch.empty(size,dtype=torch.uint8,pin_memory=True)
                assert f.readinto(buf.numpy())==size
                return buf
            self.norm=load('output_norm',0,(D,),4*D).view(torch.float32).cuda()
            self.emb=load('token_embd',13,(D,V),3520*V)
            self.head=load('output',13,(D,V),3520*V).cuda()
        assert self.norm.abs().min()>1e-6
        if training:
            self.emb=self.unpack(self.emb.cuda())
            self.head=self.unpack(self.head)
    def unpack(self,packed):
        y=torch.empty((V,D),device='cuda',dtype=BF)
        cuda_ok(self.lib.expandQ5(packed.data_ptr(),y.data_ptr(),V,None,stream()))
        return y
    def lookup(self,token):
        # Pinned Q5_K host table, device-side lookup, single draft only.
        assert token.dtype==torch.int32 and token.numel()==1 and token.is_cuda
        y=torch.empty((1,1,D),device='cuda',dtype=BF)
        cuda_ok(self.lib.expandQ5(self.emb.data_ptr(),y.data_ptr(),1,token.data_ptr(),stream()))
        return y
    def logits(self,h,short=None):
        assert h.is_cuda and h.dtype==torch.float32 and h.is_contiguous() and h.size(-1)==D
        n=V if short is None else short.numel()
        if short is not None:assert short.is_contiguous() and short.is_cuda and short.dtype==torch.int32
        out=torch.empty((h.numel()//D,n),device='cuda',dtype=torch.float32)
        cuda_ok(self.lib.outputQ5(self.head.data_ptr(),h.data_ptr(),out.data_ptr(),
                                 None if short is None else short.data_ptr(),n,len(out),stream()))
        return out

def rms(x):
    return F.rms_norm(x.float(),(x.size(-1),),eps=1e-6)

class Draft(nn.Module):
    def __init__(self,norm,multi=False):
        super().__init__()
        self.register_buffer('final',norm,persistent=False)
        self.fc_fuse=nn.Linear(2*D,W,bias=False)
        self.multi=multi
        if multi:
            # Low-rank projection of two normalized residual-stream means.
            # The verified layer-39 state has its own full-rank path.
            self.taps=nn.Sequential(nn.Linear(2*D,512,bias=False),nn.SiLU(),
                                    nn.Linear(512,W,bias=False))
            self.dropout=nn.Dropout(.1)
        self.attn_norm=nn.RMSNorm(W,eps=1e-6)
        self.qkv=nn.Linear(W,W*3,bias=False)
        self.proj=nn.Linear(W,W,bias=False)
        self.ffn_norm=nn.RMSNorm(W,eps=1e-6)
        self.gate_up=nn.Linear(W,2*M,bias=False)
        self.down=nn.Linear(M,W,bias=False)
        self.fc_out=nn.Linear(W,D,bias=False)
        nn.init.normal_(self.fc_out.weight,std=0.003)
        angle=torch.outer(torch.arange(1032,device=norm.device),10000.**(-torch.arange(0,A,2,device=norm.device)/A))
        self.register_buffer('cos',angle.cos().to(BF),persistent=False)
        self.register_buffer('sin',angle.sin().to(BF),persistent=False)
    def prepare(self,h,e,pos):
        b,t,_=h.shape
        x=self.fc_fuse(torch.cat((rms(h[...,-D:]),rms(e)),dim=-1).to(BF))
        if self.multi:
            # A recurrent prediction has only a final hidden state.
            if h.size(-1)==3*D:
                pair=rms(h[...,:2*D].reshape(b,t,2,D)).flatten(2)
                x=x+self.taps(pair.to(BF))
            x=self.dropout(x)
        q,k,v=self.qkv(self.attn_norm(x)).view(b,t,3,H,A).permute(2,0,3,1,4).unbind(0)
        co,si=self.cos[pos],self.sin[pos]
        def rotate(z):
            a,b=z.chunk(2,-1)
            return torch.cat((a*co-b*si,b*co+a*si),dim=-1)
        return x,rotate(q),rotate(k),v
    def finish(self,h,x,att):
        x=x+self.proj(att.transpose(1,2).reshape_as(x))
        gate,up=self.gate_up(self.ffn_norm(x)).chunk(2,-1)
        x=x+self.down(F.silu(gate)*up)
        # The dump is post-norm. Undo learned scale before the residual,
        # then apply the frozen final normalization exactly once.
        z=h[...,-D:].float()/self.final+self.fc_out(self.dropout(x) if self.multi else x).float()
        return F.rms_norm(z,(D,),self.final,eps=1e-20)
    def rollout(self,h,e):
        # T independent starting points in parallel. Only the first branch
        # sees verified prefix K/V. Later K/V are diagonal across branches.
        t=h.size(1)
        idx=torch.arange(t,device=h.device)
        tri=idx[:,None]>=idx[None,:]
        same=idx[:,None]==idx[None,:]
        keys,values=[],[]
        mask=tri
        for i in range(3):
            x,q,k,v=self.prepare(h,e[:,i:i+t],idx+i)
            keys.append(k)
            values.append(v)
            if i:mask=torch.cat((mask,same),dim=1)
            y=F.scaled_dot_product_attention(q,torch.cat(keys,2),torch.cat(values,2),attn_mask=mask)
            h=self.finish(h,x,y)
            yield h

def export(model,path):
    meta={'format':'EAGLE8A','version':1,'dtype':'little-endian BF16','width':W,'ffn':M,'heads':H,
          'input':'post-final-RMSNorm','rope_theta':10000,'tensors':[]}
    if model.multi:
        meta.update(format='EAGLE10',version=2,input='mean37,mean38,post-final-RMSNorm39',tap_rank=512)
    with path.open('wb') as f:
        f.seek(4096)
        for name,p in model.named_parameters():
            meta['tensors'].append(dict(name=name,offset=f.tell(),shape=list(p.shape)))
            p.detach().to(BF).contiguous().view(torch.uint16).cpu().numpy().tofile(f)
        header=json.dumps(meta,separators=(',',':')).encode()
        assert len(header)<4096
        f.seek(0)
        f.write(header.ljust(4096,b' '))
def restore(path,weights):
    with path.open('rb') as f,torch.no_grad():
        meta=json.loads(f.read(4096))
        assert (meta['format'],meta['version']) in [('EAGLE8A',1),('EAGLE10',2)]
        model=Draft(weights.norm,multi=meta['version']==2).to(device='cuda',dtype=BF)
        model.final=weights.norm
        for (name,p),info in zip(model.named_parameters(),meta['tensors'],strict=True):
            assert (name,list(p.shape),f.tell())==(info['name'],info['shape'],info['offset'])
            data=np.fromfile(f,'<u2',p.numel())
            p.copy_(torch.from_numpy(data).view(BF).reshape_as(p))
        assert not f.read(1)
    return model.eval()
