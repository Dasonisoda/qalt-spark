"""Independent first-token block 0 and block 1 PLE against exported CUDA state."""
import ctypes as c
import re
import sys
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root/'src'))
import qalt_config
import qalt_index

cfg = next(v for v in qalt_config.load()['models'].values() if v['arch']=='qwen_moe')
idx, md = qalt_index.load(cfg)
entries = {t.name.decode():t for t in idx.tensors[:idx.count]}
paths = qalt_index.shards(cfg)
codebook = np.array([int(x,16) for x in re.findall('0x[0-9a-f]+',(root/'src/iq3s.cuh').read_text())],
                    dtype='<u4').view('u1').reshape(-1,4)
grid = (root/'src/iq_tables.cuh').read_text().split('iq2xs_grid[] = {')[1].split('};')[0]
iq2 = np.array([int(x,16) for x in re.findall('0x[0-9a-f]+', grid)], dtype='<u8').view('u1').reshape(-1,8)
nl = np.array([-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113],np.float32)


def read(name, row=None):
    t = entries[name]
    stride = t.size//(t.dims[2] or max(t.dims[1],1))
    with paths[t.file].open('rb') as f:
        f.seek(t.offset+(row or 0)*stride)
        data = f.read(t.size if row is None else stride)
    x = np.frombuffer(data,'u1')
    if t.kind == 30:
        out = (x.view('<u2').astype('<u4')<<16).view('<f4')
    elif t.kind in (0,1):
        out = x.view('<f4' if not t.kind else '<f2').astype('f4')
    else:
        x = x.reshape(-1,qalt_index.BLOCK[t.kind][1])
        d = x[:,:2].copy().view('<f2').astype('f4')
        if t.kind == 8:
            out = d*x[:,2:].view('i1')
        elif t.kind == 17:
            codes = x[:,2:66].copy().view('<u2')
            mag = iq2[codes&511]
            signs = np.unpackbits((codes>>9).astype('u1'),axis=1,bitorder='little').reshape(-1,32,8)
            signs[:,:,7] = signs.sum(axis=2)%2
            scale = np.stack((x[:,66:]&15,x[:,66:]>>4),axis=2).reshape(-1,16)
            out = (mag*(1.-2.*signs)).reshape(-1,256)*d*(scale+.5).repeat(16,axis=1)/4
        elif t.kind == 21:
            hi = np.unpackbits(x[:,66:74],bitorder='little',axis=1)
            vals = codebook[x[:,2:66]+256*hi.astype('i4')].reshape(-1,256)
            signs = np.unpackbits(x[:,74:106],bitorder='little',axis=1)
            scales = np.stack((x[:,106:]&15,x[:,106:]>>4),axis=2).reshape(-1,8)
            out = vals*(1.-2.*signs)*d*(2*scales+1).repeat(32,axis=1)
        else:
            assert t.kind in (20,23)
            if t.kind == 23:
                high = x[:,2:4].copy().view('<u2')
                scales = np.stack((x[:,4:8]&15,x[:,4:8]>>4),axis=2).reshape(-1,8)
                d = (d*(scales+16*((high >> np.arange(0,16,2))&3)-32)).reshape(-1,1)
            q = x[:,8 if t.kind==23 else 2:].reshape(-1,16)
            out = nl[np.concatenate([q&15,q>>4],axis=1)]*d
    return out.reshape(-1,t.dims[0]).squeeze()


def sigmoid(x):
    return 1/(1+np.exp(-x))


def norm(x, name):
    x = x.reshape(4,-1)
    return (x/np.sqrt(np.mean(x*x,axis=1,keepdims=True)+1e-6)).flatten()*read(name+'.weight')


def reference(token):
    r = np.tile(read('token_embd.weight',token),4)
    a = norm(r,'blk.0.hc_attn_norm')
    h = read('blk.0.hc_attn_down.weight')@a/4
    x = (a*sigmoid(read('blk.0.hc_attn_up.weight')@(h*sigmoid(h)))).reshape(4,-1).mean(0)
    qkv = read('blk.0.attn_qkv.weight')@x
    t = qkv*read('blk.0.ssm_conv1d.weight')[:,3]
    t = (t*sigmoid(t)).reshape(-1,128)
    k = t[16:32]
    k = k/np.sqrt((k*k).sum(1,keepdims=True)+1e-6)
    beta = sigmoid(read('blk.0.ssm_beta.weight')@x)
    memory = beta[:,None,None]*t[32:,:,None]*np.tile(k,(3,1))[:,None,:]
    q = t[:16]/np.sqrt((t[:16]**2).sum(1,keepdims=True)+1e-6)
    z = np.einsum('hij,hj->hi',memory,np.tile(q,(3,1)))/np.sqrt(128.)
    z = read('blk.0.ssm_norm.weight')*z/np.sqrt(np.mean(z*z,axis=1,keepdims=True)+1e-6)
    y = read('blk.0.ssm_out.weight')@(z.flatten()*sigmoid(read('blk.0.attn_gate.weight')@x))
    r += np.outer(2*sigmoid(read('blk.0.hc_attn_inject.weight')@a/4),y).flatten()
    a = norm(r,'blk.0.hc_ffn_norm')
    h = read('blk.0.hc_ffn_down.weight')@a/4
    x = (a*sigmoid(read('blk.0.hc_ffn_up.weight')@(h*sigmoid(h)))).reshape(4,-1).mean(0)

    def expert(i=None):
        def matrix(op):
            return read('blk.0.ffn_'+op+('_shexp.weight' if i is None else '_exps.weight'),i)
        gate = matrix('gate')@x
        return matrix('down')@(gate*sigmoid(gate)*(matrix('up')@x))

    logits = read('blk.0.ffn_gate_inp.weight')@x
    top = logits.argsort()[-10:]
    probs = np.exp(logits[top]-logits.max())
    y = sigmoid(read('blk.0.ffn_gate_inp_shexp.weight')@x)*expert()
    for i,weight in zip(top,probs/probs.sum()):
        y += weight*expert(int(i))
    r += np.outer(2*sigmoid(read('blk.0.hc_ffn_inject.weight')@a/4),y).flatten()

    rows = []
    code = token*idx.multipliers[0]
    for n in [1,2]:
        code ^= idx.pad*idx.multipliers[n]
        for j in range((n-1)*8,n*8):
            rows.append(read('per_layer_token_embd.weight',idx.offsets[j]+code%idx.moduli[j]))
    emb = np.concatenate(rows)
    key = norm(read('blk.1.ple_key.weight')@emb,'blk.1.ple_norm_key')
    gate = (key*norm(r,'blk.1.ple_norm_query')).reshape(4,-1).sum(1)/np.sqrt(2560.)
    gate = sigmoid(np.sign(gate)*np.sqrt(np.maximum(abs(gate),1e-6)))
    value = np.outer(gate,read('blk.1.ple_value.weight')@emb).flatten()
    return qkv,memory.flatten(),norm(value,'blk.1.ple_norm_conv')


token = 248045
expected = reference(token)
dll = c.CDLL(str(root/'bin/v5090_core.dll'))
dll.qalt_open.restype = c.c_void_p
dll.twin_error.restype = c.c_char_p
r = c.c_void_p(dll.qalt_open(b'qwen_moe',b'fixture',b'IQ3_XXS',None,None,c.byref(idx),16,64,1200))
assert r.value, dll.twin_error()
try:
    assert dll.qalt_step(r,token,0,None)==-2, dll.twin_error()
    n = dll.qalt_kv_export_size(r)
    buf = c.create_string_buffer(n)
    assert dll.qalt_kv_export(r,buf,c.c_size_t(n))==0, dll.twin_error()
    for tag,start,ref in zip(['QKV','GDN','MoE+PLE'],[20480,30720,36*(48*128**2+30720)+8*10240],expected):
        got = np.frombuffer(buf,'f4',len(ref),28+start*4)
        rel = np.linalg.norm(got-ref)/np.linalg.norm(ref)
        print(tag,'relative L2',rel)
        assert rel < 1e-4
    assert dll.qalt_reset(r)==0 and dll.qalt_kv_import(r,buf,c.c_size_t(n))==0
    assert dll.qalt_finish_turn(r)==1
finally:
    dll.qalt_close(r)
