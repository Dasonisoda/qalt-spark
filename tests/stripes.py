"""Read-only fixtures for asymmetric layout and exact scalar DMA accounting."""
import csv, io, subprocess, sys, tempfile
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from pack_iq2 import STRIDES,layout,write_layer
from src.budget import sizes

def roundtrip():
    with tempfile.TemporaryDirectory() as directory:
        inputs=[]
        for i,q in enumerate((17,17,18)):
            path=Path(directory)/str(i)
            row=STRIDES[q]*5120*2304//256
            with path.open('xb') as f:
                for e in range(3):f.write(bytes([1+3*i+e])*row)
            inputs.append(('',q,(),path,0,row*3))
        for share in (50,60,61,67):
            streams=[io.BytesIO(),io.BytesIO()]
            write_layer(inputs,streams,share,3)
            offsets,n,cut=layout([t[-1]//3 for t in inputs],share)
            assert cut%4096==0 and n%8192==0 and (cut*2==n)==(share==50)
            for stream in streams:stream.seek(0)
            for e in range(3):
                data=streams[0].read(cut)+streams[1].read(n-cut)
                for i,t in enumerate(inputs):
                    size=t[-1]//3
                    assert data[offsets[i]:offsets[i]+size]==bytes([1+3*i+e])*size
            assert not any(f.read() for f in streams)
    print('50/60/61/67% stripe reconstruction PASS')

def scalar(tag):
    span=sizes('IQ1_M')
    for case in ('ko','code','math'):
        path=Path((root/'runs'/f'{tag}-{case}.log').read_text('utf-8-sig').splitlines()[0])
        with (path/'windows.csv').open() as f:
            if any(r['width']!='1' for r in csv.DictReader(f)):raise ValueError('need --prefill 1 or --profile')
        cold=0
        with (path/'routes.csv').open() as f:
            for row in csv.reader(f):
                pos,_,l,*_,hits,ram,disk,dma=map(int,row)
                shared=3*8110080+5120*384*2 if not pos else 0
                misses=(22-hits-(4 if not pos else 0))//3
                if disk!=shared+(misses-ram//3)*span[l] or dma!=shared+misses*span[l]:
                    raise ValueError(f'unexpected transfer at {case} pos={pos} layer={l}, {disk=} {dma=}')
                if misses-ram//3>3:cold+=1
        assert cold>=40
        print(case,'scalar DMA PASS, over-depth layers',cold)

def native(shard):
    from rebuild import directory
    entries={e[0]:e for e in directory(shard)}
    for layer in ((23,) if 'blk.23.ffn_down_exps.weight' in entries else (0,8,9)):
        group=[entries[f'blk.{layer}.ffn_{k}_exps.weight'] for k in ('gate','up','down')]
        six=[(*t[:-1],t[-1]//384*6) for t in group]
        with tempfile.TemporaryDirectory() as tmp_a,tempfile.TemporaryDirectory(dir=root/'scratch_diag') as tmp_b:
            a,b=Path(tmp_a)/'sample.a',Path(tmp_b)/'sample.b'
            with a.open('xb') as left,b.open('xb') as right:
                write_layer(six,(left,right),61,6)
            print('layer',layer,flush=True)
            subprocess.run([root/'bin/numeric.exe','--native',shard,a,b,
                            *(str(t[1]) for t in group),*(str(t[4]) for t in group)],cwd=root,check=True)

if __name__=='__main__':
    roundtrip()
    for tag in sys.argv[1:]:
        if tag in ('--native','--iq3'):
            shard=4 if tag=='--iq3' else 2
            native(next((root/'downloads/IQ2_XS').glob(f'*-{shard:05}-of-00006.gguf')))
        else:scalar(tag)
