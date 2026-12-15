"""Create new IQ2_XS shards. Existing model, GGUF inputs and auxiliaries stay read-only."""
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse, hashlib, json, os, shutil, uuid
from rebuild import HOME, NAME, hashfile, directory, order, write_core

MODEL=NAME.replace('IQ1_M','IQ2_XS')
# Local release manifest, revision 65d53bc8be65123e255ff02f3ded958b6dbf54fd.
FILES=[
    (5780704,'0182a2a1f42d319a0dbc6e34aa82a063880c069fe3aafbbea86018f386e64e5f'),
    (39581533600,'5c88039fa640460a9fc3465a6dfcd162a4083dd738d55e5b52e025be14555a08'),
    (39417972640,'0fddebfd05f0a36cfd107ba5dfd2547e64df61adbab39560a5a5f5521ca099a5'),
    (39079187648,'c577a43c6e6e615838a1655a0b162541edeac6f36542f08c4a9593a70dcaf500'),
    (37141423776,'851d8605bf504962054d17ea8a0d9e2e0a228d085d396bd865a4de9f16d90fbd'),
]
STRIDES={16:66,17:74,18:98,22:82}

def layout(sizes,share):
    offsets=[]
    size=0
    for length in sizes:
        offsets.append(size)
        size+=((length+255)&-256)+8192
    size=(size+8191)&-8192
    return offsets,size,(size//4096*share+50)//100*4096

def cuts(size, share):
    ratios=[share,100-share] if isinstance(share,int) else share
    if not 1<=len(ratios)<=4 or sum(ratios)!=100 or any(type(p)!=int or p<=0 for p in ratios):
        raise ValueError('invalid stripe shares')
    edges=[0]
    for i in range(len(ratios)):
        edges.append((size//4096*sum(ratios[:i+1])+50)//100*4096)
    return list(zip(edges,edges[1:]))

def write_layer(tensors,outputs,share,experts=384,digests=None):
    sizes=[entry[-1]//experts for entry in tensors]
    offsets,size,_=layout(sizes,50)
    pieces=cuts(size,share)
    if len(outputs)!=len(pieces):raise ValueError('wrong output count')
    with ExitStack() as files:
        streams=[]
        for entry in tensors:
            f=files.enter_context(entry[3].open('rb'))
            f.seek(entry[4])
            streams.append(f)
        data=memoryview(bytearray(size))
        for _ in range(experts):
            for f,off,n in zip(streams,offsets,sizes):
                if f.readinto(data[off:off+n])!=n:raise EOFError('short expert')
            for i,(start,end) in enumerate(pieces):
                part=data[start:end]
                if digests is not None:digests[i].update(part)
                if outputs[i].write(part)!=len(part):raise IOError('short stripe write')

def pack(folder,share,drives=None):
    if drives is None and not 10<=share<=90:raise ValueError('stripe A percent must be 10..90')
    dest=HOME/'models'/MODEL
    if dest.exists():raise FileExistsError(dest)
    inputs=[folder/f'{MODEL}-{i:05}-of-00006.gguf' for i in range(1,6)]
    for p,(size,_) in zip(inputs,FILES):
        if not p.is_file() or p.stat().st_size!=size:raise SystemExit(f'Incomplete download: {p.name}')
    for p,(_,digest) in zip(inputs,FILES):
        if hashfile(p)!=digest:raise ValueError(f'SHA mismatch: {p.name}')
        print('verified',p.name,flush=True)
    entries=sorted([e for p in inputs[1:] for e in directory(p)],key=order)
    by_name={e[0]:e for e in entries}
    if len(entries)!=1042 or len(by_name)!=1042:raise ValueError('unexpected model directory')
    layers=[]
    for l in range(40):
        group=[by_name[f'blk.{l}.ffn_{k}_exps.weight'] for k in ('gate','up','down')]
        if group[0][1]!=group[1][1]:raise ValueError('mixed gate/up')
        for i,(key,q,dims,_,_,length) in enumerate(group):
            shape=(2304,5120,384) if i==2 else (5120,2304,384)
            if dims!=shape or length!=5120*2304*384//256*STRIDES[q]:raise ValueError(key)
        layers.append(group)
    aux=HOME/'models'/NAME
    base=json.loads((aux/'model.json').read_bytes())
    uid=uuid.uuid4().hex
    tmp=dest.with_name(MODEL+'.building-'+uid)
    if drives is None:
        paths=[Path(os.environ['LOCALAPPDATA'])/'5090v24'/(MODEL+'-'+uid+'.experts-a.5090v24'),
               tmp/(MODEL+'.experts-b.5090v24')]
    else:
        paths=[(tmp if drive==dest.drive.upper() else Path(drive+'/')/'QALT'/uid)/
               f'{MODEL}.experts-{i}.5090v24' for i,drive in enumerate(drives)]
    expected=[0]*len(paths)
    for group in layers:
        _,size,_=layout([t[-1]//384 for t in group],50)
        for i,(start,end) in enumerate(cuts(size,share)):
            expected[i]+=384*(end-start)
    # Include the unstriped core and tokenizer in the destination budget.
    required={dest.drive:sum(e[-1] for e in entries if '_exps.' not in e[0])+(16<<20)}
    for path,n in zip(paths,expected):
        required[path.drive]=required.get(path.drive,0)+n
    for drive,n in required.items():
        if shutil.disk_usage(drive+'/').free<n:raise OSError(f'{drive} needs {n} bytes')
    tmp.mkdir()
    data,header=write_core(entries,tmp,MODEL)
    digests=[hashlib.sha256() for _ in paths]
    with ExitStack() as files:
        outputs=[]
        for path in paths:
            path.parent.mkdir(parents=True,exist_ok=True)
            outputs.append(files.enter_context(path.open('xb')))
        for i,group in enumerate(layers):
            write_layer(group,outputs,share,digests=digests)
            print('packed layer',i,flush=True)
    external={'engram':base['external']['engram']}
    with ThreadPoolExecutor(max_workers=len(paths)) as executor:
        actual=list(executor.map(hashfile,paths))
    for i,path in enumerate(paths):
        st=path.stat()
        if st.st_size!=expected[i] or actual[i]!=digests[i].hexdigest():
            raise IOError(f'stripe {i} failed readback')
        external[f'stripe{i}']=dict(name=path.name if path.parent==tmp else str(path),size=st.st_size,
                                    mtime_ns=st.st_mtime_ns,sha256=actual[i])
    print('verified',len(layers)*384,'experts, stripe bytes',expected,flush=True)
    shutil.copytree(aux/'tokenizer',tmp/'tokenizer')
    hashes={data.name:hashfile(data)}
    for name,digest in base['sha256'].items():
        if name.endswith('.5090v24'):continue
        f=aux/name if name=='engram.bin' else tmp/name
        if hashfile(f)!=digest:raise ValueError(name)
        hashes[name]=digest
    cfg=dict(base,model=MODEL,original=[p.name for p in inputs],quantization='GSQ-RCO-IQ2_XS',
             stripe_a_percent=share if drives is None else share[0],header_bytes=len(header),header_sha256=hashlib.sha256(header).hexdigest(),
             core_bytes=data.stat().st_size,core_mtime=data.stat().st_mtime_ns,external=external,sha256=hashes)
    if drives is not None:cfg['stripe_percentages']=share
    (tmp/'model.json').write_text(json.dumps(cfg,indent=2)+'\n','utf8')
    tmp.rename(dest)
    print(dest)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,default=HOME/'downloads/IQ2_XS')
    parser.add_argument('--stripe-a-percent',type=int,default=60)
    args=parser.parse_args()
    pack(args.source,args.stripe_a_percent)
