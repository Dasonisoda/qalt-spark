"""Build the 5090v24 Windows split checkpoint from the verified local IQ1_M and stripes."""
import os,struct,hashlib,json,shutil,sys,pathlib,datetime,uuid
from pathlib import Path
HOME=Path(__file__).resolve().parent
NAME='DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M'
def hashfile(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def directory(path):
    with path.open('rb') as f:
        def read(spec):
            return struct.unpack('<'+spec,f.read(struct.calcsize('<'+spec)))
        def string():
            n,=read('Q')
            if not 0<n<512:raise ValueError('bad key')
            return f.read(n).decode()
        magic,ver,num,meta=read('4sIQQ')
        if (magic,ver,meta)!=(b'GGUF',3,3):raise ValueError('not a supported split')
        for _ in range(meta):
            string()
            read({2:'H',5:'i'}[read('I')[0]])
        entries=[]
        for _ in range(num):
            key=string()
            rank,=read('I')
            if not 1<=rank<=4:raise ValueError(key)
            dims=read('Q'*rank)
            kind,off=read('IQ')
            entries.append((off,key,dims,kind))
        start=(f.tell()+31)&-32
    entries.sort()
    for (offset,key,dims,kind),end in zip(entries,[e[0] for e in entries[1:]]+[path.stat().st_size-start]):
        if end<=offset:raise ValueError('bad span '+key)
        yield key,kind,dims,path,start+offset,end-offset
def order(e):
    k=e[0].split('.')
    if k[0]!='blk':return (-1 if k[0]!='token_embd' else 41,e[0])
    return (int(k[1]),'.'.join(k[2:]))
def write_core(entries,dest,model):
    data=dest/(model+'.5090v24')
    offset=256*1024
    header=bytearray(struct.pack('<8sIIII',b'5090V24\0',1,len(entries),40,384))
    with data.open('xb') as out:
        for key,kind,dims,p,old,size in entries:
            remote='_exps.' in key
            name=key.encode()
            header+=struct.pack('<Q',len(name))+name+struct.pack('<IIIIQQ',kind,len(dims),int(remote),0,0 if remote else offset,size)
            header+=struct.pack('<'+'Q'*len(dims),*dims)
            if remote:continue
            with p.open('rb') as inp:
                inp.seek(old);out.seek(offset)
                remaining=size
                while remaining:
                    chunk=inp.read(min(remaining,16<<20))
                    if not chunk:raise EOFError(key)
                    out.write(chunk)
                    remaining-=len(chunk)
            offset=(offset+size+4095)&-4096
        if len(header)>256*1024:raise ValueError('directory overflow')
        out.seek(0);out.write(header)
    print('packed',len(entries)-120,'resident tensors,',data.stat().st_size,'bytes',flush=True)
    return data,header
def pack(src,dest):
    verified=src/'weights/verified.json'
    stamp=json.loads((src/'twin/stripe.json').read_bytes())
    if hashfile(verified)!=stamp['source']:raise ValueError('stripe source mismatch')
    original=json.loads(verified.read_bytes())
    weights=[];eg=None
    for _,name,size,digest in original:
        f=src/'weights'/name
        if 'Engram-IQ4_NL' in name:eg=(f,digest)
        elif 'GSQ-RCO-IQ1_M-0000' in name and name.endswith('of-00006.gguf') and '00001-of' not in name:weights.append(f)
        else:continue
        if f.stat().st_size!=size or f.stat().st_mtime_ns>verified.stat().st_mtime_ns:raise ValueError('weights changed')
    if len(weights)!=4 or not eg:raise ValueError('expected four dense splits and Engram')
    entries=sorted([e for p in weights for e in directory(p)],key=order)
    if sum('_exps.' in e[0] for e in entries)!=120:raise ValueError('expected 40 sets of routed experts')
    data,header=write_core(entries,dest,NAME)
    files=[(Path(os.environ['LOCALAPPDATA'])/'Twin1017/iq1m-v1.a',Path(os.environ['LOCALAPPDATA'])/'5090v24'/(NAME+'.experts-a.5090v24')),
           (src/'twin/iq1m-v1.b',dest/(NAME+'.experts-b.5090v24'))]
    external={}
    def link(key,source,target,digest):
        target.parent.mkdir(exist_ok=True,parents=True)
        if not target.exists():os.link(source,target)
        elif not source.samefile(target):raise FileExistsError(target)
        info=target.stat()
        external[key]=dict(name=str(target) if target.parent!=dest else target.name,
                           size=info.st_size,mtime_ns=info.st_mtime_ns,sha256=digest)
    for i,(p,new) in enumerate(files):
        entry=stamp['files'][i]
        if (p.stat().st_size,p.stat().st_mtime_ns)!=(entry['size'],entry['time']):raise ValueError('stripe changed')
        link('stripe'+str(i),p,new,entry['sha256'])
    link('engram',eg[0],dest/eg[0].name,eg[1])
    shutil.copytree(src/'pack/tokenizer',dest/'tokenizer')
    shutil.copy2(src/'pack/engram.bin',dest/'engram.bin')
    local={str(p.relative_to(dest)):hashfile(p) for p in [data,dest/'engram.bin',*(dest/'tokenizer').glob('*')] if p.is_file()}
    cfg=dict(model=NAME,extension='.5090v24',format=1,architecture='DeepSeek-V4.1-Flash-1017',original=[p.name for p in weights],
             quantization='GSQ-RCO-IQ1_M',experts=15360,top_k=6,context=512,header_sha256=hashlib.sha256(header).hexdigest(),
             header_bytes=len(header),core_bytes=data.stat().st_size,core_mtime=data.stat().st_mtime_ns,sha256=local,external=external)
    (dest/'model.json').write_text(json.dumps(cfg,indent=2)+'\n','utf8')
if __name__=='__main__':
    dst=HOME/'models'/NAME
    if dst.exists():raise SystemExit('Existing checkpoint preserved. Select a new version before rebuilding.')
    if len(sys.argv)!=2:raise SystemExit('Usage: python rebuild.py SOURCE_DIRECTORY')
    src=Path(sys.argv[1]).resolve(strict=True)
    temp=dst.with_name(NAME+'.building-'+uuid.uuid4().hex[:8])
    temp.mkdir()
    pack(src,temp)
    from attach_mtp import attach
    attach(src,temp)
    temp.rename(dst)
    print(dst)
