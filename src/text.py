"""Cross-platform text client. Inference runs inside 5090v24.exe and v5090_core.dll on Windows, or libv5090_core.so on Linux."""
import argparse, codecs, datetime, hashlib, json, os, pathlib, subprocess, sys
import regex

HERE=pathlib.Path(__file__).resolve().parent
ROOT=HERE.parent
IS_WINDOWS = sys.platform == "win32" or os.name == "nt"
CORE_LIB_NAME = "v5090_core.dll" if IS_WINDOWS else "libv5090_core.so"
CORE_EXE_NAME = "5090v24.exe" if IS_WINDOWS else "5090v24"


def core_lib():
    return ROOT / "bin" / CORE_LIB_NAME


def core_exe():
    return ROOT / "bin" / CORE_EXE_NAME
if __package__:
    from . import qalt_config, qalt_index
else:
    import qalt_config, qalt_index

LEGACY=qalt_config.load()['legacy_deepseek']
PACK=ROOT/LEGACY['aux_dir']
MODEL=BASE_MODEL=PACK.name
RUNS=ROOT/'runs'
SMOKE="What is the capital of France? Answer in one short sentence."

class BPE:
    def __init__(self,path=None):
        path=path or PACK/'tokenizer'
        self.vocab=json.loads((path/'vocab.json').read_text('utf8'))
        self.names={v:k for k,v in self.vocab.items()}
        self.types=json.loads((path/'token_type.json').read_text('utf8'))
        if len(self.vocab)!=129280 or json.loads((path/'tokenizer.json').read_text('utf8'))['pre'] not in ('deepseek3','joyai-llm'):
            raise ValueError("expected DeepSeek tokenizer")
        self.rank={tuple(s.split(' ')):i for i,s in enumerate((path/'merges.txt').read_text('utf8').splitlines()) if s}
        visible=set(range(33,127))|set(range(161,173))|set(range(174,256))
        hidden=iter(range(256,512))
        self.alphabet=[chr(b if b in visible else next(hidden)) for b in range(256)]
        self.reverse={c:b for b,c in enumerate(self.alphabet)}
        self.pats=[regex.compile(p) for p in (r'\p{N}{1,3}',r'[一-龥぀-ゟ゠-ヿ]+',
            r'[!-\/:-@\[-' + chr(96) + r'{-~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+')]
    def prompt(self,text):
        # Control IDs are inserted by the client only.
        return [0,128803]+self.encode(text)+[128804,128822]
    def encode(self,text):
        pieces=[text]
        for pat in self.pats:
            parts=[]
            for s in pieces:
                start=0
                for m in pat.finditer(s):
                    if start<m.start(): parts.append(s[start:m.start()])
                    parts.append(m.group())
                    start=m.end()
                if start<len(s): parts.append(s[start:])
            pieces=parts
        ids=[]
        for piece in pieces:
            seq=[self.alphabet[b] for b in piece.encode()]
            if len(seq)>256:
                ids.extend(self._long_piece(seq))
                continue
            while len(seq)>1:
                rank,i=min((self.rank.get(pair,10**9),i) for i,pair in enumerate(zip(seq,seq[1:])))
                if rank==10**9:break
                seq[i:i+2]=[seq[i]+seq[i+1]]
            ids.extend(self.vocab[s] for s in seq)
        return ids
    def _long_piece(self,seq):
        # Unbroken runs (e.g. generated data) can span the entire context.
        # Keep the same rank/leftmost tie break without rescanning every pair.
        import heapq
        n=len(seq)
        left=list(range(-1,n-1))
        right=list(range(1,n+1))
        heap=[]
        def offer(i):
            if i>=0 and right[i]<n:
                rank=self.rank.get((seq[i],seq[right[i]]))
                if rank is not None:heapq.heappush(heap,(rank,i))
        for i in range(n):offer(i)
        while heap:
            rank,i=heapq.heappop(heap)
            j=right[i]
            if not seq[i] or j==n or self.rank.get((seq[i],seq[j]))!=rank:continue
            seq[i]+=seq[j]
            seq[j]=''
            right[i]=right[j]
            if right[i]<n:left[right[i]]=i
            offer(left[i])
            offer(i)
        return (self.vocab[s] for s in seq if s)
    def raw(self,id):
        s=self.names[id]
        if self.types[id] in (3,4):return s.encode()
        return bytes(self.reverse[c] for c in s)

def validate(env,full,entry=None):
    paths=qalt_config.deepseek(entry) if entry is not None else None
    pack=paths['pack'] if paths else PACK
    shared=paths['aux'] if paths else ROOT/LEGACY['aux_dir']
    entry=entry or {}
    m=json.loads((pack/'model.json').read_bytes())
    model=m['model'] if 'pack_dir' in entry else pack.name
    if [m[k] for k in ('model','extension','format','experts','top_k','context')]!=[model,'.5090v24',1,15360,6,512]:
        raise ValueError('unexpected model')
    core=ROOT/entry['base_file'] if 'base_file' in entry else pack/(model+'.5090v24')
    def check(path,size,stamp,digest=None):
        st=path.stat()
        if (st.st_size,st.st_mtime_ns)!=(size,stamp):raise ValueError('file changed: '+str(path))
        if digest:
            with path.open('rb') as f:
                h=hashlib.sha256()
                while block:=f.read(8388608):h.update(block)
            if h.hexdigest()!=digest:raise ValueError('checksum mismatch: '+str(path))
    check(core,m['core_bytes'],m['core_mtime'])
    with core.open('rb') as f:
        if hashlib.sha256(f.read(m['header_bytes'])).hexdigest()!=m['header_sha256']:raise ValueError('bad model header')
    for name,digest in m['sha256'].items():
        path=(shared if name=='engram.bin' else pack)/name
        if name==model+'.5090v24':path=core
        if paths and pathlib.Path(name).parts[0]=='tokenizer':
            path=paths['tokenizer']/path.name
        if full or path!=core:
            st=path.stat()
            check(path,st.st_size,st.st_mtime_ns,digest)
    env['TC_MODEL_DIR']=str(core)
    env['TC_AUX_DIR']=str(shared)
    if entry.get('fill_expert_cache') is True:
        env['TC_FILL_CACHE']='1'
    share=m.get('stripe_a_percent',50)
    if 'stripe_percentages' in m:
        ratios=m['stripe_percentages']
    else:
        if type(share)!=int or not 10<=share<=90:raise ValueError('invalid stripe ratio')
        ratios=[share,100-share]
    if (not isinstance(ratios,list) or not 1<=len(ratios)<=4 or
            any(type(p)!=int or p<1 for p in ratios) or sum(ratios)!=100):
        raise ValueError('invalid stripe percentages')
    env['TC_STRIPE_COUNT']=str(len(ratios))
    env['TC_STRIPE_A_PERCENT']=str(ratios[0])
    for i,pct in enumerate(ratios):
        env[f'TC_STRIPE_PCT_{i}']=str(pct)
    if entry.get('stripe_ratio',ratios)!=ratios or len(entry.get('stripes',ratios))!=len(ratios):
        raise ValueError('configured stripes disagree with pack')
    if 'TC_MTP' in env or (full and (shared/'dspark.json').exists()):
        r=json.loads((shared/'dspark.json').read_bytes())
        if (r['size'],r['sha256'])!=(7976914240,'6ba6ac1b331c540691a209e7fc97dec2a24e295acb1e755c84c7d24a4373927a'):
            raise ValueError('DSpark metadata mismatch')
        env['TC_SPARK_PATH']=str(shared/r['name'])
        check(shared/r['name'],r['size'],r['mtime_ns'],r['sha256'] if full else None)
    for i,k in enumerate([f'stripe{i}' for i in range(len(ratios))]+['engram']):
        r=m['external'][k]
        if k=='engram':
            path=ROOT/entry['engram_path'] if 'engram_path' in entry else shared/r['name']
        else:
            path=ROOT/entry['stripes'][i] if 'stripes' in entry else pack/r['name']
        check(path,r['size'],r['mtime_ns'],r.get('sha256') if full else None)
        if k!='engram':
            env['TC_STRIPE_'+str(i)]=str(path)
            continue
        _,tensors,start=qalt_index.directory(path)
        shape,kind,relative,n=tensors['per_layer_token_embd.weight']
        offset=start+relative
        if (kind not in (11,20) or len(shape)!=2 or shape[0]!=256 or offset+n>r['size']
                or any(r.get(key,val)!=val for key,val in dict(offset=offset,kind=kind,rows=shape[1],bytes=n).items())):
            raise ValueError('invalid Engram descriptor')
        env.update(TC_ENGRAM_PATH=str(path),TC_ENGRAM_SIZE=str(r['size']),TC_ENGRAM_KIND=str(kind),
                   TC_ENGRAM_OFFSET=str(offset),TC_ENGRAM_ROWS=str(shape[1]))

def auto_prefill(a,env,longest):
    # Keep short-only sessions on the original memory budget. Native generation
    # decides per turn after prefix matching how many inputs remain.
    if a.auto_layer and longest>=256:
        env.update(TC_LAYER_PREFILL='256',TC_PREFILL='8')

def session(a,env,tok):
    """JSON object from stdin. Run all turns sequentially in one process."""
    if not regex.fullmatch('[A-Za-z0-9_-]+',a.session):raise ValueError('invalid session tag')
    questions=json.load(sys.stdin)
    if not isinstance(questions,dict) or not questions:raise ValueError('expected labeled prompts')
    turns=[]
    for label,prompt in questions.items():
        if not regex.fullmatch('[A-Za-z0-9_-]+',label):
            raise ValueError('invalid turn')
        if isinstance(prompt,list) and prompt and all(type(i) is int and 0<=i<129280 for i in prompt):
            ids=prompt
        elif isinstance(prompt,str) and prompt.strip():ids=tok.prompt(prompt)
        else:raise ValueError('expected text or full prompt token IDs')
        limit=a.tokens if a.tokens is not None else min(960 if a.preset else 320,a.ctx-len(ids))
        if not 1<=limit<=a.ctx-len(ids):raise ValueError('session context overflow')
        path=RUNS/f'run-{a.session}-{label}' if a.trace else None
        if path:path.mkdir(parents=True)
        turns.append((label,ids,limit,path))
    auto_prefill(a,env,max(len(ids) for _,ids,_,_ in turns))
    payload=''.join(f"{limit}\t{path or ''}\t{' '.join(map(str,ids))}\n" for _,ids,limit,path in turns)
    cmd=[str(core_exe()),'--session',str(a.cache)]
    r=subprocess.run(cmd,cwd=ROOT,env=env,input=payload,encoding='utf8',capture_output=True)
    if r.returncode:raise RuntimeError(r.stderr)
    chunks=r.stdout.split('@done\n')
    logs=r.stderr.split('@request ')
    for line in logs[0].splitlines():
        if line.startswith('prewarm_s='):print(line,file=sys.stderr)
    if len(chunks)!=len(turns)+1 or len(logs)!=len(chunks):raise ValueError('missing turn')
    for i,(label,ids,_,path) in enumerate(turns):
        num,metrics=logs[i+1].split('\n',1)
        if int(num)!=i:raise ValueError('out-of-order turn')
        output=list(map(int,chunks[i].splitlines()))
        if not output:raise ValueError('empty turn')
        counters={k:float(v) for k,v in regex.findall(r'\b(prefill_tok_s|ttft_s|tok_s|cached_tokens)=([0-9.]+)',metrics)}
        skipped=int(counters.pop('cached_tokens'))
        if path:
            (path/'result.json').write_text(json.dumps(dict(prompt_ids=ids,ids=output,**({'cached_tokens':skipped} if skipped else {}))),encoding='utf8')
            with (RUNS/f'{a.session}-{label}.log').open('x',encoding='utf8') as stream:
                stream.write(f'{path}\n'+logs[0]+f'resident_index={i}\n'+metrics)
        print(json.dumps(dict(label=label,cached_tokens=skipped,**counters,**({'ids':output} if 'TC_PREFIX' in env else {}),text=b''.join(tok.raw(k) for k in output if k!=1).decode('utf8','replace')),ensure_ascii=False))

# Minimum K, SSD mass, RAM mass, optional cold-read cap.
PRESETS={'exact':None,'balanced':(3,.55,.70,None),'fast':(2,.40,.55,0),
         'qwen4-mtp':(2,.40,.55,0),
         'dflash':(2,.45,.60,None)}

def resolve_preset(a,p):
    if a.preset=='qwen4-mtp' and not a.eagle:
        a.eagle=ROOT/LEGACY['eagle_path']
    if a.eagle:
        if not a.preset:a.preset='fast'
        if (a.preset not in ('fast','balanced','qwen4-mtp') or a.draft is not None or
            a.confidence is not None or a.profile or a.combined or a.spark_two_pass or
            a.spark_dk is not None or a.spark_slots or a.spark_hits or a.confidence_decay is not None):
            p.error('EAGLE requires fast, balanced or qwen4-mtp without DSpark or profiling')
        a.eagle_k=a.eagle_k or 3
        if a.eagle_conf is None:a.eagle_conf=65
        a.draft=a.eagle_k
        a.confidence=a.eagle_conf
    elif a.eagle_k is not None or a.eagle_conf is not None:
        p.error('EAGLE settings need --eagle or --preset qwen4-mtp')
    # Preserve historical defaults on unqualified invocations.
    a.quant=a.quant or ('IQ2_XS' if a.preset else 'IQ1_M')
    if a.preset=='dflash':
        if a.ngram or a.profile or a.draft==0:
            p.error('dflash needs DSpark with positive draft length and no profiling')
        a.draft=a.draft or 4
        a.combined=True
    if a.draft is None:a.draft=0
    if a.confidence is None:a.confidence=55
    if a.ram is None:a.ram=40960 if a.preset else 43008
    if a.page_mib is None:a.page_mib=10240 if a.preset and a.ram else 0
    if not a.preset:return
    if any(v is not None for v in (a.dyn_k,a.dyn_tau,a.dyn_ram_tau,a.dyn_max_miss,a.topk_mode)):
        p.error('use either a preset or manual routing')
    if (a.mmq and not a.eagle) or a.blas_check or a.self_spec:
        p.error('experimental arithmetic and self-speculation require manual routing')
    a.roomy=True
    if a.preset=='exact':
        a.exact_fp32=True
    else:
        if a.quant!='IQ2_XS' or a.exact_fp32:p.error('dynamic presets require IQ2_XS without --exact-fp32')
        a.dyn_k,a.dyn_tau,a.dyn_ram_tau,a.dyn_max_miss=PRESETS[a.preset]
    if a.draft and not (a.eagle or a.ngram or a.profile) and a.spark_dk is None:
        a.spark_dk=1
        a.spark_slots=a.spark_slots or 12
        a.spark_hits=True
        a.combined=True
        if a.confidence_decay is None:a.confidence_decay=3

def routing_args(p):
    p.add_argument('--eagle',type=pathlib.Path,help='EAGLE10 checkpoint and matching shortlist in the same directory')
    p.add_argument('--eagle-k',type=int,choices=range(1,5))
    p.add_argument('--eagle-conf',type=int,choices=range(101),help='minimum EAGLE token confidence in percent')
    p.add_argument('--topk-mode', choices=['exact','dynamic'])
    p.add_argument('--dyn-k',type=int,choices=range(1,7))
    p.add_argument('--dyn-tau',type=float)
    p.add_argument('--dyn-ram-tau',type=float)
    p.add_argument('--dyn-max-miss',type=int,choices=range(7),help='SSD cap per position, mandatory ranks take precedence')
    p.add_argument('--spark-hits',action='store_true',help='include resident DSpark top-3 routes beyond DK')
    p.add_argument('--spark-two-pass',action='store_true',help='extend four confident proposals to seven')
    p.add_argument('--spark-slots',type=int,choices=range(5,17),help='MXFP4 slots per block, at least 5 times DK')
    p.add_argument('--spark-dk',type=int,choices=range(4),help='draft experts per block, 0 tests shared-only')
    p.add_argument('--confidence-decay',type=int,choices=range(101),help='subtract percentage points per draft position')

def routing_env(a,p,env):
    if a.dyn_k is None:
        if a.topk_mode=='dynamic' or any(x is not None for x in (a.dyn_tau,a.dyn_ram_tau,a.dyn_max_miss)):
            p.error('dynamic routing requires --dyn-k')
    else:
        if a.topk_mode=='exact' or a.exact_fp32:p.error('exact mode conflicts with dynamic routing')
        tau=a.dyn_tau or 0.
        ram=a.dyn_ram_tau if a.dyn_ram_tau is not None else tau
        if not 0<=tau<=ram<=1:p.error('require 0 <= SSD tau <= RAM tau <= 1')
        env.update(TC_DYN_K=str(a.dyn_k),TC_DYN_TAU=str(tau),TC_DYN_RAM_TAU=str(ram),
                   TC_DYN_MAX_MISS=str(6 if a.dyn_max_miss is None else a.dyn_max_miss))
    if a.spark_two_pass:
        if a.draft!=4:p.error('two-pass requires --draft 4')
        env['TC_SPARK_TWO']='1'
    if a.spark_dk==0 and (a.spark_slots or a.spark_hits):
        p.error('shared-only draft has no routed cache')
    if a.spark_hits:env['TC_SPARK_HITS']='1'
    if a.spark_slots:
        if a.spark_slots<5*(a.spark_dk or 3):p.error('too few DSpark slots')
        env['TC_SPARK_SLOTS']=str(a.spark_slots)
    if a.spark_dk is not None or a.spark_slots or a.spark_hits or a.spark_two_pass or a.confidence_decay is not None:
        if not a.draft or a.ngram or a.profile:p.error('DSpark options require a positive DSpark draft')
        env.update(TC_SPARK_DK=str(3 if a.spark_dk is None else a.spark_dk), TC_CONF_DECAY=str(a.confidence_decay or 0))

def eagle_env(path,env,p):
    path=path.resolve()
    version=path.stem.removeprefix('eagle_')
    listing=path.with_name('shortlist_'+version+'.i32')
    meta=path.with_name('training_'+version+'.json')
    if not (path.is_file() and path.stat().st_size==176697344 and listing.is_file() and
            listing.stat().st_size==32768*4 and meta.is_file()):
        p.error('expected eagle_vN.bin, shortlist_vN.i32 and training_vN.json in one directory')
    try:
        info=json.loads(meta.read_bytes())
        with path.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
        if (info['model_sha']!=digest or info['shortlist']['sha']!=hashlib.sha256(listing.read_bytes()).hexdigest()
            or info['shortlist']['markers'] or info['shortlist']['prompt_5grams']):
            p.error('EAGLE checkpoint or shortlist integrity mismatch')
    except (ValueError,KeyError,TypeError) as e:p.error(f'invalid EAGLE metadata: {e}')
    env.update(TC_EAGLE=str(path),TC_EAGLE_LIST=str(listing))

def layer_args(p):
    p.add_argument('--layer-prefill',action=argparse.BooleanOptionalAction,
                   help='group prompt experts per layer in chunks of up to 256 tokens')
    tensor_args(p)
    p.add_argument('--prefill-zero-ssd',action='store_true',
                   help='dynamic prefill using only resident routed experts after cache seeding')
    p.add_argument('--prewarm-ram',action='store_true',help='seed both caches from the general training manifest')

def tensor_args(p):
    p.add_argument('--tc-prefill',action=argparse.BooleanOptionalAction,default=False,
                   help='use FP16 Tensor Cores for prompt chunks of up to 2048 tokens')
    p.add_argument('--prefill-ram-cap',type=int,metavar='N',help='add up to N hot RAM experts per layer to VRAM for prefill')
    p.add_argument('--prefill-vram-only',action='store_true',help='restrict prompt routing to GPU residents')

def cublas_dir(parser):
    import shutil
    if __package__:
        from .qalt_config import load
    else:
        from qalt_config import load
    tools=os.environ.get('TOOLCHAIN') or load().get('toolchain')
    cuda=os.environ.get('CUDA_PATH') or (pathlib.Path(tools)/'cuda' if tools else None)
    if IS_WINDOWS:
        if cuda:
            for lib in (pathlib.Path(cuda)/'bin/x64',pathlib.Path(cuda)/'bin'):
                if (lib/'cublas64_13.dll').is_file():return lib
        dll=shutil.which('cublas64_13.dll')
        if dll:return pathlib.Path(dll).parent
        parser.error('CUDA 13 cuBLAS unavailable, set CUDA_PATH or TOOLCHAIN')
    # Linux (DGX Spark): cuBLAS ships with the CUDA toolkit, typically
    # /usr/local/cuda/lib64. Accept any libcublas.so* there or on the linker path.
    candidates=[]
    if cuda:
        candidates.append(pathlib.Path(cuda)/'lib64')
    candidates.extend([pathlib.Path('/usr/local/cuda/lib64'),pathlib.Path('/usr/lib/x86_64-linux-gnu')])
    for lib in candidates:
        try:
            if next(lib.glob('libcublas.so*'),None):return lib
        except OSError:
            continue
    for name in ('libcublas.so.13','libcublas.so.12','libcublas.so'):
        found=shutil.which(name)
        if found:return pathlib.Path(found).parent
    import ctypes.util
    found=ctypes.util.find_library('cublas')
    if found:
        parent=pathlib.Path(found).parent
        if parent.name:return parent
    parser.error('CUDA cuBLAS unavailable, set CUDA_PATH or install the CUDA toolkit')

def tensor_env(a,p,env):
    cap=a.prefill_ram_cap
    if sum((cap is not None,a.prefill_vram_only,a.prefill_zero_ssd))>1:
        p.error('choose a single prefill budget')
    if a.prefill_vram_only:cap=0
    if cap is not None:
        if not 0<=cap<=384 or not a.prewarm_ram or a.layer_prefill is False or int(env.get('TC_DYN_K',6))>=6:
            p.error('RAM cap 0..384 and VRAM-only need dynamic layer prefill and --prewarm-ram')
        env['TC_PREFILL_RAM_CAP']=str(cap)
        env['TC_LAYER_PREFILL']='1'
    if a.tc_prefill:
        if a.layer_prefill is False:p.error('--tc-prefill requires layer prefill')
        lib=cublas_dir(p)
        if IS_WINDOWS:
            env['PATH']=str(lib)+os.pathsep+env.get('PATH',os.environ['PATH'])
        else:
            env['LD_LIBRARY_PATH']=str(lib)+os.pathsep+env.get('LD_LIBRARY_PATH',os.environ.get('LD_LIBRARY_PATH',''))
        env.update(TC_TENSOR_PREFILL='1',TC_LAYER_PREFILL='1',TC_PREFILL='8',TC_PAGE_MIB='0')

def layer_env(a,p,env):
    tensor_env(a,p,env)
    if a.prewarm_ram:
        if not int(env['TC_RAM_MIB']):p.error('--prewarm-ram requires a RAM cache')
        manifest=ROOT/LEGACY['expert_rank']
        if not manifest.is_file():p.error('build models/hot_experts_general.bin with src/hot_experts.py')
        env['TC_PREWARM_RAM']=str(manifest)
    if a.prefill_zero_ssd:
        if a.layer_prefill is False or int(env.get('TC_DYN_K',6))>=6:
            p.error('--prefill-zero-ssd requires dynamic layer prefill')
        env['TC_PREFILL_ZERO_SSD']='1'
    if a.layer_prefill or a.prefill_zero_ssd or 'TC_LAYER_PREFILL' in env:
        if (a.draft or a.mmq or a.profile or a.eagle or getattr(a,'dump_hidden',None)
            or getattr(a,'self_spec',0) or getattr(a,'cpu_worker',False) or getattr(a,'cpu_experts',None)
            or getattr(a,'blas_check',False)):
            p.error('layer prefill requires a native session without drafting, profiling, CPU experts or hidden dumps')
        env.setdefault('TC_LAYER_PREFILL','16')

def main():
    global MODEL,PACK
    ap=argparse.ArgumentParser()
    ap.add_argument('--preset',choices=PRESETS,help='IQ2_XS release policies, exact, balanced and fast are scalar by default')
    ap.add_argument('--quant',choices=('IQ1_M','IQ2_XS'))
    ap.add_argument('question',nargs='?')
    ap.add_argument('--tokens',type=int,help='maximum generated tokens, default up to 320')
    ap.add_argument('--ctx',type=int,default=65536,help='total token capacity, 1..1048576')
    ap.add_argument('--prefix-cache',action=argparse.BooleanOptionalAction,help='reuse full token prefixes between session requests (default on without trace/dump)')
    ap.add_argument('--cache',type=int,default=18432)
    ap.add_argument('--ram',type=int,help='host cache budget in MiB, 0 disables')
    ap.add_argument('--policy',choices=['lru','lfu'],default='lfu')
    ap.add_argument('--trace',action='store_true')
    ap.add_argument('--dump-hidden',type=pathlib.Path,metavar='PATH',
                    help='create a new binary file of committed pre-head FP16 states and top-8 logits')
    ap.add_argument('--profile',action='store_true',help='trace and measure layer times')
    ap.add_argument('--cpu-worker',action='store_true',help='adaptive 285H RAM-hit expert execution')
    ap.add_argument('--verify-model',action='store_true',help='hash all weights and exit')
    ap.add_argument('--draft',type=int,choices=range(6))
    ap.add_argument('--min-match',type=int,choices=range(1,17),default=3)
    ap.add_argument('--prefill',type=int,choices=range(1,9),help='force legacy prefill width 1..8 (default 3)')
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--ngram',action='store_true',help='use prompt lookup instead of DSpark')
    ap.add_argument('--confidence',type=int,help='minimum DSpark confidence percent per candidate')
    ap.add_argument('--graphs',action='store_true')
    ap.add_argument('--cpu-experts',type=int,choices=range(1,4))
    ap.add_argument('--combined',action='store_true',help='extend confident drafts with request-local suffix matches')
    ap.add_argument('--logits',action='store_true',help='save first logits with --trace')
    ap.add_argument('--mmq',action='store_true',help='experimental DP4A diagnostic, failed IQ2_XS logit cosine gate')
    ap.add_argument('--exact-fp32',action='store_true',help='reference FP32 arithmetic (default)')
    ap.add_argument('--roomy',action='store_true',help='reserve at least 576 MiB VRAM')
    ap.add_argument('--admission',action='store_true')
    ap.add_argument('--page-mib',type=int)
    ap.add_argument('--blas-check',action='store_true',help='validate FP32 cuBLAS projections against the exact path')
    ap.add_argument('--session',metavar='TAG',help='sequential labeled JSON requests on stdin')
    ap.add_argument('--self-spec',type=int,choices=range(8),default=0)
    ap.add_argument('--self-spec-layers',type=int,choices=range(1,41),default=40)
    ap.add_argument('--self-threshold',type=float,default=.65)
    ap.add_argument('--no-lookup',action='store_true')
    routing_args(ap)
    layer_args(ap)
    ap.add_argument('--multi-tap',action='store_true',help='dump layers 37/38/39 and top-16 instead of the legacy hidden format')
    a=ap.parse_args()
    resolve_preset(a,ap)
    a.auto_layer=(a.preset in ('exact','balanced','fast') and a.layer_prefill is None and a.prefill is None
                  and not (a.tc_prefill or a.prefill_ram_cap is not None or a.prefill_vram_only or a.prefill_zero_ssd or a.profile or a.draft or a.dump_hidden or a.cpu_worker or a.cpu_experts))
    if a.prefill is None:a.prefill=8 if a.layer_prefill or a.tc_prefill or a.prefill_ram_cap is not None or a.prefill_vram_only or a.prefill_zero_ssd else 3
    if not 1<=a.ctx<=1048576:ap.error('--ctx must be 1..1048576')
    if a.prefix_cache and (not a.session or a.dump_hidden):ap.error('prefix caching requires a session without hidden dumps')
    if not 0<=a.self_threshold<=1:ap.error('invalid self threshold')
    if a.self_spec and (a.draft or a.profile or a.ngram or a.combined):ap.error('self speculation requires draft 0 without profiling')
    if a.session and (a.smoke or a.question or a.profile):ap.error('session expects prompts on stdin without profiling')
    MODEL=BASE_MODEL.replace('IQ1_M',a.quant)
    PACK=(ROOT/LEGACY['aux_dir']).with_name(MODEL)
    if not (PACK/'model.json').is_file():ap.error(f'missing packed {a.quant} checkpoint in {PACK}')
    if not 0<=a.confidence<=100:ap.error('invalid confidence')
    env={k:v for k,v in os.environ.items() if not k.startswith('TC_')}
    routing_env(a,ap,env)
    env['TC_CTX']=str(a.ctx)
    if a.session and (a.prefix_cache or (a.prefix_cache is None and not a.trace and not a.dump_hidden)):
        env['TC_PREFIX']='1' 
    if a.multi_tap:
        if a.dump_hidden is None:ap.error('--multi-tap needs --dump-hidden')
        env['TC_MULTI_TAP']='1'
    if a.dump_hidden is not None:
        if a.verify_model or a.dump_hidden.exists() or not a.dump_hidden.parent.is_dir():
            ap.error('--dump-hidden needs a new file in an existing directory during generation')
        env['TC_DUMP_HIDDEN']=str(a.dump_hidden.absolute())
    if a.mmq and (a.exact_fp32 or a.blas_check or (a.draft and not a.dyn_k) or a.self_spec):
        ap.error('--mmq is an experimental path requiring manual dynamic routing for drafting and no exact/BLAS/self mode')
    if not 0<=a.page_mib<=10240 or a.page_mib and not a.ram:ap.error('invalid pageable cache')
    if a.logits:
        if not a.trace or a.session:ap.error('--logits requires a single --trace request')
        env['TC_LOGITS']='1'
    if a.mmq:env['TC_MMQ']='1'
    if a.roomy:env['TC_ROOMY']='1'
    if a.admission:env['TC_ADMISSION']='1'
    env['TC_PAGE_MIB']=str(a.page_mib)
    if a.self_spec:
        env.update(TC_SELF=str(a.self_spec),TC_SELF_LAYERS=str(a.self_spec_layers),TC_SELF_THRESHOLD=str(a.self_threshold))
        if a.no_lookup:env['TC_NO_LOOKUP']='1'
    if a.eagle:
        eagle_env(a.eagle,env,ap)
        env['TC_CONF']=str(a.confidence)
        if a.ngram:env['TC_COMBINED']='1'
    elif a.draft and not (a.ngram or a.profile):
        env.update(TC_MTP='1',TC_CONF=str(a.confidence))
    if a.combined:
        if 'TC_MTP' not in env:ap.error('--combined requires DSpark and a positive draft')
        env['TC_COMBINED']='1'
    if a.blas_check:
        if a.graphs:ap.error('--blas-check conflicts with --graphs')
        lib=cublas_dir(ap)
        if IS_WINDOWS:
            env['PATH']=str(lib)+os.pathsep+env['PATH']
        else:
            env['LD_LIBRARY_PATH']=str(lib)+os.pathsep+env.get('LD_LIBRARY_PATH',os.environ.get('LD_LIBRARY_PATH',''))
        env['TC_BLAS']='1'
    validate(env,a.verify_model)
    if a.verify_model:
        print(MODEL+'.5090v24 SHA256 OK')
        return
    if a.profile:
        a.draft,a.prefill=0,1

    minimum=11000 if a.draft or a.self_spec or a.prefill>1 else 4096
    if not minimum<=a.cache<=18944:ap.error(f'cache must be {minimum}..18944 MiB')
    if a.ram and not 4096<=a.ram<=45056:ap.error('RAM cache requires 4096-45056 MiB')
    if a.cpu_worker or a.cpu_experts:
        if not a.ram:ap.error('--cpu-worker needs --ram')
        env['TC_CPU_WORKER']=str(a.cpu_experts or 'auto')
    if a.profile:
        a.trace=True
        env['TC_PROFILE']='1'
    env['TC_LFU']=str(int(a.policy=='lfu'))
    if a.graphs:env['TC_GRAPHS']='1'
    env['TC_RAM_MIB']=str(a.ram)
    env.update(TC_DRAFT=str(a.draft),TC_MIN_MATCH=str(a.min_match),TC_PREFILL=str(a.prefill))
    layer_env(a,ap,env)
    tok=BPE()
    if a.session:return session(a,env,tok)
    q=SMOKE if a.smoke else (a.question or input('질문> '))
    if not q.strip():ap.error('질문 길이를 확인해 주세요.')
    ids=tok.prompt(q)
    auto_prefill(a,env,len(ids))
    if a.tokens is None:a.tokens=min(960 if a.preset else 320,a.ctx-len(ids))
    if not 1<=a.tokens<=a.ctx-len(ids):ap.error(f'입력 {len(ids)}토큰, 입력과 출력의 합은 1024 이하여야 합니다.')
    trace=''
    if a.trace:
        folder=RUNS/datetime.datetime.now().strftime('run-%Y%m%d-%H%M%S-%f')
        folder.mkdir(parents=True)
        trace=str(folder)
        print(folder,file=sys.stderr)
    cmd=[str(core_exe()),str(a.tokens),str(a.cache),trace]
    env['TC_STDIN_IDS']='1'
    dec=codecs.getincrementaldecoder('utf8')('replace')
    out=[]
    with subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='ascii') as p:
        try:
            p.stdin.write(' '.join(map(str,ids))+'\n')
            p.stdin.close()
            for line in p.stdout:
                n=int(line)
                out.append(n)
                if n!=1: print(dec.decode(tok.raw(n)),end='',flush=True)
            print(dec.decode(b'',final=True),flush=True)
            if p.wait():raise SystemExit('생성 실패. 위의 엔진 오류를 확인하세요.')
        finally:
            if p.poll() is None:p.terminate()
    if not out:raise SystemExit('empty result')
    if out[-1]!=1:print('출력 토큰 한도에 도달했습니다.',file=sys.stderr)
    if a.trace:(folder/'result.json').write_text(json.dumps({'prompt_ids':ids,'ids':out}),encoding='utf8')
    if a.smoke and (out[-1]!=1 or b'Paris' not in b''.join(map(tok.raw,out))):raise SystemExit('smoke failed')
if __name__=='__main__':main()
