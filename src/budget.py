"""Estimate expert-only SSD traffic by replaying scalar 1017 routes, not a Q2 speed test."""
from pathlib import Path
import json,re,csv,argparse
ROOT=Path(__file__).resolve().parents[1]
BLOCK={'IQ1_S':50,'IQ1_M':56,'IQ2_XXS':66,'IQ2_XS':74,'IQ2_S':82,'IQ3_XXS':98,'Q2_K':84}
def sizes(name):
    table={}
    if name!='Q2_K':
        table=dict(re.findall(r'^blk\.(\d+\.ffn_(?:gate|up|down)_exps\.weight): (\w+)$',
                             (ROOT/'runs'/f'{name}.txt').read_text('utf8'),re.M))
        if len(table)!=120:raise ValueError('expected 120 routed tensor descriptors')
    sizes=[]
    for l in range(40):
        b=[BLOCK[table[f'{l}.ffn_{r}_exps.weight'] if table else name] for r in ('gate','up','down')]
        sizes.append(((sum(b)*5120*2304//256+3*8192+8191)//8192)*8192)
    return sizes
def replay(trace,sizes,prompt,mb=16640,requests=None,ram=0):
    unit=8110080
    limit=(mb*1048576//unit-160)*unit//40//4096*4096
    cache=[[-1]*(limit//size) for size in sizes]
    used=[[0]*len(c) for c in cache]
    warm=[[-1]*(ram*1048576//40//size) for size in sizes]
    age=[[0]*len(c) for c in warm]
    total=uploads=0
    for pos,l,ids in trace:
        c,t=cache[l],used[l]
        missing=[]
        for i in ids:
            if i in c:t[c.index(i)]=pos+1
            else:missing.append(i)
        host,h=warm[l],age[l]
        if pos>=prompt:uploads+=len(missing)*sizes[l]
        hits=[host.index(i) for i in missing if i in host]
        disk=[i for i in missing if i not in host]
        for j in hits:h[j]=pos+1
        for i in missing:
            j=t.index(min(t))
            if host and c[j]>=0:
                k=h.index(min(h))
                if h[k]==pos+1:raise ValueError('RAM cache too small')
                host[k]=c[j];h[k]=pos+1
            c[j]=i;t[j]=pos+1
        for j in hits:host[j]=-1;h[j]=0
        missing=disk
        if pos>=prompt:
            total+=len(missing)*sizes[l]
            if requests is not None and (pos-prompt)%16==0:
                span=sizes[l]//2
                requests.append((span,len(missing),*(sum(sizes[:l])*192+i*span for i in missing)))
    return total,uploads
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--baseline',type=Path,required=True,help='directory containing batch40 and ram40 logs')
    ap.add_argument('--io',action='store_true',help='sample one in 16 positions using read-only direct I/O')
    ap.add_argument('--ram',type=int,default=0)
    ap.add_argument('--cache',type=int,default=16640)
    a=ap.parse_args()
    if a.ram and not 4096<=a.ram<=32768:ap.error('ram')
    if not 4096<=a.cache<=17500:ap.error('cache')
    for case in ['ko','code','math']:
        log=(a.baseline/f'batch40-{case}.log').read_text('utf-8-sig')
        folder=Path(log.splitlines()[0])
        result=json.loads((folder/'result.json').read_bytes())
        prompt=len(result['prompt_ids'])
        tokens=len(result['ids'])-1
        trace=[]
        with (folder/'routes.csv').open() as f:
            for i,row in enumerate(csv.reader(f)):
                pos,_,l,*rest=map(int,row)
                if (pos,l)!=divmod(i,40):raise ValueError('trace discontinuity')
                trace.append((pos,l,rest[:6]))
        if len(trace)!=40*(tokens+prompt):raise ValueError('incomplete trace')
        print(case,'scalar replay, FFN only, fixed IQ1_M routes, MiB cache/ram',a.cache,a.ram)
        for name in ['IQ1_M','IQ2_XXS','IQ2_XS','Q2_K']:
            s=sizes(name)
            requests=[] if a.io else None
            b,up=replay(trace,s,prompt,a.cache,requests,a.ram)
            if name=='IQ1_M' and replay(trace,s,prompt)[0]!=int(re.search(r'ffn_file_bytes=(\d+)',log)[1]):raise ValueError('baseline mismatch')
            if name=='IQ1_M' and case=='code':
                logged=(a.baseline/'ram40-code.log').read_text('utf-8-sig')
                if replay(trace,s,prompt,ram=12288)[0]!=int(re.search(r'ffn_file_bytes=(\d+)',logged)[1]):raise ValueError('warm baseline mismatch')
            if a.io and name!='IQ1_M':
                from text import validate
                import subprocess
                env={}
                validate(env,False)
                workload=ROOT/'runs'/f'io-{name}-{case}.txt'
                with workload.open('w') as f:
                    print(len(requests)//40,file=f)
                    for r in requests:print(*r,file=f)
                subprocess.run([ROOT/'bin/ssd.exe',env['TC_STRIPE_0'],env['TC_STRIPE_1'],workload],check=True)
            print(f'{name:9s} {sum(s)*384/1e9:6.2f} GB bank, {sum(s)*6/1e9:.3f} GB active, SSD {b/tokens/1e6:6.1f} MB/tok, {40*b/tokens/1e9:5.2f} GB/s @40, H2D {40*up/tokens/1e9:5.2f} GB/s @40')
