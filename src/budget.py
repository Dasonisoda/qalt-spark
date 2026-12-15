"""Estimate expert-only SSD traffic by replaying scalar 1017 routes, not a Q2 speed test.

Linux / DGX Spark (GB10) notes: unified memory means GPU and CPU share one
128 GiB pool. Prefer :func:`unified_budget` (80-85% of available unified
memory as ``gpu_mib`` with ``ram_mib=0``) over a split RAM/VRAM budget.
"""
import os
import sys
import subprocess
import shutil
from pathlib import Path
import json,re,csv,argparse
ROOT=Path(__file__).resolve().parents[1]
IS_WINDOWS = sys.platform == "win32" or os.name == "nt"
BLOCK={'IQ1_S':50,'IQ1_M':56,'IQ2_XXS':66,'IQ2_XS':74,'IQ2_S':82,'IQ3_XXS':98,'Q2_K':84}


def meminfo():
    """Return dict of /proc/meminfo values in bytes (Linux) or {} elsewhere."""
    info = {}
    if IS_WINDOWS:
        return info
    try:
        with open("/proc/meminfo", encoding="utf8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2 and parts[0].endswith(":"):
                    try:
                        info[parts[0][:-1]] = int(parts[1]) * 1024
                    except ValueError:
                        continue
    except OSError:
        pass
    return info


def host_bytes():
    """Total physical/unified bytes. Windows uses GlobalMemoryStatusEx via ctypes."""
    if not IS_WINDOWS:
        mi = meminfo()
        if mi.get("MemTotal"):
            return mi["MemTotal"]
        try:
            return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except (AttributeError, ValueError, OSError):
            return 0
    import ctypes as c
    status = (c.c_ulonglong * 8)(64)
    if not c.windll.kernel32.GlobalMemoryStatusEx(c.byref(status)):
        raise OSError("GlobalMemoryStatusEx failed")
    return status[1]


def available_bytes():
    """Available bytes from /proc/meminfo (Linux) or GlobalMemoryStatusEx (Windows)."""
    if not IS_WINDOWS:
        mi = meminfo()
        if mi.get("MemAvailable"):
            return mi["MemAvailable"]
        return host_bytes()
    import ctypes as c
    status = (c.c_ulonglong * 8)(64)
    if not c.windll.kernel32.GlobalMemoryStatusEx(c.byref(status)):
        raise OSError("GlobalMemoryStatusEx failed")
    return status[3]


def gpu_name(index=0):
    """Return GPU `index` name via nvidia-smi, or '' if unavailable."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", str(index), "--query-gpu=name",
             "--format=csv,noheader,nounits"],
            timeout=5, stderr=subprocess.DEVNULL, text=True)
        return out.strip().splitlines()[0].strip() if out.strip() else ""
    except (OSError, subprocess.SubprocessError, IndexError):
        return ""


def is_unified_memory(name=""):
    """Detect GB10 / DGX Spark unified memory on Linux.

    Heuristics: GPU name contains GB10/DGX Spark, ``QALT_UNIFIED_MEM=1`` is
    set, or ``nvidia-smi memory.total`` reports ``[N/A]`` (unified pool).
    """
    name = name or gpu_name() or os.environ.get("QALT_GPU_NAME", "")
    if os.environ.get("QALT_UNIFIED_MEM") == "1":
        return True
    lowered = name.lower()
    if "gb10" in lowered or "dgx spark" in lowered or "spark" in lowered and "nvidia" in lowered:
        return True
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", "0", "--query-gpu=memory.total",
             "--format=csv,noheader,nounits"],
            timeout=5, stderr=subprocess.DEVNULL, text=True)
        if "[n/a]" in out.lower():
            return True
    except (OSError, subprocess.SubprocessError):
        pass
    # Single flat /proc/meminfo pool >= 96 GiB with no discrete VRAM is a
    # strong unified-memory hint when nvidia-smi is absent.
    if not IS_WINDOWS and host_bytes() >= (96 << 30):
        return "gb10" in lowered or "spark" in lowered
    return False


def unified_budget(avail=None, frac=0.82, floor_mib=96*1024, cap_mib=104*1024):
    """Clean 2-tier unified-memory budget for 1x DGX Spark 128 GiB.

    Allocates ``frac`` (~80-85%) of available unified memory directly as
    ``gpu_mib`` with ``ram_mib=0`` (no redundant RAM copy on unified
    memory) and sets ``QALT_UNIFIED_MEM=1`` in the returned env mapping.

    Returns ``(gpu_mib, ram_mib, env)`` where ``gpu_mib`` is clamped to
    [floor_mib, cap_mib] for the ~121 GiB usable pool (≈96-104 GiB).
    """
    if avail is None:
        avail = available_bytes() or host_bytes()
    gpu_mib = int(avail * frac // (1 << 20))
    gpu_mib = max(floor_mib, min(cap_mib, gpu_mib))
    env = dict(QALT_UNIFIED_MEM="1")
    return gpu_mib, 0, env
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
    ap.add_argument('--baseline',type=Path,help='directory containing batch40 and ram40 logs')
    ap.add_argument('--io',action='store_true',help='sample one in 16 positions using read-only direct I/O')
    ap.add_argument('--ram',type=int,default=0)
    ap.add_argument('--cache',type=int,default=16640)
    ap.add_argument('--unified-budget',action='store_true',help='print GB10/DGX Spark unified-memory budget and exit')
    ap.add_argument('--unified-frac',type=float,default=0.82)
    a=ap.parse_args()
    if a.unified_budget:
        total, avail, name = host_bytes(), available_bytes(), gpu_name()
        unified = is_unified_memory(name)
        gpu_mib, ram_mib, env = unified_budget(avail, frac=a.unified_frac)
        print(f"gpu={name or 'unknown'} unified={unified}")
        print(f"host_total_mib={total//(1<<20)} avail_mib={avail//(1<<20)}")
        print(f"gpu_mib={gpu_mib} ram_mib={ram_mib} QALT_UNIFIED_MEM={env['QALT_UNIFIED_MEM']}")
        raise SystemExit(0)
    if a.baseline is None:
        ap.error('--baseline is required without --unified-budget')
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
                probe = ROOT/'bin/ssd.exe' if IS_WINDOWS else ROOT/'bin/ssd'
                subprocess.run([probe,env['TC_STRIPE_0'],env['TC_STRIPE_1'],workload],check=True)
            print(f'{name:9s} {sum(s)*384/1e9:6.2f} GB bank, {sum(s)*6/1e9:.3f} GB active, SSD {b/tokens/1e6:6.1f} MB/tok, {40*b/tokens/1e9:5.2f} GB/s @40, H2D {40*up/tokens/1e9:5.2f} GB/s @40')
