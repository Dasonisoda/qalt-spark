"""Attach the exact native 1017 DSpark checkpoint without copying or modifying its bytes."""
from rebuild import NAME,HOME,hashfile
import os,json
def attach(src,dest):
    name='dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf'
    f=src/'weights'/name
    digest='6ba6ac1b331c540691a209e7fc97dec2a24e295acb1e755c84c7d24a4373927a'
    if f.stat().st_size!=7976914240 or hashfile(f)!=digest:raise ValueError('wrong DSpark checkpoint')
    out=dest/name
    if not out.exists():os.link(f,out)
    if not f.samefile(out):raise ValueError('foreign DSpark path')
    m=dict(name=name,size=f.stat().st_size,mtime_ns=f.stat().st_mtime_ns,sha256=digest)
    (dest/'dspark.json').write_text(json.dumps(m,indent=2)+'\n','utf8')
if __name__=='__main__':
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='directory containing weights/')
    attach(parser.parse_args().source.resolve(), HOME/'models'/NAME)
