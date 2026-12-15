"""Independent exact row-count oracle for scalar decode with grouped prefill."""
import json,re,struct,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'))
from text import PACK,RUNS
def check(tag):
    meta=(PACK/'engram.bin').read_bytes()
    assert struct.unpack_from('<4s6i',meta)==(b'DSE1',129280,2,4,8,256,2)
    remap=struct.unpack_from('<129280i',meta,28)
    offset=28+4*len(remap)
    salts=struct.unpack_from('<8Q',meta,offset)
    primes=struct.unpack_from('<48Q',meta,offset+64)
    bases=struct.unpack_from('<48Q',meta,offset+64+384)
    logs=sorted(RUNS.glob(tag+'-*.log'))
    assert logs
    for log in logs:
        s=log.read_text('utf-8-sig')
        stats=dict(re.findall(r'(\w+)=([\d.]+)',s))
        assert int(stats['draft'])==int(stats['proposed'])==0
        path=Path(s.splitlines()[0])
        r=json.loads((path/'result.json').read_bytes())
        history=[remap[i] for i in r['prompt_ids']+r['ids'][:-1]]
        keys=set()
        for p in range(len(history)):
            for j in range(2):
                h=0
                for k in range(4):
                    h^=(salts[4*j+k]*(history[p-k] if p>=k else 2))&((1<<64)-1)
                    if k:
                        for col in range((k-1)*8,k*8):
                            i=j*24+col
                            keys.add((j,bases[i]+h%primes[i]))
        assert len(keys)==int(stats['engram_reads'])
        assert 48*len(history)-len(keys)==int(stats['engram_hits'])
        print(log.stem,len(keys),'unique rows, zero redundant reads PASS')
if __name__=='__main__':
    if not __debug__ or len(sys.argv)<2:raise SystemExit('python tests/engram.py TAG ... (assertions required)')
    for tag in sys.argv[1:]:check(tag)
