"""Check the public client, exact greedy labels, top-8 ordering and file safety."""
from pathlib import Path
import json, math, os, struct, subprocess, sys, tempfile
root=Path(__file__).resolve().parents[1]
fmt=struct.Struct('<ii5120e'+'if'*8)
with tempfile.TemporaryDirectory() as tmp:
    dump=Path(tmp)/'hidden.bin'
    cmd=[sys.executable,'src/text.py','--quant','IQ2_XS','--smoke','--trace',
         '--logits','--dump-hidden',str(dump)]
    def run():
        return subprocess.run(cmd,cwd=root,env=dict(os.environ,PYTHONUTF8='1'),
                              capture_output=True,encoding='utf8',timeout=180)
    r=run()
    assert r.returncode==0,r.stderr
    folder=Path(r.stderr.splitlines()[0])
    res=json.loads((folder/'result.json').read_bytes())
    data=dump.read_bytes()
    rows=list(fmt.iter_unpack(data))
    assert len(rows)==len(res['ids']) and rows[-1][1]==1
    prev=res['prompt_ids'][-1]
    for row,id in zip(rows,res['ids']):
        assert row[:2]==(prev,id)
        prev=id
        hidden=row[2:5122]
        assert all(map(math.isfinite,hidden)) and any(hidden)
        top=list(zip(row[5122::2],row[5123::2]))
        assert top[0][0]==id and len(set(row[5122::2]))==8
        assert top==sorted(top,key=lambda x:(-x[1],x[0]))
    logits=struct.unpack('<129280f',(folder/'first_logits.f32').read_bytes())
    expected=sorted(enumerate(logits),key=lambda x:(-x[1],x[0]))[:8]
    assert list(zip(rows[0][5122::2],rows[0][5123::2]))==expected
    assert run().returncode==2 and dump.read_bytes()==data
    print(folder,len(rows),'rows, top-8, EOS, finite states and overwrite guard PASS')
