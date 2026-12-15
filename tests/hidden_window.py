"""Exercise committed and rejected candidates across session resets."""
import csv,json,os,struct,subprocess,sys,tempfile,uuid
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'))
from goal40 import QUESTIONS
tag='dump-'+uuid.uuid4().hex[:10]
with tempfile.TemporaryDirectory() as d:
    p=Path(d)/'rows.bin'
    requests={k:QUESTIONS[k] for k in ('code','math')}
    cmd=[sys.executable,'src/text.py','--quant','IQ2_XS','--session',tag,'--trace',
         '--draft','4','--ngram','--min-match','1','--tokens','96','--dump-hidden',str(p)]
    subprocess.run(cmd,env=dict(os.environ,PYTHONUTF8='1'),cwd=root,input=json.dumps(requests).encode(),
                   stdout=subprocess.DEVNULL,timeout=240,check=True)
    records=list(struct.iter_unpack('<ii5120e'+'if'*8,p.read_bytes()))
    i=accepted=rejected=0
    for key in requests:
        folder=root/'runs'/f'run-{tag}-{key}'
        result=json.loads((folder/'result.json').read_bytes())
        prev=result['prompt_ids'][-1]
        for id in result['ids']:
            row=records[i]
            assert row[:2]==(prev,id) and row[5122]==id
            i+=1
            prev=id
        with (folder/'windows.csv').open() as f:
            for r in csv.DictReader(f):
                if int(r['predict']):
                    accepted+=int(r['kept'])-1
                    rejected+=int(r['width'])-int(r['kept'])
    assert i==len(records) and accepted>0 and rejected>0
    print(tag,i,'records',accepted,'accepted',rejected,'rejected PASS')
