"""Time the stock verifier on offline draft proposals. No live draft timing here."""
import ctypes as C
import json, os, time
import numpy as np
from extract import ROOT, HERE, package, row

def main():
    env=package()
    for name in list(os.environ):
        if name.startswith('TC_'):del os.environ[name]
    os.environ.update(env,TC_RAM_MIB='43008',TC_LFU='1')
    dll=C.CDLL(str(ROOT/'bin/v5090_core.dll'))
    p,i,s=C.c_void_p,C.c_int,C.c_char_p
    for name,args,ret in [('decoder_open',[s,s,i,s],p),('decoder_step',[p,i,i,p],i),
                         ('decoder_reset',[p],i),('decoder_capacity',[p],i),('decoder_close',[p],None),
                         ('decoder_window',[p,p,i,i,p,p,p],i),('twin_error',[],s)]:
        func=getattr(dll,name)
        func.restype,func.argtypes=ret,args
    model=dll.decoder_open(env['TC_MODEL_DIR'].encode(),env['TC_AUX_DIR'].encode(),18432,b'')
    if not model:raise RuntimeError(dll.twin_error())
    reports=C.create_string_buffer(8*40*88)
    reuse=(C.c_uint64*3)()
    winners=(i*8)()
    def run(tokens,predict=True):
        if len(tokens)==1:
            win=dll.decoder_step(model,int(tokens[0]),int(predict),reports)
            if win==-1:raise RuntimeError(dll.twin_error())
            return [win]
        n=len(tokens)
        kept=dll.decoder_window(model,(i*n)(*tokens),n,int(predict),winners,reports,reuse)
        if kept<1:raise RuntimeError(dll.twin_error())
        return winners[:kept]
    result={}
    try:
        assert dll.decoder_capacity(model)>=4
        prompts=np.fromfile(HERE/'prompts.bin',row)
        data=np.fromfile(HERE/'eval_unseen.bin',row)
        stats=json.loads((HERE/'acceptance.json').read_bytes())
        speed=json.loads((HERE/'latency.json').read_bytes())
        for seq,name in enumerate(('ko','code','math')):
            if seq:assert dll.decoder_reset(model)==0,dll.twin_error()
            prompt=prompts['token'][prompts['seq']==seq].tolist()
            target=data['target'][data['seq']==seq].tolist()
            draft=np.load(HERE/f'short_{name}.npz')
            guesses,probs=draft['ids'].tolist(),draft['probs'].tolist()
            begin=time.perf_counter()
            run(prompt[:1],False)
            for j in range(1,len(prompt)-1,3):run(prompt[j:min(j+3,len(prompt)-1)],False)
            output=run(prompt[-1:])
            dec=time.perf_counter()
            calls=rounds=sent=0
            while output[-1]!=1:
                at=len(output)
                proposals=[]
                for k in range(3):
                    calls+=1
                    if probs[at][k]<.5:break
                    proposals.append(guesses[at][k])
                    if proposals[-1]==1:break
                rounds+=1
                sent+=len(proposals)
                output.extend(run([output[-1],*proposals]))
            seconds=time.perf_counter()-dec
            assert output==target
            expected=stats['short'][name]['dynamic']['3']
            assert rounds==expected['rounds'] and calls==round(rounds*expected['calls']) and sent==round(rounds*expected['sent'])
            draft_time=calls*speed['short']['mean_ms']*.001
            result[name]=dict(tokens=len(output),rounds=rounds,calls=calls,proposals=sent,
                              ttft_s=dec-begin,verify_s=seconds,draft_est_s=draft_time,
                              projected_decode=(len(output)-1)/(seconds+draft_time),
                              projected_total=len(output)/(dec-begin+seconds+draft_time))
            print(name,result[name],flush=True)
    finally:dll.decoder_close(model)
    (HERE/'replay.json').write_text(json.dumps(result,indent=2),'utf8')
if __name__=='__main__':main()
