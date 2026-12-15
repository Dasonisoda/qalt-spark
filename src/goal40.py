"""Reproducible single-request acceptance test for the G16. No prompt concurrency."""
from pathlib import Path
import argparse, datetime, hashlib, json, os, random, re, subprocess, sys
import audit
from text import PRESETS, resolve_preset, routing_args, BPE, RUNS as HERE, ROOT
TARGET=40.0
QUESTIONS={
 'ko':'노트북의 메모리와 SSD가 인공지능 응답 속도에 미치는 영향을 일상적인 예시를 들어 한국어로 300자 정도 설명해 줘.',
 'code':'Write a Python function to merge overlapping closed intervals. Include a short explanation and three assert tests.',
 'math':'상자당 24개씩 37상자에서 불량 13개를 빼고 16개씩 포장한다. 몇 묶음이고 몇 개가 남는가? 한국어로 풀이와 검산을 설명해 줘.',
}
# Exact reviewed response. Never run a new model-generated program automatically.
CODE_SHA='b8a945cc9f3992cada4e6420e98b81f4d65e958203842482f207e04c53655121'
# Separately reviewed complete IQ2_XS response, including three assertions.
IQ2_CODE_SHA='862d812d9e02c3e0d51a7b31c96f72e837ca45eb65ca36c519b34e0a745c8a1c'
def check_code(answer,quant='IQ1_M',reviewed=None):
    # Alternate answers must still be explicitly reviewed before execution.
    # Bind approval to the whole response, including prose and every test.
    import ast
    expected_sha=IQ2_CODE_SHA if quant=='IQ2_XS' else CODE_SHA
    digest=hashlib.sha256((answer.rstrip()+'\n').encode()).hexdigest()
    if digest!=expected_sha and digest!=reviewed:
        raise ValueError('new code response, inspect and validate manually')
    source=answer.split('```python\n',1)[1].split('```',1)[0]
    as_tuples=quant=='IQ2_XS'
    ns={'__builtins__':{'sorted':sorted,'max':max}}
    if digest!=expected_sha:
        blocks=re.findall(r'```python\n(.*?)```',answer,re.S)
        if not blocks:raise ValueError('missing complete Python block')
        source='\n'.join(blocks)
        tests=[s for s in ast.parse(source).body if isinstance(s,ast.Assert)]
        if len(tests)<3:raise ValueError('fewer than three assertions')
        as_tuples='[(' in ast.unparse(tests[0])
        ns['__builtins__'].update(list=list,tuple=tuple,len=len,range=range,min=min,enumerate=enumerate)
    if not __debug__:raise RuntimeError('assert tests disabled')
    exec(compile(source,'reviewed-merge','exec'),ns)
    rng=random.Random(1017)
    for _ in range(100):
        sample=[sorted([rng.randrange(-50,51),rng.randrange(-50,51)]) for _ in range(rng.randrange(16))]
        # Independent reference via a sweep of start/end events, starts first at ties.
        events=sorted([(a,0) for a,b in sample]+[(b,1) for a,b in sample])
        active=0
        expected=[]
        for p,is_end in events:
            if not active:left=p
            active+=-1 if is_end else 1
            if active==0:expected.append([left,p])
        if as_tuples:
            sample=list(map(tuple,sample))
            expected=list(map(tuple,expected))
        if ns['merge_intervals'](sample)!=expected:raise ValueError('merge failure')
    return '3 asserts + 100 sweeps'
def assess(tag,case,tok,quant='IQ1_M',reviewed=None):
    log=(HERE/f'{tag}-{case}.log').read_text('utf-8-sig')
    folder=Path(log.splitlines()[0])
    result,rows=audit.read(folder)
    ids=result['ids']
    answer=b''.join(tok.raw(i) for i in ids[:-1]).decode('utf8')
    if result['prompt_ids']!=tok.prompt(QUESTIONS[case]) or ids[-1]!=1 or 1 in ids[:-1]:
        raise ValueError('wrong prompt or incomplete answer')
    if case=='code':
        quality=check_code(answer,quant,reviewed)
    elif case=='math':
        q,r=divmod(24*37-13,16)
        if not all(s in answer for s in [f'{q}묶음',f'{r}개','검산','864','875','888']):raise ValueError('check arithmetic')
        quality=f'{q} groups, {r} remaining'
    else:
        if not (180<=len(answer)<=500 and 'RAM' in answer and 'SSD' in answer and '응답' in answer and
                len(re.findall('[가-힣]',answer))>=100):raise ValueError('check Korean explanation')
        quality='Korean length and keywords'
    stats=dict(re.findall(r'(\w+)=([\d.]+)',log))
    if int(stats['tokens'])!=len(ids) or 'eos=true' not in log:raise ValueError('invalid timing')
    rate=float(stats['tok_s'])
    budget=1000/rate
    prefill=len(result['prompt_ids'])/float(stats['ttft_s'])
    print(f'{case}   prefill {prefill:.2f} tok/s   decode {rate:.3f} tok/s   {budget:.2f} ms/token   {quality}   '+('PASS' if rate>=TARGET else 'BELOW 40'))
    return dict(case=case,prefill_tps=prefill,decode_tps=rate,ms_per_token=budget,output=len(ids),quality=quality,
                ttft_s=float(stats['ttft_s']),load_s=float(stats['load_s']),run=folder.name,
                route_rows=len(rows),passed=rate>=TARGET)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--reviewed-code-sha256',help='only after manually reviewing an alternate saved code answer')
    p.add_argument('--read',help='check saved logs instead of generating')
    p.add_argument('--cache',type=int,default=18432)
    p.add_argument('--ram',type=int)
    p.add_argument('--cpu-worker',action='store_true')
    p.add_argument('--policy',choices=['lru','lfu'],default='lfu')
    p.add_argument('--profile',action='store_true')
    p.add_argument('--draft',type=int,choices=range(6))
    p.add_argument('--min-match',type=int,choices=range(1,17),default=3)
    p.add_argument('--prefill',type=int,choices=range(1,9),default=3)
    p.add_argument('--confidence',type=int)
    p.add_argument('--ngram',action='store_true')
    p.add_argument('--graphs',action='store_true')
    p.add_argument('--cpu-experts',type=int,choices=range(1,4))
    p.add_argument('--combined',action='store_true',help='extend confident drafts with request-local suffix matches')
    p.add_argument('--resident','--warm',action='store_true')
    p.add_argument('--preset',choices=PRESETS)
    p.add_argument('--quant',choices=('IQ1_M','IQ2_XS'))
    p.add_argument('--self-spec',type=int,choices=range(8),default=0)
    p.add_argument('--self-spec-layers',type=int,choices=range(1,41),default=40)
    p.add_argument('--self-threshold',type=float,default=.65)
    p.add_argument('--no-lookup',action='store_true')
    p.add_argument('--mmq',action='store_true',help='experimental DP4A diagnostic, failed IQ2_XS logit cosine gate')
    p.add_argument('--exact-fp32',action='store_true',help='reference FP32 arithmetic (default)')
    p.add_argument('--roomy',action='store_true',help='reserve at least 576 MiB VRAM')
    p.add_argument('--admission',action='store_true')
    p.add_argument('--page-mib',type=int)
    p.add_argument('--blas-check',action='store_true')
    routing_args(p)
    a=p.parse_args()
    resolve_preset(a,p)
    if a.reviewed_code_sha256 and not a.read:p.error('review a saved run first')
    HERE.mkdir(exist_ok=True)
    tag=a.read or datetime.datetime.now().strftime('bench40-%Y%m%d-%H%M%S')
    if not re.fullmatch(r'[A-Za-z0-9_-]+',tag):p.error('invalid log tag')
    tok=BPE()
    print('tag',tag,flush=True)
    report=[]
    cmd=[sys.executable,'-u',str(ROOT/'src/text.py'),'--trace','--tokens','960' if a.quant=='IQ2_XS' else '448']
    if a.eagle:
        cmd+=['--preset',a.preset,'--eagle',str(a.eagle),'--eagle-k',str(a.eagle_k),'--eagle-conf',str(a.eagle_conf)]
    for k in ('topk_mode','dyn_k','dyn_tau','dyn_ram_tau','dyn_max_miss','spark_dk','spark_slots','confidence_decay','cache','ram','draft','min_match','prefill','confidence','policy','quant','self_spec','self_spec_layers','self_threshold','cpu_experts','page_mib'):
        if a.eagle and (k.startswith('dyn_') or k in ('draft','confidence')):continue
        if getattr(a,k) is not None:cmd+=['--'+k.replace('_','-'),str(getattr(a,k))]
    for k in ('spark_hits','spark_two_pass','profile','graphs','combined','ngram','cpu_worker','no_lookup','blas_check','mmq','roomy','admission','exact_fp32'):
        if getattr(a,k):cmd.append('--'+k.replace('_','-'))
    env=dict(os.environ,PYTHONUTF8='1')
    if a.resident and not a.read:
        subprocess.run(cmd+['--session',tag],cwd=ROOT,env=env,check=True,input=json.dumps(QUESTIONS).encode())
    for case,q in QUESTIONS.items():
        if not a.read and not a.resident:
            with (HERE/f'{tag}-{case}.log').open('xb') as output:
                subprocess.run(cmd+[q],cwd=ROOT,env=env,stderr=output,check=True)
    # Collect every case even if a different quant requires manual
    # review of its answer before running the code checks.
    for case in QUESTIONS:report.append(assess(tag,case,tok,a.quant,a.reviewed_code_sha256))
    passed=all(r['passed'] for r in report)
    print('ALL >= 40' if passed else 'TARGET NOT REACHED')
    (HERE/f'{tag}.json').write_text(json.dumps(dict(target=TARGET,passed=passed,cases=report),indent=2)+'\n','utf8')
    return 0 if passed else 3
if __name__=='__main__':sys.exit(main())
