"""Failure paths that must be rejected before starting a GPU process."""
import subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
cases=[['--preset','fast','--tc-prefill','--no-layer-prefill'],
       ['--preset','fast','--prefill-vram-only'],
       ['--preset','exact','--prewarm-ram','--prefill-ram-cap','8'],
       ['--preset','fast','--prewarm-ram','--prefill-ram-cap','-1'],
       ['--preset','fast','--prewarm-ram','--prefill-ram-cap','16','--prefill-zero-ssd'],
       ['--preset','fast','--prewarm-ram','--prefill-ram-cap','16','--prefill-vram-only'],
       ['--preset','exact','--prefill-zero-ssd'],['--preset','fast','--prefill-zero-ssd','--no-layer-prefill'],
       ['--preset','dflash','--layer-prefill'],['--preset','qwen4-mtp','--layer-prefill'],
       ['--preset','fast','--ram','0','--prewarm-ram'],['--layer-prefill','--profile'],['--multi-tap','--smoke'],['--preset','dflash','--ngram'],['--preset','dflash','--draft','0'],
       ['--preset','dflash','--profile'],['--preset','dflash','--quant','IQ1_M'],
       ['--preset','dflash','--mmq'],['--preset','dflash','--dyn-k','3'],
       ['--spark-dk','0','--spark-hits','--draft','4'],['--spark-dk','0'],['--preset','balanced','--dyn-k','2'],['--preset','exact','--mmq'],
       ['--preset','fast','--exact-fp32'],['--preset','balanced','--quant','IQ1_M'],
       ['--preset','unknown'],['--spark-slots','5','--spark-dk','2','--draft','4'],['--dyn-k','0'],['--dyn-k','2','--dyn-tau','nan'],['--dyn-max-miss','1'],
       ['--dyn-k','1','--exact-fp32'],['--dyn-k','3','--topk-mode','exact'],
       ['--dyn-k','2','--dyn-tau','.8','--dyn-ram-tau','.6'],['--spark-dk','4'],
       ['--spark-two-pass','--draft','3'],['--spark-hits'],['--smoke','--mmq','--exact-fp32'],['--smoke','--mmq','--draft','2'],
             ['--smoke','--page-mib','10241'],['--smoke','--logits'],['--smoke','--ctx','1024','--tokens','1024'],['--smoke','--tokens','65536'],['--ctx','0'],['--ctx','65537'],['--smoke','--confidence','110'],['--smoke','--cache','3000'],['--smoke','--ram','49152'],['--smoke','--draft','6'],
             ['--smoke','--prefill','9'],['--smoke','--cpu-experts','4'],
             ['--smoke','--draft','0','--combined'],
             ['--smoke','--self-spec','8'],['--smoke','--self-threshold','nan'],
             ['--smoke','--self-spec','2','--draft','1'],['--smoke','--self-spec-layers','41']]
cases.extend([['--eagle-k','1'],['--eagle-conf','0'],['--eagle','missing.bin','--smoke'],
              ['--preset','qwen4-mtp','--eagle-k','5'],['--preset','qwen4-mtp','--eagle-conf','101'],
              ['--preset','qwen4-mtp','--draft','2'],['--preset','qwen4-mtp','--quant','IQ1_M'],
              ['--preset','exact','--eagle','eagle/eagle_v2.bin'],['--preset','dflash','--eagle','eagle/eagle_v2.bin'],
              ['--preset','qwen4-mtp','--spark-dk','1'],['--preset','qwen4-mtp','--profile']])
for args in cases:
    run=subprocess.run([sys.executable,'-X','utf8',str(root/'src/text.py'),*args],capture_output=True)
    if run.returncode!=2 or b'error:' not in run.stderr:raise ValueError((args,run.returncode))
print(len(cases),'argument guards PASS')

# Verify the same option resolver used by the CLI and goal40. The benchmark
# and smoke commands exercise the native binary separately.
import argparse
sys.path.insert(0,str(root/'src'))
import text
def check_policy(preset,*args):
    parser=argparse.ArgumentParser()
    text.routing_args(parser)
    parser.add_argument('--mmq',action='store_true')
    parser.add_argument('--ngram',action='store_true')
    options=parser.parse_args(args)
    vars(options).update(preset=preset,quant=None,ram=None,page_mib=None,
                         draft=None,confidence=None,profile=False,
                         blas_check=False,self_spec=0,exact_fp32=False,combined=False)
    text.resolve_preset(options,parser)
    env={}
    text.routing_env(options,parser,env)
    return options,env
plain,env=check_policy(None)
assert not env and not plain.draft and plain.quant=='IQ1_M'
exact,env=check_policy('exact')
assert not env and exact.exact_fp32 and exact.quant=='IQ2_XS' and not exact.draft
for name in ('balanced','fast','dflash'):
    a,env=check_policy(name)
    assert a.quant=='IQ2_XS' and not a.mmq
    assert int(env['TC_DYN_K'])==(3 if name=='balanced' else 2)
    params={'balanced':(.55,.70,6),'fast':(.40,.55,0),'dflash':(.45,.60,6)}
    assert (a.dyn_tau,a.dyn_ram_tau,int(env['TC_DYN_MAX_MISS']))==params[name]
    if name=='dflash':
        assert a.draft==4 and a.combined and a.confidence==55
        assert env['TC_SPARK_DK']=='1' and env['TC_SPARK_SLOTS']=='12'
        assert env['TC_SPARK_HITS']=='1' and env['TC_CONF_DECAY']=='3'
    else:assert not a.draft and 'TC_SPARK_DK' not in env
a,env=check_policy('dflash','--spark-dk','0')
assert a.combined and a.draft==4 and env['TC_SPARK_DK']=='0'
assert 'TC_SPARK_HITS' not in env and 'TC_SPARK_SLOTS' not in env and env['TC_CONF_DECAY']=='0'
print('default and four presets PASS')
a,env=check_policy('qwen4-mtp','--eagle-k','2','--eagle-conf','0')
assert a.eagle.name=='eagle_v3.bin' and a.draft==2 and a.confidence==0 and a.dyn_max_miss==0
a,env=check_policy('balanced','--eagle','eagle/eagle_v3.bin')
assert a.dyn_k==3 and a.spark_dk is None
a,env=check_policy('qwen4-mtp','--mmq','--ngram','--eagle-k','4','--eagle-conf','100')
assert a.mmq and a.ngram and a.draft==4 and a.confidence==100 and a.dyn_max_miss==0
print('qwen4-mtp and balanced + EAGLE PASS')
for enabled,n in [(False,2048),(True,255),(True,256)]:
    config={}
    text.auto_prefill(argparse.Namespace(auto_layer=enabled),config,n)
    assert config==({'TC_LAYER_PREFILL':'256','TC_PREFILL':'8'} if enabled and n>=256 else {})
print('automatic layer prefill boundary PASS')
