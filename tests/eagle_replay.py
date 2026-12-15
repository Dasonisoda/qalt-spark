"""Run after evaluate_v2.py --v3 and eagle/build.cmd replay."""
from pathlib import Path
import argparse,subprocess,sys,json
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'eagle'))
from extract import text,package,HERE
import goal40
env=package()
text.eagle_env(HERE/'eagle_v3.bin',env,argparse.ArgumentParser())
ref=json.loads((HERE/'acceptance_v3.json').read_bytes())['short']
tok=text.BPE()
lengths=''.join(f"{len(tok.prompt(q))} {ref[name]['tokens']}\n" for name,q in goal40.QUESTIONS.items())
subprocess.run([root/'bin/eagle_replay.exe'],cwd=root,input=lengths.encode(),env=env,check=True)
