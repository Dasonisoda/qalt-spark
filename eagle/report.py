"""Recompute metrics from predictions and render the auditable sprint report."""
import json,re
from extract import HERE,ROOT,sha,raw,row,check,package
from corpus import audit
import numpy as np
from evaluate import metrics
def get(name):return json.loads((HERE/(name+'.json')).read_bytes())
def pct(k,n):return f'{k/n*100:.2f}%' if n else '—'
def main():
    ids=audit()
    from goal40 import QUESTIONS, BPE
    tokenizer=BPE()
    longest=[]
    for question in QUESTIONS.values():
        u=tokenizer.prompt(question)[2:-2]
        for k in range(1,len(u)+1):
            grams={tuple(u[i:i+k]) for i in range(len(u)-k+1)}
            if not any(tuple(x[i:i+k]) in grams for x in ids for i in range(len(x)-k+1)):
                longest.append(k-1)
                break
    assert longest==[3,2,4]
    package()
    train,accept,lat,replay=map(get,['training','acceptance','latency','replay'])
    data=np.memmap(HERE/'train_hidden.bin',mode='r',dtype=row)
    check(data)
    assert len(data)==sum(map(len,ids)) and np.array_equal(data['token'],np.concatenate(ids))
    for name,field in [('train_hidden.bin','data_sha'),('eagle_v1.bin','model_sha'),('corpus_general.jsonl','corpus_sha')]:
        assert sha(HERE/name)==train[field]
    smoke=np.fromfile(HERE/'smoke.bin',row)
    ref=np.fromfile(HERE/'smoke.raw',raw)
    assert all(np.array_equal(smoke[k][-len(ref):],ref[k]) for k in raw.names)
    unseen=np.fromfile(HERE/'eval_unseen.bin',row)
    check(unseen)
    assert len(unseen)==916
    for head in accept:
        for seq,task in enumerate(('ko','code','math')):
            p=np.load(HERE/f'{head}_{task}.npz')
            result=metrics(p['ids'],p['probs'],unseen['target'][unseen['seq']==seq])
            assert json.loads(json.dumps(result))==accept[head][task]
            # Independent scalar prefix accounting.
            target=unseen['target'][unseen['seq']==seq]
            prefix=[0]*6
            for j,branch in enumerate(p['ids']):
                for k,id in enumerate(branch):
                    if j+k>=len(target) or id!=target[j+k]:break
                    prefix[k]+=1
            assert prefix==[s['prefix'] for s in result['steps']]
    logs=(HERE/'train_hidden.log').read_text().splitlines()
    assert sum(l.startswith('layer ') for l in logs)==40
    curve=list(map(json.loads,(HERE/'curve.jsonl').read_text().splitlines()))
    assert train['best_loss']==min(x['val']['loss'] for x in curve)
    assert len(curve)==train['epochs']
    report=[]
    add=report.append
    add('# Wave 2 / Sprint 8A · IQ2_XS draft experiment')
    add('2026-12-14 KST · RTX 5090 Laptop 24 GB, Windows WDDM, sm_120 · PyTorch '+train['torch'])
    add('## Decision')
    add(f"""Keep this checkpoint experimental. The shortlist averages {lat['short']['mean_ms']:.3f} ms per draft step and the full head averages {lat['full']['mean_ms']:.3f} ms. The short list saves projection time, but the gated verifier loses throughput on all three tasks. It needs {sum(v['rounds'] for v in replay.values())} rounds to commit 913 post-prefill tokens. On Korean and code, increasing fixed K above three adds no accepted prefix tokens with either head.

Training and validation diverged. Between epochs four and seven, training loss fell from 2.78 to 1.52 while validation loss rose from 5.60 to 5.92. More varied general teacher continuations and a validation set with independent task families are worth testing before spending more on longer draft windows. Keep the benchmark out of optimization and threshold selection.""")
    add('## Evidence and separation')
    add(f"""Teacher **DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS**. The isolated eagle/prefill.exe reuses production FP32 kernels, all 40 × 384 experts and the original top-six routing. Each layer uses a 384-slot GPU cache across all documents. Separate timelines and residuals live on the GPU. This avoids keeping a 61 GiB mixed cache hot across documents. No changes to production sources, runtime binaries or packed weights.

Corpus of {len(data):,} positions from {len(ids)} documents. Original Korean prose contributes 3,297 positions, Korean math 6,084 and Python 17,961. Python includes three original examples and local CPython 3.12.16 library snippets with module and line numbers in corpus_general.jsonl. See CPython-LICENSE.txt. No model output, benchmark documents or project source supplied any corpus text. Ordinary words, token IDs, punctuation and chat delimiters can of course recur.

The pre-extraction audit found 0/3 full test prompts in normalized text or BPE sequences, 0 forbidden marker matches and no interval, box or RAM/SSD analogy tasks. Exact denials include merge_intervals, 54묶음, 888, 875, goal40.py and the literal arithmetic patterns. The general validation partition has {train['validation_rows']:,} rows from document IDs {train['val_sequences']}. It holds out two prose documents, the blinking-lights family and bisect snippets. The remaining {train['train_rows']:,} rows are training data. Shortlist counts and optimizer updates use training only. The trainer checks the corpus digest and every input ID and boundary. It never loads test data.

Extractor result from train_hidden.log — {logs[-1]}. The timing covers native load and dump. Per-layer times include any concurrent diagnostic and host activity. Target 100–200 tok/s. Production smoke and prefill match byte for byte on {len(ref)} committed rows, including top eight, IDs and FP16 hidden. Both maximum relative L2 errors are 0. The production s8a-ref session matches s5-release-061348-761552 on 916 output tokens including EOS and 41,680 ordered routing rows.

The headerless little-endian row format is <ii5120e followed by eight if pairs and iii. Each 10,324-byte row carries input, greedy target, post-final-RMSNorm hidden, eight ID/logit pairs, document ID, zero-based position and corpus next ID. Training ends in -1. Decode ends in EOS. Evaluation positions start with the final prompt input. prompts.bin warms the draft KV and supplies the predecessor for the first decode prediction.""")
    add('The longest contiguous shared sequences with the three prompt bodies are 3 of 41 BPE tokens for Korean, 2 of 19 for code and 4 of 57 for math. No five-token prompt fragment occurs in the corpus. Full SHA-256 verification via scratch_diag/s5_integrity.py passed on the dense core, both expert banks, Engram and DSpark.')
    add('## Model and optimization')
    add(f"""One block with {train['params']:,} trainable parameters. Two RMS-normalized inputs feed a bias-free 10,240 → 2,048 fusion. Pre-norm RoPE attention has 16 heads of 128 and a 5,504-channel SwiGLU. The projected residual is added after removing the target's RMS gain from the previous hidden state. Frozen output RMSNorm then precedes the frozen head. This implements the requested final-state variant, with no intermediate layer taps.

Training reads Q5_K token_embd and output directly from the .5090v24 file and expands them to BF16. Inference consumes the original packed rows, including the 3,520-byte host embedding lookup. The standalone process maps its own frozen tables. Production pointer sharing has not been integrated. The binary starts with 4,096 bytes of space-padded JSON listing absolute offsets and shapes, followed by contiguous BF16 row-major tensors. It excludes the embedding, LM head and RMS scale.

Seed {train['seed']}. AdamW with fused updates, peak LR 0.00025, warm-up 30 updates, cosine decay over 24 epochs, gradient norm limit 1. Four chunks of up to 96 positions per batch. All valid next positions contribute. Training unrolls three predicted states with actual corpus input tokens and separate causal KV branches. Full-vocabulary CE uses half greedy mass and half teacher top-eight softmax. Add 5 × SmoothL1 with beta 0.1 and average horizons with weights 1, 0.8, 0.64. Validation uses the same corpus-token conditioning. Patience is three epochs without an improvement above 0.005. Best checkpoint selected solely by general validation loss.

{train['epochs']} epochs in {train['seconds']:.1f} s. Plateau criterion reached = {train['plateau']}. Best epoch {train['best_epoch']} at {train['best_loss']:.5f}. Peak allocated CUDA memory {train['peak_bytes']/2**30:.2f} GiB. Full precision values and per-step sample counts are in curve.jsonl.""")
    add('|Epoch|s|LR|Train loss|Val loss|Train CE 1/2/3|Val CE 1/2/3|Train SmoothL1 1/2/3|Val SmoothL1 1/2/3|Train hits % 1/2/3|Val hits % 1/2/3|\n|---|---|---|---|---|---|---|---|---|---|---|')
    lines=[]
    for x in curve:
        fields=[x['epoch'],round(x['seconds'],2),'%.3g'%x['lr'],round(x['train']['loss'],5),round(x['val']['loss'],5)]
        for k in ('ce','smooth','accuracy'):
            for split in ('train','val'):
                fields.append(' / '.join(f"{x[split]['k'+str(j)][k]*(100 if k=='accuracy' else 1):.4f}" for j in range(1,4)))
        lines.append('|'+'|'.join(map(str,fields))+'|')
    report[-1]+='\n'+'\n'.join(lines)
    add('## Unseen autoregressive evaluation')
    add('All decisions use the reloaded binary. Each branch starts from the verified predecessor hidden and known input token. Subsequent inputs use only its own predicted state and token. Verified keys beyond the branch start are masked. Each draft depth adds only its own diagonal keys and values. Full and shortlist scores both use the production Q5_K row dot product. The 32,768 shortlist contains '+str(train['shortlist_observed'])+' observed training token IDs, filled to size by ascending ID for frequency ties. Confidence is normalized within the corresponding candidate set.')
    add('Depth j uses N − j + 1 valid starts, including the first generated token and EOS. Raw matches allow recovery after an earlier mismatch. Prefix matches require every prediction through j to agree. Conditional acceptance divides prefixes by previously surviving starts that still have a target. Raw diagnostic continuations past a draft EOS cannot earn prefix credit.')
    lines=['|Head|Task|Step|Eligible|Raw correct|Raw %|Prefix correct|Prefix %|Conditional %|','|---|---|---|---|---|---|---|---|---|']
    for name,tasks in accept.items():
        for task,d in tasks.items():
            for k,t in enumerate(d['steps'],1):
                n=t['n']
                lines.append(f"|{name}|{task}|{k}|{n}|{t['raw']}|{pct(t['raw'],n)}|{t['prefix']}|{pct(t['prefix'],n)}|{pct(t['prefix'],t['prev'])}|")
    add('\n'.join(lines))
    add('The checkpoint passed eagle/causality.py. Replacing future hidden states, input tokens and labels midway through each document changed suffix predictions but left all six shortlist decisions and confidences exactly unchanged for the first 94, 266 and 100 starts respectively. Parallel evaluation uses batched BF16 attention. Rounding can differ from a single-query live implementation.')
    add('## Expected kept tokens per round')
    add('Each cell shows **1 + mean accepted prefix / sequential kept per round**. The first value averages all post-TTFT start positions. The second skips ahead by accepted prefix plus the verifier bonus, capped at EOS. Fixed K stops on proposed EOS. Dynamic K discards the first proposal with probability below 0.50 and stops, charging for that step. This threshold and the replay configuration were fixed before test scoring. See acceptance.json for proposal counts, calls and width histograms.')
    lines=['|Head|Task|Policy|K=3|K=4|K=5|K=6|','|---|---|---|---|---|---|---|']
    for name,tasks in accept.items():
        for task,d in tasks.items():
            for mode in ('fixed','dynamic'):
                lines.append(f'|{name}|{task}|{mode}|'+''.join(f"{v['expectation']:.4f} / {v['replay_kept']:.4f}|" for v in d[mode].values()))
    add('\n'.join(lines))
    add('## Standalone draft speed')
    add('CUDA graph with a fixed 255-token prefix, one overwritten current KV slot, recurrent token and hidden, batch one. Timing includes pinned host Q5 lookup, block, residual, final norm, Q5_K projection, greedy reduction and log-sum-exp confidence. The 1,024-slot KV allocation is 8 MiB. Draft weights alone occupy 164.110 MB. The shortlist index adds 128 KiB. These are tensor sizes, excluding CUDA context, library scratch and allocator pools. Each replay was checked against an eager step before timing. Means use CUDA events over 50 groups of 20 after warm-up. P95 is a group-mean percentile. Wall time includes submission and final synchronization. See latency.json for all samples.')
    lines=['|Head|Mean ms|Median ms|P95 ms|Wall ms/step|≤1.2 ms|','|---|---|---|---|---|---|']
    for name,d in lat.items():
        lines.append(f"|{name}|{d['mean_ms']:.4f}|{d['median_ms']:.4f}|{d['p95_ms']:.4f}|{d['wall_ms']:.4f}|{'PASS' if d['mean_ms']<=1.2 else 'FAIL'}|")
    add('\n'.join(lines))
    add('## Projected IQ2_XS throughput')
    add('The stock resident verifier ran offline proposals for shortlist dynamic K=3, with all generated tokens checked against the saved references. For N output tokens and C draft calls, estimated decode tok/s = (N−1)/(measured verifier seconds + C × standalone mean seconds). Request tok/s uses N and adds measured prompt time through the first token. Model load, live cache reconciliation, draft prefix preparation and integration overhead are excluded. The production reference rate includes tracing and hidden dumping. These are projections and cannot establish a live speedup.')
    lines=['|Task|Reference decode tok/s|Rounds|Proposals|Draft calls|Verifier s|Draft estimate s|TTFT s|Projected decode tok/s|Projected request tok/s|','|---|---|---|---|---|---|---|---|---|---|']
    for task,r in replay.items():
        ref_rate=re.search(r'tok_s=([\d.]+)',(ROOT/f'runs/s8a-ref-{task}.log').read_text()).group(1)
        lines.append(f"|{task}|{ref_rate}|{r['rounds']}|{r['proposals']}|{r['calls']}|{r['verify_s']:.3f}|{r['draft_est_s']:.3f}|{r['ttft_s']:.3f}|{r['projected_decode']:.3f}|{r['projected_total']:.3f}|")
    add('\n'.join(lines))
    add('## Reproducibility')
    add('From the project root, use eagle/.venv/Scripts/python and run eagle/check.py, eagle/latency.py, eagle/evaluate.py, eagle/replay.py and eagle/report.py in sequence to recheck the saved model. Each uses local data. The training and extraction writers expect fresh destinations. See eagle/README.md for the complete procedure.')
    add('\n'.join(f'- {name} SHA-256 '+sha(HERE/name) for name in ('corpus_general.jsonl','train_hidden.bin','eval_unseen.bin','prompts.bin','eagle_v1.bin','shortlist.i32')))
    out=ROOT/'scratch_diag/sprint8a_eagle_results.md'
    out.write_text('\n\n'.join(report)+'\n','utf8')
    print('row, digest, curve, scalar acceptance checks PASS',out)
if __name__=='__main__':main()
