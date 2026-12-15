"""Compare paired decode_eval.py outputs; return nonzero for any parity failure."""
import argparse
import json
import math
import statistics
from pathlib import Path


def compare_long(before, after):
    """Compare the same ordinal rounds. Restoring KV does not reset expert LFU."""
    def read(path):
        return [json.loads(line) for line in path.read_text().splitlines() if line.startswith('{"round":')]
    runs = []
    for a, b in zip(read(before), read(after), strict=True):
        for field in ('round', 'context', 'steps', 'token_sha'):
            if a[field]!=b[field]:
                raise ValueError(f"Unpaired {field}")
        runs.append(dict(round=a['round'], context=a['context'], steps=a['steps'],
                         same_logits=a['logits_sha']==b['logits_sha'], same_ppl=a['ppl']==b['ppl'],
                         tok_s=[a['tok_s'], b['tok_s']], pct=100*(b['tok_s']/a['tok_s']-1)))
    if not runs:
        raise ValueError("Missing long-context results")
    return dict(parity=all(x['same_logits'] and x['same_ppl'] for x in runs), runs=runs)


def compare(base, new):
    for key in ('model', 'preset', 'ctx'):
        if base[key] != new[key]:
            raise ValueError(f"Unpaired {key}")
    if not base['scores'] or not base['generations']:
        raise ValueError("Incomplete evaluation")
    report = {}
    total = mismatch = 0
    equal = True
    for a, b in zip(base['scores'], new['scores'], strict=True):
        for key in ('case','input_sha','count'):
            if a[key] != b[key]:
                raise ValueError(f"Unpaired {key}")
        for item in (a,b):
            if not len(item['top']) == len(item['losses']) == item['count'] == len(item['ms'])+1:
                raise ValueError("Invalid lengths")
            if math.fsum(item['losses']) != item['nll']:
                raise ValueError("NLL sum differs from recorded losses")
        matches = a['logits_sha'] == b['logits_sha']
        changed = sum(x != y for x,y in zip(a['top'], b['top'], strict=True))
        total += a['count']
        mismatch += changed
        equal &= matches and not changed and a['losses'] == b['losses']
        report[a['case']] = dict(positions=b['count'], same_logits=matches, changed_top1=changed,
                                 ppl=[a['ppl'],b['ppl']], median_ms=[a['p50_ms'],b['p50_ms']])
    speed, ppl, passed = [], [], []
    for run in (base,new):
        times = [ms for x in run['scores'] for ms in x['ms']]
        speed.append(dict(tokens_s=1000/statistics.mean(times), median_ms=statistics.median(times)))
        ppl.append(math.exp(math.fsum(x['nll'] for x in run['scores'])/total))
        passed.append(sum(x['correct'] is True for x in run['generations']))
    different = []
    for a,b in zip(base['generations'],new['generations'], strict=True):
        if a['case'] != b['case']:
            raise ValueError('Unpaired generation tasks')
        if any(a[k]!=b[k] for k in ('answer','finish','correct')):
            different.append(a['case'])
    return dict(parity=bool(equal and not different),ppl=ppl,positions=total,changed_top1=mismatch,
                speed=speed,passed=passed,changed_generations=different,domains=report)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('base', type=Path)
    p.add_argument('candidate',type=Path)
    p.add_argument('--long',action='store_true',help='Compare two decode_long.py logs')
    args=p.parse_args()
    if args.long:
        result=compare_long(args.base,args.candidate)
    else:
        result=compare(json.loads(args.base.read_text()),json.loads(args.candidate.read_text()))
    print(json.dumps(result,indent=2))
    raise SystemExit(0 if result['parity'] else 1)
