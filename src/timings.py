"""Inspect a --profile run. CPU I/O waits overlap the CUDA timeline."""
import csv,sys,json,pathlib,statistics
def inspect(root):
    path=pathlib.Path(root)
    ids=json.loads((path/'result.json').read_bytes())
    first=len(ids['prompt_ids'])
    count=len(ids['ids'])-1
    rows=[{k:float(v) for k,v in row.items()} for row in csv.DictReader((path/'timing.csv').open()) if int(row['pos'])>=first]
    if not count or len(rows)!=40*count:raise ValueError("need a complete timed run")
    print(path.name,count,'decode steps')
    for key in ('attn_ms','route_ms','experts_ms','layer_ms','file_wait_ms'):
        print(f'{key:14} {sum(r[key] for r in rows)/count:7.3f} ms/token')
    if 'engram_wait_ms' in rows[0]:
        print("engram_wait_ms",sum(r['engram_wait_ms'] for r in rows)/count,"ms/token")
    for name,part in (('engram',[r for r in rows if r['layer'] in (1,14)]),('resident',[r for r in rows if not r['h2d_bytes']]),('read',[r for r in rows if r['read_bytes']])):
        if part:print(name,len(part),'layers','median ms',*[round(statistics.median(r[k] for r in part),4) for k in ('attn_ms','route_ms','experts_ms','layer_ms','file_wait_ms')])
    # Do not extrapolate a token rate from resident layers alone.
if __name__=='__main__':
    for folder in sys.argv[1:]:inspect(folder)
