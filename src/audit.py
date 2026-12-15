"""Check actual text decode traces and optionally compare two storage policies."""
from pathlib import Path
import sys,json,csv
def read(folder):
    folder=Path(folder)
    result=json.loads((folder/'result.json').read_bytes())
    prompt,output=result['prompt_ids'],result['ids']
    ids=prompt+output[:-1]
    skipped=result.get('cached_tokens',0)
    if not 0<=skipped<len(prompt) or not output or len(prompt)+len(output)>65536:raise ValueError('invalid length')
    rows=[];file=ram=vram=0
    for i,cells in enumerate(csv.reader((folder/'routes.csv').open())):
        pos,id,layer,*fields=map(int,cells)
        if (pos,layer)!=divmod(i+40*skipped,40) or ids[pos]!=id:raise ValueError(f'bad row {i}')
        experts=fields[:6]
        if len(set(experts))!=6 or min(experts)<0 or max(experts)>=384:raise ValueError('bad expert selection')
        rows.append(experts)
        hits,reused,size,upload=fields[6:]
        if hits+reused>22 or min(hits,reused,size,upload)<0 or upload<size:raise ValueError('bad stats')
        if pos>=len(prompt):
            file+=size
            ram+=reused
            vram+=hits
    if len(rows)!=40*(len(ids)-skipped):raise ValueError('incomplete route log')
    if (folder/'windows.csv').is_file():
        spark=folder/'dspark.csv'
        if (folder/'eagle.csv').exists():spark=folder/'eagle.csv'
        checks=iter(csv.DictReader(spark.open())) if spark.exists() else None
        weights=folder/'weights.csv'
        active=iter(csv.reader(weights.open())) if weights.exists() else None
        end=skipped
        file=reuse=tries=accepted=0
        for row in csv.DictReader((folder/'windows.csv').open()):
            pos,n,k,p,u,r,b,f,h=map(int,row.values())
            selected=n*240
            if active is not None:
                selected=0
                for i in range(n*40):
                    data=next(active)
                    if tuple(map(int,data[:3]))!=(pos,i//40,i%40):raise ValueError('bad routing coordinates')
                    probs=list(map(float,data[3:]))
                    if len(probs)!=6 or not all(0<=v<=1.50001 for v in probs) or probs[0]<=0 or abs(sum(probs)-1.5)>1e-5:
                        raise ValueError('bad dynamic weights')
                    selected+=sum(v>0 for v in probs)
            layer=p==2 and pos==skipped and k==n and pos+n==len(prompt)
            ordinary=n<=8 and p==int(pos+1>=len(prompt)) and (p or (k==n and pos+n<len(prompt)))
            if not (pos==end and 1<=k<=n and pos+n<=65536 and (ordinary or layer) and
                    (u+r==(selected if n>1 or layer else 0)) and
                    min(u,r,b,f,h)>=0 and h>=f):raise ValueError('bad window')
            end+=k
            if pos>=len(prompt):
                if checks is not None:
                    item=next(checks,None)
                    if item is not None:
                        if (int(item['pos']),int(item['included']),int(item['accepted']))!=(pos,n-1,k-1):
                            raise ValueError('DSpark position mismatch')
                        for j in range(k-1):
                            if ids[pos+1+j]!=int(item['id'+str(j)]):raise ValueError('wrong accepted draft')
                        if k<n and output[pos-len(prompt)+k]==int(item['id'+str(k-1)]) and output[pos-len(prompt)+k]!=1:
                            raise ValueError('unexpected rollback')
                    elif n>1 or end<len(ids):raise ValueError('missing DSpark prediction')
                file+=f
                reuse+=r
                tries+=n-1
                accepted+=k-1
        if checks is not None and next(checks,None) is not None:raise ValueError('extra DSpark row')
        if active is not None and next(active,None) is not None:raise ValueError("extra weights")
        if end!=len(ids):raise ValueError('uncommitted window')
        print('accepted',accepted,'of',tries,'expert duplicates',reuse)
    print(folder.name,'prompt',len(prompt),'generated',len(output),'eos',output[-1]==1,'layers',len(rows),
          'decode file bytes',file,'ram hits',ram,'vram hits',vram)
    return result,rows
if __name__=='__main__':
    if len(sys.argv)<2:raise SystemExit('usage: audit.py RUN [OTHER_RUN...]')
    first=read(sys.argv[1])
    for path in sys.argv[2:]:
        if read(path)!=first:raise SystemExit('token or routing mismatch')
    print('PASS')
