"""Build original Korean examples and local Python 3.12 library excerpts."""
import ast, json, sys, re, unicodedata, sysconfig, hashlib
from pathlib import Path
from extract import HERE, text, sha
path=HERE/'corpus_general.jsonl'
def problems():
    for i,(name,price,rate) in enumerate(zip('우산 노트 스카프 화분 책갈피 모자 지갑'.split(),[7500,9000,18000,4200,2500,12000,32000],[20,10,25,5,30,15,35])):
        cut=price*rate//100
        yield f'{name} 한 개의 정가는 {price:,}원이다. 행사 기간에 {rate}%를 할인하면 얼마를 내야 할까?',f'먼저 할인액을 구한다. 전체 가격의 {rate}%는 {price} × {rate} ÷ 100 = {cut}원이다.\n따라서 지불할 금액은 {price} - {cut} = **{price-cut:,}원**이다. 할인액과 판매가를 더하면 {cut} + {price-cut} = {price}로 원래 정가와 같다.'
    for a,b,c in [(2,3,50),(3,5,40),(4,7,30),(5,6,60),(7,9,20),(2,9,70)]:
        n=(a+b)*c
        yield f'파란 물감과 흰 물감을 {a} 대 {b}로 섞어 {n}mL를 만들려고 한다. 각각 얼마나 필요할까?',f'비의 두 항을 더하면 {a+b}이다. 전체를 같은 양으로 나눈 한 부분은 {n} ÷ {a+b} = {c}mL다. 파란색은 {a} × {c} = {a*c}mL, 흰색은 {b} × {c} = {b*c}mL가 필요하다.\n확인하면 {a*c}+{b*c}={n}이고 두 양을 각각 {c}로 나누면 주어진 비가 된다.'
    for n,k in [(71,6),(95,8),(118,9),(155,7),(178,12),(202,15),(251,10)]:
        q,r=divmod(n,k)
        yield f'길이 {n}cm인 리본으로 {k}cm짜리 장식을 만들 때 얻는 최대 개수와 자투리 길이를 구하시오. 자를 때 손실은 없다.',f'만들 수 있는 장식 수는 길이를 나눈 몫이다. {n} ÷ {k}의 몫은 {q}, 나머지는 {r}이다. 따라서 장식 {q}개를 만들고 {r}cm가 남는다.\n{k} × {q} + {r} = {n}이고 0 ≤ {r} < {k}이므로 한 개를 더 만들 수 없다.'
    for name,v,m in zip('자전거 기차 버스 배 자동차 열차 전동차'.split(),[18,90,60,36,72,120,48],[50,80,45,25,35,65,55]):
        d=v*m//60
        yield f'{name}의 평균 속력이 시속 {v}km이다. {m}분 동안 이동한 거리는 몇 km인가?',f'시간의 단위를 먼저 맞춘다. 한 시간은 60분이므로 {m}분은 {m}/60시간이다.\n거리 = 속력 × 시간 = {v} × {m}/60 = {d}km.\n반대로 거리를 속력으로 나누고 분으로 바꾸면 {d} ÷ {v} × 60 = {m}분이 되어 조건과 일치한다.'
    for w,h in [(8,5),(12,7),(18,9),(20,11),(30,15),(28,19),(32,21)]:
        yield f'가로 {w}m, 세로 {h}m인 직사각형 정원을 대각선으로 나누었다. 한쪽 삼각형의 넓이와 원래 정원의 둘레를 구해 보자.',f'직사각형의 넓이는 {w} × {h} = {w*h}㎡이다. 대각선은 넓이가 같은 두 삼각형을 만들므로 한쪽은 {w*h} ÷ 2 = {w*h//2}㎡이다.\n둘레는 가로와 세로를 두 번씩 더해 2 × ({w} + {h}) = {2*(w+h)}m이다. 두 삼각형의 넓이 합도 {w*h//2} + {w*h//2} = {w*h}㎡로 맞는다.'
    for a,b,c in [(65,72,70),(80,90,85),(77,89,84),(91,83,90),(56,70,67),(82,94,88)]:
        x=3*c-a-b
        yield f'세 번의 퀴즈 평균이 {c}점이다. 앞의 두 점수가 {a}점과 {b}점이면 마지막 점수는?',f'마지막 점수를 x라고 놓는다. ({a}+{b}+x)/3 = {c}이므로 합계는 {c*3}점이다. 이미 얻은 {a+b}점을 빼면 x = {3*c} - {a+b} = {x}이다.\n평균을 다시 계산해 보면 ({a} + {b} + {x}) ÷ 3 = {c}점이다.'
    for x,y in [(3,7),(5,8),(9,11),(6,10),(7,12),(5,9)]:
        import math
        z=math.lcm(x,y)
        yield f'두 전구가 각각 {x}초, {y}초 간격으로 깜박인다. 지금 동시에 켜졌다면 다음에 동시에 켜질 때까지 걸리는 시간은?',f'두 주기의 공배수 중 가장 작은 양수를 찾는다. 최대공약수는 {math.gcd(x,y)}이므로 최소공배수는 {x} × {y} ÷ {math.gcd(x,y)} = {z}이다. 즉 {z}초 후다. 이때 첫 전구는 {z//x}주기, 둘째는 {z//y}주기가 지나며 두 값 모두 정수다.'

def library(tok):
    lib=Path(sysconfig.get_path('stdlib')).resolve()
    assert lib.name.lower()=='lib' and '5090v24' not in str(lib)
    modules='graphlib heapq bisect collections/__init__ statistics functools re/_parser json/decoder contextlib asyncio/tasks pathlib unittest/case difflib csv textwrap dataclasses fractions shutil base64 enum ipaddress random inspect argparse fnmatch'.split()
    for mod in modules:
        src=(lib/(mod+'.py')).read_text('utf8')
        nodes=[]
        for obj in ast.parse(src).body:
            if isinstance(obj,ast.ClassDef):
                nodes.extend((obj.name+'.',n) for n in obj.body)
            else:nodes.append(('',obj))
        import textwrap
        used=0
        for prefix,node in nodes:
            if not isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):continue
            start=min([node.lineno]+[d.lineno for d in node.decorator_list])
            if node.end_lineno-start>95:continue
            body=textwrap.dedent('\n'.join(src.splitlines()[start-1:node.end_lineno]))
            if re.search(r'interval|888|875|(?i:\bRAM\b|SSD|merge_)',body):continue
            size=len(tok.prompt(body))
            if not 125<=size<=712:continue
            origin=f'CPython {sys.version.split()[0]} Lib/{mod}.py L{start}-{node.end_lineno}'
            yield origin,f'Show the Python implementation of {prefix}{node.name} in {mod}.','```python\n'+body+'\n```'
            used+=size
            if used>=930:break
def examples(tok):
    for part in (HERE/'korean.txt').read_text('utf8').strip().split('\n\n'):
        yield 'ko','original',*part.split('\n',1)
    for q,a in problems():yield 'math','original',q,a
    for q,code in [
        ('Find the height of a binary tree using a stack.',"""def height(root):
    best = 0
    stack = [(root, 1)]
    while stack:
        node, depth = stack.pop()
        if node is None:
            continue
        best = max(best, depth)
        stack.extend([(node.left, depth + 1), (node.right, depth + 1)])
    return best"""),
        ('Compute the minimum number of coins needed for a nonnegative total with unlimited positive integer coins.',"""def change(coins, total):
    dp = [0] + [total + 1] * total
    for value in range(1, total + 1):
        for coin in coins:
            if coin <= value:
                dp[value] = min(dp[value], dp[value - coin] + 1)
    return dp[-1] if dp[-1] <= total else None

assert change([1, 3, 4], 6) == 2"""),
        ('Sort a sequence stably with insertion sort.',"""def insertion_sort(values):
    result = list(values)
    for i in range(1, len(result)):
        item = result[i]
        while i and result[i-1] > item:
            result[i] = result[i-1]
            i -= 1
        result[i] = item
    return result""")]:
        yield 'python','original',q,'```python\n'+code+'\n```'
    for source,q,a in library(tok):yield 'python',source,q,a
def encode(tok,d):
    return tok.prompt(d['question'])+tok.prompt(d['answer'])[2:-2]+[1]
def audit():
    from goal40 import QUESTIONS
    tok=text.BPE()
    full=path.read_text('utf8')
    norm=lambda s:re.sub(r'\s+','',unicodedata.normalize('NFKC',s).casefold())
    blob=norm(full)
    for bad in [*QUESTIONS.values(),'merge_intervals','54묶음','888','875','goal40.py','상자','구간 병합','interval','24*37','24×37']:
        assert norm(bad) not in blob,bad
    assert not re.search(r'\bRAM\b|SSD',full,re.I)
    docs=[json.loads(x) for x in full.splitlines()]
    assert len({d['answer'] for d in docs})==len(docs)
    ids=[encode(tok,d) for d in docs]
    for prompt in QUESTIONS.values():
        u=tok.prompt(prompt)[2:-2]
        assert all(u!=s[i:i+len(u)] for s in ids for i in range(len(s)-len(u)+1))
    assert all(4<len(s)<=1024 for s in ids)
    stats={k:sum(len(s) for s,d in zip(ids,docs) if d['domain']==k) for k in ('ko','math','python')}
    print('zero prompts / markers',stats,len(docs),sum(stats.values()),sha(path))
    assert 25000<=sum(stats.values())<=45000
    return ids
if __name__=='__main__':
    tok=text.BPE()
    docs=[]
    count=0
    for domain,source,q,a in examples(tok):
        d=dict(domain=domain,source=source,question=q,answer=a)
        docs.append(d)
        count+=len(encode(tok,d))
        if count>=27100:break
    print(len(docs),count)
    path.write_text(''.join(json.dumps(d,ensure_ascii=False)+'\n' for d in docs),'utf8')
    audit()
