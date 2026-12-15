"""Generate independent general examples. The deny list never supplies training IDs."""
import json,re,sys,subprocess,unicodedata
from extract import HERE,ROOT,text
from goal40 import QUESTIONS
tok=text.BPE()
def grams(s):return set(zip(*(s[i:] for i in range(5))))
forbidden=set().union(*(grams(tok.prompt(q)[2:-2]) for q in QUESTIONS.values()))
def clean(s,ids):
    s=unicodedata.normalize('NFKC',s).casefold()
    compact=re.sub(r'\s+','',s)
    return not (forbidden & grams(ids) or re.search(r'\bram\b|ssd|interval|merge_|메모리|노트북|상자|불량|구간|888|875|54묶음|24[×*]37|goal40',compact)
                or re.search(r'\bram\b',s) or any(re.sub(r'\s+','',q.casefold()) in compact for q in QUESTIONS.values()))
def questions():
    ko='한낮의 하늘이 푸른 이유|빵 반죽이 부푸는 과정|계절마다 별자리가 달라지는 까닭|비누가 기름을 씻어 내는 원리|꿀벌이 꽃의 위치를 알리는 방법|단풍잎이 붉어지는 과정|밀물과 썰물의 원인|온도에 따른 소리의 전파|철새가 길을 찾는 방식|얼음이 물에 뜨는 이유|안개가 생기는 날씨|요거트가 만들어지는 과정|파도가 해안에 가까워지면 깨지는 이유|극지방의 오로라|비가 온 뒤 흙냄새가 나는 까닭|차가운 컵에 물방울이 맺히는 이유|숲에서 버섯이 하는 일|눈 결정의 대칭성'.split('|')
    code='group words by their first letter|find the longest palindrome in a string|validate matching brackets using a stack|parse a line of quoted CSV fields|count leaf nodes of a binary tree|implement stable counting sort on small nonnegative integers|invert a dictionary with repeated values|remove repeated whitespace from text|traverse a tree breadth first|compute the edit distance of two words|sort filenames by embedded numbers|decode run length encoded letters|flatten nested dictionaries using dotted keys|find the first unique character|return the top three word frequencies|convert Roman numerals into positive integers|transpose a rectangular matrix|rotate a list left by k positions'.split('|')
    math='극장에는 한 줄에 19석이 있고 17줄이다. 263명이 앉으면 빈 좌석은 몇 석인가|저수지에 매분 42리터씩 18분 물을 넣었다. 하루에 29리터씩 쓰면 며칠 쓸 수 있을까|한 바퀴 350m인 운동장을 9바퀴 달리면 몇 km인가|정원에 153그루를 한 줄에 9그루씩 심으면 몇 줄인가|두 기차가 시속 65km와 85km로 서로 다가온다. 처음 거리가 450km면 언제 만나는가|종이 197장을 학생 15명에게 똑같이 나누면 나머지는 얼마인가|자전거를 매일 14km씩 23일 탔다. 시속 7km이면 총 몇 시간인가|빵 6개에 4200원이다. 9500원으로 몇 개 살 수 있나|오늘부터 79일 뒤가 토요일이라면 오늘은 무슨 요일인가|원가 5600원인 옷에 25퍼센트 이익을 붙이면 판매가는 얼마인가|연못 둘레 126m에 7m 간격으로 나무를 심으면 몇 그루인가|기차가 3시간에 252km를 간다. 같은 속력으로 5시간이면 몇 km인가|두 수의 합이 135이고 큰 수가 작은 수의 네 배이면 두 수는|식탁 23개에 각각 의자 6개가 있다. 손님이 147명이면 의자가 몇 개 더 필요한가|제본할 책은 한 권에 92쪽이다. 양면으로 7권 인쇄하면 종이 몇 장이 필요한가|우유 5리터를 컵마다 180mL씩 따르면 몇 컵이 가득 차나|양초 길이가 30분에 4cm 줄어든다. 길이 32cm에서 12cm가 되려면 얼마나 걸릴까|관객 465명을 버스 한 대당 41명까지 태운다면 버스가 몇 대 필요한가'.split('|')
    result={}
    for i,(a,b,c) in enumerate(zip(ko,code,math,strict=True)):
        result[f'ko{i}']=a+'에 대해 중학생이 이해할 수 있는 과학 잡지 글을 450자 내외로 써 줘.'
        result[f'python{i}']=f'In Python, {b}. Give readable code with examples, assertions and a note about complexity.'
        result[f'math{i}']=c+'? 단계별로 계산하고 답이 맞는지 다른 방법으로 확인해 주세요.'
    for q in result.values():assert clean(q,tok.prompt(q)),q
    return result
if __name__=='__main__':
    qs=questions()
    print(len(qs),flush=True)
    subprocess.run([sys.executable,'-u','src/text.py','--preset','fast','--prefill','8','--session','s10teacher','--tokens','288','--trace','--dump-hidden','eagle/teacher_v2.raw','--multi-tap'],input=json.dumps(qs).encode(),cwd=ROOT,check=True,stdout=subprocess.DEVNULL)
