"""Text and tool acceptance on each architecture. Run from repo root."""
import argparse
import ast
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

Q = 'qwen3.8-flash-next-iq3-xxs'
D = 'deepseek-v4.1-flash-iq2-xs'
BASE = 'http://127.0.0.1:8089/'
FUNCTION = dict(name='get_weather', description='Look up current weather.',
                parameters=dict(type='object', properties={'city':{'type':'string'}}, required=['city']))
CASES = [('ko', '한국의 수도를 한국어 한 문장으로 답하세요.', 40),
         ('math', 'Calculate 17 times 23. Answer only the number.', 14),
         ('code', 'Write a one-line Python function add(a,b) that returns their sum. Code only.', 52),
         ('tool', 'Use get_weather for Seoul. Use city exactly "Seoul".', 64)]


def api(path, body=None):
    payload = None if body is None else json.dumps(body).encode()
    with urlopen(Request(BASE+path, payload, {'Content-Type':'application/json'}), timeout=480) as response:
        return json.load(response)


def wait(state):
    for _ in range(300):
        try:
            e = api('api/status')['engine']
        except URLError:
            time.sleep(.5)
            continue
        if e['state'] == state:
            return e
        if e['state'] == 'error':
            raise RuntimeError(e)
        time.sleep(1)
    raise TimeoutError(state)


def validate(label, item, anth):
    if label == 'tool':
        call = next(i for i in item if i['type']=='tool_use') if anth else item['tool_calls'][0]['function']
        args = call['input'] if anth else json.loads(call['arguments'])
        assert call['name']==FUNCTION['name'] and args=={'city':'Seoul'}
        return
    txt = item[0]['text'] if anth else item['content']
    assert '\ufffd' not in txt
    if label == 'ko':
        assert '서울' in txt and '수도' in txt
    elif label == 'math':
        assert txt.strip() == '391'
    else:
        code = txt.replace('```python','').replace('```','').strip()
        want = ast.parse('def add(a,b): return a+b')
        assert ast.dump(ast.parse(code)) == ast.dump(want)


def benchmark(name):
    model = Q if name=='qwen' else D
    e = wait('idle')
    assert e['model']==model and e['loaded'] and e['preset']=='exact'
    listing = api('v1/models')
    assert listing['arch']==e['arch'] and {Q,D} <= set(listing['available_models'])
    assert listing['data'][0]['id']==model
    assert e['n_layer']*e['n_expert']==e['total_experts']
    results = []
    for anth in (False,True):
        for label,prompt,limit in CASES + [CASES[-1]]:
            body = dict(model=model, messages=[dict(role='user',content=prompt)], max_tokens=limit, temperature=0)
            if not anth:
                body['enable_thinking'] = False
            if label=='tool':
                if anth:
                    body.update(tools=[dict(name=FUNCTION['name'],description=FUNCTION['description'],
                                            input_schema=FUNCTION['parameters'])],
                                tool_choice=dict(type='tool',name=FUNCTION['name']))
                else:
                    body.update(tools=[dict(type='function',function=FUNCTION)],
                                tool_choice=dict(type='function',function=dict(name=FUNCTION['name'])))
            ans = api('v1/messages' if anth else 'v1/chat/completions',body)
            item = ans['content'] if anth else ans['choices'][0]['message']
            print(name,anth,label,item,flush=True)
            validate(label,item,anth)
            s = api('api/status')
            turn = max(s['recent_turns'],key=lambda t:t['ts'])
            row = dict(api='anthropic' if anth else 'openai',case=label,answer=item,turn=turn,
                       vram=s['gpu']['vram_used_mib'],ram=s['host']['ram_used_mib'],
                       host_cache=s['engine']['ram_actual_mib'],ssd=s['engine']['ssd_mb_tok'])
            assert turn['finish_reason'] in ('stop','tool_calls') and row['ssd']>=0
            results.append(row)
            Path('scratch_diag/s20-'+name+'.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),'utf8')
    assert all(results[i]['turn']['cached_tokens']>0 for i in [4,9])


def free():
    with socket.socket() as sock:
        assert sock.connect_ex(('127.0.0.1',8089))!=0,'8089 occupied'


def cycle(ui):
    import dashboard_live as dashboard
    dashboard.args = argparse.Namespace(isolated_edge=True)
    free()
    command = [r'eagle\.venv\Scripts\python.exe','-u','src/server.py','--standby','--model',Q,
               '--no-auto-load','--idle-unload-min','0','--snapshot-namespace','sprint20','--exit-on-stdin-eof']
    with subprocess.Popen(command,stdin=subprocess.PIPE) as server:
        try:
            wait('standby')
            try:
                api('api/model/load',dict(model='unknown'))
            except HTTPError as error:
                assert error.code==400
            else:
                raise AssertionError('unknown model accepted')
            if ui:
                dashboard.controls('multiarch')
            for name,model in [('qwen',Q),('deepseek',D)]:
                api('api/model/load',dict(model=model,preset='exact'))
                benchmark(name)
                if ui and model==Q:
                    dashboard.controls('multiarch')
                api('api/model/unload',{})
                wait('standby')
                for _ in range(20):
                    used = int(subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.used',
                                                        '--format=csv,noheader,nounits']))
                    if not used:
                        break
                    time.sleep(.5)
                print(name,'unloaded, GPU MiB',used,flush=True)
                assert not used
        finally:
            server.stdin.close()
            assert server.wait(timeout=180)==0
    free()
    print('PASS both adapters, both APIs, port free')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['qwen','deepseek','cycle'])
    parser.add_argument('--ui',action='store_true')
    args = parser.parse_args()
    if args.mode=='cycle':
        cycle(args.ui)
    else:
        benchmark(args.mode)
