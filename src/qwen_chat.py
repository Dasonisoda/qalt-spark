"""Qwen35 byte-level BPE and Qwen4Exp tool grammar."""
import json
import re
import uuid

import regex
from jinja2.sandbox import ImmutableSandboxedEnvironment

import text


class Tokenizer(text.BPE):
    def __init__(self, md):
        self.names = dict(enumerate(md['tokenizer.ggml.tokens']))
        self.vocab = {s:i for i,s in self.names.items()}
        self.types = md['tokenizer.ggml.token_type']
        self.rank = {tuple(pair.split(' ')):i for i,pair in enumerate(md['tokenizer.ggml.merges'])}
        visible = set(range(33,127)) | set(range(161,173)) | set(range(174,256))
        hidden = iter(range(256,512))
        self.alphabet = [chr(b if b in visible else next(hidden)) for b in range(256)]
        self.reverse = {s:i for i,s in enumerate(self.alphabet)}
        self.pats = [regex.compile(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")]


def template(md):
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    def fail(message):
        raise ValueError(message)
    env.globals['raise_exception'] = fail
    env.filters['tojson'] = lambda value, **kw: json.dumps(value, ensure_ascii=False, **kw)
    return env.from_string(md['tokenizer.chat_template'])


def calls(body, allowed, tools):
    match = re.fullmatch(r'\s*<function=([^<>]+)>(.*?)</function>\s*',body,re.S)
    if not match or match[1] not in allowed:
        raise ValueError('invalid Qwen function')
    name, body = match.groups()
    schema = next(t['function'] for t in tools if t['function']['name']==name).get('parameters',{})
    args = {}
    while body.strip():
        m = re.match(r'\s*<parameter=([^<>]+)>\n?(.*?)\n?</parameter>',body,re.S)
        if not m or m[1] in args:
            raise ValueError('invalid Qwen parameter')
        key, value = m.groups()
        kind = schema.get('properties',{}).get(key,{}).get('type')
        if kind and kind != 'string':
            value = json.loads(value)
        args[key] = value
        body = body[m.end():]
    if set(schema.get('required',[]))-args.keys():
        raise ValueError('missing Qwen argument')
    fn = dict(name=name, arguments=json.dumps(args,ensure_ascii=False,allow_nan=False))
    return [dict(id='call_'+uuid.uuid4().hex,type='function',function=fn)]
