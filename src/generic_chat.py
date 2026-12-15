"""Text-only GGUF chat. Use the model's vocabulary, merge ranks and sandboxed template."""
import json
import re
import time
import uuid
import regex
import qwen_chat


class SentencePiece:
    """Llama SentencePiece BPE uses scored pairs and UTF-8 byte fallback."""
    def __init__(self, md):
        self.names = dict(enumerate(md['tokenizer.ggml.tokens']))
        self.types = md['tokenizer.ggml.token_type']
        self.vocab = {s:i for i,s in self.names.items()}
        self.rank = {}
        for i,(s,score) in enumerate(zip(self.names.values(),md['tokenizer.ggml.scores'],strict=True)):
            if self.types[i]==1:
                for j in range(1,len(s)):
                    if s[:j] in self.vocab and s[j:] in self.vocab:
                        self.rank[s[:j],s[j:]] = -score

    def encode(self, text):
        seq = text.replace(' ','\u2581')
        pieces = []
        for s in seq:
            if s in self.vocab:
                pieces.append(s)
            else:
                pieces.extend(f"<0x{v:02X}>" for v in s.encode())
        from text import BPE
        return BPE._long_piece(self,pieces)

    def raw(self, i):
        s = self.names[i]
        if self.types[i]==6:
            return bytes([int(s[3:5],16)])
        return s.replace('▁',' ').encode()


def build(md):
    model = md['tokenizer.ggml.model']
    if model=='llama':
        bpe = SentencePiece(md)
    elif model=='gpt2':
        bpe = qwen_chat.Tokenizer(md)
        if md.get('tokenizer.ggml.pre','').startswith('llama'):
            bpe.pats = [regex.compile(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")]
    else:
        raise ValueError('unsupported GGUF tokenizer '+model)
    source = md.get('tokenizer.chat_template')
    if not source:
        if '<|im_start|>' not in bpe.vocab:
            raise ValueError('missing GGUF chat template')
        source = "{% for m in messages %}{{'<|im_start|>'+m.role+'\\n'+m.content+'<|im_end|>\\n'}}{% endfor %}{{'<|im_start|>assistant\\n'}}"
    source = re.sub(r'{%-?\s*(end)?generation\s*-?%}', '', source)
    template = qwen_chat.template({'tokenizer.chat_template':source})
    bos = md.get('tokenizer.ggml.bos_token_id')
    eos = md['tokenizer.ggml.eos_token_id']
    template.globals.update(bos_token=bpe.names.get(bos,''),eos_token=bpe.names[eos],
                            strftime_now=lambda fmt:time.strftime(fmt))
    return bpe,template,'<function=' in source


def calls(body, allowed, tools):
    if not body.lstrip().startswith('{'):
        return qwen_chat.calls(body,allowed,tools)
    value = json.loads(body)
    name = value.get('name')
    if not isinstance(name,str):
        raise ValueError('invalid JSON tool name')
    args = value.get('arguments',value.get('parameters',{}))
    if isinstance(args,str):
        args = json.loads(args)
    if name not in allowed or not isinstance(args,dict):
        raise ValueError('invalid JSON tool call')
    schema = next(t['function'] for t in tools if t['function']['name']==name).get('parameters',{})
    if set(schema.get('required',[]))-args.keys():
        raise ValueError('missing tool argument')
    fn = dict(name=name,arguments=json.dumps(args,ensure_ascii=False,allow_nan=False))
    return [dict(id='call_'+uuid.uuid4().hex,type='function',function=fn)]
