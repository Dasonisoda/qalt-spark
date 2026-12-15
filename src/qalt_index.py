"""Read GGUF v3 directories in memory. No model conversion or disk index."""
import ctypes as c
import math
import struct
from pathlib import Path

# GGML type -> (elements, bytes)
BLOCK = {0:(1,4), 1:(1,2), 8:(32,34), 11:(256,110), 12:(256,144), 13:(256,176),
         14:(256,210), 16:(256,66), 17:(256,74), 18:(256,98), 20:(32,18),
         21:(256,110), 22:(256,82), 23:(256,136), 29:(256,56), 30:(1,2), 42:(64,18)}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def directory(path):
    with path.open('rb') as f:
        def number(fmt):
            return struct.unpack('<'+fmt, f.read(struct.calcsize('<'+fmt)))[0]

        def string():
            n = number('Q')
            check(n <= 16 << 20, 'oversize string')
            return f.read(n).decode()

        def value(kind, depth=0):
            if kind == 8:
                return string()
            if kind == 9:
                sub, count = number('I'), number('Q')
                check(depth < 2 and count < 1_000_000, 'oversize array')
                return [value(sub, depth+1) for _ in range(count)]
            return number('BbHhIif?xxQqd'[kind])

        check(f.read(4) == b'GGUF' and number('I') == 3, 'expected GGUF v3')
        n, m = number('Q'), number('Q')
        check(n < 100000 and m < 100000, 'oversize directory')
        md = {string(): value(number('I')) for _ in range(m)}
        tensors = {}
        for _ in range(n):
            name, rank = string(), number('I')
            check(name not in tensors and 1 <= rank <= 3, 'bad tensor descriptor')
            dims = tuple(number('Q') for _ in range(rank))
            kind, offset = number('I'), number('Q')
            block, size = BLOCK[kind]
            check(min(dims) and not dims[0] % block, name)
            tensors[name] = dims, kind, offset, math.prod(dims)//block*size
        align = md.get('general.alignment', 32)
        check(align in (32, 64, 128, 256, 4096), 'bad alignment')
        base = (f.tell()+align-1)//align*align
        return md, tensors, base


class Tensor(c.Structure):
    _fields_ = [('name', c.c_char_p), ('offset', c.c_uint64), ('size', c.c_uint64),
                ('file', c.c_int), ('kind', c.c_int), ('dims', c.c_int*3)]


class Index(c.Structure):
    _fields_ = [('paths', c.c_wchar_p*2), ('sizes', c.c_uint64*2),
                ('tensors', c.POINTER(Tensor)), ('count', c.c_int), ('pad', c.c_int),
                ('multipliers', c.c_uint64*3), ('offsets', c.c_uint32*16),
                ('moduli', c.c_uint32*16)]


def shards(config):
    return [(Path(__file__).resolve().parents[1]/p).resolve() for p in config['shards']]


def load(config):
    if config.get('arch') in GENERIC_ARCHES:
        return generic(config)
    paths = shards(config)
    check(len(paths) == 2, 'expected two shards')
    sizes = [p.stat().st_size for p in paths]
    index = Index((c.c_wchar_p*2)(*map(str, paths)), (c.c_uint64*2)(*sizes))
    entries = {}
    for i, path in enumerate(paths):
        meta, ts, start = directory(path)
        check(meta['split.no'] == i and meta['split.count'] == 2 and
              meta['split.tensors.count'] == 1224, 'wrong shard')
        if not i:
            md = meta
        end = 0
        for name, (dims, kind, offset, size) in sorted(ts.items(), key=lambda x:x[1][2]):
            check(name not in entries and end <= offset and start+offset+size <= sizes[i], name)
            end = offset+size
            entries[name] = Tensor(name.encode(), start+offset, size, i, kind, (c.c_int*3)(*dims))
    check(len(entries) == 1224 and md['general.architecture'] == 'qwen4exp' and
          md['tokenizer.ggml.pre'] == 'qwen35' and len(md['tokenizer.ggml.tokens']) == 248320,
          'unsupported Qwen variant')
    q = {k[9:]:v for k, v in md.items() if k.startswith('qwen4exp.')}
    for key, expected in {
        'context_length':262144, 'full_attention_interval':4, 'block_count':48, 'embedding_length':2560, 'expert_count':512, 'expert_used_count':10,
        'expert_feed_forward_length':640, 'expert_shared_feed_forward_length':640,
        'attention.head_count':24, 'attention.head_count_kv':2, 'attention.key_length':256,
        'attention.value_length':256, 'attention.compress_ratios':[0,0,0,4]*12,
        'attention.indexer.top_k':2048, 'attention.indexer.head_count':4,
        'attention.indexer.key_length':128, 'rope.dimension_count':64, 'rope.freq_base':1e7,
        'ssm.state_size':128, 'ssm.group_count':16, 'ssm.time_step_rank':48,
        'ssm.conv_kernel':4, 'hyper_connection.count':4, 'hyper_connection.low_rank':320,
        'ple.layers':[1], 'ple.conv_kernel':4, 'ple.ngram_size':3, 'ple.heads_per_ngram':8,
        'embedding_length_per_layer_input':160}.items():
        check(q[key] == expected, 'unsupported '+key)
    check(abs(q['attention.layer_norm_rms_epsilon']-1e-6)<1e-12, 'unsupported norm epsilon')
    index.count = len(entries)
    index.tensors = (Tensor*index.count)(*entries.values())
    index.pad = q['ple.eos_token_id']
    index.multipliers[:] = q['ple.layer_multipliers']
    index.offsets[:] = q['ple.head_offsets']
    index.moduli[:] = q['ple.head_vocab_sizes']
    return index, md


GENERIC_ARCHES = {'generic_gguf','llama','qwen2','qwen3','qwen3moe','qwen4moe','qwen35'}


class GenericIndex(c.Structure):
    _fields_ = [('base',Index), ('files',c.c_int), ('paths',c.POINTER(c.c_wchar_p)),
                ('sizes',c.POINTER(c.c_uint64))] + [
        (k,c.c_int) for k in 'layers width heads kv dim rot ffn experts top shared vocab renorm cache hybrid adjacent'.split()
    ] + [('eps',c.c_float),('theta',c.c_float)]


def generic(config):
    paths = shards(config)
    check(1 <= len(paths) <= 256, 'invalid shard count')
    sizes = [p.stat().st_size for p in paths]
    entries = {}
    for i,path in enumerate(paths):
        meta, ts, start = directory(path)
        if not i:
            md = meta
        check(meta.get('split.no',0)==i and meta.get('split.count',1)==len(paths), 'wrong shard order')
        end = 0
        for name,(dims,kind,off,size) in sorted(ts.items(),key=lambda t:t[1][2]):
            check(name not in entries and '\0' not in name and end <= off and
                  start+off+size <= sizes[i] and max(dims) <= 2**30, 'invalid tensor '+name)
            end = off+size
            entries[name] = Tensor(name.encode(),start+off,size,i,kind,(c.c_int*3)(*dims))
    check(md.get('split.tensors.count',len(entries))==len(entries), 'incomplete GGUF')
    family = md['general.architecture']
    check(family in GENERIC_ARCHES-{'generic_gguf'} and config['arch'] in ('generic_gguf',family),
          'unsupported or mismatched GGUF family '+family)
    q = {k[len(family)+1:]:v for k,v in md.items() if k.startswith(family+'.')}
    hybrid = family=='qwen35'
    layers = q['block_count']-q.get('nextn_predict_layers',0)
    width, heads = q['embedding_length'], q['attention.head_count']
    kv = q.get('attention.head_count_kv',heads)
    dim = q.get('attention.key_length',width//heads)
    rot = q.get('rope.dimension_count',dim)
    experts, top = q.get('expert_count',0), q.get('expert_used_count',0)
    ffn = q['expert_feed_forward_length' if experts else 'feed_forward_length']
    shared = q.get('expert_shared_feed_forward_length',0)
    if 'blk.0.ffn_gate_shexp.weight' in entries:
        shared = shared or entries['blk.0.ffn_gate_shexp.weight'].dims[1]
    renorm = q.get('expert_weights_norm',q.get('norm_topk_prob',family in ('qwen3moe','qwen4moe')))
    check(q.get('attention.value_length',dim)==dim and q.get('rope.scaling.type','none')=='none',
          'unsupported value length or RoPE scaling')
    if hybrid:
        check([q[k] for k in ('ssm.conv_kernel','ssm.state_size','ssm.group_count',
              'ssm.time_step_rank','ssm.inner_size','full_attention_interval')]==[4,128,16,32,4096,4]
              and not experts and not layers%4, 'unsupported Qwen35 recurrence geometry')
    # Ignore the auxiliary next-token predictor and unrelated modalities.
    keep = [t for k,t in entries.items() if k in ('token_embd.weight','output.weight','output_norm.weight')
            or k.startswith('blk.') and int(k.split('.')[1]) < layers]
    check(all(t.kind in (0,1,8,12,13,14,30) for t in keep), 'unsupported projection quantization')
    vocab = entries['token_embd.weight'].dims[1]
    check(len(md.get('tokenizer.ggml.tokens',range(vocab)))==vocab,'tokenizer size mismatch')
    fields = [layers,width,heads,kv,dim,rot,ffn,experts,top,shared,vocab]
    check(all(type(x) is int and 0 <= x <= 2**30 for x in fields), 'invalid geometry')
    result = GenericIndex()
    result.base.pad = -2303
    result.base.count = len(keep)
    result.base.tensors = (Tensor*len(keep))(*keep)
    result.files = len(paths)
    result.paths = (c.c_wchar_p*len(paths))(*map(str,paths))
    result.sizes = (c.c_uint64*len(paths))(*sizes)
    for (key,_),value in zip(result._fields_[4:],fields):
        setattr(result,key,value)
    result.renorm, result.hybrid = int(renorm), hybrid
    result.cache = {'int8':1,'f16':2,'f32':4}[config.get('kv_type','int8')]
    result.adjacent = config.get('rope_layout','neox')=='adjacent'
    result.eps = q.get('attention.layer_norm_rms_epsilon',1e-5)
    result.theta = q.get('rope.freq_base',10000.)
    return result,md
