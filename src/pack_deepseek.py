"""GGUF -> QALT. Inputs are read-only. Publish model.json last."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile

from qalt_config import ROOT
from qalt_index import check, directory

sys.path.insert(0, str(ROOT))
from pack_iq2 import cuts, layout
from rebuild import hashfile, order

TABLE = 'per_layer_token_embd.weight'
CHUNK = 16 << 20


def stamp(path):
    s = path.stat()
    return dict(name=str(path), size=s.st_size, mtime_ns=s.st_mtime_ns)


def inspect(folder):
    paths = sorted(folder.glob('*-?????-of-00007.gguf'))
    check(len(paths) == 7, 'need all seven shards in one directory')
    prefix = paths[0].name.rsplit('-', 3)[0]
    entries = {}
    for i, path in enumerate(paths):
        check(path.name == f'{prefix}-{i+1:05}-of-00007.gguf', 'mixed shard set')
        md, tensors, start = directory(path)
        if not i:
            meta = md
            check(md['general.architecture'] == 'deepseek41', 'expected deepseek41')
        check(md['split.no'] == i and md['split.count'] == 7 and
              md['split.tensors.count'] == meta['split.tensors.count'], 'split metadata mismatch')
        end = 0
        length = path.stat().st_size
        for name, (shape, kind, rel, size) in sorted(tensors.items(), key=lambda item:item[1][2]):
            check(name not in entries and end <= rel and start+rel+size <= length,
                  'duplicate, overlapping or truncated tensor '+name)
            entries[name] = name, kind, shape, path, start+rel, size
            end = rel+size
    check(len(entries) == meta['split.tensors.count'] and TABLE in entries, 'incomplete directory')
    _, kind, shape, path, offset, size = entries.pop(TABLE)
    check(kind in (11,20) and len(shape)==2 and shape[0]==256, 'unsupported Engram')
    eg = dict(**stamp(path), kind=kind, rows=shape[1], offset=offset, bytes=size)
    q = {k.removeprefix('deepseek41.'): v for k,v in meta.items() if k.startswith('deepseek41.')}
    layers, experts = q['block_count'], q['expert_count']
    d, h = q['embedding_length'], q['expert_feed_forward_length']
    check(min(layers,experts,d,h)>0, 'empty network')
    # The pack format is dimensioned, but only the full 40-layer layout can
    # be opened by the current native engine. Reject incompatible full packs
    # before doing any large output I/O.
    if layers==40 or experts==384 or d==5120:
        check((layers,experts,d,h,q['expert_used_count'],len(entries))==(40,384,5120,2304,6,1042),
              'incompatible native DeepSeek layout')
        check(len(meta['tokenizer.ggml.tokens'])==129280 and meta['tokenizer.ggml.bos_token_id']==0
              and meta['tokenizer.ggml.eos_token_id']==1 and meta['tokenizer.ggml.pre'] in ('joyai-llm','deepseek3')
              and meta['tokenizer.chat_template'], 'incompatible tokenizer')
        for key, target in [('rope.dimension_count',64),('rope.freq_base',10000),
                            ('attention.compress_rope_freq_base',160000),('rope.scaling.factor',16),
                            ('rope.scaling.original_context_length',65536)]:
            check(q[key]==target, 'incompatible '+key)
        for role in ('token_embd','output'):
            check(entries[role+'.weight'][1:3]==(13,(d,129280)), 'invalid '+role)
        for i in range(layers):
            router = entries[f'blk.{i}.ffn_gate_inp.weight']
            check(router[1] in (0,30) and router[2]==(d,experts), 'unsupported router')
            for role in ('gate','up','down'):
                shape = (h,d) if role=='down' else (d,h)
                check(entries[f'blk.{i}.ffn_{role}_shexp.weight'][1:3]==(13,shape), 'invalid shared expert')
    groups = []
    for i in range(layers):
        group = [entries[f'blk.{i}.ffn_{role}_exps.weight'] for role in ('gate','up','down')]
        for j, (name, typ, dims, *_) in enumerate(group):
            check(dims == ((h,d,experts) if j==2 else (d,h,experts)) and typ in (16,17,29), name)
        check(group[0][1] == group[1][1], 'mixed gate/up')
        groups.append(group)
    check(sum('_exps.' in key for key in entries)==layers*3, 'unexpected routed tensors')
    return paths, meta, eg, sorted(entries.values(), key=order), groups


def metadata(md, rows):
    q = {k.removeprefix('deepseek41.'): v for k,v in md.items() if k.startswith('deepseek41.')}
    ids, mult = q['engram.token_map'], q['ple.layer_multipliers']
    primes, offsets = q['ple.head_vocab_sizes'], q['ple.head_offsets']
    check(len(ids)==len(md['tokenizer.ggml.tokens']) and len(mult)==8 and
          len(primes)==len(offsets)==48 and q['ple.layers']==[1,14] and q['ple.ngram_size']==4 and
          q['ple.heads_per_ngram']==8 and q['engram.pad_token_id']==2 and
          q['embedding_length_per_layer_input']==256, 'unexpected Engram metadata')
    cursor = 0
    for size, start in zip(primes, offsets):
        check(size>0 and start==cursor, 'non-contiguous Engram heads')
        cursor += size
    check(cursor==rows, 'Engram size mismatch')
    # DSE1 uses offsets relative to the beginning of each of the two layers.
    local = offsets[:24]+[v-offsets[24] for v in offsets[24:]]
    return struct.pack(f'<4s6I{len(ids)}i8Q48Q48Q',b'DSE1',len(ids),2,4,8,256,2,
                       *ids,*mult,*primes,*local)


def tokenizer(md, dest):
    tok = {k.removeprefix('tokenizer.ggml.'):v for k,v in md.items() if k.startswith('tokenizer.ggml.')}
    vocab = {v:i for i,v in enumerate(tok['tokens'])}
    check(len(vocab)==len(tok['tokens'])==len(tok['token_type']), 'invalid tokenizer')
    info = dict(pre=tok['pre'],special_ids=dict(bos=tok['bos_token_id'],eos=tok['eos_token_id'],
                                              pad=tok['padding_token_id']))
    dest.mkdir()
    for name, data in [('vocab',vocab),('token_type',tok['token_type']),('tokenizer',info)]:
        (dest/(name+'.json')).write_text(json.dumps(data,ensure_ascii=False),'utf8')
    (dest/'merges.txt').write_bytes(('\n'.join(tok['merges'])+'\n').encode())
    (dest/'chat_template.jinja').write_bytes(md['tokenizer.chat_template'].encode())


def core(dest, entries, layers, experts):
    offset = 256 << 10
    header = bytearray(struct.pack('<8sIIII',b'5090V24\0',1,len(entries),layers,experts))
    with dest.open('xb') as out:
        for name, kind, shape, source, start, size in entries:
            remote = '_exps.' in name
            n = size
            extent = n if remote else (n+31)&-32
            key = name.encode()
            header += struct.pack('<Q',len(key))+key+struct.pack('<IIIIQQ',kind,
                        len(shape),int(remote),0,0 if remote else offset,extent)
            header += struct.pack('<'+'Q'*len(shape),*shape)
            if remote:
                continue
            out.seek(offset)
            with source.open('rb') as f:
                f.seek(start)
                while size:
                    data = f.read(min(size,CHUNK))
                    if not data:
                        raise EOFError(name)
                    size -= len(data)
                    out.write(data)
            out.write(bytes(extent-n))
            offset = (offset+extent+4095)&-4096
        check(len(header)<=256<<10, 'core directory overflow')
        out.seek(0)
        out.write(header)
        out.flush()
        os.fsync(out.fileno())
    return dict(header_bytes=len(header), header_sha256=hashlib.sha256(header).hexdigest(),
                core_bytes=dest.stat().st_size, core_mtime=dest.stat().st_mtime_ns)


def geometry(group, count, ratio):
    sizes = [e[-1]//count for e in group]
    offsets, total, _ = layout(sizes,50)
    return sizes, offsets, total, cuts(total,ratio)


def write_layer(group, count, ratio, outputs, hashes, pool):
    sizes, offsets, total, pieces = geometry(group,count,ratio)
    data = memoryview(bytearray(total))
    def send(i, part):
        hashes[i].update(part)
        if outputs[i].write(part)!=len(part):
            raise IOError('short stripe write')
    with ExitStack() as stack:
        streams = []
        for _,_,_,path,offset,_ in group:
            stream = stack.enter_context(path.open('rb',buffering=0))
            stream.seek(offset)
            streams.append(stream)
        pending = []
        for _ in range(count):
            for f,off,size in zip(streams,offsets,sizes):
                if f.readinto(data[off:off+size])!=size:
                    raise EOFError('short expert')
            for task in pending:
                task.result()
            # Immutable copies let the next three reads overlap both writes.
            pending = [pool.submit(send,i,bytes(data[a:b])) for i,(a,b) in enumerate(pieces)]
        for task in pending:
            task.result()
        for out in outputs:
            os.fsync(out.fileno())


def checkpoint(path, state):
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        f.write(json.dumps(state,indent=2).encode())
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name,path)


def prefix_hash(path, length):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        while length:
            data = f.read(min(length,CHUNK))
            if not data:
                raise EOFError(path)
            digest.update(data)
            length -= len(data)
    return digest


def pack(folder, a, b, ratio):
    folder, a, b = [p.resolve() for p in (folder,a,b)]
    check(all(not p.is_relative_to(folder) for p in (a,b)), 'output inside input directory')
    # Single-NVMe: --out-a and --out-b may share one folder/filesystem.
    # The two stripe files have distinct names, so one directory is safe.
    paths, md, eg, entries, groups = inspect(folder)
    dse = metadata(md,eg['rows'])
    layers, count = len(groups), md['deepseek41.expert_count']
    check(len(ratio)==2 and min(ratio)>0 and sum(ratio)==100, 'expected positive A:B percentages')
    expected = [0,0]
    boundaries = [expected.copy()]
    for group in groups:
        for i,(lo,hi) in enumerate(geometry(group,count,ratio)[3]):
            expected[i] += (hi-lo)*count
        boundaries.append(expected.copy())
    stripes = [a/'base.experts-a.5090v24',b/'base.experts-b.5090v24']
    identity = dict(version=1, inputs=list(map(stamp,paths)), ratio=ratio, stripes=list(map(str,stripes)))
    journal, manifest = b/'.pack-progress.json', b/'model.json'
    check(not manifest.exists(), 'pack already published')
    for dest in (a,b):
        dest.mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        # An OS lock is released even if interrupted during a multi-GB layer.
        lock = stack.enter_context((b/'.pack.lock').open('ab'))
        lock.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check(not manifest.exists(), 'pack already published')
        if journal.exists():
            state = json.loads(journal.read_bytes())
            check(state['identity']==identity, 'inputs or layout changed since interruption')
            check(0<=state['layer']<=layers and boundaries[state['layer']]==state['lengths'],
                  'invalid stripe checkpoint')
        else:
            check(not any(p.exists() for p in stripes+[b/'base.5090v24',b/'engram.bin',b/'tokenizer']),
                  'refusing to overwrite existing files')
            for path in stripes:
                with path.open('xb'):
                    pass
            state = dict(identity=identity, layer=0, lengths=[0,0],
                         files=[p.stat().st_ino for p in stripes], hashes=[hashlib.sha256().hexdigest()]*2)
            checkpoint(journal,state)
        needed = {}
        for i,path in enumerate(stripes):
            st = path.stat()
            check(st.st_nlink==1 and st.st_ino==state['files'][i] and not path.is_symlink(),
                  'stripe was replaced or linked')
            volume = path.anchor
            needed[volume] = needed.get(volume,0)+expected[i]-state['lengths'][i]
        needed[b.anchor] += sum(e[-1]+4096 for e in entries if '_exps.' not in e[0])+(32<<20)
        for volume,size in needed.items():
            check(shutil.disk_usage(volume).free>=size,f'{volume} needs {size:,} free bytes')
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=2))
        hashes = list(pool.map(prefix_hash,stripes,state['lengths']))
        check([h.hexdigest() for h in hashes]==state['hashes'], 'damaged completed stripes')
        outputs = []
        for path,n in zip(stripes,state['lengths']):
            out = stack.enter_context(path.open('r+b',buffering=0))
            out.truncate(n)
            out.seek(n)
            outputs.append(out)
        for i in range(state['layer'],layers):
            write_layer(groups[i],count,ratio,outputs,hashes,pool)
            state.update(layer=i+1,lengths=[f.tell() for f in outputs],hashes=[h.hexdigest() for h in hashes])
            checkpoint(journal,state)
            print(f'layer {i+1}/{layers} committed',flush=True)
        for out in outputs:
            out.close()
        check(state['lengths']==expected, 'incorrect stripe size')
        actual = list(pool.map(hashfile,stripes))
        check(actual==state['hashes'], 'stripe readback mismatch')
        external = dict(engram=eg)
        for i,p in enumerate(stripes):
            external[f'stripe{i}'] = dict(**stamp(p),sha256=actual[i])
        # A failed finalization can be replayed from the last stripe checkpoint.
        with tempfile.TemporaryDirectory(dir=b) as temp:
            work = Path(temp)
            details = core(work/'base.5090v24',entries,layers,count)
            (work/'engram.bin').write_bytes(dse)
            tokenizer(md,work/'tokenizer')
            check(identity['inputs']==list(map(stamp,paths)), 'input changed while packing')
            digests = {}
            for f in work.rglob('*'):
                if not f.is_file():
                    continue
                rel = f.relative_to(work)
                target = b/rel
                check(target.resolve().is_relative_to(b), 'unsafe destination')
                target.parent.mkdir(exist_ok=True)
                digest = digests[str(rel)] = hashfile(f)
                if target.exists():
                    check(hashfile(target)==digest, 'existing file differs: '+str(rel))
                else:
                    f.rename(target)
            details['core_mtime'] = (b/'base.5090v24').stat().st_mtime_ns
        config = dict(model='base',architecture='deepseek41',extension='.5090v24',format=1,
                      original=identity['inputs'],experts=layers*count,top_k=md['deepseek41.expert_used_count'],
                      context=512,stripe_percentages=ratio,stripe_a_percent=ratio[0],
                      external=external,sha256=digests,**details)
        checkpoint(manifest,config)
        print(manifest, 'experts',layers*count,'stripe bytes',expected,'Engram',eg)


def main(args):
    p = argparse.ArgumentParser(prog='qalt_pack.py pack-deepseek',description=__doc__)
    for flag in ('--shards','--out-a','--out-b'):
        p.add_argument(flag,required=False,type=Path)
    p.add_argument('--single-drive',action='store_true',
                   help='single-NVMe mode: reuse --out-a for both stripes (defaults --ratio to 50:50)')
    p.add_argument('--ratio',default=None)
    opts = p.parse_args(args)
    try:
        if opts.single_drive:
            if not opts.shards or not (opts.out_a or opts.out_b):
                p.error('--single-drive needs --shards and --out-a (or --out-b)')
            single = opts.out_a or opts.out_b
            opts.out_a = opts.out_b = single
        if not opts.shards or not opts.out_a or not opts.out_b:
            p.error('--shards, --out-a and --out-b are required (or use --single-drive)')
        ratio = opts.ratio if opts.ratio is not None else ('50:50' if opts.single_drive else '61:39')
        pack(opts.shards,opts.out_a,opts.out_b,list(map(int,ratio.split(':'))))
    except (ValueError,KeyError,EOFError,OSError,struct.error) as exc:
        p.error(str(exc))
