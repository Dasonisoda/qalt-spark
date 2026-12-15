"""Rank experts using only audited, non-validation general training sequences."""
import ctypes as c
import hashlib
import json
import os
import struct
import sys
import text

SHA = '450e066b93ee5570e6f297450cddff2be6c86d31fe3b0922a4d23d03dccee020'
ROOT = text.ROOT
COUNT = 40 * 384
IS_WINDOWS = sys.platform == "win32" or os.name == "nt"
CORE_LIB_NAME = "v5090_core.dll" if IS_WINDOWS else "libv5090_core.so"

def training():
    raw = (ROOT/'eagle/corpus_general.jsonl').read_bytes()
    meta = json.loads((ROOT/'eagle/training.json').read_bytes())
    if hashlib.sha256(raw).hexdigest() != SHA or SHA != meta['corpus_sha']:
        raise ValueError('need audited general corpus')
    docs = list(map(json.loads, raw.splitlines()))
    for domain in ('ko', 'python', 'math'):
        pool = [i for i, doc in enumerate(docs)
                if doc['domain'] == domain and i not in meta['val_sequences']]
        for j in range(4):
            i = pool[len(pool)*j//4]
            yield i, docs[i]

def main():
    text.MODEL = text.BASE_MODEL.replace('IQ1_M', 'IQ2_XS')
    text.PACK = ROOT/'models'/text.MODEL
    tok = text.BPE()
    env = dict(TC_ROOMY='1', TC_RAM_MIB='40960', TC_PAGE_MIB='10240', TC_PREFILL='8')
    text.validate(env, False)
    for key in list(os.environ):
        if key.startswith('TC_'):
            del os.environ[key]
    os.environ.update(env)
    lib = c.CDLL(str(ROOT/'bin'/CORE_LIB_NAME))
    P, I, S = c.c_void_p, c.c_int, c.c_char_p
    for name, ret, args in [
            ('decoder_open_ctx', P, [S,S,I,S,I]), ('decoder_close', None, [P]),
            ('decoder_step', I, [P,I,I,P]), ('decoder_reset', I, [P]),
            ('decoder_window', I, [P,P,I,I,P,P,P]), ('twin_error', S, [])]:
        f = getattr(lib, name)
        f.argtypes, f.restype = args, ret
    def check(ok):
        if not ok:
            raise RuntimeError(lib.twin_error())
    model = lib.decoder_open_ctx(env['TC_MODEL_DIR'].encode(), env['TC_AUX_DIR'].encode(), 18432, b'', 65536)
    check(model)
    counts = [0]*COUNT
    reports = c.create_string_buffer(88*40*8)
    total = 0
    try:
        for i, doc in training():
            check(lib.decoder_reset(model) == 0)
            ids = (tok.prompt(doc['question']) + tok.prompt(doc['answer'])[2:-2])[:129]
            print(i, doc['domain'], len(ids), flush=True)
            at = 0
            while at < len(ids):
                part = ids[at:at+(8 if at else 1)]
                n = len(part)
                if n == 1:
                    check(lib.decoder_step(model, part[0], 0, reports) == -2)
                else:
                    check(lib.decoder_window(model, (I*n)(*part), n, 0, (I*8)(), reports, (c.c_uint64*3)()) == n)
                for row in range(n*40):
                    for expert in struct.unpack_from('<6i', reports, row*88):
                        counts[row%40*384 + expert] += 1
                at += n
            total += at
    finally:
        lib.decoder_close(model)
    order = sorted(range(COUNT), key=lambda i: (-counts[i], i))
    data = b'HOT1' + bytes.fromhex(SHA) + struct.pack('<15360H', *order)
    path = ROOT/'models/hot_experts_general.bin'
    with path.open('xb') as output:
        output.write(data)
    print(total, sum(counts), hashlib.sha256(data).hexdigest())

if __name__ == '__main__':
    main()
