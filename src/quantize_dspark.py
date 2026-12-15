#!/usr/bin/env python3
"""Standalone GGUF v3 quantizer: DeepSeek-V4.1-Flash-1214-DSpark -> Q8_0 dense.

Converts ``DeepSeek-V4.1-Flash-1214-DSpark.gguf`` (BF16 dense + MXFP4 routed)
into ``DeepSeek-V4.1-Flash-1214-DSpark-Q8.gguf`` (Q8_0 dense + untouched
MXFP4 routed).

Rules (must match ``src/spark.cuh`` Spark::File expectations):
  * GGUF v3 header, ALL metadata KV entries (copied as raw bytes verbatim),
    alignment (``general.alignment`` or 32) and exact tensor ordering are
    preserved.
  * MXFP4 (type 39) expert tensors stay first and are copied verbatim in
    16 MiB streaming chunks (low RAM).
  * The 25 BF16 (type 30) dense projection matrices (``fc.weight`` plus, per
    block 0..2, ``attn_kv``, ``attn_output_a/b``, ``attn_q_a/b``,
    ``ffn_gate/down/up_shexp``) are quantized BF16 -> GGML Q8_0 (type 8).
  * ``markov_w2.weight`` is quantized to Q8_0 by default (``--q8-markov``);
    ``--keep-markov-bf16`` keeps it BF16 verbatim.
  * ``markov_w1.weight`` ALWAYS stays BF16 verbatim.
  * ALL F32 (type 0) tensors are ALWAYS copied verbatim.
  * Already-Q8_0 (type 8) tensors are copied verbatim.

Q8_0 block layout (exact GGML ``block_q8_0``, matches spark.cuh:153-154):
2 bytes little-endian float16 scale ``d`` + 32 bytes int8 quants.

Only NumPy + stdlib. Run ``--self-test`` to prove correctness.
"""

import argparse
import hashlib
import os
import struct
import sys
import tempfile

import numpy as np

GGUF_MAGIC = 0x46554747  # "GGUF"
GGUF_VERSION = 3

T_F32 = 0
T_Q8_0 = 8
T_BF16 = 30
T_MXFP4 = 39

# Bytes per element/count for the tensor types we support.
_WIDTHS = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

_DENSE_SUFFIXES = (
    "attn_kv",
    "attn_output_a",
    "attn_output_b",
    "attn_q_a",
    "attn_q_b",
    "ffn_gate_shexp",
    "ffn_down_shexp",
    "ffn_up_shexp",
)
DENSE_NAMES = {"fc.weight"} | {
    "blk.%d.%s.weight" % (b, s) for b in range(3) for s in _DENSE_SUFFIXES
}
MARKOV_W1 = "markov_w1.weight"
MARKOV_W2 = "markov_w2.weight"

COS_MIN = 0.9999
SAMPLE_SLICE = 1 << 20  # 1 MiB sampled slices for > 1 GiB slabs


def align_up(n, align):
    return (n + align - 1) & ~(align - 1)


def _readn(f, n):
    b = f.read(n)
    if len(b) != n:
        raise ValueError("unexpected end of file")
    return b


def _u32(f):
    return struct.unpack("<I", _readn(f, 4))[0]


def _u64(f):
    return struct.unpack("<Q", _readn(f, 8))[0]


def _str(f):
    return _readn(f, _u64(f))


def _write_str(f, b):
    f.write(struct.pack("<Q", len(b)))
    f.write(b)


def nbytes_of(ttype, nelems):
    if ttype == T_F32:
        return 4 * nelems
    if ttype == T_Q8_0:
        if nelems % 32:
            raise ValueError("Q8_0 element count not a multiple of 32")
        return nelems // 32 * 34
    if ttype == T_BF16:
        return 2 * nelems
    if ttype == T_MXFP4:
        if nelems % 32:
            raise ValueError("MXFP4 element count not a multiple of 32")
        return nelems // 32 * 17
    raise ValueError("unsupported tensor type %d" % ttype)


def parse_gguf(path):
    """Parse GGUF v3 header; return dict with metadata raw bytes + tensors."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        hdr = _readn(f, 24)
        magic, version, n_tensors, n_kv = struct.unpack("<IIQQ", hdr)
        if magic != GGUF_MAGIC:
            raise ValueError("not a GGUF file: bad magic %#x" % magic)
        if version != GGUF_VERSION:
            raise ValueError("expected GGUF v3, got v%d" % version)
        align = 32
        for _ in range(n_kv):
            key = _str(f)
            t = _u32(f)
            if key == b"general.alignment":
                if t != 4:
                    raise ValueError("bad general.alignment type %d" % t)
                align = _u32(f)
                if align < 4 or align > 4096 or (align & (align - 1)):
                    raise ValueError("bad alignment %d" % align)
                continue
            if t == 9:  # array
                st = _u32(f)
                count = _u64(f)
                if st == 8:
                    for _ in range(count):
                        f.seek(_u64(f), os.SEEK_CUR)
                else:
                    f.seek(count * _WIDTHS[st], os.SEEK_CUR)
            elif t == 8:  # string
                f.seek(_u64(f), os.SEEK_CUR)
            else:
                f.seek(_WIDTHS[t], os.SEEK_CUR)
        meta_end = f.tell()
        f.seek(24)
        meta_raw = _readn(f, meta_end - 24)
        tensors = []
        for _ in range(n_tensors):
            name = _str(f)
            rank = _u32(f)
            if rank < 1 or rank > 4:
                raise ValueError("bad rank for tensor %r" % name)
            dims = tuple(_u64(f) for _ in range(rank))
            ttype = _u32(f)
            off = _u64(f)
            n = 1
            for d in dims:
                n *= d
            tensors.append(
                {
                    "name": name.decode("utf-8", "replace"),
                    "raw_name": name,
                    "dims": dims,
                    "n": n,
                    "type": ttype,
                    "offset": off,
                    "bytes": nbytes_of(ttype, n),
                }
            )
        data_start = align_up(f.tell(), align)
    return {
        "path": path,
        "size": size,
        "n_tensors": n_tensors,
        "n_kv": n_kv,
        "align": align,
        "meta_raw": meta_raw,
        "tensors": tensors,
        "data_start": data_start,
    }


def bf16_to_f32(u16):
    """uint16 BF16 array -> float32 array."""
    return ((u16.astype(np.uint32)) << 16).view(np.float32)


def q8_encode(x):
    """(nb, 32) float32 -> bytes of nb GGML block_q8_0 (34 bytes each)."""
    if sys.byteorder != "little":
        raise RuntimeError("little-endian host required")
    with np.errstate(all="ignore"):
        amax = np.abs(x).max(axis=1)
        d16 = (amax / np.float32(127.0)).astype(np.float16)
        df = d16.astype(np.float32)
        inv = np.zeros_like(df)
        nz = df != 0
        inv[nz] = np.float32(1.0) / df[nz]
        q = np.rint(x * inv[:, None])
        q[~np.isfinite(q)] = 0
        q = np.clip(q, -127, 127).astype(np.int8)
    nb = x.shape[0]
    out = np.empty((nb, 34), dtype=np.uint8)
    out[:, 0:2] = d16.view(np.uint8).reshape(nb, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def q8_decode(data, n):
    """Q8_0 payload bytes -> (n,) float32 array."""
    nb = n // 32
    raw = np.frombuffer(data, dtype=np.uint8).reshape(nb, 34)
    d = np.ascontiguousarray(raw[:, 0:2]).copy().view("<f2").reshape(nb)
    q = raw[:, 2:].copy().view(np.int8)
    return (d.astype(np.float32)[:, None] * q.astype(np.float32)).reshape(n)


def slab_hash(path, start, length):
    """Hash helper: full SHA-256 for small slabs, sampled slices + length
    digest for slabs > 1 GiB. Returns (hexdigest, length)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        if length <= 1 << 30:
            f.seek(start)
            remaining = length
            while remaining:
                b = f.read(min(1 << 20, remaining))
                if not b:
                    raise ValueError("truncated slab")
                h.update(b)
                remaining -= len(b)
        else:
            for pos in (start, start + length // 2, start + length - SAMPLE_SLICE):
                f.seek(pos)
                b = _readn(f, SAMPLE_SLICE)
                h.update(b)
            h.update(struct.pack("<Q", length))
    return h.hexdigest(), length


def _copy_stream(fin, fout, n, chunk):
    remaining = n
    while remaining:
        b = fin.read(min(chunk, remaining))
        if not b:
            raise ValueError("truncated tensor payload")
        fout.write(b)
        remaining -= len(b)


def quantize_file(src, dst, q8_markov=True, chunk=16 << 20, verbose=True):
    info = parse_gguf(src)
    align = info["align"]
    plan = []
    for t in info["tensors"]:
        name, ttype = t["name"], t["type"]
        if ttype == T_BF16 and (
            name in DENSE_NAMES or (q8_markov and name == MARKOV_W2)
        ):
            if t["n"] % 32:
                raise ValueError("dense tensor %s not a multiple of 32" % name)
            new_type = T_Q8_0
        else:
            new_type = ttype  # verbatim: MXFP4, F32, markov_w1, other BF16, Q8_0
        new_bytes = nbytes_of(new_type, t["n"])
        plan.append(
            {
                "name": name,
                "raw_name": t["raw_name"],
                "dims": t["dims"],
                "n": t["n"],
                "in_type": ttype,
                "in_off": t["offset"],
                "in_bytes": t["bytes"],
                "type": new_type,
                "bytes": new_bytes,
                "quantize": new_type != ttype,
            }
        )
    off = 0
    for p in plan:
        p["offset"] = off
        off += align_up(p["bytes"], align)

    log = print if verbose else (lambda *a: None)
    n_q = sum(1 for p in plan if p["quantize"])
    log(
        "quantize: %d tensors, %d to Q8_0 (markov_w2 -> %s), align %d"
        % (len(plan), n_q, "Q8_0" if q8_markov else "BF16", align)
    )
    elems_per_chunk = max(32, (chunk // 2) // 32 * 32)
    with open(src, "rb") as fin, open(dst, "wb") as fout:
        fout.write(struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION,
                               info["n_tensors"], info["n_kv"]))
        fout.write(info["meta_raw"])
        for p in plan:
            _write_str(fout, p["raw_name"])
            fout.write(struct.pack("<I", len(p["dims"])))
            for d in p["dims"]:
                fout.write(struct.pack("<Q", d))
            fout.write(struct.pack("<IQ", p["type"], p["offset"]))
        pos = fout.tell()
        target = align_up(pos, align)
        fout.write(b"\x00" * (target - pos))
        for p in plan:
            fin.seek(info["data_start"] + p["in_off"])
            if not p["quantize"]:
                _copy_stream(fin, fout, p["in_bytes"], chunk)
                log("  copy  %-42s type=%d %d bytes" % (p["name"], p["type"], p["bytes"]))
            else:
                remaining = p["n"]
                while remaining:
                    m = min(elems_per_chunk, remaining)
                    raw = _readn(fin, m * 2)
                    f32 = bf16_to_f32(
                        np.frombuffer(raw, dtype=np.uint16).copy()
                    ).reshape(-1, 32)
                    fout.write(q8_encode(f32))
                    remaining -= m
                log("  q8    %-42s %d elems -> %d bytes" % (p["name"], p["n"], p["bytes"]))
            pad = align_up(p["bytes"], align) - p["bytes"]
            if pad:
                fout.write(b"\x00" * pad)
    if verbose:
        old = info["size"]
        new = os.path.getsize(dst)
        print("wrote %s: %.3f GiB -> %.3f GiB" % (dst, old / 2.0**30, new / 2.0**30))
    return dst


def stream_cosine(src, src_start, dst, dst_start, n, chunk_elems=1 << 20):
    """Cosine similarity between BF16 (src) and Q8_0 (dst) tensor payloads."""
    chunk_elems = chunk_elems // 32 * 32
    dot = 0.0
    na = 0.0
    nb = 0.0
    with open(src, "rb") as f, open(dst, "rb") as g:
        f.seek(src_start)
        g.seek(dst_start)
        remaining = n
        while remaining:
            m = min(chunk_elems, remaining)
            a = bf16_to_f32(np.frombuffer(_readn(f, m * 2), dtype=np.uint16).copy())
            b = q8_decode(_readn(g, m // 32 * 34), m)
            a64 = a.astype(np.float64)
            b64 = b.astype(np.float64)
            dot += float((a64 * b64).sum())
            na += float((a64 * a64).sum())
            nb += float((b64 * b64).sum())
            remaining -= m
    if na == 0 and nb == 0:
        return 1.0
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na**0.5 * nb**0.5)


def verify_files(src, dst, q8_markov=True, verbose=True):
    si = parse_gguf(src)
    di = parse_gguf(dst)
    log = print if verbose else (lambda *a: None)
    assert si["n_tensors"] == di["n_tensors"], "tensor count changed"
    assert si["n_kv"] == di["n_kv"], "metadata count changed"
    assert si["meta_raw"] == di["meta_raw"], "metadata bytes changed"
    assert si["align"] == di["align"], "alignment changed"
    align = di["align"]
    assert len(si["tensors"]) == len(di["tensors"])
    # Expected output types.
    cosines = []
    mx_in = mx_out = 0
    for s, d in zip(si["tensors"], di["tensors"]):
        assert s["raw_name"] == d["raw_name"], "tensor order changed"
        assert s["dims"] == d["dims"], "shape changed for %s" % s["name"]
        if s["type"] == T_BF16 and (
            s["name"] in DENSE_NAMES or (q8_markov and s["name"] == MARKOV_W2)
        ):
            exp = T_Q8_0
        else:
            exp = s["type"]
        assert d["type"] == exp, "bad type for %s: got %d want %d" % (s["name"], d["type"], exp)
        assert d["bytes"] == nbytes_of(exp, s["n"])
        if s["type"] == T_MXFP4:
            mx_in += s["bytes"]
            mx_out += d["bytes"]
    assert mx_in == mx_out and mx_in > 0, "MXFP4 slab missing"
    # Offset chain + file size (matches Spark::File extent checks).
    end = 0
    for d in di["tensors"]:
        assert d["offset"] == end, "bad offset for %s" % d["name"]
        assert d["offset"] % align == 0, "misaligned %s" % d["name"]
        end += align_up(d["bytes"], align)
    assert di["data_start"] + end == di["size"], "bad output file size"
    log("header/tensor table OK: %d tensors, align %d, size %d"
        % (di["n_tensors"], align, di["size"]))
    # MXFP4 slab hash (input offsets start at 0; output keeps them first).
    hin, lin = slab_hash(src, si["data_start"] + si["tensors"][0]["offset"], mx_in)
    hout, lout = slab_hash(dst, di["data_start"] + di["tensors"][0]["offset"], mx_out)
    assert lin == lout, "MXFP4 byte count changed"
    assert hin == hout, "MXFP4 slab hash mismatch"
    log("MXFP4 slab OK: %d bytes sha256=%s%s"
        % (lin, hin[:16], "..." if lin > (1 << 30) else ""))
    # Verbatim payloads must be bit-identical (streaming full compare,
    # except huge MXFP4 slabs already covered by the slab hash above).
    with open(src, "rb") as f, open(dst, "rb") as g:
        for s, d in zip(si["tensors"], di["tensors"]):
            if d["type"] != s["type"]:
                continue  # quantized; checked via cosine below
            if s["bytes"] > (1 << 30):
                continue
            f.seek(si["data_start"] + s["offset"])
            g.seek(di["data_start"] + d["offset"])
            remaining = s["bytes"]
            while remaining:
                b = _readn(f, min(1 << 20, remaining))
                c = _readn(g, len(b))
                assert b == c, "verbatim payload changed: %s" % s["name"]
                remaining -= len(b)
    log("verbatim payloads OK")
    # Q8_0 quality: dequantize and compare against original BF16.
    for s, d in zip(si["tensors"], di["tensors"]):
        if not (s["type"] == T_BF16 and d["type"] == T_Q8_0):
            continue
        c = stream_cosine(src, si["data_start"] + s["offset"],
                          dst, di["data_start"] + d["offset"], s["n"])
        cosines.append((s["name"], c))
        log("  cos(%s) = %.7f" % (s["name"], c))
    assert cosines, "no Q8_0 tensors found"
    worst = min(c for _, c in cosines)
    mean = sum(c for _, c in cosines) / len(cosines)
    log("cosine: min=%.7f mean=%.7f (need > %.4f)" % (worst, mean, COS_MIN))
    assert worst > COS_MIN, "Q8_0 quality below threshold"
    return {"min_cosine": worst, "mean_cosine": mean, "mx_bytes": mx_in}


# ------------------------------- self-test -------------------------------

def _f32_to_bf16(a):
    return (a.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)


def write_test_gguf(path, seed=1234):
    rng = np.random.default_rng(seed)
    align = 32
    kvs = [
        (b"general.alignment", 4, struct.pack("<I", align)),
        (b"general.name", 8, b"dspark-quantizer-selftest"),
        (b"general.count", 5, struct.pack("<i", 7)),
        (b"tokenizer.list", 9, (8, [b"hello", b"world", b"\xe2\x9c\x93"])),
        (b"general.frac", 6, struct.pack("<f", 0.5)),
    ]
    tensors = []
    mx_n = 64 * 32 * 2
    mx = rng.integers(0, 256, size=mx_n // 32 * 17).astype(np.uint8).tobytes()
    tensors.append(("blk.0.ffn_gate_exps.weight", (64, 32, 2), T_MXFP4, mx))

    def bf16_tensor(name, shape, scale=1.0, zero_first_block=False):
        a = (rng.standard_normal(shape) * scale).astype(np.float32)
        if zero_first_block:
            a.flat[:32] = 0.0
        return (name, shape, T_BF16, _f32_to_bf16(a).tobytes())

    tensors.append(bf16_tensor("fc.weight", (128, 64), zero_first_block=True))
    tensors.append(bf16_tensor("blk.0.attn_kv.weight", (64, 64)))
    tensors.append(bf16_tensor("blk.2.ffn_up_shexp.weight", (96, 64), scale=0.25))
    tensors.append(bf16_tensor(MARKOV_W1, (64, 128)))
    tensors.append(bf16_tensor(MARKOV_W2, (64, 128), scale=2.0))
    tensors.append(bf16_tensor("extra_bias.weight", (64, 32)))  # must stay BF16
    q = np.clip(rng.integers(-120, 120, size=(64 * 64 // 32, 32)).astype(np.int16),
                -127, 127).astype(np.int8)
    qpayload = np.empty((64 * 64 // 32, 34), np.uint8)
    d16 = (np.abs(rng.standard_normal(64 * 64 // 32)) + 0.01).astype(np.float16)
    qpayload[:, 0:2] = d16.view(np.uint8).reshape(-1, 2)
    qpayload[:, 2:] = q.view(np.uint8)
    tensors.append(("already_q8.weight", (64, 64), T_Q8_0, qpayload.tobytes()))
    f32 = (rng.standard_normal(64) * 0.1).astype(np.float32)
    tensors.append(("enc.output_norm.weight", (64,), T_F32, f32.tobytes()))
    # Unaligned 12-byte tensor (matches real blk.*.hc_*_scale.weight dims=(3,))
    scale3 = rng.standard_normal(3).astype(np.float32)
    tensors.append(("blk.0.hc_attn_scale.weight", (3,), T_F32, scale3.tobytes()))
    tensors.append(("blk.0.hc_ffn_base.weight", (24,), T_F32, rng.standard_normal(24).astype(np.float32).tobytes()))

    with open(path, "wb") as f:
        f.write(struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION,
                            len(tensors), len(kvs)))
        for key, t, v in kvs:
            _write_str(f, key)
            f.write(struct.pack("<I", t))
            if t == 9:
                st, items = v
                f.write(struct.pack("<IQ", st, len(items)))
                for it in items:
                    _write_str(f, it)
            elif t == 8:
                _write_str(f, v)
            else:
                f.write(v)
        off = 0
        for name, shape, ttype, payload in tensors:
            n = 1
            for d in shape:
                n *= d
            assert len(payload) == nbytes_of(ttype, n), name
            _write_str(f, name.encode())
            f.write(struct.pack("<I", len(shape)))
            for d in shape:
                f.write(struct.pack("<Q", d))
            f.write(struct.pack("<IQ", ttype, off))
            off += align_up(len(payload), align)
        f.write(b"\x00" * (align_up(f.tell(), align) - f.tell()))
        for _, _, _, payload in tensors:
            f.write(payload)
            pad = align_up(len(payload), align) - len(payload)
            if pad:
                f.write(b"\x00" * pad)
    return path


def run_self_test():
    tmp = tempfile.mkdtemp(prefix="dspark_qtest_")
    src = os.path.join(tmp, "in.gguf")
    out1 = os.path.join(tmp, "out_q8.gguf")
    out2 = os.path.join(tmp, "out_keep.gguf")
    try:
        write_test_gguf(src)
        print("self-test input: %d bytes" % os.path.getsize(src))
        # Default: markov_w2 -> Q8_0.
        quantize_file(src, out1, q8_markov=True, verbose=False)
        d1 = parse_gguf(out1)
        t1 = {t["name"]: t["type"] for t in d1["tensors"]}
        assert t1[MARKOV_W2] == T_Q8_0, "markov_w2 should be Q8_0 by default"
        assert t1[MARKOV_W1] == T_BF16, "markov_w1 must stay BF16"
        assert t1["extra_bias.weight"] == T_BF16, "non-dense BF16 must stay BF16"
        assert t1["already_q8.weight"] == T_Q8_0
        assert t1["blk.0.ffn_gate_exps.weight"] == T_MXFP4
        r1 = verify_files(src, out1, q8_markov=True, verbose=True)
        # Keep flag: markov_w2 stays BF16.
        quantize_file(src, out2, q8_markov=False, verbose=False)
        d2 = parse_gguf(out2)
        t2 = {t["name"]: t["type"] for t in d2["tensors"]}
        assert t2[MARKOV_W2] == T_BF16, "--keep-markov-bf16 broken"
        s2 = {t["name"]: t for t in parse_gguf(src)["tensors"]}
        with open(src, "rb") as f, open(out2, "rb") as g:
            si = parse_gguf(src)
            s = s2[MARKOV_W2]
            o = {t["name"]: t for t in d2["tensors"]}[MARKOV_W2]
            f.seek(si["data_start"] + s["offset"])
            g.seek(d2["data_start"] + o["offset"])
            assert f.read(s["bytes"]) == g.read(o["bytes"]), "markov_w2 bytes changed"
        r2 = verify_files(src, out2, q8_markov=False, verbose=False)
        print("self-test PASS: default min_cos=%.7f keep-bf16 min_cos=%.7f"
              % (r1["min_cosine"], r2["min_cosine"]))
    finally:
        for p in (src, out1, out2):
            if os.path.exists(p):
                os.remove(p)
        os.rmdir(tmp)


def main(argv=None):
    ap = argparse.ArgumentParser(description="DSpark GGUF v3 BF16->Q8_0 quantizer")
    ap.add_argument("input", nargs="?", help="input .gguf (BF16 dense + MXFP4)")
    ap.add_argument("output", nargs="?", help="output .gguf (Q8_0 dense + MXFP4)")
    ap.add_argument("--q8-markov", dest="q8_markov", action="store_true", default=True,
                    help="quantize markov_w2.weight to Q8_0 (default)")
    ap.add_argument("--keep-markov-bf16", dest="q8_markov", action="store_false",
                    help="keep markov_w2.weight as BF16")
    ap.add_argument("--verify", dest="verify", action="store_true", default=True,
                    help="verify output after writing (default ON)")
    ap.add_argument("--no-verify", dest="verify", action="store_false",
                    help="skip verification")
    ap.add_argument("--self-test", action="store_true",
                    help="run built-in synthetic round-trip test")
    ap.add_argument("--chunk-mib", type=int, default=16,
                    help="streaming chunk size in MiB (default 16)")
    args = ap.parse_args(argv)
    if args.self_test:
        run_self_test()
        return 0
    if not args.input or not args.output:
        ap.error("input and output are required (or use --self-test)")
    quantize_file(args.input, args.output, q8_markov=args.q8_markov,
                  chunk=args.chunk_mib << 20, verbose=True)
    if args.verify:
        r = verify_files(args.input, args.output, q8_markov=args.q8_markov, verbose=True)
        print("VERIFY OK: min_cosine=%.7f mean_cosine=%.7f mxfp4_bytes=%d"
              % (r["min_cosine"], r["mean_cosine"], r["mx_bytes"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
