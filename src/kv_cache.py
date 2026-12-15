"""Target KV timelines. All mutations run under the server's decoder lock."""
import ctypes as c
import hashlib
import json
import math
import os
import re
import struct
import time
from array import array
from dataclasses import dataclass, field

MIB = 1 << 20
MAX_SLOTS = 3
MAX_BODY = 2064 * MIB
MAX_QWEN_BODY = 4 * 1024 * MIB
MAGIC = b"QALTKV01"
HEADER = struct.Struct("<8sI")
NATIVE = struct.Struct("<6I")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def lcp(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


def validate_body(data, ids, ctx):
    magic, version, _, size, count, floor = NATIVE.unpack_from(data)
    if ((magic, version, size, count) != (0x544c4151, 1, ctx, len(ids)) or
            floor > count or count - floor > 16 or
            data[NATIVE.size:NATIVE.size+4*count] != ids.tobytes()):
        raise ValueError("inconsistent KV body")


class HostBuffer:
    """Reusable DMA destination, sized for the active architecture."""
    def __init__(self, lib):
        self.lib = lib
        self.limit = getattr(lib,"kv_limit",MAX_BODY)
        self.capacity = self.size = 0
        self.ptr = None

    def close(self):
        if self.ptr:
            self.lib.decoder_host_free(self.ptr)
        self.ptr = None
        self.capacity = self.size = 0

    def reserve(self, size):
        if not 0 < size <= self.limit:
            raise ValueError("invalid KV size")
        if size > self.capacity:
            self.close()
            self.capacity = min(self.limit, max(16*MIB, size))
            self.ptr = self.lib.decoder_host_alloc(self.capacity)
            if not self.ptr:
                self.capacity = 0
                raise MemoryError("KV host allocation failed")
        self.size = size
        return memoryview((c.c_ubyte * size).from_address(self.ptr)).cast("B")

    def export(self, engine):
        n = self.lib.decoder_kv_export_size(engine.ptr)
        engine.check(n)
        view = self.reserve(n)
        engine.check(self.lib.decoder_kv_export(engine.ptr, self.ptr, n) == 0)
        return view

    def restore(self, engine):
        engine.check(self.lib.decoder_kv_import(engine.ptr, self.ptr, self.size) == 0)


class Snapshots:
    """Index metadata and token IDs only. Never deserialize executable objects."""
    def __init__(self, root, quant, ctx, tag, vocab=None):
        self.vocab = vocab or (248320 if quant=="IQ3_XXS" else 129280)
        self.limit = MAX_QWEN_BODY if vocab or quant=="IQ3_XXS" else MAX_BODY
        self.root = root
        self.compat = dict(magic=MAGIC.decode(), version=2, quant=quant, ctx=ctx, compatibility=tag)
        self.entries = {}
        for path in root.glob("*.qkv"):
            if not re.fullmatch(r"[0-9a-f]{32}", path.stem) or path.is_symlink():
                continue
            try:
                entry = self.read_header(path)
                if all(entry[0].get(k) == v for k, v in self.compat.items()):
                    self.entries[path.stem] = entry
            except (OSError, ValueError, KeyError, TypeError, struct.error, OverflowError, RecursionError):
                continue
        self.prune()

    def read_header(self, path):
        with path.open("rb") as f:
            magic, length = HEADER.unpack(f.read(HEADER.size))
            if magic != MAGIC or not 0 < length <= 4096:
                raise ValueError("bad snapshot magic")
            m = json.loads(f.read(length))
            n, size = m["token_count"], m["bytes"]
            if not (type(n) is int and 1 <= n <= 1048576 and type(size) is int and
                    NATIVE.size+4*n <= size <= self.limit and type(m["created_ts"]) in (int, float)
                    and math.isfinite(m["created_ts"]) and m["created_ts"] > 0
                    and isinstance(m["label"], str) and len(m["label"]) <= 64
                    and isinstance(m["policy"], str) and isinstance(m["sha256"], str)
                    and m["logits_bytes"] in (0, self.vocab*4) and type(m["logits_bytes"]) is int
                    and m["id"] == path.stem and path.stat().st_size == f.tell()+4*n+size+m["logits_bytes"]):
                raise ValueError("bad snapshot metadata")
            raw = f.read(n*4)
            ids = array("i", raw)
            if (len(ids) != n or digest(raw) != m["token_ids_sha256"] or
                    min(ids) < 0 or max(ids) >= self.vocab):
                raise ValueError("bad snapshot tokens")
            return m, ids, f.tell()

    def prune(self):
        # Include old DLL versions in the disk limit, without indexing their bodies.
        files = [p for p in self.root.glob("*.qkv") if re.fullmatch("[0-9a-f]{32}", p.stem)
                 and p.is_file() and not p.is_symlink()]
        for path in sorted(files, key=lambda p: p.stat().st_mtime_ns, reverse=True)[8:]:
            path.unlink()
            self.entries.pop(path.stem, None)

    def summary(self):
        return sorted([dict(id=k, tokens=len(ids), size_mb=round((off+m["bytes"]+m["logits_bytes"])/MIB, 3),
                            created_ts=m["created_ts"], label=m["label"])
                       for k, (m, ids, off) in self.entries.items()],
                      key=lambda x: x["created_ts"], reverse=True)

    def clear(self):
        for key in list(self.entries):
            (self.root / (key+".qkv")).unlink(missing_ok=True)
            del self.entries[key]

    def match(self, ids, policy, best=0):
        found = None
        for key, (m, tokens, _) in self.entries.items():
            n = len(tokens)
            if (n >= 128 and best < n <= len(ids) and m["policy"] == policy
                    and lcp(tokens, ids) == n):
                best, found = n, key
        return found

    def load(self, key, buf):
        m, ids, off = self.entries[key]
        view = buf.reserve(m["bytes"])
        with (self.root / (key+".qkv")).open("rb") as f:
            f.seek(off)
            if f.readinto(view) != len(view):
                raise ValueError("short snapshot")
            logits = f.read(m["logits_bytes"])
            check = hashlib.sha256(view)
            check.update(logits)
            if len(logits) != m["logits_bytes"] or f.read(1) or check.hexdigest() != m["sha256"]:
                raise ValueError("damaged snapshot")
        validate_body(view, ids, self.compat["ctx"])
        return ids, logits

    def save(self, ids, data, policy, label, logits=b""):
        ids = array("i", ids)
        validate_body(data, ids, self.compat["ctx"])
        raw = ids.tobytes()
        key = digest((policy+self.compat["compatibility"]).encode()+raw)[:32]
        check = hashlib.sha256(data)
        check.update(logits)
        m = dict(self.compat, logits_bytes=len(logits), id=key, label=label, policy=policy, created_ts=time.time(),
                 token_count=len(ids), token_ids_sha256=digest(raw), bytes=len(data), sha256=check.hexdigest())
        meta = json.dumps(m, ensure_ascii=False).encode()
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / (key+".qkv")
        tmp = self.root / f"{key}.{os.getpid()}.tmp"
        try:
            with tmp.open("xb") as f:
                f.write(HEADER.pack(MAGIC, len(meta)))
                f.write(meta)
                f.write(raw)
                f.write(data)
                f.write(logits)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
        self.entries[key] = (m, ids, HEADER.size+len(meta)+len(raw))
        self.prune()
        return next(row for row in self.summary() if row["id"] == key)


@dataclass
class Slot:
    id: int
    buf: HostBuffer
    history: array = field(default_factory=lambda: array("i"))
    label: str = ""
    updated_ts: float = 0
    policy: str = ""

    def commit(self, ids, source, policy):
        self.history = array("i", ids)
        self.label = "Web" if source == "web" else "API / Anthropic" if source == "anthropic" else "API / Hermes"
        self.updated_ts = time.time()
        self.policy = policy


class KVSlotManager:
    def __init__(self, engine, disk):
        self.e = engine
        self.disk = disk
        self.slots = [Slot(i, HostBuffer(engine.lib)) for i in range(MAX_SLOTS)]
        for slot in self.slots:
            slot.buf.reserve(16*MIB)
        self.active = self.slots[0]
        self.skip_disk = False
        self.restore_ms = None
        self.origin = "miss"

    def close(self):
        for slot in self.slots:
            slot.buf.close()

    def reset(self, all_slots=False):
        for s in self.slots if all_slots else [self.active]:
            s.history = array("i")
            s.label = s.policy = ""
            s.updated_ts = 0
        self.skip_disk = all_slots

    def summary(self):
        return [dict(id=s.id, label=s.label, tokens=len(s.history), active=s is self.active,
                     updated_ts=s.updated_ts) for s in self.slots]

    def victim(self):
        # Keep one long API conversation even through repeated unrelated calls.
        main = max((s for s in self.slots if s.label.startswith("API / ") and len(s.history) >= 256),
                   key=lambda s: len(s.history), default=None)
        return min((s for s in self.slots if s is not self.active and s is not main),
                   key=lambda s: s.updated_ts)

    def select(self, ids):
        self.full_hit = False
        e, active = self.e, self.active
        policy = e.policy
        def score(s):
            common = lcp(s.history, ids) if s.policy == policy else 0
            # A hybrid timeline can restore the current or penultimate
            # recurrent state only. A longer divergent slot could displace
            # a directly extendable prompt and force a full replay.
            if getattr(e, "recurrent_gguf", False) and min(common,len(ids)-1) < len(s.history)-1:
                return 0
            return common
        best = score(active)
        target = active
        for s in self.slots:
            n = score(s)
            if n > best and n >= 64:
                best, target = n, s
        key = None if self.skip_disk else self.disk.match(ids, policy, best)
        self.skip_disk = False
        self.restore_ms = None
        self.origin = "gpu" if best else "miss"
        if target is active and not key and (not active.history or
                (best and best >= len(active.history)-16)):
            return
        start = time.perf_counter()
        if active.history:
            active.buf.export(e)
        if key:
            try:
                # The active slot has no host dependency until swapped out.
                # Use its preallocated buffer on cold start.
                temp = HostBuffer(e.lib) if active.history else active.buf
                try:
                    tokens, logits = self.disk.load(key, temp)
                    temp.restore(e)
                    if len(tokens) == len(ids) and logits:
                        memoryview(e.logits).cast("B")[:] = logits
                        self.full_hit = True
                finally:
                    if temp is not active.buf:
                        temp.close()
            except (OSError, ValueError):
                self.disk.entries.pop(key, None)
            else:
                self.active = self.victim() if active.history else active
                self.active.commit(tokens, "api", policy)
                self.origin = "disk"
                self.restore_ms = (time.perf_counter()-start)*1000
                return
        if target is not active:
            target.buf.restore(e)
            # Fork an auxiliary call with a long shared system prefix.
            # Preserve the original host state if its tail diverges.
            if best < len(target.history)-16:
                candidates = [s for s in self.slots if s is not target]
                self.active = min(candidates, key=lambda s: (s.label.startswith("API / ") and len(s.history) >= 256, s.updated_ts))
                self.reset()
            else:
                self.active = target
            self.origin = "ram"
            self.restore_ms = (time.perf_counter()-start)*1000
        elif active.history:
            # Fork a divergent prompt. prepare_prefix may still reuse the
            # shared GPU checkpoint; the original timeline stays in RAM.
            self.active = self.victim()
            if active.policy != policy:
                e.check(e.lib.decoder_reset(e.ptr) == 0)
            self.reset()

    def save(self, ids, label, logits=b""):
        return self.disk.save(ids, self.active.buf.export(self.e), self.e.policy, label, logits)
