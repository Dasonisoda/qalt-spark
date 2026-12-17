"""Resident QALT chat completions for a trusted local Hermes client."""
import argparse
import codecs
import copy
import ctypes as c
import json
import math
import multiprocessing as mp
import os
import re
import select
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import jinja2

import text
import qalt_config
import qalt_index
import qwen_chat
import generic_chat
import messages_api
from kv_cache import MAX_QWEN_BODY, MAX_BODY, HostBuffer, KVSlotManager, Snapshots, digest

IS_WINDOWS = sys.platform == "win32" or os.name == "nt"
CORE_LIB_NAME = "v5090_core.dll" if IS_WINDOWS else "libv5090_core.so"
# Worker switches that change how the DeepSeek tensor prefill rounds.
PREFILL_ROUNDING = ("TC_SPARK_INT8_EXPERTS", "TC_SPARK_ATTN_TILE", "TC_FUSED_PREFILL", "TC_FUSED_PREFILL_MAX",
                    "TC_PREFILL_THRESHOLD")


def core_lib_path():
    return str(text.ROOT / "bin" / CORE_LIB_NAME)


def _popen_nw_kwargs():
    # creationflags is Windows-only; passing it on POSIX raises or is ignored
    # depending on the Python build, so only supply it on Windows.
    if IS_WINDOWS:
        return dict(creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return {}


SPEC_KEYS = ("draft_n", "draft_accepted", "acceptance_pct", "spec_steps", "spec_tok_per_step", "mtp_calls", "lookup_n", "vram_hit_rate")
PREFILL_KEYS = ("ced_skipped_tokens", "prefill_read_mb", "decode_read_mb", "prefill_gpu_experts")
PrefillProgress = c.CFUNCTYPE(c.c_int, c.c_int)
ENGINE_NAME = "QALT"
MODEL_ID = "deepseek-v4.1-flash-iq2-xs"
GPU_MIB = 18432
HOST_MIB = 43 * 1024
clock = time.perf_counter
CALLS = "<｜DSML｜ calls>"
END = "</｜DSML｜ calls>"
INVOKE = re.compile(r'\s*<｜DSML｜ invoke name="([^"]+)">')
PARAM = re.compile(r'\s*<｜DSML｜ parameter name="([^"]+)" string="(true|false)">(.*?)</｜DSML｜ parameter>', re.S)
CLOSE = re.compile(r'\s*</｜DSML｜ invoke>')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def dumps(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def arguments(value):
    if isinstance(value, str):
        value = json.loads(value)
    require(isinstance(value, dict), "function.arguments must encode an object")
    return value


def parse_calls(body, allowed):
    calls = []
    pos = 0
    while match := INVOKE.match(body, pos):
        name, pos = match[1], match.end()
        require(name in allowed, "undeclared function")
        args = {}
        while param := PARAM.match(body, pos):
            key, literal, value = param.groups()
            require(key not in args, "duplicate parameter")
            args[key] = value if literal == "true" else json.loads(value)
            pos = param.end()
        close = CLOSE.match(body, pos)
        require(close, "invalid invocation")
        pos = close.end()
        fn = dict(name=name, arguments=dumps(args))
        calls.append(dict(id="call_" + uuid.uuid4().hex, type="function", function=fn))
    require(calls and not body[pos:].strip(), "malformed DSML")
    return calls


class Output:
    """Hold partial delimiters across tokens. Only publish fully parsed calls."""
    def __init__(self, thinking, allowed, stops, emit, qwen_tools=None, bare_json=False):
        self.thinking, self.allowed, self.emit = thinking, allowed, emit
        self.markers = ["<think>", "</think>", CALLS, "<｜DSML｜", "</｜DSML｜", "\n\n"+CALLS, *stops]
        self.qwen_tools = qwen_tools
        self.bare_json = bare_json and bool(allowed)
        self.end = END
        if qwen_tools is not None:
            self.end = "</tool_call>"
            self.markers[2:6] = ["<tool_call>", "</tool_call>", "<function=", "\n\n<tool_call>"]
        self.pending = ""
        self.block = None
        self.stop_sequence = None
        self.done = False
        self.calls = []
        self.parts = {"reasoning_content": [], "content": []}

    def write(self, piece):
        if piece:
            field = "reasoning_content" if self.thinking else "content"
            self.parts[field].append(piece)
            self.emit({field: piece})

    def feed(self, piece, final=False):
        if self.done:
            return
        self.pending += piece
        # Llama templates can emit an unwrapped JSON function object.
        # Hold only a possible initial object, including split UTF-8 tokens.
        if self.bare_json:
            candidate = self.pending.lstrip()
            if not candidate and not final:
                return
            if candidate.startswith("{"):
                try:
                    obj = json.loads(candidate)
                except json.JSONDecodeError:
                    if not final:
                        return
                else:
                    if isinstance(obj,dict) and "name" in obj:
                        self.pending = "<tool_call>"+candidate+"</tool_call>"
            self.bare_json = False
        if final and not self.pending and self.block is not None:
            raise ValueError("incomplete tool call")
        while self.pending:
            if self.block is not None:
                body, end, _ = self.pending.partition(self.end)
                if not end:
                    cut = max(0, len(body) - len(self.end) + 1)
                    self.block.append(body[:cut])
                    self.pending = body[cut:]
                    if final:
                        raise ValueError("incomplete tool call")
                    return
                body = "".join(self.block) + body
                self.calls = (parse_calls(body, self.allowed) if self.qwen_tools is None else
                              generic_chat.calls(body, self.allowed, self.qwen_tools))
                self.emit({"tool_calls": [dict(index=i, **tc) for i, tc in enumerate(self.calls)]})
                self.done = True
                return
            buf = self.pending
            # The generic DSML prefix overlaps the longer calls marker.
            hits = [(at, i) for i, tag in enumerate(self.markers) if (at := buf.find(tag)) >= 0]
            if hits:
                at, i = min(hits)
                # The template owns the two newlines before a call. Emitting
                # them as content would duplicate them on the next replay.
                if i == 3 and CALLS.startswith(buf[at:]) and not final:
                    cut = at-2 if buf[:at].endswith("\n\n") else at
                    self.write(buf[:cut])
                    self.pending = buf[cut:]
                    return
                self.write(buf[:at])
                self.pending = buf[at+len(self.markers[i]):]
                if i < 2:
                    self.thinking = i == 0
                elif i in (2, 5):
                    self.block = []
                elif i < 5:
                    raise ValueError("unexpected DSML tag")
                else:
                    self.stop_sequence = self.markers[i]
                    self.done = True
                    return
            else:
                keep = max((n for tag in self.markers for n in range(1, min(len(tag), len(buf)+1))
                            if buf.endswith(tag[:n])), default=0)
                self.write(buf[:len(buf)-keep])
                self.pending = buf[len(buf)-keep:]
                if final and keep and (not self.pending.strip() or
                        not any(tag.startswith(self.pending) for tag in self.markers[:6])):
                    self.write(self.pending)
                    self.pending = ""
                return

    def message(self):
        msg = dict(role="assistant", content="".join(self.parts["content"]))
        if self.parts["reasoning_content"]:
            msg["reasoning_content"] = "".join(self.parts["reasoning_content"])
        if self.calls:
            msg.update(tool_calls=self.calls, content=msg["content"] or None)
        return msg


class Template:
    def __init__(self, quant="IQ2_XS", md=None, entry=None):
        self.native_effort = self.namespaced = False
        self.qwen = md is not None
        self.generic = self.qwen and md.get("general.architecture","qwen4exp") != "qwen4exp"
        self.xml_tools = True
        self.bare_json = False
        self.bos = None
        self.space = False
        if self.generic:
            self.bpe,self.template,self.xml_tools = generic_chat.build(md)
            source = md.get("tokenizer.chat_template","")
            self.qwen = CALLS not in source
            self.bare_json = self.qwen and md["general.architecture"]=="llama" and "<tool_call>" not in source
            self.eos = md["tokenizer.ggml.eos_token_id"]
            self.eog = {self.eos,md.get("tokenizer.ggml.eot_token_id"),self.bpe.vocab.get("<|eot_id|>")}
            sp = md["tokenizer.ggml.model"] == "llama"
            if md.get("tokenizer.ggml.add_bos_token",sp):
                self.bos = md.get("tokenizer.ggml.bos_token_id")
            self.space = md.get("tokenizer.ggml.add_space_prefix",sp)
            controls = [s for i,s in self.bpe.names.items() if s and self.bpe.types[i] in (3,4) and not s.startswith("[PAD")]
            self.special = re.compile("("+"|".join(map(re.escape,sorted(controls,key=len,reverse=True)))+")" if controls else "(?!)")
            return
        if self.qwen:
            self.bpe = qwen_chat.Tokenizer(md)
            self.eos = md["tokenizer.ggml.eos_token_id"]
            self.template = qwen_chat.template(md)
            controls = [s for i,s in self.bpe.names.items() if self.bpe.types[i] in (3,4) and not s.startswith("[PAD")]
            self.special = re.compile("("+"|".join(map(re.escape,controls))+")")
            return
        paths = qalt_config.deepseek(entry or dict(quant=quant))
        path = paths["tokenizer"]
        self.bpe = text.BPE(path)
        self.eos = json.loads((path / "tokenizer.json").read_bytes())["special_ids"]["eos"]
        env = jinja2.Environment()
        env.filters["tojson"] = dumps
        env.globals["raise_exception"] = lambda msg: require(False, msg)
        source = paths["template"].read_text("utf8")
        self.namespaced = "qualified_name(" in source
        self.native_effort = bool(re.search(r'set\s+effort_map\s*=\s*\{[^}]*"none"\s*:', source))
        self.template = env.from_string(source)
        controls = [s for s, i in self.bpe.vocab.items() if self.bpe.types[i] in (3, 4)
                    and "holder" not in s]
        self.special = re.compile("(" + "|".join(map(re.escape, controls)) + ")")

    def encode(self, rendered):
        ids = []
        for i, piece in enumerate(self.special.split(rendered)):
            if i % 2:
                ids.append(self.bpe.vocab[piece])
            elif piece:
                ids.extend(self.bpe.encode((" " if self.space and not i else "")+piece))
        if self.bos is not None and ids[:1]!=[self.bos]:
            ids.insert(0,self.bos)
        return ids

    def encode_fragment(self, text):
        ids = []
        for i, piece in enumerate(self.special.split(text)):
            if i % 2:
                ids.append(self.bpe.vocab[piece])
            elif piece:
                ids.extend(self.bpe.encode(piece))
        return ids

    def render(self, req):
        msgs = copy.deepcopy(req.get("messages"))
        require(isinstance(msgs, list) and msgs, "messages must be a nonempty list")
        for msg in msgs:
            require(msg.get("role") in ("user", "assistant", "system", "tool"), "unsupported role")
            content = msg.get("content")
            if isinstance(content, list):
                require(all(b.get("type") == "text" and isinstance(b.get("text"), str)
                            for b in content), "only text parts are supported")
            else:
                require(content is None or isinstance(content, str), "invalid content")
            for tc in msg.get("tool_calls") or []:
                fn = tc["function"]
                fn["arguments"] = arguments(fn.get("arguments", {}))
        tools = req.get("tools") or []
        def tool_name(tool):
            fn = tool["function"]
            ns = tool.get("namespace") or fn.get("namespace")
            if isinstance(ns,dict):
                ns = ns.get("name")
            name = fn["name"]
            return f"{ns}::{name}" if self.namespaced and ns and "::" not in name else name

        choice = req.get("tool_choice") or "auto"
        require(isinstance(tools, list), "tools must be a list")
        if choice == "none":
            tools = []
        elif isinstance(choice, dict):
            name = choice["function"]["name"]
            tools = [t for t in tools if tool_name(t) == name]
            choice = "required"
        require(choice in ("auto", "none", "required"), "invalid tool_choice")
        allowed = {tool_name(t) for t in tools if t["type"] == "function"}
        require(len(allowed) == len(tools) and all(isinstance(n, str) and n for n in allowed),
                "expected unique named functions")
        forced = choice == "required"
        require(not forced or allowed, "tool_choice requires a matching tool")
        effort = req.get("reasoning_effort")
        thinking = req.get("enable_thinking", effort not in ("none", "off")) and not forced
        if self.native_effort:
            if str(effort).isdigit():
                effort = int(effort)
            elif effort in (None,"off"):
                effort = "high"
        elif effort not in ("low", "high", "max") and not (str(effort).isdigit() and 1 <= int(effort) <= 100):
            effort = {"minimal": 1, "medium": 62, "xhigh": 100}.get(str(effort), "high")
        prompt = self.template.render(messages=msgs, tools=tools, enable_thinking=thinking,
                                      reasoning_effort=effort, add_generation_prompt=True)
        if self.qwen:
            prefix = "<tool_call>\n" if forced else ""
            if forced and self.bare_json:
                prefix = '{"name": '
                if len(allowed)==1:
                    prefix += dumps(next(iter(allowed)))+', "parameters": '

            if forced and self.xml_tools and len(allowed) == 1:
                prefix += f"<function={next(iter(allowed))}>\n"
            return prompt+prefix, prompt.rstrip().endswith("<think>"), allowed, prefix
        prefix = "\n\n" + CALLS + "\n" if forced else ""
        if forced and len(allowed) == 1:
            prefix += f'<｜DSML｜ invoke name="{next(iter(allowed))}">\n'
        return prompt + prefix, prompt.endswith("<think>"), allowed, prefix


def sample(logits, temperature, top_p, penalties=None):
    scores = penalties.apply(logits) if (penalties is not None and penalties.active) else logits
    if not temperature:
        return int(scores.argmax())
    import qwen_spec
    return qwen_spec.draw(qwen_spec.distribution(scores, temperature, top_p))


class ModelSpec(c.Structure):
    _fields_ = [(k,c.c_char_p) for k in ("arch_name","model_name","quant_name")] + [
        (k,c.c_int) for k in ("n_layer","n_embd","n_expert","n_expert_used","expert_ffn_dim",
                            "shared_ffn_dim","vocab_size","max_ctx","total_experts")]


def load_library(runner=False):
    lib = c.CDLL(core_lib_path())
    p, i, s = c.c_void_p, c.c_int, c.c_char_p
    for name, ret, args in [
        ("decoder_open_ctx", p, [s, s, i, s, i]), ("decoder_close", None, [p]),
        ("decoder_step", i, [p, i, i, p]), ("decoder_eval", i, [p, p, i, p]),
        ("decoder_prepare_prefix", i, [p, p, i]), ("decoder_finish_turn", i, [p]),
        ("decoder_prefill", i, [p, p, i, p, p, p]), ("decoder_reset", i, [p]),
        ("decoder_kv_export_size", c.c_size_t, [p]),
        ("decoder_kv_export", i, [p, p, c.c_size_t]),
        ("decoder_kv_import", i, [p, p, c.c_size_t]),
        ("decoder_host_alloc", p, [c.c_size_t]), ("decoder_host_free", None, [p]),
        ("decoder_set_policy", i, [p, i, i, i]),
        ("twin_error", s, []),
    ]:
        if runner and name.startswith("decoder_") and not name.startswith(("decoder_open", "decoder_host")):
            func = getattr(lib, name.replace("decoder_", "qalt_"))
            setattr(lib, name, func)
        else:
            func = getattr(lib, name)
        func.restype, func.argtypes = ret, args
    lib.qalt_open.argtypes = [s,s,s,s,s,p,i,i,i]
    lib.qalt_open.restype = p
    lib.qalt_stats.argtypes = [p,p]
    lib.qalt_draft_status.argtypes = [p,p,p]
    lib.qalt_draft.argtypes = [p,i,i,p,p]
    lib.qalt_verify.argtypes = [p,p,i,p,p]
    if hasattr(lib, "qalt_verify_sample"):
        lib.qalt_verify_sample.argtypes = [p, p, i, c.c_double, c.c_double, p, p, p, p, p]
        lib.qalt_verify_sample.restype = i
    lib.qalt_accept.argtypes = [p,i]
    lib.qalt_spec.argtypes = [p]
    lib.qalt_spec.restype = c.POINTER(ModelSpec)
    return lib


GPU_KEYS = ("name", "util_pct", "mem_util_pct", "vram_used_mib", "vram_total_mib",
            "temp_c", "power_w", "power_limit_w", "clock_mhz")
HOST_KEYS = ("ram_used_mib", "ram_total_mib", "ram_pct", "cpu_pct")
MIB = 1024**2


class Nvml:
    """Thin NVML wrapper that works on Windows (nvml.dll) and Linux (libnvidia-ml.so.1)."""

    def __init__(self):
        candidates = ("nvml.dll",) if IS_WINDOWS else ("libnvidia-ml.so.1", "libnvidia-ml.so")
        last = None
        for candidate in candidates:
            try:
                if IS_WINDOWS:
                    self.lib = c.WinDLL(candidate, winmode=0x800)  # System32
                else:
                    self.lib = c.CDLL(candidate)
                last = None
                break
            except OSError as exc:
                last = exc
                continue
        else:
            raise OSError(f"NVML unavailable ({last})")
        self.device = c.c_void_p()
        if self.lib.nvmlInit_v2():
            raise OSError("NVML init failed")
        try:
            if self.lib.nvmlDeviceGetHandleByIndex_v2(0, c.byref(self.device)):
                raise OSError("NVML device 0 unavailable")
            name = c.create_string_buffer(128)
            self.name = name.value.decode() if not self.lib.nvmlDeviceGetName(
                self.device, name, len(name)) else None
        except Exception:
            self.lib.nvmlShutdown()
            raise

    def read(self):
        def scalar(name, *args):
            out = c.c_uint()
            fn = getattr(self.lib, "nvmlDeviceGet" + name, None)
            if fn and not fn(self.device, *args, c.byref(out)):
                return out.value

        def watts(name):
            value = scalar(name)
            return round(value / 1000, 1) if value is not None else None

        # nvmlUtilization_t (gpu, memory), nvmlMemory_t (total, free, used).
        util, mem = (c.c_uint * 2)(), (c.c_uint64 * 3)()
        gpu = dict.fromkeys(GPU_KEYS)
        if not self.lib.nvmlDeviceGetUtilizationRates(self.device, util):
            gpu.update(util_pct=util[0], mem_util_pct=util[1])
        # Match nvidia-smi: v1 counts driver-reserved pages as used VRAM.
        info = getattr(self.lib, "nvmlDeviceGetMemoryInfo_v2", None)
        v2 = (c.c_uint64 * 5)((2 << 24) | 40)
        if info and not info(self.device, v2):
            gpu.update(vram_total_mib=v2[1] // MIB, vram_used_mib=v2[4] // MIB, vram_free_mib=v2[3] // MIB)
        elif not self.lib.nvmlDeviceGetMemoryInfo(self.device, mem):
            gpu.update(vram_total_mib=mem[0] // MIB, vram_used_mib=mem[2] // MIB, vram_free_mib=mem[1] // MIB)
        gpu.update(name=self.name, temp_c=scalar("Temperature", 0), clock_mhz=scalar("ClockInfo", 0),
                   power_w=watts("PowerUsage"), power_limit_w=watts("EnforcedPowerLimit")
                   or watts("PowerManagementLimit"))
        return gpu


class InsufficientVRAM(RuntimeError):
    pass


def free_vram_mib():
    # Re-query device 0 under the decoder gate. The last dashboard sample may be stale.
    try:
        nvml = Nvml()
        try:
            free = nvml.read().get("vram_free_mib")
            if free is not None:
                return free
        finally:
            nvml.lib.nvmlShutdown()
    except (OSError, AttributeError):
        pass
    try:
        return int(subprocess.check_output(
            ["nvidia-smi", "-i", "0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            timeout=2, stderr=subprocess.DEVNULL, **_popen_nw_kwargs()))
    except (OSError, ValueError, subprocess.SubprocessError):
        try:
            import budget as _budget
            if _budget.is_unified_memory():
                avail = _budget.available_bytes()
                if avail and avail > 0:
                    return int(avail // (1024 * 1024))
        except Exception:
            pass
        raise InsufficientVRAM("Cannot verify free GPU VRAM. Check NVML or nvidia-smi before loading.")


def _port_listening(port):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.4):
            return True
    except OSError:
        return False


def run_hook(hooks, key, *, wait=True):
    cmd = hooks.get(key)
    if not cmd or os.environ.get("QALT_NO_HOOKS") == "1":
        return False
    port = hooks.get("yield_check_port")
    if wait and port and not _port_listening(port):
        return False
    flags = dict(stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                 **_popen_nw_kwargs())
    try:
        if wait:
            subprocess.run(cmd, timeout=45, check=True, **flags)
        else:
            subprocess.Popen(cmd, **flags)
        return True
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"Hook {key} failed ({type(exc).__name__})", file=sys.stderr)
        return False


def smi_gpu():
    query = ("name,utilization.gpu,utilization.memory,memory.used,memory.total,"
             "temperature.gpu,power.draw,power.limit,clocks.gr")
    line = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=" + query,
                                    "--format=csv,noheader,nounits"], timeout=2, text=True,
                                   stderr=subprocess.DEVNULL, **_popen_nw_kwargs())
    result = dict.fromkeys(GPU_KEYS)
    for key, value in zip(GPU_KEYS, line.strip().split(",")):
        try:
            result[key] = value.strip() if key == "name" else float(value)
        except ValueError:  # N/A on some laptop sensors or GB10 unified memory
            pass
    return result


class MemoryStatus(c.Structure):
    _fields_ = [("length", c.c_uint32), ("load", c.c_uint32), ("total", c.c_uint64),
                ("available", c.c_uint64), ("other", c.c_uint64 * 5)]


def _linux_meminfo():
    """Return (total_bytes, available_bytes) from /proc/meminfo, or (None, None)."""
    total = avail = None
    try:
        with open("/proc/meminfo", encoding="utf8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    total = int(line.split()[1]) * 1024
                elif line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) * 1024
                if total is not None and avail is not None:
                    break
    except OSError:
        pass
    return total, avail


def _linux_cpu_times():
    """Return (total, idle) jiffies from /proc/stat, or None."""
    try:
        with open("/proc/stat", encoding="utf8") as f:
            parts = f.readline().split()
        if parts and parts[0] == "cpu":
            values = list(map(int, parts[1:]))
            return sum(values), values[3] if len(values) > 3 else 0
    except (OSError, ValueError):
        pass
    return None


def read_host(previous):
    host = dict.fromkeys(HOST_KEYS)
    if IS_WINDOWS:
        mem = MemoryStatus(c.sizeof(MemoryStatus))
        try:
            if c.windll.kernel32.GlobalMemoryStatusEx(c.byref(mem)) and mem.total:
                used = mem.total - mem.available
                host.update(ram_used_mib=used // MIB, ram_total_mib=mem.total // MIB,
                            ram_pct=round(100 * used / mem.total, 1))
        except (OSError, AttributeError):
            pass
        try:
            idle, kernel, user = c.c_uint64(), c.c_uint64(), c.c_uint64()
            if c.windll.kernel32.GetSystemTimes(c.byref(idle), c.byref(kernel), c.byref(user)):
                total = kernel.value + user.value  # kernel includes idle
                if previous and total > previous[0]:
                    load = 1 - (idle.value - previous[1]) / (total - previous[0])
                    host["cpu_pct"] = round(100 * max(0, min(1, load)), 1)
                previous = total, idle.value
        except (OSError, AttributeError):
            pass
        return host, previous
    # Linux: /proc/meminfo + /proc/stat (works on DGX Spark unified memory).
    total, avail = _linux_meminfo()
    if total:
        used = total - (avail or 0)
        host.update(ram_used_mib=used // MIB, ram_total_mib=total // MIB,
                    ram_pct=round(100 * used / total, 1))
    times = _linux_cpu_times()
    if times:
        total_j, idle_j = times
        if previous and total_j > previous[0]:
            load = 1 - (idle_j - previous[1]) / (total_j - previous[0])
            host["cpu_pct"] = round(100 * max(0, min(1, load)), 1)
        previous = total_j, idle_j
    return host, previous


class DiskCounters:
    class Value(c.Structure):
        _fields_ = [("status", c.c_uint32), ("number", c.c_double)]

    fields = {"read_mb_s": "Disk Read Bytes/sec", "write_mb_s": "Disk Write Bytes/sec",
              "active_pct": "% Disk Time", "queue_depth": "Current Disk Queue Length"}

    def __init__(self, drives):
        self.drives = drives
        self.query = None
        self.handles = {}
        self.peak = None
        self.lib = None
        if not IS_WINDOWS:
            # No PDH on Linux; disk stats stay None (dashboard shows nulls).
            return
        self.query = c.c_void_p()
        try:
            self.lib = c.WinDLL("pdh.dll")
            if self.lib.PdhOpenQueryW(None, 0, c.byref(self.query)):
                return
            for letter, _ in self.drives:
                for field, name in self.fields.items():
                    handle = c.c_void_p()
                    path = f"\\LogicalDisk({letter})\\{name}"
                    if not self.lib.PdhAddEnglishCounterW(self.query, path, 0, c.byref(handle)):
                        self.handles[letter, field] = handle
        except (OSError, AttributeError):
            self.close()

    def close(self):
        if self.query and self.lib is not None:
            try:
                self.lib.PdhCloseQuery(self.query)
            except (OSError, AttributeError):
                pass
            self.query = None

    @classmethod
    def empty(cls, drives):
        rows = [dict(letter=letter, stripe_pct=pct, **dict.fromkeys(cls.fields))
                for letter, pct in drives]
        return dict(drives=rows, total_read_mb_s=None, total_write_mb_s=None, peak_read_mb_s=None)

    def read(self):
        rows = self.empty(self.drives)["drives"]
        if self.query and not self.lib.PdhCollectQueryData(self.query):
            for row in rows:
                for field in self.fields:
                    handle = self.handles.get((row["letter"], field))
                    value = self.Value()
                    if not handle or self.lib.PdhGetFormattedCounterValue(
                            handle, 0x00000200, None, c.byref(value)):  # PDH_FMT_DOUBLE
                        continue
                    if value.status not in (0, 1) or not math.isfinite(value.number):
                        continue
                    number = max(0.0, value.number)
                    if field.endswith("_mb_s"):
                        number /= 1_000_000
                    row[field] = min(100, number) if field == "active_pct" else number

        def total(field):
            values = [row[field] for row in rows if row[field] is not None]
            return sum(values) if values else None

        read = total("read_mb_s")
        if read is not None:
            self.peak = max(self.peak or 0, read)
        return dict(drives=rows, total_read_mb_s=read, total_write_mb_s=total("write_mb_s"),
                    peak_read_mb_s=self.peak)


class Telemetry:
    """Publish small snapshots. Never wait on CUDA or a sensor in a status handler."""
    def __init__(self, a, env):
        self.lock = threading.Lock()
        self.started = clock()
        self.last_activity_ts = self.started
        self.last_unload_reason = None
        self.power = dict(auto_load=a.auto_load, idle_unload_min=a.idle_unload_min)
        self.gpu, self.host = dict.fromkeys(GPU_KEYS), dict.fromkeys(HOST_KEYS)
        self.series, self.turns = deque(maxlen=60), deque(maxlen=20)
        self.active = None
        self.slots, self.snapshots = [], []
        if a.arch != "deepseek41":
            paths = qalt_index.shards(a.models[a.model_id])
            weights = {}
            for path in paths:
                if IS_WINDOWS:
                    drive = path.drive.upper() or str(path.anchor).upper()
                else:
                    drive = str(path.anchor) or "/"
                weights[drive] = weights.get(drive,0) + (path.stat().st_size if path.is_file() else 0)
            size = sum(weights.values())
            self.drives = list(zip(weights, qalt_config.percentages([max(1,v) for v in weights.values()])))
        else:
            pack = qalt_config.deepseek(a.models[a.model_id])["pack"]
            self.drives, size = qalt_config.storage_layout(pack, a.drives)
        self.nvme = DiskCounters.empty(self.drives)
        total = (read_host(None)[0]["ram_total_mib"] or 0) * MIB
        cap = env.get("TC_PREFILL_RAM_CAP")
        mode = ("vram-only" if cap == "0" else "cap16" if cap == "16" else "ram-cap" if cap else
                "zero-ssd" if a.prefill_zero_ssd else "full")
        if a.arch != "deepseek41":
            mode = a.qwen_mode
        self.engine = dict(name=ENGINE_NAME, arch=a.arch, available_models=list(a.models),
                           model_arches={k:v["arch"] for k,v in a.models.items()}, state="loading", loaded=False, model=a.model_id, quant=a.quant, preset=a.preset,
                           ctx=a.ctx, tc_prefill=a.tc_prefill and (a.arch=="qwen_moe" or a.preset!="exact"), prefill_mode=mode, prewarm_s=None,
                           gpu_cache_mib=None, gpu_experts=None, ram_actual_mib=None, host_experts=None,
                           storage_mode=qalt_config.storage_mode(total, size), model_size_gib=round(size / 2**30, 3),
                           vram_guard_mib=a.vram_guard_mib, total_experts={"qwen_moe":24576,"deepseek41":15360}.get(a.arch,0), kv_bytes=None, timeline_mib=None, cached_tokens=0)

    def monitor(self, stop):
        previous = nvml = None
        try:
            nvml = Nvml()
        except (OSError, AttributeError) as exc:
            print("NVML unavailable, using nvidia-smi:", exc, file=sys.stderr)
        disks = DiskCounters(self.drives)
        try:
            while not stop.is_set():
                tick = clock()
                if disks.drives != self.drives:
                    disks.close()
                    disks = DiskCounters(self.drives)
                nvme = disks.read()
                host, previous = read_host(previous)
                try:
                    gpu = nvml.read() if nvml else smi_gpu()
                except (OSError, subprocess.SubprocessError, ValueError):
                    gpu = dict.fromkeys(GPU_KEYS)
                total, used = gpu["vram_total_mib"], gpu["vram_used_mib"]
                pct = round(100 * used / total, 2) if total and used is not None else None
                with self.lock:
                    self.host, self.gpu = host, gpu
                    self.nvme = nvme
                    def _disk_key(letter):
                        ch = (letter or "n")[0].lower()
                        return (ch if ch.isalnum() else "n") + "_read_mb_s"
                    self.series.append(dict(t=time.time(), gpu_util=gpu["util_pct"], vram_pct=pct,
                                            nvme_read_mb_s=nvme["total_read_mb_s"],
                                            **{_disk_key(r["letter"]): r["read_mb_s"]
                                               for r in nvme["drives"]},
                                            temp_c=gpu["temp_c"], ram_pct=host["ram_pct"],
                                            cpu_pct=host["cpu_pct"]))
                stop.wait(max(0, tick + 1 - clock()))
        finally:
            disks.close()
            if nvml:
                try:
                    nvml.lib.nvmlShutdown()
                except (OSError, AttributeError):
                    pass

    def configure_power(self, changes):
        with self.lock:
            self.power.update(changes)
            return self.power.copy()

    def remaining(self, now):
        minutes = self.power["idle_unload_min"]
        if minutes and self.engine["loaded"] and self.engine["state"] == "idle":
            return max(0, minutes * 60 - (now - self.last_activity_ts))

    def snapshot(self):
        with self.lock:
            now = clock()
            engine = dict(self.engine, uptime_s=round(now - self.started, 2), **self.power,
                          idle_remaining_s=self.remaining(now), last_unload_reason=self.last_unload_reason)
            engine["ctx_used_pct"] = round(100 * engine["cached_tokens"] / engine["ctx"], 3)
            active = None
            if self.active:
                active = dict(self.active, elapsed_s=round(now - self.turn_start, 3))
            return dict(engine_name=ENGINE_NAME, engine=engine, active=active, gpu=self.gpu, host=self.host, nvme=self.nvme,
                        series=list(self.series), recent_turns=list(self.turns),
                        kv_slots=self.slots, snapshot_count=len(self.snapshots))

    def begin(self, source, count, start):
        with self.lock:
            self.turn_start = start
            self.engine["state"] = "prefilling"
            self.active = dict(source=source, prompt_tokens=count, cached_tokens=0, new_tokens=count,
                               generated_tokens=0, phase="prefilling", ttft_s=None, live_decode_tok_s=0)

    def prefix(self, cached):
        with self.lock:
            self.active.update(cached_tokens=cached, new_tokens=self.active["prompt_tokens"] - cached)
            self.engine["cached_tokens"] = cached

    def token(self, i, first, now, thinking):
        with self.lock:
            self.engine["state"] = "generating"
            self.engine["cached_tokens"] = self.active["prompt_tokens"] + i
            self.active.update(phase="thinking" if thinking else "generating", generated_tokens=i+1,
                               ttft_s=first-self.turn_start, live_decode_tok_s=i/(now-first) if i else 0)

    def finish(self, engine, metrics=None):
        with self.lock:
            self.slots = engine.kv.summary()
            self.snapshots = engine.kv.disk.summary()
            if metrics:
                self.turns.append(dict(ts=time.time(), source=self.active["source"],
                                       prompt_tokens=metrics["prompt"], cached_tokens=metrics["cached"],
                                       new_tokens=metrics["new"], completion_tokens=metrics["completion"],
                                       **{k: metrics[k] for k in ("kv_source", "restore_ms", "ttft_s", "prefill_tok_s", "decode_tok_s",
                                                                  "tool_calls", "finish_reason")},
                                       **{k: metrics[k] for k in SPEC_KEYS+PREFILL_KEYS if k in metrics}))
            self.active = None
            self.engine.update(state="error" if engine.failed else "idle", cached_tokens=engine.cached,
                               snapshot_available=engine.kv.active.policy == engine.policy)


class SnapshotIndex(Snapshots):
    """Standby must not evict any files, even for older model versions."""
    def prune(self):
        pass


def disk_index(args, readonly=False, vocab=None):
    root = text.ROOT / "cache/kv_snapshots"
    if args.snapshot_namespace:
        root /= args.snapshot_namespace
    if args.arch != "deepseek41" or args.model_id != MODEL_ID:
        root /= args.model_id
    cls = SnapshotIndex if readonly else Snapshots
    if readonly and not root.is_dir():
        return None
    if args.arch != "deepseek41":
        paths = qalt_index.shards(args.models[args.model_id])
        signature = dumps([(str(p),p.stat().st_size,p.stat().st_mtime_ns) for p in paths]).encode()
        if args.arch in qalt_index.GENERIC_ARCHES:
            signature += dumps(args.models[args.model_id]).encode()
            if vocab is None:
                vocab = qalt_index.directory(paths[0])[1]["token_embd.weight"][0][1]
        rank = args.models[args.model_id].get("expert_rank")
        if rank:
            signature += (text.ROOT / rank).read_bytes()
    else:
        pack = qalt_config.deepseek(args.models[args.model_id])["pack"]
        signature = (pack/"model.json").read_bytes()
    tag = digest((text.ROOT/"bin"/CORE_LIB_NAME).read_bytes() + signature)
    return cls(root, args.quant, args.ctx, tag, vocab=vocab)


PRESETS = ("exact", "balanced", "fast")
BUDGETS = {"vram-only": 0, "cap16": 16, "zero-ssd": -1, "full": -2}


def policy_options(a, current, req):
    require(req and set(req) <= {"preset", "prefill_mode"}, "expected preset or prefill_mode")
    preset = req.get("preset", current["preset"])
    mode = req.get("prefill_mode", current["prefill_mode"])
    require(preset in PRESETS and isinstance(mode, str) and mode in BUDGETS, "unknown preset or prefill mode")
    if preset == "exact":
        mode = "full"
    require(mode == "full" or a.layer_prefill, "layer prefill disabled")
    require(mode == "full" or (a.arch != "qwen_moe" and BUDGETS[mode] < 0) or a.prewarm_ram, "resident budgets require prewarm")
    return dict(preset=preset, prefill_mode=mode)


def deepseek_spec(cfg, quant):
    if quant not in ("IQ2_XS","IQ2_XXS"):
        return None
    spec = dict(spec_max=7, mtp_max=3, spec_min_p=.65, prompt_lookup=True)
    spec.update({k: cfg[k] for k in spec if k in cfg})
    paths = qalt_config.deepseek(dict(cfg,quant=quant))
    has_dspark = bool(paths.get("dspark"))
    max_mtp = 5 if has_dspark else 3
    for k, maximum in (("spec_max", 7), ("mtp_max", max_mtp)):
        require(type(spec[k]) is int and 0 <= spec[k] <= maximum, "invalid DeepSeek " + k)
    require(type(spec["prompt_lookup"]) is bool and type(spec["spec_min_p"]) in (int, float)
            and 0 <= spec["spec_min_p"] <= 1, "invalid DeepSeek draft settings")
    if not (paths.get("eagle") or paths.get("dspark")):
        spec["mtp_max"] = 0
    return spec if spec["spec_max"] and (spec["prompt_lookup"] or spec["mtp_max"]) else None


class Engine:
    def __init__(self, args, env, telemetry):
        self.telemetry = telemetry
        self.args = args
        import numpy as np
        self.cached = 0
        self.failed = False
        self.qwen = args.arch == "qwen_moe"
        self.generic = args.arch in qalt_index.GENERIC_ARCHES
        self.gguf = self.qwen or self.generic
        cfg = args.models[args.model_id]
        index, md = qalt_index.load(cfg) if self.gguf else (None, None)
        self.recurrent_gguf = self.generic and bool(index.hybrid)
        self.chat = Template(args.quant, md, cfg)
        if not self.gguf:
            text.validate(env, False, cfg)
            if "TC_PREWARM_RAM" in env and cfg.get("expert_rank"):
                env["TC_PREWARM_RAM"] = str(text.ROOT / cfg["expert_rank"])
        for key in list(os.environ):
            if key.startswith("TC_"):
                # Covers TC_MTP, TC_SPARK_PATH, TC_SPARK_DK, TC_SPARK_SLOTS, TC_SPARK_TWO.
                del os.environ[key]
        if "QALT_SPARK_GPU_SAMPLE" not in env:
            os.environ.pop("QALT_SPARK_GPU_SAMPLE", None)
        os.environ.update(env)
        if self.qwen:
            os.environ.pop("TC_TENSOR_PREFILL", None)
        if self.gguf and args.qwen_tensor:
            if args.tc_prefill:
                os.environ["TC_TENSOR_PREFILL"] = "1"
            dll = text.cublas_dir(argparse.ArgumentParser())
            if IS_WINDOWS:
                os.environ["PATH"] = str(dll) + os.pathsep + os.environ["PATH"]
            else:
                prev = os.environ.get("LD_LIBRARY_PATH", "")
                os.environ["LD_LIBRARY_PATH"] = str(dll) + (os.pathsep + prev if prev else "")
        if self.qwen and cfg.get("expert_rank"):
            os.environ["TC_QWEN_RANK"] = str(text.ROOT / cfg["expert_rank"])
        self.spec_cfg = None
        self.uses_dspark = False
        self.draft_vocab = None
        if not self.gguf and args.layer_prefill:
            self.spec_cfg = deepseek_spec(cfg, args.quant)
            if self.spec_cfg and self.spec_cfg["mtp_max"]:
                paths = qalt_config.deepseek(cfg)
                eagle = paths.get("eagle")
                dspark = paths.get("dspark")
                if dspark is not None and dspark.is_file() and not eagle:
                    os.environ["TC_MTP"] = "1"
                    os.environ["TC_SPARK_PATH"] = str(dspark)
                    if cfg.get("dspark_dk") is not None:
                        os.environ["TC_SPARK_DK"] = str(cfg["dspark_dk"])
                    self.uses_dspark = True
                    self.draft_vocab = None
                else:
                    self.uses_dspark = False
                    checkpoint = eagle
                    if checkpoint is not None and checkpoint.is_file():
                        text.eagle_env(checkpoint, os.environ, argparse.ArgumentParser())
                    else:
                        self.spec_cfg["mtp_max"] = 0
                        if not self.spec_cfg["prompt_lookup"]:
                            self.spec_cfg = None
        if self.qwen:
            # Model configuration owns the worker's native MTP settings.
            for key in ("TC_QWEN_MTP_DIR", "TC_QWEN_MTP_CACHE"):
                os.environ.pop(key, None)
        if self.qwen and cfg.get("spec_max", 7):
            if cfg.get("mtp_dir") and cfg.get("mtp_max", 4):
                directory = text.ROOT / cfg["mtp_dir"]
                if directory.is_dir():
                    os.environ["TC_QWEN_MTP_DIR"] = str(directory)
                    os.environ["TC_QWEN_MTP_CACHE"] = str(cfg.get("mtp_cache_experts", 96))
            if cfg.get("prompt_lookup") or "TC_QWEN_MTP_DIR" in os.environ:
                self.spec_cfg = cfg
        if self.generic and cfg.get("prompt_lookup") and cfg.get("spec_max",7):
            self.spec_cfg = dict(cfg,mtp_max=0)
        self.logits = np.empty(len(self.chat.bpe.names), np.float32)
        self.reports = c.create_string_buffer(88 * 40)
        if IS_WINDOWS:
            # The DLL prints the allocation after WDDM headroom adjustments. Capture
            # only while loading the DLL, then restore and replay stderr.
            # /MT gives the DLL its own CRT, which snapshots STD_ERROR_HANDLE
            # when loaded. Keep that handle alive until decoder_close.
            import msvcrt
            log = self.native_log = tempfile.TemporaryFile(dir=text.ROOT, buffering=0)
            win = c.WinDLL("kernel32")
            win.GetStdHandle.restype = c.c_void_p
            win.SetStdHandle.argtypes = [c.c_int, c.c_void_p]
            saved = win.GetStdHandle(-12)
            try:
                win.SetStdHandle(-12, msvcrt.get_osfhandle(log.fileno()))
                self.lib = load_library(runner=True)
            finally:
                win.SetStdHandle(-12, saved)
        else:
            # Linux: the .so writes to the inherited stderr; no handle swap needed.
            self.native_log = log = tempfile.TemporaryFile(dir=text.ROOT, buffering=0)
            self.lib = load_library(runner=True)
        self.ptr = self.lib.qalt_open(args.arch.encode(), args.model_id.encode(), args.quant.encode(),
            env.get("TC_MODEL_DIR","").encode(), env.get("TC_AUX_DIR","").encode(),
            c.byref(index) if index else None, args.ctx, cfg.get("gpu_mib",GPU_MIB), cfg.get("ram_mib",HOST_MIB))
        log.seek(0)
        diagnostics = log.read().decode(errors="replace")
        print(diagnostics, file=sys.stderr, end="")
        self.check(self.ptr)
        self.ced = not self.gguf and args.spark_ced and args.quant in ("IQ2_XS", "IQ2_XXS")
        if self.ced:
            self.lib.qalt_prefill_ced.argtypes = [c.c_void_p, c.c_void_p, c.c_int, c.c_void_p, PrefillProgress]
            self.lib.qalt_prefill_ced.restype = c.c_int
        if self.qwen or self.spec_cfg:
            telemetry.engine["mtp_enabled"] = self.lib.qalt_draft_status(self.ptr, None, None) > 0
        if self.spec_cfg and telemetry.engine["mtp_enabled"]:
            if getattr(self, "uses_dspark", False):
                self.draft_vocab = None
            else:
                vocab = directory / "draft_vocab.bin" if self.qwen else os.environ["TC_EAGLE_LIST"]
                self.draft_vocab = np.fromfile(vocab, dtype="<i4")
        spec = self.lib.qalt_spec(self.ptr).contents
        require(spec.arch_name.decode()==args.arch and spec.vocab_size==len(self.logits) and
                spec.max_ctx==args.ctx, "incompatible native model descriptor")
        telemetry.engine.update({k:getattr(spec,k) for k,_ in ModelSpec._fields_[3:]})
        self.alloc = {k: int(v) for k, v in re.findall(
            r"\b(gpu_cache_mib|ram_actual_mib|gpu_experts|host_experts|timeline_bytes)=(\d+)", diagnostics)}
        size = self.alloc.pop("timeline_bytes", None)
        warm = re.search(r"\bprewarm_s=([\d.]+)", diagnostics)
        self.alloc.update(kv_bytes=size, timeline_mib=round(size/MIB, 2) if size else None,
                          prewarm_s=float(warm[1]) if warm else 0)
        if not args.prewarm_ram:
            self.alloc.update(gpu_experts=0, host_experts=0)
        self.started = clock()
        self.mode = telemetry.engine["prefill_mode"]
        self.tensor_available = args.qwen_tensor if self.gguf else args.tc_prefill
        if self.gguf:
            self.check(self.lib.decoder_set_policy(self.ptr, PRESETS.index(args.preset),
                                                    BUDGETS[self.mode], args.tc_prefill) == 0)
        self.lib.kv_limit = MAX_QWEN_BODY if self.gguf else MAX_BODY
        self.kv = KVSlotManager(self, disk_index(args, vocab=len(self.logits) if self.generic else None))
        # A lazy first CUDA launch can cost seconds even for one token.
        # Warm the resident-only path before advertising readiness. No
        # persisted body is opened until a real request matches its IDs.
        if not self.gguf and self.kv.disk.entries and self.mode == "vram-only" and args.tc_prefill:
            # Cross the 512-key threshold so the sparse selector and
            # batched kernels used by the next user suffix are resident.
            self.prefill([0, 128803, *range(256, 790), 128804, 128822], lambda: None, manual=True)
            self.kv.active.buf.export(self)
            self.kv.active.buf.restore(self)
            self.check(self.lib.decoder_reset(self.ptr) == 0)

    @property
    def policy(self):
        a = self.args
        cap = a.prefill_ram_cap if self.mode == "ram-cap" else ""
        key = f"{a.preset}/{self.mode}/{cap}/{a.tc_prefill}/{a.layer_prefill}"
        if not self.gguf and (self.ced or a.spark_encoder_cache or a.spark_fill_empty):
            key += f"/spark-{int(self.ced)}{int(a.spark_encoder_cache)}{int(a.spark_fill_empty)}"
        if not self.gguf and (getattr(a, "spark_decode_cache", False) or getattr(a, "spark_encoder_cap", None)
                              or getattr(a, "spark_lfu_decay", None) or "TC_ADMISSION" in os.environ
                              or "TC_SPARK_TINYLFU" in os.environ or "TC_SPARK_CED_ENCODER_LAYERS" in os.environ):
            key += (f"/dcache-{int(bool(getattr(a, 'spark_decode_cache', False)))}"
                    f"-cap={os.environ.get('TC_SPARK_ENCODER_CAP', '384')}"
                    f"-lfu={os.environ.get('TC_LFU_DECAY', '32')}"
                    f"-adm={int('TC_ADMISSION' in os.environ or 'TC_SPARK_TINYLFU' in os.environ)}"
                    f"-el={os.environ.get('TC_SPARK_CED_ENCODER_LAYERS', 'auto')}")
        if not self.gguf and a.tc_prefill:
            # Never extend a snapshot with differently rounded states.
            key += "".join(f"/{k}={os.environ[k]}" for k in PREFILL_ROUNDING if k in os.environ)
        if self.qwen and self.mode != "full":
            key += f"/{self.alloc.get('gpu_experts')}/{self.alloc.get('host_experts')}"
        return key

    def configure(self, req):
        a = self.args
        policy = policy_options(a, self.telemetry.engine, req)
        preset, mode = policy["preset"], policy["prefill_mode"]
        tc = self.tensor_available and (self.qwen or preset != "exact")
        self.check(self.lib.decoder_set_policy(self.ptr, PRESETS.index(preset), BUDGETS[mode], tc) == 0)
        result = dict(preset=preset, prefill_mode=mode, tc_prefill=tc)
        with self.telemetry.lock:
            a.preset, self.mode, a.tc_prefill = preset, mode, tc
            a.prefill_zero_ssd = mode == "zero-ssd"
            a.prefill_vram_only = mode == "vram-only"
            a.prefill_ram_cap = 16 if mode == "cap16" else None
            self.telemetry.engine.update(result, snapshot_available=self.kv.active.policy == self.policy)
        return result

    def save_snapshot(self, req):
        require(set(req) <= {"label", "prefix_length"}, "expected label or prefix_length")
        active = self.kv.active
        ids = active.history
        n = req.get("prefix_length", len(ids))
        label = req.get("label", active.label)
        require(type(n) is int and 0 < n <= len(ids), "invalid or empty committed prefix")
        require(isinstance(label, str) and len(label) <= 64, "invalid label")
        require(active.policy == self.policy, "select the original policy or generate a new turn")
        if n == len(ids):
            return self.kv.save(ids, label)
        # Preserve the active timeline. An arbitrary old cut may precede the
        # live ring, so replay only from the closest available checkpoint.
        backup = active.buf
        backup.export(self)
        tmp = HostBuffer(self.lib)
        try:
            self.prefill(ids[:n], lambda: None, manual=True)
            return self.kv.disk.save(ids[:n], tmp.export(self), self.policy, label, self.logits.tobytes())
        finally:
            tmp.close()
            backup.restore(self)

    def check(self, ok):
        if not ok:
            raise RuntimeError(self.lib.twin_error() or "invalid decoder state")

    def step(self, token):
        self.check(self.lib.decoder_step(self.ptr, token, 0, self.reports) == -2)

    def predict(self, token):
        self.check(self.lib.decoder_eval(self.ptr, c.byref(c.c_int(token)), 1, self.logits.ctypes.data) == 0)

    def prefill_segment(self, buf, start, end, poll):
        # ctypes callbacks must never let a Python exception escape to C.
        errors = []
        @PrefillProgress
        def progress(done):
            try:
                if self.telemetry.active:
                    self.telemetry.active["prefilled_tokens"] = start + done
                poll()
                return 0
            except BaseException as exc:
                errors.append(exc)
                return 1

        rc = self.lib.qalt_prefill_ced(self.ptr, c.byref(buf, 4*start), end-start,
                                       self.logits.ctypes.data, progress)
        if errors:
            raise errors[0]
        self.check(rc >= 0)
        self.ced_skipped += rc

    def prefill(self, ids, poll, manual=False):
        self.ced_skipped = 0
        if not manual:
            self.kv.select(ids)
            if self.kv.full_hit:
                # Saved prompt logits let sampling continue without rolling
                # back the final input or replaying a Tensor Core chunk.
                self.telemetry.prefix(len(ids))
                return len(ids)
        buf = (c.c_int * len(ids))(*ids)
        start = self.lib.decoder_prepare_prefix(self.ptr, buf, len(ids))
        self.check(0 <= start < len(ids))
        cut = None
        if not manual:
            if not start:
                self.kv.origin = "miss"
            self.telemetry.prefix(start)
            if (self.args.auto_snapshot and len(ids) >= 512 and
                    not self.kv.disk.match(ids, self.policy)):
                # Native DeepSeek user-role delimiter follows system + tools.
                user = ids.index(128803) if not self.gguf and 128803 in ids else 0
                cut = user if self.args.layer_prefill and 128 <= user and start < user else len(ids)

        def persist():
            try:
                self.kv.save(ids[:cut], "System + tools" if cut < len(ids) else "Prompt", self.logits.tobytes())
            except (OSError, ValueError, MemoryError) as exc:
                print("Auto-snapshot skipped:", repr(exc), file=sys.stderr)

        if self.ced and self.args.tc_prefill and not self.telemetry.engine.get("mtp_enabled"):
            # Separate the system snapshot from the main prompt. Each segment
            # rebuilds its decoder tail before any KV or logits can be exported.
            if cut and cut < len(ids):
                self.prefill_segment(buf, start, cut, poll)
                persist()
                start_main = cut
            else:
                start_main = start
            self.prefill_segment(buf, start_main, len(ids), poll)
            if cut == len(ids):
                persist()
        elif self.args.layer_prefill:
            # Poll for disconnects at native checkpoint boundaries.
            interval = 2048 if self.args.tc_prefill else 1024
            at = start
            while at < len(ids):
                end = min(len(ids), (at // interval + 1) * interval)
                if cut and at < cut < end:
                    end = cut
                self.check(self.lib.decoder_prefill(self.ptr, c.byref(buf, 4*at), end-at,
                                                     self.logits.ctypes.data, None, None) >= 0)
                at = end
                if cut == end:
                    persist()
                poll()
        else:
            for i in range(start, len(ids)-1):
                self.step(ids[i])
                if i % 32 == 0:
                    poll()
            self.predict(ids[-1])
            if cut:
                persist()
        if not manual:
            self.kv.active.commit(ids, self.telemetry.active["source"], self.policy)
            with self.telemetry.lock:
                self.telemetry.slots = self.kv.summary()
                self.telemetry.snapshots = self.kv.disk.summary()
        return start

    def reset(self, all_slots=False):
        self.kv.reset(all_slots)
        self.cached = 0
        self.failed = self.lib.decoder_reset(self.ptr) != 0
        self.telemetry.finish(self)

    def stats(self):
        counters = (c.c_uint64*7)()
        self.check(self.lib.qalt_stats(self.ptr, counters)==0)
        return counters

    def generate(self, ids, out, limit, temp, top_p, poll, source, on_prefix=None,
                 penalties=None, loop_action="conclude"):
        from reasoning_loop import CONCLUDE_MESSAGE, PenaltyTracker, ReasoningLoopGuard
        pen = penalties if penalties is not None else PenaltyTracker()
        guard = ReasoningLoopGuard(loop_action)
        conclude_ids = self.chat.encode_fragment(CONCLUDE_MESSAGE) if loop_action == "conclude" else []
        before = self.stats()
        start = clock()
        self.telemetry.begin(source, len(ids), start)
        try:
            poll()
            cached = self.prefill(ids, poll)
            after_prefill = self.stats() if not self.gguf else None
            if on_prefix:
                on_prefix(len(ids), cached)
            decode = codecs.getincrementaldecoder("utf8")("replace")
            finish = "length"
            generated = []
            spec = None
            if self.spec_cfg:
                from qwen_spec import Speculator
                spec = Speculator(self, ids, self.spec_cfg, temp, top_p, penalties=pen)
            queue = []
            forced_queue = []
            for i in range(limit):
                from_forced = False
                if forced_queue:
                    self.step(token)
                    if spec and spec.lookup:
                        spec.lookup.append(token)
                    token = forced_queue.pop(0)
                    from_forced = True
                elif i and spec:
                    if not queue:
                        queue = spec.batch(token, limit-i)
                        batch_start = i
                    token = queue.pop(0)
                elif i and self.generic and not temp and not pen.active:
                    token = self.lib.decoder_step(self.ptr, token, 1, None)
                    self.check(token >= 0)
                else:
                    if i:
                        self.predict(token)
                    token = sample(self.logits, temp, top_p, penalties=pen)
                generated.append(token)
                pen.add(token)
                now = clock()
                if not i:
                    first = now
                self.telemetry.token(i, first, now, out.thinking)
                poll()
                eos = token in self.chat.eog if self.chat.generic else token == self.chat.eos
                piece = ""
                was_thinking = out.thinking
                in_tool = out.block is not None
                if not eos:
                    piece = decode.decode(self.chat.bpe.raw(token))
                    out.feed(piece)
                stopped = eos or out.done
                guard_action = None
                if not stopped and not from_forced and not forced_queue and piece:
                    guard_action = guard.feed(piece, was_thinking and out.thinking, in_tool or out.block is not None)
                    if guard_action == "stop":
                        stopped = True
                    elif guard_action == "conclude":
                        if queue:
                            queue.clear()
                        if conclude_ids and (limit - i - 1) >= len(conclude_ids) + 1:
                            forced_queue = list(conclude_ids)
                        else:
                            stopped = True
                if i and spec and not from_forced and (not queue or stopped):
                    spec.commit(generated[batch_start:])
                    now = clock()
                if stopped:
                    finish = "tool_calls" if out.calls else "stop"
                    break
            if not out.done and (finish != "length" or out.block is None):
                out.feed(decode.decode(b"", final=True), final=True)
            self.step(token)
            self.cached = self.lib.decoder_finish_turn(self.ptr)
            self.check(self.cached == len(ids) + i + 1)
            self.kv.active.commit(ids+generated, source, self.policy)
        except Exception:
            self.reset()
            raise
        ttft = first-start
        metrics = dict(kv_source=self.kv.origin, restore_ms=self.kv.restore_ms, prompt=len(ids), cached=cached, new=len(ids)-cached,
                       prefill_tok_s=round((len(ids)-cached)/ttft, 4), ttft_s=round(ttft, 6),
                       completion=i+1, decode_tok_s=round(i/(now-first), 4) if i else 0,
                       tool_calls=len(out.calls), finish_reason=finish)
        if spec:
            metrics.update(spec.metrics())
        metrics.update(guard.metrics())
        gpu, ram, ng, nh, io, kv, tokens = self.stats()
        if after_prefill is not None:
            metrics.update(ced_skipped_tokens=self.ced_skipped,
                           prefill_read_mb=round((after_prefill[4]-before[4])/1e6, 3),
                           decode_read_mb=round((io-after_prefill[4])/1e6, 3),
                           prefill_gpu_experts=after_prefill[2])
        with self.telemetry.lock:
            self.telemetry.engine.update(gpu_experts=ng, host_experts=nh)
            self.telemetry.engine["ssd_mb_tok"] = round((io-before[4])/1e6/max(1,tokens-before[6]),6)
            if self.gguf:
                self.telemetry.engine.update(gpu_cache_mib=round(gpu/MIB), ram_actual_mib=round(ram/MIB),
                    gpu_experts=ng,host_experts=nh,kv_bytes=kv,timeline_mib=round(kv/MIB,2))
        self.telemetry.finish(self, metrics)
        print(dumps(metrics), flush=True)
        usage = dict(prompt_tokens=len(ids), completion_tokens=i+1, total_tokens=len(ids)+i+1,
                     prompt_tokens_details=dict(cached_tokens=cached))
        return finish, usage, metrics


class Handler(BaseHTTPRequestHandler):
    timeout = 30
    wbufsize = 0
    streaming = False
    anthropic = False

    def log_request(self, code="-", size="-"):
        # Avoid an unbounded stream of polling logs when managed over pipes.
        if self.path != "/api/status" or code != 200:
            super().log_request(code, size)

    def reply(self, data, status=200):
        body = dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def error(self, status, message, code=None):
        if self.anthropic:
            kind = {403: "permission_error", 404: "not_found_error", 503: "overloaded_error",
                    529: "overloaded_error"}.get(status, "invalid_request_error" if status < 500 else "api_error")
            data = dict(type="error", error=dict(type=kind, message=message))
            return self.event(data) if self.streaming else self.reply(data, status)
        data = dict(error=dict(message=message, type="invalid_request_error" if status < 500
                               else "server_error", code=code, param=None))
        if self.streaming:
            self.event(data)
            self.event(None)
        else:
            self.reply(data, status)

    def do_GET(self):
        a = self.server.args
        path = urlsplit(self.path).path
        model = dict(id=a.model_id, object="model", owned_by="qalt-local", engine_name=ENGINE_NAME, created=self.server.created,
                     context_length=a.ctx, max_model_len=a.ctx, max_context_length=a.ctx)
        if path in ("/", "/chat"):
            ui = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chat.html")
            if not os.path.isfile(ui):
                return self.error(404, "Chat UI missing")
            with open(ui, "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path == "/api/status":
            self.reply(self.server.telemetry.snapshot())
        elif path == "/api/kv-snapshot/list":
            t = self.server.telemetry
            with t.lock:
                snapshots = t.snapshots
            self.reply(dict(snapshots=snapshots))
        elif path == "/health":
            e = self.server.telemetry.snapshot()["engine"]
            state, mode = e["state"], e["prefill_mode"]
            cap = {"vram-only": 0, "cap16": 16, "ram-cap": a.prefill_ram_cap}.get(mode)
            self.reply(dict(engine_name=ENGINE_NAME, status="ok" if e["loaded"] and state != "error" else state,
                            model=a.model_id, ctx=a.ctx, loaded=e["loaded"], preset=e["preset"],
                            tc_prefill=e["tc_prefill"], prefill_mode=mode, prefill_zero_ssd=mode == "zero-ssd",
                            prefill_ram_cap=cap, gpu_cache_mib=e["gpu_cache_mib"], ram_actual_mib=e["ram_actual_mib"],
                            cached_tokens=e["cached_tokens"], uptime_s=e["uptime_s"]), 503 if state == "error" else 200)
        elif path == "/api/models":
            self.reply(dict(model=a.model_id, available_models=list(a.models),
                            models=[dict(id=k,arch=v["arch"],quant=v["quant"]) for k,v in a.models.items()]))
        elif path == "/v1/models":
            self.reply(dict(object="list", engine_name=ENGINE_NAME, arch=a.arch, available_models=list(a.models),
                            engine=dict(arch=a.arch, available_models=list(a.models)), data=[dict(model,arch=a.arch)]))
        elif path == "/v1/models/" + a.model_id:
            self.reply(model)
        else:
            self.error(404, "Unknown endpoint")

    def event(self, obj):
        if self.anthropic:
            self.wfile.write(f"event: {obj['type']}\ndata: {dumps(obj)}\n\n".encode())
            return
        data = dumps(obj) if obj is not None else "[DONE]"
        self.wfile.write(f"data: {data}\n\n".encode())

    def poll(self):
        if self.server.stopping.is_set():
            raise ConnectionAbortedError()
        if select.select([self.connection], [], [], 0)[0] and not self.connection.recv(1, socket.MSG_PEEK):
            raise ConnectionAbortedError()
        if self.streaming and clock() - self.heartbeat > 10:
            self.wfile.write(b": keep-alive\n\n")
            self.heartbeat = clock()

    def do_POST(self):
        url = urlsplit(self.path)
        path, server = url.path, self.server
        self.anthropic = path == "/v1/messages"
        if path not in ("/v1/messages", "/api/reset-kv", "/v1/chat/completions", "/api/config", "/api/model/load",
                        "/api/model/unload", "/api/kv-snapshot/save", "/api/kv-snapshot/clear"):
            return self.error(404, "Unknown endpoint")
        control = path.startswith("/api/")
        t = server.telemetry
        auto = not control and (t.power["auto_load"] or "1" in parse_qs(url.query).get("auto_load", []))
        origin = self.headers.get("Origin")
        if (control or auto) and origin and origin != "http://" + self.headers.get("Host", ""):
            return self.error(403, "Cross-origin control denied")
        try:
            length = int(self.headers.get("Content-Length", 0))
            require(0 <= length <= 4*1024*1024 and (control or length), "expected JSON of at most 4 MiB")
            req = json.loads(self.rfile.read(length)) if length else {}
            require(isinstance(req, dict), "expected a JSON object")
            if self.anthropic:
                req = messages_api.translate(req)
                require(req["max_tokens"] <= server.args.ctx, "max_tokens exceeds context length")
            if path == "/api/model/load":
                if not server.start_load(req):
                    return self.error(409, "Model already loaded or busy")
                return self.reply(dict(status="loading", loaded=False), 202)
            if path == "/api/model/unload":
                require(not req, "expected empty request")
                if not server.gate.acquire(False):
                    return self.error(409, "Decoder busy, retry later")
                try:
                    server.release_model(reason="manual")
                finally:
                    server.gate.release()
                return self.reply(dict(status="standby", loaded=False))
            changes = {}
            if path == "/api/config":
                if "auto_load" in req:
                    require(type(req["auto_load"]) is bool, "auto_load must be boolean")
                    changes["auto_load"] = req.pop("auto_load")
                if "idle_unload_min" in req:
                    value = req.pop("idle_unload_min")
                    require(type(value) in (int, float) and value >= 0 and math.isfinite(value * 60),
                            "idle_unload_min must be a finite non-negative number")
                    changes["idle_unload_min"] = float(value)
                if changes and not req:
                    return self.reply(t.configure_power(changes))
            state = t.engine["state"]
            if state == "standby" and not auto:
                return self.error(503, "Model in standby. POST /api/model/load first.", "model_standby")
            elif state == "loading":
                if self.anthropic:
                    return self.error(503, "Engine loading...")
                if not auto or not req.get("messages"):
                    return self.reply({"error": "Engine loading..."}, 503)
            if not server.gate.acquire(timeout=0 if control or self.anthropic else 240 if auto else 30):
                return self.error(409 if control else 503, "Decoder busy, retry later")
            try:
                self.poll()
                # Recheck after waiting: a concurrent unload may have won the gate.
                if auto and t.engine["state"] == "standby":
                    require(isinstance(req.get("messages"), list) and req["messages"], "expected messages")
                    if not self.anthropic and req.get("model", server.args.model_id) != server.args.model_id:
                        return self.error(404, "Unknown model", "model_not_found")
                    server.start_load({}, auto=True)
                    self.poll()
                if not server.worker:
                    return self.error(503, "Model unavailable. POST /api/model/load to retry.", "model_unavailable")
                client = self.headers.get("X-QALT-Client", self.headers.get("X-5090v24-Client"))
                if not control:
                    t.last_activity_ts = clock()
                self.forward(path, req, "anthropic" if self.anthropic else "web" if client == "web" else "api", changes)
            finally:
                if not control and t.engine["loaded"]:
                    t.last_activity_ts = clock()
                server.gate.release()
        except InsufficientVRAM as exc:
            self.error(503, str(exc), "insufficient_vram")
        except (ConnectionError, TimeoutError):
            self.close_connection = True
        except (ValueError, TypeError, OverflowError, RecursionError) as exc:
            self.error(400, str(exc))

    def forward(self, path, req, source, changes):
        # Drain through the final state even if the client stops reading.
        # No later request can consume a previous turn's tokens.
        server = self.server
        server.cancel.clear()
        try:
            server.pipe.send((path, req, source))
            while True:
                if not server.pipe.poll(.15):
                    kind, data = "tick", None
                else:
                    kind, data = server.pipe.recv()
                if kind in ("progress", "state"):
                    server.publish(data)
                    if kind == "state":
                        continue
                if kind == "done":
                    server.publish(data)
                    return
                if server.cancel.is_set():
                    continue
                try:
                    if kind == "stream":
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.streaming = True
                        self.heartbeat = clock()
                    elif kind == "event":
                        self.event(data)
                    elif kind == "reply":
                        if changes and data[1] == 200:
                            data[0].update(server.telemetry.configure_power(changes))
                        self.reply(*data)
                    elif kind == "error":
                        self.error(*data)
                    else:
                        self.poll()
                except OSError:
                    server.cancel.set()
                    self.close_connection = True
        except (EOFError, OSError) as exc:
            print("Decoder worker disconnected:", repr(exc), file=sys.stderr)
            server.release_model("error")
            self.error(503, "Decoder unavailable, reload the model")


class DecoderSession:
    """One decoder process per load. CUDA and the static DLL CRT die with it."""
    def __init__(self, pipe, cancel, engine):
        self.pipe, self.cancel, self.engine = pipe, cancel, engine
        self.t = engine.telemetry
        self.last_progress = 0

    def publish(self, kind="state"):
        t = self.t
        self.pipe.send((kind, (t.engine, t.active, getattr(t, "turn_start", 0), t.slots, t.snapshots, t.turns)))

    def poll(self):
        if self.cancel.is_set():
            raise ConnectionAbortedError()
        if self.t.active and clock() - self.last_progress >= .05:
            self.pipe.send(("progress", (self.t.engine, self.t.active, self.t.turn_start)))
            self.last_progress = clock()

    def reply(self, data, status=200):
        self.publish()
        self.pipe.send(("reply", (data, status)))

    def error(self, status, message, code=None):
        self.pipe.send(("error", (status, message, code)))

    def event(self, data):
        if data is None:
            self.publish()
        self.pipe.send(("event", data))

    def dispatch(self, path, req, source):
        self.streaming = False
        engine = self.engine
        if engine.failed:
            return self.error(503, "Decoder failed, unload and reload the model")
        if path in ("/v1/chat/completions", "/v1/messages"):
            return self.complete(engine, req, source)
        if path == "/api/config":
            return self.reply(engine.configure(req))
        if path == "/api/reset-kv":
            engine.reset(all_slots=True)
            if engine.failed:
                return self.error(503, "Decoder reset failed")
            return self.reply(dict(status="ok", cached_tokens=0))
        if path == "/api/kv-snapshot/save":
            result = engine.save_snapshot(req)
        else:
            engine.kv.disk.clear()
            result = dict(status="ok")
        self.t.snapshots = engine.kv.disk.summary()
        self.reply(result)

    def complete(self, engine, req, source):
        a = engine.args
        adapter = messages_api.Response(req["model"], self.event if req["stream"] else None) if source == "anthropic" else None
        if not adapter and req.get("model", a.model_id) != a.model_id:
            return self.error(404, "Unknown model", "model_not_found")
        stops = req.get("stop") or []
        stops = [stops] if isinstance(stops, str) else stops
        require(isinstance(stops, list) and len(stops) <= 16 and
                all(isinstance(s, str) and 0 < len(s) <= 512 for s in stops), "invalid stop")
        temp = float(req["temperature"]) if req.get("temperature") is not None else 0
        top_p = float(req["top_p"]) if req.get("top_p") is not None else 1
        require(0 <= temp <= 2 and 0 < top_p <= 1, "invalid temperature or top_p")
        presence = float(req["presence_penalty"]) if req.get("presence_penalty") is not None else float(getattr(a, "presence_penalty", 0.0))
        frequency = float(req["frequency_penalty"]) if req.get("frequency_penalty") is not None else float(getattr(a, "frequency_penalty", 0.0))
        repetition = float(req["repetition_penalty"]) if req.get("repetition_penalty") is not None else float(getattr(a, "repetition_penalty", 1.0))
        require(-2 <= presence <= 2 and -2 <= frequency <= 2 and 0.5 <= repetition <= 2.0,
                "invalid presence_penalty, frequency_penalty or repetition_penalty")
        loop_action = req.get("reasoning_loop") if req.get("reasoning_loop") is not None else getattr(a, "reasoning_loop", "conclude")
        require(loop_action in ("off", "stop", "conclude"), "invalid reasoning_loop")
        limit = req.get("max_completion_tokens")
        if limit is None:
            limit = req.get("max_tokens")
        if limit is None:
            limit = 4096
        require(type(limit) is int and limit > 0, "expected a positive token limit")
        include_usage = (req.get("stream_options") or {}).get("include_usage")
        prompt, thinking, allowed, prefix = engine.chat.render(req)
        ids = engine.chat.encode(prompt)
        if len(ids) >= a.ctx or (adapter and len(ids)+limit > a.ctx):
            detail = f" Requested output is {limit} tokens." if adapter else ""
            return self.error(400, f"This model's maximum context length is {a.ctx} tokens. "
                              f"The prompt contains {len(ids)} tokens.{detail}", "context_length_exceeded")
        meta = dict(id="chatcmpl-" + uuid.uuid4().hex, created=int(time.time()), model=a.model_id,
                    object="chat.completion.chunk" if req.get("stream") else "chat.completion")

        def chunk(delta, finish=None):
            if self.streaming:
                self.event(dict(**meta, choices=[dict(index=0, delta=delta, finish_reason=finish)]))

        if req.get("stream"):
            self.pipe.send(("stream", None))
            self.streaming = True
            if not adapter:
                chunk(dict(role="assistant"))
        out = Output(thinking, allowed, stops, adapter.emit if adapter else chunk,
                     (req.get("tools") or []) if engine.chat.qwen else None, engine.chat.bare_json)
        if prefix:
            out.feed(prefix)
        from reasoning_loop import PenaltyTracker
        penalties = PenaltyTracker(presence, frequency, repetition)
        try:
            finish, usage, metrics = engine.generate(ids, out, min(limit, a.ctx-len(ids)),
                                                     temp, top_p, self.poll, source, adapter.start if adapter else None,
                                                     penalties=penalties, loop_action=loop_action)
        except (ValueError, RecursionError) as exc:
            return self.error(500, f"Invalid model output ({exc})")
        extra = {}
        if engine.generic:
            extra["timings"] = {k:metrics[k] for k in ("ttft_s","prefill_tok_s","decode_tok_s","cached","new")}
        if "spec_steps" in metrics:
            extra["timings"] = {k: metrics[k] for k in (*SPEC_KEYS, "ttft_s", "prefill_tok_s", "decode_tok_s")}
        if "prefill_read_mb" in metrics:
            extra.setdefault("timings", {}).update({k: metrics[k] for k in (*PREFILL_KEYS, "ttft_s", "prefill_tok_s", "decode_tok_s")})
        if adapter:
            self.publish()
            message = adapter.finish(finish, out.stop_sequence, usage["completion_tokens"], **extra)
            if not self.streaming:
                self.reply(message)
            return
        if self.streaming:
            chunk({}, finish)
            if include_usage:
                if source == "web":
                    extra["metrics"] = dict(ttft_s=metrics["ttft_s"], prefill_tok_s=metrics["prefill_tok_s"],
                                            decode_tok_s=metrics["decode_tok_s"], cached_tokens=metrics["cached"],
                                            new_tokens=metrics["new"], **{k: metrics[k] for k in SPEC_KEYS if k in metrics})
                self.event(dict(**meta, choices=[], usage=usage, **extra))
            self.event(None)
        else:
            self.reply(dict(**meta, choices=[dict(index=0, message=out.message(),
                                                  finish_reason=finish)], usage=usage, **extra))


def decoder_worker(pipe, cancel):
    args, env, policy, turns = pipe.recv()
    t = Telemetry(args, env)
    t.turns = turns
    engine = Engine(args, env, t)
    try:
        if policy:
            engine.configure(policy)
        t.engine.update(loaded=True, **engine.alloc)
        t.finish(engine)
        session = DecoderSession(pipe, cancel, engine)
        session.publish()
        while True:
            command = pipe.recv()
            if command is None:
                break
            try:
                session.dispatch(*command)
            except ConnectionAbortedError:
                pass
            except (ValueError, KeyError, TypeError, AttributeError, OverflowError, RecursionError,
                    jinja2.TemplateError) as exc:
                session.error(400, str(exc))
            except Exception as exc:
                print("inference error", repr(exc), file=sys.stderr)
                session.error(500, "Decoder failed")
            session.publish("done")
    finally:
        engine.kv.close()
        engine.lib.decoder_close(engine.ptr)
        engine.native_log.close()
        print("Decoder closed", flush=True)


class Server(ThreadingHTTPServer):
    allow_reuse_address = False
    daemon_threads = False

    def initialize(self, args, env):
        self.args, self.env = args, env
        self.stopping = threading.Event()
        self.timeout = .3
        self.created = int(time.time())
        self.telemetry = Telemetry(args, env)
        self.gate = threading.Lock()
        self.worker = self.loader = self.pipe = None
        self.cancel = mp.Event()
        self.policy = {}
        self.release_model()
        if args.standby:
            try:
                index = disk_index(args, readonly=True)
                if index:
                    self.telemetry.snapshots = index.summary()
            except OSError as exc:
                print("Snapshot index unavailable:", exc, file=sys.stderr)
        else:
            try:
                self.start_load({})
            except InsufficientVRAM as exc:
                print(exc, file=sys.stderr)

    def publish(self, data):
        t = self.telemetry
        with t.lock:
            t.engine, t.active, t.turn_start = data[:3]
            if len(data) > 3:
                t.slots, t.snapshots, t.turns = data[3:]
            if t.engine["prefill_mode"] in BUDGETS and len(data) > 3:
                self.policy = {k: t.engine[k] for k in ("preset", "prefill_mode")}

    def start_load(self, req, *, auto=False):
        # Automatic wake keeps the caller's gate through load AND the first turn.
        if not auto and not self.gate.acquire(False):
            return False
        handed_off = False
        try:
            if self.worker or self.stopping.is_set():
                return False
            t = self.telemetry
            model = req.pop("model",self.args.model_id)
            require(isinstance(model,str) and model in self.args.models,"unknown model")
            candidate = copy.copy(self.args)
            select_model(candidate,model)
            changed = model != self.args.model_id
            force = req.pop("force", False)
            require(type(force) is bool, "force must be boolean")
            allow_yield = req.pop("allow_yield", True)
            require(type(allow_yield) is bool, "allow_yield must be boolean")
            replacement = Telemetry(candidate,self.env) if changed else None
            current = replacement.engine if changed else t.engine
            policy = policy_options(candidate,current,req) if req else ({} if changed else self.policy)
            if auto or not force:
                try:
                    free = free_vram_mib()
                    guard = self.args.vram_guard_mib
                    if free < guard and allow_yield and run_hook(self.args.hooks, "pre_load_yield_cmd"):
                        self.yielded = True
                        for _ in range(17):
                            free = free_vram_mib()
                            if free >= guard:
                                break
                            time.sleep(.5)
                    if free < guard:
                        raise InsufficientVRAM(f"Insufficient free GPU VRAM ({free} MiB free, need >= {guard} MiB). "
                                               "Unload other GPU models first.")
                except InsufficientVRAM as exc:
                    self.resume_hook()
                    # Surface a blocked API wake to an already-open console as well.
                    if auto:
                        with t.lock:
                            t.engine["wake_error"] = dict(message=str(exc), ts=time.time())
                    raise
            self.policy = policy
            with t.lock:
                if changed:
                    self.args = candidate
                    t.engine, t.drives, t.snapshots = replacement.engine, replacement.drives, []
                t.engine.pop("wake_error", None)
                t.engine.update(state="loading", **self.policy)
            if auto:
                self.load()
            else:
                self.loader = threading.Thread(target=self.load_async)
                self.loader.start()
                handed_off = True
            return True
        finally:
            if not auto and not handed_off:
                self.gate.release()

    def load_async(self):
        try:
            self.load()
        finally:
            self.gate.release()

    def load(self):
        try:
            self.pipe, child = mp.Pipe()
            worker = mp.Process(target=decoder_worker, args=(child, self.cancel))
            with child:
                worker.start()
            self.worker = worker
            self.pipe.send((self.args, self.env, self.policy, self.telemetry.turns))
            kind, data = self.pipe.recv()
            if kind != "state":
                raise RuntimeError("invalid decoder handshake")
            self.telemetry.last_activity_ts = clock()
            self.publish(data)
            a = self.args
            print(f"Ready http://{a.host}:{a.port}/v1 {data[0]['preset']} ctx={a.ctx}", flush=True)
        except Exception as exc:
            self.release_model("error")
            print("Engine startup failed:", repr(exc), file=sys.stderr)

    def watchdog(self):
        t = self.telemetry
        while not self.stopping.wait(1):
            if t.remaining(clock()) != 0 or not self.gate.acquire(False):
                continue
            try:
                # The worker persists snapshots synchronously before its final 'done'.
                with t.lock:
                    if t.remaining(clock()) != 0 or not self.worker:
                        continue
                    t.engine.update(state="unloading")
                self.release_model(reason="idle")
                print("Idle auto-unload -> standby", flush=True)
            finally:
                self.gate.release()

    def release_model(self, state="standby", reason=None):
        t = self.telemetry
        if self.worker:
            with t.lock:
                t.engine.update(state="unloading")
            try:
                self.pipe.send(None)
            except (EOFError, OSError):
                pass
            self.worker.join()
            self.worker.close()
            self.worker = None
        if self.pipe:
            self.pipe.close()
            self.pipe = None
        with t.lock:
            if reason:
                t.last_unload_reason = reason
            t.active, t.slots = None, []
            t.engine.update(state=state, loaded=False, cached_tokens=0, gpu_cache_mib=0, ram_actual_mib=0,
                            host_experts=0, gpu_experts=0, kv_bytes=0, timeline_mib=0,
                            prewarm_s=None, snapshot_available=False, ssd_mb_tok=None)
        self.resume_hook()

    def resume_hook(self):
        if getattr(self, "yielded", False):
            self.yielded = False
            run_hook(self.args.hooks, "post_unload_resume_cmd", wait=False)

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        elif not IS_WINDOWS:
            self.allow_reuse_address = True
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        super().server_bind()


def select_model(a, name):
    cfg = a.models[name]
    a.model_id, a.arch, a.quant = name, cfg["arch"], cfg["quant"]
    # The shared worker environment describes the DeepSeek launcher. Resolve
    # Qwen independently, including when the dashboard changes architectures.
    if not hasattr(a, "initial_preset"):
        return
    a.preset, a.tc_prefill = a.initial_preset, a.initial_tensor
    if a.arch in qalt_index.GENERIC_ARCHES:
        if not a.explicit_preset:
            a.preset = cfg.get("preset",a.preset)
        a.tc_prefill = a.qwen_tensor and a.preset!="exact"
        a.qwen_mode = "full"
    if a.arch == "qwen_moe":
        if not a.explicit_preset:
            a.preset = cfg.get("preset", a.preset)
        # Exact Qwen keeps all ten routes. The precision option controls
        # the projection backend independently of the routing policy.
        a.tc_prefill = a.qwen_tensor
        a.qwen_mode = a.requested_tier or cfg.get("prefill_mode", "full")
        if not a.prewarm_ram or not a.layer_prefill or a.preset == "exact":
            a.qwen_mode = "full"


def options(argv=None, config=None):
    cfg = config if config is not None else qalt_config.load()

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--standby", action="store_true", help="start telemetry and HTTP without loading CUDA")
    p.add_argument("--auto-load", action=argparse.BooleanOptionalAction, help="allow chat requests to wake the model")
    p.add_argument("--idle-unload-min", type=float, help="minutes idle before standby (0 disables)")
    p.add_argument("--host")
    p.add_argument("--port", type=int)
    p.add_argument("--ctx", type=int)
    p.add_argument("--model-id")
    p.add_argument("--model", choices=list(cfg["models"]))
    p.add_argument("--quant", choices=["IQ1_M","IQ2_XS","IQ2_XXS"])
    p.add_argument("--preset", choices=PRESETS)
    p.add_argument("--layer-prefill", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--prewarm-ram", action=argparse.BooleanOptionalAction, default=True)
    text.tensor_args(p)
    p.set_defaults(tc_prefill=None)
    p.add_argument("--prefill-zero-ssd", action="store_true")
    p.add_argument("--spark-ced", action="store_true", help="skip early decoder rows during target-only tensor prefill")
    p.add_argument("--spark-encoder-cache", action="store_true", help="favor layers 0..20 in the unified expert pool")
    p.add_argument("--spark-fill-empty", action="store_true", help="admit cold prefill experts into unused GPU slots")
    p.add_argument("--spark-index", action="store_true", help="size prefill index tiles by live context")
    p.add_argument("--spark-index-tile", action="store_true", help="reuse index keys across prefill queries")
    p.add_argument("--spark-int8-index", action=argparse.BooleanOptionalAction, default=False, help="score prefill index keys on INT8 tensor cores, exact")
    p.add_argument("--spark-int8-experts", action=argparse.BooleanOptionalAction, default=False, help="run prefill experts from packed weights on INT8 tensor cores")
    p.add_argument("--spark-fused-norm", action=argparse.BooleanOptionalAction, default=False, help="fuse prefill mix, norm and rotation passes, edit residuals in place")
    p.add_argument("--spark-attn-tile", type=int, metavar="N", help="prefill attention tokens per tile, 1..128 (engine default 128)")
    p.add_argument("--spark-engram-io", type=int, metavar="N", help="concurrent Engram reads, 1..64 (engine default 3)")
    p.add_argument("--spark-read-ahead", action="store_true", help="stage the next chunk's Engram rows during CED prefill")
    p.add_argument("--spark-router", action="store_true", help="pack F32 routers when exactly representable in BF16")
    p.add_argument("--spark-q5", action="store_true", help="use specialized Q5_K projections")
    p.add_argument("--spark-compact-index", action="store_true", help="restrict long-context scoring to selected key blocks")
    p.add_argument("--spark-attn", action="store_true", help="use GB10 decode attention kernels")
    p.add_argument("--spark-gpu-sample", action=argparse.BooleanOptionalAction, default=False, help="run decode softmax, top-p candidates and speculative rejection on GPU")
    p.add_argument("--spark-engram-cache", action=argparse.BooleanOptionalAction, default=False, help="use 262K 4-way set-associative non-wiping Engram cache")
    p.add_argument("--spark-decode-cache", action=argparse.BooleanOptionalAction, default=False, help="enable TinyLFU decode admission, 512-step LFU decay and layer-20 FFN quota rebalance")
    p.add_argument("--spark-encoder-cap", type=int, metavar="N", help="maximum resident experts per encoder layer, 48..384 (default 384)")
    p.add_argument("--spark-lfu-decay", type=int, metavar="N", help="LFU halving interval in layer visits, 1..65536")
    p.add_argument("--spark-gpu-dispatch", action=argparse.BooleanOptionalAction, default=False, help="pipeline GPU-side all-hit expert dispatch with 1-layer lookahead and MoE graphs")
    p.add_argument("--auto-snapshot", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--snapshot-namespace", default=os.getenv("QALT_SNAPSHOT_NAMESPACE"), help="isolated subdirectory for test servers")
    p.add_argument("--reasoning-loop", choices=("off", "stop", "conclude"), help="reasoning loop guard (default conclude)")
    p.add_argument("--presence-penalty", type=float, help="default OpenAI presence_penalty (-2..2)")
    p.add_argument("--frequency-penalty", type=float, help="default OpenAI frequency_penalty (-2..2)")
    p.add_argument("--repetition-penalty", type=float, help="default HF repetition_penalty (0.5..2.0)")
    p.add_argument("--exit-on-stdin-eof", action="store_true", help="for managed subprocesses")
    p.set_defaults(**{k: cfg[k] for k in ("host", "port", "preset", "ctx", "drives", "vram_guard_mib",
                                            "hooks", "auto_load", "idle_unload_min",
                                            "reasoning_loop", "presence_penalty", "frequency_penalty", "repetition_penalty")})
    a = p.parse_args(argv)
    a.explicit_preset = any(arg.split("=")[0] == "--preset" for arg in (sys.argv[1:] if argv is None else argv))
    a.requested_tier = ("vram-only" if a.prefill_vram_only or a.prefill_ram_cap == 0 else
                        "cap16" if a.prefill_ram_cap == 16 else "zero-ssd" if a.prefill_zero_ssd else
                        "full" if a.tc_prefill is not None or a.explicit_preset else None)
    a.models = dict(cfg["models"])
    if a.model_id is None:
        a.model_id = MODEL_ID if a.model or a.quant else cfg.get("default_model", MODEL_ID)
    if a.quant and not a.model and a.model_id==MODEL_ID:
        matches = [k for k,v in a.models.items() if v["arch"]=="deepseek41" and v["quant"]==a.quant]
        if len(matches)!=1:
            p.error("select a registered DeepSeek pack with --model")
        a.model = matches[0]
    if not a.model and a.model_id==MODEL_ID and MODEL_ID not in a.models:
        a.model_id = next(iter(a.models))
    if a.model_id != MODEL_ID and a.model_id not in a.models:
        a.models[a.model_id] = a.models[MODEL_ID]
    select_model(a,a.model or a.model_id)
    if a.idle_unload_min < 0 or not math.isfinite(a.idle_unload_min * 60):
        p.error("--idle-unload-min must be finite and non-negative")
    if a.snapshot_namespace and not re.fullmatch("[a-zA-Z0-9_-]{1,64}", a.snapshot_namespace):
        p.error("invalid snapshot namespace")
    a.qwen_tensor = a.layer_prefill and a.tc_prefill is not False
    if a.tc_prefill is None:
        # Launcher preference only. Explicit precision, budget, preset and
        # cache switches remain usable without inheriting a conflicting mask.
        prefill = os.environ.get("QALT_FAST_PREFILL", os.environ.get("V5090_FAST_PREFILL"))
        mode = cfg["prefill_mode"] if a.preset == cfg["preset"] else "full"
        if prefill == "vram" and a.preset == "fast":
            mode = "vram-only"
        a.tc_prefill = (mode != "full" and a.preset != "exact"
                        and a.layer_prefill and a.prewarm_ram)
        if a.tc_prefill and a.prefill_ram_cap is None and not a.prefill_zero_ssd:
            if not a.prefill_vram_only:
                a.prefill_vram_only = mode == "vram-only"
                a.prefill_zero_ssd = mode == "zero-ssd"
                if mode == "cap16":
                    a.prefill_ram_cap = 16
    if not 1 <= a.ctx <= 1048576 or not 1 <= a.port <= 65535:
        p.error("ctx must be 1..1048576 and port must be 1..65535")
    if a.prefill_zero_ssd and (not a.layer_prefill or a.preset == "exact"):
        p.error("--prefill-zero-ssd requires dynamic layer prefill")
    env = dict(TC_ROOMY="1", TC_RAM_MIB=str(40960 if a.tc_prefill else HOST_MIB), TC_LFU="1", TC_PREFILL="8")
    for flag in ("spark_encoder_cache", "spark_fill_empty", "spark_index", "spark_index_tile", "spark_read_ahead",
                 "spark_router", "spark_q5", "spark_compact_index", "spark_attn",
                 "spark_int8_index", "spark_int8_experts", "spark_fused_norm",
                 "spark_engram_cache", "spark_decode_cache", "spark_gpu_dispatch"):
        if getattr(a, flag):
            env["TC_" + flag.upper()] = "1"
    if a.spark_gpu_sample:
        env["QALT_SPARK_GPU_SAMPLE"] = "1"
    for flag, low, limit, key in (("spark_attn_tile", 1, 128, "TC_SPARK_ATTN_TILE"),
                                  ("spark_engram_io", 1, 64, "TC_SPARK_ENGRAM_IO"),
                                  ("spark_encoder_cap", 48, 384, "TC_SPARK_ENCODER_CAP"),
                                  ("spark_lfu_decay", 1, 65536, "TC_LFU_DECAY")):
        value = getattr(a, flag)
        if value is None:
            continue
        if not low <= value <= limit:
            p.error(f"--{flag.replace('_', '-')} must be {low}..{limit}")
        env[key] = str(value)
    if not a.tc_prefill and (a.spark_int8_index or a.spark_int8_experts or a.spark_fused_norm or a.spark_attn_tile):
        print("warning: --spark-int8-index, --spark-int8-experts, --spark-fused-norm and --spark-attn-tile "
              "have no effect without --tc-prefill", file=sys.stderr, flush=True)
    # Engine.__init__ clears inherited TC_* variables. Forward only explicitly
    # supported diagnostics and A/B controls to the spawned DeepSeek worker.
    for key in ("TC_PREFILL_PROFILE", "TC_FUSED_PREFILL", "TC_FUSED_PREFILL_MAX", "TC_PREFILL_THRESHOLD", "TC_SPIN_SYNC",
                "TC_ADMISSION", "TC_SPARK_TINYLFU", "TC_SPARK_CED_ENCODER_LAYERS", "QALT_SPARK_GPU_SAMPLE"):
        if key in os.environ and key not in env:
            env[key] = os.environ[key]
    if a.layer_prefill:
        env["TC_LAYER_PREFILL"] = "16"
    if a.prewarm_ram:
        env["TC_PREWARM_RAM"] = str(text.ROOT / cfg["legacy_deepseek"]["expert_rank"])
    if a.prefill_zero_ssd:
        env["TC_PREFILL_ZERO_SSD"] = "1"
    if a.preset != "exact":
        k, tau, ram, miss = text.PRESETS[a.preset]
        env.update(TC_DYN_K=str(k), TC_DYN_TAU=str(tau), TC_DYN_RAM_TAU=str(ram),
                   TC_DYN_MAX_MISS=str(6 if miss is None else miss))
    if a.arch == "qwen_moe":
        if a.prefill_ram_cap not in (None, 0, 16):
            p.error("Qwen supports RAM caps 0 and 16")
        if a.prefill_zero_ssd and not a.prewarm_ram:
            p.error("Qwen zero-ssd requires prewarm")
    text.tensor_env(a, p, env)
    a.initial_preset, a.initial_tensor = a.preset, a.tc_prefill
    select_model(a, a.model_id)
    return a, env


def main():
    if os.name == "nt":
        # The decoder owns the CUDA context. Spawn it under the same native
        # host even when sys.executable points to the venv's python.exe.
        import _winapi
        image = _winapi.GetModuleFileName(0)
        if os.path.basename(image).lower() == "qalt.exe":
            mp.set_executable(image)
    a, env = options()
    server = Server((a.host, a.port), Handler)
    try:
        with server, open(os.devnull, "rb") as null:
            if a.exit_on_stdin_eof:
                # The supervisor reads the original pipe through sys.stdin.
                # A synchronous Windows ReadFile there can block child startup
                # if Python probes the same standard handle during spawn.
                # Linux inherits the pipe cleanly; no handle swap needed.
                if IS_WINDOWS:
                    import msvcrt
                    if not c.windll.kernel32.SetStdHandle(-10, c.c_void_p(msvcrt.get_osfhandle(null.fileno()))):
                        raise c.WinError()
            server.initialize(a, env)
            if a.exit_on_stdin_eof:
                def watch():
                    sys.stdin.buffer.read()
                    server.stopping.set()
                threading.Thread(target=watch, daemon=True).start()
            sampler = threading.Thread(target=server.telemetry.monitor, args=(server.stopping,), daemon=True)
            sampler.start()
            watchdog = threading.Thread(target=server.watchdog)
            watchdog.start()
            try:
                while not server.stopping.is_set():
                    server.handle_request()
                    if server.gate.acquire(False):
                        try:
                            if server.worker and not server.worker.is_alive():
                                server.release_model("error")
                        finally:
                            server.gate.release()
            except KeyboardInterrupt:
                pass
            finally:
                server.stopping.set()
                server.cancel.set()
                watchdog.join()
                sampler.join(timeout=3)
    finally:
        if getattr(server, "loader", None):
            server.loader.join()
        if hasattr(server, "cancel"):
            server.release_model()


if __name__ == "__main__":
    main()
