"""Windows CPU-side checks. No model creation, original weights or external hooks."""
import io
import json
import os
from pathlib import Path
import re
import struct
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
import qalt_config as cfg
import server
from pack_iq2 import cuts, layout, write_layer


def fatbin():
    # CUDA 13 cubins in a PE executable have EM_CUDA and SM in e_flags[15:8].
    image = (ROOT / "bin/v5090_core.dll").read_bytes()
    sms = set()
    for match in re.finditer(b"\x7fELF\x02\x01", image):
        base = match.start()
        if struct.unpack_from("<H", image, base+18)[0] == 190:
            flags, = struct.unpack_from("<I", image, base+48)
            sms.add((flags >> 8) & 255)
    assert {86, 89, 120} <= sms, sms
    print("PASS embedded CUDA ELF", sorted(sms))


def fixtures(tmp):
    # Each output is a separate stream. Read each expert by its per-drive offset.
    tensors = []
    lengths = [786432, 566272, 524288]
    for i, n in enumerate(lengths):
        p = tmp / str(i)
        p.write_bytes(b"".join(bytes([10*i+e])*n for e in range(3)))
        tensors.append((None, None, None, p, 0, 3*n))
    offsets, size, _ = layout(lengths, 50)
    for rates in ([6], [61,39], [4,3,2], [30,30,30,10], [9999,1,1,1]):
        shares = cfg.percentages(rates)
        assert min(shares) > 0 and sum(shares) == 100
        streams = [io.BytesIO() for _ in rates]
        write_layer(tensors, streams, shares, experts=3)
        for f in streams:
            f.seek(0)
        for e in range(3):
            blob = b"".join(f.read(b-a) for f,(a,b) in zip(streams,cuts(size,shares),strict=True))
            for i,(offset,n) in enumerate(zip(offsets,lengths)):
                assert blob[offset:offset+n] == bytes([10*i+e])*n
        assert not any(f.read() for f in streams)
        drives = [x+":" for x in "WXYZ"[:len(rates)]]
        assert [k for k,_ in cfg.storage_layout(tmp, drives)[0]] == drives
    print("PASS 1..4 stripe reconstruction, fallback drives and ratio rounding")


def config(tmp):
    path = tmp / "qalt.json"
    assert cfg.load(path)["hooks"] == {}
    hooks = dict(yield_check_port=9990, pre_load_yield_cmd=["test", "pause"],
                 post_unload_resume_cmd=["test", "resume"])
    path.write_text(json.dumps(dict(host="localhost", port=8181, ctx=4096, preset="balanced",
        prefill_mode="cap16", drives=["x:"], auto_load=False, idle_unload_min=7,
        vram_guard_mib=14000, hooks=hooks)))
    with patch.dict(os.environ, QALT_FAST_PREFILL="", QALT_NO_HOOKS="0"):
        a, env = server.options([], cfg.load(path))
        assert (a.host,a.port,a.ctx,a.drives,a.auto_load,a.idle_unload_min,a.vram_guard_mib) == (
            "localhost",8181,4096,["X:"],False,7,14000)
        assert env["TC_PREFILL_RAM_CAP"] == "16" and a.preset == "balanced"
        assert server.options(["--port","8182","--auto-load"],cfg.load(path))[0].port == 8182
        with patch.object(server, "_port_listening", return_value=False) as port, \
             patch.object(server.subprocess, "run") as run, patch.object(server.subprocess, "Popen") as start:
            assert not server.run_hook(a.hooks, "pre_load_yield_cmd")
            run.assert_not_called()
            port.return_value = True
            assert server.run_hook(a.hooks, "pre_load_yield_cmd")
            assert server.run_hook(a.hooks, "post_unload_resume_cmd", wait=False)
            assert run.call_args.args[0] == ["test", "pause"] and start.call_args.args[0] == ["test", "resume"]
    assert cfg.storage_mode(171<<30,155<<30) == "ram-resident"
    assert cfg.storage_mode((171<<30)-1,155<<30) == "3-tier-nvme"
    print("PASS config, CLI precedence, simulated hooks, storage threshold")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        fixtures(Path(folder))
        config(Path(folder))
    fatbin()
