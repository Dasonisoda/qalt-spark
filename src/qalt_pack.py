"""Measure unbuffered random reads, plan a stripe set, or use pack-deepseek for seven-split GGUF."""
import argparse
import ctypes as c
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from decimal import Decimal
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
import time

from qalt_config import ROOT, deepseek, letters, load, percentages, storage_mode

BLOCK = 1 << 20


@contextmanager
def sample_file(letter):
    # Prefer existing binaries. Never scan user folders or open raw volumes.
    system = Path(os.environ["SystemRoot"]) / "System32"
    for path in [ROOT / "bin/v5090_core.dll", system / "shell32.dll", system / "ntoskrnl.exe"]:
        if path.drive.upper() == letter and path.is_file() and path.stat().st_size >= 4 * BLOCK:
            yield path
            return
    directory = next((p for p in (ROOT, Path(tempfile.gettempdir())) if p.drive.upper() == letter),
                     Path(letter + "/"))
    with tempfile.TemporaryDirectory(prefix="qalt-probe-", dir=directory) as tmp:
        path = Path(tmp) / "sample"
        with path.open("xb") as f:
            for _ in range(8):
                f.write(os.urandom(BLOCK))
            f.flush()
            os.fsync(f.fileno())
        yield path


def probe(letter, seconds=2):
    kernel = c.WinDLL("kernel32", use_last_error=True)
    handle, word = c.c_void_p, c.c_uint32
    kernel.CreateFileW.argtypes = [c.c_wchar_p, word, word, handle, word, word, handle]
    kernel.CreateFileW.restype = handle
    kernel.ReadFile.argtypes = [handle, handle, word, c.POINTER(word), handle]
    kernel.SetFilePointerEx.argtypes = [handle, c.c_int64, handle, word]
    kernel.CloseHandle.argtypes = [handle]

    def reader(seed):
        rng = random.Random(seed)
        buf = c.create_string_buffer(BLOCK + 4095)
        aligned = (c.addressof(buf) + 4095) & ~4095
        got = word()
        # GENERIC_READ, FILE_SHARE_READ|WRITE|DELETE, OPEN_EXISTING, NO_BUFFERING
        h = kernel.CreateFileW(str(path), 0x80000000, 7, None, 3, 0x20000000, None)
        if h == handle(-1).value:
            raise c.WinError(c.get_last_error())
        total = 0
        try:
            while time.perf_counter() < end:
                offset = rng.randrange(pages) * 4096
                if not kernel.SetFilePointerEx(h, offset, None, 0) or not kernel.ReadFile(
                        h, aligned, BLOCK, c.byref(got), None):
                    raise c.WinError(c.get_last_error())
                if got.value != BLOCK:
                    raise IOError("short probe read")
                total += got.value
        finally:
            kernel.CloseHandle(h)
        return total

    with sample_file(letter) as path, ThreadPoolExecutor(3) as workers:
        pages = 1 + (path.stat().st_size - BLOCK) // 4096
        start = time.perf_counter()
        end = start + seconds
        size = sum(workers.map(reader, range(3)))
        return size / (time.perf_counter() - start) / 1e6


def main():
    if sys.argv[1:2] == ["pack-deepseek"]:
        from pack_deepseek import main as pack_deepseek
        return pack_deepseek(sys.argv[2:])
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    for name in ("probe", "plan", "pack"):
        action.add_argument("--" + name, action="store_true")
    parser.add_argument("--drives", help="comma-separated drive letters")
    parser.add_argument("--model-gb", type=Decimal, default=Decimal(155))
    parser.add_argument("--source", type=Path, default=ROOT / load()["legacy_deepseek"]["source"])
    args = sys.argv[1:]
    if args[:1] == ["probe"]:
        args[0] = "--probe"
    elif args[:1] == ["pack"]:
        args = args[1:]
        if not any(flag in args for flag in ("--probe", "--plan", "--pack", "--help", "-h")):
            args.insert(0, "--pack")
    a = parser.parse_args(args)
    if not a.model_gb.is_finite() or not 0 < a.model_gb <= 1000000:
        parser.error("invalid model size")
    try:
        drives = letters([v.strip() for v in a.drives.split(",")]) if a.drives is not None else (
            load()["drives"] or [ROOT.drive.upper()])
        if a.pack and deepseek(dict(quant="IQ2_XS"))["pack"].exists():
            parser.error("pack already exists, refusing to overwrite")
        rates = []
        for drive in drives:
            rates.append(probe(drive))
            print(f"{drive} random read {rates[-1]:,.1f} MB/s (1 MiB, QD3)", flush=True)
        ratios = percentages(rates)
        print("Stripe layout", " / ".join(f"{d} {pct}%" for d, pct in zip(drives, ratios)))
        if a.probe:
            return
        if a.pack:
            sys.path.insert(0, str(ROOT))
            from pack_iq2 import pack
            pack(a.source, ratios, drives)
            return
        total = int(a.model_gb * 10**9)
        memory = (c.c_uint64 * 8)(64)
        if not c.windll.kernel32.GlobalMemoryStatusEx(c.byref(memory)):
            raise c.WinError()
        print(f"Host {memory[1] / 2**30:.2f} GiB, model {total / 2**30:.2f} GiB + 16 GiB reserve",
              storage_mode(memory[1], total))
        last = used = 0
        enough = True
        for drive, pct in zip(drives, ratios):
            used += pct
            end = total * used // 100
            need = end - last
            free = shutil.disk_usage(drive + "/").free
            print(f"{drive} need {need:,} bytes, free {free:,} bytes", "OK" if free >= need else "INSUFFICIENT")
            enough &= free >= need
            last = end
        if not enough:
            raise SystemExit(1)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
