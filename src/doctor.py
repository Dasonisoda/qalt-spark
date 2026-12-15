"""Read-only preflight. Never load weights, initialize CUDA or execute config hooks."""
import argparse
import csv
import ctypes
from importlib import metadata, util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SUPPORTED = {"sm_86", "sm_89", "sm_120"}


def gpu_rows():
    command = ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap,driver_version",
               "--format=csv,noheader,nounits"]
    output = subprocess.check_output(command, timeout=5, stderr=subprocess.DEVNULL,
                                     text=True, errors="replace")
    for name, memory, capability, driver in csv.reader(output.splitlines(), skipinitialspace=True):
        sm = "sm_" + capability.replace(".", "")
        yield sm in SUPPORTED, f"{name} | {memory} MiB | {sm} | driver {driver}"


def memory():
    if os.name == "nt":
        status = (ctypes.c_ulonglong * 8)(64)  # MEMORYSTATUSEX
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise ctypes.WinError()
        return status[1]
    return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")


def model_files(entry, cfg):
    """Return required files, optional warnings and any launch override."""
    files = [ROOT / name for name in entry.get("shards", [])]
    notes = []
    override = ""
    if entry["arch"] != "deepseek41":
        if entry.get("expert_rank"):
            files.append(ROOT / entry["expert_rank"])
        if entry.get("mtp_dir") and not (ROOT / entry["mtp_dir"]).is_dir():
            notes.append("optional mtp_dir missing")
        return files, notes, override

    import qalt_config
    paths = qalt_config.deepseek(entry)
    pack, aux, tok = paths["pack"], paths["aux"], paths["tokenizer"]
    manifest = pack / "model.json"
    files.extend([manifest, aux / "engram.bin", paths["template"]])
    files.extend(tok / f for f in ("tokenizer.json", "vocab.json", "token_type.json", "merges.txt"))
    if not pack.is_dir():
        notes.append(f"missing pack_dir {pack.name}")
    if manifest.is_file():
        doc = json.loads(manifest.read_bytes())
        files.append(ROOT / entry["base_file"] if "base_file" in entry
                     else pack / (doc["model"] + ".5090v24"))
        ext = doc["external"]
        files.append(ROOT / entry["engram_path"] if "engram_path" in entry
                     else aux / ext["engram"]["name"])
        if "stripes" not in entry:
            files.extend(pack / item["name"] for key, item in ext.items() if key.startswith("stripe"))
    else:
        files.extend(ROOT / entry[k] for k in ("base_file", "engram_path") if k in entry)
    files.extend(ROOT / name for name in entry.get("stripes", []))
    draft = paths["eagle"]
    if draft and entry.get("mtp_max", 3):
        if draft.is_file():
            version = draft.stem.removeprefix("eagle_")
            files.extend([draft.with_name(f"shortlist_{version}.i32"),
                          draft.with_name(f"training_{version}.json")])
        else:
            notes.append("optional draft missing, MTP off")
    rank = entry.get("expert_rank") or cfg["legacy_deepseek"]["expert_rank"]
    if not (ROOT / rank).is_file():
        notes.append("rank missing, use --no-prewarm-ram")
        override = " --no-prewarm-ram"
    return files, notes, override


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true", help="fail if the default runtime is incomplete")
    args = parser.parse_args()
    fixes = []

    def check(ok, name, info, fix=None):
        status = "PASS" if ok else "FAIL" if fix else "WARN"
        print(f"{status:5}  {name:20}  {info}")
        if not ok and fix and fix not in fixes:
            fixes.append(fix)

    print("QALT   Windows x64 preflight")
    check(sys.version_info >= (3, 10), "Python", sys.version.split()[0] + " (3.10+, recommended 3.12)",
          "Install Python 3.12 x64.")
    for line in (ROOT / "requirements.txt").read_text("utf8").splitlines():
        if ">=" not in line or line.startswith("#"):
            continue
        package, minimum = line.split(">=")
        try:
            version = metadata.version(package)
            release = tuple(map(int, re.findall(r"\d+", version)[:2]))
            ok = release >= tuple(map(int, minimum.split("."))) and util.find_spec(package) is not None
        except metadata.PackageNotFoundError:
            version, ok = "missing", False
        check(ok, package, f"{version} (need >= {minimum})", r".\setup.ps1")

    try:
        devices = list(gpu_rows())
    except (OSError, ValueError, subprocess.SubprocessError):
        devices = []
    for i, (ok, info) in enumerate(devices):
        check(ok, f"GPU {i}", info)
    if not any(ok for ok, _ in devices):
        check(False, "CUDA", "no supported GPU detected", "Check nvidia-smi and the NVIDIA driver (sm_86/89/120).")
    try:
        ram = f"{memory() / 2**30:.1f} GiB RAM"
    except (AttributeError, OSError, ValueError):
        ram = "RAM unknown"
    check(ram != "RAM unknown", "Host", f"{ram} | {os.cpu_count()} logical CPU cores")

    binaries = [ROOT / "bin" / name for name in ("v5090_core.dll", "5090v24.exe")]
    built = all(p.is_file() and p.stat().st_size for p in binaries)
    for tool in ("cl.exe", "nvcc.exe", "cmake", "rustc"):
        found = shutil.which(tool)
        check(found, tool, "on PATH" if found else "off PATH" + (" (build only)" if built else ""),
              None if built else "Open x64 Developer PowerShell with CUDA 13, CMake and Rust on PATH.")
    for binary in binaries:
        check(binary.is_file() and binary.stat().st_size, binary.name,
              "found" if binary.is_file() else "missing", r".\setup.ps1 -Build")

    host = ROOT / "bin" / "QALT.exe"
    present = host.is_file() and host.stat().st_size > 0
    check(present, host.name, "found" if present else r"using Python fallback; run .\build.cmd --universal")

    launch = r".\qalt-tray.cmd or .\qalt-server.cmd"
    if not (ROOT / "qalt.json").is_file():
        check(False, "qalt.json", "missing", "Copy-Item qalt.example.json qalt.json")
    elif sys.version_info >= (3, 10):
        try:
            import qalt_config
            cfg = qalt_config.load()
            models = cfg["models"]
            default = cfg.get("default_model", next(iter(models)))
            check(True, "qalt.json", f"valid | {len(models)} models | default {default}")
            for name, entry in models.items():
                try:
                    files, notes, override = model_files(entry, cfg)
                    missing = [p.name for p in files if not p.is_file()]
                    if name == default and override:
                        launch = r".\qalt-server.cmd" + override
                    summary = f"{len(files) - len(missing)}/{len(files)} files"
                    if missing:
                        summary += " missing " + ", ".join(missing)
                    summary = " | ".join([summary] + notes)
                except (ValueError, KeyError, TypeError, AttributeError, OSError) as error:
                    missing, summary = True, "invalid model paths or manifest (" + type(error).__name__ + ")"
                check(not missing, name, summary,
                      "Set default_model and its files in qalt.json. See README.md Quick Start." if name == default else None)
                if not missing and notes:
                    check(False, "Optional assets", " | ".join(notes))
        except (ValueError, KeyError, TypeError, AttributeError, OSError) as error:
            check(False, "qalt.json", f"invalid ({error})", "Correct qalt.json using qalt.example.json as a reference.")

    print("\nNext steps")
    for step in fixes or [launch]:
        print("  " + step)
    return int(args.strict and bool(fixes))


if __name__ == "__main__":
    sys.exit(main())
