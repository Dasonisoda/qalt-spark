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
IS_WINDOWS = sys.platform == "win32" or os.name == "nt"
SUPPORTED = {"sm_86", "sm_89", "sm_120", "sm_121"}
CORE_LIB = "v5090_core.dll" if IS_WINDOWS else "libv5090_core.so"
CORE_EXE = "5090v24.exe" if IS_WINDOWS else "5090v24"


def _meminfo():
    info = {}
    try:
        with open("/proc/meminfo", encoding="utf8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2 and parts[0].endswith(":"):
                    try:
                        info[parts[0][:-1]] = int(parts[1]) * 1024
                    except ValueError:
                        continue
    except OSError:
        pass
    return info


def _is_unified_gpu(name, memory):
    lowered = (name or "").lower()
    if "gb10" in lowered or "dgx spark" in lowered:
        return True
    return memory.strip() in ("[N/A]", "[N/A] MiB", "N/A", "")


def gpu_rows():
    command = ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap,driver_version",
               "--format=csv,noheader,nounits"]
    output = subprocess.check_output(command, timeout=5, stderr=subprocess.DEVNULL,
                                     text=True, errors="replace")
    for row in csv.reader(output.splitlines(), skipinitialspace=True):
        if len(row) != 4:
            continue
        name, memory, capability, driver = (c.strip() for c in row)
        unified = _is_unified_gpu(name, memory)
        cap = capability.strip().lower()
        if cap in ("n/a", "[n/a]", ""):
            # GB10 reports compute_cap N/A via nvidia-smi; its CUDA arch is sm_121a.
            sm = "sm_121" if unified else "sm_unknown"
        else:
            sm = "sm_" + cap.replace(".", "")
        ok = sm in SUPPORTED or unified
        extra = " | unified-mem" if unified else ""
        yield ok, f"{name} | {memory} MiB | {sm} | driver {driver}{extra}"


def memory():
    if os.name == "nt":
        status = (ctypes.c_ulonglong * 8)(64)  # MEMORYSTATUSEX
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise ctypes.WinError()
        return status[1]
    info = _meminfo()
    if info.get("MemTotal"):
        return info["MemTotal"]
    return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")


def available_memory():
    if os.name == "nt":
        status = (ctypes.c_ulonglong * 8)(64)  # MEMORYSTATUSEX
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise ctypes.WinError()
        return status[3]
    info = _meminfo()
    if info.get("MemAvailable"):
        return info["MemAvailable"]
    return memory()


def unified_budget_text():
    """80-85% of available unified memory as gpu_mib, ram_mib=0 (no RAM copy)."""
    try:
        import budget
        total, avail = memory(), available_memory()
        name = ""
        try:
            rows = list(gpu_rows())
            name = rows[0][1] if rows else ""
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
        unified = budget.is_unified_memory(name)
        gpu_mib, ram_mib, _ = budget.unified_budget(avail)
        total_gib = total / 2**30
        if unified:
            return (f"unified {total_gib:.0f} GiB pool -> gpu_mib={gpu_mib} ram_mib={ram_mib} "
                    f"QALT_UNIFIED_MEM=1 (~82% of avail)")
        return f"discrete {total_gib:.1f} GiB RAM | gpu {name or 'unknown'}"
    except (OSError, ValueError, ImportError) as exc:
        return f"budget unavailable ({exc})"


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
    draft = paths.get("eagle")
    dspark = paths.get("dspark")
    if dspark and entry.get("mtp_max", 3):
        if dspark.is_file():
            files.append(dspark)
        else:
            notes.append("optional dspark missing, MTP off")
    if draft and entry.get("mtp_max", 3) and not dspark:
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

    title = "QALT   Windows x64 preflight" if IS_WINDOWS else "QALT   Linux aarch64 preflight (DGX Spark)"
    print(title)
    check(sys.version_info >= (3, 10), "Python", sys.version.split()[0] + " (3.10+, recommended 3.12)",
          "Install Python 3.12 x64." if IS_WINDOWS else "Install Python 3.12 (apt/dnf) or use the system python3.")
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
        check(ok, package, f"{version} (need >= {minimum})",
              r".\setup.ps1" if IS_WINDOWS else "pip install -r requirements.txt")

    try:
        devices = list(gpu_rows())
    except (OSError, ValueError, subprocess.SubprocessError):
        devices = []
    for i, (ok, info) in enumerate(devices):
        check(ok, f"GPU {i}", info)
    if not any(ok for ok, _ in devices):
        check(False, "CUDA", "no supported GPU detected",
              "Check nvidia-smi and the NVIDIA driver (sm_86/89/120)." if IS_WINDOWS
              else "Check nvidia-smi and the NVIDIA driver (GB10 sm_121a, CUDA 13.0).")
    try:
        ram = f"{memory() / 2**30:.1f} GiB RAM"
        if not IS_WINDOWS:
            ram += f" | avail {available_memory() / 2**30:.1f} GiB | {unified_budget_text()}"
    except (AttributeError, OSError, ValueError):
        ram = "RAM unknown"
    check(ram != "RAM unknown", "Host", f"{ram} | {os.cpu_count()} logical CPU cores")
    # Disk space via shutil (single NVMe on Spark, striped volumes on Windows).
    try:
        usage = shutil.disk_usage(str(ROOT))
        check(True, "Disk", f"free {usage.free / 2**30:.1f} GiB of {usage.total / 2**30:.1f} GiB at {ROOT}")
    except OSError as exc:
        check(False, "Disk", f"unavailable ({exc})")

    binaries = [ROOT / "bin" / name for name in (
        ("v5090_core.dll", "5090v24.exe") if IS_WINDOWS else (CORE_LIB,))]
    built = all(p.is_file() and p.stat().st_size for p in binaries)
    for tool in (("cl.exe", "nvcc.exe", "cmake", "rustc") if IS_WINDOWS
                 else ("nvcc", "cmake", "rustc", "nvidia-smi")):
        found = shutil.which(tool)
        check(found is not None, tool, "on PATH" if found else "off PATH" + (" (build only)" if built else ""),
              None if built else ("Open x64 Developer PowerShell with CUDA 13, CMake and Rust on PATH."
                                  if IS_WINDOWS else "Install CUDA 13.0 (nvcc), CMake and Rust; then bash build_spark.sh."))
    for binary in binaries:
        check(binary.is_file() and binary.stat().st_size, binary.name,
              "found" if binary.is_file() else "missing",
              r".\setup.ps1 -Build" if IS_WINDOWS else "bash build_spark.sh")

    if IS_WINDOWS:
        host = ROOT / "bin" / "QALT.exe"
        present = host.is_file() and host.stat().st_size > 0
        check(present, host.name, "found" if present else r"using Python fallback; run .\build.cmd --universal")

        launch = r".\qalt-tray.cmd or .\qalt-server.cmd"
    else:
        script = ROOT / "qalt-spark.sh"
        check(script.is_file(), "qalt-spark.sh", "found" if script.is_file() else "missing (see repo root)",
              None if script.is_file() else "Create qalt-spark.sh per README / task spec.")
        launch = "./qalt-spark.sh server"
    if not (ROOT / "qalt.json").is_file():
        if not IS_WINDOWS and (ROOT / "qalt.spark.example.json").is_file():
            check(False, "qalt.json", "missing", "cp qalt.spark.example.json qalt.json")
        else:
            check(False, "qalt.json", "missing", "Copy-Item qalt.example.json qalt.json" if IS_WINDOWS
                  else "cp qalt.example.json qalt.json")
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
                        launch = (r".\qalt-server.cmd" if IS_WINDOWS else "./qalt-spark.sh server") + override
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
