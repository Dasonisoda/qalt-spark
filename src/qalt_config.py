"""Local configuration. Only an explicit, trusted qalt.json may supply commands."""
import json
import math
import os
import re
import sys
from pathlib import Path
if __package__:
    from .qalt_index import GENERIC_ARCHES
else:
    from qalt_index import GENERIC_ARCHES

ROOT = Path(__file__).resolve().parents[1]
IS_WINDOWS = sys.platform == "win32" or os.name == "nt"


def _path(value):
    if not isinstance(value,str) or not value.strip() or "\0" in value:
        raise ValueError("invalid model path")
    return ROOT/value


def deepseek(entry):
    """Resolve paths relative to the installation. A custom pack owns its auxiliaries."""
    legacy = load()["legacy_deepseek"]
    custom = "pack_dir" in entry
    aux = _path(legacy["aux_dir"])
    pack = _path(entry["pack_dir"]) if custom else aux.with_name(aux.name.replace("IQ1_M",entry["quant"]))
    tok = _path(entry["tokenizer_dir"]) if "tokenizer_dir" in entry else pack/"tokenizer"
    eagle = entry.get("eagle_path",None if custom or entry["quant"]=="IQ2_XXS" else legacy["eagle_path"])
    dspark = entry.get("dspark_path")
    return dict(pack=pack, aux=_path(entry["aux_dir"]) if "aux_dir" in entry else pack if custom else aux,
                tokenizer=tok, template=_path(entry["chat_template"]) if "chat_template" in entry else tok/"chat_template.jinja",
                eagle=_path(eagle) if eagle else None,
                dspark=_path(dspark) if dspark else None)


def letters(values):
    if not isinstance(values, list) or len(values) > 4:
        raise ValueError("expected up to four drives, e.g. X:,Y: on Windows or / on Linux")
    if IS_WINDOWS:
        if not all(isinstance(v, str) and re.fullmatch("[a-zA-Z]:", v) for v in values):
            raise ValueError("expected up to four drive letters, e.g. X:,Y:")
        result = [v.upper() for v in values]
        if len(set(result)) != len(result):
            raise ValueError("duplicate drive")
        return result
    # Linux: accept mount points / absolute paths (single NVMe is typically ["/"]
    # or []). Empty list means "use the pack volume".
    result = []
    for v in values:
        if not isinstance(v, str) or not v.strip() or "\0" in v:
            raise ValueError("expected up to four mount points, e.g. / or /mnt/nvme")
        # Normalize: "/" stays "/", otherwise strip trailing slash.
        norm = v if v == "/" else v.rstrip("/")
        result.append(norm)
    if len(set(result)) != len(result):
        raise ValueError("duplicate drive")
    return result


def load(path=ROOT / "qalt.json"):
    cfg = json.loads((ROOT / "qalt.example.json").read_text("utf-8-sig"))
    # Keep the pre-registry CLI defaults independent of the public model list.
    cfg.setdefault("legacy_deepseek", {
        "aux_dir": "models/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M",
        "eagle_path": "eagle/eagle_v3.bin",
        "source": "downloads/IQ2_XS",
        "expert_rank": "models/hot_experts_general.bin",
    })
    cfg["hooks"] = {}
    cfg.setdefault("reasoning_loop", "conclude")
    cfg.setdefault("presence_penalty", 0.0)
    cfg.setdefault("frequency_penalty", 0.0)
    cfg.setdefault("repetition_penalty", 1.0)
    if path.is_file():
        local = json.loads(path.read_text("utf-8-sig"))
        if not isinstance(local, dict) or local.keys() - cfg.keys() - {"toolchain", "rust_bin", "default_model"}:
            raise ValueError("unknown qalt.json setting")
        cfg.update(local)
        if "legacy_deepseek" not in local:
            # Pre-registry installations keep the auxiliary file next to the IQ1_M core.
            matches = list((ROOT/"models").glob("*IQ1_M/engram.bin"))
            if len(matches) == 1:
                cfg["legacy_deepseek"]["aux_dir"] = str(matches[0].parent)
    if not isinstance(cfg["models"], dict) or not cfg["models"]:
        raise ValueError("expected a nonempty model registry")
    if "default_model" in cfg and (not isinstance(cfg["default_model"], str)
                                   or cfg["default_model"] not in cfg["models"]):
        raise ValueError("default_model must be a registered model")
    for model_id, entry in cfg["models"].items():
        if not re.fullmatch("[a-zA-Z0-9_-][a-zA-Z0-9_.-]{0,95}",model_id) or not isinstance(entry,dict):
            raise ValueError("invalid model entry")
        arch, quant = entry.get("arch"), entry.get("quant")
        if arch == "deepseek41" and quant in ("IQ1_M","IQ2_XS","IQ2_XXS"):
            for key in ("pack_dir","base_file","engram_path","tokenizer_dir","chat_template","aux_dir","eagle_path","dspark_path","expert_rank"):
                if key in entry and entry[key] is not None:
                    _path(entry[key])
            if quant == "IQ2_XXS" and "pack_dir" not in entry:
                raise ValueError("pack_dir required for "+model_id)
            if "stripes" in entry:
                paths = entry["stripes"]
                if not isinstance(paths,list) or not 1 <= len(paths) <= 4 or len(set(map(_path,paths))) != len(paths):
                    raise ValueError("invalid stripes")
            if "stripe_ratio" in entry:
                ratio = entry["stripe_ratio"]
                if isinstance(ratio,str) and re.fullmatch(r"\d+(:\d+){0,3}",ratio):
                    ratio = entry["stripe_ratio"] = list(map(int,ratio.split(":")))
                if (not isinstance(ratio,list) or any(type(x)!=int or x<1 for x in ratio)
                        or sum(ratio)!=100 or len(ratio)!=len(entry.get("stripes",ratio))):
                    raise ValueError("invalid stripe ratio")
            continue
        paths = entry.get("shards")
        if arch in GENERIC_ARCHES:
            if not (isinstance(quant,str) and re.fullmatch("[A-Za-z0-9_.-]{1,32}",quant)
                    and isinstance(paths,list) and 1 <= len(paths) <= 256
                    and all(isinstance(p,str) and p.lower().endswith(".gguf") for p in paths)
                    and entry.get("kv_type","int8") in ("int8","f16","f32")
                    and entry.get("rope_layout","neox") in ("neox","adjacent")
                    and entry.get("preset","fast") in ("fast","balanced","exact")
                    and type(entry.get("prompt_lookup",False)) is bool
                    and all(type(entry.get(k,0)) is int and 0 <= entry.get(k,0) <= upper
                            for k,upper in (("gpu_mib",1048576),("ram_mib",1048576),("spec_max",7)))):
                raise ValueError("invalid GGUF configuration for "+model_id)
            continue
        if (arch != "qwen_moe" or quant != "IQ3_XXS" or not isinstance(paths,list) or len(paths)!=2
                or not all(isinstance(p,str) and p.lower().endswith(".gguf") for p in paths)
                or entry.get("preset","exact") not in ("exact","balanced","fast")
                or entry.get("prefill_mode","full") not in ("full","zero-ssd","cap16","vram-only")
                or not isinstance(entry.get("expert_rank",""),str)
                or not isinstance(entry.get("mtp_dir",""),str)
                or entry.get("mtp_cache_experts",96) not in (96,128,512)
                or type(entry.get("prompt_lookup",False)) is not bool
                or any(type(entry.get(k,0)) is not int or not 0 <= entry.get(k,0) <= maximum
                       for k,maximum in (("mtp_max",5),("spec_max",7)))
                or type(entry.get("spec_min_p",.45)) not in (int,float)
                or not 0 <= entry.get("spec_min_p",.45) <= 1
                or any(type(entry.get(k,1)) is not int or not 0 <= entry.get(k,1) <= 1048576
                       for k in ("gpu_mib","ram_mib"))):
            raise ValueError("invalid model configuration for "+model_id)
    hooks = cfg["hooks"]
    if not isinstance(hooks, dict) or hooks.keys() - {
            "yield_check_port", "pre_load_yield_cmd", "post_unload_resume_cmd"}:
        raise ValueError("invalid hooks")
    for port in (cfg["port"], hooks.get("yield_check_port", 1)):
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("invalid port")
    for key in ("pre_load_yield_cmd", "post_unload_resume_cmd"):
        if key in hooks:
            argv = hooks[key]
            if not isinstance(argv, list) or not argv or not all(
                    isinstance(x, str) and x and "\0" not in x for x in argv):
                raise ValueError(f"{key} needs a command argument list")
    idle = cfg["idle_unload_min"]
    if not (isinstance(cfg["host"], str) and cfg["host"] and
            type(cfg["ctx"]) is int and 1 <= cfg["ctx"] <= 1048576 and
            type(cfg["auto_load"]) is bool and type(idle) in (int, float) and
            math.isfinite(idle) and idle >= 0 and
            type(cfg["vram_guard_mib"]) is int and cfg["vram_guard_mib"] >= 0 and
            cfg["preset"] in ("fast", "balanced", "exact") and
            cfg["prefill_mode"] in ("vram-only", "cap16", "zero-ssd", "full") and
            cfg.get("reasoning_loop", "conclude") in ("off", "stop", "conclude") and
            type(cfg.get("presence_penalty", 0.0)) in (int, float) and -2 <= cfg.get("presence_penalty", 0.0) <= 2 and
            type(cfg.get("frequency_penalty", 0.0)) in (int, float) and -2 <= cfg.get("frequency_penalty", 0.0) <= 2 and
            type(cfg.get("repetition_penalty", 1.0)) in (int, float) and 0.5 <= cfg.get("repetition_penalty", 1.0) <= 2.0):
        raise ValueError("invalid qalt.json server setting")
    cfg["drives"] = letters(cfg["drives"])
    return cfg


def percentages(weights):
    """Round speed or byte weights to integer percents without losing a drive."""
    total = sum(weights)
    if not total or min(weights) <= 0:
        raise ValueError("positive weights required")
    exact = [100 * w / total for w in weights]
    shares = [max(1, int(w)) for w in exact]
    while sum(shares) != 100:
        step = 1 if sum(shares) < 100 else -1
        i = max((i for i, v in enumerate(shares) if v + step > 0),
                key=lambda i: step * (exact[i] - shares[i]))
        shares[i] += step
    return shares


def _volume_of(resolved):
    """Platform-stable volume key: drive letter on Windows, anchor on Linux."""
    resolved = Path(resolved).resolve()
    if IS_WINDOWS:
        return (resolved.drive or str(resolved.anchor)).upper()
    return str(resolved.anchor) or "/"


def storage_layout(pack, fallback):
    """The pack manifest owns the layout. Multiple files may share a volume."""
    path = pack / "model.json"
    meta = json.loads(path.read_bytes()) if path.is_file() else {}
    stripes = [v for k, v in sorted(meta.get("external", {}).items()) if re.fullmatch(r"stripe\d+", k)]
    weights = {}
    for entry in stripes:
        drive = _volume_of(pack / entry["name"])
        weights[drive] = weights.get(drive, 0) + entry["size"]
    if not weights:
        if fallback:
            weights = dict.fromkeys(fallback, 1)
        else:
            weights = {_volume_of(pack): 1}
    size = meta.get("core_bytes", 0) + sum(e["size"] for e in stripes)
    return list(zip(weights, percentages(weights.values()))), size


def storage_mode(total_bytes, model_bytes):
    return "ram-resident" if model_bytes and total_bytes >= model_bytes + (16 << 30) else "3-tier-nvme"


if __name__ == "__main__":
    import sys
    if sys.argv[1:] not in (["toolchain"], ["rust_bin"]):
        raise SystemExit(2)
    print(load().get(sys.argv[1], ""))
