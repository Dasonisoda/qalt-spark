"""CPU-only checks for CLI, model switching and live Qwen policy resolution."""
from pathlib import Path
import sys
from unittest.mock import patch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / 'src'))
import server

cfg = server.qalt_config.load(root / 'qalt.example.json')
name, entry = next((k, v) for k, v in cfg['models'].items() if v['arch'] == 'qwen_moe')
rows = (root / entry['expert_rank']).read_text().splitlines()
assert len(rows) == 48 and all(sorted(map(int, row.split())) == list(range(512)) for row in rows)
with patch.object(server.text, 'cublas_dir', return_value=root):
    for args, preset, tier, tensor in [
        ([], entry['preset'], entry['prefill_mode'], True),
        (['--preset', 'exact'], 'exact', 'full', True),
        (['--preset', 'exact', '--no-tc-prefill'], 'exact', 'full', False),
        (['--no-prewarm-ram'], entry['preset'], 'full', True),
        (['--preset', 'balanced', '--tc-prefill', '--prefill-ram-cap', '16'], 'balanced', 'cap16', True),
        (['--preset', 'fast', '--prefill-vram-only'], 'fast', 'vram-only', True),
        (['--prefill-zero-ssd'], entry['preset'], 'zero-ssd', True),
        (['--no-tc-prefill'], entry['preset'], 'full', False),
    ]:
        a, env = server.options(['--model', name, *args], cfg)
        assert (a.preset, a.qwen_mode, a.tc_prefill) == (preset, tier, tensor)
        current = dict(preset=preset, prefill_mode=tier)
        assert server.policy_options(a, current, dict(preset='exact'))['prefill_mode'] == 'full'
        if a.prewarm_ram:
            for mode in server.BUDGETS:
                assert server.policy_options(a, current, dict(preset='balanced', prefill_mode=mode))['prefill_mode'] == mode
        server.select_model(a, next(k for k, v in cfg["models"].items() if v["arch"] == "deepseek41"))
        d, original = server.options(args, cfg)
        assert (a.preset, a.tc_prefill, env) == (d.preset, d.tc_prefill, original)
        server.select_model(a, name)
        assert (a.preset, a.qwen_mode, a.tc_prefill) == (preset, tier, tensor)
print("PASS Qwen rank permutations, startup flags, runtime policies and DeepSeek switch-back")
