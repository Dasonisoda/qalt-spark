"""CPU regression tests for the DeepSeek prefill path. No server or model needed."""
import ctypes as c
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import server


class Prefill(unittest.TestCase):
    def setUp(self):
        e = self.engine = server.Engine.__new__(server.Engine)
        e.ptr = None
        e.gguf = e.qwen = False
        e.ced = True
        e.mode = "full"
        e.args = SimpleNamespace(layer_prefill=True, tc_prefill=True, auto_snapshot=True,
                                 preset="fast", spark_encoder_cache=False, spark_fill_empty=False)
        e.logits = Mock()
        e.lib = Mock()
        e.lib.decoder_prepare_prefix.return_value = 0
        e.lib.decoder_prefill.return_value = 0
        e.kv = Mock()
        e.kv.full_hit = False
        e.kv.disk.match.return_value = None
        e.telemetry = SimpleNamespace(engine={"mtp_enabled": False}, prefix=Mock(),
                                      active={"source": "api"}, lock=server.threading.Lock())
        self.calls = []

        def run(ptr, buf, n, logits, progress):
            self.calls.append((c.cast(buf, c.POINTER(c.c_int))[0], n))
            if progress(n):
                return -2
            return n // 2

        e.lib.qalt_prefill_ced.side_effect = run

    def test_snapshot_boundary(self):
        e = self.engine
        ids = [1]*6200 + [128803] + [2]*9500
        self.assertEqual(e.prefill(ids, lambda: None), 0)
        self.assertEqual(self.calls, [(1, 6200), (128803, 9501)])
        self.assertEqual(e.ced_skipped, 3100 + 4750)
        self.assertEqual(len(e.kv.save.call_args.args[0]), 6200)
        self.assertEqual(e.telemetry.active["prefilled_tokens"], len(ids))
        self.assertEqual(e.kv.active.commit.call_count, 1)

    def test_cached_and_full_hit(self):
        e = self.engine
        e.lib.decoder_prepare_prefix.return_value = 4096
        ids = [1]*4096 + [7]*7000
        self.assertEqual(e.prefill(ids, lambda: None), 4096)
        self.assertEqual(self.calls, [(7, 7000)])
        e.kv.full_hit = True
        self.assertEqual(e.prefill(ids, lambda: None), len(ids))
        self.assertEqual(e.ced_skipped, 0)
        self.assertEqual(len(self.calls), 1)

    def test_cancel_cannot_publish(self):
        e = self.engine
        with self.assertRaises(ConnectionAbortedError):
            e.prefill([3]*6500, Mock(side_effect=ConnectionAbortedError))
        e.kv.save.assert_not_called()
        e.kv.active.commit.assert_not_called()

    def test_baseline_and_draft_keep_chunked_path(self):
        e = self.engine
        for e.ced, draft in [(False, False), (True, True)]:
            e.telemetry.engine["mtp_enabled"] = draft
            e.lib.decoder_prefill.reset_mock()
            e.prefill([1]*4608, lambda: None)
            self.assertEqual([x.args[2] for x in e.lib.decoder_prefill.call_args_list], [2048, 2048, 512])
            self.assertFalse(self.calls)

    def test_snapshot_policy(self):
        e = self.engine
        e.ced = False
        self.assertEqual(e.policy, 'fast/full//True/True')
        e.ced = True
        self.assertNotEqual(e.policy, 'fast/full//True/True')
        previous = e.policy
        e.args.spark_encoder_cache = True
        self.assertNotEqual(e.policy, previous)

    def test_snapshot_policy_tracks_rounding(self):
        e = self.engine
        unset = {k: v for k, v in os.environ.items() if k not in server.PREFILL_ROUNDING}
        with patch.dict(os.environ, unset, clear=True):
            plain = e.policy
            keys = {plain}
            for env in ({"TC_SPARK_INT8_EXPERTS": "1"}, {"TC_SPARK_ATTN_TILE": "16"}, {"TC_SPARK_ATTN_TILE": "1"},
                        {"TC_FUSED_PREFILL_MAX": "16"}, {"TC_FUSED_PREFILL_MAX": "48"},
                        {"TC_FUSED_PREFILL": "0"}, {"TC_PREFILL_THRESHOLD": "33"}):
                with patch.dict(os.environ, env):
                    keys.add(e.policy)
                    # The switches do nothing without the tensor prefill.
                    e.args.tc_prefill = False
                    self.assertNotIn("TC_", e.policy)
                    e.args.tc_prefill = True
            self.assertEqual(len(keys), 8)
            self.assertNotIn("TC_", plain)

    def test_decode_optimization_flags_and_policy(self):
        with patch.object(server.text, "cublas_dir", return_value=Path(".")):
            a, env = server.options([
                "--tc-prefill", "--no-prewarm-ram", "--spark-ced", "--spark-encoder-cache",
                "--spark-gpu-sample", "--spark-engram-cache", "--spark-decode-cache",
                "--spark-encoder-cap", "348", "--spark-lfu-decay", "512", "--spark-gpu-dispatch",
            ])
        self.assertEqual(env["QALT_SPARK_GPU_SAMPLE"], "1")
        self.assertEqual(env["TC_SPARK_ENGRAM_CACHE"], "1")
        self.assertEqual(env["TC_SPARK_DECODE_CACHE"], "1")
        self.assertEqual(env["TC_SPARK_ENCODER_CAP"], "348")
        self.assertEqual(env["TC_LFU_DECAY"], "512")
        self.assertEqual(env["TC_SPARK_GPU_DISPATCH"], "1")

        e = self.engine
        base = e.policy
        e.args.spark_decode_cache = True
        with patch.dict(os.environ, {"TC_SPARK_ENCODER_CAP": "348", "TC_LFU_DECAY": "512"}, clear=False):
            changed = e.policy
        self.assertNotEqual(base, changed)
        self.assertIn("cap=348", changed)
        self.assertIn("lfu=512", changed)


if __name__ == "__main__":
    unittest.main()
