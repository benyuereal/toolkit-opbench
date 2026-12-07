# -*- coding: utf-8 -*-
"""`enforce_engine_deliverable` 的用例：C 臂交付的数字必须由引擎生成。

反向用例优先：先证明它会**拒绝**，再证明它会放行。
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "harness"))


def _launch():
    import importlib.util
    p = Path(__file__).resolve().parents[1] / "harness" / "launch.py"
    spec = importlib.util.spec_from_file_location("_launch_under_test", str(p))
    m = importlib.util.module_from_spec(spec)
    sys.modules["_launch_under_test"] = m
    spec.loader.exec_module(m)
    return m


L = _launch()


def _write(cwd, body):
    d = Path(cwd) / "results"
    d.mkdir(parents=True, exist_ok=True)
    (d / "bench_std.json").write_text(json.dumps(body), encoding="utf-8")


ENGINE_BODY = {
    "task": "x",
    "shapes": [{"uuid": "s", "median_ms": 0.1}],
    "detail": {"generated_by": "src/bearkernel/engine/loop.py::write_bench_std"},
}
HAND_BODY = {"task": "x", "shapes": [{"uuid": "s", "median_ms": 0.2}], "detail": {}}


class TestEngineEvidence(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.cwd = self._tmp.name
        os.environ.pop("OPBENCH_REQUIRE_ENGINE_EVIDENCE", None)

    def tearDown(self):
        self._tmp.cleanup()
        os.environ.pop("OPBENCH_REQUIRE_ENGINE_EVIDENCE", None)

    def test_rejects_hand_measured_single_arm(self):
        """反向：手量（无 generated_by）→ 判 no_engine_evidence。"""
        _write(self.cwd, HAND_BODY)
        rec = {"status": "ok"}
        out = L.enforce_engine_deliverable("C", self.cwd, rec)
        self.assertEqual(out["status"], "invalid:no_engine_evidence")
        self.assertIsNone(out["engine_evidence"])
        self.assertIn("generated_by", out["note"])

    def test_accepts_engine_generated(self):
        """正向：引擎生成 → 记录 evidence，状态不变。"""
        _write(self.cwd, ENGINE_BODY)
        rec = {"status": "ok"}
        out = L.enforce_engine_deliverable("C", self.cwd, rec)
        self.assertEqual(out["status"], "ok")
        self.assertTrue(out["engine_evidence"]["generated_by"].startswith("src/bearkernel/engine/"))

    def test_other_arms_untouched(self):
        """A/D 臂没有引擎，不该受影响。"""
        _write(self.cwd, HAND_BODY)
        for arm in ("A", "D"):
            rec = {"status": "ok"}
            out = L.enforce_engine_deliverable(arm, self.cwd, rec)
            self.assertEqual(out["status"], "ok")
            self.assertNotIn("engine_evidence", out)

    def test_no_bench_std_is_left_to_other_check(self):
        """没有 bench_std.json → 不在这里判（交给 no_deliverable 那层）。"""
        rec = {"status": "ok"}
        out = L.enforce_engine_deliverable("C", self.cwd, rec)
        self.assertEqual(out["status"], "ok")
        self.assertIsNone(out["engine_evidence"])

    def test_timeout_status_not_overwritten(self):
        """已经判失败的状态不该被改写成 invalid。"""
        _write(self.cwd, HAND_BODY)
        rec = {"status": "timeout"}
        out = L.enforce_engine_deliverable("C", self.cwd, rec)
        self.assertEqual(out["status"], "timeout")

    def test_env_opt_out(self):
        """OPBENCH_REQUIRE_ENGINE_EVIDENCE=0 → 跳过。"""
        _write(self.cwd, HAND_BODY)
        os.environ["OPBENCH_REQUIRE_ENGINE_EVIDENCE"] = "0"
        rec = {"status": "ok"}
        out = L.enforce_engine_deliverable("C", self.cwd, rec)
        self.assertEqual(out["status"], "ok")
        self.assertEqual(out["engine_evidence"], "skipped")

    def test_subdir_bench_std_supported(self):
        """一层子目录兜底（D 臂曾写 scripts/results/）。"""
        d = Path(self.cwd) / "scripts" / "results"
        d.mkdir(parents=True)
        (d / "bench_std.json").write_text(json.dumps(ENGINE_BODY), encoding="utf-8")
        rec = {"status": "ok"}
        out = L.enforce_engine_deliverable("C", self.cwd, rec)
        self.assertTrue(out["engine_evidence"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
