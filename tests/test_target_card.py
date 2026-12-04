#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""验收守卫：交付卡必须是题面指定的那张（防「跑错卡」）。

真臂 attempt-14 实测（2026-12-05）：题面 `task.md` 指向 `op-moe-layer-l1`，
agent 却挑了同前缀的对照卡 `op-moe-layer-l1-opt-nofeed`，在它上面改候选/跑实验。
引擎不知道题面；**验收必须判无效**，否则错卡产出会进统计。

| # | 判据 |
|---|---|
| ① | 交付卡 ≠ 题面卡 → `invalid:wrong_card` + note 写清两张卡 |
| ② | 交付卡 == 题面卡 → 不改 |
| ③ | 题面解析不到目标卡 / 没有交付物 → 不改（向后兼容） |
"""
import json
import unittest
from pathlib import Path
from unittest import mock

import harness.launch as L


class TestTargetCard(unittest.TestCase):
    def _cwd(self, tmp, card):
        cwd = Path(tmp)
        (cwd / "results").mkdir(parents=True)
        (cwd / "results" / "bench_std.json").write_text(json.dumps(
            {"detail": {"card": card, "delivered_by": "loop.py run --deliver"},
             "shapes": []}), encoding="utf-8")
        return str(cwd)

    def test_wrong_card_invalid(self):
        with mock.patch.object(L, "_task_target_card",
                               return_value="op-moe-layer-l1"):
            import tempfile
            with tempfile.TemporaryDirectory() as d:
                rec = L.enforce_target_card(
                    "C", self._cwd(d, "op-moe-layer-l1-opt-nofeed"),
                    {"task": "t", "status": "ok"})
        self.assertEqual(rec["status"], "invalid:wrong_card")
        self.assertIn("op-moe-layer-l1", rec["note"])
        self.assertEqual(rec["wrong_card"]["got"], "op-moe-layer-l1-opt-nofeed")

    def test_right_card_untouched(self):
        with mock.patch.object(L, "_task_target_card",
                               return_value="op-moe-layer-l1"):
            import tempfile
            with tempfile.TemporaryDirectory() as d:
                rec = L.enforce_target_card(
                    "C", self._cwd(d, "op-moe-layer-l1"),
                    {"task": "t", "status": "ok"})
        self.assertEqual(rec["status"], "ok")
        self.assertNotIn("wrong_card", rec)

    def test_no_target_or_no_deliverable_untouched(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.object(L, "_task_target_card", return_value=None):
                rec = L.enforce_target_card(
                    "C", self._cwd(d, "op-moe-layer-l1"),
                    {"task": "t", "status": "ok"})
            self.assertEqual(rec["status"], "ok")
            # 没有交付物
            with mock.patch.object(L, "_task_target_card",
                                   return_value="op-moe-layer-l1"):
                rec2 = L.enforce_target_card("C", d, {"task": "t", "status": "ok"})
            self.assertEqual(rec2["status"], "ok")


if __name__ == "__main__":
    unittest.main()
