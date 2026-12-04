#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""harness 验收必须看**性能目标**：`short` ⇒ `no_progress`。

## 为什么（2026-12-05 真臂 attempt-13 实测）

attempt-13 里引擎侧已经管得很严：`claim` 被性能门拦、Stop 被拦 3 次、
agent 做了 12 条实测；但交付时达成率仍 41.9%（short），而 harness 只看
`must_beat` → 判 **ok**。「交付=跑赢基线」在**验收层**又漏回来了。

本文件守四条：
| # | 判据 |
|---|---|
| ① | `gate()` blocked（short）→ status 变 `no_progress`，note 写缺口 |
| ② | `met`/`ceiling`/`unknown` → 不改 status（unknown 不惩罚缺数据） |
| ③ | 已经非 ok 的轮次（invalid/timeout）不被二次改写 |
| ④ | 引擎/卡找不到 → 不改（验收组件坏了不许把 agent 判待） |
"""
import unittest
from unittest import mock

import harness.launch as L


class _FakePerf:
    def __init__(self, blocked, why="", ev=None):
        self._b, self._w, self._e = blocked, why, ev or {}

    def gate(self, card):
        return self._b, self._w, self._e


class TestPerfTargetGate(unittest.TestCase):
    def _run(self, record, blocked=True, why="", ev=None, engine=None,
             card="/tmp/op-x"):
        if engine is None:
            engine = _FakePerf(blocked, why, ev)
        with mock.patch.object(L, "_perf_engine",
                               return_value=engine if engine is not False
                               else None), \
             mock.patch.object(L, "_skill_card", return_value=card):
            return L.enforce_perf_target("C", "/tmp/cwd", dict(record))

    def test_short_becomes_no_progress(self):
        ev = {"verdict": "short", "short": ["achieved_ratio"],
              "note": "还有 1 项硬目标未达标"}
        r = self._run({"status": "ok"}, True,
                      "还差：达成率 41.9% / 目标 70%（差 28.1pt）", ev)
        self.assertEqual(r["status"], "no_progress")
        self.assertIn("性能目标未达标", r["note"])
        self.assertEqual(r["perf_target"]["verdict"], "short")
        self.assertEqual(r["perf_target"]["short"], ["achieved_ratio"])

    def test_met_keeps_ok(self):
        r = self._run({"status": "ok"}, False, "", {"verdict": "met"})
        self.assertEqual(r["status"], "ok")
        self.assertEqual(r["perf_target"]["verdict"], "met")

    def test_unknown_keeps_ok_but_records_verdict(self):
        r = self._run({"status": "ok"}, False, "", {"verdict": "unknown"})
        self.assertEqual(r["status"], "ok")
        self.assertEqual(r["perf_target"]["verdict"], "unknown")

    def test_non_ok_status_untouched(self):
        r = self._run({"status": "invalid:accuracy"}, True, "short")
        self.assertEqual(r["status"], "invalid:accuracy")

    def test_missing_engine_untouched(self):
        r = self._run({"status": "ok"}, engine=False)
        self.assertEqual(r["status"], "ok")
        self.assertNotIn("perf_target", r)


if __name__ == "__main__":
    unittest.main()
