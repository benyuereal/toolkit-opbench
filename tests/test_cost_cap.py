#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""成本上限切断的归类（`budget_exhausted`）与预算守卫例外。

## 为什么（真臂 attempt-21 实测，2026-12-05）

impl-fastmath 实测 0.15976/0.26096（比冠军快 ~2%），但那一轮 **resume 撞
`--max-budget-usd`（$6.037 / 上限 $6.00）** → CLI exit 1、无 result 事件 →
harness 判 `status=error`，样本作废且重跑被预算守卫拦住（守卫只看 attempt-1）。

| # | 判据 |
|---|---|
| ① | 花费 ≥ 上限×0.98 且 max_usd 有值 → 判成本切断 |
| ② | 没到上限 → 不是切断（真崩了还是 error） |
| ③ | 最新一轮被切断 → 允许换预算重跑（守卫例外） |
"""
import json
import os
import unittest
from unittest import mock

import harness.launch as L


def _latest_side(root):
    """按臂返回夹具的 latest meta（只有 C 有）。"""
    def _f(arm, task_id):
        if arm != "C":
            return None
        d = os.path.join(root, "arm-C", task_id)
        best = None
        for nm in os.listdir(d):
            p = os.path.join(d, nm, "meta.json")
            if os.path.isfile(p):
                with open(p, encoding="utf-8") as f:
                    best = json.load(f)
        return best
    return _f


class TestCostHelpers(unittest.TestCase):
    def test_model_cost_sums_multi_model(self):
        mu = {"m1": {"costUSD": 1.25}, "m2": {"costUSD": 0.75}}
        self.assertAlmostEqual(L._model_cost_usd(mu), 2.0)
        self.assertEqual(L._model_cost_usd({}), 0.0)
        self.assertEqual(L._model_cost_usd(None), 0.0)

    def test_hit_cost_cap_threshold(self):
        rec = {"model_usage": {"m": {"costUSD": 5.90}}}
        self.assertTrue(L._hit_cost_cap(rec, 6.0))
        rec2 = {"model_usage": {"m": {"costUSD": 5.00}}}
        self.assertFalse(L._hit_cost_cap(rec2, 6.0))
        rec3 = {"model_usage": {"m": {"costUSD": 6.04}}}
        self.assertTrue(L._hit_cost_cap(rec3, 6.0))
        # 没有上限 → 不判
        self.assertFalse(L._hit_cost_cap(rec3, None))


class TestLatestMeta(unittest.TestCase):
    def _mk(self, root, n, status):
        d = os.path.join(root, "arm-C", "task-x", "attempt-%d" % n)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "meta.json"), "w", encoding="utf-8") as f:
            json.dump({"status": status, "budget_s": 2400}, f)

    def test_latest_meta_picks_max_attempt(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            self._mk(d, 2, "ok")
            self._mk(d, 10, "budget_exhausted")
            self._mk(d, 9, "ok")
            with mock.patch.object(L, "_guard_roots", return_value=[d]):
                got = L._latest_meta("C", "task-x")
        self.assertEqual(got["status"], "budget_exhausted")

    def test_guard_allows_rebudget_when_latest_cut(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            self._mk(d, 1, "ok")
            self._mk(d, 11, "budget_exhausted")
            meta = {"budget_s": 2400, "max_usd": 6.0}
            with mock.patch.object(L, "_guard_roots", return_value=[d]), \
                 mock.patch.object(L, "_meta_of",
                                   side_effect=lambda arm, t: meta if arm == "C" else None), \
                 mock.patch.object(L, "_latest_meta",
                                   side_effect=_latest_side(d)), \
                 mock.patch.object(L, "_ended_naturally", return_value=True):
                # 换预算：最新一轮被切断 → 例外放行（不抛）
                L.assert_arms_comparable("task-x", 2400, 12.0)

    def test_guard_blocks_rebudget_without_cut(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            self._mk(d, 1, "ok")
            self._mk(d, 11, "error")
            meta = {"budget_s": 2400, "max_usd": 6.0}
            with mock.patch.object(L, "_guard_roots", return_value=[d]), \
                 mock.patch.object(L, "_meta_of",
                                   side_effect=lambda arm, t: meta if arm == "C" else None), \
                 mock.patch.object(L, "_latest_meta",
                                   side_effect=_latest_side(d)), \
                 mock.patch.object(L, "_ended_naturally", return_value=True):
                with self.assertRaises(ValueError):
                    L.assert_arms_comparable("task-x", 2400, 12.0)


if __name__ == "__main__":
    unittest.main()
