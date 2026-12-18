#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""回归守卫：`_loop_evidence` 必须按**绝对时间**比较账本 `ts`，不能字符串比前缀。

## 真臂实测（attempt-65，2026-12-06；R2《HARNESS-COMPAT-v2》§4 P0）

- 引擎进程在 `su - opb_c` 下 `TZ` 为空 → 账本 `ts` 是 **naive UTC**（`2026-12-06T01:5x`）；
- harness 以 root 跑，`record["started_at"]` 是 **本地 aware**（`2026-12-06T09:52:28+08:00`）；
- 旧实现直接比字符串前缀：`"2026-12-06T01:5x" >= "2026-12-06T09:52:28"` 恒为假
  → 本轮自己的账本被全部过滤，`loop_evidence=[]`（`requires_loop` 的题会被误判
  `invalid:no_loop_evidence`，报告里「走没走引擎」统计也失真）。

修法：两边都解析成 epoch 秒；**naive 的账本 ts 按 UTC 解释**（引擎实际写法），
aware 的一侧按绝对时间比较。本文件锁三件事：

1) naive UTC ts / aware ts（`Z`、`+08:00`）都要命中；
2) 起跑前的记录、旧账本（仓库镜像里本地 naive 的历史 ts）仍要被排除
   —— 放宽时区不能把旧账本混进来；
3) `started_at` 缺失/解析不了时不静默清空（保持原「不过滤」语义，宁可宽不可误杀）。
"""
import json
import os
import tempfile
import unittest

import harness.launch as L


def _write_ledger(cwd, records, name="20261206.jsonl", card="op-x"):
    """按引擎真实布局写一本账：<cwd>/skill/.../<card>/runs/loop/<name>.jsonl。"""
    d = os.path.join(cwd, "skill", "src", "bearkernel", "cards", card,
                     "runs", "loop")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, name)
    with open(p, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return p


class TestTsEpoch(unittest.TestCase):
    """`_ts_epoch`：把账本/起跑时刻统一成 epoch 秒（naive 按 UTC 解释）。"""

    def test_naive_is_utc(self):
        self.assertEqual(L._ts_epoch("2026-12-06T01:52:28"),
                         L._ts_epoch("2026-12-06T01:52:28+00:00"))

    def test_local_offset_equals_utc_instant(self):
        # 09:52:28+08:00 与 01:52:28Z 是同一瞬间
        self.assertEqual(L._ts_epoch("2026-12-06T09:52:28+08:00"),
                         L._ts_epoch("2026-12-06T01:52:28Z"))

    def test_zulu_and_plus_zero(self):
        self.assertEqual(L._ts_epoch("2026-12-06T01:52:28Z"),
                         L._ts_epoch("2026-12-06T01:52:28+00:00"))

    def test_invalid_or_missing_is_none(self):
        for bad in (None, "", "   ", "not-a-time", "2026-13-99T99:99:99"):
            with self.subTest(bad=bad):
                self.assertIsNone(L._ts_epoch(bad))

    def test_naive_utc_is_eight_hours_earlier_than_local_aware(self):
        """同一串时钟时间：按 UTC 解释比按 +08:00 解释早 8 小时（方向不能反）。

        attempt-65 的 bug 正出在方向：引擎 UTC 的 `01:5x` 被拿去跟本地 `09:5x` 比。
        """
        delta = (L._ts_epoch("2026-12-06T09:52:28+08:00")
                 - L._ts_epoch("2026-12-06T09:52:28"))
        self.assertEqual(delta, -8 * 3600)


class TestLoopEvidenceTimezone(unittest.TestCase):
    """`_loop_evidence` 的时区回归（本次 P0 的原始 bug）。"""

    STARTED = "2026-12-06T09:52:28+08:00"      # harness 本地 aware

    def test_naive_utc_ledger_after_local_started_at(self):
        """P0 原始 bug：naive UTC ts（引擎实际写法）被字符串比较误杀。"""
        with tempfile.TemporaryDirectory() as d:
            p = _write_ledger(d, [{"ts": "2026-12-06T01:55:00", "tag": "impl-a"}])
            got = L._loop_evidence(d, self.STARTED)
        self.assertEqual(got, [p])

    def test_naive_utc_boundary_equal_instant_included(self):
        with tempfile.TemporaryDirectory() as d:
            p = _write_ledger(d, [{"ts": "2026-12-06T01:52:28", "tag": "impl-a"}])
            self.assertEqual(L._loop_evidence(d, self.STARTED), [p])

    def test_aware_utc_z_suffix(self):
        with tempfile.TemporaryDirectory() as d:
            p = _write_ledger(d, [{"ts": "2026-12-06T01:55:00Z"}])
            self.assertEqual(L._loop_evidence(d, self.STARTED), [p])

    def test_aware_local_offset(self):
        with tempfile.TemporaryDirectory() as d:
            p = _write_ledger(d, [{"ts": "2026-12-06T09:55:00+08:00"}])
            self.assertEqual(L._loop_evidence(d, self.STARTED), [p])

    def test_record_before_start_excluded(self):
        """起跑前 52 分钟的记录不能算本轮证据。"""
        with tempfile.TemporaryDirectory() as d:
            _write_ledger(d, [{"ts": "2026-12-06T01:00:00"}])
            self.assertEqual(L._loop_evidence(d, self.STARTED), [])

    def test_staged_repo_mirror_old_naive_local_ts_excluded(self):
        """staged 副本里带着仓库的旧账本（本地 naive，如 2026-12-01T21:30:59）。

        把它按 UTC 解释只会更早，仍然被排除 —— 放宽时区不能让旧记录混进本轮。
        """
        with tempfile.TemporaryDirectory() as d:
            _write_ledger(d, [
                {"ts": "2026-12-01T21:30:59", "tag": "impl-a"},
                {"ts": "2026-12-01T21:31:11", "tag": "impl-a"},
            ])
            self.assertEqual(L._loop_evidence(d, self.STARTED), [])

    def test_mixed_old_and_new_records_same_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = _write_ledger(d, [
                {"ts": "2026-12-06T01:00:00"},      # 起跑前
                {"ts": "2026-12-06T01:56:00"},      # 起跑后
            ])
            self.assertEqual(L._loop_evidence(d, self.STARTED), [p])

    def test_multiple_ledgers_only_new_one(self):
        with tempfile.TemporaryDirectory() as d:
            old = _write_ledger(d, [{"ts": "2026-12-05T10:00:00"}],
                                name="20261205.jsonl")
            new = _write_ledger(d, [{"ts": "2026-12-06T02:00:00"}],
                                name="20261206.jsonl")
            got = L._loop_evidence(d, self.STARTED)
            self.assertNotIn(old, got)
            self.assertEqual(got, [new])

    def test_no_started_at_keeps_all_ledgers(self):
        with tempfile.TemporaryDirectory() as d:
            p = _write_ledger(d, [{"ts": "2026-12-01T00:00:00"}])
            self.assertEqual(L._loop_evidence(d), [p])
            self.assertEqual(L._loop_evidence(d, None), [p])

    def test_unparseable_started_at_does_not_drop_round(self):
        """起跑时刻写坏时不能把本轮账本全清空（旧实现会：garbage 前缀过滤一切）。"""
        with tempfile.TemporaryDirectory() as d:
            p = _write_ledger(d, [{"ts": "2026-12-06T01:55:00"}])
            self.assertEqual(L._loop_evidence(d, "garbage"), [p])

    def test_missing_ts_record_does_not_count(self):
        """没有 ts 的行不能当成「刚写的」：旧实现里 "None" > "2026..." 会被误收。"""
        with tempfile.TemporaryDirectory() as d:
            _write_ledger(d, [{"tag": "impl-a"}])
            self.assertEqual(L._loop_evidence(d, self.STARTED), [])

    def test_missing_ts_line_skipped_later_valid_line_counts(self):
        with tempfile.TemporaryDirectory() as d:
            p = _write_ledger(d, [{"tag": "impl-a"},
                                  {"ts": "2026-12-06T02:00:00"}])
            self.assertEqual(L._loop_evidence(d, self.STARTED), [p])

    def test_unparseable_ts_only_excluded(self):
        with tempfile.TemporaryDirectory() as d:
            _write_ledger(d, [{"ts": "yesterday"}])
            self.assertEqual(L._loop_evidence(d, self.STARTED), [])



def _write_artifacts_ledger(cwd, records, name="20261218.jsonl", card="moe-layer-l1"):
    """2026-12-18 起引擎真实布局：<cwd>/skill/.artifacts/ledger/<card>/<name>.jsonl。"""
    d = os.path.join(cwd, "skill", ".artifacts", "ledger", card)
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, name)
    with open(p, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return p


class TestLoopEvidenceArtifactsLedger(unittest.TestCase):
    """2026-12-18 账本布局（`.artifacts/ledger/<card>/*.jsonl`）也必须被认。"""

    STARTED = "2026-12-06T09:52:28+08:00"

    def test_artifacts_ledger_after_start_counted(self):
        with tempfile.TemporaryDirectory() as d:
            p = _write_artifacts_ledger(d, [{"ts": "2026-12-06T01:55:00"}])
            self.assertEqual(L._loop_evidence(d, self.STARTED), [p])

    def test_artifacts_ledger_old_record_excluded(self):
        with tempfile.TemporaryDirectory() as d:
            _write_artifacts_ledger(d, [{"ts": "2026-12-01T00:00:00"}])
            self.assertEqual(L._loop_evidence(d, self.STARTED), [])

    def test_both_layouts_recognized(self):
        with tempfile.TemporaryDirectory() as d:
            old = _write_ledger(d, [{"ts": "2026-12-06T02:00:00"}])
            new = _write_artifacts_ledger(d, [{"ts": "2026-12-06T02:00:00"}])
            self.assertEqual(L._loop_evidence(d, self.STARTED), sorted([old, new]))

    def test_enforce_loop_gate_accepts_artifacts_ledger(self):
        with tempfile.TemporaryDirectory() as d:
            p = _write_artifacts_ledger(d, [{"ts": "2026-12-06T01:55:00"}])
            rec = L.enforce_loop_gate("C", True, d, {"status": "ok",
                                                     "started_at": self.STARTED})
            self.assertEqual(rec["status"], "ok")
            self.assertEqual(rec["loop_evidence"], [p])


if __name__ == "__main__":
    unittest.main()
