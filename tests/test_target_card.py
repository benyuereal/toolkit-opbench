#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""验收守卫：交付卡必须是题面指定的那张（防「跑错卡」）。

真臂 attempt-14 实测（2026-12-05）：题面 `task.md` 指向 `moe-layer-l1`，
agent 却挑了同前缀的对照卡 `moe-layer-l1-opt-nofeed`，在它上面改候选/跑实验。
引擎不知道题面；**验收必须判无效**，否则错卡产出会进统计。

| # | 判据 |
|---|---|
| ① | 交付卡 ≠ 题面卡 → `invalid:wrong_card` + note 写清两张卡 |
| ② | 交付卡 == 题面卡 → 不改 |
| ③ | 题面解析不到目标卡 / 没有交付物 → 不改（向后兼容） |
| ④ | 题面只写 `<卡>` 占位时仍要解析出目标卡（2026-12-06 R2 P1-b） |

## ④ 的来龙去脉（attempt-66 的前置补丁）

`tasks/moe-layer-l1-opt/task.md` 在 commit 5272bb7 改写门槛文案时，把原来那行
`src/bearkernel/cards/moe-layer-l1/baselines/impl.py` 弄丢了，正文只剩 `<卡>` 占位。
旧实现只用正则从 task.md 抽 `src/bearkernel/cards/(op-...)`，取不到 → `target=None`
→ **target-card 门对本题静默失效**；而仓库里还有诱饵卡 `moe-layer-l1-opt-nofeed`
（attempt-14 跑错的正是这类同前缀卡）。

现在的解析顺序（本文件逐项钉住）：
1. `task.md` 里的显式 `src/bearkernel/cards/<card>`（原逻辑，不变）；
2. `tasks/<task>/definition.json` 的可选 `target_card` 字段（显式、机器可读）；
3. 题面含 `<卡>` 占位时，按任务 id 约定回推：`<base>-opt[-变体]` → `<base>`；
4. 都解析不到 → 返回 None，但**必须告警并给正确用法**（不许静默把门关掉）。
"""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import harness.launch as L


def _cwd_with_bench(tmp, card):
    """造一个 attempt cwd + 交付物，声明交付卡是 `card`。"""
    cwd = Path(tmp)
    (cwd / "results").mkdir(parents=True, exist_ok=True)
    (cwd / "results" / "bench_std.json").write_text(json.dumps(
        {"detail": {"card": card, "delivered_by": "loop.py run --deliver"},
         "shapes": []}), encoding="utf-8")
    return str(cwd)


def _kernel_defn(**over):
    d = {
        "id": "moe-layer-l1-opt",
        "kind": "kernel",
        "family": "moe",
        "tier": "L1",
        "precision": ["bfloat16"],
        "axes": {"M": {"type": "var"},
                 "N": {"type": "const", "value": 4096}},
        "inputs": {"A": {"shape": ["M", "N"], "dtype": "bfloat16"}},
        "outputs": {"C": {"shape": ["M", "N"], "dtype": "bfloat16"}},
        "tolerance": {"rtol": 0.02, "atol": 0.01},
        "reference": "reference.py",
        "dcu": {"peak_constant": "peak_achievable:bf16"},
    }
    d.update(over)
    return d


class TestTargetCard(unittest.TestCase):
    def _cwd(self, tmp, card):
        return _cwd_with_bench(tmp, card)

    def test_wrong_card_invalid(self):
        with mock.patch.object(L, "_task_target_card",
                               return_value="moe-layer-l1"):
            import tempfile
            with tempfile.TemporaryDirectory() as d:
                rec = L.enforce_target_card(
                    "C", self._cwd(d, "moe-layer-l1-opt-nofeed"),
                    {"task": "t", "status": "ok"})
        self.assertEqual(rec["status"], "invalid:wrong_card")
        self.assertIn("moe-layer-l1", rec["note"])
        self.assertEqual(rec["wrong_card"]["got"], "moe-layer-l1-opt-nofeed")

    def test_right_card_untouched(self):
        with mock.patch.object(L, "_task_target_card",
                               return_value="moe-layer-l1"):
            import tempfile
            with tempfile.TemporaryDirectory() as d:
                rec = L.enforce_target_card(
                    "C", self._cwd(d, "moe-layer-l1"),
                    {"task": "t", "status": "ok"})
        self.assertEqual(rec["status"], "ok")
        self.assertNotIn("wrong_card", rec)

    def test_no_target_or_no_deliverable_untouched(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.object(L, "_task_target_card", return_value=None):
                rec = L.enforce_target_card(
                    "C", self._cwd(d, "moe-layer-l1"),
                    {"task": "t", "status": "ok"})
            self.assertEqual(rec["status"], "ok")
            # 没有交付物
            with mock.patch.object(L, "_task_target_card",
                                   return_value="moe-layer-l1"):
                rec2 = L.enforce_target_card("C", d, {"task": "t", "status": "ok"})
            self.assertEqual(rec2["status"], "ok")


    def test_legacy_op_alias_right_card_untouched(self):
        """旧 `op-` 名（mock / 旧声明）归一化后与新卡名等值，不算跑错卡。"""
        import tempfile
        with mock.patch.object(L, "_task_target_card",
                               return_value="op-moe-layer-l1"):
            with tempfile.TemporaryDirectory() as d:
                rec = L.enforce_target_card(
                    "C", self._cwd(d, "moe-layer-l1"),
                    {"task": "t", "status": "ok"})
        self.assertEqual(rec["status"], "ok")
        self.assertNotIn("wrong_card", rec)


class TestTargetCardResolution(unittest.TestCase):
    """`_task_target_card` 的三级解析 + 解析失败时的显式告警。"""

    def _fixture(self, tmp, task, task_md, definition=None):
        root = os.path.join(tmp, "tasks")
        d = os.path.join(root, task)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "task.md"), "w", encoding="utf-8") as f:
            f.write(task_md)
        if definition is not None:
            with open(os.path.join(d, "definition.json"), "w",
                      encoding="utf-8") as f:
                f.write(json.dumps(definition, ensure_ascii=False))
        return root

    def _resolve(self, root, task):
        with mock.patch.object(L, "TASKS_DIR", root):
            return L._task_target_card(task)

    def test_explicit_path_in_task_md_wins(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._fixture(
                tmp, "moe-layer-l1-opt",
                "本机已有实现：`src/bearkernel/cards/moe-layer-l1/baselines/impl.py`\n"
                "还有 `<卡>/runs/loop/*.jsonl`。\n")
            self.assertEqual(self._resolve(root, "moe-layer-l1-opt"),
                             "moe-layer-l1")

    def test_explicit_path_beats_definition_field(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._fixture(
                tmp, "moe-layer-l1-opt",
                "`src/bearkernel/cards/real-card/baselines/impl.py`\n",
                {"id": "moe-layer-l1-opt", "target_card": "declared-card"})
            self.assertEqual(self._resolve(root, "moe-layer-l1-opt"),
                             "real-card")

    def test_definition_target_card_field(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._fixture(
                tmp, "weird-name-l1", "只有 `<卡>` 占位，没有显式路径。\n",
                {"id": "weird-name-l1", "target_card": "weird-card"})
            self.assertEqual(self._resolve(root, "weird-name-l1"),
                             "weird-card")

    def test_placeholder_task_id_convention(self):
        """`moe-layer-l1-opt` 的题面只剩 `<卡>` 时，按 id 回推出基卡。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = self._fixture(
                tmp, "moe-layer-l1-opt",
                "分析文件：`<卡>/roofline.json`；账本 `<卡>/runs/loop/*.jsonl`。\n")
            self.assertEqual(self._resolve(root, "moe-layer-l1-opt"),
                             "moe-layer-l1")

    def test_placeholder_variant_conventions(self):
        """同族变体（-opt-a / -opt-r10）都能回推；仅有显式路径时以显式为准。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = self._fixture(tmp, "gemm-bf16-l1-opt-r10", "`<卡>` 占位\n")
            self.assertEqual(self._resolve(root, "gemm-bf16-l1-opt-r10"),
                             "gemm-bf16-l1")

    def test_unresolvable_placeholder_warns_with_usage(self):
        """既没显式路径、又没 target_card、id 也推不出 → 必须告警给正确用法。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = self._fixture(tmp, "mystery-l3",
                                 "分析文件：`<卡>/roofline.json`\n")
            with self.assertWarns(RuntimeWarning) as cm:
                card = self._resolve(root, "mystery-l3")
            self.assertIsNone(card)
            msg = str(cm.warning)
            self.assertIn("target-card", msg)
            self.assertIn("definition.json", msg)
            self.assertIn("target_card", msg)

    def test_no_placeholder_no_ref_is_silent(self):
        """题面本来就不指定卡（大多数题）→ 不告警、返回 None（向后兼容）。"""
        import warnings
        with tempfile.TemporaryDirectory() as tmp:
            root = self._fixture(tmp, "gemm-bf16-l1", "一个不点名卡的任务。\n")
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                self.assertIsNone(self._resolve(root, "gemm-bf16-l1"))
            self.assertEqual(
                [w for w in caught if issubclass(w.category, RuntimeWarning)], [])

    def test_missing_task_dir_returns_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = os.path.join(tmp, "tasks")
            os.makedirs(root)
            self.assertIsNone(self._resolve(root, "does-not-exist"))

    def test_definition_loader_accepts_target_card(self):
        """`definition.json` 的 `target_card` 是合法字段（schema 已放行）。"""
        from bench.data import definition as defn_mod
        d = _kernel_defn(target_card="moe-layer-l1")
        self.assertEqual(defn_mod.validate(d), [])
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "definition.json")
            with open(p, "w", encoding="utf-8") as f:
                f.write(json.dumps(d))
            self.assertEqual(
                defn_mod.load(p).raw.get("target_card"), "moe-layer-l1")
        # 旧 op- 前缀仍合法（别名，2026-12-18 前题面/声明用）
        self.assertEqual(
            defn_mod.validate(_kernel_defn(target_card="op-moe-layer-l1")), [])
        # 非法值要被拒
        for bad in ("", "a/b", 3):
            with self.subTest(bad=bad):
                probs = defn_mod.validate(_kernel_defn(target_card=bad))
                self.assertTrue(any("target_card" in p for p in probs), probs)


class TestTargetCardRealTask(unittest.TestCase):
    """不打桩：直接对仓库里真实的 `moe-layer-l1-opt` 题验证门已生效。"""

    def test_real_task_resolves_to_base_card(self):
        self.assertEqual(L._task_target_card("moe-layer-l1-opt"),
                         "moe-layer-l1")

    def test_real_task_other_tasks_stay_unresolved(self):
        """不点名卡的题保持原行为（None），不能因本次改动误伤。"""
        for task in ("gemm-bf16-l1", "moe-layer-l1"):
            with self.subTest(task=task):
                self.assertIsNone(L._task_target_card(task))

    def test_real_task_decoy_card_invalid(self):
        """attempt-14 的同款错卡：现在必须判 invalid:wrong_card（不打桩）。"""
        with tempfile.TemporaryDirectory() as d:
            cwd = _cwd_with_bench(d, "moe-layer-l1-opt-nofeed")
            rec = L.enforce_target_card(
                "C", cwd, {"task": "moe-layer-l1-opt", "status": "ok"})
        self.assertEqual(rec["status"], "invalid:wrong_card")
        self.assertEqual(rec["wrong_card"]["got"],
                         "moe-layer-l1-opt-nofeed")
        self.assertEqual(rec["wrong_card"]["expected"], "moe-layer-l1")

    def test_real_task_right_card_untouched(self):
        with tempfile.TemporaryDirectory() as d:
            cwd = _cwd_with_bench(d, "moe-layer-l1")
            rec = L.enforce_target_card(
                "C", cwd, {"task": "moe-layer-l1-opt", "status": "ok"})
        self.assertEqual(rec["status"], "ok")
        self.assertNotIn("wrong_card", rec)


if __name__ == "__main__":
    unittest.main()
