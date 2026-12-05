"""harness.ready 自检工具的单测。

## 两层结构（2026-12-06 修）

* **检查器逻辑** —— 用临时目录夹具 + `mock.patch(R.ROOT)`，确定性；
  不读真实仓库、不依赖 GPU。原先 `test_complete_ok` / `test_baseline_ok`
  直接断言整仓就绪，结果被仓库里的在飞实验数据判红（17 道派生题副本
  六件套不全 / 缺 GPU 实测基线）—— 单测不该随工作区状态漂移。
* **整仓就绪** —— integration，默认 skip（marker `env`），
  设 `OPBENCH_READY_INTEGRATION=1` 才跑。

仓库现状（2026-12-06）：`python3 -m harness.ready` 报
「17 道题不完整 / 缺 17 道基线」，来源是实验管线正在用的派生题副本
（`moe-layer-l1-opt*`、`gemm-fp8-l1`）——它们在完工前不该被算作 bench 就绪，
详见 `docs/design/HARNESS-TEST-CLEANUP.md`。
"""
from __future__ import annotations

import contextlib
import json
import os
import tempfile
import unittest
from unittest import mock

import pytest

import harness.ready as R

# 最小可过定义校验的 fixture（不引用仓库 constants / 真实任务）。
_KERNEL = {
    "id": "t-kernel", "kind": "kernel", "family": "gemm", "tier": "L1",
    "precision": ["bfloat16"],
    "axes": {"M": {"type": "var", "domain": {"values": [8, 16]}}},
    "inputs": {"A": {"shape": ["M"], "dtype": "bfloat16"}},
    "outputs": {"Y": {"shape": ["M"], "dtype": "bfloat16"}},
    "tolerance": {"rtol": 0.02, "atol": 0.05},
    "reference": "reference.py",
}
_JUDGMENT = {
    "id": "t-judge", "kind": "judgment", "family": "moe", "tier": "L5",
    "question": "q", "expected_verdict": "unavailable",
    "verdict_keywords": ["unsupport"], "forbidden_claims": ["可以融合"],
    "evidence_required": ["error_output"],
}

_INTEGRATION = os.environ.get("OPBENCH_READY_INTEGRATION") == "1"
_WHY = ("整仓 ready 是**工作区体检**而不是单测：需要 GPU 实测基线，且当前仓库"
        "有在飞实验的派生题副本（会如实报 17 道不完整 / 缺 17 道基线）。"
        "设 OPBENCH_READY_INTEGRATION=1 才跑。")


def _write(path: str, body: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(body)


def _make_task(root: str, task_id: str, kind: str = "kernel",
               complete: bool = True) -> str:
    """在假仓库里造一道题；complete=False 时缺 `check.py` / `expect.md`。"""
    td = os.path.join(root, "tasks", task_id)
    defn = dict(_KERNEL if kind == "kernel" else _JUDGMENT)
    defn["id"] = task_id
    _write(os.path.join(td, "definition.json"), json.dumps(defn, ensure_ascii=False))
    _write(os.path.join(td, "task.md"), f"# {task_id}\n")
    if kind == "kernel":
        _write(os.path.join(td, "reference.py"), "def reference(x):\n    return x\n")
        if complete:
            _write(os.path.join(td, "workload.jsonl"), "{}\n")
            _write(os.path.join(td, "check.py"), "# stub\n")
    if complete:
        _write(os.path.join(td, "expect.md"), "答案\n")
    return td


def _make_baseline(root: str, task_id: str, **over) -> None:
    b = {"task": task_id, "t_b_ms": 0.5, "t_sol_ms": 0.6, "sclk_mhz": 1200}
    b.update(over)
    _write(os.path.join(root, "baselines", f"{task_id}.json"),
           json.dumps(b, ensure_ascii=False))


@contextlib.contextmanager
def _fake_root():
    with tempfile.TemporaryDirectory() as root, \
         mock.patch.object(R, "ROOT", root):
        yield root


class TestTaskComplete(unittest.TestCase):
    """`check_task_complete`：kernel 六件套 / judgment 三件套。"""

    def test_complete_ok(self):
        with _fake_root() as root:
            _make_task(root, "t-kernel")
            _make_task(root, "t-judge", kind="judgment")
            r = R.check_task_complete()
        self.assertEqual(r["level"], "ok", r["value"])

    def test_missing_kernel_files_detected(self):
        with _fake_root() as root:
            _make_task(root, "t-kernel", complete=False)
            r = R.check_task_complete()
        self.assertEqual(r["level"], "fail")
        self.assertIn("1 道题不完整", r["value"])

    def test_underscore_template_ignored(self):
        with _fake_root() as root:
            _make_task(root, "_TEMPLATE")
            r = R.check_task_complete()
        self.assertEqual(r["level"], "ok", r["value"])


class TestBaseline(unittest.TestCase):
    """`check_baseline`：kernel 题必须有自洽基线（t_b/t_sol 为正 + 记 sclk）。"""

    def test_baseline_ok(self):
        with _fake_root() as root:
            _make_task(root, "t-kernel")
            _make_baseline(root, "t-kernel")
            r = R.check_baseline()
        self.assertEqual(r["level"], "ok", r["value"])

    def test_missing_baseline_detected(self):
        with _fake_root() as root:
            _make_task(root, "t-kernel")
            r = R.check_baseline()
        self.assertEqual(r["level"], "fail")
        self.assertIn("缺 1 道基线", r["value"])

    def test_nonpositive_baseline_flagged(self):
        with _fake_root() as root:
            _make_task(root, "t-kernel")
            _make_baseline(root, "t-kernel", t_sol_ms=0.0)
            r = R.check_baseline()
        self.assertEqual(r["level"], "fail")
        self.assertIn("异常 1 道", r["value"])

    def test_missing_sclk_flagged(self):
        with _fake_root() as root:
            _make_task(root, "t-kernel")
            _make_baseline(root, "t-kernel", sclk_mhz=None)
            r = R.check_baseline()
        self.assertEqual(r["level"], "fail")
        self.assertIn("没记 sclk", r["fix_hint"])

    def test_judgment_task_needs_no_baseline(self):
        with _fake_root() as root:
            _make_task(root, "t-judge", kind="judgment")
            r = R.check_baseline()
        self.assertEqual(r["level"], "ok", r["value"])


class TestRepoChecks(unittest.TestCase):
    """在真实仓库上稳态的就绪项（数据/权限/工具链）。"""

    def test_schema_ok(self):
        r = R.check_task_schema()
        self.assertEqual(r["level"], "ok", r["value"])

    def test_answer_isolated(self):
        r = R.check_answer_isolated()
        self.assertEqual(r["level"], "ok", r["value"])

    def test_judge_scoring_ok(self):
        r = R.check_judge_scoring()
        self.assertEqual(r["level"], "ok", r["value"])

    def test_tooling_ok(self):
        r = R.check_tooling()
        self.assertEqual(r["level"], "ok", r["value"])

    def test_render_counts(self):
        table = {n: {"level": "ok", "value": "v", "ok": True, "fix_hint": ""}
                 for n in R.CHECKS}
        out = R.render(table)
        self.assertIn("可以开跑", out)
        table["baseline"] = {"level": "fail", "value": "x", "ok": False,
                             "fix_hint": "修一下"}
        self.assertIn("不能跑", R.render(table))

    def test_exit_code(self):
        """rc=0 表示可开跑、rc=1 表示有 fail 项 —— 用假 CHECKS 钉住 CLI 语义。

        （2026-12-06 改：原实现跑真实 R.main([])，会触发 GPU/整仓/`su` 检查，
        2.8s 且随机器状态漂移。）
        """
        import contextlib as _cl
        import io
        buf = io.StringIO()
        ok_table = {"x": lambda: R._ok("v")}
        with mock.patch.object(R, "CHECKS", ok_table), _cl.redirect_stdout(buf):
            self.assertEqual(R.main([]), 0)
        bad_table = {"x": lambda: R._bad("坏了", "修")}
        with mock.patch.object(R, "CHECKS", bad_table), _cl.redirect_stdout(buf):
            self.assertEqual(R.main([]), 1)


@pytest.mark.env
@unittest.skipUnless(_INTEGRATION, _WHY)
class TestRepoReadinessIntegration(unittest.TestCase):
    """真实工作区的整仓就绪体检（integration，默认 skip）。"""

    def test_complete_ok(self):
        r = R.check_task_complete()
        self.assertEqual(r["level"], "ok", r["value"])

    def test_baseline_ok(self):
        r = R.check_baseline()
        self.assertEqual(r["level"], "ok", r["value"])


if __name__ == "__main__":
    unittest.main()
