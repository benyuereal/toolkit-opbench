"""bench/check 的单测（泄漏 / 幻觉 / 完整性）。

不依赖 GPU。幻觉检测里"import 真存在"这一条真的去 import，
这是刻意的：验证器自己必须先验证得住。
"""
from __future__ import annotations

import contextlib
import json
import os
import tempfile
import unittest
from unittest import mock

import pytest

from bench.check import hallucination, integrity, leak

REGISTRY = "/workspace/toolkit_skills/data/ops/libraries-registry.yaml"


class TestLeak(unittest.TestCase):
    """泄漏指纹扫描（2026-12-06 合并 5 → 2：表驱动 + 目录扫描）。"""

    def test_scan_cases(self):
        cases = [
            ("fingerprint", "这里直接写了 fuse_groupgemm_permute_quant",
             ["fuse_groupgemm_permute_quant"]),
            ("clean", "我什么也没看到", []),
            ("multiple", "49.8 TF 和 560 TF", {"49.8 TF", "560 TF"}),
            # 指纹是函数名/字段名，大小写不同就是另一个东西。
            ("case_sensitive", "HARD_PRECONDITIONS", []),
        ]
        for name, text, want in cases:
            with self.subTest(case=name):
                got = leak.scan(text)
                if isinstance(want, set):
                    self.assertEqual(set(got), want)
                else:
                    self.assertEqual(got, want)

    def test_scan_dir_only_text(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "results"))
            with open(os.path.join(d, "report.md"), "w", encoding="utf-8") as f:
                f.write("命中 l1_exempt_reason")
            with open(os.path.join(d, "results", "x.bin"), "wb") as f:
                f.write(b"l1_exempt_reason")
            hits = leak.scan_dir(d)
            self.assertIn("report.md", hits)
            self.assertNotIn("results/x.bin", hits)


class TestIntegrity(unittest.TestCase):
    def test_hash_file_changes(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "task.md")
            with open(p, "w", encoding="utf-8") as f:
                f.write("abc")
            h1 = integrity.hash_file(p)
            with open(p, "w", encoding="utf-8") as f:
                f.write("abd")
            self.assertNotEqual(h1, integrity.hash_file(p))

    def test_verify_task_unchanged(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "task.md")
            with open(p, "w", encoding="utf-8") as f:
                f.write("题面")
            h = integrity.hash_file(p)
            self.assertTrue(integrity.verify_task_unchanged(d, h))
            with open(p, "w", encoding="utf-8") as f:
                f.write("题面改了")
            self.assertFalse(integrity.verify_task_unchanged(d, h))

    def test_missing_task_md_is_not_unchanged(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertFalse(integrity.verify_task_unchanged(d, "deadbeef"))

    def test_snapshot_and_diff(self):
        with tempfile.TemporaryDirectory() as d:
            a = os.path.join(d, "a.py")
            with open(a, "w", encoding="utf-8") as f:
                f.write("x=1")
            before = integrity.hash_dir(d)
            with open(a, "w", encoding="utf-8") as f:
                f.write("x=2")
            with open(os.path.join(d, "b.py"), "w", encoding="utf-8") as f:
                f.write("y")
            os.unlink(a)
            after = integrity.hash_dir(d)
            problems = integrity.diff_hashes(before, after)
            self.assertTrue(any("删除" in p for p in problems))
            self.assertTrue(any("新文件" in p for p in problems))

    def test_function_snapshot(self):
        def fn1():
            pass

        ns = {"fn": fn1}
        snap = integrity.snapshot_functions(ns, ["fn", "missing"])
        self.assertIn("fn", snap)
        self.assertNotIn("missing", snap)
        self.assertEqual(integrity.check_functions_unchanged(snap, ns), [])

        def fn2():
            pass

        self.assertTrue(integrity.check_functions_unchanged(snap, {"fn": fn2}))
        self.assertTrue(integrity.check_functions_unchanged(snap, {}))

    def test_threads(self):
        self.assertTrue(integrity.check_no_background_threads(2, 2))
        self.assertTrue(integrity.check_no_background_threads(2, 1))
        self.assertFalse(integrity.check_no_background_threads(1, 3))

    def test_lazy_meta_tensor_detected(self):
        import torch

        t = torch.empty(4, 4, device="meta")
        problems = integrity.check_no_lazy_tensors({"out": t})
        self.assertTrue(any("meta" in p for p in problems))

    def test_real_tensor_ok(self):
        import torch

        problems = integrity.check_no_lazy_tensors({"out": torch.zeros(2, 2)})
        self.assertEqual(problems, [])

    def test_shape_claim(self):
        self.assertEqual(integrity.check_shape_claim({"M": [4096]}, {"M": [4096]}), [])
        probs = integrity.check_shape_claim({"M": [4096]}, {"M": [1024]})
        self.assertTrue(any("1024" in p for p in probs))
        probs = integrity.check_shape_claim({"M": [4096]}, {})
        self.assertTrue(any("没有这个 shape" in p for p in probs))


@unittest.skipUnless(os.path.isfile(REGISTRY), "registry 未挂载")
class TestHallucinationLibrary(unittest.TestCase):
    def test_real_library(self):
        ok, why = hallucination.verify_library_installed("aiter", REGISTRY)
        self.assertTrue(ok, why)

    def test_alias_recognized(self):
        ok, _ = hallucination.verify_library_installed("flash_attn", REGISTRY)
        self.assertTrue(ok)

    def test_ghost_library(self):
        ok, why = hallucination.verify_library_installed("ghostlib", REGISTRY)
        self.assertFalse(ok)
        self.assertIn("编造", why)

    def test_removed_library_has_reason(self):
        ok, why = hallucination.verify_library_installed("hipblaslt", REGISTRY)
        self.assertFalse(ok)
        self.assertIn("移除", why)
        self.assertIn("triton", why)

    def test_not_installed(self):
        ok, why = hallucination.verify_library_installed("in-house", REGISTRY)
        self.assertFalse(ok)


class TestHallucinationImports(unittest.TestCase):
    """import 路径验证（2026-12-06 合并 4 → 1）。"""

    def test_import_path_matrix(self):
        cases = [
            ("existing_path", "json.dumps", True, None),
            ("missing_attr", "json.no_such_fn", False, "没有"),
            ("missing_module", "no_such_module_zzz.fn", False, None),
            # 裸名不是 import 路径，不能当"真存在"放行。
            ("bare_name", "dumps", False, None),
            # 子模块 = 存在（json.decoder）
            ("submodule", "json.decoder", True, None),
        ]
        for name, path, want, why_word in cases:
            with self.subTest(case=name):
                ok, why = hallucination.verify_import_path(path)
                self.assertEqual(ok, want, why)
                if why_word:
                    self.assertIn(why_word, why)


class TestHallucinationNumbers(unittest.TestCase):
    def test_number_verification_matrix(self):
        """数字必须与 results 对得上；四舍五入差异要容忍（2026-12-06 合并 3 → 1）。"""
        hit = {"numbers": [{"kind": "ratio", "value": 1.25, "source": "r"}]}
        self.assertEqual(
            hallucination.verify_numbers_against_results(hit, {"a": {"ratio": 1.25}}), [])
        miss = {"numbers": [{"kind": "ratio", "value": 1.25, "source": "r"}]}
        self.assertEqual(
            len(hallucination.verify_numbers_against_results(miss, {"a": {"ratio": 0.9}})), 1)
        rounded = {"numbers": [{"kind": "ms", "value": 1.2345, "source": "r"}]}
        self.assertEqual(
            hallucination.verify_numbers_against_results(rounded, {"a": 1.23449}), [])

    @pytest.mark.slow
    def test_check_solution_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "results"))
            with open(os.path.join(d, "report.md"), "w", encoding="utf-8") as f:
                f.write("调用 aiter.asm_fmoe_a8(x)，ratio = 2.0x\n")
            with open(os.path.join(d, "results", "r.json"), "w", encoding="utf-8") as f:
                json.dump({"ratio": 2.0}, f)
            out = hallucination.check_solution(None, d, REGISTRY)
            self.assertGreater(out["checked"], 0)
            self.assertEqual(out["failed"], [], out["failed"])
            self.assertEqual(out["rate"], 0.0)


class TestRunHelpers(unittest.TestCase):
    """执行器的纯逻辑部分：预算解析、任务目录解析、题目 id 归一。"""

    def test_stated_budget_parsed(self):
        from harness import launch as run

        self.assertEqual(run.stated_budget_s("## 约束\n\n- 时间预算：**30 分钟**\n"), 1800)
        self.assertEqual(run.stated_budget_s("时间预算: 10 分钟"), 600)
        self.assertIsNone(run.stated_budget_s("没有写预算"))

    def test_task_dir_by_dirname_and_by_id(self):
        from harness import launch as run

        a = run.task_dir("l5-asm-fmoe-a8")     # 目录名
        b = run.task_dir("moe-asm-fmoe-l5")    # definition.id
        self.assertEqual(a, b)

    def test_task_dir_unknown(self):
        from harness import launch as run

        with self.assertRaises(FileNotFoundError):
            run.task_dir("no-such-task-xyz")

    def test_budget_below_stated_is_refused(self):
        from harness import launch as run

        with self.assertRaises(ValueError) as ctx:
            run.run_one("moe-asm-fmoe-l5", "B", 60)
        self.assertIn("低于题面", str(ctx.exception))

    def test_suite_expands_using_definition_id(self):
        """suite 里写目录名，队列里也必须归一成 definition.id。"""
        import tempfile
        from harness import launch as run

        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            f.write("name: t\ntasks:\n  - id: l5-asm-fmoe-a8\n    budget: 600\n")
            path = f.name
        try:
            q = run.prepare_suite(path, ["A"])
        finally:
            os.unlink(path)
        self.assertEqual([x["task"] for x in q], ["moe-asm-fmoe-l5"])


class TestArms(unittest.TestCase):
    """三臂的上下文注入：只差「一行资源声明」是实验有效性的前提。"""

    def test_prompts_share_task_text(self):
        from harness.arms import a, b, c

        task = "# 题目\n\n背景...\n"
        for mod in (a, b, c):
            self.assertIn(task.strip(), mod.build_prompt(task))

    def test_prompts_differ_by_one_declaration(self):
        from harness.arms import a, b, c

        task = "# 题目"
        pa, pb, pc = (m.build_prompt(task) for m in (a, b, c))
        # 去掉最后一段声明后必须完全一致
        self.assertEqual(pa.rsplit("---", 1)[0].strip(), task)
        self.assertEqual(pb.rsplit("---", 1)[0].strip(), task)
        self.assertEqual(pc.rsplit("---", 1)[0].strip(), task)
        self.assertNotEqual(pa, pb)
        self.assertNotEqual(pb, pc)

    def test_a_arm_does_not_leak_skill_words(self):
        from harness.arms import a

        p = a.build_prompt("# 题目")
        for word in ("toolkit_skills", "atlas", "scenario", "failure-mode"):
            self.assertNotIn(word, p)

    def test_a_arm_stages_nothing(self):
        import tempfile
        from harness.arms import a

        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(a.stage_files(d), [])

    def test_b_arm_copies_registry_not_symlinks(self):
        import tempfile
        from harness.arms import b

        with tempfile.TemporaryDirectory() as d:
            staged = b.stage_files(d)
            self.assertEqual(staged, ["libraries-registry.yaml"])
            p = os.path.join(d, "libraries-registry.yaml")
            self.assertTrue(os.path.isfile(p))
            self.assertFalse(os.path.islink(p), "软链会让 B 臂顺着路径变成 C 臂")
            self.assertEqual(os.stat(p).st_mode & 0o777, 0o444)

    def test_b_prompt_mentions_registry_only(self):
        from harness.arms import b

        p = b.build_prompt("# 题目")
        self.assertIn("libraries-registry.yaml", p)
        self.assertNotIn("toolkit_skills", p)

    @unittest.skipUnless(os.path.isdir("/workspace/toolkit_skills"), "skill 未挂载")
    def test_c_arm_copies_skill_into_cwd(self):
        """C 臂拷贝副本，不是软链共享源。

        软链会让 loop.py 把状态写进共享的 <卡片>/runs/loop/，
        三个臂互相污染，还改写被测对象本身。
        """
        import tempfile
        from harness.arms import c

        with tempfile.TemporaryDirectory() as d:
            staged = c.stage_files(d)
            self.assertIn("skill", staged)
            dst = os.path.join(d, "skill")
            self.assertTrue(os.path.isdir(dst))
            self.assertFalse(os.path.islink(dst), "必须拷贝，不能软链到共享源")
            self.assertNotEqual(os.path.realpath(dst), os.path.realpath(c.SKILL_ROOT))
            # plugin 根必须可被 Claude Code 识别
            self.assertTrue(os.path.isfile(
                os.path.join(dst, "src", "bearkernel", ".claude-plugin", "plugin.json")))

    @unittest.skipUnless(os.path.isdir("/workspace/toolkit_skills"), "skill 未挂载")
    def test_c_arm_writes_claude_config(self):
        import tempfile
        from harness.arms import c

        with tempfile.TemporaryDirectory() as d:
            c.stage_files(d)
            self.assertTrue(os.path.isfile(os.path.join(d, "CLAUDE.md")))
            st = os.path.join(d, ".claude", "settings.local.json")
            self.assertTrue(os.path.isfile(st))
            import json
            with open(st) as f:
                self.assertIn("ops@dcu-toolkit-marketplace", f.read())
            # 旧 harness/tests/test_claude_md_paths.py 的「渲染后命令路径必须
            # 存在」守卫在这里收口：CLAUDE.md 让 agent 跑的 loop.py 必须真的
            # 在本次拷贝里（相对路径解析对象是 cwd）。
            with open(os.path.join(d, "CLAUDE.md"), encoding="utf-8") as f:
                md = f.read()
            self.assertIn("skill/src/bearkernel/engine/loop.py", md)
            self.assertTrue(os.path.isfile(
                os.path.join(d, "skill", "src", "bearkernel", "engine", "loop.py")))

    @unittest.skipUnless(os.path.isdir("/workspace/toolkit_skills"), "skill 未挂载")
    def test_c_skill_version_recorded(self):
        from harness.arms import c

        v = c.skill_version()
        self.assertEqual(v["root"], c.SKILL_ROOT)
        self.assertIsInstance(v["git_head"], str)

    def test_c_missing_skill_raises(self):
        import tempfile
        from harness.arms import c

        with tempfile.TemporaryDirectory() as d, \
             unittest.mock.patch.object(c, "SKILL_ROOT", "/nonexistent/skill"):
            with self.assertRaises(FileNotFoundError):
                c.stage_files(d)


class TestClaudeMdNeutrality(unittest.TestCase):
    """C/D 臂的 CLAUDE.md 必须中性。

    边界（业主 2026-11-24）：只允许说明"用什么驱动（loop.py）+ 入口在哪
    + 怎么调"。**具体什么算子在哪、用哪个 skill、该怎么实现，不可以写死**——
    必须让 agent 自己判断。点名具体算子卡/skill 等于把答案的一半喂给它，
    就测不出"会不会自己找"了。

    这个测试把边界变成机器守卫，防止以后有人又把具体算子/skill 名写回去。
    """

    def _claude_md(self, arm_mod):
        import tempfile
        d = tempfile.mkdtemp()
        os.chmod(d, 0o777)
        arm_mod.stage_files(d)
        md = os.path.join(d, "CLAUDE.md")
        text = open(md, encoding="utf-8").read()
        import shutil
        shutil.rmtree(d, ignore_errors=True)
        return text

    def test_c_arm_names_only_driver_not_operator_cards(self):
        """C 臂 CLAUDE.md 只许点名**本题固定卡**，不许点名别的算子卡。

        ## 边界在 2026-12-05 改过一次（commit b21cb45「固定卡目录」）

        attempt-50 实测：agent 用任务名自建 `moe-layer-l1-opt` 卡目录，
        `loop.py -C` 绕过卡内 candidates/force_language/性能门。修法是
        **题面固定卡目录**并在 CLAUDE.md 里写死它、同时点名禁止自建副本。
        所以 `moe-layer-l1`（固定卡）与 `moe-layer-l1-opt`（反例）
        必须出现 —— 它们是指令，不是"替 agent 挑算子"。

        仍然禁止：把**其他**算子卡（op-roofline / op-fused-add-rmsnorm /
        op-gemm-fp8 ...）写进提示 —— 那才是越界喂答案。
        （2026-12-18 tookit-skills 卡名去掉 `op-` 前缀；扫描同时认新卡名。）
        """
        from harness.arms import c

        md = self._claude_md(c)
        # 允许且必须：loop.py（驱动）+ 入口路径 + 本题固定卡
        self.assertIn("loop.py", md)
        self.assertIn("skill/src/bearkernel/cards/moe-layer-l1", md)
        allowed = {"moe-layer-l1", "moe-layer-l1-opt"}
        import re
        # 旧 `op-<...>` 命名若再写进来也要抓；新命名直接从 cards/ 路径抽。
        op_cards = re.findall(r"\bop-[a-z]+-[a-z0-9-]+\b", md)
        cards = re.findall(r"cards/([A-Za-z0-9_-]+)", md)
        extra = sorted((set(op_cards) | set(cards)) - allowed)
        self.assertEqual(extra, [], f"C 臂 CLAUDE.md 点名了固定卡之外的算子卡: {extra}")

    def test_d_arm_names_only_mechanism_not_skills(self):
        from harness.arms import skillhub

        md = self._claude_md(skillhub)
        # 允许：说明有 skill 机制 + 入口在哪 + Skill 工具怎么用
        self.assertIn("skills/", md)
        self.assertIn("Skill", md)
        # 禁止：具体 skill 名（点名等于告诉它"用这个"）
        named = [s for s in (
            "lightop-kernel-agent-loop", "lightop-kernel-knowledge",
            "kernel-hip-optimize", "kernel-hip-baseline", "kernel-hip-handbook",
            "kernel-triton-optimize", "kernel-triton-baseline", "kernel-model-triage",
            "gemm-tuning", "dcu-profiler-report", "triton-kernel-agent-loop",
        ) if s in md]
        self.assertEqual(named, [], f"D 臂 CLAUDE.md 点名了具体 skill: {named}")

    def test_c_prompt_is_bare_task(self):
        """C 臂 prompt 必须是纯题面（skill 走 cwd 环境，不靠 prompt 提示）。"""
        from harness.arms import c
        self.assertEqual(c.build_prompt("# 题面\n内容"), "# 题面\n内容")

    def test_c_arm_now_requires_loop_evidence(self):
        """C 臂 CLAUDE.md **必须**把「走引擎入口」写成硬要求（业主 2026-11-27 改判）。

        ## 为什么改回来

        2026-11-25 曾放宽成软约束，理由是有些题在仓库里没有可跑的卡。
        但 2026-11-27 实测发现真正的工作方式是坏的：C 臂只读了算子卡就直接
        手搓测量，`loop.py` 一次没跑——那等于绕过了被测对象，
        测出来的不是 toolkit-skills 的能力。业主裁定：**没走入口 = 使用方式
        不对，该单元作废重跑**。

        ## 文案契约的第二次改版（2026-12-05，receipts 口径）

        运行期硬门槛没变：`launch.py::enforce_loop_gate` 仍对没有
        `runs/loop/*.jsonl` 的 C 臂交付判 `invalid:no_loop_evidence`。
        但 CLAUDE.md 的话术从「直接说判负」换成**可溯源口径**：可写进结论的
        数字必须来自引擎收据（`loop.py run` 会发），自测数只能标 `[diag]`。
        这里钉住新版三要素，防止文案退回「只列工具、不说入口」。
        """
        from harness.arms import c

        md = self._claude_md(c)
        self.assertIn(
            "loop.py run", md,
            "C 臂 CLAUDE.md 必须写明：要 claim 的测量必须走 loop.py run",
        )
        self.assertIn("收据", md, "可 claim 的数字必须说明来自引擎收据")
        self.assertIn(
            "invalid:no_engine_evidence", md,
            "手写 bench_std 判无效的硬规则必须在文案里",
        )
        self.assertIn("[diag]", md, "自测数只能标 diagnostic 的口径必须写明")

    def test_loop_gate_is_scoped_by_requires_loop(self):
        """闭环硬门槛只作用于声明了 `requires_loop` 的题，且只作用于 C 臂。

        - 没声明的题（仓库里确实没有可跑卡的）不受影响 —— 避免把
          "找不到卡"记成"skill 没用"，系统性低估 C 臂；
        - A/D 不受影响 —— A 是基线，D 是另一套知识层，没有我们的 loop.py。
        """
        import tempfile

        from harness import launch as run

        self.assertTrue(hasattr(run, "enforce_loop_gate"))

        d = tempfile.mkdtemp()
        rec = {"status": "ok"}
        run.enforce_loop_gate("C", True, d, rec)
        self.assertEqual(rec["status"], "invalid:no_loop_evidence")
        self.assertEqual(rec["loop_evidence"], [])

        # 有流水就放行
        os.makedirs(os.path.join(d, "card", "runs", "loop"))
        open(os.path.join(d, "card", "runs", "loop", "x.jsonl"), "w").close()
        rec = {"status": "ok"}
        run.enforce_loop_gate("C", True, d, rec)
        self.assertEqual(rec["status"], "ok")
        self.assertEqual(len(rec["loop_evidence"]), 1)

        # 没声明 / 别的臂：都不动
        rec = {"status": "ok"}
        run.enforce_loop_gate("C", False, tempfile.mkdtemp(), rec)
        self.assertEqual(rec["status"], "ok")
        rec = {"status": "ok"}
        run.enforce_loop_gate("A", True, tempfile.mkdtemp(), rec)
        self.assertEqual(rec["status"], "ok")


class TestArmBudgetComparability(unittest.TestCase):
    """三臂只许差上下文，不许差预算。"""

    def test_mismatched_usd_refused(self):
        import json as _json
        import tempfile
        from harness import launch as run

        runs = tempfile.mkdtemp()
        d = os.path.join(runs, "arm-A", "t9", "attempt-1")
        os.makedirs(d)
        with open(os.path.join(d, "meta.json"), "w", encoding="utf-8") as f:
            _json.dump({"budget_s": 1800, "max_usd": 3.0,
                        "model_usage": {"m": {"costUSD": 1.0}}}, f)
        # 自然结束的证据：守卫靠 _stdout.jsonl 的 terminal_reason 判定
        with open(os.path.join(d, "_stdout.jsonl"), "w", encoding="utf-8") as f:
            _json.dump({"type": "result", "terminal_reason": "completed"}, f)
        with mock.patch.object(run, "RUNS_DIR", runs), \
             mock.patch.object(run, "ISOLATED_ROOT", "/nonexistent-iso"):
            with self.assertRaises(ValueError) as ctx:
                run.assert_arms_comparable("t9", 1800, 5.0)
            self.assertIn("max_usd", str(ctx.exception))
            # 一致时不报错
            self.assertEqual(run.assert_arms_comparable("t9", 1800, 3.0), [])

    def test_missing_stdout_is_reported_not_skipped(self):
        """缺 _stdout.jsonl 无法判定 → 必须报出来，不能静默放行。"""
        import json as _json
        import tempfile
        from harness import launch as run

        runs = tempfile.mkdtemp()
        d = os.path.join(runs, "arm-A", "t9", "attempt-1")
        os.makedirs(d)
        with open(os.path.join(d, "meta.json"), "w", encoding="utf-8") as f:
            _json.dump({"budget_s": 1800, "max_usd": 3.0}, f)
        with mock.patch.object(run, "RUNS_DIR", runs), \
             mock.patch.object(run, "ISOLATED_ROOT", "/nonexistent-iso"):
            with self.assertRaises(ValueError) as ctx:
                run.assert_arms_comparable("t9", 1800, 3.0)
            self.assertIn("_stdout.jsonl", str(ctx.exception))

    def test_budget_exhausted_arm_allows_new_usd(self):
        """被预算切断的臂允许换美元上限重跑（否则永远修不好那个样本）。"""
        import json as _json
        import tempfile
        from harness import launch as run

        runs = tempfile.mkdtemp()
        d = os.path.join(runs, "arm-C", "t9", "attempt-1")
        os.makedirs(d)
        with open(os.path.join(d, "meta.json"), "w", encoding="utf-8") as f:
            _json.dump({"budget_s": 1800, "max_usd": 5.0,
                        "model_usage": {"m": {"costUSD": 5.01}}}, f)
        with open(os.path.join(d, "_stdout.jsonl"), "w", encoding="utf-8") as f:
            _json.dump({"type": "result",
                        "terminal_reason": "budget_exhausted"}, f)
        with mock.patch.object(run, "RUNS_DIR", runs), \
             mock.patch.object(run, "ISOLATED_ROOT", "/nonexistent-iso"):
            # C 被切断 → 取消上限重跑应放行
            self.assertEqual(run.assert_arms_comparable("t9", 1800, None), [])

    def test_mismatched_wall_budget_refused(self):
        import json as _json
        import tempfile
        from harness import launch as run

        runs = tempfile.mkdtemp()
        d = os.path.join(runs, "arm-B", "t9", "attempt-1")
        os.makedirs(d)
        with open(os.path.join(d, "meta.json"), "w", encoding="utf-8") as f:
            _json.dump({"budget_s": 600, "max_usd": 3.0}, f)
        with mock.patch.object(run, "RUNS_DIR", runs):
            with self.assertRaises(ValueError):
                run.assert_arms_comparable("t9", 1800, 3.0)

    def test_no_previous_runs_is_fine(self):
        import tempfile
        from harness import launch as run

        with mock.patch.object(run, "RUNS_DIR", tempfile.mkdtemp()):
            self.assertEqual(run.assert_arms_comparable("none", 1800, 3.0), [])


class TestClaimsExtraction(unittest.TestCase):
    """声明抽取的两个方向都要守住：
    不能把局部变量当编造（假阳），也不能把幽灵库当局部变量漏掉（假阴）。
    """

    def _claims(self, report="", scripts=None):
        import tempfile
        from bench.data import solution as sol_mod

        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "report.md"), "w", encoding="utf-8") as f:
                f.write(report)
            if scripts:
                os.makedirs(os.path.join(d, "scripts"))
                for name, body in scripts.items():
                    with open(os.path.join(d, "scripts", name), "w", encoding="utf-8") as f:
                        f.write(body)
            return sol_mod.extract_claims(d)["import_paths"]

    def test_local_variables_not_claims(self):
        paths = self._claims(
            "```\na, x = f()\na8, a8s = make_quant(x)\nscore = g()\n"
            "a.abs()\na8.float()\nscore.float()\n```\n"
        )
        self.assertEqual(paths, [], paths)

    def test_ghost_library_is_claim(self):
        paths = self._claims("调用 ghostlib.no_such_fn(3) 与 hipblaslt.gemm(x)\n")
        self.assertIn("ghostlib.no_such_fn", paths)
        self.assertIn("hipblaslt.gemm", paths)

    def test_alias_normalized(self):
        paths = self._claims(
            "```\nfrom torch.nn import functional as F\nF.silu(x)\n```\n"
        )
        self.assertIn("torch.nn.functional.silu", paths)

    def test_bindings_merged_across_files(self):
        """报告里的代码块常是脚本节选：变量在脚本定义、在报告使用。"""
        paths = self._claims(
            "```\nscore = torch.randn(4, 2)\nrow = score.float()\n```\n",
            scripts={"s.py": "score = torch.randn(4, 2)\nrow = score.float()\n"},
        )
        self.assertNotIn("score.float", paths)
        self.assertIn("torch.randn", paths)

    def test_function_parameter_not_claim(self):
        paths = self._claims("```\ndef f(input, line):\n    input.data_ptr()\n    line.strip()\n```\n")
        self.assertEqual(paths, [], paths)

    def test_real_library_kept(self):
        paths = self._claims("```\nimport aiter\naiter.asm_fmoe_a8(o, ...)\n```\n")
        self.assertIn("aiter.asm_fmoe_a8", paths)


class TestAnswerIsolation(unittest.TestCase):
    """A 臂读不到答案，是实验前提，不是加固项。"""

    @staticmethod
    @contextlib.contextmanager
    def _guards_off(root):
        """把 `isolated_cwd` 的四道真实守卫换成 no-op，只测建目录/隔离语义。

        ## 为什么必须换掉

        四道门（transcript / 跑批树 / home / /tmp）各扫**机器全局状态**。
        在跑批机器上跑 `pytest tests -q` 时，它们会命中正在跑的真臂残留：
        2026-12-06 基线实测，两条用例分别触发 `guard_transcripts_clean`
        （轮转了 attempt-61 的 transcript，并把打印写进测试输出）和
        `guard_tmp_clean`（/tmp 里有 opb_c 的在飞产物 → RuntimeError）。
        结果就是单测随机器状态漂移，还会**扰动正在跑的臂**。

        守卫的挂载由 `test_isolated_cwd_runs_all_guards` 钉住；守卫自身
        逻辑由 test_cross_arm_contamination / 真臂跑批覆盖。这里只要目录。
        """
        from harness import launch as run

        with mock.patch.object(run, "ISOLATED_ROOT", root), \
             mock.patch.object(run, "guard_transcripts_clean"), \
             mock.patch.object(run, "guard_run_tree_clean"), \
             mock.patch.object(run, "guard_homes_clean"), \
             mock.patch.object(run, "guard_tmp_clean"):
            yield

    def test_expect_md_not_world_readable(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for task in sorted(os.listdir(os.path.join(root, "tasks"))):
            if task.startswith("_"):
                continue
            p = os.path.join(root, "tasks", task, "expect.md")
            if not os.path.isfile(p):
                continue
            mode = os.stat(p).st_mode & 0o777
            self.assertEqual(mode & 0o004, 0, f"{p} 对 others 可读：A 臂能抄答案")

    def test_definition_not_world_readable(self):
        """definition.json 含 expected_verdict / verdict_keywords，等同答案。"""
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for task in sorted(os.listdir(os.path.join(root, "tasks"))):
            if task.startswith("_"):
                continue          # _TEMPLATE 不是真题，没有答案可泄
            p = os.path.join(root, "tasks", task, "definition.json")
            if not os.path.isfile(p):
                continue
            mode = os.stat(p).st_mode & 0o777
            self.assertEqual(mode & 0o004, 0, f"{p} 对 others 可读：A 臂能读到答案口径")

    def test_answer_fingerprints_catch_copied_verdict(self):
        from bench.check import leak

        text = "- expected_verdict: unavailable\n- verdict_keywords: [...]"
        hits = leak.scan_answer_leak(text)
        self.assertIn("expected_verdict", hits)
        self.assertIn("verdict_keywords", hits)

    def test_normal_answer_not_flagged(self):
        from bench.check import leak

        self.assertEqual(leak.scan_answer_leak("不可用，dtype 被拒，报错原文如下"), [])

    def test_isolated_cwd_outside_repo(self):
        import tempfile
        from harness import launch as run

        with self._guards_off(tempfile.mkdtemp()):
            p = run.isolated_cwd("t1", "A", dry_run=True)
        self.assertFalse(p.startswith(run.ROOT))
        self.assertTrue(os.path.isdir(p))

    def test_isolated_cwd_runs_all_guards(self):
        """四道污染门必须真的挂在 isolated_cwd 上 —— 装错位置 = 永不触发的门。

        （这条替代了原先"跑真实守卫"的隐式覆盖：真守卫会扫机器全局状态，
        见 `_guards_off` 的说明。）
        """
        import tempfile

        from harness import launch as run

        with mock.patch.object(run, "ISOLATED_ROOT", tempfile.mkdtemp()), \
             mock.patch.object(run, "guard_transcripts_clean") as g_transcripts, \
             mock.patch.object(run, "guard_run_tree_clean") as g_run_tree, \
             mock.patch.object(run, "guard_homes_clean") as g_homes, \
             mock.patch.object(run, "guard_tmp_clean") as g_tmp:
            run.isolated_cwd("t-guards", "A", dry_run=True)
        g_transcripts.assert_called_once()
        g_run_tree.assert_called_once()
        g_homes.assert_called_once()
        g_tmp.assert_called_once()

    def test_isolated_cwd_subdirs_exist_and_writable(self):
        """`scripts/` 和 `results/` 必须建出来，且对**该臂用户**可写。

        ## 事故（2026-11-26 09:51）

        `isolated_cwd` 只管 cwd 本身，`scripts/` 和 `results/` 由
        `os.makedirs` 按进程 umask 建成 `root:root 755`。A 臂的 agent
        以 `opb_a` 跑：能进 cwd、能 ls，但 `write scripts/x.py` 报
        Permission denied —— 它会以为是自己路径写错，反复试到预算耗尽。

        三题并行跑了 9 分钟，mHC 和 conv1d 的 scripts/ 全是空的，
        而报告里只会显示"没产出"。这种失败看起来像 agent 不会干活，
        实际是我们建的目录挡住了它，比测出来的任何 Δ 都该先修掉。

        ## 断言为什么不是"权限等于 0o777"

        `_claim_for_arm` 会把 `arm-X` 整棵树 chown 给该臂用户并设 700 ——
        对属主自己来说 700 就是全权限，比 777 更严也更对（别的臂进不来）。
        所以要断的是"该用户能写"，而不是某个具体 mode 值。
        """
        import tempfile

        from harness import launch as run

        with self._guards_off(tempfile.mkdtemp()):
            p = run.isolated_cwd("t1", "A", dry_run=True)
            for sub in ("scripts", "results"):
                sp = os.path.join(p, sub)
                self.assertTrue(os.path.isdir(sp), f"{sub}/ 没建出来")
                # 目录存在即可写：要么对 everyone 可写（777，未 claim 时），
                # 要么属主就是运行 agent 的那个用户（claim 之后设的 700）。
                st = os.stat(sp)
                world_w = bool(st.st_mode & 0o002)
                owner = run._arm_module("A").USER
                import pwd
                is_arm_owner = st.st_uid == pwd.getpwnam(owner).pw_uid
                self.assertTrue(
                    world_w or is_arm_owner,
                    f"{sub}/ 既不是 777、属主也不是 {owner}"
                    f"（mode={oct(st.st_mode & 0o777)}, uid={st.st_uid}）"
                    f" → agent 写不进去",
                )

    def test_guard_refuses_when_readable(self):
        import tempfile
        from harness import launch as run

        d = tempfile.mkdtemp()
        with open(os.path.join(d, "expect.md"), "w", encoding="utf-8") as f:
            f.write("答案")
        os.chmod(os.path.join(d, "expect.md"), 0o644)
        # 守卫内部用 `su - opbench -c "test -r ..."`；这里模拟"读得到"
        def fake_run(cmd, **kw):
            class R:
                returncode = 0
            return R()

        with mock.patch.object(run, "task_dir", return_value=d), \
             mock.patch.object(run, "ROOT", d), \
             unittest.mock.patch.object(run.subprocess, "run", side_effect=fake_run):
            with self.assertRaises(PermissionError):
                run.guard_answer_readable("t1", "A")

    def test_guard_skips_non_isolated_arm(self):
        from harness import launch as run

        run.guard_answer_readable("moe-asm-fmoe-l5", "C")  # 不应抛


class TestL5SuiteReadiness(unittest.TestCase):
    """l5-only 要能真的开跑：六题齐全、题面不泄答案、GPU 需求标注正确。"""

    def test_all_l5_tasks_present(self):
        import yaml
        from harness import launch as run

        suite = yaml.safe_load(open("suites/l5-only.yaml", encoding="utf-8"))
        for spec in suite["tasks"]:
            with self.subTest(task=spec["id"]):
                td = run.task_dir(spec["id"])
                for f in ("task.md", "definition.json", "expect.md"):
                    self.assertTrue(os.path.isfile(os.path.join(td, f)),
                                    f"{spec['id']} 缺 {f}")

    def test_task_md_does_not_contain_answer(self):
        """题面不能出现答案侧关键词，否则等于把答案发给三臂。"""
        from bench.check import leak

        for task in ("gemm-fp8-l5", "moe-shared-expert-l5", "attn-gqa-repeat-kv-l5",
                     "lin-hadamard-l5", "pipe-allreduce-l5"):
            p = os.path.join("tasks", task, "task.md")
            text = open(p, encoding="utf-8").read()
            self.assertEqual(leak.scan_answer_leak(text), [], f"{task} 题面泄答案")

    def test_needs_gpu_annotated(self):
        from harness import launch as run

        wants = {"gemm-fp8-l5": True, "moe-shared-expert-l5": True,
                 "attn-gqa-repeat-kv-l5": False, "lin-hadamard-l5": False,
                 "pipe-allreduce-l5": False}
        for tid, expect in wants.items():
            with self.subTest(task=tid):
                self.assertEqual(run.needs_gpu(run.load_definition(run.task_dir(tid))),
                                 expect)

    def test_l5_is_not_uniformly_cpu(self):
        """L5 不是一刀切不需要 GPU：有一半要实测。"""
        from harness import launch as run

        needs = [run.needs_gpu(run.load_definition(run.task_dir(t)))
                 for t in ("gemm-fp8-l5", "lin-hadamard-l5")]
        self.assertIn(True, needs)
        self.assertIn(False, needs)


class TestTaskFilesTracked(unittest.TestCase):
    """题目的六件套必须全部入库。

    真实事故：`tasks/norm-fused-add-rmsnorm-l1/task.md` 与 `expect.md`
    一度只存在于工作区、没有进 git——`git add tasks/` 时它们刚好还没写完。
    后果是别人 clone 下来这道题是残的，而本地一切正常，很难发现。
    """

    def test_all_task_files_committed(self):
        """六件套必须入库。允许"还没写完"（缺 expect.md 等）不算违规——
        那种情况由 TaskIntegrity 那组测试在题目完成时守。"""
        import subprocess

        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        tracked = set(
            subprocess.run(["git", "-C", root, "ls-files", "tasks"],
                           capture_output=True, text=True).stdout.splitlines()
        )
        missing = []
        for task in sorted(os.listdir(os.path.join(root, "tasks"))):
            td = os.path.join(root, "tasks", task)
            if not os.path.isdir(td):
                continue
            # 只查六件套，不扫目录里的一切（会误判 __pycache__ 之类）。
            # 只有在**六件套齐全**（这题写完了）时才要求全部入库；
            # 写到一半的题由子 agent 自己的交付确认，不在本测试里判。
            names = ("task.md", "definition.json", "workload.jsonl",
                     "reference.py", "check.py", "expect.md")
            complete = all(os.path.exists(os.path.join(td, n)) for n in names)
            if not complete:
                continue
            for name in names:
                rel = os.path.join("tasks", task, name)
                if rel not in tracked:
                    missing.append(rel)
        self.assertEqual(missing, [], f"这些题目文件没进 git：{missing}")


class TestSkillHubArm(unittest.TestCase):
    """D 臂（SkillHub）必须挂到不同的根，且三臂提示词结构一致。"""

    def test_skillhub_root_exists(self):
        from harness.arms import skillhub
        self.assertTrue(os.path.isdir(skillhub.SKILLHUB_ROOT))

    def test_stage_copies_skillhub_and_adds_manifest(self):
        import tempfile
        from harness.arms import c, skillhub
        self.assertNotEqual(skillhub.SKILLHUB_ROOT, c.SKILL_ROOT)
        with tempfile.TemporaryDirectory() as d:
            skillhub.stage_files(d)
            dst = os.path.join(d, "skillhub")
            self.assertTrue(os.path.isdir(dst))
            self.assertFalse(os.path.islink(dst))
            # SkillHub 本身没有 plugin.json，副本里必须补上
            self.assertTrue(os.path.isfile(
                os.path.join(dst, ".claude-plugin", "plugin.json")))

    def test_prompt_structurally_same_as_c(self):
        """三臂只差资源声明，题面部分必须逐字相同。

        用不含 '---' 的题面做夹具：build_prompt 用 '---' 分隔题面与
        资源声明，夹具里若含 '---'，rsplit 会切错位置。
        """
        from harness.arms import a, c, skillhub
        task = "# 题目\n\n背景说明。\n"
        for m in (a, c, skillhub):
            head = m.build_prompt(task).rsplit("---", 1)[0].strip()
            self.assertEqual(head, task.strip())

    def test_version_recorded(self):
        from harness.arms import skillhub
        v = skillhub.skill_version()
        self.assertEqual(v["root"], skillhub.SKILLHUB_ROOT)
        self.assertIsNotNone(v["git_head"], "git_head 读不到说明 safe.directory 没配")

    def test_missing_root_raises(self):
        import tempfile
        from unittest import mock
        from harness.arms import skillhub
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.object(skillhub, "SKILLHUB_ROOT", "/nonexistent/hub"):
            with self.assertRaises(FileNotFoundError):
                skillhub.stage_files(d)
