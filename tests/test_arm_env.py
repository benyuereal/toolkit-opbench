#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""attempt-67 的 v2 开关注入（`--arm-env` / `OPBENCH_ARM_ENV`）回归测试。

## 为什么需要这个机制（实测）

C 臂带独立用户，走 `su - opb_c -c`。登录 shell **重置环境**，`subprocess`
的 `env=` 到不了被测进程；只在启动方 export 也不够。2026-12-06 用
`sh -c 'printenv OPS_V2'` 替代 claude 走真实 `_execute_once` 实测：

    C 臂（su - opb_c）: OPS_V2=<unset>    ← env= 被登录 shell 丢了
    B 臂（无 su）     : OPS_V2=prompt    ← env= 直接生效

因此修法有两条硬约束，本文件逐条钉住：
  ① 默认（不给 flag/env）只注入 `OPS_FEAS_GUARD=1`（2026-12-07 attempt-80 止损；
     显式 `OPS_FEAS_GUARD=0` 可覆盖），其余不注入任何额外 env；
  ② su 路径必须在**子 shell 里显式 export**，不能只靠 env=。
另加两条审计要求：③ 生效值记进 record（→ meta.json）；④ 不泄漏到
执行器自身 `os.environ` / 别的 arm 进程 / 复测脚本。
"""
from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from unittest import mock

import harness.launch as L

#: 2026-12-07 attempt-80 止损（业主批准）：resolve_arm_env 默认注入的可行性预检开关。
_GUARD = {"OPS_FEAS_GUARD": "1"}


def _user_exists(name: str) -> bool:
    try:
        import pwd
        pwd.getpwnam(name)
        return True
    except (KeyError, ImportError):
        return False


class _ArmEnvBase(unittest.TestCase):
    """每个用例前后恢复模块级 ARM_ENV，避免用例互相污染。"""

    def setUp(self):
        self._saved = dict(L.ARM_ENV)
        L.ARM_ENV.clear()

    def tearDown(self):
        L.ARM_ENV.clear()
        L.ARM_ENV.update(self._saved)

    def _cwd(self) -> str:
        d = tempfile.mkdtemp(prefix="opb-armenv-")
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        os.chmod(d, 0o755)          # su 到臂用户后要能 cd 进来
        return d

    def _read(self, cwd: str, name: str) -> str:
        p = os.path.join(cwd, name)
        if not os.path.isfile(p):
            return ""
        with open(p, encoding="utf-8", errors="replace") as f:
            return f.read()


class TestParse(_ArmEnvBase):
    def test_default_is_feas_guard(self):
        """默认只注入 OPS_FEAS_GUARD=1；显式条目仍可覆盖它。"""
        with mock.patch.dict(os.environ, {"OPBENCH_ARM_ENV": ""}, clear=False):
            self.assertEqual(L.set_arm_env(None), dict(_GUARD))
            self.assertEqual(L.ARM_ENV, dict(_GUARD))
            self.assertEqual(L._arm_env_exports({}), "")

    def test_explicit_guard_overrides_default(self):
        self.assertEqual(L.resolve_arm_env(["OPS_FEAS_GUARD=0"], environ={}),
                         {"OPS_FEAS_GUARD": "0"})

    def test_env_var_list_parsed(self):
        with mock.patch.dict(
                os.environ, {"OPBENCH_ARM_ENV": "OPS_V2=prompt FOO=1"}, clear=False):
            self.assertEqual(L.set_arm_env(None),
                             {**_GUARD, "OPS_V2": "prompt", "FOO": "1"})

    def test_env_var_comma_separated(self):
        with mock.patch.dict(
                os.environ, {"OPBENCH_ARM_ENV": "OPS_V2=next,BAR=2"}, clear=False):
            self.assertEqual(L.set_arm_env(None),
                             {**_GUARD, "OPS_V2": "next", "BAR": "2"})

    def test_cli_overrides_env_var(self):
        """--arm-env 覆盖 OPBENCH_ARM_ENV 同名项，其余保留。"""
        with mock.patch.dict(
                os.environ, {"OPBENCH_ARM_ENV": "OPS_V2=shadow FOO=1"}, clear=False):
            eff = L.set_arm_env(["OPS_V2=prompt"])
        self.assertEqual(eff, {**_GUARD, "OPS_V2": "prompt", "FOO": "1"})

    def test_empty_value_allowed(self):
        self.assertEqual(L.resolve_arm_env(["EMPTY="], environ={}),
                         {**_GUARD, "EMPTY": ""})

    def test_invalid_entries_refused(self):
        for bad in ("NOEQ", "1BAD=x", "=x", "A-B=x"):
            with self.subTest(item=bad), self.assertRaises(ValueError):
                L.parse_arm_env_item(bad)

    def test_reserved_keys_refused(self):
        """执行器自己管的 key 不许覆盖（否则静默破坏绑卡/预算/鉴权）。"""
        for key in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "OPS_GPU",
                    "OPBENCH_DEADLINE_TS", "OPBENCH_BUDGET_S",
                    "ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN",
                    "LD_PRELOAD", "LD_LIBRARY_PATH", "PATH"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                L.parse_arm_env_item(f"{key}=1")

    def test_exports_are_shell_quoted(self):
        out = L._arm_env_exports({"OPS_V2": "prompt", "A_B": "x y; z"})
        self.assertTrue(out.startswith("export "), out)
        self.assertTrue(out.endswith(" && "), out)
        self.assertIn("OPS_V2=prompt", out)
        self.assertIn("A_B='x y; z'", out)

    def test_set_arm_env_does_not_touch_os_environ(self):
        os.environ.pop("OPS_V2", None)
        L.set_arm_env(["OPS_V2=prompt"])
        self.assertEqual(L.ARM_ENV, {**_GUARD, "OPS_V2": "prompt"})
        self.assertNotIn("OPS_V2", os.environ)

    def test_note_arm_env_records_empty_and_transport(self):
        rec = {}
        L._note_arm_env(rec, "B", {})
        self.assertEqual(rec["arm_env"], {})
        self.assertEqual(rec["arm_env_transport"], "")
        rec = {}
        with mock.patch.object(L, "_su_prefix", lambda arm: ["su", "-", "x", "-c"]):
            L._note_arm_env(rec, "C", {"OPS_V2": "prompt"})
        self.assertEqual(rec["arm_env"], {"OPS_V2": "prompt"})
        self.assertEqual(rec["arm_env_transport"], "su-export")
        rec = {}
        with mock.patch.object(L, "_su_prefix", lambda arm: []):
            L._note_arm_env(rec, "B", {"OPS_V2": "prompt"})
        self.assertEqual(rec["arm_env_transport"], "subprocess-env")


class TestExecuteOnceTransport(_ArmEnvBase):
    """走真实 `_execute_once`（不启动 claude：用 `printenv` 当被测命令）。"""

    PRINT = ["sh", "-c", "printenv OPS_V2 || echo '<unset>'"]

    def _run(self, arm_env, arm="B", su=False):
        """走真实 _execute_once；`su=False` 时把 arm 的 su 前缀桩掉（用 env= 路径）。"""
        cwd = self._cwd()
        rec = {}
        patch = (mock.patch.object(L, "_su_prefix", lambda a: [])
                 if not su else mock.patch.object(L, "_su_prefix", L._su_prefix))
        with patch:
            L._execute_once(cwd, "", arm, 20, None, rec, self.PRINT,
                            device=None, arm_env=arm_env)
        return self._read(cwd, "_stdout.jsonl"), rec

    def test_default_is_feas_guard_only(self):
        out, rec = self._run(None)
        self.assertIn("<unset>", out)
        self.assertEqual(rec["arm_env"], dict(_GUARD))

    def test_subprocess_env_visible(self):
        out, rec = self._run({"OPS_V2": "prompt"})
        self.assertIn("prompt", out)
        self.assertNotIn("<unset>", out)
        self.assertEqual(rec["arm_env"], {"OPS_V2": "prompt"})
        self.assertEqual(rec["arm_env_transport"], "subprocess-env")

    def test_no_leak_to_next_process(self):
        """给一次额外 env，不改变执行器自身，也不影响下一次（非 arm 进程）。"""
        os.environ.pop("OPS_V2", None)
        out1, _ = self._run({"OPS_V2": "prompt"})
        self.assertIn("prompt", out1)
        self.assertNotIn("OPS_V2", os.environ)
        out2, rec2 = self._run({})
        self.assertIn("<unset>", out2)
        self.assertEqual(rec2["arm_env"], {})

    @unittest.skipUnless(
        os.geteuid() == 0 and shutil.which("su") and _user_exists("opb_c"),
        "需要 root + su + opb_c 用户（容器内跑；本机开发环境通常没有）")
    def test_su_export_path_visible(self):
        """C 臂真实路径：登录 shell 丢 env=，只有子 shell export 才能到 agent。"""
        cwd = self._cwd()
        rec = {}
        env_file = os.path.join(cwd, "probe.env")
        with open(env_file, "w", encoding="utf-8") as f:
            f.write("ANTHROPIC_BASE_URL=http://127.0.0.1:1\n"
                    "ANTHROPIC_AUTH_TOKEN=dummy-token\n")
        with mock.patch.object(L, "ENV_FILE", env_file):
            L._execute_once(cwd, "", "C", 20, None, rec, self.PRINT,
                            device=None, arm_env={"OPS_V2": "prompt"})
        out = self._read(cwd, "_stdout.jsonl")
        self.assertIn("prompt", out, out)
        self.assertNotIn("<unset>", out)
        self.assertEqual(rec["arm_env"], {"OPS_V2": "prompt"})
        self.assertEqual(rec["arm_env_transport"], "su-export")


class TestExecuteLoops(_ArmEnvBase):
    """续跑循环里 arm_env 必须一直带着（不能只在第一轮生效）。"""

    def test_execute_forwards_arm_env_to_execute_once(self):
        cwd = self._cwd()
        rec = {}
        seen = {}

        def fake_once(cwd_, prompt, arm, budget, max_usd, record, cmd,
                      device=None, arm_env=None):
            seen["arm_env"] = arm_env
            return "ok", 0, 1.0, "sid"

        with mock.patch.object(L, "_fix_artifact_perms", lambda c: None), \
                mock.patch.object(L, "_stage_mcp_config", lambda *a, **k: None), \
                mock.patch.object(L, "_execute_once", fake_once), \
                mock.patch.object(L, "_has_deliverable", lambda c: True):
            L._execute(cwd, "prompt", "C", 600, None, rec,
                       arm_env={"OPS_V2": "prompt"})

        self.assertEqual(seen["arm_env"], {"OPS_V2": "prompt"})
        # meta 由 run_one/_execute_once 落；这里只钉「续跑循环转发没丢」


class TestCli(_ArmEnvBase):
    def test_cli_flag_sets_arm_env(self):
        with mock.patch.dict(os.environ, {"OPBENCH_ARM_ENV": ""}, clear=False), \
                mock.patch.object(L, "run_one",
                                  return_value={"status": "ok"}) as run_one:
            rc = L.main(["--task", "moe-asm-fmoe-l5", "--arm", "C",
                         "--budget", "600", "--dry-run",
                         "--arm-env", "OPS_V2=prompt"])
        self.assertEqual(rc, 0)
        self.assertEqual(L.ARM_ENV, {**_GUARD, "OPS_V2": "prompt"})
        self.assertEqual(run_one.call_args.args[:2], ("moe-asm-fmoe-l5", "C"))

    def test_cli_invalid_reserved_exits_2(self):
        with self.assertRaises(SystemExit) as ctx:
            L.main(["--task", "x", "--arm", "C",
                    "--arm-env", "HIP_VISIBLE_DEVICES=0"])
        self.assertEqual(ctx.exception.code, 2)

    def test_main_picks_up_opbench_arm_env(self):
        with mock.patch.dict(
                os.environ, {"OPBENCH_ARM_ENV": "OPS_V2=next"}, clear=False), \
                mock.patch.object(L, "run_one", return_value={"status": "ok"}):
            L.main(["--task", "moe-asm-fmoe-l5", "--arm", "C",
                    "--budget", "600", "--dry-run"])
        self.assertEqual(L.ARM_ENV, {**_GUARD, "OPS_V2": "next"})


if __name__ == "__main__":
    unittest.main()
