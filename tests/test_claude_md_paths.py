#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""守卫：C 臂 CLAUDE.md 渲染后，让 agent 跑/读的路径必须真实存在。

## 为什么（R2《HARNESS-COMPAT-v2》§4 P1-a）

C 臂模板里有两处**死路径**（v2 前就存在，attempt-66 前修）：

| 模板写的 | 实际（staged 副本里） |
|---|---|
| `scripts/advance.py` | `skill/scripts/advance.py` |
| `skill/Plugins/scripts/op_bootstrap.py` | `skill/scripts/op_bootstrap.py` |

agent 照抄会失败并浪费回合（SessionStart hook 注入的路径是对的，可兜底，
但那不是让坏路径留在提示里的理由）。模板是静态文本，光读代码看不出死，
必须在「渲染 + staging」之后把每个相对路径落到磁盘上验证。

2026-12-18 tookit-skills 二次改布局（卡名去 `op-` 前缀、`op-atlas` → `atlas`、
`advance.py` 删除、brief 归档到 `history/cards/<卡>/knowledge/`）后，
同一道守卫再次抓到 4 条死路径；夹具与 `CARD` 随真实树一起更新。

## 判据（两层）

1) 渲染文本里不许出现**裸** `scripts/...` —— staged 副本整个在 `skill/` 下，
   裸路径只会指到不存在的 `cwd/scripts/`；
2) 把 `<卡>` / `<skill>` 占位替换后，所有 `skill/...` 路径在 staged cwd 里
   必须 `os.path.exists`。两条验证路径：
   - 真实 skill 树（容器里 `/workspace/toolkit_skills` 挂载时跑，否则 skip）；
   - 最小布局 fixture（不依赖挂载，任何机器都跑，防 CI 里悄悄漏掉）。
"""
import os
import re
import tempfile
import unittest
from unittest import mock

from harness.arms import c

#: 渲染后必须存在的最小真实布局（相对 skill 源根；逐项来自 tookit 仓库实际结构）。
#: 故意只放"CLAUDE.md 指向的东西"，不放别的东西 —— 模板新增路径时这里不会
#: 自动通过，必须人工确认后加行，防止测试变成自证。
MINIMAL_LAYOUT = (
    "scripts/op_bootstrap.py",
    "src/bearkernel/engine/loop.py",
    "src/bearkernel/atlas/INDEX.md",
    "src/bearkernel/cards/moe-layer-l1/card.yaml",
    "src/bearkernel/cards/moe-layer-l1/baselines/base.json",
    "history/cards/moe-layer-l1/knowledge/brief.md",
    "src/bearkernel/.claude-plugin/plugin.json",
)

#: 题面固定卡（CLAUDE.md 写死的卡目录；`<卡>` 占位按它替换）。
CARD = "skill/src/bearkernel/cards/moe-layer-l1"

_SKILL_PATH_RE = re.compile(r"skill/[A-Za-z0-9_./-]+")
_BARE_SCRIPTS_RE = re.compile(r"(?<![\w/])scripts/[A-Za-z0-9_./-]+")
_TRAILING = ".,;:)）】"


def _make_minimal_skill_root(root):
    for rel in MINIMAL_LAYOUT:
        p = os.path.join(root, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write("# fixture: %s\n" % rel)
    return root


def _rendered_md():
    return c.CLAUDE_MD.format(plugin=c.PLUGIN_SUBDIR)


def _concrete_skill_paths(md):
    """渲染文本里所有 **解析后相对 cwd** 的 `skill/...` 路径（去重、保序）。"""
    text = md.replace("<卡>", CARD).replace("<skill>", "skill")
    out = []
    for m in _SKILL_PATH_RE.finditer(text):
        tok = m.group(0).rstrip(_TRAILING)
        if "*" in tok or "<" in tok or tok == "skill":
            continue
        if tok not in out:
            out.append(tok)
    return out


def _missing(cwd, paths):
    return [p for p in paths if not os.path.exists(os.path.join(cwd, p))]


class TestClaudeMdNoBareScriptsPath(unittest.TestCase):
    def test_no_bare_scripts_path(self):
        """渲染后不许有裸 `scripts/...`：会指到 cwd/scripts（不存在）。"""
        md = _rendered_md()
        bare = sorted(set(m.group(0) for m in _BARE_SCRIPTS_RE.finditer(md)))
        self.assertEqual(
            bare, [],
            "CLAUDE.md 里有裸 scripts/ 路径（staged 副本在 skill/ 下）：%r" % bare,
        )

    def test_known_dead_paths_not_reintroduced(self):
        """钉住 2026-12-18 修掉的旧路径（防止以后文案回退）。"""
        md = _rendered_md()
        self.assertIn("skill/scripts/op_bootstrap.py", md)
        self.assertIn("skill/src/bearkernel/atlas/INDEX.md", md)
        self.assertIn("skill/history/cards/moe-layer-l1/knowledge/brief.md", md)
        self.assertNotIn("skill/src/bearkernel/op-atlas/INDEX.md", md)
        self.assertNotIn("skill/scripts/advance.py", md)
        self.assertNotIn("cards/op-moe-layer-l1", md)
        self.assertNotRegex(md, r"(?<![\w/])scripts/advance\.py")


class TestClaudeMdRenderedPaths(unittest.TestCase):
    def test_minimal_layout_all_skill_paths_exist(self):
        """最小布局 fixture：staging 后每个 skill/ 路径都要存在（不依赖挂载）。"""
        with tempfile.TemporaryDirectory() as tmp:
            src = _make_minimal_skill_root(os.path.join(tmp, "src"))
            cwd = os.path.join(tmp, "cwd")
            with mock.patch.object(c, "SKILL_ROOT", src):
                c.stage_files(cwd)
            with open(os.path.join(cwd, "CLAUDE.md"), encoding="utf-8") as f:
                md = f.read()
            paths = _concrete_skill_paths(md)
            # 固定集合必须被覆盖到（否则"路径都存在于空集"会假绿）
            for required in ("skill/src/bearkernel/engine/loop.py",
                             "skill/scripts/op_bootstrap.py",
                             "skill/src/bearkernel/atlas/INDEX.md",
                             "skill/history/cards/moe-layer-l1/knowledge/brief.md",
                             CARD):
                self.assertIn(required, paths)
            self.assertEqual(_missing(cwd, paths), [])

    @unittest.skipUnless(
        os.path.isdir("/workspace/toolkit_skills"),
        "skill 未挂载（/workspace/toolkit_skills 不存在）",
    )
    def test_real_skill_tree_all_rendered_paths_exist(self):
        """真实 skill 树 staging 后检查（容器内跑；发现真死路径就红）。"""
        with tempfile.TemporaryDirectory() as tmp:
            c.stage_files(tmp)
            with open(os.path.join(tmp, "CLAUDE.md"), encoding="utf-8") as f:
                md = f.read()
            paths = _concrete_skill_paths(md)
            self.assertGreaterEqual(len(paths), 5)
            self.assertEqual(_missing(tmp, paths), [])


if __name__ == "__main__":
    unittest.main()
