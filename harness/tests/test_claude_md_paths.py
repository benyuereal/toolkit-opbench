# -*- coding: utf-8 -*-
"""C 臂 CLAUDE.md 里写的 `python3 -I <path>` 必须能真的跑到。

## 为什么（2026-12-01 实测）

CLAUDE.md 是**运行期渲染**的，仓里没有静态文件可扫，所以死链检查覆盖不到它。
而它恰好是「遇到没有现成卡怎么办」的唯一出口：

    python3 -I {plugin}/../scripts/op_bootstrap.py    ← 少了 ../，路径不存在
    实际应为 {plugin}/../../scripts/op_bootstrap.py

`advance.py` 同样死链，于是两条出口全断。这个模板每渲染一次就再生产一份死链，
所以必须用测试把「渲染出来的路径存在」钉住。
"""
import os
import re

import pytest

from harness.arms import c as arm_c

CMD = re.compile(r"python3\s+-I\s+([A-Za-z0-9_./-]+)")


@pytest.fixture()
def skill_tree(tmp_path):
    """造一棵最小 skill 树：plugin 目录 + 它上面一层的 scripts/。"""
    skill = tmp_path / "skill"
    (skill / "Plugins" / "ops" / "engine").mkdir(parents=True)
    (skill / "Plugins" / "ops" / "engine" / "loop.py").write_text("pass\n")
    (skill / "scripts").mkdir()
    for name in ("op_bootstrap.py", "advance.py"):
        (skill / "scripts" / name).write_text("pass\n")
    return skill


def _render(skill_tree):
    return arm_c.CLAUDE_MD.format(plugin=str(skill_tree / "Plugins" / "ops"))


def test_rendered_commands_all_exist(skill_tree):
    md = _render(skill_tree)
    paths = [p.rstrip(".:") for p in CMD.findall(md)]
    assert paths, "模板里一条 python3 -I 都没有？渲染可能坏了"
    missing = [p for p in paths if not os.path.isfile(p)]
    assert not missing, "CLAUDE.md 里的命令指向不存在的文件：%s" % missing


def test_no_deadlink_form_left(skill_tree):
    """回归钉子：`{plugin}/../scripts` 这个形式本身是错的（少一层）。

    注意要在**模板原文**上查：渲染后的 `../../scripts/` 里也含有
    `/../scripts/` 这个子串，拿渲染结果查会自己坑自己。
    """
    assert "{plugin}/../scripts/" not in arm_c.CLAUDE_MD
    md = _render(skill_tree)
    assert "{plugin}/../../scripts/op_bootstrap.py" in arm_c.CLAUDE_MD
    assert os.path.isfile(str(skill_tree / "scripts" / "op_bootstrap.py"))
    assert md
