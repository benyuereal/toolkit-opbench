# -*- coding: utf-8 -*-
"""精度门要能找到臂写的实现：`impl:moe_layer`（不带 .py）+ 兄弟模块 import。

2026-12-02 A 臂实测：一份 cos=0.999991 的正确实现被判 accuracy FAIL，
原因只是 `bench_std.impl` 写成 `impl:moe_layer`（少 .py），且 impl 是薄壳
（`from fast_impl import moe_layer`）。
"""
import json
import os

import pytest

import harness.launch as L
from harness.launch import enforce_accuracy

# 真实执行用户实现（torch 张量对比），单例 ~3s：快速道用 -m "not slow" 排除。
pytestmark = pytest.mark.slow


def _make_task(root, task="t-acc"):
    d = os.path.join(root, "tasks", task)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "reference.py"), "w", encoding="utf-8") as f:
        f.write("def reference(x):\n    return x * 2\n")
    with open(os.path.join(d, "definition.json"), "w", encoding="utf-8") as f:
        json.dump({"axes": {"M": {"type": "var", "domain": {"values": [8]}}},
                   "inputs": {"x": {"shape": ["M"], "dtype": "bfloat16"}}}, f)
    return task


@pytest.fixture()
def repo(tmp_path, monkeypatch):
    """假的仓库根：<tmp>/harness/launch.py + <tmp>/tasks/<task>/reference.py。"""
    (tmp_path / "harness").mkdir()
    monkeypatch.setattr(L, "__file__", str(tmp_path / "harness" / "launch.py"))
    return tmp_path


def test_impl_without_py_suffix_resolves(repo):
    task = _make_task(str(repo))
    cwd = str(repo / "arm")
    os.makedirs(os.path.join(cwd, "results"), exist_ok=True)
    with open(os.path.join(cwd, "impl.py"), "w", encoding="utf-8") as f:
        f.write("import torch\n\ndef moe_layer(x):\n    return (x.float() * 2).to(torch.bfloat16)\n")
    with open(os.path.join(cwd, "results", "bench_std.json"), "w", encoding="utf-8") as f:
        json.dump({"impl": "impl:moe_layer",
                   "shapes": [{"uuid": "u", "axes": {"M": 8}}]}, f)

    out = enforce_accuracy("A", cwd, {"task": task, "status": "ok"})
    assert out["accuracy"]["ok"] is True, out["accuracy"]


def test_sibling_module_import_works(repo):
    """impl 是薄壳：`from fast_impl import moe_layer` —— 兄弟模块必须能 import。"""
    task = _make_task(str(repo))
    cwd = str(repo / "arm2")
    os.makedirs(os.path.join(cwd, "results"), exist_ok=True)
    with open(os.path.join(cwd, "fast_impl.py"), "w", encoding="utf-8") as f:
        f.write("import torch\n\ndef moe_layer(x):\n    return (x.float() * 2).to(torch.bfloat16)\n")
    with open(os.path.join(cwd, "impl.py"), "w", encoding="utf-8") as f:
        f.write("from fast_impl import moe_layer  # noqa: F401\n")
    with open(os.path.join(cwd, "results", "bench_std.json"), "w", encoding="utf-8") as f:
        json.dump({"impl": "impl:moe_layer",
                   "shapes": [{"uuid": "u", "axes": {"M": 8}}]}, f)

    out = enforce_accuracy("A", cwd, {"task": task, "status": "ok"})
    assert out["accuracy"]["ok"] is True, out["accuracy"]
