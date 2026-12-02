# -*- coding: utf-8 -*-
"""`enforce_cross_arm_contamination`：一臂的实现与另一臂逐字节相同，必须被看见。

2026-12-02 实测：C 臂 work/kernels.py 与 A 臂 kernels.py sha256 完全相同，
而当时没有任何一处会报出来 —— 这一臂的数字因此不能归因给自己。
"""
import json
import os

import pytest

from harness.launch import enforce_cross_arm_contamination


def _mk(root, arm, text):
    d = os.path.join(root, "arm-%s" % arm, "task-x", "attempt-1")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "impl.py"), "w", encoding="utf-8") as f:
        f.write(text)
    return d


def test_identical_impl_across_arms_is_flagged(tmp_path):
    root = str(tmp_path)
    _mk(root, "A", "print('same')\n")
    d = _mk(root, "C", "print('same')\n")
    rec = enforce_cross_arm_contamination("C", d, {})
    hits = rec["cross_arm_identical"]
    assert hits, "逐字节相同却没被记录"
    assert hits[0]["other_arm"] == "A"


def test_different_impl_is_not_flagged(tmp_path):
    root = str(tmp_path)
    _mk(root, "A", "print('a')\n")
    d = _mk(root, "C", "print('c')\n")
    assert enforce_cross_arm_contamination("C", d, {})["cross_arm_identical"] == []


def test_reference_py_is_ignored(tmp_path):
    root = str(tmp_path)
    for arm in ("A", "C"):
        d = os.path.join(root, "arm-%s" % arm, "task-x", "attempt-1")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "reference.py"), "w", encoding="utf-8") as f:
            f.write("def reference(x): return x\n")
    d = os.path.join(root, "arm-C", "task-x", "attempt-1")
    assert enforce_cross_arm_contamination("C", d, {})["cross_arm_identical"] == []


def test_skill_tree_is_ignored(tmp_path):
    """skill/ 是 staging 的插件树，各臂本来就有相同文件。"""
    root = str(tmp_path)
    for arm in ("A", "C"):
        d = os.path.join(root, "arm-%s" % arm, "task-x", "attempt-1", "skill", "lib")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "x.py"), "w", encoding="utf-8") as f:
            f.write("print(1)\n")
    d = os.path.join(root, "arm-C", "task-x", "attempt-1")
    assert enforce_cross_arm_contamination("C", d, {})["cross_arm_identical"] == []
