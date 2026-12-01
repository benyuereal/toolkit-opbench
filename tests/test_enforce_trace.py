# -*- coding: utf-8 -*-
"""`enforce_trace` 的回归测试：空 trace 必须被判无效。

背景（2026-12-01 实测）：C 臂 moe-layer-l1 跑满 2400 秒，`_stdout.jsonl` 是
0 字节——整场推理没有任何留痕。没有这道门，这类样本会以 `ok` 混进三臂对照。
"""
import os

import pytest

from harness.launch import enforce_trace


@pytest.fixture()
def cwd(tmp_path):
    return str(tmp_path)


def _rec(**kw):
    r = {"arm": "C", "status": "ok", "task": "t"}
    r.update(kw)
    return r


def test_empty_trace_invalidates_ok_run(cwd):
    open(os.path.join(cwd, "_stdout.jsonl"), "w").close()   # 0 字节
    r = enforce_trace("C", cwd, _rec())
    assert r["status"] == "invalid:no_trace"
    assert r["trace"]["bytes"] == 0
    assert "trace 为空" in r["note"]


def test_missing_trace_file_also_invalid(cwd):
    r = enforce_trace("C", cwd, _rec())
    assert r["status"] == "invalid:no_trace"


def test_nonempty_trace_records_size_and_lines(cwd):
    p = os.path.join(cwd, "_stdout.jsonl")
    with open(p, "w", encoding="utf-8") as f:
        f.write('{"a":1}\n{"b":2}\n')
    r = enforce_trace("C", cwd, _rec())
    assert r["status"] == "ok"
    assert r["trace"]["bytes"] > 0
    assert r["trace"]["lines"] == 2


def test_failed_run_is_not_rewritten(cwd):
    """已经判无效/超时的样本，不要被 trace 门二次改判。"""
    r = enforce_trace("C", cwd, _rec(status="timeout"))
    assert r["status"] == "timeout"
    assert r["trace"]["bytes"] == 0


def test_exempt_flag_allows_empty(cwd):
    r = enforce_trace("C", cwd, _rec(allow_empty_trace=True))
    assert r["status"] == "ok"
    assert r["trace"]["exempt"] is True


def test_exempt_env_allows_empty(cwd, monkeypatch):
    monkeypatch.setenv("OPBENCH_ALLOW_EMPTY_TRACE", "1")
    r = enforce_trace("C", cwd, _rec())
    assert r["status"] == "ok"
