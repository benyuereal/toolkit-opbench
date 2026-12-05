# -*- coding: utf-8 -*-
"""`launch.py` 交付物判定的回归测试。

不用 GPU、不起 claude，只测两件事：
  1. 什么算"最终交付物"（判错会把臂掐在错误的时刻，或者用路径惩罚一条臂）；
  2. `_wait_with_deliverable` 会不会在交付物写完时收工、在没写完时继续等。

背景（2026-11-27 实测）：三臂测试连跑 5 次，每次每个单元都记 `timeout`，
而 `results/bench_std.json` 明明已经写在磁盘上。根因是
`proc.wait(timeout=budget_s)` 死等 + 只在退出后看磁盘。这些测试锁住修复。
"""
import os
import subprocess
import time

import pytest

from harness.launch import (_final_deliverable_sig, _has_deliverable,
                             _has_final_deliverable, _wait_with_deliverable)


@pytest.fixture()
def cwd(tmp_path):
    return str(tmp_path)


def _write(path, text="{}"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


# --------------------------------------------------------------- 判定口径
def test_empty_cwd_has_no_deliverable(cwd):
    assert _has_deliverable(cwd) is False
    assert _has_final_deliverable(cwd) is False


def test_bench_std_at_root_counts_as_final(cwd):
    _write(os.path.join(cwd, "results", "bench_std.json"))
    assert _has_final_deliverable(cwd) is True


def test_report_md_counts_as_final(cwd):
    _write(os.path.join(cwd, "report.md"), "# hi")
    assert _has_final_deliverable(cwd) is True


def test_bench_std_in_subdir_counts_as_final(cwd):
    """实测 D 臂写到 scripts/results/bench_std.json —— 不能因此判它没交付。"""
    _write(os.path.join(cwd, "scripts", "results", "bench_std.json"))
    assert _has_final_deliverable(cwd) is True
    assert _has_deliverable(cwd) is True


def test_intermediate_json_is_not_final(cwd):
    """地板分析先落盘、数字后落盘。按"有 json 就停"会掐掉唯一带数字的文件。"""
    _write(os.path.join(cwd, "results", "floor_analysis.json"))
    assert _has_deliverable(cwd) is True        # 干了活
    assert _has_final_deliverable(cwd) is False  # 但没交付


# ------------------------------------------- staged 树里的产物不算臂的交付
def test_staged_skill_results_are_not_deliverable(cwd):
    """卡自带的 `skill/results/bench_std.json` 不是这一轮的交付物。

    2026-12-01 moe-layer-l1 C 臂实测：staged 卡里躺着一份两小时前、
    属于另一道题的 bench_std.json，一层子目录 glob 把它当成 C 的交付物，
    于是「没交」被记成 `timeout_with_deliverable`，再判 invalid ——
    报告上看起来是「交了但不合格」，与事实相反。
    """
    _write(os.path.join(cwd, "skill", "results", "bench_std.json"))
    assert _has_final_deliverable(cwd) is False
    assert _has_deliverable(cwd) is False


def test_staged_skill_intermediate_and_report_are_not_deliverable(cwd):
    _write(os.path.join(cwd, "skill", "results", "floor_analysis.json"))
    _write(os.path.join(cwd, "skill", "report.md"), "# 卡里的旧文档")
    _write(os.path.join(cwd, "skillhub", "results", "bench_std.json"))
    assert _has_deliverable(cwd) is False
    assert _has_final_deliverable(cwd) is False


def test_real_deliverable_wins_over_staged_one(cwd):
    """真有交付物时照常认；staged 那份不能顶替，也不能污染读取顺序。"""
    _write(os.path.join(cwd, "skill", "results", "bench_std.json"), '{"task": "old"}')
    _write(os.path.join(cwd, "results", "bench_std.json"), '{"task": "new"}')
    from harness.launch import _bench_std_files
    files = _bench_std_files(cwd)
    assert [os.path.relpath(p, cwd) for p in files] == [
        os.path.join("results", "bench_std.json")]


def test_sig_tracks_size_and_mtime(cwd):
    p = os.path.join(cwd, "results", "bench_std.json")
    _write(p, "{}")
    a = _final_deliverable_sig(cwd)
    _write(p, '{"x": 1}')
    os.utime(p, (time.time() + 10, time.time() + 10))
    b = _final_deliverable_sig(cwd)
    assert a and b and a != b


# --------------------------------------------------------------- 等待行为
def _sleep_proc(sec=30):
    return subprocess.Popen(["sleep", str(sec)])


@pytest.mark.slow
def test_no_deliverable_waits_until_timeout(cwd):
    p = _sleep_proc()
    try:
        t0 = time.monotonic()
        out = _wait_with_deliverable(p, cwd, budget_s=1.0, poll_s=0.1)
        assert out == "timeout"
        assert time.monotonic() - t0 < 5
        assert p.poll() is None          # 调用方负责杀；这里验证"没被提前杀"
    finally:
        p.kill()
        p.wait()


def test_exited_normally_is_not_delivered(cwd):
    p = subprocess.Popen(["true"])
    assert _wait_with_deliverable(p, cwd, budget_s=5.0, poll_s=0.1) == "exited"


@pytest.mark.slow
def test_delivered_when_final_file_appears_and_settles(cwd):
    p = _sleep_proc()
    try:
        t0 = time.monotonic()
        # 0.2s 后落地，poll 0.1s，grace 0.2s ⇒ 应远早于 30s 就返回
        def land():
            time.sleep(0.2)
            _write(os.path.join(cwd, "results", "bench_std.json"))

        import threading
        threading.Thread(target=land, daemon=True).start()
        out = _wait_with_deliverable(p, cwd, budget_s=20.0, poll_s=0.1,
                                     grace_s=0.2)
        assert out == "delivered"
        assert time.monotonic() - t0 < 10
    finally:
        p.kill()
        p.wait()


@pytest.mark.slow
def test_grace_restarts_when_file_keeps_changing(cwd):
    """交付物还在改的时候不许收工——否则拿到的是初版，不是它的定稿。"""
    p = _sleep_proc()
    rel = os.path.join("results", "bench_std.json")
    try:
        _write(os.path.join(cwd, rel), "{}")
        stop = False

        def churn():
            i = 0
            while not stop:
                i += 1
                _write(os.path.join(cwd, rel), "{}" * i)
                time.sleep(0.05)

        import threading
        th = threading.Thread(target=churn, daemon=True)
        th.start()
        t0 = time.monotonic()
        out = _wait_with_deliverable(p, cwd, budget_s=1.5, poll_s=0.1,
                                     grace_s=0.6)
        stop = True
        th.join(timeout=2)
        # 一直在改 ⇒ 不给 delivered，等到预算耗尽
        assert out == "timeout"
        assert time.monotonic() - t0 >= 1.0
    finally:
        p.kill()
        p.wait()


def test_deliverable_that_only_appears_at_the_end_is_still_caught(cwd):
    """没提前收工的场景（进程自己退出）也必须能判出交付物在。"""
    p = subprocess.Popen(
        ["sh", "-c", "mkdir -p results && echo '{}' > results/bench_std.json"],
        cwd=cwd)
    assert _wait_with_deliverable(p, cwd, budget_s=10.0, poll_s=0.05) == "exited"
    assert _has_final_deliverable(cwd) is True



# ------------------------------------------- 早退默认关闭（否则丢 token/成本）
@pytest.mark.slow
def test_early_stop_off_by_default(tmp_path):
    """不设 OPBENCH_EARLY_STOP 时，交付物出现也不能提前收工。"""
    cwd = str(tmp_path)
    os.makedirs(os.path.join(cwd, "results"), exist_ok=True)
    with open(os.path.join(cwd, "results", "bench_std.json"), "w") as f:
        f.write("{}")
    old = os.environ.pop("OPBENCH_EARLY_STOP", None)
    try:
        p = _sleep_proc()
        try:
            out = _wait_with_deliverable(p, cwd, budget_s=1.0, poll_s=0.1)
            assert out == "timeout", "默认必须是等到预算耗尽，实际 %r" % out
        finally:
            p.kill()
            p.wait()
    finally:
        if old is not None:
            os.environ["OPBENCH_EARLY_STOP"] = old


def test_early_stop_on_env_enables_it(tmp_path):
    cwd = str(tmp_path)
    os.makedirs(os.path.join(cwd, "results"), exist_ok=True)
    with open(os.path.join(cwd, "results", "bench_std.json"), "w") as f:
        f.write("{}")
    old = os.environ.get("OPBENCH_EARLY_STOP")
    os.environ["OPBENCH_EARLY_STOP"] = "1"
    try:
        p = _sleep_proc()
        try:
            t0 = time.monotonic()
            out = _wait_with_deliverable(p, cwd, budget_s=20.0, poll_s=0.1,
                                           grace_s=0.2)
            assert out == "delivered"
            assert time.monotonic() - t0 < 10
        finally:
            p.kill()
            p.wait()
    finally:
        if old is None:
            os.environ.pop("OPBENCH_EARLY_STOP", None)
        else:
            os.environ["OPBENCH_EARLY_STOP"] = old
