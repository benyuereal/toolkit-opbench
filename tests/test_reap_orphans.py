# -*- coding: utf-8 -*-
"""`isolation.reap_orphans` 的用例：只清场，不误伤。

背景（2026-11-27）：三臂测试一天内作废 5 次，收摊时每次都能在
/tmp/opbench-run 下捞到上一轮遗留的 agent 进程。driver 被杀时它们
不会自己退出（`start_new_session=True` 的代价），于是两轮产物混写，
而且不报错。所以开跑前必须清场——但不能把人在用的 claude 会话也杀掉。
"""
import os

from harness.multi import isolation as iso


def test_finds_agent_under_run_root(monkeypatch):
    ps = (
        "  PID CMD\n"
        "  100 /opt/opbench-node/bin/claude -p --output-format json\n"
        "  200 su - opb_a -c cd /tmp/opbench-run/arm-A/moe-gating-l1 && claude -p\n"
        "  300 vim notes.md\n"
    )
    killed = []
    monkeypatch.setattr(iso.os, "kill", lambda pid, sig: killed.append(pid))
    hits = iso.reap_orphans(ps_output=ps)
    assert [p for p, _ in hits] == ["200"]
    assert killed == [200]


def test_ignores_processes_outside_run_root(monkeypatch):
    ps = "  PID CMD\n  100 /opt/opbench-node/bin/claude --resume\n  300 vim x\n"
    monkeypatch.setattr(iso.os, "kill", lambda pid, sig: (_ for _ in ()).throw(
        AssertionError("不该 kill 任何进程")))
    assert iso.reap_orphans(ps_output=ps) == []


def test_never_kills_itself(monkeypatch):
    me = os.getpid()
    ps = f"  PID CMD\n  {me} python3 -m harness.multi --suite three-way\n"
    monkeypatch.setattr(iso.os, "kill", lambda pid, sig: (_ for _ in ()).throw(
        AssertionError("不该 kill 自己")))
    # 命令行里没有 ISOLATED_ROOT 时本来也不会命中；这里显式让它命中
    ps = f"  PID CMD\n  {me} tail -f {iso.ISOLATED_ROOT}\n"
    assert iso.reap_orphans(ps_output=ps) == []


def test_dry_run_does_not_kill(monkeypatch):
    ps = f"  PID CMD\n  999 claude -p {iso.ISOLATED_ROOT}/arm-A/x\n"
    monkeypatch.setattr(iso.os, "kill", lambda pid, sig: (_ for _ in ()).throw(
        AssertionError("dry_run 不许 kill")))
    hits = iso.reap_orphans(dry_run=True, ps_output=ps)
    assert len(hits) == 1


def test_skips_ps_and_grep_lines(monkeypatch):
    ps = (f"  PID CMD\n  111 ps -eo pid,cmd\n"
          f"  222 sh -c grep {iso.ISOLATED_ROOT}\n")
    monkeypatch.setattr(iso.os, "kill", lambda pid, sig: (_ for _ in ()).throw(
        AssertionError("ps/grep 自身不该被当成 agent")))
    assert iso.reap_orphans(ps_output=ps) == []
