#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""产物里要显式区分「门禁额度用尽放行」「仅重测 champion」。

报告（2026-12-05）：`errors=0` 易被误读成通过 —— 实际是 Stop 闸拦满 3 次后的
设计内放行；另外要能看出本轮只是重测已有 champion（无新结论）。
"""
import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LAUNCH = REPO / "harness" / "launch.py"


def _load():
    sys.path.insert(0, str(REPO))
    spec = importlib.util.spec_from_file_location("_harness_sg_test", str(LAUNCH))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


H = _load()


def _cwd(tmp_path, blocks=None, champ=None, tags=()):
    cwd = tmp_path / "attempt"
    (cwd / ".claude").mkdir(parents=True)
    if blocks is not None:
        (cwd / ".claude/ops_stop_blocks").write_text(str(blocks), encoding="utf-8")
    card = cwd / "skill/src/bearkernel/cards/op-moe-layer-l1"
    (card / "baselines").mkdir(parents=True)
    if champ:
        (card / "baselines/base.json").write_text(
            json.dumps({"base": champ}), encoding="utf-8")
    ld = cwd / "skill/.artifacts/C/op-moe-layer-l1_x/runs/loop"
    ld.mkdir(parents=True)
    (ld / "x.jsonl").write_text("\n".join(
        json.dumps({"tag": t, "decision": "ACCEPTED"}) for t in tags) + "\n",
        encoding="utf-8")
    return str(cwd)


def test_stop_gate_exhausted_annotated(tmp_path):
    cwd = _cwd(tmp_path, blocks=3)
    rec = {"status": "no_progress", "note": "目标未达标"}
    out = H._annotate_stop_gate(cwd, rec)
    assert out["stop_gate"]["blocks"] == 3
    assert out["stop_gate"]["exhausted"] is True
    assert "非达标" in out["note"], out["note"]


def test_remeasure_only_annotated(tmp_path):
    cwd = _cwd(tmp_path, blocks=1, champ="impl-kpack", tags=["impl-kpack"])
    rec = {"status": "no_progress"}
    out = H._annotate_stop_gate(cwd, rec)
    assert out.get("remeasure_only") is True, out
    assert "仅重测 champion" in out.get("note", ""), out


def test_mixed_tags_not_remeasure_only(tmp_path):
    cwd = _cwd(tmp_path, champ="impl-kpack",
               tags=["impl-kpack", "impl-new"])
    rec = {"status": "no_progress"}
    out = H._annotate_stop_gate(cwd, rec)
    assert "remeasure_only" not in out, out
