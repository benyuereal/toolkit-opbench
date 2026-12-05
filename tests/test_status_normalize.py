#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""status=ok 必须被证据纠正：无记录/无交付物 → no_progress（attempt-51 实测）。"""
import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LAUNCH = REPO / "harness/launch.py"


def _load():
    sys.path.insert(0, str(REPO))
    spec = importlib.util.spec_from_file_location("_harness_norm_test", str(LAUNCH))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


H = _load()


def _cwd(tmp_path, recs=0, bench=False):
    cwd = tmp_path / "attempt"
    if recs:
        d = cwd / "skill/.artifacts/C/x/runs/loop"
        d.mkdir(parents=True)
        (d / "x.jsonl").write_text(
            "\n".join(json.dumps({"tag": "impl-kpack", "cand_ms": 0.15,
                                  "decision": "ACCEPTED"}) for _ in range(recs)) + "\n",
            encoding="utf-8")
    if bench:
        (cwd / "results").mkdir(parents=True)
        (cwd / "results/bench_std.json").write_text("{}", encoding="utf-8")
    cwd.mkdir(parents=True, exist_ok=True)
    return str(cwd)


def test_ok_without_evidence_becomes_no_progress(tmp_path):
    cwd = _cwd(tmp_path)
    r = H._normalize_ok_by_evidence(cwd, {"status": "ok"})
    assert r["status"] == "no_progress" and "空转" in r["note"], r


def test_records_without_bench_becomes_no_progress(tmp_path):
    cwd = _cwd(tmp_path, recs=2)
    r = H._normalize_ok_by_evidence(cwd, {"status": "ok"})
    assert r["status"] == "no_progress" and "未交付" in r["note"], r


def test_ok_with_evidence_kept(tmp_path):
    cwd = _cwd(tmp_path, recs=1, bench=True)
    r = H._normalize_ok_by_evidence(cwd, {"status": "ok"})
    assert r["status"] == "ok", r
