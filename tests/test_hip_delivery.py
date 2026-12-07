#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""验收层「强制 HIP」：required_language=hip 的轮次必须有真 HIP 产物。

## 为什么（真臂 attempt-26/30/32/33/34/35，2026-12-05 业主「必须强制 hip」）

agent 每轮读 HIP 文档、跑基线，`kernels/moe_ops.cpp` 一直是 TODO 骨架、
lightop 适配器一直 NotImplemented —— 没有一次真写 HIP。
Stop 闸拦「中途收工」；验收层必须拦「什么都不做也被记 ok/no_progress」。

| 判据 |
|---|
| ① required_language=hip 且只有骨架 → status=invalid:hip_missing |
| ② HIP 源去掉 TODO / 适配器实现 / 有 impl-hip-native 有效记录 → 不改 status |
| ③ 不需要 hip → 不改 status |
"""
import importlib.util
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LAUNCH = REPO / "harness" / "launch.py"


def _load():
    sys.path.insert(0, str(REPO))
    spec = importlib.util.spec_from_file_location("_harness_hip_test", str(LAUNCH))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


H = _load()
CARD = "op-x"


def _mk(tmp_path, required="hip", moe_ops="// TODO(agent): kernel\n",
        lightop="raise NotImplementedError('todo')\n", ledger=None):
    cwd = tmp_path / "attempt"
    eng = cwd / "skill/src/bearkernel/engine"
    eng.mkdir(parents=True)
    (eng / "escalation.py").write_text(
        "def escalation_report(card):\n"
        "    return {'required_language': %r}\n" % required, encoding="utf-8")
    card = cwd / "skill/src/bearkernel/cards" / CARD
    (card / "kernels").mkdir(parents=True)
    (card / "baselines").mkdir(parents=True)
    (card / "runs/loop").mkdir(parents=True)
    (card / "kernels/moe_ops.cpp").write_text(moe_ops, encoding="utf-8")
    (card / "baselines/impl_p0_lightop_moe_chain.py").write_text(lightop, encoding="utf-8")
    if ledger:
        (card / "runs/loop/x.jsonl").write_text(
            "\n".join(json.dumps(r) for r in ledger) + "\n", encoding="utf-8")
    (cwd / "results").mkdir()
    (cwd / "results/bench_std.json").write_text(json.dumps(
        {"detail": {"card": CARD}, "caliber": {}}), encoding="utf-8")
    return cwd


def test_stub_marks_invalid(tmp_path):
    cwd = _mk(tmp_path)
    rec = {"status": "ok", "task": "moe-layer-l1-opt"}
    out = H.enforce_hip_delivery("C", str(cwd), rec)
    assert out["status"] == "invalid:hip_missing", out
    assert "强制 HIP" in out.get("note", ""), out.get("note")


def test_hip_source_implemented_ok(tmp_path):
    cwd = _mk(tmp_path, moe_ops=(
        "#include <hip/hip_runtime.h>\n"
        "__global__ void k(float* p) { p[0] = 1.0f; }\n"))
    rec = {"status": "ok"}
    assert H.enforce_hip_delivery("C", str(cwd), rec)["status"] == "ok"


def test_lightop_adapter_not_counted(tmp_path):
    """attempt-36 教训：lightop 适配器不算 HIP 交付。"""
    cwd = _mk(tmp_path, lightop="def moe_layer(*a, **k):\n    return None\n")
    rec = {"status": "no_progress"}
    out = H.enforce_hip_delivery("C", str(cwd), rec)
    assert out["status"] == "invalid:hip_missing", out


def test_impl_broken_record_not_counted(tmp_path):
    cwd = _mk(tmp_path, ledger=[{"tag": "impl-hip-native",
                                 "decision": "IMPL_BROKEN"}])
    rec = {"status": "ok"}
    out = H.enforce_hip_delivery("C", str(cwd), rec)
    assert out["status"] == "invalid:hip_missing", out


def test_fast_ledger_record_ok(tmp_path):
    cwd = _mk(tmp_path, ledger=[{"tag": "impl-hip-native",
                                 "decision": "REJECTED_NO_GAIN",
                                 "cand_ms": 0.20, "base_ms": 0.16}])
    rec = {"status": "no_progress"}
    assert H.enforce_hip_delivery("C", str(cwd), rec)["status"] == "no_progress"


def test_slow_ledger_record_invalid(tmp_path):
    cwd = _mk(tmp_path, ledger=[{"tag": "impl-hip-native",
                                 "decision": "REJECTED_NO_GAIN",
                                 "cand_ms": 19.55, "base_ms": 0.1576}])
    rec = {"status": "no_progress"}
    out = H.enforce_hip_delivery("C", str(cwd), rec)
    assert out["status"] == "invalid:hip_missing", out


def test_not_required_ok(tmp_path):
    cwd = _mk(tmp_path, required="triton")
    rec = {"status": "ok"}
    assert H.enforce_hip_delivery("C", str(cwd), rec)["status"] == "ok"


def test_non_ok_status_untouched(tmp_path):
    cwd = _mk(tmp_path)
    rec = {"status": "error"}
    assert H.enforce_hip_delivery("C", str(cwd), rec)["status"] == "error"
