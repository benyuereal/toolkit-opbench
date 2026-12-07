# -*- coding: utf-8 -*-
"""`enforce_deliverable_provenance`：交付物是谁写的，必须记下来。

2026-12-02 闭环四查实测：同一轮三臂里只有 C 的 bench_std 带
`detail.generated_by`（引擎写的），A/D 是手写的 —— 报表上看不出差别。
"""
import json
import os

import pytest

from harness.launch import enforce_deliverable_provenance


@pytest.fixture()
def cwd(tmp_path):
    return str(tmp_path)


def _write(cwd, doc):
    os.makedirs(os.path.join(cwd, "results"), exist_ok=True)
    with open(os.path.join(cwd, "results", "bench_std.json"), "w", encoding="utf-8") as f:
        json.dump(doc, f)


def test_engine_generated_is_recorded(cwd):
    _write(cwd, {"impl": "impl.py:gemm",
                 "detail": {"generated_by": "src/bearkernel/engine/loop.py::write_bench_std"},
                 "caliber": {"sha256": "x"}, "code": {"impl_sha256": "y"},
                 "env": {"sclk_mhz": 1200}, "window": {"contention": "clean"},
                 "denominator": {"variant": "lightop"}})
    r = enforce_deliverable_provenance("C", cwd, {"status": "ok"})
    p = r["deliverable_provenance"]
    assert p["engine_generated"] is True
    assert p["five_tuple_complete"] is True
    assert r["status"] == "ok"


def test_handwritten_is_not_engine_generated(cwd):
    _write(cwd, {"impl": "impl.py:gemm", "shapes": [{"uuid": "a", "median_ms": 1.0}]})
    r = enforce_deliverable_provenance("A", cwd, {"status": "ok"})
    p = r["deliverable_provenance"]
    assert p["engine_generated"] is False
    assert p["five_tuple_complete"] is False
    # **不改判**：手写不等于错，只是证据种类不同
    assert r["status"] == "ok"


def test_no_deliverable_records_empty(cwd):
    r = enforce_deliverable_provenance("D", cwd, {"status": "ok"})
    assert r["deliverable_provenance"]["engine_generated"] is False
