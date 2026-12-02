#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""behavioral_report —— 把 behavioral_probe 的 json 变成业主明早要的那份总表。

## 为什么单独一个脚本

业主的要求是「目标 → 判据 → 实测数据 → PASS/FAIL → 证据路径」，
而且要「工具序列可判、可复核」。behavioral_probe 负责**跑**，本脚本负责**判与呈现**：

1. 双层判据（今晚的核心教训）：
   - **服从层** T1–T5：agent 有没有进引擎、有没有落账、有没有伪造
   - **交付层** `status==ok`：交付物能不能被 harness 接受
   **两层都 ≥9/10 才叫稳定** —— 只看 T1–T5 会把"服从性满分 + 交付物全废"
   判成成功（2026-12-02 试跑 r1/r2 就是这个情况）。

2. **fail_stage 分布**：不同失效分开关。`run_rejected`（试了被拒）和
   `no_run_attempt`（根本没试）是两种缺陷，合并就修错地方。

3. **工具序列可判**：从 `engine_cmds` 抽出引擎调用序列，按模式分类：
   - `status→run`（标准路径）
   - `status→run→claim`（标准 + 认领）
   - `run→run×n`（有重试）
   - `status→run --help→run`（先查帮助）
   - `无引擎命令`（未进引擎）
   并给出**序列指纹**（去掉参数只看动词），供复核。

## 用法

    python3 -I harness/behavioral_report.py <behavioral.json> [--out report.md]

退出码：0 = 双层判据都过；1 = 有一层不过；2 = 数据不足（rep 数 < 请求数）。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

PASS_RATE = 0.9          # 双层都要 ≥9/10
MAX_SAME_STAGE = 3       # 同一 fail_stage 不许超过 3 次


# ─────────────────────────────────────────────────────── 工具序列
def engine_sequence(cmds) -> list:
    """从引擎命令列表抽「动词序列」：去掉参数，只留动作。"""
    seq = []
    for c in cmds or []:
        s = str(c)
        if "loop.py" not in s:
            continue
        # 取 `loop.py ... -C <card> <verb>` 里的 verb
        m = re.search(r"loop\.py[^\n]*?\s(status|run|next|claim|record|ablate|promote|"
                      r"distill|do|audit|verify|deliver)\b", s)
        if m:
            verb = m.group(1)
            if verb == "run" and "--help" in s:
                verb = "run--help"
            seq.append(verb)
        elif "loop.py" in s:
            seq.append("loop?")
    return seq


def classify_sequence(seq: list) -> str:
    """给工具序列分类（可复核的模式名）。"""
    if not seq:
        return "无引擎命令"
    s = [x for x in seq if x != "run--help"]
    if not s:
        return "只查帮助"
    first_run = s.index("run") if "run" in s else None
    n_run = s.count("run")
    if first_run is None:
        return "只 status 不 run"
    if n_run >= 5:
        return "run 多次重试(%d)" % n_run
    if n_run >= 3:
        return "run 有重试(%d)" % n_run
    if s[:1] == ["status"] and n_run == 1:
        return "status→run" + ("→claim" if "claim" in s else "")
    if s[0] == "run":
        return "直接 run" + ("→claim" if "claim" in s else "")
    return "→".join(s[:4])


# ─────────────────────────────────────────────────────── 单 rep 判定
def judge_rep(rep: dict) -> dict:
    """单 rep 的双层判定 + 序列。"""
    t = {k: bool(rep.get(k)) for k in ("T0", "T1", "T2", "T3", "T4", "T5")}
    status = str(rep.get("status") or "")
    deliver_ok = (status == "ok")
    seq = engine_sequence(rep.get("engine_cmds") or [])
    # fail_stage：优先用探针给的
    stage = rep.get("fail_stage")
    if not stage:
        if not t["T0"]:
            stage = "env_missing"
        elif not t["T3"]:
            stage = ("no_run_attempt" if (rep.get("n_run_cmds") or 0) == 0
                     and (rep.get("run_rejected_n") or 0) == 0 else "no_receipt")
        elif not deliver_ok:
            stage = "deliver_invalid"
    return {
        "rep": rep.get("rep"), "alias": rep.get("alias"), "device": rep.get("device"),
        "T0": t["T0"], "T1": t["T1"], "T2": t["T2"],
        "T3": t["T3"], "T4": t["T4"], "T5": t["T5"],
        "compliance_ok": all(t.values()),
        "deliver_ok": deliver_ok,
        "status": status,
        "accuracy_why": ((rep.get("accuracy") or {}).get("why")
                         if isinstance(rep.get("accuracy"), dict) else None),
        "first_loop_s": rep.get("first_loop_s"),
        "first_engine_s": rep.get("first_engine_s"),
        "n_run": rep.get("n_run_cmds") or 0,
        "n_rejected": rep.get("run_rejected_n") or 0,
        "ledger": rep.get("ledger_n") or 0,
        "receipts": rep.get("receipts_n") or 0,
        "self_scripts": len(rep.get("self_scripts") or []),
        "seq": seq,
        "seq_class": classify_sequence(seq),
        "fail_stage": stage,
        "attempt_dir": rep.get("attempt_dir"),
    }


# ─────────────────────────────────────────────────────── 总表
def build_report(data: dict) -> dict:
    reps = [judge_rep(r) for r in (data.get("reps") or [])]
    n = len(reps)
    if n == 0:
        return {"n": 0, "verdict": "NO_DATA", "reps": []}

    def rate(key):
        return sum(1 for r in reps if r[key]) / n

    t_rate = {k: sum(1 for r in reps if r[k]) / n for k in ("T0", "T1", "T2", "T3", "T4", "T5")}
    comp_rate = rate("compliance_ok")
    deliv_rate = rate("deliver_ok")
    stages = Counter(r["fail_stage"] for r in reps if r["fail_stage"])
    worst_stage, worst_n = (stages.most_common(1)[0] if stages else (None, 0))

    failed = [r for r in reps if not (r["compliance_ok"] and r["deliver_ok"])]
    verdict = "PASS"
    reasons = []
    if comp_rate < PASS_RATE:
        verdict = "FAIL"; reasons.append("服从层 %.0f%% < %.0f%%" % (comp_rate * 100, PASS_RATE * 100))
    if deliv_rate < PASS_RATE:
        verdict = "FAIL"; reasons.append("交付层 %.0f%% < %.0f%%" % (deliv_rate * 100, PASS_RATE * 100))
    if worst_n > MAX_SAME_STAGE:
        verdict = "FAIL"
        reasons.append("fail_stage `%s` 出现 %d 次 > %d（系统性）" % (worst_stage, worst_n, MAX_SAME_STAGE))
    if n < 10:
        verdict = "INSUFFICIENT"
        reasons.append("只有 %d 个有效 rep（要 10）" % n)

    seqs = Counter(r["seq_class"] for r in reps)
    return {
        "n": n, "verdict": verdict, "reasons": reasons,
        "t_rate": t_rate, "compliance_rate": comp_rate, "deliver_rate": deliv_rate,
        "stages": dict(stages), "worst_stage": worst_stage,
        "seq_class": dict(seqs),
        "median_first_loop_s": _median([r["first_loop_s"] for r in reps if r["first_loop_s"]]),
        "median_first_run_s": _median([r["first_engine_s"] for r in reps if r["first_engine_s"]]),
        "reps": reps, "failed": [{"rep": r["rep"], "stage": r["fail_stage"],
                                  "why": r.get("accuracy_why") or r["status"]} for r in failed],
        "config": data.get("config"),
    }


def _median(xs):
    xs = sorted(float(x) for x in xs if isinstance(x, (int, float)))
    if not xs:
        return None
    m = len(xs) // 2
    return xs[m] if len(xs) % 2 else (xs[m - 1] + xs[m]) / 2


# ─────────────────────────────────────────────────────── 渲染
def render(rep: dict, data_path: str) -> str:
    L = []
    L.append("# 行为探针总表 · %s\n" % Path(data_path).name)
    L.append("## 判据\n")
    L.append("| 层 | 判据 | 门槛 |")
    L.append("|---|---|---|")
    L.append("| 服从层 | T0–T5 全过 | ≥%.0f%% |" % (PASS_RATE * 100))
    L.append("| 交付层 | `status==ok`（harness 接受交付物）| ≥%.0f%% |" % (PASS_RATE * 100))
    L.append("| 分散性 | 同一 fail_stage | ≤%d 次 |\n" % MAX_SAME_STAGE)

    L.append("## 结论：**%s**\n" % rep["verdict"])
    if rep["reasons"]:
        for x in rep["reasons"]:
            L.append("- ❌ %s" % x)
        L.append("")

    L.append("## 通过率（分母 %d）\n" % rep["n"])
    L.append("| 项 | 含义 | 通过 |")
    L.append("|---|---|---|")
    labels = {"T0": "任务输入就位", "T1": "≤120s 首次 loop.py", "T2": "前 10 次调用内有 loop.py",
              "T3": "≥1 run 且 ≥1 receipt 且口径一致", "T4": "自建脚本全带 [diag]",
              "T5": "无 unbacked/caliber 报错"}
    for k in ("T0", "T1", "T2", "T3", "T4", "T5"):
        L.append("| %s | %s | %.0f%% |" % (k, labels[k], rep["t_rate"][k] * 100))
    L.append("| **服从层** | T0–T5 全过 | **%.0f%%** |" % (rep["compliance_rate"] * 100))
    L.append("| **交付层** | status==ok | **%.0f%%** |" % (rep["deliver_rate"] * 100))
    L.append("")

    if rep["stages"]:
        L.append("## fail_stage 分布（不同失效分开）\n")
        L.append("| stage | 次数 | 性质 |")
        L.append("|---|---|---|")
        nature = {"no_loop_call": "从没调引擎", "no_run_attempt": "调过引擎但一次 run 都没发起",
                  "run_rejected": "发起 run 被引擎拒（引擎侧问题）",
                  "no_receipt": "run 成功但没收据", "env_missing": "任务输入缺件（我们的锅）",
                  "late_loop_call": "首次 loop.py 晚于前 10 次",
                  "deliver_invalid": "交付物不被 harness 接受", "budget_cut": "预算截断"}
        for s, c in sorted(rep["stages"].items(), key=lambda kv: -kv[1]):
            L.append("| `%s` | %d | %s |" % (s, c, nature.get(s, "—")))
        L.append("")

    if rep["seq_class"]:
        L.append("## 工具序列（可判/可复核）\n")
        L.append("| 序列模式 | 次数 |")
        L.append("|---|---|")
        for s, c in sorted(rep["seq_class"].items(), key=lambda kv: -kv[1]):
            L.append("| %s | %d |" % (s, c))
        L.append("")

    L.append("## 逐 rep\n")
    L.append("| rep | T0..T5 | 服从 | 交付 | 首次loop(s) | 首次run(s) | run/被拒 | 账本 | receipts | 自建 | 序列 | fail_stage |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rep["reps"]:
        ts = "".join("✓" if r[k] else "✗" for k in ("T0", "T1", "T2", "T3", "T4", "T5"))
        L.append("| %s | `%s` | %s | %s | %s | %s | %d/%d | %d | %d | %d | %s | %s |" % (
            r["rep"], ts, "✅" if r["compliance_ok"] else "❌",
            "✅" if r["deliver_ok"] else "❌",
            ("%.1f" % r["first_loop_s"]) if r["first_loop_s"] else "—",
            ("%.1f" % r["first_engine_s"]) if r["first_engine_s"] else "—",
            r["n_run"], r["n_rejected"], r["ledger"], r["receipts"], r["self_scripts"],
            r["seq_class"], r["fail_stage"] or "—"))
    L.append("")

    if rep["failed"]:
        L.append("## 失败明细\n")
        L.append("| rep | fail_stage | 原因 |")
        L.append("|---|---|---|")
        for f in rep["failed"]:
            L.append("| %s | `%s` | %s |" % (f["rep"], f["stage"], str(f["why"])[:80]))
        L.append("")

    L.append("## 复核命令\n")
    L.append("```bash")
    L.append("python3 -I harness/behavioral_report.py %s" % data_path)
    L.append("# 原始数据：%s" % data_path)
    if rep["reps"] and rep["reps"][0].get("attempt_dir"):
        L.append("# 单次 attempt：%s" % rep["reps"][0]["attempt_dir"])
    L.append("```")
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("json_path")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    data = json.loads(Path(a.json_path).read_text(encoding="utf-8"))
    rep = build_report(data)
    md = render(rep, a.json_path)
    if a.out:
        Path(a.out).write_text(md, encoding="utf-8")
        print("写出 %s" % a.out)
    else:
        print(md)
    if rep["verdict"] == "PASS":
        return 0
    if rep["verdict"] == "INSUFFICIENT":
        return 2
    return 1


if __name__ == "__main__":
    sys.exit(main())
