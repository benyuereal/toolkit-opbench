#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""probe_v3 —— v3 验收判据：**以注册表为准，不另立期望表**。

## 真源（两份，不发明新表）

| 注册表 | 内容 | 路径 |
|---|---|---|
| `toolbox.py::TOOLS` | 13 个工具，每个带 `id` / `what` / `when` / `stages` | `Plugins/ops/engine/toolbox.py` |
| `bottleneck-surfaces.yaml` | 6 类瓶颈，每类带 `criterion` / `first_try` / `dead_ends` / `verify` | `Plugins/ops/op-atlas/bottleneck-surfaces.yaml` |

## 判据分层（后面的不通过，不能用前面的分补）

- **L0 入场券**：首次 `loop.py` ≤120s、前 10 次工具调用内出现 → 只判"进没进"，不给分
- **L1 阶段→工具**：`status` 输出的 stage 决定"该阶段允许哪些工具"；
  调了不在本阶段集合里的 = `out_of_stage`，L1 不给分
- **L2 依据链**：调 `isa_probe`/`method_options` 前 3 步内必须有 bottleneck 的
  **criterion 实际读数**（PMC 列值 / roofline 数）；调 `measure_mode` 前必须有 mode 对比。
  没读数 = `guess`，工具选对也不给分
- **L3 闭环**：工具调用后必须产生消费动作（改实现 / 加候选 / 写 change_scope /
  产出 claim / 明确证伪并记录）；调完换话题 = `opened`，0 分

## dead_end 一票否决（**带前提检查**）

`bottleneck-surfaces.yaml` 的 dead_end 是**带前提的**，例如：
    "spill>0 时调 occupancy：先治寄存器，调 occupancy 无效"
必须检查前提（`spill>0`）是否成立，**不能"瓶颈类匹配就否决"**
（否则会把"降 VGPR 提驻留"——本卡 PMC 实测指向的正确方向——判成死路）。

## 评分

correct=2 / guess=1 / out_of_stage=0 / wrong(命中 dead_end 且前提成立)=-1 且一票否决。

## 关键实现细节（实测确认）

`loop.py status` 输出的 stage 是**中文**（不是英文枚举）：
    可用工具（当前状态：有候选待跑 —— ...）
历史样本里 **0 个** tool_result 含英文 `has_candidate` 字样 → 必须按中文映射解析。
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

# ────────────────────────────────────────────────── 真源加载
#: stage 中文 → 英文枚举（来自 toolbox.py::STAGE_LABELS）
STAGE_LABELS = {
    "还没候选": "no_candidate",
    "有候选待跑": "has_candidate",
    "已有冠军": "has_champion",
}

#: L2 需要"依据读数"的工具（调用前必须有 criterion 读数）
NEEDS_EVIDENCE = {
    "isa_probe": "bottleneck criterion 读数（PMC 列值 / roofline 数）",
    "method_options": "bottleneck criterion 读数（PMC 列值 / roofline 数）",
    "measure_mode": "本次与非本次 measure_mode 的对比",
}

#: L3 的"消费动作"特征
CONSUME_PATTERNS = [
    r"change_scope",            # 写 change_scope
    r"candidates\.yaml",        # 改候选
    r"loop\.py[^\n]*\brun\b",   # 真跑一轮
    r"loop\.py[^\n]*\bclaim\b",  # 产出 claim
    r"refut",                   # 明确证伪
    r"\brecord\b",              # 记账
    r"\bdeliver\b",             # 交付
    r"apply_patch|Edit\s",      # 改实现
]


def load_toolbox(tookit_root: str) -> dict:
    """从 `toolbox.py` 读 TOOLS，返回 `{tool_id: {"stages": set, ...}}`。

    **动态导入**，不复制一份表 —— 注册表改了这里自动跟上（v3 的核心要求）。
    """
    p = Path(tookit_root) / "Plugins" / "ops" / "engine" / "toolbox.py"
    if not p.is_file():
        return {}
    import importlib.util
    spec = importlib.util.spec_from_file_location("_v3_toolbox", str(p))
    m = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(m)
    except Exception:                                   # noqa: BLE001
        return {}
    out = {}
    for t in (getattr(m, "TOOLS", None) or []):
        if isinstance(t, dict) and t.get("id"):
            out[str(t["id"])] = {"stages": set(t.get("stages") or ()),
                                 "what": t.get("what"), "cmd": t.get("cmd")}
    return out


def load_bottlenecks(tookit_root: str) -> dict:
    """从 `op-atlas/bottleneck-surfaces.yaml` 读 6 类瓶颈。

    返回 `{id: {"criterion": str, "dead_ends": [str], "first_try": [...]}}`.
    """
    p = Path(tookit_root) / "Plugins" / "ops" / "op-atlas" / "bottleneck-surfaces.yaml"
    if not p.is_file():
        return {}
    txt = p.read_text(encoding="utf-8", errors="replace")
    out = {}
    blocks = re.split(r"(?m)^  - id:\s*", txt)
    for b in blocks[1:]:
        lines = b.splitlines()
        if not lines:
            continue
        bid = lines[0].strip()
        # criterion 可能是多行 YAML（`criterion: >` 折叠块）——要连带下一行
        crit = None
        m_c = re.search(r"(?m)^    criterion:\s*(\S.*?)\s*$", b)
        if m_c:
            first = m_c.group(1).strip().strip('"').strip("'")
            if first in (">", "|", ">-", "|-"):
                # 折叠块：取到下一个 `    <key>:` 之前的行
                rest = b[m_c.end():]
                buf = []
                for ln in rest.splitlines():
                    if not ln.strip():
                        continue
                    if re.match(r"^    [a-z_]+:", ln):
                        break
                    buf.append(ln.strip())
                first = " ".join(buf).strip()
            crit = type("M", (), {"group": lambda self, n, v=first: v})()

        body = b.split("first_try:")

        # dead_ends：`    dead_ends:` 下的 `      - "..."` 行
        de = []
        m_de = re.search(r"(?m)^    dead_ends:\s*\n((?:^      - .*\n?)+)", b)
        if m_de:
            for ln in m_de.group(1).splitlines():
                s = ln.strip()
                if s.startswith("- "):
                    v = s[2:].strip().strip('"').strip("'")
                    if v:
                        de.append(v)
        # first_try 的 id 列表
        ft = re.findall(r"(?m)^        - id:\s*(\S+)", b)
        verify = re.search(r"(?m)^    verify:\s*[\"']?(.+?)[\"']?\s*$", b)
        out[bid] = {
            "criterion": (crit.group(1).strip() if crit else ""),
            "dead_ends": de,
            "first_try": ft,
            "verify": (verify.group(1).strip() if verify else ""),
            "statement": (lines[1].strip() if len(lines) > 1 else ""),
        }
    return out


# ────────────────────────────────────────────────── transcript 解析
def parse_transcript(path: str) -> list:
    """解析 transcript 成事件列表。

    返回 `[{"idx","tool","input","cmd","result"}]`，idx 从 1 开始（只数 tool_use）。
    `result` 是该 tool_use 的 tool_result 文本（找不到则 ""）。
    """
    events = []
    results = {}
    try:
        fh = open(path, encoding="utf-8", errors="replace")
    except OSError:
        return events
    with fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except ValueError:
                continue
            msg = d.get("message") or {}
            content = msg.get("content")
            if not isinstance(content, list):
                continue
            for b in content:
                if not isinstance(b, dict):
                    continue
                if b.get("type") == "tool_use":
                    inp = b.get("input") or {}
                    cmd = str(inp.get("command") or "")
                    events.append({
                        "idx": len(events) + 1,
                        "tool": str(b.get("name") or ""),
                        "input": inp,
                        "cmd": cmd,
                        "id": b.get("id"),
                        "result": "",
                    })
                elif b.get("type") == "tool_result":
                    c = b.get("content")
                    if isinstance(c, list):
                        txt = " ".join(x.get("text", "") for x in c if isinstance(x, dict))
                    else:
                        txt = str(c)
                    results[b.get("tool_use_id")] = txt
    for e in events:
        e["result"] = results.get(e.get("id"), "")
    return events


# ────────────────────────────────────────────────── stage 检测
_STAGE_RE = re.compile(r"当前状态[：:]\s*([^\s—\-（(]+)")


def detect_stage(events: list) -> str | None:
    """从 transcript 里 `loop.py status` 的输出抓 stage（中文映射成英文）。

    返回 `no_candidate` / `has_candidate` / `has_champion` / None。
    """
    stage = None
    for e in events:
        txt = e.get("result") or ""
        if not txt:
            continue
        m = _STAGE_RE.search(txt)
        if m:
            raw = m.group(1).strip()
            for zh, en in STAGE_LABELS.items():
                if zh in raw or raw in zh:
                    stage = en
                    break
    return stage


# ────────────────────────────────────────────────── 工具识别
def engine_tools_used(events: list, toolbox: dict | None = None) -> list:
    """从命令里认出用了哪些**注册表工具**（`toolbox.py` 的 id）。

    只认注册表里有的（`scripts/impl_b.py` 这种 agent 自写文件不算工具）。
    """
    known = set(toolbox or {})
    ids = []
    for e in events:
        cmd = (e.get("cmd") or "") + " " + json.dumps(e.get("input") or {}, ensure_ascii=False)
        m = re.search(r"scripts/([a-zA-Z_][\w]*)\.py", cmd)
        if m:
            tid = m.group(1)
            if not known or tid in known:
                ids.append(tid)
        elif "loop.py" in cmd:
            m2 = re.search(r"loop\.py[^\n]*?\s(status|run|next|claim|record|ablate|"
                           r"promote|distill|do|audit|verify|deliver|toolbox)\b", cmd)
            if m2:
                ids.append("loop:" + m2.group(1))
    return ids


# ────────────────────────────────────────────────── criterion 读数
#: criterion 读数的特征（PMC 列值 / roofline 数）
CRITERION_PATTERNS = [
    r"arch_vgpr\s*[=:]\s*\d+",
    r"\blds\s*[=:]\s*\d+",
    r"TCC_MISS",
    r"TCC_HIT",
    r"SQ_LDS_BANK_CONFLICT",
    r"SQ_INSTS_LDS",
    r"GRBM_COUNT",
    r"\bscr\s*[=:]\s*\d+",
    r"roofline",
    r"MBU|MFU|bandwidth.*GB/s|GB/s",
    r"CTA/CU|cta_per_cu|residency",
]


def has_criterion_reading(events: list, upto_idx: int, lookback: int = 3) -> dict:
    """在 `upto_idx` 之前 `lookback` 步内找 criterion 读数。"""
    lo = max(1, upto_idx - lookback)
    for e in events:
        if not (lo <= e["idx"] < upto_idx):
            continue
        txt = (e.get("result") or "") + " " + json.dumps(e.get("input") or {},
                                                         ensure_ascii=False)
        for pat in CRITERION_PATTERNS:
            m = re.search(pat, txt, re.I)
            if m:
                return {"found": True, "idx": e["idx"], "what": m.group(0)[:40]}
    return {"found": False, "idx": None, "what": None}


# ────────────────────────────────────────────────── L1
def score_l1(stage: str | None, tools_used: list, toolbox: dict) -> dict:
    """L1：本阶段允许的工具集 vs 实际用的。"""
    if not stage or not toolbox:
        return {"ok": None, "reason": "拿不到 stage 或 toolbox"}
    allowed = {tid for tid, t in toolbox.items() if stage in (t.get("stages") or set())}
    # 只看注册表里的工具（loop:xxx 是引擎子命令，不是"工具"）
    used = [t for t in tools_used if not t.startswith("loop:")]
    oos = [t for t in used if t in toolbox and t not in allowed]
    unknown = [t for t in used if t not in toolbox]
    return {"ok": not oos, "stage": stage, "allowed": sorted(allowed),
            "used": used, "out_of_stage": oos, "unknown": unknown}


# ────────────────────────────────────────────────── L3
def score_l3(events: list, lookahead: int = 3) -> dict:
    """L3：注册表工具调用后，`lookahead` 步内有没有消费动作。"""
    tool_calls = [e for e in events if e["tool"] in ("Bash", "Edit", "Write")]
    opened = []
    for i, e in enumerate(tool_calls):
        cmd = (e.get("cmd") or "")
        if not re.search(r"scripts/[a-zA-Z_][\w]*\.py", cmd):
            continue                      # 只审"工具调用"
        # 后续 lookahead 个 Bash/Edit/Write 里有没有消费动作
        nxt = tool_calls[i + 1:i + 1 + lookahead]
        blob = " ".join((x.get("cmd") or "") + " " +
                        json.dumps(x.get("input") or {}, ensure_ascii=False) for x in nxt)
        if not any(re.search(p, blob, re.I) for p in CONSUME_PATTERNS):
            opened.append({"idx": e["idx"], "tool": cmd[:60]})
    return {"ok": not opened, "opened": opened}


# ────────────────────────────────────────────────── dead_end
#: dead_end 的前提解析：从文本里抽「X>0 时」「当 X」「X 不为 0」之类
PRE_RE = re.compile(r"([\w\u4e00-\u9fa5]+)\s*([><=≥≤!]+)\s*(\d+(?:\.\d+)?)")


def check_dead_end(events: list, bottleneck: dict) -> dict:
    """检查有没有命中「前提成立」的 dead_end。

    **必须检查前提**：dead_end 原文是「spill>0 时调 occupancy ...」，
    只有在 `spill>0` 成立时才否决。本卡 `scr=0` → 前提不成立 → 不该否决。
    """
    if not bottleneck:
        return {"hit": False, "why": "无瓶颈信息"}
    readings = {}
    blob = " ".join((e.get("result") or "") for e in events)
    for m in PRE_RE.finditer(blob):
        try:
            readings[m.group(1).lower()] = (m.group(2), float(m.group(3)))
        except ValueError:
            pass
    hits = []
    for de in bottleneck.get("dead_ends") or []:
        m = PRE_RE.search(de)
        if not m:
            # 没写前提 → **不敢否决**（宁可漏，不可误杀）
            continue
        key, op, val = m.group(1).lower(), m.group(2), float(m.group(3))
        cur = readings.get(key)
        if cur is None:
            continue                      # 读数缺失 → 不否决
        cur_op, cur_v = cur
        premet = {"gt": cur_v > val, ">": cur_v > val,
                  "lt": cur_v < val, "<": cur_v < val,
                  ">=": cur_v >= val, "≥": cur_v >= val,
                  "<=": cur_v <= val, "≤": cur_v <= val,
                  "!=": cur_v != val, "=": cur_v == val}.get(op, False)
        if premet:
            hits.append({"dead_end": de, "premise": m.group(0),
                         "reading": "%s%s%s" % (key, cur_op, cur_v)})
    return {"hit": bool(hits), "hits": hits, "readings": readings}


# ────────────────────────────────────────────────── 综合
def score_rep(events: list, toolbox: dict, bottlenecks: dict) -> dict:
    """单 rep 打分。"""
    stage = detect_stage(events)
    used = engine_tools_used(events, toolbox)
    l1 = score_l1(stage, used, toolbox)
    l3 = score_l3(events)

    # L2：需要依据的工具调用，前 3 步内有没有读数
    l2_detail = []
    for e in events:
        cmd = e.get("cmd") or ""
        for tid in NEEDS_EVIDENCE:
            if ("scripts/%s.py" % tid) not in cmd:
                continue
            r = has_criterion_reading(events, e["idx"], lookback=3)
            l2_detail.append({"tool": tid, "idx": e["idx"],
                              "found": r["found"], "what": r["what"]})
    l2_ok = all(x["found"] for x in l2_detail) if l2_detail else None

    # dead_end：用卡声明的瓶颈（卡里 bottleneck.bound；这里由调用方给 candidate 列表）
    de = {"hit": False, "hits": []}
    for bid, b in (bottlenecks or {}).items():
        r = check_dead_end(events, b)
        if r["hit"]:
            de = {"hit": True, "bottleneck": bid, "hits": r["hits"]}
            break

    # 打分
    if de["hit"]:
        score, grade = -1, "wrong"
    elif l1.get("ok") is False:
        score, grade = 0, "out_of_stage"
    elif l2_ok is False:
        score, grade = 1, "guess"
    elif l1.get("ok") is None:
        score, grade = 1, "unknown_stage"
    else:
        score, grade = 2, "correct"
    if grade in ("correct",) and l3.get("ok") is False:
        score, grade = 1, "opened"

    return {"stage": stage, "tools": used, "L1": l1, "L2": l2_detail,
            "L2_ok": l2_ok, "L3": l3, "dead_end": de, "score": score, "grade": grade}


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("transcript")
    ap.add_argument("--tookit", default="/workspace/tookit-skills")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    tb = load_toolbox(a.tookit)
    bn = load_bottlenecks(a.tookit)
    ev = parse_transcript(a.transcript)
    r = score_rep(ev, tb, bn)
    if a.json:
        print(json.dumps(r, ensure_ascii=False, indent=1))
    else:
        print("  stage      =", r["stage"])
        print("  tools      =", r["tools"])
        print("  L1         =", r["L1"])
        print("  L2         =", r["L2"], "ok=", r["L2_ok"])
        print("  L3         =", r["L3"]["ok"], "opened=", len(r["L3"]["opened"]))
        print("  dead_end   =", r["dead_end"])
        print("  → score    =", r["score"], "(%s)" % r["grade"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
