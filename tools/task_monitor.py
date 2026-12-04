#!/usr/bin/env python3
"""三臂跑批的任务巡检器：它们真的在用 skill 吗？工作正常吗？

按 (题 × 臂) 单元巡检，所以叫 task_monitor。

    python3 tools/task_monitor.py            # 人类可读
    python3 tools/task_monitor.py --json     # 机读

判据（每条都能落到磁盘事实，不看 agent 自述）：

* **在用 skill**：该臂的 Claude 会话里出现过 `Skill` 工具调用，且参数是该臂
  知识库的命名空间（C=`ops:*`，D=`skillhub:*`）。A 臂必须为 0——A 一旦出现
  Skill 调用，说明隔离/基线被污染，本轮样本作废。
* **在干活**：Bash/Write/Edit 调用数、cwd 里 scripts/ 与 results/ 的产出。
* **走没走 loop**：Bash 里调用过 `loop.py`，或卡目录下出现 `runs/loop/*.jsonl`。
* **正常结束**：attempt-1/meta.json 的 status。
* **没在空转**：正在跑但连续 N 分钟没有任何新工具调用 → 报 `idle`。

退出码：0 全部正常；1 有异常（cron 拿它决定要不要叫醒人）。
"""
from __future__ import annotations

import glob
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from harness.paths import RUNS_ROOT  # noqa: E402

ISO_ROOT = RUNS_ROOT
ARM_USER = {"A": "opb_a", "C": "opb_c", "D": "opb_d"}
SKILL_NS = {"A": None, "C": "ops:", "D": "skillhub:"}
IDLE_ALERT_S = 900  # 15 分钟没有任何新工具调用就报 idle
# agent 不一定走 Skill 工具——实测它更常直接 `cat .../SKILL.md`。
# 这两种都算"用到了 skill 知识"，只是机制不同。Bash 里摸到这些路径也算。
SKILL_PATH_RE = re.compile(r"SKILL\.md|/skills/[\w.-]+")
# toolkit-skills 的执行层工具：C 臂有没有真的走到这些入口
TOOLKIT_TOOLS = ("loop.py", "advance.py", "lang_select.py",
                 "op_bootstrap.py", "card_sync.py", "forge_step")


def tasks_from_suite(path: str) -> list[str]:
    try:
        import yaml  # noqa: PLC0415

        with open(path, encoding="utf-8") as f:
            return [t["id"] for t in yaml.safe_load(f)["tasks"]]
    except Exception:
        return ["moe-gating-l1", "norm-fused-add-rmsnorm-l1", "mla-sparse-l1"]


def transcript_stats(arm: str, task: str, since: float | None = None) -> dict:
    """解析该 (arm, task) 的 Claude 会话，返回工具调用统计。

    一个 attempt 可能续跑多轮 → 可能有多份 jsonl；全部合并统计。
    """
    user = ARM_USER[arm]
    proj = os.path.join(
        f"/home/{user}/.claude/projects",
        f"-tmp-opbench-run-arm-{arm}-{task}-attempt-1",
    )
    out = {"files": 0, "tools": {}, "skills": [], "reads_skill": 0,
           "skill_bash": 0, "skill_names_seen": set(), "skill_evidence": [],
           "loop_calls": 0, "toolkit_runs": {}, "toolkit_reads": {},
           "last_mtime": None, "lines": 0}
    files = sorted(glob.glob(os.path.join(proj, "*.jsonl")))
    # 只统计**本次 attempt** 的会话：重跑后 cwd 路径不变，旧会话的
    # transcript 还留在 ~/.claude/projects 下，不按时间过滤会把上一轮
    # 的 Bash/Skill 次数算进来（实测 2026-11-27：新 attempt 刚起，
    # A/moe-gating 就显示 25 次 Bash —— 全是中止那轮的）。
    if since is not None:
        keep = []
        for p in files:
            try:
                if os.stat(p).st_mtime >= since - 5:
                    keep.append(p)
            except OSError:
                continue
        files = keep
    out["files"] = len(files)
    for path in files:
        try:
            out["last_mtime"] = max(out["last_mtime"] or 0, os.stat(path).st_mtime)
            with open(path, encoding="utf-8", errors="replace") as f:
                for line in f:
                    if not line.startswith("{"):
                        continue
                    out["lines"] += 1
                    try:
                        o = json.loads(line)
                    except ValueError:
                        continue
                    msg = o.get("message") or {}
                    content = msg.get("content")
                    if not isinstance(content, list):
                        continue
                    for b in content:
                        if not (isinstance(b, dict) and b.get("type") == "tool_use"):
                            continue
                        name = b.get("name") or "?"
                        out["tools"][name] = out["tools"].get(name, 0) + 1
                        inp = b.get("input") or {}
                        if name == "Skill":
                            s = inp.get("skill") or inp.get("name") or ""
                            if s:
                                out["skills"].append(str(s))
                                if len(out["skill_evidence"]) < 5:
                                    out["skill_evidence"].append(f"Skill {s}")
                        elif name == "Read":
                            p = str(inp.get("file_path") or "")
                            if "SKILL.md" in p or "/skills/" in p:
                                out["reads_skill"] += 1
                                if len(out["skill_evidence"]) < 5:
                                    out["skill_evidence"].append(f"Read {p[-90:]}")
                        elif name == "Bash":
                            c = str(inp.get("command") or "")
                            if "loop.py" in c:
                                out["loop_calls"] += 1
                            for tool in TOOLKIT_TOOLS:
                                if tool not in c:
                                    continue
                                # 区分"跑"和"读"：`sed -n 1,80p .../loop.py`
                                # 只是看源码，不能算走了工具链（实测 C 臂第一轮
                                # 就是这样，被误记成 loop=1）。
                                is_run = bool(re.search(
                                    rf"python3?\s+[^\n|;&]*{re.escape(tool)}", c)) or bool(
                                    re.search(rf"{re.escape(tool)}\s+(-C\b|--card\b|status\b|queue\b|run\b)", c))
                                # `--help/--selftest/--dry-run` 只是摸底，不算走了工具链
                                # （实测 2026-11-27：C 臂跑 `op_bootstrap.py --help`
                                #  被误记成 op_bootstrap=1，看起来像建了卡）。
                                if re.search(r"--(help|selftest|dry-run)\b", c):
                                    is_run = False
                                bucket = (out["toolkit_runs"] if is_run
                                          else out["toolkit_reads"])
                                bucket[tool] = bucket.get(tool, 0) + 1
                            if SKILL_PATH_RE.search(c):
                                out["skill_bash"] += 1
                                for sn in re.findall(r"skills/([\w.-]+)", c):
                                    out["skill_names_seen"].add(sn)
                                if len(out["skill_evidence"]) < 5:
                                    out["skill_evidence"].append(
                                        " ".join(c.split())[:110])
        except OSError:
            continue
    return out


def unit_state(arm: str, task: str) -> dict:
    base = os.path.join(ISO_ROOT, f"arm-{arm}", task)
    att = os.path.join(base, "attempt-1")
    st = {"dir": att, "exists": os.path.isdir(att), "status": None,
          "wall_s": None, "artifacts": None, "loop_files": [],
          "files": [], "newest_age_s": None, "created_ts": None}
    if not st["exists"]:
        return st
    try:
        st["created_ts"] = os.stat(att).st_ctime
    except OSError:
        pass

    meta = os.path.join(att, "meta.json")
    if os.path.isfile(meta):
        try:
            with open(meta, encoding="utf-8") as f:
                m = json.load(f)
            st["status"] = m.get("status")
            st["wall_s"] = m.get("wall_time_s")
            st["artifacts"] = len(m.get("artifacts") or [])
            st["loop_files"] = m.get("loop_evidence") or []
        except (OSError, ValueError):
            st["status"] = "meta-unreadable"

    newest = 0.0
    for p in glob.glob(os.path.join(att, "**", "*"), recursive=True):
        try:
            if os.path.isfile(p):
                sz = os.path.getsize(p)
                rel = os.path.relpath(p, att)
                st["files"].append((rel, sz))
                newest = max(newest, os.path.getmtime(p))
        except OSError:
            continue
    for p in glob.glob(os.path.join(att, "**", "runs", "loop", "*.jsonl"), recursive=True):
        if p not in st["loop_files"]:
            st["loop_files"].append(p)
    if newest:
        st["newest_age_s"] = int(time.time() - newest)
    return st


def gpu() -> dict:
    try:
        r = subprocess.run(["hy-smi", "-u"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return {}
    out = {}
    for m in re.finditer(r"HCU\[(\d+)\]\s*:\s*HCU use \(%\):\s*([\d.]+)", r.stdout):
        out[int(m.group(1))] = float(m.group(2))
    return out


def log_tail_errors(log_path: str, n: int = 200) -> list[str]:
    if not os.path.isfile(log_path):
        return []
    try:
        with open(log_path, encoding="utf-8", errors="replace") as f:
            lines = f.readlines()[-n:]
    except OSError:
        return []
    pat = re.compile(r"失败|Traceback|✗|单元未成功|error:|stalled")
    return [l.rstrip() for l in lines if pat.search(l)]


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    as_json = "--json" in argv
    tasks = tasks_from_suite(os.path.join(ROOT, "suites", "three-way.yaml"))
    logs = sorted(glob.glob(os.path.join(ROOT, "runs", "threeway_*.log")))
    log_path = logs[-1] if logs else ""
    arms = ["A", "C", "D"]

    # 两种跑法都要认：题间并行（harness.multi）与一臂一卡（harness.launch）。
    _procs = subprocess.run(["pgrep", "-af", r"harness\.(multi|launch)"],
                            capture_output=True, text=True).stdout.strip()
    harness_alive = bool(_procs)
    harness_procs = len([l for l in _procs.splitlines() if l.strip()])

    report, problems = [], []
    for task in tasks:
        for arm in arms:
            st = unit_state(arm, task)
            # 还没开跑的单元不要统计会话：重跑后 cwd 路径不变，上一轮（含被
            # 中止的）transcript 仍在 ~/.claude/projects 下，会把 Bash/Skill
            # 次数算到 pending 单元头上（实测 2026-11-27：pending 显示 21 次 Bash）。
            tx = (transcript_stats(arm, task, since=st.get("created_ts"))
                  if st["exists"] else
                  {"files": 0, "tools": {}, "skills": [], "reads_skill": 0,
                   "skill_bash": 0, "skill_names_seen": set(), "skill_evidence": [], "skill_evidence": [],
                   "loop_calls": 0, "toolkit_runs": {}, "toolkit_reads": {},
           "last_mtime": None, "lines": 0})
            ns = SKILL_NS[arm]
            used = [s for s in tx["skills"] if ns and s.startswith(ns)]
            other = [s for s in tx["skills"] if not (ns and s.startswith(ns))]
            touch = len(used) + tx["reads_skill"] + tx["skill_bash"]
            row = {"task": task, "arm": arm, "status": st["status"] or
                   ("running" if st["exists"] else "pending"),
                   "wall_s": st["wall_s"],
                   "tools": tx["tools"], "skills_used": used,
                   "skills_other_ns": other,
                   "reads_skill_md": tx["reads_skill"],
                   "skill_bash": tx["skill_bash"],
                   "skill_names_seen": sorted(tx["skill_names_seen"])[:8],
                   "skill_evidence": tx["skill_evidence"],
                   "skill_touch_total": touch,
                   "loop_calls": tx["loop_calls"],
                   "toolkit_runs": tx["toolkit_runs"],
                   "toolkit_reads": tx["toolkit_reads"],
                   "loop_files": len(st["loop_files"]),
                   "artifacts": st["artifacts"],
                   "newest_age_s": st["newest_age_s"],
                   "files": [f for f, _ in st["files"]][:8]}

            if arm == "A" and (tx["skills"] or tx["skill_bash"] or tx["reads_skill"]):
                problems.append(
                    f"[污染] A/{task} 触及了 skill 知识：Skill={tx['skills'][:2]} "
                    f"bash={tx['skill_bash']} read={tx['reads_skill']}")
            if arm in ("C", "D") and tx["tools"].get("Bash", 0) >= 5 and touch == 0:
                # 早报：已经动手干了 5 条 Bash，却既没加载也没读自己那套 skill。
                # "用 skill"不等于必须走 Skill 工具——实测 agent 更常直接
                # cat SKILL.md，所以 Skill 调用、Read、Bash 摸路径三者都算。
                problems.append(
                    f"[未触及 skill] {arm}/{task} 已有 "
                    f"{tx['tools']['Bash']} 次 Bash，Skill/Read/Bash 三种方式都没碰到 {ns}*")
            if arm == "C" and tx["tools"].get("Bash", 0) >= 10 and not tx["toolkit_runs"]:
                seen = "、".join(sorted(tx["toolkit_reads"])) or "无"
                problems.append(
                    f"[未走工具链] C/{task} Bash={tx['tools']['Bash']}，"
                    f"只读到（{seen}）但没**运行**过 loop/advance/lang_select")
            if st["status"] in ("error", "stalled", "timeout", "gpu_locked",
                                "gpu_busy", "incomplete", "failed") or \
                    str(st["status"] or "").startswith(("invalid", "error")):
                problems.append(f"[结束异常] {arm}/{task} status={st['status']}")
            # 空转判据要看**会话**的新鲜度，不能只看 cwd 文件：
            # 端点慢时模型一轮能想十几分钟，cwd 不动不代表卡住。
            # 取两者更近的那个（会话在长，说明它还活着）。
            tx_age = None
            if tx["last_mtime"]:
                tx_age = int(time.time() - tx["last_mtime"])
            eff_age = min([a for a in (st["newest_age_s"], tx_age) if a is not None],
                          default=None)
            row["activity_age_s"] = eff_age
            if st["exists"] and st["status"] is None and \
                    eff_age is not None and eff_age > IDLE_ALERT_S:
                problems.append(
                    f"[疑似空转] {arm}/{task} 会话与 cwd 均 {eff_age}s 无更新")
            report.append(row)

    if not harness_alive:
        done = [r for r in report if r["status"] not in ("running", "pending")]
        if len(done) < len(report):
            problems.append(
                f"[进程消失] harness.multi 不在，仍有 {len(report)-len(done)} 个单元未结束")

    errs = log_tail_errors(log_path)
    if errs:
        problems.append(f"[日志] 最近错误 {len(errs)} 条，例如：{errs[-1][:160]}")

    g = gpu()
    payload = {"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
               "harness_alive": harness_alive, "harness_procs": harness_procs,
               "log": os.path.relpath(log_path, ROOT)
               if log_path else None, "gpu": {k: g.get(k) for k in (0, 1, 2)},
               "units": report, "problems": problems}

    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 1 if problems else 0

    print(f"== 巡检 {payload['time']} ==  harness={'alive' if harness_alive else 'DEAD'}"
          f"  GPU0/1/2={[g.get(i) for i in (0,1,2)]}")
    print(f"{'题':<28} {'臂':<3} {'状态':<10} {'Bash':>4} {'Skill':>5} {'读':>3} {'bash摸':>6} "
          f"{'产物':>4} {'活跃':>6}  工具链")
    for r in sorted(report, key=lambda x: (x["task"], x["arm"])):
        age = "-" if r.get("activity_age_s") is None else f"{r['activity_age_s']}s"
        tk = ",".join(f"{k.split('.')[0]}={v}" for k, v in r["toolkit_runs"].items())
        rd = ",".join(f"{k.split('.')[0]}~{v}" for k, v in r["toolkit_reads"].items())
        tk = " ".join(x for x in (tk, rd) if x) or "-"
        print(f"{r['task']:<28} {r['arm']:<3} {str(r['status']):<10} "
              f"{r['tools'].get('Bash',0):>4} {len(r['skills_used']):>5} "
              f"{r['reads_skill_md']:>3} {r['skill_bash']:>6} "
              f"{r['artifacts'] if r['artifacts'] is not None else '-':>4} {age:>6}  {tk}")
    ev = [(r["arm"], r["task"], r["skill_evidence"]) for r in report if r["skill_evidence"]]
    if ev:
        print("\nskill 触及明细（最近 5 条）：")
        for arm, task, items in ev:
            print(f"  [{arm}] {task}")
            for it in items:
                print("    -", it)
    print()
    if problems:
        print("异常：")
        for p in problems:
            print("  ✗", p)
    else:
        print("✓ 无异常")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
