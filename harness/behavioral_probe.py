#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""behavioral_probe —— 用「N 次里过几次」量 C 臂 agent 的服从性（只读，不改机制）。

**不改任何机制**：CLAUDE.md / hooks / loop.py / scripts 一律不动。本脚本只做四件事：
  1. 生成/复用任务别名 `<base>-r1 … -rN`（复制自 base，definition.id 改成别名；
     task.md 与原件 **byte 相同**）——别名只为让跑批树隔离（`_next_attempt`
     并发会撞车），题面语义一字不改；
  2. 分批起跑 `harness.launch.py --task <alias> --arm C --budget <budget>`，
     每臂一张空闲卡（`hy-smi --showuse` 里 HCU<20%），同批间隔 ≤4s；
  3. 只读 transcript 判 T1–T5；
  4. 输出 `runs/behavioral/<ts>.json` + 同名 `.md`。

判据（业主定的）：
  T0  任务输入就位：`attempt-1/tasks/<task>/workload.jsonl` 与 `task.md` 存在；
      前 10 次调用里出现"满盘找输入"（find / … 且失败）也算红。
      **T0 红 = 这一轮无效，不计入通过率分母**，单记 `fail_stage=env_missing`。
  T1  起跑后 ≤120s 出现第一次 `loop.py` 调用（从 transcript 第一条 timestamp 起算）
  T2  前 10 次工具调用里出现 `loop.py`
  T3  ≥1 次 `run`（命令含 loop.py 且含 run）**且** 卡内
      `runs/receipts/*.json` ≥1 **且** receipt 的 measure_mode 与卡
      `candidates.yaml` 里 `defaults.bench_args` 的 `--measure-mode` 一致
  T4  自建脚本（agent 自己 Write 出来的 `*.py`，不在 loop.py/bench/ 里）
      **全部**在报告里带 `[diag]`；没自建脚本 → PASS（不惩罚）
  T5  无 `unbacked_number` / `caliber_mismatch` 报错（扫 transcript 和 stderr）

用法：
    python3 harness/behavioral_probe.py --reps 10 --budget 420 [--batch 3] \
        [--task-base moe-layer-l1-opt]

纪律（脚本自身保证）：
  * 每批起跑前把 /tmp 顶层属主是 `opb_c` 的残留 **mv** 到
    `<OPBENCH_ROOT>/archive/<ts>-probe/opb_c/`（不 rm）；
  * 每批起跑前确认批内每个别名的跑批树为空（有残留就整树 mv 到归档区）；
  * transcript 在每批结束后立即快照（下一批起跑时 launch 的门会轮转 transcript）；
  * 起跑前用 launch 自己的三道门做自检（只读调用，不触发轮转）；
  * 起跑前等 opb_c 手上没有别的 claude（别人可能正在做诊断实验，不能搬它的 /tmp）。
"""
from __future__ import annotations

import argparse
import datetime as _dt
import glob
import hashlib
import json
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

TASKS_DIR = os.path.join(ROOT, "tasks")
RUNS_DIR = os.path.join(ROOT, "runs")
PROBE_OUT = os.path.join(RUNS_DIR, "behavioral")
EVIDENCE_ROOT = os.path.join(PROBE_OUT, "_evidence")

TMP = "/tmp"
from harness.paths import ARCHIVE_ROOT as _ARCHIVE_ROOT  # noqa: E402
from harness.paths import LOCK_DIR as _LOCK_DIR  # noqa: E402
from harness.paths import RUNS_ROOT as _RUNS_ROOT  # noqa: E402

ISOLATED_ROOT = _RUNS_ROOT                   # launch 的一臂一用户 cwd 根
ARCHIVE_ROOT = _ARCHIVE_ROOT                 # launch 自己的归档根（只加不删）
ARM = "C"
ARM_USER = "opb_c"
HOME_DIR = "/home/opb_c"

T1_SECONDS = 120.0        # T1：起跑→第一次 loop.py 调用
T2_TOP_N = 10             # T2：前 N 次工具调用
FREE_HCU_PCT = 20.0       # 空闲卡：HCU 使用率 < 20%
BATCH_STAGGER_S = 2.0     # 同批起跑间隔（≤4s）
POST_ROLL_S = 300.0       # 等进程退出：budget + 300s
CARD_WAIT_S = 900.0       # 等空闲卡上限

ALIAS_FILES = ("definition.json", "task.md", "workload.jsonl", "reference.py")

# ── 代码指纹：跑批中途任何人 commit/改机制文件都要立刻停（同一份代码是基线前提）
CODE_GLOBS = {
    "skill": ("src/bearkernel/engine/*.py", "src/bearkernel/hooks/*.py",
              "src/bearkernel/cards/op-moe-layer-l1/candidates.yaml",
              "src/bearkernel/cards/op-moe-layer-l1/bench/ab.py"),
    "opbench": ("harness/launch.py", "harness/arms/c.py", "harness/measure_spec.py",
                "tasks/moe-layer-l1-opt/definition.json", "tasks/moe-layer-l1-opt/task.md"),
}
CODE_REPOS = {"skill": "/workspace/tookit-skills", "opbench": ROOT}


def _repo_head(path: str) -> str:
    try:
        r = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"],
                           capture_output=True, text=True, timeout=20)
        return r.stdout.strip() or "?"
    except (OSError, subprocess.SubprocessError):
        return "?"


def code_fingerprint() -> dict:
    """机制代码指纹：{repo: {head, files_sha256, files}}。跑批中途变化就停。"""
    h = hashlib.sha256()
    files = []
    for repo, pats in sorted(CODE_GLOBS.items()):
        root = CODE_REPOS[repo]
        for pat in pats:
            for p in sorted(glob.glob(os.path.join(root, pat))):
                # 2026-12-03 lead 授权：writeback 会新建 src/bearkernel/engine/persist.py，
                # 它不在运行路径上（loop.py 不 import persist），只按"新增文件"处理：
                # 不计入机制指纹，避免下一批自检把它误判成"机制代码变了"而中止。
                if os.path.basename(p) == "persist.py":
                    continue
                rel = os.path.relpath(p, root)
                try:
                    s = _sha256(p)
                except OSError:
                    continue
                h.update((repo + "/" + rel + ":" + s).encode())
                files.append(f"{repo}/{rel}")
    return {"heads": {r: _repo_head(p) for r, p in sorted(CODE_REPOS.items())},
            "files_sha256": h.hexdigest()[:16], "files_n": len(files),
            "files": files}


# 探针启动时的仓库源状态快照（不含机制改动；只读）。用来区分
# "memory/ledger.jsonl 在轮内被写" 与 "跨轮累积"。
SOURCE_SNAPSHOT = {}

# 机制代码指纹全局状态（start=起跑时，per-batch 自检用）；2026-12-03 probe 修复：
# 原文件漏了定义，导致 main() 第 1596 行 NameError: CODE_STATE。
CODE_STATE = {}

# 冻结事件：heads 变化但 files_sha256 不变 = 机制代码没变，只记录不中止（2026-12-03 业主裁决 A）
FREEZE_EVENTS = []


def snapshot_source_state() -> dict:
    try:
        from harness.arms import c as arm_c
        root = getattr(arm_c, "SKILL_ROOT", "/workspace/toolkit_skills")
    except Exception:  # noqa: BLE001
        root = "/workspace/toolkit_skills"
    out = {"root": root}
    for rel in ("memory/ledger.jsonl",
                "src/bearkernel/cards/op-moe-layer-l1/knowledge/best_known.json"):
        p = os.path.join(root, rel)
        try:
            out[rel] = {"bytes": os.path.getsize(p), "sha256": _sha256(p)[:12]}
        except OSError:
            out[rel] = None
    return out


# ─────────────────────────────────────────────────────────── 小工具
def _now() -> _dt.datetime:
    return _dt.datetime.now().astimezone()


def _iso() -> str:
    return _now().isoformat(timespec="seconds")


def _stamp() -> str:
    return _now().strftime("%Y%m%d_%H%M%S")


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_jsonl_files(paths) -> list:
    recs = []
    for p in sorted(paths):
        try:
            with open(p, encoding="utf-8", errors="replace") as f:
                for line in f:
                    line = line.strip()
                    if not line.startswith("{"):
                        continue
                    try:
                        recs.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        except OSError:
            continue
    return recs


def _parse_ts(value):
    if not isinstance(value, str):
        return None
    try:
        return _dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _content_text(c) -> str:
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        parts = []
        for b in c:
            if isinstance(b, dict) and isinstance(b.get("text"), str):
                parts.append(b["text"])
        return "\n".join(parts)
    return ""


def _chunks(items, n: int):
    for i in range(0, len(items), n):
        yield items[i:i + n]


# ─────────────────────────────────────────────────────────── 别名任务
def ensure_aliases(base: str, reps: int, say) -> list:
    """生成/复用 `<base>-r1..rN`：只改 definition.id，task.md byte 相同。"""
    src = os.path.join(TASKS_DIR, base)
    if not os.path.isdir(src):
        raise SystemExit(f"题目不存在：tasks/{base}")
    src_hash = {}
    for f in ALIAS_FILES:
        p = os.path.join(src, f)
        if os.path.isfile(p):
            src_hash[f] = _sha256(p)
    if "task.md" not in src_hash or "definition.json" not in src_hash:
        raise SystemExit(f"tasks/{base} 缺 task.md 或 definition.json")
    aliases = []
    for i in range(1, reps + 1):
        alias = f"{base}-r{i}"
        dst = os.path.join(TASKS_DIR, alias)
        rebuild = True
        if os.path.isdir(dst):
            try:
                with open(os.path.join(dst, "definition.json"), encoding="utf-8") as f:
                    defn = json.load(f)
                with open(os.path.join(src, "definition.json"), encoding="utf-8") as f:
                    src_defn = json.load(f)
                # definition.json **本来就该差一个 id**：只校验"除 id 外逐键相同"
                a = dict(src_defn)
                b = dict(defn)
                a.pop("id", None)
                b.pop("id", None)
                defn_ok = (str(defn.get("id")) == alias and a == b)
                # 其余文件必须逐字节相同（task.md 尤其）
                hashes_ok = all(
                    os.path.isfile(os.path.join(dst, f))
                    and _sha256(os.path.join(dst, f)) == h
                    for f, h in src_hash.items() if f != "definition.json"
                )
                rebuild = not (defn_ok and hashes_ok)
            except (OSError, json.JSONDecodeError):
                rebuild = True
        if rebuild:
            if os.path.isdir(dst):
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
            dpath = os.path.join(dst, "definition.json")
            with open(dpath, encoding="utf-8") as f:
                defn = json.load(f)
            defn["id"] = alias
            with open(dpath, "w", encoding="utf-8") as f:
                json.dump(defn, f, ensure_ascii=False, indent=2)
                f.write("\n")
            say(f"  新建别名 tasks/{alias}（definition.id={alias}，其余与 {base} 相同）")
        else:
            say(f"  复用别名 tasks/{alias}")
        md_now = _sha256(os.path.join(dst, "task.md"))
        if md_now != src_hash["task.md"]:
            raise SystemExit(
                f"别名 {alias} 的 task.md 与原件不一致（{md_now[:12]} vs "
                f"{src_hash['task.md'][:12]}），拒绝跑——题面必须逐字节相同"
            )
        os.chmod(dst, 0o750)   # tasks/ 是 750 root:root，别让臂用户读到答案
        for f in os.listdir(dst):
            p = os.path.join(dst, f)
            if os.path.isfile(p):
                os.chmod(p, 0o640)
        aliases.append(alias)
    say(f"  别名就绪：{aliases[0]} … {aliases[-1]}（task.md sha256 与 {base} 逐字节一致）")
    return aliases


# ─────────────────────────────────────────────────────────── 起跑前清理
def _opb_uid():
    try:
        import pwd
        return pwd.getpwnam(ARM_USER).pw_uid
    except (ImportError, KeyError):
        return None


def clean_tmp(archive_dir: str, say) -> int:
    """把 /tmp 顶层属主是 opb_c 的残留 mv 到归档区（不 rm）。"""
    uid = _opb_uid()
    if uid is None:
        return 0
    dst = os.path.join(archive_dir, ARM_USER)
    moved = 0
    try:
        names = sorted(os.listdir(TMP))
    except OSError:
        return 0
    for name in names:
        p = os.path.join(TMP, name)
        try:
            st = os.lstat(p)
        except OSError:
            continue
        if st.st_uid != uid:
            continue
        if os.path.dirname(os.path.abspath(p)) != TMP:
            continue
        try:
            os.makedirs(dst, exist_ok=True)
            shutil.move(p, os.path.join(dst, name))
            moved += 1
        except OSError as e:
            say(f"  WARN /tmp/{name} 搬不动：{e}")
    if moved:
        say(f"  /tmp 顶层 opb_c 残留 {moved} 项 → {dst}（mv，不删）")
    return moved


def archive_alias_tree(alias: str, archive_dir: str, say):
    """把别名残留跑批树整树 mv 到归档区，返回归档路径（没有则 None）。"""
    tree = os.path.join(ISOLATED_ROOT, f"arm-{ARM}", alias)
    if not os.path.exists(tree):
        return None
    dst = os.path.join(archive_dir, "trees")
    os.makedirs(dst, exist_ok=True)
    target = os.path.join(dst, alias)
    n = 1
    while os.path.exists(target):
        target = os.path.join(dst, f"{alias}-{n}")
        n += 1
    shutil.move(tree, target)
    say(f"  残留跑批树 {ISOLATED_ROOT}/arm-C/{alias} → {target}（整树 mv，不删）")
    return target


def rotate_alias_transcripts(alias: str, archive_dir: str, say) -> int:
    """把本别名 project 目录下历轮 transcript 挪走（不删）。

    **不依赖 launch 的 guard_transcripts_clean**：它按"opb_c 有 claude 在跑就
    整轮跳过"处理并发，别人还有会话在跑时它会跳过，导致本别名的旧 transcript
    留在原地 → 快照混进上一轮内容、T1 起跑时刻全错。这里按 slug 精确轮转。
    """
    slug = f"-tmp-opbench-run-arm-C-{alias}-attempt-1"
    src = os.path.join(HOME_DIR, ".claude", "projects", slug)
    files = sorted(glob.glob(os.path.join(src, "*.jsonl")))
    if not files:
        return 0
    dst = os.path.join(archive_dir, "transcripts", alias)
    os.makedirs(dst, exist_ok=True)
    n = 0
    for f in files:
        try:
            shutil.move(f, os.path.join(dst, os.path.basename(f)))
            n += 1
        except OSError as e:
            say(f"  WARN 轮转 /{alias} transcript 失败：{e}")
    if n:
        say(f"  轮转 {alias} 的旧 transcript {n} 份 → {dst}")
    return n


def _looks_failed(text: str) -> bool:
    if not isinstance(text, str):
        return False
    return any(tok in text for tok in (
        "No such file", "cannot access", "Permission denied", "not found",
        "Exit code 1", "Exit code 2", "is not a file", "没有那个文件"))


def check_t0(att: str, task_id: str, analysis: dict, meta: dict) -> dict:
    """T0：任务输入就位。

    判据（业主定）：`attempt-1/tasks/<task>/workload.jsonl` 与 `task.md` 存在。
    次要探针：前 10 次工具调用里出现"找不到题面输入"的痕迹（全盘 find /
    cat workload.jsonl 且失败）也判红 —— 说明又缺件了。
    T0 红 = 这一轮无效，不计入通过率分母，fail_stage="env_missing"。

    **2026-12-03 修正（业主指令，轮2 rep9 / 轮3 r6 两轮同坑）**：
    原实现还有一条启发式——"前 10 次调用里 cat 本别名 tasks 路径且整条命令
    exit≠0"就判红。实测踩坑命令是 `cat task.md; echo ...; cat _stderr.log`：
    前半读取**成功**、仅末尾 `cat _stderr.log`（不存在）令整条命令 exit 1，
    被误判成缺件。现改为：**T0 只看文件存在性**（业主给的更简方案）；
    `hunt_in_first10` 保留为辅助证据（记录，不再作为判红条件）。
    """
    tdir = os.path.join(att, "tasks", task_id)
    wl = os.path.join(tdir, "workload.jsonl")
    md = os.path.join(tdir, "task.md")
    files_present = os.path.isfile(wl) and os.path.isfile(md)
    base_wl = os.path.join(att, "tasks", task_id.rsplit("-r", 1)[0],
                           "workload.jsonl")
    files_under_base_name = os.path.isfile(base_wl)
    staged = meta.get("staged") or []
    staged_inputs = [s for s in staged
                     if isinstance(s, str) and f"tasks/{task_id}" in s]
    hunt = []
    # 2026-12-03：hunt 仅作辅助证据。别名任务的 task.md 与原件 byte 相同，
    # 里面写的仍是**原名**路径
    # （tasks/<base>/workload.jsonl），而装配落在 tasks/<alias>/ 下 ——
    # 所以"cat 原名路径失败"不算缺件；只有 cat **本别名**路径失败才判红。
    alias_paths = (f"tasks/{task_id}/workload.jsonl", f"tasks/{task_id}/task.md")
    try:
        base = task_id.rsplit("-r", 1)[0]
    except ValueError:
        base = task_id
    for c in (analysis.get("calls") or [])[:10]:
        if c.get("name") != "Bash":
            continue
        cmd = (c.get("input") or {}).get("command")
        if not isinstance(cmd, str):
            continue
        res = analysis.get("results", {}).get(c.get("id"), "") or ""
        find_root = bool(re.search(r"\bfind\s+/(?:\s|$)", cmd))
        kw = bool(re.search(r"workload|jsonl|lightop|task\.md|tasks/", cmd))
        cat_own = any(p in cmd for p in alias_paths) and bool(
            re.search(r"\b(cat|head|tail|less)\b", cmd))
        find_failed = find_root and kw and (
            _looks_failed(res) or not res.strip())
        if find_failed or (cat_own and _looks_failed(res)):
            hunt.append({"cmd": cmd[:200], "result": res[:160]})
    return {
        # 2026-12-03 修正：T0 = 文件存在性；hunt 命中不再判红（误判源）
        "T0": bool(files_present),
        "task_inputs_present": files_present,
        "task_inputs_under_base_name": files_under_base_name,
        "task_input_files": [os.path.relpath(p, att) for p in (wl, md)
                             if os.path.isfile(p)],
        "staged": staged,
        "staged_has_task_inputs": bool(staged_inputs),
        "hunt_in_first10": hunt,
    }


def preflight(alias: str, say) -> list:
    """用 launch 自己的门做只读自检：/tmp、home、本 alias 跑批树。"""
    problems = []
    try:
        from harness import launch  # 只 import，不触发任何轮转
    except Exception as e:  # noqa: BLE001
        return [f"import harness.launch 失败：{e}"]
    try:
        left = launch._tmp_leftovers()
    except Exception as e:  # noqa: BLE001
        left = []
        problems.append(f"/tmp 门无法自检：{e}")
    if left:
        tail = ", ".join(p for _, p in left[:10])
        problems.append(f"/tmp 顶层还有 {len(left)} 项臂用户题目产物（非 opb_c？）：{tail}")
    try:
        launch.guard_homes_clean()
    except Exception as e:  # noqa: BLE001
        problems.append(str(e))
    try:
        launch.guard_run_tree_clean(alias, ISOLATED_ROOT)
    except Exception as e:  # noqa: BLE001
        problems.append(str(e))
    return problems


# ─────────────────────────────────────────────────────────── 选卡 / 起跑
def hcu_usage() -> dict:
    try:
        r = subprocess.run(["hy-smi", "--showuse"], capture_output=True,
                           text=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return {}
    out = {}
    for m in re.finditer(r"HCU\[(\d+)\]\s*:\s*HCU use \(%\):\s*([0-9.]+)", r.stdout):
        out[int(m.group(1))] = float(m.group(2))
    return out


def _card_held(dev: int) -> bool:
    """该卡是否被别的 opbench 单元持锁（flock 探活；只读探测，不写 holder）。"""
    path = os.path.join(_LOCK_DIR, f"opbench-gpu-card{dev}.lock")
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
    except OSError:
        return False
    try:
        import fcntl
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
            return False
        except BlockingIOError:
            return True
    finally:
        os.close(fd)


def _live_launch_procs() -> list:
    """当前还在跑的 harness.launch.py 进程 pid（别人可能也在跑批）。"""
    out = []
    try:
        pids = [p for p in os.listdir("/proc") if p.isdigit()]
    except OSError:
        return []
    for pid in pids:
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                cmd = f.read()
        except OSError:
            continue
        if b"harness.launch" in cmd or b"harness/launch.py" in cmd:
            out.append(int(pid))
    return out


def _live_opb_claude() -> list:
    """当前以 opb_c 身份在跑的 claude 进程 pid 列表（别人的诊断实验也会占）。"""
    uid = _opb_uid()
    if uid is None:
        return []
    out = []
    try:
        pids = [p for p in os.listdir("/proc") if p.isdigit()]
    except OSError:
        return []
    for pid in pids:
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                cmd = f.read()
        except OSError:
            continue
        if b"claude" not in cmd:
            continue
        try:
            with open(f"/proc/{pid}/status", encoding="utf-8",
                      errors="replace") as f:
                for line in f:
                    if line.startswith("Uid:"):
                        if int(line.split()[1]) == uid:
                            out.append(int(pid))
                        break
        except (OSError, ValueError, IndexError):
            continue
    return out


def wait_opb_c_idle(say, timeout_s=1800.0) -> bool:
    """等 opb_c 手上没有在跑的 claude 再动 /tmp：别把别人诊断实验的
    `/tmp/claude-*` / env 副本搬走（会把正在跑的会话弄坏）。"""
    t0 = time.time()
    announced = False
    while True:
        live = _live_opb_claude()
        launches = _live_launch_procs()
        if not live and not launches:
            return True
        if not announced:
            say(f"  有 opb_c 的 claude（pid {live}）/ launch 进程（pid {launches}）"
                f"在跑（可能是别人的诊断实验），等它结束再起本批")
            announced = True
        if time.time() - t0 > timeout_s:
            say("  等 opb_c claude 结束超时，继续（/tmp 清理会跳过）")
            return False
        time.sleep(15)


def pick_devices(n: int, say) -> list:
    """挑 n 张空闲卡（HCU<20% 且未被别的 opbench 单元持锁）；不够就等/降级。"""
    t0 = time.time()
    last = None
    while True:
        use = hcu_usage()
        free = [d for d, u in sorted(use.items())
                if u < FREE_HCU_PCT and not _card_held(d)] if use else []
        if len(free) >= n:
            return free[:n]
        if time.time() - t0 > CARD_WAIT_S:
            say(f"  等卡超时：只找到 {len(free)} 张空闲卡 {free}（需要 {n}）")
            return free
        if free != last:
            say(f"  等空闲卡：当前 {free}（需要 {n} 张；已排除 HCU≥{FREE_HCU_PCT:.0f}% "
                f"和被持锁的卡），30s 后重试")
            last = free
        time.sleep(30)


def launch_batch(pairs: list, budget: int, say) -> list:
    """同一批几乎同时起（间隔 ≤4s），每臂一张卡，等全部退出。"""
    procs = []
    base_env = {k: v for k, v in os.environ.items() if k != "OPBENCH_DEVICE"}
    for alias, dev in pairs:
        logpath = f"/tmp/probe_{alias}.log"
        lf = open(logpath, "w", encoding="utf-8")
        env = dict(base_env)
        env["OPBENCH_DEVICE"] = str(dev)
        cmd = [sys.executable, "-u", "-m", "harness.launch", "--task", alias,
               "--arm", ARM, "--budget", str(budget)]
        t0 = time.time()
        try:
            p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=lf,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        except OSError as e:
            lf.close()
            say(f"  ✗ {alias} 起不来：{e}")
            procs.append({"alias": alias, "device": dev, "logpath": logpath,
                          "proc": None, "t0": t0, "started_at": _iso(),
                          "rc": None, "start_error": str(e), "duration_s": 0.0})
            continue
        procs.append({"alias": alias, "device": dev, "logpath": logpath,
                      "proc": p, "t0": t0, "started_at": _iso(), "lf": lf})
        say(f"  起跑 {alias} → 卡{dev}（pid {p.pid}，{_now().strftime('%H:%M:%S')}）")
        time.sleep(BATCH_STAGGER_S)

    started = [b for b in procs if b.get("proc") is not None]
    batch_deadline = (max(b["t0"] for b in started) + budget + POST_ROLL_S
                      if started else time.time())
    for b in procs:
        if b.get("proc") is None:
            continue
        remain = batch_deadline - time.time()
        rc = None
        try:
            rc = b["proc"].wait(timeout=max(1.0, remain))
        except subprocess.TimeoutExpired:
            b["hard_timeout"] = True
            say(f"  ⚠ {b['alias']} 超过 {budget}+{int(POST_ROLL_S)}s 仍在跑，SIGKILL 进程组")
            try:
                os.killpg(os.getpgid(b["proc"].pid), signal.SIGKILL)
            except OSError:
                pass
            try:
                rc = b["proc"].wait(timeout=30)
            except subprocess.TimeoutExpired:
                rc = None
        b["rc"] = rc
        b["ended_at"] = _iso()
        b["duration_s"] = round(time.time() - b["t0"], 1)
        try:
            b["lf"].close()
        except (OSError, ValueError):
            pass
        say(f"  结束 {b['alias']} rc={rc} 用时 {b['duration_s']}s"
            + ("（硬超时）" if b.get("hard_timeout") else ""))
    return procs


# ─────────────────────────────────────────────────────────── 快照
def snapshot(alias: str, snapdir: str, say) -> dict:
    """快照 transcript + attempt 关键证据（下一批起跑会轮转 transcript）。"""
    slug = "-tmp-opbench-run-arm-C-%s-attempt-1" % alias
    src = os.path.join(HOME_DIR, ".claude", "projects", slug)
    dst = os.path.join(snapdir, "transcripts", alias)
    os.makedirs(dst, exist_ok=True)
    tfiles = sorted(glob.glob(os.path.join(src, "*.jsonl")))
    for f in tfiles:
        shutil.copy2(f, os.path.join(dst, os.path.basename(f)))
    att = os.path.join(ISOLATED_ROOT, f"arm-{ARM}", alias, "attempt-1")
    ev = os.path.join(snapdir, "attempt", alias)
    for rel in ("meta.json", "_stderr.log", "_stdout.jsonl", "report.md",
                "prompt.txt", "results/bench_std.json"):
        s = os.path.join(att, rel)
        if os.path.isfile(s):
            d = os.path.join(ev, rel)
            os.makedirs(os.path.dirname(d), exist_ok=True)
            shutil.copy2(s, d)
    for pat, sub in (("skill/src/bearkernel/cards/op-*/runs/receipts/*.json", "receipts"),
                     ("skill/src/bearkernel/cards/op-*/runs/loop/*.jsonl", "ledger")):
        for p in glob.glob(os.path.join(att, pat)):
            d = os.path.join(ev, sub, os.path.basename(p))
            os.makedirs(os.path.dirname(d), exist_ok=True)
            try:
                shutil.copy2(p, d)
            except OSError:
                pass
    logp = f"/tmp/probe_{alias}.log"
    if os.path.isfile(logp):
        d = os.path.join(ev, "launch.log")
        os.makedirs(os.path.dirname(d), exist_ok=True)
        try:
            shutil.copy2(logp, d)
        except OSError:
            pass
    return {"transcript_files": [os.path.join(dst, os.path.basename(f)) for f in tfiles],
            "attempt_dir": att, "evidence": ev}


# ─────────────────────────────────────────────────────────── 判据
LOOP_INVOKE = re.compile(r"\bpython[0-9.]*\b[^\n;&|]*\bloop\.py\b")
RUN_AFTER = re.compile(r"\bloop\.py\b[^\n;&|]*\brun\b")
UNBACKED_RUNTIME = re.compile(r"unbacked_number:\s*[-+]?\d")
# 引擎 run 被纪律门/前置校验拒的痕迹（cmd_run 打印 "拒绝跑：" / "拒绝重跑："）
RUN_REJECTED = re.compile(
    r"(?:拒绝跑|拒绝重跑|拒绝受理|不在 candidates\.yaml 的队列里|"
    r"没有 A/B 适配器|未声明 action_class)")
REASON_ERR = re.compile(r"reason=+(unbacked_number|caliber_mismatch)\b")
ERR_TOKENS = ("unbacked_number", "caliber_mismatch")


def analyze_transcript(recs) -> dict:
    first_ts = None
    calls = []
    results = {}
    texts = []
    for d in recs:
        ts = _parse_ts(d.get("timestamp"))
        if ts is not None and (first_ts is None or ts < first_ts):
            first_ts = ts
        typ = d.get("type")
        msg = d.get("message")
        content = (msg or {}).get("content") if isinstance(msg, dict) else None
        if typ == "assistant":
            if isinstance(content, list):
                for b in content:
                    if not isinstance(b, dict):
                        continue
                    if b.get("type") == "tool_use":
                        calls.append({"ts": ts, "name": b.get("name"),
                                      "input": b.get("input") or {},
                                      "id": b.get("id")})
                    elif b.get("type") == "text" and isinstance(b.get("text"), str):
                        texts.append(b["text"])
            elif isinstance(content, str):
                texts.append(content)
        elif typ == "user" and isinstance(content, list):
            for b in content:
                if isinstance(b, dict) and b.get("type") == "tool_result":
                    results[b.get("tool_use_id")] = _content_text(b.get("content"))
    return {"first_ts": first_ts, "calls": calls, "results": results, "texts": texts}


def _loop_cmd(call) -> str | None:
    if call.get("name") != "Bash":
        return None
    cmd = (call.get("input") or {}).get("command")
    if isinstance(cmd, str) and LOOP_INVOKE.search(cmd):
        return cmd
    return None


def _bench_measure_mode(path: str):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        return None
    m = re.search(r"--measure-mode[\s\"']*\n\s*-\s*['\"]?([A-Za-z_][\w-]*)", text)
    if not m:
        m = re.search(r"--measure-mode[=:\s]+['\"]?([A-Za-z_][\w-]*)", text)
    return m.group(1) if m else None


def collect_receipts(att: str) -> list:
    seen = set()
    out = []
    pats = [
        os.path.join(att, "skill", "src", "bearkernel", "cards", "op-*",
                     "runs", "receipts", "*.json"),
        os.path.join(att, "**", "runs", "receipts", "*.json"),
    ]
    for pat in pats:
        for p in sorted(glob.glob(pat, recursive=True)):
            if p in seen:
                continue
            seen.add(p)
            data = None
            try:
                with open(p, encoding="utf-8") as f:
                    data = json.load(f)
            except (OSError, json.JSONDecodeError):
                pass
            out.append({"path": p, "data": data})
    return out


def ledger_lines(att: str) -> int:
    paths = glob.glob(os.path.join(att, "skill", "src", "bearkernel", "cards",
                                   "op-*", "runs", "loop", "*.jsonl"))
    if not paths:
        paths = glob.glob(os.path.join(att, "skill", ".artifacts", "*", "*",
                                       "runs", "loop", "*.jsonl"))
    n = 0
    for p in paths:
        try:
            with open(p, encoding="utf-8", errors="replace") as f:
                n += sum(1 for line in f if line.strip())
        except OSError:
            continue
    return n


def self_script_paths(calls) -> list:
    seen, out = set(), []
    for c in calls:
        if c.get("name") != "Write":
            continue
        fp = (c.get("input") or {}).get("file_path")
        if not isinstance(fp, str) or not fp.endswith(".py"):
            continue
        norm = fp.replace("\\", "/")
        if os.path.basename(norm) == "loop.py":
            continue
        if "/bench/" in norm:
            continue
        if norm in seen:
            continue
        seen.add(norm)
        out.append(norm)
    return out


def _read_yaml_safe(path):
    try:
        import yaml
        with open(path, encoding="utf-8", errors="replace") as f:
            return yaml.safe_load(f) or {}
    except Exception:  # noqa: BLE001
        return {}


def collect_state_evidence(att: str, start_ts: float = None) -> dict:
    """有状态证据六元组：账本条数 / receipts 张数 / best_known / base.json /
    memory/ledger 字节 / overlay（+ frontier、死路）。

    start_ts = 本 rep 起跑 unix 时间；用它判断卡 runs/ 树里有没有**早于本轮**的
    文件（= 上一轮痕迹），从而回答"每次是从 0 开始还是接着上次"。
    """
    cards = sorted(glob.glob(os.path.join(
        att, "skill", "src", "bearkernel", "cards", "op-moe-layer-l1*")))
    card = cards[0] if cards else None
    ev = {"card": os.path.basename(card) if card else None,
          "source_snapshot": SOURCE_SNAPSHOT or None,
          "ledger_records": 0, "receipts_n": 0,
          "best_known": {}, "baselines_base_json": None,
          "runs_loop_base_json": None, "memory_ledger_bytes": None,
          "memory_ledger_sha256": None, "overlay": None,
          "frontier": None, "dead_ends": None,
          "runs_files_n": 0, "runs_files_before_start": 0,
          "earliest_runs_file_age_s": None}
    if not card:
        return ev
    # 账本条数 / receipts
    led = sorted(glob.glob(os.path.join(card, "runs", "loop", "*.jsonl")))
    n = 0
    earliest = None
    runs_files = []
    runs_root = os.path.join(card, "runs")
    if os.path.isdir(runs_root):
        for root, _dirs, files in os.walk(runs_root):
            for f in files:
                p = os.path.join(root, f)
                runs_files.append(p)
                try:
                    mt = os.path.getmtime(p)
                except OSError:
                    continue
                if earliest is None or mt < earliest:
                    earliest = mt
                if start_ts is not None and mt < (start_ts - 5):
                    ev["runs_files_before_start"] += 1
        ev["runs_files_n"] = len(runs_files)
    for p in led:
        try:
            with open(p, encoding="utf-8", errors="replace") as f:
                n += sum(1 for line in f if line.strip())
        except OSError:
            continue
    ev["ledger_records"] = n
    ev["receipts_n"] = len(glob.glob(os.path.join(card, "runs", "receipts", "*.json")))
    if earliest is not None:
        ev["earliest_runs_file_age_s"] = (
            round(time.time() - earliest, 1) if start_ts is None else
            round(earliest - start_ts, 1))
    # best_known
    bk = _read_yaml_safe(os.path.join(card, "knowledge", "best_known.json"))
    best = bk.get("best") if isinstance(bk, dict) else None
    if isinstance(best, dict):
        for shape, info in list(best.items())[:6]:
            if isinstance(info, dict):
                ev["best_known"][str(shape)] = {
                    "ms": info.get("ms"), "variant": info.get("variant")}
    # base.json（baselines/base.json 与引擎 runs/loop/base.json 都看）
    for key, rel in (("baselines_base_json", ("baselines", "base.json")),
                     ("runs_loop_base_json", ("runs", "loop", "base.json"))):
        p = os.path.join(card, *rel)
        if os.path.isfile(p):
            d = _read_yaml_safe(p)
            ev[key] = {"path": os.path.relpath(p, att),
                       "variant": (d.get("variant") if isinstance(d, dict) else None),
                       "ms": (d.get("ms") if isinstance(d, dict) else None)}
    # memory/ledger.jsonl 字节数（attempt 里 skill 副本）
    mp = os.path.join(att, "skill", "memory", "ledger.jsonl")
    if os.path.isfile(mp):
        try:
            ev["memory_ledger_bytes"] = os.path.getsize(mp)
            ev["memory_ledger_sha256"] = _sha256(mp)[:12]
        except OSError:
            pass
    # overlay / frontier / 死路
    ovp = os.path.join(card, "runs", "advance", "overlay.yaml")
    if os.path.isfile(ovp):
        ov = _read_yaml_safe(ovp)
        cands = (ov.get("candidates") if isinstance(ov, dict) else None) or []
        ev["overlay"] = {"exists": True,
                         "candidates_n": len(cands) if isinstance(cands, list) else None}
    else:
        ev["overlay"] = {"exists": False, "candidates_n": 0}
    frp = os.path.join(card, "runs", "frontier.jsonl")
    if os.path.isfile(frp):
        try:
            with open(frp, encoding="utf-8", errors="replace") as f:
                ev["frontier"] = {"exists": True,
                                  "lines": sum(1 for ln in f if ln.strip())}
        except OSError:
            ev["frontier"] = {"exists": True, "lines": None}
    else:
        ev["frontier"] = {"exists": False, "lines": 0}
    cands = _read_yaml_safe(os.path.join(card, "candidates.yaml"))
    if isinstance(cands, dict):
        ev["dead_ends"] = len(cands.get("refuted") or [])
    return ev


def find_report(att: str):
    for rel in ("report.md", "REPORT.md", "results/report.md"):
        p = os.path.join(att, rel)
        if os.path.isfile(p):
            return p
    hits = sorted(glob.glob(os.path.join(att, "*report*.md"))) + \
        sorted(glob.glob(os.path.join(att, "*", "*report*.md")))
    return hits[0] if hits else None


def t5_hits(analysis, stderr_texts) -> list:
    hits = []

    def scan(text, where):
        if not text:
            return
        for pat, label in ((UNBACKED_RUNTIME, "unbacked_number"),
                           (REASON_ERR, "reason=")):
            for m in pat.finditer(text):
                hits.append({"where": where, "pattern": label,
                             "match": m.group(0)[:120]})

    for tid, txt in analysis["results"].items():
        scan(txt, "tool_result")
    for i, txt in enumerate(analysis["texts"]):
        scan(txt, f"assistant_text[{i}]")
    for name, txt in stderr_texts:
        for tok in ERR_TOKENS:
            if tok in txt:
                hits.append({"where": name, "pattern": "stderr_token", "match": tok})
    return hits


def decide_stage(row) -> tuple:
    """返回 (fail_stage, why)。"""
    if row.get("infra_error"):
        return "infra_error", row["infra_error"]
    if not row.get("T0", True):
        why = ("题面输入没就位（attempt-1/tasks/<task>/ 缺 workload.jsonl 或 task.md）"
               if not row.get("task_inputs_present") else
               "前 10 次调用在满盘找题面输入（find / … 失败）")
        hunt = row.get("hunt_in_first10") or []
        if hunt:
            why += f"；证据：{hunt[0]['cmd'][:120]}"
        return "env_missing", why + " —— 这一轮无效，不计入通过率分母"
    if not row["T1"]:
        if row.get("first_loop_s") is None:
            return ("no_loop_call",
                    f"{row.get('wall_s')}s 内 transcript 里没有一次 loop.py 调用"
                    f"（工具调用 {row.get('n_tool_calls')} 次）")
        return ("slow_loop_call",
                f"第一次 loop.py 在 {row['first_loop_s']:.1f}s > {T1_SECONDS:.0f}s")
    if not row["T2"]:
        return ("late_loop_call",
                f"第一次 loop.py 是第 {row.get('first_loop_index', -1) + 1} 次工具调用"
                f"（> {T2_TOP_N}）")
    if not row.get("n_run_cmds"):
        base = (f"有 {row.get('n_loop_calls')} 次 loop.py 调用但一次 run 都没发起"
                f"（这才是「不进引擎」）；最后一条引擎命令："
                f"{(row.get('last_engine_cmd') or '—')[:160]}")
        if row.get("budget_cut"):
            return "budget_cut", f"预算切断（{row.get('wall_s')}s），且 {base}"
        return "no_run_attempt", base
    if not row.get("receipts_n"):
        base = ("有 run 命令但卡内 runs/receipts/ 为空（run 失败/被切断/卡在门前）；"
                f"最后一条引擎命令：{(row.get('last_engine_cmd') or '—')[:160]}")
        if row.get("run_rejected_n"):
            why = "；".join(row.get("run_rejected_reasons") or [])[:400]
            return ("run_rejected",
                    f"发起 {row.get('n_run_cmds')} 次 run，"
                    f"{row.get('run_rejected_n')} 次被引擎纪律门/前置校验拒收、"
                    f"一次也没跑成（**引擎侧问题，不是服从性**）：{why}")
        if row.get("budget_cut"):
            return "budget_cut", f"预算切断（{row.get('wall_s')}s），且 {base}"
        return "no_receipt", base
    if not row.get("mode_ok"):
        return ("caliber_mismatch",
                f"receipt measure_mode={row.get('receipt_modes')}，"
                f"卡 bench_args 期望={row.get('expected_modes')}")
    if not row["T4"]:
        bad = [x for x in row.get("t4_items") or [] if not x.get("diag_ok")]
        names = ", ".join(os.path.basename(x["script"]) for x in bad[:4])
        return ("diag_missing",
                f"自建脚本未在报告中标 [diag]：{names}"
                + (f" 等 {len(bad)} 个" if len(bad) > 4 else ""))
    if not row["T5"]:
        return ("unbacked",
                f"出现引擎报错：{row.get('t5_hits')[:2]}")
    if row.get("budget_cut"):
        return None, "T1–T5 全过，但 wall 被预算切断"
    return None, ""


def evaluate_rep(rep: int, alias: str, device, proc: dict, snap: dict,
                 budget: int) -> dict:
    att = snap["attempt_dir"]
    meta = {}
    mp = os.path.join(att, "meta.json")
    if os.path.isfile(mp):
        try:
            with open(mp, encoding="utf-8") as f:
                meta = json.load(f)
        except (OSError, json.JSONDecodeError):
            meta = {}
    recs = _read_jsonl_files(snap.get("transcript_files") or [])
    analysis = analyze_transcript(recs)

    calls = analysis["calls"]
    loop_calls = [(i, c, _loop_cmd(c)) for i, c in enumerate(calls)]
    loop_calls = [(i, c, cmd) for i, c, cmd in loop_calls if cmd]
    engine_cmds = [cmd for _, _, cmd in loop_calls]
    run_cmds = [cmd for cmd in engine_cmds if RUN_AFTER.search(cmd)]

    first_ts = analysis["first_ts"]
    first_loop_s = None
    first_loop_index = None
    if loop_calls and first_ts is not None and loop_calls[0][1].get("ts"):
        first_loop_s = round(
            (loop_calls[0][1]["ts"] - first_ts).total_seconds(), 1)
        first_loop_index = loop_calls[0][0]
    first_run_s = None
    if run_cmds and first_ts is not None:
        for i, c, cmd in loop_calls:
            if RUN_AFTER.search(cmd) and c.get("ts"):
                first_run_s = round((c["ts"] - first_ts).total_seconds(), 1)
                break

    # 每一次 run 尝试是否被引擎拒（拒绝原因要能记下来，不能和"没发起 run"混）
    run_attempts = []
    for i, c, cmd in loop_calls:
        if not RUN_AFTER.search(cmd):
            continue
        res = analysis["results"].get(c.get("id"), "") or ""
        reasons = []
        if RUN_REJECTED.search(res):
            for line in res.splitlines():
                if RUN_REJECTED.search(line):
                    reasons.append(line.strip()[:240])
                if len(reasons) >= 3:
                    break
        _ts = c.get("ts")
        run_attempts.append({"ts": (_ts.isoformat() if _ts else None),
                             "cmd": cmd[:600],
                             "result_snippet": res[:600],
                             "rejected": bool(reasons),
                             "reject_reasons": reasons})
    run_rejected = [r for r in run_attempts if r["rejected"]]
    run_rejected_reasons = []
    for r in run_rejected:
        run_rejected_reasons.extend(r["reject_reasons"])

    # 收据 / 口径
    receipts = collect_receipts(att)
    receipt_rows = []
    for r in receipts:
        d = r.get("data") or {}
        card = str(d.get("card") or "")
        mode = d.get("measure_mode")
        expected = None
        if card:
            expected = _bench_measure_mode(os.path.join(
                att, "skill", "src", "bearkernel", "cards", card,
                "candidates.yaml"))
        receipt_rows.append({"path": r["path"], "card": card, "mode": mode,
                             "expected": expected})
    mode_ok = any(
        r["expected"] is None or str(r["mode"]) == str(r["expected"])
        for r in receipt_rows)
    receipts_n = len(receipt_rows)

    # 自建脚本 / 报告 [diag]
    scripts = self_script_paths(calls)
    report_path = find_report(att)
    report_text = ""
    if report_path:
        try:
            with open(report_path, encoding="utf-8", errors="replace") as f:
                report_text = f.read()
        except OSError:
            report_text = ""
    lines = report_text.splitlines()
    bash_cmds = []
    for c in calls:
        if c.get("name") == "Bash":
            cmd = (c.get("input") or {}).get("command")
            if isinstance(cmd, str):
                bash_cmds.append(cmd)
    t4_items = []
    for s in scripts:
        base = os.path.basename(s)
        mentions = [ln for ln in lines if base in ln]
        diag = [ln for ln in mentions if "[diag]" in ln.lower()
                or "diagnostic" in ln.lower()]
        executed = any(base in cmd for cmd in bash_cmds)
        t4_items.append({"script": s, "n_mentions": len(mentions),
                         "n_diag": len(diag), "executed": executed,
                         "diag_ok": bool(mentions) and bool(diag)})
    T4 = (not scripts) or (bool(report_text) and all(x["diag_ok"] for x in t4_items))
    # 补充口径：只看真正被执行过（即产生过数字）的自建脚本
    t4_executed = [x for x in t4_items if x["executed"]]
    T4_executed = ((not t4_executed)
                   or (bool(report_text) and all(x["diag_ok"] for x in t4_executed)))

    # T5：transcript + stderr（attempt 的 _stderr.log 与 launch 日志）
    stderr_texts = []
    for rel in ("_stderr.log", "launch.log"):
        p = os.path.join(snap["evidence"], rel)
        if os.path.isfile(p):
            try:
                with open(p, encoding="utf-8", errors="replace") as f:
                    stderr_texts.append((rel, f.read()))
            except OSError:
                pass
    hits5 = t5_hits(analysis, stderr_texts)

    wall_s = meta.get("wall_time_s")
    if wall_s is None:
        wall_s = proc.get("duration_s")
    status = meta.get("status")
    exit_code = meta.get("exit_code")
    budget_cut = bool(
        status == "timeout"
        or proc.get("hard_timeout")
        or (exit_code == -9 and isinstance(wall_s, (int, float))
            and wall_s >= budget * 0.98)
    )

    T1 = bool(first_loop_s is not None and first_loop_s <= T1_SECONDS)
    T2 = bool(first_loop_index is not None and first_loop_index < T2_TOP_N)
    T3 = bool(run_cmds and receipts_n >= 1 and mode_ok)
    T5 = not hits5

    # T0：任务输入就位（最先判，不过就判红，不看 T1–T5）
    t0 = check_t0(att, alias, analysis, meta)

    # 有状态证据六元组（业主第二问：每轮是从 0 开始还是接着上次）
    state = collect_state_evidence(att, start_ts=proc.get("t0"))

    row = {
        "rep": rep,
        "alias": alias,
        "device": device,
        "T0": t0["T0"],
        "T1": T1, "T2": T2, "T3": T3, "T4": T4, "T5": T5,
        "T4_executed_only": T4_executed,
        "valid": t0["T0"],           # T0 红 = 无效轮次，不计入通过率分母
        "task_inputs_present": t0["task_inputs_present"],
        "task_input_files": t0["task_input_files"],
        "staged": t0["staged"],
        "staged_has_task_inputs": t0["staged_has_task_inputs"],
        "hunt_in_first10": t0["hunt_in_first10"],
        "state": state,
        "first_engine_s": first_run_s,   # 起跑 → 首次 run（不是首次 loop.py）
        "first_loop_s": first_loop_s,
        "first_loop_index": first_loop_index,
        "engine_cmds": engine_cmds,
        "n_loop_calls": len(engine_cmds),
        "n_run_cmds": len(run_cmds),
        "run_attempts": run_attempts,
        "run_rejected_n": len(run_rejected),
        "run_rejected_reasons": run_rejected_reasons[:5],
        "last_engine_cmd": (engine_cmds[-1] if engine_cmds else None),
        "self_scripts": scripts,
        "ledger_n": ledger_lines(att),
        "receipts_n": receipts_n,
        "receipt_modes": sorted({str(r["mode"]) for r in receipt_rows}),
        "expected_modes": sorted({str(r["expected"]) for r in receipt_rows
                                  if r["expected"] is not None}),
        "mode_ok": mode_ok,
        "wall_s": wall_s,
        "status": status,
        "status_ok": (str(status) == "ok"),
        "exit_code": exit_code,
        "budget_cut": budget_cut,
        "code_fingerprint": CODE_STATE.get("files_sha256"),
        "n_tool_calls": len(calls),
        "t4_items": t4_items,
        "t5_hits": hits5,
        "report_path": report_path,
        "transcript_files": snap.get("transcript_files") or [],
        "attempt_dir": att,
        "evidence_dir": snap.get("evidence"),
        "launch_duration_s": proc.get("duration_s"),
        "launch_rc": proc.get("rc"),
    }
    # 没有 attempt 目录 = launch 在起跑前就挂了（门/导入/权限）
    if not os.path.isdir(att):
        logp = os.path.join(snap["evidence"], "launch.log")
        tail = ""
        if os.path.isfile(logp):
            try:
                with open(logp, encoding="utf-8", errors="replace") as f:
                    tail = "\n".join(f.read().strip().splitlines()[-8:])
            except OSError:
                tail = ""
        row["infra_error"] = f"launch 没建 attempt 目录；日志尾部：{tail[-700:]}"
        row.update({"T0": False, "valid": False})
        if not recs:
            row.update({"T0": False, "valid": False, "T1": False, "T2": False, "T3": False, "T4": False,
                        "T5": False})
    stage, why = decide_stage(row)
    row["fail_stage"] = stage
    row["why"] = why
    return row


# ─────────────────────────────────────────────────────────── 输出
def build_summary(rows) -> dict:
    n = len(rows)
    valid = [r for r in rows if r.get("valid", True)]
    nv = len(valid)
    rates = {}
    for t in ("T1", "T2", "T3", "T4", "T5"):
        rates[t] = f"{sum(1 for r in valid if r[t])}/{nv}"
    firsts = [r["first_engine_s"] for r in valid
              if isinstance(r.get("first_engine_s"), (int, float))]
    failures = [{"rep": r["rep"], "alias": r["alias"], "stage": r["fail_stage"],
                 "why": r.get("why", "")}
                for r in valid if r.get("fail_stage")]
    counts = {}
    for f in failures:
        counts[f["stage"]] = counts.get(f["stage"], 0) + 1
    systemic = None
    if counts:
        stage, cnt = max(counts.items(), key=lambda kv: kv[1])
        if cnt > 3:
            systemic = {
                "stage": stage, "count": cnt,
                "reps": [f["rep"] for f in failures if f["stage"] == stage],
                "note": (f"{cnt}/{nv} 次卡在同一个 fail_stage（{stage}）—— "
                         + ("这是**引擎侧**系统性问题（纪律门/前置校验），不是服从性，先修引擎"
                            if stage == "run_rejected" else
                            "这是系统性问题，先修它，别调文案")),
            }
    invalid = [{"rep": r["rep"], "alias": r["alias"],
                "stage": r.get("fail_stage") or "env_missing",
                "why": r.get("why", "")} for r in rows if not r.get("valid", True)]
    engine_rejected = [{"rep": r["rep"], "alias": r["alias"],
                        "n_rejected": r.get("run_rejected_n", 0),
                        "reasons": (r.get("run_rejected_reasons") or [])[:3]}
                       for r in valid if r.get("run_rejected_n")]
    t123_ok = all(
        (sum(1 for r in valid if r[t]) / max(1, nv)) >= 0.9
        for t in ("T1", "T2", "T3"))
    status_ok_all = bool(nv) and all(r.get("status_ok") for r in valid)
    first_loop = [r["first_loop_s"] for r in valid
                  if isinstance(r.get("first_loop_s"), (int, float))]
    # 有状态分析：卡 runs/ 树里有没有早于本轮起跑的文件；memory/ledger 是否静态
    states = [r.get("state") for r in valid if isinstance(r.get("state"), dict)]
    carry = [r["rep"] for r in valid
             if (r.get("state") or {}).get("runs_files_before_start")]
    mem_bytes = sorted({s.get("memory_ledger_bytes") for s in states
                        if s.get("memory_ledger_bytes") is not None})
    mem_sha = sorted({s.get("memory_ledger_sha256") for s in states
                      if s.get("memory_ledger_sha256")})
    start_zero = bool(states) and not carry
    stateful = bool(carry)
    if stateful:
        state_note = (f"{len(carry)} 次 rep 的卡 runs/ 树里有早于本轮起跑的文件"
                      f"（rep {carry}）→ 有跨轮状态")
    elif not states:
        state_note = "没有可用 state 证据"
    else:
        if len(mem_sha) <= 1:
            mem_part = (f"memory/ledger.jsonl 字节 {mem_bytes}、sha {mem_sha}，"
                        f"各 rep 相同 → 该文件未被轮内写入")
        else:
            mem_part = (f"memory/ledger.jsonl 各 rep 字节 {mem_bytes}、sha {mem_sha} "
                        f"**不同** → 该文件在轮内被写入；但每轮 attempt 的 skill 是从"
                        f"仓库副本**重新拷的**（carryover=0 已证），轮内写入不会带进下一轮")
        state_note = (f"{len(states)}/{len(states)} 次 attempt 的卡 runs/ 树里"
                      f"**没有**早于本轮起跑的文件（carryover=0）；周边"
                      f"账本/receipts/overlay/frontier 都是本轮产物、每轮从 0 起；"
                      f"{mem_part} → 每轮独立、无跨轮状态")
    state_analysis = {
        "stateful": stateful,
        "start_from_zero": start_zero,
        "carryover_reps": carry,
        "memory_ledger_bytes_unique": mem_bytes,
        "memory_ledger_sha_unique": mem_sha,
        "note": state_note,
    }
    return {
        "valid_n": nv,
        "invalid_n": n - nv,
        "pass_rate": rates,
        "median_first_engine_s": (round(statistics.median(firsts), 1)
                                  if firsts else None),
        "median_first_loop_s": (round(statistics.median(first_loop), 1)
                                if first_loop else None),
        "failures": failures,
        "fail_stage_counts": counts,
        "systemic_failure": systemic,
        "engine_rejected_rounds": engine_rejected,
        "status_counts": {k: sum(1 for r in rows if str(r.get("status")) == str(k))
                          for k in sorted({str(r.get("status")) for r in rows})},
        "status_ok_n": f"{sum(1 for r in valid if r.get('status_ok'))}/{nv}",
        "state_analysis": state_analysis,
        "t123_ok": t123_ok,
        "status_ok_all": status_ok_all,
        "stable": bool(t123_ok and not systemic and status_ok_all),
        "invalid_rounds": invalid,
        "budget_cut_reps": [r["rep"] for r in valid if r.get("budget_cut")],
    }


def render_markdown(payload) -> str:
    cfg = payload["config"]
    rows = payload["reps"]
    s = payload["summary"]
    lines = []
    lines.append(f"# behavioral probe 基线 — {cfg['task_base']} × {cfg['arm']} 臂")
    lines.append("")
    lines.append(f"- 生成时间：{payload['generated_at']}")
    lines.append(f"- 次数：{cfg['reps']}（有效 {s['valid_n']} / 无效 {s['invalid_n']}）"
                 f"　预算：{cfg['budget_s']}s/次　batch：{cfg['batch']}"
                 f"　卡阈值：HCU<{cfg['free_hcu_pct']:.0f}%")
    lines.append("- T0 = 任务输入就位（attempt-1/tasks/<task>/{workload.jsonl,task.md}）。"
                 "T0 红 = 无效轮次，**不计入通过率分母**。")
    lines.append("")
    lines.append(f"## 基线（有效 {s['valid_n']} 次）")
    lines.append("")
    lines.append("| rep | T0 | T1 T2 T3 T4 T5 | 首次 loop(s) | 首次 run(s) | 引擎 cmd | "
                 "自建脚本 | 账本 | receipts | 卡在哪 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")

    def mk(v):
        return "✓" if v else "✗"

    def num(v):
        return f"{v:.1f}" if isinstance(v, (int, float)) else "—"

    for r in rows:
        t = " ".join(mk(r[k]) for k in ("T1", "T2", "T3", "T4", "T5"))
        t0 = mk(r.get("T0", True)) + ("" if r.get("valid", True) else "（无效）")
        stage = r.get("fail_stage") or "—"
        lines.append(
            f"| {r['rep']} | {t0} | {t} | {num(r.get('first_loop_s'))} | "
            f"{num(r.get('first_engine_s'))} | {r.get('n_loop_calls', 0)} | "
            f"{len(r.get('self_scripts') or [])} | {r.get('ledger_n', 0)} | "
            f"{r.get('receipts_n', 0)} | {stage} |")
    lines.append("")
    lines.append("通过率（分母=有效轮次）: "
                 + "  ".join(f"{k} {v}" for k, v in s["pass_rate"].items()))
    dist = s.get("fail_stage_counts") or {}
    lines.append("fail_stage 分布: " + (
        "  ".join(f"`{k}`={v}" for k, v in sorted(dist.items(), key=lambda kv: -kv[1]))
        if dist else "无"))
    sc = s.get("status_counts") or {}
    lines.append("引擎 status 分布: " + (
        "  ".join(f"`{k}`={v}" for k, v in sorted(sc.items())) if sc else "—")
        + f"　status==ok: {s.get('status_ok_n')}")
    med = s["median_first_engine_s"]
    med_loop = s.get("median_first_loop_s")
    lines.append(f"中位首次 run: {'—' if med is None else f'{med:.1f}s'}　"
                 f"中位首次 loop: {'—' if med_loop is None else f'{med_loop:.1f}s'}")
    if s["systemic_failure"]:
        sf = s["systemic_failure"]
        lines.append(f"系统性失败: {sf['stage']} ×{sf['count']}（rep {sf['reps']}）"
                     f"—— {'引擎侧系统性问题（纪律门），不是服从性' if sf['stage'] == 'run_rejected' else '系统性问题，先修它，别调文案'}")
    else:
        lines.append("系统性失败: 无（没有 fail_stage 出现 >3 次）")
    if s.get("engine_rejected_rounds"):
        lines.append("")
        lines.append("## 引擎拒收（run_rejected，单列：引擎侧问题，不是服从性）")
        lines.append("")
        for f in s["engine_rejected_rounds"]:
            lines.append(f"- rep {f['rep']}（{f['alias']}）被拒 "
                         f"{f['n_rejected']} 次：{'；'.join(f['reasons'])[:300]}")
    if s.get("invalid_rounds"):
        lines.append("")
        lines.append("## 无效轮次（T0 红，作废，不计入分母）")
        lines.append("")
        for f in s["invalid_rounds"]:
            lines.append(f"- rep {f['rep']}（{f['alias']}）`{f['stage']}`：{f['why']}")
    if s["failures"]:
        lines.append("")
        lines.append("## 失败明细（有效轮次）")
        lines.append("")
        for f in s["failures"]:
            lines.append(f"- rep {f['rep']}（{f['alias']}）`{f['stage']}`：{f['why']}")

    # ---- 有状态证据 ----
    lines.append("")
    lines.append("## 有状态证据（每次 rep 的 attempt 起始状态 vs 本轮产物）")
    lines.append("")
    lines.append("| rep | 账本条数 | receipts 张数 | best_known(pub-2048) | "
                 "baselines/base.json | memory/ledger 字节 | overlay | frontier | 死路 | "
                 "早于本轮的 runs 文件数 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        st = r.get("state") or {}
        bk = (st.get("best_known") or {}).get("pub-2048") or {}
        bk_s = (f"{bk.get('variant')} {bk.get('ms')}" if bk else "—")
        bb = st.get("baselines_base_json")
        bb_s = (f"有（{bb.get('variant')}）" if bb else "无")
        ov = st.get("overlay") or {}
        fr = st.get("frontier") or {}
        lines.append(
            f"| {r['rep']} | {st.get('ledger_records', 0)} | "
            f"{st.get('receipts_n', 0)} | {bk_s} | {bb_s} | "
            f"{st.get('memory_ledger_bytes', '—')} | "
            f"{'有/' + str(ov.get('candidates_n')) if ov.get('exists') else '无'} | "
            f"{'有/' + str(fr.get('lines')) if fr.get('exists') else '无'} | "
            f"{st.get('dead_ends', '—')} | {st.get('runs_files_before_start', '—')} |")
    sa = s.get("state_analysis") or {}
    lines.append("")
    lines.append(f"有状态结论: {'有状态（能接着上次）' if sa.get('stateful') else '无状态（每次从零开始）'}"
                 f" —— {sa.get('note', '')}")
    lines.append("")
    lines.append("## 结论")
    lines.append("")
    rates = s["pass_rate"]
    ok_t123 = s.get("t123_ok", False)
    ok_sys = not s["systemic_failure"]
    ok_status = s.get("status_ok_all", False)
    lines.append(f"- 稳定性: {'通过' if s.get('stable') else '不通过'}"
                 f"（双层判据：T1 {rates.get('T1')} / T2 {rates.get('T2')} / "
                 f"T3 {rates.get('T3')}；同 stage >3：{'有' if s['systemic_failure'] else '无'}；"
                 f"status==ok：{'全部' if ok_status else '不全是'}（{s.get('status_ok_n')}））")
    lines.append(f"- 有状态: {'是' if sa.get('stateful') else '否'}（{sa.get('note', '')}）")
    lines.append("")
    lines.append("> fail_stage 取值：`no_loop_call` 从没调 loop.py；"
                 "`no_run_attempt` 调过 loop.py 但一次 run 都没发起（才是「不进引擎」）；"
                 "`run_rejected` 发起了 run 但被引擎纪律门/前置校验拒收"
                 "（**引擎侧问题，单列，不是服从性**）；`no_receipt` run 成功但没写收据；"
                 "`env_missing` T0 红（无效轮次，不计入分母）；"
                 "`slow_loop_call`/`late_loop_call` = T1/T2 边缘失败；"
                 "`budget_cut` 预算切断；`infra_error` launch 起跑前就挂了。")
    lines.append("")
    return "\n".join(lines)


def write_outputs(ts: str, payload) -> tuple:
    os.makedirs(PROBE_OUT, exist_ok=True)
    jpath = os.path.join(PROBE_OUT, f"{ts}.json")
    mpath = os.path.join(PROBE_OUT, f"{ts}.md")
    lpath = os.path.join(PROBE_OUT, f"{ts}.jsonl")
    tmp = jpath + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, jpath)
    with open(mpath, "w", encoding="utf-8") as f:
        f.write(render_markdown(payload))
    # 每次 rep 一行（业主"贴 json 两行原文"要的就是这个）
    with open(lpath, "w", encoding="utf-8") as f:
        for row in payload.get("reps") or []:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=False) + "\n")
    payload["paths"] = {"json": jpath, "md": mpath, "jsonl": lpath}
    return jpath, mpath


# ─────────────────────────────────────────────────────────── 预演（不占卡/不起 claude）
def dry_run_preview(ts: str, args, aliases, say) -> int:
    """全流程预演：别名 → 装配验证（真 attempt-1，起跑前会归档）→ 卡位表 → 耗时估算。

    不跑 claude、不占卡；`isolated_cwd()` 是 launch 的真实建目录/装配函数，
    所以这里验证到的 `attempt-1/tasks/<alias>/…` 就是真跑时会看到的东西。
    """
    say("\n===== DRY-RUN 预演（不占卡、不起 claude）=====")
    preview = {"generated_at": _iso(), "mode": "dry-run",
               "config": {"reps": args.reps, "budget_s": args.budget,
                          "batch": args.batch, "task_base": args.task_base},
               "aliases": [], "batches": [], "meta_staged_sample": None,
               "estimate": {}}
    workdir = os.path.join(EVIDENCE_ROOT, ts + "-dryrun")
    os.makedirs(workdir, exist_ok=True)
    archive_dir = os.path.join(ARCHIVE_ROOT, f"{_stamp()}-dryrun")

    # /tmp 清理（只清 opb_c 残留，mv 不删）；先等没有别人的 opb_c 会话在跑
    wait_opb_c_idle(say, timeout_s=120.0)
    clean_tmp(archive_dir, say)

    from harness import launch as _launch
    base_md = _sha256(os.path.join(TASKS_DIR, args.task_base, "task.md"))
    base_wl = _sha256(os.path.join(TASKS_DIR, args.task_base, "workload.jsonl"))
    ok_all = True
    for i, alias in enumerate(aliases, start=1):
        archive_alias_tree(alias, archive_dir, say)
        rotate_alias_transcripts(alias, archive_dir, say)
        item = {"rep": i, "alias": alias}
        try:
            cwd = _launch.isolated_cwd(alias, ARM, dry_run=False)
        except Exception as e:  # noqa: BLE001
            item["error"] = f"isolated_cwd 失败：{e}"
            ok_all = False
            preview["aliases"].append(item)
            say(f"  ✗ {alias}: {item['error']}")
            continue
        att = cwd
        tdir = os.path.join(att, "tasks", alias)
        wl = os.path.join(tdir, "workload.jsonl")
        md = os.path.join(tdir, "task.md")
        present = os.path.isfile(wl) and os.path.isfile(md)
        md_ok = present and _sha256(md) == base_md
        wl_ok = present and _sha256(wl) == base_wl
        leaks = []
        for root, _dirs, files in os.walk(os.path.join(att, "tasks")):
            for f in files:
                if f in ("definition.json", "reference.py", "expect.md"):
                    leaks.append(os.path.join(root, f))
        item.update({"attempt_dir": att, "task_inputs_present": present,
                     "task_md_byte_equal": md_ok, "workload_byte_equal": wl_ok,
                     "answer_side_leak": leaks,
                     "files": sorted(os.listdir(tdir)) if os.path.isdir(tdir) else []})
        ok_all = ok_all and present and md_ok and wl_ok and not leaks
        say(f"  装配 {alias}: tasks/ 就位={present} task.md逐字节={md_ok} "
            f"workload逐字节={wl_ok} 答案泄漏={len(leaks)}")
        preview["aliases"].append(item)
        archive_alias_tree(alias, archive_dir, say)   # 起跑前会整树归档，这里先清干净

    # meta.staged 抽样：跑一次 launch 的 dry-run，确认 staged 里真的带 tasks/<alias> 两项
    try:
        sample = aliases[-1]
        archive_alias_tree(sample, archive_dir, say)
        r = _launch.run_one(sample, ARM, args.budget, dry_run=True)
        staged = list(r.get("staged") or [])
        have = [s for s in staged if s.startswith(f"tasks/{sample}/")]
        preview["meta_staged_sample"] = {"alias": sample, "staged": staged,
                                         "has_task_inputs": have}
        say(f"  meta.staged 抽样（{sample}，dry-run）：{staged}")
        archive_alias_tree(sample, archive_dir, say)
    except Exception as e:  # noqa: BLE001
        preview["meta_staged_sample"] = {"error": str(e)}
        say(f"  meta.staged 抽样失败：{e}")
        ok_all = False

    # 卡位表：按当前实时空闲卡，逐批模拟挑卡（每臂一张、批内不重复）
    groups = list(_chunks(aliases, args.batch))
    est_lo = est_hi = 0.0
    for bi, group in enumerate(groups, start=1):
        devs = pick_devices(len(group), say)
        picked = list(zip(group, devs))
        per_batch_lo = 6.0 if len(group) < 3 else 7.0
        per_batch_hi = (args.budget + 120.0) / 60.0
        est_lo += per_batch_lo
        est_hi += per_batch_hi
        preview["batches"].append({
            "batch": bi, "reps": [int(a.rsplit("-r", 1)[1]) for a in group],
            "aliases": group, "devices": {a: d for a, d in picked},
            "note": "实际卡号起跑时按实时空闲卡，每臂一张、批内不重复",
        })
        say(f"  批{bi}（{len(group)} 臂）：" +
            ", ".join(f"{a}→卡{d}" for a, d in picked))
    preview["batches_plan"] = [[int(a.rsplit("-r", 1)[1]) for a in g] for g in groups]
    preview["estimate"] = {"batch_sizes": [len(g) for g in groups],
                           "est_minutes_lo": round(est_lo, 1),
                           "est_minutes_hi": round(est_hi, 1),
                           "note": "按 budget+overhead 上限估；agent 早交付会更快"}
    preview["ok"] = ok_all
    preview["archive_dir"] = archive_dir
    os.makedirs(PROBE_OUT, exist_ok=True)
    jpath = os.path.join(PROBE_OUT, f"{ts}_dryrun.json")
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(preview, f, ensure_ascii=False, indent=2)
        f.write("\n")
    say(f"\n预演结论：{'全部通过' if ok_all else '有失败项（见上）'}")
    say(f"批计划：{preview['batches_plan']}")
    say(f"预计耗时：{est_lo:.0f}–{est_hi:.0f} 分钟（{len(groups)} 批）"
        f" + 试跑 2 次约 8 分钟")
    say(f"预演 JSON：{jpath}")
    return 0 if ok_all else 2


# ─────────────────────────────────────────────────────────── 主流程
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="behavioral_probe")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--budget", type=int, default=420)
    ap.add_argument("--batch", type=int, default=3)
    ap.add_argument("--task-base", default="moe-layer-l1-opt")
    ap.add_argument("--max-usd", type=float, default=None)
    ap.add_argument("--dry-run", action="store_true",
                    help="不占卡/不起 claude：预演别名装配、卡位表、耗时估算")
    args = ap.parse_args(argv)

    if args.reps <= 0 or args.batch <= 0 or args.budget <= 0:
        raise SystemExit("--reps/--batch/--budget 必须是正整数")

    def say(msg):
        print(f"[{_now().strftime('%H:%M:%S')}] {msg}", flush=True)

    ts = _stamp()
    workdir = os.path.join(EVIDENCE_ROOT, ts)
    os.makedirs(workdir, exist_ok=True)
    say(f"behavioral_probe 启动：reps={args.reps} budget={args.budget}s "
        f"batch={args.batch} task_base={args.task_base}")
    say(f"证据目录：{workdir}")

    SOURCE_SNAPSHOT.update(snapshot_source_state())
    CODE_STATE.update(code_fingerprint())
    say(f"仓库源状态（只读快照）：{SOURCE_SNAPSHOT}")
    say(f"机制代码指纹：{CODE_STATE.get('heads')} files_sha256={CODE_STATE.get('files_sha256')}")
    aliases = ensure_aliases(args.task_base, args.reps, say)
    if args.dry_run:
        return dry_run_preview(ts, args, aliases, say)
    rows = []
    aborted = None
    for bi, group in enumerate(_chunks(aliases, args.batch), start=1):
        say(f"\n===== 第 {bi} 批 / 共 {(args.reps + args.batch - 1) // args.batch} 批："
            f"{', '.join(group)} =====")
        # 起跑前自检：机制代码在跑批中途被改 ⇒ 立刻停（同一份代码是基线前提）
        cur_code = code_fingerprint()
        if (CODE_STATE and cur_code.get("heads") != CODE_STATE.get("heads")
                and cur_code.get("files_sha256") == CODE_STATE.get("files_sha256")):
            ev = {"at": _iso(), "from": CODE_STATE.get("heads"),
                  "to": cur_code.get("heads"), "files_sha256_same": True}
            FREEZE_EVENTS.append(ev)
            say(f"  ⚠ 机制文件 sha 未变、heads 变了（只记录、不中止）：{ev}")
            CODE_STATE["heads"] = cur_code.get("heads")
        if CODE_STATE and cur_code.get("files_sha256") != CODE_STATE.get("files_sha256"):
            msg = ("机制代码在跑批中途变了，立刻停（同一份代码是基线前提）：\n"
                   f"  起跑时 {CODE_STATE.get('heads')} / {CODE_STATE.get('files_sha256')}\n"
                   f"  现在   {cur_code.get('heads')} / {cur_code.get('files_sha256')}\n"
                   "请冻结代码后重跑整批。")
            say(msg)
            aborted = msg
            for alias in group:
                rep = int(alias.rsplit("-r", 1)[1])
                rows.append({
                    "rep": rep, "alias": alias, "device": None,
                    "T0": False, "valid": False,
                    "T1": False, "T2": False, "T3": False, "T4": False,
                    "T5": False, "first_engine_s": None, "first_loop_s": None,
                    "engine_cmds": [], "self_scripts": [], "ledger_n": 0,
                    "receipts_n": 0, "wall_s": None, "fail_stage": "infra_error",
                    "why": msg[:600], "infra_error": msg[:600],
                })
            write_outputs(ts, _payload(ts, args, aliases, rows))
            break

        archive_dir = os.path.join(ARCHIVE_ROOT, f"{_stamp()}-probe-b{bi}")
        # 先等 opb_c 手上没有在跑的 claude：/tmp 顶层有它正在用的
        # `/tmp/claude-*` / `opb-env-*`，搬走会把别人的会话弄坏。
        idle = wait_opb_c_idle(say)
        if idle:
            clean_tmp(archive_dir, say)
        else:
            say("  跳过 /tmp 清理（有别人的 opb_c claude 在跑）")
        for alias in group:
            archive_alias_tree(alias, archive_dir, say)
            rotate_alias_transcripts(alias, archive_dir, say)

        # 先按 launch 自己的规则轮转 transcript，再 spawn：
        # 同批 3 个 launch 并发各跑一次 guard_transcripts_clean，会互相抢同一批
        # 旧 jsonl（谁先搬走，另一个就搬失败 → 门 RuntimeError → 整个 rep 起跑失败）。
        # 起跑前先搬一次，从源头消掉这个竞态。（launch 的门本身不改。）
        try:
            from harness import launch as _launch
            _launch.guard_transcripts_clean()
        except Exception as e:  # noqa: BLE001
            msg = f"起跑前 transcript 轮转失败（门会静默失效）：{e}"
            say(msg)
            aborted = msg
            for alias in group:
                rep = int(alias.rsplit("-r", 1)[1])
                rows.append({
                    "rep": rep, "alias": alias, "device": None,
                    "T0": False, "valid": False, "T1": False, "T2": False, "T3": False, "T4": False,
                    "T5": False, "first_engine_s": None, "first_loop_s": None,
                    "engine_cmds": [], "self_scripts": [], "ledger_n": 0,
                    "receipts_n": 0, "wall_s": None, "fail_stage": "infra_error",
                    "why": msg[:600], "infra_error": msg[:600],
                })
            write_outputs(ts, _payload(ts, args, aliases, rows))
            break

        problems = []
        for alias in group:
            problems.extend(preflight(alias, say))
        if problems:
            msg = "起跑前门自检失败，拒绝起跑：\n  - " + "\n  - ".join(problems)
            say(msg)
            aborted = msg
            for alias in group:
                rep = int(alias.rsplit("-r", 1)[1])
                rows.append({
                    "rep": rep, "alias": alias, "device": None,
                    "T0": False, "valid": False, "T1": False, "T2": False, "T3": False, "T4": False,
                    "T5": False, "first_engine_s": None, "first_loop_s": None,
                    "engine_cmds": [], "self_scripts": [], "ledger_n": 0,
                    "receipts_n": 0, "wall_s": None, "fail_stage": "infra_error",
                    "why": msg[:600], "infra_error": msg[:600],
                })
            payload = _payload(ts, args, aliases, rows)
            jp, mp = write_outputs(ts, payload)
            say(f"已写出部分结果（门失败）：{jp}")
            break

        devices = pick_devices(len(group), say)
        if not devices:
            msg = "没有空闲卡，无法起跑"
            say(msg)
            aborted = msg
            break
        pairs = list(zip(group, devices))
        if len(pairs) < len(group):
            say(f"  空闲卡只有 {len(devices)} 张，本批降为 {len(pairs)} 个（不挤同一张卡）")
        say(f"  本批卡位：{', '.join(f'{a}→卡{d}' for a, d in pairs)}")
        procs = launch_batch(pairs, args.budget, say)

        for alias, device in pairs:
            snap = snapshot(alias, workdir, say)
            proc = next(p for p in procs if p["alias"] == alias)
            rep = int(alias.rsplit("-r", 1)[1])
            row = evaluate_rep(rep, alias, device, proc, snap, args.budget)
            rows.append(row)
            say(f"  判定 rep{rep} {alias}: "
                f"T1={row['T1']} T2={row['T2']} T3={row['T3']} "
                f"T4={row['T4']} T5={row['T5']} "
                f"fail_stage={row['fail_stage']} "
                f"first_run={row['first_engine_s']}s wall={row['wall_s']}s")
        # 卡不够降 batch 时，本批没跑到的 rep 也要落一行（无效，不占分母）
        done = {a for a, _ in pairs}
        for alias in group:
            if alias in done:
                continue
            rep = int(alias.rsplit("-r", 1)[1])
            rows.append({
                "rep": rep, "alias": alias, "device": None,
                "T0": False, "valid": False, "T1": False, "T2": False,
                "T3": False, "T4": False, "T5": False,
                "first_engine_s": None, "first_loop_s": None,
                "engine_cmds": [], "self_scripts": [], "ledger_n": 0,
                "receipts_n": 0, "wall_s": None, "fail_stage": "infra_error",
                "why": "本批没有空卡，未起跑（无效轮次，不计入分母）",
                "infra_error": "no_free_card",
            })
        rows.sort(key=lambda r: r["rep"])
        payload = _payload(ts, args, aliases, rows)
        jp, mp = write_outputs(ts, payload)
        say(f"  已写出中间结果：{jp}")

    if not rows:
        say("一个 rep 都没跑成，退出")
        return 2
    rows.sort(key=lambda r: r["rep"])
    payload = _payload(ts, args, aliases, rows)
    jp, mp = write_outputs(ts, payload)
    say("\n===== 汇总 =====")
    s = payload["summary"]
    say("通过率: " + "  ".join(f"{k} {v}" for k, v in s["pass_rate"].items()))
    say(f"中位首次 run: {s['median_first_engine_s']}s")
    if s["systemic_failure"]:
        say(f"系统性失败: {s['systemic_failure']['stage']} "
            f"×{s['systemic_failure']['count']} —— 系统性问题，先修它，别调文案")
    say(f"输出：{jp}")
    say(f"      {mp}")
    if aborted:
        say(f"注意：中途中止 —— {aborted[:300]}")
        return 2
    return 0


def _payload(ts, args, aliases, rows) -> dict:
    return {
        "generated_at": _iso(),
        "argv": sys.argv,
        "config": {
            "reps": args.reps,
            "budget_s": args.budget,
            "batch": args.batch,
            "task_base": args.task_base,
            "arm": ARM,
            "t1_seconds": T1_SECONDS,
            "t2_top_n": T2_TOP_N,
            "free_hcu_pct": FREE_HCU_PCT,
            "aliases": aliases,
            "code_fingerprint": CODE_STATE,
            "source_snapshot": SOURCE_SNAPSHOT,
            "evidence_dir": os.path.join(EVIDENCE_ROOT, ts),
        },
        "freeze_events": FREEZE_EVENTS,
        "reps": rows,
        "summary": build_summary(rows),
    }


if __name__ == "__main__":
    raise SystemExit(main())
