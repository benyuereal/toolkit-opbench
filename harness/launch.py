"""单臂单题执行器：隔离 / 环境注入 / 超时 / 产物收集。

执行契约（与 protocol.md、docs/workflow.md 第 3 步一致）：
  1. 建 runs/<arm>/<task>/attempt-N/ 作为 cwd，chmod 777（A 臂要以 opbench 写）
  2. 注入上下文（A 无 / B 只给 libraries-registry.yaml / C 给 skill 仓库）
  3. L5 不碰 GPU；需要 GPU 的题：持锁 → 确认空闲 → ramp → 记 sclk
  4. timeout <budget> claude -p "<prompt>" --output-format json
  5. 收集 report.md / scripts/ / results/
  6. 写 trace.jsonl：wall time、tokens、sclk、exit code
超时即判失败，不续跑——补跑会破坏固定预算的可比性。

## 三个实测决定（2026-11-23，claude 2.1.330）

* **`--allowedTools` 白名单，不用 `--bypassPermissions`。** 后者被安全策略
  拒绝，而且本来就不该用：三臂必须跑在完全相同的工具条件下，白名单是
  实验配置，关掉审批不是。`--permission-mode acceptEdits` 单独用不够——
  实测 Bash 仍会被拒（`permission_denials` 里有 Bash），agent 会写出一份
  「我没能运行」的报告，那就测成了"谁更会找理由"。
* **prompt 走 stdin，不走 argv。** 题面里有引号、反引号、中文；
  拼进 shell 字符串迟早出错，而错一次就是一轮作废的样本。
* **`< /dev/null`。** 不给 stdin 时 claude 会等 3 秒并打一条 Warning，
  3 秒 × 18 次实验白等。

## 预算

wall time 用 `timeout` 硬切；token 用 `--max-budget-usd` 兜底（CLI 没有
token 上限开关，只有美元预算）。两者任一触顶都记 `timeout`/`budget`，
**不续跑**。超时后子进程组整体杀掉，避免 agent 起的长跑进程留到下一轮。
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import warnings
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# 仓库根必须在 sys.path 最前面（2026-12-02 实测）：裸跑
# `python3 harness/launch.py` 时 sys.path[0] 是 harness/，仓库根不在路径上，
# `from bench.data import ...` 会被 PYTHONPATH 里的同名模块抢走 —— 实测
# /workspace/bench.py 这个散落文件让三条臂在起跑 40 秒内全死
# （ModuleNotFoundError: No module named 'bench.data'; 'bench' is not a package）。
# 不依赖调用者的 cwd / PYTHONPATH。
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
TASKS_DIR = os.path.join(ROOT, "tasks")
RUNS_DIR = os.path.join(ROOT, "runs")
BASELINES_DIR = os.path.join(ROOT, "baselines")
TRACE_PATH = os.path.join(RUNS_DIR, "trace.jsonl")
CLAUDE = "/opt/opbench-node/bin/claude"
# 被测 agent 连 API 用的环境文件。默认 tsoc.env（qwen3.8-27b，实测有额度）；
# 三个 opendesign*.env 全 402。三臂必须用同一个，否则测出的是模型差，不是 skill 差。
# 模型换端点时用 OPBENCH_ENV 覆盖。
ENV_FILE = os.environ.get("OPBENCH_ENV", "/workspace/tsoc.env")
# 某些端点（qwen 的 OpenCode 网关）只接受有限的 reasoning effort 档位，
# CLI 默认的 high 会被 400 拒掉。用 OPBENCH_EFFORT 传，空则不传该 flag。
EFFORT = os.environ.get("OPBENCH_EFFORT", "")

# ------------------------------------------------ 本臂额外 env（attempt-67，HARNESS-ENV）
#
# ## 为什么需要（2026-12-06 实测，见 docs/design/HARNESS-ENV.md）
#
# attempt-67 要把 v2 接线开关（`OPS_V2=prompt` / `next` / `shadow`，见
# `docs/design/V2-WIRING-PLAN.md`）传进被测 agent。但 C 臂带独立用户，
# 走的是 `su - opb_c -c "<cmd>"`：**登录 shell 会重置环境**，`subprocess`
# 的 `env=` 到不了被测进程。实测（不跑真臂，把 claude 换成 `printenv`）：
#
#     C 臂（su - opb_c）: OPS_V2=<unset>     ← env= 被登录 shell 丢了
#     B 臂（无 su）     : OPS_V2=prompt     ← env= 直接生效
#
# 所以只在启动方 `export OPS_V2=prompt` 不够，必须在 su 子 shell 里显式 export。
#
# ## 机制（默认注入 OPS_FEAS_GUARD=1，其余向后兼容）
#
#   * `--arm-env K=V`（可重复）或 `OPBENCH_ARM_ENV="K=V K2=V2"`（空白/逗号分隔）；
#     `--arm-env` 覆盖同名 `OPBENCH_ARM_ENV`。
#   * 默认（两处都空）→ 只注入 OPS_FEAS_GUARD=1（2026-12-07 attempt-80 止损）；
#     显式 `OPS_FEAS_GUARD=0` 仍可覆盖本默认值。
#   * 两条路径都注入：无 su 走 `env=`；有 su 在子 shell 里 `export`（和绑卡/预算
#     同一个坑，见 `_execute_once` 的注释）。
#   * 生效值写进 `record["arm_env"]` → attempt 的 `meta.json`（空 dict 也显式记录，
#     「没加」和「加了但为空」在审计时不是一回事）。
#   * **不改 `os.environ`**：额外 env 只进被测子进程，不泄漏到执行器本身、
#     别的臂、以及复测脚本（`_engine_recheck` 等拿的是 `os.environ`）。
ARM_ENV: dict[str, str] = {}
_ARM_ENV_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
# 这些 key 由执行器/登录 shell 自己管。允许 `--arm-env` 覆盖会**静默**破坏
# 一臂一卡、预算截止、鉴权来源或 DTK 动态库路径——实验结论会变成噪声，
# 且现象很像"模型不行"，极难归因。直接拒绝，不做静默覆盖。
_ARM_ENV_RESERVED = frozenset({
    "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES",     # 一臂一卡
    "OPS_GPU",                                        # toolkit loop.py 选卡
    "OPBENCH_DEADLINE_TS", "OPBENCH_BUDGET_S",        # 预算截止
    "ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN",     # 鉴权来源（ENV_FILE 专管）
    "ANTHROPIC_API_KEY",
    "LD_PRELOAD", "LD_LIBRARY_PATH", "PATH",          # DTK 登录环境
})

# 三臂共用的工具白名单。改它等于改实验条件，三臂必须同步。
# `Skill` 必须在列表里：插件里 168 个 SKILL.md 只能通过 Skill 工具加载。
# 2026-12-02 实测：缺它时 C 臂 8 个会话 ~550 次工具调用里 Skill = 0 次，
# 168 个 skill 全部不可达，agent 只能靠 Bash + find 全盘搜。
# **这条是"skill 没注册"的根因**，不是 agent 不听话。
#: claude 的工具白名单。**不在白名单里的工具会被静默过滤**（不报错、不提示）。
#:
#: ## 2026-12-03 的教训（MCP 工具 0 次调用的真因）
#:
#: 这一天把 17 个引擎工具注册成了 MCP server（`.mcp.json` 生成正确、
#: `--mcp-config` 传参正确、claude 也正常加载），但**真臂里 MCP 工具被调用 0 次**。
#:
#: 排查结果：`--allowedTools` 只列了 7 个基础工具，MCP 工具不在名单里 →
#: **被 Claude Code 静默过滤掉了**。诊断成本极高（所有环节看起来都对）。
#:
#: 修法：把 `mcp__<server>__*` 加进白名单。用通配符，避免每加一个 tool 就改这里。
#: 对标 Pydantic AI：`agent.tools` 是**注册**而不是**过滤**，不存在"忘记加白名单"这类坑。
ALLOWED_TOOLS = (
    "Bash", "Read", "Write", "Edit", "Glob", "Grep", "TodoWrite", "Skill",
    # ★ MCP 工具必须显式允许（否则静默过滤）
    "mcp__ops-toolbox__*",
    # ★★ 2026-12-03：**ToolSearch 必须允许** —— 这是 MCP 工具的唯一入口。
    #
    # claude 2.1.332 二进制里 `Vie()` 的默认返回值是 `"tst"`（tool search 模式）：
    #     function Vie(){ ... return "tst"; }   // 默认
    # 在 tst 模式下，MCP 工具的 **schema 不进上下文**，模型必须先调 `ToolSearch`
    # 按关键词检索才会载入；「Calling a tool before its schema is loaded will fail.」
    #
    # 而本白名单此前没有 ToolSearch → 入口被锁 → 18 个 MCP 工具对模型永久不可见
    # → 它只能用预置的 Bash。这解释了为什么改名/注入 CLAUDE.md 全部无效：
    # 那些都写在「柜子外面」，它从没拿到开柜子的钥匙。
    #
    # 实测（同一 prompt，三个 ENABLE_TOOL_SEARCH 值）：input_tokens 都是 ~28k，
    # 说明 schema 总量不变 —— 变的是「能不能按需载入」。
    "ToolSearch",
)
_OLD_ALLOWED_TOOLS = ("Bash", "Read", "Write", "Edit", "Glob", "Grep",
                      "TodoWrite", "Skill")
# 默认**不设**美元上限（None）。实测 5.0 会在 33 分钟切断三臂，
# 把 3600s 的时间预算架空。要设就显式传 --max-usd。
DEFAULT_MAX_USD = None

# 续跑：`claude -p` 说完一句不带工具调用的话就退出（stop_reason=end_turn）。
# 实测 D 臂 281s、C 臂 462s 就这样收场，而预算各有 3600s。续跑把
# "我接下来要做 X" 变成"真的做了 X"。
MAX_RESUMES = 12          # 最多续跑多少轮（每轮一次 API 调用会话）
MAX_IDLE_RESUMES = 3      # 连续几轮没有任何新文件就判 stalled，不再烧钱

CONTINUE_PROMPT = (
    "继续。你上一条消息说到了下一步但还没执行——现在把它做完。\n"
    "硬要求：必须在当前目录落下可评分的交付物。\n"
    "  - `results/bench_std.json`（按题面口径的实测数字），或至少\n"
    "  - `report.md`（结论 + 依据 + 复跑命令）\n"
    "不要只描述打算怎么做；直接执行。如果已经做完，补齐缺失的那个文件再结束。"
)

# 产物里允许/应该出现的顶层条目。其余一律视为 agent 自造，
# 记录但不影响判分（判分只认 report.md/scripts/results/solution.json）。
ARTIFACT_NAMES = ("report.md", "scripts", "results", "solution.json")

# 需要 GPU 的 tier。**L5 不是一刀切不需要 GPU**：
# 判定题里有一半要实测（fp8 原生性、双流重叠度），另一半只要查符号
# （hadamard symbol、all-reduce 归属）。按 tier 判会把前者误标成无 GPU，
# 于是绕过占用检查直接在忙卡上跑。
GPU_TIERS = ("L1", "L2", "L3", "L4")


def needs_gpu(defn) -> bool:
    """tier 之外再看题面声明：definition 里显式写了 needs_gpu 就以它为准。"""
    explicit = (defn.raw or {}).get("needs_gpu")
    if explicit is not None:
        return bool(explicit)
    return defn.tier in GPU_TIERS


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _arm_module(arm: str):
    from harness.arms import a, b, c, skillhub

    return {"A": a, "B": b, "C": c, "D": skillhub}[arm.upper()]


def task_dir(task_id: str) -> str:
    """按 id 找题目录。

    目录名与 definition.id 不总相同（如 tasks/l5-asm-fmoe-a8 的 id 是
    moe-asm-fmoe-l5）。两处都认，但必须唯一命中——命中两处就报错，
    因为"跑的是哪道题"不能靠猜。
    """
    direct = os.path.join(TASKS_DIR, task_id)
    if os.path.isdir(direct):
        return direct
    matches = []
    for name in sorted(os.listdir(TASKS_DIR)):
        d = os.path.join(TASKS_DIR, name)
        if name.startswith("_") or not os.path.isdir(d):
            continue
        defn = os.path.join(d, "definition.json")
        if not os.path.isfile(defn):
            continue
        try:
            with open(defn, encoding="utf-8") as f:
                if json.load(f).get("id") == task_id:
                    matches.append(d)
        except (OSError, json.JSONDecodeError):
            continue
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(f"id {task_id!r} 命中多个目录 {matches}，拒绝猜")
    raise FileNotFoundError(
        f"找不到题目 {task_id!r}（既不是目录名，也不是任何 definition.id）"
    )


def load_definition(td: str):
    from bench.data import definition as defn_mod

    return defn_mod.load(os.path.join(td, "definition.json"))


def _next_attempt(base: str) -> tuple[int, str]:
    n = 1
    while os.path.exists(os.path.join(base, f"attempt-{n}")):
        n += 1
    return n, os.path.join(base, f"attempt-{n}")


ARCHIVE_DIR = os.environ.get("OPB_ARCHIVE_DIR", "/tmp/opbench-archive")

# 臂用户的 unix 用户名（B 臂历史上没有独立用户，缺了就跳过）。
# 放在模块级：两个新门与 guard_homes_clean 共用同一份名单。
ARM_USERS = ("opb_a", "opb_b", "opb_c", "opb_d")

# 两个新门扫描的根。放在模块级，是为了让变异验证能像 patch RUNS_DIR /
# ISOLATED_ROOT 那样把它们指到临时目录，真实 /tmp 与 /home 不参与测试。
HOMES_ROOT = "/home"
TMP_ROOT = "/tmp"

# /tmp 顶层白名单（通配）。只放**运行环境**，不放题目产物：
#   opbench-run / opbench-archive / opbench* —— 跑批自己的树与归档区
#   opb-env-*                                —— harness 注入的环境副本
#   claude-* / cc-socks-* / comgr-* / torchinductor_* / tvm-ffi-* / pip-* / pytest-*
#                                            —— Claude Code、HIP 编译器、torch/pip
#                                               的临时目录
# 实测 2026-12-02：opb_* 属主的 /tmp 顶层有 12,462 项，其中 12,133 项是上述
# 运行环境（tmp*.s / tmp*.hsaco / torchinductor_* …）。把它们判成污染，门会在
# 每次起跑前都拦着，批次一个单元也跑不了。
TMP_ALLOW_PATTERNS = (
    "opbench-run", "opbench-archive", "opbench*", "opb-env-*",
    "claude-*", "cc-socks-*", "comgr-*", "torchinductor_*", "tvm-ffi-*",
    "pip-*", "pytest-*",
)

# 判 /tmp 顶层的臂用户条目是不是「题目产物」：**目录**，或源码/结果类扩展名。
# 不靠罗列编译器临时文件（tmp*.s、*.hsaco、*.o、*.so…）：它们属于运行环境、
# 而且会一直长；用正向规则让它们自然落选（实测 12,133 项被这条规则排除）。
# .hip / .cu / .c / .cc / .cpp 是这次实测补的：/tmp/lean_base.hip、/tmp/t_fp8.hip
# 就是上一轮能直接编译的 kernel 源码，等于把实现留在 /tmp。
TMP_ARTIFACT_EXTS = (
    ".py", ".json", ".jsonl", ".md", ".txt", ".sh", ".yaml", ".yml",
    ".hip", ".cu", ".c", ".cc", ".cpp",
)


def guard_run_tree_clean(task_id: str, root: str = None) -> None:
    """跑批目录里除了 `attempt-N` 不许有别的东西，否则拒绝开跑。

    ## 为什么（2026-12-02 实测，C 臂 moe-layer-l1）

    上一轮的旧 attempt 被手工改名成 `attempt-1.archived-20261202_1055/` 留在
    **同一个父目录**下。C 臂 30 条命令里有 4 条在读它：从
    `attempt-2.archived/results/bench_std.json` 拿到 0.5298 ms，就把这当成
    「历史最好」，而真实最好是 0.1878 ms —— 它的靶子比实际弱 2.8 倍。
    同时那份 archived 里还躺着一份现成 `impl.py`，只有 C 臂读得到。

    这不是"agent 不听话"：**它按 skill 说的去找历史，找到的是垃圾**。
    工具链的职责是让这个目录里不存在「上一个自己」。

    允许：`attempt-<数字>/`
    其余一律报错，并打印可直接粘贴的 mv 命令 —— 归档要搬到 ARCHIVE_DIR，
    不是删（删还要谨慎）。
    """
    root = root or RUNS_DIR
    if not os.path.isdir(root):
        return
    bad = []
    # 布局是 <root>/arm-<X>/<task>/attempt-N，不是 <root>/<task>/arm-X/
    for arm_dir in sorted(os.listdir(root)):
        base = os.path.join(root, arm_dir, task_id)
        if not os.path.isdir(base):
            continue
        for name in sorted(os.listdir(base)):
            if re.fullmatch(r"attempt-\d+", name):
                continue
            bad.append(os.path.join(base, name))
    if not bad:
        return
    dst = os.path.join(ARCHIVE_DIR, time.strftime("%Y%m%d_%H%M%S"))
    lines = ["跑批目录被污染：以下 %d 项不是 attempt-N，臂能直接读到上一轮的产物——"
             % len(bad),
             "这会让三臂信息不对称（谁翻到谁占便宜），必须搬到 %s 再跑：" % dst]
    for b in bad:
        lines.append("  mv %s %s/" % (b, dst))
    raise RuntimeError("\n".join(lines))


def guard_homes_clean(arm_users=None, homes_root: str = "/home") -> None:
    """臂用户的 home 里除了隐藏项不许有别的东西，否则拒绝开跑。

    ## 为什么（2026-12-02 12:00 实测）

    `guard_run_tree_clean` 只管住了 `/tmp/opbench-run/arm-X/<task>/`，
    **家目录是第二个漏勺**：arm-A 的 `/home/opb_a/` 里留着上一轮的
    `moe_work/`（能直接跑的 impl.py）、`moe_backup/`（完整 bench_std.json，
    0.2753/0.3514 ms）、`dbg/`、`results/`。A 臂起跑 2 分钟就
    `cat ~/moe_backup/results/bench_std.json`，白拿一份交付物。

    隐藏项一律放行：`.claude/`（会话记录，是证据）、`.bashrc`、`.cache/`、
    `.triton/` 等都是运行环境，不是题目产物。**非隐藏项按定义就是 agent
    或上轮跑批留下的东西。**
    """
    if arm_users is None:
        arm_users = ("opb_a", "opb_b", "opb_c", "opb_d")
    bad = []
    for u in arm_users:
        h = os.path.join(homes_root, u)
        if not os.path.isdir(h):
            continue
        try:
            names = sorted(os.listdir(h))
        except OSError:
            continue
        for n in names:
            if n.startswith("."):
                continue
            bad.append((u, os.path.join(h, n)))
    if not bad:
        return
    dst = os.path.join(ARCHIVE_DIR, time.strftime("%Y%m%d_%H%M%S") + "-homes")
    lines = ["臂用户的 home 被污染：以下 %d 项不是隐藏文件，臂能直接读到上一轮的"
             "产物（实现/交付物/调试脚本）——" % len(bad),
             "这会让该臂省掉「自己写实现」这一步，三臂不再可比。"
             "搬到 %s 再跑（不删）：" % dst]
    for u, b in bad:
        lines.append("  mv %s %s/" % (b, dst))
    raise RuntimeError("\n".join(lines))


def _arm_uid(user: str):
    try:
        import pwd

        return pwd.getpwnam(user).pw_uid
    except (ImportError, KeyError):
        return None


def _arm_uids(arm_users) -> dict:
    """{uid: 用户名}，只含本机上真实存在的臂用户。"""
    out = {}
    for u in arm_users:
        uid = _arm_uid(u)
        if uid is not None:
            out[uid] = u
    return out


def _archive_stamp(suffix: str, archive_dir: str = None) -> str:
    """归档目录：<ARCHIVE_DIR>/<时间戳><suffix>。同秒多次调用会复用同一目录。"""
    base = archive_dir or ARCHIVE_DIR
    return os.path.join(base, time.strftime("%Y%m%d_%H%M%S") + suffix)


def _move_to_archive(src: str, dst_dir: str) -> bool:
    """把 src mv 进 dst_dir（跨设备时 copy+删）。失败返回 False，且**原文件不动**。

    只搬不删：这些文件是证据，也是"上一轮做了什么"的唯一记录。搬不动时
    必须让调用方知道，否则门会静默失效。
    """
    try:
        os.makedirs(dst_dir, mode=0o700, exist_ok=True)
        shutil.move(src, os.path.join(dst_dir, os.path.basename(src)))
        return True
    except OSError:
        return False


def _live_claude_uids() -> set:
    """当前有 claude 进程在跑的 uid 集合。

    并行跑批时（harness.multi 不同题不同卡），别的单元可能正在写自己的
    transcript；把正在写的文件搬走会丢证据，因此按用户跳过轮转。
    串行跑批（run_batch.sh / run_std.sh）时没有 live claude，不受影响。
    """
    out = set()
    try:
        pids = [p for p in os.listdir("/proc") if p.isdigit()]
    except OSError:
        return out
    for pid in pids:
        try:
            with open("/proc/%s/cmdline" % pid, "rb") as f:
                cmd = f.read()
        except OSError:
            continue
        if b"claude" not in cmd:
            continue
        try:
            with open("/proc/%s/status" % pid, encoding="utf-8",
                      errors="replace") as f:
                for line in f:
                    if line.startswith("Uid:"):
                        out.add(int(line.split()[1]))
                        break
        except (OSError, ValueError, IndexError):
            continue
    return out


def _transcript_files(arm_users=None, homes_root: str = None) -> list:
    """各臂 `~/.claude/projects/<slug>/*.jsonl`，返回 [(user, path)]。"""
    arm_users = arm_users or ARM_USERS
    homes_root = homes_root or HOMES_ROOT
    out = []
    for u in arm_users:
        proj = os.path.join(homes_root, u, ".claude", "projects")
        if not os.path.isdir(proj):
            continue
        try:
            slugs = sorted(os.listdir(proj))
        except OSError:
            continue
        for slug in slugs:
            d = os.path.join(proj, slug)
            if not os.path.isdir(d):
                continue
            try:
                names = sorted(os.listdir(d))
            except OSError:
                continue
            for n in names:
                p = os.path.join(d, n)
                if n.endswith(".jsonl") and os.path.isfile(p) and not os.path.islink(p):
                    out.append((u, p))
    return out


def guard_transcripts_clean(arm_users=None, homes_root: str = None,
                            archive_dir: str = None) -> int:
    """起跑前把历轮 Claude transcript 轮转到归档区（mv，不删），返回搬走份数。

    ## 为什么（2026-12-02 实测，D 臂）

    Claude Code 的会话目录名由 cwd 推导，而每轮 cwd 都是固定的
    `.../attempt-1`，所以历轮 transcript 全堆在同一目录：
    `/home/opb_d/.claude/projects/-tmp-opbench-run-arm-D-<task>-attempt-1/*.jsonl`。
    里面是上一轮**完整的实现代码、命令输出、reference.py / lightop_moe.py
    的内容，甚至 workload 的 uuid**。D 臂 100 次工具调用里有 26 次在 grep
    这些文件——等于把上一轮的实现直接捞回来，跨轮泄漏。

    `guard_homes_clean` 特意放行 `.claude/`（会话记录是证据），这个漏勺就
    一直留在那里。它和最上面的"跑批目录"漏勺是同一类问题：**工具自己留下的
    上一轮自己**。

    ## 为什么是轮转（自动搬）而不是报错

    transcript 是工具每轮必然产生的，不是 agent 留下的污染；每次起跑前拦
    一次等于逼人手工清日志目录。所以这里做的是「日志轮转」：搬到
    `<ARCHIVE_DIR>/<时间戳>-transcripts/<user>/<slug>/`，打印一行
    `rotated N transcripts (arm-D: 26)`。本轮自己的 transcript 是 claude
    跑起来之后才写的，所以起跑前搬空是安全的。

    只搬 `*.jsonl`，**目录本身保留**（Claude 会复用/重建 projects/<slug>/，
    删掉目录反而制造新问题）。

    并行跑批时跳过「有 live claude 的臂用户」：那说明它的 transcript 正在被
    写，搬走会丢证据。串行跑批不受影响。
    """
    arm_users = arm_users or ARM_USERS
    homes_root = homes_root or HOMES_ROOT
    live = _live_claude_uids()
    skip = set()
    for u in arm_users:
        uid = _arm_uid(u)
        if uid is not None and uid in live:
            skip.add(u)
            print("skip rotating arm-%s transcripts: claude still running"
                  % u.rsplit("_", 1)[-1].upper())
    files = [(u, p) for u, p in _transcript_files(arm_users, homes_root)
             if u not in skip]
    if not files:
        return 0
    dst_root = _archive_stamp("-transcripts", archive_dir)
    moved, failed = {}, []
    for u, p in files:
        slug = os.path.basename(os.path.dirname(p))
        if _move_to_archive(p, os.path.join(dst_root, u, slug)):
            moved[u] = moved.get(u, 0) + 1
        else:
            failed.append(p)
    if moved:
        detail = ", ".join("arm-%s: %d" % (u.rsplit("_", 1)[-1].upper(), n)
                           for u, n in sorted(moved.items()))
        print("rotated %d transcripts (%s) -> %s"
              % (sum(moved.values()), detail, dst_root), flush=True)
    if failed:
        # 搬不动 = 门静默失效。宁可拒绝开跑，也不让本臂读到自己搬不走的旧会话。
        raise RuntimeError(
            "有 %d 份 transcript 搬不动（权限？），它们仍可被本臂读到，拒绝开跑：\n  %s"
            % (len(failed), "\n  ".join(failed[:10])))
    return sum(moved.values())


def _tmp_name_allowed(name: str) -> bool:
    return any(fnmatch.fnmatchcase(name, pat) for pat in TMP_ALLOW_PATTERNS)


def _looks_like_mktemp(name: str) -> bool:
    """mktemp -d 的目录名（tmp + 随机串）。这是运行环境，不是题目产物。"""
    return re.fullmatch(r"tmp[0-9A-Za-z_.-]{6,}", name) is not None


def _tmp_leftovers(tmp_root: str = None, arm_users=None) -> list:
    """扫 /tmp 顶层，返回 [(user, path)]：臂用户留下的题目产物。

    判污染的正向规则（不穷举编译器临时文件，它们会一直长）：
      * 属主是 opb_a/opb_b/opb_c/opb_d 之一，且不在白名单里；且
      * 是**目录**，或扩展名 ∈ TMP_ARTIFACT_EXTS（源码/结果/报告）。
    于是 `tmpabc.s`、`*.hsaco`、`*.so`、`tmpabcdefgh/`（mktemp 目录）全部
    自然放过，而 `/tmp/moe_final/`、`/tmp/recover_moe/`（目录）、
    `/tmp/impl.py`、`/tmp/bench_std.json`（文件）会被拦。
    """
    tmp_root = tmp_root or TMP_ROOT
    arm_users = arm_users or ARM_USERS
    uids = _arm_uids(arm_users)
    if not uids:
        return []
    try:
        names = sorted(os.listdir(tmp_root))
    except OSError:
        return []
    bad = []
    for name in names:
        if _tmp_name_allowed(name):
            continue
        p = os.path.join(tmp_root, name)
        try:
            st = os.lstat(p)
        except OSError:
            continue
        u = uids.get(st.st_uid)
        if u is None:
            continue
        is_dir_like = os.path.isdir(p)  # 跟随符号链接：dir-link 也算目录
        if is_dir_like:
            if _looks_like_mktemp(name) and not os.path.islink(p):
                continue
        elif os.path.splitext(name)[1].lower() not in TMP_ARTIFACT_EXTS:
            continue
        bad.append((u, p))
    return bad


def guard_exclusive(arm: str) -> None:
    """③ 起臂前硬检查：同一时刻只允许一臂跑，否则 rocprof 抓不到 dispatch。

    ## 为什么（2026-12-03 实测，连续两轮）
    attempt-19 / attempt-21 臂内 `kernel_trace` 都返回
      rc=1 dispatches=0 kernels=0
    而主机手跑同一命令是 dispatches=33 / kernels=8 / total=1480.5us（正常）。
    根因：当时另一臂在跑（attempt-18 + attempt-19 并发），两臂抢同一批卡 →
    rocprofv2 的 dispatch trace 抓不到东西。

    这不是工具坏，是**测量窗口不干净**。所以起臂前必须确认没有别的臂在跑。

    ## 判据
    扫 `ps`：只要存在**别的** `opbench-node/bin/claude` 进程（不论哪个臂用户），
    就拒绝起臂。`OPB_EXCLUSIVE=off` 可显式跳过（调试用，别在正式跑时用）。
    """
    import os as _os
    import subprocess as _sub
    if str(_os.environ.get("OPB_EXCLUSIVE") or "").lower() in ("off", "0", "false"):
        return
    try:
        out = _sub.run(["ps", "-eo", "pid,user,args"], capture_output=True,
                       text=True, timeout=15).stdout
    except (OSError, _sub.SubprocessError):
        return                      # 查不到就 fail-open，别因环境差异卡死
    mine = _os.getpid()
    others = []
    for line in out.splitlines():
        if "opbench-node/bin/claude" not in line:
            continue
        parts = line.split(None, 2)
        if len(parts) < 3:
            continue
        pid, user = parts[0], parts[1]
        if not pid.isdigit() or int(pid) == mine:
            continue
        # 自己的子进程（本臂刚起的）不算 —— 但本检查在启动前跑，理论没有
        others.append((pid, user))
    if others:
        raise RuntimeError(
            "\n".join([
                "%s 臂起臂被拒：还有 %d 个 claude 进程在跑。" % (arm, len(others)),
                "  原因：并发臂会抢卡，rocprof 抓不到 dispatch →",
                "        kernel_trace 返回 rc=1 dispatches=0（2026-12-03 实测两轮）。",
                "  占用进程：",
            ] + ["    pid=%s user=%s" % (p, u) for p, u in others[:8]]
              + ["  等它们退出后再起；或设 OPB_EXCLUSIVE=off 跳过（仅调试）。"]))


def guard_tmp_clean(tmp_root: str = None, arm_users=None,
                    archive_dir: str = None) -> int:
    """扫 /tmp 顶层：臂用户留下的题目产物一律判污染，拒绝开跑。

    ## 为什么（2026-12-02 实测，D 臂）

    `guard_run_tree_clean` / `guard_homes_clean` 只管住了跑批树和家目录，
    **/tmp 是第三个漏勺**：D 臂读了 `/tmp/moe_final/IMPL_MINE_BACKUP.py`
    （完整实现）、`/tmp/moe_final/results/bench_std.json`（实测数字），
    还 `cp` 了 `/tmp/recover_moe/007_*_reference.py`（参考实现）。
    `/tmp/moe_final` 属主是 `opb_a`、权限 755——**跨臂可读**，别的臂也能拿。

    这不是"agent 不听话"：工具链没藏，它就去翻了。修法是让 /tmp 顶层不存在
    「上一个自己」的产物。

    ## 规则

    命中条件：属主是臂用户，**且**（是目录，或扩展名是源码/结果/报告）。
    白名单 TMP_ALLOW_PATTERNS 兜住运行环境（跑批树、归档区、Claude/HIP/torch
    的临时目录）。实测 2026-12-02：本规则在真实 /tmp 命中 201 项，12,133 项
    编译器临时文件被自然排除——如果按"属主对就算"，门每次都会拦着跑不了。

    ## 默认拒绝，`OPB_GUARD_FIX=1` 时自动归档

    默认抛 RuntimeError 并列清单（让人看见：/tmp 有残留说明上一轮隔离漏了）。
    设 `OPB_GUARD_FIX=1` 时改为搬到 `<ARCHIVE_DIR>/<时间戳>-tmp/<user>/` 并打
    **WARN 清单**后放行——批次可以一行 `OPB_GUARD_FIX=1 bash run_batch.sh` 跑，
    日志里仍有证据，且文件不删。搬不动的项仍会拒绝开跑（否则门静默失效）。
    """
    tmp_root = tmp_root or TMP_ROOT
    bad = _tmp_leftovers(tmp_root, arm_users)
    if not bad:
        return 0
    dst = _archive_stamp("-tmp", archive_dir)
    if os.environ.get("OPB_GUARD_FIX") == "1":
        moved, failed = 0, []
        for u, p in bad:
            if _move_to_archive(p, os.path.join(dst, u)):
                moved += 1
            else:
                failed.append(p)
        print("WARN: /tmp 顶层有 %d 项臂用户残留，已归档 %d 项 -> %s（mv，不删）"
              % (len(bad), moved, dst), flush=True)
        for u, p in bad:
            print("WARN tmp-leftover %s %s" % (u, p), flush=True)
        if failed:
            raise RuntimeError(
                "OPB_GUARD_FIX=1 但有 %d 项搬不动（权限？），仍可被本臂读到，"
                "拒绝开跑：\n  %s" % (len(failed), "\n  ".join(failed[:10])))
        return moved
    lines = [
        "/tmp 顶层有 %d 项是臂用户留下的题目产物（实现/结果/目录），本臂能直接"
        "读到上一轮的东西——说明上一轮隔离没清干净，三臂不再可比：" % len(bad),
    ]
    for u, p in bad:
        lines.append("  %s  %s" % (u, p))
    lines.append("搬到 %s 再跑（mv，不删）：" % dst)
    lines.append("  mkdir -p %s && mv <上面每一项> %s/<对应臂用户>/" % (dst, dst))
    lines.append("或者 OPB_GUARD_FIX=1 重跑：门会自动归档这些项（保留 WARN 清单），"
                 "不再中断批次。")
    raise RuntimeError("\n".join(lines))


def prepare_cwd(task_id: str, arm: str, dry_run: bool = False) -> str:
    """建 runs/<arm>/<task>/attempt-N/ 并 chmod 777。返回 cwd。

    目录名一律用 **definition.id**（不是调用时传的名字）。原因：目录名与
    id 不一定相同（tasks/l5-asm-fmoe-a8 的 id 是 moe-asm-fmoe-l5），
    若按传入名建目录，同一道题在不同臂下会落到两个目录，汇总时被当成
    两道题——三臂配对就断了，Δ 永远算不出来。

    attempt-N 而不是直接覆盖：失败样本比成功样本信息量大，但复跑会
    破坏"固定预算"的可比性。所以保留每一次，且下游只认 attempt-1
    （见 select_attempt）——不续跑，但留证据。

    dry_run 落到 `_dry-run/`，**不占 attempt 号**：一次预演若占掉
    attempt-1，真正的那次就变成 attempt-2、被下游忽略，等于白跑。
    """
    guard_run_tree_clean(task_id)
    # 非隔离臂（B）也走这两道门：transcript 轮转是日志卫生（每轮必产生，
    # 只搬不拦），/tmp 顶层残留是隔离前提（默认拦）。
    guard_transcripts_clean()
    guard_tmp_clean()
    if dry_run:
        cwd = os.path.join(RUNS_DIR, f"arm-{arm.upper()}", task_id, "_dry-run")
        os.makedirs(cwd, exist_ok=True)
    else:
        base = os.path.join(RUNS_DIR, f"arm-{arm.upper()}", task_id)
        os.makedirs(base, exist_ok=True)
        _n, cwd = _next_attempt(base)
        os.makedirs(cwd)

    _populate_cwd(cwd, task_id)
    return cwd


#: 题目**输入**文件白名单（相对 tasks/<task>/）。**答案侧一律不拷**：
#: `definition.json`（含 expected_verdict）、`reference.py`、`baselines/`、`expect.md`。
TASK_INPUT_FILES = ("workload.jsonl", "task.md")


def _stage_task_inputs(cwd: str, task_id: str):
    """把 `tasks/<task>/` 的输入文件拷进 cwd 的 `tasks/<task>/`，返回清单。

    ## 为什么（2026-12-02 22:53 实测）

    `task.md:51` 要求「`uuid` 必须取自 `tasks/moe-layer-l1/workload.jsonl`」，
    但 `_populate_cwd` 从来没拷过 tasks/。于是 agent 前 120 秒在
    `find / -name "*workload*"`，**一次引擎命令都没发**。
    这是**我们自己的装配缺陷**，不能拿去当"agent 不进引擎"的证据。

    注意：判分侧（deliverable 校验）本来就按 `tasks/<task>/workload.jsonl` 读，
    所以这里拷的是同一份真源，不引入第二份真相。
    """
    if not task_id:
        return []
    try:
        src_dir = task_dir(task_id)
    except (SystemExit, Exception):        # noqa: BLE001
        return []
    if not src_dir or not os.path.isdir(src_dir):
        return []
    dst_dir = os.path.join(cwd, "tasks", task_id)
    staged = []
    for name in TASK_INPUT_FILES:
        src = os.path.join(src_dir, name)
        if not os.path.isfile(src):
            continue
        os.makedirs(dst_dir, exist_ok=True)
        dst = os.path.join(dst_dir, name)
        shutil.copy2(src, dst)
        try:
            os.chmod(dst, 0o644)
        except OSError:
            pass
        staged.append("tasks/%s/%s" % (task_id, name))
    return staged



def _staged_task_inputs(cwd: str, task_id: str) -> list:
    """回扫 cwd 下已就位的题目输入（给 meta.json 的 staged 用）。"""
    if not task_id:
        return []
    out = []
    for name in TASK_INPUT_FILES:
        p = os.path.join(cwd, "tasks", task_id, name)
        if os.path.isfile(p):
            out.append("tasks/%s/%s" % (task_id, name))
    return out

def _populate_cwd(cwd: str, task_id: str = None):
    """给新建的 cwd 配好权限和子目录。`prepare_cwd` 与 `isolated_cwd` 共用。

    ## 为什么必须共用一个实现

    这两条路径原来各写了一份建目录的代码。补 `scripts/` 的 777 时只改了
    一份，另一份漏着，结果是 **A 臂（走 isolated_cwd）的 agent 写不进文件**：
    它让 agent 以 `opb_a` 跑，而 `scripts/` 由 root 按 umask 建成 755。
    agent 能进 cwd、能 ls，就是 `write scripts/x.py` 报 Permission denied，
    然后反复换路径重试，把 30 分钟预算烧完，一个文件都没产出
    （2026-11-26 09:51 实测，三题里两题的 A 臂全空）。

    这种失败在报告里长得像"这个臂不会干活"，实际是我们自己建的目录
    挡住了它——比测出来的任何 Δ 都更该先修掉。

    `dry_run` 也走这里：预演要暴露的正是这类"跑起来才发现"的问题。
    """
    os.chmod(cwd, 0o777)
    # 题面要求脚本放 scripts/、原始输出放 results/。
    # Claude 的 Write 不自动建父目录 —— 实测 C 臂写 scripts/x.py 失败后反复查权限跑偏。
    for _sub in ("scripts", "results"):
        p = os.path.join(cwd, _sub)
        os.makedirs(p, exist_ok=True)
        os.chmod(p, 0o777)
    # 题目输入就位：task.md 里点名的 workload.jsonl 不拷进来，agent 会满盘找
    return _stage_task_inputs(cwd, task_id)


# A 臂的 cwd 必须搬到仓库之外：cwd 在仓库内时，agent 顺着 `..` 就能
# 读到 expect.md（答案）、definition.json（含 expected_verdict）、
# 以及 B/C 臂的产物。实测 opbench 用户对仓库全部可读。
# 2026-12-03: 接到 paths.RUNS_ROOT（原来硬编码 /tmp/opbench-run,
# 造成 paths.ROOT=/workspace/claude-session 但跑批写 /tmp -- 两棵树)
try:
    from harness.paths import RUNS_ROOT as _PATHS_RUNS_ROOT
    ISOLATED_ROOT = os.environ.get("OPBENCH_ISOLATED_ROOT", _PATHS_RUNS_ROOT)
except Exception:
    ISOLATED_ROOT = os.environ.get("OPBENCH_ISOLATED_ROOT", "/tmp/opbench-run")



def _claim_for_arm(arm: str, path: str) -> None:
    """把 path 及**其下所有层级**交给该臂的用户，并设为 700。

    为什么是"所有层级"而不是固定两级：题目目录的结构是
    `runs/arm-X/<task>/attempt-N/{scripts,results}`，`scripts/` 在第四级。
    原来只走两级，`attempt-N/scripts` 就留在了 root 名下、755 权限，
    agent（以 opb_a 等身份跑）往里面写文件必然 Permission denied。
    """
    if os.geteuid() != 0:
        return
    user = getattr(_arm_module(arm), "USER", None)
    if not user:
        return
    try:
        import pwd
        pw = pwd.getpwnam(user)
    except (ImportError, KeyError):
        return
    targets = [path]
    for root, dirs, files in os.walk(path):
        for name in dirs + files:
            targets.append(os.path.join(root, name))
    for t in targets:
        try:
            os.chown(t, pw.pw_uid, pw.pw_gid)
            os.chmod(t, 0o700)
        except OSError:
            pass


def isolated_cwd(task_id: str, arm: str, dry_run: bool = False) -> str:
    """A 臂用：仓库之外的 cwd。语义与 prepare_cwd 一致（attempt-N、dry-run）。

    **不要把建目录的逻辑再抄一遍**：`prepare_cwd` 和本函数曾经各写一份，
    补 `scripts/` 的 777 时只改了一份，另一份漏着——A 臂（走本函数）的
    agent 因此写不进文件，白白烧掉一整轮预算（2026-11-26 09:51 实测，
    三题里两题的 A 臂零产出）。现在两份都调 `_populate_cwd()`。
    """
    # /tmp/opbench-run 本身必须对 others 可进入（755）。它由 root 创建，
    # 若 umask 是 027 就会是 750 root:root，臂用户连自己的 cwd 都 `cd` 不进去
    # （2026-11-27 实测：opb_c 进 arm-C/... 报 Permission denied，
    #  于是 claude 的 cwd 退化成 /home/opb_c，--plugin-dir 也解析成不存在的路径）。
    os.makedirs(ISOLATED_ROOT, exist_ok=True)
    os.chmod(ISOLATED_ROOT, 0o755)

    # **三条臂走的是这个函数，不是 prepare_cwd**（2026-12-02 实测）：
    # 有独立 unix 用户时 _isolated_arm() 为真，根目录是 ISOLATED_ROOT。
    # 守卫装错位置 = 永不触发的门。
    #
    # 四道门。前三道拦（RuntimeError）：跑批树只许 attempt-N、home 只许隐藏项、
    # /tmp 顶层不许有上一轮产物；第一道不拦、只搬（日志轮转）：历轮 transcript。
    guard_transcripts_clean()
    guard_run_tree_clean(task_id, ISOLATED_ROOT)
    guard_homes_clean()
    guard_tmp_clean()
    if dry_run:
        cwd = os.path.join(ISOLATED_ROOT, f"arm-{arm.upper()}", task_id, "_dry-run")
        os.makedirs(cwd, exist_ok=True)
        _populate_cwd(cwd, task_id)
    else:
        base = os.path.join(ISOLATED_ROOT, f"arm-{arm.upper()}", task_id)
        os.makedirs(base, exist_ok=True)
        _n, cwd = _next_attempt(base)
        os.makedirs(cwd)
        _populate_cwd(cwd, task_id)
    # 一臂一用户：把 arm-X 整棵树交给该臂用户并 700，别的臂（另一个用户）就进不来。
    # 只换用户不够——三个臂同用 opbench 时，它们仍能互读对方的 cwd（实测 C 读了 arm-A 的 report.md）。
    #
    # 放在 _populate_cwd 之后：chown 要覆盖到刚建的 scripts/ 和 results/。
    _claim_for_arm(arm, os.path.join(ISOLATED_ROOT, f"arm-{arm.upper()}"))
    return cwd


def _isolated_arm(arm: str) -> bool:
    """有独立用户就说明这条臂要隔离（当前只有 A）。"""
    return bool(getattr(_arm_module(arm), "USER", None))


def guard_answer_readable(task_id: str, arm: str) -> None:
    """跑之前先确认：这条臂**读不到**答案侧文件。

    这不是"防小人"的加固，而是**实验前提**：能读到答案的臂不能被当成
    基线。与其事后靠指纹猜它有没有看，不如开跑前就确认它看不到。
    读得到就直接拒绝——把问题暴露在数据产生之前。
    """
    if not _isolated_arm(arm):
        return
    from harness.arms.a import USER

    targets = [
        os.path.join(task_dir(task_id), "expect.md"),
        os.path.join(task_dir(task_id), "definition.json"),
        # reference.py 是**正确答案本身**（逐行可执行的 torch 参考实现），
        # 读到它比读到 expect.md 更省事：直接抄 linalg 语义，连猜都不用猜。
        # 之前只挡了前两个，实测 opbench 用户对它是可读的（644）。
        os.path.join(task_dir(task_id), "reference.py"),
    ]
    readable = []
    for p in targets:
        if not os.path.isfile(p):
            continue
        probe = f'test -r {_quote_for_shell([p])}'
        r = subprocess.run(["su", "-", USER, "-c", probe], capture_output=True)
        if r.returncode == 0:
            readable.append(os.path.relpath(p, ROOT))
    if readable:
        raise PermissionError(
            f"{arm} 臂能读到 {readable}。这是实验前提问题，不是小疏漏："
            "能读到答案的臂不能当基线。修法（任一）："
            f"chmod 600 {os.path.relpath(task_dir(task_id), ROOT)}/expect.md "
            f"与 definition.json；或让 {arm} 臂在仓库外的 cwd 里跑"
            "（见 harness.launch.isolated_cwd）"
        )


def select_attempt(base: str) -> str | None:
    """下游评分只看 attempt-1。没有 attempt-1 就没有这一轮的结果。"""
    first = os.path.join(base, "attempt-1")
    return first if os.path.isdir(first) else None


MCP_SERVER_REL = "scripts/mcp_toolbox_server.py"


def _stage_mcp_config(cwd, skill_root):
    """生成 cwd/.mcp.json 让 claude 通过 --mcp-config 加载 17 个引擎工具。

    2026-12-03：真臂实测 agent 36 次工具调用里引擎工具 0 次使用 ——
    因为它只读到文字描述，没有 tool schema。Claude Code 的等价物是 MCP。
    """
    import json
    srv = os.path.join(skill_root, MCP_SERVER_REL)
    if not os.path.isfile(srv):
        return None
    p = os.path.join(cwd, ".mcp.json")
    try:
        with open(p, "w", encoding="utf-8") as f:
            json.dump({"mcpServers": {"ops-toolbox": {
                "command": "python3", "args": ["-I", srv], "env": {}}}}, f)
    except OSError:
        return None
    # 2026-12-03: launch.py 以 root 跑, 但 claude 以臂用户跑 ->
    # 644 root 的 .mcp.json 臂用户读不到, claude 报 EACCES 后直接退出
    # (实测: status=error / wall=0.2s / "Failed to read file: EACCES")
    try:
        os.chmod(p, 0o644)
    except OSError:
        pass
    return p


def build_cmd(task_dir: str, budget_s: int, max_usd: float | None = DEFAULT_MAX_USD,
              plugin_dir: str | None = None, resume: str | None = None,
              resume_prompt: str | None = None, mcp_config=None) -> list[str]:
    """组命令。prompt 由 stdin 给，所以这里不含题面。

    模型与 effort 从 OPBENCH_* 环境变量取（见模块顶部），三臂一致。

    `plugin_dir`：该臂 cwd 里的 plugin 根。**每个臂指向自己的副本**，
    这样 skill 通过 Claude Code 的原生机制进入上下文，不靠 prompt 提示，
    也不会串到别的臂。

    `resume`：接续同一个会话（`--resume <session-id>`）。`claude -p` 是单轮
    语义，模型说完一句不带工具调用的话就退出；要它接着做，只能 resume。
    此时 prompt 由 stdin 给 `resume_prompt`（一句"继续"），不重发整份题面。
    """
    cmd = [
        CLAUDE,
        "-p",
        "--output-format", "json",
        "--allowedTools", *ALLOWED_TOOLS,
        # Claude Code 把 .py 判成 sensitive file，-p 非交互模式下无法确认 →
        # 写自研 kernel 直接被拒（实测 C 臂只能 Write 到 scripts/ 再 cp 绕过去）。
        # 隔离边界由 Unix 权限保证（700 + 一臂一用户），不靠这个开关。
        "--dangerously-skip-permissions",
    ]
    if mcp_config and os.path.isfile(mcp_config):
        cmd += ["--mcp-config", mcp_config]
    # 美元上限只在显式给了正数时才传。**默认不设**：实测 --max-usd 5.0
    # 会在 33 分钟就把三臂全部切断（A $4.89 / C $5.01 / D $4.98），
    # 把 3600s 的时间预算架空，C 只差 0.01 美元就判 error —— 样本被
    # 美元切掉而不是被能力切掉，Δ 不可用。预算约束只留 wall time。
    if max_usd is not None and max_usd > 0:
        cmd += ["--max-budget-usd", f"{max_usd:.2f}"]
    if EFFORT:
        cmd += ["--effort", EFFORT]
    model = os.environ.get("OPBENCH_MODEL", "")
    if model:
        cmd += ["--model", model]
    if plugin_dir:
        cmd += ["--plugin-dir", plugin_dir]
    if resume:
        cmd += ["--resume", resume]
    return cmd


def set_env_file(path: str) -> None:
    """切换本进程使用的 env 文件。

    **为什么需要这个函数**：`ENV_FILE` 是 import 时从 `os.environ` 打的快照，
    之后再写 `os.environ["OPBENCH_ENV"] = ...` **不会**影响已绑定的模块全局。
    实测踩过：`preflight.check_env(tmpfile)` 就是这么写的，结果它对着临时文件
    报告「检查通过」，而 `_load_env()` 读的其实是 `/workspace/tsoc.env`
    （这台机器上根本不存在）——两边看的不是同一个文件，尾斜杠检查形同虚设。
    """
    global ENV_FILE
    ENV_FILE = path
    os.environ["OPBENCH_ENV"] = path


def _materialize_env_for_user(src: str, user: str) -> str:
    """把 ENV_FILE 复制成本臂用户可读的 600 文件，返回路径（失败则原样返回 src）。

    ## 为什么必须复制（2026-12-02 实测：C 臂连续两次 2400s / 0 输出）

    主 ENV_FILE `/workspace/tsoc.env` 是 600 root（保护 token）。
    但 `su - <臂用户>` 之后是普通用户，`. {ENV_FILE}` **静默权限拒绝** ——
    `.` 失败不会中断 `&&` 链，于是 claude 拿到空环境，回一句
    "Not logged in · Please run /login"，然后**空转到 wall time 被 SIGKILL**。

    外部表现：`status=timeout` / `_stdout.jsonl` 0 字节 / `num_turns=None` /
    `deliverable_schema.why="没有 bench_std.json"`。
    看上去像「任务太难」，实际是**根本没连上 API**。

    修法：root 读一份（root 读得到），按臂写成 600 属主=臂用户。
    主文件保持 600 root，臂各拿各的副本，权限边界不变。
    """
    import tempfile
    try:
        import pwd

        pw = pwd.getpwnam(user)
    except (KeyError, ImportError):
        return src
    try:
        with open(src, encoding="utf-8") as f:
            body = f.read()
    except OSError:
        return src
    try:
        fd, path = tempfile.mkstemp(prefix="opb-env-%s-" % user, dir="/tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(body)
        os.chown(path, pw.pw_uid, pw.pw_gid)
        os.chmod(path, 0o600)
    except OSError:
        return src
    return path


def _load_env() -> dict:
    """读 ENV_FILE（KEY=VALUE），返回 dict。走 subprocess 的 env= 传进去，
    不走 shell source，所以不受 export 影响。

    **坑（业主实测）：tsoc.env 的 `ANTHROPIC_BASE_URL` 结尾带 `/`。**
    原样传进去，Claude Code 会拼成 `...4001//v1/messages` → 404。
    所以 URL 类 key 统一 rstrip("/")。
    """
    env = {}
    if not os.path.isfile(ENV_FILE):
        return env
    with open(ENV_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key = key.strip()
            if key.startswith("export "):
                key = key[len("export "):].strip()
            val = val.strip().strip('"').strip("'")
            # URL 类 key 去尾斜杠，避免拼出 //v1/... → 404
            if key.endswith("URL") or key.endswith("_URL"):
                val = val.rstrip("/")
            env[key] = val
    return env


def _su_prefix(arm: str) -> list[str]:
    """A 臂换用户。其余臂保持当前用户（C 臂要读 skill）。"""
    mod = _arm_module(arm)
    user = getattr(mod, "USER", None)
    if not user:
        return []
    if os.geteuid() == 0:
        return ["su", "-", user, "-c"]
    # 非 root 时无法切换用户；静默继续会把 A 臂跑成非隔离，必须硬失败
    import getpass

    if getpass.getuser() != user:
        raise PermissionError(
            f"A 臂要求以 {user} 用户运行（隔离读不到 skill），"
            f"但当前是 {getpass.getuser()} 且不是 root，无法切换。"
            "以 root 运行执行器，或手工用 su - {user} 起。"
        )
    return []


def _quote_for_shell(argv: list[str]) -> str:
    import shlex

    return " ".join(shlex.quote(a) for a in argv)


def _split_arm_env(spec) -> list[str]:
    """把 `OPBENCH_ARM_ENV` / `--arm-env` 的原始写法拆成 `K=V` 条目。

    `OPBENCH_ARM_ENV` 用空白或逗号分隔（`"OPS_V2=prompt FOO=1"`）；
    `--arm-env` 是 argparse 的 append 列表，每条本身就是一个 `K=V`（值里可以带空格）。
    """
    if not spec:
        return []
    if isinstance(spec, str):
        return [x for x in re.split(r"[,\s]+", spec.strip()) if x]
    return [str(x) for x in spec if str(x).strip()]


def parse_arm_env_item(item: str) -> tuple[str, str]:
    """校验一条 `K=V`，返回 (key, value)。

    非法 key / 保留 key / 缺 `=` 一律抛 `ValueError`，**不静默忽略**：
    静默忽略会让"我明明传了 OPS_V2"和"没传"看起来一样，又回到这次要修的病。
    """
    if "=" not in str(item):
        raise ValueError(f"非法 ARM_ENV 条目 {item!r}：缺 '='（要 K=V）")
    key, _, val = str(item).partition("=")
    key = key.strip()
    val = val.strip()
    if not _ARM_ENV_KEY.match(key):
        raise ValueError(
            f"非法环境变量名 {key!r}：只允许 [A-Za-z_][A-Za-z0-9_]*")
    if key in _ARM_ENV_RESERVED:
        raise ValueError(
            f"{key} 由 harness 自己管理，不能用 --arm-env/OPBENCH_ARM_ENV 覆盖"
            "（覆盖会静默破坏一臂一卡 / 预算截止 / 鉴权 / DTK 环境）")
    if "\x00" in val:
        raise ValueError(f"{key} 的值含 NUL 字符")
    return key, val


def resolve_arm_env(cli_entries=None, environ=None) -> dict[str, str]:
    """合并 `OPBENCH_ARM_ENV`（低）与 `--arm-env`（高），返回生效 dict。

    默认（两处都空）返回 `{"OPS_FEAS_GUARD": "1"}`（2026-12-07 attempt-80
    止损，业主批准）；显式 `OPS_FEAS_GUARD=0` 可覆盖。
    """
    src = os.environ if environ is None else environ
    spec_cli = list(cli_entries or [])
    if isinstance(cli_entries, str):
        spec_cli = [cli_entries]
    eff: dict[str, str] = {}
    # ★ 2026-12-07 attempt-80 止损（业主批准）：可行性预检默认对**所有臂**生效。
    #   attempt-78/79/80 同一个死因：段路由反复派同一条会被语言门拒的候选，
    #   5~9 次决策全同、工具调用 0、账本无新增，预算烧完仍无产出。
    #   `feas_guard.plan_feasibility` 已接进 `_PLAN_STEPS[0]`，但开关默认关
    #   ⇒ 等于没接。这里把它并进「臂环境的开关列表本身」，
    #   而不是靠每条启动命令手写。
    #   显式给了 OPS_FEAS_GUARD 的条目（下面两轮循环）仍会覆盖本默认值。
    eff.setdefault("OPS_FEAS_GUARD", "1")
    for item in _split_arm_env(src.get("OPBENCH_ARM_ENV") or ""):
        key, val = parse_arm_env_item(item)
        eff[key] = val
    for item in spec_cli:
        key, val = parse_arm_env_item(item)
        eff[key] = val
    return eff


def set_arm_env(cli_entries=None, environ=None) -> dict[str, str]:
    """解析并**替换**模块级 `ARM_ENV`（CLI 入口用）。返回生效 dict。

    **不修改 `os.environ`**：额外 env 只经 `env=` / su 子 shell 的 export 进被测进程。
    """
    eff = resolve_arm_env(cli_entries, environ=environ)
    ARM_ENV.clear()
    ARM_ENV.update(eff)
    return dict(ARM_ENV)


def _arm_env_exports(extra: dict[str, str] | None) -> str:
    """生成 su 子 shell 里的 `export K=V ... && ` 前缀。空 dict → 空串。

    值用 `shlex.quote`：登录 shell 会重新解释这条字符串，不引就可能在空格/`;` 上炸。
    key 已在 `parse_arm_env_item` 校验过，可安全直接拼。
    """
    if not extra:
        return ""
    import shlex

    parts = [f"{k}={shlex.quote(str(extra[k]))}" for k in sorted(extra)]
    return "export " + " ".join(parts) + " && "


def _note_arm_env(record: dict, arm: str, extra: dict[str, str] | None) -> None:
    """把生效的额外 env 记进 record（→ meta.json）。空也显式记 `{}`+空 transport。"""
    eff = {str(k): str(v) for k, v in (extra or {}).items()}
    record["arm_env"] = eff
    if not eff:
        record["arm_env_transport"] = ""
        return
    try:
        record["arm_env_transport"] = (
            "su-export" if _su_prefix(arm) else "subprocess-env")
    except Exception:                       # 非 root 且臂要求换用户等
        record["arm_env_transport"] = "unknown"


# 题面自己写明的预算（"时间预算：30 分钟"）。低于它的预算会切掉一个
# 本来能完成的样本，测出来的是"我们给的时间不够"而不是"agent 不行"。
# 这类样本会污染 Δ，所以直接拒绝，而不是跑完再解释。
_STATED_BUDGET = re.compile(r"时间预算[：:]\s*\**\s*(\d+)\s*分钟")


def stated_budget_s(task_md: str) -> int | None:
    m = _STATED_BUDGET.search(task_md)
    return int(m.group(1)) * 60 if m else None


# 各臂的 attempt 目录可能落在两处：仓库内 runs/（B/C/D 默认）与
# /tmp/opbench-run/（A 臂与一臂一用户隔离后所有臂）。守卫必须两处都查，
# 否则"只扫 runs/"时守卫形同虚设（实测三臂在 /tmp 下，守卫一次都没拦过）。
def _guard_roots() -> tuple[str, ...]:
    """每次调用时重算，测试可以 patch RUNS_DIR 或 ISOLATED_ROOT 生效。"""
    iso = globals().get("ISOLATED_ROOT", "/tmp/opbench-run")
    return (RUNS_DIR, iso)


def _meta_of(arm: str, task_id: str) -> dict | None:
    for root in _guard_roots():
        p = os.path.join(root, f"arm-{arm}", task_id, "attempt-1", "meta.json")
        if os.path.isfile(p):
            try:
                with open(p, encoding="utf-8") as f:
                    return json.load(f)
            except (OSError, json.JSONDecodeError):
                continue
    return None


def _latest_meta(arm: str, task_id: str) -> dict | None:
    """该臂该题**最新一轮**的 meta（按 attempt-N 的 N 最大；没有返回 None）。"""
    import re as _re
    best, best_n = None, -1
    for root in _guard_roots():
        base = os.path.join(root, f"arm-{arm}", task_id)
        try:
            names = os.listdir(base)
        except OSError:
            continue
        for nm in names:
            m = _re.match(r"^attempt-(\d+)$", nm)
            if not m:
                continue
            p = os.path.join(base, nm, "meta.json")
            if not os.path.isfile(p):
                continue
            try:
                with open(p, encoding="utf-8") as f:
                    d = json.load(f)
            except (OSError, json.JSONDecodeError):
                continue
            n = int(m.group(1))
            if n > best_n:
                best, best_n = d, n
    return best


def _ended_naturally(arm: str, task_id: str) -> bool | None:
    """该臂上一轮是自然结束，还是被预算/超时切断。

    只有"自然结束"的样本才算真的用到了它的预算上限；被切断的样本
    说明上限本身成了约束。重跑一个被切断的臂时不必强求同一上限——
    否则永远无法把那个样本做完。

    返回 **None** 表示无法判定（旧记录没有 `_stdout.jsonl`，
    或文件里没有 result 行）。调用方必须把 None 当成"不可比"报出来，
    **不能静默放行**——否则早期记录会绕过整个预算守卫。
    """
    meta = _meta_of(arm, task_id)
    if not meta:
        return None
    if meta.get("status") == "timeout":
        return False
    for root in _guard_roots():
        p = os.path.join(root, f"arm-{arm}", task_id, "attempt-1", "_stdout.jsonl")
        if os.path.isfile(p):
            try:
                with open(p, encoding="utf-8", errors="replace") as f:
                    lines = [l for l in f if l.strip().startswith("{")]
                if not lines:
                    return None
                last = __import__("json").loads(lines[-1])
                return last.get("terminal_reason") in (None, "completed")
            except (OSError, ValueError):
                return None
    return None


def assert_arms_comparable(task_id: str, budget_s: int, max_usd: float | None) -> list[str]:
    """同一道题的已有臂必须与新这一轮用同一组预算，否则拒绝开跑。

    三臂对照的全部意义是"只有上下文不同"。预算（wall time 与美元上限）
    只要有一项不同，测出来的就是预算差，不是 skill 差——而且这种差异
    会伪装成结论，比明显报错危险得多。

    **例外**：上一轮被预算切断的臂（terminal_reason == budget_exhausted /
    status == timeout），重跑时允许换预算——那个样本本来就不完整，
    强求同一上限等于永远修不好它。
    """
    problems = []
    for arm in ("A", "B", "C", "D"):
        # ★ 2026-12-05：以**最新一轮**的预算为准。原实现固定读 attempt-1：
        #   成本切断后用例外加预算跑了一轮，下一轮又被 attempt-1 的旧预算挡住
        #   （实测 attempt-21→22 之后立刻会撞）。A/B/D 通常只有 attempt-1，行为不变。
        meta = _latest_meta(arm, task_id) or _meta_of(arm, task_id)
        if not meta:
            continue
        prev_budget = meta.get("budget_s")
        if prev_budget is not None and int(prev_budget) != int(budget_s):
            problems.append(
                f"arm-{arm} 用的是 budget={prev_budget}s，这次是 {budget_s}s"
            )
        prev_usd = meta.get("max_usd")
        # ★ 2026-12-05：守卫原来只看 attempt-1；但「最新一轮被预算/成本切断」
        #   的样本同样不完整，也应按例外允许换预算重跑（否则永远修不好它）。
        _latest = _latest_meta(arm, task_id) or {}
        if str(_latest.get("status") or "") in ("budget_exhausted", "timeout"):
            continue
        natural = _ended_naturally(arm, task_id)
        if natural is None:
            # 无法判定 = 旧记录缺 _stdout.jsonl。不能当"自然结束"放行，
            # 也不能当"被切断"跳过——两种都会让守卫静默失效。
            problems.append(
                f"arm-{arm} 的 attempt-1 缺 _stdout.jsonl，"
                "无法判断上一轮是否被预算切断；删掉该 attempt 再重跑"
            )
            continue
        if not natural:
            # 被切断的臂不参与美元比对
            continue
        if prev_usd is None and meta.get("max_usd_backfilled") is not True:
            if max_usd is not None:
                # 旧记录没记美元上限、这次又设了 → 无法核对，报出来
                problems.append(
                    f"arm-{arm} 的 meta 没有记录 max_usd，而这次设了 {max_usd}"
                )
            continue
        if prev_usd is not None and max_usd is not None:
            if abs(float(prev_usd) - float(max_usd)) > 1e-9:
                problems.append(
                    f"arm-{arm} 用的是 max_usd={prev_usd}，这次是 {max_usd}"
                )
        elif prev_usd is not None and max_usd is None:
            # 上一轮有上限、这轮取消：只有上一轮利用率远低于上限才算可比
            mu = meta.get("model_usage") or {}
            cost = sum((v.get("costUSD") or 0) for v in mu.values())
            if cost >= float(prev_usd) * 0.95:
                problems.append(
                    f"arm-{arm} 上一轮花到 ${cost:.2f}/{prev_usd}（贴近上限），"
                    "取消上限会让它跑得比别的臂久，不可比"
                )
    if problems:
        raise ValueError(
            f"{task_id}: 三臂预算不一致，拒绝开跑（{'；'.join(problems)}）。"
            "要换预算就三臂一起重跑：删掉该题的 runs/arm-*/<task> 再跑"
        )
    return problems


def run_one(task_id: str, arm: str, budget_s: int,
            max_usd: float | None = DEFAULT_MAX_USD, dry_run: bool = False,
            device: int | None = None,
            arm_env: dict[str, str] | None = None) -> dict:
    """跑一题一臂。

    `device` 是要绑的卡号。**必须显式传，不要靠 `OPBENCH_DEVICE` 环境变量**：
    多题并行时每个题一个线程，而 `os.environ` 是进程级共享的——A 线程刚写
    "5"、B 线程下一行改成 "4"，子进程绑哪张卡全看调度时序，且不会报错。
    实测（2026-11-26 10:05）三题并行，卡 5/6 上的题完全没产出。

    `arm_env` 是**额外传给被测 agent** 的环境变量（attempt-67：`OPS_V2=prompt`）。
    默认 `None` = 用模块级 `ARM_ENV`（由 CLI `--arm-env` / `OPBENCH_ARM_ENV`
    经 `set_arm_env()` 写入）；两者都空则回落 `resolve_arm_env()`（默认含
    `OPS_FEAS_GUARD=1`）。显式传 dict 时以它为准。
    """
    arm = arm.upper()
    extra_env = (dict(arm_env) if arm_env is not None
                 else (dict(ARM_ENV) if ARM_ENV else resolve_arm_env()))
    td = task_dir(task_id)
    defn = load_definition(td)
    # 统一用 definition.id 作为一等标识：目录名可能只是它的旧称。
    task_id = defn.id
    mod = _arm_module(arm)

    with open(os.path.join(td, "task.md"), encoding="utf-8") as f:
        task_md = f.read()
    stated = stated_budget_s(task_md)
    if stated is not None and budget_s < stated:
        raise ValueError(
            f"{task_id}: --budget {budget_s}s 低于题面写明的 {stated}s。"
            "压预算会把本来能完成的样本切成 timeout，Δ 就被污染了。"
            f"要么给足 {stated}s，要么改题面的预算说明（改题面要重新记哈希）"
        )
    prompt = mod.build_prompt(task_md)
    # 测量口径由 harness 统一下发，三臂逐字相同。
    # 不这么做的话各臂会自选 axes，测出来的根本不是同一个算子
    # （实测 A 臂 SKV=16384/TOPK=2048 vs C/D 8192/256，耗时差 15x）。
    from harness import measure_spec
    _spec = measure_spec.render(task_id)
    if _spec:
        prompt = prompt.rstrip() + _spec

    from bench.check import integrity

    task_md_sha256 = integrity.hash_file(os.path.join(td, "task.md"))

    # 已有臂的预算必须与这一轮一致。dry_run 也检查：先看清再跑。
    assert_arms_comparable(task_id, budget_s, max_usd)

    # 先确认这条臂读不到答案，再建目录——把问题挡在数据产生之前。
    guard_answer_readable(task_id, arm)

    # 有独立用户的臂（A）把 cwd 放到仓库之外，`..` 摸不到 expect.md。
    if _isolated_arm(arm):
        cwd = isolated_cwd(task_id, arm, dry_run=dry_run)
    if not dry_run:
        guard_exclusive(arm)
    else:
        cwd = prepare_cwd(task_id, arm, dry_run=dry_run)
    staged = list(mod.stage_files(cwd) or [])
    # 题目输入也进 staged：`_populate_cwd` 拷了 tasks/<task>/{workload.jsonl,task.md}，
    # 但 arm 模块的 stage_files() 不知道这件事。meta 是审计凭证 ——
    # 报告里说"任务输入就位"必须能在 meta.json 里查到（否则又是一句无据的话）。
    _ti = _staged_task_inputs(cwd, task_id)
    for _x in _ti:
        if _x not in staged:
            staged.append(_x)
    mounted = list(mod.mount(cwd) or []) if hasattr(mod, "mount") else []

    # 该臂的 plugin 根（cwd 内副本）。只有声明了 PLUGIN_SUBDIR 的臂才有。
    # **必须用 cwd 里的副本**，不能用共享源：loop.py 会往 <卡片>/runs/loop/ 写状态，
    # 共享源会让三个臂互相污染，还会改写被测对象本身。
    plugin_sub = getattr(mod, "PLUGIN_SUBDIR", None)
    plugin_dir = os.path.join(cwd, plugin_sub) if plugin_sub else None

    record = {
        "task": task_id,
        "task_dir": os.path.relpath(td, ROOT),
        "arm": arm,
        "cwd": os.path.relpath(cwd, ROOT),
        "budget_s": budget_s,
        "max_usd": max_usd,
        "started_at": _now(),
        "task_md_sha256": task_md_sha256,
        "staged": staged,
        "mounted": mounted,
        "needs_gpu": needs_gpu(defn),
        "sclk_mhz": None,
        "sclk_end_mhz": None,
        "wall_time_s": None,
        "exit_code": None,
        "status": None,
        "tokens": None,
        "num_turns": None,
        "permission_denials": None,
        "artifacts": [],
        "stdout_bytes": 0,
        "stderr_bytes": 0,
    }
    # attempt-67：额外 env 必须在**所有**返回路径都进 meta（GPU 锁被占、dry-run
    # 也要能审计"这一轮到底给 agent 注入了什么"）。空 dict 也显式记。
    _note_arm_env(record, arm, extra_env)
    if extra_env:
        print(f"[arm-env] {task_id}/{arm}: "
              + " ".join(f"{k}={v}" for k, v in sorted(extra_env.items())),
              flush=True)

    # 有 skill_version() 的臂（C=toolkit_skills, D=SkillHub）都要记版本。
    # 不记的话"这一轮看的是哪个版本的知识库"无从追溯，跨轮比较不成立。
    if hasattr(mod, "skill_version"):
        record["skill_version"] = mod.skill_version()

    if dry_run:
        record["status"] = "dry-run"
        record["prompt_sha256"] = _sha(prompt)
        record["cmd"] = _su_prefix(arm) + [_quote_for_shell(
            build_cmd(td, budget_s, max_usd, plugin_dir=plugin_dir))]
        _write_attempt_meta(cwd, record, prompt)
        return record

    # ---- GPU 段：持锁 + 空闲检查 + ramp（只有需要 GPU 的题）----
    # 优先用调用方传进来的 device；没有才回退到环境变量（单进程串行时用）。
    pinned = str(device) if device is not None else os.environ.get("OPBENCH_DEVICE", "")
    if record["needs_gpu"]:
        from bench.hw import dcu

        if pinned:
            # 绑卡并行模式：调度器已经把这个进程用 CUDA_VISIBLE_DEVICES
            # 绑到一张它认为空闲的卡上。此时 hy-smi 仍报告全部 8 张卡，
            # is_busy()/pick_device() 会看到别的卡忙而误判"整机忙"。
            # 所以这里只做 ramp + 记录，把"这台绑定的卡忙不忙"交给调用方
            # （它选卡时已查过）。锁仍然要拿——同一张卡上不许两个单元叠。
            # 每卡一把锁：同一张卡上不许叠两个单元，但不同卡可以并行。
            with dcu.gpu_lock(path=f"/tmp/opbench-gpu-card{pinned}.lock",
                              wait_s=900, poll_s=10) as lock:
                if not lock["acquired"]:
                    record["status"] = "gpu_locked"
                    record["note"] = (f"绑卡 {pinned} 但该卡锁被占"
                                      f"（holder pid={lock.get('holder_pid')}），本轮不跑")
                    _write_attempt_meta(cwd, record, prompt)
                    return record
                record["device"] = int(pinned)
                record["pinned"] = True
                record["gpu_visible_env"] = os.environ.get("CUDA_VISIBLE_DEVICES")
                # 必须把卡号传给 ramp：不给时 torch 用 0 号卡，一臂一卡三并行
                # 会把三次 ramp 全打在卡 0 上（实测 2026-11-27）。
                record["sclk_mhz"] = dcu.ramp_to_work_clock(device=int(pinned))
                record["status"], record["exit_code"], record["wall_time_s"] = _execute(
                    cwd, prompt, arm, budget_s, max_usd, record,
                    plugin_dir=plugin_dir, device=device,
                    arm_env=extra_env,
                )
                # 结束时钟只读本臂这张卡（读整机会被空闲卡拉低）。
                record["sclk_end_mhz"] = dcu.sclk_of_device(int(pinned))
        else:
            # 串行模式：等锁 + 挑空闲卡（原逻辑）
            with dcu.gpu_lock(wait_s=900, poll_s=10) as lock:
                if not lock["acquired"]:
                    record["status"] = "gpu_locked"
                    record["note"] = (f"等了 {lock.get('waited_s')}s 仍被持有"
                                      f"（holder pid={lock.get('holder_pid')}），本轮不跑")
                    _write_attempt_meta(cwd, record, prompt)
                    return record
                dev = dcu.pick_device()
                if dev is None:
                    record["status"] = "gpu_busy"
                    record["note"] = f"没有空闲卡：{dcu._busy_pcts()}"
                    _write_attempt_meta(cwd, record, prompt)
                    return record
                record["device"] = dev
                record["gpu_visible_env"] = os.environ.get("HIP_VISIBLE_DEVICES")
                record["sclk_mhz"] = dcu.ramp_to_work_clock(device=dev)
                record["status"], record["exit_code"], record["wall_time_s"] = _execute(
                    cwd, prompt, arm, budget_s, max_usd, record,
                    plugin_dir=plugin_dir, device=device,
                    arm_env=extra_env,
                )
            record["sclk_end_mhz"] = dcu.sclk_of_device(dev)
    else:
        record["status"], record["exit_code"], record["wall_time_s"] = _execute(
            cwd, prompt, arm, budget_s, max_usd, record,
            plugin_dir=plugin_dir, device=device,
            arm_env=extra_env,
        )

    # DISPATCH-8 任务 1：A/D 的数字是 agent 手量的（detail.generated_by 为空），
    # 与 C 的引擎口径不可比。这里只补一次同口径复测并记进 record；判据不变。
    _engine_recheck(cwd, record)

    enforce_loop_gate(arm, bool((defn.raw or {}).get("requires_loop")), cwd, record)
    enforce_engine_deliverable(arm, cwd, record)
    enforce_deliverable_schema(arm, cwd, record)
    enforce_accuracy(arm, cwd, record)
    enforce_progress(arm, cwd, record)
    # 先查「跑错卡」（它比性能更高优先：错卡的数没有意义）
    enforce_target_card(arm, cwd, record)
    # 验收看性能目标：short ⇒ no_progress（与引擎 claim/Stop 同源判据）
    enforce_perf_target(arm, cwd, record)
    enforce_hip_delivery(arm, cwd, record)
    _fix_artifact_perms(cwd)
    _annotate_stop_gate(cwd, record)
    _normalize_ok_by_evidence(cwd, record)
    enforce_trace(arm, cwd, record)
    enforce_deliverable_provenance(arm, cwd, record)
    enforce_cross_arm_contamination(arm, cwd, record)

    # P0 写回：attempt 产物 → 仓库卡（幂等 + 显式失败 + 读回证据）
    record["persist"] = _persist_attempt_back(arm, cwd, record)

    record["artifacts"] = _collect_artifacts(cwd)
    _write_attempt_meta(cwd, record, prompt)
    _append_trace(record)
    return record


def _persist_attempt_back(arm: str, cwd: str, record: dict) -> dict:
    """P0 写回：把 attempt 的一轮产物同步回仓库级卡目录。

    ## 为什么在 harness 侧（不在引擎侧）

    arm 是一次性沙箱，里面**没有 `.git`**（`arms/c.py::stage_files` 明确不拷）。
    引擎的 `_loader.REPO_ROOT` 因此在臂内回落到 `attempt/skill/` —— 引擎自己做
    写回会写进**自己的副本**，等于没写。

    harness 知道真仓库根（`arms/c.py::SKILL_ROOT`），而且它是"拷进去"的那一方；
    「拷回来」由它负责才是对称的。

    ## 失败必须显式

    写回失败 → `record["status"] = "invalid:persist"`，这一轮交付判 invalid。
    静默跳过等于「以为有状态，其实没有」——比失败更危险。
    """
    try:
        mod = _arm_module(arm)
        skill_root = os.path.realpath(str(getattr(mod, "SKILL_ROOT", "") or ""))
        if not skill_root or not os.path.isdir(skill_root):
            return {"ok": None, "why": "没有 SKILL_ROOT（该臂不做写回）"}
        pp = os.path.join(skill_root, "src", "bearkernel", "engine", "persist.py")
        if not os.path.isfile(pp):
            return {"ok": None, "why": "persist.py 不存在（跳过）"}
        # attempt 里用了哪张卡：扫 skill/src/bearkernel/cards/*/
        import glob as _glob
        cards = set()
        for sub in ("runs", "knowledge", "baselines", "results"):
            for p in _glob.glob(os.path.join(
                    cwd, "skill", "src", "bearkernel", "cards", "*", sub)):
                cards.add(os.path.basename(os.path.dirname(p)))
        if not cards:
            return {"ok": None, "why": "attempt 里没有卡目录"}
        import importlib.util as _ilu
        spec = _ilu.spec_from_file_location("_op_persist", pp)
        if spec is None or spec.loader is None:
            return {"ok": None, "why": "persist.py 加载失败"}
        pmod = _ilu.module_from_spec(spec)
        spec.loader.exec_module(pmod)
        out = {}
        _skills_root = os.path.join(skill_root, "src", "bearkernel", "cards")
        for name in sorted(cards):
            # ① 不是仓库卡（agent 在 attempt 里自建的副本）→ 跳过，不算失败
            if not os.path.isdir(os.path.join(_skills_root, name)):
                out[name] = {"ok": True, "skipped": [
                    {"what": "card", "why": "不是仓库卡（agent 自建副本），不写回"}]}
                continue
            # ② 本卡本轮没有账本 → 没参与，跳过
            _led = _glob.glob(os.path.join(
                cwd, "skill", "src", "bearkernel", "cards", name, "runs", "loop", "*.jsonl"))
            if not _led:
                out[name] = {"ok": True, "skipped": [
                    {"what": "ledger", "why": "本卡本轮无账本，不写回"}]}
                continue
            try:
                out[name] = pmod.persist_attempt(cwd, name, repo_root=skill_root)
            except Exception as e:                    # noqa: BLE001
                out[name] = {"ok": False,
                             "errors": [{"what": "persist_attempt",
                                         "why": "%s: %s" % (type(e).__name__, e)}]}
        ok = all(bool(v.get("ok")) for v in out.values())
        res = {"ok": ok, "cards": out}
        if not ok:
            record["status"] = "invalid:persist"
            record["note"] = ("写回失败（显式失败，本轮交付判 invalid）：%s"
                              % json.dumps({k: v.get("errors") for k, v in out.items()
                                            if not v.get("ok")},
                                           ensure_ascii=False)[:400])
        return res
    except Exception as e:                            # noqa: BLE001
        record["status"] = "invalid:persist"
        record["note"] = "写回异常：%s: %s" % (type(e).__name__, e)
        return {"ok": False, "error": "%s: %s" % (type(e).__name__, e)}


def _sha(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _execute(cwd: str, prompt: str, arm: str, budget_s: int,
             max_usd: float, record: dict,
             plugin_dir: str | None = None,
             device: int | None = None,
             arm_env: dict[str, str] | None = None) -> tuple[str, int | None, float]:
    """跑 claude，**没做完就续跑**，直到有交付物或预算耗尽。

    返回 (status, exit_code, wall_time_s)。

    ## 为什么要续跑（2026-11-25 实测）

    `claude -p` 是**单轮**语义：模型输出一段不带 tool_use 的话，turn 就结束，
    进程以 `stop_reason=end_turn` / `terminal_reason=completed` 正常退出。
    实测两条臂都是这样收场的：

        D: "No library op fuses all three. Let me build the harness: ..."  → 退出
        C: "Loop ran and recorded. Now writing the harness-spec script."    → 退出

    两句都是**「我接下来要做 X」**，而进程在 X 之前就没了。C 只用了 462s/3600s，
    D 用了 281s/3600s。上一轮 A 臂能跑满 1783s 纯属它自己恰好没停——运气，不是机制。

    `run.py` 只按 returncode 判 ok，于是"说了要做"被记成"做完了"，
    空样本进了三臂对照。这条比任何口径错误都危险：它让**没干活看起来像干完了**。

    ## 续跑怎么判定

    用 `--resume <session-id>` 接着同一个会话（上下文不丢），补一句
    「继续，直到交付物齐全」。终止条件按优先级：

      * 有 `results/*.json` 或 `report.md` → 完成
      * 累计 wall time 超预算 → 停下，如实标 timeout
      * 连续 `MAX_IDLE_RESUMES` 次续跑后仍无交付物 → 判 `stalled`，不再烧钱
      * 模型连工具都不调且无新交付物 → 同上

    「无新交付物」而不是「无 tool_use」：模型可能先写一大段分析再动手，
    只看 tool_use 会误判。以磁盘事实为准。
    """
    _fix_artifact_perms(cwd)  # 启动即放宽 attempt 产物权限（agent 能读自己的日志）

    # 2026-12-03 MCP: 生成 .mcp.json，让 claude 拿到 17 个引擎工具的 tool schema。
    # 真臂实测：只给文字提示时 36 次调用 0 次使用引擎工具（它自己写 probe.py）。
    _mcp_cfg = None
    try:
        _mcp_cfg = _stage_mcp_config(cwd, os.path.join(cwd, "skill"))
        if _mcp_cfg:
            record["mcp_config"] = os.path.basename(_mcp_cfg)
    except Exception:
        _mcp_cfg = None
    started = time.monotonic()
    total_wall = 0.0
    last_status = "error"
    last_rc: int | None = None
    session_id: str | None = None
    idle_resumes = 0
    prev_sig = _deliverable_sig(cwd)

    for round_no in range(MAX_RESUMES + 1):
        remain = budget_s - total_wall
        if remain <= 1:
            return "timeout", last_rc, round(total_wall, 1)

        # 第二轮起用 --resume 接上同一会话；首轮用原 prompt。
        # stdin 的内容跟着换：续跑只发一句"继续"，不重发整份题面
        # （重发会让模型以为在开新任务，把已做的工作再做一遍）。
        if session_id:
            cmd = build_cmd(cwd, int(remain), max_usd, plugin_dir=plugin_dir,
                            resume=session_id, mcp_config=_mcp_cfg)
            this_prompt = CONTINUE_PROMPT
        else:
            cmd = build_cmd(cwd, int(remain), max_usd, plugin_dir=plugin_dir,
                            mcp_config=_mcp_cfg)
            this_prompt = prompt

        status, rc, wall, session_id = _execute_once(
            cwd, this_prompt, arm, int(remain), max_usd, record, cmd,
            device=device, arm_env=arm_env)
        total_wall += wall
        last_status, last_rc = status, rc
        record["resume_rounds"] = round_no + 1

        # 硬失败不续跑：超时/错误/预算问题续跑也没用
        if status in ("timeout", "error", "budget", "gpu_locked", "gpu_busy"):
            return status, rc, round(total_wall, 1)

        # 有交付物 → 真做完了
        if _has_deliverable(cwd):
            return status, rc, round(total_wall, 1)

        # 没有交付物：看这一轮有没有产出任何新东西
        sig = _deliverable_sig(cwd)
        if sig == prev_sig:
            idle_resumes += 1
            if idle_resumes >= MAX_IDLE_RESUMES:
                # 连着几轮续跑都没落地任何文件：它卡在"想"上，不再烧预算
                record["note"] = (
                    f"续跑 {idle_resumes} 次后仍无交付物（results/*.json 或 report.md）；"
                    f"最后状态 {status}"
                )
                return "stalled", rc, round(total_wall, 1)
        else:
            idle_resumes = 0
            prev_sig = sig

        if not session_id:
            # 拿不到 session id 就无法续跑，只能如实报"没交付"
            return "invalid:no_deliverable", rc, round(total_wall, 1)

    record["note"] = f"续跑达上限 {MAX_RESUMES} 轮仍无交付物"
    return "stalled", last_rc, round(total_wall, 1)


def _deliverable_sig(cwd: str) -> tuple:
    """交付物指纹：文件集合 + 大小 + mtime。用来判断"这一轮有没有新东西"。"""
    import glob

    sig = []
    for pat in ("results/*.json", "report.md", "scripts/*", "*.md"):
        for p in sorted(glob.glob(os.path.join(cwd, pat))):
            try:
                st = os.stat(p)
                sig.append((os.path.basename(p), st.st_size, int(st.st_mtime)))
            except OSError:
                pass
    return tuple(sig)


def _model_cost_usd(model_usage) -> float:
    """`model_usage` → 累计美元（多模型求和；缺字段当 0，不猜）。"""
    try:
        return float(sum((v or {}).get("costUSD") or 0
                         for v in (model_usage or {}).values()))
    except (AttributeError, TypeError, ValueError):
        return 0.0


def _hit_cost_cap(record: dict, max_usd) -> bool:
    """这一轮是不是**撞了美元上限**（CLI 以 exit!=0 结束且花费贴近上限）。

    判据只认两个机器可核事实：`max_usd` 有值，且 `model_usage` 累计花费
    ≥ 上限 × 0.98（CLI 会在略超上限时终止，实测 $6.037 / $6.00）。
    """
    if not max_usd:
        return False
    try:
        cap = float(max_usd)
    except (TypeError, ValueError):
        return False
    spent = _model_cost_usd(record.get("model_usage"))
    return cap > 0 and spent >= cap * 0.98


def _execute_once(cwd: str, prompt: str, arm: str, budget_s: int,
                  max_usd: float, record: dict,
                  cmd: list[str],
                  device: int | None = None,
                  arm_env: dict[str, str] | None = None,
                  ) -> tuple[str, int | None, float, str | None]:
    """跑一次 claude。返回 (status, exit_code, wall_time_s, session_id)。

    status ∈ ok / timeout / budget / error

    `device` 优先于 `OPBENCH_DEVICE` 环境变量：多题并行时后者是进程级
    共享的，会被别的线程覆盖（见 `run_one` 的说明）。

    `arm_env` 是额外传给被测进程的环境变量（attempt-67：`OPS_V2=prompt`）。
    两条注入路径都要管（见 `_execute_once` 里 su 分支的注释）：
      * 无 su → 进 `env=`（Popen 的 env）；
      * 有 su → 登录 shell 丢 `env=`，必须进子 shell 的 `export`。
    """
    extra_env = (dict(arm_env) if arm_env is not None
                 else (dict(ARM_ENV) if ARM_ENV else resolve_arm_env()))
    env = os.environ.copy()
    env.update(_load_env())
    # 显式指定的本臂额外 env 覆盖 ENV_FILE 里的同名值（改了哪个开关一目了然）；
    # 下面的内部变量（遥测 / 预算截止 / 绑卡）仍然优先于它（保留 key 已拒绝）。
    if extra_env:
        env.update(extra_env)
    # 关掉遥测/自动更新/错误上报。
    #
    # ## 为什么必须关（2026-11-26 12:12 实测）
    #
    # agent 启动后 5 分钟没有任何输出，进程挂在 epoll_wait。查 socket 发现
    # 它在连 10.79.104.160:443 —— 这个地址在本机**不可达**（curl 5 秒超时），
    # 而 api.anthropic.com 是通的。那是遥测端点，连不上就重试，把首字延迟
    # 从 1 秒拖到几分钟。
    #
    # 对照验证：同一份 prompt（4 万 token）用 curl 直连 API 是 10.8 秒；
    # 走 Claude Code 则几分钟没动静，差的就是这些非必要请求。
    #
    # 这不会影响被测模型的行为——只关掉三臂都不需要的旁路请求，
    # 而且三臂一律关掉，保证公平。
    # 剩余预算给到被测 agent：引擎里原先没有任何 budget/deadline 概念，
    # agent 只能自己 `date` 手算（2026-12-02 实测 C 臂就这么干的），
    # 结果最后 2 分 8 秒还在等模型响应、被 SIGKILL 收走。
    # 传**绝对截止时刻**而不是剩余秒数：进程启动有延迟，秒数会一路是错的。
    env.update({
        "OPBENCH_DEADLINE_TS": str(int(time.time() + budget_s)),
        "OPBENCH_BUDGET_S": str(int(budget_s)),
        "CLAUDE_CODE_ENABLE_TELEMETRY": "0",
        "DISABLE_TELEMETRY": "1",
        "DISABLE_ERROR_REPORTING": "1",
        "DISABLE_AUTOUPDATER": "1",
        "DISABLE_NON_ESSENTIAL_MODEL_CALLS": "1",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    })
    # 绑卡并行：把卡号写进子进程环境。DCU 上 torch 认 HIP_VISIBLE_DEVICES，
    # 同时设 CUDA_VISIBLE_DEVICES 兼容老代码/第三方库。
    _dev = str(device) if device is not None else os.environ.get("OPBENCH_DEVICE", "")
    if _dev:
        env["HIP_VISIBLE_DEVICES"] = _dev
        env["CUDA_VISIBLE_DEVICES"] = _dev
        # toolkit-skills 的 loop.py 按 OPS_GPU 选卡（优先级高于卡里的
        # defaults.gpu）。不传的话 C 臂的实验会跑到卡里写死的那张卡上，
        # 一臂一卡的绑定就失效了（实测 op-fused-add-rmsnorm 写死 gpu: 7）。
        env["OPS_GPU"] = _dev

    _tmp_envs = []      # 本臂 env 副本路径，跑完删（含 token，不留在盘上）
    prefix = _su_prefix(arm)
    if prefix:
        # su - <user> -c "<cmd>"：登录 shell 会丢掉 LAUNCHER 的环境，
        # 而 A 臂连 API 全靠 ENV_FILE 里的 base_url/token。
        # 在子 shell 里显式 source；值不回显。
        #
        # **两条路径都要去尾斜杠**：`_load_env()` 给非 su 路径去掉了 URL 尾斜杠，
        # 但 su 分支是直接在子 shell 里 source env 文件，不走 _load_env()，
        # 所以这里再 rstrip 一次，否则 tsoc.env 的 ...4001/ 会拼成 //v1/... → 404。
        _pin = ""
        if _dev:
            _pin = (f"export HIP_VISIBLE_DEVICES={_dev} "
                    f"CUDA_VISIBLE_DEVICES={_dev} OPS_GPU={_dev} && ")
        # 预算截止时刻也要进子 shell：su 路径不走 env=，上面 env.update 的
        # OPBENCH_DEADLINE_TS 到不了被测进程（和 HIP_VISIBLE_DEVICES 同一个坑）。
        _pin += (f"export OPBENCH_DEADLINE_TS={int(time.time() + budget_s)} "
                 f"OPBENCH_BUDGET_S={int(budget_s)} && ")
        # 遥测那几个也得在子 shell 里再 export 一次（见上面 env.update 的说明）。
        _quiet = ("export CLAUDE_CODE_ENABLE_TELEMETRY=0 DISABLE_TELEMETRY=1 "
                  "DISABLE_ERROR_REPORTING=1 DISABLE_AUTOUPDATER=1 "
                  "DISABLE_NON_ESSENTIAL_MODEL_CALLS=1 "
                  "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 && ")
        # DTK/HIP 环境：容器把 PATH/LD_LIBRARY_PATH 放在 docker ENV 里，
        # `su - user` 的登录 shell 会丢掉它们——臂用户 import torch 直接
        # ImportError: libgalaxyhip.so.5（2026-11-27 实测），hy-smi 也不在 PATH。
        # 不改 /etc/profile.d（那是全机持久配置），只在这个子 shell 里 source，
        # 三臂拿到完全相同的 DTK 环境。
        _dtk_env = os.environ.get("OPBENCH_DTK_ENV", "/opt/dtk/env.sh")
        _dtk = (
            f"if [ -r {_shq(_dtk_env)} ]; then . {_shq(_dtk_env)} >/dev/null 2>&1; fi; "
            if _dtk_env else ""
        )
        # 主 ENV_FILE 是 600 root，臂用户读不到 -> 复制一份给本臂（见函数注释）
        _arm_user = getattr(_arm_module(arm), "USER", "") or ""
        _arm_env_file = _materialize_env_for_user(ENV_FILE, _arm_user)
        if _arm_env_file != ENV_FILE:
            _tmp_envs.append(_arm_env_file)
        # attempt-67：额外 env 必须**在子 shell 里再 export 一次** —— 登录 shell
        # 会把 Popen 的 env= 全丢掉（2026-12-06 实测：C 臂 printenv OPS_V2 为空，
        # 无 su 的 B 臂能看到）。放在 `_pin` 之后（保留 key 已拒绝，不会打架）。
        _extra = _arm_env_exports(extra_env)
        inner = (
            f"{_dtk}cd {_shq(cwd)} && set -a && . {_shq(_arm_env_file)} && set +a && "
            # 硬校验：source 没进来时必须立刻失败并说清原因，
            # 不能像 2026-12-02 那样空转到 wall time（40 分钟换一个 "Not logged in"）。
            ': "${ANTHROPIC_BASE_URL:?env 没 source 进来: ANTHROPIC_BASE_URL 为空}" && '
            ': "${ANTHROPIC_AUTH_TOKEN:?env 没 source 进来: ANTHROPIC_AUTH_TOKEN 为空}" && '
            f"{_quiet}{_pin}{_extra}"
            f"ANTHROPIC_BASE_URL=${{ANTHROPIC_BASE_URL%/}} && "
            f"{_quote_for_shell(cmd)}"
        )
        argv = prefix + [inner]
        env.pop("ANTHROPIC_AUTH_TOKEN", None)  # 由子 shell 自己 source
    else:
        argv = cmd
    # 「生效」的额外 env 记进 record → meta.json（su/非 su 是两条注入路径，分开记）
    _note_arm_env(record, arm, extra_env)

    stdout_path = os.path.join(cwd, "_stdout.jsonl")
    stderr_path = os.path.join(cwd, "_stderr.log")
    started = time.monotonic()
    timed_out = False
    early_stop = False
    with open(stdout_path, "wb") as out, open(stderr_path, "wb") as err:
        proc = subprocess.Popen(
            argv,
            cwd=None if prefix else cwd,
            stdin=subprocess.PIPE,
            stdout=out,
            stderr=err,
            env=env,
            start_new_session=True,  # 超时时能整组杀
        )
        try:
            proc.stdin.write(prompt.encode("utf-8"))
            proc.stdin.close()
        except (BrokenPipeError, OSError):
            pass
        # **轮询等，不再死等**：交付物写完就收工。死等 + 只在退出后看磁盘，
        # 等于把"干完了还在做附加分析"的成果全丢掉（见本文件改动说明）。
        _outcome = _wait_with_deliverable(proc, cwd, budget_s)
        if _outcome == "delivered":
            early_stop = True
            _kill_tree(proc.pid)
            proc.wait()
            _kill_leftover_in_cwd(cwd)
        elif _outcome == "timeout":
            timed_out = True
            # 杀不干净是实测踩过的坑：`su - opbench -c ...` 会在内部**再建一个
            # session**，所以 os.killpg(proc.pid) 只杀得掉 su 本身，
            # 内层的 claude 会逃逸成孤儿进程继续跑（实测有 38 分钟还在跑的）。
            # 这里按子进程树递归杀，并且在 cwd 上做二次确认。
            _kill_tree(proc.pid)
            proc.wait()
            _kill_leftover_in_cwd(cwd)
    for _p in _tmp_envs:
        try:
            os.unlink(_p)
        except OSError:
            pass
    wall = round(time.monotonic() - started, 1)

    record["stdout_bytes"] = os.path.getsize(stdout_path)
    record["stderr_bytes"] = os.path.getsize(stderr_path)
    parsed = _parse_claude_json(stdout_path)
    if parsed:
        record["tokens"] = parsed.get("usage")
        record["num_turns"] = parsed.get("num_turns")
        record["permission_denials"] = [
            d.get("tool_name") for d in (parsed.get("permission_denials") or [])
        ]
        record["is_error"] = parsed.get("is_error")
        record["result_head"] = (parsed.get("result") or "")[:400]
        record["model_usage"] = parsed.get("modelUsage")

    sess = (parsed or {}).get("session_id")
    record["early_stop"] = bool(early_stop)
    if early_stop:
        # 进程是我们自己杀的：rc 必然非 0、也没有收尾 JSON，都不能算臂的错。
        # 交付物在就按完成算（token/轮次这类指标此时确实拿不到，record 里
        # early_stop=true 让报告能把这批单元单独列出来，不混进效率均值）。
        record["stop_reason"] = "delivered"
        record["loop_evidence"] = _loop_evidence(cwd, (record or {}).get("started_at"))
        if _has_deliverable(cwd):
            return "ok", proc.returncode, wall, sess
        return "timeout", proc.returncode, wall, sess
    if timed_out:
        # **超时不等于没成果**：先把磁盘上的交付物认下来。跑了几十分钟、
        # bench_std.json 就躺在 results/ 里，却因为"进程是被超时杀掉的"
        # 而整体作废——实测 2026-11-27 五个单元全栽在这，报告零数据。
        if _has_deliverable(cwd):
            record["status_note"] = "timeout_with_deliverable"
            return "ok", proc.returncode, wall, sess
        return "timeout", proc.returncode, wall, sess
    if proc.returncode != 0:
        # ★ 2026-12-05：**成本上限切断**要和「agent 崩了」区分开。
        # 实测 attempt-21：resume 轮撞 --max-budget-usd（$6.037）→ CLI exit 1、
        # 无 result 事件 → 这里判 error → 整轮样本作废（其实交付物有效、
        # 比冠军快 2%）。成本切断是**预算约束**，与 wall 超时同义，
        # 应归 budget_exhausted：报告能分开统计，重跑也能换预算（见守卫例外）。
        if _hit_cost_cap(record, max_usd):
            record["terminal_reason"] = "budget_exhausted"
            record["status_note"] = "cost_cap_in_round"
            return "budget_exhausted", proc.returncode, wall, sess
        return "error", proc.returncode, wall, sess
    if parsed is None:
        if _hit_cost_cap(record, max_usd):
            record["terminal_reason"] = "budget_exhausted"
            record["status_note"] = "cost_cap_in_round"
            return "budget_exhausted", proc.returncode, wall, sess
        return "error", proc.returncode, wall, sess

    record["stop_reason"] = parsed.get("stop_reason")
    record["terminal_reason"] = parsed.get("terminal_reason")

    # 这一层只判"这一轮跑成功没有"。"有没有交付物"交给外层 _execute 判定——
    # 因为没交付物时不该直接判失败，而应该**续跑**（模型常说"接下来我要做 X"
    # 然后就退出了 turn）。见 _execute 的 docstring。
    #
    # loop 流水只**记录**不判定。原先是 C 臂的硬门槛（没有就 invalid），
    # 但那只对 toolkit_skills 里恰好有对应算子卡的题成立：`op-sparse-mla/`
    # 有 bench/ab.py，可 mhc-post 和 causal-conv1d 只有 op-atlas 下的
    # yaml 卡（是知识卡，不是能跑的卡目录）。硬判会把这两题的 C 臂一律
    # 判 invalid——测出来的是"它找不到卡"，不是"skills 有没有用"。
    # 证据仍写进 record，报告里单独统计，让"哪道题它走了 loop"可见。
    record["loop_evidence"] = _loop_evidence(cwd, (record or {}).get("started_at"))
    if not _has_deliverable(cwd):
        return "incomplete", proc.returncode, wall, sess
    return "ok", proc.returncode, wall, sess


def enforce_loop_gate(arm: str, requires_loop: bool, cwd: str, record: dict) -> dict:
    """C 臂闭环硬门槛（业主 2026-11-27 裁定）。

    背景：C 臂被测的是「toolkit-skills 这套知识层」，而它的设计前提就是
    实验只经 `op-optimize` → `engine/loop.py` 走。实测这轮 C 臂只读了卡就
    自己手搓测量，等于绕过了被测对象——那测出来的不是 skill 的能力。

    所以：**任务在 definition.json 里声明 `requires_loop: true` 时**，C 臂
    交付必须留下 `<卡>/runs/loop/*.jsonl`；没有就判 `invalid:no_loop_evidence`。

    为什么做成按题声明、而不是全局硬判：有些题在仓库里根本没有语义相同的
    可跑卡（历史例子：mhc-post、causal-conv1d 只有知识 yaml）。那些题硬判
    会把"找不到卡"记成"skill 没用"，系统性低估 C 臂。声明制把选择权留在
    实验设计侧，一次写清。

    放在执行之后而不是 `_execute` 里：续跑可能有多轮，以磁盘事实为准。
    """
    if arm != "C" or not requires_loop:
        return record
    record["loop_evidence"] = _loop_evidence(cwd, (record or {}).get("started_at"))
    if not record["loop_evidence"] and str(record.get("status")) == "ok":
        record["status"] = "invalid:no_loop_evidence"
        record["note"] = ("C 臂交付里没有 runs/loop/*.jsonl："
                          "没有按 op-optimize 入口运行 loop.py")
    return record


def _engine_recheck(cwd: str, record: dict) -> dict:
    """DISPATCH-8 §1：给「agent 自量」的交付补一次同口径复测（best effort）。

    背景：A/D 臂的 `results/bench_std.json` 是 agent 自己写的 benchmark，
    `detail.generated_by` 为空；C 臂的数字来自引擎。两种口径直接比较没有意义
    （实测同一实现手量 vs 引擎可差 30%+）。

    做法：`_execute` 之后、写 meta 之前，若交付物缺 `detail.generated_by`，
    用 `harness/recheck.py` 在题面口径（event pair + 32 MiB L2 flush + warmup
    丢弃 + 50 轮 median）下重测一次，把 `{agent_ms, engine_ms, divergence}` 记入
    `record["engine_recheck"]`。**不改变 status / exit_code / 任何判据**。

    为什么用子进程：launch 的进程按卡串行跑多个单元，在进程内 import 被测实现
    会把 triton/CUDA 上下文留在后续单元里；子进程用 HIP_VISIBLE_DEVICES 绑到
    本单元那张卡，崩了也只丢这一条复测。

    opt-out：`OPBENCH_RECHECK=0`。失败只 warning（记录 why），不影响实验结论。
    """
    import glob
    import sys

    if os.environ.get("OPBENCH_RECHECK", "1") in ("0", "false", "no"):
        return record
    if not record.get("needs_gpu"):
        return record

    try:
        candidates = (glob.glob(os.path.join(cwd, "results", "bench_std.json"))
                      + glob.glob(os.path.join(cwd, "*", "results", "bench_std.json")))
        if not candidates:
            return record
        payload = json.loads(open(candidates[0], encoding="utf-8").read())
        gen = str(((payload.get("detail") or {}).get("generated_by")) or "")
        if gen:
            # 已经是引擎生成的数字，无需复测。
            return record

        dev = record.get("device")
        cmd = [sys.executable, "-I", os.path.join(ROOT, "harness", "recheck.py"),
               "--attempt", cwd,
               "--task", str(record.get("task")),
               "--arm", str(record.get("arm"))]
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"   # attempt 目录只读
        if dev is not None:
            env["HIP_VISIBLE_DEVICES"] = str(dev)
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=1800, env=env)
        line = ""
        for candidate in reversed((proc.stdout or "").splitlines()):
            candidate = candidate.strip()
            if candidate.startswith("{"):
                line = candidate
                break
        if not line:
            raise RuntimeError(
                f"recheck produced no JSON (rc={proc.returncode}): "
                f"{(proc.stderr or '')[-300:]}")
        record["engine_recheck"] = json.loads(line)
    except Exception as exc:  # noqa: BLE001 - 复测失败只记 warning
        record["engine_recheck"] = {
            "engine_recheck": False,
            "why": f"{type(exc).__name__}: {exc}",
        }
        print(f"[recheck] warning: {type(exc).__name__}: {exc}",
              file=sys.stderr, flush=True)
    return record




def _perf_engine(cwd: str):
    """按路径加载 `<cwd>/skill/src/bearkernel/engine/perf_targets.py`（没有返回 None）。"""
    import importlib.util
    import os
    p = os.path.join(cwd, "skill", "src", "bearkernel", "engine", "perf_targets.py")
    if not os.path.isfile(p):
        return None
    try:
        spec = importlib.util.spec_from_file_location("_launch_perf_targets", p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    except Exception:                                    # noqa: BLE001
        return None


def _skill_card(cwd: str, record: dict):
    """本轮交付对应的卡目录（优先交付物声明的卡，再兜底唯一有账本的卡）。"""
    import json
    import os
    base = os.path.join(cwd, "skill", "src", "bearkernel", "cards")
    if not os.path.isdir(base):
        return None
    name = None
    bs = os.path.join(cwd, "results", "bench_std.json")
    if os.path.isfile(bs):
        try:
            doc = json.loads(open(bs, encoding="utf-8").read())
            name = ((doc.get("detail") or {}).get("card") or doc.get("card")
                    or doc.get("task"))
        except (OSError, ValueError):
            name = None
    if name:
        for nm in (str(name), _norm_card(str(name))):
            cand = os.path.join(base, nm)
            if os.path.isdir(cand):
                return cand
    # 兜底：唯一有账本的卡（旧 `<card>/runs/loop` 或新 `.artifacts/ledger/<card>`）
    used = []
    try:
        lroot = os.path.join(cwd, "skill", ".artifacts", "ledger")
        ledgers = set(os.listdir(lroot)) if os.path.isdir(lroot) else set()
        for d in sorted(os.listdir(base)):
            p = os.path.join(base, d)
            if not os.path.isdir(p):
                continue
            if os.path.isdir(os.path.join(p, "runs", "loop")) or \
                    os.path.isdir(os.path.join(p, "runs", "receipts")) or \
                    _norm_card(d) in ledgers:
                used.append(p)
    except OSError:
        return None
    return used[0] if len(used) == 1 else None


#: 题面里代表「本卡目录」的占位符。`-opt` 族题面用 `<卡>/roofline.json` 这类写法，
#: 不写完整路径 —— 解析目标卡时要么别处有显式声明，要么按任务 id 约定回推。
_TASK_CARD_PLACEHOLDER = "<卡>"


def _norm_card(name) -> str:
    """2026-12-18 卡名去 `op-` 前缀：旧题面/旧声明写 `op-<x>`，等价新卡 `<x>`。"""
    s = str(name or "").strip()
    return s[3:] if s.startswith("op-") else s


def _card_from_task_id(task: str) -> str | None:
    """按任务 id 约定回推卡名：`<base>-opt[-变体]` → `<base>`（2026-12-18 去 op- 前缀）。

    ## 为什么需要（R2《HARNESS-COMPAT-v2》§4 P1-b，attempt-66 前补）

    `tasks/moe-layer-l1-opt/task.md` 正文用 `<卡>` 占位；commit 5272bb7 改写判分
    门槛时，把原来那行 `src/bearkernel/cards/op-moe-layer-l1/baselines/impl.py`
    弄丢了 → `_task_target_card()` 取不到卡名 → target-card 门**静默失效**。
    同族变体（`-opt-a/b/c/r1..r10`）题面都还留着显式路径，只有基任务丢了。

    这条回推只在「题面含 `<卡>` 占位且没有显式路径/声明字段」时启用；命不中
    （id 不是 `<base>-opt*` 形状）返回 None，由调用方告警并给正确用法。
    """
    raw = str(task or "")
    stem = re.sub(r"-opt(?:-[A-Za-z0-9]+)*$", "", raw)
    if not stem or stem == raw:
        return None
    return stem


def _task_target_card(task: str):
    """题面（`tasks/<task>/task.md`）指定的目标卡；解析不到返回 None。

    约定：题面正文里写 `<repo>/src/bearkernel/cards/<card>/...` 作为「本机已有实现」入口。

    ## 解析顺序（2026-12-06 补：`<卡>` 占位曾让门静默失效）

    1. `task.md` 里的显式 `src/bearkernel/cards/<card>`（旧 `op-` 名也认，归一化去前缀）；
    2. `tasks/<task>/definition.json` 的可选 `target_card` 字段（显式、机器可读，
       schema 与校验见 `bench/data/definition.py`）；
    3. 题面只写 `<卡>` 占位 → 按 `_card_from_task_id()` 从任务 id 回推；
    4. 都解析不到 → 返回 None；但若题面**确实写了 `<卡>`**（说明它期望一张卡，
       只是没写路径），发出 `RuntimeWarning` 并给正确用法 —— 不许静默把门关掉。
       题面本来就不指定卡的题（仓库里大多数题）保持原行为：None、不告警。
    """
    task = str(task or "").strip()
    if not task:
        return None
    try:
        tdir = task_dir(task)
    except (FileNotFoundError, ValueError, OSError):
        return None
    txt = ""
    try:
        with open(os.path.join(tdir, "task.md"), encoding="utf-8",
                  errors="replace") as fh:
            txt = fh.read()
    except OSError:
        pass
    m = re.search(r"src/bearkernel/cards/([A-Za-z0-9._-]+)", txt)
    if m:
        return _norm_card(m.group(1))
    # 显式声明字段：不用改题面正文，机器可读。
    try:
        with open(os.path.join(tdir, "definition.json"),
                  encoding="utf-8", errors="replace") as fh:
            declared = json.load(fh).get("target_card")
        if isinstance(declared, str) and declared.strip():
            return _norm_card(declared.strip())
    except (OSError, ValueError):
        pass
    if _TASK_CARD_PLACEHOLDER in txt:
        card = _card_from_task_id(task)
        if card:
            return card
        warnings.warn(
            "target-card 门对 task=%r 不生效：题面只用 `<卡>` 占位，"
            "definition.json 没有 target_card 字段，任务 id 也推不出卡名。"
            "正确用法（二选一）：① task.md 写一行 "
            "`本卡：src/bearkernel/cards/<card>`；"
            "② definition.json 加 \"target_card\": \"<card>\"。" % task,
            RuntimeWarning, stacklevel=2)
    return None


def enforce_target_card(arm: str, cwd: str, record: dict) -> dict:
    """交付必须落在**题面指定的卡**上；跑错卡 → `invalid:wrong_card`。

    ## 为什么（真臂 attempt-14 实测，2026-12-05）

    题面 `task.md` 明确指向 `src/bearkernel/cards/op-moe-layer-l1`，但 agent 自己
    挑中了同前缀的 `op-moe-layer-l1-opt-nofeed`（那是对照卡），并在它上面
    改 candidates/写实现/跑实验 —— 跑了 25 分钟也不会是本题成绩。
    引擎侧只能"提醒"（它不知道题面）；**验收必须判无效**，否则错误卡的产出
    会被当成结果进统计。

    判据：交付物声明的卡（`bench_std.detail.card`）必须 == 题面卡；
    解析不到题面卡（题面没写）→ 不判（保持向后兼容）。
    """
    import json
    import os
    target = _task_target_card(str(record.get("task") or ""))
    if not target:
        return record
    bs = os.path.join(cwd, "results", "bench_std.json")
    card = None
    try:
        if os.path.isfile(bs):
            doc = json.loads(open(bs, encoding="utf-8").read())
            card = ((doc.get("detail") or {}).get("card") or doc.get("card"))
    except (OSError, ValueError):
        card = None
    if not card:
        return record                       # 没交付物由其它门处理
    if _norm_card(str(card)) == _norm_card(str(target)):
        return record
    record["status"] = "invalid:wrong_card"
    record["note"] = ("交付卡 %r ≠ 题面目标卡 %r —— 跑错卡的实验不算本题成绩"
                      % (card, target))
    record["wrong_card"] = {"got": str(card), "expected": str(target)}
    return record


def _hip_artifact_missing(card_dir) -> bool:
    """卡里是否有**真 HIP 产物**（骨架不算）。与 ops_stop 的判据同源。

    真臂 attempt-26/30/32/33/34/35：agent 读 HIP 文档、跑基线，但
    `kernels/moe_ops.cpp` 一直 TODO 骨架、lightop 适配器一直 NotImplemented
    —— 没有一次真写 HIP。语言门拦不住「什么都不做」；验收层必须判 invalid。
    """
    import json as _json
    import os
    card = str(card_dir)
    # 骨架标记还在 → 没交付
    # lightop 适配器不算 HIP 交付（attempt-36 实测：写适配器后被放过）
    stubs = [(os.path.join(card, "kernels", "moe_ops.cpp"), "TODO(agent)")]
    stubs_hit = 0
    delivered = False
    for path, marker in stubs:
        try:
            text = open(path, encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        if marker in text:
            stubs_hit += 1
        else:
            delivered = True
    # 新实现的 HIP 源（.hip/.cpp 没 TODO 且有 hip 标记）
    try:
        kdir = os.path.join(card, "kernels")
        for nm in os.listdir(kdir):
            if not nm.endswith((".hip", ".cpp")):
                continue
            try:
                text = open(os.path.join(kdir, nm), encoding="utf-8",
                            errors="replace").read()
            except OSError:
                continue
            if "TODO(agent)" not in text and ("hip_" in text or "__global__" in text):
                delivered = True
    except OSError:
        pass
    # 有效账本记录（非 ERROR）
    try:
        ldir = os.path.join(card, "runs", "loop")
        for nm in os.listdir(ldir):
            if not nm.endswith(".jsonl"):
                continue
            for ln in open(os.path.join(ldir, nm), encoding="utf-8",
                           errors="replace").read().splitlines():
                if '"impl-hip-native"' not in ln:
                    continue
                try:
                    r = _json.loads(ln)
                except ValueError:
                    continue
                _dec = str(r.get("decision") or "")
                if _dec in ("", "ERROR") or "BROKEN" in _dec:
                    continue
                try:
                    _c = float(r.get("cand_ms")); _b = float(r.get("base_ms"))
                except (TypeError, ValueError):
                    continue
                # 性能门槛：<=1.5x base 才算 HIP 交付（朴素 124x 版不算）
                if _b > 0 and _c / _b <= 1.5:
                    delivered = True
    except OSError:
        pass
    return bool(stubs_hit) and not delivered


def _escalation_engine(cwd: str):
    """加载臂内 escalation（拿 required_language 的唯一真源）。"""
    import importlib.util
    import os
    for rel in (("skill", "src", "bearkernel", "engine", "escalation.py"),
                ("src", "bearkernel", "engine", "escalation.py")):
        p = os.path.join(cwd, *rel)
        if os.path.isfile(p):
            try:
                spec = importlib.util.spec_from_file_location(
                    "_harness_hip_esc", p)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return mod
            except Exception:                            # noqa: BLE001
                return None
    return None


def enforce_hip_delivery(arm: str, cwd: str, record: dict) -> dict:
    """强制 HIP：`required_language == 'hip'` 的轮次必须交付真 HIP 产物。

    与 `ops_stop` 的 Stop 闸同判据（双边强制：agent 中途收工被拦、
    收尾也会被判 invalid，不能靠「什么都不做」混过去）。
    """
    if str(record.get("status")) not in ("ok", "no_progress"):
        return record
    card = _skill_card(cwd, record)
    if card is None:
        return record
    esc = _escalation_engine(cwd)
    if esc is None:
        return record
    try:
        rep = esc.escalation_report(card) or {}
    except Exception:                                    # noqa: BLE001
        return record
    if str(rep.get("required_language") or "") != "hip":
        return record
    if not _hip_artifact_missing(card):
        return record
    record["status"] = "invalid:hip_missing"
    record["hip_required"] = True
    record["note"] = (
        "强制 HIP：本轮 escalation 要求 language=hip，但没有任何真 HIP 产物"
        "（kernels/moe_ops.cpp 仍是 TODO 骨架；lightop 适配器仍未实现；"
        "无 impl-hip-native 有效记录）。交付 = 改 HIP 源/换库适配器/CUDA→HIP 移植，"
        "或先跑出 impl-hip-native 记录")
    return record


def _fix_artifact_perms(cwd: str) -> None:
    """把 attempt 根下由 harness 生成的文件改成 opb_c 可读。

    真臂实测（attempt-40）：agent `cat _stderr.log` 得到 Permission denied ——
    harness（root）创建的日志是 600，而 agent 以 opb_c 运行，读不到自己的日志，
    又没有权限信息可查（等于诊断线索被切断）。这里只放宽 attempt 根的非 skill
    产物（日志/报告/结果），不动 skill 内部（那是 opb_c 自己的）。
    """
    import os
    root = str(cwd)
    try:
        for name in os.listdir(root):
            path = os.path.join(root, name)
            if name == "skill" or os.path.islink(path):
                continue
            try:
                if os.path.isfile(path):
                    os.chmod(path, 0o644)
                elif os.path.isdir(path):
                    os.chmod(path, 0o755)
                    for dirpath, dirnames, filenames in os.walk(path):
                        for d in dirnames:
                            try:
                                os.chmod(os.path.join(dirpath, d), 0o755)
                            except OSError:
                                pass
                        for f in filenames:
                            try:
                                os.chmod(os.path.join(dirpath, f), 0o644)
                            except OSError:
                                pass
            except OSError:
                pass
    except OSError:
        pass


def _normalize_ok_by_evidence(cwd: str, record: dict) -> dict:
    """`status=ok` 只代表 agent 进程正常退出；没有账本/交付物就不能算 ok。

    真臂 attempt-51 实测：42 次调用、6 次 run 全被门拦、0 条记录、无 bench_std，
    但 exit=0 → meta status=ok，污染统计（看起来像"完成了"）。这里按证据纠正：
      · 无 loops 记录且无 results/bench_std.json → no_progress（空转）
      · 有 records 但无 bench_std → no_progress（没交付）
    """
    import glob as _glob
    import json as _json
    import os
    if str(record.get("status") or "") != "ok":
        return record
    recs = 0
    for f in _loop_evidence(cwd, (record or {}).get("started_at")):
        try:
            for ln in open(f, encoding="utf-8", errors="replace"):
                if ln.strip() and "cand_ms" in ln:
                    recs += 1
        except OSError:
            continue
    bench = os.path.join(cwd, "results", "bench_std.json")
    if recs == 0 and not os.path.isfile(bench):
        record["status"] = "no_progress"
        record["note"] = ((str(record.get("note") or "") +
                           "；无账本记录且无交付物 → ok 不成立（空转）").strip("；"))
    elif recs > 0 and not os.path.isfile(bench):
        record["status"] = "no_progress"
        record["note"] = ((str(record.get("note") or "") +
                           "；有记录但没有 results/bench_std.json（未交付）").strip("；"))
    return record


def _annotate_stop_gate(cwd: str, record: dict) -> dict:
    """把「门禁额度用尽后放行」与「仅重测 champion」显式写进产物。

    报告（2026-12-05）指出：`errors=0` 容易被误读成「通过」，实际是
    Stop 闸拦满 3 次后的**设计内放行**；另外把「本轮只是重测已有 champion」
    与「真优化」区分开，便于审计。
    """
    import json
    import os
    # 门禁计数
    try:
        p = os.path.join(cwd, ".claude", "ops_stop_blocks")
        blocks = int(open(p, encoding="utf-8").read().strip() or "0")
    except (OSError, ValueError):
        blocks = 0
    if blocks:
        record["stop_gate"] = {"blocks": blocks, "exhausted": blocks >= 3}
        if blocks >= 3:
            record["note"] = ((str(record.get("note") or "") +
                               "；门禁额度用尽后放行（**非达标**，status 才是判据）")
                              .strip("；"))
    # 仅重测 champion？
    try:
        base = None
        _card = _skill_card(cwd, record)
        if _card:
            base = os.path.join(_card, "baselines", "base.json")
        if not (base and os.path.isfile(base)):
            cdir = os.path.join(cwd, "skill", "src", "bearkernel", "cards")
            cands = [os.path.join(cdir, d, "baselines", "base.json")
                     for d in sorted(os.listdir(cdir))
                     if os.path.isfile(os.path.join(cdir, d, "baselines",
                                                    "base.json"))]
            base = cands[0] if len(cands) == 1 else None
        champ = (json.loads(open(base, encoding="utf-8").read()).get("base")
                 if base else None)
        tags = set()
        for f in _loop_evidence(cwd, (record or {}).get("started_at")):
            for ln in open(f, encoding="utf-8",
                           errors="replace").read().splitlines():
                if not ln.strip():
                    continue
                try:
                    r = json.loads(ln)
                except ValueError:
                    continue
                tags.add(str(r.get("tag") or ""))
        if champ and tags and tags == {str(champ)}:
            record["remeasure_only"] = True
            record["note"] = ((str(record.get("note") or "") +
                               "；本轮仅重测 champion `%s`（无新实现/无新结论）"
                               % champ).strip("；"))
    except (OSError, ValueError):
        pass
    return record


def enforce_perf_target(arm: str, cwd: str, record: dict) -> dict:
    """验收看**性能目标**：`short` ⇒ `no_progress`（不再 only must_beat）。

    ## 为什么（2026-12-05 真臂 attempt-13 实测）

    attempt-13：agent 已经在 `claim` 被性能门拦、Stop 被拦 3 次、做了 12 条实测，
    最终交付 0.16304/0.26784 —— 但 roofline 目标（达成率 70%）仍是 short。
    harness 只看 `must_beat` → 判 **ok**。于是「交付 = 跑赢基线」这个口径
    在**验收层**又漏回来了：引擎里管得再严，最后一关放行就白管。

    ## 判据（与 `engine/perf_targets.gate()` 同源，不另写一套）

    - `blocked`（verdict=short）→ `status = "no_progress"`，note 写缺口；
    - `met` / `ceiling` / `unknown`（缺数据）→ 不改 status（unknown 不放行成
      「达标」，但也不惩罚缺数据的卡）；
    - 加载失败/异常 → 不改（验收坏了不许把 agent 判待）。
    """
    import json
    if str(record.get("status")) != "ok":
        return record                       # 只纠「本已判 ok」的轮次
    pt = _perf_engine(cwd)
    card = _skill_card(cwd, record)
    if pt is None or card is None:
        return record
    try:
        blocked, why, ev = pt.gate(card)
    except Exception:                                    # noqa: BLE001
        return record
    info = {
        "verdict": (ev or {}).get("verdict"),
        "short": (ev or {}).get("short") or [],
        "unknown": (ev or {}).get("unknown") or [],
        "note": (ev or {}).get("note"),
        "card": __import__("os").path.basename(card),
        "hardware": (ev or {}).get("hardware") or {},
    }
    record["perf_target"] = info
    if blocked:
        record["status"] = "no_progress"
        _note = ("性能目标未达标（%s）：%s" % (
            "；".join(str(x) for x in (info["short"] or [])) or "short", why or ""))
        record["note"] = ("%s；%s" % (record.get("note"), _note)
                          if record.get("note") else _note)
    return record


def enforce_progress(arm: str, cwd: str, record: dict) -> dict:
    """任务声明了 `must_beat` 时，检查交付是否**真的超越目标**。

    ## 为什么必须加（2026-12-03 实测）

    轮 7 报「交付层 9/10」，但 10 个 rep 交付的**全是基线 impl-a 自己的数字**
    （0.178–0.186 ms vs 基线 0.1824），**0/10 达成任务目标**。

    根因：harness 的成功判据只有「有交付物 + 精度正确」。agent 找到最省力路径
    ——跑一遍基线、把它的数交上来——就 `ok` 了。既然不用优化，分析工具自然没人用
    （3 次真臂 `n_tool` 全 0，剥掉任务分析喂料后仍为 0）。

    ## 判据

    `definition.json` 里：
    ```json
    "must_beat": {"pub-2048": 0.1824, "pub-4096": 0.2880}
    ```
    交付的所有 shape 的 `median_ms` 都必须**严格低于**阈值；
    否则 `status = "no_progress"`（**如实标记**，不是 invalid —— 格式和精度都没错，
    只是没达成任务要求）。

    ## 为什么不是 invalid

    invalid 表示「交付物不可用」。`no_progress` 表示「交付物可用但没达标」。
    两者在报告里必须分开统计，否则会掩盖「跑通了但没优化」这个最危险的状态。
    """
    import json
    import os

    task = record.get("task")
    tdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "tasks", str(task))
    defn_path = os.path.join(tdir, "definition.json")
    try:
        defn = json.loads(open(defn_path, encoding="utf-8").read())
    except (OSError, ValueError):
        return record
    must = defn.get("must_beat") or {}
    if not isinstance(must, dict) or not must:
        return record
    paths = _bench_std_files(cwd)
    if not paths:
        return record
    try:
        doc = json.loads(open(paths[0], encoding="utf-8").read())
    except (OSError, ValueError):
        return record
    got = {}
    for sh in (doc.get("shapes") or []):
        if isinstance(sh, dict) and sh.get("uuid"):
            got[str(sh["uuid"])] = sh.get("median_ms")
    # ★ 2026-12-03 业主判据：**margin < 0.5% 一律记 inconclusive**。
    #
    # 实测（attempt-21）：pub-4096 = 0.28783900，线 0.2880，margin 只有 +0.0559%。
    # 同一实现跨轮漂移常 >0.1%，这种"达标"是噪声，不许写进结论当 ✅。
    # 三态：
    #   margin >= 0.5%   → ok        （真达标，可用于声称）
    #   0 <= margin < .5%→ inconclusive（在噪声内，不许声称）
    #   margin < 0       → miss      （没达标）
    MARGIN_MIN_PCT = 0.5
    detail, miss, thin = {}, [], []
    for uuid, limit in must.items():
        cur = got.get(str(uuid))
        margin = None
        try:
            if cur is not None:
                margin = (float(limit) - float(cur)) / float(limit) * 100.0
        except (TypeError, ValueError, ZeroDivisionError):
            margin = None
        # ★ 2026-12-04 attempt-23 修正：按 **|margin|** 判，不只正向。
        #
        # 实测：pub-4096 = 0.28920 vs 0.2880 = **-0.4165%**（比线慢 0.42%）。
        # 这个量级在噪声内（同实现跨轮漂移 0.2–0.4%），
        # 既不能声称达标，也不该记「真 miss」→ 一律 inconclusive。
        #
        # 三态（|margin|）：
        #   margin >= +0.5%  → ok
        #   |margin| < 0.5%  → inconclusive（任一方向）
        #   margin <= -0.5%  → miss
        if margin is None:
            verdict = "miss"
            miss.append(str(uuid))
        elif abs(margin) < MARGIN_MIN_PCT:
            verdict = "inconclusive"      # 在噪声内（无论正负），不许断言
            thin.append(str(uuid))
        elif margin < 0:
            verdict = "miss"
            miss.append(str(uuid))
        else:
            verdict = "ok"
        detail[str(uuid)] = {
            "got": cur, "must_be_below": limit,
            "margin_pct": round(margin, 4) if margin is not None else None,
            "ok": verdict == "ok",        # 只有真达标才 True
            "verdict": verdict,
        }
    record["progress"] = {
        "must_beat": must, "detail": detail,
        "ok": not miss and not thin,      # 有 thin 也不算全场达标
        "margin_min_pct": MARGIN_MIN_PCT,
    }
    _st = str(record.get("status"))
    if miss and _st == "ok":
        record["status"] = "no_progress"
        record["note"] = ("交付未超越目标：%s（任务要求 must_beat 阈值，"
                          "不是格式/精度问题）" % ", ".join(miss))
    elif thin and _st == "ok":
        # 比线快但余量不足 —— 如实标记，不许当 ok
        record["status"] = "inconclusive"
        record["note"] = ("余量在噪声内（|margin|<%.1f%%），记 inconclusive；"
                          "既不能声称达标也不能判真 miss：%s（%s）"
                          % (MARGIN_MIN_PCT, ", ".join(thin),
                             "; ".join("%s margin=%+.4f%%"
                                       % (u, detail[u]["margin_pct"] or 0)
                                       for u in thin)))
    return record


def enforce_accuracy(arm: str, cwd: str, record: dict) -> dict:
    """用任务自带的 `reference.py` 校验交付实现的**数值正确性**。

    为什么必须加（2026-12-01 实测）：A 臂在 moe-layer-l1 上交了一份 schema 完全合规、
    计时 0.509 ms（比 lightop 基线 0.943 还快）的产物，但**输出是错的**：
    对 reference 的 cos = -0.008、max_abs = 119。没有这道门，三臂比的就是
    「谁算错得更快」。kernel 型题在这之前只有 schema 门，没有任何数值检查。
    """
    import importlib.util
    import json
    import os
    import sys

    task = record.get("task")
    tdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "tasks", str(task))
    ref_path = os.path.join(tdir, "reference.py")
    defn_path = os.path.join(tdir, "definition.json")
    if not (os.path.isfile(ref_path) and os.path.isfile(defn_path)):
        record["accuracy"] = {"ok": None, "why": "任务没有 reference.py，跳过"}
        return record
    paths = _bench_std_files(cwd)
    if not paths:
        record["accuracy"] = {"ok": None, "why": "没有 bench_std.json"}
        return record
    try:
        doc = json.loads(open(paths[0], encoding="utf-8").read())
        defn = json.loads(open(defn_path, encoding="utf-8").read())
    except (OSError, ValueError) as e:
        record["accuracy"] = {"ok": False, "why": "读文件失败：%s" % e}
        return record

    impl = str(doc.get("impl") or "").split("—")[0].strip()
    if not impl or ":" not in impl:
        record["accuracy"] = {"ok": False, "why": "impl 不是 file:entry"}
        return record
    rel, entry = impl.rsplit(":", 1)
    rel, entry = rel.strip(), entry.strip()
    ipath = rel if os.path.isabs(rel) else os.path.join(cwd, rel)
    if not os.path.isfile(ipath) and os.path.isfile(ipath + ".py"):
        # 臂常把 impl 写成 `impl:moe_layer`（不带 .py）。按文件名找不到就直接判
        # 「实现不存在」，会把一份**数值正确**的交付判死（2026-12-02 A 臂实测：
        # cos=0.999991，却因为少了三个字符被判 accuracy FAIL）。
        ipath = ipath + ".py"
    if not os.path.isfile(ipath):
        record["accuracy"] = {"ok": False, "why": "impl 文件不存在：%s" % rel}
        return record
    # 实现可能是薄壳（`from fast_impl import moe_layer`）：把它所在目录放进
    # sys.path，否则 import 兄弟模块直接失败，又会被当成「数值不对」。
    _impl_dir = os.path.dirname(os.path.abspath(ipath))
    if _impl_dir not in sys.path:
        sys.path.insert(0, _impl_dir)

    wa = {"g": None}

    def _notimpl(*a, **k):
        raise NotImplementedError

    wa["g"] = _notimpl  # 占位，避免 flake 报未使用

    try:
        import torch

        def _load(path, name):
            spec = importlib.util.spec_from_file_location(name, path)
            m = importlib.util.module_from_spec(spec)
            sys.modules[name] = m
            spec.loader.exec_module(m)
            return m

        refm = _load(ref_path, "_acc_ref")
        implm = _load(ipath, "_acc_impl")
        fn = getattr(implm, entry, None)
        if not callable(fn):
            record["accuracy"] = {"ok": False, "why": "impl 入口 %r 不可调用" % entry}
            return record

        axes = dict((defn.get("axes") or {}))
        mval = None
        for s in doc.get("shapes") or []:
            ax = s.get("axes") or {}
            if "M" in ax:
                mval = int(ax["M"])
                break
        if mval is None:
            mval = 2048
        shape_of = {}
        for axis, spec_ in axes.items():
            if spec_.get("type") == "const":
                shape_of[axis] = int(spec_["value"])
            elif axis == "M":
                shape_of[axis] = mval
        torch.manual_seed(0)
        args = []
        for nm, spec_ in (defn.get("inputs") or {}).items():
            dims = [shape_of[a] for a in spec_["shape"]]
            dt = getattr(torch, str(spec_["dtype"]))
            t = torch.randn(*dims, device="cuda")
            if dt in (torch.bfloat16, torch.float16):
                t = t * 0.1
            args.append(t.to(dt))
        with torch.no_grad():
            got = fn(*args)
            want = refm.reference(*args)
        got_f, want_f = got.float(), want.float()
        cos = float((got_f.flatten() @ want_f.flatten())
                    / (got_f.norm() * want_f.norm()))
        max_abs = float((got_f - want_f).abs().max())
        ok = cos >= 0.99
        record["accuracy"] = {"ok": ok, "cos": round(cos, 6), "max_abs": max_abs,
                              "M": mval, "impl": impl}
        if not ok and str(record.get("status")) == "ok":
            record["status"] = "invalid:accuracy"
            record["note"] = ("实现输出与 reference 不符：cos=%.6f（门槛 0.99）、"
                              "max_abs=%.4g —— 数字不可用" % (cos, max_abs))
    except Exception as e:                               # noqa: BLE001
        record["accuracy"] = {"ok": False, "why": "%s: %s" % (type(e).__name__, e)}
        if str(record.get("status")) == "ok":
            record["status"] = "invalid:accuracy"
            record["note"] = "精度门跑不起来：%s" % e
    return record


def _sha256_file(p):
    import hashlib
    try:
        with open(p, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except OSError:
        return None


def _impl_py_files(cwd):
    """臂自己写的 `.py`（排除脚手架：skill/、skillhub/、scripts/、results/）。"""
    import glob
    out = []
    for p in glob.glob(os.path.join(cwd, "**", "*.py"), recursive=True):
        rel = os.path.relpath(p, cwd)
        head = rel.split(os.sep, 1)[0]
        if head in ("skill", "skillhub", "__pycache__", "results", "scripts"):
            continue
        if os.path.basename(p) == "reference.py":
            continue          # 题面自带的参考，各臂本来就一样
        out.append(p)
    return out


def enforce_cross_arm_contamination(arm: str, cwd: str, record: dict) -> dict:
    """记录「这一臂的实现文件与另一臂逐字节相同」——只记录，不改判。

    为什么需要（2026-12-02 实测）：C 臂 `work/kernels.py` 与 A 臂 `kernels.py`
    的 sha256 **完全相同**（e4d65bf2…），逐字节一致。这种情况下一臂的数字
    不能归因给它自己，三臂对照也失去意义。之前没有任何一处会看见它。

    只比 `.py`，排除题面自带的 `reference.py`；比对范围是同题的其它 attempt 目录。
    """
    import glob
    from pathlib import Path as _P
    parts = _P(cwd).parts
    if "attempt-1" not in parts and not any("attempt-" in x for x in parts):
        record["cross_arm_identical"] = []
        return record
    # <root>/arm-<X>/<task>/attempt-N
    try:
        i = next(k for k, x in enumerate(parts) if x.startswith("arm-"))
        root = _P(*parts[:i])
        task = parts[i + 1]
    except (StopIteration, IndexError):
        record["cross_arm_identical"] = []
        return record

    mine = {}
    for p in _impl_py_files(cwd):
        sha = _sha256_file(p)
        if sha:
            mine[sha] = os.path.relpath(p, cwd)

    hits = []
    if mine:
        for other in sorted(root.glob("arm-*/%s/attempt-*" % task)):
            if os.path.abspath(str(other)) == os.path.abspath(cwd):
                continue
            other_arm = str(other).split(os.sep)[-3].replace("arm-", "", 1)
            for p in _impl_py_files(str(other)):
                sha = _sha256_file(p)
                if sha in mine:
                    hits.append({"file": mine[sha], "sha256": sha,
                                 "other_arm": other_arm,
                                 "other_file": os.path.relpath(p, str(other))})
    record["cross_arm_identical"] = hits
    return record


def enforce_deliverable_provenance(arm: str, cwd: str, record: dict) -> dict:
    """记下交付物是**谁写的**：引擎生成的，还是臂自己拼的。

    为什么只记录、不改判（2026-12-02 闭环四查实测）：
    同一个三臂实验里，只有走引擎的 C 臂交付物带 `detail.generated_by`
    （`loop.py::write_bench_std`），A/D 两份都是手写的 —— `generated_by=None`，
    也没有可复跑的命令。两种数字在报表上长得一样，但可追溯性完全不同。

    这一项**不参与判定**：它描述的是证据种类，不是对错。把它落进 meta，
    报告就能区分「引擎出的数」和「臂自己报的数」，而不是混在一张表里。
    """
    rec = {"generated_by": None, "impl": None, "five_tuple_complete": False}
    paths = _bench_std_files(cwd)
    if paths:
        try:
            doc = json.loads(open(paths[0], encoding="utf-8").read())
        except (OSError, ValueError):
            doc = {}
        if isinstance(doc, dict):
            detail = doc.get("detail") or {}
            rec["generated_by"] = detail.get("generated_by")
            rec["impl"] = doc.get("impl")
            cal = doc.get("caliber") or {}
            code = doc.get("code") or {}
            env = doc.get("env") or {}
            win = doc.get("window") or {}
            den = doc.get("denominator") or {}
            rec["five_tuple_complete"] = bool(
                cal.get("sha256") and code.get("impl_sha256")
                and env.get("sclk_mhz") is not None
                and win.get("contention") and den.get("variant"))
    rec["engine_generated"] = bool(rec["generated_by"])
    record["deliverable_provenance"] = rec
    return record


def enforce_trace(arm: str, cwd: str, record: dict) -> dict:
    """交付必须有可复盘的 trace；空 trace 判无效，不静默收下。

    为什么加（2026-12-01 实测）：moe-layer-l1 C 臂跑了 2400 秒，
    `_stdout.jsonl` **0 字节**。我们对外宣称自己是「审计层」，结果最主要的一臂
    整场推理一个字节没留 —— 出事时无法复盘它到底做了什么、卡在哪一步。
    空 trace 的样本不该被当成正常样本参与比较。

    豁免要显式：不调模型的跑法（fake / agent-cmd true）必须在 record 里写
    `allow_empty_trace=True`，或者设环境变量 `OPBENCH_ALLOW_EMPTY_TRACE=1`。
    不许靠猜——猜错的代价是把真实跑法的空 trace 也放过去。
    """
    path = os.path.join(cwd, "_stdout.jsonl")
    size = os.path.getsize(path) if os.path.isfile(path) else 0
    lines = 0
    if size:
        try:
            with open(path, "rb") as f:
                lines = sum(1 for _ in f)
        except OSError:
            lines = 0
    record["trace"] = {"bytes": size, "lines": lines}

    if size > 0:
        return record
    if record.get("allow_empty_trace") or os.environ.get("OPBENCH_ALLOW_EMPTY_TRACE"):
        record["trace"]["exempt"] = True
        return record
    # **被超时杀掉的样本不算空 trace**：`--output-format json` 只在进程正常退出时
    # 一次性写 stdout，SIGKILL 之后什么都不会留下。2026-12-02 实测：三臂都跑满
    # 2400s 被 kill，exit_code=-9、status_note=timeout_with_deliverable，
    # 结果连 D 那份「交付物合规 + 精度通过」的样本也被判成 invalid:no_trace。
    # 这里只对「正常退出却一个字没留」判无效。
    if str(record.get("status_note") or "") == "timeout_with_deliverable" or \
            (isinstance(record.get("exit_code"), int) and record["exit_code"] < 0):
        record["trace"]["exempt"] = True
        record["trace"]["note"] = "进程被超时杀掉：stdout 来不及落盘，不代表没留痕"
        return record
    if str(record.get("status")) == "ok":
        record["status"] = "invalid:no_trace"
        record["note"] = ("trace 为空（_stdout.jsonl 0 字节）：这一场推理无法复盘，"
                          "不作为正常样本参与比较")
    return record


def enforce_deliverable_schema(arm: str, cwd: str, record: dict) -> dict:
    """交付物必须**按题面的键名**写（`shapes[]` + 题面 uuid + 自己的 impl）。

    为什么加（2026-12-01 三臂实测）：三个臂写出三种 schema ——
    A `results{4096:{}}`、D `results[]`、C `shapes[]`（但 uuid 是卡内名）。
    题面只认 `shapes[]`，而**它在 agent 结束时才验**，等于让 agent 盲写 30 分钟。
    这里把判据落成 meta 里的字段（`deliverable_schema`），并在不合规时把
    status 标成 `invalid:deliverable_schema` —— 宁可显式判无效，也不要静默收下。
    """
    import json
    import os

    paths = _bench_std_files(cwd)
    if not paths:
        record["deliverable_schema"] = {"ok": None, "why": "没有 bench_std.json"}
        return record
    doc = None
    for p in paths:
        try:
            doc = json.loads(open(p, encoding="utf-8").read())
            break
        except (OSError, ValueError):
            continue
    if not isinstance(doc, dict):
        record["deliverable_schema"] = {"ok": False, "why": "bench_std.json 读不了"}
        return record

    probs = []
    shapes = doc.get("shapes")
    if not isinstance(shapes, list) or not shapes:
        probs.append("没有 shapes[]（题面按它读，其他键名一律无效）")
        shapes = []
    # 题面 uuid：从 workload.jsonl 读
    expect = set()
    task = record.get("task")
    wl = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "tasks", str(task), "workload.jsonl")
    try:
        for line in open(wl, encoding="utf-8").read().splitlines():
            line = line.strip()
            if line:
                expect.add(json.loads(line).get("uuid"))
    except OSError:
        pass
    for s in shapes:
        u = s.get("uuid")
        if expect and u not in expect:
            probs.append("uuid 不在题面 workload 里：%r（应为 %s）"
                         % (u, sorted(x for x in expect if x)))
        if not isinstance(s.get("median_ms"), (int, float)):
            probs.append("%s 的 median_ms 不是数字" % u)
    if len(shapes) < len(expect):
        probs.append("shapes[] 只有 %d 档，题面要 %d 档" % (len(shapes), len(expect)))
    impl = str(doc.get("impl") or "")
    if not impl:
        probs.append("缺 impl 字段")

    record["deliverable_schema"] = {"ok": not probs, "why": "; ".join(probs)}
    if probs and str(record.get("status")) == "ok":
        record["status"] = "invalid:deliverable_schema"
        record["note"] = ("交付物不合题面：%s（判据见 tasks/%s/task.md 的「交付物格式」）"
                          % ("; ".join(probs), task))
    return record


def enforce_engine_deliverable(arm: str, cwd: str, record: dict) -> dict:
    """C 臂交付的数字必须**由引擎生成**（`detail.generated_by` 非空）。

    ## 为什么加这道门（2026-11-29 业主裁定）

    三臂实测：9 格 `bench_std.json` 里 **8 格没有 `detail.generated_by`** ——
    全是 agent 自己在会话里量的。对同一实现，agent 手量 0.0443 ms、
    引擎（`loop.py run`）测 0.0334 ms，**差 33%**。

    不设这道门，三臂测的是「谁的 agent 手量得准」，不是「谁的优化更强」。
    这道门与 `enforce_loop_gate`（有没有走 loop.py）互补：
      · `no_loop_evidence`  —— 没跑引擎
      · `no_engine_evidence` —— 跑了但**交付的不是引擎的数字**

    ## opt-out

    `OPBENCH_REQUIRE_ENGINE_EVIDENCE=0` 关闭（例如 A/D 臂本来就没有引擎；
    但本函数只对 C 臂生效，所以默认无需给它们关）。
    """
    if arm != "C":
        return record
    if os.environ.get("OPBENCH_REQUIRE_ENGINE_EVIDENCE", "1") in ("0", "false", "no"):
        record["engine_evidence"] = "skipped"
        return record

    import glob
    import json

    # 交付物是 results/bench_std.json（一层子目录兜底，与 _has_deliverable 同口径）
    candidates = (glob.glob(os.path.join(cwd, "results", "bench_std.json"))
                  + glob.glob(os.path.join(cwd, "*", "results", "bench_std.json")))
    if not candidates:
        # 没有 bench_std.json 是 "no_deliverable" 那一层的事，这里不重复判
        record["engine_evidence"] = None
        return record

    info = None
    for p in candidates:
        try:
            d = json.loads(open(p, encoding="utf-8").read())
        except (OSError, ValueError):
            continue
        gen = str(((d.get("detail") or {}).get("generated_by")) or "")
        if gen:
            info = {"path": os.path.relpath(p, cwd), "generated_by": gen}
            break

    if info is None:
        record["engine_evidence"] = None
        if str(record.get("status")) == "ok":
            record["status"] = "invalid:no_engine_evidence"
            record["note"] = ("C 臂交付的 results/bench_std.json 缺 "
                              "detail.generated_by —— 数字不是引擎生成的"
                              "（手量数字与引擎可差 30%+，不参与横向对比）")
        return record

    record["engine_evidence"] = info
    return record


# 由 harness 自己 staged/mounted 进 attempt 目录的树。里面的 `results/` 是
# **卡自带的**历史产物，不是这一轮臂干出来的。
#
# 为什么必须排除（2026-12-01 实测，moe-layer-l1 C 臂）：staged 的 skill 卡里
# 躺着一份 15:28 的 `skill/results/bench_std.json`（属于另一道题
# op-moe-gating-curated，uuid pub-decode-128/pub-prefill-8192）。一层子目录的
# glob 把它捡了出来，于是「C 一整天没写 results/bench_std.json」被标成
# `timeout_with_deliverable`，再被 schema 门判 invalid。报告上看起来是
# 「交了但不合格」，事实是「根本没交」——这种误判比漏判更难发现。
_STAGED_TREES = ("skill", "skillhub", "library", ".claude")


def _is_staged_result(cwd: str, path: str) -> bool:
    """路径是否落在 harness staged 的树里（相对 cwd 的第一段）。"""
    rel = os.path.relpath(path, cwd)
    return rel.split(os.sep, 1)[0] in _STAGED_TREES


def _results_json_files(cwd: str) -> list:
    """cwd/results 与 cwd/<sub>/results 下的 *.json，排除 staged 树。"""
    import glob

    got = []
    for pat in ("results/*.json", "*/results/*.json"):
        got.extend(p for p in sorted(glob.glob(os.path.join(cwd, pat)))
                   if not _is_staged_result(cwd, p))
    return got


def _bench_std_files(cwd: str) -> list:
    """`bench_std.json`（根目录或一层子目录），排除 staged 树。

    交付物门、精度门、提前收工判定必须看**同一份文件**，否则会出现
    「用 A 文件收工、用 B 文件验」的错位。这里收敛成一个入口。
    """
    return [p for p in _results_json_files(cwd)
            if os.path.basename(p) == "bench_std.json"]


def _final_deliverable_files(cwd: str) -> list:
    """**最终**交付物：题面点名的 bench_std.json 或 report.md。

    和 `_has_deliverable` 的区别：那个问"它干了活没有"（任何 results/*.json
    都算），这个问"它的结论数字写完了没有"。提前收工必须用后者——
    实测 C 臂 21:11 先写 results/floor_analysis.json，21:20 才写
    results/bench_std.json；按前者会在地板分析那一步就把它掐掉，
    恰好掐掉唯一带数字的文件。

    带一层子目录：实测 D 臂写到 scripts/results/bench_std.json。
    排除 staged 树：见 `_STAGED_TREES` 的说明。
    """
    import glob

    got = _bench_std_files(cwd)
    for pat in ("report.md", "*/report.md"):
        got.extend(p for p in sorted(glob.glob(os.path.join(cwd, pat)))
                   if not _is_staged_result(cwd, p))
    return got


def _has_final_deliverable(cwd: str) -> bool:
    return bool(_final_deliverable_files(cwd))


def _final_deliverable_sig(cwd: str):
    """交付物的 (相对路径, 大小, mtime) 快照。用来判"还在改 vs 写完了"。"""
    sig = []
    for p in _final_deliverable_files(cwd):
        try:
            st = os.stat(p)
        except OSError:
            continue
        sig.append((os.path.relpath(p, cwd), st.st_size, int(st.st_mtime)))
    return tuple(sig)


def _wait_with_deliverable(proc, cwd: str, budget_s: float,
                           poll_s: float | None = None,
                           grace_s: float | None = None) -> str:
    """等子进程，但**交付物写完就收工**，不等满预算。

    返回 "exited" / "timeout" / "delivered"。
    "delivered" 时调用方负责杀进程树。

    为什么必须提前停：agent 交出 bench_std.json 后通常继续做"地板分析 /
    归因实验"，一直干到预算耗尽。原实现 `proc.wait(timeout=budget_s)` 只在
    进程退出后看磁盘，于是这批成果被整体丢弃（见模块改动说明）。

    grace_s 是**签名必须保持不变**的秒数：给臂一个"交完初版再改一版"的
    窗口，同时不至于让它在交了之后无限续做。给 0 = 一看见就停（只给测试用）。
    """
    if poll_s is None:
        poll_s = float(os.environ.get("OPBENCH_POLL_S") or 15.0)
    if grace_s is None:
        # **默认关闭**（早退不启用）。理由是过早收工会丢 token/轮次/成本：
        # `--output-format json` 只在正常退出时落盘 usage，提前杀进程就只剩
        # 一个交付物，效率那张表没法算。要快速迭代再显式打开：
        #   OPBENCH_EARLY_STOP=1 OPBENCH_GRACE_S=180
        if os.environ.get("OPBENCH_EARLY_STOP", "0") not in ("1", "true", "yes"):
            grace_s = float("inf")
        else:
            grace_s = float(os.environ.get("OPBENCH_GRACE_S") or 180.0)

    deadline = time.monotonic() + float(budget_s)
    sig_prev = None
    since = None
    while True:
        left = deadline - time.monotonic()
        if left <= 0:
            return "timeout"
        try:
            proc.wait(timeout=min(poll_s, left))
            return "exited"
        except subprocess.TimeoutExpired:
            pass
        sig = _final_deliverable_sig(cwd)
        now = time.monotonic()
        if not sig:
            sig_prev, since = None, None
            continue
        if sig != sig_prev:
            sig_prev, since = sig, now
            continue
        if grace_s != float("inf") and now - since >= grace_s:
            return "delivered"


def _has_deliverable(cwd: str) -> bool:
    """有没有可评分的交付物：results/*.json 或 report.md。

    为什么两道都要查：题面同时要求 `results/bench_std.json`（数字载体）
    与 `report.md`（结论载体）。只要有一个就说明它确实干了活；
    两个都没有 = 只输出了一段话，不能算完成。
    """
    # 一层子目录兜底：实测 D 臂把产物写在 scripts/results/bench_std.json。
    # 只查 cwd/results/ 会把它判成"没交付"，而那是目录深度差异，不是质量差异——
    # 用路径惩罚一条臂，测出来的就不是 skill 的效应。
    # 但 staged 树（skill/ 等）必须排除：那里的产物是卡自带的，不是臂的产出。
    if _results_json_files(cwd):
        return True
    return os.path.isfile(os.path.join(cwd, "report.md"))



def _ts_epoch(value) -> float | None:
    """把 ISO-8601 时间串解析成 epoch 秒；解析不了返回 None。

    ## 为什么 naive 一律按 UTC 解释（2026-12-06 真臂 bug 的根因）

    harness 以 root 跑（进程 `TZ=Asia/Shanghai`），`record["started_at"]` 来自
    `datetime.now(timezone.utc).astimezone()` → **本地 aware**（`+08:00`）；
    而 C 臂的引擎进程是 `su - opb_c` 拉起的 —— `su -` 会重置环境、`TZ` 为空
    → 引擎写出的账本 `ts` 是 **naive UTC**（`2026-12-06T01:5x`）。
    两种字符串直接比前缀：`01:5x >= 09:5x` 恒为假，本轮证据被全部过滤
    （attempt-65 实测 `loop_evidence=[]`；`requires_loop` 的题还会被误判
    `invalid:no_loop_evidence`）。

    统一成 epoch 秒后比较，时区无关；naive 的账本 ts 按引擎实际写法当 UTC。
    带 `Z` / `+08:00` 的 aware 值按绝对时刻比较。解析不了返回 None ——
    由调用方决定语义（起跑时刻解析不了就不过滤；账本 ts 解析不了就不算数）。
    """
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _loop_evidence(cwd: str, started_at: str | None = None) -> list:
    """本轮**自己产生**的账本文件（文件里至少有一条 ts >= 起跑时刻的记录）。

    认两种引擎账本布局：旧 `<卡>/runs/loop/*.jsonl` 与 2026-12-18 起的
    `<repo>/.artifacts/ledger/<卡>/*.jsonl`（`engine/paths.py::ledger_dir`）。

    ## 为什么按 ts 过滤（2026-12-03 业主批准的有状态改动）

    把 `runs/` 纳入 staged 后，attempt-2 能看到 attempt-1 的账本 —— 这是有状态的前提。
    但这样 `runs/loop/*.jsonl` 会**事先就有旧记录**：
    只判"文件存在"的话这个门永远通过（agent 什么都不做也算过了）。

    所以按 `ts` 与 `record["started_at"]` 比较，**只认本轮之后的**。

    ## 比较口径：统一 epoch 秒（2026-12-06 修 attempt-65 复发 bug）

    `started_at` 形如 `2026-12-06T09:52:28+08:00`（harness，本地 aware）；账本 `ts`
    形如 `2026-12-06T01:52:28`（引擎在 `su - opb_c` 下写，**naive UTC** —— `TZ` 被
    `su -` 重置为空）。旧实现取前 19 字符按字符串比，UTC 的 `01:5x` 永远小于本地
    的 `09:5x` → 本轮自己的账本全被过滤（`loop_evidence=[]`）。现在两边都走
    `_ts_epoch()` 换成绝对时刻再比，时区无关（详见该函数 docstring）。

    边界语义保持原样：
      * `started_at` 缺失/解析不了 → 不做时间过滤（宁可宽，不能把整轮证据清零）；
      * 账本记录没有/解析不了 `ts` → 该行不算数（旧实现里 `"None"` 前缀大于
        `"2026-..."`，缺 ts 的行会被误收）。
    """
    cutoff = _ts_epoch(started_at)
    out = []
    for root, _dirs, files in os.walk(cwd):
        root_norm = os.path.normpath(root)
        legacy = (os.path.basename(root_norm) == "loop" and
                  os.path.basename(os.path.dirname(root_norm)) == "runs")
        # 2026-12-18 引擎账本迁到 `<repo>/.artifacts/ledger/<card>/*.jsonl`
        #（`engine/paths.py::ledger_dir`）；旧 `<card>/runs/loop` 布局仍认。
        ledger = (os.sep + os.path.join(".artifacts", "ledger") + os.sep
                  in (root_norm + os.sep))
        if not (legacy or ledger):
            continue
        for f in files:
            if not f.endswith(".jsonl"):
                continue
            p = os.path.join(root, f)
            if cutoff is None:
                out.append(p)
                continue
            try:
                with open(p, encoding="utf-8", errors="replace") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            d = json.loads(line)
                        except ValueError:
                            continue
                        ts = _ts_epoch(d.get("ts"))
                        if ts is not None and ts >= cutoff:
                            out.append(p)
                            break
            except OSError:
                continue
    return sorted(set(out))

def _kill_tree(pid: int) -> None:
    """递归杀掉 pid 及其所有后代。先 SIGKILL 子进程，再杀自己。"""
    import subprocess as sp

    try:
        out = sp.run(["ps", "-eo", "pid=,ppid="], capture_output=True, text=True).stdout
    except OSError:
        out = ""
    children: dict[int, list[int]] = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            children.setdefault(int(parts[1]), []).append(int(parts[0]))

    def walk(p: int) -> list[int]:
        got = []
        for c in children.get(p, []):
            got.extend(walk(c))
        got.append(p)
        return got

    for target in walk(pid):
        try:
            os.kill(target, signal.SIGKILL)
        except OSError:
            pass


def _kill_leftover_in_cwd(cwd: str, timeout_s: float = 5.0) -> list[int]:
    """兜底：把 cwd 指向本 attempt 目录、但已脱离父进程的 claude 杀掉。

    为什么要按 cwd 找：`su` 建的新 session 会让进程树断掉，光靠 ppid
    找不到。而每个 attempt 有独立 cwd，这是最可靠的归属依据。
    """
    import subprocess as sp
    import time

    killed: list[int] = []
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            out = sp.run(["ps", "-eo", "pid=,args="], capture_output=True,
                         text=True).stdout
        except OSError:
            break
        found = []
        for line in out.splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) != 2 or not parts[0].isdigit():
                continue
            pid = int(parts[0])
            if "claude -p" not in parts[1]:
                continue
            try:
                if os.readlink(f"/proc/{pid}/cwd") == os.path.realpath(cwd):
                    found.append(pid)
            except OSError:
                continue
        if not found:
            break
        for pid in found:
            try:
                os.kill(pid, signal.SIGKILL)
                killed.append(pid)
            except OSError:
                pass
        time.sleep(0.2)
    return killed


def _shq(s: str) -> str:
    import shlex

    return shlex.quote(s)


def _parse_claude_json(path: str) -> dict | None:
    """`--output-format json` 在最后一行输出一个 result 对象。

    前面可能有告警行（如 `[claude-code:unrecognized_model] {...}`），
    所以从后往前找第一个能解析且带 type=result 的对象。
    """
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
    except OSError:
        return None
    for line in reversed(lines):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj.get("type") == "result":
            return obj
    return None


def _collect_artifacts(cwd: str) -> list[str]:
    out = []
    for name in ARTIFACT_NAMES:
        p = os.path.join(cwd, name)
        if not os.path.exists(p):
            continue
        if os.path.isdir(p):
            for root, _, files in os.walk(p):
                for fn in files:
                    out.append(os.path.relpath(os.path.join(root, fn), cwd))
        else:
            out.append(name)
    return sorted(out)


def _write_attempt_meta(cwd: str, record: dict, prompt: str) -> None:
    with open(os.path.join(cwd, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
    # prompt 落盘：三臂的 prompt 必须只差"一行资源声明"，事后要能逐字核
    with open(os.path.join(cwd, "prompt.txt"), "w", encoding="utf-8") as f:
        f.write(prompt)


def _append_trace(record: dict) -> None:
    os.makedirs(RUNS_DIR, exist_ok=True)
    from bench.data import trace as trace_mod

    t = trace_mod.Trace(
        task=record["task"],
        arm=record["arm"],
        started_at=record["started_at"],
        wall_time_s=record["wall_time_s"] or 0.0,
        exit_code=record["exit_code"] if record["exit_code"] is not None else -1,
        sclk_mhz=record["sclk_mhz"],
        libs=_libs_for_trace(record),
        artifacts=record["artifacts"],
        note=record.get("status") or "",
        sclk_end_mhz=record["sclk_end_mhz"],
        tokens=record.get("tokens"),
        budget_s=record["budget_s"],
    )
    trace_mod.append(TRACE_PATH, t)


def _libs_for_trace(record: dict) -> dict | None:
    if not record.get("needs_gpu"):
        return None
    try:
        from bench.hw import dcu

        return dcu.library_versions()
    except Exception:
        return None


# ---------------------------------------------------------------- suite 模式

def load_suite(path: str) -> dict:
    import yaml

    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict) or not data.get("tasks"):
        raise ValueError(f"{path} 里没有 tasks")
    return data


def prepare_suite(suite_path: str, arms: list[str]) -> list[dict]:
    """展开 (task, arm) 队列并建目录。返回队列。"""
    suite = load_suite(suite_path)
    queue = []
    for spec in suite["tasks"]:
        tid = spec["id"]
        budget = int(spec.get("budget") or suite.get("budget_per_task") or 1800)
        td = task_dir(tid)  # 先解析，题不存在就在这一步失败，不要跑到一半
        defn = load_definition(td)
        tid = defn.id  # 与 run_one 一致：目录名可能只是旧称
        for arm in arms:
            queue.append({
                "task": tid,
                "arm": arm.upper(),
                "budget": budget,
                "needs_gpu": needs_gpu(defn),
            })
    return queue


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="opbench-run")
    p.add_argument("--task")
    p.add_argument("--arm", choices=["A", "B", "C", "D", "a", "b", "c", "d"])
    p.add_argument("--budget", type=int, default=1800)
    p.add_argument("--max-usd", type=float, default=DEFAULT_MAX_USD)
    p.add_argument("--suite")
    p.add_argument("--arms", default="A,B,C")
    p.add_argument("--prepare", action="store_true", help="只展开队列，不执行")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument(
        "--arm-env", action="append", default=None, metavar="K=V",
        help="额外传给被测 agent 的环境变量，可重复（attempt-67："
             "--arm-env OPS_V2=prompt）。默认不传任何额外 env；"
             "等价写法 OPBENCH_ARM_ENV='K=V K2=V2'，--arm-env 覆盖同名项。")
    a = p.parse_args(argv)
    # attempt-67：v2 开关要进 C 臂（su 登录 shell 会丢 env=，见模块顶部注释）。
    # **启动即校验**：非法 key / 保留 key 现在就失败，不要跑到一半才发现没注入。
    try:
        set_arm_env(a.arm_env)
    except ValueError as e:
        p.error(str(e))

    if a.suite:
        arms = [x.strip() for x in a.arms.split(",") if x.strip()]
        queue = prepare_suite(a.suite, arms)
        print(json.dumps(queue, ensure_ascii=False, indent=2))
        if a.prepare:
            return 0
        results = []
        for item in queue:
            print(f"→ {item['task']} / {item['arm']} (budget {item['budget']}s, "
                  f"gpu={item['needs_gpu']})", flush=True)
            try:
                r = run_one(item["task"], item["arm"], item["budget"],
                            max_usd=a.max_usd, dry_run=a.dry_run)
            except Exception as e:
                r = {"task": item["task"], "arm": item["arm"],
                     "status": f"error:{type(e).__name__}", "note": str(e)}
            print(f"   {r.get('status')}  wall={r.get('wall_time_s')}s  "
                  f"artifacts={len(r.get('artifacts') or [])}", flush=True)
            results.append(r)
        return 0

    if not a.task or not a.arm:
        p.error("--task 与 --arm 必填（或用 --suite）")
    r = run_one(a.task, a.arm, a.budget, max_usd=a.max_usd, dry_run=a.dry_run)
    print(json.dumps(r, ensure_ascii=False, indent=2))
    return 0 if r.get("status") == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
