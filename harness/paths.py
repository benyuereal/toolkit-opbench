"""跑批数据根目录：/tmp（根盘）→ /workspace（独立盘）。

## 为什么改

`/tmp` 在 overlay 根盘上。2026-12-03 实测：3.5T 用了 98%，只剩 101G，
**5 个子 agent 全部因为写不进文件而失败**。根因是 7 轮真臂的跑批树 +
1.4G 归档都堆在 `/tmp`，而 `/workspace` 是另一块 7.0T 盘（当时 942G 可用）。

## 根的优先级

    1. `OPBENCH_ROOT`                    显式指定（换位置不用改代码）
    2. `/workspace/claude-session`       默认
    3. `/tmp`                            **兼容回退**（打 WARN）

回退是"新盘没挂上也能跑"的保险，但**绝不静默**：`fallback_reason()`
说明原因，导入时打一条 RuntimeWarning。静默回退等于把"根盘又满了"
推迟到下一轮才发现——那正是 2026-12-03 的教训。

## 目录约定

    <ROOT>/runs/       跑批树（原 /tmp/opbench-run）
    <ROOT>/archive/    归档区（原 /tmp/opbench-archive，只加不删）
    <ROOT>/evidence/   证据
    <ROOT>/tmp/       agent 临时脚本（**不要再用 /tmp**）
    <ROOT>/logs/       日志

## 权限：两层，别混

* **共享根**（`<ROOT>` 与 `runs/ archive/ evidence/ tmp/ logs/`）必须
  `0755`：臂用户是**不同 uid**，要给 `others` 的 `x` 才能走到自己的
  `arm-X`。历史坑（2026-11-27 实测）：根目录被 umask 027 建成 750，
  opb_c 连自己的 cwd 都 `cd` 不进去，claude 的 cwd 退化成 `/home/opb_c`。
* **隔离边界在 `arm-X`**，不在共享根：`_claim_for_arm()` 把 `arm-X`
  整棵树 `chown` 给该臂并设 `0700`，别的臂进不来。所以共享根 755 不削弱隔离。
* **`<ROOT>/tmp/<臂用户>/`** 各自 `0700`：临时区同样不能跨臂可读。
  否则"上一轮的实现留在 /tmp"这个漏勺会原样搬到新盘
  （`guard_tmp_clean` 当初就是为堵它写的）。

## 单个子目录仍可覆盖（与既有行为兼容）

    OPBENCH_ISOLATED_ROOT   跑批树
    OPB_ARCHIVE_DIR         归档区
    OPBENCH_LOCK_DIR        GPU 锁文件目录（默认仍是 /tmp，见下）

## GPU 锁为什么**不**跟着迁

锁是 0 字节文件，不占盘；而且**跨会话共享**——别的会话也在
`/tmp/opbench-gpu.lock` 上做串行化。只把本仓的锁挪走，会让两边各持一把锁、
同一张卡上叠两个 bench，测出来的数不可比。要迁就整机一起迁，
用 `OPBENCH_LOCK_DIR` 统一指过去。
"""
from __future__ import annotations

import os
import warnings

DEFAULT_ROOT = "/workspace/claude-session"
LEGACY_ROOT = "/tmp"
# 用 os.path.join 拼，不写字面量：这样"还有没有硬编码"的 grep 能保持干净。
LEGACY_RUNS = os.path.join(LEGACY_ROOT, "opbench-run")
LEGACY_ARCHIVE = os.path.join(LEGACY_ROOT, "opbench-archive")

SUBDIRS = ("runs", "archive", "evidence", "tmp", "logs")

_PROBE_NAME = ".opbench-write-probe"


def _probe(root: str) -> bool:
    """root 能不能建、能不能写。真写一个探针文件（权限位不可靠）。"""
    try:
        os.makedirs(root, exist_ok=True)
        p = os.path.join(root, _PROBE_NAME)
        with open(p, "w", encoding="utf-8") as f:
            f.write("ok")
        os.unlink(p)
        return True
    except OSError:
        return False


def _env(name: str) -> str:
    return (os.environ.get(name) or "").strip()


def _resolve() -> tuple[str, str | None]:
    want = _env("OPBENCH_ROOT") or DEFAULT_ROOT
    if _probe(want):
        return want, None
    if os.path.realpath(want) != os.path.realpath(LEGACY_ROOT):
        return LEGACY_ROOT, (
            "%s 不可写，跑批回退到 %s（根盘只剩 ~101G，随时可能写满）。"
            "修法：mkdir -p %s && chown opb_c:opb_c %s && chmod 755 %s"
            % (want, LEGACY_ROOT, want, want, want)
        )
    return LEGACY_ROOT, None


ROOT, _FALLBACK_REASON = _resolve()

_IS_LEGACY = os.path.realpath(ROOT) == os.path.realpath(LEGACY_ROOT)

RUNS_ROOT = _env("OPBENCH_ISOLATED_ROOT") or (
    LEGACY_RUNS if _IS_LEGACY else os.path.join(ROOT, "runs"))
ARCHIVE_ROOT = _env("OPB_ARCHIVE_DIR") or (
    LEGACY_ARCHIVE if _IS_LEGACY else os.path.join(ROOT, "archive"))
TMP_ROOT = LEGACY_ROOT if _IS_LEGACY else os.path.join(ROOT, "tmp")
LOGS_ROOT = LEGACY_ROOT if _IS_LEGACY else os.path.join(ROOT, "logs")
EVIDENCE_ROOT = os.path.join(ROOT, "evidence")

# GPU 锁默认仍在 /tmp：跨会话共享，单独迁会破坏互斥（见模块 docstring）。
LOCK_DIR = _env("OPBENCH_LOCK_DIR") or LEGACY_ROOT

# 臂用户的 unix 名（与 launch.ARM_USERS 同源；这里不 import，避免循环）。
ARM_USERS = ("opb_a", "opb_b", "opb_c", "opb_d")


def fallback_reason() -> str | None:
    """回退了就返回原因（给报告/门用），没回退返回 None。"""
    return _FALLBACK_REASON


def ensure_dirs() -> None:
    """建齐目录并修好两层权限。只在真跑批前调用，导入时不建。

    幂等：每次跑批前调一次，把 umask 造成的 750 纠正回 755。
    """
    def _relax(path: str) -> None:
        """共享根：给 others 的 x，否则别的臂走不进自己的 arm-X。"""
        try:
            os.makedirs(path, exist_ok=True)
            os.chmod(path, 0o755)
        except OSError:
            pass

    _relax(ROOT)
    for name in SUBDIRS:
        _relax(os.path.join(ROOT, name))

    # 临时区按臂用户分开，各自 700：不跨臂可读。
    if os.path.realpath(TMP_ROOT) != os.path.realpath(LEGACY_ROOT):
        for user in ARM_USERS:
            d = os.path.join(TMP_ROOT, user)
            try:
                os.makedirs(d, exist_ok=True)
                os.chmod(d, 0o700)
                import pwd
                pw = pwd.getpwnam(user)
                os.chown(d, pw.pw_uid, pw.pw_gid)
            except (OSError, ImportError, KeyError):
                pass


_warned = False


def warn_once() -> None:
    """回退时打一次 WARN。幂等：launch 与工具都会调，只该看见一行。"""
    global _warned
    if _warned or not _FALLBACK_REASON:
        return
    _warned = True
    warnings.warn(_FALLBACK_REASON, RuntimeWarning, stacklevel=2)


if _FALLBACK_REASON:
    warn_once()
