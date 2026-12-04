#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""危险删除的**唯一入口**：任何 `rm -rf` 都该走这里。

## 为什么存在（2026-12-03 两次事故）

迁移 `/tmp` → `/workspace/claude-session` 时，验收脚本里写了一句

    rm -rf /workspace/claude-session/runs/arm-C/gemm-fp8-l1

本意是"清掉我刚跑 dry-run 产生的临时目录"，但那个路径里躺着**已经迁移
完成的真实跑批数据**（1880 个文件、3 轮 attempt）。删完才发现：
runs/ 被 gitignore、归档里没有副本、迁移前的 tar 只备份了代码 ——
**不可恢复**（事故 1）。

同一天，本工具自己的测试直接拿真实路径跑 `--apply`，而工具本身有
"祖先守卫恒不触发 / token 只查 basename / 软链提前 realpath" 等缺陷，
于是整个 `toolkit-opbench` 仓库被 rmtree（事故 2，已从 GitHub 恢复，
runs/ 下的 gitignored 内容丢失）。

## 它怎么做（这一版的核心承诺）

默认**只打印、不删**（dry-run）。要真删必须 `--apply`，且：

1. **软链语义**：`raw` 路径的**最后一级**若是软链，默认**拒绝**——因为
   "删链接"和"删它指向的东西"是两件事，混淆过一次（P0-1：删了 referent、
   链接还在）。确实只想删链接本身时，显式加 `--unlink-link`，此时只
   `unlink` 链接，**永不 realpath 后删 referent**。中间层软链会被解析并
   **醒目打印**（解析后的路径参与全部保护判断）。
2. **数据树**：`runs/ archive/ evidence/`（根解析与 `harness/paths.py` 同源，
   含 `OPBENCH_ISOLATED_ROOT` / `OPB_ARCHIVE_DIR` 覆盖与 `/tmp` 回退）下的
   一切 —— **拒绝**，除非同时给 `--force-data` **和**长得对得上的
   `--confirm-data-name <该目录名>`；而数据树**根目录本身**
   （`<ROOT>/runs` 等）**硬拒绝，任何 flag 都不行**（P0-2/P0-3）。
3. **仓库内容**：目标**自身是 git 根** → 硬拒绝；目标**位于任何 `.git` 根
   之下**（向上找）→ 拒绝（事故 2 的真实损失形态：整仓拦住了，仓里的一部分
   没拦）。确需清理仓内文件时显式 `--allow-in-repo`。
4. **祖先/浅路径**：目标是 `/`、`/tmp`、`/workspace`、`<ROOT>`、当前目录或
   仓库的祖先、数据树的祖先、挂载点 → **拒绝**；`/x`、`/x/y` 这种浅路径
   一律拒绝。
5. **路径由脚本推导**：`--from-src <SRC> --rel <REL>` 时目标 = `SRC/REL`，
   语法逃逸（`../`）和**软链逃逸**（从已存在目录穿出去）都拒绝（P0-5/M9）。
6. **TOCTOU**：不再"先 walk 统计再按路径 rmtree"。删除前把目标
   **原子 rename 进同一父目录下的隔离目录**，再用目录 fd + `O_NOFOLLOW`
   递归删；rename 前后复核 `(st_dev, st_ino)`，被替换就搬回去并拒绝。
   `summarize()` 只用于打印清单，不再参与删除决策。另有 flock 让同机
   `safe_rm` 实例串行。

## 用法

    # 1) 先看会删什么（默认，不删）
    python3 -m tools.safe_rm /path/to/thing

    # 2) 确认后真删（普通临时目录）
    python3 -m tools.safe_rm /path/to/thing --apply --yes

    # 3) 删除路径由源目录推导（推荐；杜绝手写）
    python3 -m tools.safe_rm --from-src <ROOT>/runs --rel arm-C/gemm-fp8-l1 --apply --yes

    # 4) 只删软链本身，绝不碰 referent
    python3 -m tools.safe_rm /path/to/link --unlink-link --apply --yes

    # 5) 确实要动数据树（极少用；两道确认，名字必须逐字对上）
    python3 -m tools.safe_rm <ROOT>/runs/arm-C/old --apply --yes \
        --force-data --confirm-data-name old

## 退出码

    0  成功（或 dry-run 已打印计划）
    1  被拒绝（保护规则命中）
    2  参数/路径错误（含根解析失败）
    3  需要交互确认但环境非交互
    4  删除中途失败（可能部分删除；会打印残留隔离目录）
"""
from __future__ import annotations

import argparse
import fcntl
import os
import random
import stat
import sys
import tempfile
import time

# ---------------------------------------------------------------------------
# 0. 根解析：**唯一真相源是 harness/paths.py**，本文件不再自己拼一套
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_HERE)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

DEFAULT_ROOT = "/workspace/claude-session"

# 永远不许删的绝对路径（及其自身）。
FORBIDDEN_EXACT = (
    "/", "/tmp", "/home", "/workspace", "/usr", "/var", "/opt", "/etc",
    "/root", "/dev", "/proc", "/sys", "/bin", "/sbin", "/lib",
)

# 目标名里出现这些 token，说明它大概率是跑批产物 → 额外确认。
DATA_NAME_TOKENS = ("attempt", "arm-", "skill", "results", "bench_std")

# 数据树**根目录**的名字：这些目录本身永远不许当删除目标（P0-2 硬拒绝）。
DATA_ROOT_NAMES = frozenset({"runs", "archive", "evidence"})

# 兼容 /tmp 旧树：它们可能还躺着未迁移的历史数据，删它同样要两道确认。
_LEGACY_DATA = (
    os.path.join("/tmp", "opbench-run"),
    os.path.join("/tmp", "opbench-archive"),
)

LOCK_TIMEOUT = 30.0


class Refused(Exception):
    """保护规则命中。"""


# ---------------------------------------------------------------------------
# 1. 根解析 / 数据树（与 harness/paths.py 同源）
# ---------------------------------------------------------------------------
def _paths():
    """导入 harness/paths.py。失败就退出——绝不退化成第二套实现。"""
    try:
        from harness import paths as P  # noqa: WPS433 (运行期导入，避免循环)
    except Exception as exc:  # pragma: no cover - 只在坏 checkout 里发生
        print(
            "ERROR: 无法导入 harness/paths.py（%s）。\n"
            "       本工具的根解析必须与跑批同源，不做第二套实现；\n"
            "       请从仓库根运行（python3 -m tools.safe_rm ...）或修好 checkout。"
            % exc,
            file=sys.stderr,
        )
        raise SystemExit(2)
    return P


def resolved_roots() -> dict:
    """当前生效的根（与 paths.py 逐字一致，含 /tmp 回退）。"""
    P = _paths()
    return {
        "root": os.path.realpath(P.ROOT),
        "runs": os.path.realpath(P.RUNS_ROOT),
        "archive": os.path.realpath(P.ARCHIVE_ROOT),
        "evidence": os.path.realpath(P.EVIDENCE_ROOT),
        "tmp": os.path.realpath(P.TMP_ROOT),
        "logs": os.path.realpath(P.LOGS_ROOT),
        "fallback": P.fallback_reason(),
    }


def data_roots() -> list[str]:
    """数据树（动它要 --force-data + --confirm-data-name）。

    runs/archive/evidence 三个根全部来自 `harness/paths.py`（同源）：
    `OPBENCH_ISOLATED_ROOT` / `OPB_ARCHIVE_DIR` 覆盖、`/tmp` 回退都在那边
    实现，这里只读结果。另外把 `/tmp` 旧树也列为保护对象（历史数据可能还在）。
    """
    r = resolved_roots()
    out = [r["runs"], r["archive"], r["evidence"]]
    for legacy in _LEGACY_DATA:
        lr = os.path.realpath(legacy)
        if lr not in out:
            out.append(lr)
    return out


def _root() -> str:
    """兼容旧接口：数据根（= paths.ROOT）。"""
    return resolved_roots()["root"]


# ---------------------------------------------------------------------------
# 2. 路径工具
# ---------------------------------------------------------------------------
def _within(path: str, parent: str) -> bool:
    """path 是否在 parent 之下（含 parent 自身）。realpath 比较。"""
    path = os.path.realpath(path)
    parent = os.path.realpath(parent)
    if path == parent:
        return True
    return path.startswith(parent.rstrip(os.sep) + os.sep)


def _within_eff(path: str, parent: str) -> bool:
    """同 `_within`，但**不解析 path 的最后一级**（软链按"链接所在位置"算）。

    `_split_target()` 给出的 `effective` 已经把父目录 realpath、最后一级保留
    原名，所以可直接做文本比较。软链放进数据树/仓库时，保护判断必须看
    **链接挂在哪**，而不是它指向哪 —— 否则 `runs/link` 会因为 referent 在
    `/tmp` 而绕过数据树保护。
    """
    p = os.path.normpath(path)
    parent = os.path.realpath(parent)
    if p == parent:
        return True
    return p.startswith(parent.rstrip(os.sep) + os.sep)


def _split_target(raw: str) -> tuple[str, str, str]:
    """把用户给的 raw 路径拆成 (raw_abs, effective, final_name)。

    **关键点（P0-1 的根因）**：绝不提前对最后一级 realpath。
    - `raw_abs`  刚性的绝对化（不解析软链），用于显示与"路径经过软链"提示；
    - `effective` = realpath(父目录) + 最后一级原名 —— 中间层软链被解析，
                  **最后一级保持原样**，于是 `os.path.islink(effective)` 是真的；
    """
    raw_abs = os.path.abspath(raw)
    parent = os.path.dirname(raw_abs) or os.sep
    name = os.path.basename(raw_abs)
    if name in ("", ".", ".."):
        raise ValueError("目标必须是一个具体条目，不能是 %r" % raw)
    return raw_abs, os.path.join(os.path.realpath(parent), name), name


def _repo_root_of(path: str) -> str | None:
    """从 path 往上找 `.git`，返回仓库根（含 path 自身）。"""
    cur = os.path.realpath(path)
    if not os.path.isdir(cur):
        cur = os.path.dirname(cur)
    while True:
        if os.path.exists(os.path.join(cur, ".git")):
            return cur
        parent = os.path.dirname(cur)
        if parent == cur:
            return None
        cur = parent


def _repo_root_of_eff(path: str) -> str | None:
    """从 `path` 的**父目录**往上找 `.git`（不解析 `path` 最后一级）。

    用于"目标在仓库内"判定：软链 `repo/link` 必须按链接所在位置算，
    否则它会因为 referent 在仓库外而绕过仓库保护。
    """
    cur = os.path.realpath(os.path.dirname(path) or os.sep)
    while True:
        if os.path.exists(os.path.join(cur, ".git")):
            return cur
        parent = os.path.dirname(cur)
        if parent == cur:
            return None
        cur = parent


def summarize(path: str) -> tuple[int, int, int]:
    """返回 (文件数, 目录数, 总字节)。**只用于打印**，不参与删除决策。

    不跟随软链；统计不到的条目跳过（不因此报错）。
    """
    if os.path.islink(path) or not os.path.isdir(path):
        try:
            return 1, 0, os.lstat(path).st_size
        except OSError:
            return 0, 0, 0
    files = dirs = size = 0
    for root, dnames, fnames in os.walk(path, onerror=lambda e: None):
        dirs += len(dnames)
        for name in fnames:
            files += 1
            try:
                size += os.lstat(os.path.join(root, name)).st_size
            except OSError:
                pass
    return files, dirs, size


def human(n: int) -> str:
    for unit in ("B", "K", "M", "G", "T"):
        if n < 1024 or unit == "T":
            return ("%d%s" % (n, unit)) if unit == "B" else ("%.1f%s" % (n, unit))
        n /= 1024.0
    return "%dB" % n


def refuse(msg: str) -> int:
    print("REFUSED: %s" % msg, file=sys.stderr)
    return 1


# ---------------------------------------------------------------------------
# 3. 删除实现：隔离目录 + 目录 fd + O_NOFOLLOW + inode 复核（TOCTOU）
# ---------------------------------------------------------------------------
def _rmtree_at(pfd: int, name: str) -> None:
    """在目录 fd 下递归删除 name。**不跟随软链**（软链当普通文件 unlink）。"""
    st = os.stat(name, dir_fd=pfd, follow_symlinks=False)
    if not stat.S_ISDIR(st.st_mode):
        os.unlink(name, dir_fd=pfd)
        return
    fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=pfd)
    try:
        for entry in list(os.scandir(fd)):
            _rmtree_at(fd, entry.name)
    finally:
        os.close(fd)
    os.rmdir(name, dir_fd=pfd)


def delete_target(target: str) -> str:
    """原子删除 target（最后一级不解析软链）。

    流程：lstat → 记 inode → rename 进同父目录的隔离目录 → 复核 inode →
    用目录 fd 递归删。rename 之后原始路径立刻不可达，因此"先 walk 再按路径
    删"那个秒级窗口被消掉；写盘方即使此刻还在写，也写不到被隔离的 inode。
    """
    parent = os.path.dirname(target) or os.sep
    name = os.path.basename(target)
    pfd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        st0 = os.stat(name, dir_fd=pfd, follow_symlinks=False)

        # 软链：只 unlink 链接本身，绝不动 referent。
        if stat.S_ISLNK(st0.st_mode):
            os.unlink(name, dir_fd=pfd)
            return "UNLINKED LINK（只删链接，referent 未动）"

        qname = ".safe_rm-q-%d-%06x" % (os.getpid(), random.randrange(1 << 24))
        os.mkdir(qname, 0o700, dir_fd=pfd)
        qfd = os.open(qname, os.O_RDONLY | os.O_DIRECTORY, dir_fd=pfd)
        try:
            os.rename(name, name, src_dir_fd=pfd, dst_dir_fd=qfd)
            st1 = os.stat(name, dir_fd=qfd, follow_symlinks=False)
            if (st0.st_dev, st0.st_ino) != (st1.st_dev, st1.st_ino):
                # 检查与搬移之间被换了：搬回去，拒绝。
                try:
                    os.rename(name, name, src_dir_fd=qfd, dst_dir_fd=pfd)
                except OSError:
                    pass
                raise Refused(
                    "目标在检查与搬移之间被替换（inode %d:%d → %d:%d），已撤销；"
                    "请重查后再删: %s"
                    % (st0.st_dev, st0.st_ino, st1.st_dev, st1.st_ino, target))
            _rmtree_at(qfd, name)
        finally:
            os.close(qfd)
            try:
                os.rmdir(qname, dir_fd=pfd)
            except OSError:
                print("WARN: 隔离目录非空，已保留（不是数据丢失）: %s"
                      % os.path.join(parent, qname), file=sys.stderr)
    finally:
        os.close(pfd)
    return "DELETED"


# ---------------------------------------------------------------------------
# 4. 并发：同机 safe_rm 串行（flock，超时即拒绝）
# ---------------------------------------------------------------------------
def _acquire_lock():
    path = os.path.join(tempfile.gettempdir(), "opbench-safe-rm.lock")
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    deadline = time.time() + LOCK_TIMEOUT
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except OSError:
            if time.time() >= deadline:
                os.close(fd)
                raise Refused("另一个 safe_rm 正在运行（锁 %s 拿不到），拒绝并发删除" % path)
            time.sleep(0.1)


# ---------------------------------------------------------------------------
# 5. 主流程
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="safe_rm", description="危险删除的唯一入口（默认 dry-run）")
    p.add_argument("target", nargs="?", help="要删除的路径（或配合 --from-src 省略）")
    p.add_argument("--from-src", help="源目录；与 --rel 一起推导目标，杜绝手写路径")
    p.add_argument("--rel", help="相对 --from-src 的路径")
    p.add_argument("--apply", action="store_true", help="真的删（默认只打印）")
    p.add_argument("--yes", action="store_true", help="跳过普通交互确认")
    p.add_argument("--force-data", action="store_true",
                   help="允许动数据树（**必须**同时给 --confirm-data-name）")
    p.add_argument("--confirm-data-name", metavar="NAME",
                   help="第二道确认：逐字给出目标的最后一级目录名")
    p.add_argument("--unlink-link", action="store_true",
                   help="目标是软链时，只删链接本身（永不碰 referent）")
    p.add_argument("--allow-in-repo", action="store_true",
                   help="允许删除 git 仓库内的普通条目（默认拒绝；仓库根永远拒绝）")
    a = p.parse_args(argv)

    # ---- 1. 根解析（失败即退出，保证与 paths.py 同源）
    roots = resolved_roots()
    print("根解析（来自 harness/paths.py）:")
    print("  ROOT      : %s" % roots["root"])
    print("  runs      : %s" % roots["runs"])
    print("  archive   : %s" % roots["archive"])
    print("  evidence  : %s" % roots["evidence"])
    if roots["fallback"]:
        print("  ⚠ 回退原因 : %s" % roots["fallback"])

    # ---- 2. 定目标：优先由脚本推导，其次接受显式路径
    if a.from_src or a.rel:
        if not (a.from_src and a.rel):
            print("ERROR: --from-src 与 --rel 必须同时给", file=sys.stderr)
            return 2
        if not os.path.isdir(a.from_src):
            print("ERROR: --from-src 不是目录: %s" % a.from_src, file=sys.stderr)
            return 2
        if os.path.isabs(a.rel):
            print("ERROR: --rel 必须是相对路径: %s" % a.rel, file=sys.stderr)
            return 2
        src = os.path.realpath(a.from_src)
        try:
            raw_abs, target, name = _split_target(os.path.join(src, a.rel))
        except ValueError as exc:
            print("ERROR: %s" % exc, file=sys.stderr)
            return 2
        # 推导结果必须仍在源目录下。**一道守卫同时挡两种逃逸**：
        #   * 语法逃逸：--rel 里写 ../../ ；
        #   * 软链逃逸：源目录里有个软链指向外面，--rel 从它穿出去。
        # `_within_eff` 只解析父目录、不解析最后一级，所以目标不存在
        #   （只可能是"将创建"的路径）时也能判。
        if target == src or not _within_eff(target, src):
            print("ERROR: 推导出的目标跑出了源目录（语法/软链逃逸）: %s" % target,
                  file=sys.stderr)
            return 2
        if a.target and os.path.abspath(a.target) != raw_abs:
            print("ERROR: 显式 target 与推导结果不一致，拒绝：\n  target=%s\n  推导=%s"
                  % (os.path.abspath(a.target), raw_abs), file=sys.stderr)
            return 2
        print("目标（由 %s + %s 推导）: %s" % (a.from_src, a.rel, raw_abs))
    elif a.target:
        try:
            raw_abs, target, name = _split_target(a.target)
        except ValueError as exc:
            print("ERROR: %s" % exc, file=sys.stderr)
            return 2
        print("目标（显式传入）: %s" % raw_abs)
    else:
        print("ERROR: 需要 target，或 --from-src + --rel", file=sys.stderr)
        return 2

    if raw_abs != target:
        print("  ⚠ 路径经过软链，已解析: %s → %s" % (raw_abs, target))
    print("  实际目标 : %s" % target)

    # ---- 3. 存在性（用 lstat 语义：软链本身存在即可）
    if not os.path.lexists(target):
        print("ERROR: 目标不存在: %s" % target, file=sys.stderr)
        return 2

    # ---- 4. 软链语义（P0-1）
    is_link = os.path.islink(target)
    if is_link and not a.unlink_link:
        return refuse(
            "目标是软链，删除语义不明确：删链接本身，还是删它指向的东西？\n"
            "  %s → %s\n"
            "  只想删链接本身（referent 不动）: 加 --unlink-link\n"
            "  想删 referent: 请自己确认路径后直接对 referent 跑本工具"
            % (target, os.path.realpath(target)))

    # ---- 5. 硬保护：绝对禁止的路径
    if target in {os.path.realpath(x) for x in FORBIDDEN_EXACT}:
        return refuse("目标是系统/根级目录，绝不删除: %s" % target)

    if target == roots["root"]:
        return refuse("目标是数据根 %s 本身" % roots["root"])

    # 数据树根目录本身：硬拒绝，任何 flag 都不行（P0-2）
    droots = data_roots()
    for d in droots:
        if target == d or os.path.realpath(target) == d:
            return refuse("目标是数据树根目录本身，硬拒绝（任何 flag 都不行）: %s" % d)
    # 目标是数据树的祖先：同样硬拒绝
    for d in droots:
        if d != target and _within(d, target):
            return refuse("目标是数据树 %s 的祖先，绝不删除: %s" % (d, target))
    # 目标是本工具所在仓库或其祖先：绝不允许（事故 2 的形态）
    if _within(_REPO_ROOT, target):
        return refuse("目标包含本工具所在仓库 %s，绝不删除: %s" % (_REPO_ROOT, target))

    # ---- 6. 祖先保护：目标不能是 CWD / 仓库根 / 数据根的祖先
    cwd = os.path.realpath(os.getcwd())
    if _within(cwd, target):
        return refuse("目标包含当前工作目录，绝不删除: %s ⊃ %s" % (target, cwd))

    # 目标自身就是一个 git 仓库根 → 删它等于删整个仓库（硬拒绝）
    if os.path.isdir(target) and os.path.exists(os.path.join(target, ".git")):
        return refuse("目标是 git 仓库根，删它等于删整个仓库: %s" % target)

    # 目标在某个已存在仓库的祖先上 → 拒绝（cwd 仓库 / 本工具仓库）
    for base in (cwd, _REPO_ROOT):
        rr = _repo_root_of(base)
        if rr and _within(rr, target):
            return refuse("目标是仓库 %s 的祖先，绝不删除: %s" % (rr, target))

    # 深度闸：/x 与 /x/y 这种浅路径一律不许删（防手滑打错一级目录）
    depth = len([x for x in target.split(os.sep) if x])
    if depth <= 2:
        return refuse("目标深度只有 %d 级（%s），太浅，拒绝删除" % (depth, target))

    # 挂载点：rename 会 EBUSY，也不该由本工具删
    if not is_link and os.path.ismount(target):
        return refuse("目标是挂载点，绝不删除: %s" % target)

    # ---- 7. 仓库内容保护（P0-4）：目标在**任何** .git 根之下
    under_repo = _repo_root_of_eff(target)
    if under_repo and not a.allow_in_repo:
        return refuse(
            "目标位于 git 仓库 %s 之内。仓里的一部分也是仓库内容"
            "（事故 2 丢的就是仓内 runs/trace.jsonl 这类 gitignored 文件）。\n"
            "  确需清理仓内普通文件，显式加 --allow-in-repo（仓库根永远拒绝）。"
            % under_repo)

    # ---- 8. 数据树保护（P0-2/P0-3）：runs/archive/evidence
    in_data = [d for d in droots if _within_eff(target, d)]
    if in_data:
        if not a.force_data:
            return refuse(
                "目标在数据树内（%s）。这里放的是跑批产物，删了不可恢复"
                "（runs/ 被 gitignore、归档里未必有副本）。\n"
                "  真要从数据树里删东西，必须同时给"
                " --force-data --confirm-data-name <目录名> --yes。\n"
                "  2026-12-03 就是在这里删掉了 arm-C/gemm-fp8-l1 的 1880 个文件。"
                % ", ".join(in_data))

    # ---- 9. 名字确认：数据树 / 跑批产物命名，都必须逐字确认目标名
    hits = [t for t in DATA_NAME_TOKENS if t in target]
    need_name = bool(in_data or hits)
    if need_name:
        want = name
        got = (a.confirm_data_name or "").strip()
        if not got:
            return refuse(
                "路径含数据树/跑批产物标记（在数据树内=%s，名字标记=%s），"
                "需要 --confirm-data-name %s 二次确认: %s"
                % ("yes" if in_data else "no", ",".join(hits) or "-", want, target))
        if got != want:
            return refuse("--confirm-data-name 与目标名不一致：%r != %r" % (got, want))
    if a.force_data and not in_data:
        print("  提示: --force-data 给了，但目标不在数据树内（忽略）")

    # ---- 10. 打印清单（无论删不删都打印；清单只用于人读）
    files, dirs, size = summarize(target)
    print("  文件数 : %d" % files)
    print("  目录数 : %d" % dirs)
    print("  总大小 : %s (%d bytes)" % (human(size), size))
    print("  在数据树内 : %s" % ("YES ⚠" if in_data else "no"))
    print("  force-data : %s" % ("YES" if a.force_data else "no"))
    print("  名字标记   : %s" % (",".join(hits) if hits else "-"))
    print("  软链       : %s" % ("YES（只删链接）" if is_link else "no"))
    print("  在仓库内   : %s" % (under_repo or "no"))
    if files == 0 and dirs == 0 and not is_link:
        print("  提示: 目标为空")

    # ---- 11. 真正删除（默认不删）
    if not a.apply:
        print("\n[dry-run] 未删除任何东西。确认无误后加 --apply --yes 重跑。")
        return 0

    if not a.yes:
        if not sys.stdin.isatty():
            print("REFUSED: 需要交互确认但当前非交互；请显式加 --yes", file=sys.stderr)
            return 3
        ans = input("\n确认删除以上路径？输入 yes 继续：").strip()
        if ans != "yes":
            print("已取消。")
            return 1

    lock_fd = None
    try:
        lock_fd = _acquire_lock()
        outcome = delete_target(target)
    except Refused as exc:
        return refuse(str(exc))
    except OSError as exc:
        print("ERROR: 删除失败（可能部分删除，请检查）: %s: %s"
              % (target, exc), file=sys.stderr)
        return 4
    finally:
        if lock_fd is not None:
            os.close(lock_fd)

    print("\n%s: %s" % (outcome, target))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
