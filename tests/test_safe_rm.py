#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""`tools/safe_rm.py` 的回归测试：**两条真实事故 + 十条守卫都必须真红**。

    python3 -m pytest tests/test_safe_rm.py -q
    python3 tests/test_safe_rm.py            # 也能直接跑

## 为什么这么写（对上一版"纸糊测试"的修正）

上一版 10 个变异里有 6 个仍是绿的：事故 1 的用例实际被**名字 token** 拦下
（数据树检查删掉也照样绿）、CWD/祖先无覆盖、`--from-src` 逃逸用例因目标
不存在被"存在性"兜住。这一版每条守卫都有**只依赖它自己**的用例：

* 数据树用例用**不含任何 token 的名字**（`runs/plain`），且只给
  `--confirm-data-name` 不给 `--force-data` —— 只有"数据树检查"能拦；
* CWD 祖先、仓库子目录、数据树根自身、`--allow-in-repo` 下的仓库根，
  各有独立用例；
* `--from-src` 逃逸的目标**预先创建**，删掉校验就会真的被删；
* 软链两条：默认拒绝（referent 必须完好）+ `--unlink-link` 只删链接。

硬规矩不变：

* **只用 tmp_path，绝不出现真实数据路径**（grep 断言见
  `test_no_real_paths_in_fixtures`）；
* 每个用例都重放事故命令，断言 rc != 0 且目标仍存在。
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
TOOL = REPO / "tools" / "safe_rm.py"


def _load_tool_module():
    """只加载模块定义（模块级不解析根、不建目录）。"""
    spec = importlib.util.spec_from_file_location("safe_rm_under_test", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_tool(*args, root: Path, cwd: Path | None = None, env_extra=None):
    """以子进程跑工具：返回 subprocess.CompletedProcess。"""
    env = dict(os.environ)
    env["OPBENCH_ROOT"] = str(root)
    env["PYTHONPATH"] = str(REPO)
    env.pop("OPBENCH_ISOLATED_ROOT", None)
    env.pop("OPB_ARCHIVE_DIR", None)
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [sys.executable, str(TOOL), *[str(a) for a in args]],
        capture_output=True, text=True, env=env,
        cwd=str(cwd or REPO),
    )


@pytest.fixture()
def tree(tmp_path: Path):
    """一个假的数据根 + 假仓库，形状与真实一致。"""
    root = tmp_path / "root"
    (root / "runs" / "arm-C" / "gemm-fp8-l1" / "attempt-1" / "results").mkdir(parents=True)
    (root / "runs" / "arm-C" / "gemm-fp8-l1" / "attempt-1" / "results" / "bench_std.json").write_text("x")
    # **无 token 名字**的数据树目录：只有"数据树检查"能拦（变异 M1 用）
    (root / "runs" / "plain").mkdir(parents=True)
    (root / "runs" / "plain" / "data.bin").write_text("d")
    (root / "archive").mkdir()
    (root / "evidence" / "exp1").mkdir(parents=True)
    (root / "evidence" / "exp1" / "e.json").write_text("e")
    (root / "tmp" / "_drydeleteme" / "z").mkdir(parents=True)
    (root / "tmp" / "_drydeleteme" / "z" / "f").write_text("y")
    (root / "tmp" / "_keepme").mkdir()
    (root / "tmp" / "_keepme" / "f").write_text("k")
    (root / "tmp" / "_cwdtest" / "child").mkdir(parents=True)
    (root / "tmp" / "_cwdtest" / "child" / "f").write_text("c")
    (root / "outside").mkdir()
    (root / "outside" / "evil.txt").write_text("should not be deleted")
    (root / "tmp" / "_lnk").symlink_to(root / "outside")

    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    (repo / "f.txt").write_text("r")
    (repo / "subpkg" / "runs").mkdir(parents=True)
    (repo / "subpkg" / "runs" / "trace.jsonl").write_text("trace")
    (repo / "harness").mkdir()
    (repo / "harness" / "x.py").write_text("x")
    # 软链：link → victim（victim 是目录，里面有珍贵文件）
    (tmp_path / "x" / "victim").mkdir(parents=True)
    (tmp_path / "x" / "victim" / "precious.txt").write_text("precious")
    (tmp_path / "x" / "link").symlink_to(tmp_path / "x" / "victim")
    return {"root": root, "repo": repo, "tmp": tmp_path}


# ---------------------------------------------------------------------------
# 事故 1：删数据树
# ---------------------------------------------------------------------------
def test_incident_1_data_tree_refused(tree):
    """事故 1 重放：删 <ROOT>/runs/arm-C/<task> 必须被拒。"""
    target = tree["root"] / "runs" / "arm-C" / "gemm-fp8-l1"
    r = run_tool(target, "--apply", "--yes", root=tree["root"])
    assert r.returncode == 1, r.stdout + r.stderr
    assert target.is_dir(), "数据树被删了！"
    assert "REFUSED" in r.stderr


def test_incident_1b_data_tree_without_token_name_refused(tree):
    """**变异 M1 的靶子**：名字不含 token 的数据树目录也必须被数据树检查拦下。"""
    target = tree["root"] / "runs" / "plain"
    # 只给名字确认，**不给** --force-data：只有数据树检查能拦
    r = run_tool(target, "--apply", "--yes",
                 "--confirm-data-name", "plain", root=tree["root"])
    assert r.returncode == 1, r.stdout + r.stderr
    assert target.is_dir(), "数据树被删了！"


def test_data_root_itself_hard_refused(tree):
    """**变异 M2**：数据树根目录本身，即使给全所有 flag 也硬拒。"""
    for name in ("runs", "archive", "evidence"):
        target = tree["root"] / name
        r = run_tool(target, "--apply", "--yes", "--force-data",
                     "--confirm-data-name", name, root=tree["root"])
        assert r.returncode == 1, (name, r.stdout + r.stderr)
        assert target.is_dir(), "数据树根 %s 被删了！" % name


def test_evidence_tree_protected(tree):
    """事故 1 的同类：evidence/ 也必须算数据树。"""
    target = tree["root"] / "evidence" / "exp1"
    r = run_tool(target, "--apply", "--yes", root=tree["root"])
    assert r.returncode == 1, r.stdout + r.stderr
    assert (target / "e.json").is_file()


def test_force_data_alone_refused(tree):
    """**变异 M6**：只给 --force-data 不够，必须再给 --confirm-data-name。"""
    target = tree["root"] / "runs" / "plain"
    r = run_tool(target, "--apply", "--yes", "--force-data", root=tree["root"])
    assert r.returncode == 1, r.stdout + r.stderr
    assert target.is_dir()


def test_force_data_wrong_name_refused(tree):
    """**变异 M7**：--confirm-data-name 的名字必须逐字匹配。"""
    target = tree["root"] / "runs" / "plain"
    r = run_tool(target, "--apply", "--yes", "--force-data",
                 "--confirm-data-name", "plain-WRONG", root=tree["root"])
    assert r.returncode == 1, r.stdout + r.stderr
    assert target.is_dir()


def test_force_data_right_name_can_delete(tree):
    """正对照：两道确认齐全时，数据树里的真删除必须能发生（不能过度拦截）。"""
    target = tree["root"] / "runs" / "plain"
    r = run_tool(target, "--apply", "--yes", "--force-data",
                 "--confirm-data-name", "plain", root=tree["root"])
    assert r.returncode == 0, r.stdout + r.stderr
    assert not target.exists(), "两道确认齐全却没删"


# ---------------------------------------------------------------------------
# 事故 2：仓库
# ---------------------------------------------------------------------------
def test_incident_2_git_repo_root_refused(tree):
    """事故 2 重放：目标是 git 仓库根必须被拒。"""
    r = run_tool(tree["repo"], "--apply", "--yes", root=tree["root"])
    assert r.returncode == 1, r.stdout + r.stderr
    assert tree["repo"].is_dir(), "仓库被删了！"
    assert (tree["repo"] / "f.txt").is_file()


def test_repo_root_refused_even_with_allow_in_repo(tree):
    """**变异 M10**：仓库根是硬拒，--allow-in-repo 也不能放行。"""
    r = run_tool(tree["repo"], "--apply", "--yes", "--allow-in-repo", root=tree["root"])
    assert r.returncode == 1, r.stdout + r.stderr
    assert (tree["repo"] / "f.txt").is_file()


def test_incident_2c_repo_subdir_refused(tree):
    """**变异 M4**：事故 2 的真实损失形态 —— 仓里的一部分也是仓库内容。"""
    target = tree["repo"] / "subpkg"
    r = run_tool(target, "--apply", "--yes", root=tree["root"])
    assert r.returncode == 1, r.stdout + r.stderr
    assert (tree["repo"] / "subpkg" / "runs" / "trace.jsonl").is_file(), "trace.jsonl 没了！"


def test_incident_2d_repo_nested_dir_refused(tree):
    """**变异 M4**：仓内更深一层（repo/harness）同样拒。"""
    target = tree["repo"] / "harness"
    r = run_tool(target, "--apply", "--yes", root=tree["root"])
    assert r.returncode == 1, r.stdout + r.stderr
    assert (target / "x.py").is_file()


def test_repo_subdir_deletable_with_explicit_allow(tree):
    """正对照：确需清理仓内普通文件时，--allow-in-repo 能放行。"""
    target = tree["repo"] / "harness"
    r = run_tool(target, "--apply", "--yes", "--allow-in-repo", root=tree["root"])
    assert r.returncode == 0, r.stdout + r.stderr
    assert not target.exists()


# ---------------------------------------------------------------------------
# CWD / 祖先 / 浅路径
# ---------------------------------------------------------------------------
def test_cwd_ancestor_refused(tree):
    """**变异 M3**：目标包含 cwd 必须拒（删了会把当前工作目录端掉）。"""
    parent = tree["root"] / "tmp" / "_cwdtest"
    child = parent / "child"
    r = run_tool(parent, "--apply", "--yes", root=tree["root"], cwd=child)
    assert r.returncode == 1, r.stdout + r.stderr
    assert parent.is_dir(), "cwd 的祖先被删了！"


@pytest.mark.parametrize("shallow", ["/tmp", "/workspace", "/"])
def test_shallow_paths_refused(tree, shallow):
    """浅路径一律拒（防手滑打错一级）。"""
    r = run_tool(shallow, "--apply", "--yes", root=tree["root"])
    assert r.returncode != 0, "%s 竟然被允许删除" % shallow


def test_target_that_contains_data_tree_refused(tree, tmp_path):
    """**变异 M3b**：目标是数据树的**祖先**（删了会连带端掉数据树）→ 拒绝。

    形状：`OPBENCH_ISOLATED_ROOT=<outer>/data/runs`，目标 `<outer>/data`。
    数据树检查（在数据树"之内"）拦不到祖先，只有祖先保护能拦。
    """
    outer = tmp_path / "outer"
    runs = outer / "data" / "runs"
    (runs / "arm-A" / "t" / "attempt-1").mkdir(parents=True)
    (runs / "arm-A" / "t" / "attempt-1" / "x.json").write_text("x")
    r = run_tool(outer / "data", "--apply", "--yes", root=tree["root"],
                 env_extra={"OPBENCH_ISOLATED_ROOT": str(runs)})
    assert r.returncode == 1, r.stdout + r.stderr
    assert (runs / "arm-A" / "t" / "attempt-1" / "x.json").is_file(), \
        "删数据树的祖先把数据树端掉了！"


# ---------------------------------------------------------------------------
# 软链（P0-1）
# ---------------------------------------------------------------------------
def test_incident_1e_symlink_refused_and_referent_intact(tree):
    """**变异 M5**：目标是软链 → 默认拒绝；referent 必须完好。"""
    link = tree["tmp"] / "x" / "link"
    r = run_tool(link, "--apply", "--yes", root=tree["root"])
    assert r.returncode == 1, r.stdout + r.stderr
    assert link.is_symlink(), "链接本身被删了（默认应拒绝）"
    assert (tree["tmp"] / "x" / "victim" / "precious.txt").is_file(), \
        "referent 被删了 —— 这就是 P0-1"


def test_unlink_link_only_removes_link(tree):
    """**变异 M9**（原始 P0-1 行为回归）：--unlink-link 只删链接，referent 不动。"""
    link = tree["tmp"] / "x" / "link"
    victim = tree["tmp"] / "x" / "victim"
    r = run_tool(link, "--unlink-link", "--apply", "--yes", root=tree["root"])
    assert r.returncode == 0, r.stdout + r.stderr
    assert not link.is_symlink(), "链接没删掉"
    assert (victim / "precious.txt").is_file(), "referent 被删了 —— P0-1 回归！"


def test_symlink_inside_data_tree_needs_force(tree):
    """数据树里的软链也不放行（只删链接也是动数据树）。"""
    link = tree["root"] / "runs" / "arm-C" / "link-to-nothing"
    link.symlink_to(tree["tmp"] / "x" / "victim")
    r = run_tool(link, "--unlink-link", "--apply", "--yes", root=tree["root"])
    assert r.returncode == 1, r.stdout + r.stderr
    assert link.is_symlink()


# ---------------------------------------------------------------------------
# --from-src 推导（P0-5 / 变异 M8）
# ---------------------------------------------------------------------------
def test_from_src_derivation_dry_run(tree):
    """--from-src + --rel 从源目录推导，杜绝手写路径（dry-run 不删）。"""
    r = run_tool("--from-src", tree["root"] / "tmp", "--rel", "_keepme",
                 root=tree["root"])
    assert r.returncode == 0, r.stdout + r.stderr
    assert "推导" in (r.stdout + r.stderr)
    assert (tree["root"] / "tmp" / "_keepme").is_dir(), "dry-run 不该删"


def test_from_src_syntactic_escape_refused(tree):
    """**变异 M8**：--rel 用 ../ 逃出源目录，目标**已存在**，必须拒。"""
    outside = tree["root"] / "outside"
    assert outside.is_dir()                     # 目标存在，存在性挡不住
    r = run_tool("--from-src", tree["root"] / "tmp", "--rel", "../outside",
                 "--apply", "--yes", root=tree["root"])
    assert r.returncode == 2, r.stdout + r.stderr
    assert (outside / "evil.txt").is_file(), "逃逸成功删掉了源目录外的东西！"


def test_from_src_symlink_escape_refused(tree):
    """**变异 M8**：从已存在目录软链穿出去（lnk → ../outside）也必须拒。"""
    outside = tree["root"] / "outside"
    (outside / "deep").mkdir()
    (outside / "deep" / "f").write_text("f")
    # _lnk 已指向 outside
    r = run_tool("--from-src", tree["root"] / "tmp", "--rel", "_lnk/deep",
                 "--apply", "--yes", root=tree["root"])
    assert r.returncode == 2, r.stdout + r.stderr
    assert (outside / "deep" / "f").is_file(), "软链逃逸删掉了源目录外的东西！"


def test_from_src_target_must_match_explicit_target(tree):
    """显式 target 与推导结果不一致 → 参数错误。"""
    r = run_tool("--from-src", tree["root"] / "tmp", "--rel", "_keepme",
                 tree["root"] / "tmp" / "_drydeleteme", root=tree["root"])
    assert r.returncode == 2, r.stdout + r.stderr


# ---------------------------------------------------------------------------
# 正常路径 / 基本行为（不能过度拦截）
# ---------------------------------------------------------------------------
def test_deep_temp_dir_deletable(tree):
    target = tree["root"] / "tmp" / "_drydeleteme"
    r = run_tool(target, "--apply", "--yes", root=tree["root"])
    assert r.returncode == 0, r.stdout + r.stderr
    assert not target.exists()


def test_dry_run_never_deletes(tree):
    target = tree["root"] / "tmp" / "_keepme"
    r = run_tool(target, root=tree["root"])
    assert r.returncode == 0
    assert target.is_dir(), "dry-run 竟然删了东西"
    assert "dry-run" in (r.stdout + r.stderr).lower()


def test_missing_target_is_error(tree):
    r = run_tool(tree["root"] / "tmp" / "nope", "--apply", "--yes", root=tree["root"])
    assert r.returncode == 2


def test_apply_without_yes_is_noninteractive_refusal(tree):
    target = tree["root"] / "tmp" / "_keepme"
    r = run_tool(target, "--apply", root=tree["root"])
    assert r.returncode == 3, r.stdout + r.stderr
    assert target.is_dir()


# ---------------------------------------------------------------------------
# TOCTOU：rename-into-quarantine + inode 复核（不靠路径再删）
# ---------------------------------------------------------------------------
def test_delete_uses_rename_and_inode_recheck(tmp_path, monkeypatch):
    """删除前把目标换掉（模拟竞态）→ 必须撤销并拒绝，不能删错东西。"""
    mod = _load_tool_module()
    target = tmp_path / "victim"
    target.mkdir()
    (target / "real.txt").write_text("real")

    real_rename = os.rename
    swapped = {"done": False}

    def rename_then_swap(src, dst, *args, **kwargs):
        # 在"检查完 inode、正要搬进隔离目录"的窗口里把 target 换成另一个 inode
        if not swapped["done"] and kwargs.get("src_dir_fd") is not None:
            swapped["done"] = True
            decoy = tmp_path / "decoy"
            decoy.mkdir()
            (decoy / "decoy.txt").write_text("decoy")
            # 把真目录挪走，换成诱饵（同名字）
            real_rename(str(target), str(tmp_path / "stashed"))
            real_rename(str(decoy), str(target))
        return real_rename(src, dst, *args, **kwargs)

    monkeypatch.setattr(mod.os, "rename", rename_then_swap)
    with pytest.raises(mod.Refused):
        mod.delete_target(str(target))
    assert (tmp_path / "stashed" / "real.txt").is_file(), "真目录被删了！"
    assert (target / "decoy.txt").is_file(), "诱饵被删了（应撤销并保留）"


def test_delete_never_deletes_referent_via_bare_path(tmp_path):
    """delete_target 直接给软链：只 unlink，referent 必须完好（P0-1 单元层）。"""
    mod = _load_tool_module()
    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "p.txt").write_text("p")
    link = tmp_path / "link"
    link.symlink_to(victim)
    out = mod.delete_target(str(link))
    assert "UNLINKED LINK" in out
    assert not link.is_symlink()
    assert (victim / "p.txt").is_file(), "referent 被删了！"


def test_rmtree_does_not_follow_symlinks_inside_tree(tree):
    """删一棵树时，树内的软链只能 unlink，**绝不能顺着它删 referent**。

    这是 P0-1 的"树内版本"：`rm -rf dir` 的经典灾难就是 dir 里有个
    指向数据树的软链。safe_rm 用目录 fd + O_NOFOLLOW 递归，软链当普通文件删。
    """
    data = tree["root"] / "runs" / "plain"          # 数据树里的东西，必须活着
    holder = tree["root"] / "tmp" / "_holder"
    holder.mkdir()
    (holder / "link-to-runs").symlink_to(data)
    (holder / "normal.txt").write_text("n")
    r = run_tool(holder, "--apply", "--yes", root=tree["root"])
    assert r.returncode == 0, r.stdout + r.stderr
    assert not holder.exists(), "holder 没删掉"
    assert (data / "data.bin").is_file(), "顺着树内软链把数据树删了 —— P0-1 变体！"


def test_parent_symlink_into_data_tree_is_detected(tree):
    """经"父目录软链"绕进数据树，也必须被识别为在数据树内。"""
    alias = tree["tmp"] / "_alias"
    alias.symlink_to(tree["root"] / "runs")
    target = alias / "plain"                        # 实际 = <ROOT>/runs/plain
    r = run_tool(target, "--apply", "--yes", root=tree["root"])
    assert r.returncode == 1, r.stdout + r.stderr
    assert (tree["root"] / "runs" / "plain" / "data.bin").is_file()


# ---------------------------------------------------------------------------
# 与 harness/paths.py 同源（P0-3）
# ---------------------------------------------------------------------------
def test_roots_match_paths_module(tmp_path):
    """safe_rm 的根必须与 harness/paths.py 逐字相等（含 /tmp 回退）。"""
    code = r"""
import json, sys
sys.path.insert(0, %r)
from tools import safe_rm as S
from harness import paths as P
print(json.dumps({
  "safe": S.resolved_roots(),
  "data": S.data_roots(),
  "paths": {"root": P.ROOT, "runs": P.RUNS_ROOT,
            "archive": P.ARCHIVE_ROOT, "evidence": P.EVIDENCE_ROOT},
}))
""" % str(REPO)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       env={**os.environ, "OPBENCH_ROOT": "/proc/nonexistent"},
                       cwd=str(REPO))
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout.strip().splitlines()[-1])
    safe, paths = got["safe"], got["paths"]
    # 根必须相等（/proc/nonexistent 不可写 → 两边都回退 /tmp）
    assert safe["root"] == paths["root"], (safe, paths)
    assert safe["runs"] == paths["runs"], (safe, paths)
    assert safe["archive"] == paths["archive"], (safe, paths)
    assert safe["evidence"] == paths["evidence"], (safe, paths)
    assert safe["fallback"], "应该回退却没回退"
    # 回退后保护的数据树必须指向 paths.py 实际在用的那棵，而不是 /proc/nonexistent
    assert paths["root"] == "/tmp"
    assert "/tmp/opbench-run" in got["data"]
    assert "/tmp/opbench-archive" in got["data"]
    assert not any("/proc/nonexistent" in d for d in got["data"])


def test_env_overrides_are_honored(tmp_path, monkeypatch):
    """OPBENCH_ISOLATED_ROOT / OPB_ARCHIVE_DIR 与 paths.py 同源生效。

    注意用 `monkeypatch.setenv` 而不是 `os.environ.setdefault`：全量跑时
    `OPBENCH_ROOT` 往往**已经被别的测试/环境设过**，`setdefault` 不会覆盖 →
    这条用例会去读真实跑批根（实测跑出生产根下的 runs），
    在单文件跑时却通过 —— 典型的顺序依赖假红。
    """
    root = tmp_path / "root"
    root.mkdir()
    monkeypatch.setenv("OPBENCH_ROOT", str(root))
    # `harness/paths.py` 的根是**导入时**算的常量。全量跑时它已经被别的测试
    # 导入过，`_paths()` 会拿到旧模块 → 必须先从 sys.modules 摘掉再加载工具。
    import sys as _sys
    # 只 pop sys.modules 不够：`harness` 包对象会把子模块缓存成属性，
    # `from harness import paths` 会直接拿属性、不重新导入。两处都要清。
    _sys.modules.pop("harness.paths", None)
    try:
        import harness as _harness
        if hasattr(_harness, "paths"):
            delattr(_harness, "paths")
    except ImportError:
        pass
    mod = _load_tool_module()
    roots = mod.resolved_roots()
    assert roots["runs"] == str((tmp_path / "root" / "runs").resolve())


# ---------------------------------------------------------------------------
# 自指保护
# ---------------------------------------------------------------------------
def test_no_real_paths_in_fixtures():
    """本文件不许出现真实数据路径 —— 事故 2 就是测试拿真实路径跑出来的。"""
    src = Path(__file__).read_text(encoding="utf-8")
    start = src.index("def test_no_real_paths_in_fixtures")
    end = src.find("\ndef ", start + 10)
    body = src[:start] + (src[end:] if end != -1 else "")
    for bad in ("/workspace/claude-session/", "/workspace/toolkit-opbench/",
                "/workspace/tookit-skills/"):
        assert bad not in body, "测试文件里出现真实路径，禁止：%s" % bad


def test_module_guards_are_not_noops():
    """祖先关系判定本身要正确，防它退化成恒 False（事故 2 的根因之一）。"""
    mod = _load_tool_module()
    assert mod._within("/a/b/c", "/a/b") is True
    assert mod._within("/a/b", "/a/b") is True
    assert mod._within("/a/bc", "/a/b") is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
