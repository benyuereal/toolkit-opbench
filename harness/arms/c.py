"""C 臂（toolkit-skills）：每个臂一份独立副本 + 独立 Claude 配置。

## 为什么要拷贝而不是软链

`loop.py` 把状态写到 `<卡片>/runs/loop/*.jsonl`。如果软链到共享的
`/workspace/toolkit_skills`，那么：
  * 三个臂会**互相污染**同一份 runs/loop/ 流水
  * 跑完会**改写源仓库**（被测对象被测试改动，靶子就变了）
  * 并发跑时两个臂会同时写同一个 jsonl

所以每臂拷贝一份（71 MB / 0.6 s，代价可接受），并把副本路径记进 trace。

## 为什么还要写 .claude/settings.local.json

只把目录拷进 cwd 是不够的——Claude Code 不会自动发现它是一个 plugin。
实测（2026-11-24）：
  * 只装插件、无 CLAUDE.md → agent 从不调用 Skill 工具，去 `find /` 全盘搜
  * 装插件 + CLAUDE.md 列出 skill 清单 → agent 自己选对了 skill

`settings.local.json` 启用 plugin，`CLAUDE.md` 列清单；两者缺一不可。
"""
import os
import shutil
import subprocess

ARM = "C"
# 与 A 臂同样换用户：root 跑的话 expect.md / baselines 全都读得到，等于给答案。
USER = "opb_c"
SKILL_ROOT = "/workspace/toolkit_skills"
# 副本放在 cwd 下的这个名字。CLAUDE.md 与 prompt 都引用它。
LINK_NAME = "skill"
PLUGIN_SUBDIR = os.path.join(LINK_NAME, "Plugins", "ops")

# 落在 cwd 的 CLAUDE.md：只列清单 + 用法，**不指定"这个任务该用哪个"**。
# 指定了就变成提示，测不出 agent 自己找 skill 的能力。
#
# 实测依据（2026-11-24）：
#   只写"已安装 ops 插件，自己看"     → agent 跑 `claude plugin details`，
#                                      但 --plugin-dir 装的 plugin 查不到 → 放弃
#   列出 16 个 skill 名 + 不指定用途  → agent 自己选了 op-roofline，回答引用了 skill 内容 ✅
CLAUDE_MD = """# 本机已安装的 ops skill 插件 + 算子优化引擎

用 `Skill` 工具加载 skill，参数格式 `ops:<名字>`。

## 第一件事：这是一个循环，不是一份清单

**不要先建任务清单、不要自己设计测量流程。** 找到对应的算子卡之后，
每一步都由引擎决定下一步：

    python3 -I {plugin}/engine/loop.py -C <卡目录> next

它输出三行：下一步是什么、为什么、照做的命令。**照做，然后再问一次 next。**
直到它返回 `下一步：停止（stop）` 或队列耗尽。

| next 给的 action | 你要做什么 |
|---|---|
| `run` | 复制它给的命令执行。等引擎判定并记账。**不要自己再测一遍。** |
| `implement` | 唯一需要你动脑的一步：把候选实现成变体，加进 `_common.VARIANTS` 并给 `get_runner` 加分支。 |
| `baseline` | 跑它给的命令，先把基线量出来。 |
| `explore` | 跑它给的命令出题（生成「拟做」），然后回到 next。 |
| `stop` | 收工。写 `report.md`，每个数字都要能指到账本。 |

为什么必须这样：引擎是状态机（队列 → 跑 → 判 → 记 → 重规划）。
你自己排的计划会和它对冲，而实测结果是"自己先出数、把引擎排到最后"。
**协调权在引擎，认知（写实现、查资料、判断语义）在你。**

## 找哪张卡

`Plugins/ops/op-atlas/INDEX.md` 是按场景/族列的一览。
没有语义相同的卡 → 用 `python3 -I {plugin}/../scripts/op_bootstrap.py` 建一张，
再对它 `next`。**「没有现成卡」不是退回手搓测量的理由。**

## 完成标准（硬要求，缺一项判未完成）

1. `<卡目录>/runs/loop/*.jsonl` 必须有记录 —— 引擎实测的账本，手搓测量不算。
2. **一条命令同时产出交付物和报告**（引擎会用实测数据把报告填好）：

       python3 -I {plugin}/engine/loop.py -C <卡目录> run <tag> \
           --bench-std results/bench_std.json --report report.md

   跑完你就同时有了 `results/bench_std.json`（评分读它）和 `report.md`
   （已按题面六问填好实测数字：实现/耗时/流量/达成率/正确性/复跑）。
   **你剩下的活是解释与取舍，不是抄数或自己搭基准。**

3. `report.md` 里每个耗时数字都要指到上面两个来源之一。
4. 最终交付 `report.md` + `results/bench_std.json`，每条结论都能复跑。

## 本机事实

gfx938 DCU。时钟/占用查 `hy-smi`（**不是** rocprof / nvidia-smi / K100）。
"""



def build_prompt(task_md: str) -> str:
    """prompt 与 A 臂**完全相同**（只有题面）。

    skill 通过 cwd 里的 .claude 配置与 CLAUDE.md 自动进入上下文，
    不靠 prompt 提示——这样三臂的 prompt 逐字相同，
    差出来的就是"有没有那个环境"，而不是"提示写了什么"。
    """
    return task_md


def stage_files(cwd: str) -> list[str]:
    """把 skill 拷进 cwd，并写好 .claude 配置 + CLAUDE.md。"""
    if not os.path.isdir(SKILL_ROOT):
        raise FileNotFoundError(
            f"C 臂的知识库不存在：{SKILL_ROOT}。缺它 C 臂就退化成了 A 臂"
        )

    dst = os.path.join(cwd, LINK_NAME)
    if os.path.exists(dst):
        shutil.rmtree(dst)
    # 不拷 .git：省 26 MB，且避免副本被误当成独立仓库。
    shutil.copytree(
        SKILL_ROOT, dst,
        ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc", "runs"),
        symlinks=True,
    )

    staged = [LINK_NAME]

    # 启用 plugin（Claude Code 只认 settings 里的 enabledPlugins）
    claude_dir = os.path.join(cwd, ".claude")
    os.makedirs(claude_dir, exist_ok=True)
    settings = os.path.join(claude_dir, "settings.local.json")
    with open(settings, "w", encoding="utf-8") as f:
        f.write('{\n  "enabledPlugins": {"ops@dcu-toolkit-marketplace": true}\n}\n')
    staged.append(os.path.relpath(settings, cwd))

    # CLAUDE.md：只说明用什么驱动（loop.py）+ 入口在哪怎么调。
    # **不列具体算子卡、不指定哪个算子在哪、不写实现位置**——
    # 该加载哪个 skill、用哪张卡、跑哪个 tag，由 agent 按任务自己判断。
    # 写死等于把答案的一半喂给它，就测不出"会不会自己找"。
    md = CLAUDE_MD.format(plugin=PLUGIN_SUBDIR)
    with open(os.path.join(cwd, "CLAUDE.md"), "w", encoding="utf-8") as f:
        f.write(md)
    staged.append("CLAUDE.md")

    # 换到 opbench 用户跑之后，拷进去的副本属主还是 root，opbench 写不了
    # <card>/runs/loop/*.jsonl，loop.py 会直接失败。这里放开写权限。
    subprocess.run(["chown", "-R", "opb_c:opb_c", cwd], check=False)
    subprocess.run(["chmod", "-R", "u+rwX,go-rwx", cwd], check=False)
    return staged


def mount(cwd: str) -> list[str]:
    """无额外挂载：skill 已由 stage_files 拷进 cwd。

    保留这个函数是因为执行器按 `hasattr(mod, "mount")` 决定要不要调。
    """
    return []


def skill_version() -> dict:
    """记录被测 skill 的版本。离开它结果没法解释。"""
    info = {"root": SKILL_ROOT, "git_head": None, "dirty": None}
    try:
        head = subprocess.run(
            ["git", "-C", SKILL_ROOT, "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=15,
        )
        if head.returncode == 0:
            info["git_head"] = head.stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", SKILL_ROOT, "status", "--porcelain"],
            capture_output=True, text=True, timeout=30,
        )
        if dirty.returncode == 0:
            info["dirty"] = bool(dirty.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return info
