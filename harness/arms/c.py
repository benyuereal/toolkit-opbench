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
CLAUDE_MD = """# 本机已安装的 ops skill 插件

用 `Skill` 工具加载，参数格式 `ops:<名字>`。**该加载哪个由你根据任务判断**，
本说明不指定具体用哪个 skill、哪个算子卡、也不指定实现位置。

## 优化闭环

本仓库的算子卡自带一个优化循环驱动 `loop.py`，入口在：

    {plugin}/engine/loop.py

它接受一张"卡"（目录）作为 `-C` 参数，提供 status / queue / run 等子命令：

    python3 -I {plugin}/engine/loop.py -C <卡目录> status
    python3 -I {plugin}/engine/loop.py -C <卡目录> queue
    python3 -I {plugin}/engine/loop.py -C <卡目录> run <tag>

用哪个卡、跑哪个 tag，由你按任务自己定位。

## 完成标准（硬要求，缺一项判未完成）

1. **先读 `skill/CLAUDE.md`**（知识库根说明），按它确认入口。
2. 做算子优化必须从入口 skill `skill/Plugins/ops/skills/op-optimize` 开始。
   **查到算子卡 ≠ 完成任务**：卡只回答"是什么、判据是什么"，
   要改实现就必须按卡上的闭环做实验。
3. 必须在对应的算子卡上**实际运行** loop.py 至少一轮：

       python3 -I {plugin}/engine/loop.py -C <卡目录> status
       python3 -I {plugin}/engine/loop.py -C <卡目录> queue
       python3 -I {plugin}/engine/loop.py -C <卡目录> run <tag>

   跑完后卡目录下必须留下 `runs/loop/*.jsonl`。**没有这个产物，
   本次交付判 `invalid:no_loop_evidence`，不进评分。**

   **并且交付的数字必须由引擎产出**（手搓的不接受）：

       python3 -I {plugin}/engine/loop.py -C <卡目录> run <tag> \
           --bench-std results/bench_std.json

   `--bench-std` 会按 opbench 口径写 `results/bench_std.json`
   （median_ms 来自卡内 ab.py 的 GPU event 实测）。自己另写的 log 可以留，
   但**交付的 bench_std.json 必须由上面这条命令生成**——你自己拼一份和引擎
   实测对不上的，评审复跑时会直接判无效。

   若卡里还没有候选队列（没有 `candidates.yaml`，或队列为空），
   `loop.py run <tag>` 会直接拒绝执行。先按 `op-optimize` 的说明把候选写进
   `<卡目录>/candidates.yaml`（每条要有 direction / priority / expect），
   或者直接跑多轮编排：

       python3 -I skill/scripts/advance.py --card <卡目录> --max-rounds 3 --forge
4. **没有语义相同的现成卡时，也必须走闭环**：用
   `python3 -I skill/scripts/op_bootstrap.py --name <算子> --family <族>
   --shape ... --inputs ... --outputs ... --pattern ...` 建一张新卡，
   补 reference、跑一次基线（这是 `op-optimize` 六步的第 2、3 步，不能省），
   再在新卡上跑 loop.py。**「没有现成卡」不是退回手搓单次测量的理由。**
   也不要硬套语义不同的卡（那测的就不是你那个算子了）——两条都不对时，
   建新卡才是正确路径。在 `report.md` 里写明你建了哪张卡、为什么。
5. 最终交付 `report.md` + `results/bench_std.json`，每条结论都能复跑。
   `report.md` 里引用的每个耗时数字，都要能指到 `runs/loop/*.jsonl` 的某一条
   或 `results/bench_std.json` 的某个形状档——**不能出现只有你的脚本知道出处的数**。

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
