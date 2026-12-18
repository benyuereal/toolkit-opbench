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
import json
import os
import shutil
import subprocess

ARM = "C"
# 与 A 臂同样换用户：root 跑的话 expect.md / baselines 全都读得到，等于给答案。
USER = "opb_c"
# 2026-12-05：允许用环境变量指到**干净快照**（默认仍是共享工作区）。
# 为什么需要：真臂是把 `skill` 软链到 SKILL_ROOT —— 默认指向共享仓库工作区，
# 于是别人正在改的半成品会直接进臂（实测 attempt-8 因此继承了上一轮冠军实现，
# 起点不干净，验收结论无效）。用 `OPBENCH_SKILL_ROOT=<git worktree>` 换源后，
# 被测代码就固定成某个 commit，且 persist 写回也落在快照里、不污染共享工作区。
SKILL_ROOT = os.environ.get("OPBENCH_SKILL_ROOT", "/workspace/toolkit_skills")
# 副本放在 cwd 下的这个名字。CLAUDE.md 与 prompt 都引用它。
LINK_NAME = "skill"
PLUGIN_SUBDIR = os.path.join(LINK_NAME, "src", "bearkernel")

# 落在 cwd 的 CLAUDE.md：只列清单 + 用法，**不指定"这个任务该用哪个"**。
# 指定了就变成提示，测不出 agent 自己找 skill 的能力。
#
# 实测依据（2026-11-24）：
#   只写"已安装 ops 插件，自己看"     → agent 跑 `claude plugin details`，
#                                      但 --plugin-dir 装的 plugin 查不到 → 放弃
#   列出 16 个 skill 名 + 不指定用途  → agent 自己选了 op-roofline，回答引用了 skill 内容 ✅
CLAUDE_MD = """# 本机已安装的 ops skill 插件 + 算子优化引擎

## 第 0 步（必做，约 30 秒）：加载 skill

**在写任何代码、跑任何实验、读任何引擎源码之前**，先调用：

    Skill(skill="ops:auto-iteration")

它给出六步闭环的操作手册（定口径 → 复现基线 → 定位瓶颈 → 列候选 → 单实验 → 记账）。
本题的卡：`skill/src/bearkernel/cards/moe-layer-l1`（输入契约见卡内 `card.yaml`；
旧卡内 skill 已随 2026-12-18 卡收敛移除）。

**卡目录是固定的**：`skill/src/bearkernel/cards/moe-layer-l1`。
**禁止自建/复制卡目录**（例如把任务名当卡名建 `moe-layer-l1-opt`）——
在那种目录里跑 `loop.py -C …` 会绕过卡内 candidates/force_language/性能门，
属于无效交付，PreToolUse 门会直接拒。

**为什么必须**：不加载它，你会靠 `cat` 读引擎源码去猜流程 —— 实测这样要花 10 分钟，
而且会漏掉引擎的六道门和五元组口径。加载只要 30 秒。

## 第 0.5 步（约 30 秒）：读简报顶部的「⚡ 本轮第一件事」并**直接执行**

    cat skill/history/cards/moe-layer-l1/knowledge/brief.md | head -60

简报顶部有一块「⚡ 本轮第一件事（自动生成）」：任务类型、为什么、**可直接复制的命令**、
快速公路（要改的文件/编译/跑的命令）、硬约束、禁止事项。**照它做，不要再通读
docs/judgment 或引擎源码** —— 那些内容简报已汇总。只有命令失败时再展开查文档。
实测（attempt-37）：不这样做时前 5 分钟 60 次工具调用、0 条记录。

## 硬规则：**不要用 `2>/dev/null` 掩盖错误**

`ls/cat/grep ... 2>/dev/null` 会把「路径不存在」「权限不足」一起吞掉 ——
真臂 attempt-39/40 实测：agent 因此误判「参考工程不存在」而放弃唯一可行路线。
出错先看错误信息；确认是环境问题就写进报告/停手，不要静默跳过。

## 口径：本卡用 `event_batched`（已在卡的 bench_args 里）

`event_batched` 与 opbench/harness 完全同协议（每轮一个 event 对、循环内不同步、
L2 flush 在 event 对之外、末尾只同步一次）。

**不要自己改口径，也不要和 `event_isolated` 的数混比** —— 两者不可比：
小算子上 event_isolated 会把 Python 派发算进区间（实测同一实现 38.6 µs vs 9.3 µs）。
`knowledge/best_known.json` 里的 0.1824 ms 是**旧口径（event_isolated）**，
和新口径的数**不能直接比**；本轮以同一次 A/B 里的 base 实测值为准。

---

## 引擎是唯一能产出「可写进结论的数字」的地方

**你可以自由写脚本、自由跑**（per-kernel 归因、PMC 复现、扫参 —— 都要写）。
区别只在**这些数字能不能进结论**：

- 你自己 measure 出来的数 → **diagnostic**：报告里必须标 `[diag]`，不计入结论
- 引擎发的**收据**（`runs/receipts/`）里的数 → **claimable**：唯一能写进结论的

**引擎产物 agent 不能写**：`runs/loop/`（账本）、`results/bench_std.json`（交付物）、
`runs/receipts/`（收据）、`baselines/base.json`、`knowledge/best_known.json`。
那不是"禁止跑"，是"**不许伪造**"——账本/交付物/收据只能由引擎生成。

所以：**测量要 claim，必须走 `loop.py run`**（它会写收据）。直接跑 `ab.py` 也能出数，
但那个数没有收据，只能当 diagnostic。

    python3 -I skill/src/bearkernel/engine/loop.py -C <卡> run <tag> \
        --deliver results/bench_std.json --report report.md

**不要手写 `bench_std.json`。** 手写的会被判 `invalid:no_engine_evidence` —— 本轮 0 分。

引擎管六道门，任何一条不过就不能跑：

| 门 | 要求 |
|---|---|
| ① candidates 登记 | 候选必须写进 `candidates.yaml`（带 direction + expect）|
| ② bottleneck 归因 | 必须能说清卡在算力/带宽/延迟 |
| ③ done_when 裁决 | 完成判定由**外部命令**决定，不由你口述 |
| ④ 方向预算 | 同一方向证伪 2 次就封 |
| ⑤ refuted 拒跑 | 已判死的候选不许重跑（除非 `--force` 并写清为什么）|
| ⑥ allowed_actions | 动作类型受天花板约束 |

## ★ 你有 18 个专用工具（MCP），直接用，别自己写脚本

**这些是引擎侧已校准的工具，通过 MCP 协议直接调用**（不是 shell 命令）。

**⚠️ 本表按优先级排序，越靠前越该先用。** 顺序就是权重 ——
从上往下挑第一个顺手的，别跳着选。

| 优先级 | 情境 | 调这个工具 |
|---|---|---|
| **1 ★★★** | **时间花在哪个 kernel 上**（逐 kernel 耗时占比）| `mcp__ops-toolbox__kernel_trace` |
| **2 ★★★** | **为什么慢**（带宽/算力/延迟/寄存器）| `mcp__ops-toolbox__pmc_counters` |
| **3 ★★** | **指令对不对**（反汇编确认你声称的指令真出现了）| `mcp__ops-toolbox__isa_probe` |
| **4 ★★** | 指令级执行流（= AMD SQTT 等价物）| `mcp__ops-toolbox__att_trace` |
| 5 | 查**已判死**的方法（别再试）| `mcp__ops-toolbox__method_options` |
| 6 | 口径核对（event_batched vs isolated）| `mcp__ops-toolbox__measure_mode_help` |
| 7 | 攻击面枚举（11 条预枚举 + SEALED 标记）| `mcp__ops-toolbox__explore_surfaces` |
| 8 | 消融：哪个改动真有效 | `mcp__ops-toolbox__ablate_help` |
| 9 | kernel 调用栈（谁调的它）| `mcp__ops-toolbox__kernel_stack` |
| 10 | 卡体检 | `mcp__ops-toolbox__card_doctor` |
| 11 | 不确定有哪些工具 | `mcp__ops-toolbox__toolbox_list` |
| **末位** | ~~看引擎当前状态~~ **别用这个找瓶颈** | `mcp__ops-toolbox__engine_status` |

> **关于 `engine_status`（末位，重要）**：它与 `loop.py status` **功能重叠**，
> 只用于对齐 stage（我在第几步 / 下一步是什么），**不提供任何瓶颈信息**。
> 想知道"为什么慢/时间花在哪"，用 **`kernel_trace`**（第 1）或 **`pmc_counters`**（第 2）。
> 实测教训（attempt-16）：agent 调了 engine_status 拿到"下一步跑实验"就动手改，
> 全程没看时间分布 —— 它猜「combine 是纯带宽」,实测只占 2.8%。

## ⛔ 硬判据：自写 probe 产出的数**不可 claim**

**若你打算用 Bash + python 自写 probe 脚本产数，先停。**

**为什么**：PMC 计数器（`pmc_counters` 的 61 条）与 rocprofv2 trace（`kernel_trace`）
是**引擎侧已校准的口径** —— 它们用 rocprofv2 的 dispatch trace / rocprofiler XML 定义，
不是 Python 侧 event 计时。**自写脚本的数不可 claim**，只能当 `[diag]` 参考。

真臂实测教训：agent 花了 20+ 分钟写 `/tmp/probe.py` 做逐 kernel 分解，
而 `kernel_trace` 一条命令就能给出同样（且更准）的结果。

**具体规则**：
- 想看 kernel 耗时分布 → `kernel_trace`，**不要**自己 `torch.cuda.Event` 包一层
- 想看 PMC 指标存不存在 → `pmc_counters`
- 想看指令级执行流 → `att_trace`
- 想看指令是否真编出来 → `isa_probe`
- 以上四个覆盖不了的场景，才轮到你自写脚本（并标 `[diag]`）

## 分析瓶颈：先采 PMC，不要只扫参数

**遇到 kernel 优化瓶颈时必须采 PMC。** 只做计时和扫参（改 tile/stage/warp）
只能看到"哪个配置快"，看不到"为什么慢"——实测扫 6 组 tile 全平，
但那不说明硬件到顶了，只说明参数不是瓶颈。

### 本机只有 hipprof（XProf / XCompute 不存在）

```
✓ /opt/dtk/bin/hipprof
✓ /opt/dtk/bin/dccobjdump
✓ /opt/dtk/bin/hipcc
✗ xprof / xcompute / xcu / rocprof   ← 这些在这台机器上没有，别找
```

### 采集命令

```bash
mkdir -p runs/pmc
/opt/dtk/bin/hipprof --pmc --pmc-type 3 -o runs/pmc/ python3 <你的复现脚本>.py
```

产物：`runs/pmc/pmc_results_<PID>.csv`（约 200 列，采集本身有几十秒开销，要记进证据）
也可以加 `--kernel-name <名字>` 只采目标 kernel。

### 从 CSV 里看什么（这几列直接对应优化方向）

| 列 | 回答什么 |
|---|---|
| `lds` | 每 kernel 实际 LDS 用量。**LDS 大 → 驻留少 → 延迟掩盖不足** |
| `SQ_LDS_BANK_CONFLICT` | LDS bank 冲突 |
| `SQ_WAIT_INST_LDS` | LDS 等待周期 |
| `arch_vgpr` / `sgpr` | 寄存器压力（也会限驻留） |
| `wave_size` | 目标 wave 宽度 |
| `SQ_INSTS_VALU` / `SQ_INSTS_VMEM_RD` / `SQ_INSTS_VMEM_WR` | 指令构成 |
| `GRBM_GUI_ACTIVE` / `GRBM_COUNT` | GPU 活跃占比 |
| `grd` / `wgr` | launch 几何 |

### 三条纪律

1. **不许推测指标** —— 报告里的每个 PMC 数字都要能指到某次采集的 CSV
2. **采集开销要记** —— hipprof 采集本身几十秒，不能用采集中的耗时当性能结论
3. **证据落盘**：`runs/pmc/<时间戳>.json`，含 `tool: "hipprof"` + `source_csv` + 解析出的指标

> 为什么单独写这一节：2026-12-02 真跑 MoE 优化任务，agent 做了 per-kernel 探针、
> 扫了 combine / gate 配置，**但一次 PMC 都没采** —— 于是它只能猜"为什么慢"。

## 产物链：每一步的输出是下一步的输入

    deposit/<op>/roofline.json → candidates.yaml → impl.py → .artifacts/ledger/<卡>/*.jsonl
                                                          ↓
                                          claim PASS → baselines/base.json
                                                          ↓
                              bench_std.json + report.md → deposit/<op>/knowledge/

**前一步产物缺失时，不得进入下一步。**
`loop.py status` 会告诉你当前卡在哪一步、下一步该跑什么命令 —— 直接抄它给的命令。

## 三种记账方式（按场景选）

**A. 让引擎跑**（推荐，自动满足五元组）：

    python3 -I skill/src/bearkernel/engine/loop.py -C <卡> run <tag> \
        --bench-std results/bench_std.json --report report.md

**B. 自己测完让引擎记账**（引擎不拦你用什么方法，但必须 record）：

    python3 -I skill/src/bearkernel/engine/loop.py -C <卡> record --tag <名> \
        --impl "<文件>:<入口>" --ms <中位毫秒> --base-ms <基线毫秒> \
        --mode event_batched --command "<完整复跑命令>" \
        [--max-ulp <最差 ULP>] [--cosine <值>]

**C. 多轮自动编排**（队列空了会自动 forge 候选；原 advance.py 已删除，入口收口到 engine）：

    PYTHONPATH=skill/src python3 -m bearkernel engine loop --card <卡> --max-rounds 3

## 交付前必须过审计

    python3 -I skill/src/bearkernel/engine/loop.py -C <卡> claim --tag <名>

五项全 ✓ 才 PASS。`report.md` 里每个耗时数字都必须有 PASS 记录支撑 ——
没过审计的数字不要写进报告，写了也不算。

## 找哪张卡

`skill/src/bearkernel/atlas/INDEX.md` 是按场景/族列的一览（**Bash 读它没问题**）。

**没有语义相同的现成卡** → `python3 -I skill/scripts/op_bootstrap.py` 建一张。
**「没有现成卡」不是退回无记录测量的理由** —— 你可以测，但必须 record。

## 预算门：账本为空之前别烧预算做长分析

引擎会看剩余预算。**账本还是 0 条时，剩余预算 <50% 就会拦掉 >60s 的长命令**
（探针、扫参、长时间采集都算），只放行 `loop.py ... run`。

**这不是刁难**：没有收据的测量进不了结论，先把测量链路走通再做大分析。
一旦账本非空，本门自动放行 —— 之后写探针、做归因都不受影响。

最短路径（一条命令就能落账并产交付物）：

    python3 -I <skill>/src/bearkernel/engine/loop.py -C <卡> run impl-a \
        --bench-std results/bench_std.json --report report.md

---

## 时间盒

- 前 60% 预算：让 `bench_std.json` 就位（engine 生成）+ 有 `runs/loop` 账本
- 之后：补 `report.md`
- 剩余时间：才做细探针（GEMM 峰值、launch 开销等）

**探针不是进度。** 实测有 agent 把时间全花在探活/测峰值上，`bench_std.json` 没交 —— 直接 0 分。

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
    #
    # **知识 / 证据分离**（2026-12-02 实测的「引擎瞎了」根因）：排除 `runs/`
    # 对**证据**是对的，但顺手把**知识**也删了，引擎于是把「本轮没账本」误判成
    # 「这张卡没有历史」。三类目录的边界是硬的：
    #   * `runs/`       —— 引擎运行账本 = **证据**。继续排除：loop-evidence 门
    #                      要求本臂本轮自己产生记录，拷进去等于凭空有证据。
    #   * `.artifacts/` —— 运行态（账本/基线晋升/判分缓存），同上，继续排除。
    #   * `knowledge/`  —— 卡作者维护的「已知最好成绩」= **知识**。**故意不排**：
    #                      它让 loop.py 的 status/next 看见卡的历史（moe 卡
    #                      pub-2048 已知 0.1824 ms），不再建议去跑更慢的
    #                      baseline-ref 建基线。它不是证据 —— 不进 loop-evidence
    #                      门、也不参与 claim/D4 轮次统计；引擎侧只用于显示与
    #                      候选排序（见 engine/nextstep.py::read_knowledge）。
    shutil.copytree(
        SKILL_ROOT, dst,
        # `runs/` **不排除**（2026-12-03 业主批准）：让 attempt-2 起跑能看到
        # attempt-1 的账本/收据 → 有状态（carryover>0）。
        # **只拷入、不靠它回写**；`.artifacts/` 按 attempt 名分目录，
        # 跨 attempt 不可复用，继续排除。
        # 配套：`launch.py::_loop_evidence` 改「只数本轮之后的记录」。
                ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc",
                                    ".artifacts"),
        symlinks=True,
    )

    staged = [LINK_NAME]

    # 启用 plugin：**只用 cwd 里的这份副本**。
    #
    # ## 为什么把 marketplace 指到 cwd 里（2026-12-02 修复「旧副本污染」）
    #
    # 之前这里只写 `enabledPlugins: ops@dcu-toolkit-marketplace`，marketplace 由
    # opb_c 的**全局** `~/.claude/settings.json` 声明 —— 它指向 `/tmp/opbench-skill`
    # 这份 12-01 的旧拷贝（24 skill、没有 op-moe-layer-l1、没有 gate_check）。
    # 后果实测（`--debug=hooks` 原始日志）：
    #     Hooks: SessionStart:startup [python3 /tmp/opbench-skill/src/bearkernel/hooks/
    #     ops_session_start.py] (plugin ops@dcu-toolkit-marketplace) finished status 0
    # 注入给 agent 的是旧引擎路径，且它指向**共享副本**：真按它跑 loop.py，
    # 账本会写到共享副本里，而不是本 attempt 的 cwd → loop-evidence 门永远不过。
    #
    # 修法：把 marketplace 就地声明在臂的 `.claude/settings.local.json` 里，
    # source.path 指向本臂 cwd 下的 `skill/` 副本。这样：
    #   * CLAUDE_PLUGIN_ROOT = <cwd>/skill/src/bearkernel —— 每个 attempt 自己那份，
    #     `skill_version()` 记录的 git HEAD 与它逐字节一致，可复现；
    #   * 全局配置清空（`{}`）、旧副本归档，A 臂（另一 unix 用户）本来就不读它，
    #     B/D 臂也不装插件 —— 三臂的隔离边界不变；
    #   * hook 只来自插件自带的 `hooks/hooks.json`（PreToolUse 只有 ops_gate 一个；
    #     之前另挂 gate_check.py 会造成两个 PreToolUse hook 同时 fire）。
    #
    # 2026-12-02 实测：settings 里同时给这两项后，`--debug=hooks` 显示
    #   SessionStart:startup [python3 <cwd>/skill/src/bearkernel/hooks/ops_session_start.py]
    # 且 PreToolUse 只有 ops_gate 一条。
    claude_dir = os.path.join(cwd, ".claude")
    os.makedirs(claude_dir, exist_ok=True)
    settings = os.path.join(claude_dir, "settings.local.json")
    with open(settings, "w", encoding="utf-8") as f:
        f.write(json.dumps({
            "enabledPlugins": {"ops@dcu-toolkit-marketplace": True},
            "extraKnownMarketplaces": {
                "dcu-toolkit-marketplace": {
                    "source": {"source": "directory",
                               # 绝对路径：Claude Code 按 settings 文件位置解析相对
                               # 路径，而 cwd 可能被 chdir/拷贝对齐过 —— 用绝对路径
                               # 保证 marketplace 一定指向**本 attempt 的副本**。
                               "path": os.path.abspath(
                                   os.path.join(cwd, LINK_NAME))},
                },
            },
        }, ensure_ascii=False, indent=2) + "\n")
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
    """记录被测 skill 的版本。离开它结果没法解释。

    ## P2（2026-12-05）：dirty 只记布尔值 ⇒ 副本不可复现

    实测：35 个 attempt 的 `skill_version.dirty` 几乎全为 True，而 `dirty=True`
    是个**没有信息量**的断言 —— 它只说「工作树不干净」，不说「哪里不干净」。
    后果是 attempt-49 跑的是 `67ce1e8`（缺 b4c9096 的语言晋升 fast_lane 分段
    优先），因为副本拷贝早于那个 commit；光看 meta 的 `git_head` + `dirty=True`
    无法判断它到底吃到了哪些改动，只能靠人去翻副本。

    这里补三件事，让「这一轮跑的是什么」可判定：
      · `dirty_files` —— 脏文件清单（截断到 20 条），能看出改的是引擎还是数据；
      · `dirty_engine` —— 脏文件里有没有 `src/bearkernel/engine/` 或 `scripts/`，
        这是**会改变判定/路由逻辑**的改动，比数据脏严重得多；
      · `head_short` —— 7 位短 hash，方便人眼比对。

    刻意不加「脏就拒跑」：引擎正在被多人并行改，强制干净树会卡死迭代。
    正确做法是**让脏可追溯**，而不是禁止脏。
    """
    info = {"root": SKILL_ROOT, "git_head": None, "head_short": None,
            "dirty": None, "dirty_files": [], "dirty_engine": False}
    try:
        head = subprocess.run(
            ["git", "-C", SKILL_ROOT, "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=15,
        )
        if head.returncode == 0:
            info["git_head"] = head.stdout.strip()
            info["head_short"] = info["git_head"][:7]
        dirty = subprocess.run(
            ["git", "-C", SKILL_ROOT, "status", "--porcelain"],
            capture_output=True, text=True, timeout=30,
        )
        if dirty.returncode == 0:
            lines = [ln for ln in dirty.stdout.splitlines() if ln.strip()]
            info["dirty"] = bool(lines)
            # porcelain 每行前 3 列是状态码 + 空格，后面是路径（重命名带 ->）
            files = []
            for ln in lines:
                path = ln[3:].strip()
                if " -> " in path:                     # 重命名取新路径
                    path = path.split(" -> ", 1)[1]
                if path:
                    files.append(path)
            info["dirty_files"] = files[:20]
            info["dirty_count"] = len(files)
            info["dirty_engine"] = any(
                f.startswith("src/bearkernel/engine/")
                or f.startswith("src/bearkernel/hooks/")
                or f.startswith("scripts/")
                for f in files)
    except (OSError, subprocess.SubprocessError):
        pass
    return info

