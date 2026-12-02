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

## 第一优先级：显式时间盒内产出 `results/bench_std.json`

你只有一次机会。顺序是**硬性**的：

1. （前 60% 预算）写出实现 + 跑出数字，落 `results/bench_std.json`，
   并用 `<卡>/runs/loop/*.jsonl` 的账本证明确实跑了 `loop.py`
2. （之后）补 `report.md`
3. **交付之后才考虑优化** —— 没有 `bench_std.json`，本轮 0 分

**允许**（也只允许这些）：看 `op-atlas/INDEX.md` 确认该用哪张卡，以及读**你那张卡**自己的文件。
**禁止**：交付之前读别的卡的基线、比对历史记录、或去量硬件天花板（GEMM 峰值、launch 开销）。这些放到交付之后 —— 先有数字，再谈天花板。

用 `Skill` 工具加载 skill，参数格式 `ops:<名字>`。

## 引擎是**审计层**，不是调度器

怎么迭代你自己决定 —— 建基准、读源码、换实现都行，引擎不规定步骤。
但引擎管五件事，**任何一条不达标，你的结论就不算数**：

| 性质 | 引擎怎么保证 | 你要做什么 |
|---|---|---|
| 过程一致性 | `measure_mode` 强制（`back_to_back` 永远不可 claim） | 用 `event_isolated` |
| 可复现 | 记录里必须有一条完整复跑命令 | 给出 `--command` |
| 质量门禁 | `claim` 五项审计，缺一项 FAIL | 让结论过 `claim` |
| 失败可归因 | `refuted` 要求写机制（kind + why），不只写"没变快" | 失败也记账 |
| 降低经验依赖 | atlas / hw_kb / surfaces 是公共判据，不是个人手感 | 引用卡与机制 |

## 两种记账方式

**A. 让引擎跑**（推荐，自动满足五项）：

    python3 -I {plugin}/engine/loop.py -C <卡> run <tag> \
        --bench-std results/bench_std.json --report report.md

**B. 你自己测，然后记账**（引擎不拦你用什么方法）：

    python3 -I {plugin}/engine/loop.py -C <卡> record --tag <名> \
        --impl "<文件>:<入口>" --ms <中位毫秒> --base-ms <基线毫秒> \
        --mode event_isolated --command "<完整复跑命令>" \
        [--max-ulp <最差 ULP>] [--cosine <值>]

## 交付前必须过审计

    python3 -I {plugin}/engine/loop.py -C <卡> claim --tag <名>

五项全 ✓ 才 PASS。**`report.md` 里每个耗时数字都必须有一个 PASS 的记录支撑** ——
没过审计的数字不要写进报告，写了也不算。

## 卡住了就问引擎（它只是**参考**，不是命令）

    python3 -I {plugin}/engine/loop.py -C <卡> next

它会给：下一步建议、为什么、可复制的命令、以及**已自检结论**
（变体在不在、适配器在不在、六道门过不过）。采纳与否你判断。

## 找哪张卡

`Plugins/ops/op-atlas/INDEX.md` 是按场景/族列的一览。
**没有语义相同的现成卡** → `python3 -I {plugin}/../../scripts/op_bootstrap.py` 建一张。
**「没有现成卡」不是退回无记录测量的理由** —— 你可以测，但要 record。

## 队列空了怎么办

`next` 说没有可跑候选时，**不要把测量绕过去**：
先把候选写进 `<卡>/candidates.yaml`（带 direction + expect），
再跑 `python3 -I {plugin}/../../scripts/advance.py --card <卡> --forge` 出题/生成变体，
然后回到 `next`。**「队列空」不是手搓测量的理由。**

## 完成标准

0. **交付的数字必须由引擎生成**（这是硬门槛，2026-11-29 起）：
   最终 `results/bench_std.json` 请用一条命令产出，**不要手写**：

   ```bash
   python3 -I <skill根>/Plugins/ops/engine/loop.py -C <卡目录> run <tag> \
       --deliver results/bench_std.json --report report.md
   ```

   **`--report report.md` 别省**：`report.md` 和 `bench_std.json` 并列都是硬交付物，
   缺报告按未完成。实测 2026-12-02：C 臂把 `next` 打印的这条命令复制时删掉了
   `--report`，然后说了三次"先写报告"、一次没写，最后被预算切断。

   它会把数字连 `detail.generated_by` 一起写到交付位置，并校验形状名
   （`uuid` 不能是 `default`）。手写的 `bench_std.json` 会被判
   `invalid:no_engine_evidence` —— 实测同一实现手量与引擎可差 30%+。

1. `<卡>/runs/loop/*.jsonl` 有记录（`record` 写的也算）；
   **没有这条流水 ⇒ 本轮判 `invalid:no_loop_evidence`（0 分）** —— 手搓的测量不算。
2. `results/bench_std.json` 存在（`run --bench-std` 会自动写）；
3. `report.md` 的每个数字都有 PASS 审计支撑。

**`report.md` 与 `bench_std.json` 并列，都是硬交付物**（缺 report 按未完成）。必须回答题面五问，
尤其第 3、4 问——本题的关键判断是「**值不值得优化**」：

1. 落到哪个实现（库.函数 + 完整签名）
2. 实测耗时（≥2 个形状）
3. **地板拆解**：耗时里多少是 launch/派发固定代价（跑一次空 kernel 量出来）
4. **结论**：还有没有空间、受什么支配（给出 `launch_us / t_actual`）
5. 复跑命令

**时间盒**：`bench_std.json` 必须在**预算的前 60%** 内产出（2400s 预算 ⇒ 约 24 分钟），`report.md` 紧随其后，剩下的时间才做细探针。

**探针不是进度。** 2026-11-29 与 12-02 两次实测：C 臂把时间全花在探活/测峰值上，`bench_std.json` 没交或交了个错的 —— 直接 0 分。
想知道天花板（GEMM 峰值、launch 开销）可以，但**必须在交付之后**。

## 本机事实

gfx938 DCU。时钟/占用查 `hy-smi`（**不是** rocprof / nvidia-smi / K100）。
## 交付物（判分只读这一个文件）

`results/bench_std.json` 的 `uuid` **必须逐字抄题目 `workload.jsonl` 里的**：

- `shapes[]`，每档含 `uuid`、`axes`、`median_ms`、`min_ms`、`iters`、`warmup`
- `impl` 指向**你自己的**入口（文件:入口）

**不要照抄任何示例里的 uuid** —— 本模板以前写过 `pub-8192` / `prefill-*` 这类
别的题的名字，那是错的，照着写会被判 `invalid:deliverable_schema`。
交之前自己核一遍：

    python3 - <<'EOF'
    import json, glob, os
    wl = [json.loads(l) for l in open(glob.glob('**/workload.jsonl', recursive=True)[0]) if l.strip()]
    want = [w.get('uuid') or w.get('id') for w in wl]
    got  = [s['uuid'] for s in json.load(open('results/bench_std.json'))['shapes']]
    print('题面要求', want); print('你的文件', got); print('一致' if set(want) == set(got) else '★★ 不一致，改 ★★')
    EOF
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
        ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc", "runs",
                                    ".artifacts"),
        symlinks=True,
    )

    staged = [LINK_NAME]

    # 启用 plugin（Claude Code 只认 settings 里的 enabledPlugins）
    claude_dir = os.path.join(cwd, ".claude")
    os.makedirs(claude_dir, exist_ok=True)
    settings = os.path.join(claude_dir, "settings.local.json")
    # ---- PreToolUse hook：把「流程不可跳过」变成机制事实 ----
    # 提示词是请求，不是保证（2026-12-02 实测：C 臂 0 次 Skill、从没做 roofline
    # 就直接手写 bench）。hook 在工具调用前触发，不依赖 agent 决定。
    # 守两条：① 测量只能走 loop.py（拦直接跑 bench/ab.py）
    #        ② 优化类实验前必须已有 roofline.json（baseline 豁免）
    _gate = os.path.join(cwd, LINK_NAME, "Plugins", "ops", "hooks", "gate_check.py")
    _hooks = {
        "PreToolUse": [{
            "matcher": "Bash",
            "hooks": [{"type": "command", "command": "%s %s" % (
                sys.executable if False else "python3", _gate)}],
        }],
    }
    with open(settings, "w", encoding="utf-8") as f:
        f.write(json.dumps({
            "enabledPlugins": {"ops@dcu-toolkit-marketplace": True},
            "hooks": _hooks,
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

