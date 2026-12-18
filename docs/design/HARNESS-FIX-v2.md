# HARNESS-FIX-v2 —— harness 兼容最小补丁（attempt-66 前）

> **2026-12-18 注：本文写于 2026-12-06，路径为彼时布局。** `Plugins/ops/skills/op-*` 已改为 `src/bearkernel/cards/*`（无 `op-` 前缀），`skill/scripts/advance.py` 等也已不在现树；`HARNESS-COMPAT-v2.md` 原文不在本仓库。现状以 `docs/ARCHITECTURE.md` 为准。

> 作者：FIX2 轨（task-90）｜2026-12-06
> 基线：`toolkit-opbench` main `1551d7f`（`test(cleanup): harness 单测清理`）
> 分支：`wip/harness-fix`（**不推 main**）
> 依据：R2《HARNESS-COMPAT-v2》`docs/design/HARNESS-COMPAT-v2.md`（原文不在本仓库；tookit `wip/harness-compat @1d7f733`）
> 范围：只改 harness 代码/测试（`harness/`、`bench/data/definition.py`、`tests/`）+ 本文件。
> **未改** tookit 仓库、未改 `tasks/*` 题面数据、未跑 GPU/真臂。

## 0. 结论速览

| # | R2 项 | 状态 | 改动 | 测试 |
|---|---|---|---|---|
| 1 | P0 `_loop_evidence` 时区比较 | ✅ 已修 | `harness/launch.py`：新增 `_ts_epoch()`，比较前统一 epoch 秒 | `tests/test_loop_evidence_timezone.py`（18 例） |
| 2 | P1 CLAUDE.md 两处死路径 | ✅ 已修 | `harness/arms/c.py`：`scripts/advance.py` → `skill/scripts/advance.py`；`skill/Plugins/scripts/op_bootstrap.py` → `skill/scripts/op_bootstrap.py` | `tests/test_claude_md_paths.py`（4 例：裸路径禁令 + 真实树 + 最小布局 fixture） |
| 3 | P1 target-card 对 `moe-layer-l1-opt` 不生效 | ✅ 已修（支持 + 无法解析时显式告警） | `harness/launch.py`：三级解析（题面显式 → `definition.json.target_card` → id 约定回推）+ 解析失败告警；`bench/data/definition.py`：`target_card` 进 schema | `tests/test_target_card.py` 扩到 16 例（含真实题、诱饵卡） |
| 4 | P2 三条 | 只给建议 | 见 §4 | — |

**测试（容器 `python3 -m pytest tests -q`）**
- 修前基线：**424 passed / 2 skipped / 42 subtests**（38.33s）
- 修后：**459 passed / 2 skipped / 52 subtests**（39.21s）
- 新增用例 35 例（3 个测试文件合计 38 passed，其中 3 例是 test_target_card 原有保留），**0 failed**。

## 1. P0：`_loop_evidence` 时区比较 bug（attempt-65 实测复发）

### 1.1 根因

`harness/launch.py::_loop_evidence()` 用字符串前缀比较账本 `ts` 与起跑时刻：

```python
cutoff = str(started_at)[:19]            # "2026-12-06T09:52:28"
...
if str(d.get("ts") or "")[:19] >= cutoff:  # 账本 ts = "2026-12-06T01:59:45"
```

两边的时区**来自不同进程**：

- harness 以 root 跑（`TZ=Asia/Shanghai`），`record["started_at"]` 由
  `datetime.now(timezone.utc).astimezone()` 生成 → **本地 aware**（`+08:00`）；
- C 臂引擎由 `su - opb_c` 拉起，`su -` 重置环境、`TZ` 为空 → 引擎账本 `ts`
  是 **naive UTC**（`2026-12-06T01:5x`）。

`"01:59:45" >= "09:52:28"` 恒为假 → 本轮自己的账本被全部过滤，
`loop_evidence=[]`。对 `requires_loop: true` 的题会误判
`invalid:no_loop_evidence`；本题虽不判 invalid，但「走没走引擎」统计失真。

### 1.2 修法

新增 `_ts_epoch(value) -> float | None`（`harness/launch.py`，紧邻 `_loop_evidence`）：

1. `datetime.fromisoformat(s.replace("Z", "+00:00"))` 解析；
2. **naive 一律按 UTC 解释**（引擎实际写法；`su -` 下 `TZ` 为空）；
3. aware（`Z` / `+08:00`）按绝对时刻；
4. 解析不了返回 `None`。

`_loop_evidence()` 改为：`cutoff = _ts_epoch(started_at)`，逐条解析 `ts` 后
比较 epoch 秒。边界语义保持：
- `started_at` 缺失/解析不了 → **不做时间过滤**（宁可宽，不能把整轮证据清零；
  旧实现里坏字符串会过滤一切）；
- 账本记录缺/坏 `ts` → 该行不算数（旧实现里 `"None"[:19] > "2026-..."`，
  缺 ts 的行会被误收）。

### 1.3 真实数据验证（attempt-65，只读）

```
cwd     = /workspace/claude-session/runs/arm-C/moe-layer-l1-opt/attempt-65
started = 2026-12-06T09:52:28+08:00   （meta.json 原值；meta.loop_evidence 原为 []）

修复前实现 → loop_evidence = []
修复后实现 → loop_evidence = [
  .../skill/.artifacts/C/op-moe-layer-l1_attempt-65/runs/loop/20261206.jsonl,  # 4 条
  .../skill/Plugins/ops/skills/op-moe-layer-l1/runs/loop/20261206.jsonl,      # 11 条
]
账本 ts 首条 = 2026-12-06T01:59:45（naive UTC）
```

### 1.4 测试 `tests/test_loop_evidence_timezone.py`（18 例）

| 覆盖 | 用例 |
|---|---|
| 统一 epoch（`_ts_epoch`） | naive==UTC、`+08:00` 与 `Z` 同一瞬间、`Z`==`+00:00`、坏值→None、naive 比 aware 早 8h（方向回归） |
| P0 原始 bug | naive UTC ts vs 本地 aware started_at → 命中（修前红）；边界相等瞬间命中；`Z`、`+08:00` aware ts 命中 |
| 不许混入旧账本 | 起跑前记录排除；staged 仓库镜像旧本地 naive ts（`2026-12-01T21:30:59`）排除；同文件旧+新记录只算一次；多账本只取新 |
| 缺/坏字段 | 无 `started_at` → 全保留；坏 `started_at` → 不清零；缺 ts / 坏 ts → 不算数；缺 ts 行后续有效行仍命中 |

修前跑该文件（+另两个新文件）＝ **30 failed / 13 passed**；修后 **38 passed**。

## 2. P1：CLAUDE.md 两处死路径

### 2.1 修法（`harness/arms/c.py` 的 `CLAUDE_MD` 模板）

| 位置 | 修前（死路径） | 修后 |
|---|---|---|
| 「三种记账方式 → C. 多轮自动编排」 | `python3 -I scripts/advance.py --card <卡> --max-rounds 3` | `python3 -I skill/scripts/advance.py ...` |
| 「找哪张卡 → 没有现成卡」 | `python3 -I skill/Plugins/scripts/op_bootstrap.py` | `python3 -I skill/scripts/op_bootstrap.py` |

R2 结论是「SessionStart hook 注入的路径是对的，可兜底」—— 但模板死路径仍会让
agent 照抄失败、浪费回合；这里按 R2 §4 P1-a 精确修正，不扩大文案改动。

### 2.2 测试 `tests/test_claude_md_paths.py`（4 例）

判据分两层：

1. **裸路径禁令**：渲染文本里不许出现 `(?<![\w/])scripts/...` —— staged 副本
   整个在 `skill/` 下，裸路径只会指到不存在的 `cwd/scripts/`；
2. **路径存在性**：把 `<卡>`→`skill/Plugins/ops/skills/op-moe-layer-l1`、
   `<skill>`→`skill` 替换后，所有 `skill/...` 路径在 staging 后的 cwd 里必须
   `os.path.exists`。验证两份树：
   - 真实 skill 树（容器有 `/workspace/toolkit_skills` 时跑，否则 skip）；
   - 最小布局 fixture（不依赖挂载，任何机器都跑；布局来自 tookit 仓库实际结构，
     故意不自动跟随模板，防"测试自证"）。

修前该文件 4 例全红（裸 `scripts/advance.py` + `skill/Plugins/...` 不存在）；
修后全绿。真实树 staging 后实测：

```
skill/Plugins/ops/skills/op-moe-layer-l1                     exists=True
skill/Plugins/ops/skills/op-moe-layer-l1/knowledge/brief.md  exists=True
skill/Plugins/ops/engine/loop.py                             exists=True
skill/scripts/advance.py                                     exists=True
skill/Plugins/ops/op-atlas/INDEX.md                          exists=True
skill/scripts/op_bootstrap.py                                exists=True
bare scripts/ = []
```

## 3. P1：target-card 对 `moe-layer-l1-opt` 不生效（`<卡>` 占位）

### 3.1 根因（比 R2 报告更精确）

R2 只看到「题面用 `<卡>` 占位 → 正则取不到卡」。实际是**回归**：
`tasks/moe-layer-l1-opt/task.md` 在 commit `5272bb7`（改写判分门槛为
champion）时，把原来那行
`本机已经有一份实测最强的实现：Plugins/ops/skills/op-moe-layer-l1/baselines/impl.py`
改写成 `baselines/impl.py`，**显式卡路径随之丢失**，正文只剩 `<卡>` 占位。
同族变体（`-opt-a/b/c/r1..r10`）题面都还留着显式路径，只有基任务丢了。
结果 `_task_target_card()` 返回 `None` → `enforce_target_card()` 直接放行
（静默失效）；仓库里还有诱饵卡 `op-moe-layer-l1-opt-nofeed`，attempt-14
正是跑错这类同前缀卡。

### 3.2 修法（不改 `tasks/*` 数据）

`harness/launch.py::_task_target_card()` 改为三级解析：

1. `task.md` 里的显式 `Plugins/ops/skills/op-<card>`（原逻辑，优先，所有现存变体走这条）；
2. `tasks/<task>/definition.json` 的可选 **`target_card`** 字段（显式、机器可读；
   `bench/data/definition.py` 的 schema 白名单 + 校验同步放行，值必须是
   `op-<卡名>`，防止"写了但形状不对"让门再次静默失效）；
3. 题面含 `<卡>` 占位时，按任务 id 约定回推：`<base>-opt[-变体]` → `op-<base>`
   （`moe-layer-l1-opt` → `op-moe-layer-l1`；只在这个形状下启用，其余任务不受影响）。

都解析不到：返回 `None`，但**若题面确实含 `<卡>`**（说明它期望一张卡，只是没写
路径）→ 发 `RuntimeWarning` 并给正确用法（① task.md 写
`本卡：Plugins/ops/skills/op-<card>`；② definition.json 加
`"target_card": "op-<card>"`）。题面本来就不指定卡的题（仓库里大多数题）
保持原行为：`None`、不告警。

`enforce_target_card()` 的 note 同步去掉「题面写在 task.md 的 …」这一前提
（回推时不再成立），改为「交付卡 ≠ 题面目标卡」。

### 3.3 为什么不用「改题面」的最小改法

R2 建议「不改 harness，只在 task.md 补一行路径」。本轨任务边界是**只改
harness 代码/测试**，所以把支持做在 harness 侧：既修好当前题，又给以后
题面用占位的情况一条显式声明路径（`definition.json.target_card`），
且无法解析时不再静默。

### 3.4 测试（`tests/test_target_card.py`，3 例 → 16 例）

| 覆盖 | 用例 |
|---|---|
| 原行为不回退 | 错卡→`invalid:wrong_card`；对卡不动；无目标/无交付物不动 |
| 三级解析 | 题面显式路径优先（压过 definition 字段）；`definition.json.target_card`；`<卡>`+id 回推（`moe-layer-l1-opt`、`-opt-r10`） |
| 失败必须显式 | 无法解析的占位题 → `RuntimeWarning` 且消息含正确用法；不点名卡的题 → 静默 `None`；题不存在 → `None` |
| schema | `target_card` 合法值通过 `definition.load()`；空/裸名/非字符串被校验拒 |
| **真实题不打桩** | `_task_target_card("moe-layer-l1-opt")=="op-moe-layer-l1"`；诱饵卡交付→`invalid:wrong_card`；正确卡放行；其它题仍 `None` |

## 4. P2 三条：只给建议（本轨不改）

1. **P4-B 撤单 vs harness 交付门（`launch.py:2919-2958` / `_normalize_ok_by_evidence`）**
   建议：harness 识别 `results/bench_std.rejected.json` 时，把 status 归一化成一个
   更精确的值（如 `no_progress:rejected_only`）而不是通用 `no_progress`；
   或在 meta 记 `deliverable_state="rejected_only"` 供报告区分。
   兜底要求：attempt-66 交付轮必须产生 ACCEPTED* 记录，否则本轮按设计只会是
   「安全但低估」。
2. **probe_v3 离线 stage 映射漂移（`harness/probe_v3.py::detect_stage`）**
   建议：v2 `status` 文案变成「当前阶段：has_candidate —— 有候选可跑…」，
   `_STAGE_CN` 映射表需随 engine 文案同步；本次不动（只影响事后行为分析）。
3. **硬件常量走共享 symlink（`bench/hw/constants.py:36`、`harness/collect.py:233`）**
   建议：给常量路径加 `OPBENCH_SKILL_ROOT` 同源覆盖（与 `arms/c.py` 的
   `SKILL_ROOT` 一致），并在 meta 记录常量源路径/commit；否则独立快照跑时
   口径源可能差一个 commit。本轮无关（都在同一 main）。

## 5. 变异验证（每条修复都能被测试抓住）

在独立副本上把单个修复回退到 `HEAD~1` 再跑测试（跑完恢复），防止「测试写成自证」：

| 变异 | 命令 | 结果 |
|---|---|---|
| 回退 `harness/launch.py`（P0 + target-card） | `git checkout HEAD~1 -- harness/launch.py` → 跑两个用例文件 | **25 failed / 14 passed** |
| 回退 `harness/arms/c.py`（CLAUDE 死路径） | `git checkout HEAD~1 -- harness/arms/c.py` → 跑 test_claude_md_paths | **4 failed** |
| 回退 `bench/data/definition.py`（target_card schema） | `git checkout HEAD~1 -- bench/data/definition.py` → 跑 test_target_card | **1 failed / 15 passed** |
| 恢复后全量 | `pytest tests -q` | **459 passed / 2 skipped / 52 subtests** |

## 6. 未做 / 风险 / 回滚

   - **未改**：tookit 仓库、`tasks/*` 数据、`docs/design/HARNESS-COMPAT-v2.md`（R2 原文，不在本仓库）、
  P2 三项。没有任何运行时判定语义变化（P0/P1 都是"原本该生效但没生效"的修复）。
- **`_ts_epoch` naive→UTC 的边界**：若将来引擎进程保留本地 `TZ`（写了 naive 本地
  ts），跨时区用会偏 8h；当前 C 臂 `su -` 实测 `TZ` 为空（attempt-65 账本
  `2026-12-06T01:59:45`）。若 engine 侧改成 aware ts（推荐），本函数无需再改。
- **id 约定回推**：只对「题面含 `<卡>` 且无显式声明」的 `<base>-opt*` 任务启用；
  当前仓库只命中 `moe-layer-l1-opt`。若将来出现"任务名 -opt 但卡名不是基卡"的题，
  用 `definition.json.target_card` 显式声明即可覆盖（优先于回推）。
- **回滚**：`git revert <本分支 commit>` 或直接不合并此分支；所有改动都在
  `harness/`、`bench/data/definition.py`、`tests/`，无数据迁移。

## 7. 复现命令（容器）

```sh
# 单测
docker exec -i qwen38-yuebin-dflash2 sh -c 'cd /workspace/fix2 && python3 -m pytest tests -q'
# 新增用例子集
docker exec -i qwen38-yuebin-dflash2 sh -c 'cd /workspace/fix2 && \
  python3 -m pytest tests/test_loop_evidence_timezone.py \
                   tests/test_claude_md_paths.py tests/test_target_card.py -q'
# P0 真实数据复核见 §1.3（只读 attempt-65）
```
