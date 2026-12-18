# harness 单元测试清理（P0-G）

> **2026-12-18 注：本文写于 2026-12-06，测试数（424/426/459 等）与 `harness/tests/` 的删除均为当时快照。** 之后 `tests/test_claude_md_paths.py` 又被恢复，当前 `tests/` 有 31 个 `test_*.py`；现状见 `docs/ARCHITECTURE.md`。

- 仓库：`/workspace/toolkit-opbench`（harness 仓库；**不涉及** tookit-skills）
- 日期：2026-12-06
- 范围：`tests/*.py`、测试夹具/数据访问方式、`pytest.ini`；**未改任何 `harness/*.py` 运行时代码**
- 基线提交：`bdbc044`

## 1. before / after

| 指标 | before（`bdbc044`） | after | 变化 |
|---|---|---|---|
| `pytest tests -q` collected | 454 | 426 | −28（−6.2%） |
| failed | **23**（6 例 + 17 subtest） | **0** | 全绿 |
| skipped | 0 | 2（env 集成，见 §6） | 显式 skip 并说明 |
| 全量耗时 | 52.37s | 37.67s | −28% |
| 收集耗时 | 14.32s | 13.98s | 持平（本机 pytest/site 环境开销，非测试代码） |
| subtests passed | 34 | 42 | 合并后的表驱动 subTest 增加 |
| 快速道（`-m "not env and not slow"`） | — | 416 passed / 10 deselected，32.42s | 新增 |
| repo 文件 | 29 个 `tests/test_*.py` + 1 个未收集的 `harness/tests/test_claude_md_paths.py` | 29 个 `tests/test_*.py`，`harness/tests/` 删除 | 删 1 文件 |

命令：

```sh
cd /workspace/toolkit-opbench
python3 -m pytest tests -q                 # 全量（= make test）
python3 -m pytest tests -q -m "not env and not slow"   # 快速道
OPBENCH_READY_INTEGRATION=1 python3 -m pytest tests -q # 连整仓 ready 集成检查一起跑
```

## 2. 基线红：23 个失败 = 5 类，没有「真运行时代码 bug」

| # | 用例 | 数量 | 定性 | 根因 |
|---|---|---|---|---|
| A | `test_check.py::TestClaudeMdNeutrality::test_c_arm_names_only_driver_not_operator_cards` / `test_c_arm_now_requires_loop_evidence` | 2 | **测试过时（契约漂移）** | `harness/arms/c.py` 的 `CLAUDE_MD` 在 2026-12-05 两次改版：固定卡目录（commit `b21cb45`，必须点名 `op-moe-layer-l1` 并禁自建副本）+ receipts 可溯源口径（commit `83e0230`）。测试仍断言旧文案（“CLAUDE.md 不许出现任何 `op-*`”“必须出现 `invalid:no_loop_evidence`/`advance.py`/`op_bootstrap`”），必然红 |
| B | `test_check.py::TestAnswerIsolation::test_isolated_cwd_outside_repo` / `test_isolated_cwd_subdirs_exist_and_writable` | 2 | **环境红 + 测试隔离缺陷** | 用例只 patch 了 `ISOLATED_ROOT`，但 `launch.isolated_cwd()` 会先真调四道污染门：`guard_transcripts_clean` 命中在跑真臂 → 轮转 attempt 的 transcript；`guard_tmp_clean` 命中 `/tmp` 里 in-flight 时臂产物（`moe_fastmath_*`、`probe_mfma.cpp`，属主 opb_c）→ RuntimeError。单测随机器状态漂移，且**会扰动正在跑的臂**（本次基线跑实测轮转了 1 份 attempt-61 transcript） |
| C | `test_data.py::TestDefinition::test_repo_templates_are_valid` | 17 subtest | **夹具红（仓库数据状态）** | 扫描 `tasks/*/workload.jsonl` 并要求 `split()` 成立（public+holdout 各≥1）。但仓库里 17 道题是在飞/派生任务副本（`moe-layer-l1-opt*` ×16、`gemm-fp8-l1`），只有 4 件套（task.md/definition/workload/reference），`check.py`/`expect.md`/`baselines` 由实验管线后补，workload 也只有 public 档 → `split()` 抛「没有 holdout 实例」 |
| D | `test_ready.py::TestReady::test_complete_ok` / `test_baseline_ok` | 2 | **夹具红（整仓状态 + GPU 基线）** | 同上 17 道未完工副本 → `check_task_complete` 报「17 道题不完整」；且这 17 道没有 `baselines/<id>.json`（基线要用 GPU 实测生成，当前 GPU 被在飞真臂占着）→ `check_baseline` 报「缺 17 道基线」 |
| E | `harness/tests/test_claude_md_paths.py`（2 例） | 2（**未被 `make test` 收集**） | **死测试** | 测的是 CLAUDE.md 里 `advance.py`/`op_bootstrap.py` 死链；这两个命令在 2026-12-05 文案改版后已从模板移除 → 必红。目录 `harness/tests` 不在 `pytest tests` 的收集路径（`Makefile: test: pytest tests/ -q`），属残留 |

结论：没有发现非测试问题导致的运行期 bug；上报一个**文档/运行期口径缺口**（见 §7-2）。

## 3. 逐类处理

### 3.1 修复（fixture / 测试隔离）

| 问题 | 处理 | 文件 |
|---|---|---|
| B：单测真调四道污染门，扰动机器/真臂 | 新增 `TestAnswerIsolation._guards_off()`（contextmanager patch `ISOLATED_ROOT` + 四道门）；两条用例只测建目录/隔离语义。**新增 1 例** `test_isolated_cwd_runs_all_guards` 用 mock 断言四道门确实挂在 `isolated_cwd()` 上（防止“门装错位置=永不触发”回归） | `tests/test_check.py` |
| A：CLAUDE.md 契约漂移 | 测试更新到 2026-12-05 契约：固定卡白名单 `{op-moe-layer-l1, op-moe-layer-l1-opt}`、仍禁止其他 `op-*` 算子卡；loop 入口改为钉「`loop.py run` + 引擎收据 + `invalid:no_engine_evidence` + `[diag]`」四要素 | `tests/test_check.py` |
| C：17 道未完工副本被当作模板判 | 与仓库既有约定对齐（`TestTaskFilesTracked` 早已规定「写到一半的题不在本测试里判」）：所有 `definition.json` 仍必须加载；**只对六件套齐全的题**校验 `workload.split()`；`_TEMPLATE` 跳过。未完工清单交由 `harness.ready` 如实播报 | `tests/test_data.py` |
| D：整仓 ready 断言随工作区漂移 | 拆成两层：① 确定性夹具单测（`mock.patch(R.ROOT)`）：`check_task_complete` ok/缺件/模板跳过 3 例 + `check_baseline` ok/缺基线/非正值/缺 sclk/judgment 免基线 5 例（此前只有“整仓 ok”，检测路径没有覆盖）；② 整仓真实体检 2 例移入 `TestRepoReadinessIntegration`，`@pytest.mark.env` + 默认 skip | `tests/test_ready.py` |
| E：死测试 | 删除 `harness/tests/test_claude_md_paths.py`；其有效意图（CLAUDE.md 里让 agent 跑的 `loop.py` 路径必须在副本里存在）收口到 `TestArms.test_c_arm_writes_claude_config` 的断言 | `harness/tests/`（删除）、`tests/test_check.py` |

### 3.2 MERGE（参数化/表驱动，覆盖不减；括号内为测试函数数变化）

- `tests/test_timing.py`（37 → 22）：`median/mad/cv/geomean/overlap` 纯统计矩阵合并为 5 个 subTest 表驱动用例；`significant`、GPU 的 `flush/event` 保留独立。
- `tests/test_check.py`（77 → 69）：`leak`（5→2）、`verify_import_path`（4→1，并合回误放在 `TestClaimsExtraction` 的同主题用例）、`verify_numbers`（3→1）改表驱动；`hash/threads/…` 等断言边界各异的保留。
- `tests/test_data.py`（48 → 42）：definition 校验规则 7 例合并成 1 个 subTest 矩阵（case 名保留定位）。
- `tests/test_doctor.py`（25 → 21）：hy-smi sclk/busy/perf 解析 8 例合并为 4 例（同解析器的表驱动）。
- `tests/test_env_and_l5.py`（6 → 3）：ANTHROPIC_BASE_URL rstrip 4 个输入合并为 1 个表。
- 顺带清理死代码：`test_check/test_collect/test_correctness/test_data/test_multi` 里**位于文件中段**的 `if __name__ == "__main__": unittest.main()`（直接运行会漏掉后面所有 class；CI 用 pytest 不受影响，但属误导性死代码）。

### 3.3 KEEP（核心守卫，未动）

budget/成本上限（`test_cost_cap`、`TestArmBudgetComparability`）、隔离与写权（`test_cross_arm_contamination`、`TestAnswerIsolation` 权限类、`test_safe_rm` 35 例逐事故）、HIP 交付（`test_hip_delivery`、`test_acc*`/`test_perf_target_gate`）、状态归一化（`test_status_normalize`、`test_stop_gate_annotation`）、deliverable 溯源（`test_deliverable_provenance`、`test_launch_deliverable`）、engine evidence、constant/caliber、CLI、multi、score、collect、timing GPU 段等 —— 全部保留并通过。

### 3.4 QUARANTINE（显式 marker + skip 理由）

- `env`（2 例，`tests/test_ready.py::TestRepoReadinessIntegration`）：整仓 ready 体检需要「无在飞任务副本 + GPU 实测基线」，不是单测能保证的环境；默认 skip 并打印原因，`OPBENCH_READY_INTEGRATION=1` 启用。
- `slow`（8 例）：`test_accuracy_resolution`（2，真实跑用户实现 ~5s）、`test_check::test_check_solution_end_to_end`、`test_correctness::TestCheckAll::test_exact_passes`、`test_launch_deliverable` 4 个等待/轮转用例（真实 sleep）。快速道用 `-m "not env and not slow"` 排除，不影响全量覆盖。
- marker 在新增的 `pytest.ini` 里声明（`testpaths = tests`、`markers = env/slow`），全量跑不再有未知 mark 警告。

## 4. 当前全量输出（原文）

```
$ cd /workspace/toolkit-opbench && python3 -m pytest tests -q -rs
...
SKIPPED [1] tests/test_ready.py:209: 整仓 ready 是**工作区体检**而不是单测：需要 GPU 实测基线，且当前仓库
            有在飞实验的派生题副本（会如实报 17 道不完整 / 缺 17 道基线）。设 OPBENCH_READY_INTEGRATION=1 才跑。
SKIPPED [1] tests/test_ready.py:205: （同上）
424 passed, 2 skipped, 42 subtests passed in 37.67s
EXIT=0
```

基线（`bdbc044`）：`23 failed, 448 passed, 34 subtests passed in 52.37s`，`EXIT=1`。

## 5. 测试体系层面的发现

1. **单测会扰动真臂（已修）**：基线跑 `pytest tests -q` 时 `isolated_cwd` 的两条用例真调四道污染门，`guard_transcripts_clean` 轮转了在跑 attempt 的 Claude transcript（`/tmp/opbench-archive/20261206_005357-transcripts`），`guard_tmp_clean` 命中在飞 `/tmp` 残留。这不是用例写错一处，而是「单测不应该调用会改机器全局状态的入口」——修法是在测试里 patch 门、另加一条断言门挂载的用例。**建议**：以后任何调用 `launch.isolated_cwd/prepare_cwd` 的测试都必须 patch 守卫；守卫自身的行为用 temp 目录单测/真臂跑批验证。
2. 仓库里 17 道未完工派生题（`moe-layer-l1-opt*`、`gemm-fp8-l1`）是**实验管线资产**而非模板，单测把它们的缺件当格式错误判红没有意义；它们的完整度/基线应只由 `harness.ready` 与实验管线负责。本轨按此边界处理，`harness.ready` 的行为未改。
3. 收集耗时 ~14s 与本机 pytest（9.1.1）/site 环境相关（`python3 -X importtime` 显示 pytest 自身占大头），测试模块 import 不是瓶颈，未做进一步优化。

## 6. 未自动化项 / 遗留（交 lead）

1. **17 道派生题真正完工**：补 `check.py`/`expect.md`、给 workload 加 holdout 档、用 GPU 生成 `baselines/<id>.json`（`python3 -m harness.baseline --task <id>`）。当前 GPU 被在飞真臂占用，且这属于实验数据生产，不在测试清理轨内；本轨只保证单测不再误判它们。
2. **C 臂 CLAUDE.md 与运行期口径缺口（只报告，未改 runtime）**：`launch.py::enforce_loop_gate` 仍会对「没有 `runs/loop/*.jsonl`」的 C 臂交付判 `invalid:no_loop_evidence`，但 2026-12-05 改版后的 `harness/arms/c.py::CLAUDE_MD` 不再明示这个判负字符串（改成了 receipts 口径）。不是 bug，但 agent 可读文案里少了这条硬后果；是否补回由 lead/文案 owner 决定。
3. `harness/ready.py::check_correctness`/`check_arm_writable`/`check_gpu` 仍只在 `make ready`/真机上验证，未进单测（依赖 GPU/系统用户），保持现状。
