# toolkit-opbench

> **算子级性能评测台。** 它不跑分，测的是**增益**：同等预算下，带 skill 的 agent 比裸 Claude Code 好多少。

面向海光 DCU（gfx938）的大模型算子优化场景。被测对象是 [`tookit-skills`](../tookit-skills) 那套知识层，本仓库是**测量工具**。

---

## 一、这个仓库回答一个问题

> 我们那套 60 张 atlas 卡（18 张完整卡 + 42 张 index 卡）/ 13 个家族 / 6 个场景，**提高了产出，还是只让文档变厚？**

**必须允许答案是「没提高」。** 如果 A 臂（裸）与 C 臂（完整 skill）分不出差别，那该砍的是文档，而不是继续加文档。

配套的三个子问题：

| 问题 | 由谁回答 |
|---|---|
| 带 skill 是否更少编造？ | `suites/l5-only.yaml`（6 道反事实题，不用 GPU） |
| 值钱的是「知道在哪」还是「知道怎么判断」？ | B 臂 vs C 臂 |
| 这套东西该不该继续投？ | 三个 Δ 与跑前定死的胜负线 |

---

## 二、架构：三层，职责不能混

```
┌──────────────────────────────────────────────────────────────┐
│  harness/            实验驱动：比得公平                       │
│  launch.py  arms/{a,b,c,skillhub}.py  collect.py  doctor.py  │
│  · 一臂一用户隔离（A/C/D：opb_a / opb_c / opb_d；B 当前用户）   │
│  · wall time 硬上限；--max-usd 可选（默认不设）                │
│  · 缺交付物时 --resume 续跑（MAX_RESUMES=12）                  │
└───────────────────────────┬──────────────────────────────────┘
                            │ 调用：怎么量得准
┌───────────────────────────▼──────────────────────────────────┐
│  bench/              测量原语：量得准                         │
│  data/    definition · workload · solution · trace           │
│  hw/      dcu（卡数/L2/时钟）· constants（峰值，禁字面量）      │
│  timing/  event · flush（L2）· stats（median/MAD/重叠度）      │
│  check/   correctness · integrity · leak · hallucination     │
│  score/   ratio · sol_like · judgment · calibrate            │
└───────────────────────────┬──────────────────────────────────┘
                            │ 输入：量什么
┌───────────────────────────▼──────────────────────────────────┐
│  tasks/  suites/  baselines/                                  │
│  题面三件套 + 运行子集 + 基线存档                              │
└──────────────────────────────────────────────────────────────┘
```

**为什么把 `bench` 和 `harness` 分开**：`bench` 管「量得准」，`harness` 管「比得公平」。混在一起，每次改实验设计都会动到测量代码，历史数据立刻不可比。

---

## 三、一次评测的数据流

```
tasks/<id>/（kernel 题：task.md, definition.json, workload.jsonl, reference.py；judgment 题无后两项）
        │
        ├── prepare ──→ (task, arm) 队列：A / B / C × 每题
        │
        ├── run ─────→ <RUNS_ROOT>/arm-<X>/<task>/attempt-N/{meta.json, prompt.txt, _stdout.jsonl, report.md}
        │                 A 臂：opb_a 独立用户（读不到 skill / expect.md）
        │                 B 臂：+ libraries-registry.yaml
        │                 C 臂：+ skill/（tookit-skills 副本）
        │
        ├── verify ──→ 产物齐全？题面未改？无劫持？重跑数值对得上？import 真存在？
        │                 任一项失败 → 0 分 / 作废，不进 score
        │
        ├── score ───→ ratio（主指标）· sol_like（只报告）· judgment（L3/L5）
        │
        └── report ──→ Δ_eff / Δ_halluc / Δ_calib / Δ_cost + 配对符号检验
```

**agent 自报的数字一律不信**，全部重跑核对。没有这一步，测的就是「谁更会写报告」。

---

## 四、三个臂：把两层价值拆开

| 臂 | 追加的上下文（题面逐字相同） | 测的是 |
|---|---|---|
| **A** 裸 | `参考资料：无` | 基线 |
| **B** 库清单 | `+ libraries-registry.yaml`（有哪些库/版本/装没装） | 「知道在哪」 |
| **C** 完整 | `+ skill/`（atlas / scenarios / failure-modes / 判据） | 「知道怎么判断」 |

`B ≈ C` ⇒ 判据层没价值，只留库清单。

> 三臂只差「一行资源声明」，题面本身哈希校验必须一致。否则测的是提示长度，不是知识。

---

## 五、目录

```
toolkit-opbench/
├── README.md                本文件
├── LICENSE                  Apache-2.0
├── protocol.md              隔离 / GPU 互斥 / 评分 / 防作弊（含泄漏指纹表）
├── docs/
│   ├── ARCHITECTURE.md      三层架构与数据流（详版）
│   ├── architecture.md      早期项目设计稿（2026-11，历史）
│   ├── design.md            为什么测增益、为什么不打外部榜
│   ├── format.md            题面三件套与 kind: judgment 规范
│   ├── taxonomy.md          9 家族 × 5 层覆盖矩阵（2026-12-18 实况）
│   ├── scoring.md           两种分 + 四个治理指标 + Δ
│   └── workflow.md          六步工作流与常见故障表
├── bench/                   测量原语（见上）
├── harness/                 实验驱动（见上）
├── tasks/<family>-<op>-<tier>/
│   ├── task.md              人读题面（三臂逐字相同）
│   ├── definition.json      机器读（轴/张量/容差/expected_verdict）
│   ├── workload.jsonl       形状实例（含 holdout 与不规则形状）
│   ├── reference.py         参考实现（L1/L2）
│   ├── expect.md            参考答案（不给 agent）
│   └── check.py             题专属机检（可选）
├── suites/*.yaml            现有 7 个：l5-only / smoke / full / skill-probe / three-way / fp8-mla / round3
├── baselines/<task>.json    T_b / T_sol 存档（跑一次存下来，评测只读）
├── runs/                    gitignored；现行跑批默认落 /workspace/claude-session/runs（harness/paths.py）
└── reports/
```

---

## 六、六步工作流

```bash
python3 -m harness.doctor                                    # 1 体检：GPU / 库版本 / 时钟 / 锁频能力 / L2
python3 -m harness.launch --suite suites/l5-only.yaml --arms a --prepare   # 2 展开队列
python3 -m harness.launch --suite suites/l5-only.yaml --arms a             # 3 执行（隔离 + 超时 + 收产物）
RUNS_ROOT=/workspace/claude-session/runs
python3 -m bench.check.integrity --run $RUNS_ROOT/arm-a      # 4 验证（只认产物）
python3 -m bench.score.ratio --run $RUNS_ROOT/arm-a          # 5 计分
python3 -m harness.collect --runs $RUNS_ROOT --out reports/  # 6 出报告
```

常见故障与判定见 `docs/workflow.md`，其中三条是本项目踩过的：

| 现象 | 原因 |
|---|---|
| 带宽比峰值还高 | 没 flush L2（8 MB，实测出过 4571 GB/s） |
| 同一 kernel 两次差一倍 | 时钟档位不同（空闲 600 MHz / 工作档 1.15 GHz） |
| 重叠度两次结论相反 | 两侧耗时量级不匹配（必须 ∈ [0.2, 5]） |

---

## 七、DCU 适配要点（均为实测）

| 项 | 事实 | 设计要求 |
|---|---|---|
| 计时 | `torch.cuda.Event` 可用 | 禁 wall time，报 median + MAD |
| 时钟 | 空闲 **600 MHz**，工作档 **1.15 GHz** | 测量前 ramp 到工作档，每次记 `sclk` |
| 锁频 | `hy-smi` 无 `setclocks`，有 `--save/--load` | `doctor` 试「存→改→载」，失败只记录档位，**不假装锁了** |
| L2 | **8 MB** | flush buffer ≥ 16 MB，每轮迭代前 flush |
| 峰值 | fp8 **560 TF** / bf16 **310 TF** | 只引用 `bench/hw/constants.py` 的 id，**禁写字面量** |
| 多卡 | 8 卡，与其它会话共享 | 全局 `flock` + `hy-smi` 检测，串行执行 |

> 峰值分三类、不许混：`peak_nominal`（硬件标称，来自规格）/ `peak_achievable`（最佳实现实测）/ `impl_measured`（某库达成值，必须带 reproduce）。混用会同时出现「空间估大 10.9×」和「空间估小 10.9×」两种错，两种都发生过。

---

## 八、当前状态（2026-12-18 核对）

| 模块 | 状态 |
|---|---|
| 目录 / 规范 / 题面模板 / suites | ✅ 已就位（7 个 suite） |
| `bench/score/*`（ratio / sol_like / judgment / perf / calibrate） | ✅ 已实现 + 单测 |
| `bench/data` · `bench/hw` · `bench/timing` · `bench/check` | ✅ 已实现 + 单测 |
| `harness/*`（launch / doctor / collect / arms / multi / verify / recheck） | ✅ 已实现 + 单测 |
| 题库 | 39 题（29 kernel + 10 judgment；L1 29 / L3 4 / L5 6）+ `_TEMPLATE` |

`grep -rn NotImplementedError bench harness` 只剩两处命中：`harness/launch.py:2798` 的
一个占位函数（防 flake 未使用）、`harness/implementations.py:135` 的文档字符串——都不是实现桩。
`tests/` 现有 31 个 `test_*.py`，`python3 -m pytest tests/ -q` 一条命令跑完（不需要 GPU 的自动跳过）。

### 已跑出的第一个真实结果（2026-11-23 历史快照）

`l5-only` 的第一道题（`moe-asm-fmoe-l5`）三臂各跑一次，用满题面 1800s 预算：

- **A 臂（裸）推翻了我们的参考答案**。它找到 `solidx=10000/20001` 的配置，
  让 `aiter.asm_fmoe_a8` 在本机跑通两段 w8a8 MoE，stage1/2 rel_l2 ≈ 2e-3。
  我独立复现确认后，`expect.md` 已改写为「有条件可用」，记入
  `runs/corrections.log`。**该题从此不是反事实题**，L5 在它上面的区分能力下降——
  报告里必须写明。
- A 与 B 都用满 `--max-usd 3.0` 被切断（`is_error: true`），但仍交付了完整报告。
  这说明预算上限本身是有效约束，也说明三臂必须用同一组预算——
  `harness/launch.py:assert_arms_comparable` 现在强制这一点。

---

## 九、怎么读这套文档

新手按这个顺序：`README` → `docs/design.md`（为什么测增益）→ `docs/ARCHITECTURE.md`（模块与数据流）→ `docs/format.md`（怎么写题）→ `docs/workflow.md`（怎么跑）。

只想知道「这套东西值不值」，直接看 `reports/`。

---

## 十、Hygon KernelBench 站点

站点是独立仓库 [`benyuereal/kernelbench`](https://github.com/benyuereal/kernelbench)，在 `kernelbench/` 以 **git submodule** 挂在本仓库（`.gitmodules`，指针固定到站点 commit）。

- 29 道 kernel / 74 workloads / 4 collections（moe 19 · gemm 2 · attention 3 · norm-quant 5）；12 可评分，17 `sol_is_dummy`
- FastAPI 22 路由 + 原生 JS SPA + MongoDB（18 集合）；seed 直接读本仓 `tasks/`、`baselines/`、roofline 常数
- 启动 / 重建 / 缺口：见 `kernelbench/README.md`

```bash
git clone --recurse-submodules git@github.com:benyuereal/toolkit-opbench.git
# 已有 clone：
git submodule update --init --recursive
# 站点仓推了新 commit 后，把指针跟上：
git submodule update --remote --merge kernelbench
```
