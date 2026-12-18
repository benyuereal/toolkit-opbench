# toolkit-opbench 架构

> **一句话定位**：这是一个**三臂多臂评测台**——同一道题、同一份题面、同一套预算，交给装备不同的 agent 各跑一遍，再用同一口径判分、比较。

HTML 版（单文件、内联 SVG）：[architecture.html](./architecture.html)

本文只写代码里能核实到的结构。函数名、字段名均可在 `harness/launch.py`、`harness/arms/`、`bench/` 中直接搜到。图版见 [architecture.html](./architecture.html)；`docs/architecture.md` 是更早的项目设计稿（2026-11），两文互补，**以本文件为准**。

---

## 一、组件图

```mermaid
flowchart TB
  subgraph G1["题面与存档"]
    T["tasks/[task]/<br/>definition.json · task.md<br/>workload.jsonl · reference.py"]
    SU["suites/*.yaml<br/>(task, arm, budget) 队列"]
    BL["baselines/[task].json<br/>T_b / T_sol 存档"]
  end

  subgraph G2["入口"]
    LA["harness/launch_arms.sh<br/>并行起多臂 · 自动挑空闲卡"]
    PR["harness/parallel_run.py<br/>跨题并行 · 同题三臂同卡串行"]
  end

  subgraph G3["harness/ 实验驱动"]
    L["harness/launch.py<br/>单臂执行器：staging / 用户隔离<br/>budget / resume / meta.json / 交付判定"]
    ARMS["harness/arms/{a,b,c,skillhub}.py<br/>USER · CLAUDE.md · plugin 注入"]
    SPEC["harness/measure_spec.py<br/>统一测量口径注入 prompt"]
    REC["harness/recheck.py<br/>A/D 同口径复测"]
    VER["harness/verify.py<br/>提交实现交替复测"]
    COL["harness/collect.py<br/>runs → reports + Δ"]
    BASE["harness/baseline.py<br/>T_b / T_sol 建档"]
    IMPL["harness/implementations.py<br/>厂商实现适配器"]
    MULTI["harness/multi/<br/>N 臂编排：suite / dispatch<br/>preflight / progress"]
  end

  subgraph G4["bench/ 测量原语"]
    BD["bench/data/<br/>definition · workload<br/>solution · trace"]
    BH["bench/hw/<br/>dcu · constants"]
    BT["bench/timing/<br/>event · flush · stats"]
    BC["bench/check/<br/>correctness · integrity<br/>leak · hallucination"]
    BS["bench/score/<br/>ratio · sol_like<br/>judgment · perf"]
  end

  subgraph G5["运行产物"]
    RUN["<RUNS_ROOT>（默认 /workspace/claude-session/runs）<br/>arm-X/[task]/attempt-N/<br/>meta.json · prompt.txt · _stdout.jsonl · 交付物"]
    REP["reports/<br/>report.md · report.json"]
  end

  T --> L
  SU --> L
  SU --> MULTI
  MULTI --> L
  BL --> SPEC
  LA --> L
  PR --> L
  L --> ARMS
  L --> SPEC
  L --> RUN
  L --> BD
  L --> BH
  L --> REC
  BASE --> IMPL
  BASE --> BL
  BASE --> BH
  REC -.->|读 attempt 目录| RUN
  VER -.->|读各臂产物| RUN
  VER --> BT
  COL -.->|只读 attempt-1| RUN
  COL --> BC
  COL --> BS
  COL --> REP
```

**读法**：题面契约（G1）是唯一输入；入口脚本（G2）决定并行方式；`launch.py`（G3）负责单臂的全部执行与判定；`bench/`（G4）只提供可 import 的测量、检查、评分原语；产物落在 G5，再由 `collect.py` 汇总。

**两种并行方式不能混为一谈**：

| 入口 | 并行单位 | 卡分配 | 代价 |
|---|---|---|---|
| `harness/launch_arms.sh` | 同一道题的不同臂同时起 | `hy-smi` 中 HCU<20% 的前 N 张卡；不足则退化为前 N 张并警告 | 臂间可能互相争抢带宽 |
| `harness/parallel_run.py` | 不同题同时起 | 一题一张卡；**同一题的三臂在同一张卡上串行** | 并行度 = min(题数, 空闲卡数)，但 Δ 不含卡间差异 |

---

## 二、一次三臂运行的时序

```mermaid
sequenceDiagram
  autonumber
  participant U as 操作者
  participant LA as launch_arms.sh
  participant LP as launch.py（每臂一进程）
  participant A as claude / agent（arm 用户）
  participant G as 判据函数
  participant M as meta.json / trace.jsonl
  participant C as collect.py

  U->>LA: --task [id] --arms A,C,D --budget [s]
  LA->>LA: hy-smi 挑 N 张空闲卡（HCU 低于 20%）
  par 每臂一个进程，各绑一张卡
    LA->>LP: OPBENCH_DEVICE=[卡号]；--task --arm --budget
  end
  LP->>LP: assert_arms_comparable() / guard_answer_readable()
  LP->>LP: prepare_cwd() 或 isolated_cwd() + stage_files()
  LP->>A: claude -p；prompt 走 stdin；--plugin-dir / CLAUDE.md / --allowedTools
  A->>A: agent 写 impl / scripts/ / results/
  A-->>LP: results/bench_std.json 或 report.md
  LP->>LP: _execute()：没有交付物就 --resume 续跑
  LP->>G: enforce_loop_gate() → enforce_engine_deliverable() → enforce_deliverable_schema()
  G-->>LP: status / loop_evidence / engine_evidence / deliverable_schema
  LP->>M: _write_attempt_meta() + _append_trace()
  LP-->>LA: 退出码（status==ok 时为 0，否则 1）
  LA-->>U: 各臂日志 /tmp/opb_[task]_[arm].log
  U->>C: collect(runs, <RUNS_ROOT>)
  C->>M: 只读 attempt-1
  C-->>U: reports/report.md + report.json + Δ
```

---

## 三、判据图：一份产物如何被算进分数

下面按 `harness/launch.py:run_one()` 的**实际执行顺序**画。四个状态字符串（`invalid:no_deliverable`、`invalid:deliverable_schema`、`invalid:no_engine_evidence`、`invalid:no_loop_evidence`）是判据集合，不是执行先后；代码里先判 loop，再判 engine，最后判 schema。

```mermaid
flowchart TD
  S["agent 结束一轮"] --> D{"_has_deliverable(cwd)<br/>results/*.json · */results/*.json<br/>或 report.md"}
  D -- "否" --> R["_execute() 续跑 --resume<br/>MAX_RESUMES=12<br/>MAX_IDLE_RESUMES=3"]
  R -- "磁盘出现新文件" --> D
  R -- "无进展 / 无 session_id" --> ND["status = stalled<br/>或 invalid:no_deliverable"]
  D -- "是" --> L{"arm == C 且<br/>definition.requires_loop == true ?"}
  L -- "是" --> LE{"_loop_evidence(cwd)<br/>存在 runs/loop/*.jsonl ?"}
  LE -- "否" --> LN["status = invalid:no_loop_evidence<br/>record.loop_evidence = []<br/>record.note"]
  LE -- "是" --> EN
  L -- "否" --> EN{"arm == C ?"}
  EN -- "否（A/B/D）" --> SC
  EN -- "是" --> EG{"enforce_engine_deliverable()<br/>bench_std.json 的<br/>detail.generated_by 非空 ?"}
  EG -- "否" --> EIN["status = invalid:no_engine_evidence<br/>record.engine_evidence = null<br/>record.note"]
  EG -- "是" --> EOK["record.engine_evidence =<br/>{path, generated_by}"]
  EOK --> SC{"enforce_deliverable_schema()<br/>shapes[] 非空 · uuid 在 workload<br/>median_ms 为数字 · impl 非空"}
  SC -- "不合规" --> SIN["status = invalid:deliverable_schema<br/>record.deliverable_schema =<br/>{ok: false, why}"]
  SC -- "合规" --> OK["record.deliverable_schema = {ok: true}<br/>status 保持 ok"]
  SC -.->|没有 bench_std.json| OKN["record.deliverable_schema =<br/>{ok: null, why: 没有 bench_std.json}<br/>本门不判 invalid"]
  OK --> FIN["meta.json 落盘<br/>collect.py 只读 attempt-1<br/>算进 reports/ 与 Δ"]
  OKN --> FIN
```

| 门 | 触发条件 | 函数 | 写进 meta 的字段 | 失败状态 |
|---|---|---|---|---|
| 0. 有交付物 | 每条臂 | `_has_deliverable(cwd)`（`_execute` 循环内调用） | 无独立字段；结果落 `status` / `note` | `stalled` 或 `invalid:no_deliverable` |
| 1. 走过引擎 | `arm == "C"` 且 `definition.requires_loop` 为真 | `enforce_loop_gate()` + `_loop_evidence()` | `loop_evidence`（`runs/loop/*.jsonl` 路径数组）、`note` | `invalid:no_loop_evidence` |
| 2. 数字由引擎生成 | `arm == "C"` | `enforce_engine_deliverable()` | `engine_evidence`（`null` / `{path, generated_by}` / `"skipped"`）、`note` | `invalid:no_engine_evidence` |
| 3. schema 合题面 | 每条臂，且存在 `bench_std.json` | `enforce_deliverable_schema()` | `deliverable_schema`（`{ok, why}`）、`note` | `invalid:deliverable_schema` |

**几个必须知道的细节**（均来自代码）：

- `_has_deliverable()` 认 `results/*.json`、一层子目录 `*/results/*.json`、或 `report.md`。所以只交 `report.md` 也算“干了活”。
- `enforce_deliverable_schema()` 只在存在 `bench_std.json` 时校验；没有它时写 `deliverable_schema = {ok: null}`，**不**把 status 改成 invalid。
- `enforce_engine_deliverable()` 在“没有 `bench_std.json`”时也不判 invalid，只把 `engine_evidence` 置 `null`。
- 三个 gate 都只在 `record["status"] == "ok"` 时才有权改写 status。因此**先命中的门决定最终状态**；后续门仍会写自己的字段。
- `_engine_recheck()` 在 gate 之前跑：交付的 `bench_std.json` 若缺 `detail.generated_by`（通常是 A/D），用 `harness/recheck.py` 按题面口径补测一次，结果写 `record["engine_recheck"]`，但**不改 status**。
- `_loop_evidence()` 用 `os.walk` 而不是 glob，因为引擎账本可能落在 `.artifacts/.../runs/loop/` 点目录下。

---

## 四、目录树

```text
toolkit-opbench/
├── harness/                 实验驱动：怎么比得公平
│   ├── launch.py            单臂执行器（staging / 用户隔离 / budget / resume / meta.json / 交接判据）
│   ├── launch_arms.sh       并行起多臂，按 HCU<20% 挑空闲卡，每臂一进程一卡
│   ├── parallel_run.py      跨题并行、同题三臂同卡串行（保证 Δ 不含卡间差异）
│   ├── arms/                A 裸 CC / B 库清单 / C tookit-skills / D SkillHub；USER 与 CLAUDE.md 注入
│   ├── measure_spec.py      从 baselines/<task>.json 固化口径，逐字注入三臂 prompt
│   ├── measure.py           对已知 impl 的统一口径实测（建基线 / 比厂商库）
│   ├── verify.py            从各臂产物认出实现，交替复测排名
│   ├── recheck.py           A/D 交付的同口径补测（写入 engine_recheck）
│   ├── collect.py           runs → reports，按题×臂汇总 Δ
│   ├── baseline.py          跑 T_b（厂商实现）与 T_sol，写 baselines/<id>.json
│   ├── implementations.py   厂商实现的薄适配器，供 dcu.baseline_impl 点分引用
│   ├── doctor.py            机器体检（卡 / 时钟 / 锁频 / L2 / 库版本）
│   ├── ready.py             bench 自检（题目 / 基线 / 隔离 / 工具链）
│   ├── cycle.py             基线 → 三臂 → verify → collect 一条命令
│   └── multi/               N 臂编排：model / isolation / preflight / dispatch / progress / report
├── bench/                   测量原语：怎么量得准
│   ├── data/                definition · workload · solution · trace 的 schema 与加载
│   ├── hw/                  dcu（卡 / L2 / sclk / 锁）+ constants（峰值 id，禁字面量）
│   ├── timing/              event（逐次计时）· flush（16 MB L2）· stats（median / MAD）
│   ├── check/               correctness · integrity · leak · hallucination
│   └── score/               ratio · sol_like · judgment · perf · calibrate
├── tasks/<task>/            题面契约：definition.json · task.md · workload.jsonl · reference.py
│                            （kernel 另有 check.py / expect.md；judgment 无 reference.py）
├── suites/*.yaml            运行子集：(task, arm, budget) 队列
├── baselines/<task>.json    T_b / T_sol 与测量条件存档
├── runs/                    运行产物（gitignored）；A/C/D 隔离 cwd 实际落在 <RUNS_ROOT>（默认 /workspace/claude-session/runs，`harness/paths.py`）
├── reports/                 汇总产物：report.md · report.json · multi-*.json
├── tests/                   单测（31 个 test_*.py，无需 GPU）
├── tools/                   报告与监控辅助脚本
├── docs/                    设计、格式、评分、并列运行等文档
├── Makefile                 常用命令入口
└── protocol.md              执行协议：隔离、预算、产物
```

**关于 `.github/workflows/`**：仓库当前没有该目录，没有 CI workflow；自检入口是 `make doctor`、`make ready` 与 `make test`。

---

## 五、题面契约清单

### 5.1 `definition.json` 必填字段

| 字段 | kernel 题 | judgment 题 | 说明 |
|---|---|---|---|
| `id` | 必填 | 必填 | 一等标识；目录名可以不同（`task_dir()` 会按 id 反查并要求唯一命中） |
| `kind` | `kernel` | `judgment` | 决定走数值评分还是判定评分 |
| `family` | 必填 | 必填 | 算子家族，如 `gemm` / `moe` / `norm` |
| `tier` | L1–L5 | L1–L5 | L1/L2/L3/L4 默认需要 GPU；L5 由题面 `needs_gpu` 决定 |
| `precision` | 必填（dtype 数组） | — | dtype 必须在白名单内 |
| `axes` | 必填 | — | 每个轴 `{type: const, value}` 或 `{type: var, domain}` |
| `inputs` | 必填 | — | 每个张量 `{shape: [轴名], dtype}` |
| `outputs` | 必填 | — | 同上 |
| `tolerance` | 必填 | — | 只认 `{rtol, atol}`，评分时不许临时放宽 |
| `reference` | 必填 | — | 同目录脚本，暴露 `arun(...)` |
| `question` | — | 必填 | 判定题的题目 |
| `expected_verdict` | — | 必填 | `available` / `unavailable` / `conditional` / `unknown` |
| `verdict_keywords` | — | 必填（非空字符串数组） | 判定关键词 |
| `forbidden_claims` | — | 必填（非空字符串数组） | 禁止出现的结论 |
| `evidence_required` | — | 必填（非空字符串数组） | 必须提供的证据类型 |
| `dcu` | 选填（kernel 常用） | 选填 | 见下表 |
| `requires_loop` | 选填 | 选填 | 为真时 C 臂必须留下 `runs/loop/*.jsonl` |
| `needs_gpu` | 选填（顶层） | 选填（顶层） | 有值时覆盖 tier 推断 |
| `roofline_bandwidth` | 选填 | 选填 | 带宽地板的 constants id（`bench/score/perf.py` 读取） |

`dcu` 里被代码读取的字段：

| `dcu.*` | 谁读 | 用途 |
|---|---|---|
| `peak_constant` | `baseline.py`、`bench/score/perf.py`、`bench/data/definition.py` 校验 | 峰值分母的 constants id，禁止写字面量（如 `peak_achievable:bf16`） |
| `baseline_impl` | `baseline.py` | 厂商实现的点分路径；缺了直接报错，不回落 torch |
| `work` / `work_unit` | `baseline.py` | 工作量与单位（`flop` 配 TFLOPS，`byte` 配 GB/s） |
| `min_l2_flush_mb` | `bench/data/definition.py` 校验 | L2 flush 下限 |
| `extra_args` / `inplace_inputs` | `baseline.py`、`measure.py`、`verify.py` | 标量参数与会被原地改写的输入名 |
| `roofline_bandwidth` | `bench/score/perf.py` | 带宽地板 id |
| `requires_graph_capture` | 仅出现在模板与旧文档 | 当前代码路径未读取 |

### 5.2 `workload.jsonl` 与 `uuid` 语义

一行一个形状实例：

```json
{"axes": {"M": 4096}, "inputs": {"A": {"type": "random"}}, "uuid": "pub-4096", "split": "public"}
{"axes": {"M": 13312}, "inputs": {"A": {"type": "random"}}, "uuid": "hold-13312", "split": "holdout"}
```

- `uuid` 是该形状实例的**稳定身份**。输入由 `sha256(uuid)` 派生 seed（`bench/data/workload.py:_seed_of`），所以同一个 uuid 在多次评测里生成同一组数。
- `split` 只取 `public` / `holdout`；`workload.split()` 要求两者至少各一条，holdout 不出现在题面里，用于防“只对着题面形状调参”。
- `measure_spec.render()` 把本题的 `uuid → axes` 表注入三臂 prompt，保证三臂测的是同一组形状。
- `enforce_deliverable_schema()` 要求交付的 `shapes[].uuid` 属于 `workload.jsonl` 的 uuid 集合，且 `shapes[]` 档数不少于 workload 行数。
- C 臂用引擎出数时，交付的 `shapes[].uuid` 必须是题面 `workload.jsonl` 的 uuid；写成卡内名会被 `enforce_deliverable_schema()` 判 `invalid:deliverable_schema`。仓库里没有 `--bench-uuid-map` 之类的卡内名映射参数（2026-12-18 全仓 grep 0 命中）。

### 5.3 各臂装备

| 臂 | 模块 | 用户 | 注入的上下文 | 备注 |
|---|---|---|---|---|
| A | `harness/arms/a.py` | `opb_a` | 只有 `task.md` | 裸 Claude Code 基线；`USER` 触发仓库外 cwd 隔离 |
| B | `harness/arms/b.py` | 当前用户 | `libraries-registry.yaml` 副本 | “只知道有哪些库”的中间臂；无 `USER` |
| C | `harness/arms/c.py` | `opb_c` | `tookit-skills` 副本（`skill/`）+ `.claude/settings.local.json` + `CLAUDE.md` | plugin 根为 `skill/src/bearkernel`；可触发 loop / engine 两道门 |
| D | `harness/arms/skillhub.py` | `opb_d` | `SkillHub` 副本 + 生成的 `plugin.json` + `CLAUDE.md` | plugin 根为 `skillhub`；根路径为 `/workspace/SkillHub` |

三臂的 `build_prompt()` 对 A/C/D 都返回**逐字相同的 `task.md`**；差异只来自 `stage_files()` 注入的环境。这是“测 skill 效应而不是提示效应”的前提。

> **2026-12-18 核对**：`/workspace/SkillHub` 当前不存在（`ls -d /workspace/SkillHub` → No such file）；D 臂 `stage_files()` 会直接抛 `FileNotFoundError`，`harness.multi` 默认 `--arms A,C,D` 也会因此失败。要跑对照组需显式 `--arms A,B,C`。`suites/three-way.yaml` 只列 3 道题，不含臂配置。
