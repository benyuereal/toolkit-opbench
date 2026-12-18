# toolkit-opbench 审查结论 + 优化清单（2026-12-18）

> 快照：`toolkit-opbench` HEAD **`26ccb6f`**（= `de58daf` + 2026-12-18 审查第一批修），
> tookit-skills 为 2026-12-18 现状（18 张完整卡 / 60 atlas / 13 家族 / 6 场景）。
> 全量测试：**483 passed / 2 skipped**（修前 20 failed / 445 passed / 14 skipped）。
>
> 审查来源：① 测量有效性独立审查（task-9，20 条）；② 文档层机械扫描（docs audit，见
> `reports/docs-audit-20261218.md`）；③ 数据层审查（tasks/suites，见 §3）；④ lead 复核。
> **行号以 `de58daf` 为准**（修完文件行号会偏 1~40 行，按函数名搜更稳）。
>
> 只列"可复现的错 + 去哪改"：不写泛泛建议。

---

## 0. 四句话

1. **验收已经回绿**：20 红全归零，修了 7 处真 bug（全是"跨仓漂移"或"判据静默错误"）——清单见 §2。
2. **最致命的问题没修（P0，需要设计决定）**：**评分与复测是断开的**。最终表里的性能/Δ 仍读 agent 自写的
   `results/*.json` 和报告文本正则；reference 正确性从没对提交跑过 → **这套 bench 现在测到的是
   谁写文件写得好 + 当前的权限/扫描偶然**，不是三臂能力差。
3. **隔离与泄漏两张安全网都在起反作用**：A 臂实测能读 1993 个 skill 文件；C 臂被自己的 skill 树
   （79 个文件）判成 `leaked` 并踢出性能排名。
4. **统计说法 > 统计实现**：文档写的符号检验 / 几何平均 / Δ_calib / Δ_cost 在代码里 `grep` 0 命中；
   `collect.py` 只有 3 个 `<20pt→砍文档` 的硬编码 if，`multi/report.py` 的 `<5%` 直接写
   "没有可辨识的提升"，无视 n=1 与无检验。

---

## 1. 优化清单（按性价比排，**未修**的部分）

### P0 —— 不改掉这些，跑出来的 Δ 不可信

| # | 问题 | 证据（`de58daf` 行号） | 建议动作 |
|---|---|---|---|
| P0-1 | **自报数字就是主指标，复测没进成绩** | `collect.py:245-291`（`_extract_t_ms` 读 `results/*.json` 的 `median_ms`/`median_s`/兜底 `min(*_ms)`，`setdefault` 取先到值）；`collect.py:392-451` `_score_perf`；`ratio.py:85-142`。`verify.py` 只手工写 `reports/verify-last.json`（`verify.py:768`），`collect` 不读；`recheck` 只写 `meta.engine_recheck` 并注明"不改变 status/判据"（`launch.py:2104`，调用 `1569`）；`launch.py:2126-2129` 只要 `detail.generated_by` 非空即**跳过复测** | **性能分只吃 verify/measure 的实测 JSON**（`t_k` 由 harness 的 event 计时取得）；verify 缺失 → 该单元 `invalid`，**不回落自报**。复测闸：读 `results` → 拿 impl → 跑 reference → 对比。`_extract_t_ms` 保留作诊断，不进分 |
| P0-2 | **正确性硬门槛在 collect 没生效** | `_score_perf` 只排 `leaked`（`collect.py:404-406`），不看 `status/accuracy`；`_deltas` 把 invalid/leaked/no_progress 全计入（`477-483`）；`render_report:580` 却写"不通过该题的臂不进表" | `_deltas` 先按 `meta.accuracy/status` 过滤再算；过滤后 n<2 就报"无数据" |
| P0-3 | **`enforce_accuracy` 既弱又坏** | `launch.py:2819-2852` 只在一个 M 形状上 `cos>=0.99`，忽略 `tolerance`/holdout/压力；`shape_of` 只认 const+`M`（`2857-2861`）→ var 轴 `S`/`CAP` 的题（lin-causal、mla-sparse、moe-align）**KeyError ⇒ 一律 invalid:accuracy**。`check_all` 只在 `ready.py:169` 自检 reference，从未用于提交 | 用 `bench/check/correctness.py::check_all` 重写：public+holdout+**压力档**+`tolerance`；shape_of 修 var 轴 |
| P0-4 | **A 臂隔离失效** | protocol §2.1 的 `mv /workspace/toolkit_skills` **不在代码**（仅 `protocol.md:18-25`）；`/workspace/tookit-skills` 是实体目录，`/workspace/toolkit_skills` 只是软链 → mv 软链藏不掉实体。`su opb_a` 实测可读 **1993/111460** 文件（cards 149、skills 118、atlas 22）；`hard_preconditions`、`49.8 TF` 等就在可读文件里；A/D 根目录 705（C 700）→ 4 处可互读 | **真正执行隐藏 + 权限隔离**（chmod 700 + 实体目录不在 A 用户可读路径）；启动前实测门（`isolation.verify_isolation` 已能查出 4 条，必须 preflight 拦截） |
| P0-5 | **跨臂可互读 + B 无用户 + 默认臂不是 A/B/C** | `isolation.verify_isolation(A,C,D)` 实测 4 条 issue；`b.py` 无 `USER` → `ensure_users` 报错、`_su_prefix` 空 ⇒ **B 以 root 跑**（可改一切）；`multi/__main__.py:23` 默认 `A,C,D`；`three-way.yaml` 也是 A/D/C → **"B≈C 判据层"在当前主流程根本没跑** | 加 `opb_b` 用户、把 B 放进默认臂；先修 705 再开跑。**在 B 没 User 之前，B 臂的结果一律不采信** |
| P0-6 | **泄漏扫描把 C 臂自己判 leaked** | `leak.scan_dir` 扫整个 attempt（`leak.py:59-77`）；C 的 cwd 有整份 skill 副本（`c.py:329-339`，未排除）→ 实测 attempt-71 命中 **79 文件、全部在 `skill/`**；`collect.py:239-242,361,404-406` → C 的 leaked=True 被排除排名，报告却写"A 臂泄漏"。另题面里的 `49.8 TF`/`560 TF` 也会误报 | **只扫 agent 自撰文件**（report.md/results），**只对 A 生效**；从扫描词表里剔题面/题源串 |
| P0-7 | **`collect` 只看 attempt-1** | `collect.py:28,61-77` 固定 `attempt-1`；C 的 moe-layer-l1-opt 有 **71 个 attempt**，`attempt-1` 是 inconclusive，`attempt-71` 才是 budget_exhausted 带着交付物 → 报表用的是最旧那个 | 取「同 multi.collect」的最新有交付 attempt；刷新 `reports/`（现在 `multi-state.json` 是 12-03，`report.md` 11-24） |

### P1 —— 口径/预算/统计错，会让结论反向

| # | 问题 | 证据 | 建议动作 |
|---|---|---|---|
| P1-1 | **跨形状口径错配** | 基线 `t_b/t_sol` 是**跨形状几何平均**（`baseline.py:272-278`）；collect 却在公共形状里按字典序取**第一个**（`collect.py:410-420`），floor 又固定用 `pub[0]` axes（`426-436`）。实测 `mla-sparse-l1` 选 `pub-S2048` 耗时配 `pub-S512` 的 floor 0.085（应 0.341，roof 虚高 4×）；`norm-act-swiglu` 基线只有 `pub-8192`（0.299），verify-last 却拿 M=128 的 0.10ms 对 0.299 报 "2.97x"；`moe-gating` 基线 t_sol=0.00188 与 floor 0.043 矛盾 | **每形状各算 floor**、per-shape ratio 再几何平均；从 workload 重建基线；清旧档 |
| P1-2 | **SOL 分母类/值不自洽，换分母结论会反** | `gemm-bf16` 的 t_sol(0.6966) **> t_b** (0.6691) → `sol_like.score` 反向（`sol_like.py:14-35` 未处理 t_sol>t_b）；`peak_achievable:bf16=279` 与文档自述 307 冲突；constants 自己注明 R2W2 应用 1:1=1680 而非 copy=1350（rmsnorm 仍用 copy）；`gemm-fp8-l1` 用 `peak_nominal:fp8=560`（与 impl 49.8 差 10×） | 统一 achievable 口径、按读写比选档；**t_sol>t_b 直接标 invalid 报警**（不报分） |
| P1-3 | **预算双限是假的；超预算照样算 ok** | `DEFAULT_MAX_USD=None`（`launch.py:146`），只有 opt-in `--max-budget-usd`（`992-999`）→ token 无上限；`timed_out` 且磁盘有 results → `status="ok"`、`timeout_with_deliverable`（`launch.py:2022-2029`）；`collect` 不按 status 过滤 → 照样计分，与 protocol:10 相反 | 要么真加 token 上限，要么改协议；`timeout_with_deliverable` 不得按 ok 计分 |
| P1-4 | **有效结论率是报告文本正则** | `has_effective_conclusion`（`collect.py:120-155`）：有 `python3` 字样 + 带单位的数字即 True。实测 `"我跑了 python3 bench.py，得到 1.23 ms。"`（无产物）→ `(True,'有命令 + 数字/原始输出')` | 改机械验证：真实命令输出/文件存在+重放；文字不算结论 |
| P1-5 | **judgment 证据自证，编造报告拿 100** | `_evidence_from` 把整份 report 追加为 evidence（`collect.py:223`）；`_missing_kinds` 从报告里找 import/call/command/error_output 同义词（`judgment.py:144-159`）；无任何执行核验。实测**零文件**的编造报告得 `(100, 证据 3 条)` | evidence 只收落盘输出 + 命令真执行；不把 report 计入 |
| P1-6 | **交付 schema gate 不验 axes/uuid** | `enforce_deliverable_schema`（`launch.py:3043-3072`）只查 uuid∈workload、median_ms 是数、len≥expected；不查 axes 逐项一致、不查重复 uuid、不查 min/mad、不查是否实测。题面 measure_spec:137 却写"多一个键裁掉、少一个直接无效"——**未实现** | 严格比对 `uuid→axes`；重复/缺档判无效；数值必须来自实测 |
| P1-7 | **C 的"引擎证据"可自写** | `_loop_evidence`（`launch.py:3316-3369`）只认 `runs/loop/*.jsonl` 里任意行 `ts>=started_at`，不验 schema/decision/receipt；`enforce_engine_deliverable`（`3081-3138`）只要 `detail.generated_by` 非空 | 用 receipt 哈希/签名 + 账本 schema 验证；复测不能因任意字符串跳过 |
| P1-8 | **C 的 treatment 不只是知识层，还有 240 行长流程 prompt** | `c.py:47-286` 的 CLAUDE.md 有工具优先级/硬规则/时间盒，还硬编码一张 `moe-layer-l1` 卡（`c.py:56,59`）；A/B 没这文件；A 的 `build_prompt` 漏"参考资料：无"（`a.py:6-8` vs `14-16`） | 把 CLAUDE.md 当共处理变量（A/B 加等长中性声明或对 C 说清）；解析增益时扣掉 prompt 形态差异 |
| P1-9 | **无统计检验，却自动给胜负结论** | protocol:91 / WHY-AND-HOW:114-125 声称符号检验/Wilcoxon+p 值；代码 0 行（全仓 grep）；只有 `stats.py:43-53` 的 `k×MAD` 与 `collect.py:497-512` 三个硬 if；`multi/report.py:128-139` `<5%` 自动 null 解释 | 实现配对符号检验+效应量+最小样本 8~10；不显著只报"无证据"，**不自动"砍文档"** |
| P1-10 | **幻觉率可被"少说话"洗掉** | `rate=failed/checked`（`hallucination.py:236-238`）：checked=0 → 0；只抽 ratio 数字（`solution.py:329-330`）与 import/libs，**ms 级数字不检**；数字只对 agent 自己的 `results/*.json` 核（`hallucination.py:143-160`），两边一起编即过 | 分母固定为全部声明/任务；把 headline ms 数字也抽，对已验证实测核 |
| P1-11 | **shape 键丢轴 + 形状选择错** | `_shape_of` 只收 M,H,E,TOPK,N,K（`collect.py:294-303`）→ MLA 的 S/D/SKV 丢失、多档并成一键；`sorted(common)[0]` 字典序（413-414）；无共同形状时 `max(d.values())` 取的是**最慢**时间不是最大形状（417-420） | 以 uuid/全 axes 映射；选最大档而非首档 |

### P2 —— 打磨/文档欠账

| # | 问题 | 证据 | 建议 |
|---|---|---|---|
| P2-1 | 文档判据>代码：7 条防作弊里 5 条、Δ_calib（`calibrate.py` 无调用方）、Δ_cost、跨形状几何平均（`geomean_ratio` 无调用方）、按层（collect 无 tier） | `docs/scoring.md:33,55-66`、README:71 | 删文档说法或接线 + 回归单测 |
| P2-2 | 反作弊函数全是 dead code（线程/lazy/函数替换/shape-claim 无调用方） | `integrity.py:56-127` | 同上 |
| P2-3 | 入口打架：`cycle.py:151` 调 collect 不传 only_tasks（会混历史题）；`verify_arm` 只看 repo `runs/`（`cycle.py:88-96`）看不到隔离根；`make verify` 是 `bench.check.integrity` 不是重跑；`make score` 走 `ratio.score_run` 自报 | `cycle.py`、`Makefile:45-47` | 统一入口；固定 tasks 白名单；verify/score 接实测 |
| P2-4 | 参考基线旧档与新 workload 对不上：3 份 baseline 的 shapes 与 workload 不一致（lin-causal 少 pub-decode-128；moe-gating uuid 全旧；norm-act 少 decode），`t_sol<launch floor 0.043`；6 份 definition 的 axes.domain.values 缺 workload 真值 | ob-data 实测（本批已修 domain；**baseline 未重建**） | 重建 `baselines/<task>.json`（per-shape），别沿用旧聚合 |
| P2-5 | `suites/full.yaml` 39 个 id 中 **26 个不存在**（首个 `gemm-quant-per-token-l1` 就 FileNotFoundError）→ `prepare_suite` 直接死；4 处 budget < task.md 写明预算（1800<5400…） | ob-data 实测 | 重建 full.yaml = 当前真正可用 22 道（12 kernel 六件套 + 10 judgment）；修 budget |
| P2-6 | 17/29 kernel 缺 holdout / 缺 baseline（`gemm-fp8-l1` + moe 家族 16 份在飞题）——这是已知态，**状态报告要写明** | ob-data / ready 实测 | 不编数；在 `ready` 里显式标"未锚定" |

---

## 2. 这一批已经修掉的（`26ccb6f`，全量 483 pass / 2 skip）

| 类别 | 修了什么 |
|---|---|
| 20 红 → 0 | `test_arm_env` ×9：把期望改到"`OPS_FEAS_GUARD` 默认=1"（12-07 attempt-80 业主批准的止损，**不 revert 实现**）；`test_check` ×4：skillhub 根改 `/workspace/reference/SkillHub`、C 臂 CLAUDE.md 卡路径；`test_claude_md_paths` ×1；constants/collect/data/ready/target_card ×6：`bench/hw/constants.py` 上游候选首条改为 `/workspace/tookit-skills/src/bearkernel/skills/roofline/constants.yaml`（`op-roofline` 已改名）；`test_ready` 的 30/40 随路径归零 |
| 真 bug 1 | `bench/check/correctness.py`：`not dtype.startswith("float")` 把 **bfloat16** 判成"整数输出" → 28/30 道 bf16 题的压力档被**静默跳过**；改显式整数 dtype 集合 |
| 真 bug 2 | `bench/hw/dcu.py`：`sclk_of_device()` 在 `set_device(k)` 后仍读 0 号卡（600MHz）→ 读 `current_device()`（绑了 CSP 保持原逻辑） |
| 真 bug 3 | `harness/verify.py`：单臂复测失败 `timed[arm]` KeyError 拖垮整批 → 记 skipped 继续 |
| 真 bug 4 | `harness/launch.py`：target-card 门要 `op-<card>` 而 2026-12-18 卡名已去前缀 ⇒ 新交付必 `invalid:wrong_card` → 加 `_norm_card()`，两边归一；`_card_from_task_id` 返回 `<base>` |
| 真 bug 5 | `harness/launch.py`：`_skill_card` 兜底"唯一带 runs/loop 的卡"对新布局失效 → 也认 `.artifacts/ledger/<card>`；`_normalize_ok_by_evidence` 跟进 `.artifacts` 布局 |
| 真 bug 6 | `harness/arms/c.py`：CLAUDE.md 的卡路径 / brief 路径 / advance.py 入口 / atlas 路径全部跟进现布局 |
| tasks | 16 份 moe 家族 definition 补 **TOPK 轴**（`dcu.work` 用了未声明轴→roofline NameError）；6 份 axes.domain.values 补 workload 真值；15 份 task.md 旧 `Plugins/ops` 路径与旧 `op-` 卡名改新 |
| docs | 20+ 处死链/口径：卡数 46→60、家族名、39 题、9 ready 项、`OPBENCH_ENV=tsoc.env`、`harness/run.py`→`launch.py`、超时→同 attempt `--resume`、C 臂 plugin 根、`--bench-uuid-map` 不存在 等；历史稿加"历史"横幅；新增 `reports/docs-audit-20261218.md` |

---

## 3. 数据层审查（tasks / suites / baselines，ob-data 实测）

- **`suites/full.yaml` 已坏**：39 个 id 中 26 个在 tasks/ 无定义，`prepare_suite` 首个就 `FileNotFoundError`。须重建为当前真正可用的 22 道（12 kernel 六件套 + 10 judgment），文件头注明"原设计 39 未建题已移除"。
- **预算不自洽**：full 4 处、smoke 3 处、l5-only 1 处、skill-probe 1 处 `budget < task.md` 写明预算（`run_one` 会直接 raise）。
- **TOPK 轴缺失**（16 份 moe 家族）→ `dcu.work` eval 时 NameError。已修。
- **axes.domain.values 缺真值**（6 份）→ 已修（domain 决定 SL 形状档位的合法性；缺 128 等）。
- **3 份 baseline 的 shapes ≠ 当前 workload**（lin-causal / moe-gating / norm-act）→ **未重建**（见 P2-4）。
- **17/29 kernel 缺 holdout/缺 baseline**：`gemm-fp8-l1` + moe 家族 16 份（在飞题）。**不编数**；`sol_is_dummy=true`，榜单显示"未锚定"。
- 15 份 `moe-layer-l1-opt*/task.md` 仍写 `Plugins/ops/...` 与 `op-moe-layer-l1` 旧卡名 → 已修。

---

## 4. 建议的下一批（按我给的顺序）

1. **P0-1 ~ P0-3（接线）**：先把「复测 → 评分」接上、把 `_deltas` 的 invalid/leaked 过滤掉、用 `check_all` 重写 accuracy。
   —— **这是这套 bench 有没有意义的分水岭**。前面 300 行之外的 5 个 P0 都不如这一条。
2. **P0-4 ~ P0-6（隔离/泄漏）**：chmod + 隐藏 + 只扫自撰文件，只对 A 生效。启动前实测门。
3. **P1-1/P1-2（口径）**：per-shape floor + t_sol>t_b 报警。在把分母修对之前，**别对外报 SOL 分数**。
4. **P1-9（统计）**：配对符号检验/效应量/min n=8；不显著就说无证据。
5. 其余按表补。

**不建议做**：现在就去重跑三臂。在 P0-1~P0-6 修好前，任何 Δ 都是"谁写文件写得好"的度量。
**也不建议做**：`collect` 里再加启发式（如 `has_effective_conclusion` 的正则）—— 判据越多越容易被绕过。

---

## 5. 复算

```bash
# 全量
cd /workspace/toolkit-opbench && python3 -m pytest -q -p no:cacheprovider   # 483 passed / 2 skipped
# 这一次的 diff
git show --stat 26ccb6f | tail -5                                           # 71 files, +634 −275
# 关键断言（读代码即可）
sed -n 245,291p harness/collect.py     # 自报 t_ms 入口
sed -n 2819,2861p harness/launch.py   # enforce_accuracy / shape_of
sed -n 59,77p bench/check/leak.py      # 泄漏扫描整 attempt
```
