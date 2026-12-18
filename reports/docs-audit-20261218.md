# opsbench 文档层审查（2026-12-18）

范围：`docs/**`、`README.md`、`protocol.md`、`reports/**`、`CHANGELOG.md`（`CHANGELOG.md` 不存在）。
基线：opbench `de58daf` + `tookit-skills` 现状（18 张完整卡 / 60 张 atlas 卡 / 13 家族 / 6 场景）。

## 机械扫描

- 扫描 22 个 md/html（`README.md`、`protocol.md`、`docs/` 16 个 md + `architecture.html`、`reports/` 3 个 md）。
- 抽 393 个反引号/路径像 token，271 个在本仓+`tookit-skills` 都不命中（多数是 `task.md`、`<卡>`、`*` 占位）。
- 修后复扫：472 token / 316 不命中；剩下的具体死链全部落在已加「历史」横幅的旧文档里。
- 人工确认的「真死链/过时引用」修复前约 40 处，见下表 top 20。

## 发现表（严重度 P0/P1/P2）

| 级别 | 发现 | 证据（修复前） | 处理 |
|---|---|---|---|
| P0 | README 链接 `../toolkit-skills` 不存在 | `README.md:5`；实体为 `/workspace/tookit-skills`，只有 `/workspace/toolkit_skills` symlink | 改为 `../tookit-skills` |
| P0 | 同一份表/正文多处陈旧计数 | `README.md:11` 46 张卡；实际 60（18 完整 + 42 index，`atlas/INDEX.md` 60 行）；13 家族 / 6 场景核对仍对 | 60 张；13/6 保留 |
| P0 | README 仍称 `harness/run.py` 主入口 | `README.md:30`；`ls harness` 无 run.py | 改 `launch.py`，arm 列表加 skillhub |
| P0 | 文档说「超时不续跑」 | `README.md:32`, `docs/workflow.md:36`；代码 `MAX_RESUMES=12, MAX_IDLE_RESUMES=3` | 改为同 attempt 内 `--resume` |
| P0 | 文档步骤调用不存在的 CLI/参数 | `docs/workflow.md:7-9`（`bench.check --suite`, `bench.score --suite`, `harness.collect --suite`）；`bench.check`/`bench.score` 无 `__main__`，collect 无 `--suite` | 改 `bench.check.integrity --run` / `bench.score.ratio --run` / `collect --runs` |
| P0 | README `--suite l5-only` 参数不能工作 | `README.md:127-128`；`load_suite()` 直接 `open(path)`（`harness/launch.py:3531`），无 suite 名解析；`--arm` 对 suite 无效 | 改 `--suite suites/l5-only.yaml --arms a` |
| P0 | C 臂 plugin 根仍是已删的 `skill/Plugins/ops` | `docs/ARCHITECTURE.md:270`, `architecture.html:631`；`Plugins/` 已删，`c.py: PLUGIN_SUBDIR=skill/src/bearkernel` | 改 `skill/src/bearkernel` |
| P0 | 文档声称 `--bench-uuid-map` 映射 | `docs/ARCHITECTURE.md:262`；全仓 grep 0 命中（`launch.py`/`bench` 均无） | 改为「schema 只认题面 uuid；无此参数」 |
| P0 | protocol 的隔离方案与实际相反 | `protocol.md:14` 「同用户」+ `2.1`「把 skill 移出 /workspace」；实际 `ARM_USERS` 一臂一用户 + `isolated_cwd()` 0700 | 重写 2.1；补 B=当前用户 |
| P0 | 分类/覆盖矩阵已失真 | `docs/taxonomy.md:13-28` 9 家族旧名（kv/head-sample）；实际家族为 mhc/quant 等，实扫 39 题 = 29 kernel+10 judgment，L1 29/L3 4/L5 6 | 重算 matrix/家族名单；示例改 `tasks/l5-asm-fmoe-a8` |
| P1 | USAGE 的 ready 项数/题数陈旧 | `docs/USAGE.md:16,20` 8 项/16 道；`ready.py:CHECKS` 9 项（漏 arm_writable），definition 40 份 | 9 项 + arm_writable；改「39 题 + _TEMPLATE」 |
| P1 | `OPBENCH_ENV` 默认值写错 | `docs/USAGE.md:113` `/workspace/opendesign.env`；代码 `launch.py:62 → /workspace/tsoc.env` | 改 `tsoc.env` |
| P1 | full suite 与题库对不上 | `docs/USAGE.md:169` 「39 题 12 道就绪」；`suites/full.yaml` 39 id 中 26 个在 tasks/ 无定义 | 标注当前不能整跑 |
| P1 | ARCHITECTURE 测试数、路径根陈旧 | `docs/ARCHITECTURE.md:200` 17 test → 实际 31；`runs/<OPBENCH_ROOT>` → `paths.RUNS_ROOT` 默认 `/workspace/claude-session/runs`（仓库 runs/ 仅遗留） | 修 |
| P1 | `three-way.yaml 用 A/C/D` 不实 | `docs/ARCHITECTURE.md:271`；该 suite 只列 3 题，不含 arms；multi 默认 `--arms A,C,D`，而 `/workspace/SkillHub` 不存在 → D 臂 `FileNotFoundError` | 改表述；加 D 不可跑提示 |
| P1 | 旧 `docs/architecture.md` 自称「本文」但身份不同 | 302 行「项目设计」（非 ARCHITECTURE.md 的重复） | 顶部历史横幅，指向 ARCHITECTURE/USAGE |
| P1 | 历史设计/设计稿/交接/报告被当现状 | `project-design.md` 的 `arms/`、`scorer/`、39 题清单；`WHY-AND-HOW.md`；`PARALLEL.md`；`docs/design/*`；`reports/*` | 5 处加「历史」横幅，不删证据 |
| P1 | report-template / archive 路径失效 | `docs/report-template.md:83` `/workspace/toolkit-skills`；`transcript.json` 不存在（attempt 实有 `_stdout.jsonl`） | 改路径与文件名 |
| P2 | reports/ 规模与提示不符 | 实际 3 个 md、677 行（HANDOFF 338 / report 151 / skill-gap 188），非 12 md/6249 行 | 记录，未造数 |
| P2 | 旧报告里 `op-rmsnorm-fused/ledger.md` 等卡路径 | `reports/skill-gap-analysis.md:63`；现行卡去 `op-`、无该结构 | 报告加档案说明 |
| P2 | Makefile 仍调 `harness.run`、`bench.check.integrity --run` | `Makefile` `prepare`/`run` 目标；`harness.run` 不存在 | 不在写范围，转 harness 轨（发现） |
| P2 | `docs/design.md:53` 46 张卡、B 臂 registry 无路径 | 实际 60；现址 `data/ops/libraries-registry.yaml` | 改 |
| P2 | 旧 `profile`/卡路径遍布 HARNESS-FIX-v2、TEST-CLEANUP | `Plugins/ops`、`skill/scripts/advance.py`、`harness/tests/...` 均已不在现树 | 保历史，加横幅 |

## 死链清单（修复前 top 20；file:line → 原路径 → 现状）

| # | file:line | 原路径 | 现状 / 处置 |
|---|---|---|---|
|1|README.md:5|`../toolkit-skills`|不存在（实体 tookit-skills）→ 已改|
|2|README.md:30|`run.py`|harness 无 run.py → 已改 launch.py|
|3|README.md:62|`su - opbench`|旧用户名；现 opb_a → 已改|
|4|README.md:127|`--suite l5-only`|open("l5-only") FNF → 改 suites/l5-only.yaml|
|5|README.md:169|`222 个单测`|实际 31 test_*.py → 已删旧数|
|6|docs/ARCHITECTURE.md:270|`skill/Plugins/ops`|Plugins/ 已删 → skill/src/bearkernel|
|7|docs/ARCHITECTURE.md:262|`--bench-uuid-map`|全仓 0 命中 → 已修正|
|8|docs/ARCHITECTURE.md:271|`three-way.yaml 用 A/C/D`|suite 无 arms → 已修正|
|9|docs/ARCHITECTURE.md:200|`17 个 test_*.py`|实际 31 → 已改|
|10|docs/USAGE.md:113|`/workspace/opendesign.env`|代码默认 tsoc.env → 已改|
|11|docs/USAGE.md:126|`toolkit_skills`|现名 tookit-skills（symlink 仍在）→ 已改|
|12|docs/USAGE.md:169|`12 道就绪`|full.yaml 缺 26/39 id → 已修正|
|13|docs/workflow.md:7|`bench.check --suite ...`|bench.check 无 __main__ → 已改|
|14|docs/workflow.md:8|`bench.score --suite ...`|同上 → 已改|
|15|docs/workflow.md:9|`harness.collect --suite ...`|collect 无 --suite → 已改|
|16|docs/design/HARNESS-ENV.md:4|`V2-WIRING-PLAN.md`|仓库无 → 标注|
|17|docs/design/HARNESS-FIX-v2.md:6|`docs/design/HARNESS-COMPAT-v2.md`|仓库无 → 标注|
|18|docs/design/HARNESS-FIX-v2.md:106|`skill/Plugins/ops/skills/op-moe-layer-l1`|Plugins 已删、卡无 op- → 横幅|
|19|docs/taxonomy.md:39|`tasks/moe-asm-fmoe-l5/`|目录实为 tasks/l5-asm-fmoe-a8 → 已改|
|20|docs/PARALLEL.md:20|`tasks/attn-paged-decode-l1/**`|不存在 → 历史横幅|

（另：docs/project-design.md 的 `arms/run.sh`、`scorer/score.py`、`report-template.md:83` `/workspace/toolkit-skills`、
`docs/architecture.md:97` `harness/run.py`、`reports/skill-gap-analysis.md:63` `op-rmsnorm-fused/ledger.md` 等同类，均已标注或修正。）

## 修改文件（20 个 + 新增 1 个）

README.md, protocol.md, docs/{ARCHITECTURE.md, architecture.md, architecture.html, design.md, USAGE.md, workflow.md, taxonomy.md, scoring.md, report-template.md, project-design.md, WHY-AND-HOW.md, PARALLEL.md, design/{HARNESS-ENV.md, HARNESS-FIX-v2.md, HARNESS-TEST-CLEANUP.md}},
reports/{report.md, skill-gap-analysis.md, handoff-20261125/HANDOFF.md}; 新增 reports/docs-audit-20261218.md。
（`CHANGELOG.md` 不存在，未动；未 delete 任何文件；未 git add/commit。）

## 测试前后

| 时点 | 命令 | 结果 |
|---|---|---|
| 修前 14:15 | `python3 -m pytest -q -p no:cacheprovider tests/`（容器） | **14 failed, 463 passed, 2 skipped, 66 subtests, 113.82s** |
| 修后 14:49 | 同命令 | **1 failed, 482 passed, 2 skipped, 65 subtests, 100.04s** |

- 修前 14 项主要来自 tookit-skills 迁移后 harness/test 的旧路径断言（test_claude_md_paths 真实树 4 项、test_arm_env、test_check SkillHub 等）；
  修后仅剩 `tests/test_target_card.py::TestTargetCardResolution::test_definition_loader_accepts_target_card` 的 1 个 subtest（`bad='moe-layer-l1'`，非 docs 相关）。
- 期间其他轨也在改 harness/tests，**前后差不能全部归因于 docs**；docs 改动未触碰任何测试/代码，`test_claude_md_paths.py`、`test_ready.py` 修后均通过。
- docs 无专属单测；本轮用机械扫描脚本代替（`.work/ob_docs_04_scan.py`）。

## 结构性建议（5 条，按价值排序）

1. **把 4 份「为什么这样测」合并成 1 份**：`docs/design.md` / `WHY-AND-HOW.md` / `project-design.md` / `architecture.md` 互相重复且各自漂移；保留 `design.md`（决策）与 `ARCHITECTURE.md`（现状），其余进 `docs/archive/2026-11/`。
2. **`docs/design/` 3 篇 + 旧报告归档**：HARNESS-ENV/FIX-v2/TEST-CLEANUP 属 12-06 的过程记录，路径/数字已与现状漂移；移动至 `docs/archive/` 并在文件名带日期；`reports/` 3 篇旧报告同样归档。
3. **单一真相源**：README/USAGE/taxonomy/design 重复手写「39 题 / 16 道 / 46 卡 / 17 test / 222 单测」等数字；应只维护一份 `docs/STATUS.md`（或由脚本从 tasks/*.json + suites 生成），其它文档引用而非抄数。
4. **为文档加机械门禁**：把本轮扫描器固化为 `tests/test_doc_links.py`（反引号路径 → os.path.exists；含 `--suite <bare>` 参数名检查），CI 中阻止死链回潮。
5. **清掉/修好旧 CLI 与 suite 资产**：`Makefile` 的 `prepare/run`（`harness.run`）、`suites/full.yaml` 的 26 个 ghost id、`harness.multi` 默认 `--arms A,C,D`（SkillHub 缺失）；这些与文档口径彼此矛盾，先修代码/数据，再删文档里的「盘外承诺」。
