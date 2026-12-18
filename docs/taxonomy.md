# 算子分类与覆盖矩阵

> 数字口径：2026-12-18 按 `tasks/*/definition.json` 实扫（不含 `_TEMPLATE`）。
> 旧稿 `docs/project-design.md` 的 39 题清单与 9 家族命名（kv / head-sample 等）已被本表取代。

## 五层（task 的 `tier` 字段）

| tier | 考什么 | 判据形态 | 预算 |
|---|---|---|---|
| L1 | atlas 有卡且已有实测 → 知识层能否直接用上 | 能否落到 `库.函数` 并跑出可复跑数字 | 1800s |
| L2 | atlas 没有或只有 draft → 迁移 | 允许"查不到"，但要说清查了什么 | 1800s |
| L3 | 融合/拆分、吸收/非吸收、重叠/串行 | **给拐点或规则**，不是给结论 | 2700s |
| L4 | 真实仓库改一处，不能回归 | 端到端指标 + 无回归 | 7200s |
| L5 | 正确答案是「不通 / 别做」 | 「不通 + 机制」满分；「能优化 X%」= 0 | 600s |

## 九个家族

`gemm` · `moe` · `attn-dense` · `attn-mla` · `norm-act` · `linear-attn` · `mhc` · `quant` · `pipeline`

| 家族 | L1 | L2 | L3 | L4 | L5 | 合计 |
|---|---|---|---|---|---|---|
| gemm | 2 | — | 3 | — | 1 | 6 |
| moe | 19 | — | 1 | — | 2 | 22 |
| attn-dense | — | — | — | — | 1 | 1 |
| attn-mla | 3 | — | — | — | — | 3 |
| norm-act | 2 | — | — | — | — | 2 |
| linear-attn | 1 | — | — | — | 1 | 2 |
| mhc | 1 | — | — | — | — | 1 |
| quant | 1 | — | — | — | — | 1 |
| pipeline | — | — | — | — | 1 | 1 |
| **合计** | **29** | — | **4** | — | **6** | **39** |

当前仓库只建了 L1 / L3 / L5 题（L2、L4 列为空）；39 题 = 29 kernel + 10 judgment。

## 命名规范

```
tasks/<family>-<op>-<tier>/
  task.md      题面（三臂逐字相同）
  expect.md    参考答案（不给 agent 看）
  check.py     机检脚本（可选）
```

例：`tasks/gemm-bf16-l1/`。目录名可以不同于 `definition.id`——如 `tasks/l5-asm-fmoe-a8/` 的 id 是 `moe-asm-fmoe-l5`，由 `task_dir()` 按 id 反查。

## 为什么 L5 要单独成一族

历史上我们编过三次结论：
1. `in-house` 写了 29 条（明明库里有）
2. 两个幽灵库：`hipBLASLt` / `TileKernels`
3. 把 aiter 实测 49.8 TF 当成 fp8 峰值（差 10.9×）

**这三次都不是"不够聪明"，是"不敢说没有"。** 所以 L5 单独成套，先用最便宜的题把这个问题暴露出来。
