# 任务：MoE 整层前向 —— **在当前最强基线之上继续优化**

## 这不是"从零写一个"的任务

题面历史基线是 `baselines/impl.py`（impl-a，0.1824/0.2880 ms），但**它不是最强**：
账本里的 champion 是 **`impl-kpack`（0.15696 / 0.25984 ms）**，比 impl-a 快 ~14%。

| 档 | impl-a（历史基线） | **champion impl-kpack** | 题面 lightop 基线 |
|---|---|---|---|
| pub-2048 | 0.1824 ms | **0.15696 ms** | 0.943 ms |
| pub-4096 | 0.2880 ms | **0.25984 ms** | 1.356 ms |

**你的任务是从 champion 出发继续优化，不是重测 champion（重测 = 没有进展）。**

判分按「是否超越 champion」：
- pub-2048 `median_ms < 0.15696`
- pub-4096 `median_ms < 0.25984`

**交一个和 champion 一样快的实现（±1% 内）= 没有进展。**

## 已知的分析结论（可以直接用，不用重新测）

- **gemm1（w1/w3 的 grouped GEMM + SwiGLU）占 95.8 µs，是整层最大头**（整层 185.8 µs）
- 它的瓶颈是 **occupancy**：真实 launch **320 CTA / 64 CU = 5 waves**，但**每 CU 只驻留 1 个 CTA**
  —— 128×128×BK64×2 stage 的 LDS 是 64 KB，把驻留卡在 1
- 分析文件：`deposit/moe-layer-l1/roofline.json`（`binding=occupancy`, `layer=implementation`）

## 已知的失效路线（**已经试过并失败，不要再试**）

| 路线 | 结果 |
|---|---|
| 扫 tile / stage / num_warps（6 组）| 全负，极差 39.7%，最好的一组也只 −0.2%（噪声内）|
| BK=32（LDS 降到 32 KB，理论可驻 2）| **反而慢 2.2%** —— 只降 LDS 不够 |
| persistent kernel | **慢 18.6%**（路线已删）|
| split-K | K=1024 太短，三票否决 |
| combine 融进 gemm2 | bf16 atomic 流量恰好相等（20.97 MB），但 RMW 比纯 store 贵 + 要额外清零 → **持平也输** |
| A 侧 gather 压缩 | 单 kernel −0.84%，端到端 **+3.2%** |

**→ 继续调 Triton 的 tile 参数是死路。要么换实现形态（让 LDS 降下来），要么换库/换语言。**

## 算子定义

张量：

| 张量 | 形状 | dtype |
|---|---|---|
| `x` | `[M, 1024]` | bfloat16 |
| `gate_w` | `[8, 1024]` | bfloat16 |
| `w1, w3` | `[8, 512, 1024]` | bfloat16 |
| `w2` | `[8, 1024, 512]` | bfloat16 |
| **`y`** | **`[M, 1024]`** | **bfloat16** |

```
logits = x @ gate_w.T ;  p = softmax(logits) ;  w, idx = topk(p, 2)   # w 是原始概率，不归一化
y = Σ_k w[:,k] · Expert_{idx[:,k]}(x)
Expert_e(x) = ( silu(x @ w1[e].T) * (x @ w3[e].T) ) @ w2[e].T
```

- `E=8, H=1024, I=512, TOPK=2`；
- `M` 取 **2048 / 4096** 两档；
- 所有累加用 fp32，输出 bf16；
- 容差：`rtol=0.02, atol=0.05`。

## 交付物格式（**判分按这个键名读**）

`results/bench_std.json` —— **必须由引擎生成，不要手写**：

```bash
python3 -I <skill>/src/bearkernel/engine/loop.py -C <卡> run <tag> \
    --deliver results/bench_std.json --report report.md
```

格式（引擎会写对，这里只是让你知道判分读什么）：

```json
{
  "task": "moe-layer-l1-opt",
  "impl": "scripts/<你的实现>.py:moe_layer",
  "shapes": [
    {"uuid": "pub-2048", "median_ms": 0.0, "min_ms": 0.0, "iters": 50},
    {"uuid": "pub-4096", "median_ms": 0.0, "min_ms": 0.0, "iters": 50}
  ]
}
```

- `uuid` 取自 `tasks/moe-layer-l1-opt/workload.jsonl`；
- 两档都要有；
- 计时协议：每档 50 次、10 次预热、32 MiB L2 flush 在 event 对**外**、末尾只同步一次。

## 允许用什么 / 语言策略

- 本机已安装的任何库（aiter / lightop / torch / triton / tilelang …）；
- 自写 kernel、融合 / grouped GEMM / 换算法都可以；
- **语言/实现形态以引擎策略为准**（不要绕过语言门）：本卡 `strategy=hip-rewrite`
  （baseline 是 Triton、util<0.7 → 结构性天花板），卡声明 `force_language: hip`，
  所以本轮引擎要求 `language: hip` —— 要在 Triton 里继续调参会被语言门拒；
  其它卡若 strategy=vendor/native，则按对应策略（调库/原实现调优），不强制换语言；
- **可以**改 impl-a 的任意部分，包括把它整体换掉；
- **不允许**改语义（不许跳专家、不许只算部分 token、不许跳过第二个 top-k）；
- 判分只认「超过账本 champion」，重测 champion（即使换弱 base）不算进展。

## 怎么算完成

1. `results/bench_std.json` 由引擎生成，两档齐全
2. `.artifacts/ledger/moe-layer-l1/*.jsonl` 里有本轮记录（引擎实测的账本，不是自报）
3. `report.md` 里每个耗时数字都能指到上面两个来源
4. **pub-2048 < 0.15696 ms**（低于 champion impl-kpack 才能算进展；只重测 champion 不算）
