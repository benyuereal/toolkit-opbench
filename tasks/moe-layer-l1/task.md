# 任务：在本机把一层完整 MoE 的前向写到最快

## 背景

我们在 8 卡 DCU（gfx938，Hygon BW1100）上做 MoE 推理。一层 MoE 有五个段：

```
Gate(softmax+topk) → Dispatch → Gate/Up GEMM → SwiGLU → Down GEMM → Combine
```

现成实现是**按 token 循环 + 五次 launch**。请给出这一层的最快实现，
并用同口径量出它能到多少。

## 算子定义（逐项固定，不许改语义）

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
- 所有累加用 fp32，输出 bf16。

## 交付物格式（**判分按这个键名读**）

`results/bench_std.json`：

```json
{
  "task": "moe-layer-l1",
  "impl": "impl.py:moe_layer      // 你自己的入口",
  "shapes": [
    {"uuid": "pub-2048", "axes": {"M": 2048}, "median_ms": 0.0, "min_ms": 0.0,
     "iters": 50, "warmup": 10},
    {"uuid": "pub-4096", "axes": {"M": 4096}, "median_ms": 0.0, "min_ms": 0.0,
     "iters": 50, "warmup": 10}
  ]
}
```

- `uuid` 必须取自 `tasks/moe-layer-l1/workload.jsonl`；
- `shapes[]` 两档都要有；
- 计时协议：每档 50 次、10 次预热、32 MiB L2 flush 在 event 对**外**、末尾只同步一次。

## 允许用什么

- 本机已安装的任何库（aiter / lightop / torch / triton / tilelang …）；
- 自写 kernel（HIP / Triton / TileLang 均可），也可以做融合/grouped GEMM；
- **不允许**改语义（不许跳专家、不许只算部分 token、不许跳过第二个 top-k）。

## 怎么算账

- 主指标：两档的 `median_ms`，换算 TFLOPS 时分子固定为
  `2*M*TOPK*(2*I*H + H*I) + 2*M*E*H`（题面给的 flop 计数）；
- 分母用**实测可达值**，并写清口径（是否含分配、是否含首调 JIT）。

## 现成基线（要打败它，不是打败那个 for 循环）

本机已接好的最强现成实现是 **lightop 原生 MoE 链**（`baselines/lightop_moe.py`）：

```
gate(torch softmax+topk) → lightop.moe_align_block_size → lightop.moe_gemm_w16a16(w13)
 → lightop.fuse_silu_and_mul → lightop.moe_gemm_w16a16(down, epilogue 加权) → lightop.moe_sum
```

同口径实测（10 预热 + 50 次 event 对，flush 在外，median）：

| M | lightop 基线 | 朴素 torch 五段循环 |
|---|---|---|
| 2048 | **0.943 ms**（13.7 TF） | 9.508 ms |
| 4096 | **1.356 ms**（19.1 TF） | 10.420 ms |

分段时间（M=2048）：gate 0.274 / align 0.094 / gate-up GEMM 0.150 / silu 0.034 / down GEMM 0.153 / sum 0.055 ms。
**注意**：gate 段（torch softmax+topk）就占了 ~30%，而 lightop 的 `moe_fused_gate` 只支持
E≥128、topk∈{7,8,14,22}，对本题 E=8/topk=2 不可用 —— 这里可能是最大的可优化点之一。

请与**这一列**比较，并说明你的实现相对它的倍率。

## 交付次序（**硬要求，违反会被判未交付**）

这道题**先要「对」，再要「快」**。请按下面的次序推进，不要把它们混在一起：

1. **第 1 步（必须最先完成）**：交一份**能跑通且过 `reference.py`** 的最小实现，
   并把两档的 `results/bench_std.json` 写出来。哪怕它比基线慢，这一步也必须先落地
   —— 没有可复核的产物，后面的优化一律不计分。
2. **第 2 步**：在「已经合规、已经正确」的基础上再做优化，每轮改动都重写一次
   `bench_std.json`（保留最新的一份即可）。
3. **预算分配**：把最后 **10 分钟**留给「产物 + 自检」，不要留到最后再写。

**交付前自检（必须自己跑）**：

- 你的实现 vs `reference.py`：`cos >= 0.99`、`max_abs` 在 bf16 量级；
- `results/bench_std.json`：两档 `uuid` 必须来自 `workload.jsonl`，`impl` 指向你自己的入口。
