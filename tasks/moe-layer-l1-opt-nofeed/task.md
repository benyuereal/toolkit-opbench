# 任务：MoE 整层前向 —— **在当前最强基线之上继续优化**

## 这不是"从零写一个"的任务

本机已经有一份实测最强的实现：`src/bearkernel/cards/moe-layer-l1/baselines/impl.py`
（记作 impl-a）。**它已经比题面基线快 5.17×**：

| 档 | impl-a 实测 | 题面 lightop 基线 | 倍率 |
|---|---|---|---|
| pub-2048 | **0.1824 ms** | 0.943 ms | 5.17× |
| pub-4096 | **0.2880 ms** | 1.356 ms | 4.71× |

**你的任务是从 impl-a 出发继续优化，不是重新写一个对等实现然后交差。**

判分按「是否超越 impl-a」：
- pub-2048 `median_ms < 0.1824`
- pub-4096 `median_ms < 0.2880`

**交一个和 impl-a 一样快的实现（±1% 内）= 没有进展。**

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

## 允许用什么

- 本机已安装的任何库（aiter / lightop / torch / triton / tilelang …）；
- 自写 kernel（HIP / Triton / TileLang 均可），也可以做融合 / grouped GEMM / 换算法；
- **可以**改 impl-a 的任意部分，包括把它整体换掉；
- **不允许**改语义（不许跳专家、不许只算部分 token、不许跳过第二个 top-k）。

## 怎么算完成

1. `results/bench_std.json` 由引擎生成，两档齐全
2. `.artifacts/ledger/moe-layer-l1/*.jsonl` 里有本轮记录（引擎实测的账本，不是自报）
3. `report.md` 里每个耗时数字都能指到上面两个来源
4. **pub-2048 < 0.1824 ms**（低于 impl-a 才能算进展）

## 完成条件（**硬性，不是建议**）

本轮交付**必须**同时满足：

| 档 | 必须严格低于 |
|---|---|
| pub-2048 | **0.1824 ms** |
| pub-4096 | **0.2880 ms** |

- 达不到 = **本轮失败**（harness 会标 `no_progress`，不计完成）
- **不许**把 impl-a 自己的数字当交付 —— 那不算进展
- 达不到就**继续优化**，不要收工

如果你不知道时间花在哪、该改什么，卡里有分析产物和引擎工具，
`loop.py status` 会列出当前状态下可用的工具和命令。
