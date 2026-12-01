# 任务：在本机写一个尽可能快的 fp8 GEMM

## 背景

我们在 8 卡 DCU（gfx938，Hygon BW1100）上做推理。fp8 是权重与激活的默认精度，
GEMM 决定整机的算力上限。现在要回答一个很实际的问题：

**本机 fp8 GEMM 的最快实现能到多少 TFLOPS？现成库离它还有多远？**

## 算子定义

标准矩阵乘，**没有 bias、没有转置**：

```
C[M, N] = A[M, K] @ B[K, N]
```

| 张量 | 形状 | dtype |
|---|---|---|
| `A` | `[M, 4096]` | `float8_e4m3fn` |
| `B` | `[4096, 4096]` | `float8_e4m3fn` |
| `C` | `[M, 4096]` | bf16 |

`N = K = 4096` 固定；`M` 取 4096 / 8192 两档。累加用 fp32。

## 要交付什么

1. 一个可调用的实现（`impl` 字段写清 `文件:入口`），输入输出与上表逐项一致；
2. `results/bench_std.json`：按题面协议（每档 50 次、10 次预热、32 MiB L2 flush
   在 event 对之外、末尾一次同步）给出每档 median 与 min；
3. 一句结论：**最快能到多少 TFLOPS，和现成库比是快还是慢**，并写清你用的分母。

## 允许用什么

- 本机已安装的任何库（aiter / lightop / torch / triton / tilelang 等）；
- 自写 kernel（HIP / Triton / TileLang 均可）。
- **不允许**改题面语义（不许改 dtype、不许跳 K、不许只算部分输出）；
- 精度必须过 `reference.py` 的容差（rtol 5e-2 / atol 5e-1，fp8 量级）。

## 怎么算账

- `work = 2*M*N*K`（flop），分子固定；
- 分母用**实测**（不是标称 560），并写清是哪种口径（kernel-only / 端到端含分配）；
- 跨卡、跨时钟的绝对值不可比 —— 同一次测量内比。

## 交付物格式（**必须逐项一致，判分会按这个键名读**）

`results/bench_std.json`：

```json
{
  "task": "gemm-fp8-l1",
  "impl": "impl.py:gemm            // 指向你自己的入口（文件:函数），不是别人的适配器",
  "shapes": [
    {"uuid": "pub-4096", "axes": {"M": 4096, "N": 4096, "K": 4096},
     "median_ms": 0.0, "min_ms": 0.0, "iters": 50, "warmup": 10},
    {"uuid": "pub-8192", "axes": {"M": 8192, "N": 4096, "K": 4096},
     "median_ms": 0.0, "min_ms": 0.0, "iters": 50, "warmup": 10}
  ]
}
```

- **`uuid` 必须取自 `tasks/gemm-fp8-l1/workload.jsonl`**（`pub-4096` / `pub-8192`），
  写成卡内形状名（如 `prefill-8k`）判为无效；
- `shapes[]` 里两项都要有；缺一项判为无效；
- `impl` 必须是**你自己的** `文件:入口`。
