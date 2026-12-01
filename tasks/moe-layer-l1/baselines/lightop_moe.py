"""完整 MoE 一层：lightop 原生 MoE 实现（bf16 权重, fp32 累加）。

语义与 reference.py 完全一致（E=8, H=1024, I=512, TOPK=2）：
    logits = x @ gate_w.T ; p = softmax(logits) ; w, idx = topk(p, 2)
    y = Σ_k w[:,k] · Expert_{idx[:,k]}(x)

实现链路（全部为 lightop 已安装算子）：
    1. gate: torch (fp32 softmax + topk)，取值不归一化；
    2. dispatch:  lightop.op.moe_align_block_size —— 按 expert 分块排序 + 补齐；
    3. gate/up:   lightop.moe_gemm_w16a16(..., top_k=TOPK)，w13 = cat(w1, w3, dim=1)
                  一次 GEMM 同时算出 gate 与 up（[E, 2I, H]）；
    4. SwiGLU:    lightop.fuse_silu_and_mul —— bf16 原地 silu(gate) * up。
                  不用 moe_swiglu_dynamic_quant：它输出动态量化后的 fp8/int8
                  （供 w8a8 grouped GEMM 使用），与本任务 bf16 输出语义不符；
    5. down:      lightop.moe_gemm_w16a16(..., top_k=1, topk_weights=w.reshape(-1))，
                  GEMM epilogue 里按 top-k 概率加权（权重索引即 sorted slot）；
    6. combine:   lightop.moe_sum —— [M, TOPK, H] 按 top-k 求和回 [M, H]。

注意（踩过的坑）：moe_align_block_size 只写「有效块」的 expert_ids；
补齐块（max_num_tokens_padded 比 num_tokens_post_pad 多出来的那几块）
不会写入。若用 torch.empty 分配，补齐位是野值，GEMM kernel 会按野专家号
去索引 B 权重从而 VM fault。因此这里直接调用底层 op，并把 expert_ids
预填 -1（kernel 对 -1 块直接跳过）、sorted_ids 预填 numel（非法 token 标记）。
"""
import torch

import lightop
from lightop import op as _lightop_op
from lightop import get_moe_cuda_config_w16a16, moe_gemm_w16a16, moe_sum

TOPK = 2

# 权重拼接是加载期一次性布局转换（cat 一份 [E, 2I, H] 约 16 MiB），
# 生产实现不会每步重做；按 (data_ptr, shape) 缓存，权重重建时自动失效。
_W13_CACHE = {}


def _fuse_w13(w1: torch.Tensor, w3: torch.Tensor) -> torch.Tensor:
    key = (
        w1.data_ptr(),
        w3.data_ptr(),
        w1._version,
        w3._version,
        tuple(w1.shape),
        w1.dtype,
    )
    ent = _W13_CACHE.get(key)
    if ent is not None and ent[0] is w1 and ent[1] is w3:
        return ent[2]
    w13 = torch.cat([w1, w3], dim=1).contiguous()  # [E, 2I, H]
    if len(_W13_CACHE) >= 4:
        _W13_CACHE.clear()
    _W13_CACHE[key] = (w1, w3, w13)
    return w13


def _configs(E, M, H, I):
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    dev = props.gcnArchName.split(":")[0]
    num_cus = str(props.multi_processor_count)
    cfg1, cfg2, status = get_moe_cuda_config_w16a16(
        E, M, 2 * I, H, H, I, TOPK, dev, num_cus, "bfloat16"
    )
    cfg1 = dict(cfg1)
    cfg2 = dict(cfg2)
    # 本任务的两个形状（N,K = 1024,1024 / 1024,512）不在 lightop 的调优表里，
    # get_moe_cuda_config_w16a16 返回 status=False 和默认 {"MODE": 500,
    # "BLOCK_SIZE_M": 16}（且缺 DELTA 键）。实测：
    #   MODE=500  + BLOCK_SIZE_M=16  正确，但两段 GEMM 只有 ~20 TF；
    #   MODE=1000 (asm kernel) + BLOCK_SIZE_M=128  正确（与 reference
    #   cos=0.99999），M=2048 约 1.3x、M=4096 约 1.85x 于 MODE=500。
    # MODE 与 align 的 block size 必须配套：1000→128、577→64、568→32，
    # 不匹配会静默读错 expert（输出全错）。有调优表时尊重 lightop 的选择。
    if not status:
        cfg1["MODE"] = cfg2["MODE"] = 1000
        cfg1["BLOCK_SIZE_M"] = cfg2["BLOCK_SIZE_M"] = 128
    cfg1.setdefault("DELTA", 1)
    cfg2.setdefault("DELTA", 1)
    return cfg1, cfg2


def moe_layer_lightop(x, gate_w, w1, w3, w2):
    E, I, H = w1.shape
    M = x.shape[0]
    dev = x.device

    # ---- gate: fp32 softmax + topk，w 为原始概率（不归一化） ----
    logits = x.float() @ gate_w.float().t()          # [M, E]
    p = torch.softmax(logits, dim=-1)
    topk_w, topk_ids = torch.topk(p, TOPK, dim=-1)  # [M, TOPK]
    topk_ids = topk_ids.to(torch.int32).contiguous()
    topk_w = topk_w.to(torch.float32).contiguous()

    cfg1, cfg2 = _configs(E, M, H, I)
    BS = int(cfg1.get("BLOCK_SIZE_M", 16))

    # ---- dispatch: moe_align_block_size（底层 op，预填 -1/numel，见文件头） ----
    num_slots = M * TOPK
    max_pad = num_slots + E * (BS - 1)
    max_pad = (max_pad + BS - 1) // BS * BS
    max_blocks = max_pad // BS
    sorted_ids = torch.full((max_pad,), num_slots, dtype=torch.int32, device=dev)
    expert_ids = torch.full((max_blocks,), -1, dtype=torch.int32, device=dev)
    num_post = torch.zeros((1,), dtype=torch.int32, device=dev)
    _lightop_op.moe_align_block_size(
        topk_ids, E, BS, sorted_ids, expert_ids, num_post, None, None, None, False
    )

    # ---- gate/up GEMM: [M,H] x [E,2I,H] -> [M*TOPK, 2I] ----
    w13 = _fuse_w13(w1, w3)
    out1 = torch.empty((num_slots, 2 * I), dtype=x.dtype, device=dev)
    moe_gemm_w16a16(x, w13, out1, None, sorted_ids, expert_ids, num_post, TOPK, cfg1)

    # ---- SwiGLU (bf16): silu(out1[:, :I]) * out1[:, I:] ----
    inter2 = torch.empty((num_slots, I), dtype=x.dtype, device=dev)
    lightop.fuse_silu_and_mul(out1, inter2)

    # ---- down GEMM: [M*TOPK, I] x [E,H,I] -> [M*TOPK, H]，epilogue 乘 top-k 权重 ----
    out3 = torch.empty((num_slots, H), dtype=x.dtype, device=dev)
    moe_gemm_w16a16(
        inter2, w2, out3, topk_w.reshape(-1), sorted_ids, expert_ids, num_post, 1, cfg2
    )

    # ---- combine: Σ_k w_k * expert_out ----
    y = torch.empty((M, H), dtype=x.dtype, device=dev)
    moe_sum(out3.view(M, TOPK, H), y, None, None, None, 1.0, M)
    return y
