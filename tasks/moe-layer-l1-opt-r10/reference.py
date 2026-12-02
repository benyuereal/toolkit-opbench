"""完整 MoE 一层的参考实现（bf16 权重, fp32 累加）。

语义（题面固定）：
    logits = x @ gate_w.T              # [M, E]
    p      = softmax(logits, -1)       # [M, E]
    w, idx = topk(p, TOPK)             # 原始概率，不归一化
    y      = sum_k w[:,k] * Expert_idx[:,k](x)

    每个专家：h = silu(x @ w1[e].T) * (x @ w3[e].T);  y_e = h @ w2[e].T

E=8, H=1024, I=512, TOPK=2。**这是要被打败的基线**：五段分开、按 token 循环。
"""
import torch
import torch.nn.functional as F

E, H, I, TOPK = 8, 1024, 512, 2


def reference(x, gate_w, w1, w3, w2):
    xf = x.float()
    logits = xf @ gate_w.float().t()
    p = torch.softmax(logits, dim=-1)
    w, idx = torch.topk(p, TOPK, dim=-1)
    y = torch.zeros_like(xf)
    for e in range(E):
        sel = (idx == e)
        rows = sel.any(dim=1)
        if not bool(rows.any()):
            continue
        xe = xf[rows]
        h = F.silu(xe @ w1[e].float().t()) * (xe @ w3[e].float().t())
        oe = h @ w2[e].float().t()
        coef = (w * sel.float()).sum(dim=1)[rows].unsqueeze(1)
        y[rows] += coef * oe
    return y.to(torch.bfloat16)
