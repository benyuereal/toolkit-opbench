"""fp8 GEMM 的参考实现（fp32 累加，输出 bf16）。

刻意不做量化/反量化的花活：输入已经是 e4m3，参考就是把它当实数做一次
稠密乘加。任何带 scale 的实现都必须在自己的入口里把 scale 乘进去再比。
"""
import torch


def reference(A, B):
    """A[M,K] fp8_e4m3, B[K,N] fp8_e4m3 -> C[M,N] bf16"""
    return (A.float() @ B.float()).to(torch.bfloat16)
