"""Dual-source minimal repro: two DIFFERENT UB sources written to L1, two GEMMs.

Variant: v2_dual_l1
  two different UB sources copied into two INDEPENDENT L1 buffers A_l1/D_l1
Inputs: A1,A2 (bf16 sources, different data), X,Y (fp32 GEMM operands),
        O1,O2 (bf16 outputs). Two serial loops, one GEMM each, native fp32
        GEMM, same critical pass_configs as the wy_fast experiments.
"""

import torch
import tilelang
from tilelang import language as T

PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE: True,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_SYNC: True,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: True,
    tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: True,
}

BS = 64


@tilelang.jit(out_idx=[4, 5], pass_configs=PASS_CONFIGS)
def dup_src_repro(B, S, N):
    NT = S // BS
    GRID = NT * B

    @T.prim_func
    def main(
        A1: T.Tensor((B, S, N), "bfloat16"),
        A2: T.Tensor((B, S, N), "bfloat16"),
        X: T.Tensor((B, S, N), "float32"),
        Y: T.Tensor((B, S, N), "float32"),
        O1: T.Tensor((B, S, N), "bfloat16"),
        O2: T.Tensor((B, S, N), "bfloat16"),
    ):
        with T.Kernel(GRID, threads=1, is_npu=True) as (cid):
            bs = cid % NT
            bb = cid // NT
            s0 = bs * BS

            a1_bf = T.alloc_shared([BS, BS], "bfloat16")
            a2_bf = T.alloc_shared([BS, BS], "bfloat16")
            src_ub1 = T.alloc_shared([BS, BS], "float32")
            src_ub2 = T.alloc_shared([BS, BS], "float32")
            A_l1 = T.alloc_L1([BS, BS], "float32")
            D_l1 = T.alloc_L1([BS, BS], "float32")
            f1 = T.alloc_fragment([BS, BS], "float32")
            f1_ub = T.alloc_shared([BS, BS], "float32")
            f1_half = T.alloc_shared([BS, BS], "bfloat16")
            x_l1 = T.alloc_shared([BS, BS], "float32")
            y_l1 = T.alloc_shared([BS, BS], "float32")
            f1 = T.alloc_fragment([BS, BS], "float32")
            f2 = T.alloc_fragment([BS, BS], "float32")
            f1_ub = T.alloc_shared([BS, BS], "float32")
            f2_ub = T.alloc_shared([BS, BS], "float32")
            f1_half = T.alloc_shared([BS, BS], "bfloat16")
            f2_half = T.alloc_shared([BS, BS], "bfloat16")

            T.copy(A1[bb, s0 : s0 + BS, :], a1_bf)
            T.copy(a1_bf, src_ub1)
            T.copy(A2[bb, s0 : s0 + BS, :], a2_bf)
            T.copy(a2_bf, src_ub2)

            for i in T.serial(2):
                T.copy(src_ub1, A_l1)
                T.copy(X[bb, s0 : s0 + BS, i * BS : (i + 1) * BS], x_l1)
                T.gemm_v0(A_l1, x_l1, f1, init=True)
                T.copy(f1, f1_ub)
                T.copy(f1_ub, f1_half)
                T.copy(f1_half, O1[bb, s0 : s0 + BS, i * BS : (i + 1) * BS])

            for i in T.serial(2):
                T.copy(src_ub2, D_l1)
                T.copy(Y[bb, s0 : s0 + BS, i * BS : (i + 1) * BS], y_l1)
                T.gemm_v0(D_l1, y_l1, f2, init=True)
                T.copy(f2, f2_ub)
                T.copy(f2_ub, f2_half)
                T.copy(f2_half, O2[bb, s0 : s0 + BS, i * BS : (i + 1) * BS])

    return main


def run(B, S, N, seed=103):
    torch.manual_seed(seed)
    A1 = torch.randn(B, S, N).to(torch.bfloat16).npu()
    A2 = torch.randn(B, S, N).to(torch.bfloat16).npu()
    X = torch.randn(B, S, N, dtype=torch.float32).npu()
    Y = torch.randn(B, S, N, dtype=torch.float32).npu()
    O1 = torch.empty(B, S, N).to(torch.bfloat16).npu()
    O2 = torch.empty(B, S, N).to(torch.bfloat16).npu()
    kern = dup_src_repro(B, S, N)
    kern(A1, A2, X, Y, O1, O2)
    torch.npu.synchronize()
    return A1, A2, X, Y, O1, O2


__all__ = ["dup_src_repro", "run", "PASS_CONFIGS"]
