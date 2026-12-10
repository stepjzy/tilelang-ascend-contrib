"""Probe: one-copy-reuse with the A copy inside a Pipelined(2) loop (mimicking
the real wy_fast fp32_native U-loop structure), second GEMM in a serial loop.

Shapes: A1 (1,64,64) bf16; X (1,128,64) fp32 (two blocks); Y (1,64,64) fp32.
Golden: O1[i] = A1 @ X[block i]; O2 = A1 @ Y.
"""

import sys

import torch
import torch_npu  # noqa: F401
import tilelang
from tilelang import language as T

BS = 64

PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE: True,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_SYNC: True,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: True,
    tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: True,
}


@tilelang.jit(out_idx=[4, 5], pass_configs=PASS_CONFIGS)
def kernel():
    @T.prim_func
    def main(
        A1: T.Tensor((1, BS, BS), "bfloat16"),
        A2: T.Tensor((1, BS, BS), "bfloat16"),
        X: T.Tensor((1, 2 * BS, BS), "float32"),
        Y: T.Tensor((1, BS, BS), "float32"),
        O1: T.Tensor((1, 2 * BS, BS), "bfloat16"),
        O2: T.Tensor((1, BS, BS), "bfloat16"),
    ):
        with T.Kernel(1, threads=1, is_npu=True) as cid:
            a1_bf = T.alloc_shared((BS, BS), "bfloat16")
            src_ub1 = T.alloc_shared((BS, BS), "float32")
            A_l1 = T.alloc_L1((BS, BS), "float32")
            x_l1 = T.alloc_shared((BS, BS), "float32")
            x_ub = T.alloc_shared((BS, BS), "float32")
            y_l1 = T.alloc_shared((BS, BS), "float32")
            f1 = T.alloc_fragment((BS, BS), "float32")
            f2 = T.alloc_fragment((BS, BS), "float32")
            f1_ub = T.alloc_shared((BS, BS), "float32")
            f2_ub = T.alloc_shared((BS, BS), "float32")
            f1_bf = T.alloc_shared((BS, BS), "bfloat16")
            f2_bf = T.alloc_shared((BS, BS), "bfloat16")

            T.copy(A1[0, 0:BS, 0:BS], a1_bf)
            T.copy(a1_bf, src_ub1)
            T.copy(Y[0, 0:BS, 0:BS], y_l1)

            for i in T.Pipelined(2, num_stages=2):
                T.copy(src_ub1, A_l1)
                T.copy(X[0, i * BS : (i + 1) * BS, 0:BS], x_ub)
                T.copy(x_ub, x_l1)
                T.gemm_v0(A_l1, x_l1, f1, init=True)
                T.copy(f1, f1_ub)
                T.copy(f1_ub, f1_bf)
                T.copy(f1_bf, O1[0, i * BS : (i + 1) * BS, 0:BS])

            for i in T.serial(1):
                T.gemm_v0(A_l1, y_l1, f2, init=True)
                T.copy(f2, f2_ub)
                T.copy(f2_ub, f2_bf)
                T.copy(f2_bf, O2[0, 0:BS, 0:BS])

    return main


def check(name, act, gold):
    a = act.detach().cpu().float()
    g = gold.float()
    err = (a - g).abs()
    tol = 2**-10 + 2**-6 * g.abs()
    ratio = (err <= tol).float().mean().item()
    print(name, "ratio=", round(ratio, 6), "max_abs=", err.max().item())
    return ratio == 1.0


torch.manual_seed(103)
A1 = torch.randn(1, BS, BS).to(torch.bfloat16)
A2 = (A1.float() + 2.0).to(torch.bfloat16)
X = torch.randn(1, 2 * BS, BS, dtype=torch.float32)
Y = torch.randn(1, BS, BS, dtype=torch.float32)
g1 = []
for i in range(2):
    g1.append(A1.float() @ X[:, i * BS : (i + 1) * BS, :])
g2 = A1.float() @ Y
O1 = torch.empty((1, 2 * BS, BS), dtype=torch.bfloat16).npu()
O2 = torch.empty((1, BS, BS), dtype=torch.bfloat16).npu()
kern = kernel()
kern(A1.npu(), A2.npu(), X.npu(), Y.npu(), O1, O2)
torch.npu.synchronize()
ok1 = all(check(f"O1[{i}]", O1[:, i * BS : (i + 1) * BS, :], g1[i]) for i in range(2))
ok2 = check("O2", O2, g2)
print("RPATH_PROBE_RESULT=", "PASS" if (ok1 and ok2) else "FAIL")
sys.exit(0 if (ok1 and ok2) else 2)