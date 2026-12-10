"""i4: i2 (serial(2) full loop) + a real V-side tile op chain in the loop
(src_ub1 *= broadcast(ones)). Tests whether a kernel without a real V-side
tile computation is the trigger for the base-GEMM failure.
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


@tilelang.jit(out_idx=[3], pass_configs=PASS_CONFIGS)
def k():
    @T.prim_func
    def main(
        A1: T.Tensor((2, BS, BS), "bfloat16"),
        X: T.Tensor((2, BS, BS), "float32"),
        Ones: T.Tensor((BS,), "float32"),
        O1: T.Tensor((2, BS, BS), "bfloat16"),
    ):
        with T.Kernel(1, threads=1, is_npu=True) as cid:
            ones_ub = T.alloc_shared((BS,), "float32")
            ones2d = T.alloc_shared((BS, BS), "float32")
            a1_bf = T.alloc_shared((BS, BS), "bfloat16")
            src_ub1 = T.alloc_shared((BS, BS), "float32")
            A_l1 = T.alloc_L1((BS, BS), "float32")
            x_l1 = T.alloc_shared((BS, BS), "float32")
            f1 = T.alloc_fragment((BS, BS), "float32")
            f1_ub = T.alloc_shared((BS, BS), "float32")
            f1_bf = T.alloc_shared((BS, BS), "bfloat16")

            T.copy(Ones[0:BS], ones_ub)
            T.tile.broadcast(ones2d, ones_ub, axis=0)

            for i in T.serial(2):
                T.copy(A1[i, 0:BS, 0:BS], a1_bf)
                T.copy(a1_bf, src_ub1)
                T.tile.mul(src_ub1, src_ub1, ones2d)
                T.copy(X[i, 0:BS, 0:BS], x_l1)
                T.copy(src_ub1, A_l1)
                T.gemm_v0(A_l1, x_l1, f1, init=True)
                T.copy(f1, f1_ub)
                T.copy(f1_ub, f1_bf)
                T.copy(f1_bf, O1[i, 0:BS, 0:BS])

    return main


torch.manual_seed(103)
A1 = torch.randn(2, BS, BS).to(torch.bfloat16)
X = torch.zeros(2, BS, BS, dtype=torch.float32)
for i in range(BS):
    X[:, i, i] = 1.0
Ones = torch.ones(BS, dtype=torch.float32)
g1 = A1.float()
O1 = torch.empty((2, BS, BS), dtype=torch.bfloat16).npu()
kern = k()
kern(A1.npu(), X.npu(), Ones.npu(), O1)
torch.npu.synchronize()
a = O1.detach().cpu().float()
err = (a - g1).abs()
tol = 2**-10 + 2**-6 * g1.abs()
ratio = (err <= tol).float().mean().item()
print(f"i4: ratio={ratio:.6f} max_abs={err.max().item():.8f} "
      f"bad_count={int((err > tol).sum())}")
print("  sample actual  =", a[0, 0, :4].tolist())
print("  sample golden  =", g1[0, 0, :4].tolist())
ok = ratio == 1.0
print("RESULT=", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 2)