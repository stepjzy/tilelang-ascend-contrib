"""Decisive probe: give the right-operand load a V-side transfer path.

  i1: minimal single GEMM (bf16 A via UB cast -> workspace -> L1, identity X)
      where X is ALSO routed through V side: GM -> x_ub (UB) -> x_l1 (L1,
      via UB->L1 transfer). If the hypothesis "pure C-side GM->L1 lacks
      MTE2->Cube sync in AUTO_* configs" holds, i1 must PASS.
  i0: control, same kernel but X loaded directly GM->L1 (expected FAIL).

Golden: O1 = bf16(A1 @ I) = bf16(A1).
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

stage = sys.argv[1]


@tilelang.jit(out_idx=[3], pass_configs=PASS_CONFIGS)
def k():
    @T.prim_func
    def main(
        A1: T.Tensor((1, BS, BS), "bfloat16"),
        X: T.Tensor((1, BS, BS), "float32"),
        A2: T.Tensor((1, BS, BS), "bfloat16"),
        O1: T.Tensor((1, BS, BS), "bfloat16"),
    ):
        with T.Kernel(1, threads=1, is_npu=True) as cid:
            a1_bf = T.alloc_shared((BS, BS), "bfloat16")
            src_ub1 = T.alloc_shared((BS, BS), "float32")
            A_l1 = T.alloc_L1((BS, BS), "float32")
            x_l1 = T.alloc_shared((BS, BS), "float32")
            x_ub = T.alloc_shared((BS, BS), "float32")
            f1 = T.alloc_fragment((BS, BS), "float32")
            f1_ub = T.alloc_shared((BS, BS), "float32")
            f1_bf = T.alloc_shared((BS, BS), "bfloat16")

            T.copy(A1[0, 0:BS, 0:BS], a1_bf)
            T.copy(a1_bf, src_ub1)
            if stage == "i1":
                T.copy(X[0, 0:BS, 0:BS], x_ub)
                T.copy(x_ub, x_l1)
            else:
                T.copy(X[0, 0:BS, 0:BS], x_l1)

            T.copy(src_ub1, A_l1)
            T.gemm_v0(A_l1, x_l1, f1, init=True)
            T.copy(f1, f1_ub)
            T.copy(f1_ub, f1_bf)
            T.copy(f1_bf, O1[0, 0:BS, 0:BS])

    return main


torch.manual_seed(103)
A1 = torch.randn(1, BS, BS).to(torch.bfloat16)
A2 = torch.zeros(1, BS, BS).to(torch.bfloat16)
X = torch.zeros(1, BS, BS, dtype=torch.float32)
for i in range(BS):
    X[0, i, i] = 1.0
g1 = A1.float()
O1 = torch.empty((1, BS, BS), dtype=torch.bfloat16).npu()
kern = k()
kern(A1.npu(), X.npu(), A2.npu(), O1)
torch.npu.synchronize()
a = O1.detach().cpu().float()
gd = g1
err = (a - gd).abs()
tol = 2**-10 + 2**-6 * gd.abs()
ratio = (err <= tol).float().mean().item()
print(f"{stage}: ratio={ratio:.6f} max_abs={err.max().item():.8f} "
      f"bad_count={int((err > tol).sum())}")
print("  sample actual  =", a[0, 0, :4].tolist())
print("  sample golden  =", gd[0, 0, :4].tolist())
ok = ratio == 1.0
print("RESULT=", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 2)