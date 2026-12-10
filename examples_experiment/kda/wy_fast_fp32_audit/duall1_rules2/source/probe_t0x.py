"""T0 decomposition probes: isolate the base single-GEMM failure.

  t0a: identical to t0 but the right operand x_l1 uses T.alloc_L1 (explicit
       L1 allocation instead of alloc_shared scope inference)
  t0d: identical to t0 but grid = 2 blocks, each computing A1 @ X into its
       own output slice (A1/X shape (2,64,64), two identical copies)

Both use the identity matrix for X, so O1 must equal bf16(A1).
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


def build(stage):
    if stage == "t0a":

        @tilelang.jit(out_idx=[2], pass_configs=PASS_CONFIGS)
        def k():
            @T.prim_func
            def main(
                A1: T.Tensor((1, BS, BS), "float32"),
                X: T.Tensor((1, BS, BS), "float32"),
                O1: T.Tensor((1, BS, BS), "bfloat16"),
            ):
                with T.Kernel(1, threads=1, is_npu=True) as cid:
                    A_l1 = T.alloc_L1((BS, BS), "float32")
                    x_l1 = T.alloc_L1((BS, BS), "float32")
                    f1 = T.alloc_fragment((BS, BS), "float32")
                    f1_ub = T.alloc_shared((BS, BS), "float32")
                    f1_bf = T.alloc_shared((BS, BS), "bfloat16")
                    T.copy(A1[0, 0:BS, 0:BS], A_l1)
                    T.copy(X[0, 0:BS, 0:BS], x_l1)
                    T.gemm_v0(A_l1, x_l1, f1, init=True)
                    T.copy(f1, f1_ub)
                    T.copy(f1_ub, f1_bf)
                    T.copy(f1_bf, O1[0, 0:BS, 0:BS])

            return main

    else:

        @tilelang.jit(out_idx=[2], pass_configs=PASS_CONFIGS)
        def k():
            @T.prim_func
            def main(
                A1: T.Tensor((2, BS, BS), "float32"),
                X: T.Tensor((2, BS, BS), "float32"),
                O1: T.Tensor((2, BS, BS), "bfloat16"),
            ):
                with T.Kernel(2, threads=1, is_npu=True) as cid:
                    A_l1 = T.alloc_L1((BS, BS), "float32")
                    x_l1 = T.alloc_shared((BS, BS), "float32")
                    f1 = T.alloc_fragment((BS, BS), "float32")
                    f1_ub = T.alloc_shared((BS, BS), "float32")
                    f1_bf = T.alloc_shared((BS, BS), "bfloat16")
                    T.copy(A1[cid, 0:BS, 0:BS], A_l1)
                    T.copy(X[cid, 0:BS, 0:BS], x_l1)
                    T.gemm_v0(A_l1, x_l1, f1, init=True)
                    T.copy(f1, f1_ub)
                    T.copy(f1_ub, f1_bf)
                    T.copy(f1_bf, O1[cid, 0:BS, 0:BS])

            return main

    return k()


def report(name, act, gold):
    a = act.detach().cpu().float()
    g = gold.float()
    err = (a - g).abs()
    tol = 2**-10 + 2**-6 * g.abs()
    ratio = (err <= tol).float().mean().item()
    print(f"{name}: ratio={ratio:.6f} max_abs={err.max().item():.8f} "
          f"bad_count={int((err > tol).sum())}")
    print(f"  sample actual  = {a[0, 0, :4].tolist()}")
    print(f"  sample golden  = {g[0, 0, :4].tolist()}")
    return ratio == 1.0


stage = sys.argv[1]
torch.manual_seed(103)
B = 1 if stage == "t0a" else 2
A1 = torch.randn(B, BS, BS)
X = torch.zeros(B, BS, BS, dtype=torch.float32)
for i in range(BS):
    X[:, i, i] = 1.0
g1 = A1 @ X
O1 = torch.empty((B, BS, BS), dtype=torch.bfloat16).npu()
kern = build(stage)
kern(A1.npu(), X.npu(), O1)
torch.npu.synchronize()
ok = report("O1", O1, g1)
print(f"RESULT={ 'PASS' if ok else 'FAIL' }")
sys.exit(0 if ok else 2)