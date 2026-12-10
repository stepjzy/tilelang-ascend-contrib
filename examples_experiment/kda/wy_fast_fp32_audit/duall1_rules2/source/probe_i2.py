"""Real-loop minimal probes (2-iteration serial loops) around load+gemm+output.

  i2: everything (load A/X, gemm, output) inside one serial(2) loop over two
      independent blocks
  i3: two separate serial(2) loops, first does transfer+gemm1, second gemm2
      (mimics fp32_native's two-loop layout on two blocks)

A1/X per-block identity; golden O1[b] = bf16(A1[b]).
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

if stage == "i2":

    @tilelang.jit(out_idx=[2], pass_configs=PASS_CONFIGS)
    def k():
        @T.prim_func
        def main(
            A1: T.Tensor((2, BS, BS), "bfloat16"),
            X: T.Tensor((2, BS, BS), "float32"),
            O1: T.Tensor((2, BS, BS), "bfloat16"),
        ):
            with T.Kernel(1, threads=1, is_npu=True) as cid:
                a1_bf = T.alloc_shared((BS, BS), "bfloat16")
                src_ub1 = T.alloc_shared((BS, BS), "float32")
                A_l1 = T.alloc_L1((BS, BS), "float32")
                x_l1 = T.alloc_shared((BS, BS), "float32")
                f1 = T.alloc_fragment((BS, BS), "float32")
                f1_ub = T.alloc_shared((BS, BS), "float32")
                f1_bf = T.alloc_shared((BS, BS), "bfloat16")
                for i in T.serial(2):
                    T.copy(A1[i, 0:BS, 0:BS], a1_bf)
                    T.copy(a1_bf, src_ub1)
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
    g1 = A1.float()
    O1 = torch.empty((2, BS, BS), dtype=torch.bfloat16).npu()
    kern = k()
    kern(A1.npu(), X.npu(), O1)

else:

    @tilelang.jit(out_idx=[3, 4], pass_configs=PASS_CONFIGS)
    def k():
        @T.prim_func
        def main(
            A1: T.Tensor((2, BS, BS), "bfloat16"),
            X: T.Tensor((2, BS, BS), "float32"),
            A2: T.Tensor((2, BS, BS), "bfloat16"),
            O1: T.Tensor((2, BS, BS), "bfloat16"),
            O2: T.Tensor((2, BS, BS), "bfloat16"),
        ):
            with T.Kernel(1, threads=1, is_npu=True) as cid:
                a1_bf = T.alloc_shared((BS, BS), "bfloat16")
                src_ub1 = T.alloc_shared((BS, BS), "float32")
                A_l1 = T.alloc_L1((BS, BS), "float32")
                x_l1 = T.alloc_shared((BS, BS), "float32")
                y_l1 = T.alloc_shared((BS, BS), "float32")
                f1 = T.alloc_fragment((BS, BS), "float32")
                f2 = T.alloc_fragment((BS, BS), "float32")
                f1_ub = T.alloc_shared((BS, BS), "float32")
                f2_ub = T.alloc_shared((BS, BS), "float32")
                f1_bf = T.alloc_shared((BS, BS), "bfloat16")
                f2_bf = T.alloc_shared((BS, BS), "bfloat16")

                T.copy(A1[0, 0:BS, 0:BS], a1_bf)
                T.copy(a1_bf, src_ub1)

                for i in T.serial(2):
                    T.copy(X[i, 0:BS, 0:BS], x_l1)
                    T.copy(src_ub1, A_l1)
                    T.gemm_v0(A_l1, x_l1, f1, init=True)
                    T.copy(f1, f1_ub)
                    T.copy(f1_ub, f1_bf)
                    T.copy(f1_bf, O1[i, 0:BS, 0:BS])

                for i in T.serial(2):
                    T.copy(Y[i, 0:BS, 0:BS], y_l1)
                    T.gemm_v0(A_l1, y_l1, f2, init=True)
                    T.copy(f2, f2_ub)
                    T.copy(f2_ub, f2_bf)
                    T.copy(f2_bf, O2[i, 0:BS, 0:BS])

        return main

    torch.manual_seed(103)
    A1 = torch.randn(2, BS, BS).to(torch.bfloat16)
    A2 = torch.zeros(2, BS, BS).to(torch.bfloat16)
    X = torch.zeros(2, BS, BS, dtype=torch.float32)
    for i in range(BS):
        X[:, i, i] = 1.0
    Y = X
    g1 = A1.float()
    g2 = A1.float()
    O1 = torch.empty((2, BS, BS), dtype=torch.bfloat16).npu()
    O2 = torch.empty((2, BS, BS), dtype=torch.bfloat16).npu()
    kern = k()
    kern(A1.npu(), X.npu(), A2.npu(), O1, O2)

torch.npu.synchronize()


def rep(name, act, gold):
    a = act.detach().cpu().float()
    err = (a - gold).abs()
    tol = 2**-10 + 2**-6 * gold.abs()
    ratio = (err <= tol).float().mean().item()
    print(f"{name}: ratio={ratio:.6f} max_abs={err.max().item():.8f} "
          f"bad_count={int((err > tol).sum())}")
    print("  sample actual  =", a[0, 0, :4].tolist())
    print("  sample golden  =", gold[0, 0, :4].tolist())
    return ratio == 1.0


if stage == "i2":
    ok = rep("O1", O1, g1)
else:
    ok1 = rep("O1", O1, g1)
    ok2 = rep("O2", O2, g2)
    ok = ok1 and ok2
print(f"RESULT={ 'PASS' if ok else 'FAIL' }")
sys.exit(0 if ok else 2)