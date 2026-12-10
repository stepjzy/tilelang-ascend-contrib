"""Orthogonal isolation: GRID size vs loop kind for the base GEMM failure.

  h1: g4-style (serial(1) loop) but GRID = 512 blocks, each computing its own
      A1[bid] @ X[bid] (identity) -> O1[bid], fp32 in / bf16 out
  h2: g1-style (no loop) with the load+gemm+output wrapped in a real
      Pipelined(2) loop over two independent blocks (T.Kernel(1))

Golden: O1[b] = bf16(A1[b] @ X[b]), X = identity.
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

if stage == "h1":
    G = 512

    @tilelang.jit(out_idx=[2], pass_configs=PASS_CONFIGS)
    def k():
        @T.prim_func
        def main(
            A1: T.Tensor((G, BS, BS), "float32"),
            X: T.Tensor((G, BS, BS), "float32"),
            O1: T.Tensor((G, BS, BS), "bfloat16"),
        ):
            with T.Kernel(G, threads=1, is_npu=True) as cid:
                A_l1 = T.alloc_L1((BS, BS), "float32")
                x_l1 = T.alloc_shared((BS, BS), "float32")
                f1 = T.alloc_fragment((BS, BS), "float32")
                f1_ub = T.alloc_shared((BS, BS), "float32")
                f1_bf = T.alloc_shared((BS, BS), "bfloat16")
                for i in T.serial(1):
                    T.copy(A1[cid, 0:BS, 0:BS], A_l1)
                    T.copy(X[cid, 0:BS, 0:BS], x_l1)
                    T.gemm_v0(A_l1, x_l1, f1, init=True)
                    T.copy(f1, f1_ub)
                    T.copy(f1_ub, f1_bf)
                    T.copy(f1_bf, O1[cid, 0:BS, 0:BS])

        return main

    kern = k()
    A1 = torch.randn(G, BS, BS)
    X = torch.zeros(G, BS, BS, dtype=torch.float32)
    for i in range(BS):
        X[:, i, i] = 1.0
    g1 = A1 @ X
    O1 = torch.empty((G, BS, BS), dtype=torch.bfloat16).npu()
    kern(A1.npu(), X.npu(), O1)

else:
    G = 2

    @tilelang.jit(out_idx=[2], pass_configs=PASS_CONFIGS)
    def k():
        @T.prim_func
        def main(
            A1: T.Tensor((G, BS, BS), "float32"),
            X: T.Tensor((G, BS, BS), "float32"),
            O1: T.Tensor((G, BS, BS), "bfloat16"),
        ):
            with T.Kernel(1, threads=1, is_npu=True) as cid:
                A_l1 = T.alloc_L1((BS, BS), "float32")
                x_l1 = T.alloc_shared((BS, BS), "float32")
                f1 = T.alloc_fragment((BS, BS), "float32")
                f1_ub = T.alloc_shared((BS, BS), "float32")
                f1_bf = T.alloc_shared((BS, BS), "bfloat16")
                for i in T.Pipelined(2, num_stages=2):
                    T.copy(A1[i, 0:BS, 0:BS], A_l1)
                    T.copy(X[i, 0:BS, 0:BS], x_l1)
                    T.gemm_v0(A_l1, x_l1, f1, init=True)
                    T.copy(f1, f1_ub)
                    T.copy(f1_ub, f1_bf)
                    T.copy(f1_bf, O1[i, 0:BS, 0:BS])

        return main

    kern = k()
    A1 = torch.randn(G, BS, BS)
    X = torch.zeros(G, BS, BS, dtype=torch.float32)
    for i in range(BS):
        X[:, i, i] = 1.0
    g1 = A1 @ X
    O1 = torch.empty((G, BS, BS), dtype=torch.bfloat16).npu()
    kern(A1.npu(), X.npu(), O1)

torch.npu.synchronize()
a = O1.detach().cpu().float()
gd = g1.float()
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