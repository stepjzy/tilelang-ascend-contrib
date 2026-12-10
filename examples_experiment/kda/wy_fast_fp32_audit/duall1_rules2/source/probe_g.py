"""Official-structure comparison matrix for the base single-GEMM failure.

  g1: official-ish structure, grid via `as (cid, _)`, fp32 out, frag->GM
      direct copy (identity matrix check)
  g2: same but output chain frag -> ub -> bf16 -> GM (bf16 output)
  g3: same as g2 but `as cid` single var (task-script style)
  g4: same as T0 (fp32 in, bf16 out, `as cid`) but with a serial(1) loop
      around load+gemm+output

X = identity for all; golden O1 = A1 (rounded to bf16 for g2/g3/g4).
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
    if stage == "g1":

        @tilelang.jit(out_idx=[2], pass_configs=PASS_CONFIGS)
        def k():
            @T.prim_func
            def main(
                A1: T.Tensor((1, BS, BS), "float32"),
                X: T.Tensor((1, BS, BS), "float32"),
                O1: T.Tensor((1, BS, BS), "float32"),
            ):
                with T.Kernel(1, is_npu=True) as (cid, _):
                    A_l1 = T.alloc_shared((BS, BS), "float32")
                    x_l1 = T.alloc_shared((BS, BS), "float32")
                    f1 = T.alloc_fragment((BS, BS), "float32")
                    T.copy(A1[0, 0:BS, 0:BS], A_l1)
                    T.copy(X[0, 0:BS, 0:BS], x_l1)
                    T.gemm_v0(A_l1, x_l1, f1, init=True)
                    T.copy(f1, O1[0, 0:BS, 0:BS])

            return main

    elif stage == "g2":

        @tilelang.jit(out_idx=[2], pass_configs=PASS_CONFIGS)
        def k():
            @T.prim_func
            def main(
                A1: T.Tensor((1, BS, BS), "float32"),
                X: T.Tensor((1, BS, BS), "float32"),
                O1: T.Tensor((1, BS, BS), "bfloat16"),
            ):
                with T.Kernel(1, is_npu=True) as (cid, _):
                    A_l1 = T.alloc_shared((BS, BS), "float32")
                    x_l1 = T.alloc_shared((BS, BS), "float32")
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

    elif stage == "g3":

        @tilelang.jit(out_idx=[2], pass_configs=PASS_CONFIGS)
        def k():
            @T.prim_func
            def main(
                A1: T.Tensor((1, BS, BS), "float32"),
                X: T.Tensor((1, BS, BS), "float32"),
                O1: T.Tensor((1, BS, BS), "bfloat16"),
            ):
                with T.Kernel(1, threads=1, is_npu=True) as cid:
                    A_l1 = T.alloc_shared((BS, BS), "float32")
                    x_l1 = T.alloc_shared((BS, BS), "float32")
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
                A1: T.Tensor((1, BS, BS), "float32"),
                X: T.Tensor((1, BS, BS), "float32"),
                O1: T.Tensor((1, BS, BS), "bfloat16"),
            ):
                with T.Kernel(1, threads=1, is_npu=True) as cid:
                    A_l1 = T.alloc_L1((BS, BS), "float32")
                    x_l1 = T.alloc_shared((BS, BS), "float32")
                    f1 = T.alloc_fragment((BS, BS), "float32")
                    f1_ub = T.alloc_shared((BS, BS), "float32")
                    f1_bf = T.alloc_shared((BS, BS), "bfloat16")
                    for i in T.serial(1):
                        T.copy(A1[0, 0:BS, 0:BS], A_l1)
                        T.copy(X[0, 0:BS, 0:BS], x_l1)
                        T.gemm_v0(A_l1, x_l1, f1, init=True)
                        T.copy(f1, f1_ub)
                        T.copy(f1_ub, f1_bf)
                        T.copy(f1_bf, O1[0, 0:BS, 0:BS])

            return main

    return k()


def report(name, act, gold, tol_dtype="fp32"):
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
A1 = torch.randn(1, BS, BS)
X = torch.zeros(1, BS, BS, dtype=torch.float32)
for i in range(BS):
    X[0, i, i] = 1.0
g1 = A1 @ X
odt = torch.float32 if stage == "g1" else torch.bfloat16
O1 = torch.empty((1, BS, BS), dtype=odt).npu()
kern = build(stage)
kern(A1.npu(), X.npu(), O1)
torch.npu.synchronize()
ok = report("O1", O1, g1)
print(f"RESULT={ 'PASS' if ok else 'FAIL' }")
sys.exit(0 if ok else 2)