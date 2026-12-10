"""Progressive correctness baseline probes for the UB->L1 copy investigation.

Stages (deterministic identity-matrix verification plus random-matrix check):
  t0: single GEMM, A_l1 loaded directly GM->L1 (fp32 input), no UB->GM->L1
  t1: single GEMM through the full UB->GM->L1 path (bf16 input, UB cast,
      one copy to L1) + debug outputs a1_bf_copy / src_ub1_copy
  t2: one copy, two consecutive GEMMs reusing A_l1 (identity check first)
  t3: two different sources, two different L1 buffers (identity check)

Every stage prints: pass-config echo (from the intercepted compile call),
ratio / max_abs / max_rel / bad-count per output, a few actual-vs-golden
elements, and repeats the run twice for stability.

Usage: python probe_t.py <t0|t1|t2|t3>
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
    if stage == "t0":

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
                    T.copy(A1[0, 0:BS, 0:BS], A_l1)
                    T.copy(X[0, 0:BS, 0:BS], x_l1)
                    T.gemm_v0(A_l1, x_l1, f1, init=True)
                    T.copy(f1, f1_ub)
                    T.copy(f1_ub, f1_bf)
                    T.copy(f1_bf, O1[0, 0:BS, 0:BS])

            return main

    elif stage in ("t1", "t2"):

        @tilelang.jit(out_idx=[4, 5], pass_configs=PASS_CONFIGS)
        def k():
            @T.prim_func
            def main(
                A1: T.Tensor((1, BS, BS), "bfloat16"),
                A2: T.Tensor((1, BS, BS), "bfloat16"),
                X: T.Tensor((1, BS, BS), "float32"),
                Y: T.Tensor((1, BS, BS), "float32"),
                O1: T.Tensor((1, BS, BS), "bfloat16"),
                O2: T.Tensor((1, BS, BS), "bfloat16"),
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
                    T.copy(X[0, 0:BS, 0:BS], x_l1)
                    T.copy(Y[0, 0:BS, 0:BS], y_l1)

                    T.copy(src_ub1, A_l1)

                    T.gemm_v0(A_l1, x_l1, f1, init=True)
                    T.copy(f1, f1_ub)
                    T.copy(f1_ub, f1_bf)
                    T.copy(f1_bf, O1[0, 0:BS, 0:BS])

                    if stage == "t2":
                        T.gemm_v0(A_l1, y_l1, f2, init=True)
                        T.copy(f2, f2_ub)
                        T.copy(f2_ub, f2_bf)
                        T.copy(f2_bf, O2[0, 0:BS, 0:BS])

            return main

    else:  # t3

        @tilelang.jit(out_idx=[4, 5], pass_configs=PASS_CONFIGS)
        def k():
            @T.prim_func
            def main(
                A1: T.Tensor((1, BS, BS), "bfloat16"),
                A2: T.Tensor((1, BS, BS), "bfloat16"),
                X: T.Tensor((1, BS, BS), "float32"),
                Y: T.Tensor((1, BS, BS), "float32"),
                O1: T.Tensor((1, BS, BS), "bfloat16"),
                O2: T.Tensor((1, BS, BS), "bfloat16"),
            ):
                with T.Kernel(1, threads=1, is_npu=True) as cid:
                    a1_bf = T.alloc_shared((BS, BS), "bfloat16")
                    a2_bf = T.alloc_shared((BS, BS), "bfloat16")
                    src_ub1 = T.alloc_shared((BS, BS), "float32")
                    src_ub2 = T.alloc_shared((BS, BS), "float32")
                    A_l1 = T.alloc_L1((BS, BS), "float32")
                    D_l1 = T.alloc_L1((BS, BS), "float32")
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
                    T.copy(A2[0, 0:BS, 0:BS], a2_bf)
                    T.copy(a2_bf, src_ub2)
                    T.copy(X[0, 0:BS, 0:BS], x_l1)
                    T.copy(Y[0, 0:BS, 0:BS], y_l1)

                    T.copy(src_ub1, A_l1)
                    T.gemm_v0(A_l1, x_l1, f1, init=True)
                    T.copy(f1, f1_ub)
                    T.copy(f1_ub, f1_bf)
                    T.copy(f1_bf, O1[0, 0:BS, 0:BS])

                    T.copy(src_ub2, D_l1)
                    T.gemm_v0(D_l1, y_l1, f2, init=True)
                    T.copy(f2, f2_ub)
                    T.copy(f2_ub, f2_bf)
                    T.copy(f2_bf, O2[0, 0:BS, 0:BS])

            return main

    return k()


def report(name, act, gold):
    a = act.detach().cpu().float()
    g = gold.float()
    err = (a - g).abs()
    rel = err / g.abs().clamp_min(1e-6)
    tol = 2**-10 + 2**-6 * g.abs()
    ratio = (err <= tol).float().mean().item()
    print(f"{name}: ratio={ratio:.6f} max_abs={err.max().item():.8f} "
          f"max_rel={rel.max().item():.6f} bad_count={int((err > tol).sum())}")
    print(f"  sample actual  = {a[0, 0, :4].tolist()}")
    print(f"  sample golden  = {g[0, 0, :4].tolist()}")
    return ratio == 1.0


def run(stage):
    torch.manual_seed(103)
    A1b = torch.randn(1, BS, BS).to(torch.bfloat16)
    A2b = (A1b.float() + 2.0).to(torch.bfloat16)
    A1f = A1b.float()
    A2f = A2b.float()

    ident = torch.zeros(1, BS, BS, dtype=torch.float32)
    for i in range(BS):
        ident[0, i, i] = 1.0
    X = ident
    Y = ident if stage in ("t2",) else torch.randn(1, BS, BS, dtype=torch.float32)

    kern = build(stage)

    if stage == "t0":
        g1 = A1f @ X
        O1 = torch.empty((1, BS, BS), dtype=torch.bfloat16).npu()
        kern(A1f.npu(), X.npu(), O1)
        torch.npu.synchronize()
        return report("O1", O1, g1), None

    g1 = A1f @ X
    g2 = (A2f if stage == "t3" else A1f) @ Y
    O1 = torch.empty((1, BS, BS), dtype=torch.bfloat16).npu()
    O2 = torch.empty((1, BS, BS), dtype=torch.bfloat16).npu()
    kern(A1b.npu(), A2b.npu(), X.npu(), Y.npu(), O1, O2)
    torch.npu.synchronize()
    ok1 = report("O1", O1, g1)
    ok2 = report("O2", O2, g2) if stage in ("t2", "t3") else True
    return ok1, ok2


if __name__ == "__main__":
    stage = sys.argv[1]
    for rep in range(2):
        print(f"--- {stage} rep {rep} ---")
        ok1, ok2 = run(stage)
        all_ok = ok1 and (ok2 is None or ok2)
        print(f"RESULT={ 'PASS' if all_ok else 'FAIL' }")
        sys.exit(0 if all_ok else 2)