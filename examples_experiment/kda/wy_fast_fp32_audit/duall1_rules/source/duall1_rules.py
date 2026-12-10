import argparse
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

CASES = [
    "one_copy_reuse",
    "same_source_same_l1",
    "different_source_same_l1",
    "same_source_different_l1",
    "different_source_different_l1",
]

DIFFERENT_SOURCE_CASES = {
    "different_source_same_l1",
    "different_source_different_l1",
}


def build_kernel(case):
    if case not in CASES:
        raise ValueError(f"Unknown case: {case}")

    @tilelang.jit(out_idx=[4, 5], pass_configs=PASS_CONFIGS)
    def kernel():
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

                # Two possible UB source buffers.
                a1_bf = T.alloc_shared((BS, BS), "bfloat16")
                a2_bf = T.alloc_shared((BS, BS), "bfloat16")

                src_ub1 = T.alloc_shared((BS, BS), "float32")
                src_ub2 = T.alloc_shared((BS, BS), "float32")

                # Two independent L1 destinations.
                A_l1 = T.alloc_L1((BS, BS), "float32")
                D_l1 = T.alloc_L1((BS, BS), "float32")

                # GEMM right operands.
                x_l1 = T.alloc_shared((BS, BS), "float32")
                y_l1 = T.alloc_shared((BS, BS), "float32")

                # GEMM accumulators.
                f1 = T.alloc_fragment((BS, BS), "float32")
                f2 = T.alloc_fragment((BS, BS), "float32")

                # Output conversion buffers.
                f1_ub = T.alloc_shared((BS, BS), "float32")
                f2_ub = T.alloc_shared((BS, BS), "float32")

                f1_bf = T.alloc_shared((BS, BS), "bfloat16")
                f2_bf = T.alloc_shared((BS, BS), "bfloat16")

                # Load the first source into UB.
                T.copy(A1[0, 0:BS, 0:BS], a1_bf)
                T.copy(a1_bf, src_ub1)

                # Only different-source cases load a second UB source.
                if case in DIFFERENT_SOURCE_CASES:
                    T.copy(A2[0, 0:BS, 0:BS], a2_bf)
                    T.copy(a2_bf, src_ub2)

                # Load both GEMM right operands.
                T.copy(X[0, 0:BS, 0:BS], x_l1)
                T.copy(Y[0, 0:BS, 0:BS], y_l1)

                # First transfer: always UB1 -> A_l1.
                T.copy(src_ub1, A_l1)

                # First GEMM: O1 = A1 @ X.
                T.gemm_v0(A_l1, x_l1, f1, init=True)

                T.copy(f1, f1_ub)
                T.copy(f1_ub, f1_bf)
                T.copy(f1_bf, O1[0, 0:BS, 0:BS])

                # Second transfer and GEMM.
                if case == "one_copy_reuse":

                    # No second copy. Reuse the existing A_l1.
                    T.gemm_v0(A_l1, y_l1, f2, init=True)

                elif case == "same_source_same_l1":

                    # Same UB source, same L1 destination.
                    T.copy(src_ub1, A_l1)
                    T.gemm_v0(A_l1, y_l1, f2, init=True)

                elif case == "different_source_same_l1":

                    # Different UB source, same L1 destination.
                    T.copy(src_ub2, A_l1)
                    T.gemm_v0(A_l1, y_l1, f2, init=True)

                elif case == "same_source_different_l1":

                    # Same UB source, different L1 destination.
                    T.copy(src_ub1, D_l1)
                    T.gemm_v0(D_l1, y_l1, f2, init=True)

                elif case == "different_source_different_l1":

                    # Different UB source, different L1 destination.
                    T.copy(src_ub2, D_l1)
                    T.gemm_v0(D_l1, y_l1, f2, init=True)

                T.copy(f2, f2_ub)
                T.copy(f2_ub, f2_bf)
                T.copy(f2_bf, O2[0, 0:BS, 0:BS])

        return main

    return kernel()


def check_output(name, actual, golden):
    actual = actual.detach().cpu().float()
    golden = golden.float()

    err = (actual - golden).abs()
    tol = 2**-10 + 2**-6 * golden.abs()

    ratio = (err <= tol).float().mean().item()
    max_abs = err.max().item()
    finite = torch.isfinite(actual).all().item()

    passed = ratio == 1.0 and finite

    print(
        f"{name}: "
        f"PASS={passed}, "
        f"ratio={ratio:.6f}, "
        f"max_abs={max_abs:.8f}, "
        f"finite={finite}"
    )

    return passed


def run(case):
    torch.manual_seed(103)

    # A1 and A2 are deliberately different.
    A1 = torch.randn(1, BS, BS).to(torch.bfloat16)
    A2 = (A1.float() + 2.0).to(torch.bfloat16)

    X = torch.randn(1, BS, BS, dtype=torch.float32)
    Y = torch.randn(1, BS, BS, dtype=torch.float32)

    assert not torch.equal(A1, A2)

    # Golden results.
    golden1 = A1.float() @ X

    if case in DIFFERENT_SOURCE_CASES:
        golden2 = A2.float() @ Y
    else:
        golden2 = A1.float() @ Y

    # Move inputs to NPU.
    A1_npu = A1.npu()
    A2_npu = A2.npu()
    X_npu = X.npu()
    Y_npu = Y.npu()

    O1 = torch.empty(
        (1, BS, BS), dtype=torch.bfloat16
    ).npu()

    O2 = torch.empty(
        (1, BS, BS), dtype=torch.bfloat16
    ).npu()

    print(f"CASE={case}")
    print(f"A1_equals_A2={torch.equal(A1, A2)}")
    print(f"INPUT_SHAPES={A1.shape}, {X.shape}")

    kernel = build_kernel(case)

    kernel(
        A1_npu,
        A2_npu,
        X_npu,
        Y_npu,
        O1,
        O2,
    )

    torch.npu.synchronize()

    ok1 = check_output("O1", O1, golden1)
    ok2 = check_output("O2", O2, golden2)

    passed = ok1 and ok2

    print(f"FINAL_RESULT={ 'PASS' if passed else 'FAIL' }")

    if not passed:
        sys.exit(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=CASES, required=True)
    args = parser.parse_args()

    run(args.case)