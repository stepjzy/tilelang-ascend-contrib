"""Run the A-hoist variant: compile + precision (small + bench shapes).

Usage: python run_a_hoist.py
The variant module fp32_both_a_hoist is expected in ../source relative to
this file. Outputs go to ../compile_logs and ../precision_logs.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.abspath(os.path.join(HERE, "..", "source"))
LOG = os.path.abspath(os.path.join(HERE, "..", "compile_logs"))
PRE = os.path.abspath(os.path.join(HERE, "..", "precision_logs"))
os.makedirs(LOG, exist_ok=True)
os.makedirs(PRE, exist_ok=True)
sys.path.insert(0, SRC)

import torch  # noqa: E402
import torch_npu  # noqa: E402

sys.path.insert(0, os.path.abspath(os.path.join(SRC, "..", "..", "scripts")))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
sys.path.insert(0, os.path.join(os.path.abspath(os.path.join(HERE, "..", "..")), "scripts"))

try:
    import fp32_both_a_hoist as m  # noqa: E402
    from test_wy_fast_harness import (  # noqa: E402
        check_precision,
        make_fwd_inputs,
        wy_fast_fwd_ref,
    )
except Exception as e:  # noqa: BLE001
    sys.stderr.write(f"IMPORT_FAIL {type(e).__name__}: {e}\n")
    raise


def run_case(B, S, H, DK, DV, seed):
    npu_in, cpu_in = make_fwd_inputs(B, S, H, DK, DV, 64, seed)
    k, v, beta, gk, A = cpu_in
    w, u, kg = m.wy_fast(*npu_in)
    torch.npu.synchronize()
    gw, gu, gkg = wy_fast_fwd_ref(k, v, beta, gk, A)
    res = [
        ("w", *check_precision(w, gw, "bfloat16")),
        ("u", *check_precision(u, gu, "bfloat16")),
        ("kg", *check_precision(kg, gkg, "bfloat16")),
    ]
    ok = all(r[1] for r in res)
    detail = " ".join(
        f"{n}:ratio={r:.4f},max_abs={ma:.3e}" for n, _, r, ma in res
    )
    print(f"SHAPE ({B},{S},{H},{DK},{DV}) {'PASS' if ok else 'FAIL'} :: {detail}")
    return ok


def main():
    ok1 = run_case(2, 256, 2, 32, 64, 103)
    ok2 = run_case(1, 8192, 64, 128, 128, 101)
    print("FINAL:", "ALL_PASS" if (ok1 and ok2) else "NOT_ALL_PASS")


if __name__ == "__main__":
    main()