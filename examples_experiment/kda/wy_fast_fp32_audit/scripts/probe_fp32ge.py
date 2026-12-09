"""fp32ge bisect probe: compile+precision smoke for the two bisect variants.

For each variant module runs the l0_small case (2,256,2,32,64) once:
compile errors are caught and reported; a passing run prints ratio detail.
"""

import os
import sys
import traceback

import torch
import torch_npu  # noqa: F401

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_wy_fast import check_precision, make_fwd_inputs, wy_fast_fwd_ref  # noqa: E402


def probe(mod_name, B, S, H, DK, DV, seed=103):
    print(f"==== PROBE {mod_name} shape=({B},{S},{H},{DK},{DV}) ====")
    try:
        mod = __import__(mod_name)
    except Exception as e:  # noqa: BLE001
        print(f"IMPORT_FAIL: {type(e).__name__}: {e}")
        return False
    try:
        npu_in, cpu_in = make_fwd_inputs(B, S, H, DK, DV, 64, seed)
        k, v, beta, gk, A = cpu_in
        w, u, kg = mod.wy_fast(*npu_in)
        torch.npu.synchronize()
        gw, gu, gkg = wy_fast_fwd_ref(k, v, beta, gk, A)
        res = [
            ("w", *check_precision(w, gw, "bfloat16")),
            ("u", *check_precision(u, gu, "bfloat16")),
            ("kg", *check_precision(kg, gkg, "bfloat16")),
        ]
        ok = all(r[1] for r in res)
        detail = " ".join(f"{n}:ratio={r:.4f},max_abs={m:.3e}" for n, _, r, m in res)
        print(f"RESULT {mod_name}: {'PASS' if ok else 'FAIL'} :: {detail}")
        return ok
    except Exception as e:  # noqa: BLE001
        print(f"RUN_FAIL {mod_name}: {type(e).__name__}: {e}")
        tb = traceback.format_exc()
        for line in tb.splitlines()[-12:]:
            print(line)
        return False


def main():
    small = (2, 256, 2, 32, 64)
    bench = (1, 8192, 64, 128, 128)
    ok_a_small = probe("wy_fast_fp32ge_u", *small)
    ok_b_small = probe("wy_fast_fp32ge_k", *small)
    ok_a_bench = probe("wy_fast_fp32ge_u", *bench) if ok_a_small else False
    ok_b_bench = probe("wy_fast_fp32ge_k", *bench) if ok_b_small else False
    print(f"SUMMARY: u-fp32(small={ok_a_small},bench={ok_a_bench}) "
          f"k-fp32(small={ok_b_small},bench={ok_b_bench})")


if __name__ == "__main__":
    main()