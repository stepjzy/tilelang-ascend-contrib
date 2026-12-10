"""Five-mode UB->L1 copy-rule test on the real fp32_native structure.

Fixed shape (1,128,1,128,128) => GRID=2, pipe_u=True. Each mode is a
separate process (WY_COPY_CASE env var). Three runs per mode; W/U/KG each
checked against the harness golden with the bf16 gate. For the two
different-source modes the W golden is negated (W uses -A).

Usage: WY_COPY_CASE=<mode> python test_copy_rule.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(
    os.path.abspath(__file__)), "..", "source")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(
    os.path.abspath(__file__)), "..", "..", "scripts")))

import tilelang  # noqa: E402
import torch  # noqa: E402
import torch_npu  # noqa: E402

from test_wy_fast_harness import make_fwd_inputs, wy_fast_fwd_ref  # noqa: E402

DIFF_SRC = {"different_source_same_l1", "different_source_different_l1"}
B, S, H, DK, DV = 1, 128, 1, 128, 128


def main():
    case = os.environ.get("WY_COPY_CASE", "baseline")
    tilelang.cache.clear_cache()
    import copy_rule_probe as m  # noqa: E402

    npu_in, cpu_in = make_fwd_inputs(B, S, H, DK, DV, 64, 101)
    k, v, beta, gk, A = cpu_in
    gw, gu, gkg = wy_fast_fwd_ref(k, v, beta, gk, A)
    exp_w = -gw if case in DIFF_SRC else gw
    golden = {"w": exp_w, "u": gu, "kg": gkg}

    all_ok = True
    for rep in range(3):
        w, u, kg = m.wy_fast(*npu_in)
        torch.npu.synchronize()
        actual = {"w": w, "u": u, "kg": kg}
        for name in ("w", "u", "kg"):
            a = actual[name].detach().cpu().float()
            g = golden[name].float()
            err = (a - g).abs()
            tol = 2**-10 + 2**-6 * g.abs()
            ratio = (err <= tol).float().mean().item()
            finite = torch.isfinite(a).all().item()
            passed = ratio == 1.0 and finite
            all_ok &= passed
            print(f"case={case} rep={rep} {name}: ratio={ratio:.6f} "
                  f"max_abs={err.max().item():.6e} finite={finite} pass={passed}")
    print(f"FINAL={ 'PASS' if all_ok else 'FAIL' }")
    sys.exit(0 if all_ok else 2)


if __name__ == "__main__":
    main()