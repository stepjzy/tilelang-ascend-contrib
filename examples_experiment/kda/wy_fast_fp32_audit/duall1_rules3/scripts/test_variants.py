"""Deletion-variant precision test: 3 shapes x 3 runs, bf16 output gate.

Usage: python test_variants.py <module_name>
Clears the tilelang cache, imports the variant, and for each shape runs the
kernel 3 times, comparing ONLY the outputs that the variant keeps against
the harness golden (wy_fast_fwd_ref). Prints ratio/max_abs/max_rel per
output per run. PASS requires ratio == 1.0 for every kept output in every
run on every shape.
"""

import importlib
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(
    os.path.abspath(__file__)), "..", "source")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(
    os.path.abspath(__file__)), "..", "..", "scripts")))

import tilelang  # noqa: E402
import torch  # noqa: E402
import torch_npu  # noqa: E402

from test_wy_fast_harness import make_fwd_inputs, wy_fast_fwd_ref  # noqa: E402

KEPT_OUTPUTS = {
    "fp32_native_baseline": ["w", "u", "kg"],
    "variant_u_w": ["w", "u"],
    "variant_u_kg": ["u", "kg"],
    "variant_w_kg": ["w", "kg"],
    "variant_u": ["u"],
    "variant_w": ["w"],
    "variant_kg": ["kg"],
    "variant_kg_min": ["kg"],
}

SHAPES = [(1, 8192, 64, 128, 128), (1, 128, 1, 128, 128), (2, 256, 2, 32, 64)]


def main():
    mod_name = sys.argv[1]
    kept = KEPT_OUTPUTS.get(mod_name)
    if kept is None:
        print("UNKNOWN_VARIANT")
        sys.exit(2)
    tilelang.cache.clear_cache()
    mod = importlib.import_module(mod_name)
    all_ok = True
    for (B, S, H, DK, DV) in SHAPES:
        npu_in, cpu_in = make_fwd_inputs(B, S, H, DK, DV, 64, 101)
        k, v, beta, gk, A = cpu_in
        gw, gu, gkg = wy_fast_fwd_ref(k, v, beta, gk, A)
        golden = {"w": gw, "u": gu, "kg": gkg}
        for rep in range(3):
            t0 = time.time()
            w, u, kg = mod.wy_fast(*npu_in)
            torch.npu.synchronize()
            dt = time.time() - t0
            actual = {"w": w, "u": u, "kg": kg}
            ok_this = True
            for name in kept:
                a = actual[name].detach().cpu().float()
                g = golden[name].float()
                err = (a - g).abs()
                rel = err / g.abs().clamp_min(1e-6)
                tol = 2**-10 + 2**-6 * g.abs()
                ratio = (err <= tol).float().mean().item()
                finite = torch.isfinite(a).all().item()
                p = ratio == 1.0 and finite
                ok_this &= p
                print(f"shape={B,S,H,DK,DV} rep={rep} {name}: ratio={ratio:.6f} "
                      f"max_abs={err.max().item():.6e} max_rel={rel.max().item():.6e} "
                      f"finite={finite} pass={p} (launch {dt:.1f}s)")
            all_ok &= ok_this
    print(f"FINAL={ 'PASS' if all_ok else 'FAIL' }")
    sys.exit(0 if all_ok else 2)


if __name__ == "__main__":
    main()