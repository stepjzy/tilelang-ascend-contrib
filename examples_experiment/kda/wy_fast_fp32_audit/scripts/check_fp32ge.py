"""fp32ge candidate verification: L0+L1 precision vs golden + do_bench A/B.

Runs the native-fp32-GEMM variant (wy_fast_fp32ge) against the bf16 hi/lo
baseline (wy_fast): full L0+L1 precision gates for the candidate, then a
device-side do_bench A/B (warmup=20, rep=10, mean, NPU events) on the
benchmark shape (1, 8192, 64, 128, 128).
"""

import json
import os
import sys

import torch
import torch_npu  # noqa: F401

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_wy_fast import check_precision, make_fwd_inputs, wy_fast_fwd_ref  # noqa: E402

import wy_fast as m_base  # noqa: E402
import wy_fast_fp32ge as m_cand  # noqa: E402

L0_CASES = [
    ("l0_small", (2, 256, 2, 32, 64), 103),
    ("l0_multi_head", (2, 1024, 8, 64, 64), 104),
    ("l0_dk_neq_dv", (1, 512, 4, 64, 128), 102),
    ("l0_benchmark", (1, 8192, 64, 128, 128), 101),
]

L1_CASES = [
    ("l1_single_head", (1, 64, 1, 64, 64), 208),
    ("l1_d_neq", (1, 512, 8, 64, 96), 203),
    ("l1_d96_48", (2, 1024, 4, 96, 48), 202),
    ("l1_d80_112", (1, 256, 2, 80, 112), 204),
    ("l1_d160_144", (2, 512, 4, 160, 144), 205),
    ("l1_heads", (2, 1024, 12, 64, 64), 206),
    ("l1_narrow", (4, 256, 2, 32, 32), 207),
    ("l1_bench", (1, 8192, 64, 128, 128), 201),
]


def run_case(mod, name, shape, seed):
    B, S, H, DK, DV = shape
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
    print(f"[{'PASS' if ok else 'FAIL'}] {name} shape={shape} :: {detail}")
    return ok


def do_bench(mod, k, v, beta, gk, A, warmup=20, rep=10):
    def fn():
        return mod.wy_fast(k, v, beta, gk, A)

    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    starts = [torch.npu.Event(enable_timing=True) for _ in range(rep)]
    ends = [torch.npu.Event(enable_timing=True) for _ in range(rep)]
    for i in range(rep):
        starts[i].record()
        fn()
        ends[i].record()
    torch.npu.synchronize()
    times_us = [s.elapsed_time(e) * 1000.0 for s, e in zip(starts, ends)]
    return times_us, sum(times_us) / len(times_us)


def main():
    out = {"candidate": "wy_fast_fp32ge", "l0": {}, "l1": {}, "bench": {}}
    all_ok = True
    for name, shape, seed in L0_CASES:
        ok = run_case(m_cand, name, shape, seed)
        out["l0"][name] = ok
        all_ok &= ok
    for name, shape, seed in L1_CASES:
        ok = run_case(m_cand, name, shape, seed)
        out["l1"][name] = ok
        all_ok &= ok
    out["precision_all_ok"] = all_ok

    B, S, H, DK, DV = (1, 8192, 64, 128, 128)
    npu_in, _ = make_fwd_inputs(B, S, H, DK, DV, 64, 101)
    k, v, beta, gk, A = npu_in

    trials = {}
    for label, mod in (("base_hi_lo", m_base), ("cand_fp32ge", m_cand)):
        times_us, mean_us = do_bench(mod, k, v, beta, gk, A)
        row = {"times_us": [round(t, 1) for t in times_us], "mean_us": round(mean_us, 1)}
        trials[label] = row
        print(f"BENCH {label}: mean={mean_us:.1f}us times={[round(t, 1) for t in times_us]}")
    out["bench"] = trials
    if trials["base_hi_lo"]["mean_us"] > 0:
        out["bench"]["delta_pct"] = round(
            (trials["cand_fp32ge"]["mean_us"] - trials["base_hi_lo"]["mean_us"])
            / trials["base_hi_lo"]["mean_us"]
            * 100.0,
            2,
        )
    print(json.dumps(out, indent=1))
    print("RESULT:", "PRECISION_OK" if all_ok else "PRECISION_FAIL")


if __name__ == "__main__":
    main()
