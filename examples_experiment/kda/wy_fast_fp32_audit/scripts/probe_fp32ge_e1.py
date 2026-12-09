"""fp32ge E1 probe: compile+precision smoke for the split-A full-fp32 variant.

Runs l0_small and the benchmark shape; a bench A/B (base hi/lo vs E1) is
measured when both precision probes pass.
"""

import os
import sys
import traceback

import torch
import torch_npu  # noqa: F401

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_wy_fast import check_precision, make_fwd_inputs, wy_fast_fwd_ref  # noqa: E402

import wy_fast as m_base  # noqa: E402


def probe(mod, B, S, H, DK, DV, seed=103):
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
        print(f"PROBE({B},{S},{H},{DK},{DV}): {'PASS' if ok else 'FAIL'} :: {detail}")
        return ok
    except Exception as e:  # noqa: BLE001
        print(f"PROBE_FAIL({B},{S},{H},{DK},{DV}): {type(e).__name__}: {e}")
        for line in traceback.format_exc().splitlines()[-8:]:
            print(line)
        return False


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
    import wy_fast_fp32ge_e1 as m_cand  # noqa: F401

    ok_small = probe(m_cand, 2, 256, 2, 32, 64)
    ok_bench = probe(m_cand, 1, 8192, 64, 128, 128)
    if not (ok_small and ok_bench):
        print("E1 precision gate failed; skip bench")
        return

    npu_in, _ = make_fwd_inputs(1, 8192, 64, 128, 128, 64, 101)
    k, v, beta, gk, A = npu_in
    t_b, m_b = do_bench(m_base, k, v, beta, gk, A)
    t_c, m_c = do_bench(m_cand, k, v, beta, gk, A)
    print(f"BENCH base_hi_lo: mean={m_b:.1f}us times={[round(x,1) for x in t_b]}")
    print(f"BENCH cand_E1   : mean={m_c:.1f}us times={[round(x,1) for x in t_c]}")
    print(f"DELTA_PCT={(m_c - m_b) / m_b * 100.0:.2f}")


if __name__ == "__main__":
    main()