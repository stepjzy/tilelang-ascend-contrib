"""Correctness + latency for the dual-source repro variants.

Golden: CPU fp32 GEMM per block: O1[i] = A1[block] @ X[block], O2[i] =
A2[block] @ Y[block] (different data by construction). Variants:
  v1_same_l1  : both sources -> same L1 (expected to fail compile; if it
                compiles, correctness will reveal the wrong-data symptom)
  v2_dual_l1  : two independent L1 buffers
  ref_single_copy : loop2 reuses A_l1 without a second copy (differently
                sourced by construction; latency reference only, its O2 is
                NOT checked against the dual-data golden)
"""

import importlib
import json
import os
import sys
import time

import torch
import torch_npu  # noqa: F401

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.abspath(os.path.join(HERE, "..", "source"))
sys.path.insert(0, SRC)
LOG = os.path.abspath(os.path.join(HERE, "..", "precision_logs"))
os.makedirs(LOG, exist_ok=True)


def golden(A1, A2, X, Y):
    BS = 64
    A1f, A2f = A1.float(), A2.float()
    res = []
    for i in range(2):
        sl = slice(i * BS, (i + 1) * BS)
        res.append(A1f[0, sl] @ X[0, sl])
        res.append(A2f[0, sl] @ Y[0, sl])
    return res  # g_o1_b0, g_o2_b0, g_o1_b1, g_o2_b1


def check_precision(act, gold):
    a = act.detach().cpu().float()
    g = gold
    abs_err = (a - g).abs()
    ratio = (abs_err <= (2**-10 + 2**-6 * g.abs())).float().mean().item()
    return ratio, abs_err.max().item()


def do_latency(mod, args, warmup=20, rep=50):
    def fn():
        return mod.run(*args)

    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    ss = [torch.npu.Event(enable_timing=True) for _ in range(rep)]
    ee = [torch.npu.Event(enable_timing=True) for _ in range(rep)]
    for i in range(rep):
        ss[i].record()
        fn()
        ee[i].record()
    torch.npu.synchronize()
    times = [s.elapsed_time(e) * 1000.0 for s, e in zip(ss, ee)]
    return times


def main():
    B, S, N = 1, 128, 64
    torch.manual_seed(103)
    A1 = torch.randn(B, S, N).to(torch.bfloat16)
    A2 = torch.randn(B, S, N).to(torch.bfloat16)
    X = torch.randn(B, S, N, dtype=torch.float32)
    Y = torch.randn(B, S, N, dtype=torch.float32)
    golds = golden(A1, A2, X, Y)

    args_npu = (A1.npu(), A2.npu(), X.npu(), Y.npu())
    report = {}

    for name, check_o2 in [("repro_v1_same_l1", True),
                           ("repro_v2_dual_l1", True),
                           ("repro_ref_single_copy", False)]:
        entry = {}
        try:
            mod = importlib.import_module(name)
            t0 = time.time()
            _, _, _, _, O1, O2 = mod.run(B, S, N)
            torch.npu.synchronize()
            entry["compile_and_first_run_ms"] = round((time.time() - t0) * 1000.0, 1)
            o1 = O1.detach().cpu().float()
            o2 = O2.detach().cpu().float()
            rows = []
            for i in range(2):
                sl = slice(i * 64, (i + 1) * 64)
                r1, m1 = check_precision(o1[0, sl], golds[2 * i])
                if check_o2:
                    r2, m2 = check_precision(o2[0, sl], golds[2 * i + 1])
                else:
                    r2, m2 = None, None
                rows.append({"block": i, "o1_ratio": round(r1, 6), "o1_maxabs": m1,
                             "o2_ratio": (round(r2, 6) if r2 is not None else None),
                             "o2_maxabs": m2})
            ok = all(r["o1_ratio"] == 1.0 for r in rows) and (
                not check_o2 or all(r["o2_ratio"] == 1.0 for r in rows))
            entry["correctness"] = {"ok": ok, "blocks": rows}
            times = do_latency(mod, args_npu)
            entry["latency_us"] = {"mean": round(sum(times) / len(times), 2),
                                   "min": round(min(times), 2),
                                   "max": round(max(times), 2),
                                   "times": [round(t, 2) for t in times]}
            print(f"[{name}] ok={ok} latency_mean={entry['latency_us']['mean']}")
        except Exception as e:  # noqa: BLE001
            entry["error"] = f"{type(e).__name__}: {str(e)[:400]}"
            print(f"[{name}] ERROR {entry['error']}")
        report[name] = entry

    with open(os.path.join(LOG, "duall1_results.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1)[:1500])


if __name__ == "__main__":
    main()