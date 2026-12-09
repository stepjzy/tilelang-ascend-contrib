"""wy_fast Flash-run benchmark entry (device-side do_bench equivalent).

Timing contract mirrors the frozen upstream ref_gpu/test_utils_kda.py do_bench:
NPU events, warmup=20 calls, rep=10 timed calls, mean of event deltas;
device-side only (no tensor-construction / H2D-D2H / first-JIT inside the
timed loop). The variant module (`wy_fast.py` under --variant dir) is
imported via sys.path so a candidate under test is always the local file.

Modes:
  bench   : do_bench-equivalent measurement of fn = wy_fast(...)
  source  : dump kernel source head + resolved runtime kernel name(s)
  host    : host-side wall time of one wy_fast() call (no sync), for the
            host-dispatch floor account (JIT factory + wrapper dispatch)
"""

import argparse
import json
import os
import sys
import time

import torch
import torch_npu  # noqa: F401

RUN_DIR = os.path.dirname(os.path.abspath(__file__))


def load_variant(variant):
    vdir = os.path.join(RUN_DIR, variant)
    if not os.path.isdir(vdir):
        raise SystemExit(f"variant dir not found: {vdir}")
    sys.path.insert(0, vdir)
    import wy_fast  # noqa: F401
    return wy_fast, vdir


def make_inputs(B, S, H, DK, DV, chunk, seed=101):
    torch.manual_seed(seed)
    k = torch.randn(B, S, H, DK).to(torch.bfloat16).npu()
    v = torch.randn(B, S, H, DV).to(torch.bfloat16).npu()
    beta = torch.randn(B, S, H).to(torch.bfloat16).npu()
    gk = torch.randn(B, S, H, DK, dtype=torch.float32).npu()
    A = torch.randn(B, S, H, chunk).to(torch.bfloat16).npu()
    return k, v, beta, gk, A


def bench(fn, warmup, rep):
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
    times_ms = [s.elapsed_time(e) for s, e in zip(starts, ends)]
    return times_ms, sum(times_ms) / len(times_ms)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["bench", "source", "host", "probe"],
                    default="bench")
    ap.add_argument("--variant", default="working",
                    help="baseline | working | candidates/Cx")
    ap.add_argument("--B", type=int, default=1)
    ap.add_argument("--S", type=int, default=8192)
    ap.add_argument("--H", type=int, default=64)
    ap.add_argument("--DK", type=int, default=128)
    ap.add_argument("--DV", type=int, default=128)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--rep", type=int, default=10)
    ap.add_argument("--out", default=None, help="write JSON result to file")
    args = ap.parse_args()

    B, S, H, DK, DV, chunk = args.B, args.S, args.H, args.DK, args.DV, args.chunk
    wy_fast, vdir = load_variant(args.variant)
    result = {"variant": args.variant, "variant_dir": vdir}
    k, v, beta, gk, A = make_inputs(B, S, H, DK, DV, chunk)

    def fn():
        return wy_fast.wy_fast(k, v, beta, gk, A, chunk_size=chunk)

    t0 = time.time()
    # one correctness run first (also triggers JIT if cache was cleared)
    w, u, kg = fn()
    torch.npu.synchronize()
    result["first_call_shapes_ok"] = (
        tuple(t.shape for t in (w, u, kg))
        == ((B, S, H, DK), (B, S, H, DV), (B, S, H, DK))
    )
    result["first_call_incl_jit_ms"] = round((time.time() - t0) * 1000.0, 2)

    if args.mode == "bench":
        times_ms, mean_ms = bench(fn, args.warmup, args.rep)
        result["times_us"] = [round(t * 1000.0, 1) for t in times_ms]
        result["mean_us"] = round(mean_ms * 1000.0, 1)
    elif args.mode == "source":
        kern = wy_fast.wy_fast_fwd(B, S, H, DK, DV, chunk)
        try:
            src = kern.get_kernel_source()
        except Exception as e:  # noqa: BLE001
            src = f"<get_kernel_source failed: {e}>"
        for attr in ("kernel_lib_path", "artifact_path", "lib_path"):
            if hasattr(kern, attr):
                result["kernel_" + attr] = str(getattr(kern, attr))
        lines = src.splitlines()
        result["n_lines"] = len(lines)
        result["head_lines"] = lines[:20]
        result["global_decls"] = [ln for ln in lines if "__global__" in ln][:6]
    elif args.mode == "host":
        # host-side dispatch wall time: no device sync inside
        ns = []
        for _ in range(30):
            t1 = time.perf_counter_ns()
            fn()
            t2 = time.perf_counter_ns()
            ns.append(t2 - t1)
        torch.npu.synchronize()
        result["host_dispatch_us"] = {
            "mean": round(sum(ns) / len(ns) / 1000.0, 1),
            "min": round(min(ns) / 1000.0, 1),
            "max": round(max(ns) / 1000.0, 1),
        }
    elif args.mode == "probe":
        # fixed 6 launches: msprof op --warm-up=5 --launch-count=1 captures the 6th
        for _ in range(6):
            fn()
        torch.npu.synchronize()
        result["probe_launches"] = 6

    print(json.dumps(result, indent=1, ensure_ascii=False))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()