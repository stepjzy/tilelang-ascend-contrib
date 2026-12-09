"""fp32ge stability & pass-config probe.

1. Compile the AUTO_CV_SYNC=True fp32ge variant 3x in fresh processes:
   expect the identical CombineCV mismatch every time (rules out flakiness).
2. Compile+run the AUTO_CV_SYNC=False fp32ge variant 3x in fresh processes:
   report compile result and (if compiled) precision on l0_small.
"""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

SMOKE_TMPL = """
import sys
sys.path.insert(0, "{here}")
import torch
import torch_npu
from test_wy_fast import check_precision, make_fwd_inputs, wy_fast_fwd_ref
import {mod} as m
try:
    npu_in, cpu_in = make_fwd_inputs(2, 256, 2, 32, 64, 64, 103)
    k, v, beta, gk, A = cpu_in
    w, u, kg = m.wy_fast(*npu_in)
    torch.npu.synchronize()
    gw, gu, gkg = wy_fast_fwd_ref(k, v, beta, gk, A)
    res = [check_precision(w, gw, "bfloat16"), check_precision(u, gu, "bfloat16"),
           check_precision(kg, gkg, "bfloat16")]
    ok = all(r[0] for r in res)
    detail = " ".join("ratio=%.4f" % r[1] for r in res)
    print("COMPILE_OK PRECISION_%s %s" % ("PASS" if ok else "FAIL", detail))
except Exception as e:
    msg = str(e)
    key = msg.splitlines()[-1] if msg else ""
    print("COMPILE_OR_RUN_FAIL %s :: %s" % (type(e).__name__, key[-200:]))
"""


def run(mod, rounds):
    for i in range(rounds):
        code = SMOKE_TMPL.format(here=HERE, mod=mod)
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        tail = (r.stdout or r.stderr or "").strip().splitlines()
        print(f"[{mod} round{i}] exit={r.returncode} :: {tail[-1] if tail else 'NO OUTPUT'}")


def main():
    print("=== cv_sync=True (expect identical mismatch 3x) ===")
    run("wy_fast_fp32ge", 3)
    print("=== cv_sync=False (compile + precision probe 3x) ===")
    run("wy_fast_fp32ge_nocvsync", 3)


if __name__ == "__main__":
    main()