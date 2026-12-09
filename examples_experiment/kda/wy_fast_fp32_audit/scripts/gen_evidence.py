"""Gen wy_fast fp32-audit evidence artifacts on the NPU (no source edits).

Collects, using ONLY the existing experiment files as they were run before:
  A. 7 independent compile-failure logs for the full fp32 variant
     (fresh python process each, uncaptured exception -> real exit code,
      full stdout/stderr)
  B. full compile logs + generated AscendC kernel source via
     get_kernel_source() for the two single-loop fp32 variants and the
     bf16 hi/lo baseline
  C. pre-CombineCV TIR dumps for all five variants (manual pass chain cut
     right before CombineCV; for the both-fp32 and sync-off variants the
     dump stops there, which is expected)
  D. environment version info (CANN / driver / firmware / torch / python /
     tilelang commit)
  E. re-run precision smoke (small + bench shapes) for u-only / wkg-only
     (unchanged variants; output saved verbatim)

Output dir: fp32_audit_artifacts/ (all files written with plain redirection;
no filtering or truncation).
"""

import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "fp32_audit_artifacts")
for sub in ("compile_both", "compile_ok", "ir", "generated_cpp", "env", "smoke"):
    os.makedirs(os.path.join(OUT, sub), exist_ok=True)

sys.path.insert(0, HERE)

COMPILE_FAIL_CODE = """
import sys
sys.path.insert(0, {here!r})
import torch
import torch_npu
import {mod} as m
from test_wy_fast import make_fwd_inputs
npu_in, _ = make_fwd_inputs(2, 256, 2, 32, 64, 64, 103)
m.wy_fast(*npu_in)
print("COMPILE_UNEXPECTED_OK")
"""

SMOKE_CODE = """
import sys
sys.path.insert(0, {here!r})
import torch
import torch_npu
from test_wy_fast import check_precision, make_fwd_inputs, wy_fast_fwd_ref
import {mod} as m
for (B, S, H, DK, DV, seed) in [(2, 256, 2, 32, 64, 103), (1, 8192, 64, 128, 128, 101)]:
    npu_in, cpu_in = make_fwd_inputs(B, S, H, DK, DV, 64, seed)
    k, v, beta, gk, A = cpu_in
    w, u, kg = m.wy_fast(*npu_in)
    torch.npu.synchronize()
    gw, gu, gkg = wy_fast_fwd_ref(k, v, beta, gk, A)
    res = [check_precision(w, gw, "bfloat16"), check_precision(u, gu, "bfloat16"),
           check_precision(kg, gkg, "bfloat16")]
    print("SHAPE", (B, S, H, DK, DV), "ok=", [r[0] for r in res],
          "ratio=", [round(r[1], 6) for r in res],
          "max_abs=", [r[2] for r in res])
"""

GENSRC_CODE = """
import sys
sys.path.insert(0, {here!r})
import {mod} as m
kern = m.wy_fast_fwd(1, 8192, 64, 128, 128, 64)
src = kern.get_kernel_source()
open({out!r}, "w").write(src)
print("GENSRC_BYTES", len(src))
"""


def run_capture(name, code, out_path_base, expect_fail=False):
    sout = open(out_path_base + ".stdout.log", "w")
    serr = open(out_path_base + ".stderr.log", "w")
    r = subprocess.run([sys.executable, "-c", code], stdout=sout,
                       stderr=serr, text=True, timeout=1800)
    sout.close()
    serr.close()
    with open(out_path_base + ".exit", "w") as f:
        f.write(str(r.returncode) + "\n")
    print(f"[{name}] exit={r.returncode} expect_fail={expect_fail}")
    return r.returncode


def main():
    print("=== A. 7 independent compile failures (both-fp32) ===")
    for i in range(1, 8):
        base = os.path.join(OUT, "compile_both", f"compile_both_fp32_attempt_{i:02d}")
        run_capture(f"both_attempt{i}", COMPILE_FAIL_CODE.format(
            here=HERE, mod="wy_fast_fp32ge"), base, expect_fail=True)

    print("=== B. compile-ok logs + generated C++ ===")
    for name, mod in (("baseline_bf16_hilo", "wy_fast"),
                      ("fp32_u_only", "wy_fast_fp32ge_u"),
                      ("fp32_wkg_only", "wy_fast_fp32ge_k")):
        base = os.path.join(OUT, "compile_ok", name)
        run_capture(name, GENSRC_CODE.format(
            here=HERE, mod=mod,
            out=os.path.join(OUT, "generated_cpp", name + "_kernel_source.cc")), base)

    print("=== C. pre-CombineCV TIR dumps ===")
    d = os.path.join(OUT, "ir")
    precode_path = os.path.join(HERE, "gen_evidence_tir.py")
    for name, mod in (("baseline_bf16_hilo", "wy_fast"),
                      ("fp32_u_only", "wy_fast_fp32ge_u"),
                      ("fp32_wkg_only", "wy_fast_fp32ge_k"),
                      ("fp32_both", "wy_fast_fp32ge"),
                      ("fp32_sync_off", "wy_fast_fp32ge_nocvsync")):
        r = subprocess.run([sys.executable, precode_path, mod,
                            os.path.join(d, f"pre_combinecv_{name}.tir")],
                           capture_output=True, text=True, timeout=1800)
        with open(os.path.join(d, f"pre_combinecv_{name}.log"), "w") as f:
            f.write((r.stdout or "") + (r.stderr or ""))
        print(f"[tir {name}] exit={r.returncode}")

    print("=== D. environment info ===")
    env_path = os.path.join(OUT, "env", "env_info.txt")
    with open(env_path, "w") as f:
        for cmd in [
            "python3 -V",
            "python3 -c 'import torch; print(torch.__version__)'",
            "python3 -c 'import torch_npu; print(torch_npu.__version__)'",
            "python3 -c 'import tilelang; print(tilelang.__version__)'",
            "npu-smi info -t board -i 0 2>/dev/null || npu-smi info 2>/dev/null | head -30",
            "ls /usr/local/Ascend/ascend-toolkit/ 2>/dev/null",
            "cat /usr/local/Ascend/ascend-toolkit/latest/*/ascend_toolkit_install.info 2>/dev/null | head -8",
            "cat /usr/local/Ascend/driver/version.info 2>/dev/null",
            "echo CATLASS:",
            "python3 -c 'import tilelang, os; p=os.path.join(os.path.dirname(tilelang.__file__)); print(p)'",
            "env | grep -E 'ASCEND|CANN|LD_LIBRARY|PYTHONPATH' | sort",
        ]:
            r = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True)
            f.write(f"$ {cmd}\n{r.stdout}{(r.stderr or '').strip()}\n\n")
    print("env collected")

    print("=== E. precision smoke re-run (u-only / wkg-only) ===")
    for name, mod in (("fp32_u_only", "wy_fast_fp32ge_u"),
                      ("fp32_wkg_only", "wy_fast_fp32ge_k")):
        base = os.path.join(OUT, "smoke", name)
        run_capture(name, SMOKE_CODE.format(here=HERE, mod=mod), base)

    print("ALL_DONE")


if __name__ == "__main__":
    main()