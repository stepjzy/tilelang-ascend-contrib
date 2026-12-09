"""Forensic IR capture for a variant WITHOUT modifying the experiment file.

Monkey-patches tilelang.jit.compile (public module attribute) so the PrimFunc
produced by the JIT factory is captured before compilation. The original
compile call then proceeds unchanged, preserving the original failure.
Also re-runs the public pass chain up to (not including) CombineCV to dump
the pre-CombineCV TIR.

Usage: python gen_evidence_primfunc.py <module_name> <out_dir>
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import tilelang  # noqa: E402
import importlib  # noqa: E402

jit_module = importlib.import_module("tilelang.jit")

from tilelang import transform as tltr  # noqa: E402
from tilelang.engine import phase as ph  # noqa: E402

tvm = tilelang.tvm
tir = tvm.tir

os.environ.setdefault("TL_PLATFORM", "A2")


def main():
    mod_name = sys.argv[1]
    out_dir = sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    prim_dump = os.path.join(out_dir, mod_name + "_primfunc.tir")
    pre_cv_dump = os.path.join(out_dir, mod_name + "_pre_combinecv.tir")
    chain_log = os.path.join(out_dir, mod_name + "_pass_chain.log")

    orig_compile = jit_module.compile

    def interceptor(program_result, **kw):
        with open(prim_dump, "w") as f:
            f.write(program_result.script())
        try:
            irmod = tvm.IRModule({"main": program_result.with_attr("global_symbol", "main")})
            for _g, f in irmod.functions_items():
                irmod[_g] = f.with_attr("npu_platform", "A2")
            target = tvm.target.Target({"kind": "llvm", "model": "ascendc"})
            cfg = dict(kw.get("pass_configs") or {})
            with tvm.transform.PassContext(opt_level=3, config=cfg):
                irmod = ph.LowerAndLegalize(irmod, target)
                irmod = tir.transform.PlanAndUpdateBufferAllocationLocation()(irmod)
                irmod = tltr.CrossCorePipeline()(irmod)
            with open(pre_cv_dump, "w") as f:
                f.write(irmod.script())
            with open(chain_log, "w") as f:
                f.write("PASS_CHAIN_OK\n")
        except Exception as e:  # noqa: BLE001
            with open(chain_log, "w") as f:
                f.write(f"PASS_CHAIN_FAIL {type(e).__name__}: {e}\n")
        # preserve the original behavior (may raise the original TVMError)
        return orig_compile(program_result, **kw)

    jit_module.compile = interceptor
    mod = __import__(mod_name)
    kern = mod.wy_fast_fwd(1, 8192, 64, 128, 128, 64)
    print("COMPILE_OK", mod_name, "primfunc captured at", prim_dump)


if __name__ == "__main__":
    main()