"""Pre-CombineCV TIR dump for a variant (manual pass chain, cut before CombineCV).

Usage: python gen_evidence_tir.py <module_name> <output_file>
Uses only public TileLang/TVM APIs; no compiler source is modified.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import tilelang  # noqa: E402

tvm = tilelang.tvm
tir = tvm.tir

os.environ.setdefault("TL_PLATFORM", "A2")


def main():
    mod_name = sys.argv[1]
    out_path = sys.argv[2]
    mod = __import__(mod_name)

    kern = mod.wy_fast_fwd(1, 8192, 64, 128, 128, 64)
    prim = kern.prim_func
    irmod = tvm.IRModule({"main": prim.with_attr("global_symbol", "main")})
    for _gvar, f in irmod.functions_items():
        irmod[_gvar] = f.with_attr("npu_platform", "A2")

    from tilelang.engine.phase import LowerAndLegalize

    target = tvm.target.Target({"kind": "llvm", "model": "ascendc"})
    cfg = {k: v for k, v in mod.PASS_CONFIGS.items()}
    with tvm.transform.PassContext(opt_level=3, config=cfg):
        irmod = LowerAndLegalize(irmod, target)
        irmod = tir.transform.PlanAndUpdateBufferAllocationLocation()(irmod)
        irmod = tilelang.transform.CrossCorePipeline()(irmod)
        # NOTE: cut here - CombineCV (and its AutoInsertCrossCoreSync) is NOT run.
    with open(out_path, "w") as f:
        f.write(irmod.script())
    print("TIR_WRITTEN", out_path)


if __name__ == "__main__":
    main()