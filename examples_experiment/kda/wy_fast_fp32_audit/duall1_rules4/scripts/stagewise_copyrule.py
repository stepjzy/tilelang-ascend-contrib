"""Stage-wise TIR export + generated C++ for one copy-rule mode.

Reuses the public-API replay (LowerAndLegalize -> PlanAndUpdate ->
CrossCorePipeline -> CombineCV) with the pass-config capture; the original
compile then runs unchanged. Mode via WY_COPY_CASE.

Usage: WY_COPY_CASE=<mode> python stagewise_copyrule.py <out_dir>
"""

import importlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "source")))

import tilelang  # noqa: E402

jit_module = importlib.import_module("tilelang.jit")
from tilelang import transform as tltr  # noqa: E402
from tilelang.engine import phase as ph  # noqa: E402

tvm = tilelang.tvm
tir = tvm.tir
os.environ.setdefault("TL_PLATFORM", "A2")


def dump_ir(mod, path):
    with open(path, "w") as f:
        f.write(mod.script())


def main():
    case = os.environ.get("WY_COPY_CASE", "baseline")
    out_dir = sys.argv[1]
    os.makedirs(out_dir, exist_ok=True)
    log = open(os.path.join(out_dir, "stagewise.log"), "w")

    def w(line):
        print(line)
        log.write(line + "\n")
        log.flush()

    orig_compile = jit_module.compile
    target = tvm.target.Target({"kind": "llvm", "model": "ascendc"})
    cfg = {}

    import copy_rule_probe as m  # noqa: E402

    def interceptor(program_result, **kw):
        nonlocal cfg
        cfg = dict(kw.get("pass_configs") or {})
        w(f"interceptor: prim_func captured; pass_configs={sorted(cfg.keys())}")
        dump_ir(tvm.IRModule({"main": program_result.with_attr("global_symbol", "main")}),
                os.path.join(out_dir, "stage0_in.tir"))
        try:
            irmod = tvm.IRModule({"main": program_result.with_attr("global_symbol", "main")})
            for _g, f in irmod.functions_items():
                irmod[_g] = f.with_attr("npu_platform", "A2")
            w("stage1: LowerAndLegalize ...")
            with tvm.transform.PassContext(opt_level=3, config=cfg):
                irmod = ph.LowerAndLegalize(irmod, target)
            dump_ir(irmod, os.path.join(out_dir, "stage1_lower_legalize.tir"))
            w("stage2: PlanAndUpdateBufferAllocationLocation (1st) ...")
            with tvm.transform.PassContext(opt_level=3, config=cfg):
                irmod = tir.transform.PlanAndUpdateBufferAllocationLocation()(irmod)
            dump_ir(irmod, os.path.join(out_dir, "stage2_plan_update.tir"))
            w("stage3: CrossCorePipeline ...")
            with tvm.transform.PassContext(opt_level=3, config=cfg):
                irmod = tltr.CrossCorePipeline()(irmod)
            dump_ir(irmod, os.path.join(out_dir, "stage3_cross_core_pipeline.tir"))
            w("stage4: CombineCV ...")
            with tvm.transform.PassContext(opt_level=3, config=cfg):
                irmod = tltr.CombineCV()(irmod)
            dump_ir(irmod, os.path.join(out_dir, "stage4_combinecv.tir"))
            w("stage4: CombineCV OK")
        except Exception as e:  # noqa: BLE001
            msg = f"{type(e).__name__}: {e}"
            w("STAGE_FAIL: " + (msg.splitlines()[-1] if msg else msg))
            with open(os.path.join(out_dir, "stage_failure.log"), "w") as f:
                f.write(msg + "\n")
        try:
            kern = orig_compile(program_result, **kw)
            src = kern.get_kernel_source()
            with open(os.path.join(out_dir, "kernel_source.cc"), "w") as f:
                f.write(src)
            w(f"GEN_SRC {len(src)}")
            return kern
        except Exception as e:  # noqa: BLE001
            w("ORIG_COMPILE_FAIL: " + (str(e).splitlines()[-1] if str(e) else type(e).__name__))
            raise

    jit_module.compile = interceptor
    kern = m.wy_fast_fwd(1, 128, 1, 128, 128, 64)
    w("ORIG_COMPILE_OK")
    log.close()


if __name__ == "__main__":
    main()