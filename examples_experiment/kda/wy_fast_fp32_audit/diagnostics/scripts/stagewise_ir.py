"""Per-stage IR export for the wy_fast fp32 diagnostics (experiment 2).

For one variant module, captures the PrimFunc via monkey-patching the public
`tilelang.jit.compile` module attribute (experiment files and the compiler are
NOT modified), then replays the engine pass order one pass at a time with the
public APIs, dumping IR after each stage:

  stage0_in = raw PrimFunc from the JIT factory
  stage1    = after LowerAndLegalize
  stage2    = after PlanAndUpdateBufferAllocationLocation
  stage3    = after CrossCorePipeline
  stage4    = after CombineCV (success) or failure log (failure)

The original compile call then runs unchanged (for fp32_both it raises the
original TVMError; for compiling variants it succeeds), so the original
behavior is preserved.

Usage: python stagewise_ir.py <module_name> <out_dir>
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "source")))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "source")))

import tilelang  # noqa: E402
import importlib  # noqa: E402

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
    mod_name = sys.argv[1]
    out_dir = sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    log = open(os.path.join(out_dir, "stagewise.log"), "w")

    def w(line):
        print(line)
        log.write(line + "\n")
        log.flush()

    orig_compile = jit_module.compile

    target = tvm.target.Target({"kind": "llvm", "model": "ascendc"})
    cfg = {}

    def interceptor(program_result, **kw):
        nonlocal cfg
        cfg = dict(kw.get("pass_configs") or {})
        w("interceptor: prim_func captured")
        dump_ir(
            tvm.IRModule({"main": program_result.with_attr("global_symbol", "main")}),
            os.path.join(out_dir, "stage0_in.tir"),
        )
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
            w("STAGE_FAIL: " + msg.splitlines()[-1] if msg else "STAGE_FAIL")
            with open(os.path.join(out_dir, "stage_failure.log"), "w") as f:
                f.write(msg + "\n")
        # preserve original behavior
        try:
            return orig_compile(program_result, **kw)
        except Exception as e:  # noqa: BLE001
            w("ORIG_COMPILE_FAIL: " + (str(e).splitlines()[-1] if str(e) else type(e).__name__))
            raise

    jit_module.compile = interceptor
    mod = __import__(mod_name)
    kern = mod.wy_fast_fwd(1, 8192, 64, 128, 128, 64)
    w("ORIG_COMPILE_OK")
    log.close()


if __name__ == "__main__":
    main()