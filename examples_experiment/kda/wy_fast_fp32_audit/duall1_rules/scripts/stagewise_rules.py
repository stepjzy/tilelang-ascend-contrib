"""Stage-wise TIR export for one duall1_rules case (kwargs-driven factory).

The duall1_rules module selects the transfer shape at parser time (case is a
closure over the prim_func). Here we build the kernel per case by replicating
the same 5-way selection (identical to source/duall1_rules.py), intercepting
tilelang.jit.compile to capture the PrimFunc before compilation, replaying
LowerAndLegalize -> PlanAndUpdate -> CrossCorePipeline -> CombineCV via
public APIs, then letting the original compile run unchanged (preserving the
original failure). Usage:

  python stagewise_rules.py <case_name> <out_dir>
"""

import importlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "source")))

import torch  # noqa: E402
import torch_npu  # noqa: E402
import tilelang  # noqa: E402
from tilelang import language as T  # noqa: E402

jit_module = importlib.import_module("tilelang.jit")
from tilelang import transform as tltr  # noqa: E402
from tilelang.engine import phase as ph  # noqa: E402
import duall1_rules as R  # noqa: E402

tvm = tilelang.tvm
tir = tvm.tir
os.environ.setdefault("TL_PLATFORM", "A2")


def dump_ir(mod, path):
    with open(path, "w") as f:
        f.write(mod.script())


def main():
    case = sys.argv[1]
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
            return orig_compile(program_result, **kw)
        except Exception as e:  # noqa: BLE001
            w("ORIG_COMPILE_FAIL: " + (str(e).splitlines()[-1] if str(e) else type(e).__name__))
            raise

    jit_module.compile = interceptor
    kern = R.build_kernel(case)
    w("ORIG_COMPILE_OK")
    src = kern.get_kernel_source()
    with open(os.path.join(out_dir, "kernel_source.cc"), "w") as f:
        f.write(src)
    w(f"GEN_SRC {len(src)}")
    log.close()


if __name__ == "__main__":
    main()