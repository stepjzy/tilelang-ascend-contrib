import sys
import time

sys.path.insert(0, ".")
sys.path.insert(0, "/mnt/workspace/tilelang-ascend/examples_experiment/kda/wy_fast_fp32_audit/duall1/source")
import torch
import torch_npu  # noqa: F401

import probe_p1_single_loop as m

t0 = time.time()
try:
    O = m.run(1, 128, 64)
    print("P1 RUN OK", O.shape, "secs", round(time.time() - t0, 1))
except Exception as e:  # noqa: BLE001
    print("P1 FAIL", type(e).__name__, str(e)[:300])