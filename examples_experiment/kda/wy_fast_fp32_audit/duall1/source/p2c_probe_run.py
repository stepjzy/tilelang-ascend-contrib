import sys
import time

sys.path.insert(0, ".")
import torch
import torch_npu  # noqa: F401

import probe_p2c as m

t0 = time.time()
try:
    O = m.run(1, 128, 64)
    print("P2A RUN OK", [o.shape for o in O], "secs", round(time.time() - t0, 1))
except Exception as e:  # noqa: BLE001
    print("P2A FAIL", type(e).__name__, str(e)[:300])
