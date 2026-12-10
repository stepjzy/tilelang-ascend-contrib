"""GRID=1 probe: variant_w at shape (1,64,1,128,128), 3 runs."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "source")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts")))
import tilelang
tilelang.cache.clear_cache()
import torch, torch_npu
from test_wy_fast_harness import make_fwd_inputs, wy_fast_fwd_ref
import variant_w as m
B, S, H, DK, DV = 1, 64, 1, 128, 128
npu_in, cpu_in = make_fwd_inputs(B, S, H, DK, DV, 64, 101)
k, v, beta, gk, A = cpu_in
gw, gu, gkg = wy_fast_fwd_ref(k, v, beta, gk, A)
ok = True
for rep in range(3):
    w, u, kg = m.wy_fast(*npu_in)
    torch.npu.synchronize()
    a = w.detach().cpu().float()
    g = gw.float()
    err = (a - g).abs()
    tol = 2**-10 + 2**-6 * g.abs()
    ratio = (err <= tol).float().mean().item()
    print("rep", rep, "w ratio=", round(ratio, 6), "max_abs=", err.max().item())
    ok &= ratio == 1.0
print("GRID1_PASS=", ok)
sys.exit(0 if ok else 2)
