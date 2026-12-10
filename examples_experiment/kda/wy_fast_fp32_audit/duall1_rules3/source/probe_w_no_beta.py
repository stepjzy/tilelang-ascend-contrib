"""variant_w_no_beta probe: beta is forced to 1 in both kernel (fill) and golden
input. Three shapes, one run each is enough for the bridge question."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "source")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts")))
import tilelang
tilelang.cache.clear_cache()
import torch, torch_npu
from test_wy_fast_harness import make_fwd_inputs, wy_fast_fwd_ref
import variant_w_no_beta as m
shapes = [(1, 8192, 64, 128, 128), (1, 128, 1, 128, 128), (2, 256, 2, 32, 64)]
all_ok = True
for (B, S, H, DK, DV) in shapes:
    npu_in, cpu_in = make_fwd_inputs(B, S, H, DK, DV, 64, 101)
    k, v, beta, gk, A = cpu_in
    beta1 = torch.ones_like(beta)
    n1 = (npu_in[0], npu_in[1], beta1.npu(), npu_in[3], npu_in[4])
    gw, gu, gkg = wy_fast_fwd_ref(k, v, beta1, gk, A)
    w, u, kg = m.wy_fast(*n1)
    torch.npu.synchronize()
    a = w.detach().cpu().float()
    g = gw.float()
    err = (a - g).abs()
    tol = 2**-10 + 2**-6 * g.abs()
    ratio = (err <= tol).float().mean().item()
    ok = ratio == 1.0
    all_ok &= ok
    print(f"shape={B,S,H,DK,DV} w ratio={ratio:.6f} max_abs={err.max().item():.4e} PASS={ok}")
print("NO_BETA_RESULT=", "PASS" if all_ok else "FAIL")
sys.exit(0 if all_ok else 2)
