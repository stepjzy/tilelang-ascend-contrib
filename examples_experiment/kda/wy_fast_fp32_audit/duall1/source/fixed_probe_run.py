import sys
import time

sys.path.insert(0, ".")
import torch
import torch_npu  # noqa: F401


def golden(A1, A2, X, Y):
    BS = 64
    A1f, A2f = A1.float(), A2.float()
    res = []
    for i in range(2):
        sl = slice(i * BS, (i + 1) * BS)
        res.append(A1f[0, sl] @ X[0, sl])
        res.append(A2f[0, sl] @ Y[0, sl])
    return res


def chk(act, gold):
    a = act.cpu().float()
    err = (a - gold).abs()
    ratio = (err <= (2**-10 + 2**-6 * gold.abs())).float().mean().item()
    return ratio, err.max().item()


for name in ("repro_v1_fixed", "repro_v2_fixed"):
    m = __import__(name)
    torch.manual_seed(103)
    B, S, N = 1, 128, 64
    A1 = torch.randn(B, S, N).to(torch.bfloat16)
    A2 = torch.randn(B, S, N).to(torch.bfloat16)
    X = torch.randn(B, S, N, dtype=torch.float32)
    Y = torch.randn(B, S, N, dtype=torch.float32)
    g = golden(A1, A2, X, Y)
    t0 = time.time()
    try:
        _, _, _, _, O1, O2 = m.run(B, S, N)
        torch.npu.synchronize()
        o1, o2 = O1.cpu().float(), O2.cpu().float()
        rows = []
        for i in range(2):
            sl = slice(i * 64, (i + 1) * 64)
            r1, m1 = chk(o1[0, sl], g[2 * i])
            r2, m2 = chk(o2[0, sl], g[2 * i + 1])
            rows.append((round(r1, 6), round(m1, 4), round(r2, 6), round(m2, 4)))
        print(name, "RUN_OK secs", round(time.time() - t0, 1), "blocks(o1_r,o1_m,o2_r,o2_m):", rows)
    except Exception as e:  # noqa: BLE001
        print(name, "FAIL", type(e).__name__, str(e)[:200])
