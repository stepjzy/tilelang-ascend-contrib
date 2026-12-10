"""Independent PyTorch Autograd verification for wy_fast_bwd.

Builds the REAL forward computation graph (WY representation forward pass),
then uses torch.autograd.grad as the independent reference. The kernel's five
gradient formulas are never reused as the reference; every reference gradient
comes from the forward graph itself.

Kernel output vs. autograd gradient mapping (upstream FLA prepare_wy_repr_bwd
semantics, verified per chunk per head):
  dk2  = dL/dk (direct path) + dk (externally provided partial gradient):
         kernel dk2 - dk must equal autograd dL/dk.
  dv   = dL/dv (direct path; v does not enter the A_raw chain).
  dbeta = dL/dbeta (direct contributions only; the indirect path through
         A_raw belongs to the upstream intra-chunk kernel, not this operator).
  dg2  = dL/dgk / ln2 + dg: gk lives in log2 space in this operator (the
         upstream forward multiplies the natural-log gate by RCP_LN2 before
         chunk cumsum, and converts dg back with RCP_LN2 at the boundary), so
         kernel (dg2 - dg) * ln2 must equal autograd dL/dgk.
  dA   = gradient w.r.t. the ORIGINAL triangular matrix A_raw (not w.r.t. A):
         dL/dA_raw = -(A^T S A^T) restricted to the strict lower triangle,
         S = dL/dA = dw@K_bg^T + du@V_b^T. The kernel evaluates
         -tril(A^T tril(S) A^T); the difference from the strict gradient is
         exactly -tril(A^T triu(S) A^T) and is quantified per case.

Level 1: treat A as a leaf. Forwards: w = A @ (k*beta*2^gk), u = A @ (v*beta),
L = sum(w*dw) + sum(u*du); compares the four gradient outputs above.
Level 2: parameterize the true A chain. A_raw(i,j) = beta_i * sum_d
k_id * k_jd * 2^(gk_id - gk_jd) (strict lower); A = inv(I + A_raw), fp64.
Level 2 compares kernel dA against dL/dA_raw and quantifies the difference
term -tril(A^T triu(S) A^T).

Usage: python verify_autograd.py [--cases l1|l2|all]
"""

import argparse
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wy_fast_bwd import wy_fast_bwd  # noqa: E402

LN2 = math.log(2.0)
DT = torch.float64


def _chunk_views(x, chunk):
    B, S, H = x.shape[0], x.shape[1], x.shape[2]
    C = S // chunk
    return x.view(B, C, chunk, H, -1)


def _to_bhc(x, chunk):
    return _chunk_views(x, chunk).permute(0, 3, 1, 2, 4)  # B,H,C,BS,...


def _to_bhc_3(x, chunk):
    B, S, H = x.shape[0], x.shape[1], x.shape[2]
    C = S // chunk
    return x.view(B, C, chunk, H).permute(0, 3, 1, 2)  # B,H,C,BS


def _report(name, act, ref):
    """Compare fp32 kernel output against fp64 autograd reference.

    The kernel computes in fp32 while the reference is fp64, so per-element
    tolerance is atol=1e-4 + rtol=1e-3*|ref| (fp32 accumulation scale).
    A true math error produces O(1)-scale deviations and fails decisively.
    """
    act = act.detach().cpu().double()
    ref = ref.detach().cpu().double()
    abs_err = (act - ref).abs()
    max_abs = abs_err.max().item()
    denom = ref.abs() + 1e-30
    rel = (abs_err / denom).max().item()
    ref_mean_abs = ref.abs().mean().item()
    tol = 1e-4 + 1e-3 * ref.abs()
    matched = (abs_err <= tol).float().mean().item()
    passed = matched >= 0.999 and max_abs < 1e-2
    print(
        f"  [{name}] max_abs={max_abs:.3e} max_rel={rel:.3e} ref_mean_abs={ref_mean_abs:.3e} "
        f"matched={matched:.4f} -> {'PASS' if passed else 'FAIL'}"
    )
    return passed


def _make_real_A(k, beta, gk, chunk):
    """Real-forward A from the FLA definition (fp64, per chunk per head).

    A_raw = strict_tril(beta_i * sum_d k_id * k_jd * 2^(gk_id - gk_jd)),
    A = (I + A_raw)^{-1}. Uses the same construction as the delivered test
    suite so kernel and reference always share the same A values.
    """
    B, S, H = k.shape[:3]
    DK = k.shape[-1]
    C = S // chunk
    BS = chunk
    kc = k.double().view(B, C, BS, H, DK).permute(0, 3, 1, 2, 4)  # B,H,C,BS,DK
    bc = beta.double().view(B, C, BS, H).permute(0, 3, 1, 2)  # B,H,C,BS
    gc = gk.double().view(B, C, BS, H, DK).permute(0, 3, 1, 2, 4)
    A_raw = (kc * torch.exp2(gc)) @ (kc * torch.exp2(-gc)).transpose(-1, -2)
    row = torch.arange(BS)
    mask = (row[:, None] > row[None, :]).to(torch.float64)
    A_raw = A_raw * bc.unsqueeze(-1) * mask
    eye = torch.eye(BS, dtype=torch.float64)
    A = torch.linalg.inv(eye + A_raw)
    A = A.permute(0, 2, 3, 1, 4).reshape(B, S, H, BS).contiguous().float()
    return A


def _kernel_call(k64, v64, beta64, gk64, A64, dw, du, dk_in, dg_in, chunk):
    dA, dk2, dv, dbeta, dg2 = wy_fast_bwd(
        k64.detach().float().npu(),
        v64.detach().float().npu(),
        beta64.detach().float().npu(),
        gk64.detach().float().npu(),
        A64.detach().float().npu(),
        dw.float().npu(),
        du.float().npu(),
        dk_in.float().npu(),
        dg_in.float().npu(),
        chunk_size=chunk,
    )
    return dA.cpu().double(), dk2.cpu().double(), dv.cpu().double(), dbeta.cpu().double(), dg2.cpu().double()


def _run_level1(B, S, H, DK, DV, chunk, seed, scale):
    torch.manual_seed(seed)
    k_raw = torch.randn(B, S, H, DK, dtype=DT)
    k64 = (k_raw / (k_raw.norm(dim=-1, keepdim=True) + 1e-6) * scale).requires_grad_()
    v64 = (torch.randn(B, S, H, DV, dtype=DT) * scale).requires_grad_()
    beta64 = (torch.rand(B, S, H, dtype=DT) * 0.1 * scale).requires_grad_()
    g = torch.rand(B, S, H, DK, dtype=DT) * 0.25
    gk64 = (-torch.cumsum(g.view(B, S // chunk, chunk, H, DK), dim=2).view(B, S, H, DK)).requires_grad_()
    # A values come from the real forward construction; it is detached here
    # and treated as a LEAF for the Level-1 gradient comparison (dL/dA).
    A64 = _make_real_A(k64.detach(), beta64.detach(), gk64.detach(), chunk).double().requires_grad_()
    dw = torch.randn(B, S, H, DK, dtype=DT)
    du = torch.randn(B, S, H, DV, dtype=DT)
    dk_in = torch.randn(B, S, H, DK, dtype=DT)
    dg_in = torch.randn(B, S, H, DK, dtype=DT)

    kc = _to_bhc(k64, chunk)
    vc = _to_bhc(v64, chunk)
    bc = _to_bhc_3(beta64, chunk)
    gc = _to_bhc(gk64, chunk)
    Ac = _to_bhc(A64, chunk)
    dwc = _to_bhc(dw, chunk)
    duc = _to_bhc(du, chunk)

    K_bg = kc * bc.unsqueeze(-1) * torch.exp2(gc)
    V_b = vc * bc.unsqueeze(-1)
    w = Ac @ K_bg
    u = Ac @ V_b
    L = (w * dwc).sum() + (u * duc).sum()
    g_k, g_v, g_b, g_g, g_A = torch.autograd.grad(L, [k64, v64, beta64, gk64, A64])

    dA, dk2, dv, dbeta, dg2 = _kernel_call(k64, v64, beta64, gk64, A64, dw, du, dk_in, dg_in, chunk)

    print(f"Level1 B={B} S={S} H={H} DK={DK} DV={DV} chunk={chunk} seed={seed} scale={scale}")
    ok = True
    ok &= _report("dk2-dk vs dL/dk", (dk2 - dk_in).view_as(g_k), g_k)
    ok &= _report("dv vs dL/dv", dv.view_as(g_v), g_v)
    ok &= _report("dbeta vs dL/dbeta", dbeta.view_as(g_b), g_b)
    ok &= _report("(dg2-dg)*ln2 vs dL/dgk", ((dg2 - dg_in) * LN2).view_as(g_g), g_g)
    return ok


def _run_level2(B, S, H, DK, DV, chunk, seed, scale):
    torch.manual_seed(seed)
    # row-normalized keys, small positive beta and a chunk-monotonic-decreasing
    # gate keep ||A_raw|| < 1 so that (I + A_raw)^{-1} stays well-conditioned
    # (the upstream forward solve_tril assumes a well-conditioned A_raw)
    k_raw = torch.randn(B, S, H, DK, dtype=DT)
    k64 = (k_raw / (k_raw.norm(dim=-1, keepdim=True) + 1e-6) * scale).requires_grad_()
    v64 = (torch.randn(B, S, H, DV, dtype=DT) * scale).requires_grad_()
    beta64 = (torch.rand(B, S, H, dtype=DT) * 0.1 * scale).requires_grad_()
    g = torch.rand(B, S, H, DK, dtype=DT) * 0.25
    gk64 = (-torch.cumsum(g.view(B, S // chunk, chunk, H, DK), dim=2).view(B, S, H, DK)).requires_grad_()
    dw = torch.randn(B, S, H, DK, dtype=DT)
    du = torch.randn(B, S, H, DV, dtype=DT)
    dk_in = torch.randn(B, S, H, DK, dtype=DT)
    dg_in = torch.randn(B, S, H, DK, dtype=DT)

    kc = _to_bhc(k64, chunk)
    vc = _to_bhc(v64, chunk)
    bc = _to_bhc_3(beta64, chunk)
    gc = _to_bhc(gk64, chunk)
    dwc = _to_bhc(dw, chunk)
    duc = _to_bhc(du, chunk)

    BS = chunk
    row = torch.arange(BS)
    mask = (row[:, None] > row[None, :]).to(DT)
    # A_raw(i,j) = beta_i * sum_d k_id * k_jd * 2^(gk_id - gk_jd)
    A_raw = (kc * torch.exp2(gc)) @ (kc * torch.exp2(-gc)).transpose(-1, -2)
    A_raw = A_raw * bc.unsqueeze(-1) * mask
    eye = torch.eye(BS, dtype=DT)
    A_inv = torch.linalg.inv(eye + A_raw)

    K_bg = kc * bc.unsqueeze(-1) * torch.exp2(gc)
    V_b = vc * bc.unsqueeze(-1)
    w = A_inv @ K_bg
    u = A_inv @ V_b
    L = (w * dwc).sum() + (u * duc).sum()
    g_Araw = torch.autograd.grad(L, A_raw)[0]  # dL/dA_raw (non-leaf)

    A64_in = A_inv.permute(0, 2, 3, 1, 4).reshape(B, S, H, BS).contiguous()
    dA, _, _, _, _ = _kernel_call(k64, v64, beta64, gk64, A64_in, dw, du, dk_in, dg_in, chunk)
    dA = _to_bhc(dA.reshape(B, S, H, BS), chunk)

    # dL/dA_raw chain-rule closed form: -(A^T S A^T) where S = dL/dA
    S_mat = dwc @ K_bg.transpose(-1, -2) + duc @ V_b.transpose(-1, -2)

    print(f"Level2 B={B} S={S} H={H} DK={DK} DV={DV} chunk={chunk} seed={seed} scale={scale}")
    ok = True
    # chain-rule closed form on the FULL matrix (A_raw upper entries vanish in the
    # forward but still carry nonzero gradient; restrict comparisons accordingly)
    strict_full = -(A_inv.transpose(-1, -2) @ S_mat @ A_inv.transpose(-1, -2))
    ok &= _report("autograd dL/dA_raw vs -(A^T S A^T) full", g_Araw, strict_full)
    strict_grad = torch.tril(strict_full, diagonal=-1)
    tril_diff = strict_grad - dA
    S_up = torch.triu(S_mat, diagonal=1)
    diff_pred = -torch.tril(A_inv.transpose(-1, -2) @ S_up @ A_inv.transpose(-1, -2), diagonal=-1)
    ok &= _report("dA diff vs -tril(A^T triu(S) A^T)", tril_diff, diff_pred)
    # DIRECT comparison: autograd gradient itself (no hand formula) restricted
    # to the strict lower triangle vs. the kernel dA output
    g_raw_tril = torch.tril(g_Araw, diagonal=-1)
    direct_diff = g_raw_tril - dA
    ok &= _report("dA direct: tril(dL/dA_raw) - kernel dA == triu-term", direct_diff, diff_pred)
    print(
        f"  [dA direct comparison] kernel_dA max_abs={dA.abs().max().item():.3e}; "
        f"autograd tril(dL/dA_raw) max_abs={g_raw_tril.abs().max().item():.3e}; "
        f"direct diff max_abs={direct_diff.abs().max().item():.3e} "
        f"(rel-to-grad={direct_diff.abs().max().item() / (g_raw_tril.abs().max().item() + 1e-30):.3e})"
    )
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="all", choices=["l1", "l2", "all"])
    args = ap.parse_args()

    all_ok = True
    if args.cases in ("l1", "all"):
        l1_configs = [
            (1, 128, 2, 64, 64, 64, 0, 1.0),
            (1, 128, 2, 64, 64, 32, 1, 0.3),
            (1, 256, 8, 32, 32, 64, 2, 1.0),
            (1, 256, 5, 96, 96, 64, 3, 1.5),
            (2, 384, 9, 128, 64, 64, 4, 2.0),
            (1, 512, 1, 128, 128, 64, 5, 4.0),
        ]
        for cfg in l1_configs:
            try:
                all_ok &= _run_level1(*cfg)
            except Exception as e:  # noqa: BLE001
                print(f"  Level1 cfg {cfg} exception: {e}")
                all_ok = False
    if args.cases in ("l2", "all"):
        l2_configs = [
            (1, 128, 2, 64, 64, 64, 10, 1.0),
            (1, 128, 4, 32, 32, 32, 11, 0.5),
            (1, 192, 3, 128, 128, 64, 12, 2.0),
        ]
        for cfg in l2_configs:
            try:
                all_ok &= _run_level2(*cfg)
            except Exception as e:  # noqa: BLE001
                print(f"  Level2 cfg {cfg} exception: {e}")
                all_ok = False
    print("AUTOGRAD_VERIFY", "PASS" if all_ok else "FAIL")


if __name__ == "__main__":
    main()
