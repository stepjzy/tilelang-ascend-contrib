"""Layered tests for chunk_bwd_gla_dA: a PyTorch golden model (CPU fp32),
the L0 gate from the design's L0 test plan, L1 functional coverage
(incl. tail/prime shapes, value ranges, non-default params), L2 negative
(illegal inputs must be rejected) and Boundary special values. L0/L1 are
blocking; L2/Boundary are record-only.

Operator semantics per (batch b, head h) chunk c (chunk length BT):
dA[c][t, u] = tril(do @ v^T)[t, u] * scale -- the lower triangle (incl.
diagonal) of the chunk gradient-value outer product, times scale. Inputs
do/v [B,S,H,DV] bf16, output dA [B,S,H,BT] fp32. All test data, random
numbers and the golden are prepared on CPU; the NPU is only used for
H2D -> kernel -> D2H plus CPU-side comparison.
"""

import argparse
import os
import sys

import tilelang
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chunk_bwd_gla_dA import chunk_bwd_gla_dA  # noqa: E402

DEVICE = "npu:0"


# ============================================================================
# Golden (PyTorch reference, CPU fp32, chunked; supports a trailing partial
# chunk via a per-(chunk, head) loop)
# ============================================================================
def golden_chunk_bwd_gla_dA(do, v, scale=1.0, chunk_size=64):
    """dA = tril(do @ v^T) * scale per chunk.

    Computed in fp32 on CPU; the block-divisible domain uses batched chunk
    matmuls, the trailing partial chunk uses a per-(chunk, head) loop
    (columns beyond the tail are zero, matching the kernel's masked store).
    do/v: [B,S,H,DV] (CPU); returns [B,S,H,BT] fp32.
    """
    B, S, H, DV = do.shape
    BT = chunk_size
    NT = (S + BT - 1) // BT
    if S % BT == 0:
        # [B, NT, BT, H, DV] -> [B, H, NT, BT, DV]
        do_c = do.view(B, NT, BT, H, DV).permute(0, 3, 1, 2, 4).float()
        v_c = v.view(B, NT, BT, H, DV).permute(0, 3, 1, 2, 4).float()
        # batched chunk GEMM [B, H, NT, BT, BT]
        dA = torch.matmul(do_c, v_c.transpose(-1, -2)) * scale
        dA = torch.tril(dA)  # zero the upper triangle, diagonal kept
        # [B, H, NT, BT, BT] -> [B, NT, BT, H, BT] -> [B, S, H, BT] (the
        # output layout is [b, c*BT+t, h, u]: chunk rows, then heads)
        return dA.permute(0, 2, 3, 1, 4).reshape(B, S, H, BT)
    # trailing partial chunk path
    out = torch.zeros(B, S, H, BT, dtype=torch.float32)
    dof, vf = do.float(), v.float()
    for c in range(NT):
        sl = slice(c * BT, min((c + 1) * BT, S))
        blk = min(BT, S - c * BT)
        for h in range(H):
            blk_mat = torch.tril(torch.matmul(dof[:, sl, h, :], vf[:, sl, h, :].transpose(-1, -2)))
            out[:, sl, h, :blk] = blk_mat * scale
    return out


def _golden_selfcheck():
    """Cross-validate the golden: on a block-divisible case the batched and
    the per-(chunk, head) computation must agree bitwise, and the tail loop
    must reproduce the batched result when S is divisible (guards against
    axis-order mistakes)."""
    torch.manual_seed(7)
    B, S, H, DV, CS = 2, 128, 3, 32, 64
    do = torch.randn(B, S, H, DV).to(torch.bfloat16)
    v = torch.randn(B, S, H, DV).to(torch.bfloat16)
    g_batch = golden_chunk_bwd_gla_dA(do, v, scale=1.5, chunk_size=CS)
    # force the loop path on a divisible S by running its body inline
    NT = S // CS
    out = torch.zeros(B, S, H, CS, dtype=torch.float32)
    dof, vf = do.float(), v.float()
    for c in range(NT):
        sl = slice(c * CS, (c + 1) * CS)
        for h in range(H):
            out[:, sl, h, :] = torch.tril(torch.matmul(dof[:, sl, h, :], vf[:, sl, h, :].transpose(-1, -2))) * 1.5
    ok = torch.equal(g_batch, out)
    # tail-path consistency: an S=65 loop result's first 64 rows must equal
    # the S=64 batched result computed from the same leading rows
    S2 = 65
    do2 = torch.randn(B, S2, H, DV).to(torch.bfloat16)
    v2 = torch.randn(B, S2, H, DV).to(torch.bfloat16)
    g_tail = golden_chunk_bwd_gla_dA(do2, v2, scale=1.0, chunk_size=CS)
    g_head = golden_chunk_bwd_gla_dA(do2[:, :64], v2[:, :64], scale=1.0, chunk_size=CS)
    ok &= torch.equal(g_tail[:, :64], g_head)
    print(f"[GOLDEN-SELFCHECK] {'PASS' if ok else 'FAIL'} (batched==loop bitwise, tail consistent)")
    return ok


# ============================================================================
# Precision standard (mixed tolerance, dual thresholds; fp32 row for dA)
# ============================================================================
def get_precision(dtype):
    """Return (atol, rtol, max_abs_error_limit, required_matched_ratio);
    floats get mixed tolerance, ints exact match."""
    fp_table = {
        "float16": (2**-14, 2**-9, 1e-1, 0.99),
        "bfloat16": (2**-10, 2**-6, 1e0, 0.99),
        "float32": (2**-16, 2**-10, 1e-2, 0.99),
        "hifloat32": (2**-16, 2**-10, 1e-2, 0.99),
        "float8_e4m3": (2**-4, 2**-2, 1e0, 0.99),
        "float8_e5m2": (2**-3, 2**-1, 1e-1, 0.99),
    }
    if dtype in {"int8", "int16", "int32", "int64", "uint8"}:
        return (0.0, 0.0, 0.0, 1.0)
    return fp_table.get(dtype, (2**-14, 2**-9, 1e-1, 0.99))


def check_precision(actual, golden, dtype):
    """Return (passed, matched_ratio, max_abs_error). Floats pass when
    matched_ratio >= required AND max_abs <= limit; ints match exactly.
    Non-finite golden positions are compared structurally (NaN/Inf masks
    must agree) and excluded from the numeric tolerance."""
    atol, rtol, max_abs_limit, required_ratio = get_precision(dtype)
    a = actual.detach().cpu()
    g = golden.detach().cpu()
    if atol == 0.0 and rtol == 0.0:  # int: exact match
        mism = (a != g).sum().item()
        total = max(a.numel(), 1)
        return mism == 0, 1.0 - mism / total, (0.0 if mism == 0 else float("inf"))
    a = a.float()
    g = g.float()
    special = ~torch.isfinite(g)
    if special.any() and (
        not torch.equal(torch.isnan(a[special]), torch.isnan(g[special]))
        or not torch.equal(torch.isinf(a[special]), torch.isinf(g[special]))
    ):
        return False, 0.0, float("inf")
    m = torch.isfinite(g)
    if m.sum().item() == 0:
        return True, 1.0, 0.0
    abs_err = (a[m] - g[m]).abs()
    matched_ratio = (abs_err <= (atol + rtol * g[m].abs())).float().mean().item()
    max_abs_error = abs_err.max().item()
    passed = (matched_ratio >= required_ratio) and (max_abs_error <= max_abs_limit)
    return passed, matched_ratio, max_abs_error


# ============================================================================
# Blocking precision runner (L0/L1): [PRECISION_PASS] / [PRECISION_FAIL]
# ============================================================================
def _run_precision(level, name, do, v, scale, chunk_size):
    ref = golden_chunk_bwd_gla_dA(do.cpu(), v.cpu(), scale=scale, chunk_size=chunk_size)
    try:
        out = chunk_bwd_gla_dA(do.to(DEVICE), v.to(DEVICE), scale=scale, chunk_size=chunk_size)
    except Exception as e:  # noqa: BLE001 - report and keep going
        print(f"[PRECISION_FAIL] {level}:{name} shape={tuple(do.shape)}: {e}")
        return False
    passed, ratio, mabs = check_precision(out, ref, "float32")
    mk = "[PRECISION_PASS]" if passed else "[PRECISION_FAIL]"
    print(
        f"{mk} {level}:{name} shape={tuple(do.shape)} scale={scale} "
        f"chunk={chunk_size} bf16->fp32 matched_ratio={ratio:.6f} max_abs={mabs:.3e}"
    )
    return passed


def _rand_inputs(B, S, H, DV, mul=0.25, add=0.0):
    do = torch.randn(B, S, H, DV) * mul + add
    v = torch.randn(B, S, H, DV) * mul + add
    return do.to(torch.bfloat16), v.to(torch.bfloat16)


# ============================================================================
# L0 gate: the design's L0 test plan (block-divisible shapes, fast path)
# ============================================================================
L0_CASES = [
    # (name, B, S, H, DV, scale)
    ("l0_smoke", 1, 512, 8, 128, 1.0),
    ("l0_multibatch_scale", 2, 1024, 4, 64, 2.0),
    ("l0_benchmark", 1, 8192, 64, 128, 1.0),
]


def _run_l0_cases():
    ok = True
    for name, B, S, H, DV, scale in L0_CASES:
        torch.manual_seed(0)
        do, v = _rand_inputs(B, S, H, DV, mul=1.0)
        try:
            ok &= _run_precision("l0", name, do, v, scale, 64)
        except Exception as e:  # noqa: BLE001 - report and keep going
            print(f"[PRECISION_FAIL] l0:{name} shape=({B},{S},{H},{DV}): {e}")
            ok = False
    return ok


def test_chunk_bwd_gla_dA_l0():
    """L0 gate: block-divisible shapes, precision convergence."""
    assert _run_l0_cases(), "L0 tests failed"


# ============================================================================
# L1 functional coverage (category: Fusion -- bf16 gemm_v0 + tril Select;
# dtype set {bf16 in, fp32 out})
# ============================================================================
COVERAGE_CATEGORY = "Fusion"

# (name, B, S, H, DV, scale, chunk_size, mul, add, tags) -- the mul/add pair
# shapes the value range; every case feeds bf16 in and is verified against
# the fp32 standard on the dA output.
L1_CASES = [
    ("l1_aligned", 1, 256, 2, 32, 1.0, 64, 0.25, 0.0, ["D-DTYPE-bf16", "D-DTYPE-fp32", "D-SHAPE-ALIGNED", "D-VALRANGE-S"]),
    ("l1_tail1", 1, 257, 2, 32, 1.0, 64, 0.25, 0.0, ["D-DTYPE-bf16", "D-DTYPE-fp32", "D-SHAPE-TAIL-1"]),
    ("l1_tailmid", 1, 288, 2, 32, 1.0, 64, 0.25, 0.0, ["D-DTYPE-bf16", "D-DTYPE-fp32", "D-SHAPE-TAIL-MID"]),
    ("l1_prime", 1, 509, 2, 32, 1.0, 64, 0.25, 0.0, ["D-DTYPE-bf16", "D-DTYPE-fp32", "D-SHAPE-PRIME"]),
    ("l1_edge", 1, 1, 1, 16, 1.0, 64, 0.25, 0.0, ["D-DTYPE-bf16", "D-DTYPE-fp32", "D-SHAPE-EDGE"]),  # S < chunk: single tail
    ("l1_valrange_m", 1, 256, 2, 32, 1.0, 64, 1.0, 0.0, ["D-VALRANGE-M"]),
    ("l1_valrange_l", 1, 256, 2, 32, 1.0, 64, 8.0, 0.0, ["D-VALRANGE-L"]),
    ("l1_valrange_asym", 1, 256, 2, 32, 1.0, 64, 0.5, 1.0, ["D-VALRANGE-ASYM"]),
    ("l1_scale", 2, 192, 3, 32, 2.5, 64, 0.25, 0.0, ["D-DTYPE-bf16", "D-DTYPE-fp32", "D-PARAM-scale"]),
    ("l1_chunk32", 1, 128, 2, 32, 1.0, 32, 0.25, 0.0, ["D-DTYPE-bf16", "D-DTYPE-fp32", "D-PARAM-chunk_size"]),
    # Fast-path L1 capacity boundary: DV=256 fills the four double-slot L1
    # buffers exactly (4 x 64 x 1024 x 2B = 512KiB); DV=272 would exceed and
    # must fall back to the general path.
    ("l1_dv256_fastpath", 1, 64, 4, 256, 1.0, 64, 0.25, 0.0, ["D-DTYPE-bf16", "D-DTYPE-fp32", "D-EXC-SHAPE"]),
    ("l1_dv272_fallback", 1, 64, 4, 272, 1.0, 64, 0.25, 0.0, ["D-DTYPE-bf16", "D-DTYPE-fp32", "D-EXC-SHAPE"]),
]


def _run_l1_cases():
    ok = True
    for name, B, S, H, DV, scale, cs, mul, add, _tags in L1_CASES:
        torch.manual_seed(42)
        do, v = _rand_inputs(B, S, H, DV, mul=mul, add=add)
        try:
            ok &= _run_precision("l1", name, do, v, scale, cs)
        except Exception as e:  # noqa: BLE001 - report and keep going
            print(f"[PRECISION_FAIL] l1:{name} shape=({B},{S},{H},{DV}): {e}")
            ok = False
    return ok


def test_chunk_bwd_gla_dA_l1():
    """L1 functional: in-domain shapes incl. tails/prime, value ranges,
    non-default scale and chunk_size."""
    assert _run_l1_cases(), "L1 tests failed"


# ============================================================================
# L2 negative-input diagnostics (non-blocking): illegal inputs must be
# rejected by the host wrapper with ValueError BEFORE any NPU access.
# Correct rejection = [BOUNDARY_PASS]; silent accept = [BOUNDARY_WARN].
# ============================================================================
L2_CASES = [
    # (name, kind, payload, tags)
    ("l2_dtype_fp32", "dtype", torch.float32, ["D-EXC-DTYPE"]),
    ("l2_dtype_fp16", "dtype", torch.float16, ["D-EXC-DTYPE"]),
    ("l2_shape_mismatch", "shape_mismatch", None, ["D-EXC-SHAPE"]),
    ("l2_dv_nonmult", "dv_nonmult", 20, ["D-EXC-SHAPE"]),
    ("l2_chunk_not16", "chunk", 63, ["D-EXC-SHAPE"]),
    ("l2_chunk_small", "chunk", 12, ["D-EXC-SHAPE"]),
    ("l2_noncontig", "noncontig", None, ["D-EXC-SHAPE"]),
    ("l2_dim3", "dim3", None, ["D-EXC-SHAPE"]),
]


def _make_l2_input(kind, payload):
    """Build an illegal-input call; must raise ValueError at the domain gate
    (device-independent checks run before any kernel dispatch). Tensors are
    placed on the device so that a gate regression -- an illegal input the
    wrapper silently accepts -- actually compiles and runs instead of being
    masked by an adapter device-mismatch error, and is flagged as a silent
    accept by the caller."""
    if kind == "dtype":
        torch.manual_seed(1)
        do = torch.randn(1, 64, 2, 32).to(payload).to(DEVICE)
        v = torch.randn(1, 64, 2, 32).to(payload).to(DEVICE)
        return chunk_bwd_gla_dA(do, v)
    if kind == "shape_mismatch":
        torch.manual_seed(1)
        do = torch.randn(1, 64, 2, 32).to(torch.bfloat16).to(DEVICE)
        v = torch.randn(1, 64, 2, 48).to(torch.bfloat16).to(DEVICE)
        return chunk_bwd_gla_dA(do, v)
    if kind == "dv_nonmult":
        torch.manual_seed(1)
        do = torch.randn(1, 64, 2, payload).to(torch.bfloat16).to(DEVICE)
        v = torch.randn(1, 64, 2, payload).to(torch.bfloat16).to(DEVICE)
        return chunk_bwd_gla_dA(do, v)
    if kind == "chunk":
        torch.manual_seed(1)
        do = torch.randn(1, 64, 2, 32).to(torch.bfloat16).to(DEVICE)
        v = torch.randn(1, 64, 2, 32).to(torch.bfloat16).to(DEVICE)
        return chunk_bwd_gla_dA(do, v, chunk_size=payload)
    if kind == "noncontig":
        torch.manual_seed(1)
        do = torch.randn(1, 64, 2, 32).to(torch.bfloat16).to(DEVICE)
        v = torch.randn(1, 64, 2, 32).to(torch.bfloat16).to(DEVICE)
        do_nc = do.transpose(1, 2).contiguous().transpose(1, 2)  # same values, non-contiguous
        return chunk_bwd_gla_dA(do_nc, v)
    if kind == "dim3":
        torch.manual_seed(1)
        do = torch.randn(64, 2, 32).to(torch.bfloat16).to(DEVICE)
        v = torch.randn(64, 2, 32).to(torch.bfloat16).to(DEVICE)
        return chunk_bwd_gla_dA(do, v)
    raise ValueError(f"unknown l2 kind {kind}")


def _run_l2_cases():
    """L2 negative tests (record-only): raise = [BOUNDARY_PASS], silent
    accept = [BOUNDARY_WARN]; neither affects the exit code."""
    warns = []
    for name, kind, payload, _tags in L2_CASES:
        try:
            _make_l2_input(kind, payload)
        except ValueError:
            print(f"[BOUNDARY_PASS] l2:{name}: rejected (ValueError)")
        except Exception as e:  # noqa: BLE001 - unexpected rejection type
            print(f"[BOUNDARY_WARN] l2:{name}: raised {type(e).__name__}, expected ValueError")
            warns.append(name)
        else:
            print(f"[BOUNDARY_WARN] l2:{name}: illegal input silently accepted")
            warns.append(name)
    return warns


def test_chunk_bwd_gla_dA_l2():
    """L2 negative tests: illegal dtype/shape/chunk must be rejected with
    ValueError; a wrong rejection type or a silent accept fails the test."""
    warns = _run_l2_cases()
    assert not warns, f"L2 negative tests failed: {warns}"


# ============================================================================
# Boundary special values (non-blocking): legal inputs under the fp32
# standard; a precision miss prints [BOUNDARY_WARN] and does not gate.
# ============================================================================
BOUNDARY_CASES = [
    # (name, kind, tags)
    ("bnd_inf", "inf", ["D-SPECIAL-INF", "D-SPECIAL-DBOUND"]),
    ("bnd_nan", "nan", ["D-SPECIAL-NAN"]),
    ("bnd_zero", "zero", ["D-SPECIAL-ZERO"]),
    # magnitude probe: inputs at +-65504 (bf16 exponent edge). The fp32
    # reassociation error at ~1e14 outputs cannot hold the fixed 1e-2
    # max_abs cap -- an expected non-blocking WARN, matching the delivered
    # fla-family precedent.
    ("bnd_large", "large", []),
]


def _make_boundary_inputs(kind):
    torch.manual_seed(3)
    B, S, H, DV = 1, 128, 2, 32
    if kind in ("inf", "nan"):
        do = torch.randn(B, S, H, DV)
        v = torch.randn(B, S, H, DV)
        # sparse single-point injection in chunk 0 row 5 (several lower-
        # triangle positions polluted, the rest finite)
        val = float("inf") if kind == "inf" else float("nan")
        do[0, 5, 0, 3] = val
        return do.to(torch.bfloat16), v.to(torch.bfloat16)
    if kind == "zero":
        return torch.zeros(B, S, H, DV).to(torch.bfloat16), torch.zeros(B, S, H, DV).to(torch.bfloat16)
    if kind == "large":
        do = torch.where(torch.randn(B, S, H, DV) > 0, 65504.0, -65504.0)
        v = torch.where(torch.randn(B, S, H, DV) > 0, 65504.0, -65504.0)
        return do.to(torch.bfloat16), v.to(torch.bfloat16)
    raise ValueError(f"unknown boundary kind {kind}")


def _run_boundary_cases():
    warns = []
    for name, kind, _tags in BOUNDARY_CASES:
        try:
            do, v = _make_boundary_inputs(kind)
            out = chunk_bwd_gla_dA(do.to(DEVICE), v.to(DEVICE))
            ref = golden_chunk_bwd_gla_dA(do, v)
            passed, ratio, mabs = check_precision(out, ref, "float32")
            mk = "[BOUNDARY_PASS]" if passed else "[BOUNDARY_WARN]"
            if not passed:
                warns.append(name)
            print(f"{mk} boundary:{name} dtype=float32 matched_ratio={ratio:.6f} max_abs={mabs:.3e}")
        except Exception as e:  # noqa: BLE001 - boundary failures are non-blocking
            print(f"[BOUNDARY_WARN] boundary:{name} dtype=float32: {e}")
            warns.append(name)
    return warns


def test_chunk_bwd_gla_dA_boundary():
    """Boundary special values (record-only): INF/NAN/zero/dtype-edge."""
    _run_boundary_cases()


# ============================================================================
# Coverage summary (mirrors the per-case tags; the checker takes the max of
# the auto-collected tags and this manifest)
# ============================================================================
COVERAGE_MANIFEST = {
    "D-DTYPE-bf16": 9,
    "D-DTYPE-fp32": 9,
    "D-SHAPE-ALIGNED": 1,
    "D-SHAPE-TAIL-1": 1,
    "D-SHAPE-TAIL-MID": 1,
    "D-SHAPE-PRIME": 1,
    "D-SHAPE-EDGE": 1,
    "D-VALRANGE-S": 1,
    "D-VALRANGE-M": 1,
    "D-VALRANGE-L": 1,
    "D-VALRANGE-ASYM": 1,
    "D-PARAM-scale": 1,
    "D-PARAM-chunk_size": 1,
    "D-SPECIAL-INF": 1,
    "D-SPECIAL-NAN": 1,
    "D-SPECIAL-ZERO": 1,
    "D-SPECIAL-DBOUND": 1,
    "D-EXC-DTYPE": 2,
    "D-EXC-SHAPE": 6,
}

COVERAGE_NA = {}  # Fusion category: no waivable dimensions


# ============================================================================
# main: --level dispatch
# ============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", default="l0", choices=["l0", "l1", "l2", "boundary", "all"])
    args = parser.parse_args()

    tilelang.disable_cache()  # compile-cache off so stale artifacts cannot interfere
    torch.manual_seed(0)

    if not _golden_selfcheck():
        print("golden self-check FAILED -- abort")
        sys.exit(1)

    blocking_ok = True  # only L0/L1 count toward the exit code
    if args.level in ("l0", "all"):
        blocking_ok &= _run_l0_cases()
    if args.level in ("l1", "all"):
        blocking_ok &= _run_l1_cases()
    if args.level in ("l2", "all"):
        _run_l2_cases()  # negative tests: record-only, non-blocking
    if args.level in ("boundary", "all"):
        _run_boundary_cases()  # record-only, non-blocking

    if blocking_ok:
        print("Test Passed!")
        sys.exit(0)
    sys.exit(1)


if __name__ == "__main__":
    main()
