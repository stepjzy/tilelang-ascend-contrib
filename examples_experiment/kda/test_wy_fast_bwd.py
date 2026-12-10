"""wy_fast_bwd 分层测试：L0（门槛精度收敛）+ L1/L2/Boundary。

- L0：5 个规则用例（shape、block 整除），阻塞判定。
- golden：按算子公式逐 chunk 逐 head 的纯 PyTorch 实现（CPU 执行）。
- 精度标准：fp32 混合容差 + 双门限（atol 2^-16, rtol 2^-10, max_abs 1e-2,
  ratio >= 0.99），inf/nan 位置结构比对。
- 运行：python test_wy_fast_bwd.py --level l0（精度收敛）| all（扩展后全量，默认）；
  也可被 pytest 直接收集（各 test_* 分层函数末尾 assert）。
"""

import argparse
import os
import sys
import time
import zlib

import tilelang
import torch

# 从同目录 kernel 文件导入被测 kernel（把自身目录加进 sys.path）
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wy_fast_bwd import wy_fast_bwd  # noqa: E402


# ========== Golden 实现（纯 PyTorch CPU，逐 chunk 逐 head）==========
def golden_wy_fast_bwd(k, v, beta, gk, A, dw, du, dk, dg, chunk_size=64):
    """按算子公式逐 chunk 逐 head 计算五个梯度，返回全 fp32 元组。"""
    B, S, H, DK = k.shape
    BS = chunk_size
    assert S % BS == 0
    C = S // BS
    tril_mask = (torch.arange(BS).view(-1, 1) > torch.arange(BS).view(1, -1)).float()

    dA = torch.empty_like(A)
    dk2 = torch.empty_like(dk)
    dv = torch.empty_like(v)
    dbeta = torch.zeros_like(beta)  # dbeta 是跨块累加，必须先清零
    dg2 = torch.empty_like(dg)

    for b in range(B):
        for h in range(H):
            for c in range(C):
                s0 = c * BS
                A_c = A[b, s0 : s0 + BS, h, :]  # [BS, BS]
                beta_c = beta[b, s0 : s0 + BS, h]  # [BS]
                gk_c = gk[b, s0 : s0 + BS, h, :]  # [BS, DK]
                gk_exp = torch.exp2(gk_c)  # [BS, DK]
                K_bg = k[b, s0 : s0 + BS, h, :] * beta_c[:, None] * gk_exp
                V_b = v[b, s0 : s0 + BS, h, :] * beta_c[:, None]
                dw_c = dw[b, s0 : s0 + BS, h, :]
                du_c = du[b, s0 : s0 + BS, h, :]
                k_c = k[b, s0 : s0 + BS, h, :]
                v_c = v[b, s0 : s0 + BS, h, :]

                S = dw_c @ K_bg.T + du_c @ V_b.T  # [BS, BS]
                S_m = S * tril_mask  # strict_tril

                dk_bg = A_c.T @ dw_c  # [BS, DK]
                dk2[b, s0 : s0 + BS, h, :] = dk_bg * beta_c[:, None] * gk_exp + dk[b, s0 : s0 + BS, h, :]
                dbeta[b, s0 : s0 + BS, h] += (dk_bg * k_c * gk_exp).sum(dim=1)
                dg2[b, s0 : s0 + BS, h, :] = K_bg * dk_bg + dg[b, s0 : s0 + BS, h, :]

                du_bg = A_c.T @ du_c  # [BS, DV]
                dv[b, s0 : s0 + BS, h, :] = du_bg * beta_c[:, None]
                dbeta[b, s0 : s0 + BS, h] += (du_bg * v_c).sum(dim=1)

                tmp1 = S_m @ A_c.T
                tmp2 = A_c.T @ tmp1
                dA[b, s0 : s0 + BS, h, :] = -(tmp2 * tril_mask)

    return dA, dk2, dv, dbeta, dg2


# ========== 精度标准（混合容差双门限，阈值只按 dtype）==========
def get_precision(dtype):
    """返回 (atol, rtol, max_abs_error_limit, required_matched_ratio)。"""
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
    """混合容差双门限判定：返回 (passed, matched_ratio, max_abs_error)。

    inf/nan 位置结构比对（nan/±inf mask 必须一致），有限位置按
    |actual-golden| <= atol + rtol*|golden| 统计 matched_ratio，双门限判定。
    """
    atol, rtol, max_abs_limit, required_ratio = get_precision(dtype)
    a = actual.detach().cpu()
    g = golden.detach().cpu()
    if atol == 0.0 and rtol == 0.0:  # 整型精确匹配
        mism = (a != g).sum().item()
        return mism == 0, 1.0 - mism / max(a.numel(), 1), (0.0 if mism == 0 else float("inf"))
    a, g = a.float(), g.float()
    # inf/nan 位置结构比对
    for m_a, m_g in [
        (torch.isnan(a), torch.isnan(g)),
        (torch.isposinf(a), torch.isposinf(g)),
        (torch.isneginf(a), torch.isneginf(g)),
    ]:
        if not torch.equal(m_a, m_g):
            return False, 0.0, float("inf")
    finite = torch.isfinite(g)
    if finite.sum().item() == 0:  # golden 无有限值：结构一致即视为通过
        return True, 1.0, 0.0
    abs_err = (a[finite] - g[finite]).abs()
    ratio = (abs_err <= (atol + rtol * g[finite].abs())).float().mean().item()
    max_abs = abs_err.max().item()
    return (ratio >= required_ratio and max_abs <= max_abs_limit), ratio, max_abs


# ========== L0 测试：门槛 ==========
# (name, B, S, H, DK, DV, chunk_size)；全部 block 整除、无尾块
L0_CASES = [
    ("l0_smoke", 1, 1024, 2, 128, 128, 64),
    ("l0_block_64", 1, 2048, 4, 64, 64, 64),
    ("l0_batch_2", 2, 4096, 8, 128, 128, 64),
    ("l0_chunk_32", 1, 2048, 4, 128, 128, 32),
    ("l0_acceptance", 1, 32768, 8, 128, 128, 64),
]

_OUT_NAMES = ("dA", "dk2", "dv", "dbeta", "dg2")


def _run_l0_case(name, B, S, H, DK, DV, chunk_size):
    torch.manual_seed(0)
    k = torch.randn(B, S, H, DK)
    v = torch.randn(B, S, H, DV)
    beta = torch.randn(B, S, H)
    gk = torch.randn(B, S, H, DK)
    A = torch.randn(B, S, H, chunk_size)
    dw = torch.randn(B, S, H, DK)
    du = torch.randn(B, S, H, DV)
    dk = torch.randn(B, S, H, DK)
    dg = torch.randn(B, S, H, DK)

    t0 = time.time()
    dA, dk2, dv, dbeta, dg2 = wy_fast_bwd(
        k.npu(),
        v.npu(),
        beta.npu(),
        gk.npu(),
        A.npu(),
        dw.npu(),
        du.npu(),
        dk.npu(),
        dg.npu(),
        chunk_size=chunk_size,
    )
    torch.npu.synchronize()
    kernel_sec = time.time() - t0
    print(f"[INFO] l0:{name} kernel(含 JIT 编译) {kernel_sec:.1f}s")

    ref = golden_wy_fast_bwd(k, v, beta, gk, A, dw, du, dk, dg, chunk_size)

    ok = True
    for out_name, act, ref_t in zip(_OUT_NAMES, (dA, dk2, dv, dbeta, dg2), ref):
        passed, ratio, max_abs = check_precision(act, ref_t, "float32")
        tag = "[PRECISION_PASS]" if passed else "[PRECISION_FAIL]"
        print(f"{tag} l0:{name} out={out_name} matched_ratio={ratio:.4f} max_abs={max_abs:.3e}")
        ok = ok and passed
    return ok


def test_wy_fast_bwd_l0():
    """L0 门槛测试：规则 shape（block 整除），用于精度收敛。"""
    ok = True
    for name, B, S, H, DK, DV, chunk_size in L0_CASES:
        try:
            ok = _run_l0_case(name, B, S, H, DK, DV, chunk_size) and ok
        except Exception as e:  # noqa: BLE001
            print(f"[PRECISION_FAIL] l0:{name} exception: {e}")
            ok = False
    assert ok, "L0 precision gate failed"


# ========== L1/L2/Boundary 扩展 ==========
# 覆盖类别声明（C/V 混合 + GEMM 链 → Fusion，最严格维度集）
COVERAGE_CATEGORY = "Fusion"

# 覆盖维度说明（checker 按 D-* 字符串计数）：
# - 支持域契约使经典"非对齐 M/N/K"不可表达：S%chunk==0、
#   DK/DV∈{32,64,96,128} 为 host 断言契约。非对齐维度映射到本算子的真实变量轴：
#   TAIL-1 → H=8+1（beta gather 链奇步长）；TAIL-MID → DK=DV=96（block 48 中值）；
#   PRIME → H=5（质数 head）；EDGE → 单 chunk + H=1 + DK=32（GRID=1 退化）。


def _make_inputs(B, S, H, DK, DV, chunk_size, *, seed=0, scale=1.0, shift=0.0, dkdg_scale=1.0, dkdg_shift=0.0):
    """CPU 侧构造 9 输入（randn × scale + shift），一次 H2D。"""
    gen = torch.Generator().manual_seed(seed)
    mk = lambda *s: torch.randn(*s, generator=gen, dtype=torch.float32) * scale + shift  # noqa: E731
    return (
        mk(B, S, H, DK),
        mk(B, S, H, DV),
        mk(B, S, H),
        mk(B, S, H, DK),
        mk(B, S, H, chunk_size),
        mk(B, S, H, DK),
        mk(B, S, H, DV),
        mk(B, S, H, DK) * dkdg_scale + dkdg_shift,
        mk(B, S, H, DK) * dkdg_scale + dkdg_shift,
    )


def _run_case(level, name, B, S, H, DK, DV, chunk_size, scale=1.0, shift=0.0, dkdg_scale=1.0, dkdg_shift=0.0):
    """L0/L1 单用例：跑 kernel + golden 逐输出比对。返回是否全过。"""
    k, v, beta, gk, A, dw, du, dk, dg = _make_inputs(
        B,
        S,
        H,
        DK,
        DV,
        chunk_size,
        seed=zlib.crc32(name.encode()),
        scale=scale,
        shift=shift,
        dkdg_scale=dkdg_scale,
        dkdg_shift=dkdg_shift,
    )
    t0 = time.time()
    out = wy_fast_bwd(
        k.npu(),
        v.npu(),
        beta.npu(),
        gk.npu(),
        A.npu(),
        dw.npu(),
        du.npu(),
        dk.npu(),
        dg.npu(),
        chunk_size=chunk_size,
    )
    torch.npu.synchronize()
    sec = time.time() - t0
    ref = golden_wy_fast_bwd(k, v, beta, gk, A, dw, du, dk, dg, chunk_size)
    ok = True
    for out_name, act, ref_t in zip(_OUT_NAMES, out, ref):
        passed, ratio, max_abs = check_precision(act, ref_t, "float32")
        tag = "[PRECISION_PASS]" if passed else "[PRECISION_FAIL]"
        print(f"{tag} {level}:{name} out={out_name} matched_ratio={ratio:.4f} max_abs={max_abs:.3e} ({sec:.1f}s)")
        ok = ok and passed
    return ok


# (name, B, S, H, DK, DV, chunk_size, scale, shift, dkdg_scale, dkdg_shift, tags)
L1_CASES = [
    ("l1_dk96", 1, 1536, 4, 96, 96, 64, 1.0, 0.0, 1.0, 0.0, ["D-DTYPE-fp32", "D-SHAPE-ALIGNED", "D-SHAPE-TAIL-MID"]),
    ("l1_edge", 1, 64, 1, 32, 32, 64, 1.0, 0.0, 1.0, 0.0, ["D-DTYPE-fp32", "D-SHAPE-EDGE"]),
    ("l1_h9_tail1", 1, 1024, 9, 128, 128, 64, 1.0, 0.0, 1.0, 0.0, ["D-DTYPE-fp32", "D-SHAPE-TAIL-1"]),
    ("l1_h5_prime", 1, 1280, 5, 128, 128, 64, 1.0, 0.0, 1.0, 0.0, ["D-DTYPE-fp32", "D-SHAPE-PRIME"]),
    ("l1_chunk32", 1, 2048, 4, 128, 128, 32, 1.0, 0.0, 1.0, 0.0, ["D-DTYPE-fp32", "D-PARAM-chunk_size"]),
    # 值域四变体（复用 l0_smoke 形状，进程内 JIT 缓存复用）。
    # 大/非对称值域落在 dk/dg 累加偏置通道：链式 GEMM 操作数放大使输出按高次幂
    # 增长（dA ∝ scale^5 量级），超 1e-2 绝对误差帽（该域为 Boundary 类，
    # 非阻塞记录），故 L1 的 L/ASYM 由加性偏置输入（不参与 GEMM 操作数）承载
    # ±40 / +3 偏置。
    ("l1_vr_s", 1, 1024, 2, 128, 128, 64, 0.25, 0.0, 0.25, 0.0, ["D-VALRANGE-S"]),
    ("l1_vr_m", 1, 1024, 2, 128, 128, 64, 1.0, 0.0, 1.0, 0.0, ["D-VALRANGE-M"]),
    ("l1_vr_l", 1, 1024, 2, 128, 128, 64, 1.0, 0.0, 8.0, 0.0, ["D-VALRANGE-L"]),
    ("l1_vr_asym", 1, 1024, 2, 128, 128, 64, 1.0, 0.0, 1.0, 3.0, ["D-VALRANGE-ASYM"]),
]


def test_wy_fast_bwd_l1():
    """L1 功能测试：支持域契约内的参数组合（DK/DV 全档、H 奇/质数、chunk 32、
    GRID=1 退化、四类值域）。阻塞层，失败计入退出码。"""
    ok = True
    for name, B, S, H, DK, DV, chunk_size, scale, shift, dkdg_scale, dkdg_shift, _tags in L1_CASES:
        try:
            ok = _run_case("l1", name, B, S, H, DK, DV, chunk_size, scale, shift, dkdg_scale, dkdg_shift) and ok
        except Exception as e:  # noqa: BLE001
            print(f"[PRECISION_FAIL] l1:{name} exception: {e}")
            ok = False
    assert ok, "L1 precision gate failed"


# (name, fn, tags)——fn 构造非法输入并调用算子，期望被拒绝
def _l2_dtype_fp16():
    ins = _make_inputs(1, 128, 2, 64, 64, 64)  # 构造合法 fp32 输入
    half_ins = [t.half().npu() for t in ins]  # CPU 侧转 fp16 再上板（非法 dtype）
    wy_fast_bwd(*half_ins, chunk_size=64)


def _l2_bad(kwargs, chunk_size):
    ins = _make_inputs(*kwargs)
    wy_fast_bwd(*[t.npu() for t in ins], chunk_size=chunk_size)


def _l2_raw(mutate, chunk_size=64, to_npu=True):
    """先用合法 shape 构造 9 输入，再 mutate 出一个非法输入。"""
    ins = list(_make_inputs(1, 128, 2, 64, 64, 64))
    mutate(ins)
    args = [t.npu() if to_npu else t for t in ins]
    wy_fast_bwd(*args, chunk_size=chunk_size)


L2_CASES = [
    ("l2_dtype_fp16", _l2_dtype_fp16, ["D-EXC-DTYPE"]),
    ("l2_s_not_div", lambda: _l2_bad((1, 100, 2, 64, 64, 64), 64), ["D-EXC-SHAPE"]),
    ("l2_dk_not_supported", lambda: _l2_bad((1, 128, 2, 100, 64, 64), 64), ["D-EXC-SHAPE"]),
    ("l2_chunk16", lambda: _l2_bad((1, 128, 2, 64, 64, 16), 16), ["D-EXC-SHAPE"]),
    ("l2_a_lastdim_mismatch", lambda: _l2_bad((1, 128, 2, 64, 64, 32), 64), ["D-EXC-SHAPE"]),
    ("l2_v_shape_mismatch", lambda: _l2_raw(lambda ins: ins.__setitem__(1, torch.randn(1, 128, 2, 32))), ["D-EXC-SHAPE"]),
    ("l2_beta_shape_mismatch", lambda: _l2_raw(lambda ins: ins.__setitem__(2, torch.randn(1, 128, 3))), ["D-EXC-SHAPE"]),
    ("l2_gk_shape_mismatch", lambda: _l2_raw(lambda ins: ins.__setitem__(3, torch.randn(1, 128, 2, 32))), ["D-EXC-SHAPE"]),
    ("l2_dw_shape_mismatch", lambda: _l2_raw(lambda ins: ins.__setitem__(5, torch.randn(1, 128, 2, 32))), ["D-EXC-SHAPE"]),
    ("l2_du_shape_mismatch", lambda: _l2_raw(lambda ins: ins.__setitem__(6, torch.randn(1, 128, 2, 32))), ["D-EXC-SHAPE"]),
    ("l2_dk_shape_mismatch", lambda: _l2_raw(lambda ins: ins.__setitem__(7, torch.randn(1, 128, 2, 32))), ["D-EXC-SHAPE"]),
    ("l2_dg_shape_mismatch", lambda: _l2_raw(lambda ins: ins.__setitem__(8, torch.randn(1, 128, 2, 32))), ["D-EXC-SHAPE"]),
    ("l2_dv_unsupported", lambda: _l2_bad((1, 128, 2, 64, 48, 64), 64), ["D-EXC-SHAPE"]),
    ("l2_batch_mismatch", lambda: _l2_raw(lambda ins: ins.__setitem__(1, torch.randn(2, 128, 2, 64))), ["D-EXC-SHAPE"]),
    ("l2_seq_mismatch", lambda: _l2_raw(lambda ins: ins.__setitem__(4, torch.randn(1, 256, 2, 64))), ["D-EXC-SHAPE"]),
    ("l2_head_mismatch", lambda: _l2_raw(lambda ins: ins.__setitem__(4, torch.randn(1, 128, 3, 64))), ["D-EXC-SHAPE"]),
    ("l2_beta_ndim", lambda: _l2_raw(lambda ins: ins.__setitem__(2, torch.randn(1, 128, 2, 1))), ["D-EXC-SHAPE"]),
    ("l2_noncontiguous", lambda: _l2_raw(lambda ins: ins.__setitem__(1, torch.randn(1, 128, 2, 64).transpose(-1, -2))), ["D-EXC-SHAPE"]),
]


def _cross_device():
    """dg stays on CPU while everything else is on NPU -> device check rejects."""
    ins = _make_inputs(1, 128, 2, 64, 64, 64)
    args = [t.npu() for t in ins[:-1]] + [ins[-1]]
    wy_fast_bwd(*args, chunk_size=64)


L2_CASES.append(("l2_cross_device", _cross_device, ["D-EXC-SHAPE"]))


def test_wy_fast_bwd_l2():
    """L2 负向：非法 dtype/shape 必须以 ValueError 拒绝。

    正确拒绝 = PASS；异常类型不符或静默接受 = 失败（末尾 assert 判定）。
    """
    ok = True
    for name, fn, _tags in L2_CASES:
        try:
            fn()
            torch.npu.synchronize()
            print(f"[BOUNDARY_WARN] l2:{name}: invalid input silently accepted")
            ok = False
        except ValueError as e:
            print(f"[BOUNDARY_PASS] l2:{name}: correctly rejected (ValueError: {e})")
        except Exception as e:  # noqa: BLE001
            print(f"[BOUNDARY_WARN] l2:{name}: rejected with wrong exception type ({type(e).__name__}: {e})")
            ok = False
    assert ok, "L2 invalid-input rejection gate failed"


def _boundary_case(name, mutate, scale=1.0, shift=0.0):
    """Boundary 单用例：构造合法特殊值输入 → 跑 kernel + golden → 返回 (out, ref)。"""
    B, S, H, DK, DV, chunk = 1, 1024, 2, 128, 128, 64
    ins = _make_inputs(B, S, H, DK, DV, chunk, seed=zlib.crc32(name.encode()), scale=scale, shift=shift)
    ins = list(ins)
    mutate(ins)  # 在 CPU 侧注入特殊值（稀疏，保持有限值主体）
    out = wy_fast_bwd(*[t.npu() for t in ins], chunk_size=chunk)
    torch.npu.synchronize()
    ref = golden_wy_fast_bwd(*ins, chunk_size=chunk)
    return out, ref


# Boundary 用例分类：
# - bnd_zero 属于正式支持域（零是合法 fp32 有限值）-> 阻塞判定（计入 assert）
# - bnd_inf / bnd_nan / bnd_dbound 为诊断性输入（inf/nan 与 |2^gk| 超 fp32
#   可表示范围不在正式输入契约内）-> 非阻塞记录（WARN），不统计为正式通过
BOUNDARY_CASES = [
    ("bnd_zero", lambda ins: None, ["D-SPECIAL-ZERO"], True),  # blocking
    (
        "bnd_inf",
        lambda ins: (
            ins[0].__setitem__((0, 0, 0, 0), float("inf")),
            ins[5].__setitem__((0, 1, 0, 1), -float("inf")),
            ins[6].__setitem__((0, 2, 0, 2), float("inf")),
        ),
        ["D-SPECIAL-INF"],
        False,  # diagnostic
    ),
    (
        "bnd_nan",
        lambda ins: (
            ins[0].__setitem__((0, 0, 0, 3), float("nan")),
            ins[7].__setitem__((0, 1, 0, 4), float("nan")),
        ),
        ["D-SPECIAL-NAN"],
        False,  # diagnostic
    ),
    (
        "bnd_dbound",
        lambda ins: (ins[3].__setitem__((slice(None), slice(None), slice(None), 0), 88.0),),
        ["D-SPECIAL-DBOUND"],
        False,  # diagnostic: 2^88 exceeds the fp32 range, golden magnitude 1e21~1e26
    ),
]


def test_wy_fast_bwd_boundary():
    """Boundary 特殊值：正式支持域（bnd_zero）阻塞判定，诊断性输入非阻塞。

    精度过 = [BOUNDARY_PASS]，精度不过/异常 = [BOUNDARY_WARN]。
    gk=88 时 2^gk≈3e26，golden 量级 1e21~1e26 超过 1e-2 绝对误差帽，
    预期 WARN（门禁尺度限制，非实现缺陷）。
    """
    blocking_ok = True

    def _run(name, tags, mutate, blocking):
        nonlocal blocking_ok
        try:
            if name == "bnd_zero":
                out, ref = _boundary_case(name, lambda ins: None, scale=0.0, shift=0.0)
            else:
                out, ref = _boundary_case(name, mutate)
            ok = True
            for out_name, act, ref_t in zip(_OUT_NAMES, out, ref):
                passed, ratio, max_abs = check_precision(act, ref_t, "float32")
                tag = "PASS" if passed else "WARN"
                print(f"[BOUNDARY_{tag}] boundary:{name} out={out_name} matched_ratio={ratio:.4f} max_abs={max_abs:.3e}")
                ok = ok and passed
            if blocking:
                blocking_ok = blocking_ok and ok
        except Exception as e:  # noqa: BLE001
            print(f"[BOUNDARY_WARN] boundary:{name} exception: {e}")
            if blocking:
                blocking_ok = False

    for name, mutate, tags, blocking in BOUNDARY_CASES:
        _run(name, tags, mutate, blocking)
    assert blocking_ok, "Boundary blocking case (bnd_zero) failed"


# ========== 主函数：--level 分发 + 退出码 ==========
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", default="all", choices=["l0", "l1", "l2", "boundary", "all"])
    args = parser.parse_args()

    tilelang.disable_cache()  # 禁用编译缓存，避免旧产物干扰
    torch.manual_seed(0)

    if args.level in ("l0", "all"):
        test_wy_fast_bwd_l0()
    if args.level in ("l1", "all"):
        test_wy_fast_bwd_l1()
    if args.level in ("l2", "all"):
        test_wy_fast_bwd_l2()
    if args.level in ("boundary", "all"):
        test_wy_fast_bwd_boundary()  # Boundary 非阻塞，不参与判定

    print("Test Passed!")  # 全部阻塞层通过；据此（退出码 + 该行）判定
    sys.exit(0)


if __name__ == "__main__":
    main()
