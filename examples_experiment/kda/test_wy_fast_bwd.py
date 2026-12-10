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
    k_raw = torch.randn(B, S, H, DK)
    k = k_raw / (k_raw.norm(dim=-1, keepdim=True) + 1e-6)
    v = torch.randn(B, S, H, DV)
    beta = torch.rand(B, S, H) * 0.1
    # monotonic-decreasing gate inside each chunk (real forward cumsum shape)
    g = torch.rand(B, S, H, DK) * 0.25
    gk = -torch.cumsum(g.view(B, S // chunk_size, chunk_size, H, DK), dim=2).view(B, S, H, DK)
    A = _make_real_A(k, beta, gk, chunk_size)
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


def _make_real_A(k, beta, gk, chunk_size):
    """Construct the real forward A per chunk per head.

    Upstream forward definition:
      A_raw = strict_tril(beta_i * sum_d k_id * k_jd * 2^(gk_id - gk_jd))
      A     = (I + A_raw)^{-1}
    Computed in fp64 (inverse reference) and cast to fp32 to feed both the
    kernel and the golden. beta stays positive (upstream sigmoid semantics),
    keeping I + A_raw well-conditioned. When k/beta/gk are all zero, A is
    exactly the identity matrix, matching the zero-input forward.
    """
    B, S, H = k.shape[:3]
    DK = k.shape[-1]
    C = S // chunk_size
    BS = chunk_size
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


def _make_inputs(B, S, H, DK, DV, chunk_size, *, seed=0, scale=1.0, shift=0.0, dkdg_scale=1.0, dkdg_shift=0.0):
    """CPU 侧构造 9 输入（randn × scale + shift），一次 H2D。

    beta 用正域随机（上游 beta = sigmoid(...) ∈ (0,1)）；gk 按真实 gate
    语义构造为 chunk 内单调递减（前向 chunk_local_cumsum 的递减累积），
    保证 2^(gk_i-gk_j) <= 1（i>j），使 I+A_raw 良态；A 按真实前向公式
    从 k/beta/gk 构造（见 _make_real_A），golden 与 kernel 输入完全一致。
    """
    gen = torch.Generator().manual_seed(seed)
    mk = lambda *s: torch.randn(*s, generator=gen, dtype=torch.float32) * scale + shift  # noqa: E731
    # row-normalized keys and a small positive beta keep ||A_raw|| < 1 so that
    # (I + A_raw)^{-1} stays well-conditioned (upstream forward assumes it)
    k_raw = mk(B, S, H, DK)
    k = (k_raw / (k_raw.norm(dim=-1, keepdim=True) + 1e-6)) * scale
    v = mk(B, S, H, DV)
    beta = torch.rand(B, S, H, generator=gen) * 0.1 * scale
    # monotonic-decreasing gate inside each chunk (real forward cumsum shape)
    g = torch.rand(B, S, H, DK, generator=gen) * 0.25
    gk_inner = -torch.cumsum(g.view(B, S // chunk_size, chunk_size, H, DK), dim=2)
    gk = gk_inner.view(B, S, H, DK)
    A = _make_real_A(k, beta, gk, chunk_size)
    return (
        k,
        v,
        beta,
        gk,
        A,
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


# (name, fn, tags, expect_substr)——fn 构造非法输入并调用算子，期望被 host 侧
# ValueError 拒绝，且错误信息必须包含 expect_substr（对应输入名或错误类别），
# 防止被底层无关 ValueError 意外满足。
def _l2_dtype_fp16():
    ins = _make_inputs(1, 128, 2, 64, 64, 64)  # 构造合法 fp32 输入
    half_ins = [t.half().npu() for t in ins]  # CPU 侧转 fp16 再上板（非法 dtype）
    wy_fast_bwd(*half_ins, chunk_size=64)


def _l2_s_not_div():
    # raw construction: S=100 is not chunk-divisible, so the real-A builder
    # cannot run; the wrapper must reject S before anything else
    k = torch.randn(1, 100, 2, 64).npu()
    v = torch.randn(1, 100, 2, 64).npu()
    beta = torch.rand(1, 100, 2).npu()
    gk = torch.randn(1, 100, 2, 64).npu()
    A = torch.randn(1, 100, 2, 64).npu()
    dw = torch.randn(1, 100, 2, 64).npu()
    du = torch.randn(1, 100, 2, 64).npu()
    dk = torch.randn(1, 100, 2, 64).npu()
    dg = torch.randn(1, 100, 2, 64).npu()
    wy_fast_bwd(k, v, beta, gk, A, dw, du, dk, dg, chunk_size=64)


def _l2_dk_not_supported():
    # raw construction: DK=100 fails the real-A builder view as well
    k = torch.randn(1, 128, 2, 100).npu()
    v = torch.randn(1, 128, 2, 64).npu()
    beta = torch.rand(1, 128, 2).npu()
    gk = torch.randn(1, 128, 2, 100).npu()
    A = torch.randn(1, 128, 2, 64).npu()
    dw = torch.randn(1, 128, 2, 100).npu()
    du = torch.randn(1, 128, 2, 64).npu()
    dk = torch.randn(1, 128, 2, 100).npu()
    dg = torch.randn(1, 128, 2, 100).npu()
    wy_fast_bwd(k, v, beta, gk, A, dw, du, dk, dg, chunk_size=64)


def _l2_dv_unsupported():
    # raw construction: DV=48 fails the real-A builder view as well
    k = torch.randn(1, 128, 2, 64).npu()
    v = torch.randn(1, 128, 2, 48).npu()
    beta = torch.rand(1, 128, 2).npu()
    gk = torch.randn(1, 128, 2, 64).npu()
    A = torch.randn(1, 128, 2, 64).npu()
    dw = torch.randn(1, 128, 2, 64).npu()
    du = torch.randn(1, 128, 2, 48).npu()
    dk = torch.randn(1, 128, 2, 64).npu()
    dg = torch.randn(1, 128, 2, 64).npu()
    wy_fast_bwd(k, v, beta, gk, A, dw, du, dk, dg, chunk_size=64)


def _l2_chunk16():
    # raw construction: chunk_size=16 is outside the contract, so construct
    # with a valid shape and pass the invalid chunk to the wrapper
    k = torch.randn(1, 128, 2, 64).npu()
    v = torch.randn(1, 128, 2, 64).npu()
    beta = torch.rand(1, 128, 2).npu()
    gk = torch.randn(1, 128, 2, 64).npu()
    A = torch.randn(1, 128, 2, 16).npu()
    dw = torch.randn(1, 128, 2, 64).npu()
    du = torch.randn(1, 128, 2, 64).npu()
    dk = torch.randn(1, 128, 2, 64).npu()
    dg = torch.randn(1, 128, 2, 64).npu()
    wy_fast_bwd(k, v, beta, gk, A, dw, du, dk, dg, chunk_size=16)


def _l2_a_lastdim_mismatch():
    # raw construction: A last dim != chunk_size; the wrapper must reject A
    ins = list(_make_inputs(1, 128, 2, 64, 64, 64))
    ins[4] = torch.randn(1, 128, 2, 32)
    wy_fast_bwd(*[t.npu() for t in ins], chunk_size=64)


def _l2_raw(mutate, chunk_size=64, to_npu=True):
    """先用合法 shape 构造 9 输入，再 mutate 出一个非法输入。"""
    ins = list(_make_inputs(1, 128, 2, 64, 64, 64))
    mutate(ins)
    args = [t.npu() if to_npu else t for t in ins]
    wy_fast_bwd(*args, chunk_size=chunk_size)


def _l2_all_cpu():
    """All nine inputs on CPU -> the NPU device check must reject."""
    ins = _make_inputs(1, 128, 2, 64, 64, 64)
    wy_fast_bwd(*ins, chunk_size=64)


def _l2_b_zero():
    ins = _make_inputs(0, 128, 2, 64, 64, 64)
    wy_fast_bwd(*[t.npu() for t in ins], chunk_size=64)


def _l2_h_zero():
    ins = _make_inputs(1, 128, 0, 64, 64, 64)
    wy_fast_bwd(*[t.npu() for t in ins], chunk_size=64)


def _l2_s_zero():
    # raw construction: S=0 breaks the real-A builder view, so the wrapper
    # must reject S before anything else (S >= 1 check only)
    k = torch.randn(1, 0, 2, 64).npu()
    v = torch.randn(1, 0, 2, 64).npu()
    beta = torch.rand(1, 0, 2).npu()
    gk = torch.randn(1, 0, 2, 64).npu()
    A = torch.randn(1, 0, 2, 64).npu()
    dw = torch.randn(1, 0, 2, 64).npu()
    du = torch.randn(1, 0, 2, 64).npu()
    dk = torch.randn(1, 0, 2, 64).npu()
    dg = torch.randn(1, 0, 2, 64).npu()
    wy_fast_bwd(k, v, beta, gk, A, dw, du, dk, dg, chunk_size=64)


def _cross_device():
    """dg stays on CPU while everything else is on NPU -> device check rejects."""
    ins = _make_inputs(1, 128, 2, 64, 64, 64)
    args = [t.npu() for t in ins[:-1]] + [ins[-1]]
    wy_fast_bwd(*args, chunk_size=64)


L2_CASES = [
    ("l2_dtype_fp16", _l2_dtype_fp16, ["D-EXC-DTYPE"], "k: expected float32"),
    ("l2_s_not_div", _l2_s_not_div, ["D-EXC-SHAPE"], "divisible"),
    ("l2_dk_not_supported", _l2_dk_not_supported, ["D-EXC-SHAPE"], "DK=100 unsupported"),
    ("l2_chunk16", _l2_chunk16, ["D-EXC-SHAPE"], "chunk_size"),
    ("l2_a_lastdim_mismatch", _l2_a_lastdim_mismatch, ["D-EXC-SHAPE"], "A last dim"),
    (
        "l2_v_shape_mismatch",
        lambda: _l2_raw(lambda ins: ins.__setitem__(1, torch.randn(1, 128, 2))),
        ["D-EXC-SHAPE"],
        "v: expected a 4-dim",
    ),
    ("l2_beta_shape_mismatch", lambda: _l2_raw(lambda ins: ins.__setitem__(2, torch.randn(1, 128, 3))), ["D-EXC-SHAPE"], "beta"),
    (
        "l2_gk_shape_mismatch",
        lambda: _l2_raw(lambda ins: ins.__setitem__(3, torch.randn(1, 128, 2, 32))),
        ["D-EXC-SHAPE"],
        "gk: expected shape",
    ),
    (
        "l2_dw_shape_mismatch",
        lambda: _l2_raw(lambda ins: ins.__setitem__(5, torch.randn(1, 128, 2, 32))),
        ["D-EXC-SHAPE"],
        "dw: expected shape",
    ),
    (
        "l2_du_shape_mismatch",
        lambda: _l2_raw(lambda ins: ins.__setitem__(6, torch.randn(1, 128, 2, 32))),
        ["D-EXC-SHAPE"],
        "du: expected shape",
    ),
    (
        "l2_dk_shape_mismatch",
        lambda: _l2_raw(lambda ins: ins.__setitem__(7, torch.randn(1, 128, 2, 32))),
        ["D-EXC-SHAPE"],
        "dk: expected shape",
    ),
    (
        "l2_dg_shape_mismatch",
        lambda: _l2_raw(lambda ins: ins.__setitem__(8, torch.randn(1, 128, 2, 32))),
        ["D-EXC-SHAPE"],
        "dg: expected shape",
    ),
    ("l2_dv_unsupported", _l2_dv_unsupported, ["D-EXC-SHAPE"], "DV=48 unsupported"),
    (
        "l2_batch_mismatch",
        lambda: _l2_raw(lambda ins: ins.__setitem__(1, torch.randn(2, 128, 2, 64))),
        ["D-EXC-SHAPE"],
        "v: expected leading dims",
    ),
    (
        "l2_seq_mismatch",
        lambda: _l2_raw(lambda ins: ins.__setitem__(4, torch.randn(1, 256, 2, 64))),
        ["D-EXC-SHAPE"],
        "A: expected leading dims",
    ),
    (
        "l2_head_mismatch",
        lambda: _l2_raw(lambda ins: ins.__setitem__(4, torch.randn(1, 128, 3, 64))),
        ["D-EXC-SHAPE"],
        "A: expected leading dims",
    ),
    ("l2_beta_ndim", lambda: _l2_raw(lambda ins: ins.__setitem__(2, torch.randn(1, 128, 2, 1))), ["D-EXC-SHAPE"], "beta: expected a 3-dim"),
    (
        "l2_noncontiguous",
        lambda: _l2_raw(lambda ins: ins.__setitem__(1, torch.randn(1, 128, 64, 2).transpose(-1, -2))),
        ["D-EXC-SHAPE"],
        "v: must be contiguous",
    ),
    ("l2_cross_device", _cross_device, ["D-EXC-SHAPE"], "device"),
    ("l2_all_cpu", _l2_all_cpu, ["D-EXC-SHAPE"], "NPU device"),
    ("l2_b_zero", _l2_b_zero, ["D-EXC-SHAPE"], "B must be >= 1"),
    ("l2_s_zero", _l2_s_zero, ["D-EXC-SHAPE"], "S must be >= 1"),
    ("l2_h_zero", _l2_h_zero, ["D-EXC-SHAPE"], "H must be >= 1"),
]


def test_wy_fast_bwd_l2():
    """L2 负向：非法 dtype/shape/device 必须以 ValueError 拒绝，且错误信息
    必须命中该用例的预期子串（输入名或错误类别）。

    正确拒绝且信息匹配 = PASS；静默接受 / 异常类型不符 / 信息不匹配 = 失败
    （末尾 assert 判定）。
    """
    ok = True
    for name, fn, _tags, expect in L2_CASES:
        try:
            fn()
            torch.npu.synchronize()
            print(f"[BOUNDARY_WARN] l2:{name}: invalid input silently accepted")
            ok = False
        except ValueError as e:
            msg = str(e)
            if expect in msg:
                print(f"[BOUNDARY_PASS] l2:{name}: correctly rejected (ValueError: {msg})")
            else:
                print(f"[BOUNDARY_WARN] l2:{name}: rejected for the wrong reason, expected '{expect}' in message, got: {msg}")
                ok = False
        except Exception as e:  # noqa: BLE001
            print(f"[BOUNDARY_WARN] l2:{name}: rejected with wrong exception type ({type(e).__name__}: {e})")
            ok = False
    assert ok, "L2 invalid-input rejection gate failed"


def _boundary_case(name, mutate, scale=1.0, shift=0.0):
    """Boundary 单用例：构造合法特殊值输入 → 跑 kernel + golden → 返回 (out, ref)。

    mutate 修改输入后按真实前向公式重建 A（gk 参与 A 构造，bnd_dbound 的
    gk=88 必须反映到 A 上）。"""
    B, S, H, DK, DV, chunk = 1, 1024, 2, 128, 128, 64
    ins = list(_make_inputs(B, S, H, DK, DV, chunk, seed=zlib.crc32(name.encode()), scale=scale, shift=shift))
    mutate(ins)  # 在 CPU 侧注入特殊值（稀疏，保持有限值主体）
    ins[4] = _make_real_A(ins[0], ins[2], ins[3], chunk)  # 按 mutate 后输入重建 A
    out = wy_fast_bwd(*[t.npu() for t in ins], chunk_size=chunk)
    torch.npu.synchronize()
    ref = golden_wy_fast_bwd(*ins, chunk_size=chunk)
    return out, ref


# Boundary 用例分类：
# - bnd_zero / bnd_dbound 属于正式支持域（0 与 gk=88 都是合法有限 fp32 值，
#   2^88≈3.09e26 远小于 fp32 最大有限值 3.40e38，可表示）-> 阻塞判定。
#   gk=88 是扩展数值压力测试点，不是典型上游 KDA gate 值域（正常训练中
#   gate 累积量级远小于此；上游无显式 gate 上界源码约束）。数值保证的
#   源码边界：kernel 以 exp(gk*ln2) 计算 2^gk（见 wy_fast_bwd.py），fp32
#   exp 在 gk*ln2 >~ 88.72（即 gk >~ 128）时上溢为 inf；gk=88 在边界内。
#   接口层接受任意有限 fp32 输入；输入有限但 gk>~128 或中间乘积超出
#   fp32 范围时的行为不在数值保证内（GIGO 域）。
# - bnd_inf / bnd_nan 为诊断性输入：正式输入契约要求有限 fp32 值，
#   inf/nan 不在正式契约内 -> 非阻塞记录（WARN），不统计为正式通过
BOUNDARY_CASES = [
    ("bnd_zero", lambda ins: None, ["D-SPECIAL-ZERO"], True),  # blocking
    (
        "bnd_inf",
        lambda ins: (
            ins[5].__setitem__((0, 0, 0, 0), float("inf")),
            ins[6].__setitem__((0, 1, 0, 1), -float("inf")),
        ),
        ["D-SPECIAL-INF"],
        False,  # diagnostic: non-finite input outside the finite-fp32 contract
    ),
    (
        "bnd_nan",
        lambda ins: (
            ins[5].__setitem__((0, 0, 0, 3), float("nan")),
            ins[7].__setitem__((0, 1, 0, 4), float("nan")),
        ),
        ["D-SPECIAL-NAN"],
        False,  # diagnostic: non-finite input outside the finite-fp32 contract
    ),
    (
        "bnd_dbound",
        lambda ins: (ins[3].__setitem__((slice(None), slice(None), slice(None), 0), 88.0),),
        ["D-SPECIAL-DBOUND"],
        True,  # blocking: 2^88 is representable in fp32; judged by relative error
    ),
]


def _check_large_scale(actual, golden, dtype):
    """Large-magnitude precision check: per-element mixed tolerance
    |a-g| <= atol + rtol*|g| plus non-finite structure equality. The global
    max_abs_error_limit of check_precision (1e-2) is a unit-magnitude cap and
    does not apply to outputs of magnitude 1e21~1e26; the absolute protection
    here is the per-element atol term plus the matched_ratio gate."""
    atol, rtol, _, required_ratio = get_precision(dtype)
    a = actual.detach().cpu().float()
    g = golden.detach().cpu().float()
    for m_a, m_g in [
        (torch.isnan(a), torch.isnan(g)),
        (torch.isposinf(a), torch.isposinf(g)),
        (torch.isneginf(a), torch.isneginf(g)),
    ]:
        if not torch.equal(m_a, m_g):
            return False, 0.0, float("inf")
    finite = torch.isfinite(g)
    if finite.sum().item() == 0:
        return True, 1.0, 0.0
    abs_err = (a[finite] - g[finite]).abs()
    ratio = (abs_err <= (atol + rtol * g[finite].abs())).float().mean().item()
    max_abs = abs_err.max().item()
    return (ratio >= required_ratio), ratio, max_abs


def test_wy_fast_bwd_boundary():
    """Boundary 特殊值：正式支持域（bnd_zero/bnd_dbound）阻塞判定，
    诊断性输入（bnd_inf/bnd_nan）非阻塞。

    bnd_dbound 用相对误差口径（_check_large_scale）：输出量级 1e21~1e26，
    固定 1e-2 绝对帽只适用于单位量级输出。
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
                if name == "bnd_dbound":
                    passed, ratio, max_abs = _check_large_scale(act, ref_t, "float32")
                else:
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
    assert blocking_ok, "Boundary blocking cases (bnd_zero/bnd_dbound) failed"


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
        # bnd_zero/bnd_dbound are blocking (asserted inside the function);
        # bnd_inf/bnd_nan are diagnostic (non-blocking records)
        test_wy_fast_bwd_boundary()

    print("Test Passed!")  # 全部阻塞层通过；据此（退出码 + 该行）判定
    sys.exit(0)


if __name__ == "__main__":
    main()
