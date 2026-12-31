"""chunk_bwd_intra 分层测试：L0（门槛精度收敛）+ L1/L2/Boundary（L0 通过后扩展）。

- L0：5 个规则用例（shape、block 整除），阻塞判定。
- golden：逐子块语义的纯 PyTorch CPU 重写（fp32）；与 kernel 的 chunk 级
  masked-GEMM 重组求和顺序独立，起交叉验证作用。
- 比对边界：dq2/dk2 直接比；db 比 host 后处理结果（db2.sum(0)+db）；
  dg 比 reverse chunk_local_cumsum(dg2) 后结果。
- 精度标准：fp32 混合容差 + 双门限（atol 2^-16, rtol 2^-10, max_abs 1e-2,
  ratio >= 0.99），inf/nan 位置结构比对。
- r9 新增回归（L1 阻塞层）：多 Head 差异化输入（跨 Head 无串扰）、相邻 Head
  写回隔离（db2 单列写回不越界）、连续槽位复用（对齐缓冲区无残留）、H=1 快
  路径（r9 的 H=1 分支保留 r7 原实现）。
- 运行：python test_chunk_bwd_intra.py --level l0（精度收敛）| all（扩展后全量）。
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
from chunk_bwd_intra import chunk_bwd_intra, chunk_bwd_intra_bwd  # noqa: E402, F401

DEVICE = "npu:0"


# ============================================================================
# Golden：逐子块语义的 PyTorch 重写（CPU fp32）
# ============================================================================
def golden_chunk_bwd_intra(q, k, g, beta, dAqk, dAkk, dq, dk, db, dg, chunk_size, block_DK=64):
    """按逐子块语义计算四个梯度，返回 (dq2, dk2, db2, dg2)。db 不参与（kernel 边界）。

    注意 dkt 一项：读取 dA[t_j, t_r]（行 = 靠后 token），即转置下三角
    （tril(dA)^T）；dkt 的 off-diagonal 部分先以子块尾 token 的 g 为锚缩放、
    对角线左下部分不再乘该锚缩放。
    """
    B, S, H, DK = q.shape
    BT = chunk_size
    NT = S // BT
    BC = 16
    NC = BT // BC
    NK = DK // block_DK
    dq2 = torch.zeros_like(q)
    dk2 = torch.zeros_like(k)
    dg2 = torch.zeros_like(g)
    db2 = torch.zeros(NK, B, S, H, dtype=torch.float32)
    for b in range(B):
        for t in range(NT):
            t0 = t * BT
            for h in range(H):
                qc = q[b, t0 : t0 + BT, h]
                kc = k[b, t0 : t0 + BT, h]
                gc = g[b, t0 : t0 + BT, h]
                Aqk = dAqk[b, t0 : t0 + BT, h]
                Akk = dAkk[b, t0 : t0 + BT, h]
                gn = gc[0]  # chunk 首 token 的 g（逐 kk 精确约去的锚）
                dq_raw = torch.zeros(BT, DK)
                dk_raw = torch.zeros(BT, DK)
                # 上三角（靠前子块 j < i）
                for i in range(NC):
                    r = slice(i * BC, (i + 1) * BC)
                    for j in range(i):
                        cj = slice(j * BC, (j + 1) * BC)
                        kg = kc[cj] * torch.exp2(gn - gc[cj])
                        dq_raw[r] += Aqk[r, cj] @ kg
                        dk_raw[r] += Akk[r, cj] @ kg
                dq_raw *= torch.exp2(gc - gn)
                dk_raw *= torch.exp2(gc - gn)
                # 对角线（同子块内 j <= i_bc）
                for i in range(NC):
                    r = slice(i * BC, (i + 1) * BC)
                    for j in range(i * BC, (i + 1) * BC):
                        jc = j - i * BC
                        m = (torch.arange(BC) >= jc).float().unsqueeze(-1)
                        kg = kc[j] * torch.exp2(gc[r] - gc[j])
                        dq_raw[r] += m * Aqk[r, j : j + 1] * kg
                        dk_raw[r] += m * Akk[r, j : j + 1] * kg
                # db2 分片：rowsum(dk_raw * k)，乘 beta 之前
                for nk in range(NK):
                    d0 = nk * block_DK
                    d1 = d0 + block_DK
                    db2[nk, b, t0 : t0 + BT, h] = (dk_raw[:, d0:d1] * kc[:, d0:d1]).sum(-1)
                dk_raw_b = dk_raw * beta[b, t0 : t0 + BT, h].unsqueeze(-1)
                # dkt（靠后子块 + 对角线左下，dA 取转置下三角）
                dkt = torch.zeros(BT, DK)
                for i in range(NC):
                    r = slice(i * BC, (i + 1) * BC)
                    gl = gc[i * BC + BC - 1]  # 子块 i 尾 token 的 g（上游锚）
                    for j in range(i + 1, NC):
                        cj = slice(j * BC, (j + 1) * BC)
                        qg = qc[cj] * torch.exp2(gc[cj] - gl)
                        kbg = kc[cj] * beta[b, t0 + j * BC : t0 + (j + 1) * BC, h].unsqueeze(-1) * torch.exp2(gc[cj] - gl)
                        # dA 取 (t_j 行, t_r 列) 块后转置求和：dkt[t_r] += dA[t_j, t_r] * qg[t_j]
                        dkt[r] += Aqk[cj, r].T @ qg + Akk[cj, r].T @ kbg
                    dkt[r] *= torch.exp2(gl - gc[r])
                    for j in range(i * BC, (i + 1) * BC):
                        jc = j - i * BC
                        m = (torch.arange(BC) <= jc).float().unsqueeze(-1)
                        kbj = kc[j] * beta[b, t0 + j, h]
                        dkt[r] += m * (Akk[j : j + 1, r].T * kbj + Aqk[j : j + 1, r].T * qc[j]) * torch.exp2(gc[j] - gc[r])
                dg2[b, t0 : t0 + BT, h] = qc * dq_raw
                dg2[b, t0 : t0 + BT, h] += (dk_raw_b - dkt) * kc + dg[b, t0 : t0 + BT, h]
                dq2[b, t0 : t0 + BT, h] = dq_raw + dq[b, t0 : t0 + BT, h]
                dk2[b, t0 : t0 + BT, h] = dk_raw_b + dk[b, t0 : t0 + BT, h] + dkt
    return dq2, dk2, db2, dg2


def _chunk_local_cumsum(s, chunk_size, reverse=False):
    """chunk 内 cumsum（沿 S 轴，逐 (b, h, dk)），reverse 为从后向前累加。"""
    B, S, H, DK = s.shape
    out = torch.empty_like(s)
    NT = S // chunk_size
    for t in range(NT):
        blk = s[:, t * chunk_size : (t + 1) * chunk_size]
        if reverse:
            out[:, t * chunk_size : (t + 1) * chunk_size] = torch.cumsum(blk.flip(1), dim=1).flip(1)
        else:
            out[:, t * chunk_size : (t + 1) * chunk_size] = torch.cumsum(blk, dim=1)
    return out


def _golden_selfcheck():
    """交叉校验 golden：逐子块循环版 vs fp64 chunk 级 masked-GEMM 闭式
    （含转置下三角方向），抓求和顺序无关的轴/方向类笔误。"""
    torch.manual_seed(7)
    B, S, H, DK, CS = 2, 128, 3, 64, 64
    mk = lambda *s: torch.randn(*s, dtype=torch.float64)  # noqa: E731
    q, k, g, dq, dk, dg = mk(B, S, H, DK), mk(B, S, H, DK), mk(B, S, H, DK), mk(B, S, H, DK), mk(B, S, H, DK), mk(B, S, H, DK)
    beta, db = mk(B, S, H), mk(B, S, H)
    dAqk, dAkk = mk(B, S, H, CS), mk(B, S, H, CS)
    loop = golden_chunk_bwd_intra(q, k, g, beta, dAqk, dAkk, dq, dk, db, dg, CS, 64)

    BT = CS
    NT = S // BT
    tri = torch.tril(torch.ones(BT, BT, dtype=torch.float64))

    def _chunk(x):
        return x.view(B, NT, BT, H, DK).permute(0, 1, 3, 2, 4)  # [B, NT, H, BT, DK]

    qc, kc, gc, dqc, dkc, dgc = _chunk(q), _chunk(k), _chunk(g), _chunk(dq), _chunk(dk), _chunk(dg)
    bc = beta.view(B, NT, BT, H).permute(0, 1, 3, 2)  # [B, NT, H, BT]
    Aqc = dAqk.view(B, NT, BT, H, BT).permute(0, 1, 3, 2, 4)  # [B, NT, H, R, C]
    Akc = dAkk.view(B, NT, BT, H, BT).permute(0, 1, 3, 2, 4)
    gexp = torch.exp2(gc)
    kneg = kc * torch.exp2(-gc)
    # dA 的下三角掩码（含对角线）：[R=t_r, C=t_c]
    Aqc_tril = Aqc * tri[None, None, None]
    Akc_tril = Akc * tri[None, None, None]
    # dq2_intra[r,k] = sum_c tril[r,c]*dA[r,c]*kneg[c,k] * gexp[r,k]
    dq2_intra = torch.einsum("bnhrc,bnhck,bnhrk->bnhrk", Aqc_tril, kneg, gexp)
    dk2_intra = torch.einsum("bnhrc,bnhck,bnhrk->bnhrk", Akc_tril, kneg, gexp)
    qge = qc * gexp
    kbge = kc * bc.unsqueeze(-1) * gexp
    # dktq[r,k] = sum_c tril[c,r]*dA[c,r]*qge[c,k]（转置下三角 = 上游 dA[t_j,t_r]）
    dktq = torch.einsum("bnhcr,bnhck->bnhrk", Aqc_tril, qge)
    dktk = torch.einsum("bnhcr,bnhck->bnhrk", Akc_tril, kbge)
    dkt = (dktq + dktk) * torch.exp2(-gc)
    dg2i = qc * dq2_intra + (dk2_intra * bc.unsqueeze(-1) - dkt) * kc + dgc
    dq2v = dq2_intra + dqc
    dk2v = dk2_intra * bc.unsqueeze(-1) + dkc + dkt
    # db2 用乘 beta 之前、加 dk 之前的 dk2_intra（原始 rowsum）
    db2v = (dk2_intra * kc).sum(-1)  # [B, NT, H, BT]
    db2v = db2v.permute(0, 1, 3, 2).reshape(1, B, S, H)  # NK=1

    def _back(x):
        return x.permute(0, 1, 3, 2, 4).reshape(B, S, H, DK)

    vec = (_back(dq2v), _back(dk2v), db2v, _back(dg2i))
    names = ("dq2", "dk2", "db2", "dg2")
    ok = True
    for nm, a, r in zip(names, loop, vec):
        diff = (a - r).abs().max().item()
        scale = r.abs().max().item() + 1e-30
        print(f"[GOLDEN-SELFCHECK] {nm}: max_abs_diff={diff:.3e} rel={diff / scale:.3e}")
        ok &= diff < 1e-6 * max(scale, 1.0)
    print(f"[GOLDEN-SELFCHECK] {'PASS' if ok else 'FAIL'} (loop golden == fp64 chunk-level closed form)")
    return ok


# ============================================================================
# 精度标准（混合容差双门限，阈值只按 dtype）
# ============================================================================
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
    |actual-golden| <= atol + rtol*|golden| 统计 matched_ratio。"""
    atol, rtol, max_abs_limit, required_ratio = get_precision(dtype)
    a = actual.detach().cpu()
    g = golden.detach().cpu()
    if atol == 0.0 and rtol == 0.0:  # 整型精确匹配
        mism = (a != g).sum().item()
        return mism == 0, 1.0 - mism / max(a.numel(), 1), (0.0 if mism == 0 else float("inf"))
    a, g = a.float(), g.float()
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
    return (ratio >= required_ratio and max_abs <= max_abs_limit), ratio, max_abs


# ============================================================================
# 输入构造 + 逐输出比对（host 侧边界：db2.sum(0)+db、reverse chunk cumsum）
# ============================================================================
def _make_inputs(
    B,
    S,
    H,
    DK,
    chunk_size,
    seed=0,
    scale=1.0,
    shift=0.0,
    add_scale=1.0,
    add_shift=0.0,
    beta_shift=0.0,
):
    """CPU 侧构造 10 输入（randn × scale + shift；dq/dk/db/dg 另乘 add_scale
    加 add_shift，用于值域变体且不放大 GEMM 操作数；beta 另加 beta_shift，
    只走线性通道）。"""
    gen = torch.Generator().manual_seed(seed)
    mk = lambda *s: torch.randn(*s, generator=gen, dtype=torch.float32) * scale + shift  # noqa: E731
    return (
        mk(B, S, H, DK),
        mk(B, S, H, DK),
        mk(B, S, H, DK),
        mk(B, S, H) + beta_shift,
        mk(B, S, H, chunk_size),
        mk(B, S, H, chunk_size),
        mk(B, S, H, DK) * add_scale + add_shift,
        mk(B, S, H, DK) * add_scale + add_shift,
        mk(B, S, H) * add_scale + add_shift,
        mk(B, S, H, DK) * add_scale + add_shift,
    )


def _compare_outputs(level, name, out, ref, db_cpu, chunk_size):
    """out = kernel 4 输出（NPU）；ref = golden 4 输出（CPU）；db_cpu = 初始 db。
    比对口径：dq2/dk2 直接比，db 比 db2.sum(0)+db，dg 比 reverse chunk_local_cumsum(dg2)。"""
    dq2_a, dk2_a, db2_a, dg2_a = out
    dq2_a, dk2_a, db2_a, dg2_a = dq2_a.cpu(), dk2_a.cpu(), db2_a.cpu(), dg2_a.cpu()
    dq2_r, dk2_r, db2_r, dg2_r = ref
    db_a = db2_a.sum(0) + db_cpu
    db_r = db2_r.sum(0) + db_cpu
    dg_a = _chunk_local_cumsum(dg2_a, chunk_size, reverse=True)
    dg_r = _chunk_local_cumsum(dg2_r, chunk_size, reverse=True)
    ok = True
    for oname, a, r in (("dq2", dq2_a, dq2_r), ("dk2", dk2_a, dk2_r), ("db", db_a, db_r), ("dg", dg_a, dg_r)):
        passed, ratio, mabs = check_precision(a, r, "float32")
        tag = "[PRECISION_PASS]" if passed else "[PRECISION_FAIL]"
        print(f"{tag} {level}:{name} out={oname} matched_ratio={ratio:.6f} max_abs={mabs:.3e}")
        ok = ok and passed
    return ok


# ============================================================================
# L0 门槛测试（5 用例，全 fp32、block 整除）
# ============================================================================
# (name, B, S, H, DK, chunk_size, block_DK)
L0_CASES = [
    ("l0_smoke", 1, 128, 2, 64, 64, 64),
    ("l0_multi_chunk_head", 1, 512, 4, 128, 64, 64),
    ("l0_benchmark", 1, 8192, 8, 128, 64, 64),
    ("l0_chunk32", 2, 128, 2, 64, 32, 64),
    ("l0_multibatch_dk64", 2, 256, 4, 64, 64, 64),
]


def _run_l0_case(name, B, S, H, DK, chunk_size, block_DK):
    q, k, g, beta, dAqk, dAkk, dq, dk, db, dg = _make_inputs(B, S, H, DK, chunk_size, seed=zlib.crc32(name.encode()))
    ref = golden_chunk_bwd_intra(q, k, g, beta, dAqk, dAkk, dq, dk, db, dg, chunk_size, block_DK)
    t0 = time.time()
    out = chunk_bwd_intra_bwd(
        q.to(DEVICE),
        k.to(DEVICE),
        g.to(DEVICE),
        beta.to(DEVICE),
        dAqk.to(DEVICE),
        dAkk.to(DEVICE),
        dq.to(DEVICE),
        dk.to(DEVICE),
        db.to(DEVICE),
        dg.to(DEVICE),
        chunk_size=chunk_size,
        block_DK=block_DK,
    )
    torch.npu.synchronize()
    sec = time.time() - t0
    print(f"[INFO] l0:{name} shape=({B},{S},{H},{DK}) chunk={chunk_size} kernel(+JIT) {sec:.1f}s")
    return _compare_outputs("l0", name, out, ref, db, chunk_size)


def test_chunk_bwd_intra_l0():
    """L0 门槛测试：五个规则用例（阻塞判定）。"""
    ok = True
    for name, B, S, H, DK, chunk_size, block_DK in L0_CASES:
        try:
            ok = _run_l0_case(name, B, S, H, DK, chunk_size, block_DK) and ok
        except Exception as e:  # noqa: BLE001
            print(f"[PRECISION_FAIL] l0:{name} exception: {e}")
            ok = False
    return ok


# ============================================================================
# L1 功能测试（阻塞）：支持域契约内参数组合 + 值域变体。
# 支持域契约（S % chunk == 0、DK % block_DK == 0）使经典"尾块/非对齐"不可表达，
# 非对齐维度映射到本算子的真实变量轴（同族 wy_fast_bwd 先例）：
#   TAIL-1   -> H=9 奇步长（beta strided read / db2 strided write 的奇数步长轴）
#   TAIL-MID -> DK=96 + block_DK=32（NK=3 奇数中档分块）
#   PRIME    -> H=5 质数 head
#   EDGE     -> B=1,S=64,H=1,DK=64（GRID=1 退化 + H=1 strided 写陷阱轴）
# ============================================================================
COVERAGE_CATEGORY = "Fusion"


def _run_case(
    level,
    name,
    B,
    S,
    H,
    DK,
    chunk_size,
    block_DK,
    block_BC=16,
    scale=1.0,
    shift=0.0,
    add_scale=1.0,
    add_shift=0.0,
    beta_shift=0.0,
):
    """L0/L1 单用例：跑 kernel + golden 逐输出比对（host 侧边界口径）。"""
    q, k, g, beta, dAqk, dAkk, dq, dk, db, dg = _make_inputs(
        B,
        S,
        H,
        DK,
        chunk_size,
        seed=zlib.crc32(name.encode()),
        scale=scale,
        shift=shift,
        add_scale=add_scale,
        add_shift=add_shift,
        beta_shift=beta_shift,
    )
    ref = golden_chunk_bwd_intra(q, k, g, beta, dAqk, dAkk, dq, dk, db, dg, chunk_size, block_DK)
    t0 = time.time()
    out = chunk_bwd_intra_bwd(
        q.to(DEVICE),
        k.to(DEVICE),
        g.to(DEVICE),
        beta.to(DEVICE),
        dAqk.to(DEVICE),
        dAkk.to(DEVICE),
        dq.to(DEVICE),
        dk.to(DEVICE),
        db.to(DEVICE),
        dg.to(DEVICE),
        chunk_size=chunk_size,
        block_BC=block_BC,
        block_DK=block_DK,
    )
    torch.npu.synchronize()
    sec = time.time() - t0
    print(f"[INFO] {level}:{name} shape=({B},{S},{H},{DK}) chunk={chunk_size} bDK={block_DK} ({sec:.1f}s)")
    return _compare_outputs(level, name, out, ref, db, chunk_size)


# (name, B, S, H, DK, chunk, bDK, bBC, scale, shift, add_scale, add_shift, beta_shift, tags)
L1_CASES = [
    ("l1_aligned", 1, 256, 2, 64, 64, 64, 16, 1.0, 0.0, 1.0, 0.0, 0.0, ["D-DTYPE-fp32", "D-SHAPE-ALIGNED"]),
    ("l1_tail1", 1, 256, 9, 64, 64, 64, 16, 1.0, 0.0, 1.0, 0.0, 0.0, ["D-DTYPE-fp32", "D-SHAPE-TAIL-1"]),
    ("l1_tailmid", 1, 192, 4, 96, 64, 32, 16, 1.0, 0.0, 1.0, 0.0, 0.0, ["D-DTYPE-fp32", "D-SHAPE-TAIL-MID", "D-PARAM-block_DK"]),
    ("l1_prime", 2, 128, 5, 64, 64, 64, 16, 1.0, 0.0, 1.0, 0.0, 0.0, ["D-DTYPE-fp32", "D-SHAPE-PRIME"]),
    ("l1_edge", 1, 64, 1, 64, 64, 64, 16, 1.0, 0.0, 1.0, 0.0, 0.0, ["D-DTYPE-fp32", "D-SHAPE-EDGE"]),
    ("l1_vr_s", 1, 128, 2, 64, 64, 64, 16, 0.25, 0.0, 1.0, 0.0, 0.0, ["D-VALRANGE-S"]),
    ("l1_vr_m", 1, 128, 2, 64, 64, 64, 16, 1.0, 0.0, 1.0, 0.0, 0.0, ["D-VALRANGE-M"]),
    ("l1_vr_l", 1, 128, 2, 64, 64, 64, 16, 1.0, 0.0, 1.0, 8.0, 0.0, ["D-VALRANGE-L"]),
    ("l1_vr_asym", 1, 128, 2, 64, 64, 64, 16, 1.0, 0.0, 1.0, 3.0, 2.0, ["D-VALRANGE-ASYM"]),
    ("l1_chunk32", 2, 160, 4, 64, 32, 64, 16, 1.0, 0.0, 1.0, 0.0, 0.0, ["D-PARAM-chunk_size"]),
    ("l1_block_dk32", 1, 256, 2, 64, 64, 32, 16, 1.0, 0.0, 1.0, 0.0, 0.0, ["D-PARAM-block_DK"]),
    ("l1_block_bc8", 1, 256, 2, 64, 64, 64, 8, 1.0, 0.0, 1.0, 0.0, 0.0, ["D-PARAM-block_BC"]),
]


# ============================================================================
# r9 新增回归（阻塞层，走既有 assert 判定路径，非 print-only）：
#   1. l1_headwise_diff     多 Head 差异化输入（各 Head 分布/尺度不同，
#                           验证跨 Head 无串扰）
#   2. l1_head_isolation    相邻 Head 写回隔离（各 Head beta 强对比，
#                           验证 db2 单列写回不覆盖相邻 Head 的 4 字节）
#   3. l1_slot_reuse_chain  连续槽位复用（连续多任务复用 ping-pong 槽位，
#                           验证对齐缓冲区无残留）
#   4. l1_h1_fast           H=1 快路径回归（r9 的 H=1 分支保留 r7 原
#                           紧凑列搬运实现，须继续全过；本轮补充的覆盖）
# ============================================================================
def _make_inputs_headwise(B, S, H, DK, chunk_size, seed=0, head_scale=1.0, beta_head_shift=0.0, beta_pos_scale=0.0):
    """按 Head 差异化构造输入：每个 Head 用独立随机分布并按 (1+h*head_scale)
    缩放 q/k/g，beta 另加逐 Head 常量 beta_head_shift 与沿 S 的位置周期项
    beta_pos_scale*(s%3)。任何跨 Head 串扰（beta 列读串头、db2 单列写回越界）
    都会在对应 Head 上产生远大于容差的误差，被阻塞比对直接抓住。"""
    gen = torch.Generator().manual_seed(seed)
    mk = lambda *s: torch.randn(*s, generator=gen, dtype=torch.float32)  # noqa: E731
    q = torch.zeros(B, S, H, DK, dtype=torch.float32)
    k = torch.zeros(B, S, H, DK, dtype=torch.float32)
    g = torch.zeros(B, S, H, DK, dtype=torch.float32)
    dq = torch.zeros(B, S, H, DK, dtype=torch.float32)
    dk = torch.zeros(B, S, H, DK, dtype=torch.float32)
    dg = torch.zeros(B, S, H, DK, dtype=torch.float32)
    beta = torch.zeros(B, S, H, dtype=torch.float32)
    for h in range(H):
        sc = 1.0 + h * head_scale
        q[:, :, h] = mk(B, S, DK) * sc
        k[:, :, h] = mk(B, S, DK) * sc
        g[:, :, h] = mk(B, S, DK) * (0.5 + 0.1 * h)
        dq[:, :, h] = mk(B, S, DK)
        dk[:, :, h] = mk(B, S, DK)
        dg[:, :, h] = mk(B, S, DK)
        beta[:, :, h] = mk(B, S) + beta_head_shift * h
    if beta_pos_scale != 0.0:
        for s in range(S):
            beta[:, s, :] += beta_pos_scale * (s % 3)
    dAqk = mk(B, S, H, chunk_size)
    dAkk = mk(B, S, H, chunk_size)
    db = mk(B, S, H)
    return q, k, g, beta, dAqk, dAkk, dq, dk, db, dg


def _run_case_inputs(level, name, inputs, chunk_size, block_BC, block_DK):
    """与 _run_case 相同的比对口径，但输入由调用方预先构造（r9 回归用）。"""
    q, k, g, beta, dAqk, dAkk, dq, dk, db, dg = inputs
    ref = golden_chunk_bwd_intra(q, k, g, beta, dAqk, dAkk, dq, dk, db, dg, chunk_size, block_DK)
    t0 = time.time()
    out = chunk_bwd_intra_bwd(
        q.to(DEVICE),
        k.to(DEVICE),
        g.to(DEVICE),
        beta.to(DEVICE),
        dAqk.to(DEVICE),
        dAkk.to(DEVICE),
        dq.to(DEVICE),
        dk.to(DEVICE),
        db.to(DEVICE),
        dg.to(DEVICE),
        chunk_size=chunk_size,
        block_BC=block_BC,
        block_DK=block_DK,
    )
    torch.npu.synchronize()
    sec = time.time() - t0
    print(f"[INFO] {level}:{name} chunk={chunk_size} bDK={block_DK} ({sec:.1f}s)")
    return _compare_outputs(level, name, out, ref, db, chunk_size)


def _run_l1_specials():
    """r9 新增回归（阻塞）：四类专用用例走既有 PRECISION_PASS 断言路径。"""
    ok = True

    def _one(name, builder, *a, **kw):
        nonlocal ok
        try:
            inputs = builder(*a, **kw)
            ok = _run_case_inputs("l1", name, inputs, kw.get("chunk_size", 64), 16, kw.get("block_DK", 64)) and ok
        except Exception as e:  # noqa: BLE001
            print(f"[PRECISION_FAIL] l1:{name} exception: {e}")
            ok = False

    # 1. 多 Head 差异化输入：H=8 快路径，各 Head 独立分布 + 不同尺度。
    #    （幅度保持在本套件容差量级内：跨 Head 串扰会产生 O(1) 级误差，
    #    仍远大于 1e-2 帽，可被阻塞比对直接抓住。）
    _one(
        "l1_headwise_diff",
        _make_inputs_headwise,
        1,
        256,
        8,
        128,
        64,
        seed=zlib.crc32(b"r9_headwise_diff"),
        head_scale=0.2,
        beta_head_shift=0.3,
    )
    # 2. 相邻 Head 写回隔离：H=8 快路径，beta 逐 Head 常数差异（0.5*h），
    #    任何 db2 单列写回越过当前 Head 的 4 字节都会被 db 逐 Head 比对抓住
    #    （相邻 Head 的 db2 值随 k 的逐 Head 缩放而显著不同）。
    _one(
        "l1_head_isolation",
        _make_inputs_headwise,
        1,
        128,
        8,
        128,
        64,
        seed=zlib.crc32(b"r9_head_isolation"),
        head_scale=0.15,
        beta_head_shift=0.5,
    )
    # 3. 连续槽位复用：S=2048 H=8 -> 256 task / 20 core，每核 12~13 任务、
    #    ping-pong 槽位复用 >=6 次；beta 沿 S 加 1.0*(s%3) 位置周期项，
    #    对齐缓冲区/槽位残留会立即产生 O(10) 的误差（远大于 1e-2 帽）。
    _one(
        "l1_slot_reuse_chain",
        _make_inputs_headwise,
        1,
        2048,
        8,
        128,
        64,
        seed=zlib.crc32(b"r9_slot_reuse"),
        head_scale=0.1,
        beta_head_shift=0.2,
        beta_pos_scale=1.0,
    )
    # 4. H=1 快路径（r9 的 H=1 分支 = r7 原紧凑列搬运实现）：DK=128 快路径
    #    门 + H=1，标准随机输入。
    _one(
        "l1_h1_fast",
        _make_inputs_headwise,
        1,
        128,
        1,
        128,
        64,
        seed=zlib.crc32(b"r9_h1_fast"),
        head_scale=0.0,
        beta_head_shift=0.0,
    )
    return ok


def test_chunk_bwd_intra_l1():
    """L1 功能测试：支持域内的参数组合（奇步长 head / DK 中档 / 质数 head /
    GRID=1 退化 / 四类值域 / chunk32 / block_DK32 / block_BC 语义保留）
    + r9 新增四类回归（多 Head 差异化 / 相邻 Head 写回隔离 / 连续槽位复用 /
    H=1 快路径）。阻塞层，失败计入退出码。"""
    ok = True
    for name, B, S, H, DK, cs, bDK, bBC, scale, shift, add_scale, add_shift, beta_shift, _tags in L1_CASES:
        try:
            ok = (
                _run_case(
                    "l1",
                    name,
                    B,
                    S,
                    H,
                    DK,
                    cs,
                    bDK,
                    block_BC=bBC,
                    scale=scale,
                    shift=shift,
                    add_scale=add_scale,
                    add_shift=add_shift,
                    beta_shift=beta_shift,
                )
                and ok
            )
        except Exception as e:  # noqa: BLE001
            print(f"[PRECISION_FAIL] l1:{name} exception: {e}")
            ok = False
    ok = _run_l1_specials() and ok
    return ok


# ============================================================================
# L2 负向测试（非阻塞）：非法输入必须以 ValueError 被 host 门禁拒绝
# （全部在 CPU 元数据检查阶段完成，不触碰 NPU、不触发 JIT 编译）。
# ============================================================================
def _make_l2_call(kind):
    """构造非法输入并调用算子（期望 ValueError）。"""
    if kind == "dtype_fp16":
        ins = _make_inputs(1, 64, 2, 64, 64, seed=1)
        return chunk_bwd_intra_bwd(*[t.half().to(DEVICE) for t in ins])
    if kind == "dtype_fp64":
        ins = _make_inputs(1, 64, 2, 64, 64, seed=1)
        return chunk_bwd_intra_bwd(*[t.double().to(DEVICE) for t in ins])
    if kind == "s_not_div":
        ins = _make_inputs(1, 100, 2, 64, 64, seed=1)
        return chunk_bwd_intra_bwd(*[t.to(DEVICE) for t in ins])
    if kind == "dk_not_div":
        ins = _make_inputs(1, 128, 2, 100, 64, seed=1)
        return chunk_bwd_intra_bwd(*[t.to(DEVICE) for t in ins], block_DK=64)
    if kind == "chunk_bad":
        ins = _make_inputs(1, 128, 2, 64, 64, seed=1)
        return chunk_bwd_intra_bwd(*[t.to(DEVICE) for t in ins], chunk_size=48)
    if kind == "block_dk_bad":
        ins = _make_inputs(1, 128, 2, 64, 64, seed=1)
        return chunk_bwd_intra_bwd(*[t.to(DEVICE) for t in ins], block_DK=128)
    if kind == "da_lastdim":
        ins = _make_inputs(1, 128, 2, 64, 64, seed=1)
        q, k, g, beta, dAqk, dAkk, dq, dk, db, dg = ins
        dAqk = torch.randn(1, 128, 2, 32)  # last dim != chunk_size
        dAkk = torch.randn(1, 128, 2, 32)
        return chunk_bwd_intra_bwd(*[t.to(DEVICE) for t in (q, k, g, beta, dAqk, dAkk, dq, dk, db, dg)])
    if kind == "noncontig":
        ins = _make_inputs(1, 128, 2, 64, 64, seed=1)
        q, k, g, beta, dAqk, dAkk, dq, dk, db, dg = ins
        q_nc = q.transpose(1, 2).contiguous().transpose(1, 2)  # 同值但非连续
        return chunk_bwd_intra_bwd(q_nc.to(DEVICE), *[t.to(DEVICE) for t in (k, g, beta, dAqk, dAkk, dq, dk, db, dg)])
    if kind == "dim3":
        ins = _make_inputs(1, 64, 2, 64, 64, seed=1)
        q, k, g, beta, dAqk, dAkk, dq, dk, db, dg = ins
        return chunk_bwd_intra_bwd(q[0].to(DEVICE), *[t.to(DEVICE) for t in (k, g, beta, dAqk, dAkk, dq, dk, db, dg)])
    if kind == "shape_mismatch":
        ins = _make_inputs(1, 128, 2, 64, 64, seed=1)
        q, k, g, beta, dAqk, dAkk, dq, dk, db, dg = ins
        k_bad = torch.randn(1, 64, 2, 64)
        return chunk_bwd_intra_bwd(q.to(DEVICE), k_bad.to(DEVICE), *[t.to(DEVICE) for t in (g, beta, dAqk, dAkk, dq, dk, db, dg)])
    raise ValueError(f"unknown l2 kind {kind}")


L2_CASES = [
    ("l2_dtype_fp16", "dtype_fp16", ["D-EXC-DTYPE"]),
    ("l2_dtype_fp64", "dtype_fp64", ["D-EXC-DTYPE"]),
    ("l2_s_not_div", "s_not_div", ["D-EXC-SHAPE"]),
    ("l2_dk_not_div", "dk_not_div", ["D-EXC-SHAPE"]),
    ("l2_chunk_bad", "chunk_bad", ["D-EXC-SHAPE"]),
    ("l2_block_dk_bad", "block_dk_bad", ["D-EXC-SHAPE"]),
    ("l2_da_lastdim", "da_lastdim", ["D-EXC-SHAPE"]),
    ("l2_noncontig", "noncontig", ["D-EXC-SHAPE"]),
    ("l2_dim3", "dim3", ["D-EXC-SHAPE"]),
    ("l2_shape_mismatch", "shape_mismatch", ["D-EXC-SHAPE"]),
]


def test_chunk_bwd_intra_l2():
    """L2 负向：非法 dtype/shape 必须以 ValueError 拒绝。
    正确拒绝 = [BOUNDARY_PASS]；异常类型不符或静默接受 = [BOUNDARY_WARN]；
    均非阻塞，只记录。"""
    ok = True
    for name, kind, _tags in L2_CASES:
        try:
            _make_l2_call(kind)
            torch.npu.synchronize()
            print(f"[BOUNDARY_WARN] l2:{name}: invalid input silently accepted")
            ok = False
        except ValueError as e:
            print(f"[BOUNDARY_PASS] l2:{name}: correctly rejected (ValueError: {e})")
        except Exception as e:  # noqa: BLE001
            print(f"[BOUNDARY_WARN] l2:{name}: rejected with wrong exception type ({type(e).__name__}: {e})")
            ok = False
    return ok


# ============================================================================
# Boundary 特殊值（非阻塞）：合法输入的 INF/NAN/零/极值，按 fp32 精度标准比对。
# 特殊值只注入加性通道（dq/dk/dg/db），避免 GEMM 中 0×inf→nan 的掩码传播歧义；
# 稀疏单点注入保证"至少一个特殊值、至少一个有限值"。
# ============================================================================
def _make_boundary_inputs(kind):
    B, S, H, DK, CS = 1, 128, 2, 64, 64
    ins = list(_make_inputs(B, S, H, DK, CS, seed=zlib.crc32(("bnd_" + kind).encode())))
    q, k, g, beta, dAqk, dAkk, dq, dk, db, dg = ins
    if kind == "zero":
        return [torch.zeros_like(t) for t in ins]
    if kind == "inf":
        dq[0, 3, 0, 5] = float("inf")
        dg[0, 7, 1, 9] = -float("inf")
    elif kind == "nan":
        dk[0, 2, 0, 3] = float("nan")
        db[0, 4, 1] = float("nan")
    elif kind == "dbound":
        # g 第 0 列在 chunk 内线性渐变 -40 -> +40：衰减比 2^(g[t_r]-g[t_c])
        # 最大 2^80 ≈ 1.2e24（fp32 可表示、不溢出），输出达 1e24 量级，
        # 超出 1e-2 绝对误差帽 → 预期 WARN（值域超帽，非实现缺陷）。
        t = torch.arange(S)
        g[0, t, 0, 0] = -40.0 + 80.0 * (t % 64) / 63.0
    else:
        raise ValueError(f"unknown boundary kind {kind}")
    return ins


BOUNDARY_CASES = [
    ("bnd_zero", "zero", ["D-SPECIAL-ZERO"]),
    ("bnd_inf", "inf", ["D-SPECIAL-INF"]),
    ("bnd_nan", "nan", ["D-SPECIAL-NAN"]),
    ("bnd_dbound", "dbound", ["D-SPECIAL-DBOUND"]),
]


def test_chunk_bwd_intra_boundary():
    """Boundary 特殊值（合法输入）：按精度验收标准比对（与 L0/L1 同套 fp32
    阈值）。精度过 = [BOUNDARY_PASS]，精度不过/异常 = [BOUNDARY_WARN]；
    非阻塞。g=±88 时 2^g≈3e26，输出量级超出 1e-2 绝对误差帽，预期 WARN
    （门禁尺度限制，非实现缺陷，同族 wy 先例）。"""
    warns = []

    def _run(name, kind):
        try:
            ins = _make_boundary_inputs(kind)
            ref = golden_chunk_bwd_intra(*ins, chunk_size=64, block_DK=64)
            out = chunk_bwd_intra_bwd(*[t.to(DEVICE) for t in ins], chunk_size=64, block_DK=64)
            ok_all = _compare_outputs_boundary("boundary", name, out, ref, ins[8], 64)
            if not ok_all:
                warns.append(name)
        except Exception as e:  # noqa: BLE001
            print(f"[BOUNDARY_WARN] boundary:{name} exception: {e}")
            warns.append(name)

    for name, kind, _tags in BOUNDARY_CASES:
        _run(name, kind)
    return warns


def _compare_outputs_boundary(level, name, out, ref, db_cpu, chunk_size):
    """Boundary 版比对：与 _compare_outputs 相同口径，但打 [BOUNDARY_*] 标记。"""
    dq2_a, dk2_a, db2_a, dg2_a = out
    dq2_a, dk2_a, db2_a, dg2_a = dq2_a.cpu(), dk2_a.cpu(), db2_a.cpu(), dg2_a.cpu()
    dq2_r, dk2_r, db2_r, dg2_r = ref
    db_a = db2_a.sum(0) + db_cpu
    db_r = db2_r.sum(0) + db_cpu
    dg_a = _chunk_local_cumsum(dg2_a, chunk_size, reverse=True)
    dg_r = _chunk_local_cumsum(dg2_r, chunk_size, reverse=True)
    ok = True
    for oname, a, r in (("dq2", dq2_a, dq2_r), ("dk2", dk2_a, dk2_r), ("db", db_a, db_r), ("dg", dg_a, dg_r)):
        passed, ratio, mabs = check_precision(a, r, "float32")
        tag = "PASS" if passed else "WARN"
        print(f"[BOUNDARY_{tag}] {level}:{name} out={oname} matched_ratio={ratio:.6f} max_abs={mabs:.3e}")
        ok = ok and passed
    return ok


# ============================================================================
# 覆盖汇总：checker 自动统计用例 tags；Fusion 类无豁免维度
# ============================================================================
COVERAGE_MANIFEST = {}

COVERAGE_NA = {}  # Fusion 类别：全部 19 个强制维度都必须覆盖，无可豁免


# ============================================================================
# 主函数：--level 分发 + 退出码（仅 L0/L1 阻塞）
# ============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", default="l0", choices=["l0", "l1", "l2", "boundary", "all"])
    args = parser.parse_args()

    tilelang.disable_cache()  # 禁用编译缓存，避免旧产物干扰
    torch.manual_seed(0)

    if not _golden_selfcheck():
        print("golden self-check FAILED -- abort")
        sys.exit(1)

    blocking_ok = True  # 仅 L0/L1 计入退出码
    if args.level in ("l0", "all"):
        blocking_ok &= test_chunk_bwd_intra_l0()
    if args.level in ("l1", "all"):
        blocking_ok &= test_chunk_bwd_intra_l1()
    if args.level in ("l2", "all"):
        test_chunk_bwd_intra_l2()  # 负向测试：仅记录，非阻塞
    if args.level in ("boundary", "all"):
        test_chunk_bwd_intra_boundary()  # 特殊值：仅记录，非阻塞

    if blocking_ok:
        print("Test Passed!")  # L0/L1 全过；据此（退出码 + 该行）判定
        sys.exit(0)
    sys.exit(1)


if __name__ == "__main__":
    main()
