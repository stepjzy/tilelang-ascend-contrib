"""chunk_bwd_intra: KDA chunked intra-attention backward on Ascend 910B3.

C1 of Flash run flash_chunk_bwd_intra_r4 (user-specified correction round):
the r3 C1 fused kernel (fixed 20 C/V groups, ping-pong GM slots, manual
cross flags) is kept, and the Vector 64x64 work is split ACROSS THE TWO
AIVs OF EACH AI CORE via an EXPLICIT vid (user scheme):

  * Kernel launches in the default NPU form (T.Kernel(CORES, is_npu=True),
    threads omitted): the codegen emits KERNEL_TYPE_MIX_AIC_1_2 -- ONE AIC
    (Cube) + TWO AIVs (Vector) per AI core, i.e. the 40-AIV configuration
    the user scheme asks for.  This is the DSL-accessible spelling of
    "threads=2": in developer mode (threads=2) the vid var is NOT exposed
    by the DSL (T.Kernel unpacks a single Var; T.get_thread_binding is out
    of range; verified in this run), while the default form unpacks
    (cid, vid) directly.  AscendVidReduction is NOT active here (it only
    keys on threadIdx.x), so nothing is auto-split: every vid use below
    is EXPLICIT DSL code.
  * Every 64x64 Vector task is split along the token axis into TWO 32x64
    CONTIGUOUS blocks (BC = BT // 2): AIV vid processes rows
    [vid*BC, (vid+1)*BC) of the gate pre-computation AND of the gradient
    epilogue.  No 16x64 strips remain (r3's ~96 4KB copies/task hot spot).
  * Slot writes are disjoint by construction: the two AIVs write row
    ranges [0,BC) and [BC,BT) of each workspace tile, so a single slot has
    no write conflict (user scheme item 3).
  * Cube keeps the FULL 64x64 GEMMs.  On 910B3 MIX_AIC_1_2 the V->C cross
    flag is a GROUP AND event (verified on-device): both AIVs set the SAME
    id after their operand half is ready and the Cube's single wait returns
    only after BOTH sets arrive -- the "cube waits for both AIVs" of user
    scheme item 4, expressed in 8 flag ids (r3 layout:
    IN_READY/IN_FREE/OUT_READY/OUT_FREE x 2 slots).  The C->V direction is
    a broadcast (one Cube set satisfies both AIV waits, verified on-device).
  * All fp32; BSHD layout and chunk_bwd_intra_bwd semantics unchanged.

Deviations recorded in the r4 report: (a) "threads=2" is spelled as the
default NPU launch form because that is the only DSL form that exposes
vid; it emits the same MIX_AIC_1_2 template. (b) block_BC remains in the
signature for proto parity but the kernel now uses BC = BT//2 (32x64 for
the benchmark case); the public default block_BC=16 keeps the tests
unmodified.

Public chunk_bwd_intra_bwd signature/semantics/out_idx unchanged; L2
ValueError rejection semantics unchanged (same _check_shape and host
validation).  Semantic arithmetic per task is bit-identical to the r2
three-kernel chain: every fp32 intermediate that r2 round-tripped through
GM workspaces is bit-identical here (same ops, same order); gexp/negexp
are consumed from the slot instead of a K3 GM re-read, but the VALUES are
the same fp32 tiles produced by the same exp sequence.
"""

import tilelang
import torch
from tilelang import language as T

# 2^g is computed as exp(g * ln2): exp2 has no Ascend backend mapping.
LN2 = 0.6931471805599453

# Expert manual-sync pass set (user scheme): keep in-core AUTO_SYNC
# (mandatory MTE2/MTE3 UB ordering), disable automatic cross-core sync
# and combine; explicit T.Scope + manual cross flags own the C/V protocol.
PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: True,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_SYNC: False,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE: False,
    tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: True,
}

# Cross-core flag ids (hardware event ids, per-block), r3's 8-id layout:
# flag = BASE + slot.  On 910B3 MIX_AIC_1_2 the V->C flag is a GROUP
# AND event (verified on-device): BOTH AIVs set the SAME id and the Cube
# wait returns only after BOTH sets arrive -- exactly "wait for both AIVs"
# of the user scheme.  The C->V direction is a broadcast: one Cube set
# satisfies the waits of both AIVs (verified on-device).
IN_READY = 0  # V->C (set on MTE3): BOTH AIVs wrote their operand halves
IN_FREE = 2  # C->V (set on FIX):  cube consumed the input slot
OUT_READY = 4  # C->V (set on FIX):  cube wrote all fragments of the slot
OUT_FREE = 6  # V->C (set on MTE3): BOTH AIVs consumed their output halves

NSLOT = 2  # ping-pong slots per core (input and output)
CORE_NUM = 20  # physical AI cores on 910B3 (fixed 20 groups, user scheme)


def _check_shape(B, S, H, DK, chunk_size, block_DK):
    """Domain gate: reject inputs outside the supported domain (a trailing
    partial chunk has no defined reverse cumsum boundary, so S % chunk_size
    != 0 is mathematically undefined). block_BC is kept in the signature
    only for proto parity; this kernel processes whole chunks (BC == BT)."""
    if chunk_size not in (32, 64):
        raise ValueError(f"chunk_size={chunk_size} unsupported: must be 32 or 64 (chunked KDA data model)")
    if block_DK not in (32, 64):
        raise ValueError(f"block_DK={block_DK} unsupported: must be 32 or 64")
    if DK % block_DK != 0:
        raise ValueError(f"DK={DK} not divisible by block_DK={block_DK} (exact block split required)")
    if chunk_size > S or S % chunk_size != 0:
        raise ValueError(
            f"S={S} not divisible by chunk_size={chunk_size}: a trailing partial chunk is "
            "mathematically undefined (reverse chunk-local cumsum boundary)"
        )
    if B < 1 or H < 1:
        raise ValueError(f"B={B}, H={H} must be >= 1")


@tilelang.jit(out_idx=[-4, -3, -2, -1], workspace_idx=[-8, -7, -6, -5], pass_configs=PASS_CONFIGS)
def _fused(B, S, H, DK, chunk_size=64, block_BC=16, block_DK=64):
    """Fused single kernel: gates + four gemms + gradient epilogue.

    Default NPU launch form -> MIX_AIC_1_2 (1 AIC + 2 AIVs per core).
    Grid = min(NT*B*H, 20) blocks; each block serially processes its
    contiguous task slice (head-major) with a ping-pong slot protocol.
    The two AIVs of a core split every task along the token axis into two
    BC = BT//2 contiguous row blocks via the explicit vid.

    Slot tile layout per task (input side, ws_in, NTILE_IN = 5*NK tiles):
        5*i_k + 0..2: kneg, qge, kbge (gemm B operands, cube reads)
        5*i_k + 3..4: gexp, negexp        (epilogue gates, vector reads)
    plus two masked [BT, BT] tiles ws_maqk / ws_makk (cube loads to L1
    once per task, reused by both DK iterations).
    Output side (ws_out): NK*4 flat tiles ((cid*2+slot)*NK + i_k)*4 + f,
    f = 0..3 -> dq, dk, dktq, dktk fragments.
    """
    _check_shape(B, S, H, DK, chunk_size, block_DK)
    BT = chunk_size
    # r4 correction (user scheme): each 64x64 Vector task is split into two
    # BC x BK contiguous blocks, one per AIV (BC = BT//2: 32 for BT=64).
    # block_BC stays in the signature for proto parity; the kernel always
    # uses the half-chunk split (deviation recorded in the r4 report).
    BC = BT // 2
    BK = block_DK
    NT = S // BT
    NK = DK // BK
    NTASK = NT * B * H
    CORES = min(NTASK, CORE_NUM)
    TQ = NTASK // CORES
    TR = NTASK % CORES
    NTILE_IN = 5 * NK
    NTILE_OUT = NK * 4
    NS = CORES * NSLOT

    @T.prim_func
    def main(
        q: T.Tensor((B, S, H, DK), "float32"),
        k: T.Tensor((B, S, H, DK), "float32"),
        g: T.Tensor((B, S, H, DK), "float32"),
        beta: T.Tensor((B, S, H), "float32"),
        dAqk: T.Tensor((B, S, H, BT), "float32"),
        dAkk: T.Tensor((B, S, H, BT), "float32"),
        dq: T.Tensor((B, S, H, DK), "float32"),
        dk: T.Tensor((B, S, H, DK), "float32"),
        dg: T.Tensor((B, S, H, DK), "float32"),
        Msk: T.Tensor((BT * BT // 8,), "uint8"),
        ws_maqk: T.Tensor((NS, BT, BT), "float32"),
        ws_makk: T.Tensor((NS, BT, BT), "float32"),
        ws_in: T.Tensor((NS * NTILE_IN, BT, BK), "float32"),
        ws_out: T.Tensor((NS * NTILE_OUT, BT, BK), "float32"),
        dq2: T.Tensor((B, S, H, DK), "float32"),
        dk2: T.Tensor((B, S, H, DK), "float32"),
        db2: T.Tensor((NK, B, S, H), "float32"),
        dg2: T.Tensor((B, S, H, DK), "float32"),
    ):
        with T.Kernel(CORES, is_npu=True) as (cid, vid):
            # contiguous task slice; all three execution units derive the
            # same trip count from this one expression.  vid is the AIV
            # selector (0/1); the Cube scope does not use vid (full GEMM).
            t_start = cid * TQ + T.if_then_else(cid < TR, cid, TR)
            t_count = TQ + T.if_then_else(cid < TR, 1, 0)

            # ---------------- Cube-side buffers ----------------
            aqk_l1 = T.alloc_L1((BT, BT), "float32")
            akk_l1 = T.alloc_L1((BT, BT), "float32")
            kneg_l1 = T.alloc_L1((BT, BK), "float32")
            qge_l1 = T.alloc_L1((BT, BK), "float32")
            kbge_l1 = T.alloc_L1((BT, BK), "float32")
            dq_f = T.alloc_L0C((BT, BK), "float32")
            dk_f = T.alloc_L0C((BT, BK), "float32")
            dktq_f = T.alloc_L0C((BT, BK), "float32")
            dktk_f = T.alloc_L0C((BT, BK), "float32")

            with T.Scope("C"):
                for t in T.serial(t_count):
                    slot = t % NSLOT
                    if t >= NSLOT:
                        # group AND: both AIVs consumed their output halves
                        T.wait_cross_flag(OUT_FREE + slot)
                    # group AND: both AIVs finished their operand halves
                    T.wait_cross_flag(IN_READY + slot)
                    # masked dA tiles: L1-resident across both DK iterations
                    T.copy(ws_maqk[cid * NSLOT + slot, 0:BT, 0:BT], aqk_l1)
                    T.copy(ws_makk[cid * NSLOT + slot, 0:BT, 0:BT], akk_l1)
                    for i_k in T.serial(NK):
                        bo = 5 * i_k
                        T.copy(ws_in[(cid * NSLOT + slot) * NTILE_IN + bo + 0, 0:BT, 0:BK], kneg_l1)
                        T.copy(ws_in[(cid * NSLOT + slot) * NTILE_IN + bo + 1, 0:BT, 0:BK], qge_l1)
                        T.copy(ws_in[(cid * NSLOT + slot) * NTILE_IN + bo + 2, 0:BT, 0:BK], kbge_l1)
                        T.gemm_v0(aqk_l1, kneg_l1, dq_f, init=True, kL0Size=64, use_hf32=False)
                        T.gemm_v0(akk_l1, kneg_l1, dk_f, init=True, kL0Size=64, use_hf32=False)
                        T.gemm_v0(aqk_l1, qge_l1, dktq_f, transpose_A=True, init=True, kL0Size=64, use_hf32=False)
                        T.gemm_v0(akk_l1, kbge_l1, dktk_f, transpose_A=True, init=True, kL0Size=64, use_hf32=False)
                        wo = (cid * NSLOT + slot) * NTILE_OUT + i_k * 4
                        T.copy(dq_f, ws_out[wo + 0, 0:BT, 0:BK])
                        T.copy(dk_f, ws_out[wo + 1, 0:BT, 0:BK])
                        T.copy(dktq_f, ws_out[wo + 2, 0:BT, 0:BK])
                        T.copy(dktk_f, ws_out[wo + 3, 0:BT, 0:BK])
                    # FIX: per-vid flags strictly post-date every L1 load above
                    # (the last fixpipe store depends on the last load)
                    T.set_cross_flag("FIX", IN_FREE + slot)
                    T.set_cross_flag("FIX", OUT_READY + slot)

            # ---------------- Vector-side buffers ----------------
            # prep phase (per-AIV 32x64 half tiles, explicit vid split)
            q_ub = T.alloc_ub((BC, BK), "float32")
            k_ub = T.alloc_ub((BC, BK), "float32")
            g_ub = T.alloc_ub((BC, BK), "float32")
            gexp = T.alloc_ub((BC, BK), "float32")
            negexp = T.alloc_ub((BC, BK), "float32")
            dA_ub = T.alloc_ub((BC, BT), "float32")
            msk_bits = T.alloc_ub((BC * BT // 8,), "uint8")
            bt_v = T.alloc_ub((BC,), "float32")
            bt2d = T.alloc_ub((BC, BK), "float32")
            # epilogue phase (one 32x64 half tile per AIV; aliased with prep
            # by the planner)
            dq_s = T.alloc_ub((BC, BK), "float32")
            dk_s = T.alloc_ub((BC, BK), "float32")
            dktq_s = T.alloc_ub((BC, BK), "float32")
            dktk_s = T.alloc_ub((BC, BK), "float32")
            q_s = T.alloc_ub((BC, BK), "float32")
            k_s = T.alloc_ub((BC, BK), "float32")
            gexp_s = T.alloc_ub((BC, BK), "float32")
            negexp_s = T.alloc_ub((BC, BK), "float32")
            db_t = T.alloc_ub((BC, BK), "float32")
            db_r = T.alloc_ub((BC,), "float32")
            dg_a = T.alloc_ub((BC, BK), "float32")
            dq_in = T.alloc_ub((BC, BK), "float32")
            dk_in = T.alloc_ub((BC, BK), "float32")
            dg_in = T.alloc_ub((BC, BK), "float32")
            tmp_s = T.alloc_ub((BC, BK), "float32")
            dk2b = T.alloc_ub((BC, BK), "float32")
            bt_s = T.alloc_ub((BC,), "float32")
            bt2d_s = T.alloc_ub((BC, BK), "float32")

            with T.Scope("V"):
                T.copy(Msk[vid * (BC * BT // 8) : vid * (BC * BT // 8) + BC * BT // 8], msk_bits)
                # One loop of t_count+1 iterations: iteration t runs the
                # prep of task t (t < t_count) and the epilogue of task
                # t-1 (t >= 1).  This keeps the mandated overlap order
                # (prep(t+1) overlaps cube(t), then epilogue(t)) while the
                # epilogue body appears exactly once.  All flag guards are
                # functions of the loop index t only, identical to the
                # cube-side trip count (t_count), so the protocol cannot
                # deadlock on data-dependent branches.  Every access below
                # is restricted to the vid row half [vid*BC, (vid+1)*BC).
                for t in T.serial(t_count + 1):
                    if t < t_count:
                        slot = t % NSLOT
                        if t >= NSLOT:
                            T.wait_cross_flag(IN_FREE + slot)
                        task = t_start + t
                        i_t = task % NT
                        tmp0 = task // NT
                        bh = tmp0 % H
                        bb = tmp0 // H
                        s0 = i_t * BT
                        r0 = vid * BC
                        # masked dA half tiles: once per task (iteration-invariant)
                        T.copy(dAqk[bb, s0 + r0 : s0 + r0 + BC, bh, 0:BT], dA_ub)
                        T.tile.select(dA_ub, msk_bits, dA_ub, 0.0, "VSEL_TENSOR_SCALAR_MODE")
                        T.copy(dA_ub, ws_maqk[cid * NSLOT + slot, r0 : r0 + BC, 0:BT])
                        T.copy(dAkk[bb, s0 + r0 : s0 + r0 + BC, bh, 0:BT], dA_ub)
                        T.tile.select(dA_ub, msk_bits, dA_ub, 0.0, "VSEL_TENSOR_SCALAR_MODE")
                        T.copy(dA_ub, ws_makk[cid * NSLOT + slot, r0 : r0 + BC, 0:BT])
                        # beta broadcast: once per task (vid half)
                        T.copy(beta[bb, s0 + r0 : s0 + r0 + BC, bh], bt_v)
                        T.tile.broadcast(bt2d, bt_v, axis=1)
                        for i_k in T.serial(NK):
                            d0 = i_k * BK
                            bo = 5 * i_k
                            T.copy(q[bb, s0 + r0 : s0 + r0 + BC, bh, d0 : d0 + BK], q_ub)
                            T.copy(k[bb, s0 + r0 : s0 + r0 + BC, bh, d0 : d0 + BK], k_ub)
                            T.copy(g[bb, s0 + r0 : s0 + r0 + BC, bh, d0 : d0 + BK], g_ub)
                            T.tile.mul(g_ub, g_ub, LN2)
                            T.tile.exp(gexp, g_ub)
                            T.tile.mul(g_ub, g_ub, -1.0)
                            T.tile.exp(negexp, g_ub)
                            # kbge = k * bt2d * gexp  (g_ub borrowed as scratch)
                            T.tile.mul(g_ub, k_ub, bt2d)
                            T.tile.mul(g_ub, g_ub, gexp)
                            T.copy(g_ub, ws_in[(cid * NSLOT + slot) * NTILE_IN + bo + 2, r0 : r0 + BC, 0:BK])
                            # kneg = k * negexp
                            T.tile.mul(k_ub, k_ub, negexp)
                            T.copy(k_ub, ws_in[(cid * NSLOT + slot) * NTILE_IN + bo + 0, r0 : r0 + BC, 0:BK])
                            # qge = q * gexp
                            T.tile.mul(q_ub, q_ub, gexp)
                            T.copy(q_ub, ws_in[(cid * NSLOT + slot) * NTILE_IN + bo + 1, r0 : r0 + BC, 0:BK])
                            T.copy(gexp, ws_in[(cid * NSLOT + slot) * NTILE_IN + bo + 3, r0 : r0 + BC, 0:BK])
                            T.copy(negexp, ws_in[(cid * NSLOT + slot) * NTILE_IN + bo + 4, r0 : r0 + BC, 0:BK])
                        T.set_cross_flag("MTE3", IN_READY + slot)

                    if t >= 1:
                        oslot = (t - 1) % NSLOT
                        T.wait_cross_flag(OUT_READY + oslot)
                        task_e = t_start + t - 1
                        i_te = task_e % NT
                        tmp_e = task_e // NT
                        bh_e = tmp_e % H
                        bb_e = tmp_e // H
                        s0e = i_te * BT
                        r0e = vid * BC
                        obase = (cid * NSLOT + oslot) * NTILE_OUT
                        ibase = (cid * NSLOT + oslot) * NTILE_IN
                        for i_ke in T.serial(NK):
                            d0e = i_ke * BK
                            wo = obase + i_ke * 4
                            gti = 5 * i_ke + 3
                            T.copy(ws_out[wo + 0, r0e : r0e + BC, 0:BK], dq_s)
                            T.copy(ws_out[wo + 1, r0e : r0e + BC, 0:BK], dk_s)
                            T.copy(ws_out[wo + 2, r0e : r0e + BC, 0:BK], dktq_s)
                            T.copy(ws_out[wo + 3, r0e : r0e + BC, 0:BK], dktk_s)
                            T.copy(ws_in[ibase + gti + 0, r0e : r0e + BC, 0:BK], gexp_s)
                            T.copy(ws_in[ibase + gti + 1, r0e : r0e + BC, 0:BK], negexp_s)
                            T.copy(q[bb_e, s0e + r0e : s0e + r0e + BC, bh_e, d0e : d0e + BK], q_s)
                            T.copy(k[bb_e, s0e + r0e : s0e + r0e + BC, bh_e, d0e : d0e + BK], k_s)
                            # ---- epilogue I: gate scale + db2 + dq2 ----
                            T.tile.mul(dq_s, dq_s, gexp_s)
                            T.tile.mul(dk_s, dk_s, gexp_s)
                            T.tile.mul(db_t, dk_s, k_s)
                            T.reduce_sum(db_t, db_r, dim=1, clear=True)
                            T.copy(db_r, db2[i_ke, bb_e, s0e + r0e : s0e + r0e + BC, bh_e])
                            T.tile.mul(dg_a, q_s, dq_s)
                            T.copy(dq[bb_e, s0e + r0e : s0e + r0e + BC, bh_e, d0e : d0e + BK], dq_in)
                            T.tile.add(dq_s, dq_s, dq_in)
                            T.copy(dq_s, dq2[bb_e, s0e + r0e : s0e + r0e + BC, bh_e, d0e : d0e + BK])
                            # ---- epilogue II: dkt / dg2 / dk2 ----
                            T.copy(beta[bb_e, s0e + r0e : s0e + r0e + BC, bh_e], bt_s)
                            T.tile.broadcast(bt2d_s, bt_s, axis=1)
                            T.tile.mul(dk2b, dk_s, bt2d_s)
                            T.tile.add(dktq_s, dktq_s, dktk_s)
                            T.tile.mul(dktq_s, dktq_s, negexp_s)
                            T.copy(dg[bb_e, s0e + r0e : s0e + r0e + BC, bh_e, d0e : d0e + BK], dg_in)
                            T.copy(dk[bb_e, s0e + r0e : s0e + r0e + BC, bh_e, d0e : d0e + BK], dk_in)
                            T.tile.sub(tmp_s, dk2b, dktq_s)
                            T.tile.mul(tmp_s, tmp_s, k_s)
                            T.tile.add(tmp_s, tmp_s, dg_a)
                            T.tile.add(tmp_s, tmp_s, dg_in)
                            T.copy(tmp_s, dg2[bb_e, s0e + r0e : s0e + r0e + BC, bh_e, d0e : d0e + BK])
                            T.tile.add(dk2b, dk2b, dk_in)
                            T.tile.add(dk2b, dk2b, dktq_s)
                            T.copy(dk2b, dk2[bb_e, s0e + r0e : s0e + r0e + BC, bh_e, d0e : d0e + BK])
                        T.set_cross_flag("MTE3", OUT_FREE + oslot)

    return main


_MSK_CACHE = {}


def _get_msk(device, chunk_size):
    """Inclusive-tril bit-packed constant (VSEL selMask convention)."""
    key = (str(device), chunk_size)
    if key not in _MSK_CACHE:
        n = chunk_size * chunk_size
        m = torch.tril(torch.ones(chunk_size, chunk_size, dtype=torch.uint8), 0).reshape(-1)
        bits = torch.zeros(n // 8, dtype=torch.uint8)
        for b in range(8):
            bits |= (m[b::8] << b).to(torch.uint8)
        _MSK_CACHE[key] = bits.to(device)
    return _MSK_CACHE[key]


def chunk_bwd_intra(B, S, H, DK, chunk_size=64, block_BC=16, block_DK=64):
    """JIT factory retained for source compatibility; returns the fused
    kernel factory."""
    return _fused(B, S, H, DK, chunk_size, block_BC, block_DK)


def chunk_bwd_intra_bwd(q, k, g, beta, dAqk, dAkk, dq, dk, db, dg, chunk_size=64, block_BC=16, block_DK=64):
    """Host API: all fp32, contiguous. Single fused kernel (gates + four
    gemms + epilogue); returns (dq2, dk2, db2, dg2). The two ping-pong
    slot workspaces are framework-allocated per call (workspace_idx)."""
    if q.dim() != 4:
        raise ValueError(f"input 'q' shape {tuple(q.shape)} mismatched, expected (B, S, H, DK)")
    B, S, H, DK = q.shape
    _check_shape(B, S, H, DK, chunk_size, block_DK)
    BT = chunk_size
    expected = {
        "q": (B, S, H, DK),
        "k": (B, S, H, DK),
        "g": (B, S, H, DK),
        "beta": (B, S, H),
        "dAqk": (B, S, H, BT),
        "dAkk": (B, S, H, BT),
        "dq": (B, S, H, DK),
        "dk": (B, S, H, DK),
        "db": (B, S, H),
        "dg": (B, S, H, DK),
    }
    for name, t in (
        ("q", q),
        ("k", k),
        ("g", g),
        ("beta", beta),
        ("dAqk", dAqk),
        ("dAkk", dAkk),
        ("dq", dq),
        ("dk", dk),
        ("db", db),
        ("dg", dg),
    ):
        if tuple(t.shape) != expected[name]:
            raise ValueError(f"input '{name}' shape {tuple(t.shape)} mismatched, expected {expected[name]}")
        if t.dtype is not torch.float32:
            raise ValueError(f"input '{name}' must be float32 (fp32-only operator)")
        if not t.is_contiguous():
            raise ValueError(f"input '{name}' must be contiguous")

    msk = _get_msk(q.device, BT)

    ker = _fused(B, S, H, DK, chunk_size, block_BC, block_DK)
    return ker(q, k, g, beta, dAqk, dAkk, dq, dk, dg, msk)


__all__ = [
    "chunk_bwd_intra",
    "chunk_bwd_intra_bwd",
    "_check_shape",
    "PASS_CONFIGS",
]
