"""chunk_bwd_intra: KDA chunked intra-attention backward on Ascend 910B3.

C1 of Flash run flash_chunk_bwd_intra_r5 (user-specified round): on top of
the r4 verified fused single kernel (sha 33244041: fixed 20 C/V groups, two
AIVs per AI core with an explicit vid split, ping-pong GM slots, 8 manual
cross-core flags, GROUP-AND V->C / BROADCAST C->V), this round implements
the user scheme items 1-4 as a CACHE FAST PATH plus a head-priority task
mapping fix:

  1. UB replanning (resident reuse).  On the fast path each AIV keeps its
     raw q, k, gexp, negexp in UB for 2 slots x 2 DK slices x [BC, BK]
     fp32 (BC = 32, BK = 64): 4 x 32 KiB = 128 KiB.  The gexp/negexp GM
     round-trip (ws_in tiles 3/4) is deleted and the epilogue no longer
     re-reads q/k from GM; beta is kept per slot ([2, BC]) and reused by
     the epilogue broadcast.  Prep and epilogue temporaries are EXPLICITLY
     shared through 6 tiles of 32x64 fp32 (48 KiB).  Main UB = 176 KiB;
     mask/beta/reduce aux buffers take the remaining ~15.7 KiB (hard
     budget 196352 B; measured total below).
     The fast path gate is chunk_size=64, block_DK=64, DK=128 (NK=2).
     Everything else (chunk32, DK64, block_DK32, DK96 ...) keeps the r4
     general implementation inside the same prim_func (dual-path dispatch
     at trace time; the public API is unchanged and all non-fast-path
     layered tests keep passing through the r4 body).
  2. GEMM L0C accumulation (PR #2064 pattern).  dktq = aqk^T @ qge and
     dktk = akk^T @ kbge accumulate into ONE L0C tile via init=True /
     init=False; the fourth output transit tile and the vector add
     dktq_s += dktk_s are deleted (3 ws_out tiles per DK slice).
  3. Early cross flags bound to the MTE2 queue.  IN_FREE (C->V, input slot
     free) is set by the Cube right after the LAST input GM->L1 copy
     (MTE2 on the AIC), not after the fixpipe drain.  OUT_FREE (V->C,
     output slot free) is set by each AIV after the LAST result GM->UB
     read (MTE2 on the AIV), not after the epilogue vector compute.  The
     Cube's OUT_FREE wait moves from the loop top to just before the first
     L0C->GM write of the output slot.  GROUP-AND semantics and the 2-slot
     lifecycle are preserved (proved by generated-code order inspection +
     full precision + repeated timing stability).
  4. True head-priority striped task mapping (both paths).  r4 emitted
     chunk-major (task = t_start + t, i_t = task % NT).  This round uses
     task = cid + t*CORES, bh = task % H, i_t = (task // H) % NT,
     bb = task // (H * NT): adjacent tasks on one core traverse different
     heads.  The 1024 tasks / 20 cores = 51.2 non-divisible tail (4 cores
     run 52 tasks, 16 run 51) is unchanged and recorded.

All fp32; BSHD layout and chunk_bwd_intra_bwd signature/semantics/out_idx
unchanged; L2 ValueError rejection semantics unchanged.  No compiler source
changes.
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
# AND event (verified on-device in r4): BOTH AIVs set the SAME id and the
# Cube wait returns only after BOTH sets arrive.  The C->V direction is a
# broadcast: one Cube set satisfies the waits of both AIVs (r4 probe).
IN_READY = 0  # V->C (set on MTE3): BOTH AIVs wrote their operand halves
IN_FREE = 2  # C->V (set on MTE2 fast path / FIX general): cube consumed
OUT_READY = 4  # C->V (set on FIX):  cube wrote all fragments of the slot
OUT_FREE = 6  # V->C (set on MTE2 fast path / MTE3 general): AIVs consumed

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
    Grid = min(NTASK, 20) blocks; each block serially processes its
    task slice with a ping-pong slot protocol.  The two AIVs of a core
    split every task along the token axis into two BC = BT//2 contiguous
    row blocks via the explicit vid.

    Dual path (r5): the fast path (chunk_size=64, block_DK=64, DK=128)
    uses UB-resident q/k/gexp/negexp + L0C-accumulated dkt + early MTE2
    flags; every other configuration keeps the r4 general body (which
    round-trips gexp/negexp through ws_in tiles 3/4 and re-reads q/k).

    Slot tile layout per task:
      fast input side (ws_in, NTILE_IN = 3*NK):
          3*i_k + 0..2: kneg, qge, kbge (gemm B operands, cube reads)
      general input side (ws_in, NTILE_IN = 5*NK): r4 layout
          5*i_k + 0..2: kneg, qge, kbge; 5*i_k + 3..4: gexp, negexp
      plus two masked [BT, BT] tiles ws_maqk / ws_makk (cube loads to L1
      once per task, reused by both DK iterations).
      output side (ws_out): NK*3 (fast) or NK*4 (general) flat tiles;
      fast f = 0..2 -> dq, dk, dkt (L0C-accumulated dktq+dktk).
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
    NS = CORES * NSLOT

    # r5 fast-path gate: the UB-resident plan is sized for chunk64 / DK64
    # / DK128 (NK = 2).  Everything else keeps the r4 general body.
    fast = chunk_size == 64 and block_DK == 64 and DK == 128
    if fast:
        NTILE_IN = 3 * NK
        NTILE_OUT = 3 * NK
    else:
        NTILE_IN = 5 * NK
        NTILE_OUT = 4 * NK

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
            # Trip count derived once; the Cube scope and the two AIVs use
            # the same t_count so the protocol cannot deadlock on branches.
            # Head-priority striped mapping (r5): task = cid + t*CORES,
            # bh = task % H, i_t = (task // H) % NT, bb = task // (H*NT).
            # 1024 tasks / 20 cores = 51.2: cid < TR runs 52 tasks, else 51.
            t_count = TQ + T.if_then_else(cid < TR, 1, 0)

            if fast:
                # ---------------- Cube-side buffers (fast) ----------------
                aqk_l1 = T.alloc_L1((BT, BT), "float32")
                akk_l1 = T.alloc_L1((BT, BT), "float32")
                kneg_l1 = T.alloc_L1((BT, BK), "float32")
                qge_l1 = T.alloc_L1((BT, BK), "float32")
                kbge_l1 = T.alloc_L1((BT, BK), "float32")
                dq_f = T.alloc_L0C((BT, BK), "float32")
                dk_f = T.alloc_L0C((BT, BK), "float32")
                dkt_f = T.alloc_L0C((BT, BK), "float32")

                # ---------------- Vector-side buffers (fast) ----------------
                # Resident raw gates: 2 slots x 2 DK slices x [BC, BK] fp32
                # each = 4 x 32 KiB = 128 KiB.  gexp/negexp never round-trip
                # through GM; q/k are not re-read by the epilogue.
                q_res = T.alloc_ub((NSLOT, NK, BC, BK), "float32")
                k_res = T.alloc_ub((NSLOT, NK, BC, BK), "float32")
                gexp_res = T.alloc_ub((NSLOT, NK, BC, BK), "float32")
                negexp_res = T.alloc_ub((NSLOT, NK, BC, BK), "float32")
                beta_res = T.alloc_ub((NSLOT * BC,), "float32")
                msk_bits = T.alloc_ub((BC * BT // 8,), "uint8")
                db_r = T.alloc_ub((BC,), "float32")
                # 6 shared 32x64 fp32 temp tiles (48 KiB), explicitly reused
                # across prep and epilogue:
                #   t0 prep: g load/negate + kbge scratch; epilogue: dq_s -> dg_in
                #   t1 prep: qge;                        epilogue: dk_s -> dk_in
                #   t2 prep: kneg;                       epilogue: dkt_s
                #   t3 prep: beta broadcast;             epilogue: db_t -> dg_a -> dk_in
                #   t4 prep: masked dA tile;             epilogue: dq_in -> bt2d_s -> tmp_s
                #   t5 prep: (spare);                    epilogue: dk2b
                t0 = T.alloc_ub((BC, BK), "float32")
                t1 = T.alloc_ub((BC, BK), "float32")
                t2 = T.alloc_ub((BC, BK), "float32")
                t3 = T.alloc_ub((BC, BK), "float32")
                t4 = T.alloc_ub((BC, BK), "float32")
                t5 = T.alloc_ub((BC, BK), "float32")

                with T.Scope("C"):
                    for t in T.serial(t_count):
                        slot = t % NSLOT
                        # group AND: both AIVs finished their operand halves
                        T.wait_cross_flag(IN_READY + slot)
                        # masked dA tiles: L1-resident across both DK iterations
                        T.copy(ws_maqk[cid * NSLOT + slot, 0:BT, 0:BT], aqk_l1)
                        T.copy(ws_makk[cid * NSLOT + slot, 0:BT, 0:BT], akk_l1)
                        for i_k in T.serial(NK):
                            bo = 3 * i_k
                            T.copy(ws_in[(cid * NSLOT + slot) * NTILE_IN + bo + 0, 0:BT, 0:BK], kneg_l1)
                            T.copy(ws_in[(cid * NSLOT + slot) * NTILE_IN + bo + 1, 0:BT, 0:BK], qge_l1)
                            T.copy(ws_in[(cid * NSLOT + slot) * NTILE_IN + bo + 2, 0:BT, 0:BK], kbge_l1)
                            # r5 early IN_FREE: right after the LAST input
                            # GM->L1 copy of this task (MTE2 on the AIC), so
                            # the AIVs may already overwrite this input slot
                            # while the cube still runs the gemms.
                            if i_k == NK - 1:
                                T.set_cross_flag("MTE2", IN_FREE + slot)
                            # r5 moved OUT_FREE wait: just before the first
                            # L0C->GM write of the output slot (i_k == 0),
                            # instead of the loop top.
                            if i_k == 0 and t >= NSLOT:
                                T.wait_cross_flag(OUT_FREE + slot)
                            T.gemm_v0(aqk_l1, kneg_l1, dq_f, init=True, kL0Size=64, use_hf32=False)
                            T.gemm_v0(akk_l1, kneg_l1, dk_f, init=True, kL0Size=64, use_hf32=False)
                            # r5 L0C accumulation (PR #2064 pattern): dktq
                            # and dktk accumulate into the same L0C tile.
                            T.gemm_v0(aqk_l1, qge_l1, dkt_f, transpose_A=True, init=True, kL0Size=64, use_hf32=False)
                            T.gemm_v0(akk_l1, kbge_l1, dkt_f, transpose_A=True, init=False, kL0Size=64, use_hf32=False)
                            wo = (cid * NSLOT + slot) * NTILE_OUT + i_k * 3
                            T.copy(dq_f, ws_out[wo + 0, 0:BT, 0:BK])
                            T.copy(dk_f, ws_out[wo + 1, 0:BT, 0:BK])
                            T.copy(dkt_f, ws_out[wo + 2, 0:BT, 0:BK])
                        # FIX: cube wrote all fragments of the output slot
                        T.set_cross_flag("FIX", OUT_READY + slot)

                with T.Scope("V"):
                    T.copy(Msk[vid * (BC * BT // 8) : vid * (BC * BT // 8) + BC * BT // 8], msk_bits)
                    # One loop of t_count+1 iterations: iteration t runs the
                    # prep of task t (t < t_count) and the epilogue of task
                    # t-1 (t >= 1), keeping the mandated overlap order.
                    for t in T.serial(t_count + 1):
                        if t < t_count:
                            slot = t % NSLOT
                            if t >= NSLOT:
                                T.wait_cross_flag(IN_FREE + slot)
                            task = cid + t * CORES
                            bh = task % H
                            i_t = (task // H) % NT
                            bb = task // (H * NT)
                            s0 = i_t * BT
                            r0 = vid * BC
                            # masked dA half tiles: once per task
                            T.copy(dAqk[bb, s0 + r0 : s0 + r0 + BC, bh, 0:BT], t4)
                            T.tile.select(t4, msk_bits, t4, 0.0, "VSEL_TENSOR_SCALAR_MODE")
                            T.copy(t4, ws_maqk[cid * NSLOT + slot, r0 : r0 + BC, 0:BT])
                            T.copy(dAkk[bb, s0 + r0 : s0 + r0 + BC, bh, 0:BT], t4)
                            T.tile.select(t4, msk_bits, t4, 0.0, "VSEL_TENSOR_SCALAR_MODE")
                            T.copy(t4, ws_makk[cid * NSLOT + slot, r0 : r0 + BC, 0:BT])
                            # beta: resident per slot, reused by the epilogue
                            T.copy(beta[bb, s0 + r0 : s0 + r0 + BC, bh], beta_res[slot * BC : slot * BC + BC])
                            T.tile.broadcast(t3, beta_res[slot * BC : slot * BC + BC], axis=1)
                            for i_k in T.serial(NK):
                                d0 = i_k * BK
                                bo = 3 * i_k
                                T.copy(q[bb, s0 + r0 : s0 + r0 + BC, bh, d0 : d0 + BK], q_res[slot, i_k, 0:BC, 0:BK])
                                T.copy(k[bb, s0 + r0 : s0 + r0 + BC, bh, d0 : d0 + BK], k_res[slot, i_k, 0:BC, 0:BK])
                                T.copy(g[bb, s0 + r0 : s0 + r0 + BC, bh, d0 : d0 + BK], t0)
                                T.tile.mul(t0, t0, LN2)
                                T.tile.exp(gexp_res[slot, i_k, 0:BC, 0:BK], t0)
                                T.tile.mul(t0, t0, -1.0)
                                T.tile.exp(negexp_res[slot, i_k, 0:BC, 0:BK], t0)
                                # kbge = k * bt2d * gexp  (t0 as scratch)
                                T.tile.mul(t0, k_res[slot, i_k, 0:BC, 0:BK], t3)
                                T.tile.mul(t0, t0, gexp_res[slot, i_k, 0:BC, 0:BK])
                                T.copy(t0, ws_in[(cid * NSLOT + slot) * NTILE_IN + bo + 2, r0 : r0 + BC, 0:BK])
                                # kneg = k * negexp
                                T.tile.mul(t2, k_res[slot, i_k, 0:BC, 0:BK], negexp_res[slot, i_k, 0:BC, 0:BK])
                                T.copy(t2, ws_in[(cid * NSLOT + slot) * NTILE_IN + bo + 0, r0 : r0 + BC, 0:BK])
                                # qge = q * gexp
                                T.tile.mul(t1, q_res[slot, i_k, 0:BC, 0:BK], gexp_res[slot, i_k, 0:BC, 0:BK])
                                T.copy(t1, ws_in[(cid * NSLOT + slot) * NTILE_IN + bo + 1, r0 : r0 + BC, 0:BK])
                            T.set_cross_flag("MTE3", IN_READY + slot)

                        if t >= 1:
                            oslot = (t - 1) % NSLOT
                            T.wait_cross_flag(OUT_READY + oslot)
                            task_e = cid + (t - 1) * CORES
                            bh_e = task_e % H
                            i_te = (task_e // H) % NT
                            bb_e = task_e // (H * NT)
                            s0e = i_te * BT
                            r0e = vid * BC
                            obase = (cid * NSLOT + oslot) * NTILE_OUT
                            for i_ke in T.serial(NK):
                                d0e = i_ke * BK
                                wo = obase + i_ke * 3
                                T.copy(ws_out[wo + 0, r0e : r0e + BC, 0:BK], t0)
                                T.copy(ws_out[wo + 1, r0e : r0e + BC, 0:BK], t1)
                                T.copy(ws_out[wo + 2, r0e : r0e + BC, 0:BK], t2)
                                # ---- epilogue I: gate scale + db2 + dq2 ----
                                T.tile.mul(t0, t0, gexp_res[oslot, i_ke, 0:BC, 0:BK])
                                T.tile.mul(t1, t1, gexp_res[oslot, i_ke, 0:BC, 0:BK])
                                T.tile.mul(t3, t1, k_res[oslot, i_ke, 0:BC, 0:BK])
                                T.reduce_sum(t3, db_r, dim=1, clear=True)
                                T.copy(db_r, db2[i_ke, bb_e, s0e + r0e : s0e + r0e + BC, bh_e])
                                T.tile.mul(t3, q_res[oslot, i_ke, 0:BC, 0:BK], t0)
                                T.copy(dq[bb_e, s0e + r0e : s0e + r0e + BC, bh_e, d0e : d0e + BK], t4)
                                T.tile.add(t0, t0, t4)
                                T.copy(t0, dq2[bb_e, s0e + r0e : s0e + r0e + BC, bh_e, d0e : d0e + BK])
                                # ---- epilogue II: dkt / dg2 / dk2 ----
                                T.tile.broadcast(t4, beta_res[oslot * BC : oslot * BC + BC], axis=1)
                                T.tile.mul(t5, t1, t4)
                                T.tile.mul(t2, t2, negexp_res[oslot, i_ke, 0:BC, 0:BK])
                                T.copy(dg[bb_e, s0e + r0e : s0e + r0e + BC, bh_e, d0e : d0e + BK], t0)
                                T.copy(dk[bb_e, s0e + r0e : s0e + r0e + BC, bh_e, d0e : d0e + BK], t1)
                                T.tile.sub(t4, t5, t2)
                                T.tile.mul(t4, t4, k_res[oslot, i_ke, 0:BC, 0:BK])
                                T.tile.add(t4, t4, t3)
                                T.tile.add(t4, t4, t0)
                                T.copy(t4, dg2[bb_e, s0e + r0e : s0e + r0e + BC, bh_e, d0e : d0e + BK])
                                T.tile.add(t5, t5, t1)
                                T.tile.add(t5, t5, t2)
                                T.copy(t5, dk2[bb_e, s0e + r0e : s0e + r0e + BC, bh_e, d0e : d0e + BK])
                            # r5 early OUT_FREE: right after the LAST result
                            # GM->UB read (MTE2 on the AIV), before the
                            # epilogue vector compute finishes.
                            T.set_cross_flag("MTE2", OUT_FREE + oslot)
            else:
                # ---------------- r4 general path (non-fast configs) --------
                # Identical to the r4 verified body (sha 33244041) except the
                # head-priority task mapping (r5 item 4).  gexp/negexp keep
                # their ws_in transit tiles 3/4 and the epilogue re-reads
                # q/k from GM; the dktq/dktk add stays on the Vector side.
                aqk_l1 = T.alloc_L1((BT, BT), "float32")
                akk_l1 = T.alloc_L1((BT, BT), "float32")
                kneg_l1 = T.alloc_L1((BT, BK), "float32")
                qge_l1 = T.alloc_L1((BT, BK), "float32")
                kbge_l1 = T.alloc_L1((BT, BK), "float32")
                dq_f = T.alloc_L0C((BT, BK), "float32")
                dk_f = T.alloc_L0C((BT, BK), "float32")
                dktq_f = T.alloc_L0C((BT, BK), "float32")
                dktk_f = T.alloc_L0C((BT, BK), "float32")

                q_ub = T.alloc_ub((BC, BK), "float32")
                k_ub = T.alloc_ub((BC, BK), "float32")
                g_ub = T.alloc_ub((BC, BK), "float32")
                gexp = T.alloc_ub((BC, BK), "float32")
                negexp = T.alloc_ub((BC, BK), "float32")
                dA_ub = T.alloc_ub((BC, BT), "float32")
                msk_bits = T.alloc_ub((BC * BT // 8,), "uint8")
                bt_v = T.alloc_ub((BC,), "float32")
                bt2d = T.alloc_ub((BC, BK), "float32")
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

                with T.Scope("C"):
                    for t in T.serial(t_count):
                        slot = t % NSLOT
                        if t >= NSLOT:
                            # group AND: both AIVs consumed their output halves
                            T.wait_cross_flag(OUT_FREE + slot)
                        # group AND: both AIVs finished their operand halves
                        T.wait_cross_flag(IN_READY + slot)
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
                        T.set_cross_flag("FIX", IN_FREE + slot)
                        T.set_cross_flag("FIX", OUT_READY + slot)

                with T.Scope("V"):
                    T.copy(Msk[vid * (BC * BT // 8) : vid * (BC * BT // 8) + BC * BT // 8], msk_bits)
                    for t in T.serial(t_count + 1):
                        if t < t_count:
                            slot = t % NSLOT
                            if t >= NSLOT:
                                T.wait_cross_flag(IN_FREE + slot)
                            task = cid + t * CORES
                            bh = task % H
                            i_t = (task // H) % NT
                            bb = task // (H * NT)
                            s0 = i_t * BT
                            r0 = vid * BC
                            T.copy(dAqk[bb, s0 + r0 : s0 + r0 + BC, bh, 0:BT], dA_ub)
                            T.tile.select(dA_ub, msk_bits, dA_ub, 0.0, "VSEL_TENSOR_SCALAR_MODE")
                            T.copy(dA_ub, ws_maqk[cid * NSLOT + slot, r0 : r0 + BC, 0:BT])
                            T.copy(dAkk[bb, s0 + r0 : s0 + r0 + BC, bh, 0:BT], dA_ub)
                            T.tile.select(dA_ub, msk_bits, dA_ub, 0.0, "VSEL_TENSOR_SCALAR_MODE")
                            T.copy(dA_ub, ws_makk[cid * NSLOT + slot, r0 : r0 + BC, 0:BT])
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
                                T.tile.mul(g_ub, k_ub, bt2d)
                                T.tile.mul(g_ub, g_ub, gexp)
                                T.copy(g_ub, ws_in[(cid * NSLOT + slot) * NTILE_IN + bo + 2, r0 : r0 + BC, 0:BK])
                                T.tile.mul(k_ub, k_ub, negexp)
                                T.copy(k_ub, ws_in[(cid * NSLOT + slot) * NTILE_IN + bo + 0, r0 : r0 + BC, 0:BK])
                                T.tile.mul(q_ub, q_ub, gexp)
                                T.copy(q_ub, ws_in[(cid * NSLOT + slot) * NTILE_IN + bo + 1, r0 : r0 + BC, 0:BK])
                                T.copy(gexp, ws_in[(cid * NSLOT + slot) * NTILE_IN + bo + 3, r0 : r0 + BC, 0:BK])
                                T.copy(negexp, ws_in[(cid * NSLOT + slot) * NTILE_IN + bo + 4, r0 : r0 + BC, 0:BK])
                            T.set_cross_flag("MTE3", IN_READY + slot)

                        if t >= 1:
                            oslot = (t - 1) % NSLOT
                            T.wait_cross_flag(OUT_READY + oslot)
                            task_e = cid + (t - 1) * CORES
                            bh_e = task_e % H
                            i_te = (task_e // H) % NT
                            bb_e = task_e // (H * NT)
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
