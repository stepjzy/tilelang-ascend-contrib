"""chunk_bwd_intra: KDA chunked intra-attention backward on Ascend 910B3.

C1 of Flash run flash_chunk_bwd_intra_r9 (user-specified round): on top of
the r7 verified deliverable (contrib commit 39327b26, sha 83a19dde: the
DK128 whole-block fast path - four resident [2,32,128] gate buffers, three
[32,128] temp tiles, 512B-wide-row DMA, three [64,128] transit tiles per
slot, four full 64x128 GEMMs with L0C-accumulated dkt, narrow db2 reduces,
batched 128-column write-backs), this round implements the user scheme for
the H>1 fast path (chunk_size=64 / block_DK=64 / DK=128 / H>1):

  1. Explicit [32,8] fp32 aligned UB buffers take over the beta narrow
     column read and the two db2 narrow column writes that the r7 code ran
     through the 1D compact-column lowering (copy_gm_to_ub<8,32> +
     copy_ub_column_unpack per-row masked Duplicates for beta;
     copy_ub_column_pack + copy_ub_to_gm<8,32> for each db2 slice; each of
     the three sequences bracketed by three full-pipe barriers).
  2. beta read: a 2D single-column MTE2 slice (32 rows x 4B valid, GM row
     stride H) lands the current head's 32 beta values in column 0 of the
     aligned buffer; a per-AIV byte-offset vector [0,32,...,992] built
     OUTSIDE the task loop (createvecindex * 32, uint32 reinterpret) feeds
     one T.tile.gather that extracts the 32 values into the existing
     beta_res slots; the broadcast consumers stay unchanged.
  3. db2 write-back: the two DK64 reduce results (summation order
     unchanged) are each broadcast (axis=1) into their own [32,8] aligned
     buffer, then a 2D single-column MTE3 slice writes only the current
     head's 4B per row (GM row stride H) - neighbouring heads are never
     overwritten.
  4. UB budget: the three 1024B explicit buffers + the 2x128B offset
     buffers replace the three 1024B compiler-implicit copy_column_ub
     scratch buffers; the static layout stays below the 196352B compiler
     budget.  AUTO_SYNC is kept; no manual deletion of producer-consumer
     syncs.
  5. H=1 keeps the r7 original compact-column beta/db2 code byte-for-byte
     (with H=1 the db2 column stride collapses to a contiguous slab and
     copy_ub_to_gm's flat packed form would reinterpret the 32B-slotted
     aligned buffer as contiguous fp32, the cross-head corruption hazard
     the user excluded).

Hard constraints kept: Cube implementation, all four GEMMs, fp32 precision,
BSHD interface, dual AIV, 2-slot pipeline and the cross-core flag protocol
unchanged; every gradient's mathematical definition and fp32 summation
order identical to r7 (the db2 reduces sum the same 64 columns each in the
same sequence; only the beta/db2 narrow-column transport changes form);
no new GM transit, no compiler changes, AUTO_SYNC kept; the r5 general
fallback path is preserved byte-for-byte for non-fast configurations and
H=1 keeps the r7 fast-path body byte-for-byte.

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

    Dual path (r5 gate kept): the fast path (chunk_size=64, block_DK=64,
    DK=128) uses UB-resident q/k/gexp/negexp + L0C-accumulated dkt + early
    MTE2 flags; every other configuration keeps the r4 general body (which
    round-trips gexp/negexp through ws_in tiles 3/4 and re-reads q/k).

    Slot tile layout per task:
      fast input side (ws_in, NTILE_IN = 3, r7 DK whole block):
          0..2: kneg, qge, kbge (gemm B operands, whole [BT, DK] width)
      general input side (ws_in, NTILE_IN = 5*NK): r4 layout
          5*i_k + 0..2: kneg, qge, kbge; 5*i_k + 3..4: gexp, negexp
      plus two masked [BT, BT] tiles ws_maqk / ws_makk (cube loads to L1
      once per task).
      output side (ws_out): 3 (fast, r7 whole DK) or NK*4 (general) flat
      tiles; fast f = 0..2 -> dq, dk, dkt (L0C-accumulated dktq+dktk).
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
    # r9 aligned-buffer scheme gate (user): the explicit [32,8] beta/db2
    # aligned buffers and their 2D single-column MTE2/MTE3 slices apply
    # ONLY on the H>1 fast path.  H=1 keeps the r7 original compact-column
    # beta/db2 code byte-for-byte: with H=1 the db2 column stride collapses
    # to a contiguous slab and the copy_ub_to_gm helper's flat packed form
    # would reinterpret the 32B-slotted aligned buffer as 32 contiguous
    # fp32 (cross-head corruption), exactly the hazard the user excluded.
    aligned = fast and H > 1
    if fast:
        # r7 DK whole-block merge: one [BT, DK] transit tile per operand
        # (3 input + 3 output tiles per slot, whole DK width = 128).
        NTILE_IN = 3
        NTILE_OUT = 3
        BK_WS = DK
    else:
        NTILE_IN = 5 * NK
        NTILE_OUT = 4 * NK
        BK_WS = BK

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
        ws_in: T.Tensor((NS * NTILE_IN, BT, BK_WS), "float32"),
        ws_out: T.Tensor((NS * NTILE_OUT, BT, BK_WS), "float32"),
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
                kneg_l1 = T.alloc_L1((BT, DK), "float32")
                qge_l1 = T.alloc_L1((BT, DK), "float32")
                kbge_l1 = T.alloc_L1((BT, DK), "float32")
                dq_f = T.alloc_L0C((BT, DK), "float32")
                dk_f = T.alloc_L0C((BT, DK), "float32")
                dkt_f = T.alloc_L0C((BT, DK), "float32")

                # ---------------- Vector-side buffers (fast) ----------------
                # r7 DK whole-block resident raw gates: 2 slots x [BC, DK]
                # fp32 each = 4 x 32 KiB = 128 KiB.  gexp/negexp never
                # round-trip through GM; q/k are not re-read by the epilogue
                # for the gradients (raw dq/dg/dk are reloaded into the
                # end-of-life resident tiles per the user scheme).
                q_res = T.alloc_ub((NSLOT, BC, DK), "float32")
                k_res = T.alloc_ub((NSLOT, BC, DK), "float32")
                gexp_res = T.alloc_ub((NSLOT, BC, DK), "float32")
                negexp_res = T.alloc_ub((NSLOT, BC, DK), "float32")
                beta_res = T.alloc_ub((NSLOT * BC,), "float32")
                msk_bits = T.alloc_ub((BC * BT // 8,), "uint8")
                db_r = T.alloc_ub((BC,), "float32")
                # r7 temporaries: 3 x [BC, DK] fp32 (48 KiB) + 1 x [BC, BT]
                # mask tile (8 KiB), explicitly reused across prep/epilogue:
                #   ta prep: beta broadcast -> kbge operand building;
                #           epilogue: dq_raw -> (scale) -> dq2 (kept to the
                #           batched write-back)
                #   tb prep: kneg / kbge;  epilogue: dk_raw -> dk2b -> dk2
                #   tc prep: qge;          epilogue: dkt -> dkt*negexp (dkt_s)
                #   msk_tile: masked dAqk/dAkk staging (r5 t4 role)
                ta = T.alloc_ub((BC, DK), "float32")
                tb = T.alloc_ub((BC, DK), "float32")
                tc = T.alloc_ub((BC, DK), "float32")
                msk_tile = T.alloc_ub((BC, BT), "float32")

                with T.Scope("C"):
                    for t in T.serial(t_count):
                        slot = t % NSLOT
                        # group AND: both AIVs finished their operand halves
                        T.wait_cross_flag(IN_READY + slot)
                        # masked dA tiles: L1-resident across the whole task
                        T.copy(ws_maqk[cid * NSLOT + slot, 0:BT, 0:BT], aqk_l1)
                        T.copy(ws_makk[cid * NSLOT + slot, 0:BT, 0:BT], akk_l1)
                        # r7 DK whole block: one [BT, DK] transit tile per
                        # GEMM operand (no DK slice loop on the fast path).
                        bo = (cid * NSLOT + slot) * NTILE_IN
                        T.copy(ws_in[bo + 0, 0:BT, 0:DK], kneg_l1)
                        T.copy(ws_in[bo + 1, 0:BT, 0:DK], qge_l1)
                        T.copy(ws_in[bo + 2, 0:BT, 0:DK], kbge_l1)
                        # r5 early IN_FREE: right after the LAST input
                        # GM->L1 copy of this task (MTE2 on the AIC), so
                        # the AIVs may already overwrite this input slot
                        # while the cube still runs the gemms.
                        T.set_cross_flag("MTE2", IN_FREE + slot)
                        # r5 OUT_FREE wait: just before the first L0C->GM
                        # write of the output slot (no i_k loop in r7, so
                        # the wait sits right before the four GEMMs that
                        # feed the first write).
                        if t >= NSLOT:
                            T.wait_cross_flag(OUT_FREE + slot)
                        # r7 four full DK-wide GEMMs (M=64, K=64, N=128),
                        # kL0Size=64; dkt keeps the L0C init=True/False
                        # accumulation (PR #2064 pattern).
                        T.gemm_v0(aqk_l1, kneg_l1, dq_f, init=True, kL0Size=64, use_hf32=False)
                        T.gemm_v0(akk_l1, kneg_l1, dk_f, init=True, kL0Size=64, use_hf32=False)
                        T.gemm_v0(aqk_l1, qge_l1, dkt_f, transpose_A=True, init=True, kL0Size=64, use_hf32=False)
                        T.gemm_v0(akk_l1, kbge_l1, dkt_f, transpose_A=True, init=False, kL0Size=64, use_hf32=False)
                        wo = (cid * NSLOT + slot) * NTILE_OUT
                        T.copy(dq_f, ws_out[wo + 0, 0:BT, 0:DK])
                        T.copy(dk_f, ws_out[wo + 1, 0:BT, 0:DK])
                        T.copy(dkt_f, ws_out[wo + 2, 0:BT, 0:DK])
                        # FIX: cube wrote all fragments of the output slot
                        T.set_cross_flag("FIX", OUT_READY + slot)

                if aligned:
                    # r9 explicit [32,8] fp32 aligned buffers (1024B each,
                    # 32B physical rows) replace the three compiler-implicit
                    # copy_column_ub scratch buffers that the 1D compact
                    # column path allocated (and the per-row
                    # GetValue/Duplicate pack/unpack sequences + forced
                    # PIPE_ALL brackets it emitted).  beta_aligned carries
                    # the current head's 32 beta values in column 0;
                    # db2l/db2r_aligned carry the two DK64 reduce results
                    # broadcast across the rows.  idx/off_u32 hold the
                    # per-AIV byte-offset vector [0,32,...,992] for the
                    # beta gather (r8 gather+createvecindex precedent).
                    beta_aligned = T.alloc_ub((BC, 8), "float32")
                    db2l_aligned = T.alloc_ub((BC, 8), "float32")
                    db2r_aligned = T.alloc_ub((BC, 8), "float32")
                    idx = T.alloc_ub((BC,), "int32")
                    off_u32 = T.alloc_ub((BC,), "uint32")
                    with T.Scope("V"):
                        T.copy(Msk[vid * (BC * BT // 8) : vid * (BC * BT // 8) + BC * BT // 8], msk_bits)
                        # r9 byte offsets [0, 32, ..., 992] built ONCE per
                        # AIV (outside the task loop): CreateVecIndex[0..31] *
                        # 32, reinterpreted to uint32.  The gather's element
                        # index is (base + off[i]) / elem_size = 8i, i.e.
                        # column 0 of each 32B row of beta_aligned.
                        T.tile.createvecindex(idx, 0)
                        T.tile.mul(idx, idx, 32)
                        T.reinterpretcast(off_u32, idx, "uint32_t")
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
                                T.copy(dAqk[bb, s0 + r0 : s0 + r0 + BC, bh, 0:BT], msk_tile)
                                T.tile.select(msk_tile, msk_bits, msk_tile, 0.0, "VSEL_TENSOR_SCALAR_MODE")
                                T.copy(msk_tile, ws_maqk[cid * NSLOT + slot, r0 : r0 + BC, 0:BT])
                                T.copy(dAkk[bb, s0 + r0 : s0 + r0 + BC, bh, 0:BT], msk_tile)
                                T.tile.select(msk_tile, msk_bits, msk_tile, 0.0, "VSEL_TENSOR_SCALAR_MODE")
                                T.copy(msk_tile, ws_makk[cid * NSLOT + slot, r0 : r0 + BC, 0:BT])
                                # beta: resident per slot; broadcast kept in ta for
                                # the kbge operand (r5 t3 role).
                                # r9 beta read: a 2D single-column MTE2 slice
                                # (32 rows x 4B valid, GM row stride H) lands
                                # the current head's 32 beta values in column
                                # 0 of the aligned buffer; one gather with the
                                # pre-built byte offsets then extracts them
                                # into beta_res (r8 gather precedent).
                                T.copy(beta[bb, s0 + r0 : s0 + r0 + BC, bh : bh + 1], beta_aligned[0:BC, 0:1])
                                T.tile.gather(beta_res[slot * BC : slot * BC + BC], beta_aligned, off_u32, 0)
                                T.tile.broadcast(ta, beta_res[slot * BC : slot * BC + BC], axis=1)
                                # r7 DK whole block: one 512B-wide-row move per
                                # input (128 contiguous fp32 along the DK axis).
                                T.copy(q[bb, s0 + r0 : s0 + r0 + BC, bh, 0:DK], q_res[slot, 0:BC, 0:DK])
                                T.copy(k[bb, s0 + r0 : s0 + r0 + BC, bh, 0:DK], k_res[slot, 0:BC, 0:DK])
                                T.copy(g[bb, s0 + r0 : s0 + r0 + BC, bh, 0:DK], gexp_res[slot, 0:BC, 0:DK])
                                # in-place gate exponents (r6 pattern): gexp =
                                # exp(g*ln2), negexp = exp(-g*ln2) built from the
                                # SAME pre-Exp scaled value as r5 (bit-identical).
                                T.tile.mul(gexp_res[slot, 0:BC, 0:DK], gexp_res[slot, 0:BC, 0:DK], LN2)
                                T.tile.mul(negexp_res[slot, 0:BC, 0:DK], gexp_res[slot, 0:BC, 0:DK], -1.0)
                                T.tile.exp(gexp_res[slot, 0:BC, 0:DK], gexp_res[slot, 0:BC, 0:DK])
                                T.tile.exp(negexp_res[slot, 0:BC, 0:DK], negexp_res[slot, 0:BC, 0:DK])
                                # three GEMM operands at DK128 whole width
                                # (kneg / qge / kbge, r5 semantics):
                                T.tile.mul(tb, k_res[slot, 0:BC, 0:DK], negexp_res[slot, 0:BC, 0:DK])
                                T.copy(tb, ws_in[(cid * NSLOT + slot) * NTILE_IN + 0, r0 : r0 + BC, 0:DK])
                                T.tile.mul(tc, q_res[slot, 0:BC, 0:DK], gexp_res[slot, 0:BC, 0:DK])
                                T.copy(tc, ws_in[(cid * NSLOT + slot) * NTILE_IN + 1, r0 : r0 + BC, 0:DK])
                                T.tile.mul(tb, k_res[slot, 0:BC, 0:DK], ta)
                                T.tile.mul(tb, tb, gexp_res[slot, 0:BC, 0:DK])
                                T.copy(tb, ws_in[(cid * NSLOT + slot) * NTILE_IN + 2, r0 : r0 + BC, 0:DK])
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
                                # three ws_out fragments at whole DK width
                                T.copy(ws_out[obase + 0, r0e : r0e + BC, 0:DK], ta)
                                T.copy(ws_out[obase + 1, r0e : r0e + BC, 0:DK], tb)
                                T.copy(ws_out[obase + 2, r0e : r0e + BC, 0:DK], tc)
                                # gate scale (r5 semantics): ta = dq_raw*gexp,
                                # tb = dk_raw*gexp, tc = dkt*negexp (dkt_s)
                                T.tile.mul(ta, ta, gexp_res[oslot, 0:BC, 0:DK])
                                T.tile.mul(tb, tb, gexp_res[oslot, 0:BC, 0:DK])
                                T.tile.mul(tc, tc, negexp_res[oslot, 0:BC, 0:DK])
                                # dg_a: q_res in place (q's last read of this slot)
                                T.tile.mul(q_res[oslot, 0:BC, 0:DK], q_res[oslot, 0:BC, 0:DK], ta)
                                # db2 product into gexp_res (gexp's last read was
                                # the gate scale above): dk_raw*gexp * k
                                T.tile.mul(gexp_res[oslot, 0:BC, 0:DK], tb, k_res[oslot, 0:BC, 0:DK])
                                # two narrow row-reduces: logical width 64 over a
                                # physical row of 128 fp32 (left / right DK64
                                # slices, r5 two-slice db2 semantics)
                                T.reduce_sum(gexp_res[oslot, 0:BC, 0:64], db_r, dim=1, clear=True)
                                # r9 db2 left-slice write: broadcast the 32
                                # reduce results across the [32,8] aligned
                                # buffer, then a 2D single-column MTE3 slice
                                # writes only the current head's 4B per row
                                # (GM row stride H) - neighbouring heads are
                                # never touched.  The 64-column summation
                                # order of the reduce is unchanged.
                                T.tile.broadcast(db2l_aligned, db_r, axis=1)
                                T.copy(db2l_aligned[0:BC, 0:1], db2[0, bb_e, s0e + r0e : s0e + r0e + BC, bh_e])
                                T.reduce_sum(gexp_res[oslot, 0:BC, 64:DK], db_r, dim=1, clear=True)
                                T.tile.broadcast(db2r_aligned, db_r, axis=1)
                                T.copy(db2r_aligned[0:BC, 0:1], db2[1, bb_e, s0e + r0e : s0e + r0e + BC, bh_e])
                                # dq2: gexp_res reloaded with raw dq (512B rows)
                                T.copy(dq[bb_e, s0e + r0e : s0e + r0e + BC, bh_e, 0:DK], gexp_res[oslot, 0:BC, 0:DK])
                                T.tile.add(ta, ta, gexp_res[oslot, 0:BC, 0:DK])
                                # beta broadcast into gexp_res; dk2b in tb
                                T.tile.broadcast(gexp_res[oslot, 0:BC, 0:DK], beta_res[oslot * BC : oslot * BC + BC], axis=1)
                                T.tile.mul(tb, tb, gexp_res[oslot, 0:BC, 0:DK])
                                # negexp_res reloaded with raw dg (negexp's last
                                # read was the tc gate scale above)
                                T.copy(dg[bb_e, s0e + r0e : s0e + r0e + BC, bh_e, 0:DK], negexp_res[oslot, 0:BC, 0:DK])
                                # dg2 in gexp_res: (dk2b - dkt_s)*k + dg_a + dg
                                # (r5 summation order kept)
                                T.tile.sub(gexp_res[oslot, 0:BC, 0:DK], tb, tc)
                                T.tile.mul(gexp_res[oslot, 0:BC, 0:DK], gexp_res[oslot, 0:BC, 0:DK], k_res[oslot, 0:BC, 0:DK])
                                T.tile.add(gexp_res[oslot, 0:BC, 0:DK], gexp_res[oslot, 0:BC, 0:DK], q_res[oslot, 0:BC, 0:DK])
                                T.tile.add(gexp_res[oslot, 0:BC, 0:DK], gexp_res[oslot, 0:BC, 0:DK], negexp_res[oslot, 0:BC, 0:DK])
                                # q_res reloaded with raw dk (q_res's last read was
                                # the dg_a operand above)
                                T.copy(dk[bb_e, s0e + r0e : s0e + r0e + BC, bh_e, 0:DK], q_res[oslot, 0:BC, 0:DK])
                                # dk2 in tb: dk2b + dk + dkt_s (r5 order kept)
                                T.tile.add(tb, tb, q_res[oslot, 0:BC, 0:DK])
                                T.tile.add(tb, tb, tc)
                                # batched 128-column write-backs
                                T.copy(ta, dq2[bb_e, s0e + r0e : s0e + r0e + BC, bh_e, 0:DK])
                                T.copy(gexp_res[oslot, 0:BC, 0:DK], dg2[bb_e, s0e + r0e : s0e + r0e + BC, bh_e, 0:DK])
                                T.copy(tb, dk2[bb_e, s0e + r0e : s0e + r0e + BC, bh_e, 0:DK])
                                # r5 early OUT_FREE: right after the LAST result
                                # GM->UB read (MTE2 on the AIV), before the
                                # epilogue vector compute finishes.
                                T.set_cross_flag("MTE2", OUT_FREE + oslot)
                else:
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
                                T.copy(dAqk[bb, s0 + r0 : s0 + r0 + BC, bh, 0:BT], msk_tile)
                                T.tile.select(msk_tile, msk_bits, msk_tile, 0.0, "VSEL_TENSOR_SCALAR_MODE")
                                T.copy(msk_tile, ws_maqk[cid * NSLOT + slot, r0 : r0 + BC, 0:BT])
                                T.copy(dAkk[bb, s0 + r0 : s0 + r0 + BC, bh, 0:BT], msk_tile)
                                T.tile.select(msk_tile, msk_bits, msk_tile, 0.0, "VSEL_TENSOR_SCALAR_MODE")
                                T.copy(msk_tile, ws_makk[cid * NSLOT + slot, r0 : r0 + BC, 0:BT])
                                # beta: resident per slot; broadcast kept in ta for
                                # the kbge operand (r5 t3 role).
                                T.copy(beta[bb, s0 + r0 : s0 + r0 + BC, bh], beta_res[slot * BC : slot * BC + BC])
                                T.tile.broadcast(ta, beta_res[slot * BC : slot * BC + BC], axis=1)
                                # r7 DK whole block: one 512B-wide-row move per
                                # input (128 contiguous fp32 along the DK axis).
                                T.copy(q[bb, s0 + r0 : s0 + r0 + BC, bh, 0:DK], q_res[slot, 0:BC, 0:DK])
                                T.copy(k[bb, s0 + r0 : s0 + r0 + BC, bh, 0:DK], k_res[slot, 0:BC, 0:DK])
                                T.copy(g[bb, s0 + r0 : s0 + r0 + BC, bh, 0:DK], gexp_res[slot, 0:BC, 0:DK])
                                # in-place gate exponents (r6 pattern): gexp =
                                # exp(g*ln2), negexp = exp(-g*ln2) built from the
                                # SAME pre-Exp scaled value as r5 (bit-identical).
                                T.tile.mul(gexp_res[slot, 0:BC, 0:DK], gexp_res[slot, 0:BC, 0:DK], LN2)
                                T.tile.mul(negexp_res[slot, 0:BC, 0:DK], gexp_res[slot, 0:BC, 0:DK], -1.0)
                                T.tile.exp(gexp_res[slot, 0:BC, 0:DK], gexp_res[slot, 0:BC, 0:DK])
                                T.tile.exp(negexp_res[slot, 0:BC, 0:DK], negexp_res[slot, 0:BC, 0:DK])
                                # three GEMM operands at DK128 whole width
                                # (kneg / qge / kbge, r5 semantics):
                                T.tile.mul(tb, k_res[slot, 0:BC, 0:DK], negexp_res[slot, 0:BC, 0:DK])
                                T.copy(tb, ws_in[(cid * NSLOT + slot) * NTILE_IN + 0, r0 : r0 + BC, 0:DK])
                                T.tile.mul(tc, q_res[slot, 0:BC, 0:DK], gexp_res[slot, 0:BC, 0:DK])
                                T.copy(tc, ws_in[(cid * NSLOT + slot) * NTILE_IN + 1, r0 : r0 + BC, 0:DK])
                                T.tile.mul(tb, k_res[slot, 0:BC, 0:DK], ta)
                                T.tile.mul(tb, tb, gexp_res[slot, 0:BC, 0:DK])
                                T.copy(tb, ws_in[(cid * NSLOT + slot) * NTILE_IN + 2, r0 : r0 + BC, 0:DK])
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
                                # three ws_out fragments at whole DK width
                                T.copy(ws_out[obase + 0, r0e : r0e + BC, 0:DK], ta)
                                T.copy(ws_out[obase + 1, r0e : r0e + BC, 0:DK], tb)
                                T.copy(ws_out[obase + 2, r0e : r0e + BC, 0:DK], tc)
                                # gate scale (r5 semantics): ta = dq_raw*gexp,
                                # tb = dk_raw*gexp, tc = dkt*negexp (dkt_s)
                                T.tile.mul(ta, ta, gexp_res[oslot, 0:BC, 0:DK])
                                T.tile.mul(tb, tb, gexp_res[oslot, 0:BC, 0:DK])
                                T.tile.mul(tc, tc, negexp_res[oslot, 0:BC, 0:DK])
                                # dg_a: q_res in place (q's last read of this slot)
                                T.tile.mul(q_res[oslot, 0:BC, 0:DK], q_res[oslot, 0:BC, 0:DK], ta)
                                # db2 product into gexp_res (gexp's last read was
                                # the gate scale above): dk_raw*gexp * k
                                T.tile.mul(gexp_res[oslot, 0:BC, 0:DK], tb, k_res[oslot, 0:BC, 0:DK])
                                # two narrow row-reduces: logical width 64 over a
                                # physical row of 128 fp32 (left / right DK64
                                # slices, r5 two-slice db2 semantics)
                                T.reduce_sum(gexp_res[oslot, 0:BC, 0:64], db_r, dim=1, clear=True)
                                T.copy(db_r, db2[0, bb_e, s0e + r0e : s0e + r0e + BC, bh_e])
                                T.reduce_sum(gexp_res[oslot, 0:BC, 64:DK], db_r, dim=1, clear=True)
                                T.copy(db_r, db2[1, bb_e, s0e + r0e : s0e + r0e + BC, bh_e])
                                # dq2: gexp_res reloaded with raw dq (512B rows)
                                T.copy(dq[bb_e, s0e + r0e : s0e + r0e + BC, bh_e, 0:DK], gexp_res[oslot, 0:BC, 0:DK])
                                T.tile.add(ta, ta, gexp_res[oslot, 0:BC, 0:DK])
                                # beta broadcast into gexp_res; dk2b in tb
                                T.tile.broadcast(gexp_res[oslot, 0:BC, 0:DK], beta_res[oslot * BC : oslot * BC + BC], axis=1)
                                T.tile.mul(tb, tb, gexp_res[oslot, 0:BC, 0:DK])
                                # negexp_res reloaded with raw dg (negexp's last
                                # read was the tc gate scale above)
                                T.copy(dg[bb_e, s0e + r0e : s0e + r0e + BC, bh_e, 0:DK], negexp_res[oslot, 0:BC, 0:DK])
                                # dg2 in gexp_res: (dk2b - dkt_s)*k + dg_a + dg
                                # (r5 summation order kept)
                                T.tile.sub(gexp_res[oslot, 0:BC, 0:DK], tb, tc)
                                T.tile.mul(gexp_res[oslot, 0:BC, 0:DK], gexp_res[oslot, 0:BC, 0:DK], k_res[oslot, 0:BC, 0:DK])
                                T.tile.add(gexp_res[oslot, 0:BC, 0:DK], gexp_res[oslot, 0:BC, 0:DK], q_res[oslot, 0:BC, 0:DK])
                                T.tile.add(gexp_res[oslot, 0:BC, 0:DK], gexp_res[oslot, 0:BC, 0:DK], negexp_res[oslot, 0:BC, 0:DK])
                                # q_res reloaded with raw dk (q_res's last read was
                                # the dg_a operand above)
                                T.copy(dk[bb_e, s0e + r0e : s0e + r0e + BC, bh_e, 0:DK], q_res[oslot, 0:BC, 0:DK])
                                # dk2 in tb: dk2b + dk + dkt_s (r5 order kept)
                                T.tile.add(tb, tb, q_res[oslot, 0:BC, 0:DK])
                                T.tile.add(tb, tb, tc)
                                # batched 128-column write-backs
                                T.copy(ta, dq2[bb_e, s0e + r0e : s0e + r0e + BC, bh_e, 0:DK])
                                T.copy(gexp_res[oslot, 0:BC, 0:DK], dg2[bb_e, s0e + r0e : s0e + r0e + BC, bh_e, 0:DK])
                                T.copy(tb, dk2[bb_e, s0e + r0e : s0e + r0e + BC, bh_e, 0:DK])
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
