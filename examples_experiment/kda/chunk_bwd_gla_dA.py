"""chunk_bwd_gla_dA: KDA chunked backward dA gradient term on Ascend 910B3.

Semantics: for each 64-token chunk c of each (batch b, head h),

    dA[c][t, u] = (do @ v^T)[t, u] * scale    when t >= u (diagonal inclusive)
                0                              when t <  u

i.e. dA = tril(do @ v^T) * scale. do/v are [B, S, H, DV] bf16 (consumed via
zero-copy 3D views [B, S, H*DV] of the bshd tensors), dA is
[B, S, H, chunk_size] fp32.

Dual-path dispatch:

* FAST path -- predicate (chunk_size==64, H%4==0, S%64==0, DV%16==0, the
  L1 capacity gate satisfied): a fixed-core (T.Kernel(20, threads=2)) 4-head
  aggregated kernel. One task = 1 chunk x 4 adjacent heads. Each task
  wide-row loads do/v [64, 4*DV] (1024B/row contiguous at DV=128) into
  double-slot L1 buffers (manual ping-pong, prefetch of the next pair of
  tasks into the released slots); per head the [64, DV] L1 band is
  explicitly copied into L0A / L0B (V side transposed) and one bf16 x bf16
  -> fp32 T.mma per head (4 independent L0C accumulators, no cross-head
  mixing). The 4 L0C results go through the toolchain-mandated explicit GM
  relay workspace ([CORE, PT, 4, BS, BS], one 4-segment slot per
  (core, task)) into UB, where scale-mul + half-height tril Select + strided dA store
  run per head. Head-group-first task order
  (gh = tid % NG fastest) makes the 20 concurrent cores cover a full 16KB
  DRAM row band of one chunk, fixing the per-head MTE2 strided-read
  bottleneck of the one-task-per-head granularity.
* FALLBACK path -- anything else: the general-path kernel: fixed-core grid
  T.Kernel(20, threads=TB) with an in-core T.serial task loop over
  PT = ceildiv(GRID, 20) iterations, chunk-major task-id parsing
  (bhh = tid % (B*H), bs = tid // (B*H)), one explicit relay workspace
  slot per (core, iteration) (workspace[CORE, PT, BS, BS]: L0C -> GM ->
  UB as two explicit copies), a TB=2/1 compile-time branch (threads=2
  for the block-divisible domain, threads=1 for the trailing-partial-
  chunk variant), and T.min redirect of out-of-range remainder
  iterations to the last valid task.

Shared conventions (both paths):

1. The tril mask is applied with T.tile.select (VSEL_TENSOR_SCALAR_MODE)
   against a bit-packed uint8 constant (Msk[BS*BS//8]: bit (t*BS+u),
   LSB-first, is 1 iff t >= u). A multiplicative 0/1 mask cannot clear
   non-finite values (Inf*0 = NaN), while Select zeroes them exactly. The
   select runs on the HALF-HEIGHT region [0:BS/2, 0:BS] with threads=2
   (full tile with the threads=1 tail variant): the vid-reduction
   pass auto-splits recognized binary ops (mul et al.) but NOT
   tile.select, so the half region keeps each vid's element count aligned
   with its own 32 rows and 256B mask half.
2. do/v/dA are consumed through zero-copy 3D views [B, S, H*D]: with
   threads=2 the vid-reduction pass adds the sub-block row offset to GM
   dimension (gm_dims - ub_dims); 4D bshd slices would land it on the H
   index (silent head corruption), while 3D row slices land it on the S
   rows exactly.
3. Element math uses buffer-level T.tile.* only (element T.Parallel loops
   are a measured antipattern on this toolchain).
4. The explicit relay workspace is mandatory: the toolchain rewrites
   copy_l0c_to_ub into copy_l0c_to_gm unconditionally, so the L0C -> UB
   handoff is written as two explicit copies (L0C -> workspace GM, then
   workspace GM -> UB), cross-core flags auto-injected by AUTO_CV_SYNC
   (workspace-named buffers), one distinct slot per (core, task) on the
   general path / per (core, task, head) on the fast path.
5. The task-loop frame is branch-free (no IfThenElse around the T.min
   redirect): out-of-range tasks redirect with T.min to the last valid
   task (bit-identical redundant recompute). The general-path tail variant
   branches
   ONLY the do/v loads and the dA store on a runtime bs == NT-1 test
   while the gemm and the relay copies stay unbranched (one matching C/V
   relay pair for the auto cross-core sync); the fast path keeps its
   whole body branch-free.
"""

import tilelang
import torch
from tilelang import language as T

PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE: True,  # automatic C/V split
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_SYNC: True,  # cross-core relay sync
    tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: True,  # intra-core pipe sync (mandatory)
    tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: True,  # UB/L1 lifetime planning
}


def _check_domain(B, S, H, DV, chunk_size):
    """Static domain gate: reject out-of-domain compile-time constants."""
    if chunk_size < 16 or chunk_size % 16 != 0:
        raise ValueError(f"chunk_size={chunk_size} unsupported: must be >= 16 and a multiple of 16 (bf16 gemm M/N fractals)")
    if DV % 16 != 0:
        raise ValueError(f"DV={DV} unsupported: must be a multiple of 16 (bf16 gemm K fractals)")
    if B < 1 or S < 1 or H < 1:
        raise ValueError(f"B={B}, S={S}, H={H} must all be >= 1")


# ============================================================================
# General-path fallback kernel -- fixed-core grid T.Kernel(20,
# threads=TB) with an
# in-core T.serial task loop and one explicit relay workspace slot per
# (core, iteration): the L0C->UB handoff is written as two explicit copies
# (L0C -> workspace GM, then workspace GM -> UB) against workspace_idx=[4],
# chunk-major task-id parsing (bhh = tid % (B*H)), and a TB=2/1
# compile-time branch (threads=2 block-divisible / threads=1 tail variant).
# out_idx uses an ABSOLUTE index over the declared signature (DO, V, Msk,
# dA): the L0C->UB relay makes AUTO_CV_COMBINE inject one relay GM
# parameter at the END of the resolved param list, so a relative
# out_idx=-1 would resolve to the injected relay instead of dA (the
# adapter then treats dA as an input and overruns).
# ============================================================================
@tilelang.jit(out_idx=[3], workspace_idx=[4], pass_configs=PASS_CONFIGS)
def chunk_bwd_gla_dA_kernel(B, S, H, DV, scale=1.0, chunk_size=64):
    """General-path fallback kernel: dA = tril(do @ v^T) * scale per
    (chunk, b, h). A fixed-core grid T.Kernel(20, threads=TB) with an
    in-core T.serial task
    loop and an EXPLICIT per-iteration relay workspace slot
    (workspace[cid, t, :, :]): the L0C->GM->UB handoff is written as two
    explicit copies against the workspace_idx parameter, one relay slot per
    (core, iteration) -- no WAR between successive iterations (a single
    auto-injected relay slot reused across iterations has exactly that
    WAR). The Msk load is hoisted out of the
    loop. Out-of-range remainder iterations redirect to the last valid
    task (tid_valid = min(tid, GRID-1)) -- branch-free, redundant
    recompute of a bit-identical result.
    """
    _check_domain(B, S, H, DV, chunk_size)
    BS = chunk_size
    NT = (S + BS - 1) // BS  # ceildiv(S, BS), compile-time constant
    GRID = NT * B * H  # logical (chunk, b, h) tasks
    CORE = 20  # fixed-core count (910B3 cube cores)
    PT = (GRID + CORE - 1) // CORE  # tasks per core (ceildiv)
    LAST = GRID - 1
    # threads=2 for the block-divisible domain (vid-split UB rows across
    # the 2 AIV sub-blocks); the trailing-partial-chunk variant uses
    # threads=1 (vid-reduction row alignment). Decided at compile time.
    TB = 2 if S % BS == 0 else 1
    SEL_ROWS = BS // 2 if TB == 2 else BS

    @T.prim_func
    def kernel(
        DO: T.Tensor((B, S, H * DV), "bfloat16"),  # type: ignore
        V: T.Tensor((B, S, H * DV), "bfloat16"),  # type: ignore
        Msk: T.Tensor((BS * BS // 8,), "uint8"),  # type: ignore
        dA: T.Tensor((B, S, H * BS), "float32"),  # type: ignore
        workspace: T.Tensor((CORE, PT, BS, BS), "float32"),  # type: ignore
    ):
        with T.Kernel(CORE, threads=TB, is_npu=True) as (cid):
            # GEMM operands (L1) and the fp32 accumulator (L0C). Allocated
            # ONCE per core; the task loop reuses every buffer (single
            # version, serialized by the auto-sync pass).
            do_l1 = T.alloc_shared((BS, DV), "bfloat16")  # gemm LHS
            v_l1 = T.alloc_shared((BS, DV), "bfloat16")  # gemm RHS
            dA_frag = T.alloc_fragment((BS, BS), "float32")  # L0C accumulator
            dA_ub = T.alloc_shared((BS, BS), "float32")  # UB mask/scale domain
            msk_bits = T.alloc_shared((BS * BS // 8,), "uint8")  # tril bitmap

            T.copy(Msk[0 : BS * BS // 8], msk_bits)  # hoisted: once per core

            for t in T.serial(PT):
                tid = T.min(cid + t * CORE, LAST)  # branch-free tail redirect
                # Chunk-major task-id parsing -- consecutive tid values
                # walk the HEADS of one chunk first (bh = tid % (B*H), bs =
                # tid // (B*H)): the 20 concurrently-executing cores read
                # 20 consecutive 256B segments of the SAME 16KB DRAM row
                # (row-buffer hits), and a single core's serial sequence
                # only advances the DRAM row once per 64 tasks instead of
                # once per task (chunk-low parsing = 20MB stride per
                # in-core iteration).
                bhh = tid % (B * H)  # (batch*H + head) index
                bs = tid // (B * H)  # chunk index
                bb = bhh // H  # batch
                bh = bhh % H  # head
                s0 = bs * BS  # chunk start row

                if S % BS == 0:
                    # Block-divisible fast path (the benchmark domain).
                    T.copy(DO[bb, s0 : s0 + BS, bh * DV : (bh + 1) * DV], do_l1)
                    T.copy(V[bb, s0 : s0 + BS, bh * DV : (bh + 1) * DV], v_l1)
                    T.gemm_v0(do_l1, v_l1, dA_frag, transpose_B=True, init=True)
                    # explicit relay: L0C -> GM workspace slot (Cube side)
                    T.copy(dA_frag, workspace[cid, t, 0:BS, 0:BS])
                    # explicit relay: GM workspace slot -> UB (Vector side)
                    T.copy(workspace[cid, t, 0:BS, 0:BS], dA_ub)
                    T.tile.mul(dA_ub, dA_ub, scale)  # scale BEFORE mask: the Select
                    # below zeroes any non-finite upper-triangle values exactly.
                    T.tile.select(
                        dA_ub[0:SEL_ROWS, 0:BS],  # half-height region (vid-split)
                        msk_bits,
                        dA_ub[0:SEL_ROWS, 0:BS],
                        0.0,
                        "VSEL_TENSOR_SCALAR_MODE",
                    )
                    T.copy(dA_ub, dA[bb, s0 : s0 + BS, bh * BS : (bh + 1) * BS])
                else:
                    # Trailing partial chunk (TB=1): the last chunk has a
                    # compile-time-constant tail_rows = S % BS. The do/v
                    # loads and the dA store are branched (runtime tid, so
                    # the tail arm is a runtime IfThenElse); the gemm and
                    # the relay copies stay UNBRANCHED.
                    tail_rows = S % BS
                    if bs == NT - 1:
                        T.copy(
                            DO[bb, s0 : s0 + tail_rows, bh * DV : (bh + 1) * DV],
                            do_l1[0:tail_rows, 0:DV],
                        )
                        T.copy(
                            V[bb, s0 : s0 + tail_rows, bh * DV : (bh + 1) * DV],
                            v_l1[0:tail_rows, 0:DV],
                        )
                    else:
                        T.copy(DO[bb, s0 : s0 + BS, bh * DV : (bh + 1) * DV], do_l1)
                        T.copy(V[bb, s0 : s0 + BS, bh * DV : (bh + 1) * DV], v_l1)
                    T.gemm_v0(do_l1, v_l1, dA_frag, transpose_B=True, init=True)
                    T.copy(dA_frag, workspace[cid, t, 0:BS, 0:BS])
                    T.copy(workspace[cid, t, 0:BS, 0:BS], dA_ub)
                    T.tile.mul(dA_ub, dA_ub, scale)
                    T.tile.select(
                        dA_ub[0:SEL_ROWS, 0:BS],  # full tile (single vid)
                        msk_bits,
                        dA_ub[0:SEL_ROWS, 0:BS],
                        0.0,
                        "VSEL_TENSOR_SCALAR_MODE",
                    )
                    if bs == NT - 1:
                        T.copy(
                            dA_ub[0:tail_rows, 0:BS],
                            dA[bb, s0 : s0 + tail_rows, bh * BS : (bh + 1) * BS],
                        )
                    else:
                        T.copy(dA_ub, dA[bb, s0 : s0 + BS, bh * BS : (bh + 1) * BS])

    return kernel


# ============================================================================
# Fast-path kernel: 4-head aggregated wide-row loads + explicit L1->L0A/L0B
# copies + 4 independent T.mma + explicit relay workspace + manual L1
# double-slot ping-pong. Expert-style explicit memory management
# (alloc_L1/L0A/L0B/L0C/ub) with explicit T.Scope("C"/"V") coexisting with
# the shared four-switch pass_configs (documented legal: valid explicit scopes
# are preserved; AUTO_CV_COMBINE auto-places the un-scoped GM->L1 prefetch
# loads, which feed Cube-side L0A/L0B, onto the Cube).
# ============================================================================
@tilelang.jit(out_idx=[3], workspace_idx=[4], pass_configs=PASS_CONFIGS)
def chunk_bwd_gla_dA_kernel_fast(B, S, H, DV, scale=1.0, chunk_size=64):
    """Fast-path kernel: dA = tril(do @ v^T) * scale, one task = 1 chunk x 4
    adjacent heads, fixed-core grid with a branch-free in-core task loop.

    NOTE (implementation constraint): the TVMScript parser silently DROPS
    statements emitted from Python helper functions called inside the
    @T.prim_func body (bisected on-device: helper-emitted T.copy vanishes
    from the generated kernel). Everything below is therefore fully
    INLINE -- the prologue / pair-loop / epilogue bodies are spelled out.
    """
    _check_domain(B, S, H, DV, chunk_size)
    BS = chunk_size  # == 64 on the fast path (dispatch predicate)
    NG = H // 4  # head groups
    NT = S // BS  # chunks (S % BS == 0 on the fast path)
    NTASK = NT * NG * B  # logical tasks
    CORE = 20  # fixed-core count (910B3 cube cores)
    PT = (NTASK + CORE - 1) // CORE  # tasks per core (ceildiv)
    LAST = NTASK - 1
    WIDE = 4 * DV  # wide-row column band (4 adjacent heads)

    @T.prim_func
    def kernel(
        DO: T.Tensor((B, S, H * DV), "bfloat16"),  # type: ignore
        V: T.Tensor((B, S, H * DV), "bfloat16"),  # type: ignore
        Msk: T.Tensor((BS * BS // 8,), "uint8"),  # type: ignore
        dA: T.Tensor((B, S, H * BS), "float32"),  # type: ignore
        workspace: T.Tensor((CORE, PT, 4, BS, BS), "float32"),  # type: ignore
    ):
        with T.Kernel(CORE, threads=2, is_npu=True) as (cid):
            # ---- L1 double slots (distinct buffer names: AUTO_SYNC WAR
            # analysis is per name -- same name serializes, distinct names
            # parallelize, so the prefetch into one slot overlaps the
            # compute out of the other) ----
            do_l1_a = T.alloc_L1((BS, WIDE), "bfloat16")  # slot A
            do_l1_b = T.alloc_L1((BS, WIDE), "bfloat16")  # slot B
            v_l1_a = T.alloc_L1((BS, WIDE), "bfloat16")  # slot A
            v_l1_b = T.alloc_L1((BS, WIDE), "bfloat16")  # slot B
            # ---- L0 buffers: one serial-reused A/B pair; 4 independent
            # L0C accumulators (no WAR, M pipe and FIX pipe can overlap) ----
            A_L0 = T.alloc_L0A((BS, DV), "bfloat16")  # 16KiB @ DV=128
            B_L0 = T.alloc_L0B((DV, BS), "bfloat16")  # 16KiB @ DV=128
            C0_L0 = T.alloc_L0C((BS, BS), "float32")  # head 0 accumulator
            C1_L0 = T.alloc_L0C((BS, BS), "float32")  # head 1
            C2_L0 = T.alloc_L0C((BS, BS), "float32")  # head 2
            C3_L0 = T.alloc_L0C((BS, BS), "float32")  # head 3 (64KiB total)
            # ---- UB ----
            dA_ub = T.alloc_ub((BS, BS), "float32")  # mask/scale domain (4 heads serial)
            msk_bits = T.alloc_ub((BS * BS // 8,), "uint8")  # tril bitmap

            T.copy(Msk[0 : BS * BS // 8], msk_bits)  # hoisted: once per core

            # ---- prologue: stage the first pair into slots A/B. Task
            # parsing is head-group-first (gh = tid % NG fastest): the 20
            # concurrent cores cover the 16 groups of one chunk (full 16KB
            # DRAM row band). T.min redirects out-of-range tasks to the
            # last valid one (bit-identical redundant recompute) ----
            if PT >= 1:
                tid0 = T.min(cid, LAST)
                gh0 = tid0 % NG
                bs0 = (tid0 // NG) % NT
                bb0 = tid0 // (NG * NT)
                T.copy(
                    DO[bb0, bs0 * BS : bs0 * BS + BS, gh0 * WIDE : gh0 * WIDE + WIDE],
                    do_l1_a,
                )
                T.copy(
                    V[bb0, bs0 * BS : bs0 * BS + BS, gh0 * WIDE : gh0 * WIDE + WIDE],
                    v_l1_a,
                )
            if PT >= 2:
                tid1 = T.min(cid + CORE, LAST)
                gh1 = tid1 % NG
                bs1 = (tid1 // NG) % NT
                bb1 = tid1 // (NG * NT)
                T.copy(
                    DO[bb1, bs1 * BS : bs1 * BS + BS, gh1 * WIDE : gh1 * WIDE + WIDE],
                    do_l1_b,
                )
                T.copy(
                    V[bb1, bs1 * BS : bs1 * BS + BS, gh1 * WIDE : gh1 * WIDE + WIDE],
                    v_l1_b,
                )

            # ---- main pair loop: each body computes tasks 2*t2 (slot A)
            # and 2*t2+1 (slot B) and prefetches the next pair into the
            # just-released slots (fixed A/B rotation, no runtime slot
            # index, zero IfThenElse) ----
            K = PT // 2
            if K >= 1:
                for t2 in T.serial(K):
                    # ===== task A = 2*t2, compute from slot A =====
                    tidA = T.min(cid + (2 * t2) * CORE, LAST)
                    ghA = tidA % NG
                    bsA = (tidA // NG) % NT
                    bbA = tidA // (NG * NT)
                    s0A = bsA * BS
                    with T.Scope("C"):
                        # head 0
                        T.copy(do_l1_a[0:BS, 0:DV], A_L0)
                        T.copy(v_l1_a[0:BS, 0:DV], B_L0, transpose=True)
                        T.mma(A_L0, B_L0, C0_L0, init=True)
                        # head 1
                        T.copy(do_l1_a[0:BS, DV : 2 * DV], A_L0)
                        T.copy(v_l1_a[0:BS, DV : 2 * DV], B_L0, transpose=True)
                        T.mma(A_L0, B_L0, C1_L0, init=True)
                        # head 2
                        T.copy(do_l1_a[0:BS, 2 * DV : 3 * DV], A_L0)
                        T.copy(v_l1_a[0:BS, 2 * DV : 3 * DV], B_L0, transpose=True)
                        T.mma(A_L0, B_L0, C2_L0, init=True)
                        # head 3
                        T.copy(do_l1_a[0:BS, 3 * DV : 4 * DV], A_L0)
                        T.copy(v_l1_a[0:BS, 3 * DV : 4 * DV], B_L0, transpose=True)
                        T.mma(A_L0, B_L0, C3_L0, init=True)
                        # explicit relay: L0C -> GM workspace slots (fixpipe)
                        T.copy(C0_L0, workspace[cid, 2 * t2, 0, 0:BS, 0:BS])
                        T.copy(C1_L0, workspace[cid, 2 * t2, 1, 0:BS, 0:BS])
                        T.copy(C2_L0, workspace[cid, 2 * t2, 2, 0:BS, 0:BS])
                        T.copy(C3_L0, workspace[cid, 2 * t2, 3, 0:BS, 0:BS])
                    with T.Scope("V"):
                        T.copy(workspace[cid, 2 * t2, 0, 0:BS, 0:BS], dA_ub)
                        T.tile.mul(dA_ub, dA_ub, scale)
                        T.tile.select(
                            dA_ub[0 : BS // 2, 0:BS],
                            msk_bits,
                            dA_ub[0 : BS // 2, 0:BS],
                            0.0,
                            "VSEL_TENSOR_SCALAR_MODE",
                        )
                        T.copy(
                            dA_ub,
                            dA[
                                bbA,
                                s0A : s0A + BS,
                                (4 * ghA + 0) * BS : (4 * ghA + 0 + 1) * BS,
                            ],
                        )
                        T.copy(workspace[cid, 2 * t2, 1, 0:BS, 0:BS], dA_ub)
                        T.tile.mul(dA_ub, dA_ub, scale)
                        T.tile.select(
                            dA_ub[0 : BS // 2, 0:BS],
                            msk_bits,
                            dA_ub[0 : BS // 2, 0:BS],
                            0.0,
                            "VSEL_TENSOR_SCALAR_MODE",
                        )
                        T.copy(
                            dA_ub,
                            dA[
                                bbA,
                                s0A : s0A + BS,
                                (4 * ghA + 1) * BS : (4 * ghA + 1 + 1) * BS,
                            ],
                        )
                        T.copy(workspace[cid, 2 * t2, 2, 0:BS, 0:BS], dA_ub)
                        T.tile.mul(dA_ub, dA_ub, scale)
                        T.tile.select(
                            dA_ub[0 : BS // 2, 0:BS],
                            msk_bits,
                            dA_ub[0 : BS // 2, 0:BS],
                            0.0,
                            "VSEL_TENSOR_SCALAR_MODE",
                        )
                        T.copy(
                            dA_ub,
                            dA[
                                bbA,
                                s0A : s0A + BS,
                                (4 * ghA + 2) * BS : (4 * ghA + 2 + 1) * BS,
                            ],
                        )
                        T.copy(workspace[cid, 2 * t2, 3, 0:BS, 0:BS], dA_ub)
                        T.tile.mul(dA_ub, dA_ub, scale)
                        T.tile.select(
                            dA_ub[0 : BS // 2, 0:BS],
                            msk_bits,
                            dA_ub[0 : BS // 2, 0:BS],
                            0.0,
                            "VSEL_TENSOR_SCALAR_MODE",
                        )
                        T.copy(
                            dA_ub,
                            dA[
                                bbA,
                                s0A : s0A + BS,
                                (4 * ghA + 3) * BS : (4 * ghA + 3 + 1) * BS,
                            ],
                        )
                    # ===== prefetch task 2*t2+2 into slot A =====
                    tidN = T.min(cid + (2 * t2 + 2) * CORE, LAST)
                    ghN = tidN % NG
                    bsN = (tidN // NG) % NT
                    bbN = tidN // (NG * NT)
                    T.copy(
                        DO[bbN, bsN * BS : bsN * BS + BS, ghN * WIDE : ghN * WIDE + WIDE],
                        do_l1_a,
                    )
                    T.copy(
                        V[bbN, bsN * BS : bsN * BS + BS, ghN * WIDE : ghN * WIDE + WIDE],
                        v_l1_a,
                    )
                    # ===== task B = 2*t2+1, compute from slot B =====
                    tidB = T.min(cid + (2 * t2 + 1) * CORE, LAST)
                    ghB = tidB % NG
                    bsB = (tidB // NG) % NT
                    bbB = tidB // (NG * NT)
                    s0B = bsB * BS
                    with T.Scope("C"):
                        T.copy(do_l1_b[0:BS, 0:DV], A_L0)
                        T.copy(v_l1_b[0:BS, 0:DV], B_L0, transpose=True)
                        T.mma(A_L0, B_L0, C0_L0, init=True)
                        T.copy(do_l1_b[0:BS, DV : 2 * DV], A_L0)
                        T.copy(v_l1_b[0:BS, DV : 2 * DV], B_L0, transpose=True)
                        T.mma(A_L0, B_L0, C1_L0, init=True)
                        T.copy(do_l1_b[0:BS, 2 * DV : 3 * DV], A_L0)
                        T.copy(v_l1_b[0:BS, 2 * DV : 3 * DV], B_L0, transpose=True)
                        T.mma(A_L0, B_L0, C2_L0, init=True)
                        T.copy(do_l1_b[0:BS, 3 * DV : 4 * DV], A_L0)
                        T.copy(v_l1_b[0:BS, 3 * DV : 4 * DV], B_L0, transpose=True)
                        T.mma(A_L0, B_L0, C3_L0, init=True)
                        T.copy(C0_L0, workspace[cid, 2 * t2 + 1, 0, 0:BS, 0:BS])
                        T.copy(C1_L0, workspace[cid, 2 * t2 + 1, 1, 0:BS, 0:BS])
                        T.copy(C2_L0, workspace[cid, 2 * t2 + 1, 2, 0:BS, 0:BS])
                        T.copy(C3_L0, workspace[cid, 2 * t2 + 1, 3, 0:BS, 0:BS])
                    with T.Scope("V"):
                        T.copy(workspace[cid, 2 * t2 + 1, 0, 0:BS, 0:BS], dA_ub)
                        T.tile.mul(dA_ub, dA_ub, scale)
                        T.tile.select(
                            dA_ub[0 : BS // 2, 0:BS],
                            msk_bits,
                            dA_ub[0 : BS // 2, 0:BS],
                            0.0,
                            "VSEL_TENSOR_SCALAR_MODE",
                        )
                        T.copy(
                            dA_ub,
                            dA[
                                bbB,
                                s0B : s0B + BS,
                                (4 * ghB + 0) * BS : (4 * ghB + 0 + 1) * BS,
                            ],
                        )
                        T.copy(workspace[cid, 2 * t2 + 1, 1, 0:BS, 0:BS], dA_ub)
                        T.tile.mul(dA_ub, dA_ub, scale)
                        T.tile.select(
                            dA_ub[0 : BS // 2, 0:BS],
                            msk_bits,
                            dA_ub[0 : BS // 2, 0:BS],
                            0.0,
                            "VSEL_TENSOR_SCALAR_MODE",
                        )
                        T.copy(
                            dA_ub,
                            dA[
                                bbB,
                                s0B : s0B + BS,
                                (4 * ghB + 1) * BS : (4 * ghB + 1 + 1) * BS,
                            ],
                        )
                        T.copy(workspace[cid, 2 * t2 + 1, 2, 0:BS, 0:BS], dA_ub)
                        T.tile.mul(dA_ub, dA_ub, scale)
                        T.tile.select(
                            dA_ub[0 : BS // 2, 0:BS],
                            msk_bits,
                            dA_ub[0 : BS // 2, 0:BS],
                            0.0,
                            "VSEL_TENSOR_SCALAR_MODE",
                        )
                        T.copy(
                            dA_ub,
                            dA[
                                bbB,
                                s0B : s0B + BS,
                                (4 * ghB + 2) * BS : (4 * ghB + 2 + 1) * BS,
                            ],
                        )
                        T.copy(workspace[cid, 2 * t2 + 1, 3, 0:BS, 0:BS], dA_ub)
                        T.tile.mul(dA_ub, dA_ub, scale)
                        T.tile.select(
                            dA_ub[0 : BS // 2, 0:BS],
                            msk_bits,
                            dA_ub[0 : BS // 2, 0:BS],
                            0.0,
                            "VSEL_TENSOR_SCALAR_MODE",
                        )
                        T.copy(
                            dA_ub,
                            dA[
                                bbB,
                                s0B : s0B + BS,
                                (4 * ghB + 3) * BS : (4 * ghB + 3 + 1) * BS,
                            ],
                        )
                    # ===== prefetch task 2*t2+3 into slot B =====
                    tidM = T.min(cid + (2 * t2 + 3) * CORE, LAST)
                    ghM = tidM % NG
                    bsM = (tidM // NG) % NT
                    bbM = tidM // (NG * NT)
                    T.copy(
                        DO[bbM, bsM * BS : bsM * BS + BS, ghM * WIDE : ghM * WIDE + WIDE],
                        do_l1_b,
                    )
                    T.copy(
                        V[bbM, bsM * BS : bsM * BS + BS, ghM * WIDE : ghM * WIDE + WIDE],
                        v_l1_b,
                    )

            # ---- epilogue: odd PT leaves one task in slot A ----
            if PT % 2 == 1:
                tidL = T.min(cid + (PT - 1) * CORE, LAST)
                ghL = tidL % NG
                bsL = (tidL // NG) % NT
                bbL = tidL // (NG * NT)
                s0L = bsL * BS
                with T.Scope("C"):
                    T.copy(do_l1_a[0:BS, 0:DV], A_L0)
                    T.copy(v_l1_a[0:BS, 0:DV], B_L0, transpose=True)
                    T.mma(A_L0, B_L0, C0_L0, init=True)
                    T.copy(do_l1_a[0:BS, DV : 2 * DV], A_L0)
                    T.copy(v_l1_a[0:BS, DV : 2 * DV], B_L0, transpose=True)
                    T.mma(A_L0, B_L0, C1_L0, init=True)
                    T.copy(do_l1_a[0:BS, 2 * DV : 3 * DV], A_L0)
                    T.copy(v_l1_a[0:BS, 2 * DV : 3 * DV], B_L0, transpose=True)
                    T.mma(A_L0, B_L0, C2_L0, init=True)
                    T.copy(do_l1_a[0:BS, 3 * DV : 4 * DV], A_L0)
                    T.copy(v_l1_a[0:BS, 3 * DV : 4 * DV], B_L0, transpose=True)
                    T.mma(A_L0, B_L0, C3_L0, init=True)
                    T.copy(C0_L0, workspace[cid, PT - 1, 0, 0:BS, 0:BS])
                    T.copy(C1_L0, workspace[cid, PT - 1, 1, 0:BS, 0:BS])
                    T.copy(C2_L0, workspace[cid, PT - 1, 2, 0:BS, 0:BS])
                    T.copy(C3_L0, workspace[cid, PT - 1, 3, 0:BS, 0:BS])
                with T.Scope("V"):
                    T.copy(workspace[cid, PT - 1, 0, 0:BS, 0:BS], dA_ub)
                    T.tile.mul(dA_ub, dA_ub, scale)
                    T.tile.select(
                        dA_ub[0 : BS // 2, 0:BS],
                        msk_bits,
                        dA_ub[0 : BS // 2, 0:BS],
                        0.0,
                        "VSEL_TENSOR_SCALAR_MODE",
                    )
                    T.copy(
                        dA_ub,
                        dA[
                            bbL,
                            s0L : s0L + BS,
                            (4 * ghL + 0) * BS : (4 * ghL + 0 + 1) * BS,
                        ],
                    )
                    T.copy(workspace[cid, PT - 1, 1, 0:BS, 0:BS], dA_ub)
                    T.tile.mul(dA_ub, dA_ub, scale)
                    T.tile.select(
                        dA_ub[0 : BS // 2, 0:BS],
                        msk_bits,
                        dA_ub[0 : BS // 2, 0:BS],
                        0.0,
                        "VSEL_TENSOR_SCALAR_MODE",
                    )
                    T.copy(
                        dA_ub,
                        dA[
                            bbL,
                            s0L : s0L + BS,
                            (4 * ghL + 1) * BS : (4 * ghL + 1 + 1) * BS,
                        ],
                    )
                    T.copy(workspace[cid, PT - 1, 2, 0:BS, 0:BS], dA_ub)
                    T.tile.mul(dA_ub, dA_ub, scale)
                    T.tile.select(
                        dA_ub[0 : BS // 2, 0:BS],
                        msk_bits,
                        dA_ub[0 : BS // 2, 0:BS],
                        0.0,
                        "VSEL_TENSOR_SCALAR_MODE",
                    )
                    T.copy(
                        dA_ub,
                        dA[
                            bbL,
                            s0L : s0L + BS,
                            (4 * ghL + 2) * BS : (4 * ghL + 2 + 1) * BS,
                        ],
                    )
                    T.copy(workspace[cid, PT - 1, 3, 0:BS, 0:BS], dA_ub)
                    T.tile.mul(dA_ub, dA_ub, scale)
                    T.tile.select(
                        dA_ub[0 : BS // 2, 0:BS],
                        msk_bits,
                        dA_ub[0 : BS // 2, 0:BS],
                        0.0,
                        "VSEL_TENSOR_SCALAR_MODE",
                    )
                    T.copy(
                        dA_ub,
                        dA[
                            bbL,
                            s0L : s0L + BS,
                            (4 * ghL + 3) * BS : (4 * ghL + 3 + 1) * BS,
                        ],
                    )

    return kernel


_MSK_CACHE = {}


def _get_msk(device, chunk_size):
    """Inclusive-tril bit-packed constant, built once per (device, chunk).

    Packed LSB-first into chunk*chunk//8 bytes (the VSEL selMask
    convention): bit (t*chunk + u) of the little-endian byte stream is 1
    iff t >= u (diagonal included).
    """
    key = (str(device), chunk_size)
    if key not in _MSK_CACHE:
        n = chunk_size * chunk_size
        m = torch.tril(torch.ones(chunk_size, chunk_size, dtype=torch.uint8), 0).reshape(-1)
        bits = torch.zeros(n // 8, dtype=torch.uint8)
        for b in range(8):
            bits |= (m[b::8] << b).to(torch.uint8)
        _MSK_CACHE[key] = bits.to(device)
    return _MSK_CACHE[key]


def chunk_bwd_gla_dA(do, v, scale=1.0, chunk_size=64):
    """Host API: do/v [B,S,H,DV] bf16 (contiguous) -> dA [B,S,H,BT] fp32.

    dA[b, c*BT+t, h, u] = tril(do @ v^T)[t, u] * scale. Dual-path dispatch:

    * fast path (chunk_size==64, H%4==0, S%64==0, DV%16==0, L1 capacity
      gate): the 4-head aggregated kernel via zero-copy 3D views
      [B, S, H*DV];
    * otherwise: the general-path kernel (tail-block variants included).

    Inputs are passed to the kernel as zero-copy 3D views (pure metadata);
    the tril bitmap constant is built once per (device, chunk_size) and
    reused.
    """
    if do.dim() != 4:
        raise ValueError(f"input 'do' shape {tuple(do.shape)} mismatched, expected (B, S, H, DV)")
    if do.shape != v.shape:
        raise ValueError(f"input shapes differ: do {tuple(do.shape)} vs v {tuple(v.shape)}")
    if do.dtype is not torch.bfloat16 or v.dtype is not torch.bfloat16:
        raise ValueError("inputs 'do'/'v' must be bfloat16")
    if not (do.is_contiguous() and v.is_contiguous()):
        raise ValueError("inputs 'do'/'v' must be contiguous")
    B, S, H, DV = do.shape
    _check_domain(B, S, H, DV, chunk_size)
    BS = chunk_size
    msk = _get_msk(do.device, BS)
    do_view = do.view(B, S, H * DV)
    v_view = v.view(B, S, H * DV)
    # L1 capacity gate for the fast path: the four double-slot L1 buffers are
    # 4 x [BS, 4*DV] bf16 in total. They must fit the 512 KiB AIC L1
    # (with BS == 64 this caps DV at 256); larger DV falls back to the
    # general path.
    l1_fits = 4 * BS * 4 * DV * 2 <= 512 * 1024
    if chunk_size == 64 and H % 4 == 0 and S % 64 == 0 and DV % 16 == 0 and l1_fits:
        kernel = chunk_bwd_gla_dA_kernel_fast(B, S, H, DV, scale, chunk_size)
    else:
        kernel = chunk_bwd_gla_dA_kernel(B, S, H, DV, scale, chunk_size)
    return kernel(do_view, v_view, msk).view(B, S, H, BS)


__all__ = [
    "chunk_bwd_gla_dA",
    "chunk_bwd_gla_dA_kernel",
    "chunk_bwd_gla_dA_kernel_fast",
    "PASS_CONFIGS",
]
