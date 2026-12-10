"""wy_fast fp32 no-wkg-A-copy: native FP32 both loops; W/KG loop A reload removed.

Same semantics as wy_fast.py (KDA chunked WY recompute_w_u_fwd, fwd only).
Only the GEMM precision chain differs: the right operand (beta*v resp.
beta*k*2^g) stays fp32 and A_c is cast to fp32 once per block, so each
block GEMM is a single native fp32 gemm_v0 instead of two bf16 hi/lo gemms.
"""

import os

import torch
import tilelang
from tilelang import language as T

COPY_CASE = os.environ.get("WY_COPY_CASE", "baseline")

LN2 = 0.6931471805599453

PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE: True,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_SYNC: True,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: True,
    tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: True,
}

_BLOCK_CHOICES = (64, 48, 32, 16)


def _check_shape(B, S, H, DK, DV, chunk_size):
    if chunk_size != 64:
        raise ValueError(f"chunk_size must be 64, got {chunk_size}")
    if S % chunk_size != 0:
        raise ValueError(f"S={S} must be divisible by chunk_size={chunk_size}")
    if DK % 16 != 0 or DK < 32:
        raise ValueError(f"DK={DK} must be a multiple of 16 and >= 32")
    if DV % 16 != 0 or DV < 32:
        raise ValueError(f"DV={DV} must be a multiple of 16 and >= 32")


def _check_dtype(k, v, beta, gk, A):
    if k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
        raise ValueError("k and v must be bfloat16")
    if beta.dtype != torch.bfloat16 or A.dtype != torch.bfloat16:
        raise ValueError("beta and A must be bfloat16")
    if gk.dtype != torch.float32:
        raise ValueError("gk must be float32")


def _pick_block_d(dim):
    for blk in _BLOCK_CHOICES:
        if dim % blk == 0:
            return blk
    raise ValueError(f"DK/DV={dim} unsupported: must be a multiple of 16")


@tilelang.jit(out_idx=[5, 6, 7], pass_configs=PASS_CONFIGS)
def wy_fast_fwd(B, S, H, DK, DV, chunk_size=64, block_DK=None, block_DV=None):
    """JIT factory: single fused kernel recomputing (w, u, kg) per (chunk,b,h)."""
    _check_shape(B, S, H, DK, DV, chunk_size)
    BS = chunk_size
    NT = S // BS
    GRID = NT * B * H
    bDK = block_DK if block_DK is not None else _pick_block_d(DK)
    bDV = block_DV if block_DV is not None else _pick_block_d(DV)
    n_blk_k = DK // bDK
    n_blk_v = DV // bDV
    pipe_u = n_blk_v == 2

    @T.prim_func
    def main(
        K: T.Tensor((B, S, H, DK), "bfloat16"),  # type: ignore
        V: T.Tensor((B, S, H, DV), "bfloat16"),  # type: ignore
        BetaFlat: T.Tensor((B, S * H), "bfloat16"),  # type: ignore
        G: T.Tensor((B, S, H, DK), "float32"),  # type: ignore
        A: T.Tensor((B, S, H, BS), "bfloat16"),  # type: ignore
        W: T.Tensor((B, S, H, DK), "bfloat16"),  # type: ignore
        U: T.Tensor((B, S, H, DV), "bfloat16"),  # type: ignore
        KG: T.Tensor((B, S, H, DK), "bfloat16"),  # type: ignore
    ):
        with T.Kernel(GRID, threads=1, is_npu=True) as (cid):
            bs = cid % NT
            bbh = cid // NT
            bb = bbh // H
            bh = bbh % H
            s0 = bs * BS

            # ---- shared prologue: A_c + beta column ----
            a_bf = T.alloc_shared([BS, BS], "bfloat16")
            a_ub = T.alloc_shared([BS, BS], "float32")
            A_l1 = T.alloc_shared([BS, BS], "float32")

            # NOTE (parser-scope fix): buffers are allocated unconditionally
            # because the TVM script parser treats allocations inside a
            # Python-if block as not visible outside that block.
            D_l1 = T.alloc_shared([BS, BS], "float32")
            a2_ub = T.alloc_shared([BS, BS], "float32")
            beta_tile = T.alloc_shared([BS * H], "bfloat16")
            off_i32 = T.alloc_shared([BS], "int32")
            off_u32 = T.alloc_shared([BS], "uint32")
            bt_bf = T.alloc_shared([BS], "bfloat16")
            bt = T.alloc_shared([BS], "float32")

            T.copy(BetaFlat[bb, s0 * H : (s0 + BS) * H], beta_tile)
            T.tile.arith_progression(off_i32, bh * 2, H * 2)
            T.reinterpretcast(off_u32, off_i32, "uint32_t")
            T.tile.gather(bt_bf, beta_tile, off_u32, 0)
            T.copy(bt_bf, bt)

            T.copy(A[bb, s0 : s0 + BS, bh, :], a_bf)
            T.copy(a_bf, a_ub)

            if COPY_CASE in (
                "different_source_same_l1",
                "different_source_different_l1",
            ):
                T.tile.mul(a2_ub, a_ub, -1.0)

            # ---- u path: u = A_c @ (beta * v), DV block loop ----
            bt2d_v = T.alloc_shared([BS, bDV], "float32")
            v_half = T.alloc_shared([BS, bDV], "bfloat16")
            v_ub = T.alloc_shared([BS, bDV], "float32")
            vb_l1 = T.alloc_shared([BS, bDV], "float32")
            u_frag = T.alloc_fragment([BS, bDV], "float32")
            u_ub = T.alloc_shared([BS, bDV], "float32")
            u_half = T.alloc_shared([BS, bDV], "bfloat16")

            if pipe_u:
                for i_v in T.Pipelined(2, num_stages=2):
                    T.copy(a_ub, A_l1)
                    T.copy(V[bb, s0 : s0 + BS, bh, i_v * bDV : (i_v + 1) * bDV], v_half)
                    T.copy(v_half, v_ub)
                    T.tile.broadcast(bt2d_v, bt, axis=1)
                    T.tile.mul(v_ub, v_ub, bt2d_v)
                    T.copy(v_ub, vb_l1)
                    T.gemm_v0(A_l1, vb_l1, u_frag, init=True)
                    T.copy(u_frag, u_ub)
                    T.copy(u_ub, u_half)
                    T.copy(u_half, U[bb, s0 : s0 + BS, bh, i_v * bDV : (i_v + 1) * bDV])

            else:
                for i_v in T.serial(n_blk_v):
                    T.copy(a_ub, A_l1)
                    T.copy(V[bb, s0 : s0 + BS, bh, i_v * bDV : (i_v + 1) * bDV], v_half)
                    T.copy(v_half, v_ub)
                    T.tile.broadcast(bt2d_v, bt, axis=1)
                    T.tile.mul(v_ub, v_ub, bt2d_v)
                    T.copy(v_ub, vb_l1)
                    T.gemm_v0(A_l1, vb_l1, u_frag, init=True)
                    T.copy(u_frag, u_ub)
                    T.copy(u_ub, u_half)
                    T.copy(u_half, U[bb, s0 : s0 + BS, bh, i_v * bDV : (i_v + 1) * bDV])

            # ---- w + kg path, DK block loop ----
            bt2d_k = T.alloc_shared([BS, bDK], "float32")
            k_half = T.alloc_shared([BS, bDK], "bfloat16")
            k_ub = T.alloc_shared([BS, bDK], "float32")
            g_ub = T.alloc_shared([BS, bDK], "float32")
            gL_ub = T.alloc_shared([BS, bDK], "float32")
            gexp_ub = T.alloc_shared([BS, bDK], "float32")
            kbg_f32 = T.alloc_shared([BS, bDK], "float32")
            kbg_l1 = T.alloc_shared([BS, bDK], "float32")
            w_frag = T.alloc_fragment([BS, bDK], "float32")
            w_ub = T.alloc_shared([BS, bDK], "float32")
            w_half = T.alloc_shared([BS, bDK], "bfloat16")
            gn_ub = T.alloc_shared([bDK], "float32")
            gn2d_ub = T.alloc_shared([BS, bDK], "float32")
            kg_ub = T.alloc_shared([BS, bDK], "float32")
            kg_half = T.alloc_shared([BS, bDK], "bfloat16")

            for i_k in T.serial(n_blk_k):
                T.copy(K[bb, s0 : s0 + BS, bh, i_k * bDK : (i_k + 1) * bDK], k_half)
                T.copy(k_half, k_ub)
                T.copy(G[bb, s0 : s0 + BS, bh, i_k * bDK : (i_k + 1) * bDK], g_ub)
                T.tile.mul(gL_ub, g_ub, LN2)
                T.tile.exp(gexp_ub, gL_ub)
                T.tile.broadcast(bt2d_k, bt, axis=1)
                T.tile.mul(kbg_f32, k_ub, bt2d_k)
                T.tile.mul(kbg_f32, kbg_f32, gexp_ub)
                T.copy(kbg_f32, kbg_l1)

                if COPY_CASE == "same_source_same_l1":
                    T.copy(a_ub, A_l1)

                elif COPY_CASE == "different_source_same_l1":
                    T.copy(a2_ub, A_l1)

                elif COPY_CASE == "same_source_different_l1":
                    T.copy(a_ub, D_l1)

                elif COPY_CASE == "different_source_different_l1":
                    T.copy(a2_ub, D_l1)

                if COPY_CASE in (
                    "same_source_different_l1",
                    "different_source_different_l1",
                ):
                    T.gemm_v0(D_l1, kbg_l1, w_frag, init=True)
                else:
                    T.gemm_v0(A_l1, kbg_l1, w_frag, init=True)
                T.copy(w_frag, w_ub)
                T.copy(w_ub, w_half)
                T.copy(w_half, W[bb, s0 : s0 + BS, bh, i_k * bDK : (i_k + 1) * bDK])
                # kg = k * 2^(g_n - g)
                T.copy(G[bb, s0 + BS - 1, bh, i_k * bDK : (i_k + 1) * bDK], gn_ub)
                T.tile.mul(gn_ub, gn_ub, LN2)
                T.tile.broadcast(gn2d_ub, gn_ub, axis=0)
                T.tile.sub(gn2d_ub, gn2d_ub, gL_ub)
                T.tile.exp(gn2d_ub, gn2d_ub)
                T.tile.mul(kg_ub, k_ub, gn2d_ub)
                T.copy(kg_ub, kg_half)
                T.copy(kg_half, KG[bb, s0 : s0 + BS, bh, i_k * bDK : (i_k + 1) * bDK])

    return main


def wy_fast(k, v, beta, gk, A, chunk_size=64, use_kg=True):
    """fwd host API. k/v/beta/A bf16, gk fp32 -> (w, u, kg) bf16."""
    assert use_kg, "use_kg=False is outside the supported domain"
    B, S, H, DK = k.shape
    DV = v.shape[-1]
    _check_shape(B, S, H, DK, DV, chunk_size)
    _check_dtype(k, v, beta, gk, A)
    beta_flat = beta.view(B, S * H)

    kernel = wy_fast_fwd(B, S, H, DK, DV, chunk_size)
    w, u, kg = kernel(k, v, beta_flat, gk, A)
    # no internal synchronize (the benchmark harness owns timing)
    return w, u, kg


__all__ = ["wy_fast", "wy_fast_fwd", "PASS_CONFIGS", "LN2"]
