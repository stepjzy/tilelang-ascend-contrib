"""Tests for the AscendVidReduction Pass.

Tests ``src/transform/ascend_vid_reduction.cc`` which handles the C:V=1:2
(``threads=2``) scenario in Developer mode.

Each test compiles a kernel with ``threads=2`` (or ``threads=1`` as
baseline), runs on NPU, and compares against a torch reference.  If the
Pass transforms the IR incorrectly, the kernel produces wrong results
or crashes.

Scenarios covered (mirroring patterns from
``examples/developer_mode/sparse_flash_attn_developer_only_vid_reduce.py``,
``gelu_mul_developer.py``, ``flash_attn_bshd_developer.py``):

1. **UB allocation + UB copy** — UB first dim halved, GM vid offset.
2. **T.Parallel loop (1D)** — tile op size and loop extent halved.
3. **Skip-set + workspace loop offset** — ``T.copy(KV[b_i, idx_ub[bi_i],
   g_i, :D], kv_ub)`` where GM index contains UB BufferLoad, triggering
   ``buffers_skip_vid_reduction`` so ``kv_ub`` shape is preserved, and
   ``T.copy(kv_ub, ws[cid, bi_i, :])`` where kv_ub is in skip set,
   loop-var vid offset (``!ub_was_vid_reduced`` path).
4. **T.tile ops** — ``T.tile.mul/add/exp`` size halved (``IsTileOp``).
5. **T.tile + T.Parallel** — ``for h_i, j in T.Parallel(v_block, D):
   acc_o[h_i, j] = acc_o[h_i, j] * m_i_prev[h_i]``
   (``LoopVarUsedInVidReducedUbFirstDim``).
6. **T.tile + for range** — ``for h_i in range(block_M):
   T.tile.div(acc_o[h_i, :], ...)`` (``LoopVarUsedInVidReducedUbFirstDim``).
7. **BufferRegion** — ``T.copy(ws[cid, 0:v_block, :], acc_s_ub_)`` GM slice
   → UB (``ModifyBufferRegions``).
8. **Baseline threads=1** — Pass is a no-op.
"""

import pytest
import tilelang
import tvm
import tilelang.language as T
import torch


pass_configs = {
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE: True,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_SYNC: True,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: True,
    tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: True,
}


@pytest.fixture(scope="session", autouse=True)
def clear_cache():
    tilelang.cache.clear_cache()
    yield


@pytest.fixture
def setup_random_seed():
    torch.manual_seed(0)
    yield


# ============================================================
# 1) GM -> UB -> GM identity (UB allocation + UB copy)
#
# Mirrors: T.copy(Q[..., :D], q_l1) / T.copy(acc_o_half, Output[...])
# Pass: a_ub first dim halved, GM indices get vid offset.
# ============================================================


def gm_ub_gm_identity(M, N, block_M, block_N, dtype="float16"):
    m_num = M // block_M
    n_num = N // block_N

    @T.prim_func
    def main(A: T.Tensor((M, N), dtype), C: T.Tensor((M, N), dtype)):
        with T.Kernel(m_num * n_num, threads=2, is_npu=True) as (cid):
            bx = cid // n_num
            by = cid % n_num
            a_ub = T.alloc_shared((block_M, block_N), dtype)
            T.copy(A[bx * block_M, by * block_N], a_ub)
            T.copy(a_ub, C[bx * block_M, by * block_N])

    return main


@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_vid_reduction_gm_ub_gm_identity(setup_random_seed, target):
    M, N, block_M, block_N = 1024, 128, 128, 128
    func = tilelang.compile(gm_ub_gm_identity(M, N, block_M, block_N), out_idx=[1], pass_configs=pass_configs, target=target)
    a = torch.randn(M, N, dtype=torch.float16).npu()
    torch.npu.synchronize()
    out = func(a)
    torch.npu.synchronize()
    torch.testing.assert_close(out, a, rtol=1e-2, atol=1e-2)


# ============================================================
# 2) 1D T.Parallel elementwise (for i in T.Parallel(v_block):)
#
# Mirrors: for i in T.Parallel(v_block):
#              m_i[i] = T.max(m_i[i], m_i_prev[i])
# Pass: a_ub/c_ub first (only) dim halved, tile op size halved.
# ============================================================


def parallel_elementwise_1d(M, block_M, dtype="float16"):
    m_num = M // block_M

    @T.prim_func
    def main(A: T.Tensor((M,), dtype), C: T.Tensor((M,), dtype)):
        with T.Kernel(m_num, threads=2, is_npu=True) as (cid):
            bx = cid % m_num
            a_ub = T.alloc_shared((block_M,), dtype)
            c_ub = T.alloc_shared((block_M,), dtype)
            T.copy(A[bx * block_M], a_ub)
            for i in T.Parallel(block_M):
                c_ub[i] = a_ub[i] * 2.0 + 1.0
            T.copy(c_ub, C[bx * block_M])

    return main


@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_vid_reduction_parallel_elementwise_1d(setup_random_seed, target):
    M, block_M = 1024, 128
    func = tilelang.compile(parallel_elementwise_1d(M, block_M), out_idx=[1], pass_configs=pass_configs, target=target)
    a = torch.randn(M, dtype=torch.float16).npu()
    torch.npu.synchronize()
    out = func(a)
    torch.npu.synchronize()
    ref = a * 2.0 + 1.0
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)


# ============================================================
# 3) Skip-set + workspace loop offset (dual buffer: kv_ub + kv_tail_ub)
#
# Mirrors the reference pattern:
#   T.copy(KV[b_i, indices_ub_[bi_i], g_i, :D], kv_ub)       # GM->UB, skip!
#   T.copy(KV[b_i, indices_ub_[bi_i], g_i, D:], kv_tail_ub)  # GM->UB, skip!
#   T.copy(kv_ub, workspace_1[cid, bi_i, :])                  # UB->GM ws (output)
#   T.copy(kv_tail_ub, workspace_2[cid, bi_i, :])             # UB->GM ws (output)
#
# Pass (IndicesContainUbBufferLoad + !ub_was_vid_reduced in
# ascend_vid_reduction.cc):
#   * GM index `idx_ub[bi_i]` contains UB BufferLoad
#     -> kv_ub AND kv_tail_ub added to buffers_skip_vid_reduction,
#        shape NOT halved (skip-set)
#   * idx_ub (normal UB) IS halved: BI -> BI // 2
#   * for bi_i loop halved (bi_i indexes vid-reduced idx_ub)
#   * vid offset injected into ws[cid, bi_i + vid*(BI//2), :] via the
#     !ub_was_vid_reduced loop-var path: since kv_ub is in skip set (not
#     vid-reduced), the GM index gets vid offset through current_loops_
#     + GmDimNeedsVidOffset instead of the standard vid*ub_shape[0] path
#
# Uses 4D GM index (KV[b_i, idx_ub[bi_i], g_i, :D]) matching the
# reference example so the codegen generates a constant mask=1.
# ws1/ws2 are declared as outputs (out_idx) to avoid GM->GM copy.
# ============================================================


def gm_gather_skip_set_dual(B, SKV, G, D_full, D_main, D_tail, BI, dtype="float16"):
    block_num = B * 4

    @T.prim_func
    def main(
        KV: T.Tensor((B, SKV, G, D_full), dtype),
        IDX: T.Tensor((B, 4, G, BI), "int32"),
        ws1: T.Tensor((block_num, BI, D_main), dtype),
        ws2: T.Tensor((block_num, BI, D_tail), dtype),
    ):
        with T.Kernel(block_num, threads=2, is_npu=True) as (cid):
            b_i = cid // 4
            s_i = cid % 4
            g_i = 0

            idx_ub = T.alloc_shared((BI,), "int32")
            kv_ub = T.alloc_shared((D_main,), dtype)
            kv_tail_ub = T.alloc_shared((D_tail,), dtype)

            T.copy(IDX[b_i, s_i, g_i, 0:BI], idx_ub)

            for bi_i in range(BI):
                T.copy(KV[b_i, idx_ub[bi_i], g_i, :D_main], kv_ub)
                T.copy(KV[b_i, idx_ub[bi_i], g_i, D_main:], kv_tail_ub)
                T.copy(kv_ub, ws1[cid, bi_i, :])
                T.copy(kv_tail_ub, ws2[cid, bi_i, :])

    return main


@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_vid_reduction_skip_set_dual_buffer(setup_random_seed, target):
    """kv_ub/kv_tail_ub in skip set; gather via 4D GM index; ws loop offset."""
    B, SKV, G, D_full, D_main, D_tail, BI = 1, 256, 1, 128, 64, 64, 64
    block_num = B * 4

    func = tilelang.compile(
        gm_gather_skip_set_dual(B, SKV, G, D_full, D_main, D_tail, BI), out_idx=[2, 3], pass_configs=pass_configs, target=target
    )
    kv = torch.randn(B, SKV, G, D_full, dtype=torch.float16).npu()
    idx = torch.arange(BI, dtype=torch.int32).npu().repeat(B * 4 * G).reshape(B, 4, G, BI)
    torch.npu.synchronize()

    ws1, ws2 = func(kv, idx)
    torch.npu.synchronize()

    ref_ws1 = torch.empty_like(ws1)
    ref_ws2 = torch.empty_like(ws2)
    for cid in range(block_num):
        b_i = cid // 4
        s_i = cid % 4
        for bi_i in range(BI):
            kv_idx = idx[b_i, s_i, 0, bi_i].item()
            ref_ws1[cid, bi_i, :] = kv[b_i, kv_idx, 0, :D_main]
            ref_ws2[cid, bi_i, :] = kv[b_i, kv_idx, 0, D_main:]

    torch.testing.assert_close(ws1, ref_ws1, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(ws2, ref_ws2, rtol=1e-2, atol=1e-2)


# ============================================================
# 4) T.tile ops (IsTileOp: binary/unary/scalar/compare/sin-cos)
#
# Mirrors: T.tile.mul(temp_ub, a1_ub, temp_ub) / T.tile.exp(temp_ub, temp_ub)
#          (from gelu_mul_developer.py)
# Pass: tile op last size arg halved (ModifyTileOpSize in ascend_vid_reduction.cc).
# Covers all tile op categories in IsTileOp() as a single chained pipeline
# where each step's output feeds the next, so any incorrect size halving
# propagates to the final result sin(a + sqrt(e)) + cos(a):
#   binary_op: add/sub/max/min/mul/div — chain reduces to temp=1
#   unary_op:  exp/sqrt/relu — temp = sqrt(e)
#   scalar_op: leaky_relu/axpy — temp = a + sqrt(e)
#   sin/cos:   sin(temp) + cos(a) — final output
#   compare:   compare(GT) — Pass processes size, result not in output chain
# ============================================================


def tile_ops_kernel(M, N, block_M, block_N, dtype="float16"):
    m_num = M // block_M
    n_num = N // block_N

    @T.prim_func
    def main(A: T.Tensor((M, N), dtype), B: T.Tensor((M, N), dtype)):
        with T.Kernel(m_num * n_num, threads=2, is_npu=True) as (cid):
            bx = cid // n_num
            by = cid % n_num
            a_ub = T.alloc_shared((block_M, block_N), dtype)
            b_ub = T.alloc_shared((block_M, block_N), dtype)
            temp_ub = T.alloc_shared((block_M, block_N), dtype)

            T.copy(A[bx * block_M, by * block_N], a_ub)

            # binary_op: add/sub/max/min/mul/div — chain: temp = 1
            T.tile.add(temp_ub, a_ub, a_ub)  # temp = 2a
            T.tile.sub(temp_ub, temp_ub, a_ub)  # temp = a
            T.tile.max(temp_ub, temp_ub, a_ub)  # temp = a
            T.tile.min(temp_ub, temp_ub, a_ub)  # temp = a
            T.tile.mul(temp_ub, temp_ub, a_ub)  # temp = a^2
            T.tile.add(temp_ub, temp_ub, 1.0)  # temp = a^2 + 1
            T.tile.div(temp_ub, temp_ub, temp_ub)  # temp = 1

            # unary_op: exp/sqrt/relu — temp = sqrt(e)
            T.tile.exp(temp_ub, temp_ub)  # temp = e
            T.tile.sqrt(temp_ub, temp_ub)  # temp = sqrt(e)
            T.tile.relu(temp_ub, temp_ub)  # temp = sqrt(e)

            # scalar_op: leaky_relu/axpy — temp = a + sqrt(e)
            T.tile.leaky_relu(temp_ub, temp_ub, 0.1)  # temp = sqrt(e)
            T.tile.axpy(temp_ub, a_ub, 1.0)  # temp = a + sqrt(e)

            # sin/cos: b = sin(temp) + cos(a) = sin(a + sqrt(e)) + cos(a)
            T.tile.sin(b_ub, temp_ub)  # b = sin(a + sqrt(e))
            T.tile.cos(temp_ub, a_ub)  # temp = cos(a)
            T.tile.add(b_ub, b_ub, temp_ub)  # b = sin(a + sqrt(e)) + cos(a)

            # compare (Pass processes its size; result not in output chain)
            T.tile.compare(temp_ub, a_ub, 0.0, "GT")

            T.copy(b_ub, B[bx * block_M, by * block_N])

    return main


@pytest.mark.parametrize("target", ["ascendc"])
def test_vid_reduction_tile_ops(setup_random_seed, target):
    M, N, block_M, block_N = 256, 128, 64, 128
    func = tilelang.compile(tile_ops_kernel(M, N, block_M, block_N), out_idx=[1], pass_configs=pass_configs, target=target)
    a = torch.randn(M, N, dtype=torch.float16).npu()
    torch.npu.synchronize()
    b = func(a)
    torch.npu.synchronize()
    af = a.float()
    sqrt_e = torch.sqrt(torch.exp(torch.tensor(1.0)))
    ref = (torch.sin(af + sqrt_e) + torch.cos(af)).half()
    torch.testing.assert_close(b, ref, rtol=1e-2, atol=1e-2)


# ============================================================
# 4b) cast / mul_add_dst / silu tile ops
#
# Mirrors: T.tile.cast(w0, w_half0, "CAST_NONE", dim_per_core) /
#          T.tile.mul_add_dst(state0, x_ub, w3) / T.tile.silu(y_ub, tmp)
#          (from causal_conv1d_decode.py)
# Pass: tile op last size arg halved (ModifyTileOpSize +
# IsTileOp in ascend_vid_reduction.cc).
# Chain: a16 -> cast fp32 -> mul_add_dst (acc += a*a) -> silu ->
# cast back to fp16, so any incorrect size halving propagates to
# the final result silu(a + a^2).
# ============================================================


def tile_cast_ops_kernel(M, N, block_M, block_N):
    m_num = M // block_M
    n_num = N // block_N

    @T.prim_func
    def main(A: T.Tensor((M, N), "float16"), B: T.Tensor((M, N), "float16")):
        with T.Kernel(m_num * n_num, threads=2, is_npu=True) as (cid):
            bx = cid // n_num
            by = cid % n_num
            a_ub = T.alloc_shared((block_M, block_N), "float16")
            w_ub = T.alloc_shared((block_M, block_N), "float16")
            a_f32 = T.alloc_shared((block_M, block_N), "float32")
            w_f32 = T.alloc_shared((block_M, block_N), "float32")
            out_f32 = T.alloc_shared((block_M, block_N), "float32")
            b_ub = T.alloc_shared((block_M, block_N), "float16")

            T.copy(A[bx * block_M, by * block_N], a_ub)
            T.copy(A[bx * block_M, by * block_N], w_ub)

            # cast: last arg is the element count
            T.tile.cast(a_f32, a_ub, "CAST_NONE", block_M * block_N)
            T.tile.cast(w_f32, w_ub, "CAST_NONE", block_M * block_N)

            # mul_add_dst: a_f32 = w_f32 * w_f32 + a_f32
            T.tile.mul_add_dst(a_f32, w_f32, w_f32)

            # silu: out = a / (1 + exp(-a))
            T.tile.silu(out_f32, a_f32)

            # cast back to fp16
            T.tile.cast(b_ub, out_f32, "CAST_RINT", block_M * block_N)

            T.copy(b_ub, B[bx * block_M, by * block_N])

    return main


@pytest.mark.parametrize("target", ["ascendc"])
def test_vid_reduction_tile_cast_ops(setup_random_seed, target):
    M, N, block_M, block_N = 256, 128, 64, 128
    func = tilelang.compile(tile_cast_ops_kernel(M, N, block_M, block_N), out_idx=[1], pass_configs=pass_configs, target=target)
    a = torch.randn(M, N, dtype=torch.float16).npu()
    torch.npu.synchronize()
    b = func(a)
    torch.npu.synchronize()
    af = a.float()
    acc = af + af * af
    ref = (acc / (1.0 + torch.exp(-acc))).half()
    torch.testing.assert_close(b, ref, rtol=1e-2, atol=1e-2)


# ============================================================
# 5) T.tile + T.Parallel (LoopVarUsedInVidReducedUbFirstDim)
#
# Mirrors: for h_i, j in T.Parallel(v_block, D):
#              acc_o[h_i, j] = acc_o[h_i, j] * m_i_prev[h_i]
# Pass: UB first dim halved, T.Parallel extent halved.
# ============================================================


def tile_parallel_kernel(M, N, block_M, block_N, dtype="float16"):
    m_num = M // block_M
    n_num = N // block_N

    @T.prim_func
    def main(A: T.Tensor((M, N), dtype), C: T.Tensor((M, N), dtype)):
        with T.Kernel(m_num * n_num, threads=2, is_npu=True) as (cid):
            bx = cid // n_num
            by = cid % n_num
            a_ub = T.alloc_shared((block_M, block_N), dtype)
            scale_ub = T.alloc_shared((block_M,), dtype)
            c_ub = T.alloc_shared((block_M, block_N), dtype)

            T.copy(A[bx * block_M, by * block_N], a_ub)
            T.tile.fill(scale_ub, 2.0)
            for h_i, j in T.Parallel(block_M, block_N):
                c_ub[h_i, j] = a_ub[h_i, j] * scale_ub[h_i]
            T.copy(c_ub, C[bx * block_M, by * block_N])

    return main


@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_vid_reduction_tile_parallel(setup_random_seed, target):
    M, N, block_M, block_N = 256, 128, 128, 128
    func = tilelang.compile(tile_parallel_kernel(M, N, block_M, block_N), out_idx=[1], pass_configs=pass_configs, target=target)
    a = torch.randn(M, N, dtype=torch.float16).npu()
    torch.npu.synchronize()
    c = func(a)
    torch.npu.synchronize()
    ref = a * 2.0
    torch.testing.assert_close(c, ref, rtol=1e-2, atol=1e-2)


# ============================================================
# 6) T.tile + for range (LoopVarUsedInVidReducedUbFirstDim)
#
# Mirrors: for h_i in range(block_M):
#              T.tile.div(acc_o[h_i, :], acc_o[h_i, :], sumexp[h_i])
# Pass: UB first dim halved, for range extent halved.
# ============================================================


def tile_range_kernel(M, N, block_M, block_N, dtype="float16"):
    m_num = M // block_M
    n_num = N // block_N

    @T.prim_func
    def main(A: T.Tensor((M, N), dtype), C: T.Tensor((M, N), dtype)):
        with T.Kernel(m_num * n_num, threads=2, is_npu=True) as (cid):
            bx = cid // n_num
            by = cid % n_num
            a_ub = T.alloc_shared((block_M, block_N), dtype)
            scale_ub = T.alloc_shared((block_M,), dtype)
            c_ub = T.alloc_shared((block_M, block_N), dtype)

            T.copy(A[bx * block_M, by * block_N], a_ub)
            T.tile.fill(scale_ub, 3.0)
            T.copy(a_ub, c_ub)
            for h_i in range(block_M):
                T.tile.mul(c_ub[h_i, :], c_ub[h_i, :], scale_ub[h_i])
            T.copy(c_ub, C[bx * block_M, by * block_N])

    return main


@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_vid_reduction_tile_range(setup_random_seed, target):
    M, N, block_M, block_N = 256, 128, 128, 128
    func = tilelang.compile(tile_range_kernel(M, N, block_M, block_N), out_idx=[1], pass_configs=pass_configs, target=target)
    a = torch.randn(M, N, dtype=torch.float16).npu()
    torch.npu.synchronize()
    c = func(a)
    torch.npu.synchronize()
    ref = a * 3.0
    torch.testing.assert_close(c, ref, rtol=1e-2, atol=1e-2)


# ============================================================
# 7) BufferRegion (ModifyBufferRegions: GM slice -> UB)
#
# Mirrors: T.copy(workspace_3[cid, 0:v_block, :], acc_s_ub_)
# Pass: GM BufferRegion Range.min += vid * ub_new_shape[0],
#       region extent halved.
# ============================================================


def buffer_region_kernel(M, N, block_M, block_N, dtype="float16"):
    m_num = M // block_M
    n_num = N // block_N

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),
        C: T.Tensor((M, N), dtype),
        ws: T.Tensor((m_num * n_num, block_M, block_N), dtype),
    ):
        with T.Kernel(m_num * n_num, threads=2, is_npu=True) as (cid):
            bx = cid // n_num
            by = cid % n_num
            a_ub = T.alloc_shared((block_M, block_N), dtype)
            out_ub = T.alloc_shared((block_M, block_N), dtype)

            T.copy(A[bx * block_M, by * block_N], a_ub)
            T.copy(a_ub, ws[cid, 0:block_M, :])
            T.copy(ws[cid, 0:block_M, :], out_ub)
            T.copy(out_ub, C[bx * block_M, by * block_N])

    return main


@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_vid_reduction_buffer_region(setup_random_seed, target):
    M, N, block_M, block_N = 256, 128, 128, 128
    func = tilelang.compile(
        buffer_region_kernel(M, N, block_M, block_N), out_idx=[1], workspace_idx=[2], pass_configs=pass_configs, target=target
    )
    a = torch.randn(M, N, dtype=torch.float16).npu()
    torch.npu.synchronize()
    c = func(a)
    torch.npu.synchronize()
    torch.testing.assert_close(c, a, rtol=1e-2, atol=1e-2)


# ============================================================
# 8) Baseline: threads=1 (no vid reduction)
#
# With threads=1 the Pass is a no-op.  The kernel should produce
# correct results without any UB halving or vid offset injection.
# ============================================================


def gm_ub_gm_identity_t1(M, N, block_M, block_N, dtype="float16"):
    m_num = M // block_M
    n_num = N // block_N

    @T.prim_func
    def main(A: T.Tensor((M, N), dtype), C: T.Tensor((M, N), dtype)):
        with T.Kernel(m_num * n_num, threads=1, is_npu=True) as (cid):
            bx = cid // n_num
            by = cid % n_num
            a_ub = T.alloc_shared((block_M, block_N), dtype)
            T.copy(A[bx * block_M, by * block_N], a_ub)
            T.copy(a_ub, C[bx * block_M, by * block_N])

    return main


@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_no_vid_reduction_threads1_identity(setup_random_seed, target):
    M, N, block_M, block_N = 1024, 128, 128, 128
    func = tilelang.compile(gm_ub_gm_identity_t1(M, N, block_M, block_N), out_idx=[1], pass_configs=pass_configs, target=target)
    a = torch.randn(M, N).half().npu()
    torch.npu.synchronize()
    out = func(a)
    torch.npu.synchronize()
    torch.testing.assert_close(out, a, rtol=1e-2, atol=1e-2)


def parallel_elementwise_1d_t1(M, block_M, dtype="float16"):
    m_num = M // block_M

    @T.prim_func
    def main(A: T.Tensor((M,), dtype), C: T.Tensor((M,), dtype)):
        with T.Kernel(m_num, threads=1, is_npu=True) as (cid):
            bx = cid % m_num
            a_ub = T.alloc_shared((block_M,), dtype)
            c_ub = T.alloc_shared((block_M,), dtype)
            T.copy(A[bx * block_M], a_ub)
            for i in T.Parallel(block_M):
                c_ub[i] = a_ub[i] * 2.0 + 1.0
            T.copy(c_ub, C[bx * block_M])

    return main


@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_no_vid_reduction_threads1_elementwise(setup_random_seed, target):
    M, block_M = 1024, 128
    func = tilelang.compile(parallel_elementwise_1d_t1(M, block_M), out_idx=[1], pass_configs=pass_configs, target=target)
    a = torch.randn(M).half().npu()
    torch.npu.synchronize()
    out = func(a)
    torch.npu.synchronize()
    ref = a * 2.0 + 1.0
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)


# ============================================================
# 9) Broadcast axis=0 with threads=2 (issue #2035, defect 1)
#
# G[K] -> src[K] (UB) -> broadcast axis=0 -> dst[BS, K] (UB) -> O[BS, K]
# Pass: dst UB halved along rows; src UB replicated (skip set) so each
# vid loads the full row; trailing broadcast shape args rebuilt from
# the halved buffers; the injected tmp allocation is doubled before
# the pass halves its zero-offset view.
# ============================================================


def broadcast_axis0(BS, K, threads, dtype="float32"):
    @T.prim_func
    def main(G: T.Tensor((K,), dtype), O: T.Tensor((BS, K), dtype)):
        with T.Kernel(1, threads=threads, is_npu=True):
            src = T.alloc_shared((K,), dtype)
            dst = T.alloc_shared((BS, K), dtype)
            T.copy(G, src)
            T.tile.broadcast(dst, src, axis=0)
            T.copy(dst, O)

    return main


@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
@pytest.mark.parametrize("threads", [1, 2])
def test_vid_reduction_broadcast_axis0(setup_random_seed, target, threads):
    BS, K = 64, 32
    func = tilelang.compile(broadcast_axis0(BS, K, threads), out_idx=[1], pass_configs=pass_configs, target=target)
    g = torch.randn(K).npu()
    torch.npu.synchronize()
    out = func(g)
    torch.npu.synchronize()
    ref = g.cpu().unsqueeze(0).expand(BS, K)
    torch.testing.assert_close(out.cpu(), ref, rtol=1e-2, atol=1e-2)


# ============================================================
# 10) One-dimensional broadcast with threads=2
#
# G[1] -> src[1] (UB) -> broadcast -> dst[K] (UB) -> O[K]: the
# single destination axis is a data axis and is replicated (skip
# set); both vids compute the full broadcast and store the same
# value to GM.
# ============================================================


def broadcast_1d(K, threads, dtype="float32"):
    @T.prim_func
    def main(G: T.Tensor((1,), dtype), O: T.Tensor((K,), dtype)):
        with T.Kernel(1, threads=threads, is_npu=True):
            src = T.alloc_shared((1,), dtype)
            dst = T.alloc_shared((K,), dtype)
            T.copy(G, src)
            T.tile.broadcast(dst, src, axis=0)
            T.copy(dst, O)

    return main


# Note: the PTO target is deliberately not parametrized here. A
# one-dimensional broadcast fails on PTO even at threads=1 on the clean
# baseline (7cd56930), i.e. a pre-existing PTO codegen issue unrelated to
# the vid pass, which is out of scope for this fix.
@pytest.mark.parametrize("threads", [1, 2])
def test_vid_reduction_broadcast_1d(setup_random_seed, threads):
    K = 64
    func = tilelang.compile(broadcast_1d(K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
    g = torch.randn(1).npu()
    torch.npu.synchronize()
    out = func(g)
    torch.npu.synchronize()
    ref = g.cpu().expand(K)
    torch.testing.assert_close(out.cpu(), ref, rtol=1e-2, atol=1e-2)


# ============================================================
# 11) axis=0 broadcast with identical src/dst shapes (copy semantics)
#
# The frontend allows src_extent == dst_extent with axis=0 as a
# copy-shaped broadcast. This must NOT be treated as a row
# broadcast: both operands halve along the rows so the per-vid
# halves stay aligned and the trailing shapes remain equal
# (before this fix the source was replicated and the compiler
# rejected the call: "source and destination sizes must be
# provably equal or the source must be provably scalar").
# ============================================================


def broadcast_axis0_same_shape(BS, K, threads, dtype="float32"):
    @T.prim_func
    def main(G: T.Tensor((BS, K), dtype), O: T.Tensor((BS, K), dtype)):
        with T.Kernel(1, threads=threads, is_npu=True):
            src = T.alloc_shared((BS, K), dtype)
            dst = T.alloc_shared((BS, K), dtype)
            T.copy(G, src)
            T.tile.broadcast(dst, src, axis=0)
            T.copy(dst, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_reduction_broadcast_axis0_same_shape(setup_random_seed, threads):
    BS, K = 64, 32
    func = tilelang.compile(broadcast_axis0_same_shape(BS, K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
    g = torch.randn(BS, K).npu()
    torch.npu.synchronize()
    out = func(g)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), g.cpu(), rtol=1e-2, atol=1e-2)


def broadcast_1d_same_shape(K, threads, dtype="float32"):
    @T.prim_func
    def main(G: T.Tensor((K,), dtype), O: T.Tensor((K,), dtype)):
        with T.Kernel(1, threads=threads, is_npu=True):
            src = T.alloc_shared((K,), dtype)
            dst = T.alloc_shared((K,), dtype)
            T.copy(G, src)
            T.tile.broadcast(dst, src, axis=0)
            T.copy(dst, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_reduction_broadcast_1d_same_shape(setup_random_seed, threads):
    K = 64
    func = tilelang.compile(broadcast_1d_same_shape(K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
    g = torch.randn(K).npu()
    torch.npu.synchronize()
    out = func(g)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), g.cpu(), rtol=1e-2, atol=1e-2)


# ============================================================
# 12) BufferRegion broadcast operands are rejected at threads=2
#
# The trailing shape arguments describe the region extent, not the
# underlying buffer, so they cannot be rebuilt from the halved
# buffer shape. Region-based broadcasts also fail at threads=1 on
# the clean baseline (measured ratio~0.25), so refusing them at
# threads=2 is protection on top of a broken base path.
# ============================================================


def broadcast_region_dst(BS, K, threads):
    @T.prim_func
    def main(G: T.Tensor((1, K), "float32"), O: T.Tensor((BS, K), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            src = T.alloc_shared((1, K), "float32")
            dst = T.alloc_shared((BS, K), "float32")
            T.copy(G, src)
            T.tile.broadcast(dst[0:16, :], src, axis=0)
            T.copy(dst, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_reduction_broadcast_region_rejected(threads):
    BS, K = 64, 32
    if threads == 1:
        # Known pre-existing baseline defect: a region-based broadcast
        # produces wrong values even at threads=1 (out of scope here);
        # only assert it still compiles so the threads=2 rejection below
        # has a meaningful baseline.
        tilelang.compile(broadcast_region_dst(BS, K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
    else:
        with pytest.raises(tvm.error.TVMError, match="partial BufferRegion|whole buffers"):
            tilelang.compile(broadcast_region_dst(BS, K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")


def broadcast_region_src(BS, K, threads):
    @T.prim_func
    def main(G: T.Tensor((BS, 8), "float32"), O: T.Tensor((BS, K), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            src = T.alloc_shared((BS, 8), "float32")
            dst = T.alloc_shared((BS, K), "float32")
            T.copy(G, src)
            T.tile.broadcast(dst, src[:, 0:1], axis=1)
            T.copy(dst, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_reduction_broadcast_region_src_rejected(threads):
    BS, K = 64, 32
    if threads == 1:
        tilelang.compile(broadcast_region_src(BS, K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
    else:
        with pytest.raises(tvm.error.TVMError, match="partial BufferRegion|whole buffers"):
            tilelang.compile(broadcast_region_src(BS, K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")


# ============================================================
# 13) axis=1 broadcast: known pre-existing baseline defect
#
# The canonical axis=1 shape ([M,1] -> [M,N]) moves a [M,1] tile
# through GM with a 4-byte DMA block length, below the 32-byte
# alignment CANN requires, and yields wrong values even at
# threads=1 on the clean baseline (two constructions verified,
# including a padded region source). This is a baseline data-path
# defect outside the vid pass; the case is documented as xfail
# rather than silently skipped.
# ============================================================


def broadcast_axis1(BS, K, threads):
    @T.prim_func
    def main(G: T.Tensor((BS, 1), "float32"), O: T.Tensor((BS, K), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            src = T.alloc_shared((BS, 1), "float32")
            dst = T.alloc_shared((BS, K), "float32")
            T.copy(G, src)
            T.tile.broadcast(dst, src, axis=1)
            T.copy(dst, O)

    return main


@pytest.mark.xfail(
    reason="pre-existing axis=1 broadcast defect at threads=1 on the clean baseline (DMA block length below 32B alignment); out of scope for the vid broadcast fix"
)
@pytest.mark.parametrize("threads", [1, 2])
def test_vid_reduction_broadcast_axis1_known_baseline_defect(setup_random_seed, threads):
    BS, K = 64, 32
    func = tilelang.compile(broadcast_axis1(BS, K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
    g = torch.randn(BS, 1).npu()
    torch.npu.synchronize()
    out = func(g)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), g.cpu().expand(BS, K), rtol=1e-2, atol=1e-2)


# ============================================================
# 14) Explicit tmp workspace
#
# The vid pass halves a zero-offset tmp view, so a threads=1-sized
# arena is only half of what each vid needs, and a region-offset
# arena points past the halved allocation. Whole-buffer arenas
# must therefore be sized for both halves, and region arenas are
# rejected.
# ============================================================


def broadcast_explicit_tmp(BS, K, threads, tmp_bytes):
    @T.prim_func
    def main(G: T.Tensor((K,), "float32"), O: T.Tensor((BS, K), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            src = T.alloc_shared((K,), "float32")
            dst = T.alloc_shared((BS, K), "float32")
            tmp = T.alloc_ub((tmp_bytes,), "uint8")
            T.copy(G, src)
            T.tile.broadcast(dst, src, axis=0, tmp=tmp)
            T.copy(dst, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_reduction_broadcast_explicit_tmp_sized_for_vids(setup_random_seed, threads):
    BS, K = 64, 32
    # 32 bytes is the per-vid staging estimate; the arena must hold both
    # halves at threads=2.
    func = tilelang.compile(broadcast_explicit_tmp(BS, K, threads, 64), out_idx=[1], pass_configs=pass_configs, target="ascendc")
    g = torch.randn(K).npu()
    torch.npu.synchronize()
    out = func(g)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), g.cpu().unsqueeze(0).expand(BS, K), rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_reduction_broadcast_explicit_tmp_too_small_rejected(threads):
    BS, K = 64, 32
    if threads == 1:
        func = tilelang.compile(broadcast_explicit_tmp(BS, K, threads, 32), out_idx=[1], pass_configs=pass_configs, target="ascendc")
        g = torch.randn(K).npu()
        out = func(g)
        torch.npu.synchronize()
        torch.testing.assert_close(out.cpu(), g.cpu().unsqueeze(0).expand(BS, K), rtol=1e-2, atol=1e-2)
    else:
        with pytest.raises(tvm.error.TVMError, match="too small for threads=2"):
            tilelang.compile(broadcast_explicit_tmp(BS, K, threads, 32), out_idx=[1], pass_configs=pass_configs, target="ascendc")


def broadcast_explicit_tmp_region(BS, K, threads):
    @T.prim_func
    def main(G: T.Tensor((K,), "float32"), O: T.Tensor((BS, K), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            src = T.alloc_shared((K,), "float32")
            dst = T.alloc_shared((BS, K), "float32")
            arena = T.alloc_ub((64,), "uint8")
            T.copy(G, src)
            T.tile.broadcast(dst, src, axis=0, tmp=arena[32:64])
            T.copy(dst, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_reduction_broadcast_explicit_tmp_region_rejected(threads):
    BS, K = 64, 32
    if threads == 1:
        func = tilelang.compile(broadcast_explicit_tmp_region(BS, K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
        g = torch.randn(K).npu()
        out = func(g)
        torch.npu.synchronize()
        torch.testing.assert_close(out.cpu(), g.cpu().unsqueeze(0).expand(BS, K), rtol=1e-2, atol=1e-2)
    else:
        with pytest.raises(tvm.error.TVMError, match="BufferRegion with byte offset"):
            tilelang.compile(broadcast_explicit_tmp_region(BS, K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")


# ============================================================
# 15) Broadcast source produced by a tile op (full-width producer chain)
#
# A replicated broadcast source must be produced at full width on
# both vids: the pass propagates the replicate semantics to the UB
# inputs of every tile op that writes a replicated buffer, so the
# chain X/Y -> add -> broadcast runs identically on both vids.
# ============================================================


def broadcast_src_from_tile_add(BS, K, threads):
    @T.prim_func
    def main(X: T.Tensor((K,), "float32"), Y: T.Tensor((K,), "float32"), O: T.Tensor((BS, K), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            x_ub = T.alloc_shared((K,), "float32")
            y_ub = T.alloc_shared((K,), "float32")
            src_ub = T.alloc_shared((K,), "float32")
            dst_ub = T.alloc_shared((BS, K), "float32")
            T.copy(X, x_ub)
            T.copy(Y, y_ub)
            T.tile.add(src_ub, x_ub, y_ub)
            T.tile.broadcast(dst_ub, src_ub, axis=0)
            T.copy(dst_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_reduction_broadcast_src_from_tile_add(threads):
    BS, K = 64, 32
    func = tilelang.compile(broadcast_src_from_tile_add(BS, K, threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")
    x = torch.full((K,), 1.0).npu()
    y = torch.full((K,), 2.0).npu()
    out = func(x, y)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), torch.full((BS, K), 3.0), rtol=0, atol=0)


def broadcast_chain_conflict(BS, K, threads):
    # x_ub feeds both the replicated producer and a halved consumer: the
    # two vid semantics conflict and must be rejected at compile time.
    @T.prim_func
    def main(X: T.Tensor((K,), "float32"), Y: T.Tensor((K,), "float32"), O: T.Tensor((BS, K), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            x_ub = T.alloc_shared((K,), "float32")
            y_ub = T.alloc_shared((K,), "float32")
            src_ub = T.alloc_shared((K,), "float32")
            half_ub = T.alloc_shared((K,), "float32")
            dst_ub = T.alloc_shared((BS, K), "float32")
            T.copy(X, x_ub)
            T.copy(Y, y_ub)
            T.tile.add(src_ub, x_ub, y_ub)
            T.tile.add(half_ub, x_ub, y_ub)
            T.tile.broadcast(dst_ub, src_ub, axis=0)
            T.copy(dst_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_reduction_broadcast_chain_conflict_rejected(threads):
    BS, K = 64, 32
    if threads == 1:
        func = tilelang.compile(broadcast_chain_conflict(BS, K, threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")
        x = torch.full((K,), 1.0).npu()
        y = torch.full((K,), 2.0).npu()
        out = func(x, y)
        torch.npu.synchronize()
        torch.testing.assert_close(out.cpu(), torch.full((BS, K), 3.0), rtol=0, atol=0)
    else:
        with pytest.raises(tvm.error.TVMError, match="vid semantics conflict"):
            tilelang.compile(broadcast_chain_conflict(BS, K, threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")


def broadcast_src_from_reduce(BS, K, threads):
    # A dim=0 reduce output feeding a broadcast cannot be combined with the
    # replicate semantics and must be rejected.
    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), O: T.Tensor((BS, K), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            src_ub = T.alloc_shared((K,), "float32")
            dst_ub = T.alloc_shared((BS, K), "float32")
            T.copy(A, a_ub)
            T.reduce_sum(a_ub, src_ub, dim=0, clear=True)
            T.tile.broadcast(dst_ub, src_ub, axis=0)
            T.copy(dst_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_reduction_broadcast_src_from_reduce_rejected(threads):
    BS, K = 64, 32
    if threads == 1:
        func = tilelang.compile(broadcast_src_from_reduce(BS, K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
        a = torch.ones(BS, K).npu()
        out = func(a)
        torch.npu.synchronize()
        torch.testing.assert_close(out.cpu(), torch.full((BS, K), float(BS)), rtol=0, atol=0)
    else:
        with pytest.raises(tvm.error.TVMError, match="output of a reduce"):
            tilelang.compile(broadcast_src_from_reduce(BS, K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")


# ============================================================
# 16) First dimension of length one (edge shapes)
#
# A UB buffer whose first dimension is provably 1 has no
# parallelizable rows: halving it would shrink the folded view
# below the buffer and give the GM accesses a vid * 1 offset that
# reads/writes past a [1, N] tensor. Such buffers are replicated,
# so [1, K] -> [1, K] and [1] -> [1] stay exact at threads=2.
# ============================================================


def broadcast_first_dim_one_2d(K, threads):
    @T.prim_func
    def main(G: T.Tensor((1, K), "float32"), O: T.Tensor((1, K), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            src = T.alloc_shared((1, K), "float32")
            dst = T.alloc_shared((1, K), "float32")
            T.copy(G, src)
            T.tile.broadcast(dst, src, axis=0)
            T.copy(dst, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_reduction_broadcast_first_dim_one_2d(setup_random_seed, threads):
    K = 32
    func = tilelang.compile(broadcast_first_dim_one_2d(K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
    g = torch.randn(1, K).npu()
    out = func(g)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), g.cpu(), rtol=1e-2, atol=1e-2)


def broadcast_first_dim_one_1d(threads):
    @T.prim_func
    def main(G: T.Tensor((1,), "float32"), O: T.Tensor((1,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            src = T.alloc_shared((1,), "float32")
            dst = T.alloc_shared((1,), "float32")
            T.copy(G, src)
            T.tile.broadcast(dst, src, axis=0)
            T.copy(dst, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_reduction_broadcast_first_dim_one_1d(setup_random_seed, threads):
    func = tilelang.compile(broadcast_first_dim_one_1d(threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
    g = torch.randn(1).npu()
    out = func(g)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), g.cpu(), rtol=1e-2, atol=1e-2)


# ============================================================
# 15) Replicated broadcast source also consumed by a UB -> UB copy
#
# A broadcast-replicated source that is additionally copied into
# another UB buffer must replicate that destination too: the pass
# otherwise halves the destination allocation and its copy region
# while the source region stays full-width, and every vid copies
# the same front half into its own half of the destination
# (measured before the fix: a [K] source produced the front half
# duplicated into both halves of the GM output). With the
# destination replicated, the copy runs full-width on both vids
# and the GM write-back is an idempotent same-value store.
# ============================================================


def broadcast_src_also_copied(BS, K, threads):
    @T.prim_func
    def main(X: T.Tensor((K,), "float32"), O1: T.Tensor((BS, K), "float32"), O2: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            x_ub = T.alloc_shared((K,), "float32")
            other_ub = T.alloc_shared((K,), "float32")
            dst_ub = T.alloc_shared((BS, K), "float32")
            T.copy(X, x_ub)
            T.copy(x_ub, other_ub)
            T.tile.broadcast(dst_ub, x_ub, axis=0)
            T.copy(dst_ub, O1)
            T.copy(other_ub, O2)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_reduction_broadcast_src_also_copied(threads):
    BS, K = 64, 32
    func = tilelang.compile(broadcast_src_also_copied(BS, K, threads), out_idx=[1, 2], pass_configs=pass_configs, target="ascendc")
    x = torch.arange(K, dtype=torch.float32).npu()
    o1, o2 = func(x)
    torch.npu.synchronize()
    ref = torch.arange(K, dtype=torch.float32)
    torch.testing.assert_close(o2.cpu(), ref, rtol=0, atol=0)
    torch.testing.assert_close(o1.cpu(), ref.unsqueeze(0).expand(BS, K), rtol=1e-2, atol=1e-2)


# ============================================================
# 16) Same-shape broadcast into a first-dimension-one destination
#
# A [1] -> [1] same-shape broadcast consuming a replicated source
# is conflict-free: the destination never halves (first dimension
# one), so both vids copy the identical scalar. Previously the
# same-shape check rejected this even though nothing halves.
# ============================================================


def broadcast_1d_one_same_shape(threads):
    @T.prim_func
    def main(G: T.Tensor((1,), "float32"), O1: T.Tensor((1,), "float32"), O2: T.Tensor((1,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            src1 = T.alloc_shared((1,), "float32")
            mid_ub = T.alloc_shared((1,), "float32")
            dst2 = T.alloc_shared((1,), "float32")
            T.copy(G, src1)
            T.tile.broadcast(mid_ub, src1, axis=0)
            T.tile.broadcast(dst2, mid_ub, axis=0)
            T.copy(mid_ub, O1)
            T.copy(dst2, O2)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_reduction_broadcast_1d_one_same_shape(setup_random_seed, threads):
    func = tilelang.compile(broadcast_1d_one_same_shape(threads), out_idx=[1, 2], pass_configs=pass_configs, target="ascendc")
    g = torch.randn(1).npu()
    o1, o2 = func(g)
    torch.npu.synchronize()
    torch.testing.assert_close(o1.cpu(), g.cpu(), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(o2.cpu(), g.cpu(), rtol=1e-2, atol=1e-2)


# ============================================================
# 17) axis=1 broadcast consuming a replicated source is rejected
#
# A true axis=1 broadcast ([M, 1] -> [M, N]) reads its own row
# segment from the source when the destination halves, but a
# replicated source is full-width and its trailing row extent
# never halves, so every vid reads the same front rows and the
# output rows are misplaced (measured with an arange source:
# 512/1024 elements wrong). Refuse with a precise diagnostic.
# The threads=1 baseline shows the pattern is otherwise valid.
# ============================================================


def broadcast_axis1_replicated_src(K, threads):
    @T.prim_func
    def main(X: T.Tensor((K,), "float32"), O1: T.Tensor((K, K), "float32"), O2: T.Tensor((K, K), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            mid_ub = T.alloc_shared((K,), "float32")
            dst1 = T.alloc_shared((K, K), "float32")
            dst2 = T.alloc_shared((K, K), "float32")
            T.copy(X, mid_ub)
            T.tile.broadcast(dst1, mid_ub, axis=0)
            T.tile.broadcast(dst2, mid_ub, axis=1)
            T.copy(dst1, O1)
            T.copy(dst2, O2)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_reduction_broadcast_axis1_replicated_src_rejected(threads):
    K = 32
    if threads == 1:
        func = tilelang.compile(broadcast_axis1_replicated_src(K, threads), out_idx=[1, 2], pass_configs=pass_configs, target="ascendc")
        x = torch.arange(K, dtype=torch.float32).npu()
        o1, o2 = func(x)
        torch.npu.synchronize()
        ref = torch.arange(K, dtype=torch.float32)
        torch.testing.assert_close(o1.cpu(), ref.unsqueeze(0).expand(K, K), rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(o2.cpu(), ref.unsqueeze(1).expand(K, K), rtol=1e-2, atol=1e-2)
    else:
        with pytest.raises(tvm.error.TVMError, match="axis=1 broadcast"):
            tilelang.compile(broadcast_axis1_replicated_src(K, threads), out_idx=[1, 2], pass_configs=pass_configs, target="ascendc")


# ============================================================
# 18) Partial-region UB -> UB copy of a replicated source
#
# Copying a slice of a replicated broadcast source into the same
# slice of another buffer is safe: both buffers stay full-width,
# the region is untouched (both sides skip the fold path), every
# vid copies the identical slice, and the GM write-back of the
# skip-set destination is the idempotent full-width store.
# Covers equal-offset and different-offset region pairs.
# ============================================================


def broadcast_src_partial_region_copy(BS, K, threads, same_offset):
    lo, hi = (8, 24) if same_offset else (0, 16)
    dlo = lo if same_offset else 16

    @T.prim_func
    def main(X: T.Tensor((K,), "float32"), O1: T.Tensor((BS, K), "float32"), O2: T.Tensor((16,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            x_ub = T.alloc_shared((K,), "float32")
            other_ub = T.alloc_shared((K,), "float32")
            dst_ub = T.alloc_shared((BS, K), "float32")
            T.copy(X, x_ub)
            T.copy(x_ub[lo:hi], other_ub[dlo : dlo + 16])
            T.tile.broadcast(dst_ub, x_ub, axis=0)
            T.copy(dst_ub, O1)
            T.copy(other_ub[dlo : dlo + 16], O2)

    return main


@pytest.mark.parametrize("same_offset", [True, False])
@pytest.mark.parametrize("threads", [1, 2])
def test_vid_reduction_broadcast_src_partial_region_copy(setup_random_seed, threads, same_offset):
    BS, K = 64, 32
    func = tilelang.compile(
        broadcast_src_partial_region_copy(BS, K, threads, same_offset), out_idx=[1, 2], pass_configs=pass_configs, target="ascendc"
    )
    x = torch.arange(K, dtype=torch.float32).npu()
    o1, o2 = func(x)
    torch.npu.synchronize()
    lo = 8 if same_offset else 0
    ref2 = torch.arange(lo, lo + 16, dtype=torch.float32)
    torch.testing.assert_close(o1.cpu(), torch.arange(K, dtype=torch.float32).unsqueeze(0).expand(BS, K), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(o2.cpu(), ref2, rtol=1e-2, atol=1e-2)


# ============================================================
# 19) Replicate-order independence: copy/broadcast statement order
#
# A buffer that obtains its REPLICATE membership through the
# consumer-direction copy propagation must compile identically
# regardless of whether the copy statement precedes or follows the
# broadcast that consumes it. The consistency diagnostics run only
# after the propagation converges (check_only phase): previously
# the check ran during propagation, so the broadcast-first order
# saw the destination before the copy replicated it and rejected
# a kernel that the copy-first order accepted (measured:
# bcast-first REJECTED, copy-first PASS, both threads=1 exact).
# ============================================================


def broadcast_order_chain(K, threads, copy_first):
    @T.prim_func
    def main(G: T.Tensor((1,), "float32"), O1: T.Tensor((K,), "float32"), O2: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            s1 = T.alloc_shared((1,), "float32")
            V = T.alloc_shared((K,), "float32")
            B = T.alloc_shared((K,), "float32")
            T.copy(G, s1)
            T.tile.broadcast(V, s1, axis=0)
            if copy_first:
                T.copy(V, B)
                T.tile.broadcast(B, V, axis=0)
            else:
                T.tile.broadcast(B, V, axis=0)
                T.copy(V, B)
            T.copy(V, O1)
            T.copy(B, O2)

    return main


@pytest.mark.parametrize("copy_first", [True, False])
@pytest.mark.parametrize("threads", [1, 2])
def test_vid_reduction_broadcast_order_independent(setup_random_seed, threads, copy_first):
    K = 32
    func = tilelang.compile(broadcast_order_chain(K, threads, copy_first), out_idx=[1, 2], pass_configs=pass_configs, target="ascendc")
    g = torch.full((1,), 5.0).npu()
    o1, o2 = func(g)
    torch.npu.synchronize()
    torch.testing.assert_close(o1.cpu(), torch.full((K,), 5.0), rtol=0, atol=0)
    torch.testing.assert_close(o2.cpu(), torch.full((K,), 5.0), rtol=0, atol=0)


# ============================================================
# 20) Deep forward-order producer chain converges
#
# A forward-order chain (producer statements first, broadcast
# last) backs off one propagation level per round, so a fixed
# round cap rejects legal chains (measured: 66 levels hit the
# former 64-round cap). The propagation loop is now
# changed-driven with a monotone bounded skip set, which
# guarantees termination without a cap. The chain's numeric
# correctness is a pre-existing baseline matter (consecutive
# add chains fail at threads=1 too); this test pins the compile
# behavior: threads=2 must build with the whole chain replicated.
# ============================================================


def deep_forward_chain(K, threads, depth=66):
    # T.prim_func resolves its source through inspect, so the chain is
    # generated into a temporary module file and imported.
    import importlib.util
    import tempfile
    import os

    body = "\n".join(f"            t{i} = T.alloc_shared((K,), 'float32')" for i in range(depth + 1))
    adds = "\n".join(f"            T.tile.add(t{i}, t{i - 1}, const_ub)" for i in range(1, depth + 1))
    src = (
        "import tilelang\n"
        "import tilelang.language as T\n"
        f"BS, K = 64, {K}\n"
        "pass_configs = {\n"
        "    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE: True,\n"
        "    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_SYNC: True,\n"
        "    tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: True,\n"
        "    tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: True,\n"
        "}\n"
        "@tilelang.jit(out_idx=[1], pass_configs=pass_configs)\n"
        "def chain(threads):\n"
        "    @T.prim_func\n"
        '    def main(X: T.Tensor((K,), "float32"), C: T.Tensor((K,), "float32"), O: T.Tensor((BS, K), "float32")):\n'
        "        with T.Kernel(1, threads=threads, is_npu=True):\n"
        "            t0 = T.alloc_shared((K,), 'float32')\n"
        f"{body}\n"
        "            const_ub = T.alloc_shared((K,), 'float32')\n"
        "            dst = T.alloc_shared((BS, K), 'float32')\n"
        "            T.copy(X, t0)\n"
        "            T.copy(C, const_ub)\n"
        f"{adds}\n"
        f"            T.tile.broadcast(dst, t{depth}, axis=0)\n"
        "            T.copy(dst, O)\n"
        "    return main\n"
    )
    fd, path = tempfile.mkstemp(suffix=".py", prefix="deep_chain_")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(src)
    spec = importlib.util.spec_from_file_location("deep_chain_mod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    # The module file must outlive the returned JITKernel: T.prim_func
    # resolves its source lazily through inspect, and deleting the file
    # now makes kernel-cache serialization fail with
    # "JITKernel object has no attribute 'script'". The temp directory
    # is cleaned by the environment; the per-run prefix avoids clashes.
    return mod.chain(threads)


@pytest.mark.parametrize("threads", [2])
def test_vid_reduction_deep_forward_chain_compiles(threads):
    import importlib.util
    import os
    import tempfile

    import tvm

    K = 32
    depth = 66
    # The chain is generated into a temp module file (T.prim_func resolves
    # its source through inspect, so exec-generated code cannot work) and
    # run through the vid pass pipeline directly instead of
    # tilelang.compile: the JIT cache serializes kernel sources and cannot
    # resolve generated modules, while the pipeline exercises exactly what
    # this test pins - the propagation must converge and replicate the
    # whole chain.
    body = "\n".join(f"        t{i} = T.alloc_shared((K,), 'float32')" for i in range(depth + 1))
    adds = "\n".join(f"        T.tile.add(t{i}, t{i - 1}, const_ub)" for i in range(1, depth + 1))
    src = (
        "import tilelang\n"
        "import tilelang.language as T\n"
        f"BS, K = 64, {K}\n"
        "@T.prim_func\n"
        'def chain_main(X: T.Tensor((K,), "float32"), C: T.Tensor((K,), "float32"), O: T.Tensor((BS, K), "float32")):\n'
        f"    with T.Kernel(1, threads={threads}, is_npu=True):\n"
        "        t0 = T.alloc_shared((K,), 'float32')\n"
        f"{body}\n"
        "        const_ub = T.alloc_shared((K,), 'float32')\n"
        "        dst = T.alloc_shared((BS, K), 'float32')\n"
        "        T.copy(X, t0)\n"
        "        T.copy(C, const_ub)\n"
        f"{adds}\n"
        f"        T.tile.broadcast(dst, t{depth}, axis=0)\n"
        "        T.copy(dst, O)\n"
    )
    fd, path = tempfile.mkstemp(suffix=".py", prefix="deep_chain_")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(src)
    spec = importlib.util.spec_from_file_location("deep_chain_mod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    func = mod.chain_main

    m = tvm.IRModule.from_expr(func)
    target = tvm.target.Target({"kind": "llvm", "model": "ascendc"})
    m = tilelang.transform.AscendInferBufferScope()(m)
    m = tilelang.transform.InjectTmpBuffer(target, plan_vid_reduction=True)(m)
    after = tilelang.transform.AscendVidReduction()(m)
    text = str(after["chain_main"])
    # The whole producer chain plus the const buffer must be replicated:
    # no round-cap rejection, no partially propagated chain.
    for i in range(depth + 1):
        assert f'"t{i}"' in text, f"t{i} not replicated"
    assert '"const_ub"' in text, "const_ub not replicated"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
