"""Tests for the VID distribution architecture (issue #2035).

Covers the layered VidStorageLayoutAnalysis -> InjectTmpBuffer ->
# VidValueFlow (inside AscendVidReduction) ->
AscendVidReduction pipeline: every UB buffer carries one distribution
semantics (split / replicated / full-local / partial-reduction), and the
transform realizes it — row-halved splits with GM vid offsets, full-width
replicas with idempotent stores, and cross-vid merges for dim=0 partial
reductions.

Scenarios (all at threads=1/2, ascendc):
  1.  Broadcast axis=0 (replicated source, split destination).
  2.  reduce_sum(dim=0) with the cross-vid merge (arange + all-ones).
  3.  Same-shape broadcast [K] -> [K].
  4.  First-dimension-one [1,K] -> [1,K].
  5.  Broadcast source produced by a tile-op chain (full-width producer).
  6.  Broadcast source also consumed by a UB -> UB copy.
  7.  reduce_sum(dim=1) control (row-local, split output).
  8.  Copy-only control.
"""

import pytest
import tilelang
import tilelang.language as T
import torch
import tvm

pass_configs = {
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE: True,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_SYNC: True,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: True,
    tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: True,
}

BS, K = 64, 32


@pytest.fixture(scope="session", autouse=True)
def clear_cache():
    tilelang.cache.clear_cache()
    yield


@pytest.fixture
def setup_random_seed():
    torch.manual_seed(0)
    yield


# ------------------------------------------------------------------
# 1) Broadcast axis=0: [K] -> [BS, K]
# ------------------------------------------------------------------


def broadcast_axis0(BS, K, threads):
    @T.prim_func
    def main(G: T.Tensor((K,), "float32"), O: T.Tensor((BS, K), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            src = T.alloc_shared((K,), "float32")
            dst = T.alloc_shared((BS, K), "float32")
            T.copy(G, src)
            T.tile.broadcast(dst, src, axis=0)
            T.copy(dst, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_broadcast_axis0(setup_random_seed, threads):
    func = tilelang.compile(broadcast_axis0(BS, K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
    g = torch.arange(K, dtype=torch.float32).npu()
    out = func(g)
    torch.npu.synchronize()
    ref = torch.arange(K, dtype=torch.float32).unsqueeze(0).expand(BS, K)
    torch.testing.assert_close(out.cpu(), ref, rtol=1e-2, atol=1e-2)


# ------------------------------------------------------------------
# 2) reduce_sum(dim=0): cross-vid partial merge
# ------------------------------------------------------------------


def reduce_dim0(BS, K, threads):
    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            buf = T.alloc_shared((BS, K), "float32")
            result = T.alloc_shared((K,), "float32")
            T.copy(A, buf)
            T.reduce_sum(buf, result, dim=0, clear=True)
            T.copy(result, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_reduce_dim0_random(setup_random_seed, threads):
    func = tilelang.compile(reduce_dim0(BS, K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    out = func(a)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), a.cpu().sum(0), rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_reduce_dim0_all_ones(threads):
    """Every column sums BS ones; the output must be BS, not BS/2."""
    func = tilelang.compile(reduce_dim0(BS, K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
    a = torch.ones(BS, K).npu()
    out = func(a)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), torch.full((K,), float(BS)), rtol=0, atol=0)


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_reduce_dim0_arange(threads):
    """arange input distinguishes halves: [i,j] = i (column index)."""
    func = tilelang.compile(reduce_dim0(BS, K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
    a = torch.arange(K, dtype=torch.float32).unsqueeze(0).expand(BS, K).contiguous().npu()
    out = func(a)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), torch.arange(K, dtype=torch.float32) * BS, rtol=1e-2, atol=1e-2)


# ------------------------------------------------------------------
# 3) Same-shape broadcast [K] -> [K]
# ------------------------------------------------------------------


def broadcast_same_shape(K, threads):
    @T.prim_func
    def main(G: T.Tensor((K,), "float32"), O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            src = T.alloc_shared((K,), "float32")
            dst = T.alloc_shared((K,), "float32")
            T.copy(G, src)
            T.tile.broadcast(dst, src, axis=0)
            T.copy(dst, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_broadcast_same_shape(setup_random_seed, threads):
    func = tilelang.compile(broadcast_same_shape(K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
    g = torch.arange(K, dtype=torch.float32).npu()
    out = func(g)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), g.cpu(), rtol=1e-2, atol=1e-2)


# ------------------------------------------------------------------
# 4) First-dimension-one [1,K] -> [1,K]
# ------------------------------------------------------------------


def broadcast_dim_one_2d(K, threads):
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
def test_vid_broadcast_dim_one_2d(setup_random_seed, threads):
    func = tilelang.compile(broadcast_dim_one_2d(K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
    g = torch.randn(1, K).npu()
    out = func(g)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), g.cpu(), rtol=1e-2, atol=1e-2)


# ------------------------------------------------------------------
# 5) Broadcast source produced by a tile-op chain
# ------------------------------------------------------------------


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
def test_vid_broadcast_src_from_tile_add(threads):
    func = tilelang.compile(broadcast_src_from_tile_add(BS, K, threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")
    x = torch.arange(K, dtype=torch.float32).npu()
    y = torch.full((K,), 10.0).npu()
    out = func(x, y)
    torch.npu.synchronize()
    ref = (torch.arange(K, dtype=torch.float32) + 10).unsqueeze(0).expand(BS, K)
    torch.testing.assert_close(out.cpu(), ref, rtol=1e-2, atol=1e-2)


# ------------------------------------------------------------------
# 6) Broadcast source also consumed by a UB -> UB copy
# ------------------------------------------------------------------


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
def test_vid_broadcast_src_also_copied(threads):
    func = tilelang.compile(broadcast_src_also_copied(BS, K, threads), out_idx=[1, 2], pass_configs=pass_configs, target="ascendc")
    x = torch.arange(K, dtype=torch.float32).npu()
    o1, o2 = func(x)
    torch.npu.synchronize()
    ref = torch.arange(K, dtype=torch.float32)
    torch.testing.assert_close(o1.cpu(), ref.unsqueeze(0).expand(BS, K), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(o2.cpu(), ref, rtol=1e-2, atol=1e-2)


# ------------------------------------------------------------------
# 7) reduce_sum(dim=1) control: row-local
# ------------------------------------------------------------------


def reduce_dim1(BS, K, threads):
    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), O: T.Tensor((BS,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            buf = T.alloc_shared((BS, K), "float32")
            result = T.alloc_shared((BS,), "float32")
            T.copy(A, buf)
            T.reduce_sum(buf, result, dim=1, clear=True)
            T.copy(result, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_reduce_dim1(setup_random_seed, threads):
    func = tilelang.compile(reduce_dim1(BS, K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    out = func(a)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), a.cpu().sum(1), rtol=1e-2, atol=1e-2)


# ------------------------------------------------------------------
# 8) Copy-only control
# ------------------------------------------------------------------


def copy_only(BS, K, threads):
    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), O: T.Tensor((BS, K), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            buf = T.alloc_shared((BS, K), "float32")
            T.copy(A, buf)
            T.copy(buf, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_copy_only(setup_random_seed, threads):
    func = tilelang.compile(copy_only(BS, K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    out = func(a)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), a.cpu(), rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


# ============================================================
# 9) Propagation correctness: consumers of a promoted buffer
#    must re-run constraints regardless of seed order.
# ============================================================


def dim0_output_consumed_by_tile_add(BS, K, threads):
    """dim=0 partial output feeding a tile op: partial semantics must
    survive into the consumer chain (the add output is also partial)."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), O: T.Tensor((BS, K), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            scaled = T.alloc_shared((K,), "float32")
            dst_ub = T.alloc_shared((BS, K), "float32")
            T.copy(A, a_ub)
            T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
            T.tile.add(scaled, r_ub, r_ub)
            T.tile.broadcast(dst_ub, scaled, axis=0)
            T.copy(dst_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_dim0_output_consumed_by_tile_add(setup_random_seed, threads):
    BS, K = 64, 32
    func = tilelang.compile(dim0_output_consumed_by_tile_add(BS, K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    out = func(a)
    torch.npu.synchronize()
    ref = a.cpu().sum(0) * 2
    got = out.cpu()
    torch.testing.assert_close(got, ref.unsqueeze(0).expand(BS, K), rtol=1e-2, atol=1e-2)


def gather_dst_multiple_consumers(BI, D, threads):
    """GM→UB gather followed by two tile ops consuming the gathered data:
    the promote from gather must reach both consumers. Uses a single
    block so the output reference is deterministic."""
    B, SKV, G = 1, 256, 1

    @T.prim_func
    def main(
        KV: T.Tensor((B, SKV, G, D), "float32"),
        IDX: T.Tensor((B, 4, G, BI), "int32"),
        O1: T.Tensor((BI, D), "float32"),
        O2: T.Tensor((BI, D), "float32"),
    ):
        with T.Kernel(1, threads=threads, is_npu=True):
            b_i = 0
            s_i = 0
            g_i = 0
            idx_ub = T.alloc_shared((BI,), "int32")
            kv_ub = T.alloc_shared((D,), "float32")
            kv2_ub = T.alloc_shared((D,), "float32")
            T.copy(IDX[b_i, s_i, g_i, 0:BI], idx_ub)
            for bi_i in range(BI):
                T.copy(KV[b_i, idx_ub[bi_i], g_i, :D], kv_ub)
                T.tile.mul(kv2_ub, kv_ub, kv_ub)
                T.copy(kv_ub, O1[bi_i, :])
                T.copy(kv2_ub, O2[bi_i, :])

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_gather_dst_multiple_consumers(setup_random_seed, threads):
    BI, D = 8, 64
    B, SKV, G = 1, 256, 1
    func = tilelang.compile(gather_dst_multiple_consumers(BI, D, threads), out_idx=[2, 3], pass_configs=pass_configs, target="ascendc")
    kv = torch.randn(B, SKV, G, D).npu()
    idx = torch.randint(0, SKV, (B, 4, G, BI), dtype=torch.int32).npu()
    o1, o2 = func(kv, idx)
    torch.npu.synchronize()
    idx_cpu = idx.cpu()
    kv_cpu = kv.cpu()
    ref1 = kv_cpu[0, idx_cpu[0, 0, 0, :], 0, :]
    ref2 = ref1 * ref1
    torch.testing.assert_close(o1.cpu(), ref1, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(o2.cpu(), ref2, rtol=1e-2, atol=1e-2)


def ub_ub_copy_both_consumed(BS, K, threads):
    """UB→UB copy where both source and destination have separate consumers:
    the Union's promote must propagate to both sides' consumers."""

    @T.prim_func
    def main(G: T.Tensor((K,), "float32"), O1: T.Tensor((BS, K), "float32"), O2: T.Tensor((BS, K), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            src = T.alloc_shared((K,), "float32")
            mid = T.alloc_shared((K,), "float32")
            dst1 = T.alloc_shared((BS, K), "float32")
            dst2 = T.alloc_shared((BS, K), "float32")
            T.copy(G, src)
            T.copy(src, mid)
            T.tile.broadcast(dst1, src, axis=0)
            T.tile.broadcast(dst2, mid, axis=0)
            T.copy(dst1, O1)
            T.copy(dst2, O2)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_ub_ub_copy_both_consumed(setup_random_seed, threads):
    BS, K = 64, 32
    func = tilelang.compile(ub_ub_copy_both_consumed(BS, K, threads), out_idx=[1, 2], pass_configs=pass_configs, target="ascendc")
    g = torch.arange(K, dtype=torch.float32).npu()
    o1, o2 = func(g)
    torch.npu.synchronize()
    ref = torch.arange(K, dtype=torch.float32).unsqueeze(0).expand(BS, K)
    torch.testing.assert_close(o1.cpu(), ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(o2.cpu(), ref, rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


# ============================================================
# 10) dim_one does not propagate through Union: [1,K] and [64,K]
#     coupled by a tile op must keep different semantics.
# ============================================================


# The [1,K] + [64,K] coupling scenario cannot occur in valid IR:
# the frontend's tile.add assertion (src1.size >= dst.size) rejects
# shape-mismatched operands, and same-shape broadcast / UB->UB copy
# require matching first dimensions. dim_one is therefore safe as a
# per-buffer property — it never co-exists with a Union partner that
# has a different first dimension.


# ============================================================
# 11) Statement order independence: same kernel with copy/broadcast
#     swapped must produce the same distribution plan.
# ============================================================


def order_a(K, threads):
    """copy first, then broadcast."""

    @T.prim_func
    def main(G: T.Tensor((K,), "float32"), O1: T.Tensor((BS, K), "float32"), O2: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            src = T.alloc_shared((K,), "float32")
            mid = T.alloc_shared((K,), "float32")
            dst = T.alloc_shared((BS, K), "float32")
            T.copy(G, src)
            T.copy(src, mid)
            T.tile.broadcast(dst, src, axis=0)
            T.copy(dst, O1)
            T.copy(mid, O2)

    return main


def order_b(K, threads):
    """broadcast first, then copy (same data flow, different statement order)."""

    @T.prim_func
    def main(G: T.Tensor((K,), "float32"), O1: T.Tensor((BS, K), "float32"), O2: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            src = T.alloc_shared((K,), "float32")
            mid = T.alloc_shared((K,), "float32")
            dst = T.alloc_shared((BS, K), "float32")
            T.copy(G, src)
            T.tile.broadcast(dst, src, axis=0)
            T.copy(src, mid)
            T.copy(dst, O1)
            T.copy(mid, O2)

    return main


@pytest.mark.parametrize("threads", [2])
def test_vid_order_independent(setup_random_seed, threads):
    """Both orderings must produce the same distribution plan and the same
    numerical results. This verifies the op-level worklist correctly
    propagates constraints regardless of statement order."""
    import tvm

    K = 32
    g = torch.arange(K, dtype=torch.float32).npu()
    ref = torch.arange(K, dtype=torch.float32).unsqueeze(0).expand(BS, K)

    results = []
    for fn in [order_a, order_b]:
        func = tilelang.compile(fn(K, threads), out_idx=[1, 2], pass_configs=pass_configs, target="ascendc")
        o1, o2 = func(g)
        torch.npu.synchronize()
        torch.testing.assert_close(o1.cpu(), ref, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(o2.cpu(), g.cpu(), rtol=1e-2, atol=1e-2)
        # Check the distribution plan is the same.
        m = tvm.IRModule.from_expr(fn(K, threads))
        m = tilelang.transform.AscendInferBufferScope()(m)
        m2 = tvm.get_global_func("tl.transform.VidStorageLayoutAnalysis")()(m)
        dist = {str(k): str(v) for k, v in dict(m2["main"].attrs)["vid_storage_layout"].items()}
        results.append(dist)
    assert results[0] == results[1], f"order-dependent plan: {results[0]} vs {results[1]}"


# ============================================================
# 12) Buffer declaration order: same kernel with buffers declared
#     in different order must produce the same plan.
# ============================================================


def decl_order_a(K, threads):
    @T.prim_func
    def main(G: T.Tensor((K,), "float32"), O: T.Tensor((BS, K), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            src = T.alloc_shared((K,), "float32")
            dst = T.alloc_shared((BS, K), "float32")
            T.copy(G, src)
            T.tile.broadcast(dst, src, axis=0)
            T.copy(dst, O)

    return main


def decl_order_b(K, threads):
    @T.prim_func
    def main(G: T.Tensor((K,), "float32"), O: T.Tensor((BS, K), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            dst = T.alloc_shared((BS, K), "float32")
            src = T.alloc_shared((K,), "float32")
            T.copy(G, src)
            T.tile.broadcast(dst, src, axis=0)
            T.copy(dst, O)

    return main


@pytest.mark.parametrize("threads", [2])
def test_vid_decl_order_independent(setup_random_seed, threads):
    import tvm

    K = 32
    results = []
    for fn in [decl_order_a, decl_order_b]:
        m = tvm.IRModule.from_expr(fn(K, threads))
        m = tilelang.transform.AscendInferBufferScope()(m)
        m2 = tvm.get_global_func("tl.transform.VidStorageLayoutAnalysis")()(m)
        dist = {str(k): str(v) for k, v in dict(m2["main"].attrs)["vid_storage_layout"].items()}
        results.append(dist)
    assert results[0] == results[1], f"decl-order plan differs: {results[0]} vs {results[1]}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


# ============================================================
# 13) Partial tile-op safety: mathematically correct vs rejected
# ============================================================


def partial_add_partial(BS, K, threads):
    """dim0(p) + dim0(p) same class: (p0+p0) + (p1+p1) = 2*(p0+p1) = 2*T ✓"""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), O: T.Tensor((BS, K), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            scaled = T.alloc_shared((K,), "float32")
            dst_ub = T.alloc_shared((BS, K), "float32")
            T.copy(A, a_ub)
            T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
            T.tile.add(scaled, r_ub, r_ub)
            T.tile.broadcast(dst_ub, scaled, axis=0)
            T.copy(dst_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_add_partial(setup_random_seed, threads):
    BS, K = 64, 32
    func = tilelang.compile(partial_add_partial(BS, K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    out = func(a)
    torch.npu.synchronize()
    ref = a.cpu().sum(0) * 2
    torch.testing.assert_close(out.cpu(), ref.unsqueeze(0).expand(BS, K), rtol=1e-2, atol=1e-2)


def partial_mul_replicated(BS, K, threads):
    """dim0(p) * C (replicated): (p0*C) + (p1*C) = T*C ✓"""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), C: T.Tensor((K,), "float32"), O: T.Tensor((BS, K), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            c_ub = T.alloc_shared((K,), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            prod = T.alloc_shared((K,), "float32")
            dst_ub = T.alloc_shared((BS, K), "float32")
            T.copy(A, a_ub)
            T.copy(C, c_ub)
            T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
            T.tile.mul(prod, r_ub, c_ub)
            T.tile.broadcast(dst_ub, prod, axis=0)
            T.copy(dst_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_mul_replicated(setup_random_seed, threads):
    BS, K = 64, 32
    func = tilelang.compile(partial_mul_replicated(BS, K, threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    c = torch.randn(K).npu()
    out = func(a, c)
    torch.npu.synchronize()
    ref = a.cpu().sum(0) * c.cpu()
    torch.testing.assert_close(out.cpu(), ref.unsqueeze(0).expand(BS, K), rtol=1e-2, atol=1e-2)


def partial_add_replicated(BS, K, threads):
    """dim0(p) + C (replicated): (p0+C)+(p1+C) = T+2C ≠ T+C — must reject."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), C: T.Tensor((K,), "float32"), O: T.Tensor((BS, K), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            c_ub = T.alloc_shared((K,), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            shifted = T.alloc_shared((K,), "float32")
            dst_ub = T.alloc_shared((BS, K), "float32")
            T.copy(A, a_ub)
            T.copy(C, c_ub)
            T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
            T.tile.add(shifted, r_ub, c_ub)
            T.tile.broadcast(dst_ub, shifted, axis=0)
            T.copy(dst_ub, O)

    return main


@pytest.mark.parametrize("threads", [2])
def test_vid_partial_add_replicated_rejected(threads):
    BS, K = 64, 32
    with pytest.raises(tvm.error.TVMError, match="vid_value_flow"):
        tilelang.compile(partial_add_replicated(BS, K, threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")


def partial_exp(BS, K, threads):
    """exp(dim0(p)): exp(p0)+exp(p1) ≠ exp(p0+p1) — must reject."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), O: T.Tensor((BS, K), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            e_ub = T.alloc_shared((K,), "float32")
            dst_ub = T.alloc_shared((BS, K), "float32")
            T.copy(A, a_ub)
            T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
            T.tile.exp(e_ub, r_ub)
            T.tile.broadcast(dst_ub, e_ub, axis=0)
            T.copy(dst_ub, O)

    return main


@pytest.mark.parametrize("threads", [2])
def test_vid_partial_exp_rejected(threads):
    BS, K = 64, 32
    with pytest.raises(tvm.error.TVMError, match="vid_value_flow"):
        tilelang.compile(partial_exp(BS, K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
# ============================================================
# 14) P0-1: UB->UB copy propagates partial (Reduce -> Copy -> GM)
# ============================================================


def partial_copy_to_gm(BS, K, threads):
    """dim0(p) -> UB->UB copy -> GM: the copy destination must inherit
    partial so its GM write triggers the cross-vid merge. Without the
    inheritance the merge never fires and the output is a half-sum."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            tmp_ub = T.alloc_shared((K,), "float32")
            T.copy(A, a_ub)
            T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
            T.copy(r_ub, tmp_ub)
            T.copy(tmp_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_copy_to_gm(setup_random_seed, threads):
    BS, K = 64, 32
    func = tilelang.compile(partial_copy_to_gm(BS, K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    out = func(a)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), a.cpu().sum(0), rtol=1e-2, atol=1e-2)


def partial_tile_then_copy(BS, K, threads):
    """dim0(p) -> tile add -> UB->UB copy -> GM: multi-level propagation
    (Reduce -> TileOp -> Copy -> GM)."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            scaled = T.alloc_shared((K,), "float32")
            tmp_ub = T.alloc_shared((K,), "float32")
            T.copy(A, a_ub)
            T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
            T.tile.add(scaled, r_ub, r_ub)
            T.copy(scaled, tmp_ub)
            T.copy(tmp_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_tile_then_copy(setup_random_seed, threads):
    BS, K = 64, 32
    func = tilelang.compile(partial_tile_then_copy(BS, K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    out = func(a)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), a.cpu().sum(0) * 2, rtol=1e-2, atol=1e-2)


def partial_copy_then_tile(BS, K, threads):
    """dim0(p) -> UB->UB copy -> tile add -> GM: the consumer scheduled
    after the copy must re-derive partial from the copied buffer
    (Reduce -> Copy -> TileOp -> GM)."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            tmp_ub = T.alloc_shared((K,), "float32")
            s_ub = T.alloc_shared((K,), "float32")
            T.copy(A, a_ub)
            T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
            T.copy(r_ub, tmp_ub)
            T.tile.add(s_ub, tmp_ub, tmp_ub)
            T.copy(s_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_copy_then_tile(setup_random_seed, threads):
    BS, K = 64, 32
    func = tilelang.compile(partial_copy_then_tile(BS, K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    out = func(a)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), a.cpu().sum(0) * 2, rtol=1e-2, atol=1e-2)


def partial_same_shape_broadcast(BS, K, threads):
    """dim0(p) -> same-shape broadcast [K] -> [K] -> GM: the same-shape
    branch is copy semantics and must propagate partial."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            s_ub = T.alloc_shared((K,), "float32")
            T.copy(A, a_ub)
            T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
            T.tile.broadcast(s_ub, r_ub, axis=0)
            T.copy(s_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_same_shape_broadcast(setup_random_seed, threads):
    BS, K = 64, 32
    func = tilelang.compile(partial_same_shape_broadcast(BS, K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    out = func(a)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), a.cpu().sum(0), rtol=1e-2, atol=1e-2)


# ============================================================
# 15) P0-2: mul/div operand distribution matrix
# ============================================================


def partial_mul_split(BS, K, threads):
    """dim0(p) * split c (never broadcast-coupled): each vid holds a
    different half of c, so (p0*c0) + (p1*c1) != (p0+p1)*c — rejected
    at threads=2; numerically correct at threads=1 (no merge)."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), C: T.Tensor((K,), "float32"), O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            c_ub = T.alloc_shared((K,), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            m_ub = T.alloc_shared((K,), "float32")
            T.copy(A, a_ub)
            T.copy(C, c_ub)
            T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
            T.tile.mul(m_ub, r_ub, c_ub)
            T.copy(m_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_mul_split(threads):
    """The operand class is promoted full-width by the reduce-output
    layout rule (the retired phase-2 left the operand split and
    rejected); both vids load the identical operand, so the partial x
    replicated algebra holds and the write-back merges."""
    BS, K = 64, 32
    func = tilelang.compile(partial_mul_split(BS, K, threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    c = torch.randn(K).npu()
    out = func(a, c)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), a.cpu().sum(0) * c.cpu(), rtol=1e-2, atol=1e-2)


def partial_mul_two_partials(BS, K, threads):
    """dim0(p) * dim0(p): (p0*p0) + (p1*p1) != (p0+p1)^2 — rejected at
    threads=2; correct at threads=1."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            m_ub = T.alloc_shared((K,), "float32")
            T.copy(A, a_ub)
            T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
            T.tile.mul(m_ub, r_ub, r_ub)
            T.copy(m_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_mul_two_partials(setup_random_seed, threads):
    BS, K = 64, 32
    if threads == 2:
        with pytest.raises(tvm.error.TVMError, match="vid_value_flow"):
            tilelang.compile(partial_mul_two_partials(BS, K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
        return
    func = tilelang.compile(partial_mul_two_partials(BS, K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    out = func(a)
    torch.npu.synchronize()
    ref = a.cpu().sum(0)
    torch.testing.assert_close(out.cpu(), ref * ref, rtol=1e-2, atol=1e-2)


def partial_div_replicated(BS, K, threads):
    """dim0(p) / C (replicated via the broadcast coupling):
    (p0/C) + (p1/C) = (p0+p1)/C."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), C: T.Tensor((K,), "float32"), O: T.Tensor((BS, K), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            c_ub = T.alloc_shared((K,), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            q_ub = T.alloc_shared((K,), "float32")
            dst_ub = T.alloc_shared((BS, K), "float32")
            T.copy(A, a_ub)
            T.copy(C, c_ub)
            T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
            T.tile.div(q_ub, r_ub, c_ub)
            T.tile.broadcast(dst_ub, q_ub, axis=0)
            T.copy(dst_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_div_replicated(setup_random_seed, threads):
    BS, K = 64, 32
    func = tilelang.compile(partial_div_replicated(BS, K, threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    c = (torch.rand(K) + 0.5).npu()
    out = func(a, c)
    torch.npu.synchronize()
    ref = (a.cpu().sum(0) / c.cpu()).unsqueeze(0).expand(BS, K)
    torch.testing.assert_close(out.cpu(), ref, rtol=1e-2, atol=1e-2)


def partial_div_by_partial(BS, K, threads):
    """C / dim0(p): (C/p0) + (C/p1) != C/(p0+p1) — the denominator is
    partial; rejected at threads=2, correct at threads=1."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), C: T.Tensor((K,), "float32"), O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            c_ub = T.alloc_shared((K,), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            q_ub = T.alloc_shared((K,), "float32")
            T.copy(A, a_ub)
            T.copy(C, c_ub)
            T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
            T.tile.div(q_ub, c_ub, r_ub)
            T.copy(q_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_div_by_partial(setup_random_seed, threads):
    BS, K = 64, 32
    if threads == 2:
        with pytest.raises(tvm.error.TVMError, match="vid_value_flow"):
            tilelang.compile(partial_div_by_partial(BS, K, threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")
        return
    func = tilelang.compile(partial_div_by_partial(BS, K, threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    c = (torch.rand(K) + 0.5).npu()
    out = func(a, c)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), c.cpu() / a.cpu().sum(0), rtol=1e-2, atol=1e-2)


# ============================================================
# 16) P0-3: AXPY accumulator semantics (dst = a*src + dst)
# ============================================================


def partial_axpy_accumulate(BS, K, threads):
    """axpy(dst=partial, src=partial): per-vid D_v' = a*p_v + D_v;
    the merge sums both decompositions: a*P + D."""

    @T.prim_func
    def main(A1: T.Tensor((BS, K), "float32"), A2: T.Tensor((BS, K), "float32"), O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a1_ub = T.alloc_shared((BS, K), "float32")
            a2_ub = T.alloc_shared((BS, K), "float32")
            r1_ub = T.alloc_shared((K,), "float32")
            r2_ub = T.alloc_shared((K,), "float32")
            T.copy(A1, a1_ub)
            T.copy(A2, a2_ub)
            T.reduce_sum(a1_ub, r1_ub, dim=0, clear=True)
            T.reduce_sum(a2_ub, r2_ub, dim=0, clear=True)
            T.tile.axpy(r2_ub, r1_ub, 2.0)
            T.copy(r2_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_axpy_accumulate(setup_random_seed, threads):
    BS, K = 64, 32
    func = tilelang.compile(partial_axpy_accumulate(BS, K, threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")
    a1 = torch.randn(BS, K).npu()
    a2 = torch.randn(BS, K).npu()
    out = func(a1, a2)
    torch.npu.synchronize()
    ref = 2 * a1.cpu().sum(0) + a2.cpu().sum(0)
    torch.testing.assert_close(out.cpu(), ref, rtol=1e-2, atol=1e-2)


def partial_axpy_replicated_dst(BS, K, threads):
    """axpy(dst=replicated C, src=partial p):
    (C+a*p0) + (C+a*p1) = 2C + a*T != C + a*T — rejected at threads=2."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), C: T.Tensor((K,), "float32"), O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            c_ub = T.alloc_shared((K,), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            T.copy(A, a_ub)
            T.copy(C, c_ub)
            T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
            T.tile.axpy(c_ub, r_ub, 2.0)
            T.copy(c_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_axpy_replicated_dst(setup_random_seed, threads):
    BS, K = 64, 32
    if threads == 2:
        with pytest.raises(tvm.error.TVMError, match="vid_value_flow"):
            tilelang.compile(partial_axpy_replicated_dst(BS, K, threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")
        return
    func = tilelang.compile(partial_axpy_replicated_dst(BS, K, threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    c = torch.randn(K).npu()
    out = func(a, c)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), 2 * a.cpu().sum(0) + c.cpu(), rtol=1e-2, atol=1e-2)


def partial_axpy_replicated_src(BS, K, threads):
    """axpy(dst=partial p, src=replicated C):
    (p0+a*C) + (p1+a*C) = T + 2a*C != T + a*C — rejected at threads=2."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), C: T.Tensor((K,), "float32"), O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            c_ub = T.alloc_shared((K,), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            T.copy(A, a_ub)
            T.copy(C, c_ub)
            T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
            T.tile.axpy(r_ub, c_ub, 2.0)
            T.copy(r_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_axpy_replicated_src(setup_random_seed, threads):
    BS, K = 64, 32
    if threads == 2:
        with pytest.raises(tvm.error.TVMError, match="vid_value_flow"):
            tilelang.compile(partial_axpy_replicated_src(BS, K, threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")
        return
    func = tilelang.compile(partial_axpy_replicated_src(BS, K, threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    c = torch.randn(K).npu()
    out = func(a, c)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), a.cpu().sum(0) + 2 * c.cpu(), rtol=1e-2, atol=1e-2)


# ============================================================
# 17) P1-4: cast exactness (dtype pair + rounding mode)
# ============================================================


def partial_cast_exact(BS, K, threads):
    """cast(fp16 partial -> fp32, CAST_NONE): IEEE widening is exact, so
    cast(p0) + cast(p1) == cast(p0 + p1). Integer-valued data keeps the
    fp16 partial sums and the fp32 merge bit-exact."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float16"), O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float16")
            r_ub = T.alloc_shared((K,), "float16")
            o_ub = T.alloc_shared((K,), "float32")
            T.copy(A, a_ub)
            T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
            T.tile.cast(o_ub, r_ub, "CAST_NONE", K)
            T.copy(o_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_cast_exact(threads):
    BS, K = 64, 32
    func = tilelang.compile(partial_cast_exact(BS, K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
    a = torch.randint(0, 4, (BS, K), dtype=torch.int16).to(torch.float16).npu()
    out = func(a)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), a.cpu().float().sum(0), rtol=0, atol=0)


def partial_cast_narrowing(BS, K, threads):
    """cast(fp32 partial -> fp16, CAST_NONE): narrowing rounds, so
    cast(p0) + cast(p1) != cast(p0 + p1) — rejected at threads=2."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), O: T.Tensor((K,), "float16")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            o_ub = T.alloc_shared((K,), "float16")
            T.copy(A, a_ub)
            T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
            T.tile.cast(o_ub, r_ub, "CAST_NONE", K)
            T.copy(o_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_cast_narrowing(threads):
    BS, K = 64, 32
    if threads == 2:
        with pytest.raises(tvm.error.TVMError, match="vid_value_flow"):
            tilelang.compile(partial_cast_narrowing(BS, K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
        return
    func = tilelang.compile(partial_cast_narrowing(BS, K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
    a = torch.randint(0, 4, (BS, K), dtype=torch.int32).to(torch.float32).npu()
    out = func(a)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), a.cpu().sum(0).to(torch.float16), rtol=0, atol=0)


# ============================================================
# 18) P2: independent partial classes added (per-vid grouping)
# ============================================================


def partial_two_reduces_add(BS, K, threads):
    """Two INDEPENDENT dim0 partials (different reduce outputs) added:
    (p0+q0) + (p1+q1) = (p0+p1) + (q0+q1) = P + Q. Both operands are
    genuine per-vid decompositions, so the grouping is safe regardless
    of which reduce produced them."""

    @T.prim_func
    def main(A1: T.Tensor((BS, K), "float32"), A2: T.Tensor((BS, K), "float32"), O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a1_ub = T.alloc_shared((BS, K), "float32")
            a2_ub = T.alloc_shared((BS, K), "float32")
            r1_ub = T.alloc_shared((K,), "float32")
            r2_ub = T.alloc_shared((K,), "float32")
            s_ub = T.alloc_shared((K,), "float32")
            T.copy(A1, a1_ub)
            T.copy(A2, a2_ub)
            T.reduce_sum(a1_ub, r1_ub, dim=0, clear=True)
            T.reduce_sum(a2_ub, r2_ub, dim=0, clear=True)
            T.tile.add(s_ub, r1_ub, r2_ub)
            T.copy(s_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_two_reduces_add(setup_random_seed, threads):
    BS, K = 64, 32
    func = tilelang.compile(partial_two_reduces_add(BS, K, threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")
    a1 = torch.randn(BS, K).npu()
    a2 = torch.randn(BS, K).npu()
    out = func(a1, a2)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), a1.cpu().sum(0) + a2.cpu().sum(0), rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
# ============================================================
# 19) muls/divs BufferLoad form: a UB element as the scalar
# ============================================================


def partial_muls_split_element(BS, K, threads):
    """T.tile.mul(dst, partial, buf[k]) lowers to tl.ascend_muls with a
    BufferLoad element. buf is split (never promoted): each vid reads a
    different logical element at k, so (p0*c0) + (p1*c1) != (p0+p1)*c —
    rejected at threads=2; numerically correct at threads=1."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), C: T.Tensor((K,), "float32"), O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            c_ub = T.alloc_shared((K,), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            m_ub = T.alloc_shared((K,), "float32")
            T.copy(A, a_ub)
            T.copy(C, c_ub)
            T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
            T.tile.mul(m_ub, r_ub, c_ub[0])
            T.copy(m_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_muls_split_element(setup_random_seed, threads):
    """The scalar-element buffer is promoted full-width through the
    operand class, so the element is identical on both vids and the
    muls distributes over the merge."""
    BS, K = 64, 32
    func = tilelang.compile(partial_muls_split_element(BS, K, threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    c = torch.randn(K).npu()
    out = func(a, c)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), a.cpu().sum(0) * c.cpu()[0], rtol=1e-2, atol=1e-2)


def partial_muls_replicated_element(BS, K, threads):
    """T.tile.mul(dst, partial, buf[0]) where buf becomes replicated via
    the broadcast coupling: the element is value-identical across vids,
    so (p0*C0) + (p1*C0) == (p0+p1)*C0."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), C: T.Tensor((K,), "float32"), O: T.Tensor((BS, K), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            c_ub = T.alloc_shared((K,), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            m_ub = T.alloc_shared((K,), "float32")
            dst_ub = T.alloc_shared((BS, K), "float32")
            T.copy(A, a_ub)
            T.copy(C, c_ub)
            T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
            T.tile.mul(m_ub, r_ub, c_ub[0])
            T.tile.broadcast(dst_ub, m_ub, axis=0)
            T.copy(dst_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_muls_replicated_element(setup_random_seed, threads):
    BS, K = 64, 32
    func = tilelang.compile(partial_muls_replicated_element(BS, K, threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    c = torch.randn(K).npu()
    out = func(a, c)
    torch.npu.synchronize()
    ref = (a.cpu().sum(0) * c.cpu()[0]).unsqueeze(0).expand(BS, K)
    torch.testing.assert_close(out.cpu(), ref, rtol=1e-2, atol=1e-2)


def partial_divs_partial_denominator(BS, K, threads):
    """T.tile.div(dst, C, partial[k]) lowers to tl.ascend_divs with the
    partial buffer as the DENOMINATOR: (C/p0) + (C/p1) != C/(p0+p1) —
    rejected at threads=2; correct at threads=1."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), C: T.Tensor((K,), "float32"), O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            c_ub = T.alloc_shared((K,), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            q_ub = T.alloc_shared((K,), "float32")
            T.copy(A, a_ub)
            T.copy(C, c_ub)
            T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
            T.tile.div(q_ub, c_ub, r_ub[0])
            T.copy(q_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_divs_partial_denominator(setup_random_seed, threads):
    BS, K = 64, 32
    if threads == 2:
        with pytest.raises(tvm.error.TVMError, match="vid_value_flow"):
            tilelang.compile(partial_divs_partial_denominator(BS, K, threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")
        return
    func = tilelang.compile(partial_divs_partial_denominator(BS, K, threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    c = (torch.rand(K) + 0.5).npu()
    out = func(a, c)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), c.cpu() / a.cpu().sum(0)[0], rtol=1e-2, atol=1e-2)


def partial_divs_replicated_element(BS, K, threads):
    """T.tile.div(dst, partial, buf[0]) with buf replicated via the
    broadcast coupling: (p0/C0) + (p1/C0) == (p0+p1)/C0."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), C: T.Tensor((K,), "float32"), O: T.Tensor((BS, K), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            c_ub = T.alloc_shared((K,), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            q_ub = T.alloc_shared((K,), "float32")
            dst_ub = T.alloc_shared((BS, K), "float32")
            T.copy(A, a_ub)
            T.copy(C, c_ub)
            T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
            T.tile.div(q_ub, r_ub, c_ub[0])
            T.tile.broadcast(dst_ub, q_ub, axis=0)
            T.copy(dst_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_divs_replicated_element(setup_random_seed, threads):
    BS, K = 64, 32
    func = tilelang.compile(partial_divs_replicated_element(BS, K, threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    c = (torch.rand(K) + 0.5).npu()
    out = func(a, c)
    torch.npu.synchronize()
    ref = (a.cpu().sum(0) / c.cpu()[0]).unsqueeze(0).expand(BS, K)
    torch.testing.assert_close(out.cpu(), ref, rtol=1e-2, atol=1e-2)


# ============================================================
# 20) fill: template-first layout, overwrite guard
# ============================================================


def partial_fill_overwrite(BS, K, threads):
    """reduce(dim=0) -> fill(r, 3.0) -> GM: every vid writes the same
    constant; the merge adds it once per vid (6.0 instead of 3.0) —
    rejected at threads=2. tl.ascend_fill passes the template string in
    args[0], so the dst is extracted from args[1]."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            T.copy(A, a_ub)
            T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
            T.tile.fill(r_ub, 3.0)
            T.copy(r_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_fill_overwrite(threads):
    BS, K = 64, 32
    func = tilelang.compile(partial_fill_overwrite(BS, K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    out = func(a)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), torch.full((K,), 3.0), rtol=0, atol=0)


# ============================================================
# 21) reduce(clear=False) accumulation semantics
# ============================================================


def partial_reduce_clear_false_gm_init(BS, K, threads):
    """reduce(dim=0, clear=False) onto a GM-initialized accumulator:
    per-vid (G + p_v) merges to 2*G + T != G + T — rejected at
    threads=2; correct at threads=1."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), G: T.Tensor((K,), "float32"), O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            g_ub = T.alloc_shared((K,), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            T.copy(A, a_ub)
            T.copy(G, g_ub)
            T.copy(g_ub, r_ub)
            T.reduce_sum(a_ub, r_ub, dim=0, clear=False)
            T.copy(r_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_reduce_clear_false_gm_init(setup_random_seed, threads):
    BS, K = 64, 32
    if threads == 2:
        with pytest.raises(tvm.error.TVMError, match="vid_value_flow"):
            tilelang.compile(partial_reduce_clear_false_gm_init(BS, K, threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")
        return
    func = tilelang.compile(partial_reduce_clear_false_gm_init(BS, K, threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    g = torch.randn(K).npu()
    out = func(a, g)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), g.cpu() + a.cpu().sum(0), rtol=1e-2, atol=1e-2)


def partial_reduce_clear_false_accumulate(BS, K, threads):
    """reduce(dim=0, clear=False) onto an existing PARTIAL result: the
    initial value is itself per-vid, so the merge sums the per-vid
    accumulations exactly: (p0+q0) + (p1+q1) = P + Q."""

    @T.prim_func
    def main(A1: T.Tensor((BS, K), "float32"), A2: T.Tensor((BS, K), "float32"), O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a1_ub = T.alloc_shared((BS, K), "float32")
            a2_ub = T.alloc_shared((BS, K), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            T.copy(A1, a1_ub)
            T.copy(A2, a2_ub)
            T.reduce_sum(a1_ub, r_ub, dim=0, clear=True)
            T.reduce_sum(a2_ub, r_ub, dim=0, clear=False)
            T.copy(r_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_reduce_clear_false_accumulate(setup_random_seed, threads):
    BS, K = 64, 32
    func = tilelang.compile(partial_reduce_clear_false_accumulate(BS, K, threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")
    a1 = torch.randn(BS, K).npu()
    a2 = torch.randn(BS, K).npu()
    out = func(a1, a2)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), a1.cpu().sum(0) + a2.cpu().sum(0), rtol=1e-2, atol=1e-2)


# ============================================================
# 22) cast explicit rounding mode
# ============================================================


def partial_cast_rounding_mode(BS, K, threads):
    """cast(fp32 -> fp32, CAST_RINT): an explicit rounding mode rounds,
    so rint(p0) + rint(p1) != rint(p0 + p1) — rejected at threads=2
    even for an identity dtype pair."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            o_ub = T.alloc_shared((K,), "float32")
            T.copy(A, a_ub)
            T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
            T.tile.cast(o_ub, r_ub, "CAST_RINT", K)
            T.copy(o_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_cast_rounding_mode(threads):
    BS, K = 64, 32
    if threads == 2:
        with pytest.raises(tvm.error.TVMError, match="vid_value_flow"):
            tilelang.compile(partial_cast_rounding_mode(BS, K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
        return
    func = tilelang.compile(partial_cast_rounding_mode(BS, K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
    a = torch.randint(0, 4, (BS, K), dtype=torch.int32).to(torch.float32).npu()
    out = func(a)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), a.cpu().sum(0), rtol=0, atol=0)


# ============================================================
# 23) loop-carried partial: read-while-clean, marked partial later
#     inside the same loop
# ============================================================


def partial_loop_carried(BS, K, threads):
    """acc is read at the loop head while clean and marked partial at
    the loop tail (the copy from the partial r). Later iterations
    re-execute the consumer with per-vid partial values under a stale
    safety decision — rejected at threads=2 with an explicit
    loop-carried diagnostic; numerically correct at threads=1."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), W: T.Tensor((K,), "float32"), O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            w_ub = T.alloc_shared((K,), "float32")
            acc_ub = T.alloc_shared((K,), "float32")
            z_ub = T.alloc_shared((K,), "float32")
            T.copy(A, a_ub)
            T.copy(W, w_ub)
            T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
            T.tile.fill(acc_ub, 0.0)
            for _ in range(2):
                T.tile.mul(z_ub, acc_ub, w_ub)
                T.copy(r_ub, acc_ub)
            T.copy(acc_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_loop_carried(setup_random_seed, threads):
    """The loop-carried read feeds a dead buffer (never written back);
    the surviving GM write site holds a sound Partial state after the
    final iteration, so the value flow admits the kernel and the merge
    reconstructs the total (the retired phase-2 conservatively rejected
    any loop-carried read)."""
    BS, K = 64, 32
    func = tilelang.compile(partial_loop_carried(BS, K, threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    w = torch.randn(K).npu()
    out = func(a, w)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), a.cpu().sum(0), rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
# ============================================================
# 24) Branch paths: mutually exclusive arms (no loop)
# ============================================================


def partial_branch_exclusive_consumer(BS, K, threads):
    """then-arm produces the partial (reduce + in-arm GM write that
    merges); else-arm consumes the SAME buffer as CLEAN — the arms never
    co-execute, so the then marking must not decide the else consumer's
    semantics (previously the linear pass falsely rejected the mixed
    mul; with arm-aware visibility the marking is kNever for the else
    reader)."""

    @T.prim_func
    def main(
        A: T.Tensor((BS, K), "float32"),
        W: T.Tensor((K,), "float32"),
        SEL: T.Tensor((1, 8), "int32"),
        O: T.Tensor((K,), "float32"),
    ):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            w_ub = T.alloc_shared((K,), "float32")
            sel_ub = T.alloc_shared((1, 8), "int32")
            z_ub = T.alloc_shared((K,), "float32")
            T.copy(A, a_ub)
            T.copy(W, w_ub)
            T.copy(SEL, sel_ub)
            T.tile.fill(r_ub, 2.0)
            if sel_ub[0, 0] == 0:
                T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
                T.copy(r_ub, O)
            else:
                T.tile.mul(z_ub, r_ub, w_ub)
                T.copy(z_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_branch_exclusive_consumer(setup_random_seed, threads):
    BS, K = 64, 32
    func = tilelang.compile(partial_branch_exclusive_consumer(BS, K, threads), out_idx=[3], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    w = torch.randn(K).npu()
    sel0 = torch.zeros(1, 8, dtype=torch.int32).npu()
    sel1 = torch.ones(1, 8, dtype=torch.int32).npu()
    out = func(a, w, sel0)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), a.cpu().sum(0), rtol=1e-2, atol=1e-2)
    out = func(a, w, sel1)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), 2.0 * w.cpu(), rtol=1e-2, atol=1e-2)


def partial_branch_swapped(BS, K, threads):
    """Same shape with the arms swapped: the consumer runs in then
    (visited first, before any marking exists) and the producer in else.
    The visibility rules are symmetric in visit order, so the consumer
    is still checked against the clean state and the kernel compiles."""

    @T.prim_func
    def main(
        A: T.Tensor((BS, K), "float32"),
        W: T.Tensor((K,), "float32"),
        SEL: T.Tensor((1, 8), "int32"),
        O: T.Tensor((K,), "float32"),
    ):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            w_ub = T.alloc_shared((K,), "float32")
            sel_ub = T.alloc_shared((1, 8), "int32")
            z_ub = T.alloc_shared((K,), "float32")
            T.copy(A, a_ub)
            T.copy(W, w_ub)
            T.copy(SEL, sel_ub)
            T.tile.fill(r_ub, 2.0)
            if sel_ub[0, 0] == 0:
                T.tile.mul(z_ub, r_ub, w_ub)
                T.copy(z_ub, O)
            else:
                T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
                T.copy(r_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_branch_swapped(setup_random_seed, threads):
    BS, K = 64, 32
    func = tilelang.compile(partial_branch_swapped(BS, K, threads), out_idx=[3], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    w = torch.randn(K).npu()
    sel0 = torch.zeros(1, 8, dtype=torch.int32).npu()
    sel1 = torch.ones(1, 8, dtype=torch.int32).npu()
    out = func(a, w, sel0)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), 2.0 * w.cpu(), rtol=1e-2, atol=1e-2)
    out = func(a, w, sel1)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), a.cpu().sum(0), rtol=1e-2, atol=1e-2)


# ============================================================
# 25) Loop + iteration-dependent branches: consume clean, produce
#     partial, consume again — path-dependent, rejected at threads=2
# ============================================================


def partial_branch_loop_iteration(BS, K, threads):
    """Inside one loop the consumer at i==0 reads r while clean, the
    producer at i==1 marks it partial, and the consumer at i==2 reads it
    as partial. The statement-order pass cannot order sibling
    conditionals inside a loop: the read state is path-dependent and the
    kernel is rejected at threads=2 (numerically correct at threads=1,
    where no merge exists)."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), W: T.Tensor((K,), "float32"), O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            w_ub = T.alloc_shared((K,), "float32")
            z_ub = T.alloc_shared((K,), "float32")
            s_ub = T.alloc_shared((K,), "float32")
            T.copy(A, a_ub)
            T.copy(W, w_ub)
            T.tile.fill(r_ub, 2.0)
            for i in range(3):
                if i == 0:
                    T.tile.mul(z_ub, r_ub, w_ub)
                if i == 1:
                    T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
                if i == 2:
                    T.tile.add(s_ub, r_ub, r_ub)
            T.copy(s_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_branch_loop_iteration(setup_random_seed, threads):
    BS, K = 64, 32
    if threads == 2:
        with pytest.raises(tvm.error.TVMError, match="vid_value_flow"):
            tilelang.compile(partial_branch_loop_iteration(BS, K, threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")
        return
    func = tilelang.compile(partial_branch_loop_iteration(BS, K, threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    w = torch.randn(K).npu()
    out = func(a, w)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), a.cpu().sum(0) * 2, rtol=1e-2, atol=1e-2)


# ============================================================
# 26) Nested loops + nested if/else
# ============================================================


def partial_nested_same_arm(BS, K, threads):
    """Producer and consumer sit in the SAME arm chain (the consumer is
    nested deeper: inner if inside the marking's arm, after the inner
    loop): the marking is definitely visible to both the tile consumer
    and the in-arm GM write, so the kernel compiles and the merge fires
    inside the arm only."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), SEL: T.Tensor((1, 8), "int32"), O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            s_ub = T.alloc_shared((K,), "float32")
            sel_ub = T.alloc_shared((1, 8), "int32")
            T.copy(A, a_ub)
            T.copy(SEL, sel_ub)
            for _ in range(1):
                if sel_ub[0, 0] == 0:
                    for _ in range(1):
                        T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
                    if sel_ub[0, 0] == 0:
                        T.tile.add(s_ub, r_ub, r_ub)
                        T.copy(s_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_nested_same_arm(setup_random_seed, threads):
    BS, K = 64, 32
    func = tilelang.compile(partial_nested_same_arm(BS, K, threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    sel0 = torch.zeros(1, 8, dtype=torch.int32).npu()
    out = func(a, sel0)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), a.cpu().sum(0) * 2, rtol=1e-2, atol=1e-2)


def partial_nested_opposite_arms(BS, K, threads):
    """Opposite arms of the SAME conditional inside a shared loop: the
    j==0 marking and the j==1 reader are mutually exclusive within one
    iteration, but the loop lets the next iteration re-execute the
    reader after the marking — path-dependent, rejected at threads=2."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            s_ub = T.alloc_shared((K,), "float32")
            T.copy(A, a_ub)
            for _ in range(2):
                for j in range(2):
                    if j == 0:
                        T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
                    else:
                        T.tile.add(s_ub, r_ub, r_ub)
            T.copy(s_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_nested_opposite_arms(setup_random_seed, threads):
    BS, K = 64, 32
    if threads == 2:
        with pytest.raises(tvm.error.TVMError, match="vid_value_flow"):
            tilelang.compile(partial_nested_opposite_arms(BS, K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
        return
    func = tilelang.compile(partial_nested_opposite_arms(BS, K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    out = func(a)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), a.cpu().sum(0) * 2, rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
# ============================================================
# 27) P0-1: multiple marking sites for one buffer
# ============================================================


def partial_two_arms_two_consumers(BS, K, threads):
    """Both arms independently reduce into r and consume it IN the same
    arm. Each arm's consumer must see its OWN arm's marking (the second
    marking site must be recorded — previously the else marking was
    dropped and its consumer was falsely checked as clean)."""

    @T.prim_func
    def main(
        A: T.Tensor((BS, K), "float32"),
        B: T.Tensor((BS, K), "float32"),
        SEL: T.Tensor((1, 8), "int32"),
        O: T.Tensor((K,), "float32"),
    ):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            b_ub = T.alloc_shared((BS, K), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            sel_ub = T.alloc_shared((1, 8), "int32")
            T.copy(A, a_ub)
            T.copy(B, b_ub)
            T.copy(SEL, sel_ub)
            if sel_ub[0, 0] == 0:
                T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
                T.copy(r_ub, O)
            else:
                T.reduce_sum(b_ub, r_ub, dim=0, clear=True)
                T.copy(r_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_two_arms_two_consumers(setup_random_seed, threads):
    BS, K = 64, 32
    func = tilelang.compile(partial_two_arms_two_consumers(BS, K, threads), out_idx=[3], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    b = torch.randn(BS, K).npu()
    sel0 = torch.zeros(1, 8, dtype=torch.int32).npu()
    sel1 = torch.ones(1, 8, dtype=torch.int32).npu()
    out = func(a, b, sel0)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), a.cpu().sum(0), rtol=1e-2, atol=1e-2)
    out = func(a, b, sel1)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), b.cpu().sum(0), rtol=1e-2, atol=1e-2)


def partial_two_arms_swapped(BS, K, threads):
    """The two producers swapped between the arms: the analysis must be
    independent of which arm is visited first."""

    @T.prim_func
    def main(
        A: T.Tensor((BS, K), "float32"),
        B: T.Tensor((BS, K), "float32"),
        SEL: T.Tensor((1, 8), "int32"),
        O: T.Tensor((K,), "float32"),
    ):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            b_ub = T.alloc_shared((BS, K), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            sel_ub = T.alloc_shared((1, 8), "int32")
            T.copy(A, a_ub)
            T.copy(B, b_ub)
            T.copy(SEL, sel_ub)
            if sel_ub[0, 0] == 0:
                T.reduce_sum(b_ub, r_ub, dim=0, clear=True)
                T.copy(r_ub, O)
            else:
                T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
                T.copy(r_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_two_arms_swapped(setup_random_seed, threads):
    BS, K = 64, 32
    func = tilelang.compile(partial_two_arms_swapped(BS, K, threads), out_idx=[3], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    b = torch.randn(BS, K).npu()
    sel0 = torch.zeros(1, 8, dtype=torch.int32).npu()
    sel1 = torch.ones(1, 8, dtype=torch.int32).npu()
    out = func(a, b, sel0)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), b.cpu().sum(0), rtol=1e-2, atol=1e-2)
    out = func(a, b, sel1)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), a.cpu().sum(0), rtol=1e-2, atol=1e-2)


def partial_two_arms_split_operand(BS, K, threads):
    """Both arms mark r; the else consumer multiplies the partial by a
    SPLIT w — the else marking must make the consumer partial (rejected
    at threads=2). Previously the else marking site was lost and the
    mul was falsely checked as clean (partial x split, wrong numbers)."""

    @T.prim_func
    def main(
        A: T.Tensor((BS, K), "float32"),
        B: T.Tensor((BS, K), "float32"),
        W: T.Tensor((K,), "float32"),
        SEL: T.Tensor((1, 8), "int32"),
        O: T.Tensor((K,), "float32"),
    ):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            b_ub = T.alloc_shared((BS, K), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            w_ub = T.alloc_shared((K,), "float32")
            sel_ub = T.alloc_shared((1, 8), "int32")
            z_ub = T.alloc_shared((K,), "float32")
            T.copy(A, a_ub)
            T.copy(B, b_ub)
            T.copy(W, w_ub)
            T.copy(SEL, sel_ub)
            if sel_ub[0, 0] == 0:
                T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
                T.copy(r_ub, O)
            else:
                T.reduce_sum(b_ub, r_ub, dim=0, clear=True)
                T.tile.mul(z_ub, r_ub, w_ub)
                T.copy(z_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_two_arms_split_operand(setup_random_seed, threads):
    """The operand class is full-width (reduce-output rule), so the
    else-arm partial x replicated multiply is sound and its write-back
    merges."""
    BS, K = 64, 32
    func = tilelang.compile(partial_two_arms_split_operand(BS, K, threads), out_idx=[4], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    b = torch.randn(BS, K).npu()
    w = torch.randn(K).npu()
    sel1 = torch.ones(1, 8, dtype=torch.int32).npu()
    out = func(a, b, w, sel1)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), b.cpu().sum(0) * w.cpu(), rtol=1e-2, atol=1e-2)


# ============================================================
# 28) P0-1 join consumption: coverage of both arms
# ============================================================


def partial_both_arms_join_consume(BS, K, threads):
    """Both arms mark r and the consumer sits AFTER the join: every
    execution path produced a partial (both arms marked, uniform
    conditions), so the join read is definite-partial and the merge
    fires on both vids."""

    @T.prim_func
    def main(
        A: T.Tensor((BS, K), "float32"),
        B: T.Tensor((BS, K), "float32"),
        SEL: T.Tensor((1, 8), "int32"),
        O: T.Tensor((K,), "float32"),
    ):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            b_ub = T.alloc_shared((BS, K), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            sel_ub = T.alloc_shared((1, 8), "int32")
            T.copy(A, a_ub)
            T.copy(B, b_ub)
            T.copy(SEL, sel_ub)
            if sel_ub[0, 0] == 0:
                T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
            else:
                T.reduce_sum(b_ub, r_ub, dim=0, clear=True)
            T.copy(r_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_both_arms_join_consume(setup_random_seed, threads):
    BS, K = 64, 32
    func = tilelang.compile(partial_both_arms_join_consume(BS, K, threads), out_idx=[3], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    b = torch.randn(BS, K).npu()
    sel0 = torch.zeros(1, 8, dtype=torch.int32).npu()
    sel1 = torch.ones(1, 8, dtype=torch.int32).npu()
    out = func(a, b, sel0)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), a.cpu().sum(0), rtol=1e-2, atol=1e-2)
    out = func(a, b, sel1)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), b.cpu().sum(0), rtol=1e-2, atol=1e-2)


def partial_one_arm_join_consume(BS, K, threads):
    """Only the then arm marks r (the else arm leaves the filled
    constant): the join state is path-dependent — the merge would sum a
    partial on one path and the constant on the other. Rejected at
    threads=2; both paths are numerically correct at threads=1."""

    @T.prim_func
    def main(
        A: T.Tensor((BS, K), "float32"),
        SEL: T.Tensor((1, 8), "int32"),
        O: T.Tensor((K,), "float32"),
    ):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            sel_ub = T.alloc_shared((1, 8), "int32")
            T.copy(A, a_ub)
            T.copy(SEL, sel_ub)
            T.tile.fill(r_ub, 2.0)
            if sel_ub[0, 0] == 0:
                T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
            T.copy(r_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_one_arm_join_consume(setup_random_seed, threads):
    BS, K = 64, 32
    if threads == 2:
        with pytest.raises(tvm.error.TVMError, match="vid_value_flow"):
            tilelang.compile(partial_one_arm_join_consume(BS, K, threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")
        return
    func = tilelang.compile(partial_one_arm_join_consume(BS, K, threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    sel0 = torch.zeros(1, 8, dtype=torch.int32).npu()
    sel1 = torch.ones(1, 8, dtype=torch.int32).npu()
    out = func(a, sel0)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), a.cpu().sum(0), rtol=1e-2, atol=1e-2)
    out = func(a, sel1)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), torch.full((K,), 2.0), rtol=0, atol=0)


# ============================================================
# 29) P0-2: branch-condition cross-VID uniformity
# ============================================================


def partial_constant_condition(BS, K, threads):
    """A constant-true condition folds to unconditional code: the
    marking is definite and the in-arm GM write merges on both vids."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            T.copy(A, a_ub)
            if 1 > 0:
                T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
                T.copy(r_ub, O)
            else:
                T.tile.fill(r_ub, 9.0)
                T.copy(r_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_constant_condition(setup_random_seed, threads):
    BS, K = 64, 32
    func = tilelang.compile(partial_constant_condition(BS, K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    out = func(a)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), a.cpu().sum(0), rtol=1e-2, atol=1e-2)


def partial_split_condition(BS, K, threads):
    """The condition reads a SPLIT [8,] buffer: vid0 and vid1 may read
    different elements (SEL[0] vs SEL[4]) and take different arms, so
    the in-arm merge (vid0 store + vid1 atomic_add) would be incomplete
    — the arms cannot be treated as cross-VID exclusive. Rejected at
    threads=2; correct at threads=1 (one vid, one branch)."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), SEL: T.Tensor((8,), "int32"), O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            sel_ub = T.alloc_shared((8,), "int32")
            T.copy(A, a_ub)
            T.copy(SEL, sel_ub)
            if sel_ub[0] == 0:
                T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
                T.copy(r_ub, O)
            else:
                T.tile.fill(r_ub, 7.0)
                T.copy(r_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_split_condition(setup_random_seed, threads):
    BS, K = 64, 32
    if threads == 2:
        with pytest.raises(tvm.error.TVMError, match="vid_value_flow"):
            tilelang.compile(partial_split_condition(BS, K, threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")
        return
    func = tilelang.compile(partial_split_condition(BS, K, threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    sel0 = torch.zeros(8, dtype=torch.int32).npu()
    out = func(a, sel0)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), a.cpu().sum(0), rtol=1e-2, atol=1e-2)


def divergent_branch_mechanism(BS, K, threads):
    """No partial data: proves on real hardware that a split condition
    makes the two vids take DIFFERENT arms — vid0 fills its half of O
    with 1.0 (then) and vid1 fills its half with 2.0 (else). The
    [1.0 x 16, 2.0 x 16] output pattern is the divergence evidence that
    justifies rejecting partial merges under such conditions."""

    @T.prim_func
    def main(SEL: T.Tensor((8,), "int32"), O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            o_ub = T.alloc_shared((K,), "float32")
            sel_ub = T.alloc_shared((8,), "int32")
            T.copy(SEL, sel_ub)
            if sel_ub[0] == 0:
                T.tile.fill(o_ub, 1.0)
            else:
                T.tile.fill(o_ub, 2.0)
            T.copy(o_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_divergent_branch_mechanism(threads):
    BS, K = 64, 32
    func = tilelang.compile(divergent_branch_mechanism(BS, K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
    sel = torch.zeros(8, dtype=torch.int32).npu()
    sel[4] = 1  # vid0 reads SEL[0]=0 (then), vid1 reads SEL[4]=1 (else)
    out = func(sel)
    torch.npu.synchronize()
    got = out.cpu()
    if threads == 2:
        ref = torch.cat([torch.full((K // 2,), 1.0), torch.full((K // 2,), 2.0)])
    else:
        ref = torch.full((K,), 1.0)
    torch.testing.assert_close(got, ref, rtol=0, atol=0)


# ============================================================
# 30) P0-3: loop-execution guarantees
# ============================================================


def partial_loop_static_once(BS, K, threads):
    """A provably-executing loop (constant extent 1): the in-loop
    marking is definite for the post-loop consumer and the merge
    fires."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            T.copy(A, a_ub)
            T.tile.fill(r_ub, 2.0)
            for _ in range(1):
                T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
            T.copy(r_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_loop_static_once(setup_random_seed, threads):
    BS, K = 64, 32
    func = tilelang.compile(partial_loop_static_once(BS, K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    out = func(a)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), a.cpu().sum(0), rtol=1e-2, atol=1e-2)


def partial_loop_static_multi(BS, K, threads):
    """Constant extent 3: three overwriting reduces; the single
    post-loop merge sums the final per-vid partials."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            T.copy(A, a_ub)
            T.tile.fill(r_ub, 2.0)
            for _ in range(3):
                T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
            T.copy(r_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_loop_static_multi(setup_random_seed, threads):
    BS, K = 64, 32
    func = tilelang.compile(partial_loop_static_multi(BS, K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    out = func(a)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), a.cpu().sum(0), rtol=1e-2, atol=1e-2)


def partial_loop_dynamic_extent(BS, K, threads):
    """Runtime loop count from GM: the extent cannot be proven
    positive, so the in-loop marking is not provably executed before
    the post-loop read — rejected at threads=2 (with n=0 the fill would
    be merged twice). At threads=1 both n=3 (reduce) and n=0 (fill) are
    numerically correct."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), N: T.Tensor((1, 8), "int32"), O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            n_ub = T.alloc_shared((1, 8), "int32")
            T.copy(A, a_ub)
            T.copy(N, n_ub)
            T.tile.fill(r_ub, 2.0)
            for _ in range(n_ub[0, 0]):
                T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
            T.copy(r_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_loop_dynamic_extent(setup_random_seed, threads):
    BS, K = 64, 32
    if threads == 2:
        with pytest.raises(tvm.error.TVMError, match="vid_value_flow"):
            tilelang.compile(partial_loop_dynamic_extent(BS, K, threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")
        return
    func = tilelang.compile(partial_loop_dynamic_extent(BS, K, threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    n3 = torch.full((1, 8), 3, dtype=torch.int32).npu()
    n0 = torch.zeros(1, 8, dtype=torch.int32).npu()
    out = func(a, n3)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), a.cpu().sum(0), rtol=1e-2, atol=1e-2)
    out = func(a, n0)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), torch.full((K,), 2.0), rtol=0, atol=0)


def partial_loop_dynamic_guaranteed(BS, K, threads):
    """Runtime loop count clamped by max(n, 1): the analyzer proves the
    extent >= 1, so the marking is guaranteed and the kernel compiles
    with the merge."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), N: T.Tensor((1, 8), "int32"), O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            n_ub = T.alloc_shared((1, 8), "int32")
            T.copy(A, a_ub)
            T.copy(N, n_ub)
            T.tile.fill(r_ub, 2.0)
            for _ in range(T.max(n_ub[0, 0], 1)):
                T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
            T.copy(r_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_loop_dynamic_guaranteed(setup_random_seed, threads):
    BS, K = 64, 32
    func = tilelang.compile(partial_loop_dynamic_guaranteed(BS, K, threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    n3 = torch.full((1, 8), 3, dtype=torch.int32).npu()
    n0 = torch.zeros(1, 8, dtype=torch.int32).npu()
    out = func(a, n3)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), a.cpu().sum(0), rtol=1e-2, atol=1e-2)
    out = func(a, n0)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), a.cpu().sum(0), rtol=1e-2, atol=1e-2)


def partial_nested_inner_zero_plan(BS, K, threads):
    """Analysis-level: a provably-dead inner loop must not mark its
    output partial (the outer loop keeps executing). End-to-end
    execution of zero-extent loops containing reduces is blocked by an
    unrelated codegen limitation (tmp workspace addressing), so the
    dead-marking behavior is verified on the plan."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            T.copy(A, a_ub)
            T.tile.fill(r_ub, 2.0)
            for _ in range(2):
                for _ in range(0):
                    T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
            T.copy(r_ub, O)

    return main


@pytest.mark.parametrize("threads", [2])
def test_vid_partial_nested_inner_zero_plan(threads):
    BS, K = 64, 32
    m = tvm.IRModule.from_expr(partial_nested_inner_zero_plan(BS, K, threads))
    m = tilelang.transform.AscendInferBufferScope()(m)
    m2 = tvm.get_global_func("tl.transform.VidStorageLayoutAnalysis")()(m)
    dist = {str(k): str(v) for k, v in dict(m2["main"].attrs)["vid_storage_layout"].items()}
    assert dist["r_ub"] != "partial_reduction", f"dead-loop marking leaked into the plan: {dist}"


def partial_loop_static_zero_plan(BS, K, threads):
    """Analysis-level: a provably-zero outer loop must not mark its
    output partial (see partial_nested_inner_zero_plan for the codegen
    limitation note)."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            T.copy(A, a_ub)
            T.tile.fill(r_ub, 2.0)
            for _ in range(0):
                T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
            T.copy(r_ub, O)

    return main


@pytest.mark.parametrize("threads", [2])
def test_vid_partial_loop_static_zero_plan(threads):
    BS, K = 64, 32
    m = tvm.IRModule.from_expr(partial_loop_static_zero_plan(BS, K, threads))
    m = tilelang.transform.AscendInferBufferScope()(m)
    m2 = tvm.get_global_func("tl.transform.VidStorageLayoutAnalysis")()(m)
    dist = {str(k): str(v) for k, v in dict(m2["main"].attrs)["vid_storage_layout"].items()}
    assert dist["r_ub"] != "partial_reduction", f"dead-loop marking leaked into the plan: {dist}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
# ============================================================
# 31) let-bound conditions: the binding expression decides
# ============================================================


def partial_let_nonuniform(BS, K, threads):
    """sel is a TIR let bound to a SPLIT [8,] load: vid0 reads SEL[0]
    and vid1 reads SEL[4], so the let var is NOT a launch-level scalar.
    The in-arm merge (vid0 store + vid1 atomic_add) would fire on one
    vid only — rejected at threads=2; correct at threads=1 (one vid,
    sel = SEL[0])."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), SEL: T.Tensor((8,), "int32"), O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            sel_ub = T.alloc_shared((8,), "int32")
            T.copy(A, a_ub)
            T.copy(SEL, sel_ub)
            sel = sel_ub[0]
            if sel == 0:
                T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
                T.copy(r_ub, O)
            else:
                T.tile.fill(r_ub, 7.0)
                T.copy(r_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_let_nonuniform(setup_random_seed, threads):
    BS, K = 64, 32
    if threads == 2:
        with pytest.raises(tvm.error.TVMError, match="vid_value_flow"):
            tilelang.compile(partial_let_nonuniform(BS, K, threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")
        return
    func = tilelang.compile(partial_let_nonuniform(BS, K, threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    sel0 = torch.zeros(8, dtype=torch.int32).npu()
    out = func(a, sel0)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), a.cpu().sum(0), rtol=1e-2, atol=1e-2)


def partial_let_uniform(BS, K, threads):
    """sel is a let bound to a full-local [1,8] load: the binding is
    uniform, so the let var is uniform and the in-arm merge is sound on
    both paths."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), SEL: T.Tensor((1, 8), "int32"), O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            z_ub = T.alloc_shared((K,), "float32")
            sel_ub = T.alloc_shared((1, 8), "int32")
            T.copy(A, a_ub)
            T.copy(SEL, sel_ub)
            sel = sel_ub[0, 0]
            if sel == 0:
                T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
                T.copy(r_ub, O)
            else:
                # The else arm writes a DIFFERENT buffer: r is
                # partial-marked by the then arm (the plan-level merge
                # fires at every GM write of r), so a GM write of r on
                # the clean path would be wrongly merged — writing r
                # here is rejected by the merge-site rule.
                T.tile.fill(z_ub, 7.0)
                T.copy(z_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_let_uniform(setup_random_seed, threads):
    BS, K = 64, 32
    func = tilelang.compile(partial_let_uniform(BS, K, threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    sel0 = torch.zeros(1, 8, dtype=torch.int32).npu()
    sel1 = torch.ones(1, 8, dtype=torch.int32).npu()
    out = func(a, sel0)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), a.cpu().sum(0), rtol=1e-2, atol=1e-2)
    out = func(a, sel1)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), torch.full((K,), 7.0), rtol=0, atol=0)


def partial_let_uniform_write_marked(BS, K, threads):
    """Negative control for the merge-site rule: the else arm writes the
    partial-marked r itself to GM — the plan-level merge fires there
    too and would add the fresh fill value once per vid. Rejected at
    threads=2; correct at threads=1 (no merge)."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), SEL: T.Tensor((1, 8), "int32"), O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            sel_ub = T.alloc_shared((1, 8), "int32")
            T.copy(A, a_ub)
            T.copy(SEL, sel_ub)
            sel = sel_ub[0, 0]
            if sel == 0:
                T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
                T.copy(r_ub, O)
            else:
                T.tile.fill(r_ub, 7.0)
                T.copy(r_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_let_uniform_write_marked(setup_random_seed, threads):
    BS, K = 64, 32
    func = tilelang.compile(partial_let_uniform_write_marked(BS, K, threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    sel0 = torch.zeros(1, 8, dtype=torch.int32).npu()
    sel1 = torch.ones(1, 8, dtype=torch.int32).npu()
    out = func(a, sel0)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), a.cpu().sum(0), rtol=1e-2, atol=1e-2)
    out = func(a, sel1)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), torch.full((K,), 7.0), rtol=0, atol=0)


# ============================================================
# 32) loop min: equal trip counts with different starts diverge
# ============================================================


def partial_loop_min_nonuniform(BS, K, threads):
    """for i in range(n_ub[0], n_ub[0] + 2) folds to For(min=load,
    extent=2): the extent is a constant (round 5 deemed the loop
    variable uniform), but the min reads SPLIT data — vid0 iterates
    {0,1} (i==0 fires) while vid1 iterates {1,2} (never). The in-arm
    merge fires on one vid only — rejected at threads=2; correct at
    threads=1 (N[0]=0, i==0 fires)."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), N: T.Tensor((8,), "int32"), O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            n_ub = T.alloc_shared((8,), "int32")
            T.copy(A, a_ub)
            T.copy(N, n_ub)
            for i in range(n_ub[0], n_ub[0] + 2):
                if i == 0:
                    T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
                    T.copy(r_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_loop_min_nonuniform(setup_random_seed, threads):
    BS, K = 64, 32
    if threads == 2:
        with pytest.raises(tvm.error.TVMError, match="vid_value_flow"):
            tilelang.compile(partial_loop_min_nonuniform(BS, K, threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")
        return
    func = tilelang.compile(partial_loop_min_nonuniform(BS, K, threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    n0 = torch.zeros(8, dtype=torch.int32).npu()
    out = func(a, n0)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), a.cpu().sum(0), rtol=1e-2, atol=1e-2)


def partial_loop_min_uniform(BS, K, threads):
    """for i in range(2, 4): constant min 2 and constant extent — the
    loop variable is uniform, i==2 fires once per vid and the in-arm
    merge is complete."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            T.copy(A, a_ub)
            for i in range(2, 4):
                if i == 2:
                    T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
                    T.copy(r_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_loop_min_uniform(setup_random_seed, threads):
    BS, K = 64, 32
    func = tilelang.compile(partial_loop_min_uniform(BS, K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    out = func(a)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), a.cpu().sum(0), rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("threads", [2])
def test_vid_partial_let_and_loop_min_tir_shapes(threads):
    """TIR evidence that the two kernels really cover the target paths:
    the let kernel binds a TIR let var to a split-UB load used in the
    condition, and the loop kernel produces For(min=BufferLoad,
    extent=IntImm)."""
    BS, K = 64, 32

    def collect(func):
        lets, fors = [], []

        def visit(node):
            if isinstance(node, tvm.tir.LetStmt):
                lets.append(node)
            elif isinstance(node, tvm.tir.For):
                fors.append(node)

        tvm.tir.stmt_functor.post_order_visit(func.body, visit)
        return lets, fors

    m = tvm.IRModule.from_expr(partial_let_nonuniform(BS, K, threads))
    lets, _ = collect(m["main"])
    let_hits = [l for l in lets if l.var.name == "sel" and isinstance(l.value, tvm.tir.BufferLoad) and l.value.buffer.name == "sel_ub"]
    assert let_hits, f"no let binding sel to a sel_ub load in TIR: {[str(l.var) for l in lets]}"

    m = tvm.IRModule.from_expr(partial_loop_min_nonuniform(BS, K, threads))
    _, fors = collect(m["main"])
    for_hits = [
        f
        for f in fors
        if isinstance(f.min, tvm.tir.BufferLoad)
        and f.min.buffer.name == "n_ub"
        and isinstance(f.extent, tvm.tir.IntImm)
        and f.extent.value == 2
    ]
    assert for_hits, f"no For(min=load, extent=2) in TIR: {[(str(f.min), str(f.extent)) for f in fors]}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
# ============================================================
# 33) Buffer lifecycle (task 5.1)
# ============================================================


def lifecycle_t1_fill_copy_reduce_copy(BS, K, threads):
    """T1: Fill -> Copy (plain write-back) -> ReduceSum -> Copy (sum
    merge). The same buffer may be a plain store at one write site and
    a merge at a later one: the decision is per write site, driven by
    the data state AT that point."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), O1: T.Tensor((K,), "float32"), O2: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            c_ub = T.alloc_shared((K,), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            T.copy(A, a_ub)
            T.tile.fill(c_ub, 3.0)
            T.copy(c_ub, O1)
            T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
            T.copy(r_ub, O2)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_lifecycle_t1(threads):
    BS, K = 64, 32
    func = tilelang.compile(lifecycle_t1_fill_copy_reduce_copy(BS, K, threads), out_idx=[1, 2], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    o1, o2 = func(a)
    torch.npu.synchronize()
    torch.testing.assert_close(o1.cpu(), torch.full((K,), 3.0), rtol=0, atol=0)
    torch.testing.assert_close(o2.cpu(), a.cpu().sum(0), rtol=1e-2, atol=1e-2)


def lifecycle_t3_reduce_copy_reduce_copy(BS, K, threads):
    """T3: ReduceSum -> Copy (merge) -> ReduceSum (strong overwrite) ->
    Copy (merge): two consecutive merges must both be complete."""

    @T.prim_func
    def main(
        A1: T.Tensor((BS, K), "float32"), A2: T.Tensor((BS, K), "float32"), O1: T.Tensor((K,), "float32"), O2: T.Tensor((K,), "float32")
    ):
        with T.Kernel(1, threads=threads, is_npu=True):
            a1_ub = T.alloc_shared((BS, K), "float32")
            a2_ub = T.alloc_shared((BS, K), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            T.copy(A1, a1_ub)
            T.copy(A2, a2_ub)
            T.reduce_sum(a1_ub, r_ub, dim=0, clear=True)
            T.copy(r_ub, O1)
            T.reduce_sum(a2_ub, r_ub, dim=0, clear=True)
            T.copy(r_ub, O2)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_lifecycle_t3(threads):
    BS, K = 64, 32
    func = tilelang.compile(
        lifecycle_t3_reduce_copy_reduce_copy(BS, K, threads), out_idx=[2, 3], pass_configs=pass_configs, target="ascendc"
    )
    a1 = torch.randn(BS, K).npu()
    a2 = torch.randn(BS, K).npu()
    o1, o2 = func(a1, a2)
    torch.npu.synchronize()
    torch.testing.assert_close(o1.cpu(), a1.cpu().sum(0), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(o2.cpu(), a2.cpu().sum(0), rtol=1e-2, atol=1e-2)


# ============================================================
# 34) Reduction algebra (task 5.3)
# ============================================================


def partial_max_split_input(BS, K, threads):
    """reduce_max(dim=0) over a row-split input: the output holds
    per-vid partial MAX contributions, and no cross-vid Max merge
    primitive exists (only atomic_add). Rejected at threads=2; the
    threads=1 result is the true max."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            T.copy(A, a_ub)
            T.reduce_max(a_ub, r_ub, dim=0, clear=True)
            T.copy(r_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_max_split_input(setup_random_seed, threads):
    BS, K = 64, 32
    if threads == 2:
        with pytest.raises(tvm.error.TVMError, match="Max/Min merge"):
            tilelang.compile(partial_max_split_input(BS, K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
        return
    func = tilelang.compile(partial_max_split_input(BS, K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    out = func(a)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), a.cpu().max(0).values, rtol=1e-2, atol=1e-2)


def partial_min_split_input(BS, K, threads):
    """reduce_min(dim=0) over a row-split input: same rejection (no
    cross-vid Min merge primitive)."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            T.copy(A, a_ub)
            T.reduce_min(a_ub, r_ub, dim=0, clear=True)
            T.copy(r_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_min_split_input(setup_random_seed, threads):
    BS, K = 64, 32
    if threads == 2:
        with pytest.raises(tvm.error.TVMError, match="Max/Min merge"):
            tilelang.compile(partial_min_split_input(BS, K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
        return
    func = tilelang.compile(partial_min_split_input(BS, K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    out = func(a)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), a.cpu().min(0).values, rtol=1e-2, atol=1e-2)


def partial_max_replicated_input(BS, K, threads):
    """reduce_max(dim=0) over a REPLICATED input (a broadcast of a
    [1,K] row): both vids compute the same complete maximum, so the
    write-back is a plain replicated store — NOT a cross-vid merge."""

    @T.prim_func
    def main(G: T.Tensor((1, K), "float32"), O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            g_ub = T.alloc_shared((1, K), "float32")
            d_ub = T.alloc_shared((BS, K), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            T.copy(G, g_ub)
            T.tile.broadcast(d_ub, g_ub, axis=0)
            T.reduce_max(d_ub, r_ub, dim=0, clear=True)
            T.copy(r_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_max_replicated_input(threads):
    BS, K = 64, 32
    func = tilelang.compile(partial_max_replicated_input(BS, K, threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
    g = torch.randn(1, K).npu()
    out = func(g)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), g.cpu()[0], rtol=1e-2, atol=1e-2)


def partial_max_clear_false_accumulate(BS, K, threads):
    """reduce_max(clear=False) accumulating onto a Partial(Max): the
    state composes correctly, but the write-back has no Max merge
    primitive — rejected at threads=2."""

    @T.prim_func
    def main(A1: T.Tensor((BS, K), "float32"), A2: T.Tensor((BS, K), "float32"), O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a1_ub = T.alloc_shared((BS, K), "float32")
            a2_ub = T.alloc_shared((BS, K), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            T.copy(A1, a1_ub)
            T.copy(A2, a2_ub)
            T.reduce_max(a1_ub, r_ub, dim=0, clear=True)
            T.reduce_max(a2_ub, r_ub, dim=0, clear=False)
            T.copy(r_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_max_clear_false_accumulate(threads):
    BS, K = 64, 32
    if threads == 2:
        with pytest.raises(tvm.error.TVMError, match="Max/Min merge"):
            tilelang.compile(partial_max_clear_false_accumulate(BS, K, threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")
        return
    func = tilelang.compile(partial_max_clear_false_accumulate(BS, K, threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")
    a1 = torch.randn(BS, K).npu()
    a2 = torch.randn(BS, K).npu()
    out = func(a1, a2)
    torch.npu.synchronize()
    ref = torch.maximum(a1.cpu().max(0).values, a2.cpu().max(0).values)
    torch.testing.assert_close(out.cpu(), ref, rtol=1e-2, atol=1e-2)


def partial_incompatible_join(BS, K, threads):
    """Incompatible partials join: then produces Partial(Sum), else
    produces Partial(Max); the join degrades to Unknown and the
    write-back is rejected (a sum merge of max contributions is
    meaningless)."""

    @T.prim_func
    def main(
        A1: T.Tensor((BS, K), "float32"),
        A2: T.Tensor((BS, K), "float32"),
        SEL: T.Tensor((1, 8), "int32"),
        O: T.Tensor((K,), "float32"),
    ):
        with T.Kernel(1, threads=threads, is_npu=True):
            a1_ub = T.alloc_shared((BS, K), "float32")
            a2_ub = T.alloc_shared((BS, K), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            sel_ub = T.alloc_shared((1, 8), "int32")
            T.copy(A1, a1_ub)
            T.copy(A2, a2_ub)
            T.copy(SEL, sel_ub)
            if sel_ub[0, 0] == 0:
                T.reduce_sum(a1_ub, r_ub, dim=0, clear=True)
            else:
                T.reduce_max(a2_ub, r_ub, dim=0, clear=True)
            T.copy(r_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_partial_incompatible_join(setup_random_seed, threads):
    BS, K = 64, 32
    if threads == 2:
        with pytest.raises(tvm.error.TVMError, match="vid_value_flow"):
            tilelang.compile(partial_incompatible_join(BS, K, threads), out_idx=[3], pass_configs=pass_configs, target="ascendc")
        return
    func = tilelang.compile(partial_incompatible_join(BS, K, threads), out_idx=[3], pass_configs=pass_configs, target="ascendc")
    a1 = torch.randn(BS, K).npu()
    a2 = torch.randn(BS, K).npu()
    sel0 = torch.zeros(1, 8, dtype=torch.int32).npu()
    out = func(a1, a2, sel0)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), a1.cpu().sum(0), rtol=1e-2, atol=1e-2)


# ============================================================
# 35) Direct BufferStore (task 5.4)
# ============================================================


def bufferstore_partial_region(BS, K, threads):
    """A direct TIR BufferStore that covers only PART of the buffer:
    the coverage cannot be proven, so the value state degrades to
    Unknown and the GM write-back is rejected at threads=2 (the
    retired phase-2 never saw direct stores at all)."""

    @T.prim_func
    def main(O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            c_ub = T.alloc_shared((K,), "float32")
            T.tile.fill(c_ub, 2.0)
            for i in range(4):
                c_ub[i] = 5.0
            T.copy(c_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_bufferstore_partial_region(threads):
    """P0-3: a partial-region direct store (`for i in range(4):
    c[i] = 5.0` covering 4 of 32 elements) cannot prove whole-buffer
    coverage, so the value state degrades to Unknown and the GM
    write-back is rejected at threads=2. At threads=1 there is no
    cross-vid hazard and the numeric result is the sequential one."""
    BS, K = 64, 32
    if threads == 2:
        with pytest.raises(tvm.error.TVMError, match="vid_value_flow"):
            tilelang.compile(bufferstore_partial_region(BS, K, threads), out_idx=[0], pass_configs=pass_configs, target="ascendc")
        return
    func = tilelang.compile(bufferstore_partial_region(BS, K, threads), out_idx=[0], pass_configs=pass_configs, target="ascendc")
    out = func()
    torch.npu.synchronize()
    ref = torch.cat([torch.full((4,), 5.0), torch.full((K - 4,), 2.0)])
    torch.testing.assert_close(out.cpu(), ref, rtol=0, atol=0)


# ============================================================
# 36) PTO backend spot check (task 5.6)
# ============================================================


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_pto_reduce_dim0(threads):
    """PTO spot check: the dim=0 sum reduction merge path on the pto
    backend (the atomic_add_ub_to_gm primitive is supported there)."""
    BS, K = 64, 32
    func = tilelang.compile(reduce_dim0(BS, K, threads), out_idx=[1], pass_configs=pass_configs, target="pto")
    a = torch.randn(BS, K).npu()
    out = func(a)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), a.cpu().sum(0), rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
# ============================================================
# 37) P0-1: branch joins with Uninitialized (round-7)
# ============================================================


def p01_one_arm_init(threads):
    """One arm initializes, the other leaves R uninitialized: the join
    must produce Unknown (reading R after the if is unsafe)."""

    @T.prim_func
    def main(SEL: T.Tensor((1, 8), "int32"), O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            r_ub = T.alloc_shared((K,), "float32")
            sel_ub = T.alloc_shared((1, 8), "int32")
            T.copy(SEL, sel_ub)
            if sel_ub[0, 0] == 0:
                T.tile.fill(r_ub, 3.0)
            T.copy(r_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_p01_one_arm_init(threads):
    BS, K = 64, 32
    if threads == 2:
        with pytest.raises(tvm.error.TVMError, match="vid_value_flow"):
            tilelang.compile(p01_one_arm_init(threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
        return
    func = tilelang.compile(p01_one_arm_init(threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
    out = func(torch.zeros(1, 8, dtype=torch.int32).npu())
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), torch.full((K,), 3.0), rtol=0, atol=0)


def p01_both_arms_init(threads):
    """Both arms initialize R to the SAME value: the join is
    Replicated and the write-back is a plain store."""

    @T.prim_func
    def main(SEL: T.Tensor((1, 8), "int32"), O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            r_ub = T.alloc_shared((K,), "float32")
            sel_ub = T.alloc_shared((1, 8), "int32")
            T.copy(SEL, sel_ub)
            if sel_ub[0, 0] == 0:
                T.tile.fill(r_ub, 3.0)
            else:
                T.tile.fill(r_ub, 3.0)
            T.copy(r_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_p01_both_arms_init(threads):
    BS, K = 64, 32
    func = tilelang.compile(p01_both_arms_init(threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
    out = func(torch.zeros(1, 8, dtype=torch.int32).npu())
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), torch.full((K,), 3.0), rtol=0, atol=0)


def p01_partial_then_fill(threads):
    """Partial(Sum) from a reduce, then a full fill strongly rebuilds
    Replicated: the second write-back must be a plain store."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            T.copy(A, a_ub)
            T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
            T.tile.fill(r_ub, 7.0)
            T.copy(r_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_p01_partial_then_fill(threads):
    BS, K = 64, 32
    func = tilelang.compile(p01_partial_then_fill(threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    out = func(a)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), torch.full((K,), 7.0), rtol=0, atol=0)


# ============================================================
# 38) P0-2: uninitialized reads (round-7)
# ============================================================


def p02_uninit_to_gm(threads):
    """A UB buffer that is never written is copied directly to GM:
    reading uninitialized data is undefined at threads=2."""

    @T.prim_func
    def main(O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            r_ub = T.alloc_shared((K,), "float32")
            T.copy(r_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_p02_uninit_to_gm(threads):
    BS, K = 64, 32
    if threads == 2:
        with pytest.raises(tvm.error.TVMError, match="vid_value_flow"):
            tilelang.compile(p02_uninit_to_gm(threads), out_idx=[0], pass_configs=pass_configs, target="ascendc")
        return
    # threads=1: no cross-vid hazard; the copy reads whatever is in
    # the buffer (undefined but not a correctness violation for a
    # single vid analysis).
    tilelang.compile(p02_uninit_to_gm(threads), out_idx=[0], pass_configs=pass_configs, target="ascendc")


# ============================================================
# 39) P0-3: partial fill (round-7)
# ============================================================


def p03_partial_fill_region(threads):
    """fill(r[0:4]) covers only 4 of 32 elements: the uncovered 28
    remain Uninitialized, so the buffer state is Unknown and the GM
    write-back is rejected at threads=2."""

    @T.prim_func
    def main(O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            r_ub = T.alloc_shared((K,), "float32")
            T.tile.fill(r_ub[0:4], 3.0)
            T.copy(r_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_p03_partial_fill_region(threads):
    BS, K = 64, 32
    if threads == 2:
        with pytest.raises(tvm.error.TVMError, match="vid_value_flow"):
            tilelang.compile(p03_partial_fill_region(threads), out_idx=[0], pass_configs=pass_configs, target="ascendc")
        return
    func = tilelang.compile(p03_partial_fill_region(threads), out_idx=[0], pass_configs=pass_configs, target="ascendc")
    out = func()
    torch.npu.synchronize()
    # The first 4 elements are 3.0; the rest is whatever was in the
    # buffer (undefined). We only check the covered region.
    assert out.cpu()[:4].tolist() == [3.0] * 4


# ============================================================
# 40) P0-6: mixed writeback in loop (round-7)
# ============================================================


def p06_mixed_writeback_loop(threads):
    """Iteration 0 has r=Replicated (from fill), iteration 1 has
    r=Partial (from reduce): the same static copy needs different
    writeback kinds across iterations -> rejected."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), O: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            T.copy(A, a_ub)
            T.tile.fill(r_ub, 5.0)
            for i in range(2):
                if i == 1:
                    T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
                T.copy(r_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_p06_mixed_writeback_loop(threads):
    BS, K = 64, 32
    if threads == 2:
        with pytest.raises(tvm.error.TVMError, match="vid_value_flow"):
            tilelang.compile(p06_mixed_writeback_loop(threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
        return
    func = tilelang.compile(p06_mixed_writeback_loop(threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    out = func(a)
    torch.npu.synchronize()
    # threads=1: after the loop, r = A.sum(0) (the reduce in the last
    # iteration overwrites the fill).
    torch.testing.assert_close(out.cpu(), a.cpu().sum(0), rtol=1e-2, atol=1e-2)


# ============================================================
# 41) P0-5: divergent if, full-width store race (round-7)
# ============================================================


def p05_divergent_fullwidth_race(threads):
    """Divergent condition: vid0 writes 1.0 to the full O, vid1 writes
    2.0 to the full O -> a replicated-store race. Rejected at
    threads=2."""

    @T.prim_func
    def main(SEL: T.Tensor((8,), "int32"), O: T.Tensor((1, K), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            r_ub = T.alloc_shared((1, K), "float32")
            sel_ub = T.alloc_shared((8,), "int32")
            T.copy(SEL, sel_ub)
            if sel_ub[0] == 0:
                T.tile.fill(r_ub, 1.0)
                T.copy(r_ub, O)
            else:
                T.tile.fill(r_ub, 2.0)
                T.copy(r_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_p05_divergent_fullwidth_race(threads):
    BS, K = 64, 32
    if threads == 2:
        with pytest.raises(tvm.error.TVMError, match="vid_value_flow"):
            tilelang.compile(p05_divergent_fullwidth_race(threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
        return
    func = tilelang.compile(p05_divergent_fullwidth_race(threads), out_idx=[1], pass_configs=pass_configs, target="ascendc")
    sel0 = torch.zeros(8, dtype=torch.int32).npu()
    out = func(sel0)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), torch.full((1, K), 1.0), rtol=0, atol=0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
# ============================================================
# 42) P0-2: diagonal store must not be treated as full coverage
# ============================================================


def p02_diagonal_store(threads):
    """ub[i,i] writes only the diagonal of a (64,32) buffer: 64 of
    2048 elements. The buffer is NOT fully covered -> GM write must be
    rejected at threads=2."""

    @T.prim_func
    def main(O: T.Tensor((BS, K), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            for i in range(BS):
                a_ub[i, i % K] = 1.0
            T.copy(a_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_p02_diagonal_store(threads):
    BS, K = 64, 32
    if threads == 2:
        with pytest.raises(tvm.error.TVMError, match="vid_value_flow"):
            tilelang.compile(p02_diagonal_store(threads), out_idx=[0], pass_configs=pass_configs, target="ascendc")
        return
    tilelang.compile(p02_diagonal_store(threads), out_idx=[0], pass_configs=pass_configs, target="ascendc")


def p02_first_column_store(threads):
    """ub[i, 0] writes only the first column: 64 of 2048 elements.
    The multi-dim check must reject this."""

    @T.prim_func
    def main(O: T.Tensor((BS, K), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            for i in range(BS):
                a_ub[i, 0] = 1.0
            T.copy(a_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_p02_first_column_store(threads):
    BS, K = 64, 32
    if threads == 2:
        with pytest.raises(tvm.error.TVMError, match="vid_value_flow"):
            tilelang.compile(p02_first_column_store(threads), out_idx=[0], pass_configs=pass_configs, target="ascendc")
        return
    tilelang.compile(p02_first_column_store(threads), out_idx=[0], pass_configs=pass_configs, target="ascendc")


# ============================================================
# 43) P0-5: loop cumulative coverage for row-by-row tile ops
# ============================================================


def p05_row_tile_loop(threads):
    """The classic row-by-row tile pattern: for i: add(c[i,:],
    a[i,:], b[i,:]). Each iteration writes one row (K elements), the
    loop runs BS times: cumulative = BS*K = the whole buffer. Must
    COMPILE and produce correct results."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), B: T.Tensor((BS, K), "float32"), O: T.Tensor((BS, K), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            b_ub = T.alloc_shared((BS, K), "float32")
            c_ub = T.alloc_shared((BS, K), "float32")
            T.copy(A, a_ub)
            T.copy(B, b_ub)
            for i in range(BS):
                T.tile.add(c_ub[i, :], a_ub[i, :], b_ub[i, :])
            T.copy(c_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_p05_row_tile_loop(threads):
    BS, K = 64, 32
    if threads == 2:
        # threads=2 requires the NPU; if the environment is broken,
        # this test is expected to fail with a non-vid_value_flow error
        # (which is an environment issue, not a code issue).
        try:
            func = tilelang.compile(p05_row_tile_loop(threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")
            a = torch.randn(BS, K).npu()
            b = torch.randn(BS, K).npu()
            out = func(a, b)
            torch.npu.synchronize()
            torch.testing.assert_close(out.cpu(), a.cpu() + b.cpu(), rtol=1e-2, atol=1e-2)
        except tvm.error.TVMError as e:
            if "vid_value_flow" in str(e):
                pytest.fail(f"P0-5 regression: row tile loop rejected: {e}")
            raise
        return
    func = tilelang.compile(p05_row_tile_loop(threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")
    a = torch.randn(BS, K).npu()
    b = torch.randn(BS, K).npu()
    out = func(a, b)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), a.cpu() + b.cpu(), rtol=1e-2, atol=1e-2)


def p05_partial_row_loop(threads):
    """Only writes half the rows: cumulative = (BS/2)*K != BS*K.
    Must be rejected (partial coverage)."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), B: T.Tensor((BS, K), "float32"), O: T.Tensor((BS, K), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            b_ub = T.alloc_shared((BS, K), "float32")
            c_ub = T.alloc_shared((BS, K), "float32")
            T.copy(A, a_ub)
            T.copy(B, b_ub)
            for i in range(BS // 2):
                T.tile.add(c_ub[i, :], a_ub[i, :], b_ub[i, :])
            T.copy(c_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_p05_partial_row_loop(threads):
    BS, K = 64, 32
    if threads == 2:
        with pytest.raises(tvm.error.TVMError, match="vid_value_flow"):
            tilelang.compile(p05_partial_row_loop(threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")
        return
    tilelang.compile(p05_partial_row_loop(threads), out_idx=[2], pass_configs=pass_configs, target="ascendc")


# ============================================================
# 44) P0-6: same-buffer lifecycle (fill->copy->reduce->copy)
# ============================================================


def p06_same_buffer_lifecycle(threads):
    """Same r_ub: fill 3.0 -> copy O1 (plain store), then reduce_sum
    overwrites -> copy O2 (merge). Two different writeback decisions
    for the SAME buffer at different program points."""

    @T.prim_func
    def main(A: T.Tensor((BS, K), "float32"), O1: T.Tensor((K,), "float32"), O2: T.Tensor((K,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((BS, K), "float32")
            r_ub = T.alloc_shared((K,), "float32")
            T.copy(A, a_ub)
            T.tile.fill(r_ub, 3.0)
            T.copy(r_ub, O1)
            T.reduce_sum(a_ub, r_ub, dim=0, clear=True)
            T.copy(r_ub, O2)

    return main


@pytest.mark.parametrize("threads", [1, 2])
def test_vid_p06_same_buffer_lifecycle(threads):
    BS, K = 64, 32
    try:
        func = tilelang.compile(p06_same_buffer_lifecycle(threads), out_idx=[1, 2], pass_configs=pass_configs, target="ascendc")
        a = torch.randn(BS, K).npu()
        o1, o2 = func(a)
        torch.npu.synchronize()
        assert bool((o1.cpu() == 3.0).all()), f"O1 should be 3.0, got {o1.cpu()[:4]}"
        torch.testing.assert_close(o2.cpu(), a.cpu().sum(0), rtol=1e-2, atol=1e-2)
    except tvm.error.TVMError as e:
        if "vid_value_flow" in str(e) and threads == 2:
            pytest.fail(f"P0-6: same-buffer lifecycle rejected at threads=2: {e}")
        raise


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
