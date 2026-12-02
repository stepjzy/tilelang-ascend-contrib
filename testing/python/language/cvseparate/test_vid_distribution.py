"""Tests for the VID distribution architecture (issue #2035).

Covers the unified VidDistributionAnalysis -> InjectTmpBuffer ->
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
