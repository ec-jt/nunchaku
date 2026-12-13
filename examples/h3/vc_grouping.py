"""Deterministic Lloyd grouping: fused assignment and fixed-order centroid sums."""

from collections import OrderedDict

import torch
import triton
import triton.language as tl


@triton.jit
def _assign(
    X, CENTERS, LABELS, FULL: tl.constexpr, START: tl.constexpr, N: tl.constexpr, K: tl.constexpr, D: tl.constexpr
):
    bh, tile = tl.program_id(0), tl.program_id(1)
    rows = tile * 32 + tl.arange(0, 32)
    channels = tl.arange(0, D)
    x = tl.load(X + (bh * FULL + START + rows[:, None]) * D + channels[None, :], rows[:, None] < N, 0).to(tl.float32)
    best = tl.full((32,), float("inf"), tl.float32)
    label = tl.full((32,), 0, tl.int32)
    for first in range(tl.cdiv(K, 32)):
        centers = first * 32 + tl.arange(0, 32)
        c = tl.load(CENTERS + (bh * K + centers[None, :]) * D + channels[:, None], centers[None, :] < K, 0)
        score = tl.sum(c * c, axis=0)[None, :] - 2 * tl.dot(x, c, input_precision="tf32x3")
        score = tl.where(centers[None, :] < K, score, float("inf"))
        minimum = tl.min(score, axis=1)
        selected = tl.min(tl.where(score == minimum[:, None], centers[None, :], 2147483647), axis=1)
        label = tl.where(minimum < best, selected, label)
        best = tl.minimum(minimum, best)
    tl.store(LABELS + bh * N + rows, label, rows < N)


@triton.jit
def _partial_centers(
    X,
    LABELS,
    PARTIAL,
    COUNTS,
    FULL: tl.constexpr,
    START: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    KP: tl.constexpr,
    D: tl.constexpr,
    CHUNKS: tl.constexpr,
):
    bh, chunk, group = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    rows = chunk * 256 + tl.arange(0, 256)
    channels = tl.arange(0, D)
    cluster = group * 32 + tl.arange(0, 32)
    labels = tl.load(LABELS + bh * N + rows, rows < N, -1)
    membership = (labels[None, :] == cluster[:, None]) & (rows[None, :] < N)
    values = tl.load(X + (bh * FULL + START + rows[:, None]) * D + channels[None, :], rows[:, None] < N, 0)
    sums = tl.dot(membership.to(X.dtype.element_ty), values)
    tl.store(PARTIAL + ((bh * CHUNKS + chunk) * KP + cluster[:, None]) * D + channels[None, :], sums)
    tl.store(COUNTS + (bh * CHUNKS + chunk) * KP + cluster, tl.sum(membership.to(tl.int32), axis=1))


@triton.jit
def _finish_centers(
    PARTIAL, COUNTS, CENTERS, K: tl.constexpr, KP: tl.constexpr, D: tl.constexpr, CHUNKS: tl.constexpr, CP: tl.constexpr
):
    bh, cluster = tl.program_id(0), tl.program_id(1)
    chunk = tl.arange(0, CP)
    channels = tl.arange(0, D)
    values = tl.load(
        PARTIAL + ((bh * CHUNKS + chunk[:, None]) * KP + cluster) * D + channels[None, :], chunk[:, None] < CHUNKS, 0
    )
    count = tl.sum(tl.load(COUNTS + (bh * CHUNKS + chunk) * KP + cluster, chunk < CHUNKS, 0), axis=0)
    mean = tl.sum(values, axis=0) / tl.maximum(count, 1)
    old = tl.load(CENTERS + (bh * K + cluster) * D + channels)
    tl.store(CENTERS + (bh * K + cluster) * D + channels, tl.where(count > 0, mean, old))


@torch.no_grad()
def video_permutation(values, start, stop, iterations=10):
    if values.ndim != 4 or values.shape[-1] != 128 or not values.is_contiguous():
        raise ValueError("Expected contiguous BHND values with dimension 128")
    b, h, full, d = values.shape
    if not 0 <= start < stop <= full or iterations < 1:
        raise ValueError("Invalid video grouping range or iteration count")
    n, heads = stop - start, b * h
    clusters = max(1, n // 512)
    kp, chunks = triton.cdiv(clusters, 32) * 32, triton.cdiv(n, 256)
    ids = torch.linspace(start, stop - 1, clusters, device=values.device).round().long()
    centers = values.reshape(heads, full, d)[:, ids].float().contiguous()
    labels = torch.empty(heads, n, device=values.device, dtype=torch.int32)
    partial = torch.empty(heads, chunks, kp, d, device=values.device, dtype=torch.float32)
    counts = torch.empty(heads, chunks, kp, device=values.device, dtype=torch.int32)
    for _ in range(iterations):
        _assign[(heads, triton.cdiv(n, 32))](values, centers, labels, full, start, n, clusters, d)
        _partial_centers[(heads, chunks, kp // 32)](
            values, labels, partial, counts, full, start, n, clusters, kp, d, chunks, num_warps=8
        )
        _finish_centers[(heads, clusters)](
            partial, counts, centers, clusters, kp, d, chunks, triton.next_power_of_2(chunks), num_warps=8
        )
    order = torch.arange(full, device=values.device).expand(heads, full).clone()
    order[:, start:stop] = labels.argsort(dim=-1, stable=True) + start
    return order.reshape(b, h, full)


_graphs = OrderedDict()


@torch.no_grad()
def graph_permutation(values, start, stop, iterations=10):
    """Replay the same deterministic kernels, retaining no caller-owned output.

    The returned clone is essential: each attention module caches its own
    permutation across steps, while this graph is shared across head chunks.
    """
    key = (tuple(values.shape), values.dtype, values.device, start, stop, iterations)
    if key not in _graphs:
        static = torch.empty_like(values)
        static.copy_(values)
        stream = torch.cuda.Stream(device=values.device)
        stream.wait_stream(torch.cuda.current_stream(values.device))
        with torch.cuda.stream(stream):
            video_permutation(static, start, stop, iterations)
        torch.cuda.current_stream(values.device).wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
            output = video_permutation(static, start, stop, iterations)
        _graphs[key] = (static, graph, output)
        if len(_graphs) > 2:
            _graphs.popitem(last=False)
    _graphs.move_to_end(key)
    static, graph, output = _graphs[key]
    static.copy_(values)
    graph.replay()
    return output.clone()
