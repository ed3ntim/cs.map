# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""DXT1/DXT5 textures: the only formats Blender keeps compressed on the GPU.

BC7, which most game textures use, takes 4 bytes per pixel there, DXT1 half
a byte and DXT5 one. Colors are fitted in the space they are stored in.
"""

import struct

import numpy as np

CHUNK = 65536           # blocks fitted at once
SAMPLE = 4096           # blocks that tell how well a texture fits


def _flat_table(bits):
    """(high, low) endpoint per 8 bit value whose 2/3 + 1/3 mix comes closest."""
    top = (1 << bits) - 1
    v = np.arange(top + 1)
    full = (v << (8 - bits) | v >> (2 * bits - 8)).astype(np.float32)
    mix = (2.0 * full[:, None] + full[None, :]) / 3.0
    spread = np.abs(full[:, None] - full[None, :]) * 0.03      # hardware mixes wide pairs less exactly
    best = np.array([np.argmin(np.abs(mix - x) + spread) for x in range(256)])
    return np.stack([best // (top + 1), best % (top + 1)], axis=1)


_FLAT = None


def _flat(values):
    """Endpoints (n, 2, 3) in 5:6:5 for blocks of one color."""
    global _FLAT
    if _FLAT is None:
        _FLAT = _flat_table(5), _flat_table(6)
    return np.stack([_FLAT[k][values[:, c]] for c, k in enumerate((0, 1, 0))], axis=2)


def _expand(ends):
    """5:6:5 endpoints as 0..255."""
    e = ends.astype(np.int32)
    return np.stack([e[..., 0] << 3 | e[..., 0] >> 2, e[..., 1] << 2 | e[..., 1] >> 4,
                     e[..., 2] << 3 | e[..., 2] >> 2], axis=-1).astype(np.float32)


_STEPS = np.array([31.0, 63.0, 31.0], np.float32)


def _quantize(ends):
    return np.clip(np.rint(ends * _STEPS / 255.0), 0, _STEPS).astype(np.int32)


def _choose(px, ends):
    """Steps 0..3 from the second to the first endpoint per pixel, and the block errors."""
    e = _expand(ends)
    way = e[:, 0] - e[:, 1]
    size = np.maximum((way * way).sum(axis=1), 1e-6)
    t = ((px - e[:, 1:2]) @ way[:, :, None])[:, :, 0] / size[:, None]
    step = np.clip(np.rint(t * 3.0), 0, 3)
    miss = e[:, 1:2] + way[:, None] * (step / 3.0)[:, :, None] - px
    return step, np.einsum("nkc,nkc->n", miss, miss)


def _refit(px, step):
    """Least squares endpoints for given steps."""
    a = step / 3.0
    b = 1.0 - a
    aa, bb, ab = (a * a).sum(1), (b * b).sum(1), (a * b).sum(1)
    det = aa * bb - ab * ab
    good = det > 1e-3
    det = np.where(good, det, 1.0)
    pa, pb = np.einsum("nk,nkc->nc", a, px), np.einsum("nk,nkc->nc", b, px)
    high = (pa * bb[:, None] - pb * ab[:, None]) / det[:, None]
    low = (pb * aa[:, None] - pa * ab[:, None]) / det[:, None]
    return np.clip(np.stack([high, low], axis=1), 0.0, 255.0), good


def _colors(blocks):
    """(n, 16, 3) uint8 -> (n, 8) bytes of DXT1 blocks without transparency, and their errors."""
    px = blocks.astype(np.float32)
    mean = px.mean(axis=1, keepdims=True)
    off = px - mean
    cov = np.einsum("nki,nkj->nij", off, off)
    rows = np.arange(len(px))
    axis = cov[rows, np.argmax(np.einsum("nii->ni", cov), axis=1)]
    for _ in range(4):
        axis = axis / np.maximum(np.abs(axis).max(axis=1, keepdims=True), 1e-6)
        axis = np.einsum("nij,nj->ni", cov, axis)
    axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-6)
    t = np.einsum("nkc,nc->nk", off, axis)
    ends = np.stack([mean[:, 0] + axis * t.max(1, keepdims=True), mean[:, 0] + axis * t.min(1, keepdims=True)], axis=1)
    best = _quantize(np.clip(ends, 0.0, 255.0))
    step, error = _choose(px, best)
    for _ in range(2):
        ends, good = _refit(px, step)
        new = _quantize(ends)
        s, e = _choose(px, new)
        better = good & (e < error)
        best[better], step[better], error[better] = new[better], s[better], e[better]
    # nearly one color: the mix of two endpoints comes closer than any endpoint
    even = np.rint(mean[:, 0]).astype(np.int32)
    new = _flat(even)
    s, e = _choose(px, new)
    better = e < error
    best[better], step[better], error[better] = new[better], s[better], e[better]

    code = best[..., 0] << 11 | best[..., 1] << 5 | best[..., 2]
    swap = code[:, 0] < code[:, 1]
    code[swap] = code[swap][:, ::-1]
    step[swap] = 3.0 - step[swap]
    step[code[:, 0] == code[:, 1]] = 3.0            # equal endpoints: only the first index is safe
    index = np.array([1, 3, 2, 0], np.uint32)[step.astype(np.int32)]
    bits = (index << (2 * np.arange(16, dtype=np.uint32))).sum(axis=1, dtype=np.uint32)
    out = np.empty((len(px), 2), "<u4")
    out[:, 0] = code[:, 0] | code[:, 1] << 16
    out[:, 1] = bits
    return out.view(np.uint8), error


def _alpha(values):
    """(n, 16) uint8 -> (n, 8) bytes of DXT5 alpha blocks."""
    v = values.astype(np.float32)
    high, low = values.max(axis=1), values.min(axis=1)
    size = np.maximum(high.astype(np.float32) - low, 1.0)
    step = np.rint((v - low[:, None]) / size[:, None] * 7.0).astype(np.int32)
    index = np.array([1, 7, 6, 5, 4, 3, 2, 0], np.uint64)[step]
    index[high == low] = 0
    bits = (index << (3 * np.arange(16, dtype=np.uint64))).sum(axis=1, dtype=np.uint64)
    return (high.astype("<u8") | low.astype("<u8") << np.uint64(8) | bits << np.uint64(16)).view(np.uint8).reshape(-1, 8)


def _blocks(px):
    h, w, c = px.shape
    return px.reshape(h // 4, 4, w // 4, 4, c).swapaxes(1, 2).reshape(-1, 16, c)


def encode(px, alpha=False):
    """DXT1 (or DXT5 with alpha) blocks of (h, w, 4) uint8 pixels, first row on top."""
    h, w = px.shape[:2]
    if h % 4 or w % 4:
        px = np.pad(px, ((0, -h % 4), (0, -w % 4), (0, 0)), "edge")
    blocks = _blocks(px)
    parts = []
    for k in range(0, len(blocks), CHUNK):
        b = blocks[k:k + CHUNK]
        color = _colors(b[:, :, :3])[0]
        parts.append(np.concatenate([_alpha(b[:, :, 3]), color], axis=1) if alpha else color)
    return np.concatenate(parts).tobytes()


def quality(px):
    """Signal to noise ratio (dB) the colors of (h, w, 4) pixels would keep."""
    h, w = px.shape[:2]
    blocks = _blocks(px[:h // 4 * 4, :w // 4 * 4, :3])
    error = _colors(blocks[::max(1, len(blocks) // SAMPLE)])[1].mean() / 48.0
    return 10.0 * np.log10(255.0 ** 2 / max(error, 1e-6))


def _half(px, srgb):
    """Next smaller mip. Colors are averaged as light (gamma 2 is close enough)."""
    h, w = px.shape[:2]
    if h == 1 or w == 1:
        px = np.repeat(px, 2, axis=0) if h == 1 else np.repeat(px, 2, axis=1)
        h, w = px.shape[:2]
    f = px.astype(np.float32)
    if srgb:
        f[:, :, :3] **= 2
    f = (f[::2, ::2] + f[1::2, ::2] + f[::2, 1::2] + f[1::2, 1::2]) / 4.0
    if srgb:
        f[:, :, :3] **= 0.5
    return np.rint(f).astype(np.uint8)


def dds(px, srgb):
    """DDS file with all mips for (h, w, 4) uint8 pixels, first row on top."""
    h, w = px.shape[:2]
    alpha = bool((px[:, :, 3] < 255).any())
    data = [encode(px, alpha)]
    while max(px.shape[:2]) > 1:
        px = _half(px, srgb)
        data.append(encode(px, alpha))
    head = struct.pack("<4sIIIIIII", b"DDS ", 124, 0xA1007, h, w, len(data[0]), 0, len(data)) + b"\0" * 44
    head += struct.pack("<II4sIIIII", 32, 4, b"DXT5" if alpha else b"DXT1", 0, 0, 0, 0, 0)
    return head + struct.pack("<IIIII", 0x401008, 0, 0, 0, 0) + b"".join(data)
