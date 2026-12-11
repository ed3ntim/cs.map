# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""CS2 navigation mesh (``maps/<map>.nav``), polygons only.

Layout (versions 35 and 36)::

    uint32 magic 0xFEEDFACE, uint32 version, uint32 sub version, uint32 flags
    v36+: KV3 block (custom data)
    uint32 vertex count, float32[3] per vertex
    uint32 polygon count, per polygon:
        uint8 corner count, uint32 vertex index per corner, int32 (unused here)
    areas, ladders, ... (not read)
"""

import struct

import numpy as np

from . import kv3

MAGIC = 0xFEEDFACE


class NavError(ValueError):
    pass


def read(data):
    """Returns (vertices (n, 3) float32, polygon sizes (p,) int32, indices (sum,) int32)."""
    if len(data) < 24:
        raise NavError("nav file too short")
    magic, version, _sub, _flags = struct.unpack_from("<4I", data, 0)
    if magic != MAGIC:
        raise NavError("not a nav file")
    if version not in (35, 36):
        raise NavError(f"unsupported nav version {version}")
    p = 16
    if version >= 36:
        try:
            _custom, p = kv3.parse_end(data, p)
        except kv3.KV3Error as exc:
            raise NavError(f"nav custom data: {exc}") from None
    try:
        nv = struct.unpack_from("<I", data, p)[0]
        p += 4
        verts = np.frombuffer(data, np.float32, nv * 3, p).reshape(nv, 3).copy()
        p += nv * 12
        npoly = struct.unpack_from("<I", data, p)[0]
        p += 4
        sizes = np.empty(npoly, np.int32)
        chunks = []
        for i in range(npoly):
            n = data[p]
            p += 1
            chunks.append(np.frombuffer(data, np.uint32, n, p))
            sizes[i] = n
            p += 4 * n + 4
    except (struct.error, ValueError, IndexError) as exc:
        raise NavError(f"truncated nav file ({exc})") from None
    idx = np.concatenate(chunks).astype(np.int64) if chunks else np.zeros(0, np.int64)
    if len(idx) and (int(idx.max()) >= nv or sizes.min() < 3):
        raise NavError("bad nav polygon")
    return verts, sizes, idx.astype(np.int32)
