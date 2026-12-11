# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Decodes the 3D light probe atlas (BC6H volume texture) to numpy.

Blender's DDS reader handles 2D textures only. The slices of a volume
texture are stored one after another, so a run of slices is a valid 2D
texture of n times the height. Decoded in runs (image height <= 32k) and
cached as ``.npy``.
"""

import os
import struct

import numpy as np

from ..source2.vtex import BLOCK, DXGI, VOLUME, VTex
from .textures import cache_file

MAX_HEIGHT = 32768


def _dds_2d(fmt, w, h, data):
    pf = struct.pack("<II4sIIIII", 32, 0x4, b"DX10", 0, 0, 0, 0, 0)
    hdr = struct.pack("<4sIIIIIII", b"DDS ", 124, 0x1 | 0x2 | 0x4 | 0x1000 | 0x80000, h, w,
                      len(data), 0, 1) + b"\0" * 44 + pf
    hdr += struct.pack("<IIIII", 0x1000, 0, 0, 0, 0) + struct.pack("<IIIII", DXGI[fmt], 3, 0, 1, 0)
    return hdr + data


def decode_volume(tex, tmp_path):
    """(depth, height, width, 4) float32 of mip 0, rows top down."""
    import bpy
    if not tex.flags & VOLUME or tex.fmt not in BLOCK:
        raise ValueError(f"not a block compressed volume texture ({tex.fmt})")
    w, h, d = tex.w, tex.h, tex.depth
    raw = tex.read_mip(0)
    per = ((w + 3) // 4) * ((h + 3) // 4) * BLOCK[tex.fmt]
    run = max(1, min(d, MAX_HEIGHT // h)) if h % 4 == 0 else 1
    out = np.empty((d, h, w, 4), np.float32)
    for z0 in range(0, d, run):
        n = min(run, d - z0)
        with open(tmp_path, "wb") as fh:
            fh.write(_dds_2d(tex.fmt, w, h * n, raw[z0 * per:(z0 + n) * per]))
        img = bpy.data.images.load(tmp_path, check_existing=False)
        try:
            if tuple(img.size) != (w, h * n):
                raise ValueError(f"Blender could not decode the probe atlas ({tuple(img.size)})")
            px = np.empty(w * h * n * 4, np.float32)
            img.pixels.foreach_get(px)
        finally:
            bpy.data.images.remove(img)
        out[z0:z0 + n] = px.reshape(h * n, w, 4)[::-1].reshape(n, h, w, 4)
    os.remove(tmp_path)
    return out


def atlas(game, game_path, map_name=""):
    """Decoded probe atlas (cached), RGB only."""
    path = cache_file(game_path, "atlas", ".npy", game.origin(game_path, map_name))
    if os.path.isfile(path):
        return np.load(path)
    tex = VTex.from_resource(game.resource(game_path, map_name))
    arr = decode_volume(tex, path[:-4] + ".dds")[..., :3].astype(np.float16)
    tmp = path[:-4] + ".tmp.npy"
    np.save(tmp, arr)
    os.replace(tmp, path)
    return arr
