# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Sky cubemaps (BC6H, 6 faces) to equirectangular HDR images.

Blender's DDS reader decodes the cubemap as one image with the six faces
stacked vertically (+X, -X, +Y, -Y, +Z, -Z, top to bottom). CS2 samples
the cube with the world direction as is (Z up), using the usual cube
face rules; the env_sky turns it by its angles. The sun drawn into
the skies of nuke, overpass and cache then lies where their light comes from.
"""

import os

import numpy as np

from ..source2.vtex import CUBE, VTex
from .textures import cache_file

MAX_FACE = 1024


def _face_uv(x, y, z):
    """Face index and s, t in [0, 1] (t = 0 at the top row) per direction."""
    ax, ay, az = np.abs(x), np.abs(y), np.abs(z)
    face = np.where((ax >= ay) & (ax >= az), np.where(x > 0, 0, 1),
                    np.where(ay >= az, np.where(y > 0, 2, 3), np.where(z > 0, 4, 5)))
    sc = np.choose(face, [-z, z, x, x, x, -x])
    tc = np.choose(face, [-y, -y, z, -z, -y, -y])
    ma = np.maximum(np.choose(face, [ax, ax, ay, ay, az, az]), 1e-12)
    return face, (sc / ma + 1.0) * 0.5, (tc / ma + 1.0) * 0.5


def equirect(faces, width):
    """(6, f, f, c) faces, rows top down -> (width / 2, width, c), rows top down.

    Blender's equirectangular mapping: u = 0.5 - atan2(y, x) / 2pi,
    v = atan2(z, hypot(x, y)) / pi + 0.5. Bilinear inside each face.
    """
    n, f = faces.shape[0], faces.shape[1]
    if n != 6 or faces.shape[2] != f:
        raise ValueError("need 6 square faces")
    h = width // 2
    v, u = np.meshgrid((np.arange(h) + 0.5) / h, (np.arange(width) + 0.5) / width, indexing="ij")
    lon = (0.5 - u) * 2.0 * np.pi
    lat = (0.5 - v) * np.pi
    x = np.cos(lat) * np.cos(lon)
    y = np.cos(lat) * np.sin(lon)
    z = np.sin(lat)
    face, s, t = _face_uv(x, y, z)
    fx = np.clip(s * f - 0.5, 0.0, f - 1.0)
    fy = np.clip(t * f - 0.5, 0.0, f - 1.0)
    x0 = np.floor(fx).astype(np.int64)
    y0 = np.floor(fy).astype(np.int64)
    x1 = np.minimum(x0 + 1, f - 1)
    y1 = np.minimum(y0 + 1, f - 1)
    wx = (fx - x0)[..., None]
    wy = (fy - y0)[..., None]
    top = faces[face, y0, x0] * (1 - wx) + faces[face, y0, x1] * wx
    bot = faces[face, y1, x0] * (1 - wx) + faces[face, y1, x1] * wx
    return (top * (1 - wy) + bot * wy).astype(np.float32)


def displayed(v):
    """Sky texture values as the game draws them: squared (gamma 2), HDR
    values above 1 as they are. Measured against game images; the texture
    lights the map with its plain values."""
    v = np.maximum(v, 0.0)
    return np.where(v < 1.0, v * v, v).astype(np.float32)


def _load_faces(path):
    import bpy
    img = bpy.data.images.load(path, check_existing=False)
    try:
        w, h = img.size
        if not w or h != 6 * w:
            raise ValueError(f"not a cubemap: {w}x{h}")
        px = np.empty(w * h * 4, np.float32)
        img.pixels.foreach_get(px)
    finally:
        bpy.data.images.remove(img)
    return px.reshape(h, w, 4)[::-1, :, :3].reshape(6, w, w, 3)


def _save_hdr(path, rgb):
    import bpy
    h, w = rgb.shape[:2]
    img = bpy.data.images.new("cs_map_sky_tmp", w, h, float_buffer=True)
    try:
        px = np.concatenate([rgb[::-1], np.ones((h, w, 1), np.float32)], axis=-1)
        img.pixels.foreach_set(px.ravel())
        img.filepath_raw = path
        img.file_format = "HDR"
        img.save()
    finally:
        bpy.data.images.remove(img)


def equirect_file(game, game_path, map_name="", max_face=MAX_FACE, visible=False):
    """Cached equirectangular .hdr for a sky cubemap texture: its light, or
    with ``visible`` the sky as drawn (``displayed``)."""
    path = cache_file(game_path, f"sky{'view' if visible else 'light'}{max_face}", ".hdr", game.origin(game_path, map_name))
    if os.path.isfile(path):
        return path
    tex = VTex.from_resource(game.resource(game_path, map_name))
    if not tex.flags & CUBE:
        raise ValueError(f"{game_path} is not a cubemap")
    dds = path[:-4] + ".dds"
    with open(dds, "wb") as fh:
        fh.write(tex.dds(tex.mip_for_size(max_face)))
    try:
        faces = _load_faces(dds)
    finally:
        os.remove(dds)
    if visible:
        faces = displayed(faces)
    tmp = path[:-4] + ".tmp.hdr"
    _save_hdr(tmp, equirect(faces, faces.shape[1] * 4))
    os.replace(tmp, path)
    return path
