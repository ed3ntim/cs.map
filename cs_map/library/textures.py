# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Game textures to files Blender can load (DDS in the cache folder)."""

import hashlib
import os
import struct
from concurrent.futures import ThreadPoolExecutor

import bpy
import numpy as np

from .. import utils
from ..source2.vtex import VTex
from . import dxt

COMPRESS_FORMATS = {28, 29, 71, 72, 77, 78, 87, 91, 98, 99}    # DXGI: RGBA8, BC1, BC3, BGRA8, BC7
COMPRESS_SIZE = 1024        # smaller textures hardly count
COMPRESS_QUALITY = 35.0     # dB; what fits worse (most normal maps) stays as it is


def cache_file(game_path, mip, ext, origin=""):
    """Cache path for a game texture. The name keeps the original file name
    readable, the hash keeps paths short and unique. ``origin`` (see
    :meth:`game.Game.origin`) separates map-own files of different maps."""
    base = os.path.basename(game_path).replace(".vtex_c", "")
    key = f"{origin}:{game_path}|{mip}" if origin else f"{game_path}|{mip}"
    digest = hashlib.sha1(key.encode()).hexdigest()[:10]
    folder = os.path.join(utils.cache_dir(), "textures", digest[:2])
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, f"{base[:60]}_{digest}{ext}")


def dds_file(game, game_path, map_name="", max_size=0):
    """Write (once) the DDS for a game texture and return its path.

    The cache name depends on the size limit, so a cached file is found
    without reading the texture from the VPK again.
    """
    path = cache_file(game_path, f"max{max_size}", ".dds", game.origin(game_path, map_name))
    if not os.path.isfile(path):
        tex = VTex.from_resource(game.resource(game_path, map_name))
        data = tex.dds(tex.mip_for_size(max_size))
        tmp = path + ".tmp"
        with open(tmp, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
    return path


def _compressed_path(dds, non_color):
    return f"{dds[:-4]}_dxt{'' if non_color else 's'}.dds"


def compressed_file(dds, non_color):
    """The copy of a DDS that stays compressed on the GPU if :func:`compress`
    made one, else the DDS itself."""
    path = _compressed_path(dds, non_color)
    return path if os.path.isfile(path) and os.path.getsize(path) else dds


def _can_compress(dds):
    """Large color or mask texture? Read from the header, so nothing has to be loaded."""
    with open(dds, "rb") as fh:
        head = fh.read(148)
    if len(head) < 148 or head[84:88] != b"DX10":
        return False
    h, w = struct.unpack_from("<II", head, 12)
    return struct.unpack_from("<I", head, 128)[0] in COMPRESS_FORMATS and max(w, h) >= COMPRESS_SIZE         and min(w, h) >= 4 and not w & (w - 1) and not h & (h - 1)


def _pixels(img):
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    return np.rint(px.reshape(h, w, 4)[::-1] * 255.0).astype(np.uint8)


def _write_compressed(path, px, srgb):
    data = dxt.dds(px, srgb) if dxt.quality(px) >= COMPRESS_QUALITY else b""     # empty: leave it
    with open(path + ".tmp", "wb") as fh:
        fh.write(data)
    os.replace(path + ".tmp", path)


def compress(images, progress=None):
    """Lets large images use a quarter (or less) of their GPU memory.

    Blender unpacks BC7, the format of most game textures. They are converted
    once, the copies stay in the cache."""
    todo = []
    for img in images:
        path = os.path.normpath(bpy.path.abspath(img.filepath))
        if not path.endswith(".dds") or not _can_compress(path):
            continue
        non_color = img.colorspace_settings.name == "Non-Color"
        todo.append((img, path, _compressed_path(path, non_color), non_color))
    workers = max(1, min(8, (os.cpu_count() or 2) // 2))
    with ThreadPoolExecutor(workers) as pool:
        running = []
        for k, (img, _path, out, non_color) in enumerate(todo):
            if not os.path.isfile(out):
                if len(running) >= workers * 2:
                    running.pop(0).result()
                running.append(pool.submit(_write_compressed, out, _pixels(img), not non_color))
                img.buffers_free()
            if progress:
                progress(k + 1, len(todo))
        for job in running:
            job.result()
    for img, path, _out, non_color in todo:
        new = compressed_file(path, non_color)
        if new != path:
            img.filepath = new
            img.reload()


def data_file(game, game_path, map_name="", max_size=0):
    """``dds_file``, or a shrunk copy where the game ships no mip that small
    (lightmaps end at 4096). Values are kept as they are, no color space."""
    dds = dds_file(game, game_path, map_name, max_size)
    img = bpy.data.images.load(dds, check_existing=False)
    try:
        if not max_size or max(img.size) <= max_size:
            return dds
        ext, fmt = (".exr", "OPEN_EXR") if img.is_float else (".png", "PNG")
        path = cache_file(game_path, f"data{max_size}", ext, game.origin(game_path, map_name))
        if not os.path.isfile(path):
            img.colorspace_settings.name = "Non-Color"
            img.scale(*(max(1, round(s * max_size / max(img.size))) for s in tuple(img.size)))
            img.filepath_raw = path + ".tmp" + ext
            img.file_format = fmt
            img.save()
            os.replace(path + ".tmp" + ext, path)
        return path
    finally:
        bpy.data.images.remove(img)


def png_file(game, game_path, map_name="", max_size=0):
    """PNG copy of a game texture (for previews; Blender's icon loader is
    safer with PNG). Converted through a temporary Blender image."""
    path = cache_file(game_path, max_size, ".png", game.origin(game_path, map_name))
    if os.path.isfile(path):
        return path
    dds = dds_file(game, game_path, map_name, max_size)
    img = bpy.data.images.load(dds, check_existing=False)
    try:
        if not img.size[0] or not img.has_data:  # reading the size loads the pixels
            raise RuntimeError(f"Blender could not load {dds}")
        img.filepath_raw = path
        img.file_format = "PNG"
        img.save()
    finally:
        bpy.data.images.remove(img)
    return path
