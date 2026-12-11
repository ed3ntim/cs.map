# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Light probe volumes: baked irradiance for objects without lightmaps.

``env_combined_light_probe_volume`` (and ``env_light_probe_volume``)
entities describe a grid of probes inside a box (``box_mins`` /
``box_maxs`` relative to the origin, ``light_probe_size_x/y/z`` cells,
cell centers). All grids of a map are packed into one 3D atlas
(``lightprobetexture``, BC6H) at ``light_probe_atlas_x/Y/Z``.

The atlas depth holds six slabs, one irradiance value per direction, in
the order +X, +Y, +Z, -X, -Y, -Z (world axes). Verified on dust2 against
the lightmap of walls, floors and ceilings: each normal direction matches
exactly one slab (see CONTEXT.md, phase 5).
"""

import numpy as np

from . import entities as E

PROBE_CLASSES = ("env_combined_light_probe_volume", "env_light_probe_volume")
SLABS = 6
DIRECTIONS = ("+X", "+Y", "+Z", "-X", "-Y", "-Z")   # slab order in the atlas


class Volume:
    __slots__ = ("origin", "rot", "mins", "maxs", "size", "offset", "texture")

    def __init__(self, origin, rot, mins, maxs, size, offset, texture):
        self.origin = np.asarray(origin, np.float64)
        self.rot = np.asarray(rot, np.float64)      # 3x3 local to world
        self.mins = np.asarray(mins, np.float64)
        self.maxs = np.asarray(maxs, np.float64)
        self.size = np.asarray(size, np.int64)      # probes per axis
        self.offset = np.asarray(offset, np.int64)  # cell in the atlas
        self.texture = texture

    @property
    def volume(self):
        return float(np.prod(np.maximum(self.maxs - self.mins, 1e-6)))

    def local(self, pos):
        return self.rot.T @ (np.asarray(pos, np.float64) - self.origin)

    def contains(self, pos):
        p = self.local(pos)
        return bool(np.all(p >= self.mins) and np.all(p <= self.maxs))

    def cell(self, pos):
        """Atlas cell (x, y, z) of the probe nearest to ``pos``."""
        t = (self.local(pos) - self.mins) / np.maximum(self.maxs - self.mins, 1e-6)
        idx = np.clip(np.floor(t * self.size), 0, self.size - 1).astype(np.int64)
        return self.offset + idx


def volumes(ents):
    out = []
    for e in ents:
        if e.get("classname") not in PROBE_CLASSES or not e.get("lightprobetexture"):
            continue
        if str(e.get("StartDisabled", False)).lower() in ("1", "true"):
            continue
        size = [int(float(e.get(f"light_probe_size_{a}", 0) or 0)) for a in "xyz"]
        if min(size) <= 0:
            continue
        off = [int(float(e.get(k, 0) or 0)) for k in ("light_probe_atlas_x", "light_probe_atlas_Y",
                                                         "light_probe_atlas_Z")]
        out.append(Volume(E.vec(e.get("origin")), E.angle_matrix(*E.vec(e.get("angles"))),
                          E.vec(e.get("box_mins")), E.vec(e.get("box_maxs")), size, off,
                          str(e["lightprobetexture"])))
    return out


CUBEMAP_CLASSES = PROBE_CLASSES + ("env_cubemap_box", "env_cubemap")


CAPTURE_SHIFT = 512.0   # Source units a capture point may move to the middle of its box


class Cubemap:
    """Where the game captured a reflection cubemap and how far it reaches."""
    __slots__ = ("origin", "radius", "box", "rotation", "texture", "index")

    def __init__(self, origin, radius, box=None, rotation=None, texture=None, index=0):
        self.origin = np.asarray(origin, np.float64)
        self.radius = float(radius)
        self.box = box              # (mins, maxs) from the origin, None = sphere
        self.rotation = rotation
        self.texture = texture      # the captured cubemap (vtex path) or None
        self.index = int(index)     # its slice in a cubemap array

    def contains(self, pos):
        """True if ``pos`` (game units) lies in the box or sphere."""
        d = np.asarray(pos, np.float64) - self.origin
        if self.box is None:
            return float(np.linalg.norm(d)) <= self.radius
        local = d @ self.rotation if self.rotation is not None else d
        lo, hi = self.box
        return bool(np.all(local >= lo) and np.all(local <= hi))

    @property
    def size(self):
        if self.box is None:
            return 4.0 / 3.0 * np.pi * self.radius ** 3
        lo, hi = self.box
        return float(np.prod(np.maximum(np.asarray(hi) - np.asarray(lo), 1e-6)))

    def fit(self, free=None):
        """(capture point, half extents) of a centered box, which is all
        Blender has: the middle of the game's box. ``free(a, b)`` tells how
        much of the way there is open, 0..1. Where something blocks it, the
        probe stops half way to the obstacle and reaches as far as the
        nearer side, never out of the box: a wall would mirror the next room.
        Boxes of a whole map keep their capture point, its middle is up in
        the sky; they are the last resort and may reach further."""
        lo, hi = self.box
        way = (lo + hi) / 2.0
        if np.linalg.norm(way) > CAPTURE_SHIFT:
            return self.origin, np.maximum(np.abs(lo), np.abs(hi))
        target = self.origin + self.rotation @ way
        part = 1.0 if free is None else free(self.origin, target)
        if part < 1.0:
            way = way * part / 2.0
        return self.origin + self.rotation @ way, np.minimum(way - lo, hi - way)


def cubemaps(ents):
    """Reflection cubemaps of a map: the capture point (entity origin) and
    the distance to the farthest corner of its box, or its influence
    radius for spherical ones. Probe volumes carry a cubemap of their own
    (``cubemaptexture``)."""
    out = []
    for e in ents:
        if e.get("classname") not in CUBEMAP_CLASSES:
            continue
        if str(e.get("StartDisabled", False)).lower() in ("1", "true"):
            continue
        origin = E.vec(e.get("origin"))
        box = rot = None
        if e.get("box_mins") is not None and e.get("box_maxs") is not None:
            lo, hi = np.asarray(E.vec(e["box_mins"]), np.float64), np.asarray(E.vec(e["box_maxs"]), np.float64)
            rot = np.asarray(E.angle_matrix(*E.vec(e.get("angles"))), np.float64)
            corners = np.array([[(lo, hi)[i >> k & 1][k] for k in range(3)] for i in range(8)])
            radius = float(np.max(np.linalg.norm(corners @ rot.T, axis=1)))
            box = (lo, hi)
        else:
            radius = float(e.get("influenceradius") or 0.0)
        if radius > 0.0:
            tex = str(e.get("cubemaptexture") or "") or None
            out.append(Cubemap(origin, radius, box, rot, tex, int(float(e.get("array_index") or 0))))
    return out


def find(vols, pos):
    """Smallest volume containing ``pos`` (the most detailed), or None."""
    inside = [v for v in vols if v.contains(pos)]
    return min(inside, key=lambda v: v.volume) if inside else None


def ambient(atlas, vol, pos):
    """(6, 3) linear RGB irradiance at ``pos``, one row per DIRECTIONS entry.

    ``atlas``: (depth, height, width, >=3) array, slabs stacked in depth.
    """
    x, y, z = vol.cell(pos)
    slab = atlas.shape[0] // SLABS
    return atlas[[s * slab + z for s in range(SLABS)], y, x, :3].astype(np.float64)


def ambient_many(atlases, vols, points):
    """Vectorized :func:`ambient` for (n, 3) points in Source units.

    ``atlases``: callable texture path -> atlas array (or None). Returns
    an (n, 6, 3) array (DIRECTIONS order) and a bool mask of points inside
    a volume (others are zero).
    """
    pts = np.asarray(points, np.float64)
    n = len(pts)
    choice = np.full(n, -1, np.int64)
    # largest first, so smaller (more detailed) volumes win
    order = sorted(range(len(vols)), key=lambda i: -vols[i].volume)
    for i in order:
        v = vols[i]
        local = (pts - v.origin) @ v.rot
        inside = np.all((local >= v.mins) & (local <= v.maxs), axis=1)
        choice[inside] = i
    out = np.zeros((n, SLABS, 3), np.float32)
    for i in np.unique(choice[choice >= 0]):
        v = vols[i]
        atlas = atlases(v.texture)
        if atlas is None:
            continue
        sel = choice == i
        local = (pts[sel] - v.origin) @ v.rot
        t = (local - v.mins) / np.maximum(v.maxs - v.mins, 1e-6)
        idx = np.clip(np.floor(t * v.size), 0, v.size - 1).astype(np.int64) + v.offset
        slab = atlas.shape[0] // SLABS
        x, y, z = idx[:, 0], idx[:, 1], idx[:, 2]
        out[sel] = np.stack([atlas[s * slab + z, y, x, :3] for s in range(SLABS)], axis=1)
    return out, choice >= 0

