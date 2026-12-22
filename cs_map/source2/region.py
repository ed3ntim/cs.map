# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Import regions: a union of axis aligned boxes in Source units.

Props are kept whole when their bounds touch the region; merged world
geometry (one mesh over large parts of the map), collision and nav are
cut exactly at the box faces: triangles inside a box stay as they are,
triangles across a face are clipped, new vertices get their attributes
interpolated.
"""

import numpy as np

from . import entities as E
from . import nav, physics
from .model import Part

PREFILTER = 2048.0          # placements farther than this from the region are skipped unread
CALLOUT_MARGIN = (64.0, 64.0, 32.0)   # around a callout volume (x, y, below)
CALLOUT_ABOVE = 384.0                 # walls and roofs above the walkable volume
SINGLE_FLOOR = 0.2          # share of the floor that lies below the split without a floor above it


class Region:
    def __init__(self, boxes):
        boxes = [(np.asarray(lo, np.float64), np.asarray(hi, np.float64)) for lo, hi in boxes]
        if not boxes:
            raise ValueError("empty region")
        self.lo = np.array([np.minimum(lo, hi) for lo, hi in boxes])
        self.hi = np.array([np.maximum(lo, hi) for lo, hi in boxes])

    @property
    def bounds(self):
        return self.lo.min(axis=0), self.hi.max(axis=0)

    def contains(self, points):
        """Bool mask of (n, 3) points inside any box."""
        p = np.asarray(points, np.float64).reshape(-1, 3)
        inside = np.zeros(len(p), bool)
        for lo, hi in zip(self.lo, self.hi):
            inside |= np.all((p >= lo) & (p <= hi), axis=1)
        return inside

    def intersects(self, lo, hi):
        """True if the box lo..hi overlaps any box of the region."""
        lo, hi = np.asarray(lo), np.asarray(hi)
        return bool(np.any(np.all((lo <= self.hi) & (hi >= self.lo), axis=1)))

    def near(self, point, margin=PREFILTER):
        p = np.asarray(point, np.float64)
        return bool(np.any(np.all((p >= self.lo - margin) & (p <= self.hi + margin), axis=1)))

    def sphere(self, center, radius):
        """True if a sphere touches any box."""
        c = np.asarray(center, np.float64)
        d = np.maximum(np.maximum(self.lo - c, c - self.hi), 0.0)
        return bool(np.any(np.einsum("ij,ij->i", d, d) <= radius * radius))


def radar_box(overview, p0, p1, z_range):
    """Region box (lo, hi) in Source units from two radar pixels (1024 px
    radar, origin top left) and a Z range."""
    x0, y0 = overview.radar_to_world(*p0)
    x1, y1 = overview.radar_to_world(*p1)
    lo = np.array([min(x0, x1), min(y0, y1), z_range[0]], np.float64)
    hi = np.array([max(x0, x1), max(y0, y1), z_range[1]], np.float64)
    return lo, hi


def level_z(sections, level, world_z):
    """Z range of a radar level: the overview's vertical section (upper:
    the highest, lower: the lowest) limited to the world bounds."""
    zmin, zmax = world_z
    if len(sections) < 2:
        return zmin, zmax
    secs = sorted(sections, key=lambda s: s[1])
    _name, a, b = secs[0] if level == "lower" else secs[-1]
    return max(a, zmin), min(b, zmax)


def nav_floors(game, map_name):
    """Bounds (lo, hi) of the nav polygons, None without a readable nav mesh."""
    try:
        verts, sizes, idx = nav.read(game.read(f"maps/{map_name}.nav", map_name))
    except (FileNotFoundError, nav.NavError):
        return None
    if not len(sizes):
        return None
    start = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    pts = verts[idx].astype(np.float64)
    return np.minimum.reduceat(pts, start), np.maximum.reduceat(pts, start)


def box_z(sections, level, world_z, floors, lo, hi):
    """Z range of a box drawn from lo to hi (XY) on a radar level.

    The levels only separate floors that lie above each other (de_nuke).
    Where the lower floor has nothing above it (most of de_train), both
    radars show the same ground: the box then takes the full height.
    ``floors``: see ``nav_floors``.
    """
    z = level_z(sections, level, world_z)
    if len(sections) < 2 or floors is None:
        return z
    split = min(sections, key=lambda s: s[1])[2]
    flo, fhi = floors
    mid = (flo + fhi) * 0.5
    area = np.prod(fhi[:, :2] - flo[:, :2], axis=1)
    inside = np.all((mid[:, :2] >= np.asarray(lo)[:2]) & (mid[:, :2] <= np.asarray(hi)[:2]), axis=1)
    upper = mid[:, 2] >= split
    low = np.nonzero(inside & ~upper)[0]
    p = mid[low, None, :2]
    covered = np.any(np.all((p >= flo[upper, :2]) & (p <= fhi[upper, :2]), axis=2), axis=1)
    return tuple(world_z) if area[low[~covered]].sum() > SINGLE_FLOOR * area[inside].sum() else z


def transform(points, matrix):
    p = np.asarray(points, np.float64)
    return p @ matrix[:3, :3].T + matrix[:3, 3]


def aabb(parts, matrix=None):
    """World bounds (lo, hi) of parts, optionally transformed."""
    pts = np.concatenate([p.positions for p in parts if len(p.positions)]) if parts else np.zeros((0, 3))
    if not len(pts):
        return None
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    if matrix is None:
        return lo, hi
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    c = transform(corners, matrix)
    return c.min(axis=0), c.max(axis=0)


EPS = 1e-4


def _split(poly, axis, value, keep_low):
    """Split a convex polygon [(point, weights)] at a plane -> (kept, rest)."""
    kept, rest = [], []
    n = len(poly)
    for i in range(n):
        a, wa = poly[i]
        b, wb = poly[(i + 1) % n]
        da = (a[axis] - value) if keep_low else (value - a[axis])
        db = (b[axis] - value) if keep_low else (value - b[axis])
        (kept if da <= EPS else rest).append((a, wa))
        if (da < -EPS and db > EPS) or (da > EPS and db < -EPS):
            t = da / (da - db)
            p = tuple(a[k] + (b[k] - a[k]) * t for k in range(3))
            w = tuple(wa[k] + (wb[k] - wa[k]) * t for k in range(3))
            kept.append((p, w))
            rest.append((p, w))
    return (kept if len(kept) >= 3 else []), (rest if len(rest) >= 3 else [])


def _clip_box(poly, lo, hi):
    """Convex polygon -> (piece inside the box or [], [pieces outside])."""
    outside = []
    for axis in range(3):
        for value, keep_low in ((hi[axis], True), (lo[axis], False)):
            poly, rest = _split(poly, axis, value, keep_low)
            if rest:
                outside.append(rest)
            if not poly:
                return [], outside
    return poly, outside


def _poly_bounds(poly):
    pts = [p for p, _w in poly]
    return [min(p[k] for p in pts) for k in range(3)], [max(p[k] for p in pts) for k in range(3)]


def clip_triangles(pos, tris, region):
    """Exact cut of a triangle mesh at the region boxes.

    Returns (keep, src, weights, new_tris): ``keep`` the indices of the
    triangles that stay unchanged; for the clipped ones the new vertices
    as source triangle (m,) plus barycentric weights (m, 3), and their
    triangles (k, 3) indexing those new vertices. Overlapping boxes give
    no double faces: what lies outside one box is passed on to the next.
    """
    pos = np.asarray(pos, np.float64)
    tris = np.asarray(tris).reshape(-1, 3)
    empty = (np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros((0, 3)), np.zeros((0, 3), np.int32))
    if not len(tris):
        return empty
    p = pos[tris]                                    # (t, 3, 3)
    tlo, thi = p.min(axis=1), p.max(axis=1)
    inside = np.zeros(len(tris), bool)
    touch = np.zeros(len(tris), bool)
    for lo, hi in zip(region.lo, region.hi):
        inside |= np.all((tlo >= lo - EPS) & (thi <= hi + EPS), axis=1)
        touch |= np.all((tlo <= hi) & (thi >= lo), axis=1)
    keep = np.nonzero(inside)[0]
    src, weights, new_tris = [], [], []
    boxes = list(zip(region.lo.tolist(), region.hi.tolist()))
    for ti in np.nonzero(touch & ~inside)[0]:
        tri = [(tuple(v), w) for v, w in zip(p[ti].tolist(), ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))]
        pending = [tri]
        for lo, hi in boxes:
            nxt = []
            for poly in pending:
                plo, phi = _poly_bounds(poly)
                if any(plo[k] > hi[k] or phi[k] < lo[k] for k in range(3)):
                    nxt.append(poly)
                    continue
                piece, rest = _clip_box(poly, lo, hi)
                nxt += rest
                if piece:
                    base = len(src)
                    for _pt, w in piece:
                        src.append(ti)
                        weights.append(w)
                    for k in range(1, len(piece) - 1):
                        new_tris.append((base, base + k, base + k + 1))
            pending = nxt
            if not pending:
                break
    if not src:
        return keep, *empty[1:]
    return keep, np.array(src, np.int64), np.array(weights), np.array(new_tris, np.int32)


def _interpolate(values, tris, src, weights):
    return np.einsum("mk,mkc->mc", weights, values[tris[src]].astype(np.float64))


def cut_part(part, region, matrix=None):
    """Part cut exactly at the region, or None if nothing is left.
    ``matrix`` maps the part's positions to region space."""
    tris = part.triangles
    if not len(tris):
        return None
    pos = part.positions if matrix is None else transform(part.positions, matrix)
    keep, src, w, new_tris = clip_triangles(pos, tris, region)
    if len(keep) == len(tris):
        return part
    if not len(keep) and not len(new_tris):
        return None
    kept = tris[keep]
    used = np.unique(kept)
    remap = np.full(len(part.positions), -1, np.int64)
    remap[used] = np.arange(len(used))
    n_old = len(used)

    def attr(values, normalize=False):
        new = _interpolate(values, tris, src, w)
        if normalize and len(new):
            new /= np.maximum(np.linalg.norm(new, axis=1, keepdims=True), 1e-12)
        return np.concatenate([values[used], new.astype(values.dtype)])

    out_tris = np.concatenate([remap[kept], new_tris.astype(np.int64) + n_old]).astype(np.int32)
    return Part(attr(part.positions),
                attr(part.normals, True) if part.normals is not None else None,
                {k: attr(v) for k, v in part.uvs.items()},
                {k: attr(v) for k, v in part.colors.items()},
                out_tris, part.material, part.tint)


def cut_triangles(verts, tris, region):
    """(verts, tris) cut exactly at the region."""
    verts = np.asarray(verts)
    tris = np.asarray(tris).reshape(-1, 3)
    keep, src, w, new_tris = clip_triangles(verts, tris, region)
    kept = tris[keep]
    used = np.unique(kept)
    remap = np.full(len(verts), -1, np.int64)
    remap[used] = np.arange(len(used))
    new = _interpolate(verts, tris, src, w).astype(verts.dtype) if len(src) else np.zeros((0, 3), verts.dtype)
    out = np.concatenate([remap[kept], new_tris.astype(np.int64) + len(used)]).astype(np.int32)
    return np.concatenate([verts[used], new]), out.reshape(-1, 3)


def callouts(game, map_name, ents):
    """{place name: [(lo, hi)]} from the env_cs_place volumes (with margin)."""
    out = {}
    margin = np.array(CALLOUT_MARGIN)
    for ent in ents:
        if ent.get("classname") != "env_cs_place" or not ent.get("place_name"):
            continue
        path = E.model_path(ent)
        if not path:
            continue
        try:
            phys = game.resource(path, map_name).kv("PHYS")
            groups = physics.collision_groups(phys)
        except Exception:
            continue
        verts = [v for v, _t in groups.values() if len(v)]
        if not verts:
            continue
        m = np.identity(4)
        m[:3, :3] = E.angle_matrix(*E.vec(ent.get("angles")))
        m[:3, :3] *= np.asarray(E.vec(ent.get("scales"), 3, 1.0))[None, :]
        m[:3, 3] = E.vec(ent.get("origin"))
        pts = transform(np.concatenate(verts), m)
        lo = pts.min(axis=0) - margin
        hi = pts.max(axis=0) + np.array([margin[0], margin[1], CALLOUT_ABOVE])
        out.setdefault(str(ent["place_name"]), []).append((lo, hi))
    return dict(sorted(out.items()))
