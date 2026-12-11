# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Weather switch "Rain" (#30): rain over the open sky of any map.

The game's own rain effects do the falling: the drops of
``rain_volume`` (the sphere de_train keeps around the player) and the
ground splashes of ``rain_medium_area_ground``, read from the install
like the map's own emitters (:mod:`importer.weather`). Only where they
spawn is new:

* A height field of the map seen from above (rays straight down over a
  grid of ``CELL`` game units) finds the open sky. Roofs, bridges and
  tunnels catch the rain, the floor below them stays dry.
* Drops fill a band ``BAND`` high above the first surface, as dense as
  in the game's sphere. They start high enough not to fall through the
  surface within their lifetime.
* Splashes sit on the first surface where it faces up (``FLAT``).
* Surfaces with ``F_WETNESS`` under the open sky get the attribute
  ``cs_map_rain`` (:data:`wetness.OPEN_SKY`) and the scene the rain's
  wetness (:data:`wetness.RAIN_PROP`), read by the wetness group.

Nothing changes the sky or the light. Drops and splashes are split into
squares of ``CHUNK`` game units, one object each; very large maps are
thinned to ``MAX_DROPS`` / ``MAX_SPLASHES`` alive at a time.
"""

import math

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from ..source2 import particles as P
from . import weather, wetness

DROPS = "particles/rain_fx/rain_volume.vpcf"
SPLASHES = "particles/rain_fx/rain_medium_area_ground.vpcf"
CELL = 16.0             # game units between rays of the height field
BAND = 140.0            # drops above the surface: the rain_volume sphere (radius 70)
CHUNK = 2048.0          # game units, one object per square
MAX_SLOTS = 4           # respawn slots (see particles.Emitter.slots), less memory
MAX_DROPS = 300_000     # alive at a time, whole map
MAX_SPLASHES = 60_000
FLAT = 0.7              # splashes where the surface normal points up at least this much
WETNESS = 0.6           # rain wetness written to the scene (paint-equivalent, 0..1)
LIFT = 2.0              # game units: start of the open-sky ray above a surface point


class Ground:
    """What rain falls on: a BVH of the given mesh objects (world space,
    Blender units) and the height field seen from above (game units)."""

    def __init__(self, objects, scale, cell=CELL):
        self.scale = scale
        self.cell = cell
        self.tree, bounds = _tree(objects)
        self.xs = self.ys = np.zeros(0)
        self.height = np.zeros((0, 0))
        self.up = np.zeros((0, 0))
        if self.tree is None:
            return
        lo, hi = bounds[0] / scale, bounds[1] / scale
        self.top = hi[2] + cell
        self.xs = np.arange(lo[0] + cell / 2, hi[0], cell)
        self.ys = np.arange(lo[1] + cell / 2, hi[1], cell)
        self.height = np.full((len(self.ys), len(self.xs)), np.nan)
        self.up = np.zeros_like(self.height)
        for j, y in enumerate(self.ys):
            for i, x in enumerate(self.xs):
                hit = self.down(x, y)
                if hit is not None:
                    self.height[j, i], self.up[j, i] = hit

    def down(self, x, y):
        """(z, |normal z|) of the first surface below the sky at x, y (game units)."""
        loc, nrm, _i, _d = self.tree.ray_cast(Vector((x, y, self.top)) * self.scale, Vector((0.0, 0.0, -1.0)))
        if loc is None:
            return None
        return loc.z / self.scale, abs(nrm.z)

    def open_sky(self, point, normal=None):
        """True if nothing is above the point (Blender units, world space)."""
        start = Vector(point) + Vector((0.0, 0.0, LIFT * self.scale))
        if normal is not None:
            start += Vector(normal) * (LIFT * self.scale)
        return self.tree.ray_cast(start, Vector((0.0, 0.0, 1.0)))[0] is None

    def cells(self, near=None, flat=None):
        """Indices (row, column) of the cells that catch rain."""
        ok = ~np.isnan(self.height)
        if flat is not None:
            ok &= self.up >= flat
        rows, cols = np.nonzero(ok)
        if near is not None and len(rows):
            keep = [near(np.array((self.xs[c], self.ys[r], self.height[r, c]))) for r, c in zip(rows, cols)]
            rows, cols = rows[keep], cols[keep]
        return rows, cols


def _tree(objects):
    verts, tris, offset = [], [], 0
    for o in objects:
        if o.type != "MESH" or not len(o.data.polygons):
            continue
        me = o.data
        me.calc_loop_triangles()
        nv, nt = len(me.vertices), len(me.loop_triangles)
        if not nt:
            continue
        co = np.empty(nv * 3, np.float32)
        me.vertices.foreach_get("co", co)
        mw = np.array(o.matrix_world, np.float64)
        verts.append(co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3])
        t = np.empty(nt * 3, np.int32)
        me.loop_triangles.foreach_get("vertices", t)
        tris.append(t.reshape(-1, 3) + offset)
        offset += nv
    if not verts:
        return None, None
    v = np.concatenate(verts)
    return BVHTree.FromPolygons(v.tolist(), np.concatenate(tris).tolist(), all_triangles=True), (v.min(0), v.max(0))


def _pool(spec, alive, cap, seed):
    """Spawn values for ``alive`` drops (at most ``cap``) with their slots."""
    alive = int(min(alive, cap))
    slots = max(1, min(spec.slots, MAX_SLOTS))
    return P.sample(spec, seed=seed, count=alive * slots), slots


def _chunks(name, s, pos, make):
    """One object per CHUNK square: ``make(name, values, origin)``."""
    keys = np.floor(pos[:, :2] / CHUNK).astype(np.int64)
    objs = []
    for key in np.unique(keys, axis=0):
        mask = np.all(keys == key, axis=1)
        origin = np.array(((key[0] + 0.5) * CHUNK, (key[1] + 0.5) * CHUNK, 0.0))
        part = {k: v[mask] for k, v in s.items()}
        part["p0"] = pos[mask] - origin
        obj = make(f"{name} {key[0]} {key[1]}", part, origin)
        if obj is not None:
            objs.append(obj)
    return objs


def drops(ground, spec, collection, near=None, seed=0):
    """Falling drops over the open sky. Returns the objects."""
    rows, cols = ground.cells(near)
    if not len(rows):
        return []
    c = ground.cell
    lo, hi = spec.sphere
    density = spec.count / (4.0 / 3.0 * math.pi * max(hi ** 3 - lo ** 3, 1.0))
    s, slots = _pool(spec, density * len(rows) * c * c * BAND, MAX_DROPS, seed)
    n = len(s["life"])
    rng = np.random.default_rng(seed + 1)
    pick = rng.integers(0, len(rows), n)
    floor = ground.height[rows[pick], cols[pick]]
    life = s["life"]
    dz = s["v0"][:, 2] * life + 0.5 * spec.gravity[2] * life ** 2
    fall = np.maximum(-dz, 0.0)         # a drop faster than the band still ends on the surface
    pos = np.stack([ground.xs[cols[pick]] + rng.uniform(-c / 2, c / 2, n),
                    ground.ys[rows[pick]] + rng.uniform(-c / 2, c / 2, n),
                    floor + fall + rng.random(n) * np.maximum(BAND - fall, 0.0)], axis=1)
    rot = np.identity(3)
    return _chunks("Rain open sky", s, pos, lambda name, part, origin: weather.drops_object(
        name, spec, part, slots, rot, origin, ground.scale, collection))


def splashes(ground, spec, frames, material, collection, near=None, seed=0):
    """Ground splashes where the open sky meets a surface facing up."""
    rows, cols = ground.cells(near, flat=FLAT)
    if not len(rows) or frames is None or material is None:
        return []
    c = ground.cell
    (x0, y0, _z0), (x1, y1, _z1) = spec.box
    density = spec.count / max((x1 - x0) * (y1 - y0), 1.0)
    s, slots = _pool(spec, density * len(rows) * c * c, MAX_SPLASHES, seed)
    n = len(s["life"])
    rng = np.random.default_rng(seed + 1)
    pick = rng.integers(0, len(rows), n)
    xy = np.stack([ground.xs[cols[pick]] + rng.uniform(-c / 2, c / 2, n),
                   ground.ys[rows[pick]] + rng.uniform(-c / 2, c / 2, n)], axis=1)
    keep, z = np.zeros(n, bool), np.zeros(n)
    for k, (x, y) in enumerate(xy):
        hit = ground.down(x, y)
        if hit is not None and hit[1] >= FLAT:
            keep[k], z[k] = True, hit[0]
    s = {k: v[keep] for k, v in s.items()}
    pos = np.column_stack([xy[keep], z[keep]])
    rot = np.identity(3)
    return _chunks("Rain open sky splash", s, pos, lambda name, part, origin: weather.sprites_object(
        name, spec, part, slots, rot, origin, ground.scale, collection, frames, material))


def _wet(obj):
    for slot in obj.material_slots:
        m = slot.material
        if m is not None and m.node_tree is not None and any(
                n.type == "GROUP" and n.node_tree is not None and n.node_tree.name.startswith(wetness.GROUP)
                for n in m.node_tree.nodes):
            return True
    return False


def wet_surfaces(ground, objects):
    """Mark the surfaces of wet materials under the open sky: per point for
    a mesh of one object, else per object at the top of its bounds.
    Returns the number of marked objects."""
    count = 0
    for o in objects:
        if o.type != "MESH" or not len(o.data.vertices) or not _wet(o):
            continue
        me, mw = o.data, o.matrix_world
        if me.users == 1:
            rot = mw.to_3x3()
            values = [1.0 if ground.open_sky(mw @ v.co, (rot @ v.normal).normalized()) else 0.0
                      for v in me.vertices]
            if wetness.OPEN_SKY in me.attributes:
                me.attributes.remove(me.attributes[wetness.OPEN_SKY])
            me.attributes.new(wetness.OPEN_SKY, "FLOAT", "POINT").data.foreach_set("value", values)
            hit = any(values)
        else:
            box = [mw @ Vector(c) for c in o.bound_box]
            top = Vector((sum(p.x for p in box) / 8, sum(p.y for p in box) / 8, max(p.z for p in box)))
            hit = ground.open_sky(top)
            o[wetness.OPEN_SKY] = 1.0 if hit else 0.0
        count += bool(hit)
    return count


def build(game, map_name, objects, scale, collection, scene, near=None, errors=None, max_size=None):
    """Rain over the open sky of the map: drops, splashes and wet surfaces.
    ``objects``: the mesh objects the rain falls on. Returns the new objects."""
    errors = errors if errors is not None else []
    ground = Ground(objects, scale)
    if ground.tree is None:
        return []
    out = []
    for path, seed in ((DROPS, 0), (SPLASHES, 1)):
        try:
            spec = P.parse(game.resource(path, map_name).kv("DATA"), path)
        except Exception as exc:
            errors.append((path, f"rain: {exc}"))
            continue
        if spec.trails:
            out += drops(ground, spec, collection, near, seed)
        elif spec.sprite is not None:
            frames, material = weather.sprite_look(game, map_name, spec.sprite, max_size, errors)
            out += splashes(ground, spec, frames, material, collection, near, seed)
    for o in out:
        o["cs_map_open_sky"] = True
    wet_surfaces(ground, objects)
    scene[wetness.RAIN_PROP] = WETNESS
    if any(o.get("cs_map_splash") for o in out):
        weather.allow_overlap(scene)
    return out
