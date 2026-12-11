# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Depth of the water below its surface, for the depth dependent water fog
and color decay of csgo_water_fancy.

The game reads the scene depth behind the water surface. A Blender surface
shader cannot (EEVEE has no ray cast node), so the importer measures the
vertical depth to the bed once: water meshes are subdivided to a grid and
each vertex gets the distance straight down to the first solid surface as
point attribute ``WaterDepth`` (Source units). The shader turns it into
the distance along the view ray.

For the caustics each vertex also gets ``WaterBedLight``: how bright the
sun lights the bed below it (albedo luma x sun luma x N.L, 0 in shadow).
The game shows caustics only where the bed seen through the water is
bright."""

import bmesh
import bpy
import numpy as np
from mathutils import Vector

ATTRIBUTE = "WaterDepth"
BED_LIGHT = "WaterBedLight"
LUMA = (0.2126, 0.7152, 0.0722)
SUN_REACH = 32768.0      # Source units a shadow ray looks towards the sun
SHADER = "csgo_water_fancy"
GRID = 48.0              # target edge length in Source units
MAX_VERTICES = 60000     # per mesh; coarser grid beyond that
MAX_DEPTH = 2048.0       # Source units when nothing is below (open sea)
_PASSES = 12
FILL_STEPS = 2           # grid steps a missing depth is taken from hit neighbours
COVER = 512.0            # Source units: solid ground this close above = buried vertex


def is_water(me):
    mats = [m for m in me.materials if m is not None]
    return bool(mats) and all(m.get("cs_map_shader") == SHADER for m in mats)


def subdivide(me, edge):
    """Split edges longer than ``edge`` (Blender units) until none is, or
    the vertex budget is spent. Attributes are interpolated."""
    bm = bmesh.new()
    bm.from_mesh(me)
    try:
        for _ in range(_PASSES):
            long_edges = [e for e in bm.edges if e.calc_length() > edge]
            if not long_edges or len(bm.verts) + len(long_edges) > MAX_VERTICES:
                break
            bmesh.ops.subdivide_edges(bm, edges=long_edges, cuts=1, use_grid_fill=True)
            bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
        bm.to_mesh(me)
    finally:
        bm.free()
    me.update()


def _solid(obj, index):
    """Whether a ray hit on ``obj`` (polygon ``index``) stops at the bed."""
    if obj.hide_render or obj.data is None or not hasattr(obj.data, "polygons"):
        return False
    slots = obj.material_slots
    if not slots:
        return True
    mi = obj.data.polygons[index].material_index if index < len(obj.data.polygons) else 0
    mat = slots[mi].material if mi < len(slots) else None
    if mat is None:
        return True
    return mat.get("cs_map_shader") not in (SHADER, "tools") and not mat.get("cs_map_overlay")


def _solid_hit(scene, depsgraph, obj, start, direction, limit, eps):
    """(distance, object, polygon, normal) of the first solid surface along
    ``direction``, or None."""
    origin = start + direction * eps
    travelled = eps
    for _ in range(6):
        hit, loc, nor, idx, hobj, _m = scene.ray_cast(depsgraph, origin, direction, distance=limit - travelled)
        if not hit:
            return None
        travelled = (loc - start).length
        if hobj is not obj and _solid(hobj, idx):
            return travelled, hobj, idx, nor
        origin = loc + direction * eps
        travelled += eps
    return None


def _first_solid(scene, depsgraph, obj, start, direction, limit, eps):
    """Distance to the first solid surface along ``direction``, or None."""
    hit = _solid_hit(scene, depsgraph, obj, start, direction, limit, eps)
    return None if hit is None else hit[0]


def measure(scene, depsgraph, obj, scale, mw=None):
    """Vertical depth (Source units) below each vertex of a water object
    (world matrix ``mw``, default its current one), and whether a vertex
    without a bed below lies under solid ground (the water mesh runs into
    the terrain or a wall)."""
    me = obj.data
    mw = obj.matrix_world if mw is None else mw
    down = Vector((0.0, 0.0, -1.0))
    eps = 0.01 * scale
    out = np.full(len(me.vertices), MAX_DEPTH, np.float32)
    buried = np.zeros(len(me.vertices), bool)
    for i, v in enumerate(me.vertices):
        start = mw @ v.co
        d = _first_solid(scene, depsgraph, obj, start, down, MAX_DEPTH * scale, eps)
        if d is not None:
            out[i] = d / scale
        else:
            buried[i] = _first_solid(scene, depsgraph, obj, start, -down, COVER * scale, eps) is not None
    return out, buried


def _casts_shadow(obj, index):
    """Whether a ray hit on ``obj`` blocks the sun: solid and not blended
    (effect cards, glass)."""
    if not _solid(obj, index):
        return False
    slots = obj.material_slots
    if not slots:
        return True
    mi = obj.data.polygons[index].material_index if index < len(obj.data.polygons) else 0
    mat = slots[mi].material if mi < len(slots) else None
    return mat is None or getattr(mat, "surface_render_method", "") != "BLENDED"


def _shadow(scene, depsgraph, obj, start, direction, limit, eps):
    """None if nothing blocks ``direction``, else whether the first blocker
    is hit from behind (the start lies under or inside it)."""
    origin = start + direction * eps
    travelled = eps
    for _ in range(8):
        hit, loc, nor, idx, hobj, _m = scene.ray_cast(depsgraph, origin, direction, distance=limit - travelled)
        if not hit:
            return None
        travelled = (loc - start).length
        if hobj is not obj and _casts_shadow(hobj, idx):
            return nor.dot(direction) > 0.0
        origin = loc + direction * eps
        travelled += eps
    return None


def sunlit(scene, depsgraph, obj, depth, scale, sun, mw=None):
    """Whether the bed ``depth`` Source units below each vertex sees the sun
    (unit direction towards it): 1.0 lit, 0.0 in shadow, NaN where the bed
    point lies under or inside geometry (the water mesh runs under the
    bank) or nothing is below."""
    me = obj.data
    mw = obj.matrix_world if mw is None else mw
    towards = Vector(sun).normalized()
    eps = 0.01 * scale
    out = np.full(len(me.vertices), np.nan, np.float32)
    for i, v in enumerate(me.vertices):
        if depth[i] >= MAX_DEPTH:
            continue
        bed = mw @ v.co - Vector((0.0, 0.0, float(depth[i]) * scale - eps))
        back = _shadow(scene, depsgraph, obj, bed, towards, SUN_REACH * scale, eps)
        if back is None:
            out[i] = 1.0
        elif not back:
            out[i] = 0.0
    return out


def _srgb_to_linear(c):
    c = np.asarray(c, np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _image_luma(img, cache):
    """Mean linear luma of an image (sRGB bytes are linearized)."""
    key = ("image", img.name)
    if key in cache:
        return cache[key]
    luma = None
    try:
        w, h = img.size
        if w and h and img.channels >= 3:
            px = np.zeros(w * h * img.channels, np.float32)
            img.pixels.foreach_get(px)
            rgb = px.reshape(-1, img.channels)[::max(1, w * h // 65536), :3]
            if img.colorspace_settings.name == "sRGB" and not img.is_float:
                rgb = _srgb_to_linear(rgb)
            luma = float(np.clip(rgb, 0.0, None).mean(axis=0) @ np.asarray(LUMA))
    except (RuntimeError, ValueError):
        luma = None
    cache[key] = luma
    return luma


def albedo_luma(mat, cache):
    """Linear luma of a material's albedo: the mean of its color textures
    (nodes labelled g_tColor*), else its Base Color, else 0.5."""
    if mat is None:
        return 0.5
    key = ("material", mat.name)
    if key in cache:
        return cache[key]
    value = None
    if mat.node_tree is not None:
        lumas = [_image_luma(n.image, cache) for n in mat.node_tree.nodes
                 if n.type == "TEX_IMAGE" and n.image is not None and n.label.startswith("g_tColor")]
        lumas = [x for x in lumas if x is not None]
        if lumas:
            value = sum(lumas) / len(lumas)
        else:
            bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf is not None:
                value = float(np.asarray(bsdf.inputs["Base Color"].default_value[:3]) @ np.asarray(LUMA))
    if value is None:
        value = 0.5
    cache[key] = value
    return value


def bed_light(scene, depsgraph, obj, depth, scale, sun, sun_color, lit, mw=None, cache=None):
    """Brightness of the bed below each vertex as the game sees it through
    the water: albedo luma x sun luma x max(N.L, 0) x ``lit`` (the
    ``sunlit`` values; NaN stays NaN)."""
    me = obj.data
    mw = obj.matrix_world if mw is None else mw
    cache = {} if cache is None else cache
    towards = Vector(sun).normalized()
    down = Vector((0.0, 0.0, -1.0))
    sun_luma = float(np.asarray(sun_color[:3]) @ np.asarray(LUMA))
    eps = 0.01 * scale
    out = np.full(len(me.vertices), np.nan, np.float32)
    for i, v in enumerate(me.vertices):
        if np.isnan(lit[i]):
            continue
        if lit[i] <= 0.0:
            out[i] = 0.0
            continue
        hit = _solid_hit(scene, depsgraph, obj, mw @ v.co, down, (float(depth[i]) + 1.0) * scale + 2 * eps, eps)
        if hit is None:
            continue
        _d, hobj, idx, nor = hit
        slots = hobj.material_slots
        mi = hobj.data.polygons[idx].material_index if idx < len(hobj.data.polygons) else 0
        mat = slots[mi].material if mi < len(slots) else None
        n_l = max(nor.normalized().dot(towards), 0.0)
        out[i] = albedo_luma(mat, cache) * sun_luma * n_l * float(lit[i])
    return out


def spread(values, edges, steps=FILL_STEPS):
    """NaN values next to known ones take the mean of those, for ``steps``
    rings; the rest become 0."""
    values = np.asarray(values, np.float32).copy()
    edges = np.asarray(edges, np.int64).reshape(-1, 2)
    a, b = edges[:, 0], edges[:, 1]
    for _ in range(steps):
        known = ~np.isnan(values)
        if known.all() or not known.any():
            break
        total = np.zeros(len(values), np.float64)
        count = np.zeros(len(values), np.int64)
        for u, v in ((a, b), (b, a)):
            ok = known[v] & ~known[u]
            np.add.at(total, u[ok], values[v[ok]])
            np.add.at(count, u[ok], 1)
        fill = count > 0
        if not fill.any():
            break
        values[fill] = (total[fill] / count[fill]).astype(np.float32)
    return np.nan_to_num(values, nan=0.0)


def fill_missing(depth, edges, steps=FILL_STEPS, buried=None):
    """Vertices without a bed below (MAX_DEPTH) next to measured ones take
    the mean of those, for ``steps`` rings: edge vertices inside a wall or
    over a ledge would otherwise smear the open sea depth into the shallow
    water. Wider areas without a bed stay deep, except ``buried`` vertices
    (under solid ground), which are filled however far they reach."""
    depth = np.asarray(depth, np.float32).copy()
    edges = np.asarray(edges, np.int64).reshape(-1, 2)
    if not len(edges):
        return depth
    buried = np.zeros(len(depth), bool) if buried is None else np.asarray(buried, bool)
    a, b = edges[:, 0], edges[:, 1]
    for ring in range(len(depth)):
        known = depth < MAX_DEPTH
        if known.all() or not known.any():
            break
        open_ = ~known if ring < steps else ~known & buried
        total = np.zeros(len(depth), np.float64)
        count = np.zeros(len(depth), np.int64)
        for u, v in ((a, b), (b, a)):
            ok = known[v] & open_[u]
            np.add.at(total, u[ok], depth[v[ok]])
            np.add.at(count, u[ok], 1)
        fill = count > 0
        if not fill.any():
            break
        depth[fill] = (total[fill] / count[fill]).astype(np.float32)
    return depth


def welded(me, scale):
    """Index of each vertex among the distinct positions (water meshes come
    as loose triangles) and the edges between those positions."""
    co = np.zeros(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    key = np.round(co.reshape(-1, 3) / (0.1 * scale)).astype(np.int64)
    _u, inv = np.unique(key, axis=0, return_inverse=True)
    edges = np.zeros(len(me.edges) * 2, np.int64)
    me.edges.foreach_get("vertices", edges)
    return inv.reshape(-1), inv.reshape(-1)[edges].reshape(-1, 2)


def add_depth(scene, meshes, scale, sun=None, sun_color=(1.0, 1.0, 1.0)):
    """Subdivide the water meshes and store ``WaterDepth`` (and with a
    ``sun`` direction ``WaterBedLight``, lit by
    ``sun_color``, linear color x irradiance). Meshes shared by several objects are
    measured under their first object."""
    users = {}
    for obj in scene.objects:
        if obj.type == "MESH" and obj.data in meshes and obj.data not in users:
            users[obj.data] = obj
    water = [me for me in meshes if is_water(me) and me in users and len(me.vertices)]
    for me in water:
        subdivide(me, GRID * scale)
    if not water:
        return 0
    # water volumes are closed meshes whose bottom lies on the bed: a ray
    # skipping it would miss the coplanar bed, so all water is hidden
    bpy.context.evaluated_depsgraph_get()       # world matrices of new objects
    matrices = {me: users[me].matrix_world.copy() for me in water}
    hidden = [o for o in scene.objects if o.type == "MESH" and not o.hide_viewport and is_water(o.data)]
    for o in hidden:
        o.hide_viewport = True
    cache = {}
    try:
        depsgraph = bpy.context.evaluated_depsgraph_get()
        depsgraph.update()
        for me in water:
            depth, buried = measure(scene, depsgraph, users[me], scale, matrices[me])
            inv, edges = welded(me, scale)
            n = inv.max() + 1
            wd = np.full(n, MAX_DEPTH, np.float32)
            np.minimum.at(wd, inv, depth)
            wb = np.zeros(n, bool)
            np.logical_or.at(wb, inv, buried)
            depth = fill_missing(wd, edges, buried=wb)[inv]
            attr = me.attributes.get(ATTRIBUTE) or me.attributes.new(ATTRIBUTE, "FLOAT", "POINT")
            attr.data.foreach_set("value", depth)
            if sun is not None:
                lit = sunlit(scene, depsgraph, users[me], depth, scale, sun, matrices[me])
                bright = bed_light(scene, depsgraph, users[me], depth, scale, sun, sun_color, lit,
                                   matrices[me], cache)
                wl = np.full(n, np.nan, np.float32)
                wl[inv] = bright
                bright = spread(wl, edges)[inv]
                attr = me.attributes.get(BED_LIGHT) or me.attributes.new(BED_LIGHT, "FLOAT", "POINT")
                attr.data.foreach_set("value", bright)
    finally:
        for o in hidden:
            o.hide_viewport = False
    return len(water)
