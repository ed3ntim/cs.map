# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Optional irradiance volume for EEVEE in the relit mode.

EEVEE does not occlude the world's diffuse light without one, so interiors
come out too bright (Cycles traces the scene and ignores the volume). One
light probe volume covers the map and is baked once at import."""

import bpy
import numpy as np

NAME = "cs_map Irradiance"
PERCENTILE = 1.0         # outliers (backdrop geometry) stay outside the box
SAMPLES = 40000          # grid budget; EEVEE fails to allocate from about 200k
MIN_RESOLUTION = 4
MAX_RESOLUTION = 256     # limit of the light probe property
POINTS_PER_MESH = 200
ENGINE = "BLENDER_EEVEE"


def bounds(points):
    """Center and size of the box around the points, outliers left out."""
    points = np.asarray(points, np.float64).reshape(-1, 3)
    lo, hi = np.percentile(points, (PERCENTILE, 100.0 - PERCENTILE), axis=0)
    return (lo + hi) / 2, np.maximum(hi - lo, 1e-3)


def resolution(size):
    """Grid resolution with about cubic cells within the sample budget."""
    size = np.asarray(size, np.float64)
    step = (size.prod() / SAMPLES) ** (1 / 3)
    while True:
        res = np.clip(np.round(size / step), MIN_RESOLUTION, MAX_RESOLUTION).astype(int)
        if res.prod() <= SAMPLES * 1.1:
            return tuple(int(r) for r in res)
        step *= 1.05


def _points(objects):
    out = []
    for o in objects:
        if o.type != "MESH" or o.hide_render or not len(o.data.vertices):
            continue
        co = np.empty(len(o.data.vertices) * 3, np.float32)
        o.data.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)[::max(1, len(o.data.vertices) // POINTS_PER_MESH)]
        mw = np.array(o.matrix_world)
        out.append(co @ mw[:3, :3].T + mw[:3, 3])
    return np.concatenate(out) if out else None


def add(objects, collection):
    """Light probe volume around the objects, not baked yet, or None."""
    bpy.context.view_layer.update()         # world matrices of new objects
    points = _points(objects)
    if points is None:
        return None
    center, size = bounds(points)
    probe = bpy.data.lightprobes.new(NAME, "VOLUME")
    probe.resolution_x, probe.resolution_y, probe.resolution_z = resolution(size)
    obj = bpy.data.objects.new(NAME, probe)
    obj.location = center
    obj.scale = size / 2
    collection.objects.link(obj)
    return obj


def bake(context, obj):
    """Bake the volume (blocking). The operator only runs with EEVEE."""
    scene = context.scene
    engine = scene.render.engine
    context.view_layer.update()
    scene.render.engine = ENGINE
    try:
        with context.temp_override(object=obj, active_object=obj, selected_objects=[obj]):
            if "FINISHED" not in bpy.ops.object.lightprobe_cache_bake(subset="ACTIVE"):
                raise RuntimeError("bake cancelled")
    finally:
        scene.render.engine = engine
