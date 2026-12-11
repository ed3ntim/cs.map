# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Region picker: radar image planes and selection boxes in the scene.

The radar lies at its true world position (``resource/overviews``), so
boxes drawn over it in top view select the same area of the map. Boxes
are empties (display: cube) tagged with ``cs_map_region = <map>``; any
number of them, moved, scaled or rotated about Z, form the region.
"""

import bpy
import numpy as np
from mathutils import Vector

from ..library import textures
from ..source2 import region as regions

TAG = "cs_map_region"
PICKER = "{} Region"


def picker_collection(context, map_name):
    name = PICKER.format(map_name)
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        col[TAG] = map_name
        col.hide_render = True
    if col.name not in context.scene.collection.children:
        context.scene.collection.children.link(col)
    return col


def _radar_material(image, name):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = image
    em = nt.nodes.new("ShaderNodeEmission")
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(tex.outputs["Color"], em.inputs["Color"])
    nt.links.new(tex.outputs["Alpha"], mix.inputs["Fac"])
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(em.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"
    return mat


def radar_planes(context, game, map_name, scale, z=None):
    """Radar image planes at their world position. Returns the objects."""
    ov = game.overview(map_name)
    paths = game.radar_paths(map_name)
    if ov is None or not paths:
        raise ValueError(f"{map_name}: no radar or overview")
    if z is None:
        z = world_floor(game, map_name)
    col = picker_collection(context, map_name)
    out = []
    for k, (level, path) in enumerate(paths):
        name = f"{map_name} radar {level}"
        obj = bpy.data.objects.get(name)
        if obj is None:
            img = radar_image(game, map_name, level, path)
            x0, y1 = ov.radar_to_world(0, 0)
            x1, y0 = ov.radar_to_world(1024, 1024)
            me = bpy.data.meshes.new(name)
            me.from_pydata([(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0)], [], [(0, 1, 2, 3)])
            me.transform(_scale_matrix(scale))
            uv = me.uv_layers.new(name="UVMap")
            for i, c in enumerate([(0, 0), (1, 0), (1, 1), (0, 1)]):
                uv.data[i].uv = c
            me.materials.append(_radar_material(img, name))
            obj = bpy.data.objects.new(name, me)
            obj[TAG] = map_name
            obj["cs_map_radar"] = level
            obj.hide_select = True
            col.objects.link(obj)
        obj.location.z = (z - 16.0 * k) * scale
        obj.hide_set(k > 0)          # lower level radar hidden at first
        out.append(obj)
    return out


def _scale_matrix(scale):
    from mathutils import Matrix
    return Matrix.Scale(scale, 4)


def world_z(game, map_name):
    """(lowest, highest) Z of the world bounds in Source units."""
    try:
        w = game.resource(f"maps/{map_name}/world.vwrld", map_name).kv("DATA")
        nodes = w.get("m_worldNodes", [])
        return (min(float(n["m_vMinBounds"][2]) for n in nodes),
                max(float(n["m_vMaxBounds"][2]) for n in nodes))
    except Exception:
        return -1024.0, 1024.0


def world_floor(game, map_name):
    """Lowest Z of the world bounds (Source units), a bit below."""
    return world_z(game, map_name)[0] - 16.0


def radar_image(game, map_name, level, path):
    """Blender image of a radar level (loaded once)."""
    name = f"{map_name} radar {level}"
    img = bpy.data.images.get(name)
    if img is None:
        img = bpy.data.images.load(textures.dds_file(game, path, map_name, 1024), check_existing=True)
        img.name = name
    return img


def add_box(context, map_name, lo, hi, scale, name=None):
    """Selection box (empty) from lo..hi in Source units."""
    col = picker_collection(context, map_name)
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    obj = bpy.data.objects.new(name or f"{map_name} box", None)
    obj.empty_display_type = "CUBE"
    obj.empty_display_size = 1.0
    obj.location = Vector((lo + hi) * 0.5 * scale)
    obj.scale = Vector(np.maximum((hi - lo) * 0.5 * scale, 1e-3))
    obj.show_in_front = True
    obj[TAG] = map_name
    col.objects.link(obj)
    return obj


def boxes(scene, map_name):
    """Selection box empties of a map in the scene."""
    return [o for o in scene.objects
            if o.type == "EMPTY" and o.get(TAG) == map_name and o.empty_display_type == "CUBE"]


def scene_region(scene, map_name, scale):
    """Region (Source units) from the boxes in the scene, None without boxes."""
    objs = boxes(scene, map_name)
    if not objs:
        return None
    for vl in scene.view_layers:     # matrix_world of new or moved boxes
        vl.update()
    out = []
    for o in objs:
        corners = np.array([tuple(o.matrix_world @ Vector((x, y, z)))
                            for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) / scale
        out.append((corners.min(axis=0), corners.max(axis=0)))
    return regions.Region(out)


_callouts = {}


def callouts(game, map_name):
    """{place name: [(lo, hi)]} (cached per map)."""
    if map_name not in _callouts:
        from ..source2 import entities, world
        w = game.resource(f"maps/{map_name}/world.vwrld", map_name).kv("DATA")
        _callouts[map_name] = regions.callouts(game, map_name, entities.entities(game, map_name, w))
    return _callouts[map_name]
