# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Blender meshes from decoded draw calls (:class:`source2.model.Part`)."""

import os

import bpy
import numpy as np


def material_name(path):
    return os.path.splitext(os.path.basename(path or "default"))[0] or "default"


def get_material(path, scope="", label=""):
    """Placeholder material per ``vmat`` path, shared between meshes.

    The shader setup is done by the material builder (phase 4); the
    source path is kept in ``["cs_map_vmat"]``. ``scope`` keeps separate
    materials for the same path: each map import (and its 3D skybox) has
    its own lightmap and rebuilds its materials, sharing them would
    overwrite another import's. ``label`` is appended to the name.
    """
    key = (path or "").lower()
    for mat in bpy.data.materials:
        if mat.get("cs_map_vmat") == key and mat.get("cs_map_scope", "") == scope:
            return mat
    name = material_name(path)
    mat = bpy.data.materials.new(f"{name} ({label})" if label else name)
    mat["cs_map_vmat"] = key
    if scope:
        mat["cs_map_scope"] = scope
    return mat


def _srgb_to_linear(c):
    c = np.clip(c, 0.0, None)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


TWIN_GAP = 0.02         # Source units (0.5 mm) between the two sides of a sheet


def _same_place(pos):
    """Index per vertex, equal for vertices at the same position (0.001 units)."""
    return np.unique(np.round(np.asarray(pos, np.float64) * 1000.0).astype(np.int64), axis=0,
                     return_inverse=True)[1].ravel()


def part_twins(pos, tris):
    """Move the two sides of sheets modelled as front and back triangles at
    the same place apart, each along its own normal. The game culls the back
    side; a Cycles ray hits either one and loses the sheet. Returns ``pos``."""
    key = _same_place(pos)[tris]
    first = np.argsort(key, axis=1)
    ordered = np.take_along_axis(key, first, axis=1)
    # winding: even or odd permutation of the sorted corners (012, 120, 201 are even)
    even = np.isin(first @ np.array([9, 3, 1]), (5, 15, 19))
    group = np.unique(ordered, axis=0, return_inverse=True)[1].ravel()
    n = int(group.max()) + 1 if len(group) else 0
    sides = np.bincount(group[even], minlength=n), np.bincount(group[~even], minlength=n)
    twin = tris[((sides[0] > 0) & (sides[1] > 0))[group]]
    if not len(twin):
        return pos
    a, b, c = (np.asarray(pos, np.float64)[twin[:, i]] for i in range(3))
    face = np.cross(b - a, c - a)
    way = np.zeros((len(pos), 3))
    for i in range(3):
        np.add.at(way, twin[:, i], face)
    size = np.linalg.norm(way, axis=1, keepdims=True)
    return (pos + way / np.maximum(size, 1e-12) * (size > 1e-9) * TWIN_GAP * 0.5).astype(np.float32)


def islands(count, tris):
    """Number of the connected piece per vertex, in order of the triangles.
    Pieces share vertices: two decals cut at the same edge stay apart."""
    label = np.arange(count)
    corners = np.asarray(tris)
    while True:
        low = label[corners].min(axis=1)
        new = label.copy()
        for i in range(3):
            np.minimum.at(new, corners[:, i], low)
        if (new == label).all():
            break
        label = new
    pieces, start = np.unique(label[corners[:, 0]], return_index=True)
    rank = np.zeros(count, np.int64)
    rank[pieces[np.argsort(start)]] = np.arange(len(pieces))
    return rank[label]


def build(name, parts, scale=1.0, tints=None, materials=None, scope="", label=""):
    """One mesh from several parts (draw calls), one material slot each.

    ``tints``: optional RGBA per part, written as face attribute ``Tint``.
    ``materials``: optional cache dict path -> Material.
    ``scope``, ``label``: material scope and name suffix, see :func:`get_material`.
    """
    if tints:
        tints = [t for p, t in zip(parts, tints) if len(p.triangles)]
    parts = [p for p in parts if len(p.triangles)]
    me = bpy.data.meshes.new(name)
    if not parts:
        return me
    counts = np.array([len(p.positions) for p in parts])
    offsets = np.concatenate(([0], np.cumsum(counts)[:-1]))
    nv = int(counts.sum())
    tris = np.concatenate([p.triangles + o for p, o in zip(parts, offsets)]).astype(np.int32)
    nt = len(tris)

    pos = part_twins(np.concatenate([p.positions for p in parts]).astype(np.float32), tris)
    if scale != 1.0:
        pos *= scale
    me.vertices.add(nv)
    me.vertices.foreach_set("co", pos.ravel())
    me.loops.add(nt * 3)
    me.loops.foreach_set("vertex_index", tris.ravel())
    me.polygons.add(nt)
    me.polygons.foreach_set("loop_start", np.arange(0, nt * 3, 3, dtype=np.int32))

    # materials: one slot per distinct vmat
    slots = {}
    part_slot = []
    for p in parts:
        key = (p.material or "").lower()
        if key not in slots:
            slots[key] = len(slots)
            if materials is not None:
                mat = materials.get(key)
                if mat is None:
                    mat = materials[key] = get_material(p.material, scope, label)
            else:
                mat = get_material(p.material, scope, label)
            me.materials.append(mat)
        part_slot.append(slots[key])
    if len(slots) > 1:
        tri_counts = [len(p.triangles) for p in parts]
        me.polygons.foreach_set("material_index", np.repeat(np.array(part_slot, np.int32), tri_counts))

    corner = tris.ravel()
    for uv_name in _names(parts, "uvs"):
        uv = _stack(parts, "uvs", uv_name, 2, 0.0)
        layer = me.uv_layers.new(name=uv_name)
        layer.data.foreach_set("uv", uv[corner].ravel())
    c_names = _names(parts, "colors")
    for c_name in c_names:
        col = _stack(parts, "colors", c_name, 4, 1.0 if c_name == "Color" else 0.0)
        attr = me.color_attributes.new(c_name, "FLOAT_COLOR", "POINT")
        attr.data.foreach_set("color", col.ravel())
    if "Color" not in c_names:
        # unpainted (alpha 0): a missing attribute reads alpha 1 in EEVEE
        # but 0 in Cycles, the vertex paint would turn black in EEVEE
        attr = me.color_attributes.new("Color", "BYTE_COLOR", "POINT")
        attr.data.foreach_set("color", np.zeros(nv * 4, np.float32))
    # per face tint, always present (white by default): shaders multiply it
    # unconditionally, a missing attribute would read as black in EEVEE
    if tints:
        face_tint = np.repeat(np.array(tints, np.float32), [len(p.triangles) for p in parts], axis=0)
    else:
        face_tint = np.ones((nt, 4), np.float32)
    if any(p.tint is not None for p in parts):
        # draw call tint (linear) on top of the placement tint (sRGB)
        dc = np.repeat(np.array([p.tint or (1.0, 1.0, 1.0, 1.0) for p in parts], np.float32),
                       [len(p.triangles) for p in parts], axis=0)
        face_tint[:, :3] = _linear_to_srgb(_srgb_to_linear(face_tint[:, :3]) * dc[:, :3])
        face_tint[:, 3] *= dc[:, 3]
    attr = me.attributes.new("Tint", "BYTE_COLOR", "FACE")
    attr.data.foreach_set("color_srgb", face_tint.ravel())

    if all(p.normals is not None for p in parts):
        nrm = np.concatenate([p.normals for p in parts]).astype(np.float32)
        attr = me.attributes.new("custom_normal", "FLOAT_VECTOR", "POINT")
        attr.data.foreach_set("vector", nrm.ravel())
    me.update()
    return me


def build_polygons(name, verts, sizes, indices, scale=1.0):
    """Plain mesh (no UVs / materials) from vertices and polygons.

    ``sizes`` corner count per polygon, ``indices`` all corners in order.
    Triangles: pass ``sizes = None`` and ``indices`` of shape (t, 3).
    """
    indices = np.asarray(indices, np.int32).ravel()
    if sizes is None:
        sizes = np.full(len(indices) // 3, 3, np.int32)
    sizes = np.asarray(sizes, np.int32)
    me = bpy.data.meshes.new(name)
    pos = np.asarray(verts, np.float32) * np.float32(scale)
    me.vertices.add(len(pos))
    me.vertices.foreach_set("co", pos.ravel())
    me.loops.add(len(indices))
    me.loops.foreach_set("vertex_index", indices)
    me.polygons.add(len(sizes))
    starts = np.zeros(len(sizes), np.int32)
    if len(sizes) > 1:
        starts[1:] = np.cumsum(sizes)[:-1]
    me.polygons.foreach_set("loop_start", starts)
    me.update()
    return me


def _names(parts, attr):
    """Attribute names of all parts, in first-seen order."""
    out = []
    for p in parts:
        for n in getattr(p, attr):
            if n not in out:
                out.append(n)
    return out


def _stack(parts, attr, name, width, fill):
    """One attribute over all parts; parts without it get ``fill``."""
    arrays = []
    for p in parts:
        a = getattr(p, attr).get(name)
        arrays.append(a if a is not None else np.full((len(p.positions), width), fill, np.float32))
    return np.concatenate(arrays).astype(np.float32)
