# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""The game's reflection cubemaps for metal seen in reflections.

The game lights the reflections of metal with the cubemap captured
nearby (``env_combined_light_probe_volume``: ``cubemaptexture``, one
slice ``array_index`` of a BC6H cube array). Cycles traces them instead:
in a closed space (a vent duct, a pipe) metal mirrors metal mirrors
metal until the glossy bounces run out, and the inside goes black.

Here metal looks as usual to the camera and in the first reflection (a
floor mirroring a grate on it). Deeper in (Cycles: glossy depth 2 and
more) and for EEVEE's probes it stops mirroring and shines with the
cubemap of its place instead, as the game draws it: albedo x metalness x
cubemap in the reflected direction, sharp or blurred by roughness. That
ends the chain two bounces in, with the game's light.

The cubemaps become two atlases of equirectangular tiles (sharp and
blurred) in the cache; each face (meshes of one object) or object
(shared meshes) gets the tile of the smallest cubemap box around it
(``OBJECT_INDEX``), else of the nearest.
"""

import math
import os
import struct

import bpy
import numpy as np
from mathutils import Vector

from ..library import sky
from ..library.textures import cache_file
from ..source2.vtex import CUBE, DXGI, VTex
from . import wind

OBJECT_INDEX = "cs_map_cubemap"     # face attribute or object property: atlas tile + 1, 0 / missing: none
GROUP = "cs_map Cubemap Reflection"
FRAME = "cs_map Cubemap"
# (mip, tile width): sharp, blurred. The game's mips are filtered for a
# rising roughness, mip = roughness x (mips - 1) with 7 mips
LEVELS = ((2, 256), (5, 32))
BLUR_FROM, BLUR_TO = 2.0 / 6.0, 5.0 / 6.0   # roughness range blending sharp into blurred
PAD = 1                              # border pixels per tile (no bleeding between tiles)


def grid(n):
    """(columns, rows) of an atlas of ``n`` tiles."""
    cols = max(1, math.ceil(math.sqrt(n)))
    return cols, max(1, math.ceil(n / cols))


def _cube_dds(tex, data, index, mip):
    """A one-cube DDS of slice ``index`` from mip ``mip`` data of a cube array."""
    w, h, d = tex.mip_dims(mip)
    face = len(data) // d
    part = data[face * 6 * index:face * 6 * (index + 1)]
    pf = struct.pack("<II4sIIIII", 32, 0x4, b"DX10", 0, 0, 0, 0, 0)
    hdr = struct.pack("<4sIIIIIII", b"DDS ", 124, 0x1 | 0x2 | 0x4 | 0x1000 | 0x80000, h, w, face, 0, 1)
    hdr += b"\0" * 44 + pf + struct.pack("<IIIII", 0x1008, 0xFE00, 0, 0, 0)
    return hdr + struct.pack("<IIIII", DXGI[tex.fmt], 3, 4, 1, 0) + part


def tile_rgb(faces, width):
    """Equirect tile ``width`` x ``width / 2`` with a border of PAD, rows bottom up."""
    eq = sky.equirect(faces, width)[::-1]
    return np.pad(eq, ((PAD, PAD), (PAD, PAD), (0, 0)), mode="edge")


def build_atlas(tiles, width):
    """Tiles (each (h + 2 PAD, width + 2 PAD, 3)) into one image array, rows bottom up."""
    cols, rows = grid(len(tiles))
    tw, th = width + 2 * PAD, width // 2 + 2 * PAD
    out = np.zeros((rows * th, cols * tw, 3), np.float32)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        out[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = t
    return out


def _save(path, rgb):
    h, w = rgb.shape[:2]
    img = bpy.data.images.new("cs_map_cubemap_tmp", w, h, float_buffer=True)
    try:
        px = np.concatenate([rgb, np.ones((h, w, 1), np.float32)], axis=-1)
        img.pixels.foreach_set(px.ravel())
        img.filepath_raw = path
        img.file_format = "OPEN_EXR"
        img.save()
    finally:
        bpy.data.images.remove(img)


def atlas_files(game, map_name, sources):
    """Cached atlases (sharp, blurred) of the cube slices ``sources``
    [(vtex path, slice)], one tile each in that order."""
    key = repr(sources)
    paths = [cache_file(f"cubemaps_{map_name}", f"atlas{mip}:{key}", ".exr", game.origin(sources[0][0], map_name))
             for mip, _w in LEVELS]
    if all(os.path.isfile(p) for p in paths):
        return paths
    texs = {}
    tiles = [[] for _ in LEVELS]
    for path, index in sources:
        if path not in texs:
            tex = VTex.from_resource(game.resource(path, map_name))
            if not tex.flags & CUBE:
                raise ValueError(f"{path} is not a cubemap")
            texs[path] = (tex, {})
        tex, mips = texs[path]
        for k, (mip, width) in enumerate(LEVELS):
            m = min(mip, tex.mips - 1)
            if m not in mips:
                mips[m] = tex.read_mip(m)
            dds = paths[k][:-4] + ".dds"
            with open(dds, "wb") as fh:
                fh.write(_cube_dds(tex, mips[m], index, m))
            try:
                faces = sky._load_faces(dds)
            finally:
                os.remove(dds)
            tiles[k].append(tile_rgb(faces, width))
    for k, (_mip, width) in enumerate(LEVELS):
        tmp = paths[k][:-4] + ".tmp.exr"
        _save(tmp, build_atlas(tiles[k], width))
        os.replace(tmp, paths[k])
    return paths


def pick_many(cubes, points):
    """Per point (n, 3, game units): index in ``cubes`` of the smallest one
    containing it, else of the nearest."""
    pts = np.asarray(points, np.float64).reshape(-1, 3)
    best = np.full(len(pts), -1, np.int64)
    best_size = np.full(len(pts), np.inf)
    near = np.zeros(len(pts), np.int64)
    near_d = np.full(len(pts), np.inf)
    for i, c in enumerate(cubes):
        d = pts - c.origin
        dist = np.einsum("ij,ij->i", d, d)
        closer = dist < near_d
        near[closer], near_d[closer] = i, dist[closer]
        if c.box is None:
            inside = dist <= c.radius ** 2
        else:
            local = d @ c.rotation if c.rotation is not None else d
            lo, hi = c.box
            inside = np.all((local >= lo) & (local <= hi), axis=1)
        better = inside & (c.size < best_size)
        best[better], best_size[better] = i, c.size
    return np.where(best >= 0, best, near)


def pick(cubes, pos):
    """Index in ``cubes`` of the smallest one containing ``pos``, else the nearest."""
    return int(pick_many(cubes, [pos])[0])


def assign(objects, cubes, tiles, scale):
    """Stores 1 + the tile (``tiles[i]`` for ``cubes[i]``) of the cubemap
    where each object lies: per face (FACE_INDEX) on meshes of one object,
    which are often whole stretches of the map, per object
    (OBJECT_INDEX, the middle of its bounds) on shared meshes."""
    tiles = np.asarray(tiles, np.int64)
    for obj in objects:
        if obj.type != "MESH":
            continue
        me = obj.data
        if me.users == 1 and len(me.polygons):
            n = len(me.polygons)
            centers = np.empty(n * 3, np.float32)
            me.polygons.foreach_get("center", centers)
            m = np.array(obj.matrix_world, np.float64)
            world = centers.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
            values = (tiles[pick_many(cubes, world / scale)] + 1).astype(np.float32)
            attr = me.attributes.get(OBJECT_INDEX)
            if attr is not None:
                me.attributes.remove(attr)
            me.attributes.new(OBJECT_INDEX, "FLOAT", "FACE").data.foreach_set("value", values)
            continue
        mid = sum((obj.matrix_world @ Vector(c) for c in obj.bound_box), Vector()) / 8.0
        obj[OBJECT_INDEX] = float(tiles[pick(cubes, [c / scale for c in mid])] + 1)


def reflection_group(images, count, name=GROUP):
    """Node group: Index, Roughness -> the cubemap color in the mirrored
    view direction. ``images``: (sharp, blurred) atlases of ``count``
    tiles. One per map (``name``), made once."""
    g = bpy.data.node_groups.get(name)
    if g is not None:
        return g
    t = wind.Tree(name, ("Index", "Roughness"))
    t.group.interface.new_socket("Color", in_out="OUTPUT", socket_type="NodeSocketColor")
    geo = t.nodes.new("ShaderNodeNewGeometry").outputs
    view = t.vec("SCALE", geo["Incoming"])
    view.node.inputs["Scale"].default_value = -1.0
    r = t.vec("REFLECT", view, geo["Normal"])
    x, y, z = t.split(r)
    # Blender's equirect: u = 0.5 - atan2(y, x) / 2pi, v = atan2(z, |xy|) / pi + 0.5
    u = t.math("SUBTRACT", 0.5, t.math("DIVIDE", t.math("ARCTAN2", y, x), 2.0 * math.pi))
    flat = t.math("SQRT", t.math("ADD", t.math("MULTIPLY", x, x), t.math("MULTIPLY", y, y)))
    v = t.math("ADD", t.math("DIVIDE", t.math("ARCTAN2", z, flat), math.pi), 0.5)
    cols, rows = grid(count)
    index = t.math("ROUND", t.inputs["Index"])
    col = t.math("FLOORED_MODULO", index, cols)
    row = t.math("FLOOR", t.math("DIVIDE", index, cols))
    colors = []
    for img, (_mip, width) in zip(images, LEVELS):
        tw, th = width + 2 * PAD, width // 2 + 2 * PAD
        # inside the tile, half a pixel off its padded border
        uu = t.math("MULTIPLY_ADD", u, width / tw, (PAD / tw))
        vv = t.math("MULTIPLY_ADD", v, (width // 2) / th, (PAD / th))
        su = t.math("DIVIDE", t.math("ADD", col, uu), cols)
        sv = t.math("DIVIDE", t.math("ADD", row, vv), rows)
        tex = t.node("ShaderNodeTexImage", t.xyz(su, sv, 0.0), image=img, extension="EXTEND")
        colors.append(tex.outputs["Color"])
    blur = t.node("ShaderNodeMapRange", t.inputs["Roughness"], BLUR_FROM, BLUR_TO, 0.0, 1.0).outputs[0]
    mix = t.node("ShaderNodeMix", data_type="RGBA")
    t.links.new(blur, mix.inputs["Factor"])
    t.links.new(colors[0], mix.inputs[6])
    t.links.new(colors[1], mix.inputs[7])
    t.links.new(mix.outputs[2], t.nodes.new("NodeGroupOutput").inputs["Color"])
    return t.group


def _socket(tree, node, sock):
    """What feeds ``sock``: its linked output, or a constant node with its value."""
    if sock.is_linked:
        return sock.links[0].from_socket
    if sock.type == "RGBA":
        n = tree.nodes.new("ShaderNodeRGB")
        n.outputs[0].default_value = sock.default_value
    else:
        n = tree.nodes.new("ShaderNodeValue")
        n.outputs[0].default_value = sock.default_value
    n.location = (node.location.x - 300, node.location.y)
    return n.outputs[0]


def add_reflection(mat, group):
    """Metal of ``mat`` seen by rays other than the camera's: no mirror,
    shines with the cubemap instead. Idempotent; False if nothing to do."""
    tree = mat.node_tree
    if tree is None or mat.get("cs_map_cubemap"):
        return False
    bsdf = next((n for n in tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
    if bsdf is None:
        return False
    metal_in = bsdf.inputs["Metallic"]
    if not metal_in.is_linked and metal_in.default_value <= 0.0:
        return False
    nodes, links = tree.nodes, tree.links
    frame = nodes.new("NodeFrame")
    frame.label = frame.name = FRAME
    x0, y0 = bsdf.location.x - 700, bsdf.location.y + 900

    def node(kind, x, y, **props):
        n = nodes.new(kind)
        n.location = (x0 + x, y0 + y)
        n.parent = frame
        for key, value in props.items():
            setattr(n, key, value)
        return n

    metal = _socket(tree, bsdf, metal_in)
    base = _socket(tree, bsdf, bsdf.inputs["Base Color"])
    rough = _socket(tree, bsdf, bsdf.inputs["Roughness"])
    path = node("ShaderNodeLightPath", 0, 0).outputs
    camera = path["Is Camera Ray"]
    # per face or per object, only one of the two is set (a missing one reads 0)
    per_face = node("ShaderNodeAttribute", -200, 400, attribute_type="GEOMETRY", attribute_name=OBJECT_INDEX)
    per_object = node("ShaderNodeAttribute", -200, 250, attribute_type="OBJECT", attribute_name=OBJECT_INDEX)
    either = node("ShaderNodeMath", 0, 300, operation="ADD")
    links.new(per_face.outputs["Fac"], either.inputs[0])
    links.new(per_object.outputs["Fac"], either.inputs[1])
    idx = either.outputs[0]
    has = node("ShaderNodeMath", 0, 150, operation="MINIMUM")       # objects without a cubemap stay as they are
    links.new(idx, has.inputs[0])
    has.inputs[1].default_value = 1.0
    # the first mirror image still mirrors (a floor reflecting a grate on
    # it, the first wall of a duct); deeper ones (Cycles: glossy depth 2+)
    # and EEVEE's probes (depth 0, no camera ray) take the cubemap
    first = node("ShaderNodeMath", 200, 150, operation="COMPARE")
    links.new(path["Glossy Depth"], first.inputs[0])
    first.inputs[1].default_value = 1.0
    first.inputs[2].default_value = 0.5
    direct = node("ShaderNodeMath", 200, 0, operation="MAXIMUM")
    links.new(camera, direct.inputs[0])
    links.new(first.outputs[0], direct.inputs[1])
    not_camera = node("ShaderNodeMath", 350, 100, operation="SUBTRACT")
    not_camera.inputs[0].default_value = 1.0
    links.new(direct.outputs[0], not_camera.inputs[1])
    other = node("ShaderNodeMath", 350, 0, operation="MULTIPLY")
    links.new(not_camera.outputs[0], other.inputs[0])
    links.new(has.outputs[0], other.inputs[1])
    # the camera sees the metal; other rays a plain surface ...
    share = node("ShaderNodeMath", 350, -300, operation="MULTIPLY")
    links.new(metal, share.inputs[0])
    links.new(other.outputs[0], share.inputs[1])
    seen = node("ShaderNodeMath", 500, -150, operation="SUBTRACT")
    links.new(metal, seen.inputs[0])
    links.new(share.outputs[0], seen.inputs[1])
    links.new(seen.outputs[0], metal_in)
    # ... whose diffuse share is what is not metal
    dim = node("ShaderNodeMix", 500, -300, data_type="RGBA", blend_type="MULTIPLY")
    links.new(share.outputs[0], dim.inputs["Factor"])
    links.new(base, dim.inputs[6])
    dim.inputs[7].default_value = (0.0, 0.0, 0.0, 1.0)
    links.new(dim.outputs[2], bsdf.inputs["Base Color"])
    # ... and which shines with the cubemap: albedo x metal x cubemap
    cube = node("ShaderNodeGroup", 200, 300, node_tree=group)
    tile = node("ShaderNodeMath", 100, 400, operation="SUBTRACT")
    links.new(idx, tile.inputs[0])
    tile.inputs[1].default_value = 1.0
    links.new(tile.outputs[0], cube.inputs["Index"])
    links.new(rough, cube.inputs["Roughness"])
    tint = node("ShaderNodeMix", 400, 300, data_type="RGBA", blend_type="MULTIPLY")
    tint.inputs["Factor"].default_value = 1.0
    links.new(cube.outputs["Color"], tint.inputs[6])
    links.new(base, tint.inputs[7])
    # seen in reflections and through glass only: no light for diffuse
    # surfaces around (metal lights nothing diffusely, the cubemap holds
    # the bounces already)
    mirrored = node("ShaderNodeMath", 350, 600, operation="MAXIMUM")
    links.new(path["Is Glossy Ray"], mirrored.inputs[0])
    links.new(path["Is Transmission Ray"], mirrored.inputs[1])
    amount = node("ShaderNodeMath", 500, 600, operation="MULTIPLY")
    links.new(share.outputs[0], amount.inputs[0])
    links.new(mirrored.outputs[0], amount.inputs[1])
    shine = node("ShaderNodeVectorMath", 600, 300, operation="SCALE")
    links.new(tint.outputs[2], shine.inputs[0])
    links.new(amount.outputs[0], shine.inputs["Scale"])
    # added to the emission there is (lightmap, self illumination)
    e_col, e_str = bsdf.inputs["Emission Color"], bsdf.inputs["Emission Strength"]
    old = node("ShaderNodeVectorMath", 600, 500, operation="SCALE")
    links.new(_socket(tree, bsdf, e_col), old.inputs[0])
    links.new(_socket(tree, bsdf, e_str), old.inputs["Scale"])
    add = node("ShaderNodeVectorMath", 800, 400, operation="ADD")
    links.new(old.outputs[0], add.inputs[0])
    links.new(shine.outputs[0], add.inputs[1])
    if e_str.is_linked:
        links.remove(e_str.links[0])
    e_str.default_value = 1.0
    links.new(add.outputs[0], e_col)
    # no light source for Cycles' light sampling: the floor around would
    # pick up the shine as direct light
    if hasattr(mat, "cycles"):
        mat.cycles.emission_sampling = "NONE"
    mat["cs_map_cubemap"] = True
    return True


def apply(game, map_name, cubes, materials, objects, scale, errors=None):
    """Cubemap reflections for the metal of ``materials`` on ``objects``.
    Returns the number of materials with them."""
    cubes = [c for c in cubes if c.texture]
    if not cubes:
        return 0
    sources = sorted({(c.texture, c.index) for c in cubes})
    try:
        paths = atlas_files(game, map_name, sources)
    except Exception as exc:  # noqa: BLE001 - reflections are optional
        if errors is not None:
            errors.append(("cubemaps", str(exc)))
        return 0
    images = []
    for p in paths:
        img = bpy.data.images.load(p, check_existing=True)
        img.colorspace_settings.name = "Non-Color"
        images.append(img)
    group = reflection_group(images, len(sources), f"{GROUP} {map_name}")
    tile = {s: i for i, s in enumerate(sources)}
    tiles = [tile[(c.texture, c.index)] for c in cubes]
    for m in materials:
        if m is not None:
            add_reflection(m, group)
    changed = {m for m in materials if m is not None and m.get("cs_map_cubemap")}
    if changed:
        users = [o for o in objects if o.type == "MESH" and any(s.material in changed for s in o.material_slots)]
        assign(users, cubes, tiles, scale)
    return len(changed)
