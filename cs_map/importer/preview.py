# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Fast viewport: a light copy of an imported map to move around in.

The copy holds all meshes of one material in one object and shows plain
color times baked light. It is visible in viewports only, while the map
itself is hidden there and stays what gets rendered.
"""

import math

import bpy
import numpy as np
from mathutils import Vector

from . import baked

TAG = "cs_map_preview"          # collection property: collection of the map
LIGHT = "cs_map_light"          # vertex light of meshes without lightmap
SUN = "cs_map_sun"              # sun light per vertex, before the baked shadow
CHANNEL = "cs_map_shadow_channel"   # sun lamp property: channel of the baked sun shadow
SUN_SHADOW = "direct_light_shadows"
CELL = 48.0                     # meters (scale 0.0254): larger meshes are cut, so what is off screen is skipped
CELL_FACES = 150000
SUN_CELL = 5.0                  # meters (scale 0.0254): grid for the sun on meshes without lightmap
LIGHTMAP_SIZE = 2048
CLEAR = 0.35                    # opacity of glass
WATER = 0.85

# name: (domain, type, foreach field, width)
ATTRIBUTES = {
    "UVMap": ("CORNER", "FLOAT2", "vector", 2),
    "UV1": ("CORNER", "FLOAT2", "vector", 2),
    "Color": ("POINT", "FLOAT_COLOR", "color", 4),
    "BlendParams": ("POINT", "FLOAT_COLOR", "color", 4),
    "Tint": ("FACE", "BYTE_COLOR", "color", 4),
}


def maps(scene):
    """Collections of the imported maps in a scene."""
    return [c for c in scene.collection.children if c.get("cs_map_map")]


def find(root):
    return next((c for c in bpy.data.collections if c.get(TAG) == root), None)


def active(scene):
    return any(TAG in c for c in scene.collection.children)


# -- meshes ---------------------------------------------------------------------

def _read(data, field, width, dtype=np.float32):
    out = np.empty(len(data) * width, dtype)
    data.foreach_get(field, out)
    return out.reshape(-1, width) if width > 1 else out


def _source(obj):
    """Arrays of an object's mesh, the same for every object using it.

    Read from a copy: reading attributes detaches their data from what Blender
    has evaluated, and renders of the hidden map then get wrong UVs and light."""
    try:
        return _arrays(obj.to_mesh())
    finally:
        obj.to_mesh_clear()


def _arrays(me):
    me.calc_loop_triangles()
    tri = me.loop_triangles
    src = {"co": _read(me.vertices, "co", 3), "verts": _read(tri, "vertices", 3, np.int32),
           "loops": _read(tri, "loops", 3, np.int32), "poly": _read(tri, "polygon_index", 1, np.int32),
           "slot": _read(tri, "material_index", 1, np.int32), "attrs": {}}
    normal = me.attributes.get("custom_normal")
    src["normal"] = _read(normal.data, "vector", 3) if normal is not None else _read(me.vertex_normals, "vector", 3)
    for name, (domain, _type, field, width) in ATTRIBUTES.items():
        a = me.attributes.get(name)
        if a is not None and a.domain == domain:
            src["attrs"][name] = _read(a.data, field, width)
    layer = me.attributes.get(baked.LIGHTMAP_UV)
    src["lightmap"] = _read(layer.data, "vector", 2) if layer is not None else None
    src["probe"] = None
    if baked.AMBIENT[0] in me.attributes:
        src["probe"] = np.stack([_read(me.attributes[n].data, "vector", 3) for n in baked.AMBIENT], axis=1)
    return src


def ambient(normals, cube):
    """Light of an ambient cube ((n or 1, 6, 3): +X +Y +Z -X -Y -Z) for (n, 3) normals."""
    weight = np.concatenate([np.maximum(normals, 0.0) ** 2, np.maximum(-normals, 0.0) ** 2], axis=1)
    return np.einsum("nk,nkc->nc", weight, np.broadcast_to(cube, (len(normals), 6, 3)))


def _vertex_light(obj, src, used, normals, sky):
    if src["probe"] is not None:
        return ambient(normals, src["probe"][used])
    if baked.AMBIENT[0] in obj:
        return ambient(normals, np.array([[tuple(obj[n]) for n in baked.AMBIENT]], np.float32))
    return sky * (0.65 + 0.35 * normals[:, 2:3])


class _Sun:
    """Sun of a map; tells which places of meshes without lightmap it reaches."""

    def __init__(self, way, color, scene, depsgraph, size):
        self.way, self.color, self.scene, self.depsgraph, self.size = way, color, scene, depsgraph, size
        self.vector = Vector(way)

    def reaches(self, obj, co):
        """1 or 0 per point, one ray per grid cell."""
        cell, index = np.unique(np.floor(co / self.size).astype(np.int32), axis=0, return_inverse=True)
        index = index.ravel()
        count = np.maximum(np.bincount(index, minlength=len(cell)), 1)
        mid = np.stack([np.bincount(index, co[:, k], len(cell)) for k in range(3)], axis=1) / count[:, None]
        return np.array([self._free(obj, Vector(p)) for p in mid], np.float32)[index]

    def _free(self, obj, p):
        for _ in range(8):
            hit, p, _n, _i, other, _m = self.scene.ray_cast(self.depsgraph, p + self.vector * self.size * 0.004, self.vector)
            if not hit:
                return 1.0
            if other.name != obj.name and other.visible_shadow:
                return 0.0
        return 1.0


class _Part:
    """Triangles of one object with one material, in world space."""

    def __init__(self, obj, src, slot, sun, sky, light_map):
        mask = src["slot"] == slot
        used, corner = np.unique(src["verts"][mask], return_inverse=True)
        self.corner = corner.reshape(-1, 3).astype(np.int32)
        m = np.array(obj.matrix_world, np.float32)
        self.co = src["co"][used] @ m[:3, :3].T + m[:3, 3]
        turn = np.linalg.inv(m[:3, :3].astype(np.float64)).astype(np.float32) if abs(np.linalg.det(m[:3, :3])) > 1e-12 \
            else np.eye(3, dtype=np.float32)
        normal = src["normal"][used] @ turn
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
        loops, polys = src["loops"][mask].ravel(), src["poly"][mask]
        self.data = {}
        for name, values in src["attrs"].items():
            at = {"POINT": used, "CORNER": loops, "FACE": polys}[ATTRIBUTES[name][0]]
            self.data[name] = values[at]
        tint = np.array(obj.color, np.float32)
        tint[:3] **= 2.2                        # as the materials read the object color
        if "Tint" in self.data:
            self.data["Tint"] = self.data["Tint"] * tint
        self.lightmap = src["lightmap"][loops] if light_map else None
        self.sun = np.zeros((len(used), 3), np.float32)
        if sun is not None:
            self.sun = np.maximum(normal @ sun.way, 0.0)[:, None] * sun.color
            if not light_map:
                self.sun = self.sun * sun.reaches(obj, self.co)[:, None]
        if self.lightmap is None:
            self.light = _vertex_light(obj, src, used, normal, sky).astype(np.float32)


def _cells(parts, size):
    """Parts cut into grid cells where their material has many faces."""
    if sum(len(p.corner) for p in parts) < CELL_FACES:
        return [parts]
    groups = {}
    for p in parts:
        key = np.floor(p.co[p.corner].mean(axis=1)[:, :2] / size).astype(np.int32)
        for cell in np.unique(key, axis=0):
            groups.setdefault(tuple(cell), []).append((p, (key == cell).all(axis=1)))
    return [[_cut(p, mask) for p, mask in g] for g in groups.values()]


def _cut(part, mask):
    if mask.all():
        return part
    out = object.__new__(_Part)
    used, corner = np.unique(part.corner[mask], return_inverse=True)
    out.corner = corner.reshape(-1, 3).astype(np.int32)
    out.co = part.co[used]
    loops = np.repeat(mask, 3)
    out.data = {n: v[{"POINT": used, "CORNER": loops, "FACE": mask}[ATTRIBUTES[n][0]]] for n, v in part.data.items()}
    out.lightmap = part.lightmap[loops] if part.lightmap is not None else None
    out.sun = part.sun[used]
    if out.lightmap is None:
        out.light = part.light[used]
    return out


def _mesh(name, parts, mat):
    me = bpy.data.meshes.new(name)
    count = [len(p.co) for p in parts]
    start = np.concatenate(([0], np.cumsum(count)[:-1])).astype(np.int32)
    corner = np.concatenate([p.corner + s for p, s in zip(parts, start)]).astype(np.int32)
    nt, nv = len(corner), int(sum(count))
    me.vertices.add(nv)
    me.vertices.foreach_set("co", np.concatenate([p.co for p in parts]).ravel())
    me.loops.add(nt * 3)
    me.loops.foreach_set("vertex_index", corner.ravel())
    me.polygons.add(nt)
    me.polygons.foreach_set("loop_start", np.arange(0, nt * 3, 3, dtype=np.int32))
    me.materials.append(mat)

    def put(attr, kind, domain, field, values):
        a = me.attributes.new(attr, kind, domain)
        a.data.foreach_set(field, np.ascontiguousarray(values, np.float32).ravel())

    for attr, (domain, kind, field, width) in ATTRIBUTES.items():
        if not any(attr in p.data for p in parts):
            continue
        size = {"POINT": lambda p: len(p.co), "CORNER": lambda p: len(p.corner) * 3, "FACE": lambda p: len(p.corner)}[domain]
        put(attr, kind, domain, field,
            np.concatenate([p.data[attr] if attr in p.data else np.zeros((size(p), width), np.float32) for p in parts]))
    if parts[0].lightmap is not None:
        put(baked.LIGHTMAP_UV, "FLOAT2", "CORNER", "vector", np.concatenate([p.lightmap for p in parts]))
    else:
        put(LIGHT, "FLOAT_VECTOR", "POINT", "vector", np.concatenate([p.light for p in parts]))
    put(SUN, "FLOAT_VECTOR", "POINT", "vector", np.concatenate([p.sun for p in parts]))
    me.update()
    return me


# -- materials --------------------------------------------------------------------

def _value(tree, sock, kind="ShaderNodeRGB"):
    """Socket feeding an input, or a node with the input's constant."""
    if sock.is_linked:
        return sock.links[0].from_socket
    node = tree.nodes.new(kind)
    node.outputs[0].default_value = sock.default_value
    return node.outputs[0]


def _own_light(tree, bsdf, is_baked):
    """Self illumination of a material as socket, or None."""
    color, strength = bsdf.inputs["Emission Color"], bsdf.inputs["Emission Strength"]
    if is_baked:
        # baked.add_lightmap: old emission + baked light, or the baked light alone
        node = color.links[0].from_node if color.is_linked else None
        add = node is not None and node.bl_idname == "ShaderNodeVectorMath" and node.operation == "ADD"
        return node.inputs[0].links[0].from_socket if add else None
    if not strength.is_linked and strength.default_value <= 0.0:
        return None
    scale = tree.nodes.new("ShaderNodeVectorMath")
    scale.operation = "SCALE"
    tree.links.new(_value(tree, color), scale.inputs[0])
    tree.links.new(_value(tree, strength, "ShaderNodeValue"), scale.inputs["Scale"])
    return scale.outputs[0]


def material(mat, maps=None, channel=0):
    """Copy of a map material that shows color x baked light, or the copy
    unchanged where there is no surface shader to simplify.

    ``maps``: see :func:`light_maps`, None for meshes with vertex light.
    ``channel``: of the sun in the baked sun shadow (1 = shadow)."""
    out = mat.copy()
    out.name = f"{mat.name} (Fast)"
    out[TAG] = True
    tree = out.node_tree
    bsdf = baked._principled(tree) if tree else None
    output = next((n for n in tree.nodes if n.bl_idname == "ShaderNodeOutputMaterial"), None) if tree else None
    if bsdf is None or output is None:
        return out
    links = tree.links

    def node(kind, operation=None):
        n = tree.nodes.new(kind)
        if operation:
            n.operation = operation
        return n

    def attribute(name):
        n = node("ShaderNodeAttribute")
        n.attribute_name = name
        return n.outputs["Vector"]

    own = _own_light(tree, bsdf, bool(mat.get("cs_map_baked")))
    albedo = baked._labelled(tree, baked.BAKED_ALBEDO) or _value(tree, bsdf.inputs["Base Color"])
    sun = attribute(SUN)
    if maps is not None:
        image, shadow, (sx, sy) = maps
        uv = node("ShaderNodeUVMap")
        uv.uv_map = baked.LIGHTMAP_UV
        place = node("ShaderNodeMapping")       # as in baked.add_lightmap
        place.inputs["Scale"].default_value = (sx, sy, 1.0)
        place.inputs["Location"].default_value = (0.0, 1.0 - sy, 0.0)
        links.new(uv.outputs[0], place.inputs["Vector"])
        tex = node("ShaderNodeTexImage")
        tex.image, tex.extension = image, "EXTEND"
        links.new(place.outputs[0], tex.inputs["Vector"])
        light = tex.outputs["Color"]
        if shadow is not None:
            dark = node("ShaderNodeTexImage")
            dark.image, dark.extension = shadow, "EXTEND"
            links.new(place.outputs[0], dark.inputs["Vector"])
            split = node("ShaderNodeSeparateColor")
            links.new(dark.outputs["Color"], split.inputs[0])
            free = node("ShaderNodeMath", "SUBTRACT")
            free.inputs[0].default_value = 1.0
            links.new(split.outputs[min(channel, 2)], free.inputs[1])
            lit = node("ShaderNodeVectorMath", "SCALE")
            links.new(sun, lit.inputs[0])
            links.new(free.outputs[0], lit.inputs["Scale"])
            sun = lit.outputs[0]
    else:
        light = attribute(LIGHT)
    both = node("ShaderNodeVectorMath", "ADD")
    links.new(light, both.inputs[0])
    links.new(sun, both.inputs[1])
    color = node("ShaderNodeVectorMath", "MULTIPLY")
    links.new(albedo, color.inputs[0])
    links.new(both.outputs[0], color.inputs[1])
    if own is not None:
        add = node("ShaderNodeVectorMath", "ADD")
        links.new(color.outputs[0], add.inputs[0])
        links.new(own, add.inputs[1])
        color = add
    emit = node("ShaderNodeEmission")
    links.new(color.outputs[0], emit.inputs["Color"])
    result = emit.outputs[0]
    alpha = bsdf.inputs["Alpha"]
    through = bsdf.inputs["Transmission Weight"]
    clear = through.is_linked or through.default_value > 0.0
    if alpha.is_linked or alpha.default_value < 1.0 or clear:
        mix = node("ShaderNodeMixShader")
        if clear:
            mix.inputs[0].default_value = WATER if mat.get("cs_map_shader") == "csgo_water_fancy" else CLEAR
            out.surface_render_method = "BLENDED"
        else:
            links.new(_value(tree, alpha, "ShaderNodeValue"), mix.inputs[0])
        links.new(node("ShaderNodeBsdfTransparent").outputs[0], mix.inputs[1])
        links.new(result, mix.inputs[2])
        result = mix.outputs[0]
    links.new(result, output.inputs["Surface"])
    _prune(tree, output)
    return out


def _prune(tree, output):
    """Removes what no longer feeds the output: fewer textures on the GPU."""
    feeds = {}
    for link in tree.links:
        feeds.setdefault(link.to_node, []).append(link.from_node)
    keep, todo = set(), [output]
    while todo:
        n = todo.pop()
        if n in keep:
            continue
        keep.add(n)
        todo += feeds.get(n, [])
    for n in list(tree.nodes):
        if n not in keep:
            tree.nodes.remove(n)


# -- sun and sky ------------------------------------------------------------------

def sun_light(root):
    """(direction towards the sun, radiance of a white surface facing it, lamp) or None."""
    lamp = next((o for o in root.all_objects if o.type == "LIGHT" and o.data.type == "SUN"), None)
    if lamp is None:
        return None
    way = (lamp.matrix_world.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()
    color = np.array(lamp.data.color, np.float32) * lamp.data.energy / math.pi
    return np.array(way, np.float32), color, lamp


def light_maps(root):
    """(irradiance, baked sun shadow or None, UV scale) of a map from the game, or None."""
    from .. import utils
    from ..source2 import world
    game = utils.open_game()
    name = root["cs_map_map"]
    if game is None or game.map_vpk(name) is None:
        return None
    try:
        info = baked.lighting_info(world.world_placements(game, name)[0])
        if info is None:
            return None
        light = baked.load_irradiance(game, name, info, LIGHTMAP_SIZE)
    except Exception:
        return None
    try:
        shadow = baked.load_irradiance(game, name, info, LIGHTMAP_SIZE, name=SUN_SHADOW)
    except Exception:
        shadow = None
    return light, shadow, tuple(info.get("m_vLightmapUvScale") or (1.0, 1.0))[:2]


def _upstream(socket, idname, depth=8):
    """First node of type ``idname`` linked into ``socket`` (first inputs first)."""
    if depth <= 0 or not socket.is_linked:
        return None
    node = socket.links[0].from_node
    if node.bl_idname == idname:
        return node
    for sock in node.inputs:
        found = _upstream(sock, idname, depth - 1)
        if found is not None:
            return found
    return None


def _sky(world, radius):
    """Sphere with the sky the camera sees, or None."""
    tree = world.node_tree if world else None
    mix = next((n for n in tree.nodes if n.bl_idname == "ShaderNodeOutputWorld"), None) if tree else None
    mix = mix.inputs["Surface"].links[0].from_node if mix is not None and mix.inputs["Surface"].is_linked else None
    if mix is None or mix.bl_idname != "ShaderNodeMixShader" or not mix.inputs[2].is_linked:
        return None
    bg = mix.inputs[2].links[0].from_node
    if bg.bl_idname != "ShaderNodeBackground":
        return None
    mat = bpy.data.materials.new("Sky (Fast)")
    mat.use_nodes = True
    mat[TAG] = True
    nt = mat.node_tree
    nt.nodes.clear()
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Strength"].default_value = bg.inputs["Strength"].default_value
    emit.inputs["Color"].default_value = bg.inputs["Color"].default_value
    nt.links.new(emit.outputs[0], nt.nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
    env = _upstream(bg.inputs["Color"], "ShaderNodeTexEnvironment")     # behind tint and time of day
    if env is not None and env.bl_idname == "ShaderNodeTexEnvironment":
        tex = nt.nodes.new("ShaderNodeTexEnvironment")
        tex.image = env.image
        view = nt.nodes.new("ShaderNodeVectorMath")
        view.operation = "SCALE"
        view.inputs["Scale"].default_value = -1.0
        nt.links.new(nt.nodes.new("ShaderNodeNewGeometry").outputs["Incoming"], view.inputs[0])
        way = view.outputs[0]
        if env.inputs["Vector"].is_linked:
            turn = nt.nodes.new("ShaderNodeMapping")
            turn.vector_type = "TEXTURE"
            turn.inputs["Rotation"].default_value = env.inputs["Vector"].links[0].from_node.inputs["Rotation"].default_value
            nt.links.new(way, turn.inputs["Vector"])
            way = turn.outputs[0]
        nt.links.new(way, tex.inputs["Vector"])
        mul = nt.nodes.new("ShaderNodeVectorMath")
        mul.operation = "MULTIPLY"
        tint = env.outputs["Color"].links[0].to_node if env.outputs["Color"].is_linked else None
        if tint is not None and "B" in tint.inputs:
            mul.inputs[1].default_value = tint.inputs["B"].default_value[:3]
        else:
            mul.inputs[1].default_value = (1.0, 1.0, 1.0)
        nt.links.new(tex.outputs["Color"], mul.inputs[0])
        nt.links.new(mul.outputs[0], emit.inputs["Color"])
    me = bpy.data.meshes.new("Sky (Fast)")
    import bmesh
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=3, radius=radius)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mat)
    return bpy.data.objects.new("Sky (Fast)", me)


# -- switch -----------------------------------------------------------------------

def build(context, root):
    """Creates the light copy of a map and shows it instead of the map."""
    remove(root)
    scene = context.scene
    root.hide_viewport = False
    tools = [c for c in root.children_recursive if c.hide_viewport]
    for c in tools:
        c.hide_viewport = False         # light blockers stop rays too
    context.view_layer.update()
    sun = sun_light(root)
    maps = light_maps(root)
    channel = int(sun[2].get(CHANNEL, 0)) if sun is not None else 0
    sky = np.full(3, 0.5, np.float32) if sun is None else sun[1] * 0.35
    size = _unit(root)
    if sun is not None:
        sun = _Sun(sun[0], sun[1], scene, context.evaluated_depsgraph_get(), SUN_CELL * size)
    objects = [o for o in root.all_objects if o.type == "MESH" and o.visible_get() and o.visible_camera
               and not o.modifiers and len(o.data.polygons) and any(o.data.materials)]
    sources, groups = {}, {}
    for obj in objects:
        src = sources.get(obj.data)
        if src is None:
            src = sources[obj.data] = _source(obj)
        light_map = src["lightmap"] is not None and maps is not None
        for slot in np.unique(src["slot"]):
            mat = obj.data.materials[min(int(slot), len(obj.data.materials) - 1)]
            if mat is None:
                continue
            groups.setdefault((mat, light_map), []).append(_Part(obj, src, slot, sun, sky, light_map))
    col = bpy.data.collections.new(f"{root.name} Fast Viewport")
    col[TAG] = root
    col.hide_render = True
    scene.collection.children.link(col)
    reach = 1.0
    for (mat, light_map), parts in groups.items():
        fast = material(mat, maps if light_map else None, channel)
        for cell in _cells(parts, CELL * size):
            me = _mesh(fast.name, cell, fast)
            obj = bpy.data.objects.new(fast.name, me)
            obj.hide_select = True
            col.objects.link(obj)
            reach = max(reach, float(np.abs(np.concatenate([p.co for p in cell])).max()))
    dome = _sky(scene.world, reach * 3.0)
    if dome is not None:
        dome.hide_select = True
        col.objects.link(dome)
    for c in tools:
        c.hide_viewport = True
    root.hide_viewport = True
    return col


def _unit(root):
    from .. import utils
    return utils.unit_scale() / 0.0254


def remove(root):
    """Back to the map itself. Also drops copies whose map was deleted."""
    root.hide_viewport = False
    for col in [c for c in bpy.data.collections if TAG in c and c[TAG] in (root, None)]:
        objects = list(col.objects)
        meshes = [o.data for o in objects]
        mats = {m for me in meshes for m in me.materials if m is not None and m.get(TAG)}
        bpy.data.batch_remove(objects)
        bpy.data.batch_remove(meshes)
        bpy.data.batch_remove(list(mats))
        bpy.data.collections.remove(col)
