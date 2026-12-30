# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Baked lighting ("game look"): the map's lightmaps as emission.

The game shades a lightmapped surface as
``albedo * (irradiance + realtime direct lights)``. The irradiance
lightmap holds the sky, all bounces and the direct light of fully baked
lights (``directlight 1``). The sun and ``directlight 2 / 3`` lights stay
realtime. In Blender:

* lightmapped objects get ``albedo * irradiance`` as emission, visible to
  camera, glossy and transmission rays only (no double lighting through
  diffuse bounces);
* the realtime lights are created as Blender lights, the baked ones as
  specular only lights (their highlights are not in the lightmap);
* the world lights glossy rays only, Cycles uses no diffuse bounces.
"""

import bpy

from .. import utils
from ..library import textures
from . import daytime

LIGHTMAP_UV = "Lightmap"
OBJECT_FLAG = "cs_map_lightmap"     # object property: 1 = has lightmap UVs
DIRS = ("+X", "+Y", "+Z", "-X", "-Y", "-Z")   # same order as source2.probes.DIRECTIONS
AMBIENT = tuple("cs_map_probe_" + d.replace("+", "p").replace("-", "n").lower() for d in DIRS)  # RGB per vertex or object
PROBE_FLAG = "cs_map_probe"         # object property: 1 = has probe ambient
FRAME = "cs_map Baked"
LIGHTMAP_SIZE = 4096                # mip used from the 8k lightmap (float image: 256 MB)
# optional node labels of a material whose baked light uses another albedo
# than its realtime lights (water fog): the lightmap multiplies the socket
# of the BAKED_ALBEDO node, the Base Color is relinked to DIRECT_ALBEDO
BAKED_ALBEDO = "Baked Albedo"
DIRECT_ALBEDO = "Direct Albedo"
BAKED_COLOR = "cs_map Baked Color"  # node: albedo x baked light


def lighting_info(world_data):
    """``m_worldLightingInfo`` if the map has lightmaps, else None."""
    info = (world_data or {}).get("m_worldLightingInfo") or {}
    return info if info.get("m_bHasLightmaps") and info.get("m_lightMaps") else None


def lightmap_path(info, name):
    for p in info.get("m_lightMaps", []):
        if p.rsplit("/", 1)[-1].split(".")[0] == name:
            return p
    return None


def lightmap_size(quality):
    """Lightmap resolution at an import quality. Not below 1024: a map
    shares one lightmap, shadows would bleed between rooms."""
    return utils.scaled_size(LIGHTMAP_SIZE, quality, smallest=1024)


def load_irradiance(game, map_name, info, max_size=LIGHTMAP_SIZE, name="irradiance"):
    path = lightmap_path(info, name)
    if path is None:
        raise ValueError(f"no {name} lightmap")
    img = bpy.data.images.load(textures.data_file(game, path, map_name, max_size), check_existing=True)
    img.colorspace_settings.name = "Non-Color"   # linear HDR values as is
    img.name = f"{map_name} {name}"
    img["cs_map_vtex"] = path
    return img


def flag_objects(objects):
    """Marks objects whose mesh has lightmap UVs. Returns the count."""
    n = 0
    for obj in objects:
        me = obj.data if obj.type == "MESH" else None
        has = me is not None and LIGHTMAP_UV in me.uv_layers
        obj[OBJECT_FLAG] = 1.0 if has else 0.0
        n += has
    return n


def _labelled(tree, label):
    """First enabled output of the node with that label, or None. A Mix
    node in RGBA mode keeps its disabled float output first: a link from
    it is invalid and Blender feeds the input's default instead."""
    node = next((n for n in tree.nodes if n.label == label), None)
    if node is None:
        return None
    return next((s for s in node.outputs if s.enabled), node.outputs[0])


def _base_color(tree, bsdf):
    baked = _labelled(tree, BAKED_ALBEDO)
    if baked is not None:
        direct = _labelled(tree, DIRECT_ALBEDO)
        if direct is not None:
            tree.links.new(direct, bsdf.inputs["Base Color"])
        return baked
    sock = bsdf.inputs["Base Color"]
    if sock.is_linked:
        return sock.links[0].from_socket
    rgb = tree.nodes.new("ShaderNodeRGB")
    rgb.outputs[0].default_value = sock.default_value
    return rgb.outputs[0]


def _principled(tree):
    return next((n for n in tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)


def _tangent_normal(bsdf):
    """Tangent space normal color feeding the BSDF through a Normal Map node, or None."""
    sock = bsdf.inputs["Normal"]
    if not sock.is_linked:
        return None
    nm = sock.links[0].from_node
    if nm.bl_idname != "ShaderNodeNormalMap" or nm.space != "TANGENT" or not nm.inputs["Color"].is_linked:
        return None
    return nm.inputs["Color"].links[0].from_socket


def add_lightmap(mat, image, uv_scale, directional=None, vertex_probes=True, lightmap=True):
    """Adds ``albedo * irradiance`` as emission to a material. Idempotent.

    ``vertex_probes`` / ``lightmap``: read the probe ambient per vertex /
    the lightmap. Off where no user of the material has them: EEVEE
    compiles at most 15 vertex attributes per material, blend layers with
    rain leave no room for both.

    ``directional``: the directional irradiance lightmap. R, G hold the
    dominant light direction in tangent space (Blender: x = R, y = -G,
    because the importer flips V; checked against baked lamps on dust2),
    B the directionality. With a normal map the irradiance is scaled by
    mix(1, max(N.L, 0) / max(L.z, 0.05), directionality).
    """
    tree = mat.node_tree
    if tree is None or mat.get("cs_map_baked"):
        return False
    bsdf = _principled(tree)
    if bsdf is None:
        return False
    nodes, links = tree.nodes, tree.links
    frame = nodes.new("NodeFrame")
    frame.label = frame.name = FRAME
    made = []

    def node(kind, x, y):
        n = nodes.new(kind)
        n.location = (x, y)
        n.parent = frame
        made.append(n)
        return n

    x0, y0 = bsdf.location.x - 1400, bsdf.location.y - 900
    if lightmap:
        uv = node("ShaderNodeUVMap", x0, y0)
        uv.uv_map = LIGHTMAP_UV
        sx, sy = uv_scale
        # game lightmap uv = uv * scale; the importer flipped V
        mp = node("ShaderNodeMapping", x0 + 200, y0)
        mp.inputs["Scale"].default_value = (sx, sy, 1.0)
        mp.inputs["Location"].default_value = (0.0, 1.0 - sy, 0.0)
        links.new(uv.outputs[0], mp.inputs["Vector"])
        tex = node("ShaderNodeTexImage", x0 + 400, y0)
        tex.image = image
        tex.extension = "EXTEND"
        links.new(mp.outputs[0], tex.inputs["Vector"])
        lightmap = tex.outputs["Color"]
        normal_col = _tangent_normal(bsdf) if directional is not None else None
        if normal_col is not None:
            lightmap = _directional(node, links, mp.outputs[0], directional, normal_col, lightmap,
                                    x0 + 400, y0 + 400)

    # objects without lightmap: light probe ambient cube, weights = normal^2
    geo = node("ShaderNodeNewGeometry", x0, y0 - 700)
    sep = node("ShaderNodeSeparateXYZ", x0 + 150, y0 - 700)
    links.new(geo.outputs["Normal"], sep.inputs[0])
    probe = None
    for i, name in enumerate(AMBIENT):
        axis, sign = "XYZ".index(DIRS[i][1]), (1.0 if DIRS[i][0] == "+" else -1.0)
        yy = y0 - 900 - 220 * i
        m = node("ShaderNodeMath", x0 + 300, yy)
        m.operation = "MULTIPLY"
        links.new(sep.outputs[axis], m.inputs[0])
        m.inputs[1].default_value = sign
        c = node("ShaderNodeMath", x0 + 450, yy)
        c.operation = "MAXIMUM"
        links.new(m.outputs[0], c.inputs[0])
        c.inputs[1].default_value = 0.0
        sq = node("ShaderNodeMath", x0 + 600, yy)
        sq.operation = "MULTIPLY"
        links.new(c.outputs[0], sq.inputs[0])
        links.new(c.outputs[0], sq.inputs[1])
        # per vertex (meshes with one object) or per object (instanced props);
        # only one of the two is set, a missing attribute reads as zero
        sums = node("ShaderNodeVectorMath", x0 + 950, yy)
        sums.operation = "ADD"
        for j, kind in enumerate(("GEOMETRY", "OBJECT") if vertex_probes else ("OBJECT",)):
            attr = node("ShaderNodeAttribute", x0 + 750, yy - 90 * j)
            attr.attribute_type = kind
            attr.attribute_name = name
            links.new(attr.outputs["Vector"], sums.inputs[j])
        sc = node("ShaderNodeVectorMath", x0 + 1100, yy)
        sc.operation = "SCALE"
        links.new(sums.outputs[0], sc.inputs[0])
        links.new(sq.outputs[0], sc.inputs["Scale"])
        if probe is None:
            probe = sc.outputs[0]
        else:
            add = node("ShaderNodeVectorMath", x0 + 1250, yy)
            add.operation = "ADD"
            links.new(probe, add.inputs[0])
            links.new(sc.outputs[0], add.inputs[1])
            probe = add.outputs[0]

    flag = node("ShaderNodeAttribute", x0 + 400, y0 - 250)
    flag.attribute_type = "OBJECT"
    flag.attribute_name = OBJECT_FLAG
    light = node("ShaderNodeMix", x0 + 600, y0 - 100)
    light.data_type = "RGBA"
    links.new(flag.outputs["Fac"], light.inputs["Factor"])
    links.new(probe, light.inputs["A"])
    if lightmap:
        links.new(lightmap, light.inputs["B"])

    albedo = _base_color(tree, bsdf)
    mul = node("ShaderNodeMix", x0 + 800, y0)
    mul.name = BAKED_COLOR
    mul.data_type = "RGBA"
    mul.blend_type = "MULTIPLY"
    mul.inputs["Factor"].default_value = 1.0
    links.new(albedo, mul.inputs["A"])
    # time of day (#78): the lightmap dims with the sky
    links.new(daytime.lightmap_factor(tree, light.outputs["Result"], (x0 + 700, y0 - 500)), mul.inputs["B"])

    # visible to camera, glossy and transmission rays only
    path = node("ShaderNodeLightPath", x0 + 400, y0 - 300)
    gate = node("ShaderNodeMath", x0 + 600, y0 - 300)
    gate.operation = "MAXIMUM"
    links.new(path.outputs["Is Camera Ray"], gate.inputs[0])
    links.new(path.outputs["Is Glossy Ray"], gate.inputs[1])
    gate2 = node("ShaderNodeMath", x0 + 750, y0 - 300)
    gate2.operation = "MAXIMUM"
    links.new(gate.outputs[0], gate2.inputs[0])
    links.new(path.outputs["Is Transmission Ray"], gate2.inputs[1])
    on = gate2
    # the lightmap lights the diffuse share only: light passing through
    # (water, glass) and metal have none, 1 - transmission and 1 - metallic
    for k, name in enumerate(("Transmission Weight", "Metallic")):
        part = bsdf.inputs[name]
        if not part.is_linked and part.default_value <= 0.0:
            continue
        rest = node("ShaderNodeMath", x0 + 750, y0 - 450 - 150 * k)
        rest.operation = "SUBTRACT"
        rest.use_clamp = True
        rest.inputs[0].default_value = 1.0
        if part.is_linked:
            links.new(part.links[0].from_socket, rest.inputs[1])
        else:
            rest.inputs[1].default_value = part.default_value
        share = node("ShaderNodeMath", x0 + 900, y0 - 300 - 150 * k)
        share.operation = "MULTIPLY"
        links.new(on.outputs[0], share.inputs[0])
        links.new(rest.outputs[0], share.inputs[1])
        on = share
    baked = node("ShaderNodeVectorMath", x0 + 1000, y0)
    baked.operation = "SCALE"
    links.new(mul.outputs["Result"], baked.inputs[0])
    links.new(on.outputs[0], baked.inputs["Scale"])

    # keep existing emission (self illumination, additive effects)
    e_col, e_str = bsdf.inputs["Emission Color"], bsdf.inputs["Emission Strength"]
    result = baked.outputs[0]
    has_old = e_col.is_linked or (e_str.is_linked or e_str.default_value > 0.0) and any(e_col.default_value[:3])
    if has_old:
        old = node("ShaderNodeVectorMath", x0 + 1000, y0 + 250)
        old.operation = "SCALE"
        if e_col.is_linked:
            links.new(e_col.links[0].from_socket, old.inputs[0])
        else:
            old.inputs[0].default_value = e_col.default_value[:3]
        if e_str.is_linked:
            links.new(e_str.links[0].from_socket, old.inputs["Scale"])
        else:
            old.inputs["Scale"].default_value = e_str.default_value
        add = node("ShaderNodeVectorMath", x0 + 1200, y0 + 100)
        add.operation = "ADD"
        links.new(old.outputs[0], add.inputs[0])
        links.new(baked.outputs[0], add.inputs[1])
        result = add.outputs[0]
    if e_str.is_linked:
        links.remove(e_str.links[0])
    links.new(result, e_col)
    e_str.default_value = 1.0
    mat["cs_map_baked"] = True
    return True


def _directional(node, links, vector, image, normal_col, irradiance, x, y):
    tex = node("ShaderNodeTexImage", x, y)
    tex.image = image
    tex.extension = "EXTEND"
    links.new(vector, tex.inputs["Vector"])
    sep = node("ShaderNodeSeparateColor", x + 250, y)
    links.new(tex.outputs["Color"], sep.inputs[0])

    def math(op, a, b=None, xx=0, yy=0):
        m = node("ShaderNodeMath", x + 400 + xx, y + yy)
        m.operation = op
        for i, v in enumerate((a, b)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                m.inputs[i].default_value = v
            else:
                links.new(v, m.inputs[i])
        return m.outputs[0]

    lx = math("MULTIPLY_ADD", sep.outputs[0], 2.0, 0, 0)
    lx.node.inputs[2].default_value = -1.0
    ly = math("MULTIPLY_ADD", sep.outputs[1], -2.0, 0, -150)
    ly.node.inputs[2].default_value = 1.0
    r2 = math("ADD", math("MULTIPLY", lx, lx, 150, 0), math("MULTIPLY", ly, ly, 150, -150), 300, 0)
    lz = math("SQRT", math("MAXIMUM", math("SUBTRACT", 1.0, r2, 450, 0), 0.0, 600, 0), None, 750, 0)
    comb = node("ShaderNodeCombineXYZ", x + 1300, y)
    links.new(lx, comb.inputs[0])
    links.new(ly, comb.inputs[1])
    links.new(lz, comb.inputs[2])
    # tangent space normal from the normal map color
    n = node("ShaderNodeVectorMath", x + 1100, y - 300)
    n.operation = "MULTIPLY_ADD"
    links.new(normal_col, n.inputs[0])
    n.inputs[1].default_value = (2.0, 2.0, 2.0)
    n.inputs[2].default_value = (-1.0, -1.0, -1.0)
    nn = node("ShaderNodeVectorMath", x + 1250, y - 300)
    nn.operation = "NORMALIZE"
    links.new(n.outputs[0], nn.inputs[0])
    dot = node("ShaderNodeVectorMath", x + 1450, y - 150)
    dot.operation = "DOT_PRODUCT"
    links.new(comb.outputs[0], dot.inputs[0])
    links.new(nn.outputs[0], dot.inputs[1])
    ratio = math("DIVIDE", math("MAXIMUM", dot.outputs["Value"], 0.0, 1150, -150),
                 math("MAXIMUM", lz, 0.05, 1150, 0), 1300, -150)
    f = node("ShaderNodeMix", x + 1800, y - 150)
    f.data_type = "FLOAT"
    links.new(sep.outputs[2], f.inputs["Factor"])
    f.inputs["A"].default_value = 1.0
    links.new(ratio, f.inputs["B"])
    out = node("ShaderNodeVectorMath", x + 2000, y - 100)
    out.operation = "SCALE"
    links.new(irradiance, out.inputs[0])
    links.new(f.outputs["Result"], out.inputs["Scale"])
    return out.outputs[0]


SKIP_SHADERS = {"csgo_effects", "csgo_unlitgeneric", "tools", "csgo_black_unlit"}   # glass: its dust layer is lit


def set_probes(objects, sampler):
    """Probe ambient for objects without lightmap.

    ``sampler.many(points)`` returns ((n, 6, 3) values, inside) for (n, 3)
    points in Blender coordinates. Meshes used by one object get the
    values per vertex (merged meshes span large parts of the map), shared
    meshes (instanced props) one value per object at the bounding box
    center. Returns the number of objects.
    """
    import numpy as np
    from mathutils import Vector
    users = {}
    for obj in objects:
        if obj.type == "MESH":
            users[obj.data] = users.get(obj.data, 0) + 1
    shared = []
    n = 0
    for obj in objects:
        if obj.type != "MESH" or obj.get(OBJECT_FLAG):
            continue
        me = obj.data
        if users[me] > 1 or not len(me.vertices):
            shared.append(obj)
            continue
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co)
        m = np.array(obj.matrix_world)
        world = co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
        vals, inside = sampler.many(world)
        if not inside.any():
            shared.append(obj)
            continue
        for k, name in enumerate(AMBIENT):
            if name in me.attributes:
                me.attributes.remove(me.attributes[name])
            attr = me.attributes.new(name, "FLOAT_VECTOR", "POINT")
            attr.data.foreach_set("vector", np.ascontiguousarray(vals[:, k], np.float32).ravel())
        obj[PROBE_FLAG] = 1
        n += 1
    if shared:
        centers = np.array([tuple(o.matrix_world @ (sum((Vector(c) for c in o.bound_box), Vector()) / 8.0))
                            for o in shared])
        vals, inside = sampler.many(centers)
        for k, obj in enumerate(shared):
            if not inside[k]:
                continue
            for d, name in enumerate(AMBIENT):
                obj[name] = [float(c) for c in vals[k, d]]
            obj[PROBE_FLAG] = 1
            n += 1
    return n


def apply(materials, objects, image, uv_scale, sampler=None, directional=None):
    """Baked light emission for the materials of the given objects:
    lightmap where there are lightmap UVs, else light probes. Material
    copies made for per vertex probes are appended to ``materials``."""
    flag_objects(objects)
    if sampler is not None:
        set_probes(objects, sampler)
    used, lit, per_vertex = set(), set(), []
    for obj in objects:
        if obj.type == "MESH" and (obj.get(OBJECT_FLAG) or obj.get(PROBE_FLAG)):
            mats = {id(s.material) for s in obj.material_slots if s.material}
            used |= mats
            if obj.get(OBJECT_FLAG):
                lit |= mats
            elif AMBIENT[0] in obj.data.attributes:
                per_vertex.append(obj)
    # per vertex probes on a lightmapped material: an own copy for those objects
    copies = {}
    for obj in per_vertex:
        for slot in obj.material_slots:
            mat = slot.material
            if mat is None or id(mat) not in lit or mat.get("cs_map_shader") in SKIP_SHADERS:
                continue
            if mat not in copies:
                copies[mat] = mat.copy()
                copies[mat].name = mat.name + " (probes)"
            if slot.link == "OBJECT":
                slot.material = copies[mat]
            else:
                obj.data.materials[slot.slot_index] = copies[mat]
    vertex = {id(s.material) for o in per_vertex for s in o.material_slots if s.material}
    materials.extend(copies.values())
    n = 0
    for mat in materials:
        if id(mat) in used | vertex and mat.get("cs_map_shader") not in SKIP_SHADERS:
            n += add_lightmap(mat, image, uv_scale, directional,
                              vertex_probes=id(mat) in vertex, lightmap=id(mat) in lit)
    return n


def render_settings(scene):
    """No diffuse bounces: the lightmap already holds them."""
    if hasattr(scene, "cycles"):
        scene.cycles.diffuse_bounces = 0
    ee = scene.eevee
    # EEVEE traces diffuse light off the lightmapped surfaces again (mirage up
    # to a stop too bright). Fast GI with occlusion only takes over for rough
    # surfaces and adds none; smoother ones keep their traced reflections.
    ee.use_fast_gi = True
    ee.fast_gi_method = "AMBIENT_OCCLUSION_ONLY"
    ee.ray_tracing_options.trace_max_roughness = 0.7


# Objects that are not part of the map (agents, own props) get the probe
# ambient at their position, as the game lights them (#82). The import keeps
# the probe cells as a hidden point mesh, a handler looks them up.
FIELD = "cs_map_probe_field"        # object property: point mesh with the probe ambient
AUTO = "cs_map_probe_auto"          # object property: ambient set by the handler
_cache = {"key": None, "co": None, "vals": None, "pos": {}}
FIELD_POINTS = 100_000              # cells kept per map: the full grid of a map is millions


def probe_field(name, vols, sampler, scale, collection):
    """Hidden point mesh with the ambient at every probe cell center, or None."""
    import numpy as np
    pts = []
    total = sum(int(np.prod(v.size)) for v in vols)
    step = max(1, int(np.ceil((total / FIELD_POINTS) ** (1 / 3))))
    for v in vols:
        axes = [(np.arange(step // 2, n, step) + 0.5) / n for n in v.size]
        t = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        pts.append(v.origin + (v.mins + t * (v.maxs - v.mins)) @ v.rot.T)
    if not pts:
        return None
    co = np.concatenate(pts) * scale
    vals, inside = sampler.many(co)
    co, vals = co[inside], vals[inside]
    if not len(co):
        return None
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(co))
    me.vertices.foreach_set("co", np.ascontiguousarray(co, np.float32).ravel())
    for k, attr_name in enumerate(AMBIENT):
        attr = me.attributes.new(attr_name, "FLOAT_VECTOR", "POINT")
        attr.data.foreach_set("vector", np.ascontiguousarray(vals[:, k], np.float32).ravel())
    obj = bpy.data.objects.new(name, me)
    obj[FIELD] = 1
    obj.hide_viewport = obj.hide_render = True
    obj.hide_select = True
    collection.objects.link(obj)
    return obj


def _field(fields):
    """All probe points of the fields (n, 3) and their (n, 6, 3) values."""
    import numpy as np
    key = tuple((o.name, len(o.data.vertices), tuple(o.matrix_world.translation)) for o in fields)
    if _cache["key"] != key:
        cos, vals = [], []
        for o in fields:
            me, n = o.data, len(o.data.vertices)
            co = np.empty(n * 3, np.float32)
            me.vertices.foreach_get("co", co)
            m = np.array(o.matrix_world)
            cos.append(co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3])
            v = np.zeros((n, len(AMBIENT), 3), np.float32)
            for k, attr_name in enumerate(AMBIENT):
                if attr_name in me.attributes:
                    buf = np.empty(n * 3, np.float32)
                    me.attributes[attr_name].data.foreach_get("vector", buf)
                    v[:, k] = buf.reshape(-1, 3)
            vals.append(v)
        _cache.update(key=key, co=np.concatenate(cos), vals=np.concatenate(vals), pos={})
    return _cache["co"], _cache["vals"]


def _follow_color(mat):
    """The baked light of a foreign material uses its current Base Color:
    patches, stickers and skins are often put on after the light."""
    mul = mat.node_tree.nodes.get(BAKED_COLOR) if mat.node_tree else None
    bsdf = _principled(mat.node_tree) if mul else None
    color = bsdf.inputs["Base Color"] if bsdf else None
    if color is None or not color.is_linked:
        return
    albedo = mul.inputs["A"]
    if not albedo.is_linked or albedo.links[0].from_socket != color.links[0].from_socket:
        mat.node_tree.links.new(color.links[0].from_socket, albedo)


def light_foreign(scene, depsgraph=None):
    """Probe ambient for the scene's meshes that are not part of a baked
    map, at their bounding box center. Returns the number of updated objects."""
    from mathutils import Vector
    fields = [o for o in scene.objects if o.get(FIELD) and o.type == "MESH"]
    n = 0
    if not fields:
        for obj in scene.objects:          # map removed: no ambient left over
            if obj.get(AUTO):
                for name in AMBIENT + (PROBE_FLAG, AUTO):
                    obj.pop(name, None)
                obj.update_tag()
                n += 1
        return n
    import numpy as np
    co, vals = _field(fields)
    seen = _cache["pos"]
    maps = set()
    for col in bpy.data.collections:
        if col.get("cs_map_map"):
            maps.add(col)
            maps.update(col.children_recursive)
    for obj in scene.objects:
        if obj.type != "MESH" or any(c in maps for c in obj.users_collection):
            continue
        for slot in obj.material_slots:
            if slot.material is not None:
                _follow_color(slot.material)
        ev = obj.evaluated_get(depsgraph) if depsgraph is not None else obj
        center = ev.matrix_world @ (sum((Vector(c) for c in ev.bound_box), Vector()) / 8.0)
        pos = tuple(round(c, 3) for c in center)
        if seen.get(obj.name) == pos and obj.get(AUTO):
            continue
        seen[obj.name] = pos
        for slot in obj.material_slots:
            if slot.material is not None and slot.material.get("cs_map_shader") not in SKIP_SHADERS:
                add_lightmap(slot.material, None, (1.0, 1.0), vertex_probes=False, lightmap=False)
        i = int(np.argmin(((co - np.array(center)) ** 2).sum(1)))
        # the evaluated copy too: an animation render has synced it already
        for target in {obj, ev}:
            for k, name in enumerate(AMBIENT):
                target[name] = [float(c) for c in vals[i, k]]
            target[PROBE_FLAG] = target[AUTO] = 1
        if depsgraph is None or depsgraph.mode != "RENDER":
            obj.update_tag()        # in a render it drops the animated transform of the frame
        n += 1
    return n


@bpy.app.handlers.persistent
def _on_update(scene, depsgraph=None):
    light_foreign(scene, depsgraph)


def register():
    for hs in (bpy.app.handlers.depsgraph_update_post, bpy.app.handlers.frame_change_post):
        if _on_update not in hs:
            hs.append(_on_update)


def unregister():
    for hs in (bpy.app.handlers.depsgraph_update_post, bpy.app.handlers.frame_change_post):
        if _on_update in hs:
            hs.remove(_on_update)
