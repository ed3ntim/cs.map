# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Rain from the map's own particle emitters (``info_particle_system`` with
``particles/rain_fx/*``, e.g. de_train, de_ancient_night).

One object per emitter: a pool of spawn points (spawn values from
:mod:`source2.particles`, ``slots`` times the drops alive at a time) and
the Geometry Nodes group ``cs_map Rain``, which moves every drop over the
scene time,

    cycle, age = divmod(t + phase * life, life)
    drawn while cycle mod slots == slot
    position = p0 + v0 * age + g * age^2 / 2

and draws it as a thin streak along its velocity, as long as the visible
trail renderer makes it (speed x trail x LengthScale, at most MaxLength).
A drop that dies is replaced by one at another spawn point, as in the
game; without that, short lived drops would flicker in place.
Nothing is baked: every frame shows the rain in its steady state, in
EEVEE and Cycles.

Ground splashes are sprites (``cs_map Splash``): the same pool and motion,
drawn as a card that faces the active camera, stands on the drop and grows
over its lifetime while it plays the frames of the texture's sprite sheet.
The frame table rides along as extra points of the emitter's mesh.
"""

import bpy
import numpy as np
from mathutils import Matrix

from ..source2 import entities as E
from ..source2 import particles as P

GROUP = "cs_map Rain"
GROUP_VERSION = 4
MATERIAL = "cs_map Rain"
STREAK_UV = "cs_streak"  # across and along a streak, 0..1
PREFIX = "particles/rain_fx/"
MIN_WIDTH = 0.2          # game units: thinner streaks vanish in a render
STRENGTH = 0.12          # light a drop scatters at full alpha
SPLASH = "cs_map Splash"
SPLASH_VERSION = 2
MIN_TRANSPARENT_BOUNCES = 32
CARD_UV = "cs_card"      # 0..1 across the card, v up


def is_rain(ent):
    return (ent.get("classname") == "info_particle_system"
            and str(ent.get("effect_name", "")).replace("\\", "/").lower().startswith(PREFIX))


# -- material ------------------------------------------------------------------

def rain_material():
    """Streak that adds light to what lies behind it, as the game blends
    it: a dim drop is all but invisible, one near a lamp lights up. It
    scatters light from all sides, mirrors a little (baked lights only
    have highlights) and takes its strength per drop from the instance
    attribute ``cs_alpha``. It fades out towards all its edges, as the
    soft glow texture of the game's streaks does."""
    mat = bpy.data.materials.get(MATERIAL)
    if mat is not None and mat.get("cs_map_rain") == GROUP_VERSION:
        return mat
    if mat is None:
        mat = bpy.data.materials.new(MATERIAL)
    mat["cs_map_rain"] = GROUP_VERSION
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (800, 0)
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_type = "INSTANCER"
    attr.attribute_name = "cs_alpha"
    attr.location = (-400, 0)
    clamp = nt.nodes.new("ShaderNodeClamp")
    clamp.location = (-200, 0)
    nt.links.new(attr.outputs["Fac"], clamp.inputs["Value"])
    uv = nt.nodes.new("ShaderNodeAttribute")
    uv.attribute_name = STREAK_UV
    uv.location = (-900, -200)
    xy = nt.nodes.new("ShaderNodeSeparateXYZ")
    xy.location = (-750, -200)
    nt.links.new(uv.outputs["Vector"], xy.inputs[0])
    power = _math(nt, "MULTIPLY", clamp.outputs[0], STRENGTH, -50, -300)
    for k in range(2):      # 4 x (1 - x): 0 at the edges, 1 in the middle
        x = xy.outputs[k]
        fade = _math(nt, "MULTIPLY", _math(nt, "MULTIPLY", x, 4.0, -600, -200 - 200 * k),
                     _math(nt, "SUBTRACT", 1.0, x, -600, -300 - 200 * k), -400, -200 - 200 * k)
        power = _math(nt, "MULTIPLY", power, fade, -200 + 100 * k, -500)
    surface = nt.nodes.new("ShaderNodeBsdfTransparent")
    surface.location = (0, 200)
    for k, kind in enumerate(("ShaderNodeBsdfDiffuse", "ShaderNodeBsdfTranslucent", "ShaderNodeBsdfGlossy")):
        part = nt.nodes.new(kind)
        part.location = (0, 50 - 150 * k)
        nt.links.new(power, part.inputs["Color"])
        if kind == "ShaderNodeBsdfGlossy":
            part.inputs["Roughness"].default_value = 0.15
        add = nt.nodes.new("ShaderNodeAddShader")
        add.location = (200 + 200 * k, 100)
        nt.links.new(surface.outputs[0], add.inputs[0])
        nt.links.new(part.outputs[0], add.inputs[1])
        surface = add
    nt.links.new(surface.outputs[0], out.inputs["Surface"])
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"
    if hasattr(mat, "use_transparent_shadow"):
        mat.use_transparent_shadow = True
    return mat


def splash_material(game, map_name, sprite, max_size=0):
    """Card that adds the sheet frame to what lies behind it: its own glow
    (self illumination) and the light it catches (diffuse), each a share
    of the texture as the renderer asks. One per texture."""
    name = f"{MATERIAL} {sprite.texture.rsplit('/', 1)[-1].rsplit('.', 1)[0]}"[:63]
    mat = bpy.data.materials.get(name)
    if mat is not None and mat.get("cs_map_splash") == SPLASH_VERSION:
        return mat
    from ..library import textures
    image = bpy.data.images.load(textures.dds_file(game, sprite.texture, map_name, max_size), check_existing=True)
    image.alpha_mode = "CHANNEL_PACKED"
    if mat is None:
        mat = bpy.data.materials.new(name)
    mat["cs_map_splash"] = SPLASH_VERSION
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (900, 0)

    def inst(key, x, y):
        a = nt.nodes.new("ShaderNodeAttribute")
        a.attribute_type = "INSTANCER"
        a.attribute_name = key
        a.location = (x, y)
        return a

    # frame cell (u0, v0 from the top, u1) and v1 of the instance; card uv 0..1 inside it
    box, v1 = inst("cs_box", -1200, 200), inst("cs_box_w", -1200, 0)
    card = nt.nodes.new("ShaderNodeAttribute")
    card.attribute_name = CARD_UV
    card.location = (-1200, -200)
    cxy = nt.nodes.new("ShaderNodeSeparateXYZ")
    cxy.location = (-1000, -200)
    nt.links.new(card.outputs["Vector"], cxy.inputs[0])
    bxy = nt.nodes.new("ShaderNodeSeparateXYZ")
    bxy.location = (-1000, 200)
    nt.links.new(box.outputs["Vector"], bxy.inputs[0])
    u0, top, u1 = bxy.outputs
    u = _math(nt, "MULTIPLY_ADD", cxy.outputs[0], _math(nt, "SUBTRACT", u1, u0, -850, 300), -700, 250)
    nt.links.new(u0, u.node.inputs[2])
    # v up: 1 - (v1 + (top - v1) * y)
    down = _math(nt, "MULTIPLY_ADD", cxy.outputs[1], _math(nt, "SUBTRACT", top, v1.outputs["Fac"], -850, 50),
                 -700, 50)
    nt.links.new(v1.outputs["Fac"], down.node.inputs[2])
    v = _math(nt, "SUBTRACT", 1.0, down, -550, 50)
    uv = nt.nodes.new("ShaderNodeCombineXYZ")
    uv.location = (-400, 150)
    nt.links.new(u, uv.inputs[0])
    nt.links.new(v, uv.inputs[1])
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = image
    tex.extension = "CLIP"
    tex.location = (-250, 150)
    nt.links.new(uv.outputs[0], tex.inputs["Vector"])
    alpha = _math(nt, "MULTIPLY", tex.outputs["Alpha"], inst("cs_alpha", -400, -150).outputs["Fac"], 0, -100)
    alpha = _math(nt, "MULTIPLY", alpha, sprite.alpha_scale, 150, -100)
    color = nt.nodes.new("ShaderNodeVectorMath")
    color.operation = "SCALE"
    color.location = (300, 100)
    nt.links.new(tex.outputs["Color"], color.inputs[0])
    nt.links.new(alpha, color.inputs["Scale"])
    surface = nt.nodes.new("ShaderNodeBsdfTransparent")
    surface.location = (300, 300)
    glow = nt.nodes.new("ShaderNodeEmission")
    glow.inputs["Strength"].default_value = sprite.self_illum
    lit = nt.nodes.new("ShaderNodeBsdfDiffuse")
    lit_color = nt.nodes.new("ShaderNodeVectorMath")
    lit_color.operation = "SCALE"
    lit_color.inputs["Scale"].default_value = sprite.diffuse
    nt.links.new(color.outputs[0], lit_color.inputs[0])
    nt.links.new(color.outputs[0], glow.inputs["Color"])
    nt.links.new(lit_color.outputs[0], lit.inputs["Color"])
    for k, part in enumerate((glow, lit)):
        part.location = (500, 100 - 150 * k)
        add = nt.nodes.new("ShaderNodeAddShader")
        add.location = (700, 200 - 100 * k)
        nt.links.new(surface.outputs[0], add.inputs[0])
        nt.links.new(part.outputs[0], add.inputs[1])
        surface = add
    nt.links.new(surface.outputs[0], out.inputs["Surface"])
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"
    if hasattr(mat, "use_transparent_shadow"):
        mat.use_transparent_shadow = True
    return mat


# -- node group ----------------------------------------------------------------

def _named(nt, name, dtype, x, y):
    n = nt.nodes.new("GeometryNodeInputNamedAttribute")
    n.data_type = dtype
    n.inputs["Name"].default_value = name
    n.location = (x, y)
    return n.outputs["Attribute"]


def _math(nt, op, a, b, x, y):
    n = nt.nodes.new("ShaderNodeMath")
    n.operation = op
    n.location = (x, y)
    for i, v in enumerate((a, b)):
        if v is None:
            continue
        if isinstance(v, (int, float)):
            n.inputs[i].default_value = v
        else:
            nt.links.new(v, n.inputs[i])
    return n.outputs[0]


def _vmath(nt, op, a, b, x, y, scale=False):
    n = nt.nodes.new("ShaderNodeVectorMath")
    n.operation = op
    n.location = (x, y)
    nt.links.new(a, n.inputs[0])
    if b is not None:
        nt.links.new(b, n.inputs[3 if scale else 1])
    return n.outputs["Value" if op == "LENGTH" else "Vector"]


def rain_group():
    """The shared node group (rebuilt when GROUP_VERSION changes)."""
    ng = bpy.data.node_groups.get(GROUP)
    if ng is not None and ng.get("cs_map_rain") == GROUP_VERSION:
        return ng
    if ng is None:
        ng = bpy.data.node_groups.new(GROUP, "GeometryNodeTree")
    ng["cs_map_rain"] = GROUP_VERSION
    ng.interface.clear()
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    nt = ng
    nt.nodes.clear()
    gin = nt.nodes.new("NodeGroupInput")
    gin.location = (-1400, 0)
    gout = nt.nodes.new("NodeGroupOutput")
    gout.location = (900, 0)

    time = nt.nodes.new("GeometryNodeInputSceneTime")
    time.location = (-1400, 300)
    life = _named(nt, "cs_life", "FLOAT", -1400, 150)
    phase = _named(nt, "cs_phase", "FLOAT", -1400, 50)
    v0 = _named(nt, "cs_v0", "FLOAT_VECTOR", -1400, -100)
    g = _named(nt, "cs_g", "FLOAT_VECTOR", -1400, -250)
    width = _named(nt, "cs_width", "FLOAT", -1400, -400)
    trail = _named(nt, "cs_trail", "FLOAT", -1400, -550)
    slot = _named(nt, "cs_slot", "FLOAT", -1400, 450)
    slots = _named(nt, "cs_slots", "FLOAT", -1400, 550)
    maxlen = _named(nt, "cs_maxlen", "FLOAT", -1400, -700)

    # age = (t + phase * life) mod life
    shifted = _math(nt, "MULTIPLY_ADD", phase, life, -1150, 200)
    nt.links.new(time.outputs["Seconds"], shifted.node.inputs[2])
    age = _math(nt, "FLOORED_MODULO", shifted, life, -950, 200)
    # drawn in one cycle out of ``slots``: cycle mod slots == slot
    cycle = _math(nt, "FLOOR", _math(nt, "DIVIDE", shifted, life, -950, 400), None, -800, 400)
    turn = _math(nt, "FLOORED_MODULO", cycle, slots, -650, 400)
    off = _math(nt, "COMPARE", turn, slot, -500, 400)
    off.node.inputs[2].default_value = 0.5
    hide = _math(nt, "SUBTRACT", 1.0, off, -350, 400)

    # position = p0 + v0 * age + g * age^2 / 2
    pos = nt.nodes.new("GeometryNodeInputPosition")
    pos.location = (-950, 0)
    move = _vmath(nt, "SCALE", v0, age, -750, -50, scale=True)
    half_sq = _math(nt, "MULTIPLY", _math(nt, "MULTIPLY", age, age, -750, 150), 0.5, -600, 150)
    fall = _vmath(nt, "SCALE", g, half_sq, -450, -150, scale=True)
    p = _vmath(nt, "ADD", _vmath(nt, "ADD", pos.outputs["Position"], move, -600, -50), fall, -300, -50)
    drop = nt.nodes.new("GeometryNodeDeleteGeometry")
    drop.domain = "POINT"
    drop.location = (-250, 250)
    nt.links.new(gin.outputs["Geometry"], drop.inputs["Geometry"])
    nt.links.new(hide, drop.inputs["Selection"])
    setpos = nt.nodes.new("GeometryNodeSetPosition")
    setpos.location = (-100, 100)
    nt.links.new(drop.outputs["Geometry"], setpos.inputs["Geometry"])
    nt.links.new(p, setpos.inputs["Position"])

    # velocity = v0 + g * age; streak along it, length = speed x trail
    vel = _vmath(nt, "ADD", v0, _vmath(nt, "SCALE", g, age, -750, -300, scale=True), -450, -300)
    speed = _vmath(nt, "LENGTH", vel, None, -300, -400)
    length = _math(nt, "MINIMUM", _math(nt, "MULTIPLY", speed, trail, -100, -400), maxlen, 0, -500)
    back = _vmath(nt, "SCALE", vel, None, -300, -250, scale=False)
    back.node.inputs[3].default_value = -1.0
    align = nt.nodes.new("FunctionNodeAlignRotationToVector")
    align.axis = "Z"
    align.location = (-100, -200)
    nt.links.new(back, align.inputs["Vector"])
    scale = nt.nodes.new("ShaderNodeCombineXYZ")
    scale.location = (100, -400)
    nt.links.new(width, scale.inputs["X"])
    nt.links.new(width, scale.inputs["Y"])
    nt.links.new(length, scale.inputs["Z"])

    # streak: two crossed unit quads from z = 0 (the drop) to z = 1 (tail)
    grid = nt.nodes.new("GeometryNodeMeshGrid")
    grid.location = (-300, 500)
    grid.inputs["Size X"].default_value = 1.0
    grid.inputs["Size Y"].default_value = 1.0
    grid.inputs["Vertices X"].default_value = 2
    grid.inputs["Vertices Y"].default_value = 2
    t1 = nt.nodes.new("GeometryNodeTransform")
    t1.location = (-100, 500)
    t1.inputs["Rotation"].default_value = (np.pi / 2, 0.0, 0.0)
    t1.inputs["Translation"].default_value = (0.0, 0.0, 0.5)
    uv = nt.nodes.new("GeometryNodeStoreNamedAttribute")
    uv.data_type = "FLOAT2"
    uv.domain = "CORNER"
    uv.inputs["Name"].default_value = STREAK_UV
    uv.location = (-200, 700)
    nt.links.new(grid.outputs["Mesh"], uv.inputs["Geometry"])
    nt.links.new(grid.outputs["UV Map"], uv.inputs["Value"])
    nt.links.new(uv.outputs["Geometry"], t1.inputs["Geometry"])
    t2 = nt.nodes.new("GeometryNodeTransform")
    t2.location = (100, 600)
    t2.inputs["Rotation"].default_value = (0.0, 0.0, np.pi / 2)
    nt.links.new(t1.outputs["Geometry"], t2.inputs["Geometry"])
    join = nt.nodes.new("GeometryNodeJoinGeometry")
    join.location = (300, 500)
    nt.links.new(t2.outputs["Geometry"], join.inputs["Geometry"])
    nt.links.new(t1.outputs["Geometry"], join.inputs["Geometry"])
    setmat = nt.nodes.new("GeometryNodeSetMaterial")
    setmat.location = (450, 500)
    setmat.inputs["Material"].default_value = rain_material()
    nt.links.new(join.outputs["Geometry"], setmat.inputs["Geometry"])

    inst = nt.nodes.new("GeometryNodeInstanceOnPoints")
    inst.location = (650, 0)
    nt.links.new(setpos.outputs["Geometry"], inst.inputs["Points"])
    nt.links.new(setmat.outputs["Geometry"], inst.inputs["Instance"])
    nt.links.new(align.outputs["Rotation"], inst.inputs["Rotation"])
    nt.links.new(scale.outputs["Vector"], inst.inputs["Scale"])
    nt.links.new(inst.outputs["Instances"], gout.inputs["Geometry"])
    return ng


def _node(nt, kind, x, y, **props):
    n = nt.nodes.new(kind)
    n.location = (x, y)
    for key, value in props.items():
        setattr(n, key, value)
    return n


def splash_group():
    """Shared node group of the ground splashes (rebuilt when SPLASH_VERSION
    changes). Per point: the motion attributes of the rain plus
    ``cs_radius``, ``cs_roll`` (radians), ``cs_grow`` (radius scale at
    birth, at death), ``cs_frames``, ``cs_rate`` (passes through the
    sheet per lifetime, or per second), ``cs_fit``, ``cs_center``
    (anchor in radii). Points with ``cs_table`` hold the frames
    (:func:`sheet_frames`): ``cs_box`` + ``cs_box_w`` the art's texture
    box, ``cs_crop`` + ``cs_crop_w`` where it lies on the card."""
    ng = bpy.data.node_groups.get(SPLASH)
    if ng is not None and ng.get("cs_map_splash") == SPLASH_VERSION:
        return ng
    if ng is None:
        ng = bpy.data.node_groups.new(SPLASH, "GeometryNodeTree")
    ng["cs_map_splash"] = SPLASH_VERSION
    ng.interface.clear()
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Material", in_out="INPUT", socket_type="NodeSocketMaterial")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    nt = ng
    nt.nodes.clear()
    ln = nt.links.new
    gin = _node(nt, "NodeGroupInput", -1600, 0)
    gout = _node(nt, "NodeGroupOutput", 1300, 0)
    a = {key: _named(nt, key, kind, -1600, -100 * i) for i, (key, kind) in enumerate((
        ("cs_life", "FLOAT"), ("cs_phase", "FLOAT"), ("cs_v0", "FLOAT_VECTOR"), ("cs_g", "FLOAT_VECTOR"),
        ("cs_slot", "FLOAT"), ("cs_slots", "FLOAT"), ("cs_radius", "FLOAT"), ("cs_roll", "FLOAT"),
        ("cs_grow", "FLOAT_VECTOR"), ("cs_frames", "FLOAT"), ("cs_rate", "FLOAT"), ("cs_fit", "FLOAT"),
        ("cs_center", "FLOAT"), ("cs_table", "BOOLEAN"), ("cs_box", "FLOAT_VECTOR"), ("cs_box_w", "FLOAT"),
        ("cs_crop", "FLOAT_VECTOR"), ("cs_crop_w", "FLOAT")))}
    time = _node(nt, "GeometryNodeInputSceneTime", -1600, 300)

    table = _node(nt, "GeometryNodeSeparateGeometry", -1300, 500, domain="POINT")
    ln(gin.outputs["Geometry"], table.inputs["Geometry"])
    ln(a["cs_table"], table.inputs["Selection"])

    # age and respawn slot as for the rain
    shifted = _math(nt, "MULTIPLY_ADD", a["cs_phase"], a["cs_life"], -1300, 200)
    ln(time.outputs["Seconds"], shifted.node.inputs[2])
    age = _math(nt, "FLOORED_MODULO", shifted, a["cs_life"], -1100, 200)
    cycle = _math(nt, "FLOOR", _math(nt, "DIVIDE", shifted, a["cs_life"], -1100, 400), None, -950, 400)
    turn = _math(nt, "FLOORED_MODULO", cycle, a["cs_slots"], -800, 400)
    shown = _math(nt, "COMPARE", turn, a["cs_slot"], -650, 400)
    shown.node.inputs[2].default_value = 0.5
    share = _math(nt, "DIVIDE", age, a["cs_life"], -950, 200)

    drops = _node(nt, "GeometryNodeDeleteGeometry", -500, 400, domain="POINT")
    ln(table.outputs["Inverted"], drops.inputs["Geometry"])
    ln(_math(nt, "SUBTRACT", 1.0, shown, -650, 300), drops.inputs["Selection"])

    pos = _node(nt, "GeometryNodeInputPosition", -1100, 0)
    move = _vmath(nt, "SCALE", a["cs_v0"], age, -900, -50, scale=True)
    half_sq = _math(nt, "MULTIPLY", _math(nt, "MULTIPLY", age, age, -900, 100), 0.5, -750, 100)
    fall = _vmath(nt, "SCALE", a["cs_g"], half_sq, -600, -150, scale=True)
    p = _vmath(nt, "ADD", _vmath(nt, "ADD", pos.outputs["Position"], move, -750, -50), fall, -450, -50)
    setpos = _node(nt, "GeometryNodeSetPosition", -300, 300)
    ln(drops.outputs["Geometry"], setpos.inputs["Geometry"])
    ln(p, setpos.inputs["Position"])

    # sheet frame: passes through the sequence over the lifetime (fit) or per second
    played = _math(nt, "MULTIPLY", _math(nt, "ADD", _math(nt, "MULTIPLY", share, a["cs_fit"], -800, -300),
                                         _math(nt, "MULTIPLY", age, _math(nt, "SUBTRACT", 1.0, a["cs_fit"],
                                                                         -950, -450), -800, -450), -650, -350),
                   a["cs_rate"], -500, -350)
    frame = _math(nt, "FLOOR", _math(nt, "MULTIPLY", _math(nt, "FRACT", played, None, -350, -350),
                                     a["cs_frames"], -200, -350), None, -50, -350)
    cell = _node(nt, "GeometryNodeSampleIndex", 100, -300, data_type="FLOAT_VECTOR", domain="POINT")
    ln(table.outputs["Selection"], cell.inputs["Geometry"])
    ln(a["cs_box"], cell.inputs["Value"])
    ln(frame, cell.inputs["Index"])
    cell_v1 = _node(nt, "GeometryNodeSampleIndex", 100, -500, data_type="FLOAT", domain="POINT")
    ln(table.outputs["Selection"], cell_v1.inputs["Geometry"])
    ln(a["cs_box_w"], cell_v1.inputs["Value"])
    ln(frame, cell_v1.inputs["Index"])

    # radius grows over the life; the card faces the camera about the vertical
    gx, gy, _ = _node(nt, "ShaderNodeSeparateXYZ", -800, -700).outputs
    ln(a["cs_grow"], gx.node.inputs[0])
    grow = _node(nt, "ShaderNodeMix", -600, -700, data_type="FLOAT")
    ln(share, grow.inputs["Factor"])
    ln(gx, grow.inputs["A"])
    ln(gy, grow.inputs["B"])
    radius = _math(nt, "MULTIPLY", a["cs_radius"], grow.outputs["Result"], -400, -700)
    cam = _node(nt, "GeometryNodeInputActiveCamera", -900, -900)
    info = _node(nt, "GeometryNodeObjectInfo", -700, -900, transform_space="RELATIVE")
    ln(cam.outputs[0], info.inputs["Object"])
    # +y away from the camera: seen from it, x runs to the right
    view = _vmath(nt, "SUBTRACT", pos.outputs["Position"], info.outputs["Location"], -500, -900)
    vx, vy, _ = _node(nt, "ShaderNodeSeparateXYZ", -350, -900).outputs
    ln(view, vx.node.inputs[0])
    flat = _node(nt, "ShaderNodeCombineXYZ", -200, -900)
    ln(vx, flat.inputs[0])
    ln(vy, flat.inputs[1])
    face = _node(nt, "FunctionNodeAlignRotationToVector", 0, -900, axis="Y", pivot_axis="Z")
    ln(flat.outputs[0], face.inputs["Vector"])
    roll = _node(nt, "ShaderNodeCombineXYZ", 0, -1100)
    ln(a["cs_roll"], roll.inputs[1])
    turn_card = _node(nt, "FunctionNodeRotateRotation", 200, -1000, rotation_space="LOCAL")
    ln(face.outputs["Rotation"], turn_card.inputs["Rotation"])
    euler = _node(nt, "FunctionNodeEulerToRotation", 100, -1150)
    ln(roll.outputs[0], euler.inputs[0])
    ln(euler.outputs[0], turn_card.inputs["Rotate By"])

    # the card: x and z -1..1, facing -y
    grid = _node(nt, "GeometryNodeMeshGrid", -300, 900)
    for key, value in (("Size X", 2.0), ("Size Y", 2.0), ("Vertices X", 2), ("Vertices Y", 2)):
        grid.inputs[key].default_value = value
    uv = _node(nt, "GeometryNodeStoreNamedAttribute", -100, 900, data_type="FLOAT2", domain="CORNER")
    uv.inputs["Name"].default_value = CARD_UV
    ln(grid.outputs["Mesh"], uv.inputs["Geometry"])
    ln(grid.outputs["UV Map"], uv.inputs["Value"])
    stand = _node(nt, "GeometryNodeTransform", 100, 900)
    stand.inputs["Rotation"].default_value = (np.pi / 2, 0.0, 0.0)
    ln(uv.outputs["Geometry"], stand.inputs["Geometry"])
    setmat = _node(nt, "GeometryNodeSetMaterial", 500, 800)
    ln(stand.outputs["Geometry"], setmat.inputs["Geometry"])
    ln(gin.outputs["Material"], setmat.inputs["Material"])

    # the frame's art on the card: size and centre in card units, the anchor on top
    crop = _node(nt, "GeometryNodeSampleIndex", 100, -1300, data_type="FLOAT_VECTOR", domain="POINT")
    crop_y = _node(nt, "GeometryNodeSampleIndex", 100, -1500, data_type="FLOAT", domain="POINT")
    for node, key in ((crop, "cs_crop"), (crop_y, "cs_crop_w")):
        ln(table.outputs["Selection"], node.inputs["Geometry"])
        ln(a[key], node.inputs["Value"])
        ln(frame, node.inputs["Index"])
    cw, ch, cx = _node(nt, "ShaderNodeSeparateXYZ", 300, -1300).outputs
    ln(crop.outputs[0], cw.node.inputs[0])
    size = _node(nt, "ShaderNodeCombineXYZ", 450, -1300)
    ln(cw, size.inputs[0])
    size.inputs[1].default_value = 1.0
    ln(ch, size.inputs[2])
    centre = _node(nt, "ShaderNodeCombineXYZ", 450, -1450)
    ln(cx, centre.inputs[0])
    ln(_math(nt, "ADD", crop_y.outputs[0], a["cs_center"], 300, -1500), centre.inputs[2])
    shift = _node(nt, "FunctionNodeRotateVector", 650, -1400)
    ln(_vmath(nt, "SCALE", centre.outputs[0], radius, 550, -1450, scale=True), shift.inputs["Vector"])
    ln(turn_card.outputs["Rotation"], shift.inputs["Rotation"])
    ln(_vmath(nt, "ADD", p, shift.outputs[0], 800, -1400), setpos.inputs["Position"])

    inst = _node(nt, "GeometryNodeInstanceOnPoints", 600, 300)
    ln(setpos.outputs["Geometry"], inst.inputs["Points"])
    ln(setmat.outputs["Geometry"], inst.inputs["Instance"])
    ln(turn_card.outputs["Rotation"], inst.inputs["Rotation"])
    ln(_vmath(nt, "SCALE", size.outputs[0], radius, 600, -1300, scale=True), inst.inputs["Scale"])
    last = inst.outputs["Instances"]
    for i, (key, kind, value) in enumerate((("cs_box", "FLOAT_VECTOR", cell.outputs[0]),
                                           ("cs_box_w", "FLOAT", cell_v1.outputs[0]),
                                           ("cs_alpha", "FLOAT", _named(nt, "cs_alpha", "FLOAT", 600, 0)))):
        store = _node(nt, "GeometryNodeStoreNamedAttribute", 800 + 150 * i, 300, data_type=kind, domain="INSTANCE")
        store.inputs["Name"].default_value = key
        ln(last, store.inputs["Geometry"])
        ln(value, store.inputs["Value"])
        last = store.outputs["Geometry"]
    ln(last, gout.inputs["Geometry"])
    return ng


# -- objects -------------------------------------------------------------------

def emitter_object(name, spec, ent, scale, collection, seed=0, frames=None, material=None):
    """Object for one emitter entity, or None if nothing to draw. A sprite
    emitter needs the sheet ``frames`` (see :func:`sheet_frames`) and its
    ``material``."""
    if not spec.drawable:
        return None
    if not spec.trails:
        return splash_object(name, spec, ent, scale, collection, seed, frames, material)
    slots = spec.slots
    s = P.sample(spec, seed=seed, count=spec.count * slots)
    m = E.transform(ent)
    rot = m[:3, :3] / np.maximum(np.linalg.norm(m[:3, :3], axis=0), 1e-9)   # no entity scale
    return drops_object(name, spec, s, slots, rot, m[:3, 3], scale, collection)


def drops_object(name, spec, s, slots, rot, origin, scale, collection):
    """Streak object for the spawn values ``s`` (``P.sample``, positions
    relative to ``origin``, game units, turned by ``rot``), or None if empty."""
    n = len(s["life"])
    if n == 0:
        return None
    g_local = rot.T @ np.asarray(spec.gravity, np.float64)
    me = bpy.data.meshes.new(name)
    me.vertices.add(n)
    me.vertices.foreach_set("co", (s["p0"] * scale).astype(np.float32).ravel())

    def attr(key, dtype, values):
        a = me.attributes.new(key, dtype, "POINT")
        a.data.foreach_set("vector" if dtype == "FLOAT_VECTOR" else "value",
                           np.asarray(values, np.float32).ravel())

    attr("cs_v0", "FLOAT_VECTOR", s["v0"] * scale)
    attr("cs_g", "FLOAT_VECTOR", np.tile(g_local * scale, (n, 1)))
    attr("cs_life", "FLOAT", s["life"])
    attr("cs_phase", "FLOAT", s["phase"])
    attr("cs_width", "FLOAT", np.maximum(2.0 * s["radius"], MIN_WIDTH) * scale)
    attr("cs_trail", "FLOAT", s["trail"] * spec.length_scale)
    attr("cs_alpha", "FLOAT", s["alpha"] * spec.alpha_scale)
    attr("cs_slot", "FLOAT", np.arange(n) % slots)
    attr("cs_slots", "FLOAT", np.full(n, slots))
    attr("cs_maxlen", "FLOAT", np.full(n, spec.max_length * scale))
    me.update()
    obj = bpy.data.objects.new(name, me)
    world = Matrix([list(r) for r in rot.tolist()]).to_4x4()
    world.translation = [c * scale for c in origin]
    obj.matrix_world = world
    mod = obj.modifiers.new("Rain", "NODES")
    mod.node_group = rain_group()
    obj.visible_shadow = False
    obj["cs_map_effect"] = spec.path
    collection.objects.link(obj)
    return obj


def sheet_frames(sheet):
    """Frames of the first sequence of a sprite sheet (:meth:`VTex.sheet`),
    without the closing frame of no time, as ``(art, crop)``: the art's
    texture box (u0, v0 from the top, u1, v1) and where it lies on the
    card, ``(width, height, x, y)`` as shares of the card and its centre in
    card units (-1..1, y up). The game crops the card the same way, so
    the empty part of a frame costs nothing. No sheet: one whole frame."""
    whole = ((0.0, 0.0, 1.0, 1.0), (1.0, 1.0, 0.0, 0.0))
    if not sheet or not sheet[0][0]:
        return [whole]
    frames = [f for f in sheet[0][0] if f[0] > 0.0] or sheet[0][0][:1]
    out = []
    for _t, cell, art in frames:
        w, h = cell[2] - cell[0], cell[3] - cell[1]
        if w <= 0.0 or h <= 0.0 or art[2] <= art[0] or art[3] <= art[1]:
            out.append(((0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0)))     # nothing drawn
            continue
        x0, x1 = (art[0] - cell[0]) / w, (art[2] - cell[0]) / w
        y0, y1 = (art[1] - cell[1]) / h, (art[3] - cell[1]) / h
        out.append((tuple(art), (x1 - x0, y1 - y0, x0 + x1 - 1.0, 1.0 - y0 - y1)))
    return out


def allow_overlap(scene):
    """Splash cards seen flat from afar lie many deep; Cycles turns a pixel
    black once it passes more transparent surfaces than allowed (8 by
    default, Train needs up to 32)."""
    if hasattr(scene, "cycles"):
        scene.cycles.transparent_max_bounces = max(scene.cycles.transparent_max_bounces, MIN_TRANSPARENT_BOUNCES)


def splash_object(name, spec, ent, scale, collection, seed, frames, material):
    if spec.sprite is None or not frames or material is None:
        return None
    slots = spec.slots
    s = P.sample(spec, seed=seed, count=spec.count * slots)
    m = E.transform(ent)
    rot = m[:3, :3] / np.maximum(np.linalg.norm(m[:3, :3], axis=0), 1e-9)
    return sprites_object(name, spec, s, slots, rot, m[:3, 3], scale, collection, frames, material)


def sprites_object(name, spec, s, slots, rot, origin, scale, collection, frames, material):
    """Splash object for the spawn values ``s`` (as :func:`drops_object`)."""
    sprite = spec.sprite
    if sprite is None or not frames or material is None:
        return None
    n = len(s["life"])
    if n == 0:
        return None
    g_local = rot.T @ np.asarray(spec.gravity, np.float64)
    nf = len(frames)
    me = bpy.data.meshes.new(name)
    me.vertices.add(n + nf)
    me.vertices.foreach_set("co", np.concatenate((s["p0"] * scale, np.zeros((nf, 3)))).astype(np.float32).ravel())

    def attr(key, dtype, values, table=0.0):
        a = me.attributes.new(key, dtype, "POINT")
        values = np.asarray(values, np.float32)
        pad = np.full((nf,) + values.shape[1:], table, np.float32)
        a.data.foreach_set({"FLOAT_VECTOR": "vector", "BOOLEAN": "value"}.get(dtype, "value"),
                           np.concatenate((values, pad)).ravel().astype(bool if dtype == "BOOLEAN" else np.float32))
        return a

    def const(value):
        return np.full(n, value, np.float32)

    attr("cs_v0", "FLOAT_VECTOR", s["v0"] * scale)
    attr("cs_g", "FLOAT_VECTOR", np.tile(g_local * scale, (n, 1)))
    attr("cs_life", "FLOAT", s["life"], 1.0)
    attr("cs_phase", "FLOAT", s["phase"])
    attr("cs_slot", "FLOAT", np.arange(n) % slots)
    attr("cs_slots", "FLOAT", const(slots), 1.0)
    attr("cs_alpha", "FLOAT", s["alpha"])
    attr("cs_radius", "FLOAT", s["radius"] * scale)
    attr("cs_roll", "FLOAT", np.radians(s["roll"]))
    attr("cs_grow", "FLOAT_VECTOR", np.tile((*spec.radius_scale, 0.0), (n, 1)))
    attr("cs_frames", "FLOAT", const(nf))
    attr("cs_rate", "FLOAT", const(sprite.animation_rate))
    attr("cs_fit", "FLOAT", const(float(sprite.fit_lifetime)))
    attr("cs_center", "FLOAT", const(sprite.center_y))
    attr("cs_table", "BOOLEAN", np.zeros(n), 1.0)
    for key, k in (("cs_box", 0), ("cs_crop", 1)):
        table = np.zeros((n + nf, 4), np.float32)
        table[n:] = [f[k] for f in frames]
        me.attributes.new(key, "FLOAT_VECTOR", "POINT").data.foreach_set("vector", table[:, :3].ravel())
        me.attributes.new(key + "_w", "FLOAT", "POINT").data.foreach_set("value", table[:, 3])
    me.update()
    obj = bpy.data.objects.new(name, me)
    world = Matrix([list(r) for r in rot.tolist()]).to_4x4()
    world.translation = [c * scale for c in origin]
    obj.matrix_world = world
    mod = obj.modifiers.new("Splash", "NODES")
    mod.node_group = splash_group()
    socket = next(i for i in mod.node_group.interface.items_tree
                  if getattr(i, "in_out", "") == "INPUT" and i.socket_type == "NodeSocketMaterial")
    if hasattr(mod, "properties"):          # Blender 5.2: modifier inputs as RNA
        getattr(mod.properties.inputs, socket.identifier).value = material
    else:  # pragma: no cover - older Blender
        mod[socket.identifier] = material
    obj.visible_shadow = False
    obj["cs_map_effect"] = spec.path
    obj["cs_map_splash"] = True
    collection.objects.link(obj)
    return obj


def sprite_look(game, map_name, sprite, max_size=None, errors=None):
    """(sheet frames, material) of a splash sprite, (None, None) on failure."""
    from .. import utils
    from ..source2.vtex import VTex
    try:
        sheet = VTex.from_resource(game.resource(sprite.texture, map_name)).sheet()
        return (sheet_frames(sheet),
                splash_material(game, map_name, sprite, utils.texture_size() if max_size is None else max_size))
    except Exception as exc:
        if errors is not None:
            errors.append((sprite.texture, f"rain splash: {exc}"))
        return None, None


def build_rain(game, map_name, ents, scale, collection, near=None, errors=None, max_size=None):
    """Rain objects for all rain emitters of the map. ``near(point)``:
    optional filter in game units (region import). Returns (objects,
    skipped) with ``skipped`` the emitters without drawable drops.
    ``max_size``: size limit of the splash textures (default: preferences)."""
    errors = errors if errors is not None else []
    specs = {}
    looks = {}          # sprite texture -> (frames, material)
    objs, skipped = [], 0
    for i, ent in enumerate(e for e in ents if is_rain(e)):
        if str(ent.get("start_active", True)).lower() in ("0", "false"):
            continue
        if near is not None and not near(np.asarray(E.vec(ent.get("origin")))):
            continue
        path = str(ent["effect_name"]).replace("\\", "/")
        if path not in specs:
            try:
                specs[path] = P.parse(game.resource(path, map_name).kv("DATA"), path)
            except Exception as exc:
                specs[path] = None
                errors.append((path, f"rain: {exc}"))
        spec = specs[path]
        if spec is None:
            continue
        name = f"Rain {path.rsplit('/', 1)[-1].rsplit('.', 1)[0]}"
        frames = material = None
        if not spec.trails and spec.sprite is not None:
            tex = spec.sprite.texture
            if tex not in looks:
                looks[tex] = sprite_look(game, map_name, spec.sprite, max_size, errors)
            frames, material = looks[tex]
        obj = emitter_object(name, spec, ent, scale, collection, seed=i, frames=frames, material=material)
        if obj is None:
            skipped += 1
        else:
            objs.append(obj)
    return objs, skipped
