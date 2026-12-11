# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 AND MIT
# Copyright (c) 2026 ed3n
# Formulas after ValveResourceFormat foliage_*_vs.slang (MIT), see THIRD_PARTY.md.
"""Foliage in the wind as displacement of the material: no drivers, keys or
modifiers. The time is frame / frame rate, read from the scene by the shader."""

import bpy

SWAY, NOISE, TRUNK = "cs_map Wind Sway", "cs_map Wind Noise", "cs_map Wind Trunk"
WIND = "cs_map Wind"                # shared time, direction and strength
DIRECTION = (0.70710677, 0.70710677, 0.0)
STRENGTH = 0.4                      # the game's default wind
LATTICE = 4.0                       # cells of the game's noise volume per repeat

# group input -> (material parameter, default)
SWAY_INPUTS = {
    "Sway Amount": ("g_flSwayAmount", 0.25), "Sway Speed": ("g_flSwaySpeed", 1.0),
    "Sway Scale": ("g_flSwayNoiseScale", 1.0), "Sway Falloff": ("g_flSwayFalloff", 1.0),
    "Flutter Amount": ("g_flFlutterAmount", 0.25), "Flutter Speed": ("g_flFlutterSpeed", 1.0),
    "Flutter Scale": ("g_flFlutterNoiseScale", 1.0), "Flutter Falloff": ("g_flFlutterFalloff", 1.0)}
TRUNK_INPUTS = {
    "Deflection": ("g_flTrunkDeflection", 0.0), "Start": ("g_flTrunkDeflectionStart", 0.0),
    "End": ("g_flTrunkDeflectionEnd", 300.0), "Speed": ("g_flTrunkAnimSpeed", 1.0)}


class Tree:
    """Short notation for the nodes of a group."""

    def __init__(self, name, floats=(), vectors=()):
        self.group = bpy.data.node_groups.new(name, "ShaderNodeTree")
        for key in ("Scale", *floats):
            self.group.interface.new_socket(key, in_out="INPUT", socket_type="NodeSocketFloat")
        for key in vectors:
            self.group.interface.new_socket(key, in_out="INPUT", socket_type="NodeSocketVector")
        self.nodes, self.links = self.group.nodes, self.group.links
        self.inputs = self.nodes.new("NodeGroupInput").outputs

    def node(self, kind, *args, **props):
        n = self.nodes.new(kind)
        for key, value in props.items():
            setattr(n, key, value)
        for socket, value in zip(n.inputs, args):
            if isinstance(value, bpy.types.NodeSocket):
                self.links.new(value, socket)
            else:
                socket.default_value = value
        return n

    def math(self, op, *args, clamp=False):
        return self.node("ShaderNodeMath", *args, operation=op, use_clamp=clamp).outputs[0]

    def vec(self, op, *args):
        n = self.node("ShaderNodeVectorMath", *args, operation=op)
        return n.outputs["Value" if op in ("LENGTH", "DOT_PRODUCT") else "Vector"]

    def times(self, vector, factor):
        n = self.node("ShaderNodeVectorMath", vector, operation="SCALE")
        if isinstance(factor, bpy.types.NodeSocket):
            self.links.new(factor, n.inputs["Scale"])
        else:
            n.inputs["Scale"].default_value = factor
        return n.outputs["Vector"]

    def xyz(self, x=0.0, y=0.0, z=0.0):
        return self.node("ShaderNodeCombineXYZ", x, y, z).outputs[0]

    def split(self, vector):
        return self.node("ShaderNodeSeparateXYZ", vector).outputs

    def noise(self, at, signed=True):
        n = self.nodes.new("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value = LATTICE
        n.inputs["Detail"].default_value = 0.0
        self.links.new(at, n.inputs["Vector"])
        if not signed:
            return n.outputs[0]
        return self.vec("MULTIPLY_ADD", n.outputs["Color"], (2.0,) * 3, (-1.0,) * 3)

    def position(self):
        """World position in Source units."""
        geo = self.nodes.new("ShaderNodeNewGeometry").outputs["Position"]
        return self.times(geo, self.math("DIVIDE", 1.0, self.inputs["Scale"]))

    def params(self):
        """The painted foliage parameters, as (x, y, z)."""
        attr = self.node("ShaderNodeAttribute", attribute_name="Color").outputs["Color"]
        return self.split(self.vec("MAXIMUM", self.vec("MINIMUM", attr, (1.0,) * 3), (0.001,) * 3))

    def wind(self):
        return self.node("ShaderNodeGroup", node_tree=wind_group()).outputs

    def finish(self, offset):
        """``offset`` in Source units becomes the output."""
        self.group.interface.new_socket("Displacement", in_out="OUTPUT", socket_type="NodeSocketVector")
        out = self.nodes.new("NodeGroupOutput")
        self.links.new(self.times(offset, self.inputs["Scale"]), out.inputs[0])
        return self.group


def wind_group():
    """Time, direction and strength: one place to change the wind of a scene."""
    g = bpy.data.node_groups.get(WIND)
    if g is not None:
        return g
    g = bpy.data.node_groups.new(WIND, "ShaderNodeTree")
    n, ln = g.nodes, g.links
    out = n.new("NodeGroupOutput")
    for name, kind in (("Time", "Float"), ("Direction", "Vector"), ("Strength", "Float")):
        g.interface.new_socket(name, in_out="OUTPUT", socket_type=f"NodeSocket{kind}")
    frame, fps = n.new("ShaderNodeAttribute"), n.new("ShaderNodeAttribute")
    for node, path in ((frame, "frame_current"), (fps, "render.fps")):
        node.attribute_type, node.attribute_name = "VIEW_LAYER", path
    div = n.new("ShaderNodeMath")
    div.operation = "DIVIDE"
    ln.new(frame.outputs["Fac"], div.inputs[0])
    ln.new(fps.outputs["Fac"], div.inputs[1])
    direction = n.new("ShaderNodeCombineXYZ")
    for socket, value in zip(direction.inputs, DIRECTION):
        socket.default_value = value
    strength = n.new("ShaderNodeValue")
    strength.label = "Strength"
    strength.outputs[0].default_value = STRENGTH
    for node, name in ((div, "Time"), (direction, "Direction"), (strength, "Strength")):
        ln.new(node.outputs[0], out.inputs[name])
    return g


def _droop(t, offset):
    """What bends sideways also drops."""
    x, y, _ = t.split(offset)
    flat = t.vec("LENGTH", t.xyz(x, y))
    return t.vec("ADD", offset, t.xyz(z=t.math("MULTIPLY", flat, -0.314)))


def sway_group():
    """F_VERTEX_ANIMATION 1: sway of the plant, flutter of its leaves."""
    g = bpy.data.node_groups.get(SWAY)
    if g is not None:
        return g
    t = Tree(SWAY, SWAY_INPUTS)
    i, pos, wind, (px, py, pz) = t.inputs, t.position(), t.wind(), t.params()
    height = t.math("MULTIPLY_ADD", py, 2.0, -1.0)

    def coords(shift, step, drift, kind):
        at = t.vec("ADD", pos, t.times(shift, height))
        at = t.times(t.vec("MULTIPLY", at, step), i[f"{kind} Scale"])
        return t.vec("ADD", at, t.times(drift, t.math("MULTIPLY", wind["Time"], i[f"{kind} Speed"])))

    def strength(kind, factor, mask):
        s = t.math("MULTIPLY", t.math("POWER", mask, i[f"{kind} Falloff"]), i[f"{kind} Amount"])
        return t.math("MULTIPLY", t.math("MULTIPLY", s, factor), wind["Strength"])

    at = coords((100.0, 0.0, 50.0), (0.00075, 0.00075, 0.00005), (-0.3, 0.0, -0.03), "Sway")
    gust = t.noise(t.vec("MULTIPLY", at, (0.4, 0.4, 0.125)), signed=False)
    gust = t.math("MULTIPLY", t.math("MULTIPLY", gust, gust), 1.5, clamp=True)
    x, y, _ = t.split(t.noise(at))
    way = t.xyz(t.math("MULTIPLY", x, 0.5), t.math("MULTIPLY", y, 0.5), t.math("MULTIPLY", y, 0.25))
    sway = t.vec("ADD", t.times(way, gust), wind["Direction"])
    sway = t.times(sway, t.math("MULTIPLY", strength("Sway", 150.0, px), gust))

    flutter = t.noise(coords((10.0, 5.0, 5.0), (0.0025, 0.0025, 0.0005), (-0.35, 0.0, 0.1), "Flutter"))
    flutter = t.vec("MULTIPLY", flutter, t.vec("ADD", wind["Direction"], way))
    flutter = t.times(flutter, strength("Flutter", 25.0, pz))
    return t.finish(t.vec("ADD", _droop(t, sway), _droop(t, flutter)))


def noise_group():
    """F_VERTEX_ANIMATION 2: two layers of noise (flags, cloth)."""
    g = bpy.data.node_groups.get(NOISE)
    if g is not None:
        return g
    t = Tree(NOISE, [f"{k} {n}" for n in (1, 2) for k in ("Strength", "Falloff")] + ["Use Wind"],
             [f"{k} {n}" for n in (1, 2) for k in ("Noise Scale", "Noise Speed")])
    i, pos, wind, (px, _py, pz) = t.inputs, t.position(), t.wind(), t.params()
    layers = []
    for n, mask in ((1, px), (2, pz)):
        at = t.vec("MULTIPLY", pos, t.times(i[f"Noise Scale {n}"], 0.001))
        noise = t.noise(t.vec("ADD", at, t.times(i[f"Noise Speed {n}"], wind["Time"])))
        # along the wind more than across it, if the material follows the wind
        along = t.math("MULTIPLY_ADD", t.vec("DOT_PRODUCT", noise, wind["Direction"]), 0.67, 0.33)
        along = t.math("MULTIPLY_ADD", along, wind["Strength"], -1.0)
        along = t.math("MULTIPLY_ADD", along, i["Use Wind"], 1.0)
        power = t.math("MULTIPLY", t.math("POWER", mask, i[f"Falloff {n}"]), i[f"Strength {n}"])
        layers.append(t.times(noise, t.math("MULTIPLY", power, along)))
    return t.finish(t.vec("ADD", *layers))


def trunk_group():
    """F_FOLIAGE_ANIMATION 1: the tree bends about its base. The branch
    pivots of the game's formula are on none of the map models."""
    g = bpy.data.node_groups.get(TRUNK)
    if g is not None:
        return g
    t = Tree(TRUNK, TRUNK_INPUTS)
    i, wind = t.inputs, t.wind()
    info = t.nodes.new("ShaderNodeObjectInfo")
    base = t.times(info.outputs["Location"], t.math("DIVIDE", 1.0, i["Scale"]))
    arm = t.vec("SUBTRACT", t.position(), base)
    bend = t.math("DIVIDE", t.math("SUBTRACT", t.vec("LENGTH", arm), i["Start"]), i["End"], clamp=True)
    bend = t.math("MULTIPLY", t.math("MULTIPLY", bend, i["Deflection"]), wind["Strength"])
    x, y, z = t.split(base)
    phase = t.math("FRACT", t.math("MULTIPLY", t.math("ADD", t.math("ADD", x, y), z), 0.1))
    time = t.math("MULTIPLY", t.math("ADD", wind["Time"], t.math("MULTIPLY", phase, 6.283)), i["Speed"])
    waves = [t.math("SINE", t.math("MULTIPLY", time, f)) for f in (0.71, 1.6)]
    wave = t.math("MULTIPLY", t.math("ADD", *waves), 0.5)
    # strong wind holds the tree bent instead of letting it swing freely
    calm = t.math("MULTIPLY_ADD", wave, 0.25, -0.5)
    wave = t.math("MULTIPLY_ADD", t.math("SUBTRACT", calm, wave), wind["Strength"], wave)
    angle = t.math("MULTIPLY", t.math("MULTIPLY", bend, wave), 2.0)
    side = t.vec("CROSS_PRODUCT", wind["Direction"], (0.0, 0.0, 1.0))
    return t.finish(t.times(t.vec("CROSS_PRODUCT", side, arm), angle))


def displacement(m):
    """(node group, {input: value}, farthest offset in Source units) for a
    game material that moves in the wind, or None."""
    if m.shader != "csgo_foliage":
        return None
    if m.i("F_FOLIAGE_ANIMATION") == 1:
        values = {k: m.f(*p) for k, p in TRUNK_INPUTS.items()}
        values["End"] = max(values["End"], 1.0)
        reach = values["Deflection"] * STRENGTH * 2.0 * values["End"]
        return (trunk_group(), values, reach) if values["Deflection"] > 0.0 else None
    mode = m.i("F_VERTEX_ANIMATION")
    if mode == 1:
        values = {k: m.f(*p) for k, p in SWAY_INPUTS.items()}
        reach = (150.0 * values["Sway Amount"] + 25.0 * values["Flutter Amount"]) * STRENGTH * 1.5
        return (sway_group(), values, reach) if reach > 0.0 else None
    if mode == 2:
        values = {"Use Wind": float(bool(m.i("g_bUseEnvWind")))}
        for n in (1, 2):
            values[f"Strength {n}"] = m.f(f"g_flNoise{n}Strength")
            values[f"Falloff {n}"] = m.f(f"g_flNoise{n}MaskFalloff", 1.0)
            values[f"Noise Scale {n}"] = m.v(f"g_vNoise{n}Scale")[:3]
            values[f"Noise Speed {n}"] = m.v(f"g_vNoise{n}Speed")[:3]
        reach = abs(values["Strength 1"]) + abs(values["Strength 2"])
        return (noise_group(), values, reach) if reach > 0.0 else None
    return None


def apply(mat, m, out, scale):
    """Displace ``mat`` (bpy Material) the way the game material ``m`` moves."""
    found = displacement(m)
    if found is None:
        return
    group, values, reach = found
    node = mat.node_tree.nodes.new("ShaderNodeGroup")
    node.node_tree = group
    node.location = (out.location.x - 250, out.location.y - 250)
    node.inputs["Scale"].default_value = scale
    for key, value in values.items():
        node.inputs[key].default_value = value
    mat.node_tree.links.new(node.outputs[0], out.inputs["Displacement"])
    mat.displacement_method = "DISPLACEMENT"
    mat.max_vertex_displacement = reach * scale
