# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 AND MIT
# Copyright (c) 2026 ed3n
# Formulas from ValveResourceFormat common/wetness.slang (MIT), see THIRD_PARTY.md.
"""Wet surfaces and puddles of materials with ``F_WETNESS``.

The game paints wetness into the vertex stream ``BlendParams``: blue is
the wetness paint, alpha widens the puddle edges. Puddles fill where the
layer's height map lies below a water level that rises with the paint,
on nearly level surfaces only (unless the material allows puddles on
walls). Around them the surface darkens and turns glossy.

The math follows the "old" wetness path of csgo_environment(_blend) as
reconstructed in ValveResourceFormat (MIT, see THIRD_PARTY.md). Static
only: no ripples, rain impacts or wave texture (its alpha is taken as
the neutral 0.5).

Weather: the scene custom property ``cs_map_wet_drying`` (0 wet,
1 dry, VRF's ``envWetnessDryingAmount``) dries every wet material of
the file. Absent means 0, the state every official map ships with.

Rain (#30, :mod:`importer.rainfall`): the scene property
``cs_map_rain_wetness`` wets the surfaces under the open sky, marked by
the attribute ``cs_map_rain`` (1 open, per point of the mesh or as
object property), as if the paint were at least that high. Absent means
no rain.
"""

import bpy

GROUP = "cs_map Wetness"
GROUP_VERSION = 2
DRYING_PROP = "cs_map_wet_drying"
RAIN_PROP = "cs_map_rain_wetness"      # scene: wetness of the rain, 0..1
OPEN_SKY = "cs_map_rain"                # 1 where rain falls on the surface

# material parameter -> (group input, default)
PARAMS = (
    ("g_fPuddleRoughness", "Puddle Roughness", 0.02),
    ("g_fPuddleBlendSoftness", "Puddle Softness", 0.08),
    ("g_fWetEdgeSpread", "Wet Edge Spread", 0.2),
    ("g_fWetEdgeStrength", "Wet Edge Strength", 0.5),
    ("g_fPuddleStrength", "Puddle Strength", 1.0),
    ("g_fWetnessStrength", "Wetness Strength", 1.0),
    ("g_fPuddleSedimentOpacity", "Sediment Opacity", 0.25),
    ("g_fPuddleSedimentHeight", "Sediment Height", 0.9),
)
SEDIMENT_COLOR = (0.62, 0.56, 0.5)


def wants_wetness(m):
    """True for materials the game renders wet."""
    if not m.i("F_WETNESS"):
        return False
    return m.f("g_fPuddleStrength", 1.0) + m.f("g_fWetnessStrength", 1.0) > 0.0


class _G:
    """Tiny helper to write math chains inside a node group."""

    def __init__(self, tree):
        self.n, self.l = tree.nodes, tree.links

    def _set(self, sock, val):
        if isinstance(val, (int, float)):
            sock.default_value = val
        elif isinstance(val, tuple):
            sock.default_value = val
        else:
            self.l.new(val, sock)

    def m(self, op, a, b=None, clamp=False):
        node = self.n.new("ShaderNodeMath")
        node.operation = op
        node.use_clamp = clamp
        self._set(node.inputs[0], a)
        if b is not None:
            self._set(node.inputs[1], b)
        return node.outputs[0]

    def sat(self, a):
        return self.m("ADD", a, 0.0, clamp=True)

    def mix_f(self, a, b, fac):
        node = self.n.new("ShaderNodeMix")
        node.data_type = "FLOAT"
        self._set(node.inputs["Factor"], fac)
        self._set(node.inputs[2], a)
        self._set(node.inputs[3], b)
        return node.outputs[0]

    def mix_c(self, a, b, fac, blend="MIX"):
        node = self.n.new("ShaderNodeMix")
        node.data_type = "RGBA"
        node.blend_type = blend
        node.clamp_factor = True
        self._set(node.inputs["Factor"], fac)
        self._set(node.inputs[6], a)
        self._set(node.inputs[7], b)
        return node.outputs[2]

    def v(self, op, a, b=None, scale=None):
        node = self.n.new("ShaderNodeVectorMath")
        node.operation = op
        self._set(node.inputs[0], a)
        if b is not None:
            self._set(node.inputs[1], b)
        if scale is not None:
            self._set(node.inputs["Scale"], scale)
        return node.outputs["Vector"] if op not in ("LENGTH", "DOT_PRODUCT", "DISTANCE") else node.outputs["Value"]

    def smoothstep(self, e0, e1, x):
        """GLSL smoothstep, edges may be reversed."""
        node = self.n.new("ShaderNodeMapRange")
        node.interpolation_type = "SMOOTHSTEP"
        node.clamp = True
        self._set(node.inputs["Value"], x)
        self._set(node.inputs["From Min"], e0)
        self._set(node.inputs["From Max"], e1)
        return node.outputs["Result"]


def _socket(tree, name, in_out, kind, default=None):
    s = tree.interface.new_socket(name, in_out=in_out, socket_type=kind)
    if default is not None and hasattr(s, "default_value"):
        s.default_value = default
    return s


def wetness_group():
    """Color, roughness, normal + wetness paint and height -> wet versions."""
    g = bpy.data.node_groups.get(GROUP)
    if g is not None and g.get("cs_map_version") == GROUP_VERSION:
        return g
    if g is not None:
        g.name = GROUP + " (old)"
    g = bpy.data.node_groups.new(GROUP, "ShaderNodeTree")
    g["cs_map_version"] = GROUP_VERSION
    _socket(g, "Color", "INPUT", "NodeSocketColor", (0.5, 0.5, 0.5, 1.0))
    _socket(g, "Roughness", "INPUT", "NodeSocketFloat", 0.7)
    _socket(g, "Normal", "INPUT", "NodeSocketVector", (0.0, 0.0, 1.0))
    _socket(g, "Height", "INPUT", "NodeSocketFloat", 0.5)
    _socket(g, "Wet Paint", "INPUT", "NodeSocketFloat", 0.0)
    _socket(g, "Paint Softness", "INPUT", "NodeSocketFloat", 0.0)
    _socket(g, "Darkening", "INPUT", "NodeSocketFloat", 1.0)
    _socket(g, "Vertical Puddles", "INPUT", "NodeSocketFloat", 0.0)
    for _param, name, default in PARAMS:
        _socket(g, name, "INPUT", "NodeSocketFloat", default)
    _socket(g, "Sediment Color", "INPUT", "NodeSocketColor", (0.34, 0.27, 0.21, 1.0))
    _socket(g, "Color", "OUTPUT", "NodeSocketColor")
    _socket(g, "Roughness", "OUTPUT", "NodeSocketFloat")
    _socket(g, "Normal", "OUTPUT", "NodeSocketVector")
    _socket(g, "Wet", "OUTPUT", "NodeSocketFloat")
    _socket(g, "Puddle", "OUTPUT", "NodeSocketFloat")

    x = _G(g)
    i = g.nodes.new("NodeGroupInput").outputs
    out = g.nodes.new("NodeGroupOutput")
    out.location = (2000, 0)
    h = i["Height"]

    geo = g.nodes.new("ShaderNodeNewGeometry")
    nz = g.nodes.new("ShaderNodeSeparateXYZ")
    x.l.new(geo.outputs["True Normal"], nz.inputs[0])
    up = x.m("POWER", x.m("MAXIMUM", nz.outputs["Z"], 0.0), 32.0)

    drying = g.nodes.new("ShaderNodeAttribute")
    drying.attribute_type = "VIEW_LAYER"
    drying.attribute_name = DRYING_PROP
    dry = x.sat(drying.outputs["Fac"])

    # rain: the open sky at least as wet as the rain's amount
    amount = g.nodes.new("ShaderNodeAttribute")
    amount.attribute_type = "VIEW_LAYER"
    amount.attribute_name = RAIN_PROP
    sky = []
    for kind in ("GEOMETRY", "OBJECT"):
        a = g.nodes.new("ShaderNodeAttribute")
        a.attribute_type = kind
        a.attribute_name = OPEN_SKY
        sky.append(a.outputs["Fac"])
    rain = x.m("MULTIPLY", x.sat(x.m("ADD", *sky)), x.sat(amount.outputs["Fac"]))
    paint = x.m("MAXIMUM", x.sat(i["Wet Paint"]), rain)

    # coverage: paint, capped by what drying took back (bites past half)
    dry_cap = x.m("SUBTRACT", 1.0, x.m("MULTIPLY", x.sat(x.m("SUBTRACT", dry, 0.5)), 2.0))
    coverage = x.m("MINIMUM", paint, dry_cap)
    over = x.sat(x.m("SUBTRACT", coverage, 0.75))
    water = x.m("ADD", coverage, x.m("MULTIPLY", x.m("MULTIPLY", over, over), 4.0))
    edge_level = x.m("SUBTRACT", water, i["Wet Edge Spread"])
    fade = x.sat(x.m("MULTIPLY", water, 20.0))

    flat_level = x.m("MAXIMUM", x.m("SUBTRACT", x.m("MULTIPLY", water, up), i["Wet Edge Spread"]), 0.0)
    wall_level = x.m("MAXIMUM", edge_level, 0.0)
    level = x.mix_f(flat_level, wall_level, i["Vertical Puddles"])

    soft = x.m("MAXIMUM", i["Puddle Softness"], 0.001)
    e0 = x.m("ADD", level, soft)
    e1 = x.m("SUBTRACT", level, x.m("ADD", i["Paint Softness"], x.m("MULTIPLY", soft, 2.0)))
    puddle = x.m("MULTIPLY", x.smoothstep(e0, e1, h), fade)

    edge_lo = x.m("SUBTRACT", edge_level, x.m("MULTIPLY", water, 0.2))
    edge = x.m("MULTIPLY", x.m("MULTIPLY", x.smoothstep(coverage, edge_lo, h), i["Wet Edge Strength"]), fade)
    wet_edge = x.m("MULTIPLY", x.m("MAXIMUM", edge, puddle), i["Puddle Strength"])

    # negative, deeper under the water line the lower the height
    depth = x.m("SUBTRACT", x.m("SUBTRACT", coverage, 1.0), h)
    sed_h = x.m("MULTIPLY_ADD", i["Sediment Height"], 2.0)
    sed_h.node.inputs[2].default_value = -1.0
    sediment = x.m("MULTIPLY", x.m("MULTIPLY", x.sat(x.m("ADD", depth, sed_h)), i["Sediment Opacity"]), puddle)

    # sheen: wave alpha taken as 0.5 -> sat(2 * water - 0.5 * height)
    sheen = x.sat(x.m("SUBTRACT", x.m("MULTIPLY", water, 2.0), x.m("MULTIPLY", h, 0.5)))
    wetness = x.sat(x.m("ADD", x.m("MULTIPLY", x.m("MULTIPLY", sheen, i["Wetness Strength"]), fade), puddle))
    sheen_dry = x.m("SUBTRACT", 1.0, x.sat(x.m("MULTIPLY", dry, 2.0)))
    wet_amount = x.m("MAXIMUM", x.m("MULTIPLY", wetness, sheen_dry), wet_edge)

    # darken: mix(c, pow(c, 1.3) * 0.8, sat(pow(c, 0.25) * wet * rough * 8) * strength), per channel
    col = i["Color"]
    dark = x.v("SCALE", x.v("POWER", col, (1.3, 1.3, 1.3)), scale=0.8)
    k = x.m("MULTIPLY", x.m("MULTIPLY", wet_amount, i["Roughness"]), 8.0)
    fac = x.v("SCALE", x.v("POWER", col, (0.25, 0.25, 0.25)), scale=k)
    fac = x.v("MINIMUM", x.v("MAXIMUM", fac, (0.0, 0.0, 0.0)), (1.0, 1.0, 1.0))
    fac = x.v("SCALE", fac, scale=i["Darkening"])
    mixn = g.nodes.new("ShaderNodeMix")
    mixn.data_type = "VECTOR"
    mixn.factor_mode = "NON_UNIFORM"
    x.l.new(fac, mixn.inputs[1])
    x.l.new(col, mixn.inputs[4])
    x.l.new(dark, mixn.inputs[5])
    darkened = mixn.outputs[1]

    # standing water halves it, silt on top
    pooled = x.mix_c(darkened, x.v("SCALE", darkened, scale=0.5), x.sat(x.m("MULTIPLY", puddle, 1.5)))
    silt = x.mix_f(1.0, x.m("SUBTRACT", 1.0, depth), sediment)
    pooled = x.v("SCALE", pooled, scale=silt)
    color = x.mix_c(pooled, i["Sediment Color"], x.m("MULTIPLY", wet_edge, sediment))

    rough = x.sat(x.mix_f(i["Roughness"], i["Puddle Roughness"], wet_amount))

    # puddles lie flat (or follow the wall), the rest keeps its normal map
    flat = x.mix_c((0.0, 0.0, 1.0, 1.0), geo.outputs["True Normal"], i["Vertical Puddles"])
    nmix = g.nodes.new("ShaderNodeMix")
    nmix.data_type = "VECTOR"
    x.l.new(x.sat(x.m("MULTIPLY", x.m("MULTIPLY", puddle, i["Puddle Strength"]), 4.0)), nmix.inputs[0])
    x.l.new(i["Normal"], nmix.inputs[4])
    x.l.new(flat, nmix.inputs[5])
    normal = x.v("NORMALIZE", nmix.outputs[1])

    x.l.new(color, out.inputs["Color"])
    x.l.new(rough, out.inputs["Roughness"])
    x.l.new(normal, out.inputs["Normal"])
    x.l.new(wet_amount, out.inputs["Wet"])
    x.l.new(puddle, out.inputs["Puddle"])
    return g


def configure(node, m):
    """Set the material parameters on a wetness group node."""
    inp = node.inputs
    for param, name, default in PARAMS:
        inp[name].default_value = m.f(param, default)
    inp["Vertical Puddles"].default_value = 1.0 if m.i("g_bPuddlesOnVerticalSurfaces") else 0.0
    sed = m.v("g_vPuddleSedimentColor", (*SEDIMENT_COLOR, 0.0))
    inp["Sediment Color"].default_value = (*(srgb_to_linear(c) for c in sed[:3]), 1.0)


def srgb_to_linear(c):
    """The game reads the sediment color as sRGB."""
    c = min(max(float(c), 0.0), 1.0)
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
