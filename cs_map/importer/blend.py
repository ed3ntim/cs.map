# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 AND MIT
# Copyright (c) 2026 ed3n
# Layer weights ported from ValveResourceFormat (MIT),
# Renderer/Shaders/common/surface_height_blend.slang and
# csgo/csgo_environment_blend.frag.slang, see THIRD_PARTY.md.
"""Height blending of csgo_environment_blend: weights of layer 2 and 3
from the vertex paint (BlendParams x / y, softness w) and the red channel
of the layer height maps, as the game does it (old two-height blend, or
the height-band method with F_USE_NEW_BLENDING).

Distance dependent softness (BlendSoftnessAtRange, a mip level term) is
left out: it is close to 0 at the texel density of a render.

With F_BLEND_EFFECTS_2 / _3 the "FX" variants of the groups also give
the seam decoration of each layer (VRF ApplyBlendBorder /
ApplyOldBlendBorder, BlendBevelNormal / BlendBevelNormalOld): the border
amount on the lower and the upper side, and the bevel ramp height with
the amount it tilts the normal by. The material applies them."""

import bpy

GROUP_OLD = "cs_map Blend Old"
GROUP_NEW = "cs_map Blend New"
GROUP_VERSION = 3
FX_SUFFIX = " FX"

# (socket, default) of the material parameters, suffix = layer
PARAMS = [("Scale1", "g_flHeightMapScale1", 1.0), ("Zero1", "g_flHeightMapZeroPoint1", 0.5),
          ("Scale2", "g_flHeightMapScale2", 1.0), ("Zero2", "g_flHeightMapZeroPoint2", 0.5),
          ("Scale3", "g_flHeightMapScale3", 1.0), ("Zero3", "g_flHeightMapZeroPoint3", 0.5),
          ("Softness2", "g_flBlendSoftness2", 0.01), ("Softness3", "g_flBlendSoftness3", 0.01),
          ("Mask2", "g_flMaskWithHeight2", 0.0), ("Mask3", "g_flMaskWithHeight3", 0.0),
          ("Influence2", "g_flUnderlyingHeightMapInfluence2", 1.0),
          ("Influence3", "g_flUnderlyingHeightMapInfluence3", 1.0)]

# (socket, parameter, default) of the seam decoration, {i} = layer 2 / 3;
# parameter None: a component of a vec2 (set in configure)
FX_PARAMS = [("Border Spread{i}", "g_flBorderSpread{i}", 0.1), ("Border Softness{i}", "g_flBorderSoftness{i}", 0.1),
             ("Border Offset{i}", "g_flBorderOffset{i}", 0.0),
             ("Border Lower{i}", None, 1.0), ("Border Upper{i}", None, 0.0),
             ("Bevel Spread{i}", "g_flBevelSpread{i}", 0.1), ("Bevel Softness{i}", "g_flBevelSoftness{i}", 0.1),
             ("Bevel Offset{i}", "g_flBevelOffset{i}", 0.0), ("Bevel Strength{i}", "g_flBevelStrength{i}", 0.0),
             ("Bevel Curve{i}", "g_flBevelCurve{i}", 0.0),
             ("Bevel Lower{i}", None, 1.0), ("Bevel Upper{i}", None, 1.0)]
FX_OUTPUTS = ("Border Lower{i}", "Border Upper{i}", "Bevel Height{i}", "Bevel Amount{i}")

_FOLD = {
    "ADD": lambda a, b: a + b, "SUBTRACT": lambda a, b: a - b, "MULTIPLY": lambda a, b: a * b,
    "DIVIDE": lambda a, b: a / b if b else 0.0, "MAXIMUM": max, "MINIMUM": min,
    "GREATER_THAN": lambda a, b: 1.0 if a > b else 0.0, "ABSOLUTE": lambda a, b: abs(a),
    "POWER": lambda a, b: a ** b if a > 0.0 else 0.0,
}


class _E:
    """Math node builder; constant operands are folded in Python."""

    def __init__(self, nodes, links):
        self.n, self.l = nodes, links

    def op(self, name, a, b=0.0, clamp=False):
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            v = _FOLD[name](float(a), float(b))
            return min(max(v, 0.0), 1.0) if clamp else v
        node = self.n.new("ShaderNodeMath")
        node.operation = name
        node.use_clamp = clamp
        for i, v in enumerate((a, b)):
            if isinstance(v, (int, float)):
                node.inputs[i].default_value = v
            else:
                self.l.new(v, node.inputs[i])
        return node.outputs[0]

    def add(self, a, b): return self.op("ADD", a, b)
    def sub(self, a, b): return self.op("SUBTRACT", a, b)
    def mul(self, a, b): return self.op("MULTIPLY", a, b)
    def div(self, a, b): return self.op("DIVIDE", a, b)
    def max(self, a, b): return self.op("MAXIMUM", a, b)
    def min(self, a, b): return self.op("MINIMUM", a, b)
    def gt(self, a, b): return self.op("GREATER_THAN", a, b)
    def sat(self, a): return self.op("ADD", a, 0.0, clamp=True)

    def mix(self, a, b, t):
        return self.add(a, self.mul(self.sub(b, a), t))

    def pow(self, a, b): return self.op("POWER", self.max(a, 0.0), b)
    def abs(self, a): return self.op("ABSOLUTE", a)

    def smoothstep(self, lo, hi, x):
        t = self.sat(self.div(self.sub(x, lo), self.max(self.sub(hi, lo), 1e-6)))
        return self.mul(self.mul(t, t), self.sub(3.0, self.mul(t, 2.0)))

    def gate(self, w, threshold=0.05):
        """w where w > threshold, else 0 (layers stay out below a trace)."""
        return self.mul(w, self.gt(w, threshold))


def _group(name, outputs, fx=False):
    g = bpy.data.node_groups.new(name, "ShaderNodeTree")
    g["cs_map_version"] = GROUP_VERSION
    for sock in ("Paint2", "Paint3", "Paint Softness", "Height1", "Height2", "Height3"):
        g.interface.new_socket(sock, in_out="INPUT", socket_type="NodeSocketFloat")
    for sock, _p, default in PARAMS:
        s = g.interface.new_socket(sock, in_out="INPUT", socket_type="NodeSocketFloat")
        s.default_value = default
    # facing direction masks (F_BLEND_BY_FACING_DIRECTION_n), 1 = off
    for sock in ("Facing2", "Facing3"):
        s = g.interface.new_socket(sock, in_out="INPUT", socket_type="NodeSocketFloat")
        s.default_value = 1.0
    if fx:
        for n in (2, 3):
            for sock, _p, default in FX_PARAMS:
                s = g.interface.new_socket(sock.format(i=n), in_out="INPUT", socket_type="NodeSocketFloat")
                s.default_value = default
        outputs = tuple(outputs) + tuple(o.format(i=n) for n in (2, 3) for o in FX_OUTPUTS)
    for sock in outputs:
        g.interface.new_socket(sock, in_out="OUTPUT", socket_type="NodeSocketFloat")
    gin = g.nodes.new("NodeGroupInput")
    gout = g.nodes.new("NodeGroupOutput")
    return g, {s.name: gin.outputs[s.name] for s in g.interface.items_tree if s.in_out == "INPUT"}, gout


def _cached(name):
    g = bpy.data.node_groups.get(name)
    if g is not None and g.get("cs_map_version") == GROUP_VERSION:
        return g
    if g is not None:
        bpy.data.node_groups.remove(g)
    return None


def _paint(e, x):
    return e.sat(e.sub(e.mul(x, 1.1), 0.05))


def _blend_factors(e, i):
    """Blend factors of layer 2 and 3: the paint, then the facing
    direction masks (GetBlendState, BlendLayer3)."""
    return (e.mul(_paint(e, i["Paint2"]), i["Facing2"]),
            e.mul(_paint(e, i["Paint3"]), i["Facing3"]))


def _paint_softness(e, w, softness):
    return e.max(e.min(e.add(w, softness), 1.0), 1e-4)


def _above_offset(e, below_zero, below_scale, above_zero, above_scale, softness, bf):
    """GetPaintedAboveOffset."""
    lo = e.sub(e.sub(e.mul(e.mul(below_zero, -1.0), below_scale),
                     e.mul(e.sub(1.0, above_zero), above_scale)), softness)
    hi = e.add(e.mul(e.sub(1.0, below_zero), below_scale), e.mul(above_zero, above_scale))
    return e.mix(lo, hi, bf)


def _scale_difference(e, scale, softness):
    d = e.sub(scale, softness)
    return e.add(d, e.mul(1e-4, e.gt(1e-7, e.op("ABSOLUTE", d))))


def _paint_transition(e, bf, k):
    """PaintTransitionMask: 1 across the middle of the paint gradient."""
    return e.mul(e.sat(e.mul(bf, k)), e.sat(e.mul(e.sub(1.0, bf), k)))


def _seam_band(e, difference, spread, softness, spread_param):
    """SeamBand: plateau of width spread around the seam, soft edges."""
    band = e.sub(1.0, e.smoothstep(e.sub(spread, softness), e.add(spread, softness), e.abs(difference)))
    return e.mul(band, e.sub(1.0, e.sat(e.mul(e.div(softness, e.max(spread_param, 1e-6)), 0.01))))


def _old_fx(e, i, n, gout, st, bf):
    """Border amounts and bevel of the band-overlap blend of layer ``n``
    (GetOldBorderAmount, ApplyOldBlendBorder, BlendBevelNormalOld).
    ``st``: the OldBlend_t fields."""
    # border
    soft = i[f"Border Softness{n}"]
    pm = _paint_transition(e, bf, 10.0)
    below = e.add(e.mul(st["Below"], e.add(st["BelowScale"], soft)), st["BelowOffset"])
    above = e.sub(e.add(e.mul(st["AboveDelta"], e.sub(st["AboveScale"], soft)), st["AboveOffset"]), soft)
    above_grown = e.add(above, e.mul(e.add(i[f"Border Spread{n}"], i[f"Border Offset{n}"]), pm))
    below_grown = e.add(below, e.mul(e.sub(i[f"Border Spread{n}"], i[f"Border Offset{n}"]), pm))
    shift = e.add(st["Softness"], soft)
    top = e.sub(e.max(below, above_grown), shift)
    ao_x, ao_y = e.max(e.sub(below, top), 0.0), e.max(e.sub(above_grown, top), 0.0)
    top = e.sub(e.max(below_grown, above), shift)
    bo_x, bo_y = e.max(e.sub(below_grown, top), 0.0), e.max(e.sub(above, top), 0.0)
    above_share = e.div(ao_y, e.add(e.add(ao_x, 0.001), ao_y))
    biased = e.add(bo_x, 0.001)
    amount = e.mul(above_share, e.div(biased, e.add(biased, bo_y)))
    mwh = st["MaskWithHeight"]
    e.l.new(e.mul(amount, e.sat(e.mul(e.mul(i[f"Border Lower{n}"], mwh), 2.0))), gout.inputs[f"Border Lower{n}"])
    e.l.new(e.mul(amount, e.sat(e.mul(e.mul(i[f"Border Upper{n}"], mwh), 2.0))), gout.inputs[f"Border Upper{n}"])
    # bevel: a ramp rising over the lower half of the overlap, falling over the upper
    soft = i[f"Bevel Softness{n}"]
    below = e.add(e.mul(st["Below"], e.add(st["BelowScale"], soft)), st["BelowOffset"])
    above = e.add(e.add(e.mul(st["AboveDelta"], e.sub(st["AboveScale"], soft)), st["AboveOffset"]),
                  i[f"Bevel Spread{n}"])
    top = e.sub(e.max(below, above), e.add(st["Softness"], soft))
    ov_x, ov_y = e.max(e.sub(below, top), 0.0), e.max(e.sub(above, top), 0.0)
    share = e.div(ov_y, e.add(e.add(ov_x, 0.001), ov_y))
    curve = e.max(e.mul(i[f"Bevel Curve{n}"], 2.0), 0.2)
    rise = e.pow(e.smoothstep(0.0, 0.5, share), curve)
    fall = e.pow(e.sub(1.0, e.smoothstep(0.5, 1.0, share)), curve)     # smoothstep(1, 0.5, share)
    height = e.mul(e.sub(e.add(rise, 1.0), fall), i[f"Bevel Strength{n}"])
    w = st["Weight"]
    amount = e.mul(e.mul(e.mul(rise, fall), e.smoothstep(0.0, soft, bf)), _paint_transition(e, bf, 10.0))
    amount = e.mul(amount, e.mul(e.mix(1.0, i[f"Bevel Lower{n}"], w), e.mix(i[f"Bevel Upper{n}"], 1.0, w)))
    amount = e.mul(amount, e.gt(e.abs(i[f"Bevel Strength{n}"]), 0.0))
    e.l.new(height, gout.inputs[f"Bevel Height{n}"])
    e.l.new(amount, gout.inputs[f"Bevel Amount{n}"])


def old_group(fx=False):
    """GetOldBlend (layer 2) and GetOldBlend3 (layer 3) -> composite weights
    (with ``fx`` also the seam decoration)."""
    name = GROUP_OLD + (FX_SUFFIX if fx else "")
    g = _cached(name)
    if g is not None:
        return g
    g, i, gout = _group(name, ("Weight2", "Weight3"), fx)
    e = _E(g.nodes, g.links)
    bf2, bf3 = _blend_factors(e, i)
    soft2 = _paint_softness(e, i["Paint Softness"], i["Softness2"])
    h1, h2, h3 = i["Height1"], i["Height2"], i["Height3"]
    z1, z2, z3 = i["Zero1"], i["Zero2"], i["Zero3"]
    # layer 2
    scale_below = e.add(i["Scale1"], soft2)
    scale_above = e.add(i["Scale2"], soft2)
    scale_diff = _scale_difference(e, i["Scale2"], soft2)
    below = e.mul(e.sub(h1, z1), scale_below)
    off2 = _above_offset(e, z1, scale_below, z2, scale_above, soft2, bf2)
    above = e.add(e.mul(e.sub(h2, z2), scale_diff), off2)
    top = e.max(below, above)
    wb = e.max(e.add(e.sub(below, top), soft2), 0.0)
    wa = e.max(e.add(e.sub(above, top), soft2), 0.0)
    mask2 = e.mix(0.5, h2, i["Mask2"])
    w2 = e.sat(e.mul(e.mul(e.div(wa, e.add(e.add(wb, 1e-4), wa)), mask2), 2.0))
    # layer 3 on top of the layer 2 result
    soft3 = _paint_softness(e, i["Paint Softness"], i["Softness3"])
    scale_above3 = e.add(i["Scale3"], soft3)
    scale_diff3 = _scale_difference(e, i["Scale3"], soft3)
    off3 = _above_offset(e, z1, scale_below, z3, scale_above3, soft3, bf3)
    above3 = e.add(e.mul(e.sub(h3, z3), scale_diff3), off3)
    height2 = e.mul(e.sub(h2, z2), scale_diff)
    lower = e.mix(below, e.mix(below, height2, w2), e.gt(w2, 0.05))
    top3 = e.max(lower, above3)
    x = e.max(e.add(e.sub(below, top3), soft3), 0.0)
    y = e.max(e.add(e.sub(e.add(height2, off2), top3), soft3), 0.0)
    z = e.max(e.add(e.sub(above3, top3), soft3), 0.0)
    mask3 = e.mix(0.5, h3, i["Mask3"])
    w3 = e.sat(e.mul(e.mul(e.div(z, e.add(e.add(e.add(x, 1e-4), y), z)), mask3), 2.0))
    g.links.new(e.gate(w2), gout.inputs["Weight2"])
    g.links.new(e.gate(w3), gout.inputs["Weight3"])
    if fx:
        st2 = {"Weight": w2, "Below": e.sub(h1, z1), "BelowScale": scale_below, "BelowOffset": 0.0,
               "AboveDelta": e.sub(h2, z2), "AboveScale": scale_diff, "AboveOffset": off2,
               "Softness": soft2, "MaskWithHeight": mask2}
        # layer 3 sees layers 1 and 2 as one, mixed by layer 2's weight
        st3 = {"Weight": w3, "Below": e.mix(e.sub(h1, z1), e.sub(h2, z2), w2),
               "BelowScale": e.mix(scale_below, scale_diff, w2),
               "BelowOffset": e.mul(e.mul(w2, off2), e.gt(w2, 0.05)),
               "AboveDelta": e.sub(h3, z3), "AboveScale": scale_diff3, "AboveOffset": off3,
               "Softness": soft3, "MaskWithHeight": mask3}
        _old_fx(e, i, 2, gout, st2, bf2)
        _old_fx(e, i, 3, gout, st3, bf3)
    return g


def _band_weight(e, diff, bf, raw, softness, mask):
    """BlendBandWeight."""
    softness = e.max(softness, 1e-4)
    quarter = e.mul(softness, 0.25)
    denom = e.add(quarter, 0.02)
    cross = e.sat(e.add(0.5, e.div(diff, e.mul(softness, 2.0))))
    hi = e.sat(e.div(e.sub(e.sat(e.add(e.add(bf, e.mul(diff, 0.1)), 0.2)), e.sub(0.98, quarter)), denom))
    cross = e.mix(cross, 1.0, hi)
    lo = e.sat(e.div(e.sub(denom, e.sat(e.sub(e.add(bf, e.mul(diff, 0.05)), 0.05))), denom))
    cross = e.mix(cross, 0.0, lo)
    return e.sat(e.mul(e.mul(cross, e.mix(0.5, raw, mask)), 2.0))


def _new_fx(e, i, n, gout, difference, bf, height_scale, softness, weight, raw, mask):
    """Border amount and bevel of the height-band blend of layer ``n``
    (GetSeamFrame, ApplyBlendBorder, BlendBevelNormal)."""
    pm = _paint_transition(e, bf, 5.0)
    hs = e.add(0.5, e.mul(height_scale, 0.5))
    mwh = e.mix(0.5, raw, mask)
    # border: the same amount on both sides, the blend weight decides which shows
    p_spread = i[f"Border Spread{n}"]
    spread = e.mul(e.mul(p_spread, hs), pm)
    soft = e.add(softness, i[f"Border Softness{n}"])
    amount = _seam_band(e, e.add(difference, i[f"Border Offset{n}"]), spread, soft, p_spread)
    amount = e.mul(amount, e.sat(e.mul(pm, e.mix(4.0, 1.0, e.sat(e.mul(soft, 0.5))))))
    amount = e.mul(amount, e.mix(e.sat(e.mul(e.mul(i[f"Border Lower{n}"], mwh), 2.0)),
                                 e.sat(e.mul(e.mul(i[f"Border Upper{n}"], mwh), 2.0)), weight))
    amount = e.mul(amount, e.gt(p_spread, 0.0))
    e.l.new(amount, gout.inputs[f"Border Lower{n}"])
    e.l.new(amount, gout.inputs[f"Border Upper{n}"])
    # bevel: a height ramp across the seam
    p_spread = i[f"Bevel Spread{n}"]
    spread = e.mul(e.mul(p_spread, hs), pm)
    soft = e.mul(e.add(softness, i[f"Bevel Softness{n}"]), pm)
    diff = e.add(difference, i[f"Bevel Offset{n}"])
    ramp = e.sat(e.add(e.mul(e.div(diff, e.max(e.add(spread, soft), 1e-5)), 0.5), 0.5))
    c = i[f"Bevel Curve{n}"]
    curve = e.add(1.0, e.mul(e.mul(c, c), 10.0))
    height = e.mix(e.sub(1.0, e.pow(e.sub(1.0, ramp), curve)), e.pow(ramp, curve), e.gt(c, 0.0))
    amount = e.mul(_seam_band(e, diff, spread, soft, p_spread),
                   e.mul(e.mix(i[f"Bevel Lower{n}"], i[f"Bevel Upper{n}"], weight), i[f"Bevel Strength{n}"]))
    amount = e.mul(e.mul(amount, e.gt(pm, 0.0)), e.gt(e.abs(p_spread), 0.0))
    e.l.new(height, gout.inputs[f"Bevel Height{n}"])
    e.l.new(amount, gout.inputs[f"Bevel Amount{n}"])


def new_group(fx=False):
    """BlendLayer (F_USE_NEW_BLENDING) for layer 2 and 3 -> composite weights
    (with ``fx`` also the seam decoration)."""
    name = GROUP_NEW + (FX_SUFFIX if fx else "")
    g = _cached(name)
    if g is not None:
        return g
    g, i, gout = _group(name, ("Weight2", "Weight3"), fx)
    e = _E(g.nodes, g.links)
    bf2, bf3 = _blend_factors(e, i)
    soft2 = _paint_softness(e, i["Paint Softness"], i["Softness2"])
    soft3 = _paint_softness(e, i["Paint Softness"], i["Softness3"])
    under1 = e.mul(e.sub(i["Height1"], i["Zero1"]), i["Scale1"])
    # layer 2 over layer 1 (carry: signedRaw 0, signedCarry 0, underHeight)
    signed2 = e.sub(e.mul(bf2, 2.0), 1.0)
    hps2 = e.add(e.mul(e.sub(i["Height2"], i["Zero2"]), i["Scale2"]), signed2)
    diff2 = e.sub(hps2, e.mul(under1, i["Influence2"]))
    w2 = e.mul(_band_weight(e, diff2, bf2, i["Height2"], soft2, i["Mask2"]), e.gt(bf2, 0.0))
    present2 = e.gt(w2, 0.05)
    carry2 = e.mul(e.mul(signed2, w2), present2)
    under2 = e.mix(under1, e.mix(under1, e.max(under1, hps2), w2), present2)
    raw2 = e.mul(signed2, e.gt(bf2, 0.0))
    # layer 3 over the layer 2 result
    signed3 = e.sub(e.mul(bf3, 2.0), 1.0)
    hps3 = e.add(e.add(e.mul(e.sub(i["Height3"], i["Zero3"]), i["Scale3"]), signed3), e.max(raw2, 0.0))
    diff3 = e.sub(hps3, e.mix(carry2, under2, i["Influence3"]))
    w3 = e.mul(_band_weight(e, diff3, bf3, i["Height3"], soft3, i["Mask3"]), e.gt(bf3, 0.0))
    g.links.new(e.gate(w2), gout.inputs["Weight2"])
    g.links.new(e.gate(w3), gout.inputs["Weight3"])
    if fx:
        # the difference stays 0 where a layer is not painted at all
        d2 = e.mul(diff2, e.gt(bf2, 0.0))
        d3 = e.mul(diff3, e.gt(bf3, 0.0))
        hs2 = e.max(e.abs(i["Scale1"]), e.abs(i["Scale2"]))
        hs3 = e.max(e.abs(e.mix(i["Scale1"], i["Scale2"], w2)), e.abs(i["Scale3"]))
        _new_fx(e, i, 2, gout, d2, bf2, hs2, soft2, w2, i["Height2"], i["Mask2"])
        _new_fx(e, i, 3, gout, d3, bf3, hs3, soft3, w3, i["Height3"], i["Mask3"])
    return g


def has_fx(m, layer=None):
    """Does the material decorate the seam of a layer (F_BLEND_EFFECTS_n)?"""
    layers = (2, 3) if layer is None else (layer,)
    return any(m.i(f"F_BLEND_EFFECTS_{n}") for n in layers)


def configure(node, m):
    """Material parameters into the group inputs."""
    for sock, param, default in PARAMS:
        node.inputs[sock].default_value = m.f(param, default)
    if "Border Spread2" not in node.inputs:
        return
    for n in (2, 3):
        on = has_fx(m, n)
        for sock, param, default in FX_PARAMS:
            if param is not None:
                node.inputs[sock.format(i=n)].default_value = m.f(param.format(i=n), default)
        bl, bu = m.v(f"g_vBorderLayerAmount{n}", (1.0, 0.0))[:2]
        vl, vu = m.v(f"g_vBevelLayerAmount{n}", (1.0, 1.0))[:2]
        for sock, val in (("Border Lower", bl), ("Border Upper", bu), ("Bevel Lower", vl), ("Bevel Upper", vu)):
            node.inputs[f"{sock}{n}"].default_value = val if on else 0.0
        if not on:
            node.inputs[f"Bevel Strength{n}"].default_value = 0.0


def group_for(m):
    fx = has_fx(m)
    return new_group(fx) if m.i("F_USE_NEW_BLENDING") else old_group(fx)
