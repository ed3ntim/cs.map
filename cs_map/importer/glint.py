# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 AND MIT
# Copyright (c) 2026 ed3n
# Formulas after ValveResourceFormat snow_glint.slang (MIT), see THIRD_PARTY.md.
"""Snow glint: small disks in a grid of one game unit cells, each with its
own tilted normal, that catch the sun and the sky as sharp sparkles and
twinkle over the scene time. Strength per snow layer (``g_bSnowLayer{n}``
x ``g_flSnowGlintStrength{n}``), shared look from ``g_flSnowGlint*``."""

import math

import bpy

from . import wind

GLINT = "cs_map Snow Glint"
ROUGHNESS = 0.3           # GGX alpha 0.09: the game's cone of about 5 degrees
EDGE = 0.02               # soft disk edge, in cells

# group input -> (material parameter, default)
INPUTS = {
    "Intensity": ("g_flSnowGlintIntensity", 1.0), "Sparkle": ("g_flSnowGlintSparkle", 1.0),
    "Twinkle Amount": ("g_flSnowGlintTwinkleAmount", 0.02), "Twinkle Speed": ("g_flSnowGlintTwinkleSpeed", 5.0)}


def layer_strengths(m):
    """Glint strength of layers 1..3 (0 where the layer is no snow)."""
    return [float(bool(m.i(f"g_bSnowLayer{i}", 0))) * m.f(f"g_flSnowGlintStrength{i}", 1.0) for i in (1, 2, 3)]


def wants_glint(m):
    return any(s > 0.0 for s in layer_strengths(m))


def _hash(t, cell, w):
    n = t.node("ShaderNodeTexWhiteNoise", noise_dimensions="4D")
    t.links.new(cell, n.inputs["Vector"])
    n.inputs["W"].default_value = w
    return n.outputs["Color"], n.outputs["Value"]


def glint_group():
    g = bpy.data.node_groups.get(GLINT)
    if g is not None:
        return g
    t = wind.Tree(GLINT, ("Strength", *INPUTS))
    t.group.interface.new_socket("Shader", in_out="OUTPUT", socket_type="NodeSocketShader")
    # half a cell off the game's grid: floors lie on whole units and would
    # cut every cell at its border, where no disk reaches
    p = t.vec("ADD", t.position(), (0.5,) * 3)
    cell = t.vec("FLOOR", p)
    inside = t.vec("SUBTRACT", p, cell)
    jitter, _ = _hash(t, cell, 0.0)
    offset, size = _hash(t, cell, 1.0)
    _, phase = _hash(t, cell, 2.0)
    # the disk of the cell
    radius = t.math("MULTIPLY_ADD", size, 0.15, 0.1)
    centre = t.vec("MULTIPLY_ADD", offset, (0.5,) * 3, (0.25,) * 3)
    dist = t.vec("LENGTH", t.vec("SUBTRACT", inside, centre))
    ramp = t.node("ShaderNodeMapRange", dist, interpolation_type="SMOOTHSTEP")
    t.links.new(t.math("SUBTRACT", radius, EDGE), ramp.inputs["From Min"])
    t.links.new(t.math("ADD", radius, EDGE), ramp.inputs["From Max"])
    ramp.inputs["To Min"].default_value, ramp.inputs["To Max"].default_value = 1.0, 0.0
    disk = ramp.outputs["Result"]
    # each disk twinkles on its own phase
    ox = t.split(offset)[0]
    time = t.math("MULTIPLY", t.math("MULTIPLY", t.wind()["Time"], t.inputs["Twinkle Speed"]),
                  t.math("MULTIPLY_ADD", ox, 0.5, 0.75))
    tw1 = t.math("SINE", t.math("MULTIPLY_ADD", phase, math.tau, time))
    tw2 = t.math("SINE", t.math("MULTIPLY_ADD", phase, 2.1 * math.tau, t.math("MULTIPLY", time, 1.37)))
    twinkle = t.times(t.xyz(tw1, tw2), t.inputs["Twinkle Amount"])
    tilt = t.vec("ADD", t.vec("MULTIPLY_ADD", jitter, (2.0,) * 3, (-1.0,) * 3), twinkle)
    geo = t.nodes.new("ShaderNodeNewGeometry").outputs
    normal, view = geo["Normal"], geo["Incoming"]
    tilted = t.vec("NORMALIZE", t.vec("ADD", normal, t.times(tilt, 0.9)))
    lift = t.math("MAXIMUM", t.math("SUBTRACT", 0.1, t.vec("DOT_PRODUCT", tilted, normal)), 0.0)
    glint_normal = t.vec("NORMALIZE", t.vec("ADD", tilted, t.times(normal, lift)))
    # only disks whose mirror direction leaves the surface
    v_n = t.vec("DOT_PRODUCT", view, glint_normal)
    mirror = t.math("SUBTRACT", t.math("MULTIPLY", t.math("MULTIPLY", v_n, 2.0),
                                       t.vec("DOT_PRODUCT", glint_normal, normal)),
                    t.vec("DOT_PRODUCT", view, normal))
    facing = t.math("MULTIPLY", mirror, 4.0, clamp=True)
    intensity = t.math("MULTIPLY", t.math("MULTIPLY", t.inputs["Strength"], t.inputs["Intensity"]), 0.75,
                       clamp=True)
    amount = t.math("MULTIPLY", t.math("MULTIPLY", disk, intensity), facing)
    weight = t.math("MULTIPLY", amount, t.inputs["Sparkle"])
    gloss = t.node("ShaderNodeBsdfGlossy", distribution="GGX")
    gloss.inputs["Roughness"].default_value = ROUGHNESS
    t.links.new(t.node("ShaderNodeCombineColor", weight, weight, weight).outputs[0], gloss.inputs["Color"])
    t.links.new(glint_normal, gloss.inputs["Normal"])
    t.links.new(gloss.outputs[0], t.nodes.new("NodeGroupOutput").inputs["Shader"])
    return t.group


def apply(builder, strength):
    """Add the glint over the surface of the material ``builder`` builds.
    ``strength``: float or socket, the glint strength of the blended layers."""
    if isinstance(strength, (int, float)) and strength <= 0.0:
        return
    m = builder.m
    node = builder.node("ShaderNodeGroup", 650)
    node.node_tree = glint_group()
    node.inputs["Scale"].default_value = builder.scale
    for key, (param, default) in INPUTS.items():
        node.inputs[key].default_value = m.f(param, default)
    if isinstance(strength, (int, float)):
        node.inputs["Strength"].default_value = strength
    else:
        builder.link(strength, node.inputs["Strength"])
    add = builder.node("ShaderNodeAddShader", 750)
    add.label = "Snow Glint"
    builder.link(builder.surface(), add.inputs[0])
    builder.link(node.outputs["Shader"], add.inputs[1])
    builder.link(add.outputs[0], builder.out.inputs["Surface"])
