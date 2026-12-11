# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Seam decoration of csgo_environment_blend (F_BLEND_EFFECTS_2 / _3):
border amounts and bevel of the blend groups baked against a Python port
of VRF surface_height_blend.slang, and the border on the material."""

import unittest

import bpy
import numpy as np

from cs_map.importer import blend
from cs_map.source2.material import Material
from test_blend import P, above_offset, band, mix, paint, sat, scale_diff
from test_vertex_paint import base_color

FX = {sock.format(i=n): default for n in (2, 3) for sock, _p, default in blend.FX_PARAMS}
# a decoration as the train tank cars author it: wide border, bevel on
FX.update({"Border Spread2": 0.44, "Border Softness2": 0.16, "Border Offset2": -0.15,
           "Border Lower2": 1.0, "Border Upper2": 0.66,
           "Border Spread3": 0.5, "Border Softness3": 0.3, "Border Lower3": 0.5, "Border Upper3": 0.58,
           "Bevel Spread2": 0.2, "Bevel Softness2": 0.4, "Bevel Strength2": 0.5, "Bevel Curve2": 1.0,
           "Bevel Spread3": 0.1, "Bevel Softness3": 0.1, "Bevel Strength3": 0.3, "Bevel Curve3": 0.5})


def smoothstep(lo, hi, x):
    t = sat((x - lo) / max(hi - lo, 1e-6))
    return t * t * (3.0 - 2.0 * t)


def transition(bf, k):
    return sat(bf * k) * sat((1.0 - bf) * k)


def seam_band(diff, spread, soft, spread_param):
    return (1.0 - smoothstep(spread - soft, spread + soft, abs(diff))) * (1.0 - sat(soft / max(spread_param, 1e-6) * 0.01))


def old_states(x, y, w, h1, h2, h3, p=P):
    """OldBlend_t of layer 2 and 3 (GetOldBlend, GetOldBlend3)."""
    bf2, bf3 = paint(x), paint(y)
    soft2 = max(min(w + p["Softness2"], 1.0), 1e-4)
    sb = p["Scale1"] + soft2
    sd = scale_diff(p["Scale2"], soft2)
    below = (h1 - p["Zero1"]) * sb
    off2 = above_offset(p["Zero1"], sb, p["Zero2"], p["Scale2"] + soft2, soft2, bf2)
    above = (h2 - p["Zero2"]) * sd + off2
    top = max(below, above)
    wb, wa = max(below - top + soft2, 0.0), max(above - top + soft2, 0.0)
    mask2 = mix(0.5, h2, p["Mask2"])
    w2 = sat(wa / (wb + 1e-4 + wa) * mask2 * 2.0)
    st2 = dict(Weight=w2, Below=h1 - p["Zero1"], BelowScale=sb, BelowOffset=0.0, AboveDelta=h2 - p["Zero2"],
               AboveScale=sd, AboveOffset=off2, Softness=soft2, MaskWithHeight=mask2)
    soft3 = max(min(w + p["Softness3"], 1.0), 1e-4)
    sd3 = scale_diff(p["Scale3"], soft3)
    off3 = above_offset(p["Zero1"], sb, p["Zero3"], p["Scale3"] + soft3, soft3, bf3)
    above3 = (h3 - p["Zero3"]) * sd3 + off3
    height2 = (h2 - p["Zero2"]) * sd
    lower = mix(below, height2, w2) if w2 > 0.05 else below
    top3 = max(lower, above3)
    a = max(below - top3 + soft3, 0.0)
    b = max(height2 + off2 - top3 + soft3, 0.0)
    c = max(above3 - top3 + soft3, 0.0)
    mask3 = mix(0.5, h3, p["Mask3"])
    w3 = sat(c / (a + 1e-4 + b + c) * mask3 * 2.0)
    st3 = dict(Weight=w3, Below=mix(h1 - p["Zero1"], h2 - p["Zero2"], w2), BelowScale=mix(sb, sd, w2),
               BelowOffset=w2 * off2 if w2 > 0.05 else 0.0, AboveDelta=h3 - p["Zero3"], AboveScale=sd3,
               AboveOffset=off3, Softness=soft3, MaskWithHeight=mask3)
    return (st2, bf2), (st3, bf3)


def ref_old_fx(n, st, bf, fx=FX):
    """GetOldBorderAmount x layer amounts, BlendBevelNormalOld ramp height
    and amount -> (border lower, border upper, bevel height, bevel amount)."""
    soft, spread, offset = fx[f"Border Softness{n}"], fx[f"Border Spread{n}"], fx[f"Border Offset{n}"]
    pm = transition(bf, 10.0)
    below = st["Below"] * (st["BelowScale"] + soft) + st["BelowOffset"]
    above = st["AboveDelta"] * (st["AboveScale"] - soft) + st["AboveOffset"] - soft
    ag, bg = above + (spread + offset) * pm, below + (spread - offset) * pm
    shift = st["Softness"] + soft
    ao = [max(0.0, v - (max(below, ag) - shift)) for v in (below, ag)]
    bo = [max(0.0, v - (max(bg, above) - shift)) for v in (bg, above)]
    biased = bo[0] + 0.001
    amount = ao[1] / (ao[0] + 0.001 + ao[1]) * biased / (biased + bo[1])
    mwh = st["MaskWithHeight"]
    lo = amount * sat(fx[f"Border Lower{n}"] * mwh * 2.0)
    up = amount * sat(fx[f"Border Upper{n}"] * mwh * 2.0)
    soft, strength = fx[f"Bevel Softness{n}"], fx[f"Bevel Strength{n}"]
    below = st["Below"] * (st["BelowScale"] + soft) + st["BelowOffset"]
    above = st["AboveDelta"] * (st["AboveScale"] - soft) + st["AboveOffset"] + fx[f"Bevel Spread{n}"]
    shift = st["Softness"] + soft
    ov = [max(0.0, v - (max(below, above) - shift)) for v in (below, above)]
    share = ov[1] / (ov[0] + 0.001 + ov[1])
    curve = max(0.2, fx[f"Bevel Curve{n}"] * 2.0)
    rise = smoothstep(0.0, 0.5, share) ** curve
    fall = (1.0 - smoothstep(0.5, 1.0, share)) ** curve
    height = (rise + 1.0 - fall) * strength
    wt = st["Weight"]
    bevel = rise * fall * smoothstep(0.0, soft, bf) * transition(bf, 10.0) \
        * mix(1.0, fx[f"Bevel Lower{n}"], wt) * mix(fx[f"Bevel Upper{n}"], 1.0, wt)
    return lo, up, height, bevel if strength != 0.0 else 0.0


def ref_old(case):
    (st2, bf2), (st3, bf3) = old_states(*case)
    return ref_old_fx(2, st2, bf2), ref_old_fx(3, st3, bf3)


def new_seams(x, y, w, h1, h2, h3, p=P):
    """(difference, bf, height scale, softness, weight, raw height, mask) of
    layer 2 and 3 (BlendLayer carries, GetSeamFrame inputs)."""
    bf2, bf3 = paint(x), paint(y)
    soft2 = max(min(w + p["Softness2"], 1.0), 1e-4)
    soft3 = max(min(w + p["Softness3"], 1.0), 1e-4)
    under1 = (h1 - p["Zero1"]) * p["Scale1"]
    w2 = carry2 = raw2 = d2 = 0.0
    under2 = under1
    if bf2 > 0.0:
        s2 = 2.0 * bf2 - 1.0
        hps2 = (h2 - p["Zero2"]) * p["Scale2"] + s2
        d2 = hps2 - mix(0.0, under1, p["Influence2"])
        w2 = band(d2, bf2, h2, soft2, p["Mask2"])
        raw2 = s2
        if w2 > 0.05:
            carry2 = s2 * w2
            under2 = mix(under1, max(under1, hps2), w2)
    w3 = d3 = 0.0
    if bf3 > 0.0:
        s3 = 2.0 * bf3 - 1.0
        hps3 = (h3 - p["Zero3"]) * p["Scale3"] + s3 + max(raw2, 0.0)
        d3 = hps3 - mix(carry2, under2, p["Influence3"])
        w3 = band(d3, bf3, h3, soft3, p["Mask3"])
    hs2 = max(abs(p["Scale1"]), abs(p["Scale2"]))
    hs3 = max(abs(mix(p["Scale1"], p["Scale2"], w2)), abs(p["Scale3"]))
    return ((d2, bf2, hs2, soft2, w2, h2, p["Mask2"]), (d3, bf3, hs3, soft3, w3, h3, p["Mask3"]))


def ref_new_fx(n, seam, fx=FX):
    """ApplyBlendBorder amount (both sides), BlendBevelNormal ramp height
    and amount."""
    diff, bf, hs, softness, weight, raw, mask = seam
    pm = transition(bf, 5.0)
    hs = 0.5 + 0.5 * hs
    mwh = mix(0.5, raw, mask)
    p_spread = fx[f"Border Spread{n}"]
    spread = p_spread * hs * pm
    soft = softness + fx[f"Border Softness{n}"]
    border = 0.0
    if p_spread > 0.0:
        border = seam_band(diff + fx[f"Border Offset{n}"], spread, soft, p_spread) \
            * sat(pm * mix(4.0, 1.0, sat(soft * 0.5))) \
            * mix(sat(fx[f"Border Lower{n}"] * mwh * 2.0), sat(fx[f"Border Upper{n}"] * mwh * 2.0), weight)
    p_spread = fx[f"Bevel Spread{n}"]
    spread = p_spread * hs * pm
    soft = (softness + fx[f"Bevel Softness{n}"]) * pm
    d = diff + fx[f"Bevel Offset{n}"]
    ramp = sat(d / max(spread + soft, 1e-5) * 0.5 + 0.5)
    c = fx[f"Bevel Curve{n}"]
    curve = 1.0 + c * c * 10.0
    height = ramp ** curve if c > 0.0 else 1.0 - (1.0 - ramp) ** curve
    bevel = 0.0
    if pm > 0.0 and p_spread != 0.0:
        bevel = seam_band(d, spread, soft, p_spread) * mix(fx[f"Bevel Lower{n}"], fx[f"Bevel Upper{n}"], weight) \
            * fx[f"Bevel Strength{n}"]
    return border, border, height, bevel


def ref_new(case):
    s2, s3 = new_seams(*case)
    return ref_new_fx(2, s2), ref_new_fx(3, s3)


CASES = [  # paint x, paint y, softness w, heights 1-3: across the seams
    (0.0, 0.0, 0.0, 0.5, 0.5, 0.5),
    (1.0, 0.0, 0.0, 0.5, 0.5, 0.5),
    (0.5, 0.0, 0.0, 0.3, 0.7, 0.5),
    (0.5, 0.0, 0.0, 0.7, 0.3, 0.5),
    (0.45, 0.0, 0.1, 0.5, 0.5, 0.5),
    (0.6, 0.0, 0.2, 0.5, 0.45, 0.5),
    (0.76, 0.0, 0.03, 0.4, 0.6, 0.5),
    (0.8, 0.5, 0.0, 0.5, 0.5, 0.6),
    (0.3, 0.55, 0.1, 0.6, 0.4, 0.45),
    (0.0, 0.4, 0.05, 0.5, 0.5, 0.5),
]
OUTPUTS = ("Border Lower{i}", "Border Upper{i}", "Bevel Height{i}", "Bevel Amount{i}")


class TestReference(unittest.TestCase):
    def test_no_seam_without_paint(self):
        for ref in (ref_old, ref_new):
            for lo, up, _h, bevel in ref((0.0, 0.0, 0.0, 0.5, 0.5, 0.5)):
                self.assertAlmostEqual(lo, 0.0, places=3)
                self.assertAlmostEqual(up, 0.0, places=3)
                self.assertAlmostEqual(bevel, 0.0, places=3)

    def test_border_across_the_seam(self):
        for ref in (ref_old, ref_new):
            self.assertGreater(ref((0.45, 0.0, 0.1, 0.5, 0.5, 0.5))[0][0], 0.1)


class TestFxGroups(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scene = bpy.context.scene
        cls.engine = scene.render.engine
        scene.render.engine = "CYCLES"
        scene.cycles.samples = 1
        scene.cycles.device = "CPU"
        me = bpy.data.meshes.new("fx plane")
        me.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
        me.uv_layers.new(name="UVMap")
        cls.attr = me.color_attributes.new("BlendParams", "FLOAT_COLOR", "POINT")
        cls.obj = bpy.data.objects.new("fx plane", me)
        bpy.context.scene.collection.objects.link(cls.obj)
        cls.img = bpy.data.images.new("fx bake", 4, 4, float_buffer=True)
        cls.mat = bpy.data.materials.new("fx test")
        me.materials.append(cls.mat)

    @classmethod
    def tearDownClass(cls):
        me = cls.obj.data
        bpy.data.objects.remove(cls.obj)
        bpy.data.meshes.remove(me)
        bpy.data.materials.remove(cls.mat)
        bpy.data.images.remove(cls.img)
        bpy.context.scene.render.engine = cls.engine

    def bake(self, tree, case, sockets):
        """Mean of up to three group outputs over the plane."""
        x, y, w, h1, h2, h3 = case
        for d in self.attr.data:
            d.color = (x, y, 0.0, w)
        nodes, links = self.mat.node_tree.nodes, self.mat.node_tree.links
        nodes.clear()
        out = nodes.new("ShaderNodeOutputMaterial")
        emit = nodes.new("ShaderNodeEmission")
        grp = nodes.new("ShaderNodeGroup")
        grp.node_tree = tree
        for k, v in FX.items():
            grp.inputs[k].default_value = v
        vc = nodes.new("ShaderNodeVertexColor")
        vc.layer_name = "BlendParams"
        sep = nodes.new("ShaderNodeSeparateColor")
        links.new(vc.outputs["Color"], sep.inputs[0])
        links.new(sep.outputs[0], grp.inputs["Paint2"])
        links.new(sep.outputs[1], grp.inputs["Paint3"])
        links.new(vc.outputs["Alpha"], grp.inputs["Paint Softness"])
        for k, h in zip(("Height1", "Height2", "Height3"), (h1, h2, h3)):
            grp.inputs[k].default_value = h
        comb = nodes.new("ShaderNodeCombineColor")
        for k, sock in enumerate(sockets):
            links.new(grp.outputs[sock], comb.inputs[k])
        links.new(comb.outputs[0], emit.inputs["Color"])
        links.new(emit.outputs[0], out.inputs["Surface"])
        tex = nodes.new("ShaderNodeTexImage")
        tex.image = self.img
        nodes.active = tex
        bpy.context.view_layer.objects.active = self.obj
        for o in bpy.context.view_layer.objects:
            o.select_set(o == self.obj)
        bpy.ops.object.bake(type="EMIT", margin=0)
        px = np.array(self.img.pixels[:], np.float32).reshape(-1, 4)
        return px[:, :len(sockets)].mean(axis=0)

    def check(self, tree, ref):
        for case in CASES:
            want = ref(case)
            for n, values in zip((2, 3), want):
                names = [o.format(i=n) for o in OUTPUTS]
                got = list(self.bake(tree, case, names[:3])) + list(self.bake(tree, case, names[3:]))
                for name, a, b in zip(names, got, values):
                    self.assertAlmostEqual(a, b, delta=0.01, msg=f"{case} {name}")

    def test_old(self):
        self.check(blend.old_group(fx=True), ref_old)

    def test_new(self):
        self.check(blend.new_group(fx=True), ref_new)


LAYER2_HALF = (0.45, 0.0, 0.0, 0.1)       # BlendParams: across the seam of layer 2
UNPAINTED = (0.0, 0.0, 0.0, 0.0)
RED = (1.0, 0.0, 0.0, 1.0)
GREY = (0.25, 0.25, 0.25, 1.0)
TINT = (0.5, 0.75, 1.0)                    # sRGB, as stored


def to_linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def fx_material(mode=0, new=False, ints=None, floats=None, effects=True):
    f = {"g_flBorderSpread2": 0.44, "g_flBorderSoftness2": 0.16, "g_flBorderOffset2": -0.15}
    f.update(floats or {})
    i = {"F_BLEND_EFFECTS_2": int(effects), "F_BORDER_BLEND_MODE_2": mode, "F_USE_NEW_BLENDING": int(new)}
    i.update(ints or {})
    return Material("b.vmat", "csgo_environment_blend", {"g_tColor1": "red.vtex", "g_tColor2": "grey.vtex"}, f,
                    {"g_vBorderTint2": [*TINT, 0.0], "g_vBorderLayerAmount2": [1.0, 0.5, 0.0, 0.0]}, i)


def albedo(m, paint_=LAYER2_HALF):
    return np.array(base_color(m, UNPAINTED, paint_, {"red.vtex": RED, "grey.vtex": GREY}))


def expected(mode, new=False):
    """Albedo across the seam: both sides bordered, then mixed by the weight
    (no height textures: all heights 0.5)."""
    case = (*LAYER2_HALF[:2], LAYER2_HALF[3], 0.5, 0.5, 0.5)
    p = dict(P)
    fx = dict(FX)
    fx.update({"Border Spread2": 0.44, "Border Softness2": 0.16, "Border Offset2": -0.15,
               "Border Lower2": 1.0, "Border Upper2": 0.5})
    if new:
        seam = new_seams(*case, p)[0]
        lo, up, _h, _b = ref_new_fx(2, seam, fx)
        w = seam[4]
    else:
        st, bf = old_states(*case, p)[0]
        lo, up, _h, _b = ref_old_fx(2, st, bf, fx)
        w = st["Weight"]
    w = w if w > 0.05 else 0.0
    tint = np.array([to_linear(c) for c in TINT])
    lower, upper = np.array(RED[:3]), np.array([to_linear(GREY[0])] * 3)

    def border(c, a):
        if mode == 1:
            return c + (tint - c) * a
        if mode == 3:
            norm = np.maximum(tint, 0.001)
            norm = norm / np.linalg.norm(norm)
            luma = np.dot(c, (0.2126, 0.7152, 0.0722))
            k = min(1.0 / np.dot(norm, (0.2126, 0.7152, 0.0722)), 3.0 * tint.max())
            return c + (np.clip(norm * luma * k, 0.0, 1.0) - c) * a
        t = tint * (2.0 if mode == 2 else 1.0)
        return c * (1.0 + (t - 1.0) * a)

    return border(lower, lo) + (border(upper, up) - border(lower, lo)) * w, lo


class TestBorderMaterial(unittest.TestCase):
    def test_reference_has_a_border(self):
        _c, amount = expected(0)
        self.assertGreater(amount, 0.2)

    def test_modes(self):
        for new in (False, True):
            for mode in range(4):
                want, _a = expected(mode, new)
                np.testing.assert_allclose(albedo(fx_material(mode, new)), want, atol=0.02,
                                           err_msg=f"mode {mode} new {new}")

    def test_off_without_flag(self):
        plain = albedo(fx_material(effects=False))
        bordered = albedo(fx_material())
        self.assertGreater(np.abs(plain - bordered).max(), 0.05)
        np.testing.assert_allclose(plain, albedo(Material(
            "b.vmat", "csgo_environment_blend", {"g_tColor1": "red.vtex", "g_tColor2": "grey.vtex"}, {}, {}, {})),
            atol=1e-3)

    def test_no_border_away_from_the_seam(self):
        np.testing.assert_allclose(albedo(fx_material(), UNPAINTED), RED[:3], atol=0.01)


class TestBevelMaterial(unittest.TestCase):
    def bevel_nodes(self, strength):
        mat = bpy.data.materials.new("bevel test")
        from cs_map.importer import materials
        m = fx_material(floats={"g_flBevelStrength2": strength})
        b = materials.Builder(None, "x", mat, m, 64, {}, scale=1.0)
        b.image = lambda path, non_color: None
        try:
            b.build()
            return [n for n in mat.node_tree.nodes if n.label == "Bevel 2"], \
                [n for n in mat.node_tree.nodes if n.type == "BUMP"]
        finally:
            bpy.data.materials.remove(mat)

    def test_bevel_with_strength(self):
        bevel, bump = self.bevel_nodes(0.5)
        self.assertEqual(len(bevel), 1)
        self.assertEqual(len(bump), 1)

    def test_no_bevel_without_strength(self):
        bevel, bump = self.bevel_nodes(0.0)
        self.assertFalse(bevel or bump)


if __name__ == "__main__":
    unittest.main()
