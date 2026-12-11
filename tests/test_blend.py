# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Layer weights of csgo_environment_blend (old and new height blend),
baked with Cycles against a Python port of the game's formulas."""

import unittest

import bpy

from cs_map import utils
from cs_map.importer import blend, materials


def sat(x):
    return min(max(x, 0.0), 1.0)


def mix(a, b, t):
    return a + (b - a) * t


P = {sock: default for sock, _param, default in blend.PARAMS}


def paint(x):
    return sat(x * 1.1 - 0.05)


def above_offset(bz, bs, az, as_, soft, bf):
    lo = (-bz * bs - (1.0 - az) * as_) - soft
    hi = (1.0 - bz) * bs + az * as_
    return mix(lo, hi, bf)


def scale_diff(s, soft):
    d = s - soft
    return d if d != 0.0 else 1e-4


def ref_old(x, y, w, h1, h2, h3, p=P):
    bf2, bf3 = paint(x), paint(y)
    soft2 = max(min(w + p["Softness2"], 1.0), 1e-4)
    sb = p["Scale1"] + soft2
    sa = p["Scale2"] + soft2
    sd = scale_diff(p["Scale2"], soft2)
    below = (h1 - p["Zero1"]) * sb
    off2 = above_offset(p["Zero1"], sb, p["Zero2"], sa, soft2, bf2)
    above = (h2 - p["Zero2"]) * sd + off2
    top = max(below, above)
    wb, wa = max(below - top + soft2, 0.0), max(above - top + soft2, 0.0)
    w2 = sat(wa / (wb + 1e-4 + wa) * mix(0.5, h2, p["Mask2"]) * 2.0)
    soft3 = max(min(w + p["Softness3"], 1.0), 1e-4)
    off3 = above_offset(p["Zero1"], sb, p["Zero3"], p["Scale3"] + soft3, soft3, bf3)
    above3 = (h3 - p["Zero3"]) * scale_diff(p["Scale3"], soft3) + off3
    height2 = (h2 - p["Zero2"]) * sd
    lower = mix(below, height2, w2) if w2 > 0.05 else below
    top3 = max(lower, above3)
    a = max(below - top3 + soft3, 0.0)
    b = max(height2 + off2 - top3 + soft3, 0.0)
    c = max(above3 - top3 + soft3, 0.0)
    w3 = sat(c / (a + 1e-4 + b + c) * mix(0.5, h3, p["Mask3"]) * 2.0)
    return (w2 if w2 > 0.05 else 0.0), (w3 if w3 > 0.05 else 0.0)


def band(diff, bf, raw, soft, mask):
    soft = max(soft, 1e-4)
    q = soft * 0.25
    den = 0.02 + q
    c = sat(0.5 + diff / (2.0 * soft))
    c = mix(c, 1.0, sat((sat(bf + diff * 0.1 + 0.2) - (0.98 - q)) / den))
    c = mix(c, 0.0, sat((den - sat(bf + diff * 0.05 - 0.05)) / den))
    return sat(c * mix(0.5, raw, mask) * 2.0)


def ref_new(x, y, w, h1, h2, h3, p=P):
    bf2, bf3 = paint(x), paint(y)
    soft2 = max(min(w + p["Softness2"], 1.0), 1e-4)
    soft3 = max(min(w + p["Softness3"], 1.0), 1e-4)
    under1 = (h1 - p["Zero1"]) * p["Scale1"]
    w2 = carry2 = raw2 = 0.0
    under2 = under1
    if bf2 > 0.0:
        s2 = 2.0 * bf2 - 1.0
        hps2 = (h2 - p["Zero2"]) * p["Scale2"] + s2
        w2 = band(hps2 - mix(0.0, under1, p["Influence2"]), bf2, h2, soft2, p["Mask2"])
        raw2 = s2
        if w2 > 0.05:
            carry2 = s2 * w2
            under2 = mix(under1, max(under1, hps2), w2)
    w3 = 0.0
    if bf3 > 0.0:
        s3 = 2.0 * bf3 - 1.0
        hps3 = (h3 - p["Zero3"]) * p["Scale3"] + s3 + max(raw2, 0.0)
        w3 = band(hps3 - mix(carry2, under2, p["Influence3"]), bf3, h3, soft3, p["Mask3"])
    return (w2 if w2 > 0.05 else 0.0), (w3 if w3 > 0.05 else 0.0)


CASES = [  # paint x, paint y, softness w, heights 1-3
    (0.0, 0.0, 0.0, 0.5, 0.5, 0.5),
    (1.0, 0.0, 0.0, 0.5, 0.5, 0.5),
    (0.5, 0.0, 0.0, 0.3, 0.7, 0.5),
    (0.5, 0.0, 0.0, 0.7, 0.3, 0.5),
    (0.6, 0.0, 0.2, 0.5, 0.45, 0.5),
    (0.76, 0.0, 0.03, 0.4, 0.6, 0.5),
    (0.8, 0.5, 0.0, 0.5, 0.5, 0.6),
    (0.3, 1.0, 0.1, 0.6, 0.4, 0.2),
]


class TestReference(unittest.TestCase):
    def test_paint_extremes(self):
        for ref in (ref_old, ref_new):
            self.assertEqual(ref(0.0, 0.0, 0.0, 0.5, 0.5, 0.5), (0.0, 0.0))
            self.assertGreater(ref(1.0, 0.0, 0.0, 0.5, 0.5, 0.5)[0], 0.95)

    def test_height_decides_in_between(self):
        for ref in (ref_old, ref_new):
            hi = ref(0.5, 0.0, 0.0, 0.3, 0.8, 0.5)[0]
            lo = ref(0.5, 0.0, 0.0, 0.8, 0.3, 0.5)[0]
            self.assertGreater(hi, lo)


class TestBlendGroups(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scene = bpy.context.scene
        cls.engine = scene.render.engine
        scene.render.engine = "CYCLES"
        scene.cycles.samples = 1
        scene.cycles.device = "CPU"
        me = bpy.data.meshes.new("blend plane")
        me.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
        me.uv_layers.new(name="UVMap")
        cls.attr = me.color_attributes.new("BlendParams", "FLOAT_COLOR", "POINT")
        cls.obj = bpy.data.objects.new("blend plane", me)
        bpy.context.scene.collection.objects.link(cls.obj)
        cls.img = bpy.data.images.new("blend bake", 4, 4, float_buffer=True)
        cls.mat = bpy.data.materials.new("blend test")
        me.materials.append(cls.mat)

    @classmethod
    def tearDownClass(cls):
        me = cls.obj.data
        bpy.data.objects.remove(cls.obj)
        bpy.data.meshes.remove(me)
        bpy.data.materials.remove(cls.mat)
        bpy.data.images.remove(cls.img)
        bpy.context.scene.render.engine = cls.engine

    def bake(self, tree, case):
        x, y, w, h1, h2, h3 = case
        for d in self.attr.data:
            d.color = (x, y, 0.0, w)
        nodes, links = self.mat.node_tree.nodes, self.mat.node_tree.links
        nodes.clear()
        out = nodes.new("ShaderNodeOutputMaterial")
        emit = nodes.new("ShaderNodeEmission")
        grp = nodes.new("ShaderNodeGroup")
        grp.node_tree = tree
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
        links.new(grp.outputs["Weight2"], comb.inputs[0])
        links.new(grp.outputs["Weight3"], comb.inputs[1])
        links.new(comb.outputs[0], emit.inputs["Color"])
        links.new(emit.outputs[0], out.inputs["Surface"])
        tex = nodes.new("ShaderNodeTexImage")
        tex.image = self.img
        nodes.active = tex
        bpy.context.view_layer.objects.active = self.obj
        for o in bpy.context.view_layer.objects:
            o.select_set(o == self.obj)
        bpy.ops.object.bake(type="EMIT", margin=0)
        px = list(self.img.pixels)
        n = len(px) // 4
        return sum(px[0::4]) / n, sum(px[1::4]) / n

    def check(self, tree, ref):
        for case in CASES:
            got = self.bake(tree, case)
            want = ref(*case)
            for a, b in zip(got, want):
                self.assertAlmostEqual(a, b, delta=0.01, msg=str(case))

    def test_old(self):
        self.check(blend.old_group(), ref_old)

    def test_new(self):
        self.check(blend.new_group(), ref_new)


class TestBlendMaterial(unittest.TestCase):
    def test_train_enclosure_uses_game_blend(self):
        g = utils.open_game()
        if g is None or "de_train" not in g.maps():
            self.skipTest("de_train not installed")
        path = ("materials/models/props/de_train/hr_train_s2/train_electronics/"
                "blend_train_electronic_equipment_enclosure_01_rusted-paintedgrey_wet.vmat")
        mat = bpy.data.materials.new("blend mat")
        try:
            materials.build(g, "de_train", mat, path, max_size=64)
            groups = [n for n in mat.node_tree.nodes if n.type == "GROUP"
                      and n.node_tree.name in (blend.GROUP_OLD, blend.GROUP_OLD + blend.FX_SUFFIX)]
            self.assertEqual(len(groups), 1)
            self.assertTrue(groups[0].outputs["Weight2"].links)
        finally:
            bpy.data.materials.remove(mat)


if __name__ == "__main__":
    unittest.main()
