# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Wetness node group (F_WETNESS): values baked with Cycles against a
Python reference of the game's formulas, and materials of de_train."""

import math
import unittest

import bpy

from cs_map import utils
from cs_map.importer import materials, wetness


def _sat(x):
    return min(max(x, 0.0), 1.0)


def _smoothstep(e0, e1, x):
    t = _sat((x - e0) / (e1 - e0))
    return t * t * (3.0 - 2.0 * t)


def reference(color, rough, height, paint, softness=0.0, up=1.0, drying=0.0, vertical=False,
              puddle_rough=0.02, puddle_soft=0.08, spread=0.2, edge_strength=0.5,
              puddle_strength=1.0, wet_strength=1.0, sed_opacity=0.25, sed_height=0.9,
              sed_color=(0.34, 0.27, 0.21), darkening=1.0):
    """ApplyWetnessOld without ripples, rain and wave texture (alpha 0.5)."""
    upf = max(up, 0.0) ** 32
    coverage = min(_sat(paint), 1.0 - _sat(drying - 0.5) * 2.0)
    water = coverage + 4.0 * _sat(coverage - 0.75) ** 2
    edge_level = water - spread
    fade = _sat(water * 20.0)
    level = max(0.0, edge_level) if vertical else max(0.0, water * upf - spread)
    soft = max(puddle_soft, 0.001)
    puddle = _smoothstep(level + soft, level - (softness + 2 * soft), height) * fade
    edge = _smoothstep(coverage, edge_level - 0.2 * water, height) * edge_strength * fade
    wet_edge = max(edge, puddle) * puddle_strength
    depth = (coverage - 1.0) - height
    sediment = _sat(depth + sed_height * 2 - 1) * sed_opacity * puddle
    sheen = _sat(water * 2.0 - 0.5 * height)
    wet = _sat(sheen * wet_strength * fade + puddle)
    wet_amount = max(wet * (1.0 - _sat(drying * 2.0)), wet_edge)
    out = []
    for c, s in zip(color, sed_color):
        f = _sat(c ** 0.25 * wet_amount * rough * 8.0) * darkening
        d = c + (c ** 1.3 * 0.8 - c) * f
        d = d + (d * 0.5 - d) * _sat(puddle * 1.5)
        d *= 1.0 + ((1.0 - depth) - 1.0) * sediment
        k = _sat(wet_edge * sediment)
        out.append(d + (s - d) * k)
    r = _sat(rough + (puddle_rough - rough) * wet_amount)
    return out, r, puddle


class TestWetnessGroup(unittest.TestCase):
    """Bakes the group's outputs as emission on a small plane."""

    @classmethod
    def setUpClass(cls):
        scene = bpy.context.scene
        cls.engine = scene.render.engine
        scene.render.engine = "CYCLES"
        scene.cycles.samples = 1
        scene.cycles.device = "CPU"

    @classmethod
    def tearDownClass(cls):
        scene = bpy.context.scene
        scene.render.engine = cls.engine
        if wetness.DRYING_PROP in scene:
            del scene[wetness.DRYING_PROP]

    def setUp(self):
        me = bpy.data.meshes.new("wet plane")
        me.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
        me.uv_layers.new(name="UVMap")
        self.attr = me.color_attributes.new("BlendParams", "FLOAT_COLOR", "POINT")
        self.obj = bpy.data.objects.new("wet plane", me)
        bpy.context.scene.collection.objects.link(self.obj)
        self.img = bpy.data.images.new("wet bake", 4, 4, float_buffer=True)
        self.mat = bpy.data.materials.new("wet test")
        me.materials.append(self.mat)

    def tearDown(self):
        me = self.obj.data
        bpy.data.objects.remove(self.obj)
        bpy.data.meshes.remove(me)
        bpy.data.materials.remove(self.mat)
        bpy.data.images.remove(self.img)
        scene = bpy.context.scene
        for key in (wetness.DRYING_PROP, wetness.RAIN_PROP):
            if key in scene:
                del scene[key]

    def bake(self, output, color=(0.5, 0.4, 0.3), rough=0.8, height=0.5, paint=1.0, softness=0.0,
             vertical=False, rotate=0.0):
        for d in self.attr.data:
            d.color = (0.0, 0.0, paint, softness)
        self.obj.rotation_euler = (rotate, 0.0, 0.0)
        self.mat.use_nodes = True
        nodes, links = self.mat.node_tree.nodes, self.mat.node_tree.links
        nodes.clear()
        out = nodes.new("ShaderNodeOutputMaterial")
        emit = nodes.new("ShaderNodeEmission")
        grp = nodes.new("ShaderNodeGroup")
        grp.node_tree = wetness.wetness_group()
        vc = nodes.new("ShaderNodeVertexColor")
        vc.layer_name = "BlendParams"
        sep = nodes.new("ShaderNodeSeparateColor")
        links.new(vc.outputs["Color"], sep.inputs[0])
        links.new(sep.outputs[2], grp.inputs["Wet Paint"])
        links.new(vc.outputs["Alpha"], grp.inputs["Paint Softness"])
        grp.inputs["Color"].default_value = (*color, 1.0)
        grp.inputs["Roughness"].default_value = rough
        grp.inputs["Height"].default_value = height
        grp.inputs["Vertical Puddles"].default_value = 1.0 if vertical else 0.0
        geo = nodes.new("ShaderNodeNewGeometry")
        links.new(geo.outputs["Normal"], grp.inputs["Normal"])
        links.new(grp.outputs[output], emit.inputs["Color"])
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
        return [sum(px[i::4]) / n for i in range(3)]

    def check(self, **kw):
        color = kw.get("color", (0.5, 0.4, 0.3))
        rough = kw.get("rough", 0.8)
        up = math.cos(kw.get("rotate", 0.0))
        drying = bpy.context.scene.get(wetness.DRYING_PROP, 0.0)
        ref_col, ref_rough, ref_puddle = reference(
            color, rough, kw.get("height", 0.5), kw.get("paint", 1.0), kw.get("softness", 0.0),
            up=up, drying=drying, vertical=kw.get("vertical", False))
        got = self.bake("Color", **kw)
        for a, b in zip(got, ref_col):
            self.assertAlmostEqual(a, b, delta=0.01)
        self.assertAlmostEqual(self.bake("Roughness", **kw)[0], ref_rough, delta=0.01)
        self.assertAlmostEqual(self.bake("Puddle", **kw)[0], ref_puddle, delta=0.01)
        return ref_col, ref_rough, ref_puddle

    def test_dry_paint_unchanged(self):
        col, rough, puddle = self.check(paint=0.0)
        self.assertEqual(puddle, 0.0)
        self.assertAlmostEqual(rough, 0.8)
        self.assertAlmostEqual(col[0], 0.5)

    def test_puddle_in_low_spot(self):
        col, rough, puddle = self.check(paint=1.0, height=0.2)
        self.assertGreater(puddle, 0.99)
        self.assertLess(rough, 0.05)
        self.assertLess(col[0], 0.3)

    def test_partial_wetness(self):
        _col, rough, puddle = self.check(paint=0.35, height=0.6, softness=0.2)
        self.assertLess(puddle, 0.5)
        self.assertLess(rough, 0.8)

    def test_no_puddles_on_walls(self):
        _col, rough, puddle = self.check(paint=1.0, height=0.2, rotate=math.radians(90))
        self.assertLess(puddle, 0.01)
        self.assertLess(rough, 0.1)     # walls still get the wet sheen

    def test_puddles_on_walls_allowed(self):
        _col, _rough, puddle = self.check(paint=1.0, height=0.2, rotate=math.radians(90), vertical=True)
        self.assertGreater(puddle, 0.9)

    def test_drying(self):
        bpy.context.scene[wetness.DRYING_PROP] = 1.0
        col, rough, puddle = self.check(paint=1.0, height=0.2)
        self.assertEqual(puddle, 0.0)
        self.assertAlmostEqual(rough, 0.8)

    def test_rain_on_open_sky(self):
        # no paint, but under the open sky in the rain: wet like paint at the rain's amount
        bpy.context.scene[wetness.RAIN_PROP] = 0.6
        sky = self.obj.data.attributes.new(wetness.OPEN_SKY, "FLOAT", "POINT")
        sky.data.foreach_set("value", [1.0] * 4)
        ref_col, ref_rough, _p = reference((0.5, 0.4, 0.3), 0.8, 0.2, 0.6)
        for a, b in zip(self.bake("Color", paint=0.0, height=0.2), ref_col):
            self.assertAlmostEqual(a, b, delta=0.01)
        self.assertAlmostEqual(self.bake("Roughness", paint=0.0, height=0.2)[0], ref_rough, delta=0.01)
        self.assertLess(ref_rough, 0.7)
        # covered: dry
        sky.data.foreach_set("value", [0.0] * 4)
        self.assertAlmostEqual(self.bake("Roughness", paint=0.0, height=0.2)[0], 0.8, delta=0.01)
        # shared mesh: the object property
        self.obj[wetness.OPEN_SKY] = 1.0
        self.assertAlmostEqual(self.bake("Roughness", paint=0.0, height=0.2)[0], ref_rough, delta=0.01)
        # no rain in the scene: dry
        del bpy.context.scene[wetness.RAIN_PROP]
        self.assertAlmostEqual(self.bake("Roughness", paint=0.0, height=0.2)[0], 0.8, delta=0.01)


class TestConfigure(unittest.TestCase):
    def test_params(self):
        from cs_map.source2.material import Material
        m = Material("x.vmat", "csgo_environment", {}, {"g_fPuddleRoughness": 0.1, "g_fWetEdgeSpread": 0.3},
                     {"g_vPuddleSedimentColor": [1.0, 0.5, 0.0, 0.0]},
                     {"F_WETNESS": 1, "g_bPuddlesOnVerticalSurfaces": 1})
        self.assertTrue(wetness.wants_wetness(m))
        mat = bpy.data.materials.new("cfg")
        mat.use_nodes = True
        grp = mat.node_tree.nodes.new("ShaderNodeGroup")
        grp.node_tree = wetness.wetness_group()
        wetness.configure(grp, m)
        self.assertAlmostEqual(grp.inputs["Puddle Roughness"].default_value, 0.1)
        self.assertAlmostEqual(grp.inputs["Wet Edge Spread"].default_value, 0.3)
        self.assertEqual(grp.inputs["Vertical Puddles"].default_value, 1.0)
        self.assertAlmostEqual(grp.inputs["Sediment Color"].default_value[1], wetness.srgb_to_linear(0.5), places=5)
        bpy.data.materials.remove(mat)
        dry = Material("y.vmat", "csgo_environment", {}, {}, {}, {})
        self.assertFalse(wetness.wants_wetness(dry))


class TestTrainMaterials(unittest.TestCase):
    def test_wet_material_gets_group(self):
        g = utils.open_game()
        if g is None or "de_train" not in g.maps():
            self.skipTest("de_train not installed")
        cases = {
            "materials/de_train/hr_train_s2/hrts2_blend_concretefloor04_concretefloor04cracked.vmat": True,
            "models/generic/shipping_container_01/shipping_container_01_tint_01.vmat": True,
        }
        for path, wet in cases.items():
            mat = bpy.data.materials.new("train wet")
            try:
                missing = materials.build(g, "de_train", mat, path, max_size=64)
                self.assertFalse(missing, path)
                groups = [n for n in mat.node_tree.nodes
                          if n.type == "GROUP" and n.node_tree.name == wetness.GROUP]
                self.assertEqual(len(groups), 1 if wet else 0, path)
                bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
                src = bsdf.inputs["Roughness"].links[0].from_node
                self.assertEqual(src, groups[0])
            finally:
                bpy.data.materials.remove(mat)


if __name__ == "__main__":
    unittest.main()
