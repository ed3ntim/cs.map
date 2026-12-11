# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Texture color adjust of csgo_environment(_blend): matrices against the
reference values of ValveResourceFormat, node graph against the matrix,
de_inferno's red floor tiles as regression."""

import unittest

import bpy
import numpy as np

from cs_map import utils
from cs_map.importer import colorcorrect as cc
from cs_map.importer import materials
from cs_map.source2.material import Material


class TestMatrices(unittest.TestCase):
    """Expected values from VRF Tests/Formats/VfxEvalTest.cs."""

    def test_tint_grey_is_identity(self):
        self.assertTrue(cc.is_identity(cc.tint2((0.5, 0.5, 0.5))))

    def test_tint_pure_red(self):
        np.testing.assert_allclose(cc.apply(cc.tint2((1, 0, 0)), (0.3, 0.7, 0.2)), (1, 0, 0), atol=1e-6)

    def test_tint_warm(self):
        want = [[0.1645362, 0.44809985, 0.004551423, 0.5782959],
                [0.039536193, 0.57309985, 0.004551423, 0.053295918],
                [0.039536167, 0.44809955, 0.12955141, -0.034203995],
                [0, 0, 0, 1]]
        np.testing.assert_allclose(cc.tint2((0.8, 0.2, 0.1), 0.5), want, atol=1e-5)

    def test_tint_bluish(self):
        want = [[0.35118392, 0.20231664, 0.0020549623, 0.071405314],
                [0.017850554, 0.5356501, 0.002054963, 0.2714053],
                [0.01785054, 0.20231657, 0.3353883, 0.47140527],
                [0, 0, 0, 1]]
        np.testing.assert_allclose(cc.tint2((0.3, 0.6, 0.9)), want, atol=1e-5)

    def test_correct_identity(self):
        self.assertTrue(cc.is_identity(cc.correct2((1, 1, 1), (0.5, 0.5, 0.5))))

    def test_correct_adjusted(self):
        want = [[1.468918, 0.32775292, 0.003329038, -0.095573515],
                [0.028917892, 1.767753, 0.0033290382, -0.11957352],
                [0.028917892, 0.32775256, 1.4433291, -0.14357352],
                [0, 0, 0, 1]]
        np.testing.assert_allclose(cc.correct2((1.2, 0.8, 1.5), (0.3, 0.4, 0.5)), want, atol=1e-5)

    def test_brightness_halves(self):
        np.testing.assert_allclose(cc.apply(cc.correct2((1, 1, 0.5), (1, 1, 1)), (0.4, 0.6, 0.2)),
                                   (0.2, 0.3, 0.1), atol=1e-6)

    def test_layer_matrices(self):
        m = Material("x", "csgo_environment_blend", {}, {"g_fTextureColorBrightness2": 0.5},
                     {"g_vTextureColorTint2": [0.6, 0.18, 0.08, 0]}, {})
        adjust, tinted = cc.layer_matrices(m, 2)
        np.testing.assert_allclose(cc.apply(adjust, (0.4, 0.4, 0.4)), (0.2, 0.2, 0.2), atol=1e-6)
        r, g, b = cc.apply(tinted, (0.4, 0.4, 0.4))
        self.assertGreater(r, 2 * g)
        _a, neutral = cc.layer_matrices(m, 2, neutral=True)
        self.assertTrue(cc.is_identity(neutral))
        self.assertTrue(all(cc.is_identity(x) for x in cc.layer_matrices(m, 1)))

    def test_contrast_brightness(self):
        self.assertEqual(cc.contrast_brightness(0.3, 1.0, 1.0), 0.3)
        self.assertAlmostEqual(cc.contrast_brightness(0.6, 2.0, 1.0), 0.7)
        self.assertEqual(cc.contrast_brightness(0.9, 1.0, 1.256), 1.0)


class TestColorMatrixNode(unittest.TestCase):
    def test_bake_matches_matrix(self):
        mat_np = cc.tint2((0.6, 0.18, 0.08)) @ cc.correct2((1.3, 0.8, 0.97), (0.4, 0.38, 0.35))
        scene = bpy.context.scene
        engine = scene.render.engine
        scene.render.engine = "CYCLES"
        scene.cycles.samples = 1
        scene.cycles.device = "CPU"
        me = bpy.data.meshes.new("cc plane")
        me.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
        me.uv_layers.new(name="UVMap")
        obj = bpy.data.objects.new("cc plane", me)
        scene.collection.objects.link(obj)
        img = bpy.data.images.new("cc bake", 4, 4, float_buffer=True)
        mat = bpy.data.materials.new("cc test")
        me.materials.append(mat)
        try:
            b = materials.Builder(None, "x", mat, Material("x", "csgo_environment_blend", {}, {}, {}, {}), 64, {})
            nodes, links = mat.node_tree.nodes, mat.node_tree.links
            rgb = nodes.new("ShaderNodeRGB")
            rgb.outputs[0].default_value = (0.4, 0.35, 0.3, 1.0)
            out_col = b.color_matrix(rgb.outputs[0], mat_np)
            emit = nodes.new("ShaderNodeEmission")
            links.new(out_col, emit.inputs["Color"])
            out = [n for n in nodes if n.type == "OUTPUT_MATERIAL"][0]
            links.new(emit.outputs[0], out.inputs["Surface"])
            tex = nodes.new("ShaderNodeTexImage")
            tex.image = img
            nodes.active = tex
            bpy.context.view_layer.objects.active = obj
            for o in bpy.context.view_layer.objects:
                o.select_set(o == obj)
            bpy.ops.object.bake(type="EMIT", margin=0)
            px = np.array(img.pixels[:]).reshape(-1, 4)[:, :3].mean(0)
            want = np.clip(cc.apply(mat_np, (0.4, 0.35, 0.3)), 0, 1)
            np.testing.assert_allclose(px, want, atol=0.01)
        finally:
            bpy.data.objects.remove(obj)
            bpy.data.meshes.remove(me)
            bpy.data.materials.remove(mat)
            bpy.data.images.remove(img)
            scene.render.engine = engine


class TestRoughnessAdjust(unittest.TestCase):
    """VRF SampleHeightLayer: roughness = ContrastBrightness(normal.b, c, b)."""

    def _builder(self, mat, floats):
        return materials.Builder(None, "x", mat, Material("x", "csgo_environment_blend", {}, floats, {}, {}), 64, {})

    def test_identity_keeps_socket(self):
        mat = bpy.data.materials.new("ra id")
        try:
            b = self._builder(mat, {})
            v = mat.node_tree.nodes.new("ShaderNodeValue")
            self.assertEqual(b.rough_adjust(v.outputs[0], "2"), v.outputs[0])
            self.assertIsNone(b.rough_adjust(None, "1"))
        finally:
            bpy.data.materials.remove(mat)

    def test_bake_matches_formula(self):
        scene = bpy.context.scene
        engine = scene.render.engine
        scene.render.engine = "CYCLES"
        scene.cycles.samples = 1
        scene.cycles.device = "CPU"
        me = bpy.data.meshes.new("ra plane")
        me.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
        me.uv_layers.new(name="UVMap")
        obj = bpy.data.objects.new("ra plane", me)
        scene.collection.objects.link(obj)
        img = bpy.data.images.new("ra bake", 4, 4, float_buffer=True)
        mat = bpy.data.materials.new("ra test")
        me.materials.append(mat)
        try:
            b = self._builder(mat, {"g_fTextureRoughnessContrast2": 2.0, "g_fTextureRoughnessBrightness2": 0.8})
            nodes, links = mat.node_tree.nodes, mat.node_tree.links
            v = nodes.new("ShaderNodeValue")
            v.outputs[0].default_value = 0.6
            emit = nodes.new("ShaderNodeEmission")
            links.new(b.rough_adjust(v.outputs[0], "2"), emit.inputs["Color"])
            out = [n for n in nodes if n.type == "OUTPUT_MATERIAL"][0]
            links.new(emit.outputs[0], out.inputs["Surface"])
            tex = nodes.new("ShaderNodeTexImage")
            tex.image = img
            nodes.active = tex
            bpy.context.view_layer.objects.active = obj
            for o in bpy.context.view_layer.objects:
                o.select_set(o == obj)
            bpy.ops.object.bake(type="EMIT", margin=0)
            px = np.array(img.pixels[:]).reshape(-1, 4)[:, 0].mean()
            self.assertAlmostEqual(px, cc.contrast_brightness(0.6, 2.0, 0.8), places=2)
        finally:
            bpy.data.objects.remove(obj)
            bpy.data.meshes.remove(me)
            bpy.data.materials.remove(mat)
            bpy.data.images.remove(img)
            scene.render.engine = engine



class TestInfernoTiles(unittest.TestCase):
    def test_red_tiles(self):
        g = utils.open_game()
        if g is None or "de_inferno" not in g.maps():
            self.skipTest("de_inferno not installed")
        path = "materials/de_inferno/tile/inferno_tile_floor_04_blend.vmat"
        mat = bpy.data.materials.new("tile mat")
        try:
            materials.build(g, "de_inferno", mat, path, max_size=64)
            combines = [n for n in mat.node_tree.nodes if n.type == "COMBINE_COLOR"
                        and any(l.from_node.type == "MATH" for i in n.inputs for l in i.links)]
            self.assertGreaterEqual(len(combines), 2)    # both layers tinted
        finally:
            bpy.data.materials.remove(mat)


if __name__ == "__main__":
    unittest.main()
