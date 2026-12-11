# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Snow glint: which layers sparkle, the node group, sparkles in a render."""

import unittest

import bpy
import numpy as np

from cs_map.importer import glint, materials
from cs_map.source2.material import Material

SIZE = 96
SCALE = 0.0254


def build(ints=None, floats=None, shader="csgo_environment"):
    m = Material("s.vmat", shader, {}, floats or {}, {}, ints or {})
    mat = bpy.data.materials.new("glint test")
    materials.Builder(None, "x", mat, m, 64, {}, scale=SCALE).build()
    return mat


def has_glint(mat):
    return any(n.bl_idname == "ShaderNodeGroup" and n.node_tree and n.node_tree.name == glint.GLINT
               for n in mat.node_tree.nodes)


class TestStrength(unittest.TestCase):
    def test_layers(self):
        m = Material("s.vmat", "csgo_environment_blend", {}, {"g_flSnowGlintStrength2": 0.5}, {},
                     {"g_bSnowLayer2": 1})
        self.assertEqual(glint.layer_strengths(m), [0.0, 0.5, 0.0])
        self.assertTrue(glint.wants_glint(m))
        self.assertFalse(glint.wants_glint(Material("s.vmat", "x", {}, {"g_flSnowGlintStrength1": 1.0}, {}, {})))

    def test_group_shared(self):
        self.assertIs(glint.glint_group(), glint.glint_group())

    def test_only_snow_materials(self):
        snow, plain = build({"g_bSnowLayer1": 1}), build()
        try:
            self.assertTrue(has_glint(snow))
            self.assertFalse(has_glint(plain))
            self.assertFalse(has_glint(build({"g_bSnowLayer1": 1}, shader="csgo_complex")))
        finally:
            for mat in (snow, plain):
                bpy.data.materials.remove(mat)


class TestBlendStrength(unittest.TestCase):
    def test_snow_layer_two(self):
        # layer 2 is snow: the strength follows its share, a socket
        m = Material("s.vmat", "csgo_environment_blend", {"g_tColor2": "x"}, {}, {}, {"g_bSnowLayer2": 1})
        mat = bpy.data.materials.new("glint blend")
        try:
            b = materials.Builder(None, "x", mat, m, 64, {}, scale=SCALE)
            b.snow_glint = 0.0
            s = b.blend_glint(None, None)
            self.assertEqual(s, 0.0)            # no weight socket: layer 2 has no share
            w = b.node("ShaderNodeValue", 0).outputs[0]
            self.assertIsInstance(b.blend_glint(w, None), bpy.types.NodeSocket)
            same = Material("s.vmat", "csgo_environment_blend", {}, {}, {}, {"g_bSnowLayer1": 1, "g_bSnowLayer2": 1})
            b.m = same
            self.assertEqual(b.blend_glint(w, None), 1.0)
        finally:
            bpy.data.materials.remove(mat)


class TestSparkle(unittest.TestCase):
    """A snow plane seen from above in sunlight, Cycles."""

    def setUp(self):
        self.before = bpy.context.window.scene
        sc = self.scene = bpy.context.window.scene = bpy.data.scenes.new("glint")
        sc.render.engine = "CYCLES"
        sc.cycles.samples = 4
        sc.cycles.device = "CPU"
        sc.cycles.use_denoising = False
        sc.render.resolution_x = sc.render.resolution_y = SIZE
        sc.view_settings.view_transform = "Raw"
        sc.world = bpy.data.worlds.new("glint")
        sc.world.color = (0, 0, 0)
        cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
        cam.data.type, cam.data.ortho_scale = "ORTHO", 1.0
        cam.location = (0, 0, 3)
        sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
        sun.data.energy = 3.0
        sun.rotation_euler = (0.5, 0.2, 0)
        me = bpy.data.meshes.new("snow")
        me.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
        self.plane = bpy.data.objects.new("snow", me)
        for o in (cam, sun, self.plane):
            sc.collection.objects.link(o)
        sc.camera = cam

    def tearDown(self):
        bpy.context.window.scene = self.before
        for o in list(self.scene.objects):
            bpy.data.objects.remove(o)
        bpy.data.scenes.remove(self.scene)

    def render(self, mat, frame=1):
        self.plane.data.materials.clear()
        self.plane.data.materials.append(mat)
        self.scene.frame_set(frame)
        self.scene.render.filepath = bpy.app.tempdir + "glint.exr"
        self.scene.render.image_settings.file_format = "OPEN_EXR"
        bpy.ops.render.render(write_still=True)
        img = bpy.data.images.load(self.scene.render.filepath)
        px = np.array(img.pixels[:]).reshape(SIZE, SIZE, 4)[..., :3].max(2)
        bpy.data.images.remove(img)
        return px

    def test_sparkles_and_twinkle(self):
        plain = build()
        snow = build({"g_bSnowLayer1": 1}, {"g_flSnowGlintTwinkleAmount": 0.5})
        try:
            base = self.render(plain)
            a = self.render(snow)
            ref = np.median(base)
            # bright specks over the plain snow, not a brighter surface
            specks = a > ref * 4.0
            self.assertGreater(specks.sum(), 5)
            self.assertLess(specks.mean(), 0.2)
            self.assertFalse((base > ref * 4.0).any())
            # they twinkle
            b = self.render(snow, frame=13)
            self.assertGreater(np.abs(a - b)[specks | (b > ref * 4.0)].max(), ref)
        finally:
            for mat in (plain, snow):
                bpy.data.materials.remove(mat)


if __name__ == "__main__":
    unittest.main()
