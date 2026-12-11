# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Compositor post processing as the game does it: exposure, tone map
curve, then the color correction LUT ([b][g][r], in sRGB space)."""

import os
import tempfile
import unittest

import bpy
import numpy as np

from cs_map.importer import lighting
from cs_map.source2 import lights as L

FILMIC = {"m_flShoulderStrength": 0.15, "m_flLinearStrength": 0.5, "m_flLinearAngle": 0.1,
          "m_flToeStrength": 0.2, "m_flToeNum": 0.02, "m_flToeDenom": 0.3, "m_flWhitePoint": 4.0}
N = 8


def lut_bytes(fn):
    """RGBA8 LUT in [b][g][r] order from fn(r, g, b) -> (r, g, b), all 0..1."""
    i = np.arange(N) / (N - 1)
    b, g, r = np.meshgrid(i, i, i, indexing="ij")
    out = np.stack(fn(r, g, b) + (np.ones_like(r),), -1)
    return (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8).tobytes()


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


class TestPostRender(unittest.TestCase):
    def setUp(self):
        sc = self.scene = bpy.data.scenes.new("post test")
        sc.render.engine = "CYCLES"
        sc.cycles.samples = 1
        sc.cycles.device = "CPU"
        sc.cycles.use_denoising = False
        sc.render.resolution_x = sc.render.resolution_y = 8
        sc.render.image_settings.file_format = "OPEN_EXR"
        self.world = bpy.data.worlds.new("post test")
        sc.world = self.world
        self.cam_data = bpy.data.cameras.new("post cam")
        self.cam = bpy.data.objects.new("post cam", self.cam_data)
        sc.collection.objects.link(self.cam)
        sc.camera = self.cam
        self.me = bpy.data.meshes.new("post plane")
        self.me.from_pydata([(-500, -500, -10), (500, -500, -10), (500, 500, -10), (-500, 500, -10)],
                            [], [(0, 1, 2, 3)])
        self.mat = bpy.data.materials.new("post plane")
        self.mat.use_nodes = True
        nt = self.mat.node_tree
        nt.nodes.clear()
        self.emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(self.emit.outputs[0], out.inputs["Surface"])
        self.me.materials.append(self.mat)
        self.plane = bpy.data.objects.new("post plane", self.me)
        sc.collection.objects.link(self.plane)
        self.tmp = tempfile.mkdtemp()
        self.images = []

    def tearDown(self):
        ng = self.scene.compositing_node_group
        bpy.data.scenes.remove(self.scene)
        if ng is not None:
            bpy.data.node_groups.remove(ng)
        for coll, item in ((bpy.data.objects, self.plane), (bpy.data.objects, self.cam),
                           (bpy.data.meshes, self.me), (bpy.data.materials, self.mat),
                           (bpy.data.cameras, self.cam_data), (bpy.data.worlds, self.world)):
            coll.remove(item)
        for img in self.images:
            bpy.data.images.remove(img)

    def render(self, color, engine="CYCLES"):
        self.emit.inputs["Color"].default_value = (*color, 1.0)
        self.scene.render.engine = engine
        path = os.path.join(self.tmp, f"post_{engine}.exr")
        self.scene.render.filepath = path
        bpy.ops.render.render(write_still=True, scene=self.scene.name)
        img = bpy.data.images.load(path)
        try:
            return np.array(img.pixels[:], np.float32).reshape(8, 8, 4)[4, 4, :3]
        finally:
            bpy.data.images.remove(img)

    def setup(self, fn, tonemap=FILMIC, exposure=2.0):
        lut = lighting.lut_image(N, lut_bytes(fn), name="post test lut")
        self.images.append(lut)
        post = lighting.Post(exposure if isinstance(exposure, tuple) else (exposure, exposure), tonemap, lut)
        self.assertTrue(lighting.setup_fog(self.scene, [], 1.0, None, post))
        lighting.post_view(self.scene)
        self.assertEqual(self.scene.view_settings.view_transform, "Standard")

    def expect(self, color, exposure=2.0, tonemap=FILMIC):
        c = np.array(color) * exposure * L.curve_gain(tonemap)
        return np.clip(np.array([L.hable(v, tonemap) for v in c]), 0, 1)

    def test_identity_lut_leaves_the_tone_map(self):
        self.setup(lambda r, g, b: (r, g, b))
        for engine in ("CYCLES", "BLENDER_EEVEE"):
            for color in ((0.05, 0.2, 0.6), (1.5, 0.01, 0.3)):
                with self.subTest(engine=engine, color=color):
                    np.testing.assert_allclose(self.render(color, engine), self.expect(color), atol=0.01)

    def test_middle_grey_stays(self):
        self.setup(lambda r, g, b: (r, g, b), exposure=1.0)
        np.testing.assert_allclose(self.render((0.18,) * 3), (0.18,) * 3, atol=0.01)

    def test_automatic_exposure(self):
        """An even image comes out at middle grey, as far as the limits allow."""
        self.setup(lambda r, g, b: (r, g, b), tonemap=None, exposure=(0.5, 4.0))
        for engine in ("CYCLES", "BLENDER_EEVEE"):
            for value, factor in ((0.09, 2.0), (0.3, 0.6), (0.9, 0.5), (0.01, 4.0)):
                with self.subTest(engine=engine, value=value):
                    np.testing.assert_allclose(self.render((value,) * 3, engine), (value * factor,) * 3, rtol=0.05, atol=0.002)

    def test_lut_axes(self):
        # LUT that swaps channels: output red = input green, green = blue, blue = red
        self.setup(lambda r, g, b: (g, b, r))
        color = (0.05, 0.2, 0.6)
        want = linear(np.roll(srgb(self.expect(color)), -1))
        np.testing.assert_allclose(self.render(color), want, atol=0.01)

    def test_lut_grades_in_srgb(self):
        # a LUT halving the sRGB value: the linear result follows the sRGB curve
        self.setup(lambda r, g, b: (r * 0.5, g * 0.5, b * 0.5), tonemap=None, exposure=1.0)
        color = (0.2, 0.5, 0.9)
        want = linear(srgb(np.array(color)) * 0.5)
        np.testing.assert_allclose(self.render(color), want, atol=0.01)


def bloom_data(mode="add", threshold=0.5, width=1.0, strength=0.5, weights=(0.2,) * 5):
    return {"m_bHasBloomParams": True, "m_bloomParams": {
        "m_flBloomStrength": strength if mode == "add" else 0.0,
        "m_flScreenBloomStrength": strength if mode == "screen" else 0.0,
        "m_flBlurBloomStrength": 0.0, "m_flBloomThreshold": threshold, "m_flBloomThresholdWidth": width,
        "m_flBlurWeight": list(weights), "m_vBlurTint": [[1.0, 1.0, 1.0]] * 5}}


class TestBloomParams(unittest.TestCase):
    def test_none_without_bloom(self):
        self.assertIsNone(L.bloom({}))
        self.assertIsNone(L.bloom({"m_bHasBloomParams": False}))
        self.assertIsNone(L.bloom(bloom_data(strength=0.0)))

    def test_levels(self):
        b = L.bloom(bloom_data(weights=(0.1, 0.2, 0.3, 0.4, 0.5)))
        self.assertEqual([d for d, _rgb in b["levels"]], [4, 8, 16, 32])
        # the first two weights both blur at 1/4 of the screen
        np.testing.assert_allclose(b["levels"][0][1], (0.3,) * 3, atol=1e-6)
        np.testing.assert_allclose(b["levels"][3][1], (0.5,) * 3, atol=1e-6)


class TestBloomRender(TestPostRender):
    """Bloom of a uniform image: the blur leaves it as it is, so the
    result is the bright pass x strength x the summed level weights."""
    RES = 64
    # the tone map and LUT tests of the base class run there
    test_identity_lut_leaves_the_tone_map = test_middle_grey_stays = test_automatic_exposure = test_lut_axes = test_lut_grades_in_srgb = None

    def setUp(self):
        super().setUp()
        self.scene.render.resolution_x = self.scene.render.resolution_y = self.RES

    def render(self, color, engine="CYCLES"):
        self.emit.inputs["Color"].default_value = (*color, 1.0)
        self.scene.render.engine = engine
        path = os.path.join(self.tmp, f"bloom_{engine}.exr")
        self.scene.render.filepath = path
        bpy.ops.render.render(write_still=True, scene=self.scene.name)
        img = bpy.data.images.load(path)
        try:
            h = self.RES // 2
            return np.array(img.pixels[:], np.float32).reshape(self.RES, self.RES, 4)[h, h, :3]
        finally:
            bpy.data.images.remove(img)

    def bloom_setup(self, data, exposure=1.5):
        post = lighting.Post((exposure, exposure), None, None, L.bloom(data))
        self.assertTrue(lighting.setup_fog(self.scene, [], 1.0, None, post))
        lighting.post_view(self.scene)
        return post.bloom

    def bright(self, color, b, exposure):
        c = np.array(color) * exposure
        luma = float(np.dot(c, (0.3, 0.59, 0.11)))
        w = min(max((luma - b["threshold"]) / b["width"], 0.0), 1.0)
        return c * w * sum(rgb[0] for _d, rgb in b["levels"])

    def test_add(self):
        b = self.bloom_setup(bloom_data("add"))
        color = (0.8, 0.6, 0.4)
        want = np.array(color) * 1.5 + self.bright(color, b, 1.5) * b["add"]
        np.testing.assert_allclose(self.render(color), want, atol=0.01)

    def test_dark_pixels_do_not_bloom(self):
        self.bloom_setup(bloom_data("add", threshold=2.0))
        color = (0.2, 0.2, 0.2)
        np.testing.assert_allclose(self.render(color), np.array(color) * 1.5, atol=0.01)

    def test_screen(self):
        b = self.bloom_setup(bloom_data("screen"))
        color = (0.5, 0.4, 0.3)
        s = self.bright(color, b, 1.5) * b["screen"]
        blend = np.clip(s / (s + 0.187) * 1.035, 0.0, 1.0)
        base = srgb(np.array(color) * 1.5)
        want = linear(base + blend * (1.0 - base))
        np.testing.assert_allclose(self.render(color), want, atol=0.01)

    def test_blur_size_follows_the_resolution(self):
        self.bloom_setup(bloom_data("add"))
        ng = self.scene.compositing_node_group
        blur = next(n for n in ng.nodes if n.label == "Bloom 1/32")
        path = blur.inputs["Size"].path_from_id("default_value")
        for i in (0, 1):
            drv = ng.animation_data.drivers.find(path, index=i).driver
            h, pct = 128, 50
            got = eval(drv.expression, {}, {"h": h, "pct": pct})
            self.assertAlmostEqual(got, h * pct / 100 * lighting.BLOOM_RADIUS * 32 / 1080.0, places=4)

if __name__ == "__main__":
    unittest.main()
