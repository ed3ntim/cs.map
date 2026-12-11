# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Unlit overlays that modulate the surface below (F_BLEND_MODE 3 / 5 / 6)
and the cell of a texture animation atlas (F_TEXTURE_ANIMATION)."""

import os
import tempfile
import unittest

import bpy
import numpy as np

from cs_map.importer import materials
from cs_map.source2.material import Material

RES = 4
BELOW = 0.25            # what the camera sees through the overlay
SRGB_HALF = ((0.5 + 0.055) / 1.055) ** 2.4


def overlay(mode, ints=None, floats=None, vectors=None, shader="csgo_static_overlay"):
    i = {"F_BLEND_MODE": mode}
    i.update(ints or {})
    return Material("o.vmat", shader, {"g_tColor": "c.vtex"}, floats or {}, vectors or {}, i)


def solid(rgba):
    img = bpy.data.images.new("overlay test", 4, 4, alpha=True)
    img.pixels.foreach_set(np.tile(np.array(rgba, np.float32), 16))
    img.pack()
    return img


def render(m, rgba, tint=1.0, opacity=1.0):
    """Mean pixel of the overlay seen straight down over a background of
    BELOW (camera rays only)."""
    img = solid(rgba)
    mat = bpy.data.materials.new("overlay")
    b = materials.Builder(None, "x", mat, m, 64, {}, scale=1.0)

    def image(path, non_color):
        img.colorspace_settings.name = "Non-Color" if non_color else "sRGB"
        return img

    b.image = image
    b.build()
    sc = bpy.data.scenes.new("overlay test")
    sc.render.engine = "CYCLES"
    sc.cycles.samples = 4
    sc.cycles.device = "CPU"
    sc.cycles.use_denoising = False
    sc.render.resolution_x = sc.render.resolution_y = RES
    sc.render.image_settings.file_format = "OPEN_EXR"
    sc.view_settings.view_transform = "Standard"
    world = bpy.data.worlds.new("overlay test")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (BELOW, BELOW, BELOW, 1)
    sc.world = world
    cd = bpy.data.cameras.new("overlay cam")
    cd.type = "ORTHO"
    cd.ortho_scale = 1.0
    cam = bpy.data.objects.new("overlay cam", cd)
    cam.location = (0, 0, 5)
    sc.collection.objects.link(cam)
    sc.camera = cam
    me = bpy.data.meshes.new("overlay plane")
    me.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
    me.uv_layers.new(name="UVMap")
    me.attributes.new("Tint", "FLOAT_COLOR", "FACE").data[0].color = (tint, tint, tint, opacity)
    me.materials.append(mat)
    obj = bpy.data.objects.new("overlay plane", me)
    sc.collection.objects.link(obj)
    path = os.path.join(tempfile.mkdtemp(), "overlay.exr")
    sc.render.filepath = path
    try:
        bpy.ops.render.render(write_still=True, scene=sc.name)
        res = bpy.data.images.load(path)
        px = np.array(res.pixels[:], np.float32).reshape(RES * RES, 4)[:, :3].mean(axis=0)
        bpy.data.images.remove(res)
        return px
    finally:
        bpy.data.scenes.remove(sc)
        for coll, item in ((bpy.data.objects, obj), (bpy.data.objects, cam), (bpy.data.meshes, me),
                           (bpy.data.cameras, cd), (bpy.data.worlds, world), (bpy.data.materials, mat),
                           (bpy.data.images, img)):
            coll.remove(item)


class TestModulate(unittest.TestCase):
    def assertShows(self, m, rgba, want, tint=1.0, opacity=1.0):
        np.testing.assert_allclose(render(m, rgba, tint, opacity), (want,) * 3, atol=0.01)

    def test_mod2x_grey_keeps_the_surface(self):
        self.assertShows(overlay(3), (0.5, 0.5, 0.5, 1.0), BELOW)

    def test_mod2x_white_doubles(self):
        self.assertShows(overlay(3), (1.0, 1.0, 1.0, 1.0), 2 * BELOW)

    def test_mod2x_dark_darkens(self):
        self.assertShows(overlay(3), (0.25, 0.25, 0.25, 1.0), 0.5 * BELOW)

    def test_mod2x_alpha_fades_to_neutral(self):
        self.assertShows(overlay(3), (1.0, 1.0, 1.0, 0.0), BELOW)

    def test_multiply(self):
        self.assertShows(overlay(5), (0.5, 0.5, 0.5, 1.0), BELOW * SRGB_HALF)

    def test_lighten(self):
        self.assertShows(overlay(6, shader="csgo_unlitgeneric"), (0.5, 0.5, 0.5, 1.0), BELOW * (1.0 + SRGB_HALF))

    def test_static_overlay_darkens_and_lightens(self):
        self.assertShows(overlay(6), (0.0, 0.0, 0.0, 1.0), 0.0)
        self.assertShows(overlay(6), (0.5, 0.5, 0.5, 1.0), BELOW * SRGB_HALF)
        self.assertShows(overlay(6), (0.0, 0.0, 0.0, 0.0), BELOW)

    def test_face_tint_darkens_the_change(self):
        self.assertShows(overlay(6), (1.0, 1.0, 1.0, 1.0), BELOW * 0.25, tint=0.25)

    def test_opacity_of_the_draw_call(self):
        self.assertShows(overlay(6), (0.0, 0.0, 0.0, 1.0), BELOW * 0.5, opacity=0.5)
        self.assertShows(overlay(0, {"F_LIT": 1}), (0.0, 0.0, 0.0, 1.0), BELOW, opacity=0.0)

    def test_brightness_above_one_survives_until_the_tint(self):
        m = overlay(6, floats={"g_fTextureColorBrightness": 8.0})
        self.assertShows(m, (1.0, 1.0, 1.0, 1.0), BELOW * 2.0, tint=0.25)

    def test_blended_overlay_without_light(self):
        """Not lit, not modulated: the color itself, faded by the opacity."""
        self.assertShows(overlay(1), (0.5, 0.5, 0.5, 1.0), SRGB_HALF)
        self.assertShows(overlay(1), (0.5, 0.5, 0.5, 1.0), SRGB_HALF * 0.5 + BELOW * 0.5, opacity=0.5)
        self.assertShows(overlay(1), (0.5, 0.5, 0.5, 1.0), SRGB_HALF * 0.5, tint=0.5)

    def test_lit_overlay_stays_generic(self):
        mat = bpy.data.materials.new("lit overlay")
        try:
            materials.Builder(None, "x", mat, overlay(3, {"F_LIT": 1}), 64, {}).build()
            self.assertFalse(any(n.label == "Modulate" for n in mat.node_tree.nodes))
        finally:
            bpy.data.materials.remove(mat)


class TestLayerOverlay(unittest.TestCase):
    """Overlays showing the layer of another material (F_MATERIAL_REFERENCE)."""

    def material(self, mode):
        return Material("rubble.vmat", "csgo_static_overlay",
                        {"g_tColor1": "c.vtex", "g_tHeight1": "h.vtex"}, {"g_flHeightMapScale1": 4.0},
                        {"TextureTranslucency": (0, 0, 0, 0)},
                        {"F_BLEND_MODE": mode, "F_LIT": 1, "F_MATERIAL_REFERENCE": 1})

    def test_only_the_high_parts_show(self):
        self.assertLess(render(self.material(1), (1.0, 0.0, 0.0, 1.0))[1], 0.05)      # height = red
        np.testing.assert_allclose(render(self.material(1), (0.0, 1.0, 0.0, 1.0)), (BELOW,) * 3, atol=0.01)

    def test_cut_out_by_the_color_alpha(self):
        np.testing.assert_allclose(render(self.material(2), (1.0, 0.0, 0.0, 0.0)), (BELOW,) * 3, atol=0.01)
        self.assertLess(render(self.material(2), (0.0, 0.0, 0.0, 1.0))[1], 0.05)


class TestBottle(unittest.TestCase):
    def glass(self, mask, **ints):
        m = Material("bottle.vmat", "csgo_simple_liquid", {"g_tColorA": "c.vtex", "g_tLiquidMask": "m.vtex"},
                     {"g_flCubeRefractTransparency": 1.0}, {"g_vLiquidColor": (0.0, 0.0, 0.0, 0.0)}, ints)
        return render(m, (mask, 1.0, 1.0, 1.0))

    def test_mask_tells_glass_from_label(self):
        self.assertGreater(self.glass(1.0, F_NO_LIQUID=1)[1], 0.2)
        self.assertGreater(self.glass(0.0)[1], 0.2)         # a label keeps its color
        self.assertLess(self.glass(1.0)[1], 0.05)           # black liquid behind the glass


class TestAtlas(unittest.TestCase):
    def cell(self, ints, floats=None):
        m = Material("a.vmat", "csgo_static_overlay", {}, floats or {},
                     {"g_vAnimationGrid": [8.0, 8.0, 0.0, 0.0]}, ints)
        return materials.Builder(None, "x", bpy.data.materials.new("atlas"), m, 64, {}).atlas_cell()

    def test_no_animation(self):
        self.assertIsNone(self.cell({}))

    def test_sequential_starts_at_the_time_offset(self):
        got = self.cell({"F_TEXTURE_ANIMATION": 1, "g_nNumAnimationCells": 60},
                        {"g_flAnimationTimeOffset": 0.5, "g_flAnimationTimePerFrame": 0.05})
        self.assertEqual(got, ((8, 8), (2, 1)))

    def test_fixed_frame(self):
        got = self.cell({"F_TEXTURE_ANIMATION": 1, "F_TEXTURE_ANIMATION_MODE": 2, "g_nNumAnimationCells": 60},
                        {"g_flAnimationFrame": 9.0})
        self.assertEqual(got, ((8, 8), (1, 1)))

    def test_cell_mapping_top_left(self):
        m = Material("a.vmat", "csgo_static_overlay", {}, {}, {"g_vAnimationGrid": [2.0, 2.0, 0.0, 0.0]},
                     {"F_TEXTURE_ANIMATION": 1, "g_nNumAnimationCells": 4})
        mat = bpy.data.materials.new("atlas map")
        try:
            b = materials.Builder(None, "x", mat, m, 64, {})
            b.uv()
            mp = next(n for n in mat.node_tree.nodes if n.label == "Animation Cell")
            # Source cell (0, 0) is the top left: Blender v from 0.5 to 1
            self.assertEqual(tuple(mp.inputs["Scale"].default_value)[:2], (0.5, 0.5))
            self.assertEqual(tuple(mp.inputs["Location"].default_value)[:2], (0.0, 0.5))
        finally:
            bpy.data.materials.remove(mat)


if __name__ == "__main__":
    unittest.main()
