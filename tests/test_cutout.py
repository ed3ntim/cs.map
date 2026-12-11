# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Color alpha as opacity (alpha test) or as metalness."""

import unittest

import bpy

from cs_map.importer import baked, materials
from cs_map.source2.material import Material


class TestColorAlpha(unittest.TestCase):
    def build(self, shader, ints, textures=None, floats=None):
        m = Material("t.vmat", shader, textures or {"g_tColor": "c.vtex"}, floats or {}, {}, ints)
        mat = bpy.data.materials.new("color alpha test")
        img = bpy.data.images.new("color alpha img", 4, 4)
        self.addCleanup(bpy.data.images.remove, img)
        self.addCleanup(bpy.data.materials.remove, mat)
        b = materials.Builder(None, "x", mat, m, 64, {}, scale=1.0)
        b.image = lambda path, non_color: img
        b.build()
        return b.bsdf.inputs

    def source(self, socket):
        """Name of the texture output that feeds ``socket`` directly."""
        return socket.links[0].from_socket.name if socket.links else None

    def test_metalness_in_color_alpha(self):
        b = self.build("csgo_complex", {"F_METALNESS_TEXTURE": 1})
        self.assertEqual(self.source(b["Metallic"]), "Alpha")
        self.assertFalse(b["Alpha"].links)
        # without the flag and where alpha is the opacity it is no metal
        self.assertFalse(self.build("csgo_complex", {})["Metallic"].links)
        self.assertFalse(self.build("csgo_complex", {"F_METALNESS_TEXTURE": 1, "F_ALPHA_TEST": 1})["Metallic"].links)

    def test_lit_overlays_are_dithered(self):
        # EEVEE gives BLENDED surfaces less light than the wall they are on
        def method(shader, ints):
            tree = self.build(shader, ints)["Alpha"].id_data
            return next(m for m in bpy.data.materials if m.node_tree == tree).surface_render_method
        self.assertEqual(method("csgo_static_overlay", {"F_LIT": 1, "F_BLEND_MODE": 1}), "DITHERED")
        self.assertEqual(method("csgo_complex", {"F_OVERLAY": 1, "F_TRANSLUCENT": 1}), "DITHERED")
        self.assertEqual(method("csgo_complex", {"F_TRANSLUCENT": 1}), "BLENDED")

    def test_lightmap_lights_no_metal(self):
        # metal has no diffuse part, the baked light must not add to its reflection
        img = bpy.data.images.new("lightmap test", 4, 4)
        self.addCleanup(bpy.data.images.remove, img)
        for metal in (0.0, 1.0):
            b = self.build("csgo_complex", {}, floats={"g_flMetalness": metal})
            tree = b["Metallic"].id_data
            mat = next(m for m in bpy.data.materials if m.node_tree == tree)
            self.assertTrue(baked.add_lightmap(mat, img, (1.0, 1.0)))
            emission = b["Emission Color"].links[0].from_node
            share = emission.inputs["Scale"].links[0].from_node
            if metal:
                rest = share.inputs[1].links[0].from_node
                self.assertEqual((rest.operation, rest.inputs[0].default_value, rest.inputs[1].default_value),
                                 ("SUBTRACT", 1.0, 1.0))
            else:
                self.assertEqual(share.operation, "MAXIMUM")

    def test_blend_material_is_cut_out(self):
        tex = {"g_tColor1": "a.vtex", "g_tHeight1": "h.vtex", "g_tColor2": "b.vtex", "g_tHeight2": "h.vtex"}
        self.assertTrue(self.build("csgo_environment_blend", {"F_ALPHA_TEST": 1}, tex)["Alpha"].links)
        self.assertFalse(self.build("csgo_environment_blend", {}, tex)["Alpha"].links)

    def test_default_height_is_zero(self):
        # leaves with snow on top (de_cbble): the engine's flat height map holds 0
        for path, want in (("materials/default/default_height_tga_8c8fc3e5.vtex", 0.0), ("", 0.5)):
            tex = {"g_tColor1": "a.vtex", "g_tHeight1": path, "g_tColor2": "b.vtex", "g_tHeight2": "h.vtex"}
            b = self.build("csgo_environment_blend", {}, tex)
            grp = next(n for n in b["Metallic"].id_data.nodes if n.type == "GROUP" and "Height1" in n.inputs)
            self.assertEqual(grp.inputs["Height1"].default_value, want)

    def test_cutout_softens_with_distance(self):
        b = self.build("csgo_foliage", {"F_ALPHA_TEST": 1})
        mix = b["Alpha"].links[0].from_node
        self.assertEqual(mix.type, "MIX")       # sharp edge up close, opacity far away


if __name__ == "__main__":
    unittest.main()
