# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""UV sets of csgo_environment(_blend) layers (g_nUVSet{n}: 0 projected
along the world axes, 1 first UV, 2 second UV)."""

import unittest

import bpy

from cs_map.importer import materials
from cs_map.source2.material import Material
from test_vertex_paint import solid_image


def source(sock):
    """First node upstream of a socket that is not a mapping/math node."""
    node = sock.links[0].from_node
    while node.type in ("MAPPING", "VECT_MATH") and node.inputs[0].is_linked:
        node = node.inputs[0].links[0].from_node
    return node


class TestLayerUV(unittest.TestCase):
    def build(self, ints):
        tex = {f"g_t{k}{i}": f"{k}{i}.vtex" for k in ("Color", "Normal", "Height") for i in (1, 2, 3)}
        m = Material("b.vmat", "csgo_environment_blend", tex, {}, {}, {"F_ENABLE_LAYER_3": 1, **ints})
        self.mat = bpy.data.materials.new("layer uv")
        self.img = solid_image()
        b = materials.Builder(None, "x", self.mat, m, 64, {}, scale=1.0)
        b.image = lambda path, non_color: self.img
        b.build()
        return {n.label: n for n in self.mat.node_tree.nodes if n.type == "TEX_IMAGE"}

    def tearDown(self):
        bpy.data.materials.remove(self.mat)
        bpy.data.images.remove(self.img)

    def test_default_first_uv(self):
        t = self.build({})
        for i in (1, 2, 3):
            src = source(t[f"g_tColor{i}"].inputs["Vector"])
            self.assertEqual((src.type, src.uv_map), ("UVMAP", "UVMap"))
            self.assertEqual(t[f"g_tColor{i}"].projection, "FLAT")

    def test_second_uv_and_projection(self):
        t = self.build({"g_nUVSet2": 2, "g_nUVSet3": 0})
        src = source(t["g_tColor2"].inputs["Vector"])
        self.assertEqual((src.type, src.uv_map), ("UVMAP", "UV1"))
        maps = {n.uv_map for n in self.mat.node_tree.nodes if n.type == "NORMAL_MAP"}
        self.assertIn("UV1", maps)
        for k in ("g_tColor3", "g_tHeight3"):
            self.assertEqual(t[k].projection, "BOX")
            self.assertEqual(source(t[k].inputs["Vector"]).type, "NEW_GEOMETRY")


if __name__ == "__main__":
    unittest.main()
