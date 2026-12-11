# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""F_BLEND_BY_FACING_DIRECTION of csgo_environment_blend: a layer (snow,
sand) only where the surface faces g_vFacingDirection."""

import unittest

import bpy
import numpy as np

from cs_map.importer import materials
from cs_map.source2.material import Material
from test_vertex_paint import base_color, solid_image

RED, WHITE = (1.0, 0.0, 0.0, 1.0), (1.0, 1.0, 1.0, 1.0)
LAYER2 = (1.0, 0.0, 0.0, 0.0)     # BlendParams: layer 2 painted fully
UNPAINTED = (0.0, 0.0, 0.0, 0.0)  # vertex paint color off


def snow(direction=None, facing=True):
    ints = {"F_BLEND_BY_FACING_DIRECTION_2": 1} if facing else {}
    vectors = {"g_vFacingDirection2": direction} if direction else {}
    return Material("b.vmat", "csgo_environment_blend",
                    {"g_tColor1": "rock.vtex", "g_tColor2": "snow.vtex"}, {}, vectors, ints)


def albedo(m):
    return base_color(m, UNPAINTED, LAYER2, {"rock.vtex": RED, "snow.vtex": WHITE})


def has_cycle(nt):
    succ = {}
    for link in nt.links:
        succ.setdefault(link.from_node.name, set()).add(link.to_node.name)
    state = {}

    def visit(n):
        state[n] = 1
        for m in succ.get(n, ()):
            if state.get(m) == 1 or (m not in state and visit(m)):
                return True
        state[n] = 2
        return False

    return any(n.name not in state and visit(n.name) for n in nt.nodes)


class TestBlendFacing(unittest.TestCase):
    def test_layer3_facing_keeps_the_tree_acyclic(self):
        # layer 3 judges the normal after layer 2, which depends on the
        # layer 2 weight: a cycle in the tree makes EEVEE drop the material
        tex = {f"g_t{k}{i}": f"{k}{i}.vtex" for k in ("Color", "Normal", "Height") for i in (1, 2, 3)}
        m = Material("b.vmat", "csgo_environment_blend", tex, {}, {},
                     {"F_ENABLE_LAYER_3": 1, "F_BLEND_BY_FACING_DIRECTION_2": 1,
                      "F_BLEND_BY_FACING_DIRECTION_3": 1})
        mat = bpy.data.materials.new("facing cycle")
        img = solid_image()
        try:
            b = materials.Builder(None, "x", mat, m, 64, {}, scale=1.0)
            b.image = lambda path, non_color: img
            b.build()
            self.assertFalse(has_cycle(mat.node_tree))
        finally:
            bpy.data.materials.remove(mat)
            bpy.data.images.remove(img)

    def test_layer_on_surface_facing_its_direction(self):
        # the plane faces up, the default direction is up: snow
        np.testing.assert_allclose(albedo(snow()), (1, 1, 1), atol=0.02)

    def test_layer_hidden_facing_away(self):
        np.testing.assert_allclose(albedo(snow([0.0, 0.0, -1.0, 0.0])), (1, 0, 0), atol=0.02)

    def test_without_facing_flag_paint_decides(self):
        np.testing.assert_allclose(albedo(snow([0.0, 0.0, -1.0, 0.0], facing=False)), (1, 1, 1), atol=0.02)


if __name__ == "__main__":
    unittest.main()
