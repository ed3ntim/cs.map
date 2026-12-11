# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Detail normals (F_DETAIL_NORMAL) and normal contrast of
csgo_environment(_blend) layers: normalize(layer + detail - Up), each
steered by its contrast (VRF LayerNormal / ApplyDetailNormal)."""

import math
import unittest

import bpy
import numpy as np

from cs_map.importer import materials
from cs_map.source2.material import Material
from test_vertex_paint import base_color

FLAT = (0.5, 0.5, 1.0, 1.0)
TILT = 30.0                 # degrees the detail normal leans toward +U


def tilted(deg):
    """Tangent space normal map color leaning ``deg`` toward +U."""
    r = math.radians(deg)
    return (0.5 + 0.5 * math.sin(r), 0.5, 0.5 + 0.5 * math.cos(r), 1.0)


def material(shader="csgo_environment", floats=None, ints=None, vectors=None, detail=True, layer_normal=FLAT):
    tex = {"g_tColor1": "c.vtex", "g_tNormal1": "n.vtex"}
    if detail:
        tex["g_tNormalDetail1"] = "d.vtex"
    i = {"F_DETAIL_NORMAL": 1}
    i.update(ints or {})
    return Material("d.vmat", shader, tex, floats or {}, vectors or {}, i), \
        {"n.vtex": layer_normal, "d.vtex": tilted(TILT)}


def shading_normal(m, colors):
    return np.array(base_color(m, (1, 1, 1, 1), colors=colors, socket="Normal", data=True))


def lean(n, contrast=1.0):
    """normalize(mix(Up, n, contrast))."""
    up = np.array([0.0, 0.0, 1.0])
    v = up + (np.asarray(n) - up) * contrast
    return v / np.linalg.norm(v)


def detail_world(contrast=1.0):
    r = math.radians(TILT)
    return lean((math.sin(r), 0.0, math.cos(r)), contrast)


class TestDetailNormal(unittest.TestCase):
    def test_detail_leans_a_flat_layer(self):
        m, colors = material()
        np.testing.assert_allclose(shading_normal(m, colors), detail_world(), atol=0.02)

    def test_detail_contrast(self):
        m, colors = material(floats={"g_fDetailTextureNormalContrast1": 0.5})
        np.testing.assert_allclose(shading_normal(m, colors), detail_world(0.5), atol=0.02)

    def test_folds_into_the_layer_normal(self):
        # layer leaning toward +U as well: the deviations add up
        m, colors = material(layer_normal=tilted(20.0))
        r = math.radians(20.0)
        layer = np.array([math.sin(r), 0.0, math.cos(r)])
        want = layer + detail_world() - np.array([0.0, 0.0, 1.0])
        np.testing.assert_allclose(shading_normal(m, colors), want / np.linalg.norm(want), atol=0.02)

    def test_off_without_flag(self):
        m, colors = material(ints={"F_DETAIL_NORMAL": 0})
        np.testing.assert_allclose(shading_normal(m, colors), (0.0, 0.0, 1.0), atol=0.01)

    def test_layer_normal_contrast(self):
        m, colors = material(detail=False, floats={"g_fTextureNormalContrast1": 0.5}, layer_normal=tilted(TILT))
        np.testing.assert_allclose(shading_normal(m, colors), detail_world(0.5), atol=0.02)

    def test_blend_detail_inherits_the_layer_scale(self):
        m, _colors = material("csgo_environment_blend", vectors={
            "g_vTexCoordScale1": [4.0, 2.0, 0.0, 0.0], "g_vDetailTexCoordScale1": [3.0, 3.0, 0.0, 0.0]})
        mat = bpy.data.materials.new("detail uv")
        try:
            b = materials.Builder(None, "x", mat, m, 64, {}, scale=1.0)
            b.image = lambda path, non_color: bpy.data.images.get("detail uv img") or \
                bpy.data.images.new("detail uv img", 4, 4)
            b.build()
            node = next(n for n in mat.node_tree.nodes if n.label == "g_tNormalDetail1")
            mapping = node.inputs["Vector"].links[0].from_node
            self.assertEqual(tuple(mapping.inputs["Scale"].default_value)[:2], (12.0, 6.0))
            self.assertTrue(any(n.label == "Detail Normal 1" for n in mat.node_tree.nodes))
        finally:
            bpy.data.materials.remove(mat)
            img = bpy.data.images.get("detail uv img")
            if img is not None:
                bpy.data.images.remove(img)


if __name__ == "__main__":
    unittest.main()
