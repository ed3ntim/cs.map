# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""csgo_lightmappedgeneric F_LAYERS: layer 2 over layer 1 by the painted
weight, modulated by g_tBlendModulation (F_FANCY_BLENDING)."""

import unittest

import bpy
import numpy as np

from cs_map.importer import materials
from cs_map.source2.material import Material
from test_vertex_paint import base_color, solid_image

RED = (1.0, 0.0, 0.0, 1.0)
BLUE = (0.0, 0.0, 1.0, 1.0)
MASK = ((0.5 + 0.055) / 1.055) ** 2.4      # the test images are sRGB: 0.5 reads 0.214


def smoothstep(lo, hi, x):
    t = min(max((x - lo) / (hi - lo), 0.0), 1.0)
    return 3 * t * t - 2 * t * t * t


def layered(fancy=0, floats=None, vectors=None, mod=(0.0, 0.5, 0.0, 1.0)):
    tex = {"g_tColor": "a.vtex", "g_tLayer2Color": "b.vtex"}
    if fancy:
        tex["g_tBlendModulation"] = "m.vtex"
    f = {"g_flBlendSoftness": 0.1, "g_flLayerBorderStrength": 0.0}
    f.update(floats or {})
    m = Material("l.vmat", "csgo_lightmappedgeneric", tex, f, vectors or {},
                 {"F_LAYERS": 1, "F_FANCY_BLENDING": fancy})
    return m, {"a.vtex": RED, "b.vtex": BLUE, "m.vtex": mod}


def color(m, colors, weight):
    return base_color(m, (0, 0, 0, 0), (weight, 0, 0, 0), colors)


class TestLayerBlend(unittest.TestCase):
    def assertColor(self, got, want):
        np.testing.assert_allclose(got, want, atol=0.02)

    def test_vertex_blend_without_modulation(self):
        self.assertColor(color(*layered(), 0.25), (0.75, 0, 0.25))

    def test_mask_in_green(self):
        # F_FANCY_BLENDING 2: mask G, softness g_flBlendSoftness
        want = smoothstep(MASK - 0.1, MASK + 0.1, 0.2)
        self.assertColor(color(*layered(2), 0.2), (1 - want, 0, want))

    def test_unpainted_stays_layer_1(self):
        self.assertColor(color(*layered(2), 0.0), (1, 0, 0))

    def test_softness_in_red(self):
        # F_FANCY_BLENDING 1: softness from the texture's R
        want = smoothstep(0.0, 1.0, 0.2)
        self.assertColor(color(*layered(1, mod=(1.0, 0.5, 0.0, 1.0)), 0.2), (1 - want, 0, want))

    def test_layer_tints_are_srgb(self):
        m, c = layered(vectors={"g_vLayer1Tint": [0.5, 0.5, 0.5, 0], "g_vLayer2Tint": [0.5, 0.5, 0.5, 0]})
        self.assertColor(color(m, c, 0.0), (MASK, 0, 0))
        self.assertColor(color(m, c, 1.0), (0, 0, MASK))

    def test_layer_border_tints_the_edge(self):
        # weight on the mask: blend 0.5 and full border on layer 1
        m, c = layered(2, floats={"g_flLayerBorderStrength": 1.0, "g_flLayerBorderSoftness": 0.5},
                       vectors={"g_vLayerBorderTint": [0.5, 0.5, 0.5, 0]})
        edge = smoothstep(max(MASK - 0.5, 0.0), MASK + 0.5, MASK)
        amount = 1 - abs(edge * 2 - 1)
        self.assertColor(color(m, c, MASK), (0.5 * (1 - amount * (1 - MASK)), 0, 0.5))


class TestSpecular(unittest.TestCase):
    """No highlights and no reflections unless the material asks for them."""

    def level(self, **flags):
        mat = bpy.data.materials.new("specular test")
        m = Material("l.vmat", "csgo_lightmappedgeneric", {"g_tColor": "a.vtex"}, {}, {}, flags)
        b = materials.Builder(None, "x", mat, m, 64, {}, scale=1.0)
        b.image = lambda path, non_color: solid_image()
        b.build()
        bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        return bsdf.inputs["Specular IOR Level"].default_value

    def test_matte_by_default(self):
        self.assertEqual(self.level(), 0.0)
        self.assertEqual(self.level(F_OVERLAY=1, F_TRANSLUCENT=1), 0.0)

    def test_flags_turn_it_on(self):
        self.assertEqual(self.level(F_SPECULAR_DIRECT=1), 0.5)
        self.assertEqual(self.level(F_SPECULAR_INDIRECT=1), 0.5)


if __name__ == "__main__":
    unittest.main()
