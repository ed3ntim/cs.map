# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""csgo_simple_2way_blend: layer B over A by the painted weight and mask."""

import unittest

import numpy as np

from cs_map.source2.material import Material
from test_vertex_paint import base_color

RED = (1.0, 0.0, 0.0, 1.0)
BLUE = (0.0, 0.0, 1.0, 1.0)
GREY = (0.5, 0.5, 0.5, 1.0)     # the test images are sRGB: the mask reads 0.214


def two_way(mask=True, ints=None):
    tex = {"g_tColorA": "a.vtex", "g_tColorB": "b.vtex"}
    if mask:
        tex["g_tMask"] = "m.vtex"
    return Material("w.vmat", "csgo_simple_2way_blend", tex, {}, {}, ints or {})


COLORS = {"a.vtex": RED, "b.vtex": BLUE, "m.vtex": GREY}


class TestTwoWayBlend(unittest.TestCase):
    def assertColor(self, got, want):
        np.testing.assert_allclose(got, want, atol=0.02)

    def test_unpainted_is_layer_a(self):
        self.assertColor(base_color(two_way(), (0, 0, 0, 0), (0, 0, 0, 0), COLORS), (1, 0, 0))

    def test_painted_is_layer_b(self):
        self.assertColor(base_color(two_way(), (0, 0, 0, 0), (1, 0, 0, 0), COLORS), (0, 0, 1))

    def test_mask_sets_the_threshold(self):
        # mask 0.214, softness 0.1: smoothstep(0.114, 0.314, 0.2)
        mask = ((0.5 + 0.055) / 1.055) ** 2.4
        t = (0.2 - (mask - 0.1)) / 0.2
        want = 3 * t * t - 2 * t * t * t
        self.assertColor(base_color(two_way(), (0, 0, 0, 0), (0.2, 0, 0, 0), COLORS), (1 - want, 0, want))
        # painted softness widens the ramp: smoothstep(0, 0.714, 0.2)
        t = 0.2 / (mask + 0.5)
        want = 3 * t * t - 2 * t * t * t
        self.assertColor(base_color(two_way(), (0, 0, 0, 0), (0.2, 0, 0, 0.5), COLORS), (1 - want, 0, want))

    def test_without_mask_weight_is_linear(self):
        self.assertColor(base_color(two_way(mask=False), (0, 0, 0, 0), (0.25, 0, 0, 0), COLORS), (0.75, 0, 0.25))


if __name__ == "__main__":
    unittest.main()
