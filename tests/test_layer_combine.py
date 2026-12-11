# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""How an upper csgo_environment_blend layer combines with the layers
below (VRF CombineColor: g_flColorOverlay / g_flColorReplace)."""

import unittest

import numpy as np

from cs_map.source2.material import Material
from test_vertex_paint import base_color

LAYER2 = (1.0, 0.0, 0.0, 0.0)     # BlendParams: layer 2 painted fully
UNPAINTED = (0.0, 0.0, 0.0, 0.0)
RED = (1.0, 0.0, 0.0, 1.0)
GREY = (0.25, 0.25, 0.25, 1.0)    # sRGB 0.25: gamma encoded about 0.25 again


def two_layers(floats):
    return Material("b.vmat", "csgo_environment_blend",
                    {"g_tColor1": "red.vtex", "g_tColor2": "grey.vtex"}, floats, {}, {})


def albedo(floats):
    return base_color(two_layers(floats), UNPAINTED, LAYER2, {"red.vtex": RED, "grey.vtex": GREY})


class TestLayerCombine(unittest.TestCase):
    def test_default_replaces(self):
        np.testing.assert_allclose(albedo({}), (0.051,) * 3, atol=0.02)

    def test_overlay_mod2x_keeps_lower_hue(self):
        # red x 2 x gamma(grey) (about 0.5), no replace
        got = albedo({"g_flColorOverlay2": 1.0, "g_flColorReplace2": 0.0})
        np.testing.assert_allclose(got, (0.5, 0.0, 0.0), atol=0.04)

    def test_partial_replace(self):
        got = albedo({"g_flColorOverlay2": 0.0, "g_flColorReplace2": 0.5})
        np.testing.assert_allclose(got, (0.525, 0.025, 0.025), atol=0.03)


if __name__ == "__main__":
    unittest.main()
