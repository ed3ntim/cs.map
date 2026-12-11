# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""F_SHARED_COLOR_OVERLAY of csgo_environment_blend: a signed texture
(2 c - 1) that darkens or brightens the blended layers."""

import unittest

import numpy as np

from cs_map.source2.material import Material
from test_vertex_paint import base_color

UNPAINTED = (0.0, 0.0, 0.0, 0.0)


def overlay(layer_strength=1.0, mask_strength=0.0, new=True, ints=None):
    i = {"F_SHARED_COLOR_OVERLAY": 1, **({"F_USE_NEW_BLENDING": 1} if new else {}), **(ints or {})}
    return Material("b.vmat", "csgo_environment_blend",
                    {"g_tColor1": "c.vtex", "g_tSharedColorOverlay": "ov.vtex"}, {},
                    {"g_vColorOverlayLayerStrengths": [layer_strength, 1.0, 1.0, 0.0],
                     "g_vColorOverlayTintMaskStrengths": [mask_strength, 0.0, 0.0, 0.0]}, i)


def albedo(m, value=0.5):
    # sRGB 0.5 is linear 0.214: signed -0.572, factor 0.428 at contrast 1
    return base_color(m, UNPAINTED, colors={"ov.vtex": (value, value, value, 1.0)})


class TestColorOverlay(unittest.TestCase):
    def test_dark_overlay_darkens(self):
        np.testing.assert_allclose(albedo(overlay()), (0.428,) * 3, atol=0.01)

    def test_neutral_overlay_keeps_color(self):
        # linear 0.5 (sRGB 0.735) is signed 0
        np.testing.assert_allclose(albedo(overlay(), 0.7354), (1, 1, 1), atol=0.01)

    def test_layer_strength_zero_off(self):
        np.testing.assert_allclose(albedo(overlay(0.0)), (1, 1, 1), atol=0.01)

    def test_inverted_tint_mask_hides_it(self):
        # no height texture: tint mask 1, strength -1 masks with 1 - tint = 0
        np.testing.assert_allclose(albedo(overlay(1.0, -1.0)), (1, 1, 1), atol=0.01)

    def test_previous_blending_limited_to_other_layer(self):
        np.testing.assert_allclose(albedo(overlay(new=False, ints={"g_nColorOverlayMode": 2})), (1, 1, 1), atol=0.01)
        np.testing.assert_allclose(albedo(overlay(new=False)), (0.428,) * 3, atol=0.01)


if __name__ == "__main__":
    unittest.main()
