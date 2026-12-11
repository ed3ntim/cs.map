# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Overlays (decals) are lifted off the coplanar surface below, whatever
shader they use, so ray tracers do not skip the surface behind them."""

import types
import unittest

import bpy

from cs_map.importer import materials
from cs_map.importer.scene import OVERLAY_OFFSET, OVERLAY_STEP, MapImporter
from cs_map.source2 import world
from cs_map.source2.material import Material


def _mat(shader, ints=None):
    return Material("x", shader, {}, {}, {}, ints or {})


class TestIsOverlay(unittest.TestCase):
    def test_static_overlay(self):
        self.assertTrue(materials.is_overlay(_mat("csgo_static_overlay")))

    def test_flag_on_any_shader(self):
        self.assertTrue(materials.is_overlay(_mat("csgo_lightmappedgeneric", {"F_OVERLAY": 1})))
        self.assertTrue(materials.is_overlay(_mat("csgo_environment", {"F_OVERLAY": 1})))

    def test_plain_surface(self):
        self.assertFalse(materials.is_overlay(_mat("csgo_lightmappedgeneric")))
        self.assertFalse(materials.is_overlay(_mat("csgo_environment", {"F_OVERLAY": 0})))


class TestOffset(unittest.TestCase):
    def _plane(self, overlay, x=0.0):
        me = bpy.data.meshes.new("ov plane")
        me.from_pydata([(x, 0, 0), (x + 1, 0, 0), (x + 1, 1, 0), (x, 1, 0)], [], [(0, 1, 2, 3)])
        attr = me.attributes.new("custom_normal", "FLOAT_VECTOR", "POINT")
        for d in attr.data:
            d.vector = (0, 0, 1)
        mat = bpy.data.materials.new("ov mat")
        mat["cs_map_overlay"] = overlay
        me.materials.append(mat)
        return me, mat

    def test_only_overlays_move(self):
        scale = 0.0254
        ov, ov_mat = self._plane(True)
        base, base_mat = self._plane(False)
        try:
            imp = types.SimpleNamespace(meshes=[ov, base], scale=scale)
            MapImporter._offset_overlays(imp)
            self.assertAlmostEqual(ov.vertices[0].co.z, OVERLAY_OFFSET * scale, places=6)
            self.assertEqual(base.vertices[0].co.z, 0.0)
        finally:
            for me, mat in ((ov, ov_mat), (base, base_mat)):
                bpy.data.meshes.remove(me)
                bpy.data.materials.remove(mat)

    def test_game_draw_order(self):
        # three decals on one spot, built in the wrong order: the game draws
        # by render order, then scene object; a lone one stays at the bottom
        scale = 0.0254
        root = bpy.data.collections.new("ov root")
        made = []
        try:
            for order, x in (((0, 0, 9), 0.0), ((0, 0, 3), 0.2), ((1, 0, 1), 0.4), ((0, 0, 5), 50.0)):
                me, mat = self._plane(True, x)
                obj = bpy.data.objects.new("ov", me)
                obj[world.OVERLAY_ORDER] = list(order)
                root.objects.link(obj)
                made.append((obj, me, mat))
            imp = types.SimpleNamespace(meshes=[m for _o, m, _t in made], scale=scale, root=root)
            MapImporter._offset_overlays(imp)
            z = [round((me.vertices[0].co.z / scale - OVERLAY_OFFSET) / OVERLAY_STEP) for _o, me, _t in made]
            self.assertEqual(z, [1, 0, 2, 0])
            self.assertEqual(imp.overlay_layers, 3)
        finally:
            for obj, me, mat in made:
                bpy.data.objects.remove(obj)
                bpy.data.meshes.remove(me)
                bpy.data.materials.remove(mat)
            bpy.data.collections.remove(root)


if __name__ == "__main__":
    unittest.main()
