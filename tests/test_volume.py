# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Irradiance volume over the map for EEVEE (relit)."""

import unittest

import bpy
import numpy as np

from cs_map.importer import volume


class TestBox(unittest.TestCase):
    def test_outliers_stay_outside(self):
        pts = np.random.default_rng(0).uniform(-10, 10, (5000, 3))
        pts[:5] = 5000.0
        center, size = volume.bounds(pts)
        np.testing.assert_allclose(center, 0.0, atol=1.0)
        self.assertTrue((size < 21).all())

    def test_resolution_within_the_budget(self):
        for size in ((193, 89, 36), (10, 10, 10), (2000, 2000, 1), (5000, 2, 2)):
            res = volume.resolution(size)
            self.assertLessEqual(np.prod(res), volume.SAMPLES * 1.1)
            self.assertTrue(all(volume.MIN_RESOLUTION <= r <= volume.MAX_RESOLUTION for r in res))
        x, y, z = volume.resolution((193, 89, 36))
        self.assertAlmostEqual(193 / x, 36 / z, delta=0.3)       # about cubic cells


class TestVolume(unittest.TestCase):
    def test_covers_the_objects_and_keeps_the_engine(self):
        me = bpy.data.meshes.new("volume test")
        me.from_pydata([(x, y, z) for x in (-4, 4) for y in (-2, 2) for z in (0, 3)], [],
                       [(0, 1, 3, 2), (4, 6, 7, 5), (0, 2, 6, 4)])
        room = bpy.data.objects.new("volume test", me)
        room.location = (100, 0, 0)
        scene = bpy.context.scene
        scene.collection.objects.link(room)
        engine = scene.render.engine
        scene.render.engine = "CYCLES"
        obj = None
        try:
            obj = volume.add([room], scene.collection)
            np.testing.assert_allclose(obj.location, (100, 0, 1.5), atol=0.2)
            np.testing.assert_allclose(obj.scale, (4, 2, 1.5), atol=0.2)
            volume.bake(bpy.context, obj)
            self.assertEqual(scene.render.engine, "CYCLES")
        finally:
            scene.render.engine = engine
            if obj is not None:
                bpy.data.lightprobes.remove(obj.data)
            bpy.data.meshes.remove(me)

    def test_nothing_to_cover(self):
        self.assertIsNone(volume.add([], bpy.context.scene.collection))


if __name__ == "__main__":
    unittest.main()
