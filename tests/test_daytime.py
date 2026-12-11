# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Time of day (#78): noon is the map as imported, the sun sets at 18:00,
sky and lightmaps follow, baked lamps light at night."""

import math
import unittest

import bpy
import numpy as np
from mathutils import Euler, Vector

from cs_map.importer import daytime

SIZE = 4


def towards(obj):
    return obj.matrix_world.to_quaternion() @ Vector((0.0, 0.0, 1.0))


class TestLook(unittest.TestCase):
    def test_phases(self):
        self.assertEqual([daytime.phase(h) for h in (0, 6, 12, 19, 22, 24)],
                         ["Night", "Morning", "Day", "Evening", "Night", "Night"])

    def test_noon_is_as_imported(self):
        sun, warm, sky, lightmap = daytime.look(12.0)
        self.assertAlmostEqual(sun, 1.0)
        self.assertAlmostEqual(warm, 0.0)
        np.testing.assert_allclose(sky, 1.0)
        np.testing.assert_allclose(lightmap, 1.0)

    def test_night_is_dark_and_blue(self):
        sun, _warm, sky, lightmap = daytime.look(0.0)
        self.assertEqual(sun, 0.0)
        self.assertLess(max(sky), 0.1)
        self.assertGreater(sky[2], sky[0])
        self.assertLess(max(lightmap), 0.15)

    def test_dusk_is_warm(self):
        sun, warm, sky, _ = daytime.look(18.5)
        self.assertEqual(sun, 0.0)
        self.assertGreater(warm, 0.9)
        self.assertGreater(sky[0], sky[2])

    def test_sun_path(self):
        base = Euler((math.radians(40.0), 0.0, math.radians(30.0))).to_quaternion()
        up = base @ Vector((0, 0, 1))
        noon = daytime.sun_turn(12.0, base) @ Vector((0, 0, 1))
        np.testing.assert_allclose(noon, up, atol=1e-6)
        dusk = daytime.sun_turn(18.0, base) @ Vector((0, 0, 1))
        self.assertAlmostEqual(dusk.z, 0.0, places=6)          # on the horizon
        turn = math.degrees(math.atan2(dusk.y, dusk.x) - math.atan2(up.y, up.x)) % 360.0
        self.assertAlmostEqual(turn, 90.0, places=4)            # 15 degrees an hour
        self.assertLess((daytime.sun_turn(0.0, base) @ Vector((0, 0, 1))).z, 0.0)


class TestScene(unittest.TestCase):
    def setUp(self):
        self.before = bpy.context.window.scene
        sc = self.scene = bpy.context.window.scene = bpy.data.scenes.new("daytime")
        self.sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
        self.sun["cs_map_class"] = daytime.SUN_CLASS
        self.sun.rotation_euler = (math.radians(50.0), 0.0, math.radians(20.0))
        self.sun.data.energy = 5.0
        self.lamp = bpy.data.objects.new("lamp", bpy.data.lights.new("lamp", "AREA"))
        self.lamp["cs_map_class"] = "light_rect"
        self.lamp["cs_map_specular_only"] = True
        self.lamp.data.diffuse_factor = 0.0
        self.lamp.visible_diffuse = False
        for o in (self.sun, self.lamp):
            sc.collection.objects.link(o)
        bpy.context.view_layer.update()

    def tearDown(self):
        bpy.context.window.scene = self.before
        for o in list(self.scene.objects):
            data = o.data
            bpy.data.objects.remove(o)
            bpy.data.lights.remove(data)
        bpy.data.scenes.remove(self.scene)

    def test_night_and_back(self):
        start = towards(self.sun).copy()
        day = self.scene.cs_map_daytime
        day.hour = 0.0
        day.enabled = True                              # update: applies
        self.assertEqual(self.sun.data.energy, 0.0)
        self.assertLess(towards(self.sun).z, 0.0)
        self.assertGreater(self.lamp.data.diffuse_factor, 0.8)     # the lamps take over
        self.assertTrue(self.lamp.visible_diffuse)
        self.assertGreater(min(self.scene[daytime.SKY]), 0.9)
        day.hour = 12.0
        self.assertAlmostEqual(self.sun.data.energy, 5.0, places=5)
        np.testing.assert_allclose(towards(self.sun), start, atol=1e-5)
        self.assertEqual(self.lamp.data.diffuse_factor, 0.0)
        day.hour = 19.0
        day.enabled = False                             # off: as imported
        self.assertAlmostEqual(self.sun.data.energy, 5.0, places=5)
        np.testing.assert_allclose(towards(self.sun), start, atol=1e-5)
        self.assertFalse(self.lamp.visible_diffuse)
        np.testing.assert_allclose(self.scene[daytime.SKY], 0.0, atol=1e-6)
        self.assertNotIn(daytime.BASE, self.sun)

    def test_animated(self):
        day = self.scene.cs_map_daytime
        day.enabled = True
        day.hour = 12.0
        day.keyframe_insert("hour", frame=1)
        day.hour = 0.0
        day.keyframe_insert("hour", frame=10)
        self.scene.frame_set(10)
        self.assertEqual(self.sun.data.energy, 0.0)
        self.scene.frame_set(1)
        self.assertAlmostEqual(self.sun.data.energy, 5.0, places=5)


class TestSky(unittest.TestCase):
    """The World backgrounds read the sky factor from the scene."""

    def test_sky_dims(self):
        before = bpy.context.window.scene
        sc = bpy.context.window.scene = bpy.data.scenes.new("sky")
        try:
            sc.render.engine = "CYCLES"
            sc.cycles.samples = 1
            sc.cycles.device = "CPU"
            sc.render.resolution_x = sc.render.resolution_y = SIZE
            sc.view_settings.view_transform = "Raw"
            cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
            sc.collection.objects.link(cam)
            sc.camera = cam
            world = sc.world = bpy.data.worlds.new("sky")
            world.use_nodes = True
            bg = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
            bg.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
            bg.inputs["Strength"].default_value = 1.0
            daytime.sky_factor(world.node_tree)

            def mean():
                sc.render.filepath = bpy.app.tempdir + "sky.exr"
                sc.render.image_settings.file_format = "OPEN_EXR"
                bpy.ops.render.render(write_still=True)
                img = bpy.data.images.load(sc.render.filepath)
                px = np.array(img.pixels[:]).reshape(-1, 4)[:, :3].mean(0)
                bpy.data.images.remove(img)
                return px

            full = mean()                                             # no factor: as imported
            self.assertGreater(full.min(), 0.9)
            sc[daytime.SKY] = [0.9, 0.8, 0.5]
            np.testing.assert_allclose(mean() / full, (0.1, 0.2, 0.5), rtol=0.12)
        finally:
            bpy.context.window.scene = before
            for o in list(sc.objects):
                bpy.data.objects.remove(o)
            bpy.data.worlds.remove(sc.world)
            bpy.data.scenes.remove(sc)


if __name__ == "__main__":
    unittest.main()
