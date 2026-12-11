# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Baked lights add only soft highlights in the game: water, a mirror in
Blender, must not show their shape (#51)."""

import unittest

import bpy
import numpy as np

from cs_map.importer import lighting, water

SIZE = 8


def plate(name, z, mat):
    me = bpy.data.meshes.new(name)
    me.from_pydata([(-3, -3, z), (3, -3, z), (3, 3, z), (-3, 3, z)], [], [(0, 1, 2, 3)])
    me.materials.append(mat)
    return bpy.data.objects.new(name, me)


class TestHighlightsOnWater(unittest.TestCase):
    def setUp(self):
        self.before = bpy.context.window.scene
        sc = self.scene = bpy.context.window.scene = bpy.data.scenes.new("highlights")
        sc.render.engine = "CYCLES"
        sc.cycles.samples = 4
        sc.cycles.device = "CPU"
        sc.cycles.use_denoising = False
        sc.render.resolution_x = sc.render.resolution_y = SIZE
        sc.view_settings.view_transform = "Raw"
        sc.world = bpy.data.worlds.new("highlights")
        sc.world.color = (0, 0, 0)
        cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
        cam.data.type, cam.data.ortho_scale = "ORTHO", 1.0
        cam.location = (0, 0, 5)
        sc.camera = cam
        self.mat = bpy.data.materials.new("water")
        self.mat.use_nodes = True
        b = self.mat.node_tree.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = (1, 1, 1, 1)
        b.inputs["Metallic"].default_value = 1.0
        b.inputs["Roughness"].default_value = 0.0
        self.mat["cs_map_shader"] = water.SHADER
        self.water = plate("water", 0.0, self.mat)
        lamp = bpy.data.lights.new("lamp", "AREA")
        lamp.size, lamp.energy = 4.0, 200.0
        lamp.diffuse_factor = 0.0
        self.lamp = bpy.data.objects.new("lamp", lamp)
        self.lamp.location = (0, 0, 2)          # facing down onto the water
        self.lamp.visible_camera = False
        self.lamp.visible_diffuse = False
        for o in (cam, self.water, self.lamp):
            sc.collection.objects.link(o)

    def tearDown(self):
        bpy.context.window.scene = self.before
        for o in list(self.scene.objects):
            bpy.data.objects.remove(o)
        bpy.data.scenes.remove(self.scene)
        bpy.data.materials.remove(self.mat)
        col = bpy.data.collections.get(lighting.MIRRORS)
        if col is not None:
            bpy.data.collections.remove(col)

    def render(self):
        self.scene.render.filepath = bpy.app.tempdir + "highlights.exr"
        self.scene.render.image_settings.file_format = "OPEN_EXR"
        bpy.ops.render.render(write_still=True)
        img = bpy.data.images.load(self.scene.render.filepath)
        px = np.array(img.pixels[:]).reshape(SIZE, SIZE, 4)[..., :3]
        bpy.data.images.remove(img)
        return float(px.mean())

    def test_no_lamp_shape_in_water(self):
        self.assertGreater(self.render(), 0.5)          # the lamp in the mirror
        n = lighting.keep_highlights_off([self.lamp], self.scene.objects, lambda o: water.is_water(o.data))
        self.assertEqual(n, 1)
        self.assertLess(self.render(), 0.1)           # only the world (0.05)

    def test_other_surfaces_keep_highlights(self):
        stone = plate("stone", -1.0, self.mat)
        stone.data.materials[0] = bpy.data.materials.new("stone")
        try:
            lighting.keep_highlights_off([self.lamp], [self.water, stone], lambda o: water.is_water(o.data))
            col = self.lamp.light_linking.receiver_collection
            self.assertEqual([o.name for o in col.objects], ["water"])
            self.assertEqual([i.light_linking.link_state for i in col.collection_objects], ["EXCLUDE"])
        finally:
            m = stone.data.materials[0]
            bpy.data.objects.remove(stone)
            bpy.data.materials.remove(m)

    def test_housing_lamps_untouched(self):
        own = bpy.data.collections.new("housing")
        self.lamp.light_linking.receiver_collection = own
        try:
            self.assertEqual(lighting.keep_highlights_off([self.lamp], [self.water],
                                                          lambda o: water.is_water(o.data)), 0)
            self.assertEqual(self.lamp.light_linking.receiver_collection, own)
        finally:
            self.lamp.light_linking.receiver_collection = None
            bpy.data.collections.remove(own)


if __name__ == "__main__":
    unittest.main()
