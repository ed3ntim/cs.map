# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""csgo_effects depth feather: a card fades out where scene geometry lies
just behind it (Cycles ray cast from the card along the view)."""

import os
import tempfile
import unittest

import bpy
import numpy as np

from cs_map.importer import materials
from cs_map.source2.material import Material


class TestDepthFeather(unittest.TestCase):
    def setUp(self):
        self.scene = bpy.data.scenes.new("feather")
        sc = self.scene
        sc.render.engine = "CYCLES"
        sc.cycles.samples = 1
        sc.cycles.device = "CPU"
        sc.cycles.use_denoising = False
        sc.render.resolution_x = sc.render.resolution_y = 8
        sc.view_settings.view_transform = "Standard"
        self.cam_data = bpy.data.cameras.new("feather cam")
        self.cam = bpy.data.objects.new("feather cam", self.cam_data)
        self.cam.location = (0, 0, 100)
        sc.collection.objects.link(self.cam)
        sc.camera = self.cam
        self.items = [(bpy.data.objects, self.cam), (bpy.data.cameras, self.cam_data)]
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        bpy.data.scenes.remove(self.scene)
        for coll, item in self.items:
            coll.remove(item)

    def quad(self, name, z, mat):
        me = bpy.data.meshes.new(name)
        me.from_pydata([(-50, -50, z), (50, -50, z), (50, 50, z), (-50, 50, z)], [], [(0, 1, 2, 3)])
        me.materials.append(mat)
        obj = bpy.data.objects.new(name, me)
        self.scene.collection.objects.link(obj)
        self.items[:0] = [(bpy.data.objects, obj), (bpy.data.meshes, me)]
        return obj

    def card_material(self):
        """Emission showing the feather value of an 80 unit feather."""
        mat = bpy.data.materials.new("feather card")
        self.items.append((bpy.data.materials, mat))
        m = Material("x", "csgo_effects", {}, {"g_flFeatherDistance": 80.0}, {}, {"F_DEPTH_FEATHER": 1})
        b = materials.Builder(None, "x", mat, m, 64, {}, scale=1.0)
        nt = mat.node_tree
        nt.nodes.clear()
        value = b.depth_feather(80.0)
        emit = nt.nodes.new("ShaderNodeEmission")
        nt.links.new(value, emit.inputs["Color"])
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(emit.outputs[0], out.inputs["Surface"])
        return mat

    def render(self):
        self.scene.render.image_settings.file_format = "OPEN_EXR"
        path = os.path.join(self.tmp, "feather.exr")
        self.scene.render.filepath = path
        bpy.ops.render.render(write_still=True, scene=self.scene.name)
        img = bpy.data.images.load(path)
        try:
            return np.array(img.pixels[:], np.float32).reshape(8, 8, 4)[4, 4, 0]
        finally:
            bpy.data.images.remove(img)

    def test_feather(self):
        self.quad("card", 0.0, self.card_material())
        self.assertAlmostEqual(self.render(), 1.0, places=2)        # nothing behind the card
        wall_mat = bpy.data.materials.new("feather wall")
        self.items.append((bpy.data.materials, wall_mat))
        wall = self.quad("wall", -20.0, wall_mat)
        self.assertAlmostEqual(self.render(), 0.25, places=2)       # 20 of 80 units
        wall.location.z = -200.0
        self.assertAlmostEqual(self.render(), 1.0, places=2)        # beyond the feather


if __name__ == "__main__":
    unittest.main()
