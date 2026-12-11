# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""csgo_effects (clouds, fog, dust, light shafts) and csgo_unlitgeneric cards
are unlit: they show their own color without any light, blended over or added
to what lies behind."""

import os
import tempfile
import unittest

import bpy
import numpy as np

from cs_map.importer import materials
from cs_map.source2.material import Material


class TestEffects(unittest.TestCase):
    def setUp(self):
        self.scene = sc = bpy.data.scenes.new("effects")
        sc.render.engine = "CYCLES"
        sc.cycles.samples = 1
        sc.cycles.device = "CPU"
        sc.cycles.use_denoising = False
        sc.render.resolution_x = sc.render.resolution_y = 8
        cam_data = bpy.data.cameras.new("effects cam")
        cam = bpy.data.objects.new("effects cam", cam_data)
        cam.location = (0, 0, 10)
        sc.collection.objects.link(cam)
        sc.camera = cam
        self.items = [(bpy.data.objects, cam), (bpy.data.cameras, cam_data)]
        wall = bpy.data.materials.new("effects wall")
        self.items.append((bpy.data.materials, wall))
        nt = wall.node_tree
        nt.nodes.clear()
        emit = nt.nodes.new("ShaderNodeEmission")
        emit.inputs["Color"].default_value = (0.2, 0.2, 0.2, 1.0)
        nt.links.new(emit.outputs[0], nt.nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
        self.quad("wall", -1.0, wall)

    def tearDown(self):
        bpy.data.scenes.remove(self.scene)
        for coll, item in self.items:
            coll.remove(item)

    def quad(self, name, z, mat, paint=None):
        me = bpy.data.meshes.new(name)
        me.from_pydata([(-50, -50, z), (50, -50, z), (50, 50, z), (-50, 50, z)], [], [(0, 1, 2, 3)])
        me.materials.append(mat)
        tint = me.attributes.new("Tint", "BYTE_COLOR", "FACE")
        tint.data.foreach_set("color", [1.0] * 4)
        if paint is not None:
            attr = me.color_attributes.new("Color", "FLOAT_COLOR", "POINT")
            attr.data.foreach_set("color", list(paint) * 4)
        obj = bpy.data.objects.new(name, me)
        self.scene.collection.objects.link(obj)
        self.items[:0] = [(bpy.data.objects, obj), (bpy.data.meshes, me)]
        return obj

    def look(self, ints=None, paint=None, floats=None, shader="csgo_effects", vectors=None):
        """Color of a card over the wall (0.2 grey), without lights."""
        mat = bpy.data.materials.new("effects card")
        self.items.append((bpy.data.materials, mat))
        m = Material("x", shader, {}, {"g_flColorBoost": 2.0, "g_flOpacityScale": 0.5, **(floats or {})}, vectors or {},
                     ints or {})
        materials.Builder(None, "x", mat, m, 64, {}, scale=1.0).build()
        card = self.quad("card", 0.0, mat, paint)
        self.scene.render.image_settings.file_format = "OPEN_EXR"
        path = os.path.join(tempfile.mkdtemp(), "fx.exr")
        self.scene.render.filepath = path
        bpy.ops.render.render(write_still=True, scene=self.scene.name)
        self.scene.collection.objects.unlink(card)
        img = bpy.data.images.load(path)
        try:
            return np.array(img.pixels[:], np.float32).reshape(8, 8, 4)[4, 4, :3]
        finally:
            bpy.data.images.remove(img)

    def test_blended(self):
        np.testing.assert_allclose(self.look(), 0.5 * 0.2 + 0.5 * 2.0, atol=0.02)

    def test_additive(self):
        np.testing.assert_allclose(self.look({"F_ADDITIVE_BLEND": 1}), 0.2 + 0.5 * 2.0, atol=0.02)

    def test_vertex_color_and_alpha(self):
        got = self.look(paint=(1.0, 0.5, 0.0, 0.5))
        np.testing.assert_allclose(got, [0.75 * 0.2 + 0.25 * 2.0 * c for c in (1.0, 0.5, 0.0)], atol=0.02)

    def test_opacity_clamped(self):
        np.testing.assert_allclose(self.look(floats={"g_flOpacityScale": 4.0}), 2.0, atol=0.02)

    def test_unlitgeneric(self):
        def look(mode, **kw):
            return self.look({"F_BLEND_MODE": mode, "F_VERTEX_COLOR": 1}, shader="csgo_unlitgeneric", **kw)
        np.testing.assert_allclose(look(0), 1.0, atol=0.02)
        np.testing.assert_allclose(look(1), 0.5 * 0.2 + 0.5, atol=0.02)
        np.testing.assert_allclose(look(4), 0.2 + 0.5, atol=0.02)
        np.testing.assert_allclose(look(2, paint=(1.0, 1.0, 1.0, 0.3)), 0.2, atol=0.02)
        tint = look(0, vectors={"g_vColorTint": (0.5, 1.0, 0.0, 1.0)})
        np.testing.assert_allclose(tint, (0.214, 1.0, 0.0), atol=0.02)


if __name__ == "__main__":
    unittest.main()
