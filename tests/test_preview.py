# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Fast viewport: the light copy of a map and the way back."""

import unittest
from unittest import mock

import bpy
import numpy as np

from cs_map.importer import preview


class TestLight(unittest.TestCase):
    def test_ambient_cube(self):
        cube = np.arange(18, dtype=np.float32).reshape(1, 6, 3)
        up, down = np.array([[0, 0, 1]], np.float32), np.array([[0, 0, -1]], np.float32)
        np.testing.assert_allclose(preview.ambient(up, cube)[0], cube[0, 2])
        np.testing.assert_allclose(preview.ambient(down, cube)[0], cube[0, 5])


class TestSwitch(unittest.TestCase):
    def setUp(self):
        self.scene = bpy.context.scene
        self.root = bpy.data.collections.new("test_map")
        self.root["cs_map_map"] = "test_map"
        self.scene.collection.children.link(self.root)
        self.mat = bpy.data.materials.new("wall")
        self.mat.use_nodes = True
        self.mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.2, 0.4, 0.6, 1.0)
        self.nodes = len(self.mat.node_tree.nodes)
        for k in range(3):
            me = bpy.data.meshes.new("wall")
            me.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2), (0, 2, 3)])
            me.materials.append(self.mat)
            tint = me.attributes.new("Tint", "BYTE_COLOR", "FACE")
            tint.data.foreach_set("color", np.ones(8, np.float32))
            obj = bpy.data.objects.new("wall", me)
            obj.location.x = 10.0 * k
            self.root.objects.link(obj)
        obj.color = (0.5, 1.0, 1.0, 1.0)
        patch = mock.patch.object(preview, "light_maps", return_value=None)
        patch.start()
        self.addCleanup(patch.stop)

    def tearDown(self):
        preview.remove(self.root)
        for obj in list(self.root.objects):
            bpy.data.meshes.remove(obj.data)
        bpy.data.collections.remove(self.root)
        bpy.data.materials.remove(self.mat)

    def _walls(self, col):
        return [o for o in col.objects if not o.name.startswith("Sky")]

    def test_joined_by_material(self):
        wall, = self._walls(preview.build(bpy.context, self.root))
        me = wall.data
        self.assertEqual((len(me.polygons), len(me.vertices)), (6, 12))
        self.assertEqual(max(v.co.x for v in me.vertices), 21.0)        # world space
        tint = me.attributes["Tint"].data
        self.assertAlmostEqual(tint[0].color[0], 1.0, places=2)
        self.assertAlmostEqual(tint[5].color[0], 0.5 ** 2.2, places=2)  # object color, as the materials read it

    def test_render_is_untouched(self):
        col = preview.build(bpy.context, self.root)
        self.assertTrue(col.hide_render and self.root.hide_viewport)
        self.assertFalse(self.root.hide_render)
        self.assertEqual(len(self.mat.node_tree.nodes), self.nodes)
        kinds = {n.bl_idname for n in self._walls(col)[0].data.materials[0].node_tree.nodes}
        self.assertIn("ShaderNodeEmission", kinds)
        self.assertNotIn("ShaderNodeBsdfPrincipled", kinds)

    def test_original_meshes_are_not_read(self):
        # reading attributes of a mesh detaches them from the evaluated data, renders get wrong UVs
        originals, read = {o.data for o in self.root.objects}, []
        arrays = preview._arrays
        with mock.patch.object(preview, "_arrays", side_effect=lambda me: (read.append(me in originals), arrays(me))[1]):
            preview.build(bpy.context, self.root)
        self.assertEqual(read, [False] * 3)

    def test_back(self):
        before = len(bpy.data.meshes), len(bpy.data.materials), len(bpy.data.objects)
        preview.build(bpy.context, self.root)
        self.assertTrue(preview.active(self.scene))
        preview.remove(self.root)
        self.assertFalse(preview.active(self.scene) or self.root.hide_viewport)
        self.assertEqual((len(bpy.data.meshes), len(bpy.data.materials), len(bpy.data.objects)), before)

    def test_large_meshes_are_cut(self):
        with mock.patch.object(preview, "CELL_FACES", 1), mock.patch.object(preview, "CELL", 10.0), \
                mock.patch.object(preview, "_unit", return_value=1.0):
            walls = self._walls(preview.build(bpy.context, self.root))
        self.assertEqual(sorted(len(o.data.polygons) for o in walls), [2, 2, 2])


if __name__ == "__main__":
    unittest.main()
