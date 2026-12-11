# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Foliage in the wind: which game materials move, and by how much."""

import os
import tempfile
import unittest

import bpy
import numpy as np

from cs_map.importer import wind
from cs_map.source2.material import Material

SIZE = 192


def foliage(ints, floats=None, vectors=None, shader="csgo_foliage"):
    return Material("f.vmat", shader, {}, floats or {}, vectors or {}, ints)


SWAY = foliage({"F_VERTEX_ANIMATION": 1})
CLOTH = foliage({"F_VERTEX_ANIMATION": 2}, {"g_flNoise1Strength": 20.0},
                {"g_vNoise1Scale": [1.0, 1.0, 1.0, 0.0], "g_vNoise1Speed": [0.1, 0.1, 0.1, 0.0]})
TREE = foliage({"F_FOLIAGE_ANIMATION": 1}, {"g_flTrunkDeflection": 0.2})


class TestWindMaterials(unittest.TestCase):
    def test_moving_kinds(self):
        for m, group in ((SWAY, wind.SWAY), (CLOTH, wind.NOISE), (TREE, wind.TRUNK)):
            self.assertEqual(wind.displacement(m)[0].name, group)

    def test_still_ones(self):
        for m in (foliage({}), foliage({"F_VERTEX_ANIMATION": 1}, shader="csgo_complex"),
                  foliage({"F_VERTEX_ANIMATION": 2}), foliage({"F_FOLIAGE_ANIMATION": 1}),
                  foliage({"F_VERTEX_ANIMATION": 1}, {"g_flSwayAmount": 0.0, "g_flFlutterAmount": 0.0})):
            self.assertIsNone(wind.displacement(m))


class TestWindMotion(unittest.TestCase):
    """Renders an upright, emissive card from the side."""

    def setUp(self):
        # the active scene: rendering another one starts it at frame 1
        self.before = bpy.context.window.scene
        self.scene = bpy.context.window.scene = bpy.data.scenes.new("wind")
        self.scene.render.engine = "CYCLES"
        self.scene.cycles.samples = 1
        self.scene.cycles.device = "CPU"
        self.scene.render.resolution_x = self.scene.render.resolution_y = SIZE
        self.scene.view_settings.view_transform = "Raw"
        self.scene.world = bpy.data.worlds.new("wind")
        self.scene.world.color = (0, 0, 0)
        cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
        cam.data.type, cam.data.ortho_scale = "ORTHO", 12.0
        cam.location, cam.rotation_euler = (0, -20, 4), (np.pi / 2, 0, 0)
        self.scene.collection.objects.link(cam)
        self.scene.camera = cam

    def tearDown(self):
        bpy.context.window.scene = self.before
        bpy.data.scenes.remove(self.scene)

    def card(self, m, paint):
        n = 9
        xs, zs = np.meshgrid(np.linspace(-2, 2, n), np.linspace(0, 8, n))
        verts = np.stack((xs.ravel(), np.zeros(n * n), zs.ravel()), 1)
        quads = [(r * n + c, r * n + c + 1, (r + 1) * n + c + 1, (r + 1) * n + c)
                 for r in range(n - 1) for c in range(n - 1)]
        me = bpy.data.meshes.new("card")
        me.from_pydata(verts.tolist(), [], quads)
        attr = me.color_attributes.new("Color", "FLOAT_COLOR", "POINT")
        attr.data.foreach_set("color", np.full(n * n * 4, paint, np.float32))
        mat = bpy.data.materials.new("card")
        mat.use_nodes = True
        nodes, links = mat.node_tree.nodes, mat.node_tree.links
        nodes.clear()
        out = nodes.new("ShaderNodeOutputMaterial")
        links.new(nodes.new("ShaderNodeEmission").outputs[0], out.inputs["Surface"])
        wind.apply(mat, m, out, 0.0254)
        me.materials.append(mat)
        self.scene.collection.objects.link(bpy.data.objects.new("card", me))

    def image(self, frame, fps=24):
        self.scene.render.fps = fps
        self.scene.frame_set(frame)
        path = os.path.join(tempfile.mkdtemp(), "wind.png")
        self.scene.render.filepath = path
        bpy.ops.render.render(write_still=True)
        img = bpy.data.images.load(path)
        a = np.array(img.pixels).reshape(SIZE, SIZE, 4)[..., 0] > 0.5
        bpy.data.images.remove(img)
        return a

    def test_painted_parts_move(self):
        for m in (SWAY, CLOTH, TREE):
            with self.subTest(m.ints):
                self.card(m, 1.0)
                self.assertGreater((self.image(1) != self.image(40)).sum(), 20)
                for o in [o for o in self.scene.objects if o.type == "MESH"]:
                    bpy.data.objects.remove(o)

    def test_unpainted_parts_stay(self):
        self.card(SWAY, 0.0)
        self.assertLess((self.image(1) != self.image(40)).sum(), 5)

    def test_speed_follows_the_frame_rate(self):
        self.card(SWAY, 1.0)
        self.assertLess((self.image(24, 24) != self.image(60, 60)).sum(), 5)


if __name__ == "__main__":
    unittest.main()
