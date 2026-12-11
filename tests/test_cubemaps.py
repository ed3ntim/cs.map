# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Reflection cubemaps: probe entities, atlas layout, the choice per
object and metal seen in reflections (Cycles)."""

import unittest

import bpy
import numpy as np
from mathutils import Matrix

from cs_map import utils
from cs_map.importer import cubemaps
from cs_map.source2 import probes

SIZE = 16


def volume(origin, lo, hi, index, angles=(0.0, 0.0, 0.0)):
    return {"classname": "env_combined_light_probe_volume", "origin": list(origin), "box_mins": list(lo),
            "box_maxs": list(hi), "angles": list(angles), "array_index": index,
            "cubemaptexture": "maps/x/cubemaps/env_cubemap_array.vtex"}


class TestProbes(unittest.TestCase):
    def test_texture_and_slice(self):
        c = probes.cubemaps([volume((0, 0, 0), (-10, -10, -10), (10, 10, 10), 7)])[0]
        self.assertEqual((c.texture, c.index), ("maps/x/cubemaps/env_cubemap_array.vtex", 7))
        plain = probes.cubemaps([{"classname": "env_cubemap", "origin": [0, 0, 0], "influenceradius": 5}])[0]
        self.assertEqual((plain.texture, plain.index), (None, 0))

    def test_contains_turned_box(self):
        c = probes.cubemaps([volume((100, 0, 0), (-50, -5, -5), (50, 5, 5), 0, angles=(0.0, 90.0, 0.0))])[0]
        self.assertTrue(c.contains((100, 40, 0)))       # the long side runs along y now
        self.assertFalse(c.contains((140, 0, 0)))
        sphere = probes.Cubemap((0, 0, 0), 10.0)
        self.assertTrue(sphere.contains((0, 9, 0)))
        self.assertFalse(sphere.contains((0, 11, 0)))

    def test_pick(self):
        cubes = probes.cubemaps([volume((0, 0, 0), (-100, -100, -100), (100, 100, 100), 0),
                                 volume((50, 0, 0), (-10, -10, -10), (10, 10, 10), 1),
                                 volume((1000, 0, 0), (-10, -10, -10), (10, 10, 10), 2)])
        self.assertEqual(cubemaps.pick(cubes, (52, 0, 0)), 1)      # the smallest box around it
        self.assertEqual(cubemaps.pick(cubes, (-50, 0, 0)), 0)
        self.assertEqual(cubemaps.pick(cubes, (900, 0, 0)), 2)     # outside all: the nearest

    def test_assign(self):
        cubes = probes.cubemaps([volume((0, 0, 0), (-100, -100, -100), (100, 100, 100), 0),
                                 volume((50, 0, 0), (-10, -10, -10), (10, 10, 10), 1)])
        me = bpy.data.meshes.new("strip")
        me.from_pydata([(0.0, -0.1, 0), (0.1, -0.1, 0), (0.1, 0.1, 0), (0.0, 0.1, 0),
                        (0.45, -0.1, 0), (0.55, -0.1, 0), (0.55, 0.1, 0), (0.45, 0.1, 0)], [],
                       [(0, 1, 2, 3), (4, 5, 6, 7)])
        one = bpy.data.objects.new("one", me)
        two = None
        try:
            # a mesh of one object: per face, Blender units at scale 0.01
            cubemaps.assign([one], cubes, [5, 9], 0.01)
            values = [d.value for d in me.attributes[cubemaps.OBJECT_INDEX].data]
            self.assertEqual(values, [6.0, 10.0])
            # shared: per object, at the middle of its bounds
            me.attributes.remove(me.attributes[cubemaps.OBJECT_INDEX])
            two = bpy.data.objects.new("two", me)
            two.matrix_world = Matrix.Translation((0.25, 0.0, 0.0))
            cubemaps.assign([two], cubes, [5, 9], 0.01)
            self.assertEqual(two[cubemaps.OBJECT_INDEX], 10.0)      # middle at 0.525: tile 9, + 1
            self.assertNotIn(cubemaps.OBJECT_INDEX, me.attributes)
        finally:
            for obj in (one, two):
                if obj is not None:
                    bpy.data.objects.remove(obj)
            bpy.data.meshes.remove(me)


class TestAtlas(unittest.TestCase):
    def test_layout(self):
        self.assertEqual(cubemaps.grid(1), (1, 1))
        self.assertEqual(cubemaps.grid(93), (10, 10))
        self.assertEqual(cubemaps.grid(10), (4, 3))
        faces = np.ones((6, 4, 4, 3), np.float32)
        tile = cubemaps.tile_rgb(faces, 16)
        pad = cubemaps.PAD
        self.assertEqual(tile.shape, (8 + 2 * pad, 16 + 2 * pad, 3))
        tiles = [tile * (i + 1) for i in range(5)]
        atlas = cubemaps.build_atlas(tiles, 16)
        cols, rows = cubemaps.grid(5)
        tw, th = 16 + 2 * pad, 8 + 2 * pad
        self.assertEqual(atlas.shape, (rows * th, cols * tw, 3))
        # tile 4: row 1 (bottom up), column 1
        self.assertTrue(np.all(atlas[th:2 * th, tw:2 * tw] == 5.0))


def metal(name, color=(0.8, 0.8, 0.8, 1.0)):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    b = mat.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = color
    b.inputs["Metallic"].default_value = 1.0
    b.inputs["Roughness"].default_value = 0.0
    return mat


class TestMetalInReflections(unittest.TestCase):
    """Two mirror plates facing each other, the camera looking at the
    lower one: without the cubemap the reflections run out of bounces,
    black; with it the chain ends in the second mirror image, which
    shines with its cubemap."""

    def setUp(self):
        self.before = bpy.context.window.scene
        sc = self.scene = bpy.context.window.scene = bpy.data.scenes.new("cubemaps")
        sc.render.engine = "CYCLES"
        sc.cycles.samples = 2
        sc.cycles.device = "CPU"
        sc.cycles.use_denoising = False
        sc.render.resolution_x = sc.render.resolution_y = SIZE
        sc.view_settings.view_transform = "Raw"
        sc.world = bpy.data.worlds.new("cubemaps")
        sc.world.color = (0, 0, 0)
        cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
        cam.data.type, cam.data.ortho_scale = "ORTHO", 1.0
        cam.location = (0, 0, 3)
        self.plates = []
        for z in (0.0, 5.0):
            me = bpy.data.meshes.new("plate")
            me.from_pydata([(-9, -9, z), (9, -9, z), (9, 9, z), (-9, 9, z)], [], [(0, 1, 2, 3)])
            self.plates.append(bpy.data.objects.new("plate", me))
        for o in (cam, *self.plates):
            sc.collection.objects.link(o)
        sc.camera = cam
        # two tiles: red and green
        self.images = []
        for _mip, w in cubemaps.LEVELS:
            tl = [cubemaps.tile_rgb(np.full((6, 4, 4, 3), c, np.float32), w) for c in ((1, 0, 0), (0, 1, 0))]
            px = cubemaps.build_atlas(tl, w)
            img = bpy.data.images.new("atlas", px.shape[1], px.shape[0], float_buffer=True)
            img.colorspace_settings.name = "Non-Color"      # before the pixels: it reloads the image
            img.pixels.foreach_set(np.concatenate([px, np.ones(px.shape[:2] + (1,), np.float32)], -1).ravel())
            img.pack()
            self.images.append(img)
        self.group = cubemaps.reflection_group(self.images, 2)

    def tearDown(self):
        bpy.context.window.scene = self.before
        for o in list(self.scene.objects):
            bpy.data.objects.remove(o)
        bpy.data.scenes.remove(self.scene)
        for img in self.images:
            bpy.data.images.remove(img)
        bpy.data.node_groups.remove(self.group)

    def render(self, mat):
        for p in self.plates:
            p.data.materials.clear()
            p.data.materials.append(mat)
        self.scene.render.filepath = bpy.app.tempdir + "cubemaps.exr"
        self.scene.render.image_settings.file_format = "OPEN_EXR"
        bpy.ops.render.render(write_still=True)
        img = bpy.data.images.load(self.scene.render.filepath)
        px = np.array(img.pixels[:]).reshape(SIZE, SIZE, 4)[..., :3]
        bpy.data.images.remove(img)
        return px.reshape(-1, 3).mean(0)

    def test_reflected_metal_shines(self):
        plain, lit = metal("plain"), metal("lit")
        try:
            self.assertTrue(cubemaps.add_reflection(lit, self.group))
            self.assertFalse(cubemaps.add_reflection(lit, self.group))      # once
            self.assertLess(self.render(plain).max(), 0.01)
            # camera -> lower plate -> upper plate (first mirror image:
            # still mirrors) -> lower plate again, which shines with its
            # cubemap: albedo 0.8 x 0.8 x 0.8 x green
            self.plates[0][cubemaps.OBJECT_INDEX] = 2.0          # tile 1
            self.plates[1][cubemaps.OBJECT_INDEX] = 1.0          # tile 0, never shines
            r, g, b = self.render(lit)
            self.assertAlmostEqual(g, 0.8 ** 3, delta=0.06)
            self.assertLess(max(r, b), 0.05)
            self.plates[0][cubemaps.OBJECT_INDEX] = 1.0
            r, g, b = self.render(lit)
            self.assertAlmostEqual(r, 0.8 ** 3, delta=0.06)
            self.assertLess(g, 0.05)
            self.assertEqual(lit.cycles.emission_sampling, "NONE")
            # objects without a cubemap mirror as before
            for p in self.plates:
                p[cubemaps.OBJECT_INDEX] = 0.0
            self.assertLess(self.render(lit).max(), 0.01)
        finally:
            for mat in (plain, lit):
                bpy.data.materials.remove(mat)

    def test_non_metal_unchanged(self):
        mat = metal("stone")
        mat.node_tree.nodes["Principled BSDF"].inputs["Metallic"].default_value = 0.0
        try:
            self.assertFalse(cubemaps.add_reflection(mat, self.group))
        finally:
            bpy.data.materials.remove(mat)


class TestNukeCubemaps(unittest.TestCase):
    def test_nuke_atlas(self):
        g = utils.open_game()
        if g is None or "de_nuke" not in g.maps():
            self.skipTest("de_nuke not installed")
        from cs_map.source2 import entities, world
        w, _ = world.world_placements(g, "de_nuke")
        cubes = [c for c in probes.cubemaps(entities.entities(g, "de_nuke", w)) if c.texture]
        self.assertGreater(len(cubes), 50)
        sources = sorted({(c.texture, c.index) for c in cubes})
        paths = cubemaps.atlas_files(g, "de_nuke", sources)
        img = bpy.data.images.load(paths[0])
        try:
            cols, rows = cubemaps.grid(len(sources))
            width = cubemaps.LEVELS[0][1]
            self.assertEqual(tuple(img.size), (cols * (width + 2 * cubemaps.PAD),
                                               rows * (width // 2 + 2 * cubemaps.PAD)))
            px = np.empty(img.size[0] * img.size[1] * 4, np.float32)
            img.pixels.foreach_get(px)
            self.assertGreater(float(px.reshape(-1, 4)[:, :3].mean()), 0.05)    # light, not black
        finally:
            bpy.data.images.remove(img)


if __name__ == "__main__":
    unittest.main()
