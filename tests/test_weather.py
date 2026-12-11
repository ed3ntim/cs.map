# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Rain objects: node group, animation over the scene time, map import."""

import struct
import types
import unittest

import bpy
import numpy as np

from cs_map import utils
from cs_map.importer import weather
from cs_map.importer.scene import MapImporter
from cs_map.source2 import particles as P
from cs_map.source2 import vtex

from test_particles import EDGE, SPLASH_SPRITE


def _instances(obj):
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    out = []
    for inst in dg.object_instances:
        if inst.is_instance and inst.parent and inst.parent.original.name == obj.name:
            out.append(list(inst.matrix_world.translation))
    return np.array(out)


class TestRainObject(unittest.TestCase):
    def setUp(self):
        self.col = bpy.data.collections.new("rain test")
        bpy.context.scene.collection.children.link(self.col)

    def tearDown(self):
        for o in list(self.col.objects):
            me = o.data
            bpy.data.objects.remove(o)
            bpy.data.meshes.remove(me)
        bpy.data.collections.remove(self.col)
        bpy.context.scene.frame_set(1)

    def test_drops_fall_and_loop(self):
        spec = P.parse(EDGE, "particles/rain_fx/test.vpcf")
        ent = {"origin": [100, 0, 500], "angles": [0, 90, 0]}
        obj = weather.emitter_object("Rain test", spec, ent, 0.0254, self.col)
        self.assertEqual(len(obj.data.vertices), spec.count)
        self.assertAlmostEqual(obj.matrix_world.translation.z, 500 * 0.0254, places=4)
        sc = bpy.context.scene
        fps = sc.render.fps / sc.render.fps_base
        sc.frame_set(1)
        a = _instances(obj)
        self.assertEqual(len(a), spec.count)
        sc.frame_set(2)
        b = _instances(obj)
        moved = a[:, 2] - b[:, 2]
        # most drops fall between two frames (a few wrap to the top)
        self.assertGreater((moved > 0).mean(), 0.9)
        # the loop: one lifetime later the same picture
        sc.frame_set(1 + int(round(2.0 * fps)))
        c = _instances(obj)
        self.assertTrue(np.allclose(a, c, atol=1e-3))
        # all below the emitter top (box z 0..-20 units), above the fall
        top = (500 + 1e-3) * 0.0254
        self.assertTrue((a[:, 2] <= top).all())

    def test_short_drops_respawn_elsewhere(self):
        from test_particles import VOLUME
        spec = P.parse(VOLUME, "particles/rain_fx/test.vpcf")
        obj = weather.emitter_object("Rain volume", spec, {"origin": [0, 0, 0]}, 1.0, self.col)
        self.assertEqual(len(obj.data.vertices), spec.count * spec.slots)
        sc = bpy.context.scene
        fps, base = sc.render.fps, sc.render.fps_base
        sc.render.fps, sc.render.fps_base = 30, 1.0     # one lifetime = 3 frames
        try:
            sc.frame_set(1)
            a = _instances(obj)
            self.assertAlmostEqual(len(a), spec.count, delta=0.25 * spec.count)
            # one lifetime later the drops are new ones, not the old ones again
            sc.frame_set(4)
            b = _instances(obj)
            near = [np.linalg.norm(b - p, axis=1).min() < 1e-3 for p in a[:50]]
            self.assertLess(np.mean(near), 0.2)
            # the whole pattern repeats after slots x lifetime (2 s)
            sc.frame_set(61)
            c = _instances(obj)
            self.assertEqual(len(c), len(a))
            self.assertTrue(np.allclose(np.sort(a, axis=0), np.sort(c, axis=0), atol=1e-3))
        finally:
            sc.render.fps, sc.render.fps_base = fps, base

    def test_sprites_only_gives_no_object(self):
        from test_particles import SPLASH
        self.assertIsNone(weather.emitter_object("x", P.parse(SPLASH), {}, 1.0, self.col))

    def test_group_and_material_shared(self):
        self.assertIs(weather.rain_group(), weather.rain_group())
        self.assertIs(weather.rain_material(), weather.rain_material())

    def test_streak_has_profile(self):
        # the material fades the streak out with this attribute
        from test_particles import EDGE, SPLASH_SPRITE
        obj = weather.emitter_object("x", P.parse(EDGE), {"origin": [0, 0, 0]}, 1.0, self.col)
        dg = bpy.context.evaluated_depsgraph_get()
        meshes = [i.object.data for i in dg.object_instances if i.is_instance and i.parent
                  and i.parent.original == obj]
        self.assertTrue(meshes)
        uv = np.array([tuple(d.vector) for d in meshes[0].attributes[weather.STREAK_UV].data])
        self.assertEqual(uv.min(), 0.0)
        self.assertEqual(uv.max(), 1.0)


def _sheet_bytes():
    """One sequence of two frames as the vtex sheet block lays it out:
    header, sequence (32 bytes), frames (12 bytes), images (art, cell)."""
    b = bytearray(128)
    struct.pack_into("<iI", b, 0, 8, 1)
    struct.pack_into("<IBxxxiI", b, 8, 0, 0, 40 - 16, 2)
    struct.pack_into("<fiI", b, 40, 0.1, 64 - 44, 1)
    struct.pack_into("<fiI", b, 52, 0.0, 96 - 56, 1)
    struct.pack_into("<8f", b, 64, 0.1, 0.0, 0.2, 0.5, 0.0, 0.0, 0.25, 0.5)
    struct.pack_into("<8f", b, 96, 0.25, 0.0, 0.5, 0.5, 0.25, 0.0, 0.5, 0.5)
    return bytes(b)


class TestSplash(unittest.TestCase):
    def setUp(self):
        self.col = bpy.data.collections.new("splash test")
        bpy.context.scene.collection.children.link(self.col)
        self.mat = bpy.data.materials.new("splash test")

    def tearDown(self):
        for o in list(self.col.objects):
            me = o.data
            bpy.data.objects.remove(o)
            bpy.data.meshes.remove(me)
        bpy.data.collections.remove(self.col)
        bpy.data.materials.remove(self.mat)
        bpy.context.scene.frame_set(1)

    def test_sheet_parse(self):
        b = _sheet_bytes()
        fake = types.SimpleNamespace(extra={vtex.SHEET: (0, len(b))}, d=b)
        (frames, clamp), = vtex.VTex.sheet(fake)
        self.assertFalse(clamp)
        self.assertEqual(len(frames), 2)
        t, cell, art = frames[0]
        self.assertAlmostEqual(t, 0.1, places=6)
        self.assertEqual(cell, (0.0, 0.0, 0.25, 0.5))
        self.assertAlmostEqual(art[0], 0.1, places=6)
        self.assertEqual(vtex.VTex.sheet(types.SimpleNamespace(extra={}, d=b"")), [])

    def test_sheet_frames_crop(self):
        b = _sheet_bytes()
        sheet = vtex.VTex.sheet(types.SimpleNamespace(extra={vtex.SHEET: (0, len(b))}, d=b))
        frames = weather.sheet_frames(sheet)
        self.assertEqual(len(frames), 1)                # the frame of no time is dropped
        art, (w, h, x, y) = frames[0]
        self.assertAlmostEqual(w, 0.4, places=5)        # 0.1..0.2 of a 0.25 wide cell
        self.assertAlmostEqual(h, 1.0, places=5)
        self.assertAlmostEqual(x, 0.2, places=5)        # right of the centre
        self.assertAlmostEqual(y, 0.0, places=5)
        whole = weather.sheet_frames([])
        self.assertEqual(whole[0][1], (1.0, 1.0, 0.0, 0.0))

    def _splash(self):
        spec = P.parse(SPLASH_SPRITE, "particles/rain_fx/test_ground.vpcf")
        frames = [((i / 4, 0.0, (i + 1) / 4, 1.0), (1.0, 1.0, 0.0, 0.0)) for i in range(4)]
        obj = weather.emitter_object("Splash test", spec, {"origin": [0, 0, 0]}, 0.0254, self.col,
                                     frames=frames, material=self.mat)
        self.assertIsNotNone(obj)
        return spec, obj

    def _cards(self, obj):
        dg = bpy.context.evaluated_depsgraph_get()
        dg.update()
        out = []
        for i in dg.object_instances:
            if i.is_instance and i.parent and i.parent.original.name == obj.name:
                out.append((i.matrix_world.to_scale().x, tuple(i.matrix_world.translation)))
        return out

    def test_overlap_allowed(self):
        sc = bpy.context.scene
        old = sc.cycles.transparent_max_bounces
        try:
            sc.cycles.transparent_max_bounces = 8
            weather.allow_overlap(sc)
            self.assertEqual(sc.cycles.transparent_max_bounces, weather.MIN_TRANSPARENT_BOUNCES)
            sc.cycles.transparent_max_bounces = 100            # never lowered
            weather.allow_overlap(sc)
            self.assertEqual(sc.cycles.transparent_max_bounces, 100)
        finally:
            sc.cycles.transparent_max_bounces = old

    def test_no_material_no_object(self):
        spec = P.parse(SPLASH_SPRITE)
        self.assertIsNone(weather.emitter_object("x", spec, {}, 1.0, self.col, frames=[], material=self.mat))

    def test_cards_animate_and_grow(self):
        spec, obj = self._splash()
        self.assertIn(weather.SPLASH, obj.modifiers[0].node_group.name)
        self.assertTrue(obj.get("cs_map_splash"))
        sc = bpy.context.scene
        sc.frame_set(1)
        a = self._cards(obj)
        self.assertGreater(len(a), 0)
        self.assertLessEqual(len(a), spec.count)          # table points draw nothing
        sc.frame_set(6)
        b = self._cards(obj)
        self.assertNotEqual(sorted(a), sorted(b))
        # radius grows from 0 to 4x over the life: the largest card is
        # bigger than the largest spawn radius
        sizes = [s for s, _ in a + b]
        self.assertGreater(max(sizes), 8.0 * 0.0254)


class TestRainImport(unittest.TestCase):
    def test_train(self):
        g = utils.open_game()
        if g is None or "de_train" not in g.maps():
            self.skipTest("de_train not installed")
        imp = MapImporter(g, "de_train", scale=0.0254, texture_size=64, lighting=False, materials=False,
                          skybox=False)
        root = imp.run(bpy.context)
        try:
            self.assertGreater(len(imp.rain_objects), 40)
            self.assertFalse(imp.stats.failed)
            self.assertIn("de_train Rain", [c.name for c in root.children])
            off = MapImporter(g, "de_train", scale=0.0254, texture_size=64, lighting=False, materials=False,
                              skybox=False, rain=False)
            self.assertFalse(off.rain)
        finally:
            for c in list(root.children_recursive) + [root]:
                for o in list(c.objects):
                    bpy.data.objects.remove(o)
                bpy.data.collections.remove(c)


if __name__ == "__main__":
    unittest.main()
