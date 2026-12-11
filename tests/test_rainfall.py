# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Weather switch "Rain": rain, splashes and wetness only under the open
sky, on a floor that is half covered by a roof."""

import dataclasses
import unittest

import bpy
import numpy as np

from cs_map import utils
from cs_map.importer import rainfall, wetness
from cs_map.source2 import particles as P

from test_particles import EDGE

SCALE = 0.0254
ROOF = 200.0        # game units, over x < 500


def _grid(name, z, x1, n, x0=0.0, y=(0.0, 1000.0)):
    """Square of n x n points from (x0, y0) to (x1, y1) at height z, game units."""
    xs, ys = np.linspace(x0, x1, n), np.linspace(*y, n)
    verts = [(x * SCALE, y * SCALE, z * SCALE) for y in ys for x in xs]
    faces = [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i)
             for j in range(n - 1) for i in range(n - 1)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    return bpy.data.objects.new(name, me)


def _points(objs):
    """World positions of all drop spawn points, game units."""
    out = []
    for o in objs:
        co = np.array([tuple(v.co) for v in o.data.vertices])
        out.append((co + np.array(o.matrix_world.translation)) / SCALE)
    return np.concatenate(out)


class TestOpenSky(unittest.TestCase):
    def setUp(self):
        self.floor = _grid("floor", 0.0, 1000.0, 4)
        self.roof = _grid("roof", ROOF, 500.0, 2, x0=-100.0, y=(-100.0, 1100.0))
        self.col = bpy.data.collections.new("open sky")
        bpy.context.scene.collection.children.link(self.col)
        self.ground = rainfall.Ground([self.floor, self.roof], SCALE, cell=50.0)
        self.mat = None

    def tearDown(self):
        for o in list(self.col.objects) + [self.floor, self.roof]:
            me = o.data
            bpy.data.objects.remove(o)
            if me.users == 0:
                bpy.data.meshes.remove(me)
        bpy.data.collections.remove(self.col)
        if self.mat is not None:
            bpy.data.materials.remove(self.mat)
        if wetness.RAIN_PROP in bpy.context.scene:
            del bpy.context.scene[wetness.RAIN_PROP]

    def test_height_field(self):
        g = self.ground
        x = g.xs[None, :].repeat(len(g.ys), 0)
        y = g.ys[:, None].repeat(len(g.xs), 1)
        self.assertTrue(np.allclose(g.height[x < 500], ROOF, atol=1e-3))
        on_floor = (x > 500) & (y > 0) & (y < 1000)
        self.assertTrue(np.allclose(g.height[on_floor], 0.0, atol=1e-3))
        self.assertTrue(np.isnan(g.height[(x > 500) & ~on_floor]).all())      # nothing there: no rain
        self.assertTrue(np.allclose(g.up[~np.isnan(g.height)], 1.0))

    def test_drops_above_the_first_surface(self):
        spec = dataclasses.replace(P.parse(EDGE, "particles/rain_fx/test.vpcf"), shape="sphere", sphere=(0.0, 70.0))
        objs = rainfall.drops(self.ground, spec, self.col)
        self.assertTrue(objs)
        p = _points(objs)
        under = np.where(p[:, 0] < 500, ROOF, 0.0)
        self.assertGreaterEqual(float((p[:, 2] - under).min()), -1e-3)
        fastest = -spec.velocity[0][2] * spec.life[1] * max(spec.velocity_scale[1]) - 0.5 * spec.gravity[2] * spec.life[1] ** 2
        self.assertLessEqual(float((p[:, 2] - under).max()), max(rainfall.BAND, fastest) + 1e-3)
        # no drop falls through the surface within its lifetime
        life = np.array([d.value for d in objs[0].data.attributes["cs_life"].data])
        v0 = np.array([tuple(d.vector) for d in objs[0].data.attributes["cs_v0"].data]) / SCALE
        p0 = _points(objs[:1])
        end = p0[:, 2] + v0[:, 2] * life + 0.5 * spec.gravity[2] * life ** 2
        self.assertGreaterEqual(float((end - np.where(p0[:, 0] < 500, ROOF, 0.0)).min()), -1e-2)
        # both halves get rain
        self.assertGreater((p[:, 0] < 500).mean(), 0.3)
        self.assertGreater((p[:, 0] > 500).mean(), 0.3)

    def test_splashes_on_the_first_surface(self):
        spec = dataclasses.replace(P.parse(EDGE, "particles/rain_fx/test.vpcf"), trails=[],
                                   sprite=P.Sprite(texture="x.vtex"))
        self.mat = bpy.data.materials.new("splash")
        objs = rainfall.splashes(self.ground, spec, [((0, 0, 1, 1), (0, 0, 1, 1))], self.mat, self.col)
        self.assertTrue(objs)
        p = np.concatenate([_points([o])[np.array([not d.value for d in o.data.attributes["cs_table"].data])]
                            for o in objs])
        self.assertTrue(np.allclose(p[:, 2], np.where(p[:, 0] < 500, ROOF, 0.0), atol=1e-2))

    def test_wet_only_under_the_open_sky(self):
        self.mat = bpy.data.materials.new("wet")
        self.mat.use_nodes = True
        self.mat.node_tree.nodes.new("ShaderNodeGroup").node_tree = wetness.wetness_group()
        self.floor.data.materials.append(self.mat)
        self.assertEqual(rainfall.wet_surfaces(self.ground, [self.floor, self.roof]), 1)
        values = [d.value for d in self.floor.data.attributes[wetness.OPEN_SKY].data]
        xs = [v.co.x / SCALE for v in self.floor.data.vertices]
        for x, v in zip(xs, values):
            self.assertEqual(v, 0.0 if x < 500 else 1.0, x)
        self.assertNotIn(wetness.OPEN_SKY, self.roof.data.attributes)     # not a wet material


class TestDust2Rain(unittest.TestCase):
    def test_rain_on_dust2(self):
        g = utils.open_game()
        if g is None or "de_dust2" not in g.maps():
            self.skipTest("de_dust2 not installed")
        for path in (rainfall.DROPS, rainfall.SPLASHES):
            spec = P.parse(g.resource(path, "de_dust2").kv("DATA"), path)
            self.assertTrue(spec.drawable, path)
