# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Import regions (no game files needed)."""

import unittest

import numpy as np

from cs_map.source2 import region as R
from cs_map.source2.model import Part


def square_part(offset=0.0):
    # two triangles side by side along X: centroids near x = 0.33 and 1.67 (+ offset)
    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [2, 0, 0], [2, 1, 0]], np.float32) + [offset, 0, 0]
    tris = np.array([[0, 1, 2], [1, 3, 4]], np.int32)
    uvs = {"UVMap": np.arange(10, dtype=np.float32).reshape(5, 2)}
    return Part(pos, None, uvs, {}, tris, "m.vmat")


def area(v, t):
    v = np.asarray(v, np.float64)
    t = np.asarray(t).reshape(-1, 3)
    return float(0.5 * np.linalg.norm(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]), axis=1).sum())


class TestRegion(unittest.TestCase):
    def setUp(self):
        self.r = R.Region([((-1, -1, -1), (1, 1, 1)), ((10, 10, 10), (12, 12, 12))])

    def test_contains_and_bounds(self):
        self.assertEqual(list(self.r.contains([(0, 0, 0), (5, 5, 5), (11, 11, 11)])), [True, False, True])
        lo, hi = self.r.bounds
        self.assertEqual(list(lo), [-1, -1, -1])
        self.assertEqual(list(hi), [12, 12, 12])
        with self.assertRaises(ValueError):
            R.Region([])

    def test_intersects_near_sphere(self):
        self.assertTrue(self.r.intersects((0.5, 0.5, 0.5), (3, 3, 3)))
        self.assertFalse(self.r.intersects((2, 2, 2), (3, 3, 3)))
        self.assertTrue(self.r.near((100, 0, 0), margin=200))
        self.assertFalse(self.r.near((100, 0, 0), margin=50))
        self.assertTrue(self.r.sphere((3, 0, 0), 2.5))
        self.assertFalse(self.r.sphere((3, 0, 0), 1.5))

    def test_aabb_transform(self):
        m = np.identity(4)
        m[:3, 3] = (100, 0, 0)
        lo, hi = R.aabb([square_part()], m)
        self.assertEqual(list(lo), [100, 0, 0])
        self.assertEqual(list(hi), [102, 1, 0])

    def test_cut_part(self):
        r = R.Region([((-1, -1, -1), (1, 2, 1))])
        cut = R.cut_part(square_part(), r)
        self.assertEqual(len(cut.triangles), 1)
        self.assertEqual(len(cut.positions), 3)          # unused vertices dropped
        self.assertEqual(cut.uvs["UVMap"].shape, (3, 2))
        self.assertIs(R.cut_part(square_part(), R.Region([((-5, -5, -5), (5, 5, 5))])).__class__, Part)
        self.assertIsNone(R.cut_part(square_part(50.0), r))

    def test_cut_triangles(self):
        verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [9, 9, 0]], np.float32)
        v, t = R.cut_triangles(verts, [[0, 1, 2], [1, 3, 2]], R.Region([((-1, -1, -1), (1, 1, 1))]))
        self.assertEqual(t[0].tolist(), [0, 1, 2])       # inside: unchanged
        self.assertGreater(len(t), 1)                     # the crossing one: clipped
        self.assertTrue(np.all(np.abs(v) <= 1 + 1e-4))    # nothing outside the box
        self.assertAlmostEqual(area(v, t), 1.0, places=4)  # unit square up to (1,1)

    def test_exact_cut_area_and_attributes(self):
        # one big triangle (x + y <= 0), the box cuts out half of a 2x2 square
        pos = np.array([[-10, -10, 0], [10, -10, 0], [-10, 10, 0]], np.float32)
        uv = pos[:, :2] * 0.5
        nrm = np.array([[0, 0, 1]] * 3, np.float32)
        part = Part(pos, nrm, {"UVMap": uv}, {}, np.array([[0, 1, 2]], np.int32), "m")
        cut = R.cut_part(part, R.Region([((-1, -1, -1), (1, 1, 1))]))
        self.assertAlmostEqual(area(cut.positions, cut.triangles), 2.0, places=4)
        np.testing.assert_allclose(cut.uvs["UVMap"], cut.positions[:, :2] * 0.5, atol=1e-5)
        np.testing.assert_allclose(np.linalg.norm(cut.normals, axis=1), 1.0, atol=1e-5)

    def test_overlapping_boxes_no_double_faces(self):
        pos = np.array([[-10, -10, 0], [10, -10, 0], [-10, 10, 0]], np.float32)
        r = R.Region([((-2, -2, -1), (1, 1, 1)), ((-1, -1, -1), (2, 2, 1))])
        v, t = R.cut_triangles(pos, [[0, 1, 2]], r)
        # 3x3 squares overlapping in 2x2, below x + y = 0: 7 + 2 - 2 (summed twice it would be 9)
        self.assertAlmostEqual(area(v, t), 7.0, places=4)

    def test_cut_with_matrix(self):
        m = np.identity(4)
        m[:3, 3] = (100, 0, 0)
        part = square_part()
        cut = R.cut_part(part, R.Region([((100, -1, -1), (100.5, 2, 1))]), m)
        self.assertTrue(np.all(cut.positions[:, 0] <= 0.5 + 1e-4))     # local space
        self.assertAlmostEqual(area(cut.positions, cut.triangles), 0.5 * 1 - 0.5 * 0.5 * 0.5, places=4)

    def test_radar_box_and_levels(self):
        from cs_map.game import Overview
        ov = Overview({"pos_x": "-2000", "pos_y": "3000", "scale": "4"})
        lo, hi = R.radar_box(ov, (512, 0), (0, 256), (-100, 500))
        self.assertEqual(lo.tolist(), [-2000, 3000 - 256 * 4, -100])
        self.assertEqual(hi.tolist(), [-2000 + 512 * 4, 3000, 500])
        secs = [("default", -495.0, 10000.0), ("lower", -10000.0, -495.0)]
        self.assertEqual(R.level_z(secs, "main", (-1216, 1760)), (-495.0, 1760))
        self.assertEqual(R.level_z(secs, "lower", (-1216, 1760)), (-1216, -495.0))
        self.assertEqual(R.level_z([], "main", (-320, 1409)), (-320, 1409))

    def test_box_z_splits_only_stacked_floors(self):
        """The main radar also shows lower floors with nothing above them
        (de_train): a box drawn there must not start above the ground."""
        secs = [("default", -50.0, 20000.0), ("lower", -5000.0, -50.0)]
        wz = (-568.0, 1411.0)
        # nav polygons: ground at -224 for x 0..200, an upper floor at 0 for x 100..200
        floors = (np.array([[0, 0, -224], [100, 0, -224], [100, 0, 0]], float),
                  np.array([[100, 100, -224], [200, 100, -224], [200, 100, 0]], float))
        for level in ("main", "lower"):
            self.assertEqual(R.box_z(secs, level, wz, floors, (0, 0), (90, 90)), wz)
        self.assertEqual(R.box_z(secs, "main", wz, floors, (110, 0), (200, 100)), (-50.0, 1411.0))
        self.assertEqual(R.box_z(secs, "lower", wz, floors, (110, 0), (200, 100)), (-568.0, -50.0))
        self.assertEqual(R.box_z(secs, "main", wz, None, (0, 0), (90, 90)), (-50.0, 1411.0))      # no nav mesh
        self.assertEqual(R.box_z(secs, "main", wz, floors, (900, 900), (950, 950)), (-50.0, 1411.0))

    def test_nav_polygons(self):
        from cs_map.importer.scene import _cut_polygons
        verts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [9, 9, 0], [10, 9, 0], [9, 10, 0]])
        sizes = [4, 3]
        idx = [0, 1, 2, 3, 4, 5, 6]
        v, s, i = _cut_polygons(verts, sizes, idx, R.Region([((-1, -1, -1), (2, 2, 1))]))
        self.assertEqual(list(s), [4])
        self.assertEqual(list(i), [0, 1, 2, 3])
