# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Faces at the same place: two sided sheets and decals in one plane."""

import unittest

import numpy as np

from cs_map.importer import mesh


class TestTwins(unittest.TestCase):
    QUAD = np.array([[0, 0, 0], [8, 0, 0], [8, 8, 0], [0, 8, 0]], np.float32)

    def test_sheet_sides_part(self):
        pos = np.concatenate([self.QUAD, self.QUAD])
        front, back = [[0, 1, 2], [0, 2, 3]], [[4, 6, 5], [7, 6, 4]]        # back: other winding, other start
        out = mesh.part_twins(pos, np.array(front + back))
        np.testing.assert_allclose(out[:4, 2], mesh.TWIN_GAP / 2.0, rtol=1e-4)
        np.testing.assert_allclose(out[4:, 2], -mesh.TWIN_GAP / 2.0, rtol=1e-4)
        np.testing.assert_allclose(out[:, :2], pos[:, :2])

    def test_every_winding(self):
        tri = self.QUAD[:3]
        for turn in ([0, 1, 2], [1, 2, 0], [2, 0, 1]):
            for other, parts in ((turn, False), (turn[::-1], True)):
                out = mesh.part_twins(np.concatenate([tri, tri]), np.array([[0, 1, 2], [3 + i for i in other]]))
                self.assertEqual(bool(np.abs(out[:, 2]).max() > 0.0), parts, (turn, other))

    def test_plain_mesh_stays(self):
        tris = np.array([[0, 1, 2], [0, 2, 3]])
        self.assertIs(mesh.part_twins(self.QUAD, tris), self.QUAD)


class TestIslands(unittest.TestCase):
    def test_pieces_in_triangle_order(self):
        # vertices 0-3 are drawn second, the first piece is a strip
        tris = np.array([[4, 5, 6], [8, 7, 6], [0, 1, 2], [0, 2, 3]])
        self.assertEqual(mesh.islands(9, tris).tolist(), [1, 1, 1, 1] + [0] * 5)
