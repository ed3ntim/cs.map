# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Cables (path_particle_rope*): path, hanging, tube."""

import unittest

import numpy as np

from cs_map import utils
from cs_map.source2 import cables, entities, world


def rope(slack, length=600.0, spacing=30.0, **keys):
    third = length / 3
    return {"classname": "path_particle_rope_clientside", "radius": 0.5, "slack": slack, "particle_spacing": spacing,
            "pathNodes": f"[[0,0,0, 0,0,0, {third},0,0], [{length},0,0, {-third},0,0, 0,0,0]]",
            "pathNodeRadiusScales": "[ 1.0, 2.0 ]", "pathNodePinsEnabled": "[ true, true ]", **keys}


def hang(ent, matrix=None):
    r = cables.layout(ent, np.identity(4) if matrix is None else matrix)
    return cables.settle([r], [ent["slack"]])[0]


class TestCables(unittest.TestCase):
    def test_layout(self):
        pos, rad, pinned = cables.layout(rope(1.0), np.identity(4))
        self.assertEqual(len(pos), 20)          # one particle per spacing
        np.testing.assert_allclose(pos[[0, -1]], [(0, 0, 0), (600, 0, 0)], atol=1e-6)
        np.testing.assert_allclose(rad[[0, -1]], [0.5, 1.0])
        self.assertEqual(pinned.nonzero()[0].tolist(), [0, 19])
        self.assertIsNone(cables.layout({**rope(1.0), "pathNodes": "[[0,0,0, 0,0,0, 0,0,0]]"}, np.identity(4)))

    def test_slack_lets_it_hang(self):
        tight, loose = hang(rope(0.5)), hang(rope(1.2))
        np.testing.assert_allclose(loose[[0, -1]], [(0, 0, 0), (600, 0, 0)], atol=1e-6)
        self.assertGreater(tight[:, 2].min(), -10.0)
        # a 14 % longer rope (one gap in 20 is lost) hangs by about a quarter of its span
        self.assertLess(loose[:, 2].min(), -100.0)
        self.assertGreater(loose[:, 2].min(), -200.0)
        np.testing.assert_allclose(loose[:, 2], loose[::-1, 2], atol=2.0)

    def test_many_ropes_at_once_as_alone(self):
        a, b = rope(1.1), rope(0.8, length=250.0)
        both = cables.settle([cables.layout(e, np.identity(4)) for e in (a, b)], [1.1, 0.8])
        np.testing.assert_allclose(both[0], hang(a), atol=1e-6)
        np.testing.assert_allclose(both[1], hang(b), atol=1e-6)

    def test_tube(self):
        pos = np.array([(0, 0, 0), (50, 0, -5), (100, 0, 0)], float)
        p, n, uv, tris = cables.tube(pos, np.array([1.0, 1.0, 1.0]))
        self.assertEqual(len(p), len(uv))
        self.assertLess(tris.max(), len(p))
        a, b, c = (p[tris[:, k]].astype(float) for k in range(3))
        volume = np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6
        self.assertGreater(volume, 0.0)         # closed, facing outwards
        side = np.cross(b - a, c - a)
        mean = n[tris].mean(axis=1)
        self.assertTrue((np.einsum("ij,ij->i", side, mean)[:-8] > 0).all())

    def test_game(self):
        g = utils.open_game()
        if g is None or "de_nuke" not in g.maps():
            self.skipTest("de_nuke not installed")
        data, _ = world.world_placements(g, "de_nuke")
        ents = [e for e in entities.entities(g, "de_nuke", data) if cables.is_cable(e)]
        self.assertGreater(len(ents), 30)
        self.assertTrue(cables.material(g, "de_nuke", ents[0]["effect_name"]).endswith(".vmat"))
        ropes = [(cables.layout(e, entities.transform(e)), float(e["slack"])) for e in ents]
        ropes, slacks = zip(*[r for r in ropes if r[0] is not None])     # a few have one node only
        out = cables.settle(ropes, slacks)
        for r, pos in zip(ropes, out):
            self.assertTrue(np.isfinite(pos).all())
            self.assertLess(np.abs(pos - r[0]).max(), 2000.0)


if __name__ == "__main__":
    unittest.main()
