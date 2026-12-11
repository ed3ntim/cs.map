# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Integration tests against the local CS2 install (skipped without CS2)."""

import unittest

import numpy as np

from cs_map import game
from cs_map.source2 import meshopt
from cs_map.source2.vtex import VTex

GAME_DIR = game.find_cs2()


@unittest.skipUnless(GAME_DIR, "CS2 not installed")
class TestGame(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = game.Game(GAME_DIR)

    @classmethod
    def tearDownClass(cls):
        cls.g.close()

    def test_maps(self):
        maps = self.g.maps()
        self.assertIn("de_dust2", maps)
        self.assertFalse(any("_vanity" in m or "workshop_preview" in m for m in maps))
        self.assertEqual(self.g.map_title("de_dust2"), "Dust II")
        if "de_ancient_night" in maps:
            self.assertEqual(self.g.map_title("de_ancient_night"), "Ancient (Night)")

    def test_overview_and_radar(self):
        ov = self.g.overview("de_dust2")
        self.assertIsNotNone(ov)
        self.assertGreater(ov.scale, 1)
        radar = self.g.radar_paths("de_dust2")
        self.assertEqual(radar[0][0], "main")
        tex = VTex.from_resource(self.g.resource(radar[0][1], "de_dust2"))
        self.assertTrue(tex.supported)
        self.assertEqual(tex.dds(tex.mip_for_size(512))[:4], b"DDS ")
        self.assertEqual([lvl for lvl, _ in self.g.radar_paths("de_nuke")], ["main", "lower"])

    def test_world_and_entities(self):
        world = self.g.resource("maps/de_dust2/world.vwrld", "de_dust2").kv("DATA")
        prefix = world["m_worldNodes"][0]["m_worldNodePrefix"].replace("\\", "/")
        node = self.g.resource(prefix + ".vwnod", "de_dust2").kv("DATA")
        self.assertGreater(len(node["m_sceneObjects"]), 10)
        self.assertGreater(len(node["m_aggregateSceneObjects"]), 10)
        lump = self.g.resource(world["m_entityLumps"][0], "de_dust2").kv("DATA")
        classes = {e["keyValues3Data"]["values"].get("classname") for e in lump["m_entityKeyValues"]
                   if "keyValues3Data" in e}
        self.assertIn("light_environment", classes)
        self.assertIn("env_sky", classes)

    def test_mesh_decodes_inside_bounds(self):
        node = self.g.resource("maps/de_dust2/worldnodes/n0.vwnod", "de_dust2").kv("DATA")
        res = self.g.resource(node["m_sceneObjects"][0]["m_renderableModel"], "de_dust2")
        mesh = res.kv("CTRL")["embedded_meshes"][0]
        data = res.kv(mesh["m_nDataBlock"])
        lo = np.array(data["m_sceneObjects"][0]["m_vMinBounds"])
        hi = np.array(data["m_sceneObjects"][0]["m_vMaxBounds"])
        vb = mesh["m_vertexBuffers"][0]
        raw = res.raw(vb["m_nBlockIndex"])
        count, size = vb["m_nElementCount"], vb["m_nElementSizeInBytes"]
        buf = meshopt.decode_vertex(count, size, raw) if vb["m_bMeshoptCompressed"] else raw
        field = next(f for f in vb["m_inputLayoutFields"] if f["m_pSemanticName"] == "POSITION")
        pos = np.frombuffer(buf, np.uint8).reshape(count, size)[:, field["m_nOffset"]:field["m_nOffset"] + 12]
        pos = pos.copy().view(np.float32).reshape(count, 3)
        self.assertTrue(np.all(pos >= lo - 0.5) and np.all(pos <= hi + 0.5))


if __name__ == "__main__":
    unittest.main()
