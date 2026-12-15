# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 AND MIT
# Copyright (c) 2026 ed3n
# The meshoptimizer test vectors below are copied from meshoptimizer
# demo/tests.cpp and js/meshopt_decoder.test.js (MIT), see THIRD_PARTY.md.
"""Parser tests on synthetic data (no game files needed)."""

import os
import struct
import tempfile
import unittest

import numpy as np

import kv3_writer
from cs_map import game
from cs_map.source2 import keyvalues, kv3, lz4, meshopt, vpk, vtex
from cs_map.source2.resource import Resource


class TestVPK(unittest.TestCase):
    def test_roundtrip(self):
        files = {"maps/test/world.vwrld_c": b"world", "resource/overviews/test.txt": b"x" * 1000,
                 "root.txt": b"r"}
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "test.vpk")
            vpk.write_vpk(path, files)
            with vpk.VPK(path) as v:
                for p, data in files.items():
                    self.assertIn(p, v)
                    self.assertEqual(v.read(p), data)
                self.assertIn("MAPS\\TEST\\WORLD.VWRLD_C", v)
                self.assertEqual(v.files("maps/"), ["maps/test/world.vwrld_c"])
                with self.assertRaises(FileNotFoundError):
                    v.read("missing.txt")

    def test_lookup_order(self):
        """map VPK, then the community addon VPK, then pak01, then core."""
        with tempfile.TemporaryDirectory() as d:
            csgo = os.path.join(d, "game", "csgo")
            addon = os.path.join(d, "game", "csgo_community_addons", "de_x")
            os.makedirs(os.path.join(csgo, "maps"))
            os.makedirs(addon)
            os.makedirs(os.path.join(d, "game", "core"))
            vpk.write_vpk(os.path.join(d, "game", "core", "pak01_dir.vpk"), {"c.txt": b"core", "d.txt": b"core"})
            vpk.write_vpk(os.path.join(csgo, "pak01_dir.vpk"), {"a.txt": b"pak", "b.txt": b"pak", "c.txt": b"pak"})
            vpk.write_vpk(os.path.join(csgo, "maps", "de_x.vpk"), {"a.txt": b"map"})
            vpk.write_vpk(os.path.join(addon, "de_x_dir.vpk"), {"a.txt": b"addon", "b.txt": b"addon"})
            with game.Game(csgo) as g:
                self.assertEqual(g.read("a.txt", "de_x"), b"map")
                self.assertEqual(g.read("b.txt", "de_x"), b"addon")
                self.assertEqual(g.read("c.txt", "de_x"), b"pak")
                self.assertEqual(g.read("b.txt"), b"pak")
                self.assertEqual(g.read("d.txt"), b"core")
                self.assertIsNone(g.addon_vpk("de_y"))

    def test_variant_title(self):
        names = ["de_ancient", "de_ancient_night", "ar_shoots", "ar_shoots_night"]
        self.assertEqual(game.variant_title("de_ancient_night", "Ancient", names), "Ancient (Night)")
        self.assertEqual(game.variant_title("ar_shoots_night", "Shoots (Night)", names), "Shoots (Night)")
        self.assertEqual(game.variant_title("de_ancient", "Ancient", names), "Ancient")
        self.assertEqual(game.variant_title("de_dust2", "Dust II", ["de_dust", "de_dust2"]), "Dust II")

    def test_nested_vpk(self):
        with tempfile.TemporaryDirectory() as d:
            inner = os.path.join(d, "inner.vpk")
            vpk.write_vpk(inner, {"maps/x/world.vwrld_c": b"world"})
            outer = os.path.join(d, "outer.vpk")
            vpk.write_vpk(outer, {"maps/x.vpk": open(inner, "rb").read(), "a.txt": b"a"})
            with vpk.VPK(outer) as v:
                path, base, length = v.locate("maps/x.vpk")
            self.assertEqual(length, os.path.getsize(inner))
            with vpk.VPK(path, base=base) as v:
                self.assertEqual(v.read("maps/x/world.vwrld_c"), b"world")

    def test_workshop(self):
        with tempfile.TemporaryDirectory() as d:
            steamapps = os.path.join(d, "steamapps")
            csgo = os.path.join(steamapps, "common", "Counter-Strike Global Offensive", "game", "csgo")
            os.makedirs(os.path.join(csgo, "maps"))
            vpk.write_vpk(os.path.join(csgo, "pak01_dir.vpk"), {"materials/shared.txt": b"pak"})
            vpk.write_vpk(os.path.join(csgo, "maps", "de_x.vpk"), {"maps/de_x/world.vwrld_c": b"official"})
            os.makedirs(os.path.join(csgo, "maps", "prefabs", "de_x"))
            vpk.write_vpk(os.path.join(csgo, "maps", "prefabs", "de_x", "x_skybox.vpk"),
                          {"maps/prefabs/de_x/x_skybox/world.vwrld_c": b"prefab sky"})

            def inner(name):
                path = os.path.join(d, name + ".vpk")
                vpk.write_vpk(path, {f"maps/{name}/world.vwrld_c": name.encode()})
                return open(path, "rb").read()

            ws = os.path.join(steamapps, "workshop", "content", "730")
            item = os.path.join(ws, "123")
            os.makedirs(item)
            vpk.write_vpk(os.path.join(item, "123.vpk"), {
                "maps/ws_a.vpk": inner("ws_a"), "maps/ws_a_skybox.vpk": inner("ws_a_skybox"),
                "maps/de_x.vpk": inner("de_x"), "maps/broken.vpk": b"no vpk",
                "materials/shared.txt": b"addon"})
            with open(os.path.join(item, "publish_data.txt"), "w") as fh:
                fh.write('"publish_data" { "title" "Map A" }')
            os.makedirs(os.path.join(ws, "456"))
            open(os.path.join(ws, "456", "1_legacy.bin"), "wb").close()

            self.assertEqual(os.path.normpath(game.workshop_dir(csgo)), os.path.normpath(ws))
            with game.Game(csgo, workshop=True) as g:
                self.assertEqual(g.maps(), ["de_x", "ws_a"])       # no skybox, broken or duplicate
                self.assertEqual(g.read("maps/ws_a/world.vwrld_c", "ws_a"), b"ws_a")
                self.assertEqual(g.read("maps/de_x/world.vwrld_c", "de_x"), b"official")
                self.assertEqual(g.read("materials/shared.txt", "ws_a"), b"addon")
                self.assertEqual(g.read("materials/shared.txt", "de_x"), b"pak")
                self.assertEqual(g.origin("materials/shared.txt", "ws_a"), "ws_a")
                self.assertEqual(g.origin("materials/shared.txt", "de_x"), "")
                self.assertEqual(g.map_title("ws_a"), "Map A")
                self.assertGreater(g.map_size("ws_a"), 0)
                self.assertIsNone(g.workshop_map("de_x"))
                # 3D skybox shipped inside the addon, not listed but resolvable
                self.assertEqual(g.skybox_map("ws_a", "maps/ws_a_skybox.vmap"), "ws_a_skybox")
                self.assertEqual(g.read("maps/ws_a_skybox/world.vwrld_c", "ws_a_skybox"), b"ws_a_skybox")
                self.assertEqual(g.read("materials/shared.txt", "ws_a_skybox"), b"addon")
                self.assertIsNone(g.skybox_map("ws_a", "maps/prefabs/ws_a/missing.vmap"))
                self.assertIsNone(g.skybox_map("de_x", "maps/ws_a_skybox.vmap"))   # not in de_x's archives
                # official maps: compiled prefab next to its source path
                sky = g.skybox_map("de_x", "maps\prefabs\de_x\X_Skybox.vmap")
                self.assertEqual(sky, "prefabs/de_x/x_skybox")
                self.assertEqual(g.read("maps/prefabs/de_x/x_skybox/world.vwrld_c", sky), b"prefab sky")
                self.assertEqual(g.read("materials/shared.txt", sky), b"pak")
                self.assertNotIn(sky, g.maps())
            with game.Game(csgo) as g:
                self.assertEqual(g.maps(), ["de_x"])

    def test_not_a_vpk(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "bad.vpk")
            with open(path, "wb") as fh:
                fh.write(b"\0" * 64)
            with self.assertRaises(vpk.VPKError):
                vpk.VPK(path)


class TestLZ4(unittest.TestCase):
    def test_match(self):
        block = bytes([0x44]) + b"abcd" + bytes([4, 0])  # 4 literals, match off 4 len 8
        self.assertEqual(bytes(lz4.decode_block(block)), b"abcd" * 3)

    def test_overlap_and_long_lengths(self):
        # 1 literal "z", match offset 1, length 4 + 15 + 6 = 25, then 2 literals
        block = bytes([0x1F]) + b"z" + bytes([1, 0, 6]) + bytes([0x20]) + b"ok"
        self.assertEqual(bytes(lz4.decode_block(block)), b"z" * 26 + b"ok")

    def test_bad_offset(self):
        with self.assertRaises(lz4.LZ4Error):
            lz4.decode_block(bytes([0x10]) + b"a" + bytes([9, 0]))


class TestKV3(unittest.TestCase):
    DATA = {"name": "de_test", "count": 3, "scale": 0.5, "on": True, "off": False, "none": None,
            "ints": [1, -2, 3], "list": ["a", 1, {"nested": "yes"}], "obj": {"x": 1, "y": 2.5}}

    def test_roundtrip(self):
        for compressed in (False, True):
            with self.subTest(lz4=compressed):
                data = kv3_writer.write(self.DATA, lz4=compressed)
                self.assertTrue(kv3.is_kv3(data))
                self.assertEqual(kv3.parse(data), self.DATA)

    def test_zstd_blobs_in_a_second_frame(self):
        import zstandard
        main, blobs = b"buffer" * 50, bytes(range(256)) * 40
        z = zstandard.ZstdCompressor()
        data = z.compress(main) + z.compress(blobs)     # how long animations come
        self.assertEqual(kv3._zstd(data, len(main) + len(blobs)), main + blobs)
        self.assertEqual(kv3._zstd(z.compress(main + blobs), len(main) + len(blobs)), main + blobs)

    def test_inside_resource(self):
        res = Resource(kv3_writer.resource([("RED2", kv3_writer.write({})),
                                            ("DATA", kv3_writer.write({"m_name": "x"}))]), "test")
        self.assertEqual([b.type for b in res.blocks], ["RED2", "DATA"])
        self.assertEqual(res.kv("DATA"), {"m_name": "x"})
        self.assertEqual(res.kv(1), {"m_name": "x"})

    def test_bad_magic(self):
        self.assertFalse(kv3.is_kv3(b"VKV\x03" + bytes(60)))
        with self.assertRaises(kv3.KV3Error):
            kv3.parse(b"\x093VK" + bytes(60))


# --- meshoptimizer test vectors (MIT, see header) -------------------------

INDEX_BUFFER = [0, 1, 2, 2, 1, 3, 4, 6, 5, 7, 8, 9]
INDEX_V0 = bytes([0xe0, 0xf0, 0x10, 0xfe, 0xff, 0xf0, 0x0c, 0xff, 0x02, 0x02, 0x02, 0x00, 0x76, 0x87, 0x56,
                  0x67, 0x78, 0xa9, 0x86, 0x65, 0x89, 0x68, 0x98, 0x01, 0x69, 0x00, 0x00])
INDEX_TRICKY = [0, 1, 2, 2, 1, 3, 0, 1, 2, 2, 1, 5, 2, 1, 4]
INDEX_V1 = bytes([0xe1, 0xf0, 0x10, 0xfe, 0x1f, 0x3d, 0x00, 0x0a, 0x00, 0x76, 0x87, 0x56, 0x67, 0x78, 0xa9,
                  0x86, 0x65, 0x89, 0x68, 0x98, 0x01, 0x69, 0x00, 0x00])
INDEX_V1_THREE_EDGES = bytes([0xe1, 0xf0, 0x20, 0x30, 0x40, 0x00, 0x76, 0x87, 0x56, 0x67, 0x78, 0xa9, 0x86,
                              0x65, 0x89, 0x68, 0x98, 0x01, 0x69, 0x00, 0x00])
INDEX_V1_THREE_EDGES_EXPECTED = [0, 1, 2, 1, 0, 3, 2, 1, 4, 0, 2, 5]
VERTEX_BUFFER = b"".join(struct.pack("<HHHBBHH", *v) for v in (
    (0, 0, 0, 0, 0, 0, 0), (300, 0, 0, 0, 0, 500, 0), (0, 300, 0, 0, 0, 0, 500), (300, 300, 0, 0, 0, 500, 500)))
VERTEX_V0 = bytes([0xa0, 0x01, 0x3f, 0x00, 0x00, 0x00, 0x58, 0x57, 0x58, 0x01, 0x26, 0x00, 0x00, 0x00, 0x01,
                   0x0c, 0x00, 0x00, 0x00, 0x58, 0x01, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01,
                   0x3f, 0x00, 0x00, 0x00, 0x17, 0x18, 0x17, 0x01, 0x26, 0x00, 0x00, 0x00, 0x01, 0x0c, 0x00,
                   0x00, 0x00, 0x17, 0x01, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]
                  + [0x00] * 25)
VERTEX_V1 = bytes([0xa1, 0xee, 0xaa, 0xee, 0x00, 0x4b, 0x4b, 0x4b, 0x00, 0x00, 0x4b, 0x00, 0x00, 0x7d, 0x7d,
                   0x7d, 0x00, 0x00, 0x7d, 0x00] + [0x00] * 21 + [0x62, 0x00, 0x62])
VERTEX_V1_CUSTOM = bytes([
    0xa1, 0xd4, 0x94, 0xd4, 0x01, 0x0e, 0x00, 0x58, 0x57, 0x58, 0x02, 0x02, 0x12, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x58, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x0e, 0x00, 0x7d, 0x7d, 0x7d, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x7d, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x62])
VERTEX_MODE2 = bytes([
    0xa0, 0x02, 0x08, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x02, 0x0a, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa,
    0xaa, 0x02, 0x0c, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0x02, 0x0e, 0xee, 0xee, 0xee, 0xee, 0xee, 0xee,
    0xee] + [0x00] * 32)
VERTEX_MODE2_EXPECTED = bytes([
    0, 0, 0, 0, 4, 5, 6, 7, 8, 10, 12, 14, 12, 15, 18, 21, 16, 20, 24, 28, 20, 25, 30, 35, 24, 30, 36, 42, 28, 35,
    42, 49, 32, 40, 48, 56, 36, 45, 54, 63, 40, 50, 60, 70, 44, 55, 66, 77, 48, 60, 72, 84, 52, 65, 78, 91, 56,
    70, 84, 98, 60, 75, 90, 105])
VERTEX_V1_DELTAS = bytes([
    0xa1, 0x99, 0x99, 0x01, 0x2a, 0xaa, 0xaa, 0xaa, 0x02, 0x04, 0x44, 0x44, 0x44, 0x43, 0x33, 0x33,
    0x33, 0x02, 0x06, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x02, 0x08, 0x88, 0x88, 0x88, 0x87,
    0x77, 0x77, 0x77, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0xf8, 0x00, 0xf8, 0x00, 0xf0, 0x00, 0xf0, 0x00, 0x01, 0x01])
VERTEX_V1_DELTAS_EXPECTED = [
    248, 248, 240, 240, 249, 250, 243, 244, 250, 252, 246, 248, 251, 254, 249, 252,
    252, 256, 252, 256, 253, 258, 255, 260, 254, 260, 258, 264, 255, 262, 261, 268,
    256, 264, 264, 272, 257, 262, 267, 268, 258, 260, 270, 264, 259, 258, 273, 260,
    260, 256, 276, 256, 261, 254, 279, 252, 262, 252, 282, 248, 263, 250, 285, 244]


class TestMeshopt(unittest.TestCase):
    def test_index(self):
        self.assertEqual(list(meshopt.decode_index(12, 4, INDEX_V0)), INDEX_BUFFER)
        self.assertEqual(list(meshopt.decode_index(15, 4, INDEX_V1)), INDEX_TRICKY)
        self.assertEqual(list(meshopt.decode_index(12, 4, INDEX_V1_THREE_EDGES)), INDEX_V1_THREE_EDGES_EXPECTED)

    def test_vertex(self):
        for data in (VERTEX_V0, VERTEX_V1, VERTEX_V1_CUSTOM):
            self.assertEqual(meshopt.decode_vertex(4, 12, data), VERTEX_BUFFER)
        self.assertEqual(meshopt.decode_vertex(16, 4, VERTEX_MODE2), VERTEX_MODE2_EXPECTED)
        deltas = np.frombuffer(meshopt.decode_vertex(16, 8, VERTEX_V1_DELTAS), np.int16)
        self.assertEqual(list(deltas), VERTEX_V1_DELTAS_EXPECTED)

    def test_errors(self):
        with self.assertRaises(meshopt.MeshoptError):
            meshopt.decode_vertex(4, 12, VERTEX_V0[:20])
        with self.assertRaises(meshopt.MeshoptError):
            meshopt.decode_vertex(4, 10, VERTEX_V0)
        with self.assertRaises(meshopt.MeshoptError):
            meshopt.decode_index(12, 4, b"\x00" * 40)


def _vtex(fmt, w, h, mips, pixel_data, flags=0):
    """vtex resource; the header is padded to 48 bytes so the pixel data
    directly follows the DATA block, as in game files."""
    header = struct.pack("<HH4fHHHBBI", 1, flags, 0, 0, 0, 0, w, h, 1, fmt, mips, 0)
    header += struct.pack("<II", 8, 0) + bytes(8)  # no extra data
    return Resource(kv3_writer.resource([("DATA", header)]) + pixel_data, "t.vtex_c")


class TestVTex(unittest.TestCase):
    def test_rgba_dds(self):
        mip1 = bytes([9] * 2 * 2 * 4)
        mip0 = bytes(range(64))
        t = vtex.VTex.from_resource(_vtex(4, 4, 4, 2, mip1 + mip0))  # mips stored smallest first
        self.assertEqual((t.fmt, t.w, t.h, t.mips), ("RGBA8888", 4, 4, 2))
        self.assertEqual(t.read_mip(0), mip0)
        self.assertEqual(t.read_mip(1), mip1)
        dds = t.dds(0)
        self.assertEqual(dds[:4], b"DDS ")
        self.assertEqual(struct.unpack_from("<II", dds, 12), (4, 4))  # height, width
        self.assertEqual(dds[84:88], b"DX10")
        self.assertEqual(struct.unpack_from("<I", dds, 128)[0], 28)  # DXGI R8G8B8A8_UNORM
        self.assertEqual(dds[148:], mip0)
        self.assertEqual(t.mip_for_size(2), 1)
        self.assertEqual(t.mip_for_size(0), 0)

    def test_block_sizes(self):
        t = vtex.VTex.from_resource(_vtex(20, 6, 6, 1, bytes(64)))
        self.assertEqual(t.fmt, "BC7")
        self.assertEqual(t.mip_size(0), 2 * 2 * 16)  # 6x6 -> 2x2 blocks


class TestKeyValues(unittest.TestCase):
    TEXT = '''// comment
"de_test"
{
    "pos_x"     "-2476"  // upper left
    "pos_y"     "3239"
    "scale"     "4.4"
    "verticalsections"
    {
        "default" { "AltitudeMax" "10000" "AltitudeMin" "-495" }
        "lower"   { "AltitudeMax" "-495" "AltitudeMin" "-10000" }
    }
}'''

    def test_parse_and_overview(self):
        kv = keyvalues.parse(self.TEXT.encode())
        self.assertEqual(kv["de_test"]["scale"], "4.4")
        ov = game.Overview(kv["de_test"])
        self.assertEqual(ov.radar_to_world(0, 0), (-2476.0, 3239.0))
        x, y = ov.radar_to_world(512, 512)
        self.assertAlmostEqual(x, -2476 + 512 * 4.4)
        self.assertAlmostEqual(y, 3239 - 512 * 4.4)
        px, py = ov.world_to_radar(x, y)
        self.assertAlmostEqual(px, 512)
        self.assertAlmostEqual(py, 512)
        self.assertEqual([s[0] for s in ov.sections], ["default", "lower"])

    def test_errors(self):
        with self.assertRaises(keyvalues.KeyValuesError):
            keyvalues.parse('"a" { "b" "c"')
        with self.assertRaises(keyvalues.KeyValuesError):
            keyvalues.parse('}')


if __name__ == "__main__":
    unittest.main()
