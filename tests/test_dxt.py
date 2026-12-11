# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Textures that stay compressed on the GPU."""

import os
import struct
import tempfile
import unittest

import bpy
import numpy as np

from cs_map import properties
from cs_map.importer.scene import MapImporter
from cs_map.library import dxt, textures


def smooth(alpha=255):
    y, x = np.mgrid[0:64, 0:128]
    return np.stack([x * 2, y * 3, 40 + x, np.full_like(x, alpha)], axis=2).astype(np.uint8)


class TestDxt(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def load(self, data, non_color=True):
        path = os.path.join(self.tmp.name, f"{len(os.listdir(self.tmp.name))}.dds")
        with open(path, "wb") as fh:
            fh.write(data)
        img = bpy.data.images.load(path)
        img.alpha_mode = "CHANNEL_PACKED"
        img.colorspace_settings.name = "Non-Color" if non_color else "sRGB"
        self.addCleanup(bpy.data.images.remove, img)
        return img

    def test_same_picture(self):
        for alpha, kind in ((255, b"DXT1"), (90, b"DXT5")):
            px = smooth(alpha)
            data = dxt.dds(px, False)
            self.assertEqual(data[84:88], kind)
            self.assertEqual(struct.unpack_from("<I", data, 28)[0], 8)      # all mips
            back = textures._pixels(self.load(data))
            self.assertLess(np.abs(back.astype(int) - px).mean(), 2.0)

    def test_one_color(self):
        for color in ((128, 128, 128), (13, 200, 77)):
            px = np.full((16, 16, 4), 255, np.uint8)
            px[:, :, :3] = color
            back = textures._pixels(self.load(dxt.dds(px, True)))
            self.assertLessEqual(np.abs(back.astype(int) - px).max(), 3)

    def test_noise_is_left_alone(self):
        noise = np.random.default_rng(1).integers(0, 255, (64, 64, 4), np.uint8)
        self.assertLess(dxt.quality(noise), textures.COMPRESS_QUALITY)
        self.assertGreater(dxt.quality(smooth()), textures.COMPRESS_QUALITY)

    def test_off_by_default(self):
        self.assertFalse(MapImporter(None, "x").compress)
        self.assertTrue(MapImporter(None, "x", compress=True).compress)
        self.assertFalse(properties.CSMAP_PG_state.bl_rna.properties["import_compress"].default)

    def test_compress(self):
        def dx10(px):
            h, w = px.shape[:2]
            head = struct.pack("<4sIIIIIII", b"DDS ", 124, 0x1007, h, w, w * 4, 0, 1) + b"\0" * 44
            head += struct.pack("<II4sIIIII", 32, 4, b"DX10", 0, 0, 0, 0, 0) + struct.pack("<IIIII", 0x1000, 0, 0, 0, 0)
            return head + struct.pack("<IIIII", 28, 3, 0, 1, 0) + px.tobytes()
        big = np.tile(smooth(), (8, 8, 1))
        noise = np.random.default_rng(1).integers(0, 255, (1024, 1024, 4), np.uint8)
        good, bad, small = self.load(dx10(big)), self.load(dx10(noise)), self.load(dx10(smooth()))
        sources = [i.filepath for i in (good, bad, small)]
        textures.compress([good, bad, small])
        self.assertTrue(good.filepath.endswith("_dxt.dds"))
        self.assertEqual(tuple(good.size), (1024, 512))
        self.assertEqual([bad.filepath, small.filepath], sources[1:])
        self.assertEqual(textures.compressed_file(sources[0], True), good.filepath)
        self.assertEqual(textures.compressed_file(sources[1], True), sources[1])


if __name__ == "__main__":
    unittest.main()
