# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Import quality: resolution of textures and lightmaps."""

import os
import tempfile
import unittest
from unittest import mock

import bpy

from cs_map import properties, utils
from cs_map.importer import baked
from cs_map.importer.scene import MapImporter
from cs_map.library import textures


class TestQuality(unittest.TestCase):
    def test_sizes(self):
        self.assertEqual([utils.scaled_size(2048, q) for q in utils.QUALITIES], [2048, 1024, 512, 256])
        # original resolution stays unlimited, the steps start at the game's largest textures
        self.assertEqual([utils.scaled_size(0, q) for q in utils.QUALITIES], [0, 2048, 1024, 512])
        self.assertEqual([baked.lightmap_size(q) for q in utils.QUALITIES], [4096, 2048, 1024, 1024])

    def test_options_match(self):
        self.assertEqual(tuple(i[0] for i in properties.QUALITIES), utils.QUALITIES)

    def test_importer(self):
        full = MapImporter(None, "x").texture_size
        self.assertEqual(MapImporter(None, "x", quality="HALF").texture_size, utils.scaled_size(full, "HALF"))
        # a 3D skybox gets the size of its map, not scaled twice
        self.assertEqual(MapImporter(None, "x", quality="HALF", texture_size=512).texture_size, 512)

    def test_shrinks_without_mips(self):
        """Lightmaps ship no small mips: the copy is scaled, values stay (also above 1)."""
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "lm.exr")
            img = bpy.data.images.new("lm", 64, 32, float_buffer=True)
            img.colorspace_settings.name = "Non-Color"
            img.pixels.foreach_set([3.0, 0.5, 0.1, 1.0] * (64 * 32))
            img.filepath_raw, img.file_format = src, "OPEN_EXR"
            img.save()
            bpy.data.images.remove(img)
            game = mock.Mock(**{"origin.return_value": ""})
            with mock.patch.object(textures, "dds_file", return_value=src),                     mock.patch.object(textures, "cache_file", lambda p, mip, ext, o="": os.path.join(tmp, mip + ext)):
                self.assertEqual(textures.data_file(game, "lm.vtex_c", max_size=64), src)
                small = bpy.data.images.load(textures.data_file(game, "lm.vtex_c", max_size=16))
            small.colorspace_settings.name = "Non-Color"
            self.assertEqual(tuple(small.size), (16, 8))
            for got, want in zip(small.pixels[:3], (3.0, 0.5, 0.1)):
                self.assertAlmostEqual(got, want, places=2)
            bpy.data.images.remove(small)
