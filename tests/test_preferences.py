# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Add-on preferences: uninstall button, settings migration, host mode.
The real install/uninstall round trip needs an isolated user folder
(BLENDER_USER_RESOURCES), so here only the location lookup and the
operator are checked."""

import os
import sys
import tempfile
import types
import unittest

import bpy

from cs_map import preferences as P
from cs_map import utils

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class UninstallTest(unittest.TestCase):
    def test_legacy_location(self):
        # The test runner enables the add-on from the repo (legacy module).
        self.assertEqual(P.install_location(bpy.context), ("LEGACY", None, "cs_map"))

    def test_operator_available(self):
        self.assertTrue(hasattr(bpy.ops.cs_map, "uninstall"))
        self.assertTrue(bpy.ops.cs_map.uninstall.poll())

    def test_extension_location(self):
        repos = bpy.context.preferences.extensions.repos
        index = next(i for i, r in enumerate(repos) if r.module == "user_default")
        old = P.ADDON_ID
        try:
            P.ADDON_ID = "bl_ext.user_default.cs_map"
            self.assertEqual(P.install_location(bpy.context), ("EXTENSION", index, "cs_map"))
            P.ADDON_ID = "bl_ext.no_such_repo.cs_map"
            self.assertIsNone(P.install_location(bpy.context))
        finally:
            P.ADDON_ID = old


class MigrationTest(unittest.TestCase):
    def test_old_values_move_into_settings(self):
        prefs = bpy.context.preferences.addons[utils.ADDON_ID].preferences
        saved = {k: getattr(prefs.settings, k) for k in P.SETTINGS_KEYS}
        try:
            # as stored by 1.0.0: values on the preferences themselves
            prefs.migrated = False
            prefs.cs2_path, prefs.cache_path, prefs.workshop_maps = "C:/cs2", "C:/cache", False
            prefs.units, prefs.texture_size = "SOURCE", "512"
            self.assertTrue(P.migrate(prefs))
            st = prefs.settings
            self.assertEqual((st.cs2_path, st.cache_path, st.workshop_maps, st.units, st.texture_size),
                             ("C:/cs2", "C:/cache", False, "SOURCE", "512"))
            self.assertEqual((prefs.cs2_path, prefs.cache_path, prefs.units), ("", "", "METERS"))
            self.assertEqual(utils.prefs(), st)
            self.assertEqual(utils.texture_size(), 512)
            self.assertEqual(utils.unit_scale(), 1.0)
            st["cache_path"] = "C:/new"
            self.assertFalse(P.migrate(prefs), "only once")
            self.assertEqual(st.cache_path, "C:/new")
        finally:
            for k, v in saved.items():
                if k in ("units", "texture_size"):
                    setattr(prefs.settings, k, v)
                else:
                    prefs.settings[k] = v


class FakeHost:
    """Minimal cs.blend host: one settings instance per module on the
    window manager, user folders in a temp dir."""

    def __init__(self, folder):
        self.folder = folder

    def add(self, module):
        bpy.types.WindowManager.fake_host_cs_map = bpy.props.PointerProperty(type=module.SETTINGS)

    def settings(self, module_id):
        if module_id != "cs_map":
            return None
        return getattr(bpy.context.window_manager, "fake_host_cs_map", None)

    def user_path(self, module_id, sub="", create=True):
        path = os.path.join(self.folder, module_id, sub)
        if create:
            os.makedirs(path, exist_ok=True)
        return path


class HostModeTest(unittest.TestCase):
    """The package as sub-module of a host package (fakehost.modules), with
    the standalone add-on disabled meanwhile (same operator names)."""

    def setUp(self):
        import addon_utils
        addon_utils.disable("cs_map", default_set=True)
        pkg = types.ModuleType("fakehost")
        pkg.__path__ = []
        mods = types.ModuleType("fakehost.modules")
        mods.__path__ = [ROOT]
        sys.modules["fakehost"], sys.modules["fakehost.modules"] = pkg, mods
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        import addon_utils
        for key in [k for k in sys.modules if k == "fakehost" or k.startswith("fakehost.")]:
            del sys.modules[key]
        if hasattr(bpy.types.WindowManager, "fake_host_cs_map"):
            del bpy.types.WindowManager.fake_host_cs_map
        addon_utils.enable("cs_map", default_set=True)
        self.tmp.cleanup()

    def test_register_twice_under_a_host(self):
        import importlib
        mod = importlib.import_module("fakehost.modules.cs_map")
        hutils = importlib.import_module("fakehost.modules.cs_map.utils")
        self.assertEqual(hutils.ADDON_ID, "fakehost.modules.cs_map")
        for _ in range(2):
            host = FakeHost(self.tmp.name)
            mod.register(host)
            host.add(mod)
            try:
                bpy.ops.cs_map.import_map.get_rna_type()
                with self.assertRaises(KeyError):  # no uninstall button under a host
                    bpy.ops.cs_map.uninstall.get_rna_type()
                self.assertIsNone(bpy.context.preferences.addons.get(hutils.ADDON_ID))
                settings = hutils.prefs()
                self.assertEqual(settings, bpy.context.window_manager.fake_host_cs_map)
                settings.texture_size = "1024"
                self.assertEqual(hutils.texture_size(), 1024)
                cache = hutils.cache_dir()
                self.assertTrue(os.path.isdir(cache))
                self.assertTrue(cache.startswith(self.tmp.name))
                self.assertTrue(callable(mod.draw_prefs))
            finally:
                del bpy.types.WindowManager.fake_host_cs_map
                mod.unregister()
            self.assertIsNone(hutils.get_host())
            with self.assertRaises(KeyError):
                bpy.ops.cs_map.import_map.get_rna_type()


if __name__ == "__main__":
    unittest.main()
