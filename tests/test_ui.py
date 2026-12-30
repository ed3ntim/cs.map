# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Sidebar: map list search and source filter, Region Only switched on
when a region box is added."""

import unittest

import bpy

from cs_map.importer import region as picker
from cs_map.properties import matches


class TestMapFilter(unittest.TestCase):
    def setUp(self):
        self.state = bpy.context.window_manager.cs_map
        self.saved = [(m.name, m.map_id, m.workshop) for m in self.state.maps]
        self.state.maps.clear()
        for name, map_id, ws in (("Dust II", "de_dust2", ""), ("Ancient Night", "de_ancient_night", ""),
                                 ("Aim Map", "aim_map_x", "123456")):
            it = self.state.maps.add()
            it.name, it.map_id, it.workshop = name, map_id, ws

    def tearDown(self):
        self.state.maps.clear()
        for name, map_id, ws in self.saved:
            it = self.state.maps.add()
            it.name, it.map_id, it.workshop = name, map_id, ws
        self.state.search = ""
        self.state.source = "ALL"

    def shown(self, search="", source="ALL"):
        return [m.map_id for m in self.state.maps if matches(m, search, source)]

    def test_source(self):
        self.assertEqual(self.shown(), ["de_dust2", "de_ancient_night", "aim_map_x"])
        self.assertEqual(self.shown(source="OFFICIAL"), ["de_dust2", "de_ancient_night"])
        self.assertEqual(self.shown(source="WORKSHOP"), ["aim_map_x"])

    def test_search_title_and_id(self):
        self.assertEqual(self.shown("dust"), ["de_dust2"])
        self.assertEqual(self.shown("DE_ANCIENT"), ["de_ancient_night"])
        self.assertEqual(self.shown("night ancient"), ["de_ancient_night"])
        self.assertEqual(self.shown("aim", "OFFICIAL"), [])

    def test_uilist_flags(self):
        from cs_map.ui import CSMAP_UL_maps
        self.state.search = "an"
        ul = type("UL", (), {"bitflag_filter_item": 1 << 30})()
        flags, order = CSMAP_UL_maps.filter_items(ul, bpy.context, self.state, "maps")
        self.assertEqual([bool(f) for f in flags], [False, True, False])
        self.assertEqual(order, [])


class TestPanels(unittest.TestCase):
    def test_all_panels(self):
        from cs_map import ui
        from panel_probe import draw
        state = bpy.context.window_manager.cs_map
        saved = [(m.name, m.map_id) for m in state.maps]
        state.maps.clear()
        self.assertEqual(draw(ui.CSMAP_PT_import), [])
        draw(ui.CSMAP_PT_library)    # nothing found: only the status
        item = state.maps.add()
        item.name, item.map_id, state.active = "Test", "de_test", 0
        coll = bpy.data.collections.new("de_test")
        coll["cs_map_map"] = "de_test"
        bpy.context.scene.collection.children.link(coll)
        try:
            self.assertIn(("list", "CSMAP_UL_maps"), draw(ui.CSMAP_PT_library))
            self.assertEqual(draw(ui.CSMAP_PT_import)[-1], ("operator", "cs_map.import_map"))
            self.assertIn(("operator", "cs_map.fast_viewport"), draw(ui.CSMAP_PT_active))
        finally:
            bpy.data.collections.remove(coll)
            state.maps.clear()
            for name, map_id in saved:
                item = state.maps.add()
                item.name, item.map_id = name, map_id


class TestRegionOnlyAuto(unittest.TestCase):
    def setUp(self):
        self.state = bpy.context.window_manager.cs_map
        self.state.import_region = False

    def tearDown(self):
        self.state.import_region = False
        for o in picker.boxes(bpy.context.scene, "de_test"):
            bpy.data.objects.remove(o)

    def test_add_box_switches_on(self):
        self.assertEqual(bpy.ops.cs_map.region_box(map_id="de_test"), {"FINISHED"})
        self.assertTrue(picker.boxes(bpy.context.scene, "de_test"))
        self.assertTrue(self.state.import_region)


class TestCalloutFromScript(unittest.TestCase):
    """Other tools call the operator without its search popup (no invoke)."""

    def test_callout_by_name(self):
        from cs_map import utils
        g = utils.open_game()
        if g is None or g.map_vpk("de_mirage") is None:
            self.skipTest("de_mirage not installed")
        picker._callouts.pop("de_mirage", None)
        try:
            self.assertEqual(bpy.ops.cs_map.region_callout(map_id="de_mirage", callout="BombsiteA"), {"FINISHED"})
            self.assertTrue(picker.boxes(bpy.context.scene, "de_mirage"))
        finally:
            for o in picker.boxes(bpy.context.scene, "de_mirage"):
                bpy.data.objects.remove(o)
            bpy.context.window_manager.cs_map.import_region = False


if __name__ == "__main__":
    unittest.main()
