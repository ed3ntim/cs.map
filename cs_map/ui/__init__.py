# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Sidebar UI (3D Viewport > N panel > cs.map)."""

import bpy

from ..importer import daytime, preview
from ..kit import ui
from ..library import radar
from ..properties import matches


class CSMAP_UL_maps(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        # name only: map id and size are in the box below the list
        layout.label(text=item.name, icon="COMMUNITY" if item.workshop else "WORLD")

    def draw_filter(self, context, layout):
        pass                    # search and source sit visibly above the list

    def filter_items(self, context, data, propname):
        state = context.window_manager.cs_map
        items = getattr(data, propname)
        flags = [self.bitflag_filter_item if matches(it, state.search, state.source) else 0
                 for it in items]
        return flags, []


class _Panel:
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "cs.map"


class CSMAP_PT_library(_Panel, bpy.types.Panel):
    bl_label = "Library"
    bl_idname = "CSMAP_PT_library"

    def draw(self, context):
        layout = self.layout
        state = context.window_manager.cs_map
        ui.search(layout, state, "cs_map.refresh_maps")
        if not state.maps:
            layout.label(text=state.status or "Scanning ...", icon="INFO")
            return
        if any(m.workshop for m in state.maps):
            layout.row(align=True).prop(state, "source", expand=True)
        layout.template_list("CSMAP_UL_maps", "", state, "maps", state, "active", rows=6)
        shown = sum(matches(m, state.search, state.source) for m in state.maps)
        ui.count(layout, shown, len(state.maps), "maps")
        item = state.active_item()
        if item is None:
            return
        icon_id = radar.icon(item.map_id)
        loading = not icon_id and not radar.is_loaded(item.map_id)
        if loading:
            radar.request(item.map_id)
        ui.info(layout, "cs_map_preview", item.name, (
            (f"{item.map_id}, {item.size_mb} MB", "INFO"),
            (f"Workshop item {item.workshop}" if item.workshop else "", "COMMUNITY"),
            ("Loading radar ..." if loading else "", "TIME"),
        ), icon_id)


class CSMAP_PT_import(_Panel, bpy.types.Panel):
    bl_label = "Import"
    bl_idname = "CSMAP_PT_import"

    @classmethod
    def poll(cls, context):
        return context.window_manager.cs_map.active_item() is not None

    def draw(self, context):
        layout = self.layout
        state = context.window_manager.cs_map
        item = state.active_item()

        # two per row: readable at the default sidebar width
        body = ui.section(layout, "cs_map_lighting", "Lighting")
        if body is not None:
            row = body.row(align=True)
            row.prop(state, "import_lighting", toggle=True)
            sub = row.row(align=True)
            sub.active = state.import_lighting
            sub.prop(state, "import_fog", toggle=True)
            row = body.row(align=True)
            row.active = state.import_lighting
            row.prop(state, "lighting_mode", expand=True)
            row = body.row()
            row.active = state.import_lighting and state.lighting_mode == "RELIT"
            row.prop(state, "import_volume")

        body = ui.section(layout, "cs_map_textures", "Textures")
        if body is not None:
            body.row(align=True).prop(state, "quality", expand=True)
            body.prop(state, "import_compress")

        body = ui.section(layout, "cs_map_weather", "Weather")
        if body is not None:
            body.row(align=True).prop(state, "weather", expand=True)

        body = ui.section(layout, "cs_map_extras", "Extras", closed=True)
        if body is not None:
            row = body.row(align=True)
            row.prop(state, "import_skybox", toggle=True)
            row.prop(state, "import_sounds", toggle=True)
            row = body.row(align=True)
            row.prop(state, "import_collision", toggle=True)
            row.prop(state, "import_nav", toggle=True)

        body = ui.section(layout, "cs_map_region", "Region", closed=True)
        if body is not None:
            body.prop(state, "import_region")
            body.operator("cs_map.region_draw", icon="SELECT_SET").map_id = item.map_id
            row = body.row(align=True)
            row.operator("cs_map.region_picker", text="Radar", icon="IMAGE_DATA").map_id = item.map_id
            row.operator("cs_map.region_box", text="Box", icon="CUBE").map_id = item.map_id
            row.operator("cs_map.region_callout", text="Callout", icon="VIEWZOOM").map_id = item.map_id

        # a folded section must not hide that only a part gets imported
        text = "Import Region" if state.import_region else "Import Map"
        op = ui.primary(layout, "cs_map.import_map", text, "IMPORT")
        op.map_id = item.map_id
        op.collision = state.import_collision
        op.nav = state.import_nav
        op.lighting = state.import_lighting
        op.fog = state.import_fog
        op.lighting_mode = state.lighting_mode
        op.quality = state.quality
        op.compress = state.import_compress
        op.region = state.import_region
        op.skybox = state.import_skybox
        op.weather = state.weather
        op.sounds = state.import_sounds
        op.volume = state.import_volume


class CSMAP_PT_active(_Panel, bpy.types.Panel):
    bl_label = "Active Map"
    bl_idname = "CSMAP_PT_active"

    @classmethod
    def poll(cls, context):
        return bool(preview.maps(context.scene))

    def draw(self, context):
        layout = self.layout
        for coll in preview.maps(context.scene):
            layout.label(text=coll.name, icon="WORLD")
        layout.operator("cs_map.fast_viewport", icon="VIEW3D", depress=preview.active(context.scene))
        # time of day of the imported map (#78, experimental)
        day = context.scene.cs_map_daytime
        row = layout.row(align=True)
        row.prop(day, "enabled", text="", icon="TIME")
        sub = row.row(align=True)
        sub.active = day.enabled
        sub.prop(day, "hour", text=f"Time of Day: {daytime.phase(day.hour)}" if day.enabled else "Time of Day")


_classes = (CSMAP_UL_maps, CSMAP_PT_library, CSMAP_PT_import, CSMAP_PT_active)


def register():
    for c in _classes:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(_classes):
        bpy.utils.unregister_class(c)
