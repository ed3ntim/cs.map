# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Sidebar UI (3D Viewport > N panel > cs.map)."""

import bpy

from ..importer import daytime, preview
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


class CSMAP_PT_main(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "cs.map"
    bl_label = "CS2 Maps"

    def draw(self, context):
        layout = self.layout
        state = context.window_manager.cs_map
        row = layout.row(align=True)
        row.label(text=state.status or "Scanning ...", icon="INFO")
        row.operator("cs_map.refresh_maps", text="", icon="FILE_REFRESH")
        if not state.maps:
            self.draw_fast(context, layout)
            return
        col = layout.column(align=True)
        col.prop(state, "search", text="", icon="VIEWZOOM")
        if any(m.workshop for m in state.maps):
            col.row(align=True).prop(state, "source", expand=True)
        layout.template_list("CSMAP_UL_maps", "", state, "maps", state, "active", rows=8)
        item = state.active_item()
        if item is None:
            self.draw_fast(context, layout)
            return
        box = layout.box()
        row = box.row()
        row.label(text=item.name)
        sub = row.row()
        sub.alignment = "RIGHT"
        sub.label(text=f"{item.map_id}, {item.size_mb} MB")
        if item.workshop:
            box.label(text=f"Workshop item {item.workshop}", icon="COMMUNITY")
        icon_id = radar.icon(item.map_id)
        if icon_id:
            box.template_icon(icon_value=icon_id, scale=10.0)
        elif radar.is_loaded(item.map_id):
            box.label(text="No radar image", icon="INFO")
        else:
            radar.request(item.map_id)
            box.label(text="Loading radar ...", icon="TIME")

        # two per row: readable at the default sidebar width
        col = self.section(box, "Lighting", "LIGHT_SUN")
        row = col.row(align=True)
        row.prop(state, "import_lighting", toggle=True)
        sub = row.row(align=True)
        sub.active = state.import_lighting
        sub.prop(state, "import_fog", toggle=True)
        row = col.row(align=True)
        row.active = state.import_lighting
        row.prop(state, "lighting_mode", expand=True)
        row = col.row(align=True)
        row.active = state.import_lighting and state.lighting_mode == "RELIT"
        row.prop(state, "import_volume", toggle=True)

        col = self.section(box, "Textures", "TEXTURE")
        col.row(align=True).prop(state, "quality", expand=True)
        col.prop(state, "import_compress", toggle=True)

        col = self.section(box, "Weather", "MOD_FLUID")
        col.row(align=True).prop(state, "weather", expand=True)

        col = self.section(box, "Extras", "ADD")
        row = col.row(align=True)
        row.prop(state, "import_skybox", toggle=True)
        row.prop(state, "import_sounds", toggle=True)
        row = col.row(align=True)
        row.prop(state, "import_collision", toggle=True)
        row.prop(state, "import_nav", toggle=True)

        header, body = box.panel("cs_map_region", default_closed=True)
        header.prop(state, "import_region", text="")
        header.label(text="Region Only" if state.import_region else "Region", icon="SELECT_SET")
        if body is not None:
            body.operator("cs_map.region_draw", icon="SELECT_SET").map_id = item.map_id
            r = body.row(align=True)
            r.operator("cs_map.region_picker", text="Radar", icon="IMAGE_DATA").map_id = item.map_id
            r.operator("cs_map.region_box", text="Box", icon="CUBE").map_id = item.map_id
            r.operator("cs_map.region_callout", text="Callout", icon="VIEWZOOM").map_id = item.map_id

        row = box.row()
        row.scale_y = 1.6
        op = row.operator("cs_map.import_map", icon="IMPORT")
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
        self.draw_fast(context, box)

    @staticmethod
    def section(layout, title, icon):
        col = layout.column(align=True)
        col.label(text=title, icon=icon)
        return col

    def draw_fast(self, context, layout):
        if preview.maps(context.scene):
            layout.operator("cs_map.fast_viewport", icon="VIEW3D", depress=preview.active(context.scene))
            # time of day of the imported map (#78, experimental)
            day = context.scene.cs_map_daytime
            row = layout.row(align=True)
            row.prop(day, "enabled", text="", icon="TIME")
            sub = row.row(align=True)
            sub.active = day.enabled
            sub.prop(day, "hour", text=f"Time of Day: {daytime.phase(day.hour)}" if day.enabled else "Time of Day")


_classes = (CSMAP_UL_maps, CSMAP_PT_main)


def register():
    for c in _classes:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(_classes):
        bpy.utils.unregister_class(c)
