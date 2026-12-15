# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Operators."""

import os

import bpy

from .. import utils
from ..library import maps
from ..properties import COMPRESS_TIP, LIGHTING_MODES, QUALITIES, WEATHERS


class CSMAP_OT_refresh_maps(bpy.types.Operator):
    bl_idname = "cs_map.refresh_maps"
    bl_label = "Refresh Maps"
    bl_description = "Scan the CS2 install for maps again"

    def execute(self, context):
        utils.close_game()
        n = maps.refresh(context)
        if not n:
            self.report({"WARNING"}, context.window_manager.cs_map.status)
            return {"CANCELLED"}
        self.report({"INFO"}, f"{n} maps found")
        return {"FINISHED"}


class CSMAP_OT_open_cache(bpy.types.Operator):
    bl_idname = "cs_map.open_cache"
    bl_label = "Open Cache Folder"
    bl_description = "Open the folder with converted textures and radar images"

    def execute(self, context):
        path = utils.cache_dir()
        bpy.ops.wm.path_open(filepath=path)
        return {"FINISHED"} if os.path.isdir(path) else {"CANCELLED"}


class CSMAP_OT_clear_cache(bpy.types.Operator):
    bl_idname = "cs_map.clear_cache"
    bl_label = "Clear Texture Cache"
    bl_description = ("Delete the converted textures (they are rebuilt from the CS2 install on the next "
                      "import). Images used in open files must be reloaded afterwards")

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        import shutil
        folder = os.path.join(utils.cache_dir(), "textures")
        size = 0
        for root, _dirs, files in os.walk(folder):
            size += sum(os.path.getsize(os.path.join(root, f)) for f in files)
        shutil.rmtree(folder, ignore_errors=True)
        self.report({"INFO"}, f"Texture cache cleared ({size / 2**30:.1f} GB)")
        return {"FINISHED"}


class CSMAP_OT_import_map(bpy.types.Operator):
    bl_idname = "cs_map.import_map"
    bl_label = "Import Map"
    bl_description = "Import the selected map from the CS2 install"
    bl_options = {"REGISTER", "UNDO"}

    map_id: bpy.props.StringProperty(name="Map", description="Map name, e.g. de_dust2 (default: selected)")
    collision: bpy.props.BoolProperty(name="Collision", description="Also import the world collision")
    nav: bpy.props.BoolProperty(name="Nav Mesh", description="Also import the bot navigation mesh")
    lighting: bpy.props.BoolProperty(name="Lighting", default=True,
                                     description="Lights, sun and sky; sets the scene world and exposure")
    fog: bpy.props.BoolProperty(name="Fog", default=True, description="Map fog as compositor step (needs Lighting)")
    lighting_mode: bpy.props.EnumProperty(name="Lighting Mode", default="RELIT", items=LIGHTING_MODES)
    quality: bpy.props.EnumProperty(name="Texture Quality", default="FULL", items=QUALITIES)
    compress: bpy.props.BoolProperty(name="Compress Textures", description=COMPRESS_TIP)
    region: bpy.props.BoolProperty(name="Region Only",
                                   description="Import only what lies in the region boxes of this map")
    skybox: bpy.props.BoolProperty(name="3D Sky", default=True,
                                   description="Also import the 3D skybox, if the map ships one as its own map "
                                               "(Workshop and some community maps; official maps have none)")

    weather: bpy.props.EnumProperty(name="Weather", default="ORIGINAL", items=WEATHERS)
    sounds: bpy.props.BoolProperty(name="Sounds",
                                   description="Soundscapes and ambient sounds of the map as speakers")
    volume: bpy.props.BoolProperty(name="Irradiance Volume",
                                   description="Bake an irradiance volume for EEVEE interiors (Relit only)")

    def execute(self, context):
        from ..importer.scene import MapImporter
        g = utils.open_game()
        if g is None:
            self.report({"ERROR"}, "CS2 install not found, set the path in the add-on preferences")
            return {"CANCELLED"}
        map_id = self.map_id
        if not map_id:
            item = context.window_manager.cs_map.active_item()
            map_id = item.map_id if item else ""
        if not map_id or g.map_vpk(map_id) is None:
            self.report({"ERROR"}, f"Map not found: {map_id or '(none selected)'}")
            return {"CANCELLED"}
        area = None
        if self.region:
            from ..importer import region as picker
            area = picker.scene_region(context.scene, map_id, utils.unit_scale())
            if area is None:
                self.report({"ERROR"}, f"No region boxes for {map_id}: add a box or a callout first")
                return {"CANCELLED"}
        wm = context.window_manager
        wm.progress_begin(0, 1000)

        def progress(fraction, text):
            wm.progress_update(int(fraction * 1000))
            if context.workspace is not None:
                context.workspace.status_text_set(f"cs.map: {map_id}: {text}")

        try:
            imp = MapImporter(g, map_id, progress=progress, collision=self.collision, nav=self.nav,
                              lighting=self.lighting, fog=self.fog, baked=self.lighting_mode == "BAKED",
                              region=area, skybox=self.skybox, rain=self.weather != "OFF", sounds=self.sounds,
                              volume=self.volume, quality=self.quality, compress=self.compress,
                              weather="RAIN" if self.weather == "RAIN" else "ORIGINAL")
            imp.run(context)
            if imp.skybox_root is not None:
                _fit_clip_end(context, imp.skybox_root)
        finally:
            wm.progress_end()
            if context.workspace is not None:
                context.workspace.status_text_set(None)
        level = {"WARNING"} if imp.stats.failed else {"INFO"}
        self.report(level, f"{map_id}: {imp.stats}")
        return {"FINISHED"}


def _fit_clip_end(context, collection):
    """Raise the viewport clip distance so the scaled 3D skybox is visible."""
    from mathutils import Vector
    context.view_layer.update()     # matrix_world of the newly parented objects
    far = 0.0
    for o in collection.all_objects:
        if o.type == "MESH":
            for c in o.bound_box:
                far = max(far, (o.matrix_world @ Vector(c)).length)
    screen = context.screen
    for area in (screen.areas if screen else []):
        for space in area.spaces:
            if space.type == "VIEW_3D" and space.clip_end < far * 1.2:
                space.clip_end = far * 1.2


class CSMAP_OT_fast_viewport(bpy.types.Operator):
    bl_idname = "cs_map.fast_viewport"
    bl_label = "Fast Viewport"
    bl_description = ("Move around smoothly: viewports show a light copy of the imported maps without reflections, "
                      "fog, rain and live lights. Renders always use the full maps. Switching on can take a minute "
                      "on large maps, click again to switch back")
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        from ..importer import preview
        return bool(preview.maps(context.scene))

    def execute(self, context):
        from ..importer import preview
        roots = preview.maps(context.scene)
        if preview.active(context.scene):
            for root in roots:
                preview.remove(root)
            return {"FINISHED"}
        for root in roots:
            _fit_clip_end(context, preview.build(context, root))
        space = context.space_data
        if space is not None and space.type == "VIEW_3D" and space.shading.type == "SOLID":
            space.shading.type = "RENDERED"
        return {"FINISHED"}


def _map_id(context, explicit=""):
    if explicit:
        return explicit
    item = context.window_manager.cs_map.active_item()
    return item.map_id if item else ""


def region_only_on(context):
    """A region box was just added: import only the region from now on."""
    state = getattr(context.window_manager, "cs_map", None)
    if state is not None:
        state.import_region = True


class CSMAP_OT_region_picker(bpy.types.Operator):
    bl_idname = "cs_map.region_picker"
    bl_label = "Show Radar"
    bl_description = "Place the radar image at its world position, to draw region boxes over it in top view"
    bl_options = {"REGISTER", "UNDO"}

    map_id: bpy.props.StringProperty(name="Map")

    def execute(self, context):
        from ..importer import region as picker
        g = utils.open_game()
        map_id = _map_id(context, self.map_id)
        if g is None or not map_id:
            self.report({"ERROR"}, "No map selected")
            return {"CANCELLED"}
        try:
            planes = picker.radar_planes(context, g, map_id, utils.unit_scale())
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        if not picker.boxes(context.scene, map_id):
            # a first box in the middle of the radar, a quarter of its size
            lo = [min(v.co[i] for v in planes[0].data.vertices) for i in range(2)]
            hi = [max(v.co[i] for v in planes[0].data.vertices) for i in range(2)]
            s = utils.unit_scale()
            cx, cy = (lo[0] + hi[0]) / 2 / s, (lo[1] + hi[1]) / 2 / s
            rx, ry = (hi[0] - lo[0]) / 8 / s, (hi[1] - lo[1]) / 8 / s
            z0 = planes[0].location.z / s
            picker.add_box(context, map_id, (cx - rx, cy - ry, z0), (cx + rx, cy + ry, z0 + 1024.0), s)
        region_only_on(context)
        self.report({"INFO"}, "Radar placed; move and scale the box in top view (Numpad 7)")
        return {"FINISHED"}


class CSMAP_OT_region_box(bpy.types.Operator):
    bl_idname = "cs_map.region_box"
    bl_label = "Add Box"
    bl_description = "Add a region box at the 3D cursor"
    bl_options = {"REGISTER", "UNDO"}

    map_id: bpy.props.StringProperty(name="Map")
    size: bpy.props.FloatProperty(name="Size", default=1024.0, min=16.0, description="Edge length in game units")

    def execute(self, context):
        from ..importer import region as picker
        map_id = _map_id(context, self.map_id)
        if not map_id:
            return {"CANCELLED"}
        s = utils.unit_scale()
        c = [x / s for x in context.scene.cursor.location]
        h = self.size / 2
        obj = picker.add_box(context, map_id, (c[0] - h, c[1] - h, c[2] - h), (c[0] + h, c[1] + h, c[2] + h), s)
        for o in context.selected_objects:
            o.select_set(False)
        obj.select_set(True)
        context.view_layer.objects.active = obj
        region_only_on(context)
        return {"FINISHED"}


def _callout_items(self, context):
    from ..importer import region as picker
    map_id = _map_id(context, getattr(self, "map_id", ""))
    if map_id and map_id not in picker._callouts:     # called from a script, without invoke
        g = utils.open_game()
        if g is not None and g.map_vpk(map_id) is not None:
            picker.callouts(g, map_id)
    names = sorted(picker._callouts.get(map_id, {}))
    _callout_items.cache = [(n, n, "") for n in names] or [("", "(none)", "")]
    return _callout_items.cache


class CSMAP_OT_region_callout(bpy.types.Operator):
    bl_idname = "cs_map.region_callout"
    bl_label = "Add Callout"
    bl_description = "Add region boxes around a callout of the map (env_cs_place volumes, e.g. Long A)"
    bl_options = {"REGISTER", "UNDO"}
    bl_property = "callout"

    map_id: bpy.props.StringProperty(name="Map")
    callout: bpy.props.EnumProperty(name="Callout", items=_callout_items)

    def invoke(self, context, event):
        from ..importer import region as picker
        g = utils.open_game()
        map_id = _map_id(context, self.map_id)
        if g is None or not map_id:
            return {"CANCELLED"}
        picker.callouts(g, map_id)
        context.window_manager.invoke_search_popup(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        from ..importer import region as picker
        g = utils.open_game()
        map_id = _map_id(context, self.map_id)
        if g is None or not map_id or not self.callout:
            return {"CANCELLED"}
        boxes = picker.callouts(g, map_id).get(self.callout)
        if not boxes:
            self.report({"ERROR"}, f"Unknown callout: {self.callout}")
            return {"CANCELLED"}
        s = utils.unit_scale()
        for k, (lo, hi) in enumerate(boxes):
            picker.add_box(context, map_id, lo, hi, s, name=f"{map_id} {self.callout}")
        region_only_on(context)
        self.report({"INFO"}, f"{self.callout}: {len(boxes)} box(es)")
        return {"FINISHED"}


from . import radar_draw  # noqa: E402

_classes = (CSMAP_OT_refresh_maps, CSMAP_OT_open_cache, CSMAP_OT_clear_cache, CSMAP_OT_import_map,
            CSMAP_OT_fast_viewport, CSMAP_OT_region_picker, CSMAP_OT_region_box,
            CSMAP_OT_region_callout) + radar_draw._classes


def register():
    for c in _classes:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(_classes):
        bpy.utils.unregister_class(c)
