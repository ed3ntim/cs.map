# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Modal radar picker: draw region boxes as rectangles on the radar.

The radar is drawn as a 2D overlay over the 3D Viewport. Every dragged
rectangle becomes a region box (empty) at its world position, with the
Z range of the shown radar level (see ``region.box_z``). The viewport stays navigable (middle
mouse, wheel); the boxes can be edited afterwards like any object.
"""

import blf
import bpy
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader
from mathutils import Vector

from .. import utils

RADAR_PX = 1024.0
MIN_DRAG = 4            # px on screen: smaller drags are clicks, no box
FILL = 0.9              # overlay size relative to the shorter region side
HELP = ("Drag: add box   Backspace: undo   Tab: level   "
        "Enter / Right click: done   Esc: cancel")


def _overlay_rect(region):
    """(x0, y0, size) of the radar square in region pixels, centred."""
    size = min(region.width, region.height) * FILL
    return (region.width - size) / 2, (region.height - size) / 2, size


def screen_to_radar(rect, x, y):
    """Region pixel -> radar pixel (1024 px, origin top left), clamped."""
    x0, y0, size = rect
    px = (x - x0) / size * RADAR_PX
    py = (y0 + size - y) / size * RADAR_PX
    return min(max(px, 0.0), RADAR_PX), min(max(py, 0.0), RADAR_PX)


def radar_to_screen(rect, px, py):
    x0, y0, size = rect
    return x0 + px / RADAR_PX * size, y0 + size - py / RADAR_PX * size


class CSMAP_OT_region_draw(bpy.types.Operator):
    bl_idname = "cs_map.region_draw"
    bl_label = "Draw on Radar"
    bl_description = ("Show the radar over the viewport and drag rectangles on it; "
                      "each one becomes a region box")
    bl_options = {"REGISTER", "UNDO"}

    map_id: bpy.props.StringProperty(name="Map")

    @classmethod
    def poll(cls, context):
        return context.area is not None and context.area.type == "VIEW_3D"

    # -- setup ---------------------------------------------------------------

    def invoke(self, context, event):
        from ..importer import region as picker
        from ..source2 import region as regions
        from . import _map_id
        g = utils.open_game()
        self.map = _map_id(context, self.map_id)
        if g is None or not self.map:
            self.report({"ERROR"}, "No map selected")
            return {"CANCELLED"}
        self.ov = g.overview(self.map)
        paths = g.radar_paths(self.map)
        if self.ov is None or not paths:
            self.report({"ERROR"}, f"{self.map}: no radar image")
            return {"CANCELLED"}
        try:
            self.levels = [(level, picker.radar_image(g, self.map, level, path)) for level, path in paths]
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.world_z = picker.world_z(g, self.map)
        self.floors = regions.nav_floors(g, self.map) if len(self.ov.sections) > 1 else None
        self.textures = {}
        self.level = 0
        self.scale = utils.unit_scale()
        self.start = None        # drag start, region pixels
        self.mouse = (0, 0)
        self.added = []          # names of boxes added in this run
        self.region = context.region
        self._handle = bpy.types.SpaceView3D.draw_handler_add(self._draw, (), "WINDOW", "POST_PIXEL")
        context.window_manager.modal_handler_add(self)
        context.area.tag_redraw()
        return {"RUNNING_MODAL"}

    def _finish(self, context):
        bpy.types.SpaceView3D.draw_handler_remove(self._handle, "WINDOW")
        context.area.tag_redraw()

    # -- events --------------------------------------------------------------

    def modal(self, context, event):
        context.area.tag_redraw()
        if event.type in {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE", "TRACKPADPAN", "TRACKPADZOOM"}:
            return {"PASS_THROUGH"}
        if event.type == "MOUSEMOVE":
            self.mouse = (event.mouse_region_x, event.mouse_region_y)
            return {"RUNNING_MODAL"}
        if event.type == "LEFTMOUSE":
            pos = (event.mouse_region_x, event.mouse_region_y)
            if event.value == "PRESS":
                self.start = pos
            elif event.value == "RELEASE" and self.start is not None:
                self._add_box(context, self.start, pos)
                self.start = None
            return {"RUNNING_MODAL"}
        if event.value != "PRESS":
            return {"RUNNING_MODAL"}
        if event.type == "BACK_SPACE":
            self._undo(context)
        elif event.type == "TAB" and len(self.levels) > 1:
            self.level = (self.level + 1) % len(self.levels)
        elif event.type in {"RET", "NUMPAD_ENTER", "RIGHTMOUSE", "SPACE"}:
            self._finish(context)
            if self.added:
                from . import region_only_on
                region_only_on(context)
            self.report({"INFO"}, f"{len(self.added)} box(es) added")
            return {"FINISHED"}
        elif event.type == "ESC":
            while self.added:
                self._undo(context)
            self._finish(context)
            return {"CANCELLED"}
        return {"RUNNING_MODAL"}

    def _add_box(self, context, a, b):
        from ..importer import region as picker
        from ..source2 import region as regions
        if abs(a[0] - b[0]) < MIN_DRAG or abs(a[1] - b[1]) < MIN_DRAG:
            return
        rect = _overlay_rect(self.region)
        level = self.levels[self.level][0]
        lo, hi = regions.radar_box(self.ov, screen_to_radar(rect, *a), screen_to_radar(rect, *b), self.world_z)
        lo[2], hi[2] = regions.box_z(self.ov.sections, level, self.world_z, self.floors, lo, hi)
        obj = picker.add_box(context, self.map, lo, hi, self.scale, name=f"{self.map} box")
        self.added.append(obj.name)

    def _undo(self, context):
        if not self.added:
            return
        obj = bpy.data.objects.get(self.added.pop())
        if obj is not None:
            bpy.data.objects.remove(obj)

    # -- drawing -------------------------------------------------------------

    def _texture(self):
        level, img = self.levels[self.level]
        if level not in self.textures:
            self.textures[level] = gpu.texture.from_image(img)
        return self.textures[level]

    def _box_rects(self):
        """Screen rectangles of all region boxes of the map (XY footprint)."""
        from ..importer import region as picker
        rect = _overlay_rect(self.region)
        out = []
        for o in picker.boxes(bpy.context.scene, self.map):
            pts = [o.matrix_world @ Vector((x, y, 0)) for x in (-1, 1) for y in (-1, 1)]
            xy = np.array([(p.x / self.scale, p.y / self.scale) for p in pts])
            corners = []
            for wx, wy in ((xy[:, 0].min(), xy[:, 1].min()), (xy[:, 0].max(), xy[:, 1].max())):
                px, py = self.ov.world_to_radar(wx, wy)
                corners.append(radar_to_screen(rect, px, py))
            out.append((corners[0], corners[1], o.name in self.added))
        return out

    def _draw(self):
        if bpy.context.region != self.region:
            return
        x0, y0, size = _overlay_rect(self.region)
        gpu.state.blend_set("ALPHA")
        flat = gpu.shader.from_builtin("UNIFORM_COLOR")
        # dim the viewport, then the radar
        quad = ((0, 0), (self.region.width, 0), (self.region.width, self.region.height), (0, self.region.height))
        flat.uniform_float("color", (0.0, 0.0, 0.0, 0.7))
        batch_for_shader(flat, "TRI_FAN", {"pos": quad}).draw(flat)
        img = gpu.shader.from_builtin("IMAGE")
        sq = ((x0, y0), (x0 + size, y0), (x0 + size, y0 + size), (x0, y0 + size))
        img.uniform_sampler("image", self._texture())
        batch_for_shader(img, "TRI_FAN", {"pos": sq, "texCoord": ((0, 0), (1, 0), (1, 1), (0, 1))}).draw(img)
        # boxes: existing grey, new orange, the one being dragged white
        rects = [(a, b, (1.0, 0.55, 0.1, 1.0) if new else (0.8, 0.8, 0.8, 0.9)) for a, b, new in self._box_rects()]
        if self.start is not None:
            rects.append((self.start, self.mouse, (1.0, 1.0, 1.0, 1.0)))
        for (ax, ay), (bx, by), col in rects:
            loop = ((ax, ay), (bx, ay), (bx, by), (ax, by))
            flat.uniform_float("color", col[:3] + (0.18,))
            batch_for_shader(flat, "TRI_FAN", {"pos": loop}).draw(flat)
            flat.uniform_float("color", col)
            batch_for_shader(flat, "LINE_LOOP", {"pos": loop}).draw(flat)
        gpu.state.blend_set("NONE")
        # caption
        level = self.levels[self.level][0]
        text = f"{self.map}  |  level: {level}" if len(self.levels) > 1 else self.map
        blf.size(0, 14)
        blf.color(0, 1, 1, 1, 1)
        blf.position(0, x0 + 8, y0 + size - 22, 0)      # inside the radar square, clear of the header
        blf.draw(0, text)
        blf.position(0, x0 + 8, y0 + 8, 0)
        blf.draw(0, HELP)


_classes = (CSMAP_OT_region_draw,)
