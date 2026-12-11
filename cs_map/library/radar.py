# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Radar (minimap) previews for the sidebar."""

import bpy
import bpy.utils.previews

from .. import utils
from . import textures

_previews = None
_loaded = {}     # map_id -> ImagePreview or None (no radar)
_pending = []


def icon(map_id):
    """Icon id of the radar preview, 0 while not loaded or if there is none
    (also 0 in background mode, where Blender assigns no icons)."""
    pv = _loaded.get(map_id)
    return pv.icon_id if pv is not None else 0


def is_loaded(map_id):
    return map_id in _loaded


def load(map_id):
    """Load the radar preview now. Returns the ImagePreview or None."""
    if map_id in _loaded:
        return _loaded[map_id]
    g = utils.open_game()
    pv = None
    if g is not None and _previews is not None:
        paths = g.radar_paths(map_id)
        if paths:
            try:
                png = textures.png_file(g, paths[0][1], map_id, max_size=512)
                pv = _previews.get(map_id) or _previews.load(map_id, png, "IMAGE")
            except Exception as exc:
                utils.log.warning("cs.map: radar for %s failed: %s", map_id, exc)
    _loaded[map_id] = pv
    return pv


def request(map_id):
    """Load the preview soon (outside of draw callbacks)."""
    if map_id in _loaded or map_id in _pending:
        return
    _pending.append(map_id)
    if not bpy.app.timers.is_registered(_work):
        bpy.app.timers.register(_work, first_interval=0.01)


def _work():
    while _pending:
        load(_pending.pop(0))
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()
    return None


def register():
    global _previews
    _previews = bpy.utils.previews.new()


def unregister():
    global _previews
    if bpy.app.timers.is_registered(_work):
        bpy.app.timers.unregister(_work)
    _pending.clear()
    _loaded.clear()
    if _previews is not None:
        bpy.utils.previews.remove(_previews)
        _previews = None
