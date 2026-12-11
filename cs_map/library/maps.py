# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Map list in the window manager (``wm.cs_map.maps``)."""

import os

import bpy

from .. import utils


def refresh(context=None):
    """Re-scan the CS2 install. Returns the number of maps found."""
    context = context or bpy.context
    wm = getattr(context, "window_manager", None) or bpy.context.window_manager
    state = wm.cs_map
    previous = state.active_item().map_id if state.active_item() else ""
    state.maps.clear()
    g = utils.open_game()
    if g is None:
        state.status = "CS2 not found (set the folder in the add-on preferences)"
        return 0
    for name in g.maps():
        item = state.maps.add()
        item.map_id = name
        item.name = g.map_title(name)
        ws = g.workshop_map(name)
        item.workshop = ws.item if ws else ""
        try:
            item.size_mb = int(g.map_size(name) / 1e6)
        except OSError:
            item.size_mb = 0
    n_ws = len(g.workshop)
    state.status = f"{len(state.maps)} maps" + (f", {n_ws} from Workshop" if n_ws else "")
    index = next((i for i, m in enumerate(state.maps) if m.map_id == previous), 0)
    state.active = index if state.maps else 0
    return len(state.maps)


def _initial_refresh():
    try:
        refresh()
    except Exception as exc:  # never break add-on loading
        utils.log.warning("cs.map: map scan failed: %s", exc)
    return None


def register():
    bpy.app.timers.register(_initial_refresh, first_interval=0.1)


def unregister():
    if bpy.app.timers.is_registered(_initial_refresh):
        bpy.app.timers.unregister(_initial_refresh)
    utils.close_game()
