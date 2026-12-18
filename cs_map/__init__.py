# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""cs.map - import CS2 maps from your own game install.

Works both as a Blender 5.2+ extension (blender_manifest.toml) and as a
legacy add-on (bl_info). Sub-packages:

    source2/  readers for VPK, KV3, meshes, textures (no Blender dependency)
    game.py   CS2 install: locate, list maps, read files (no Blender dependency)
    library/  Blender-side game data: map list, texture cache, radar previews
    ops/      operators
    ui/       sidebar panel

Host mode (cs.blend): a host add-on registers the package as a sub-module
with ``register(host)``. It then registers SETTINGS (after register), keeps
one instance per module and provides ``host.settings(MODULE_ID)`` and
``host.user_path(MODULE_ID, sub, create)``; it draws the settings with
``draw_prefs(layout, settings)``. Standalone (host None) nothing changes.
"""

bl_info = {
    "name": "cs.map",
    "author": "ed3n",
    "version": (1, 1, 2),
    "blender": (5, 2, 0),
    "location": "3D Viewport > Sidebar > cs.map",
    "description": "Import CS2 maps from your own game install",
    "category": "Import-Export",
    "support": "COMMUNITY",
}

if "bpy" in locals():
    import importlib

    for _mod in (utils, preferences, properties, library, ops, ui):  # noqa: F821
        importlib.reload(_mod)

import bpy  # noqa: E402,F401

from . import utils, preferences, properties, library, ops, ui  # noqa: E402

_modules = (properties, library, ops, ui)

MODULE_ID = utils.MODULE_ID
SETTINGS = preferences.CSMAP_PG_settings
draw_prefs = preferences.draw_prefs


def register(host=None):
    utils.set_host(host)
    preferences.register(host)
    for mod in _modules:
        mod.register()


def unregister():
    for mod in reversed(_modules):
        mod.unregister()
    preferences.unregister()
    utils.set_host(None)
