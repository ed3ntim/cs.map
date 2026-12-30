# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Shared helpers: add-on id, settings, host, cache folder, open game."""

import logging
import os
import tempfile

import bpy

# "cs_map" for legacy installs, "bl_ext.<repo>.cs_map" for extensions.
ADDON_ID = __package__
ADDON_DIR = os.path.dirname(os.path.abspath(__file__))
# Name of the module towards a host add-on (cs.blend), whatever the package path.
MODULE_ID = "cs_map"

log = logging.getLogger("cs_map")

# Host add-on (cs.blend) when registered as its sub-module, else None.
# The host provides settings(module_id) and user_path(module_id, sub, create).
_host = None


def set_host(host):
    global _host
    _host = host


def get_host():
    return _host


def prefs():
    """The settings (preferences.CSMAP_PG_settings) or None, e.g. while not
    registered. Standalone they hang off the add-on preferences, in host
    mode the host keeps them."""
    if _host is not None:
        return _host.settings(MODULE_ID)
    addon = bpy.context.preferences.addons.get(ADDON_ID)
    return getattr(addon.preferences, "settings", None) if addon else None


get_prefs = prefs


def user_path(sub="", create=True):
    """Folder for the add-on's own user data (cache), or '' if there is
    none (legacy install without host)."""
    try:
        if _host is not None:
            return _host.user_path(MODULE_ID, sub, create=create) or ""
        getter = getattr(bpy.utils, "extension_path_user", None)
        if getter is not None and ADDON_ID.startswith("bl_ext."):
            return getter(ADDON_ID, path=sub, create=create)
    except (ValueError, RuntimeError, OSError):
        pass
    return ""


def game_dir():
    """CS2 ``game/csgo`` folder from the preferences or auto-detected ('' if none)."""
    from . import game
    prefs = get_prefs()
    explicit = bpy.path.abspath(prefs.cs2_path) if prefs and prefs.cs2_path else ""
    return game.find_cs2(explicit)


def cache_dir():
    """Folder for converted textures (DDS) and radar previews, created on demand."""
    prefs = get_prefs()
    path = ""
    if prefs and prefs.cache_path:
        path = bpy.path.abspath(prefs.cache_path)
    if not path:
        path = user_path("cache")
    if not path:  # legacy (non-extension) install
        try:
            path = bpy.utils.user_resource("DATAFILES", path=os.path.join("cs_map", "cache"), create=True)
        except (TypeError, ValueError):
            path = ""
    if not path:
        path = os.path.join(tempfile.gettempdir(), "cs_map_cache")
    os.makedirs(path, exist_ok=True)
    return path


def unit_scale():
    """Blender units per Source unit."""
    from .game import UNITS_TO_METERS
    prefs = get_prefs()
    return UNITS_TO_METERS if prefs is None or prefs.units == "METERS" else 1.0


def texture_size():
    """Largest texture size from the preferences (0 = full resolution)."""
    prefs = get_prefs()
    return int(prefs.texture_size) if prefs else 2048


QUALITIES = ("FULL", "HALF", "QUARTER", "EIGHTH")   # import quality, each step halves the resolution


def scaled_size(size, quality, smallest=64):
    """Texture size limit ``size`` (0 = original resolution, up to 4096 in
    the game) at an import quality."""
    step = QUALITIES.index(quality)
    return max((size or 4096) >> step, smallest) if step else size


_game = None


def open_game():
    """Shared :class:`game.Game` for the configured install, or None."""
    global _game
    from . import game
    path = game_dir()
    if not path:
        close_game()
        return None
    if _game is None or os.path.normcase(_game.dir) != os.path.normcase(path):
        close_game()
        prefs = get_prefs()
        _game = game.Game(path, workshop=prefs.workshop_maps if prefs else True)
    return _game


def close_game():
    global _game
    if _game is not None:
        _game.close()
        _game = None
