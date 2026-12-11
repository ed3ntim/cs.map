# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Blender-side game data: map list, texture cache, radar previews."""

from . import maps, radar, textures  # noqa: F401


def register():
    radar.register()
    maps.register()


def unregister():
    maps.unregister()
    radar.unregister()
