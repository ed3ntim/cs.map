# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Settings (CS2 folder, cache folder, units, texture size) and the add-on
preferences.

The settings live in a PropertyGroup (CSMAP_PG_settings). Standalone, the
AddonPreferences point to it and add the uninstall button. Under a host
add-on (cs.blend, register(host)) the host keeps the settings and draws
them through draw_prefs(); no AddonPreferences, no uninstall button.

Older versions kept the values directly on the AddonPreferences. Those
stay declared there (hidden) and are moved into the settings once."""

import bpy
from bpy.props import BoolProperty, EnumProperty, PointerProperty, StringProperty

from . import utils
from .kit import buttons
from .utils import ADDON_ID


KIT = buttons.Kit(
    prefix="cs_map", title="cs.map", package="cs_map",
    version=buttons.manifest_version(utils.ADDON_DIR), addon_dir=utils.ADDON_DIR,
    repo="ed3ntim/cs.map", asset="cs_map.zip", website="https://ed3n.gallery/apps/cs-map/",
    user_path=utils.user_path, settings=utils.prefs)


def install_location(context):
    """Where the add-on is installed: ("EXTENSION", repo_index, pkg_id),
    ("SYSTEM", repo_index, pkg_id) for a read-only system repo, or
    ("LEGACY", None, module) for an add-on outside the extension system."""
    parts = ADDON_ID.split(".")
    if len(parts) == 3 and parts[0] == "bl_ext":
        for i, repo in enumerate(context.preferences.extensions.repos):
            if repo.module == parts[1]:
                kind = "SYSTEM" if getattr(repo, "source", "") == "SYSTEM" else "EXTENSION"
                return kind, i, parts[2]
        return None
    return "LEGACY", None, ADDON_ID


def _uninstall(location):
    """Run Blender's uninstall once our operator has returned: the add-on
    unregisters itself, so it must not happen inside its own operator."""
    kind, repo_index, pkg = location
    wm = bpy.context.window_manager
    window = wm.windows[0] if wm.windows else None
    with bpy.context.temp_override(window=window):
        if kind == "EXTENSION":
            bpy.ops.extensions.package_uninstall(repo_index=repo_index, pkg_id=pkg)
        else:
            bpy.ops.preferences.addon_remove(module=pkg)
    return None  # one-shot timer


class CSMAP_OT_uninstall(bpy.types.Operator):
    """Disable cs.map and delete it from disk. Maps already imported into
    your files and the texture cache stay as they are"""
    bl_idname = "cs_map.uninstall"
    bl_label = "Uninstall cs.map"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        loc = install_location(context)
        return loc is not None and loc[0] != "SYSTEM"

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(
            self, event, title="Uninstall cs.map?",
            message="The add-on is disabled and its files are deleted.",
            confirm_text="Uninstall", icon="WARNING")

    def execute(self, context):
        location = install_location(context)
        bpy.app.timers.register(lambda: _uninstall(location), first_interval=0.1)
        return {"FINISHED"}


def _on_game_change(self, context):
    from . import utils
    from .library import maps
    utils.close_game()
    maps.refresh(context)


UNITS = (
    ("METERS", "Meters", "1 Source unit = 1 inch = 0.0254 m (Blender default)"),
    ("SOURCE", "Source Units", "1 Blender unit = 1 Source unit (matches weapon scenes in inches)"),
)
TEXTURE_SIZES = (
    ("512", "512", ""),
    ("1024", "1024", ""),
    ("2048", "2048", ""),
    ("4096", "4096", ""),
    ("0", "Full", "Original resolution"),
)


class CSMAP_PG_settings(bpy.types.PropertyGroup):
    cs2_path: StringProperty(
        name="CS2 Folder",
        description="Counter-Strike 2 install (the 'Counter-Strike Global Offensive' folder "
                    "or its game/csgo). Empty = find it through Steam",
        subtype="DIR_PATH",
        update=_on_game_change,
    )
    workshop_maps: BoolProperty(
        name="Workshop Maps",
        description="Also list the CS2 Workshop maps you are subscribed to "
                    "(steamapps/workshop/content/730)",
        default=True,
        update=_on_game_change,
    )
    cache_path: StringProperty(
        name="Cache Folder",
        description="Where converted textures and radar images are stored. "
                    "Empty = the add-on's user folder",
        subtype="DIR_PATH",
    )
    units: EnumProperty(
        name="Units",
        description="Scale of imported maps",
        items=UNITS,
        default="METERS",
    )
    texture_size: EnumProperty(
        name="Texture Size",
        description="Largest texture resolution to import (smaller mips load faster and use less memory)",
        items=TEXTURE_SIZES,
        default="2048",
    )


SETTINGS_KEYS = ("cs2_path", "workshop_maps", "cache_path", "units", "texture_size")


def draw_prefs(layout, settings):
    """Settings UI, for the AddonPreferences and for a host add-on."""
    from . import utils
    layout.prop(settings, "cs2_path")
    found = utils.game_dir()
    if found:
        layout.label(text=f"Using: {found}", icon="CHECKMARK")
    else:
        layout.label(text="CS2 not found. Set the folder above.", icon="ERROR")
    layout.prop(settings, "workshop_maps")
    layout.prop(settings, "cache_path")
    row = layout.row()
    row.label(text=f"Cache: {utils.cache_dir()}", icon="FILE_FOLDER")
    row.operator("cs_map.open_cache", text="", icon="FILEBROWSER")
    row.operator("cs_map.clear_cache", text="", icon="TRASH")
    layout.prop(settings, "units")
    layout.prop(settings, "texture_size")


class CSMAP_AP_preferences(bpy.types.AddonPreferences):
    bl_idname = ADDON_ID

    settings: PointerProperty(type=CSMAP_PG_settings)
    migrated: BoolProperty(options={"HIDDEN"})
    # Values of older versions, read once by migrate().
    cs2_path: StringProperty(options={"HIDDEN"})
    workshop_maps: BoolProperty(default=True, options={"HIDDEN"})
    cache_path: StringProperty(options={"HIDDEN"})
    units: EnumProperty(items=UNITS, default="METERS", options={"HIDDEN"})
    texture_size: EnumProperty(items=TEXTURE_SIZES, default="2048", options={"HIDDEN"})

    def draw(self, context):
        layout = self.layout
        KIT.draw_update(layout)
        layout.separator()
        draw_prefs(layout, self.settings)
        layout.separator()
        KIT.draw_links(layout)
        row = layout.row()
        row.alert = True
        row.operator("cs_map.uninstall", icon="TRASH")
        loc = install_location(context)
        if loc is not None and loc[0] == "SYSTEM":
            layout.label(text="Installed in a system repository, remove it there.", icon="INFO")


def migrate(prefs):
    """Move the values of older versions into the settings (once). Strings
    and booleans by item assignment (skips the update callbacks: nothing is
    loaded here), enums by attribute (they have no callbacks)."""
    if prefs is None or prefs.migrated:
        return False
    s = prefs.settings
    s["cs2_path"] = prefs.cs2_path
    s["workshop_maps"] = prefs.workshop_maps
    s["cache_path"] = prefs.cache_path
    s.units = prefs.units
    s.texture_size = prefs.texture_size
    prefs.cs2_path = prefs.cache_path = ""
    prefs.workshop_maps = True
    prefs.units, prefs.texture_size = "METERS", "2048"
    prefs.migrated = True
    return True


_standalone = False


def register(host=None):
    global _standalone
    bpy.utils.register_class(CSMAP_PG_settings)
    _standalone = host is None
    KIT.register(_standalone)
    if not _standalone:
        return
    bpy.utils.register_class(CSMAP_OT_uninstall)
    bpy.utils.register_class(CSMAP_AP_preferences)
    addon = bpy.context.preferences.addons.get(ADDON_ID)
    if addon is not None:
        migrate(addon.preferences)


def unregister():
    global _standalone
    KIT.unregister()
    if _standalone:
        bpy.utils.unregister_class(CSMAP_AP_preferences)
        bpy.utils.unregister_class(CSMAP_OT_uninstall)
        _standalone = False
    bpy.utils.unregister_class(CSMAP_PG_settings)
