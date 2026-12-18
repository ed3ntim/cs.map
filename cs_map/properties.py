# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Window-manager properties: the map list shown in the sidebar. Scene
properties: the time of day of the imported map."""

import bpy
from bpy.props import BoolProperty, CollectionProperty, EnumProperty, FloatProperty, IntProperty, StringProperty


def _on_active(self, context):
    from .library import radar
    item = self.active_item()
    if item is not None:
        radar.request(item.map_id)


class CSMAP_PG_map(bpy.types.PropertyGroup):
    # name = display title (used by the UIList filter)
    map_id: StringProperty()
    size_mb: IntProperty()
    workshop: StringProperty()      # Workshop item id, empty for official maps


SOURCES = [("ALL", "All", "Official and Workshop maps"),
           ("OFFICIAL", "Official", "Only the maps shipped with CS2"),
           ("WORKSHOP", "Workshop", "Only subscribed Workshop maps")]


def matches(item, search, source):
    """Map list filter: source (ALL / OFFICIAL / WORKSHOP) and search text
    against title and map id (all words, case-insensitive)."""
    if source == "OFFICIAL" and item.workshop:
        return False
    if source == "WORKSHOP" and not item.workshop:
        return False
    text = f"{item.name} {item.map_id}".lower()
    return all(w in text for w in search.lower().split())


LIGHTING_MODES = [("RELIT", "Relit", "Blender lights and sky, rendered by Blender (Cycles for interiors)"),
           ("BAKED", "Baked", "The map's lightmaps for indirect light, only realtime lights in Blender (game look)")]


WEATHERS = [("OFF", "Off", "No rain, not even the map's own rain emitters"),
            ("ORIGINAL", "Original", "Weather as the map ships it: its own rain emitters (de_train, de_ancient_night, ...)"),
            ("RAIN", "Rain", "Rain over the open sky of the map, wet surfaces where the game allows them (F_WETNESS); "
                             "sky and light stay as they are")]

QUALITIES = [("FULL", "Full", "Textures in full resolution, up to the size limit in the add-on preferences"),
             ("HALF", "1/2", "Textures and lightmaps at half resolution, a bit more than half the texture memory"),
             ("QUARTER", "1/4", "Textures and lightmaps at a quarter of the resolution"),
             ("EIGHTH", "1/8", "Textures and lightmaps at an eighth of the resolution, for previews and weak hardware")]

COMPRESS_TIP = ("Save graphics memory: large textures are converted to a format that stays compressed on the "
                "graphics card. Looks nearly the same. Helps when Blender closes while rendering at full quality. "
                "The first import of a map takes a few minutes longer")


class CSMAP_PG_state(bpy.types.PropertyGroup):
    maps: CollectionProperty(type=CSMAP_PG_map)
    active: IntProperty(default=0, update=_on_active)
    status: StringProperty()
    search: StringProperty(name="Search", description="Filter the map list by title or map id",
                           options={"TEXTEDIT_UPDATE"})
    source: EnumProperty(name="Source", default="ALL", items=SOURCES)
    import_collision: BoolProperty(name="Collision", description="Also import the world collision (grouped by type, wireframe, not rendered)")
    import_nav: BoolProperty(name="Nav Mesh", description="Also import the bot navigation mesh (wireframe, not rendered)")
    import_fog: BoolProperty(name="Fog", default=True, description="Distance fog of the map as compositor step on the mist pass (final render)")
    import_lighting: BoolProperty(name="Lighting", default=True, description="Lights, sun and sky from the map entities; sets the scene world and exposure")
    import_skybox: BoolProperty(name="3D Sky", default=True, description="Also import the 3D skybox, if the map ships one as its own map (Workshop and some community maps; official maps have none)")
    weather: EnumProperty(name="Weather", default="ORIGINAL", items=WEATHERS,
                          description="Weather for the next import")
    import_sounds: BoolProperty(name="Sounds", description="Soundscapes and ambient sounds of the map as speakers (unpacked from your install into the cache; the first import takes a while)")
    import_compress: BoolProperty(name="Compress Textures", description=COMPRESS_TIP)
    import_volume: BoolProperty(name="Irradiance Volume", description="Bake an irradiance volume over the map: darker, more correct interiors in EEVEE, shaded facades outside get too dark (Relit only, Cycles ignores it)")
    import_region: BoolProperty(name="Region Only", description="Import only what lies in the region boxes of this map (see Region)")
    lighting_mode: EnumProperty(name="Lighting Mode", default="RELIT", items=LIGHTING_MODES)
    quality: EnumProperty(name="Texture Quality", default="FULL", items=QUALITIES,
                          description="Resolution of textures and lightmaps for the next import")

    def active_item(self):
        if 0 <= self.active < len(self.maps):
            return self.maps[self.active]
        return None


def _on_daytime(self, context):
    from .importer import daytime
    daytime.apply(context.scene)


class CSMAP_PG_daytime(bpy.types.PropertyGroup):
    enabled: BoolProperty(name="Time of Day", update=_on_daytime,
                          description="Experimental, not like the game: turn the imported map's sun, sky and "
                                      "lightmaps to another hour. Off = the map as imported")
    hour: FloatProperty(name="Hour", default=12.0, min=0.0, max=24.0, step=50, precision=1, update=_on_daytime,
                        description="0 to 24; 12 is the map as imported. Can be animated (time lapse)")


_classes = (CSMAP_PG_map, CSMAP_PG_state, CSMAP_PG_daytime)


def register():
    for c in _classes:
        bpy.utils.register_class(c)
    bpy.types.WindowManager.cs_map = bpy.props.PointerProperty(type=CSMAP_PG_state)
    bpy.types.Scene.cs_map_daytime = bpy.props.PointerProperty(type=CSMAP_PG_daytime)
    from .importer import baked, daytime
    daytime.register()
    baked.register()


def unregister():
    from .importer import baked, daytime
    baked.unregister()
    daytime.unregister()
    del bpy.types.Scene.cs_map_daytime
    del bpy.types.WindowManager.cs_map
    for c in reversed(_classes):
        bpy.utils.unregister_class(c)
