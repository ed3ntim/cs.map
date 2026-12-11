# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Time of day (#78, experimental, not like the game): turns the imported
map's light to another hour, live and animatable.

12:00 is the map as imported. Other hours:

* The sun (``light_environment``) moves 15 degrees per hour around the
  vertical axis and rises and sets on a sine, with its imported height at
  noon. It warms up and fades out towards the horizon and is off at night.
* The sky (all World backgrounds) and the lightmaps take a color factor:
  dark blue at night, warm at dawn and dusk. The lightmaps also hold the
  light of the map's lamps; baked lamps (only highlights in Blender) take
  over the missing diffuse light as the lightmap dims.

Shaders read the factors as view-layer attributes from the scene, stored
as the part that is taken away (``1 - factor``): a scene without them
looks as imported.
"""

import math

import bpy
from mathutils import Matrix, Quaternion, Vector

SKY = "cs_map_daytime_sky"          # scene: RGB the sky loses
DIM = "cs_map_daytime_dim"          # scene: RGB the lightmaps lose
BASE = "cs_map_daytime_base"        # light object: its look at import
SUN_CLASS = "light_environment"
NOON = 12.0

NIGHT_SKY = (0.015, 0.022, 0.05)
DUSK_SKY = (0.85, 0.5, 0.35)
NIGHT_LIGHTMAP = (0.06, 0.07, 0.1)
DUSK_LIGHTMAP = (0.85, 0.65, 0.5)
WARM_SUN = (1.0, 0.42, 0.16)
PHASES = ((5.0, "Night"), (10.0, "Morning"), (17.0, "Day"), (21.0, "Evening"), (24.0, "Night"))


def phase(hour):
    """Name of the time of day: Night, Morning, Day or Evening."""
    hour %= 24.0
    return next(name for end, name in PHASES if hour < end)


def _smooth(a, b, x):
    t = min(max((x - a) / (b - a), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def _mix(a, b, t):
    return tuple(x + (y - x) * t for x, y in zip(a, b))


def height(hour):
    """Sun height on a sine: 1 at noon, 0 at 6 and 18, -1 at midnight."""
    return math.sin(math.pi * (hour - 6.0) / 12.0)


def look(hour):
    """(sun strength factor, warm share of the sun color, sky factor,
    lightmap factor) at ``hour``; all 1 / 0 at noon."""
    s = height(hour)
    day = _smooth(-0.3, 0.25, s)             # light in the sky, also after sunset
    warm = 1.0 - _smooth(0.05, 0.6, s)
    sun = _smooth(0.0, 0.2, s)
    sky = _mix(NIGHT_SKY, _mix(DUSK_SKY, (1.0, 1.0, 1.0), 1.0 - warm), day)
    lightmap = _mix(NIGHT_LIGHTMAP, _mix(DUSK_LIGHTMAP, (1.0, 1.0, 1.0), 1.0 - warm), day)
    return sun, warm, sky, lightmap


def sun_turn(hour, base):
    """Rotation of the sun light at ``hour`` from its imported rotation
    ``base`` (Euler or Quaternion)."""
    q = base.to_quaternion() if hasattr(base, "to_quaternion") else base.copy()
    towards = q @ Vector((0.0, 0.0, 1.0))           # lights shine along -Z
    flat = math.hypot(towards.x, towards.y)
    noon = math.atan2(towards.z, flat)               # imported height
    aim = math.atan2(towards.y, towards.x) + math.radians(15.0 * (hour - NOON))
    rise = math.asin(max(min(math.sin(noon) * height(hour), 1.0), -1.0))
    new = Vector((math.cos(rise) * math.cos(aim), math.cos(rise) * math.sin(aim), math.sin(rise)))
    return towards.rotation_difference(new) @ q


def _store(obj):
    if BASE not in obj:
        d = obj.data
        obj[BASE] = {"rotation": list(obj.matrix_world.to_quaternion()), "energy": d.energy,
                     "color": list(d.color), "diffuse": d.diffuse_factor,
                     "visible_diffuse": obj.visible_diffuse}
    return obj[BASE]


def _lights(scene):
    return [o for o in scene.objects if o.type == "LIGHT" and o.get("cs_map_class")]


def apply(scene, enabled=None, hour=None):
    """Set the scene to ``hour`` (default: its daytime settings)."""
    settings = getattr(scene, "cs_map_daytime", None)
    if enabled is None:
        enabled = settings is not None and settings.enabled
    if hour is None:
        hour = settings.hour if settings is not None else NOON
    if not enabled:
        hour = NOON
    sun, warm, sky, lightmap = look(hour)
    scene[SKY] = [1.0 - c for c in sky]
    scene[DIM] = [1.0 - c for c in lightmap]
    keep = sum(lightmap) / 3.0
    for obj in _lights(scene):
        base = _store(obj)
        d = obj.data
        if d.type == "SUN" and obj["cs_map_class"] == SUN_CLASS:
            q = sun_turn(hour, Quaternion(base["rotation"]))
            loc, _r, scale = obj.matrix_world.decompose()
            obj.matrix_world = Matrix.LocRotScale(loc, q, scale)
            d.energy = base["energy"] * sun
            d.color = _mix(base["color"], WARM_SUN, warm * 0.8)
        elif obj.get("cs_map_specular_only"):
            # the lightmap holds the lamp's diffuse light: give back what it loses
            d.diffuse_factor = max(base["diffuse"], 1.0 - keep)
            obj.visible_diffuse = bool(base["visible_diffuse"]) or keep < 0.95
    if not enabled:
        for obj in _lights(scene):
            if BASE in obj:
                del obj[BASE]


def lightmap_factor(tree, color_socket, location):
    """``color x (1 - scene DIM)``: the lightmap at the time of day.
    Returns the new output socket."""
    return _factor(tree, color_socket, DIM, location)


def sky_color(tree, color_socket, location):
    """``color x (1 - scene SKY)``: unlit backdrops at the time of day."""
    return _factor(tree, color_socket, SKY, location)


def sky_factor(tree):
    """Every World background color times ``1 - scene SKY``."""
    for bg in [n for n in tree.nodes if n.type == "BACKGROUND"]:
        col = bg.inputs["Color"]
        if col.is_linked:
            src = col.links[0].from_socket
        else:
            rgb = tree.nodes.new("ShaderNodeRGB")
            rgb.location = (bg.location.x - 400, bg.location.y - 200)
            rgb.outputs[0].default_value = col.default_value
            src = rgb.outputs[0]
        out = _factor(tree, src, SKY, (bg.location.x - 200, bg.location.y - 200))
        tree.links.new(out, col)


def _factor(tree, socket, name, location):
    x, y = location
    attr = tree.nodes.new("ShaderNodeAttribute")
    attr.attribute_type = "VIEW_LAYER"
    attr.attribute_name = name
    attr.location = (x - 400, y - 150)
    inv = tree.nodes.new("ShaderNodeVectorMath")
    inv.operation = "SUBTRACT"
    inv.location = (x - 200, y - 150)
    inv.inputs[0].default_value = (1.0, 1.0, 1.0)
    tree.links.new(attr.outputs["Vector"], inv.inputs[1])
    mul = tree.nodes.new("ShaderNodeVectorMath")
    mul.operation = "MULTIPLY"
    mul.location = (x, y)
    tree.links.new(socket, mul.inputs[0])
    tree.links.new(inv.outputs[0], mul.inputs[1])
    return mul.outputs[0]


def _animated_hour(scene, frame):
    """The keyed hour at ``frame``, or None. Frame change handlers run
    before the animation is evaluated."""
    ad = scene.animation_data
    action = ad.action if ad is not None else None
    if action is None:
        return None
    from bpy_extras import anim_utils
    bag = anim_utils.action_get_channelbag_for_slot(action, ad.action_slot)
    fc = bag.fcurves.find("cs_map_daytime.hour") if bag is not None else None
    return min(max(fc.evaluate(frame), 0.0), 24.0) if fc is not None else None


@bpy.app.handlers.persistent
def _on_frame(scene, _depsgraph=None):
    settings = getattr(scene, "cs_map_daytime", None)
    if settings is not None and settings.enabled:
        apply(scene, hour=_animated_hour(scene, scene.frame_current + scene.frame_subframe))


def register():
    if _on_frame not in bpy.app.handlers.frame_change_pre:
        bpy.app.handlers.frame_change_pre.append(_on_frame)


def unregister():
    if _on_frame in bpy.app.handlers.frame_change_pre:
        bpy.app.handlers.frame_change_pre.remove(_on_frame)
