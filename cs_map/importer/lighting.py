# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Relit lighting: Blender lights from light entities, sky as World."""

import math

import bpy
import numpy as np
from mathutils import Matrix, Vector

from ..library import sky as skylib
from ..library import textures
from ..source2 import lights as L
from ..source2 import material as vmat
from ..source2.vtex import VTex
from . import daytime


def _matrix(m, scale):
    m = m.copy()
    m[:3, 3] *= scale
    return Matrix(m.tolist())


# finest shadow texel of local lights in Source units: Blender's default
# (1 mm) overflows the EEVEE shadow pool on maps with a few hundred lights
LOCAL_SHADOW_TEXEL = 2.0
HIGHLIGHT_SHADOW_TEXEL = 32.0   # lights that only add highlights: a quarter less render time, same image
# the game dims a light in the last tenth of its range only, EEVEE from half the cutoff on
CUTOFF = 1.5


def bounce_gain(tree, scale, min_depth, socket):
    """Strength factor 1, or ``scale`` where the shaded point was reached
    by at least ``min_depth`` diffuse bounces: the game's bouncescale.
    Cycles only (EEVEE ignores light node trees and ray depths)."""
    path = tree.nodes.new("ShaderNodeLightPath")
    deep = tree.nodes.new("ShaderNodeMath")
    deep.operation = "GREATER_THAN"
    deep.inputs[1].default_value = min_depth - 0.5
    tree.links.new(path.outputs["Diffuse Depth"], deep.inputs[0])
    gain = tree.nodes.new("ShaderNodeMath")
    gain.operation = "MULTIPLY_ADD"
    gain.inputs[1].default_value = scale - 1.0
    gain.inputs[2].default_value = 1.0
    tree.links.new(deep.outputs[0], gain.inputs[0])
    if socket.is_linked:
        mul = tree.nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        tree.links.new(socket.links[0].from_socket, mul.inputs[0])
        tree.links.new(gain.outputs[0], mul.inputs[1])
        tree.links.new(mul.outputs[0], socket)
    else:
        mul = tree.nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        mul.inputs[0].default_value = socket.default_value
        tree.links.new(gain.outputs[0], mul.inputs[1])
        tree.links.new(mul.outputs[0], socket)
    return mul


def bounce_nodes(data, scale):
    """Light seen at points reached by a diffuse bounce, times ``scale``."""
    data.use_nodes = True
    em = next((n for n in data.node_tree.nodes if n.bl_idname == "ShaderNodeEmission"), None)
    if em is not None:
        bounce_gain(data.node_tree, scale, 1, em.inputs["Strength"])
    data["cs_map_bounce"] = scale


def cookie_profile(game, map_name, path):
    """Mean brightness of a light cookie over the radius (lights.PROFILE)."""
    img = bpy.data.images.load(textures.dds_file(game, path, map_name, 128), check_existing=False)
    try:
        w, h = img.size
        px = np.empty(w * h * 4, np.float32)
        img.pixels.foreach_get(px)
    finally:
        bpy.data.images.remove(img)
    lum = L.srgb_to_linear(px.reshape(h, w, 4)[..., :3].mean(axis=2))
    y, x = np.mgrid[0:h, 0:w]
    r = np.hypot((x + 0.5) / w * 2.0 - 1.0, (y + 0.5) / h * 2.0 - 1.0)
    ring = np.minimum((r * len(L.PROFILE)).astype(int), len(L.PROFILE))
    return np.array([float(lum[ring == i].mean()) for i in range(len(L.PROFILE))])


def apply_cookies(game, map_name, lights, errors):
    """Shape the spots of lights with a cookie. Light textures only work in
    Cycles; a round cookie is close to a soft spot, a pattern gets its mean."""
    known = {}
    for lt in lights:
        if not lt.cookie:
            continue
        if lt.cookie not in known:
            try:
                known[lt.cookie] = cookie_profile(game, map_name, lt.cookie)
            except Exception as exc:
                known[lt.cookie] = L.soft_edge(0.25)
                errors.append((lt.cookie, f"light cookie: {exc}"))
        L.shape_spot(lt, known[lt.cookie])


BEAM_START = 16.0       # Source units in front of a lamp that may be its own housing


MAX_EYE = 200.0         # Source units a spot may move behind its lamp
MAX_HOUSINGS = 60       # Cycles allows 64 sets of linked objects


def _between(scene, depsgraph, a, b):
    """Names of the objects between two points that cast shadows."""
    way = (b - a).normalized()
    out, p = set(), a
    for _ in range(64):
        hit, loc, _n, _i, obj, _m = scene.ray_cast(depsgraph, p, way, distance=(b - p).length)
        if not hit:
            break
        if obj.visible_shadow:
            out.add(obj.name)
        p = loc + way * 1e-3
        if (b - p).dot(way) <= 0.0:
            break
    return out


def _housing(lt, scene, depsgraph, scale):
    """Objects between a barn light's eye and its luminaire, None if the spot
    has to stay at the luminaire: one of them also stands in its light."""
    eye = L.eye(lt)
    if eye is None or lt.beam[0][2] * MAX_EYE < 1.0:
        return None
    eye, out, lit = Vector(eye) * scale, set(), set()
    for start, way in zip(*L.beam_rays(lt)):
        start, way = Vector(start) * scale, Vector(way) * scale
        out |= _between(scene, depsgraph, eye, start)
        first = start + way * min(BEAM_START, lt.range * 0.5)
        lit |= _between(scene, depsgraph, first, start + way * lt.range)
    return None if out & lit else out


def place_spots(lights, scene, depsgraph, scale):
    """Put the spots of realtime barn lights where their beams start, if
    nothing but the lamp itself is in the way there."""
    found = [(lt, _housing(lt, scene, depsgraph, scale)) for lt in lights if lt.beam is not None and lt.range > 0.0]
    found = sorted((f for f in found if f[1] is not None), key=lambda f: -f[0].intensity / f[0].beam[0][2])
    left = MAX_HOUSINGS
    for lt, housing in found:
        if housing and not left:
            continue
        left -= bool(housing)
        lt.housing = sorted(housing)
        L.to_eye(lt)


def _link_housing(obj, names, scene_objects):
    """Keeps objects behind a lamp out of its light and its shadows."""
    col = bpy.data.collections.new(f"{obj.name} Housing")
    for name in names:
        if name in scene_objects:
            col.objects.link(scene_objects[name])
    for item in col.collection_objects:
        item.light_linking.link_state = "EXCLUDE"
    obj.light_linking.blocker_collection = col
    obj.light_linking.receiver_collection = col


MIRRORS = "cs_map No Light Highlights"


def keep_highlights_off(lamps, objects, is_mirror):
    """Baked lights shine in the game's highlights only through the
    directional lightmap, a soft spot even on water. A Blender light in a
    mirror smooth surface shows its exact shape instead (the white
    rectangles on Ancient's water, #51): the objects ``is_mirror`` accepts
    receive no light from ``lamps`` (one shared set of linked objects).
    Returns the number of such objects."""
    lamps = [o for o in lamps if o.light_linking.receiver_collection is None]
    found = [o for o in objects if o.type == "MESH" and is_mirror(o)]
    if not lamps or not found:
        return 0
    col = bpy.data.collections.get(MIRRORS) or bpy.data.collections.new(MIRRORS)
    for o in found:
        if o.name not in col.objects:
            col.objects.link(o)
    for item in col.collection_objects:
        item.light_linking.link_state = "EXCLUDE"
    for lamp in lamps:
        lamp.light_linking.receiver_collection = col
    return len(found)


def focus_beams(lights, scene, depsgraph, scale):
    """Fit the cones of barn lights to their beams where the light falls."""
    for lt in lights:
        if lt.beam is None or lt.range <= 2.0 * BEAM_START:
            continue
        seen = []
        for start, way in zip(*L.beam_rays(lt)):
            start, way = Vector(start) * scale, Vector(way) * scale
            hit, loc, *_ = scene.ray_cast(depsgraph, start + way * BEAM_START, way.normalized(),
                                          distance=way.length * (lt.range - BEAM_START))
            if hit:
                seen.append((loc - start).length / way.length)
        if seen:
            # the cone's width goes with 1 / distance: this is the mean width
            L.focus(lt, len(seen) / sum(1.0 / d for d in seen))


def build_lights(lights, scale, col, specular_only=False):
    """One light object per light. Returns the objects.

    ``specular_only``: highlights only, for lights whose diffuse light is
    already in the lightmap (baked mode)."""
    out = []
    for lt in lights:
        data = bpy.data.lights.new(lt.name, lt.kind)
        data.color = lt.color
        data.energy = L.blender_energy(lt, scale)
        data.use_shadow = lt.shadows
        if lt.kind != "SUN":
            data.shadow_maximum_resolution = (HIGHLIGHT_SHADOW_TEXEL if specular_only else LOCAL_SHADOW_TEXEL) * scale
        if not specular_only and abs(lt.bounce - 1.0) > 1e-3:
            bounce_nodes(data, lt.bounce)
        if specular_only:
            data.diffuse_factor = 0.0
            data.volume_factor = 0.0
            data.transmission_factor = 0.0
        if lt.kind == "SUN":
            data.angle = math.radians(lt.radius)
        elif lt.kind == "AREA":
            data.shape = "RECTANGLE"
            data.size = lt.size[0] * scale
            data.size_y = lt.size[1] * scale
        else:
            data.shadow_soft_size = lt.radius * scale
            if lt.kind == "SPOT":
                data.spot_size = lt.spot_size
                data.spot_blend = lt.spot_blend
                data.show_cone = False
        if lt.range > 0 and lt.kind != "SUN":
            data.use_custom_distance = True
            data.cutoff_distance = lt.range * CUTOFF * scale
        obj = bpy.data.objects.new(lt.name, data)
        obj.matrix_world = _matrix(lt.matrix, scale)
        if lt.kind == "SPOT" and lt.spot_scale != (1.0, 1.0):
            obj.scale = (lt.spot_scale[0], lt.spot_scale[1], 1.0)
        obj["cs_map_class"] = lt.classname
        if lt.housing:
            _link_housing(obj, lt.housing, bpy.data.objects)
        if specular_only:
            obj["cs_map_specular_only"] = True
            # Cycles ignores the factors above
            obj.visible_diffuse = obj.visible_transmission = obj.visible_volume_scatter = False
        col.objects.link(obj)
        out.append(obj)
    return out


def _vpost(game, map_name, ents):
    """DATA of the master post processing volume's vpost or None."""
    vol = L.post_volume(ents)
    if vol is None or not vol.get("postprocessing"):
        return None
    try:
        return game.resource(vol["postprocessing"], map_name).kv("DATA")
    except Exception:
        return None


CUBEMAP_FALLOFF = 0.2
CUBEMAP_BOX_FALLOFF = 0.05      # beyond the box: the walls of a room are its edges
CUBEMAP_CLIP = 2.0      # Source units, the bake near plane of the game's cubemaps


def open_way(scene, depsgraph, scale):
    """``free`` for Cubemap.fit: open part of the way between two points."""
    def free(a, b):
        start, end = (Vector([float(v) * scale for v in p]) for p in (a, b))
        way = end - start
        if way.length < 1e-4:
            return 1.0
        hit, loc, *_ = scene.ray_cast(depsgraph, start, way.normalized(), distance=way.length)
        return (loc - start).length / way.length if hit else 1.0
    return free


def reflection_probes(cubes, scale, col, free=None):
    """EEVEE sphere probes where the game captured its reflection
    cubemaps. Without them EEVEE reflects the open sky wherever screen
    space tracing finds nothing, which lays a bright veil over shaded and
    indoor surfaces. Boxes stay boxes: the sphere around one would put the
    reflections of a hall on the walls outside. Cycles traces the scene and
    ignores the probes."""
    out = []
    for i, c in enumerate(cubes):
        data = bpy.data.lightprobes.new(f"Cubemap {i}", "SPHERE")
        data.influence_distance = c.radius * scale if c.box is None else 1.0
        data.falloff = CUBEMAP_FALLOFF
        data.clip_start = CUBEMAP_CLIP * scale
        obj = bpy.data.objects.new(data.name, data)
        origin = c.origin
        if c.box is not None:
            origin, half = c.fit(free)
            data.influence_type = "BOX"
            data.falloff = CUBEMAP_BOX_FALLOFF
            half = half / (1.0 - CUBEMAP_BOX_FALLOFF)
            obj.rotation_euler = Matrix(c.rotation.tolist()).to_euler()
            obj.scale = [max(float(v) * scale, 1e-3) for v in half]
        obj.location = [float(v) * scale for v in origin]
        col.objects.link(obj)
        out.append(obj)
    return out


def tonemap(game, map_name, ents):
    """Tone map parameters of the master post processing volume or None."""
    data = _vpost(game, map_name, ents)
    if not data:
        return None
    return data.get("m_toneMapParams") if data.get("m_bHasTonemapParams") else None


class Post:
    """The game's post processing for the compositor: (min, max) exposure, tone map
    curve (or None), color correction LUT image (or None) and bloom
    (``lights.bloom`` dict or None)."""
    __slots__ = ("exposure", "tonemap", "lut", "bloom")

    def __init__(self, exposure, tonemap=None, lut=None, bloom=None):
        self.exposure = exposure
        self.tonemap = tonemap
        self.lut = lut
        self.bloom = bloom


LUT_IMAGE = "cs_map Color Correction"


def lut_image(size, raw, name=LUT_IMAGE):
    """The [b][g][r] LUT as a packed float image size*size wide and size
    high: blue picks the slice, red runs inside it, green is the row."""
    a = np.frombuffer(raw, np.uint8).reshape(size, size, size, 4).astype(np.float32) / 255.0
    px = a.transpose(1, 0, 2, 3).reshape(size, size * size, 4)
    img = bpy.data.images.get(name)
    if img is not None and tuple(img.size) != (size * size, size):
        bpy.data.images.remove(img)
        img = None
    if img is None:
        img = bpy.data.images.new(name, size * size, size, alpha=True, float_buffer=True)
    img.colorspace_settings.name = "Non-Color"
    img.pixels.foreach_set(px.ravel())
    img.pack()
    img.use_fake_user = True
    img["cs_map_lut"] = size
    return img


def post_process(game, map_name, ents):
    """Post of the map's master post processing volume, None without tone
    map and color correction (the view transform stands in then)."""
    data = _vpost(game, map_name, ents)
    if not data:
        return None
    tm = data.get("m_toneMapParams") if data.get("m_bHasTonemapParams") else None
    cc = L.color_correction(data)
    bloom = L.bloom(data)
    if tm is None and cc is None and bloom is None:
        return None
    lut = lut_image(*cc, name=f"{LUT_IMAGE} {map_name}") if cc else None
    return Post(L.exposure_range(ents), tm, lut, bloom)


def post_view(scene):
    """View settings once the compositor does the tone mapping."""
    try:
        scene.view_settings.view_transform = "Standard"
    except TypeError:
        pass
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0


def apply_view(scene, game, map_name, ents):
    view, stops = L.view_settings(tonemap(game, map_name, ents), L.exposure(ents))
    try:
        scene.view_settings.view_transform = view
    except TypeError:
        pass
    scene.view_settings.look = "None"
    scene.view_settings.exposure = stops
    ee = scene.eevee
    ee.use_raytracing = True        # screen space GI / occlusion for interiors
    ee.use_fast_gi = True
    ee.fast_gi_method = "GLOBAL_ILLUMINATION"   # a baked import may have changed it
    # trace glossy rays on rough surfaces too: above the default 0.5 EEVEE
    # takes the sphere probes only, and floors with roughness around 0.3
    # to 0.6 (mirage tiles) lose the reflections the game shows
    ee.ray_tracing_options.trace_max_roughness = 1.0
    if int(ee.shadow_pool_size) < 1024:
        ee.shadow_pool_size = "1024"  # sun over a whole map plus local lights
    return view, stops


# -- sky ------------------------------------------------------------------------

def sky_texture(game, map_name, vmat_path, max_face=skylib.MAX_FACE, visible=False):
    """(equirect path, brightness) of a sky material as light or as drawn.

    The exposure biases brighten the drawn sky only; lighting uses the
    texture as is (dust2: sky irradiance / sun irradiance about 1:5)."""
    m = vmat.Material.from_resource(game.resource(vmat_path, map_name), vmat_path)
    tex = m.texture("g_tSkyTexture")
    if not tex:
        raise ValueError(f"{vmat_path}: no sky texture")
    path = skylib.equirect_file(game, tex, map_name, max_face, visible)
    if not visible:
        return path, 1.0
    return path, 2.0 ** (m.f("g_flBrightnessExposureBias") + m.f("g_flRenderOnlyExposureBias"))


def sky_face(game, map_name, vmat_path):
    """Face size of a sky material's cubemap in the game."""
    m = vmat.Material.from_resource(game.resource(vmat_path, map_name), vmat_path)
    return VTex.from_resource(game.resource(m.texture("g_tSkyTexture"), map_name)).w


def _brightness(ent):
    return L._float(ent.get("brightnessscale"), 1.0) if ent else 1.0


def _tint(ent):
    rgb = [c / 255.0 for c in (L.E.vec(ent.get("tint_color"), 3, 255.0) if ent else (255, 255, 255))]
    return (*[float(c) for c in L.srgb_to_linear(rgb)], 1.0)


def turn_sky(nt, node, ent):
    """Turn a sky texture as its env_sky stands in the map."""
    rotation = Matrix(L.E.angle_matrix(*L.E.vec(ent.get("angles"))).tolist()).to_euler()
    if max(abs(r) for r in rotation) < 1e-5:
        return
    x, y = node.location
    coord = nt.nodes.new("ShaderNodeTexCoord")
    coord.location = (x - 400, y)
    turn = nt.nodes.new("ShaderNodeMapping")
    turn.vector_type = "TEXTURE"
    turn.location = (x - 200, y)
    turn.inputs["Rotation"].default_value = rotation
    nt.links.new(coord.outputs["Generated"], turn.inputs["Vector"])
    nt.links.new(turn.outputs["Vector"], node.inputs["Vector"])


def build_world(game, map_name, ents, errors=None, baked=False, sky_ents=()):
    """World with the lighting sky for rays and the visible sky for the camera.

    Lighting strength: env_sky brightness x light_environment
    skytexturescale. Without a sky texture the light_environment sky color
    times sky intensity is used. ``baked``: only glossy rays see the
    sky, as drawn (the lightmaps hold its diffuse light, the game's cubemaps
    the visible sky).
    """
    errors = errors if errors is not None else []
    light_ent, vis_ent, env = L.sky_setup(ents, sky_ents)
    world = bpy.data.worlds.new(f"{map_name} Sky")
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    out.location = (600, 0)
    tex_scale = L._float(env.get("skytexturescale"), 1.0) if env else 1.0

    def background(ent, camera, y):
        bg = nt.nodes.new("ShaderNodeBackground")
        bg.location = (200, y)
        if ent is not None:
            try:
                path, mul = sky_texture(game, map_name, ent["skyname"], visible=camera)
            except Exception as exc:
                errors.append((ent.get("skyname", "env_sky"), str(exc)))
            else:
                node = nt.nodes.new("ShaderNodeTexEnvironment")
                node.location = (-300, y)
                node.image = bpy.data.images.load(path, check_existing=True)
                turn_sky(nt, node, ent)
                tint = nt.nodes.new("ShaderNodeMix")
                tint.data_type = "RGBA"
                tint.blend_type = "MULTIPLY"
                tint.location = (0, y)
                tint.inputs["Factor"].default_value = 1.0
                nt.links.new(node.outputs["Color"], tint.inputs["A"])
                tint.inputs["B"].default_value = _tint(ent)
                nt.links.new(tint.outputs["Result"], bg.inputs["Color"])
                bg.inputs["Strength"].default_value = _brightness(ent) * mul * (1.0 if camera else tex_scale)
                return bg
        if env is not None:
            rgb = [c / 255.0 for c in L.E.vec(env.get("skycolor"), 3, 128.0)]
            bg.inputs["Color"].default_value = (*[float(c) for c in L.srgb_to_linear(rgb)], 1.0)
            bg.inputs["Strength"].default_value = L._float(env.get("skyintensity"), 1.0)
        else:
            bg.inputs["Color"].default_value = (0.05, 0.05, 0.05, 1.0)
        return bg

    cam_bg = background(vis_ent, True, -150)
    path = nt.nodes.new("ShaderNodeLightPath")
    path.location = (200, 400)
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.location = (400, 0)
    nt.links.new(path.outputs["Is Camera Ray"], mix.inputs["Fac"])
    if baked:
        dark = nt.nodes.new("ShaderNodeBackground")
        dark.location = (200, 300)
        dark.inputs["Strength"].default_value = 0.0
        gloss = nt.nodes.new("ShaderNodeMixShader")
        gloss.location = (400, 250)
        nt.links.new(path.outputs["Is Glossy Ray"], gloss.inputs["Fac"])
        nt.links.new(dark.outputs[0], gloss.inputs[1])
        nt.links.new(cam_bg.outputs["Background"], gloss.inputs[2])
        light_out = gloss.outputs[0]
    else:
        light_bg = background(light_ent, False, 150)
        light_out = light_bg.outputs["Background"]
    sky_bounce = L._float(env.get("skybouncescale"), 1.0) if env else 1.0
    if not baked and abs(sky_bounce - 1.0) > 1e-3:
        # sky light after a bounce: a ray leaving a point that was itself
        # reached by a diffuse ray (depth 2 at the sky)
        bounce_gain(nt, sky_bounce, 2, light_bg.inputs["Strength"])
        world["cs_map_sky_bounce"] = sky_bounce
    nt.links.new(light_out, mix.inputs[1])
    nt.links.new(cam_bg.outputs["Background"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    daytime.sky_factor(nt)          # time of day (#78)
    world["cs_map_map"] = map_name
    world["cs_map_baked"] = baked
    return world


FOG_MIN_FACE = 8        # the fog blurs the sky down to this face size (8 x 8)
FOG_MAX_FACE = 512      # and needs no sharper one than this


def fog_levels(face, fog):
    """Sky mips the cubemap fog needs, sharpest first: [(mip, face size)].

    The game samples mip (1 - fog x lod bias) x (log2(face) - 3): thin fog
    has the color of a very blurred sky, dense fog may show the sky as it
    is. Every second mip, mixed in between."""
    last = max(math.log2(max(face, FOG_MIN_FACE)) - 3.0, 0.0)
    sharpest = max((1.0 - max(fog.lod_bias, 0.0)) * last, 0.0)
    out, size = [], FOG_MIN_FACE
    while True:
        mip = math.log2(face / size)
        out.insert(0, (mip, size))
        if mip <= sharpest + 1e-6 or size * 4 > min(face, FOG_MAX_FACE):
            return out
        size *= 4


def fog_sky(game, map_name, fog, errors):
    """[(mip, image, strength)] of the sky a cubemap fog takes its color
    from, sharpest first; None for one color fog or without a readable sky.
    The fog is as bright as the sky is drawn."""
    if not fog.sky_material:
        return None
    try:
        face = sky_face(game, map_name, fog.sky_material)
        out = []
        for mip, size in fog_levels(face, fog):
            path, cam = sky_texture(game, map_name, fog.sky_material, size, visible=True)
            out.append((mip, bpy.data.images.load(path, check_existing=True), cam * fog.brightness))
        return out
    except Exception as exc:
        errors.append((fog.sky_material, f"fog: {exc}"))
        return None


FOG_GROUP = "cs_map Fog"
SKY_DEPTH = 1.0e9   # sky threshold without a scene camera


def _sky_threshold_driver(ng, socket, scene):
    """Depth from which a pixel is sky: just below the active camera's
    clip end (EEVEE puts the background there, Cycles at 1e10)."""
    _camera_driver(ng, socket, scene, "data.clip_end", "v * 0.999", SKY_DEPTH)


def _daytime_fog(ng, color, scene, location):
    """Fog color x the sky factor of the time of day (#78): drivers on the
    scene property, 1 where it is missing."""
    mul = ng.nodes.new("ShaderNodeVectorMath")
    mul.operation = "MULTIPLY"
    mul.label = "Time of Day"
    mul.location = location
    ng.links.new(color, mul.inputs[0])
    path = mul.inputs[1].path_from_id("default_value")
    for i in range(3):
        drv = ng.driver_add(path, i).driver
        drv.type = "SCRIPTED"
        var = drv.variables.new()
        var.name = "v"
        var.type = "SINGLE_PROP"
        var.targets[0].id_type = "SCENE"
        var.targets[0].id = scene
        var.targets[0].data_path = f'["{daytime.SKY}"][{i}]'
        var.targets[0].use_fallback_value = True
        var.targets[0].fallback_value = 0.0
        drv.expression = "1 - v"
    return mul.outputs[0]


def _camera_driver(ng, socket, scene, prop, expression="v", fallback=0.0):
    """Drive a socket by a property of the scene's active camera. Without
    the fallback a driver that is evaluated before the scene has a camera
    stays invalid, also once there is one: the map then had no fog."""
    path = socket.path_from_id("default_value")
    try:
        ng.driver_remove(path)
    except TypeError:
        pass
    drv = ng.driver_add(path).driver
    drv.type = "SCRIPTED"
    var = drv.variables.new()
    var.name = "v"
    var.type = "SINGLE_PROP"
    var.targets[0].id_type = "SCENE"
    var.targets[0].id = scene
    var.targets[0].data_path = f"camera.{prop}"
    var.targets[0].use_fallback_value = True
    var.targets[0].fallback_value = fallback
    drv.expression = expression


SKY_LAYER = "cs_map 3D Skybox"


def _walk(lc):
    yield lc
    for c in lc.children:
        yield from _walk(c)


def skybox_layer(scene, sky_col, keep=()):
    """View layer that renders only the 3D skybox (plus ``keep``, e.g. the
    lights, and everything outside the map's root collection); the other
    view layers leave the skybox out. The compositor puts it behind the
    map, as the game draws the 3D sky before the world."""
    vl = scene.view_layers.get(SKY_LAYER) or scene.view_layers.new(SKY_LAYER)
    vl["cs_map_sky"] = True
    keep = set(keep) | {sky_col}
    for layer in scene.view_layers:
        layer.update()          # layer collections are synced lazily
    for layer in scene.view_layers:
        for lc in _walk(layer.layer_collection):
            hit = next((c for c in lc.children if c.collection == sky_col), None)
            if hit is None:
                continue
            if layer == vl:
                for sib in lc.children:
                    sib.exclude = sib.collection not in keep
            else:
                hit.exclude = True
            break
    return vl


def _add(ng, a, b, location):
    """a + b of two premultiplied images (layer image and the world seen
    through it)."""
    add = ng.nodes.new("ShaderNodeMix")
    add.data_type = "RGBA"
    add.blend_type = "ADD"
    add.location = location
    add.inputs["Factor"].default_value = 1.0
    ng.links.new(a, add.inputs["A"])
    ng.links.new(b, add.inputs["B"])
    return add.outputs["Result"]


def _environment(ng, rl, location):
    """The world seen through a layer. EEVEE's environment pass is not
    dimmed by BLENDED surfaces (Cycles does it), so water or glass against
    the sky would add the whole sky: take out what they cover, the alpha of
    the transparent pass. Only EEVEE has that pass; in Cycles the link
    stays but the input's default (no cover) counts."""
    env = rl.outputs["Environment"]
    if "Transparent" not in rl.outputs:
        return env
    x, y = location
    cover = ng.nodes.new("CompositorNodeSeparateColor")
    cover.location = (x, y - 150)
    cover.inputs["Image"].default_value = (0.0, 0.0, 0.0, 0.0)      # used in Cycles
    ng.links.new(rl.outputs["Transparent"], cover.inputs["Image"])
    mix = ng.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.label = "World Behind Blended"
    mix.location = (x + 150, y)
    mix.inputs["B"].default_value = (0.0, 0.0, 0.0, 0.0)
    ng.links.new(cover.outputs["Alpha"], mix.inputs["Factor"])
    ng.links.new(env, mix.inputs["A"])
    return mix.outputs["Result"]


def _vmath(ng, op, a, b=None, c=None, location=(0, 0)):
    n = ng.nodes.new("ShaderNodeVectorMath")
    n.operation = op
    n.location = location
    for i, x in enumerate((a, b, c)):
        if x is None:
            continue
        if isinstance(x, (int, float)):
            n.inputs[i].default_value = (x, x, x)
        else:
            ng.links.new(x, n.inputs[i])
    return n.outputs[0]


def _fmath(ng, op, a, b=None, c=None, location=(0, 0)):
    n = ng.nodes.new("ShaderNodeMath")
    n.operation = op
    n.location = location
    for i, x in enumerate((a, b, c)):
        if x is None:
            continue
        if isinstance(x, (int, float)):
            n.inputs[i].default_value = x
        else:
            ng.links.new(x, n.inputs[i])
    return n.outputs[0]


def _convert(ng, image, src, dst, location):
    n = ng.nodes.new("CompositorNodeConvertColorSpace")
    n.location = location
    n.from_color_space = src
    n.to_color_space = dst
    ng.links.new(image, n.inputs["Image"])
    return n.outputs["Image"]


BLOOM_RADIUS = 4.5      # Blender blur size per pixel of the game's mip downscale
BLOOM_SCREEN_KNEE = 0.187


def _bloom_size_driver(ng, socket, scene, factor):
    """Blur size following the render height: the game's mips scale with
    the screen. ``factor``: pixels of blur at a height of 1 pixel."""
    for i in (0, 1):
        path = socket.path_from_id("default_value")
        try:
            ng.driver_remove(path, i)
        except TypeError:
            pass
        drv = ng.driver_add(path, i).driver
        drv.type = "SCRIPTED"
        for name, prop in (("h", "render.resolution_y"), ("pct", "render.resolution_percentage")):
            var = drv.variables.new()
            var.name = name
            var.type = "SINGLE_PROP"
            var.targets[0].id_type = "SCENE"
            var.targets[0].id = scene
            var.targets[0].data_path = prop
        drv.expression = f"h * pct / 100 * {factor!r}"


METER_FLOOR = 0.005     # darkest luminance the metering counts


def _expose(ng, image, limits, x):
    """The game's automatic exposure: middle grey / log average luminance
    of the image, kept within the limits of the map."""
    lo, hi = limits
    v = _vmath(ng, "SCALE", image, location=(x, 300))
    v.node.label = "Exposure"
    v.node.inputs["Scale"].default_value = lo
    if hi <= lo:
        return v
    luma = ng.nodes.new("ShaderNodeVectorMath")
    luma.operation = "DOT_PRODUCT"
    luma.location = (x - 1050, 100)
    ng.links.new(image, luma.inputs[0])
    luma.inputs[1].default_value = (0.2126, 0.7152, 0.0722)
    log = _fmath(ng, "LOGARITHM", _fmath(ng, "MAXIMUM", luma.outputs["Value"], METER_FLOOR, location=(x - 900, 100)),
                 2.0, location=(x - 750, 100))
    levels = ng.nodes.new("CompositorNodeLevels")
    levels.label = "Metering"
    levels.location = (x - 600, 100)
    ng.links.new(log, levels.inputs["Image"])
    average = _fmath(ng, "POWER", 2.0, levels.outputs["Mean"], location=(x - 450, 100))
    wanted = _fmath(ng, "DIVIDE", L.MIDDLE_GREY, average, location=(x - 300, 100))
    limit = _fmath(ng, "MINIMUM", _fmath(ng, "MAXIMUM", wanted, lo, location=(x - 200, 100)), hi, location=(x - 100, 100))
    ng.links.new(limit, v.node.inputs["Scale"])
    return v


def _bloom(ng, image, post, scene, x):
    """The game's bloom of the exposed image (VRF downsample_bloomthreshold,
    gaussian_bloom_blur): bright pass weight sat((luma - T) /
    width), luma = (0.3, 0.59, 0.11), times the largest strength, blurred
    at 1/4 .. 1/32 of the screen and summed with the level weights."""
    b = post.bloom
    luma = ng.nodes.new("ShaderNodeVectorMath")
    luma.operation = "DOT_PRODUCT"
    luma.location = (x, -300)
    ng.links.new(image, luma.inputs[0])
    luma.inputs[1].default_value = (0.3, 0.59, 0.11)
    w = _fmath(ng, "MULTIPLY_ADD", luma.outputs["Value"], 1.0 / b["width"], -b["threshold"] / b["width"],
               location=(x + 150, -300))
    w.node.use_clamp = True
    bright = _vmath(ng, "SCALE", image, location=(x + 300, -300))
    ng.links.new(w, bright.node.inputs["Scale"])
    scaled = _vmath(ng, "SCALE", bright, location=(x + 450, -300))
    scaled.node.inputs["Scale"].default_value = max(b["add"], b["screen"], b["blur"])
    total = None
    height = max(scene.render.resolution_y * scene.render.resolution_percentage / 100.0, 1.0)
    for i, (down, rgb) in enumerate(b["levels"]):
        if not any(rgb):
            continue
        blur = ng.nodes.new("CompositorNodeBlur")
        blur.location = (x + 600, -300 - 200 * i)
        blur.label = f"Bloom 1/{down}"
        blur.inputs["Type"].default_value = "Gaussian"
        factor = BLOOM_RADIUS * down / 1080.0
        blur.inputs["Size"].default_value = (height * factor, height * factor)
        _bloom_size_driver(ng, blur.inputs["Size"], scene, factor)
        ng.links.new(scaled, blur.inputs["Image"])
        level = _vmath(ng, "MULTIPLY", blur.outputs["Image"], location=(x + 800, -300 - 200 * i))
        level.node.inputs[1].default_value = rgb
        total = level if total is None else _vmath(ng, "ADD", total, level, location=(x + 950, -300 - 200 * i))
    if total is not None:
        total.node.label = "Bloom"
    return total


def _tonemap(ng, image, post, x, bloom=None):
    """The game's curve per channel on the exposed image, clamped to [0, 1].
    ``bloom``: added before the curve (Add mode), or blended in (Blur
    mode), as VRF post_processing."""
    v = image
    if bloom is not None:
        b = post.bloom
        top = max(b["add"], b["screen"], b["blur"])
        if b["blur"] > 0.0:
            v = _vmath(ng, "SCALE", v, location=(x + 50, 350))
            v.node.inputs["Scale"].default_value = 1.0 - min(b["blur"], 1.0)
            v = _vmath(ng, "MULTIPLY_ADD", bloom, b["blur"] / top, v, location=(x + 80, 350))
        if b["add"] > 0.0:
            v = _vmath(ng, "MULTIPLY_ADD", bloom, b["add"] / top, v, location=(x + 100, 350))
            v.node.label = "Bloom Add"
    if post.tonemap is None:
        return v
    n1, n0, a, b, df, k = L.hable_rational(post.tonemap)
    g = L.curve_gain(post.tonemap)      # curve of g v
    n1, n0, a, b = n1 * g * g, n0 * g, a * g * g, b * g
    num = _vmath(ng, "MULTIPLY", v, _vmath(ng, "MULTIPLY_ADD", v, n1, n0, location=(x + 150, 400)),
                 location=(x + 300, 400))
    den = _vmath(ng, "MULTIPLY_ADD", v, _vmath(ng, "MULTIPLY_ADD", v, a, b, location=(x + 150, 200)), df,
                 location=(x + 300, 200))
    curve = _vmath(ng, "SCALE", _vmath(ng, "DIVIDE", num, den, location=(x + 450, 300)), location=(x + 600, 300))
    curve.node.inputs["Scale"].default_value = k
    curve.node.label = "Tone Map"
    return _vmath(ng, "MINIMUM", _vmath(ng, "MAXIMUM", curve, 0.0, location=(x + 750, 300)), 1.0,
                  location=(x + 900, 300))


def _color_correct(ng, image, lut, x):
    """Trilinear lookup in the LUT strip: two bilinear Map UV samples in
    the blue slices around the color, mixed by blue's fraction."""
    n = int(lut.get("cs_map_lut", lut.size[1]))
    s = _vmath(ng, "SCALE", image, location=(x, 300))
    s.node.inputs["Scale"].default_value = n - 1
    sep = ng.nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (x + 150, 300)
    ng.links.new(s, sep.inputs[0])
    r, g, b = sep.outputs
    b0 = _fmath(ng, "MINIMUM", _fmath(ng, "FLOOR", b, location=(x + 300, 150)), n - 2, location=(x + 450, 150))
    frac = _fmath(ng, "SUBTRACT", b, b0, location=(x + 600, 150))
    rr = _fmath(ng, "MULTIPLY_ADD", r, 1.0 / (n * n), 0.5 / (n * n), location=(x + 300, 450))
    u0 = _fmath(ng, "MULTIPLY_ADD", b0, 1.0 / n, rr, location=(x + 450, 450))
    u1 = _fmath(ng, "ADD", u0, 1.0 / n, location=(x + 600, 450))
    vv = _fmath(ng, "MULTIPLY_ADD", g, 1.0 / n, 0.5 / n, location=(x + 450, 300))
    img = ng.nodes.new("CompositorNodeImage")
    img.image = lut
    img.location = (x + 600, 600)
    looks = []
    for i, u in enumerate((u0, u1)):
        uv = ng.nodes.new("ShaderNodeCombineXYZ")
        uv.location = (x + 750, 450 - 150 * i)
        ng.links.new(u, uv.inputs["X"])
        ng.links.new(vv, uv.inputs["Y"])
        uv.inputs["Z"].default_value = 1.0   # Map UV takes z as the coverage of the UV
        look = ng.nodes.new("CompositorNodeMapUV")
        look.location = (x + 900, 450 - 150 * i)
        look.inputs["Extension X"].default_value = "Extend"
        look.inputs["Extension Y"].default_value = "Extend"
        ng.links.new(img.outputs["Image"], look.inputs["Image"])
        ng.links.new(uv.outputs[0], look.inputs["UV"])
        looks.append(look.outputs["Image"])
    mix = ng.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.label = "Color Correction"
    mix.location = (x + 1050, 300)
    ng.links.new(frac, mix.inputs["Factor"])
    ng.links.new(looks[0], mix.inputs["A"])
    ng.links.new(looks[1], mix.inputs["B"])
    return mix.outputs["Result"]


def _screen(ng, image, bloom, post, x):
    """Screen bloom on the gamma encoded image (VRF post_processing):
    b = sat(bloom / (bloom + 0.187) x 1.035) x share,
    image + b - image x b."""
    b = post.bloom
    soft = _vmath(ng, "DIVIDE", bloom, _vmath(ng, "ADD", bloom, BLOOM_SCREEN_KNEE, location=(x + 150, 50)),
                  location=(x + 300, 100))
    share = b["screen"] / max(b["add"], b["screen"], b["blur"])
    k = _vmath(ng, "SCALE", soft, location=(x + 450, 100))
    k.node.inputs["Scale"].default_value = 1.035
    sat = _vmath(ng, "MINIMUM", _vmath(ng, "MAXIMUM", k, 0.0, location=(x + 600, 100)), 1.0, location=(x + 750, 100))
    blend = _vmath(ng, "SCALE", sat, location=(x + 900, 100))
    blend.node.inputs["Scale"].default_value = share
    blend.node.label = "Bloom Screen"
    # image + blend (1 - image)
    rest = _vmath(ng, "SUBTRACT", 1.0, image, location=(x + 750, 250))
    return _vmath(ng, "MULTIPLY_ADD", blend, rest, image, location=(x + 1050, 250))


def post_nodes(ng, image, post, x=600, scene=None):
    """The game's post processing on a linear image: exposure, bloom and
    tone map, screen bloom and the color correction LUT in sRGB space,
    back to linear for Blender's Standard view."""
    image = _expose(ng, image, post.exposure, x - 700)
    bloom = _bloom(ng, image, post, scene, x - 600) if post.bloom is not None and scene is not None else None
    image = _tonemap(ng, image, post, x, bloom)
    screen = bloom is not None and post.bloom["screen"] > 0.0
    if post.lut is None and not screen:
        return image
    srgb = _convert(ng, image, "Linear Rec.709", "sRGB", (x + 1050, 300))
    if screen:
        srgb = _screen(ng, srgb, bloom, post, x + 1100)
    graded = _color_correct(ng, srgb, post.lut, x + 2100) if post.lut is not None else srgb
    return _convert(ng, graded, "sRGB", "Linear Rec.709", (x + 3300, 300))


def _math(ng, op, a, b=None, c=None, location=(0, 0), clamp=False):
    node = ng.nodes.new("ShaderNodeMath")
    node.operation = op
    node.use_clamp = clamp
    node.location = location
    for sock, v in zip(node.inputs, (a, b, c)):
        if v is None:
            continue
        if isinstance(v, (int, float)):
            sock.default_value = v
        else:
            ng.links.new(v, sock)
    return node.outputs[0]


def _fog_color(ng, levels, ray, density, fog, x, y):
    """Color of the sky in view direction, blurred by how thin the fog is."""
    xyz = ng.nodes.new("ShaderNodeSeparateXYZ")
    xyz.location = (x, y)
    ng.links.new(ray, xyz.inputs[0])
    # Blender's equirectangular mapping, as library.sky writes the images
    lon = _math(ng, "ARCTAN2", xyz.outputs[1], xyz.outputs[0], location=(x + 300, y))
    u = _math(ng, "MULTIPLY_ADD", lon, -0.5 / math.pi, 0.5 + fog.yaw / 360.0, location=(x + 450, y))
    lat = _math(ng, "ARCSINE", xyz.outputs[2], location=(x + 300, y - 170))
    v = _math(ng, "MULTIPLY_ADD", lat, 1.0 / math.pi, 0.5, location=(x + 450, y - 170))
    uv = ng.nodes.new("ShaderNodeCombineXYZ")
    uv.location = (x + 600, y)
    uv.inputs[2].default_value = 1.0        # Map UV takes it as alpha
    ng.links.new(u, uv.inputs[0])
    ng.links.new(v, uv.inputs[1])
    last = levels[-1][0]
    mip = _math(ng, "MULTIPLY_ADD", density, -fog.lod_bias * last, last, location=(x + 600, y - 350))
    color = None
    for i, (level, image, strength) in enumerate(levels):
        tex = ng.nodes.new("CompositorNodeImage")
        tex.image = image
        tex.location = (x + 600, y - 550 - 300 * i)
        look = ng.nodes.new("CompositorNodeMapUV")
        look.location = (x + 800, y - 300 * i)
        look.inputs["Extension X"].default_value = "Repeat"
        look.inputs["Extension Y"].default_value = "Extend"
        ng.links.new(tex.outputs["Image"], look.inputs["Image"])
        ng.links.new(uv.outputs[0], look.inputs["UV"])
        if color is None:
            color = look.outputs["Image"]
            continue
        prev = levels[i - 1][0]
        fac = _math(ng, "MULTIPLY_ADD", mip, 1.0 / (level - prev), -prev / (level - prev),
                    location=(x + 1000, y - 300 * i), clamp=True)
        mix = ng.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.location = (x + 1150, y - 300 * i)
        ng.links.new(fac, mix.inputs["Factor"])
        ng.links.new(color, mix.inputs["A"])
        ng.links.new(look.outputs["Image"], mix.inputs["B"])
        color = mix.outputs["Result"]
    return _vmath(ng, "MULTIPLY", color, levels[0][2], location=(x + 1300, y))


def _fog_layers(ng, scene, rl, image, fogs, scale, location):
    """A layer's image under its fog (see ``setup_fog``)."""
    x, y = location
    cam = ng.nodes.new("ShaderNodeCombineXYZ")
    cam.label = "Camera Position"
    cam.location = (x, y - 200)
    for i in range(3):
        _camera_driver(ng, cam.inputs[i], scene, f"matrix_world[3][{i}]")
    ray = _vmath(ng, "SUBTRACT", rl.outputs["Position"], cam.outputs[0], location=(x + 150, y - 100))
    length = ng.nodes.new("ShaderNodeVectorMath")
    length.operation = "LENGTH"
    length.location = (x + 300, y - 250)
    ng.links.new(ray, length.inputs[0])
    distance = length.outputs["Value"]
    ray = _vmath(ng, "NORMALIZE", ray, location=(x + 300, y - 100))
    z = ng.nodes.new("ShaderNodeSeparateXYZ")
    z.location = (x + 150, y - 350)
    ng.links.new(rl.outputs["Position"], z.inputs[0])
    solid = _math(ng, "LESS_THAN", rl.outputs["Depth"], SKY_DEPTH, location=(x + 300, y - 450))
    solid.node.label = "Not Sky"
    _sky_threshold_driver(ng, solid.node.inputs[1], scene)
    # the Cycles viewport leaves depth and position empty (0): no fog there
    known = _math(ng, "GREATER_THAN", rl.outputs["Depth"], 0.0, location=(x + 300, y - 600))
    solid = _math(ng, "MULTIPLY", solid, known, location=(x + 450, y - 450))
    for fog, levels in fogs:
        x += 500
        span = max(fog.end - fog.start, 1.0) * scale
        density = _math(ng, "MULTIPLY_ADD", distance, 1.0 / span, -fog.start * scale / span,
                        location=(x, y - 200), clamp=True)
        density = _math(ng, "POWER", density, fog.falloff, location=(x + 150, y - 200))
        if fog.height is not None:
            full, none, exponent = fog.height
            span = (full - none) * scale
            height = _math(ng, "MULTIPLY_ADD", z.outputs[2], 1.0 / span, -none * scale / span,
                           location=(x, y - 400), clamp=True)
            height = _math(ng, "POWER", height, exponent, location=(x + 150, y - 400))
            density = _math(ng, "MULTIPLY", density, height, location=(x + 300, y - 300))
        amount = _math(ng, "MULTIPLY", density, min(max(fog.max_opacity, 0.0), 1.0), location=(x + 450, y - 200))
        amount = _math(ng, "MULTIPLY", amount, solid, location=(x + 600, y - 200))
        tint = ng.nodes.new("CompositorNodeSetAlpha")
        tint.inputs["Type"].default_value = "Apply Mask"
        tint.inputs["Image"].default_value = (*fog.color[:3], 1.0)
        ng.links.new(rl.outputs["Alpha"], tint.inputs["Alpha"])
        if levels:
            ng.links.new(_fog_color(ng, levels, ray, density, fog, x + 600, y - 600), tint.inputs["Image"])
            x += 1500
        tint.location = (x + 600, y - 50)
        fog_color = _daytime_fog(ng, tint.outputs["Image"], scene, (x + 700, y - 250))
        mix = ng.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.label = "Fog"
        mix.location = (x + 800, y)
        ng.links.new(amount, mix.inputs["Factor"])
        ng.links.new(image, mix.inputs["A"])
        ng.links.new(fog_color, mix.inputs["B"])
        image = mix.outputs["Result"]
        x += 500
    return image


def setup_fog(scene, fogs, scale, sky_layer=None, post=None, sky_fogs=()):
    """Compositor: fog, the 3D skybox behind the map and the game's post
    processing (``post``, see ``post_nodes``; the caller switches the view
    to ``post_view``). ``sky_layer`` and ``post`` may each be None.

    ``fogs`` / ``sky_fogs``: fog layers of the map and of the 3D skybox,
    [(Fog, sky levels of ``fog_sky`` or None)]. The game blends every
    surface towards the fog color by its distance and height
    (``Fog.opacity``), and the 3D skybox as if it stood there in full
    size, as it does in the import. Distance, height and view direction
    come from the position pass. The mist pass is no use: Cycles averages
    it over samples, so the few samples through a nearly clear decal that
    reach the background leave speckles of full fog. The sky itself gets
    no fog: the depth pass skips surfaces under the alpha threshold, and
    the background lies at the camera's clip end (EEVEE) or beyond
    (Cycles); a driver follows the clip end.

    The film is transparent, so each layer's image holds only its
    geometry, premultiplied by its coverage, and the world comes as the
    environment pass (weighted by what shows through, see
    ``_environment``). The map goes over the skybox layer (its image plus
    environment), or over its own environment without a skybox: soft edges
    and translucent cards blend with the sky instead of switching per
    pixel.
    Returns False if the scene already uses another compositor setup,
    None before Blender 5.0 (no compositor node groups).
    """
    if not hasattr(scene, "compositing_node_group"):
        return None     # compositor node groups need Blender 5.0
    current = scene.compositing_node_group
    if current is not None and not current.get("cs_map_fog"):
        return False
    scene.render.film_transparent = True
    engine = scene.render.engine
    scene.render.engine = "BLENDER_EEVEE"       # the transparent pass only has a socket there
    try:
        _fog_nodes(scene, fogs, scale, sky_layer, post, sky_fogs)
    finally:
        scene.render.engine = engine
    return True


def _fog_nodes(scene, fogs, scale, sky_layer, post, sky_fogs):
    current = scene.compositing_node_group
    for vl in scene.view_layers:
        vl.use_pass_z = True
        vl.use_pass_position = True
        vl.eevee.use_pass_transparent = True
        vl.use_pass_environment = True
    ng = current or bpy.data.node_groups.new(FOG_GROUP, "CompositorNodeTree")
    ng["cs_map_fog"] = True
    if ng.animation_data is not None:
        ng.animation_data_clear()
    ng.nodes.clear()
    if not any(i.in_out == "OUTPUT" for i in ng.interface.items_tree):
        ng.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    main = next((vl for vl in scene.view_layers if not vl.get("cs_map_sky")), scene.view_layers[0])
    rl = ng.nodes.new("CompositorNodeRLayers")
    rl.scene = scene
    rl.layer = main.name
    rl.location = (-500, 0)
    image = rl.outputs["Image"]
    if fogs:
        image = _fog_layers(ng, scene, rl, image, fogs, scale, (-500, 2500))
    if sky_layer is not None:
        rs = ng.nodes.new("CompositorNodeRLayers")
        rs.scene = scene
        rs.layer = sky_layer.name
        rs.location = (-500, -500)
        sky = rs.outputs["Image"]
        if sky_fogs:
            sky = _fog_layers(ng, scene, rs, sky, sky_fogs, scale, (-500, 5000))
        sky = _add(ng, sky, _environment(ng, rs, (-200, -700)), (150, -500))
        sky.node.label = "3D Skybox"
        over = ng.nodes.new("CompositorNodeAlphaOver")
        over.location = (300, 0)
        ng.links.new(sky, over.inputs["Background"])
        ng.links.new(image, over.inputs["Foreground"])
        image = over.outputs["Image"]
    else:
        image = _add(ng, image, _environment(ng, rl, (-200, -500)), (300, 0))
    opaque = ng.nodes.new("CompositorNodeSetAlpha")
    opaque.location = (400, 0)
    opaque.inputs["Type"].default_value = "Replace Alpha"
    opaque.inputs["Alpha"].default_value = 1.0
    ng.links.new(image, opaque.inputs["Image"])
    image = opaque.outputs["Image"]
    if post is not None:
        image = post_nodes(ng, image, post, scene=scene)
    out = ng.nodes.new("NodeGroupOutput")
    out.location = (3200, 0)
    ng.links.new(image, out.inputs[0])
    scene.compositing_node_group = ng
