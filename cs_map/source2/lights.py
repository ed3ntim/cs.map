# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Light entities to renderer independent light descriptions.

Conventions found in the official maps (see CONTEXT.md, phase 4):

- ``brightness`` of ``light_omni2`` / ``light_rect`` / ``light_barn`` is
  in stops: intensity = 2 ** brightness * brightnessscale (the compiler
  writes the same value as ``brightness_legacy``). ``light_environment``
  uses the value directly.
- The intensity is the game irradiance 100 units in front of the light
  (VRF ``LinearBrightnessDistance``; ``brightness_candelas`` = intensity
  * 1000 / 4 pi for every class). The game shades ``albedo * light * N.L`` without the 1/pi of
  a Lambert BRDF, so Blender needs pi times the irradiance.
- Lights face +X of the entity rotation. ``light_rect`` is a one sided
  rectangle (``size_params`` width, height), ``light_barn`` a frustum
  with tan(half angle) = ``size_params`` x / y, ``light_omni2`` a sphere
  or a spot cone (``outer_angle`` / ``inner_angle``, half angles).
- ``color`` is sRGB and already contains the color temperature.
"""

import functools
import math

import numpy as np

from . import entities as E

LIGHT_CLASSES = ("light_omni2", "light_rect", "light_barn", "light_environment")
INCH = 0.0254
REFERENCE_DISTANCE = 100.0           # Source units: a light has its brightness this far in front of it
REFERENCE = REFERENCE_DISTANCE * INCH


class Light:
    __slots__ = ("kind", "name", "matrix", "color", "intensity", "radius", "size", "spot_size",
                 "spot_blend", "spot_scale", "gain", "beam", "cookie", "housing", "range", "shadows", "classname", "baked", "bounce")

    def __init__(self, kind, name, matrix, color, intensity, classname=""):
        self.kind = kind            # SUN, POINT, SPOT, AREA
        self.name = name
        self.matrix = matrix        # 4x4 Source units, light shines along local -Z (Blender)
        self.color = color          # linear RGB
        self.intensity = intensity  # SUN: game irradiance, else peak intensity at 1 m
        self.radius = 0.0           # Source units (POINT / SPOT), SUN: angle in degrees
        self.size = (0.0, 0.0)      # AREA, Source units
        self.spot_size = math.pi    # full cone angle, radians
        self.spot_blend = 0.0
        self.spot_scale = (1.0, 1.0)  # object scale for rectangular cones (barn lights)
        self.gain = REFERENCE ** 2  # intensity in m2 per brightness (POINT / SPOT)
        self.beam = None            # barn lights: (size_params, distance the cone fits at)
        self.cookie = ""            # texture a barn light projects instead of its soft edge
        self.housing = ()           # objects behind a barn light's luminaire that must not shade it
        self.range = 0.0            # Source units, 0 = unlimited
        self.shadows = True
        self.classname = classname
        self.baked = False          # direct light is in the irradiance lightmap
        self.bounce = 1.0           # bouncescale: the game scales this light's indirect light


def srgb_to_linear(c):
    c = np.clip(np.asarray(c, np.float64), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _float(v, default=0.0):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def _color(ent):
    rgb = E.vec(ent.get("color"), 3, 255.0)
    return tuple(float(x) for x in srgb_to_linear([c / 255.0 for c in rgb]))


# Blender lights point along local -Z; Source lights along +X.
# Ry(-90 deg) maps -Z to +X, keeps Y; Blender local X becomes Source Z.
_TO_SOURCE = np.array([[0.0, 0.0, -1.0, 0.0],
                       [0.0, 1.0, 0.0, 0.0],
                       [1.0, 0.0, 0.0, 0.0],
                       [0.0, 0.0, 0.0, 1.0]])


def light_matrix(ent):
    m = np.identity(4)
    m[:3, :3] = E.angle_matrix(*E.vec(ent.get("angles")))
    m[:3, 3] = E.vec(ent.get("origin"))
    return m @ _TO_SOURCE


def _enabled(ent):
    on = ent.get("enabled", True)
    if isinstance(on, str):
        on = on.strip().lower() not in ("0", "false", "")
    return bool(on) and str(ent.get("directlight", "1")) != "0"


def from_entity(ent):
    """Light for one entity or None (other class, disabled, bounce only)."""
    cls = ent.get("classname", "")
    if cls not in LIGHT_CLASSES or not _enabled(ent):
        return None
    name = str(ent.get("targetname") or cls)
    scale = _float(ent.get("brightnessscale"), 1.0)
    mat = light_matrix(ent)
    shadows = str(ent.get("castshadows", "1")) != "0"
    # directlight 1 without a baked shadow channel: fully baked;
    # the sun (channel 0) and directlight 2 / 3 are realtime in the game
    baked = str(ent.get("directlight", "1")) == "1" and ent.get("bakedshadowindex") is None
    if cls == "light_environment":
        lt = Light("SUN", name, mat, _color(ent), _float(ent.get("brightness"), 1.0) * scale, cls)
        lt.radius = _float(ent.get("angulardiameter"), 0.5)
        lt.shadows = shadows
        lt.baked = baked and cls != "light_environment"
        lt.bounce = max(_float(ent.get("bouncescale"), 1.0), 0.0)
        return lt
    intensity = 2.0 ** _float(ent.get("brightness")) * scale
    size = E.vec(ent.get("size_params"), 3, 0.0)
    if cls == "light_rect":
        lt = Light("AREA", name, mat, _color(ent), intensity, cls)
        # Blender local X is Source Z (height), local Y is Source Y (width)
        lt.size = (max(size[1], 0.1), max(size[0], 0.1))
    elif cls == "light_barn":
        lt = Light("SPOT", name, mat, _color(ent), intensity, cls)
        reach = _float(ent.get("range"))
        _tilt(lt, E.vec(ent.get("shear"), 2, 0.0), reach)
        lt.beam = size, max(reach, 2.0) * 0.5 if reach > 0.0 else REFERENCE_DISTANCE
        tan_x, tan_y, lt.gain = _barn(*lt.beam)
        ax = math.atan(max(tan_x, 1e-3))
        ay = math.atan(max(tan_y, 1e-3))
        lt.spot_size = min(2.0 * max(ax, ay), math.pi)
        tx, ty = math.tan(min(ax, 1.55)), math.tan(min(ay, 1.55))
        # local X is Source Z (size y), local Y is Source Y (size x)
        lt.spot_scale = (ty / max(tx, ty), tx / max(tx, ty))
        lt.cookie = str(ent.get("lightcookie") or "")
        if not lt.cookie:       # a cookie replaces the soft edge (lighting.apply_cookies)
            shape_spot(lt, soft_edge(min(max(_float(ent.get("soft_x")), _float(ent.get("soft_y")), 0.0), 1.0)))
        lt.radius = _float(ent.get("luminaire_size")) * 0.5
    else:
        outer = _float(ent.get("outer_angle"), 180.0)
        inner = _float(ent.get("inner_angle"), outer)
        if outer < 179.0:
            lt = Light("SPOT", name, mat, _color(ent), intensity, cls)
            lt.spot_size = min(math.radians(2.0 * outer), math.pi)
            lt.spot_blend = min(max(1.0 - inner / outer, 0.0), 1.0) if outer > 0 else 0.0
        else:
            lt = Light("POINT", name, mat, _color(ent), intensity, cls)
        lt.radius = size[0]
    lt.range = _float(ent.get("range"))
    lt.shadows = shadows
    lt.baked = baked
    lt.bounce = max(_float(ent.get("bouncescale"), 1.0), 0.0)
    return lt


def _tilt(lt, shear, reach):
    """Turn a barn light along its sheared beam: the middle of the far end
    is moved by ``shear`` (VRF ComputePerspectiveBarnGeometry)."""
    if reach <= 0.0 or not any(shear):
        return
    m = lt.matrix                           # local X is Source Z (up), local Y Source Y
    old = -m[:3, 2]
    new = old + (shear[0] * m[:3, 1] + shear[1] * m[:3, 0]) / reach
    new /= np.linalg.norm(new)
    axis = np.cross(old, new)
    k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    m[:3, :3] = (np.identity(3) + k + k @ k / (1.0 + old @ new)) @ m[:3, :3]


def _barn(size, d):
    """(tan of the half angles x, y, gain) of a barn light as a spot at its
    luminaire that fits the beam at distance ``d``.

    x / y are the half extents of the luminaire, the beam widens by z per
    unit. The light falls off from the eye 1 / z behind the luminaire and has
    its brightness REFERENCE_DISTANCE in front of it (VRF ComputeIntensity,
    ComputePerspectiveBarnGeometry; z = 0: parallel rays without falloff).
    A lamp could shade an eye behind it, so the spot starts at the luminaire
    and has the width and brightness of the beam at one distance: half the
    range, or where the light falls (``focus``)."""
    z = max(size[2], 0.0)
    wide = (1.0 + z * d) / d
    bright = (1.0 + z * REFERENCE_DISTANCE) / (1.0 + z * d)
    return size[0] * wide, size[1] * wide, (bright * d * INCH) ** 2


def focus(lt, d):
    """Fit the spot of a barn light to its beam at distance ``d`` (Source units)."""
    size, old = lt.beam
    (ax, ay, ag), (bx, by, bg) = _barn(size, old), _barn(size, d)
    wide = max(bx, by) / max(ax, ay, 1e-6)
    lt.spot_size = 2.0 * math.atan(math.tan(min(lt.spot_size * 0.5, 1.55)) * wide)
    lt.gain *= bg / ag
    lt.beam = size, d


def eye(lt):
    """Point a barn light's beam widens from, behind its luminaire, or None (parallel rays)."""
    z = lt.beam[0][2]
    return None if z <= 0.0 else lt.matrix[:3, 3] + lt.matrix[:3, 2] / z


def to_eye(lt):
    """Move the spot of a barn light to its eye: width and falloff fit at every distance."""
    size, d = lt.beam
    back = 1.0 / size[2]
    ax, ay, gain = _barn(size, d)
    wide = max(size[0], size[1]) * size[2] / max(ax, ay, 1e-6)
    lt.matrix[:3, 3] = eye(lt)
    lt.spot_size = 2.0 * math.atan(math.tan(min(lt.spot_size * 0.5, 1.55)) * wide)
    lt.gain *= ((back + REFERENCE_DISTANCE) * INCH) ** 2 / gain
    if lt.range > 0.0:
        lt.range += back
    lt.beam = None


def beam_rays(lt):
    """(starts, directions) of rays through a barn light's beam, Source units.
    The directions advance by 1 along the axis."""
    size = lt.beam[0]
    up, left, axis = lt.matrix[:3, 0], lt.matrix[:3, 1], -lt.matrix[:3, 2]
    side = [(0.0, 0.0)] + [(r * math.cos(a), r * math.sin(a)) for r in (0.4, 0.8)
                           for a in np.arange(8) * math.pi / 4.0]
    off = np.array([u * size[0] * left + v * size[1] * up for u, v in side])
    return lt.matrix[:3, 3] + off, axis + off * max(size[2], 0.0)


PROFILE = (np.arange(20) + 0.5) / 20.0       # beam radii a profile is sampled at, 1 = edge


def soft_edge(soft):
    """Brightness over PROFILE of a barn light without cookie (GetBarnLightSoftEdge)."""
    t = np.clip((1.0 - PROFILE) / max(soft, 1e-4), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _spot_mask(wide, blend):
    """Blender's spot over PROFILE: smoothstep of its cone, ``wide`` times the beam."""
    t = np.clip((1.0 - (PROFILE / wide) ** 2) / max(blend, 1e-4), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@functools.lru_cache(maxsize=None)
def fit_spot(profile):
    """(width, blend, gain) of the Blender spot closest to a beam's brightness
    over its radius (tuple of PROFILE length), as the eye sees it (cube root):
    the dim rim of a beam is what makes it look soft."""
    profile = np.cbrt(np.array(profile))
    best = None
    for wide in np.arange(0.4, 1.01, 0.05):
        for blend in np.arange(0.0, 1.01, 0.1):
            mask = np.cbrt(_spot_mask(wide, blend))
            gain = float((mask * profile * PROFILE).sum() / max((mask * mask * PROFILE).sum(), 1e-9))
            err = float(((gain * mask - profile) ** 2 * PROFILE).sum())
            if best is None or err < best[0] - 1e-9:
                best = err, float(wide), float(blend), gain ** 3
    return best[1:]


def shape_spot(lt, profile):
    wide, lt.spot_blend, gain = fit_spot(tuple(float(v) for v in profile))
    lt.spot_size = 2.0 * math.atan(math.tan(min(lt.spot_size * 0.5, 1.55)) * wide)
    lt.gain *= gain


def lights(ents):
    out = []
    for ent in ents:
        lt = from_entity(ent)
        if lt is not None:
            out.append(lt)
    return out


def sun(lts):
    """(unit direction towards the sun, linear color x irradiance) of the
    first sun light, or None. Source axes; the game's sunDir / sunColor."""
    for lt in lts:
        if lt.kind == "SUN":
            d = np.asarray(lt.matrix, float)[:3, 2]   # local +Z: against the light (+X of the entity)
            d = d / max(np.linalg.norm(d), 1e-9)
            return tuple(float(x) for x in d), tuple(float(c) * lt.intensity for c in lt.color)
    return None


# rect lights calibrated against the lightmaps (Cycles renders of the same
# view in relit and baked, #20, cs_office)
AREA_GAIN = 3.0 * math.pi


def blender_energy(lt, scale):
    """Blender light power (W, or W/m2 for the sun).

    ``scale``: Blender units per Source unit. Intensities are defined per
    meter, so distances in Blender units need (m per BU)^2.
    """
    if lt.kind == "SUN":
        return math.pi * lt.intensity
    m_per_bu = INCH / scale
    factor = math.pi * m_per_bu ** 2      # pi: game shading has no 1/pi
    if lt.kind == "AREA":
        return AREA_GAIN * math.pi * lt.intensity * factor   # one sided Lambert emitter: I0 = P / pi
    return lt.gain * 4.0 * math.pi * lt.intensity * factor  # point / spot: I = P / 4 pi


# -- sky ----------------------------------------------------------------------

def _sky_look(ent):
    return (ent.get("skyname"), _float(ent.get("brightnessscale"), 1.0),
            tuple(round(float(a), 2) for a in E.vec(ent.get("angles"))),
            tuple(float(c) for c in E.vec(ent.get("tint_color"), 3, 255.0)))


def sky_setup(ents, sky_ents=()):
    """(lighting env_sky, visible env_sky, light_environment) entities.

    light_environment.skytexture names the env_sky used for lighting
    (inferno has a separate Hosek-Wilkie sky for that); the visible sky
    is another env_sky if there is one. The lighting sky may be disabled
    (it only feeds the bake, inferno); a visible sky must be enabled.
    The 3D skybox map draws the sky with its own env_sky if it has one
    (``sky_ents``): poseidon and ancient show another sky than the one
    they are lit with, mirage turns it.
    """
    all_skies = [e for e in ents if e.get("classname") == "env_sky" and e.get("skyname")]
    skies = [e for e in all_skies if str(e.get("StartDisabled", False)).lower() not in ("1", "true")]
    env = next((e for e in ents if e.get("classname") == "light_environment"), None)
    by_name = {str(e.get("targetname", "")): e for e in all_skies}
    light = by_name.get(str(env.get("skytexture", ""))) if env else None
    if light is None and not skies:
        return None, None, env
    light = light or skies[0]
    visible = next((e for e in skies if e.get("skyname") != light.get("skyname")), None)
    visible = visible or (light if not skies or light in skies else skies[0])
    drawn = next((e for e in sky_ents if e.get("classname") == "env_sky" and e.get("skyname") and _active(e)), None)
    if drawn is not None and _sky_look(drawn) != _sky_look(visible):
        visible = drawn
    return light, visible, env


def post_volume(ents):
    """The master post processing volume (or the first one), None without."""
    vols = [e for e in ents if e.get("classname") == "post_processing_volume"]
    if not vols:
        return None
    return next((e for e in vols if str(e.get("master")).lower() in ("1", "true")), vols[0])


MIDDLE_GREY = 0.18


def exposure_range(ents):
    """(min, max) exposure of the master post processing volume, (1, 1) without."""
    vol = post_volume(ents)
    if vol is None or str(vol.get("enableexposure", True)).lower() in ("0", "false"):
        return 1.0, 1.0
    lo = max(_float(vol.get("minexposure"), 1.0), 1e-3)
    return lo, max(_float(vol.get("maxexposure"), lo), lo)   # nuke has max < min, the game stays at min


def exposure(ents):
    """One exposure for the whole map: the middle of its range."""
    return sum(exposure_range(ents)) * 0.5


def _hable_params(p):
    a = _float(p.get("m_flShoulderStrength"))
    b = _float(p.get("m_flLinearStrength"), 0.5)
    c = _float(p.get("m_flLinearAngle"), 0.1)
    d = _float(p.get("m_flToeStrength"), 0.2)
    e = _float(p.get("m_flToeNum"), 0.02)
    f = max(_float(p.get("m_flToeDenom"), 0.3), 1e-6)
    w = max(_float(p.get("m_flWhitePoint"), 4.0), 1e-3)
    return a, b, c, d, e, f, w


def hable(x, p):
    """Valve's filmic curve (Hable / Uncharted 2), normalized to the white point."""
    a, b, c, d, e, f, w = _hable_params(p)

    def h(v):
        return (v * (a * v + c * b) + d * e) / (v * (a * v + b) + d * f) - e / f
    return h(x) / h(w)


def hable_rational(p):
    """The normalized curve as v (n1 v + n0) / (a v^2 + b v + df) x k.

    Same values as ``hable`` with the constant e / f folded into the
    numerator, which keeps float precision in the shadows (the linear
    curves of dust2 or mirage subtract two numbers near 1 otherwise).
    Returns (n1, n0, a, b, df, k)."""
    a, b, c, d, e, f, w = _hable_params(p)
    n1, n0, df = a * (f - e), b * (c * f - e), d * f
    g = w * (n1 * w + n0) / (a * w * w + b * w + df)
    return n1, n0, a, b, df, 1.0 / g if g else 1.0


def curve_gain(p):
    """Factor in front of the curve that keeps middle grey where it is.

    Fitted on 40 game images of 13 maps (median error 0.12 stops, no free
    parameter). ``m_flExposureBias`` has no visible effect (cobblestone)."""
    out = hable(MIDDLE_GREY, p)
    return MIDDLE_GREY / out if out > 1e-6 else 1.0


BLOOM_LEVELS = (4, 8, 16, 32)    # the game's blur mips: 1/4 .. 1/32 of the screen


def bloom(data):
    """Bloom of a post processing DATA block (VRF BloomSettings) or None.

    dict: ``add`` / ``screen`` / ``blur`` strengths, ``threshold`` and
    ``width`` of the bright pass, ``levels`` = [(downscale, rgb weight)]:
    m_flBlurWeight x m_vBlurTint per blur level, the first two both on the
    1/4 level. None without bloom or with all strengths 0."""
    if not data or not data.get("m_bHasBloomParams"):
        return None
    p = data.get("m_bloomParams") or {}
    add = max(_float(p.get("m_flBloomStrength"), 1.0), 0.0)
    screen = max(_float(p.get("m_flScreenBloomStrength"), 0.0), 0.0)
    blur = max(_float(p.get("m_flBlurBloomStrength"), 0.0), 0.0)
    if max(add, screen, blur) <= 0.0:
        return None
    weights = list(p.get("m_flBlurWeight") or [0.2] * 5)
    tints = list(p.get("m_vBlurTint") or [[1.0, 1.0, 1.0]] * 5)
    weights += [0.2] * (5 - len(weights))
    tints += [[1.0, 1.0, 1.0]] * (5 - len(tints))
    per = [tuple(_float(w) * _float(c) for c in t[:3]) for w, t in zip(weights[:5], tints[:5])]
    first = tuple(a + b for a, b in zip(per[0], per[1]))
    levels = list(zip(BLOOM_LEVELS, [first] + per[2:]))
    return {"add": add, "screen": screen, "blur": blur,
            "threshold": _float(p.get("m_flBloomThreshold"), 1.05),
            "width": max(_float(p.get("m_flBloomThresholdWidth"), 1.661), 1e-4), "levels": levels}


def color_correction(data):
    """The post processing color correction LUT as (size, RGBA8 bytes) in
    [b][g][r] order, indexed and valued in sRGB (gamma) space; None
    without one."""
    if not data or not data.get("m_bHasColorCorrection"):
        return None
    n = int(data.get("m_nColorCorrectionVolumeDim") or 0)
    raw = data.get("m_colorCorrectionVolumeData")
    if n < 2 or raw is None or len(raw) != n * n * n * 4:
        return None
    return n, bytes(raw)


def view_settings(tonemap, auto_exposure=1.0):
    """(Blender view transform, exposure in stops) close to the game tonemap.

    Maps use either a linear curve up to the white point (shoulder 0:
    dust2, mirage, nuke, overpass) or the classic filmic curve (white
    point 4). The first is Blender's Standard view, the second is close
    to Khronos PBR Neutral. Both keep middle grey, as the game does
    (``curve_gain``).
    """
    linear = tonemap and _float(tonemap.get("m_flShoulderStrength")) <= 0.0
    return "Standard" if linear else "Khronos PBR Neutral", math.log2(max(auto_exposure, 1e-6))


# -- fog ----------------------------------------------------------------------

class Fog:
    """One fog layer: blends what lies behind it towards a color.

    opacity = max x clamp((d - start) / (end - start)) ^ falloff x height
    term; the height term is 1 at ``height[0]`` and 0 at ``height[1]``
    (Source units, either way up), to the power of ``height[2]``. ``height``
    is None for fog that is the same at every height."""
    __slots__ = ("start", "end", "max_opacity", "falloff", "color", "height", "sky_material", "brightness",
                 "lod_bias", "yaw")

    def __init__(self, start, end, max_opacity, falloff=1.0, color=(0.5, 0.5, 0.5), height=None, sky_material="",
                 brightness=1.0, lod_bias=0.0, yaw=0.0):
        self.start = start              # Source units, radial view distance
        self.end = end
        self.max_opacity = max_opacity
        self.falloff = falloff          # exponent on the linear distance term
        self.color = color              # linear RGB (gradient fog)
        self.height = height            # (start, end, exponent) or None
        self.sky_material = sky_material  # cubemap fog: color from this sky, in view direction
        self.brightness = brightness    # of the sky entity
        self.yaw = yaw                  # degrees the sky is turned by
        self.lod_bias = lod_bias        # cubemap fog: how much sharper the sky gets in dense fog

    def opacity(self, distance, z=0.0):
        """Fog opacity at a view distance and height (Source units), as the game computes it."""
        t = min(max((distance - self.start) / max(self.end - self.start, 1.0), 0.0), 1.0)
        out = self.max_opacity * t ** self.falloff
        if self.height is not None:
            top, bottom, exponent = self.height
            out *= min(max((z - bottom) / (top - bottom), 0.0), 1.0) ** exponent
        return out


def _active(ent):
    return str(ent.get("StartDisabled", False)).lower() not in ("1", "true")


def _fog_sky(ent, ents):
    """(sky material, brightness, yaw) the cubemap fog takes its color from:
    the env_sky named by cubemapfogskyentity (cubemapfogsource 1) or its
    own cubemapfogskymaterial; the other one if the first is missing."""
    own = str(ent.get("cubemapfogskymaterial") or ""), 1.0, E.vec(ent.get("angles"))[1]
    name = str(ent.get("cubemapfogskyentity") or "")
    sky = next((e for e in ents if name and e.get("classname") == "env_sky" and e.get("targetname") == name), None)
    ref = ("", 1.0, 0.0)
    if sky is not None:
        ref = str(sky.get("skyname") or ""), _float(sky.get("brightnessscale"), 1.0), E.vec(sky.get("angles"))[1]
    order = (ref, own) if int(_float(ent.get("cubemapfogsource"), 2)) == 1 else (own, ref)
    return next((s for s in order if s[0]), ref)


def _fog_height(ent, on, start, end, exponent):
    """Height term of a fog entity, None where it is switched off or has no range."""
    if str(ent.get(on, False)).lower() not in ("1", "true"):
        return None
    lo, hi = _float(ent.get(start)), _float(ent.get(end))
    return (lo, hi, _float(ent.get(exponent), 1.0)) if lo != hi else None


def gradient_fog(ents):
    """The active env_gradient_fog (one color), None without."""
    for ent in ents:
        if ent.get("classname") == "env_gradient_fog" and _active(ent):
            rgb = [c / 255.0 for c in E.vec(ent.get("fogcolor"), 3, 128.0)]
            strength = _float(ent.get("fogstrength"), 1.0)
            return Fog(_float(ent.get("fogstart")), _float(ent.get("fogend"), 4000.0),
                       _float(ent.get("fogmaxopacity"), 1.0), _float(ent.get("fogfalloffexponent"), 1.0),
                       color=tuple(float(c) * strength for c in srgb_to_linear(rgb)),
                       height=_fog_height(ent, "heightfog", "fogstartheight", "fogendheight", "fogverticalexponent"))
    return None


def cubemap_fog(ents):
    """The active env_cubemap_fog (color of the sky in view direction), None without."""
    for ent in ents:
        if ent.get("classname") == "env_cubemap_fog" and _active(ent):
            sky, brightness, yaw = _fog_sky(ent, ents)
            if not sky:
                return None     # no color, no fog
            return Fog(_float(ent.get("cubemapfogstartdistance")), _float(ent.get("cubemapfogenddistance"), 4000.0),
                       _float(ent.get("cubemapfogmaxopacity"), 1.0), _float(ent.get("cubemapfogfalloffexponent"), 1.0),
                       height=_fog_height(ent, "cubemapheightfog", "cubemapfogheightstart", "cubemapfogheightend",
                                          "cubemapfogheightexponent"),
                       sky_material=sky, brightness=brightness, yaw=yaw,
                       lod_bias=_float(ent.get("cubemapfoglodbiase")))
    return None


def fog(ents, sky_ents=()):
    """(map fog layers, 3D skybox fog layers) in the order the game
    applies them: gradient fog, then cubemap fog. The 3D skybox takes its
    own gradient fog if it has one, else the map's, and always the map's
    cubemap fog."""
    gradient, cube = gradient_fog(ents), cubemap_fog(ents)
    return ([f for f in (gradient, cube) if f is not None],
            [f for f in (gradient_fog(sky_ents) or gradient, cube) if f is not None])
