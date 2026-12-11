# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Particle systems (``.vpcf``) to a renderer independent emitter spec.

Only what rain needs (see CONTEXT.md, "Recherche Wetter"): a continuous
emitter, spawn in a box or sphere, initial velocity, lifetime, radius,
alpha and trail length, gravity, trail renderers, and sprite renderers
(the ground splashes) with their sheet animation and growing radius.

Particle attribute fields (``m_nOutputField``): 1 lifetime, 3 radius
(default of ``C_INIT_InitFloat``), 4 roll, 7 alpha, 10 trail length
(seconds), 12 yaw. Positions are game units in the space of control
point 0, which is the entity (origin, angles) for ``info_particle_system``.

Spawn values come out of :func:`sample` as plain numpy arrays, so the
Blender side only has to animate them: position at age ``a`` is
``p0 + v0 * a + g * a^2 / 2``.
"""

import math
from dataclasses import dataclass, field

import numpy as np

FIELD_LIFE = 1
FIELD_RADIUS = 3
FIELD_ROLL = 4         # degrees in the file (VRF InitFloat)
FIELD_ALPHA = 7
FIELD_TRAIL = 10

# Source 2 defaults when no initializer sets the field.
DEFAULT_LIFE = 1.0
DEFAULT_RADIUS = 5.0
DEFAULT_TRAIL = 0.1

MAX_DROPS = 20000      # per emitter, guards against odd rates
MAX_POOL = 40000       # spawn pool per emitter (drops x respawn slots)
MAX_SLOTS = 32
CYCLE_PERIOD = 2.0     # s: the spawn pattern repeats no faster than this
DEFAULT_MAX_LENGTH = 2000.0


def _float_range(v, default):
    """(min, max) of a float input (literal, random, detail level ...)."""
    if v is None:
        return (default, default)
    if isinstance(v, (int, float)):
        return (float(v), float(v))
    if not isinstance(v, dict):
        return (default, default)
    t = v.get("m_nType", "PF_TYPE_LITERAL")
    if t.startswith("PF_TYPE_RANDOM"):
        lo, hi = float(v.get("m_flRandomMin", default)), float(v.get("m_flRandomMax", default))
        return (min(lo, hi), max(lo, hi))
    lit = v.get("m_flLiteralValue", default)
    return (float(lit), float(lit))


def _vec_range(v, default=(0.0, 0.0, 0.0)):
    """(min, max) of a vector input as two 3-tuples."""
    if v is None:
        return (tuple(default), tuple(default))
    if isinstance(v, (list, tuple)):
        t = tuple(float(c) for c in v[:3])
        return (t, t)
    if not isinstance(v, dict):
        return (tuple(default), tuple(default))
    t = v.get("m_nType", "PVEC_TYPE_LITERAL")
    if "RANDOM" in t:
        lo = tuple(float(c) for c in v.get("m_vRandomMin", default))
        hi = tuple(float(c) for c in v.get("m_vRandomMax", default))
        return (lo, hi)
    lit = tuple(float(c) for c in v.get("m_vLiteralValue", default))
    return (lit, lit)


@dataclass
class Trail:
    length_scale: float = 1.0
    alpha_scale: float = 1.0
    refract: bool = False
    additive: bool = False
    max_length: float = DEFAULT_MAX_LENGTH


@dataclass
class Sprite:
    texture: str = ""
    alpha_scale: float = 1.0
    center_y: float = 0.0          # anchor along the card's height, in radii
    self_illum: float = 0.0
    diffuse: float = 1.0
    additive: bool = False
    fit_lifetime: bool = False     # the sheet plays once over the lifetime
    animation_rate: float = 0.1


@dataclass
class Emitter:
    path: str = ""
    rate: float = 0.0
    life: tuple = (DEFAULT_LIFE, DEFAULT_LIFE)
    radius: tuple = (DEFAULT_RADIUS, DEFAULT_RADIUS)
    alpha: tuple = (1.0, 1.0)
    trail: tuple = (DEFAULT_TRAIL, DEFAULT_TRAIL)
    shape: str = "point"           # point | box | sphere | ring (sphere: radii)
    box: tuple = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    sphere: tuple = (0.0, 0.0)     # radius min, max
    offset: tuple = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    velocity: tuple = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))   # local
    speed: tuple = (0.0, 0.0)      # random direction
    velocity_scale: tuple = ((1.0, 1.0, 1.0), (1.0, 1.0, 1.0))
    gravity: tuple = (0.0, 0.0, 0.0)                        # world
    trails: list = field(default_factory=list)
    sprites: int = 0
    sprite: Sprite = None          # the first sprite renderer with a texture
    roll: tuple = (0.0, 0.0)       # degrees
    radius_scale: tuple = (1.0, 1.0)   # over the lifetime (C_OP_InterpolateRadius)
    unsupported: list = field(default_factory=list)

    @property
    def drawable(self):
        return self.rate > 0 and (bool(self.trails) or self.sprite is not None)

    @property
    def count(self):
        """Particles alive at a time: rate x mean lifetime."""
        return int(min(MAX_DROPS, round(self.rate * 0.5 * (self.life[0] + self.life[1]))))

    @property
    def visible_trail(self):
        """The trail renderer that makes the streak visible. The streaks are
        light added to the picture, so it is the additive one; the others
        only bend what lies behind. Without an additive one the strongest."""
        lit = [t for t in self.trails if t.additive]
        return max(lit or self.trails, key=lambda t: t.alpha_scale, default=None)

    @property
    def alpha_scale(self):
        """Strength of a drop: the strongest renderer (the additive one has
        values near 0, scaled by the game's particle lighting)."""
        return max((t.alpha_scale for t in self.trails), default=0.0)

    @property
    def length_scale(self):
        t = self.visible_trail
        return t.length_scale if t else 1.0

    @property
    def max_length(self):
        t = self.visible_trail
        return t.max_length if t else DEFAULT_MAX_LENGTH

    @property
    def slots(self):
        """Respawn slots: every drop of the pool is drawn in one lifetime
        cycle out of ``slots``, so a drop that dies comes back elsewhere
        (as in the game) and the pattern repeats only every
        ``slots x lifetime``, at least CYCLE_PERIOD where the pool allows."""
        life = 0.5 * (self.life[0] + self.life[1])
        n = max(1, int(math.ceil(CYCLE_PERIOD / max(life, 1e-3) - 1e-9)))
        return min(n, MAX_SLOTS, max(1, MAX_POOL // max(self.count, 1)))


def parse(data, path=""):
    """Emitter spec from the DATA block of a ``.vpcf_c``."""
    e = Emitter(path=path)
    for op in data.get("m_Emitters") or []:
        cls = op.get("_class")
        if cls == "C_OP_ContinuousEmitter":
            lo, hi = _float_range(op.get("m_flEmitRate"), 100.0)
            e.rate = 0.5 * (lo + hi)
        elif cls == "C_OP_NoiseEmitter":
            # rate from noise between min and max, below zero emits nothing:
            # the mean of max(0, x) for x uniform in [lo, hi]
            lo = _float_range(op.get("m_flOutputMin"), 0.0)[0]
            hi = _float_range(op.get("m_flOutputMax"), 100.0)[0]
            if hi <= 0:
                e.rate = 0.0
            elif lo >= 0:
                e.rate = 0.5 * (lo + hi)
            else:
                e.rate = hi * hi / (2.0 * (hi - lo))
        else:
            e.unsupported.append(cls)
    for op in data.get("m_Initializers") or []:
        cls = op.get("_class")
        if cls == "C_INIT_InitFloat":
            fld = int(op.get("m_nOutputField", FIELD_RADIUS))
            target = {FIELD_LIFE: "life", FIELD_RADIUS: "radius", FIELD_ALPHA: "alpha", FIELD_TRAIL: "trail",
                      FIELD_ROLL: "roll"}.get(fld)
            if target:
                setattr(e, target, _float_range(op.get("m_InputValue"), getattr(e, target)[0]))
        elif cls == "C_INIT_CreateWithinBox":
            lo = _vec_range(op.get("m_vecMin"))[0]
            hi = _vec_range(op.get("m_vecMax"))[0]
            e.shape = "box"
            e.box = (tuple(min(a, b) for a, b in zip(lo, hi)), tuple(max(a, b) for a, b in zip(lo, hi)))
        elif cls == "C_INIT_CreateWithinSphereTransform" or cls == "C_INIT_CreateWithinSphere":
            rmin = _float_range(op.get("m_fRadiusMin"), 0.0)[0]
            rmax = _float_range(op.get("m_fRadiusMax"), 0.0)[0]
            e.shape = "sphere"
            e.sphere = (rmin, rmax)
            smin = _float_range(op.get("m_fSpeedMin"), 0.0)[0]
            smax = _float_range(op.get("m_fSpeedMax"), 0.0)[0]
            if smax > 0:
                e.speed = (smin, smax)
        elif cls == "C_INIT_RingWave":
            r = _float_range(op.get("m_flInitialRadius"), 0.0)[0]
            t = _float_range(op.get("m_flThickness"), 0.0)[0]
            e.shape = "ring"
            e.sphere = (max(r - 0.5 * t, 0.0), r + 0.5 * t)
        elif cls == "C_INIT_PositionOffset":
            e.offset = (_vec_range(op.get("m_OffsetMin"))[0], _vec_range(op.get("m_OffsetMax"))[0])
        elif cls == "C_INIT_VelocityRandom":
            e.velocity = (_vec_range(op.get("m_LocalCoordinateSystemSpeedMin"))[0],
                          _vec_range(op.get("m_LocalCoordinateSystemSpeedMax"))[0])
            smin = _float_range(op.get("m_fSpeedMin"), 0.0)[0]
            smax = _float_range(op.get("m_fSpeedMax"), 0.0)[0]
            if smax > 0:
                e.speed = (smin, smax)
        elif cls == "C_INIT_ScaleVelocity":
            e.velocity_scale = _vec_range(op.get("m_vecScale"), (1.0, 1.0, 1.0))
        elif cls in ("C_INIT_RandomSequence", "C_INIT_RandomYawFlip", "C_INIT_RandomColor"):
            pass        # no effect on a streak
        else:
            e.unsupported.append(cls)
    for op in data.get("m_Operators") or []:
        cls = op.get("_class")
        if cls == "C_OP_BasicMovement":
            e.gravity = _vec_range(op.get("m_Gravity"))[0]
        elif cls == "C_OP_InterpolateRadius":
            e.radius_scale = (_float_range(op.get("m_flStartScale"), 1.0)[0],
                              _float_range(op.get("m_flEndScale"), 1.0)[0])
        elif cls == "C_OP_Decay":
            pass
        else:
            e.unsupported.append(cls)
    for op in data.get("m_Renderers") or []:
        cls = op.get("_class")
        if cls == "C_OP_RenderTrails":
            e.trails.append(Trail(
                length_scale=_float_range(op.get("m_flLengthScale"), 1.0)[0],
                alpha_scale=_float_range(op.get("m_flAlphaScale"), 1.0)[0],
                refract=bool(op.get("m_bRefract")),
                additive=op.get("m_nOutputBlendMode") == "PARTICLE_OUTPUT_BLEND_MODE_ADD",
                max_length=float(op.get("m_flMaxLength", DEFAULT_MAX_LENGTH)),
            ))
        elif cls == "C_OP_RenderSprites":
            e.sprites += 1
            textures = [t.get("m_hTexture") for t in op.get("m_vecTexturesInput") or [] if t.get("m_hTexture")]
            if e.sprite is None and textures:
                e.sprite = Sprite(
                    texture=str(textures[0]).replace("\\", "/"),
                    alpha_scale=_float_range(op.get("m_flAlphaScale"), 1.0)[0],
                    center_y=_float_range(op.get("m_flCenterYOffset"), 0.0)[0],
                    self_illum=_float_range(op.get("m_flSelfIllumAmount"), 0.0)[0],
                    diffuse=_float_range(op.get("m_flDiffuseAmount"), 1.0)[0],
                    additive=op.get("m_nOutputBlendMode") == "PARTICLE_OUTPUT_BLEND_MODE_ADD",
                    fit_lifetime=op.get("m_nAnimationType") == "ANIMATION_TYPE_FIT_LIFETIME",
                    animation_rate=float(op.get("m_flAnimationRate", 0.1)))
        else:
            e.unsupported.append(cls)
    return e


def sample(e, seed=0, count=None):
    """Spawn values of the drops alive at a time, in the emitter's local
    space (game units). Returns a dict of numpy arrays: ``p0`` (n, 3),
    ``v0`` (n, 3), ``life`` (n,), ``phase`` (n,) in 0..1, ``radius``,
    ``alpha``, ``trail``, ``roll`` (n, degrees). Gravity is world space, not included."""
    n = e.count if count is None else count
    rng = np.random.default_rng(seed)

    def uni(rng_pair, size):
        lo, hi = rng_pair
        return rng.uniform(lo, hi, size) if hi > lo else np.full(size, float(lo))

    def uni3(pair):
        lo, hi = (np.asarray(p, np.float64) for p in pair)
        return lo + (hi - lo) * rng.random((n, 3))

    if e.shape == "box":
        p0 = uni3(e.box)
    elif e.shape == "sphere":
        d = rng.normal(size=(n, 3))
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        r0, r1 = e.sphere
        r = (r0 ** 3 + (r1 ** 3 - r0 ** 3) * rng.random(n)) ** (1 / 3)   # uniform in volume
        p0 = d * r[:, None]
    elif e.shape == "ring":
        a = rng.uniform(0.0, 2.0 * np.pi, n)
        r = uni(e.sphere, n)
        p0 = np.stack([np.cos(a) * r, np.sin(a) * r, np.zeros(n)], axis=1)
    else:
        p0 = np.zeros((n, 3))
    p0 = p0 + uni3(e.offset)
    v0 = uni3(e.velocity)
    if e.speed[1] > 0:
        d = rng.normal(size=(n, 3))
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        v0 = v0 + d * uni(e.speed, n)[:, None]
    v0 = v0 * uni3(e.velocity_scale)
    return {
        "p0": p0,
        "v0": v0,
        "life": np.maximum(uni(e.life, n), 1e-3),
        "phase": rng.random(n),
        "radius": uni(e.radius, n),
        "alpha": uni(e.alpha, n),
        "trail": uni(e.trail, n),
        "roll": uni(e.roll, n),
    }


def position(s, gravity, t):
    """Positions at time ``t`` (seconds), for tests and previews: the same
    formula the Blender node group evaluates."""
    life = s["life"]
    age = np.mod(t + s["phase"] * life, life)
    g = np.asarray(gravity, np.float64)
    return s["p0"] + s["v0"] * age[:, None] + 0.5 * g * (age ** 2)[:, None]
