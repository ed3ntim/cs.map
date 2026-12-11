# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Cables and power lines (``path_particle_rope*`` entities).

The game has no mesh for them: particles are laid out along a Bezier path,
pinned at its nodes, and a soft spring with gravity lets them hang (VRF
CableSceneNode, C_OP_RopeSpringConstraint). ``slack`` scales the rest length
of the springs. Everything here is in game units.
"""

import re

import numpy as np

CLASSES = {"path_particle_rope", "path_particle_rope_clientside"}
DEFAULT_EFFECT = "particles/entity/path_particle_cable_default.vpcf"

GRAVITY = -255.0         # of the cable effects
STEP = 0.01              # s, their time step
STEPS = 1500             # they simulate 15 s ahead and then freeze
DAMPING = 0.98           # per step, so it has settled by then
PASSES = 3               # constraint passes per step
STIFFNESS = 15.0         # m_flAdjustmentScale
TOLERANCE = 0.01         # the springs only act beyond +-1 %
MAX_PARTICLES = 1000
SIDES = 6
SMOOTH = 3               # rings per particle gap

_NUMBER = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


def is_cable(ent):
    return ent.get("classname") in CLASSES


def _numbers(text):
    return [float(x) for x in _NUMBER.findall(str(text or ""))]


def nodes(ent):
    """(n, 9) path nodes: position, in and out tangent (entity space)."""
    v = _numbers(ent.get("pathNodes", ent.get("pathnodes")))
    n = len(v) // 9
    return np.array(v[:9 * n], np.float64).reshape(n, 9)


def _per_node(ent, key, n, default):
    v = _numbers(ent.get(key, ent.get(key.lower())))[:n]
    return np.array(v + [default] * (n - len(v)), np.float64)


def layout(ent, matrix):
    """Particles of a cable before it hangs: positions (world), radii and
    which of them are pinned. None for a path that draws nothing."""
    path = nodes(ent)
    n = len(path)
    base = float(ent.get("radius", 4.0))
    spacing = float(ent.get("particle_spacing", 32.0))
    if n < 2 or base <= 0.0 or spacing <= 0.0:
        return None
    radii = base * _per_node(ent, "pathNodeRadiusScales", n, 1.0)
    flags = re.findall(r"true|false|\d+", str(ent.get("pathNodePinsEnabled", "")).lower())[:n]
    pins = [f not in ("false", "0") for f in flags] + [True] * (n - len(flags))
    pos, rad, pinned = [], [], []
    for a in range(n - 1):
        p0, p3 = path[a, :3], path[a + 1, :3]
        p1, p2 = p0 + path[a, 6:9], p3 + path[a + 1, 3:6]

        def curve(t):
            t = t[:, None]
            return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t * t * p2 + t ** 3 * p3

        fine = curve(np.linspace(0.0, 1.0, 33))
        length = np.linalg.norm(np.diff(fine, axis=0), axis=1).sum()
        steps = min(max(4, int(np.ceil(length / spacing))) - 1, MAX_PARTICLES)
        t = np.arange(steps) / steps
        pos.append(curve(t))
        rad.append(radii[a] + (radii[a + 1] - radii[a]) * t)
        pinned += [pins[a]] + [False] * (steps - 1)
    pos = np.concatenate(pos + [path[-1:, :3]])
    rad = np.append(np.concatenate(rad), radii[-1])
    pinned = np.array(pinned + [pins[-1]])
    if len(pos) > MAX_PARTICLES:
        pos, rad, pinned = pos[:MAX_PARTICLES], rad[:MAX_PARTICLES], pinned[:MAX_PARTICLES]
        pinned[-1] = True
    m = np.asarray(matrix, np.float64)
    return pos @ m[:3, :3].T + m[:3, 3], rad, pinned


def settle(ropes, slacks):
    """Hanging positions of many ropes [(positions, radii, pinned)], all at
    once (one after the other takes minutes on a map full of them)."""
    count = len(ropes)
    if not count:
        return []
    sizes = np.array([len(r[0]) for r in ropes])
    width = sizes.max()
    x = np.zeros((count, width, 3))
    free = np.zeros((count, width, 1))
    link = np.zeros((count, width - 1, 1))
    rest = np.zeros((count, 1))
    for i, (pos, _rad, pinned) in enumerate(ropes):
        k = len(pos)
        x[i, :k] = pos
        x[i, k:] = pos[-1]
        free[i, :k, 0] = ~pinned
        link[i, :k - 1] = 1.0
        # the game spreads the path length over the particles, not the gaps
        rest[i] = np.linalg.norm(np.diff(pos, axis=0), axis=1).sum() / k * slacks[i]
    # share of a correction that each end of a link takes
    both = free[:, :-1] + free[:, 1:]
    left = np.divide(free[:, :-1], both, out=np.zeros_like(both), where=both > 0)
    right = np.divide(free[:, 1:], both, out=np.zeros_like(both), where=both > 0)
    scale = STEP * STIFFNESS * link
    fall = np.array([0.0, 0.0, GRAVITY * STEP * STEP]) * free
    prev = x.copy()
    for _ in range(STEPS):
        x, prev = x + (x - prev) * free * DAMPING + fall, x
        for _ in range(PASSES):
            delta = x[:, 1:] - x[:, :-1]
            d = np.sqrt(np.einsum("ijk,ijk->ij", delta, delta))
            target = np.clip(d, rest * (1.0 - TOLERANCE), rest * (1.0 + TOLERANCE))
            move = delta * (((target - d) / np.maximum(d, 1e-6))[..., None] * scale)
            x[:, :-1] -= move * left
            x[:, 1:] += move * right
    return [x[i, :k] for i, k in enumerate(sizes)]


def _smooth(values, steps):
    """Catmull-Rom through ``values`` with ``steps`` points per gap."""
    v = np.concatenate([2 * values[:1] - values[1:2], values, 2 * values[-1:] - values[-2:-1]])
    t = (np.arange(steps) / steps)[None, :, None]
    a, b, c, d = v[:-3, None], v[1:-2, None], v[2:-1, None], v[3:, None]
    out = 0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3)
    return np.concatenate([out.reshape(-1, values.shape[1]), values[-1:]])


def tube(positions, radii):
    """Closed tube around a rope: positions, normals, UVs, triangles."""
    path = _smooth(np.column_stack([positions, radii]), SMOOTH)
    p, r = path[:, :3], np.maximum(path[:, 3], 0.0)
    t = np.gradient(p, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    # one fixed reference off the rope's direction keeps the tube untwisted
    ref = np.eye(3)[np.argmin(np.abs(t).max(axis=0))]
    u = np.cross(t, ref)
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
    w = np.cross(t, u)
    a = np.arange(SIDES) * 2 * np.pi / SIDES
    nrm = np.cos(a)[None, :, None] * u[:, None] + np.sin(a)[None, :, None] * w[:, None]
    pos = p[:, None] + nrm * r[:, None, None]
    n = len(p)
    along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]) / 32.0
    uv = np.stack(np.broadcast_arrays(np.arange(SIDES)[None] / SIDES, along[:, None]), axis=-1)
    i = (np.arange(n - 1)[:, None] * SIDES + np.arange(SIDES)[None]).ravel()
    j = (np.arange(n - 1)[:, None] * SIDES + (np.arange(SIDES)[None] + 1) % SIDES).ravel()
    tris = np.concatenate([np.stack([i, j, j + SIDES], 1), np.stack([i, j + SIDES, i + SIDES], 1)])
    fan = np.arange(1, SIDES - 1)
    end = (n - 1) * SIDES
    caps = [np.stack([np.zeros_like(fan), fan + 1, fan], 1), np.stack([fan * 0 + end, end + fan, end + fan + 1], 1)]
    return (pos.reshape(-1, 3).astype(np.float32), nrm.reshape(-1, 3).astype(np.float32),
            uv.reshape(-1, 2).astype(np.float32), np.concatenate([tris, *caps]).astype(np.int32))


def material(game, map_name, effect):
    """Material of the effect's cable renderer, None if it draws no cable."""
    data = game.resource(effect or DEFAULT_EFFECT, map_name).kv("DATA")
    for op in data.get("m_Renderers") or []:
        if op.get("_class") == "C_OP_RenderCables":
            return op.get("m_hMaterial") or None
    return None
