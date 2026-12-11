# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Entity lumps (``*.vents_c``): key values per entity and transforms.

CS2 stores entity key values as KV3 (``keyValues3Data.values``). Vectors
come either as lists or as space separated strings, depending on the
map's compile date; :func:`vec` accepts both.
"""

import math

import numpy as np

# Brush / model entities that never render (logic volumes, gameplay
# triggers). env_cs_place is read separately for the callout regions.
LOGIC_CLASSES = {
    "env_cs_place", "func_buyzone", "func_bomb_target", "func_hostage_rescue",
    "func_nav_blocker", "func_nav_markup", "cs_minimap_volume", "post_processing_volume",
    "func_clip_vphysics", "point_template", "func_occluder", "func_precipitation",
}


def is_logic(classname):
    return classname.startswith("trigger_") or classname in LOGIC_CLASSES


def is_hidden(ent):
    """Not drawn when the round starts: switched off until the map's logic
    turns it on (2v2 barriers, retake walls, debris), or never drawn."""
    return (str(ent.get("StartDisabled", False)).lower() in ("1", "true")
            or str(ent.get("rendermode", "")) in ("kRenderNone", "10"))


def lumps(game, map_name, world):
    """Paths of all entity lumps (top level and children), depth first."""
    out = []
    todo = list(reversed(world.get("m_entityLumps", [])))
    while todo:
        path = todo.pop()
        data = game.resource(path, map_name).kv("DATA")
        out.append((path, data))
        todo.extend(reversed(data.get("m_childLumps", []) or []))
    return out


def entities(game, map_name, world):
    """Key value dicts of all entities of a map, children of a parent
    attachment moved onto it (:func:`attach_to_parents`)."""
    out = []
    for _path, lump in lumps(game, map_name, world):
        for e in lump.get("m_entityKeyValues", []):
            kv = e.get("keyValues3Data")
            if kv is not None:
                out.append(kv.get("values", {}))
    cache = {}

    def attachment(model, name):
        if model not in cache:
            from . import model as M
            try:
                cache[model] = M.attachments(game.resource(model, map_name))
            except Exception:       # missing or unreadable parent model
                cache[model] = {}
        return cache[model].get(name)

    attach_to_parents(out, attachment)
    return out


def attach_to_parents(ents, attachment):
    """Entities parented to an attachment (parentname +
    parentAttachmentName) sit where the game puts them: on the parent's
    attachment (bind pose), with origin / angles as offset from it when
    useLocalOffset is set, else exactly on it. ``attachment(model, name)``
    gives the attachment in the parent's model space (4x4) or None; then
    the entity keeps its stored transform. Children of a moved entity
    without an attachment keep their stored offset to it. Rewrites origin
    and angles in place; the stored ones stay in ``cs_map_origin`` /
    ``cs_map_angles``."""
    by_name = {}
    for e in ents:
        if e.get("targetname"):
            by_name.setdefault(str(e["targetname"]), e)
    done, moved = {}, set()

    def world(e, depth=0):
        key = id(e)
        if key in done:
            return done[key]
        m = transform(e)
        parent = by_name.get(str(e.get("parentname") or "").split(",")[0])
        if parent is not None and parent is not e and depth < 16:
            att = str(e.get("parentAttachmentName") or "")
            path = model_path(parent)
            a = attachment(path[:-2] if path.endswith("_c") else path, att) if att and path else None
            pw = world(parent, depth + 1)
            if a is not None:
                p = pw.copy()
                p[:3, :3] /= np.linalg.norm(p[:3, :3], axis=0)[None, :]     # attachments ignore parent scale
                base = p @ a
                if _flag(e.get("useLocalOffset")):
                    m = base @ m
                else:
                    scales = np.asarray(vec(e.get("scales"), default=1.0))
                    m = base.copy()
                    m[:3, :3] = m[:3, :3] * scales[None, :]
                moved.add(key)
            elif id(parent) in moved:
                # the parent moved: keep the stored offset to it
                m = pw @ np.linalg.inv(transform(parent)) @ m
                moved.add(key)
        done[key] = m
        return m

    for e in ents:
        if e.get("parentname"):
            world(e)
    for e in ents:
        if id(e) not in moved:
            continue
        m = done[id(e)]
        rot = m[:3, :3] / np.linalg.norm(m[:3, :3], axis=0)[None, :]
        e["cs_map_origin"] = e.get("origin")
        e["cs_map_angles"] = e.get("angles")
        e["origin"] = [float(c) for c in m[:3, 3]]
        e["angles"] = list(matrix_angles(rot))


def _flag(value):
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes")
    return bool(value)


def matrix_angles(rot):
    """Source QAngle (pitch, yaw, roll) in degrees of a 3x3 rotation, the
    inverse of :func:`angle_matrix`."""
    sp = -float(rot[2, 0])
    sp = min(max(sp, -1.0), 1.0)
    pitch = math.degrees(math.asin(sp))
    if abs(sp) < 0.999999:
        yaw = math.degrees(math.atan2(rot[1, 0], rot[0, 0]))
        roll = math.degrees(math.atan2(rot[2, 1], rot[2, 2]))
    else:
        yaw = math.degrees(math.atan2(-rot[0, 1], rot[1, 1]))
        roll = 0.0
    return pitch, yaw, roll


def vec(value, n=3, default=0.0):
    """Entity vector from a list or a "x y z" string."""
    if value is None or value == "":
        return [default] * n
    if isinstance(value, str):
        parts = value.split()
    else:
        parts = list(value)
    try:
        nums = [float(x) for x in parts[:n]]
    except (TypeError, ValueError):
        return [default] * n
    return nums + [default] * (n - len(nums))


def angle_matrix(pitch, yaw, roll):
    """Source QAngle (degrees) to a 3x3 rotation: Rz(yaw) Ry(pitch) Rx(roll)."""
    p, y, r = (math.radians(a) for a in (pitch, yaw, roll))
    sp, cp = math.sin(p), math.cos(p)
    sy, cy = math.sin(y), math.cos(y)
    sr, cr = math.sin(r), math.cos(r)
    return np.array([
        [cp * cy, sr * sp * cy - cr * sy, cr * sp * cy + sr * sy],
        [cp * sy, sr * sp * sy + cr * cy, cr * sp * sy - sr * cy],
        [-sp, sr * cp, cr * cp],
    ], dtype=np.float64)


def transform(ent):
    """4x4 matrix from origin, angles and scales of an entity."""
    m = np.identity(4, dtype=np.float64)
    pitch, yaw, roll = vec(ent.get("angles"))
    scales = vec(ent.get("scales"), default=1.0)
    m[:3, :3] = angle_matrix(pitch, yaw, roll) * np.asarray(scales)[None, :]
    m[:3, 3] = vec(ent.get("origin"))
    return m


def render_color(ent):
    """RGBA 0..1 from rendercolor and renderamt."""
    rgb = vec(ent.get("rendercolor"), 3, 255.0)
    amt = ent.get("renderamt", 255)
    try:
        amt = float(amt)
    except (TypeError, ValueError):
        amt = 255.0
    return tuple(min(max(c / 255.0, 0.0), 1.0) for c in (*rgb, amt))


def model_path(ent):
    return (ent.get("model") or "").replace("\\", "/")
