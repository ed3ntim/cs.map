# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Compiled world (``world.vwrld_c`` + ``worldnodes/*.vwnod_c``) to placements.

A :class:`Placement` is one model (or a subset of its draw calls) with a
4x4 transform in Source units. Three kinds come out of a world node:

* ``object``: a scene object (world geometry chunk or static prop);
* ``merged``: draw calls of an aggregate already in world space;
* ``fragment``: one draw call of an aggregate with its own transform.

Entities with a model become ``entity`` placements (see
:func:`entity_placements`).
"""

import numpy as np

IDENTITY = np.identity(4, dtype=np.float64)


class Placement:
    __slots__ = ("kind", "model", "matrix", "tint", "draw_calls", "tints", "skin", "layer", "props",
                 "overrides", "animation", "loop")

    def __init__(self, kind, model, matrix, tint=(1.0, 1.0, 1.0, 1.0), draw_calls=None,
                 tints=None, skin="", layer="", props=None):
        self.kind = kind
        self.model = model            # resource path without "_c"
        self.matrix = matrix          # (4, 4) float64, Source units
        self.tint = tint              # RGBA 0..1 for the whole placement
        self.draw_calls = draw_calls  # None = all, else list of draw call indices
        self.tints = tints            # per draw call RGBA (merged aggregates)
        self.skin = skin
        self.layer = layer
        self.props = props or {}     # extra custom properties for the object
        self.overrides = []          # [(mesh index, draw call index, vmat)] from m_materialOverrides
        self.animation = ""          # sequence a prop plays from the start
        self.loop = False            # the entity loops it even if the sequence does not

    def __repr__(self):
        return f"Placement({self.kind}, {self.model!r}, dc={self.draw_calls})"


def matrix34(rows):
    """Source 3x4 row-major transform to a 4x4 numpy matrix."""
    m = np.identity(4, dtype=np.float64)
    m[:3, :4] = np.asarray(rows, dtype=np.float64).reshape(3, 4)
    return m


def node_paths(world):
    """World node resource paths (without ``_c``) of a parsed ``vwrld``."""
    return [wn["m_worldNodePrefix"].replace("\\", "/") + ".vwnod" for wn in world.get("m_worldNodes", [])]


def _lod0(mesh):
    mask = mesh.get("m_nLODGroupMask", 0)
    return mask == 0 or bool(mask & 1)


def _tint255(c):
    c = list(c) + [255] * (4 - len(c))
    return tuple(float(x) / 255.0 for x in c[:4])


def _tint1(c):
    """Tint of a scene object; alpha 0 means not set."""
    c = list(c) if c else [1.0, 1.0, 1.0]
    c += [1.0] * (4 - len(c))
    if c[3] == 0.0:
        return (1.0, 1.0, 1.0, 1.0)
    return tuple(float(x) for x in c[:4])


OVERLAY_ORDER = "cs_map_overlay_order"     # placement prop: [render order, node, scene object]
OBJECT_TYPE_OVERLAY = 0x20


def is_overlay_object(flags):
    """Scene object flags (name list or number) mark a decal."""
    if isinstance(flags, str):
        return "OBJECT_TYPE_OVERLAY" in flags
    try:
        return bool(int(flags) & OBJECT_TYPE_OVERLAY)
    except (TypeError, ValueError):
        return False


def placements(node, node_index=0):
    """All placements of a parsed world node. Decals carry the order the
    game draws them in (prop :data:`OVERLAY_ORDER`): their render order,
    then the place of the scene object in the world."""
    layers = node.get("m_layerNames") or []
    so_layers = node.get("m_sceneObjectLayerIndices") or []
    overrides = {}
    for mo in node.get("m_materialOverrides") or []:
        overrides.setdefault(mo.get("m_nSceneObjectIndex", -1), []).append(
            (mo.get("m_nSubSceneObject", 0), mo.get("m_nDrawCallIndex", 0), mo.get("m_pMaterial", "")))
    out = []
    for i, so in enumerate(node.get("m_sceneObjects", [])):
        model = so.get("m_renderableModel") or ""
        if not model:
            continue
        li = so_layers[i] if i < len(so_layers) else 0
        p = Placement("object", model, matrix34(so["m_vTransform"]), _tint1(so.get("m_vTintColor")),
                      skin=so.get("m_skin", ""), layer=layers[li] if 0 <= li < len(layers) else "")
        p.overrides = overrides.get(i, [])
        if is_overlay_object(so.get("m_nObjectTypeFlags", 0)):
            p.props[OVERLAY_ORDER] = [int(so.get("m_nOverlayRenderOrder", 0) or 0), node_index, i]
        out.append(p)
    for agg in node.get("m_aggregateSceneObjects", []):
        model = agg.get("m_renderableModel") or ""
        if not model:
            continue
        li = agg.get("m_nLayer", 0)
        layer = layers[li] if 0 <= li < len(layers) else ""
        frags = agg.get("m_fragmentTransforms") or []
        fi = 0
        merged, tints = [], []
        for m in agg.get("m_aggregateMeshes", []):
            has_t = m.get("m_bHasTransform")
            tf = None
            if has_t:
                tf = frags[fi] if fi < len(frags) else None
                fi += 1
            if not _lod0(m):
                continue
            tint = _tint255(m.get("m_vTintColor", (255, 255, 255)))
            dc = m["m_nDrawCallIndex"]
            if has_t and tf is not None:
                out.append(Placement("fragment", model, matrix34(tf), tint, [dc], layer=layer))
            else:
                merged.append(dc)
                tints.append(tint)
        if merged:
            out.append(Placement("merged", model, IDENTITY.copy(), draw_calls=merged, tints=tints, layer=layer))
    return out


def world_placements(game, map_name):
    """Read the world of ``map_name`` from ``game`` and return its placements."""
    world = game.resource(f"maps/{map_name}/world.vwrld", map_name).kv("DATA")
    out = []
    for k, path in enumerate(node_paths(world)):
        out.extend(placements(game.resource(path, map_name).kv("DATA"), k))
    return world, out


_LOOP_MODE = {"idleanim": "idleanimationloopmode", "startinganim": "startinganimationloopmode"}


def idle_animation(ent):
    """(sequence, loop) a prop plays by itself (key case differs between
    maps); loop = the entity asks for ANIM_LOOP_MODE_LOOPING."""
    keys = {k.lower(): v for k, v in ent.items()}
    for k in ("idleanim", "startinganim", "defaultanim"):
        if keys.get(k):
            return str(keys[k]), str(keys.get(_LOOP_MODE.get(k, "")) or "") == "ANIM_LOOP_MODE_LOOPING"
    return "", False


def entity_placements(ents):
    """Placements of the visible entities with a model."""
    from . import entities as E
    out = []
    for ent in ents:
        path = E.model_path(ent)
        cls = ent.get("classname", "")
        if not path or E.is_logic(cls) or E.is_hidden(ent):
            continue
        if path.endswith("_c"):
            path = path[:-2]
        skin = ent.get("skin", "")
        props = {"cs_map_class": cls}
        if ent.get("targetname"):
            props["cs_map_targetname"] = str(ent["targetname"])
        parent = str(ent.get("parentname") or "").split(",")[0]
        if parent and ent.get("parentAttachmentName"):
            props["cs_map_parent"] = parent
            props["cs_map_attachment"] = str(ent["parentAttachmentName"])
        out.append(Placement("entity", path, E.transform(ent), E.render_color(ent),
                             skin="" if skin in ("default", "0", 0) else str(skin), props=props))
        if cls.startswith("prop_dynamic"):
            out[-1].animation, out[-1].loop = idle_animation(ent)
    return out
