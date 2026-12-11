# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 AND MIT
# Copyright (c) 2026 ed3n
# Hull and mesh layouts follow ValveResourceFormat (PhysAggregateData,
# MIT), see THIRD_PARTY.md.
"""Collision shapes of a ``PHYS`` block (e.g. ``world_physics.vmdl_c``).

Hulls (convex, half-edge structure) and triangle meshes are turned into
plain vertex / triangle arrays, grouped by collision attribute (Default,
playerclip, grenadeclip, sky, ...).
"""

import numpy as np


class PhysicsError(ValueError):
    pass


def attribute_names(phys):
    """Readable name per collision attribute index."""
    out = []
    for a in phys.get("m_collisionAttributes", []):
        tags = [t for t in a.get("m_InteractAsStrings", []) if t]
        group = a.get("m_CollisionGroupString", "") or "default"
        out.append("+".join(tags) if tags else group.lower())
    return out


_EMPTY = (np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32))


def hull_triangles(hull):
    """Convex hull to (vertices (n, 3) float32, triangles (t, 3) int32).

    Some maps (cs_italy, ar_pool_day) ship hulls without vertex data;
    those come back empty.
    """
    pos = np.frombuffer(hull.get("m_VertexPositions") or b"", np.float32)
    if not len(pos):
        return _EMPTY
    pos = pos.reshape(-1, 3)
    edges = hull["m_Edges"]
    faces = hull["m_Faces"]
    ne = len(edges) // 4
    tris = []
    for f in range(len(faces)):
        start = faces[f]
        poly = []
        e = start
        for _ in range(ne):
            poly.append(edges[e * 4 + 2])  # origin vertex
            e = edges[e * 4]               # next half edge
            if e == start:
                break
        else:
            raise PhysicsError("open hull face")
        for i in range(1, len(poly) - 1):
            tris.append((poly[0], poly[i], poly[i + 1]))
    return pos, np.array(tris, np.int32).reshape(-1, 3)


def mesh_triangles(mesh):
    """Triangle mesh shape to (vertices, triangles)."""
    pos = np.frombuffer(mesh.get("m_Vertices") or b"", np.float32).reshape(-1, 3)
    tris = np.frombuffer(mesh.get("m_Triangles") or b"", np.int32).reshape(-1, 3)
    if len(tris) and int(tris.max()) >= len(pos):
        raise PhysicsError("triangle index out of range")
    return pos, tris


def capsule_triangles(a, b, radius, segments=8, rings=3):
    """Low poly capsule between centers ``a`` and ``b`` (a sphere if a == b)."""
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    axis = b - a
    length = np.linalg.norm(axis)
    z = axis / length if length > 1e-6 else np.array([0.0, 0.0, 1.0])
    x = np.cross(z, [1.0, 0.0, 0.0] if abs(z[0]) < 0.9 else [0.0, 1.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    lon = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    verts = [b + z * radius]                       # top pole
    ring_starts = []
    lats = [(np.pi / 2 * (rings - i) / rings, b) for i in range(1, rings + 1)]
    lats += [(-np.pi / 2 * i / rings, a) for i in range(0, rings)]
    for lat, center in lats:
        ring_starts.append(len(verts))
        for t in lon:
            d = (np.cos(t) * x + np.sin(t) * y) * np.cos(lat) + z * np.sin(lat)
            verts.append(center + d * radius)
    verts.append(a - z * radius)                   # bottom pole
    bottom = len(verts) - 1
    tris = []
    for j in range(segments):
        k = (j + 1) % segments
        tris.append((0, ring_starts[0] + j, ring_starts[0] + k))
        tris.append((bottom, ring_starts[-1] + k, ring_starts[-1] + j))
    for r0, r1 in zip(ring_starts, ring_starts[1:]):
        for j in range(segments):
            k = (j + 1) % segments
            tris.append((r0 + j, r1 + j, r1 + k))
            tris.append((r0 + j, r1 + k, r0 + k))
    return np.array(verts, np.float32), np.array(tris, np.int32)


def _capsule(item):
    a, b = item["m_vCenter"]
    return capsule_triangles(a, b, item["m_flRadius"])


def _sphere(item):
    c = item["m_vCenter"]
    return capsule_triangles(c, c, item["m_flRadius"])


def collision_groups(phys):
    """{attribute name: (vertices, triangles)} over all parts of a PHYS block."""
    names = attribute_names(phys)
    groups = {}
    for part in phys.get("m_parts", []):
        shape = part.get("m_rnShape", {})
        for kind, key, fn in (("m_hulls", "m_Hull", hull_triangles), ("m_meshes", "m_Mesh", mesh_triangles),
                              ("m_capsules", "m_Capsule", _capsule), ("m_spheres", "m_Sphere", _sphere)):
            for item in shape.get(kind, []):
                ai = item.get("m_nCollisionAttributeIndex", 0)
                name = names[ai] if 0 <= ai < len(names) else f"attr{ai}"
                v, t = fn(item[key])
                if len(t):
                    groups.setdefault(name, []).append((v, t))
    out = {}
    for name, items in groups.items():
        verts, tris, off = [], [], 0
        for v, t in items:
            verts.append(v)
            tris.append(t + off)
            off += len(v)
        out[name] = (np.concatenate(verts).astype(np.float32), np.concatenate(tris).astype(np.int32))
    return out

