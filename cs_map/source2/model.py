# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 AND MIT
# Copyright (c) 2026 ed3n
# Buffer layouts and the normal unpacking follow ValveResourceFormat
# (VBIB.cs, MIT), see THIRD_PARTY.md.
"""Model (``vmdl_c``) meshes to numpy arrays.

Two schemas exist side by side in CS2:

* current: ``CTRL.embedded_meshes[]`` with ``m_nDataBlock`` and the buffer
  descriptions inline (``m_vertexBuffers`` / ``m_indexBuffers``, data in
  MVTX / MIDX blocks);
* older: ``data_block`` + ``vbib_block``, the buffers described by a
  binary VBIB block (``MBUF`` / ``VBIB``).

Both end up as :class:`Mesh` objects with decoded buffers and draw calls.
:func:`draw_call_arrays` turns one draw call into compact per-vertex
arrays (positions, normals, UVs, colors) plus triangle indices.
"""

import math
import struct

import numpy as np

from . import meshopt


class ModelError(ValueError):
    pass


# DXGI formats seen in CS2 vertex layouts
R32G32B32A32_FLOAT = 2
R32G32B32_FLOAT = 6
R16G16B16A16_FLOAT = 10
R32G32_FLOAT = 16
R8G8B8A8_UNORM = 28
R8G8B8A8_UINT = 30
R16G16_FLOAT = 34
R16G16_UNORM = 35
R16G16_SNORM = 37
R32_UINT = 42
R32_FLOAT = 41


class Field:
    __slots__ = ("semantic", "index", "fmt", "offset", "shader")

    def __init__(self, semantic, index, fmt, offset, shader=""):
        self.semantic = semantic.upper()
        self.index = index
        self.fmt = fmt
        self.offset = offset
        self.shader = shader

    def __repr__(self):
        return f"Field({self.semantic}{self.index}, fmt {self.fmt}, +{self.offset}, {self.shader!r})"


class VertexBuffer:
    __slots__ = ("count", "stride", "data", "fields")

    def __init__(self, count, stride, data, fields):
        self.count = count
        self.stride = stride
        self.data = data          # decoded bytes, count * stride
        self.fields = fields

    def field(self, semantic, index=0):
        for f in self.fields:
            if f.semantic == semantic and f.index == index:
                return f
        return None

    def rows(self, used=None):
        """(n, stride) uint8 view of the vertices (all, or the ``used`` rows)."""
        raw = np.frombuffer(self.data, np.uint8, self.count * self.stride).reshape(self.count, self.stride)
        return raw if used is None else raw[used]

    def array(self, f, rows=None):
        """(n, k) array of one field with its stored dtype."""
        return field_array(self.rows() if rows is None else rows, f)


def field_array(rows, f):
    dtype, n = _FORMATS[f.fmt]
    size = np.dtype(dtype).itemsize * n
    return np.ascontiguousarray(rows[:, f.offset:f.offset + size]).view(dtype).reshape(len(rows), n)


class Mesh:
    """One embedded mesh: decoded buffers and its draw calls (MDAT)."""

    def __init__(self, name, index, vbuffers, ibuffers, data):
        self.name = name
        self.index = index
        self.vbuffers = vbuffers
        self.ibuffers = ibuffers
        self.data = data
        self.draw_calls = [dc for so in data.get("m_sceneObjects", []) for dc in so.get("m_drawCalls", [])]


_FORMATS = {
    R32G32B32A32_FLOAT: (np.float32, 4),
    R32G32B32_FLOAT: (np.float32, 3),
    R16G16B16A16_FLOAT: (np.float16, 4),
    R32G32_FLOAT: (np.float32, 2),
    R8G8B8A8_UNORM: (np.uint8, 4),
    R8G8B8A8_UINT: (np.uint8, 4),
    R16G16_FLOAT: (np.float16, 2),
    R16G16_UNORM: (np.uint16, 2),
    R16G16_SNORM: (np.int16, 2),
    R32_UINT: (np.uint32, 1),
    R32_FLOAT: (np.float32, 1),
}


def _floats(rows, f):
    """Field as float32 values (normalized formats mapped to 0..1 / -1..1)."""
    if f.fmt not in _FORMATS:
        raise ModelError(f"unsupported vertex format {f.fmt} for {f.semantic}")
    a = field_array(rows, f)
    if f.fmt == R8G8B8A8_UNORM:
        return a.astype(np.float32) / 255.0
    if f.fmt == R16G16_UNORM:
        return a.astype(np.float32) / 65535.0
    if f.fmt == R16G16_SNORM:
        return np.maximum(a.astype(np.float32) / 32767.0, -1.0)
    return a.astype(np.float32)


# --------------------------------------------------------------- reading

def meshes(res, lod=0):
    """Embedded meshes of a model resource for one LOD (default mesh group).

    Returns a list of :class:`Mesh`.
    """
    if not res.has("CTRL"):
        return []
    ctrl = res.kv("CTRL")
    data = res.kv("DATA") if res.has("DATA") else {}
    lod_masks = data.get("m_refLODGroupMasks") or []
    group_masks = data.get("m_refMeshGroupMasks") or []
    default_groups = data.get("m_nDefaultMeshGroupMask", -1)
    out = []
    for em in ctrl.get("embedded_meshes", []):
        idx = em.get("m_nMeshIndex", em.get("mesh_index", 0))
        if idx < len(lod_masks) and lod_masks[idx] and not lod_masks[idx] & (1 << lod):
            continue
        if idx < len(group_masks) and default_groups not in (-1, None) \
                and not group_masks[idx] & default_groups & 0xFFFFFFFFFFFFFFFF:
            continue
        out.append(read_mesh(res, em))
    return out


def quat_matrix(q):
    """3x3 rotation of a quaternion (x, y, z, w)."""
    x, y, z, w = (float(c) for c in q)
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _pose(pos, rot):
    m = np.identity(4, dtype=np.float64)
    m[:3, :3] = quat_matrix(rot)
    m[:3, 3] = [float(c) for c in pos]
    return m


def bone_matrices(data):
    """Model space bind pose of the skeleton in a model's DATA block:
    {bone name: 4x4}, each bone = parent x (m_bonePosParent,
    m_boneRotParent)."""
    sk = data.get("m_modelSkeleton") or {}
    names = sk.get("m_boneName") or []
    parents = sk.get("m_nParent") or []
    pos = sk.get("m_bonePosParent") or []
    rot = sk.get("m_boneRotParent") or []
    out = []
    for i, _name in enumerate(names):
        local = _pose(pos[i] if i < len(pos) else (0, 0, 0), rot[i] if i < len(rot) else (0, 0, 0, 1))
        p = parents[i] if i < len(parents) else -1
        out.append(out[p] @ local if 0 <= p < i else local)
    return dict(zip(names, out))


def attachment_bones(res):
    """Bone each attachment follows (its strongest bone influence):
    {name: bone name}. Attachments on the model root are left out."""
    out = {}
    for name, a in _attachment_records(res):
        n = int(a.get("m_nInfluences", 1) or 0)
        names = a.get("m_influenceNames") or []
        weights = a.get("m_influenceWeights") or []
        roots = a.get("m_bInfluenceRootTransform") or []
        cand = [(float(weights[i]) if i < len(weights) else 1.0, names[i]) for i in range(min(n, len(names)))
                if names[i] and not (i < len(roots) and roots[i])]
        if cand and max(cand)[0] > 0.0:
            out[name] = max(cand)[1]
    return out


def _attachment_records(res):
    """(name, attachment KV) of the embedded meshes, first one per name."""
    if not res.has("CTRL"):
        return
    seen = set()
    for em in res.kv("CTRL").get("embedded_meshes", []):
        block = em.get("m_nDataBlock", em.get("data_block"))
        if block is None:
            continue
        for entry in res.kv(block).get("m_attachments") or []:
            a = entry.get("value", entry) if isinstance(entry, dict) else {}
            name = a.get("m_name") or entry.get("key", "")
            if name and name not in seen:
                seen.add(name)
                yield name, a


def attachments(res):
    """Attachments of a model in model space, bind pose: {name: 4x4}.

    An attachment is the weighted sum of its influences, each a bone (or
    the model root with m_bInfluenceRootTransform) times the influence
    offset and rotation (VRF Attachment)."""
    if not res.has("CTRL"):
        return {}
    data = res.kv("DATA") if res.has("DATA") else {}
    bones = bone_matrices(data)
    out = {}
    for name, a in _attachment_records(res):
        n = int(a.get("m_nInfluences", 1) or 0)
        names = a.get("m_influenceNames") or []
        offs = a.get("m_vInfluenceOffsets") or []
        rots = a.get("m_vInfluenceRotations") or []
        weights = a.get("m_influenceWeights") or []
        roots = a.get("m_bInfluenceRootTransform") or []
        total, wsum = np.zeros((4, 4)), 0.0
        for i in range(n):
            w = float(weights[i]) if i < len(weights) else 1.0
            if w <= 0.0:
                continue
            root = bool(roots[i]) if i < len(roots) else False
            bone = np.identity(4) if root else bones.get(names[i] if i < len(names) else "")
            if bone is None:
                continue
            total += w * (bone @ _pose(offs[i] if i < len(offs) else (0, 0, 0),
                                       rots[i] if i < len(rots) else (0, 0, 0, 1)))
            wsum += w
        if wsum <= 0.0:
            continue
        m = total / wsum
        if a.get("m_bIgnoreRotation"):
            m[:3, :3] = np.identity(3)
        else:
            # re-orthonormalize blended rotations
            u, _s, vt = np.linalg.svd(m[:3, :3])
            m[:3, :3] = u @ vt
        m[3] = (0.0, 0.0, 0.0, 1.0)
        out[name] = m
    return out


def read_mesh(res, em):
    if "m_nDataBlock" in em:
        name = em.get("m_Name", "")
        mdat = res.kv(em["m_nDataBlock"])
        vbs = [_kv_vertex_buffer(res, vb) for vb in em.get("m_vertexBuffers", [])]
        ibs = [_kv_index_buffer(res, ib) for ib in em.get("m_indexBuffers", [])]
    elif "data_block" in em:
        name = em.get("name", "")
        mdat = res.kv(em["data_block"])
        vbs, ibs = _vbib(res.raw(em["vbib_block"]), res.name)
    else:
        raise ModelError(f"{res.name}: unknown embedded mesh schema {sorted(em)[:4]}")
    return Mesh(name, em.get("m_nMeshIndex", em.get("mesh_index", 0)), vbs, ibs, mdat)


def _buffer_bytes(raw, count, size, meshopt_flag, zstd_flag, index, name):
    if zstd_flag:
        import zstandard
        raw = zstandard.ZstdDecompressor().decompress(bytes(raw), max_output_size=count * size)
    if meshopt_flag:
        try:
            if index:
                return meshopt.decode_index(count, size, raw)
            return meshopt.decode_vertex(count, size, raw)
        except meshopt.MeshoptError as exc:
            raise ModelError(f"{name}: {exc}") from None
    if len(raw) < count * size:
        raise ModelError(f"{name}: buffer too short ({len(raw)} < {count * size})")
    if index:
        return np.frombuffer(raw, np.uint16 if size == 2 else np.uint32, count).astype(np.uint32)
    return bytes(raw[:count * size])


def _kv_vertex_buffer(res, vb):
    fields = [Field(f["m_pSemanticName"], f["m_nSemanticIndex"], f["m_Format"], f["m_nOffset"],
                    f.get("m_szShaderSemantic", "")) for f in vb.get("m_inputLayoutFields", [])]
    count, size = vb["m_nElementCount"], vb["m_nElementSizeInBytes"]
    data = _buffer_bytes(res.raw(vb["m_nBlockIndex"]), count, size, vb.get("m_bMeshoptCompressed"),
                         vb.get("m_bCompressedZSTD"), False, res.name)
    return VertexBuffer(count, size, data, fields)


def _kv_index_buffer(res, ib):
    count, size = ib["m_nElementCount"], ib["m_nElementSizeInBytes"]
    return _buffer_bytes(res.raw(ib["m_nBlockIndex"]), count, size, ib.get("m_bMeshoptCompressed"),
                         ib.get("m_bCompressedZSTD"), True, res.name)


def _vbib(raw, name):
    """Binary VBIB block: vertex and index buffer headers with data."""
    raw = bytes(raw)
    vb_off, vb_n = struct.unpack_from("<II", raw, 0)
    ib_off, ib_n = struct.unpack_from("<II", raw, 8)
    vbs, ibs = [], []
    for i in range(vb_n):
        vbs.append(_vbib_buffer(raw, vb_off + i * 24, False, name))
    for i in range(ib_n):
        ibs.append(_vbib_buffer(raw, 8 + ib_off + i * 24, True, name))
    return vbs, ibs


_ZSTD_FLAG = 0x8000000


def _vbib_buffer(raw, p, index, name):
    count, size_flags = struct.unpack_from("<II", raw, p)
    size = size_flags & 0x3FFFFFF
    zstd = bool(size_flags & _ZSTD_FLAG)
    attr_off, attr_n = struct.unpack_from("<II", raw, p + 8)
    data_off, total = struct.unpack_from("<Ii", raw, p + 16)
    fields = []
    a = p + 8 + attr_off
    for _ in range(attr_n):
        sem = raw[a:a + 32].split(b"\0", 1)[0].decode("ascii", "replace")
        sidx, fmt, off = struct.unpack_from("<iII", raw, a + 32)
        fields.append(Field(sem, sidx, fmt, off))
        a += 56
    start = p + 16 + data_off
    blob = raw[start:start + total]
    if zstd:
        import zstandard
        blob = zstandard.ZstdDecompressor().decompress(blob, max_output_size=count * size)
    data = _buffer_bytes(blob, count, size, len(blob) != count * size, False, index, name)
    return data if index else VertexBuffer(count, size, data, fields)


# ------------------------------------------------------------ attributes

def unpack_normals(packed):
    """CompressedTangentFrame (R32_UINT) to unit normals, shape (n, 3).

    Bits: 1 tangent sign, 11 tangent angle, 10 x, 10 y; octahedral.
    """
    p = packed.astype(np.uint32).ravel()
    x = ((p >> 12) & 0x3FF).astype(np.float32) / 1023.0 * 2.0 - 1.0
    y = ((p >> 22) & 0x3FF).astype(np.float32) / 1023.0 * 2.0 - 1.0
    z = 1.0 - np.abs(x) - np.abs(y)
    t = np.clip(-z, 0.0, 1.0)
    x = x + np.where(x >= 0.0, -t, t)
    y = y + np.where(y >= 0.0, -t, t)
    n = np.stack((x, y, z), axis=1)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    return n


def unpack_normals_u8(a):
    """Older 4 x uint8 compressed normals (+ tangent), shape (n, 3)."""
    x = a[:, 0].astype(np.float32) - 128.0
    y = a[:, 1].astype(np.float32) - 128.0
    zsign = (x < 0).astype(np.float32)
    tsign = (y < 0).astype(np.float32)
    x = np.abs(x) - zsign
    y = np.abs(y) - tsign
    nx = x / 127.0
    ny = y / 127.0
    nz = 1.0 - np.abs(nx) - np.abs(ny)
    n = np.stack((nx, ny, nz), axis=1)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    n[:, 2] *= 1.0 - 2.0 * zsign
    return n


class Part:
    """Compact geometry of one draw call."""
    __slots__ = ("positions", "normals", "uvs", "colors", "triangles", "material", "tint")

    def __init__(self, positions, normals, uvs, colors, triangles, material, tint=None):
        self.positions = positions    # (n, 3) float32
        self.normals = normals        # (n, 3) float32 or None
        self.uvs = uvs                # {name: (n, 2) float32}, V flipped for Blender
        self.colors = colors          # {name: (n, 4) float32 0..1}
        self.triangles = triangles    # (t, 3) int32, local to this part
        self.material = material
        self.tint = tint              # linear RGB + opacity of the draw call, None = white


UV_NAMES = {0: "UVMap", 1: "UV1", 2: "UV2", 3: "Lightmap"}
_UV_FORMATS = (R32G32_FLOAT, R16G16_FLOAT, R16G16_UNORM, R16G16_SNORM)
# vertex paint tint and the blend weights of csgo_environment_blend
COLOR_NAMES = {("COLOR", 0): "Color", ("TEXCOORD", 4): "BlendParams"}


def _normals(f, rows):
    if f.fmt == R32_UINT:
        return unpack_normals(field_array(rows, f))
    if f.fmt == R8G8B8A8_UNORM:
        return unpack_normals_u8(field_array(rows, f))
    if f.fmt in (R32G32B32_FLOAT, R32G32B32A32_FLOAT):
        n = _floats(rows, f)[:, :3]
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    return None


def _read_field(f, rows, uvs, colors):
    """UV sets and RGBA8 color streams into ``uvs`` / ``colors``."""
    if f.semantic == "TEXCOORD" and f.fmt in _UV_FORMATS:
        uv = _floats(rows, f)[:, :2]
        uv[:, 1] = 1.0 - uv[:, 1]
        uvs.setdefault(UV_NAMES.get(f.index, f"UV{f.index}"), uv)
    elif f.fmt == R8G8B8A8_UNORM and f.semantic in ("COLOR", "TEXCOORD"):
        name = COLOR_NAMES.get((f.semantic, f.index), f"{f.semantic.title()}{f.index}")
        colors.setdefault(name, _floats(rows, f))


def draw_call_arrays(mesh, dc):
    """Positions, normals, UVs, colors and triangles of one draw call.

    Only the vertices referenced by the draw call are kept; degenerate
    triangles are dropped.
    """
    ib = mesh.ibuffers[dc["m_indexBuffer"]["m_hBuffer"]]
    start, count = dc["m_nStartIndex"], dc["m_nIndexCount"]
    idx = ib[start:start + count].astype(np.int64) + dc.get("m_nBaseVertex", 0)
    idx = idx[:len(idx) // 3 * 3].reshape(-1, 3)
    keep = (idx[:, 0] != idx[:, 1]) & (idx[:, 1] != idx[:, 2]) & (idx[:, 0] != idx[:, 2])
    idx = idx[keep]
    used, tris = np.unique(idx, return_inverse=True)
    tris = tris.reshape(-1, 3).astype(np.int32)

    # a draw call reads one or more vertex streams (e.g. position separate
    # from UV / normal / blend data), each with an optional byte offset
    streams = []
    for ref in dc["m_vertexBuffers"]:
        vb = mesh.vbuffers[ref["m_hBuffer"]]
        first = ref.get("m_nBindOffsetBytes", 0) // max(vb.stride, 1)
        if used.size and int(used.max()) + first >= vb.count:
            raise ModelError(f"{mesh.name}: index {int(used.max()) + first} out of range ({vb.count} vertices)")
        streams.append((vb, vb.rows(used + first)))

    pos = None
    normals = None
    uvs = {}
    colors = {}
    for vb, rows in streams:
        for f in vb.fields:
            _read_field(f, rows, uvs, colors)
            if f.semantic == "POSITION" and f.index == 0 and pos is None:
                pos = _floats(rows, f)[:, :3]
            elif f.semantic == "NORMAL" and f.index == 0 and normals is None:
                normals = _normals(f, rows)
    if pos is None:
        raise ModelError(f"{mesh.name}: no POSITION field")
    return Part(pos.astype(np.float32), normals, uvs, colors, tris, dc.get("m_material", ""),
                draw_call_tint(dc))


def skin_weights(mesh, dc):
    """(bone indices, weights) per vertex of a draw call, (n, 4) each, in the
    order of :func:`draw_call_arrays`; the indices count the mesh's own bones."""
    ib = mesh.ibuffers[dc["m_indexBuffer"]["m_hBuffer"]]
    idx = ib[dc["m_nStartIndex"]:dc["m_nStartIndex"] + dc["m_nIndexCount"]].astype(np.int64) + dc.get("m_nBaseVertex", 0)
    idx = idx[:len(idx) // 3 * 3].reshape(-1, 3)
    keep = (idx[:, 0] != idx[:, 1]) & (idx[:, 1] != idx[:, 2]) & (idx[:, 0] != idx[:, 2])
    used = np.unique(idx[keep])
    bones = weights = None
    for ref in dc["m_vertexBuffers"]:
        vb = mesh.vbuffers[ref["m_hBuffer"]]
        rows = vb.rows(used + ref.get("m_nBindOffsetBytes", 0) // max(vb.stride, 1))
        for f in vb.fields:
            if f.semantic == "BLENDINDICES" and bones is None:
                bones = _floats(rows, f)[:, :4].astype(np.int64)
            elif f.semantic == "BLENDWEIGHT" and weights is None:
                weights = _floats(rows, f)[:, :4]
    if bones is None:                   # rigid part without a bone: never moves
        return np.zeros((len(used), 4), np.int64), np.zeros((len(used), 4), np.float32)
    if weights is None:                 # one bone per vertex
        weights = np.zeros((len(used), 4), np.float32)
        weights[:, 0] = 1.0
    return bones, weights


def draw_call_tint(dc):
    """Linear RGB tint and opacity of a draw call, None when white and
    opaque. Mesh overlays keep their color here (e.g. the yellow parking
    lines of de_nuke) and how faded they are (m_flAlpha)."""
    t = dc.get("m_vTintColor")
    if not t or len(t) < 3:
        t = (1.0, 1.0, 1.0)
    rgba = (*(float(x) for x in t[:3]), min(max(float(dc.get("m_flAlpha", 1.0)), 0.0), 1.0))
    return None if all(abs(x - 1.0) < 1e-4 for x in rgba) else rgba
