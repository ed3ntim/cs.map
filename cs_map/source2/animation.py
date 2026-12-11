# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Animations stored in a model (ANIM block), decoded to bone poses (VRF
AnimationSegmentTable and SegmentDecoders)."""

import math

import numpy as np

from . import model

_SCALE = math.sin(math.pi / 4.0) / 16384.0
_WIDTH = {"Position": 3, "Angle": 4}
_STATIC, _FULL = "static", "full"


class Sequence:
    __slots__ = ("name", "fps", "looping", "matrices")

    def __init__(self, name, fps, looping, matrices):
        self.name = name
        self.fps = fps
        self.looping = looping
        self.matrices = matrices        # {bone name: (frames, 4, 4)} in model space


def quaternions(words):
    """(n, 3) uint16 to (n, 4) xyzw: 14 bit values, the largest component
    is left out, the sign bits of word 1 and 2 tell which one."""
    words = np.asarray(words, np.uint16).astype(np.int64)
    raw = (words & 0x3FFF) - np.where(words & 0x4000, 0, 16384)
    v = raw * _SCALE
    w = np.sqrt(np.maximum(1.0 - (v * v).sum(1), 0.0))
    w = np.where(words[:, 2] & 0x8000, -w, w)
    x, y, z = v.T
    one, two = (words[:, 0] & 0x8000) != 0, (words[:, 1] & 0x8000) != 0
    return np.where((one & two)[:, None], np.stack((y, z, w, x), 1),
                    np.where(one[:, None], np.stack((z, w, x, y), 1),
                             np.where(two[:, None], np.stack((w, x, y, z), 1), np.stack((x, y, z, w), 1))))


def decode(name, data, count):
    """(kind, (frames, count, width) values) of one segment."""
    n = count
    if name == "CCompressedStaticVector3":
        return _STATIC, np.frombuffer(data, "<f2", n * 3).astype(np.float64).reshape(1, n, 3)
    if name == "CCompressedStaticFullVector3":
        return _STATIC, np.frombuffer(data, "<f4", n * 3).astype(np.float64).reshape(1, n, 3)
    if name == "CCompressedStaticQuaternion":
        return _STATIC, quaternions(np.frombuffer(data, "<u2", n * 3).reshape(-1, 3)).reshape(1, n, 4)
    if name == "CCompressedAnimQuaternion":
        f = len(data) // (6 * n)
        return _FULL, quaternions(np.frombuffer(data, "<u2", f * n * 3).reshape(-1, 3)).reshape(f, n, 4)
    if name == "CCompressedFullQuaternion":
        f = len(data) // (16 * n)
        return _FULL, np.frombuffer(data, "<f4", f * n * 4).astype(np.float64).reshape(f, n, 4)
    if name == "CCompressedFullVector3":
        f = len(data) // (12 * n)
        return _FULL, np.frombuffer(data, "<f4", f * n * 3).astype(np.float64).reshape(f, n, 3)
    if name == "CCompressedAnimVector3":
        f = len(data) // (6 * n)
        return _FULL, np.frombuffer(data, "<f2", f * n * 3).astype(np.float64).reshape(f, n, 3)
    if name == "CCompressedDeltaVector3":
        base = np.frombuffer(data, "<f4", n * 3).astype(np.float64).reshape(1, n, 3)
        f = (len(data) - 12 * n) // (6 * n)
        return _FULL, base + np.frombuffer(data, "<f2", f * n * 3, 12 * n).astype(np.float64).reshape(f, n, 3)
    return None, None                   # scale, flex: not needed


def sequence(res, name):
    """The animation ``name`` of a model as :class:`Sequence`, or None."""
    if not name or not res.has("ANIM") or not res.has("AGRP"):
        return None
    anim, key = res.kv("ANIM"), res.kv("AGRP")["m_decodeKey"]
    found = next((a for a in anim.get("m_animArray", []) if a["m_name"].lower() == name.lower()), None)
    if found is None:
        return None
    data = found["m_pData"]
    frames = int(data["m_nFrames"])
    sk = res.kv("DATA")["m_modelSkeleton"]
    names, parents = list(sk["m_boneName"]), list(sk["m_nParent"])
    index = {n: i for i, n in enumerate(names)}
    pos = np.repeat(np.array(sk["m_bonePosParent"], np.float64)[None], frames, 0)
    rot = np.repeat(np.array(sk["m_boneRotParent"], np.float64)[None], frames, 0)
    target = {"Position": pos, "Angle": rot}
    decoders = [d["m_szName"] for d in anim["m_decoderArray"]]
    channels = key["m_dataChannelArray"]
    for block in data["m_frameblockArray"]:
        first, last = int(block["m_nStartFrame"]), int(block["m_nEndFrame"])
        for si in block["m_segmentIndexArray"]:
            seg = anim["m_segmentArray"][si]
            chan = channels[seg["m_nLocalChannel"]]
            out = target.get(chan["m_szVariableName"])
            if out is None:
                continue
            raw = seg["m_container"]
            if not raw:                 # streamed, not in the model
                return None
            raw = bytes(raw)
            dec, _card, n, _size = np.frombuffer(raw, "<i2", 4)
            elements = np.frombuffer(raw, "<i2", int(n), 8).tolist()
            kind, values = decode(decoders[dec], raw[8 + 2 * int(n):], int(n))
            if values is None:
                continue
            where = {e: i for i, e in enumerate(elements)}
            for bone, element in zip(chan["m_szElementNameArray"], chan["m_nElementIndexArray"]):
                if element in where and bone in index:
                    v = values[:, where[element]]
                    stop = min(last + 1, frames)
                    out[first:stop, index[bone]] = v if kind == _STATIC else v[:stop - first]
    mats = []
    for b in range(len(names)):
        local = np.stack([model._pose(pos[f, b], rot[f, b]) for f in range(frames)])
        p = parents[b]
        mats.append(mats[p] @ local if 0 <= p < b else local)
    flags = found.get("m_flags") or {}
    return Sequence(found["m_name"], float(found.get("fps") or 30.0), bool(flags.get("m_bLooping")),
                    dict(zip(names, mats)))
