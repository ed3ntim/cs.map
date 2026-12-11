# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Minimal binary KV3 v4 writer for test fixtures (not used by the add-on).

Supports dict, list, list of ints (typed array), int, float, str, bool,
None. ``lz4=True`` stores the buffer as a literal-only LZ4 block, which
exercises the decompression path.
"""

import struct

GUID = bytes(16)


class _W:
    def __init__(self):
        self.b1 = bytearray()
        self.b2 = bytearray()
        self.b4 = bytearray()
        self.b8 = bytearray()
        self.types = bytearray()
        self.strings = []
        self.index = {}

    def sid(self, s):
        if s not in self.index:
            self.index[s] = len(self.strings)
            self.strings.append(s)
        return self.index[s]

    def type_of(self, v):
        if v is None:
            return 1
        if v is True:
            return 13
        if v is False:
            return 14
        if isinstance(v, int):
            return 11
        if isinstance(v, float):
            return 5
        if isinstance(v, str):
            return 6
        if isinstance(v, dict):
            return 9
        if isinstance(v, list):
            if v and all(isinstance(x, int) and not isinstance(x, bool) for x in v):
                return 10
            return 8
        raise TypeError(type(v))

    def payload(self, t, v):
        if t == 11:
            self.b4 += struct.pack("<i", v)
        elif t == 5:
            self.b8 += struct.pack("<d", v)
        elif t == 6:
            self.b4 += struct.pack("<i", self.sid(v))
        elif t == 9:
            self.b4 += struct.pack("<i", len(v))
            for k, x in v.items():
                tt = self.type_of(x)
                self.types.append(tt)
                self.b4 += struct.pack("<i", self.sid(k))
                self.payload(tt, x)
        elif t == 8:
            self.b4 += struct.pack("<i", len(v))
            for x in v:
                tt = self.type_of(x)
                self.types.append(tt)
                self.payload(tt, x)
        elif t == 10:
            self.b4 += struct.pack("<i", len(v))
            self.types.append(11)
            for x in v:
                self.b4 += struct.pack("<i", x)


def _pad(buf, n):
    while len(buf) % n:
        buf.append(0)


def _lz4_literals(data):
    """Valid LZ4 block made of one literal-only sequence."""
    n = len(data)
    out = bytearray()
    if n < 15:
        out.append(n << 4)
    else:
        out.append(0xF0)
        rest = n - 15
        while rest >= 255:
            out.append(255)
            rest -= 255
        out.append(rest)
    return bytes(out) + data


def write(root, lz4=False):
    w = _W()
    t = w.type_of(root)
    w.types.append(t)
    w.payload(t, root)
    strings = b"".join(s.encode() + b"\0" for s in w.strings)
    buf = bytearray(w.b1)
    if w.b2:
        _pad(buf, 2)
        buf += w.b2
    _pad(buf, 4)
    buf += struct.pack("<i", len(w.strings)) + w.b4
    _pad(buf, 8)
    buf += w.b8
    start = len(buf)
    buf += strings + w.types
    count_types = len(buf) - start
    buf += struct.pack("<I", 0xFFEEDD00)
    raw = bytes(buf)
    body = _lz4_literals(raw) if lz4 else raw
    header = b"\x043VK" + GUID + struct.pack("<I", 1 if lz4 else 0)
    header += struct.pack("<HH", 0, 16384 if lz4 else 0)
    header += struct.pack("<4iHH4i", len(w.b1), len(w.b4) // 4 + 1, len(w.b8) // 8, count_types,
                          0, 0, len(raw), len(body), 0, 0)
    header += struct.pack("<2i", len(w.b2) // 2, 0)
    return header + body


def resource(blocks):
    """Resource container with the given [(type, bytes)] blocks."""
    count = len(blocks)
    table_start = 16
    data_start = table_start + 12 * count
    table = bytearray()
    payload = bytearray()
    for i, (kind, data) in enumerate(blocks):
        field = table_start + i * 12 + 4
        table += kind.encode() + struct.pack("<II", data_start + len(payload) - field, len(data))
        payload += data
        _pad(payload, 16)
    total = data_start + len(payload)
    return struct.pack("<IHHII", total, 12, 0, table_start - 8, count) + bytes(table) + bytes(payload)
