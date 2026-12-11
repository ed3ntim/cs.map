# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 AND MIT
# Copyright (c) 2026 ed3n
# Resource container layout after ValveResourceFormat (MIT), see THIRD_PARTY.md.
"""Compiled Source 2 resources (``*.vmdl_c``, ``*.vmat_c``, ``*.vtex_c``, ...).

A resource is a small header plus a table of typed blocks (DATA, CTRL,
MDAT, MVTX, ...). Most blocks are binary KV3, MVTX/MIDX hold raw mesh
buffers, the DATA block of a texture is a binary header followed by the
pixel data.
"""

import struct

from . import kv3


class ResourceError(ValueError):
    pass


class Block:
    __slots__ = ("type", "offset", "size")

    def __init__(self, type_, offset, size):
        self.type = type_
        self.offset = offset
        self.size = size

    def __repr__(self):
        return f"Block({self.type}, {self.offset}, {self.size})"


class Resource:
    def __init__(self, data, name=""):
        self.data = data
        self.name = name
        if len(data) < 16:
            raise ResourceError(f"{name}: too short for a resource")
        _size, self.header_version, self.version, block_offset, count = struct.unpack_from("<IHHII", data, 0)
        self.blocks = []
        table = 8 + block_offset
        if count > 256 or table + count * 12 > len(data):
            raise ResourceError(f"{name}: bad block table")
        for i in range(count):
            o = table + i * 12
            type_ = data[o:o + 4].decode("ascii", "replace")
            rel, size = struct.unpack_from("<II", data, o + 4)
            self.blocks.append(Block(type_, o + 4 + rel, size))
        self._kv = {}

    def block(self, type_):
        for b in self.blocks:
            if b.type == type_:
                return b
        return None

    def has(self, type_):
        return self.block(type_) is not None

    def raw(self, block):
        if isinstance(block, (str, int)):
            block = self.block(block) if isinstance(block, str) else self.blocks[block]
        return self.data[block.offset:block.offset + block.size]

    def kv(self, block):
        """Parsed KV3 of a block (by type name or index), cached."""
        if isinstance(block, str):
            b = self.block(block)
            if b is None:
                raise ResourceError(f"{self.name}: no {block} block")
        else:
            b = self.blocks[block]
        key = b.offset
        if key not in self._kv:
            if not kv3.is_kv3(self.data, b.offset):
                raise ResourceError(f"{self.name}: block {b.type} is not KV3")
            self._kv[key] = kv3.parse(self.data, b.offset, b.size)
        return self._kv[key]
