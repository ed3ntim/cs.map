# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Read-only access to Valve VPK archives (version 1 and 2).

Directory files (``*_dir.vpk``) reference data in numbered archives
(``*_000.vpk``); single-file VPKs such as ``maps/de_dust2.vpk`` keep the
data behind the directory tree (archive index 0x7FFF).

A single-file VPK stored inside another one (Workshop addons carry their
map as ``maps/<name>.vpk``) is opened in place with ``base``: the offset
of the inner file in the outer one, see :meth:`VPK.locate`.
"""

import os
import struct

MAGIC = 0x55AA1234
EMBEDDED = 0x7FFF


class VPKError(ValueError):
    pass


class VPK:
    def __init__(self, path, base=0):
        self.path = path
        self.base = base
        self.entries = {}  # "dir/name.ext" -> (archive, offset, length, preload)
        self._handles = {}
        with open(path, "rb") as fh:
            fh.seek(base)
            head = fh.read(12)
            if len(head) < 12:
                raise VPKError(f"{path}: file too short")
            magic, version, tree_size = struct.unpack("<III", head)
            if magic != MAGIC:
                raise VPKError(f"{path}: not a VPK file")
            if version == 2:
                fh.read(16)
                header = 28
            elif version == 1:
                header = 12
            else:
                raise VPKError(f"{path}: unsupported VPK version {version}")
            tree = fh.read(tree_size)
        self.data_offset = base + header + tree_size
        self._parse_tree(tree)

    def _parse_tree(self, tree):
        pos = 0

        def string():
            nonlocal pos
            end = tree.index(0, pos)
            s = tree[pos:end].decode("utf-8", "replace")
            pos = end + 1
            return s

        while True:
            ext = string()
            if not ext:
                break
            while True:
                folder = string()
                if not folder:
                    break
                while True:
                    name = string()
                    if not name:
                        break
                    _crc, pre, arc, off, length, _term = struct.unpack_from("<IHHIIH", tree, pos)
                    pos += 18
                    preload = tree[pos:pos + pre]
                    pos += pre
                    key = f"{name}.{ext}" if folder == " " else f"{folder}/{name}.{ext}"
                    self.entries[key.lower()] = (arc, off, length, preload)

    def __contains__(self, path):
        return _norm(path) in self.entries

    def files(self, prefix="", suffix=""):
        prefix, suffix = prefix.lower(), suffix.lower()
        return [p for p in self.entries if p.startswith(prefix) and p.endswith(suffix)]

    def size(self, path):
        arc, off, length, preload = self.entries[_norm(path)]
        return len(preload) + length

    def _handle(self, arc):
        fh = self._handles.get(arc)
        if fh is None:
            if arc == EMBEDDED:
                name = self.path
            else:
                if self.base or not self.path.endswith("_dir.vpk"):
                    raise VPKError(f"{self.path}: entry in archive {arc} but no _dir.vpk")
                name = self.path[:-len("_dir.vpk")] + f"_{arc:03d}.vpk"
            fh = self._handles[arc] = open(name, "rb")
        return fh

    def locate(self, path):
        """(file, offset, length) of an entry stored in one piece, for
        opening an inner VPK in place; None if it has preload data."""
        try:
            arc, off, length, preload = self.entries[_norm(path)]
        except KeyError:
            raise FileNotFoundError(path) from None
        if preload:
            return None
        if arc == EMBEDDED:
            return self.path, self.data_offset + off, length
        if self.base or not self.path.endswith("_dir.vpk"):
            raise VPKError(f"{self.path}: entry in archive {arc} but no _dir.vpk")
        return self.path[:-len("_dir.vpk")] + f"_{arc:03d}.vpk", off, length

    def read(self, path):
        try:
            arc, off, length, preload = self.entries[_norm(path)]
        except KeyError:
            raise FileNotFoundError(path) from None
        if not length:
            return bytes(preload)
        fh = self._handle(arc)
        fh.seek(self.data_offset + off if arc == EMBEDDED else off)
        data = fh.read(length)
        if len(data) != length:
            raise VPKError(f"{self.path}: truncated entry {path}")
        return bytes(preload) + data if preload else data

    def close(self):
        for fh in self._handles.values():
            fh.close()
        self._handles.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _norm(path):
    return path.replace("\\", "/").lower()


def write_vpk(path, files):
    """Write a single-file VPK v2 with embedded data. ``files``: {path: bytes}.
    Used by the tests to build synthetic archives."""
    by_ext = {}
    for p, data in files.items():
        p = _norm(p)
        folder, _, rest = p.rpartition("/")
        name, _, ext = rest.rpartition(".")
        by_ext.setdefault(ext, {}).setdefault(folder or " ", []).append((name, data))
    tree = bytearray()
    blob = bytearray()
    for ext, folders in by_ext.items():
        tree += ext.encode() + b"\0"
        for folder, items in folders.items():
            tree += folder.encode() + b"\0"
            for name, data in items:
                tree += name.encode() + b"\0"
                tree += struct.pack("<IHHIIH", 0, 0, EMBEDDED, len(blob), len(data), 0xFFFF)
                blob += data
            tree += b"\0"
        tree += b"\0"
    tree += b"\0"
    with open(path, "wb") as fh:
        fh.write(struct.pack("<IIIIIII", MAGIC, 2, len(tree), len(blob), 0, 0, 0))
        fh.write(tree)
        fh.write(blob)
    return os.path.getsize(path)
