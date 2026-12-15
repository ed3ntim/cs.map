# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 AND MIT
# Copyright (c) 2026 ed3n
# Port of ValveResourceFormat BinaryKV3.cs (MIT), see THIRD_PARTY.md.
"""Binary KeyValues3 (KV3 versions 1 to 5) to Python objects.

Objects become dicts, arrays lists, typed numeric arrays lists of
numbers, binary blobs bytes. Flags (resource / soundevent / ...) are
dropped, the values are kept.

Compression: LZ4 (pure Python, :mod:`.lz4`) and ZSTD (the ``zstandard``
module that ships with Blender).
"""

import struct

from .lz4 import decode_block as _lz4

TRAILER = 0xFFEEDD00
MAGIC = 0x4B563300  # "\x??3VK" read little endian, low byte = version

# node types
NULL, BOOLEAN, INT64, UINT64, DOUBLE, STRING, BINARY_BLOB, ARRAY, OBJECT, ARRAY_TYPED = range(1, 11)
INT32, UINT32, BOOL_TRUE, BOOL_FALSE, INT64_ZERO, INT64_ONE, DOUBLE_ZERO, DOUBLE_ONE = range(11, 19)
FLOAT, INT16, UINT16, INT8, UINT8, ARRAY_BYTE_LENGTH, ARRAY_AUX, UINT32_ZERO, UINT32_ONE = range(19, 28)

_CONST = {NULL: None, BOOL_TRUE: True, BOOL_FALSE: False, INT64_ZERO: 0, INT64_ONE: 1,
          DOUBLE_ZERO: 0.0, DOUBLE_ONE: 1.0, UINT32_ZERO: 0, UINT32_ONE: 1}
# type -> (lane, size, struct code)
_LANE = {BOOLEAN: (1, 1, "B"), INT8: (1, 1, "b"), UINT8: (1, 1, "B"), INT16: (2, 2, "h"),
         UINT16: (2, 2, "H"), INT32: (4, 4, "i"), UINT32: (4, 4, "I"), FLOAT: (4, 4, "f"),
         INT64: (8, 8, "q"), UINT64: (8, 8, "Q"), DOUBLE: (8, 8, "d")}


class KV3Error(ValueError):
    pass


def is_kv3(data, offset=0):
    if len(data) < offset + 4:
        return False
    magic = struct.unpack_from("<I", data, offset)[0]
    return magic & 0xFFFFFF00 == MAGIC and 1 <= magic & 0xFF <= 5


def parse(data, offset=0, size=None):
    return parse_end(data, offset, size)[0]


def parse_end(data, offset=0, size=None):
    """Like :func:`parse`, also returns the offset right after the KV3 data
    (for KV3 embedded in other files, e.g. nav meshes)."""
    try:
        r = _Reader(data, offset, size)
        value = r.parse()
        return value, r.stop
    except (IndexError, struct.error) as exc:
        raise KV3Error(f"malformed KV3 ({exc})") from None


def _zstd(data, size):
    """All frames up to ``size`` bytes: large blob data (long animations)
    comes as a second frame after the buffer, not in the same one."""
    import zstandard
    data = bytes(data)
    out = zstandard.ZstdDecompressor().decompress(data, max_output_size=size)
    if len(out) < size:
        dobj = zstandard.ZstdDecompressor().decompressobj()
        out = dobj.decompress(data)
        while len(out) < size and dobj.unused_data:
            rest = dobj.unused_data
            dobj = zstandard.ZstdDecompressor().decompressobj()
            out += dobj.decompress(rest)
    return out


def _zstd_stream(data, size):
    """Blob frames: decompress in one call with a known output size
    (``decompressobj`` without a size hint is very slow on large blocks)."""
    import zstandard
    try:
        return zstandard.ZstdDecompressor().decompress(bytes(data), max_output_size=size)
    except zstandard.ZstdError:
        return zstandard.ZstdDecompressor().decompressobj().decompress(bytes(data))


def _align(o, n):
    return (o + n - 1) // n * n


class _Lane:
    """Four typed sub-buffers with read cursors (1, 2, 4, 8 byte values)."""
    __slots__ = ("buf", "pos")

    def __init__(self):
        self.buf = {1: b"", 2: b"", 4: b"", 8: b""}
        self.pos = {1: 0, 2: 0, 4: 0, 8: 0}

    def take(self, lane, code, n=None):
        p = self.pos[lane]
        if n is None:
            v = struct.unpack_from("<" + code, self.buf[lane], p)[0]
            self.pos[lane] = p + lane
            return v
        v = list(struct.unpack_from("<%d%s" % (n, code), self.buf[lane], p))
        self.pos[lane] = p + lane * n
        return v

    def split(self, buf, o, counts):
        """Fill the lanes from ``buf`` starting at ``o``; returns the end offset."""
        for lane in (1, 2, 4, 8):
            n = counts.get(lane, 0)
            if n:
                if lane > 1:
                    o = _align(o, lane)
                self.buf[lane] = buf[o:o + n * lane]
                o += n * lane
        return o


class _Reader:
    def __init__(self, data, offset, size):
        self.d = data
        self.off = offset
        self.end = offset + size if size is not None else len(data)

    # -- header and buffers ------------------------------------------------

    def parse(self):
        d = self.d
        magic = struct.unpack_from("<I", d, self.off)[0]
        ver = magic & 0xFF
        if magic & 0xFFFFFF00 != MAGIC or not 1 <= ver <= 5:
            raise KV3Error("unsupported KV3 signature %08x" % magic)
        self.ver = ver
        p = self.off + 4 + 16  # magic + format GUID
        method = struct.unpack_from("<I", d, p)[0]
        p += 4
        h = {"c2": 0, "blocks": 0, "blob_size": 0, "types": 0}
        if ver == 1:
            h["c1"], h["c4"], h["c8"], h["utotal"] = struct.unpack_from("<4i", d, p)
            p += 16
            h["ctotal"] = self.end - p
        else:
            dict_id, _frame = struct.unpack_from("<HH", d, p)
            if dict_id:
                raise KV3Error("KV3 compression dictionaries are not supported")
            p += 4
            (h["c1"], h["c4"], h["c8"], h["types"], _objs, _arrs, h["utotal"], h["ctotal"],
             h["blocks"], h["blob_size"]) = struct.unpack_from("<4iHH4i", d, p)
            p += 36
        if ver >= 4:
            h["c2"], _sizes_bytes = struct.unpack_from("<2i", d, p)
            p += 8
        if ver >= 5:
            (h["u1"], h["cs1"], h["u2"], h["cs2"], h["c1b"], h["c2b"], h["c4b"], h["c8b"],
             _nodes, h["objs_b"], _a, _e) = struct.unpack_from("<12i", d, p)
            p += 48
        else:
            h["u1"], h["cs1"] = h["utotal"], h["ctotal"]

        # zstd before v5: the blobs follow the buffer in the same frame
        first = h["u1"] + (h["blob_size"] if ver < 5 and method == 2 else 0)
        buf1, p = self._read(method, p, h["cs1"], first)

        lane1 = _Lane()
        o = lane1.split(buf1, 0, {1: h["c1"], 2: h["c2"], 4: h["c4"], 8: h["c8"]})
        if not h["c8"] and ver < 5:
            o = _align(o, 8)
        nstrings = lane1.take(4, "i")
        self.aux = lane1
        blob_sizes = None
        if ver >= 5:
            self.strings, lane1.pos[1] = _strings(lane1.buf[1], 0, nstrings)
            buf2, p = self._read(method, p, h["cs2"], h["u2"])
            e = h["objs_b"] * 4
            self.objlen = struct.unpack_from("<%di" % h["objs_b"], buf2, 0)
            self.objp = 0
            lane2 = _Lane()
            o = lane2.split(buf2, e, {1: h["c1b"], 2: h["c2b"], 4: h["c4b"], 8: h["c8b"]})
            self.types = buf2[o:o + h["types"]]
            o += h["types"]
            self.lane = lane2
            tail = (buf2, o)
        else:
            self.lane = lane1
            start = o
            self.strings, o = _strings(buf1, o, nstrings)
            n = (h["utotal"] - o - 4) if ver == 1 else (h["types"] - o + start)
            self.types = buf1[o:o + n]
            o += n
            tail = (buf1, o)
        if h["blocks"] == 0:
            if struct.unpack_from("<I", *tail)[0] != TRAILER:
                raise KV3Error("missing KV3 trailer")
        else:
            blob_sizes = tail

        self.blobs = []
        if h["blocks"]:
            p = self._read_blobs(method, p, h, blob_sizes, buf1)
        elif ver >= 2 and p + 4 <= self.end and struct.unpack_from("<I", self.d, p)[0] == TRAILER:
            p += 4
        self.stop = p
        self.next_blob = 0
        self.tp = 0
        t = self._type()
        return self._value(t, self.lane)

    def _read(self, method, p, csize, usize):
        d = self.d
        if method == 0:
            return bytes(d[p:p + usize]), p + usize
        if method == 1:
            out = _lz4(d, bytearray(), p, p + csize)
            if len(out) != usize:
                raise KV3Error(f"LZ4 size mismatch ({len(out)} != {usize})")
            return bytes(out), p + csize
        if method == 2:
            return _zstd(d[p:p + csize], usize), p + csize
        raise KV3Error(f"unknown KV3 compression {method}")

    def _read_blobs(self, method, p, h, blob_sizes, buf1):
        d = self.d
        bs, o = blob_sizes
        lens = struct.unpack_from("<%di" % h["blocks"], bs, o)
        o += 4 * h["blocks"]
        if struct.unpack_from("<I", bs, o)[0] != TRAILER:
            raise KV3Error("missing KV3 blob trailer")
        o += 4
        if method == 0:
            for n in lens:
                self.blobs.append(bytes(d[p:p + n]))
                p += n
        elif method == 1:
            # frames of up to 16 KiB, chained (history spans earlier blobs)
            out = bytearray()
            for n in lens:
                start = len(out)
                while len(out) - start < n:
                    cl = struct.unpack_from("<H", bs, o)[0]
                    o += 2
                    _lz4(d, out, p, p + cl)
                    p += cl
                self.blobs.append(bytes(out[start:start + n]))
        else:
            if self.ver >= 5:
                csize = h["ctotal"] - h["cs1"] - h["cs2"]
                raw = _zstd_stream(d[p:p + csize], h["blob_size"])
                p += csize
                q = 0
            else:
                raw, q = buf1, h["u1"]
            for n in lens:
                self.blobs.append(raw[q:q + n])
                q += n
        if struct.unpack_from("<I", d, p)[0] != TRAILER:
            raise KV3Error("missing KV3 trailer after blobs")
        return p + 4

    # -- values -------------------------------------------------------------

    def _type(self):
        t = self.types[self.tp]
        self.tp += 1
        if self.ver >= 3:
            if t & 0x80:
                self.tp += 1  # flag byte
            if t & 0x40:
                self.tp += 1
            return t & 0x3F
        if t & 0x80:
            self.tp += 1
        return t & 0x7F

    def _str(self, i):
        return self.strings[i] if 0 <= i < len(self.strings) else ""

    def _value(self, t, lane):
        if t in _CONST:
            return _CONST[t]
        main = self.lane
        spec = _LANE.get(t)
        if spec:
            v = lane.take(spec[0], spec[2])
            return v != 0 if t == BOOLEAN else v
        if t == STRING:
            return self._str(main.take(4, "i"))
        if t == BINARY_BLOB:
            if self.ver < 2:
                n = main.take(4, "i")
                p = main.pos[1]
                main.pos[1] = p + n
                return bytes(main.buf[1][p:p + n])
            v = self.blobs[self.next_blob]
            self.next_blob += 1
            return v
        if t == ARRAY:
            n = main.take(4, "i")
            return [self._value(self._type(), main) for _ in range(n)]
        if t in (ARRAY_TYPED, ARRAY_BYTE_LENGTH, ARRAY_AUX):
            n = main.take(4, "i") if t == ARRAY_TYPED else main.take(1, "B")
            st = self._type()
            el = self.aux if t == ARRAY_AUX else main
            spec = _LANE.get(st)
            if spec:
                v = el.take(spec[0], spec[2], n)
                return [x != 0 for x in v] if st == BOOLEAN else v
            return [self._value(st, el) for _ in range(n)]
        if t == OBJECT:
            if self.ver >= 5:
                n = self.objlen[self.objp]
                self.objp += 1
            else:
                n = main.take(4, "i")
            obj = {}
            for _ in range(n):
                st = self._type()
                name = self._str(main.take(4, "i"))
                obj[name] = self._value(st, main)
            return obj
        raise KV3Error(f"unknown KV3 node type {t}")


def _strings(buf, o, n):
    out = []
    for _ in range(n):
        e = buf.index(0, o)
        out.append(bytes(buf[o:e]).decode("utf-8", "replace"))
        o = e + 1
    return out, o
