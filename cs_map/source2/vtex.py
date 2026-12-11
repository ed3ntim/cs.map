# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 AND MIT
# Copyright (c) 2026 ed3n
# Texture layout after ValveResourceFormat Texture.cs (MIT), see THIRD_PARTY.md.
"""Compiled textures (``vtex_c``): header, mip extraction, DDS output.

No pixel decoding happens here. Block-compressed data (BC1 to BC7, BC6H)
is wrapped in a DDS (DX10) header; Blender decodes DDS itself.
"""

import struct

from .lz4 import decode_block as _lz4


FMT = {1: "DXT1", 2: "DXT5", 3: "I8", 4: "RGBA8888", 5: "R16", 6: "RG1616", 7: "RGBA16161616",
       8: "R16F", 9: "RG1616F", 10: "RGBA16161616F", 11: "R32F", 12: "RG3232F", 13: "RGB323232F",
       14: "RGBA32323232F", 15: "JPEG_RGBA8888", 16: "PNG_RGBA8888", 17: "JPEG_DXT5", 18: "PNG_DXT5",
       19: "BC6H", 20: "BC7", 21: "ATI2N", 22: "IA88", 23: "ETC2", 24: "ETC2_EAC", 25: "R11_EAC",
       26: "RG11_EAC", 27: "ATI1N", 28: "BGRA8888", 29: "WEBP_RGBA8888", 30: "WEBP_DXT5",
       31: "R32_UINT", 32: "A8", 33: "R8_UNORM"}
BLOCK = {"DXT1": 8, "DXT5": 16, "ATI1N": 8, "ATI2N": 16, "BC6H": 16, "BC7": 16, "ETC2": 8,
         "ETC2_EAC": 16, "R11_EAC": 8, "RG11_EAC": 16}
BPP = {"I8": 1, "RGBA8888": 4, "R16": 2, "RG1616": 4, "RGBA16161616": 8, "R16F": 2, "RG1616F": 4,
       "RGBA16161616F": 8, "R32F": 4, "RG3232F": 8, "RGB323232F": 12, "RGBA32323232F": 16,
       "IA88": 2, "BGRA8888": 4, "R32_UINT": 4, "A8": 1, "R8_UNORM": 1}
DXGI = {"DXT1": 71, "DXT5": 77, "ATI1N": 80, "ATI2N": 83, "BC6H": 95, "BC7": 98, "RGBA8888": 28,
        "BGRA8888": 87, "RGBA16161616F": 10, "RG1616F": 34, "R16F": 54, "R32F": 41, "I8": 61,
        "R8_UNORM": 61, "A8": 65, "RGBA32323232F": 2, "RG3232F": 16, "RGBA16161616": 11,
        "RG1616": 35, "R16": 56}
CUBE = 1 << 4
VOLUME = 1 << 5
ARRAY = 1 << 6
SHEET = 2          # extra data: sprite sheet


class TextureError(ValueError):
    pass


class VTex:
    @classmethod
    def from_resource(cls, res):
        b = res.block("DATA")
        if b is None:
            raise TextureError(f"{res.name}: no DATA block")
        return cls(res.data, (b.offset, b.size))

    def __init__(self, data, data_block):
        """data: whole resource bytes; data_block: (offset, size) of the DATA block."""
        o, sz = data_block
        self.d = data
        (self.version, self.flags) = struct.unpack_from("<HH", data, o)
        if self.version != 1:
            raise TextureError(f"unsupported vtex version {self.version}")
        self.reflectivity = struct.unpack_from("<4f", data, o + 4)
        self.w, self.h, self.depth, fmt, self.mips, self.picmip = struct.unpack_from("<HHHBBI", data, o + 20)
        self.fmt = FMT.get(fmt, str(fmt))
        p = o + 32
        exoff, excnt = struct.unpack_from("<II", data, p)
        self.compressed = None
        self.mipcomp = 0
        self.extra = {}
        q = p + exoff
        for i in range(excnt):
            t, off, size = struct.unpack_from("<III", data, q)
            start = q + 4 + off
            self.extra[t] = (start, size)
            if t == 4:
                cm, moff, n = struct.unpack_from("<III", data, start)
                self.mipcomp = cm
                self.compressed = list(struct.unpack_from("<%di" % n, data, start + 4 + moff))
            q += 12
        self.data_off = o + sz

    @property
    def supported(self):
        """True if the format can be written as DDS for Blender."""
        return self.fmt in DXGI and (self.fmt in BLOCK or self.fmt in BPP)

    @property
    def is_hdr(self):
        return self.fmt in ("BC6H", "RGBA16161616F", "RG1616F", "R16F", "R32F", "RG3232F",
                            "RGBA32323232F")

    def mip_for_size(self, max_size):
        """Largest mip level whose longer side is <= max_size (0 = full size)."""
        if not max_size:
            return 0
        m = 0
        while m < self.mips - 1 and max(self.w >> m, self.h >> m) > max_size:
            m += 1
        return m

    def faces(self):
        n = self.depth if not (self.flags & VOLUME) else 1
        return n * (6 if self.flags & CUBE else 1)

    def mip_dims(self, m):
        w = max(1, self.w >> m); h = max(1, self.h >> m)
        d = self.depth if not (self.flags & VOLUME) else max(1, self.depth >> m)
        if self.flags & CUBE:
            d *= 6
        return w, h, d

    def mip_size(self, m):
        w, h, d = self.mip_dims(m)
        if self.fmt in BLOCK:
            return ((w + 3) // 4) * ((h + 3) // 4) * BLOCK[self.fmt] * d
        return w * h * BPP[self.fmt] * d

    def read_mip(self, m=0):
        """Raw (block-compressed) bytes of mip m, all faces/slices. Mips are stored smallest first."""
        pos = self.data_off
        for j in range(self.mips - 1, m, -1):
            s = self.mip_size(j)
            if self.compressed:
                s = min(s, self.compressed[j])
            pos += s
        size = self.mip_size(m)
        if self.compressed and self.compressed[m] < size:
            cs = self.compressed[m]
            src = self.d[pos:pos + cs]
            if self.mipcomp == 2:
                import zstandard
                return zstandard.ZstdDecompressor().decompress(bytes(src), max_output_size=size)
            return bytes(_lz4(src, bytearray()))
        return bytes(self.d[pos:pos + size])

    def sheet(self):
        """Sprite sheet sequences (VRF GetSpriteSheetData) as a list of
        ``(frames, clamp)`` with each frame ``(display time, cell, art)``:
        the whole cell of its first image and the part of it with art
        (cropped), each ``(u0, v0, u1, v1)`` with V down from the top. []
        for a texture without a sheet."""
        if SHEET not in self.extra:
            return []
        start, size = self.extra[SHEET]
        b = bytes(self.d[start:start + size])
        u32 = lambda p: struct.unpack_from("<I", b, p)[0]
        i32 = lambda p: struct.unpack_from("<i", b, p)[0]
        first, count = i32(0), u32(4)
        out = []
        for s in range(count):
            p = first + s * 32
            clamp = bool(b[p + 4])
            frames_at, n = p + 8 + i32(p + 8), u32(p + 12)
            frames = []
            for f in range(n):
                q = frames_at + f * 12
                shown = struct.unpack_from("<f", b, q)[0]
                images_at, images = q + 4 + i32(q + 4), u32(q + 8)
                empty = (0.0, 0.0, 0.0, 0.0)
                art = struct.unpack_from("<4f", b, images_at) if images else empty
                cell = struct.unpack_from("<4f", b, images_at + 16) if images else empty
                frames.append((shown, cell, art))
            out.append((frames, clamp))
        return out

    def dds(self, m=0):
        """DDS (DX10 header) for mip m. Cubemaps as 6-face DDS, arrays with arraySize."""
        w, h, d = self.mip_dims(m)
        data = self.read_mip(m)
        if not self.supported:
            raise TextureError(f"texture format {self.fmt} not supported")
        dx = DXGI[self.fmt]
        flags = 0x1 | 0x2 | 0x4 | 0x1000 | 0x80000
        pitch = len(data) // max(1, d)
        caps = 0x1000
        caps2 = 0
        misc = 0
        arr = 1
        if self.flags & CUBE:
            caps |= 0x8
            caps2 = 0xFE00
            misc = 0x4
            arr = d // 6
        elif d > 1:
            arr = d
        pf = struct.pack("<II4sIIIII", 32, 0x4, b"DX10", 0, 0, 0, 0, 0)
        hdr = struct.pack("<4sIIIIIII", b"DDS ", 124, flags, h, w, pitch, 0, 1) + b"\0" * 44 + pf
        hdr += struct.pack("<IIIII", caps, caps2, 0, 0, 0)
        dx10 = struct.pack("<IIIII", dx, 3, misc, arr, 0)
        return hdr + dx10 + data
