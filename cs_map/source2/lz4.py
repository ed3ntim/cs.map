# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""LZ4 block decoder in pure Python (no frame format, no checksums)."""


class LZ4Error(ValueError):
    pass


def decode_block(src, out=None, pos=0, end=None):
    """Decode the LZ4 block ``src[pos:end]`` and append it to ``out``.

    ``out`` (bytearray) doubles as the history window, so consecutive
    chained blocks can be decoded by passing the same ``out``.
    Returns ``out``.
    """
    if out is None:
        out = bytearray()
    if end is None:
        end = len(src)
    try:
        while pos < end:
            token = src[pos]
            pos += 1
            lit = token >> 4
            if lit == 15:
                while True:
                    b = src[pos]
                    pos += 1
                    lit += b
                    if b != 255:
                        break
            if lit:
                out += src[pos:pos + lit]
                pos += lit
            if pos >= end:
                break
            off = src[pos] | (src[pos + 1] << 8)
            pos += 2
            ml = token & 15
            if ml == 15:
                while True:
                    b = src[pos]
                    pos += 1
                    ml += b
                    if b != 255:
                        break
            ml += 4
            start = len(out) - off
            if off == 0 or start < 0:
                raise LZ4Error("match offset out of range")
            if off >= ml:
                out += out[start:start + ml]
            else:
                pattern = bytes(out[start:])
                out += (pattern * (ml // off + 1))[:ml]
    except IndexError:
        raise LZ4Error("truncated LZ4 block") from None
    return out
