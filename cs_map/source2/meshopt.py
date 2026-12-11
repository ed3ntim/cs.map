# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 AND MIT
# Copyright (c) 2026 ed3n
# Port of the meshoptimizer vertex/index codec (MIT) via ValveResourceFormat
# (MIT), see THIRD_PARTY.md.
"""meshoptimizer vertex and index buffer decoders.

Vertex codec: the variable-length group scan runs in Python, the value
unpacking and the delta / xor reconstruction run in numpy over the whole
buffer. Index codec: sequential (edge and vertex FIFOs), pure Python.
"""

import numpy as np


class MeshoptError(ValueError):
    pass


# ---------------------------------------------------------------- index codec

def _decode_index(count, isize, buf):
    if buf[0] & 0xF0 != 0xE0:
        raise MeshoptError("bad index header")
    ver = buf[0] & 15
    tri = count // 3
    code = buf[1:1 + tri]
    data = buf[1 + tri:]
    safe_end = len(data) - 16
    aux = data[safe_end:]
    ef_a = [0] * 16; ef_b = [0] * 16; eo = 0
    vf = [0] * 16; vo = 0
    nxt = 0; last = 0; pos = 0
    fecmax = 13 if ver >= 1 else 15
    out = [0] * (tri * 3); w = 0

    def vbyte():
        nonlocal pos
        lead = data[pos]; pos += 1
        if lead < 128:
            return lead
        r = lead & 127; sh = 7
        for _ in range(4):
            g = data[pos]; pos += 1
            r |= (g & 127) << sh; sh += 7
            if g < 128:
                break
        return r

    def dindex(lst):
        v = vbyte()
        d = (v >> 1) ^ (-(v & 1))
        return (lst + d) & 0xFFFFFFFF

    for ct in code:
        if ct < 0xF0:
            fe = ct >> 4
            i = (eo - 1 - fe) & 15
            a = ef_a[i]; b = ef_b[i]
            fec = ct & 15
            if fec < fecmax:
                cf = vf[(vo - 1 - fec) & 15]
                if fec == 0:
                    c = nxt; nxt += 1
                    vf[vo] = c; vo = (vo + 1) & 15
                else:
                    c = cf
                    vf[vo] = c
            else:
                if fec != 15:
                    c = (last + fec * 2 - 27) & 0xFFFFFFFF
                else:
                    c = dindex(last)
                last = c
                vf[vo] = c; vo = (vo + 1) & 15
            ef_a[eo] = c; ef_b[eo] = b; eo = (eo + 1) & 15
            ef_a[eo] = a; ef_b[eo] = c; eo = (eo + 1) & 15
            out[w] = a; out[w + 1] = b; out[w + 2] = c; w += 3
        elif ct < 0xFE:
            ca = aux[ct & 15]
            feb = ca >> 4; fec = ca & 15
            a = nxt; nxt += 1
            bf = vf[(vo - feb) & 15]
            if feb == 0:
                b = nxt; nxt += 1
            else:
                b = bf
            cf = vf[(vo - fec) & 15]
            if fec == 0:
                c = nxt; nxt += 1
            else:
                c = cf
            out[w] = a; out[w + 1] = b; out[w + 2] = c; w += 3
            vf[vo] = a; vo = (vo + 1) & 15
            vf[vo] = b; vo = (vo + (1 if feb == 0 else 0)) & 15
            vf[vo] = c; vo = (vo + (1 if fec == 0 else 0)) & 15
            ef_a[eo] = b; ef_b[eo] = a; eo = (eo + 1) & 15
            ef_a[eo] = c; ef_b[eo] = b; eo = (eo + 1) & 15
            ef_a[eo] = a; ef_b[eo] = c; eo = (eo + 1) & 15
        else:
            ca = data[pos]; pos += 1
            fea = 0 if ct == 0xFE else 15
            feb = ca >> 4; fec = ca & 15
            if ca == 0:
                nxt = 0
            if fea == 0:
                a = nxt; nxt += 1
            else:
                a = 0
            if feb == 0:
                b = nxt; nxt += 1
            else:
                b = vf[(vo - feb) & 15]
            if fec == 0:
                c = nxt; nxt += 1
            else:
                c = vf[(vo - fec) & 15]
            if fea == 15:
                last = a = dindex(last)
            if feb == 15:
                last = b = dindex(last)
            if fec == 15:
                last = c = dindex(last)
            out[w] = a; out[w + 1] = b; out[w + 2] = c; w += 3
            vf[vo] = a; vo = (vo + 1) & 15
            vf[vo] = b; vo = (vo + (1 if feb in (0, 15) else 0)) & 15
            vf[vo] = c; vo = (vo + (1 if fec in (0, 15) else 0)) & 15
            ef_a[eo] = b; ef_b[eo] = a; eo = (eo + 1) & 15
            ef_a[eo] = c; ef_b[eo] = b; eo = (eo + 1) & 15
            ef_a[eo] = a; ef_b[eo] = c; eo = (eo + 1) & 15
    if pos != safe_end:
        raise MeshoptError("index data malformed")
    return np.array(out, dtype=np.uint32)


# ---------------------------------------------------------------- vertex codec

BLOCK_BYTES = 8192
BLOCK_MAX = 256
GROUP = 16
BITS_V0 = (0, 2, 4, 8)
BITS_V1 = (0, 1, 2, 4, 8)


def _block_size(vsize):
    r = (BLOCK_BYTES // vsize) & ~(GROUP - 1)
    return min(r, BLOCK_MAX)


# number of sentinel fields per header byte, per bit width
_SENT = {}
for _b in (1, 2, 4):
    _m = (1 << _b) - 1
    _SENT[_b] = [sum(1 for s in range(0, 8, _b) if (v >> s) & _m == _m) for v in range(256)]
_HDR = {1: 2, 2: 4, 4: 8}

# unpack tables: byte -> fields (in decode order)
_UNPACK = {}
for _b in (1, 2, 4):
    per = 8 // _b
    t = np.zeros((256, per), np.uint8)
    for v in range(256):
        for i in range(per):
            if _b == 1:
                t[v, i] = (v >> i) & 1          # LSB first (bit reversed)
            else:
                t[v, i] = (v >> (8 - _b * (i + 1))) & ((1 << _b) - 1)  # MSB first
    _UNPACK[_b] = t


def _decode_vertex(count, vsize, buf):
    """Hybrid decoder: Python scan of group sizes, numpy for values and deltas."""
    if buf[0] & 0xF0 != 0xA0:
        raise MeshoptError("bad vertex header")
    ver = buf[0] & 15
    data = memoryview(buf)
    tail = vsize + (0 if ver == 0 else vsize // 4)
    tailmin = 32 if ver == 0 else 24
    tailpad = max(tail, tailmin)
    lastv = np.frombuffer(bytes(buf[len(buf) - tail:len(buf) - tail + vsize]), np.uint8)
    channels = bytes(buf[len(buf) - tail + vsize:len(buf) - tail + vsize + vsize // 4]) if ver else bytes(vsize // 4)
    bsize = _block_size(vsize)
    raw = np.frombuffer(bytes(buf), np.uint8)
    cols = np.zeros((vsize, count), np.uint8)       # transposed delta-encoded bytes
    # group descriptors per bit width: (src_header_pos, src_exc_pos, col, dst_vertex)
    groups = {1: [], 2: [], 4: [], 8: []}
    literals = []  # (src, col, dst, n)
    sent = _SENT; hdrsz = _HDR
    pos = 1
    voff = 0
    bits_tab_v0 = BITS_V0
    while voff < count:
        n = min(bsize, count - voff)
        nal = (n + 15) & ~15
        ngroups = nal // 16
        hsize = (ngroups + 3) // 4
        if ver:
            control = buf[pos:pos + vsize // 4]; pos += vsize // 4
        for k in range(0, vsize, 4):
            cb = control[k // 4] if ver else 0
            for j in range(4):
                ctrl = (cb >> (j * 2)) & 3
                col = k + j
                if ctrl == 3:
                    literals.append((pos, col, voff, n)); pos += n
                    continue
                if ctrl == 2:
                    continue
                bits_tab = bits_tab_v0 if ver == 0 else BITS_V1[ctrl:]
                hdr = pos; pos += hsize
                for g in range(ngroups):
                    bk = bits_tab[(buf[hdr + (g >> 2)] >> ((g & 3) * 2)) & 3]
                    if bk == 0:
                        continue
                    dst = voff + g * 16
                    if bk == 8:
                        groups[8].append((pos, 0, col, dst)); pos += 16
                    else:
                        hs = hdrsz[bk]; st = sent[bk]
                        s = 0
                        for q in range(pos, pos + hs):
                            s += st[buf[q]]
                        groups[bk].append((pos, pos + hs, col, dst))
                        pos += hs + s
        voff += n
    if len(buf) - pos != tailpad:
        raise MeshoptError("tail size mismatch %d vs %d" % (len(buf) - pos, tailpad))

    flat = cols.reshape(-1)
    lane16 = np.arange(16)
    for bk, lst in groups.items():
        if not lst:
            continue
        a = np.array(lst, np.int64)
        src, exc, col, dst = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
        if bk == 8:
            vals = raw[src[:, None] + lane16[None, :]]
        else:
            hs = _HDR[bk]
            hb = raw[src[:, None] + np.arange(hs)[None, :]]           # (G, hs)
            vals = _UNPACK[bk][hb].reshape(len(a), 16)                 # (G, 16)
            mx = (1 << bk) - 1
            mask = vals == mx
            idx = np.cumsum(mask, axis=1) - 1
            ev = raw[np.minimum(exc[:, None] + idx, len(raw) - 1)]
            vals = np.where(mask, ev, vals)
        vidx = dst[:, None] + lane16[None, :]
        ok = vidx < count
        tgt = (col[:, None] * count + vidx)[ok]
        flat[tgt] = vals[ok]
    for src, col, dst, n in literals:
        cols[col, dst:dst + n] = raw[src:src + n]

    out = np.empty((count, vsize), np.uint8)
    for k in range(0, vsize, 4):
        ch = channels[k // 4] if ver else 0
        t = ch & 3
        if t == 0:
            v = cols[k:k + 4].astype(np.int32)
            v = ((-(v & 1)) ^ (v >> 1)) & 0xFF
            v[:, 0] += lastv[k:k + 4]
            out[:, k:k + 4] = (np.cumsum(v, axis=1) & 0xFF).T.astype(np.uint8)
        elif t == 1:
            c = cols[k:k + 4].astype(np.uint32)
            for h in (0, 2):
                u = c[h] | (c[h + 1] << 8)
                u = ((0 - (u & 1)) ^ (u >> 1)) & 0xFFFF
                u = u.astype(np.int64)
                u[0] += int(lastv[k + h]) | (int(lastv[k + h + 1]) << 8)
                r = (np.cumsum(u) & 0xFFFF).astype(np.uint16)
                out[:, k + h] = (r & 0xFF).astype(np.uint8)
                out[:, k + h + 1] = (r >> 8).astype(np.uint8)
        elif t == 2:
            c = cols[k:k + 4].astype(np.uint32)
            u = c[0] | (c[1] << 8) | (c[2] << 16) | (c[3] << 24)
            rot = (32 - (ch >> 4)) & 31
            if rot:
                u = ((u << rot) | (u >> (32 - rot))) & 0xFFFFFFFF
            u = u.astype(np.uint32)
            p0 = np.uint32(int(lastv[k]) | (int(lastv[k + 1]) << 8) | (int(lastv[k + 2]) << 16) | (int(lastv[k + 3]) << 24))
            u[0] ^= p0
            r = np.bitwise_xor.accumulate(u)
            out[:, k:k + 4] = r.view(np.uint8).reshape(count, 4)
        else:
            raise MeshoptError("bad channel")
    return out.reshape(-1).tobytes()


def decode_index(count, index_size, buf):
    """Decode a meshopt index buffer to a uint32 array of ``count`` indices."""
    if count % 3:
        raise MeshoptError("index count is not a multiple of 3")
    try:
        return _decode_index(count, index_size, buf)
    except IndexError:
        raise MeshoptError("truncated index buffer") from None


def decode_vertex(count, vertex_size, buf):
    """Decode a meshopt vertex buffer to ``count * vertex_size`` bytes."""
    if vertex_size <= 0 or vertex_size > 256 or vertex_size % 4:
        raise MeshoptError(f"bad vertex size {vertex_size}")
    if count == 0:
        return b""
    try:
        return _decode_vertex(count, vertex_size, buf)
    except IndexError:
        raise MeshoptError("truncated vertex buffer") from None
