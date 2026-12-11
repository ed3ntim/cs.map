# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 AND MIT
# Copyright (c) 2026 ed3n
# Layout after ValveResourceFormat Sound.cs (MIT), see THIRD_PARTY.md.
"""Sounds (vsnd) and sound events (vsndevts).

A vsnd holds its audio after the resource, as stored: an MP3 stream as
is, PCM and ADPCM without their RIFF header, which is written back here.
Version 5 describes the sound in the CTRL block (KV3), older ones in a
binary DATA block.

Sound events are KV3 tables ``{name: {...}}``. CS2 uses the type
``csgo_mega``: ``vsnd_files_track_01`` (one picked at random),
``soundevent_01`` (child events, soundscapes), ``volume``, ``position``,
``enable_retrigger`` with ``retrigger_interval_min/max`` and the curves
``distance_volume_mapping_curve`` (points ``[distance, volume, ...]``)."""

import struct
from dataclasses import dataclass

PCM16, PCM8, MP3, ADPCM = "PCM16", "PCM8", "MP3", "ADPCM"
_V4 = {0: PCM16, 1: PCM8, 2: MP3, 3: ADPCM}


class SoundError(ValueError):
    pass


@dataclass
class Sound:
    format: str
    rate: int
    channels: int
    loop_start: int          # sample, -1: plays once
    samples: int
    duration: float
    stream: bytes            # audio as stored
    header: bytes = b""      # ADPCM: the WAVEFORMAT of the fmt chunk

    @property
    def loops(self):
        return self.loop_start >= 0

    @property
    def extension(self):
        return ".mp3" if self.format == MP3 else ".wav"

    def file_bytes(self):
        """A playable file: the MP3 stream, or a WAV with its header."""
        if self.format == MP3:
            return self.stream
        if self.format == ADPCM:
            fmt = self.header
        else:
            bits = 8 if self.format == PCM8 else 16
            align = self.channels * bits // 8
            fmt = struct.pack("<HHIIHH", 1, self.channels, self.rate, self.rate * align, align, bits)
        body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(self.stream))
        return b"RIFF" + struct.pack("<I", len(body) + len(self.stream)) + body + self.stream


def _bits(value, offset, count):
    return (value >> offset) & ((1 << count) - 1)


def from_resource(res):
    """Sound of a vsnd resource (:class:`resource.Resource`)."""
    file_size = struct.unpack_from("<I", res.data, 0)[0]
    if res.has("CTRL"):
        s = res.kv("CTRL").get("m_vSound") or {}
        fmt = s.get("m_nFormat")
        if fmt not in (PCM16, PCM8, MP3):
            raise SoundError(f"{res.name}: sound format {fmt} not supported")
        size = int(s.get("m_nStreamingSize", 0))
        return Sound(fmt, int(s.get("m_nRate", 44100)), int(s.get("m_nChannels", 1)), int(s.get("m_nLoopStart", -1)),
                     int(s.get("m_nSampleCount", 0)), float(s.get("m_flDuration", 0.0)),
                     bytes(res.data[file_size:file_size + size]))
    b = res.block("DATA")
    if b is None or b.size < 32:
        raise SoundError(f"{res.name}: no sound data")
    d, p = res.data, b.offset
    if res.version >= 4:
        rate, kind, channels = struct.unpack_from("<HBB", d, p)
        fmt = _V4.get(kind)
        if fmt is None:
            raise SoundError(f"{res.name}: sound format {kind} not supported")
    else:
        info = struct.unpack_from("<I", d, p)[0]
        kind, bits, wave = _bits(info, 0, 2), _bits(info, 2, 5), _bits(info, 12, 2)
        channels, rate = _bits(info, 7, 2), _bits(info, 14, 16)
        if kind == 2:
            fmt = MP3
        elif kind == 1 and wave == 2:
            fmt = ADPCM
        elif kind in (0, 1):
            fmt = PCM8 if kind == 1 and bits == 8 else PCM16
        else:
            raise SoundError(f"{res.name}: sound type {kind} not supported")
    loop_start, samples, duration = struct.unpack_from("<iIf", d, p + 4)
    if res.version < 3 and fmt == MP3:
        loop_start = -1
    head_at = p + 20
    head_offset, head_size, size = struct.unpack_from("<IiI", d, head_at)
    header = bytes(d[head_at + head_offset:head_at + head_offset + head_size]) if head_size > 0 else b""
    return Sound(fmt, rate, channels, loop_start, samples, duration, bytes(d[file_size:file_size + size]), header)


# --- sound events ---------------------------------------------------------

def curve_reach(curve):
    """Distance (game units) where a volume curve falls silent for good,
    None if it never does."""
    if not curve:
        return None
    pts = [(float(p[0]), float(p[1])) for p in curve if len(p) >= 2]
    if not pts or pts[-1][1] > 0.0:
        return None
    last = pts[-1][0]
    for d, v in reversed(pts):
        if v > 0.0:
            break
        last = d
    return last


@dataclass
class Voice:
    """One playing layer of an event: what the game mixes in."""
    event: str
    files: list              # vsnd paths, one picked per play
    volume: float = 1.0
    position: tuple = None   # game units, world; None: where the event plays
    reach: float = None      # silent beyond (game units), None: everywhere
    retrigger: tuple = None  # (min, max) seconds between plays, None: once / loop
    radius: float = 0.0      # random position within this radius
    pitch: float = 1.0


def _volume(ev):
    v = float(ev.get("volume", 1.0))
    lo, hi = ev.get("volume_random_min"), ev.get("volume_random_max")
    if lo is not None or hi is not None:
        v *= 1.0 + (float(lo or 0.0) + float(hi or 0.0)) / 2.0
    return max(v, 0.0)


def voices(events, name, volume=1.0, depth=0):
    """Layers of the event ``name`` in ``events`` ({name: dict}, names in
    lower case: the game ignores the case), child events resolved;
    unknown names give nothing."""
    ev = events.get(name) or events.get(name.lower())
    if not isinstance(ev, dict) or depth > 8:
        return []
    vol = volume * _volume(ev)
    out = []
    files = [str(f) for f in ev.get("vsnd_files_track_01") or [] if f]
    if files:
        pos = ev.get("position")
        if ev.get("position_relative_to_player"):
            pos = None
        retrig = None
        if ev.get("enable_retrigger"):
            retrig = (float(ev.get("retrigger_interval_min", 1.0)), float(ev.get("retrigger_interval_max", 1.0)))
        out.append(Voice(name, files, vol, tuple(float(c) for c in pos) if pos else None,
                         curve_reach(ev.get("distance_volume_mapping_curve")), retrig,
                         float(ev.get("randomize_position_max_radius", 0.0)) if retrig else 0.0,
                         float(ev.get("pitch", 1.0))))
    for child in ev.get("soundevent_01") or []:
        out += voices(events, str(child), vol, depth + 1)
    return out
