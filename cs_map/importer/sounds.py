# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""The map's sounds as speakers: soundscapes (``env_soundscape``), ambient
sounds (``ambient_generic``) and sound event points that start with the
map. Each layer of a sound event becomes one speaker that plays over the
timeline: loops strip after strip, retriggered sounds at random times,
anything else once at the start. Each speaker plays one track mixed
from these (Blender's sound strips cannot repeat). The audio is unpacked
from the game into the cache, never shipped.

In the game only the soundscape the player stands in plays; here all of
them play at once, each fading with distance from its place (the
soundscape radius as reference distance), so the camera hears the near
ones."""

import hashlib
import os
import random

import bpy
import numpy as np

from .. import utils
from ..source2 import sound

MIN_SECONDS = 60.0          # the timeline the speakers cover at least
RATE = 44100
DEFAULT_REFERENCE = 64.0    # game units, full volume up to here
_events = {}                # game root -> {name: event}


def is_sound(ent):
    cls = ent.get("classname")
    if cls == "env_soundscape":
        return bool(ent.get("soundevent")) and ent.get("enablesoundevent", True) and not ent.get("StartDisabled")
    if cls == "ambient_generic":
        # 16: starts silent (played by map logic)
        return bool(ent.get("message")) and not int(ent.get("spawnflags", 0)) & 16
    if cls in ("snd_event_point", "point_soundevent"):
        return bool(ent.get("soundName")) and bool(ent.get("startOnSpawn"))
    return False


def event_name(ent):
    return str(ent.get("soundevent") or ent.get("message") or ent.get("soundName") or "")


def event_table(game, map_name=""):
    """All sound events of the game and the map, by name."""
    key = (id(game), map_name)
    if key not in _events:
        table = {}
        vpks = [(game.pak, "")] + ([(game.map_vpk(map_name), map_name)] if map_name else [])
        for vpk, origin in vpks:
            if vpk is None:
                continue
            for path in vpk.files(suffix=".vsndevts_c"):
                try:
                    data = game.resource(path[:-2], origin).kv("DATA")
                except Exception:   # noqa: BLE001 - one broken file must not stop the rest
                    continue
                table.update({k.lower(): v for k, v in data.items() if isinstance(v, dict)})
        _events[key] = table
    return _events[key]


def sound_file(game, vsnd, map_name=""):
    """Unpack a vsnd into the cache (once) and return (path, Sound info)."""
    res = game.resource(vsnd, map_name)
    snd = sound.from_resource(res)
    digest = hashlib.sha1(f"{game.origin(vsnd, map_name)}:{vsnd}".encode()).hexdigest()[:10]
    folder = os.path.join(utils.cache_dir(), "sounds", digest[:2])
    os.makedirs(folder, exist_ok=True)
    base = os.path.basename(vsnd).rsplit(".", 1)[0][:60]
    path = os.path.join(folder, f"{base}_{digest}{snd.extension}")
    if not os.path.isfile(path):
        tmp = path + ".tmp"
        with open(tmp, "wb") as fh:
            fh.write(snd.file_bytes())
        os.replace(tmp, path)
    return path, snd


def places(ents, near=None):
    """Where the sound entities play, as [(event, origin, reference)] in
    game units. Entities of one event (a soundscape used in several
    spots) become one place: their centre, heard as far as the farthest
    of them reaches."""
    groups = {}
    for ent in ents:
        if not is_sound(ent):
            continue
        origin = np.array([float(c) for c in (ent.get("origin") or (0, 0, 0))])
        if near is not None and not near(list(origin)):
            continue
        reference = float(ent.get("radius", 0) or 0) or DEFAULT_REFERENCE
        groups.setdefault(event_name(ent).lower(), (event_name(ent), []))[1].append((origin, reference))
    out = []
    for name, members in groups.values():
        centre = np.mean([o for o, _r in members], axis=0)
        reach = max(float(np.linalg.norm(o - centre)) + r for o, r in members)
        out.append((name, tuple(float(c) for c in centre), reach))
    return out


def play_times(snd, voice, seconds, rng):
    """Start times (seconds) of one voice over ``seconds``."""
    if voice.retrigger is not None:
        lo, hi = voice.retrigger
        lo, hi = max(lo, 0.1), max(hi, lo, 0.1)
        t, out = rng.uniform(0.0, hi), []
        while t < seconds:
            out.append(t)
            t += rng.uniform(lo, hi)
        return out
    if snd.loops and snd.duration > 0.05:
        return [float(t) for t in np.arange(0.0, seconds, snd.duration)]
    return [0.0]


def track_file(key, plays, seconds, pitch=1.0):
    """One mono audio file of ``seconds`` with the sounds ``plays``
    [(start, file)] mixed in, cached under ``key``: what the speaker plays
    (Blender plays speakers in mono anyway, placed in space)."""
    digest = hashlib.sha1(repr((key, plays, seconds, pitch)).encode()).hexdigest()[:12]
    folder = os.path.join(utils.cache_dir(), "sounds", "tracks")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{digest}.ogg")
    if not os.path.isfile(path):
        import aud
        mix = aud.Sound.silence(RATE).limit(0.0, seconds)
        cache = {}
        for t, f in plays:
            if f not in cache:
                one = aud.Sound(f)
                if pitch != 1.0:            # changes the rate: before resampling
                    one = one.pitch(pitch)
                cache[f] = one.resample(RATE, False).rechannel(1).cache()
            mix = mix.mix(cache[f].delay(t))
        tmp = path + ".tmp.ogg"
        mix.limit(0.0, seconds).write(tmp, rate=RATE, channels=aud.CHANNELS_MONO, container=aud.CONTAINER_OGG,
                                      codec=aud.CODEC_VORBIS, bitrate=64000)
        os.replace(tmp, path)
    return path


def _template(collection):
    """A speaker with its sound strip at frame 1: copies of it play their
    own sound from there (strips can only be made by the operator)."""
    with bpy.context.temp_override(collection=collection):
        bpy.ops.object.speaker_add(location=(0.0, 0.0, 0.0))
    obj = bpy.context.view_layer.objects.active
    for strip in obj.animation_data.nla_tracks[0].strips:
        strip.frame_start = 1.0
    return obj


def build(game, map_name, ents, scale, collection, scene, near=None, errors=None):
    """Speakers for the sounds of ``ents``. Returns the speaker objects."""
    errors = errors if errors is not None else []
    events = event_table(game, map_name)
    fps = scene.render.fps / scene.render.fps_base
    seconds = max((scene.frame_end - scene.frame_start + 1) / fps, MIN_SECONDS)
    unpacked, done, out = {}, set(), []
    template = None
    try:
        for name, origin, reference in places(ents, near):
            found = sound.voices(events, name)
            if not found and name.lower() not in events:
                errors.append(("sound", f"unknown sound event {name}"))
            for v in found:
                at = v.position or tuple(origin)
                key = (v.event.lower(), tuple(round(c, 1) for c in at))
                if key in done:
                    continue
                done.add(key)
                files = []
                for f in v.files:
                    if f not in unpacked:
                        try:
                            unpacked[f] = sound_file(game, f, map_name)
                        except Exception as exc:  # noqa: BLE001
                            errors.append(("sound", f"{f}: {exc}"))
                            unpacked[f] = None
                    if unpacked[f] is not None:
                        files.append(unpacked[f])
                if not files:
                    continue
                rng = random.Random(repr(key))
                plays = [(t, files[rng.randrange(len(files))][0]) for t in
                         play_times(files[0][1], v, seconds, rng)]
                track = track_file(key, plays, seconds, v.pitch)
                if template is None:
                    template = _template(collection)
                obj = template.copy()
                obj.name = f"Sound {v.event}"[:63]
                obj.data = bpy.data.speakers.new(obj.name)
                obj.data.sound = bpy.data.sounds.load(track, check_existing=True)
                obj.data.volume = min(v.volume, 1.0)
                ref = reference if v.position is None else DEFAULT_REFERENCE
                obj.data.distance_reference = max(ref * scale, 0.01)
                if v.reach is not None:
                    obj.data.distance_max = max(v.reach * scale, obj.data.distance_reference)
                obj.location = [c * scale for c in at]
                obj["cs_map_sound"] = v.event
                collection.objects.link(obj)
                out.append(obj)
    finally:
        if template is not None:
            data = template.data
            bpy.data.objects.remove(template)
            bpy.data.speakers.remove(data)
    return out
