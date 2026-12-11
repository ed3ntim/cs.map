# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Map sounds: vsnd unpacking, sound events, speakers over the timeline."""

import os
import struct
import tempfile
import unittest
import wave

import aud
import bpy

import kv3_writer
from cs_map import utils
from cs_map.importer import sounds
from cs_map.importer.scene import MapImporter
from cs_map.source2 import sound
from cs_map.source2.resource import Resource

PCM = struct.pack("<8h", 0, 1000, 2000, 1000, 0, -1000, -2000, -1000)


def vsnd_v5(fmt="PCM16", loop=-1, stream=PCM):
    ctrl = {"_class": "CVoiceContainerDefault",
            "m_vSound": {"m_nRate": 22050, "m_nFormat": fmt, "m_nChannels": 1, "m_nLoopStart": loop,
                         "m_nSampleCount": 8, "m_flDuration": 8 / 22050, "m_nStreamingSize": len(stream)}}
    data = kv3_writer.resource([("RED2", kv3_writer.write({})), ("DATA", b""), ("CTRL", kv3_writer.write(ctrl))])
    return Resource(data + stream, "test.vsnd")


def vsnd_v4(kind=0, loop=3, stream=PCM):
    block = struct.pack("<HBBiIfIIiI", 11025, kind, 2, loop, 4, 4 / 11025, 0, 0, 0, len(stream)) + bytes(16)
    data = bytearray(kv3_writer.resource([("RED2", kv3_writer.write({})), ("DATA", block)]))
    struct.pack_into("<H", data, 6, 4)          # resource version 4: binary DATA block
    return Resource(bytes(data) + stream, "test.vsnd")


class TestVsnd(unittest.TestCase):
    def test_ctrl_pcm_to_wav(self):
        s = sound.from_resource(vsnd_v5())
        self.assertEqual((s.format, s.rate, s.channels, s.loops), ("PCM16", 22050, 1, False))
        self.assertEqual(s.stream, PCM)
        path = os.path.join(tempfile.mkdtemp(), "t.wav")
        with open(path, "wb") as fh:
            fh.write(s.file_bytes())
        with wave.open(path) as w:
            self.assertEqual((w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()), (22050, 1, 2, 8))
            self.assertEqual(w.readframes(8), PCM)

    def test_mp3_as_is(self):
        s = sound.from_resource(vsnd_v5("MP3", loop=0, stream=b"\xff\xfb\x90d" + bytes(60)))
        self.assertTrue(s.loops)
        self.assertEqual(s.extension, ".mp3")
        self.assertEqual(s.file_bytes(), b"\xff\xfb\x90d" + bytes(60))

    def test_binary_v4(self):
        s = sound.from_resource(vsnd_v4())
        self.assertEqual((s.format, s.rate, s.channels, s.loop_start, s.samples), ("PCM16", 11025, 2, 3, 4))
        self.assertEqual(s.stream, PCM)
        with self.assertRaises(sound.SoundError):
            sound.from_resource(vsnd_v4(kind=9))


EVENTS = {
    "map.zone": {"type": "csgo_mega", "volume": 0.5, "soundevent_01": ["map.zone.bed", "Map.Zone.Birds", "nope"]},
    "map.zone.bed": {"vsnd_files_track_01": ["sounds/bed.vsnd"],
                     "distance_volume_mapping_curve": [[0.0, 1.0], [300.0, 1.0]]},
    "map.zone.birds": {"vsnd_files_track_01": ["sounds/b1.vsnd", "sounds/b2.vsnd"], "volume": 0.4,
                       "enable_retrigger": True, "retrigger_interval_min": 2.0, "retrigger_interval_max": 4.0,
                       "position": [10.0, 20.0, 30.0],
                       "distance_volume_mapping_curve": [[0.0, 1.0], [500.0, 0.2], [800.0, 0.0], [900.0, 0.0]]},
}


class TestEvents(unittest.TestCase):
    def test_voices(self):
        vs = sound.voices(EVENTS, "Map.Zone")
        self.assertEqual([v.event for v in vs], ["map.zone.bed", "Map.Zone.Birds"])
        bed, birds = vs
        self.assertAlmostEqual(bed.volume, 0.5)
        self.assertIsNone(bed.reach)
        self.assertIsNone(bed.position)
        self.assertAlmostEqual(birds.volume, 0.2)
        self.assertEqual(birds.position, (10.0, 20.0, 30.0))
        self.assertEqual(birds.reach, 800.0)
        self.assertEqual(birds.retrigger, (2.0, 4.0))
        self.assertEqual(sound.voices(EVENTS, "unknown"), [])

    def test_volume_random(self):
        v = sound.voices({"a": {"vsnd_files_track_01": ["x"], "volume_random_min": -0.9,
                                "volume_random_max": -0.7}}, "a")[0]
        self.assertAlmostEqual(v.volume, 0.2)

    def test_places_merge_one_event(self):
        ents = [{"classname": "env_soundscape", "soundevent": "map.zone", "origin": [0, 0, 0], "radius": 100},
                {"classname": "env_soundscape", "soundevent": "Map.Zone", "origin": [400, 0, 0], "radius": 100},
                {"classname": "env_soundscape", "soundevent": "map.other", "origin": [0, 0, 0],
                 "StartDisabled": True},
                {"classname": "ambient_generic", "message": "map.bell", "spawnflags": 48, "origin": [0, 0, 0]},
                {"classname": "ambient_generic", "message": "map.radio", "spawnflags": 0, "origin": [5, 0, 0]}]
        got = {name.lower(): (at, reach) for name, at, reach in sounds.places(ents)}
        self.assertEqual(set(got), {"map.zone", "map.radio"})
        self.assertEqual(got["map.zone"], ((200.0, 0.0, 0.0), 300.0))

    def test_play_times(self):
        import random
        loop = sound.Sound("MP3", 44100, 1, 0, 0, 10.0, b"")
        once = sound.Sound("MP3", 44100, 1, -1, 0, 10.0, b"")
        bed = sound.Voice("x", ["a"])
        self.assertEqual(sounds.play_times(loop, bed, 35.0, random.Random(1)), [0.0, 10.0, 20.0, 30.0])
        self.assertEqual(sounds.play_times(once, bed, 35.0, random.Random(1)), [0.0])
        t = sounds.play_times(once, sound.Voice("x", ["a"], retrigger=(2.0, 4.0)), 60.0, random.Random(1))
        gaps = [b - a for a, b in zip(t, t[1:])]
        self.assertTrue(all(2.0 <= g <= 4.0 for g in gaps))
        self.assertLess(t[-1], 60.0)


class TestSpeakers(unittest.TestCase):
    """build() with a fixed event table and generated sounds."""

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.wavs = {}
        for name, n in (("sounds/bed.vsnd", 22050), ("sounds/b1.vsnd", 2205), ("sounds/b2.vsnd", 2205)):
            path = os.path.join(self.dir, os.path.basename(name) + ".wav")
            with wave.open(path, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(22050)
                w.writeframes(bytes(2 * n))
            loops = name.endswith("bed.vsnd")
            self.wavs[name] = (path, sound.Sound("PCM16", 22050, 1, 0 if loops else -1, n, n / 22050, b""))
        self.game = object()
        sounds._events[(id(self.game), "m")] = EVENTS
        self._file = sounds.sound_file
        sounds.sound_file = lambda game, f, map_name="": self.wavs[f]
        self.col = bpy.data.collections.new("sound test")
        bpy.context.scene.collection.children.link(self.col)

    def tearDown(self):
        sounds.sound_file = self._file
        sounds._events.pop((id(self.game), "m"), None)
        for o in list(self.col.objects):
            data = o.data
            bpy.data.objects.remove(o)
            bpy.data.speakers.remove(data)
        bpy.data.collections.remove(self.col)

    def test_speakers(self):
        ents = [{"classname": "env_soundscape", "soundevent": "map.zone", "origin": [100, 0, 0], "radius": 200}]
        errors = []
        objs = sounds.build(self.game, "m", ents, 0.01, self.col, bpy.context.scene, errors=errors)
        self.assertEqual(errors, [])
        self.assertEqual(len(objs), 2)
        by = {o["cs_map_sound"].lower(): o for o in objs}
        bed, birds = by["map.zone.bed"], by["map.zone.birds"]
        self.assertEqual(tuple(round(c, 3) for c in bed.location), (1.0, 0.0, 0.0))
        self.assertAlmostEqual(bed.data.distance_reference, 2.0)
        self.assertEqual(tuple(round(c, 3) for c in birds.location), (0.1, 0.2, 0.3))
        self.assertAlmostEqual(birds.data.distance_max, 8.0)
        self.assertAlmostEqual(birds.data.volume, 0.2)
        for o in objs:
            strips = o.animation_data.nla_tracks[0].strips
            self.assertEqual([s.frame_start for s in strips], [1.0])
            # one track covering the timeline (loops one after another)
            track = aud.Sound(bpy.path.abspath(o.data.sound.filepath))
            self.assertAlmostEqual(track.length / track.specs[0], sounds.MIN_SECONDS, delta=0.1)
        self.assertNotIn("Speaker", [o.name for o in bpy.data.objects])     # the template is gone


class TestTrainSounds(unittest.TestCase):
    def test_train(self):
        g = utils.open_game()
        if g is None or "de_train" not in g.maps():
            self.skipTest("de_train not installed")
        from cs_map.source2 import entities, world
        w, _ = world.world_placements(g, "de_train")
        ents = entities.entities(g, "de_train", w)
        places = sounds.places(ents)
        self.assertGreater(len(places), 5)
        table = sounds.event_table(g, "de_train")
        self.assertTrue(all(sound.voices(table, name) for name, _at, _r in places))
        self.assertFalse(MapImporter(g, "de_train").sounds)          # off unless asked


if __name__ == "__main__":
    unittest.main()
