# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Model animations: decoding and the looping armature action."""

import math
import unittest

import bpy
import numpy as np

from cs_map.importer import animate
from cs_map.source2 import animation, model, world


def pack(q):
    """Compressed quaternion (xyzw) as animation.quaternions reads it."""
    q = np.array(q, float)
    big = int(np.abs(q).argmax())
    order = {3: (0, 1, 2), 2: (3, 0, 1), 1: (2, 3, 0), 0: (1, 2, 3)}[big]   # x, y, z of the left out slot
    flags = {3: (0, 0), 2: (1, 1), 1: (1, 0), 0: (0, 1)}[big]
    words = []
    for k, i in enumerate(order):
        v = int(round(q[i] / animation._SCALE))
        words.append((v if v >= 0 else v + 16384) | (0x4000 if v >= 0 else 0))
    words[0] |= flags[0] << 15
    words[1] |= flags[1] << 15
    words[2] |= (q[big] < 0) << 15
    return words


class FakeRes:
    """A one bone model that turns once around Z in 4 steps."""

    def __init__(self, looping=True):
        quats = np.array([(0, 0, math.sin(a / 2), math.cos(a / 2)) for a in np.arange(5) * math.pi / 2], "<f4")
        seg = np.array([1, 4, 1, 0, 1], "<i2").tobytes() + quats.tobytes()
        self.blocks = {
            "DATA": {"m_modelSkeleton": {"m_boneName": ["spin"], "m_nParent": [-1],
                                         "m_bonePosParent": [[10.0, 0.0, 0.0]], "m_boneRotParent": [[0, 0, 0, 1]]}},
            "AGRP": {"m_decodeKey": {"m_dataChannelArray": [
                {"m_szVariableName": "Angle", "m_szElementNameArray": ["spin"], "m_nElementIndexArray": [1]}]}},
            "ANIM": {"m_decoderArray": [{"m_szName": "X"}, {"m_szName": "CCompressedFullQuaternion"}],
                     "m_segmentArray": [{"m_nLocalChannel": 0, "m_container": seg}],
                     "m_animArray": [{"m_name": "Spin", "fps": 4.0, "m_flags": {"m_bLooping": looping},
                                      "m_pData": {"m_nFrames": 5, "m_frameblockArray": [
                                          {"m_nStartFrame": 0, "m_nEndFrame": 4, "m_segmentIndexArray": [0]}]}}]},
        }

    def has(self, block):
        return block in self.blocks

    def kv(self, block):
        return self.blocks[block]


class TestDecode(unittest.TestCase):
    def test_quaternions_round_trip(self):
        rng = np.random.default_rng(1)
        for _ in range(50):
            q = rng.normal(size=4)
            q /= np.linalg.norm(q)
            got = animation.quaternions([pack(q)])[0]
            np.testing.assert_allclose(abs(got @ q), 1.0, atol=1e-3)
            np.testing.assert_allclose(got, q, atol=1e-3)

    def test_delta_vectors(self):
        data = np.array([1, 2, 3], "<f4").tobytes() + np.array([[0, 0, 0], [0, 0.5, 0]], "<f2").tobytes()
        _kind, v = animation.decode("CCompressedDeltaVector3", data, 1)
        np.testing.assert_allclose(v[:, 0], [[1, 2, 3], [1, 2.5, 3]])

    def test_sequence_turns_around_the_bone(self):
        seq = animation.sequence(FakeRes(), "spin")     # names ignore case
        m = seq.matrices["spin"][1]
        np.testing.assert_allclose(m @ [1, 0, 0, 1], [10, 1, 0, 1], atol=1e-6)
        self.assertIsNone(animation.sequence(FakeRes(), "other"))


class TestSkinWeights(unittest.TestCase):
    def mesh(self, *extra):
        """One triangle; ``extra``: more fields next to the position."""
        data = np.zeros((3, 16), np.uint8)
        data[:, 12] = (2, 1, 0)
        fields = [model.Field("POSITION", 0, model.R32G32B32_FLOAT, 0)]
        fields += [model.Field(s, 0, fmt, 12) for s, fmt in extra]
        vb = model.VertexBuffer(3, 16, data.tobytes(), fields)
        dc = {"m_indexBuffer": {"m_hBuffer": 0}, "m_nStartIndex": 0, "m_nIndexCount": 3,
              "m_vertexBuffers": [{"m_hBuffer": 0}]}
        return model.Mesh("m", 0, [vb], [np.array([0, 1, 2])], {}), dc

    def test_one_bone_per_vertex(self):
        b, w = model.skin_weights(*self.mesh(("BLENDINDICES", model.R8G8B8A8_UINT)))
        self.assertEqual(b[:, 0].tolist(), [2, 1, 0])
        self.assertEqual(w.sum(1).tolist(), [1, 1, 1])

    def test_parts_without_bones_stay(self):
        _b, w = model.skin_weights(*self.mesh())
        self.assertEqual(float(w.max()), 0.0)


class TestIdleAnimation(unittest.TestCase):
    def test_props_and_carriers(self):
        def prop(**kw):
            return {"classname": "prop_dynamic", "model": "a.vmdl", "origin": "0 0 0", "angles": "0 0 0", **kw}
        ents = [prop(IdleAnim="spin"), prop(DefaultAnim="sway", IdleAnim=""), prop(),
                prop(targetname="carrier", StartingAnim="cycle", StartingAnimationLoopMode="ANIM_LOOP_MODE_LOOPING"),
                prop(parentname="carrier,top", parentAttachmentName="car_01")]
        places = world.entity_placements(ents)
        self.assertEqual([(p.animation, p.loop) for p in places],
                         [("spin", False), ("sway", False), ("", False), ("cycle", True), ("", False)])
        self.assertEqual((places[4].props["cs_map_parent"], places[4].props["cs_map_attachment"]),
                         ("carrier", "car_01"))
        self.assertNotIn("cs_map_parent", places[3].props)


class TestAnimate(unittest.TestCase):
    def run_model(self, res):
        me = bpy.data.meshes.new("blade")
        me.from_pydata([(0.11, 0, 0), (0.12, 0, 0), (0.11, 0.01, 0)], [], [(0, 1, 2)])
        obj = bpy.data.objects.new("blade", me)
        bpy.context.scene.collection.objects.link(obj)
        weights = (np.zeros((3, 4), int), np.tile([1.0, 0, 0, 0], (3, 1)))
        animate_weights, animate.model_weights = animate.model_weights, lambda *a: weights
        try:
            return obj, animate.animate(res, [], [(obj, [0])], "Spin", 0.01)
        finally:
            animate.model_weights = animate_weights

    def corner(self, obj, seconds):
        sc = bpy.context.scene
        sc.frame_set(sc.frame_start + round(seconds * sc.render.fps / sc.render.fps_base))
        dg = bpy.context.evaluated_depsgraph_get()
        return np.array(obj.evaluated_get(dg).data.vertices[0].co)

    def test_turns_and_repeats(self):
        obj, arms = self.run_model(FakeRes())
        self.assertEqual(len(arms), 1)
        # the bone sits at x = 0.1, the corner 0.01 from it
        np.testing.assert_allclose(self.corner(obj, 0.0), (0.11, 0, 0), atol=1e-4)
        np.testing.assert_allclose(self.corner(obj, 0.25), (0.1, 0.01, 0), atol=1e-3)
        np.testing.assert_allclose(self.corner(obj, 3.5), (0.09, 0, 0), atol=1e-3)

    def test_only_loops_move(self):
        obj, arms = self.run_model(FakeRes(looping=False))
        self.assertEqual(arms, [])
        self.assertFalse(obj.modifiers)

    def test_entity_loops_a_one_shot(self):
        me = bpy.data.meshes.new("blade")
        me.from_pydata([(0.11, 0, 0), (0.12, 0, 0), (0.11, 0.01, 0)], [], [(0, 1, 2)])
        obj = bpy.data.objects.new("blade", me)
        bpy.context.scene.collection.objects.link(obj)
        weights = (np.zeros((3, 4), int), np.tile([1.0, 0, 0, 0], (3, 1)))
        keep, animate.model_weights = animate.model_weights, lambda *a: weights
        try:
            arms = animate.animate(FakeRes(looping=False), [], [(obj, [0])], "Spin", 0.01, loop=True)
        finally:
            animate.model_weights = keep
        self.assertEqual(len(arms), 1)

    def test_child_follows_the_bone(self):
        obj, arms = self.run_model(FakeRes())
        obj.location = (5, 0, 0)        # the carrier somewhere in the map
        bpy.context.view_layer.update()
        child = bpy.data.objects.new("car", None)
        bpy.context.scene.collection.objects.link(child)
        child.location = (5.11, 0, 0.2)     # 0.01 beside the bone head (x = 0.1) at rest
        self.assertIsNotNone(animate.follow(child, arms[0], "spin"))
        self.assertIsNone(animate.follow(child, arms[0], "missing"))
        sc = bpy.context.scene
        fps = sc.render.fps / sc.render.fps_base
        for seconds, want in ((0.0, (5.11, 0, 0.2)), (0.25, (5.1, 0.01, 0.2)), (0.5, (5.09, 0, 0.2))):
            sc.frame_set(sc.frame_start + round(seconds * fps))
            np.testing.assert_allclose(child.matrix_world.translation, want, atol=1e-3)


if __name__ == "__main__":
    unittest.main()
