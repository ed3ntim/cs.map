# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Entities parented to a model attachment (parentname +
parentAttachmentName): bind pose attachments of a model and the child
transform the game uses."""

import math
import unittest

import numpy as np

from cs_map.source2 import entities as E
from cs_map.source2 import model as M

Q_Z90 = [0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)]     # 90 degrees about +Z (x, y, z, w)


class FakeRes:
    """Model resource with a skeleton and one embedded mesh's attachments."""

    def __init__(self, data, attachments):
        self.blocks = {"CTRL": {"embedded_meshes": [{"m_nDataBlock": "MDAT"}]}, "DATA": data,
                       "MDAT": {"m_attachments": attachments}}

    def has(self, name):
        return name in self.blocks

    def kv(self, name):
        return self.blocks[name]


def skeleton():
    return {"m_modelSkeleton": {
        "m_boneName": ["root", "car"], "m_nParent": [-1, 0],
        "m_bonePosParent": [[0, 0, 0], [0, -100, 0]], "m_boneRotParent": [Q_Z90, [0, 0, 0, 1]]}}


def attachment(name, bone="car", rot=Q_Z90, offset=(0, 0, 0), root=False):
    return {"key": name, "value": {
        "m_name": name, "m_influenceNames": [bone, "", ""], "m_vInfluenceRotations": [rot, [0, 0, 0, 1], [0, 0, 0, 1]],
        "m_vInfluenceOffsets": [list(offset), [0, 0, 0], [0, 0, 0]], "m_influenceWeights": [1.0, 0.0, 0.0],
        "m_bInfluenceRootTransform": [root, False, False], "m_nInfluences": 1, "m_bIgnoreRotation": False}}


class TestModelAttachments(unittest.TestCase):
    def test_bone_chain(self):
        bones = M.bone_matrices(skeleton())
        # child bone -100 on Y of a root turned 90 degrees: +100 on X
        np.testing.assert_allclose(bones["car"][:3, 3], (100, 0, 0), atol=1e-9)

    def test_attachment_on_bone(self):
        a = M.attachments(FakeRes(skeleton(), [attachment("car_01", offset=(0, 0, 5))]))["car_01"]
        np.testing.assert_allclose(a[:3, 3], (100, 0, 5), atol=1e-9)
        # root 90 + attachment 90: facing -X
        np.testing.assert_allclose(a[:3, 0], (-1, 0, 0), atol=1e-9)

    def test_attachment_bones(self):
        res = FakeRes(skeleton(), [attachment("car_01"), attachment("r", root=True)])
        self.assertEqual(M.attachment_bones(res), {"car_01": "car"})

    def test_root_influence(self):
        a = M.attachments(FakeRes(skeleton(), [attachment("r", root=True, rot=[0, 0, 0, 1], offset=(1, 2, 3))]))["r"]
        np.testing.assert_allclose(a, np.array([[1, 0, 0, 1], [0, 1, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1]]), atol=1e-9)


def ents(child_extra=None):
    parent = {"classname": "prop_dynamic", "targetname": "train", "model": "models/train.vmdl",
              "origin": [1000, 50, -10], "angles": [0, 180, 0]}
    child = {"classname": "prop_dynamic", "model": "models/car.vmdl", "parentname": "train",
             "parentAttachmentName": "car_01", "origin": [900, 57, -18], "angles": [0, 180, 0]}
    child.update(child_extra or {})
    return parent, child


def lookup(res):
    table = M.attachments(res)
    return lambda model, name: table.get(name) if model == "models/train.vmdl" else None


class TestAttachToParents(unittest.TestCase):
    res = FakeRes(skeleton(), [attachment("car_01")])

    def test_snaps_onto_the_attachment(self):
        parent, child = ents()
        E.attach_to_parents([parent, child], lookup(self.res))
        # parent yaw 180 x attachment at +100 X facing -X: 900 X facing +X
        np.testing.assert_allclose(child["origin"], (900, 50, -10), atol=1e-6)
        np.testing.assert_allclose(E.transform(child)[:3, 0], (1, 0, 0), atol=1e-6)
        self.assertEqual(child["cs_map_origin"], [900, 57, -18])
        self.assertEqual(child["cs_map_angles"], [0, 180, 0])

    def test_local_offset(self):
        parent, child = ents({"useLocalOffset": True, "origin": [0, 0, 8], "angles": [0, 90, 0]})
        E.attach_to_parents([parent, child], lookup(self.res))
        np.testing.assert_allclose(child["origin"], (900, 50, -2), atol=1e-6)
        np.testing.assert_allclose(E.transform(child)[:3, 0], (0, 1, 0), atol=1e-6)

    def test_unknown_attachment_keeps_the_stored_transform(self):
        parent, child = ents({"parentAttachmentName": "nope"})
        E.attach_to_parents([parent, child], lookup(self.res))
        self.assertEqual(child["origin"], [900, 57, -18])
        self.assertNotIn("cs_map_origin", child)

    def test_without_attachment_name_untouched(self):
        parent, child = ents()
        del child["parentAttachmentName"]
        E.attach_to_parents([parent, child], lookup(self.res))
        self.assertEqual(child["angles"], [0, 180, 0])

    def test_chained_parents(self):
        parent, child = ents()
        child["targetname"] = "car"
        grand = {"classname": "prop_dynamic", "model": "models/x.vmdl", "parentname": "car",
                 "parentAttachmentName": "top", "origin": [0, 0, 0], "angles": [0, 0, 0]}
        car_res = FakeRes({}, [attachment("top", bone="", root=True, rot=[0, 0, 0, 1], offset=(10, 0, 20))])
        car = M.attachments(car_res)
        train = M.attachments(self.res)

        def att(model, name):
            return (train if model == "models/train.vmdl" else car if model == "models/car.vmdl" else {}).get(name)
        E.attach_to_parents([grand, parent, child], att)
        np.testing.assert_allclose(grand["origin"], (910, 50, 10), atol=1e-6)

    def test_plain_child_follows_a_moved_parent(self):
        parent, child = ents()
        child["targetname"] = "car"
        rider = {"classname": "prop_dynamic", "model": "models/x.vmdl", "parentname": "car",
                 "origin": [900, 57, 0], "angles": [0, 180, 0]}
        E.attach_to_parents([rider, parent, child], lookup(self.res))
        # 18 above the stored car, turned with it
        np.testing.assert_allclose(rider["origin"], (900, 50, 8), atol=1e-6)
        np.testing.assert_allclose(E.transform(rider)[:3, 0], (1, 0, 0), atol=1e-6)

    def test_matrix_angles_round_trip(self):
        for ang in ((10, 30, -20), (0, -170, 0), (-45, 90, 5)):
            back = E.matrix_angles(E.angle_matrix(*ang))
            np.testing.assert_allclose(E.angle_matrix(*back), E.angle_matrix(*ang), atol=1e-9)


if __name__ == "__main__":
    unittest.main()
