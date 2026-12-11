# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Draw call tint (m_vTintColor): yellow mesh overlays of de_nuke."""

import unittest

import bpy
import numpy as np

from cs_map import utils
from cs_map.importer import materials
from cs_map.importer import mesh as meshes
from cs_map.source2 import model


def tri(tint=None):
    pos = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0)], np.float32)
    return model.Part(pos, None, {}, {}, np.array([[0, 1, 2]], np.int32), "m.vmat", tint)


def face_tint(me):
    a = me.attributes["Tint"]
    out = np.empty(len(a.data) * 4, np.float32)
    a.data.foreach_get("color_srgb", out)
    return out.reshape(-1, 4)


class TestDrawCallTint(unittest.TestCase):
    def test_parse(self):
        self.assertIsNone(model.draw_call_tint({}))
        self.assertIsNone(model.draw_call_tint({"m_vTintColor": [1.0, 1.0, 1.0]}))
        self.assertEqual(model.draw_call_tint({"m_vTintColor": [0.85, 0.46, 0.05]}), (0.85, 0.46, 0.05, 1.0))
        self.assertEqual(model.draw_call_tint({"m_vTintColor": [1.0, 1.0, 1.0], "m_flAlpha": 0.5}), (1.0, 1.0, 1.0, 0.5))

    def test_face_tint(self):
        me = meshes.build("tinted", [tri((0.85, 0.46, 0.05, 0.5)), tri()])
        try:
            t = face_tint(me)
            self.assertAlmostEqual(t[0, 0], 0.93, delta=0.01)   # linear 0.85 -> sRGB
            self.assertAlmostEqual(t[0, 1], 0.71, delta=0.01)
            self.assertAlmostEqual(t[0, 2], 0.25, delta=0.01)
            self.assertAlmostEqual(t[0, 3], 0.5, delta=0.01)    # opacity stays linear
            np.testing.assert_allclose(t[1], 1.0, atol=0.01)
        finally:
            bpy.data.meshes.remove(me)

    def test_with_placement_tint(self):
        half = 0.7353569830524495    # sRGB of linear 0.5
        me = meshes.build("tinted2", [tri((0.5, 1.0, 1.0, 1.0))], tints=[(half, half, half, 1.0)])
        try:
            t = face_tint(me)
            self.assertAlmostEqual(t[0, 0], 0.537, delta=0.01)  # linear 0.25
            self.assertAlmostEqual(t[0, 1], half, delta=0.01)
        finally:
            bpy.data.meshes.remove(me)


def tint_groups(mask_path):
    """Tint groups of a csgo_complex material with F_TINT_MASK and
    ``mask_path`` as g_tTintMask."""
    from cs_map.source2.material import Material
    m = Material("t.vmat", "csgo_complex", {"g_tColor": "c.vtex", "g_tTintMask": mask_path}, {}, {},
                 {"F_TINT_MASK": 1})
    mat = bpy.data.materials.new("tint mask test")
    try:
        b = materials.Builder(None, "x", mat, m, 64, {}, scale=1.0)
        b.image = lambda path, non_color: bpy.data.images.get("tint mask img") or             bpy.data.images.new("tint mask img", 4, 4)
        b.build()
        return [(n.inputs["Mask"].default_value, bool(n.inputs["Mask"].links))
                for n in mat.node_tree.nodes if n.type == "GROUP" and n.node_tree.name == materials.GROUP_TINT]
    finally:
        bpy.data.materials.remove(mat)
        img = bpy.data.images.get("tint mask img")
        if img is not None:
            bpy.data.images.remove(img)


class TestDefaultTintMask(unittest.TestCase):
    """Engine default textures as tint mask: default_black_mask keeps the
    model untinted (locomotive glass of de_train)."""

    def test_default_value(self):
        from cs_map.source2.material import Material
        m = Material("t.vmat", "csgo_complex", {
            "a": "materials/default/default_black_mask_tga_a7e5af1c.vtex", "b": "materials/default/default_white.vtex",
            "c": "materials/default/default_normal.vtex", "d": "materials/x/real.vtex"}, {}, {}, {})
        self.assertEqual(m.default_value("a"), 0.0)
        self.assertEqual(m.default_value("b"), 1.0)
        self.assertIsNone(m.default_value("c"))
        self.assertIsNone(m.default_value("d"))
        self.assertIsNone(m.default_value("missing"))

    def test_black_default_mask_no_tint(self):
        self.assertEqual(tint_groups("materials/default/default_black_mask_tga_a7e5af1c.vtex"), [])

    def test_white_default_mask_full_tint(self):
        self.assertEqual(tint_groups("materials/default/default_white.vtex"), [(1.0, False)])

    def test_real_mask_linked(self):
        self.assertEqual([linked for _v, linked in tint_groups("materials/x/mask.vtex")], [True])


class TestNukeOverlay(unittest.TestCase):
    def test_parking_lines_yellow(self):
        g = utils.open_game()
        if g is None or "de_nuke" not in g.maps():
            self.skipTest("de_nuke not installed")
        res = g.resource("maps/de_nuke/worldnodes/n0_lr0_c189_s_mesh_overlay189.vmdl", "de_nuke")
        parts = [model.draw_call_arrays(m, dc) for m in model.meshes(res) for dc in m.draw_calls]
        self.assertTrue(parts)
        r, gr, b = parts[0].tint[:3]
        self.assertGreater(r, gr)
        self.assertGreater(gr, b)


def srgb_to_linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def colorize(albedo, tint_srgb, amount=1.0, mask=1.0):
    """VRF ColorizeTint with the vertex shader amount (gamma 2.2 as in the group)."""
    tint = [c ** 2.2 for c in tint_srgb]
    a = min(max(amount * (1.0 - min(tint)) * mask, 0.0), 1.0)
    clamped = [max(c, 0.001) for c in tint]
    ln = sum(c * c for c in clamped) ** 0.5
    norm = [c / ln for c in clamped]
    lum = sum(c * k for c, k in zip(albedo, materials.LUMA))
    lum_t = sum(c * k for c, k in zip(norm, materials.LUMA))
    t = min(lum / lum_t, 3.0 * lum * max(tint))
    return [min(max(c + (n * t - c) * a, 0.0), 1.0) for c, n in zip(albedo, norm)]


class TestColorize(unittest.TestCase):
    """Model tint group baked as emission against the reference."""

    def bake(self, albedo, tint, mask, group=materials.colorize_group):
        scene = bpy.context.scene
        engine = scene.render.engine
        scene.render.engine = "CYCLES"
        scene.cycles.samples = 1
        scene.cycles.device = "CPU"
        me = bpy.data.meshes.new("tint plane")
        me.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
        me.uv_layers.new(name="UVMap")
        a = me.attributes.new("Tint", "BYTE_COLOR", "FACE")
        a.data[0].color_srgb = (1.0, 1.0, 1.0, 1.0)
        obj = bpy.data.objects.new("tint plane", me)
        obj.color = (*tint, 1.0)
        scene.collection.objects.link(obj)
        img = bpy.data.images.new("tint bake", 4, 4, float_buffer=True)
        mat = bpy.data.materials.new("tint test")
        me.materials.append(mat)
        try:
            nodes, links = mat.node_tree.nodes, mat.node_tree.links
            nodes.clear()
            out = nodes.new("ShaderNodeOutputMaterial")
            emit = nodes.new("ShaderNodeEmission")
            grp = nodes.new("ShaderNodeGroup")
            grp.node_tree = group()
            grp.inputs["Color"].default_value = (*albedo, 1.0)
            grp.inputs["Mask"].default_value = mask
            links.new(grp.outputs["Color"], emit.inputs["Color"])
            links.new(emit.outputs[0], out.inputs["Surface"])
            tex = nodes.new("ShaderNodeTexImage")
            tex.image = img
            nodes.active = tex
            bpy.context.view_layer.objects.active = obj
            for o in bpy.context.view_layer.objects:
                o.select_set(o == obj)
            bpy.ops.object.bake(type="EMIT", margin=0)
            px = list(img.pixels)
            n = len(px) // 4
            return [sum(px[i::4]) / n for i in range(3)]
        finally:
            bpy.data.objects.remove(obj)
            bpy.data.meshes.remove(me)
            bpy.data.materials.remove(mat)
            bpy.data.images.remove(img)
            scene.render.engine = engine

    def test_cases(self):
        for albedo, tint, mask in (((0.5, 0.4, 0.3), (1.0, 1.0, 1.0), 1.0),
                                   ((0.5, 0.4, 0.3), (0.58, 0.58, 0.58), 1.0),
                                   ((0.6, 0.6, 0.6), (0.3, 0.38, 0.27), 1.0),
                                   ((0.6, 0.6, 0.6), (0.3, 0.38, 0.27), 0.0),
                                   ((0.2, 0.5, 0.3), (0.9, 0.5, 0.1), 0.5)):
            got = self.bake(albedo, tint, mask)
            want = colorize(albedo, tint, mask=mask)
            for a, b in zip(got, want):
                self.assertAlmostEqual(a, b, delta=0.01, msg=str((albedo, tint, mask)))

    def test_object_tint_is_srgb(self):
        # csgo_complex and the like multiply by the linear tint
        got = self.bake((0.8, 0.8, 0.8), (0.65, 0.5, 1.0), 1.0, group=materials.tint_group)
        for a, t in zip(got, (0.65, 0.5, 1.0)):
            self.assertAlmostEqual(a, 0.8 * srgb_to_linear(t), delta=0.015)

    def test_grey_tint_keeps_more_than_multiply(self):
        out = colorize((0.5, 0.5, 0.5), (0.58, 0.58, 0.58))
        self.assertGreater(out[0], 0.5 * srgb_to_linear(0.58) * 1.5)


if __name__ == "__main__":
    unittest.main()
