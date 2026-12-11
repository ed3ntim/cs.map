# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Vertex paint tint (COLOR0) of csgo_environment and csgo_environment_blend."""

import os
import tempfile
import unittest

import bpy
import numpy as np

from cs_map.importer import materials, mesh
from cs_map.source2 import model
from cs_map.source2.material import Material

RES = 4


def solid_image(rgba=(1.0, 1.0, 1.0, 1.0), non_color=False):
    img = bpy.data.images.new("paint test", 4, 4, alpha=True)
    # before the pixels: it regenerates the image
    img.colorspace_settings.name = "Non-Color" if non_color else "sRGB"
    img.pixels.foreach_set(np.tile(np.array(rgba, np.float32), 16))
    img.pack()
    return img


def base_color(m, paint, blend=(0.0, 0.0, 0.0, 0.0), colors=None, socket="Base Color", data=False):
    """Albedo the material builds for an upward facing plane painted
    ``paint`` (RGBA), rendered as emission so the value is exact.
    ``colors``: solid RGBA per texture path, white otherwise (textures
    read as data stay data with ``data``). ``socket``: the BSDF input."""
    mat = bpy.data.materials.new("paint test")
    imgs = {}

    def image(path, non_color):
        if path not in imgs:
            imgs[path] = solid_image((colors or {}).get(path, (1.0, 1.0, 1.0, 1.0)), data and non_color)
        return imgs[path]

    b = materials.Builder(None, "x", mat, m, 64, {}, scale=1.0)
    b.image = image
    b.build()
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    src = bsdf.inputs[socket].links[0].from_socket
    em = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(src, em.inputs["Color"])
    out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    nt.links.new(em.outputs[0], out.inputs["Surface"])

    sc = bpy.data.scenes.new("paint test")
    sc.render.engine = "CYCLES"
    sc.cycles.samples = 1
    sc.cycles.device = "CPU"
    sc.cycles.use_denoising = False
    sc.render.resolution_x = sc.render.resolution_y = RES
    sc.render.image_settings.file_format = "OPEN_EXR"
    sc.view_settings.view_transform = "Standard"
    cd = bpy.data.cameras.new("paint cam")
    cd.type = "ORTHO"
    cd.ortho_scale = 1.0
    cam = bpy.data.objects.new("paint cam", cd)
    cam.location = (0, 0, 5)
    sc.collection.objects.link(cam)
    sc.camera = cam
    me = bpy.data.meshes.new("paint plane")
    me.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
    me.uv_layers.new(name="UVMap")
    for name, value in (("Color", paint), ("BlendParams", blend)):
        attr = me.color_attributes.new(name, "FLOAT_COLOR", "POINT")
        for d in attr.data:
            d.color = value
    tint = me.attributes.new("Tint", "BYTE_COLOR", "FACE")    # every imported mesh has it
    tint.data.foreach_set("color_srgb", np.ones(4, np.float32))
    me.materials.append(mat)
    obj = bpy.data.objects.new("paint plane", me)
    sc.collection.objects.link(obj)
    path = os.path.join(tempfile.mkdtemp(), "paint.exr")
    sc.render.filepath = path
    try:
        bpy.ops.render.render(write_still=True, scene=sc.name)
        res = bpy.data.images.load(path)
        px = np.array(res.pixels[:], np.float32).reshape(RES, RES, 4)[RES // 2, RES // 2, :3]
        bpy.data.images.remove(res)
        return px
    finally:
        bpy.data.scenes.remove(sc)
        bpy.data.objects.remove(obj)
        bpy.data.objects.remove(cam)
        bpy.data.meshes.remove(me)
        bpy.data.cameras.remove(cd)
        bpy.data.materials.remove(mat)
        for img in imgs.values():
            bpy.data.images.remove(img)


def environment(ints=None, vectors=None):
    return Material("e.vmat", "csgo_environment", {"g_tColor1": "c.vtex"}, {}, vectors or {}, ints or {})


def env_blend(ints=None, layer2=False):
    tex = {"g_tColor1": "c.vtex"}
    if layer2:
        tex["g_tColor2"] = "c2.vtex"
    return Material("b.vmat", "csgo_environment_blend", tex, {}, {}, ints or {})


RED = (1.0, 0.0, 0.0, 1.0)


class TestVertexPaint(unittest.TestCase):
    def assertColor(self, got, want, places=2):
        np.testing.assert_allclose(got, want, atol=10 ** -places)

    def test_mesh_without_paint_gets_unpainted_attribute(self):
        pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
        part = model.Part(pos, None, {}, {}, np.array([[0, 1, 2]], np.int32), "m.vmat")
        me = mesh.build("paint test", [part])
        try:
            attr = me.color_attributes.get("Color")
            self.assertIsNotNone(attr)
            self.assertTrue(all(d.color[3] == 0.0 for d in attr.data))
        finally:
            bpy.data.meshes.remove(me)

    def test_painted_part_keeps_paint(self):
        pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
        cols = {"Color": np.tile(np.array([[0.2, 0.4, 0.6, 1.0]], np.float32), (3, 1))}
        part = model.Part(pos, None, {}, cols, np.array([[0, 1, 2]], np.int32), "m.vmat")
        me = mesh.build("paint test", [part])
        try:
            self.assertColor(me.color_attributes["Color"].data[0].color[:], (0.2, 0.4, 0.6, 1.0), 3)
        finally:
            bpy.data.meshes.remove(me)

    def test_environment_multiplies_paint_undecoded(self):
        self.assertColor(base_color(environment(), (0.5, 0.25, 1.0, 1.0)), (0.5, 0.25, 1.0))

    def test_paint_alpha_zero_is_unpainted(self):
        self.assertColor(base_color(environment(), (0.0, 0.0, 0.0, 0.0)), (1, 1, 1))

    def test_paint_alpha_mixes(self):
        self.assertColor(base_color(environment(), (0.0, 0.0, 0.0, 0.5)), (0.5, 0.5, 0.5))

    def test_color_tint_is_srgb_decoded(self):
        m = environment(vectors={"g_vColorTint": [0.5, 0.5, 0.5, 1.0]})
        self.assertColor(base_color(m, (0, 0, 0, 0)), (0.214, 0.214, 0.214))

    def test_blend_single_layer_painted(self):
        self.assertColor(base_color(env_blend(), RED), (1, 0, 0))

    def test_blend_mode_disabled(self):
        self.assertColor(base_color(env_blend({"g_nVertexColorMode1": 2}), RED), (1, 1, 1))

    def test_blend_layer2_mode_follows_weight(self):
        on_layer2 = (1.0, 0.0, 0.0, 0.0)
        # layer 2 painted fully: its mode decides
        self.assertColor(base_color(env_blend({"g_nVertexColorMode2": 2}, True), RED, on_layer2), (1, 1, 1))
        self.assertColor(base_color(env_blend({"g_nVertexColorMode1": 2}, True), RED, on_layer2), (1, 0, 0))
        # unpainted blend: layer 1 decides
        self.assertColor(base_color(env_blend({"g_nVertexColorMode2": 2}, True), RED), (1, 0, 0))


class TestGenericPaint(unittest.TestCase):
    """Shaders without layers: paint, color adjust and self illumination."""

    def mat(self, shader="csgo_static_overlay", ints=None, floats=None, vectors=None, **tex):
        return Material("o.vmat", shader, dict({"g_tColor": "c.vtex"}, **tex), floats or {}, vectors or {},
                        dict({"F_LIT": 1}, **(ints or {})))

    def test_paint_as_stored(self):
        colors = {"c.vtex": (1.0, 1.0, 1.0, 0.5)}
        for shader in ("csgo_static_overlay", "csgo_complex"):
            m = self.mat(shader, {"F_PAINT_VERTEX_COLORS": 1, "F_TRANSLUCENT": 1})
            with self.subTest(shader=shader):
                np.testing.assert_allclose(base_color(m, (0.5, 0.25, 1.0, 0.5)),
                                           (0.5, 0.25, 1.0), atol=0.01)
                np.testing.assert_allclose(base_color(m, (0.5, 0.25, 1.0, 0.5), colors=colors, socket="Alpha"),
                                           (0.25,) * 3, atol=0.01)
                # all zero: unpainted
                np.testing.assert_allclose(base_color(m, (0.0,) * 4), (1.0,) * 3, atol=0.01)
                np.testing.assert_allclose(base_color(m, (0.0,) * 4, colors=colors, socket="Alpha"),
                                           (0.5,) * 3, atol=0.01)
        # without the feature the mesh colors mean something else
        np.testing.assert_allclose(base_color(self.mat(), (0.5, 0.25, 1.0, 0.5)), (1.0,) * 3, atol=0.01)

    def test_tint_is_srgb(self):
        m = self.mat("csgo_complex", vectors={"g_vColorTint": [0.5, 0.5, 0.5, 0.0]})
        np.testing.assert_allclose(base_color(m, (0.0,) * 4), (0.214,) * 3, atol=0.01)

    def test_texture_adjust(self):
        m = self.mat(floats={"g_fTextureColorBrightness": 0.5})
        np.testing.assert_allclose(base_color(m, (0.0,) * 4), (0.5,) * 3, atol=0.01)
        m = self.mat("csgo_complex", floats={"g_fTextureColorBrightness": 0.5})     # no such feature there
        np.testing.assert_allclose(base_color(m, (0.0,) * 4), (1.0,) * 3, atol=0.01)

    def test_self_illumination(self):
        colors = {"c.vtex": (0.5, 0.5, 0.5, 1.0)}
        albedo = ((0.5 + 0.055) / 1.055) ** 2.4
        for factor, want in ((1.0, albedo), (0.0, 1.0)):
            m = self.mat("csgo_complex", {"F_SELF_ILLUM": 1}, g_tSelfIllumMask="m.vtex",
                         vectors={"g_vSelfIllumTint": [1.0, 0.5, 0.0, 0.0]},
                         floats={"g_flSelfIllumBrightness": 5.5, "g_flSelfIllumScale": 2.0,
                                 "g_flSelfIllumAlbedoFactor": factor})
            np.testing.assert_allclose(base_color(m, (0.0,) * 4, colors=colors, socket="Emission Color"),
                                       (want, want * 0.214, 0.0), atol=0.01)
            mat = bpy.data.materials.new("glow")
            b = materials.Builder(None, "x", mat, m, 64, {}, scale=1.0)
            b.image = lambda path, non_color: solid_image()
            b.build()
            self.assertAlmostEqual(b.bsdf.inputs["Emission Strength"].default_value, 2.0 * 2.0 ** 5.5, places=3)


if __name__ == "__main__":
    unittest.main()
