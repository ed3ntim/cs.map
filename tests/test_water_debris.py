# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""csgo_water_fancy debris (algae, leaves, scum) floating on the water."""

import os
import tempfile
import unittest

import bpy
import numpy as np

from cs_map.importer import materials
from cs_map.source2.material import Material

RES = 8


def debris_water(lo=0.0, hi=1.0, scale=2.0):
    return Material("w.vmat", "csgo_water_fancy", {"g_tDebris": "debris.vtex"},
                    {"g_flWaterFogStrength": 0.1, "g_flGlossiness": 1.0, "g_flDebrisMin": lo,
                     "g_flDebrisMax": hi, "g_flDebrisScale": scale, "g_flDebrisEdgeSharpness": 10.0,
                     "g_flReflectance": 0.0},
                    {"g_vWaterFogColor": [0.1, 0.1, 0.1, 1.0], "g_vDebrisTint": [1.0, 1.0, 1.0, 1.0]},
                    {})


def debris_image():
    """Red; height (alpha) 1 on the left half of the texture, 0 on the right."""
    img = bpy.data.images.new("debris test", 16, 16, alpha=True)
    px = np.zeros((16, 16, 4), np.float32)
    px[..., 0] = 1.0
    px[:, :8, 3] = 1.0
    img.colorspace_settings.name = "sRGB"   # before the pixels: it regenerates the image
    img.pixels.foreach_set(px.ravel())
    img.pack()
    return img


class Scene:
    """Top view of a 2 x 2 plane at the origin, lit evenly by a white world
    that the camera does not see (black behind the plane)."""

    def __init__(self, mat, paint):
        sc = self.scene = bpy.data.scenes.new("debris test")
        sc.render.engine = "CYCLES"
        sc.cycles.samples = 16
        sc.cycles.device = "CPU"
        sc.cycles.use_denoising = False
        sc.render.resolution_x = sc.render.resolution_y = RES
        sc.render.image_settings.file_format = "OPEN_EXR"
        sc.view_settings.view_transform = "Standard"
        self.world = bpy.data.worlds.new("debris test")
        self.world.use_nodes = True
        nt = self.world.node_tree
        bg = nt.nodes["Background"]
        path = nt.nodes.new("ShaderNodeLightPath")
        inv = nt.nodes.new("ShaderNodeMath")
        inv.operation = "SUBTRACT"
        inv.inputs[0].default_value = 1.0
        nt.links.new(path.outputs["Is Camera Ray"], inv.inputs[1])
        nt.links.new(inv.outputs[0], bg.inputs["Strength"])
        bg.inputs["Color"].default_value = (1, 1, 1, 1)
        sc.world = self.world
        self.cam_data = bpy.data.cameras.new("debris cam")
        self.cam_data.type = "ORTHO"
        self.cam_data.ortho_scale = 2.0
        self.cam = bpy.data.objects.new("debris cam", self.cam_data)
        self.cam.location = (0, 0, 5)
        sc.collection.objects.link(self.cam)
        sc.camera = self.cam
        self.me = bpy.data.meshes.new("debris plane")
        self.me.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
        attr = self.me.color_attributes.new("BlendParams", "FLOAT_COLOR", "POINT")
        for d in attr.data:
            d.color = (0.0, 0.0, paint, 0.0)
        self.me.materials.append(mat)
        self.obj = bpy.data.objects.new("debris plane", self.me)
        sc.collection.objects.link(self.obj)
        self.tmp = tempfile.mkdtemp()

    def render(self):
        path = os.path.join(self.tmp, "debris.exr")
        self.scene.render.filepath = path
        bpy.ops.render.render(write_still=True, scene=self.scene.name)
        img = bpy.data.images.load(path)
        try:
            return np.array(img.pixels[:], np.float32).reshape(RES, RES, 4)[..., :3]
        finally:
            bpy.data.images.remove(img)

    def remove(self):
        bpy.data.scenes.remove(self.scene)
        for coll, item in ((bpy.data.objects, self.obj), (bpy.data.objects, self.cam),
                           (bpy.data.meshes, self.me), (bpy.data.cameras, self.cam_data),
                           (bpy.data.worlds, self.world)):
            coll.remove(item)


class TestWaterDebris(unittest.TestCase):
    def build(self, m):
        mat = bpy.data.materials.new("debris water")
        img = debris_image()
        b = materials.Builder(None, "x", mat, m, 64, {}, scale=1.0)
        b.image = lambda path, non_color: img
        b.special("csgo_water_fancy")
        return mat, img

    def render(self, paint, m=None):
        mat, img = self.build(m or debris_water())
        s = Scene(mat, paint)
        try:
            return s.render()
        finally:
            s.remove()
            bpy.data.materials.remove(mat)
            bpy.data.images.remove(img)

    def test_no_debris_texture_keeps_plain_water(self):
        m = Material("w.vmat", "csgo_water_fancy", {}, {"g_flWaterFogStrength": 0.1}, {}, {})
        mat = bpy.data.materials.new("plain water")
        try:
            materials.Builder(None, "x", mat, m, 64, {}).special("csgo_water_fancy")
            # the body follows the depth fog alone, no debris mix or paint
            body = next(n for n in mat.node_tree.nodes if n.label == "Water Body")
            self.assertEqual(body.inputs["Fac"].links[0].from_node.type, "MATH")
            attrs = {n.attribute_name for n in mat.node_tree.nodes if n.type == "ATTRIBUTE"}
            self.assertEqual(attrs, {"WaterDepth"})
        finally:
            bpy.data.materials.remove(mat)

    def test_painted_debris_covers_where_it_is_high(self):
        # world x >= 0 maps to the texture's left half (height 1): opaque red,
        # x < 0 to the right half (height 0): open water, black behind it
        px = self.render(1.0)
        debris, water = px[RES // 2, RES - 2], px[RES // 2, 1]
        self.assertGreater(debris[0], 0.5)
        self.assertLess(debris[1], 0.1)
        self.assertLess(water[0], 0.15)

    def test_unpainted_debris_hidden(self):
        # paint 0 with debris min 0: visibility 0, no debris anywhere
        px = self.render(0.0)
        self.assertLess(px[RES // 2, RES - 2][0], 0.15)

    def test_debris_min_shows_without_paint(self):
        px = self.render(0.0, debris_water(lo=1.0, hi=1.0))
        self.assertGreater(px[RES // 2, RES - 2][0], 0.5)


if __name__ == "__main__":
    unittest.main()
