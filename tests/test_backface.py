# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Back face culling as the game does it: back faces are hidden from the
camera unless the material has F_RENDER_BACKFACES; shadows stay."""

import unittest

import bpy
import numpy as np

from cs_map.importer import materials
from cs_map.source2.material import Material

RES = 4


def build(ints=None, shader="csgo_complex"):
    m = Material("b.vmat", shader, {}, {}, {}, ints or {})
    mat = bpy.data.materials.new("backface test")
    materials.Builder(None, "x", mat, m, 64, {}, scale=1.0).build()
    return mat


def camera_alpha(mat, from_below):
    """Alpha of a plane (normal +Z) seen from above or below, Cycles."""
    sc = bpy.data.scenes.new("backface test")
    objs = []
    try:
        sc.render.engine = "CYCLES"
        sc.cycles.samples = 1
        sc.cycles.device = "CPU"
        sc.cycles.use_denoising = False
        sc.render.film_transparent = True
        sc.render.resolution_x = sc.render.resolution_y = RES
        cd = bpy.data.cameras.new("bf cam")
        cd.type = "ORTHO"
        cd.ortho_scale = 1.0
        cam = bpy.data.objects.new("bf cam", cd)
        cam.location = (0, 0, -5 if from_below else 5)
        if from_below:
            cam.rotation_euler = (3.14159265, 0, 0)
        sc.collection.objects.link(cam)
        sc.camera = cam
        me = bpy.data.meshes.new("bf plane")
        me.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
        me.materials.append(mat)
        ob = bpy.data.objects.new("bf plane", me)
        sc.collection.objects.link(ob)
        objs = [ob, cam]
        sc.render.filepath = bpy.app.tempdir + "backface.exr"
        sc.render.image_settings.file_format = "OPEN_EXR"
        bpy.ops.render.render(write_still=True, scene=sc.name)
        img = bpy.data.images.load(sc.render.filepath)
        px = np.array(img.pixels[:]).reshape(-1, 4)
        bpy.data.images.remove(img)
        return float(px[:, 3].mean())
    finally:
        for o in objs:
            data = o.data
            bpy.data.objects.remove(o)
            if isinstance(data, bpy.types.Mesh):
                bpy.data.meshes.remove(data)
            else:
                bpy.data.cameras.remove(data)
        bpy.data.scenes.remove(sc)


class TestBackFaceCulling(unittest.TestCase):
    def tearDown(self):
        for m in list(bpy.data.materials):
            if m.name.startswith("backface test"):
                bpy.data.materials.remove(m)

    def test_culled_by_default(self):
        mat = build()
        self.assertTrue(mat.use_backface_culling)
        self.assertAlmostEqual(camera_alpha(mat, from_below=True), 0.0, places=3)
        self.assertAlmostEqual(camera_alpha(mat, from_below=False), 1.0, places=3)

    def test_render_backfaces_flag(self):
        mat = build({"F_RENDER_BACKFACES": 1})
        self.assertFalse(mat.use_backface_culling)
        self.assertAlmostEqual(camera_alpha(mat, from_below=True), 1.0, places=3)

    def test_still_casts_shadows(self):
        mat = build()
        nt = mat.node_tree
        mix = next(n for n in nt.nodes if n.label == "Back Face Culling")
        fac = mix.inputs[0].links[0].from_node
        sources = {l.from_socket.name for l in fac.inputs[0].links + fac.inputs[1].links}
        self.assertEqual(sources, {"Backfacing", "Is Camera Ray"})
        self.assertFalse(getattr(mat, "use_backface_culling_shadow", False))


if __name__ == "__main__":
    unittest.main()
