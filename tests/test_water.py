# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""csgo_water_fancy: depth dependent fog and color decay, measured depth."""

import math
import os
import tempfile
import unittest

import bpy
import numpy as np

from cs_map import utils
from cs_map.importer import baked, materials, water as water_depth
from cs_map.source2.material import Material

RES = 4


def water(strength, color=(0.8, 0.44, 0.23, 1.0), gloss=0.95, floats=None, vectors=None):
    f = {"g_flWaterFogStrength": strength, "g_flGlossiness": gloss}
    f.update(floats or {})
    v = {"g_vWaterFogColor": list(color)}
    v.update(vectors or {})
    return Material("w.vmat", "csgo_water_fancy", {}, f, v, {})


def build(m):
    mat = bpy.data.materials.new("water")
    b = materials.Builder(None, "x", mat, m, 64, {}, scale=1.0)
    b.special("csgo_water_fancy")
    return mat


def render_water(m, depth):
    """Pixel of a water plane ``depth`` units deep seen straight down over a
    white background (seen by camera rays only, so nothing is lit)."""
    mat = build(m)
    sc = bpy.data.scenes.new("water test")
    sc.render.engine = "CYCLES"
    sc.cycles.samples = 512             # transparency is sampled stochastically
    sc.cycles.device = "CPU"
    sc.cycles.use_denoising = False
    sc.render.resolution_x = sc.render.resolution_y = RES
    sc.render.image_settings.file_format = "OPEN_EXR"
    sc.view_settings.view_transform = "Standard"
    world = bpy.data.worlds.new("water test")
    world.use_nodes = True
    wn = world.node_tree.nodes
    bg = wn["Background"]
    lp = wn.new("ShaderNodeLightPath")
    world.node_tree.links.new(lp.outputs["Is Camera Ray"], bg.inputs["Strength"])
    bg.inputs["Color"].default_value = (1, 1, 1, 1)
    sc.world = world
    cd = bpy.data.cameras.new("water cam")
    cd.type = "ORTHO"
    cd.ortho_scale = 1.0
    cam = bpy.data.objects.new("water cam", cd)
    cam.location = (0, 0, 5)
    sc.collection.objects.link(cam)
    sc.camera = cam
    me = bpy.data.meshes.new("water plane")
    me.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
    attr = me.attributes.new("WaterDepth", "FLOAT", "POINT")
    attr.data.foreach_set("value", np.full(4, depth, np.float32))
    me.materials.append(mat)
    obj = bpy.data.objects.new("water plane", me)
    sc.collection.objects.link(obj)
    path = os.path.join(tempfile.mkdtemp(), "water.exr")
    sc.render.filepath = path
    try:
        bpy.ops.render.render(write_still=True, scene=sc.name)
        res = bpy.data.images.load(path)
        px = np.array(res.pixels[:], np.float32).reshape(RES * RES, 4)[:, :3].mean(axis=0)
        bpy.data.images.remove(res)
        return px
    finally:
        bpy.data.scenes.remove(sc)
        bpy.data.objects.remove(obj)
        bpy.data.objects.remove(cam)
        bpy.data.meshes.remove(me)
        bpy.data.cameras.remove(cd)
        bpy.data.worlds.remove(world)
        bpy.data.materials.remove(mat)


CANAL = dict(color=(0.737, 0.71, 0.52, 1.0),
             floats={"g_flWaterDecayStrength": 12.0, "g_flWaterFogShadowStrength": 0.7},
             vectors={"g_vWaterDecayColor": [0.439, 0.878, 0.957, 1.0]})


class TestWaterFog(unittest.TestCase):
    def test_deeper_is_more_opaque(self):
        m = water(0.5)
        shallow = materials.water_fog(m, 4.0)[0]
        deep = materials.water_fog(m, 265.0)[0]
        self.assertLess(shallow, 0.05)
        self.assertAlmostEqual(deep, 1.0 - math.exp(-2.65 * 0.5), places=5)

    def test_grazing_view_is_longer(self):
        m = water(0.5)
        self.assertAlmostEqual(materials.water_fog(m, 50.0, 0.5)[0], materials.water_fog(m, 100.0)[0], places=6)

    def test_max_depth_caps_the_column(self):
        m = water(0.5, floats={"g_flWaterMaxDepth": 1.0})
        self.assertAlmostEqual(materials.water_fog(m, 5000.0)[0], 1.0 - math.exp(-0.5), places=5)

    def test_decay_per_channel(self):
        _a, decay, _f = materials.water_fog(water(0.6, **CANAL), 26.0)
        self.assertAlmostEqual(decay[0], math.exp((0.439 - 1) * 12 * 0.26), places=5)
        self.assertGreater(decay[2], decay[1])
        self.assertGreater(decay[1], decay[0])   # teal: red is absorbed first

    def test_no_decay_by_default(self):
        _a, decay, fog = materials.water_fog(water(0.5, (1.0, 0.5, 0.0, 1.0)), 100.0)
        self.assertEqual(decay, (1.0, 1.0, 1.0))
        self.assertAlmostEqual(fog[1], 0.214, places=3)


class TestWaterMaterial(unittest.TestCase):
    def test_structure(self):
        mat = build(water(0.3, (0.9, 0.95, 0.79, 1.0), gloss=1.0))
        try:
            nodes = mat.node_tree.nodes
            body = next(n for n in nodes if n.label == "Water Body")
            self.assertEqual(body.inputs[1].links[0].from_node.type, "BSDF_TRANSPARENT")
            out = next(n for n in nodes if n.type == "OUTPUT_MATERIAL")
            culled = out.inputs["Surface"].links[0].from_node
            self.assertEqual(culled.label, "Water Back Faces")
            self.assertEqual(culled.inputs[1].links[0].from_node.label, "Water Surface")
            self.assertEqual(culled.inputs[2].links[0].from_node.type, "BSDF_TRANSPARENT")
            self.assertEqual(mat.surface_render_method, "BLENDED")
            self.assertTrue(any(n.type == "ATTRIBUTE" and n.attribute_name == "WaterDepth" for n in nodes))
        finally:
            bpy.data.materials.remove(mat)

    def test_baked_light_uses_the_indirect_fog(self):
        # the unlit fog share follows 4 x the indirect light (the lightmap),
        # realtime lights only see the lit share
        mat = build(water(0.5))
        try:
            nt = mat.node_tree
            bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
            sock = baked._base_color(nt, bsdf)
            self.assertEqual(sock.node.label, baked.BAKED_ALBEDO)
            self.assertEqual(bsdf.inputs["Base Color"].links[0].from_node.label, baked.DIRECT_ALBEDO)
            # both from the enabled color output: a link from a disabled
            # socket is invalid, Blender then uses the 0.5 grey default
            self.assertTrue(sock.enabled)
            self.assertTrue(bsdf.inputs["Base Color"].links[0].is_valid)
            baked.add_lightmap(mat, bpy.data.images.new("lm test", 4, 4, float_buffer=True), (1.0, 1.0))
            bad = [(l.from_node.label, l.from_socket.identifier) for l in nt.links if not l.is_valid]
            self.assertEqual(bad, [])
        finally:
            bpy.data.materials.remove(mat)

    def test_other_materials_bake_their_base_color(self):
        mat = bpy.data.materials.new("plain")
        try:
            mat.use_nodes = True
            nt = mat.node_tree
            bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
            tex = nt.nodes.new("ShaderNodeTexChecker")
            nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
            self.assertEqual(baked._base_color(nt, bsdf), tex.outputs["Color"])
        finally:
            bpy.data.materials.remove(mat)

    def assertShows(self, m, depth):
        alpha, decay, _fog = materials.water_fog(m, depth)
        dark = materials.water_params(m)["darkening"]
        f = min(1.5 * m.f("g_flReflectance", 0.2), 1.0)     # mirror straight down
        want = [(1 - f) * (1 - alpha) * d * dark for d in decay]
        np.testing.assert_allclose(render_water(m, depth), want, atol=0.01)

    def test_shallow_clear_water_shows_the_bed(self):
        self.assertShows(water(0.3, floats={"g_flReflectance": 0.0}), 4.0)

    def test_reflectance_mirrors_straight_down(self):
        self.assertShows(water(0.3, floats={"g_flReflectance": 0.4}), 4.0)

    def test_deep_water_hides_the_bed(self):
        self.assertShows(water(0.5), 300.0)

    def test_decay_tints_the_bed(self):
        self.assertShows(water(0.6, **CANAL), 26.0)


class TestDepth(unittest.TestCase):
    def test_fill_missing_near_measured(self):
        far = water_depth.MAX_DEPTH
        depth = np.array([10.0, far, far, far, far], np.float32)
        edges = [(0, 1), (1, 2), (2, 3), (3, 4)]
        got = water_depth.fill_missing(depth, edges, steps=2)
        np.testing.assert_allclose(got, [10, 10, 10, far, far])

    def test_fill_missing_keeps_all_open(self):
        far = water_depth.MAX_DEPTH
        got = water_depth.fill_missing(np.full(3, far, np.float32), [(0, 1), (1, 2)])
        self.assertTrue((got == far).all())

    def test_fill_buried_beyond_the_rings(self):
        far = water_depth.MAX_DEPTH
        depth = np.array([10.0, far, far, far, far], np.float32)
        edges = [(0, 1), (1, 2), (2, 3), (3, 4)]
        got = water_depth.fill_missing(depth, edges, steps=1, buried=[False, False, True, True, False])
        np.testing.assert_allclose(got, [10, 10, 10, 10, far])

    def test_add_depth_measures_the_bed(self):
        self.measure_bed(volume=False)

    def test_add_depth_loose_triangles_under_the_bank(self):
        # unwelded water triangles running far under the bank take the depth
        # of the open water, not the open sea default
        self.measure_bed(volume=False, bank=True)

    def test_add_depth_volume_bottom_on_the_bed(self):
        # closed water volume (de_poseidon): its bottom is coplanar with the bed
        self.measure_bed(volume=True)

    def measure_bed(self, volume, bank=False):
        sc = bpy.context.scene
        wmat = bpy.data.materials.new("water test")
        wmat["cs_map_shader"] = water_depth.SHADER
        wm = bpy.data.meshes.new("water test")
        if volume:
            verts = [(x, y, z) for z in (-12, 0) for x, y in ((-100, -100), (100, -100), (100, 100), (-100, 100))]
            faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
            wm.from_pydata(verts, [], faces)
        elif bank:
            quad = [(-100, -100, 0), (900, -100, 0), (900, 100, 0), (-100, 100, 0)]
            wm.from_pydata([quad[i] for i in (0, 1, 2, 0, 2, 3)], [], [(0, 1, 2), (3, 4, 5)])
        else:
            wm.from_pydata([(-100, -100, 0), (100, -100, 0), (100, 100, 0), (-100, 100, 0)], [], [(0, 1, 2, 3)])
        wm.materials.append(wmat)
        gm = bpy.data.meshes.new("bed test")
        if bank:
            # bed up to x=100, then a bank above the water that has no bed below
            gm.from_pydata([(-500, -500, -12), (100, -500, -12), (100, 500, -12), (-500, 500, -12),
                            (100, -500, 20), (1000, -500, 20), (1000, 500, 20), (100, 500, 20)],
                           [], [(0, 1, 2, 3), (4, 5, 6, 7)])
        else:
            gm.from_pydata([(-500, -500, -12), (500, -500, -12), (500, 500, -12), (-500, 500, -12)], [], [(0, 1, 2, 3)])
        wo = bpy.data.objects.new("water test", wm)
        go = bpy.data.objects.new("bed test", gm)
        wo.location = go.location = (5000, 0, 0)     # away from the startup cube
        sc.collection.objects.link(wo)
        sc.collection.objects.link(go)
        try:
            self.assertEqual(water_depth.add_depth(sc, {wm}, 1.0), 1)
            self.assertGreater(len(wm.vertices), 4)           # subdivided to the grid
            d = np.zeros(len(wm.vertices), np.float32)
            wm.attributes["WaterDepth"].data.foreach_get("value", d)
            z = np.array([v.co.z for v in wm.vertices])
            np.testing.assert_allclose(d[z > -1], 12.0, atol=0.05)   # the surface
            self.assertFalse(wo.hide_viewport)
        finally:
            bpy.data.objects.remove(wo)
            bpy.data.objects.remove(go)
            bpy.data.meshes.remove(wm)
            bpy.data.meshes.remove(gm)
            bpy.data.materials.remove(wmat)


class TestTrainSpill(unittest.TestCase):
    def test_chemical_spill_orange(self):
        g = utils.open_game()
        if g is None or "de_train" not in g.maps():
            self.skipTest("de_train not installed")
        mat = bpy.data.materials.new("spill")
        try:
            path = "materials/liquids/water_train_chemical_spill.vmat"
            materials.build(g, "de_train", mat, path, max_size=64)
            m = Material.from_resource(g.resource(path, "de_train"), path)
            r, gr, b = materials.water_params(m)["fog"]
            self.assertGreater(r, gr)
            self.assertGreater(gr, b)
            # a few units of the spill already hide most of the bed
            self.assertGreater(materials.water_fog(m, 8.0)[0], 0.7)
            self.assertTrue(any(n.label == "Water Body" for n in mat.node_tree.nodes))
        finally:
            bpy.data.materials.remove(mat)


if __name__ == "__main__":
    unittest.main()
