# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""csgo_water_fancy caustics: light the waves focus onto the sunlit bed."""

import math
import os
import tempfile
import unittest

import bpy
import numpy as np

from cs_map.importer import materials, water as water_depth
from cs_map.source2 import lights as L
from cs_map.source2.material import Material

RES = 4
UP = (0.0, 0.0, 1.0)


def caustic_water(floats=None, ints=None):
    f = {"g_flWaterFogStrength": 0.05, "g_flGlossiness": 0.95, "g_flReflectance": 0.0,
         "g_flCausticsStrength": 1.0, "g_flCausticSharpness": 0.5, "g_flCausticDepthFallOffDistance": 100.0,
         "g_flLowFreqWeight": 0.3, "g_flMedFreqWeight": 0.3, "g_flHighFreqWeight": 0.5}
    f.update(floats or {})
    i = {"F_CAUSTICS": 1}
    i.update(ints or {})
    return Material("w.vmat", "csgo_water_fancy", {"g_tWavesNormalHeight": "waves.vtex"}, f,
                    {"g_vCausticsTint": [0.5, 0.5, 0.5, 1.0]}, i)


def visibility(m, bed):
    """The game's caustic visibility for a refracted bed brightness."""
    cutoff = m.f("g_flCausticShadowCutOff", 0.0)
    dark = bed ** 1.1 * m.f("g_flUnderwaterDarkening", 0.6)
    return min(max((dark - cutoff) * (2.0 + cutoff), 0.0), 1.0)


def expected_factor(m, depth, height, sun=UP, sun_color=(1.0, 1.0, 1.0), bed=1.0):
    """The game's caustics factor for a flat wave texture of ``height``
    (straight down view, VRF GetCaustics) over a bed of brightness ``bed``."""
    lz = sun[2]
    dist = depth * lz
    pre = dist / m.f("g_flCausticDepthFallOffDistance")
    falloff = min(max(1.0 - pre, 0.0), 1.0)
    intensity = visibility(m, bed) * min(dist * 0.05, 1.0) * falloff * lz
    sharp = m.f("g_flCausticSharpness")
    rough = 1.0 - m.f("g_flGlossiness")
    freqs = [min(max(w, 0.1), 0.4) for w in (m.f("g_flLowFreqWeight"), m.f("g_flMedFreqWeight"),
                                             m.f("g_flHighFreqWeight") * rough)]
    total = 0.0
    for f in freqs:
        total += height ** (falloff * sharp * 5.0) * f * (1.0 + 2.0 * total) * falloff * falloff * sharp * 2.0
    amount = (max(total, 0.001) * 8.0) ** 2.5 * intensity * m.f("g_flCausticsStrength") * 0.1
    tint = m.v("g_vCausticsTint")[:3]
    return [1.0 + amount * c * t for c, t in zip(sun_color, tint)]


def wave_image(height):
    img = bpy.data.images.new("waves test", 4, 4, alpha=True)
    img.colorspace_settings.name = "Non-Color"
    img.pixels.foreach_set(np.tile(np.array([0.5, 0.5, height, 1.0], np.float32), 16))
    img.pack()
    return img


def build(m, sun, img):
    mat = bpy.data.materials.new("caustic water")
    b = materials.Builder(None, "x", mat, m, 64, {}, scale=1.0, sun=sun)
    b.image = lambda path, non_color: img
    b.special("csgo_water_fancy")
    return mat


def render(m, depth, height, bed, sun=(UP, (1.0, 1.0, 1.0))):
    """Pixel of a water plane ``depth`` units deep seen straight down over
    a white background (camera rays only)."""
    img = wave_image(height)
    mat = build(m, sun, img)
    sc = bpy.data.scenes.new("caustics test")
    sc.render.engine = "CYCLES"
    sc.cycles.samples = 256
    sc.cycles.device = "CPU"
    sc.cycles.use_denoising = False
    sc.render.resolution_x = sc.render.resolution_y = RES
    sc.render.image_settings.file_format = "OPEN_EXR"
    sc.view_settings.view_transform = "Standard"
    world = bpy.data.worlds.new("caustics test")
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    lp = world.node_tree.nodes.new("ShaderNodeLightPath")
    world.node_tree.links.new(lp.outputs["Is Camera Ray"], bg.inputs["Strength"])
    bg.inputs["Color"].default_value = (1, 1, 1, 1)
    sc.world = world
    cd = bpy.data.cameras.new("caustics cam")
    cd.type = "ORTHO"
    cd.ortho_scale = 1.0
    cam = bpy.data.objects.new("caustics cam", cd)
    cam.location = (0, 0, 5)
    sc.collection.objects.link(cam)
    sc.camera = cam
    me = bpy.data.meshes.new("caustics plane")
    me.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
    for name, value in (("WaterDepth", depth), ("WaterBedLight", bed)):
        me.attributes.new(name, "FLOAT", "POINT").data.foreach_set("value", np.full(4, value, np.float32))
    me.materials.append(mat)
    obj = bpy.data.objects.new("caustics plane", me)
    sc.collection.objects.link(obj)
    path = os.path.join(tempfile.mkdtemp(), "caustics.exr")
    sc.render.filepath = path
    try:
        bpy.ops.render.render(write_still=True, scene=sc.name)
        res = bpy.data.images.load(path)
        px = np.array(res.pixels[:], np.float32).reshape(RES * RES, 4)[:, :3].mean(axis=0)
        bpy.data.images.remove(res)
        return px
    finally:
        bpy.data.scenes.remove(sc)
        for coll, item in ((bpy.data.objects, obj), (bpy.data.objects, cam), (bpy.data.meshes, me),
                           (bpy.data.cameras, cd), (bpy.data.worlds, world), (bpy.data.materials, mat),
                           (bpy.data.images, img)):
            coll.remove(item)


class TestSun(unittest.TestCase):
    def test_direction_towards_the_sun(self):
        ents = [{"classname": "light_environment", "brightness": 2.0, "angles": [61.0, 75.0, 0.0],
                 "color": [255, 255, 255]}]
        direction, color = L.sun(L.lights(ents))
        p, y = math.radians(61.0), math.radians(75.0)
        # the light shines along the entity's forward axis, the sun lies opposite
        want = (-math.cos(p) * math.cos(y), -math.cos(p) * math.sin(y), math.sin(p))
        np.testing.assert_allclose(direction, want, atol=1e-6)
        np.testing.assert_allclose(color, (2.0, 2.0, 2.0), atol=1e-6)

    def test_no_sun(self):
        self.assertIsNone(L.sun([]))


class TestCausticMaterial(unittest.TestCase):
    def has_caustics(self, m, sun):
        img = wave_image(0.5)
        mat = build(m, sun, img)
        try:
            return any(n.label == "Caustics Factor" for n in mat.node_tree.nodes)
        finally:
            bpy.data.materials.remove(mat)
            bpy.data.images.remove(img)

    def test_built_with_sun_and_flag(self):
        self.assertTrue(self.has_caustics(caustic_water(), (UP, (1.0, 1.0, 1.0))))

    def test_none_without_sun(self):
        self.assertFalse(self.has_caustics(caustic_water(), None))

    def test_none_without_flag(self):
        self.assertFalse(self.has_caustics(caustic_water(ints={"F_CAUSTICS": 0}), (UP, (1.0, 1.0, 1.0))))

    def assertBed(self, m, depth, height, bed):
        alpha, decay, _fog = materials.water_fog(m, depth)
        dark = materials.water_params(m)["darkening"]
        factor = expected_factor(m, depth, height, bed=bed)
        want = [(1 - alpha) * d * dark * f for d, f in zip(decay, factor)]
        np.testing.assert_allclose(render(m, depth, height, bed), want, rtol=0.02, atol=0.01)

    def test_sunlit_bed_brightens(self):
        m = caustic_water()
        self.assertGreater(expected_factor(m, 20.0, 0.8)[0], 1.3)
        self.assertBed(m, 20.0, 0.8, 1.0)

    def test_shaded_bed_unchanged(self):
        self.assertBed(caustic_water(), 20.0, 0.8, 0.0)

    def test_dark_bed_below_the_cutoff_unchanged(self):
        # a dim bed (0.2 ^ 1.1 x 0.6 = 0.1) under the cut off shows none
        m = caustic_water({"g_flCausticShadowCutOff": 0.125})
        self.assertEqual(visibility(m, 0.2), 0.0)
        self.assertBed(m, 20.0, 0.8, 0.2)

    def test_visibility_grows_with_the_bed_brightness(self):
        m = caustic_water({"g_flCausticShadowCutOff": 0.125})
        self.assertLess(visibility(m, 0.35), 0.2)
        self.assertLess(expected_factor(m, 20.0, 0.8, bed=0.35)[0], expected_factor(m, 20.0, 0.8, bed=1.0)[0])
        self.assertBed(m, 20.0, 0.8, 0.35)

    def test_falloff_with_depth(self):
        m = caustic_water()
        self.assertLess(expected_factor(m, 90.0, 0.8)[0], expected_factor(m, 20.0, 0.8)[0])
        self.assertBed(m, 90.0, 0.8, 1.0)


class TestSunlit(unittest.TestCase):
    def setUp(self):
        self.made = []

    def tearDown(self):
        for item in reversed(self.made):
            if isinstance(item, bpy.types.Object):
                bpy.data.objects.remove(item)
            elif isinstance(item, bpy.types.Mesh):
                bpy.data.meshes.remove(item)
            elif isinstance(item, bpy.types.Material):
                bpy.data.materials.remove(item)

    def mesh(self, name, verts, faces, mat=None):
        me = bpy.data.meshes.new(name)
        me.from_pydata(verts, [], faces)
        if mat is not None:
            me.materials.append(mat)
        obj = bpy.data.objects.new(name, me)
        obj.location = (5000, 0, 0)          # away from the startup cube
        bpy.context.scene.collection.objects.link(obj)
        self.made += [me, obj]
        return me

    def material(self, name, shader="csgo_lightmappedgeneric", blended=False, albedo=None):
        mat = bpy.data.materials.new(name)
        mat["cs_map_shader"] = shader
        if albedo is not None:
            mat.use_nodes = True
            bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
            bsdf.inputs["Base Color"].default_value = (albedo, albedo, albedo, 1.0)
        if blended:
            mat.surface_render_method = "BLENDED"
        self.made.append(mat)
        return mat

    def sunlit(self, roof_blended=False, bank=False, sun=UP, sun_color=(1.0, 1.0, 1.0)):
        wmat = self.material("water test", water_depth.SHADER)
        if bank:
            quad = [(-100, -100, 0), (300, -100, 0), (300, 100, 0), (-100, 100, 0)]
        else:
            quad = [(-100, -100, 0), (100, -100, 0), (100, 100, 0), (-100, 100, 0)]
        wm = self.mesh("water test", quad, [(0, 1, 2, 3)], wmat)
        self.mesh("bed test", [(-500, -500, -12), (500, -500, -12), (500, 500, -12), (-500, 500, -12)],
                  [(0, 1, 2, 3)], self.material("bed test", albedo=0.25))
        if bank:
            # a bank over the water for x > 100: the bed below it is hidden
            self.mesh("bank test", [(100, -500, 20), (900, -500, 20), (900, 500, 20), (100, 500, 20)],
                      [(0, 1, 2, 3)], self.material("bank test"))
        else:
            # a roof high above the half x < -30, its underside facing down
            self.mesh("roof test", [(-500, -500, 300), (-30, -500, 300), (-30, 500, 300), (-500, 500, 300)],
                      [(3, 2, 1, 0)], self.material("roof test", blended=roof_blended))
        self.assertEqual(water_depth.add_depth(bpy.context.scene, {wm}, 1.0, sun=sun, sun_color=sun_color), 1)
        lit = np.zeros(len(wm.vertices), np.float32)
        wm.attributes[water_depth.BED_LIGHT].data.foreach_get("value", lit)
        return np.array([v.co.x for v in wm.vertices]), lit

    def test_shadow_of_a_roof(self):
        x, lit = self.sunlit()
        self.assertTrue((lit[x < -40] == 0.0).all())
        np.testing.assert_allclose(lit[x > -20], 0.25, rtol=1e-4)

    def test_blended_roof_casts_no_shadow(self):
        _x, lit = self.sunlit(roof_blended=True)
        np.testing.assert_allclose(lit, 0.25, rtol=1e-4)

    def test_bed_under_the_bank_takes_the_open_water(self):
        # vertices under the bank see its underside: their value comes from
        # the open water next to them, not from the shadow
        x, lit = self.sunlit(bank=True)
        np.testing.assert_allclose(lit[x <= 100], 0.25, rtol=1e-4)
        near = (x > 100) & (x < 100 + water_depth.GRID)
        self.assertTrue(near.any())
        np.testing.assert_allclose(lit[near], 0.25, rtol=1e-4)

    def test_bed_light_is_albedo_times_sun(self):
        # bed albedo 0.25, sun luma 2: 0.5 in the sun, 0 under the roof
        x, bed = self.sunlit(sun_color=(2.0, 2.0, 2.0))
        np.testing.assert_allclose(bed[x > -20], 0.5, rtol=1e-4)
        self.assertTrue((bed[x < -40] == 0.0).all())

    def test_bed_light_follows_the_sun_angle(self):
        sun = (0.6, 0.0, 0.8)
        x, bed = self.sunlit(sun=sun, roof_blended=True)
        np.testing.assert_allclose(bed, 0.25 * 0.8, rtol=1e-4)

    def test_albedo_from_the_color_texture(self):
        mat = self.material("albedo test")
        mat.use_nodes = True
        img = bpy.data.images.new("albedo test", 2, 2)
        img.colorspace_settings.name = "sRGB"
        img.pixels.foreach_set(np.tile(np.array([0.5, 0.5, 0.5, 1.0], np.float32), 4))
        try:
            node = mat.node_tree.nodes.new("ShaderNodeTexImage")
            node.image = img
            node.label = "g_tColor1"
            luma = water_depth.albedo_luma(mat, {})
            self.assertAlmostEqual(luma, ((0.5 + 0.055) / 1.055) ** 2.4, delta=0.01)
        finally:
            bpy.data.images.remove(img)


if __name__ == "__main__":
    unittest.main()
