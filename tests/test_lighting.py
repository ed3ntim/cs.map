# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Light entities, sky projection and tone mapping (no game files needed)."""

import math
import unittest

import bpy
import numpy as np

from cs_map.importer import lighting
from cs_map.library import sky
from cs_map.source2 import lights as L


def light(cls, **kw):
    ent = {"classname": cls, "origin": [100.0, 0.0, 50.0], "angles": [0.0, 0.0, 0.0],
           "color": [255, 255, 255], "brightness": 0.0, "enabled": True, "directlight": "1",
           "castshadows": "2", "range": 500.0, "size_params": [2.0, 24.0, 0.2]}
    ent.update(kw)
    return ent


class TestLights(unittest.TestCase):
    def test_direction(self):
        # Blender lights shine along local -Z; Source along +X of the angles
        lt = L.from_entity(light("light_omni2", angles=[0.0, 90.0, 0.0], outer_angle=45.0))
        fwd = lt.matrix[:3, :3] @ np.array([0.0, 0.0, -1.0])
        np.testing.assert_allclose(fwd, [0.0, 1.0, 0.0], atol=1e-9)
        down = L.from_entity(light("light_barn", angles=[90.0, 0.0, 0.0]))
        np.testing.assert_allclose(down.matrix[:3, :3] @ [0.0, 0.0, -1.0], [0.0, 0.0, -1.0], atol=1e-9)
        np.testing.assert_allclose(lt.matrix[:3, 3], [100.0, 0.0, 50.0])

    def test_kinds(self):
        self.assertEqual(L.from_entity(light("light_omni2", outer_angle=180.0)).kind, "POINT")
        spot = L.from_entity(light("light_omni2", outer_angle=40.0, inner_angle=20.0))
        self.assertEqual(spot.kind, "SPOT")
        self.assertAlmostEqual(spot.spot_size, math.radians(80.0))
        self.assertAlmostEqual(spot.spot_blend, 0.5)
        rect = L.from_entity(light("light_rect", size_params=[4.0, 16.0, 0.2]))
        self.assertEqual((rect.kind, rect.size), ("AREA", (16.0, 4.0)))
        # x / y are half extents on the near plane 1 / z in front of the
        # frustum's eye: tan(half angle) = x z
        barn = L.from_entity(light("light_barn", size_params=[5.0, 10.0, 0.2], range=1e9))
        self.assertAlmostEqual(barn.spot_size, 2.0 * math.atan(2.0))
        self.assertAlmostEqual(barn.spot_scale[0], 1.0)
        self.assertAlmostEqual(barn.spot_scale[1], 0.5)
        # de_train: a lamp with x = 32 is a 53 degree cone, not a hemisphere
        wide = L.from_entity(light("light_barn", size_params=[32.38, 32.73, 0.015488], range=1e9))
        self.assertAlmostEqual(math.degrees(wide.spot_size), 2.0 * math.degrees(math.atan(32.73 * 0.015488)), places=3)
        self.assertLess(math.degrees(wide.spot_size), 60.0)
        sun = L.from_entity({"classname": "light_environment", "brightness": 2.5, "angles": [50.0, 43.0, 0.0],
                             "color": [255, 255, 255], "angulardiameter": 0.25})
        self.assertEqual(sun.kind, "SUN")
        self.assertAlmostEqual(sun.intensity, 2.5)

    def test_skipped(self):
        self.assertIsNone(L.from_entity(light("light_rect", directlight="0")))
        self.assertIsNone(L.from_entity(light("light_rect", enabled=False)))
        self.assertIsNone(L.from_entity({"classname": "env_sky"}))
        self.assertFalse(L.from_entity(light("light_rect", castshadows="0")).shadows)

    def test_baked(self):
        # directlight 1 is in the irradiance lightmap, unless it has a shadow channel
        self.assertTrue(L.from_entity(light("light_rect")).baked)
        self.assertFalse(L.from_entity(light("light_barn", directlight="3", bakedshadowindex="1")).baked)
        self.assertFalse(L.from_entity(light("light_omni2", directlight="2")).baked)
        sun = L.from_entity(light("light_environment", bakedshadowindex="0"))
        self.assertFalse(sun.baked)

    def test_energy(self):
        # brightness in stops: the game irradiance 100 units away, times pi for Blender
        lt = L.from_entity(light("light_omni2", brightness=1.0, brightnessscale=0.5))
        self.assertAlmostEqual(lt.intensity, 1.0)
        meters = L.blender_energy(lt, L.INCH)
        self.assertAlmostEqual(meters, 2.54 ** 2 * 4.0 * math.pi * math.pi)
        # in inches the same light needs 1 / 0.0254^2 more power
        self.assertAlmostEqual(L.blender_energy(lt, 1.0), meters * L.INCH ** 2)
        rect = L.from_entity(light("light_rect"))
        self.assertAlmostEqual(L.blender_energy(rect, L.INCH), L.AREA_GAIN * math.pi * math.pi)

    def test_barn_beam(self):
        # the spot at the luminaire has the beam's width and brightness at half the range
        size, reach = (16.0, 8.0, 0.035), 740.0
        lt = L.from_entity(light("light_barn", size_params=list(size), range=reach, brightness=0.0))
        eye, d = 1.0 / size[2], reach * 0.5
        self.assertAlmostEqual(lt.gain / (d * L.INCH) ** 2, ((eye + 100.0) / (eye + d)) ** 2)
        self.assertAlmostEqual(math.tan(lt.spot_size * 0.5) * d, size[0] * (eye + d) / eye)
        # parallel rays: no falloff, the width of the luminaire
        flat = L.from_entity(light("light_barn", size_params=[16.0, 16.0, 0.0], range=reach, brightness=0.0))
        self.assertAlmostEqual(flat.gain / (d * L.INCH) ** 2, 1.0)
        self.assertAlmostEqual(math.tan(flat.spot_size * 0.5) * d, 16.0)

    def test_barn_focus(self):
        # fitting the cone to another distance is the same as building it there
        ent = light("light_barn", size_params=[32.0, 32.0, 0.0155], range=700.0, lightcookie="")
        lt, near = L.from_entity(ent), L.from_entity({**ent, "range": 240.0})
        wide = lt.spot_size
        L.focus(lt, 120.0)
        self.assertGreater(lt.spot_size, wide)
        self.assertAlmostEqual(lt.spot_size, near.spot_size)
        self.assertAlmostEqual(lt.gain, near.gain)

    def test_barn_eye(self):
        # seen from the eye the spot has the beam's width and brightness at every distance
        size = (32.0, 32.0, 0.0155)
        lt = L.from_entity(light("light_barn", size_params=list(size), range=700.0, brightness=0.0, soft_x=0.0))
        at, back = lt.matrix[:3, 3].copy(), 1.0 / size[2]
        shape = L.fit_spot(tuple(L.soft_edge(0.0)))
        L.to_eye(lt)
        self.assertAlmostEqual(float(np.linalg.norm(lt.matrix[:3, 3] - at)), back, places=3)
        self.assertAlmostEqual(math.tan(lt.spot_size / 2) * (back + 50.0) / shape[0], size[0] * (1 + size[2] * 50.0), places=2)
        peak = lt.gain / shape[2] / ((back + L.REFERENCE_DISTANCE) * L.INCH) ** 2
        self.assertAlmostEqual(peak, 1.0, places=5)
        flat = L.from_entity(light("light_barn", size_params=[16.0, 16.0, 0.0], range=700.0))
        self.assertIsNone(L.eye(flat))

    def test_lamp_does_not_shade_itself(self):
        """The spot moves behind the lamp, what stands there leaves its light alone,
        unless it is also lit by it."""
        scene, made = bpy.context.scene, []

        def wall(name, x):
            me = bpy.data.meshes.new(name)
            me.from_pydata([(x, -90, -90), (x, 90, -90), (x, 90, 90), (x, -90, 90)], [], [(0, 1, 2, 3)])
            obj = bpy.data.objects.new(name, me)
            obj.location.y = 5000.0         # away from other objects
            scene.collection.objects.link(obj)
            made.append(obj)
            return obj
        try:
            names = [wall(*w).name for w in (("housing", -20.0), ("target", 200.0))]
            for extra in (False, True):
                if extra:       # the same object behind the lamp and in its beam
                    me = made[0].data
                    me.clear_geometry()
                    me.from_pydata([(x, y, z) for x in (-20, 100) for y, z in ((-90, -90), (90, -90), (90, 90), (-90, 90))],
                                   [], [(0, 1, 2, 3), (4, 5, 6, 7)])
                bpy.context.view_layer.update()
                lt = L.from_entity(light("light_barn", origin=[0.0, 5000.0, 0.0], size_params=[8.0, 8.0, 0.02], range=400.0))
                lighting.place_spots([lt], scene, bpy.context.evaluated_depsgraph_get(), 1.0)
                self.assertEqual(list(lt.housing), [] if extra else names[:1])
                self.assertAlmostEqual(float(lt.matrix[0, 3]), 0.0 if extra else -50.0, places=3)
        finally:
            for obj in made:
                bpy.data.meshes.remove(obj.data)

    def test_barn_shear(self):
        # angles 0: the beam runs along +X, shear moves its far end to +Y and +Z
        lt = L.from_entity(light("light_barn", size_params=[16.0, 16.0, 0.1], range=200.0, shear=[100.0, -50.0]))
        axis = -lt.matrix[:3, 2]
        np.testing.assert_allclose(axis / axis[0], [1.0, 0.5, -0.25], atol=1e-9)
        np.testing.assert_allclose(lt.matrix[:3, :3].T @ lt.matrix[:3, :3], np.identity(3), atol=1e-9)

    def test_spot_shape(self):
        # a soft beam becomes a soft spot of about the same light, a hard one keeps its edge
        for profile in (L.soft_edge(0.5), L.soft_edge(0.05), 0.4 * L.soft_edge(0.8)):
            wide, blend, gain = L.fit_spot(tuple(profile))
            np.testing.assert_allclose(gain * L._spot_mask(wide, blend), profile, atol=0.2)
        self.assertLess(L.fit_spot(tuple(L.soft_edge(0.05)))[1], 0.2)
        self.assertAlmostEqual(L.fit_spot(tuple(L.soft_edge(0.05)))[2], 1.0, places=1)

    def test_color(self):
        lt = L.from_entity(light("light_omni2", color=[255, 128, 0]))
        self.assertAlmostEqual(lt.color[0], 1.0)
        self.assertAlmostEqual(lt.color[1], 0.2158605, places=5)
        self.assertEqual(lt.color[2], 0.0)

    def test_sky_setup(self):
        ents = [{"classname": "env_sky", "targetname": "vis", "skyname": "a.vmat"},
                {"classname": "env_sky", "targetname": "lit", "skyname": "b.vmat"},
                {"classname": "light_environment", "skytexture": "lit"}]
        lit, vis, env = L.sky_setup(ents)
        self.assertEqual((lit["skyname"], vis["skyname"]), ("b.vmat", "a.vmat"))
        lit, vis, env = L.sky_setup(ents[:1])
        self.assertIs(lit, vis)
        self.assertIsNone(env)

    def test_sky_of_the_3d_skybox(self):
        # poseidon: lit with one sky, the 3D skybox map draws another
        ents = [{"classname": "env_sky", "targetname": "s", "skyname": "lit.vmat"},
                {"classname": "light_environment", "skytexture": "s"}]
        lit, vis, _env = L.sky_setup(ents, [{"classname": "env_sky", "skyname": "off.vmat", "StartDisabled": True},
                                            {"classname": "env_sky", "skyname": "drawn.vmat"}])
        self.assertEqual((lit["skyname"], vis["skyname"]), ("lit.vmat", "drawn.vmat"))
        # the same sky is one sky, unless it is turned (mirage)
        lit, vis, _env = L.sky_setup(ents, [{"classname": "env_sky", "skyname": "lit.vmat", "angles": "0 0 0"}])
        self.assertIs(lit, vis)
        lit, vis, _env = L.sky_setup(ents, [{"classname": "env_sky", "skyname": "lit.vmat", "angles": "0 146 0"}])
        self.assertEqual(vis["angles"], "0 146 0")

    def test_sky_setup_disabled_light_sky(self):
        # inferno: the lighting sky (Hosek-Wilkie) is a disabled env_sky
        # that only light_environment.skytexture names; the visible one is on
        ents = [{"classname": "env_sky", "targetname": "vis", "skyname": "a.vmat", "StartDisabled": False},
                {"classname": "env_sky", "targetname": "lit", "skyname": "b.vmat", "StartDisabled": True},
                {"classname": "light_environment", "skytexture": "lit"}]
        lit, vis, env = L.sky_setup(ents)
        self.assertEqual((lit["skyname"], vis["skyname"]), ("b.vmat", "a.vmat"))
        # a disabled sky nobody names stays out
        lit, vis, env = L.sky_setup(ents[:2])
        self.assertEqual((lit["skyname"], vis["skyname"]), ("a.vmat", "a.vmat"))


class TestFog(unittest.TestCase):
    GRADIENT = {"classname": "env_gradient_fog", "fogcolor": [255, 0, 0], "fogstart": 200.0, "fogend": 3000.0,
                "fogmaxopacity": 0.4, "fogstrength": 0.5}
    CUBE = {"classname": "env_cubemap_fog", "cubemapfogstartdistance": 512.0, "cubemapfogenddistance": 9000.0,
            "cubemapfogmaxopacity": 0.5, "cubemapfogfalloffexponent": 1.3, "cubemapfogsource": "2",
            "cubemapfogskymaterial": "materials/skybox/sky_de_dust2.vmat"}

    def test_cubemap_fog(self):
        f = L.cubemap_fog([self.GRADIENT, self.CUBE])
        self.assertEqual(f.sky_material, "materials/skybox/sky_de_dust2.vmat")
        self.assertEqual(f.opacity(100.0), 0.0)
        self.assertAlmostEqual(f.opacity(9000.0), 0.5)
        self.assertAlmostEqual(f.opacity(50000.0), 0.5)
        self.assertAlmostEqual(f.opacity(4756.0), 0.5 * 0.5 ** 1.3)

    def test_gradient_fog(self):
        f = L.gradient_fog([self.GRADIENT])
        self.assertEqual(f.color, (0.5, 0.0, 0.0))      # the strength brightens, it does not cover
        self.assertAlmostEqual(f.max_opacity, 0.4)
        self.assertIsNone(L.gradient_fog([dict(self.GRADIENT, StartDisabled=True)]))

    def test_height(self):
        ent = dict(self.GRADIENT, heightfog=True, fogstartheight=-500.0, fogendheight=200.0, fogverticalexponent=2.0)
        f = L.gradient_fog([ent])
        self.assertAlmostEqual(f.opacity(3000.0, -900.0), 0.4)      # full below the start height
        self.assertAlmostEqual(f.opacity(3000.0, -150.0), 0.1)
        self.assertEqual(f.opacity(3000.0, 300.0), 0.0)
        self.assertIsNone(L.gradient_fog([dict(ent, heightfog=False)]).height)
        self.assertIsNone(L.gradient_fog([dict(ent, fogendheight=-500.0)]).height)

    def test_both_fogs_and_the_skybox(self):
        own = dict(self.GRADIENT, fogcolor=[0, 0, 255])
        here, sky = L.fog([self.CUBE, self.GRADIENT])
        self.assertEqual([f.sky_material != "" for f in here], [False, True])       # gradient first
        self.assertEqual([f.color for f in sky], [f.color for f in here])           # the map's fog without its own
        here, sky = L.fog([self.CUBE, self.GRADIENT], [own, dict(self.CUBE, cubemapfogmaxopacity=0.1)])
        self.assertEqual((here[0].color, sky[0].color), ((0.5, 0.0, 0.0), (0.0, 0.0, 0.5)))
        self.assertEqual(sky[1].max_opacity, 0.5)
        self.assertEqual(L.fog([]), ([], []))

    def test_cubemap_fog_from_sky_entity(self):
        # cubemapfogsource 1: color from the sky entity, not a grey fallback
        ents = [{"classname": "env_sky", "targetname": "light_sky", "skyname": "materials/skybox/light.vmat"},
                {"classname": "env_sky", "targetname": "view_sky", "skyname": "materials/skybox/view.vmat",
                 "brightnessscale": 1.5, "angles": [0.0, 30.0, 0.0]},
                {"classname": "env_cubemap_fog", "cubemapfogsource": "1", "cubemapfogskyentity": "view_sky",
                 "cubemapfogskymaterial": "materials/skybox/own.vmat"}]
        f = L.cubemap_fog(ents)
        self.assertEqual((f.sky_material, f.brightness, f.yaw), ("materials/skybox/view.vmat", 1.5, 30.0))
        ents[2]["cubemapfogsource"] = "2"
        f = L.cubemap_fog(ents)
        self.assertEqual((f.sky_material, f.brightness, f.yaw), ("materials/skybox/own.vmat", 1.0, 0.0))
        ents[2].update(cubemapfogskymaterial=None, cubemapfogskyentity="missing")
        self.assertIsNone(L.cubemap_fog(ents))


class TestToneMap(unittest.TestCase):
    LINEAR = {"m_flShoulderStrength": 0.0, "m_flLinearStrength": 0.0009, "m_flLinearAngle": 0.0009,
              "m_flToeStrength": 1.0, "m_flToeNum": 1.0, "m_flToeDenom": 1.0, "m_flWhitePoint": 1.649}
    FILMIC = {"m_flShoulderStrength": 0.15, "m_flLinearStrength": 0.5, "m_flLinearAngle": 0.1,
              "m_flToeStrength": 0.2, "m_flToeNum": 0.02, "m_flToeDenom": 0.3, "m_flWhitePoint": 4.0}

    def test_hable(self):
        for p in (self.LINEAR, self.FILMIC):
            self.assertAlmostEqual(L.hable(p["m_flWhitePoint"], p), 1.0)
        # dust2 style curve is linear up to the white point
        self.assertAlmostEqual(L.hable(0.5, self.LINEAR), 0.5 / 1.649, places=3)

    def test_hable_rational(self):
        # the compositor form gives the same curve, also deep in the shadows
        for p in (self.LINEAR, self.FILMIC):
            n1, n0, a, b, df, k = L.hable_rational(p)
            for v in (1e-4, 0.01, 0.18, 1.0, 3.0, p["m_flWhitePoint"]):
                got = v * (n1 * v + n0) / (a * v * v + b * v + df) * k
                self.assertAlmostEqual(got / L.hable(v, p), 1.0, places=4)

    def test_color_correction(self):
        n = 2
        raw = bytes(range(n ** 3 * 4))
        data = {"m_bHasColorCorrection": True, "m_nColorCorrectionVolumeDim": n,
                "m_colorCorrectionVolumeData": raw}
        self.assertEqual(L.color_correction(data), (n, raw))
        self.assertIsNone(L.color_correction(dict(data, m_bHasColorCorrection=False)))
        self.assertIsNone(L.color_correction(dict(data, m_nColorCorrectionVolumeDim=3)))   # size mismatch
        self.assertIsNone(L.color_correction(None))

    def test_view(self):
        view, stops = L.view_settings(self.LINEAR, 1.0)
        self.assertEqual(view, "Standard")
        self.assertEqual(stops, 0.0)
        view, stops = L.view_settings(self.FILMIC, 2.0)
        self.assertEqual(view, "Khronos PBR Neutral")
        self.assertEqual(stops, 1.0)
        self.assertEqual(L.view_settings(None, 1.0), ("Khronos PBR Neutral", 0.0))

    def test_exposure(self):
        ents = [{"classname": "post_processing_volume", "master": False, "minexposure": 3.0, "maxexposure": 3.0},
                {"classname": "post_processing_volume", "master": True, "minexposure": 0.8, "maxexposure": 1.2}]
        self.assertEqual(L.exposure_range(ents), (0.8, 1.2))
        self.assertAlmostEqual(L.exposure(ents), 1.0)
        self.assertEqual(L.exposure_range([]), (1.0, 1.0))
        # nuke: max below min, the game stays at min
        self.assertEqual(L.exposure_range([dict(ents[1], minexposure=1.0, maxexposure=0.85)]), (1.0, 1.0))
        self.assertEqual(L.exposure_range([dict(ents[1], enableexposure=False)]), (1.0, 1.0))


class TestSky(unittest.TestCase):
    def test_equirect_faces(self):
        # one color per face: index 0..5 = +X, -X, +Y, -Y, +Z, -Z
        faces = np.zeros((6, 4, 4, 1), np.float32)
        for i in range(6):
            faces[i] = i
        eq = sky.equirect(faces, 32)[..., 0]
        self.assertEqual(eq.shape, (16, 32))
        self.assertEqual(eq[0, 5], 4)      # top row: up
        self.assertEqual(eq[-1, 5], 5)     # bottom row: down
        # Blender: u = 0.5 - atan2(y, x) / 2pi -> center column looks along +X
        # (test_fog_render checks the same against a rendered world)
        self.assertEqual(eq[8, 16], 0)
        self.assertEqual(eq[8, 0], 1)      # left / right edge: -X
        self.assertEqual(eq[8, 24], 3)     # u = 0.75: -Y
        self.assertEqual(eq[8, 8], 2)      # u = 0.25: +Y

    def test_displayed_sky(self):
        # squared, but the sun (HDR values) keeps its brightness
        np.testing.assert_allclose(sky.displayed(np.array([-1.0, 0.0, 0.5, 1.0, 400.0])),
                                   (0.0, 0.0, 0.25, 1.0, 400.0))

    def test_face_orientation(self):
        # cube rules on +X: s = (-z / x + 1) / 2, t = (-y / x + 1) / 2
        face, s, t = sky._face_uv(np.array([1.0]), np.array([0.0]), np.array([0.0]))
        self.assertEqual((int(face[0]), s[0], t[0]), (0, 0.5, 0.5))
        face, s, t = sky._face_uv(np.array([1.0]), np.array([0.0]), np.array([0.5]))
        self.assertEqual(int(face[0]), 0)
        self.assertAlmostEqual(s[0], 0.25)   # sc = -z


if __name__ == "__main__":
    unittest.main()


class TestProbes(unittest.TestCase):
    def ent(self, **kw):
        e = {"classname": "env_combined_light_probe_volume", "origin": [100.0, 0.0, 0.0],
             "angles": [0.0, 0.0, 0.0], "box_mins": [-50.0, -50.0, 0.0], "box_maxs": [50.0, 50.0, 40.0],
             "light_probe_size_x": 10, "light_probe_size_y": 10, "light_probe_size_z": 4,
             "light_probe_atlas_x": 2, "light_probe_atlas_Y": 1, "light_probe_atlas_Z": 1,
             "lightprobetexture": "maps/x/lightmaps/env_light_probe_volume_atlas.vtex"}
        e.update(kw)
        return e

    def test_volumes_and_cells(self):
        from cs_map.source2 import probes
        big = self.ent(box_mins=[-500.0, -500.0, -100.0], box_maxs=[500.0, 500.0, 400.0])
        vols = probes.volumes([self.ent(), big, {"classname": "light_rect"}])
        self.assertEqual(len(vols), 2)
        # the smaller (more detailed) volume wins where both contain the point
        self.assertIs(probes.find(vols, (100.0, 0.0, 10.0)), vols[0])
        self.assertIs(probes.find(vols, (400.0, 0.0, 10.0)), vols[1])
        self.assertIsNone(probes.find(vols, (5000.0, 0.0, 0.0)))
        # cell centers: 10 cells over 100 units, offset by the atlas position
        self.assertEqual(list(vols[0].cell((55.0, -45.0, 39.0))), [2, 1, 4])
        self.assertEqual(list(vols[0].cell((149.0, 49.0, 0.0))), [11, 10, 1])

    def test_cubemaps(self):
        from cs_map.source2 import probes
        # box cubemap: radius to the farthest corner seen from the origin
        cubes = probes.cubemaps([self.ent(), {"classname": "env_cubemap", "origin": [1.0, 2.0, 3.0],
                                              "influenceradius": 300.0},
                                 {"classname": "env_cubemap", "origin": [0.0, 0.0, 0.0]},
                                 self.ent(StartDisabled=True), {"classname": "light_rect"}])
        self.assertEqual(len(cubes), 2)
        self.assertEqual(list(cubes[0].origin), [100.0, 0.0, 0.0])
        self.assertAlmostEqual(cubes[0].radius, math.sqrt(50 ** 2 + 50 ** 2 + 40 ** 2))
        self.assertAlmostEqual(cubes[1].radius, 300.0)
        # rotation of the box does not change the reach
        turned = probes.cubemaps([self.ent(angles=[0.0, 45.0, 0.0])])[0]
        self.assertAlmostEqual(turned.radius, cubes[0].radius)

    def test_cubemap_box(self):
        from cs_map.source2 import probes
        # a capture point near one end of the room
        c = probes.cubemaps([self.ent(origin=[0.0, 0.0, 0.0], box_mins=[-10.0, -50.0, 0.0],
                                      box_maxs=[90.0, 50.0, 40.0])])[0]
        at, half = c.fit()
        self.assertEqual((list(at), list(half)), ([40.0, 0.0, 20.0], [50.0, 50.0, 20.0]))
        # blocked half way: never reaches out of the box
        at, half = c.fit(lambda a, b: 0.5)
        self.assertEqual((list(at), list(half)), ([10.0, 0.0, 5.0], [20.0, 50.0, 5.0]))
        # the box of a whole map keeps its capture point
        big = probes.cubemaps([self.ent(origin=[1.0, 2.0, 3.0], box_mins=[-6000.0, -5000.0, -700.0],
                                        box_maxs=[7000.0, 8000.0, 3000.0])])[0]
        at, half = big.fit()
        self.assertEqual((list(at), list(half)), ([1.0, 2.0, 3.0], [7000.0, 8000.0, 3000.0]))
        self.assertIsNone(probes.cubemaps([{"classname": "env_cubemap", "influenceradius": 3.0,
                                            "origin": [0.0, 0.0, 0.0]}])[0].box)

    def test_reflection_probe_objects(self):
        import bpy
        from cs_map.importer import lighting
        from cs_map.source2 import probes
        cubes = probes.cubemaps([self.ent(angles=[0.0, 90.0, 0.0]),
                                 {"classname": "env_cubemap", "origin": [0.0, 0.0, 0.0], "influenceradius": 300.0}])
        col = bpy.data.collections.new("probes")
        box, ball = lighting.reflection_probes(cubes, 0.1, col)
        self.assertEqual((box.data.influence_type, ball.data.influence_type)[0], "BOX")
        self.assertNotEqual(ball.data.influence_type, "BOX")
        # full strength up to the edge of the box
        for a, b in zip(box.scale, (5.0, 5.0, 2.0)):
            self.assertAlmostEqual(a * (1.0 - box.data.falloff), b, places=5)
        self.assertAlmostEqual(box.location.z, 2.0, places=5)
        self.assertAlmostEqual(ball.data.influence_distance, 30.0, places=4)

    def test_ambient_slabs(self):
        from cs_map.source2 import probes
        vol = probes.volumes([self.ent()])[0]
        atlas = np.zeros((6 * 6, 12, 14, 3), np.float32)
        x, y, z = vol.cell((100.0, 0.0, 20.0))
        for s in range(6):
            atlas[s * 6 + z, y, x] = s
        vals = probes.ambient(atlas, vol, (100.0, 0.0, 20.0))
        self.assertEqual(list(vals[:, 0]), [0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertEqual(probes.DIRECTIONS.index("+Z"), 2)
        self.assertEqual(probes.DIRECTIONS.index("-Z"), 5)

    def test_ambient_many(self):
        from cs_map.source2 import probes
        big = self.ent(box_mins=[-500.0, -500.0, -100.0], box_maxs=[500.0, 500.0, 400.0],
                       light_probe_atlas_x=0, light_probe_atlas_Y=0, light_probe_atlas_Z=0)
        vols = probes.volumes([self.ent(), big])
        atlas = np.zeros((6 * 6, 12, 14, 3), np.float32)
        pts = [(100.0, 0.0, 20.0), (400.0, 0.0, 20.0), (9000.0, 0.0, 0.0)]
        for p in pts[:2]:
            v = probes.find(vols, p)
            x, y, z = v.cell(p)
            atlas[2 * 6 + z, y, x] = 7.0
        vals, inside = probes.ambient_many(lambda path: atlas, vols, pts)
        self.assertEqual(list(inside), [True, True, False])
        self.assertEqual(float(vals[0, 2, 0]), 7.0)
        self.assertEqual(float(vals[1, 2, 0]), 7.0)
        self.assertEqual(float(vals[2, 2, 0]), 0.0)
        # same as the single point version
        self.assertEqual(float(probes.ambient(atlas, vols[0], pts[0])[2][0]), 7.0)
