# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Particle systems: vpcf DATA to emitter spec, spawn sampling, motion."""

import unittest

import numpy as np

from cs_map.source2 import particles as P


def lit(x):
    return {"m_nType": "PF_TYPE_LITERAL", "m_flLiteralValue": x}


def rnd(lo, hi):
    return {"m_nType": "PF_TYPE_RANDOM_UNIFORM", "m_flLiteralValue": 0.0, "m_flRandomMin": lo, "m_flRandomMax": hi}


def vlit(v):
    return {"m_nType": "PVEC_TYPE_LITERAL", "m_vLiteralValue": list(v)}


# like particles/rain_fx/rain_volume.vpcf
VOLUME = {
    "m_Emitters": [{"_class": "C_OP_ContinuousEmitter", "m_flEmitRate": lit(4000.0)}],
    "m_Initializers": [
        {"_class": "C_INIT_CreateWithinSphereTransform", "m_fRadiusMax": 70.0},
        {"_class": "C_INIT_InitFloat", "m_InputValue": rnd(0.15, 0.5)},                     # radius
        {"_class": "C_INIT_VelocityRandom", "m_LocalCoordinateSystemSpeedMin": vlit((0, 50, -120)),
         "m_LocalCoordinateSystemSpeedMax": vlit((50, 0, -80))},
        {"_class": "C_INIT_InitFloat", "m_InputValue": 0.1, "m_nOutputField": 1},             # life
        {"_class": "C_INIT_ScaleVelocity", "m_vecScale": {"m_nType": "PVEC_TYPE_RANDOM_UNIFORM",
                                                          "m_vRandomMin": [1, 1, 2.5], "m_vRandomMax": [1, 1, 3.5]}},
        {"_class": "C_INIT_InitFloat", "m_InputValue": rnd(0.4, 0.8), "m_nOutputField": 7},  # alpha
        {"_class": "C_INIT_InitFloat", "m_InputValue": rnd(0.04, 0.1), "m_nOutputField": 10},
        {"_class": "C_INIT_RandomSequence", "m_nSequenceMax": 16},
    ],
    "m_Operators": [{"_class": "C_OP_Decay"}, {"_class": "C_OP_BasicMovement"}],
    "m_Renderers": [
        {"_class": "C_OP_RenderTrails", "m_flLengthScale": 0.45, "m_flAlphaScale": lit(0.004),
         "m_nOutputBlendMode": "PARTICLE_OUTPUT_BLEND_MODE_ADD"},
        {"_class": "C_OP_RenderTrails", "m_flLengthScale": 0.15, "m_flAlphaScale": 0.2, "m_bRefract": True},
    ],
}

# like particles/rain_fx/rain_edge.vpcf
EDGE = {
    "m_Emitters": [{"_class": "C_OP_ContinuousEmitter", "m_flEmitRate": 40.0}],
    "m_Initializers": [
        {"_class": "C_INIT_CreateWithinBox", "m_vecMin": vlit((-80, -2, -20)), "m_vecMax": vlit((80, 2, 0)),
         "m_bLocalSpace": True},
        {"_class": "C_INIT_InitFloat", "m_InputValue": rnd(0.1, 0.4)},
        {"_class": "C_INIT_InitFloat", "m_InputValue": 2.0, "m_nOutputField": 1},
    ],
    "m_Operators": [{"_class": "C_OP_Decay"},
                    {"_class": "C_OP_BasicMovement", "m_Gravity": vlit((0, 0, -200))}],
    "m_Renderers": [{"_class": "C_OP_RenderTrails", "m_flLengthScale": 0.5, "m_flAlphaScale": 0.03}],
}

# like particles/rain_fx/rain_edge_ground.vpcf: splashes, sprites only
SPLASH = {
    "m_Emitters": [{"_class": "C_OP_ContinuousEmitter", "m_flEmitRate": 20.0}],
    "m_Operators": [{"_class": "C_OP_InterpolateRadius"}],
    "m_Renderers": [{"_class": "C_OP_RenderSprites"}],
}

# the same with its texture, like rain_volume_ground.vpcf
SPLASH_SPRITE = {
    "m_Emitters": [{"_class": "C_OP_ContinuousEmitter", "m_flEmitRate": 20.0}],
    "m_Initializers": [
        {"_class": "C_INIT_CreateWithinBox", "m_vecMin": vlit((-50, -50, 0)), "m_vecMax": vlit((50, 50, 0))},
        {"_class": "C_INIT_InitFloat", "m_InputValue": rnd(3.0, 8.0)},
        {"_class": "C_INIT_InitFloat", "m_InputValue": rnd(0.4, 0.6), "m_nOutputField": 1},
        {"_class": "C_INIT_InitFloat", "m_InputValue": rnd(0.0, 30.0), "m_nOutputField": 4},
    ],
    "m_Operators": [{"_class": "C_OP_Decay"},
                    {"_class": "C_OP_InterpolateRadius", "m_flStartScale": 0.0, "m_flEndScale": 4.0}],
    "m_Renderers": [{"_class": "C_OP_RenderSprites",
                     "m_vecTexturesInput": [{"m_hTexture": "materials\\particle\\splash.vtex"}],
                     "m_flAlphaScale": 0.5, "m_flCenterYOffset": 1.0, "m_flSelfIllumAmount": 0.25,
                     "m_flDiffuseAmount": 0.25, "m_nOutputBlendMode": "PARTICLE_OUTPUT_BLEND_MODE_ADD",
                     "m_nAnimationType": "ANIMATION_TYPE_FIT_LIFETIME", "m_flAnimationRate": 1.0}],
}


class TestParse(unittest.TestCase):
    def test_volume(self):
        e = P.parse(VOLUME, "rain_volume")
        self.assertTrue(e.drawable)
        self.assertEqual(e.rate, 4000.0)
        self.assertEqual(e.life, (0.1, 0.1))
        self.assertEqual(e.radius, (0.15, 0.5))
        self.assertEqual(e.alpha, (0.4, 0.8))
        self.assertEqual(e.trail, (0.04, 0.1))
        self.assertEqual((e.shape, e.sphere), ("sphere", (0.0, 70.0)))
        self.assertEqual(e.velocity, ((0, 50, -120), (50, 0, -80)))
        self.assertEqual(e.velocity_scale, ((1, 1, 2.5), (1, 1, 3.5)))
        self.assertEqual(e.count, 400)
        self.assertEqual(len(e.trails), 2)
        self.assertTrue(e.trails[1].refract and e.trails[0].additive)
        self.assertAlmostEqual(e.alpha_scale, 0.2)
        self.assertEqual(e.unsupported, [])

    def test_visible_trail_sets_length(self):
        # streaks add light, so the additive trail sets their length; the
        # refraction trail only bends what lies behind
        e = P.parse(VOLUME)
        self.assertTrue(e.visible_trail.additive)
        self.assertAlmostEqual(e.length_scale, 0.45)
        self.assertEqual(e.max_length, P.DEFAULT_MAX_LENGTH)
        e = P.parse({"m_Renderers": [{"_class": "C_OP_RenderTrails", "m_flMaxLength": 16.0}]})
        self.assertEqual(e.max_length, 16.0)

    def test_slots(self):
        # short lived drops respawn in many slots, long lived ones need none
        self.assertEqual(P.parse(VOLUME).slots, 20)
        self.assertEqual(P.parse(EDGE).slots, 1)
        big = P.parse(dict(VOLUME, m_Emitters=[{"_class": "C_OP_ContinuousEmitter", "m_flEmitRate": 1e9}]))
        self.assertLessEqual(big.count * big.slots, max(P.MAX_POOL, big.count))

    def test_edge(self):
        e = P.parse(EDGE)
        self.assertEqual((e.shape, e.box), ("box", ((-80, -2, -20), (80, 2, 0))))
        self.assertEqual(e.gravity, (0, 0, -200))
        self.assertEqual(e.count, 80)
        self.assertEqual(e.trail, (P.DEFAULT_TRAIL, P.DEFAULT_TRAIL))

    def test_sprites_only_not_drawable(self):
        e = P.parse(SPLASH)
        self.assertFalse(e.drawable)
        self.assertEqual(e.sprites, 1)
        self.assertIsNone(e.sprite)          # no texture: nothing to draw
        self.assertEqual(e.unsupported, [])

    def test_sprite_splash(self):
        e = P.parse(SPLASH_SPRITE)
        self.assertTrue(e.drawable)
        sp = e.sprite
        self.assertEqual(sp.texture, "materials/particle/splash.vtex")
        self.assertEqual((sp.alpha_scale, sp.center_y, sp.self_illum, sp.diffuse), (0.5, 1.0, 0.25, 0.25))
        self.assertTrue(sp.additive and sp.fit_lifetime)
        self.assertEqual(sp.animation_rate, 1.0)
        self.assertEqual(e.roll, (0.0, 30.0))
        self.assertEqual(e.radius_scale, (0.0, 4.0))
        self.assertEqual(e.unsupported, [])
        s = P.sample(e, seed=1, count=200)
        self.assertTrue(((s["roll"] >= 0) & (s["roll"] <= 30)).all())

    def test_noise_emitter_ring(self):
        # like rain_lamp_circle_drip: noisy rate around zero, drops on a ring
        e = P.parse({"m_Emitters": [{"_class": "C_OP_NoiseEmitter", "m_flOutputMin": -10.0, "m_flOutputMax": 30.0}],
                     "m_Initializers": [{"_class": "C_INIT_RingWave", "m_flInitialRadius": lit(8.0)}],
                     "m_Renderers": [{"_class": "C_OP_RenderTrails"}]})
        self.assertAlmostEqual(e.rate, 11.25)
        self.assertEqual((e.shape, e.sphere), ("ring", (8.0, 8.0)))
        s = P.sample(e, seed=4, count=50)
        self.assertTrue(np.allclose(np.linalg.norm(s["p0"][:, :2], axis=1), 8.0))
        self.assertTrue(np.allclose(s["p0"][:, 2], 0.0))
        quiet = P.parse({"m_Emitters": [{"_class": "C_OP_NoiseEmitter", "m_flOutputMin": -5.0, "m_flOutputMax": 0.0}]})
        self.assertEqual(quiet.rate, 0.0)

    def test_count_capped(self):
        e = P.parse({"m_Emitters": [{"_class": "C_OP_ContinuousEmitter", "m_flEmitRate": 1e9}]})
        self.assertEqual(e.count, P.MAX_DROPS)


class TestSample(unittest.TestCase):
    def test_volume_ranges(self):
        e = P.parse(VOLUME)
        s = P.sample(e, seed=1)
        self.assertEqual(s["p0"].shape, (400, 3))
        self.assertLessEqual(np.linalg.norm(s["p0"], axis=1).max(), 70.0 + 1e-6)
        vz = s["v0"][:, 2]
        self.assertTrue(((vz >= -120 * 3.5 - 1e-6) & (vz <= -80 * 2.5 + 1e-6)).all())
        self.assertTrue(((s["alpha"] >= 0.4) & (s["alpha"] <= 0.8)).all())
        self.assertTrue(((s["phase"] >= 0) & (s["phase"] < 1)).all())
        # deterministic per seed
        self.assertTrue(np.array_equal(P.sample(e, seed=1)["p0"], s["p0"]))

    def test_box(self):
        s = P.sample(P.parse(EDGE), seed=2)
        p = s["p0"]
        self.assertTrue((p.min(0) >= (-80, -2, -20)).all() and (p.max(0) <= (80, 2, 0)).all())

    def test_motion_loops(self):
        e = P.parse(EDGE)
        s = P.sample(e, seed=3, count=5)
        # one lifetime later every drop is back where it was
        a = P.position(s, e.gravity, 0.3)
        b = P.position(s, e.gravity, 0.3 + 2.0)
        self.assertTrue(np.allclose(a, b))
        # falls under gravity: z never above the spawn height
        for t in (0.0, 0.5, 1.7):
            self.assertTrue((P.position(s, e.gravity, t)[:, 2] <= s["p0"][:, 2] + 1e-9).all())


if __name__ == "__main__":
    unittest.main()
