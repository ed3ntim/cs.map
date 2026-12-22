# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Compositor: geometry fades to the fog color by distance and height, the
sky stays as it is, and the 3D skybox (own view layer) only shows where the map
shows sky, even where its geometry lies in front of the map."""

import math
import os
import tempfile
import unittest

import bpy
import numpy as np

from cs_map.importer import lighting
from cs_map.source2.lights import Fog

SKY = (0.1, 0.2, 0.9)
FOG = (1.0, 0.0, 0.0)
RED_FOG = [(Fog(0.0, 200.0, 1.0, color=FOG), None)]


class TestFogRender(unittest.TestCase):
    def setUp(self):
        self.scene = bpy.data.scenes.new("fog test")
        sc = self.scene
        sc.render.engine = "CYCLES"
        sc.cycles.samples = 1
        sc.cycles.device = "CPU"
        sc.cycles.use_denoising = False
        sc.render.resolution_x = sc.render.resolution_y = 16
        sc.view_settings.view_transform = "Standard"
        self.world = bpy.data.worlds.new("fog test")
        self.world.use_nodes = True
        bg = [n for n in self.world.node_tree.nodes if n.type == "BACKGROUND"][0]
        bg.inputs["Color"].default_value = (*SKY, 1.0)
        sc.world = self.world
        self.cam_data = bpy.data.cameras.new("fog cam")
        self.cam = bpy.data.objects.new("fog cam", self.cam_data)
        sc.collection.objects.link(self.cam)
        sc.camera = self.cam
        # plane 100 units away fills the lower half, sky above
        self.me = bpy.data.meshes.new("fog plane")
        self.me.from_pydata([(-500, -500, -100), (500, -500, -100), (500, 0, -100), (-500, 0, -100)],
                            [], [(0, 1, 2, 3)])
        self.mat = bpy.data.materials.new("fog plane")
        self.mat.use_nodes = True
        nt = self.mat.node_tree
        nt.nodes.clear()
        emit = nt.nodes.new("ShaderNodeEmission")
        emit.inputs["Color"].default_value = (0.0, 1.0, 0.0, 1.0)
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(emit.outputs[0], out.inputs["Surface"])
        self.me.materials.append(self.mat)
        self.plane = bpy.data.objects.new("fog plane", self.me)
        sc.collection.objects.link(self.plane)
        self.tmp = tempfile.mkdtemp()
        self.extra = []

    def _emitter(self, name, color, verts, col):
        me = bpy.data.meshes.new(name)
        me.from_pydata(verts, [], [(0, 1, 2, 3)])
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        emit = nt.nodes.new("ShaderNodeEmission")
        emit.inputs["Color"].default_value = (*color, 1.0)
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(emit.outputs[0], out.inputs["Surface"])
        me.materials.append(mat)
        obj = bpy.data.objects.new(name, me)
        col.objects.link(obj)
        self.extra += [(bpy.data.objects, obj), (bpy.data.meshes, me), (bpy.data.materials, mat)]
        return obj

    def _translucent(self, name, color, fac, verts, col):
        """Emitter mixed with a transparent BSDF: ``fac`` of it is seen."""
        obj = self._emitter(name, color, verts, col)
        nt = obj.data.materials[0].node_tree
        emit = next(n for n in nt.nodes if n.type == "EMISSION")
        out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
        clear = nt.nodes.new("ShaderNodeBsdfTransparent")
        mix = nt.nodes.new("ShaderNodeMixShader")
        mix.inputs["Fac"].default_value = fac
        nt.links.new(clear.outputs[0], mix.inputs[1])
        nt.links.new(emit.outputs[0], mix.inputs[2])
        nt.links.new(mix.outputs[0], out.inputs["Surface"])
        return obj

    def _map(self):
        """Map root with World (the plane) and 3D Skybox collections."""
        root = bpy.data.collections.new("fog map")
        self.scene.collection.children.link(root)
        world = bpy.data.collections.new("fog map World")
        root.children.link(world)
        self.scene.collection.objects.unlink(self.plane)
        world.objects.link(self.plane)
        sky = bpy.data.collections.new("fog map 3D Skybox")
        root.children.link(sky)
        self.extra += [(bpy.data.collections, sky), (bpy.data.collections, world), (bpy.data.collections, root)]
        self._emitter("sky quad", (1.0, 1.0, 0.0), [(-500, -500, -50), (500, -500, -50), (500, 500, -50),
                                                       (-500, 500, -50)], sky)
        return world, sky

    def tearDown(self):
        ng = self.scene.compositing_node_group
        bpy.data.scenes.remove(self.scene)
        if ng is not None:
            bpy.data.node_groups.remove(ng)
        for coll, item in ((bpy.data.objects, self.plane), (bpy.data.objects, self.cam),
                           (bpy.data.meshes, self.me), (bpy.data.materials, self.mat),
                           (bpy.data.cameras, self.cam_data), (bpy.data.worlds, self.world)) + tuple(self.extra):
            coll.remove(item)

    def render(self, engine):
        self.scene.render.engine = engine
        self.scene.render.image_settings.file_format = "OPEN_EXR"
        path = os.path.join(self.tmp, f"fog_{engine}.exr")
        self.scene.render.filepath = path
        bpy.ops.render.render(write_still=True, scene=self.scene.name)
        img = bpy.data.images.load(path)
        try:
            px = np.array(img.pixels[:], np.float32).reshape(16, 16, 4)
        finally:
            bpy.data.images.remove(img)
        # whole rows (bottom up: sky near the top, plane below): dithered transparency is noisy per pixel
        return px[14, :, :3].mean(0), px[1, :, :3].mean(0)

    def test_camera_after_import(self):
        """A map imported into a scene without camera has fog once there is one."""
        self.scene.camera = None
        self.assertTrue(lighting.setup_fog(self.scene, RED_FOG, 1.0))
        window = bpy.context.window_manager.windows
        if window:
            window[0].scene = self.scene
        self.scene.view_layers[0].update()      # the drivers run without a camera first
        self.scene.frame_set(2)
        self.scene.camera = self.cam
        _sky, ground = self.render("CYCLES")
        self.assertGreater(ground[0], 0.3)

    def test_fog_on_geometry_not_sky(self):
        # plane center about 100 away: start 0, end 200, about half opacity there
        self.assertTrue(lighting.setup_fog(self.scene, RED_FOG, 1.0))
        for engine in ("CYCLES", "BLENDER_EEVEE"):
            with self.subTest(engine=engine):
                sky, ground = self.render(engine)
                np.testing.assert_allclose(sky, SKY, atol=0.02)
                self.assertGreater(ground[0], 0.3)      # partly fogged red
                self.assertGreater(ground[1], 0.3)      # and still green

    def test_no_fog_without_passes(self):
        """The Cycles viewport hands the compositor empty depth and position
        passes: no fog then, instead of one even layer over everything."""
        self.cam.location = (150.0, 0.0, 0.0)       # away from the origin, where an empty position pass points
        lighting.setup_fog(self.scene, RED_FOG, 1.0)
        ng = self.scene.compositing_node_group
        for link in [k for k in ng.links if k.from_socket.name in ("Depth", "Position")]:
            sock = link.to_socket
            ng.links.remove(link)
            sock.default_value = 0.0 if sock.type == "VALUE" else (0.0, 0.0, 0.0)
        _sky, ground = self.render("CYCLES")
        np.testing.assert_allclose(ground, (0.0, 1.0, 0.0), atol=0.02)

    def test_height_fog(self):
        # the plane lies at z -100: fog that is full there and gone at 0
        for height, want in (((-100.0, 0.0, 1.0), 1.0), ((0.0, -200.0, 2.0), 0.25), ((100.0, -100.0, 1.0), 0.0)):
            fog = Fog(0.0, 10.0, 1.0, color=FOG, height=height)
            self.assertAlmostEqual(fog.opacity(100.0, -100.0), want)
            lighting.setup_fog(self.scene, [(fog, None)], 1.0)
            for engine in ("CYCLES", "BLENDER_EEVEE"):
                with self.subTest(engine=engine, height=height):
                    _sky, ground = self.render(engine)
                    np.testing.assert_allclose(ground, (want, 1.0 - want, 0.0), atol=0.03)

    def test_skybox_is_fogged_and_layers_add_up(self):
        # the 3D skybox takes its own fog layers, one after the other
        world, sky = self._map()
        layer = lighting.skybox_layer(self.scene, sky)
        half = [(Fog(0.0, 1.0, 0.5, color=(1.0, 0.0, 0.0)), None), (Fog(0.0, 1.0, 0.5, color=(0.0, 0.0, 1.0)), None)]
        lighting.setup_fog(self.scene, [], 1.0, layer, None, half)
        want = 0.5 * (0.5 * np.array((1.0, 1.0, 0.0)) + 0.5 * np.array((1.0, 0.0, 0.0))) + 0.5 * np.array((0, 0, 1.0))
        for engine in ("CYCLES", "BLENDER_EEVEE"):
            with self.subTest(engine=engine):
                top, ground = self.render(engine)
                np.testing.assert_allclose(top, want, atol=0.02)
                np.testing.assert_allclose(ground, (0.0, 1.0, 0.0), atol=0.02)

    def _sky_image(self, name, w, fill):
        img = bpy.data.images.new(name, w, w // 2, float_buffer=True)
        u, v = np.meshgrid((np.arange(w) + 0.5) / w, (np.arange(w // 2) + 0.5) / (w // 2))
        px = np.ones((w // 2, w, 4), np.float32)
        px[..., :3] = fill(u, v)
        img.pixels.foreach_set(px.ravel())
        path = os.path.join(self.tmp, name + ".exr")
        img.filepath_raw = path
        img.file_format = "OPEN_EXR"
        img.save()
        bpy.data.images.remove(img)
        img = bpy.data.images.load(path)
        self.extra.append((bpy.data.images, img))
        return img

    def test_cubemap_fog_has_the_sky_color_behind(self):
        # full fog shows the same sky texel as the world behind the surface,
        # from a camera that is off the origin
        sharp = self._sky_image("sharp", 64, lambda u, v: np.stack([u, v, 0 * u], -1))
        flat = self._sky_image("flat", 32, lambda u, v: np.stack([0 * u, 0 * u, 0 * u + 1], -1))
        nt = self.world.node_tree
        bg = next(n for n in nt.nodes if n.type == "BACKGROUND")
        env = nt.nodes.new("ShaderNodeTexEnvironment")
        env.image = sharp
        lighting.turn_sky(nt, env, {"angles": [0.0, 50.0, 0.0]})
        nt.links.new(env.outputs["Color"], bg.inputs["Color"])
        bg.inputs["Strength"].default_value = 2.0
        self.cam.location = (30.0, -50.0, 20.0)
        self.cam_data.clip_end = 20000.0
        levels = [(0.0, sharp, 2.0), (4.0, flat, 2.0)]
        for yaw in (20.0, 130.0, -100.0):
            self.cam.rotation_euler = (math.radians(70.0), 0.0, math.radians(yaw))
            self.plane.hide_render = True
            self.plane.scale = (10.0, 10.0, 1.0)
            self.plane.location = (0.0, 2000.0, 0.0)     # ground in every direction
            lighting.setup_fog(self.scene, [], 1.0)
            _top, want = self.render("BLENDER_EEVEE")
            self.plane.hide_render = False
            # dense fog with lod bias 1 is the sharp sky, without it the blurred one
            for bias, expect in ((1.0, want), (0.0, (0.0, 0.0, 2.0)), (0.5, 0.5 * want + (0.0, 0.0, 1.0))):
                fog = Fog(0.0, 1.0, 1.0, sky_material="s", lod_bias=bias, yaw=50.0)
                lighting.setup_fog(self.scene, [(fog, levels)], 1.0)
                for engine in ("CYCLES", "BLENDER_EEVEE"):
                    with self.subTest(engine=engine, yaw=yaw, bias=bias):
                        _top, ground = self.render(engine)
                        np.testing.assert_allclose(ground, expect, atol=0.06)

    def test_sky_follows_clip_end(self):
        # EEVEE puts the sky at the clip end: the threshold must follow it
        lighting.setup_fog(self.scene, RED_FOG, 1.0)
        self.cam_data.clip_end = 20000.0
        sky, _ground = self.render("BLENDER_EEVEE")
        np.testing.assert_allclose(sky, SKY, atol=0.02)

    def test_skybox_behind_map(self):
        # 3D skybox quad lies in front of everything, yet only shows where the map shows sky
        world, sky = self._map()
        # nearly clear decal just above the plane must not count as sky
        self._translucent("decal", (1.0, 0.0, 0.0), 0.0001, [(-500, -500, -99.9), (500, -500, -99.9),
                                                             (500, 0, -99.9), (-500, 0, -99.9)], world)
        layer = lighting.skybox_layer(self.scene, sky)
        self.assertTrue(lighting.setup_fog(self.scene, [], 1.0, layer))
        main = next(v for v in self.scene.view_layers if v != layer)
        lc = lambda v, c: next(x for x in lighting._walk(v.layer_collection) if x.collection == c)
        self.assertTrue(lc(main, sky).exclude and not lc(main, world).exclude)
        self.assertTrue(lc(layer, world).exclude and not lc(layer, sky).exclude)
        for engine in ("CYCLES", "BLENDER_EEVEE"):
            with self.subTest(engine=engine):
                top, ground = self.render(engine)
                np.testing.assert_allclose(top, (1.0, 1.0, 0.0), atol=0.02)      # skybox where the map shows sky
                np.testing.assert_allclose(ground, (0.0, 1.0, 0.0), atol=0.02)   # map stays in front

    def test_translucent_card_over_skybox(self):
        # a half clear card of the map in front of the sky blends with the skybox
        world, sky = self._map()
        self._translucent("card", (1.0, 0.0, 0.0), 0.5, [(-500, 0, -60), (500, 0, -60), (500, 500, -60),
                                                        (-500, 500, -60)], world)
        layer = lighting.skybox_layer(self.scene, sky)
        self.assertTrue(lighting.setup_fog(self.scene, [], 1.0, layer))
        self.scene.cycles.samples = 16
        for engine in ("CYCLES", "BLENDER_EEVEE"):
            with self.subTest(engine=engine):
                top, _ground = self.render(engine)
                np.testing.assert_allclose(top, (1.0, 0.5, 0.0), atol=0.05)

    def test_translucent_card_over_world(self):
        # without a skybox the card blends with the world background
        self._translucent("card", (1.0, 0.0, 0.0), 0.5, [(-500, 0, -60), (500, 0, -60), (500, 500, -60),
                                                        (-500, 500, -60)], self.scene.collection)
        self.assertTrue(lighting.setup_fog(self.scene, RED_FOG, 1.0))
        self.scene.cycles.samples = 16
        want = 0.5 * np.array((1.0, 0.0, 0.0)) + 0.5 * np.array(SKY)
        for engine in ("CYCLES", "BLENDER_EEVEE"):
            with self.subTest(engine=engine):
                top, _ground = self.render(engine)
                np.testing.assert_allclose(top, want, atol=0.05)

    def test_blended_surfaces_hide_the_world(self):
        # EEVEE does not dim the environment pass behind BLENDED surfaces:
        # water or glass against the sky would add the whole sky on top
        for skybox in (False, True):
            col, layer = self.scene.collection, None
            if skybox:
                _world, col = self._map()
                bpy.data.objects.remove(self.extra.pop(-3)[1])      # the sky quad
                layer = lighting.skybox_layer(self.scene, col)
            card = self._translucent("card", (1.0, 0.0, 0.0), 0.5, [(-500, 0, -60), (500, 0, -60), (500, 500, -60),
                                                                   (-500, 500, -60)], col)
            mat = card.data.materials[0]
            mat.surface_render_method = "BLENDED"
            mix = next(n for n in mat.node_tree.nodes if n.type == "MIX_SHADER")
            self.assertTrue(lighting.setup_fog(self.scene, [], 1.0, layer))
            self.assertEqual(self.scene.render.engine, "CYCLES")
            self.scene.cycles.samples = 16
            for fac in (0.5, 1.0):
                mix.inputs["Fac"].default_value = fac
                want = fac * np.array((1.0, 0.0, 0.0)) + (1 - fac) * np.array(SKY)
                for engine in ("CYCLES", "BLENDER_EEVEE", "CYCLES"):
                    with self.subTest(engine=engine, skybox=skybox, opacity=fac):
                        top, _ground = self.render(engine)
                        np.testing.assert_allclose(top, want, atol=0.05)
            if not skybox:
                card.hide_render = True


if __name__ == "__main__":
    unittest.main()
