# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Add-on tests inside Blender."""

import os
import shutil
import tempfile
import unittest

import bpy

from cs_map import game, utils
from cs_map.importer import mesh as meshes
from cs_map.importer.scene import MapImporter, skin_map
from cs_map.library import maps, radar, textures
from cs_map.source2 import lights as lights_mod
from cs_map.source2 import model
from cs_map.source2.vtex import VTex

GAME_DIR = game.find_cs2()


class TestAddon(unittest.TestCase):
    def test_registered(self):
        self.assertIsNotNone(utils.get_prefs())
        self.assertTrue(hasattr(bpy.context.window_manager, "cs_map"))
        self.assertTrue(hasattr(bpy.ops.cs_map, "refresh_maps"))

    def test_unit_scale(self):
        prefs = utils.get_prefs()
        old = prefs.units
        try:
            prefs.units = "METERS"
            self.assertAlmostEqual(utils.unit_scale(), 0.0254)
            prefs.units = "SOURCE"
            self.assertEqual(utils.unit_scale(), 1.0)
        finally:
            prefs.units = old

    def test_bad_game_path(self):
        prefs = utils.get_prefs()
        old = prefs.cs2_path
        with tempfile.TemporaryDirectory() as d:
            try:
                prefs.cs2_path = d
                self.assertEqual(utils.game_dir(), "")
                self.assertEqual(maps.refresh(), 0)
                self.assertIn("not found", bpy.context.window_manager.cs_map.status)
            finally:
                prefs.cs2_path = old


def _part(offset, material, uv=True):
    import numpy as np
    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32) + offset
    nrm = np.tile(np.array([[0, 0, 1]], np.float32), (3, 1))
    uvs = {"UVMap": np.array([[0, 1], [1, 1], [0, 0]], np.float32)} if uv else {}
    cols = {"Color": np.full((3, 4), 0.5, np.float32)}
    return model.Part(pos, nrm, uvs, cols, np.array([[0, 1, 2]], np.int32), material)


class TestSkins(unittest.TestCase):
    GROUPS = [{"m_name": "default", "m_materials": ["m/a.vmat", "m/b.vmat"]},
              {"m_name": "red", "m_materials": ["m/a_red.vmat", "m/b.vmat"]}]

    def test_skin_map(self):
        self.assertEqual(skin_map(self.GROUPS, "red"), {"m/a.vmat": "m/a_red.vmat"})
        self.assertEqual(skin_map(self.GROUPS, "1"), {"m/a.vmat": "m/a_red.vmat"})
        self.assertEqual(skin_map(self.GROUPS, "default"), {})
        self.assertEqual(skin_map(self.GROUPS, "missing"), {})
        self.assertEqual(skin_map([], "red"), {})


class TestMaterialScope(unittest.TestCase):
    def test_scope_per_import(self):
        # two maps in one file must not share (and rebuild) each other's materials
        made = []
        try:
            a = meshes.get_material("materials/Shared.vmat", "de_a|relit")
            made.append(a)
            self.assertIs(meshes.get_material("materials/shared.vmat", "de_a|relit"), a)
            b = meshes.get_material("materials/shared.vmat", "de_b|relit")
            made.append(b)
            self.assertIsNot(a, b)
            c = meshes.get_material("materials/shared.vmat", "de_a|baked")
            made.append(c)
            self.assertNotIn(c, (a, b))
            sky = meshes.get_material("materials/shared.vmat", "de_a|relit|3D Sky", "3D Sky")
            made.append(sky)
            self.assertTrue(sky.name.endswith("(3D Sky)"))
            self.assertFalse(a.name.endswith(")"))
        finally:
            for m in made:
                bpy.data.materials.remove(m)


class TestMeshBuild(unittest.TestCase):
    def test_build(self):
        parts = [_part(0, "materials/a.vmat"), _part(5, "materials/b.vmat", uv=False), _part(9, "materials/a.vmat")]
        me = meshes.build("cs_map_test", parts, scale=0.5, tints=[(1, 1, 1, 1), (1, 0, 0, 1), (1, 1, 1, 1)])
        try:
            self.assertEqual((len(me.vertices), len(me.polygons)), (9, 3))
            self.assertAlmostEqual(me.vertices[4].co.x, 3.0)                 # (5 + 1) * 0.5
            self.assertEqual([m.get("cs_map_vmat") for m in me.materials], ["materials/a.vmat", "materials/b.vmat"])
            self.assertEqual([p.material_index for p in me.polygons], [0, 1, 0])
            self.assertEqual(me.uv_layers[0].data[3].uv[:], (0.0, 0.0))     # missing UV filled with 0
            self.assertEqual(tuple(round(c, 3) for c in me.attributes["Tint"].data[1].color_srgb[:3]), (1.0, 0.0, 0.0))
            self.assertIn("Color", me.color_attributes)
            self.assertAlmostEqual(me.vertex_normals[0].vector.z, 1.0, places=4)
            self.assertFalse(me.validate(verbose=False))
        finally:
            mats = list(me.materials)
            bpy.data.meshes.remove(me)
            for m in mats:
                if m.users == 0:
                    bpy.data.materials.remove(m)


class TestBuildLights(unittest.TestCase):
    def test_specular_only_and_shadow_texel(self):
        # baked lights add highlights only; local shadows stay inside the pool (#20)
        import numpy as np
        from cs_map.importer import lighting
        col = bpy.data.collections.new("lights_test")
        spot = lights_mod.Light("SPOT", "s", np.eye(4), (1, 1, 1), 10.0)
        sun = lights_mod.Light("SUN", "sun", np.eye(4), (1, 1, 1), 1.0)
        try:
            a, b = lighting.build_lights([spot, sun], 0.0254, col, specular_only=True)
            self.assertEqual(a.data.diffuse_factor, 0.0)
            self.assertFalse(a.visible_diffuse)      # Cycles ignores the factor
            self.assertEqual(a.data.specular_factor, 1.0)
            self.assertTrue(a["cs_map_specular_only"])
            self.assertAlmostEqual(a.data.shadow_maximum_resolution, lighting.HIGHLIGHT_SHADOW_TEXEL * 0.0254, places=5)
            self.assertAlmostEqual(b.data.shadow_maximum_resolution, 0.001, places=5)   # sun keeps Blender's
            c, = lighting.build_lights([spot], 0.0254, col)
            self.assertEqual(c.data.diffuse_factor, 1.0)
            self.assertTrue(c.visible_diffuse)
            self.assertAlmostEqual(c.data.shadow_maximum_resolution, lighting.LOCAL_SHADOW_TEXEL * 0.0254, places=5)
            self.assertNotIn("cs_map_bounce", c.data)
            # bouncescale: Cycles light nodes scale light seen after a diffuse bounce (#23)
            spot.bounce = 1.6
            d, = lighting.build_lights([spot], 0.0254, col)
            self.assertTrue(d.data.use_nodes)
            self.assertAlmostEqual(d.data["cs_map_bounce"], 1.6, places=5)
            self.assertIn("ShaderNodeLightPath", {n.bl_idname for n in d.data.node_tree.nodes})
        finally:
            for o in list(col.objects):
                data = o.data
                bpy.data.objects.remove(o)
                bpy.data.lights.remove(data)
            bpy.data.collections.remove(col)


@unittest.skipUnless(GAME_DIR, "CS2 not installed")
class TestWithGame(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache = tempfile.mkdtemp(prefix="cs_map_test_")
        prefs = utils.get_prefs()
        cls.old_cache = prefs.cache_path
        prefs.cache_path = cls.cache

    @classmethod
    def tearDownClass(cls):
        utils.get_prefs().cache_path = cls.old_cache
        shutil.rmtree(cls.cache, ignore_errors=True)

    def test_refresh(self):
        self.assertGreater(maps.refresh(), 10)
        state = bpy.context.window_manager.cs_map
        names = {m.map_id: m.name for m in state.maps}
        self.assertEqual(names.get("de_dust2"), "Dust II")

    def test_texture_loads_in_blender(self):
        g = utils.open_game()
        # a material texture with mips: the size option picks a smaller mip
        tex = tex_path = None
        for p in g.pak.files("materials/", ".vtex_c"):
            if "_color" in p:
                tex = VTex.from_resource(g.resource(p))
                if tex.mips > 3 and tex.w >= 512:
                    tex_path = p
                    break
        self.assertIsNotNone(tex_path)
        mip = tex.mip_for_size(256)
        path = textures.dds_file(g, tex_path, "", max_size=256)
        self.assertTrue(path.startswith(self.cache))
        img = bpy.data.images.load(path)
        try:
            self.assertEqual(tuple(img.size), tex.mip_dims(mip)[:2])
            self.assertLessEqual(max(img.size), 256)
            self.assertGreater(sum(img.pixels[:4096]), 0)
        finally:
            bpy.data.images.remove(img)

    def test_lightmap_material(self):
        from cs_map.importer import baked
        mat = bpy.data.materials.new("lm")
        mat.use_nodes = True
        img = bpy.data.images.new("lm", 4, 4, float_buffer=True)
        me = bpy.data.meshes.new("lm")
        me.uv_layers.new(name=baked.LIGHTMAP_UV)
        me.materials.append(mat)
        obj = bpy.data.objects.new("lm", me)
        plain = bpy.data.objects.new("plain", bpy.data.meshes.new("plain"))
        try:
            self.assertEqual(baked.apply([mat], [obj, plain], img, (1.25, 1.25)), 1)
            self.assertEqual(obj[baked.OBJECT_FLAG], 1.0)
            self.assertEqual(plain[baked.OBJECT_FLAG], 0.0)
            bsdf = next(n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
            self.assertTrue(bsdf.inputs["Emission Color"].is_linked)
            mp = next(n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeMapping")
            self.assertAlmostEqual(mp.inputs["Location"].default_value[1], -0.25)
            self.assertFalse(baked.add_lightmap(mat, img, (1.25, 1.25)))   # only once
            info = {"m_bHasLightmaps": True, "m_lightMaps": ["maps/x/lightmaps/irradiance.vtex"]}
            self.assertEqual(baked.lightmap_path(baked.lighting_info({"m_worldLightingInfo": info}), "irradiance"),
                             "maps/x/lightmaps/irradiance.vtex")
            self.assertIsNone(baked.lighting_info({}))
        finally:
            bpy.data.objects.remove(obj)
            bpy.data.objects.remove(plain)
            bpy.data.meshes.remove(me)
            bpy.data.materials.remove(mat)
            bpy.data.images.remove(img)

    def test_vertex_probes_only_where_used(self):
        # EEVEE: at most 15 vertex attributes per material. A lightmapped
        # material reads no per vertex probes; a mesh with them gets a copy.
        from cs_map.importer import baked
        mat = bpy.data.materials.new("lm shared")
        mat.use_nodes = True
        img = bpy.data.images.new("lm shared", 4, 4, float_buffer=True)
        lit_me = bpy.data.meshes.new("lm lit")
        lit_me.uv_layers.new(name=baked.LIGHTMAP_UV)
        lit_me.materials.append(mat)
        probe_me = bpy.data.meshes.new("lm probe")
        probe_me.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
        probe_me.materials.append(mat)
        lit, probe = bpy.data.objects.new("lm lit", lit_me), bpy.data.objects.new("lm probe", probe_me)

        class Sampler:
            @staticmethod
            def many(points):
                import numpy as np
                return np.ones((len(points), 6, 3)), np.ones(len(points), bool)

        def geometry_attrs(m):
            return [n for n in m.node_tree.nodes if n.bl_idname == "ShaderNodeAttribute" and n.attribute_type == "GEOMETRY"]
        mats = [mat]
        try:
            self.assertEqual(baked.apply(mats, [lit, probe], img, (1.0, 1.0), Sampler()), 2)
            copy = probe_me.materials[0]
            self.assertIsNot(copy, mat)
            self.assertIn(copy, mats)
            self.assertIs(lit_me.materials[0], mat)
            self.assertEqual(geometry_attrs(mat), [])
            self.assertEqual(len(geometry_attrs(copy)), 6)
            uv_maps = lambda m: [n.uv_map for n in m.node_tree.nodes if n.bl_idname == "ShaderNodeUVMap"]
            self.assertEqual(uv_maps(mat), [baked.LIGHTMAP_UV])
            self.assertEqual(uv_maps(copy), [])
        finally:
            for o in (lit, probe):
                bpy.data.objects.remove(o)
            for me in (lit_me, probe_me):
                bpy.data.meshes.remove(me)
            for m in mats:
                bpy.data.materials.remove(m)
            bpy.data.images.remove(img)

    def test_foreign_objects_get_probe_ambient(self):
        # agents and own objects in a baked map get the probe ambient at their position (#82)
        import numpy as np
        from cs_map.importer import baked
        from cs_map.source2.probes import Volume
        scene = bpy.data.scenes.new("probe field")
        root = bpy.data.collections.new("pf map")
        root["cs_map_map"] = "pf"
        scene.collection.children.link(root)
        vol = Volume((0, 0, 0), np.eye(3), (0, 0, 0), (100, 10, 10), (2, 1, 1), (0, 0, 0), "t")

        class Sampler:      # left cell dark, right cell bright, x up to 1 in Blender units
            @staticmethod
            def many(points):
                vals = np.where(np.asarray(points)[:, :1, None] > 0.5, 2.0, 0.5) * np.ones((len(points), 6, 3))
                return vals.astype(np.float32), np.ones(len(points), bool)
        field = baked.probe_field("pf probes", [vol], Sampler, 0.01, root)
        mat = bpy.data.materials.new("pf agent")
        mat.use_nodes = True
        me = bpy.data.meshes.new("pf agent")
        me.from_pydata([(0, 0, 0), (0.1, 0, 0), (0, 0.1, 0)], [], [(0, 1, 2)])
        me.materials.append(mat)
        agent = bpy.data.objects.new("pf agent", me)
        scene.collection.objects.link(agent)
        mapped = bpy.data.objects.new("pf map mesh", bpy.data.meshes.new("pf map mesh"))
        root.objects.link(mapped)
        try:
            self.assertEqual(len(field.data.vertices), 2)
            self.assertEqual(baked.light_foreign(scene), 1)     # the map's own mesh is not foreign
            self.assertTrue(mat.get("cs_map_baked"))
            self.assertAlmostEqual(agent[baked.AMBIENT[0]][0], 0.5)
            self.assertNotIn(baked.AMBIENT[0], mapped)
            self.assertEqual(baked.light_foreign(scene), 0)     # unmoved: nothing to do
            tree = agent.material_slots[0].material.node_tree   # a patch goes on after the light
            patch = tree.nodes.new("ShaderNodeRGB")
            tree.links.new(patch.outputs[0], baked._principled(tree).inputs["Base Color"])
            baked.light_foreign(scene)
            self.assertEqual(tree.nodes[baked.BAKED_COLOR].inputs["A"].links[0].from_node, patch)
            agent.location.x = 0.8
            scene.view_layers[0].update()
            self.assertEqual(baked.light_foreign(scene), 1)
            self.assertAlmostEqual(agent[baked.AMBIENT[0]][0], 2.0)
            bpy.data.objects.remove(field)
            self.assertEqual(baked.light_foreign(scene), 1)     # map gone: no ambient left over
            self.assertNotIn(baked.AMBIENT[0], agent)
        finally:
            for o in (agent, mapped):
                d = o.data
                bpy.data.objects.remove(o)
                bpy.data.meshes.remove(d)
            bpy.data.meshes.remove(bpy.data.meshes["pf probes"])
            bpy.data.materials.remove(mat)
            bpy.data.collections.remove(root)
            bpy.data.scenes.remove(scene)

    def test_lightmap_skips_transmitted_light(self):
        # water / glass: only the opaque share 1 - transmission gets the
        # baked emission, else near clear water glows in its fog color
        from cs_map.importer import baked
        mat = bpy.data.materials.new("lm water")
        mat.use_nodes = True
        bsdf = next(n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
        bsdf.inputs["Transmission Weight"].default_value = 0.9
        img = bpy.data.images.new("lm water", 4, 4, float_buffer=True)
        try:
            self.assertTrue(baked.add_lightmap(mat, img, (1.0, 1.0)))
            sub = [n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeMath" and n.operation == "SUBTRACT"
                   and abs(n.inputs[1].default_value - 0.9) < 1e-6]
            self.assertEqual(len(sub), 1)
            # it feeds the emission scale
            share = sub[0].outputs[0].links[0].to_node
            self.assertEqual(share.operation, "MULTIPLY")
            self.assertEqual(share.outputs[0].links[0].to_node.operation, "SCALE")
        finally:
            bpy.data.materials.remove(mat)
            bpy.data.images.remove(img)

    def test_detail_material(self):
        # mod2x detail: linear texture, own UV scale, blend factor (#12)
        from cs_map.importer import materials
        mat = bpy.data.materials.new("detail")
        try:
            materials.build(utils.open_game(), "de_dust2", mat,
                            "materials/models/props/de_dust/hr_dust/dust_trims/hr_dust_kasbah_arch002_color.vmat",
                            max_size=64)
            nodes = mat.node_tree.nodes
            det = next(n for n in nodes if n.bl_idname == "ShaderNodeTexImage" and n.label == "g_tDetail")
            self.assertEqual(det.image.colorspace_settings.name, "Non-Color")
            mp = det.inputs["Vector"].links[0].from_node
            self.assertAlmostEqual(mp.inputs["Scale"].default_value[0], 15.0)
            mix = [n for n in nodes if n.bl_idname == "ShaderNodeMix" and n.blend_type == "MULTIPLY"
                   and abs(n.inputs["Factor"].default_value - 0.692) < 1e-3]
            self.assertEqual(len(mix), 1)
        finally:
            bpy.data.materials.remove(mat)

    def test_glass_material(self):
        # thin glass: see-through + Fresnel gloss, dust layer on top (#19)
        from cs_map.importer import materials
        mat = bpy.data.materials.new("glass")
        try:
            materials.build(utils.open_game(), "de_inferno", mat, "models/generic/lamp_kit_02/lamp_02_glass.vmat",
                            max_size=64)
            nodes = mat.node_tree.nodes
            kinds = {n.bl_idname for n in nodes}
            self.assertIn("ShaderNodeBsdfTransparent", kinds)
            self.assertIn("ShaderNodeFresnel", kinds)
            out = next(n for n in nodes if n.bl_idname == "ShaderNodeOutputMaterial")
            self.assertEqual(out.inputs["Surface"].links[0].from_node.bl_idname, "ShaderNodeMixShader")
            bsdf = next(n for n in nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
            self.assertEqual(bsdf.inputs["Transmission Weight"].default_value, 0.0)
        finally:
            bpy.data.materials.remove(mat)

    def test_glass_dust_opacity_remap(self):
        # VRF csgo_glass: dust opacity = mix(remap.x, remap.y, dust alpha);
        # inferno shop windows: remap (0.3, 1), alpha ~0 -> 30 % dust
        from cs_map.importer import materials
        mat = bpy.data.materials.new("glass remap")
        try:
            materials.build(utils.open_game(), "de_inferno", mat, "materials/de_inferno/glass/inferno_glass_01.vmat",
                            max_size=64)
            nodes = mat.node_tree.nodes
            mul = next(n for n in nodes if n.bl_idname == "ShaderNodeMath" and n.operation == "MULTIPLY"
                       and n.inputs[0].is_linked and n.inputs[0].links[0].from_socket.name == "Alpha")
            self.assertAlmostEqual(mul.inputs[1].default_value, 0.7, places=5)
            add = mul.outputs[0].links[0].to_node
            self.assertAlmostEqual(add.inputs[1].default_value, 0.3, places=5)
        finally:
            bpy.data.materials.remove(mat)

    def test_parallax_material(self):
        # interior layers shifted by view angle, emissive sun layer (#19)
        from cs_map.importer import materials
        mat = bpy.data.materials.new("parallax")
        try:
            materials.build(utils.open_game(), "de_inferno", mat,
                            "models/de_inferno/inferno_apartment_windows_01/inferno_apartment_windows_01_glass_sun.vmat",
                            max_size=64, scale=0.0254)
            nodes = mat.node_tree.nodes
            self.assertIn(materials.UV_DENSITY, nodes)
            self.assertIn("ShaderNodeTangent", {n.bl_idname for n in nodes})
            layers = [n for n in nodes if n.bl_idname == "ShaderNodeTexImage" and n.label.startswith("g_tLayer")
                      and n.label.endswith("Color")]
            self.assertTrue(layers)
            self.assertTrue(all(n.extension == "EXTEND" for n in layers))
            bsdf = next(n for n in nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
            self.assertTrue(bsdf.inputs["Emission Color"].is_linked)
        finally:
            bpy.data.materials.remove(mat)

    def test_uv_density(self):
        # 2 x 2 BU quad mapped to the unit UV square: 2 BU per UV unit
        from cs_map.importer import materials
        from cs_map.importer.scene import MapImporter
        mat = bpy.data.materials.new("density")
        mat.use_nodes = True
        mat["cs_map_shader"] = materials.PARALLAX
        val = mat.node_tree.nodes.new("ShaderNodeValue")
        val.name = materials.UV_DENSITY
        me = bpy.data.meshes.new("density")
        me.from_pydata([(0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0)], [], [(0, 1, 2), (0, 2, 3)])
        uv = me.uv_layers.new(name="UVMap")
        for loop, (u, v) in zip(uv.data, [(0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1)]):
            loop.uv = (u, v)
        me.materials.append(mat)
        try:
            imp = MapImporter.__new__(MapImporter)
            imp.meshes = [me]
            imp._measure_uv_density()
            self.assertAlmostEqual(val.outputs[0].default_value, 2.0, places=5)
        finally:
            bpy.data.meshes.remove(me)
            bpy.data.materials.remove(mat)

    def test_effects_material(self):
        from cs_map.importer import materials
        mat = bpy.data.materials.new("fx")
        try:
            materials.build(utils.open_game(), "de_dust2", mat, "materials/effects/smoke/dust_001b.vmat",
                            max_size=64, scale=0.0254)
            kinds = {n.bl_idname for n in mat.node_tree.nodes}
            self.assertIn("ShaderNodeLayerWeight", kinds)
            self.assertIn("ShaderNodeCameraData", kinds)
            pans = [n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeVectorMath"
                    and n.inputs[0].is_linked and n.inputs[0].links[0].from_socket.name == "Seconds"]
            self.assertEqual(len(pans), 2)   # mask 1 and 2 pan, mask 3 is static
            group = bpy.data.node_groups[materials.GROUP_TIME]
            val = next(n for n in group.nodes if n.bl_idname == "ShaderNodeValue")
            # drivers run for data in use by the scene only
            me = bpy.data.meshes.new("fx")
            me.materials.append(mat)
            obj = bpy.data.objects.new("fx", me)
            scene = bpy.context.scene
            scene.collection.objects.link(obj)
            scene.frame_set(scene.render.fps * 10)
            self.assertAlmostEqual(val.outputs[0].default_value, 10.0, places=3)
            scene.frame_set(1)
            bpy.data.objects.remove(obj)
            bpy.data.meshes.remove(me)
        finally:
            bpy.data.materials.remove(mat)

    def test_import_map(self):
        imp = MapImporter(utils.open_game(), "cs_office", scale=0.0254, collision=True, nav=True)
        root = imp.run(bpy.context)
        try:
            self.assertFalse(imp.stats.failed, imp.stats.failed[:3])
            self.assertGreater(imp.stats.triangles, 500_000)
            names = {c.name for c in root.children}
            self.assertIn("cs_office World", names)
            self.assertIn("cs_office Entities", names)
            nav_obj = bpy.data.objects.get("nav_mesh")
            self.assertIsNotNone(nav_obj)
            self.assertGreater(len(nav_obj.data.polygons), 1000)
            clip = [o for o in root.children["cs_office Collision"].objects if o.get("cs_map_collision") == "default"]
            self.assertTrue(clip and clip[0].hide_render)
            objs = [o for c in root.children for o in c.objects if o.type == "MESH"]
            # the official 3D skybox (maps/prefabs/) comes along, nested under its pivot collection
            self.assertIsNotNone(imp.skybox_root)
            sky = [o for o in imp.skybox_root.all_objects if o.type == "MESH"]
            self.assertTrue(sky)
            self.assertEqual(len(objs) + len(sky), imp.stats.objects)
            objs = [o for o in objs if o not in sky]
            # lighting: sun and local lights, sky world, view transform
            lamps = [o for o in root.children["cs_office Lights"].objects]
            self.assertTrue(any(o.data.type == "SUN" for o in lamps))
            self.assertGreater(len(lamps), 10)
            self.assertEqual(bpy.context.scene.world.get("cs_map_map"), "cs_office")
            envs = [n for n in bpy.context.scene.world.node_tree.nodes if n.type == "TEX_ENVIRONMENT"]
            self.assertTrue(envs and envs[0].image.size[0] == 2 * envs[0].image.size[1])
            comp = bpy.context.scene.compositing_node_group
            self.assertTrue(comp is not None and comp.get("cs_map_fog"))
            self.assertTrue(bpy.context.scene.view_layers[0].use_pass_z)
            # instancing: more objects than meshes, props share their mesh data
            self.assertGreater(imp.stats.objects, imp.stats.meshes)
            # materials: shaders mapped and textures loaded from the cache
            mats = {m for o in objs for m in o.data.materials if m is not None}
            built = [m for m in mats if m.get("cs_map_shader")]
            self.assertGreater(len(built), 0.9 * len(mats))
            with_images = [m for m in built if any(n.type == "TEX_IMAGE" and n.image for n in m.node_tree.nodes)]
            self.assertGreater(len(with_images), 0.7 * len(built))
            self.assertFalse(imp.missing_textures[:5])
            classes = {o.get("cs_map_class") for o in objs}
            self.assertIn("prop_physics_multiplayer", classes)
            # meters: the map is a few hundred meters across, not thousands
            xs = [o.matrix_world.translation.x for o in objs]
            self.assertLess(max(xs) - min(xs), 1000)
        finally:
            for c in list(root.children) + [root]:
                for o in list(c.objects):
                    bpy.data.objects.remove(o)
                bpy.data.collections.remove(c)

    def test_import_baked(self):
        from cs_map.importer import baked
        imp = MapImporter(utils.open_game(), "cs_office", scale=0.0254, texture_size=256, baked=True)
        root = imp.run(bpy.context)
        try:
            self.assertFalse(imp.stats.failed, imp.stats.failed[:3])
            objs = [o for o in root.all_objects if o.type == "MESH"]
            lit = [o for o in objs if o.get(baked.OBJECT_FLAG)]
            probed = [o for o in objs if o.get(baked.PROBE_FLAG)]
            self.assertGreater(len(lit), 50)
            self.assertGreater(len(probed), 50)
            self.assertTrue(bpy.context.scene.world.get("cs_map_baked"))
            self.assertEqual(bpy.context.scene.cycles.diffuse_bounces, 0)
            # fully baked lights are in the lightmap: they only add highlights
            spec = [o for o in imp.lights if o.get("cs_map_specular_only")]
            self.assertTrue(spec)
            self.assertTrue(all(o.data.diffuse_factor == 0.0 for o in spec))
            self.assertEqual(len(spec), sum(lt.baked for lt in lights_mod.lights(imp.entities)))
            mats = {s.material for o in lit for s in o.material_slots if s.material}
            self.assertTrue(any(m.get("cs_map_baked") for m in mats))
        finally:
            for c in list(root.children_recursive) + [root]:
                for o in list(c.objects):
                    bpy.data.objects.remove(o)
                bpy.data.collections.remove(c)

    def test_material_scope(self):
        from cs_map.importer import mesh as meshes
        a = meshes.get_material("materials/test/scope.vmat")
        b = meshes.get_material("materials/test/scope.vmat", "3D Sky", "3D Sky")
        try:
            self.assertIsNot(a, b)
            self.assertIs(meshes.get_material("materials/test/scope.vmat"), a)
            self.assertIs(meshes.get_material("materials/test/scope.vmat", "3D Sky"), b)
            self.assertTrue(b.name.endswith("(3D Sky)"))
        finally:
            bpy.data.materials.remove(a)
            bpy.data.materials.remove(b)

    def test_two_maps_own_materials(self):
        g = utils.open_game()
        names = [n for n in ("de_dust2", "de_mirage") if n in g.maps()]
        if len(names) < 2:
            self.skipTest("de_dust2 and de_mirage not installed")
        roots, mats = [], []
        try:
            for n in names:
                imp = MapImporter(g, n, scale=0.0254, texture_size=64, lighting=False, materials=False)
                roots.append(imp.run(bpy.context))
                mats.append({m.get("cs_map_vmat"): m for m in imp.materials.values() if m is not None})
            shared = set(mats[0]) & set(mats[1])
            self.assertTrue(shared)
            self.assertTrue(all(mats[0][k] is not mats[1][k] for k in shared))
        finally:
            for root in roots:
                for c in list(root.children_recursive) + [root]:
                    for o in list(c.objects):
                        bpy.data.objects.remove(o)
                    bpy.data.collections.remove(c)
            for d in mats:
                for m in d.values():
                    if m.users == 0:
                        bpy.data.materials.remove(m)

    def test_import_skybox(self):
        g = utils.open_game()
        if "de_debris" not in g.maps():
            self.skipTest("de_debris not installed")
        imp = MapImporter(g, "de_debris", scale=0.0254, texture_size=64, lighting=False, materials=False)
        root = imp.run(bpy.context)
        try:
            self.assertIsNotNone(imp.skybox_root)
            pivots = [o for o in imp.skybox_root.objects if o.get("cs_map_skybox")]
            self.assertEqual(len(pivots), 1)
            self.assertAlmostEqual(pivots[0].matrix_world.to_scale()[0], 16.0, places=3)
            meshes_ = [o for o in imp.skybox_root.all_objects if o.type == "MESH"]
            self.assertTrue(meshes_)
            self.assertTrue(all(o.parent is not None and not o.visible_shadow for o in meshes_))
        finally:
            for c in list(root.children_recursive) + [root]:
                for o in list(c.objects):
                    bpy.data.objects.remove(o)
                bpy.data.collections.remove(c)

    def test_official_skybox_prefab(self):
        # official maps ship their 3D skybox compiled under maps/prefabs/
        from cs_map.source2 import entities as E
        g = utils.open_game()
        found = 0
        for name in ("de_inferno", "de_mirage", "de_dust2"):
            if name not in g.maps():
                continue
            w = g.resource(f"maps/{name}/world.vwrld", name).kv("DATA")
            ref = next(e for e in E.entities(g, name, w) if e.get("classname") == "skybox_reference")
            sky = g.skybox_map(name, ref.get("targetMapName", ""))
            self.assertTrue(sky and sky.startswith("prefabs/"), (name, sky))
            sw = g.resource(f"maps/{sky}/world.vwrld", sky).kv("DATA")
            cams = [e for e in E.entities(g, sky, sw) if e.get("classname") == "sky_camera"]
            self.assertEqual(len(cams), 1)
            found += 1
        if not found:
            self.skipTest("no official map installed")

    def test_radar_draw_mapping(self):
        from cs_map.ops import radar_draw as rd
        self.assertIn("region_draw", dir(bpy.ops.cs_map))
        rect = (100.0, 50.0, 512.0)                       # x0, y0, size in region pixels
        self.assertEqual(rd.screen_to_radar(rect, 100, 562), (0.0, 0.0))        # top left
        self.assertEqual(rd.screen_to_radar(rect, 612, 50), (1024.0, 1024.0))   # bottom right
        self.assertEqual(rd.screen_to_radar(rect, 0, 0), (0.0, 1024.0))         # clamped
        px, py = rd.screen_to_radar(rect, 300, 200)
        self.assertEqual(rd.radar_to_screen(rect, px, py), (300.0, 200.0))

    def test_import_region(self):
        from cs_map.importer import region as picker
        g = utils.open_game()
        scene = bpy.context.scene
        planes = picker.radar_planes(bpy.context, g, "de_dust2", 0.0254)
        self.assertTrue(planes and planes[0].data.materials[0].node_tree)
        callouts = picker.callouts(g, "de_dust2")
        self.assertIn("BombsiteA", callouts)
        for lo, hi in callouts["BombsiteA"]:
            picker.add_box(bpy.context, "de_dust2", lo, hi, 0.0254)
        area = picker.scene_region(scene, "de_dust2", 0.0254)
        lo, hi = area.bounds
        self.assertGreater(hi[0] - lo[0], 300)          # Source units, not the empty's unit cube
        imp = MapImporter(g, "de_dust2", scale=0.0254, texture_size=64, region=area, lighting=False,
                          materials=False)
        root = imp.run(bpy.context)
        try:
            self.assertFalse(imp.stats.failed, imp.stats.failed[:3])
            self.assertGreater(imp.stats.objects, 10)
            self.assertLess(imp.stats.triangles, 500_000)   # whole map: 4.5 M
            for o in root.all_objects:
                if o.type == "MESH" and o.get("cs_map_model", "").endswith(".vmdl") and len(o.data.vertices):
                    c = o.matrix_world @ o.data.vertices[0].co / 0.0254
                    self.assertTrue(area.near(tuple(c), margin=4096), o.name)
        finally:
            for c in list(root.children_recursive) + [root]:
                for o in list(c.objects):
                    bpy.data.objects.remove(o)
                bpy.data.collections.remove(c)
            pcol = bpy.data.collections.get(picker.PICKER.format("de_dust2"))
            for o in list(pcol.objects):
                bpy.data.objects.remove(o)
            bpy.data.collections.remove(pcol)

    def test_radar_preview(self):
        radar._loaded.pop("de_dust2", None)
        pv = radar.load("de_dust2")
        self.assertIsNotNone(pv)
        self.assertGreater(pv.image_size[0], 0)
        self.assertTrue(radar.is_loaded("de_dust2"))
        self.assertTrue(any(f.endswith(".png") for _, _, fs in os.walk(self.cache) for f in fs))


if __name__ == "__main__":
    unittest.main()
