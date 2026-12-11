# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Model, world and entity readers on synthetic data (no game files needed)."""

import struct
import unittest

import numpy as np

import kv3_writer
from cs_map.source2 import entities, kv3, material, model, nav, physics, world
from cs_map.source2.resource import Resource


def pack_normals(n):
    """Inverse of model.unpack_normals (octahedral, 10 bit x / y)."""
    n = n / np.abs(n).sum(axis=1, keepdims=True)
    x, y, z = n[:, 0].copy(), n[:, 1].copy(), n[:, 2]
    neg = z < 0
    ox = (1.0 - np.abs(y[neg])) * np.where(x[neg] >= 0, 1.0, -1.0)
    oy = (1.0 - np.abs(x[neg])) * np.where(y[neg] >= 0, 1.0, -1.0)
    x[neg], y[neg] = ox, oy
    xb = np.round((x + 1.0) / 2.0 * 1023.0).astype(np.uint32)
    yb = np.round((y + 1.0) / 2.0 * 1023.0).astype(np.uint32)
    return (xb << 12) | (yb << 22)


def vertex_buffer(pos, normals, uv):
    """Interleaved buffer: POSITION float3, NORMAL packed uint32, TEXCOORD float2."""
    n = len(pos)
    rec = np.zeros(n, dtype=[("p", "<f4", 3), ("n", "<u4"), ("t", "<f4", 2)])
    rec["p"], rec["n"], rec["t"] = pos, pack_normals(normals), uv
    fields = [model.Field("POSITION", 0, model.R32G32B32_FLOAT, 0, "PosXyz"),
              model.Field("NORMAL", 0, model.R32_UINT, 12, "CompressedTangentFrame"),
              model.Field("TEXCOORD", 0, model.R32G32_FLOAT, 16, "LowPrecisionUv")]
    return model.VertexBuffer(n, 24, rec.tobytes(), fields)


def draw_call(start, count, base=0, material="materials/test.vmat"):
    return {"m_vertexBuffers": [{"m_hBuffer": 0}], "m_indexBuffer": {"m_hBuffer": 0},
            "m_nStartIndex": start, "m_nIndexCount": count, "m_nBaseVertex": base, "m_material": material}


class TestNormals(unittest.TestCase):
    def test_roundtrip(self):
        rng = np.random.default_rng(1)
        n = rng.normal(size=(2000, 3))
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        out = model.unpack_normals(pack_normals(n))
        self.assertGreater(float((out * n).sum(axis=1).min()), 0.995)

    def test_axes(self):
        axes = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]], np.float64)
        out = model.unpack_normals(pack_normals(axes))
        np.testing.assert_allclose(out, axes, atol=0.01)


class TestDrawCall(unittest.TestCase):
    def setUp(self):
        pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [9, 9, 9], [1, 1, 0]], np.float32)
        nrm = np.tile([[0.0, 0.0, 1.0]], (5, 1))
        uv = np.array([[0, 0], [1, 0], [0, 1], [5, 5], [1, 1]], np.float32)
        vb = vertex_buffer(pos, nrm, uv)
        # tri 0-1-2, degenerate 1-1-2, tri 1-4-2 (vertex 3 unused)
        ib = np.array([0, 1, 2, 1, 1, 2, 1, 4, 2], np.uint32)
        self.mesh = model.Mesh("test", 0, [vb], [ib], {"m_sceneObjects": [{"m_drawCalls": [draw_call(0, 9)]}]})

    def test_compact(self):
        part = model.draw_call_arrays(self.mesh, self.mesh.draw_calls[0])
        self.assertEqual(len(part.positions), 4)          # unused vertex dropped
        self.assertEqual(part.triangles.shape, (2, 3))     # degenerate dropped
        np.testing.assert_allclose(part.positions[part.triangles[1]], [[1, 0, 0], [1, 1, 0], [0, 1, 0]])
        np.testing.assert_allclose(part.normals[:, 2], 1.0, atol=0.01)
        # V is flipped for Blender
        self.assertAlmostEqual(float(part.uvs["UVMap"][part.triangles[0][2]][1]), 0.0)
        self.assertEqual(part.material, "materials/test.vmat")

    def test_base_vertex_and_range(self):
        self.mesh.ibuffers[0] = np.array([0, 1, 2, 0, 1, 3], np.uint32)
        part = model.draw_call_arrays(self.mesh, draw_call(3, 3, base=1))
        np.testing.assert_allclose(part.positions[part.triangles[0]], [[1, 0, 0], [0, 1, 0], [1, 1, 0]])
        with self.assertRaises(model.ModelError):
            model.draw_call_arrays(self.mesh, draw_call(3, 3, base=2))


class TestVBIB(unittest.TestCase):
    def test_binary_block(self):
        pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
        vdata = pos.tobytes()
        idata = np.array([0, 1, 2], np.uint16).tobytes()
        attr = b"POSITION".ljust(32, b"\0") + struct.pack("<iIIiIi", 0, model.R32G32B32_FLOAT, 0, 0, 0, 0)
        # layout: header (16) | vb header (24) | ib header (24) | attr (56) | vdata | idata
        vb_at, ib_at, attr_at = 16, 40, 64
        vd_at = attr_at + len(attr)
        id_at = vd_at + len(vdata)
        head = struct.pack("<IIII", vb_at, 1, ib_at - 8, 1)
        vbh = struct.pack("<IIIIIi", 3, 12, attr_at - (vb_at + 8), 1, vd_at - (vb_at + 16), len(vdata))
        ibh = struct.pack("<IIIIIi", 3, 2, 0, 0, id_at - (ib_at + 16), len(idata))
        blob = head + vbh + ibh + attr + vdata + idata
        vbs, ibs = model._vbib(blob, "test")
        self.assertEqual(vbs[0].fields[0].semantic, "POSITION")
        np.testing.assert_allclose(vbs[0].array(vbs[0].fields[0]), pos)
        self.assertEqual(list(ibs[0]), [0, 1, 2])


class TestWorld(unittest.TestCase):
    def test_placements(self):
        tf = [[1, 0, 0, 10], [0, 1, 0, 20], [0, 0, 1, 30]]
        node = {
            "m_layerNames": ["world_layer_base"],
            "m_sceneObjectLayerIndices": [0],
            "m_sceneObjects": [{"m_renderableModel": "maps/x/a.vmdl", "m_vTransform": tf,
                                "m_vTintColor": [1, 0.5, 1, 1], "m_skin": "red"}],
            "m_aggregateSceneObjects": [{
                "m_renderableModel": "maps/x/agg.vmdl", "m_nLayer": 0,
                "m_fragmentTransforms": [tf],
                "m_aggregateMeshes": [
                    {"m_nDrawCallIndex": 0, "m_bHasTransform": False, "m_nLODGroupMask": 0,
                     "m_vTintColor": [255, 0, 0]},
                    {"m_nDrawCallIndex": 1, "m_bHasTransform": True, "m_nLODGroupMask": 1,
                     "m_vTintColor": [255, 255, 255]},
                    {"m_nDrawCallIndex": 2, "m_bHasTransform": False, "m_nLODGroupMask": 2,
                     "m_vTintColor": [255, 255, 255]},  # LOD 1, skipped
                ]}],
        }
        pl = world.placements(node)
        kinds = {p.kind: p for p in pl}
        self.assertEqual(set(kinds), {"object", "fragment", "merged"})
        obj = kinds["object"]
        self.assertEqual(obj.matrix[:3, 3].tolist(), [10, 20, 30])
        self.assertEqual(obj.tint, (1.0, 0.5, 1.0, 1.0))
        self.assertEqual((obj.skin, obj.layer), ("red", "world_layer_base"))
        self.assertEqual(kinds["fragment"].draw_calls, [1])
        self.assertEqual(kinds["merged"].draw_calls, [0])
        self.assertEqual(kinds["merged"].tints, [(1.0, 0.0, 0.0, 1.0)])
        self.assertEqual(obj.overrides, [])
        node["m_materialOverrides"] = [{"m_nSceneObjectIndex": 0, "m_nSubSceneObject": 0, "m_nDrawCallIndex": 1,
                                        "m_pMaterial": "materials/x/painted.vmat"}]
        obj = world.placements(node)[0]
        self.assertEqual(obj.overrides, [(0, 1, "materials/x/painted.vmat")])

    def test_unset_tint(self):
        """3D skyboxes store 0 0 0 0 for objects without a tint (clouds,
        dust, bushes): white, not black and see-through."""
        self.assertEqual(world._tint1([0.0, 0.0, 0.0, 0.0]), (1.0, 1.0, 1.0, 1.0))
        self.assertEqual(world._tint1([0.5, 0.0, 0.0, 1.0]), (0.5, 0.0, 0.0, 1.0))
        self.assertEqual(world._tint1(None), (1.0, 1.0, 1.0, 1.0))

    def test_node_paths(self):
        w = {"m_worldNodes": [{"m_worldNodePrefix": "maps\\x\\worldnodes\\n0"}]}
        self.assertEqual(world.node_paths(w), ["maps/x/worldnodes/n0.vwnod"])


class TestEntities(unittest.TestCase):
    def test_vec(self):
        self.assertEqual(entities.vec("1 2.5 -3"), [1.0, 2.5, -3.0])
        self.assertEqual(entities.vec([1, 2, 3]), [1.0, 2.0, 3.0])
        self.assertEqual(entities.vec(None, default=1.0), [1.0, 1.0, 1.0])
        self.assertEqual(entities.vec("bad"), [0.0, 0.0, 0.0])

    def test_angles(self):
        fwd = lambda p, y, r: entities.angle_matrix(p, y, r)[:, 0]  # noqa: E731
        np.testing.assert_allclose(fwd(0, 90, 0), [0, 1, 0], atol=1e-9)
        np.testing.assert_allclose(fwd(90, 0, 0), [0, 0, -1], atol=1e-9)  # pitch down
        up = entities.angle_matrix(0, 0, 90)[:, 2]
        np.testing.assert_allclose(up, [0, -1, 0], atol=1e-9)
        m = entities.angle_matrix(12, 34, 56)
        np.testing.assert_allclose(m @ m.T, np.identity(3), atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(m), 1.0)

    def test_transform_and_color(self):
        ent = {"origin": "1 2 3", "angles": [0, 90, 0], "scales": "2 2 2", "rendercolor": "255 0 0",
               "renderamt": 128}
        m = entities.transform(ent)
        np.testing.assert_allclose(m @ [1, 0, 0, 1], [1, 4, 3, 1], atol=1e-9)
        r, g, b, a = entities.render_color(ent)
        self.assertEqual((r, g, b), (1.0, 0.0, 0.0))
        self.assertAlmostEqual(a, 128 / 255)

    def test_hidden_entities_are_not_placed(self):
        from cs_map.source2 import world
        base = {"classname": "func_brush", "model": "maps/x/entities/a.vmdl", "origin": [0.0, 0.0, 0.0]}
        for extra, count in (({}, 1), ({"StartDisabled": False, "rendermode": "kRenderNormal"}, 1),
                             ({"StartDisabled": True}, 0), ({"StartDisabled": "1"}, 0),
                             ({"rendermode": "kRenderNone"}, 0)):
            self.assertEqual(len(world.entity_placements([{**base, **extra}])), count, extra)

    def test_entity_placements(self):
        ents = [
            {"classname": "prop_dynamic", "model": "models\\a.vmdl", "origin": "0 0 0", "skin": "default"},
            {"classname": "trigger_multiple", "model": "maps/x/entities/t.vmdl"},
            {"classname": "env_cs_place", "model": "maps/x/entities/p.vmdl"},
            {"classname": "info_player_start", "origin": "0 0 0"},
            {"classname": "func_brush", "model": "maps/x/entities/b.vmdl", "targetname": "door", "skin": "1"},
        ]
        pl = world.entity_placements(ents)
        self.assertEqual([p.model for p in pl], ["models/a.vmdl", "maps/x/entities/b.vmdl"])
        self.assertEqual(pl[0].skin, "")
        self.assertEqual(pl[1].props["cs_map_targetname"], "door")
        self.assertEqual(pl[1].skin, "1")



def cube_hull():
    """Unit cube as RnHull half-edge data (faces as quads, outward)."""
    v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                  [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], np.float32)
    quads = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    edges, faces = [], []
    for f, q in enumerate(quads):
        base = len(edges)
        faces.append(base)
        for i, origin in enumerate(q):
            edges.append([base + (i + 1) % 4, 0, origin, f])   # next, twin (unused), origin, face
    return {"m_VertexPositions": v.tobytes(), "m_Vertices": bytes(8),
            "m_Edges": bytes(np.array(edges, np.uint8).ravel()), "m_Faces": bytes(faces)}


class TestPhysics(unittest.TestCase):
    def test_hull(self):
        v, t = physics.hull_triangles(cube_hull())
        self.assertEqual(t.shape, (12, 3))
        n = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
        out = ((v[t].mean(axis=1) - 0.5) * n).sum(axis=1)
        self.assertTrue(np.all(out > 0))      # all faces point outward
        empty_v, empty_t = physics.hull_triangles({"m_VertexPositions": b""})
        self.assertEqual((len(empty_v), len(empty_t)), (0, 0))

    def test_capsule(self):
        v, t = physics.capsule_triangles([0, 0, 0], [0, 0, 10], 2.0)
        self.assertAlmostEqual(float(v[:, 2].min()), -2.0, places=4)
        self.assertAlmostEqual(float(v[:, 2].max()), 12.0, places=4)
        d = np.linalg.norm(v[:, :2], axis=1)
        self.assertLessEqual(float(d.max()), 2.0 + 1e-4)
        self.assertLess(int(t.max()), len(v))

    def test_groups(self):
        mesh = {"m_Vertices": np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32).tobytes(),
                "m_Triangles": np.array([[0, 1, 2]], np.int32).tobytes()}
        phys = {
            "m_collisionAttributes": [
                {"m_CollisionGroupString": "Default", "m_InteractAsStrings": []},
                {"m_CollisionGroupString": "ConditionallySolid", "m_InteractAsStrings": ["playerclip", "npcclip"]},
            ],
            "m_parts": [{"m_rnShape": {
                "m_hulls": [{"m_nCollisionAttributeIndex": 0, "m_Hull": cube_hull()}],
                "m_meshes": [{"m_nCollisionAttributeIndex": 1, "m_Mesh": mesh},
                             {"m_nCollisionAttributeIndex": 0, "m_Mesh": mesh}],
                "m_spheres": [{"m_nCollisionAttributeIndex": 1, "m_Sphere": {"m_vCenter": [5, 5, 5], "m_flRadius": 1.0}}],
                "m_capsules": [],
            }}],
        }
        groups = physics.collision_groups(phys)
        self.assertEqual(set(groups), {"default", "playerclip+npcclip"})
        v, t = groups["default"]
        self.assertEqual(len(t), 13)                       # cube + triangle
        self.assertEqual(int(t.max()), len(v) - 1)         # indices offset per shape
        with self.assertRaises(physics.PhysicsError):
            physics.mesh_triangles({"m_Vertices": mesh["m_Vertices"],
                                    "m_Triangles": np.array([[0, 1, 5]], np.int32).tobytes()})


def nav_file(version):
    verts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0]], np.float32)
    out = struct.pack("<4I", nav.MAGIC, version, 1, 1)
    if version >= 36:
        out += kv3_writer.write({"m_extra": 1})
    out += struct.pack("<I", len(verts)) + verts.tobytes()
    polys = [(0, 1, 2, 3), (1, 4, 2)]
    out += struct.pack("<I", len(polys))
    for p in polys:
        out += bytes([len(p)]) + struct.pack(f"<{len(p)}I", *p) + struct.pack("<i", -1)
    return out + b"areas follow"


class TestNav(unittest.TestCase):
    def test_versions(self):
        for version in (35, 36):
            with self.subTest(version=version):
                v, sizes, idx = nav.read(nav_file(version))
                self.assertEqual(len(v), 5)
                self.assertEqual(sizes.tolist(), [4, 3])
                self.assertEqual(idx.tolist(), [0, 1, 2, 3, 1, 4, 2])

    def test_errors(self):
        with self.assertRaises(nav.NavError):
            nav.read(bytes(64))
        bad = bytearray(nav_file(35))
        struct.pack_into("<I", bad, 4, 30)
        with self.assertRaises(nav.NavError):
            nav.read(bytes(bad))
        with self.assertRaises(nav.NavError):
            nav.read(nav_file(35)[:60])

    def test_kv3_end(self):
        blob = kv3_writer.write({"a": 1})
        value, end = kv3.parse_end(blob + b"tail")
        self.assertEqual((value, end), ({"a": 1}, len(blob)))



class TestMaterial(unittest.TestCase):
    DATA = {
        "m_materialName": "materials/test/wall.vmat",
        "m_shaderName": "csgo_environment_blend.vfx",
        "m_textureParams": [{"m_name": "g_tColor1", "m_pValue": "materials/test/wall_color.vtex"},
                            {"m_name": "g_tHeight1", "m_pValue": "materials/default/default_height.vtex"}],
        "m_floatParams": [{"m_name": "g_flBlendSoftness2", "m_flValue": 0.25}],
        "m_vectorParams": [{"m_name": "g_vTexCoordScale1", "m_value": [2.0, 3.0, 0.0, 0.0]}],
        "m_intParams": [{"m_name": "F_ALPHA_TEST", "m_nValue": 1}],
    }

    def test_from_data(self):
        m = material.Material.from_data(self.DATA)
        self.assertEqual((m.shader, m.name), ("csgo_environment_blend", "wall"))
        self.assertEqual(m.texture("g_tColor1"), "materials/test/wall_color.vtex")
        self.assertEqual(m.texture("g_tHeight1"), "")            # engine default
        self.assertEqual(m.texture("g_tNormal1"), "")
        self.assertEqual(m.f("g_flBlendSoftness2"), 0.25)
        self.assertEqual(m.v("g_vTexCoordScale1")[:2], [2.0, 3.0])
        self.assertEqual(m.v("g_vMissing", (1, 1, 1, 1)), [1, 1, 1, 1])
        self.assertEqual(m.i("F_ALPHA_TEST"), 1)
        self.assertFalse(m.is_tool)
        self.assertTrue(material.Material("materials/tools/toolsnodraw.vmat", "x", {}, {}, {}, {}).is_tool)

    def test_light_blocker(self):
        """Light blockers are invisible but opaque for shadow rays, other tools never."""
        import bpy

        from cs_map.importer import materials

        class Game:
            def resource(self, path, map_name=None):
                flag = {"m_name": "mapbuilder.blocklight", "m_nValue": int("blocklight" in path)}

                class Res:
                    def kv(self, block):
                        return {"m_intAttributes": [flag]}
                return Res()

        for name, blocks in (("toolsblocklight", True), ("toolsnodraw", False)):
            mat = bpy.data.materials.new(name)
            mat.use_nodes = True
            materials.build(Game(), "test", mat, f"materials/tools/{name}.vmat")
            alpha = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["Alpha"]
            self.assertEqual([link.from_socket.name for link in alpha.links], ["Is Shadow Ray"] if blocks else [])
            self.assertEqual(alpha.default_value, 0.0)

    def test_codec(self):
        deps = [{"m_String": "Texture Compiler Version"},
                {"m_String": "Texture Compiler Version Mip HemiOctIsoRoughness_RG_B"},
                {"m_String": "Texture Compiler Version LegacySource1InvertNormals"},
                {"m_String": "Texture Compiler Version Image Mod2X"}]
        res = Resource(kv3_writer.resource([("RED2", kv3_writer.write({"m_SpecialDependencies": deps})),
                                            ("DATA", kv3_writer.write({}))]), "t.vtex_c")
        self.assertEqual(material.texture_codec(res), {material.HEMI_OCT, material.INVERT_GREEN, material.MOD2X})


if __name__ == "__main__":
    unittest.main()
