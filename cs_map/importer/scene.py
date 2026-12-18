# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Import a whole map into the scene: world geometry, then entities."""

import math
import os
import time

import bpy
import numpy as np
from mathutils import Matrix, Vector

from .. import utils
from ..library import probes as probe_lib
from ..library import textures
from ..source2 import cables, entities, lights, model, nav, physics, probes, world
from ..source2 import region as regions
from . import animate, baked, lighting, preview, water
from . import mesh as meshes


class ImportStats:
    def __init__(self):
        self.objects = 0
        self.meshes = 0
        self.triangles = 0
        self.vertices = 0
        self.failed = []
        self.seconds = 0.0

    def __str__(self):
        return (f"{self.objects} objects, {self.meshes} meshes, {self.triangles / 1e6:.2f} M triangles"
                f" in {self.seconds:.1f} s" + (f", {len(self.failed)} models failed" if self.failed else ""))


def _blender_matrix(m, scale):
    m = np.array(m, dtype=np.float64)
    m[:3, 3] *= scale
    return Matrix(m.tolist())


TOOLS_PREFIX = "materials/tools/"
OVERLAY_OFFSET = 0.05   # Source units (about 1.3 mm)
OVERLAY_STEP = 0.004    # between decals: a Cycles ray passing one misses the next in the same plane


def is_tool_mesh(me):
    """Only tool materials (light blockers, nodraw, ...): invisible in game."""
    mats = [m.get("cs_map_vmat", "") for m in me.materials if m is not None]
    return bool(mats) and all(m.startswith(TOOLS_PREFIX) for m in mats)


def _shadow_only(obj):
    obj.visible_camera = False
    obj.visible_diffuse = False
    obj.visible_glossy = False
    obj.visible_transmission = False
    obj.visible_volume_scatter = False
    obj.visible_shadow = True


def skin_map(groups, skin):
    """{default vmat (lower case): skin vmat} for a skin name or index."""
    if not groups or skin in ("", "default", "0", 0):
        return {}
    target = None
    for g in groups:
        if g.get("m_name", "").lower() == str(skin).lower():
            target = g
            break
    if target is None and str(skin).isdigit() and int(skin) < len(groups):
        target = groups[int(skin)]
    if target is None or target is groups[0]:
        return {}
    base = groups[0].get("m_materials", [])
    return {a.lower(): b for a, b in zip(base, target.get("m_materials", [])) if a and b and a.lower() != b.lower()}


def _short(path):
    return os.path.splitext(os.path.basename(path))[0]


class _BoxPart:
    """Stand-in with the corners of a bounding box as positions."""

    def __init__(self, box):
        self.positions = np.array(box)


LIGHT_REACH = 1024.0    # Source units, for lights without a range


def _light_in_region(lt, region):
    if lt.kind == "SUN":
        return True
    return region.sphere(lt.matrix[:3, 3], lt.range if lt.range > 0 else LIGHT_REACH)


def _cut_polygons(verts, sizes, idx, region):
    """Nav polygons with the centroid in the region (same layout as nav.read)."""
    verts = np.asarray(verts)
    sizes = np.asarray(sizes, np.int64)
    idx = np.asarray(idx, np.int64)
    if not len(sizes):
        return verts, sizes, idx
    starts = np.concatenate(([0], np.cumsum(sizes)[:-1]))
    centroids = np.add.reduceat(verts[idx], starts, axis=0) / sizes[:, None]
    keep = region.contains(centroids)
    corner_keep = np.repeat(keep, sizes)
    return verts, sizes[keep], idx[corner_keep]


class MapImporter:
    """Builds collections, meshes and objects for one map.

    ``progress(fraction, text)`` is called between models.
    """

    def __init__(self, game, map_name, scale=None, progress=None, collision=False, nav=False,
                 materials=True, texture_size=None, lighting=True, fog=True, baked=False, region=None,
                 skybox=True, as_skybox=False, rain=True, sounds=False, volume=False, quality="FULL",
                 compress=False, weather="ORIGINAL"):
        self.game = game
        self.map = map_name
        self.scale = utils.unit_scale() if scale is None else scale
        self.progress = progress or (lambda f, t: None)
        self.stats = ImportStats()
        self.materials = {}
        self.root = None
        self.tools_col = None
        self.entities = []
        self.collision = collision
        self.with_materials = materials
        self.compress = compress        # textures that stay compressed on the GPU
        self.quality = quality          # utils.QUALITIES, an explicit texture_size stays as given
        self.texture_size = utils.scaled_size(utils.texture_size(), quality) if texture_size is None else texture_size
        self.missing_textures = []
        self.meshes = []
        self.animated = {}              # (model, sequence, loop) -> [(object, draw call indices)]
        self.followers = []             # objects on a parent attachment
        self.groups = []
        self.nav = nav
        self.lighting = lighting
        self.fog = fog
        self.baked = baked and lighting
        self.region = region            # source2.region.Region or None (whole map)
        self.skybox = skybox            # also import a 3D skybox shipped as its own map
        self.as_skybox = as_skybox      # this import is a 3D skybox: no world, lights, view, fog
        self.skybox_root = None
        self.sky_entities = []          # of the 3D skybox map
        self.post = None                # lighting.Post: tone map and color correction
        self.reflection_probes = []     # EEVEE sphere probes at the game's cubemaps
        self.rain = rain                # rain emitters of the map (de_train ...)
        self.rain_objects = []
        self.weather = weather          # ORIGINAL or RAIN: rain over the open sky (#30)
        self.sounds = sounds            # soundscapes and ambient sounds as speakers
        self.sound_objects = []
        self.volume = volume and lighting and not baked     # irradiance volume (EEVEE, relit)
        # own materials per import: each has its own lightmap / light setup
        self.label = "3D Sky" if as_skybox else ""
        self.scope = f"{map_name}|{'baked' if self.baked else 'relit'}" + ("|3D Sky" if as_skybox else "")
        self.world_data = None
        self.lights = []
        self.sun = None                 # (direction towards it, color x irradiance), Source axes
        self.world = None

    # -- collections ----------------------------------------------------------

    def _collection(self, name, parent):
        col = bpy.data.collections.new(name)
        parent.children.link(col)
        return col

    def _tools(self):
        """Light blockers and other tool geometry: shadow only, hidden in the viewport."""
        if self.tools_col is None:
            self.tools_col = self._collection(f"{self.map} Tools", self.root)
            self.tools_col.hide_viewport = True
        return self.tools_col

    # -- models ---------------------------------------------------------------

    def _load_model(self, path):
        res = self.game.resource(path, self.map)
        ms = model.meshes(res)
        flat = [(m, dc) for m in ms for dc in m.draw_calls]
        data = res.kv("DATA") if res.has("DATA") else {}
        self.groups = data.get("m_materialGroups") or []
        return flat

    def _parts(self, flat, cache, indices):
        out = []
        for i in indices:
            if i not in cache:
                m, dc = flat[i]
                cache[i] = model.draw_call_arrays(m, dc)
            out.append(cache[i])
        return out

    def _mesh(self, name, parts, tints=None):
        me = meshes.build(name, parts, self.scale, tints=tints, materials=self.materials, scope=self.scope, label=self.label)
        self.stats.meshes += 1
        self.meshes.append(me)
        self.stats.triangles += len(me.polygons)
        self.stats.vertices += len(me.vertices)
        return me

    def _object(self, name, me, placement, col):
        obj = bpy.data.objects.new(name, me)
        if is_tool_mesh(me):
            col = self._tools()
            _shadow_only(obj)
        obj.matrix_world = _blender_matrix(placement.matrix, self.scale)
        if placement.tint != (1.0, 1.0, 1.0, 1.0):
            obj.color = placement.tint
        obj["cs_map_model"] = placement.model
        if placement.skin:
            obj["cs_map_skin"] = placement.skin
        for key, value in placement.props.items():
            obj[key] = value
        if "cs_map_parent" in placement.props:
            self.followers.append(obj)
        col.objects.link(obj)
        self.stats.objects += 1
        return obj

    def _build(self, jobs):
        """Objects for (placement, collection) pairs, grouped by model."""
        by_model = {}
        for job in jobs:
            by_model.setdefault(job[0].model.lower(), []).append(job)
        n = len(by_model)
        for k, (path, group) in enumerate(by_model.items()):
            self.progress(k / max(n, 1), f"Geometry {k + 1}/{n}")
            try:
                flat = self._load_model(path)
            except Exception as exc:  # keep going, report at the end
                self.stats.failed.append((path, str(exc)))
                utils.log.warning("cs.map: %s: %s", path, exc)
                continue
            cache = {}
            built = {}
            bounds = {}
            name = _short(path)
            for p, col in group:
                if p.draw_calls is None:
                    key = ("all",)
                    indices = range(len(flat))
                else:
                    key = (p.kind, tuple(p.draw_calls))
                    indices = [i for i in p.draw_calls if i < len(flat)]
                if self.region is not None and p.kind != "merged":
                    # props and fragments: whole, if their bounds touch the region
                    box = bounds.get(key)
                    if key not in bounds:
                        try:
                            box = bounds[key] = regions.aabb(self._parts(flat, cache, indices))
                        except model.ModelError:
                            box = bounds[key] = None
                    if box is None:
                        continue
                    lo, hi = regions.aabb([_BoxPart(box)], p.matrix)
                    if not self.region.intersects(lo, hi):
                        continue
                me = built.get(key)
                if me is None:
                    try:
                        parts = self._parts(flat, cache, indices)
                    except model.ModelError as exc:
                        self.stats.failed.append((path, str(exc)))
                        continue
                    tints = p.tints
                    if self.region is not None and p.kind == "merged":
                        cut = [regions.cut_part(part, self.region) for part in parts]
                        tints = [t for t, c in zip(tints, cut) if c is not None] if tints else tints
                        parts = [c for c in cut if c is not None]
                        if not parts:
                            continue
                    me = built[key] = self._mesh(name, parts, tints)
                obj = self._object(name, me, p, col)
                if p.animation and len(me.polygons):
                    self.animated.setdefault((path, p.animation, p.loop), []).append((obj, list(indices)))
                if p.skin:
                    self._apply_skin(obj, p.skin)
                if p.overrides:
                    self._apply_overrides(obj, flat, p.overrides)

    def _animate(self):
        """Moving props. Last: everything before samples the props at rest.
        Entities on an attachment of a moving prop follow its bone."""
        carriers = {}                   # targetname -> (armature, {attachment: bone})
        for (path, name, loop), objects in self.animated.items():
            try:
                res = self.game.resource(path, self.map)
                arms = animate.animate(res, self._load_model(path), objects, name, self.scale, loop)
                if arms:
                    bones = model.attachment_bones(res)
                    for (obj, _indices), arm in zip(objects, arms):
                        if obj.get("cs_map_targetname"):
                            carriers.setdefault(obj["cs_map_targetname"], (arm, bones))
            except Exception as exc:
                self.stats.failed.append((path, f"animation {name}: {exc}"))
        if not carriers:
            return
        for obj in self.followers:
            hit = carriers.get(obj.get("cs_map_parent", ""))
            if hit is not None and obj.get("cs_map_attachment") in hit[1]:
                animate.follow(obj, hit[0], hit[1][obj["cs_map_attachment"]])

    def _apply_skin(self, obj, skin):
        """Swap materials of one object to a material group (skin) of its model."""
        override = skin if skin.lower().endswith(".vmat") else ""   # skin given as material path
        mapping = {} if override else skin_map(self.groups, skin)
        if not mapping and not override:
            return
        for slot in obj.material_slots:
            if slot.material is None:
                continue
            new = override or mapping.get(slot.material.get("cs_map_vmat", ""))
            if not new:
                continue
            slot.link = "OBJECT"
            slot.material = self._material(new)

    def _apply_overrides(self, obj, flat, overrides):
        """World node material overrides: (mesh, draw call) -> material.

        Applied per material slot, i.e. to all draw calls of the object that
        share the original material.
        """
        firsts = {}
        for k, (m, _dc) in enumerate(flat):
            firsts.setdefault(m.index, k)
        mapping = {}
        for sub, dci, vmat_path in overrides:
            k = firsts.get(sub, 0) + dci
            if vmat_path and 0 <= k < len(flat):
                mapping[(flat[k][1].get("m_material") or "").lower()] = vmat_path
        for slot in obj.material_slots:
            new = mapping.get(slot.material.get("cs_map_vmat", "")) if slot.material else None
            if new:
                slot.link = "OBJECT"
                slot.material = self._material(new)

    def _material(self, path):
        key = path.lower()
        mat = self.materials.get(key)
        if mat is None:
            mat = self.materials[key] = meshes.get_material(path, self.scope, self.label)
        return mat

    def _offset_overlays(self):
        """Decals are coplanar with the surface below (the game uses a depth
        bias); push overlay meshes a tiny bit along their normals. Where
        decals overlap, the one the game draws later lies higher: order by
        render order, then scene object (:data:`world.OVERLAY_ORDER`), then
        draw call and piece. Pieces that touch nothing stay at the lowest
        step, so the stack stays as thin as the deepest overlap."""
        users = {}
        root = getattr(self, "root", None)
        for o in root.all_objects if root is not None else ():
            if o.type == "MESH":
                users.setdefault(o.data, []).append(o)
        pieces = []         # (key, mesh, vertex mask, lo, hi)
        for k, me in enumerate(self.meshes):
            mats = [m for m in me.materials if m is not None]
            # the map compiler names the meshes of overlays with any other material
            if not mats or not ("mesh_overlay" in me.name or all(m.get("cs_map_overlay") for m in mats)):
                continue
            nrm = me.attributes.get("custom_normal")
            if nrm is None or not len(me.vertices):
                continue
            objs = users.get(me, [])
            orders = [tuple(o[world.OVERLAY_ORDER]) for o in objs if world.OVERLAY_ORDER in o]
            order = min(orders) if orders else (0, 1 << 30, k)
            n = len(me.vertices)
            co = np.empty(n * 3, np.float32)
            me.vertices.foreach_get("co", co)
            co = co.reshape(-1, 3)
            mw = np.array(objs[0].matrix_world, np.float64) if objs else np.identity(4)
            wco = co @ mw[:3, :3].T + mw[:3, 3]
            me.calc_loop_triangles()
            tris = np.empty(len(me.loop_triangles) * 3, np.int32)
            me.loop_triangles.foreach_get("vertices", tris)
            piece = meshes.islands(n, tris.reshape(-1, 3))
            for i in range(int(piece.max()) + 1 if n else 0):
                mask = piece == i
                if mask.any():
                    pieces.append(((*order, i), me, mask, wco[mask].min(0), wco[mask].max(0)))
        pieces.sort(key=lambda p: p[0])
        eps = 1.0 * self.scale
        lo = np.array([p[3] for p in pieces]).reshape(-1, 3) - eps
        hi = np.array([p[4] for p in pieces]).reshape(-1, 3) + eps
        layer = np.zeros(len(pieces), np.int64)
        for j in range(1, len(pieces)):
            touch = np.all((lo[:j] <= hi[j]) & (hi[:j] >= lo[j]), axis=1)
            if touch.any():
                layer[j] = layer[:j][touch].max() + 1
        dist = {}
        for (_key, me, mask, _lo, _hi), step in zip(pieces, layer):
            d = dist.setdefault(me, np.zeros(len(me.vertices), np.float32))
            d[mask] = (OVERLAY_OFFSET + OVERLAY_STEP * step) * self.scale
        for me, d in dist.items():
            n = len(me.vertices)
            co = np.empty(n * 3, np.float32)
            nv = np.empty(n * 3, np.float32)
            me.vertices.foreach_get("co", co)
            me.attributes["custom_normal"].data.foreach_get("vector", nv)
            me.vertices.foreach_set("co", (co + nv * np.repeat(d, 3)).astype(np.float32))
            me.update()
        self.overlay_layers = int(layer.max()) + 1 if len(layer) else 0

    def _measure_uv_density(self):
        """Parallax windows shift their interior layers by a depth in world
        units; the node tree needs world units per UV unit. Measured per
        material over its faces: sqrt(surface area / UV area)."""
        from . import materials as builder
        sums = {}
        for me in self.meshes:
            uv = me.uv_layers.get("UVMap")
            if uv is None or not len(me.polygons):
                continue
            idx = [i for i, m in enumerate(me.materials)
                   if m is not None and m.get("cs_map_shader") == builder.PARALLAX]
            if not idx:
                continue
            n = len(me.loops)
            co = np.empty(len(me.vertices) * 3, np.float64)
            me.vertices.foreach_get("co", co)
            co = co.reshape(-1, 3)
            vi = np.empty(n, np.int64)
            me.loops.foreach_get("vertex_index", vi)
            uvs = np.empty(n * 2, np.float64)
            uv.data.foreach_get("uv", uvs)
            uvs = uvs.reshape(-1, 2)
            start = np.empty(len(me.polygons), np.int64)
            me.polygons.foreach_get("loop_start", start)
            mi = np.empty(len(me.polygons), np.int64)
            me.polygons.foreach_get("material_index", mi)
            # triangles: every polygon is a triangle in these meshes, fans otherwise
            total = np.empty(len(me.polygons), np.int64)
            me.polygons.foreach_get("loop_total", total)
            for i in idx:
                sel = (mi == i) & (total >= 3)
                a, b, c = start[sel], start[sel] + 1, start[sel] + 2
                p = co[vi[b]] - co[vi[a]], co[vi[c]] - co[vi[a]]
                area = 0.5 * np.linalg.norm(np.cross(p[0], p[1]), axis=1).sum()
                q = uvs[b] - uvs[a], uvs[c] - uvs[a]
                uv_area = 0.5 * np.abs(q[0][:, 0] * q[1][:, 1] - q[0][:, 1] * q[1][:, 0]).sum()
                s = sums.setdefault(me.materials[i].name, [me.materials[i], 0.0, 0.0])
                s[1] += area
                s[2] += uv_area
        for mat, area, uv_area in sums.values():
            node = mat.node_tree.nodes.get(builder.UV_DENSITY) if mat.node_tree else None
            if node is not None and uv_area > 1e-12 and area > 0:
                node.outputs[0].default_value = math.sqrt(area / uv_area)

    def _build_materials(self):
        from . import materials as builder
        images = {}
        items = [(k, m) for k, m in self.materials.items() if k]
        n = len(items)
        for k, (path, mat) in enumerate(items):
            if k % 10 == 0:
                self.progress(k / max(n, 1), f"Materials {k + 1}/{n}")
            try:
                self.missing_textures += builder.build(self.game, self.map, mat, path, self.texture_size, images, self.scale,
                                                       sun=self.sun, compressed=self.compress)
            except Exception as exc:  # one broken material must not stop the import
                self.stats.failed.append((path, f"material: {exc}"))
                utils.log.warning("cs.map: material %s: %s", path, exc)
        if not self.compress:
            return
        try:
            textures.compress([i for i in images.values() if i is not None],
                              lambda k, n: self.progress(0.91, f"Textures {k}/{n}") if k % 10 == 0 else None)
        except Exception as exc:    # only costs GPU memory
            self.stats.failed.append(("textures", str(exc)))

    def _helper_object(self, name, me, col, color):
        obj = bpy.data.objects.new(name, me)
        obj.display_type = "WIRE"
        obj.hide_render = True
        obj.color = color
        col.objects.link(obj)
        self.stats.objects += 1
        return obj

    def _import_collision(self, root):
        path = f"maps/{self.map}/world_physics.vmdl"
        try:
            groups = physics.collision_groups(self.game.resource(path, self.map).kv("PHYS"))
        except Exception as exc:
            self.stats.failed.append((path, str(exc)))
            return
        col = self._collection(f"{self.map} Collision", root)
        col.hide_render = True
        for name, (verts, tris) in sorted(groups.items()):
            if self.region is not None:
                verts, tris = regions.cut_triangles(verts, tris, self.region)
                if not len(tris):
                    continue
            me = meshes.build_polygons(f"collision_{name}", verts, None, tris, self.scale)
            color = (0.2, 0.8, 1.0, 1.0) if name == "default" else (1.0, 0.5, 0.1, 1.0)
            obj = self._helper_object(f"collision_{name}", me, col, color)
            obj["cs_map_collision"] = name

    def _import_nav(self, root):
        path = f"maps/{self.map}.nav"
        try:
            verts, sizes, idx = nav.read(self.game.read(path, self.map))
        except Exception as exc:
            self.stats.failed.append((path, str(exc)))
            return
        if self.region is not None:
            verts, sizes, idx = _cut_polygons(verts, sizes, idx, self.region)
        col = self._collection(f"{self.map} Nav", root)
        col.hide_render = True
        me = meshes.build_polygons("nav_mesh", verts, sizes, idx, self.scale)
        self._helper_object("nav_mesh", me, col, (0.3, 1.0, 0.3, 1.0))

    def _probe_sampler(self):
        """Samples the light probe volumes at points in Blender units, or None."""
        vols = probes.volumes(self.entities)
        if not vols:
            return None
        imp = self
        atlases = {}

        def atlas(path):
            if path not in atlases:
                try:
                    atlases[path] = probe_lib.atlas(imp.game, path, imp.map)
                except Exception as exc:
                    imp.stats.failed.append((path, f"light probes: {exc}"))
                    atlases[path] = None
            return atlases[path]

        class Sampler:
            @staticmethod
            def many(points):
                return probes.ambient_many(atlas, vols, np.asarray(points, np.float64) / imp.scale)
        return Sampler()

    def _import_lighting(self, root, context):
        info = baked.lighting_info(self.world_data) if self.baked else None
        if self.baked and info is None:
            self.stats.failed.append(("lightmaps", "map has no lightmaps, using relit lighting"))
        if info is not None and self.with_materials:
            try:
                image = baked.load_irradiance(self.game, self.map, info, baked.lightmap_size(self.quality))
            except Exception as exc:
                self.stats.failed.append(("lightmaps", str(exc)))
                info = None
            else:
                scale = tuple(info.get("m_vLightmapUvScale") or (1.0, 1.0))[:2]
                try:
                    directional = baked.load_irradiance(self.game, self.map, info, baked.lightmap_size(self.quality),
                                                        name="directional_irradiance")
                except Exception:
                    directional = None
                objs = [o for o in root.all_objects if o.type == "MESH"]
                mats = [m for m in self.materials.values() if m is not None]
                known = len(mats)
                sampler = self._probe_sampler()
                baked.apply(mats, objs, image, scale, sampler, directional)
                for m in mats[known:]:      # copies for per vertex probes, for the cubemaps below
                    self.materials[m.name.lower()] = m
                if not self.as_skybox:
                    self.field_sampler = sampler     # probe field at the end of the import (#82)
        if self.as_skybox:
            return              # lit by the main map's sun and world
        col = self._collection(f"{self.map} Lights", root)
        lts = lights.lights(self.entities)
        if self.region is not None:
            lts = [lt for lt in lts if _light_in_region(lt, self.region)]
        lighting.apply_cookies(self.game, self.map, lts, self.stats.failed)
        sun_ent = next((e for e in self.entities if e.get("classname") == "light_environment"), {})
        lighting.place_spots([lt for lt in lts if info is None or not lt.baked], context.scene,
                             context.evaluated_depsgraph_get(), self.scale)
        lighting.focus_beams(lts, context.scene, context.evaluated_depsgraph_get(), self.scale)
        self.lights = lighting.build_lights([lt for lt in lts if info is None or not lt.baked], self.scale, col)
        if info is not None:
            # baked lights: their diffuse light is in the lightmap, the
            # highlights on glossy surfaces are not
            highlights = lighting.build_lights([lt for lt in lts if lt.baked], self.scale, col,
                                               specular_only=True)
            lighting.keep_highlights_off(highlights, root.all_objects, lambda o: water.is_water(o.data))
            self.lights += highlights
        for lamp in self.lights:
            if lamp.data.type == "SUN":
                lamp[preview.CHANNEL] = int(float(sun_ent.get("bakedshadowindex") or 0))
        cubes = probes.cubemaps(self.entities)
        if self.region is not None:
            cubes = [c for c in cubes if self.region.sphere(c.origin, c.radius)]
        if cubes:
            pcol = self._collection(f"{self.map} Reflection Probes", root)
            free = lighting.open_way(context.scene, context.evaluated_depsgraph_get(), self.scale)
            self.reflection_probes = lighting.reflection_probes(cubes, self.scale, pcol, free)
            from . import cubemaps
            cubemaps.apply(self.game, self.map, cubes, list(self.materials.values()),
                           [o for o in root.all_objects if o.type == "MESH"], self.scale, self.stats.failed)
        self.world = lighting.build_world(self.game, self.map, self.entities, self.stats.failed,
                                          baked=info is not None, sky_ents=self.sky_entities)
        scene = context.scene
        scene.world = self.world
        lighting.apply_view(scene, self.game, self.map, self.entities)
        try:
            self.post = lighting.post_process(self.game, self.map, self.entities)
        except Exception as exc:
            self.stats.failed.append(("post processing", str(exc)))
        if info is not None:
            baked.render_settings(scene)

    # -- weather --------------------------------------------------------------

    def _import_cables(self, col):
        """Cables and power lines, one mesh per cable: its pivot is its first node."""
        ropes, infos, effects = [], [], {}
        for ent in self.entities:
            if not cables.is_cable(ent) or str(ent.get("start_active", True)).lower() in ("0", "false"):
                continue
            effect = str(ent.get("effect_name") or cables.DEFAULT_EFFECT)
            try:
                if effect not in effects:
                    effects[effect] = cables.material(self.game, self.map, effect)
                rope = cables.layout(ent, entities.transform(ent)) if effects[effect] else None
            except Exception as exc:
                self.stats.failed.append((effect, str(exc)))
                continue
            if rope is None or (self.region is not None and not self.region.intersects(
                    rope[0].min(axis=0), rope[0].max(axis=0))):
                continue
            ropes.append(rope)
            infos.append((ent, effects[effect]))
        hanging = cables.settle(ropes, [float(ent.get("slack", 0.5)) for ent, _m in infos])
        for (ent, mat), pos, rope in zip(infos, hanging, ropes):
            origin = np.identity(4)
            origin[:3, 3] = pos[0]
            p, nrm, uv, tris = cables.tube(pos - pos[0], rope[1])
            tint = [float(c) / 255.0 for c in ent.get("color_tint", (255, 255, 255))[:3]]
            part = model.Part(p, nrm, {"UVMap": uv}, {}, tris, mat)
            place = world.Placement("entity", "", origin, (*tint, 1.0), props={"cs_map_class": ent["classname"]})
            self._object(f"Cable {ent.get('hammerUniqueId', '')}".strip(), self._mesh("cable", [part]), place, col)

    def _import_rain(self, root, scene=None):
        from . import weather
        if not any(weather.is_rain(e) for e in self.entities):
            return
        col = self._collection(f"{self.map} Rain", root)
        near = self.region.near if self.region is not None else None
        self.rain_objects, _skipped = weather.build_rain(self.game, self.map, self.entities, self.scale, col,
                                                         near=near, errors=self.stats.failed,
                                                         max_size=self.texture_size)
        if scene is not None and any(o.get("cs_map_splash") for o in self.rain_objects):
            weather.allow_overlap(scene)
        if not col.objects:
            bpy.data.collections.remove(col)

    def _import_open_rain(self, root, scene):
        from . import rainfall
        tools = set(self.tools_col.all_objects) if self.tools_col is not None else set()
        ground = [o for o in root.all_objects
                  if o.type == "MESH" and o not in tools and not o.get("cs_map_effect")]
        col = self._collection(f"{self.map} Rain Open Sky", root)
        near = self.region.near if self.region is not None else None
        self.rain_objects += rainfall.build(self.game, self.map, ground, self.scale, col, scene, near=near,
                                            errors=self.stats.failed, max_size=self.texture_size)
        if not col.objects:
            bpy.data.collections.remove(col)

    def _import_sounds(self, root, scene):
        from . import sounds
        if not any(sounds.is_sound(e) for e in self.entities):
            return
        col = self._collection(f"{self.map} Sounds", root)
        near = self.region.near if self.region is not None else None
        self.sound_objects = sounds.build(self.game, self.map, self.entities, self.scale, col, scene,
                                          near=near, errors=self.stats.failed)
        if not col.objects:
            bpy.data.collections.remove(col)

    def _bake_volume(self, root, context):
        """Before the 3D skybox is there: it is no part of the light inside."""
        from . import volume
        obj = volume.add(root.all_objects, root)
        if obj is None:
            return
        try:
            volume.bake(context, obj)
        except RuntimeError as exc:
            self.stats.failed.append(("irradiance volume", str(exc)))

    def _fog_layers(self):
        """Fog of the map and of the 3D skybox with the sky each takes its color from."""
        if not (self.fog and self.lighting):
            return [], []
        skies = {}

        def prepare(fog):
            if fog.sky_material not in skies:       # the map's cubemap fog serves both
                skies[fog.sky_material] = lighting.fog_sky(self.game, self.map, fog, self.stats.failed)
            return fog, skies[fog.sky_material]
        both = ([prepare(f) for f in fogs] for fogs in lights.fog(self.entities, self.sky_entities))
        return tuple([(f, sky) for f, sky in fogs if sky or not f.sky_material] for fogs in both)

    def _setup_compositor(self, root, context):
        """Fog and the 3D skybox (own view layer, drawn behind the map)."""
        scene = context.scene
        fogs, sky_fogs = self._fog_layers()
        sky_layer = None
        if self.skybox_root is not None:
            keep = [c for c in root.children if c.all_objects and all(o.type == "LIGHT" for o in c.all_objects)]
            sky_layer = lighting.skybox_layer(scene, self.skybox_root, keep)
        if not fogs and not sky_fogs and sky_layer is None and self.post is None:
            return
        done = lighting.setup_fog(scene, fogs, self.scale, sky_layer, self.post, sky_fogs)
        what = ", ".join(w for w, on in (("fog", bool(fogs or sky_fogs)), ("3D skybox layering", sky_layer is not None),
                                         ("tone map and color correction", self.post is not None)) if on)
        if done and self.post is not None:
            lighting.post_view(scene)
        if done is None:
            self.stats.failed.append((what, "needs Blender 5.0 or newer, skipped"))
        elif not done:
            self.stats.failed.append((what, "scene has its own compositor setup, skipped"))

    # -- 3D skybox ------------------------------------------------------------

    def _skybox_map(self):
        ref = next((e for e in self.entities if e.get("classname") == "skybox_reference"), None)
        return self.game.skybox_map(self.map, ref.get("targetMapName", "")) if ref else None

    def _skybox_entities(self):
        """Entities of the 3D skybox map (its sky and fog), also without importing its geometry."""
        name = self._skybox_map()
        if not name:
            return []
        try:
            return entities.entities(self.game, name, world.world_placements(self.game, name)[0])
        except Exception as exc:
            self.stats.failed.append((f"3D skybox {name}", str(exc)))
            return []

    def _import_skybox(self, root, context):
        """The 3D skybox map under an empty that scales it around its
        sky_camera: a skybox point p shows at (p - camera) * scale."""
        name = self._skybox_map()
        if not name:
            return
        sub = MapImporter(self.game, name, scale=self.scale, materials=self.with_materials,
                          texture_size=self.texture_size, lighting=self.lighting, fog=False,
                          baked=self.baked, skybox=False, as_skybox=True, quality=self.quality, compress=self.compress)
        try:
            sky_root = sub.run(context)
        except Exception as exc:
            self.stats.failed.append((f"3D skybox {name}", str(exc)))
            return
        self.stats.failed += [(f"3D skybox: {p}", e) for p, e in sub.stats.failed]
        self.missing_textures += sub.missing_textures
        self.stats.objects += sub.stats.objects
        self.stats.triangles += sub.stats.triangles
        context.scene.collection.children.unlink(sky_root)
        root.children.link(sky_root)
        sky_root.name = f"{self.map} 3D Skybox"
        cam = next((e for e in sub.entities if e.get("classname") == "sky_camera"), None)
        if cam is None:
            self.stats.failed.append((f"3D skybox {name}", "no sky_camera, left at its own position"))
            self.skybox_root = sky_root
            return
        factor = float(cam.get("scale") or 16.0)
        origin = Vector(entities.vec(cam.get("origin"))) * self.scale
        pivot = bpy.data.objects.new(f"{self.map} 3D Skybox", None)
        pivot.empty_display_type = "PLAIN_AXES"
        pivot.matrix_world = Matrix.Translation(-origin * factor) @ Matrix.Scale(factor, 4)
        pivot["cs_map_skybox"] = name
        sky_root.objects.link(pivot)
        for o in list(sky_root.all_objects):    # parenting rebuilds the collection while iterating
            if o is pivot:
                continue
            if o.parent is None:
                o.parent = pivot
            o.visible_shadow = False            # as in the game: no shadows onto the map
            if not o.visible_camera:            # shadow-only tool geometry: nothing left to show
                o.hide_render = True
        self.skybox_root = sky_root

    # -- run ------------------------------------------------------------------

    def run(self, context=None):
        t0 = time.perf_counter()
        context = context or bpy.context
        root = self.root = bpy.data.collections.new(self.map)
        root["cs_map_map"] = self.map
        context.scene.collection.children.link(root)
        world_col = self._collection(f"{self.map} World", root)

        self.progress(0.0, "Reading world")
        world_data, placements = world.world_placements(self.game, self.map)
        self.world_data = world_data
        jobs = [(p, world_col) for p in placements]
        try:
            ents = entities.entities(self.game, self.map, world_data)
        except Exception as exc:
            ents = []
            self.stats.failed.append(("entities", str(exc)))
        self.entities = ents
        try:
            self.sun = None if self.as_skybox else lights.sun(lights.lights(ents))
        except Exception:
            self.sun = None
        ent_col = self._collection(f"{self.map} Entities", root)
        jobs += [(p, ent_col) for p in world.entity_placements(ents)]
        if self.region is not None:
            # skip far away props without reading their model
            jobs = [(p, c) for p, c in jobs if p.kind == "merged" or self.region.near(p.matrix[:3, 3])]
        self._build(jobs)
        self._import_cables(ent_col)
        if not self.as_skybox:
            self.sky_entities = self._skybox_entities()
        if self.with_materials:
            self._build_materials()
            self._offset_overlays()
            self._measure_uv_density()
            self.progress(0.92, "Water depth")
            water.add_depth(context.scene, set(self.meshes), self.scale,
                            *(self.sun if self.sun is not None else (None,)))
        if self.lighting:
            self.progress(0.93, "Lighting")
            self._import_lighting(root, context)
        if self.rain and not self.as_skybox:
            self.progress(0.935, "Rain")
            self._import_rain(root, context.scene)
        if self.weather == "RAIN" and not self.as_skybox:
            self.progress(0.9355, "Rain over the open sky")
            self._import_open_rain(root, context.scene)
        if self.sounds and not self.as_skybox:
            self.progress(0.936, "Sounds")
            self._import_sounds(root, context.scene)
        if self.volume and not self.as_skybox:
            self.progress(0.937, "Irradiance volume")
            self._bake_volume(root, context)
        if self.skybox and not self.as_skybox and self.region is None:
            self.progress(0.94, "3D skybox")
            self._import_skybox(root, context)
        if self.collision:
            self.progress(0.95, "Collision")
            self._import_collision(root)
        if self.nav:
            self.progress(0.98, "Nav mesh")
            self._import_nav(root)
        if getattr(self, "field_sampler", None) is not None:
            # last: no import step may take the points for geometry
            baked.probe_field(f"{self.map} Probes", probes.volumes(self.entities), self.field_sampler, self.scale, root)
        self._animate()
        if not self.as_skybox:
            self._setup_compositor(root, context)
        self.progress(1.0, "Done")
        self.stats.seconds = time.perf_counter() - t0
        root["cs_map_stats"] = str(self.stats)
        return root
