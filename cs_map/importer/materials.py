# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Blender node materials for CS2 shaders.

Every CS2 shader is mapped onto a Principled BSDF. Texture decoding that
the game does in its shaders (hemi-octahedral normals with roughness in
blue, mod2x detail, tint masks, layer blending) is done with small node
groups that are created once per file (prefix ``cs_map``).

Conventions (verified, see CONTEXT.md):

* the importer flips V, so a game UV transform ``uv * s + o`` becomes
  ``uv * s + (o.x, 1 - s.y - o.y)`` in Blender;
* hemi-octahedral normals decode to Blender's tangent space without any
  axis flip.
"""

import math
import os

import bpy

from .. import utils
from ..library import textures
from ..source2 import material as vmat
from ..source2.vtex import VTex
from . import baked, blend, colorcorrect, daytime, glint, wetness, wind

GROUP_NORMAL = "cs_map Normal"
GROUP_TINT = "cs_map Tint"
TINT_VERSION = 2
GROUP_COLORIZE = "cs_map Model Tint"
COLORIZE_VERSION = 1
LUMA = (0.2126, 0.7152, 0.0722)
GROUP_TIME = "cs_map Time"

# unlit overlays that modulate what lies below (F_BLEND_MODE): 3 mod2x,
# 5 multiply, 6 lighten
CUTOUT_FAR = 2000.0      # game units from where on an alpha tested texture is minified for good
MODULATE_SHADERS = {"csgo_static_overlay", "csgo_unlitgeneric"}
MODULATE_MODES = (3, 5, 6)

GENERIC = {"csgo_complex", "csgo_vertexlitgeneric", "csgo_simple", "csgo_static_overlay",
           "csgo_foliage", "csgo_unlitgeneric", "csgo_weapon",
           "csgo_character", "csgo_projected_decals"}
PAINTED = {"csgo_complex", "csgo_simple", "csgo_static_overlay", "csgo_unlitgeneric"}
PARALLAX = "csgo_simple_3layer_parallax"
UV_DENSITY = "cs_map UV Density"    # Value node: Blender units per UV unit, set by the importer
DEFAULT_UV_DENSITY = 64.0           # Source units per UV, until the importer measured the meshes


# ------------------------------------------------------------ node groups

def _socket(tree, name, in_out, kind, default=None):
    s = tree.interface.new_socket(name, in_out=in_out, socket_type=kind)
    if default is not None and hasattr(s, "default_value"):
        s.default_value = default
    return s


def _math(nodes, links, op, a, b=None, clamp=False, value_b=None):
    n = nodes.new("ShaderNodeMath")
    n.operation = op
    n.use_clamp = clamp
    if isinstance(a, (int, float)):
        n.inputs[0].default_value = a
    else:
        links.new(a, n.inputs[0])
    if b is not None:
        if isinstance(b, (int, float)):
            n.inputs[1].default_value = b
        else:
            links.new(b, n.inputs[1])
    return n.outputs[0]


def _madd(nodes, links, a, b, c, clamp=False):
    """a x b + c (b, c constants)."""
    n = nodes.new("ShaderNodeMath")
    n.operation = "MULTIPLY_ADD"
    n.use_clamp = clamp
    links.new(a, n.inputs[0])
    n.inputs[1].default_value = b
    n.inputs[2].default_value = c
    return n.outputs[0]


def normal_group():
    """Color (hemi-octahedral RG, roughness B) -> tangent normal color + roughness."""
    g = bpy.data.node_groups.get(GROUP_NORMAL)
    if g is not None:
        return g
    g = bpy.data.node_groups.new(GROUP_NORMAL, "ShaderNodeTree")
    _socket(g, "Color", "INPUT", "NodeSocketColor", (0.5, 0.5, 1.0, 1.0))
    _socket(g, "Normal Color", "OUTPUT", "NodeSocketColor")
    _socket(g, "Roughness", "OUTPUT", "NodeSocketFloat")
    n, l = g.nodes, g.links
    gin = n.new("NodeGroupInput")
    gout = n.new("NodeGroupOutput")
    sep = n.new("ShaderNodeSeparateColor")
    l.new(gin.outputs["Color"], sep.inputs[0])
    fx = _math(n, l, "MULTIPLY_ADD", sep.outputs[0], 2.0)
    fx.node.inputs[2].default_value = -1.0
    fy = _math(n, l, "MULTIPLY_ADD", sep.outputs[1], 2.0)
    fy.node.inputs[2].default_value = -1.0
    tx = _math(n, l, "MULTIPLY", _math(n, l, "ADD", fx, fy), 0.5)
    ty = _math(n, l, "MULTIPLY", _math(n, l, "SUBTRACT", fx, fy), 0.5)
    tz = _math(n, l, "SUBTRACT", _math(n, l, "SUBTRACT", 1.0, _math(n, l, "ABSOLUTE", tx)),
               _math(n, l, "ABSOLUTE", ty))
    comb = n.new("ShaderNodeCombineXYZ")
    l.new(tx, comb.inputs[0])
    l.new(ty, comb.inputs[1])
    l.new(tz, comb.inputs[2])
    norm = n.new("ShaderNodeVectorMath")
    norm.operation = "NORMALIZE"
    l.new(comb.outputs[0], norm.inputs[0])
    to_col = n.new("ShaderNodeVectorMath")
    to_col.operation = "MULTIPLY_ADD"
    l.new(norm.outputs[0], to_col.inputs[0])
    to_col.inputs[1].default_value = (0.5, 0.5, 0.5)
    to_col.inputs[2].default_value = (0.5, 0.5, 0.5)
    l.new(to_col.outputs[0], gout.inputs["Normal Color"])
    l.new(sep.outputs[2], gout.inputs["Roughness"])
    return g


GROUP_PAINT = "cs_map Vertex Paint"


def paint_group():
    """Vertex paint with all zero paint (unpainted) as white."""
    ng = bpy.data.node_groups.get(GROUP_PAINT)
    if ng is not None:
        return ng
    ng = bpy.data.node_groups.new(GROUP_PAINT, "ShaderNodeTree")
    for io, name, kind in (("INPUT", "Color", "Color"), ("INPUT", "Alpha", "Float"),
                           ("OUTPUT", "Color", "Color"), ("OUTPUT", "Alpha", "Float")):
        ng.interface.new_socket(name, in_out=io, socket_type=f"NodeSocket{kind}")
    n, ln = ng.nodes, ng.links
    gin, gout = n.new("NodeGroupInput"), n.new("NodeGroupOutput")
    gin.location, gout.location = (-600, 0), (400, 0)
    total = n.new("ShaderNodeVectorMath")
    total.operation = "DOT_PRODUCT"
    total.inputs[1].default_value = (1.0, 1.0, 1.0)
    total.location = (-400, 150)
    ln.new(gin.outputs["Color"], total.inputs[0])
    on = _math(n, ln, "GREATER_THAN", _math(n, ln, "ADD", total.outputs["Value"], gin.outputs["Alpha"]), 1e-5)
    for name, kind, at in (("Color", "RGBA", 100), ("Alpha", "FLOAT", -150)):
        mix = n.new("ShaderNodeMix")
        mix.data_type = kind
        mix.location = (100, at)
        ln.new(on, mix.inputs["Factor"])
        a, b = mix.inputs[6 if kind == "RGBA" else 2], mix.inputs[7 if kind == "RGBA" else 3]
        a.default_value = (1.0, 1.0, 1.0, 1.0) if kind == "RGBA" else 1.0
        ln.new(gin.outputs[name], b)
        ln.new(mix.outputs[2 if kind == "RGBA" else 0], gout.inputs[name])
    return ng


def tint_group():
    """Object / per face tint (sRGB, made linear), applied through the tint
    mask and amount (VRF GetTintColorLinear)."""
    g = bpy.data.node_groups.get(GROUP_TINT)
    if g is not None and g.get("cs_map_version") == TINT_VERSION:
        return g
    if g is not None:
        g.name = GROUP_TINT + " old"        # maps imported before keep theirs
    g = bpy.data.node_groups.new(GROUP_TINT, "ShaderNodeTree")
    g["cs_map_version"] = TINT_VERSION
    _socket(g, "Color", "INPUT", "NodeSocketColor", (1, 1, 1, 1))
    _socket(g, "Mask", "INPUT", "NodeSocketFloat", 1.0)
    _socket(g, "Amount", "INPUT", "NodeSocketFloat", 1.0)
    _socket(g, "Color", "OUTPUT", "NodeSocketColor")
    n, l = g.nodes, g.links
    gin = n.new("NodeGroupInput")
    gout = n.new("NodeGroupOutput")
    info = n.new("ShaderNodeObjectInfo")
    attr = n.new("ShaderNodeAttribute")
    attr.attribute_name = "Tint"    # per face, white unless set (every imported mesh has it), read linear
    srgb = n.new("ShaderNodeGamma")     # object color holds the sRGB tint
    srgb.inputs["Gamma"].default_value = 2.2
    l.new(info.outputs["Color"], srgb.inputs["Color"])
    both = n.new("ShaderNodeMix")
    both.data_type = "RGBA"
    both.blend_type = "MULTIPLY"
    both.inputs["Factor"].default_value = 1.0
    l.new(srgb.outputs["Color"], both.inputs["A"])
    l.new(attr.outputs["Color"], both.inputs["B"])
    fac = _math(n, l, "MULTIPLY", gin.outputs["Mask"], gin.outputs["Amount"], clamp=True)
    tint = n.new("ShaderNodeMix")
    tint.data_type = "RGBA"
    l.new(fac, tint.inputs["Factor"])
    tint.inputs["A"].default_value = (1, 1, 1, 1)
    l.new(both.outputs["Result"], tint.inputs["B"])
    out = n.new("ShaderNodeMix")
    out.data_type = "RGBA"
    out.blend_type = "MULTIPLY"
    out.inputs["Factor"].default_value = 1.0
    l.new(gin.outputs["Color"], out.inputs["A"])
    l.new(tint.outputs["Result"], out.inputs["B"])
    l.new(out.outputs["Result"], gout.inputs["Color"])
    return g


def colorize_group():
    """Model tint of csgo_environment(_blend) as the game applies it per
    layer (VRF SampleHeightLayer / ColorizeTint): the object and per face
    tint (sRGB, made linear) recolors the albedo keeping its luminance,
    amount = Amount * (1 - min(tint)) * Mask (TintMask = height G)."""
    g = bpy.data.node_groups.get(GROUP_COLORIZE)
    if g is not None and g.get("cs_map_version") == COLORIZE_VERSION:
        return g
    if g is not None:
        bpy.data.node_groups.remove(g)
    g = bpy.data.node_groups.new(GROUP_COLORIZE, "ShaderNodeTree")
    g["cs_map_version"] = COLORIZE_VERSION
    _socket(g, "Color", "INPUT", "NodeSocketColor", (1, 1, 1, 1))
    _socket(g, "Mask", "INPUT", "NodeSocketFloat", 1.0)
    _socket(g, "Amount", "INPUT", "NodeSocketFloat", 1.0)
    _socket(g, "Color", "OUTPUT", "NodeSocketColor")
    n, l = g.nodes, g.links
    gin = n.new("NodeGroupInput")
    gout = n.new("NodeGroupOutput")

    def vec(op, a, b=None, scale=None):
        v = n.new("ShaderNodeVectorMath")
        v.operation = op
        for k, x in enumerate((a, b)):
            if x is None:
                continue
            if isinstance(x, tuple):
                v.inputs[k].default_value = x
            else:
                l.new(x, v.inputs[k])
        if scale is not None:
            if isinstance(scale, float):
                v.inputs["Scale"].default_value = scale
            else:
                l.new(scale, v.inputs["Scale"])
        return v.outputs["Value"] if op in ("DOT_PRODUCT", "LENGTH") else v.outputs["Vector"]

    info = n.new("ShaderNodeObjectInfo")
    srgb = n.new("ShaderNodeGamma")     # object color holds the sRGB tint
    srgb.inputs["Gamma"].default_value = 2.2
    l.new(info.outputs["Color"], srgb.inputs["Color"])
    attr = n.new("ShaderNodeAttribute")
    attr.attribute_name = "Tint"        # per face, stored sRGB, read linear
    tint = vec("MULTIPLY", srgb.outputs["Color"], attr.outputs["Color"])
    sep = n.new("ShaderNodeSeparateXYZ")
    l.new(tint, sep.inputs[0])
    lowest = _math(n, l, "MINIMUM", _math(n, l, "MINIMUM", sep.outputs[0], sep.outputs[1]), sep.outputs[2])
    highest = _math(n, l, "MAXIMUM", _math(n, l, "MAXIMUM", sep.outputs[0], sep.outputs[1]), sep.outputs[2])
    amount = _math(n, l, "MULTIPLY", _math(n, l, "MULTIPLY", gin.outputs["Amount"],
                                         _math(n, l, "SUBTRACT", 1.0, lowest)), gin.outputs["Mask"], clamp=True)
    norm = vec("NORMALIZE", vec("MAXIMUM", tint, (0.001, 0.001, 0.001)))
    luma = vec("DOT_PRODUCT", gin.outputs["Color"], LUMA)
    luma_t = vec("DOT_PRODUCT", norm, LUMA)
    tinted = _math(n, l, "MINIMUM", _math(n, l, "DIVIDE", luma, luma_t),
                   _math(n, l, "MULTIPLY", _math(n, l, "MULTIPLY", luma, 3.0), highest))
    target = vec("SCALE", norm, scale=tinted)
    mix = n.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.clamp_result = True
    l.new(amount, mix.inputs["Factor"])
    l.new(gin.outputs["Color"], mix.inputs["A"])
    l.new(target, mix.inputs["B"])
    l.new(mix.outputs["Result"], gout.inputs["Color"])
    return g


def time_group():
    """Scene time in seconds (frame / fps), for panning effect masks."""
    g = bpy.data.node_groups.get(GROUP_TIME)
    if g is not None:
        return g
    g = bpy.data.node_groups.new(GROUP_TIME, "ShaderNodeTree")
    _socket(g, "Seconds", "OUTPUT", "NodeSocketFloat")
    val = g.nodes.new("ShaderNodeValue")
    out = g.nodes.new("NodeGroupOutput")
    out.location = (200, 0)
    g.links.new(val.outputs[0], out.inputs[0])
    drv = val.outputs[0].driver_add("default_value").driver
    drv.type = "SCRIPTED"
    scene = bpy.context.scene
    if scene is not None:
        var = drv.variables.new()
        var.name = "fps"
        var.type = "SINGLE_PROP"
        var.targets[0].id_type = "SCENE"
        var.targets[0].id = scene
        var.targets[0].data_path = "render.fps"
        drv.expression = "frame / max(fps, 1)"
    else:
        drv.expression = "frame / 24"
    return g


# --------------------------------------------------------------- builder


BIPLANAR = "biplanar"    # uv set of layers projected along the world axes
BIPLANAR_UNITS = 64.0    # Source units per texture repeat of a projection
BIPLANAR_BLEND = 0.3     # box projection blend between the planes
WATER_COLUMN = 0.01      # column depth per Source unit of view ray below the surface
WATER_MIN_COS = 0.05     # grazing views: cap of the ray length per unit of depth
CAUSTIC_TILE = 30.0      # Source units per caustic wave uv at g_flCausticUVScaleMultiple 1


def water_params(m):
    """Parameters of csgo_water_fancy's fog and decay (VRF defaults):
    linear fog color, fog strength, decay color (as stored, the game does
    not decode it), decay strength, fog shadow strength, underwater
    darkening and maximum column depth."""
    fog = m.vectors.get("g_vWaterFogColor")
    fog = tuple(wetness.srgb_to_linear(c) for c in fog[:3]) if fog is not None else (0.02, 0.05, 0.05)
    decay = tuple(m.v("g_vWaterDecayColor", (1.0, 1.0, 1.0, 1.0))[:3])
    return {
        "fog": fog,
        "strength": max(m.f("g_flWaterFogStrength", 0.5), 0.0),
        "decay": decay,
        "decay_strength": max(m.f("g_flWaterDecayStrength", 8.0), 0.0),
        "shadow": min(max(m.f("g_flWaterFogShadowStrength", 0.5), 0.0), 1.0),
        "darkening": m.f("g_flUnderwaterDarkening", 0.6),
        "max_depth": max(m.f("g_flWaterMaxDepth", 100.0), 0.0),
    }


def water_fog(m, depth, cos=1.0):
    """(fog alpha, decay rgb, fog rgb) of csgo_water_fancy for a view ray
    reaching a bed ``depth`` Source units below the surface at ``cos`` of
    the angle to the surface normal. As the game: column = ray length x
    0.01, capped at g_flWaterMaxDepth; alpha = 1 - exp(-column x strength);
    decay = exp((decay color - 1) x decay strength x column) per channel;
    fog = fog color x mix(decay, 1, sat(fog strength x 0.04))."""
    p = water_params(m)
    col = min(depth / max(abs(cos), WATER_MIN_COS) * WATER_COLUMN, p["max_depth"])
    alpha = 1.0 - math.exp(-col * p["strength"])
    decay = tuple(math.exp((c - 1.0) * p["decay_strength"] * col) for c in p["decay"])
    k = min(max(p["strength"] * 0.04, 0.0), 1.0)
    fog = tuple(f * (d + (1.0 - d) * k) for f, d in zip(p["fog"], decay))
    return alpha, decay, fog


class Builder:
    """Builds the node tree of one material."""

    def __init__(self, game, map_name, mat, m, max_size, images, scale=None, sun=None):
        self.game = game
        self.sun = sun              # (direction towards it, color x irradiance) or None
        self.scale = utils.unit_scale() if scale is None else scale  # BU per Source unit
        self.map = map_name
        self.mat = mat              # bpy Material
        self.m = m                  # source2.material.Material
        self.max_size = max_size
        self.compressed = False
        self.images = images        # shared cache: (path, size) -> Image or None
        mat.use_nodes = True
        self.tree = mat.node_tree
        self.nodes = self.tree.nodes
        self.links = self.tree.links
        self.nodes.clear()
        self.out = self.nodes.new("ShaderNodeOutputMaterial")
        self.out.location = (900, 0)
        self.bsdf = self.nodes.new("ShaderNodeBsdfPrincipled")
        self.bsdf.location = (500, 0)
        self.link(self.bsdf.outputs[0], self.out.inputs["Surface"])
        self.col = 0
        self.uvs = {}
        self.projected = set()      # pointers of biplanar vector sockets
        self.missing = []

    # -- helpers ------------------------------------------------------------

    def link(self, a, b):
        self.links.new(a, b)

    def node(self, kind, x=None):
        n = self.nodes.new(kind)
        n.location = (x if x is not None else -200, -self.col * 60)
        self.col += 1
        return n

    def image(self, path, non_color):
        key = (path.lower(), self.max_size, non_color)
        if key in self.images:
            return self.images[key]
        img = None
        try:
            dds = textures.dds_file(self.game, path, self.map, self.max_size)
            if self.compressed:
                dds = textures.compressed_file(dds, non_color)
            img = bpy.data.images.load(dds, check_existing=True)
            img.colorspace_settings.name = "Non-Color" if non_color else "sRGB"
            img.alpha_mode = "CHANNEL_PACKED"
            img["cs_map_vtex"] = path
            img.name = os.path.splitext(os.path.basename(path))[0][:60]
        except Exception as exc:  # missing or unsupported texture: keep going
            self.missing.append((path, str(exc)))
            img = None
        self.images[key] = img
        return img

    def uv(self, suffix="", uv_set=0, prefix="", scale_by=(1.0, 1.0)):
        """UV vector with the material's texture transform (per layer
        suffix; ``prefix`` "Detail" for g_vDetailTexCoordScale etc., "2"
        for g_vTex2CoordScale), the scale times ``scale_by``."""
        name = "Tex2Coord" if prefix == "2" else f"{prefix}TexCoord"
        scale = self.m.v(f"g_v{name}Scale{suffix}", (1, 1, 0, 0))
        scale = (scale[0] * scale_by[0], scale[1] * scale_by[1])
        offset = self.m.v(f"g_v{name}Offset{suffix}", (0, 0, 0, 0))
        rot = self.m.f(f"g_fl{name}Rotation{suffix}", 0.0)
        cell = self.atlas_cell() if not suffix and not prefix and uv_set != BIPLANAR else None
        key = (tuple(scale[:2]), tuple(offset[:2]), rot, uv_set, cell)
        if key in self.uvs:
            return self.uvs[key]
        if uv_set == BIPLANAR:
            sock = self.biplanar(scale)
            self.uvs[key] = sock
            return sock
        uvn = self.node("ShaderNodeUVMap", -900)
        uvn.uv_map = "UVMap" if uv_set == 0 else f"UV{uv_set}"
        sock = uvn.outputs[0]
        sx, sy = scale[0] or 1.0, scale[1] or 1.0
        if (sx, sy) != (1.0, 1.0) or offset[0] or offset[1] or rot:
            mp = self.node("ShaderNodeMapping", -700)
            mp.inputs["Scale"].default_value = (sx, sy, 1.0)
            mp.inputs["Location"].default_value = (offset[0], 1.0 - sy - offset[1], 0.0)
            if rot:
                mp.inputs["Rotation"].default_value = (0.0, 0.0, -math.radians(rot))
            self.link(sock, mp.inputs["Vector"])
            sock = mp.outputs[0]
        if cell is not None:
            # one cell of the animation atlas (V flipped: Blender v = 1 - v)
            (gx, gy), (cx, cy) = cell
            mp = self.node("ShaderNodeMapping", -600)
            mp.label = "Animation Cell"
            mp.inputs["Scale"].default_value = (1.0 / gx, 1.0 / gy, 1.0)
            mp.inputs["Location"].default_value = (cx / gx, 1.0 - (cy + 1) / gy, 0.0)
            self.link(sock, mp.inputs["Vector"])
            sock = mp.outputs[0]
        self.uvs[key] = sock
        return sock

    def atlas_cell(self):
        """((columns, rows), (column, row)) of the frame shown from a
        F_TEXTURE_ANIMATION atlas (VRF ApplyTextureAnimation at time 0),
        or None."""
        m = self.m
        mode = m.i("F_TEXTURE_ANIMATION")
        grid = m.v("g_vAnimationGrid", (1, 1, 0, 0))
        gx, gy = max(int(grid[0]), 1), max(int(grid[1]), 1)
        if not mode or (gx, gy) == (1, 1):
            return None
        cells = max(m.i("g_nNumAnimationCells", 1), 1)
        if (1 if mode == 2 else m.i("F_TEXTURE_ANIMATION_MODE")) == 0:
            per = m.f("g_flAnimationTimePerFrame", 0.1) or 0.1
            frame = int(m.f("g_flAnimationTimeOffset", 0.0) / per) % cells
        else:
            frame = int(m.f("g_flAnimationFrame", 0.0)) % cells
        return (gx, gy), (frame % gx, frame // gx)

    def biplanar(self, scale):
        """World position as texture coordinates of a layer projected along
        the world axes (VRF SampleMaterialTexture, uv set 0): one texture
        repeat per 64 units, times g_vTexCoordScale. The texture nodes fed
        by it use box projection (the game blends the two main planes)."""
        s = (abs(scale[0]) + abs(scale[1])) / 2.0 or 1.0
        geo = self.node("ShaderNodeNewGeometry", -900)
        vm = self.node("ShaderNodeVectorMath", -700)
        vm.operation = "SCALE"
        self.link(geo.outputs["Position"], vm.inputs[0])
        vm.inputs["Scale"].default_value = s / (BIPLANAR_UNITS * self.scale)
        self.projected.add(vm.outputs[0].as_pointer())
        return vm.outputs[0]

    def layer_uv_set(self, suffix):
        """UV set of a csgo_environment(_blend) layer: g_nUVSet{n} 0 =
        projected (BIPLANAR), 1 = first UV, 2 = second UV."""
        if self.m.shader not in ("csgo_environment", "csgo_environment_blend") or not suffix:
            return 0
        n = self.m.i(f"g_nUVSet{suffix}", 1)
        return BIPLANAR if n == 0 else (1 if n == 2 else 0)

    def tex(self, param, vector=None, non_color=False):
        """Image texture node for a material parameter, or None."""
        path = self.m.texture(param)
        if not path:
            return None
        img = self.image(path, non_color)
        if img is None:
            return None
        n = self.node("ShaderNodeTexImage", -450)
        n.image = img
        n.label = param
        if vector is not None:
            self.link(vector, n.inputs["Vector"])
            if vector.as_pointer() in self.projected:
                n.projection = "BOX"
                n.projection_blend = BIPLANAR_BLEND
        return n

    def codec(self, param):
        path = self.m.texture(param)
        if not path:
            return set()
        try:
            return vmat.texture_codec(self.game.resource(path, self.map))
        except Exception:
            return set()

    def detail_normal(self, suffix, layer_uv_set, normal):
        """F_DETAIL_NORMAL of csgo_environment(_blend): g_tNormalDetail{n}
        folded into the layer normal as the game does it (VRF
        ApplyDetailNormal): normalize(layer + detail - Up), the detail
        steered by g_fDetailTextureNormalContrast{n} (Normal Map strength:
        normalize(mix(Up, n, contrast))). Its UV set g_nDetailUVSet{n}, -1
        = the layer's, then also scaled by the layer's g_vTexCoordScale{n}
        (csgo_environment_blend); own scale and rotation. Projected
        (biplanar) details are left out like projected layer normals."""
        m = self.m
        if not suffix or m.shader not in ("csgo_environment", "csgo_environment_blend") \
                or not m.i("F_DETAIL_NORMAL") or not m.texture(f"g_tNormalDetail{suffix}"):
            return normal
        n = m.i(f"g_nDetailUVSet{suffix}", -1)
        inherit = n == -1
        uv_set = layer_uv_set if inherit else (BIPLANAR if n == 0 else (1 if n == 2 else 0))
        if uv_set == BIPLANAR:
            return normal
        scale_by = (1.0, 1.0)
        if inherit and m.shader == "csgo_environment_blend":
            scale_by = tuple(m.v(f"g_vTexCoordScale{suffix}", (1, 1, 0, 0))[:2])
        vec = self.uv(suffix, uv_set, prefix="Detail", scale_by=scale_by)
        detail, _rough = self.normal(f"g_tNormalDetail{suffix}", vec, "UVMap" if uv_set == 0 else f"UV{uv_set}",
                                     m.f(f"g_fDetailTextureNormalContrast{suffix}", 1.0))
        if detail is None:
            return normal
        geo = self.node("ShaderNodeNewGeometry", 0).outputs["Normal"]
        delta = self.node("ShaderNodeVectorMath", 0)
        delta.operation = "SUBTRACT"
        self.link(detail, delta.inputs[0])
        self.link(geo, delta.inputs[1])
        fold = self.node("ShaderNodeVectorMath", 30)
        fold.operation = "ADD"
        self.link(normal if normal is not None else geo, fold.inputs[0])
        self.link(delta.outputs[0], fold.inputs[1])
        out = self.node("ShaderNodeVectorMath", 60)
        out.operation = "NORMALIZE"
        out.label = f"Detail Normal {suffix}"
        self.link(fold.outputs[0], out.inputs[0])
        return out.outputs[0]

    def normal(self, param, vector, uv_map="UVMap", strength=1.0):
        """(normal vector socket, roughness socket) from a normal texture;
        ``strength`` steers it away from flat (the game's normal contrast:
        normalize(mix(Up, n, contrast)))."""
        t = self.tex(param, vector, non_color=True)
        if t is None:
            return None, None
        if vmat.HEMI_OCT in self.codec(param):
            grp = self.node("ShaderNodeGroup", -250)
            grp.node_tree = normal_group()
            self.link(t.outputs["Color"], grp.inputs["Color"])
            col, rough = grp.outputs["Normal Color"], grp.outputs["Roughness"]
        else:
            col, rough = t.outputs["Color"], None
        nm = self.node("ShaderNodeNormalMap", -50)
        nm.space = "TANGENT"
        nm.uv_map = uv_map
        nm.inputs["Strength"].default_value = strength
        self.link(col, nm.inputs["Color"])
        return nm.outputs["Normal"], rough

    def mix(self, a, b, fac, kind="RGBA"):
        n = self.node("ShaderNodeMix", 150)
        n.data_type = kind
        for sock, val in ((n.inputs["Factor"], fac), (n.inputs[6 if kind == "RGBA" else 2], a),
                          (n.inputs[7 if kind == "RGBA" else 3], b)):
            if isinstance(val, (int, float)):
                sock.default_value = val
            elif isinstance(val, tuple):
                sock.default_value = val
            else:
                self.link(val, sock)
        return n.outputs[2 if kind == "RGBA" else 0]

    def mix_vec(self, a, b, fac):
        n = self.node("ShaderNodeMix", 150)
        n.data_type = "VECTOR"
        self.link(fac, n.inputs["Factor"])
        self.link(a, n.inputs[4])
        self.link(b, n.inputs[5])
        return n.outputs[1]

    def scale_color(self, color, factor):
        """Color socket times a float socket."""
        sc = self.node("ShaderNodeVectorMath", 50)
        sc.operation = "SCALE"
        self.link(color, sc.inputs[0])
        self.link(factor, sc.inputs["Scale"])
        return sc.outputs[0]

    def multiply_color(self, a, rgb):
        if tuple(rgb[:3]) == (1.0, 1.0, 1.0):
            return a
        n = self.node("ShaderNodeMix", 50)
        n.data_type = "RGBA"
        n.blend_type = "MULTIPLY"
        n.inputs["Factor"].default_value = 1.0
        self.link(a, n.inputs[6])
        n.inputs[7].default_value = (*rgb[:3], 1.0)
        return n.outputs[2]

    def model_tint(self, color, height, enabled=True, suffix="1"):
        """csgo_environment(_blend) layer tint, masked by the tint mask."""
        if not enabled:
            return color
        grp = self.node("ShaderNodeGroup", 300)
        grp.node_tree = colorize_group()
        self.link(color, grp.inputs["Color"])
        grp.inputs["Amount"].default_value = self.m.f("g_flModelTintAmount", 1.0)
        if height is not None:
            self.link(self.tint_mask(height, suffix), grp.inputs["Mask"])
        return grp.outputs["Color"]

    def tint_mask(self, height, suffix):
        """Layer tint mask: height G through g_fTintMaskContrast/Brightness
        (1.0 without a height texture)."""
        if height is None:
            return 1.0
        sep = self.node("ShaderNodeSeparateColor", -250)
        self.link(height.outputs["Color"], sep.inputs[0])
        g = sep.outputs[1]
        c = self.m.f(f"g_fTintMaskContrast{suffix}", 1.0)
        b = self.m.f(f"g_fTintMaskBrightness{suffix}", 1.0)
        if c == 1.0 and b == 1.0:
            return g
        return self.contrast_brightness(g, c, b)

    def contrast_brightness(self, value, c, b):
        """texturing ContrastBrightness: sat(((v - 0.5) * c + 0.5) * b)."""
        x = _math(self.nodes, self.links, "ADD", _math(self.nodes, self.links, "MULTIPLY", value, c), 0.5 - 0.5 * c)
        return _math(self.nodes, self.links, "MULTIPLY", x, b, clamp=True)

    def rough_adjust(self, rough, suffix):
        """Layer roughness through g_fTextureRoughnessContrast/Brightness
        (csgo_environment layers)."""
        if rough is None:
            return None
        c = self.m.f(f"g_fTextureRoughnessContrast{suffix}", 1.0)
        b = self.m.f(f"g_fTextureRoughnessBrightness{suffix}", 1.0)
        if c == 1.0 and b == 1.0:
            return rough
        return self.contrast_brightness(rough, c, b)

    def reflectivity(self, param):
        """Average color of a texture (vtex reflectivity), white if unknown."""
        path = self.m.texture(param)
        if not path:
            return (1.0, 1.0, 1.0)
        try:
            return tuple(VTex.from_resource(self.game.resource(path, self.map)).reflectivity[:3])
        except Exception:
            return (1.0, 1.0, 1.0)

    def color_adjust(self, color, height, suffix, neutral=False):
        """Texture color adjust of a csgo_environment(_blend) layer
        (contrast, saturation, brightness, tint), see colorcorrect.py."""
        if color is None:
            return color
        adjust, tinted = colorcorrect.layer_matrices(self.m, suffix, self.reflectivity(f"g_tColor{suffix}"), neutral)
        corrected = color
        if self.m.i(f"g_nColorCorrectionMode{suffix}", 0) == 1 and not colorcorrect.is_identity(adjust):
            corrected = self.color_matrix(color, adjust)
        if colorcorrect.is_identity(tinted):
            return corrected
        return self.mix(corrected, self.color_matrix(color, tinted), self.tint_mask(height, suffix))

    def color_matrix(self, color, mat, clamp=True):
        """Affine color matrix (column vector form) on a color socket."""
        comb = self.node("ShaderNodeCombineColor", 200)
        for k in range(3):
            dot = self.node("ShaderNodeVectorMath", 100)
            dot.operation = "DOT_PRODUCT"
            self.link(color, dot.inputs[0])
            dot.inputs[1].default_value = tuple(float(v) for v in mat[k, :3])
            self.link(_math(self.nodes, self.links, "ADD", dot.outputs["Value"], float(mat[k, 3]), clamp=clamp),
                      comb.inputs[k])
        return comb.outputs[0]

    def tint_mask_param(self, param, vector):
        """Tint mask of a material parameter: the texture (its color), the
        constant of an engine default texture (default_black_mask: no tint)
        or None (unmasked)."""
        tmask = self.tex(param, vector, non_color=True)
        if tmask is not None:
            return tmask.outputs["Color"]
        return self.m.default_value(param)

    def tinted(self, color, mask=None):
        """Object / per face tint through ``mask`` (socket, constant or None
        = fully tinted) and g_flModelTintAmount."""
        if isinstance(mask, (int, float)) and mask <= 0.0:
            return color
        grp = self.node("ShaderNodeGroup", 300)
        grp.node_tree = tint_group()
        self.link(color, grp.inputs["Color"])
        grp.inputs["Amount"].default_value = self.m.f("g_flModelTintAmount", 1.0)
        if isinstance(mask, (int, float)):
            grp.inputs["Mask"].default_value = mask
        elif mask is not None:
            self.link(mask, grp.inputs["Mask"])
        return grp.outputs["Color"]

    def green(self, tex):
        """Green channel of a texture node (raw layer tint mask)."""
        sep = self.node("ShaderNodeSeparateColor", -250)
        self.link(tex.outputs["Color"], sep.inputs[0])
        return sep.outputs[1]

    def red(self, tex):
        """Red channel of a texture node (layer heights live in R)."""
        sep = self.node("ShaderNodeSeparateColor", -250)
        self.link(tex.outputs["Color"], sep.inputs[0])
        return sep.outputs[0]

    def vertex_color(self, name):
        n = self.node("ShaderNodeVertexColor", -450)
        n.layer_name = name
        return n

    def painted(self):
        """Vertex paint of shaders without layers (F_VERTEX_COLOR,
        F_PAINT_VERTEX_COLORS; VRF GetUndecodedVertexPaint): color and
        alpha as stored, all zero means unpainted. None without."""
        if self.m.shader not in PAINTED or not (self.m.i("F_VERTEX_COLOR") or self.m.i("F_PAINT_VERTEX_COLORS")):
            return None
        vc = self.vertex_color("Color")
        grp = self.node("ShaderNodeGroup", -250)
        grp.node_tree = paint_group()
        self.link(vc.outputs["Color"], grp.inputs["Color"])
        self.link(vc.outputs["Alpha"], grp.inputs["Alpha"])
        return grp

    def mix_multiply(self, a, b):
        n = self.node("ShaderNodeMix", 350)
        n.data_type = "RGBA"
        n.blend_type = "MULTIPLY"
        n.inputs["Factor"].default_value = 1.0
        self.link(a, n.inputs["A"])
        self.link(b, n.inputs["B"])
        return n.outputs["Result"]

    def texture_adjust(self, color, clamp=True):
        """Contrast, saturation, brightness and tint of the color texture."""
        if self.m.shader not in ("csgo_static_overlay", "csgo_foliage"):
            return color
        if colorcorrect.is_identity(colorcorrect.texture_adjust(self.m, (0.5, 0.5, 0.5))):
            return color
        return self.color_matrix(color, colorcorrect.texture_adjust(self.m, self.reflectivity("g_tColor")), clamp)

    def vertex_paint(self):
        """Vertex paint of csgo_environment(_blend) as the game passes it
        on (VRF surface_height_layers_vs): g_vColorTint (sRGB, decoded) x
        mix(1, paint, paint alpha). The paint itself is not decoded."""
        vc = self.vertex_color("Color")
        paint = self.mix((1.0, 1.0, 1.0, 1.0), vc.outputs["Color"], vc.outputs["Alpha"])
        tint = self.m.v("g_vColorTint", (1, 1, 1, 1))
        return self.multiply_color(paint, tuple(wetness.srgb_to_linear(c) for c in tint[:3]))

    def apply_vertex_paint(self, color, mask):
        """color x mix(1, vertex paint, mask) (VRF ApplyVertexColor)."""
        if isinstance(mask, (int, float)) and mask <= 0.0:
            return color
        n = self.node("ShaderNodeMix", 400)
        n.data_type = "RGBA"
        n.blend_type = "MULTIPLY"
        if isinstance(mask, (int, float)):
            n.inputs["Factor"].default_value = min(float(mask), 1.0)
        else:
            self.link(mask, n.inputs["Factor"])
        self.link(color, n.inputs["A"])
        self.link(self.vertex_paint(), n.inputs["B"])
        return n.outputs["Result"]

    def _weighted(self, terms):
        """Sum of coefficient x value terms (values: sockets or numbers)."""
        const, sock = 0.0, None
        for coef, val in terms:
            if coef == 0.0:
                continue
            if isinstance(val, (int, float)):
                const += coef * val
                continue
            t = val if coef == 1.0 else _math(self.nodes, self.links, "MULTIPLY", val, coef)
            sock = t if sock is None else _math(self.nodes, self.links, "ADD", sock, t)
        if sock is None:
            return const
        return sock if const == 0.0 else _math(self.nodes, self.links, "ADD", sock, const)

    def _op(self, op, a, b, clamp=False):
        """Math on sockets or numbers, folded when both are numbers."""
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            v = {"MULTIPLY": a * b, "SUBTRACT": a - b, "MINIMUM": min(a, b), "MAXIMUM": max(a, b)}[op]
            return min(max(v, 0.0), 1.0) if clamp else v
        return _math(self.nodes, self.links, op, a, b, clamp=clamp)

    def layer_shares(self, w2, w3):
        """Share of each layer in the blended result: share2 = w2 (1 - w3),
        share1 = sat(1 - share2 - w3), layer 3 its weight. ``w2`` / ``w3``:
        weight sockets of layer 2 / 3, None if absent."""
        w2 = 0.0 if w2 is None else w2
        share2 = w2 if w3 is None else self._op("MULTIPLY", w2, self._op("SUBTRACT", 1.0, w3))
        share1 = self._op("SUBTRACT", 1.0, share2)
        if w3 is not None:
            share1 = self._op("MAXIMUM", self._op("SUBTRACT", share1, w3), 0.0)
        return [share1, share2] + ([w3] if w3 is not None else [])

    def blend_vertex_paint_mask(self, tint_masks, w2, w3):
        """Vertex paint amount of csgo_environment_blend (VRF
        ApplyVertexColor) from the layer tint masks, the layer weights and
        g_nVertexColorMode{n} (0 masked by tint, 1 unmasked, 2 disabled)."""
        modes = [self.m.i(f"g_nVertexColorMode{i}", 0) for i in (1, 2, 3)]
        shares = self.layer_shares(w2, w3)
        masked = self._weighted([(1.0, self._op("MULTIPLY", t, s)) for t, s in zip(tint_masks, shares)])
        unmasked = self._weighted([(float(md != 0), s) for md, s in zip(modes, shares)])
        enabled = self._weighted([(float(md != 2), s) for md, s in zip(modes[:2], shares[:2])])
        both = self._op("MINIMUM", self._weighted([(1.0, masked), (1.0, unmasked)]), 1.0)
        mask = self._op("MULTIPLY", both, enabled)
        if w3 is not None and modes[2] != 2:
            mask = self._weighted([(1.0, mask), (1.0, w3)])
        return mask

    def overlay_amount(self, tint_masks, w2, w3):
        """Strength of the shared color overlay over the layers (VRF
        ApplySharedColorOverlay; new or previous blending)."""
        shares = self.layer_shares(w2, w3)
        terms = []
        if self.m.i("F_USE_NEW_BLENDING"):
            mask_str = self.m.v("g_vColorOverlayTintMaskStrengths", (0, 0, 0, 0))
            layer_str = self.m.v("g_vColorOverlayLayerStrengths", (1, 1, 1, 0))
            for k, (t, sh) in enumerate(zip(tint_masks, shares)):
                ms, ls = float(mask_str[k]), float(layer_str[k])
                if ls == 0.0:
                    continue
                # mix(1, mask, |ms|) with mask = tint (ms > 0) or 1 - tint
                mask = t if ms > 0.0 else self._op("SUBTRACT", 1.0, t)
                gated = self._weighted([(1.0 - abs(ms), 1.0), (abs(ms), mask)])
                terms.append((ls, self._op("MULTIPLY", gated, sh)))
        else:
            mode = self.m.i("g_nColorOverlayMode", 0)
            tmode = self.m.i("g_nColorOverlayTintMask", 0)
            for k, (t, sh) in enumerate(zip(tint_masks, shares), start=1):
                if mode not in (0, k):
                    continue
                mask = t if tmode in (0, k) else 1.0
                terms.append((1.0, self._op("MULTIPLY", mask, sh)))
        return self._weighted(terms)

    def shared_color_overlay(self, color, amount):
        """color x mix(1, overlay factor, amount); the overlay texture holds
        signed values (2 c - 1) that brighten or darken with their own
        contrasts (F_SHARED_COLOR_OVERLAY)."""
        if isinstance(amount, (int, float)) and amount <= 0.0:
            return color
        uv_set = self.m.i("g_nColorOverlayUVSet", 2)
        vec = self.uv("", BIPLANAR if uv_set == 0 else (1 if uv_set == 2 else 0), prefix="Overlay")
        tex = self.tex("g_tSharedColorOverlay", vec)
        if tex is None:
            return color

        def vop(op, a, b=None, scale=None):
            n = self.node("ShaderNodeVectorMath", 250)
            n.operation = op
            for sock, val in zip(n.inputs, (a, b)):
                if val is None:
                    continue
                if isinstance(val, (int, float)):
                    sock.default_value = (val,) * 3
                else:
                    self.link(val, sock)
            if scale is not None:
                n.inputs["Scale"].default_value = scale
            return n.outputs[0]

        bc = self.m.f("g_flOverlayBrightnessContrast", 1.0)
        dc = self.m.f("g_flOverlayDarknessContrast", 1.0)
        o = vop("SUBTRACT", vop("SCALE", tex.outputs["Color"], scale=2.0), 1.0)
        # 1 + (1 - (1 - max(0, o))^bc) bc + ((1 + min(0, o))^dc - 1) dc
        up = vop("MAXIMUM", vop("SUBTRACT", 1.0, vop("MAXIMUM", o, 0.0)), 1e-9)
        down = vop("MAXIMUM", vop("ADD", 1.0, vop("MINIMUM", o, 0.0)), 1e-9)
        bright = vop("SCALE", vop("SUBTRACT", 1.0, vop("POWER", up, bc)), scale=bc)
        dark = vop("SCALE", vop("SUBTRACT", vop("POWER", down, dc), 1.0), scale=dc)
        factor = vop("MAXIMUM", vop("ADD", vop("ADD", bright, dark), 1.0), 0.0)
        n = self.node("ShaderNodeMix", 400)
        n.data_type = "RGBA"
        n.blend_type = "MULTIPLY"
        if isinstance(amount, (int, float)):
            n.inputs["Factor"].default_value = min(float(amount), 1.0)
        else:
            self.link(amount, n.inputs["Factor"])
        self.link(color, n.inputs["A"])
        self.link(factor, n.inputs["B"])
        return n.outputs["Result"]

    # -- layers -------------------------------------------------------------

    def layer(self, suffix, color_param, normal_param, uv_set=None):
        """Dict with color, alpha, normal, roughness sockets (or None)."""
        if uv_set is None:
            uv_set = self.layer_uv_set(suffix)
        vec = self.uv(suffix if suffix else "", uv_set)
        c = self.tex(color_param, vec)
        contrast = self.m.f(f"g_fTextureNormalContrast{suffix}", 1.0) if suffix else 1.0
        if uv_set == BIPLANAR:
            # tangent space normal maps do not fit the projection: the
            # roughness still comes from the normal texture
            _nrm, rough = self.normal(normal_param, vec)
            normal = None
        else:
            normal, rough = self.normal(normal_param, vec, "UVMap" if uv_set == 0 else f"UV{uv_set}", contrast)
        normal = self.detail_normal(suffix, uv_set, normal)
        tint = self.m.v(f"g_vColorTint{suffix}", (1, 1, 1, 1)) if suffix else self.linear_tint("g_vColorTint")
        color = self.multiply_color(c.outputs["Color"], tint) if c is not None else None
        return {"color": color, "alpha": c.outputs["Alpha"] if c is not None else None,
                "normal": normal, "rough": rough, "vec": vec}

    # -- shaders ------------------------------------------------------------

    def build(self):
        shader = self.m.shader
        if self.m.is_tool:
            self.bsdf.inputs["Alpha"].default_value = 0.0
            if self.m.blocks_light:
                path = self.node("ShaderNodeLightPath", -300)
                self.link(path.outputs["Is Shadow Ray"], self.bsdf.inputs["Alpha"])
            self.mat.diffuse_color = (1, 0.5, 0, 0.3)
            return
        self.snow_glint = 0.0
        if shader == "csgo_environment_blend":
            self.environment_blend()
        elif shader == "csgo_environment":
            self.generic(suffix="1", color="g_tColor1", normal="g_tNormal1")
            self.snow_glint = glint.layer_strengths(self.m)[0]
        elif shader == "csgo_lightmappedgeneric":
            self.lightmapped()
        elif shader == "csgo_simple_2way_blend":
            self.two_way_blend()
        elif shader == "csgo_glass":
            self.glass()
        elif shader == PARALLAX:
            self.parallax()
        elif shader in ("csgo_effects", "csgo_water_fancy", "csgo_black_unlit"):
            self.special(shader)
        elif shader in MODULATE_SHADERS and self.m.i("F_BLEND_MODE") in MODULATE_MODES                 and not self.m.i("F_LIT"):
            self.modulate(self.m.i("F_BLEND_MODE"))
        elif shader == "csgo_static_overlay" and self.m.i("F_MATERIAL_REFERENCE"):
            self.layer_overlay()
        elif shader == "csgo_simple_liquid":
            self.bottle()
        elif shader == "csgo_unlitgeneric" or (shader == "csgo_static_overlay" and not self.m.i("F_LIT")):
            self.unlit()
        else:
            self.generic()
        glint.apply(self, self.snow_glint)
        # self lit fixtures enclose their light entity; the game ignores
        # them through the shadow near plane, Blender needs them shadowless
        if self.m.i("F_DO_NOT_CAST_SHADOWS") or self.m.i("F_SELF_ILLUM") or shader == "csgo_effects":
            self.no_shadows()
        if not self.m.i("F_RENDER_BACKFACES") and shader != "csgo_water_fancy":
            self.cull_back_faces()
        wind.apply(self.mat, self.m, self.out, self.scale)

    def modulate(self, mode):
        """Unlit overlay that changes the color below instead of covering
        it (VRF ApplyBlendModeOutput): 3 = mod2x, below x 2 x mix(0.5,
        color, alpha) with the color in gamma space (0.5 grey keeps it);
        5 = multiply, below x mix(1, color, alpha); 6 = the same for
        csgo_static_overlay, where colors go beyond 1 (the graffiti of train
        has brightness 8), and below x (1 + color x alpha) for
        csgo_unlitgeneric. Transparent for shadow rays."""
        n, ln, m = self.nodes, self.links, self.m
        if mode == 6 and m.shader == "csgo_static_overlay":
            mode = 5
        vec = self.uv()
        c = self.tex("g_tColor", vec, non_color=(mode == 3))
        self.set_blended()
        tint = m.v("g_vColorTint", (1, 1, 1, 1))
        if c is None:
            color, alpha = (1.0, 1.0, 1.0, 1.0), 1.0
        else:
            # brightness 8 with a tint of 0.25 is common: no clamp in between
            color = self.multiply_color(self.texture_adjust(c.outputs["Color"], clamp=False),
                                        tint if mode == 3 else self.linear_tint("g_vColorTint"))
            mask = self.tint_mask_param("g_tTintMask", vec) if m.i("F_TINT_MASK") else None
            color = self.tinted(color, mask)
            alpha = c.outputs["Alpha"]
            paint = self.painted()
            if paint is not None:
                color = self.mix_multiply(color, paint.outputs["Color"])
                alpha = _math(n, ln, "MULTIPLY", alpha, paint.outputs["Alpha"])
            alpha = self.faded(alpha)
        scale = m.f("g_flOpacityScale", 1.0)
        if scale != 1.0:
            alpha = _math(n, ln, "MULTIPLY", alpha, scale, clamp=True) if not isinstance(alpha, float)                 else min(max(alpha * scale, 0.0), 1.0)
        neutral = {3: 0.5, 5: 1.0, 6: 0.0}[mode]
        mixed = self.node("ShaderNodeMix", 200)
        mixed.data_type = "RGBA"
        mixed.inputs["A"].default_value = (neutral, neutral, neutral, 1.0)
        if isinstance(color, tuple):
            mixed.inputs["B"].default_value = color
        else:
            self.link(color, mixed.inputs["B"])
        if isinstance(alpha, float):
            mixed.inputs["Factor"].default_value = alpha
        else:
            self.link(alpha, mixed.inputs["Factor"])
        out = mixed.outputs["Result"]
        if mode != 5:
            change = self.node("ShaderNodeVectorMath", 300)
            change.operation = "SCALE" if mode == 3 else "ADD"
            if mode == 3:
                change.inputs["Scale"].default_value = 2.0
            else:
                change.inputs[1].default_value = (1.0, 1.0, 1.0)
            self.link(out, change.inputs[0])
            out = change.outputs[0]
        shader = self.node("ShaderNodeBsdfTransparent", 400)
        self.link(out, shader.inputs["Color"])
        shader.label = "Modulate"
        lp = self.node("ShaderNodeLightPath", 500)
        clear = self.node("ShaderNodeBsdfTransparent", 500)
        mix = self.node("ShaderNodeMixShader", 700)
        self.link(lp.outputs["Is Shadow Ray"], mix.inputs[0])
        self.link(shader.outputs[0], mix.inputs[1])
        self.link(clear.outputs[0], mix.inputs[2])
        self.link(mix.outputs[0], self.out.inputs["Surface"])

    def surface(self):
        """Shader socket currently feeding the material output."""
        links = self.out.inputs["Surface"].links
        return links[0].from_socket if links else self.bsdf.outputs[0]

    def cull_back_faces(self):
        """The game culls back faces unless F_RENDER_BACKFACES (e.g. the
        inward facing blockers under the de_train railcars): hidden from
        the camera, still casting shadows. EEVEE and the viewport through
        the material's backface culling, Cycles through a transparent
        surface for camera rays hitting a back face."""
        self.mat.use_backface_culling = True
        if hasattr(self.mat, "use_backface_culling_shadow"):
            self.mat.use_backface_culling_shadow = False
        shader = self.surface()
        geo = self.node("ShaderNodeNewGeometry", 700)
        lp = self.node("ShaderNodeLightPath", 700)
        both = _math(self.nodes, self.links, "MULTIPLY", geo.outputs["Backfacing"], lp.outputs["Is Camera Ray"])
        tr = self.node("ShaderNodeBsdfTransparent", 700)
        mix = self.node("ShaderNodeMixShader", 800)
        mix.label = "Back Face Culling"
        self.link(both, mix.inputs[0])
        self.link(shader, mix.inputs[1])
        self.link(tr.outputs[0], mix.inputs[2])
        self.link(mix.outputs[0], self.out.inputs["Surface"])

    def no_shadows(self):
        """F_DO_NOT_CAST_SHADOWS: transparent for shadow rays."""
        shader = self.surface()
        lp = self.node("ShaderNodeLightPath", 500)
        tr = self.node("ShaderNodeBsdfTransparent", 500)
        mix = self.node("ShaderNodeMixShader", 700)
        self.link(lp.outputs["Is Shadow Ray"], mix.inputs[0])
        self.link(shader, mix.inputs[1])
        self.link(tr.outputs[0], mix.inputs[2])
        self.link(mix.outputs[0], self.out.inputs["Surface"])

    def apply(self, color=None, normal=None, rough=None, alpha=None, metal=None):
        b = self.bsdf.inputs
        if color is not None:
            self.link(color, b["Base Color"])
        if normal is not None:
            self.link(normal, b["Normal"])
        if rough is not None:
            self.link(rough, b["Roughness"])
        else:
            const = self.m.vectors.get("TextureRoughness")
            b["Roughness"].default_value = min(max(const[0], 0.0), 1.0) if const else 0.7
        if metal is not None:
            if isinstance(metal, float):
                b["Metallic"].default_value = metal
            else:
                self.link(metal, b["Metallic"])
        if alpha is not None:
            self.link(alpha, b["Alpha"])

    def alpha_mode(self, alpha):
        """Alpha test / translucency from the material flags."""
        m = self.m
        if alpha is None:
            return None
        if m.i("F_ALPHA_TEST") or m.shader == "csgo_foliage":
            return self.cutout(alpha)
        if m.i("F_TRANSLUCENT") or m.i("F_OVERLAY") or m.shader == "csgo_static_overlay" \
                or m.i("F_BLEND_MODE"):
            # lit overlays stay dithered: EEVEE traces no diffuse light for
            # BLENDED ones, they came out darker than the wall they are on
            if not is_overlay(m):
                self.set_blended()
            if is_overlay(m):
                alpha = self.faded(alpha)
            scale = m.f("g_flOpacityScale", 1.0)
            return alpha if scale == 1.0 else _math(self.nodes, self.links, "MULTIPLY", alpha, scale, clamp=True)
        return None

    def faded(self, alpha):
        """Opacity times the one of the draw call (m_flAlpha, in the alpha
        of the per face tint): old graffiti are placed half transparent."""
        tint = self.node("ShaderNodeAttribute", -450)
        tint.attribute_name = "Tint"
        return _math(self.nodes, self.links, "MULTIPLY", alpha, tint.outputs["Alpha"])

    def metal_in_color(self):
        """Opaque csgo_complex keeps its metalness in the color alpha; cut out
        and translucent ones need that and have g_tMetalness (VRF)."""
        m = self.m
        return (m.shader in ("csgo_complex", "csgo_vertexlitgeneric") and bool(m.i("F_METALNESS_TEXTURE"))
                and not m.i("F_ALPHA_TEST") and not m.i("F_TRANSLUCENT"))

    def cutout(self, alpha):
        """Alpha test as the game does it (VRF AlphaTestAntiAliasing): a
        sharp edge up close, the opacity itself far away. There the mips
        have averaged the alpha, and a threshold would drop most of it
        (thin bushes, vanishing fences). Foliage also gets denser with the
        distance (g_flAlphaBoost*)."""
        n, ln, m = self.nodes, self.links, self.m
        dist = self.node("ShaderNodeCameraData", -300).outputs["View Distance"]
        if m.shader == "csgo_foliage":
            boost = m.f("g_flAlphaBoostStrength", 3.0)
            near = m.f("g_flAlphaBoostDistance", 20000.0)
            if boost != 1.0 and near > 0.0:
                far = _math(n, ln, "DIVIDE", dist, near * self.scale, clamp=True)
                far = _madd(n, ln, far, boost - 1.0, 1.0)
                alpha = _math(n, ln, "MULTIPLY", alpha, far, clamp=True)
        sharp = _math(n, ln, "GREATER_THAN", alpha, m.f("g_flAlphaTestReference", 0.5))
        soft = _math(n, ln, "DIVIDE", dist, CUTOUT_FAR * self.scale, clamp=True)
        edge = m.f("g_flAntiAliasedEdgeStrength", 1.0)
        if edge != 1.0:
            soft = _madd(n, ln, soft, edge, 1.0 - edge, clamp=True)
        # shadows keep the sharp edge: there EEVEE measures the distance from
        # the light, and the sun would leave half of a palm's shadow
        shadow = self.node("ShaderNodeLightPath", -300).outputs["Is Shadow Ray"]
        soft = _math(n, ln, "MULTIPLY", soft, _math(n, ln, "SUBTRACT", 1.0, shadow))
        return self.mix(sharp, alpha, soft, "FLOAT")

    def set_blended(self):
        if hasattr(self.mat, "surface_render_method"):
            self.mat.surface_render_method = "BLENDED"
        else:  # pragma: no cover - older Blender
            self.mat.blend_method = "BLEND"

    def generic(self, suffix="", color="g_tColor", normal="g_tNormal"):
        m = self.m
        lay = self.layer(suffix, color, normal)
        col = lay["color"]
        paint = self.painted() if not suffix else None
        if col is not None:
            col = self.detail(col, lay["vec"])
            if m.shader == "csgo_environment":
                h1 = self.tex("g_tHeight1", lay["vec"], non_color=True)
                col = self.color_adjust(col, h1, "1", neutral=not m.i("F_MATERIAL_REFERENCE"))
                col = self.model_tint(col, h1, bool(m.i("g_bModelTint1", 1)))
                # without layers the paint is masked by the raw tint mask
                col = self.apply_vertex_paint(
                    col, self.green(h1) if h1 is not None else 1.0)
            else:
                col = self.tinted(col, self.tint_mask_param("g_tTintMask", lay["vec"]))
                if paint is not None:
                    col = self.mix_multiply(col, paint.outputs["Color"])
                col = self.texture_adjust(col)
        metal = None
        mt = self.tex("g_tMetalness", lay["vec"], non_color=True)
        if mt is not None:
            metal = mt.outputs["Color"]
        elif self.metal_in_color():
            metal = lay["alpha"]
        elif "g_flMetalness" in m.floats:
            metal = m.f("g_flMetalness")
        alpha = lay["alpha"]
        if paint is not None and alpha is not None and not m.i("F_ALPHA_TEST"):
            alpha = _math(self.nodes, self.links, "MULTIPLY", alpha, paint.outputs["Alpha"])
        alpha = self.alpha_mode(alpha)
        nrm, rough = lay["normal"], lay["rough"]
        if m.shader == "csgo_environment":
            rough = self.rough_adjust(rough, "1")
        if m.shader == "csgo_environment" and col is not None and wetness.wants_wetness(m):
            h = self.tex("g_tHeight1", lay["vec"], non_color=True)
            height = self.wet_height(self.red(h) if h is not None else None, "1")
            col, rough, nrm = self.wet(col, rough, nrm, height, m.f("g_flWetnessDarkeningStrength1", 1.0))
        self.apply(col, nrm, rough, alpha, metal)
        self.self_illum(lay)

    def layer_overlay(self):
        """csgo_static_overlay showing the first layer of another material
        (F_MATERIAL_REFERENCE): rubble, plaster. Cut out by the color alpha,
        or where its height rises above the translucency (VRF
        GetLayerBlendOpacity)."""
        n, ln, m = self.nodes, self.links, self.m
        lay = self.layer("1", "g_tColor1", "g_tNormal1")
        height = self.tex("g_tHeight1", lay["vec"], non_color=True)
        color = self.color_adjust(lay["color"], height, "1")
        paint = self.painted()
        if paint is not None and color is not None:
            color = self.mix_multiply(
                color, self.mix((1.0, 1.0, 1.0, 1.0), paint.outputs["Color"], self.tint_mask(height, "1")))
        if m.i("F_BLEND_MODE") == 2:
            alpha = self.cutout(lay["alpha"]) if lay["alpha"] is not None else None
        else:
            alpha = 1.0
            if height is not None:
                soft = max(m.f("g_flBlendSoftness1", 0.01), 0.001)
                scale, zero = m.f("g_flHeightMapScale1", 1.0), m.f("g_flHeightMapZeroPoint1", 0.5)
                seen = self.faded(m.v("TextureTranslucency", (1, 1, 1, 1))[0])
                if paint is not None:
                    seen = _math(n, ln, "MULTIPLY", seen, paint.outputs["Alpha"])
                level = _madd(n, ln, self.red(height), scale * scale, -zero * (scale * scale + scale) - soft)
                mask = _madd(n, ln, seen, -2.0, 1.0 + soft)
                alpha = _madd(n, ln, _math(n, ln, "SUBTRACT", level, mask), 0.5 / soft, 0.5, clamp=True)
        self.apply(color, lay["normal"], self.rough_adjust(lay["rough"], "1"), None)
        if isinstance(alpha, float):
            self.bsdf.inputs["Alpha"].default_value = alpha
        elif alpha is not None:
            self.link(alpha, self.bsdf.inputs["Alpha"])

    def bottle(self):
        """csgo_simple_liquid: glass bottles, filled unless F_NO_LIQUID. The
        mask tells the clear glass from labels and caps. The moving surface
        of the liquid is left out, the bottle is tinted by it as a whole."""
        n, ln, m = self.nodes, self.links, self.m
        vec = self.uv()
        c = self.tex("g_tColorA", vec)
        normal, rough = self.normal("g_tNormalA", vec)
        glass = 0.0
        mask = self.tex("g_tLiquidMask", vec, non_color=True)
        if mask is not None:
            lo, hi = m.f("g_flMaskMinimum", 0.0), m.f("g_flMaskMaximum", 1.0)
            glass = _madd(n, ln, self.red(mask), 1.0 / (hi + 0.001), -lo / (hi + 0.001), clamp=True)
        color = c.outputs["Color"] if c is not None else None
        if color is not None and not m.i("F_NO_LIQUID"):
            liquid = self.node("ShaderNodeRGB", -100).outputs[0]
            bright = m.f("g_flLiquidBrightness", 1.0)
            tint = self.linear_tint("g_vLiquidColor") if "g_vLiquidColor" in m.vectors else (0.319, 0.133, 0.01)
            liquid.default_value = (*(min(v * bright, 1.0) for v in tint), 1.0)
            color = self.mix_multiply(color, self.mix((1.0, 1.0, 1.0, 1.0), liquid, glass))
        if color is not None:
            color = self.tinted(color)
        self.apply(color, normal, rough)
        b = self.bsdf.inputs
        # hardly refracts, but reflects like glass: the coat does that
        b["IOR"].default_value = max(m.f("g_flGlassRefraction", 1.03), 1.0)
        b["Coat Weight"].default_value = 1.0
        clear = m.f("g_flCubeRefractTransparency", 0.5)
        if isinstance(glass, float):
            b["Transmission Weight"].default_value = glass * clear
        else:
            self.link(_math(n, ln, "MULTIPLY", glass, clear), b["Transmission Weight"])

    def detail(self, col, vec):
        """F_DETAIL_TEXTURE 1: mod2x (color x detail x 2, 0.5 neutral),
        2 / 4: overlay, 3: detail normals only (not mapped). Mixed by
        g_flDetailBlendFactor x detail mask. The detail texture holds
        linear values and has its own UV transform."""
        mode = self.m.i("F_DETAIL_TEXTURE")
        if mode not in (1, 2, 4):
            return col
        detail = self.tex("g_tDetail", self.uv("", prefix="Detail"), non_color=True)
        if detail is None:
            return col
        factor = self.m.f("g_flDetailBlendFactor", 1.0)
        mask = self.tex("g_tDetailMask", vec, non_color=True)
        amount = (_math(self.nodes, self.links, "MULTIPLY", mask.outputs["Color"], factor)
                  if mask is not None else factor)
        two = self.node("ShaderNodeVectorMath", 0)
        two.operation = "SCALE"
        self.link(detail.outputs["Color"], two.inputs[0])
        two.inputs["Scale"].default_value = 2.0
        mod = self.node("ShaderNodeMix", 100)
        mod.data_type = "RGBA"
        mod.blend_type = "MULTIPLY" if mode == 1 else "OVERLAY"
        if isinstance(amount, float):
            mod.inputs["Factor"].default_value = amount
        else:
            self.link(amount, mod.inputs["Factor"])
        self.link(col, mod.inputs["A"])
        if mod.blend_type == "MULTIPLY":
            self.link(two.outputs[0], mod.inputs["B"])
        else:
            self.link(detail.outputs["Color"], mod.inputs["B"])
        return mod.outputs["Result"]

    def self_illum(self, lay):
        """scale x 2 ^ brightness x tint x mask x mix(1, albedo, factor)
        (VRF GetSelfIllumination)."""
        mask = self.tex("g_tSelfIllumMask", lay["vec"])
        if mask is None or lay["color"] is None:
            return
        factor = self.m.f("g_flSelfIllumAlbedoFactor", 1.0)
        albedo = lay["color"] if factor >= 1.0 else self.mix((1.0, 1.0, 1.0, 1.0), lay["color"], factor)
        glow = self.multiply_color(self.mix_multiply(mask.outputs["Color"], albedo),
                                   self.linear_tint("g_vSelfIllumTint"))
        self.link(glow, self.bsdf.inputs["Emission Color"])
        self.bsdf.inputs["Emission Strength"].default_value = (
            self.m.f("g_flSelfIllumScale", 1.0) * 2.0 ** self.m.f("g_flSelfIllumBrightness", 0.0))

    def environment_blend(self):
        layers = [self.layer("1", "g_tColor1", "g_tNormal1")]
        heights = [self.tex("g_tHeight1", layers[0]["vec"], non_color=True)]
        bp = self.vertex_color("BlendParams")
        sep = self.node("ShaderNodeSeparateColor", -250)
        self.link(bp.outputs["Color"], sep.inputs[0])
        col, nrm, rough = layers[0]["color"], layers[0]["normal"], self.rough_adjust(layers[0]["rough"], "1")
        if col is not None:
            col = self.color_adjust(col, heights[0], "1")
            col = self.model_tint(col, heights[0], bool(self.m.i("g_bModelTint1", 1)))
        tint_masks = [self.tint_mask(heights[0], "1")]
        mask_below = tint_masks[0]
        weights = {}
        h_prev = self.red(heights[0]) if heights[0] is not None else self.flat_height("1")
        wet = wetness.wants_wetness(self.m)
        wet_h = self.wet_height(h_prev, "1") if wet else None
        dark = self.m.f("g_flWetnessDarkeningStrength1", 1.0)
        # layer weights of the game (old or new height blend), see blend.py
        grp = self.node("ShaderNodeGroup", -100)
        grp.node_tree = blend.group_for(self.m)
        blend.configure(grp, self.m)
        self.link(sep.outputs[0], grp.inputs["Paint2"])
        self.link(sep.outputs[1], grp.inputs["Paint3"])
        self.link(bp.outputs["Alpha"], grp.inputs["Paint Softness"])
        if heights[0] is not None:
            self.link(self.red(heights[0]), grp.inputs["Height1"])
        else:
            grp.inputs["Height1"].default_value = self.flat_height("1")
        for i in (2, 3):
            if not self.m.texture(f"g_tColor{i}"):
                continue
            lay = self.layer(str(i), f"g_tColor{i}", f"g_tNormal{i}")
            wgrp = grp
            if self.m.i(f"F_BLEND_BY_FACING_DIRECTION_{i}"):
                # judged on the normal the layers below leave; that normal
                # depends on Weight2, so layer 3 takes its weight from a
                # second instance of the group (no cycle in the node tree)
                if i == 3:
                    wgrp = self.clone_group(grp)
                self.link(self.facing_mask(i, nrm), wgrp.inputs[f"Facing{i}"])
            h = self.tex(f"g_tHeight{i}", lay["vec"], non_color=True)
            if h is not None:
                self.link(self.red(h), wgrp.inputs[f"Height{i}"])
            else:
                wgrp.inputs[f"Height{i}"].default_value = self.flat_height(str(i))
            fac = wgrp.outputs[f"Weight{i}"]
            tint_masks.append(self.tint_mask(h, str(i)))
            weights[i] = fac
            fx = blend.has_fx(self.m, i)
            if fx:
                # tint mask of everything composited up to this layer
                mask_below = self.mix(mask_below, tint_masks[-1], fac, "FLOAT")
            lay_rough = self.rough_adjust(lay["rough"], str(i)) if lay["rough"] is not None else None
            if col is not None and lay["color"] is not None:
                lc = self.color_adjust(lay["color"], h, str(i))
                lc = self.model_tint(lc, h, bool(self.m.i(f"g_bModelTint{i}", 1)), str(i))
                if fx:
                    col, lc, rough, lay_rough = self.blend_border(i, wgrp, mask_below, col, lc, rough, lay_rough)
                col = self.combine_color(col, lc, fac, i)
            if fx:
                nrm = self.blend_bevel(i, wgrp, nrm)
            if nrm is not None and lay["normal"] is not None:
                nrm = self.mix_vec(nrm, lay["normal"], self._op(
                    "MULTIPLY", fac, self.m.f(f"g_flNormalReplace{i}", 1.0)))
            if rough is not None and lay_rough is not None:
                rough = self.combine_roughness(rough, lay_rough, fac, i)
            if wet:
                # wetness judges the layer heights blended like the color
                hi = self.wet_height(self.red(h) if h is not None else self.flat_height(str(i)), str(i))
                wet_h = self.mix(wet_h, hi, fac, "FLOAT")
                dark = self.mix(dark, self.m.f(f"g_flWetnessDarkeningStrength{i}", 1.0), fac, "FLOAT")
        if col is not None:
            if 3 in weights and 2 not in weights:
                tint_masks.insert(1, 0.0)
            if self.m.i("F_SHARED_COLOR_OVERLAY"):
                col = self.shared_color_overlay(
                    col, self.overlay_amount(tint_masks, weights.get(2), weights.get(3)))
            col = self.apply_vertex_paint(
                col, self.blend_vertex_paint_mask(tint_masks, weights.get(2), weights.get(3)))
        if col is not None and wet:
            col, rough, nrm = self.wet(col, rough, nrm, wet_h, dark)
        self.snow_glint = self.blend_glint(weights.get(2), weights.get(3))
        # with alpha test the color alpha of the first layer is the opacity
        self.apply(col, nrm, rough, self.alpha_mode(layers[0]["alpha"]) if self.m.i("F_ALPHA_TEST") else None)

    def blend_glint(self, w2, w3):
        """Snow glint strength of the blended layers (VRF): layer 2 by its
        share, layer 3 by its weight over that."""
        s1, s2, s3 = glint.layer_strengths(self.m)
        if not (s1 or s2 or s3):
            return 0.0
        def lerp(a, b, fac):
            if a == b:
                return a
            if isinstance(fac, (int, float)) and isinstance(a, (int, float)):
                return a + (b - a) * fac
            return self.mix(a, b, fac, "FLOAT")

        out = lerp(s1, s2, self.layer_shares(w2, w3)[1])
        return out if w3 is None else lerp(out, s3, w3)

    def flat_height(self, suffix):
        """Height of a layer without a real height map: the engine's
        default_height holds 0 (not the neutral 0.5)."""
        return 0.0 if "default_height" in self.m.textures.get(f"g_tHeight{suffix}", "") else 0.5

    def blend_border(self, i, grp, tint_mask, lower, upper, lower_rough, upper_rough):
        """Border of layer ``i`` on both sides of its seam (F_BLEND_EFFECTS_i,
        VRF ApplyBorderSides): the amounts come from the blend group. Blend
        modes Multiply, Replace, Mod2x (doubled tint) and Colorize; with
        F_BORDER_ROUGHNESS_i also the roughness. g_bBorderTintMask{i} masks
        it by the tint mask of the layers so far. Returns the four values."""
        m = self.m
        tint = tuple(wetness.srgb_to_linear(c) for c in m.v(f"g_vBorderTint{i}", (1.0, 1.0, 1.0))[:3])
        mode = m.i(f"F_BORDER_BLEND_MODE_{i}")
        mask = tint_mask if m.i(f"g_bBorderTintMask{i}") else 1.0
        out = []
        for color, amount in ((lower, grp.outputs[f"Border Lower{i}"]), (upper, grp.outputs[f"Border Upper{i}"])):
            weight = self._op("MULTIPLY", amount, mask)
            if mode == 3:
                # ColorizeTint: the tint's hue at the color's luminance
                norm = [max(c, 0.001) for c in tint]
                length = math.sqrt(sum(c * c for c in norm))
                norm = [c / length for c in norm]
                k = min(1.0 / max(sum(c * w for c, w in zip(norm, LUMA)), 1e-6), 3.0 * max(tint))
                luma = self.node("ShaderNodeVectorMath", 300)
                luma.operation = "DOT_PRODUCT"
                self.link(color, luma.inputs[0])
                luma.inputs[1].default_value = LUMA
                hue = self.node("ShaderNodeVectorMath", 350)
                hue.operation = "SCALE"
                hue.inputs[0].default_value = tuple(c * k for c in norm)
                self.link(luma.outputs["Value"], hue.inputs["Scale"])
                colorized = self.node("ShaderNodeMix", 400)
                colorized.data_type = "RGBA"
                colorized.clamp_result = True
                if isinstance(mask, float):
                    colorized.inputs["Factor"].default_value = mask
                else:
                    self.link(mask, colorized.inputs["Factor"])
                self.link(color, colorized.inputs["A"])
                self.link(hue.outputs[0], colorized.inputs["B"])
                color = self.mix(color, colorized.outputs["Result"], amount)
            elif mode == 1:
                color = self.mix(color, (*tint, 1.0), weight)
            else:
                scale = 2.0 if mode == 2 else 1.0
                factor = self.mix((1.0, 1.0, 1.0, 1.0), tuple(c * scale for c in tint) + (1.0,), weight)
                mul = self.node("ShaderNodeVectorMath", 400)
                mul.operation = "MULTIPLY"
                self.link(color, mul.inputs[0])
                self.link(factor, mul.inputs[1])
                color = mul.outputs[0]
            out.append((color, weight))
        (lower, w_lo), (upper, w_up) = out
        if m.i(f"F_BORDER_ROUGHNESS_{i}"):
            value = m.f(f"g_fBorderRoughness{i}", 0.5)
            if lower_rough is not None:
                lower_rough = self.mix(lower_rough, value, w_lo, "FLOAT")
            if upper_rough is not None:
                upper_rough = self.mix(upper_rough, value, w_up, "FLOAT")
        return lower, upper, lower_rough, upper_rough

    def blend_bevel(self, i, grp, normal):
        """Bevel of the seam of layer ``i`` (F_BLEND_EFFECTS_i, VRF
        BlendBevelNormal / FoldBevelNormal): the group's height ramp pushed
        along the normal (Source units) gives the rounded edge's normal (Bump
        node, the game differentiates it in screen space); the geometric
        normal tilted toward it by the amount is folded into the normal."""
        if self.m.f(f"g_flBevelStrength{i}", 0.0) == 0.0:
            return normal
        geo = self.node("ShaderNodeNewGeometry", 300).outputs["Normal"]
        bump = self.node("ShaderNodeBump", 350)
        bump.inputs["Distance"].default_value = self.scale
        self.link(grp.outputs[f"Bevel Height{i}"], bump.inputs["Height"])
        tilt = self.node("ShaderNodeMix", 400)
        tilt.data_type = "VECTOR"
        tilt.clamp_factor = False
        self.link(grp.outputs[f"Bevel Amount{i}"], tilt.inputs["Factor"])
        self.link(geo, tilt.inputs[4])
        self.link(bump.outputs["Normal"], tilt.inputs[5])
        bevel = self.node("ShaderNodeVectorMath", 450)
        bevel.operation = "NORMALIZE"
        self.link(tilt.outputs[1], bevel.inputs[0])
        # normalize(normal + bevel - geometric normal)
        delta = self.node("ShaderNodeVectorMath", 500)
        delta.operation = "SUBTRACT"
        self.link(bevel.outputs[0], delta.inputs[0])
        self.link(geo, delta.inputs[1])
        fold = self.node("ShaderNodeVectorMath", 550)
        fold.operation = "ADD"
        self.link(delta.outputs[0], fold.inputs[0])
        self.link(normal if normal is not None else geo, fold.inputs[1])
        out = self.node("ShaderNodeVectorMath", 600)
        out.operation = "NORMALIZE"
        out.label = f"Bevel {i}"
        self.link(fold.outputs[0], out.inputs[0])
        return out.outputs[0]

    def combine_color(self, lower, upper, weight, i):
        """VRF CombineColor: the lower color Mod2x-overlaid with the gamma
        encoded upper one (g_flColorOverlay{i}), then mixed toward the upper
        by g_flColorReplace{i} (defaults 0 / 1: a plain mix)."""
        overlay = self.m.f(f"g_flColorOverlay{i}", 0.0)
        replace = self.m.f(f"g_flColorReplace{i}", 1.0)
        out = lower
        if overlay > 0.0:
            gam = self.node("ShaderNodeGamma", 300)
            clamp = self.node("ShaderNodeMix", 250)      # saturate(upper)
            clamp.data_type = "RGBA"
            clamp.clamp_result = True
            clamp.inputs["Factor"].default_value = 0.0
            self.link(upper, clamp.inputs["A"])
            self.link(clamp.outputs["Result"], gam.inputs["Color"])
            gam.inputs["Gamma"].default_value = 1.0 / 2.2
            two = self.node("ShaderNodeVectorMath", 350)
            two.operation = "SCALE"
            self.link(gam.outputs["Color"], two.inputs[0])
            two.inputs["Scale"].default_value = 2.0
            mod = self.node("ShaderNodeMix", 400)
            mod.data_type = "RGBA"
            mod.blend_type = "MULTIPLY"
            mod.clamp_factor = False
            self.link(self._op("MULTIPLY", weight, overlay), mod.inputs["Factor"])
            self.link(lower, mod.inputs["A"])
            self.link(two.outputs[0], mod.inputs["B"])
            out = mod.outputs["Result"]
        if replace == 0.0:
            return out
        return self.mix(out, upper, weight if replace == 1.0 else self._op("MULTIPLY", weight, replace))

    def combine_roughness(self, lower, upper, weight, i):
        """VRF CombineRoughness: mix(lower (1 + (upper - lower) 2 w combine),
        upper, w replace)."""
        combine = self.m.f(f"g_flRoughnessCombine{i}", 0.0)
        replace = self.m.f(f"g_flRoughnessReplace{i}", 1.0)
        out = lower
        if combine != 0.0:
            diff = _math(self.nodes, self.links, "SUBTRACT", upper, lower)
            k = _math(self.nodes, self.links, "MULTIPLY", diff, self._op("MULTIPLY", weight, 2.0 * combine))
            out = _math(self.nodes, self.links, "MULTIPLY", lower, _math(self.nodes, self.links, "ADD", k, 1.0))
        if replace == 0.0:
            return out
        return self.mix(out, upper, weight if replace == 1.0 else self._op("MULTIPLY", weight, replace), "FLOAT")

    def clone_group(self, grp):
        """Second instance of a group node with the same inputs."""
        new = self.node("ShaderNodeGroup", -100)
        new.node_tree = grp.node_tree
        for src, dst in zip(grp.inputs, new.inputs):
            if src.is_linked:
                self.link(src.links[0].from_socket, dst)
            elif hasattr(src, "default_value"):
                dst.default_value = src.default_value
        return new

    def facing_mask(self, i, layer_normal):
        """GetFacingDirectionMask of layer ``i``: how far the surface faces
        g_vFacingDirection{i}, judged on the vertex normal mixed toward the
        normal mapped one by g_vFacingDirectionMaskNormalMapStrength{i}:
        sat((facing - 1 + 2 spread) / (2 softness) + 0.5)."""
        d = list(self.m.v(f"g_vFacingDirection{i}", (0.0, 0.0, 1.0))[:3])
        if d[2] == 0.0:
            d[2] = 1e-4
        length = math.sqrt(sum(c * c for c in d)) or 1.0
        d = [c / length for c in d]
        strength = self.m.f(f"g_vFacingDirectionMaskNormalMapStrength{i}", 1.0)
        spread = self.m.f(f"g_flFacingDirectionMaskSpread{i}", 0.5)
        softness = max(self.m.f(f"g_vFacingDirectionMaskSoftness{i}", 0.1), 1e-4)
        geo = self.node("ShaderNodeNewGeometry", 0).outputs["Normal"]
        normal = geo
        if layer_normal is not None and strength != 0.0:
            delta = self.node("ShaderNodeVectorMath", 100)
            delta.operation = "SUBTRACT"
            self.link(layer_normal, delta.inputs[0])
            self.link(geo, delta.inputs[1])
            mixed = self.node("ShaderNodeVectorMath", 150)
            mixed.operation = "MULTIPLY_ADD"
            self.link(delta.outputs[0], mixed.inputs[0])
            mixed.inputs[1].default_value = (strength,) * 3
            self.link(geo, mixed.inputs[2])
            normal = mixed.outputs[0]
        dot = self.node("ShaderNodeVectorMath", 200)
        dot.operation = "DOT_PRODUCT"
        self.link(normal, dot.inputs[0])
        dot.inputs[1].default_value = d
        k = 1.0 / (2.0 * softness)
        return _madd(self.nodes, self.links, dot.outputs["Value"], k,
                     (2.0 * spread - 1.0) * k + 0.5, clamp=True)

    def wet_height(self, raw, suffix):
        """Height the wetness judges (raw layer height, or scaled about its
        zero point with g_bWetnessUseHeightmapAdjustments)."""
        if raw is None:
            return 0.5
        if not self.m.i("g_bWetnessUseHeightmapAdjustments"):
            return raw
        zero = self.m.f(f"g_flHeightMapZeroPoint{suffix}", 0.5)
        scale = self.m.f(f"g_flHeightMapScale{suffix}", 1.0)
        shifted = _math(self.nodes, self.links, "ADD", raw, 0.5 - zero)
        return _math(self.nodes, self.links, "MAXIMUM",
                     _math(self.nodes, self.links, "MULTIPLY", shifted, scale), 0.0)

    def wet(self, col, rough, nrm, height, darkening):
        """F_WETNESS: wet look and puddles from the BlendParams paint (B
        wetness, A puddle edge softness). Returns color, roughness, normal."""
        grp = self.node("ShaderNodeGroup", 350)
        grp.node_tree = wetness.wetness_group()
        grp.label = "Wetness"
        wetness.configure(grp, self.m)
        bp = self.vertex_color("BlendParams")
        sep = self.node("ShaderNodeSeparateColor", -250)
        self.link(bp.outputs["Color"], sep.inputs[0])
        self.link(sep.outputs[2], grp.inputs["Wet Paint"])
        self.link(bp.outputs["Alpha"], grp.inputs["Paint Softness"])
        self.link(col, grp.inputs["Color"])
        if rough is None:
            const = self.m.vectors.get("TextureRoughness")
            grp.inputs["Roughness"].default_value = min(max(const[0], 0.0), 1.0) if const else 0.7
        else:
            self.link(rough, grp.inputs["Roughness"])
        if nrm is None:
            nrm = self.node("ShaderNodeNewGeometry", 0).outputs["Normal"]
        self.link(nrm, grp.inputs["Normal"])
        for sock, val in ((grp.inputs["Height"], height), (grp.inputs["Darkening"], darkening)):
            if isinstance(val, (int, float)):
                sock.default_value = val
            else:
                self.link(val, sock)
        return grp.outputs["Color"], grp.outputs["Roughness"], grp.outputs["Normal"]

    def lightmapped(self):
        l1 = self.layer("", "g_tColor", "g_tLayer1NormalRoughness")
        col, nrm, rough = l1["color"], l1["normal"], l1["rough"]
        if col is not None:
            col = self.multiply_color(col, self.linear_tint("g_vLayer1Tint"))
        if self.m.i("F_LAYERS") and self.m.texture("g_tLayer2Color"):
            col, nrm, rough = self.second_layer(l1["vec"], col, nrm, rough)
        if col is not None:
            col = self.tinted(col)
        alpha = self.alpha_mode(l1["alpha"])
        self.apply(col, nrm, rough, alpha, self.m.f("g_flMetalness", 0.0))
        if not self.m.i("F_SPECULAR_DIRECT") and not self.m.i("F_SPECULAR_INDIRECT"):
            # diffuse only in the game, also under the sun
            self.bsdf.inputs["Specular IOR Level"].default_value = 0.0

    def linear_tint(self, param):
        """sRGB tint parameter (SrgbRead) as linear rgb."""
        return tuple(wetness.srgb_to_linear(c) for c in self.m.v(param, (1, 1, 1, 1))[:3])

    def blend_modulation(self, value, mask, softness):
        """VRF ApplyBlendModulation: smoothstep(max(0, mask - s),
        min(1, mask + s), value)."""
        n, ln = self.nodes, self.links
        mr = self.node("ShaderNodeMapRange", 0)
        mr.interpolation_type = "SMOOTHSTEP"
        mr.clamp = True
        self.link(value, mr.inputs["Value"])
        self.link(_math(n, ln, "MAXIMUM", _math(n, ln, "SUBTRACT", mask, softness), 0.0), mr.inputs["From Min"])
        self.link(_math(n, ln, "MINIMUM", _math(n, ln, "ADD", mask, softness), 1.0), mr.inputs["From Max"])
        return mr.outputs["Result"]

    def second_layer(self, vec, col, nrm, rough):
        """F_LAYERS of csgo_lightmappedgeneric (VRF BlendLayers): layer 2
        over layer 1 by the painted weight (BlendParams R). F_FANCY_BLENDING
        modulates it with g_tBlendModulation: 1 = mask G, softness R;
        2 = mask G, softness g_flBlendSoftness, plus the layer border tint;
        3 = as 2 with the mask in A."""
        m = self.m
        l2c = self.tex("g_tLayer2Color", vec)
        n2, r2 = self.normal("g_tLayer2NormalRoughness", vec)
        vc = self.vertex_color("BlendParams")
        vsep = self.node("ShaderNodeSeparateColor", -250)
        self.link(vc.outputs["Color"], vsep.inputs[0])
        vertex = fac = vsep.outputs[0]
        fancy = m.i("F_FANCY_BLENDING")
        bm = self.tex("g_tBlendModulation", vec, non_color=True) if fancy else None
        if bm is not None:
            mask = bm.outputs["Alpha"] if fancy == 3 else self.green(bm)
            soft = self.red(bm) if fancy == 1 else m.f("g_flBlendSoftness", 0.5)
            fac = self.blend_modulation(vertex, mask, soft)
            if fancy > 1 and col is not None:
                col = self.layer_border(col, vertex, mask)
        if col is not None and l2c is not None:
            col = self.mix(col, self.multiply_color(l2c.outputs["Color"], self.linear_tint("g_vLayer2Tint")), fac)
        if nrm is not None and n2 is not None:
            nrm = self.mix_vec(nrm, n2, fac)
        if rough is not None and r2 is not None:
            rough = self.mix(rough, r2, fac, "FLOAT")
        return col, nrm, rough

    def layer_border(self, col, vertex, mask):
        """VRF ApplyLayerBorder: layer 1 tinted along the blend edge."""
        m, n, ln = self.m, self.nodes, self.links
        strength = m.f("g_flLayerBorderStrength", 0.5)
        tint = self.linear_tint("g_vLayerBorderTint")
        if strength <= 0.0 or tint == (1.0, 1.0, 1.0):
            return col
        blend = _math(n, ln, "ADD", vertex, m.f("g_flLayerBorderOffset", 0.0), clamp=True)
        edge = self.blend_modulation(blend, mask, m.f("g_flLayerBorderSoftness", 0.5))
        amount = _math(n, ln, "MULTIPLY", _math(n, ln, "SUBTRACT", 1.0, _math(
            n, ln, "ABSOLUTE", _madd(n, ln, edge, 2.0, -1.0))), strength)
        mix = self.node("ShaderNodeMix", 250)
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.label = "Layer Border"
        self.link(amount, mix.inputs["Factor"])
        self.link(col, mix.inputs["A"])
        mix.inputs["B"].default_value = (*tint, 1.0)
        return mix.outputs["Result"]

    def two_way_blend(self):
        """csgo_simple_2way_blend (VRF surface_blend_2way): layer B over A
        by smoothstep(mask - s, mask + s, painted weight), mask = g_tMask R
        on the B coordinates (UV x g_vTexCoordScale2), weight and softness
        s = max(alpha, 0.1) from TEXCOORD4 (BlendParams R, A). With
        F_ENABLE_TINT_MASKS each layer is tinted by its own g_tTintMask
        channel (R for A, G for B), else the blend as a whole."""
        n, ln, m = self.nodes, self.links, self.m
        a = self.layer("", "g_tColorA", "g_tNormalA")
        vec = a["vec"]
        k = m.v("g_vTexCoordScale2", (1.0, 1.0, 0.0, 0.0))
        if tuple(k[:2]) != (1.0, 1.0):
            sc = self.node("ShaderNodeVectorMath", -800)
            sc.operation = "MULTIPLY"
            self.link(vec, sc.inputs[0])
            sc.inputs[1].default_value = (k[0], k[1], 1.0)
            vec2 = sc.outputs[0]
        else:
            vec2 = vec
        b_tex = self.tex("g_tColorB", vec2)
        n2, r2 = self.normal("g_tNormalB", vec2)
        mask = self.tex("g_tMask", vec2, non_color=True)
        bp = self.vertex_color("BlendParams")
        sep = self.node("ShaderNodeSeparateColor", -250)
        self.link(bp.outputs["Color"], sep.inputs[0])
        weight = sep.outputs[0]
        if mask is not None:
            soft = _math(n, ln, "MAXIMUM", bp.outputs["Alpha"], 0.1)
            weight = self.blend_modulation(weight, self.red(mask), soft)
        col_a = a["color"]
        col_b = b_tex.outputs["Color"] if b_tex is not None else None
        tmask = self.tex("g_tTintMask", vec, non_color=True) if m.i("F_ENABLE_TINT_MASKS") else None
        if tmask is not None:
            if col_a is not None:
                col_a = self.tinted(col_a, self.red(tmask))
            if col_b is not None:
                col_b = self.tinted(col_b, self.green(tmask))
        col = col_a
        if col_a is not None and col_b is not None:
            col = self.mix(col_a, col_b, weight)
        elif col_b is not None:
            col = col_b
        if col is not None and tmask is None:
            col = self.tinted(col)
        nrm, rough = a["normal"], a["rough"]
        if nrm is not None and n2 is not None:
            nrm = self.mix_vec(nrm, n2, weight)
        if rough is not None and r2 is not None:
            rough = self.mix(rough, r2, weight, "FLOAT")
        ma, mb = m.f("g_flMetalnessA", 0.0), m.f("g_flMetalnessB", 0.0)
        metal = ma if ma == mb else self.mix(ma, mb, weight, "FLOAT")
        alpha = a["alpha"]
        if alpha is not None and b_tex is not None:
            alpha = self.mix(alpha, b_tex.outputs["Alpha"], weight, "FLOAT")
        self.apply(col, nrm, rough, self.alpha_mode(alpha), metal)

    def glass(self):
        """Thin glass: tinted see-through plus Fresnel reflection, dust on
        top. As the game (VRF csgo_glass): dust opacity =
        mix(g_flTranslucencyRemap.x, .y, g_tGlassDust alpha), the rest
        lets light through. No refraction, so it reads the same in EEVEE
        without ray tracing and in Cycles."""
        b = self.bsdf.inputs
        vec = self.uv("")
        normal, _rough = self.normal("g_tNormal", vec)
        tint = self.m.v("GlassTintColor", (1, 1, 1, 1))
        tint_tex = self.tex("g_tGlassTintColor", vec)
        clear = self.node("ShaderNodeBsdfTransparent", 300)
        if tint_tex is not None:
            self.link(self.multiply_color(tint_tex.outputs["Color"], tint), clear.inputs["Color"])
        else:
            clear.inputs["Color"].default_value = (*tint[:3], 1.0)
        gloss = self.node("ShaderNodeBsdfGlossy", 300)
        gloss.inputs["Roughness"].default_value = 0.05
        fres = self.node("ShaderNodeFresnel", 300)
        fres.inputs["IOR"].default_value = 1.5
        if normal is not None:
            for sock in (gloss.inputs["Normal"], fres.inputs["Normal"], b["Normal"]):
                self.link(normal, sock)
        pane = self.node("ShaderNodeMixShader", 500)
        self.link(fres.outputs[0], pane.inputs[0])
        self.link(clear.outputs[0], pane.inputs[1])
        self.link(gloss.outputs[0], pane.inputs[2])
        dust = self.tex("g_tGlassDust", vec)
        if dust is None:
            self.link(pane.outputs[0], self.out.inputs["Surface"])
            return
        # dust: the Principled BSDF in the dust color, its opacity remapped
        self.link(dust.outputs["Color"], b["Base Color"])
        b["Roughness"].default_value = 0.8
        lo, hi = self.m.v("g_flTranslucencyRemap", (0.0, 1.0, 0.0, 0.0))[:2]
        amount = _math(self.nodes, self.links, "ADD",
                       _math(self.nodes, self.links, "MULTIPLY", dust.outputs["Alpha"], hi - lo), lo, clamp=True)
        top = self.node("ShaderNodeMixShader", 700)
        self.link(amount, top.inputs[0])
        self.link(pane.outputs[0], top.inputs[1])
        self.link(self.bsdf.outputs[0], top.inputs[2])
        self.link(top.outputs[0], self.out.inputs["Surface"])

    def parallax(self):
        """csgo_simple_3layer_parallax: a window with two interior layers
        at a depth behind the pane (g_flLayerNOffset, Source units). The
        layers are shifted along the view ray in tangent space:
        duv = -(V.T, V.B) / V.N * depth / uv_density. Layer 0 (frame,
        dirty glass) covers them where g_tLayer0Mask is 1."""
        m = self.m
        L = self.links
        N = self.nodes
        vec = self.uv("")
        l0 = self.tex("g_tColor", vec)
        mask0 = self.tex("g_tLayer0Mask", vec, non_color=True)
        normal, rough = self.normal("g_tNormal", vec)
        geo = self.node("ShaderNodeNewGeometry", -1500)
        tan = self.node("ShaderNodeTangent", -1500)
        tan.direction_type = "UV_MAP"
        tan.uv_map = "UVMap"

        def vmath(op, a, b):
            n = self.node("ShaderNodeVectorMath", -1300)
            n.operation = op
            self.link(a, n.inputs[0])
            self.link(b, n.inputs[1])
            return n.outputs["Value" if op == "DOT_PRODUCT" else "Vector"]

        bitan = vmath("CROSS_PRODUCT", geo.outputs["Normal"], tan.outputs["Tangent"])
        view = geo.outputs["Incoming"]        # surface to camera
        vn = _math(N, L, "MAXIMUM", vmath("DOT_PRODUCT", view, geo.outputs["Normal"]), 0.05)
        su = _math(N, L, "DIVIDE", vmath("DOT_PRODUCT", view, tan.outputs["Tangent"]), vn)
        sv = _math(N, L, "DIVIDE", vmath("DOT_PRODUCT", view, bitan), vn)
        density = self.node("ShaderNodeValue", -1500)
        density.name = density.label = UV_DENSITY
        density.outputs[0].default_value = DEFAULT_UV_DENSITY * self.scale

        def shifted(offset):
            depth = abs(offset) * self.scale
            if not depth:
                return vec
            k = _math(N, L, "DIVIDE", -depth, density.outputs[0])
            comb = self.node("ShaderNodeCombineXYZ", -1100)
            self.link(_math(N, L, "MULTIPLY", su, k), comb.inputs["X"])
            # UV v runs along the bitangent, the image y axis is the same way up
            self.link(_math(N, L, "MULTIPLY", sv, k), comb.inputs["Y"])
            return vmath("ADD", vec, comb.outputs[0])

        def layer(i):
            t = self.tex(f"g_tLayer{i}Color", shifted(m.f(f"g_flLayer{i}Offset", 0.0)))
            if t is None:
                return None, None
            t.extension = "EXTEND"
            return t.outputs["Color"], t.outputs["Alpha"]

        c1, a1 = layer(1)
        c2, _a2 = layer(2)
        if c2 is None:
            c2 = (0.05, 0.05, 0.05, 1.0)
        behind = self.mix(c2, c1, a1) if c1 is not None else c2
        cover = mask0.outputs["Color"] if mask0 is not None else (1.0 if l0 is not None else 0.0)
        col = self.mix(behind, l0.outputs["Color"], cover) if l0 is not None else behind
        if isinstance(col, tuple):
            self.bsdf.inputs["Base Color"].default_value = col
            col = None
        self.apply(col, normal, None, None, m.f("g_flMetalness", 0.0))
        # glossy pane over the interior, layer 0 roughness on the frame
        self.link(self.mix(0.05, rough if rough is not None else 0.6, cover, kind="FLOAT"),
                  self.bsdf.inputs["Roughness"])
        # self lit interiors
        glow = None
        for i, c in ((1, c1), (2, c2)):
            level = m.f(f"g_flLayer{i}EmissiveLevel", 0.0)
            if level <= 0 or c is None:
                continue
            tint = m.v(f"g_vLayer{i}EmissiveTint", (1, 1, 1, 1))
            e = self.node("ShaderNodeMix", 250)
            e.data_type = "RGBA"
            e.blend_type = "MULTIPLY"
            e.inputs["Factor"].default_value = 1.0
            if isinstance(c, tuple):
                e.inputs[6].default_value = c
            else:
                self.link(c, e.inputs[6])
            e.inputs[7].default_value = (*(x * level for x in tint[:3]), 1.0)
            e = e.outputs[2]
            if i == 2 and a1 is not None:
                e = self.mix(e, (0, 0, 0, 1), a1)      # behind opaque parts of layer 1
            if glow is None:
                glow = e
            else:
                add = self.node("ShaderNodeMix", 300)
                add.data_type = "RGBA"
                add.blend_type = "ADD"
                add.inputs["Factor"].default_value = 1.0
                self.link(glow, add.inputs[6])
                self.link(e, add.inputs[7])
                glow = add.outputs[2]
        if glow is not None:
            if not isinstance(cover, float):
                glow = self.mix(glow, (0, 0, 0, 1), cover)
            self.link(glow, self.bsdf.inputs["Emission Color"])
            self.bsdf.inputs["Emission Strength"].default_value = 1.0

    def water(self):
        """csgo_water_fancy: depth dependent fog and color decay over what
        lies below, a Fresnel mirror on top (see :func:`water_fog`).

        The game reads the scene depth behind the surface; the importer
        stores the vertical depth to the bed per vertex instead
        (``WaterDepth``, :mod:`.water`), the view ray length is depth /
        cos(view angle). The body mixes a transparent layer (the bed,
        decayed and darkened by g_flUnderwaterDarkening) with the fog by the
        fog alpha. Blended instead of refracted: EEVEE cannot trace
        refraction, shallow water hardly bends the view. The mirror on top
        follows g_flReflectance and g_flFresnelExponent."""
        n, ln = self.nodes, self.links
        p = water_params(self.m)
        rough = max(0.0, 1.0 - self.m.f("g_flGlossiness", 0.95))
        b = self.bsdf.inputs
        b["Roughness"].default_value = rough
        b["Specular IOR Level"].default_value = 0.0

        # column depth along the view ray
        geo = self.node("ShaderNodeNewGeometry", -1100)
        dot = self.node("ShaderNodeVectorMath", -900)
        dot.operation = "DOT_PRODUCT"
        self.link(geo.outputs["Incoming"], dot.inputs[0])
        self.link(geo.outputs["Normal"], dot.inputs[1])
        cos = _math(n, ln, "MAXIMUM", _math(n, ln, "ABSOLUTE", dot.outputs["Value"]), WATER_MIN_COS)
        depth = self.node("ShaderNodeAttribute", -1100)
        depth.attribute_type = "GEOMETRY"
        depth.attribute_name = "WaterDepth"
        col = _math(n, ln, "DIVIDE", depth.outputs["Fac"], cos)
        col = _math(n, ln, "MINIMUM", _math(n, ln, "MULTIPLY", col, WATER_COLUMN), p["max_depth"])
        alpha = _math(n, ln, "SUBTRACT", 1.0,
                      _math(n, ln, "EXPONENT", _math(n, ln, "MULTIPLY", col, -p["strength"])))
        # per channel decay
        comb = self.node("ShaderNodeCombineColor", -300)
        for i, c in enumerate(p["decay"]):
            rate = (c - 1.0) * p["decay_strength"]
            self.link(_math(n, ln, "EXPONENT", _math(n, ln, "MULTIPLY", col, rate)), comb.inputs[i])
        decay = comb.outputs[0]
        k = min(max(p["strength"] * 0.04, 0.0), 1.0)
        fog = self.multiply_color(self.mix(decay, (1.0, 1.0, 1.0, 1.0), k), (*p["fog"], 1.0))
        # g_flWaterFogShadowStrength S: the share S of the fog is lit
        # (albedo fog x alpha), the rest is fog x 4 x the indirect light.
        # Realtime lights see fog x alpha x S; the lightmap (the indirect
        # light) fog x (alpha S + 4 (1 - S)). Without baked lighting all
        # light is direct: fog x (alpha S + 1 - S).
        s = p["shadow"]
        lit = self.scale_color(fog, _madd(n, ln, alpha, s, 0.0)) if s > 0.0 else (0.0, 0.0, 0.0, 1.0)
        plain = self.scale_color(fog, _madd(n, ln, alpha, s, 1.0 - s)) if s > 0.0 else fog
        indirect = self.scale_color(fog, _madd(n, ln, alpha, s, 4.0 * (1.0 - s)))
        for label, sock in ((baked.DIRECT_ALBEDO, lit), (baked.BAKED_ALBEDO, indirect)):
            r = self.node("ShaderNodeMix", 50)
            r.data_type = "RGBA"
            r.label = label
            r.inputs["Factor"].default_value = 0.0
            if isinstance(sock, tuple):
                r.inputs[6].default_value = sock
            else:
                self.link(sock, r.inputs[6])
            if label == baked.DIRECT_ALBEDO:
                direct = r.outputs[2]
            else:
                indirect = r.outputs[2]
        fog = plain
        b["Base Color"].default_value = (*p["fog"], 1)
        self.link(fog, b["Base Color"])
        under = self.mix((0.0, 0.0, 0.0, 1.0), decay, p["darkening"])
        body_fac = alpha
        debris = self.water_debris()
        caustics = self.water_caustics(geo, cos, depth.outputs["Fac"], debris[1] if debris else None)
        if caustics is not None:
            lit_bed = self.node("ShaderNodeVectorMath", 50)
            lit_bed.operation = "MULTIPLY"
            lit_bed.label = "Caustics"
            self.link(under, lit_bed.inputs[0])
            self.link(caustics, lit_bed.inputs[1])
            under = lit_bed.outputs[0]
        if debris is not None:
            # floating debris is an opaque, lit layer over the water
            d_col, d_weight = debris
            self.link(self.mix(fog, d_col, d_weight), b["Base Color"])
            for sock in (direct, indirect):
                node = sock.node
                self.link(d_col, node.inputs[7])
                self.link(d_weight, node.inputs["Factor"])
            body_fac = self.mix(alpha, 1.0, d_weight, "FLOAT")
        clear = self.node("ShaderNodeBsdfTransparent", 100)
        self.link(under, clear.inputs["Color"])
        body = self.node("ShaderNodeMixShader", 300)
        body.label = "Water Body"
        self.link(body_fac, body.inputs["Fac"])
        self.link(clear.outputs[0], body.inputs[1])
        self.link(self.bsdf.outputs[0], body.inputs[2])
        gloss = self.node("ShaderNodeBsdfGlossy", 300)
        gloss.inputs["Roughness"].default_value = rough
        # reflection share (VRF reflectionModulation): reflectance R (the
        # debris' own where it floats) plus (1 - R) (1 - cos)^E, x 1.5,
        # less where debris covers the water
        top = self.node("ShaderNodeMixShader", 500)
        top.label = "Water Surface"
        fresnel = _math(n, ln, "POWER", _math(n, ln, "SUBTRACT", 1.0, cos),
                        max(self.m.f("g_flFresnelExponent", 5.0), 0.0))
        refl = self.m.f("g_flReflectance", 0.2)
        if debris is not None:
            refl = self.mix(refl, self.m.f("g_flDebrisReflectance", 0.1), d_weight, "FLOAT")
        mirror = _math(n, ln, "ADD", refl, _math(n, ln, "MULTIPLY", fresnel, _math(n, ln, "SUBTRACT", 1.0, refl)))
        cover = 1.5 if debris is None else _madd(n, ln, d_weight, -1.125, 1.5)
        mirror = _math(n, ln, "MULTIPLY", mirror, cover, clamp=True)
        self.link(mirror, top.inputs["Fac"])
        self.link(body.outputs[0], top.inputs[1])
        self.link(gloss.outputs[0], top.inputs[2])
        # water volumes (closed meshes) only show their surface: the game
        # culls the back faces, their bottom lies on the bed
        hide = self.node("ShaderNodeBsdfTransparent", 500)
        culled = self.node("ShaderNodeMixShader", 700)
        culled.label = "Water Back Faces"
        self.link(geo.outputs["Backfacing"], culled.inputs["Fac"])
        self.link(top.outputs[0], culled.inputs[1])
        self.link(hide.outputs[0], culled.inputs[2])
        self.link(culled.outputs[0], self.out.inputs["Surface"])
        self.set_blended()
        if hasattr(self.mat, "use_transparent_shadow"):
            self.mat.use_transparent_shadow = True

    def water_caustics(self, geo, cos, depth, debris=None):
        """Factor of the light the waves focus onto the bed (csgo_water_fancy
        F_CAUSTICS, VRF GetCaustics) or None: no sun, no wave texture.

        As the game at time 0: the view ray reaches the bed B (depth / cos
        below the surface), the caustics are looked up at T = B + L L.z
        depth (L towards the sun; triplanar: mixed 65 % towards up). The
        wave texture distorts its own uv over three octaves (RG), then the
        heights (B) to the power falloff x sharpness x 5 are summed,
        weighted by the low / medium / high frequency weights. Factor = 1 +
        (8 sum)^2.5 x intensity x sun color x g_vCausticsTint x
        g_flCausticsStrength / 10; intensity = visibility x sat(dist / 20) x
        falloff (x L.z), falloff = sat(1 - dist / g_flCausticDepthFallOffDistance).
        The game shows caustics only where the refracted bed is bright:
        visibility = sat((bed^1.1 x g_flUnderwaterDarkening -
        g_flCausticShadowCutOff) x (2 + cutoff)); the importer stores the
        sunlit bed brightness per vertex (``WaterBedLight``). Without the
        mip bias of g_flCausticSharpness and the interactive effects map.
        Shadow rays pass unchanged."""
        m = self.m
        if self.sun is None or not m.i("F_CAUSTICS") or not m.texture("g_tWavesNormalHeight"):
            return None
        img = self.image(m.texture("g_tWavesNormalHeight"), True)
        if img is None:
            return None
        n, ln = self.nodes, self.links
        direction, sun_color = self.sun
        lx, ly, lz = direction
        if m.i("g_bUseTriplanarCaustics"):
            lx, ly, lz = (c + (u - c) * 0.65 for c, u in zip((lx, ly, lz), (0.0, 0.0, 1.0)))
        if lz <= 0.0:
            return None
        reach = math.sqrt(lx * lx + ly * ly + lz * lz) * lz

        def vec(op, a, b=None, scale=None, x=-900):
            v = self.node("ShaderNodeVectorMath", x)
            v.operation = op
            for k, val in enumerate((a, b)):
                if val is None:
                    continue
                if isinstance(val, tuple):
                    v.inputs[k].default_value = val
                else:
                    self.link(val, v.inputs[k])
            if scale is not None:
                if isinstance(scale, float):
                    v.inputs["Scale"].default_value = scale
                else:
                    self.link(scale, v.inputs["Scale"])
            return v.outputs["Vector"]

        # caustic target in Source units: surface + view ray to the bed + towards the sun
        ray = _math(n, ln, "DIVIDE", depth, cos)
        pos = vec("SCALE", geo.outputs["Position"], scale=1.0 / self.scale)
        bed = vec("ADD", pos, vec("SCALE", geo.outputs["Incoming"], scale=_math(n, ln, "MULTIPLY", ray, -1.0)))
        target = vec("ADD", bed, vec("SCALE", (lx * lz, ly * lz, 0.0), scale=depth))
        dist = _math(n, ln, "MULTIPLY", depth, reach)
        pre = _math(n, ln, "DIVIDE", dist, max(m.f("g_flCausticDepthFallOffDistance", 100.0), 1e-3))
        falloff = _math(n, ln, "SUBTRACT", 1.0, pre, clamp=True)
        # the game shows caustics where the refracted bed is bright:
        # sat((Luma(bed^1.1 x darkening) - cutoff) x (2 + cutoff))
        bed_light = self.node("ShaderNodeAttribute", -1100)
        bed_light.attribute_type = "GEOMETRY"
        bed_light.attribute_name = "WaterBedLight"
        cutoff = m.f("g_flCausticShadowCutOff", 0.0)
        dark = _math(n, ln, "MULTIPLY", _math(n, ln, "POWER", bed_light.outputs["Fac"], 1.1),
                     m.f("g_flUnderwaterDarkening", 0.6))
        visibility = _math(n, ln, "MULTIPLY", _math(n, ln, "SUBTRACT", dark, cutoff), 2.0 + cutoff, clamp=True)
        intensity = _math(n, ln, "MULTIPLY", visibility,
                          _math(n, ln, "MULTIPLY", _math(n, ln, "MULTIPLY", dist, 0.05, clamp=True), falloff))
        if not m.i("g_bUseTriplanarCaustics"):
            intensity = _math(n, ln, "MULTIPLY", intensity, min(lz, 1.0))
        base_uv = vec("SCALE", target, scale=m.f("g_flCausticUVScaleMultiple", 2.5) / CAUSTIC_TILE)

        sx, sy = m.v("g_vWaveScale", (15.0, 15.0, 0.0, 0.0))[:2]
        phase = m.f("g_flWavesPhaseOffset", 0.4)
        scales = [(max(sx, 1e-3) * phase ** i, max(sy, 1e-3) * phase ** i) for i in range(3)]

        def sample(offset, i):
            ws = scales[i]
            uv = base_uv if offset is None else vec("ADD", base_uv, offset)
            uv = vec("MULTIPLY", uv, (1.0 / ws[0], -1.0 / ws[1], 0.0))   # image rows run bottom up
            t = self.node("ShaderNodeTexImage", -450)
            t.image = img
            t.label = "g_tWavesNormalHeight"
            self.link(uv, t.inputs["Vector"])
            return t.outputs["Color"]

        # the waves distort their own uv
        distortion = m.f("g_flCausticDistortion", 0.5)
        shift = None
        spread = _math(n, ln, "ADD", pre, 0.25)
        for i, ws in enumerate(scales):
            c = sample(shift, i)
            step = vec("MULTIPLY", vec("SUBTRACT", c, (0.5, 0.5, 0.5)),
                       (0.5 * distortion * (1.0 + ws[0]), 0.5 * distortion * (1.0 + ws[1]), 0.0))
            step = vec("SCALE", step, scale=spread)
            shift = step if shift is None else vec("ADD", shift, step)

        # heights to the power of the sharpness, summed over the octaves
        sharp = m.f("g_flCausticSharpness", 0.5)
        exponent = _math(n, ln, "MULTIPLY", falloff, sharp * 5.0)
        weight = _math(n, ln, "MULTIPLY", _math(n, ln, "MULTIPLY", falloff, falloff), sharp * 2.0)
        iters = max(m.i("g_nWaveIterations", 3) - 1, 1)
        low, med = m.f("g_flLowFreqWeight", 0.5), m.f("g_flMedFreqWeight", 0.5)
        high = m.f("g_flHighFreqWeight", 0.5) * max(0.0, 1.0 - m.f("g_flGlossiness", 0.75))
        total = None
        for i in range(3):
            prog = i / iters
            a = min(max(prog * 2.0, 0.0), 1.0)
            b = min(max(prog * 2.0 - 1.0, 0.0), 1.0)
            freq = min(max((low + (med - low) * a) * (1.0 - b) + high * b, 0.1), 0.4)
            sep = self.node("ShaderNodeSeparateColor", -300)
            self.link(sample(shift, i), sep.inputs[0])
            term = _math(n, ln, "POWER", _math(n, ln, "MAXIMUM", sep.outputs["Blue"], 0.0), exponent)
            term = _math(n, ln, "MULTIPLY", _math(n, ln, "MULTIPLY", term, weight), freq)
            if total is None:
                total = term
            else:
                total = _math(n, ln, "ADD", total,
                              _math(n, ln, "MULTIPLY", term, _madd(n, ln, total, 2.0, 1.0)))
        if debris is not None:
            total = _math(n, ln, "MULTIPLY", total, _madd(n, ln, debris, -2.0, 1.0, clamp=True))
        focus = _math(n, ln, "POWER", _math(n, ln, "MULTIPLY", _math(n, ln, "MAXIMUM", total, 0.001), 8.0), 2.5)
        amount = _math(n, ln, "MULTIPLY", _math(n, ln, "MULTIPLY", focus, intensity),
                       m.f("g_flCausticsStrength", 40.0) * 0.1)
        tint = m.v("g_vCausticsTint", (0.5, 0.5, 0.5, 1.0))[:3]       # as stored, not decoded
        color = tuple(c * t for c, t in zip(sun_color, tint))
        light = self.node("ShaderNodeVectorMath", -100)
        light.operation = "MULTIPLY_ADD"
        light.inputs[0].default_value = color
        self.link(amount, light.inputs[1])
        light.inputs[2].default_value = (1.0, 1.0, 1.0)
        path = self.node("ShaderNodeLightPath", -300)
        out = self.node("ShaderNodeMix", 0)
        out.data_type = "RGBA"
        out.label = "Caustics Factor"
        self.link(path.outputs["Is Shadow Ray"], out.inputs["Factor"])
        self.link(light.outputs["Vector"], out.inputs[6])
        out.inputs[7].default_value = (1.0, 1.0, 1.0, 1.0)
        return out.outputs[2]

    def water_debris(self):
        """(color, weight) sockets of the debris floating on csgo_water_fancy
        (algae, leaves, scum), or None without a debris texture.

        As the game's shader without waves and interaction effects: the
        texture is mapped in world XY over g_flDebrisScale units, its alpha
        is the debris height. The painted amount (TEXCOORD4 blue) sets the
        visibility v = mix(g_flDebrisMin, g_flDebrisMax, paint); debris shows
        where alpha > 1 - v (edge = sat((alpha - (1 - v)) x sharpness)), held
        back where the height is below the surface (s = max(0, 1 - 2 alpha)).
        Color = texture x (0.5 + 0.5 x edge x sat(1 - 10 s)) x g_vDebrisTint,
        weight = sat(edge - s)."""
        if not self.m.texture("g_tDebris"):
            return None
        n, ln = self.nodes, self.links
        geo = self.node("ShaderNodeNewGeometry", -900)
        mp = self.node("ShaderNodeMapping", -700)
        k = 1.0 / (max(self.m.f("g_flDebrisScale", 1.0), 1e-3) * self.scale)
        mp.inputs["Scale"].default_value = (k, -k, 1.0)
        self.link(geo.outputs["Position"], mp.inputs["Vector"])
        tex = self.tex("g_tDebris", mp.outputs[0])
        if tex is None:
            return None
        tex.image.alpha_mode = "CHANNEL_PACKED"
        alpha = tex.outputs["Alpha"]
        paint = self.node("ShaderNodeAttribute", -700)
        paint.attribute_type = "GEOMETRY"
        paint.attribute_name = "BlendParams"
        sep = self.node("ShaderNodeSeparateColor", -500)
        self.link(paint.outputs["Color"], sep.inputs[0])
        lo, hi = self.m.f("g_flDebrisMin", 0.0), self.m.f("g_flDebrisMax", 1.0)
        vis = _math(n, ln, "MAXIMUM", _madd(n, ln, sep.outputs["Blue"], hi - lo, lo), 0.0)
        hidden = _math(n, ln, "SUBTRACT", 1.0, vis)
        edge = _math(n, ln, "MULTIPLY", _math(n, ln, "SUBTRACT", alpha, hidden),
                     self.m.f("g_flDebrisEdgeSharpness", 10.0), clamp=True)
        sunk = _math(n, ln, "MAXIMUM", _madd(n, ln, alpha, -2.0, 1.0), 0.0)
        weight = _math(n, ln, "SUBTRACT", edge, sunk, clamp=True)
        shown = _math(n, ln, "MULTIPLY", _madd(n, ln, sunk, -10.0, 1.0, clamp=True), edge)
        bright = _madd(n, ln, shown, 0.5, 0.5)
        tint = self.m.v("g_vDebrisTint", (0.7, 0.7, 0.7, 1.0))
        tint = tuple(wetness.srgb_to_linear(c) for c in tint[:3])
        col = self.node("ShaderNodeVectorMath", 100)
        col.operation = "MULTIPLY"
        self.link(tex.outputs["Color"], col.inputs[0])
        col.inputs[1].default_value = tint
        lit = self.node("ShaderNodeVectorMath", 150)
        lit.operation = "SCALE"
        self.link(col.outputs[0], lit.inputs[0])
        self.link(bright, lit.inputs["Scale"])
        return lit.outputs[0], weight

    def special(self, shader):
        b = self.bsdf.inputs
        if shader == "csgo_black_unlit":
            b["Base Color"].default_value = (0, 0, 0, 1)
            b["Roughness"].default_value = 1.0
            b["Specular IOR Level"].default_value = 0.0
            return
        if shader == "csgo_water_fancy":
            self.water()
            return
        self.effects()

    def effects(self):
        """Dust, smoke, clouds, fog and light cards (VRF csgo_effects): unlit,
        blended over or added to what lies behind. Opacity = color alpha x
        vertex alpha x masks x fades. Only the camera and reflections see them."""
        n, ln = self.nodes, self.links
        uvn = self.node("ShaderNodeUVMap", -900)
        uvn.uv_map = "UVMap"
        self.set_blended()
        scroll = self.m.v("g_vTexCoordScrollSpeed", (0, 0, 0, 0))[:2]
        time = None

        def moving(scale, pan):
            """UV x scale + pan x seconds (V flipped)."""
            nonlocal time
            sx, sy = scale[0] or 1.0, scale[1] or 1.0
            px, py = pan[0] + scroll[0] * sx, pan[1] + scroll[1] * sy
            mp = self.node("ShaderNodeMapping", -700)
            mp.inputs["Scale"].default_value = (sx, sy, 1.0)
            base = (0.0, 1.0 - sy, 0.0)
            if px or py:
                if time is None:
                    time = self.node("ShaderNodeGroup", -1300)
                    time.node_tree = time_group()
                move = self.node("ShaderNodeVectorMath", -900)
                move.operation = "MULTIPLY_ADD"
                ln.new(time.outputs["Seconds"], move.inputs[0])
                move.inputs[1].default_value = (px, -py, 0.0)
                move.inputs[2].default_value = base
                ln.new(move.outputs[0], mp.inputs["Location"])
            else:
                mp.inputs["Location"].default_value = base
            ln.new(uvn.outputs[0], mp.inputs["Vector"])
            return mp.outputs[0]

        c = self.tex("g_tColor", moving((1, 1), (0, 0)) if any(scroll) else uvn.outputs[0])
        paint = self.node("ShaderNodeGroup", -250)
        paint.node_tree = paint_group()
        vc = self.vertex_color("Color")
        ln.new(vc.outputs["Color"], paint.inputs["Color"])
        ln.new(vc.outputs["Alpha"], paint.inputs["Alpha"])
        info = self.node("ShaderNodeObjectInfo", -250)
        alpha = _math(n, ln, "MULTIPLY", paint.outputs["Alpha"], info.outputs["Alpha"])
        if c is not None:
            alpha = _math(n, ln, "MULTIPLY", alpha, c.outputs["Alpha"])
        for i in (1, 2, 3):
            mask = self.tex(f"g_tMask{i}", moving(self.m.v(f"g_vMask{i}Scale", (1, 1, 0, 0))[:2],
                                                  self.m.v(f"g_vMask{i}PanSpeed", (0, 0, 0, 0))[:2]), non_color=True)
            if mask is not None:
                alpha = _math(n, ln, "MULTIPLY", alpha, self.red(mask))
        alpha = _math(n, ln, "MULTIPLY", alpha, self.m.f("g_flOpacityScale", 1.0))
        alpha = _math(n, ln, "MULTIPLY", self.effect_fades(alpha), 1.0, clamp=True)
        color = self.multiply_color(self.tinted(paint.outputs["Color"]), self.linear_tint("g_vColorTint"))
        if c is not None:
            color = self.mix_multiply(c.outputs["Color"], color)
        self.unlit_surface(color, alpha, max(self.m.f("g_flColorBoost", 1.0), 0.0), bool(self.m.i("F_ADDITIVE_BLEND")))

    def unlit(self):
        """csgo_unlitgeneric and csgo_static_overlay without F_LIT: the color
        as it is, opaque, cut out, blended or added (F_BLEND_MODE 0, 2, 1, 4;
        the others see ``modulate``)."""
        n, ln, m = self.nodes, self.links, self.m
        mode = m.i("F_BLEND_MODE")
        vec = self.uv()
        c = self.tex("g_tColor", vec)
        c2 = self.tex("g_tColor2", self.uv(prefix="2")) if m.i("F_TWOTEXTURE") else None
        color = self.node("ShaderNodeRGB", -100).outputs[0]
        color.default_value = (*self.linear_tint("g_vColorTint"), 1.0)
        alpha = None
        for t in (c, c2):
            if t is not None:
                color = self.mix_multiply(color, self.texture_adjust(t.outputs["Color"], clamp=False))
                alpha = t.outputs["Alpha"] if alpha is None else _math(n, ln, "MULTIPLY", alpha, t.outputs["Alpha"])
        paint = self.painted()
        if paint is not None:
            color = self.mix_multiply(color, paint.outputs["Color"])
            alpha = paint.outputs["Alpha"] if alpha is None else _math(n, ln, "MULTIPLY", alpha, paint.outputs["Alpha"])
        color = self.tinted(color, self.tint_mask_param("g_tTintMask", vec) if m.i("F_TINT_MASK") else None)
        if alpha is not None:
            if is_overlay(m):
                alpha = self.faded(alpha)
            if mode == 2:
                alpha = _math(n, ln, "GREATER_THAN", alpha, m.f("g_flAlphaTestReference", 0.5))
            elif mode in (1, 4) or m.i("F_TRANSLUCENT"):
                self.set_blended()
                alpha = _math(n, ln, "MULTIPLY", alpha, m.f("g_flOpacityScale", 1.0), clamp=True)
            else:
                alpha = None
        elif mode == 4:
            self.set_blended()
        self.unlit_surface(color, alpha, 1.0, mode == 4)

    def unlit_surface(self, color, alpha, strength, additive=False):
        """Emission blended over or added to what lies behind. Diffuse rays
        see nothing of it: unlit surfaces do not light the map."""
        n, ln = self.nodes, self.links
        emit = self.node("ShaderNodeEmission", 400)
        emit.label = "Unlit"
        if not additive:
            # painted backdrops follow the time of day (#78), glows stay
            color = daytime.sky_color(self.tree, color, (200, -400))
        ln.new(color, emit.inputs["Color"])
        lp = self.node("ShaderNodeLightPath", 100)
        seen = _math(n, ln, "SUBTRACT", 1.0, lp.outputs["Is Diffuse Ray"])
        light = _math(n, ln, "MULTIPLY", seen, strength)
        if additive:
            if alpha is not None:
                light = _math(n, ln, "MULTIPLY", light, alpha)
            ln.new(light, emit.inputs["Strength"])
            clear = self.node("ShaderNodeBsdfTransparent", 400)
            mix = self.node("ShaderNodeAddShader", 700)
            ln.new(clear.outputs[0], mix.inputs[0])
            ln.new(emit.outputs[0], mix.inputs[1])
        else:
            ln.new(light, emit.inputs["Strength"])
            mix = emit
            if alpha is not None:
                clear = self.node("ShaderNodeBsdfTransparent", 400)
                mix = self.node("ShaderNodeMixShader", 700)
                ln.new(_math(n, ln, "MULTIPLY", alpha, seen), mix.inputs[0])
                ln.new(clear.outputs[0], mix.inputs[1])
                ln.new(emit.outputs[0], mix.inputs[2])
        ln.new(mix.outputs[0], self.out.inputs["Surface"])

    def _remap(self, value, prefix):
        """value mapped to [min, max] of a csgo_effects fade."""
        lo = self.m.f(f"{prefix}Min", 0.0)
        hi = self.m.f(f"{prefix}Max", 1.0)
        if (lo, hi) != (0.0, 1.0):
            n = self.node("ShaderNodeMapRange", -100)
            n.clamp = True
            self.link(value, n.inputs["Value"])
            n.inputs["To Min"].default_value = lo
            n.inputs["To Max"].default_value = hi
            value = n.outputs["Result"]
        return value

    def effect_fades(self, alpha):
        """Fresnel fade (edge-on cards vanish), near fade (cards vanish
        close to the camera) and depth feather (cards vanish where scene
        geometry lies just behind them) of csgo_effects. The feather casts
        a ray from the card along the view direction (Cycles; EEVEE has no
        shader ray cast and keeps the card)."""
        exp = self.m.f("g_flFresnelExponent", 0.0)
        if exp > 0.0:
            lw = self.node("ShaderNodeLayerWeight", -300)
            lw.inputs["Blend"].default_value = 0.5
            facing = _math(self.nodes, self.links, "SUBTRACT", 1.0, lw.outputs["Facing"], clamp=True)
            fres = _math(self.nodes, self.links, "POWER", facing, exp)
            fres = _math(self.nodes, self.links, "MULTIPLY", fres, self.m.f("g_flFresnelFalloff", 1.0), clamp=True)
            alpha = _math(self.nodes, self.links, "MULTIPLY", alpha, self._remap(fres, "g_flFresnel"))
        dist = self.m.f("g_flFadeDistance", 0.0)
        if dist > 0.0:
            cam = self.node("ShaderNodeCameraData", -300)
            near = _math(self.nodes, self.links, "DIVIDE", cam.outputs["View Distance"],
                         dist * self.scale, clamp=True)
            fade = self._remap(near, "g_flFade")
            fall = self.m.f("g_flFadeFalloff", 1.0)
            if fall != 1.0:
                fade = _math(self.nodes, self.links, "POWER", fade, fall)
            alpha = _math(self.nodes, self.links, "MULTIPLY", alpha, fade)
        feather = self.m.f("g_flFeatherDistance", 0.0)
        if self.m.i("F_DEPTH_FEATHER") and feather > 0.0:
            alpha = _math(self.nodes, self.links, "MULTIPLY", alpha, self.depth_feather(feather))
        return alpha

    def depth_feather(self, distance):
        """0 where geometry lies right behind the card, 1 from ``distance``
        (Source units) on or without geometry behind it. The ray starts a
        hair behind the card; hits on the card's own object (other cards of
        the same mesh) count as nothing behind: translucent cards write no
        depth in the game."""
        geo = self.node("ShaderNodeNewGeometry", -600)
        back = self.node("ShaderNodeVectorMath", -500)
        back.operation = "SCALE"
        self.link(geo.outputs["Incoming"], back.inputs[0])
        back.inputs["Scale"].default_value = -1.0
        start = self.node("ShaderNodeVectorMath", -400)
        start.operation = "MULTIPLY_ADD"
        self.link(back.outputs[0], start.inputs[0])
        start.inputs[1].default_value = (FEATHER_START * self.scale,) * 3
        self.link(geo.outputs["Position"], start.inputs[2])
        ray = self.node("ShaderNodeRaycast", -300)
        ray.label = "Depth Feather"
        self.link(start.outputs[0], ray.inputs["Position"])
        self.link(back.outputs[0], ray.inputs["Direction"])
        length = distance * self.scale
        ray.inputs["Length"].default_value = length
        near = _math(self.nodes, self.links, "DIVIDE", ray.outputs["Hit Distance"], length, clamp=True)
        other = _math(self.nodes, self.links, "SUBTRACT", ray.outputs["Is Hit"], ray.outputs["Self Hit"], clamp=True)
        missed = _math(self.nodes, self.links, "SUBTRACT", 1.0, other, clamp=True)
        value = _math(self.nodes, self.links, "MAXIMUM", near, missed)
        fall = self.m.f("g_flFeatherFalloff", 1.0)
        return value if fall == 1.0 else _math(self.nodes, self.links, "POWER", value, fall)


FEATHER_START = 0.05    # Source units behind a card where its feather ray starts


def is_overlay(m):
    """Decal drawn on top of a coplanar surface (static overlay shader or
    any shader with F_OVERLAY)."""
    return m.shader == "csgo_static_overlay" or bool(m.i("F_OVERLAY"))


def build(game, map_name, mat, vmat_path, max_size=None, images=None, scale=None, sun=None, compressed=False):
    """Fill ``mat`` (bpy Material) from the game material ``vmat_path``.

    ``compressed``: use the copies of :func:`textures.compress` where there are any.
    Returns the list of textures that could not be loaded.
    """
    if max_size is None:
        max_size = utils.texture_size()
    if vmat_path.lower().startswith("materials/tools/"):
        m = vmat.Material(vmat_path, "tools", {}, {}, {}, {})
        try:
            m.attributes = vmat.Material.from_resource(game.resource(vmat_path, map_name), vmat_path).attributes
        except FileNotFoundError:
            pass
        Builder(game, map_name, mat, m, max_size, {}).build()
        mat["cs_map_shader"] = "tools"
        return []
    try:
        m = vmat.Material.from_resource(game.resource(vmat_path, map_name), vmat_path)
    except FileNotFoundError:
        return [(vmat_path, "material not found")]
    mat["cs_map_shader"] = m.shader
    mat["cs_map_overlay"] = is_overlay(m)
    b = Builder(game, map_name, mat, m, max_size, images if images is not None else {}, scale, sun)
    b.compressed = compressed
    b.build()
    return b.missing
