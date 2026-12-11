# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Compiled materials (``vmat_c``) and texture codec hints.

The texture compiler records how a texture was encoded in the RED2
block (``m_SpecialDependencies``), e.g. normal maps stored hemi-octahedral
with roughness in blue. :func:`texture_codec` turns these strings into a
small set of flags the node builder understands.
"""

import os

# codec flags
HEMI_OCT = "hemi_oct"            # normal in RG (hemi-octahedral), roughness in B
INVERT_GREEN = "invert_green"    # LegacySource1InvertNormals
MOD2X = "mod2x"                  # detail texture, 0.5 = neutral
YCOCG = "ycocg"                  # DXT5 YCoCg color


class Material:
    def __init__(self, path, shader, textures, floats, vectors, ints, attributes=None):
        self.path = path
        self.shader = shader            # without ".vfx"
        self.textures = textures        # {param: texture path}
        self.floats = floats
        self.vectors = vectors          # {param: [x, y, z, w]}
        self.ints = ints
        self.attributes = attributes or {}      # {name: int}, notes for the map compiler

    @classmethod
    def from_data(cls, data, path=""):
        shader = data.get("m_shaderName", "")
        if shader.endswith(".vfx"):
            shader = shader[:-4]
        return cls(
            path or data.get("m_materialName", ""), shader,
            {t["m_name"]: t.get("m_pValue") or "" for t in data.get("m_textureParams", [])},
            {t["m_name"]: float(t.get("m_flValue", 0.0)) for t in data.get("m_floatParams", [])},
            {t["m_name"]: [float(x) for x in t.get("m_value", ())] for t in data.get("m_vectorParams", [])},
            {t["m_name"]: int(t.get("m_nValue", 0)) for t in data.get("m_intParams", [])},
            {t["m_name"]: int(t.get("m_nValue", 0)) for t in data.get("m_intAttributes", [])},
        )

    @classmethod
    def from_resource(cls, res, path=""):
        return cls.from_data(res.kv("DATA"), path)

    @property
    def name(self):
        return os.path.splitext(os.path.basename(self.path))[0] or "material"

    def f(self, name, default=0.0):
        return self.floats.get(name, default)

    def v(self, name, default=(0.0, 0.0, 0.0, 0.0)):
        val = self.vectors.get(name)
        return list(val) + [0.0] * (4 - len(val)) if val is not None else list(default)

    def i(self, name, default=0):
        return self.ints.get(name, default)

    def texture(self, name):
        """Texture path of a parameter, '' for missing or engine defaults."""
        p = self.textures.get(name, "")
        return "" if not p or p.startswith("materials/default/") else p

    def default_value(self, name):
        """Constant of an engine default texture (materials/default/...)
        bound to a parameter: 0.0 for the black, 1.0 for the white, 0.5 for
        the grey ones; None when the parameter holds a real texture, is
        unset, or the default is of another kind (normal maps etc.)."""
        p = self.textures.get(name, "")
        if not p.startswith("materials/default/"):
            return None
        base = p.rsplit("/", 1)[-1].lower()
        for word, value in (("black", 0.0), ("white", 1.0), ("grey", 0.5), ("gray", 0.5)):
            if word in base:
                return value
        return None

    @property
    def is_tool(self):
        return self.path.lower().startswith("materials/tools/")

    @property
    def blocks_light(self):
        """Invisible, but casts shadows (light blockers)."""
        return bool(self.attributes.get("mapbuilder.blocklight"))


def texture_codec(res):
    """Set of codec flags from a texture resource's RED2 block."""
    flags = set()
    if not res.has("RED2"):
        return flags
    for dep in res.kv("RED2").get("m_SpecialDependencies", []) or []:
        s = dep.get("m_String", "")
        if "HemiOctIsoRoughness" in s or "HemiOctAnisoRoughness" in s:
            flags.add(HEMI_OCT)
        elif "LegacySource1InvertNormals" in s:
            flags.add(INVERT_GREEN)
        elif "Image Mod2X" in s:
            flags.add(MOD2X)
        elif "YCoCg" in s:
            flags.add(YCOCG)
    return flags
