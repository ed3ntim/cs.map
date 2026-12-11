# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 AND MIT
# Copyright (c) 2026 ed3n
# Color matrices ported from ValveResourceFormat (MIT),
# ValveResourceFormat/Serialization/VfxEval/VfxEvalFunctions.cs and
# Renderer/Renderer/Materials/RenderMaterial.cs, see THIRD_PARTY.md.
"""Per layer texture color adjustment of csgo_environment(_blend).

The game keeps the color textures neutral and tints them at runtime: a
4x4 matrix from contrast, saturation and brightness (pivot: the average
texture color) followed by a luminance preserving tint,

    tinted = M_tint @ M_csb @ (rgb, 1)
    albedo = mix(corrected, tinted, tint mask)

with the tint mask from the height G channel (``contrast_brightness``).
``corrected`` is the plain color, or the matrix without tint when
``g_nColorCorrectionMode`` is 1. Matrices here act on column vectors.
"""

import math

import numpy as np

LUMA = np.array((0.2125, 0.7154, 0.0721))
_LUMA_N = LUMA / np.linalg.norm(LUMA)


def _translation(v):
    m = np.eye(4)
    m[3, :3] = v
    return m


def _scale(s):
    m = np.eye(4)
    m[0, 0], m[1, 1], m[2, 2] = (s, s, s) if np.isscalar(s) else s
    return m


def _axis_angle(axis, angle):
    """System.Numerics CreateFromAxisAngle (row vector convention)."""
    x, y, z = axis
    sa, ca = math.sin(angle), math.cos(angle)
    xx, yy, zz, xy, xz, yz = x * x, y * y, z * z, x * y, x * z, y * z
    m = np.eye(4)
    m[0, :3] = (xx + ca * (1 - xx), xy - ca * xy + sa * z, xz - ca * xz - sa * y)
    m[1, :3] = (xy - ca * xy - sa * z, yy + ca * (1 - yy), yz - ca * yz + sa * x)
    m[2, :3] = (xz - ca * xz + sa * y, yz - ca * yz - sa * x, zz + ca * (1 - zz))
    return m


def _luma_rotation():
    cross = np.cross(_LUMA_N, (0.0, 0.0, 1.0))
    angle = math.atan2(np.linalg.norm(cross), _LUMA_N[2])
    return _axis_angle(cross / np.linalg.norm(cross), angle)


_ROT = _luma_rotation()


def correct2(csb, offset):
    """MatrixColorCorrect2: contrast about ``offset``, brightness,
    saturation about the luminance axis. csb = (contrast, saturation,
    brightness)."""
    c, s, b = csb
    off = np.asarray(offset, np.float64)[:3]
    r = _translation(-off) @ _scale(c) @ _translation(off)
    r = r @ _scale(b) @ _scale(_LUMA_N) @ _ROT @ _scale((s, s, 1.0)) @ _ROT.T @ _scale(1.0 / _LUMA_N)
    return r.T


def tint2(rgb, strength=1.0):
    """MatrixColorTint2: chroma and luminance pulled toward ``rgb`` by its
    saturation (a grey tint changes nothing)."""
    rgb = np.asarray(rgb, np.float64)[:3]
    hi, lo = rgb.max(), rgb.min()
    sat = 0.0 if hi == 0 else (hi - lo) / hi
    lum = _scale(_LUMA_N) @ _ROT
    gray = np.append(rgb, 1.0) @ lum
    desat = 1.0 - sat
    keep = 1.0 - sat * sat * strength
    r = lum @ _translation((-gray[0], -gray[1], 0.0)) @ _scale((desat, desat, keep))
    r = r @ _translation((gray[0], gray[1], (1.0 - keep) * gray[2])) @ _ROT.T @ _scale(1.0 / _LUMA_N)
    return r.T


def layer_matrices(m, i, average=(1.0, 1.0, 1.0), neutral=False):
    """(texture adjust, texture color adjust) of layer ``i`` (1..3) as the
    game derives them from the material (RenderMaterial
    EvalCsgoEnvironmentColorMatrices). ``average``: reflectivity of the
    layer's color texture. ``neutral``: csgo_environment without a
    material reference keeps the color adjust at identity."""
    csb = (m.f(f"g_fTextureColorContrast{i}", 1.0), m.f(f"g_fTextureColorSaturation{i}", 1.0),
           m.f(f"g_fTextureColorBrightness{i}", 1.0))
    cc = correct2(csb, average)
    adjust = tint2((1.0, 1.0, 1.0)) @ cc
    if neutral:
        return adjust, np.eye(4)
    tint = m.v(f"g_vTextureColorTint{i}", (1.0, 1.0, 1.0, 1.0))
    return adjust, tint2(tint[:3]) @ cc


def texture_adjust(m, average=(1.0, 1.0, 1.0)):
    """Texture color adjust of shaders without layers (csgo_static_overlay,
    csgo_foliage: utils.slang TextureColorAdjust)."""
    csb = (m.f("g_fTextureColorContrast", 1.0), m.f("g_fTextureColorSaturation", 1.0),
           m.f("g_fTextureColorBrightness", 1.0))
    return tint2(m.v("g_vTextureColorCorrectionTint", (1.0, 1.0, 1.0, 1.0))[:3]) @ correct2(csb, average)


def is_identity(mat, eps=1e-5):
    return bool(np.allclose(mat, np.eye(4), atol=eps))


def apply(mat, rgb):
    """Reference: matrix on a color (for tests)."""
    return (mat @ np.append(np.asarray(rgb, np.float64), 1.0))[:3]


def contrast_brightness(value, contrast, brightness):
    """texturing.slang ContrastBrightness (reference)."""
    return min(max(((value - 0.5) * contrast + 0.5) * brightness, 0.0), 1.0)
