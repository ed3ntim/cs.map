# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Build the installable zip: dist/cs_map-<version>.zip

The zip holds a single top-level folder ``cs_map/`` with source code,
manifest, LICENSE.md, COMMERCIAL.md and THIRD_PARTY.md (no tests, tools
or repo docs). That layout installs both as an extension and as a legacy
add-on. It never contains game files: maps are read from the user's own
CS2 install.

    python tools/build_zip.py
"""

import os
import re
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "cs_map")
DIST = os.path.join(ROOT, "dist")

EXCLUDE_DIRS = {"__pycache__", ".pytest_cache"}
EXCLUDE_EXT = {".pyc", ".pyo", ".blend1", ".orig", ".bak"}
# Never ship converted or raw game assets.
FORBIDDEN_EXT = {".vpk", ".vtex_c", ".vmdl_c", ".vmat_c", ".dds", ".png", ".jpg", ".tga", ".glb", ".exr"}
LICENSE_FILES = ("LICENSE.md", "COMMERCIAL.md", "THIRD_PARTY.md")


def version():
    with open(os.path.join(PKG, "blender_manifest.toml"), encoding="utf-8") as fh:
        m = re.search(r'^version\s*=\s*"([^"]+)"', fh.read(), re.M)
    if not m:
        raise SystemExit("version not found in blender_manifest.toml")
    return m.group(1)


def blender_min():
    with open(os.path.join(PKG, "blender_manifest.toml"), encoding="utf-8") as fh:
        m = re.search(r'^blender_version_min\s*=\s*"([^"]+)"', fh.read(), re.M)
    return m.group(1) if m else "?"


def main():
    os.makedirs(DIST, exist_ok=True)
    out = os.path.join(DIST, f"cs_map-{version()}.zip")
    count = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for name in LICENSE_FILES:
            zf.write(os.path.join(ROOT, name), f"cs_map/{name}")
        for folder, dirs, files in os.walk(PKG):
            dirs[:] = sorted(d for d in dirs if d not in EXCLUDE_DIRS)
            for name in sorted(files):
                ext = os.path.splitext(name)[1].lower()
                if ext in EXCLUDE_EXT:
                    continue
                if ext in FORBIDDEN_EXT:
                    raise SystemExit(f"refusing to package asset file {os.path.join(folder, name)}")
                path = os.path.join(folder, name)
                zf.write(path, os.path.relpath(path, ROOT).replace(os.sep, "/"))
                count += 1
    print(f"{out}: {count + len(LICENSE_FILES)} files, {os.path.getsize(out) / 1024:.0f} KiB")
    return out


if __name__ == "__main__":
    main()
