# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""CS2 installation: locate the game, list maps, read game files.

No Blender dependency. File lookup order for a map: the map's own VPK
first (``maps/<map>.vpk``), then the community addon VPK of the map if
there is one (``../csgo_community_addons/<map>/<map>_dir.vpk``, models
and materials of community maps), then ``pak01_dir.vpk``, last the
engine's ``../core/pak01_dir.vpk`` (dev and solid color materials).

Workshop maps (``steamapps/workshop/content/730/<id>/``) come as one
addon VPK with the map inside (``maps/<name>.vpk``), read in place; the
addon takes the place of the community addon VPK in the lookup order.
"""

import os
import re
import sys

from .source2 import keyvalues
from .source2.resource import Resource
from .source2.vpk import VPK, VPKError

GAME_SUBDIR = os.path.join("steamapps", "common", "Counter-Strike Global Offensive", "game", "csgo")

# Map VPKs that are not playable maps.
NON_MAP_MARKERS = ("_vanity", "workshop_preview", "graphics_settings", "lobby_mapveto")

UNITS_TO_METERS = 0.0254  # 1 Source unit = 1 inch

# Inner map VPKs of Workshop addons that are no playable map.
WORKSHOP_SKIP = re.compile(r"(skybox|3dsky|_sky$)", re.I)


def steam_roots():
    roots = []
    if sys.platform == "win32":
        try:
            import winreg
            for hive, key in ((winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam"),
                              (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Valve\Steam")):
                try:
                    with winreg.OpenKey(hive, key) as k:
                        for value in ("SteamPath", "InstallPath"):
                            try:
                                roots.append(winreg.QueryValueEx(k, value)[0])
                            except OSError:
                                pass
                except OSError:
                    pass
        except ImportError:
            pass
        roots += [r"C:\Program Files (x86)\Steam", r"C:\Program Files\Steam"]
    else:
        home = os.path.expanduser("~")
        roots += [os.path.join(home, ".steam", "steam"), os.path.join(home, ".local", "share", "Steam"),
                  os.path.join(home, "Library", "Application Support", "Steam")]
    out = []
    for r in roots:
        r = os.path.normpath(r) if r else ""
        if r and os.path.isdir(r) and r not in out:
            out.append(r)
    return out


def _libraries(steam):
    libs = [steam]
    vdf = os.path.join(steam, "steamapps", "libraryfolders.vdf")
    if os.path.isfile(vdf):
        with open(vdf, encoding="utf-8", errors="replace") as fh:
            libs += [p.replace("\\\\", "\\") for p in re.findall(r'"path"\s+"([^"]+)"', fh.read())]
    return libs


def is_game_dir(path):
    return bool(path) and os.path.isfile(os.path.join(path, "pak01_dir.vpk")) and \
        os.path.isdir(os.path.join(path, "maps"))


def find_cs2(explicit=""):
    """Path to ``game/csgo`` or '' if CS2 is not found.

    ``explicit`` may point to ``game/csgo`` itself or to the
    ``Counter-Strike Global Offensive`` folder.
    """
    candidates = []
    if explicit:
        candidates += [explicit, os.path.join(explicit, "game", "csgo")]
    else:
        for steam in steam_roots():
            for lib in _libraries(steam):
                candidates.append(os.path.join(lib, GAME_SUBDIR))
    for c in candidates:
        if is_game_dir(c):
            return os.path.normpath(c)
    return ""


def list_maps(game_dir):
    """Names of the playable maps (``de_dust2``, ...), sorted."""
    folder = os.path.join(game_dir, "maps")
    if not os.path.isdir(folder):
        return []
    out = []
    for f in os.listdir(folder):
        if f.lower().endswith(".vpk") and not any(m in f.lower() for m in NON_MAP_MARKERS):
            out.append(f[:-4])
    return sorted(out)


def variant_title(name, title, names):
    """``Ancient`` -> ``Ancient (Night)`` for ``de_ancient_night`` when
    ``de_ancient`` exists too and the title does not name the variant."""
    for other in names:
        if other != name and name.startswith(other + "_"):
            suffix = name[len(other) + 1:].replace("_", " ").title()
            if suffix.lower() not in title.lower():
                return f"{title} ({suffix})"
    return title


def workshop_dir(game_dir):
    """``steamapps/workshop/content/730`` next to the CS2 install."""
    steamapps = os.path.normpath(os.path.join(game_dir, "..", "..", "..", ".."))
    return os.path.join(steamapps, "workshop", "content", "730")


class WorkshopMap:
    __slots__ = ("name", "item", "addon", "title", "siblings")

    def __init__(self, name, item, addon, title, siblings):
        self.name = name          # map name, e.g. "aim_botz"
        self.item = item          # Workshop item id
        self.addon = addon        # path of the addon VPK
        self.title = title        # Workshop title from publish_data.txt
        self.siblings = siblings  # number of maps in the same item


def _addon_vpk_path(folder, item):
    for name in (f"{item}_dir.vpk", f"{item}.vpk"):
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            return path
    return ""


def scan_workshop(folder, skip=()):
    """{map name: WorkshopMap} of the CS2 Workshop items in ``folder``.
    Old CS:GO items (``*_legacy.bin``), skybox maps and names in ``skip``
    are left out; with the same name twice the first item wins."""
    out = {}
    if not os.path.isdir(folder):
        return out
    for item in sorted(os.listdir(folder)):
        path = _addon_vpk_path(os.path.join(folder, item), item)
        if not path:
            continue
        try:
            addon = VPK(path)
        except (OSError, VPKError):
            continue
        title = ""
        meta = os.path.join(folder, item, "publish_data.txt")
        if os.path.isfile(meta):
            with open(meta, encoding="utf-8", errors="replace") as fh:
                m = re.search(r'"title"\s+"([^"]*)"', fh.read())
            title = m.group(1).strip() if m else ""
        names = []
        for inner in addon.files("maps/", ".vpk"):
            name = inner[len("maps/"):-len(".vpk")]
            if "/" in name or WORKSHOP_SKIP.search(name) or name in skip or name in out:
                continue
            try:
                loc = addon.locate(inner)
                if loc is None or f"maps/{name}/world.vwrld_c" not in VPK(loc[0], base=loc[1]):
                    continue
            except (OSError, VPKError):
                continue
            names.append(name)
        addon.close()
        for name in names:
            out[name] = WorkshopMap(name, item, path, title, len(names))
    return out


class Overview:
    """Radar transform from ``resource/overviews/<map>.txt``.

    ``pos_x``/``pos_y`` is the world position of the radar's upper left
    corner, ``scale`` world units per radar pixel (at 1024 px).
    """

    def __init__(self, data):
        self.pos_x = float(data.get("pos_x", 0))
        self.pos_y = float(data.get("pos_y", 0))
        self.scale = float(data.get("scale", 1)) or 1.0
        self.sections = []  # (name, altitude_min, altitude_max) for multi-level maps
        for name, sec in (data.get("verticalsections") or {}).items():
            if isinstance(sec, dict):
                try:
                    self.sections.append((name, float(sec.get("AltitudeMin", -1e9)),
                                          float(sec.get("AltitudeMax", 1e9))))
                except ValueError:
                    pass

    def radar_to_world(self, px, py, size=1024):
        f = 1024.0 / size
        return self.pos_x + px * f * self.scale, self.pos_y - py * f * self.scale

    def world_to_radar(self, x, y, size=1024):
        f = size / 1024.0
        return (x - self.pos_x) / self.scale * f, (self.pos_y - y) / self.scale * f


class Game:
    """Open CS2 install. Keeps VPK handles open until :meth:`close`."""

    def __init__(self, game_dir, workshop=False):
        if not is_game_dir(game_dir):
            raise FileNotFoundError(f"not a CS2 game folder: {game_dir}")
        self.dir = game_dir
        self._pak = None
        self._core = False      # not opened yet; None when there is no core VPK
        self._maps = {}
        self._addons = {}
        self._titles = None
        self.workshop_enabled = workshop
        self._workshop = None

    @property
    def pak(self):
        if self._pak is None:
            self._pak = VPK(os.path.join(self.dir, "pak01_dir.vpk"))
        return self._pak

    @property
    def core(self):
        if self._core is False:
            path = os.path.join(os.path.dirname(self.dir), "core", "pak01_dir.vpk")
            self._core = VPK(path) if os.path.isfile(path) else None
        return self._core

    def map_vpk(self, name):
        if name not in self._maps:
            path = os.path.join(self.dir, "maps", name + ".vpk")
            vpk = None
            if os.path.isfile(path):
                vpk = VPK(path)
            else:
                ws = self.workshop.get(name)
                if ws is not None:
                    with VPK(ws.addon) as addon:
                        loc = addon.locate(f"maps/{name}.vpk")
                    vpk = VPK(loc[0], base=loc[1]) if loc else None
            self._maps[name] = vpk
        return self._maps[name]

    def addon_vpk(self, name):
        """Community or Workshop addon VPK of a map (own models, materials) or None."""
        if name not in self._addons:
            path = os.path.join(os.path.dirname(self.dir), "csgo_community_addons", name, name + "_dir.vpk")
            if not os.path.isfile(path):
                ws = self.workshop_map(name)
                path = ws.addon if ws else ""
            self._addons[name] = VPK(path) if path else None
        return self._addons[name]

    @property
    def workshop(self):
        """{name: WorkshopMap}, scanned once; empty when switched off."""
        if self._workshop is None:
            self._workshop = {}
            if self.workshop_enabled:
                self._workshop = scan_workshop(workshop_dir(self.dir), set(list_maps(self.dir)))
        return self._workshop

    def workshop_map(self, name):
        """WorkshopMap of a map name, None for official maps."""
        if os.path.isfile(os.path.join(self.dir, "maps", name + ".vpk")):
            return None
        return self.workshop.get(name)

    def maps(self):
        return sorted(set(list_maps(self.dir)) | set(self.workshop))

    def map_size(self, name):
        """Size of the map VPK in bytes (0 if unknown)."""
        v = self.map_vpk(name)
        if v is None:
            return 0
        if v.base:
            ws = self.workshop_map(name)
            try:
                return VPK(ws.addon).size(f"maps/{name}.vpk")
            except (OSError, VPKError, KeyError):
                return 0
        return os.path.getsize(v.path)

    def skybox_map(self, parent, target):
        """Name of the 3D skybox map ``target`` (``maps/<path>.vmap`` from
        the parent's ``skybox_reference``) if it is shipped as its own
        map: compiled next to the source path under the maps folder
        (official maps: ``maps/prefabs/<map>/<name>.vpk``, the name is
        then the path below ``maps/``), in the maps folder or inside the
        parent's community or Workshop addon. None otherwise."""
        target = str(target).replace("\\", "/").lower()
        rel = os.path.splitext(target[5:] if target.startswith("maps/") else target)[0]
        if "/" in rel and rel != parent and os.path.isfile(os.path.join(self.dir, "maps", *rel.split("/")) + ".vpk"):
            return rel
        name = os.path.basename(rel)
        if not name or name == parent:
            return None
        if os.path.isfile(os.path.join(self.dir, "maps", name + ".vpk")):
            return name
        addon = self.addon_vpk(parent)
        inner = f"maps/{name}.vpk"
        if addon is None or inner not in addon:
            return None
        if self._maps.get(name) is None:
            loc = addon.locate(inner)
            if loc is None:
                return None
            self._maps[name] = VPK(loc[0], base=loc[1])
            self._addons[name] = addon
        return name

    def origin(self, path, map_name=""):
        """'' when ``path`` comes from the shared game files, else the map
        name: files of map and addon VPKs are cached per map, two Workshop
        maps may hold different files under the same path."""
        if map_name:
            for v in (self.map_vpk(map_name), self.addon_vpk(map_name)):
                if v is not None and path in v:
                    return map_name
        return ""

    # -- files ------------------------------------------------------------

    def _archives(self, map_name):
        if map_name:
            for v in (self.map_vpk(map_name), self.addon_vpk(map_name)):
                if v is not None:
                    yield v
        yield self.pak
        if self.core is not None:
            yield self.core

    def exists(self, path, map_name=""):
        return any(path in a for a in self._archives(map_name))

    def read(self, path, map_name=""):
        for a in self._archives(map_name):
            if path in a:
                return a.read(path)
        raise FileNotFoundError(path)

    def resource(self, path, map_name=""):
        """Compiled resource; ``path`` with or without the ``_c`` suffix."""
        if not path.endswith("_c"):
            path += "_c"
        return Resource(self.read(path, map_name), path)

    # -- map metadata -----------------------------------------------------

    def map_title(self, name):
        """English display name ("Dust II") or a name derived from the file."""
        if self._titles is None:
            self._titles = {}
            try:
                text = keyvalues.decode(self.pak.read("resource/csgo_english.txt"))
                for key, value in re.findall(r'"SFUI_Map_(\w+)"\s+"([^"]*)"', text):
                    self._titles.setdefault(key.lower(), value)
            except (FileNotFoundError, OSError):
                pass
        ws = self.workshop_map(name)
        if ws is not None and ws.title:
            if ws.siblings == 1:
                return ws.title
            return name if ws.title.lower() == name.lower() else f"{ws.title}: {name}"
        title = self._titles.get(name.lower())
        if not title:
            base = name.split("_", 1)[1] if "_" in name else name
            title = base.replace("_", " ").title()
        return variant_title(name, title, self.maps())

    def overview(self, name):
        path = f"resource/overviews/{name}.txt"
        try:
            data = keyvalues.parse(self.read(path, name))
        except (FileNotFoundError, keyvalues.KeyValuesError):
            return None
        block = data.get(name) or next((v for v in data.values() if isinstance(v, dict)), None)
        return Overview(block) if block else None

    def radar_paths(self, name):
        """[(level, path)] of the radar images, upper level first."""
        out = []
        for level, suffix in (("main", "_radar_psd"), ("lower", "_lower_radar_psd")):
            p = f"panorama/images/overheadmaps/{name}{suffix}.vtex_c"
            if self.exists(p, name):
                out.append((level, p))
        return out

    def close(self):
        if self._pak is not None:
            self._pak.close()
            self._pak = None
        if self._core:
            self._core.close()
        self._core = False
        for cache in (self._maps, self._addons):
            for v in cache.values():
                if v is not None:
                    v.close()      # an addon shared by a map and its skybox closes twice: harmless
            cache.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
