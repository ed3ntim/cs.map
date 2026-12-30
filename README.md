# cs.map

Blender add-on that imports Counter-Strike 2 maps straight from your own
CS2 installation: world geometry, props, materials, lighting, sky and
fog, moving props, rain and the map's sounds, the whole map or just a
part of it. No other tools needed, no game files included.

Page with the promo video: https://ed3n.gallery/apps/cs-map

Tested with Blender 5.2 on all
official maps of the current CS2 version.

![cs.map panel in the 3D Viewport sidebar](docs/ui.png)

## Features

- Map list with radar preview: all official maps of your install plus
  the Workshop maps you are subscribed to (can be switched off in the
  preferences).
- World geometry, props and entities with materials and textures
  (layer blending, tint masks, detail textures, decals, glass, foliage,
  animated dust and smoke cards).
- Lighting in two modes:
  - *Relit*: all lights of the map as Blender lights, sky and sun from
    the map, Blender computes the indirect light. Cycles gives the
    closest result indoors. For EEVEE, *Irradiance Volume* bakes the
    sky's occlusion once at import, so interiors are not too bright; it
    is off by default because shaded facades outside get too dark.
  - *Baked*: the game look. Indirect light and fully baked lamps come
    from the map's own lightmaps (props from its light probes), only the
    sun and the few realtime lamps are Blender lights. Same look in EEVEE
    and Cycles, fast to render.
- 3D skybox for maps that ship one as their own map (Workshop and some
  community maps), scaled into place around the map. Official maps have
  no separate 3D skybox in the install.
- Rain of maps that have it (Train, Ancient Night): the map's own rain
  emitters as animated streaks along roof edges and in rain volumes,
  driven by the scene time, no baking. *Weather: Off* skips it.
- *Weather: Rain* lets it rain on any map: the game's own rain drops and
  ground splashes over the open sky (roofs keep the floor below dry),
  materials the game marks as wettable (`F_WETNESS`) get wet where the
  rain reaches them. Sky and light stay as they are, so in bright sun
  the rain is faint, as in the game.
- Wet surfaces and puddles where the map paints them (Train, Ancient
  Night): darker, glossy ground with flat puddles in the low spots of
  the height maps. The scene property `cs_map_wet_drying` (0 wet,
  1 dry) dries them.
- Exposure and tone mapping from the map's post processing settings,
  distance fog as a compositor step.
- Animations: props that move in the game keep their idle animation
  (ceiling fans, flags, cloth), foliage sways in the wind, all driven by
  the scene time.
- Sounds (*Extras: Sounds*): the map's ambient sounds as speakers at the
  places the game plays them, with their volume and range, ready for
  Blender's audio mixdown.
- *Fast Viewport*: a switch for moving around smoothly in large maps.
  Viewports show a light copy with baked light, without shadows,
  reflections, fog and rain. Renders always use the full map.
- *Time of Day* (experimental, not like the game): turn the imported map
  to another hour from 0 to 24 (12 = as imported). Sun, sky, lightmaps,
  fog and painted backdrops follow; can be keyframed for a time lapse.
- Region import: drag rectangles on the radar or pick callouts such as
  "BombsiteA" and import only that part of the map, cut exactly at the
  box edges.
- Optional collision (grouped by type) and bot navigation mesh.
- Units: meters (default) or game units.

## Requirements

- Blender 5.2 (the version it is tested with).
- Counter-Strike 2 installed via Steam. Maps are read from your local
  installation; CS2 is found automatically, otherwise set its folder in
  the add-on preferences.
- Disk space for the texture cache (several GB for many maps at 2048 px).

## Installation

Download `cs_map.zip` from the latest release. In Blender: Edit >
Preferences > Get Extensions > Install from Disk, pick the zip. The panel
is in the 3D Viewport sidebar (N) under **cs.map**.

*Check for Update* in the preferences looks for a newer release on GitHub
and installs it on click. With *Allow Online Access* (*Preferences >
System*) the add-on checks once a day and shows a popup once per new
version. The texture cache is kept.

To remove the add-on: *Preferences > Add-ons > cs.map > Uninstall cs.map*
(or Blender's own *⌄ > Uninstall* next to the extension). Maps already
imported into your files and the texture cache stay as they are.

## Usage

*Library* lists the maps, *Import* holds the options in foldable sections
(Lighting, Textures, Weather, Extras, Region). Pick a map, choose the
options, press *Import Map*. The search field above the list filters by title or map id; *All / Official / Workshop*
narrows it to one source (shown when Workshop maps are subscribed).

- *Lighting* replaces the scene world and sets view transform and
  exposure; choose *Relit* or *Baked* below it. *Fog* adds the map's
  distance fog in the compositor (visible in the final render).
- *Textures* sets the resolution of textures and lightmaps: full, 1/2, 1/4
  or 1/8. Each step needs a bit more than half the texture memory of the one before. The
  geometry stays the same, the game ships no coarser one.
- *Compress Textures* (off by default) saves graphics memory, for example
  4.0 instead of 6.9 GB on Inferno at full quality. Try it when Blender
  closes while rendering. The first import of a map takes longer.
- *Weather*: *Original* keeps the map's own rain (Train, Ancient Night),
  *Off* leaves it out, *Rain* lets it rain on any map.
- *Sounds* adds the map's ambient sounds as speakers.
- *Collision* / *Nav Mesh* add wireframe helper objects that do not
  render. *3D Sky* adds the 3D skybox where the map has one; the viewport
  clip distance is raised so it is visible, set your camera's clip end
  accordingly.
- Region: *Draw on Radar* shows the radar over the viewport; drag
  rectangles on it, each becomes a region box (Backspace undoes the last,
  Tab switches the level on maps with two levels, Enter finishes).
  Alternatively *Radar* places the radar image at its world position
  with a first box to move and scale in top view (Numpad 7), *Box* adds
  one at the 3D cursor, *Callout* adds the boxes of a callout. Adding a
  box switches *Region Only* on (switch it off to import the whole map
  again). With *Region Only* the
  import keeps props touching a box and the world geometry inside the
  boxes, plus the lights that reach them.

After an import *Active Map* shows *Fast Viewport* and the *Time of Day*
switch with its hour slider.

Texture size limit, units and cache folder are in the add-on
preferences, where the cache can also be cleared.

Most maps import in 15 to 60 seconds with 1 to 3 GB of memory; the
largest (de_boulder) take up to two minutes and about 5 GB. The region
import is the lighter option.

## Game content

The add-on reads maps from your own copy of CS2 and converts textures
into a local cache. Maps, textures and other content remain property of
Valve, Workshop maps property of their authors. Do not redistribute imported maps, textures or files from the
cache. cs.map is not affiliated with or endorsed by Valve.

## Development

    python tools/build_zip.py                                   # dist/cs_map-<version>.zip
    blender -b --factory-startup --python tests/run_tests.py    # tests

Tests that need game files are skipped when CS2 is not installed. Use
Blender's own Python for the tools if no system Python is installed
(`<Blender>/<version>/python/bin/python.exe`).

## License

[PolyForm Noncommercial 1.0.0](LICENSE.md). Commercial use only with a
written agreement, see [COMMERCIAL.md](COMMERCIAL.md). Parts of the file
readers are ported from MIT-licensed projects, see
[THIRD_PARTY.md](THIRD_PARTY.md).
