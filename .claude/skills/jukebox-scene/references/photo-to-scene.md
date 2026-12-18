# From a photo to a scene, then its variations

A real setup (a test cell, a shelf, a station) seen in one or more photos becomes a generator-jukebox script: the closest scene
the registry can build, then any number of variations from the seed. Worked example: `examples/from_photo/`
(`from_photo/01_boxes_against_wall.py` the photo, `from_photo/02_variations.py` its variations, `from_photo/03_poured.py` the same boxes
poured or packed).

Each element is valid on its own (its generator's geometry and appearance), and the composition is valid because it
passes physics (`settle`, `check`): what syntax checking is for code, these checks are for a 3D scene.

## 1. Identify the elements

List everything in the image, in two kinds:

- **holders**: what things stand on or in (floor, wall, table, shelf, rack, tote, fridge, pegboard);
- **objects**: what is placed (boxes, cans, tools, parts).

For each: a count, rough sizes, colour and material, and how they are arranged (packed, heaped, in rows, stacked,
standing, lying, hanging). The arrangement decides the helper (step 4). Note what cannot be seen (depths, the back
of a shelf) and say in the script what was assumed.

## 2. Match each element to a generator

```python
for q in ("box", "rack", "shelf", "wall"):
    print(q, [(o.slug, o.preset_count) for o in pc.objects(q=q)])
pc.describe("containers/packaging/cardboard-box")      # parameters (ranges, options) and presets
```

Prefer a preset close to the element, then set the parameters that matter (sizes, colours, options such as
`showPallets: False`). For each element, one of:

- **match**: a generator reproduces it;
- **close**: a generator with a visible difference (say which);
- **stand-in**: something else in its place (a thin floor slab as a shelf board), named as a stand-in in the script;
  one made of boxes or of your own mesh only with the user's authorisation;
- **gap**: nothing in the registry; left out, and listed as a registry gap.

Matching works on text and sizes only: the registry has no picture of a generator or a preset, and seeing one means
generating it (`pc.instance`, a download, a render). Choose from `describe()` and `dimensions()`, keep the
candidates to the one or two they support, and judge the look once, on the rendered scene (step 6).

## 3. Fit the sizes

Take one element of known size as the scale: a standard shipping box, a table (0.75 m high), a door, a tote. Measure
the others in pixels against it, along the same depth plane, and set their parameters. Depths not visible: use usual
proportions and say so. Confirm without downloading:

```python
pc.dimensions("containers/packaging/cardboard-box", params={"length": 0.35, "width": 0.30, "height": 0.30}).size
```

## 4. Choose the placing helper

The helper reproduces the arrangement; do not imitate it with computed poses.

| In the photo | Helper |
|---|---|
| boxes in columns, one on another | `stack`, one call per box, bottom first; columns a few mm apart |
| a loose heap | `pour` |
| a tidy packed load | `fill` (on an open support: `height_limit`, `min_support`) |
| flat layers on a pallet | `palletize` |
| items spread on a table | `scatter` |
| front-facing rows on shelves | `shelves` + `rows` |
| tools on a pegboard | `hang` |

If no helper reproduces the arrangement (a box leaning against a wall, containers on rack decks), build the closest
scene with an existing helper and record the gap; do not hand-place.

## 5. Write the script

Start from `templates/scene.py` (skill) or an example. The docstring holds the element table:

```text
element                      registry generator                       size / preset / status
6 closed cardboard boxes     containers/packaging/cardboard-box       from pixel widths (middle box = 0.30 m)
metal shelving frame         industrial/equipment/storage-rack        one bay 1.5 x 0.6 m, aluminium colour
white bottom shelf           architecture/shell/floor (thin slab)     STAND-IN: the rack has no ground deck
white wall behind            architecture/shell/wall-studio           2.0 x 1.8 m, plaster
"FRAGILE" labels             none                                     GAP, left out
```

Then: constants for sizes and positions (registry frame: Y up, metres, front +Z), holders with `scene.add`, objects
with the helpers, then `settle` -> `check(remove=True)` -> `save`. Name the scene (`Scene(..., name=...)`).

## 6. Run, compare, correct

Run it from an empty folder; read each report and the check result. Render the saved stage
(`tools/stage_checks/render_stage.py STAGE.usda OUT eevee`) from about the photo's viewpoint, and put the photo and
the render side by side (`scripts/mosaic.py` in the skill). Correct sizes, positions and presets (a preset that
looks wrong costs a new generation). Fix layout errors (a column that became a tower, a box inside a wall) in the
script, never by editing the helpers' results.

`check()` tests physics only: a scene can pass it and still make no sense. In the render, check:

- scale: objects the right size next to each other and to their holder;
- orientation: what should stand is standing (bottles, cartons, glasses), unless the scene asks otherwise;
- location: objects where the request says (the right shelf, the right bin), not all in one corner;
- arrangement: no holder empty that should be full, nothing alone on a huge surface, nothing hidden under or
  behind the rest;
- holders: facing the right way (a fridge's door, a shelf's open side) and standing on something;
- look: colours and materials as asked; each stand-in acceptable as what it replaces.

What fails: fix the script and rerun; what the helpers cannot fix: report it as a gap.

## 7. Vary it

The same script, with what the setup allows to change drawn from the seed: counts, sizes within real ranges, presets,
which helper (stacked or poured), positions of holders. Keep the constraints in the script (never wider than the
shelf, under the next level, a box above centred over the one below). Then:

```sh
for s in 1 2 3 4 5 6; do python examples/from_photo/02_variations.py $s; done
```

and a mosaic: the photo, the closest reconstruction, then the variations. Every variation comes from the script and
its seed: no model call per variation.

## Checklist before showing the result

- [ ] every element of the photo is in the table: match, close, stand-in or gap;
- [ ] sizes come from a stated scale, assumptions written down;
- [ ] objects are placed by helpers only; holders positioned by the script;
- [ ] reports read: placed versus asked, skipped and why;
- [ ] `check()` result reported, with what it removed;
- [ ] the saved stage rendered, compared with the photo, and checked for common sense (step 6);
- [ ] gaps listed for the registry or the helpers.
