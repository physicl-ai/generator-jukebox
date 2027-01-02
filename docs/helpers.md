# Placing helpers: which one, and how

Every helper takes a **holder** (a `Body` from `scene.add`, `add_box`, `add_boxes` or `add_file`) and the objects to
place (`Instance`s from the client), decides where they go from the holder's geometry, and returns a `Report`
(`placed`, `skipped`, `notes`). Exact signatures: [api.md](api.md).

## The shape of every script

```python
import sys
from generator_jukebox import Client, engine_here, show_logs
from generator_jukebox.place import Scene

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1
show_logs(file=True)                                  # progress on screen, the whole run in <script>.log.jsonl
pc = Client()                                         # the token: PHYSICL_API_KEY, or the file `login` saved
scene = Scene(pc, engine=engine_here(), seed=SEED, name="groceries on a table")

# 1. holders: fixed things, positioned by the script (registry frame: Y up, metres)
table = scene.add(pc.instance("furniture/tables/tables", params={"length": 1.4, "width": 0.8, "height": 0.75}))
# 2. objects: requested from the registry, not downloaded by hand
cans = pc.variations("containers/packaging/can", 6, seed=SEED)
# 3. a helper places them and returns a Report
report = scene.scatter(table, cans, region=(-0.6, 0.6, -0.3, 0.3), orientation="upright")
print(report.placed, report.skipped, report.notes)    # notes: why each skipped object was skipped
# 4. always this ending, in this order
scene.settle()                                        # rests the scene; builds the USD stage
check = scene.check(remove=True)                      # {"ok", "passed": [...], "failed": {name: reason}, ...}
scene.save(f"my_scene_s{SEED}.usda")                  # last: the stage, and my_scene_s<SEED>.scene.json next to it
if len(check["passed"]) < 6:
    sys.exit(f"{len(check['passed'])} of 6 kept")
```

- Slugs, presets and parameter names are never guessed: `pc.objects(q="can")` finds generators, `pc.describe(slug)`
  gives the parameters (type, range, options) and presets, `pc.dimensions(slug, ...)` a size without a download.
- `engine_here()` is `"isaac"` (PhysX) with Isaac Sim's python, `"mujoco"` elsewhere; `Scene()` raises if the engine
  cannot run.
- The same script with the same seed gives the same scene.

## Choose by the arrangement you want

| The arrangement | Helper | Not this one, because |
|---|---|---|
| Loose items packed into a container until full (groceries in a tote, screws in a bin, cutlery in a drawer) | `fill` | `scatter` never stacks; `pour` is messier |
| Items on the levels of a holder with several (a rack's tiers, a table's lower shelf, a cabinet's shelves, a tilted display deck) | `fill` (every level by default; `level=` picks some) | `scatter` stays on the top layer |
| A loose heap made by falling (parcels tipped onto a shelf, a handful of fasteners) | `pour` | `fill` packs tidily, lowest spot first |
| Items spread apart on a flat surface (a table for picking) | `scatter` | `fill` on a flat surface piles them together |
| Front-facing rows on a shelf (fridge, supermarket shelf) | `rows` (with `shelves`) | `fill` ignores facing and lanes |
| A column, one item on another (plates, bowls, boxes) | `stack` | `palletize` reorders by size |
| One object at an exact spot and direction (a table setting: a fork left of its plate, handle towards the seat) | `stack` with one item, `at=`, `yaw_deg=` | `scatter` chooses the spot and the direction itself |
| A pallet load in flat layers | `palletize` | `stack` builds one column |
| Upright in the gaps of a wire rack (dishwasher plates) | `slots` | `fill` lays them flat |
| On hooks of a vertical board (tools on a pegboard) | `hang` (then `hang_check`) | nothing else places on a vertical face |

## Combining helpers

Most real arrangements take several calls, not one. Each call sees what is already placed and rests its items on
it, so build the scene in the order a person would: one call per layer or per part of the holder.

1. Holders and supports (`add`, `add_box`).
2. The items that go first in real life: big, heavy or flat ones at the bottom, tools on the wall.
3. The rest, on and around them.
4. Void fill or small items in the gaps, last.

| The arrangement | Calls, in order | Source |
|---|---|---|
| A packed shipping box | `fill(box, flat_items, rotations="flat", min_support=0.4)` for books and flat boxes on the floor; `fill(box, products, height_limit=rim)`; `fill(box, void_fill, height_limit=rim + 0.02, stop_after_misses=10)` | tested on one scene, no example yet |
| A packed grocery tote (full to its rim, tall items standing out of it) | `fill(tote, [tallest], rotations="standing")` on the floor against a wall; `fill(tote, filler, height_limit=floor + layer)` (layer: the tallest compact filler item + 1 cm); `fill(tote, tall, rotations="standing", height_limit=rim + 0.3)`; `fill(tote, filler, height_limit=rim)` around them, which holds them up; `fill(tote, produce, height_limit=rim + 0.12)`. Filler: about 3 times what fits | `3_composing/03_packed_tote.py` |
| A stocked fridge | on each glass shelf from `shelves(fridge, part=glass)`: `stack` a column of boxes, `stack` one item on it at the same spot, then `rows` around it; `rows` on each door bin; `fill` in each drawer (`part=`) | `2_helpers/09_stack_scatter_rows_fridge.py` |
| A workbench | `hang` tools on the back wall; `scatter` on the worktop (`part=top`); `scatter` on the shelf (`part=shelf`) | `2_helpers/10_hang_workbench.py` |
| A dishwasher | `slots` for plates in the lower rack; `fill(..., rotations="upside-down")` for glasses on the upper rack | `2_helpers/08_slots_dishwasher.py` |
| A drawer organiser | `compartments` once; one `fill(..., region=compartment)` per kind | `2_helpers/07_compartments_drawer.py` |
| A storage pod | one `fill(pod, items, part=bin_parts, height_limit=bin_ceiling)` per bin | `4_scenes/01_goods_to_person.py` |

- **Aim each call with `level=`, `part=` or `region=`.** On a container, `scatter` uses the holder's highest surface (an open
  box's flap tips) unless `part=box(...)` selects the floor (below).
- **Flat items: `fill(..., rotations="flat")`.** Without it, `fill` keeps items as made, turned about the vertical
  (only long items, at least 1.8 times longer than wide, are also tried lying), so a book stands on end. With it,
  items lie on their largest face, packed from a wall: side by side while the floor has room, then on the ones
  already there (`min_support=0.4` keeps them off a corner).
- **A skipped item is not passed on.** `Report.skipped` is a count and `Report.notes` says why. Place a skipped item
  with another call, or leave it out and report it.

## Holders: adding and positioning fixed things

- `scene.add(instance, position=(x, y, z), yaw_deg=..., name=...)`: the object's origin (the middle of its base) goes
  to `position`, in the registry frame (Y up, metres). To stand a holder on a table, `y` is the table's height (plus
  1 mm); to stand a tote on a deck, the deck's height from `scene.shelves(rack)`.
- `scene.add_box(size, position)`: a plain box (a counter, a slab), `position` its centre.
- An agent asks the user before making anything with `add_box` or `add_boxes`: registry generators first.
- `scene.add_boxes(tray_boxes((0.40, 0.05, 0.32), columns=4), position=..., name="organiser")`: an object made of
  boxes (a cutlery tray), exact colliders.
- `scene.add_file(path, position=..., up="auto", units="auto")`: the user's own GLB, glTF, USD, OBJ, STL or PLY.
- `add(..., colliders="fine")` for thin features that must keep their shape (a wire rack's wires).
- Placing a holder is scene layout, done by the script; placing the items is the helpers' job.

## Holders with several levels: `level=`

`shelves(holder)` lists every level a holder has: each deck, tier, shelf and top, with its height `y`, its extent,
its `clear` height up to what is over it, and `rise` for a tilted deck. `fill` fills all of them by default: its top
layer and every level under it with room (a table's lower shelf, a rack's tiers, a cabinet's shelves), the items
shared by floor area, each level under what is over it, held in by its walls and dividers, across its gaps (slats,
wires), on its slope. The report says what went on each level. `level=` chooses:

```python
scene.fill(rack, bread)                                   # every level, shared by floor area
scene.fill(table, produce, level="top")                   # the top layer only
scene.fill(table, crates, level="bottom")                 # the lowest level: a table's lower shelf
scene.fill(rack, bread, level=[0, 1])                     # by position, lowest first (-1: the top)
scene.fill(rack, bread, level=lambda s: s["y"] < 1.0)     # by a rule on what shelves() gives
scene.fill(rack, bread, spread="in turn")                 # the lowest level first, what does not fit passed up
```

- Different items on different levels: one call each, with its `level=`.
- Choose levels by position, height or clear height, never by the generator's part names: `shelves()` reads the
  geometry.
- `scatter`, `stack`, `pour` and `compartments` work on the top layer unless `level=` names one ("top", "bottom", a
  position, a level from `shelves()`); `rows(holder, lanes, shelf)` takes a level from `shelves()`.
- With `part=` or `region=`, `fill` works where they aim, unless `level=` names levels.
- No hand-made slab (`part=box(...)` at a shelf's height) for a level `shelves()` found: it misses a tilted deck's
  slope, the dividers and what is over the level.

## Turned holders: the holder's frame

A holder can stand turned any way about the vertical (`add(..., yaw_deg=30)`, a table askew, a rack against an angled
wall). Every helper works in the holder's own frame: the scene's x/z turned with the holder about its origin. So a
holder gets the same placement, relative to it, at any turn, and:

- `region=` (`scatter`, `pour`) and `at=` (`stack`) are in the holder's frame: at 0 degrees the scene's own x/z,
  turned with the holder otherwise. The same numbers place on the same part of the holder at any turn.
- `stack(yaw_deg=)` turns an item from the holder's own axes.
- `shelves()` gives each level's extent along the holder's sides; `rows()` lays lanes from the holder's front (its
  own +Z), `slots()` and `palletize()` along its sides, `hang()` on its board's face.
- A tilted holder (turned about a horizontal axis) is refused: helpers work on a level holder.

```python
table = scene.add(table_instance, position=(1.0, 0.0, 0.5), yaw_deg=25)   # any table from the registry
scene.scatter(table, items, region=(0.7, 1.3, 0.3, 0.7))           # about the table's middle, along its sides
```

## Selecting part of a holder: `part=`

Every helper (and `shelves`, `compartments`) takes `part=` to work on one part of a holder:

| Form | Example | Use |
|---|---|---|
| name prefix | `part="Basin"` | parts whose node name starts with it |
| predicate | `part=lambda n: n.startswith(("Liner", "GlassShelfPanel", "Wire"))` | several kinds of part (a fridge's interior) |
| indices | `part=scene.tallest(dw, "Welded coated-wire basket")` | a part chosen by a rule (the lower basket) |
| region | `part=box((-0.3, 0.0, -0.2), (0.3, 0.4, 0.2))` | by where it is, in the holder's own frame, when names don't help |

Part names come from the generator (`[n for n, _, _ in body.parts]` lists them). A name-based `part=` depends on that
generator's naming: say so in the script.

## Recipes (from `examples/`)

**Fill a container** (`2_helpers/02_fill_tote.py`, `2_helpers/03_fill_shipping_box.py`):

```python
tote = scene.add(pc.instance("containers/packaging/tote", preset="yellow-inbound-tote", seed=SEED))
scene.fill(tote, groceries)                 # each where it rests lowest, on the floor or on what is there
scene.fill(box, bottles + smalls, min_support=0.4, height_limit=rim)   # mixed shapes; boxes on flat tops only
```

`fill` options: `max_items`, `stop_after_misses` (stop early when items stop fitting), `rotations="standing"` (long
axis up: cutlery in a basket), `"upside-down"` (glasses on a rack) or `"flat"` (on the largest face: books, flat
boxes), `height_limit` (world y) for an open support with no rim (a pallet, a wire rack) or a holder shallower than
what it holds (eggs in a door's egg tray: `height_limit=tray_floor + 0.07`), with `inset` (keep inside its outline) and `min_support` (share of the footprint resting on something: 0.4 for boxes and flat items),
`region` (one compartment from `compartments()`: a drawer's pocket, a produce table's bin, level or raked), heaped
to a level top set from its own floor and walls: `heap="neat"`, `"piled"` (the default) or `"overpiled"`, or a
number of item heights. Ask for more items than it holds: `check(remove=True)` takes away what does not stay (on a
raked six-bin table: about 1%, 3% and 15% of what was placed).

**A packed container, in layers** (`3_composing/03_packed_tote.py`): a grocery tote full to its rim, with tall
items standing out of it, takes five `fill()` calls, in the order a person packs:

```python
scene.fill(tote, [baguette], rotations="standing", height_limit=rim + 0.4)   # the tallest first, on the floor
scene.fill(tote, filler, height_limit=floor + layer)                         # one low layer: cans, jars, boxes
scene.fill(tote, tall, rotations="standing", height_limit=rim + 0.3)        # cereal box, cartons, jars, on it
scene.fill(tote, filler, height_limit=rim)                                   # around them, up to the rim
scene.fill(tote, produce, height_limit=rim + 0.12)                           # on top
```

`filler` is about 3 times what fits (`[rng.choice(pool) for _ in range(90)]`): the filler around the tall items is
what holds them up, and too little leaves them to fall in `settle()`. Stood on the filler, the tallest item falls:
it goes first, on the floor. `layer` comes from the filler's own sizes, never typed: the tallest compact item (a
can, about 11-12 cm; `o.dimensions.size[1]`) plus 1 cm. Under the cans' height almost none go in, and the tall items
stand on nothing that holds them. Known limit: it leans against a wall, at times out over the rim.

**Part of a holder** (`2_helpers/08_slots_dishwasher.py`, `2_helpers/09_stack_scatter_rows_fridge.py`):
`scene.fill(fridge, produce, part=lambda n: "-drawer_0_0_" in n)`: one crisper drawer, not the whole fridge.

**Compartments** (`2_helpers/07_compartments_drawer.py`):

```python
tray = scene.add_boxes(tray_boxes((0.40, 0.05, 0.32), columns=4), position=centre, name="organiser")
for compartment, pieces in zip(scene.compartments(tray), kinds):   # left to right
    scene.fill(tray, pieces, region=compartment)
```

**Rows on shelves** (`2_helpers/09_stack_scatter_rows_fridge.py`): glass shelves, and door bins too (a door bin has no back wall: the door is its
back, so it is a shelf with a lip for `rows()`, not a container for `fill()`).

```python
glass = lambda n: re.search(r"-(shelf_\d+_full_glass|liner_top)", n) is not None
for shelf in scene.shelves(fridge, part=glass):           # {"y", "x": (lo, hi), "z": (lo, hi), "clear", "lip"};
                                                          # clear is math.inf on an open top (nothing of the holder above)
    scene.rows(fridge, lanes, shelf)                       # lanes = [[item, item, ...], [...]], front to back
```

**Scatter on a table** (`2_helpers/01_scatter_distractors.py`): regions are `(xmin, xmax, zmin, zmax)` in world x/z.

```python
scene.scatter(table, [bowl], region=(0.12, 0.30, -0.15, 0.15))
scene.scatter(table, [apple] + distractors, region=(-0.38, 0.05, -0.22, 0.22), gap=0.04)
```

**Stacks** (`2_helpers/05_stack.py`, `from_photo/01_boxes_against_wall.py`): `scene.stack(counter, plates, at=(-0.27, 0.0))`.
Tall drinks in layers: `scene.stack(counter, [tray], at=...)`, then `scene.fill(scene.placed()[-1], drinks, height_limit=...)`
(world height, over the tray's rim), again for the next tray, which rests on the drinks below.
One object at an exact spot, turned: `scene.stack(table, [fork], at=(x, z), yaw_deg=180)` (about the vertical, from
as made, the same turn as `add(yaw_deg=)`; the turned footprint is centred on `at`). Which way a generator's object
points as made is not in `describe()`: place one, look at the render, then set the angle.
Each item rests on whatever is under its footprint at `at`: columns side by side must stay apart, or an overhanging
box rests on the next column too.

**Pallet** (`2_helpers/06_palletize.py`): `scene.palletize(pallet, boxes, height_limit=1.2)`.

**Dishwasher** (`2_helpers/08_slots_dishwasher.py`): plates in the lower rack's slots, glasses upside down on the upper rack.

```python
dw = scene.add(pc.instance("appliances/kitchen/dishwasher-studio", ...), colliders="fine")
lower = scene.tallest(dw, "Welded coated-wire basket")
scene.slots(dw, plates, part=lower)
top = dw.mesh(upper)[0][:, 1].max()
scene.fill(dw, glasses, part=upper, rotations="upside-down", height_limit=top + 0.20, inset=0.02, min_support=0.06)
```

**Pegboard** (`2_helpers/10_hang_workbench.py`): `report = scene.hang(bench, tools, style="tidy")` (or `"loose"`).
Items without a hole, an open gap or a head to hang by are skipped with the reason in `report.notes`. After
`settle()`, `check()` tests hung tools like everything else; `scene.hang_check()` says only which stayed on their
hooks.

**Poured heap** (`2_helpers/04_pour_bin.py`, `from_photo/03_poured.py`): `scene.pour(tote, parts, batch=8)`. Physics runs
during placing (MuJoCo); an item that ends off the holder is skipped. `spread` makes a tighter pile, `orientation=
"upright"` keeps items as made, `jostle` shakes each batch so balanced items fall.

**Bins of a storage pod** (`4_scenes/01_goods_to_person.py`): `scene.fill(pod, items, part=bin_parts,
height_limit=bin_ceiling, inset=0.01)`, one call per bin; the script finds each bin's floor and the parts standing
on it from the pod's part names (generator-specific).

**Containers on shelves** (a rack of totes): no helper places containers on shelves yet. A script can add each tote
as a holder at a deck height from `scene.shelves(rack)` (scene layout), then `scene.fill(tote, items)`; report it as
a gap when the layout needs more than fixed positions.

## Physics and checks

- The order: helpers, then `settle()`, `check(remove=True)`, `save()`. The USD stage is built by `settle()`;
  `to_stage(stage)` is only for putting the scene on a stage of your own, before `settle()`.
- `settle()` rests everything under gravity; `shake=` (m/s²) adds a trip (a robot carrying a pod, a cart): items
  slide, lean and tip as they would.
- `check(remove=True)` fails and removes items that overlap, fell, moved far, turned (arranged items only) or left
  their holder. Loose items (fill, scatter, pour) may turn; round items may roll about their axis. The scene is then
  bumped once and kept as the bump leaves it (shaken down): items the bump tips over or throws out fail ("after a
  bump: ..."), and a second, undone bump lists what still moves in `check["unsettled"]`. Removing never happens
  because of the bump alone: only failures are removed, then the scene rests again. Thresholds are arguments
  (`max_overlap`, `max_drop`, `max_move`, `max_turn`, `push`, ...): change them only for a reason stated in the
  script.
- Report what `check` removed: `check["failed"]` maps each item to its reason. Many failures of one kind point to a
  placement problem to fix, not to thresholds to loosen.
- Holders something outside the scene will move (a cup a robot picks up, a tote on a conveyor, a pallet a forklift
  takes): the helpers place against still holders, so place first, then `scene.release([cups...])`, then `settle()`
  and `check()` again. The saved scene has those holders as movable rigid bodies, and `check()` reports in
  `check["holders"]` whether each stayed put and kept its items. Without `release()`, every holder stays fixed in
  the saved scene, as before.
- Mass: every object that moves (placed, or a released holder) has the mass its USD file gives it (the registry
  computes one per object). To set another, give it when requesting the object: `pc.instance(..., mass=2.5)` (kg,
  a known weight) or `density=1100` (kg/m³ of its material; on `variations()` each object's mass then follows its
  size). A warning names each file giving exactly 1 kg, a placeholder some generators still write.

## Variety from the seed

- `pc.variations(slug, n, seed=SEED)`: n different objects around the defaults (±8%); `preset=`, `jitter=` (above 0,
  at most 0.5), `vary=` (only some keys), `kind="seed-only"` (the generator's own variation), `kind="random"` (anywhere in the limits).
- The exact preset, no variation: `pc.instance(slug, preset=..., jitter=0)`. n copies of it:
  `[pc.instance(slug, preset=..., jitter=0)] * n` (`variations(jitter=0)` is refused: 422).
- `pc.instances([(slug, {...}), ...], on_error="reseed")`: a mixed list in one parallel call. `on_error="reseed"`: an
  object with no valid variation at its seed is made with another, derived from it, and the log says which; without
  it, that one object stops the script. Wrong parameters stop it either way.
- **Many objects: a shared pool, not all unique.** Every distinct object costs a request to the service (0.3 s to
  about 15 s the first time), a download, and its colliders and resting poses computed here; the same `Instance`
  placed again costs nothing more. For fruit on plates, parts in bins or products on shelves, request a pool of 10
  to 20 distinct objects once, then draw each holder's items from it:

  ```python
  pool = pc.instances([(slug, {"preset": p, "seed": SEED + i}) for i, (slug, p) in enumerate(KINDS)],   # 15 objects
                      on_error="reseed")
  for plate in plates:
      scene.fill(plate, rng.choices(pool, k=20))                                                         # 80 placed
  ```

  Over a hundred all-unique objects take minutes on a first run; ask for them only when the request needs every
  object different.
- Vary at three levels: what is placed (families, designs, counts, how full), how (which helper), and the holders
  (preset, size, settings, colours, where they stand). The seed decides what is there, not only its size.
- Draw all of it from `random.Random(SEED)` in the script; `Scene(pc, seed=SEED)`
  seeds the helpers' own choices. The same seed gives the same scene.
