# Pitfalls and known limits

## Frames and units

- Everything in the client and the helpers is in the **registry frame**: Y up, front +Z, metres; an object's origin
  is the middle of its base. `region=(xmin, xmax, zmin, zmax)` is world x and z (not y).
- The saved stage is **Z up**, in metres (Isaac's default). A stage of your own given to `to_stage(stage)` must be
  Z up too: `UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)` and `SetStageMetersPerUnit(stage, 1.0)` on a new one.
- `yaw_deg` turns about the vertical (registry Y).

## Order of the steps

- Helpers, then `settle()`, then `check(remove=True)`, then `save()`: always last, also inside Isaac Sim.
- The USD stage is built by `settle()` (physics runs on the stage's own colliders, and the rested poses are written
  back into it). Call `to_stage(stage)` only to put the scene on a stage of your own, and before `settle()`.
- `release()` after the helpers, before `settle()`.
- Render or open the file `save()` wrote; with `self_contained=True` it is in the folder `save()` names.

## Placing

- `stack` puts each item on whatever is under its footprint: columns side by side must be a few mm apart, or a top
  box overhanging the next column rests on both and the columns merge into a tower.
- `scatter` and round items: a ball or a round fruit keeps no pose through the default 15 degree push and is skipped
  ("round items roll"). Lower `min_tilt`: 3 for fruit, 2 for a smooth ball. `stack` a ball and it rolls away. To put one on
  an exact spot: `scatter(surface, [ball], region=<a few mm around it>, gap=0, min_tilt=2)`.
- The same idea has other names and values in each helper: `fill(rotations=)` "standing", "flat", "upside-down";
  `scatter(orientation=)` "any", "upright", "upside-down", "on-side"; `pour(orientation=)` "random", "upright".
- `fill` in something shallow (a drawer, a tray, a crate filled above its rim): give `height_limit`, in world y, not a
  height above the floor of the tray.
- `hang` needs a hole near one end, a gap open at the bottom or a narrowing under a wider part, and skips the rest. It
  hangs an item by whichever it finds: a fork without a hole hangs by its head, handle down. Of the styles of
  `decor/tableware/knife`, only the skeleton handle has a hole it finds.
- `rows` needs a holder square to the axes: open a fridge's door at exactly 90 degrees to fill its door bins.
- `scatter` never stacks; `fill` on a flat open surface needs `height_limit` (no rim) and usually `min_support`.
- Anything overhead, fixed or placed by an earlier call (a shelf above, a dispenser's magazine), limits `fill`,
  `scatter`, `palletize`, `pour` and `rows`; items that would not clear it are skipped, not squeezed. `stack` rests
  on placed objects and stops only under fixed ones.
- `min_support` on a cup or a glass placed rim down: it touches by its rim only, so a value made for boxes (0.4) refuses
  every one; 0.06 works on a rack and in a drawer.
- `pour` counts an item that tumbles off the holder (5 cm margin) as skipped; a holder with no lip loses some.
- Part names are generator-specific (`part="Basin"`); check `[n for n, _, _ in body.parts]` and say in the script
  which generator the names belong to. `box(lo, hi)` selects by position when names don't help.
- Placing helpers do not move fixed things; holders are positioned by the script. Release a holder (`release()`)
  only after placing its items: the helpers treat a released holder as a movable item.

## Generators

- Parameters are validated: a 422 `ParametricError` carries `issues` (which parameter, which rule). Check
  `pc.describe(slug)`: types, ranges, steps, options (some text parameters accept only some characters or cases).
- Orientation and mounting options exist on some generators (lying or standing, open or closed): read the
  parameters before assuming the default pose.
- Some generators add their own contents or accessories (items on a shelf, loads on a rack): switch them off with
  their parameters when the scene places its own. Then check that the supports are still there: on some generators
  the same parameter makes both.
- `appliances/kitchen/dishwasher-studio`, empty rack: `loaded=False` and `plateCount=11`, whose wires `slots()` needs;
  `loaded=True` with every count at 0 has none. The cutlery basket comes only with `loaded=True`: use another holder.
- A holder may lack the surface the scene needs (a level with no deck, an open frame): read `scene.shelves(holder)`
  before placing, and add a thin slab generator as a board, or, with the user's authorisation, a box (`add_box`): a
  stand-in either way, said in the script.
- An element may have no generator, or one whose look differs (material, colour range): search with `pc.objects(q=...)`
  and `pc.objects(tag=...)`, read `pc.describe`, and report what is missing as a registry gap rather than forcing a
  generator into a role it does not fit.

## Physics

- MuJoCo (outside Isaac) and PhysX (inside) give close, not identical, rested poses; GPU PhysX varies slightly from
  run to run.
- Identical objects share one prototype on the stage (`to_stage(instanceable=True)`, the default). The physics of
  each object is the same, but a large pile can come to rest differently than without instancing, as with another
  seed: piles are chaotic, and the bodies' frames differ.
- `check()` on thousands of items takes long (a 3,700-part scene: tens of minutes): its bump test runs per item.
- Colliders: one hull for an about-convex item, up to `Scene(item_parts=32)` pieces otherwise, up to
  `fixed_parts=512` per holder. A large holder with thin features (a tall rack with many decks) can be coarse at
  that budget and block placements; `colliders="fine"` keeps thin features.

## Service

- One object per request; use `pc.instances` / `pc.variations` for batches (parallel). The service rate-limits requests:
  keep `Client(parallel=...)` under about 30.
- Every object requested is made and billed, placed or not: overfill a holder with repeats from a shared pool (each
  design requested once), not with a new `variations()` call per lane or bin.
- Do not download items yourself before a helper: the helper downloads them in parallel, ahead of its loop.
- The same request gives the same object, returned from storage when asked again: repeated runs are fast.
- A first run with over a hundred all-unique objects takes minutes (each one is generated, downloaded and given its
  colliders). Draw many items from a shared pool of 10 to 20 objects ([helpers.md](helpers.md), "Variety from the
  seed").
- The API token is the user's: the client reads it from `PHYSICL_API_KEY` or the file `login` saved. A script
  never prints it and never writes it to a file.
