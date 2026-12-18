# Physics: colliders, rest poses and checks

How generator-jukebox makes a starting scene physically stable: the colliders each object gets, how rest poses are
chosen, what `check()` tests, mass and friction, and the two physics engines. The short version is in the
[README](../README.md#physics-in-short).

The point of generator-jukebox is a starting scene that is physically stable the moment Isaac Sim or Isaac Lab loads it:
nothing inside anything, nothing falling, nothing launched at the first step, every object resting as it would on a
real table, in a real tote or on a real shelf. That holds because one geometry is used throughout: the collision
shapes the helpers place against are the ones MuJoCo or PhysX settle and check, and the ones written to the stage.

**Colliders**, the convex shapes physics collides. A visual mesh is concave (a tote, a mug, a shelf), so every model
gets its own set of colliders, computed once on this machine per model file and cached in
`assets/collision/` (per file, role and budget: the same seed again, or a fixed bench across seeds, skips the work). How they are made depends on the role the model plays in the scene, not on whether it moves:

| Role | Shapes | Why |
|---|---|---|
| Object: what a helper places (a can, a screw, an apple) | One convex hull when the object is nearly convex (its solid at least 90% of its hull: a can, a closed carton); otherwise a CoACD convex decomposition at 5 mm tolerance, at most 32 pieces (`Scene(item_parts=)`). A hull keeps at most 64 points, and the outline of every large flat face (a jar's base stays a flat base). Hung objects (`hang`): 3 mm, so a tool's hanging hole stays open | Objects move and touch each other: few, tight pieces keep the simulation fast and their outer size within about 1 mm |
| Holder: what `add()` adds (a table, a tote, a fridge, a rack) | A grid: one convex piece per 8 mm cube of each part's surface, at most 512 (`Scene(fixed_parts=)`); 6 mm with `add(..., colliders="fine")` for thin features such as a dishwasher's wires | Things rest on and in a holder: its inside (a tote's floor and walls, a shelf's top) must be where the visual surface is, and a decomposition would fill openings. The grid follows the surface closely and is faster to compute than CoACD, for about twice the pieces |

A holder keeps its holder shapes when `release()` makes it movable: a tote carried by a robot keeps its inside.

**Rest poses.** Before `scatter()` sets an object down, physics decides how it can rest: each candidate face of its hull is tried alone, the object is let go and must come to rest,
then stay put through a push it would have to tilt 15 degrees to resist (`min_tilt=`). `orientation=` keeps only the
poses with the object upright, upside down or on its side. Results are cached per model.

**`check()`.** After `settle()`, every object is tested: it fails if it still overlaps something, fell, moved far
while settling, or left what it was placed on or in; arranged objects (rows, shelves, stacks, pallet layers) must also
keep the orientation they were given. An object `fill()` placed is judged by its bin (the container, part or
compartment of that call): still inside it, it passes however far it sank into the pile; in another bin or under
its own, it fails ("left the bin it was placed in"). Then the scene is bumped (a short push in four directions) and kept as the
bump leaves it, so a bump in simulation moves nothing more; an object the bump tips over or throws out fails.
Round loose objects (an egg, an apple, a can on its side, filled or scattered) are held through the bump, gravity
only: at rest under gravity they are a fine starting scene, and any push rolls a ball. With
`remove=True` failing objects are taken out and the scene rests again: what is saved passes. `check()["calls"]`
names each helper call that lost objects (`fill #34 on fridge: kept 9 of 14, removed {"fell": 5}`) and sets that
call's `Report.kept`: a call that keeps few of what it placed is used wrongly (eggs on a tray with too few cups),
a fault to fix in that call.

**Mass and friction.** Every object that moves has the mass its USD file gives; `pc.instance(..., mass=)` or
`density=` sets another (some generators write a 1 kg placeholder, which `to_stage()` reports). Friction comes from
the models' materials (PhysX's 0.5 where a model sets none).

**Engines.** The engine is named once: `Scene(pc, engine="mujoco")` (the default, built from the USD stage) or
`Scene(pc, engine="isaac")` (PhysX on the stage itself, inside Isaac Sim). There is no fallback: `Scene()` raises at
once if the engine can't run. `engine_here()` returns `"isaac"` where Isaac Sim is installed (starting it headless if
it is not running) and `"mujoco"` elsewhere; the examples use it. The two engines give close, not identical, rested
poses for the same seed, and GPU PhysX varies slightly from run to run. `pour()` always runs its drop in MuJoCo, at
placing time. In Isaac Sim 6.2, which ships CoACD 1.0.7, run `./python.sh -m pip install 'coacd>=1.0.14'` once (with
1.0.7 each object gets one convex hull, with a warning).

**Checking in PhysX.** A scene settled in MuJoCo is used in PhysX. With Isaac Sim's python,
`python -m generator_jukebox.isaac scene.usda --headless --max-drift 0.01` opens the saved stage, runs PhysX on its
colliders for 3 s (`--seconds`), prints how far each body moved (also in `scene_isaac.json`) and exits 1 if one moved
more than 1 cm. Without `--headless` the Isaac Sim window stays open, the simulation playing.

**The options**, in one place:

| Option | Effect |
|---|---|
| `Scene(engine="mujoco" \| "isaac")` | the physics `settle()` and `check()` run on: MuJoCo, or PhysX inside Isaac Sim (`engine_here()` picks) |
| `Scene(item_parts=32, fixed_parts=512)` | the most colliders an object / a holder gets |
| `add(..., colliders="auto" \| "fine" \| "item")` | a holder's colliders: the 8 mm grid, a 6 mm grid for thin features, or an object's (for something nothing goes in) |
| `scatter(..., min_tilt=15, orientation="any")` | the push a rest pose must withstand, and which poses are kept (`"upright"`, `"upside-down"`, `"on-side"`) |
| `pc.instance(..., mass=, density=)` | an object's mass in simulation, instead of its file's |
| `scene.release([...])` | holders movable after placing, keeping their holder colliders |
| `scene.check(remove=True)` | failing objects taken out, the scene rested again |

**All of it at work.** The letter-cups scene opened in Isaac Sim with a Franka
([examples/robots/franka_letter_cups.py](../examples/robots/franka_letter_cups.py)): the arm lifts cup C. The cup was
released after `fill()`, so it is a rigid body with its model's mass; its holder colliders keep its inside, so the
letters (object colliders, 1200 kg/m³) ride up in it; the cups around it, settled and checked, do not move.

<p align="center"><a href="videos/franka_lifts_cup.mp4"><img src="images/franka_lifts_cup.gif" alt="A Franka lifts cup C of the letter-cups scene in Isaac Sim; the letters stay in the cup (click for the video)" width="640"></a></p>
