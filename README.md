# Generator Jukebox

**Physicl's Generator Python SDK: one piece of code, endless sim-ready 3D objects, placed in physically valid
scenes for Isaac Sim and Isaac Lab.**

Maintained by [Physicl](https://www.physicl.ai) · Built on [Physicl Generator](https://generator.physicl.ai) ·
[Get access](#getting-access-and-support)

Generator Jukebox builds ready-to-simulate starting scenes for robot manipulation research:

- **Objects.** Every object comes from Physicl Generator's growing catalogue of parametric models: for example
  groceries, tableware, tools, fasteners, totes, shelving and furniture. Pick a preset or vary its parameters to get as
  many distinct objects as you need. Every object comes with named parts, PBR materials and physics, and exports to
  USD for simulation and training.
- **Placement.** Scene-level helpers put objects where you want them: for example fill a tote, scatter on a table,
  stock a shelf, hang on a pegboard, stack or palletize.
- **Physics.** Every object is settled under gravity and checked to stay put, so nothing overlaps, falls or is
  launched when the simulation starts. Colliders, masses and friction are all set.
- **Output.** One self-contained USD file that opens as is in Isaac Sim and Isaac Lab.
- **Reproducible.** Every scene is seeded: the same script and seed always rebuild the same scene, and one script plus
  a range of seeds gives you a whole family of variations.

```python
from generator_jukebox import Client
from generator_jukebox.place import Scene

pc = Client()                      # the Physicl Generator client (reads your saved token)
scene = Scene(pc, seed=7)
table = scene.add(pc.instance("furniture/tables/tables", params={"length": 1.4, "width": 0.8}))
cans = [c for preset in ("beverage-330ml-citrus", "beverage-500ml-energy", "food-400g-tomato", "food-800g-beans")
        for c in pc.variations("containers/packaging/can", 2, preset=preset)]   # 2 variations around each preset
items = cans + pc.variations("containers/packaging/jar", 4)
scene.scatter(table, items, region=(-0.6, 0.6, -0.3, 0.3), orientation="upright")
scene.settle()
scene.check(remove=True)
scene.save("groceries_s7.usda")
```

<p align="center"><img src="docs/images/readme_snippet.jpg" alt="The snippet&#x27;s scene: 8 cans and 4 jars, upright on a table, settled and checked (Blender render of groceries_s7.usda)" width="720"></p>

The package is `generator-jukebox` on pip and `generator_jukebox` in Python. Settling and checking run on MuJoCo
(macOS, Linux) or on Isaac Sim's PhysX.

**Contents:** [Key terms](#key-terms) · [Getting access and support](#getting-access-and-support) ·
[Get started](#get-started) · [Documentation](#documentation) · [Objects](#objects-parametric-models) ·
[Scenes](#scenes-scene) · [Physics](#physics-in-short) · [Output](#the-output-one-usd-scene-file) ·
[Logs](#logs) · [Mini-scenes app](#viewing-a-scene-in-the-mini-scenes-app) · [Examples](#examples) ·
[From a photo](#from-a-photo-to-a-scene) · [With a robot](#with-a-robot-isaac-sim) ·
[Claude Code skill](#claude-code-skill) · [Licence](#licence)

## Key terms

| Term | Meaning |
|---|---|
| **Physicl Generator** | Physicl's service and web app of parametric 3D models. This package is its Python SDK. |
| **Parametric model** | A 3D object defined by code, with named parameters (dimensions, shape details, colours, label text, options). Also called a *generator*. Each one has a **slug**, its ID, such as `containers/packaging/can`. |
| **Catalogue** | All the parametric models available to you. Called the *registry* in the code and the API reference. |
| **Preset** | A named, realistic set of parameter values for a model, such as `food-400g-tomato`. |
| **Instance** | One object made from a model: one set of parameter values plus a seed, delivered as a GLB or USD file. |
| **Variation** | An instance whose parameters are drawn around a preset or the model's defaults. `variations()` makes many at once. |
| **Seed** | A number that fixes every random choice: the same script and seed give the same scene. |
| **Holder** | Something objects go on or in: a table, a tote, a shelf, a fridge, a pegboard. Added with `scene.add()`, which returns a `Body`. It stays fixed unless you release it. |
| **Object** | What a placing helper puts on or in a holder: a can, a plate, a screw. |
| **Placing helper** | A `Scene` method that arranges objects in or on a holder, for example `fill`, `scatter` or `stack`. |
| **Collider** | The simplified convex shapes physics uses for collisions, separate from the visual mesh. |
| **Settle** | Run physics under gravity until every object comes to rest. |
| **Check** | Test every object after settling: no overlap, did not fall or move away, stays put after a small bump. Failing objects can be removed. |
| **Stage** | A USD scene file (`.usda` or `.usdc`): the output of every script. |

## Getting access and support

Generator Jukebox calls the Physicl Generator service, so you need a Physicl account and an API token. To get access,
or for any question, [talk to Physicl](https://www.physicl.ai/talk-to-sales).

## Get started

Coding agents (Claude Code, Codex, Cursor…): read [AGENTS.md](AGENTS.md) before running anything here. Do steps 1
to 3, then ask the user which scene to build; step 4 is for a person.

<!-- onboarding: copied from docs/onboarding.md by tools/build_docs.py -->
Requirements:

- **Python 3.11.** 3.10 and 3.12 also run the package, but without the renderer: Blender's `bpy` ships for 3.11 only.
  Isaac Sim's own Python is 3.11 too.
- **A physics engine** to settle and check scenes: MuJoCo (the `[mujoco]` extra, on macOS and Linux) or Isaac Sim's
  own Python (the `[isaac]` extra, see [setup.md](docs/setup.md)).
- **A Physicl API token** (step 2). No account yet? [Talk to Physicl](https://www.physicl.ai/talk-to-sales).

1. **Install** into a new environment; every later command uses its `python`.

   ```sh
   git clone https://github.com/physicl-ai/generator-jukebox.git && cd generator-jukebox
   python3.11 -m venv .venv && source .venv/bin/activate    # or a conda env; Isaac Sim: its own python.sh
   python -m pip install -e '.[mujoco,render]'              # Isaac Sim: '.[isaac]'
   ```

   The `render` extra installs Blender's `bpy` (several hundred MB). Install it with the package: step 4 uses it to
   render a picture of every scene you build.

2. **Token.** Create one in the Physicl Generator app, https://generator.physicl.ai/api-keys. Then
   `python -m generator_jukebox.login`: it reads the token without echo, checks it with the service and saves it to
   `~/.config/physicl/token`, readable by you only (`--logout` deletes it).

   `Client()` takes the first of: `Client(api_key=...)`; the environment variable `PHYSICL_API_KEY` (for CI, clusters,
   containers); the saved file (elsewhere with `PHYSICL_TOKEN_PATH`, or under `$XDG_CONFIG_HOME/physicl/`). No `.env`
   file is read. The service is `https://api.generator.physicl.ai/v1/jukebox` unless `base_url=` or
   `PHYSICL_API_URL` names another.
3. **Check.** `python -m generator_jukebox.doctor` checks the packages (engine, CoACD, the renderer), the token and
   the service, and prints `ready`, or the first thing to fix, and where the token came from (never its value).
   `--json` for agents, `--offline` to skip the service.
4. **A scene and its picture.** From a new, empty folder outside the clone (`CLONE` is the clone's path):

   ```sh
   python CLONE/examples/1_basics/01_first_scene.py                                   # [SEED], 42 by default
   python CLONE/tools/stage_checks/render_stage.py first_scene_s42.usda first_scene eevee
   ```

   The first line makes a table and 16 grocery variations (cartons, cans, jars) placed upright, rested and checked,
   saved as `first_scene_s42.usda` plus a `.scene.json`; about 30 s on an empty cache. The second writes
   `first_scene_3q.png`, `first_scene_front.png`, `first_scene_top.png` and `first_scene_down.png`. Look at them: `check()` tests physics
   only, the picture shows whether the scene makes sense. No scene is finished before its picture has been looked at.
5. **Your scene.** Describe it and write its script from the closest example ([helpers.md](docs/helpers.md)), or ask a
   coding agent for it: "a tote of groceries on a table", "a fridge with stocked shelves", "a workbench with tools
   on its board", or a photo of a setup to rebuild.
<!-- /onboarding -->

## Documentation

In `docs/`: [setup](docs/setup.md) (install, token, examples, errors, logs), [API reference](docs/api.md)
(every call, generated from the code), [placing helpers](docs/helpers.md) (which one, and how),
[physics](docs/physics.md) (colliders, rest poses, checks, engines), [from a photo to a
scene](docs/photo-to-scene.md), [pitfalls](docs/pitfalls.md), [checking and viewing a saved stage](docs/stage-tools.md).
With Claude Code, the skill in `.claude/skills/jukebox-scene/` uses the same pages; see [Claude Code skill](#claude-code-skill).

## Objects: parametric models

Every object is an instance of a parametric model: a generator with named parameters (dimensions, shape details,
colours, label text, options) and presets, realistic configurations of those parameters (`food-400g-tomato`,
`beverage-500ml-energy`). An instance is one set of values plus a seed, made by the service as a GLB or a USD file
(the USD carries the object's mass where its model defines one).

**Find models.** By family, free text, tag or usage:

```python
from generator_jukebox import Client, format_families

pc = Client()
print(format_families(pc.families()))          # family -> sub-family -> models
pc.objects(q="tote")                           # also category=, tag=, usage= ("Groceries", "Tabletop", ...)
```

**Read a model.** `describe()` gives each parameter (type, unit, range, options, default) and each preset's values,
so a script can choose models and presets from the catalogue rather than hard-coding them
([examples/1_basics/03_from_the_catalogue.py](examples/1_basics/03_from_the_catalogue.py)):

```python
can = pc.describe("containers/packaging/can")
[p["name"] for p in can["presets"]]            # ['beverage-330ml-citrus', 'beverage-500ml-energy', 'food-400g-tomato', ...]
pc.dimensions("containers/packaging/can", preset="food-800g-beans").size   # metres, before anything is made
```

**Make objects.** One with `instance()`, a set with `variations()`. Without explicit `params`, each object is the
model's defaults or a preset, with every continuous parameter drawn within ±`jitter` (default 8%) of its value;
colours, options and counts are kept. On `instance()`, `jitter=0` gives the preset exactly; `variations()` needs a
jitter above 0 (at most 0.5).

```python
slug = "containers/packaging/can"
pc.instance(slug, preset="food-400g-tomato", seed=3)              # one object
pc.instance(slug, params={"height": 0.16, "diameter": 0.053})    # exact values, on the defaults
pc.variations(slug, 6, preset="food-400g-tomato", seed=42)        # 6 around a preset
pc.variations(slug, 6, vary={"height": (0.09, 0.17)}, seed=42)    # only these parameters drawn
pc.variations(slug, kind="list", items=[{"preset": "food-400g-tomato"}, {"preset": "food-800g-beans"}])   # one per entry
pc.variations(slug, 6, kind="random", seed=42)                    # anywhere within the limits: valid, not always realistic
pc.instances([(slug, {"preset": "food-400g-tomato"}), ("containers/packaging/jar", {})])   # many models, in parallel
```

<p align="center"><img src="docs/images/readme_variations.jpg" alt="What each line above makes, in order and at the same scale (Blender renders of the GLBs)" width="720"></p>

Objects come as GLB files by default; pass `format="usd"` to get USD instead. Inside a `Scene`, everything you place
is downloaded for you. Outside a scene, `instance.download("assets")` downloads the file and returns its local path.

**Reproducible and cached.** The same request (model version, parameters, seed, format) always gives the same object:
a scene script with a seed rebuilds the same scene. The service stores each object and returns the stored file when it
is asked for again (no generation, no usage counted); downloads are cached locally by content hash.

## Scenes: `Scene`

A scene is holders, the things objects go on or in (a table, a tote, a shelf, a fridge, a pegboard), and objects
put there by placing helpers. Every placement is made against the colliders physics will use, so nothing
starts inside anything. Then three steps, always in this order:

1. `settle()` rests everything under gravity, on MuJoCo or, inside Isaac Sim, on PhysX;
2. `check(remove=True)` tests every object (no overlap, still where it was placed, still in place after a bump) and
   takes out those that fail;
3. `save()` writes one USD stage, Z up, metres, with colliders and masses, placed objects as rigid bodies: it
   loads as it is in Isaac Sim and Isaac Lab.

```python
from generator_jukebox import Client
from generator_jukebox.place import Scene

pc = Client()
scene = Scene(pc, seed=3)                       # MuJoCo; Scene(..., engine="isaac") inside Isaac Sim
table = scene.add(pc.instance("furniture/tables/tables", params={"length": 1.4, "width": 0.8, "height": 0.75}))
tote = scene.add(pc.instance("containers/packaging/tote", preset="yellow-inbound-tote"), position=(0.35, 0.75, 0))
scene.fill(tote, pc.variations("containers/packaging/can", 24, preset="food-400g-tomato", seed=3))
scene.scatter(table, pc.variations("containers/packaging/jar", 5, seed=3), region=(-0.65, 0.0, -0.35, 0.35),
              orientation="upright")
scene.settle()
report = scene.check(remove=True)               # report["passed"], report["failed"]: name -> reason
scene.save("table_and_tote.usda")
```

<p align="center"><img src="docs/images/readme_scene.jpg" alt="The scene above: 24 cans filled into a tote standing on the table, 5 jars scattered upright beside it (Blender render of table_and_tote.usda)" width="720"></p>

Positions are in the catalogue's frame: Y up, metres, an object's origin at the middle of its base (the saved stage is
Z up). Holders come from the catalogue (`add`, with `position=` and `yaw_deg=`), from your own files (`add_file`: GLB,
glTF, USD, OBJ, STL, PLY) or as plain boxes (`add_box`, `add_boxes`). They are static unless released: a holder
something will move (a cup to pick up, a tote on a conveyor) is freed with `scene.release([...])` after placing.

### Placing helpers

<p align="center"><img src="docs/images/placing_helpers.svg" alt="The placing helpers at a glance" width="900"></p>

Each takes a holder (the `Body` that `add` returned) and the objects to place, and returns a report: how many were
placed, and why the others were skipped.

| Helper | Puts objects | Typical scene |
|---|---|---|
| `fill(container, items, part=, region=, rotations=)` | computed: packed into a container or onto an open support, each where it rests lowest, layer by layer | groceries in a tote, screws in a bin, cutlery in a drawer (`rotations="standing"`), books lying flat in a box (`rotations="flat"`) |
| `pour(holder, items, region=, drop_height=, batch=)` | simulated: dropped from above and tumbled by physics into a loose heap, any pose | parcels tipped onto a shelf, a handful of fasteners |
| `scatter(surface, items, region=)` | spread on a flat surface, apart, random turn | objects on a table for picking |
| `rows(container, lanes, shelf)` | front-facing rows on a shelf or an open top, lane by lane | a fridge shelf, a supermarket shelf, a counter |
| `stack(surface, items, at=(x, z), yaw_deg=0)` | one on top of the other at a spot; one item: an exact spot and direction | plates, bowls, a column of boxes |
| `palletize(pallet, boxes, height_limit=)` | flat layers, biggest first, as a palletizing robot | a pallet load |
| `slots(rack, items)` | upright in the gaps of a wire rack | plates in a dishwasher basket |
| `hang(board, items, style=)` | on hooks of a vertical board | tools on a pegboard |

Helpers to find where to place: `shelves(container)` (the horizontal supports inside a container, with their extent
and clearance), `compartments(container)` (the pockets of a tray or crate), `tallest(body, prefix)` (a part by name).
Every helper keeps items out of fixed things and out of objects already placed by any call, and clear of anything
overhead (a shelf above, a dispenser's magazine, a box an earlier call put there).

### Combining your own layout with the helpers

The helpers place objects on and in holders; where the holders go can be plain Python. In
[examples/3_composing/01_letter_cups.py](examples/3_composing/01_letter_cups.py), the script sets 26 cups on two arcs in front of a robot's place,
`fill()` packs each cup with its letter in eight finishes, and `release()` frees the cups so a robot can lift them:

```python
cups = [scene.add(pc.instance("decor/tableware/mug", params=CUP), position=p)        # your layout: two arcs
        for p in arc_positions()]
for ch, cup in zip(string.ascii_lowercase, cups):
    letters = pc.instances([("decor/wall/magnetic-letter", {"preset": f, "params": {**LETTER, "character": ch}})
                            for f in FINISHES])                                          # one glyph, 8 finishes
    scene.fill(cup, letters)                                                             # generator-jukebox packs the cup
scene.release(cups)                                                                      # cups movable from now on
scene.settle(); scene.check(remove=True)                                                 # letters and cups tested
```

<p align="center"><img src="docs/images/readme_letter_cups.jpg" alt="26 cups set on two arcs by the script, each filled by fill() with one letter in eight finishes (Blender render of letter_cups_s1.usda)" width="560"></p>

## Physics, in short

The point of generator-jukebox is a starting scene that is physically stable the moment Isaac Sim or Isaac Lab loads it:
nothing inside anything, nothing falling, nothing launched at the first step. That holds because one geometry is used
throughout: the collision shapes the helpers place against are the ones the physics engine settles and checks, and the
ones written to the saved file.

- **Colliders.** Every model gets its own simplified collision shapes, computed once on your machine and cached.
  Objects get a few tight convex pieces; holders get a finer grid that keeps their inside (a tote's floor and walls)
  where the visual surface is.
- **Rest poses.** Before `scatter()` sets an object down, physics tests which ways it can rest stably;
  `orientation="upright"` and similar keep only some of them.
- **`check()`.** After `settle()`, every object is tested (overlap, fall, drift, a small bump in four directions).
  With `remove=True`, failing objects are taken out and the scene rests again: what is saved passes.
- **Mass and friction** come from each model's materials and file; `pc.instance(..., mass=)` or `density=` overrides
  the mass.
- **Engines.** `Scene(pc, engine="mujoco")` (the default) or `Scene(pc, engine="isaac")` (PhysX, inside Isaac Sim).
  `engine_here()` picks the one available; there is no silent fallback.

The details, every option and how to re-check a saved scene in PhysX: [docs/physics.md](docs/physics.md).

**All of it at work.** The letter-cups scene opened in Isaac Sim with a Franka
([examples/robots/franka_letter_cups.py](examples/robots/franka_letter_cups.py)): the arm lifts cup C, the letters
ride up in it, and the cups around it, settled and checked, do not move.

<p align="center"><a href="docs/videos/franka_lifts_cup.mp4"><img src="docs/images/franka_lifts_cup.gif" alt="A Franka lifts cup C of the letter-cups scene in Isaac Sim; the letters stay in the cup (click for the video)" width="640"></a></p>

## The output: one USD scene file

`scene.save("my_scene.usda")` is the last step of every script and its one result: the starting scene, as a USD stage
that Isaac Sim opens and Isaac Lab references as it is. The file is the same whether the script ran in plain Python
on MuJoCo or inside Isaac Sim on PhysX.

The stage is Z up, in metres, with a default prim `/World`. For the scene of "Scenes" above:

```text
/physicsScene                         UsdPhysics scene
/World/Setup
    Ground                            invisible static slab, its top at z = 0
    Fixed/tables, Fixed/tote          holders: rigid body switched off (static), until release()
    Placed/can_2 ... jar_4            objects: rigid bodies, at the pose they settled in
        SteelCanBody_1, ...           the model's visual meshes and materials (a reference to its USD file)
        PhysicsMaterials/steel, ...   friction and restitution per material
        collision_parts/hull_0000     the colliders: invisible guide meshes, bound to their part's physics material
```

- Each object's mass is on its prim: the model's own, or `mass=` / `density=` from the script. A released holder is a
  rigid body like an object, and keeps its holder colliders.
- The visual meshes do not collide; only `collision_parts` do, the same shapes the helpers placed against and
  `settle()` / `check()` simulated.
- `.usda` is text, `.usdc` or `.usd` binary (smaller, faster to load).

**Moving the file.** By default, the stage points to the downloaded model files by absolute path, so it only works on
the machine that made it. To share it, use `save(..., self_contained=True)`: the model files are copied into an
`assets/` folder next to the stage and the references become relative. That folder can then go to another machine,
to S3 or into an Isaac Lab job.

**Also written.** Next to the stage, `my_scene.scene.json`: the same scene by model and parameters, for Physicl
Generator's mini-scenes editor (see "Viewing a scene in the mini-scenes app").

## Logs

The package is silent until the script turns logging on, with one line before the first call:

```python
from generator_jukebox import show_logs
show_logs(file=True)
```

The screen then gets one line per step (objects fetched, each helper's count of placed and skipped objects, settle,
check, save), and every object `check()` removes is a `WARNING` with its name and the reason. The file,
`<script>.log.jsonl`, keeps everything down to `DEBUG`, one JSON object per line, so a batch of runs can be read back
by script. Logs never contain the API key or download links.

A sample run, how to read it and every logging option: [docs/setup.md](docs/setup.md#logs).

## Viewing a scene in the mini-scenes app

Physicl Generator's mini-scenes editor shows a saved scene in the browser, with no Isaac Sim: each object is
rebuilt from its model and parameters at the pose it settled in, and can be inspected, moved or changed there.

`save()` writes the file it needs, `my_scene.scene.json` next to the stage. To open it:

1. go to https://generator.physicl.ai/mini-scenes, sign in, open any mini-scene;
2. **File > Import JSON…**, pick `my_scene.scene.json`.

The scene from [Scenes](#scenes-scene) (table, tote of 24 cans, 5 jars), imported:

<p align="center"><img src="docs/images/readme_miniscenes.jpg" alt="The table-and-tote scene imported into the mini-scenes app: 31 objects rebuilt from their models, scene check OK" width="800"></p>

The scene.json describes objects by model, parameters and pose (Y up, metres), so it is small and needs no assets.
It holds only what the app can rebuild: plain boxes (`add_box`, `add_boxes`, the hooks `hang` adds) and your own files
(`add_file`) have no model, so they stay on the USD stage only; `save()` returns them in `"left_out"`.

To hand someone the scene and its stage together, `scene.to_app("my_scene")` writes one folder that moves as is: the
scene.json, a `manifest.json` (what the folder holds, where it came from, what was left out), the stage, and the model
files it references.

## Examples

Each example is a complete script: objects, placing, `settle`, `check`, `save`. They are numbered in the order they
introduce concepts; each one's docstring says what it introduces and which example it builds on. Run them from an
empty folder: `python examples/1_basics/01_first_scene.py [SEED]` (another seed, another scene). Every script runs
on PhysX when started with Isaac Sim's python, on MuJoCo elsewhere (`engine_here()`), and exits 1 when fewer objects
than expected pass `check()`. The images are the saved scenes at the default seed (`tools/stage_checks/render_stage.py`);
the counts are the objects that passed `check()`.

The seed is what turns one script into many scenes. In most examples it draws other variations of the same objects.
Where it changes more (the holder, which objects, how many, how they are arranged), the docstring says what in a
`Varies with the seed:` line: [`2_helpers/03_fill_shipping_box.py`](examples/2_helpers/03_fill_shipping_box.py),
[`2_helpers/04_pour_bin.py`](examples/2_helpers/04_pour_bin.py),
[`2_helpers/05_stack.py`](examples/2_helpers/05_stack.py),
[`3_composing/03_packed_tote.py`](examples/3_composing/03_packed_tote.py) and
[`4_scenes/03_fridge_variations.py`](examples/4_scenes/03_fridge_variations.py), whose images show several seeds of the
same script: everything in the fridge changes with it.

### `examples/1_basics/`

| | |
|---|---|
| <img src="docs/images/examples/1_basics__01_first_scene.jpg" width="300"> | **[`01_first_scene.py`](examples/1_basics/01_first_scene.py)**: 16 grocery variations scattered upright on a table, rested, checked, saved: the whole pipeline in 30 lines. Start here. 16 items. |
| <img src="docs/images/examples/1_basics__02_variations.jpg" width="300"> | **[`02_variations.py`](examples/1_basics/02_variations.py)**: product presets and kinds of variation; objects kept only if a Franka hand can hold them (their size, before any download), scattered within the arm's reach. 10 items. |
| <img src="docs/images/examples/1_basics__03_from_the_catalogue.jpg" width="300"> | **[`03_from_the_catalogue.py`](examples/1_basics/03_from_the_catalogue.py)**: tableware chosen from the catalogue, not named: `families()`, `describe()`, presets that suit a table by `dimensions()`. Another seed, another table setting. 16 items. |

### `examples/2_helpers/`: one placing helper each

| | |
|---|---|
| <img src="docs/images/examples/2_helpers__01_scatter_distractors.jpg" width="300"> | **[`01_scatter_distractors.py`](examples/2_helpers/01_scatter_distractors.py)**: `scatter()` around a target: a bowl, an apple to put in it, distractors in their own region. 6 items. |
| <img src="docs/images/examples/2_helpers__02_fill_tote.jpg" width="300"> | **[`02_fill_tote.py`](examples/2_helpers/02_fill_tote.py)**: `fill()`: a warehouse tote, its inside found from its geometry, packed with mixed groceries; the tote then `release()`d. 32 items. |
| <img src="docs/images/examples/2_helpers__03_fill_shipping_box.jpg" width="300"> | **[`03_fill_shipping_box.py`](examples/2_helpers/03_fill_shipping_box.py)**: `fill()` with mixed shapes in one call: bottles and small closed boxes packed in an open shipping box, nothing above the rim so it can close; the report says how much of the floor is covered and how high the load reaches. The seed changes the box, the bottles and the small boxes. 4 seeds shown. |
| <img src="docs/images/examples/2_helpers__04_pour_bin.jpg" width="300"> | **[`04_pour_bin.py`](examples/2_helpers/04_pour_bin.py)**: `pour()`: screws and bolts poured into a tote by physics, any pose: a loose pile in the middle or a scatter all over the floor. The seed changes the tote, the fasteners, how many (40 to 250) and how wide the pour is. 4 seeds shown. |
| <img src="docs/images/examples/2_helpers__05_stack.jpg" width="300"> | **[`05_stack.py`](examples/2_helpers/05_stack.py)**: `stack()` at a spot: plates, nested bowls, and drinks in open cardboard trays, each tray resting on the bottles below, then filled. The seed changes the drink and the number of trays. 4 seeds shown. |
| <img src="docs/images/examples/2_helpers__06_palletize.jpg" width="300"> | **[`06_palletize.py`](examples/2_helpers/06_palletize.py)**: `palletize()`: mixed cardboard boxes in flat layers, biggest first. 27 boxes. |
| <img src="docs/images/examples/2_helpers__07_compartments_drawer.jpg" width="300"> | **[`07_compartments_drawer.py`](examples/2_helpers/07_compartments_drawer.py)**: `compartments()` then `fill()` each: forks and knives sorted in a cutlery organiser, in an open drawer. 20 items. |
| <img src="docs/images/examples/2_helpers__08_slots_dishwasher.jpg" width="300"> | **[`08_slots_dishwasher.py`](examples/2_helpers/08_slots_dishwasher.py)**: `slots()`: plates upright in a dishwasher's lower rack, found from its wires; glasses upside down on the upper rack. 21 items. |
| <img src="docs/images/examples/2_helpers__09_stack_scatter_rows_fridge.jpg" width="200"> | **[`09_stack_scatter_rows_fridge.py`](examples/2_helpers/09_stack_scatter_rows_fridge.py)**: `shelves()`, `stack()` and `rows()` on one shelf: a column of lidded boxes, a grocery on top of it, lanes around it; door bins in lanes, crisper drawers filled loose. 173 items. |
| <img src="docs/images/examples/2_helpers__10_hang_workbench.jpg" width="300"> | **[`10_hang_workbench.py`](examples/2_helpers/10_hang_workbench.py)**: `hang()`: hand tools on a workbench's pegboard, drills and clamps scattered on its worktop and shelf. 22 items. |

### `examples/3_composing/`: your layout, the helpers' filling

| | |
|---|---|
| <img src="docs/images/examples/3_composing__01_letter_cups.jpg" width="300"> | **[`01_letter_cups.py`](examples/3_composing/01_letter_cups.py)**: 26 cups placed by the script on two arcs, each filled with its magnetic letter in 8 finishes, then released so a robot can lift one. `python 01_letter_cups.py 7 0.7`: cups a Franka can grip. 199 letters. |
| <img src="docs/images/examples/3_composing__02_bins_from_registry.jpg" width="300"> | **[`02_bins_from_registry.py`](examples/3_composing/02_bins_from_registry.py)**: five bins on an arc, their contents chosen by catalogue queries: fruit (`--theme fruit`), standard fasteners (`parts`), drinks (`drinks`). 48 items (fruit). |
| <img src="docs/images/examples/3_composing__03_packed_tote.jpg" width="300"> | **[`03_packed_tote.py`](examples/3_composing/03_packed_tote.py)**: a grocery tote packed to its rim as brought home from the shop, in the order a person packs: the tallest item against a wall, a low layer of filler, tall items standing on it, filler around them, produce on top. Several `fill()` calls in a row. The seed changes the items and their designs, the tote's size and colour, and the table's length. 4 seeds shown. |

### `examples/4_scenes/`: whole cells

| | |
|---|---|
| <img src="docs/images/examples/4_scenes__01_goods_to_person.jpg" width="300"> | **[`01_goods_to_person.py`](examples/4_scenes/01_goods_to_person.py)**: three robotic storage pods, their front bins packed with e-commerce items under the bin above, a conveyor line along their fronts. 440 items. |
| <img src="docs/images/examples/4_scenes__02_conveyor_line_fasteners.jpg" width="300"> | **[`02_conveyor_line.py`](examples/4_scenes/02_conveyor_line.py)**: a pick-and-pack line using most of the helpers: a loaded pallet at the infeed, order totes along the line, two pick stations with products in rows, a packing bench, a pallet dispenser. `--products groceries` (default, 534 items) or `--products fasteners` (3,707 parts, shown). |
| <img src="docs/images/examples/4_scenes__03_fridge_variations.jpg" width="600"> | **[`03_fridge_variations.py`](examples/4_scenes/03_fridge_variations.py)**: a family of packed fridges from one script. The seed draws the fridge itself (one door or French doors, hinge side, size, colour, shelves, door bins, drawers, freezer) and a different set of products (dairy, deli, leftovers, jars, drinks, fruit and vegetables), requested once as a shared pool; `shelves()`, `stack()`, `rows()` and `fill()` find the new geometry each time and fill every shelf, bin and drawer. Placed and checked with the doors closed; shown open by a labelled step outside generator-jukebox (the doors and their items turned by the script, then checked again). 16 seeds shown. |

`tools/stage_checks/` has the tools for a saved stage: a MuJoCo physics check, the Blender render behind these images,
and a runner for all examples ([docs/stage-tools.md](docs/stage-tools.md)).

## From a photo to a scene

`examples/from_photo/` rebuilds a real test cell from one photo, then varies it.

| The input: one photo of the cell | Rebuilt: `01_boxes_against_wall.py` |
|:---:|:---:|
| <img src="docs/images/from_photo_reference.jpg" width="400" alt="Photo of the test cell: six cardboard boxes in three stacks of two on a white shelf against a wall, a robot arm in front"> | <img src="docs/images/examples/from_photo__01_boxes_against_wall.jpg" width="300" alt="The same cell rebuilt from catalogue models: a metal rack, a white shelf and wall, six boxes in three stacks"> |

The approach:

1. **Identify** every element of the photo: the holders (shelf, rack, table, wall) and the objects on them.
2. **Match** each element to a parametric model (`pc.objects(q=...)`, `pc.describe(slug)`), and list what has no
   model (left out, or a stand-in, said in the script). Matching is by description and size: the catalogue has
   no picture of a model or preset, so seeing one means generating it. The look is judged once, on the rendered
   scene; a preset that looks wrong costs a new generation.
3. **Fit sizes**: take one element of known size as the scale (a standard box, a table height), measure the others in
   pixels against it, set the parameters (`pc.dimensions()` confirms the result without downloading).
4. **Choose the placing helper** that reproduces the arrangement (a column of boxes: `stack`; a loose heap: `pour`;
   a packed load: `fill`).
5. **Script** it, with the table of elements, generators and sizes at the top; run it, read the reports and `check()`.
6. **Vary** it: the same script with sizes, counts and arrangement drawn from the seed.

| | |
|---|---|
| <img src="docs/images/examples/from_photo__01_boxes_against_wall.jpg" width="220"> | **[`01_boxes_against_wall.py`](examples/from_photo/01_boxes_against_wall.py)**: the photo itself: six closed boxes in three stacks of two on the bottom shelf of a metal rack, against a wall; the element table at the top of the script. `stack()`. 6 boxes. |
| <img src="docs/images/examples/from_photo__02_variations.jpg" width="220"> | **[`02_variations.py`](examples/from_photo/02_variations.py)**: its variations, as the cell is set up from one robot trial to the next: 1 to 3 columns of 1 to 3 boxes of real sizes. 2 boxes at the default seed. |
| <img src="docs/images/examples/from_photo__03_poured.jpg" width="220"> | **[`03_poured.py`](examples/from_photo/03_poured.py)**: the same boxes poured onto the shelf as a loose heap (`pour()`); `--fill` packs them instead. 6 boxes. |

## With a robot (Isaac Sim)

generator-jukebox builds the scene and stops there: a saved stage is the starting scene a robot is added to. The two
scripts in `examples/robots/` show how, with Isaac Sim's python and a Franka from Isaac's own asset library (nothing of
NVIDIA's is in this repository). Each opens a saved scene, finds its table or line from the catalogue objects in it,
and writes `<scene>_franka.usda` next to it; the scene file is not changed.

```bash
python examples/3_composing/01_letter_cups.py 7 0.7                                 # cups a Franka can grip
./python.sh examples/robots/franka_letter_cups.py letter_cups_s7_x0.7/letter_cups_s7_x0.7.usda
./python.sh -m generator_jukebox.isaac letter_cups_s7_x0.7/letter_cups_s7_x0.7_franka.usda   # open it, play
```

- `franka_letter_cups.py`: a Franka on a pedestal at the table's near edge, facing the cups' arcs, for a "spell a
  word" pick-and-place task. The cups are released bodies: the robot can lift them.
- `franka_goods_to_person.py`: a Franka at the conveyor line's edge, facing the middle pod, for "take an item out of a
  bin, put it on the line" (on a `4_scenes/01_goods_to_person.py` scene).

## Where the API is

By default the package talks to the hosted service at `https://api.generator.physicl.ai/v1/jukebox`, with your
token (see [Get started](#get-started)). If Physicl gives you another deployment, set its base URL in
`PHYSICL_API_URL`. Rate limits, retries and how requests are batched: [docs/setup.md](docs/setup.md#limits-and-behaviour-of-the-service).

## Claude Code skill

So far we have focused on Claude Code: the skill and its critic agent are written for it and tested with it. Support
for other coding agents, such as Codex, will come later. The Python package itself works without any agent.

The repository carries a [Claude Code](https://claude.com/claude-code) skill, `.claude/skills/jukebox-scene/`. From
one request (a description, a photo, or both) it writes and runs a generator-jukebox script and returns the saved
USD stage, a render of it and a short report: what was placed, what `check()` removed and why, and what the catalogue
could not provide (stand-ins and gaps).

**Use it.** Clone this repository first, then start `claude` in that folder (the skill and the critic agent load when
the session starts), and ask:

```text
Build a mini-scene: a tote of groceries on a table, saved as USD.
Rebuild this setup as a generator-jukebox scene, then make six variations.      (with a photo)
```

It installs the package into its own environment if needed, finds the generators (`objects`, `describe`,
`dimensions`), places objects with the helpers only, reads the reports and the log, renders the result and looks at
it. Variations then come from the script and its seed, with no model in the loop. Your token is yours: save it once
with `python -m generator_jukebox.login`; the skill never reads, prints or asks for it.

Claude Code loads the skill once, when the session starts, from the folder it started in. A subagent gets its parent
session's copy, not the skill of the clone it works in. After editing `SKILL.md`, or to use another clone's, start a
new session in that clone.

To use it in another project, copy the folder to `<project>/.claude/skills/`, or to `~/.claude/skills/` for every
project. Rendering needs Blender's `bpy`: the `[render]` extra, installed with the package on Python 3.11.

| In the skill | What it is |
|---|---|
| `SKILL.md` | when to use it, the workflow (set up, describe the scene, find the generators, script, run, look, report, vary) and the rules (helpers only, gaps reported; a model designs a scene once, the seed varies it; the USD stage saved last; the token never read) |
| `references/` | copies of `docs/`: getting started, setup, API reference, helpers, photo to scene, stage tools, pitfalls |
| `templates/scene.py` | a generic scene script that runs as is, the parts to replace marked |
| `scripts/render_stage.py` | renders a saved stage with Blender's `bpy` |
| `scripts/mosaic.py` | a labelled mosaic: the reference photo, then the renders |

The `docs/` folder is what the skill, or any other model, reads to call the package correctly. `references/` and
the API reference are built from it and from the code's docstrings: after changing either, run
`python tools/build_docs.py` (a test checks it).

Testing it from an empty folder, as a new user would: [DEVELOPING.md](DEVELOPING.md). Other coding agents start
from [AGENTS.md](AGENTS.md).

## Licence

Apache License 2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)): the package, its docs, examples, tools and the Claude Code
skill. The Physicl Generator service it calls, its generators and the objects it generates are not part of this
repository: they come with Physicl's service terms, behind your API key. Isaac Sim is NVIDIA's, under NVIDIA's
licence, and is not included.

Maintained by [Physicl](https://www.physicl.ai).
