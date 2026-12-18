# Checking and viewing a saved stage

These tools work on the file `Scene.save()` wrote: the USD stage Isaac Sim loads, with its explicit convex colliders
and the poses `settle()` rested on them. They are in the repository's `tools/stage_checks/`, except the Isaac loader,
which is in the package; `render_stage.py` is also in the skill's `scripts/`.

| Tool | Needs | What it does |
|---|---|---|
| `check_stage_mujoco.py STAGE.usda [SECONDS] [--max-drift METRES]` | generator-jukebox (`[mujoco]` extra) | Rebuilds MuJoCo from the stage alone (`usd_physics.mujoco_from_stage`), simulates, reports each body's drift and any collider MuJoCo could not reproduce exactly. With `--max-drift`, exits 1 when a body moves further or a collider is not reproduced. |
| `python -m generator_jukebox.isaac STAGE.usda [--seconds S] [--headless] [--cpu] [--max-drift M]` | Isaac Sim's Python | The loader, in the package: opens the stage in Isaac Sim (a light added if it has none, on the session layer: the file is not modified), PhysX builds its scene, simulates, reports drift (`JUKEBOX-ISAAC {...}` and `<stage>_isaac.json`), then keeps playing in the window. `--headless`: report and exit. `--cpu`: CPU PhysX. Exit code 1 when the scene cannot be opened or simulated, or, with `--headless --max-drift M`, when a body moves further than M metres. |
| `render_stage.py STAGE.usda OUT_PREFIX [eevee\|cycles] [W H]` | Blender's Python module (`bpy`: the `[render]` extra, Python 3.11) | Renders the stage file itself without Isaac or RTX: front and three-quarter views of the scene, and two framed on the placed objects: from above at an angle (`_top`) and straight down (`_down`: inside a deep tote, bin or drawer; in a closed holder it shows the roof). The collision parts are invisible guides and are skipped. |
| `run_all.sh OUT_DIR [PYTHON]` | the API (a token: `login` or `PHYSICL_API_KEY`) | Runs every example (seed 1; not `robots/`, which open a saved scene), then reopens each saved stage on the examples' engine: the Isaac loader (`python -m generator_jukebox.isaac --headless`, PhysX) where `PYTHON` has Isaac Sim, `check_stage_mujoco.py` elsewhere; one line per example in `OUT_DIR/summary.txt`. Exits with the number of examples that failed: a non-zero exit (each example fails when fewer items than its `MIN_PASSED` pass `check()`), no stage saved, or a stage that does not stay at rest (`MAX_DRIFT`, 5 cm). `SKIP="name name"` leaves examples out. |

Render or check the file `save()` wrote (with `self_contained=True`, the one in the folder it names).

A saved stage should hold still when Isaac loads it: the colliders are the ones it was rested on. Expect small drifts
on loose piles (a few millimetres, up to a few centimetres for items on top of a pile not fully at rest after
`settle()`'s 2 s); `settle(seconds=...)` and tighter `check()` thresholds reduce them.
