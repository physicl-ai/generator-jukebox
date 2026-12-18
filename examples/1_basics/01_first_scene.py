"""Your first scene: 16 groceries on a table, from the Physicl registry to a starting scene for Isaac Sim.

Introduces: Client, instance, variations, Scene, add, scatter, settle, check, save.
Builds on: nothing: start here.

    python examples/1_basics/01_first_scene.py [SEED]

About 30 s the first time (objects downloaded and cached), a few seconds after that.
"""

import os
import sys

from generator_jukebox import Client, engine_here, show_logs
from generator_jukebox.place import Scene

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 42
OUT = f"first_scene_s{SEED}.usda"
MIN_PASSED = 16  # every grocery

show_logs(file=True)
pc = Client()
scene = Scene(pc, engine=engine_here(), seed=SEED, name="groceries on a table")

table = scene.add(pc.instance("furniture/tables/tables", params={"length": 1.4, "width": 0.8, "height": 0.75},
                              seed=SEED))
groceries = (pc.variations("containers/packaging/cartons-milk-juice", 6, seed=SEED)
             + pc.variations("containers/packaging/can", 6, seed=SEED)
             + pc.variations("containers/packaging/jar", 4, seed=SEED))

# Each in a resting pose physics keeps, standing as made, at least 3 cm apart.
placed = scene.scatter(table, groceries, region=(-0.6, 0.6, -0.3, 0.3), orientation="upright")
for note in placed.notes:          # why an object was not placed, if any
    print("skipped:", note)

scene.settle()                     # rest everything under gravity
check = scene.check(remove=True)   # test every object; failing ones are taken out
scene.save(OUT)                    # always last: the USD stage, and OUT.scene.json next to it

kept = len(check["passed"])
RENDER = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../tools/stage_checks/render_stage.py"))
print(f"""
{kept} of {len(groceries)} groceries kept, saved in {OUT}. Look at it:
  - Isaac Sim: python -m generator_jukebox.isaac {OUT}   (Isaac Sim's python)
  - mini-scenes app: File > Import JSON..., pick {OUT[:-5]}.scene.json
  - a picture: python {RENDER} {OUT} first_scene eevee""")
if kept < MIN_PASSED:
    sys.exit(f"{kept} of {MIN_PASSED} kept: see the lines above and 01_first_scene.log.jsonl")
