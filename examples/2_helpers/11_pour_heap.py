"""A handful of screws and bolts tipped out onto a table: a loose heap made by physics (bin-picking from a pile).

Introduces: pour(): items dropped and tumbled by physics into a heap, any pose; spread, batch.
Builds on: 2_helpers/03_fill_identical_parts.py.

pour() or fill(): fill() computes where each item rests lowest, layer by layer (a packed container, no physics while
placing); pour() runs the physics now (MuJoCo on the scene's stage), so the poses are whatever the fall gives: tilted,
leaning, piled. Use pour() for a heap that should look tipped out, fill() for a container filled as a packer would.
"""

import sys

from generator_jukebox import Client, engine_here, show_logs
from generator_jukebox.place import Scene

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1
COUNT = 40              # parts poured
MIN_PASSED = 36

show_logs(file=True)
pc = Client()
scene = Scene(pc, engine=engine_here(), seed=SEED, name="poured fasteners")

table = scene.add(pc.instance("furniture/tables/tables", params={"length": 0.8, "width": 0.5, "height": 0.9},
                              seed=SEED))
PRESETS = ["din933-m10x50", "din933-m8x40", "din912-m8x40", "din7991-m6x25"]  # hex bolts, socket and countersunk screws
parts = [i for k, preset in enumerate(PRESETS)
         for i in pc.variations("hardware/fasteners/screw", COUNT // len(PRESETS), preset=preset, seed=SEED * 100 + k)]

# Dropped 8 at a time from 10 cm above what is already there, around the table's centre within 5 cm: a heap.
scene.pour(table, parts, spread=0.05, drop_height=0.1, batch=8)

scene.settle()
check = scene.check(remove=True)
scene.save(f"pour_heap_s{SEED}.usda")
if len(check["passed"]) < MIN_PASSED:
    sys.exit(f"{len(check['passed'])} items passed check(), at least {MIN_PASSED} expected")
