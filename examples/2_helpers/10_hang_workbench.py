"""A workshop bench: hand tools hung on its pegboard, drills and clamps on the worktop, tools put away on its shelf.

Introduces: hang() on a vertical board; one helper per part of a holder.
Builds on: 2_helpers/09_stack_scatter_rows_fridge.py.

Each part of the bench gets the helper that fits it: hang() for the pegboard, scatter() for the worktop and the shelf.
The seed changes the bench preset, which tools and how many, tidy or loose.
The worktop and the shelf are picked by the workbench generator's own part names (worktop, riser_shelf); the hooks
and resting poses the helpers find from the geometry.

    python examples/2_helpers/10_hang_workbench.py [SEED]
"""

import random
import re
import sys

from generator_jukebox import Client, engine_here, show_logs
from generator_jukebox.place import Scene

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1
MIN_PASSED = 14

show_logs(file=True)
pc = Client()
scene = Scene(pc, engine=engine_here(), seed=SEED, name="equipped workbench")
rng = random.Random(SEED)


def presets(slug):
    return [p.get("slug") or p.get("name") for p in pc.describe(slug).get("presets", [])]


def tool(slug, k):  # one tool: a random preset of a hand-tool generator (a request, sent with the others)
    return slug, dict(preset=rng.choice(PRESETS[slug]), seed=SEED * 1000 + k)


PRESETS = {s: presets(s) for s in ("tools/hand/hammer-screwdrivers-wrenches", "tools/hand/pliers",
                                   "tools/hand/vernier-caliper", "tools/hand/drill", "tools/hand/clamps")}

# The bench: one of several workbench presets, its back wall a pegboard.
BENCHES = ["pegboard-heavy", "garage-corner", "two-pedestal-bench", "modular-esd-bench"]
bench = scene.add(pc.instance("tools/hand/workbench", preset=rng.choice(BENCHES), params={"backwall.type": "pegboard"},
                              seed=SEED))

# 1. The wall: 10 to 16 hand tools hung on the pegboard.
WALL = {"tools/hand/hammer-screwdrivers-wrenches": 5, "tools/hand/pliers": 3, "tools/hand/vernier-caliper": 1}
kinds, weights = list(WALL), list(WALL.values())
wall_tools = pc.instances([tool(rng.choices(kinds, weights=weights)[0], k) for k in range(rng.randint(10, 16))])
hung = scene.hang(bench, wall_tools, style=rng.choice(["tidy", "tidy", "loose"]))

# 2. The worktop: a drill or two, a clamp, and a few tools left lying about.
top = [i for i, (n, _, _) in enumerate(bench.parts) if re.search(r"worktop", n)]
if not top:  # the names are the generator's own: say so when they have changed, with what it has now
    sys.exit(f"{bench.name}: no worktop part; its parts: {sorted({n for n, _, _ in bench.parts})[:30]}")
lo, hi = bench.mesh(top)[0].min(0), bench.mesh(top)[0].max(0)
table_items = pc.instances([tool("tools/hand/drill", 100 + k) for k in range(rng.randint(1, 2))])
table_items += pc.instances([tool("tools/hand/clamps", 110 + k) for k in range(rng.randint(1, 2))])
table_items += pc.instances([tool(rng.choice(list(WALL)), 120 + k) for k in range(rng.randint(2, 4))])
scene.scatter(bench, table_items, part=top,
              region=(lo[0] + 0.08, hi[0] - 0.08, lo[2] + 0.20, hi[2] - 0.08))  # clear of the back wall

# 3. The shelf above the pegboard (the lowest riser shelf, 28 cm deep, no lip): clamps and hand tools put away there,
#    kept back from its front edge.
shelves = [i for i, (n, _, _) in enumerate(bench.parts) if re.search(r"riser_shelf", n)]
if not shelves:  # a bench without one, or the generator's part names changed: say it, don't skip in silence
    print(f"{bench.name}: no riser_shelf part, shelf left empty")
else:
    shelf = [min(shelves, key=lambda i: bench.parts[i][1][:, 1].max())]
    slo, shi = bench.mesh(shelf)[0].min(0), bench.mesh(shelf)[0].max(0)
    shelf_items = pc.instances([tool("tools/hand/clamps", 310 + k) for k in range(rng.randint(1, 3))])
    shelf_items += pc.instances([tool(rng.choice(list(WALL)), 320 + k) for k in range(rng.randint(2, 4))])
    scene.scatter(bench, shelf_items, part=shelf, gap=0.02,
                  region=(slo[0] + 0.05, shi[0] - 0.05, slo[2] + 0.03, shi[2] - 0.07))

scene.settle()
check = scene.check(remove=True)
scene.save(f"hang_workbench_s{SEED}.usda")
if len(check["passed"]) < MIN_PASSED:
    sys.exit(f"{len(check['passed'])} items passed check(), at least {MIN_PASSED} expected")
