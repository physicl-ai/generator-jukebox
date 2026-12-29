"""E-commerce packing: an open shipping box on a packing table, packed with bottles and small closed boxes by one
fill(), up to the rim so the box can close.

Introduces: fill() with mixed shapes in one call (the bottles stand on the floor, the small boxes fill the gaps
between them, then lie on each other); min_support for boxes on flat tops, never on a cap; height_limit at the rim;
the report's `covered` and `filled`: how much of the floor is under an item, and how high the load reaches.
Builds on: 2_helpers/02_fill_tote.py.
Varies with the seed: the box's size, which bottles and how many, the small boxes' sizes and count, the table.

Who decides what:
  the jukebox (from the geometry)   the table top (shelves()), the box's inside, where each item rests, settle, check
  this script (by hand)             the box and small-box size ranges, the bottle presets, where the box stands
"""

import random
import sys

from generator_jukebox import Client, engine_here, show_logs
from generator_jukebox.place import Scene

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1
MIN_PASSED = 10
P = "containers/packaging/"
rng = random.Random(SEED)

show_logs(file=True)
pc = Client()
scene = Scene(pc, engine=engine_here(), seed=SEED, name="shipping box")

table = scene.add(pc.instance("furniture/tables/tables", preset=rng.choice(["industrial", "minimal", "counter"]),
                              params={"length": 1.2, "width": 0.8, "height": round(rng.uniform(0.85, 0.95), 2)},
                              seed=SEED))
top = scene.shelves(table)[-1]["y"]
L, W, H = round(rng.uniform(0.40, 0.55), 2), round(rng.uniform(0.30, 0.38), 2), round(rng.uniform(0.30, 0.36), 2)
box = scene.add(pc.instance(P + "cardboard-box", seed=SEED, params={"length": L, "wid": W, "hei": H, "boxStyle": "rsc",
                                                                     "topFlapAngle": 110, "tapeOn": False,
                                                                     "layout": "single"}),
                position=(0.0, top + 0.001, 0.0), yaw_deg=rng.uniform(-15, 15))
rim = top + H

# One shared pool: each kind asked for once, then drawn as many times as the box needs.
BOTTLES = [(P + "bottle-studio", "bordeaux-wine"), (P + "bottle-studio", "olive-oil-square"),
           (P + "plastic-water-bottle", "sparkling-500-ml"), (P + "bottle", "wine750"), (P + "bottle", "oil500")]
bottle_kinds = pc.instances([(s, {"preset": p, "seed": SEED * 100 + k}) for k, (s, p) in
                             enumerate(rng.sample(BOTTLES, 3))])
small_kinds = pc.instances([(P + "cardboard-box", {"preset": "parcel-small", "seed": SEED * 100 + 10 + k, "params": {
    "length": round(rng.uniform(0.10, 0.22), 2), "wid": round(rng.uniform(0.10, 0.16), 2),
    "hei": round(rng.uniform(0.06, 0.12), 2), "boxStyle": "rsc", "topFlapAngle": 0, "tapeOn": True,
    "layout": "single"}}) for k in range(4)])
bottles = [rng.choice(bottle_kinds) for _ in range(rng.randint(3, 6))]
smalls = [rng.choice(small_kinds) for _ in range(30)]          # more than fits: fill() stops when the box is full

# Bottles first: they take the floor, standing. Small boxes then fill the gaps and lie on each other, up to the rim.
r = scene.fill(box, bottles + smalls, min_support=0.4, height_limit=rim)
print(f"fill: placed {r.placed}, skipped {r.skipped}; floor {r.covered:.0%} covered, filled {r.filled:.0%} of the way up")
for note in r.notes[:3]:
    print("  ", note)

scene.release([box])  # a robot can push or lift it: a free body
scene.settle()
check = scene.check(remove=True)
print(f"check: {len(check['passed'])} passed, {len(check['failed'])} removed")
scene.save(f"fill_shipping_box_s{SEED}.usda")
if len(check["passed"]) < MIN_PASSED:
    sys.exit(f"{len(check['passed'])} items passed check(), at least {MIN_PASSED} expected")
