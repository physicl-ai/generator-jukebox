"""Bin picking: screws and bolts poured into a tote, a loose pile or a scatter made by physics, any pose.

Introduces: pour(): items dropped and tumbled by physics, into a container or onto a table; spread, batch.
Builds on: 2_helpers/03_fill_shipping_box.py.
Varies with the seed: the tote, which fasteners, a pile in the middle (40 to 120 parts) or parts all over the floor (80
to 250), how many fall at once. Every part in contact is simulated until the end: a tight pile of 300 takes over 30 min.

pour() or fill(): fill() computes where each item rests lowest and packs it as a person would (no physics while
placing); pour() runs the physics now (MuJoCo on the scene's stage), so the poses are whatever the fall gives: tilted,
leaning, piled. A bin of parts as it arrives at a picking cell is poured; a box being packed is filled.

Who decides what:
  the jukebox (from the geometry)   the tote's inside, where each part comes to rest (physics), settle, check
  this script (by hand)             the fastener presets and counts, the tote presets, how wide the pour is
"""

import random
import sys

from generator_jukebox import Client, engine_here, show_logs
from generator_jukebox.place import Scene

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1
MIN_PASSED = 35                      # the seed pours 40 parts at least
rng = random.Random(SEED)

show_logs(file=True)
pc = Client()
scene = Scene(pc, engine=engine_here(), seed=SEED, name="poured fasteners")

tote = scene.add(pc.instance("containers/packaging/tote", seed=SEED,
                             preset=rng.choice(["shallow-pick-tote", "compact-half-tote"])))

# Hex bolts, socket and countersunk screws: 2 to 4 kinds, one part asked for once per kind and poured many times.
PRESETS = ["din933-m10x50", "din933-m8x40", "din912-m8x40", "din912-m6x30", "din7991-m6x25", "iso7380-m6x20"]
kinds = pc.instances([("hardware/fasteners/screw", {"preset": p, "seed": SEED * 100 + k})
                      for k, p in enumerate(rng.sample(PRESETS, rng.randint(2, 4)))])
spread = rng.choice([0.06, 0.10, None])                             # within 6 or 10 cm of the middle, or anywhere
parts = [rng.choice(kinds) for _ in range(rng.randint(80, 250) if spread is None else rng.randint(40, 120))]

# Dropped a few at a time from 10 cm above what is already there.
r = scene.pour(tote, parts, drop_height=0.1, spread=spread, batch=rng.choice([8, 12, 16]))
print(f"pour: placed {r.placed}, skipped {r.skipped}, spread {spread}")

scene.release([tote])  # a robot or a conveyor can move it: a free body
scene.settle()
check = scene.check(remove=True)
print(f"check: {len(check['passed'])} passed, {len(check['failed'])} removed")
scene.save(f"pour_bin_s{SEED}.usda")
if len(check["passed"]) < MIN_PASSED:
    sys.exit(f"{len(check['passed'])} items passed check(), at least {MIN_PASSED} expected")
