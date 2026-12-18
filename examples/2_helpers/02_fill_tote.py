"""Bin and tote picking: a warehouse tote with a settled pile of mixed groceries (ARMBench-like).

Introduces: fill(): a container's inside found from its geometry, mixed items; release() of a movable holder.
Builds on: 2_helpers/01_scatter_distractors.py.
"""

import random
import sys

from generator_jukebox import Client, engine_here, show_logs
from generator_jukebox.place import Scene

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1
MIN_PASSED = 20

show_logs(file=True)
pc = Client()
scene = Scene(pc, engine=engine_here(), seed=SEED, name="tote of groceries")

tote = scene.add(pc.instance("containers/packaging/tote", preset="yellow-inbound-tote", seed=SEED))

# A poured mix of groceries: cans and tins, jars, juice bricks and bottles, a few of each preset, every one a slight
# variation of the real product.
groceries = []
for slug, presets, n in [("containers/packaging/can", ["beverage-330ml-citrus", "beverage-500ml-energy",
                                                        "food-400g-tomato", "food-800g-beans"], 16),
                         ("containers/packaging/glass-jar", ["mason-preserving-jar", "heritage-mustard"], 6),
                         ("containers/packaging/juice-box", ["one-litre-capped-brick", "kids-brick-wrapped-straw"], 6),
                         ("containers/packaging/bottle-studio", ["spring-water-pet", "cola-contour-pet"], 4)]:
    for k, preset in enumerate(presets):  # each within +-8% of its product preset
        groceries += pc.variations(slug, n // len(presets), preset=preset, seed=SEED * 100 + 10 * k)
random.Random(SEED).shuffle(groceries)  # poured in no particular order

scene.fill(tote, groceries)  # each lands where it rests lowest, on the floor or on what is already there

scene.release([tote])  # a robot or a conveyor can move it: a free body
scene.settle()
check = scene.check(remove=True)
scene.save(f"fill_tote_s{SEED}.usda")
if len(check["passed"]) < MIN_PASSED:
    sys.exit(f"{len(check['passed'])} items passed check(), at least {MIN_PASSED} expected")
