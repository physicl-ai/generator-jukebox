"""Stacks: a stack of plates, nested bowls and a short tower of juice bricks on a counter.

Introduces: stack() at a spot: plates, nested bowls, a tower.
Builds on: 2_helpers/01_scatter_distractors.py.
"""

import sys

from generator_jukebox import Client, engine_here, show_logs
from generator_jukebox.place import Scene

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1
MIN_PASSED = 5

show_logs(file=True)
pc = Client()
scene = Scene(pc, engine=engine_here(), seed=SEED, name="stacks on a counter")

counter = scene.add_box((0.9, 0.04, 0.6), position=(0.0, 0.88, 0.0))  # top at 0.90 m

plates = pc.variations("decor/tableware/tableware", 6, preset="dinner-plate", seed=SEED * 100 + 1)
bowls = pc.variations("decor/tableware/tableware", 4, preset="cereal-bowl", seed=SEED * 100 + 2)
bricks = pc.variations("containers/packaging/juice-box", 3, preset="kids-brick-wrapped-straw",
                       seed=SEED * 100 + 3)
scene.stack(counter, plates, at=(-0.25, 0.0))
scene.stack(counter, bowls, at=(0.05, 0.0))
scene.stack(counter, bricks, at=(0.28, 0.0))

scene.settle()
check = scene.check(remove=True)
scene.save(f"stack_s{SEED}.usda")
if len(check["passed"]) < MIN_PASSED:
    sys.exit(f"{len(check['passed'])} items passed check(), at least {MIN_PASSED} expected")
