"""Tabletop pick and place: an apple to put into a bowl, with distractors scattered on a table.

Introduces: scatter() around a target: regions, distractors; add_box as a plain table.
Builds on: 1_basics/02_variations.py.
"""

import sys

from generator_jukebox import Client, engine_here, show_logs
from generator_jukebox.place import Scene

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1
MIN_PASSED = 3

show_logs(file=True)
pc = Client()
scene = Scene(pc, engine=engine_here(), seed=SEED, name="fruit bowl on a table")

table = scene.add_box((0.9, 0.04, 0.6), position=(0.0, 0.73, 0.0))  # top at 0.75 m

bowl = pc.instance("decor/tableware/tableware", preset="cereal-bowl", seed=SEED * 100 + 1)
apple = pc.instance("food/produce/apple", preset="honeycrisp", seed=SEED * 100 + 4)
distractors = [pc.instance("decor/tableware/mug", seed=SEED * 100 + 2),
               pc.instance("containers/packaging/can", preset="beverage-330ml-citrus", seed=SEED * 100 + 5),
               pc.instance("food/produce/banana", seed=SEED * 100 + 6),
               pc.instance("containers/packaging/glass-jar", preset="orange-marmalade", seed=SEED * 100 + 7),
               pc.instance("food/produce/apple", preset="granny-smith", seed=SEED * 100 + 8)]

scene.scatter(table, [bowl], region=(0.12, 0.30, -0.15, 0.15))  # the target, on the right
scene.scatter(table, [apple] + distractors, region=(-0.38, 0.05, -0.22, 0.22), gap=0.04)

scene.settle()
check = scene.check(remove=True)
scene.save(f"scatter_distractors_s{SEED}.usda")
if len(check["passed"]) < MIN_PASSED:
    sys.exit(f"{len(check['passed'])} items passed check(), at least {MIN_PASSED} expected")
