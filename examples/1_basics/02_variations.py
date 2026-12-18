"""Graspable groceries on a table, within reach of a robot at its near edge: a pick-and-place starting scene.

Introduces: presets, kinds of variation, a seed from the command line, choosing objects by their size.
Builds on: 1_basics/01_first_scene.py.

The robot would stand at the origin facing +x (Y up, metres); its left (+z) holds the objects, its right is free.

    python examples/1_basics/02_variations.py [SEED]
"""

import sys

from generator_jukebox import Client, engine_here, show_logs
from generator_jukebox.place import Scene

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 7
MIN_PASSED = 5

TABLE = dict(depth=1.0, width=1.4, height=0.75)  # x (away from the robot), z (across), top height
PICK_REGION = (0.38, 0.62, -0.10, 0.45)          # x and z within the arm's reach
GRIPPER_OPENING = 0.08                           # Franka hand, fully open

# Variations around each type's defaults (about 8% in size and shape), or of one product preset (seed-only: the
# same product, only its seeded details differ).
SOURCES = [
    ("containers/packaging/cartons-milk-juice", dict(count=8)),
    ("food/produce/round-produce", dict(count=8)),
    ("containers/packaging/can", dict(count=3, kind="seed-only", preset="beverage-330ml-citrus")),
    ("containers/packaging/can", dict(count=2, kind="seed-only", preset="beverage-500ml-energy")),
    ("containers/packaging/bottle", dict(count=2, kind="seed-only", preset="med250")),
]


def graspable(inst):
    """The narrow side fits the open hand with 1 cm to spare, and the object is neither flat nor very tall."""
    sx, sy, sz = inst.dimensions.size
    return min(sx, sz) <= GRIPPER_OPENING - 0.01 and 0.03 <= sy <= 0.30


show_logs(file=True)
pc = Client()
scene = Scene(pc, engine=engine_here(), seed=SEED, name="pick and place table")

table = scene.add(pc.instance("furniture/tables/tables", seed=SEED,
                              params={"length": TABLE["width"], "width": TABLE["depth"], "height": TABLE["height"]}),
                  position=(TABLE["depth"] / 2, 0.0, 0.0), yaw_deg=90)
objects = [i for slug, request in SOURCES for i in pc.variations(slug, seed=SEED, **request) if graspable(i)]
objects.sort(key=lambda i: -i.dimensions.size[0] * i.dimensions.size[2])  # big ones first, while there is room

scene.scatter(table, objects, region=PICK_REGION, gap=0.04)  # 4 cm apart: room for the fingers

scene.settle()
check = scene.check(remove=True)
scene.save(f"variations_s{SEED}/variations_s{SEED}.usda", self_contained=True)  # a folder that can be moved
if len(check["passed"]) < MIN_PASSED:
    sys.exit(f"{len(check['passed'])} items passed check(), at least {MIN_PASSED} expected")
