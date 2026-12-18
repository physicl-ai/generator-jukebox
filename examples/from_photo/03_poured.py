"""The cell rebuilt from the photo, with 6 to 10 shipping boxes poured onto the shelf as a loose heap, the way a bin of
parcels is tipped out in front of a picking robot.

Introduces: pour() vs fill() on the same boxes: a physics-made heap or a computed packing.
Builds on: from_photo/02_variations.py.

`pour`: the boxes fall two at a time, at random orientations, and tumble against the shelf, the wall and each other
until they rest (a box that falls off the shelf is skipped). With `--fill`, `fill` packs the same boxes instead: the
tidy load, for comparison.

    python examples/from_photo/03_poured.py [SEED] [--fill]
"""
import random
import sys

from generator_jukebox import Client, engine_here, show_logs
from generator_jukebox.place import Scene

SEED = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 1
MIN_PASSED = 4
FILL = "--fill" in sys.argv
rng = random.Random(SEED)

# The cell, as in 01_boxes_against_wall.py (Y up, metres; the wall at -z, the robot on +z).
RACK = dict(width=1.5, depth=0.6, level=1.2)
SHELF = dict(width=1.40, depth=0.55, thickness=0.03)
WALL = dict(width=2.0, height=1.8, thickness=0.10)
LENGTH, DEPTH, HEIGHT = (0.25, 0.46), (0.26, 0.36), (0.22, 0.52)
MAX_HEAP = 0.75      # the heap's top above the shelf (under the rack's first level, room to grasp)


def draw_boxes():
    """6 to 10 boxes: (length, depth, height)."""
    return [(round(rng.uniform(*LENGTH), 2), round(rng.uniform(*DEPTH), 2), round(rng.uniform(*HEIGHT), 2))
            for _ in range(rng.randint(6, 10))]


show_logs(file=True)
pc = Client()
scene = Scene(pc, engine=engine_here(), seed=SEED, name="boxes poured on a shelf")

ALU = "#d6dadf"  # bright aluminium
rack = scene.add(pc.instance("industrial/equipment/storage-rack", preset="empty-rack", params={
    "numBays": 1, "numLevels": 2, "bayWidth": RACK["width"], "rackDepth": RACK["depth"], "levelHeight": RACK["level"],
    "uprightColor": ALU, "beamColor": ALU, "bracingColor": ALU, "showBackBracing": False, "showPallets": False,
    "showBoxes": False, "showBarriers": False, "metalness": 1.0, "roughness": 0.22}, seed=1), name="shelving")
pts, _ = rack.mesh()
x0, x1, z0, z1 = pts[:, 0].min(), pts[:, 0].max(), pts[:, 2].min(), pts[:, 2].max()
shelf = scene.add(pc.instance("architecture/shell/floor", params={
    "overallWidth": SHELF["width"], "overallDepth": SHELF["depth"], "overallHeight": SHELF["thickness"],
    "surfaceColor": "#f2f2f0", "surfaceRoughness": 0.5, "showPlanks": False}, seed=1),
    position=((x0 + x1) / 2, 0.0, (z0 + z1) / 2), name="bottom_shelf")
scene.add(pc.instance("architecture/shell/wall-studio", preset="aged-plaster", params={
    "wallWidth": WALL["width"], "wallHeight": WALL["height"], "wallThickness": WALL["thickness"],
    "doorEnabled": False, "windowsEnabled": False, "plColor": "#ecebe7", "plStain": "#ecebe7", "plCracks": 0},
    seed=1),
    position=(0.0, 0.0, z0 - WALL["thickness"] / 2), name="wall")

sizes = draw_boxes()
print("boxes:", ", ".join(f"{l * 100:.0f}x{d * 100:.0f}x{h * 100:.0f}" for l, d, h in sizes), "(cm)")
boxes = pc.instances([("containers/packaging/cardboard-box", dict(
    params={"length": length, "wid": depth, "hei": height, "topFlapAngle": 0, "tapeOn": True},
    seed=SEED * 100 + k))
    for k, (length, depth, height) in enumerate(sizes)])
rng.shuffle(boxes)  # poured in no particular order
if FILL:
    scene.fill(shelf, boxes, height_limit=SHELF["thickness"] + MAX_HEAP, min_support=0.4)
else:
    scene.pour(shelf, boxes, drop_height=0.15, batch=2, height_limit=SHELF["thickness"] + MAX_HEAP + 0.35)

scene.settle()
check = scene.check(remove=True)
NAME = f"boxes_{'filled' if FILL else 'poured'}_s{SEED}"
scene.save(f"{NAME}/{NAME}.usda", self_contained=True)
if len(check["passed"]) < MIN_PASSED:
    sys.exit(f"{len(check['passed'])} items passed check(), at least {MIN_PASSED} expected")
