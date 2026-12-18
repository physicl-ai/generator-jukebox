"""The cell rebuilt from the photo (01_boxes_against_wall.py), its boxes drawn from the seed, as the cell is set up
from one robot trial to the next.

Introduces: the rebuilt cell varied by the seed.
Builds on: from_photo/01_boxes_against_wall.py.

- 1 to 3 columns, side by side from the left of the shelf, a few centimetres apart, never wider than the shelf;
- 1 to 3 boxes per column, each a closed shipping box of a real size (length 25-46 cm, depth 26-36 cm, height 22-52
  cm); a box above may be larger than the one under it and overhang it by a few centimetres, its centre always over
  the box below (so it stands);
- every column under the rack's first level.

Placing helper: `stack`, one call per box, bottom first. Not reproduced: a box leaning against the stack or the
wall; no helper leans one object against another.

    python examples/from_photo/02_variations.py [SEED]
"""
import random
import sys

from generator_jukebox import Client, engine_here, show_logs
from generator_jukebox.place import Scene

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1
MIN_PASSED = 1
rng = random.Random(SEED)

# The cell, as in 01_boxes_against_wall.py (Y up, metres; the wall at -z, the robot on +z).
RACK = dict(width=1.5, depth=0.6, level=1.2)
SHELF = dict(width=1.40, depth=0.55, thickness=0.03)
WALL = dict(width=2.0, height=1.8, thickness=0.10)
GAP = 0.01            # between a box's back and the shelf's back edge
MAX_STACK = 1.05      # column height limit: under the rack's first level (1.2 m) with room to grasp the top box
LENGTH, DEPTH, HEIGHT = (0.25, 0.46), (0.26, 0.36), (0.22, 0.52)


def draw_columns():
    """The boxes, column by column from the left, bottom first: (x of the centre, length, depth, height)."""
    columns, left = [], -SHELF["width"] / 2 + rng.uniform(0.02, 0.10)
    for _ in range(rng.randint(1, 3)):
        boxes, height = [], 0.0
        for level in range(rng.randint(1, 3)):
            length = round(rng.uniform(*LENGTH), 2)
            depth = round(rng.uniform(*DEPTH), 2)
            h = round(rng.uniform(*HEIGHT), 2)
            if height + h > MAX_STACK:
                break
            if level == 0:
                x = left + length / 2
            else:  # overhang one way or the other, its centre over the box below
                below = boxes[-1]
                x = below[0] + rng.uniform(-1, 1) * min(0.06, below[1] / 2 - 0.03)
            boxes.append((round(x, 3), length, depth, h))
            height += h
        right = max(b[0] + b[1] / 2 for b in boxes)
        if right > SHELF["width"] / 2 - 0.01:  # this column does not fit on the shelf: stop here
            break
        columns.append(boxes)
        left = right + rng.uniform(0.01, 0.06)
    return columns


show_logs(file=True)
pc = Client()
scene = Scene(pc, engine=engine_here(), seed=SEED, name="boxes against a wall, varied")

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

columns = draw_columns()
print("layout:", " | ".join(" / ".join(f"{l * 100:.0f}x{d * 100:.0f}x{h * 100:.0f}" for _, l, d, h in col)
                             for col in columns), "(cm, bottom box first)")
specs = [b for col in columns for b in col]
boxes = pc.instances([("containers/packaging/cardboard-box", dict(
    params={"length": length, "wid": depth, "hei": height, "topFlapAngle": 0, "tapeOn": True},
    seed=SEED * 100 + k))
    for k, (_, length, depth, height) in enumerate(specs)])
for (x, _, depth, _), carton in zip(specs, boxes):
    z = (z0 + z1) / 2 - SHELF["depth"] / 2 + GAP + depth / 2  # its back at the shelf's back edge
    scene.stack(shelf, [carton], at=(x, z))

scene.settle()
check = scene.check(remove=True)
scene.save(f"boxes_variations_s{SEED}/boxes_variations_s{SEED}.usda", self_contained=True)
if len(check["passed"]) < MIN_PASSED:
    sys.exit(f"{len(check['passed'])} items passed check(), at least {MIN_PASSED} expected")
