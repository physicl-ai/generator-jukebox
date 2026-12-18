"""Rebuilt from a photo: six closed cardboard boxes in three stacks of two on the bottom shelf of a metal shelving
frame, against a white wall, in front of a robot arm (a picking test cell).

Introduces: a real setup rebuilt from one photo: elements matched to generators, sizes measured.
Builds on: 2_helpers/05_stack.py.

What the photo shows, and what the registry has for it:

    element                      registry generator                       guessed size (metres)
    6 closed cardboard boxes     containers/packaging/cardboard-box       see BOXES (from pixel widths; middle = 0.30)
    metal shelving frame         industrial/equipment/storage-rack        one bay 1.5 x 0.6 m, aluminium colour, no
                                                                           pallets or boxes; first level 1.2 m up
    low white bottom shelf       architecture/shell/floor (a thin slab)   1.40 x 0.03 x 0.55, between the uprights
                                   (the rack's ground level has no deck: pallets stand on the floor)
    white wall behind            architecture/shell/wall-studio, plaster  2.0 x 1.8, 0.10 thick
    "FRAGILE / UPWARD" labels    none (cardboard-box has tape, no labels) left out
    robot arm                    Isaac's own asset, not a registry object left out

Scale: the middle stack's boxes are taken as 30 cm wide (a standard small shipping box); every other size follows from
its width and height in pixels against that one (0.15 cm per pixel). Depths are not visible: 30 to 35 cm, the usual
proportions. The boxes are closed (flaps down, taped), so `topFlapAngle` 0.

Placing helper: `stack`, one call per box, so a top box can overhang the one under it as in the photo (`palletize`
would repack them into layers, `scatter` never puts one on another).

    python examples/from_photo/01_boxes_against_wall.py [SEED]
"""
import sys

from generator_jukebox import Client, engine_here, show_logs
from generator_jukebox.place import Scene

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1
MIN_PASSED = 4

# Registry frame: Y up, metres. The rack runs along x, its back (and the wall) at -z, the camera (and the robot) on
# the +z side.
RACK = dict(width=1.5, depth=0.6, level=1.2)   # bay width and depth (the generator's minimums), first level height
SHELF = dict(width=1.40, depth=0.55, thickness=0.03)  # the white board between the uprights
WALL = dict(width=2.0, height=1.8, thickness=0.10)
GAP = 0.01  # between a box's back and the rack's back
# Boxes, column by column from the left, bottom box first: x of the box's centre, then length (along x), depth (along
# z), height. From the photo: left column a 35 x 30 cm box under a tall 43 x 51 cm one shifted 5 cm to the left;
# middle column two 30 cm cubes; right column a 30 cm box under a 44 x 49 cm one overhanging it to the right.
# Columns 5 mm apart: a top box reaching over the next column would rest on it (stack puts a box on whatever is under
# its footprint), and the three columns would become one tower.
BOXES = [
    [(-0.33, 0.35, 0.30, 0.30), (-0.37, 0.43, 0.35, 0.51)],
    [(0.00, 0.30, 0.30, 0.30), (0.00, 0.30, 0.30, 0.32)],
    [(0.31, 0.30, 0.32, 0.28), (0.38, 0.44, 0.35, 0.49)],
]

show_logs(file=True)
pc = Client()
scene = Scene(pc, engine=engine_here(), seed=SEED, name="boxes against a wall")

# The shelving frame: one bay, aluminium uprights and beams, its first level well above the stacks; no pallets, boxes,
# barriers or back bracing (the white wall is behind it).
ALU = "#d6dadf"  # bright aluminium
rack = scene.add(pc.instance("industrial/equipment/storage-rack", preset="empty-rack", params={
    "numBays": 1, "numLevels": 2, "bayWidth": RACK["width"], "rackDepth": RACK["depth"],
    "levelHeight": RACK["level"], "uprightColor": ALU, "beamColor": ALU,
    "bracingColor": ALU, "showBackBracing": False, "showPallets": False, "showBoxes": False, "showBarriers": False,
    "metalness": 1.0, "roughness": 0.22}, seed=SEED), name="shelving")
pts, _ = rack.mesh()
x0, x1, z0, z1 = pts[:, 0].min(), pts[:, 0].max(), pts[:, 2].min(), pts[:, 2].max()
shelf = scene.add(pc.instance("architecture/shell/floor", params={
    "overallWidth": SHELF["width"], "overallDepth": SHELF["depth"], "overallHeight": SHELF["thickness"],
    "surfaceColor": "#f2f2f0", "surfaceRoughness": 0.5, "showPlanks": False}, seed=SEED),
    position=((x0 + x1) / 2, 0.0, (z0 + z1) / 2), name="bottom_shelf")
wall_z = z0  # the wall stands against the rack's back
scene.add(pc.instance("architecture/shell/wall-studio", preset="aged-plaster", params={
    "wallWidth": WALL["width"], "wallHeight": WALL["height"], "wallThickness": WALL["thickness"],
    "doorEnabled": False, "windowsEnabled": False, "plColor": "#ecebe7", "plStain": "#ecebe7", "plCracks": 0},
    seed=SEED),
    position=(0.0, 0.0, wall_z - WALL["thickness"] / 2), name="wall")

# The boxes, stacked column by column, bottom first.
specs = [b for column in BOXES for b in column]
boxes = pc.instances([("containers/packaging/cardboard-box", dict(
    params={"length": length, "wid": depth, "hei": height, "topFlapAngle": 0, "tapeOn": True},
    seed=SEED * 10 + k))
    for k, (_, length, depth, height) in enumerate(specs)])
for (x, _, depth, _), carton in zip(specs, boxes):
    z = (z0 + z1) / 2 - SHELF["depth"] / 2 + GAP + depth / 2  # its back at the shelf's back edge
    scene.stack(shelf, [carton], at=(x, z))

scene.settle()
check = scene.check(remove=True)
scene.save(f"boxes_against_wall_s{SEED}/boxes_against_wall_s{SEED}.usda", self_contained=True)
if len(check["passed"]) < MIN_PASSED:
    sys.exit(f"{len(check['passed'])} items passed check(), at least {MIN_PASSED} expected")
