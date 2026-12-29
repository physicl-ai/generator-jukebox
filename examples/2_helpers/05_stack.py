"""Stacks: plates, nested bowls, and drinks in open cardboard trays, each tray standing on the bottles below it.

Introduces: stack() at a spot: each item comes to rest on whatever the scene's map has there (the counter, a plate,
the tops of six bottles); a placed tray as fill()'s container, its height_limit over the rim for bottles that stand out.
Builds on: 2_helpers/01_scatter_distractors.py, 2_helpers/02_fill_tote.py.
Varies with the seed: the drink (water bottles or juice bricks), the number of trays (2 or 3), the plates and bowls.

Two layers of loose bottles tip over, and one juice brick does not stand on another (its folded top is a ridge): the
tray is the flat base of the next layer, and its walls hold the drinks up. A robot unpacks it from the top.

Who decides what:
  the jukebox (from the geometry)   the height each item and tray rests at, where the drinks stand in a tray and how
                                    many fit, settle, check
  this script (by hand)             the three spots on the counter, the tray's size (3 x 2 drinks and 3 cm to spare)
"""

import random
import sys

from generator_jukebox import Client, engine_here, show_logs
from generator_jukebox.place import Scene

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1
MIN_PASSED = 18                      # 6 plates, 4 bowls, 2 trays of 3 drinks at least
rng = random.Random(SEED)

show_logs(file=True)
pc = Client()
scene = Scene(pc, engine=engine_here(), seed=SEED, name="stacks on a counter")

counter = scene.add_box((0.9, 0.04, 0.6), position=(0.0, 0.88, 0.0))  # top at 0.90 m

plates = pc.variations("decor/tableware/tableware", 6, preset="dinner-plate", seed=SEED * 100 + 1)
bowls = pc.variations("decor/tableware/tableware", 4, preset="cereal-bowl", seed=SEED * 100 + 2)
scene.stack(counter, plates, at=(-0.27, 0.0))
scene.stack(counter, bowls, at=(0.0, 0.0))

# A pack of drinks: one product, in open-top trays (a half-slotted carton, 7 cm high) that show most of it.
slug, look = rng.choice([("containers/packaging/plastic-water-bottle", {}),
                         ("containers/packaging/juice-box", {"preset": "kids-brick-wrapped-straw"})])
drink = pc.instance(slug, seed=SEED * 100 + 3, **look)
width, height, depth = pc.dimensions(slug, seed=SEED * 100 + 3, **look).size
tray = pc.instance("containers/packaging/cardboard-box", preset="parcel-small", seed=SEED, params={
    "boxStyle": "hsc", "hasTopFlaps": False, "tapeOn": False, "thickness": 0.003,
    "length": round(3 * width + 0.03, 3), "wid": round(2 * depth + 0.03, 3), "hei": 0.07})
for _ in range(rng.randint(2, 3)):
    scene.stack(counter, [tray], at=(0.27, 0.0))               # on the counter, then on the drinks of the tray below
    on = scene.placed()[-1]
    floor = on.mesh()[0][:, 1].min()
    r = scene.fill(on, [drink] * 6, height_limit=floor + height + 0.03)  # world height: they stand out of the tray
    print(f"tray: {r.placed} of 6 drinks")

scene.settle()
check = scene.check(remove=True)
print(f"check: {len(check['passed'])} passed, {len(check['failed'])} removed")
scene.save(f"stack_s{SEED}.usda")
if len(check["passed"]) < MIN_PASSED:
    sys.exit(f"{len(check['passed'])} items passed check(), at least {MIN_PASSED} expected")
