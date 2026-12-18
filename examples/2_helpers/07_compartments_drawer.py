"""Inside drawers: forks and knives sorted into the compartments of a cutlery organiser in an open drawer.

Introduces: compartments() to find the pockets of a tray, then fill() each; add_boxes.
Builds on: 2_helpers/04_fill_sink_part.py.

The drawer is picked by the cabinet generator's own part names and its height; the compartments are found from
the tray's walls.
"""

import sys

from generator_jukebox import Client, engine_here, show_logs
from generator_jukebox.place import Scene, tray_boxes

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1
MIN_PASSED = 13

show_logs(file=True)
pc = Client()
scene = Scene(pc, engine=engine_here(), seed=SEED, name="cutlery in a drawer")

cab = scene.add(pc.instance("furniture/storage/bedside-cabinet", preset="open-drawer-study", seed=SEED))
# The top drawer (both are pulled out; the top one is the one a robot sees into): every drawer part in the height
# band of the highest drawer bottom.
names = ("Bottom", "Front", "Back", "Dovetail", "Brass", "Handle")
floor = max(p[:, 1].min() for n, p, _ in cab.parts if n == "Bottom")
drawer = [i for i, (n, p, _) in enumerate(cab.parts) if n.startswith(names) and p[:, 1].min() >= floor - 0.02]
if not drawer:  # the names are the generator's own: say so when they have changed, with what it has now
    sys.exit(f"{cab.name}: no drawer parts; its parts: {sorted({n for n, _, _ in cab.parts})[:30]}")

# A cutlery organiser on the drawer's floor: a 40 x 32 cm tray, 5 cm deep, four compartments (the registry has no
# organiser yet, so the jukebox builds one from boxes; each wall is an exact collider).
bottom = max((p for n, p, _ in cab.parts if n == "Bottom"), key=lambda p: p[:, 1].min())
lo, hi = bottom.min(0), bottom.max(0)
centre = ((lo[0] + hi[0]) / 2, hi[1], (lo[2] + hi[2]) / 2)
tray = scene.add_boxes(tray_boxes((0.40, 0.05, 0.32), columns=4), position=centre, name="organiser")
compartments = scene.compartments(tray)  # found from the tray's walls, left to right

# One kind per compartment, every piece within +-8% of its preset (the registry has no spoon generator yet).
def kind(slug, presets, n=6):
    per = n // len(presets)
    return [piece for k, p in enumerate(presets)
            for piece in pc.variations(slug, per, preset=p, seed=SEED * 100 + 10 * k)]

kinds = [kind("decor/tableware/fork-studio", ["classic-dinner"]),
         kind("decor/tableware/fork-studio", ["salad", "dessert"]),
         kind("decor/tableware/knife", ["table-classic", "butter-classic"]),
         kind("decor/tableware/knife", ["steak-black"])]
for compartment, pieces in zip(compartments, kinds):
    scene.fill(tray, pieces, region=compartment)  # lengthwise in its compartment: only that way fits

scene.settle()
check = scene.check(remove=True)
scene.save(f"compartments_drawer_s{SEED}.usda")
if len(check["passed"]) < MIN_PASSED:
    sys.exit(f"{len(check['passed'])} items passed check(), at least {MIN_PASSED} expected")
