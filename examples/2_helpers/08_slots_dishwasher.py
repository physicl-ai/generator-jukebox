"""Dishwasher loading: plates upright in the slots of the lower rack, glasses and cups upside down on the upper
rack.

Introduces: slots() in a wire rack; items upside down; fine colliders for a holder.
Builds on: 2_helpers/07_compartments_drawer.py.

The racks are picked by the dishwasher generator's own part name ("Welded coated-wire basket"; the lower rack is
the tallest of them); the slots are found from the rack's wires.
"""

import sys

from generator_jukebox import Client, engine_here, show_logs
from generator_jukebox.place import Scene

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1
MIN_PASSED = 13

show_logs(file=True)
pc = Client()
scene = Scene(pc, engine=engine_here(), seed=SEED, name="dishwasher loaded with plates")

# A different dishwasher for each seed: four presets of the registry's dishwasher, door open, racks empty. (The
# generator only builds its cutlery basket around its own dishes, so the basket is left out for now.)
PRESETS = ["freestanding-white-open", "integrated-graphite-open", "family-xl-86-cm", "slimline-45-cm-stainless"]
EMPTY = {"loaded": False, "doorAngle": 90}
dw = scene.add(pc.instance("appliances/kitchen/dishwasher-studio", preset=PRESETS[(SEED - 1) % len(PRESETS)],
                           params=EMPTY, seed=SEED),
               colliders="fine")  # its wire racks: fine colliders, placed against and simulated
lower = scene.tallest(dw, "Welded coated-wire basket")
upper = [i for i, (n, _, _) in enumerate(dw.parts) if n.startswith("Welded coated-wire basket") and i not in lower]
if not upper:  # the names are the generator's own: say so when they have changed, with what it has now
    sys.exit(f"{dw.name}: no second 'Welded coated-wire basket'; its parts: {sorted({n for n, _, _ in dw.parts})[:30]}")

# Lower rack: plates upright in the slots found from the rack's wires.
plates = pc.variations("decor/tableware/dining-plate", 12, seed=SEED * 100 + 5)
scene.slots(dw, plates, part=lower)

# Upper rack: glasses and cups upside down between the tines.
TW = "decor/tableware/tableware"
glasses = (pc.variations(TW, 4, preset="tumbler", seed=SEED * 100 + 6)
           + pc.variations(TW, 4, preset="stemless-cup", seed=SEED * 100 + 7)
           + pc.variations(TW, 2, preset="coffee-cup", seed=SEED * 100 + 8))
top = dw.mesh(upper)[0][:, 1].max()  # a wire rack is an open support: glasses rest on its wires, below its rim + 20 cm
scene.fill(dw, glasses, part=upper, rotations="upside-down", height_limit=top + 0.20, inset=0.02, min_support=0.06)

scene.settle(timestep=0.001, seconds=1.5)  # a finer step: thin wires
check = scene.check(remove=True)
scene.save(f"slots_dishwasher_s{SEED}.usda")
if len(check["passed"]) < MIN_PASSED:
    sys.exit(f"{len(check['passed'])} items passed check(), at least {MIN_PASSED} expected")
