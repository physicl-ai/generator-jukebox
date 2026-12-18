"""Kitchen put-away: dirty dishes dropped in a kitchen sink (pi0.5 'dishes in the sink').

Introduces: fill(part=): one part of a holder, picked by the generator's part names.
Builds on: 2_helpers/03_fill_identical_parts.py.

The basin is picked by the sink generator's own part names (another generator would need others); everything
else the helpers find from the geometry.
"""

import sys

from generator_jukebox import Client, engine_here, show_logs
from generator_jukebox.place import Scene

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1
MIN_PASSED = 4

show_logs(file=True)
pc = Client()
scene = Scene(pc, engine=engine_here(), seed=SEED, name="dishes in a sink")

sink = scene.add(pc.instance("fixtures/bathroom/kitchen-sinks-faucets", preset="drop-in", seed=SEED))

dishes = [pc.instance("decor/tableware/tableware", preset=p, seed=SEED * 100 + k)
          for k, p in enumerate(["dinner-plate", "dessert-plate", "cereal-bowl", "coffee-cup"])]
dishes += [pc.instance("decor/tableware/glass", seed=SEED * 100 + 3),
           pc.instance("decor/tableware/fork-studio", preset="classic-dinner", seed=SEED * 100 + 4)]

basin = lambda n: n.startswith(("Basin shell", "Perforated basket", "Rolled strainer", "Basket center"))
scene.fill(sink, dishes, part=basin)  # the basin and its drain strainer, not the faucet

scene.settle()
check = scene.check(remove=True)
scene.save(f"fill_sink_part_s{SEED}.usda")
if len(check["passed"]) < MIN_PASSED:
    sys.exit(f"{len(check['passed'])} items passed check(), at least {MIN_PASSED} expected")
