"""Pallets: mixed cardboard boxes palletized in flat layers, as a palletizing robot builds them
(depalletizing start state).

Introduces: palletize(): flat layers, biggest first.
Builds on: 2_helpers/05_stack.py.
"""

import sys

from generator_jukebox import Client, engine_here, show_logs
from generator_jukebox.place import Scene

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1
MIN_PASSED = 18

show_logs(file=True)
pc = Client()
scene = Scene(pc, engine=engine_here(), seed=SEED, name="boxes on a pallet")

pallet = scene.add(pc.instance("industrial/equipment/pallet", preset="iso-1200-1000", seed=SEED))

boxes = []
for preset, n in [("moving-medium", 14), ("parcel-small", 18)]:  # sizes within 12% of each preset
    boxes += pc.variations("containers/packaging/cardboard-box", n, preset=preset, jitter=0.12, seed=SEED * 100 + n)
scene.palletize(pallet, boxes, height_limit=1.2)  # flat layers, biggest first, each box turned 0 or 90 degrees

scene.release([pallet])  # a robot or a conveyor can move it: a free body
scene.settle()
check = scene.check(remove=True)
scene.save(f"palletize_s{SEED}.usda")
if len(check["passed"]) < MIN_PASSED:
    sys.exit(f"{len(check['passed'])} items passed check(), at least {MIN_PASSED} expected")
