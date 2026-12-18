"""Fastener bins: a tote bin of identical M10 hex bolts, settled (single-part bin picking).

Introduces: fill() with many identical parts (bin picking).
Builds on: 2_helpers/02_fill_tote.py.
"""

import sys

from generator_jukebox import Client, engine_here, show_logs
from generator_jukebox.place import Scene

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1
MIN_PASSED = 110

show_logs(file=True)
pc = Client()
scene = Scene(pc, engine=engine_here(), seed=SEED, name="bin of bolts")

bin_ = scene.add(pc.instance("containers/packaging/tote-bin", seed=SEED))
bolt = pc.instance("hardware/fasteners/screw", preset="din933-m10x50", seed=SEED * 100 + 1)  # one part, many copies

scene.fill(bin_, [bolt] * 160)

scene.release([bin_])  # a robot or a conveyor can move it: a free body
scene.settle()
check = scene.check(remove=True)
scene.save(f"fill_identical_parts_s{SEED}.usda")
if len(check["passed"]) < MIN_PASSED:
    sys.exit(f"{len(check['passed'])} items passed check(), at least {MIN_PASSED} expected")
