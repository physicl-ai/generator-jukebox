"""A table set with tableware found in the registry's catalogue, not named in the script.

Introduces: families(), describe(), dimensions(): choosing generators and presets by what they make; status=None
(every generator, not only those reviewed as ready).
Builds on: 1_basics/02_variations.py.

The script walks the catalogue to the tableware sub-family, and from the seed picks 4 generators, each with a preset
whose size suits a table setting (dimensions() answers without a download), then scatters 4 variations of each.
Another seed, another table setting.

    python examples/1_basics/03_from_the_catalogue.py [SEED]
"""

import random
import sys

from generator_jukebox import Client, engine_here, format_families, show_logs
from generator_jukebox.place import Scene

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 42
TYPES, EACH = 4, 4      # generators chosen, variations of each
MIN_PASSED = 12         # of 16


def suits_a_table(size):
    """Small enough to set on a table, and not so tall and narrow that it tips (size: x, y up, z; metres)."""
    width, height, depth = size
    footprint = max(width, depth)
    return 0.03 <= footprint <= 0.18 and height <= 0.25 and height <= 2.5 * min(width, depth)


def holds_liquid(d, preset):
    """A preset with an open liquid (a "...Fill" level above 0, not switched off): it must stand upright, since its
    liquid is part of the rigid mesh. Read from the generator's own parameter names: no registry flag says it yet."""
    values = {p.get("key") or p.get("id"): p.get("default") for p in d.get("parameters", [])}
    values.update(next((p.get("values") or {} for p in d.get("presets", []) if p["name"] == preset), {}))
    filled = any(k.lower().endswith("fill") and type(v) in (int, float) and v > 0 for k, v in values.items())
    return filled and all(v is not False for k, v in values.items() if k.startswith("show"))


show_logs(file=True)
pc = Client()
rng = random.Random(SEED)

# family -> sub-family -> generators. status=None: every generator, ready or not; the default (ready only) leaves
# too few in decor/tableware for a table setting today
tree = pc.families(category="decor", status=None)
print(format_families(tree))
tableware = tree["decor"]["decor/tableware"]

standing, lying = [], []
for o in rng.sample(tableware, len(tableware)):
    d = pc.describe(o.slug)                     # parameters and presets
    presets = [p["name"] for p in d.get("presets", [])] or [None]
    preset = next((p for p in rng.sample(presets, len(presets))
                   if suits_a_table(pc.dimensions(o.slug, preset=p).size)), "none")
    if preset == "none":
        print(f"  {o.slug}: no preset suits a table, skipped")
        continue
    upright = holds_liquid(d, preset)
    print(f"  {o.slug}: preset {preset}{', holds a liquid: upright' if upright else ''}")
    (standing if upright else lying).extend(pc.variations(o.slug, EACH, preset=preset, seed=SEED))
    if len(standing) + len(lying) == TYPES * EACH:
        break

scene = Scene(pc, engine=engine_here(), seed=SEED, name="tableware from the catalogue")
table = scene.add(pc.instance("furniture/tables/tables", params={"length": 1.4, "width": 0.8, "height": 0.75},
                              seed=SEED))
region = (-0.6, 0.6, -0.3, 0.3)
scene.scatter(table, standing, region=region, orientation="upright")
scene.scatter(table, lying, region=region)   # any pose physics keeps: a glass on its rim, a bottle lying

scene.settle()
check = scene.check(remove=True)
scene.save(f"from_the_catalogue_s{SEED}.usda")
if len(check["passed"]) < MIN_PASSED:
    sys.exit(f"{len(check['passed'])} items passed check(), at least {MIN_PASSED} expected")
