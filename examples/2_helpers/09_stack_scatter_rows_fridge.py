"""A family fridge stocked everywhere: on each glass shelf a column of lidded boxes with a grocery on top, rows of everyday groceries around it, the door's bins with
bottles and cartons standing in lanes, the crisper drawers filled loose with fruit and vegetables. The door is open
at 90 degrees.

Introduces: shelves() and rows(): lanes on shelves; several helpers on one shelf, one building on another (stack(),
then stack() again on the column, then rows() around it).
Builds on: 2_helpers/08_slots_dishwasher.py.

shelves() finds each support (height, size, clear height), rows() places lanes of upright items on it: the glass
shelves and the door bins (a door bin has no back wall, so it is a shelf with a lip, not a container). The crisper
drawers take loose produce: fill(). Shelves, bins and drawers are picked by the fridge generator's own part names; the
door is open at 90 degrees because rows() expects supports square to the axes.
"""

import math
import random
import re
import sys

from generator_jukebox import Client, engine_here, show_logs
from generator_jukebox.place import Scene

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1
MIN_PASSED = 90

show_logs(file=True)
pc = Client()
scene = Scene(pc, engine=engine_here(), seed=SEED, name="family fridge with door bins",
              res=0.002)  # a 2 mm placing grid: door bins are narrow
fridge = scene.add(pc.instance("appliances/kitchen/fridge-cv", preset="door-bins-heavy", params={"door.openAngle": 90},
                               seed=SEED))
names = [p[0] if isinstance(p, tuple) else p.name for p in fridge.parts]

# Products for the shelves and for the door (registry type, product preset).
INSIDE = [("containers/packaging/milk-cartons-juice-boxes", "carton-250ml-milk-brick"),
          ("containers/packaging/juice-box", "kids-brick-wrapped-straw"),
          ("containers/packaging/can", "beverage-330ml-citrus"),
          ("food/dishes/yoghurt", "classic-strawberry-125-g"),
          ("food/dishes/yoghurt", "glass-strawberry-pot-150-g"),
          ("food/dishes/butter", "cultured-butter-oval-tub"),
          ("containers/packaging/jar", "jam"),
          ("containers/packaging/glass-jar", "heritage-mustard"),
          ("containers/packaging/food-container", "glass-lock-box-clip-lid"),
          ("containers/packaging/tupperware", "mini-freezer-cyan")]
DOOR = [("containers/packaging/milk-cartons-juice-boxes", "carton-1l-whole-milk-gable"),
        ("containers/packaging/milk-cartons-juice-boxes", "carton-1l-orange-juice-gable-cap"),
        ("containers/packaging/tetrapak", "almond-milk"),
        ("containers/packaging/plastic-water-bottle", "sparkling-500-ml"),
        ("containers/packaging/bottle-studio", "amber-beer-longneck"),
        ("containers/packaging/can", "beverage-500ml-energy"),
        ("containers/packaging/jar", "pickle"),
        ("containers/packaging/glass-jar", "heritage-mustard"),
        ("containers/packaging/can", "beverage-330ml-citrus")]
PRODUCE = [["food/produce/apple", "food/produce/orange"], ["food/produce/bell-pepper", "food/produce/tomatoes"]]
STACKABLE = [("containers/packaging/tupperware", "mini-freezer-cyan"),          # flat lidded boxes, for columns
             ("containers/packaging/food-container", "glass-lock-box-clip-lid")]
size = {p: pc.dimensions(p[0], preset=p[1]).size for p in INSIDE + DOOR + STACKABLE}  # (width, height, depth), no download
rng = random.Random(SEED)
GAP = 0.002

# Glass shelves, the crisper drawers' glass cover included: lanes of products side by side, more offered than fits
# (rows() stops when the shelf is full).
shelves = scene.shelves(fridge, part=lambda n: re.search(r"-(shelf_-?\d+_(full|crisper_cover)_glass|liner_top)", n)
                        is not None)
glass = sorted({m.group(1) for n in names for m in [re.search(r"-(shelf_-?\d+_(?:full|crisper_cover)_glass)", n)] if m})
glass_y = {g: scene.shelves(fridge, part=lambda n, g=g: n.endswith(g))[0]["y"] for g in glass}  # each pane's top
for k, shelf in enumerate(s for s in shelves if 0.05 < s["clear"] < math.inf):  # the liner's top (open) is not a shelf
    width, deep = shelf["x"][1] - shelf["x"][0], shelf["z"][1] - shelf["z"][0]
    # A column first, as a person puts away leftovers: identical boxes one on the other against the front edge, at one
    # end of the shelf (left and right in turn), then one grocery on top of the column, at the same spot. rows() then
    # fills the rest of the shelf around it: it keeps out of objects already placed.
    pane = min(glass_y, key=lambda g: abs(glass_y[g] - shelf["y"]))
    on_pane = lambda n, pane=pane: n.endswith(pane)
    box = STACKABLE[k % len(STACKABLE)]
    w, h, d = size[box]
    high = min(2, int((shelf["clear"] - 0.01) // h))
    if high >= 1 and d < deep:
        spot = (shelf["x"][0] + 0.01 + w / 2 if k % 2 == 0 else shelf["x"][1] - 0.01 - w / 2, shelf["z"][1] - 0.01 - d / 2)
        column = pc.variations(box[0], high, preset=box[1], seed=SEED * 3000 + k)
        print(f"shelf {k} column:", scene.stack(fridge, column, at=spot, part=on_pane))
        room = shelf["clear"] - high * h - 0.01                    # left above the column, under the next shelf
        tops = [p for p in INSIDE if p not in STACKABLE and size[p][1] < room and size[p][0] < w and size[p][2] < d]
        if tops:
            top = rng.choice(tops)
            print(f"shelf {k} on the column:", scene.stack(fridge, pc.variations(top[0], 1, preset=top[1],
                                                                                 seed=SEED * 3100 + k), at=spot, part=on_pane))
    fits = [p for p in INSIDE if size[p][1] < shelf["clear"] - 0.01 and size[p][2] < deep]
    lanes, offered = [], 0.0
    while fits and offered < width * 1.3:
        p = rng.choice(fits)
        w, _, d = size[p]
        per_lane = int((deep + GAP) // (d + GAP)) + 2
        lanes.append(pc.variations(p[0], per_lane, preset=p[1], seed=SEED * 1000 + 50 * k + len(lanes)))
        offered += w + GAP
    print(f"shelf {k}:", scene.rows(fridge, lanes, shelf, gap=GAP))

# Door bins: each bin's floor found by shelves() from the bin and what is above it (the next bin's floor; the top of
# the door for the top bin), then rows(): one lane along the bin, items standing, more offered than fit.
egg_tray = [min(pt[1] for pt in (p[1] if isinstance(p, tuple) else p.points)) for p in fridge.parts
            if "-door_egg_tray" in (p[0] if isinstance(p, tuple) else p.name)]  # this preset puts one in a door bin
nbins = 1 + max(int(m.group(1)) for n in names for m in [re.search(r"-bin_0_(\d+)_", n)] if m)
for k in range(nbins):
    above = f"-bin_0_{k + 1}_floor" if k < nbins - 1 else "-door_r_gasket_rubber_top"
    found = [s for s in scene.shelves(fridge, part=lambda n, k=k, above=above: f"-bin_0_{k}_" in n or above in n,
                                      min_area=0.005) if 0.05 < s["clear"] < math.inf]   # not the part above
    if not found:
        print(f"door bin {k}: no floor found")
        continue
    shelf = min(found, key=lambda s: s["y"])
    if any(shelf["y"] <= y < shelf["y"] + shelf["clear"] for y in egg_tray):
        print(f"door bin {k}: holds the fridge's egg tray (rows() finds it blocked): left as it is")
        continue
    across = shelf["x"][1] - shelf["x"][0]  # a door bin is one lane wide: products narrower than the bin, any kind
    fits = [p for p in DOOR if size[p][1] < shelf["clear"] - 0.01 and size[p][0] < across - 0.02]
    rng.shuffle(fits)  # several kinds offered: the first that fits fills the bin, rows() skips the rest
    lanes = [pc.variations(p[0], 9, preset=p[1], seed=SEED * 7000 + 50 * k + j) for j, p in enumerate(fits[:3])]
    print(f"door bin {k} (clear {shelf['clear'] * 1000:.0f} mm):", scene.rows(fridge, lanes, shelf, gap=GAP))

# Crisper drawers: loose produce, one or two kinds a drawer, more offered than fits (fill() keeps under the cover).
drawers = sorted({m.group(1) for n in names for m in [re.search(r"-(drawer_\d+_\d+)_", n)] if m})
if not drawers:  # the generator's part names changed: say so, instead of a fridge with empty drawers
    sys.exit(f"fridge: no part named *-drawer_<row>_<col>_*; its parts: {sorted(names)[:12]}")
for k, d in enumerate(drawers):
    kinds = PRODUCE[k % len(PRODUCE)]
    items = [it for j, slug in enumerate(kinds) for it in pc.variations(slug, 14, seed=SEED * 9000 + 50 * k + j)]
    rng.shuffle(items)
    print(f"drawer {d}:", scene.fill(fridge, items, part=lambda n, d=d: f"-{d}_" in n, stop_after_misses=6))

scene.settle()
check = scene.check(remove=True)
scene.save(f"stack_scatter_rows_fridge_s{SEED}.usda")
if len(check["passed"]) < MIN_PASSED:
    sys.exit(f"{len(check['passed'])} items passed check(), at least {MIN_PASSED} expected")
