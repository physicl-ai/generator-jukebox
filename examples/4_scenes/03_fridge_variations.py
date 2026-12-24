"""A family of packed fridges from one script: change the seed, and everything changes. The fridge itself (one door
or French doors, hinge side, size, colour, shelves, door bins, crisper drawers, freezer), what it holds (a
different set of products each seed: dairy, deli, sushi, leftovers, jars, drinks, fruit and vegetables), and how it is
arranged. Every shelf, door bin and drawer is filled to what it takes. Run it for seeds 1..N: N different starting
scenes from the same code, no model in the loop.

    python examples/4_scenes/03_fridge_variations.py [SEED]

Introduces: varying the holder itself (a generator's parameters drawn from the seed, the helpers finding its new
geometry each time), products drawn per seed from a catalogue list, and a shared product pool requested once, in
parallel, before anything is placed.
Builds on: 2_helpers/09_stack_scatter_rows_fridge.py (the same helpers: shelves(), stack(), rows(), fill()).

Varies with the seed: the holder (family, size, layout, look), the contents (which products), the amount (every
support filled to capacity, offered more than fits), the arrangement (which kinds on which shelf, lane order, the
leftovers column, the helpers' own seeded choices).

The pool: the products this seed uses, VARIANTS variations each, asked for in one instances() call (sent in parallel)
and reused by every shelf, bin and drawer. Variation seeds depend on POOL_EVERY: a product used again by a later seed
is the same object (already generated and downloaded) within a batch of seeds.

Who decides what:
- generator-jukebox, from the geometry: where each shelf, bin, tray and drawer floor is and how much room is above it
  (shelves()), which items fit and where (stack(), rows(), fill()), what rests and passes check().
- this script, by hand: the fridge parameter ranges, the product lists, and the parts it picks by the fridge
  generator's own part names (*-shelf_<n>_full_*, *-bin_<d>_<k>_*, *-drawer_<r>_<c>_*, *-door_egg_tray): another
  fridge generator, or renamed parts, breaks the script.

Closed, then open: everything is placed and validated (settle(), check()) with the doors CLOSED, so that every item fits
in the fridge as it is used (the door bins and what stands in them reach into the cabinet). The scene is then shown
with the doors OPEN: a second fridge, the same but for its doors, and the door items moved by hand with their door
(see the two WARNING blocks), then settle() and check() again.
"""

import math
import random
import re
import sys

import numpy as np

from generator_jukebox import Client, engine_here, show_logs
from generator_jukebox.place import Scene

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1
POOL_EVERY = 50                     # seeds sharing variation seeds (a product used again is the same object)
VARIANTS = 2                        # variations of each product in the pool
MIN_PASSED = 80                     # the emptiest of seeds 1-16 keeps 90 items
rng = random.Random(SEED)

show_logs(file=True)
pc = Client()
scene = Scene(pc, engine=engine_here(), seed=SEED, name="fridge variations",
              res=0.002)  # a 2 mm placing grid: door bins are narrow

# The fridge, drawn from the seed. The family alternates with the seed (odd: French doors, even: one door), so any
# run of seeds shows both; everything else is drawn.
SLUG = "appliances/kitchen/fridge-cv"
french = SEED % 2 == 1
height = rng.uniform(1.0, 1.6)
bin_depth = rng.uniform(0.09, 0.13)
FRIDGE = {"fridge.archetype": "french" if french else "single",
          "fridge.cavityWidth": round(rng.uniform(0.70, 0.82) if french else rng.uniform(0.52, 0.72), 3),
          "fridge.cavityHeight": round(height, 3),
          "fridge.cavityDepth": round(rng.uniform(0.46, 0.62), 3),
          "shelves.count": rng.randint(2, max(2, min(5, int(height / 0.3)))),
          "shelves.type": rng.choice(["glass", "glass", "solid"]),
          "shelves.frontGap": round(min(0.12, bin_depth + 0.02), 3),    # shelves stop short of the closed door's bins
          "door.binRows": rng.randint(2, 4),                             # few rows: room for bottles and cartons
          "door.binStyle": rng.choice(["tray", "rail", "mixed"]),
          "door.binDepth": round(bin_depth, 3),
          "door.binHeight": round(rng.uniform(0.08, 0.14), 3),
          "door.binWidthFrac": round(rng.uniform(0.82, 0.95), 3),
          "door.eggTray": False,                    # fill() cannot set eggs upright in its cups: no empty tray shown
          "door.dispenser": french and rng.random() < 0.5,
          "drawers.count": rng.choice([1, 1, 2]),
          "drawers.columns": rng.choice([1, 2]),
          "drawers.height": round(rng.uniform(0.15, 0.24), 3),
          "freezer.enabled": rng.random() < 0.5,
          "freezer.type": rng.choice(["single-drawer", "double-drawer", "door"]),
          "freezer.height": round(rng.uniform(0.30, 0.50), 3),
          "hinge.side": rng.choice(["right", "left"]),
          "door.openAngle": 0,                                            # closed while placing (see the docstring)
          # its look: none of these changes the parts the script picks
          "fridge.bodyColor": rng.choice(["#eceef0", "#f1e9d2", "#2b2d30", "#a7abb0", "#b8322a", "#a7d7c5", "#2e3b5c",
                                          "#ecd27a"]),     # white, cream, graphite, steel, retro red, mint, navy, butter
          "fridge.linerColor": rng.choice(["#fafafa", "#eef1f4", "#f5f1e8"]),
          "interior.backStyle": rng.choice(["flat", "recessed", "ribbed"]),
          "interior.fanStyle": rng.choice(["none", "round", "rectangular"]),
          "interior.lightStyle": rng.choice(["none", "ceiling-panel", "side-panel", "dual-panel"]),
          "shelves.supportStyle": rng.choice(["none", "ledges"]),       # side rails reach into the shelves' width
          "drawers.frontStyle": rng.choice(["clear", "tinted", "solid"]),
          "drawers.handleStyle": rng.choice(["none", "recessed", "bar"]),
          "door.handleStyle": rng.choice(["bar", "pocket", "integrated", "pro"]),
          "door.hardwareFinish": rng.choice(["stainless", "aluminium", "painted"]),
          "fridge.showFeet": rng.random() < 0.5}
OPEN_ANGLE = rng.randint(85, 115)                                        # how wide the doors are shown open
PRESET = "french-door-family" if french else "door-bins-heavy"
print("fridge:", FRIDGE)
print(f"family: {FRIDGE['fridge.archetype']}, hinge: {FRIDGE['hinge.side']}, shown open at {OPEN_ANGLE} degrees")

# Products (registry type, product preset), drawn per seed from these lists.
SHELF = [("food/dishes/yoghurt", "classic-strawberry-125-g"), ("food/dishes/yoghurt", "natural-12-x-125-g-carton"),
         ("food/dishes/yoghurt", "greek-yoghurt-500-g"), ("food/dishes/yoghurt", "kids-strawberry-6-x-100-g-tray"),
         ("food/dishes/yoghurt", "tall-skyr-blueberry-160-g"), ("food/dishes/yoghurt", "four-glass-pots-in-carton"),
         ("food/dishes/yoghurt", "family-vanilla-1-kg"), ("food/dishes/butter", "cultured-butter-oval-tub"),
         ("containers/packaging/meat-container", "bacon"), ("containers/packaging/meat-container", "steak"),
         ("containers/packaging/meat-container", "sausage"), ("containers/packaging/meat-container", "mince-family"),
         ("containers/packaging/meat-container", "charcuterie"), ("containers/packaging/meat-container", "drumstick"),
         ("containers/packaging/meat-container", "patties"), ("food/dishes/japanese-maki", "california"),
         ("food/dishes/japanese-maki", "party-platter"), ("food/dishes/japanese-maki", "salmon-maki"),
         ("containers/packaging/food-container", "glass-lock-box-clip-lid"),
         ("containers/packaging/food-container", "steel-lunch-box-clip-lid"),
         ("containers/packaging/food-container", "domed-lid-acrylic-bowl"),
         ("containers/packaging/tupperware", "round-clip-lock-mint"), ("containers/packaging/tupperware", "tall-deli-red"),
         ("containers/packaging/tupperware", "oval-soup-coral"), ("containers/packaging/jar", "jam"),
         ("containers/packaging/jar", "sauce"), ("containers/packaging/glass-jar", "olive-delicatessen"),
         ("containers/packaging/glass-jar", "tomato-passata"), ("containers/packaging/glass-jar", "clamp-top-gherkins"),
         ("containers/packaging/can", "food-400g-tomato"), ("containers/packaging/tetrapak", "cooking-cream"),
         ("containers/packaging/tetrapak", "iced-coffee"), ("containers/packaging/cartons-milk-juice", "milk-school")]
DOOR = [("containers/packaging/bottle-studio", "amber-beer-longneck"),
        ("containers/packaging/bottle-studio", "orange-juice-pet"),
        ("containers/packaging/bottle-studio", "hdpe-dairy-bottle"),
        ("containers/packaging/bottle-studio", "traditional-milk-glass"),
        ("containers/packaging/bottle-studio", "swing-top-mineral"),
        ("containers/packaging/bottle-studio", "spring-water-pet"),
        ("containers/packaging/bottle-studio", "cola-contour-pet"),
        ("containers/packaging/bottle-studio", "bordeaux-wine"), ("containers/packaging/bottle", "soda330"),
        ("containers/packaging/bottle", "wine750"), ("containers/packaging/cartons-milk-juice", "juice-orange-1l"),
        ("containers/packaging/cartons-milk-juice", "milk-whole-quart"),
        ("containers/packaging/cartons-milk-juice", "juice-apple-1l"),
        ("containers/packaging/cartons-milk-juice", "milk-two-pct"),
        ("containers/packaging/cartons-milk-juice", "juice-tomato-1l"),
        ("containers/packaging/tetrapak", "oat-milk"), ("containers/packaging/tetrapak", "almond-milk"),
        ("containers/packaging/tetrapak", "soy-milk"), ("containers/packaging/tetrapak", "coconut-water"),
        ("containers/packaging/plastic-water-bottle", "sparkling-500-ml"),
        ("containers/packaging/plastic-water-bottle", "mini-330-ml"),
        ("containers/packaging/can", "beverage-330ml-citrus"), ("containers/packaging/can", "beverage-500ml-energy"),
        ("containers/packaging/jar", "pickle"), ("containers/packaging/glass-jar", "heritage-mustard"),
        ("containers/packaging/glass-jar", "orange-marmalade")]
STACKABLE = [("containers/packaging/tupperware", "square-aqua-compact"),   # flat lidded boxes, for the column
             ("containers/packaging/tupperware", "lunch-rectangle-yellow"),
             ("containers/packaging/tupperware", "reference-clip-lock-blue"),
             ("containers/packaging/food-container", "bamboo-lid-box")]
PRODUCE = [("food/produce/apple", None), ("food/produce/orange", None), ("food/produce/bell-pepper", None),
           ("food/produce/tomatoes", None), ("food/produce/carrots", "nantes"), ("food/produce/citrus", "lisbon-lemon"),
           ("food/produce/citrus", "persian-lime"), ("food/produce/citrus", "clementine"),
           ("food/produce/pear", "conference"), ("food/produce/concombres-courgettes", "english-cucumber"),
           ("food/produce/concombres-courgettes", "green-zucchini"), ("food/produce/mango", "ripe")]

shelf_kinds = rng.sample(SHELF, rng.randint(8, 12))
door_kinds = rng.sample(DOOR, rng.randint(5, 8))
column_kind = rng.choice(STACKABLE)
produce_kinds = rng.sample(PRODUCE, rng.randint(3, 5))
used = list(dict.fromkeys(shelf_kinds + door_kinds + [column_kind]))
size = {p: pc.dimensions(p[0], preset=p[1]).size for p in used}          # (width, height, depth), no download
print("products:", ", ".join(f"{s.split('/')[-1]}:{p}" for s, p in used))
print("produce:", ", ".join(f"{s.split('/')[-1]}:{p or 'default'}" for s, p in produce_kinds))

# The closed fridge, the open one (for the end), and the pool, in one call sent in parallel.
pool_seed = 1 + (SEED - 1) // POOL_EVERY
asks = [("fridge", (SLUG, {"preset": PRESET, "params": FRIDGE, "seed": SEED})),
        ("fridge open", (SLUG, {"preset": PRESET, "params": {**FRIDGE, "door.openAngle": OPEN_ANGLE}, "seed": SEED}))]
asks += [(p, (p[0], {"preset": p[1], "seed": pool_seed * 100 + i})) for p in used for i in range(VARIANTS)]
asks += [(p, (p[0], {**({"preset": p[1]} if p[1] else {}), "seed": pool_seed * 100 + i}))
         for p in produce_kinds for i in range(4)]
got = pc.instances([a for _, a in asks], on_error="reseed")
pool = {}
for (key, _), inst in zip(asks, got):
    pool.setdefault(key, []).append(inst)
fridge = scene.add(pool.pop("fridge")[0])
names = [n for n, _, _ in fridge.parts]
GAP = 0.002

# ######################################################################################################################
# WARNING - HAND WORK, OUTSIDE GENERATOR-JUKEBOX (1 of 2): HOW EACH PART MOVES WHEN THE DOORS OPEN.
# Why: the fridge generator delivers one rigid object with its doors at a fixed angle, no hinge joint, and
# generator-jukebox cannot open a holder's door. This block compares the closed fridge with the same fridge asked for
# with its doors open, part by part (a rigid fit per part, each checked to 1 mm): the cabinet's parts share one shift
# (the generator centres each file on its own extent), each door's parts share one turn, the hinges' arms have their
# own. The script uses it to know which bins belong to which door (to find each door's top), and in block 2 to show the
# doors open. Remove both blocks once the generator delivers an articulated fridge and the jukebox can turn its doors.
# ######################################################################################################################
shown = Scene(pc, engine=engine_here(), seed=SEED, name="fridge variations", res=0.002)
opened = shown.add(pool.pop("fridge open")[0])
if [n for n, _, _ in opened.parts] != names:
    sys.exit("the closed and open fridges do not have the same parts: cannot match them")


def rigid(P, Q):
    """The rigid motion (4 x 4) taking points P onto points Q, and how far off it is at worst (m)."""
    pc_, qc_ = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - pc_).T @ (Q - qc_))
    R = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, qc_ - R @ pc_
    return M, float(np.abs(P @ R.T + M[:3, 3] - Q).max())


turn = lambda M: math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(M[:3, :3]) - 1) / 2))))
motion = []                                                        # per part: (M, fits within 1 mm)
for (_, p, _), (_, q, _) in zip(fridge.parts, opened.parts):
    P, Q = np.asarray(p, float), np.asarray(q, float)
    if P.shape != Q.shape or len(P) < 3:
        motion.append((None, False))
        continue
    M, off = rigid(P, Q)
    motion.append((M, off <= 0.001))
still = [i for i, (M, ok) in enumerate(motion) if ok and turn(M) < 0.5]
key = lambda M: tuple(np.round(M[:3, 3], 3))
common = max({key(motion[i][0]) for i in still}, key=lambda k: sum(key(motion[i][0]) == k for i in still))
cabinet = [i for i in still if key(motion[i][0]) == common]
S, off_s = rigid(np.concatenate([np.asarray(fridge.parts[i][1], float) for i in cabinet]),
                 np.concatenate([np.asarray(opened.parts[i][1], float) for i in cabinet]))
same = lambda A, B: np.abs(A[:3, :3] - B[:3, :3]).max() * 0.5 + np.abs(A[:3, 3] - B[:3, 3]).max() < 0.001
doors = []                                                         # [(M, part indices)], each with door bins
for i, (M, ok) in enumerate(motion):
    if ok and i not in cabinet and re.search(r"-bin_\d+_\d+_", names[i]):
        g = next((g for g in doors if same(g[0], M)), None)
        if g is None:
            doors.append((M, []))
for i, (M, ok) in enumerate(motion):
    for g in doors:
        if ok and same(g[0], M):
            g[1].append(i)
print(f"open fridge: cabinet shifted {np.linalg.norm(S[:3, 3]) * 1000:.0f} mm (fit {off_s * 1000:.2f} mm), "
      f"{len(doors)} door(s) with bins, turned " + ", ".join(f"{turn(M):.0f}" for M, _ in doors) + " degrees")
if off_s > 0.001 or not doors:
    sys.exit("the fridges do not match as a cabinet and turning doors: not opened")
# ######################################################################################################################

# Door bins first, the doors closed: each bin runs across the cabinet's front, one item deep: lanes of one item each,
# one or two kinds a bin, more offered than fits. The shelves are stocked after, around them.
door_of = {}                                                       # placed item -> its door (index into doors)
small = [p for p in shelf_kinds + door_kinds if size[p][2] < 0.08]  # what a shallow bin can still take
for d, (_, parts) in enumerate(doors):
    group = set(parts)
    door_top = float(fridge.mesh(group, visual=True)[0][:, 1].max())   # the door's top edge (the scene's y is up)
    bins = sorted({(int(m.group(1)), int(m.group(2))) for i in group
                   for m in [re.search(r"-bin_(\d+)_(\d+)_", names[i])] if m})
    tray = [i for i in group if "-door_egg_tray" in names[i]]
    tray_y = [float(fridge.mesh({i}, visual=True)[0][:, 1].min()) for i in tray]
    for b, k in bins:
        above = f"-bin_{b}_{k + 1}_floor" if (b, k + 1) in bins else None
        found = [s for s in scene.shelves(fridge, part=lambda n, b=b, k=k, above=above: f"-bin_{b}_{k}_" in n or
                                          bool(above and above in n), min_area=0.005) if s["clear"] > 0.05]
        if not found:
            print(f"door {d} bin {k}: no floor found")
            continue
        shelf = dict(min(found, key=lambda s: s["y"]))
        shelf["clear"] = min(shelf["clear"], 0.35, door_top - shelf["y"] - 0.01)   # the top bin: not above the door
        if any(shelf["y"] <= y < shelf["y"] + shelf["clear"] for y in tray_y):
            continue                                               # the egg tray's bin (none: eggTray is off)
        deep = shelf["z"][1] - shelf["z"][0]                       # the bin's depth, from the door into the cabinet
        fit = lambda p: size[p][1] < shelf["clear"] - 0.01 and size[p][2] < deep - 0.005
        fits = [p for p in door_kinds if fit(p)] or [p for p in small if fit(p)]
        if not fits:
            print(f"door {d} bin {k} ({deep * 1000:.0f} mm deep, {shelf['clear'] * 1000:.0f} mm clear): no product fits")
            continue
        kinds = rng.sample(fits, min(len(fits), rng.randint(1, 2)))
        width = shelf["x"][1] - shelf["x"][0]
        n = int(width / min(size[p][0] for p in kinds)) + 2
        before = {x.name for x in scene.placed()}
        r = scene.rows(fridge, [[rng.choice(pool[rng.choice(kinds)])] for _ in range(n)], shelf, gap=GAP)
        door_of.update({x.name: d for x in scene.placed() if x.name not in before})
        print(f"door {d} bin {k} ({width * 1000:.0f} x {deep * 1000:.0f} mm, {shelf['clear'] * 1000:.0f} mm clear; "
              f"{', '.join(p[1] for p in kinds)}): placed {r.placed}, skipped {r.skipped}")
print(f"door items: {len(door_of)}")                              # placed first: the first names in the scene

# Shelves: stocked to what they take. Each shelf gets two to four kinds, lanes of one product from the front to the back,
# more lanes offered than fit; on some, a column of lidded boxes at the back with a jar or a pot on top.
bin_pts = fridge.mesh({i for _, g in doors for i in g if "-bin_" in names[i]}, visual=True)[0]
door_pts = fridge.mesh({i for _, g in doors for i in g}, visual=True)[0]   # everything that moves with a door
front = 1 if bin_pts[:, 2].mean() > fridge.mesh(cabinet, visual=True)[0][:, 2].mean() else -1   # which z the doors face
glass = sorted({m.group(1) for n in names
                for m in [re.search(r"-(shelf_-?\d+_(?:full|left|right|crisper_cover)_(?:glass|plastic))$", n)] if m})
# Each shelf from its own pane: shelves() on the whole fridge also reads the side rails' levels (every few cm) as
# shelves, so each pane is read alone and its room measured up to the next pane, or to the cavity's ceiling.
panes = sorted((dict(scene.shelves(fridge, part=lambda n, g=g: n.endswith(g))[0], pane=g) for g in glass),
               key=lambda s: s["y"])
ceiling = float(fridge.mesh(lambda n: "-liner_top" in n, visual=True)[0][:, 1].min())
for lower in panes:                                                # a split shelf: two half panes at one height
    upper = next((u for u in panes if u["y"] > lower["y"] + 0.02 and
                  u["x"][0] < lower["x"][1] and u["x"][1] > lower["x"][0]), None)   # the next pane above it
    top = upper["y"] - 0.012 if upper else ceiling                 # under the next pane (its thickness and trims)
    lower["clear"] = top - lower["y"]
glass_y = {s["pane"]: s["y"] for s in panes}
shelves = [s for s in panes if s["clear"] > 0.05]
for k, s in enumerate(shelves):
    shelf = dict(s)
    # Behind the closed doors (their bins, rails and inner panel): nothing stands where a door reaches over the shelf.
    over = door_pts[(door_pts[:, 1] > shelf["y"]) & (door_pts[:, 1] < shelf["y"] + shelf["clear"]) &
                    (door_pts[:, 0] > shelf["x"][0]) & (door_pts[:, 0] < shelf["x"][1])]
    if len(over):
        z0, z1 = shelf["z"]
        shelf["z"] = (z0, min(z1, over[:, 2].min() - 0.005)) if front > 0 else (max(z0, over[:, 2].max() + 0.005), z1)
    width, deep = shelf["x"][1] - shelf["x"][0], shelf["z"][1] - shelf["z"][0]
    print(f"shelf {k}: y {shelf['y'] * 1000:.0f} mm, {width * 1000:.0f} x {deep * 1000:.0f} mm "
          f"(was {(s['z'][1] - s['z'][0]) * 1000:.0f} deep), {shelf['clear'] * 1000:.0f} mm clear")
    if deep < 0.05:
        continue
    pane = min(glass_y, key=lambda g: abs(glass_y[g] - shelf["y"])) if glass_y else None
    on_pane = (lambda n, pane=pane: n.endswith(pane)) if pane else None
    w, h, d = size[column_kind]
    high = min(rng.randint(0, 3), int((shelf["clear"] - 0.01) // h))
    if high >= 1 and w < width * 0.3 and d < deep * 0.5:            # a small stack in a back corner, not a wall
        left = rng.random() < 0.5
        back = shelf["z"][0] + 0.01 + d / 2 if front > 0 else shelf["z"][1] - 0.01 - d / 2
        spot = (shelf["x"][0] + 0.01 + w / 2 if left else shelf["x"][1] - 0.01 - w / 2, back)
        r = scene.stack(fridge, rng.choices(pool[column_kind], k=high), at=spot, part=on_pane)
        print(f"shelf {k} column: placed {r.placed} of {high}")
        room = shelf["clear"] - r.placed * h - 0.01
        tops = [p for p in shelf_kinds if size[p][1] < room and size[p][0] < w and size[p][2] < d]
        if r.placed and tops and rng.random() < 0.7:
            r = scene.stack(fridge, [rng.choice(pool[rng.choice(tops)])], at=spot, part=on_pane)
    fits = [p for p in shelf_kinds if size[p][1] < shelf["clear"] - 0.01 and size[p][2] < deep - 0.01
            and size[p][0] < width / 3]                            # no product wider than a third of the shelf
    kinds = rng.sample(fits, min(len(fits), rng.randint(3, 5)))
    lanes, offered = [], 0.0
    while kinds and offered < width * 1.4:                        # more than fits: rows() keeps what does
        p = rng.choice(kinds)
        cap = int((deep + GAP) // (size[p][2] + GAP)) + 1
        lanes.append(rng.choices(pool[p], k=cap))
        offered += size[p][0] + GAP
    r = scene.rows(fridge, lanes, shelf, gap=GAP)
    print(f"shelf {k} ({', '.join(p[1] for p in kinds)}): placed {r.placed}, skipped {r.skipped}")

# Crisper drawers: one or two kinds of produce each, filled until fill() stops finding room.
drawers = sorted({m.group(1) for n in names for m in [re.search(r"-(drawer_\d+_\d+)_", n)] if m})
for dr in drawers:
    kinds = rng.sample(produce_kinds, min(len(produce_kinds), rng.choice([1, 2])))
    items = [it for p in kinds for it in rng.choices(pool[p], k=40)]
    rng.shuffle(items)
    r = scene.fill(fridge, items, part=lambda n, dr=dr: f"-{dr}_" in n, stop_after_misses=8)
    print(f"drawer {dr} ({', '.join(p[1] or p[0].split('/')[-1] for p in kinds)}): placed {r.placed}, "
          f"covered {r.covered:.0%}, filled {r.filled:.0%}")

# Validated with the doors closed.
scene.settle()
check = scene.check(remove=True)
print(f"check (doors closed): {len(check['passed'])} passed, {len(check['failed'])} removed")
scene.save(f"fridge_variations_closed_s{SEED}.usda")

# ######################################################################################################################
# WARNING - HAND PLACEMENT, OUTSIDE GENERATOR-JUKEBOX (2 of 2): THE DOORS SHOWN OPEN.
# With the part motions of block 1, by hand:
#   1. the open fridge placed so that its cabinet is exactly where the closed one was;
#   2. its colliders REPLACED by the closed fridge's (each part's shapes moved with that part; a part that does not
#      move rigidly keeps the open fridge's own): shapes computed again for the open file differ by millimetres from
#      those the items were placed and checked against, and the items would start inside them;
#   3. every item copied at the pose the closed-door placing and check() left it, each door's items moved with that
#      door, each with its placing record (placed_at = that pose: check() measures falls from it).
# Then settle() and check() run again with the doors open; any start overlap stops the script without saving.
# ######################################################################################################################
opened.pose = fridge.pose @ np.linalg.inv(S)
world = lambda M: fridge.pose @ np.linalg.inv(S) @ M @ np.linalg.inv(fridge.pose)    # a part's motion, in the world
moved_ok = {i for i, (M, ok) in enumerate(motion) if ok}
opened.colliders = ([(src, v @ motion[src][0][:3, :3].T + motion[src][0][:3, 3], f)
                     for src, v, f in fridge.colliders if src in moved_ok]
                    + [sh for sh in opened.colliders if sh[0] not in moved_ok])
for b in scene.placed():                                           # every item, where the closed-door placing put it
    moved = shown.add(b.instance, name=b.name, static=False, colliders="item")
    moved.pose = world(doors[door_of[b.name]][0]) @ b.pose if b.name in door_of else b.pose.copy()
    moved.meta.update(b.meta, placed_at=moved.pose.copy())       # how it was placed; check() measures falls from here
# ######################################################################################################################

rested = shown.settle()
print("settle (doors open):", {k: rested.get(k) for k in ("moved_far", "start_overlaps")})
if rested.get("start_overlaps"):                                 # opened into something: a door's motion is wrong
    sys.exit("opening the doors put items inside the fridge's shapes: not saved")
check = shown.check(remove=True)
print(f"check (doors open): {len(check['passed'])} passed, {len(check['failed'])} removed")
shown.save(f"fridge_variations_s{SEED}.usda")
if len(check["passed"]) < MIN_PASSED:
    sys.exit(f"{len(check['passed'])} items passed check(), at least {MIN_PASSED} expected")
