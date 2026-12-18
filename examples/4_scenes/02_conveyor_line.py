"""A pick-and-pack conveyor line, with groceries or fasteners as the products.

Introduces: the largest composition: every helper in one scene, up to thousands of parts.
Builds on: 4_scenes/01_goods_to_person.py.

    infeed         a loaded pallet of mixed cases                                         palletize
    line           two industrial tables end to end in place of a conveyor (the registry
                   has none yet): order totes at a fixed pitch, partly filled, and cases   fill, scatter
    pick stations  products in rows on their upper shelf, order totes on roller lanes     shelves + rows, fill
    packing        a workbench: tools on its pegboard, shipping boxes and items on top     hang, stack, scatter
    palletizing    a pallet dispenser loading shipping boxes, a finished pallet beside it  fill, palletize
    building       a concrete floor, a back wall and a side wall

--products groceries (default): cans, jars, cartons, yoghurts; about 300 items.
--products fasteners: screws and bolts (some with nut and washer), 400 poured into each tote, small cartons of them in
rows on the shelves; about 3,700 parts.

The rollers, the worktop and the dispenser's pallet deck are picked by their generators' own part names.

    python examples/4_scenes/02_conveyor_line.py [SEED] [--products groceries|fasteners]
"""

import argparse
import math
import random
import re
import sys

import numpy as np

from generator_jukebox import Client, engine_here, show_logs
from generator_jukebox.place import Scene, load_parts

ap = argparse.ArgumentParser()
ap.add_argument("seed", nargs="?", type=int, default=1)
ap.add_argument("--products", choices=["groceries", "fasteners"], default="groceries")
SEED, PRODUCTS = ap.parse_args().seed, ap.parse_args().products
MIN_PASSED = {"groceries": 300, "fasteners": 2300}[PRODUCTS]
FULL = {"groceries": 60, "fasteners": 400}[PRODUCTS]  # offered to each tote, more than fit: fill packs until full

show_logs(file=True)
pc = Client()
scene = Scene(pc, engine=engine_here(), seed=SEED, name=f"conveyor line, {PRODUCTS}")
rng = random.Random(SEED)

# -- the products, and cardboard boxes -------------------------------------------------------------------------
if PRODUCTS == "groceries":  # each a variation of a real product preset
    GROCERIES = [("containers/packaging/can", "beverage-330ml-citrus"), ("containers/packaging/can", "food-400g-tomato"),
                 ("containers/packaging/jar", "jam"), ("containers/packaging/glass-jar", "heritage-mustard"),
                 ("containers/packaging/juice-box", "kids-brick-wrapped-straw"),
                 ("food/dishes/yoghurt", "classic-strawberry-125-g"), ("food/dishes/butter", "cultured-butter-oval-tub"),
                 ("containers/packaging/milk-cartons-juice-boxes", "carton-250ml-milk-brick")]
    pool = {preset: pc.variations(slug, 4, preset=preset, seed=SEED * 100 + k)
            for k, (slug, preset) in enumerate(GROCERIES)}
    products = [i for v in pool.values() for i in v]
else:  # each a variation of a standard screw or bolt preset
    SCREW = "hardware/fasteners/screw"
    NUT = {"nutEnabled": True, "washerEnabled": True}  # a bolt with its washer and nut threaded on
    FASTENERS = [("din912-m6x30", None), ("din912-m8x40", None), ("din7985-m5x20", None), ("din7991-m6x25", None),
                 ("iso7380-m6x20", None), ("din965-m4x16", None), ("din571-8x60", None),          # screws
                 ("din933-m8x40", None), ("din933-m10x50", None), ("din933-m12x60", None),       # hex bolts
                 ("din933-m10x50", NUT), ("din933-m12x60", NUT)]                                  # bolts with nut and washer
    products = [i for k, (preset, params) in enumerate(FASTENERS)
                for i in pc.variations(SCREW, 2, preset=preset, params=params, seed=SEED * 100 + k)]


def boxes(preset, n, k):  # cardboard boxes within 12% of a preset's size
    return pc.variations("containers/packaging/cardboard-box", n, preset=preset, jitter=0.12, seed=SEED * 1000 + k)


movable = []  # the totes


def tote(k, position, name, yaw_deg=0.0):
    movable.append(scene.add(pc.instance("containers/packaging/tote", preset="shallow-pick-tote", seed=SEED * 10 + k),
                     position=position, yaw_deg=yaw_deg, name=name))
    return movable[-1]


# -- the line: along x, centred on z = 0; the operators' side is -z (the pick stations), the open side +z ----------
LINE = dict(x0=-3.2, x1=3.2, width=0.70, height=0.80)
TABLE = 3.2  # the table generator's longest
line_tables = []
for k, x in enumerate(np.arange(LINE["x0"] + TABLE / 2, LINE["x1"], TABLE)):
    line_tables.append(scene.add(pc.instance("furniture/tables/tables", preset="industrial",
                                             params={"length": TABLE, "width": LINE["width"], "height": LINE["height"],
                                                     "topMaterial": "painted-steel"}, seed=SEED + k),
                                 position=(float(x), 0.0, 0.0), name=f"line_table_{k}"))
on_line = LINE["height"] + 0.001

# Queued at a fixed pitch along the line: an order tote filled to the rim, now and then a case, now and then a gap.
PITCH = 0.90
slots = np.arange(LINE["x0"] + 0.55, LINE["x1"] - 0.3, PITCH)
kinds = [rng.choices(["tote", "case", "empty"], weights=[6, 2, 1])[0] for _ in slots]
for k, (x, kind) in enumerate(zip(slots, kinds)):
    if kind == "tote":
        t = tote(k, (float(x), on_line, 0.0), f"line_tote_{k}")
        items = rng.choices(products, k=FULL)
        scene.fill(t, items, stop_after_misses=8)
    elif kind == "case":
        table = line_tables[0] if x < 0 else line_tables[1]
        case = boxes(rng.choice(["parcel-small", "moving-medium"]), 1, 10 + k)
        scene.scatter(table, case, region=(x - 0.30, x + 0.30, -0.28, 0.28), gap=0.0)

# -- infeed: a loaded pallet of mixed cases at the head of the line ----------------------------------------------
infeed = scene.add(pc.instance("industrial/equipment/pallet", preset="iso-1200-1000", seed=SEED),
                   position=(LINE["x0"] - 0.85, 0.0, 0.0), yaw_deg=90, name="infeed_pallet")
cases = boxes("moving-medium", 8, 1) + boxes("parcel-small", 14, 2)
scene.palletize(infeed, cases, height_limit=1.3)

# -- two pick stations behind the line, facing it, an operator's aisle between ----------------------------------
STATION_Z = -(LINE["width"] / 2 + 0.85 + 0.46)  # line edge, aisle, half the station's depth
for s, x in enumerate((-1.45, 1.45)):
    station = scene.add(pc.instance("industrial/equipment/pick-station-rack",
                                    preset="four-positions-lower-equipment-shelf",
                                    params={"tilt": 0, "upperShelves": 2}, seed=SEED * 7 + s),
                        position=(x, 0.0, STATION_Z), name=f"pick_station_{s}")
    # Front-facing rows on its upper shelf (found from the geometry), one product per lane (fasteners: small cartons
    # of them, one size per lane).
    for shelf in [sh for sh in scene.shelves(station)
                  if sh["y"] > 1.0 and 0.2 < sh["clear"] < math.inf and sh["z"][1] - sh["z"][0] > 0.2]:   # not its top
        lanes = ([list(pool[p]) for p in rng.sample(list(pool), 5)] if PRODUCTS == "groceries"
                 else [boxes("parcel-small", 4, 200 + 10 * s + k) for k in range(5)])
        scene.rows(station, lanes, shelf)
    # Order totes waiting on two of its roller lanes (lane centres worked out in the station's own frame), turned
    # lengthwise along the lane: a lane is narrower than a tote is long, and its dividers stand above the rollers.
    rollers = [p for n, p, _ in station.parts if n.startswith("Roller")]
    if not rollers:  # the generator's own names
        sys.exit(f"{station.name}: no Roller part; its parts: {sorted({n for n, _, _ in station.parts})[:30]}")
    rollers = np.concatenate(rollers)
    n_lanes = int(station.instance.params.get("lanes", 4))
    x0, x1 = rollers[:, 0].min(), rollers[:, 0].max()
    for k in rng.sample(range(n_lanes), 2):
        local = np.array([x0 + (k + 0.5) * (x1 - x0) / n_lanes, rollers[:, 1].max() + 0.002,
                          (rollers[:, 2].min() + rollers[:, 2].max()) / 2])
        position = station.pose[:3, :3] @ local + station.pose[:3, 3]
        t = tote(100 + 10 * s + k, position, f"station_{s}_tote_{k}", yaw_deg=90)
        items = rng.choices(products, k=FULL)
        scene.fill(t, items, stop_after_misses=8)

# -- packing: a workbench past the end of the line, on the operators' side ---------------------------------------
bench = scene.add(pc.instance("tools/hand/workbench", preset="pegboard-heavy", params={"backwall.type": "pegboard"},
                              seed=SEED),
                  position=(LINE["x1"] + 1.2, 0.0, STATION_Z + 0.1),
                  name="packing_bench")
TOOLS = ["tools/hand/hammer-screwdrivers-wrenches", "tools/hand/pliers", "tools/hand/vernier-caliper"]
presets = {s: [p.get("slug") or p.get("name") for p in pc.describe(s).get("presets", [])] for s in TOOLS}
tools = [pc.instance(s, preset=rng.choice(presets[s]), seed=SEED * 3000 + k)
         for k, s in enumerate(rng.choices(TOOLS, k=rng.randint(4, 7)))]
scene.hang(bench, tools, style="tidy")
top = [i for i, (n, _, _) in enumerate(bench.parts) if re.search(r"worktop", n)]
if not top:  # the generator's own part names
    sys.exit(f"{bench.name}: no worktop part; its parts: {sorted({n for n, _, _ in bench.parts})[:30]}")
lo, hi = bench.mesh(top)[0].min(0), bench.mesh(top)[0].max(0)
flat = boxes("parcel-small", 3, 30)
scene.stack(bench, flat, at=(lo[0] + 0.25, (lo[2] + hi[2]) / 2 + 0.05), part=top)
being_packed = rng.sample(products, 4)
scene.scatter(bench, being_packed, region=(lo[0] + 0.60, hi[0] - 0.10, lo[2] + 0.20, hi[2] - 0.08), part=top)

# -- palletizing: the dispenser (empty pallets in its magazine), its discharged pallet being loaded, a finished one --
disp_inst = pc.instance("industrial/equipment/pallet-dispenser", preset="roller-discharge",
                        params={"conveyorLength": 1.6}, seed=SEED)
parts = load_parts(disp_inst.download("assets"))
zc = lambda pat: np.concatenate([p for n, p, _ in parts if re.match(pat, n)])[:, 2].mean()
yaw = 0 if zc("DischargedPallet") > zc("StackPallet") else 180  # the discharge towards the open side (+z)
dispenser = scene.add(disp_inst, position=(LINE["x1"] + 2.6, 0.0, 1.3), yaw_deg=yaw, name="pallet_dispenser")
deck = [i for i, (n, _, _) in enumerate(dispenser.parts) if n.startswith("DischargedPallet")]
if not deck:  # the generator's own part names
    sys.exit(f"{dispenser.name}: no DischargedPallet part; its parts: {sorted({n for n, _, _ in dispenser.parts})[:30]}")
deck_top = float(dispenser.mesh(deck)[0][:, 1].max())
loading = boxes("moving-medium", 5, 40) + boxes("parcel-small", 6, 41)
scene.fill(dispenser, loading, part=deck, height_limit=deck_top + 0.6, min_support=0.4)
finished = scene.add(pc.instance("industrial/equipment/pallet", preset="iso-1200-1000", seed=SEED + 1),
                     position=(LINE["x1"] + 0.9, 0.0, 1.4), name="finished_pallet")
shipping = boxes("moving-medium", 10, 50) + boxes("parcel-small", 12, 51)
scene.palletize(finished, shipping, height_limit=1.2)

# -- the building: a concrete floor (its top at y = 0, where everything stands) and two walls, open towards the camera --
FLOOR = dict(x0=-6.4, x1=7.6, z0=-2.9, z1=4.6, thickness=0.01)
scene.add(pc.instance("architecture/shell/floor",
                      params={"overallWidth": FLOOR["x1"] - FLOOR["x0"], "overallDepth": FLOOR["z1"] - FLOOR["z0"],
                              "overallHeight": FLOOR["thickness"], "showPlanks": False, "surfaceColor": "#8e8f8c",
                              "surfaceRoughness": 0.85}, seed=SEED),
          position=((FLOOR["x0"] + FLOOR["x1"]) / 2, -FLOOR["thickness"], (FLOOR["z0"] + FLOOR["z1"]) / 2), name="floor")
WALL = dict(height=4.0, thickness=0.246)  # the plain wall's own thickness (generator)


def wall(width, position, yaw, name):  # a plain plastered wall: the damaged-wall generator with no damage
    return scene.add(pc.instance("architecture/shell/damaged-wall", preset="hotel",
                                 params={"wallWidth": width, "wallHeight": WALL["height"], "damageCount": 0,
                                         "lathVisible": False, "brickVisible": False, "peelFactor": 0, "paperStrips": 1},
                                 seed=SEED),
                     position=position, yaw_deg=yaw, name=name)


back_z = FLOOR["z0"] + WALL["thickness"] / 2                     # behind the pick stations
panel = (FLOOR["x1"] - FLOOR["x0"]) / 3
for k in range(3):
    wall(panel, (FLOOR["x0"] + (k + 0.5) * panel, 0.0, back_z), 0, f"back_wall_{k}")
side_x = FLOOR["x0"] + WALL["thickness"] / 2                     # behind the infeed
side = (FLOOR["z1"] - FLOOR["z0"] - WALL["thickness"]) / 2
for k in range(2):
    wall(side, (side_x, 0.0, FLOOR["z0"] + WALL["thickness"] + (k + 0.5) * side), 90, f"side_wall_{k}")


scene.release(movable + [infeed, finished])  # totes and pallets: a conveyor or a robot moves them
scene.settle()
check = scene.check(remove=True)
scene.save(f"conveyor_line_{PRODUCTS}_s{SEED}/conveyor_line_{PRODUCTS}_s{SEED}.usda", self_contained=True)
if len(check["passed"]) < MIN_PASSED:
    sys.exit(f"{len(check['passed'])} items passed check(), at least {MIN_PASSED} expected")
