"""Validate the placing helpers (generator_jukebox.place) on a large set of registry cases.

Each case builds a scene with one policy, settles it and checks invariants:
  - start: no contact penetrating more than 3 mm before anything moves (the policy produced a valid pose)
  - fell:  no object ends outside its container's footprint or below its floor / support
  - moved: how many objects moved more than 5 cm while settling
  - placed against requested (and blocked spots for rows)
  - check(): how many placed objects pass it (a case fails under half)
  - save(): the scene's USD stage is written and opens again with every placed object on it
and, where the registry gives a ground truth, compares with it:
  - shelves(): the shelf heights against the fridge's own stock (includeStock), front edge against its front row
  - slots():   the slots against the dishwasher's own plates (loaded)
  - compartments(): the count against the tray that was built

    PHYSICL_API_KEY=... PHYSICL_API_URL=... python tools/validation/validate_place.py [--only fill,rows] [--workers 4] [--out DIR]

Needs the service (local or hosted), numpy and mujoco. Writes DIR/validation.json and DIR/stages/*.usda, prints one
line per case, and exits 1 when a case fails. The workers share one downloads folder (DIR/assets).
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np

# -- the cases ------------------------------------------------------------------------------------------------------
CONTENTS = {
    "cans": [("containers/packaging/can", p) for p in ("beverage-330ml-citrus", "food-400g-tomato", "food-800g-beans")],
    "jars": [("containers/packaging/jar", p) for p in ("jam", "pickle", "sauce")],
    "fruit": [("food/produce/apple", "fuji"), ("food/produce/orange", None), ("food/produce/banana", None)],
    "bolts": [("hardware/fasteners/screw", "din933-m10x50")],
}
FILL_CONTAINERS = ([("containers/packaging/tote", p, None) for p in
                    ("deep-black-tote", "yellow-inbound-tote", "shallow-pick-tote", "compact-half-tote",
                     "steep-draft-nesting", "heavy-duty-twin-slot")] +
                   [("containers/packaging/tote-bin", None, None), ("containers/packaging/plastic-crate", None, None)] +
                   [("fixtures/bathroom/kitchen-sinks-faucets", p, "basin") for p in ("drop-in", "undermount", "farmhouse")])
FRIDGES = ["mini-countertop", "open-door-showcase", "retro-solid-door", "slim-tall-display", "undercounter-classic",
           "wide-double-door"]
DISHWASHERS = ["built-in-closed-stainless", "compact-black-closed", "family-xl-86-cm", "freestanding-white-open",
               "integrated-graphite-open", "slimline-45-cm-stainless", "single-drawer-compact"]
STACKS = [("decor/tableware/tableware", "dinner-plate", 8), ("decor/tableware/tableware", "cereal-bowl", 6),
          ("decor/tableware/tableware", "soup-plate", 6), ("containers/packaging/juice-box", "kids-brick-wrapped-straw", 3),
          ("decor/tableware/dining-plate", None, 8)]
TRAYS = [(1, 1), (2, 1), (4, 1), (3, 2), (4, 3), (5, 2)]
SCATTERS = [3, 6, 9, 12]
POURS = [("deep-black-tote", "fruit"), ("yellow-inbound-tote", "cans"), ("shallow-pick-tote", "jars")]
PALLETS = [("iso-1200-1000", 8), ("iso-1200-1000", 24), ("half-euro-800-600", 12)]
BENCHES = ["pegboard-heavy", "garage-corner"]


def cases():
    out = []
    for slug, preset, part in FILL_CONTAINERS:
        for name in CONTENTS:
            out.append(dict(kind="fill", container=slug, preset=preset, part=part, contents=name))
    for p in FRIDGES:
        out.append(dict(kind="rows", fridge=p))
    for p in DISHWASHERS:
        out.append(dict(kind="slots", dishwasher=p))
    for slug, preset, n in STACKS:
        out.append(dict(kind="stack", slug=slug, preset=preset, n=n))
    for c, r in TRAYS:
        out.append(dict(kind="compartments", columns=c, rows=r))
    for n in SCATTERS:
        out.append(dict(kind="scatter", n=n))
    for preset, name in POURS:
        out.append(dict(kind="pour", preset=preset, contents=name))
    for preset, n in PALLETS:
        out.append(dict(kind="palletize", preset=preset, n=n))
    for preset in BENCHES:
        out.append(dict(kind="hang", bench=preset))
    return out


# -- checks ---------------------------------------------------------------------------------------------------------
def footprint(body):
    pts, _ = body.mesh()
    return pts.min(0), pts.max(0)


def fell(scene, lo, hi, floor, margin=0.01):
    """Placed objects whose centre ended outside the x/z footprint (lo, hi) or below `floor`."""
    out = []
    for b in scene.placed():
        p, _ = b.mesh()
        c = (p.min(0) + p.max(0)) / 2
        if not (lo[0] - margin < c[0] < hi[0] + margin and lo[2] - margin < c[2] < hi[2] + margin) or c[1] < floor - margin:
            out.append(b.name)
    return out


def variety(pc, contents, n, seed):
    items = []
    k = 0
    while len(items) < n:
        slug, preset = contents[k % len(contents)]
        items += pc.variations(slug, 1, preset=preset, seed=seed * 100 + k, format="glb")
        k += 1
    return items


def run_case(case, out_dir):
    from generator_jukebox import Client
    from generator_jukebox.place import Scene, tray_boxes

    t0 = time.perf_counter()
    pc = Client()
    scene = Scene(pc, assets=out_dir / "assets", seed=1)             # one folder for every worker: each file once
    res = dict(case=case)
    kind = case["kind"]
    if kind == "fill":
        inst = pc.instance(case["container"], preset=case["preset"], seed=1, format="glb")
        box = scene.add(inst)
        part = (lambda n: n.startswith(("Basin shell", "Perforated basket", "Rolled strainer", "Basket center"))) \
            if case["part"] == "basin" else None
        n = 120 if case["contents"] == "bolts" else 30
        items = ([pc.instance(*CONTENTS["bolts"][0][:1], preset=CONTENTS["bolts"][0][1], seed=1, format="glb")] * n
                 if case["contents"] == "bolts" else variety(pc, CONTENTS[case["contents"]], n, 1))
        r = scene.fill(box, items, part=part)
        lo, hi = footprint(box) if part is None else [v for v in (box.mesh(part)[0].min(0), box.mesh(part)[0].max(0))]
        floor = (box.mesh(part)[0] if part else box.mesh()[0])[:, 1].min()
        res.update(requested=n, placed=r.placed)
        res["truth"] = None
    elif kind == "rows":
        stocked = pc.instance("appliances/kitchen/beverage-fridge", preset=case["fridge"],
                              params={"includeStock": True, "doorOpenAngle": 100}, jitter=0, format="glb")
        empty = pc.instance("appliances/kitchen/beverage-fridge", params={**stocked.params, "includeStock": False},
                            format="glb")
        fridge = scene.add(empty)
        inside = lambda n: n.startswith(("Liner", "GlassShelfPanel", "ShelfFrontLip", "Wire"))
        shelves = [s for s in scene.shelves(fridge, part=inside) if s["clear"] > 0.05]
        # ground truth: the fridge's own stock, its bottoms are the shelf tops, its front row the usable front
        from generator_jukebox.place import load_parts
        stock = [p for n, p, _ in load_parts(stocked.download(scene.assets)) if n.startswith(("Can", "Bottle"))]
        bottoms = sorted({round(float(p[:, 1].min()), 3) for p in stock})
        levels = []
        for b in bottoms:
            if not levels or b - levels[-1] > 0.03:
                levels.append(b)
        front = max(float(p[:, 2].max()) for p in stock) if stock else None
        errs = [min(abs(s["y"] - t) for s in shelves) for t in levels] if shelves else []
        can = [i for k in range(4) for i in pc.variations("containers/packaging/can", 50, preset="beverage-330ml-citrus",
                                                           seed=1 + k, format="glb")]  # the service makes 50 per call
        placed = blocked = 0
        used = 0
        for s in shelves:
            if s["clear"] < 0.13:  # a 12 cm can does not fit under this one
                continue
            lanes = []
            across = int((s["x"][1] - s["x"][0] - 0.02) // 0.075)
            depth = int((s["z"][1] - s["z"][0] - 0.02) // 0.072)
            for j in range(across):
                lanes.append(can[used: used + depth])
                used += depth
            r = scene.rows(fridge, lanes, s)
            placed += r.placed
            blocked += sum(int(x.split()[0]) for x in r.notes if "blocked" in x)
        lo, hi = footprint(fridge)
        floor = lo[1]
        res.update(requested=used, placed=placed, blocked=blocked,
                   truth=dict(stock_levels=levels, found_levels=[round(s["y"], 3) for s in shelves],
                              max_level_error_mm=round(max(errs) * 1000, 1) if errs else None,
                              stock_front=round(front, 3) if front else None,
                              found_front=[round(s["z"][1], 3) for s in shelves]))
    elif kind == "slots":
        loaded = pc.instance("appliances/kitchen/dishwasher-studio", preset=case["dishwasher"],
                             params={"doorAngle": 90}, jitter=0, format="glb")
        empty = pc.instance("appliances/kitchen/dishwasher-studio", params={**loaded.params, "loaded": False},
                            format="glb")
        from generator_jukebox.place import load_parts
        truth = sorted(((p.min(0) + p.max(0)) / 2 for n, p, _ in load_parts(loaded.download(scene.assets))
                        if n.startswith("Dinner plate")), key=lambda c: float(c[2]))
        dw = scene.add(empty, colliders="fine")                       # wire racks: slots() reads the gaps between wires
        try:
            rack = scene.tallest(dw, "Welded coated-wire basket")
        except ValueError:
            res.update(skipped="no wire basket in this preset")
            return res
        plates = pc.variations("decor/tableware/dining-plate", 14, seed=1, format="glb")
        r = scene.slots(dw, plates, part=rack)
        found = sorted(b.pose[:3, 3][2] for b in scene.placed())
        tz = [float(t[2]) for t in truth]
        lo, hi = footprint(dw)
        floor = lo[1]
        res.update(requested=len(plates), placed=r.placed,
                   truth=dict(plates=len(tz), z=[round(z, 3) for z in tz]))
    elif kind == "stack":
        table = scene.add_box((0.6, 0.04, 0.6), (0, 0.73, 0))
        items = pc.variations(case["slug"], case["n"], preset=case["preset"], seed=1, format="glb")
        r = scene.stack(table, items, at=(0.0, 0.0))
        lo, hi = footprint(table)
        floor = 0.75
        res.update(requested=case["n"], placed=r.placed, truth=None)
    elif kind == "compartments":
        tray = scene.add_boxes(tray_boxes((0.40, 0.05, 0.32), columns=case["columns"], rows=case["rows"]))
        found = scene.compartments(tray)
        forks = pc.variations("food/dishes/egg", 3, preset="quail", seed=1, format="glb")  # small: fits any pocket
        placed = 0
        for c in found:
            placed += scene.fill(tray, forks, region=c).placed
        lo, hi = footprint(tray)
        floor = lo[1]
        res.update(requested=3 * len(found), placed=placed,
                   truth=dict(expected=case["columns"] * case["rows"], found=len(found)))
    elif kind == "scatter":
        table = scene.add_box((0.9, 0.04, 0.6), (0, 0.73, 0))
        items = variety(pc, CONTENTS["cans"] + CONTENTS["jars"] + CONTENTS["fruit"], case["n"], 2)
        r = scene.scatter(table, items, region=(-0.4, 0.4, -0.25, 0.25), gap=0.03)
        lo, hi = footprint(table)
        floor = 0.75
        res.update(requested=case["n"], placed=r.placed, truth=None)
    elif kind == "pour":
        box = scene.add(pc.instance("containers/packaging/tote", preset=case["preset"], seed=1, format="glb"))
        items = variety(pc, CONTENTS[case["contents"]], 12, 3)
        r = scene.pour(box, items)
        lo, hi = footprint(box)
        floor = lo[1]
        res.update(requested=len(items), placed=r.placed, truth=None)
    elif kind == "palletize":
        pallet = scene.add(pc.instance("industrial/equipment/pallet", preset=case["preset"], seed=1, format="glb"))
        boxes = pc.instances([("containers/packaging/cardboard-box", dict(
            params={"length": 0.4, "wid": 0.3, "hei": 0.25, "topFlapAngle": 0, "tapeOn": True}, seed=100 + k,
            format="glb")) for k in range(case["n"])])
        r = scene.palletize(pallet, boxes)
        lo, hi = footprint(pallet)
        floor = lo[1]
        res.update(requested=case["n"], placed=r.placed, truth=None)
    elif kind == "hang":
        bench = scene.add(pc.instance("tools/hand/workbench", preset=case["bench"],
                                      params={"backwall.type": "pegboard"}, seed=1, format="glb"))
        tools = pc.variations("tools/hand/hammer-screwdrivers-wrenches", 6, seed=1, format="glb")
        r = scene.hang(bench, tools)
        lo, hi = footprint(bench)
        floor = lo[1]
        res.update(requested=len(tools), placed=r.placed, truth=None)
    st = scene.settle()
    res.update(start_overlaps=st["start_overlaps"], moved_far=len(st["moved_far"]), max_moved=st["max_moved"],
               fell=fell(scene, lo, hi, floor))
    # The last two steps of every jukebox script: check(), then save(); the saved stage must open with the objects.
    from pxr import Usd

    placed = scene.placed()
    res["check_passed"] = len(scene.check()["passed"])
    path = out_dir / "stages" / (re.sub(r"[^A-Za-z0-9]+", "_", label(case)).strip("_") + ".usda")
    path.parent.mkdir(parents=True, exist_ok=True)
    scene.save(path)
    stage = Usd.Stage.Open(str(path))
    res["saved"] = sum(1 for p in stage.Traverse() if p.GetPath().GetParentPath().name == "Placed")
    res["on_stage"] = len(placed)
    res["seconds"] = round(time.perf_counter() - t0, 1)
    return res


def worker(args):
    case, out_dir = args
    try:
        return run_case(case, Path(out_dir))
    except Exception as e:  # noqa: BLE001
        return dict(case=case, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-1500:])


def verdict(r):
    if "error" in r:
        return "ERROR"
    if r.get("skipped"):
        return "skip"
    bad = []
    if r["start_overlaps"]:
        bad.append("overlap")
    if r["fell"]:
        bad.append(f"fell {len(r['fell'])}")
    if r["requested"] and r["placed"] < 0.5 * r["requested"] and r["case"]["kind"] in (
            "stack", "scatter", "compartments", "pour", "palletize", "hang"):
        bad.append("few placed")
    # check() is not a criterion for the tray cases: their quail eggs, chosen to fit any pocket, roll at a bump.
    if r["check_passed"] < 0.5 * r["placed"] and r["case"]["kind"] != "compartments":
        bad.append(f"check {r['check_passed']}/{r['placed']}")
    if r["saved"] != r["on_stage"]:
        bad.append(f"saved {r['saved']}/{r['on_stage']}")
    t = r.get("truth") or {}
    if r["case"]["kind"] == "rows" and (t.get("max_level_error_mm") or 0) > 10:
        bad.append("shelf height")
    if r["case"]["kind"] == "rows" and r["placed"] < 0.5 * r["requested"]:
        bad.append("few placed")
    if r["case"]["kind"] == "compartments" and t.get("found") != t.get("expected"):
        bad.append("compartments")
    if r["case"]["kind"] == "slots" and t.get("plates") and r["placed"] < t["plates"]:
        bad.append("slots")
    return ", ".join(bad) or "ok"


def label(c):
    k = c["kind"]
    if k == "fill":
        return f"fill {c['container'].split('/')[-1]}:{c['preset'] or '-'} <- {c['contents']}"
    if k == "rows":
        return f"rows fridge:{c['fridge']}"
    if k == "slots":
        return f"slots dishwasher:{c['dishwasher']}"
    if k == "stack":
        return f"stack {c['slug'].split('/')[-1]}:{c['preset']} x{c['n']}"
    if k == "compartments":
        return f"compartments {c['columns']}x{c['rows']}"
    if k == "pour":
        return f"pour tote:{c['preset']} <- {c['contents']}"
    if k == "palletize":
        return f"palletize pallet:{c['preset']} x{c['n']}"
    if k == "hang":
        return f"hang workbench:{c['bench']}"
    return f"scatter x{c['n']}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="validation-out")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    todo = [c for c in cases() if not a.only or c["kind"] in a.only.split(",")]
    print(f"{len(todo)} cases, {a.workers} workers", flush=True)
    results = []
    with mp.Pool(a.workers) as pool:
        for r in pool.imap_unordered(worker, [(c, str(out)) for c in todo]):
            results.append(r)
            v = verdict(r)
            extra = ""
            if "error" not in r and not r.get("skipped"):
                extra = (f"placed {r['placed']}/{r['requested']}" + (f" blocked {r['blocked']}" if "blocked" in r else "")
                         + f" | overlaps {len(r['start_overlaps'])} | fell {len(r['fell'])} | moved>5cm {r['moved_far']}"
                         + f" | check {r['check_passed']} | saved {r['saved']}"
                         + (f" | truth {r['truth']}" if r.get("truth") else "") + f" | {r['seconds']} s")
            else:
                extra = r.get("error", r.get("skipped", ""))
            print(f"[{v:>14s}] {label(r['case']):55s} {extra}", flush=True)
    (out / "validation.json").write_text(json.dumps(results, indent=1, default=str))
    bad = [r for r in results if verdict(r) not in ("ok", "skip")]
    print(f"\n{len(results) - len(bad)}/{len(results)} ok; failing: {len(bad)}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
