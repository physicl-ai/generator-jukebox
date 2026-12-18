"""Five bins on a table, on an arc in front of a robot, each filled with one kind of object chosen from the registry.

Introduces: registry queries (objects(tag=), describe, dimensions) choose the models; themes.
Builds on: 3_composing/01_letter_cups.py.

Themes:
  fruit   the registry's fruit types, one variety (preset) each that fits a bucket, a bucket of variations of it
  parts   standard screws and bolts (DIN/ISO presets), one size per bin
  drinks  cans and bottles, a mix of presets per crate

    python examples/3_composing/02_bins_from_registry.py [--theme fruit|parts|drinks] [--seed 7]
"""
from __future__ import annotations

import argparse
import math
import random
import sys
from dataclasses import dataclass
from typing import Callable

from generator_jukebox import Client, ParametricError, engine_here, show_logs
from generator_jukebox.place import Scene

MIN_PASSED = 20  # any theme

TABLE = dict(depth=1.0, width=1.4, height=0.75)  # x (away from the robot), z (across), top height
BIN_GAP = 0.02
MAX_FRUIT_LENGTH = 0.19              # fruit: longest side lies across the bucket (inside ~20 cm)
MAX_FRUIT_WIDTH = 0.095              # fruit: the other sides small enough for about a dozen per bucket
# Fruit: one variety per bucket, as at a market: a cultivar preset of the fruit type, each fruit within ±8% of it (sizes
# and shapes; colours as the preset). Fully random parameters give purple apples and blue cherries.
NOT_A_VARIETY = ("stylized", "reference", "unripe", "overripe", "green")


def fits(size) -> bool:
    a, b, _ = sorted(size, reverse=True)
    return a <= MAX_FRUIT_LENGTH and b <= MAX_FRUIT_WIDTH


def choose_fruits(pc: Client, rng: random.Random, include: tuple[str, ...] = (),
                  count: int = 5) -> list[tuple[str, str | None]]:
    """(fruit type, variety) pairs: fruit types from the registry's tags (not vegetables, not mixed), each with one
    cultivar preset that fits a bucket. The size check is per variety: a type's default can be a whole hand of bananas
    while its single fruit fit. Types in `include` come first."""
    fruits = [o for o in pc.objects(tag="fruit") if "vegetable" not in o.tags]
    rest = [o for o in fruits if o.slug not in include]
    order = [o for s in include for o in fruits if o.slug == s] + rng.sample(rest, len(rest))
    chosen = []
    for o in order:
        presets = [p["name"] for p in pc.describe(o.slug)["presets"]]
        varieties = [v for v in presets if not any(w in v for w in NOT_A_VARIETY)]
        sized = [(v, pc.dimensions(o.slug, preset=v).size) for v in rng.sample(varieties, min(4, len(varieties)))]
        ok = [(v, size) for v, size in sized if fits(size)]
        if not ok:
            print(f"  {o.slug:36s} no variety fits a bucket")
            continue
        v, size = ok[0]
        print(f"  {o.slug:36s} {v} ({' x '.join(f'{x * 100:.1f}' for x in sorted(size, reverse=True))} cm)")
        chosen.append((o.slug, v))
        if len(chosen) == count:
            break
    return chosen


# Mechanical parts: standard fasteners, one size per bin, in pairs of the same head in two sizes (a sort-by-size task).
# Standard parts are identical by definition: exact presets, only the seed changes. No nuts or washers in the registry.
PARTS = [
    ("hardware/fasteners/screw", "din933-m6x30"),       # hex bolts M6 x 30
    ("hardware/fasteners/screw", "din933-m10x50"),      # hex bolts M10 x 50
    ("hardware/fasteners/screw", "din912-m4x20"),       # socket head cap screws M4 x 20
    ("hardware/fasteners/screw", "din912-m8x40"),       # socket head cap screws M8 x 40
    ("hardware/fasteners/screw", "din571-8x60"),        # hex lag (wood) screws 8 x 60
]


def choose_parts(pc: Client, rng: random.Random, include: tuple[str, ...] = (), count: int = 5):
    chosen = []
    for slug, preset in PARTS[:count]:
        names = [p["name"] for p in pc.describe(slug)["presets"]]
        if preset not in names:
            print(f"  {slug} has no preset {preset}; skipped")
            continue
        size = pc.dimensions(slug, preset=preset).size
        print(f"  {slug:36s} {preset} ({' x '.join(f'{x * 100:.1f}' for x in sorted(size, reverse=True))} cm)")
        chosen.append((slug, preset))
    return chosen


# Drinks: one generator per bin, a mix of its presets (several kinds of can or bottle per bin), seeds varying.
# Left out: bottle presets soda330 and detergent1-l (built 44 and 61 cm wide: wrong scale).
DRINKS = [
    ("containers/packaging/can", ["beverage-330ml-citrus", "beverage-500ml-energy"]),
    ("containers/packaging/can", ["beverage-330ml-citrus", "beverage-500ml-energy"]),
    ("containers/packaging/plastic-water-bottle", ["mini-330-ml", "sparkling-500-ml"]),
    ("containers/packaging/bottle-studio", ["spring-water-pet", "cola-contour-pet", "orange-juice-pet"]),
    ("containers/packaging/bottle-p3d", ["cola-pet-fluted", "spring-water-ribbed"]),
]


def choose_drinks(pc: Client, rng: random.Random, include: tuple[str, ...] = (), count: int = 5):
    chosen = []
    for slug, presets in DRINKS[:count]:
        names = {p["name"] for p in pc.describe(slug)["presets"]}
        ok = [p for p in presets if p in names]
        sizes = [max(pc.dimensions(slug, preset=p).size) for p in ok]
        if ok:
            print(f"  {slug:42s} {', '.join(ok)} (up to {max(sizes) * 100:.1f} cm)")
            chosen.append((slug, ok))
    return chosen


@dataclass(frozen=True)
class Theme:
    noun: str
    container: str
    container_params: dict
    choose: Callable
    max_items: int               # items offered per bin: fill() packs them until nothing more fits
    jitter: float | None         # variation around the preset; None: the exact preset (new seed only)
    span: tuple = (math.radians(-60), math.radians(60))   # angles of the outer bins on the arc
    distinct: int | None = None  # how many different objects per bin (they repeat); None: all different


THEMES = {
    # No bucket generator in the registry: the round storage basket, without handles, is the nearest.
    "fruit": Theme("fruit", "furniture/storage/storage-basket",
                   {"overallDiameter": 0.22, "overallHeight": 0.20, "handleCount": 0}, choose_fruits, 40, 0.08),
    # Small open parts bins: the plastic crate, sized down, without cover. Standard parts are identical by definition.
    "parts": Theme("parts", "containers/packaging/plastic-crate",
                   {"length": 0.24, "width": 0.17, "height": 0.10, "hasCover": False, "hasLabel": False},
                   choose_parts, 200, None, distinct=6, span=(math.radians(-70), math.radians(70))),
    # Drinks crates: the plastic crate, long enough for a 24 cm bottle lying down.
    "drinks": Theme("drinks", "containers/packaging/plastic-crate",
                    {"length": 0.34, "width": 0.24, "height": 0.14, "hasCover": False, "hasLabel": False},
                    choose_drinks, 40, None, distinct=8, span=(math.radians(-75), math.radians(75))),
}


def contents(pc: Client, theme: Theme, slug: str, variety, seed: int) -> list:
    """The objects offered to one bin: variations of the variety (or a mix of presets), `distinct` of them repeated."""
    n = theme.distinct or theme.max_items
    if isinstance(variety, list):              # a mix of presets: cycled, a new seed each
        items = pc.instances([(slug, dict(preset=variety[j % len(variety)], seed=seed * 100 + j)) for j in range(n)])
    elif theme.jitter is None:
        items = pc.variations(slug, n, kind="seed-only", preset=variety, seed=seed)
    else:
        try:
            items = pc.variations(slug, n, preset=variety, jitter=theme.jitter, seed=seed)
        except ParametricError as e:           # no valid draw near the preset: the preset itself, new seed each
            print(f"  {slug}: jitter failed ({e}); seed-only")
            items = pc.variations(slug, n, kind="seed-only", preset=variety, seed=seed)
    return [items[j % len(items)] for j in range(theme.max_items)]


def bin_positions(theme: Theme, n: int, width: float, depth: float) -> list[tuple[float, float]]:
    """(radius, angle) of the bin centres on an arc in front of the robot, as close as their real size allows. Round
    bins: centres a width apart. Rectangular bins point their length at the robot, so their inner ends converge: those
    must be a width apart."""
    a0, a1 = theme.span
    step = (a1 - a0) / max(1, n - 1)
    r = (width + BIN_GAP) / (2 * math.sin(step / 2))
    if abs(depth - width) > 0.01:
        r += depth / 2
    r = max(0.45, r)
    return [(r, a0 + (a1 - a0) * k / max(1, n - 1)) for k in range(n)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--theme", choices=sorted(THEMES), default="fruit")
    ap.add_argument("--include", nargs="*", default=[], help="fruit: types to always use (food/produce/banana)")
    a = ap.parse_args()
    theme, name = THEMES[a.theme], f"bins_from_registry_{a.theme}_s{a.seed}"
    show_logs(file=True)
    pc = Client()
    scene = Scene(pc, engine=engine_here(), seed=a.seed, name=f"bins of {theme.noun} on a table")

    print(f"{theme.noun} in the registry:")
    kinds = theme.choose(pc, random.Random(a.seed), include=tuple(a.include))
    scene.add(pc.instance("furniture/tables/tables", params={"length": TABLE["width"], "width": TABLE["depth"],
                                                             "height": TABLE["height"]}, seed=a.seed),
              position=(TABLE["depth"] / 2, 0.0, 0.0), yaw_deg=90, name="table")
    # The bins, each turned to face the robot (its registry X radial), on an arc as tight as their size allows.
    bins = [pc.instance(theme.container, params=theme.container_params, seed=a.seed * 10 + k)
            for k in range(len(kinds))]
    width = max(b.dimensions.size[2] for b in bins)
    depth = max(b.dimensions.size[0] for b in bins)
    holders = []
    places = bin_positions(theme, len(bins), width, depth)
    for k, ((slug, variety), inst, (r, ang)) in enumerate(zip(kinds, bins, places)):
        holder = scene.add(inst, position=(r * math.cos(ang), TABLE["height"], r * math.sin(ang)),
                           yaw_deg=-math.degrees(ang), name=f"bin_{k}")
        holders.append(holder)
        items = contents(pc, theme, slug, variety, a.seed * 1000 + k)
        scene.fill(holder, items, stop_after_misses=8)

    scene.release(holders)  # free bodies: a robot can move them
    scene.settle()
    check = scene.check(remove=True)
    scene.save(f"{name}/{name}.usda", self_contained=True)  # a folder that can be moved
    if len(check["passed"]) < MIN_PASSED:
        sys.exit(f"{len(check['passed'])} items passed check(), at least {MIN_PASSED} expected")


if __name__ == "__main__":
    main()
