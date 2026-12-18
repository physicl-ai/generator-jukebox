"""Goods-to-person picking: three robotic storage pods side by side, their front bins packed with e-commerce items,
and a conveyor line along their fronts where an arm drops what it picks.

Introduces: a whole robot cell: holders in a row, a height limit under the floor above, holders released.
Builds on: 3_composing/.

Modelled on a storage-pod picking cell (Kiva-style pods of fabric bins). The robot arm is yours, added to the saved
scene (robots/franka_goods_to_person.py). The registry has no belt conveyor: an industrial table stands in, the same
one as 4_scenes/02_conveyor_line.py. Every object is requested with seed 1, so another SEED changes which items go in
which bin and how they pack, not the objects. The front bins are picked by the pod generator's own part names.

    python examples/4_scenes/01_goods_to_person.py [SEED]
"""

import random
import re
import sys

from generator_jukebox import Client, engine_here, show_logs
from generator_jukebox.place import Scene

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1
MIN_PASSED = 200
PER_BIN = 12      # candidates offered to each bin: fill() packs what fits and skips the rest (a full bin)
BANDS = False     # elastic bands across the bin openings, as in the photo; off: an arm reaches in (robots/)

show_logs(file=True)
pc = Client()
scene = Scene(pc, engine=engine_here(), seed=SEED, name="goods-to-person station")
rng = random.Random(SEED)

# Three pods side by side, their front faces (+Z) towards the robot cell; one object, placed three times.
POD = pc.instance("industrial/equipment/robotic-storage-pod", params={"showBands": BANDS}, seed=1)
pods = [scene.add(POD, position=(x, 0.0, 0.0), name=f"pod_{k}") for k, x in enumerate((-1.05, 0.0, 1.05))]

centre = lambda p: (p.min(0) + p.max(0)) / 2


def front_bins(pod):
    """Each front bin as one part list for fill(): its floor, with the dividers and lip parts that stand on it, and
    the floor above as the height limit (the bins open at the front, each covered by the bin above)."""
    front = [(i, n, p) for i, (n, p, _) in enumerate(pod.parts) if re.search(r"_F\d+_\d+$", n)]
    floors = [(i, p) for i, n, p in front if n.startswith("BinFloor")]
    walls = [(i, p) for i, n, p in front if n.startswith(("Divider", "Band", "Lip"))]
    if not floors:  # the generator's part names changed: say so, instead of saving empty pods
        sys.exit(f"pod: no part named BinFloor*_F<row>_<col>; its parts: {sorted({n for n, _, _ in pod.parts})[:12]}")
    levels = sorted({round(float(p[:, 1].max()), 3) for _, p in floors})
    top = float(pod.mesh()[0][:, 1].max())
    out = []
    for i, p in floors:
        y = float(p[:, 1].max())
        above = min([l for l in levels if l > y + 0.02], default=top)
        x0, x1 = p[:, 0].min() - 0.01, p[:, 0].max() + 0.01
        # A wall of this bin lies within its width: anything across the whole row (the bands, when shown) has its
        # middle in the middle bins and would widen those to the whole pod.
        parts = [i] + [k for k, q in walls if x0 <= q[:, 0].min() and q[:, 0].max() <= x1
                       and y - 0.01 <= centre(q)[1] <= above - 0.01]
        out.append(dict(parts=parts, ceiling=above - 0.008))
    return out


# E-commerce products, each one object reused across the bins.
ITEMS = [("containers/packaging/cardboard-box", "parcel-small", None),
         ("containers/packaging/cardboard-box", None, {"length": 0.16, "wid": 0.11, "hei": 0.07}),
         ("containers/packaging/cardboard-box", None, {"length": 0.12, "wid": 0.10, "hei": 0.10}),
         ("containers/packaging/cereal-biscuit-carton", "single-serve-carton", None),
         ("containers/packaging/cereal-biscuit-carton", "biscuit-carton", None),
         ("containers/packaging/cereal-biscuit-carton", "cracker-carton", None),
         ("containers/packaging/cereal-biscuit-carton", "chocolate-cereal-carton", None),
         ("decor/objects/books", None, None),
         ("containers/packaging/juice-box", None, None)]
pool = [pc.instance(slug, preset=preset, params=params, seed=1) for slug, preset, params in ITEMS]

for pod in pods:
    bins = front_bins(pod)
    for b in bins:
        scene.fill(pod, rng.choices(pool, k=PER_BIN), part=b["parts"], height_limit=b["ceiling"], inset=0.01)

# The conveyor line along the pods' fronts (an industrial table stands in), across the three pods.
front = max(float(p.mesh()[0][:, 2].max()) for p in pods)
LINE = dict(length=3.2, width=0.70, height=0.80, gap=0.05)  # the table generator's longest; the gap to the pods
scene.add(pc.instance("furniture/tables/tables", preset="industrial",
                      params={"length": LINE["length"], "width": LINE["width"], "height": LINE["height"],
                              "topMaterial": "painted-steel"}, seed=1),
          position=(0.0, 0.0, front + LINE["gap"] + LINE["width"] / 2), name="conveyor_line")

scene.settle(shake=6.0 if BANDS else 0.0)
scene.release(pods)  # free bodies: a drive unit lifts and moves them
scene.settle()
check = scene.check(remove=True)
scene.save(f"goods_to_person_s{SEED}.usda")
if len(check["passed"]) < MIN_PASSED:
    sys.exit(f"{len(check['passed'])} items passed check(), at least {MIN_PASSED} expected")
