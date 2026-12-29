"""A grocery tote on a table, packed to its rim as brought home from the shop: tall items standing out of it, produce
on top, everything held by what is packed around it.

Introduces: packing a deep container in layers: several fill() calls, in the order a person packs.
Builds on: 2_helpers/02_fill_tote.py (one fill(): a poured mix, as in a bin to pick from).

Placing, in this order:
  1. the tallest item (a baguette) standing on the floor against a wall: stood on anything else, it falls;
  2. a low layer of filler on the floor, as high as its tallest compact item (a can) plus 1 cm, from the items'
     own sizes: a typed height under the cans' lets almost none in, and nothing then holds the tall items up;
  3. the tall items standing on it (rotations="standing"; without it a carton or a cereal box may go in lying);
  4. filler around them up to the rim: it holds them up. Far more filler is asked than fits (about 3 times);
  5. produce on top, a little over the rim.
Varies with the seed: which filler kinds and designs, which tall items and their presets, which produce, the table
and the tote (size, colour), where the tote stands and its turn.
Fixed, and why: the order of the layers (it is what makes the tote full and the tall items stand).

Who decides what:
  the jukebox (from the geometry)   the table top (shelves()), the tote's inside, where every item rests, settle, check
  this script (by hand)             which items are filler, tall or produce; COMPACT and ABOVE_RIM; where the tote
                                    stands; no part names used

    python examples/3_composing/03_packed_tote.py [SEED]
"""
import random
import sys

from generator_jukebox import Client, engine_here, show_logs
from generator_jukebox.place import Scene

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1
MIN_PASSED = 30
COMPACT = 0.15       # filler items up to this high set the floor layer (cans, jars); taller ones only fill around
ABOVE_RIM = 0.30     # tall items may rise this far over the rim
rng = random.Random(SEED)

show_logs(file=True)
pc = Client()
scene = Scene(pc, engine=engine_here(), seed=SEED, name="packed grocery tote")

table = scene.add(pc.instance("furniture/tables/kitchen-table", preset="farmhouse",
                              params={"length": round(rng.uniform(1.1, 1.5), 2), "width": 0.85, "height": 0.75},
                              seed=SEED, wanted="kitchen table", match="match", role="holder"), name="table")
top_y = scene.shelves(table)[-1]["y"]
tote_h = round(rng.uniform(0.28, 0.32), 2)
tote = scene.add(pc.instance("containers/packaging/tote",
                             params={"length": round(rng.uniform(0.56, 0.62), 2), "width": 0.40, "height": tote_h,
                                     "color": rng.choice(["#4a4a3e", "#3c3f43", "#5b6b4e"]), "label": "none"},
                             seed=SEED, wanted="grocery tote", match="close", role="holder"),
                 position=(rng.uniform(-0.15, 0.15), top_y + 0.001, rng.uniform(-0.05, 0.05)),
                 yaw_deg=rng.uniform(-8, 8), name="tote")
rim = top_y + tote_h

O = dict(match="match", role="object")
FILLER = [("containers/packaging/can", "food-400g-tomato", "tinned tomatoes"),
          ("containers/packaging/can", "food-800g-beans", "tinned beans"),
          ("containers/packaging/can", "beverage-330ml-citrus", "soda can"),
          ("containers/packaging/juice-box", "one-litre-capped-brick", "juice carton"),
          ("containers/packaging/cereal-biscuit-carton", "cracker-carton", "cracker box"),
          ("containers/packaging/tetrapak", "vegetable-broth", "broth carton"),
          ("containers/packaging/jar", "jam", "jam jar")]
TALL = [("containers/packaging/cereal-box", ["golden-corn-flakes", "berry-granola", "minimal-organic-oats"], "cereal box"),
        ("containers/packaging/cartons-milk-juice", ["milk-whole-quart", "milk-two-pct"], "milk carton"),
        ("containers/packaging/jar", ["sauce"], "jar of pasta sauce"),
        ("containers/packaging/tetrapak", ["oat-milk", "lemon-iced-tea"], "drink carton")]
PRODUCE = [("food/produce/carrots", ["fresh-leafy-bunch"], "bunch of carrots"),
           ("food/produce/banana-studio", ["full-hand", "small-hand"], "bananas")]

filler_req = [(slug, dict(preset=preset, seed=SEED * 100 + 10 * i + k, wanted=wanted, **O))
              for i, (slug, preset, wanted) in enumerate(rng.sample(FILLER, 5)) for k in range(3)]  # 3 designs each
tall_req = [("food/dishes/bread", dict(preset="french-baguette", seed=SEED, wanted="baguette", **O))]
tall_req += [(slug, dict(preset=rng.choice(presets), seed=SEED, wanted=wanted, **O))
             for slug, presets, wanted in rng.sample(TALL, 3)]
produce_req = [(slug, dict(preset=rng.choice(presets), seed=SEED, wanted=wanted, **O)) for slug, presets, wanted in PRODUCE]
produce_req += [("food/produce/orange", dict(preset=rng.choice(["valencia", "washington-navel"]), seed=SEED * 1000 + k,
                                             wanted="oranges", **O)) for k in range(3)]
objs = pc.instances(filler_req + tall_req + produce_req, on_error="reseed")
n1, n2 = len(filler_req), len(tall_req)
filler, (baguette, *tall), produce = objs[:n1], objs[n1:n1 + n2], objs[n1 + n2:]
many = [rng.choice(filler) for _ in range(90)]                    # about 3 times what the tote takes
heights = [o.dimensions.size[1] for o in filler]                  # metres, Y up
floor_layer = max([h for h in heights if h <= COMPACT] or [min(heights)]) + 0.01
print(f"floor layer: {floor_layer * 100:.0f} cm")
on_top = produce[:2] + [produce[2 + k % 3] for k in range(rng.randint(4, 6))]

steps = [("baguette", scene.fill(tote, [baguette], rotations="standing", height_limit=rim + ABOVE_RIM + 0.1)),
         ("floor layer", scene.fill(tote, many, height_limit=top_y + floor_layer)),
         ("tall, standing", scene.fill(tote, tall, rotations="standing", height_limit=rim + ABOVE_RIM)),
         ("filler around", scene.fill(tote, many, height_limit=rim)),
         ("produce on top", scene.fill(tote, on_top, height_limit=rim + 0.12))]
for what, r in steps:
    print(f"{what}: placed {r.placed}, skipped {r.skipped}")

scene.settle()
check = scene.check(remove=True)
scene.save(f"packed_tote_s{SEED}.usda")
if len(check["passed"]) < MIN_PASSED:
    sys.exit(f"{len(check['passed'])} items passed check(), at least {MIN_PASSED} expected")
