"""<One line: what the scene is.>

<Where it comes from: a request, or a photo (what it shows).>

| Element | Generator | Size / preset | Fit | Why |
|---|---|---|---|---|
| <holder> | <family/sub-family/generator> | <size or preset> | <good|acceptable|poor|stand-in|missing> | <what differs> |
| <objects> | <family/sub-family/generator> | <count, size range> | <fit> | <why this one> |

Placing: <which helper places what, and why that one>.
Varies with the seed:
  objects   <what goes where: families, designs, how many, how full>
  helpers   <arrangements the seed chooses between>
  holders   <generators or presets, sizes, settings, colours, where they stand>
Fixed, and why: <what the user asked for; what makes the setting real>.
Gaps: <what the registry or the helpers cannot do yet, left out or replaced>.

Who decides what:
  the jukebox (from the geometry)   <what the helpers found and placed: supports, insides, spots, rest, check>
  this script (by hand)             <every choice made by reading a generator: parts picked by THEIR names (say the
                                    names, and that another generator or a renamed part breaks them), angles, which
                                    support is used for what, which objects go where>

    python <this_file>.py [SEED]          # from scenes/<scene-name>/ next to the clone: writes physicl-assets/, the stage and its log there
"""
import random
import sys

from generator_jukebox import Client, engine_here, show_logs
from generator_jukebox.place import Scene

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1
NAME = f"my_scene_s{SEED}"
rng = random.Random(SEED)  # every choice that varies the scene is drawn from this, through draw()


def draw(what, options, n=None):
    """One of `options` (or `n` of them), chosen by the seed and printed: two seeds are compared by these lines."""
    chosen = rng.choice(options) if n is None else rng.sample(options, n)
    print(f"DRAW {what}: {chosen}")
    return chosen


# Registry frame: Y up, front +Z, metres; an object's origin is the middle of its base.
# REPLACE: the generators and sizes of the scene (pc.objects(q=...), pc.describe(slug), pc.dimensions(slug, ...)).
# The values below only make the template run as is: a surface, a container on it, items packed into it.
# Every request says what it stands for (usage statistics, sent with the request): `wanted` the element as the user
# names it, `match` from its Fit (good: "match"; acceptable or poor: "close"; stand-in: "stand-in"), `role` "holder"
# (things go on or in it) or "object" (placed).
SURFACE = dict(slug="furniture/tables/tables", params={"length": 1.2, "width": 0.8, "height": 0.75},
               wanted="table", match="match")
CONTAINER = dict(slug="containers/packaging/tote", params={}, wanted="tote", match="match")
ITEMS = dict(slug="containers/packaging/can", count=(10, 20), wanted="cans", match="match")
MIN_PASSED = 8  # REPLACE: the fewest objects the scene must keep to be worth saving

show_logs(file=True)  # progress on screen; the whole run in <this_file>.log.jsonl
pc = Client()  # the user's token (PHYSICL_API_KEY, or the file `login` saved): never read or printed here
# engine_here(): PhysX (Isaac Sim started headless) where Isaac Sim is installed, else MuJoCo
scene = Scene(pc, engine=engine_here(), seed=SEED, name="my scene")  # REPLACE: the scene's name

# -- holders: fixed things, positioned by the script (scene layout) ----------------------------------------------------
surface = scene.add(pc.instance(SURFACE["slug"], params=SURFACE["params"], seed=SEED, wanted=SURFACE["wanted"],
                                match=SURFACE["match"], role="holder"), name="surface")
top = scene.shelves(surface)[-1]["y"]  # the highest support found in its geometry: where the container stands
container = scene.add(pc.instance(CONTAINER["slug"], params=CONTAINER["params"], seed=SEED,
                                  wanted=CONTAINER["wanted"], match=CONTAINER["match"], role="holder"),
                      position=(0.0, top + 0.001, 0.0), name="container")

# -- objects: from the registry, varied by the seed; placed by helpers only (docs: helpers.md) ---------------------
items = pc.variations(ITEMS["slug"], draw("how many items", range(ITEMS["count"][0], ITEMS["count"][1] + 1)), seed=SEED, wanted=ITEMS["wanted"],
                      match=ITEMS["match"], role="object")
report = scene.fill(container, items)  # REPLACE: the helper that gives the arrangement wanted
for note in report.notes:  # why an object was not placed, if any
    print("skipped:", note)

# -- rested, checked, saved: always this ending, in this order ---------------------------------------------------------
scene.settle()  # rests the scene on its USD stage (built here)
check = scene.check(remove=True)  # bumped once and kept as it lands; failing objects are taken out: what is saved passes
# The scene for Isaac Sim / Isaac Lab (python -m generator_jukebox.isaac <file>), and <name>.scene.json next to it
# for the mini-scenes app. self_contained: the folder can be moved or uploaded as is.
scene.save(f"{NAME}/{NAME}.usda", self_contained=True)
if len(check["passed"]) < MIN_PASSED:
    sys.exit(f"{len(check['passed'])} of {MIN_PASSED} kept: {check['failed']}")
