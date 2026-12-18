"""26 cups on a table, one per letter of the alphabet, each holding that magnetic letter in 8 finishes: the starting
scene of a "spell a word" pick-and-place task.

Introduces: your own layout of holders, filled by fill(); density; holders released for a robot.
Builds on: 2_helpers/.

The script places the cups itself, on two arcs in front of the robot's place (at the origin, facing +x); the jukebox
fills them. The cups are then released, so a robot can lift one. SIZE scales cups and letters together: at 0.7 a cup
is 60 mm across, which a Franka hand (80 mm open) can grip; robots/franka_letter_cups.py adds the Franka.

    python examples/3_composing/01_letter_cups.py [SEED] [SIZE]
"""

import math
import string
import sys

from generator_jukebox import Client, engine_here, show_logs
from generator_jukebox.place import Scene

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 7
SIZE = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
MIN_PASSED = 120

TABLE = dict(depth=1.0, width=1.4, height=0.75)  # x (away from the robot), z (across), top height
CUP = "decor/tableware/mug"
CUP_PARAMS = {"showHandle": False, "vesselHeight": 0.075 * SIZE, "vesselTopDiameter": 0.085 * SIZE,
              "vesselBottomDiameter": 0.072 * SIZE, "vesselWallThickness": 0.004 * SIZE}
LETTER = "decor/wall/magnetic-letter"
# Real toy fridge letters: about 4 cm tall, 6 mm thick (the generator's default is a large 8.5 cm sign letter).
LETTER_SIZE = {"capHeight": 0.04, "thickness": 0.006, "bevelSize": 0.0008, "bevelThickness": 0.0008,
               "magnetThickness": 0.0008, "rimWidth": 0.0014, "rimHeight": 0.0008, "ribWidth": 0.001,
               "ribHeight": 0.0006}       # rim and ribs scaled down with the letter (the registry checks they fit)
LETTER_SIZE = {k: v * max(SIZE, 0.75) for k, v in LETTER_SIZE.items()}  # the generator's smallest letter is 3 cm tall
# Finishes: one colour each, one letter of each per cup. Left out: inserts (chalkboard, felt, cork), the mini bead
# alphabet (its own size) and the translucent neon (hard to see on a white table).
FINISHES = ["classic-yellow-fridge-a", "primary-red-gloss-b", "ocean-blue-satin-s", "lime-soft-touch-e",
            "bubblegum-thick-3", "metallic-gold-luxe-q", "vintage-cream-bakelite-r", "industrial-steel-sign-7"]
# Cups on two arcs around the robot, read left to right from the robot: A-M inside, N-Z outside, staggered.
ARCS = ((0.45, 13), (0.57, 13))  # (radius m, cups); 13 cups over the span keep ~10 cm between centres inside
SPAN = math.radians(80)          # each arc runs from +80 degrees (robot's left) to -80 degrees


def cup_positions():
    out = []
    for ring, (r, m) in enumerate(ARCS):
        half = SPAN * (1 - 0.5 / m) if ring % 2 else SPAN  # the outer arc staggered half a step
        angles = [half - 2 * half * i / (m - 1) for i in range(m)]
        out += [(r * math.cos(a), TABLE["height"] + 0.001, r * math.sin(a)) for a in angles]  # 1 mm above the table
    return out


show_logs(file=True)
pc = Client()
scene = Scene(pc, engine=engine_here(), seed=SEED, name="letters sorted into cups")

# The table, long side across the robot's front (the generator's length runs along x: turned 90 degrees).
scene.add(pc.instance("furniture/tables/tables", params={"length": TABLE["width"], "width": TABLE["depth"],
                                                         "height": TABLE["height"]}, seed=SEED),
          position=(TABLE["depth"] / 2, 0.0, 0.0), yaw_deg=90, name="table")

# The cups, then each filled with its letter in every finish.
letters = string.ascii_lowercase  # the generator's glyph names (it draws them as capitals)
cups = [scene.add(pc.instance(CUP, params=CUP_PARAMS, seed=SEED * 100 + k), position=pos,
                  name=f"cup_{ch.upper()}") for k, (ch, pos) in enumerate(zip(letters, cup_positions()))]
for k, (ch, cup) in enumerate(zip(letters, cups)):
    params = {**LETTER_SIZE, "character": ch}
    items = pc.instances([(LETTER, dict(preset=f, params=params, seed=SEED * 1000 + 10 * k + j, density=1200.0))
                          for j, f in enumerate(FINISHES)])  # ABS-like plastic: the letters' files carry a 1 kg mass
    scene.fill(cup, items)

scene.release(cups)  # free bodies: a robot can lift them
scene.settle()
check = scene.check(remove=True)
held = {k: h for k, h in check["holders"].items() if not h["ok"]}  # each cup: stayed put, kept its letters
print(f"cups: {len(check['holders']) - len(held)} of {len(check['holders'])} stay put and keep their letters",
      *[f"{k}: {h['why']}" for k, h in held.items()], sep="\n  ")
NAME = f"letter_cups_s{SEED}" + ("" if SIZE == 1.0 else f"_x{SIZE:g}")
scene.save(f"{NAME}/{NAME}.usda", self_contained=True)  # a folder that can be moved
if len(check["passed"]) < MIN_PASSED:
    sys.exit(f"{len(check['passed'])} items passed check(), at least {MIN_PASSED} expected")
