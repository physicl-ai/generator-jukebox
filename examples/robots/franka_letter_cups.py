"""A Franka arm beside the alphabet cups: opens a saved letter_cups scene and adds the robot, for a "spell a word"
pick-and-place task in Isaac Sim. The jukebox is not used here: the scene it saved is the starting point.

Introduces: adding a robot to a saved scene, in Isaac Sim.
Builds on: 3_composing/01_letter_cups.py (its saved scene).

    python examples/3_composing/01_letter_cups.py 7 0.7                     the scene first, with cups a Franka can grip (60 mm across)
    ./python.sh examples/robots/franka_letter_cups.py letter_cups_s7_x0.7/letter_cups_s7_x0.7.usda     (Isaac Sim's python)
    ./python.sh -m generator_jukebox.isaac letter_cups_s7_x0.7/letter_cups_s7_x0.7_franka.usda   (open it, play)

The Franka stands on a pedestal ROBOT_BACK behind the table's near edge (the side facing the cups' arcs, -x), its
base at the table's height, centred on the table across. Robot and pedestal are found from the saved scene: its table
(the registry's `furniture/tables/tables`) gives the edge and the height. The robot is a reference to Isaac's own
asset library (nothing of NVIDIA's is in this repository), so this script needs Isaac Sim. The result is written
next to the scene (`<scene>_franka.usda`, the same folder, so its relative asset paths hold); the scene is not
changed. The cups in letter_cups scenes are released (movable rigid bodies): the robot can lift them.
"""

import sys
from pathlib import Path

ROBOT_BACK = 0.18  # m behind the table's near edge: the robot's base clear of the table (cups 0.63-0.75 m from it)
PEDESTAL = dict(width=0.28, depth=0.26, centre_x=-0.04)  # under the Franka's base plate (its centre at x = -0.04)
FRANKA = "/Isaac/Robots/FrankaRobotics/FrankaPanda/franka.usd"  # in Isaac's asset library
TABLE_SLUG = "furniture/tables/tables"

if len(sys.argv) < 2 or not sys.argv[1].endswith((".usd", ".usda", ".usdc")):
    sys.exit("usage: franka_letter_cups.py SCENE.usda   (a scene saved by 3_composing/01_letter_cups.py)")
scene_path = Path(sys.argv[1]).resolve()
if not scene_path.exists():
    sys.exit(f"{scene_path}: no such file")

try:  # run with Isaac Sim's python: start the app unless one is running (Isaac's asset library needs it)
    import omni.usd  # noqa: F401
    app = None
except ImportError:
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True})

from isaacsim.storage.native import get_assets_root_path  # noqa: E402
from pxr import Gf, Usd, UsdGeom, UsdPhysics  # noqa: E402

stage = Usd.Stage.Open(str(scene_path))
if UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z:
    sys.exit(f"{scene_path.name}: not a Z-up stage (the jukebox saves Z up)")

# The table: the registry's table in the scene, the one nearest the origin (where letter_cups puts the robot's place).
bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
tables = [p for p in stage.Traverse() if p.GetCustomDataByKey("physicl:slug") == TABLE_SLUG]
if not tables:
    sys.exit(f"{scene_path.name}: no {TABLE_SLUG} in the scene (is it a letter_cups scene?)")
boxes = [bbox.ComputeWorldBound(p).ComputeAlignedRange() for p in tables]
k = min(range(len(boxes)), key=lambda i: abs(boxes[i].GetMidpoint()[0]) + abs(boxes[i].GetMidpoint()[1]))
table = boxes[k]
near_x, top, mid_y = table.GetMin()[0], table.GetMax()[2], table.GetMidpoint()[1]

# The robot on its pedestal. A mount at the pedestal's top carries the position (the robot file sets its own transform
# on its root); the pedestal is a static box under the same mount, from the floor to the table's height.
mount = UsdGeom.Xform.Define(stage, "/World/FrankaMount")
mount.AddTranslateOp().Set(Gf.Vec3d(near_x - ROBOT_BACK, mid_y, top))
pedestal = UsdGeom.Cube.Define(stage, "/World/FrankaMount/Pedestal")
pedestal.CreateSizeAttr(1.0)
pedestal.AddTranslateOp().Set(Gf.Vec3d(PEDESTAL["centre_x"], 0.0, -top / 2))
pedestal.AddScaleOp().Set(Gf.Vec3f(PEDESTAL["width"], PEDESTAL["depth"], top))
pedestal.CreateDisplayColorAttr([Gf.Vec3f(0.36, 0.39, 0.42)])
UsdPhysics.CollisionAPI.Apply(pedestal.GetPrim())                    # static: a collider, no rigid body
franka = stage.DefinePrim("/World/FrankaMount/Franka", "Xform")
franka.GetReferences().AddReference(get_assets_root_path() + FRANKA)

out = scene_path.with_name(scene_path.stem + "_franka.usda")         # same folder: relative asset paths hold
stage.GetRootLayer().Export(str(out))
print(f"Franka at x={near_x - ROBOT_BACK:.3f} m, base {top:.3f} m up, beside {tables[k].GetName()}: {out}")
if app is not None:
    app.close()
