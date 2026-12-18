"""A Franka arm at the goods-to-person station: opens a saved goods_to_person scene and adds the robot on the conveyor
line's table, facing the middle pod, for a "take an item out of a bin, put it on the line" task in Isaac Sim. The
jukebox is not used here: the scene it saved is the starting point.

Introduces: a robot facing a pod bin, in Isaac Sim.
Builds on: 4_scenes/01_goods_to_person.py (its saved scene).

    python examples/4_scenes/01_goods_to_person.py 1           the scene first (inside Isaac: engine "isaac", PhysX)
    ./python.sh examples/robots/franka_goods_to_person.py goods_to_person_s1.usda      (Isaac Sim's python)
    ./python.sh -m generator_jukebox.isaac goods_to_person_s1_franka.usda     (open it, play)

The Franka's base stands on the line table's top, ROBOT_BACK from the edge nearest the pods, in front of the pod
nearest the origin (the middle one), facing it. Table and pod are found from the saved scene by their registry slugs.
The middle pod's bins between about 1.0 and 1.3 m up are within the arm's reach; the bins are open at the front only
(the bin above covers each), so the hand goes in horizontally. The robot is a reference to Isaac's own asset library
(nothing of NVIDIA's is in this repository), so this script needs Isaac Sim. The result is written next to the scene
(`<scene>_franka.usda`, the same folder, so its relative asset paths hold); the scene is not changed. The pods'
contents are released by the example (movable rigid bodies): the robot can take them out.
"""

import sys
from pathlib import Path

ROBOT_BACK = 0.42  # m from the table's edge nearest the pods to the robot's base (the bins open ~5 cm beyond that edge)
FRANKA = "/Isaac/Robots/FrankaRobotics/FrankaPanda/franka.usd"  # in Isaac's asset library
TABLE_SLUG = "furniture/tables/tables"
POD_SLUG = "industrial/equipment/robotic-storage-pod"

if len(sys.argv) < 2 or not sys.argv[1].endswith((".usd", ".usda", ".usdc")):
    sys.exit("usage: franka_goods_to_person.py SCENE.usda   (a scene saved by 4_scenes/01_goods_to_person.py)")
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
from pxr import Gf, Usd, UsdGeom  # noqa: E402

stage = Usd.Stage.Open(str(scene_path))
if UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z:
    sys.exit(f"{scene_path.name}: not a Z-up stage (the jukebox saves Z up)")

bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])


def found(slug):
    prims = [p for p in stage.Traverse() if p.GetCustomDataByKey("physicl:slug") == slug]
    if not prims:
        sys.exit(f"{scene_path.name}: no {slug} in the scene (is it a goods_to_person scene?)")
    return [(p, bbox.ComputeWorldBound(p).ComputeAlignedRange()) for p in prims]


# The middle pod (nearest the origin across) and the line table in front of it.
pod, pod_box = min(found(POD_SLUG), key=lambda t: abs(t[1].GetMidpoint()[0]))
table, table_box = min(found(TABLE_SLUG), key=lambda t: abs(t[1].GetMidpoint()[0]))
facing = 1.0 if pod_box.GetMidpoint()[1] > table_box.GetMidpoint()[1] else -1.0   # the pods beyond the table along y
edge = table_box.GetMax()[1] if facing > 0 else table_box.GetMin()[1]              # the table's edge nearest the pods
top = table_box.GetMax()[2]
x = pod_box.GetMidpoint()[0]

# The robot on the table top, its x axis (forward) towards the pod. A mount carries the position (the robot file sets
# its own transform on its root).
mount = UsdGeom.Xform.Define(stage, "/World/FrankaMount")
mount.AddTranslateOp().Set(Gf.Vec3d(x, edge - facing * ROBOT_BACK, top))
mount.AddRotateZOp().Set(90.0 * facing)
franka = stage.DefinePrim("/World/FrankaMount/Franka", "Xform")
franka.GetReferences().AddReference(get_assets_root_path() + FRANKA)

out = scene_path.with_name(scene_path.stem + "_franka.usda")         # same folder: relative asset paths hold
stage.GetRootLayer().Export(str(out))
print(f"Franka at x={x:.3f} y={edge - facing * ROBOT_BACK:.3f}, base {top:.3f} m up, facing {pod.GetName()} across "
      f"{table.GetName()}: {out}")
if app is not None:
    app.close()
