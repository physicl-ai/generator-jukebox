"""Rebuild MuJoCo from a jukebox stage alone (usd_physics.mujoco_from_stage) and check its poses rest.

    python check_stage_mujoco.py STAGE.usda [SECONDS] [--max-drift METRES]

Prints a JSON report: convex parts per object, bodies, colliders MuJoCo could not reproduce exactly, and how far each
body moves in SECONDS of simulation (a stage whose poses were rested by settle() should barely move). With
--max-drift, exits 1 when a body moves further than that, or when a collider is not reproduced as written.
"""
import collections
import json
import sys
import time

import mujoco
import numpy as np
from pxr import Usd, UsdPhysics

from generator_jukebox.usd_physics import mujoco_from_stage

args = sys.argv[1:]
max_drift = float(args.pop(args.index("--max-drift") + 1)) if "--max-drift" in args else None
args = [a for a in args if a != "--max-drift"]
stage = Usd.Stage.Open(args[0])
seconds = float(args[1]) if len(args) > 1 else 2.0
parts = collections.Counter()
for p in stage.Traverse():
    if "/collision_parts/" in str(p.GetPath()) and p.HasAPI(UsdPhysics.CollisionAPI):
        parts[str(p.GetPath()).split("/")[4]] += 1
t = time.time()
xml, bodies, report = mujoco_from_stage(stage)
build = time.time() - t
m = mujoco.MjModel.from_xml_string(xml)
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
x0 = d.xpos.copy()
t = time.time()
for _ in range(int(seconds / m.opt.timestep)):
    mujoco.mj_step(m, d)
drift = {bodies[i - 1].rsplit("/", 1)[-1]: round(float(np.linalg.norm(d.xpos[i] - x0[i])), 4) for i in range(1, m.nbody)}
v = list(drift.values()) or [0.0]
print(json.dumps({
    "total_parts": sum(parts.values()), "parts_per_object": dict(parts.most_common()), "bodies": len(bodies),
    "geoms": m.ngeom, "build_s": round(build, 1), "sim_s": round(time.time() - t, 1), "simulated_s": seconds,
    "not_reproducible_count": len(report["not_reproducible"]), "not_reproducible": report["not_reproducible"][:10],
    "drift_max": max(v), "drift_median": float(np.median(v)), "over_2cm": {k: x for k, x in drift.items() if x > 0.02},
}, indent=1))
if max_drift is not None and (max(v) > max_drift or report["not_reproducible"]):
    sys.exit(1)
