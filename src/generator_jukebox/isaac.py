"""Put generated objects on a USD stage: Isaac Sim (`omni.usd.get_context().get_stage()`) or plain `pxr` (usd-core).

Only `pxr` is imported, so this works inside Isaac Sim and offline with `pip install usd-core`.
"""

from __future__ import annotations

import math
import os
import re
from pathlib import Path
from typing import Iterable, Sequence

from .client import Fill, Instance, _deprecated

def usd_frame(inst: Instance, layer: Path):
    """The object's box in its USD file's own frame: the exporter writes Z-up files, while the service's dimensions are
    in the registry frame (Y up, front +Z). Returns (up_axis, size_xy, min_up, center_xy) in that file's frame."""
    from pxr import Usd, UsdGeom

    up = UsdGeom.GetStageUpAxis(Usd.Stage.Open(str(layer), load=Usd.Stage.LoadNone))
    sx, sy, sz = inst.dimensions.size
    cx, cy, cz = inst.dimensions.center
    if up == UsdGeom.Tokens.z:          # registry (x, y, z) -> USD (x, -z, y)
        return up, (sx, sz), inst.dimensions.min[1], (cx, -cz)
    return up, (sx, sz), inst.dimensions.min[1], (cx, cz)


def add_to_stage(stage, instances: Sequence[Instance], *, directory: str | os.PathLike[str] = "physicl-assets",
                 root: str = "/World/Objects", origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
                 gap: float = 0.02, per_row: int | None = None, units: str = "stage") -> list[str]:
    """Deprecated since 1.0, removed in 2.0: use `Scene` (generator_jukebox.place).

    Reference each instance's USD into `root` and lay them out on a grid on the ground, using their dimensions.

    Objects are Y up in the registry; the grid follows the stage's up axis (Isaac Sim stages are usually Z up).
    `units="stage"` scales metres to the stage's metersPerUnit. Returns the prim paths.
    """
    _deprecated("isaac.add_to_stage")
    from pxr import Gf, Sdf, UsdGeom

    for inst in instances:
        if inst.format != "usd":
            raise ValueError(f"{inst.slug}: ask for format='usd' to place it on a USD stage")
    z_up = UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z
    scale = 1.0 / UsdGeom.GetStageMetersPerUnit(stage) if units == "stage" else 1.0
    per_row = per_row or max(1, math.ceil(math.sqrt(len(instances))))
    UsdGeom.Xform.Define(stage, root)
    paths, x, z, row_depth = [], 0.0, 0.0, 0.0
    for i, inst in enumerate(instances):
        if i and i % per_row == 0:
            x, z, row_depth = 0.0, z + row_depth + gap, 0.0
        layer = Path(inst.download(directory)).resolve()
        up, (sx, sz), base, (fx, fy) = usd_frame(inst, layer)
        name = re.sub(r"[^A-Za-z0-9_]", "_", inst.slug.split("/")[-1]) + f"_{i:03d}"
        prim_path = f"{root}/{name}"
        xf = UsdGeom.Xform.Define(stage, prim_path)
        xf.GetPrim().GetReferences().AddReference(str(layer))
        api = UsdGeom.XformCommonAPI(xf)
        asset_z_up = up == UsdGeom.Tokens.z
        # Footprint centre on its grid cell, base on the ground; rotate only if the file's up axis differs.
        gx, gz = x + sx / 2, z + sz / 2
        if z_up:
            if not asset_z_up:
                api.SetRotate(Gf.Vec3f(90, 0, 0))   # Y-up file on a Z-up stage
                fx, fy = fx, -fy
            api.SetTranslate(Gf.Vec3d((origin[0] + gx - fx) * scale, (origin[1] - gz - fy) * scale, (origin[2] - base) * scale))
        else:
            if asset_z_up:
                api.SetRotate(Gf.Vec3f(-90, 0, 0))  # Z-up file on a Y-up stage
                fx, fy = fx, -fy
            api.SetTranslate(Gf.Vec3d((origin[0] + gx - fx) * scale, (origin[1] - base) * scale, (origin[2] + gz - fy) * scale))
        if scale != 1.0:
            api.SetScale(Gf.Vec3f(scale, scale, scale))
        prim = xf.GetPrim()
        prim.SetCustomDataByKey("physicl:slug", inst.slug)
        prim.SetCustomDataByKey("physicl:seed", int(inst.seed or 0))
        prim.SetCustomDataByKey("physicl:hash", inst.hash)
        paths.append(prim_path)
        x += sx + gap
        row_depth = max(row_depth, sz)
    return paths


def add_fill(stage, fill: Fill, path: str, *, position: tuple[float, float, float] = (0.0, 0.0, 0.0),
             yaw_deg: float = 0.0, directory: str | os.PathLike[str] = "physicl-assets") -> list[str]:
    """Deprecated since 1.0, removed in 2.0: use `Scene` (generator_jukebox.place).

    Put a filled container (from `Client.fill`) on a Z-up stage: the container at `position` (where its origin
    goes, metres) turned by `yaw_deg` about Z, and each object at its resting pose inside, under `path`/Contents.
    Returns the prim paths of the contents."""
    _deprecated("isaac.add_fill")
    from pxr import Gf, Usd, UsdGeom

    if UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z:
        raise ValueError("add_fill expects a Z-up stage (Isaac Sim's default)")
    for inst in (fill.container, *(p.instance for p in fill.items)):
        if inst.format != "usd":
            raise ValueError(f"{inst.slug}: ask for format='usd' to place it on a USD stage")
    # Registry (x, y, z), Y up, maps to Z-up (x, -z, y): a proper rotation (+90 degrees about X), so a registry
    # rotation q = (w, v) is the stage rotation (w, M v). The exporter writes Z-up files, already in that frame; a Y-up
    # file is turned by the same +90 degrees about X first.
    to_stage = Gf.Quatd(math.cos(math.pi / 4), Gf.Vec3d(math.sin(math.pi / 4), 0, 0))

    def reference(prim_path: str, inst: Instance, translate, rotation):
        layer = Path(inst.download(directory)).resolve()
        xf = UsdGeom.Xform.Define(stage, prim_path)
        xf.GetPrim().GetReferences().AddReference(str(layer))
        z_up = UsdGeom.GetStageUpAxis(Usd.Stage.Open(str(layer), load=Usd.Stage.LoadNone)) == UsdGeom.Tokens.z
        x, y, z, w = rotation
        q = Gf.Quatd(w, Gf.Vec3d(x, -z, y))
        if not z_up:
            q = q * to_stage
        xf.ClearXformOpOrder()
        xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*translate))
        xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(q.GetNormalized())
        prim = xf.GetPrim()
        prim.SetCustomDataByKey("physicl:slug", inst.slug)
        prim.SetCustomDataByKey("physicl:seed", int(inst.seed or 0))
        prim.SetCustomDataByKey("physicl:hash", inst.hash)
        return prim_path

    group = UsdGeom.Xform.Define(stage, path)
    api = UsdGeom.XformCommonAPI(group)
    api.SetRotate(Gf.Vec3f(0, 0, yaw_deg))
    api.SetTranslate(Gf.Vec3d(*position))
    reference(f"{path}/Container", fill.container, (0, 0, 0), (0, 0, 0, 1))
    UsdGeom.Xform.Define(stage, f"{path}/Contents")
    paths = []
    for k, p in enumerate(fill.items):
        x, y, z = p.position
        paths.append(reference(f"{path}/Contents/item_{k:02d}", p.instance, (x, -z, y), p.rotation))
    return paths


# -- the loader: a saved jukebox scene in Isaac Sim ----------------------------------------------------------------
USAGE = """Open a saved jukebox scene in Isaac Sim, run its physics and report how far things move.

    python -m generator_jukebox.isaac SCENE.usda [--seconds 3] [--headless] [--cpu] [--max-drift METRES]

Run with Isaac Sim's python (it starts Isaac Sim). The scene opens as saved by Scene.save(): objects, colliders,
rigid bodies and a ground, all from the file. A dome light is added if the scene has no light (on the session layer:
the file is not modified). PhysX then steps the scene for --seconds and the report says, per rigid body, how far it
moved (a jukebox scene is at rest: nothing should move more than a few millimetres). The report is printed as JSON
and written next to the scene as <scene>_isaac.json. With a window (default) Isaac Sim stays open, simulation
playing, until it is closed; --headless exits after the report. --cpu runs PhysX on the CPU (session layer).
Exit code 1 when the scene cannot be opened or simulated, or, with --headless --max-drift, when a body moves further
than METRES."""


def load(scene: str | os.PathLike[str], seconds: float = 3.0, headless: bool = False, cpu: bool = False,
         max_drift: float | None = None) -> dict:
    """The loader as a function (see USAGE): open `scene` in Isaac Sim, step its physics `seconds`, report drift.
    Starts Isaac Sim (SimulationApp) itself, so it must run with Isaac Sim's python, before any omni import.
    The report has "ok": False when the scene has no rigid body PhysX can read, or, with `max_drift` (metres), when
    a body moves further than that. An error after Isaac Sim started ends the process at once with exit code 1,
    without going through Isaac Sim's own shutdown (which can end the process with its own exit code)."""
    import json
    import statistics
    import sys
    import time
    import traceback

    path = str(Path(scene).resolve())
    if not Path(path).is_file():
        raise FileNotFoundError(f"no such scene file: {path}")
    report: dict = {"scene": path, "physx": "cpu" if cpu else "as authored (gpu)"}
    t = time.time()
    try:
        from isaacsim import SimulationApp
    except ImportError as e:
        raise ImportError("the loader needs Isaac Sim: run it with Isaac Sim's python (python.sh)") from e
    app = SimulationApp({"headless": headless})
    report["app_start_s"] = round(time.time() - t, 1)
    try:
        import omni.timeline
        import omni.usd
        from omni.physx import get_physx_interface
        from pxr import Sdf, Usd, UsdLux, UsdPhysics

        t = time.time()
        if not omni.usd.get_context().open_stage(path):
            raise RuntimeError(f"Isaac Sim could not open {path}")
        stage = omni.usd.get_context().get_stage()
        report["open_s"] = round(time.time() - t, 2)
        with Usd.EditContext(stage, stage.GetSessionLayer()):        # the file itself is not modified
            if not any(p.HasAPI(UsdLux.LightAPI) or p.IsA(UsdLux.BoundableLightBase) or p.IsA(UsdLux.NonboundableLightBase)
                       for p in stage.Traverse()):
                UsdLux.DomeLight.Define(stage, "/World/JukeboxLight").CreateIntensityAttr(1000.0)
                report["light"] = "dome light added"
            if cpu:
                for sc in [p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]:
                    sc.AddAppliedSchema("PhysxSceneAPI")
                    sc.CreateAttribute("physxScene:enableGPUDynamics", Sdf.ValueTypeNames.Bool).Set(False)
                    sc.CreateAttribute("physxScene:broadphaseType", Sdf.ValueTypeNames.Token).Set("MBP")
        bodies = [str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI) and p.IsActive()]
        report["rigid_bodies"] = len(bodies)

        physx = get_physx_interface()
        t = time.time()
        physx.force_load_physics_from_usd()
        report["physics_load_s"] = round(time.time() - t, 2)

        def positions():
            out = []
            for b in bodies:
                tr = physx.get_rigidbody_transformation(b)
                out.append(tuple(float(v) for v in tr["position"]) if tr and tr.get("ret_val", True) else None)
            return out

        dt = 1 / 120
        p0 = positions()
        t = time.time()
        for i in range(int(seconds / dt)):
            physx.update_simulation(dt, (i + 1) * dt)
        wall = time.time() - t
        p1 = positions()
        # By the body's path under the scene, not its last name alone: two bodies can share a last name.
        common = os.path.commonpath(bodies) if len(bodies) > 1 else ""
        drift = {(b[len(common):].lstrip("/") if common not in ("", "/") else b): round(
                     sum((a - c) ** 2 for a, c in zip(x, y)) ** 0.5, 4)
                 for b, x, y in zip(bodies, p0, p1) if x and y}
        vals = list(drift.values())
        report |= {"simulated_s": seconds, "wall_s": round(wall, 2),
                   "drift_m": {"bodies": len(vals), "max": max(vals) if vals else None,
                               "median": statistics.median(vals) if vals else None,
                               "over_2cm": {k: v for k, v in sorted(drift.items(), key=lambda kv: -kv[1]) if v > 0.02}}}
        why = []
        if bodies and not vals:
            why.append("PhysX reported no rigid body's position")
        if max_drift is not None and vals and max(vals) > max_drift:
            why.append(f"a body moved {max(vals):.3f} m, more than {max_drift} m")
        report["ok"] = not why
        if why:
            report["failed"] = why
        print("JUKEBOX-ISAAC " + json.dumps(report), flush=True)
        Path(path.rsplit(".", 1)[0] + "_isaac.json").write_text(json.dumps(report, indent=1))
        if not headless:                                              # the window stays open, simulation playing
            omni.timeline.get_timeline_interface().play()
            while app.is_running():
                app.update()
    except Exception:  # noqa: BLE001 - whatever failed inside Isaac Sim: say it, and end with a failing exit code
        traceback.print_exc()
        print("JUKEBOX-ISAAC-FAILED", flush=True)
        sys.stderr.flush()
        os._exit(1)                                                   # not through app.close(): see the docstring
    if not report["ok"] and headless:
        sys.stdout.flush()
        os._exit(1)
    app.close()
    return report


def main(argv: Sequence[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m generator_jukebox.isaac", description=USAGE,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene", help="a scene saved by Scene.save() (.usda, .usdc or .usd)")
    ap.add_argument("--seconds", type=float, default=3.0, help="simulated seconds for the drift report (default 3)")
    ap.add_argument("--headless", action="store_true", help="no window: report and exit")
    ap.add_argument("--cpu", action="store_true", help="PhysX on the CPU (session layer; the file is not modified)")
    ap.add_argument("--max-drift", type=float, default=None, metavar="METRES",
                    help="with --headless: exit 1 when a body moves further than this while simulating")
    a = ap.parse_args(argv)
    load(a.scene, a.seconds, a.headless, a.cpu, a.max_drift)


if __name__ == "__main__":
    main()
