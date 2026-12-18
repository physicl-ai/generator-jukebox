"""PhysX (Isaac Sim) as the engine of `Scene.settle()` and `Scene.check()`: the stage's own physics, stepped where
Isaac will run it.

Used only inside a running Isaac Sim app (`kit_running()`); nothing here imports Isaac at module load. The stage is
simulated as written by `to_stage()` (colliders, masses, materials, solver settings, GPU or CPU as authored), with
PhysX's write-back to USD turned off for the run: the rested poses are read from PhysX and written by the caller into
the settled-pose ops. Anything this module authors for the run (contact reports, gravity changes for a trip or a bump)
goes on a temporary layer under the session layer, removed afterwards; the stage's own layers are not touched.
"""

from __future__ import annotations

import logging
import math
import sys
import time
from typing import Iterable, Sequence


log = logging.getLogger(__name__)


def kit_running() -> bool:
    """True inside a running Isaac Sim (Kit) app with PhysX loaded: SimulationApp started, or Isaac's GUI."""
    app_mod = sys.modules.get("omni.kit.app")
    if app_mod is None:
        return False
    try:
        app = app_mod.get_app()
        if app is None or (hasattr(app, "is_running") and not app.is_running()):
            return False
        import omni.physx  # noqa: F401

        return True
    except Exception:
        return False


def engine_here(headless: bool = True) -> str:
    """The physics engine for a script run here: "isaac" where Isaac Sim is installed, else "mujoco".

    `Scene(pc, engine=engine_here())`: with Isaac Sim's python the script runs on PhysX. Isaac Sim is started headless
    now (SimulationApp) unless it already runs (Script Editor, a started SimulationApp); call this before anything
    imports `omni` (importing generator_jukebox is fine). Elsewhere (no `isaacsim` package) it is "mujoco".
    Once Isaac Sim is started here, an uncaught error prints its traceback and ends the process with exit code 1
    (Isaac Sim's own shutdown would end it with 0); `sys.exit(code)` keeps its code."""
    if kit_running():
        return "isaac"
    try:
        from isaacsim import SimulationApp
    except ImportError:
        return "mujoco"
    global _app
    _app = SimulationApp({"headless": headless})

    def _fail(kind, value, tb):
        import os
        import traceback

        traceback.print_exception(kind, value, tb)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)

    sys.excepthook = _fail
    log.info("engine: isaac (Isaac Sim started, headless=%s)", headless)
    return "isaac"


_app = None   # the SimulationApp engine_here() started, kept alive for the script's lifetime


def _gravity(stage):
    """The physics scene prim and its gravity vector (stage units/s²); the default is 9.81 m/s² along -up."""
    from pxr import Gf, UsdGeom, UsdPhysics

    scenes = [p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
    if not scenes:
        raise RuntimeError("no UsdPhysics.Scene on the stage: call Scene.to_stage() first")
    sc = UsdPhysics.Scene(scenes[0])
    d = sc.GetGravityDirectionAttr().Get()
    m = sc.GetGravityMagnitudeAttr().Get()
    if d is None or Gf.Vec3f(d).GetLength() < 1e-9:
        d = (0.0, 0.0, -1.0) if UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z else (0.0, -1.0, 0.0)
    if m is None or not math.isfinite(m) or m < 0:
        m = 9.81 / UsdGeom.GetStageMetersPerUnit(stage)
    n = math.sqrt(sum(float(v) ** 2 for v in d))
    return scenes[0], tuple(float(v) / n * float(m) for v in d)


def rest(stage, bodies: Sequence[str], seconds: float, pulls: Iterable | None = None, dt: float = 1 / 120,
         overlap: float = 0.003, contacts: bool = True, label: str = "settle (physx)", hold: Sequence[str] = ()) -> dict:
    """Step PhysX on `stage`: first the `pulls` ((duration s, acceleration (x, y, z) in stage units/s²) each: the
    items feel gravity minus it, as in a moving holder's frame), then `seconds` of rest. `bodies` are the rigid-body
    prim paths to read back. Returns {"start": {path: (pos, quat xyzw)}, "end": {...}, "overlaps": {(a, b): depth},
    "timing": {...}}: overlaps are contacts deeper than `overlap` at the start, between body paths (anything else
    is "fixed"), depth negative in stage units. `hold`: body paths that do not feel the pulls (an acceleration
    cancels each), only gravity."""
    import carb.settings
    import omni.physx
    import omni.usd
    from pxr import PhysicsSchemaTools, PhysxSchema, Sdf, Usd, UsdUtils

    timing: dict = {}
    settings = carb.settings.get_settings()
    keep = {k: settings.get(k) for k in ("/physics/updateToUsd", "/physics/updateVelocitiesToUsd")}
    session = stage.GetSessionLayer()
    temp = Sdf.Layer.CreateAnonymous("jukebox-physx")
    # Everything from here changes the session (Isaac's settings, a layer on the stage, the attached stage): whatever
    # fails, it is put back.
    try:
        for k in keep:
            settings.set(k, False)                                   # PhysX must not rewrite the prims' transforms

        session.subLayerPaths.insert(0, temp.identifier)
        body_set = set(bodies)
        scene_prim, g0 = _gravity(stage)
        edit = Usd.EditContext(stage, Usd.EditTarget(temp))
        with edit:
            if contacts:
                for path in bodies:
                    api = PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(path))
                    api.CreateThresholdAttr().Set(0.0)

        physx = omni.physx.get_physx_interface()
        sim = omni.physx.get_physx_simulation_interface()
        ctx = omni.usd.get_context()
        own = ctx.get_stage() is not None and ctx.get_stage() == stage
        previous = sim.get_attached_stage()
        try:
            t = time.time()
            if own:
                physx.release_physics_objects()
                physx.force_load_physics_from_usd()
            else:                                                    # an in-memory or other stage: attach it for the run
                sim.attach_stage(UsdUtils.StageCache.Get().Insert(stage).ToLongInt())
            timing["load_s"] = round(time.time() - t, 2)

            def read():
                out = {}
                for path in bodies:
                    tr = physx.get_rigidbody_transformation(path)
                    if tr and tr.get("ret_val", True):
                        out[path] = (tuple(float(v) for v in tr["position"]), tuple(float(v) for v in tr["rotation"]))
                return out

            start = read()
            clock = [0.0]
            pulls = list(pulls or [])
            total = 1 + sum(max(1, int(round(d / dt))) for d, _ in pulls) + max(1, int(round(seconds / dt)))
            from .place import _Progress                             # one progress format for both engines

            progress = _Progress(label, total, dt)

            def step(duration):
                n = max(1, int(round(duration / dt)))
                for _ in range(n):
                    clock[0] += dt
                    physx.update_simulation(dt, clock[0])
                    progress.tick()
                return n

            # Start overlaps from the first substep's contacts: the report polled after a step holds its last substep,
            # when PhysX has already pushed things apart; the events come for every substep.
            batches = []
            sub = sim.subscribe_contact_report_events(lambda h, d: batches.append((list(h), list(d)))) if contacts else None
            t = time.time()
            step(dt)                                                 # first step: cooking left over, first contacts
            timing["first_step_s"] = round(time.time() - t, 2)
            sub = None                                               # unsubscribes
            found = {}
            if batches:
                headers, data = batches[0]
                for h in headers:
                    a = str(PhysicsSchemaTools.intToSdfPath(h.actor0))
                    b = str(PhysicsSchemaTools.intToSdfPath(h.actor1))
                    a, b = (a if a in body_set else "fixed"), (b if b in body_set else "fixed")
                    if a == b == "fixed":
                        continue
                    for c in data[h.contact_data_offset: h.contact_data_offset + h.num_contact_data]:
                        if c.separation < -overlap:
                            key = tuple(sorted((a, b)))
                            found[key] = min(found.get(key, 0.0), float(c.separation))

            def set_gravity(v):
                n = math.sqrt(sum(x * x for x in v))
                with Usd.EditContext(stage, Usd.EditTarget(temp)):
                    from pxr import Gf, UsdPhysics

                    sc = UsdPhysics.Scene(scene_prim)
                    sc.CreateGravityDirectionAttr().Set(Gf.Vec3f(*(x / n for x in v)) if n > 1e-9 else Gf.Vec3f(0, 0, -1))
                    sc.CreateGravityMagnitudeAttr().Set(float(n))

            t = time.time()
            steps = 0
            def set_hold(pull):
                with Usd.EditContext(stage, Usd.EditTarget(temp)):
                    from pxr import Gf

                    for path in hold:
                        f = PhysxSchema.PhysxForceAPI.Apply(stage.GetPrimAtPath(path))
                        f.CreateModeAttr().Set("acceleration")
                        f.CreateWorldFrameEnabledAttr().Set(True)
                        f.CreateForceAttr().Set(Gf.Vec3f(*pull))
                        f.CreateForceEnabledAttr().Set(any(pull))

            for dur, pull in (pulls or []):
                set_gravity(tuple(g - p for g, p in zip(g0, pull)))
                if hold:
                    set_hold(tuple(float(p) for p in pull))
                steps += step(dur)
            if pulls:
                set_gravity(g0)
                if hold:
                    set_hold((0.0, 0.0, 0.0))
            steps += step(seconds)
            wall = time.time() - t
            timing |= {"simulated_s": round(steps * dt, 3), "steps": steps, "wall_s": round(wall, 2),
                       "realtime_factor": round(steps * dt / wall, 2) if wall > 0 else None}
            end = read()
        finally:
            if own:
                physx.release_physics_objects()                      # the next Play parses the stage again, rested poses
            else:
                sim.detach_stage()
                if previous:
                    sim.attach_stage(previous)
    finally:
        if temp.identifier in session.subLayerPaths:
            session.subLayerPaths.remove(temp.identifier)
        for k, v in keep.items():
            settings.set(k, True if v is None else v)
    log.debug("physx: %d bodies, %s", len(bodies), timing)
    return {"start": start, "end": end, "overlaps": found, "timing": timing}
