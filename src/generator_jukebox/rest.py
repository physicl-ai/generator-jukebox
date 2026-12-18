"""Resting poses decided by physics: an object is tried alone on a flat floor in MuJoCo, in each candidate pose.

A candidate (a face of the object's convex hull with the centre of mass over it) is kept when the object, set down
that way, comes to rest, and then stays in that pose through a sideways push in four directions. The pose kept is the
one the object rests in, as physics leaves it: an object set down on one small face of a faceted base settles onto the
whole base. The push is a sideways acceleration of g * tan(min_tilt) for a quarter of a second: an object must tilt
`min_tilt` degrees to tip over exactly when a steady push that strong tips it.

Frames: the jukebox's own (y up), converted here to MuJoCo's (z up).
"""
from __future__ import annotations

import math

G = 9.81
TIMESTEP = 0.002
FRICTION = 0.5           # PhysX's default material, as the stage check uses for objects without one
SETTLE = 1.5             # seconds an object may take to come to rest, set down in a candidate pose
STILL_SPEED = 0.02       # m/s: at rest below this ...
STILL_SPIN = 0.5         # rad/s: ... and this (a faceted base may rock a little) ...
STILL_FOR = 0.2          # s: ... for this long
PULL = 0.25              # s each push lasts (as check()'s bump)
SAME_POSE = 5.0          # degrees: after the push the object still rests the same way up
MERGE = 3.0              # degrees: two rest poses with their down directions this close are one pose
MAX_CANDIDATES = 48      # the heaviest candidates tried (by how often a dropped object lands that way)

_C = ((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0))   # y-up -> z-up: (x, y, z) -> (x, -z, y)


def _quat(R):
    """Rotation matrix -> MuJoCo quaternion (w, x, y, z)."""
    import numpy as np

    w = math.sqrt(max(0.0, 1.0 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1.0 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1.0 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1.0 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def rest_poses(pieces, candidates, min_tilt: float = 15.0):
    """`pieces`: the object's convex colliders, each an (n, 3) array of vertices in its own frame (y up).
    `candidates`: [(R, weight)], R a 3x3 rotation (y up) setting the object down on one face. Returns [(R, weight)]
    for the poses physics keeps: the object comes to rest and a push of g * tan(min_tilt) (0: none) leaves it resting
    the same way up. R is the rotation it rests in; weights of candidates that settle into the same pose add up."""
    import mujoco
    import numpy as np

    C = np.array(_C)
    cands = sorted(candidates, key=lambda c: -c[1])[:MAX_CANDIDATES]
    if not cands or not pieces:
        return []
    pieces_z = [np.asarray(v, float) @ C.T for v in pieces]
    allv = np.vstack(pieces_z)
    size = float(np.linalg.norm(allv.max(0) - allv.min(0)))
    spacing = 3 * size + 0.2
    per_row = max(1, int(math.ceil(math.sqrt(len(cands)))))

    assets = [f'<mesh name="p{k}" vertex="{" ".join(f"{x:.6g}" for x in v.ravel())}"/>' for k, v in enumerate(pieces_z)]
    # Each object meets the floor only, never another candidate (one rolling away would knock over its neighbour).
    geoms = "".join(f'<geom type="mesh" mesh="p{k}" contype="2" conaffinity="1"/>' for k in range(len(pieces_z)))
    bodies = []
    for i, (R, _) in enumerate(cands):
        Rz = C @ np.asarray(R, float) @ C.T
        lowest = float((allv @ Rz.T)[:, 2].min())
        x, y = (i % per_row) * spacing, (i // per_row) * spacing
        w, qx, qy, qz = _quat(Rz)
        bodies.append(f'<body name="b{i}" pos="{x:.6g} {y:.6g} {0.0005 - lowest:.6g}" quat="{w:.9g} {qx:.9g} {qy:.9g} '
                      f'{qz:.9g}"><freejoint/>{geoms}</body>')
    xml = f"""<mujoco>
  <option timestep="{TIMESTEP}" integrator="implicitfast" gravity="0 0 -{G}" iterations="40" tolerance="1e-8"/>
  <default><geom friction="{FRICTION}" condim="3" solref="0.004 1" margin="0.0005" density="500"/></default>
  <asset>{''.join(assets)}</asset>
  <worldbody><geom type="plane" size="{spacing * (per_row + 1)} {spacing * (per_row + 1)} 0.1" contype="1" conaffinity="2"/>{''.join(bodies)}</worldbody>
</mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    n = len(cands)
    lin = np.array([[6 * i, 6 * i + 1, 6 * i + 2] for i in range(n)])
    ang = lin + 3

    def run(seconds):
        """Step until every object has been still for STILL_FOR (or `seconds`); which ones were still at the end."""
        quiet = np.zeros(n)
        for _ in range(int(seconds / TIMESTEP)):
            mujoco.mj_step(model, data)
            v = np.linalg.norm(data.qvel[lin], axis=1)
            w = np.linalg.norm(data.qvel[ang], axis=1)
            quiet = np.where((v < STILL_SPEED) & (w < STILL_SPIN), quiet + TIMESTEP, 0.0)
            if (quiet >= STILL_FOR).all():
                break
        return quiet >= STILL_FOR

    def down_in_body():
        """For each object, the direction in its own frame that points down now."""
        return np.array([data.xmat[i + 1].reshape(3, 3).T @ (0.0, 0.0, -1.0) for i in range(n)])

    rested = run(SETTLE)
    down0 = down_in_body()
    frames = [data.xmat[i + 1].reshape(3, 3).copy() for i in range(n)]
    kept = rested.copy()
    if min_tilt > 0:
        a = G * math.tan(math.radians(min_tilt))
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            model.opt.gravity[:] = (a * dx, a * dy, -G)
            for _ in range(int(PULL / TIMESTEP)):
                mujoco.mj_step(model, data)
            model.opt.gravity[:] = (0.0, 0.0, -G)
            run(PULL)                                        # a moment between pushes, as check()'s bump
        # Judged on the outcome: at rest again, the same way up (one rolling or tipped over has turned).
        same = np.degrees(np.arccos(np.clip((down_in_body() * down0).sum(1), -1, 1))) < SAME_POSE
        kept &= run(SETTLE) & same

    out: list[tuple[object, float, object]] = []           # (R, weight, down direction in the object's frame)
    for i in np.nonzero(kept)[0]:
        Ry = C.T @ frames[i] @ C
        d = Ry.T @ np.array([0.0, -1.0, 0.0])
        for k, (R0, w0, d0) in enumerate(out):
            if math.degrees(math.acos(max(-1.0, min(1.0, float(d @ d0))))) < MERGE:
                out[k] = (R0, w0 + cands[i][1], d0)
                break
        else:
            out.append((Ry, cands[i][1], d))
    return [(R, w) for R, w, _ in out]
