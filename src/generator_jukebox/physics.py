"""Settle a filled container on the client: drop the packed objects under gravity until they rest, with MuJoCo.

`Client.fill` packs its objects without physics (see `pack`); this turns those packed poses into resting ones, on the
machine that will use them. Needs the `mujoco` extra (`pip install generator-jukebox[mujoco]`: mujoco, usd-core).

    fill = pc.fill(container, contents, format="usd")
    fill = settle(fill, directory="assets")      # same Fill, resting poses; objects that fell out are left out

Colliders: each object is the convex hull of its mesh (as Isaac's convexHull approximation). The container is
hollow, so it is split into small convex pieces (`piece`, default 2.5 cm, each given `thickness`), a convex
decomposition that keeps its inside open.
"""

from __future__ import annotations

import math
import os
from dataclasses import replace
from pathlib import Path
from typing import Sequence

from .client import Fill, Instance, Placement, _deprecated

# Registry frame (Y up, front +Z) <-> USD files and stages (Z up): (x, y, z) -> (x, -z, y).
def _to_z_up(p):
    x, y, z = p
    return (x, -z, y)


def _from_z_up(p):
    x, y, z = p
    return (x, z, -y)


def _mesh(layer: Path):
    """Every mesh of a USD file, in the file's frame (Z up for the service's files): points (n x 3 array) and
    triangles (m x 3 array), vectorised (a fruit can have tens of thousands of points)."""
    import numpy as np
    from pxr import Gf, Usd, UsdGeom

    stage = Usd.Stage.Open(str(layer))
    fix = Gf.Matrix4d(1)
    if UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z:      # a Y-up file: +90 degrees about X, like the exporter
        fix = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1, 0, 0), 90))
    cache = UsdGeom.XformCache()
    all_pts, all_tris, base = [], [], 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        mesh = UsdGeom.Mesh(prim)
        points = mesh.GetPointsAttr().Get()
        counts = mesh.GetFaceVertexCountsAttr().Get()
        indices = mesh.GetFaceVertexIndicesAttr().Get()
        if not points or not counts:
            continue
        m = np.array(cache.GetLocalToWorldTransform(prim) * fix)          # row-vector convention: p' = [p 1] M
        p = np.asarray(points, dtype=np.float64)
        all_pts.append(p @ m[:3, :3] + m[3, :3])
        counts = np.asarray(counts)
        idx = np.asarray(indices) + base
        starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
        tris = [np.stack([idx[starts[counts > j]], idx[starts[counts > j] + j], idx[starts[counts > j] + j + 1]], 1)
                for j in range(1, int(counts.max()) - 1)]
        all_tris.extend(tris)
        base += len(p)
    pts = np.concatenate(all_pts) if all_pts else np.zeros((0, 3))
    tris = np.concatenate(all_tris) if all_tris else np.zeros((0, 3), dtype=int)
    return pts, tris


def _pieces(pts, tris, piece: float, thickness: float):
    """A hollow mesh as small convex pieces: triangles grouped by the cell of their centre, each group with copies of
    its vertices pushed `thickness` behind the surface (so a flat group still has a volume)."""
    import numpy as np

    a, b, c = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
    n = np.cross(b - a, c - a)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    keys = np.floor((a + b + c) / 3 / piece).astype(np.int64)
    _, group = np.unique(keys, axis=0, return_inverse=True)
    group = group.ravel()
    # Triangles grouped by sorting once (stable: within a group, the original order), not one scan per group.
    order = np.argsort(group, kind="stable")
    out = []
    for sel in (np.split(order, np.flatnonzero(np.diff(group[order])) + 1) if len(group) else []):
        v = np.concatenate([a[sel], b[sel], c[sel]])
        nn = np.concatenate([n[sel]] * 3)
        verts = np.unique(np.concatenate([v, v - nn * thickness]).round(6), axis=0)
        if len(verts) >= 4:
            out.append(verts)
    return out


def _fmt(vs) -> str:
    import numpy as np

    return " ".join(np.char.mod("%.6g", np.asarray(vs, dtype=np.float64).ravel()))


def settle(fill: Fill, directory: str | os.PathLike[str] = "physicl-assets", *, seconds: float = 4.0,
           friction: float = 0.6, density: float = 900.0, piece: float = 0.025, thickness: float = 0.004,
           timestep: float = 0.002, max_hull: int = 48) -> Fill:
    """Deprecated since 1.0, removed in 2.0: use `Scene` (generator_jukebox.place).

    Drop `fill`'s objects into its container under gravity until they rest (or `seconds` of simulated time) and
    return the same Fill with their resting poses; `moved` says how far each one went. Objects that end outside the
    container are left out, and `stats["settle"]` reports the run. Needs USD instances (`format="usd"`). Each object's
    hull keeps at most `max_hull` vertices; "still" means no object moves faster than 5 mm/s for a quarter second."""
    _deprecated("physics.settle")
    import mujoco
    import numpy as np

    for inst in (fill.container, *(p.instance for p in fill.items)):
        if inst.format != "usd":
            raise ValueError(f"{inst.slug}: settle needs format='usd' (it reads the meshes)")
    cpts, ctris = _mesh(Path(fill.container.download(directory)))
    pieces = _pieces(cpts, ctris, piece, thickness)
    box = (cpts[:, 0].min(), cpts[:, 0].max(), cpts[:, 1].min(), cpts[:, 1].max())

    assets, world = [], []
    for k, verts in enumerate(pieces):
        assets.append(f'<mesh name="c{k}" vertex="{_fmt(verts)}" maxhullvert="16"/>')
        world.append(f'<geom type="mesh" mesh="c{k}" contype="1" conaffinity="1" group="1"/>')
    meshes: dict[str, str] = {}
    for k, p in enumerate(fill.items):
        h = p.instance.hash
        if h not in meshes:
            pts, _ = _mesh(Path(p.instance.download(directory)))
            meshes[h] = f"m{len(meshes)}"
            assets.append(f'<mesh name="{meshes[h]}" vertex="{_fmt(pts)}" maxhullvert="{max_hull}"/>')
        x, y, z = _to_z_up(p.position)
        qx, qy, qz, qw = p.rotation
        sx, sy, sz = _to_z_up((qx, qy, qz))
        world.append(
            f'<body name="b{k}" pos="{x:.6g} {y:.6g} {z + 0.001:.6g}" quat="{qw:.6g} {sx:.6g} {sy:.6g} {sz:.6g}">'
            f'<freejoint/><geom type="mesh" mesh="{meshes[h]}" density="{density}"/></body>')
    xml = f"""<mujoco>
  <option timestep="{timestep}" integrator="implicitfast" gravity="0 0 -9.81" solver="CG" iterations="40"
          tolerance="1e-6" jacobian="sparse" cone="pyramidal"/>
  <default><geom friction="{friction} 0.005 0.0001" solref="0.004 1" condim="4"/></default>
  <asset>{''.join(assets)}</asset>
  <worldbody><geom type="plane" size="5 5 0.1"/>{''.join(world)}</worldbody>
</mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    steps, still = 0, 0
    linear = np.arange(model.nv).reshape(-1, 6)[:, :3].ravel() if model.nv else np.array([], dtype=int)
    for steps in range(1, int(seconds / timestep) + 1):
        mujoco.mj_step(model, data)
        speed = float(np.abs(data.qvel[linear]).max()) if linear.size else 0.0
        still = still + 1 if speed < 0.005 else 0
        if still * timestep >= 0.25:                     # nothing moving for a quarter of a second
            break
    items, out, moved = [], 0, []
    for k, p in enumerate(fill.items):
        b = model.body(f"b{k}").id
        pos = tuple(float(v) for v in data.xpos[b])
        w, qx, qy, qz = (float(v) for v in data.xquat[b])
        reg_pos = _from_z_up(pos)
        rx, ry, rz = _from_z_up((qx, qy, qz))
        d = math.dist(reg_pos, p.position)
        if not (box[0] < pos[0] < box[1] and box[2] < pos[1] < box[3] and pos[2] > 0):
            out += 1
            continue
        moved.append(d)
        items.append(replace(p, position=reg_pos, rotation=(rx, ry, rz, w), moved=d))
    stats = dict(fill.stats)
    stats["settle"] = {
        "engine": f"mujoco {mujoco.__version__}",
        "simulated": round(steps * timestep, 3),
        "still": still * timestep >= 0.25,
        "fellOut": out,
        "maxMoved": round(max(moved, default=0.0), 4),
        "containerPieces": len(pieces),
    }
    return replace(fill, items=tuple(items), stats=stats)
