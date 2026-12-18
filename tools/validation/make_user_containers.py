"""Synthetic "user" containers for testing the placing helpers outside the registry.

Each is built from plain boxes and cylinders (no registry object, no part names worth relying on) and written in a
different file convention on purpose: OBJ in centimetres, STL in millimetres, USD with Z up in centimetres, GLB with
one fused unnamed mesh. The validation suite loads them with Scene.add_file and checks the same invariants as for
registry containers.

    python tools/validation/make_user_containers.py OUT_DIR

Needs numpy, trimesh and usd-core.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import trimesh


def slab(size, centre, rot_x=0.0, rot_z=0.0):
    m = trimesh.creation.box(extents=size)
    if rot_x:
        m.apply_transform(trimesh.transformations.rotation_matrix(math.radians(rot_x), [1, 0, 0]))
    if rot_z:
        m.apply_transform(trimesh.transformations.rotation_matrix(math.radians(rot_z), [0, 0, 1]))
    m.apply_translation(centre)
    return m


def rod(a, b, r=0.002):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = trimesh.creation.cylinder(radius=r, segment=[a, b], sections=8)
    return m


def fuse(meshes):
    return trimesh.util.concatenate(meshes)


# -- the containers, built Y up in metres -------------------------------------------------------------------------------
def tote():
    """A drafted tote 56 x 36 cm inside, 30 cm high: walls lean out 5 degrees."""
    W, D, H, t = 0.56, 0.36, 0.30, 0.01
    parts = [slab((W, t, D), (0, t / 2, 0))]
    lean = 5.0
    off = math.tan(math.radians(lean)) * H / 2
    parts += [slab((t, H, D + 0.02), (-W / 2 - off, H / 2, 0), rot_z=-lean),
              slab((t, H, D + 0.02), (W / 2 + off, H / 2, 0), rot_z=lean),
              slab((W + 0.06, H, t), (0, H / 2, -D / 2 - off), rot_x=lean),
              slab((W + 0.06, H, t), (0, H / 2, D / 2 + off), rot_x=-lean)]
    return fuse(parts)


def crate():
    """A slatted crate 50 x 34 x 25 cm: floor and walls of slats with 1 cm gaps."""
    W, D, H = 0.50, 0.34, 0.25
    parts = []
    for k in range(5):                                       # floor slats along x, 6 cm wide, 1 cm gaps
        z = -D / 2 + 0.035 + k * 0.07
        parts.append(slab((W, 0.012, 0.06), (0, 0.006, z)))
    for y in (0.04, 0.11, 0.18, 0.24):                       # wall slats, 1 cm gaps between them
        parts += [slab((W, 0.05, 0.012), (0, y, -D / 2)), slab((W, 0.05, 0.012), (0, y, D / 2)),
                  slab((0.012, 0.05, D), (-W / 2, y, 0)), slab((0.012, 0.05, D), (W / 2, y, 0))]
    for x in (-W / 2, W / 2):                                # corner posts
        for z in (-D / 2, D / 2):
            parts.append(slab((0.03, H, 0.03), (x, H / 2, z)))
    return fuse(parts)


def shelf_unit():
    """A shelf unit 80 x 120 x 40 cm: four 1.5 cm shelves with a 2 cm lip at the front."""
    W, H, D, t = 0.80, 1.20, 0.40, 0.02
    parts = [slab((t, H, D), (-W / 2, H / 2, 0)), slab((t, H, D), (W / 2, H / 2, 0)),
             slab((W, H, t), (0, H / 2, -D / 2))]
    for y in (0.0, 0.35, 0.70, 1.05):
        parts += [slab((W, 0.015, D), (0, y + 0.0075, 0)), slab((W, 0.02, 0.01), (0, y + 0.015 + 0.01, D / 2 - 0.005))]
    return parts                                             # separate parts, generic names


def wire_rack():
    """A dishwasher-style wire rack 50 x 40 cm: 2 mm wires, a floor grid, low walls, and rows of 8 cm tines every
    3.4 cm along the depth for plates."""
    W, D, r = 0.50, 0.40, 0.002
    parts = []
    for x in np.arange(-W / 2, W / 2 + 1e-6, 0.03):
        parts.append(rod((x, r, -D / 2), (x, r, D / 2), r))
    for z in np.arange(-D / 2, D / 2 + 1e-6, 0.03):
        parts.append(rod((-W / 2, 2 * r, z), (W / 2, 2 * r, z), r))
    for x in (-W / 2, W / 2):
        for z in np.arange(-D / 2, D / 2 + 1e-6, 0.03):
            parts.append(rod((x, 0, z), (x, 0.10, z), r))
    for z in (-D / 2, D / 2):
        for x in np.arange(-W / 2, W / 2 + 1e-6, 0.03):
            parts.append(rod((x, 0, z), (x, 0.10, z), r))
    for z in np.arange(-D / 2 + 0.03, D / 2 - 0.02, 0.034):  # tine rows across the width
        for x in np.arange(-W / 2 + 0.06, W / 2 - 0.05, 0.04):
            parts.append(rod((x, 2 * r, z), (x, 0.08, z), r))
    return fuse(parts)


def drawer_cabinet():
    """A 60 x 70 x 50 cm cabinet with its top drawer pulled out 30 cm, all one fused mesh with no useful names.
    The drawer: 54 x 15 x 44 cm inside, its floor at 52 cm."""
    W, H, D, t = 0.60, 0.70, 0.50, 0.018
    parts = [slab((t, H, D), (-W / 2, H / 2, 0)), slab((t, H, D), (W / 2, H / 2, 0)), slab((W, t, D), (0, H - t / 2, 0)),
             slab((W, t, D), (0, t / 2, 0)), slab((W, H, t), (0, H / 2, -D / 2))]
    pull, y0 = 0.30, 0.52
    dw, dd, dh = 0.56, 0.46, 0.15
    zc = pull
    parts += [slab((dw, t, dd), (0, y0 - t / 2, zc)),
              slab((t, dh, dd), (-dw / 2, y0 + dh / 2, zc)), slab((t, dh, dd), (dw / 2, y0 + dh / 2, zc)),
              slab((dw, dh, t), (0, y0 + dh / 2, zc - dd / 2)), slab((dw + 0.02, dh + 0.03, t), (0, y0 + dh / 2, zc + dd / 2))]
    return fuse(parts)


def sink():
    """A 1 m worktop (4 cm) with a 50 x 40 cm basin, 20 cm deep, set into it."""
    T, bw, bd, bh = 0.04, 0.50, 0.40, 0.20
    top = 0.90
    parts = [slab((0.25, T, 0.60), (-0.375, top - T / 2, 0)), slab((0.25, T, 0.60), (0.375, top - T / 2, 0)),
             slab((0.50, T, 0.10), (0, top - T / 2, -0.25)), slab((0.50, T, 0.10), (0, top - T / 2, 0.25))]
    b = 0.01
    yb = top - bh
    parts += [slab((bw, b, bd), (0, yb, 0)), slab((b, bh, bd), (-bw / 2, yb + bh / 2, 0)),
              slab((b, bh, bd), (bw / 2, yb + bh / 2, 0)), slab((bw, bh, b), (0, yb + bh / 2, -bd / 2)),
              slab((bw, bh, b), (0, yb + bh / 2, bd / 2))]
    return fuse(parts)


def tray():
    """A 40 x 32 x 5 cm organiser with 4 x 2 compartments, one fused mesh."""
    from generator_jukebox.place import tray_boxes

    return fuse([slab(size, centre) for size, centre in tray_boxes((0.40, 0.05, 0.32), columns=4, rows=2)])


def pallet():
    """A 120 x 80 cm pallet: seven top boards with gaps, three stringers, three bottom boards."""
    parts = []
    for k in range(7):
        x = -0.6 + 0.05 + k * (1.1 / 6)
        parts.append(slab((0.10, 0.022, 0.80), (x, 0.144 - 0.011, 0)))
    for z in (-0.36, 0, 0.36):
        parts.append(slab((1.2, 0.10, 0.08), (0, 0.022 + 0.05, z)))
        parts.append(slab((1.2, 0.022, 0.10), (0, 0.011, z)))
    return fuse(parts)


def cooler():
    """A 70 x 150 x 55 cm cooler cabinet, open front, three 8 mm glass shelves with a 1.5 cm lip at the front."""
    W, H, D, t = 0.70, 1.50, 0.55, 0.02
    parts = [slab((t, H, D), (-W / 2, H / 2, 0)), slab((t, H, D), (W / 2, H / 2, 0)), slab((W, t, D), (0, t / 2, 0)),
             slab((W, t, D), (0, H - t / 2, 0)), slab((W, H, t), (0, H / 2, -D / 2))]
    for y in (0.40, 0.80, 1.15):
        parts += [slab((W - 2 * t, 0.008, D - 0.04), (0, y, -0.01)), slab((W - 2 * t, 0.015, 0.006), (0, y + 0.011, D / 2 - 0.033))]
    return fuse(parts)


# -- writers in different conventions ---------------------------------------------------------------------------------
def write_obj_cm(mesh, path):
    m = mesh.copy()
    m.apply_scale(100.0)
    m.export(path)


def write_stl_mm(mesh, path):
    m = mesh.copy()
    m.apply_scale(1000.0)
    m.export(path)


def write_glb(mesh, path):
    trimesh.Scene(mesh).export(path)


def write_usd_zup_cm(meshes, path):
    from pxr import Gf, Usd, UsdGeom

    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 0.01)
    UsdGeom.Xform.Define(stage, "/Root")
    for k, m in enumerate(meshes if isinstance(meshes, list) else [meshes]):
        v = np.asarray(m.vertices) * 100.0
        v = np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1)        # Y up -> Z up
        um = UsdGeom.Mesh.Define(stage, f"/Root/geo_{k:02d}")
        um.CreatePointsAttr([Gf.Vec3f(*p) for p in v])
        um.CreateFaceVertexCountsAttr([3] * len(m.faces))
        um.CreateFaceVertexIndicesAttr([int(i) for i in np.asarray(m.faces).ravel()])
    stage.GetRootLayer().Save()


def main(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    made = {
        "tote_cm.obj": lambda p: write_obj_cm(tote(), p),
        "crate.glb": lambda p: write_glb(crate(), p),
        "shelf_unit_zup_cm.usda": lambda p: write_usd_zup_cm(shelf_unit(), p),
        "wire_rack_mm.stl": lambda p: write_stl_mm(wire_rack(), p),
        "drawer_cabinet_fused.glb": lambda p: write_glb(drawer_cabinet(), p),
        "sink_cm.obj": lambda p: write_obj_cm(sink(), p),
        "tray_fused.glb": lambda p: write_glb(tray(), p),
        "pallet_zup_cm.usda": lambda p: write_usd_zup_cm(pallet(), p),
        "cooler.glb": lambda p: write_glb(cooler(), p),
    }
    for name, write in made.items():
        write(out / name)
        print("wrote", out / name)


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "user-containers"))
