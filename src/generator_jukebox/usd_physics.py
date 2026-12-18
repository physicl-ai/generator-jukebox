"""The USD scene's physics, made exact for both engines, and read back for MuJoCo.

The USD stage written by Scene.to_stage() is the scene: Isaac Sim loads it, and MuJoCo only stabilizes the poses of
its elements. For poses stable in MuJoCo to be stable in Isaac, both engines must simulate the same physics, so:

- write_shapes(): every collider (colliders.py) is written into the stage as an explicit convex mesh of at most HULL_LIMIT vertices
  (PhysX's default hull limit), with approximation "convexHull". PhysX then takes the hull of exactly those points
  without simplifying it, and MuJoCo takes the hull of the same points: the same shape in both.
- mujoco_from_stage(): builds the MuJoCo model from the stage's UsdPhysics description (rigid bodies, static and
  kinematic things, colliders, mass, physics materials, gravity), never from anything outside the stage, and lists
  what it could not reproduce exactly.
"""

from __future__ import annotations

import math
from typing import Any

HULL_LIMIT = 64          # PhysX's default convex hull vertex limit
CORNER_LOSS = 0.008      # metres: a hull cut to HULL_LIMIT points that leaves more than this outside is cut corners first
FLAT_SHARE = 0.04        # a flat face of a hull this share of its area or more (a jar's base: about 10%) keeps its outline
FLAT_POINTS = 16         # ... with up to this many points spread along it (a 16-sided base is 98% as wide as a round one)
FLAT_BUDGET = 32         # ... and all such outlines together at most this many of the HULL_LIMIT points
CONTACT_OFFSET = 0.002   # metres: PhysX starts generating contacts this far out (its automatic value misbehaves on
                         # small, thin parts on the GPU); rest offset 0: shapes rest touching, as in MuJoCo
SOLVER_ITERATIONS = 16   # PhysX position iterations per body (default 4): parts hanging on thin hooks need more
MAX_DEPENETRATION_VELOCITY = 0.2  # m/s: how fast PhysX may push overlapping bodies apart. Its default lets a box pressed
                         # into the thin panels of the box below be launched (a palletized stack threw boxes 1.4 m);
                         # capped at 0.2, overlaps resolve gently, as with MuJoCo's soft contacts (pallet test, 5 Dec 2026:
                         # 0.2 → worst 4.2 cm, 0.5 → 5.7 cm, 1.0 → a box thrown 78 cm, uncapped → 1.4 m)
DEFAULT_FRICTION = 0.5   # PhysX's default friction when no physics material is bound
FRICTION_COMBINE = "physxMaterial:frictionCombineMode"   # how PhysX combines two materials' friction (default average)
DEFAULT_DENSITY = 1000.0  # PhysX's default density (kg/m³) when neither mass nor density is authored


# -- geometry ----------------------------------------------------------------------------------------------------
def hull(points, limit: int = HULL_LIMIT, unique: bool = True):
    """Convex hull of `points` with at most `limit` vertices: (vertices, triangles). Beyond the limit, the hull's
    vertices are spread evenly (_spread). Where that leaves part of the object more than CORNER_LOSS outside (about 2% of registry
    objects, which lost up to 2.5 cm), the vertices are chosen corners first instead (_corners_first). The limit is
    not lower because a closer hull of a jar or a fruit is rounder, and it rolls in check()'s bump test. Either way the result is inside the object's own hull. Returns None for degenerate input
    (fewer than 4 points not on one plane). `unique=False`: the points are already distinct and sorted, skip that
    step."""
    import numpy as np
    from scipy.spatial import ConvexHull, QhullError

    p = np.asarray(points, float).reshape(-1, 3)
    if unique:
        p = np.unique(p, axis=0)
    if len(p) < 4:
        return None
    try:
        h = ConvexHull(p)
    except QhullError:
        try:
            h = ConvexHull(p, qhull_options="QJ")
        except QhullError:
            return None
    v = p[h.vertices]
    if len(v) > limit:
        # Flat faces first: the outline of each large flat face (a base, a lid) is kept, so an object stands on its
        # whole base in every engine (a jar's 64 points spread evenly kept 4 of its base's: it stood on 61 x 33 mm
        # instead of 80 mm round, and tipped at 12 degrees instead of 28; 8 Dec 2026).
        seed = _flat_outlines(p, h, min(FLAT_BUDGET, limit // 2))
        kept = _spread(v, limit, seed)
        try:
            h = ConvexHull(kept)
            if float((v @ h.equations[:, :3].T + h.equations[:, 3]).max()) > CORNER_LOSS:
                kept = _corners_first(v, limit, seed)
                h = ConvexHull(kept)
        except QhullError:
            return None
        v = kept[h.vertices]
        h = ConvexHull(v)
        return v, h.simplices
    # Within the limit: the triangles renumbered onto the hull's vertices (one qhull call, not two). The vertices
    # are the same as a second hull of them would give; only coplanar faces may be split into triangles differently,
    # which neither engine reads (PhysX and MuJoCo take the hull of the points).
    remap = np.full(len(p), -1, dtype=np.int64)
    remap[h.vertices] = np.arange(len(h.vertices))
    return v, remap[h.simplices]


def _flat_outlines(p, h, budget: int) -> list[int]:
    """Indices (into p[h.vertices], the hull's vertices) of points along the outline of each large flat face of the
    hull `h` of points `p`: faces whose triangles lie within 0.5 mm of one plane, FLAT_SHARE of the hull's area or more,
    largest first; up to FLAT_POINTS per face, spread evenly along its outline, `budget` in all."""
    import numpy as np
    from scipy.spatial import ConvexHull, QhullError

    tri = p[h.simplices]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    total = float(area.sum())
    if total <= 0:
        return []
    normals, offsets = h.equations[:, :3], h.equations[:, 3]
    where = {int(g): j for j, g in enumerate(h.vertices)}            # point index -> index among the hull's vertices
    free = np.ones(len(tri), bool)
    out: list[int] = []
    for f in np.argsort(-area):
        if not free[f] or len(out) >= budget:
            continue
        n, d = normals[f], offsets[f]
        # the triangles on this plane: normal within 2 degrees, every corner within 0.5 mm of it
        on = free & (normals @ n > math.cos(math.radians(2.0))) & (np.abs(tri @ n + d[None]).max(1) < 0.0005)
        free &= ~on
        if area[on].sum() < FLAT_SHARE * total:
            continue
        ids = np.unique(h.simplices[on].ravel())
        e1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
        e1 /= np.linalg.norm(e1)
        q = np.column_stack([p[ids] @ e1, p[ids] @ np.cross(n, e1)])
        try:
            ring = ids[ConvexHull(q).vertices]                         # the outline, in order round the face
        except (QhullError, ValueError):
            continue
        k = min(FLAT_POINTS, len(ring), budget - len(out))
        if len(ring) > k:                                              # evenly along the outline's length
            pts = p[ring]
            seg = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
            at = np.concatenate([[0.0], np.cumsum(seg)[:-1]])
            ring = ring[np.unique([int(np.argmin(np.abs(at - t))) for t in np.linspace(0, seg.sum(), k, endpoint=False)])]
        out += [where[int(i)] for i in ring if int(i) in where and where[int(i)] not in out]
    return out[:budget]


def _corners_first(v, limit: int, seed=()):
    """`limit` of the hull vertices `v`, chosen so their hull loses as little as possible: those in `seed` (indices:
    flat faces' outlines), the extremes along four diagonals, then again and again the vertex farthest outside the
    hull of those chosen. Where qhull cannot grow the hull point by point (nearly flat or degenerate input), the points
    are spread evenly instead (_spread)."""
    import numpy as np
    from scipy.spatial import ConvexHull, QhullError

    start = np.array([[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]])
    keep = list(dict.fromkeys([int(i) for i in seed] + [int(np.argmax(v @ d)) for d in start]))
    h = None
    try:
        h = ConvexHull(v[keep], incremental=True)
        while len(keep) < limit:
            out = (v @ h.equations[:, :3].T + h.equations[:, 3]).max(1)
            i = int(np.argmax(out))
            if out[i] <= 1e-9:                            # nothing left outside
                break
            h.add_points(v[[i]])
            keep.append(i)
    except (QhullError, ValueError):
        return _spread(v, limit, seed)
    finally:
        if h is not None:
            h.close()
    return v[keep]


def _spread(v, limit: int, seed=()):
    """`limit` of the points `v`, spread evenly: those in `seed` (indices: flat faces' outlines), the two extremes
    along x, then each time the point farthest from those chosen. It can leave a corner out (then _corners_first)."""
    import numpy as np

    keep = list(dict.fromkeys([int(i) for i in seed] + [int(np.argmax(v[:, 0])), int(np.argmin(v[:, 0]))]))
    d = np.min([np.linalg.norm(v - v[i], axis=1) for i in keep], axis=0)
    while len(keep) < limit:
        i = int(np.argmax(d))
        keep.append(i)
        d = np.minimum(d, np.linalg.norm(v - v[i], axis=1))
    return v[keep]


def mesh_triangles(mesh) -> tuple[Any, Any]:
    """Points and triangles (fan-triangulated polygons) of a UsdGeom.Mesh, in its own frame."""
    import numpy as np

    pts = np.asarray(mesh.GetPointsAttr().Get() or [], float).reshape(-1, 3)
    counts = list(mesh.GetFaceVertexCountsAttr().Get() or [])
    idx = list(mesh.GetFaceVertexIndicesAttr().Get() or [])
    tris, k = [], 0
    for c in counts:
        tris += [(idx[k], idx[k + j], idx[k + j + 1]) for j in range(1, c - 1)]
        k += c
    return pts, np.asarray(tris, dtype=np.int64).reshape(-1, 3)


def _relative(prim, frame_prim, cache):
    """4 x 4 matrix (numpy, column-vector convention) taking `prim`'s local points into `frame_prim`'s frame."""
    import numpy as np

    m = cache.GetLocalToWorldTransform(prim) * cache.GetLocalToWorldTransform(frame_prim).GetInverse()
    return np.array(m, float).T


# -- explicit convex colliders in the stage ------------------------------------------------------------------
def write_shapes(stage, body_prim, shapes, part_names, role: str) -> dict:
    """Write an object's colliders (colliders.py: decided once, placed against, simulated) under
    `<body_prim>/collision_parts`, already in the prim's own frame: [(part index or -1, vertices, triangles)]. Each
    shape is bound to the physics material of the USD mesh its part came from (matched by name: the USD names are the
    GLB part names made valid and numbered), else to the object's most common one. The object's own mesh colliders
    are switched off. One batch (Sdf change block). Returns {"parts", "shapes_with_material"}."""
    import re
    from collections import Counter

    import numpy as np
    from pxr import Sdf, Tf, UsdGeom, UsdPhysics, UsdShade, Vt

    root = body_prim.GetPath().AppendChild("collision_parts")
    meshes = [p for p in _descendants(body_prim) if p.IsA(UsdGeom.Mesh) and not p.GetPath().HasPrefix(root)]
    by_name, found = {}, []
    for m in meshes:
        mat = UsdShade.MaterialBindingAPI(m).ComputeBoundMaterial(materialPurpose="physics")[0]
        if mat:
            found.append(mat)
            by_name.setdefault(m.GetName(), mat)
            by_name.setdefault(re.sub(r"_\d+$", "", m.GetName()), mat)
    fallback = Counter(str(m.GetPath()) for m in found).most_common(1)
    fallback = next((m for m in found if str(m.GetPath()) == fallback[0][0]), None) if fallback else None

    target = stage.GetEditTarget()
    layer = target.GetLayer()
    schemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI", "PhysxCollisionAPI"]
    T = Sdf.ValueTypeNames
    counts, with_mat = Counter(), 0
    with Sdf.ChangeBlock():
        scope = Sdf.CreatePrimInLayer(layer, target.MapToSpecPath(root))
        scope.specifier = Sdf.SpecifierDef
        scope.typeName = "Scope"
        for src, v, f in shapes:
            base = Tf.MakeValidIdentifier(part_names[src]) if 0 <= src < len(part_names) else "hull"
            material = by_name.get(base) or fallback
            spec = Sdf.PrimSpec(scope, f"{base}_{counts[base]:04d}", Sdf.SpecifierDef, "Mesh")
            counts[base] += 1
            spec.SetInfo("apiSchemas", Sdf.TokenListOp.Create(
                prependedItems=schemas + (["MaterialBindingAPI"] if material else [])))
            Sdf.AttributeSpec(spec, "points", T.Point3fArray).default = Vt.Vec3fArray.FromNumpy(
                np.ascontiguousarray(v, dtype=np.float32))
            Sdf.AttributeSpec(spec, "faceVertexCounts", T.IntArray).default = Vt.IntArray([3] * len(f))
            Sdf.AttributeSpec(spec, "faceVertexIndices", T.IntArray).default = Vt.IntArray.FromNumpy(
                np.ascontiguousarray(f, dtype=np.int32).ravel())
            Sdf.AttributeSpec(spec, "purpose", T.Token, Sdf.VariabilityUniform).default = "guide"
            Sdf.AttributeSpec(spec, "visibility", T.Token).default = "invisible"
            Sdf.AttributeSpec(spec, "physics:approximation", T.Token, Sdf.VariabilityUniform).default = "convexHull"
            Sdf.AttributeSpec(spec, "physxCollision:contactOffset", T.Float, declaresCustom=True).default = CONTACT_OFFSET
            Sdf.AttributeSpec(spec, "physxCollision:restOffset", T.Float, declaresCustom=True).default = 0.0
            if material:
                r = Sdf.RelationshipSpec(spec, "material:binding:physics", custom=False)
                r.targetPathList.Prepend(material.GetPath())
                r.SetInfo("bindMaterialAs", "weakerThanDescendants")
                with_mat += 1
    switch_off(meshes)
    body_prim.SetCustomDataByKey("physicl:collision", f"{role}: {len(shapes)} convex shapes (colliders.py, <= {HULL_LIMIT} vertices)")
    return {"parts": len(shapes), "shapes_with_material": with_mat}


def switch_off(meshes) -> None:
    """Switch off the object's own mesh colliders. Their approximation becomes "convexHull" too: PhysX reads it even
    when the collider is off, and reports an error for a triangle mesh ("none") on a moving body."""
    from pxr import UsdPhysics

    for m in meshes:
        if m.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(m).CreateCollisionEnabledAttr(False)
            UsdPhysics.MeshCollisionAPI.Apply(m).CreateApproximationAttr("convexHull")


def physx_contact(prim) -> None:
    """Explicit PhysX contact settings on a collider (PhysxCollisionAPI): offset CONTACT_OFFSET, rest offset 0."""
    from pxr import Sdf

    prim.AddAppliedSchema("PhysxCollisionAPI")
    prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(CONTACT_OFFSET)
    prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.0)


def physx_body(prim) -> None:
    """Explicit PhysX solver settings on a rigid body (PhysxRigidBodyAPI): SOLVER_ITERATIONS position iterations, and
    overlaps pushed apart at most at MAX_DEPENETRATION_VELOCITY. Written into the stage, so they also hold when the
    saved scene is opened in Isaac Sim later."""
    from pxr import Sdf

    prim.AddAppliedSchema("PhysxRigidBodyAPI")
    prim.CreateAttribute("physxRigidBody:solverPositionIterationCount", Sdf.ValueTypeNames.UInt).Set(SOLVER_ITERATIONS)
    prim.CreateAttribute("physxRigidBody:maxDepenetrationVelocity", Sdf.ValueTypeNames.Float).Set(
        MAX_DEPENETRATION_VELOCITY)


def physx_scene(stage, timestep: float) -> None:
    """PhysX steps the scene at the time step MuJoCo rested it with (physxScene:timeStepsPerSecond)."""
    from pxr import Sdf, UsdPhysics

    for p in stage.Traverse():
        if p.IsA(UsdPhysics.Scene):
            p.AddAppliedSchema("PhysxSceneAPI")
            p.CreateAttribute("physxScene:timeStepsPerSecond", Sdf.ValueTypeNames.UInt).Set(int(round(1 / timestep)))
            return


def physx_friction(stage, root: str) -> int:
    """PhysX combines the friction of two touching shapes as MuJoCo does: the higher of the two
    (physxMaterial:frictionCombineMode "max" on every physics material under `root`; PhysX's own default is their
    average, so a carton on a steel shelf would slide in Isaac where it held in MuJoCo). When the two materials of a
    contact disagree on the mode, PhysX takes "max" over the others, so a shape without a material follows too. A
    mode the material's file already gives is kept. Written into the stage, so it also holds when the saved scene
    is opened in Isaac Sim later. Returns the number of materials set."""
    from pxr import Sdf, Usd, UsdPhysics

    top = stage.GetPrimAtPath(root)
    done = 0
    for p in Usd.PrimRange(top, Usd.PrimIsActive & Usd.PrimIsDefined & Usd.PrimIsLoaded):      # prototypes included
        if not p.HasAPI(UsdPhysics.MaterialAPI):
            continue
        mode = p.GetAttribute(FRICTION_COMBINE)
        if mode and mode.HasAuthoredValue():
            continue
        p.AddAppliedSchema("PhysxMaterialAPI")
        p.CreateAttribute(FRICTION_COMBINE, Sdf.ValueTypeNames.Token).Set("max")
        done += 1
    return done


def walk(prim):
    """Every prim under `prim` (itself included), inside instances too (their shared prototype's prims, read as
    instance proxies). Prototypes (class prims) are skipped, unless `prim` is one: then its own prims are walked."""
    from pxr import Usd

    pred = Usd.PrimIsActive & Usd.PrimIsDefined & Usd.PrimIsLoaded
    if not prim.IsAbstract():
        pred = pred & ~Usd.PrimIsAbstract
    return Usd.PrimRange(prim, Usd.TraverseInstanceProxies(pred))


def _descendants(prim):
    return [p for p in walk(prim) if p != prim]


# -- step 2: the MuJoCo model, read from the stage ------------------------------------------------------------------
def mujoco_from_stage(stage, root: str = "/World/Setup", timestep: float = 0.002, iterations: int = 40,
                      margin: float = 0.0005, solref: str = "0.004 1") -> tuple[str, list[str], dict]:
    """MJCF for the physics described in the stage under `root`: dynamic rigid bodies (RigidBodyAPI, enabled, not
    kinematic) as free bodies, every enabled collider elsewhere as static geometry, colliders as MuJoCo geoms (Cube
    -> box, Sphere -> sphere, Mesh "convexHull" -> mesh), mass and centre of mass from MassAPI (inertia from the
    colliders, scaled to the mass, as PhysX does), friction from the bound physics material (the lower of static
    and dynamic), gravity from the physics scene. Contacts use sliding friction only (condim 3): PhysX has no rolling
    or torsional friction. Returns (xml, body prim paths in body order b0, b1, ..., report)."""
    import numpy as np
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

    import mujoco

    report: dict[str, Any] = {"not_reproducible": [], "hulls_over_limit": 0, "notes": []}
    mpu = UsdGeom.GetStageMetersPerUnit(stage)
    if abs(mpu - 1.0) > 1e-9:
        report["notes"].append(f"stage metersPerUnit {mpu}: scaled to metres")
    cache = UsdGeom.XformCache()
    top = stage.GetPrimAtPath(root)
    prims = list(walk(top))

    def enabled(p, attr):
        a = attr.Get()
        return True if a is None else bool(a)

    bodies = [p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)
              and enabled(p, UsdPhysics.RigidBodyAPI(p).GetRigidBodyEnabledAttr())
              and not bool(UsdPhysics.RigidBodyAPI(p).GetKinematicEnabledAttr().Get() or False)]
    body_paths = [b.GetPath() for b in bodies]
    for b in bodies:
        if any(b.GetPath().HasPrefix(o) and b.GetPath() != o for o in body_paths):
            report["notes"].append(f"nested rigid body {b.GetPath()}: treated as part of its parent")
    bodies = [b for b in bodies if not any(b.GetPath().HasPrefix(o) and b.GetPath() != o for o in body_paths)]
    body_paths = [b.GetPath() for b in bodies]

    def owner(p):
        for b in body_paths:
            if p.GetPath().HasPrefix(b):
                return b
        return None

    combine: dict[str, set] = {}

    def friction(p):
        mat = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial(materialPurpose="physics")[0]
        if mat and mat.GetPrim().HasAPI(UsdPhysics.MaterialAPI):
            m = UsdPhysics.MaterialAPI(mat.GetPrim())
            vals = [v for v in (m.GetStaticFrictionAttr().Get(), m.GetDynamicFrictionAttr().Get()) if v is not None]
            dens = m.GetDensityAttr().Get()
            mode = mat.GetPrim().GetAttribute(FRICTION_COMBINE)
            combine.setdefault((mode.Get() if mode else None) or "average", set()).add(round(min(vals) if vals else DEFAULT_FRICTION, 4))
            return (min(vals) if vals else DEFAULT_FRICTION), (dens if dens and dens > 0 else None)
        combine.setdefault("average", set()).add(DEFAULT_FRICTION)                     # no material: PhysX's default one
        return DEFAULT_FRICTION, None

    # Rounding noise (|v| < 1e-12, e.g. 3e-52) is written as 0: MuJoCo 3.x reads vertices as 32-bit floats and
    # refuses anything below their range (~1e-38) with "number is too large".
    fmt = lambda a: " ".join("0" if abs(float(v)) < 1e-12 else f"{float(v):.6g}" for v in np.asarray(a).ravel())
    assets: list[str] = []
    shared: dict[str, str] = {}                          # vertices -> mesh asset name
    static_geoms: list[str] = []
    body_geoms: dict[Any, list[tuple[str, float | None]]] = {b: [] for b in body_paths}

    for p in prims:
        if not p.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if not enabled(p, UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr()):
            continue
        frame = owner(p)
        M = _relative(p, stage.GetPrimAtPath(frame) if frame else top, cache)
        M[:3, :] *= mpu
        mu, mat_density = friction(p)
        if p.IsA(UsdGeom.Cube):
            size = (UsdGeom.Cube(p).GetSizeAttr().Get() or 2.0)
            scale = np.linalg.norm(M[:3, :3], axis=0)
            R = M[:3, :3] / scale
            half = size / 2 * scale
            geom = (f'<geom type="box" pos="{fmt(M[:3, 3])}" quat="{fmt(_wxyz(R))}" size="{fmt(half)}" '
                    f'friction="{mu:.6g}"')
        elif p.IsA(UsdGeom.Sphere):
            r = (UsdGeom.Sphere(p).GetRadiusAttr().Get() or 1.0) * float(np.cbrt(abs(np.linalg.det(M[:3, :3]))))
            geom = f'<geom type="sphere" pos="{fmt(M[:3, 3])}" size="{r:.6g}" friction="{mu:.6g}"'
        elif p.IsA(UsdGeom.Mesh):
            approx = (UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get()
                      if p.HasAPI(UsdPhysics.MeshCollisionAPI) else "none")
            pts, _ = mesh_triangles(UsdGeom.Mesh(p))
            pts = pts @ M[:3, :3].T + M[:3, 3]
            if approx != "convexHull":
                report["not_reproducible"].append(f"{p.GetPath()}: approximation {approx!r} (used its convex hull)")
            hv = hull(pts, 10**9)
            if hv is None:
                report["not_reproducible"].append(f"{p.GetPath()}: degenerate mesh, skipped")
                continue
            if len(hv[0]) > HULL_LIMIT:
                report["hulls_over_limit"] += 1          # PhysX simplifies these itself: not the same shape
            verts = fmt(hv[0])
            mesh = shared.get(verts)                     # identical hulls (copies of one object): one mesh asset
            if mesh is None:
                mesh = shared[verts] = f"m{len(shared)}"
                assets.append(f'<mesh name="{mesh}" vertex="{verts}"/>')
            geom = f'<geom type="mesh" mesh="{mesh}" friction="{mu:.6g}"'
        else:
            report["not_reproducible"].append(f"{p.GetPath()}: collider type {p.GetTypeName()} not handled")
            continue
        if frame:
            body_geoms[frame].append((geom, mat_density))
        else:
            static_geoms.append(geom + "/>")

    def body_xml(densities: dict, inertials: dict) -> list[str]:
        out = []
        for k, b in enumerate(body_paths):
            Mb = np.array(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(b)) *
                          cache.GetLocalToWorldTransform(top).GetInverse(), float).T
            Mb[:3, 3] *= mpu
            R = Mb[:3, :3] / np.linalg.norm(Mb[:3, :3], axis=0)
            g = "".join(f'{geom} density="{densities[b][i]:.6g}"/>' for i, (geom, _) in enumerate(body_geoms[b]))
            inertial = inertials.get(b, "")
            out.append(f'<body name="b{k}" pos="{fmt(Mb[:3, 3])}" quat="{fmt(_wxyz(R))}"><freejoint/>{inertial}{g}</body>')
        return out

    def xml_of(densities, inertials):
        grav = _gravity(stage)
        return (f'<mujoco><size memory="512M"/><option timestep="{timestep}" integrator="implicitfast" '
                f'iterations="{iterations}" gravity="{fmt(grav)}"/>'
                f'<default><geom condim="3" solref="{solref}" margin="{margin}"/></default>'
                f'<asset>{"".join(assets)}</asset><worldbody>{"".join(static_geoms)}'
                f'{"".join(body_xml(densities, inertials))}</worldbody></mujoco>')

    # Mass: density per collider (its physics material's, else the body's, else PhysX's default); where a mass is
    # authored, the colliders' inertia is scaled to it and the authored centre of mass is used.
    densities, wanted = {}, {}
    for b in body_paths:
        prim = stage.GetPrimAtPath(b)
        mass_api = UsdPhysics.MassAPI(prim) if prim.HasAPI(UsdPhysics.MassAPI) else None
        body_density = mass_api.GetDensityAttr().Get() if mass_api else None
        body_density = body_density if body_density and body_density > 0 else None
        densities[b] = [d or body_density or DEFAULT_DENSITY for _, d in body_geoms[b]]
        if mass_api and (mass_api.GetMassAttr().Get() or 0) > 0:
            wanted[b] = (float(mass_api.GetMassAttr().Get()), mass_api.GetCenterOfMassAttr().Get())
        if not body_geoms[b]:
            report["not_reproducible"].append(f"{b}: rigid body without colliders")
    inertials = {}
    if wanted:
        m0 = mujoco.MjModel.from_xml_string(xml_of(densities, {}))
        for k, b in enumerate(body_paths):
            if b not in wanted:
                continue
            mass, com = wanted[b]
            i = m0.body(f"b{k}").id
            s = mass / max(float(m0.body_mass[i]), 1e-12)
            pos = m0.body_ipos[i] if com is None or (abs(com[0]) > 1e30) else np.asarray(com, float) * mpu
            inertials[b] = (f'<inertial pos="{fmt(pos)}" quat="{fmt(m0.body_iquat[i])}" mass="{mass:.6g}" '
                            f'diaginertia="{fmt(m0.body_inertia[i] * s)}"/>')
    xml = xml_of(densities, inertials)
    # MuJoCo takes the higher friction of the two shapes in contact. PhysX does so when either material says "max"
    # (to_stage writes it); with materials that all say otherwise and differ in friction, the engines disagree.
    other = {m: v for m, v in combine.items() if m != "max"}
    values = set().union(*other.values()) if other else set()
    if len(values) > 1:
        report["notes"].append(f"friction: materials from {min(values):g} to {max(values):g} combined by "
                               f"{', '.join(sorted(other))} in PhysX, by the higher of the two here")
    report["bodies"] = len(body_paths)
    report["static_geoms"] = len(static_geoms)
    report["body_geoms"] = sum(len(v) for v in body_geoms.values())
    return xml, [str(b) for b in body_paths], report


def _gravity(stage):
    import numpy as np
    from pxr import UsdPhysics

    for p in stage.Traverse():
        if p.IsA(UsdPhysics.Scene):
            sc = UsdPhysics.Scene(p)
            d = np.asarray(sc.GetGravityDirectionAttr().Get() or (0, 0, 0), float)
            m = sc.GetGravityMagnitudeAttr().Get()
            if not np.any(d):
                d = np.array([0, 0, -1.0])
            if m is None or not math.isfinite(m) or m < 0:
                m = 9.81
            return d / np.linalg.norm(d) * m
    return np.array([0, 0, -9.81])


def _wxyz(R):
    from . import pack

    x, y, z, w = pack.quaternion(R)
    return (w, x, y, z)
