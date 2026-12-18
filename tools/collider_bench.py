"""Collider benchmark: the jukebox's colliders against convex-decomposition packages, on real registry objects.

    PHYSICL_API_KEY=... PHYSICL_API_URL=... python tools/collider_bench.py OUT_DIR [--engines ours,coacd-0.05,...]
                                                                               [--only orange,cup]

For each object (registry GLB, downloaded into OUT_DIR/assets) and each engine, in a fresh process each time:
time, peak memory, number of convex shapes, largest shape (vertices), and how well the shapes match the object:

- iou: voxel intersection over union between the object's solid (its surface voxelised, everything not reachable
  from outside is solid: holds for open meshes) and the union of the shapes;
- filled_air: the share of the object's concave air (air inside its convex hull: a cup's inside, a tote's inside, a
  wrench's hole, the space under a table) that the shapes cover. 0 = every hollow kept open, 1 = one convex hull;
- bulge_mm: how far the shapes' surface stands off the object's surface (95th percentile, max);
- same: the same shapes when the engine runs twice.

Engines: `ours` (generator_jukebox.colliders.compute, as the Scene uses it), `coacd-<threshold>` (CoACD, whole
object for items, per part otherwise), `vhacd` (V-HACD through vhacdx). Engines whose package is missing are skipped.
Writes OUT_DIR/results.json and prints a table; OUT_DIR/shapes/<object>-<engine>.npz keeps the shapes for renders.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

# (name, slug, request options, collider role). Chosen for what broke or matters: dense round meshes (orange, plate,
# bottles), thin parts (cherry stem, letter), containers whose inside must stay open (cup, basket, tote), holes for
# hooks (wrench), thin-barred fixtures (storage rack), big fixed things (workbench, table, pallet).
OBJECTS = [
    ("orange", "food/produce/orange", {"preset": "blood-orange", "seed": 7}, "item"),
    ("cherry", "food/produce/cherry", {"preset": "maraschino", "seed": 7}, "item"),
    ("banana", "food/produce/banana", {"preset": "red", "seed": 7}, "item"),
    ("plate", "decor/tableware/dining-plate", {"seed": 1}, "item"),
    ("bottle", "containers/packaging/bottle-studio", {"seed": 1}, "item"),
    ("glass-jar", "containers/packaging/glass-jar", {"seed": 1}, "item"),
    ("water-bottle", "containers/packaging/plastic-water-bottle", {"seed": 1}, "item"),
    ("letter", "decor/wall/magnetic-letter", {"seed": 1, "params": {"character": "k"}}, "item"),
    ("cup", "decor/tableware/mug", {"seed": 7, "params": {"showHandle": False, "vesselHeight": 0.075,
                                                         "vesselTopDiameter": 0.085, "vesselBottomDiameter": 0.072,
                                                         "vesselWallThickness": 0.004}}, "fixed"),
    ("basket", "furniture/storage/storage-basket", {"seed": 70, "params": {"overallDiameter": 0.22,
                                                                          "overallHeight": 0.20, "handleCount": 0}}, "fixed"),
    ("tote", "containers/packaging/tote", {"seed": 1}, "fixed"),
    ("wrench", "tools/hand/hammer-screwdrivers-wrenches", {"seed": 3}, "hung"),
    ("storage-rack", "industrial/equipment/storage-rack", {"seed": 1}, "fine"),
    ("workbench", "tools/hand/workbench", {"seed": 1}, "fixed"),
    ("table", "furniture/tables/tables", {"seed": 1}, "fixed"),
    ("pallet", "industrial/equipment/pallet", {"seed": 1}, "fixed"),
]
ENGINES = ["ours"]   # the package's shapes; "coacd-<threshold>" (relative, no vertex merge) and "vhacd" for comparison


# -- engines (run in a child process: each gets its own peak memory) ---------------------------------------------
def _engine(name: str, parts, role: str, budget):
    """[(vertices, triangles)] convex shapes for `parts` = [(name, points, triangles)]."""
    import numpy as np

    if name == "ours":
        from generator_jukebox.colliders import compute
        return [(v, f) for _, v, f in compute(parts, role, budget)]
    meshes = ([("all", np.concatenate([p for _, p, _ in parts]),
                np.concatenate([t + o for (_, _, t), o in zip(parts, np.cumsum([0] + [len(p) for _, p, _ in parts])[:-1])]))]
              if role == "item" else parts)
    out = []
    if name.startswith("coacd"):
        import coacd
        coacd.set_log_level("error")
        # coacd-<threshold>[@param=value...]: extra run_coacd parameters (speed tuning), e.g. @mcts_iterations=60
        head, *extra = name.split("@")
        kw = {k: (v if not v.replace(".", "").replace("-", "").isdigit() else (float(v) if "." in v else int(v)))
              for k, v in (e.split("=") for e in extra)}
        kw = {k: (v == "true" if v in ("true", "false") else v) for k, v in kw.items()}
        for _, p, t in meshes:
            hulls = coacd.run_coacd(coacd.Mesh(np.asarray(p, float), np.asarray(t, np.int64)),
                                    threshold=float(head.split("-")[1]), max_convex_hull=budget if role == "item" and budget else -1,
                                    max_ch_vertex=64, decimate=True, seed=0, **kw)
            out += [(np.asarray(v, float), np.asarray(f, np.int64)) for v, f in hulls]
        return out
    if name == "vhacd":
        import vhacdx
        for _, p, t in meshes:
            hulls = vhacdx.compute_vhacd(np.asarray(p, float), np.asarray(t, np.uint32),
                                         maxConvexHulls=budget if role == "item" and budget else 64, maxNumVerticesPerCH=64)
            out += [(np.asarray(v, float), np.asarray(f, np.int64)) for v, f in hulls]
        return out
    raise ValueError(name)


def _child(args, q):
    import resource
    name, parts, role, budget = args
    try:
        t0 = time.time()
        shapes = _engine(name, parts, role, budget)
        dt = time.time() - t0
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak = peak / 2**20 if sys.platform == "darwin" else peak / 2**10       # bytes on macOS, KiB on Linux
        q.put(("ok", shapes, dt, peak))
    except Exception as e:  # noqa: BLE001 - reported in the table
        q.put(("error", f"{type(e).__name__}: {e}", 0.0, 0.0))


def run_engine(name, parts, role, budget, timeout=1800):
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_child, args=((name, parts, role, budget), q))
    p.start()
    try:
        r = q.get(timeout=timeout)
    except Exception:  # noqa: BLE001
        r = ("error", "timeout", float(timeout), 0.0)
    p.join(5)
    if p.is_alive():
        p.kill()
    return r


def available(name: str) -> bool:
    mod = {"ours": None, "vhacd": "vhacdx"}.get(name, "coacd" if name.startswith("coacd") else None)
    if mod is None:
        return True
    try:
        __import__(mod)
        return True
    except ImportError:
        return False


# -- metrics -----------------------------------------------------------------------------------------------------
def object_voxels(pts, tris, n_cells=96):
    """The object's solid voxels and its concave air (air inside its convex hull), on one grid."""
    import numpy as np
    from scipy import ndimage
    from scipy.spatial import ConvexHull

    from generator_jukebox.pack import surface_samples

    lo, hi = pts.min(0), pts.max(0)
    res = max(float((hi - lo).max()) / n_cells, 0.0005)
    shape = np.ceil((hi - lo) / res).astype(int) + 3
    s = surface_samples(pts, tris, res)
    idx = np.clip(np.floor((s - lo) / res).astype(int) + 1, 0, shape - 1)
    occ = np.zeros(shape, bool)
    occ[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    occ = ndimage.binary_dilation(occ)
    labels, _ = ndimage.label(~occ)
    solid = labels != labels[0, 0, 0]
    axes = [lo[k] + (np.arange(shape[k]) - 1 + 0.5) * res for k in range(3)]
    centres = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    in_hull = inside_shapes(centres, [ConvexHull(pts).points[ConvexHull(pts).vertices]], res * 0.5).reshape(shape)
    return dict(res=res, centres=centres, solid=solid.ravel(), air=(in_hull & ~solid).ravel(), surface=s)


def inside_shapes(points, shapes_vertices, tol=0.0):
    """Which points lie inside any of the convex shapes (each given by its vertices), in blocks."""
    import numpy as np
    from scipy.spatial import ConvexHull, QhullError

    inside = np.zeros(len(points), bool)
    for v in shapes_vertices:
        try:
            h = ConvexHull(np.asarray(v, float))
        except (QhullError, ValueError):
            continue
        lo, hi = h.points.min(0) - tol, h.points.max(0) + tol
        cand = np.flatnonzero(np.all((points >= lo) & (points <= hi), axis=1) & ~inside)
        normals, offsets = h.equations[:, :3].T, h.equations[:, 3]
        step = max(1, (1 << 22) // len(offsets))
        for s in range(0, len(cand), step):
            c = cand[s:s + step]
            d = points[c] @ normals
            d += offsets
            inside[c[np.all(d <= tol, axis=1)]] = True
    return inside


def fit(vox, shapes):
    import numpy as np
    from scipy.spatial import cKDTree

    covered = inside_shapes(vox["centres"], [v for v, _ in shapes], vox["res"] * 0.5)
    solid, air = vox["solid"], vox["air"]
    iou = float((covered & solid).sum() / max(1, (covered | solid).sum()))
    filled = float((covered & air).sum() / air.sum()) if air.sum() else 0.0
    # Shape surface points: each shape's vertices and triangle centres, distance to the object's surface samples.
    pts = np.concatenate([np.concatenate([v, v[f].mean(1)]) for v, f in shapes]) if shapes else np.zeros((0, 3))
    d = cKDTree(vox["surface"]).query(pts)[0] if len(pts) else np.zeros(1)
    return iou, filled, float(np.percentile(d, 95) * 1000), float(d.max() * 1000)


# -- main ----------------------------------------------------------------------------------------------------------
def main() -> None:
    import numpy as np

    from generator_jukebox.client import Client
    from generator_jukebox.colliders import ROLES
    from generator_jukebox.place import load_parts

    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--engines", default=",".join(ENGINES))
    ap.add_argument("--only", default="")
    ap.add_argument("--once", action="store_true", help="run each engine once (no repeat check): for tuning")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "shapes").mkdir(parents=True, exist_ok=True)
    engines = [e for e in a.engines.split(",") if e]   # a CoACD engine may carry @param=value tuning
    skipped = [e for e in engines if not available(e)]
    engines = [e for e in engines if e not in skipped]
    if skipped:
        print(f"skipped (package not installed): {', '.join(skipped)}")
    objects = [o for o in OBJECTS if not a.only or o[0] in a.only.split(",")]
    pc = Client()
    budgets = {"item": 32, "fixed": 512}
    results = json.loads((out / "results.json").read_text()) if (out / "results.json").exists() else {}
    for name, slug, opts, role in objects:
        try:
            inst = pc.instance(slug, format="glb", **opts)
            parts = [(n, np.asarray(p, float), np.asarray(t, np.int64)) for n, p, t in load_parts(inst.download(out / "assets")) if len(t)]
        except Exception as e:  # noqa: BLE001 - an object the registry refuses: reported, the others go on
            print(f"{name}: {type(e).__name__}: {e}")
            continue
        pts = np.concatenate([p for _, p, _ in parts])
        tris = np.concatenate([t + o for (_, _, t), o in zip(parts, np.cumsum([0] + [len(p) for _, p, _ in parts])[:-1])])
        vox = object_voxels(pts, tris)
        size = (pts.max(0) - pts.min(0)).round(3).tolist()
        print(f"\n{name} ({slug}, role {role}): {len(parts)} parts, {len(pts)} vertices, {len(tris)} triangles, size {size} m")
        for e in engines:
            key = f"{name}|{e}"
            budget = budgets.get(role)
            st, shapes, dt, peak = run_engine(e, parts, role, budget)
            if st != "ok":
                results[key] = {"error": shapes}
                print(f"  {e:12s} ERROR {shapes}")
                continue
            st2, shapes2, _, _ = run_engine(e, parts, role, budget) if not a.once else ("skip", None, 0, 0)
            same = None if a.once else st2 == "ok" and len(shapes2) == len(shapes) and all(
                v1.shape == v2.shape and np.allclose(v1, v2) for (v1, _), (v2, _) in zip(shapes, shapes2))
            iou, filled, b95, bmax = fit(vox, shapes)
            r = dict(slug=slug, role=role, vertices=len(pts), triangles=len(tris), seconds=round(dt, 2),
                     peak_mb=round(peak), shapes=len(shapes), max_vertices=max((len(v) for v, _ in shapes), default=0),
                     iou=round(iou, 3), filled_air=round(filled, 3), bulge95_mm=round(b95, 1), bulge_max_mm=round(bmax, 1),
                     same=same if same is None else bool(same))
            results[key] = r
            np.savez(out / "shapes" / f"{name}-{e}.npz", v=np.concatenate([v for v, _ in shapes]),
                     f=np.concatenate([f for _, f in shapes]), nv=[len(v) for v, _ in shapes], nf=[len(f) for _, f in shapes])
            print(f"  {e:44s} {dt:7.2f} s  peak {peak:6.0f} MB  shapes {len(shapes):4d}  max verts {r['max_vertices']:3d}  "
                  f"iou {iou:.3f}  filled air {filled:.3f}  bulge p95 {b95:5.1f} mm max {bmax:5.1f} mm  same {same}")
            (out / "results.json").write_text(json.dumps(results, indent=1))
    print(f"\nresults: {out / 'results.json'}")


if __name__ == "__main__":
    main()
