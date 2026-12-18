"""colliders.compute(): CoACD shapes that every engine accepts, that keep concave parts open, in bounded time and memory."""
import os
import subprocess
import sys

import numpy as np
import pytest

import trimesh
from scipy.spatial import ConvexHull

from generator_jukebox import colliders


def _parts(m, name="p"):
    return [(name, np.asarray(m.vertices, float), np.asarray(m.faces, np.int64))]


def _mesh(m):
    return np.asarray(m.vertices, float), np.asarray(m.faces, np.int64)


def _peak_mb(code: str) -> float:
    """The peak memory (MB) of a fresh Python running `code`, its children (the CoACD worker) included. Measured in
    its own process: a test's own high-water mark only says what some earlier test reached."""
    script = ("import resource, sys\n" + code + "\n"
              "peak = sum(resource.getrusage(w).ru_maxrss for w in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))\n"
              "print('PEAK', peak / (1 << 20 if sys.platform == 'darwin' else 1 << 10))")   # bytes on macOS, KiB on Linux
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env)
    assert out.returncode == 0, out.stderr[-2000:]
    return float(out.stdout.rsplit("PEAK", 1)[1])


def _covered(shapes, pts):
    """For each point, whether it is inside at least one shape (convex: inside every face plane)."""
    inside = np.zeros(len(pts), bool)
    for _, v, _ in shapes:
        eq = ConvexHull(v).equations
        inside |= np.all(pts @ eq[:, :3].T + eq[:, 3] <= 1e-6, axis=1)
    return inside


def _cup():
    outer = trimesh.creation.cylinder(0.04, 0.08, sections=48)
    inner = trimesh.creation.cylinder(0.035, 0.08, sections=48).apply_translation([0, 0, 0.008])
    return outer.difference(inner)


def _check_engines_accept(shapes):
    for src, v, f in shapes:
        assert isinstance(src, int)
        assert 4 <= len(v) <= 64                        # PhysX's hull limit
        assert ConvexHull(v).volume > 0                 # plain qhull (MuJoCo) accepts it
        assert len(f) and int(np.max(f)) < len(v)


def test_convex_item_is_one_hull_in_bounded_memory():
    sphere = trimesh.creation.icosphere(subdivisions=4, radius=0.04)    # 5k faces
    shapes = colliders.compute(_parts(sphere), "item")
    assert len(shapes) == 1
    _check_engines_accept(shapes)
    peak = _peak_mb("import numpy as np, trimesh\nfrom generator_jukebox import colliders\n"
                    "m = trimesh.creation.icosphere(subdivisions=4, radius=0.04)\n"
                    "assert len(colliders.compute([('p', np.asarray(m.vertices, float), np.asarray(m.faces, np.int64))], 'item')) == 1")
    assert peak < 1000, f"{peak:.0f} MB"


def test_cup_keeps_its_inside_open():
    shapes = colliders.compute(_parts(_cup()), "item")
    assert 1 < len(shapes) <= colliders.ROLES["item"][2]
    _check_engines_accept(shapes)
    rng = np.random.default_rng(0)                      # points well inside the cavity: r < 3 cm, 2-7 cm high
    a, r = rng.uniform(0, 2 * np.pi, 300), 0.03 * np.sqrt(rng.uniform(0, 1, 300))
    cavity = np.c_[r * np.cos(a), r * np.sin(a), rng.uniform(-0.02, 0.03, 300)]
    assert _covered(shapes, cavity).mean() < 0.1


def test_ring_keeps_its_hole():
    ring = trimesh.creation.torus(0.05, 0.01)
    shapes = colliders.compute(_parts(ring), "hung")
    assert len(shapes) > 1
    _check_engines_accept(shapes)
    rng = np.random.default_rng(0)
    a, r = rng.uniform(0, 2 * np.pi, 200), 0.03 * np.sqrt(rng.uniform(0, 1, 200))
    hole = np.c_[r * np.cos(a), r * np.sin(a), np.zeros(200)]
    assert not _covered(shapes, hole).any()


def test_same_shapes_every_run():
    a = colliders.compute(_parts(_cup()), "item")
    b = colliders.compute(_parts(_cup()), "item")
    assert len(a) == len(b)
    for (sa, va, fa), (sb, vb, fb) in zip(a, b):
        assert sa == sb and np.array_equal(va, vb) and np.array_equal(fa, fb)


def test_parts_keep_their_index():
    box = trimesh.creation.box((0.1, 0.1, 0.02))
    post = trimesh.creation.box((0.02, 0.02, 0.1)).apply_translation([0, 0, 0.06])
    parts = _parts(box, "base") + _parts(post, "post")
    fixed = colliders.compute(parts, "fixed")
    assert {s for s, _, _ in fixed} == {0, 1}
    item = colliders.compute(parts, "item")
    assert all(s in (-1, 0, 1) for s, _, _ in item)


def test_cache_round_trip(tmp_path):
    parts = _parts(_cup())
    first = colliders.cached(parts, "item", None, tmp_path, "abc")
    files = list((tmp_path / "collision").glob(f"abc-item-32-c{colliders.COLLIDER_VERSION}.npz"))
    assert len(files) == 1
    again = colliders.cached(None, "item", None, tmp_path, "abc")        # read back, not computed
    assert len(again) == len(first)
    for (sa, va, fa), (sb, vb, fb) in zip(first, again):
        assert sa == sb and np.allclose(va, vb) and np.array_equal(fa, fb)


def test_unknown_role():
    with pytest.raises(ValueError):
        colliders.compute(_parts(trimesh.creation.box()), "floating")



def test_coacd_crash_is_contained(caplog):
    """A label letter "u" (decor/wall/magnetic-letter, standing, 4 cm) makes CoACD's native code abort. It runs in a
    child process: this mesh falls back to its hull (with a warning), the script goes on, and the next mesh gets a
    new CoACD process."""
    from pathlib import Path

    d = np.load(Path(__file__).parent / "data" / "letter_u_label.npz")
    with caplog.at_level("WARNING"):
        pieces = colliders._coacd(d["v"], d["f"].astype(np.int64), 0.005, None)
    assert pieces == [] and "crashed" in caplog.text                  # [] : the caller uses the mesh's hull
    assert len(colliders.compute(_parts(_cup()), "item")) > 1        # CoACD again, in a new process


def test_holders_use_the_grid():
    """Holders get the grid (one hull per 8 mm cube of each part), not CoACD: a tote's walls and floor follow its
    surface, its inside stays open, and the result fits the budget."""
    shapes = colliders.compute(_parts(_cup()), "fixed")
    assert 1 < len(shapes) <= colliders.ROLES["fixed"][2]
    _check_engines_accept(shapes)
    rng = np.random.default_rng(0)                      # points well inside the cavity: r < 3 cm, 2-7 cm high
    a, r = rng.uniform(0, 2 * np.pi, 300), 0.03 * np.sqrt(rng.uniform(0, 1, 300))
    cavity = np.c_[r * np.cos(a), r * np.sin(a), rng.uniform(-0.02, 0.03, 300)]
    assert not _covered(shapes, cavity).any()


def test_closed_box_pre_check_is_light():
    """The solid pre-check on a large closed box (12 triangles, 40 cm) stays small: trimesh's voxelizer took 2.5 GB
    on a 204-triangle carton."""
    assert colliders._solid_enough(*_mesh(trimesh.creation.box((0.4, 0.28, 0.3))))
    peak = _peak_mb("import numpy as np, trimesh\nfrom generator_jukebox import colliders\n"
                    "m = trimesh.creation.box((0.4, 0.28, 0.3))\n"
                    "assert colliders._solid_enough(np.asarray(m.vertices, float), np.asarray(m.faces, np.int64))")
    assert peak < 600, f"{peak:.0f} MB"                                  # the interpreter with numpy, scipy, trimesh: ~150



def test_old_coacd_is_said_once_and_falls_back_to_hulls(monkeypatch, caplog):
    """A CoACD older than 1.0.14 (no real_metric; Isaac Sim 6.2 pins 1.0.7): one clear warning, then hulls."""
    import importlib.metadata as md

    monkeypatch.setattr(md, "version", lambda name: "1.0.7")
    monkeypatch.setattr(colliders, "_too_old", [])
    v, f = _mesh(_cup())
    with caplog.at_level("WARNING", logger="generator_jukebox.colliders"):
        assert colliders._coacd(v, f, 0.005, None) == []
        assert colliders._coacd(v, f, 0.005, None) == []
    said = [r.message for r in caplog.records if "older than 1.0.14" in r.message]
    assert len(said) == 1 and "1.0.7" in said[0]


def test_hull_standing_in_for_coacd_is_not_kept_in_the_cache(monkeypatch, tmp_path):
    """With a CoACD too old to run, an object gets its hull for this run only: nothing is written to the cache
    folder, so the real shapes are computed, and cached, once CoACD can run."""
    parts = _parts(_cup())
    monkeypatch.setattr(colliders, "_too_old", [("1.0.7", True)])
    monkeypatch.setattr(colliders, "_memo", {})
    hulls = colliders.cached(parts, "item", None, tmp_path, "cup")
    assert len(hulls) == 1 and not list((tmp_path / "collision").glob("*.npz"))
    assert colliders.cached(parts, "item", None, tmp_path, "cup") is hulls      # once per run, not once per copy
    monkeypatch.setattr(colliders, "_too_old", [("1.0.14", False)])
    monkeypatch.setattr(colliders, "_memo", {})
    real = colliders.cached(parts, "item", None, tmp_path, "cup")
    assert len(real) > 1 and len(list((tmp_path / "collision").glob("*.npz"))) == 1


def test_cache_file_is_read_once_not_once_per_shape(monkeypatch, tmp_path):
    """Reading shapes back from the cache folder reads each array of the file once, however many shapes it holds
    (an .npz reads a whole array from disk each time it is indexed by name)."""
    parts = _parts(trimesh.creation.box(extents=(0.3, 0.2, 0.1)))
    tet = (np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float) * 0.01, np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]))
    monkeypatch.setattr(colliders, "compute", lambda *a: [(0, tet[0] + k, tet[1]) for k in range(500)])
    written = colliders.cached(parts, "fixed", None, tmp_path, "many")
    reads = []
    getitem = np.lib.npyio.NpzFile.__getitem__
    monkeypatch.setattr(np.lib.npyio.NpzFile, "__getitem__", lambda self, k: reads.append(k) or getitem(self, k))
    back = colliders.cached(parts, "fixed", None, tmp_path, "many")
    assert len(back) == len(written) == 500 and len(reads) == 5, reads
    assert all(np.allclose(a[1], b[1]) and np.array_equal(a[2], b[2]) for a, b in zip(written, back))


def test_a_hung_coacd_is_ended_and_the_next_mesh_gets_its_own_answer(monkeypatch):
    """CoACD taking longer than the limit: its process is ended and the mesh gets its hull; the next mesh starts a
    new process and gets its own pieces, never the late answer of the one before."""
    cup, box = _mesh(_cup()), _mesh(trimesh.creation.box(extents=(0.1, 0.1, 0.1)))
    monkeypatch.setenv("PARAMETRIC_JUKEBOX_COACD_TIMEOUT", "0.001")
    assert colliders._coacd(*cup, 0.005, None) == []
    monkeypatch.setenv("PARAMETRIC_JUKEBOX_COACD_TIMEOUT", "600")
    pieces = colliders._coacd(*box, 0.005, None)
    assert len(pieces) == 1 and np.ptp(pieces[0][0], axis=0) == pytest.approx([0.1, 0.1, 0.1], abs=0.01)


def _rounded_box(size=(0.19, 0.27, 0.06), radius=0.004, n=9):
    """A carton with rounded edges: thousands of hull points along its edges, eight corners that matter."""
    half = np.array(size) / 2 - radius
    u = np.linspace(0, np.pi / 2, n)
    octant = np.array([[np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), np.cos(a)] for a in u for b in u]) * radius
    return np.concatenate([(half + octant) * s for s in
                           [(sx, sy, sz) for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)]])


def test_a_hull_cut_to_64_points_keeps_the_corners():
    """Beyond 64 points, a hull whose evenly spread points would leave part of the object more than 8 mm outside
    keeps the points that matter instead (each the farthest outside what is kept so far). Everything else, a carton
    or a round object, keeps its evenly spread points. The result is inside the object's own hull."""
    from generator_jukebox.usd_physics import CORNER_LOSS, _flat_outlines, _spread, hull

    def outside(points, kept):
        h = ConvexHull(kept)
        return float((points @ h.equations[:, :3].T + h.equations[:, 3]).max())

    # A large rounded crate with a finely meshed round part at one end: most of the hull's points are there.
    spout = [[0.6, 0.27 * np.cos(a), 0.075 * np.sin(a)] for a in np.linspace(0, 2 * np.pi, 800)]
    p = np.concatenate([_rounded_box((0.9, 0.6, 0.18), 0.075, 12), spout])
    full = ConvexHull(p)
    even = outside(p, _spread(p[full.vertices], 64))
    assert len(full.vertices) > 300 and even > CORNER_LOSS                           # 10 mm
    v, tris = hull(p, 64)
    assert len(v) == 64 and tris.max() < 64
    assert 0 <= outside(p, v) < 0.7 * even                                           # under 6 mm
    assert outside(v, p[full.vertices]) < 1e-9                                       # never beyond the object
    again, _ = hull(p, 64)
    assert np.array_equal(v, again)                                                  # the same every run

    spout = [[0.2, 0.1 * np.cos(a), 0.03 * np.sin(a)] for a in np.linspace(0, 2 * np.pi, 600)]
    carton = np.unique(np.concatenate([_rounded_box(), spout]), axis=0)              # 4 mm lost: left as it was
    ball = np.unique(trimesh.creation.icosphere(subdivisions=2, radius=0.02).vertices, axis=0)   # under 1 mm lost
    for q in (carton, ball):                                     # evenly spread (after any flat face's outline)
        h = ConvexHull(q)
        spread = _spread(q[h.vertices], 64, _flat_outlines(q, h, 32))
        assert {tuple(x) for x in hull(q, 64)[0]} == {tuple(x) for x in spread}
    assert not _flat_outlines(ball, ConvexHull(ball), 32)                             # nothing flat on a ball


def test_a_hull_cut_to_64_points_keeps_a_flat_base_whole():
    """A jar: a round flat base (80 mm) with rounded bottom and top edges finely meshed, far more than 64 hull points.
    Spread evenly, the points can leave the base a narrow strip (a registry jar stood on 61 x 33 mm and tipped at 12
    degrees, 8 Dec 2026); the flat base's outline is kept first, 16 points round it."""
    from generator_jukebox.usd_physics import hull

    ring = lambda r, y, n: [[r * np.cos(a), y, r * np.sin(a)] for a in np.linspace(0, 2 * np.pi, n, endpoint=False)]
    pts = ring(0.034, 0.0, 96)                                                       # the flat base, 68 mm across
    for k in range(1, 9):                                                            # a rounded edge up to 80 mm
        t = k / 8 * np.pi / 2
        pts += ring(0.034 + 0.006 * np.sin(t), 0.006 * (1 - np.cos(t)), 96)
    pts += ring(0.040, 0.14, 96) + ring(0.030, 0.15, 96)                             # shoulder and lid
    v, _ = hull(np.array(pts), 64)
    base = v[v[:, 1] < 1e-6]
    assert len(v) == 64 and len(base) >= 12
    assert np.ptp(base[:, 0]) > 0.066 and np.ptp(base[:, 2]) > 0.066                # the whole base, both ways


def test_a_flat_or_tiny_point_set_still_gives_a_hull_or_none():
    from generator_jukebox.usd_physics import hull

    ring = np.array([[np.cos(a), np.sin(a), 0.0] for a in np.linspace(0, 2 * np.pi, 200, endpoint=False)])
    assert hull(ring, 64) is None or len(hull(ring, 64)[0]) <= 64                    # all in one plane
    lens = np.concatenate([ring, [[0, 0, 1e-3], [0, 0, -1e-3]]])                     # nearly flat, 202 hull points
    v, _ = hull(lens, 64)
    assert len(v) <= 64 and ConvexHull(v).volume > 0


def test_inside_out_part_is_turned_back(caplog):
    """A closed part whose faces point inwards (a generator's mesh wound the wrong way) gets the same colliders as the
    part wound outwards, inside its own box, with a warning; an open sheet is left alone."""
    box = trimesh.creation.box((0.10, 0.06, 0.08))
    right = colliders.compute(_parts(box), "fixed")
    inverted = [("body", np.asarray(box.vertices, float), np.asarray(box.faces, np.int64)[:, ::-1])]
    with caplog.at_level("WARNING", logger="generator_jukebox.colliders"):
        shapes = colliders.compute(inverted, "fixed")
    assert "'body' is inside out" in caplog.text
    lo, hi = box.bounds
    for _, v, _ in shapes:
        assert (v.min(0) >= lo - 1e-6).all() and (v.max(0) <= hi + 1e-6).all()
    assert len(shapes) == len(right)
    caplog.clear()
    sheet = [("sheet", np.array([[0, 0, 0], [0.1, 0, 0], [0.1, 0, 0.1], [0, 0, 0.1]], float),
              np.array([[0, 2, 1], [0, 3, 2]], np.int64))]
    with caplog.at_level("WARNING", logger="generator_jukebox.colliders"):
        colliders.compute(sheet, "fixed")
    assert "inside out" not in caplog.text


def test_the_objects_own_colliders_are_off_and_of_a_type_physx_takes():
    """PhysX reads the approximation of a collider that is off, and reports an error for "none" on a moving body."""
    import numpy as np
    from pxr import Usd, UsdGeom, UsdPhysics

    from generator_jukebox.usd_physics import write_shapes

    stage = Usd.Stage.CreateInMemory()
    body = UsdGeom.Xform.Define(stage, "/bottle").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(body)
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    f = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    for name, approx in (("label", "none"), ("body", "convexDecomposition"), ("cap", None)):
        m = UsdGeom.Mesh.Define(stage, f"/bottle/{name}")
        m.CreatePointsAttr([tuple(x) for x in v])
        m.CreateFaceVertexCountsAttr([3] * 4)
        m.CreateFaceVertexIndicesAttr(f.ravel().tolist())
        UsdPhysics.CollisionAPI.Apply(m.GetPrim())
        if approx:
            UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr(approx)
    write_shapes(stage, body, [(0, v, f)], ["label"], "placed")
    seen = {p.GetName(): (UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get(),
                          UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get())
            for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)}
    assert seen == {"label": (False, "convexHull"), "body": (False, "convexHull"), "cap": (False, "convexHull"),
                    "label_0000": (True, "convexHull")}
