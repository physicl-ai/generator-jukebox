"""Colliders decided once per object, with a budget: what the placing helpers place against, what MuJoCo and
PhysX simulate, and what to_stage() writes into the USD scene. One set of shapes for all of them, so a placed item is
not inside its neighbour as the physics sees it.

Two methods, by role (measured on the 250 most relevant registry generators, 6 Dec 2026):
  objects (items, hung items) — CoACD (collision-aware approximate convex decomposition,
    https://github.com/SarahWeiii/CoACD, the decomposition MuJoCo's obj2mjcf uses): the whole object at once, convex
    pieces that follow its concave parts (a plate's dish, a bottle's neck, a cup's inside, a tool's hole stay open), a
    single hull when it is convex enough. An object moves and touches everything, so few pieces matter most: at most
    32, against up to 174 for the grid.
  holders (fixed things, wire racks) — the grid: each part's triangles grouped by the cube their centre falls in (8 mm;
    6 mm for a wire rack), one hull per group. Faster than CoACD on holders (median 3 s against 15 s, and 6 of about
    60 holders took CoACD over 15 minutes), closer to the holder's surface (oversize, 95th percentile: median 6.7 mm
    against 12.8 mm) and without gaps, at about twice the pieces (median 418 against 219); a holder does not move,
    the cheapest case for the physics engines.
Every shape has at most 64 vertices (PhysX's hull limit), and the result is the same on every run.

Roles (the object's place in the scene):
    "item"   a placed object: CoACD on the whole object, at most `budget` (32) pieces, 5 mm tolerance; a closed box
             (its inner voids filled, nearly its hull) is one hull without CoACD
    "hung"   an item hung on hooks: CoACD on each part, 3 mm, no budget, so holes, gaps and handles stay open
    "fixed"  a fixed holder (a tote, a shelf, a table, a pallet): the grid, 8 mm cubes, at most `budget` (512) pieces
    "fine"   a fixed thing whose thin features matter (a dishwasher's wire rack): the grid, 6 mm cubes, no budget
Over the budget, CoACD's tolerance is raised (x1.5, up to 3 cm) and the grid's cubes grow (x1.4, up to 40 cm), and the
shapes are computed again. CoACD runs in a process of its own: on the rare mesh it crashes on, that mesh gets its
convex hull instead.

Each shape remembers the object part it comes from (its index in Body.parts; for an item decomposed whole, the part
most of the piece's vertices are closest to), so part selections (by name, index or region) still pick the right
shapes, and to_stage() binds each shape to its part's physics material.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any, Sequence

log = logging.getLogger(__name__)

COLLIDER_VERSION = 16     # bump when the shapes computed for the same input change: cached shapes are recomputed
# CoACD tolerances are in metres (its real metric), not relative to the object's size, so a large item is not
# allowed a larger error than a small one.
ROLES = {                 # role: (method, CoACD tolerance or grid cube size in metres, default budget or None)
    "item": ("coacd", 0.005, 32),
    "hung": ("coacd", 0.003, None),
    "fixed": ("grid", 0.008, 512),
    "fine": ("grid", 0.006, None),
}
GRID_THICKNESS = 0.0005   # each grid piece thickened by this, so a flat patch has a volume
MAX_PIECE = 0.4           # over the budget, the grid's cubes grow (x1.4) up to this (metres)
SOLID_SHARE = 0.9         # an item whose solid (inner voids filled) is this share of its hull is one hull, no CoACD
MAX_THRESHOLD = 0.03      # over the budget, CoACD's tolerance is raised (x1.5) up to this (metres)
# CoACD's search settings, tuned on registry objects (orange, plate, bottle, cup, basket, workbench; 5 Dec 2026): the
# same pieces and fit as its defaults, 1.7x faster. Its preprocessing (a manifold remesh at resolution 50) is kept:
# coarser is faster but fills more of a plate's dish or a bottle's neck.
# Known limit: CoACD's time grows steeply with the mesh's triangle count (a smooth sphere, one hull: 5k triangles
# 0.3 s, 20k 4 s, 82k 60 s; the blood orange 45 s). Paid once per object file (cached); not capped yet.
# CoACD's own simplification of each piece (decimate) is off: it can leave a piece smaller than the object (a butter
# tub's shapes 7 mm short of its real height: the tub sinks 7 mm into the shelf). Off, pieces are never smaller and
# 1-2.5 mm bigger on each side (20 fridge products, 6 Dec 2026); hull() then keeps at most 64 of each piece's own points.
COACD = dict(mcts_iterations=60, resolution=1000, mcts_nodes=10, preprocess_resolution=50, decimate=False, seed=0)


# Seconds CoACD may take on one object, all its tries together (a tolerance raised when over the budget is another
# try), before its convex hull stands in, with a warning (env: PARAMETRIC_JUKEBOX_COACD_TIMEOUT). Most objects take
# seconds, large chairs 92-123 s; a crumpled garbage bag ran 12 min to the 32-piece budget (17 Dec 2026). 30 min
# before that date.
COACD_TIMEOUT = 180
COACD_MIN = (1, 0, 14)   # real_metric (a tolerance in metres) arrived in 1.0.14
_too_old: list = []      # [version] once checked
_fallbacks = [0]         # times CoACD could not run and a hull stood in (too old, crashed, failed)
_memo: dict = {}         # such results, for this process only: never written to the cache folder


def _coacd_too_old() -> bool:
    """Whether the installed CoACD predates real_metric (Isaac Sim 6.2 pins 1.0.7); said once, at WARNING."""
    if not _too_old:
        from importlib.metadata import PackageNotFoundError, version

        try:
            v = version("coacd")
        except PackageNotFoundError:
            v = "0"
        parts = tuple(int(x) for x in (v.split(".") + ["0", "0"])[:3] if x.isdigit())
        _too_old.append((v, parts < COACD_MIN))
        if parts < COACD_MIN:
            log.warning("colliders: CoACD %s is older than %s (needed for millimetre tolerances, real_metric): every "
                        "object gets its convex hull instead of CoACD's pieces. Isaac Sim 6.2 pins coacd 1.0.7; "
                        "pip install 'coacd>=%s' in the Python that runs the jukebox", v,
                        ".".join(map(str, COACD_MIN)), ".".join(map(str, COACD_MIN)))
    return _too_old[0][1]


def _coacd(pts, tris, threshold: float, max_hulls: int | None, limit: float | None = None):
    """CoACD's convex pieces of one mesh: [(vertices, triangles)]; [] if CoACD fails, takes longer than `limit`
    seconds (None: COACD_TIMEOUT) or the mesh is degenerate."""
    import numpy as np

    try:
        import coacd
    except ImportError as e:  # pragma: no cover - declared in the mujoco and isaac extras
        raise ImportError("colliders need CoACD: pip install coacd (or generator-jukebox[mujoco])") from e
    if len(tris) < 4:
        return []
    if _coacd_too_old():
        _fallbacks[0] += 1
        return []
    pts, tris = _merged(pts, tris)
    kw = dict(threshold=float(threshold), real_metric=True, max_convex_hull=int(max_hulls) if max_hulls else -1, **COACD)
    try:
        hulls = _WORKER.run(pts, tris, kw, limit)
    except _TimedOut as e:
        log.warning("colliders: CoACD %s on a mesh of %d triangles: its convex hull instead (a hollow or open shape "
                    "rests as a solid one; PARAMETRIC_JUKEBOX_COACD_TIMEOUT sets more seconds)", e, len(tris))
        _fallbacks[0] += 1
        return []
    except _WorkerDied as e:  # CoACD's native code aborted on this mesh: the worker is gone, a new one comes next
        log.warning("colliders: CoACD crashed on a mesh of %d triangles (%s): its convex hull instead", len(tris), e)
        _fallbacks[0] += 1
        return []
    except Exception as e:  # noqa: BLE001 - one bad part falls back to its hull, the scene goes on
        log.warning("colliders: CoACD failed on a mesh of %d triangles (%s): its convex hull instead", len(tris), e)
        _fallbacks[0] += 1
        return []
    return [(np.asarray(v, float), np.asarray(f, np.int64)) for v, f in hulls if len(v) >= 4]


class _WorkerDied(RuntimeError):
    pass


class _TimedOut(_WorkerDied):
    pass


def coacd_limit() -> float:
    """The seconds CoACD may take on one object: PARAMETRIC_JUKEBOX_COACD_TIMEOUT, else COACD_TIMEOUT."""
    return float(os.environ.get("PARAMETRIC_JUKEBOX_COACD_TIMEOUT", COACD_TIMEOUT))


class _Worker:
    """CoACD in a child process (`_coacd_worker`), started on first use and kept for the next meshes: CoACD's native
    code aborts on some meshes (the letter "u" of decor/wall/magnetic-letter, a dishwasher basket's welded wires,
    6 Dec 2026), which would end the whole script; in a child, only that mesh falls back to its hull.
    PARAMETRIC_JUKEBOX_COACD_INPROCESS=1 runs CoACD in this process instead (where no child Python can start)."""

    def __init__(self):
        import atexit
        import threading

        self.proc = None
        self.sent = 0                                                 # requests so far: each answer carries its number
        self.lock = threading.Lock()                                  # one mesh at a time through the pipes
        atexit.register(self._stop)

    def _start(self):
        import subprocess
        import sys

        r1, w1 = os.pipe()                                            # requests: parent writes, child reads
        r2, w2 = os.pipe()                                            # answers: child writes, parent reads
        self.proc = subprocess.Popen([sys.executable, "-m", "generator_jukebox._coacd_worker", str(r1), str(w2)],
                                     pass_fds=(r1, w2), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                     env={**os.environ, "PYTHONPATH": os.pathsep.join(
                                         [str(Path(__file__).resolve().parent.parent)] +
                                         ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else []))})
        os.close(r1)
        os.close(w2)
        self.wfd, self.rfd = w1, r2

    def _stop(self):
        if self.proc is not None:
            for fd in (self.wfd, self.rfd):
                try:
                    os.close(fd)
                except OSError:
                    pass
            if self.proc.poll() is None:
                self.proc.kill()
            self.proc.wait()
            self.proc = None

    def run(self, pts, tris, kw, limit=None):
        if os.environ.get("PARAMETRIC_JUKEBOX_COACD_INPROCESS") == "1":
            import coacd

            coacd.set_log_level("error")
            return coacd.run_coacd(coacd.Mesh(pts, tris), **kw)
        from . import _coacd_worker as w

        import select

        limit = coacd_limit() if limit is None else limit
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                self._stop()
                self._start()
            self.sent += 1
            try:
                w.send(self.wfd, (self.sent, pts, tris, kw))
                if not select.select([self.rfd], [], [], limit)[0]:
                    self._stop()                                      # hung: this worker is ended, a new one comes next
                    raise _TimedOut(f"took over {limit:.0f} s")
                status, rid, out = w.recv(self.rfd)
            except (EOFError, OSError, BrokenPipeError):
                code = self.proc.wait() if self.proc is not None else None
                self._stop()
                raise _WorkerDied(f"CoACD process ended, exit code {code}")
            except BaseException:
                # Interrupted while waiting (Ctrl-C): the worker may still answer this mesh later. It is ended, so
                # that answer can never be read as the next mesh's.
                self._stop()
                raise
            if rid != self.sent:
                self._stop()
                raise _WorkerDied(f"CoACD answered request {rid}, not {self.sent}")
        if status != "ok":
            raise RuntimeError(out)
        return out


_WORKER = _Worker()


def _solid_enough(pts, tris, share: float = SOLID_SHARE) -> bool:
    """Whether an item is convex enough for one hull once its closed inner voids are filled: a taped carton (walls,
    liners and tape as separate slabs) is a hollow shell to CoACD, which then cuts its walls into the whole budget of
    pieces, slowly (16-33 min a carton, 6 Dec 2026), while it is its own convex hull. Voxels (1-4 mm, from the
    item's thinnest side, at most 256 along any side) marked from surface samples (pack.surface_samples: no gaps),
    inner voids filled; open insides (a cup, a tote, an open box) stay empty, so they still go to CoACD. Not
    trimesh's voxelizer: it splits every triangle down to the voxel size first (2.5 GB for a 204-triangle carton,
    9.8 GB for a toaster)."""
    import numpy as np
    from scipy import ndimage
    from scipy.spatial import ConvexHull, QhullError

    from .pack import surface_samples

    pts, tris = np.asarray(pts, float), np.asarray(tris, np.int64)
    if not len(tris):
        return False
    lo, hi = pts.min(0), pts.max(0)
    ext = hi - lo
    if ext.min() <= 0:
        return False
    try:
        hull_volume = ConvexHull(pts).volume
    except (QhullError, ValueError):                                 # flat or degenerate
        return False
    pitch = float(np.clip(ext.min() / 10, 0.001, 0.004))
    pitch = max(pitch, float(ext.max()) / 256)
    shape = np.ceil(ext / pitch).astype(int) + 3                     # a free layer all round: the outside is connected
    idx = np.clip(np.floor((surface_samples(pts, tris, pitch) - lo) / pitch).astype(int) + 1, 0, shape - 1)
    occ = np.zeros(shape, bool)
    occ[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    filled = ndimage.binary_fill_holes(occ).sum() * pitch ** 3
    return hull_volume > 0 and filled >= share * hull_volume


def _merged(pts, tris):
    """The mesh with duplicate vertices merged. Exported meshes split vertices along texture and normal seams, so a
    closed part looks open; CoACD then rebuilds it on a 50-cell grid, which thickens walls by up to a cell (12 mm on
    a 60 cm fridge) and closes small holes, and is slow. Merged, a closed part is decomposed from its exact surface."""
    import numpy as np
    import trimesh

    m = trimesh.Trimesh(np.asarray(pts, float), np.asarray(tris, np.int64), process=True)
    return np.asarray(m.vertices, float), np.asarray(m.faces, np.int64)


def _solid(v, f, min_thickness: float = 0.0005):
    """The shape as a convex solid every engine accepts: (v, f) as given when its hull has a volume without joggling
    the points (MuJoCo takes the hull again with plain qhull, which refuses nearly flat point sets); otherwise its
    bounding box, at least `min_thickness` thick each way (a sliver of a 6 mm letter's rim)."""
    import numpy as np
    from scipy.spatial import ConvexHull, QhullError

    v = np.asarray(v, float)
    try:
        if ConvexHull(v).volume > 1e-10:                              # 0.1 mm3
            return v, f
    except QhullError:
        pass
    lo, hi = v.min(0), v.max(0)
    c, half = (lo + hi) / 2, np.maximum((hi - lo) / 2, min_thickness / 2)
    corners = c + half * np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    return corners, ConvexHull(corners).simplices


def _inside_out(pts, tris) -> float | None:
    """The volume (m3) of a closed part whose faces point inwards, else None. A closed surface wound outwards has a
    positive signed volume; a negative one means every face is reversed (renderers do not show it: they shade from
    the stored normals). Open surfaces (a sheet, a shell with a hole) say nothing and are left alone."""
    import numpy as np

    if len(tris) < 4:
        return None
    _, weld = np.unique(pts.round(6), axis=0, return_inverse=True)          # seams duplicate vertices: weld by place
    f = weld.ravel()[tris]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    if len(f) < 4:
        return None
    edges = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    _, count = np.unique(edges, axis=0, return_counts=True)
    if (count != 2).mean() > 0.02:                                          # not closed: the sign means nothing
        return None
    a, b, c = (pts[tris[:, k]] - pts.mean(0) for k in range(3))
    volume = float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)
    return -volume if volume < 0 else None


def compute(parts: Sequence[tuple[str, Any, Any]], role: str, budget: int | None = None) -> list[tuple[int, Any, Any]]:
    """The colliders of an object from its parts [(name, points, triangles)] in its own frame:
    [(part index or -1, vertices, triangles)], each shape convex with at most 64 vertices (-1: one hull of a whole
    object made of several parts)."""
    import numpy as np

    from .usd_physics import HULL_LIMIT, hull

    if role not in ROLES:
        raise ValueError(f"collider role must be one of {sorted(ROLES)}, not {role!r}")
    method, size, default_budget = ROLES[role]
    budget = default_budget if budget is None else budget
    names = [n for n, _, _ in parts]
    parts = [(i, np.asarray(p, float), np.asarray(t, np.int64)) for i, (_, p, t) in enumerate(parts) if len(t)]
    if not parts:
        return []
    # A closed part wound inside out: its faces are turned back, or everything that reads "behind the surface" from
    # them (the grid's thickness, CoACD) would work on the wrong side and the colliders would be too large.
    for k, (i, p, t) in enumerate(parts):
        if (vol := _inside_out(p, t)) is not None:
            log.warning("colliders: part %r is inside out (faces point inwards, %.1f cm3): turned back for its "
                        "colliders; the generator's mesh should be fixed", names[i], vol * 1e6)
            parts[k] = (i, p, t[:, ::-1].copy())

    def solid(i, v, unique=True):                      # PhysX's limit and a volume every engine accepts
        hv = hull(v, HULL_LIMIT, unique=unique)
        return None if hv is None else (i, *_solid(*hv))

    if method == "grid":                               # holders: each part's triangles by cube, one hull per cube
        from .physics import _pieces
        while True:
            shapes = [sh for i, p, t in parts for g in _pieces(p, t, size, GRID_THICKNESS)
                      if (sh := solid(i, g, unique=False)) is not None]
            if budget is None or len(shapes) <= budget or size >= MAX_PIECE:
                return shapes
            size = min(MAX_PIECE, size * 1.4)

    threshold = size
    end = time.monotonic() + coacd_limit()            # all of this object's CoACD tries together

    def pieces_of(p, t, budget_):                      # CoACD with the time left; none left: the hull, as a timeout
        if (lim := end - time.monotonic()) <= 0:
            log.warning("colliders: CoACD took over %.0f s on this object: its convex hull instead (a hollow or open "
                        "shape rests as a solid one; PARAMETRIC_JUKEBOX_COACD_TIMEOUT sets more seconds)", coacd_limit())
            _fallbacks[0] += 1
            return []
        return _coacd(p, t, threshold, budget_, lim)

    while True:
        shapes = []
        if role == "item":                             # the whole object at once: CoACD decides one hull or pieces
            pts = np.concatenate([p for _, p, _ in parts])
            owner = np.concatenate([np.full(len(p), i) for i, p, _ in parts])
            base = np.cumsum([0] + [len(p) for _, p, _ in parts])[:-1]
            tris = np.concatenate([t + b for (_, _, t), b in zip(parts, base)])
            pieces = [(pts, None)] if _solid_enough(pts, tris) else (pieces_of(pts, tris, budget) or [(pts, None)])
            if len(parts) > 1 and len(pieces) > 1:
                from scipy.spatial import cKDTree
                tree = cKDTree(pts)
            for v, _ in pieces:
                if len(parts) == 1:
                    i = parts[0][0]
                elif len(pieces) == 1:                 # one hull of the whole object: index -1, as as_mesh() expects
                    i = -1
                else:
                    i = int(np.bincount(owner[tree.query(v)[1]]).argmax())
                if (sh := solid(i, v)) is not None:
                    shapes.append(sh)
        else:                                          # a hung item: each part on its own, so holes stay open
            for i, p, t in parts:
                for v, _ in (pieces_of(p, t, None) or [(p, None)]):
                    if (sh := solid(i, v)) is not None:
                        shapes.append(sh)
        if budget is None or len(shapes) <= budget or threshold >= MAX_THRESHOLD:
            return shapes
        threshold = min(MAX_THRESHOLD, threshold * 1.5)


def cached(parts, role: str, budget: int | None, cache_dir: str | os.PathLike | None, key: str | None):
    """compute(), with the result kept in `cache_dir/collision/<key>-<role>-<budget>-c<version>.npz` (key: the
    object file's content hash), reused by every later scene with the same file and settings."""
    import numpy as np

    path = None
    if cache_dir is not None and key:
        b = ROLES[role][2] if budget is None else budget
        path = Path(cache_dir) / "collision" / f"{key}-{role}-{b}-c{COLLIDER_VERSION}.npz"
        if path.exists():
            try:
                with np.load(path, allow_pickle=False) as z:
                    # Each array read once: an .npz reads the whole array from the file every time it is indexed
                    # by name (a dishwasher with 10,645 fine shapes: 12 GB and minutes when read per shape).
                    src, v, f, nv, nf = z["src"], z["v"], z["f"], z["nv"], z["nf"]
                vo, fo = np.concatenate(([0], np.cumsum(nv))), np.concatenate(([0], np.cumsum(nf)))
                return [(int(src[k]), v[vo[k]:vo[k + 1]], f[fo[k]:fo[k + 1]]) for k in range(len(nv))]
            except Exception:  # noqa: BLE001 - unreadable cache: compute again
                pass
    if path is not None and path.name in _memo:
        return _memo[path.name]
    before = _fallbacks[0]
    shapes = compute(parts, role, budget)
    if path is not None and _fallbacks[0] != before:
        # A hull stood in for CoACD (too old, or it crashed on this mesh): good for this run, but not kept in the
        # cache folder, where it would outlive the cause (a CoACD upgrade) under the name of the real shapes.
        _memo[path.name] = shapes
        return shapes
    if path is not None and shapes:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp.npz")
            np.savez(tmp, src=np.array([s for s, _, _ in shapes], np.int64),
                     v=np.concatenate([v for _, v, _ in shapes]), f=np.concatenate([f for _, _, f in shapes]).astype(np.int32),
                     nv=np.array([len(v) for _, v, _ in shapes], np.int64), nf=np.array([len(f) for _, _, f in shapes], np.int64))
            os.replace(tmp, path)
        except OSError:
            pass
    return shapes


def as_mesh(shapes, keep=None):
    """The shapes as one mesh (points, triangles), only those whose part index is in `keep` (None: all; a whole-object
    hull, index -1, is always kept)."""
    import numpy as np

    pts, tris, base = [], [], 0
    for src, v, f in shapes:
        if keep is not None and src != -1 and src not in keep:
            continue
        pts.append(v)
        tris.append(np.asarray(f, np.int64) + base)
        base += len(v)
    if not pts:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    return np.concatenate(pts), np.concatenate(tris)
