"""Fill a container with objects on the client: a top-down heightmap packer (numpy).

The service only generates the objects (the container and the variations of the contents); this module downloads
their meshes and decides where each object goes, on the machine that runs the experiment. `physics.settle` then drops
the packed objects under gravity until they rest. Everything is in the registry frame (Y up, front +Z), metres,
relative to the container's origin.

How it packs: the container's top surface (highest geometry per cell, seen from above) is the floor objects land on,
and its walls stop them because an object must stay below the rim. Each object goes where its middle comes to rest
lowest (its bottom profile against the current surface), trying a few turns about Y, and leaning and standing poses
for long objects; then the surface is raised by its top profile. No overlaps by construction. The limits are those of
a heightmap: the container must open upwards, there are no overhangs, and a lean on a single contact point is accepted,
which is why the result is settled with physics afterwards.

Needs numpy (the `mujoco` extra installs it).
"""

from __future__ import annotations

import json
import math
import os
import struct
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Sequence

if TYPE_CHECKING:  # pragma: no cover
    import numpy as np

    from .client import Client, Fill, Instance

MAX_FILL = 500
BATCH = 50  # the service's limit per variations call


# -- meshes ------------------------------------------------------------------------------------------------------
def load_mesh(path: str | os.PathLike[str]) -> tuple["np.ndarray", "np.ndarray"]:
    """Every visible mesh of a GLB or USD file, in the registry frame (Y up, front +Z): points (n x 3) and triangles
    (m x 3). The service's GLB files are already Y up; its USD files are Z up and are turned back."""
    import numpy as np

    path = Path(path)
    if path.suffix.lower() == ".glb":
        return _glb_mesh(path)
    from .physics import _mesh  # USD, Z up: (x, y, z) -> (x, z, -y)

    pts, tris = _mesh(path)
    return np.stack([pts[:, 0], pts[:, 2], -pts[:, 1]], 1), tris


_COMPONENTS = {5120: "b", 5121: "B", 5122: "h", 5123: "H", 5125: "I", 5126: "f"}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _glb_accessor(doc, binary):
    """A reader for the GLB's accessors: index -> numpy array (float64, or int64 for indices)."""
    import numpy as np

    def accessor(i: int):
        a = doc["accessors"][i]
        view = doc["bufferViews"][a["bufferView"]]
        dtype = np.dtype("<" + _COMPONENTS[a["componentType"]])
        width = _WIDTH[a["type"]]
        start = view.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = view.get("byteStride") or dtype.itemsize * width
        if stride == dtype.itemsize * width:
            out = np.frombuffer(binary, dtype, a["count"] * width, start).reshape(a["count"], width)
        else:
            out = np.ndarray((a["count"], width), dtype, buffer=binary, offset=start,  # interleaved: one strided view
                             strides=(stride, dtype.itemsize)).copy()
        out = out.astype(np.float64 if a["componentType"] == 5126 else np.int64)
        if a.get("normalized"):
            out = out / float(np.iinfo(dtype).max)
        return out

    return accessor


def _glb_local(node):
    """A glTF node's local transform (4 x 4)."""
    import numpy as np

    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
    t = node.get("translation", [0, 0, 0])
    x, y, z, w = node.get("rotation", [0, 0, 0, 1])
    s = node.get("scale", [1, 1, 1])
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    m = np.eye(4)
    m[:3, :3] = r * np.array(s)
    m[:3, 3] = t
    return m


def _glb_mesh(path: Path):
    import numpy as np

    from .place import load_parts

    if path.read_bytes()[:4] != b"glTF":
        raise ValueError(f"{path}: not a GLB file")
    parts = load_parts(path)
    if not parts:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    pts, tris, base = [], [], 0
    for _, p, t in parts:
        pts.append(p)
        tris.append(t + base)
        base += len(p)
    return np.concatenate(pts), np.concatenate(tris)


# -- heightmaps --------------------------------------------------------------------------------------------------
@dataclass
class Grid:
    """Highest (top) and lowest (bot) geometry per cell of an x/z grid, `res` metres per cell, origin (x0, z0);
    arrays are indexed [j (z), i (x)]."""
    x0: float
    z0: float
    nx: int
    nz: int
    res: float
    top: "np.ndarray"
    bot: "np.ndarray"


def surface_samples(pts, tris, res: float) -> "np.ndarray":
    """Points covering a mesh's surface, spacing res/2: every triangle sampled on a barycentric grid, so vertical
    faces count as lines and sloped ones cover their projection. Rigid turns keep the spacing, so an object is sampled
    once and its samples turned for each pose. Near-duplicates (closer than res/4) are merged."""
    import numpy as np

    p = np.asarray(pts, dtype=np.float64)
    if not len(p) or not len(tris):
        raise ValueError("object has no mesh to pack")
    a, b, c = p[tris[:, 0]], p[tris[:, 1]], p[tris[:, 2]]
    # A grid along two edges (u along a->b, v along a->c), each stepped by its own length: a long thin triangle (a
    # wire) gets a row of points, not the square of its length.
    nu = np.clip(np.ceil(np.linalg.norm(b - a, axis=1) / (res / 2)), 1, 4000).astype(np.int64)
    nv = np.clip(np.ceil(np.linalg.norm(c - a, axis=1) / (res / 2)), 1, 4000).astype(np.int64)
    # Long thin triangles (a fixture's rails and panels split into slivers): the grid costs nu * nv points, the
    # square of the edge length, not the area. Those are sampled along their edges and across their area instead
    # (_sliver_samples); every other triangle keeps the grid.
    step = res / 2
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    sliver = nu * nv / 2 > 4 * (area / step ** 2 + nu + nv) + 64
    samples = [_sliver_samples(a[sliver], b[sliver], c[sliver], step)] if sliver.any() else []
    for key in np.unique(nu[~sliver] * 4001 + nv[~sliver]):
        n1, n2 = divmod(int(key), 4001)
        sel = (nu == n1) & (nv == n2) & ~sliver
        u, v = np.meshgrid(np.arange(n1 + 1) / n1, np.arange(n2 + 1) / n2, indexing="ij")
        keep = (u + v) <= 1 + 1e-9
        u, v = u[keep], v[keep]
        A, B, C = a[sel], b[sel], c[sel]
        samples.append((A[:, None, :] + (B - A)[:, None, :] * u[None, :, None]
                        + (C - A)[:, None, :] * v[None, :, None]).reshape(-1, 3))
        # The third edge (b->c) is only sampled at the grid's spacing along u and v; add it explicitly.
        m = max(n1, n2)
        w = np.arange(m + 1) / m
        samples.append((B[:, None, :] + (C - B)[:, None, :] * w[None, :, None]).reshape(-1, 3))
    s = np.concatenate(samples)
    q = np.floor(s / (res / 4)).astype(np.int64)
    q -= q.min(0)
    key = (q[:, 0] * (int(q[:, 1].max()) + 1) + q[:, 1]) * (int(q[:, 2].max()) + 1) + q[:, 2]
    _, first = np.unique(key, return_index=True)
    return s[np.sort(first)]


def _sliver_samples(A, B, C, step: float):
    """Points on long thin triangles, at most `step` apart everywhere: rows parallel to the longest edge, from it to
    the opposite corner, each row stepped along its own length. The cost follows the area (plus the edges), not the
    square of the edge length, and the surface is covered without gaps (a regular grid, like the other triangles)."""
    import numpy as np

    P = np.stack([A, B, C], 1)                                        # (n, 3 corners, 3)
    L = np.linalg.norm(P - np.roll(P, -1, axis=1), axis=2)            # edge k: corner k -> k + 1
    k = np.argmax(L, axis=1)
    a = P[np.arange(len(P)), k]
    b = P[np.arange(len(P)), (k + 1) % 3]
    c = P[np.arange(len(P)), (k + 2) % 3]                             # a -> b the longest edge, c the far corner
    base = np.linalg.norm(b - a, axis=1)
    height = np.linalg.norm(np.cross(b - a, c - a), axis=1) / np.maximum(base, 1e-12)
    rows = np.ceil(height / step).astype(np.int64) + 1                # rows from the edge (t = 0) to the corner (t = 1)
    tri = np.repeat(np.arange(len(P)), rows)
    r = np.arange(len(tri)) - np.repeat(np.cumsum(rows) - rows, rows)
    t = r / np.maximum(rows[tri] - 1, 1)
    start = a[tri] + (c[tri] - a[tri]) * t[:, None]                   # each row: from a->c to b->c at height t
    end = b[tri] + (c[tri] - b[tri]) * t[:, None]
    n = np.ceil(np.linalg.norm(end - start, axis=1) / step).astype(np.int64) + 1
    row = np.repeat(np.arange(len(start)), n)
    j = np.arange(len(row)) - np.repeat(np.cumsum(n) - n, n)
    w = (j / np.maximum(n[row] - 1, 1))[:, None]
    pts = start[row] + (end[row] - start[row]) * w
    # The two other edges, exactly (rows land on them only at their own spacing).
    out = [pts]
    for P0, Q0 in ((b, c), (c, a)):
        m = np.ceil(np.linalg.norm(Q0 - P0, axis=1) / step).astype(np.int64) + 1
        idx = np.repeat(np.arange(len(P0)), m)
        jj = np.arange(len(idx)) - np.repeat(np.cumsum(m) - m, m)
        out.append(P0[idx] + (Q0[idx] - P0[idx]) * (jj / np.maximum(m[idx] - 1, 1))[:, None])
    return np.concatenate(out)


def rasterize(samples, res: float, rot=None, origin: tuple[float, float] | None = None) -> Grid:
    """Heightmap of surface samples (see `surface_samples`), turned by `rot` (3x3, applied as p' = R p)."""
    import numpy as np

    s = np.asarray(samples, dtype=np.float64)
    if rot is not None:
        s = s @ np.asarray(rot, dtype=np.float64).T
    if origin is None:
        x0 = math.floor(s[:, 0].min() / res) * res
        z0 = math.floor(s[:, 2].min() / res) * res
    else:
        x0, z0 = origin
    nx = max(1, math.ceil((s[:, 0].max() - x0) / res + 1e-9))
    nz = max(1, math.ceil((s[:, 2].max() - z0) / res + 1e-9))
    i = np.floor((s[:, 0] - x0) / res).astype(np.int64)
    j = np.floor((s[:, 2] - z0) / res).astype(np.int64)
    ok = (i >= 0) & (j >= 0) & (i < nx) & (j < nz)
    k, y = j[ok] * nx + i[ok], s[ok, 1]
    top = np.full(nx * nz, -np.inf)
    bot = np.full(nx * nz, np.inf)
    if len(k):
        order = np.argsort(k, kind="stable")
        k, y = k[order], y[order]
        first = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
        top[k[first]] = np.maximum.reduceat(y, first)
        bot[k[first]] = np.minimum.reduceat(y, first)
    return Grid(x0, z0, nx, nz, res, top.reshape(nz, nx), bot.reshape(nz, nx))


@dataclass
class ContainerGrid(Grid):
    surface: "np.ndarray"   # where objects land; +inf outside the container (blocked), -inf where there is nothing
    outside: "np.ndarray"
    rim: float
    floor: float
    inside: int
    # Per cell, the underside of a part of the holder hanging over its floor there (a tap's arm over a basin, a
    # basket's handle): objects stay under it. None: nothing of the holder hangs over its floor.
    own_ceiling: "np.ndarray | None" = None


def _disk_filter(a: "np.ndarray", k: int, op) -> "np.ndarray":
    """`op` (np.maximum or np.minimum) of each cell and the cells within `k` cells of it (a disk), inside the grid."""
    out = a.copy()
    nz, nx = a.shape
    for dj in range(-k, k + 1):
        for di in range(-k, k + 1):
            if (dj or di) and dj * dj + di * di <= k * k:
                src = a[max(0, -dj): nz - max(0, dj), max(0, -di): nx - max(0, di)]
                dst = out[max(0, dj): nz - max(0, -dj), max(0, di): nx - max(0, -di)]
                op(dst, src, out=dst)
    return out


def spill_levels(top: "np.ndarray") -> "np.ndarray":
    """Per cell, the level water poured there would stand at before it overflows to the grid's border: the lowest
    path out, each path as high as its highest cell (a priority flood from the border, in eight directions: a wall
    sampled densely is a line of cells sharing edges, which a diagonal step does not cross). Cells with nothing (-inf)
    let water through."""
    import heapq

    import numpy as np

    nz, nx = top.shape
    level = np.full(top.shape, np.inf)
    heap: list[tuple[float, int, int]] = []
    for j in range(nz):
        for i in range(nx):
            if j in (0, nz - 1) or i in (0, nx - 1):
                level[j, i] = top[j, i]
                heap.append((float(top[j, i]), j, i))
    heapq.heapify(heap)
    while heap:
        h, j, i = heapq.heappop(heap)
        if h > level[j, i]:
            continue
        for b, a in ((j - 1, i), (j + 1, i), (j, i - 1), (j, i + 1),               # diagonals too: water leaves
                     (j - 1, i - 1), (j - 1, i + 1), (j + 1, i - 1), (j + 1, i + 1)):  # a box at a flap's corner
            if 0 <= b < nz and 0 <= a < nx:
                v = max(h, float(top[b, a]))
                if v < level[b, a]:
                    level[b, a] = v
                    heapq.heappush(heap, (v, b, a))
    return level


OVERHANG_GAP = 0.05      # m: open space under a part of a holder for it to hang over the floor, not be the floor
OVERHANG_SHARE = 0.25    # an area over more of the footprint than this (a lid, a roof) stays what the grid sees
MIN_OPEN = 0.02      # m: open space over a surface for it to be a support (not the inside of a collision piece)
AREA_SLOPE = 25.0    # degrees: steepest a support may rise and stay one area (a tilted deck, not a sloped glass end)
AREA_JOIN = 0.012    # m: gaps a support area is joined across (between slats, the wires of a rack)


@dataclass
class Supports:
    """A holder's supports, per cell of an x/z grid (`res` metres, origin x0, z0): every surface of it with open space
    above, several per cell where it has several levels. One entry per support: its cell (j, i), its top `y`, the
    open height above it to the holder's next surface there (`clear`, inf where nothing of the holder is), the height
    to the next support above it in its cell (`to_next`: the top of the shelf above, inf where there is none), and
    the connected area it belongs to (`area`, see support_areas; -1 before)."""
    x0: float
    z0: float
    nx: int
    nz: int
    res: float
    j: "np.ndarray"
    i: "np.ndarray"
    y: "np.ndarray"
    clear: "np.ndarray"
    area: "np.ndarray"
    to_next: "np.ndarray | None" = None


def supports(samples, res: float, min_open: float = MIN_OPEN, origin: tuple[float, float] | None = None) -> Supports:
    """The supports in a holder's surface samples (see surface_samples; world frame, y up): per cell, its samples from
    the top down are grouped into surfaces (gaps over 1.5 cells apart); a surface is a support when the open space
    over it, to the next surface up (or nothing), is at least `min_open`. A wall seen from above is one surface, its
    top edge a support only with open space over it (and a few cells wide: it makes no area); the bottom face of a
    shelf, with the shelf's own inside over it, is none."""
    import numpy as np

    s = np.asarray(samples, dtype=np.float64)
    if origin is None:
        x0 = math.floor(s[:, 0].min() / res) * res if len(s) else 0.0
        z0 = math.floor(s[:, 2].min() / res) * res if len(s) else 0.0
    else:
        x0, z0 = origin
    if not len(s):
        e = np.zeros(0)
        return Supports(x0, z0, 1, 1, res, e.astype(int), e.astype(int), e, e, e.astype(int), e)
    nx = max(1, math.ceil((s[:, 0].max() - x0) / res + 1e-9))
    nz = max(1, math.ceil((s[:, 2].max() - z0) / res + 1e-9))
    i = np.floor((s[:, 0] - x0) / res).astype(np.int64)
    j = np.floor((s[:, 2] - z0) / res).astype(np.int64)
    ok = (i >= 0) & (j >= 0) & (i < nx) & (j < nz)
    i, j, y = i[ok], j[ok], s[ok, 1]
    k = j * nx + i
    order = np.lexsort((-y, k))                                       # by cell, each from the top down
    k, y = k[order], y[order]
    cell_start = np.r_[True, k[1:] != k[:-1]]
    new = cell_start | np.r_[True, (y[:-1] - y[1:]) > 1.5 * res]     # a new surface
    starts = np.flatnonzero(new)
    top = y[starts]                                                   # each surface's top and bottom
    bot = np.minimum.reduceat(y, starts)
    kc = k[starts]
    first = cell_start[starts]                                        # the highest surface of its cell
    above_bot = np.r_[np.inf, bot[:-1]]                               # the bottom of the surface over it
    clear = np.where(first, np.inf, above_bot - top)
    keep = clear >= min_open
    kc, top, clear = kc[keep], top[keep], clear[keep]
    same = np.r_[False, kc[1:] == kc[:-1]]                             # the support above it in its cell
    to_next = np.where(same, np.r_[np.inf, top[:-1]] - top, np.inf)
    return Supports(x0, z0, nx, nz, res, (kc // nx).astype(np.int64), (kc % nx).astype(np.int64), top, clear,
                    np.full(len(top), -1, dtype=np.int64), to_next)


def support_areas(sup: Supports, slope: float = AREA_SLOPE, join: float = AREA_JOIN) -> int:
    """Groups `sup`'s supports into connected areas, numbered from 0 in `sup.area`; returns how many. Two supports are
    one area when their cells are at most `join` apart along x or z and their heights differ by no more than a rise
    of `slope` degrees over the distance between them, at most `slope` degrees plus a millimetre: a tilted deck is one area, a slatted floor too; a
    shelf and the floor under it are two."""
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(sup.y)
    if not n:
        return 0
    key = sup.j * sup.nx + sup.i
    order = np.argsort(key, kind="stable")
    ks = key[order]
    reach = max(1, int(round(join / sup.res)))
    step = sup.res * math.tan(math.radians(slope))
    rows, cols = [], []
    for dj, di in [(0, d) for d in range(1, reach + 1)] + [(d, 0) for d in range(1, reach + 1)]:
        jj, ii = sup.j + dj, sup.i + di
        inside = (jj < sup.nz) & (ii < sup.nx)
        nk = jj * sup.nx + ii
        lo = np.searchsorted(ks, nk, "left")
        cnt = np.where(inside, np.searchsorted(ks, nk, "right") - lo, 0)
        a = np.repeat(np.arange(n), cnt)                                # every pair (support, neighbour's support)
        pos = np.repeat(lo, cnt) + (np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt))
        b = order[pos]
        m = np.abs(sup.y[b] - sup.y[a]) <= step * (dj + di) + 0.001
        rows.append(a[m])
        cols.append(b[m])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    g = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    count, labels = connected_components(g, directed=False)
    sup.area = labels.astype(np.int64)
    return int(count)


def closed_mesh(pts, tris) -> bool:
    """Whether a mesh is closed (every edge shared by exactly two triangles, its vertices merged to a micrometre):
    only then does the way its faces point tell its inside from its outside."""
    import numpy as np

    t = np.asarray(tris)
    if not len(t):
        return False
    _, inv = np.unique(np.round(np.asarray(pts, float) / 1e-6).astype(np.int64), axis=0, return_inverse=True)
    t = inv.ravel()[t]
    e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    e = e[e[:, 0] != e[:, 1]]
    _, n = np.unique(e, axis=0, return_counts=True)
    return bool(len(n)) and bool((n == 2).all())


def solid_spans(parts, res: float, origin: tuple[float, float]):
    """Where closed parts are solid, per cell: (k, bottom, top) arrays, k = j * nx + i of the grid at `origin` (nx from
    the caller, so pass the supports' grid: see drop_solid). `parts`: [(points, triangles)] in the world frame, one per
    part. Going down a cell's column, a part's upward face enters it and its next downward face leaves it; a part that
    is not closed (a single sheet) is left out."""
    import numpy as np

    out = []
    for pts, tris in parts:
        pts, tris = np.asarray(pts, float), np.asarray(tris)
        if not len(tris) or not closed_mesh(pts, tris):
            continue
        a, b, c = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
        ny = np.cross(b - a, c - a)
        ny = ny[:, 1] / np.maximum(np.linalg.norm(ny, axis=1), 1e-12)
        faces = []
        for sign, sel in ((1, ny > 0.02), (-1, ny < -0.02)):           # all but vertical faces: steep ones too (the
                                                                       # underside of a tube bending down)
            if sel.any():
                q = surface_samples(pts, tris[sel], res)
                faces.append(np.c_[q, np.full(len(q), sign)])
        if faces:
            out.append(np.concatenate(faces))
    return out


def drop_solid(sup: Supports, spans) -> int:
    """Leaves out of `sup` the supports inside a closed part (the underside of a thick board, a closed base's own
    bottom): where, in that cell, the part's nearest face above points up and its nearest face below (or at it)
    points down. `spans`: solid_spans(). Returns how many
    were left out."""
    import numpy as np

    if not len(sup.y) or not spans:
        return 0
    inside = np.zeros(len(sup.y), bool)
    key = sup.j * sup.nx + sup.i
    for s in spans:
        i = np.floor((s[:, 0] - sup.x0) / sup.res).astype(np.int64)
        j = np.floor((s[:, 2] - sup.z0) / sup.res).astype(np.int64)
        ok = (i >= 0) & (j >= 0) & (i < sup.nx) & (j < sup.nz)
        k, y, f = (j * sup.nx + i)[ok], s[ok, 1], s[ok, 3]
        order = np.lexsort((y, k))                                    # by cell, from the bottom up
        k, y, f = k[order], y[order], f[order]
        # For each support: the part's first face above it (3 mm up: not its own face) in its cell. Cell and height
        # in one sorted number (heights within 100 m): one search for all supports.
        comp = k * 1000.0 + (y + 100.0)
        first = np.searchsorted(comp, key * 1000.0 + (sup.y + 0.003 + 100.0), "right")
        has = first < len(k)
        has[has] = k[first[has]] == key[has]
        # ...and its last face below (or at) it points down: enclosed from both sides. A surface of another part
        # under this one's edge (a basin's floor under a tap's nozzle) has none of its faces below.
        last = first - 1
        has &= last >= 0
        has[has] = k[last[has]] == key[has]
        inside[has] |= (f[first[has]] > 0) & (f[last[has]] < 0)
    n = int(inside.sum())
    if n:
        for name in ("j", "i", "y", "clear", "area", "to_next"):
            setattr(sup, name, getattr(sup, name)[~inside])
    return n


def _under_overhangs(g: Grid, sup: Supports):
    """Where small parts of the holder (its supports' areas, at most OVERHANG_SHARE of its footprint each: a tap's arm
    and its hollow tube, a handle, a bar) lie over a large area with OVERHANG_GAP or more of open space over it
    (sup, see supports): per cell, that larger area's height (the floor) and the height of what is over it (a height
    limit), else None."""
    import numpy as np

    if sup is None or not len(sup.y) or sup.area.max() < 1:
        return None
    key = sup.j * sup.nx + sup.i
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])         # each cell's supports, from the top down
    ends = np.r_[starts[1:], len(key)]
    size = np.bincount(sup.area[sup.area >= 0], minlength=int(sup.area.max()) + 1)
    # How much of each area is seen from above (the highest support of its cell): a basin's floor is, but for the
    # strip under the tap; a rack's lower tier is not (the tier over it covers it): no floor under an overhang.
    tops = sup.area[starts]
    seen = np.bincount(tops[tops >= 0], minlength=len(size))
    small = OVERHANG_SHARE * int(np.isfinite(g.top).sum())
    cells, floors = [], []
    for a, b in zip(starts[ends - starts > 1], ends[ends - starts > 1]):
        top = size[sup.area[a]]
        if top > small:
            continue
        # Under it, the supports with open space over them: the first of a large area is the floor; with none, the
        # lowest of them (a basin's curved wall, too steep to make a large area).
        open_ = [k for k in range(a + 1, b) if sup.clear[k] >= OVERHANG_GAP]
        if open_:
            open_ = [k for k in open_ if seen[sup.area[k]] >= 0.5 * size[sup.area[k]]]
            if not open_:
                continue
            big = [k for k in open_ if size[sup.area[k]] > small]
            cells.append(a)
            floors.append(big[0] if big else open_[-1])
    if not floors:
        return None
    lo = np.asarray(floors)
    gi = np.round((sup.x0 + sup.i[lo] * sup.res - g.x0) / g.res).astype(np.int64)
    gj = np.round((sup.z0 + sup.j[lo] * sup.res - g.z0) / g.res).astype(np.int64)
    ok = (gi >= 0) & (gj >= 0) & (gi < g.nx) & (gj < g.nz)
    gi, gj, lo = gi[ok], gj[ok], lo[ok]
    if not len(lo):
        return None
    floor, under = np.full((g.nz, g.nx), np.nan), np.full((g.nz, g.nx), np.inf)
    floor[gj, gi] = sup.y[lo]
    under[gj, gi] = sup.y[lo] + sup.clear[lo]
    return ~np.isnan(floor), floor, under


def container_grid(pts, tris, res: float, rim_band: float = 0.02, min_depth: float = 0.005,
                   supports: Supports | None = None) -> ContainerGrid:
    """The container's surface, rim height and inside cells, read as water would: the inside is where water poured
    in would stand at least `min_depth` deep, the rim is the level it overflows at (the lowest point of the wall it
    spills over), whatever stands higher outside it (an open box's flaps, a basket's handles), at any angle of the
    holder to the grid. Gaps up to about 1.2 cm that reach down to the floor (a drawer side stopping short of its
    front at a dovetail joint) are closed first. A holder that holds no water, or only in pockets under 5 % of its
    area (a table, a tray with no lip, a pallet), is all inside, its rim its highest point. `rim_band` is not used
    any more (kept for callers). `supports` (the holder's, Scene._supports): a small part of the holder hanging over
    its floor with open space under it (a tap's arm over a basin, a handle) is not its floor there: the grid keeps the
    floor, and the part's underside as a height limit (`own_ceiling`)."""
    import numpy as np

    g = rasterize(surface_samples(pts, tris, res), res)
    own_ceiling = None
    hung = _under_overhangs(g, supports)
    if hung is not None:
        m, floor_under, underside = hung
        g = Grid(g.x0, g.z0, g.nx, g.nz, g.res, np.where(m, floor_under, g.top), g.bot)
        own_ceiling = np.where(m, underside, np.inf)
    top = g.top
    rim_top = float(top[np.isfinite(top)].max())
    k = max(1, int(math.ceil(0.006 / res)))
    # Narrow gaps that reach down to the floor (or through it) are closed: a drawer side stopping short of its front.
    # A cell standing higher (the wall's own top in the slot between two flaps) is left as it is, so the water still
    # spills there, whatever the grid's angle to the slot.
    lowest = float(np.percentile(top[np.isfinite(top)], 5))
    low = ~np.isfinite(top) | (top < lowest + 0.02)
    closed = np.maximum(np.where(low, _disk_filter(_disk_filter(top, k, np.maximum), k, np.minimum), top), top)
    level = spill_levels(closed)
    with np.errstate(invalid="ignore"):
        held = np.isfinite(level) & (np.isneginf(top) | (level - top >= min_depth))   # -inf inside: a hole in it
    if (held & np.isfinite(top)).sum() >= 0.05 * np.isfinite(top).sum():   # a smaller pocket (a groove) is no inside
        outside = ~held
        # The water line of the largest pool, over geometry: a gap filled by the closing is no basin, and a small
        # pocket holding water higher up (a dip on top of a tap) does not raise it.
        from scipy import ndimage

        wet = held & np.isfinite(top)
        pools, n = ndimage.label(wet)
        big = np.argmax(np.bincount(pools[wet])[1:]) + 1 if n else 0
        rim = float(level[pools == big].max() if n else level[wet].max())
    else:   # holds no water (no closed wall): everything with geometry is inside, as before
        outside = np.zeros_like(held)
        q = deque((j, i) for j in range(g.nz) for i in (0, g.nx - 1))
        q.extend((j, i) for i in range(g.nx) for j in (0, g.nz - 1))
        empty = np.isneginf(top)
        while q:
            j, i = q.popleft()
            if outside[j, i] or not empty[j, i]:
                continue
            outside[j, i] = True
            q.extend((b, a) for b, a in ((j - 1, i), (j + 1, i), (j, i - 1), (j, i + 1)) if 0 <= b < g.nz and 0 <= a < g.nx)
        rim = rim_top
    surface = np.where(outside, np.inf, top)
    inner = (~outside) & np.isfinite(top)
    return ContainerGrid(g.x0, g.z0, g.nx, g.nz, res, g.top, g.bot, surface, outside, rim,
                         float(top[inner].min()) if inner.any() else rim, int((~outside).sum()), own_ceiling)


def poses(size: Sequence[float], yaws: int = 4) -> list["np.ndarray"]:
    """Rotations to try: `yaws` turns about Y; for a long object (longest side at least 1.8 times the others) lying
    with its length horizontal, leaning at 60 and 75 degrees and standing on end, whichever axis it was modelled
    along. `size`: bounding box (x, y, z)."""
    import numpy as np

    def rz(t):
        return np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])

    def ry(t):
        return np.array([[math.cos(t), 0, math.sin(t)], [0, 1, 0], [-math.sin(t), 0, math.cos(t)]])

    srt = sorted(size, reverse=True)
    long_axis = list(size).index(srt[0])
    long = srt[0] >= 1.8 * srt[1]
    base = rz(0) if long_axis == 0 else rz(-math.pi / 2) if long_axis == 1 else ry(math.pi / 2)
    tilts = [rz(math.radians(t)) @ base for t in (0, 60, 75, 90)] if long else [rz(0)]
    return [ry(k * math.pi / yaws) @ t for t in tilts for k in range(yaws)]


@dataclass
class Profile:
    grid: Grid
    rot: "np.ndarray"
    ci: "np.ndarray"
    cj: "np.ndarray"
    bot: "np.ndarray"
    top: "np.ndarray"
    height: float
    base: float


def item_profiles(pts, tris, res: float, yaws: int = 4, turn: float = 0.0) -> list[Profile]:
    """The object's poses (poses()) rasterized; `turn` (degrees about the vertical) added to each, to square them to
    a holder turned that way."""
    import numpy as np

    size = pts.max(0) - pts.min(0)
    samples = surface_samples(pts, tris, res)
    t = math.radians(turn)
    ry = np.array([[math.cos(t), 0, math.sin(t)], [0, 1, 0], [-math.sin(t), 0, math.cos(t)]])
    out = []
    for rot in poses(size, yaws):
        rot = ry @ rot if turn else rot
        g = rasterize(samples, res, rot)
        cj, ci = np.nonzero(np.isfinite(g.top))
        out.append(Profile(g, rot, ci, cj, g.bot[cj, ci], g.top[cj, ci], float(g.top[cj, ci].max()),
                           float(g.bot[cj, ci].min())))
    return out


POSE_COST = 0.15         # m of height: what a pose turned away from the one it was made in costs (fill(arrange="neat"))
FLOOR_BAND = 0.02        # m: in fill(arrange="neat"), an object laid down rests this close to the container's floor
ABOVE_RIM_INSIDE = 0.6   # share of its height an object standing out of the top keeps inside the container
TIE = 0.0001             # m of score: spots and poses this close to the best are equally good; the seed picks one
SQUARE_PREF = 0.0015     # m of score: in neat fill, a pose not square to the container (turned 45 degrees) costs this


SKIP_REASONS = ("wider than the container",                    # no pose fits across the grid at all
                "no room: no place inside where its footprint fits",   # every placement touches a wall or outside
                "too tall for the rim",                         # fits only sticking out over the rim / height limit
                "blocked overhead",                             # fits under the rim, not under a shelf above
                "not enough support")                           # only on a corner (min_support)


def _footprint_views(A, p, nj: int, ni: int, step: int):
    """For every spot (j, i) an object's footprint can take on the grid `A` (moved by `step` cells), the cells of `A`
    under each of its cells, in chunks: yields (view, k), view[jj, ii, n] = A[jj * step + p.cj[k][n], ii * step +
    p.ci[k][n]], shape (nj, ni, len(k)). Strided windows, no copy of `A`; a chunk's gather is one numpy call, not
    one per footprint cell (a 2 mm grid puts 1000 cells under a carton)."""
    import numpy as np

    W = np.lib.stride_tricks.sliding_window_view(A, (p.grid.nz, p.grid.nx))[::step, ::step][:nj, :ni]
    n = len(p.ci)
    chunk = max(1, 4_000_000 // max(1, nj * ni))                       # about 32 MB of float64 per chunk
    for s in range(0, n, chunk):
        k = slice(s, min(n, s + chunk))
        yield W[:, :, p.cj[k], p.ci[k]], k


def best_spot(grid: ContainerGrid, profiles: Iterable[Profile], rim_tolerance: float = 0.005, step: int = 1,
              min_support: float = 0.0, ceiling: "np.ndarray | None" = None, clearance: float = 0.005,
              why: "dict | None" = None, neat: bool = False, above_rim: bool = False, rng=None, turn: float = 0.0):
    """Where one object (any of its poses) rests with its middle lowest, or None. The middle, not the lowest point:
    a long fruit standing on the floor beats one lying across the top. Among equals, nearer the wall, so the first
    objects don't take the middle and leave no room. `step` in cells. `min_support`: the share of the object's
    footprint that must rest on something (within 1 cm), so a box never sits on a corner (0: any contact).
    `ceiling`: per cell, the lowest fixed geometry overhead (inf where none); the object must stay `clearance`
    under it everywhere. `why` (a dict, filled when there is no spot): `"reason"`, the furthest test any pose passed
    (one of SKIP_REASONS, last ones furthest). `neat`: a pose turned away from the one the object was made in costs up
    to POSE_COST of height, so a bottle or a carton stands unless standing does not fit; and it may only rest on the
    container's floor (within FLOOR_BAND), never on other objects: a top-up item that cannot stand is skipped. `above_rim`: an object may stand out of the top when at least ABOVE_RIM_INSIDE of
    its height is inside (a bottle in a tote); what is overhead (`ceiling`) still limits it. `rng` (a random.Random):
    among the spots and poses within TIE of the best (which corner or wall, which way round), one drawn from it, so a
    seed gives its own arrangement; None: the first of them, always the same. `turn`: the container's turn about the
    vertical (degrees): "square to the walls" is measured in its frame."""
    import numpy as np

    t = math.radians(turn)
    unturn = np.array([[math.cos(t), 0, -math.sin(t)], [0, 1, 0], [math.sin(t), 0, math.cos(t)]])

    best = None
    stage = -1
    cands = []                                                         # with rng: (score, rest, profile) per pose
    def reached(k):
        nonlocal stage
        stage = max(stage, k)
    S = grid.surface
    own = getattr(grid, "own_ceiling", None)                           # the holder's own parts over its floor
    if own is not None:
        ceiling = own if ceiling is None else np.minimum(ceiling, own)
    for p in profiles:
        pnx, pnz = p.grid.nx, p.grid.nz
        ni, nj = (grid.nx - pnx) // step + 1, (grid.nz - pnz) // step + 1
        if ni < 1 or nj < 1:
            reached(0)
            continue
        rest = np.full((nj, ni), -np.inf)
        bot = np.asarray(p.bot, dtype=np.float64)
        for view, k in _footprint_views(S, p, nj, ni, step):
            np.maximum(rest, (view - bot[k]).max(axis=2), out=rest)
        ok = np.isfinite(rest)
        if not ok.any():
            reached(1)
            continue
        fits = rest + p.height <= grid.rim + rim_tolerance
        if above_rim:
            fits |= grid.rim - (rest + p.base) >= ABOVE_RIM_INSIDE * (p.height - p.base)
        ok &= fits
        if not ok.any():
            reached(2)
            continue
        if ceiling is not None:
            room = np.full((nj, ni), np.inf)                           # how high the object may rest under it
            top = np.asarray(p.top, dtype=np.float64)
            for view, k in _footprint_views(ceiling, p, nj, ni, step):
                np.minimum(room, (view - top[k]).min(axis=2), out=room)
            ok &= rest <= room - clearance
            if not ok.any():
                reached(3)
                continue
        if min_support > 0:
            sup = np.zeros((nj, ni))
            low = (rest - 0.01)[:, :, None]
            for view, k in _footprint_views(S, p, nj, ni, step):
                sup += ((view - bot[k]) >= low).sum(axis=2)
            ok &= sup >= min_support * len(p.ci)
            if not ok.any():
                reached(4)
                continue
        J, I = np.meshgrid(np.arange(nj) * step, np.arange(ni) * step, indexing="ij")
        off = np.hypot(I + pnx / 2 - grid.nx / 2, J + pnz / 2 - grid.nz / 2) * grid.res
        turned = POSE_COST * (1.0 - float(p.rot[1, 1])) if neat else 0.0
        if neat and p.rot[1, 1] < 0.99:                                # turned: only on the floor, never on others
            ok &= rest + p.base <= grid.floor + FLOOR_BAND
            if not ok.any():
                continue
        own = unturn @ p.rot if turn else p.rot                        # the pose in the container's frame
        if neat and np.abs(np.abs(own) - np.round(np.abs(own))).max() > 1e-3:
            turned += SQUARE_PREF                                      # square to the walls, unless turned fits better
        score = np.where(ok, rest + (p.base + p.height) / 2 - off * 0.02 + turned, np.inf)
        if rng is not None:
            cands.append((score, rest, p))
        k = int(np.argmin(score))
        if best is None or score.flat[k] < best["score"] - 1e-9:
            jj, ii = divmod(k, ni)
            best = dict(score=float(score.flat[k]), rest=float(rest[jj, ii]), profile=p, I=ii * step, J=jj * step)
    if best is not None and cands:                                     # the seed picks among the equally good
        limit = best["score"] + TIE
        poses = [c for c in cands if float(c[0].min()) <= limit]
        score, rest, p = poses[rng.randrange(len(poses))]
        ks = np.flatnonzero(score <= limit)
        k = int(ks[rng.randrange(len(ks))])
        jj, ii = divmod(k, score.shape[1])
        best = dict(score=float(score.flat[k]), rest=float(rest[jj, ii]), profile=p, I=ii * step, J=jj * step)
    if best is None:
        if why is not None:
            why["reason"] = SKIP_REASONS[stage] if stage >= 0 else "no pose"
        return None
    p = best["profile"]
    best["x"] = grid.x0 + best["I"] * grid.res - p.grid.x0
    best["z"] = grid.z0 + best["J"] * grid.res - p.grid.z0
    return best


def raise_surface(grid: ContainerGrid, spot: Mapping[str, Any]) -> None:
    import numpy as np

    p = spot["profile"]
    j, i = spot["J"] + p.cj, spot["I"] + p.ci
    np.maximum.at(grid.surface, (j, i), spot["rest"] + p.top)


def quaternion(R) -> tuple[float, float, float, float]:
    """3x3 rotation -> quaternion (x, y, z, w)."""
    (m00, m01, m02), (m10, m11, m12), (m20, m21, m22) = R
    tr = m00 + m11 + m22
    if tr > 0:
        s = math.sqrt(tr + 1) * 2
        return ((m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, s / 4)
    if m00 > m11 and m00 > m22:
        s = math.sqrt(1 + m00 - m11 - m22) * 2
        return (s / 4, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s)
    if m11 > m22:
        s = math.sqrt(1 + m11 - m00 - m22) * 2
        return ((m01 + m10) / s, s / 4, (m12 + m21) / s, (m02 - m20) / s)
    s = math.sqrt(1 + m22 - m00 - m11) * 2
    return ((m02 + m20) / s, (m12 + m21) / s, s / 4, (m10 - m01) / s)


# -- fill --------------------------------------------------------------------------------------------------------
def fill(client: "Client", container: str, contents: str, *, max_items: int = 30, container_preset: str | None = None,
         container_params: Mapping[str, Any] | None = None, container_seed: int | None = None, kind: str = "around",
         seed: int | None = None, preset: str | None = None, params: Mapping[str, Any] | None = None,
         vary: Mapping[str, Sequence[Any]] | None = None, items: Iterable[Mapping[str, Any]] | None = None,
         jitter: float | None = None, distinct: int | None = None, resolution: float | None = None,
         turns: int | None = None, format: str = "glb", quality: str = "preview",
         directory: str | os.PathLike[str] = "physicl-assets", rim_tolerance: float = 0.005,
         stop_after_misses: int = 3) -> "Fill":
    """See `Client.fill`. The service makes the objects; the packing happens here."""
    import random

    from .client import Fill, Placement

    if not 1 <= max_items <= MAX_FILL:
        raise ValueError(f"max_items must be 1..{MAX_FILL}")
    items = [dict(i) for i in items] if items is not None else None
    if kind == "list" and not items:
        raise ValueError("kind='list' needs items")
    if distinct is not None and distinct < 1:
        raise ValueError("distinct must be at least 1")
    res = resolution or 0.004
    yaws = turns or 4
    step = max(1, round(0.004 / res))
    seed = seed if seed is not None else random.randint(1, 2**31 - 1)
    started = time.perf_counter()

    # The container as asked (the defaults when nothing is given), never varied.
    box = client.instance(container, preset=container_preset, params=container_params, seed=container_seed or 1,
                          jitter=0, format=format, quality=quality)
    grid = container_grid(*load_mesh(box.download(directory)), res)

    # Candidates: object k of the contents is made once and reused for candidates k, k + distinct, ... (identical
    # standard screws, say); made in batches as the packing needs them, so nothing is generated for nothing.
    n_candidates = min(MAX_FILL * 2, math.ceil(max_items * 1.5) + 4)
    n_distinct = min(distinct or n_candidates, n_candidates)
    made: list["Instance"] = []
    profiles: dict[str, list[Profile]] = {}

    calls = [0]

    def candidate(c: int) -> "Instance":
        # Small batches (each object made is exported and downloaded): what is still missing plus a few for misses,
        # at most 12 per call; every call has its own seed, derived from the fill's.
        k = c % n_distinct
        while k >= len(made):
            want = min(n_distinct - len(made), BATCH, 12, max(4, max_items - len(placements) + stop_after_misses))
            bseed = seed if calls[0] == 0 else (seed * 1_000_003 + calls[0]) % (2**31 - 1)
            calls[0] += 1
            if kind == "list":
                entries = [items[(len(made) + q) % len(items)] for q in range(want)]
                got = client.variations(contents, kind="list", items=entries, seed=bseed, format=format,
                                        quality=quality)
            else:
                got = client.variations(contents, want, kind=kind, seed=bseed, preset=preset, params=params,
                                        vary=vary, jitter=jitter, format=format, quality=quality)
            made.extend(got)
        return made[k]

    placements: list[Placement] = []
    tried = misses = 0
    for c in range(n_candidates):
        if len(placements) >= max_items or misses >= stop_after_misses:
            break
        tried += 1
        inst = candidate(c)
        if inst.hash not in profiles:
            profiles[inst.hash] = item_profiles(*load_mesh(inst.download(directory)), res, yaws)
        spot = best_spot(grid, profiles[inst.hash], rim_tolerance, step)
        if spot is None:
            misses += 1
            continue
        misses = 0
        raise_surface(grid, spot)
        placements.append(Placement(inst, (round(spot["x"], 5), round(spot["rest"], 5), round(spot["z"], 5)),
                                    tuple(round(v, 6) for v in quaternion(spot["profile"].rot))))
    stopped = ("maxItems" if len(placements) >= max_items else "full" if misses >= stop_after_misses
               else "candidates")
    stats = {"tried": tried, "placed": len(placements), "distinct": len(profiles), "made": len(made),
             "stoppedBy": stopped, "resolution": res, "floor": round(grid.floor, 5), "rim": round(grid.rim, 5),
             "ms": round((time.perf_counter() - started) * 1000), "packedOn": "client"}
    return Fill(container=box, items=tuple(placements), seed=seed, stats=stats)
