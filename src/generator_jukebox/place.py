"""Placing policies on the client: build a physically valid starting setup from registry objects.

A `Scene` holds fixed things (containers, appliances, a table) and the objects placed in or on them. Each policy
decides where objects go from the geometry of the fixed things, then `settle()` drops everything under gravity
against that same geometry, on the engine named on the scene: MuJoCo, or PhysX inside a running Isaac Sim app. Everything is in the registry frame (Y up, front +Z), metres.

    scene = Scene(pc, engine="mujoco")
    tote = scene.add(pc.instance("containers/packaging/tote", format="glb"))
    scene.fill(tote, pc.variations("containers/packaging/cans", 6, format="glb"))
    scene.settle()
    scene.check(remove=True)
    scene.save("tote.usda")

Policies:
    fill(container, items)            pack into a container (heightmap, lowest first), or into one of its parts
    scatter(surface, items, region)   spread on a surface with a gap between objects, random turns
    rows(container, lanes, shelf)     front-facing rows on a shelf, one lane per list, pushed to the front
    stack(surface, items, at)         one on top of the other at a spot (plates stack, bowls nest)
    slots(rack, items)                upright in the gaps of a wire rack (dishwasher plates), found from its wires

Then `settle()`, `check()` and `save()`: the rested scene as a USD stage for Isaac Sim, with physics.

Needs numpy and scipy; settle and check need MuJoCo (the `mujoco` extra) or a running Isaac Sim (the `isaac` extra).
"""

from __future__ import annotations

import collections
import contextvars
import json
import logging
import math
import os
import random
import itertools
import re
import warnings
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Sequence

from . import pack

REST_VERSION = 1   # bump when rest.rest_poses changes what it keeps: cached resting poses are then made again
UPRIGHT = 10.0     # degrees: scatter(orientation=...) keeps poses whose own up is this close to up, down or level
ORIENTATIONS = ("any", "upright", "upside-down", "on-side")

log = logging.getLogger(__name__)

# The frame a helper works in (_Frame), set while it runs (_in_frame): None for a holder as made.
_FRAME: "contextvars.ContextVar[_Frame | None]" = contextvars.ContextVar("holder_frame", default=None)


class _Frame:
    """A holder's own frame: the scene turned back about the holder's origin by the holder's turn about the
    vertical, so the holder stands as made in it. Every helper reads the scene in its holder's frame (Body.mesh, the
    fixed map, placed items' cells) and places there; what it places is turned back to the scene (_place). `F` maps
    the scene to the frame, `inv` back; `own` is the holder's pose in its frame, exact (no rounding of the turn)."""

    def __init__(self, holder: "Body", yaw: float):
        import numpy as np

        P, o = holder.pose, holder.pose[:3, 3]
        c, s_ = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        Ry = np.array([[c, 0.0, s_], [0.0, 1.0, 0.0], [-s_, 0.0, c]])          # the holder's turn
        self.F, self.inv = np.eye(4), np.eye(4)
        self.F[:3, :3], self.F[:3, 3] = Ry.T, o - Ry.T @ o
        self.inv[:3, :3], self.inv[:3, 3] = Ry, o - Ry @ o
        self.own = self.F @ P
        if abs(P[1, 1] - 1.0) < 1e-9:                                  # turned about the vertical only: exactly
            self.own[:3, :3] = np.eye(3)                               # as made
        self.own[:3, 3] = o
        self.uid, self.yaw, self.key = holder.uid, yaw, (holder.uid, P.tobytes())

    @staticmethod
    def of(holder: "Body") -> "_Frame | None":
        """The holder's frame, or None when it stands as made (no turn about the vertical)."""
        yaw = math.degrees(math.atan2(holder.pose[0, 2], holder.pose[2, 2]))
        return None if abs(yaw) < 1e-6 else _Frame(holder, yaw)

    def pose(self, body: "Body"):
        return self.own if body.uid == self.uid else self.F @ body.pose


def _framed_pose(body: "Body"):
    """A body's pose in the frame the current helper works in (the scene's own outside helpers)."""
    f = _FRAME.get()
    return body.pose if f is None else f.pose(body)


def _level_key(level):
    """A level from shelves() as a key (None: the top layer)."""
    if level is None:
        return None
    return (round(float(level["y"]), 4), *(round(float(v), 3) for v in (*level["x"], *level["z"])))


def _frame_key():
    f = _FRAME.get()
    return None if f is None else f.key


def _in_frame(fn):
    """Run a helper in its holder's frame (its first argument): see _Frame. Calls within it on the same holder stay
    in that frame."""
    import functools

    @functools.wraps(fn)
    def run(self, *a, **k):
        holder = a[0] if a else next(iter(k.values()))
        cur = _FRAME.get()
        if cur is not None and cur.uid == holder.uid and cur.key == (holder.uid, holder.pose.tobytes()):
            return fn(self, *a, **k)
        new = _Frame.of(holder)
        if new is None and cur is None:
            return fn(self, *a, **k)
        token = _FRAME.set(new)
        try:
            return fn(self, *a, **k)
        finally:
            _FRAME.reset(token)
    return run


class _FramedDict(dict):
    """A cache whose keys are told apart by the frame they were made in (a holder's grid in its frame)."""

    def _k(self, key):
        return (_frame_key(), key)

    def __getitem__(self, key):
        return dict.__getitem__(self, self._k(key))

    def __setitem__(self, key, value):
        dict.__setitem__(self, self._k(key), value)

    def __contains__(self, key):
        return dict.__contains__(self, self._k(key))

    def __delitem__(self, key):
        dict.__delitem__(self, self._k(key))

    def get(self, key, default=None):
        return dict.get(self, self._k(key), default)

    def setdefault(self, key, default=None):
        return dict.setdefault(self, self._k(key), default)

    def pop(self, key, *default):
        return dict.pop(self, self._k(key), *default)
LOOSE = {"fill", "scatter", "pour"}  # policies whose items are loose: they may turn as they settle (check())     # generator_jukebox.place: silent unless the script configures logging

if TYPE_CHECKING:  # pragma: no cover
    import numpy as np

    from .client import Client, Instance

# Registry (Y up) -> MuJoCo (Z up): (x, y, z) -> (x, -z, y).
_A = ((1, 0, 0), (0, 0, -1), (0, 1, 0))


@dataclass
class Body:
    """Something in the scene: a registry object (its file) or a box, with its pose (4 x 4, registry frame)."""
    name: str
    static: bool
    pose: "np.ndarray"
    instance: "Instance | None" = None
    path: Path | None = None
    box: tuple[float, float, float] | None = None
    boxes: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = field(default_factory=list)  # (size, centre)
    parts: list[tuple[str, "np.ndarray", "np.ndarray"]] = field(default_factory=list)   # (node name, pts, tris), own frame
    meta: dict[str, Any] = field(default_factory=dict)
    source: dict[str, Any] = field(default_factory=dict)   # a user's file: path, format, up axis, scale
    # Its colliders (colliders.compute): [(part index or -1, vertices, triangles)], own frame; None for boxes.
    # What the helpers place against, what settle() simulates and what to_stage() writes.
    colliders: list | None = None
    role: str | None = None                                # collider role: item, fixed, hung, fine
    # Its number in this process: the key of everything kept per body (maps, prims, labels, what stands on it). Never
    # id(): a freed body's address is given to the next one, which would then inherit the old one's state.
    uid: int = field(default_factory=itertools.count(1).__next__, repr=False, compare=False)

    def mesh(self, part: str | Callable[[str], bool] | None = None, world: bool = True, visual: bool = False):
        """Points and triangles of the body (or of the parts whose node name starts with `part`, for which `part`
        returns True, whose indices are in `part`, or inside a `box()` region), in the world frame by default. Its
        colliders (the geometry the physics sees) when it has them, so placing agrees with the physics;
        `visual=True` gives the visible mesh (hang() reads holes and handles there)."""
        import numpy as np

        if isinstance(part, Region):                                  # triangles inside a box (own frame)
            return part.crop(self, world, visual)
        if isinstance(part, (set, frozenset, list, tuple)):          # indices into self.parts
            idx = list(part)
        else:
            idx = [i for i, (n, _, _) in enumerate(self.parts)
                   if part is None or (part(n) if callable(part) else n.startswith(part))]
        if not idx:
            names = sorted({n for n, _, _ in self.parts})
            raise ValueError(f"{self.name}: no part matches {part if isinstance(part, str) else 'the part selection'!r}; "
                             f"its {len(names)} part names: {', '.join(names[:12])}{', ...' if len(names) > 12 else ''}")
        if self.colliders is not None and not visual:
            from .colliders import as_mesh

            p, t = as_mesh(self.colliders, None if part is None else set(idx))
            if not len(t):
                raise ValueError(f"{self.name}: no collider for part {part!r}")
            if world:
                P = _framed_pose(self)
                p = p @ P[:3, :3].T + P[:3, 3]
            return p, t
        keep = [self.parts[i] for i in idx]
        pts, tris, base = [], [], 0
        for _, p, t in keep:
            pts.append(p)
            tris.append(t + base)
            base += len(p)
        p, t = np.concatenate(pts), np.concatenate(tris)
        if world:
            P = _framed_pose(self)
            p = p @ P[:3, :3].T + P[:3, 3]
        return p, t


@dataclass(frozen=True)
class Region:
    """A box in a body's own frame (registry convention: Y up, metres): `part=box(lo, hi)` selects the body's
    geometry inside it, its triangles cut at the box's faces, so a corner of a floor slab made of two large
    triangles is that corner. Picks "the drawer" or "the basin" of a model by where it is, not by its names."""
    lo: tuple[float, float, float]
    hi: tuple[float, float, float]

    def crop(self, body: "Body", world: bool = True, visual: bool = False, outside: bool = False):
        """The body's geometry inside the box, its triangles cut at the box's faces; with `outside`, the rest of
        the body (what can be a ceiling over the region)."""
        pts, tris = body.mesh(world=False, visual=visual)
        (pi, ti), (po, to) = _clip_box(pts, tris, self.lo, self.hi)
        p, t = (po, to) if outside else (pi, ti)
        if not len(t):
            raise ValueError(f"{body.name}: no triangle {'outside' if outside else 'inside'} {self}")
        if world:
            P = _framed_pose(body)
            p = p @ P[:3, :3].T + P[:3, 3]
        return p, t

    def touches(self, pts, tris) -> bool:
        """Whether any of these triangles (the body's own frame) has a piece inside the box."""
        return len(_clip_box(pts, tris, self.lo, self.hi, outside=False)[0][1]) > 0


def _clip_box(pts, tris, lo, hi, outside: bool = True):
    """Triangles cut at the faces of the box lo..hi: ((points, triangles) inside, (points, triangles) outside;
    the second empty when not `outside`). Triangles wholly inside or wholly beyond one face are kept as they are;
    the others are cut face by face (each piece a convex polygon, fanned back into triangles)."""
    import numpy as np

    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    tris = np.asarray(tris)
    T = np.asarray(pts, float)[tris]                                     # (n, 3, 3)
    inside = np.all((T >= lo) & (T <= hi), axis=(1, 2))
    beyond = np.any(np.all(T < lo, axis=1) | np.all(T > hi, axis=1), axis=1)
    cut = ~inside & ~beyond
    pieces_in, pieces_out = [T[inside]], [T[beyond]] if outside else []
    planes = [(a, 1.0, lo[a]) for a in range(3)] + [(a, -1.0, hi[a]) for a in range(3)]   # keep sign*(x-v) >= 0

    def split(poly, a, sg, v):
        d = sg * (poly[:, a] - v)
        keep, rest = [], []
        for k in range(len(poly)):
            p, q, dp, dq = poly[k], poly[(k + 1) % len(poly)], d[k], d[(k + 1) % len(poly)]
            (keep if dp >= 0 else rest).append(p)
            if (dp >= 0) != (dq >= 0):
                x = p + (q - p) * (dp / (dp - dq))
                keep.append(x)
                rest.append(x)
        return np.array(keep), np.array(rest)

    def fan(poly):
        return [np.stack([poly[0], poly[k], poly[k + 1]]) for k in range(1, len(poly) - 1)] if len(poly) >= 3 else []

    for tri in T[cut]:
        poly = tri
        for a, sg, v in planes:
            poly, rest = split(poly, a, sg, v)
            if outside:
                pieces_out.extend(fan(rest))
            if len(poly) < 3:
                break
        pieces_in.extend(fan(poly))

    def mesh(pieces):
        P = np.concatenate([np.asarray(x).reshape(-1, 3, 3) for x in pieces]) if pieces else np.zeros((0, 3, 3))
        if not len(P):
            return np.zeros((0, 3)), np.zeros((0, 3), int)
        a, b, c = P[:, 0], P[:, 1], P[:, 2]
        P = P[np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-12]  # no slivers left by a cut along an edge
        used, inv = np.unique(P.reshape(-1, 3), axis=0, return_inverse=True)
        return used, inv.reshape(-1, 3)

    return mesh(pieces_in), mesh(pieces_out)


def box(lo, hi) -> Region:
    """A region for `part=`: a body's geometry inside the box from `lo` to `hi` (its own frame, Y up, metres), its
    triangles cut at the box's faces."""
    return Region(tuple(map(float, lo)), tuple(map(float, hi)))


@dataclass
class Report:
    """What a placing helper did, returned by each of them: `policy` (the helper's name), `placed` and `skipped`
    (how many items), `notes` (one line per skipped item or remark: why), `seconds` (wall time of the call), `on`
    (the holder it placed on or in). `kept`: None until a `check()`, then how many of the `placed` items are still
    in the scene (check(remove=True) takes out those that fail). `covered` and `filled` (fill() only): the share of
    the container's floor under an item, and of the room up to its top, after the call; a skip with the floor far
    from covered means gaps between items, not a full container. `Scene.reports` keeps them all, in order."""

    policy: str
    placed: int
    skipped: int = 0
    notes: list[str] = field(default_factory=list)
    seconds: float = 0.0          # wall time of the call (includes making and downloading the objects it placed)
    on: str | None = None
    kept: int | None = None
    covered: float | None = None  # fill(): share of the container's floor under an item, after this call
    filled: float | None = None   # fill(): share of the room between the floor and the rim (or height_limit) taken


def _coverage(grid) -> tuple[float | None, float | None]:
    """fill()'s measure of a container: the share of its floor under an item, and the share of the room between the
    floor and its top (rim or height_limit) under the items' tops. Both from the height map: (None, None) without a
    floor."""
    import numpy as np

    e, s = grid.empty, grid.surface
    fl = np.isfinite(e) & (e <= grid.floor + 0.01)
    if not fl.any():
        return None, None
    room = np.clip(grid.rim - e[fl], 0, None)
    taken = np.clip(np.minimum(s[fl], grid.rim) - e[fl], 0, None)
    return (float(((s > e + 0.002) & fl).sum() / fl.sum()),
            float(taken.sum() / room.sum()) if room.sum() > 0 else None)


def _pose(position=(0.0, 0.0, 0.0), yaw_deg: float = 0.0, rot=None):
    import numpy as np

    T = np.eye(4)
    if rot is not None:
        T[:3, :3] = rot
    else:
        a = math.radians(yaw_deg)
        T[:3, :3] = [[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]]
    T[:3, 3] = position
    return T


def _box_mesh(size):
    import numpy as np

    sx, sy, sz = (s / 2 for s in size)
    p = np.array([[x, y, z] for x in (-sx, sx) for y in (-sy, sy) for z in (-sz, sz)], dtype=float)
    t = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
                  [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return p, t


_UNITS = {"m": 1.0, "cm": 0.01, "mm": 0.001}


def load_user_file(path: Path, up: str = "auto", units: str | float = "auto"):
    """Meshes of a user's 3D file as [(name, points, triangles)] in the registry frame (Y up, metres), and what was
    assumed: {"format", "up", "scale"}."""
    import numpy as np

    suffix = path.suffix.lower()
    known = (".glb", ".gltf", ".usd", ".usda", ".usdc", ".usdz", ".obj", ".stl", ".ply")
    if suffix not in known:
        raise ValueError(f"add_file: {path.name}: not a 3D file this reads ({', '.join(k[1:] for k in known)})")
    if not path.is_file():
        raise FileNotFoundError(f"add_file: no file at {path}")
    if suffix in (".usd", ".usda", ".usdc", ".usdz"):
        from pxr import Usd, UsdGeom

        stage = Usd.Stage.Open(str(path))
        file_up = "z" if UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z else "y"
        scale = UsdGeom.GetStageMetersPerUnit(stage) if units == "auto" else _UNITS.get(units, units)
        cache = UsdGeom.XformCache()
        parts = []
        for prim in stage.Traverse():
            if not prim.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible:
                continue
            m = UsdGeom.Mesh(prim)
            pts, counts, idx = m.GetPointsAttr().Get(), m.GetFaceVertexCountsAttr().Get(), m.GetFaceVertexIndicesAttr().Get()
            if not pts or not counts:
                continue
            M = np.array(cache.GetLocalToWorldTransform(prim))
            p = np.asarray(pts, float) @ M[:3, :3] + M[3, :3]
            counts, idx = np.asarray(counts), np.asarray(idx)
            starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
            tris = np.concatenate([np.stack([idx[starts[counts > j]], idx[starts[counts > j] + j],
                                             idx[starts[counts > j] + j + 1]], 1) for j in range(1, int(counts.max()) - 1)])
            parts.append((prim.GetName(), p, tris))
        fmt = "usd"
    elif suffix == ".glb":
        parts, file_up, scale, fmt = load_parts(path), "y", 1.0, "glb"
    else:
        import trimesh  # glTF with side files, OBJ, STL, PLY

        loaded = trimesh.load(path, force="scene")
        parts = []
        for node in loaded.graph.nodes_geometry:
            T, g = loaded.graph[node]
            geom = loaded.geometry[g]
            if not hasattr(geom, "faces") or not len(geom.faces):
                continue
            pts = np.asarray(geom.vertices, float) @ T[:3, :3].T + T[:3, 3]
            parts.append((str(node), pts, np.asarray(geom.faces, np.int64)))
        file_up, scale, fmt = ("y" if suffix in (".gltf",) else "y"), 1.0, suffix[1:]
    if up != "auto":
        file_up = up
    if units != "auto" and not suffix.startswith(".usd"):
        scale = _UNITS.get(units, units)
    out = []
    for name, p, t in parts:
        p = p * float(scale)
        if file_up == "z":                                            # Z up -> Y up: (x, y, z) -> (x, z, -y)
            p = np.stack([p[:, 0], p[:, 2], -p[:, 1]], 1)
        out.append((name, p, t))
    if not out:
        raise ValueError(f"{path}: no mesh found")
    return out, {"format": fmt, "up": file_up, "scale": float(scale)}


def load_parts(path: Path):
    """Every mesh node of a GLB file with its name, in the file's frame (registry frame for the service's files)."""
    import numpy as np

    raw = Path(path).read_bytes()
    n = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20:20 + n])
    off = 20 + n
    binary = raw[off + 8: off + 8 + struct.unpack_from("<I", raw, off)[0]] if off < len(raw) else b""
    acc = pack._glb_accessor(doc, binary)
    out = []
    nodes = doc.get("nodes", [])
    scene = doc["scenes"][doc.get("scene", 0)] if doc.get("scenes") else {"nodes": range(len(nodes))}
    stack = [(i, np.eye(4)) for i in scene.get("nodes", [])]
    while stack:
        i, parent = stack.pop()
        node = nodes[i]
        m = parent @ pack._glb_local(node)
        stack.extend((c, m) for c in node.get("children", []))
        if "mesh" not in node:
            continue
        pts, tris, base = [], [], 0
        for prim in doc["meshes"][node["mesh"]]["primitives"]:
            if prim.get("mode", 4) != 4 or "POSITION" not in prim["attributes"]:
                continue
            p = acc(prim["attributes"]["POSITION"])
            idx = acc(prim["indices"]).ravel() if "indices" in prim else np.arange(len(p))
            pts.append(p @ m[:3, :3].T + m[:3, 3])
            tris.append(idx[: len(idx) // 3 * 3].reshape(-1, 3) + base)
            base += len(p)
        if pts:
            out.append((node.get("name", f"node{i}"), np.concatenate(pts), np.concatenate(tris)))
    return out


def _check_engine(engine: str) -> str:
    """"mujoco" or "isaac" ("physx" is accepted for "isaac"), checked to run here; an error otherwise (no fallback)."""
    if engine == "physx":
        engine = "isaac"
    if engine not in ("mujoco", "isaac"):
        raise ValueError(f'engine must be "mujoco" or "isaac", not {engine!r}')
    if engine == "mujoco":
        try:
            import mujoco  # noqa: F401
        except ImportError as e:
            raise ImportError("engine=\"mujoco\" needs MuJoCo: pip install 'generator-jukebox[mujoco]'") from e
    else:
        from . import physx_engine

        if not physx_engine.kit_running():
            raise RuntimeError('engine="isaac" needs Isaac Sim running: run the script with Isaac Sim\'s python '
                               "(SimulationApp started first) or from its Script Editor; outside Isaac use "
                               'engine="mujoco"')
    return engine



def _part_key(body: "Body", part) -> object:
    """A cache key for a part selection: the parts it selects, never the selector's id() or repr. A script's
    throwaway lambda (one per drawer in a loop) is freed after the call and the next one often gets the same address,
    so an id() or repr key handed the second drawer the first drawer's grid, already filled."""
    if part is None or isinstance(part, str):
        return part
    if isinstance(part, (set, frozenset, list, tuple)):
        return ("idx", tuple(sorted(part)))
    if callable(part):
        return ("parts", tuple(i for i, (n, _, _) in enumerate(body.parts) if part(n)))
    return part                                                   # a Region: kept alive in the key itself

class FixedMap:
    """The fixed geometry of a scene: every static body's triangles in the world frame (its colliders, what the
    physics sees), each tagged with its body and part. Helpers ask it for surface samples in a window of the scene
    (an x/z box and a height band): what supports an item there, what stands or hangs around it, whichever body or
    part it belongs to. Built when first asked, and again once a fixed body is added, removed or moved."""

    def __init__(self, bodies: Sequence[Body]):
        import numpy as np

        tris, uid, part, local, self.bodies = [], [], [], [], {}
        for b in bodies:
            if not b.static:
                continue
            if b.colliders is not None:
                pieces = [(k, v, t) for k, v, t in b.colliders]
            else:
                pieces = [(k, p, t) for k, (_, p, t) in enumerate(b.parts)]
            for k, v, t in pieces:
                if not len(t):
                    continue
                w = np.asarray(v, float) @ b.pose[:3, :3].T + b.pose[:3, 3]
                tris.append(w[np.asarray(t)])
                local.append(np.asarray(v, float)[np.asarray(t)])
                self.bodies[b.uid] = b
                uid.append(np.full(len(t), b.uid))
                part.append(np.full(len(t), k))
        self.T = np.concatenate(tris) if tris else np.zeros((0, 3, 3))
        self.uid = np.concatenate(uid) if uid else np.zeros(0, int)
        self.part = np.concatenate(part) if part else np.zeros(0, int)
        self.local = np.concatenate(local) if local else np.zeros((0, 3, 3))   # each triangle in its body's frame
        self.lo, self.hi = (self.T.min(1), self.T.max(1)) if len(self.T) else (np.zeros((0, 3)), np.zeros((0, 3)))

    def tags(self) -> "np.ndarray":
        """Per triangle, one number for its body and part: uid * 4096 + part."""
        return self.uid * 4096 + self.part

    @staticmethod
    def key(bodies: Sequence[Body]):
        """What the map depends on: each fixed body and its pose."""
        return tuple((b.uid, b.pose.tobytes()) for b in bodies if b.static)

    def window(self, x: tuple[float, float], z: tuple[float, float]) -> "np.ndarray":
        """The triangles over the x/z window (in the current helper's frame: the box around it in the scene)."""
        import numpy as np

        f = _FRAME.get()
        if f is not None:
            c = np.array([[x[0], 0, z[0]], [x[1], 0, z[0]], [x[0], 0, z[1]], [x[1], 0, z[1]]]) @ f.inv[:3, :3].T
            c += f.inv[:3, 3]
            x, z = (c[:, 0].min(), c[:, 0].max()), (c[:, 2].min(), c[:, 2].max())
        return (self.hi[:, 0] > x[0]) & (self.lo[:, 0] < x[1]) & (self.hi[:, 2] > z[0]) & (self.lo[:, 2] < z[1])

    def framed(self, m) -> "np.ndarray":
        """The triangles selected by mask `m`, in the current helper's frame (from each body's own geometry)."""
        import numpy as np

        f = _FRAME.get()
        if f is None:
            return self.T[m]
        out, U = np.empty((int(m.sum()), 3, 3)), self.uid[m]
        L = self.local[m]
        for u in np.unique(U):
            P = f.pose(self.bodies[int(u)])
            sel = U == u
            out[sel] = L[sel] @ P[:3, :3].T + P[:3, 3]
        return out

    def samples(self, res: float, x: tuple[float, float], z: tuple[float, float], y: tuple[float, float],
                keep=None, with_tag: bool = False) -> "np.ndarray":
        """Surface samples about `res` apart of the fixed geometry inside the window x * y * z (world, metres).
        `keep`: a boolean mask over the triangles (only those). Triangles taller than the band (a cabinet's side
        wall) are split until they fit it, so a few centimetres of a tall wall cost a few centimetres of samples.
        `with_tag`: a fourth column, the body and part each sample is on (`tags()`)."""
        import numpy as np

        if not y[1] > y[0]:                                            # an empty band holds no sample
            return np.zeros((0, 4 if with_tag else 3))
        # Triangles are split down to the band's height, never below the sampling step: a band thinner than that (a
        # rounding error can make one of zero height) would have them split on every pass, doubling those across it.
        band = max(y[1] - y[0], res)
        m = self.window(x, z) & (self.hi[:, 1] > y[0]) & (self.lo[:, 1] < y[1])
        if keep is not None:
            m &= keep
        T, U = self.framed(m), self.tags()[m]
        for _ in range(24):
            ty = T[:, :, 1]
            k = (ty.max(1) > y[0]) & (ty.min(1) < y[1])
            T, U = T[k], U[k]
            tall = (T[:, :, 1].max(1) - T[:, :, 1].min(1)) > band
            if not tall.any():
                break
            a, b, c = T[tall, 0], T[tall, 1], T[tall, 2]
            ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
            T = np.concatenate([T[~tall], np.stack([a, ab, ca], 1), np.stack([ab, b, bc], 1),
                                np.stack([ca, bc, c], 1), np.stack([ab, bc, ca], 1)])
            U = np.concatenate([U[~tall]] + [U[tall]] * 4)
        if not len(T):
            return np.zeros((0, 4 if with_tag else 3))
        out = []
        for u in (np.unique(U) if with_tag else (None,)):
            sel = U == u if with_tag else np.ones(len(T), bool)
            q = pack.surface_samples(T[sel].reshape(-1, 3), np.arange(sel.sum() * 3).reshape(-1, 3), res)
            out.append(np.c_[q, np.full(len(q), float(u))] if with_tag else q)
        s = np.concatenate(out)
        return s[(s[:, 0] >= x[0]) & (s[:, 0] <= x[1]) & (s[:, 2] >= z[0]) & (s[:, 2] <= z[1])
                 & (s[:, 1] > y[0]) & (s[:, 1] < y[1])]


class Scene:
    def __init__(self, client: "Client", assets: str | os.PathLike[str] = "physicl-assets", res: float = 0.004,
                 seed: int = 0, item_parts: int = 32, fixed_parts: int = 512, name: str | None = None,
                 engine: str = "mujoco"):
        """A scene: fixed things (`add`), objects placed on and in them by the helpers, rested, checked and saved.
        `client`: where objects come from. `assets`: the folder their files are downloaded into and cached in
        (colliders too), shared by every scene run from the same working folder. `seed`: the helpers' own random
        choices (where `scatter` puts things, `pour`'s drop, `settle(shake=)`): the same seed gives the same scene.
        `res`: the grid the helpers place on, metres.
        `engine`: the physics settle() and check() run, "mujoco" (default; pip install 'generator-jukebox[mujoco]')
        or "isaac" (PhysX, inside a running Isaac Sim). Checked here, before anything is downloaded or placed: an
        engine that cannot run raises an error, there is no fallback to the other one.
        `item_parts` / `fixed_parts`: the most colliders a placed item / a fixed holder gets (colliders.py);
        about convex items get one hull, hung items and `colliders="fine"` things keep fine pieces. `name`: the scene's
        name for usage statistics (else the running script); with `seed`, it tells the service which scene and run
        the objects are for, so the same script run again with the same seed counts once."""
        self.engine = _check_engine(engine)
        self.client = client
        client.set_scene(name, seed)
        self.budgets = {"item": item_parts, "fixed": fixed_parts}
        self.assets = Path(assets)
        self.res = res
        self.rng = random.Random(seed)
        self.name, self.seed = name, seed                              # also the root of the ids in scene.json
        self.bodies: list[Body] = []
        self.reports: list[Report] = []
        self._grids: dict[Any, Any] = _FramedDict()
        # What stands on each holder (see _occupy): every height map of a holder is raised by what any helper put
        # there, so helpers see each other's items. {holder.uid: (holder, [[item, x, z, top, low] ...])}
        self._marks: dict[int, tuple[Body, list[list]]] = {}
        self._cells: dict[int, tuple] = {}                             # placed items' footprints (_placed_cells)
        self._poured: dict[int, tuple] = {}                            # poured item -> its holder's name, support, floor, frame
        self._grid_holder: dict[int, Body] = {}                       # id(height map) -> its holder
        self._marks_stale = False                                     # items moved or left since they were noted
        self._fixed: "FixedMap | None" = None                         # every fixed body's geometry (see _fixed_map)
        self._fixed_key: Any = None
        self.timing: dict[str, float] = {}   # seconds per method (profiling)
        self._profiles: dict[Any, list[pack.Profile]] = {}
        self._samples: collections.OrderedDict = collections.OrderedDict()   # mesh samples by content (_mesh_samples)
        self._fetchers: list[_Fetcher] = []                            # items' files fetched ahead (_ahead), innermost last

    # -- things in the scene -------------------------------------------------------------------------------------
    def _name(self, name: str) -> str:
        """A body's name, unique in the scene: the second "tote" is "tote_2". Names are the prim names on the stage
        and the keys of check()'s results, so two bodies cannot share one."""
        used = self.__dict__.setdefault("_names", set())
        key = lambda n: re.sub(r"[^A-Za-z0-9_]", "_", n)               # as to_stage() writes it
        out, k = name, 1
        while key(out) in used:
            k += 1
            out = f"{name}_{k}"
        used.add(key(out))
        return out

    def add(self, instance: "Instance", position=(0.0, 0.0, 0.0), yaw_deg: float = 0.0, name: str | None = None,
            static: bool = True, colliders: str = "auto") -> Body:
        """A registry object things go on or in (a container, an appliance, furniture) at a pose. Its colliders
        are decided now, and every placing policy places against them. `colliders`: "auto" = "fixed", the holder
        shapes (colliders.py), whether it is static or not: what decides them is that things rest on or in it (a tote
        filled, then moved, keeps its inside), not whether it moves; "fine" keeps thin features such as a wire rack's
        wires; "item" gives it an object's shapes (fewer pieces, for something nothing goes in)."""
        if instance.format != "glb":
            raise ValueError("place.Scene works on GLB instances (format='glb')")
        path = instance.download(self.assets)
        body = Body(self._name(name or instance.slug.split("/")[-1]), static, _pose(position, yaw_deg), instance, path,
                    parts=load_parts(path))
        self._set_colliders(body, "fixed" if colliders == "auto" else colliders, instance.hash)
        self.bodies.append(body)
        return body

    def _set_colliders(self, body: Body, role: str, key: str | None) -> None:
        """Decide a body's colliders (cached by file and settings) and log how many."""
        from .colliders import cached

        body.role = role
        body.colliders = cached(body.parts, role, self.budgets.get(role), self.assets, key)
        log.debug("colliders: %s (%s): %d shapes", body.name, role, len(body.colliders))

    def _item_shapes(self, inst: "Instance"):
        """An item's colliders, own frame: [(part, vertices, triangles)], each convex."""
        from .colliders import cached

        key = (inst.hash, "item-shapes")
        if key not in self._profiles:
            self._profiles[key] = cached(load_parts(self._file(inst)), "item", self.budgets.get("item"),
                                         self.assets, inst.hash)
        return self._profiles[key]

    def _file(self, inst: "Instance") -> Path:
        """An item's file: from the helper's fetcher when it is fetching it ahead (_ahead), else downloaded now."""
        for f in reversed(self._fetchers):
            path = f.get(inst)
            if path is not None:
                return path
        return inst.download(self.assets)

    def _item_mesh(self, inst: "Instance"):
        """An item's colliders as one mesh, own frame: what fill, scatter, stack, rows place."""
        from .colliders import as_mesh

        key = (inst.hash, "item-mesh")
        if key not in self._profiles:
            self._profiles[key] = as_mesh(self._item_shapes(inst))
        return self._profiles[key]

    def add_file(self, path: str | os.PathLike[str], position=(0.0, 0.0, 0.0), yaw_deg: float = 0.0,
                 name: str | None = None, up: str = "auto", units: str | float = "auto", static: bool = True) -> Body:
        """A fixed thing from the user's own 3D file (not from the registry): GLB/glTF, USD (usd, usda, usdc, usdz),
        OBJ, STL or PLY. `up`: "y", "z" or "auto" (USD says; glTF is Y up by its spec; OBJ/STL/PLY taken as Y up
        unless given). `units`: "m", "cm", "mm", a scale to metres, or "auto" (USD's metersPerUnit, else metres).
        Its origin goes to `position`, turned `yaw_deg` about the vertical. Every placing policy then works on it;
        parts keep the file's node names, and `part=box(lo, hi)` selects by region where names don't help."""
        import hashlib

        path = Path(path)
        parts, info = load_user_file(path, up, units)
        body = Body(self._name(name or path.stem), static, _pose(position, yaw_deg), path=path, parts=parts, source=info)
        key = hashlib.sha256(path.read_bytes() + repr((up, units)).encode()).hexdigest() if path.is_file() else None
        self._set_colliders(body, "fixed", key)                        # a holder's shapes, static or not (see add())
        self.bodies.append(body)
        return body

    def add_box(self, size, position, name: str = "table") -> Body:
        """A fixed box (a table top, a counter), `position` = its centre."""
        p, t = _box_mesh(size)
        name = self._name(name)
        body = Body(name, True, _pose(position), box=tuple(size), parts=[(name, p, t)])
        self.bodies.append(body)
        return body

    def add_boxes(self, boxes, position=(0.0, 0.0, 0.0), name: str = "tray") -> Body:
        """A fixed object made of boxes, [(size, centre), ...] in its own frame (see `tray_boxes`): a tray, an
        organiser, shelving. Each box is an exact collider in MuJoCo and on the Isaac stage."""
        import numpy as np

        name = self._name(name)
        parts = []
        for k, (size, centre) in enumerate(boxes):
            p, t = _box_mesh(size)
            parts.append((f"{name}_{k}", p + np.asarray(centre, float), t))
        body = Body(name, True, _pose(position), parts=parts, boxes=[(tuple(sz), tuple(c)) for sz, c in boxes])
        self.bodies.append(body)
        return body

    def _place(self, inst: "Instance", R, origin, policy: str, **meta) -> Body:
        import numpy as np

        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = origin
        f = _FRAME.get()
        if f is not None:                                              # placed in the holder's frame
            T = f.inv @ T
        path = self._file(inst)
        n = max(len(self.bodies), getattr(self, "_serial", 0))        # never reused, even after a body is taken out
        self._serial = n + 1
        body = Body(self._name(f"{inst.slug.split('/')[-1]}_{n}"), False, T, inst, path, parts=load_parts(path),
                    meta=dict(policy=policy, **meta))
        # Hung items keep fine shapes (their holes and handles hold the hooks); every other item gets the shapes it
        # was placed with.
        self._set_colliders(body, "hung" if policy == "hang" else "item", inst.hash)
        body.meta.setdefault("placed_at", T.copy())
        self.bodies.append(body)
        return body

    @staticmethod
    def tallest(body: Body, prefix: str) -> list[int]:
        """Index of the tallest part whose name starts with `prefix` (the lower basket of a dishwasher, say)."""
        cands = [(i, p[:, 1].max() - p[:, 1].min()) for i, (n, p, _) in enumerate(body.parts) if n.startswith(prefix)]
        if not cands:
            raise ValueError(f"{body.name}: no part named {prefix}*")
        return [max(cands, key=lambda c: c[1])[0]]

    def _report(self, r: "Report", on: str | None = None) -> "Report":
        """Record a helper's report, and log it: one INFO line per call (holder, placed, skipped, time), notes at
        DEBUG."""
        self.reports.append(r)
        r.on = on
        for b in self.bodies:                       # what this call placed: check() counts what each call kept
            if b.meta.get("policy") and "call" not in b.meta:              # placed items, not freed holders
                b.meta["call"] = len(self.reports) - 1
        log.info("%s%s: placed %d%s%s", r.policy, f" on {on}" if on else "", r.placed,
                 f", skipped {r.skipped}" if r.skipped else "", f" ({r.seconds:.1f} s)" if r.seconds else "")
        for note in r.notes:
            log.debug("  %s", note)
        return r

    def placed(self) -> list[Body]:
        """The movable bodies: every placed item, and the holders freed with `release()`."""
        return [b for b in self.bodies if not b.static]

    def release(self, holders: Iterable[Body]) -> list[Body]:
        """Holders the helpers placed against (a cup filled with letters, a tote, a tray) become movable from now on:
        in the saved scene a robot can push, lift and carry them, and `settle()` and `check()` run with them free.
        The helpers need still holders, so call it after placing; then `settle()` and `check()` again: `check()` also
        tests every released holder (it must not fall, slide or tip over, and the items placed in it must stay in it).

        A released holder keeps the colliders it was placed against and, like a placed item, the mass its USD
        file gives it (the registry computes one per object: a mug 0.2-0.4 kg, a tote 2-3 kg, a pallet 33 kg), or the
        one given when it was requested (`pc.instance(mass=, density=)`). After `to_stage()` the stage is changed at once (its rigid body switched on, with the PhysX settings
        of every movable body); before it, `to_stage()` writes it that way, under `<root>/Released`. Registry objects
        only: a box (`add_box`) or a user's file stays fixed (ValueError). Returns the released holders."""
        homes = {m[0].uid: holder for holder, marks in self._marks.values() for m in marks}
        out = []
        for b in holders:
            if b.meta.get("released"):
                out.append(b)
                continue
            if not b.static:
                raise ValueError(f"release: {b.name} is a placed item, not a fixed holder")
            if b.instance is None or b.box is not None or b.boxes or b.source:
                raise ValueError(f"release: {b.name} is a box or a user's file; only registry objects can be released")
            b.static = False
            b.meta.update(released=True, policy="released", placed_at=b.pose.copy(),
                          contents=sorted(x.name for x in self.bodies if x is not b and
                                          (homes.get(x.uid) is b or x.meta.get("pour_on") == b.name)))
            if getattr(self, "_stage", None) is not None and self._prims.get(b.uid):
                prim = self._stage[0].GetPrimAtPath(self._prims[b.uid])
                _set_mass(_free_prim(prim), b, self._stage_call["density"], kept=prim)
            out.append(b)
            log.debug("release: %s (%d items in it)", b.name, len(b.meta["contents"]))
        log.info("release: %d holders movable from now on%s", len(out),
                 " (on the stage)" if getattr(self, "_stage", None) is not None else "")
        return out

    # -- shared geometry -----------------------------------------------------------------------------------------
    @staticmethod
    def _need_yaw(helper: str, holder: Body, step: float = 0) -> None:
        """Refuse a tilted holder (turned about a horizontal axis): helpers work on a level holder. A turn about the
        vertical is none in the holder's own frame, where every helper works (_in_frame)."""
        P = _framed_pose(holder)
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(P[1, 1])))))
        if tilt > 0.1:
            raise ValueError(f"{helper}: {holder.name} is tilted {tilt:.0f} degrees; {helper}() works on a level "
                             "holder (turned any way about the vertical)")

    def _keep(self, key, grid, holder: Body):
        """Cache a height map of a holder, raised by what already stands on that holder."""
        self._grids[key] = grid
        if id(grid) not in self._grid_holder:
            self._grid_holder[id(grid)] = holder
            for mark in self._marks.get(holder.uid, (None, ()))[1]:
                self._raise(grid, mark)
        return grid

    def _raise(self, grid, mark) -> None:
        """Raise a height map where a noted item stands, cell by cell, where the item is on what this map sees: where
        its underside is well above the map's own surface it stands on something else (the shelf or the bin above),
        or overhangs, and the map is left as it is there."""
        import numpy as np

        if not hasattr(grid, "surface"):
            return
        body, x, z, top, bot = mark
        if x is None:                                                 # noted without its footprint: from its shapes
            pts, tris = body.mesh()
            sm = pack.surface_samples(pts, tris, self.res) if len(tris) else pts
            if not len(sm):
                return
            ci, cj = np.floor(sm[:, 0] / self.res).astype(np.int64), np.floor(sm[:, 2] / self.res).astype(np.int64)
            cells, inv = np.unique(np.stack([ci, cj], 1), axis=0, return_inverse=True)
            inv = inv.ravel()
            top, bot = np.full(len(cells), -np.inf), np.full(len(cells), np.inf)
            np.maximum.at(top, inv, sm[:, 1])
            np.minimum.at(bot, inv, sm[:, 1])
            x, z = (cells[:, 0] + 0.5) * self.res, (cells[:, 1] + 0.5) * self.res
            mark[1:] = [x, z, top, bot]
        i = np.floor((x - grid.x0) / grid.res).astype(int)
        j = np.floor((z - grid.z0) / grid.res).astype(int)
        ok = (i >= 0) & (j >= 0) & (i < grid.nx) & (j < grid.nz)
        if not ok.any():
            return
        i, j, top, bot = i[ok], j[ok], top[ok], bot[ok]
        under = grid.surface[j, i]
        # On what this map sees there: its underside near the surface (not on the shelf above), its top above it
        # (not an item of the bin below, under this map's floor).
        on = (bot <= under + 0.03) & (top > under)
        if on.any():
            on |= np.isneginf(under)                                  # and, standing on it, over its gaps (deck boards)
            # and where it overhangs this map's surface (a jar half on a lying carton, half over the floor): the map
            # holds one height per cell, so the space under the overhang is closed; left open, a later item is put
            # there, through the overhang (18 Dec 2026: bananas started 5 cm inside jars in a grocery tote)
            on |= top > under
        np.maximum.at(grid.surface, (j[on], i[on]), top[on])

    def _occupy(self, holder: Body, body: Body, grid=None, spot=None) -> None:
        """Note that `body` now stands on `holder`, and raise every height map of that holder under it (the map the
        helper is working on, and those of other helpers, parts and regions). With `grid` and `spot`, the footprint
        is the helper's own (the item's profile where it was put); otherwise it is taken from the item's shapes."""
        import numpy as np

        if spot is not None:
            p = spot["profile"]
            mark = [body, grid.x0 + (spot["I"] + p.ci + 0.5) * grid.res, grid.z0 + (spot["J"] + p.cj + 0.5) * grid.res,
                    spot["rest"] + np.asarray(p.top, float), spot["rest"] + np.asarray(p.bot, float)]
        else:
            mark = [body, None, None, None, None]
        self._marks.setdefault(holder.uid, (holder, []))[1].append(mark)
        for g in {id(g): g for g in self._grids.values() if self._grid_holder.get(id(g)) is holder}.values():
            self._raise(g, mark)

    def _sync(self) -> None:
        """Before a helper reads a height map: if noted items moved (settle) or left (check(remove=True)), the maps
        are dropped and built again from the items as they are now."""
        if not self._marks_stale:
            return
        self._marks_stale = False
        here = {b.uid for b in self.bodies}
        for h, (holder, marks) in list(self._marks.items()):
            if holder.uid not in here:
                del self._marks[h]
                continue
            marks[:] = [[m[0], None, None, None, None] for m in marks if m[0].uid in here]
        for k in [k for k, v in dict.items(self._grids) if hasattr(v, "surface")]:
            dict.__delitem__(self._grids, k)
        self._grid_holder.clear()

    def _fixed_map(self) -> FixedMap:
        """The scene's fixed geometry (see FixedMap), built again when a fixed body was added, removed or moved."""
        key = FixedMap.key(self.bodies)
        if self._fixed is None or self._fixed_key != key:
            self._fixed, self._fixed_key = FixedMap(self.bodies), key
        return self._fixed

    def _placed_cells(self, body: Body):
        """A placed item's footprint as the scene's map sees it: per cell of the placing grid it covers (world x, z of
        the cell's centre), the item's lowest and highest point there. Kept until the item moves."""
        import numpy as np

        fk = _frame_key()
        slot = body.uid if fk is None else (body.uid, fk)
        key = (body.uid, body.pose.tobytes(), fk)
        if self._cells.get(slot, (None,))[0] != key:
            pts, tris = body.mesh()
            sm = pack.surface_samples(pts, tris, self.res) if len(tris) else pts
            if not len(sm):
                cells = (np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0))
            else:
                ci, cj = np.floor(sm[:, 0] / self.res).astype(np.int64), np.floor(sm[:, 2] / self.res).astype(np.int64)
                u, inv = np.unique(np.stack([ci, cj], 1), axis=0, return_inverse=True)
                inv = inv.ravel()
                top, bot = np.full(len(u), -np.inf), np.full(len(u), np.inf)
                np.maximum.at(top, inv, sm[:, 1])
                np.minimum.at(bot, inv, sm[:, 1])
                cells = ((u[:, 0] + 0.5) * self.res, (u[:, 1] + 0.5) * self.res, bot, top)
            self._cells[slot] = (key, cells)
        return self._cells[slot][1]

    def _fixed_columns(self, r: float, x0: float, z0: float, floor, upto: float, keep=None, rise: float = 0.003,
                       cut=None):
        """The scene's fixed geometry over a window of cells (corner x0, z0, `floor` the support's height per cell):
        per cell, the lowest fixed thing above the support (`ceil`) and the top of a fixed thing that stands on or
        through the support there (`solid`: a riser, a box set on a table, a wall; -inf elsewhere), the cell being
        full from the support up to it. Inside and outside are told by counting a body's surfaces from above, as a
        ray coming down would: in, out, in... so a closed box is solid and the space under a shelf is free.
        `keep`: a mask over the map's triangles (the others left out: a container's own walls). `rise`: what stands
        on the support no higher than this above it (a roller poking through a tote's floor) is in `solid` only, not
        a ceiling. `cut` = (body uid, its inverse pose, a box() region): that body's samples inside the box are left
        out (the region fill() packs, whatever the size of the triangles it is cut from)."""
        import numpy as np

        nz, nx = floor.shape
        ceil, solid = np.full((nz, nx), np.inf), np.full((nz, nx), -np.inf)
        fin = np.isfinite(floor)
        if not fin.any():
            return ceil, solid
        lowest = float(floor[fin].min())
        fm = self._fixed_map()
        s = fm.samples(r, (x0, x0 + nx * r), (z0, z0 + nz * r), (lowest - 0.01, upto), keep=keep, with_tag=True)
        if cut is not None and len(s):
            uid, inv, box_ = cut
            own = (s[:, 3].astype(np.int64) // 4096) == uid
            q = s[own, :3] @ inv[:3, :3].T + inv[:3, 3]
            drop = np.zeros(len(s), bool)
            drop[own] = np.all((q >= np.asarray(box_.lo) - 1e-6) & (q <= np.asarray(box_.hi) + 1e-6), axis=1)
            s = s[~drop]
        if not len(s):
            return ceil, solid
        i, j = np.floor((s[:, 0] - x0) / r).astype(int), np.floor((s[:, 2] - z0) / r).astype(int)
        ok = (i >= 0) & (j >= 0) & (i < nx) & (j < nz)
        i, j, y, u = i[ok], j[ok], s[ok, 1], s[ok, 3]
        f = floor[j, i]
        keep = y > f - 0.01
        i, j, y, u, f = i[keep], j[keep], y[keep], u[keep], f[keep]
        # One column per (cell, body), its samples from the top down, grouped into surfaces (gaps over 1.5 cells).
        order = np.lexsort((-y, u, i, j))
        i, j, y, u, f = i[order], j[order], y[order], u[order], f[order]
        col = np.r_[True, (j[1:] != j[:-1]) | (i[1:] != i[:-1]) | (u[1:] != u[:-1])]
        new = col | np.r_[True, (y[:-1] - y[1:]) > 1.5 * r]
        sid = np.cumsum(new) - 1                                        # surface id
        hi, lo = y[new], np.minimum.reduceat(y, np.nonzero(new)[0])     # each surface's top and bottom
        sj, si, sf = j[new], i[new], f[new]
        k = np.cumsum(new)[np.nonzero(new)[0]] - 1
        first = np.cumsum(col)[np.nonzero(new)[0]]                       # the column each surface is in
        rank = np.arange(len(hi)) - np.r_[0, np.nonzero(np.diff(first))[0] + 1].repeat(np.diff(np.r_[0, np.nonzero(
            np.diff(first))[0] + 1, len(hi)]))                          # its rank in the column, from the top
        last = np.r_[first[1:] != first[:-1], True]                     # the lowest surface of its column
        # A surface at an even rank enters the body; the solid runs down to the next surface's bottom, or, for a top
        # face with nothing under it, past the window's bottom (a body standing on or through the support).
        nxt_lo = np.r_[lo[1:], -np.inf]
        enter = rank % 2 == 0
        flat = (hi - lo) <= 0.5 * r                                     # a top face; taller is a side face's slice
        # A lone top face stands on the support only if its part reaches down to it (a riser, rollers through a
        # floor); otherwise it is a thin plate overhead (a glass shelf, a crisper's cover).
        m = fm.window((x0, x0 + nx * r), (z0, z0 + nz * r))
        tg, inv = np.unique(fm.tags()[m], return_inverse=True)
        low = np.full(len(tg), np.inf)
        np.minimum.at(low, inv, fm.lo[m, 1])
        k_ = np.clip(np.searchsorted(tg, u[new].astype(np.int64)), 0, max(len(tg) - 1, 0))
        reaches = (len(tg) > 0) & (low[k_] <= sf + 0.003) if len(tg) else np.zeros(len(hi), bool)
        bot = np.where(enter & ~last, nxt_lo, np.where(enter & flat & reaches, -np.inf, lo))
        top = hi
        above = top > sf + 0.003                                        # not the support's own face
        on = above & (bot <= sf + 0.003)                                # stands on (or through) the support
        np.maximum.at(solid, (sj[on], si[on]), top[on])
        blk = on & (top > sf + rise)
        np.minimum.at(ceil, (sj[blk], si[blk]), sf[blk] + 0.003)
        over = above & ~on
        np.minimum.at(ceil, (sj[over], si[over]), bot[over])
        return ceil, solid

    def _free_above(self, grid, i0: int, i1: int, j0: int, j1: int, upto: float, skip=frozenset()):
        """The scene's map over cells [j0:j1, i0:i1] of a support's grid: for each cell, the height of the lowest
        thing above the support there (its `top` + 3 mm), from every fixed body (the holder's own walls and other
        parts included) and every object already placed, on any holder; infinite where nothing is, up to `upto`.
        An item fits on a cell where it ends below that height: what stands there is at the support's height, what
        hangs over it (a shelf, a bar, a box on a stand) higher up. `skip`: uids of placed objects left out (the
        helper's own load, which it builds on itself)."""
        import numpy as np

        self._sync()
        ceil = np.full((j1 - j0, i1 - i0), np.inf)
        floor = grid.top[j0:j1, i0:i1]
        floor = np.where(np.isfinite(floor), floor, -np.inf)
        if not ceil.size:
            return ceil
        r = grid.res
        x = (grid.x0 + i0 * r, grid.x0 + i1 * r)
        z = (grid.z0 + j0 * r, grid.z0 + j1 * r)
        lowest = float(floor[np.isfinite(floor)].min()) if np.isfinite(floor).any() else -np.inf

        def cells(px, pz):
            i, j = np.floor((px - x[0]) / r).astype(int), np.floor((pz - z[0]) / r).astype(int)
            return i, j, (i >= 0) & (j >= 0) & (i < ceil.shape[1]) & (j < ceil.shape[0])

        fixed, _ = self._fixed_columns(r, x[0], z[0], floor, upto)
        ceil = np.minimum(ceil, fixed)
        for b in self.bodies:
            if b.static or b.uid in skip:
                continue
            cx, cz, bot, top = self._placed_cells(b)
            i, j, ok = cells(cx, cz)
            i, j, bot, top = i[ok], j[ok], bot[ok], top[ok]
            if not len(i):
                continue
            f = floor[j, i]
            over = top > f + 0.003                                      # not below the support (the bin under it)
            # Standing on the support, its cells are full from the support up; over it, free up to its underside.
            np.minimum.at(ceil, (j[over], i[over]), np.maximum(bot[over], f[over] + 0.003))
        return ceil

    def _rest_in_column(self, grid, prof: pack.Profile, I: int, J: int):
        """Where an item set down at cell (I, J) of a support's grid comes to rest, from the scene's map: on the
        support, lifted onto whatever is in its way there (fixed geometry, objects already placed, on any holder),
        the way a hand lowers it onto a stack. (rest, None), or (None, why) when it is off the support or
        something overhead is in the way."""
        import numpy as np

        if I < 0 or J < 0 or I + prof.grid.nx > grid.nx or J + prof.grid.nz > grid.nz:
            return None, "not all on the surface"
        under = grid.top[J + prof.cj, I + prof.ci]
        if not np.isfinite(under).any():
            return None, "not on the surface"
        under = np.where(np.isfinite(under), under, -np.inf)
        rest = float(np.max(under - prof.bot))
        nz, nx = prof.grid.nz, prof.grid.nx
        pb, pt, fl = (np.full((nz, nx), np.nan) for _ in range(3))
        pb[prof.cj, prof.ci], pt[prof.cj, prof.ci], fl[prof.cj, prof.ci] = prof.bot, prof.top, under
        r = grid.res
        x, z = (grid.x0 + I * r, grid.x0 + (I + nx) * r), (grid.z0 + J * r, grid.z0 + (J + nz) * r)
        lo_y = float(np.min(under[np.isfinite(under)])) + 0.003
        obs = []                                                       # (j, i, bottom, top) in the item's cells
        floor = np.where(np.isfinite(fl), fl, -np.inf)
        floor[np.isnan(fl)] = -np.inf
        sm = self._fixed_map().samples(r, x, z, (lo_y, rest + prof.height + 3.0))
        if len(sm):                                                    # fixed faces, as points
            i, j = np.floor((sm[:, 0] - x[0]) / r).astype(int), np.floor((sm[:, 2] - z[0]) / r).astype(int)
            ok = (i >= 0) & (j >= 0) & (i < nx) & (j < nz)
            obs.append((j[ok], i[ok], sm[ok, 1], sm[ok, 1], np.full(ok.sum(), -1)))
        _, solid = self._fixed_columns(r, x[0], z[0], floor, rest + prof.height + 3.0)
        jj, ii = np.nonzero(np.isfinite(solid))                        # closed things standing there: full columns
        if len(jj):
            obs.append((jj, ii, floor[jj, ii], solid[jj, ii], np.full(len(jj), -2)))
        for b in self.bodies:
            if b.static:
                continue
            cx, cz, bot, top = self._placed_cells(b)
            i, j = np.floor((cx - x[0]) / r).astype(int), np.floor((cz - z[0]) / r).astype(int)
            ok = (i >= 0) & (j >= 0) & (i < nx) & (j < nz)
            if ok.any():
                obs.append((j[ok], i[ok], bot[ok], top[ok], np.full(ok.sum(), b.uid)))
        if not obs:
            return rest, None
        j, i, ob, ot, who = (np.concatenate(v) for v in zip(*obs))
        m = np.isfinite(pb[j, i]) & ~(ot <= np.nan_to_num(fl[j, i], nan=-np.inf, neginf=-np.inf) + 0.003)
        j, i, ob, ot, who = j[m], i[m], ob[m], ot[m], who[m]           # in the item's cells, above the support
        for _ in range(64):
            lo, hi = rest + pb[j, i], rest + pt[j, i]
            hit = (ot > lo + 1e-4) & (ob < hi - 1e-4)
            if not hit.any():
                return rest, None
            lift = ot[hit] - (rest + pb[j, i][hit])                    # to rest on it
            push = (rest + pt[j, i][hit]) - ob[hit]                     # to stay under it
            # Over it: a fixed thing (a shelf, a bar) starting above the item's bottom, nearer the item's top than
            # its bottom. What starts at or under the item's bottom is under it (a book it goes on), and objects
            # already placed always are: the item goes on them, however their sheets curl.
            if ((who[hit] < 0) & (ob[hit] > rest + pb[j, i][hit] + 0.002) & (push < lift)).any():
                return None, "something overhead is in the way"
            rest = float(np.max(ot[hit] - pb[j, i][hit]))
        return None, "no rest found"

    def _level_grid(self, body: Body, part, level: dict):
        """One level of a holder (a dict from shelves()) as a container grid, from its supports (_supports): per cell
        of the level's extent, its surface (where objects rest: a tilted deck cell by cell); blocked where the holder
        stands higher within the level's room (a divider, a crate's wall, a post); open between its supports where
        they are near (slats, wires: an object spans them); blocked elsewhere. Its height limit per cell is the
        underside of what is over it (the next shelf, a bar), its rim the level's clear height."""
        import numpy as np

        y, rise = float(level["y"]), float(level.get("rise", 0.0))
        clear = float(level["clear"])
        key = (body.uid, _part_key(body, part), "level", round(y, 4), round(rise, 4), tuple(np.round(level["x"], 4)),
               tuple(np.round(level["z"], 4)), round(clear, 4) if math.isfinite(clear) else None, body.pose.tobytes())
        if key in self._grids:
            return self._grids[key]
        sup = self._supports(body, part)
        r = sup.res
        i0, i1 = int(math.floor((level["x"][0] - sup.x0) / r)), int(math.ceil((level["x"][1] - sup.x0) / r))
        j0, j1 = int(math.floor((level["z"][0] - sup.z0) / r)), int(math.ceil((level["z"][1] - sup.z0) / r))
        nx, nz = max(1, i1 - i0), max(1, j1 - j0)
        lo, hi = y - 0.01, y + rise + 0.01                             # the level's band
        room = y + rise + (clear if math.isfinite(clear) else 10.0) - 0.005
        inb = (sup.i >= i0) & (sup.i < i1) & (sup.j >= j0) & (sup.j < j1)
        surface = np.full((nz, nx), -np.inf)
        under = np.full((nz, nx), np.inf)
        on = inb & (sup.y >= lo) & (sup.y <= hi)
        jj, ii = sup.j[on] - j0, sup.i[on] - i0
        order = np.argsort(sup.y[on])                                  # the highest support in the band wins
        surface[jj[order], ii[order]] = sup.y[on][order]
        under[jj[order], ii[order]] = (sup.y + sup.clear)[on][order]
        have = np.isfinite(surface)
        walltop = np.full((nz, nx), -np.inf)
        # The holder higher within the room, rising from this level: a wall or a divider. Not the next level itself,
        # seen through a gap in this one (between the planks of a crate's floor): it is at the room's top.
        up = inb & (sup.y > hi) & (sup.y < room - pack.MIN_OPEN)
        np.maximum.at(walltop, (sup.j[up] - j0, sup.i[up] - i0), sup.y[up])
        blocked = np.isfinite(walltop) & ~have
        k = max(1, int(math.ceil(0.03 / r)))                           # gaps up to about 6 cm are spanned
        near = pack._disk_filter(pack._disk_filter(have, k, np.maximum), k, np.minimum) | have
        top = np.where(blocked, walltop, np.where(have, surface, -np.inf))   # the heights: floor, walls, gaps
        surface[~near | blocked] = np.inf
        outside = np.isposinf(surface) | np.isnan(surface)             # a spanned gap (-inf) is inside
        surface[outside] = np.inf
        g = pack.ContainerGrid(sup.x0 + i0 * r, sup.z0 + j0 * r, nx, nz, r, top, top.copy(), surface,
                               outside, room + 0.005, y, int((~outside).sum()), np.where(outside, np.inf, under))
        log.debug("level grid: %s y %.3f%s: %d cells to rest on, %d spanned, %d blocked", body.name, y,
                  f" (rise {rise:.3f})" if rise else "", int(have.sum()), int((near & ~have & ~blocked).sum()),
                  int(blocked.sum()))
        self._keep(key, g, body)
        return g

    def _grid(self, body: Body, part=None, height_limit: float | None = None, level: dict | None = None):
        """The holder as a container grid: its top layer (the default), or one `level` from shelves() (_level_grid),
        both read from its layers (_supports)."""
        self._sync()
        level = self._one_level(body, level)
        if level is not None:
            g = self._level_grid(body, part, level)
            if height_limit is not None and height_limit < g.rim:
                import dataclasses

                g = dataclasses.replace(g, rim=height_limit)
                self._keep(("level-limit", id(g)), g, body)
            return g
        key = (body.uid, _part_key(body, part), height_limit)
        if key not in self._grids:
            g = pack.container_grid(*body.mesh(part), self.res, supports=self._supports(body, part))
            if height_limit is not None:
                # An open support (a pallet, a table): objects rest on whatever geometry is under them and may span
                # its gaps (between deck boards); only the cells outside its footprint are blocked.
                import numpy as np

                g.rim = height_limit
                g.surface = g.top.copy()
                g.outside[:] = False
            self._keep(key, g, body)
        return self._grids[key]

    @staticmethod
    def _part_indices(body: Body, part) -> list[int]:
        """The indices in body.parts that `part` selects (a name prefix, a predicate, indices, or a box() region:
        the parts with a piece of a triangle inside it)."""
        import numpy as np

        if isinstance(part, (set, frozenset, list, tuple)):
            return list(part)
        if isinstance(part, Region):
            return [i for i, (_, p, t) in enumerate(body.parts) if len(t) and part.touches(p, t)]
        return [i for i, (n, _, _) in enumerate(body.parts) if part is None or (part(n) if callable(part) else n.startswith(part))]

    def _item(self, inst: "Instance", turns: int = 4, turn: float = 0.0):
        key = inst.hash if not turn and turns == 4 else (inst.hash, "poses", turns, round(turn, 3))
        if key not in self._profiles:
            pts, tris = self._item_mesh(inst)
            self._profiles[key] = pack.item_profiles(pts, tris, self.res, turns, turn)
        return self._profiles[key]

    @staticmethod
    def _holder_turn(holder: Body) -> float:
        """How far a holder is turned off the scene's axes, in degrees (-45 to 45; 0 for a multiple of 90 degrees):
        what fill() adds to each item's turn, so items stand square to its walls."""
        P = _framed_pose(holder)                                       # 0 in the holder's own frame
        yaw = math.degrees(math.atan2(P[0, 2], P[2, 2]))
        off = (yaw + 45.0) % 90.0 - 45.0
        return 0.0 if abs(off) < 0.5 else off

    def _upright(self, inst: "Instance", yaws: int = 1, turn: float = 0.0) -> list[pack.Profile]:
        """Profiles of the item standing as made (the registry's packaging and tableware stand upright), turned
        about the vertical `yaws` times, starting `turn` degrees from as made; the packer's poses would lay a tall
        can on its side."""
        import numpy as np

        turn = float(turn) % 360.0
        key = (inst.hash, "upright", yaws) if turn == 0 else (inst.hash, "upright", yaws, round(turn, 3))
        if key not in self._profiles:
            pts, tris = self._item_mesh(inst)
            samples = pack.surface_samples(pts, tris, self.res)
            out = []
            for k in range(yaws):
                a = 2 * math.pi * k / yaws + math.radians(turn)
                rot = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
                g = pack.rasterize(samples, self.res, rot)
                cj, ci = np.nonzero(np.isfinite(g.top))
                out.append(pack.Profile(g, rot, ci, cj, g.bot[cj, ci], g.top[cj, ci], float(g.top[cj, ci].max()),
                                        float(g.bot[cj, ci].min())))
            self._profiles[key] = out
        return self._profiles[key]

    def _oriented(self, inst: "Instance", how: str, yaws: int = 4, turn: float = 0.0) -> list[pack.Profile]:
        """Profiles in a fixed orientation, turned about the vertical `yaws` times: "upside-down" (rim down, a glass
        on a dishwasher rack), "standing" (the object's longest axis vertical, cutlery in a basket) or "flat" (its
        shortest axis vertical, lying on its largest face: a book, a flat box)."""
        import numpy as np

        key = (inst.hash, how, yaws) if not turn else (inst.hash, how, yaws, round(turn, 3))
        if key not in self._profiles:
            pts, tris = self._item_mesh(inst)
            samples = pack.surface_samples(pts, tris, self.res)
            if how == "upside-down":
                base = np.diag([1.0, -1.0, -1.0])                         # 180 degrees about X
            elif how in ("standing", "flat"):
                size = pts.max(0) - pts.min(0)
                axis = int(np.argmax(size) if how == "standing" else np.argmin(size))
                base = (np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float) if axis == 0 else      # x -> y
                        np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float) if axis == 2 else np.eye(3))  # z -> y
            else:
                raise ValueError(f"unknown orientation {how!r}")
            out = []
            for k in range(yaws):
                a = 2 * math.pi * k / yaws + math.radians(turn)
                ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
                rot = ry @ base
                g = pack.rasterize(samples, self.res, rot)
                cj, ci = np.nonzero(np.isfinite(g.top))
                out.append(pack.Profile(g, rot, ci, cj, g.bot[cj, ci], g.top[cj, ci], float(g.top[cj, ci].max()),
                                        float(g.bot[cj, ci].min())))
            self._profiles[key] = out
        return self._profiles[key]

    @staticmethod
    def _rest_at(grid, prof: pack.Profile, I: int, J: int):
        """Rest height of an item's origin with its profile's grid corner at cell (I, J), or None if blocked."""
        import numpy as np

        if I < 0 or J < 0 or I + prof.grid.nx > grid.nx or J + prof.grid.nz > grid.nz:
            return None
        s = grid.surface[J + prof.cj, I + prof.ci]
        if np.isposinf(s).any() or np.isneginf(s).all():
            return None
        return float(np.max(s - prof.bot))

    def _origin(self, grid, prof, I, J, rest):
        return (grid.x0 + I * grid.res - prof.grid.x0, rest, grid.z0 + J * grid.res - prof.grid.z0)

    # -- policies ------------------------------------------------------------------------------------------------
    @_in_frame
    def fill(self, container: Body, items: Iterable["Instance"], part=None, max_items: int | None = None,
             height_limit: float | None = None, turns: int = 4, stop_after_misses: int | None = None,
             min_support: float = 0.0, region: dict | None = None, rotations: str | None = None,
             inset: float = 0.0, heap: str | float = "piled", arrange: str = "neat", level="all",
             spread: str = "area", _left: list | None = None) -> Report:
        """Pack items into a container (or one of its parts): each where its middle rests lowest, nearer the wall
        among equals; items that don't fit are skipped. `level`: which levels of the holder (from `shelves()`: a shelf,
        a tier of a rack, a tilted deck, the top): "all" (the default: its top layer and every level under it with
        room, a table's lower shelf, a rack's tiers), "top" (the top layer only), "bottom", a position (0 the lowest,
        -1 the top), a level from `shelves()`, a list of either, or a rule on a level (`lambda s: s["y"] < 1.0`). On a
        level, items stay under what is over it, held in by its walls and dividers, spanning its gaps (slats, wires),
        resting at its own height cell by cell (a tilted deck). On several, `spread` shares the items: "area" (in
        proportion to each level's floor, what does not fit one passed on to the next) or "in turn" (the lowest level
        first, what does not fit passed up); the report says what went on each. With `part` or `region` the call
        is aimed already: its top layer, unless `level` names levels. `height_limit` (world y) replaces the rim, for open
        supports such as a pallet. `min_support`: share of each footprint that must rest on something (0.4 for
        boxes on a pallet: no box on a corner). `region`: one compartment from `compartments()`, the rest of the
        container blocked, heaped up to a level top over the highest point of its own floor (the back of a raked
        bin), or its lowest wall where that is higher. `heap` (with `region`) sets that top: "neat" (1 item height
        over it), "piled" (1.5), "overpiled" (3), or a number of item heights; ask for more items than it holds and
        let `check(remove=True)` take away what does not stay (`height_limit` sets another top). `rotations`: "upside-down" (glasses and cups on a rack), "standing" (long axis up:
        cutlery in a basket) or "flat" (shortest axis up, on its largest face: books, flat boxes; with `min_support`
        0.4, a flat item that finds no room on the floor rests on the ones there) instead of the packer's own poses.
        `inset` (with `height_limit`, an open support such as a wire rack): keep objects that far inside the
        support's outline. `arrange`: "neat" (packed as a person packs: each item standing as it was made, a bottle
        or a carton upright, another pose only where that one does not fit; with no `height_limit` or `region`, a
        tall item may stand out of the top with 60% of it inside, under whatever is overhead) or "heap" (each item in whichever pose rests lowest, inside the rim: a poured
        look, a bin to pick from). Items keep clear of the rest of the scene: the
        holder's other parts when `part` selects some (a dispenser's magazine over its discharged pallet), every other
        fixed thing (a shelf overhead, rollers poking through the floor) and objects other helpers placed, on any
        holder (items rest on what stands in the container, stay under what is over it). Several calls fill the same
        container further. Where several spots or poses are equally good (which corner or wall first, which way round),
        the scene's seed picks one: the same seed, the same arrangement; another seed, another one."""
        if spread not in ("area", "in turn"):
            raise ValueError(f"spread: 'area' or 'in turn', not {spread!r}")
        if region is not None and region.get("level") is not None:    # a compartment of one level: that level
            if level is None or level == "all":
                level = region["level"]
            elif (isinstance(level, (list, tuple)) or callable(level)
                  or _level_key(self._one_level(container, level)) != _level_key(region["level"])):
                raise ValueError(f"fill: region= is a compartment of another level of {container.name} than level=")
        targets = self._fill_targets(container, level, part, region)
        if isinstance(targets, list):                                  # several levels (each a call of its own in
            import time as _time                                       # scene.reports)

            items = list(items)
            weights = [self._target_area(container, part, t) for t in targets]
            if spread == "area" and sum(weights) > 0:                  # the items shared by floor area
                cuts, acc = [], 0.0
                for w in weights:
                    acc += w
                    cuts.append(round(len(items) * acc / sum(weights)))
                shares = [items[a:b] for a, b in zip([0] + cuts[:-1], cuts)]
            else:
                shares = [items] + [[] for _ in targets[1:]]
            left, total, notes, t0 = [], 0, [], _time.time()
            for k, (t, share) in enumerate(zip(targets, shares)):
                todo = left + share
                if not todo or (max_items is not None and total >= max_items):
                    left = todo
                    continue
                nxt: list = []
                r = self.fill(container, todo, part, None if max_items is None else max_items - total, height_limit,
                              turns, stop_after_misses, min_support, None, rotations, inset, heap, arrange,
                              "top" if t is None else t, spread, nxt)
                total += r.placed
                where_ = "top layer" if t is None else f"y {t['y']:.2f}"
                notes += [f"level {k + 1} ({where_}): placed {r.placed}"] + r.notes
                left = nxt
            r = Report("fill", total, len(left), notes, seconds=_time.time() - t0, on=container.name)
            if _left is not None:
                _left.extend(left)
            return r
        level = targets
        limit = height_limit
        if region is not None and limit is None:
            items = list(items)
            limit = self._region_level(container, part, region, items, heap)
        grid = self._grid(container, part, limit, level)
        if level is not None:
            limit = grid.rim
        if region is not None:
            grid = self._region_grid(container, part, limit, region)
        bin_grid = grid                                               # the bin itself, before `inset` narrows it
        if inset > 0:
            import numpy as np

            k = int(math.ceil(inset / grid.res))
            key = (id(grid), "inset", k)
            if key not in self._grids:
                surf = grid.surface.copy()
                surf[:k, :] = surf[-k:, :] = np.inf
                surf[:, :k] = surf[:, -k:] = np.inf
                self._keep(key, pack.ContainerGrid(grid.x0, grid.z0, grid.nx, grid.nz, grid.res, grid.top, grid.bot,
                                                   surf, grid.outside, grid.rim, grid.floor, grid.inside,
                                                   grid.own_ceiling), container)
            grid = self._grids[key]
        import numpy as np

        # The bin these items go in, noted on each for check(): its inside cells and its own floor under them, in
        # the world as the holder stands now (check() follows the holder if it is released and moves). Gaps in its
        # floor up to about 6 cm (between slats, the wires of a rack) are part of it.
        k = int(math.ceil(0.03 / bin_grid.res))
        cells = np.isfinite(bin_grid.surface)
        cells = pack._disk_filter(pack._disk_filter(cells, k, np.maximum), k, np.minimum) | cells
        f_ = _FRAME.get()
        home = dict(holder=container.uid, pose=container.pose.copy(), frame=None if f_ is None else f_.F.copy(),
                    x0=bin_grid.x0, z0=bin_grid.z0,
                    res=bin_grid.res, inside=cells, top=bin_grid.top, floor=bin_grid.floor)
        grid, ceiling = self._container_map(grid, container, part)    # what stands in it, what is over it
        step = max(1, round(0.004 / self.res))
        inside = int(np.isfinite(grid.surface).sum())
        area, foot = inside * grid.res ** 2, grid.nx * grid.nz * grid.res ** 2
        where = container.name + (" (part)" if part is not None else "") + (
            f" (level y {level['y']:.2f})" if level is not None else "")
        log.debug("fill: %s: inside %d cm2 of a %d cm2 footprint, floor at y %.3f, rim at %.3f%s", where,
                  round(area * 1e4), round(foot * 1e4), grid.floor, grid.rim,
                  ", a shelf or part above" if ceiling is not None else "")
        if area < 0.25 * foot:
            log.debug("fill: %s: the inside is %d%% of the footprint: a side open (a door bin's back is the door)? "
                      "fill() packs between walls: line items up on an open-sided support with shelves() and rows(); "
                      "or a container mostly outside the part selected", where,
                      round(100 * area / foot) if foot else 0)
        if arrange not in ("neat", "heap"):
            raise ValueError(f"arrange: 'neat' or 'heap', not {arrange!r}")
        neat = arrange == "neat"
        turn = self._holder_turn(container)                            # items squared to a turned holder's walls
        placed = skipped = misses = 0
        if getattr(grid, "empty", None) is None:                     # the container as it was before any fill()
            grid.empty = grid.surface.copy()
        reasons: dict[str, int] = {}
        items = list(items)
        for n_, inst in enumerate(items):
            if max_items is not None and placed >= max_items or (stop_after_misses and misses >= stop_after_misses):
                if _left is not None:
                    _left.extend(items[n_:])
                break
            profs = self._oriented(inst, rotations, turn=turn) if rotations else self._item(inst, turns, turn)
            why: dict = {}
            spot = pack.best_spot(grid, profs, 0.005, step, min_support, ceiling, why=why, neat=neat and not rotations,
                                  above_rim=neat and limit is None, rng=self.rng, turn=turn)
            if spot is None:
                skipped += 1
                misses += 1
                reason = why.get("reason", "no spot")
                if reason == "too tall for the rim" and limit is not None and height_limit is None:
                    reason = "over the compartment's level top (height_limit= sets another)"
                elif reason == "too tall for the rim" and height_limit is None:
                    reason += " (a shallow holder, an egg tray: height_limit= lets items stand above it)"
                reasons[reason] = reasons.get(reason, 0) + 1
                size = inst.dimensions.size if getattr(inst, "dimensions", None) is not None else None
                log.debug("fill: %s: %s skipped: %s%s", where, inst.slug.split("/")[-1], reason,
                          f" ({size[0] * 1000:.0f} x {size[1] * 1000:.0f} x {size[2] * 1000:.0f} mm, W x H x D)"
                          if size is not None else "")
                if _left is not None:
                    _left.append(inst)
                continue
            misses = 0
            pack.raise_surface(grid, spot)
            self._occupy(container, self._place(inst, spot["profile"].rot, (spot["x"], spot["rest"], spot["z"]), "fill",
                                                     bin=home),
                         grid, spot)
            placed += 1
        if placed == 0 and skipped and area < 0.25 * foot:
            log.warning("fill: %s: nothing placed, and its inside is only %d%% of its footprint: a side open (a door "
                        "bin's back is the door)? fill() packs between walls: use shelves() and rows() on an "
                        "open-sided support", where, round(100 * area / foot) if foot else 0)
        notes = [f"{n} skipped: {k}" for k, n in sorted(reasons.items(), key=lambda t: -t[1])]
        covered, filled = _coverage(grid)
        if covered is not None and skipped:                            # why they were skipped: full, or gaps
            notes.append(f"floor {covered:.0%} covered, filled {filled or 0:.0%} of the way up"
                         + (": items were skipped with floor left, gaps between the items, not a full container"
                            if skipped and covered < 0.8 else ""))
        r = Report("fill", placed, skipped, notes, covered=covered, filled=filled)
        self._report(r, on=container.name)
        return r

    def _covered_levels(self, container: Body) -> list[dict]:
        """The levels of a holder mostly hidden from above by the holder itself (a table's lower shelf, a rack's lower
        tiers, the shelves of a fridge): what its top layer does not reach. Not a tote's floor with something of the
        scene high over it. Kept per holder and pose."""
        cache = self.__dict__.setdefault("_covered", {})
        key = (container.uid, container.pose.tobytes(), _frame_key())
        if key not in cache:
            import numpy as np

            sup = self._supports(container)
            cell = sup.j * sup.nx + sup.i
            is_top = np.zeros(len(cell), bool)                         # the highest support of its cell: seen
            is_top[np.flatnonzero(np.r_[True, cell[1:] != cell[:-1]]) if len(cell) else []] = True   # from above
            fx, fz = sup.x0 + (sup.i + 0.5) * sup.res, sup.z0 + (sup.j + 0.5) * sup.res
            found = []
            for s in self.shelves(container):
                if s["clear"] <= 0.05:
                    continue
                m = ((sup.y >= s["y"] - 0.01) & (sup.y <= s["y"] + s.get("rise", 0.0) + 0.01) & (fx > s["x"][0])
                     & (fx < s["x"][1]) & (fz > s["z"][0]) & (fz < s["z"][1]))
                if m.any() and is_top[m].mean() < 0.5:                 # mostly under the holder's own geometry
                    found.append(s)
            cache[key] = found
        return cache[key]

    def _levels(self, container: Body) -> list[dict]:
        """Every level of a holder with room over it, lowest first (the top last)."""
        return sorted((s for s in self.shelves(container) if s["clear"] > 0.05), key=lambda s: s["y"])

    def _one_level(self, container: Body, level):
        """A `level=` naming one level, as a level dict, or None for the top layer: "top", "bottom", a position, a
        dict from shelves()."""
        if level is None or level == "top" or isinstance(level, dict):
            return None if level == "top" else level
        levels = self._levels(container)
        if level == "bottom":
            level = 0
        if isinstance(level, int) and not isinstance(level, bool):
            if not levels:
                raise ValueError(f"level: {container.name} has no level (shelves() finds none)")
            try:
                return levels[level]
            except IndexError:
                raise ValueError(f"level={level}: {container.name} has {len(levels)} levels") from None
        raise ValueError(f"level: one level here (\"top\", \"bottom\", a position, a level from shelves()), "
                         f"not {level!r}")

    def _fill_targets(self, container: Body, level, part, region):
        """What fill() fills: one target (None: the top layer; a level dict) or a list of them, lowest first."""
        if level is None or level == "all":
            if part is not None or region is not None:                 # aimed already: as before
                return None
            under = self._covered_levels(container)
            return sorted(under, key=lambda s: s["y"]) + [None] if under else None
        if callable(level) and not isinstance(level, dict):
            chosen = [s for s in self._levels(container) if level(s)]
            if not chosen:
                raise ValueError(f"level: no level of {container.name} matches the rule")
            return chosen if len(chosen) > 1 else chosen[0]
        if isinstance(level, (list, tuple)):
            chosen = [self._one_level(container, lv) for lv in level]
            return chosen if len(chosen) > 1 else chosen[0]
        return self._one_level(container, level)

    def _target_area(self, container: Body, part, target) -> float:
        """A fill target's floor area: the top layer's inside or a level's cells to rest on."""
        import numpy as np

        g = self._grid(container, part) if target is None else self._level_grid(container, part, target)
        return float((np.isfinite(g.surface) & ~g.outside).sum()) * g.res ** 2

    @_in_frame
    def pour(self, holder: Body, items: Iterable["Instance"], region=None, part=None, drop_height: float = 0.3,
             spread: float | None = None, batch: int = 1, orientation: str = "random", tumble: float = 0.0,
             seconds: float = 3.0, height_limit: float | None = None, timestep: float = 0.002,
             density: float | None = None, friction: float | None = None, rolling: float | None = None,
             jostle: float = 1.5, level: dict | None = None) -> Report:
        """Pour items onto or into a holder, as a bin of parcels is tipped out or a handful of screws is dropped into a
        tote: each item starts at a random orientation `drop_height` above what is already under it, falls, tumbles
        and comes to rest against the holder, the other items and anything fixed around (a wall, an upright): a loose
        heap made by physics, not by the packer. The physics runs now, on the scene's USD stage (MuJoCo on the
        stage's own shapes, masses and materials: the physics settle() and check() use, so a heap at rest here is at
        rest there), so the rested poses are the placed poses, and later helpers see the heap. If to_stage() was not
        called, the stage is built here with its defaults, as settle() does.

        `region` = (xmin, xmax, zmin, zmax) where items start (in the holder's frame; default: the holder's support, or a
        container's inside). `spread` (metres): items start around the region's centre within that radius (a tighter
        pile) instead of anywhere in it. `batch`: how many fall at once (more is messier). `orientation`: "random"
        (any), "upright" (as made, turned about the vertical). `tumble` (rad/s): a spin as they fall. `height_limit`
        (world y): no item starts above it (else: under anything overhead, fixed or placed by another helper). An item that comes to rest off the
        holder's support (a margin of 5 cm) or below it is taken out and counted as skipped. Items already placed
        nearby move if hit (a poured one keeps its new pose as placed; any other keeps its placed pose, so check()
        reports it disturbed); one knocked off its holder is named in the notes and in the log, and check() fails it. `jostle` (m/s²): after each batch comes to rest, a short push in four directions (as a pour
        shakes the heap) and a rest again, so an item balanced where it would not stay falls before its pose is kept
        (0: no jostle). `density`, `friction` and `rolling` do nothing since the stage became the source of physics,
        and go in 2.0 (a DeprecationWarning when given): mass by `to_stage(density=)`, friction by the stage's
        materials. Always MuJoCo, also with engine "isaac" (PhysX then rests and checks the heap, on the same stage).
        `level` (from shelves()): pour onto that level (a shelf under another, a rack's tier), under what is over it.
        Needs MuJoCo (pip install 'generator-jukebox[mujoco]', or [isaac] inside Isaac Sim)."""
        import numpy as np

        mujoco = _mujoco()
        given = [k for k, v in dict(density=density, friction=friction, rolling=rolling).items() if v is not None]
        if given:
            warnings.warn(f"pour({', '.join(k + '=' for k in given)}) has no effect and will be removed in 2.0: the "
                          "heap is poured on the stage's own masses and materials (to_stage(density=))",
                          DeprecationWarning, stacklevel=2)
        items = list(items)
        grid = self._grid(holder, part, level=level)                    # a container: pour inside its walls
        usable = np.isfinite(grid.surface) & ~grid.outside
        if level is None and usable.sum() < 0.3 * np.isfinite(grid.top).sum():   # an open support (a shelf, a table)
            grid = self._grid(holder, part, height_limit=1e9)
            usable = np.isfinite(grid.surface) & ~grid.outside
        if not usable.any():
            raise ValueError(f"pour: {holder.name} has no surface to pour onto")
        grid, ceiling = self._container_map(grid, holder, part)        # what stands there, what is over it
        if ceiling is None:
            ceiling = np.full(grid.surface.shape, np.inf)
        floor = float(np.percentile(grid.surface[usable], 5))
        clear = usable & (ceiling > floor + 0.15)                      # not under or beside something standing there
        jj, ii = np.nonzero(clear if clear.any() else usable)
        support = (grid.x0 + ii.min() * grid.res, grid.x0 + (ii.max() + 1) * grid.res,
                   grid.z0 + jj.min() * grid.res, grid.z0 + (jj.max() + 1) * grid.res)
        if region is None:
            region = support
        rx0, rx1, rz0, rz1 = map(float, region)
        A = np.array(_A, float)
        fmt = lambda a: " ".join("0" if abs(float(v)) < 1e-12 else f"{float(v):.6g}" for v in np.asarray(a).ravel())
        placed = skipped = 0
        notes: list[str] = []

        def rotation():
            if orientation == "upright":
                a = self.rng.uniform(0, 2 * math.pi)
                return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
            q = np.array([self.rng.gauss(0, 1) for _ in range(4)])     # uniform random rotation
            w, x, y, z = q / np.linalg.norm(q)
            return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                             [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                             [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

        frame = _FRAME.get()

        def world_points(b):                                           # in the holder's frame, as the region
            shapes = b.colliders if b.colliders is not None else [(-1, *b.mesh(world=False, visual=True))]
            P = _framed_pose(b)
            return np.concatenate([np.asarray(v, float) for _, v, _ in shapes]) @ P[:3, :3].T + P[:3, 3]

        surf: dict[int, tuple] = {}

        def surface(b):
            """Points all over the shapes of `b`, where it is now (a flat item has no corner over its middle)."""
            if b.uid not in surf:
                v, t = b.mesh(world=False)
                surf[b.uid] = [pack.surface_samples(v, t, self.res) if len(t) else np.asarray(v, float), None, None]
            kept = surf[b.uid]
            P = _framed_pose(b)
            if kept[1] != P.tobytes():
                kept[1:] = [P.tobytes(), kept[0] @ P[:3, :3].T + P[:3, 3]]
            return kept[2]

        def top_under(x0, x1, z0, z1, others, lim):
            """The highest point of the holder's surface and of the items already there under a footprint, below what
            is overhead (`lim`: what stands on the table is not in the way under it)."""
            i0, i1 = int((x0 - grid.x0) / grid.res), int(math.ceil((x1 - grid.x0) / grid.res))
            j0, j1 = int((z0 - grid.z0) / grid.res), int(math.ceil((z1 - grid.z0) / grid.res))
            cells = grid.surface[max(0, j0):max(0, j1), max(0, i0):max(0, i1)]
            fin = cells[np.isfinite(cells)]
            top = float(fin.max()) if fin.size else floor
            for p in others:
                m = (p[:, 0] > x0) & (p[:, 0] < x1) & (p[:, 2] > z0) & (p[:, 2] < z1) & (p[:, 1] < lim)
                if m.any():
                    top = max(top, float(p[m, 1].max()))
            return top

        def overhead(x0, x1, z0, z1):
            i0, i1 = int((x0 - grid.x0) / grid.res), int(math.ceil((x1 - grid.x0) / grid.res))
            j0, j1 = int((z0 - grid.z0) / grid.res), int(math.ceil((z1 - grid.z0) / grid.res))
            c = ceiling[max(0, j0):max(0, j1), max(0, i0):max(0, i1)]
            lim = float(c.min()) if c.size else math.inf
            return min(lim, height_limit) if height_limit is not None else lim

        # Every item becomes a body now, set aside, so the stage holds them all and one simulation of it serves every
        # batch: the simulation settle() and check() use (_stage_sim). An item takes part from the moment it is
        # poured; until then, and when it is taken out, it is held where it is and touches nothing.
        park = np.array([rx1 + 50.0, floor + 50.0, rz1 + 50.0])
        if getattr(self, "_stage", None) is not None and not self._stage_rests:
            call = self._stage_call
            raise RuntimeError(f"pour: the scene's stage was written by to_stage(physics={call['physics']}, "
                               f"colliders={call['colliders']!r}), which cannot be simulated here: call to_stage() "
                               'with physics=True and colliders="parts" (the defaults), or pour() before to_stage()')
        queue = [self._place(inst, np.eye(3), park + (2.0 * k, 0.0, 0.0), "pour", pour_on=holder.name)
                 for k, inst in enumerate(items)]
        self._ensure_stage()
        stage = self._stage[0]
        model, data, sim, frames, _, _ = self._stage_sim(timestep)
        index = {b.uid: i for i, b in sim if b is not None}
        geoms = {i: np.nonzero(model.geom_bodyid == i)[0] for i, _ in sim}
        touch = {i: (model.geom_contype[g].copy(), model.geom_conaffinity[g].copy()) for i, g in geoms.items()}
        active: set[int] = set()
        lost: set[int] = set()                                         # fell past everything fixed: out of the scene
        knocked: list[str] = []
        bottom = float(self._fixed_map().T[..., 1].min()) if len(self._fixed_map().T) else -math.inf

        def dofs(i):
            v = model.jnt_dofadr[model.body_jntadr[i]]
            return slice(v, v + 6)

        def hold():
            """What is not taking part stays where it is: no contacts, its weight carried, no speed."""
            for i, _ in sim:
                if i not in active:
                    data.xfrc_applied[i, :3] = -model.body_mass[i] * model.opt.gravity
                    data.qvel[dofs(i)] = 0.0

        def take_part(i, on: bool):
            g = geoms[i]
            model.geom_contype[g], model.geom_conaffinity[g] = touch[i] if on else (0, 0)
            data.xfrc_applied[i] = 0.0
            (active.add if on else active.discard)(i)

        def take_out(b):
            self.bodies = [x for x in self.bodies if x is not b]
            if self._prims.get(b.uid):
                stage.GetPrimAtPath(self._prims[b.uid]).SetActive(False)
            if b.uid in index:
                take_part(index[b.uid], False)

        for i, _ in sim:
            take_part(i, False)
        hold()

        def step(n):
            for _ in range(n):
                mujoco.mj_step(model, data)

        def rest(limit):
            """Step until everything taking part has been still for 0.5 s (or `limit` seconds); the time simulated."""
            still, t = 0.0, 0.0
            moving = np.concatenate([np.arange(6) + dofs(i).start for i in active]) if active else np.zeros(0, int)
            while t < limit:
                step(50)
                t += 50 * timestep
                still = still + 50 * timestep if not len(moving) or float(np.abs(data.qvel[moving]).max()) < 0.01 else 0.0
                if still >= 0.5:
                    break
            return t

        for start in range(0, len(queue), max(1, batch)):
            # What is already there: the placed items, but those still to pour and those that fell out of the scene.
            waiting = {b.uid for b in queue[start:]} | lost
            there = [b for b in self.placed() if b.uid in index and b.uid not in waiting]
            boxes = {b.uid: (lambda p: (p.min(0), p.max(0)))(world_points(b)) for b in there}
            around = [b for b in there if boxes[b.uid][1][0] > rx0 - 0.5 and boxes[b.uid][0][0] < rx1 + 0.5 and
                      boxes[b.uid][1][2] > rz0 - 0.5 and boxes[b.uid][0][2] < rz1 + 0.5]
            others = [surface(b) for b in around]
            new = []
            for b in queue[start:start + max(1, batch)]:
                inst = b.instance
                profile = self._item_mesh(inst)[0]
                for _ in range(60):
                    R = rotation()
                    pts = np.asarray(profile, float) @ R.T
                    lo, hi = pts.min(0), pts.max(0)
                    if spread is not None:
                        cx = (rx0 + rx1) / 2 + self.rng.uniform(-spread, spread)
                        cz = (rz0 + rz1) / 2 + self.rng.uniform(-spread, spread)
                    else:
                        cx, cz = self.rng.uniform(rx0, rx1), self.rng.uniform(rz0, rz1)
                    if hi[0] - lo[0] > rx1 - rx0 or hi[2] - lo[2] > rz1 - rz0:
                        continue                                       # wider than the region this way: turn it
                    cx = min(max(cx, rx0 - lo[0]), rx1 - hi[0])        # its whole footprint over the region
                    cz = min(max(cz, rz0 - lo[2]), rz1 - hi[2])
                    fx0, fx1, fz0, fz1 = cx + lo[0], cx + hi[0], cz + lo[2], cz + hi[2]
                    lim = overhead(fx0, fx1, fz0, fz1)
                    base = top_under(fx0, fx1, fz0, fz1, others, lim) + 0.005
                    room = lim - 0.01 - (hi[1] - lo[1])
                    if room < base:
                        continue                                       # does not fit under what is overhead
                    y = min(base + drop_height, room) - lo[1]
                    T = np.eye(4)
                    T[:3, :3], T[:3, 3] = R, (cx, y, cz)
                    b.pose[:] = T if frame is None else frame.inv @ T      # its start, back in the scene
                    others.append(surface(b))                          # the next one in the batch starts above it
                    new.append(b)
                    break
                else:
                    take_out(b)
                    skipped += 1
                    notes.append(f"{inst.slug.split('/')[-1]}: no room to pour it (too big for the region, or nothing "
                                 f"clear above)")
            if not new:
                continue
            # What takes part: the items near the region no higher than the new ones start (they move if hit; what
            # stands on the table is not shaken by a pour under it), and whatever touches one of those, on and on:
            # what holds an item up must be there for it, however far from the region.
            high = max(float(world_points(b)[:, 1].max()) for b in new)
            near = [b for b in around if boxes[b.uid][0][1] < high]
            taken = {b.uid for b in near}
            rest_of = [b for b in there if b.uid not in taken]
            k = 0
            while k < len(near) and rest_of:
                lo, hi = boxes[near[k].uid]
                touching = [b for b in rest_of if np.all(boxes[b.uid][1] > lo - 0.005) and np.all(boxes[b.uid][0] < hi + 0.005)]
                near += touching
                taken |= {b.uid for b in touching}
                rest_of = [b for b in rest_of if b.uid not in taken]
                k += 1
            dyn = near + new
            for i in active - {index[b.uid] for b in dyn}:
                take_part(i, False)
            for b in dyn:
                i = index[b.uid]
                if i not in active:
                    take_part(i, True)
            for b in new:
                i = index[b.uid]
                self._pose_to_sim(b, i, model, data, frames)
                if tumble > 0:
                    data.qvel[dofs(i)][3:] = [self.rng.uniform(-tumble, tumble) for _ in range(3)]
            hold()
            mujoco.mj_forward(model, data)
            mine = {index[b.uid] for b in new}                         # nothing should start inside anything
            met = [c for c in data.contact[: data.ncon] if mine & {int(model.geom_bodyid[g]) for g in (c.geom1, c.geom2)}]
            if met:
                c = min(met, key=lambda c: c.dist)
                if c.dist < -0.003:
                    by_id = {index[x.uid]: x.name for x in dyn}
                    who = [by_id.get(int(model.geom_bodyid[g]), "something fixed") for g in (c.geom1, c.geom2)]
                    log.warning("pour on %s: %s / %s start %.0f mm inside each other", holder.name, *who, -c.dist * 1000)
            t = rest(seconds)                                          # the fall
            if jostle > 0:                                             # the heap shaken: what is balanced falls
                g = np.array(model.opt.gravity)
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    model.opt.gravity[:] = g + np.array([jostle * dx, jostle * dy, 0.0])
                    hold()
                    step(int(0.2 / timestep))
                    model.opt.gravity[:] = g
                    hold()
                    step(int(0.2 / timestep))
                t += 1.6 + rest(seconds)
            for b in dyn:
                self._pose_from_sim(b, index[b.uid], data, frames)
            for b in near:                                             # knocked off what it stood on?
                low = float(world_points(b)[:, 1].min())
                if b.meta.get("policy") == "pour" and b.uid in self._poured:
                    on, (sx0, sx1, sz0, sz1), under, F_ = self._poured[b.uid]
                    c = world_points(b).mean(0)                        # in the frame it was poured in
                    if frame is not None:
                        c = frame.inv[:3, :3] @ c + frame.inv[:3, 3]
                    if F_ is not None:
                        c = F_[:3, :3] @ c + F_[:3, 3]
                    off = low < under - 0.05 or not (sx0 - 0.05 <= c[0] <= sx1 + 0.05 and sz0 - 0.05 <= c[2] <= sz1 + 0.05)
                else:
                    on, off = None, low < boxes[b.uid][0][1] - 0.05    # fell, or sank in the heap it was packed in
                if not off:
                    if b.meta.get("policy") == "pour" and not b.meta.get("knocked_off"):
                        b.meta["placed_at"] = b.pose.copy()
                elif not b.meta.get("knocked_off"):                    # its place stays the one it had: check() names it
                    b.meta["knocked_off"] = True
                    knocked.append(b.name)
                    notes.append(f"{b.name}: " + (f"knocked off {on}" if on else
                                                  f"fell {(boxes[b.uid][0][1] - low) * 100:.0f} cm") +
                                 " during this pour (check() will report it)")
                if low < bottom - 0.5:
                    lost.add(b.uid)
            for b in new:                                              # resting where it was poured?
                p = world_points(b)
                c = p.mean(0)
                sx0, sx1, sz0, sz1 = support                           # still on the holder (not the start region)
                if not (sx0 - 0.05 <= c[0] <= sx1 + 0.05 and sz0 - 0.05 <= c[2] <= sz1 + 0.05) or p[:, 1].min() < floor - 0.05:
                    take_out(b)
                    skipped += 1
                    notes.append(f"{b.name}: came to rest off the holder (centre {c[0]:.2f}, {c[1]:.2f}, {c[2]:.2f}; "
                                 f"lowest {p[:, 1].min():.2f})")
                else:
                    placed += 1
                    b.meta["placed_at"] = b.pose.copy()
                    self._poured[b.uid] = (holder.name, support, floor, None if frame is None else frame.F.copy())
            log.debug("pour on %s: batch of %d, %.2f s simulated", holder.name, len(new), t)
        if knocked:
            log.warning("pour on %s: %d items placed before fell: %s%s", holder.name, len(knocked),
                        ", ".join(knocked[:5]), "..." if len(knocked) > 5 else "")
        self._stage_poses_in()                                         # the heap as it rests, on the stage
        # Later helpers place on the heap: the poured items are noted on the holder where they came to rest (their
        # whole surface, not only their shapes' corners), and every height map of the holder is built again from that.
        noted = {m[0].uid for m in self._marks.get(holder.uid, (None, ()))[1]}
        for b in self.placed():
            if b.meta.get("policy") == "pour" and b.uid not in noted and b.meta.get("pour_on") == holder.name:
                self._marks.setdefault(holder.uid, (holder, []))[1].append([b, None, None, None, None])
        self._marks_stale = True
        r = Report("pour", placed, skipped, notes)
        self._report(r, on=holder.name)
        return r

    @_in_frame
    def scatter(self, surface: Body, items: Iterable["Instance"], region, gap: float = 0.03, tries: int = 200,
                part=None, min_tilt: float = 15.0, orientation: str = "any", level: dict | None = None) -> Report:
        """Spread items on a flat surface inside `region` = (xmin, xmax, zmin, zmax) in the holder's frame, random turn about the vertical,
        on the holder's top layer or on one `level` from shelves() (a shelf under another, a rack's tier),
        at least `gap` apart (footprint to footprint), never on top of each other. Each item rests in one of its
        stable poses, drawn by how often a dropped object lands that way: physics decides them (`_stable`), the item
        set down alone on a flat floor, kept in a pose it comes to rest in and stays in through a push it would have
        to tilt `min_tilt` degrees to resist. `orientation` chooses among those poses by where the item's own up (+y,
        as every registry object is made) points, within UPRIGHT degrees: "any" (upright, upside down or on its side,
        as physics keeps them: a glass on its rim, a jar on its side), "upright" (a glass with wine in it, a tidy
        scene), "upside-down" (glasses drying, a turn-it-over task), "on-side" (a knocked-over can). The surface is
        the support's most common height in `region` (a box's floor, not its rim or flap tips). Every item keeps
        `gap` from anything standing there and fits under anything above it: fixed things (walls, a shelf overhead)
        and every object already placed, whichever helper put it there and on whatever holder."""
        import numpy as np

        items = list(items)
        grid = self._grid(surface, part, height_limit=1e9, level=level)
        # The bare support's own top, not the surface with what earlier calls put on it: a second scatter() on the
        # same surface must stay off the first one's items and keep its gap to them, like the first one's own.
        if not np.isfinite(grid.top).any():
            raise ValueError(f"scatter: {surface.name} has no surface{' in part ' + repr(part) if part else ''}")
        if len(region) != 4 or region[0] >= region[1] or region[2] >= region[3]:
            raise ValueError(f"scatter: region must be (xmin, xmax, zmin, zmax) in metres, got {region!r}")
        g = int(math.ceil(gap / grid.res))
        i0, i1 = int((region[0] - grid.x0) / grid.res), int(math.ceil((region[1] - grid.x0) / grid.res))
        j0, j1 = int((region[2] - grid.z0) / grid.res), int(math.ceil((region[3] - grid.z0) / grid.res))
        win0 = grid.top[max(0, j0):max(0, j1), max(0, i0):max(0, i1)]
        levels = win0[np.isfinite(win0)]
        if not len(levels):
            raise ValueError(f"scatter: {surface.name} has no surface in region {region!r}")
        # The surface: the support's most common height in the region (a box's floor, not its flap tips or rim).
        v, n = np.unique(np.round(levels / 0.002).astype(int), return_counts=True)
        top = float(levels[np.abs(levels - v[np.argmax(n)] * 0.002) <= 0.002].max())
        n_cells = max(1, (i1 - i0) * (j1 - j0))
        on_top = int(np.sum(np.abs(levels - top) < 0.003))
        # The scene's map over the region and the gap around it: every fixed body and every object already placed.
        a0, b0 = max(0, i0 - g - 64), max(0, j0 - g - 64)
        tall = max((max(i.dimensions.size) for i in items), default=0.3) + 0.05
        free = np.full(grid.top.shape, np.inf)
        free[b0:min(grid.nz, j1 + g + 64), a0:min(grid.nx, i1 + g + 64)] = self._free_above(
            grid, a0, min(grid.nx, i1 + g + 64), b0, min(grid.nz, j1 + g + 64), top + tall)
        log.debug("scatter: %s: region x %d..%d, z %d..%d mm (%d cm2), %d%% of it on the surface (at y %.3f)",
                  surface.name, *(round(v * 1000) for v in region), round((region[1] - region[0]) *
                  (region[3] - region[2]) * 1e4), round(100 * on_top / n_cells), top)
        placed = skipped = 0
        notes = []
        items = list(items)
        for inst in items:
            if orientation not in ORIENTATIONS:
                raise ValueError(f"scatter: orientation must be one of {', '.join(ORIENTATIONS)}, got {orientation!r}")
            poses = self._stable(inst, 8, min_tilt, orientation)
            if not poses:
                skipped += 1
                notes.append(f"{inst.slug.split('/')[-1]}: no {'' if orientation == 'any' else orientation + ' '}pose "
                             f"it rests in and keeps "
                             f"through a push of {min_tilt:.0f} degrees (round items roll: lower min_tilt, or fill() a "
                             f"bowl or a tote)")
                continue
            done = False
            miss = {"off the surface": 0, "against something there or overhead": 0,
                    "closer than the gap to something standing there": 0}
            for _ in range(tries):
                prof = self.rng.choices([q for q, _ in poses], weights=[w for _, w in poses])[0]
                cx, cz = self.rng.uniform(region[0], region[1]), self.rng.uniform(region[2], region[3])
                I = int(round((cx - grid.x0 - prof.grid.nx * grid.res / 2) / grid.res))
                J = int(round((cz - grid.z0 - prof.grid.nz * grid.res / 2) / grid.res))
                if I < 0 or J < 0 or I + prof.grid.nx > grid.nx or J + prof.grid.nz > grid.nz:
                    miss["off the surface"] += 1
                    continue
                under = grid.top[J + prof.cj, I + prof.ci]
                if not np.isfinite(under).any():
                    miss["off the surface"] += 1
                    continue
                rest = float(np.max(np.where(np.isfinite(under), under, -np.inf) - prof.bot))
                if rest + prof.base > top + 0.002 or rest + prof.base < top - 0.002:
                    miss["off the surface"] += 1                        # on a higher part (a rim) or over a hole
                    continue
                if (free[J + prof.cj, I + prof.ci] < rest + prof.top + 0.005).any():
                    miss["against something there or overhead"] += 1    # an object, a wall, a shelf above
                    continue
                near = free[max(0, J - g): J + prof.grid.nz + g, max(0, I - g): I + prof.grid.nx + g]
                if near.size and float(near.min()) < top + 0.01:
                    miss["closer than the gap to something standing there"] += 1
                    continue
                spot = dict(profile=prof, I=I, J=J, rest=rest)
                pack.raise_surface(grid, spot)
                body = self._place(inst, prof.rot, self._origin(grid, prof, I, J, rest), "scatter")
                self._occupy(surface, body, grid, spot)
                cx, cz, bot, _ = self._placed_cells(body)              # the map now has it: the next item keeps off
                ii = np.floor((cx - grid.x0) / grid.res).astype(int)
                jj = np.floor((cz - grid.z0) / grid.res).astype(int)
                ok = (ii >= 0) & (jj >= 0) & (ii < grid.nx) & (jj < grid.nz)
                np.minimum.at(free, (jj[ok], ii[ok]), np.maximum(bot[ok], top + 0.003))
                placed += 1
                done = True
                break
            if not done:
                skipped += 1
                why = ", ".join(f"{k} {n}" for k, n in sorted(miss.items(), key=lambda t: -t[1]) if n)
                notes.append(f"{inst.slug.split('/')[-1]}: no free spot in {tries} tries ({why})")
        r = Report("scatter", placed, skipped, notes)
        self._report(r, on=surface.name)
        return r

    def _stable(self, inst: "Instance", yaws: int = 8, min_tilt: float = 15.0,
                orientation: str = "any") -> list[tuple[pack.Profile, float]]:
        """The item's stable resting poses on a flat surface, each turned about the vertical `yaws` times, with its
        weight (how often a dropped object lands that way, from the solid angle its face covers seen from the centre
        of mass). Physics decides (`rest.rest_poses`): each face of the item's convex hull with the centre of mass over
        it is a candidate; the item, alone on a flat floor, is set down on it and kept in the pose it comes to rest
        in, when it does, and when a sideways push it would need to tilt `min_tilt` degrees to resist (g * tan(min_tilt)
        for a quarter of a second, four ways) leaves it resting the same way up (min_tilt 0: no push). Cached per
        object file in the assets folder. `orientation`: only those poses (see scatter)."""
        import numpy as np
        import trimesh
        from scipy.spatial import ConvexHull

        from .rest import rest_poses

        key = (inst.hash, "stable", yaws, min_tilt, orientation)
        if key in self._profiles:
            return self._profiles[key]
        pts, tris = self._item_mesh(inst)
        rests = self._rest_cache(inst, min_tilt)
        if rests is None:
            mesh = trimesh.Trimesh(pts, tris, process=False)
            hull = mesh.convex_hull
            com = mesh.center_mass if mesh.is_volume else hull.center_mass
            faces = [list(f) for f in hull.facets]
            done = {i for f in faces for i in f}
            faces += [[i] for i in range(len(hull.faces)) if i not in done]
            candidates = []
            for f in faces:
                n = hull.face_normals[f[0]]
                V = hull.vertices[np.unique(hull.faces[f].ravel())]
                h = float((V[0] - com) @ n)                          # centre of mass height over this face
                if h <= 1e-6:
                    continue
                e1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
                e1 /= np.linalg.norm(e1)
                e2 = np.cross(n, e1)
                try:
                    ch = ConvexHull(np.column_stack([V @ e1, V @ e2]))
                except Exception:
                    continue
                # The centre of mass's foot inside the face's outline: a candidate (physics decides the rest).
                if float(-(ch.equations[:, :2] @ np.array([com @ e1, com @ e2]) + ch.equations[:, 2]).max()) <= 0:
                    continue
                down = np.array([0, -1.0, 0])                        # rotate so the face's normal points down
                v = np.cross(n, down)
                cs = float(n @ down)
                if np.linalg.norm(v) < 1e-9:
                    base = np.eye(3) if cs > 0 else np.diag([1.0, -1.0, -1.0])
                else:
                    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
                    base = np.eye(3) + K + K @ K / (1 + cs)
                candidates.append((base, float(hull.area_faces[f].sum()) / (h * h)))   # weight: solid angle, roughly
            rests = rest_poses([v for _, v, _ in self._item_shapes(inst)], candidates, min_tilt)
            self._rest_cache(inst, min_tilt, rests)
        if orientation != "any":   # where the item's own up points once at rest: R @ (0, 1, 0), its y part
            near = math.cos(math.radians(UPRIGHT))
            keep = {"upright": lambda y: y >= near, "upside-down": lambda y: y <= -near,
                    "on-side": lambda y: abs(y) <= math.sin(math.radians(UPRIGHT))}[orientation]
            rests = [(R, w) for R, w in rests if keep(float((np.asarray(R) @ [0.0, 1.0, 0.0])[1]))]
        samples = pack.surface_samples(pts, tris, self.res)
        poses = []
        for base, weight in rests:
            for k in range(yaws):
                a = 2 * math.pi * k / yaws
                rot = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]]) @ base
                gr = pack.rasterize(samples, self.res, rot)
                cj, ci = np.nonzero(np.isfinite(gr.top))
                prof = pack.Profile(gr, rot, ci, cj, gr.bot[cj, ci], gr.top[cj, ci], float(gr.top[cj, ci].max()),
                                    float(gr.bot[cj, ci].min()))
                poses.append((prof, weight / yaws))
        self._profiles[key] = poses
        return poses

    def _rest_cache(self, inst: "Instance", min_tilt: float, rests=None):
        """The resting poses physics found for this object file (`_stable`), kept in
        `assets/collision/<hash>-rest-<min_tilt>-r<version>.npz`: read (rests None) or written."""
        import numpy as np

        if self.assets is None or not inst.hash:
            return None
        path = Path(self.assets) / "collision" / f"{inst.hash}-rest-{min_tilt:g}-r{REST_VERSION}.npz"
        if rests is None:
            if not path.exists():
                return None
            with np.load(path) as z:
                return [(R, float(w)) for R, w in zip(z["R"], z["w"])]
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp.npz")
        np.savez(tmp, R=np.array([R for R, _ in rests]).reshape(-1, 3, 3), w=np.array([w for _, w in rests], float))
        os.replace(tmp, path)
        return rests

    def _container_map(self, grid, holder: Body, part=None, rise: float = 0.03, placed: bool = True):
        """The scene's map over a container's grid, for fill(): a copy of the grid whose floor is raised where
        something stands on it (another fixed thing's shapes poking up to `rise` through it: a tote on a station's
        rollers; an object another helper put there, on another holder), and per cell the lowest thing over it
        (a shelf, the holder's other parts when `part` selects some, an object overhead; infinite where none), or
        None when nothing is. The holder's own walls are its grid's, not a ceiling. `placed=False`: fixed things
        only (compartments(): an item already placed is not a wall)."""
        import numpy as np

        self._sync()
        surf = grid.surface
        inside = np.isfinite(surf)
        if not inside.any():
            return grid, None
        base = np.where(inside, grid.top, -np.inf)
        fm = self._fixed_map()
        keep = fm.uid != holder.uid                                     # the holder's other parts stay
        cut = None
        if part is not None:
            if isinstance(part, Region):                                # the holder outside the box: its samples
                keep |= fm.uid == holder.uid                            # inside the box are dropped (a big
                cut = (holder.uid, np.linalg.inv(_framed_pose(holder)), part)    # triangle is cut there, not kept whole)
            else:
                keep |= (fm.uid == holder.uid) & ~np.isin(fm.part, self._part_indices(holder, part))
        upto = float(grid.rim) + 0.05
        ceil, solid = self._fixed_columns(grid.res, grid.x0, grid.z0, base, upto, keep=keep, rise=rise, cut=cut)
        raised = np.where(inside & (solid > surf), solid, surf)
        mine = {m[0].uid for m in self._marks.get(holder.uid, (None, []))[1]}   # already in its grid
        for b in self.bodies if placed else ():
            if b.static or b.uid in mine or b.uid == holder.uid:          # not the holder itself (a box that moves)
                continue
            cx, cz, bot, top = self._placed_cells(b)
            i = np.floor((cx - grid.x0) / grid.res).astype(int)
            j = np.floor((cz - grid.z0) / grid.res).astype(int)
            ok = (i >= 0) & (j >= 0) & (i < grid.nx) & (j < grid.nz)
            i, j, bot, top = i[ok], j[ok], bot[ok], top[ok]
            ok = inside[j, i] & (top > base[j, i] + 0.003)
            i, j, bot, top = i[ok], j[ok], bot[ok], top[ok]
            stand = bot <= base[j, i] + 0.01                             # on the floor: something to rest on
            np.maximum.at(raised, (j[stand], i[stand]), top[stand])
            np.minimum.at(ceil, (j[~stand], i[~stand]), bot[~stand])     # over it: free up to its underside
        n = int((raised > surf).sum())
        if n:
            log.debug("%s: floor raised in %d cells by other things standing there (max %.0f mm)", holder.name,
                      n, 1000 * float((raised[inside] - surf[inside]).max()))
        out = pack.ContainerGrid(grid.x0, grid.z0, grid.nx, grid.nz, grid.res, grid.top, grid.bot, raised,
                                 grid.outside, grid.rim, grid.floor, grid.inside, grid.own_ceiling) if n else grid
        ceil = np.where(inside, ceil, np.inf)
        return out, (ceil if np.isfinite(ceil).any() else None)

    def _mesh_samples(self, pts, tris):
        """pack.surface_samples at the scene's grid, kept for the last meshes sampled: the same points and triangles
        (compared by content) give the same samples, read-only. shelves() samples a whole holder (a fridge, 480
        shapes) at every call; a script calls it once per shelf and bin."""
        import hashlib

        import numpy as np

        pts, tris = np.ascontiguousarray(pts, dtype=np.float64), np.ascontiguousarray(tris)
        h = hashlib.blake2b(digest_size=16)
        for a in (pts, tris):
            h.update(str((a.shape, a.dtype.str)).encode())
            h.update(a.tobytes())
        key = (h.hexdigest(), self.res)
        if key in self._samples:
            self._samples.move_to_end(key)
            return self._samples[key]
        s = pack.surface_samples(pts, tris, self.res)
        s.setflags(write=False)
        self._samples[key] = s
        while len(self._samples) > 8:
            self._samples.popitem(last=False)
        return s

    # -- checking a settled scene -----------------------------------------------------------------------------------
    def _round_axis(self, body: Body):
        """The axis (own frame, unit vector) about which the body is round (a screw's shank, a can's height), or
        None. Tried along its three principal axes: round when, seen down the axis, its outline is the same distance
        from the axis all around (within 18%: a hex head, 13%, passes; a square carton, 29%, does not)."""
        import numpy as np

        key = (body.instance.hash if body.instance is not None else body.uid, "round")
        if key in self._profiles:
            return self._profiles[key]
        out = None
        try:
            vp, vt_ = body.mesh(world=False, visual=True)
            size = float(np.ptp(vp, axis=0).max())
            pts = pack.surface_samples(np.asarray(vp, float), vt_, max(size / 60, 0.0005))   # the surface, not its
        except Exception:  # noqa: BLE001 - no geometry: treat as not round              # vertices (a hex head has 12)
            pts = np.zeros((0, 3))
        if len(pts) >= 12:
            c = (pts.min(0) + pts.max(0)) / 2                         # the middle of its extent (a label shifts the mean)
            _, _, vt = np.linalg.svd(pts - pts.mean(0), full_matrices=False)
            best = None
            for a in vt:
                d = pts - c
                radial = d - np.outer(d @ a, a)
                u = radial @ vt[(np.argmax(np.abs(vt @ a)) + 1) % 3]
                v = radial @ np.cross(a, vt[(np.argmax(np.abs(vt @ a)) + 1) % 3])
                r, ang = np.hypot(u, v), np.arctan2(v, u)
                sector = ((ang + np.pi) / (2 * np.pi) * 16).astype(int) % 16
                rmax = np.zeros(16)
                np.maximum.at(rmax, sector, r)
                if rmax.min() <= 0:
                    continue
                spread = (rmax.max() - rmax.min()) / rmax.max()
                if spread < 0.18 and (best is None or spread < best[0]):
                    best = (spread, a / np.linalg.norm(a))
            out = None if best is None else best[1]
        self._profiles[key] = out
        return out

    _CAUSES = ("overlaps", "fell", "moved", "turned", "left", "unstable")

    def _losses(self, dyn, failed: dict) -> dict:
        """For check(): per helper call that placed some of the failing items, what it kept; sets its report's `kept`."""
        import re

        out = {}
        for i, r in enumerate(self.reports):
            mine = [b for b in dyn if b.meta.get("call") == i]
            gone = [failed[b.name] for b in mine if b.name in failed]
            if not mine:
                continue
            r.kept = len(mine) - len(gone)                         # earlier checks' removals are already gone
            if not gone:
                continue
            removed: dict[str, int] = {}
            for why in gone:
                cause = next((c for c in self._CAUSES if re.search(rf"\b{c}\b", why)), "failed")
                removed[cause] = removed.get(cause, 0) + 1
            out[f"{r.policy} #{i + 1}" + (f" on {r.on}" if r.on else "")] = {"kept": r.kept, "of": r.placed,
                                                                              "removed": removed}
        return out

    def check(self, push: float = 1.5, max_overlap: float = 0.003, max_drop: float = 0.05, max_move: float = 0.08,
              max_turn: float = 30.0, probe_move: float = 0.02, probe_turn: float = 10.0, remove: bool = False,
              engine: str | None = None, explain: bool | None = None, rest: float = 2.0) -> dict:
        """After `settle()`: every placed item tested, whatever policy placed it. An item fails when it still
        overlaps something by more than `max_overlap` m; when it fell (`max_drop` m below where it was placed) or,
        except hung items which swing on their hooks, moved more than `max_move` m while settling, or, for arranged
        items (rows, shelves, stacks, pallet layers), turned more than `max_turn` degrees (loose items, filled or
        scattered, may turn as they settle); when it left the thing it was placed on or in (its centre no longer over
        it); and when the simulation became unstable (nothing was tested). An item `fill()` placed is judged by its
        bin (the container, part or compartment of that call): still inside it, it passes however far it sank into
        the pile or rolled; in another bin or under its own, it fails ("left the bin it was placed in"). For a round object (a screw, a bolt, a can:
        round about one of its axes) rolling about that axis does not count as turning, only the tilt of the axis.

        Then the scene is bumped (a short push of `push` m/s² in four directions) and rests again, and it is KEPT as
        the bump leaves it: the saved scene is one a bump has already shaken down, so a bump in the simulation moves
        nothing. A loose item that shifts or turns in its pile is fine; an item the bump tips over, drops or takes out
        of its holder fails ("after a bump: ..."). Round loose items (filled, scattered or poured: an egg, an apple, a
        can on its side) are held through the bump, gravity only: any push rolls a ball, which says nothing of a
        starting scene. A second bump then only verifies: an item it still moves more than
        `probe_move` m or `probe_turn` degrees is reported in "unsettled" (not failed, not removed), and that bump is
        undone. Each bump ends with `rest` seconds of rest (the scene is kept only at rest). `remove=True` takes the
        failing items out of the scene, then rests it again (`rest` s) so nothing is left leaning on a removed item (what that rest makes fail is taken out too, and the scene rests again). `engine` as in `settle()`. `explain`: when the bump makes items fail, it is run
        again one push at a time to say which way each is thrown (four more short simulations; they change no
        result). By default only in scenes of up to
        EXPLAIN_UP_TO (300) placed objects, where they take seconds; True or False decides. Returns {"ok": bool, "passed": [...], "failed": {name: reason}, "holders": {...},
        "unsettled": {name: what the second bump did}, "calls": {...}}.
        "calls" names each helper call that lost items here, as "<helper> #<n> on <holder>" (n: its place in
        `Scene.reports`, from 1): {"kept", "of", "removed": {cause: count}}; that call's report gets `kept`. A call
        that keeps few of what it placed (eggs off a shallow tray, cartons out of a door bin) is a fault in how it was
        used, not a detail: fix the call.

        Holders freed with `release()` are tested as well, from where they were released: one fails when it fell,
        slid more than `max_move` m or tipped more than `max_turn` degrees, the bump included; the items placed in it
        fail when they left it. "holders" gives each released holder's result: {"ok", "moved_cm", "turned_deg",
        "kept", "of", "why"}. A failing holder is reported, never removed (its items would be left in the air)."""
        import numpy as np

        dyn = self.placed()
        # Each item's round axis on its own (numpy releases the GIL on the large arrays): the same results, in parallel
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as ex:
            axes = dict(zip([b.name for b in dyn], ex.map(self._round_axis, dyn)))

        def turned(b, A, B):
            """Degrees between two poses of b. A round object (a screw, a can) rolling about its own axis looks and
            rests the same, so for it only the tilt of that axis counts."""
            a = axes[b.name]
            if a is not None:
                return float(np.degrees(np.arccos(np.clip(float((A[:3, :3] @ a) @ (B[:3, :3] @ a)), -1, 1))))
            return float(np.degrees(np.arccos(np.clip((np.trace(A[:3, :3].T @ B[:3, :3]) - 1) / 2, -1, 1))))

        settled = {b.name: b.pose.copy() for b in dyn}               # as settle() left them, before the bump
        # Round loose items (an egg, an apple, a can scattered on its side) are held through the bump: they feel
        # gravity only. At rest under gravity they are a fine starting scene, and any push rolls a ball.
        hold = {b.name for b in dyn if axes[b.name] is not None and b.meta.get("policy") in LOOSE}
        homes = {m[0].uid: holder for holder, marks in self._marks.values() for m in marks}
        by_name = {b.name: b for b in self.bodies if b.static}
        spans = {}

        def in_bin(b) -> bool | None:
            """For an item fill() placed: True when its centre is still over the inside of the bin it was put in
            (the container, part or compartment of that call, or within 2 cm of it: on a wall's top, against a
            divider) and above that bin's own floor; False when it is elsewhere; None when the bin is gone."""
            home = b.meta.get("bin")
            holder = next((x for x in self.bodies if x.uid == home["holder"]), None) if home else None
            pts = b.mesh()[0]
            if holder is None or not len(pts):
                return None
            c = (pts.min(0) + pts.max(0)) / 2
            if holder.meta.get("released"):                             # the bin as it was when filled
                M = home["pose"] @ np.linalg.inv(holder.pose)
                c = M[:3, :3] @ c + M[:3, 3]
            if home.get("frame") is not None:                           # its cells are in the holder's frame
                c = home["frame"][:3, :3] @ c + home["frame"][:3, 3]
            inside, r_ = home["inside"], home["res"]
            i, j = int(np.floor((c[0] - home["x0"]) / r_)), int(np.floor((c[2] - home["z0"]) / r_))
            nz, nx = inside.shape
            k = int(math.ceil(0.02 / r_))
            near = inside[max(0, j - k): max(0, j + k + 1), max(0, i - k): max(0, i + k + 1)]
            if not (near.size and near.any()):
                return False
            under = home["top"][j, i] if 0 <= i < nx and 0 <= j < nz else -np.inf
            return bool(c[1] > (under if np.isfinite(under) else home["floor"]))

        def judge(b, after_bump: bool) -> str | None:
            """Why b fails where it is now (None: it does not): fell, moved far, an arranged item turned, or it left
            what it was placed on or in (its centre no longer over it)."""
            at = b.meta.get("placed_at", b.pose)
            policy = b.meta.get("policy")
            when = "after a bump: " if after_bump else ""
            if policy == "hang":
                start = b.meta.get("start", at)
                if start[1, 3] - b.pose[1, 3] > max_drop:
                    return f"{when}fell off its hooks ({(start[1, 3] - b.pose[1, 3]) * 100:.0f} cm, limit {max_drop * 100:.0f})"
                return None
            drop = float(at[1, 3] - b.pose[1, 3])
            move = float(np.linalg.norm(b.pose[:3, 3] - at[:3, 3]))
            # A filled item still in its bin is where it was put, however far it sank into the pile or rolled
            # inside: fill() sets items on a map of columns, and the hollows under round ones close when they rest.
            where = in_bin(b) if policy == "fill" and b.meta.get("bin") else None
            if where is True:
                return None
            if drop > max_drop:
                return f"{when}fell {drop * 100:.0f} cm (limit {max_drop * 100:.0f})"
            if move > max_move:
                return f"{when}moved {move * 100:.0f} cm {'from where it was placed' if after_bump else 'while settling'} (limit {max_move * 100:.0f})"
            if policy not in LOOSE and turned(b, at, b.pose) > max_turn:
                # Arranged items (rows, stacks, layers) must keep the pose they were given; loose ones (filled or
                # scattered) may turn as they settle into place: what is saved is where they came to rest.
                return f"{when}turned {turned(b, at, b.pose):.0f} degrees {'' if after_bump else 'while settling '}(limit {max_turn:.0f})"
            if where is False:                                        # in the next bin, or under its own
                return f"{when}left the bin it was placed in"
            # Still on (or in) what it was placed on: its centre over the holder, not below it. An item that slid off
            # sideways onto something else of the same height neither fell nor, if the holder is small, moved far.
            home = homes.get(b.uid) or by_name.get(b.meta.get("pour_on"))
            if home is None or not any(home is x for x in self.bodies):
                return None
            if home.uid not in spans:
                hp = home.mesh()[0]
                spans[home.uid] = (hp.min(0), hp.max(0)) if len(hp) else None
            pts = b.mesh()[0]
            if spans[home.uid] is None or not len(pts):
                return None
            (lo, hi), c = spans[home.uid], (pts.min(0) + pts.max(0)) / 2
            if c[0] < lo[0] or c[0] > hi[0] or c[2] < lo[2] or c[2] > hi[2] or pts.max(0)[1] < lo[1]:
                return f"{when}left {home.name}, where it was placed"
            return None

        failed = {b.name: why for b in dyn if (why := judge(b, False))}
        # The bump: a short pull each way, then rest. Overlaps are measured at its start (the settled scene). What the
        # bump leaves is kept: the scene is saved as it rests after a bump, so a bump in the simulation moves nothing.
        pulls = []
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            pulls += [(0.25, (push * dx, push * dy, 0.0)), (0.25, (0.0, 0.0, 0.0))]
        self.settle(seconds=rest, _pulls=pulls, _hold=hold, engine=engine)   # the bump, then a full rest: kept
        self.reports.pop()                                            # the bump is not a settle of the scene
        if getattr(self, "_unstable", False):                          # the bump test proved nothing
            for b in dyn:
                failed.setdefault(b.name, "not tested: the simulation became unstable (see settle's warning)")
        for names, d in self._all_overlaps.items():                    # every pair, not only the worst 8 listed
            if d < -max_overlap:
                for nm in names.split(" / "):
                    if nm != "fixed":
                        failed.setdefault(nm, f"overlaps by {d * 1000:.0f} mm (limit {max_overlap * 1000:.0f} mm)")
        fragile = set()                                                # what the bump made fail: tipped, fell, left
        for b in dyn:
            if b.name not in failed and (why := judge(b, True)):
                failed[b.name] = why
                fragile.add(b.name)
        bumped = {b.name: b.pose.copy() for b in dyn}
        if fragile and (explain if explain is not None else len(dyn) <= EXPLAIN_UP_TO):
            self._explain_fragile(dyn, fragile, failed, settled, turned, push, probe_move, probe_turn, engine, hold)
            for b in dyn:
                b.pose[:] = bumped[b.name]
        elif fragile:
            log.info("check: %d objects fail after a bump of %d; which way each is thrown is not worked out (four more "
                     "bump tests): check(explain=True) for it", len(fragile), len(dyn))
        if getattr(self, "_stage", None) is not None:
            self._stage_poses_in()
        # A second bump, from where the first left everything: it must move nothing much. It only checks (an item that
        # still moves is reported in "unsettled", not failed), and is undone.
        self.settle(seconds=rest, _pulls=pulls, _hold=hold, engine=engine)   # rest to rest: what a bump changes
        self.reports.pop()
        unsettled = {}
        for b in dyn:
            p0 = bumped[b.name]
            if b.name not in failed:
                mv, tr = float(np.linalg.norm(b.pose[:3, 3] - p0[:3, 3])), turned(b, p0, b.pose)
                hang_off = b.meta.get("policy") == "hang" and p0[1, 3] - b.pose[1, 3] > probe_move
                if hang_off or (b.meta.get("policy") != "hang" and (mv > probe_move or tr > probe_turn)):
                    unsettled[b.name] = (f"a second bump moves it {mv * 100:.1f} cm, turns it {tr:.0f} degrees "
                                         f"(limits {probe_move * 100:.0f} cm, {probe_turn:.0f} degrees)")
            b.pose[:] = p0                                            # undo the second bump
        holders = {}
        for h in (b for b in dyn if b.meta.get("released")):
            at, now = h.meta["placed_at"], bumped[h.name]
            n_in = [n for n in h.meta["contents"] if any(n == b.name for b in dyn)]
            lost = [n for n in n_in if n in failed]
            holders[h.name] = {"ok": h.name not in failed and not lost,
                               "moved_cm": round(float(np.linalg.norm(now[:3, 3] - at[:3, 3])) * 100, 1),
                               "turned_deg": round(turned(h, at, now), 1), "kept": len(n_in) - len(lost),
                               "of": len(n_in), "why": failed.get(h.name, "")}
        gone = set(failed) - set(holders) if remove else set()       # a holder is reported, never taken out
        if gone:
            if getattr(self, "_stage", None) is not None:
                for b in dyn:
                    if b.name in gone and self._prims.get(b.uid):
                        self._stage[0].GetPrimAtPath(self._prims[b.uid]).SetActive(False)
            self.bodies = [b for b in self.bodies if b.static or b.name not in gone]
            self._marks_stale = True                                  # their place is free again
        if getattr(self, "_stage", None) is not None:
            self._stage_poses_in()                                    # as the first bump left them
        rounds = 0
        while gone:                                                   # what leaned on a removed item rests again
            again = self.settle(seconds=rest, engine=engine)
            self.reports.pop()
            rounds += 1
            log.info("check: rested again after taking out %d (moved max %.1f mm)", len(gone),
                     1000 * float(again.get("max_moved", 0.0) or 0.0))
            if rounds > 3:                                            # the saved scene always follows a rest
                break
            # That rest is the saved scene: judged again, so nothing it moves (an item a removed one held) is saved
            # fallen; what fails now is taken out and the scene rests once more (up to three times).
            late = {b.name: f"after the final rest: {why}" for b in dyn
                    if b.name not in failed and any(b is x for x in self.bodies) and (why := judge(b, False))}
            failed.update(late)
            gone = set(late)
            if late:
                if getattr(self, "_stage", None) is not None:
                    for b in dyn:
                        if b.name in late and self._prims.get(b.uid):
                            self._stage[0].GetPrimAtPath(self._prims[b.uid]).SetActive(False)
                self.bodies = [b for b in self.bodies if b.static or b.name not in late]
                self._marks_stale = True
        passed = [b.name for b in dyn if b.name not in failed]
        calls = self._losses(dyn, failed)
        out = {"ok": not failed, "passed": passed, "failed": failed, "holders": holders, "unsettled": unsettled,
               "calls": calls}
        self.reports.append(Report("check", len(passed), len(failed), [f"{k}: {v}" for k, v in failed.items()]))
        log.info("check: %d passed, %d failed%s", len(passed), len(failed), " (removed)" if remove and failed else "")
        for k, v in failed.items():
            log.warning("check: %s %s", k, v)
        for k, v in calls.items():
            log.warning("check: %s kept %d of %d (%s)", k, v["kept"], v["of"],
                        ", ".join(f"{n} {c}" for c, n in v["removed"].items()))
        if unsettled:
            log.warning("check: %d still move at a second bump (reported, not failed): %s", len(unsettled),
                        ", ".join(sorted(unsettled)[:8]))
        if holders:
            bad = [k for k, v in holders.items() if not v["ok"]]
            log.info("check: %d released holders, %d hold everything they carry and stay put%s", len(holders),
                     len(holders) - len(bad), f"; not: {', '.join(bad[:8])}" if bad else "")
        return out

    def _explain_fragile(self, dyn, fragile, failed, settled, turned, push, probe_move, probe_turn, engine, hold=()):
        """Why items failed the bump test (logged at DEBUG; the WARNING lines say which way it was thrown): the bump again,
        one push at a time (4 short extra simulations, only when something is fragile), the items next to each
        fragile one (colliders within 3 mm), and the fragile items that touch each other as one group (a row
        of tall bottles tipping like dominoes)."""
        import numpy as np

        by = {b.name: b for b in dyn}
        # Each push moves the holder (physics frame, Z up: registry (x, y, z) -> (x, -z, y)); the items feel the opposite,
        # so a push is named by where it throws them, in the registry frame (front +Z, right +X seen from the front).
        names = {(1, 0): "to the left", (-1, 0): "to the right", (0, 1): "to the front", (0, -1): "to the back"}
        worst: dict[str, list] = {n: [] for n in fragile}
        if getattr(self, "_stage", None) is not None:
            self._stage_poses_in()                                    # each push starts from the settled scene
        for (dx, dy), label in names.items():
            self.settle(seconds=0.5, _pulls=[(0.25, (push * dx, push * dy, 0.0)), (0.25, (0.0, 0.0, 0.0))],
                        _hold=hold, engine=engine)
            self.reports.pop()
            for n in fragile:
                b = by[n]
                mv = float(np.linalg.norm(b.pose[:3, 3] - settled[n][:3, 3]))
                tr = turned(b, settled[n], b.pose)
                if mv > probe_move or tr > probe_turn:
                    worst[n].append((tr / probe_turn + mv / probe_move, label, f"{label}: {mv * 100:.1f} cm, {tr:.0f} deg"))
            for b in dyn:
                b.pose[:] = settled[b.name]
            if getattr(self, "_stage", None) is not None:
                self._stage_poses_in()
        boxes = {}
        for b in dyn:
            pts = b.mesh()[0]
            if len(pts):
                boxes[b.name] = (pts.min(0), pts.max(0))
        near = {n: [] for n in fragile}
        for n in fragile:
            if n not in boxes:
                continue
            lo, hi = boxes[n]
            for m, (lo2, hi2) in boxes.items():
                if m != n and np.all(lo2 <= hi + 0.003) and np.all(lo <= hi2 + 0.003):
                    near[n].append(m)
        for n in sorted(fragile):
            pushes = "; ".join(t for _, _, t in worst[n]) or "only the four pushes in a row, none alone"
            failed[n] += f", worst when thrown {max(worst[n])[1]}" if worst[n] else ""
            log.debug("check: %s fails the bump when thrown %s; next to it: %s", n, pushes, ", ".join(sorted(near[n])) or "nothing")
        groups, seen = [], set()                                     # fragile items touching each other
        for n in sorted(fragile):
            if n in seen:
                continue
            group, todo = [], [n]
            seen.add(n)
            while todo:
                k = todo.pop()
                group.append(k)
                for m in near.get(k, ()):
                    if m in fragile and m not in seen:
                        seen.add(m)
                        todo.append(m)
            if len(group) > 1:
                groups.append(sorted(group))
        for g in groups:
            policies = sorted({str(by[k].meta.get("policy")) for k in g})
            log.warning("check: %d touching items fail the bump together (%s): %s", len(g), "/".join(policies), ", ".join(g))

    @_in_frame
    def stack(self, surface: Body, items: Iterable["Instance"], at, part=None, yaw_deg: float = 0.0,
              level: dict | None = None) -> Report:
        """One item on top of the other at `at` = (x, z) in the holder's frame, on the holder's top layer or on one `level` from shelves():
        each comes to rest on what is already there, so plates
        stack and bowls nest by their own shapes. `yaw_deg` turns the items about the vertical from as made, in the
        holder's frame (the holder's turn added), the same way as `add(yaw_deg=)`: a single item with `at` and `yaw_deg` is how a script sets one object at an
        exact spot and direction (a fork beside a plate, its handle towards the seat). The footprint of the turned
        item is centred on `at`. Each item rests on what the scene's map has under it there (the surface, objects
        already placed by any helper, other fixed things); one that something overhead would hold down is skipped."""
        grid = self._grid(surface, part, height_limit=1e9, level=level)
        placed = skipped = 0
        notes = []
        for inst in items:
            prof = self._upright(inst, turn=yaw_deg)[0]
            I = int(round((at[0] - grid.x0 - prof.grid.nx * grid.res / 2) / grid.res))
            J = int(round((at[1] - grid.z0 - prof.grid.nz * grid.res / 2) / grid.res))
            rest, why = self._rest_in_column(grid, prof, I, J)
            if rest is None:
                skipped += 1
                notes.append(f"{inst.slug.split('/')[-1]}: at x {at[0] * 1000:.0f}, z {at[1] * 1000:.0f} mm: {why}")
                continue
            spot = dict(profile=prof, I=I, J=J, rest=rest)
            pack.raise_surface(grid, spot)
            self._occupy(surface, self._place(inst, prof.rot, self._origin(grid, prof, I, J, rest + 0.0005), "stack"),
                         grid, spot)
            log.debug("stack: %s: %s at y %.3f (%d on the stack)", surface.name, inst.slug.split("/")[-1], rest + prof.base,
                      placed + 1)
            placed += 1
        r = Report("stack", placed, skipped, notes)
        self._report(r, on=surface.name)
        return r

    @_in_frame
    def compartments(self, container: Body, part=None, min_area: float = 0.002, min_width: float = 0.02,
                     level: dict | None = None) -> list[dict]:
        """The separate pockets of a container (the compartments of a cutlery tray, the cells of a crate, the bins
        of a produce table), found from the scene map: areas of floor that walls enclose, its own walls and those of
        any fixed thing set in it (an organiser in a drawer). A pocket's floor is one continuous surface, at its own
        height: level or sloping (a raked bin), slatted (gaps up to about 1.2 cm are closed), each pocket as deep as
        it is. What stands higher than the floor around it (a divider's top, a rim board) is no pocket. Items
        already placed are not walls. A pocket is at least `min_area` and holds a `min_width` square (not the strip
        between an insert and the walls). Each: id, x/z extent, area, floor height (its median), depth (its lowest
        walls over its floor), level (the one it was found on: `fill(region=)` fills it there), sorted left to right then back to front. `fill(region=)` heaps a pocket up to a level
        top set from its own floor and walls. Seen from above: a pocket under another level of the holder (a rack's lower
        tiers) is found only where nothing covers it, unless `level` (from shelves()) names that level: then the
        pockets of that level, under whatever is over it."""
        import numpy as np

        g = self._grid(container, part, level=level)
        mapped, ceil = self._container_map(g, container, part, placed=False)
        top = np.where(np.isfinite(mapped.surface), np.maximum(g.top, mapped.surface), g.top)
        # Narrow gaps in a floor (between slats, at a joint) are closed at the level of what is around them.
        k = max(1, int(math.ceil(0.006 / g.res)))
        closed = pack._disk_filter(pack._disk_filter(top, k, np.maximum), k, np.minimum)
        step = 0.006                                # between two cells of one floor; a wall is a sharper step
        top = np.where(closed > top + step, closed, top)
        low = (~g.outside) & np.isfinite(top)
        if ceil is not None:                       # a wall of a fixed thing set in it (it stands on its own floor)
            low &= ~(ceil < top + 0.02)
        label = np.zeros(low.shape, dtype=int)
        out, n = [], 0
        reach, thick = int(math.ceil(0.06 / g.res)), int(math.ceil(0.03 / g.res))
        rims = {}
        for j0, i0 in zip(*np.nonzero(low)):
            if label[j0, i0]:
                continue
            n += 1
            stack, cells = [(j0, i0)], []
            label[j0, i0] = n
            up = down = 0                                             # its edge: steps up (walls) and down
            walls, tops = [], []                                      # each wall: over the floor at its foot, its top
            while stack:
                j, i = stack.pop()
                cells.append((j, i))
                for dj, di in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    jj, ii = j + dj, i + di
                    here = 0 <= jj < g.nz and 0 <= ii < g.nx and np.isfinite(top[jj, ii])
                    dy = top[jj, ii] - top[j, i] if here else -np.inf
                    if abs(dy) <= step:
                        if low[jj, ii] and not label[jj, ii]:
                            label[jj, ii] = n
                            stack.append((jj, ii))
                        continue
                    # The floor's edge. A wall may stand a little further out, past a slot or a lower ledge (a
                    # crate's floor stopping short of its sides): looked for up to 6 cm away.
                    for m in range(1, reach + 1):
                        jj, ii = j + m * dj, i + m * di
                        if not (0 <= jj < g.nz and 0 <= ii < g.nx):
                            break
                        if top[jj, ii] > top[j, i] + step:
                            up += 1
                            h = top[jj, ii]                           # the wall's top: as far as it keeps rising
                            for m2 in range(m + 1, m + 1 + thick):
                                j2, i2 = j + m2 * dj, i + m2 * di
                                if not (0 <= j2 < g.nz and 0 <= i2 < g.nx) or not top[j2, i2] >= h:
                                    break
                                h = top[j2, i2]
                            walls.append(h - top[j, i])
                            tops.append(h)
                            break
                    else:
                        down += here
            if 2 * down > up:                                         # stands above what is around it: a wall's top
                for j, i in cells:
                    label[j, i] = -1
                continue
            area = len(cells) * g.res ** 2
            if area < min_area:
                continue
            cj, ci = np.array(cells).T
            mask = np.zeros((cj.max() - cj.min() + 1, ci.max() - ci.min() + 1), bool)
            mask[cj - cj.min(), ci - ci.min()] = True
            k = max(1, int(np.ceil(min_width / g.res)))               # a k x k square fits somewhere in it
            if mask.shape[0] < k or mask.shape[1] < k:
                continue
            c = np.pad(np.cumsum(np.cumsum(mask, 0), 1), ((1, 0), (1, 0)))
            if not ((c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) == k * k).any():
                continue                                               # a strip (the gap around an insert)
            # For fill(region=): the highest point of its floor (of the floor's own plane: the back of a raked bin)
            # and the top of its lowest walls. A floor that is no plane keeps the holder's rim.
            A = np.c_[ci, cj, np.ones(len(ci))]
            plane, *_ = np.linalg.lstsq(A, top[cj, ci], rcond=None)
            flat = float(np.sqrt(np.mean((A @ plane - top[cj, ci]) ** 2))) <= 0.005
            depth = float(np.percentile(walls, 5)) if walls else 0.0
            if flat and depth > 0:
                rims[n] = (float((A @ plane).max()), float(np.percentile(tops, 5)))
            out.append(dict(id=n, area=round(area, 4), floor=float(np.median(top[cj, ci])), depth=round(depth, 4),
                            x=(g.x0 + ci.min() * g.res, g.x0 + (ci.max() + 1) * g.res),
                            z=(g.z0 + cj.min() * g.res, g.z0 + (cj.max() + 1) * g.res)))
        lv = self._one_level(container, level)
        for c in out:                              # fill(region=c) works on the level it was found on
            c["level"] = lv
        self._labels = getattr(self, "_labels", {})
        self._labels[(container.uid, _part_key(container, part), _level_key(lv))] = label
        self._rims = getattr(self, "_rims", {})
        self._rims[(container.uid, _part_key(container, part), _level_key(lv))] = rims
        out = sorted(out, key=lambda c: (round(c["x"][0], 2), c["z"][0]))
        log.debug("compartments: %s: %d found%s%s", container.name, len(out), ": " if out else
                  f" (none over {min_area * 1e4:.0f} cm2)", "; ".join(
                      f"{c['id']}: {round((c['x'][1] - c['x'][0]) * 1000)} x {round((c['z'][1] - c['z'][0]) * 1000)} mm"
                      for c in out))
        return out

    def _region_grid(self, container: Body, part, height_limit, region: dict):
        import numpy as np

        lk = _level_key(region.get("level"))
        key = (container.uid, _part_key(container, part), height_limit, "region", region["id"], lk)
        if key not in self._grids:
            base = self._grid(container, part, height_limit, region.get("level"))
            label = self._labels.get((container.uid, _part_key(container, part), lk)) if hasattr(self, "_labels") else None
            if label is None:
                raise ValueError(f"fill: region= must come from compartments({container.name}, part=...) called "
                                 f"with the same part as this fill()")
            mine = label == region["id"]
            g = pack.ContainerGrid(base.x0, base.z0, base.nx, base.nz, base.res, base.top, base.bot,
                                   np.where(mine, base.surface, np.inf), base.outside, base.rim,
                                   base.floor, int(mine.sum()), base.own_ceiling)
            self._keep(key, g, container)
        return self._grids[key]

    SHELF_WIDTH = 0.05       # m: a level holds a square this wide (a wall's top edge, a rail, a frame's bar do not)
    LEVEL_JOIN = 0.005       # m: support areas this close in height are one level...
    LEVEL_COVER = 0.25       # ...if together they cover this share of their outline (not the feet at a rack's ends)
    HEAPS = {"neat": 1.0, "piled": 1.5, "overpiled": 3.0}  # fill(region=, heap=): item heights over the floor's top

    def _region_level(self, container: Body, part, region: dict, items, heap="piled") -> float | None:
        """The level top (world y) a compartment is heaped to: `heap` item heights over the highest point of its
        floor, so the deep end of a raked bin takes several layers, held by its front board, and the shallow end
        one; never under its lowest wall (a level, deep pocket fills to its walls). None: its floor is no plane,
        or the items have no size: the holder's rim."""
        if isinstance(heap, str) and heap not in self.HEAPS:
            raise ValueError(f"fill: heap= is one of {', '.join(self.HEAPS)} or a number of item heights, not {heap!r}")
        heap = self.HEAPS[heap] if isinstance(heap, str) else float(heap)
        fit = getattr(self, "_rims", {}).get((container.uid, _part_key(container, part),
                                              _level_key(region.get("level"))), {}).get(region["id"])
        tall = [i.dimensions.size[1] for i in items if getattr(i, "dimensions", None) is not None]
        if fit is None or not tall:
            return None
        back, wall = fit
        return max(back + heap * max(tall) + 0.012, wall)

    @_in_frame
    def palletize(self, pallet: Body, boxes: Iterable["Instance"], height_limit: float = 1.2, gap: float = 0.002,
                  tolerance: float = 0.15) -> Report:
        """Build boxes up in flat layers on a pallet, as a palletizing robot does: biggest first; each layer made of
        boxes of about the same height (within `tolerance`), packed as rectangles on the deck's footprint (found from
        the pallet's geometry), each turned 0 or 90 degrees and aligned with the pallet's edges (each layer the
        arrangement that holds the most: mixed turns, or all turned the same way); the next layer on
        top, until `height_limit` above the deck. A box in an upper layer needs 70% of its footprint on boxes of the
        layer below. Anything over the pallet (fixed, or objects other helpers put there) must clear the boxes. Boxes that fit nowhere are skipped (the next
        pallet's)."""
        import numpy as np

        self._need_yaw("palletize", pallet)                           # boxes are laid along the pallet's sides
        g = self._grid(pallet, None, height_limit=1e9)
        finite = np.isfinite(g.top)
        if not finite.any():
            raise ValueError(f"palletize: {pallet.name} has no surface to build on")
        top = float(np.percentile(g.top[finite], 95))                 # deck boards are not quite level (wood)
        jj, ii = np.nonzero(finite)                                    # the deck covers the pallet's whole outline
        x0, x1 = g.x0 + ii.min() * g.res, g.x0 + (ii.max() + 1) * g.res
        z0, z1 = g.z0 + jj.min() * g.res, g.z0 + (jj.max() + 1) * g.res
        items = sorted(boxes, key=lambda b: (-b.dimensions.size[1], -b.dimensions.size[0] * b.dimensions.size[2]))
        base, placed, layers = top, 0, 0
        stands = g.surface[finite]
        if stands.size and float(stands.max()) > top + 0.005:         # something is on the deck already (an earlier
            base = float(stands.max())                                # call, another helper): the next layer goes on it
        below: list[tuple[float, float, float, float]] = []            # the layer underneath, as rectangles
        own = frozenset(m[0].uid for m in self._marks.get(pallet.uid, (None, []))[1])
        ceiling = self._free_above(g, 0, g.nx, 0, g.nz, top + height_limit + 0.1, skip=own)   # anything over the
        # pallet but its own load: fixed things, other holders' objects
        log.debug("palletize: %s: deck %d x %d mm at y %.3f, up to %d mm above it, %d boxes", pallet.name,
                  round((x1 - x0) * 1000), round((z1 - z0) * 1000), top, round(height_limit * 1000), len(items))
        stop = "every box placed"

        def headroom(fx, fz, bw, bd):
            """The lowest thing over a footprint (inf: nothing), the pallet's own load aside."""
            i0, i1 = int((fx - g.x0) / g.res), int(math.ceil((fx + bw - g.x0) / g.res))
            j0, j1 = int((fz - g.z0) / g.res), int(math.ceil((fz + bd - g.z0) / g.res))
            c = ceiling[max(0, j0):max(0, j1), max(0, i0):max(0, i1)]
            return float(c.min()) if c.size else math.inf

        def supported(fx, fz, bw, bd):
            """Share of a footprint resting on the boxes of the layer below (the deck counts as full support)."""
            if not layers:
                return 1.0
            area = sum(max(0.0, min(fx + bw, ox + ow) - max(fx, ox)) * max(0.0, min(fz + bd, oz + od) - max(fz, oz))
                       for ox, oz, ow, od in below)
            return area / (bw * bd)

        while items:
            h = items[0].dimensions.size[1]
            if base + h > top + height_limit:
                stop = f"height limit: the next layer ({h * 1000:.0f} mm boxes) would top {height_limit * 1000:.0f} mm"
                break
            layer = [b for b in items if b.dimensions.size[1] >= h * (1 - tolerance)]
            def plan(turns, need):
                """Where each box of the layer goes, `turns` the turns tried (0, 90), `need` the share of each footprint
                on the layer below, each box at a free rectangle's first corner, else at its others:
                [(box, x, z, w, d, turn)]."""
                free = [(x0, z0, x1 - x0, z1 - z0)]                     # maximal free rectangles (x, z, w, d)
                out = []
                for b in layer:
                    w, _, d = b.dimensions.size
                    best = None
                    for corners in ((0,), (1, 2, 3)):                  # the other corners only if the first fits nowhere
                        for fx, fz, fw, fd in free:
                            for bw, bd, turn in ((w, d, 0), (d, w, 90)):
                                if turn not in turns or bw + gap > fw + 1e-9 or bd + gap > fd + 1e-9:
                                    continue
                                score = min(fw - bw, fd - bd)          # best short-side fit
                                if best is not None and score >= best[0]:
                                    continue
                                at = ((fx, fz), (fx + fw - bw - gap, fz), (fx, fz + fd - bd - gap),
                                      (fx + fw - bw - gap, fz + fd - bd - gap))
                                for cx, cz in (at[k] for k in corners):
                                    if supported(cx, cz, bw, bd) >= need \
                                            and base + b.dimensions.size[1] <= headroom(cx, cz, bw, bd) - 0.005:
                                        best = (score, cx, cz, bw + gap, bd + gap, turn)
                                        break
                        if best is not None:
                            break
                    if best is None:
                        continue
                    _, fx, fz, bw, bd, turn = best
                    rect = (fx, fz, bw, bd)
                    new_free = []                                      # split every free rectangle the box overlaps
                    for f in free:
                        if rect[0] >= f[0] + f[2] or rect[0] + rect[2] <= f[0] or rect[1] >= f[1] + f[3] or rect[1] + rect[3] <= f[1]:
                            new_free.append(f)
                            continue
                        if rect[0] > f[0]:
                            new_free.append((f[0], f[1], rect[0] - f[0], f[3]))
                        if rect[0] + rect[2] < f[0] + f[2]:
                            new_free.append((rect[0] + rect[2], f[1], f[0] + f[2] - rect[0] - rect[2], f[3]))
                        if rect[1] > f[1]:
                            new_free.append((f[0], f[1], f[2], rect[1] - f[1]))
                        if rect[1] + rect[3] < f[1] + f[3]:
                            new_free.append((f[0], rect[1] + rect[3], f[2], f[1] + f[3] - rect[1] - rect[3]))
                    free = [f for f in new_free if not any(o is not f and o[0] <= f[0] and o[1] <= f[1] and
                                                           o[0] + o[2] >= f[0] + f[2] and o[1] + o[3] >= f[1] + f[3]
                                                           for o in new_free)]
                    out.append((b, fx, fz, bw, bd, turn))
                return out

            # The layer that holds the most boxes: mixed turns, or every box turned the same way (a 2 x 2 of
            # cartons that mixed turns would leave at 3), the latter only with each box 85% on the layer below.
            spots = max((plan(t, n) for t, n in (((0, 90), 0.7), ((0,), 0.85), ((90,), 0.85))), key=len)
            done = []
            for b, fx, fz, bw, bd, turn in spots:
                a = math.radians(turn)
                R = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
                c = np.array(b.dimensions.center)
                lo = np.array(b.dimensions.min)
                want = np.array([fx + (bw - gap) / 2, base + 0.001, fz + (bd - gap) / 2])   # footprint centre, bottom
                origin = want - R @ np.array([c[0], lo[1], c[2]])
                self._occupy(pallet, self._place(b, R, tuple(origin), "palletize", layer=layers))
                done.append((b, (fx, fz, bw - gap, bd - gap)))
                placed += 1
            if not done:
                stop = (f"no box of layer {layers + 1} fits ({len(layer)} tried: {h * 1000:.0f} mm and within "
                        f"{tolerance:.0%}; 70% support on the layer below, under anything overhead)")
                break
            placed_now = [b for b, _ in done]
            log.debug("palletize: %s: layer %d at y %.3f: %d boxes (%d of that height left for later layers)",
                      pallet.name, layers + 1, base, len(done), len(layer) - len(done))
            for p in placed_now:                                       # one entry per box placed: the same object
                items.pop(next(k for k, b in enumerate(items) if b is p))   # given twelve times is twelve boxes
            base += max(b.dimensions.size[1] for b in placed_now)
            below = [r for _, r in done]
            layers += 1
        r = Report("palletize", placed, len(items), [f"{layers} layers"] + ([f"stopped: {stop}"] if items else []))
        self._report(r, on=pallet.name)
        return r

    @_in_frame
    def shelves(self, container: Body, part=None, min_area: float = 0.01) -> list[dict]:
        """The horizontal supports inside a container, bottom up: each with its height (world y), its x/z extent and
        the clear height above it (to the next level; on the top level, to the holder's lowest geometry over it, all
        of its parts, or `inf` where nothing of it is: a counter, a rack's or a fridge's top); lowered, on the scene
        map, to a fixed thing of any body over most of the level (a board the script added, a cabinet over a
        counter). Found from
        the geometry: each level is a connected area of the holder's surfaces with open space over them (a wall, a
        rail or a thick board's underside is none; a tilted deck is one level, `y` its low edge and `rise` how much
        higher its back is), of at least `min_area`, a 5 cm square fitting in it; areas at one height are one level (the halves of a
        shelf a post splits) when they cover a quarter of their outline. Extents are in the holder's frame: the
        scene's x/z turned with the holder about its origin, so along its sides however it is turned. A front lip is looked for at the holder's front, its +Z."""
        import numpy as np

        P = _framed_pose(container)
        facing = abs(math.degrees(math.atan2(P[0, 2], P[2, 2]))) <= 1.0
        pts, tris = container.mesh(part)
        s = self._mesh_samples(pts, tris)
        # The levels: the holder's support areas (_supports: surfaces with open space over them, a tilted deck one
        # area) of at least `min_area` that hold a SHELF_WIDTH square (not a wall's top edge, not a rail).
        sup = self._supports(container, part)
        r = sup.res
        k = max(1, int(math.ceil(self.SHELF_WIDTH / r)))
        found = []                                                     # (median height, cells) per area kept
        for a in range(int(sup.area.max()) + 1 if len(sup.y) else 0):
            m = sup.area == a
            if m.sum() * r * r < min_area:
                continue
            cj, ci = sup.j[m], sup.i[m]
            mask = np.zeros((cj.max() - cj.min() + 1, ci.max() - ci.min() + 1), bool)
            mask[cj - cj.min(), ci - ci.min()] = True
            if mask.shape[0] < k or mask.shape[1] < k:
                continue
            c = np.pad(np.cumsum(np.cumsum(mask, 0), 1), ((1, 0), (1, 0)))
            if not ((c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) == k * k).any():
                continue
            found.append((float(np.median(sup.y[m])), m))
        # Areas at one height (within LEVEL_JOIN: the two halves of a shelf a post splits, a frame's four stretchers)
        # are one level, as a shelf is one level however many pieces it has.
        found.sort(key=lambda f: f[0])
        groups = []
        for y, m in found:
            if groups and y - groups[-1][0] <= self.LEVEL_JOIN:
                groups[-1][1] |= m
                groups[-1][2] += 1
            else:
                groups.append([y, m.copy(), 1])
        levels = []
        for _, m, n in groups:
            cj, ci, ys, nxt = sup.j[m], sup.i[m], sup.y[m], np.sort(sup.to_next[m])
            if n > 1 and m.sum() < self.LEVEL_COVER * (np.ptp(cj) + 1) * (np.ptp(ci) + 1):
                log.debug("shelves: %d areas at y %.3f cover %d%% of their outline: no level", n, float(ys.min()),
                          round(100 * m.sum() / ((np.ptp(cj) + 1) * (np.ptp(ci) + 1))))
                continue
            lo_y, hi_y = float(np.percentile(ys, 2)), float(np.percentile(ys, 98))
            lvl = dict(y=lo_y, x=(sup.x0 + ci.min() * r, sup.x0 + (ci.max() + 1) * r),
                       z=(sup.z0 + cj.min() * r, sup.z0 + (cj.max() + 1) * r),
                       clear=float(nxt[len(nxt) // 4]))                 # to the level above, where it covers this one
            if hi_y - lo_y > 0.004:                                    # a tilted deck: from its low edge up
                lvl["rise"] = hi_y - lo_y
            levels.append(lvl)
        levels.sort(key=lambda a: a["y"])
        # Each level's extent: as found, less a strip under a bar over its edge (a door bin's), see _level_extent.
        for k_, a in enumerate(levels):
            above = levels[k_ + 1]["y"] if k_ + 1 < len(levels) else math.inf
            a["x"], a["z"] = self._level_extent(s, a["y"] - 0.003, a["y"] + a.get("rise", 0.0), above, a["x"], a["z"])
        full = None
        for a in levels:
            if math.isinf(a["clear"]) and part is not None:            # no level of the part over most of it: what
                if full is None:                                       # all of the holder's parts have over it, cell
                    full = self._supports(container)                   # by cell (a fridge's liner top is under its
                fx, fz = full.x0 + (full.i + 0.5) * r, full.z0 + (full.j + 0.5) * r   # shell; a bin's own walls at
                on = ((fx > a["x"][0]) & (fx < a["x"][1]) & (fz > a["z"][0]) & (fz < a["z"][1])   # its edges are
                      & (np.abs(full.y - a["y"]) <= a.get("rise", 0.0) + 0.01))                    # over none of it)
                if on.any():
                    over = np.sort(np.where(np.isfinite(full.to_next[on]), full.to_next[on], full.clear[on]))
                    a["clear"] = float(over[len(over) // 4]) + float(np.median(full.y[on])) - a["y"]
            # On the map, from the level's top (its own board, just above its low edge, is no ceiling): the next
            # level's own board (up to 3 cm thick) is not a lower ceiling.
            top = a.get("rise", 0.0) + 0.005
            mapped = self._clear_on_map(dict(a, y=a["y"] + top, clear=a["clear"] - top)) + top
            if mapped < a["clear"] - 0.03:
                a["clear"] = mapped
            # A lip or rail rising above the shelf near its front (glass shelves have one, wire racks a raised front
            # rail): the usable depth ends at its inner face, so items pushed to the front stand behind it.
            x0, x1 = a["x"]
            z0, z1 = a["z"]
            near = s[(s[:, 0] > x0) & (s[:, 0] < x1) & (s[:, 1] > a["y"] + 0.002) &
                     (s[:, 1] < a["y"] + min(0.04, a["clear"] - 0.01)) & (s[:, 2] > z1 - 0.06) & (s[:, 2] < z1 + 0.03)]
            if len(near) and facing:                                   # the holder's front: +Z in its frame
                a["lip"] = float(near[:, 1].max() - a["y"])
                a["z"] = (z0, min(z1, float(near[:, 2].min()) - 0.003))
        log.debug("shelves: %s: %d found%s%s", container.name, len(levels), ": " if levels else
                  f" (no flat level over {min_area * 1e4:.0f} cm2)", "; ".join(
                      f"y {a['y']:.3f} ({round((a['x'][1] - a['x'][0]) * 1000)} x {round((a['z'][1] - a['z'][0]) * 1000)} mm, "
                      f"{'open' if math.isinf(a['clear']) else '%d mm clear' % round(a['clear'] * 1000)}{', lip %d mm' % round(a['lip'] * 1000) if 'lip' in a else ''})"
                      for a in levels))
        return levels

    def _supports(self, holder: Body, part=None, min_open: float = pack.MIN_OPEN) -> "pack.Supports":
        """The holder's supports, grouped into connected areas (pack.supports, pack.support_areas): every surface of
        its shapes (the colliders, what the physics sees) with at least `min_open` of open space over it, less those
        inside one of its closed parts (a thick board's underside). Kept until the holder moves."""
        import numpy as np

        key = (holder.uid, _part_key(holder, part), "supports", round(min_open, 4), holder.pose.tobytes())
        if key not in self._grids:
            pts, tris = holder.mesh(part)
            sup = pack.supports(self._mesh_samples(pts, tris), self.res, min_open)
            idx = (list(part) if isinstance(part, (set, frozenset, list, tuple)) else
                   [k for k, (n, _, _) in enumerate(holder.parts)
                    if part is None or isinstance(part, Region) or (part(n) if callable(part) else n.startswith(part))])
            P = _framed_pose(holder)
            R, t = P[:3, :3], P[:3, 3]
            parts = [(np.asarray(holder.parts[k][1], float) @ R.T + t, holder.parts[k][2]) for k in idx]
            dropped = pack.drop_solid(sup, pack.solid_spans(parts, self.res, (sup.x0, sup.z0)))
            n = pack.support_areas(sup)
            log.debug("supports: %s: %d cells of support in %d areas (%d inside closed parts left out)", holder.name,
                      len(sup.y), n, dropped)
            self._grids[key] = sup                                      # the holder alone: nothing placed raises it
        return self._grids[key]

    def _clear_on_map(self, level: dict) -> float:
        """The clear height over a level on the scene map: the height of the lowest fixed thing, of any body, over
        at least half of the level's cells (a board added between two shelves, a cabinet set over a counter); `inf`
        where none is. What covers less of it (a housing at the back, a rail) is left to the helpers, which read
        the map cell by cell. What stands on the level is not over it."""
        import numpy as np

        r = self.res
        (x0, x1), (z0, z1), y = level["x"], level["z"], level["y"]
        nx, nz = max(1, int((x1 - x0) / r)), max(1, int((z1 - z0) / r))
        upto = y + (level["clear"] if math.isfinite(level["clear"]) else 3.0) + 0.01
        ceil, _ = self._fixed_columns(r, x0, z0, np.full((nz, nx), y), upto, rise=math.inf)
        c = float(np.median(ceil))
        return c - y if math.isfinite(c) else math.inf

    def _level_extent(self, s, y0, top, above, x, z):
        """The x/z extent of the support whose top is at `top` (its underside no lower than `y0`), grown from the
        middle extent `x`, `z` it was found with, over all of the holder's samples `s`. A cell is support where the
        holder has a face at that height and no fixed geometry of the scene is in the 3 cm above it (a wall, a lip, a
        box the script set on it); each edge moves out a row at a time while the new row is support across at least
        90 % of it, so it stops at the shelf's edge or at the first wall, and never comes in from the middle extent
        but for the strip below.
        Higher up, to 15 cm or half way to the level `above` (what hangs nearer that level, its runners, is its): a
        strip under 3 cm deep that something overhangs (the bar a door bin holds bottles with) is cut off too; a
        deeper one (under a fan housing) stays, for low items."""
        import numpy as np

        r = self.res
        at = s[(s[:, 1] >= y0) & (s[:, 1] <= top + 0.003)]
        if not len(at):
            return x, z
        x0, z0 = at[:, 0].min(), at[:, 2].min()
        nx, nz = int((at[:, 0].max() - x0) / r) + 1, int((at[:, 2].max() - z0) / r) + 1
        support = np.zeros((nx, nz), bool)
        support[((at[:, 0] - x0) / r).astype(int), ((at[:, 2] - z0) / r).astype(int)] = True
        i0, i1 = max(0, int((x[0] - x0) / r)), min(nx - 1, int((x[1] - x0) / r))
        j0, j1 = max(0, int((z[0] - z0) / r)), min(nz - 1, int((z[1] - z0) / r))
        if i0 >= i1 or j0 >= j1:
            return x, z
        box = (at[:, 0].min(), at[:, 0].max()), (at[:, 2].min(), at[:, 2].max())

        def overhung(y0_, y1_):
            """The cells under some fixed geometry of the scene between heights y0_ and y1_."""
            up = self._fixed_map().samples(r, *box, (y0_, y1_))
            g = np.zeros((nx, nz), bool)
            ok = (up[:, 0] >= x0) & (up[:, 2] >= z0) & (up[:, 0] < x0 + nx * r) & (up[:, 2] < z0 + nz * r)
            g[((up[ok, 0] - x0) / r).astype(int), ((up[ok, 2] - z0) / r).astype(int)] = True
            return g

        low = overhung(top + 0.004, top + 0.03)
        grid = support & ~low
        full = lambda cells: cells.size and cells.mean() >= 0.9
        e, moved = [i0, i1, j0, j1], True
        while moved:
            moved = False
            if e[0] > 0 and full(grid[e[0] - 1, e[2]:e[3] + 1]): e[0], moved = e[0] - 1, True
            if e[1] < nx - 1 and full(grid[e[1] + 1, e[2]:e[3] + 1]): e[1], moved = e[1] + 1, True
            if e[2] > 0 and full(grid[e[0]:e[1] + 1, e[2] - 1]): e[2], moved = e[2] - 1, True
            if e[3] < nz - 1 and full(grid[e[0]:e[1] + 1, e[3] + 1]): e[3], moved = e[3] + 1, True
        trimmed = [False] * 4
        high = min(top + 0.15, (top + above) / 2)               # the upper half is the next shelf's (its runners)
        if high - (top + 0.03) > r:                                    # a band at least a grid step high: two levels
                                                                        # 6 cm apart leave none (rounding, not 0)
            # Each edge: the rows from it inward covered overhead along 90 % of their length; fewer than 3 cm of
            # them (a bar) are cut off, more (a housing, a shelf's overhang) stay.
            near = low                                                  # a wall rising from the shelf is not
            over = overhung(top + 0.03, high)
            hung, cut = over & ~near, int(0.03 / r)
            row = lambda g, k, i: g[i, e[2]:e[3] + 1] if k < 2 else g[e[0]:e[1] + 1, i]
            for k, step in ((0, 1), (1, -1), (2, 1), (3, -1)):
                n = bar = 0                                             # rows by a wall count, if a bar follows
                while n < cut and full(row(hung | (over & near), k, e[k] + step * n)):
                    bar += bool(full(row(hung, k, e[k] + step * n)))
                    n += 1
                if bar and n < cut:
                    e[k] += step * n
                    trimmed[k] = True
        # The samples themselves bound it, not the cells: a cell at the edge also holds the wall's face.
        ci, cj = ((at[:, 0] - x0) / r).astype(int), ((at[:, 2] - z0) / r).astype(int)
        inb = (ci >= e[0]) & (ci <= e[1]) & (cj >= e[2]) & (cj <= e[3])
        inb[inb] = grid[ci[inb], cj[inb]]
        p = at[inb]
        if not len(p):                                                  # nothing in it is support: as found
            return x, z
        lo, hi = p[:, [0, 2]].min(0), p[:, [0, 2]].max(0)
        side = lambda k, v, keep: float(v) if trimmed[k] else keep(float(v))   # a cut bar may come inside it
        return ((side(0, lo[0], lambda v: min(x[0], v)), side(1, hi[0], lambda v: max(x[1], v))),
                (side(2, lo[1], lambda v: min(z[0], v)), side(3, hi[1], lambda v: max(z[1], v))))

    def _slab(self, container: Body, shelf: dict):
        """Heightmap of the scene's fixed geometry (every fixed body, all of the container's parts) over a shelf, in
        the slice from just under it to 4 cm above it: the support and the low obstacles (lips, rails, a box set on
        it) an item standing there touches. Its `ceiling` is the lowest fixed geometry above that slice, up to the
        shelf above: what hangs or juts out over the shelf (a fan housing, a light, a rail higher up)."""
        import numpy as np

        self._sync()
        fixed = self._fixed_map()
        if "x" in shelf and "z" in shelf:                              # the shelf's extent, and a margin around it
            x, z = (shelf["x"][0] - 0.05, shelf["x"][1] + 0.05), (shelf["z"][0] - 0.05, shelf["z"][1] + 0.05)
        else:                                                          # a support given by height only: all of it
            pts = container.mesh()[0]
            x, z = (float(pts[:, 0].min()), float(pts[:, 0].max())), (float(pts[:, 2].min()), float(pts[:, 2].max()))
        key = (container.uid, "slab", round(shelf["y"], 4), round(shelf["clear"], 4), x, z, self._fixed_key)
        if key not in self._grids:
            # Near the shelf only: the shelf, its lip and rails, anything standing on it. The shelf above is the
            # clear height's business; inside this slice its underside would read as an obstacle everywhere.
            y0, y1 = shelf["y"] - 0.006, shelf["y"] + shelf.get("rise", 0.0) + min(0.04, shelf["clear"] - 0.01)
            s = fixed.samples(self.res, x, z, (y0, y1))
            if not len(s[np.abs(s[:, 1] - shelf["y"]) < 0.006]):
                raise ValueError(f"rows: {container.name} has no surface at y {shelf['y']:.3f} m: pass a shelf "
                                 f"returned by shelves() for this holder")
            g = pack.rasterize(s, self.res)
            slab = pack.ContainerGrid(g.x0, g.z0, g.nx, g.nz, g.res, g.top, g.bot, g.top.copy(),
                                      np.zeros_like(g.top, dtype=bool), shelf["y"] + shelf["clear"], shelf["y"], 0)
            # Above the slice, up to just under the shelf above. Only geometry that starts above the slice: a wall
            # that reaches down into it is already an obstacle there, and sampling it whole would cost gigabytes.
            top = shelf["y"] + shelf["clear"] - 0.003
            slab.ceiling = np.full_like(g.top, np.inf)
            if top > y1:
                up = fixed.samples(self.res, x, z, (y1, top), keep=fixed.lo[:, 1] >= y1)
                if len(up):
                    c = pack.rasterize(up, self.res, origin=(g.x0, g.z0)).bot
                    nz, nx = min(c.shape[0], g.nz), min(c.shape[1], g.nx)
                    slab.ceiling[:nz, :nx] = c[:nz, :nx]
            self._keep(key, slab, container)
        return self._grids[key]

    def _with_placed(self, slab, holder: Body, y: float):
        """A copy of a shelf's slab with the objects other helpers placed there, on another holder (its own are in it
        already): what stands on the shelf raises its surface (an item moves back past it), what is over it lowers
        the ceiling."""
        import numpy as np

        mine = {m[0].uid for m in self._marks.get(holder.uid, (None, []))[1]}
        surf, ceil = slab.surface.copy(), slab.ceiling.copy()
        hit = False
        for b in self.bodies:
            if b.static or b.uid in mine:
                continue
            cx, cz, bot, top = self._placed_cells(b)
            i = np.floor((cx - slab.x0) / slab.res).astype(int)
            j = np.floor((cz - slab.z0) / slab.res).astype(int)
            ok = (i >= 0) & (j >= 0) & (i < slab.nx) & (j < slab.nz) & (top > y + 0.003)
            if not ok.any():
                continue
            i, j, bot, top = i[ok], j[ok], bot[ok], top[ok]
            stand = bot <= y + 0.01
            np.maximum.at(surf, (j[stand], i[stand]), top[stand])
            np.minimum.at(ceil, (j[~stand], i[~stand]), bot[~stand])
            hit = True
        if not hit:
            return slab
        out = pack.ContainerGrid(slab.x0, slab.z0, slab.nx, slab.nz, slab.res, slab.top, slab.bot, surf,
                                 slab.outside, slab.rim, slab.floor, slab.inside)
        out.ceiling = ceil
        return out

    def _row_spot(self, slab, shelf: dict, prof: pack.Profile, I: int, z: float):
        """The frontmost free spot for an item in its lane (grid column I), from `z` (its front) back to the shelf's
        back: (front z, grid row J, rest height), or None. Free: it rests on the shelf (not on something standing
        there), under the clear height and under whatever hangs over it."""
        import numpy as np

        d, h = prof.grid.nz * self.res, prof.height - prof.base
        expected = shelf["y"] - prof.base
        tilted = shelf.get("rise", 0.0) > 0.004 and getattr(self, "_rows_holder", None) is not None
        lvl = self._level_grid(self._rows_holder, None, shelf) if tilted else None
        at = z                                          # where something stands, the item is tried further back
        while at - d >= shelf["z"][0]:
            J = int(round((at - d - slab.z0) / self.res))
            rest = self._rest_at(slab, prof, I, J)
            if lvl is not None:                         # a tilted shelf: its own height under the item, not its front's
                x0 = slab.x0 + I * self.res
                i0, i1 = int((x0 - lvl.x0) / lvl.res), int(math.ceil((x0 + prof.grid.nx * self.res - lvl.x0) / lvl.res))
                j0, j1 = int((at - d - lvl.z0) / lvl.res), int(math.ceil((at - lvl.z0) / lvl.res))
                under = lvl.surface[max(0, j0):max(0, j1), max(0, i0):max(0, i1)]
                under = under[np.isfinite(under)]
                expected = (float(under.max()) if under.size else shelf["y"]) - prof.base
            if not (rest is None or rest > expected + 0.006 or rest + h > shelf["y"] + shelf.get("rise", 0.0)
                    + shelf["clear"] - 0.003
                    or (slab.ceiling[J + prof.cj, I + prof.ci] < rest + prof.top + 0.003).any()):
                return at, J, rest
            at -= self.res
        return None

    @_in_frame
    def rows(self, container: Body, lanes: Sequence[Sequence["Instance"]], shelf: dict, gap: float = 0.006,
             front_margin: float = 0.01, side_margin: float = 0.01) -> Report:
        """Front-facing rows on a shelf (see `shelves()`): lane k holds `lanes[k]`, front to back, pushed to the
        front edge (+Z); lanes side by side from the left, each as wide as its widest item. Items standing as made
        (the registry's packaging stands upright). Each item is checked against the scene's fixed geometry, the
        container's and any other fixed body's (lips, rails, housings, a box set on the shelf, up to the shelf above),
        and against the objects other helpers placed there: it rests on what is under it, and moves further back where
        something stands or juts out over it. On an open top (`clear` inf: a counter, a checkout belt) items may be
        any height, under whatever else of the scene is over them. Lanes that don't fit across, items too tall for the clear height or past the back are skipped.
        The front is the holder's own +Z (in its frame), however the holder is turned about the vertical."""
        self._need_yaw("rows", container, 0)
        self._rows_holder = container                                  # _row_spot reads a tilted shelf's own layer
        slab = self._with_placed(self._slab(container, shelf), container, shelf["y"])
        placed = skipped = blocked = tall = back = 0
        x = shelf["x"][0] + side_margin
        right = shelf["x"][1] - side_margin
        notes = []
        mm = lambda v: round(v * 1000)
        for k, lane in enumerate(lanes):
            if not lane:
                continue
            profs = [self._upright(i)[0] for i in lane]
            width = max(p.grid.nx for p in profs) * self.res
            what = lane[0].slug.rsplit("/", 1)[-1]
            if x + width > right:
                skipped += len(lane)
                notes.append("a lane did not fit across the shelf")
                log.debug("rows: lane %d (%s x%d) does not fit across: %d mm wide, %d mm left", k, what, len(lane),
                          mm(width), mm(right - x))
                continue
            z = shelf["z"][1] - front_margin
            n_placed = n_tall = n_back = n_blocked = 0
            for inst, prof in zip(lane, profs):
                d, w, h = prof.grid.nz * self.res, prof.grid.nx * self.res, prof.height - prof.base
                if h > shelf["clear"] - 0.005 or z - d < shelf["z"][0]:
                    skipped += 1
                    if h > shelf["clear"] - 0.005:
                        n_tall += 1
                    else:
                        n_back += 1
                    continue
                I = int(round((x + width / 2 - w / 2 - slab.x0) / self.res))
                found = self._row_spot(slab, shelf, prof, I, z)
                if found is None:
                    blocked += 1                        # no free spot behind either: the item is left out
                    n_blocked += 1
                    continue
                z, J, rest = found
                rest = max(rest, shelf["y"] - prof.base) + 0.001
                spot = dict(profile=prof, I=I, J=J, rest=rest)
                pack.raise_surface(slab, spot)
                self._occupy(container, self._place(inst, prof.rot, self._origin(slab, prof, I, J, rest), "rows"),
                             slab, spot)
                placed += 1
                n_placed += 1
                z -= d + gap
            d0, h0 = profs[0].grid.nz * self.res, profs[0].height - profs[0].base
            log.debug("rows: lane %d (%s) at x %d..%d mm: placed %d of %d (each %d wide, %d deep, %d tall on the "
                      "%d mm grid%s%s%s)", k, what, mm(x - shelf["x"][0]), mm(x + width - shelf["x"][0]), n_placed,
                      len(lane), mm(width), mm(d0), mm(h0), mm(self.res),
                      f"; {n_back} past the back" if n_back else "",
                      f"; {n_tall} too tall for {mm(shelf['clear'])} mm" if n_tall else "",
                      f"; {n_blocked} blocked by the container" if n_blocked else "")
            x += width + gap
            tall += n_tall
            back += n_back
        if tall:
            notes.append(f"{tall} too tall for the {mm(shelf['clear'])} mm of clear height")
        if back:
            notes.append(f"{back} past the back of the shelf")
        if blocked:
            notes.append(f"{blocked} blocked by the container's geometry")
        r = Report("rows", placed, skipped + blocked, notes)
        self._report(r, on=container.name)
        return r

    @_in_frame
    def slots(self, rack: Body, items: Iterable["Instance"], part=None) -> Report:
        """Upright items (plates) in the gaps between the tines of a wire rack, found from the rack's geometry:
        a plate dropped between two rows of tines comes down to the floor wires; on a tine it stays high. The
        rack's heightmap (highest wire per column) gives where each plate would rest; a gap is a run where it
        reaches the floor, with tines on at least one side. A slot something is already in (a plate of an earlier
        call, an object another helper put there, a fixed thing) is skipped. The rack may be turned any way about the vertical."""
        import numpy as np

        import statistics

        self._need_yaw("slots", rack, 0)
        items = list(items)
        if not items:
            return Report("slots", 0)
        # Size the slots for the thickest plate, so every plate fits every slot; if that finds clearly fewer slots
        # than the typical (median) plate would, size for the median and leave the thicker plates out (reported).
        sizes = [i.dimensions.size for i in items]
        R = max(max(s[0], s[2]) for s in sizes) / 2
        pts, tris = rack.mesh(part)
        T = max(s[1] for s in sizes)
        found = find_slots(pts, tris, R, T)
        too_thick = []
        T_med = statistics.median(s[1] for s in sizes)
        if T_med < T - 0.0005:
            found_med = find_slots(pts, tris, R, T_med)
            if len(found["slots"]) < 0.75 * len(found_med["slots"]):
                found, T = found_med, T_med
                too_thick = [i for i, s in zip(items, sizes) if s[1] > T + 0.001]
                items = [i for i, s in zip(items, sizes) if s[1] <= T + 0.001]
        stand = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=float)   # its thin axis (Y) along the depth (Z)
        free = [sl for sl in found["slots"] if not self._slot_taken(rack, sl, R, T)]
        taken = len(found["slots"]) - len(free)
        found = dict(found, slots=free)
        placed = 0
        for inst, s in zip(items, found["slots"]):
            p, _ = pack.load_mesh(self._file(inst))
            c = (p.max(0) + p.min(0)) / 2
            origin = np.array([s["x"], s["y"] + 0.002, s["z"]]) - stand @ c
            self._occupy(rack, self._place(inst, stand, origin, "slots", leans=s["leans"]))
            placed += 1
        log.debug("slots: %s: %d slots for plates up to %d mm across and %.1f mm thick; %d plates, %d placed, %d without a "
                  "slot, %d too thick", rack.name, len(found["slots"]), round(2 * R * 1000), T * 1000,
                  len(items) + len(too_thick), placed, max(0, len(items) - len(found["slots"])), len(too_thick))
        notes = [f"{len(found['slots']) + taken} slots found from the rack's wires"]
        if taken:
            notes.append(f"{taken} slots taken (a plate already there, something in the way)")
        if too_thick:
            notes.append(f"{len(too_thick)} plates too thick for the gaps (over {T * 1000:.1f} mm)")
        if len(items) > len(found["slots"]):
            notes.append(f"{len(items) - len(found['slots'])} plates more than slots")
        r = Report("slots", placed, max(0, len(items) - len(found["slots"])) + len(too_thick), notes)
        self._report(r, on=rack.name)
        return r

    def _slot_taken(self, rack: Body, sl: dict, R: float, T: float) -> bool:
        """Whether something is already in a slot's room (a plate R across, T thick, standing at it): an object any
        helper placed (a plate of an earlier call), or a fixed thing other than the rack."""
        import numpy as np

        x0, x1 = sl["x"] - 0.9 * R, sl["x"] + 0.9 * R
        y0, y1 = sl["y"] - R + 0.01, sl["y"] + R                        # the slot's y: the plate's centre
        z0, z1 = sl["z"] - T / 2 - 0.001, sl["z"] + T / 2 + 0.001
        for b in self.bodies:
            if b.static:
                continue
            cx, cz, bot, top = self._placed_cells(b)
            if ((cx > x0) & (cx < x1) & (cz > z0) & (cz < z1) & (top > y0) & (bot < y1)).any():
                return True
        fm = self._fixed_map()
        sm = fm.samples(self.res, (x0, x1), (z0, z1), (y0, y1), keep=fm.uid != rack.uid)
        return len(sm) > 0

    # -- physics ------------------------------------------------------------------------------------------------
    # -- hanging on a vertical board ------------------------------------------------------------------------------
    @_in_frame
    def hang(self, board: Body, items: Iterable["Instance"], part=None, style: str = "tidy",
             spacing: float = 0.02) -> Report:
        """Hang items on a vertical board (a pegboard, a workbench back wall, a plain wall), each resting on hooks under
        gravity, from geometry alone. The board's face is its largest vertical flat area facing the open side (the
        board's own front, +Z, among equals); `part` (indices or `box(lo, hi)`) narrows the search. Holes in the face (a
        pegboard) are found and hooks go into them; a face without holes takes hooks anywhere. Each item hangs flat
        against the face, long side vertical, from what its outline offers: a through-hole near one end (one hook
        through it), a gap open at the bottom (one hook in its top, between plier handles), or a narrowing under a
        wider part (two hooks under the wider part, a hammer's head). Items with none of these are skipped, with the
        reason in the report's notes. `style`: "tidy" (rows from the top left) or "loose" (random places). Hooks
        are added as one fixed body of square 3 mm pegs with a tip turned up. Items start 2 mm above their hooks;
        `settle()` lets them drop onto them, and `hang_check()` tells which ones stayed."""
        import numpy as np

        if style not in ("tidy", "loose"):
            raise ValueError("style: 'tidy' or 'loose'")
        face = self._hang_face(board, part)
        r, ph = face["res"], 0.0015                                     # grid step, half a peg
        pegboard = len(face["holes"]) >= 20
        notes = [f"pegboard: {len(face['holes'])} holes, pitch {face['pitch'] * 1000:.1f} mm" if pegboard
                 else "plain face: hooks anywhere"]
        boxes, placed, skipped = [], 0, 0
        gap = max(1, int(round(spacing / 2 / r)))
        here = dict(face, free=face["free"] & ~self._hang_obstacles(face, board))   # less what is in front of it now
        for inst in items:
            options = self._hang_options(inst, face, pegboard)
            if not options:
                skipped += 1
                notes.append(f"{inst.slug.split('/')[-1]}: no hole, gap or narrowing to hang it by")
                continue
            spot = self._hang_spot(here, options, pegboard, gap, style)
            if spot is None:
                skipped += 1
                notes.append(f"{inst.slug.split('/')[-1]}: no room left on the board")
                continue
            opt, du, dv, hook_points = spot
            n, u, v = face["n"], face["u"], face["v"]
            dn = face["plane"] + 0.001 - opt["c0"]                       # 1 mm off the face
            t = du * u + dv * v + dn * n
            body = self._place(inst, opt["R"], t, "hang", board=board.name, feature=opt["feature"])
            log.debug("hang: %s: %s by its %s on %d hook%s", board.name, body.name, opt["feature"], len(hook_points),
                      "" if len(hook_points) == 1 else "s")
            body.meta["start"] = body.pose.copy()
            body.meta["face_v"] = (face["v0"], face["v0"] + face["free"].shape[1] * r)
            # Mark its outline (with the spacing) as taken.
            mi, mj = np.nonzero(opt["mask_grown"])
            oi, oj = int(round((opt["a0"] + du - face["u0"]) / r)) - gap, int(round((opt["b0"] + dv - face["v0"]) / r)) - gap
            face["free"][mi + oi, mj + oj] = False
            here["free"][mi + oi, mj + oj] = False
            # Its hooks: a peg out of the face and a tip turned up in front of the item.
            thick = opt["thick"]
            for hu, hv in hook_points:
                length = thick + 0.011
                c = face["plane"] - 0.003 + length / 2
                boxes.append(self._hang_box(face, hu, hv, c, length, 2 * ph))
                tip_c = face["plane"] + thick + 0.006
                boxes.append(self._hang_box(face, hu, hv + ph + 0.004, tip_c, 0.004, 0.008))
            placed += 1
        if boxes:
            hooks = self.add_boxes(boxes, name=f"hooks_{board.name}_{len(self.bodies)}")
            hooks.meta["policy"] = "hooks"
            if _FRAME.get() is not None:                               # made in the board's frame
                hooks.pose[:] = _FRAME.get().inv
        rep = Report("hang", placed, skipped, notes)
        self._report(rep, on=board.name)
        return rep

    def hang_check(self, max_drop: float = 0.05, max_turn: float = 45.0) -> dict:
        """After `settle()`: which hung items stayed on their hooks. An item swinging on its hooks (a hammer tilting
        towards its claw) is fine; one that dropped more than `max_drop` metres or turned more than `max_turn`
        degrees fell off. Returns {"held": [...], "failed": {name: reason}}."""
        import numpy as np

        held, failed = [], {}
        for b in self.placed():
            if b.meta.get("policy") != "hang":
                continue
            start = b.meta["start"]
            drop = float(start[1, 3] - b.pose[1, 3])
            turn = float(np.degrees(np.arccos(np.clip((np.trace(start[:3, :3].T @ b.pose[:3, :3]) - 1) / 2, -1, 1))))
            lo, hi = b.meta["face_v"]
            if drop > max_drop:
                failed[b.name] = f"dropped {drop * 100:.1f} cm"
            elif turn > max_turn:
                failed[b.name] = f"turned {turn:.0f} degrees"
            elif not lo - 0.3 <= b.pose[1, 3] <= hi + 0.3:
                failed[b.name] = "left the board"
            else:
                held.append(b.name)
        log.info("hang_check: %d held, %d fell off", len(held), len(failed))
        for k, v in failed.items():
            log.warning("hang_check: %s %s", k, v)
        return {"held": held, "failed": failed}

    def _hang_box(self, face, hu, hv, c, along_n, along_v):
        """A box on the face's axes (which are world axes): centre at (hu, hv) on the face, `c` along the normal."""
        import numpy as np

        centre = hu * face["u"] + hv * face["v"] + c * face["n"]
        size = np.abs(face["u"]) * 0.003 + np.abs(face["v"]) * along_v + np.abs(face["n"]) * along_n
        return tuple(float(s) for s in size), tuple(float(x) for x in centre)

    def _hang_face(self, board: Body, part):
        """The board's hanging face: plane, axes, a 2 mm grid of free cells, holes and their pitch."""
        import numpy as np
        from scipy import ndimage

        key = (board.uid, "hang", _part_key(board, part))
        if key in self._grids:
            return self._grids[key]
        pts, tris = board.mesh(part, visual=True)                     # the face and its holes, as they are
        a, b, c = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
        cr = np.cross(b - a, c - a)
        area = np.linalg.norm(cr, axis=1) / 2
        nrm = cr / np.maximum(2 * area, 1e-12)[:, None]
        cen = (a + b + c) / 3
        groups = {}
        for ax in (np.array([1.0, 0, 0]), np.array([-1.0, 0, 0]), np.array([0, 0, 1.0]), np.array([0, 0, -1.0])):
            sel = np.nonzero(nrm @ ax > 0.95)[0]
            if not len(sel):
                continue
            off = np.round(cen[sel] @ ax / 0.004).astype(int)
            for o in np.unique(off):
                ids = sel[off == o]
                groups[(tuple(ax), int(o))] = (float(area[ids].sum()), ids)
        if not groups:
            raise ValueError(f"{board.name}: no vertical face found")
        best = max(g[0] for g in groups.values())
        lo_all, hi_all = pts.min(0), pts.max(0)
        centre = (lo_all + hi_all) / 2
        front = _framed_pose(board)[:3, :3] @ np.array([0, 0, 1.0])

        def score(item):
            (ax, _), (ar, ids) = item
            ax = np.asarray(ax)
            inward = float((centre - cen[ids].mean(0)) @ ax) > 0.01
            return (ar >= 0.8 * best, inward, float(ax @ front), ar)

        (ax, _), (_, ids) = max(groups.items(), key=score)
        n = np.asarray(ax, float)
        v = np.array([0, 1.0, 0])
        u = np.cross(v, n)
        plane = float((cen[ids] @ n).max())
        r = 0.002
        sm = _hang_samples(pts, tris[ids], r)
        su, sv = sm @ u, sm @ v
        u0, v0 = float(su.min()) - r, float(sv.min()) - r
        nu, nv = int((su.max() - u0) / r) + 3, int((sv.max() - v0) / r) + 3
        cover = np.zeros((nu, nv), bool)
        cover[((su - u0) / r).astype(int), ((sv - v0) / r).astype(int)] = True
        filled = ndimage.binary_fill_holes(cover)                        # samples are 1 mm apart: no closing (holes stay)
        gaps = filled & ~cover
        lab, k = ndimage.label(gaps)
        holes = []
        if k:
            ids = np.arange(1, k + 1)
            cells = np.bincount(lab.ravel(), minlength=k + 1)[1:]
            keep = ids[(cells >= 3) & (cells <= 60)]                     # 12 mm² to 2.4 cm²: a pegboard hole
            for ci, cj in ndimage.center_of_mass(gaps, lab, keep):
                holes.append((u0 + (ci + 0.5) * r, v0 + (cj + 0.5) * r))
        pitch = 0.0
        if len(holes) >= 2:
            H = np.array(holes)
            d = np.sqrt(((H[:, None] - H[None]) ** 2).sum(-1))
            d[d == 0] = np.inf
            pitch = float(np.median(d.min(1)))
        free = filled.copy()                                           # less what hangs there already; what
        # stands in front of it is read at each call (_hang_obstacles)
        face = dict(n=n, u=u, v=v, plane=plane, res=r, u0=u0, v0=v0, free=free, holes=holes, pitch=pitch)
        self._grids[key] = face
        return face

    def _hang_obstacles(self, face, board: Body):
        """The cells of a hanging face something is in front of, up to 12 cm out, now: every fixed thing on the scene
        map (the board's own frame, a shelf, a light) and every object placed by another helper, or hung on another board; not the items
        hung on this board (their outlines are taken in the face already) nor the hooks."""
        import numpy as np
        from scipy import ndimage

        n, u, v, plane, r = face["n"], face["u"], face["v"], face["plane"], face["res"]
        u0, v0 = face["u0"], face["v0"]
        nu, nv = face["free"].shape
        blocked = np.zeros((nu, nv), bool)
        fm = self._fixed_map()                                           # fixed things: the scene map
        hooks = [b.uid for b in self.bodies if b.static and b.meta.get("policy") == "hooks"]
        T = fm.framed(~np.isin(fm.uid, hooks))                           # in the board's frame
        sources = [(T.reshape(-1, 3), np.arange(len(T) * 3).reshape(-1, 3))] if len(T) else []
        for body in self.bodies:                                         # objects placed by the helpers
            if body.static or body.meta.get("policy") == "hooks" or body.meta.get("board") == board.name:
                continue
            sources.append(body.mesh())
        for bp, bt in sources:
            if not len(bt):
                continue
            tri_n = bp[bt] @ n                                           # (T, 3) distance along the normal
            near = (tri_n.max(1) > plane + 0.003) & (tri_n.min(1) < plane + 0.12)
            tu = bp[bt] @ u
            tv = bp[bt] @ v
            near &= (tu.max(1) > u0) & (tu.min(1) < u0 + nu * r) & (tv.max(1) > v0) & (tv.min(1) < v0 + nv * r)
            if not near.any():
                continue
            sm = _hang_samples(bp, bt[near], 0.006)                       # obstacles: 3 mm samples are plenty
            sm = sm[(sm @ n > plane + 0.003) & (sm @ n < plane + 0.12)]
            iu, iv = ((sm @ u - u0) / r).astype(int), ((sm @ v - v0) / r).astype(int)
            ok = (iu >= 0) & (iu < nu) & (iv >= 0) & (iv < nv)
            blocked[iu[ok], iv[ok]] = True
        return ndimage.binary_dilation(blocked, iterations=1)

    def _hang_options(self, inst: "Instance", face, pegboard: bool) -> list[dict]:
        """The ways an item can hang: for each of its 4 flat poses (long side up or down, either face out), the hook
        points its outline offers, best first (a through-hole, a gap open at the bottom, a narrowing under a wider
        part)."""
        import numpy as np
        from scipy import ndimage

        path = self._file(inst)
        parts = load_parts(path)
        pts = np.concatenate([p for _, p, _ in parts])
        base, tl = 0, []
        for _, p, t in parts:
            tl.append(t + base)
            base += len(p)
        tris = np.concatenate(tl)
        r, ph, clear = face["res"], 0.0015, 0.0015
        samples = _hang_samples(pts, tris, r)
        # The item's own directions from its shape (principal axes), not its file's axes: a model may lie at an angle.
        w, vec = np.linalg.eigh(np.cov((samples - samples.mean(0)).T))
        e_thin, e_mid, e_long = vec[:, 0], vec[:, 1], vec[:, 2]
        if np.linalg.det(np.column_stack([e_mid, e_long, e_thin])) < 0:
            e_thin = -e_thin
        out = []
        for s1 in (1, -1):
            for s2 in (1, -1):
                src = np.column_stack([e_mid, e_long, e_thin])           # item directions -> face directions
                dst = np.column_stack([s2 * face["u"], s1 * face["v"], face["n"]])
                if np.linalg.det(dst) < 0:
                    dst[:, 2] = -face["n"]
                R = dst @ src.T
                P = samples @ R.T
                a, b, c = P @ face["u"], P @ face["v"], P @ face["n"]
                a0, b0 = float(a.min()), float(b.min())
                ni, nj = int((a.max() - a0) / r) + 2, int((b.max() - b0) / r) + 2
                m = np.zeros((ni, nj), bool)
                m[((a - a0) / r).astype(int), ((b - b0) / r).astype(int)] = True
                m = ndimage.binary_closing(m, iterations=1) | m
                pegs, feature = self._hang_feature(m, r, ph, clear, pegboard, face["pitch"])
                if pegs is None:
                    continue
                out.append(dict(R=R, mask=m, mask_grown=None, a0=a0, b0=b0, c0=float(c.min()),
                                thick=float(c.max() - c.min()), feature=feature,
                                pegs=[(a0 + (i + 0.5) * r, b0 + (j + 0.5) * r) for i, j in pegs],
                                rank=("hole", "gap", "neck").index(feature)))
        out.sort(key=lambda o: o["rank"])
        return out

    @staticmethod
    def _hang_feature(m, r, ph, clear, pegboard: bool, pitch: float):
        """Hook points (grid cells: peg centres) in a silhouette `m` (u across, v up: index j grows upwards)."""
        import numpy as np
        from scipy import ndimage

        ni, nj = m.shape
        pc = int(np.ceil((ph + clear) / r))                              # cells from a peg centre to free space
        top_j = nj - 1
        # 1. A through-hole in the top 40%: one peg, 2 mm under the hole's top edge.
        lab, k = ndimage.label(~m)
        border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])))
        for j in range(1, k + 1):
            if j in border:
                continue
            ii, jj = np.nonzero(lab == j)
            if np.ptp(ii) + 1 < 2 * pc + 1 or np.ptp(jj) + 1 < 2 * pc + 1 or jj.mean() < 0.6 * nj:
                continue
            ci = int(round(ii.mean()))
            col = jj[ii == ci]
            if not len(col):
                continue
            cj = int(col.max()) - pc - 1
            if not (~m[max(ci - pc, 0):ci + pc + 1, max(cj - pc, 0):cj + pc + 1]).all():
                continue
            return [(ci, cj)], "hole"
        # 2. A gap open at the bottom (between plier handles) whose top is in the upper 70%: one peg in its top.
        for j in range(1, k + 1):
            ii, jj = np.nonzero(lab == j)
            if not len(ii) or jj.min() != 0 or ii.min() == 0 or ii.max() == ni - 1 or jj.max() >= nj - 1:
                continue
            if jj.max() < 0.3 * nj:
                continue
            ci = int(round(ii[jj >= jj.max() - pc].mean()))
            cj = int(jj[ii == ci].max()) - pc - 1 if (ii == ci).any() else -1
            if cj < pc or not (~m[max(ci - pc, 0):ci + pc + 1, max(cj - pc, 0):cj + pc + 1]).all():
                continue
            return [(ci, cj)], "gap"
        # 3. A narrowing under a wider part: two pegs either side of the neck, under the wider part.
        occ = m.any(0)
        rows = [j for j in range(nj) if occ[j]]
        if not rows:
            return None, None
        left = np.array([np.nonzero(m[:, j])[0].min() if occ[j] else ni for j in range(nj)])
        right = np.array([np.nonzero(m[:, j])[0].max() if occ[j] else -1 for j in range(nj)])
        width = np.where(occ, right - left + 1, 0)
        head_max = 0
        need = int(round(0.004 / r))
        for j in range(top_j, int(0.4 * nj), -1):
            below = width[max(j - need, 0):j + 1]
            wide_above = head_max
            head_max = max(head_max, width[j])                           # the widest row above the next one
            if j > top_j - need or not wide_above:
                continue
            if occ[j] and (below <= 0.6 * wide_above).all() and (below > 0).all():
                # The narrowing starts here; the pegs may sit lower where it is narrowest (a plier's jaws under its
                # tapering handles): try the rows down to 3 cm below, narrowest first.
                lowest = max(j - int(round(0.03 / r)), need)
                cand = sorted(range(j, lowest - 1, -1), key=lambda k: (width[max(k - need, 0):k + 1].max(), -k))
                for k in cand:
                    seg = slice(max(k - need, 0), k + 1)
                    if not occ[seg].all():
                        continue
                    nl, nr = int(left[seg].min()), int(right[seg].max())
                    pl, pr = nl - pc - 1, nr + pc + 1                    # the closest the pegs may come to the neck
                    if pegboard and pitch > 0:                           # both pegs on holes: a whole number of pitches,
                        steps = int(np.ceil((pr - pl) * r / pitch))      # the pair slid sideways until both have
                        pairs = []                                       # something over them (an off-centre grip)
                        for st in (steps, steps + 1):
                            sep = int(round(st * pitch / r))
                            mid_i = (nl + nr) / 2
                            pairs += sorted(((x, x + sep) for x in range(pr - sep, pl + 1)),
                                            key=lambda q: abs((q[0] + q[1]) / 2 - mid_i))
                    else:
                        pairs = [(pl, pr)]
                    for pl, pr in pairs:
                        pegs = []
                        for pi in (pl, pr):
                            if pi < 0 or pi >= ni:
                                break
                            above = np.nonzero(m[pi, k + 1:])[0]
                            if not len(above):
                                break                                    # nothing over this peg to rest on it
                            pegs.append((pi, k + 1 + int(above.min())))  # the lowest bit of the wider part over it
                        if len(pegs) == 2:
                            cj = min(p[1] for p in pegs) - pc - 1        # both pegs at the same height, 2 mm under it
                            if cj > 0:
                                return [(pegs[0][0], cj), (pegs[1][0], cj)], "neck"
                break
        return None, None

    def _hang_spot(self, face, options, pegboard: bool, gap: int, style: str):
        """Where an item fits on the face: the first free place (tidy: from the top left; loose: random) for one of
        its hanging options, with its pegs on holes on a pegboard. Returns (option, du, dv, hook points) or None."""
        import numpy as np
        from scipy import ndimage

        r, free = face["res"], face["free"]
        nu, nv = free.shape
        for opt in options:
            grown = ndimage.binary_dilation(np.pad(opt["mask"], gap), iterations=gap)
            opt["mask_grown"] = grown
            gi, gj = np.nonzero(grown)
            pegs = opt["pegs"]
            if pegboard:
                anchors = sorted(face["holes"], key=lambda h: (-h[1], h[0]))
            else:
                anchors = [(face["u0"] + i * r, face["v0"] + j * r) for j in range(nv - 1, -1, -5) for i in range(0, nu, 5)]
            if style == "loose":
                anchors = list(anchors)
                self.rng.shuffle(anchors)
            H = np.asarray(face["holes"]) if pegboard else None
            for hu, hv in anchors:
                du, dv = hu - pegs[0][0], hv - pegs[0][1]
                hooks = [(hu, hv)]
                if pegboard and len(pegs) > 1:                           # every other peg needs a hole within 3 mm
                    for p in pegs[1:]:
                        d = np.hypot(H[:, 0] - (p[0] + du), H[:, 1] - (p[1] + dv))
                        k = int(np.argmin(d))
                        if d[k] > 0.003:
                            break
                        hooks.append((float(H[k, 0]), float(H[k, 1])))  # the hook goes in that hole, centred
                    if len(hooks) < len(pegs):
                        continue
                elif len(pegs) > 1:
                    hooks += [(p[0] + du, p[1] + dv) for p in pegs[1:]]
                oi = int(round((opt["a0"] + du - face["u0"]) / r)) - gap
                oj = int(round((opt["b0"] + dv - face["v0"]) / r)) - gap
                ii, jj = gi + oi, gj + oj
                if ii.min() < 0 or jj.min() < 0 or ii.max() >= nu or jj.max() >= nv:
                    continue
                if free[ii, jj].all():
                    return opt, du, dv, hooks
        return None

    def _open_top(self, b: Body) -> bool:
        """Open at the top (something could sit in it): its top surface, seen from above as it stands, dips well
        below its highest point (a plate's well, a bowl, a mug). A closed box or a can is flat on top."""
        import numpy as np

        if b.instance is None:
            return False
        prof = self._upright(b.instance)[0]
        top = prof.top
        h = prof.height - prof.base
        dip = float(top.max() - np.median(top))
        return dip > max(0.006, 0.2 * h)

    def settle(self, seconds: float = 2.0, timestep: float = 0.002, piece: float | None = None,
               density: float | None = None, friction: float | None = None, fine: Iterable[Body] | None = None,
               hollow_piece: float | None = None, rolling: float | None = None, shake: float = 0.0,
               engine: str | None = None, _pulls=None, _hold=()) -> dict:
        """Drop the placed objects under gravity until they rest, against the fixed things' colliders and a
        floor at y = 0, for `seconds`.
        `shake` (m/s², 0 = none): after the drop, the fixed things take a trip (a drive robot carrying a pod, a cart, a
        conveyor): three legs on a grid, each starting at `shake`, braking harder, bumping on the way and turning,
        then everything rests for `seconds`. In the fixed things' frame a trip is a pull that changes over time, so it
        is applied as gravity tilting and jolting; items slide, lean and tip as they would on the trip. The trip
        comes from the scene's seed. Updates each placed body's pose; returns how far they moved.

        `piece`, `density`, `friction`, `fine`, `hollow_piece` and `rolling` do nothing since the stage became the
        source of physics, and go in 2.0 (a DeprecationWarning when given): shapes are set by `add(colliders=)` and
        `Scene(item_parts=, fixed_parts=)`, mass by `to_stage(density=)`, friction by the stage's materials.

        The scene is rested on its USD stage (the stage is the source of physics): if to_stage() was not called, it is
        built here with its defaults (Isaac Sim's open stage with engine "isaac", a stage in memory otherwise).
        `engine`: the scene's (Scene(engine=)) unless given ("mujoco" or "isaac"). PhysX steps the stage itself at its
        authored rate (to_stage's `timestep`); `timestep` here is MuJoCo's. The result says which engine ran
        ("engine"). With MuJoCo it also says whether things came to rest ("still_moving": how many objects are faster
        than 5 cm/s at the end, "max_speed") and what the simulation itself reported ("sim_warnings": an unstable
        state, a full contact buffer), each with a WARNING in the log."""
        given = [k for k, v in dict(piece=piece, density=density, friction=friction, fine=fine,
                                    hollow_piece=hollow_piece, rolling=rolling).items() if v is not None]
        if given:
            warnings.warn(f"settle({', '.join(k + '=' for k in given)}) has no effect and will be removed in 2.0: the "
                          "scene rests on its stage's own shapes, masses and materials (add(colliders=), "
                          "to_stage(density=))", DeprecationWarning, stacklevel=2)
        self._ensure_stage()
        if not self._stage_rests:
            call = self._stage_call
            raise RuntimeError(f"settle: the scene's stage was written by to_stage(physics={call['physics']}, "
                               f"colliders={call['colliders']!r}), which settle() cannot rest: call to_stage() with "
                               'physics=True and colliders="parts" (the defaults), or settle() before to_stage()')
        engine = self._engine(engine)
        if not _pulls:
            self._marks_stale = True                                  # items move: height maps are built again after
        if engine == "physx":
            return self._settle_physx(seconds, shake, _pulls, _hold)
        return self._settle_usd(seconds, timestep, shake, _pulls, _hold)   # the USD scene is the source of physics

    # -- the USD scene as the source of physics ----------------------------------------------------------------------
    def _stage_poses_in(self):
        """Write every placed body's pose into its prim's settled-pose ops (translate:pose, orient:pose); the asset's
        own transform, after them, is kept."""
        import numpy as np
        from pxr import Gf, UsdGeom

        A = np.array(_A, float)
        stage, _ = self._stage
        for b in self.placed():
            path = self._prims.get(b.uid)
            if not path:
                continue
            prim = stage.GetPrimAtPath(path)
            R, t = A @ b.pose[:3, :3] @ A.T, A @ b.pose[:3, 3]
            x, y, z, w = pack.quaternion(R)
            prim.GetAttribute("xformOp:translate:pose").Set(Gf.Vec3d(*map(float, t)))
            prim.GetAttribute("xformOp:orient:pose").Set(Gf.Quatd(float(w), Gf.Vec3d(float(x), float(y), float(z))).GetNormalized())

    def _settle_usd(self, seconds: float, timestep: float, shake: float, _pulls, _hold=()) -> dict:
        """settle() on the stage's own physics (usd_physics.mujoco_from_stage: its colliders, masses, materials):
        the same drop, trip and rest; the rested poses are written into the stage and into the bodies."""
        mujoco = _mujoco()
        import numpy as np

        model, data, sim, frames, paths, usd_report = self._stage_sim(timestep)
        by_path = {p: b for b in self.placed() if (p := self._prims.get(b.uid))}
        start = {i: data.xpos[i].copy() for i, _ in sim}
        names = {i: b.name for i, b in sim if b is not None}
        overlaps = {}
        for c in data.contact[: data.ncon]:
            if c.dist < -0.003:
                pair = tuple(sorted(names.get(int(model.geom_bodyid[g]), "fixed") for g in (c.geom1, c.geom2)))
                overlaps[pair] = min(overlaps.get(pair, 0.0), float(c.dist))
        # The drop, then (shake or the bump test's pulls) the trip, then the rest; progress logged as it goes.
        pulls = (_pulls or _trip(shake, self.rng)) if (shake > 0 or _pulls) else []
        _run_mujoco(mujoco, model, data, timestep, seconds, pulls, land=bool(shake > 0 and not _pulls),
                    label="bump test (mujoco)" if _pulls else "settle (mujoco)",
                    hold=[i for i, b in sim if b is not None and b.name in _hold])
        # Did the simulation stay valid, and did things come to rest? MuJoCo counts its own warnings: on a bad state
        # (qpos, qvel, qacc) it puts the scene back as it started, which reads as "nothing moved"; a full contact or
        # constraint buffer means contacts were dropped.
        faults = {mujoco.mjtWarning(k).name.replace("mjWARN_", "").lower(): int(w.number)
                  for k, w in enumerate(data.warning) if w.number}
        unstable = any(k.startswith("bad") for k in faults)
        speeds = {b.name: float(np.linalg.norm(data.cvel[i][3:])) for i, b in sim if b is not None}
        moving = {k: v for k, v in speeds.items() if v > STILL_MOVING}
        moved = {}
        for i, b in sim:
            if b is None:
                continue
            moved[b.name] = float(np.linalg.norm(data.xpos[i] - start[i]))
            self._pose_from_sim(b, i, data, frames)
        self._stage_poses_in()
        vals = list(moved.values())
        self._all_overlaps = {f"{a} / {b_}": d for (a, b_), d in overlaps.items()}   # check() reads every pair
        worst = sorted(overlaps.items(), key=lambda kv: kv[1])[:8]
        out = dict(objects=len(vals), source="usd", moved_far={k: round(v, 3) for k, v in moved.items() if v > 0.05},
                   start_overlaps=[f"{a} / {b_}: {d * 1000:.0f} mm" for (a, b_), d in worst], overlap_count=len(overlaps),
                   max_moved=round(max(vals, default=0.0), 4), median_moved=round(float(np.median(vals)) if vals else 0.0, 4),
                   geoms=model.ngeom, not_simulated=[p for p in paths if p not in by_path],
                   not_reproducible=len(usd_report["not_reproducible"]), engine="mujoco")
        if shake > 0:
            out["shake"] = shake
        out["max_speed"] = round(max(speeds.values(), default=0.0), 4)
        out["still_moving"] = len(moving)
        if faults:
            out["sim_warnings"] = faults
            log.warning("%s (mujoco): the simulation reported %s%s", "bump test" if _pulls else "settle",
                        ", ".join(f"{k} x{n}" for k, n in faults.items()),
                        ": it became unstable and was put back to its start, the poses are not rested ones" if unstable
                        else ": contacts were dropped, the rest may be wrong")
        # check() fails what it could not test: the scene's own settle, or its bump test, went unstable.
        self._unstable = unstable or bool(_pulls and getattr(self, "_unstable", False))
        if moving and not _pulls:
            fastest = max(moving, key=moving.get)
            log.warning("settle (mujoco): %d of %d objects still moving after %.1f s (fastest %s, %.2f m/s): "
                        "settle(seconds=) longer for poses at rest", len(moving), len(speeds), seconds, fastest,
                        moving[fastest])
        if usd_report["not_reproducible"] and not _pulls:
            # MuJoCo stood a hull in for a collider it cannot take as written: the two engines differ there.
            log.warning("settle (mujoco): %d colliders of the stage are not reproduced as written, e.g. %s",
                        len(usd_report["not_reproducible"]), usd_report["not_reproducible"][0])
        self.reports.append(Report("settle", len(vals), notes=[json.dumps(out)]))
        _log_settle(out, _pulls)
        return out

    def _stage_sim(self, timestep: float):
        """The MuJoCo simulation of the scene's stage (usd_physics.mujoco_from_stage: its colliders, masses and
        materials), for settle(), check() and pour(): the one place a model is built. The bodies' poses are written
        into the stage first. Returns (model, data, [(MuJoCo body id, Body or None)], frames, body prim paths, the
        builder's report); `frames` ties each body's pose to its prim (see _pose_from_sim, _pose_to_sim)."""
        mujoco = _mujoco()
        import numpy as np
        from pxr import UsdGeom

        from .usd_physics import mujoco_from_stage

        A = np.array(_A, float)
        stage, root = self._stage
        self._stage_poses_in()
        xml, paths, usd_report = mujoco_from_stage(stage, root, timestep=timestep)
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        by_path = {p: b for b in self.placed() if (p := self._prims.get(b.uid))}
        sim = [(k + 1, by_path.get(p)) for k, p in enumerate(paths)]       # MuJoCo body ids 1..n, in stage order
        cache_top = stage.GetPrimAtPath(root)

        def column(m):
            return np.array(m, float).T

        # Prim frame <-> body pose: prim local = settled pose @ asset transform (kept from the service's file).
        xc = UsdGeom.XformCache()
        frames = {}
        for i, b in sim:
            if b is None:
                continue
            prim = stage.GetPrimAtPath(self._prims[b.uid])
            local = column(UsdGeom.Xformable(prim).GetLocalTransformation())
            pose = np.eye(4)
            pose[:3, :3], pose[:3, 3] = A @ b.pose[:3, :3] @ A.T, A @ b.pose[:3, 3]
            parent = column(xc.GetLocalToWorldTransform(prim.GetParent()) * xc.GetLocalToWorldTransform(cache_top).GetInverse())
            frames[i] = (np.linalg.inv(pose) @ local, parent)
        return model, data, sim, frames, paths, usd_report

    @staticmethod
    def _pose_from_sim(b: Body, i: int, data, frames) -> None:
        """The body's pose (scene frame, Y up) from where MuJoCo has its prim's body now."""
        import numpy as np

        A = np.array(_A, float)
        asset, parent = frames[i]
        world = np.eye(4)
        world[:3, :3], world[:3, 3] = data.xmat[i].reshape(3, 3), data.xpos[i]
        pose = np.linalg.inv(parent) @ world @ np.linalg.inv(asset)
        u, _, vt = np.linalg.svd(pose[:3, :3])                           # keep it a rotation
        b.pose[:3, :3] = A.T @ (u @ vt) @ A
        b.pose[:3, 3] = A.T @ pose[:3, 3]

    @staticmethod
    def _pose_to_sim(b: Body, i: int, model, data, frames) -> None:
        """Put the body where its pose says in the running simulation, at rest (the reverse of _pose_from_sim)."""
        import numpy as np

        mujoco = _mujoco()
        A = np.array(_A, float)
        asset, parent = frames[i]
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = A @ b.pose[:3, :3] @ A.T, A @ b.pose[:3, 3]
        world = parent @ pose @ asset
        u, _, vt = np.linalg.svd(world[:3, :3])
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, np.ascontiguousarray(u @ vt).ravel())
        j = model.body_jntadr[i]
        q, v = model.jnt_qposadr[j], model.jnt_dofadr[j]
        data.qpos[q:q + 3], data.qpos[q + 3:q + 7] = world[:3, 3], quat
        data.qvel[v:v + 6] = 0.0

    def _ensure_stage(self) -> None:
        """The scene's USD stage, built with to_stage()'s defaults when to_stage() was not called: Isaac Sim's open
        stage when the engine is "isaac", a Z-up stage in memory otherwise (save() writes it to a file)."""
        if getattr(self, "_stage", None) is not None:
            # Bodies placed since the stage was written (a helper called after settle() or to_stage()) are not on it
            # yet: the scene's part of the stage is written again from the bodies as they are now (their settled
            # poses), so what is simulated and saved is the whole scene.
            late = [b.name for b in self.bodies if b.name not in self._on_stage]
            if late:
                stage, root = self._stage
                log.info("stage: %d bodies added since it was written (%s%s): written again", len(late),
                         ", ".join(late[:3]), "..." if len(late) > 3 else "")
                self._stage = None
                stage.RemovePrim(root)
                self.to_stage(stage, root, **self._stage_call)
            return
        from pxr import Usd, UsdGeom

        if self.engine == "isaac":
            import omni.usd

            stage = omni.usd.get_context().get_stage()
        else:
            stage = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
            UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        self.to_stage(stage, "/World/Setup")

    def _engine(self, engine: str | None) -> str:
        """The physics engine settle() and check() use: the scene's (Scene(engine=)) unless given here."""
        from . import physx_engine

        if engine is None:
            engine = self.engine
        elif engine == "auto":
            import warnings

            warnings.warn('engine="auto" is deprecated: choose the engine with Scene(engine="mujoco" | "isaac")',
                          DeprecationWarning, stacklevel=3)
            on_stage = getattr(self, "_stage", None) is not None
            return "physx" if on_stage and physx_engine.kit_running() else "mujoco"
        else:
            engine = _check_engine(engine)
        if engine == "isaac":
            engine = "physx"
        on_stage = getattr(self, "_stage", None) is not None
        if engine == "physx":
            if not on_stage:
                raise RuntimeError('engine="physx" rests the scene on its USD stage: call to_stage() first')
            if not physx_engine.kit_running():
                raise RuntimeError('engine="physx" needs a running Isaac Sim app (start SimulationApp first); '
                                   "outside Isaac use engine=\"mujoco\" (pip install 'generator-jukebox[mujoco]')")
        return engine

    def _settle_physx(self, seconds: float, shake: float, _pulls, _hold=()) -> dict:
        """settle() with PhysX, on the stage itself (physx_engine.rest): the same drop, trip and rest as MuJoCo's;
        the rested poses are written into the stage and into the bodies."""
        import numpy as np
        from pxr import Gf, UsdGeom

        from . import physx_engine

        A = np.array(_A, float)
        stage, root = self._stage
        self._stage_poses_in()
        by_path = {p: b for b in self.placed() if (p := self._prims.get(b.uid))}
        pulls = None
        if shake > 0 or _pulls:                                      # land first, then the trip (as with MuJoCo)
            pulls = list(_pulls) if _pulls else [(0.5, (0.0, 0.0, 0.0))] + list(_trip(shake, self.rng))

        def column(m):
            return np.array(m, float).T

        xc = UsdGeom.XformCache()
        frames = {}
        for path, b in by_path.items():
            prim = stage.GetPrimAtPath(path)
            pose = np.eye(4)
            pose[:3, :3], pose[:3, 3] = A @ b.pose[:3, :3] @ A.T, A @ b.pose[:3, 3]
            local = column(UsdGeom.Xformable(prim).GetLocalTransformation())
            frames[path] = (np.linalg.inv(pose) @ local,                       # the asset's own transform
                            column(xc.GetLocalToWorldTransform(prim.GetParent())),
                            column(xc.GetLocalToWorldTransform(prim)))         # world, with any scale
        res = physx_engine.rest(stage, list(by_path), seconds, pulls,
                                label="bump test (physx)" if _pulls else "settle (physx)",
                                hold=[p for p, b in by_path.items() if b.name in _hold])

        def rigid(pos, q):
            x, y, z, w = q
            m = np.eye(4)
            m[:3, :3] = column(Gf.Matrix3d(Gf.Rotation(Gf.Quatd(w, Gf.Vec3d(x, y, z)))))
            m[:3, 3] = pos
            return m

        moved = {}
        for path, b in by_path.items():
            if path not in res["start"] or path not in res["end"]:
                continue
            asset, parent, world0 = frames[path]
            s0, s1 = rigid(*res["start"][path]), rigid(*res["end"][path])
            world = s1 @ np.linalg.inv(s0) @ world0                  # PhysX's motion applied to the full prim frame
            pose = np.linalg.inv(parent) @ world @ np.linalg.inv(asset)
            u, _, vt = np.linalg.svd(pose[:3, :3])
            b.pose[:3, :3] = A.T @ (u @ vt) @ A
            b.pose[:3, 3] = A.T @ pose[:3, 3]
            moved[b.name] = float(np.linalg.norm(s1[:3, 3] - s0[:3, 3]))
        self._stage_poses_in()
        names = {p: b.name for p, b in by_path.items()}
        self._all_overlaps = {f"{names.get(a, a)} / {names.get(b_, b_)}": d for (a, b_), d in res["overlaps"].items()}
        worst = sorted(res["overlaps"].items(), key=lambda kv: kv[1])[:8]
        vals = list(moved.values())
        out = dict(objects=len(vals), source="usd", engine="physx",
                   moved_far={k: round(v, 3) for k, v in moved.items() if v > 0.05},
                   start_overlaps=[f"{names.get(a, a)} / {names.get(b_, b_)}: {d * 1000:.0f} mm" for (a, b_), d in worst], overlap_count=len(res["overlaps"]),
                   max_moved=round(max(vals, default=0.0), 4),
                   median_moved=round(float(np.median(vals)) if vals else 0.0, 4),
                   not_read=[names[p] for p in by_path if p not in res["end"]], timing=res["timing"])
        if shake > 0:
            out["shake"] = shake
        self.reports.append(Report("settle", len(vals), notes=[json.dumps(out)]))
        _log_settle(out, _pulls)
        return out

    # -- output --------------------------------------------------------------------------------------------------
    def to_stage(self, stage, root: str = "/World/Setup", position=(0.0, 0.0, 0.0), density: float = 900.0,
                 physics: bool = True, colliders: str = "parts", piece: float = 0.008, hollow_piece: float = 0.02,
                 fine: Iterable[Body] = (), timestep: float = 0.002,
                 instanceable: bool = True) -> dict[str, list[str]]:
        """Put the scene on a USD stage (Isaac Sim's, or a usd-core stage), Z up: every object is a reference to its
        USD file from the service (the same object as the GLB the policies placed: same parameters and seed), at its
        settled pose, under `root` moved to `position`. With `physics`, placed objects are rigid bodies and fixed
        things are static (their rigid body switched off), on a static ground at z = 0.

        `colliders` = "parts" (default): every object's colliders, decided when it entered the scene (see
        colliders.py: the shapes the helpers placed it against), written into the stage as explicit convex meshes of
        at most 64 vertices. Isaac (PhysX) and MuJoCo (usd_physics.mujoco_from_stage) then simulate exactly those
        shapes. `piece` and `hollow_piece` are no longer used (the budgets are `Scene(item_parts=, fixed_parts=)`);
        `fine` still works but warns: pass `colliders="fine"` to `add()` so placing uses the same shapes.
        "approximations": the previous behaviour (PhysX's own convex hull or decomposition, triangle meshes for
        fixed things), which MuJoCo cannot reproduce. With "parts", PhysX also gets MuJoCo's conditions: the time step
        settle() rests with (`timestep`), explicit contact offsets, more solver iterations, GPU buffers sized for the
        parts. Returns the prim paths, {"fixed": [...], "placed": [...]}.

        `instanceable` (with physics and colliders="parts"): identical objects (same file, same colliders, both
        fixed or both placed; objects that appear once are written as before) share one prototype under `<root>/Prototypes` (a class prim: neither drawn nor
        simulated), holding the object's meshes and colliders; each copy is an instanceable prim referencing it,
        with its own pose, rigid body and mass on that prim. Isaac then loads the geometry once per prototype instead of
        once per copy (1000 identical screws: one prototype). False: every object carries its own copy, as before."""
        import re

        import numpy as np
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        from .usd_physics import physx_body, physx_contact, physx_friction, physx_scene, write_shapes
        from .client import ParametricError

        fine = {b.uid for b in fine}

        if UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z:
            raise ValueError("to_stage expects a Z-up stage (Isaac Sim's default)")
        # The scene is written in metres. A stage that says another unit would hold it at the wrong size (and both
        # engines read the unit); one that says nothing (USD then assumes centimetres) is told metres.
        if stage.HasAuthoredMetadata(UsdGeom.Tokens.metersPerUnit):
            unit = UsdGeom.GetStageMetersPerUnit(stage)
            if abs(unit - 1.0) > 1e-6:
                raise ValueError(f"to_stage expects a stage in metres (metersPerUnit 1, Isaac Sim's default); this "
                                 f"one says {unit:g}")
        else:
            UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        import time as _time

        t_stage = _time.time()
        log.info("to_stage: %d fixed things, %d placed objects -> %s", sum(b.static for b in self.bodies),
                 len(self.placed()), root)
        to_stage = Gf.Quatd(math.cos(math.pi / 4), Gf.Vec3d(math.sin(math.pi / 4), 0, 0))
        group = UsdGeom.Xform.Define(stage, root)
        UsdGeom.XformCommonAPI(group).SetTranslate(Gf.Vec3d(*position))
        if physics and not any(p.IsA(UsdPhysics.Scene) for p in stage.Traverse()):
            UsdPhysics.Scene.Define(stage, "/physicsScene")
        if physics and colliders == "parts":                          # the floor settle() always assumed, now in the scene
            ground = UsdGeom.Cube.Define(stage, f"{root}/Ground")
            ground.CreateSizeAttr(1.0)
            ground.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.1))
            ground.AddScaleOp().Set(Gf.Vec3f(40, 40, 0.2))
            ground.CreatePurposeAttr(UsdGeom.Tokens.guide)
            ground.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
            UsdPhysics.CollisionAPI.Apply(ground.GetPrim())
            physx_contact(ground.GetPrim())
        out: dict[str, list[str]] = {"fixed": [], "placed": [], "released": []}
        # Every object's USD file, fetched and unpacked in parallel up front (the requests wait on the service).
        from concurrent.futures import ThreadPoolExecutor

        wanted = {b.instance.hash: b.instance for b in self.bodies
                  if b.box is None and not b.boxes and not b.source and b.instance is not None}

        # Known twins (GLB content hash -> USD content hash, in assets/usd_twins.json) skip the request: the GLB hash
        # changes whenever the generator's output does, so a known pair stays right.
        known_file = self.assets / "usd_twins.json"
        try:
            known = json.loads(known_file.read_text())
        except (OSError, ValueError):
            known = {}

        def fetch(inst):
            h = known.get(inst.hash)
            if h:
                root_layer = _usd_root(self.assets / h)
                if root_layer is not None:
                    return _Twin(h), root_layer
            # The USD is asked for with the GLB's resolved parameters. A jittered value can sit just outside a limit
            # that depends on other parameters: the GLB was built, the strict USD request is refused (422). Such
            # values are clamped into the range the service states, and the request made again; reported.
            params = dict(inst.params)
            for _ in range(4):
                try:
                    twin = self.client.instance(inst.slug, params=params, seed=inst.seed, format="usd",
                                                quality=inst.quality, **inst.intent)  # the same object: same intent
                    break
                except ParametricError as e:
                    if e.status == 422 and inst.slug not in steps:
                        steps[inst.slug] = {p_["key"]: (p_.get("step"), p_.get("min"))
                                            for p_ in self.client.describe(inst.slug).get("parameters", [])}
                    fixed = _clamp_out_of_range(params, e, steps.get(inst.slug)) if e.status == 422 else {}
                    if not fixed:
                        raise
                    params.update({k: new for k, (_, new) in fixed.items()})
                    clamped.setdefault(inst.hash, {}).update(fixed)
            else:
                raise RuntimeError(f"to_stage: {inst.slug}: the USD request is still refused after clamping")
            return twin, Path(twin.download(self.assets)).resolve()

        clamped: dict[str, dict[str, tuple[Any, Any]]] = {}
        steps: dict[str, dict] = {}                                   # parameter steps per slug, fetched on a refusal
        with ThreadPoolExecutor(max_workers=8) as pool:
            twins: dict[str, Any] = dict(zip(wanted, pool.map(fetch, wanted.values())))
        log.info("to_stage: %d USD files ready (%d requested from the service)", len(twins),
                 sum(1 for t, _ in twins.values() if not isinstance(t, _Twin)))
        if clamped:
            names = {b.instance.hash: b.name for b in self.bodies if b.instance is not None}
            for h, c in clamped.items():
                for k, (old, new) in c.items():
                    log.warning("to_stage: %s: %s %g -> %g for its USD (outside the generator's range)", names.get(h, h), k, old, new)
            self.reports.append(Report("to_stage", 0, notes=[
                f"{names.get(h, h)}: {k} {old:g} -> {new:g} for its USD (outside the generator's range)"
                for h, c in clamped.items() for k, (old, new) in c.items()]))
        fresh = {g: t.hash for g, (t, _) in twins.items() if known.get(g) != t.hash}
        if fresh:
            try:
                self.assets.mkdir(parents=True, exist_ok=True)
                tmp = known_file.with_name(f".usd_twins.{os.getpid()}.tmp")
                tmp.write_text(json.dumps({**known, **fresh}, indent=0, sort_keys=True))
                os.replace(tmp, known_file)
            except OSError:
                pass
        self._prims: dict[int, str] = {}
        n_parts = 0
        prototypes: dict[tuple, str] = {}                             # (object, fixed or placed, shapes) -> prototype path
        copies = collections.Counter((b.instance.hash, b.static) for b in self.bodies if b.instance is not None
                                     and not b.source and b.box is None and not b.boxes)   # one object: no prototype
        for k, b in enumerate(self.bodies):
            name = re.sub(r"[^A-Za-z0-9_]", "_", b.name)
            kind = "fixed" if b.static else ("released" if b.meta.get("released") else "placed")
            path = f"{root}/{kind.capitalize()}/{name}"
            R, t = b.pose[:3, :3], b.pose[:3, 3]
            x, y, z, w = pack.quaternion(R)
            q = Gf.Quatd(w, Gf.Vec3d(x, -z, y))                       # registry rotation -> Z-up stage
            translate = Gf.Vec3d(t[0], -t[2], t[1])
            if b.box is not None or b.boxes:
                many = b.boxes and b.box is None
                if many:
                    UsdGeom.Xform.Define(stage, path)
                for k, (size, centre) in enumerate([(b.box, (0, 0, 0))] if b.box is not None else b.boxes):
                    c = b.pose[:3, :3] @ np.asarray(centre, float) + b.pose[:3, 3]
                    cube = UsdGeom.Cube.Define(stage, f"{path}/box_{k:02d}" if many else path)
                    cube.CreateSizeAttr(1.0)
                    cube.AddTranslateOp().Set(Gf.Vec3d(c[0], -c[2], c[1]))
                    sx, sy, sz = size
                    cube.AddScaleOp().Set(Gf.Vec3f(sx, sz, sy))
                    if physics:
                        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
                        if colliders == "parts":
                            physx_contact(cube.GetPrim())
                out["fixed"].append(path)
                continue
            if b.source:                                              # a user's file
                xf = UsdGeom.Xform.Define(stage, path)
                xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble, "pose").Set(translate)
                xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble, "pose").Set(q.GetNormalized())
                prim = xf.GetPrim()
                prim.SetCustomDataByKey("physicl:source", str(b.path))
                self._prims[b.uid] = path
                A_ = np.array(_A, float)
                parts_mode = physics and colliders == "parts" and b.colliders
                for k, (n, p, t) in enumerate(b.parts):                # its meshes, Z up, metres
                    mesh = UsdGeom.Mesh.Define(stage, f"{path}/mesh_{k:03d}")
                    mesh.CreatePointsAttr([Gf.Vec3f(*v) for v in (p @ A_.T)])
                    mesh.CreateFaceVertexCountsAttr([3] * len(t))
                    mesh.CreateFaceVertexIndicesAttr([int(i) for i in t.ravel()])
                    if physics and not parts_mode:
                        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
                        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("none")
                if parts_mode:
                    # The shapes the helpers placed against (a hollow bin stays hollow), as for a registry object:
                    # both engines then simulate the same convex pieces, not a triangle mesh (PhysX) or one solid
                    # hull per mesh (MuJoCo).
                    made = write_shapes(stage, prim, [(src, np.asarray(v, float) @ A_.T, f) for src, v, f in b.colliders],
                                        [n_ for n_, _, _ in b.parts], b.role)
                    n_parts += made["parts"]
                if physics and not b.static:                           # it moves: a rigid body, simulated and checked
                    UsdPhysics.RigidBodyAPI.Apply(prim)
                    if colliders == "parts":
                        physx_body(prim)
                    UsdPhysics.MassAPI.Apply(prim).CreateDensityAttr(density)
                out[kind].append(path)
                continue
            inst = b.instance
            twin, layer = twins[inst.hash]                            # the same object, as USD
            if instanceable and physics and colliders == "parts" and copies[(inst.hash, b.static)] > 1:
                n_parts += self._instance_on_stage(stage, root, b, path, twin, layer, translate, q, to_stage, density,
                                                   prototypes, fine)
                if kind == "released" and physics:
                    _free_prim(stage.GetPrimAtPath(path))
                out[kind].append(path)
                continue
            xf = UsdGeom.Xform.Define(stage, path)
            xf.GetPrim().GetReferences().AddReference(str(layer))
            if UsdGeom.GetStageUpAxis(Usd.Stage.Open(str(layer), load=Usd.Stage.LoadNone)) != UsdGeom.Tokens.z:
                q = q * to_stage
            # The asset's own transform (the service stands its Y-up content up with a 90° turn on its root) stays,
            # after the settled pose: clearing it would leave every object lying on its back.
            asset_ops = list(xf.GetOrderedXformOps())
            pose_t = xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble, "pose")
            pose_t.Set(translate)
            pose_q = xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble, "pose")
            pose_q.Set(q.GetNormalized())
            xf.SetXformOpOrder([pose_t, pose_q] + asset_ops)
            prim = xf.GetPrim()
            self._prims[b.uid] = path
            prim.SetCustomDataByKey("physicl:slug", inst.slug)
            prim.SetCustomDataByKey("physicl:seed", int(inst.seed or 0))
            prim.SetCustomDataByKey("physicl:hash", twin.hash)
            if b.meta.get("policy"):
                prim.SetCustomDataByKey("physicl:policy", b.meta["policy"])
            if physics:
                # The service's USD files already carry a rigid body, on the object's root (this prim) or one level
                # down: use it for a placed object, switch every one off for a fixed one, never nest two bodies.
                rigid = [p_ for p_ in Usd.PrimRange(prim) if p_.HasAPI(UsdPhysics.RigidBodyAPI)]
                hollow = (not b.static and (b.meta.get("policy") == "hang" or (b.meta.get("policy") != "slots" and (
                    self._open_top(b) or len(b.colliders or ()) > 1))))   # CoACD split it: concave
                if b.static:
                    for p_ in rigid:
                        UsdPhysics.RigidBodyAPI(p_).CreateRigidBodyEnabledAttr(False)
                else:
                    body = rigid[0] if rigid else prim
                    if not rigid:
                        UsdPhysics.RigidBodyAPI.Apply(body)
                    for p_ in rigid[1:]:
                        UsdPhysics.RigidBodyAPI(p_).CreateRigidBodyEnabledAttr(False)
                    if colliders == "parts":
                        physx_body(body)
                    mass = UsdPhysics.MassAPI(body) if body.HasAPI(UsdPhysics.MassAPI) else None
                    if mass is None or not (mass.GetMassAttr().HasAuthoredValue() or
                                            mass.GetDensityAttr().HasAuthoredValue()):
                        UsdPhysics.MassAPI.Apply(body).CreateDensityAttr(density)
                if colliders == "parts":
                    # The shapes decided when the object entered the scene (the ones it was placed against), moved
                    # into the prim's own frame: prim local = (pose ops @ the asset's own transform), so a point p of
                    # the body (registry frame) is inv(local) @ A @ (R p + t) under the prim.
                    if b.uid in fine and b.role != "fine":
                        log.warning("to_stage: %s: fine= given at to_stage; pass colliders=\"fine\" to add() so placing "
                                    "uses the same shapes", b.name)
                        self._set_colliders(b, "fine", inst.hash)
                    elif b.colliders is None:
                        self._set_colliders(b, "fixed" if b.static else "item", inst.hash)
                    A_ = np.array(_A, float)
                    inv_local = np.linalg.inv(np.array(xf.GetLocalTransformation(), float).T)
                    M = inv_local[:3, :3] @ A_
                    off = inv_local[:3, :3] @ (A_ @ b.pose[:3, 3]) + inv_local[:3, 3]
                    shapes = [(src, (M @ (b.pose[:3, :3] @ np.asarray(v, float).T)).T + off, f) for src, v, f in b.colliders]
                    made = write_shapes(stage, prim, shapes, [n_ for n_, _, _ in b.parts], b.role)
                    n_parts += made["parts"]
                    log.debug("to_stage: %s (%s): %d colliders", b.name, b.role, made["parts"])
                else:
                    approx = "none" if b.static else ("convexDecomposition" if hollow else "convexHull")
                    for q_ in Usd.PrimRange(prim):
                        if q_.IsA(UsdGeom.Mesh):
                            UsdPhysics.CollisionAPI.Apply(q_)
                            UsdPhysics.MeshCollisionAPI.Apply(q_).CreateApproximationAttr(approx)
                if kind == "released":
                    body = _free_prim(prim)
                if not b.static and physics:
                    _set_mass(body, b, density, kept=prim)
            out[kind].append(path)
        if physics and colliders == "parts":
            _gpu_buffers(stage, n_parts)
            physx_scene(stage, timestep)
        if physics:
            n_mat = physx_friction(stage, root)       # PhysX takes the higher friction of two shapes, as MuJoCo does
            log.debug("to_stage: friction combined by the higher of the two on %d physics materials", n_mat)
        # From now on this stage is the scene's: settle() and check() rest the objects on its own physics and write the
        # rested poses into it, and save() writes it. Written without physics, or with PhysX's approximations (shapes
        # only PhysX can build), it cannot be rested here: settle() says so rather than rest a second, hidden stage.
        self._stage = (stage, root)
        self._stage_rests = bool(physics and colliders == "parts")
        self._on_stage = {b.name for b in self.bodies}                 # see _ensure_stage(): later bodies are added
        self._stage_call = dict(position=position, density=density, physics=physics, colliders=colliders,
                                timestep=timestep, instanceable=instanceable)
        log.info("to_stage: %d fixed, %d placed%s, %d colliders in %.1f s", len(out["fixed"]), len(out["placed"]),
                 f", {len(out['released'])} released" if out["released"] else "", n_parts, _time.time() - t_stage)
        return out

    def _instance_on_stage(self, stage, root, b, path, twin, layer, translate, q, to_stage, density, prototypes,
                           fine) -> int:
        """One object as an instanceable prim on the stage (see to_stage(instanceable=)): its prototype made the first
        time (the object's USD file, its colliders in the prototype's frame, its own rigid bodies switched off),
        then this copy: the reference, the pose, the rigid body and mass. Returns the colliders written."""
        import hashlib

        import numpy as np
        from pxr import Usd, UsdGeom, UsdPhysics

        from .usd_physics import physx_body, walk, write_shapes

        inst = b.instance
        if b.uid in fine and b.role != "fine":
            log.warning("to_stage: %s: fine= given at to_stage; pass colliders=\"fine\" to add() so placing "
                        "uses the same shapes", b.name)
            self._set_colliders(b, "fine", inst.hash)
        elif b.colliders is None:
            self._set_colliders(b, "fixed" if b.static else "item", inst.hash)
        digest = hashlib.sha1()
        for src, v, f in b.colliders:                                  # the shapes, in the object's own frame
            digest.update(f"{src}|".encode())
            digest.update(np.round(np.asarray(v, float), 6).tobytes())
            digest.update(np.asarray(f, np.int64).tobytes())
        key = (twin.hash, b.static, digest.hexdigest())
        made = 0
        proto_path = prototypes.get(key)
        if proto_path is None:
            proto_path = f"{root}/Prototypes/p{len(prototypes):04d}_{'fixed' if b.static else 'placed'}"
            proto = stage.CreateClassPrim(proto_path)
            proto.GetReferences().AddReference(str(layer))
            for p_ in walk(proto):                                     # one body per copy: on the instance prim
                if p_.HasAPI(UsdPhysics.RigidBodyAPI):
                    UsdPhysics.RigidBodyAPI(p_).CreateRigidBodyEnabledAttr(False)
            # The shapes in the prototype's frame: its own transform is the asset's (the service's Y-up root turn).
            A_ = np.array(_A, float)
            inv_asset = np.linalg.inv(np.array(UsdGeom.Xformable(proto).GetLocalTransformation(), float).T)
            M = inv_asset[:3, :3] @ A_
            shapes = [(src, (M @ np.asarray(v, float).T).T + inv_asset[:3, 3], f) for src, v, f in b.colliders]
            made = write_shapes(stage, proto, shapes, [n_ for n_, _, _ in b.parts], b.role)["parts"]
            proto.SetCustomDataByKey("physicl:slug", inst.slug)
            proto.SetCustomDataByKey("physicl:hash", twin.hash)
            prototypes[key] = proto_path
            log.debug("to_stage: prototype %s for %s (%s): %d colliders", proto_path, inst.slug, b.role, made)

        xf = UsdGeom.Xform.Define(stage, path)
        prim = xf.GetPrim()
        prim.GetReferences().AddInternalReference(proto_path)
        if UsdGeom.GetStageUpAxis(Usd.Stage.Open(str(layer), load=Usd.Stage.LoadNone)) != UsdGeom.Tokens.z:
            q = q * to_stage
        asset_ops = list(xf.GetOrderedXformOps())                     # the asset's own transform stays, after the pose
        pose_t = xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble, "pose")
        pose_t.Set(translate)
        pose_q = xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble, "pose")
        pose_q.Set(q.GetNormalized())
        xf.SetXformOpOrder([pose_t, pose_q] + asset_ops)
        self._prims[b.uid] = path
        prim.SetCustomDataByKey("physicl:slug", inst.slug)
        prim.SetCustomDataByKey("physicl:seed", int(inst.seed or 0))
        prim.SetCustomDataByKey("physicl:hash", twin.hash)
        if b.meta.get("policy"):
            prim.SetCustomDataByKey("physicl:policy", b.meta["policy"])
        if not b.static:
            # The rigid body on the instance prim (its descendants are the shared prototype's: read-only here).
            body = UsdPhysics.RigidBodyAPI.Apply(prim)
            body.CreateRigidBodyEnabledAttr(True)
            physx_body(prim)
            mass = UsdPhysics.MassAPI(prim) if prim.HasAPI(UsdPhysics.MassAPI) else None
            if mass is None or not (mass.GetMassAttr().HasAuthoredValue() or mass.GetDensityAttr().HasAuthoredValue()):
                inner = next((p_ for p_ in walk(stage.GetPrimAtPath(proto_path))
                              if p_.HasAPI(UsdPhysics.MassAPI)), None)              # the file's own mass, if any
                m_ = UsdPhysics.MassAPI.Apply(prim)
                kg = UsdPhysics.MassAPI(inner).GetMassAttr().Get() if inner is not None else None
                if kg:
                    m_.CreateMassAttr(kg)
                else:
                    m_.CreateDensityAttr(density)
            _set_mass(prim, b, density)
        prim.SetInstanceable(True)
        return made


    def export_glb(self, path: str | os.PathLike[str], hide: Callable[[Body, str], bool] | None = None) -> Path:
        """The whole scene as one GLB (materials kept), for viewing or rendering. `hide(body, node)` leaves parts out."""
        import numpy as np
        import trimesh

        out = trimesh.Scene()
        for b in self.bodies:
            if b.box is not None or b.boxes:
                for k, (size, centre) in enumerate([(b.box, (0, 0, 0))] if b.box is not None else b.boxes):
                    m = trimesh.creation.box(extents=size)
                    m.visual.face_colors = [205, 200, 192, 255] if b.box is not None else [236, 236, 232, 255]
                    T = b.pose.copy()
                    T[:3, 3] = b.pose[:3, :3] @ np.asarray(centre, float) + b.pose[:3, 3]
                    out.add_geometry(m, node_name=f"{b.name}/{k}" if b.boxes else b.name, transform=T)
                continue
            if b.source:                                              # a user's file: its meshes as loaded
                for k, (n, p, t) in enumerate(b.parts):
                    m = trimesh.Trimesh(p, t, process=False)
                    m.visual.face_colors = [190, 196, 204, 255]
                    out.add_geometry(m, node_name=f"{b.name}/{n}_{k}", transform=b.pose)
                continue
            sc = trimesh.load(b.path)
            for node in sc.graph.nodes_geometry:
                if hide and hide(b, node):
                    continue
                T, g = sc.graph[node]
                geom = sc.geometry[g]
                attrs = getattr(geom.visual, "vertex_attributes", None)
                if attrs is not None and "color" in attrs and np.asarray(attrs["color"]).ndim == 2 \
                        and np.asarray(attrs["color"]).shape[1] == 3:           # textured mesh with RGB colours
                    c = np.asarray(attrs["color"])                             # freshly loaded: change in place
                    if np.issubdtype(c.dtype, np.floating):                    # 0..1 floats -> 0..255 bytes
                        c = np.clip(np.round(c * 255), 0, 255).astype(np.uint8)
                    attrs["color"] = np.hstack([c, np.full((len(c), 1), 255, c.dtype)])
                if getattr(geom.visual, "kind", None) == "vertex":            # RGB vertex colours -> RGBA (exporter)
                    geom = geom.copy()
                    vc = np.asarray(geom.visual.vertex_colors)
                    if vc.ndim == 2 and vc.shape[1] == 3:
                        if np.issubdtype(vc.dtype, np.floating):
                            vc = np.clip(np.round(vc * 255), 0, 255).astype(np.uint8)
                        geom.visual.vertex_colors = np.hstack([vc, np.full((len(vc), 1), 255, vc.dtype)])
                    elif vc.ndim != 2 or len(vc) != len(geom.vertices):
                        geom.visual = trimesh.visual.ColorVisuals(geom)
                out.add_geometry(geom, node_name=f"{b.name}/{node}", transform=b.pose @ T)
        path = Path(path)
        out.export(path)
        return path

    def save(self, path: str | os.PathLike[str], self_contained: bool = False) -> dict[str, Any]:
        """The jukebox's last step: write the scene's USD stage (built by to_stage(), rested by settle() and
        check()) to `path`, inside Isaac Sim or not. This file is the scene to use afterwards (Isaac Sim, Isaac Lab).
        The format follows the extension: .usda text, .usdc or .usd binary (smaller, faster to write and load).
        The objects are references to the service's USD files in the assets folder. By default by absolute path:
        the file works on this machine. `self_contained=True` copies those files into an `assets/` folder next to
        `path` (shared by the scenes saved in the same folder) and makes the references relative: the folder can be
        moved or uploaded as is (another machine, S3, Isaac Lab). A stage with no default prim gets the scene's top
        prim (/World), so the file can itself be referenced. If to_stage() was not called, the stage is built here
        with its defaults. Next to the USD, `<name>.scene.json` is the same scene for the parametric app (mini-scenes:
        File > Import JSON...): one entry per object by registry generator, with its parameters and pose, and only the
        fields the app reads. Returns {"path", "scene_json", "left_out", "bytes", "seconds"} (and "assets", the folders
        copied, when self-contained); "left_out" lists what the app cannot show (boxes, your own files), with why."""
        import shutil
        import time

        from pxr import Sdf

        self._ensure_stage()
        stage, root = self._stage
        path = Path(path).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        t = time.time()
        if not stage.GetDefaultPrim():
            top = stage.GetPrimAtPath("/" + root.strip("/").split("/")[0])
            if top:
                stage.SetDefaultPrim(top)
        layer = stage.GetRootLayer()
        if not layer.anonymous and layer.realPath and Path(layer.realPath).resolve() == path:
            ok = layer.Save()
        else:                                                         # Isaac's open stage, or another file name
            ok = layer.Export(str(path))
        if not ok:
            raise RuntimeError(f"could not write {path}")
        out: dict[str, Any] = {"path": str(path)}
        if self_contained:
            saved = Sdf.Layer.FindOrOpen(str(path))
            saved.Reload(force=True)                                  # the file just written, not a cached copy
            downloads, copied = self.assets.resolve(), []
            for ref in saved.GetCompositionAssetDependencies():
                try:
                    rel = Path(ref).resolve().relative_to(downloads)
                except (ValueError, OSError):                         # not one of this scene's downloads
                    continue
                dest = path.parent / "assets" / rel.parts[0]
                if not dest.exists():
                    shutil.copytree(downloads / rel.parts[0], dest)
                    copied.append(rel.parts[0])
                saved.UpdateCompositionAssetDependency(ref, f"./assets/{rel.as_posix()}")
            if not saved.Save():
                raise RuntimeError(f"could not write {path}")
            out["assets"] = copied
        # The parametric app (mini-scenes) opens the same scene: File > Import JSON... on <name>.scene.json.
        try:
            instances, left_out = self._app_instances()
            app_json = path.with_name(path.name.split(".")[0] + ".scene.json")
            # Only the app's own fields: it refuses any other (what it cannot show is in out["left_out"] and the log).
            app_json.write_text(json.dumps({"version": 1, "name": path.name.split(".")[0], "instances": instances},
                                           indent=2))
            out["scene_json"], out["left_out"] = str(app_json), left_out
            if left_out:
                log.info("save: not in %s (no generator in the app): %s", app_json.name,
                         [x["name"] for x in left_out])
        except Exception as e:  # noqa: BLE001 - the USD scene is saved; the app's copy is a convenience
            log.warning("save: no scene.json for the parametric app (%s)", e)
        out |= {"bytes": path.stat().st_size, "seconds": round(time.time() - t, 2)}
        log.info("save: %s (%.1f MB%s) in %.1f s", path, out["bytes"] / 2**20,
                 f", {len(out['assets'])} asset folders copied" if self_contained else "", out["seconds"])
        return out

    def _app_instances(self, strict: bool = False) -> tuple[list[dict], list[dict]]:
        """The scene's objects as the parametric app's scene.json entries (registry generator id, parameters, pose in
        the app's frame: Y up, metres, Euler XYZ radians; fixed things marked fixed), and what was left out (boxes:
        no generator in the app). `strict`: an error when no object has a registry id."""
        import uuid

        # Ids from the scene's name, its seed and each body's name (unique in a scene): the same run writes the same
        # file, so two runs can be compared and a scene.json kept in git does not change for nothing.
        space = uuid.uuid5(uuid.NAMESPACE_URL, f"physicl-jukebox/{self.name or ''}/{self.seed}")

        import numpy as np

        ids: dict[str, str | None] = {}
        instances, left_out = [], []
        for b in self.bodies:
            inst = b.instance
            if inst is None:
                left_out.append({"name": b.name, "why": "box: no generator in the app"})
                continue
            gid = inst.generator_id or ids.get(inst.slug)
            if gid is None and inst.slug not in ids:               # a service that does not return it on instances
                ids[inst.slug] = gid = self.client.describe(inst.slug).get("id")
            if gid is None:
                left_out.append({"name": b.name, "why": f"no registry id for {inst.slug}"})
                continue
            R, t = b.pose[:3, :3], b.pose[:3, 3]
            scale = np.linalg.norm(R, axis=0)
            item = {"id": str(uuid.uuid5(space, b.name)), "name": b.name, "generator": gid,
                    "params": inst.params, "position": [float(v) for v in t],
                    "rotation": [float(v) for v in _euler_xyz(R / scale)], "scale": [float(v) for v in scale],
                    "visible": True}
            if re.fullmatch(r"\d+\.\d+\.\d+", str(inst.version or "")):  # the app takes only x.y.z (optional field)
                item["generatorVersion"] = inst.version
            if b.static:
                item["physics"] = {"body": "fixed"}
            instances.append(item)
        if strict and not instances and any(b.instance is not None for b in self.bodies):
            raise RuntimeError("to_app: no object has a registry id (the service returned no generatorId and describe() "
                               f"no id), so scene.json would be empty; left out: {[x['name'] for x in left_out]}")
        return instances, left_out

    def to_app(self, folder: str | os.PathLike[str], name: str | None = None, source: str = "") -> dict[str, Any]:
        """Save the scene as a folder the parametric app (mini-scenes) imports:

            <folder>/<name>_Scene/scene.json       File > Import JSON...: one entry per object, by registry generator
                                                   id, with its parameters and pose in the app's frame (Y up, metres,
                                                   rotation as Euler XYZ in radians); fixed things are marked fixed
            <folder>/<name>_Scene/manifest.json    what the folder holds, where it came from, what was left out
            <folder>/<name>_Scene/usd/<name>.usda  the Isaac stage of to_stage (Z up, physics)
            <folder>/assets/<hash>/...             the USD files the stage references, copied; references relative

        so the folder can be moved or shared. Boxes (hang's hooks, add_box) have no generator in the app: they stay on
        the stage and are left out of scene.json (listed in the manifest). `source` is a free note for the manifest
        (for example the script and seed). Returns the paths written and what was left out."""
        import json
        import re
        import shutil
        import uuid

        import numpy as np
        from pxr import Usd, UsdGeom

        folder = Path(folder)
        name = name or folder.name.split(".")[0]
        scene_dir = folder / f"{name}_Scene"
        (scene_dir / "usd").mkdir(parents=True, exist_ok=True)

        # scene.json: the app's scene document.
        instances, left_out = self._app_instances(strict=True)
        scene_json = scene_dir / "scene.json"
        scene_json.write_text(json.dumps({"version": 1, "name": name, "instances": instances}, indent=2))

        # The Isaac stage, self-contained: referenced USD files copied next to it, paths made relative.
        stage_path = scene_dir / "usd" / f"{name}.usda"
        stage_path.unlink(missing_ok=True)
        stage = Usd.Stage.CreateNew(str(stage_path))
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        mine = ("_stage", "_prims", "_stage_rests", "_on_stage", "_stage_call")
        kept = {k: getattr(self, k) for k in mine if hasattr(self, k)}
        try:
            prims = self.to_stage(stage, "/World/Setup")
        finally:                                                      # the scene's own stage stays the scene's
            for k in mine:
                if k in kept:
                    setattr(self, k, kept[k])
                elif hasattr(self, k):
                    delattr(self, k)
        stage.GetRootLayer().Save()
        text = stage_path.read_text()
        downloads = self.assets.resolve()
        for ref in sorted(set(re.findall(r"@([^@]+)@", text))):
            try:
                rel = Path(ref).resolve().relative_to(downloads)
            except ValueError:                                     # not one of this scene's downloads
                continue
            dest = folder / "assets" / rel.parts[0]
            if not dest.exists():
                shutil.copytree(downloads / rel.parts[0], dest)
            text = text.replace(f"@{ref}@", f"@../../assets/{rel.as_posix()}@")
        stage_path.write_text(text)

        manifest = scene_dir / "manifest.json"
        manifest.write_text(json.dumps({
            "format": "parametric app scene (scene.json) + Isaac stage (usd/)", "writer": "generator-jukebox Scene.to_app",
            "sceneJson": {"upAxis": "Y", "metersPerUnit": 1, "rotation": "Euler XYZ, radians"},
            "stage": {"upAxis": "Z", "metersPerUnit": 1, "fixed": len(prims["fixed"]), "placed": len(prims["placed"])},
            "objects": len(instances), "leftOut": left_out, "source": source}, indent=2))
        log.info("to_app: %s (%d objects; left out: %s)", scene_json, len(instances), [x["name"] for x in left_out] or "none")
        return {"folder": folder, "scene_json": scene_json, "stage": stage_path, "manifest": manifest,
                "objects": len(instances), "left_out": left_out}


def _free_prim(prim):
    """A released holder's prim made movable: its rigid body switched on (the file's own body, on the root or one
    level down, as to_stage does for a placed item; any other switched off) and the PhysX settings of every movable
    body. Returns the body prim; its mass is `_set_mass`'s."""
    from pxr import Usd, UsdPhysics

    from .usd_physics import physx_body

    rigid = [p for p in Usd.PrimRange(prim) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    body = rigid[0] if rigid else prim
    UsdPhysics.RigidBodyAPI.Apply(body).CreateRigidBodyEnabledAttr().Set(True)
    for p in rigid[1:]:
        UsdPhysics.RigidBodyAPI(p).CreateRigidBodyEnabledAttr().Set(False)
    physx_body(body)
    prim.SetCustomDataByKey("physicl:released", True)
    return body


_PLACEHOLDER_WARNED: set = set()


def _set_mass(body, b: "Body", density: float, kept=None) -> None:
    """The mass of a movable object's rigid body prim `body`, one rule for placed items and released holders: the
    one given when it was requested (`pc.instance(mass=)`, or `density=` times the volume of its colliders),
    else its USD file's (moved onto the body, where both engines read it), else `density` (to_stage's). Every other
    mass authored under `kept` (the object's prim, when its file's prims can be edited) is cleared, so the body's is
    the one used. A file mass of exactly 1 kg is a placeholder some generators write: a warning, once per type."""
    from pxr import Usd, UsdPhysics

    inst = b.instance
    given = getattr(inst, "mass", None)
    if given is None and getattr(inst, "density", None):
        given = inst.density * _volume(b)
    authored = [p for p in (Usd.PrimRange(kept) if kept is not None else [body])
                if p.HasAPI(UsdPhysics.MassAPI) and (UsdPhysics.MassAPI(p).GetMassAttr().Get() or 0) > 0]
    found = sum(UsdPhysics.MassAPI(p).GetMassAttr().Get() for p in authored)
    for p in authored:
        if p != body:
            UsdPhysics.MassAPI(p).GetMassAttr().Set(0.0)
    mass = UsdPhysics.MassAPI.Apply(body)
    if given:
        mass.CreateMassAttr().Set(float(given))
    elif found > 0:
        mass.CreateMassAttr().Set(float(found))
        slug = getattr(inst, "slug", b.name)
        if abs(found - 1.0) < 1e-9 and slug not in _PLACEHOLDER_WARNED:
            _PLACEHOLDER_WARNED.add(slug)
            log.warning("to_stage: %s: its USD file gives exactly 1 kg, a placeholder some generators write; "
                        "pc.instance(..., mass= or density=) gives it a real one", slug)
    else:
        mass.CreateMassAttr().Set(0.0)
        if not (mass.GetDensityAttr().Get() or 0) > 0:
            mass.CreateDensityAttr().Set(float(density))


def _volume(b: "Body") -> float:
    """The volume (m³) of a body's colliders (convex pieces), else of its mesh's convex hull."""
    import numpy as np
    import trimesh

    pieces = [np.asarray(v, float) for _, v, _ in (b.colliders or [])]
    if not pieces:
        pieces = [np.asarray(b.mesh()[0], float)]
    return float(sum(trimesh.convex.convex_hull(v).volume for v in pieces if len(v) >= 4))


def _gpu_buffers(stage, n_parts: int) -> None:
    """Size PhysX's GPU buffers on the stage's physics scene for `n_parts` convex colliders. GPU PhysX allocates them
    once, at fixed sizes; its defaults (about 82 k contact patches, 524 k contacts, 262 k found or lost pairs, 64 MB
    heap and collision stack) overflow with tens of thousands of small parts, and the GPU simulation then aborts.
    Kept at the defaults or above, scaled with the number of parts; CPU PhysX ignores them."""
    from pxr import Sdf, UsdPhysics

    scenes = [p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
    if not scenes:
        return
    sc = scenes[0]
    sc.AddAppliedSchema("PhysxSceneAPI")
    n = max(n_parts, 1)
    sizes = {
        "gpuMaxRigidContactCount": max(524288, 256 * n),
        "gpuMaxRigidPatchCount": max(81920, 64 * n),
        "gpuFoundLostPairsCapacity": max(262144, 64 * n),
        "gpuFoundLostAggregatePairsCapacity": max(1024, 16 * n),
        "gpuTotalAggregatePairsCapacity": max(1024, 16 * n),
        "gpuHeapCapacity": max(64 << 20, 4096 * n),
        "gpuTempBufferCapacity": max(16 << 20, 2048 * n),
        "gpuCollisionStackSize": max(64 << 20, 8192 * n),
    }
    for name, value in sizes.items():
        sc.CreateAttribute(f"physxScene:{name}", Sdf.ValueTypeNames.UInt).Set(int(min(value, 2**32 - 1)))
    sc.SetCustomDataByKey("physicl:gpuBuffers", f"sized for {n_parts} convex colliders")


def _euler_xyz(R) -> tuple[float, float, float]:
    """Rotation matrix -> Euler angles in the order three.js and the parametric app use (XYZ, radians)."""
    y = math.asin(max(-1.0, min(1.0, float(R[0, 2]))))
    if abs(R[0, 2]) < 0.9999999:
        return math.atan2(-R[1, 2], R[2, 2]), y, math.atan2(-R[0, 1], R[0, 0])
    return math.atan2(R[2, 1], R[1, 1]), y, 0.0


_OUT_OF_RANGE = None


def _clamp_out_of_range(params: dict, err, steps: dict | None = None) -> dict[str, tuple[Any, Any]]:
    """From a service refusal, the parameters named as outside their range ("key = v is outside [lo, hi]"), each
    with (value, value moved into the range). The service snaps values to their parameter's step, counted from the
    parameter's minimum, before checking them; a stated limit that depends on other parameters is not on that grid
    (a tetrapak's finThickness: min 1.2 mm, step 0.1 mm, limit 1.508 mm). So the new value is the nearest step of
    the grid inside the range (`steps`: key -> (step, min), from describe()). Empty when the refusal is about
    something else."""
    import math

    import re

    global _OUT_OF_RANGE
    if _OUT_OF_RANGE is None:
        num = r"(-?\d+(?:\.\d+)?(?:e-?\d+)?)"
        _OUT_OF_RANGE = re.compile(rf"([\w.]+) = {num} is outside \[{num}, {num}\]")
    texts = [err.message] + [str(i.get("message", "")) for i in err.issues if isinstance(i, dict)]
    out = {}
    for t in texts:
        for key, v, lo, hi in _OUT_OF_RANGE.findall(t):
            if key in params:
                v, lo, hi = float(v), float(lo), float(hi)
                got = (steps or {}).get(key)
                step, origin = got if isinstance(got, tuple) else (got, None)
                step = float(step or 0)
                origin = lo if origin is None else float(origin)      # the grid the service snaps to
                if step > 0:                                          # the nearest grid step inside [lo, hi]
                    if v > hi:
                        new = origin + math.floor((hi - origin) / step + 1e-9) * step
                    else:
                        new = origin + math.ceil((lo - origin) / step - 1e-9) * step
                else:
                    eps = (hi - lo) * 1e-3                            # the message rounds the limits: stay inside
                    new = min(max(v, lo + eps), hi - eps)
                out[key] = (params[key], round(new, 12))
    return out


@dataclass(frozen=True)
class _Twin:
    """A USD twin known from an earlier run: only its content hash is needed."""
    hash: str


def _usd_root(folder: Path) -> Path | None:
    """The root layer of an unpacked USD package folder (as Client.download returns it), or None."""
    from .client import ParametricError, _usd_root

    if not folder.is_dir():
        return None
    try:
        return _usd_root(folder).resolve()
    except ParametricError:
        return None


class _Progress:
    """Progress of a long physics run, logged at INFO: every 10% of the steps, and at least every 30 s."""

    def __init__(self, label: str, total: int, dt: float = 0.0):
        import time

        self.time, self.label, self.total, self.done, self.dt = time.time, label, max(1, total), 0, dt
        self.t0 = self.last = self.time()
        self.next = self.total // 10 or 1

    def tick(self, n: int = 1) -> None:
        self.done += n
        now = self.time()
        if now - self.t0 < 5:                       # a short run says nothing until it ends (its summary line)
            return
        if self.done < self.next and now - self.last < 30 and self.done < self.total:
            return
        self.last = now
        while self.next <= self.done:
            self.next += self.total // 10 or 1
        took = now - self.t0
        left = took / self.done * (self.total - self.done)
        sim = f"{self.done * self.dt:.2f} of {self.total * self.dt:.2f} s simulated, " if self.dt else ""
        log.info("%s: %3d%% (%s%d of %d steps), %s elapsed, about %s left", self.label, 100 * self.done // self.total,
                 sim, self.done, self.total, _duration(took), _duration(left))


def _duration(seconds: float) -> str:
    seconds = int(round(seconds))
    return f"{seconds // 60}m{seconds % 60:02d}s" if seconds >= 60 else f"{seconds}s"


EXPLAIN_UP_TO = 300     # placed objects: above this, check() does not run its four explaining bump tests unasked
STILL_MOVING = 0.05     # m/s: above this at the end of settle(), an object has not come to rest


def _run_mujoco(mujoco, model, data, timestep: float, seconds: float, pulls, land: bool, label: str,
                hold=()) -> None:
    """Step MuJoCo: optionally 0.5 s to land, then each pull (duration, acceleration) applied as gravity minus it (what
    items feel in a moving holder's frame), then `seconds` of rest; progress logged."""
    import numpy as np

    pulls = list(pulls)
    rest = int(seconds / timestep)
    landing = int(0.5 / timestep) if land else 0
    total = landing + sum(max(1, int(dur / timestep)) for dur, _ in pulls) + rest
    progress = _Progress(label, total, timestep)
    for _ in range(landing):
        mujoco.mj_step(model, data)
        progress.tick()
    if pulls:
        g = model.opt.gravity.copy()
        for dur, pull in pulls:
            model.opt.gravity[:] = g - np.asarray(pull)
            for i in hold:                                            # held bodies: a force cancels the pull, they
                data.xfrc_applied[i, :3] = model.body_subtreemass[i] * np.asarray(pull)   # feel gravity only
            for _ in range(max(1, int(dur / timestep))):
                mujoco.mj_step(model, data)
                progress.tick()
        for i in hold:
            data.xfrc_applied[i, :3] = 0.0
        model.opt.gravity[:] = g
    for _ in range(rest):
        mujoco.mj_step(model, data)
        progress.tick()


def _log_settle(out: dict, probe) -> None:
    """One line per settle(): engine, objects, how far they moved, start overlaps, time; the bump test of check() at
    DEBUG (it is not a settle of the scene)."""
    level = logging.DEBUG if probe else logging.INFO
    t = out.get("timing") or {}
    log.log(level, "%s (%s): %d objects, moved max %.1f mm / median %.1f mm, %d far, %d start overlaps%s",
            "bump test" if probe else "settle", out.get("engine", "?"), out.get("objects", 0),
            1000 * out.get("max_moved", 0), 1000 * out.get("median_moved", 0), len(out.get("moved_far", {})),
            out.get("overlap_count", len(out.get("start_overlaps", []))),
            f", physx load {t.get('load_s')} s + {t.get('wall_s')} s for {t.get('simulated_s')} s simulated" if t else "")
    if not probe:
        for k, v in out.get("moved_far", {}).items():
            log.debug("  moved far: %s %.0f mm", k, 1000 * v)


def _mujoco():
    """MuJoCo, or a clear message on how to get it."""
    try:
        import mujoco
    except ImportError as e:
        raise ImportError("settle() and check() with MuJoCo need it: pip install 'generator-jukebox[mujoco]'; "
                          'inside Isaac Sim they run on PhysX instead (Scene(engine="isaac"))') from e
    return mujoco


def _trip(strength: float, rng: random.Random) -> list[tuple[float, tuple[float, float, float]]]:
    """A drive robot's trip as (seconds, acceleration) steps in MuJoCo's frame (Z up): three legs along grid
    directions, each starting at `strength`, cruising over bumps (short vertical and sideways jolts), braking 1.5
    times harder, then a turn on the spot (a sideways pull). Accelerations in m/s²."""
    steps: list[tuple[float, tuple[float, float, float]]] = []
    for _ in range(3):
        a = rng.choice((0.0, 0.5, 1.0, 1.5)) * math.pi
        dx, dy = math.cos(a), math.sin(a)
        s = strength * rng.uniform(0.8, 1.2)
        steps.append((0.5, (s * dx, s * dy, 0.0)))                                   # start
        for _ in range(rng.randint(3, 6)):                                           # cruise over floor joints
            steps.append((rng.uniform(0.08, 0.2), (0.0, 0.0, 0.0)))
            side, up = rng.uniform(-0.5, 0.5) * s, rng.uniform(0.3, 0.6) * 9.81
            steps.append((0.03, (side * -dy, side * dx, up)))                        # a jolt up...
            steps.append((0.03, (0.0, 0.0, -0.5 * up)))                              # ...and down
        steps.append((0.35, (-1.5 * s * dx, -1.5 * s * dy, 0.0)))                    # brake
        steps.append((0.3, (0.0, 0.0, 0.0)))
        turn = rng.choice((-1.0, 1.0)) * 0.6 * s
        steps.append((0.6, (turn * -dy, turn * dx, 0.0)))                            # turn on the spot
        steps.append((0.3, (0.0, 0.0, 0.0)))
    return steps


def _hang_samples(pts, tris, res: float):
    """Surface points for hanging, fast on fine meshes (a pegboard is tens of thousands of small triangles): a triangle
    smaller than `res` gives its corners, edge middles and centre; bigger ones go through `pack.surface_samples`."""
    import numpy as np

    a, b, c = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
    longest = np.maximum.reduce([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1)])
    small = longest <= res
    a_, b_, c_ = a[small], b[small], c[small]
    out = [a_, b_, c_, (a_ + b_) / 2, (b_ + c_) / 2, (c_ + a_) / 2, (a_ + b_ + c_) / 3]
    big = ~small
    if big.any():                                                        # slivers: cost follows area and edges, not edge²
        A, B, C = a[big], b[big], c[big]
        step = res / 2
        for P, Q in ((A, B), (B, C), (C, A)):                            # edges
            n = np.ceil(np.linalg.norm(Q - P, axis=1) / step).astype(int) + 1
            idx = np.repeat(np.arange(len(P)), n)
            # np.linspace(0, 1, k) for every edge at once, bit for bit: j * (1 / (k - 1)), the last one exactly 1
            j = np.arange(len(idx), dtype=np.float64) - np.repeat(np.cumsum(n) - n, n)
            w = j * np.repeat(1.0 / np.maximum(n - 1, 1), n)
            w[(np.cumsum(n) - 1)[n > 1]] = 1.0
            w = w[:, None]
            out.append(P[idx] + (Q[idx] - P[idx]) * w)
        area = np.linalg.norm(np.cross(B - A, C - A), axis=1) / 2
        n = np.ceil(area / step ** 2).astype(int)                       # interior: one point per step² of area
        idx = np.repeat(np.arange(len(A)), n)
        rng = np.random.default_rng(0)
        u, v = rng.random(len(idx)), rng.random(len(idx))
        flip = u + v > 1
        u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
        out.append(A[idx] + (B[idx] - A[idx]) * u[:, None] + (C[idx] - A[idx]) * v[:, None])
    return np.concatenate(out)


def tray_boxes(size, columns: int = 4, rows: int = 1, wall: float = 0.006, floor: float = 0.004):
    """A tray with `columns` x `rows` compartments, as boxes for `Scene.add_boxes`: size = (x, height, z) outside,
    origin at the middle of its underside. A cutlery organiser is a (0.40, 0.05, 0.32) tray with 4 columns."""
    sx, sy, sz = size
    out = [((sx, floor, sz), (0, floor / 2, 0))]
    y = floor + (sy - floor) / 2
    for k in range(columns + 1):                                       # walls along z, left to right
        x = -sx / 2 + wall / 2 + k * (sx - wall) / columns
        out.append(((wall, sy - floor, sz), (x, y, 0)))
    for k in range(rows + 1):                                          # walls along x, back to front
        z = -sz / 2 + wall / 2 + k * (sz - wall) / rows
        out.append(((sx, sy - floor, wall), (0, y, z)))
    return out


class _Fetcher:
    """A helper's items' files, downloaded in parallel (`workers` at a time) up to `window` distinct items ahead of the
    one its loop is at: the loop waits for one file, not for each in turn, and a helper that stops early (a full
    holder) leaves at most `window` files fetched and not used."""

    def __init__(self, items, assets, workers: int, window: int):
        from concurrent.futures import ThreadPoolExecutor
        import threading

        self.order: list = []
        self.index: dict[str, int] = {}
        for i in items:
            h = getattr(i, "hash", None)
            if h and h not in self.index and getattr(i, "_client", None) is not None:
                self.index[h] = len(self.order)
                self.order.append(i)
        self.assets, self.window = assets, window
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="jukebox-fetch")
        self.futures: dict[str, Any] = {}
        self.next = 0
        self.lock = threading.Lock()
        self._submit_to(window)

    def _submit_to(self, n: int) -> None:
        with self.lock:
            while self.next < min(n, len(self.order)):
                i = self.order[self.next]
                self.futures[i.hash] = self.pool.submit(i.download, self.assets)
                self.next += 1

    def get(self, inst) -> "Path | None":
        k = self.index.get(getattr(inst, "hash", None))
        if k is None:
            return None
        self._submit_to(k + 1 + self.window)
        try:
            return self.futures[inst.hash].result()
        except Exception:
            return None                        # downloaded again by the caller, whose error is then raised

    def close(self) -> None:
        self.pool.shutdown(wait=True, cancel_futures=True)


def _ahead(fn, arg: str):
    """A placing helper whose items' files (`arg`: its items argument; "lanes" for rows) download in parallel
    ahead of its loop, `Client.parallel` at a time (1: one by one, as they are reached)."""
    import functools
    import inspect

    sig = inspect.signature(fn)

    @functools.wraps(fn)
    def wrapper(self, *a, **k):
        workers = int(getattr(self.client, "parallel", 1) or 1)
        b = sig.bind(self, *a, **k)
        items = b.arguments.get(arg)
        if workers < 2 or items is None:
            return fn(self, *a, **k)
        if arg == "lanes":
            items = [list(lane) for lane in items]
            flat = [i for lane in items for i in lane]
        else:
            items = flat = list(items)
        b.arguments[arg] = items
        f = _Fetcher(flat, self.assets, workers, 2 * workers)
        if len(f.order) < 2:
            f.close()
            return fn(*b.args, **b.kwargs)
        self._fetchers.append(f)
        try:
            return fn(*b.args, **b.kwargs)
        finally:
            self._fetchers.remove(f)
            f.close()

    return wrapper


for _name, _arg in (("fill", "items"), ("pour", "items"), ("scatter", "items"), ("stack", "items"),
                    ("palletize", "boxes"), ("rows", "lanes"), ("slots", "items"), ("hang", "items")):
    setattr(Scene, _name, _ahead(getattr(Scene, _name), _arg))


def _timed(fn):
    """Record a policy's wall time on the Report it returns (profiling)."""
    import functools
    import time as _time

    @functools.wraps(fn)
    def wrapper(self, *a, **k):
        t = _time.perf_counter()
        r = fn(self, *a, **k)
        if isinstance(r, Report):
            r.seconds = round(_time.perf_counter() - t, 3)
        elif isinstance(r, dict) and fn.__name__ == "settle":
            r["seconds"] = round(_time.perf_counter() - t, 3)
        self.timing[fn.__name__] = self.timing.get(fn.__name__, 0.0) + _time.perf_counter() - t
        return r

    return wrapper


for _name in ("fill", "scatter", "stack", "rows", "slots", "palletize", "hang", "check", "settle", "to_stage", "export_glb", "to_app", "add", "shelves",
              "compartments"):
    setattr(Scene, _name, _timed(getattr(Scene, _name)))


def _quat(R):
    """3 x 3 rotation -> (w, x, y, z), MuJoCo's order."""
    x, y, z, w = pack.quaternion(R)
    return (w, x, y, z)


def find_slots(pts, tris, R: float, T: float, res: float = 0.0005, clearance: float = 0.0005,
               floor_tol: float = 0.006, tine_min: float = 0.03, cx_step: float = 0.005) -> dict:
    """Upright-plate slots in a wire rack, from its geometry (see Scene.slots). Plate: radius R, thickness T, standing
    in the x/y plane, its thickness along z (the rack's depth)."""
    import numpy as np

    g = pack.rasterize(pack.surface_samples(pts, tris, res), res)
    top = g.top
    floor = float(np.percentile(top[np.isfinite(top)], 15))
    half = int(round((T / 2 + clearance) / res))                       # nearest cell: ceil ate the last half mm
    M = np.full_like(top, -np.inf)
    for d in range(-half, half + 1):
        if d >= 0:
            M[: g.nz - d] = np.maximum(M[: g.nz - d], top[d:])
        else:
            M[-d:] = np.maximum(M[-d:], top[: g.nz + d])
    r = int(R / res)
    rest = np.full_like(top, -np.inf)
    for d in range(-r, r + 1):
        lift = math.sqrt(max(R * R - (d * res) ** 2, 0.0))
        if d >= 0:
            rest[:, : g.nx - d] = np.maximum(rest[:, : g.nx - d], M[:, d:] + lift)
        else:
            rest[:, -d:] = np.maximum(rest[:, -d:], M[:, : g.nx + d] + lift)
    deep = np.isfinite(rest) & (rest - R <= floor + floor_tol)
    tall = np.isfinite(top) & (top >= floor + tine_min)
    xs = np.arange(g.nx) * res + g.x0 + res / 2
    zs = np.arange(g.nz) * res + g.z0 + res / 2
    inside = (xs - R >= xs[0] + 0.01) & (xs + R <= xs[-1] - 0.01)
    reach = half + int(0.012 / res)
    per_column = []
    for i in np.flatnonzero(inside)[:: max(1, int(cx_step / res))]:
        col = deep[:, i]
        edges = np.flatnonzero(np.diff(np.r_[0, col.astype(int), 0]))
        band = slice(max(0, i - int(0.8 * r)), min(g.nx, i + int(0.8 * r)))
        slots = []
        for a, b in zip(edges[::2], edges[1::2]):
            for c in ([(a + b - 1) // 2] if (b - a) * res < 0.006 else [a, b - 1]):
                before = tall[max(0, c - reach): max(0, c - half), band].any()
                after = tall[c + half + 1: c + reach + 1, band].any()
                if before or after:
                    slots.append(dict(x=float(xs[i]), z=float(zs[c]), y=float(rest[c, i]),
                                      leans=not (before and after)))
        kept = []
        for s in sorted(slots, key=lambda s: s["z"]):
            if not kept or s["z"] - kept[-1]["z"] >= T + 2 * clearance:
                kept.append(s)
        per_column.append((float(xs[i]), kept, int(tall[:, max(0, i - r): min(g.nx, i + r)].sum())))
    if not per_column:
        return dict(floor=floor, column=None, slots=[])
    score = lambda k: (sum(not s["leans"] for s in k), len(k))
    most = max(score(k) for _, k, _ in per_column)
    column, kept, _ = max((c for c in per_column if score(c[1]) == most), key=lambda c: c[2])
    return dict(floor=floor, column=column, slots=kept)
