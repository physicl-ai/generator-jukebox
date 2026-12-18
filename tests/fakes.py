"""Stand-ins for the service, shared by the tests: a client that answers from local files, an Instance that is a
GLB written by the test, and the same object as a small USD file when to_stage() asks for it. No network."""
import hashlib

import numpy as np
import trimesh

from generator_jukebox.client import Dimensions
from generator_jukebox.place import load_parts


class Twin:
    """The USD version of an Item: one Z-up layer, a mesh per part, written on first use."""

    format = "usd"

    def __init__(self, item):
        self.item, self.hash = item, "usd" + item.hash[:40] + ("" if item.usd_mass is None else f"m{item.usd_mass}")

    def download(self, assets):
        from pathlib import Path

        from pxr import Gf, Usd, UsdGeom

        path = Path(assets) / self.hash / "object.usda"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            stage = Usd.Stage.CreateNew(str(path))
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
            UsdGeom.SetStageMetersPerUnit(stage, 1.0)
            root = UsdGeom.Xform.Define(stage, "/object")
            stage.SetDefaultPrim(root.GetPrim())
            if self.item.usd_mass:
                from pxr import UsdPhysics

                UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
                UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(float(self.item.usd_mass))
            for k, (name, p, t) in enumerate(load_parts(self.item.path)):
                mesh = UsdGeom.Mesh.Define(stage, f"/object/part_{k:02d}")
                mesh.CreatePointsAttr([Gf.Vec3f(float(x), float(-z), float(y)) for x, y, z in p])   # Y up -> Z up
                mesh.CreateFaceVertexCountsAttr([3] * len(t))
                mesh.CreateFaceVertexIndicesAttr([int(i) for i in np.asarray(t).ravel()])
            stage.GetRootLayer().Save()
        return path


class Item:
    """Stands in for an Instance: a local GLB, its hash, its slug."""

    format, quality = "glb", "high"

    def __init__(self, path, slug):
        self.path, self.slug = path, slug
        self.hash = hashlib.sha256(path.read_bytes()).hexdigest()
        self.preset, self.params, self.seed, self.intent = None, {}, 0, {}
        self.usd_mass = None  # set: its USD twin authors this mass on a rigid body, as the registry's files do
        self.mass = self.density = None  # as pc.instance(mass=, density=): the script's, not the file's
        self.version = "1"
        self.generator_id = "gen-" + slug.replace("/", "-")
        pts = np.concatenate([p for _, p, _ in load_parts(path)])
        lo, hi = pts.min(0), pts.max(0)
        self.dimensions = Dimensions(tuple(hi - lo), tuple(lo), tuple(hi), tuple((lo + hi) / 2))
        Client.items[slug] = self

    def download(self, assets):
        return self.path


class Client:
    """What Scene asks of the client: the scene's name, and each object again as USD for the stage."""

    items: dict = {}

    def set_scene(self, name, seed):
        pass

    def describe(self, slug):
        return {"id": "gen-" + slug.replace("/", "-")}

    def instance(self, slug, format="glb", **_):
        assert format == "usd", "the tests' objects are made here, not requested"
        return Twin(self.items[slug])


def glb(path, parts):
    """A GLB of named boxes: parts = {name: (size, centre)} in metres, Y up."""
    sc = trimesh.Scene()
    for name, (size, centre) in parts.items():
        sc.add_geometry(trimesh.creation.box(extents=size).apply_translation(centre), node_name=name, geom_name=name)
    sc.export(path)
    return path


def drawer(prefix, x, w=0.30, d=0.30, h=0.12, t=0.008):
    """An open box (floor and four walls), its inside x from x - w/2 to x + w/2, floor top at y = t."""
    return {f"{prefix}_floor": ((w + 2 * t, t, d + 2 * t), (x, t / 2, 0)),
            f"{prefix}_left": ((t, h, d + 2 * t), (x - w / 2 - t / 2, h / 2, 0)),
            f"{prefix}_right": ((t, h, d + 2 * t), (x + w / 2 + t / 2, h / 2, 0)),
            f"{prefix}_back": ((w, h, t), (x, h / 2, -d / 2 - t / 2)),
            f"{prefix}_front": ((w, h, t), (x, h / 2, d / 2 + t / 2))}


def balls(tmp_path, n, r=0.02):
    p = tmp_path / f"ball_{r}.glb"
    trimesh.creation.icosphere(subdivisions=2, radius=r).apply_translation([0, r, 0]).export(p)
    return [Item(p, "test/ball") for _ in range(n)]
