"""Render an object's visual mesh next to its colliders (one colour per convex shape), for each engine.

    python tools/render_colliders.py BENCH_DIR OBJECT [ENGINE ...]      (needs bpy: pip install bpy)

Reads BENCH_DIR/assets (the object's GLB, found from results.json) and BENCH_DIR/shapes/<object>-<engine>.npz written
by tools/collider_bench.py; writes BENCH_DIR/renders/<object>.png: visual | engine 1 | engine 2 ..., same camera.
"""
import colorsys
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

bench, obj = Path(sys.argv[1]), sys.argv[2]
engines = sys.argv[3:] or ["ours", "coacd-0.05", "coacd-0.03"]
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from collider_bench import OBJECTS  # noqa: E402  the same requests as the benchmark: the GLB comes from the cache
from generator_jukebox.client import Client  # noqa: E402

name, slug, opts, role = next(o for o in OBJECTS if o[0] == obj)
glb = Client().instance(slug, format="glb", **opts).download(bench / "assets")


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scn = bpy.context.scene
    scn.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in {e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items} else "BLENDER_EEVEE"
    w = bpy.data.worlds.new("w"); scn.world = w; w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (0.95, 0.95, 0.95, 1)
    for name, energy, rot in (("key", 3.5, (50, 0, 30)), ("fill", 1.5, (60, 0, 210))):
        sun = bpy.data.objects.new(name, bpy.data.lights.new(name, "SUN")); sun.data.energy = energy
        sun.rotation_euler = [math.radians(a) for a in rot]; scn.collection.objects.link(sun)
    return scn


def material(rgb):
    m = bpy.data.materials.new(str(rgb)); m.use_nodes = True
    m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*rgb, 1)
    return m


def add_mesh(v, f, mat, name="m"):
    me = bpy.data.meshes.new(name); me.from_pydata([tuple(p) for p in v], [], [tuple(int(i) for i in t) for t in f]); me.update()
    o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o); o.data.materials.append(mat)
    return o


def frame_and_render(scn, objs, path, w=520, h=440):
    lo = Vector((math.inf,) * 3); hi = Vector((-math.inf,) * 3)
    for o in objs:
        for c in o.bound_box:
            p = o.matrix_world @ Vector(c); lo = Vector(map(min, lo, p)); hi = Vector(map(max, hi, p))
    centre, size = (lo + hi) / 2, max((hi - lo).length, 1e-3)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); scn.collection.objects.link(cam); scn.camera = cam
    d = Vector((1.0, -1.3, 0.9)).normalized()
    cam.location = centre + d * size * 1.5
    cam.rotation_euler = (centre - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam.data.lens = 50
    scn.render.resolution_x, scn.render.resolution_y = w, h
    scn.render.filepath = str(path); bpy.ops.render.render(write_still=True)


out = bench / "renders"; out.mkdir(exist_ok=True)
tiles = []
# visual: the GLB, glTF is Y up; shapes are in the same file frame (the benchmark reads parts in the file's frame)
scn = reset()
bpy.ops.import_scene.gltf(filepath=str(glb))
vis = [o for o in scn.objects if o.type == "MESH"]   # the importer turns glTF's Y up to Z up, as the shapes below
frame_and_render(scn, vis, out / f"{obj}__visual.png"); tiles.append(("visual", out / f"{obj}__visual.png"))
for e in engines:
    z = bench / "shapes" / f"{obj}-{e}.npz"
    if not z.exists():
        continue
    d = np.load(z); vo = np.concatenate(([0], np.cumsum(d["nv"]))); fo = np.concatenate(([0], np.cumsum(d["nf"])))
    scn = reset(); objs = []
    n = len(d["nv"])
    for k in range(n):
        rgb = colorsys.hsv_to_rgb((k * 0.618) % 1.0, 0.55, 0.9)
        v = d["v"][vo[k]:vo[k + 1]]; v = np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1)      # file Y up -> Blender Z up
        objs.append(add_mesh(v, d["f"][fo[k]:fo[k + 1]], material(rgb), f"s{k}"))
    frame_and_render(scn, objs, out / f"{obj}__{e}.png"); tiles.append((f"{e} ({n})", out / f"{obj}__{e}.png"))
print(json.dumps([[t, str(p)] for t, p in tiles]))
