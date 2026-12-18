"""Render the Isaac USD stage (the file Isaac loads) with Blender: no Isaac, no RTX.

    python render_stage.py STAGE.usda OUT_PREFIX [eevee|cycles] [WIDTH HEIGHT]

Imports the stage's visible, render-purpose geometry (the invisible collision parts are guides: skipped), lights it,
aims two cameras (front, three-quarter) at its bounding box, writes OUT_PREFIX_front.png and OUT_PREFIX_3q.png, and a
third looking down at the placed objects (OUT_PREFIX_top.png: into totes, bins and drawers).
"""
import math
import os
import sys
import time

try:
    import bpy
except ImportError:
    sys.exit("render_stage.py needs Blender's bpy: on Python 3.11, pip install -e '.[mujoco,render]' (or pip install bpy)")
from mathutils import Vector

stage, prefix = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])   # Blender resolves a bare relative path elsewhere
engine = (sys.argv[3] if len(sys.argv) > 3 else "eevee").lower()
w, h = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (1400, 950)

t0 = time.time()
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.wm.usd_import(filepath=stage, import_guide=False, import_proxy=False, import_render=True,
                      import_visible_only=True, import_cameras=False, import_lights=False, import_materials=True)
meshes = [o for o in bpy.data.objects if o.type == "MESH"]
print(f"imported {len(meshes)} meshes in {time.time() - t0:.1f} s")

lo = Vector((math.inf,) * 3); hi = Vector((-math.inf,) * 3)
for o in meshes:
    for c in o.bound_box:
        p = o.matrix_world @ Vector(c)
        lo = Vector(map(min, lo, p)); hi = Vector(map(max, hi, p))
centre, size = (lo + hi) / 2, hi - lo
print("scene bounds (m):", [round(v, 2) for v in lo], [round(v, 2) for v in hi])

scn = bpy.context.scene
world = bpy.data.worlds.new("w"); scn.world = world; world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (0.93, 0.93, 0.93, 1)
world.node_tree.nodes["Background"].inputs[1].default_value = 0.8
for name, energy, rot in (("key", 3.5, (50, 0, 30)), ("fill", 1.2, (60, 0, 210))):
    sun = bpy.data.objects.new(name, bpy.data.lights.new(name, "SUN")); sun.data.energy = energy
    sun.rotation_euler = [math.radians(a) for a in rot]; scn.collection.objects.link(sun)

if engine == "cycles":
    scn.render.engine = "CYCLES"; scn.cycles.samples = 48
else:
    scn.render.engine = "BLENDER_EEVEE"
scn.render.resolution_x, scn.render.resolution_y = w, h
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); scn.collection.objects.link(cam); scn.camera = cam
cam.data.lens = 35
reach = max(size.x, size.z) * 1.15 / (2 * math.tan(cam.data.angle / 2)) + size.y / 2
views = {"front": Vector((0, -1, 0.18)), "3q": Vector((0.75, -1, 0.45))}


def fixed(o):  # a fixed thing (table, tote, fridge...): under the stage's "Fixed" prim; placed objects are not
    while o is not None:
        if o.name.split(".")[0] == "Fixed":
            return True
        o = o.parent
    return False


# "top": looking down at the placed objects (into totes, bins, drawers), framed on them with a margin
ilo = Vector((math.inf,) * 3); ihi = Vector((-math.inf,) * 3)
for o in meshes:
    if not fixed(o):
        for c in o.bound_box:
            p = o.matrix_world @ Vector(c)
            ilo = Vector(map(min, ilo, p)); ihi = Vector(map(max, ihi, p))
if ilo.x < math.inf:
    views["top"] = Vector((0.45, -1, 1.25))
    icentre = (ilo + ihi) / 2
    isize = Vector(max(v, 0.25) for v in (ihi - ilo))
    ireach = max(isize.x, isize.y, isize.z) * 1.5 / (2 * math.tan(cam.data.angle / 2)) + isize.z / 2
for view, d in views.items():
    at = icentre if view == "top" else centre
    cam.location = at + d.normalized() * (ireach if view == "top" else reach * (1.0 if view == "front" else 1.15))
    cam.rotation_euler = (at - cam.location).to_track_quat("-Z", "Y").to_euler()
    scn.render.filepath = f"{prefix}_{view}.png"
    t = time.time(); bpy.ops.render.render(write_still=True)
    print(f"{view}: {scn.render.filepath} in {time.time() - t:.1f} s")
