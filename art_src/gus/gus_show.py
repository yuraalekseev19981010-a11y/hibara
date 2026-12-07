"""Showcase renders of gus_full.blend.

python3 -I gus_show.py <out_dir> <engine: draft|cycles> <samples> <view,view,...> [frame]
views: three_quarter, side, top, head, under
"""
import math
import os
import sys

import bpy
from mathutils import Vector

OUT, ENGINE, SAMPLES, VIEWS = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4].split(",")
FRAME = int(sys.argv[5]) if len(sys.argv) > 5 else 0
SRC = os.environ.get("GUS_BLEND") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "gus_full.blend")
bpy.ops.wm.open_mainfile(filepath=SRC, load_ui=False, use_scripts=False)
scn = bpy.context.scene
L = 0.955
os.makedirs(OUT, exist_ok=True)


def srgb(h):
    h = h.lstrip("#")
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c) + (1.0,)


# studio: floor, soft world, three area lights
bpy.ops.mesh.primitive_plane_add(size=30, location=(0.5, 0, 0))
floor = bpy.context.object
fm = bpy.data.materials.new("Floor")
fm.use_nodes = True
fb = fm.node_tree.nodes["Principled BSDF"]
fb.inputs["Base Color"].default_value = srgb("#a9a498")
fb.inputs["Roughness"].default_value = 0.9
floor.data.materials.append(fm)
w = bpy.data.worlds.new("W")
w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = srgb("#c8ccd2")
w.node_tree.nodes["Background"].inputs[1].default_value = 0.22
scn.world = w


def area(name, loc, target, size, energy, col="#ffffff"):
    ld = bpy.data.lights.new(name, "AREA")
    ld.size = size
    ld.energy = energy
    ld.color = srgb(col)[:3]
    o = bpy.data.objects.new(name, ld)
    scn.collection.objects.link(o)
    o.location = loc
    o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()


area("Key", (-0.2, -1.3, 1.5), (0.5, 0, 0.05), 1.4, 75, "#fff4e6")
area("Fill", (1.6, 1.2, 0.8), (0.5, 0, 0.05), 1.8, 22, "#dfe8ff")
area("Rim", (1.9, 0.6, 0.5), (0.7, 0, 0.1), 0.6, 45, "#ffffff")

cd = bpy.data.cameras.new("Cam")
cam = bpy.data.objects.new("Cam", cd)
scn.collection.objects.link(cam)
scn.camera = cam

VIEWS_DEF = {
    "three_quarter": ((1.55, -1.05, 0.62), (0.56, 0, 0.06), 42),
    "side": ((0.53, -2.25, 0.16), (0.53, 0, 0.07), 45),
    "top": ((0.53, 0.0, 1.75), (0.53, 0.0, 0.0), 50),
    "head": ((L + 0.42, -0.30, 0.10), (L + 0.06, 0.0, 0.055), 70),
    "back": ((0.78, -0.62, 0.52), (0.42, 0.0, 0.13), 48),
    "head_wide": ((L + 0.70, -0.52, 0.26), (L + 0.06, 0.0, 0.09), 58),
    "under": ((L + 0.30, -0.05, 0.012), (L + 0.05, 0.0, 0.05), 55),
}

if ENGINE == "draft":
    scn.render.engine = "BLENDER_WORKBENCH"
    scn.display.shading.light = "STUDIO"
    scn.display.shading.color_type = "MATERIAL"
    scn.display.shading.show_cavity = True
else:
    scn.render.engine = "CYCLES"
    scn.cycles.device = "CPU"
    scn.cycles.samples = SAMPLES
    scn.cycles.use_adaptive_sampling = True
    scn.cycles.use_denoising = True
    scn.cycles.max_bounces = 6
    scn.render.use_persistent_data = True
try:
    scn.view_settings.view_transform = "AgX"
    scn.view_settings.look = "AgX - Medium High Contrast"
except Exception:
    scn.view_settings.look = "None"
import os as _o
scn.render.resolution_x, scn.render.resolution_y = (int(_o.environ.get("RX", 1200)), int(_o.environ.get("RY", 720)))
scn.render.image_settings.file_format = "PNG"
scn.frame_set(FRAME)

for v in VIEWS:
    loc, tgt, lens = VIEWS_DEF[v]
    cam.location = loc
    cam.rotation_euler = (Vector(tgt) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    if v == "top":
        cam.rotation_euler = (0, 0, 0)
    cd.lens = lens
    piv = [o for o in scn.objects if o.name.startswith("JawPivot")]
    for p in piv:   # пасть раскрыта на кадрах головы
        act = bpy.data.actions.get("Bite1" if p.name == "JawPivot1" else "Bite-1")
        p.animation_data.action = act if v in ("head", "under", "head_wide") else None
    frames = [int(f) for f in os.environ.get("FRAMES", "").split(",") if f] or [8 if v in ("head", "under", "head_wide") else FRAME]
    for f in frames:
        scn.frame_set(f)
        scn.render.filepath = os.path.join(OUT, f"{v}.png" if len(frames) == 1 else f"{v}_{f:02d}.png")
        bpy.ops.render.render(write_still=True)
    print("[show]", v, "done", flush=True)
