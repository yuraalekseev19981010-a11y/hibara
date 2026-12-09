"""Показные рендеры гоблина.

python3 -I drg_show.py <blend> <out_dir> <draft|cycles> <samples> <view,view,...>
views: three_quarter, side, front, top, head, head_open
env: RX, RY, ACTION (имя действия костей), FRAME
"""
import math
import os
import sys

import bpy
from mathutils import Vector

SRC, OUT, ENGINE, SAMPLES, VIEWS = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5].split(",")
bpy.ops.wm.open_mainfile(filepath=SRC, load_ui=False, use_scripts=False)
scn = bpy.context.scene
os.makedirs(OUT, exist_ok=True)


def srgb(h):
    h = h.lstrip("#")
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c) + (1.0,)


# размер модели — по всем сеткам
lo = Vector((1e9,) * 3)
hi = Vector((-1e9,) * 3)
dg = bpy.context.evaluated_depsgraph_get()
for o in scn.objects:
    if o.type == "MESH":
        for c in o.evaluated_get(dg).bound_box:
            w = o.matrix_world @ Vector(c)
            lo = Vector(map(min, lo, w))
            hi = Vector(map(max, hi, w))
C = (lo + hi) / 2
S = max(hi.x - lo.x, hi.y - lo.y, hi.z - lo.z)

bpy.ops.mesh.primitive_plane_add(size=S * 12, location=(C.x, C.y, 0))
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
w.node_tree.nodes["Background"].inputs[1].default_value = 0.25
scn.world = w


def area(name, rel, size, energy, col="#ffffff"):
    ld = bpy.data.lights.new(name, "AREA")
    ld.size = size * S
    ld.energy = energy * S * S
    ld.color = srgb(col)[:3]
    o = bpy.data.objects.new(name, ld)
    scn.collection.objects.link(o)
    o.location = C + Vector(rel) * S
    o.rotation_euler = (C - o.location).to_track_quat("-Z", "Y").to_euler()


area("Key", (-0.25, -0.9, 0.9), 0.9, 30, "#fff4e6")
area("Fill", (0.9, 0.8, 0.4), 1.1, 9, "#dfe8ff")
area("Rim", (1.0, 0.5, 0.25), 0.4, 16, "#ffffff")

cd = bpy.data.cameras.new("Cam")
cam = bpy.data.objects.new("Cam", cd)
scn.collection.objects.link(cam)
scn.camera = cam
cd.clip_end = S * 50
head = scn.objects.get("Skull")
HC = Vector(head.matrix_world.translation) if head else C
if head:
    hb = [head.matrix_world @ Vector(c) for c in head.bound_box]
    HC = sum(hb, Vector()) / 8


def views():
    return {
        "three_quarter": (C + Vector((1.35, -1.25, 0.32)) * S, C + Vector((0, 0, -0.02)) * S, 50),
        "side": (C + Vector((0.0, -2.1, 0.1)) * S, C, 50),
        "front": (C + Vector((2.1, 0.0, 0.12)) * S, C, 50),
        "back": (C + Vector((-2.1, 0.3, 0.12)) * S, C, 50),
        "top": (C + Vector((0, 0, 2.0)) * S, C, 50),
        "face": (HC + Vector((0.42, 0.0, 0.0)), HC + Vector((0, 0, -0.01)), 60),
        "profile": (HC + Vector((0.0, -0.42, 0.0)), HC + Vector((0.02, 0, -0.01)), 60),
        "head": (HC + Vector((0.62, -0.5, 0.1)) * 0.75, HC + Vector((0.03, 0, -0.01)), 55),
        "head_open": (HC + Vector((0.55, -0.75, 0.18)) * S * 0.45, HC + Vector((0.02, 0, -0.01)) * S, 55),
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
try:
    scn.view_settings.view_transform = "AgX"
    scn.view_settings.look = "AgX - Medium High Contrast"
except Exception:
    pass
scn.render.resolution_x, scn.render.resolution_y = int(os.environ.get("RX", 760)), int(os.environ.get("RY", 1000))
scn.render.image_settings.file_format = "PNG"
if os.environ.get("OUTLINE"):              # чернильный контур, как на листе (только показ)
    scn.render.use_freestyle = True
    scn.render.line_thickness_mode = "ABSOLUTE"
    scn.render.line_thickness = float(os.environ.get("OUTLINE"))
    fs = bpy.context.view_layer.freestyle_settings
    fs.crease_angle = math.radians(128)
    ls = fs.linesets[0] if len(fs.linesets) else fs.linesets.new("Ink")
    ls.select_silhouette = True
    ls.select_border = True
    ls.select_crease = True
    ls.select_contour = True
    ls.select_external_contour = True
    nl = bpy.data.collections.get("NoLine")
    if nl:                                  # пламя и свечение — без контура
        ls.select_by_collection = True
        ls.collection = nl
        ls.collection_negation = "EXCLUSIVE"
    st = ls.linestyle or bpy.data.linestyles.new("Ink")
    ls.linestyle = st
    st.color = (0.05, 0.045, 0.04)
    st.thickness = 1.0
    st.alpha = 0.9
arm = scn.objects.get("GobRig")
for v in VIEWS:
    act = os.environ.get("ACTION")
    if v == "head_open":
        act = "StandOpen"
    if arm and act and bpy.data.actions.get(act):
        arm.animation_data.action = bpy.data.actions[act]
    scn.frame_set(int(os.environ.get("FRAME", 0)))
    if v == "custom":
        loc = Vector(tuple(float(x) for x in os.environ["CAM"].split(",")))
        tgt = Vector(tuple(float(x) for x in os.environ["TGT"].split(",")))
        lens = float(os.environ.get("LENS", 60))
    else:
        loc, tgt, lens = views()[v]
    cam.location = loc
    cam.rotation_euler = (tgt - loc).to_track_quat("-Z", "Y").to_euler()
    if v == "top":
        cam.rotation_euler = (0, 0, 0)
    cd.lens = lens
    scn.render.filepath = os.path.join(OUT, os.environ.get("NAME", v) + ".png" if v == "custom" else f"{v}.png")
    bpy.ops.render.render(write_still=True)
    print("[show]", v, "done", flush=True)
