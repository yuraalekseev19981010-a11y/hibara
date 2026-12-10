"""Ортогональные виды орка для сверки с листом: front (+X), side (с +Y — смотрит влево, как на листе), back, tq.
python3 -I orc_ortho.py <blend> <out_dir> [solid|cycles]"""
import math, os, sys
import bpy
from mathutils import Vector
SRC, OUT = sys.argv[1], sys.argv[2]
MODE = sys.argv[3] if len(sys.argv) > 3 else "solid"
bpy.ops.wm.open_mainfile(filepath=SRC, load_ui=False, use_scripts=False)
scn = bpy.context.scene
os.makedirs(OUT, exist_ok=True)
lo, hi = Vector((1e9,) * 3), Vector((-1e9,) * 3)
for o in scn.objects:
    if o.type == "MESH":
        for c in o.bound_box:
            p = o.matrix_world @ Vector(c)
            lo, hi = Vector(map(min, lo, p)), Vector(map(max, hi, p))
H = hi.z
R = int(os.environ.get("RES", 900))
scn.render.resolution_x, scn.render.resolution_y = R, R
scn.render.film_transparent = True
if MODE == "solid":
    scn.render.engine = "BLENDER_WORKBENCH"
    scn.display.shading.light = "STUDIO"
    scn.display.shading.color_type = "MATERIAL"
else:
    scn.render.engine = "CYCLES"
    scn.cycles.samples = int(os.environ.get("SAMPLES", 24))
    scn.cycles.use_denoising = True
    w = bpy.data.worlds.new("W"); w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (0.8, 0.82, 0.85, 1)
    w.node_tree.nodes["Background"].inputs[1].default_value = 0.9
    scn.world = w
    for nm, en, rot in (("Key", 3.2, (35, 0, 70)), ("Fill", 1.2, (60, 0, -120))):
        ld = bpy.data.lights.new(nm, "SUN"); ld.energy = en; ld.angle = 0.3
        lo_ = bpy.data.objects.new(nm, ld); scn.collection.objects.link(lo_)
        lo_.rotation_euler = tuple(math.radians(a) for a in rot)
try:
    scn.view_settings.view_transform = "AgX"
except Exception:
    pass
if os.environ.get("OUTLINE"):
    scn.render.use_freestyle = True
    scn.render.line_thickness_mode = "ABSOLUTE"
    scn.render.line_thickness = float(os.environ["OUTLINE"])
    fs = bpy.context.view_layer.freestyle_settings
    fs.crease_angle = math.radians(128)
    ls = fs.linesets[0] if len(fs.linesets) else fs.linesets.new("Ink")
    for k in ("select_silhouette", "select_border", "select_crease", "select_contour", "select_external_contour"):
        setattr(ls, k, True)
    st = ls.linestyle or bpy.data.linestyles.new("Ink"); ls.linestyle = st
    st.color = (0.05, 0.045, 0.04); st.alpha = 0.9
cd = bpy.data.cameras.new("Cam"); cd.type = "ORTHO"; cd.ortho_scale = H * 1.12
cam = bpy.data.objects.new("Cam", cd); scn.collection.objects.link(cam); scn.camera = cam
ZC = H * 0.5
if os.environ.get("CROP"):
    ZC, cd.ortho_scale = map(float, os.environ["CROP"].split(","))
D = H * 3
views = (("front", (D, 0, ZC), (90, 0, 90)), ("side", (0, D, ZC), (90, 0, 180)), ("back", (-D, 0, ZC), (90, 0, -90)),
         ("tq", (D * 0.8, -D * 0.6, ZC), (90, 0, 53)), ("tql", (D * 0.8, D * 0.6, ZC), (90, 0, 127)))
for v, loc, rot in views:
    if os.environ.get("VIEWS") and v not in os.environ["VIEWS"].split(","):
        continue
    cam.location = loc; cam.rotation_euler = tuple(math.radians(a) for a in rot)
    scn.render.filepath = os.path.join(OUT, f"{v}.png")
    bpy.ops.render.render(write_still=True)
import json
json.dump(dict(ZC=ZC, scale=cd.ortho_scale, R=R, S=float(os.environ.get("ORC_SCALE", 2.0))), open(os.path.join(OUT, "meta.json"), "w"))
print("[ortho] done H=%.3f" % H)
