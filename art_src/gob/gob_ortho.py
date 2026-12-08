"""Ортографические силуэты гоблина для сверки с листом: front (+X), side (−Y), back (−X).
python3 -I gob_ortho.py <blend> <out_dir> [solid|cycles]"""
import math
import os
import sys

import bpy
from mathutils import Vector

SRC, OUT = sys.argv[1], sys.argv[2]
MODE = sys.argv[3] if len(sys.argv) > 3 else "solid"
bpy.ops.wm.open_mainfile(filepath=SRC, load_ui=False, use_scripts=False)
scn = bpy.context.scene
os.makedirs(OUT, exist_ok=True)
PX = 600            # пикселей на метр
scn.render.resolution_x, scn.render.resolution_y = 720, 720
scn.render.film_transparent = True
if MODE == "solid":
    scn.render.engine = "BLENDER_WORKBENCH"
    scn.display.shading.light = "STUDIO"
    scn.display.shading.color_type = "OBJECT" if False else "MATERIAL"
else:
    scn.render.engine = "CYCLES"
    scn.cycles.samples = int(os.environ.get("SAMPLES", 24))
    scn.cycles.use_denoising = True
    w = bpy.data.worlds.new("W")
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (0.8, 0.82, 0.85, 1)
    w.node_tree.nodes["Background"].inputs[1].default_value = 0.9
    scn.world = w
    ld = bpy.data.lights.new("Key", "SUN")
    ld.energy = 3.2
    ld.angle = 0.3
    lo = bpy.data.objects.new("Key", ld)
    scn.collection.objects.link(lo)
    lo.rotation_euler = (math.radians(35), 0, math.radians(70))
    ld2 = bpy.data.lights.new("Fill", "SUN")
    ld2.energy = 1.2
    lo2 = bpy.data.objects.new("Fill", ld2)
    scn.collection.objects.link(lo2)
    lo2.rotation_euler = (math.radians(60), 0, math.radians(-120))
try:
    scn.view_settings.view_transform = "AgX"
except Exception:
    pass
if os.environ.get("OUTLINE"):
    scn.render.use_freestyle = True
    scn.render.line_thickness_mode = "ABSOLUTE"
    scn.render.line_thickness = float(os.environ.get("OUTLINE"))
    fs = bpy.context.view_layer.freestyle_settings
    fs.crease_angle = math.radians(128)
    ls = fs.linesets[0] if len(fs.linesets) else fs.linesets.new("Ink")
    for k in ("select_silhouette", "select_border", "select_crease", "select_contour", "select_external_contour"):
        setattr(ls, k, True)
    st = ls.linestyle or bpy.data.linestyles.new("Ink")
    ls.linestyle = st
    st.color = (0.05, 0.045, 0.04)
    st.alpha = 0.9
cd = bpy.data.cameras.new("Cam")
cd.type = "ORTHO"
cd.ortho_scale = 720 / PX
cam = bpy.data.objects.new("Cam", cd)
scn.collection.objects.link(cam)
scn.camera = cam
ZC = 0.55
for v, loc, rot in (("front", (3, 0, ZC), (math.pi / 2, 0, math.pi / 2)),
                    ("side", (0, -3, ZC), (math.pi / 2, 0, 0)),
                    ("back", (-3, 0, ZC), (math.pi / 2, 0, -math.pi / 2))):
    cam.location = loc
    cam.rotation_euler = rot
    scn.render.filepath = os.path.join(OUT, f"{v}.png")
    bpy.ops.render.render(write_still=True)
print("[ortho] done; ground at y =", 360 + ZC * PX)
