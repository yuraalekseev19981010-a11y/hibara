"""Витринные рендеры орка: студийный свет (ключ, заполнение, контр), тень на полу, AgX, тушевая обводка.
python3 -I orc_show.py <blend> <out_dir> <samples> <views>
views: front, side, back, tql (ортографические, как лист), head (крупно 3/4 влево), hero (3/4 перспектива)
env: RES, OUTLINE (толщина линии, px), BG (#hex фона)"""
import math, os, sys
import bpy
from mathutils import Vector, Matrix

SRC, OUT, SAMPLES, VIEWS = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4].split(",")
bpy.ops.wm.open_mainfile(filepath=SRC, load_ui=False, use_scripts=False)
scn = bpy.context.scene
os.makedirs(OUT, exist_ok=True)


def srgb(h):
    h = h.lstrip("#")
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c) + (1.0,)


lo, hi = Vector((1e9,) * 3), Vector((-1e9,) * 3)
dg = bpy.context.evaluated_depsgraph_get()
for o in scn.objects:
    if o.type == "MESH":
        for c in o.evaluated_get(dg).bound_box:
            w = o.matrix_world @ Vector(c)
            lo, hi = Vector(map(min, lo, w)), Vector(map(max, hi, w))
H = hi.z
C = Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, H / 2))
bg = os.environ.get("BG", "#f2f0ec")
bpy.ops.mesh.primitive_plane_add(size=H * 20, location=(C.x, C.y, 0))
floor = bpy.context.object
fm = bpy.data.materials.new("Floor")
fm.use_nodes = True
fb = fm.node_tree.nodes["Principled BSDF"]
fb.inputs["Base Color"].default_value = srgb(bg)
fb.inputs["Roughness"].default_value = 1.0
floor.data.materials.append(fm)
floor.is_shadow_catcher = True
nl0 = bpy.data.collections.get("NoLine") or bpy.data.collections.new("NoLine")
if nl0.name not in scn.collection.children:
    scn.collection.children.link(nl0)
nl0.objects.link(floor)
w = bpy.data.worlds.new("W")
w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = srgb("#d4d8de")
w.node_tree.nodes["Background"].inputs[1].default_value = 0.35
scn.world = w

RIG = []


def area(name, rel, size, energy, col="#ffffff"):
    ld = bpy.data.lights.new(name, "AREA")
    ld.size = size * H
    ld.energy = energy * H * H
    ld.color = srgb(col)[:3]
    o = bpy.data.objects.new(name, ld)
    scn.collection.objects.link(o)
    RIG.append((o, Vector(rel)))
    return o


area("Key", (1.0, -0.75, 1.0), 0.7, 24, "#fff1e0")
area("Fill", (0.7, 1.0, 0.35), 1.2, 9, "#dfe8ff")
area("Rim", (-1.1, 0.4, 0.8), 0.45, 26, "#ffffff")
area("Rim2", (-0.9, -0.8, 0.5), 0.45, 12, "#ffeedd")


def place_rig(az):
    R = Matrix.Rotation(az, 4, "Z")
    for o, rel in RIG:
        o.location = C + (R @ rel) * H
        o.rotation_euler = (C + Vector((0, 0, 0.1 * H)) - o.location).to_track_quat("-Z", "Y").to_euler()


cd = bpy.data.cameras.new("Cam")
cam = bpy.data.objects.new("Cam", cd)
scn.collection.objects.link(cam)
scn.camera = cam
cd.clip_end = H * 60
sk = scn.objects.get("Skull")
HC = sum((sk.matrix_world @ Vector(c) for c in sk.bound_box), Vector()) / 8 if sk else C

scn.render.engine = "CYCLES"
scn.cycles.device = "CPU"
scn.cycles.samples = SAMPLES
scn.cycles.use_adaptive_sampling = True
scn.cycles.use_denoising = True
scn.cycles.max_bounces = 8
scn.render.film_transparent = True
try:
    scn.view_settings.view_transform = "AgX"
    scn.view_settings.look = "AgX - Base Contrast"
    scn.view_settings.exposure = -0.25
except Exception:
    pass
R_ = int(os.environ.get("RES", 1000))
if os.environ.get("OUTLINE"):
    scn.render.use_freestyle = True
    scn.render.line_thickness_mode = "ABSOLUTE"
    scn.render.line_thickness = float(os.environ["OUTLINE"])
    fs = bpy.context.view_layer.freestyle_settings
    fs.crease_angle = math.radians(120)
    ls = fs.linesets[0] if len(fs.linesets) else fs.linesets.new("Ink")
    for k in ("select_silhouette", "select_border", "select_crease", "select_contour", "select_external_contour"):
        setattr(ls, k, True)
    nl = bpy.data.collections.get("NoLine")
    if nl:
        ls.select_by_collection = True
        ls.collection = nl
        ls.collection_negation = "EXCLUSIVE"
    st = ls.linestyle or bpy.data.linestyles.new("Ink")
    ls.linestyle = st
    st.color = (0.06, 0.05, 0.045)
    st.alpha = 0.85
    st.thickness = 1.0
D = H * 4
for v in VIEWS:
    if v in ("front", "side", "back", "tql"):
        az = {"front": 0.0, "side": math.pi / 2, "back": math.pi, "tql": math.radians(37)}[v]
        d = Vector((math.cos(az), math.sin(az), 0))
        cd.type = "ORTHO"
        cd.sensor_fit = "VERTICAL"
        cd.ortho_scale = H * 1.1
        cam.location = Vector((C.x, C.y, H * 0.5)) + d * D
        cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
        side_ = Vector((-d.y, d.x, 0))                        # ширина сцены поперёк взгляда (гончие и т. п.)
        ws = [ (Vector(c_) - C).dot(side_) for o in scn.objects if o.type == "MESH" and o.name != "Plane"
               for c_ in [o.matrix_world @ Vector(b) for b in o.bound_box]]
        half = max(abs(min(ws)), abs(max(ws))) if ws else H * 0.3
        asp = max(0.62, (2 * half + 0.1 * H) / (H * 1.1))
        scn.render.resolution_x, scn.render.resolution_y = int(R_ * asp), R_
    elif v == "head":
        az = math.radians(40)
        d = Vector((math.cos(az), math.sin(az), 0.05)).normalized()
        cd.type = "PERSP"
        cd.lens = 85
        tgt = HC + Vector((0.0, 0.0, -0.012 * H))
        cam.location = tgt + d * H * 0.7
        cam.rotation_euler = (tgt - cam.location).to_track_quat("-Z", "Y").to_euler()
        scn.render.resolution_x, scn.render.resolution_y = int(R_ * 0.8), R_
    else:                                                     # hero
        az = math.radians(32)
        d = Vector((math.cos(az), math.sin(az), 0.08)).normalized()
        cd.type = "PERSP"
        cd.lens = 55
        tgt = C + Vector((0, 0, 0.02 * H))
        cam.location = tgt + d * H * 2.6
        cam.rotation_euler = (tgt - cam.location).to_track_quat("-Z", "Y").to_euler()
        scn.render.resolution_x, scn.render.resolution_y = int(R_ * 0.75), R_
    place_rig(az)
    scn.render.filepath = os.path.join(OUT, f"{v}.png")
    bpy.ops.render.render(write_still=True)
    print("[show]", v, flush=True)
