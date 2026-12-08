"""Дракон «Хибары» (Уголёк): одна параметрическая модель на четыре возраста.

DRG_STAGE = baby | young | adult | ancient   (по умолчанию adult)
Сохраняет <stage>_drg.blend: тело (одна сетка, лапы вросли в туловище), голова с нижней
челюстью, рога, шипы, глаза, зубы, когти, крылья-перепонки на пальцевых костях,
независимые кости и действия Stand, Walk, Fly, Sleep (+ *Open — с раскрытой пастью).

Единицы: 1 = 1 метр модели (масштаб в игре задаёт рендер спрайтов). Морда на +X, Z вверх.
"""
import math
import os
import random

import bpy
import bmesh
import numpy as np
from mathutils import Matrix, Quaternion, Vector, noise
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

HERE = os.path.dirname(os.path.abspath(__file__))
STAGE = os.environ.get("DRG_STAGE", "adult")
OUT = os.environ.get("DRG_OUT", HERE)

# ---------------------------------------------------------------- пропорции по возрастам
# Каждый возраст — правка взрослого: k* — множители, остальное — признаки.
_ADULT = dict(body=1.00, torso=1.00, neck=1.00, tail=1.00, leg=1.00, legr=1.00, head=1.00, snout=1.00, eye=1.00,
              wing=1.00, horn=1.00, horn2=True, crown=0, spine=1.00, girth=1.00, beard=1.0, mane=1.0, frill=1.0,
              fangs=1.0, lichen=0.0, tears=0.0, tone=1.0)
STAGES = {
    "adult": _ADULT,
    # детёныш: большая голова и глаза, короткие морда, шея, хвост и лапы, рожки-бугорки, крылья маленькие
    "baby": dict(_ADULT, torso=0.78, neck=0.55, tail=0.62, leg=0.66, legr=0.95, head=1.42, snout=0.62, eye=1.45,
                 wing=0.52, horn=0.32, horn2=False, spine=0.42, girth=0.88, beard=0.0, mane=0.3, frill=0.45,
                 fangs=0.35, tone=1.15),
    # молодой: вытянутый и тонкий, длинная шея, рога растут
    "young": dict(_ADULT, torso=1.02, neck=1.18, tail=1.12, leg=1.06, legr=0.84, head=0.96, snout=1.04, eye=1.15,
                  wing=0.92, horn=0.72, spine=0.7, girth=0.82, beard=0.45, mane=0.6, frill=0.8, fangs=0.8, tone=1.06),
    # древний: массивный, венец рогов, длинная бахрома, лишайник на чешуе, рваные перепонки
    "ancient": dict(_ADULT, torso=1.08, neck=1.04, tail=1.05, leg=1.04, legr=1.2, head=1.16, eye=0.85, wing=1.16,
                    horn=1.45, crown=2, spine=1.55, girth=1.2, beard=2.2, mane=1.7, frill=1.5, fangs=1.35,
                    lichen=1.0, tears=1.0, tone=0.86),
}
P = STAGES[STAGE]
RNG = random.Random(7)


def V(*a):
    return Vector(a)


def smooth(e0, e1, x):
    t = min(1.0, max(0.0, (x - e0) / (e1 - e0)))
    return t * t * (3 - 2 * t)


def srgb(h, a=1.0):
    h = h.lstrip("#")
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    c = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
    return (*c, a)


def catmull(pts, n):
    """Гладкая кривая через точки (Catmull-Rom, centripetal не нужен): n отсчётов + параметр 0..1."""
    pts = [Vector(p) for p in pts]
    P_ = [pts[0] * 2 - pts[1]] + pts + [pts[-1] * 2 - pts[-2]]
    seg = len(pts) - 1
    out = []
    for k in range(n):
        t = k / (n - 1) * seg
        i = min(int(t), seg - 1)
        u = t - i
        p0, p1, p2, p3 = P_[i], P_[i + 1], P_[i + 2], P_[i + 3]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * u * u * u))
    return out


def interp(table, s):
    """Линейная интерполяция по таблице [(s, value), ...]; value — число или кортеж."""
    if s <= table[0][0]:
        return table[0][1]
    for (s0, v0), (s1, v1) in zip(table, table[1:]):
        if s <= s1:
            t = (s - s0) / (s1 - s0)
            t = t * t * (3 - 2 * t)
            if isinstance(v0, tuple):
                return tuple(a + (b - a) * t for a, b in zip(v0, v1))
            return v0 + (v1 - v0) * t
    return table[-1][1]


def mesh_obj(name, verts, faces, mat=None, smooth_=True):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], faces)
    me.validate()
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    for f in me.polygons:
        f.use_smooth = smooth_
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    if mat:
        me.materials.append(mat)
    return o


def sweep(name, centers, frames, section, NA, mat=None, cap0=True, cap1=True):
    """Труба по центрам; section(i, th) -> (y, z) смещение в рамке (side, up)."""
    verts, faces = [], []
    for i, c in enumerate(centers):
        side, up = frames[i]
        for j in range(NA):
            th = 2 * math.pi * j / NA
            y, z = section(i, th)
            verts.append(c + side * y + up * z)
    n = len(centers)
    for i in range(n - 1):
        for j in range(NA):
            a, b = i * NA + j, i * NA + (j + 1) % NA
            faces.append((a, b, b + NA, a + NA))
    if cap0:
        verts.append(centers[0] - (centers[1] - centers[0]).normalized() * 0.002)
        t = len(verts) - 1
        faces += [(t, (j + 1) % NA, j) for j in range(NA)]
    if cap1:
        verts.append(centers[-1] + (centers[-1] - centers[-2]).normalized() * 0.002)
        t = len(verts) - 1
        last = (n - 1) * NA
        faces += [(t, last + j, last + (j + 1) % NA) for j in range(NA)]
    return mesh_obj(name, verts, faces, mat)


def frames_along(pts, ref_side=V(0, 1, 0)):
    out = []
    for i in range(len(pts)):
        a = pts[max(0, i - 1)]
        b = pts[min(len(pts) - 1, i + 1)]
        t = (b - a).normalized()
        side = (ref_side - t * ref_side.dot(t))
        if side.length < 1e-5:
            side = V(0, 0, 1) - t * t.z
        side.normalize()
        up = t.cross(side).normalized()
        out.append((side, up))
    return out


def tube(name, pts, radii, mat, n=40, NA=16, ref_side=V(0, 0, 1), bulge=None):
    """Труба по ломаной с радиусами в узлах (гладко)."""
    cs = catmull(pts, n)
    rs = [interp([(i / (len(radii) - 1), r) for i, r in enumerate(radii)], k / (n - 1)) for k in range(n)]
    fr = frames_along(cs, ref_side)

    def sec(i, th):
        r = rs[i] * (1 + (bulge(i / (n - 1), th) if bulge else 0))
        return r * math.sin(th), r * math.cos(th)
    return sweep(name, cs, fr, sec, NA, mat)


def cone(name, base, tip, r, mat, NA=10, bend=None, rtip=0.0, n=8):
    """Конус (рог, коготь, шип, зуб) с изгибом: bend — смещение середины."""
    mid = (base + tip) / 2 + (bend if bend is not None else V(0, 0, 0))
    pts = [base, mid, tip]
    side = (tip - base).cross(V(0, 0, 1))
    if side.length < 1e-6:
        side = V(0, 1, 0)
    return tube(name, pts, [r, r * 0.55 + rtip * 0.45, rtip + 1e-4], mat, n=n, NA=NA, ref_side=side.normalized())


# ---------------------------------------------------------------- материалы
def node_mat(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    return m, m.node_tree, m.node_tree.nodes["Principled BSDF"]


def mat_scales(name, scale, col_attr=True):
    """Чешуя плитками: цвет из атрибута Col, вороной — пластины с тёмными швами и рельефом."""
    m, nt, b = node_mat(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.feature = "DISTANCE_TO_EDGE"
    vor.inputs["Scale"].default_value = scale
    vor.inputs["Randomness"].default_value = 0.85
    nt.links.new(tc.outputs["Object"], vor.inputs["Vector"])
    edge = nt.nodes.new("ShaderNodeMapRange")
    edge.inputs["From Min"].default_value = 0.0
    edge.inputs["From Max"].default_value = 0.12
    nt.links.new(vor.outputs["Distance"], edge.inputs["Value"])
    vor2 = nt.nodes.new("ShaderNodeTexVoronoi")
    vor2.inputs["Scale"].default_value = scale
    vor2.inputs["Randomness"].default_value = 0.85
    nt.links.new(tc.outputs["Object"], vor2.inputs["Vector"])
    var = nt.nodes.new("ShaderNodeMapRange")
    var.inputs["To Min"].default_value = 0.82
    var.inputs["To Max"].default_value = 1.12
    nt.links.new(vor2.outputs["Color"], var.inputs["Value"])
    if col_attr:
        at = nt.nodes.new("ShaderNodeAttribute")
        at.attribute_name = "Col"
        base = at.outputs["Color"]
    else:
        rgb = nt.nodes.new("ShaderNodeRGB")
        rgb.outputs[0].default_value = srgb("#3c3c41")
        base = rgb.outputs[0]
    m1 = nt.nodes.new("ShaderNodeMix")
    m1.data_type = "RGBA"
    m1.blend_type = "MULTIPLY"
    m1.inputs["Factor"].default_value = 1.0
    nt.links.new(base, m1.inputs[6])
    cc = nt.nodes.new("ShaderNodeCombineColor")
    nt.links.new(var.outputs["Result"], cc.inputs[0])
    nt.links.new(var.outputs["Result"], cc.inputs[1])
    nt.links.new(var.outputs["Result"], cc.inputs[2])
    nt.links.new(cc.outputs[0], m1.inputs[7])
    m2 = nt.nodes.new("ShaderNodeMix")          # тёмные швы между пластинами
    m2.data_type = "RGBA"
    m2.blend_type = "MULTIPLY"
    nt.links.new(m1.outputs[2], m2.inputs[6])
    m2.inputs[7].default_value = (0.35, 0.35, 0.37, 1)
    inv = nt.nodes.new("ShaderNodeMath")
    inv.operation = "SUBTRACT"
    inv.inputs[0].default_value = 1.0
    nt.links.new(edge.outputs["Result"], inv.inputs[1])
    nt.links.new(inv.outputs[0], m2.inputs["Factor"])
    nt.links.new(m2.outputs[2], b.inputs["Base Color"])
    dome = nt.nodes.new("ShaderNodeMapRange")          # купол пластины: выше к центру
    dome.inputs["From Min"].default_value = 0.0
    dome.inputs["From Max"].default_value = 0.55
    dome.inputs["To Min"].default_value = 1.0
    dome.inputs["To Max"].default_value = 0.0
    nt.links.new(vor2.outputs["Distance"], dome.inputs["Value"])
    hsum = nt.nodes.new("ShaderNodeMath")
    hsum.operation = "MULTIPLY_ADD"
    hsum.inputs[1].default_value = 0.55
    nt.links.new(dome.outputs["Result"], hsum.inputs[0])
    nt.links.new(edge.outputs["Result"], hsum.inputs[2])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.6
    bump.inputs["Distance"].default_value = 0.012
    nt.links.new(hsum.outputs[0], bump.inputs["Height"])
    b.inputs["Roughness"].default_value = 0.5
    b.inputs["Specular IOR Level"].default_value = 0.45
    b.inputs["Coat Weight"].default_value = 0.12
    nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
    return m


def make_scale_images(n=1024, cols=8, rows=8, seed=3):
    """Тайл чешуи: овальные пластины внахлёст (свободный край к хвосту), светлая кромка, тёмные щели.
    u (строки) — вдоль тела к хвосту, v (столбцы) — вокруг. Возвращает (цвет, высота) как картинки Blender."""
    rng = np.random.default_rng(seed)
    ys, xs = (np.mgrid[0:n, 0:n] + 0.5) / n
    top = np.full((n, n), -9.0)
    rim = np.zeros((n, n))
    var = np.ones((n, n))
    cw, ch = 1.0 / cols, 1.0 / rows
    rnd = rng.uniform(0.82, 1.12, (rows, cols))
    for r in range(rows):
        for c in range(cols):
            cx = (c + 0.5 + 0.5 * (r % 2)) * cw
            cy = (r + 0.5) * ch
            dx = ((xs - cx + 0.5) % 1.0) - 0.5
            dy = ((ys - cy + 0.5) % 1.0) - 0.5
            lx = dx / (cw * 0.66)
            ly = dy / (ch * 1.05)
            lxs = lx / (1.0 - 0.18 * np.clip(ly, -1, 1))     # к свободному краю чуть шире
            d = np.sqrt(lxs ** 2 + ly ** 2)
            h = (0.30 + 0.70 * np.clip((ly + 1) / 2, 0, 1)) * np.clip(1 - d ** 6, 0, 1)
            h = np.where(d < 1, h, -9.0)
            m = h > top
            top = np.where(m, h, top)
            rim = np.where(m, np.clip((d - 0.80) / 0.2, 0, 1) * np.clip(ly * 1.6 + 0.2, 0, 1), rim)
            var = np.where(m, rnd[r, c], var)
    top = np.clip(top, 0, 1)
    gap = np.clip(1 - top / 0.18, 0, 1)                    # щели между пластинами
    base = 0.5 * var * (1 - 0.65 * gap)
    col = np.stack([base + 0.30 * rim, base + 0.27 * rim, base + 0.20 * rim], -1)
    col = np.clip(col, 0, 1)
    from PIL import Image as PImage
    imgs = []
    os.makedirs(os.path.join(OUT, "tex"), exist_ok=True)
    for nm, arr, cs in (("ScaleCol", col, "sRGB"), ("ScaleH", np.stack([top] * 3, -1), "Non-Color")):
        path = os.path.join(OUT, "tex", f"{nm}.png")
        # строка картинки 0 сверху, а v = 0 в Blender снизу — переворачиваю, чтобы v росло как ys
        PImage.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)[::-1]).save(path)
        im = bpy.data.images.load(path)
        im.colorspace_settings.name = cs
        im.pack()
        imgs.append(im)
    return imgs


def mat_scales_tex(name, imgs, bump=0.7):
    """Чешуя по UV «UV» с тайла; Col — тон; Mask — светлые щитки брюха (там без тайла)."""
    m, nt, b = node_mat(name)
    uv = nt.nodes.new("ShaderNodeUVMap")
    uv.uv_map = "UV"
    tc = nt.nodes.new("ShaderNodeTexImage")
    tc.image = imgs[0]
    th = nt.nodes.new("ShaderNodeTexImage")
    th.image = imgs[1]
    for t_ in (tc, th):
        t_.interpolation = "Cubic"
        nt.links.new(uv.outputs["UV"], t_.inputs["Vector"])
    at = nt.nodes.new("ShaderNodeAttribute")
    at.attribute_name = "Col"
    mk = nt.nodes.new("ShaderNodeAttribute")
    mk.attribute_name = "Mask"
    mul = nt.nodes.new("ShaderNodeMix")
    mul.data_type = "RGBA"
    mul.blend_type = "MULTIPLY"
    mul.inputs["Factor"].default_value = 1.0
    nt.links.new(at.outputs["Color"], mul.inputs[6])
    nt.links.new(tc.outputs["Color"], mul.inputs[7])
    two = nt.nodes.new("ShaderNodeMix")          # тайл даёт 0.5 в среднем — вернуть яркость
    two.data_type = "RGBA"
    two.blend_type = "MULTIPLY"
    two.inputs["Factor"].default_value = 1.0
    nt.links.new(mul.outputs[2], two.inputs[6])
    two.inputs[7].default_value = (2.0, 2.0, 2.0, 1)
    sel = nt.nodes.new("ShaderNodeMix")
    sel.data_type = "RGBA"
    nt.links.new(mk.outputs["Fac"], sel.inputs["Factor"])
    nt.links.new(two.outputs[2], sel.inputs[6])
    nt.links.new(at.outputs["Color"], sel.inputs[7])
    nt.links.new(sel.outputs[2], b.inputs["Base Color"])
    inv = nt.nodes.new("ShaderNodeMath")
    inv.operation = "SUBTRACT"
    inv.inputs[0].default_value = 1.0
    nt.links.new(mk.outputs["Fac"], inv.inputs[1])
    hm = nt.nodes.new("ShaderNodeMath")
    hm.operation = "MULTIPLY"
    nt.links.new(th.outputs["Color"], hm.inputs[0])
    nt.links.new(inv.outputs[0], hm.inputs[1])
    bp = nt.nodes.new("ShaderNodeBump")
    bp.inputs["Strength"].default_value = bump
    bp.inputs["Distance"].default_value = 0.02
    nt.links.new(hm.outputs[0], bp.inputs["Height"])
    nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])
    b.inputs["Roughness"].default_value = 0.5
    b.inputs["Specular IOR Level"].default_value = 0.4
    b.inputs["Coat Weight"].default_value = 0.1
    return m


def mat_plain(name, col, rough=0.5, spec=0.4, coat=0.0):
    m, nt, b = node_mat(name)
    b.inputs["Base Color"].default_value = srgb(col)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Specular IOR Level"].default_value = spec
    b.inputs["Coat Weight"].default_value = coat
    return m


def mat_horn(name, col):
    """Рог: кольцевые наросты (полосы по объекту) и светлее к кончику — по атрибуту Tip."""
    m, nt, b = node_mat(name)
    at = nt.nodes.new("ShaderNodeAttribute")
    at.attribute_name = "Col"
    nt.links.new(at.outputs["Color"], b.inputs["Base Color"])
    tc = nt.nodes.new("ShaderNodeTexCoord")
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.inputs["Scale"].default_value = 60.0
    wave.inputs["Distortion"].default_value = 3.0
    nt.links.new(tc.outputs["Object"], wave.inputs["Vector"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.35
    bump.inputs["Distance"].default_value = 0.004
    nt.links.new(wave.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
    b.inputs["Roughness"].default_value = 0.72
    b.inputs["Specular IOR Level"].default_value = 0.18
    b.inputs["Coat Weight"].default_value = 0.0
    return m


def mat_membrane(name):
    """Перепонка: полупрозрачная, жилки по UV (u — вдоль пальца, v — поперёк)."""
    m, nt, b = node_mat(name)
    at = nt.nodes.new("ShaderNodeAttribute")
    at.attribute_name = "Col"
    nt.links.new(at.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.55
    b.inputs["Subsurface Weight"].default_value = 0.0
    b.inputs["Transmission Weight"].default_value = 0.0
    b.inputs["Coat Weight"].default_value = 0.08
    tl = nt.nodes.new("ShaderNodeBsdfTranslucent")
    nt.links.new(at.outputs["Color"], tl.inputs["Color"])
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.inputs["Fac"].default_value = 0.22
    out = nt.nodes["Material Output"]
    nt.links.new(b.outputs[0], mix.inputs[1])
    nt.links.new(tl.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 90.0
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.12
    nt.links.new(nz.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
    return m


def mat_eye(name):
    m, nt, b = node_mat(name)
    at = nt.nodes.new("ShaderNodeAttribute")
    at.attribute_name = "Col"
    nt.links.new(at.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.08
    b.inputs["Coat Weight"].default_value = 1.0
    b.inputs["Coat Roughness"].default_value = 0.02
    b.inputs["Emission Color"].default_value = srgb("#ffb020")
    b.inputs["Emission Strength"].default_value = 0.15
    return m


def set_col(o, fn):
    """Атрибут Col по вершинам: fn(co) -> (r, g, b)."""
    me = o.data
    ca = me.color_attributes.get("Col") or me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    for v in me.vertices:
        c = fn(v.co)
        ca.data[v.index].color = (*c, 1.0)


# ---------------------------------------------------------------- скелет (покой: стоит, крылья раскрыты)
K = P["body"]
# хребет: (x, z) центры сечений; по листу: грудь выше бёдер, шея почти вертикально, хвост лежит на земле
TAIL_L = P["tail"]
NECK_L = P["neck"]


TOR = P["torso"]
DROP = (P["leg"] - 1.0) * 0.95          # короче лапы — ниже туловище


def _neck(dx, dz):
    return (0.75 * TOR + dx * NECK_L, 1.62 + DROP + dz * NECK_L)


SPINE_PTS = [
    ("tail0", (-0.95 * TOR - 2.30 * TAIL_L, 0.09)),
    ("tail1", (-0.95 * TOR - 1.78 * TAIL_L, max(0.10, 0.12 + DROP * 0.2))),
    ("tail2", (-0.95 * TOR - 1.20 * TAIL_L, max(0.14, 0.22 + DROP * 0.5))),
    ("tail3", (-0.95 * TOR - 0.58 * TAIL_L, max(0.2, 0.44 + DROP * 0.8))),
    ("tail4", (-0.95 * TOR, 0.78 + DROP)),
    ("hip", (-0.50 * TOR, 1.10 + DROP)),
    ("waist", (0.0, 1.22 + DROP)),
    ("chest", (0.45 * TOR, 1.38 + DROP)),
    ("withers", (0.75 * TOR, 1.62 + DROP)),
    ("neck1", _neck(0.20, 0.40)),
    ("neck2", _neck(0.17, 0.80)),
    ("neck3", _neck(0.26, 1.13)),
    ("skull", _neck(0.44, 1.31)),
]
SPINE_NAMES = [n for n, _ in SPINE_PTS]
# полуширина, полувысота, сдвиг центра вниз (грудь и живот глубже)
SEC = [(0.025, 0.025, 0.0), (0.085, 0.09, 0.0), (0.16, 0.17, 0.0), (0.25, 0.27, 0.0), (0.34, 0.36, 0.01),
       (0.44, 0.48, 0.03), (0.47, 0.57, 0.08), (0.48, 0.61, 0.12), (0.41, 0.49, 0.06), (0.31, 0.33, 0.01),
       (0.25, 0.26, 0.0), (0.205, 0.215, 0.0), (0.165, 0.175, 0.0)]
SEC = [(w * P["girth"], h * P["girth"], dz) for w, h, dz in SEC]

HL = 0.84 * P["head"]          # длина головы
HEAD_PITCH = math.radians(-6)  # голова держится высоко и почти ровно
LEGS = {   # суставы в покое: бедро/плечо, колено/локоть, пятка/запястье, подушечка; радиусы; пальцы
    "hind": dict(pts=[(-0.46, 0.22, 1.06), (-0.12, 0.46, 0.68), (-0.55, 0.43, 0.33), (-0.30, 0.43, 0.05)],
                 radii=[0.32, 0.22, 0.14, 0.1, 0.085], toes=[(0.32, 0.11), (0.33, -0.02), (0.29, -0.15), (-0.17, 0.0)]),
    "fore": dict(pts=[(0.44, 0.19, 1.40), (0.38, 0.43, 0.80), (0.54, 0.41, 0.28), (0.66, 0.41, 0.05)],
                 radii=[0.28, 0.22, 0.14, 0.1, 0.08], toes=[(0.24, 0.10), (0.26, -0.01), (0.23, -0.12), (-0.11, 0.13)]),
}
for leg in LEGS.values():
    leg["pts"] = [(x * TOR, y * P["girth"] ** 0.5, z * P["leg"] if i else z + DROP) for i, (x, y, z) in enumerate(leg["pts"])]
    leg["radii"] = [r * P["legr"] for r in leg["radii"]]

WS = P["wing"]
SH = V(0.42 * TOR, 0.27 * P["girth"], 1.86 + DROP + (P["girth"] - 1) * 0.5)       # плечо крыла на спине
# крыло раскрыто (покой, по виду сверху), смещения от плеча
WING = dict(elbow=V(-0.42, 0.78, 0.20), wrist=V(0.12, 1.68, 0.30),
            tips=[V(0.42, 3.05, 0.16), V(-0.55, 2.98, 0.06), V(-1.32, 2.38, -0.04), V(-1.70, 1.42, -0.14)])
FLANK = (V(0.30 * TOR, 0.30 * P["girth"], 1.55 + DROP), V(-0.82 * TOR, 0.33 * P["girth"], 1.02 + DROP))


def wing_scaled(side):
    """Крыло нужной стороны в покое (раскрыто)."""
    s = V(SH.x, side * SH.y, SH.z)
    f = lambda d: s + V(d.x, side * d.y, d.z) * WS
    return dict(shoulder=s, elbow=f(WING["elbow"]), wrist=f(WING["wrist"]), tips=[f(t) for t in WING["tips"]],
                flank_front=V(FLANK[0].x, side * FLANK[0].y, FLANK[0].z),
                flank_back=V(FLANK[1].x, side * FLANK[1].y, FLANK[1].z))


# ---------------------------------------------------------------- тело
def spine_curve(n=320):
    pts = [V(x, 0, z) for _, (x, z) in SPINE_PTS]
    cs = catmull(pts, n)
    secs = [tuple(interp([(i / (len(SEC) - 1), s) for i, s in enumerate(SEC)], k / (n - 1))) for k in range(n)]
    return cs, secs


def build_body_parts(mat):
    cs, secs = spine_curve()
    n = len(cs)
    fr = frames_along(cs)
    s_sh = 7.2 / 12    # доля «плечи»
    s_hip = 5 / 12

    def sec(i, th):
        w, h, dz = secs[i]
        s = i / (n - 1)
        c, sn = math.cos(th), math.sin(th)
        ex = 2.0 / 2.3
        y = w * math.copysign(abs(sn) ** ex, sn)
        z = h * math.copysign(abs(c) ** ex, c) - dz
        # мышцы плеч и бёдер — по бокам
        bul = 0.10 * math.exp(-((s - s_sh) / 0.035) ** 2) + 0.12 * math.exp(-((s - s_hip) / 0.04) ** 2)
        y *= 1 + bul * abs(sn)
        # спинной гребень-валик и плоское брюхо
        if c > 0:
            z += 0.025 * K * math.exp(-(th if th < math.pi else 2 * math.pi - th) ** 2 / 0.04) * min(1, s * 3)
        else:
            z = max(z, -h * 0.92 - dz)
        return y, z
    body = sweep("BodySrc", cs, fr, sec, 56, mat)
    legs = []
    for side in (1, -1):
        for kind, L in LEGS.items():
            pts = [V(x, side * y, z) for x, y, z in L["pts"]]
            ball = pts[-1]
            fwd = V(1, 0, 0)
            # колено/локоть: мышцы бедра и плеча; ниже — сухая лапа
            def bul(s, th, kind=kind):
                if kind == "hind":     # бедро: мощная мышца спереди-сбоку, икра сзади
                    return (0.22 * math.exp(-((s - 0.16) / 0.13) ** 2) * max(0, math.cos(th - 0.6))
                            + 0.10 * math.exp(-((s - 0.42) / 0.08) ** 2) * max(0, math.cos(th + 2.4)))
                return (0.18 * math.exp(-((s - 0.12) / 0.12) ** 2) * max(0, math.cos(th + 0.4))
                        + 0.08 * math.exp(-((s - 0.38) / 0.08) ** 2) * max(0, math.cos(th - 2.6)))
            lp = pts + [ball + V(0.06, 0, -0.012)]
            legs.append(tube(f"Leg{kind}{side}", lp, L["radii"], mat, n=60, NA=20, ref_side=V(0, 1, 0), bulge=bul))
            for k, (dx, dy) in enumerate(L["toes"]):
                a = ball + V(0, 0, 0.01)
                d = V(dx, side * dy, 0)
                tip = ball + d * K + V(0, 0, -0.02)
                mid = a + (tip - a) * 0.5 + V(0, 0, 0.035)
                r0 = L["radii"][-1] * 0.62
                legs.append(tube(f"Toe{kind}{side}{k}", [a, mid, tip], [r0, r0 * 0.8, r0 * 0.6], mat, n=14, NA=12,
                                 ref_side=V(0, 0, 1)))
    return body, legs, cs, secs


def leg_list():
    out = []
    for side, sf in ((1, "L"), (-1, "R")):
        for kind, L in LEGS.items():
            js = [V(x, side * y, z) for x, y, z in L["pts"]]
            js.append(js[-1] + V(0.26, 0, -0.03) * K)
            out.append((side, sf, kind, js, L["radii"]))
    return out


def leg_info(p, legs, d_body):
    """Насколько точка — лапа: (вес лапы, лапа, расстояния до 4 отрезков (поверхн., ось), параметр t)."""
    best = None
    for side, sf, kind, js, rad in legs:
        ds = []
        for j in range(4):
            a, b = js[j], js[j + 1]
            ab = b - a
            t = max(0.0, min(1.0, (p - a).dot(ab) / max(ab.length_squared, 1e-9)))
            d = (p - (a + ab * t)).length
            r = rad[min(j, 4)] + (rad[min(j + 1, 4)] - rad[min(j, 4)]) * t
            ds.append((d - r, d, t))
        dl = min(x_[0] for x_ in ds)
        if best is None or dl < best[0]:
            best = (dl, (side, sf, kind, js, rad), ds)
    dl, leg, ds = best
    wl = 1 / (1 + math.exp((dl - d_body) / 0.035))
    return wl, leg, ds


def paint_body(body, cs, secs):
    """UV тайла чешуи (по телу — вдоль хребта и вокруг; по лапам — вдоль лапы), тон Col, светлые щитки брюха
    (Mask) с рельефом: на груди ёлочкой, от подбородка до хвоста."""
    n = len(cs)
    kd = KDTree(n)
    for i, c in enumerate(cs):
        kd.insert(c, i)
    kd.balance()
    fr = frames_along(cs)
    AROUND = 26                                    # чешуй вокруг тела
    rows = [0.0]                                   # строк чешуи от кончика хвоста (размер по обхвату)
    for i in range(1, n):
        w, h, _ = secs[i]
        circ = math.pi * (w + h)
        rows.append(rows[-1] + (cs[i] - cs[i - 1]).length * AROUND / max(circ, 0.05))
    legs = leg_list()
    me = body.data
    me.vertices.foreach_get
    ca = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    mk = me.color_attributes.new("Mask", "FLOAT_COLOR", "POINT")
    uvv = [None] * len(me.vertices)
    disp = []
    for v in me.vertices:
        p = v.co
        _, i, dc = kd.find(p)
        side, up = fr[i]
        w, h, dz = secs[i]
        d = p - cs[i]
        s = i / (n - 1)
        upk = d.dot(up) / max(h, 1e-3)
        lat = d.dot(side) / max(w, 1e-3)
        th = math.atan2(d.dot(side), d.dot(up))           # 0 — спина, ±pi — брюхо
        wl, leg, ds = leg_info(p, legs, dc - 0.5 * (w + h))
        if wl > 0.5:                                      # лапа: вдоль лапы и вокруг её оси
            sd, sf, kind, js, rad = leg
            j = min(range(4), key=lambda k: ds[k][1])
            t = ds[j][2]
            acc = sum((js[k + 1] - js[k]).length for k in range(j)) + t * (js[j + 1] - js[j]).length
            ax = (js[j + 1] - js[j]).normalized()
            ref = V(1, 0, 0) if abs(ax.x) < 0.8 else V(0, 0, 1)
            e1 = (ref - ax * ref.dot(ax)).normalized()
            e2 = ax.cross(e1)
            q = p - js[j]
            ang = math.atan2(q.dot(e2) * sd, q.dot(e1))
            r_ = max(rad[j], 0.05)
            uvv[v.index] = (acc * 18 / (2 * math.pi * r_) / 8, (ang / (2 * math.pi) + 0.5) * 18 / 8)
        else:
            uvv[v.index] = (-rows[i] / 8, (th / (2 * math.pi) + 0.5) * AROUND / 8)   # свободный край чешуи — к хвосту
        # тон: спина темнее, бока светлее, лёгкая пятнистость
        back = np.array([0.085, 0.084, 0.092])
        flank = np.array([0.125, 0.122, 0.128])
        c = back * smooth(-0.1, 0.6, upk) + flank * (1 - smooth(-0.1, 0.6, upk))
        c = c * (0.9 + 0.2 * noise.noise(p * 2.5)) * P["tone"]
        if P["lichen"] > 0:              # лишайник: жёлто-зелёные пятна по спине и бокам
            lk = noise.noise(p * 1.7 + V(3, 1, 7)) + 0.35 * noise.noise(p * 7)
            lm = smooth(0.18, 0.42, lk) * smooth(-0.6, 0.2, upk) * P["lichen"]
            c = c * (1 - 0.75 * lm) + np.array([0.13, 0.12, 0.045]) * 0.75 * lm
        # щитки брюха: светлые, поперечные, на груди ёлочкой
        bel = smooth(-0.30, -0.62, upk) * smooth(1.0, 0.55, abs(lat)) * smooth(0.03, 0.12, s) * (1 - wl)
        chev = 0.55 * abs(lat) * smooth(0.45, 0.62, s)
        ph = (rows[i] * 0.42 + chev) % 1.0
        seam = math.exp(-(ph / 0.07) ** 2) + math.exp(-((1 - ph) / 0.07) ** 2)
        plate = np.array([0.205, 0.19, 0.165]) * (0.88 + 0.2 * noise.noise(p * 9)) * P["tone"]
        seam = math.exp(-(ph / 0.09) ** 2) + math.exp(-((1 - ph) / 0.09) ** 2)
        cb = plate * (1 - 0.78 * seam) * (0.75 + 0.35 * smooth(0.0, 0.7, ph))
        ca.data[v.index].color = (*(c * (1 - bel) + cb * bel), 1)
        mk.data[v.index].color = (bel, bel, bel, 1)
        disp.append(bel * (0.014 * math.sin(math.pi * ph) ** 0.6 - 0.010 * seam) * K)
    # рельеф щитков — по нормали
    for v, dd in zip(me.vertices, disp):
        if dd:
            v.co += v.normal * dd
    uvl = me.uv_layers.new(name="UV")
    for poly in me.polygons:
        vs = [uvv[me.loops[li].vertex_index] for li in poly.loop_indices]
        vmin = min(x[1] for x in vs)
        vmax = max(x[1] for x in vs)
        wrapv = vmax - vmin > 1.0
        for li, x in zip(poly.loop_indices, vs):
            u_, v_ = x
            if wrapv and v_ < (vmin + vmax) / 2:
                v_ += AROUND / 8 if vmax > 2 else 18 / 8
            uvl.data[li].uv = (v_, u_)


def remesh_union(parts, voxel):
    bpy.ops.object.select_all(action="DESELECT")
    for o in parts:
        o.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    bpy.ops.object.join()
    u = bpy.context.object
    u.name = "Body"
    u.data.name = "Body"
    md = u.modifiers.new("Remesh", "REMESH")
    md.mode = "VOXEL"
    md.voxel_size = voxel
    md.adaptivity = 0.0
    bpy.ops.object.modifier_apply(modifier=md.name)
    sm = u.modifiers.new("Smooth", "SMOOTH")
    sm.factor = 0.6
    sm.iterations = 14
    bpy.ops.object.modifier_apply(modifier=sm.name)
    for f in u.data.polygons:
        f.use_smooth = True
    return u


# ---------------------------------------------------------------- голова
def head_frame():
    """Затылок и оси головы: x — к носу, z — вверх по черепу."""
    sk = V(*SPINE_PTS[-1][1][:1], 0) if False else V(SPINE_PTS[-1][1][0], 0, SPINE_PTS[-1][1][1])
    fwd = V(math.cos(HEAD_PITCH), 0, math.sin(HEAD_PITCH))
    up = V(-math.sin(HEAD_PITCH), 0, math.cos(HEAD_PITCH))
    return sk, fwd, up


def H(t, y, z):
    """Точка в рамке головы: t — доля длины от затылка, y, z — в долях HL."""
    o, f, u = head_frame()
    if t > 0.32:                       # морда: у детёныша короче
        t = 0.32 + (t - 0.32) * P["snout"]
    return o + f * (t * HL) + V(0, 1, 0) * (y * HL) + u * (z * HL)


# сечения черепа: t, полуширина, верх, низ (линия рта) — в долях HL
SKULL = [(-0.07, 0.08, 0.06, -0.05), (-0.03, 0.16, 0.12, -0.10), (0.00, 0.19, 0.16, -0.12), (0.10, 0.23, 0.28, -0.11), (0.26, 0.24, 0.30, -0.07), (0.40, 0.2, 0.25, -0.04),
         (0.58, 0.18, 0.235, -0.025), (0.78, 0.16, 0.195, -0.012), (0.92, 0.15, 0.17, -0.005), (1.00, 0.11, 0.10, 0.0)]
JAW = [(0.06, 0.20, -0.10, -0.27), (0.20, 0.19, -0.07, -0.23), (0.45, 0.15, -0.04, -0.15),
       (0.75, 0.11, -0.015, -0.085), (0.96, 0.085, -0.005, -0.06), (1.0, 0.07, -0.003, -0.04)]
JAW_PIVOT = (0.12, -0.09)    # t, z


def loft_head(name, table, NA, shape, mat, nt=60, th0=0.0, rows=16, cols=22):
    ts = [k / (nt - 1) for k in range(nt)]
    t0, t1 = table[0][0], table[-1][0]
    verts, faces = [], []
    for k, tt in enumerate(ts):
        t = t0 + (t1 - t0) * tt
        w, top, bot = interp([(r[0], (r[1], r[2], r[3])) for r in table], t)
        for j in range(NA):
            th = th0 + 2 * math.pi * j / NA
            y, z = shape(t, th, w, top, bot)
            verts.append(H(t, y, z))
    for k in range(nt - 1):
        for j in range(NA):
            a, b = k * NA + j, k * NA + (j + 1) % NA
            faces.append((a, b, b + NA, a + NA))
    # торцы
    c0 = sum((verts[j] for j in range(NA)), V(0, 0, 0)) / NA
    verts.append(c0)
    i0 = len(verts) - 1
    faces += [(i0, (j + 1) % NA, j) for j in range(NA)]
    last = (nt - 1) * NA
    c1 = sum((verts[last + j] for j in range(NA)), V(0, 0, 0)) / NA
    verts.append(c1)
    i1 = len(verts) - 1
    faces += [(i1, last + j, last + (j + 1) % NA) for j in range(NA)]
    o = mesh_obj(name, verts, faces, mat)
    me = o.data
    uvl = me.uv_layers.new(name="UV")
    ncore = nt * NA
    for poly in me.polygons:
        idx = [me.loops[li].vertex_index for li in poly.loop_indices]
        js = [i % NA if i < ncore else None for i in idx]
        wrap = any(j == NA - 1 for j in js if j is not None) and any(j == 0 for j in js if j is not None)
        for li, i, j in zip(poly.loop_indices, idx, js):
            if j is None:
                uvl.data[li].uv = (0.0, 0.0 if i == ncore else -rows / 8)
                continue
            jj = NA if (wrap and j == 0) else j
            k = i // NA
            uvl.data[li].uv = (jj / NA * cols / 8, -(k / (nt - 1)) * rows / 8)
    # тон головы и маска (на голове без щитков)
    ca = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    mk = me.color_attributes.new("Mask", "FLOAT_COLOR", "POINT")
    for v in me.vertices:
        c = 0.095 * (0.9 + 0.2 * noise.noise(v.co * 6)) * P["tone"]
        col = np.array([c, c * 0.99, c * 1.08])
        if P["lichen"] > 0:
            lm = smooth(0.25, 0.5, noise.noise(v.co * 4 + V(1, 5, 2))) * P["lichen"]
            col = col * (1 - 0.7 * lm) + np.array([0.13, 0.12, 0.045]) * 0.7 * lm
        ca.data[v.index].color = (*col, 1)
        mk.data[v.index].color = (0, 0, 0, 1)
    return o


def skull_shape(t, th, w, top, bot):
    c, s = math.cos(th), math.sin(th)
    mid, hh = (top + bot) / 2, (top - bot) / 2
    ex = 2.0 / 2.6
    y = w * math.copysign(abs(s) ** ex, s)
    z = mid + hh * math.copysign(abs(c) ** ex, c)
    if c < -0.2:                         # нёбо плоское
        z = bot
    a = abs(s)
    # надбровная дуга над глазом и скула
    z += 0.085 * math.exp(-((t - 0.29) / 0.075) ** 2) * math.exp(-((a - 0.66) / 0.16) ** 2) * (c > 0)
    # гребни от бровей к основанию рогов
    z += 0.04 * smooth(0.05, 0.25, t) * (1 - smooth(0.28, 0.4, t)) * math.exp(-((a - 0.5) / 0.12) ** 2) * (c > 0)
    y += math.copysign(0.035 * math.exp(-((t - 0.22) / 0.08) ** 2) * math.exp(-((c + 0.1) / 0.35) ** 2), s)
    # глазница — ямка под бровью
    y -= math.copysign(0.045 * math.exp(-((t - 0.34) / 0.055) ** 2) * math.exp(-((c - 0.28) / 0.22) ** 2), s)
    # ноздри — бугорки на кончике морды
    z += 0.022 * math.exp(-((t - 0.93) / 0.035) ** 2) * math.exp(-((a - 0.45) / 0.2) ** 2) * (c > 0)
    # продольный гребень по переносице
    z += 0.012 * math.exp(-((t - 0.6) / 0.25) ** 2) * math.exp(-(a / 0.15) ** 2) * (c > 0)
    nz = noise.noise(V(t * 9, y * 9, z * 9)) * 0.004
    return y + nz, z + nz


def jaw_shape(t, th, w, top, bot):
    c, s = math.cos(th), math.sin(th)
    mid, hh = (top + bot) / 2, (top - bot) / 2
    ex = 2.0 / 2.4
    y = w * math.copysign(abs(s) ** ex, s)
    z = mid + hh * math.copysign(abs(c) ** ex, c)
    if c > 0.2:
        z = top
    return y, z


def build_head(mats):
    parts = {}
    skull = loft_head("Skull", SKULL, 64, skull_shape, mats["scale_h"], th0=math.pi, rows=18, cols=24)
    jaw = loft_head("Jaw", JAW, 48, jaw_shape, mats["scale_h"], rows=14, cols=18)
    # нёбо и язык — тёмно-красные грани
    o, f, u = head_frame()
    for ob, sgn in ((skull, -1), (jaw, 1)):
        ob.data.materials.append(mats["mouth"])
        for poly in ob.data.polygons:
            n = poly.normal
            if sgn * n.dot(u) > 0.75:
                c = poly.center
                lt = (c - o).dot(f) / HL
                if 0.12 < lt < 0.985:
                    poly.material_index = 1
    parts["Skull"] = skull
    parts["Jaw"] = jaw
    # глаза
    for side in (1, -1):
        r = 0.056 * HL * P["eye"]
        c = H(0.335, side * (0.172 - 0.03 * (P["eye"] - 1)), 0.12)
        bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=c, segments=96, ring_count=48)
        e = bpy.context.object
        e.name = f"Eye{side}"
        e.data.materials.append(mats["eye"])
        out = V(0.25, side, 0.15).normalized()

        def ecol(co, out=out, r=r):
            d = co.normalized()
            dot = d.dot(out)
            up = d - out * dot
            iris = (0.88, 0.58, 0.10)
            if dot > 0.7:
                lat = abs(up.dot(V(1, 0, 0)))
                if lat < 0.2 * (1 - (up.dot(V(0, 0, 1)) / 0.62) ** 2) and abs(up.dot(V(0, 0, 1))) < 0.62:
                    return (0.01, 0.008, 0.006)            # вертикальный зрачок
                k = 0.75 + 0.35 * (1 - dot)
                return tuple(x * k for x in iris)
            return (0.30, 0.22, 0.06) if dot > 0.45 else (0.05, 0.04, 0.03)
        me = e.data
        ca = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
        for v in me.vertices:
            ca.data[v.index].color = (*ecol(v.co), 1)
        for p_ in me.polygons:
            p_.use_smooth = True
        parts[f"Eye{side}"] = e
    # зубы: верхние вниз, нижние вверх; клыки крупнее
    teeth_up, teeth_lo = [], []
    for side in (1, -1):
        for k in range(11):
            t = 0.36 + k * 0.058
            w_ = interp([(r[0], r[1]) for r in SKULL], t) * 0.86
            bot = interp([(r[0], r[3]) for r in SKULL], t)
            fang = 2.5 if k in (8, 9) else (1.3 if k in (4, 5) else 1.0)
            ln = 0.045 * fang * P["fangs"]
            base = H(t, side * w_, bot + 0.01)
            tip = H(t + 0.004, side * w_ * 0.97, bot - ln)
            teeth_up.append(cone(f"ToothU{side}{k}", base, tip, 0.016 * HL * (1.3 if fang > 1 else 1), mats["tooth"], NA=8, n=6))
        for k in range(9):
            t = 0.40 + k * 0.064
            w_ = interp([(r[0], r[1]) for r in JAW], t) * 0.84
            top = interp([(r[0], r[2]) for r in JAW], t)
            fang = 2.2 if k == 7 else 1.0
            ln = 0.04 * fang * P["fangs"]
            base = H(t, side * w_, top - 0.01)
            tip = H(t - 0.004, side * w_ * 0.97, top + ln)
            teeth_lo.append(cone(f"ToothL{side}{k}", base, tip, 0.015 * HL, mats["tooth"], NA=8, n=6))
    parts["teeth_up"] = teeth_up
    parts["teeth_lo"] = teeth_lo
    # рога: главная пара назад и вверх, вторая — ниже и короче; шипы-бахрома у скул
    horns = []
    hk = P["horn"]

    def horn(nm, root, pts_rel, r0):
        pts = [root] + [root + d * HL * hk for d in pts_rel]
        o_ = tube(nm, pts, [r0 * HL, r0 * 0.78 * HL, r0 * 0.5 * HL, r0 * 0.22 * HL, 0.002], mats["horn"], n=36, NA=14,
                  ref_side=V(0, 0, 1))
        me = o_.data
        ca = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
        tipp = pts[-1]
        tot = sum((pts[i + 1] - pts[i]).length for i in range(len(pts) - 1))
        for v in me.vertices:
            q = 1 - min(1, (v.co - tipp).length / tot)
            c = [0.035 + 0.07 * q, 0.034 + 0.066 * q, 0.033 + 0.055 * q]
            ca.data[v.index].color = (*c, 1)
        horns.append(o_)
    for side in (1, -1):
        horn(f"HornA{side}", H(0.20, side * 0.12, 0.17),
             [V(-0.30, side * 0.06, 0.18), V(-0.62, side * 0.12, 0.30), V(-0.92, side * 0.15, 0.38), V(-1.10, side * 0.16, 0.46)], 0.075)
        if P["horn2"]:
            horn(f"HornC{side}", H(0.10, side * 0.08, 0.22),
                 [V(-0.22, side * 0.03, 0.14), V(-0.44, side * 0.05, 0.22), V(-0.62, side * 0.06, 0.26), V(-0.74, side * 0.06, 0.26)], 0.05)
        for c_ in range(P["crown"]):     # у древнего — ещё пары рогов венцом
            horn(f"HornD{side}{c_}", H(0.06 - 0.04 * c_, side * (0.20 + 0.03 * c_), 0.14 - 0.12 * c_),
                 [V(-0.20, side * (0.10 + 0.04 * c_), 0.08 - 0.05 * c_), V(-0.40, side * (0.18 + 0.05 * c_), 0.10 - 0.09 * c_),
                  V(-0.56, side * (0.22 + 0.06 * c_), 0.06 - 0.12 * c_), V(-0.66, side * (0.24 + 0.06 * c_), -0.02 - 0.12 * c_)], 0.05)
        if P["horn2"]:
            horn(f"HornB{side}", H(0.14, side * 0.17, 0.05),
                 [V(-0.22, side * 0.09, 0.02), V(-0.42, side * 0.15, 0.0), V(-0.58, side * 0.18, -0.04), V(-0.68, side * 0.19, -0.09)], 0.055)
        # шипы по краю скулы — назад
        for k in range(5):        # бахрома шипов по скуле и краю челюсти — назад
            t = 0.02 + k * 0.065
            root = H(t + 0.02, side * (0.19 + 0.012 * k), -0.06 - 0.035 * k)
            tip = root + V(-0.30 + 0.03 * k, side * 0.10, -0.05 - 0.03 * k) * HL * P["frill"]
            horns.append(cone(f"Frill{side}{k}", root, tip, 0.04 * HL * (1 - 0.1 * k), mats["horn_plain"], NA=8, n=8,
                              bend=V(0, 0, 0.02 * HL)))
        for k in range(3):        # рожки над глазами
            root = H(0.27 + k * 0.05, side * (0.15 - 0.01 * k), 0.29 - 0.02 * k)
            tip = root + V(-0.10, side * 0.04, 0.07) * HL * max(0.5, P["frill"])
            horns.append(cone(f"Brow{side}{k}", root, tip, 0.028 * HL, mats["horn_plain"], NA=8, n=6))
    # грива шипов за затылком — вниз по шее
    for side in (1, -1):
        for k in range(4 + (2 if P["mane"] > 1.2 else 0)):
            root = H(-0.02 - 0.03 * k, side * (0.06 + 0.035 * k), 0.10 - 0.07 * k)
            tip = root + V(-0.26 - 0.03 * k, side * (0.05 + 0.03 * k), -0.06 - 0.05 * k) * HL * P["mane"]
            horns.append(cone(f"Mane{side}{k}", root, tip, 0.035 * HL, mats["horn_plain"], NA=8, n=8, bend=V(0, 0, 0.02 * HL)))
    parts["horns"] = horns
    # бахрома под нижней челюстью — вниз и назад
    beard = []
    nb = 0 if P["beard"] <= 0 else int(5 + 3 * max(0.0, P["beard"] - 1))
    for side in (1, -1):
        for k in range(nb):
            t = 0.16 + k * (0.55 / max(nb - 1, 1))
            w_ = interp([(r[0], r[1]) for r in JAW], t) * 0.8
            bot = interp([(r[0], r[3]) for r in JAW], t)
            root = H(t, side * w_, bot + 0.02)
            tip = root + V(-0.16, side * 0.04, -0.13 + 0.015 * k) * HL * P["beard"] * (1 - 0.6 * k / max(nb, 1))
            beard.append(cone(f"Beard{side}{k}", root, tip, 0.03 * HL, mats["horn_plain"], NA=8, n=6, bend=V(0, 0, 0.015 * HL)))
    parts["beard"] = beard
    return parts


# ---------------------------------------------------------------- шипы по хребту
def dorsal_spines(cs, secs, mat):
    out = []
    n = len(cs)
    fr = frames_along(cs)
    count = 52
    for k in range(count):
        s = 0.015 + 0.955 * k / (count - 1)
        i = int(s * (n - 1))
        side, up = fr[i]
        w, h, dz = secs[i]
        # высота: малые на шее, крупные над лопатками и крестцом, мельче к хвосту
        ht = interp([(0.0, 0.04), (0.25, 0.10), (0.42, 0.16), (0.55, 0.14), (0.66, 0.17), (0.78, 0.17), (0.9, 0.20), (1.0, 0.13)], s)
        ht *= P["spine"]
        base = cs[i] + up * (h - dz * 0.0 + 0.01)
        t = (cs[min(n - 1, i + 1)] - cs[max(0, i - 1)]).normalized()
        tip = base + up * ht - t * ht * 0.55
        ln = max(0.02, ht * 0.7)
        # плоский треугольный шип: вытянутый вдоль хребта конус
        o = cone(f"Spine{k:02d}", base - t * ln * 0.1, tip, max(0.012, ht * 0.32), mat, NA=10, n=8)
        bm = bmesh.new()
        bm.from_mesh(o.data)
        for v in bm.verts:                  # сплющить поперёк
            d = v.co - base
            v.co = base + d - side * d.dot(side) * 0.6
        bm.to_mesh(o.data)
        bm.free()
        o["s"] = s
        out.append(o)
    return out


# ---------------------------------------------------------------- крылья
def build_wing(side, mats):
    W = wing_scaled(side)
    parts = []
    s, e, w = W["shoulder"], W["elbow"], W["wrist"]
    bone_m = mats["wingbone"]
    parts.append(tube(f"WArm{side}", [s, e], [0.085 * K, 0.06 * K], bone_m, n=14, NA=14, ref_side=V(0, 0, 1)))
    parts.append(tube(f"WFore{side}", [e, w], [0.06 * K, 0.042 * K], bone_m, n=14, NA=14, ref_side=V(0, 0, 1)))
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.07 * K, location=e, segments=16, ring_count=8)
    j = bpy.context.object
    j.name = f"WElbow{side}"
    j.data.materials.append(bone_m)
    parts.append(j)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.05 * K, location=w, segments=16, ring_count=8)
    j = bpy.context.object
    j.name = f"WWrist{side}"
    j.data.materials.append(bone_m)
    parts.append(j)
    fingers = []
    for k, tp in enumerate(W["tips"]):
        mid = w + (tp - w) * 0.5 + V(0, 0, 0.04)
        fingers.append(tube(f"WFinger{side}{k}", [w, mid, tp], [0.035 * K, 0.022 * K, 0.006], bone_m, n=24, NA=10,
                            ref_side=V(0, 0, 1)))
    parts += fingers
    # коготь большого пальца на запястье
    parts.append(cone(f"WThumb{side}", w + V(0.02, 0, 0.02), w + V(0.16, side * 0.03, 0.05) * K, 0.025 * K, mats["claw"],
                      NA=8, n=8, bend=V(0, 0, 0.03 * K)))
    # перепонка: панели между пальцами + панель от 4-го пальца к боку
    verts, faces, uvs, wts = [], [], [], []
    NU, NV = (64, 40) if P["tears"] > 0 else (30, 18)

    def finger_pt(k, a):
        tp = W["tips"][k]
        mid = w + (tp - w) * 0.5 + V(0, 0, 0.04)
        if a < 0.5:
            return w.lerp(mid, a * 2)
        return mid.lerp(tp, (a - 0.5) * 2)

    def add_panel(A, B, wfun, scal=0.34, uv0=0.0):
        base = len(verts)
        for i in range(NU + 1):
            a = i / NU
            for j in range(NV + 1):
                b = j / NV
                p = A(a).lerp(B(a), b)
                # вырез по заднему краю: между кончиками перепонка провисает к запястью
                cut = scal * math.sin(math.pi * b) * a ** 3
                p = p.lerp(w if A(0) == w else A(0).lerp(B(0), b), cut)
                p += V(0, 0, -0.06 * math.sin(math.pi * b) * math.sin(math.pi * a) * K)   # провис
                verts.append(p)
                uvs.append((a, uv0 + b))
                wts.append(wfun(a, b))
        for i in range(NU):
            for j in range(NV):
                if P["tears"] > 0 and uv0 < 4:      # древний: дыры и рваный задний край
                    fa, fb = (i + 0.5) / NU, (j + 0.5) / NV
                    hole = (noise.noise(V(fa * 4.5 + uv0 * 3.1, fb * 4.5, side * 2.0)) > 0.47 - 0.06 * P["tears"]
                            and fa > 0.3 and uv0 < 3)
                    rag = fa > 1 - 0.2 * P["tears"] * (0.45 + 0.55 * abs(noise.noise(V(fb * 9 + uv0 * 7, 0.5, side))))
                    if hole or rag:
                        continue
                q = base + i * (NV + 1) + j
                faces.append((q, q + 1, q + NV + 2, q + NV + 1))
    for k in range(3):
        add_panel(lambda a, k=k: finger_pt(k, a), lambda a, k=k: finger_pt(k + 1, a),
                  lambda a, b, k=k: {f"wf{k}": (1 - b), f"wf{k + 1}": b}, uv0=k)
    ff, fb = W["flank_front"], W["flank_back"]
    add_panel(lambda a: finger_pt(3, a), lambda a: ff.lerp(fb, a),
              lambda a, b: {"wf3": (1 - b) * (1 - 0.0), "body": b}, scal=0.24, uv0=3)
    # перед крылом — кожная складка от плеча до запястья
    def front_a(a):
        return s.lerp(w, a)

    def front_b(a):
        return (s.lerp(e, a * 2) if a < 0.5 else e.lerp(w, (a - 0.5) * 2))
    add_panel(front_a, front_b, lambda a, b: {"warm": 1 - a, "wfore": a}, scal=0.0, uv0=4)
    me_o = mesh_obj(f"Membrane{side}", verts, faces, mats["membrane"])
    uvl = me_o.data.uv_layers.new(name="UV")
    for poly in me_o.data.polygons:
        for li in poly.loop_indices:
            vi = me_o.data.loops[li].vertex_index
            uvl.data[li].uv = uvs[vi]
    # цвет: жилки вдоль пальцев и поперечные, темнее у костей, светлее в середине панели
    ca = me_o.data.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    for vi, (a, b) in enumerate(uvs):
        bb = b % 1.0
        base = np.array([0.33, 0.28, 0.27])
        vein = math.exp(-((bb * 5) % 1 - 0.5) ** 2 / 0.004) * (1 - abs(bb - 0.5) * 0.6)
        vein = max(vein, math.exp(-(((a * 7 + 0.3 * math.sin(bb * 9)) % 1) - 0.5) ** 2 / 0.003) * 0.6)
        edge = math.exp(-(min(bb, 1 - bb) / 0.06) ** 2)
        c = base * (1 - 0.35 * vein) * (1 - 0.3 * edge) * (0.92 + 0.12 * noise.noise(V(a * 6, bb * 6, side)))
        ca.data[vi].color = (*c, 1)
    sol = me_o.modifiers.new("Thick", "SOLIDIFY")
    sol.thickness = 0.008 * K
    me_o["weights"] = 0
    parts.append(me_o)
    return parts, me_o, wts, fingers



# ---------------------------------------------------------------- скелет и позы
NSP = len(SPINE_PTS) - 1          # костей хребта
SIDES = {1: "L", -1: "R"}
LEG_BONES = {"hind": ("thigh", "shin", "foot", "toes"), "fore": ("uarm", "farm", "hand", "fing")}
TOE_LEN = {"hind": V(0.27, 0, -0.03), "fore": V(0.22, 0, -0.03)}


def rest_joints():
    """Все суставы в покое: имя -> точка."""
    J = {}
    for nm, (x, z) in SPINE_PTS:
        J[nm] = V(x, 0, z)
    o, f, u = head_frame()
    J["snout"] = H(0.9, 0, 0.05)
    J["jawp"] = H(JAW_PIVOT[0], 0, JAW_PIVOT[1])
    J["chin"] = H(0.95, 0, -0.09)
    for side, sf in SIDES.items():
        for kind, L in LEGS.items():
            pts = [V(x, side * y, z) for x, y, z in L["pts"]]
            for nm, p in zip(("root", "knee", "ankle", "ball"), pts):
                J[f"{kind}_{nm}{sf}"] = p
            J[f"{kind}_toe{sf}"] = pts[-1] + TOE_LEN[kind] * K
        W = wing_scaled(side)
        J[f"w_sh{sf}"], J[f"w_el{sf}"], J[f"w_wr{sf}"] = W["shoulder"], W["elbow"], W["wrist"]
        for k, t in enumerate(W["tips"]):
            J[f"w_t{k}{sf}"] = t
    return J


def bone_list():
    """(кость, сустав-голова, сустав-хвост)."""
    B = [(f"sp{k}", SPINE_NAMES[k], SPINE_NAMES[k + 1]) for k in range(NSP)]
    B += [("head", "skull", "snout"), ("jaw", "jawp", "chin")]
    for sf in SIDES.values():
        for kind, names in LEG_BONES.items():
            js = [f"{kind}_{n}{sf}" for n in ("root", "knee", "ankle", "ball", "toe")]
            B += [(f"{names[i]}{sf}", js[i], js[i + 1]) for i in range(4)]
        B += [(f"warm{sf}", f"w_sh{sf}", f"w_el{sf}"), (f"wfore{sf}", f"w_el{sf}", f"w_wr{sf}")]
        B += [(f"wf{k}{sf}", f"w_wr{sf}", f"w_t{k}{sf}") for k in range(4)]
    return B


J0 = None


def build_rig():
    ad = bpy.data.armatures.new("DrgRig")
    arm = bpy.data.objects.new("DrgRig", ad)
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    for nm, a, b in bone_list():
        eb = ad.edit_bones.new(nm)
        eb.head, eb.tail = J0[a], J0[b]
        eb.roll = 0.0
    bpy.ops.object.mode_set(mode="OBJECT")
    return arm


def attach(o, arm, bone):
    mw = o.matrix_world.copy()
    o.parent = arm
    o.parent_type = "BONE"
    o.parent_bone = bone
    bpy.context.view_layer.update()
    o.matrix_world = mw


def seg_dist(p, a, b):
    ab = b - a
    t = max(0.0, min(1.0, (p - a).dot(ab) / max(ab.length_squared, 1e-9)))
    return (p - (a + ab * t)).length, t


def skin_body(body, arm, cs, secs):
    """Веса кожи: хребет — по положению вдоль оси, лапы — по ближайшему отрезку лапы."""
    n = len(cs)
    kd = KDTree(n)
    for i, c in enumerate(cs):
        kd.insert(c, i)
    kd.balance()
    groups = {nm: body.vertex_groups.new(name=nm) for nm, _, _ in bone_list()
              if not nm.startswith(("w", "jaw"))}
    legs = []
    for sf in SIDES.values():
        for kind, names in LEG_BONES.items():
            js = [J0[f"{kind}_{nm}{sf}"] for nm in ("root", "knee", "ankle", "ball", "toe")]
            rad = LEGS[kind]["radii"]
            legs.append((sf, kind, names, js, rad))
    for v in body.data.vertices:
        p = v.co
        _, i, dc = kd.find(p)
        w, h, dz = secs[i]
        d_body = dc - 0.5 * (w + h)
        s = i / (n - 1)
        # хребет: гаусс по костям
        x = s * NSP
        ws = {}
        for k in range(NSP):
            g = math.exp(-((x - (k + 0.5)) / 0.62) ** 2)
            if g > 0.01:
                ws[f"sp{k}"] = g
        if s > 0.95:
            ws["head"] = smooth(0.95, 1.0, s) * 3
        tot = sum(ws.values())
        ws = {k: g / tot for k, g in ws.items()}
        # лапа, если она ближе, чем тело
        best = None
        for sf, kind, names, js, rad in legs:
            ds = []
            for j in range(4):
                d, t = seg_dist(p, js[j], js[j + 1])
                r = rad[min(j, 3)] + (rad[min(j + 1, 4)] - rad[min(j, 3)]) * t
                ds.append((d - r, d))
            dl = min(x_[0] for x_ in ds)
            if best is None or dl < best[0]:
                best = (dl, sf, kind, names, ds)
        dl, sf, kind, names, ds = best
        wl = 1 / (1 + math.exp((dl - d_body) / 0.035))
        if wl > 0.02:
            dmin = min(x_[1] for x_ in ds)
            lw = [math.exp(-((x_[1] - dmin) / 0.04) ** 2) for x_ in ds]
            lt = sum(lw)
            ws = {k: g * (1 - wl) for k, g in ws.items()}
            for j in range(4):
                ws[f"{names[j]}{sf}"] = ws.get(f"{names[j]}{sf}", 0) + wl * lw[j] / lt
        for k, g in ws.items():
            if g > 0.003:
                groups[k].add([v.index], g, "REPLACE")
    md = body.modifiers.new("Armature", "ARMATURE")
    md.object = arm


def skin_membrane(me_o, wts, side, arm, cs):
    sf = SIDES[side]
    n = len(cs)
    kd = KDTree(n)
    for i, c in enumerate(cs):
        kd.insert(c, i)
    kd.balance()
    gs = {}
    for v, wd in zip(me_o.data.vertices, wts):
        out = {}
        for k, g in wd.items():
            if k == "body":
                _, i, _ = kd.find(v.co)
                out[f"sp{min(NSP - 1, int(i / (n - 1) * NSP))}"] = out.get(f"sp{min(NSP - 1, int(i / (n - 1) * NSP))}", 0) + g
            else:
                out[f"{k}{sf}"] = out.get(f"{k}{sf}", 0) + g
        for k, g in out.items():
            if g <= 0.002:
                continue
            if k not in gs:
                gs[k] = me_o.vertex_groups.new(name=k)
            gs[k].add([v.index], g, "REPLACE")
    md = me_o.modifiers.new("Armature", "ARMATURE")
    md.object = arm
    while me_o.modifiers[0].name != "Armature":
        bpy.ops.object.modifier_move_up({"object": me_o}, modifier="Armature") if False else None
        me_o.modifiers.move(me_o.modifiers.find("Armature"), 0)


# ---- позы
def chain(anchor, pos, dirs):
    """Суставы хребта по направлениям отрезков; длины как в покое; anchor — индекс опорного сустава."""
    lens = [(J0[SPINE_NAMES[k + 1]] - J0[SPINE_NAMES[k]]).length for k in range(NSP)]
    P_ = [None] * (NSP + 1)
    P_[anchor] = pos
    for k in range(anchor, NSP):
        P_[k + 1] = P_[k] + dirs[k].normalized() * lens[k]
    for k in range(anchor - 1, -1, -1):
        P_[k] = P_[k + 1] - dirs[k].normalized() * lens[k]
    return P_


def rest_dirs():
    return [(J0[SPINE_NAMES[k + 1]] - J0[SPINE_NAMES[k]]).normalized() for k in range(NSP)]


def rot_between(a, b):
    return a.normalized().rotation_difference(b.normalized())


def ik2(hip, target, l1, l2, pole):
    d = target - hip
    dl = min(d.length, (l1 + l2) * 0.999)
    dn = d.normalized()
    a = (l1 * l1 - l2 * l2 + dl * dl) / (2 * dl)
    hgt = math.sqrt(max(0.0, l1 * l1 - a * a))
    pp = pole - dn * pole.dot(dn)
    if pp.length < 1e-6:
        pp = V(0, 0, 1)
    pp.normalize()
    knee = hip + dn * a + pp * hgt
    ank = hip + dn * dl
    return knee, ank


IDX = {nm: i for i, nm in enumerate(SPINE_NAMES)}
HIP, CHEST = IDX["hip"], IDX["chest"]
# сложенные крылья — смещения от плеча: стоя крыло приподнято и полураскрыто (видна перепонка), во сне прижато
FOLD = dict(elbow=V(-0.40, 0.30, 0.55), wrist=V(0.12, 0.52, 1.22),
            tips=[V(-1.25, 0.92, 1.36), V(-1.78, 1.02, 0.78), V(-1.86, 0.92, 0.12), V(-1.36, 0.74, -0.42)])
FOLD_TIGHT = dict(elbow=V(-0.36, 0.30, 0.16), wrist=V(0.24, 0.40, 0.32),
                  tips=[V(-1.36, 0.52, 0.06), V(-1.56, 0.54, -0.08), V(-1.56, 0.50, -0.22), V(-1.26, 0.42, -0.36)])


def rigid_wing(sh, pts, sf):
    """Подогнать суставы крыла под длины костей покоя (направления — как заданы)."""
    l_arm = (J0[f"w_el{sf}"] - J0[f"w_sh{sf}"]).length
    l_fore = (J0[f"w_wr{sf}"] - J0[f"w_el{sf}"]).length
    l_f = [(J0[f"w_t{k}{sf}"] - J0[f"w_wr{sf}"]).length for k in range(4)]
    el = sh + (pts[0] - sh).normalized() * l_arm
    wr = el + (pts[1] - pts[0]).normalized() * l_fore
    tips = [wr + (pts[2 + k] - pts[1]).normalized() * l_f[k] for k in range(4)]
    return [el, wr] + tips


def wing_pose(side, sh_new, R, mode, ph=0.0, open_k=0.0):
    """Суставы крыла: fold — стоя, tight — во сне, spread — в полёте со взмахом."""
    sf = SIDES[side]
    sh0 = J0[f"w_sh{sf}"]
    ext = [J0[f"w_el{sf}"], J0[f"w_wr{sf}"]] + [J0[f"w_t{k}{sf}"] for k in range(4)]
    FD = FOLD_TIGHT if mode == "tight" else FOLD
    fold = [sh0 + V(d.x, side * d.y, d.z) * WS for d in [FD["elbow"], FD["wrist"]] + FD["tips"]]
    if mode in ("fold", "tight"):
        pts = [f.lerp(e, open_k) for f, e in zip(fold, ext)]
    else:
        # взмах: поворот вокруг оси тела; на подъёме крыло поджато (наполовину к сложенному)
        a = math.radians(42) * math.cos(2 * math.pi * ph) - math.radians(4)
        fk = 0.42 * max(0.0, math.sin(2 * math.pi * (ph - 0.5))) if ph > 0.5 else 0.0
        q = Quaternion((1, 0, 0), side * a)
        pts = [sh0 + q @ (e.lerp(f, fk) - sh0) for e, f in zip(ext, fold)]
    pts = rigid_wing(sh0, pts, sf)
    return [sh_new + R @ (p - sh0) for p in pts]


def pose_joints(mode, ph=0.0, jaw=0.0):
    J = dict(J0)
    rd = rest_dirs()
    if mode in ("stand", "walk"):
        bob = 0.025 * math.cos(4 * math.pi * ph) if mode == "walk" else 0.0
        dirs = list(rd)
        for k in range(HIP):            # хвост качается из стороны в сторону, сильнее к кончику
            amp = 0.10 * ((HIP - k) / HIP) ** 1.5 if mode == "walk" else 0.0
            ang = amp * math.sin(2 * math.pi * ph - k * 0.5)
            dirs[k] = Quaternion((0, 0, 1), ang) @ dirs[k]
        for k in range(IDX["withers"], NSP):   # шея кивает в такт
            ang = (0.04 * math.sin(4 * math.pi * ph + 0.6) if mode == "walk" else 0.0)
            dirs[k] = Quaternion((0, 1, 0), ang) @ dirs[k]
        sway = 0.03 * math.sin(2 * math.pi * ph) if mode == "walk" else 0.0
        P_ = chain(HIP, J0["hip"] + V(0, sway, bob), dirs)
    elif mode == "fly":
        pitch = [3, 3, 4, 5, 8, 1, 3, 12, 32, 30, 22, 10]
        wave = [0.10 * math.sin(2 * math.pi * ph - k * 0.7) * ((HIP - k) / HIP) for k in range(NSP)]
        dirs = []
        for k in range(NSP):
            a = math.radians(pitch[k]) + (wave[k] if k < HIP else 0)
            dirs.append(V(math.cos(a), 0, math.sin(a)))
        lift = -0.09 * math.cos(2 * math.pi * ph)
        P_ = chain(HIP, V(J0["hip"].x, 0, J0["hip"].z + lift), dirs)
    elif mode == "sleep":
        # лежит на брюхе: голова опущена на землю и повёрнута к зрителю, хвост обвивает ближний бок
        yaw = [125, 95, 65, 35, 10, 0, 0, 0, -12, -28, -38, -42]   # хвост: направление от бедра наружу − 180
        zs = [SEC[k][2] + 0.92 * SEC[k][1] + 0.01 for k in range(NSP + 1)]
        zs[IDX["neck1"]] += 0.10
        zs[IDX["neck2"]] = zs[IDX["neck2"]] * 0.9
        zs[IDX["neck3"]] = SEC[IDX["neck3"]][1] + 0.06
        zs[IDX["skull"]] = 0.22 * HL + 0.03
        lens = [(J0[SPINE_NAMES[k + 1]] - J0[SPINE_NAMES[k]]).length for k in range(NSP)]
        P_ = [None] * (NSP + 1)
        P_[HIP] = V(J0["hip"].x, 0, zs[HIP])
        for k in range(HIP, NSP):
            dz = zs[k + 1] - zs[k]
            hz = math.sqrt(max(1e-6, lens[k] ** 2 - dz * dz))
            a = math.radians(yaw[k])
            P_[k + 1] = P_[k] + V(math.cos(a) * hz, math.sin(a) * hz, dz)
        for k in range(HIP - 1, -1, -1):
            dz = zs[k + 1] - zs[k]
            hz = math.sqrt(max(1e-6, lens[k] ** 2 - dz * dz))
            a = math.radians(yaw[k]) + math.pi       # от бедра назад, загибаясь к ближнему (−y) боку
            P_[k] = P_[k + 1] + V(math.cos(a) * hz, math.sin(a) * hz, -dz)
    for k, nm in enumerate(SPINE_NAMES):
        J[nm] = P_[k]
    # голова: продолжает шею, морда вниз как в покое
    hd_rest = (J0["snout"] - J0["skull"])
    R_neck = rot_between(rd[-1], (P_[-1] - P_[-2]))
    if mode == "sleep":
        ya, pa = math.radians(-48), math.radians(-10)
        R_neck = rot_between(J0["snout"] - J0["skull"], V(math.cos(pa) * math.cos(ya), math.cos(pa) * math.sin(ya), math.sin(pa)))
    elif mode == "fly":
        R_neck = rot_between(J0["snout"] - J0["skull"], V(math.cos(math.radians(-4)), 0, math.sin(math.radians(-4))))
    Rh = R_neck
    for nm in ("snout", "jawp", "chin"):
        J[nm] = P_[-1] + Rh @ (J0[nm] - J0["skull"])
    if jaw > 0:     # нижняя челюсть вниз вокруг шарнира
        lat = Rh @ V(0, 1, 0)
        J["chin"] = J["jawp"] + Quaternion(lat, math.radians(34) * jaw) @ (J["chin"] - J["jawp"])
    # тело: повороты отрезков у бёдер и плеч
    R_hip = rot_between(rd[HIP], P_[HIP + 1] - P_[HIP])
    R_sh = rot_between(rd[CHEST], P_[CHEST + 1] - P_[CHEST])
    if mode == "sleep":
        R_hip = Quaternion((0, 0, 1), 0)
    for side, sf in SIDES.items():
        for kind in ("hind", "fore"):
            anc = "hip" if kind == "hind" else "chest"
            R = R_hip if kind == "hind" else R_sh
            root = J[anc] + R @ (J0[f"{kind}_root{sf}"] - J0[anc])
            j0 = [J0[f"{kind}_{n}{sf}"] for n in ("root", "knee", "ankle", "ball", "toe")]
            l1, l2 = (j0[1] - j0[0]).length, (j0[2] - j0[1]).length
            foot = j0[3] - j0[2]
            toe = j0[4] - j0[3]
            pole = V(1, 0, 0.3) if kind == "hind" else V(-1, 0, 0.2)
            if mode in ("stand", "walk"):
                off = (0.0 if kind == "hind" else 0.25) + (0.0 if side == 1 else 0.5)
                q = (ph + off) % 1.0 if mode == "walk" else 0.0
                stride = 0.50 * K * P["leg"]
                st = 0.62
                if mode == "stand":
                    bx, lift, heel = 0.0, 0.0, 0.0
                elif q < st:
                    u = q / st
                    bx, lift, heel = stride * (0.5 - u), 0.0, math.radians(28) * smooth(0.6, 1.0, u)
                else:
                    u = (q - st) / (1 - st)
                    bx = stride * (-0.5 + u * u * (3 - 2 * u))
                    lift, heel = 0.16 * K * math.sin(math.pi * u), math.radians(30) * (1 - u)
                ball = j0[3] + V(bx, 0, lift)
                lat = V(0, 1, 0)
                fo = Quaternion(lat, heel) @ foot
                ank_t = ball - fo
                knee, ank = ik2(root, ank_t, l1, l2, pole)
                ball = ank + fo
                toe_v = Quaternion(lat, heel * 0.6 if lift > 0 else 0) @ toe
            elif mode == "fly":   # лапы поджаты: задние назад, передние к груди
                if kind == "hind":
                    ank_t = root + V(-0.62, side * 0.05, -0.38) * P["leg"]
                    fo = V(-0.30, 0, -0.06) * K
                    toe_v = V(-0.22, 0, -0.04) * K
                else:
                    ank_t = root + V(0.10, side * 0.02, -0.50) * P["leg"]
                    fo = V(0.10, 0, 0.12) * K
                    toe_v = V(0.08, 0, 0.14) * K
                knee, ank = ik2(root, ank_t, l1, l2, pole)
                ball = ank + fo
            else:                  # сон: лапы подобраны под брюхо
                if kind == "hind":
                    ank_t = V(root.x + 0.10, root.y + side * 0.30, 0.16)
                    fo = V(0.26, side * 0.04, -0.10) * K
                else:
                    ank_t = V(root.x + 0.24, root.y + side * 0.22, 0.12)
                    fo = V(0.14, side * 0.04, -0.06) * K
                toe_v = V(0.22, side * 0.05, -0.02) * K
                knee, ank = ik2(root, ank_t, l1, l2, V(1, side * 0.6, 0.4) if kind == "hind" else V(-1, side * 0.4, 0.2))
                ball = ank + fo
            fo_r = fo.normalized() * foot.length
            ball = ank + fo_r
            toe_v = toe_v.normalized() * toe.length
            J[f"{kind}_root{sf}"], J[f"{kind}_knee{sf}"], J[f"{kind}_ankle{sf}"] = root, knee, ank
            J[f"{kind}_ball{sf}"], J[f"{kind}_toe{sf}"] = ball, ball + toe_v
        sh = J["chest"] + R_sh @ (J0[f"w_sh{sf}"] - J0["chest"])
        if mode == "fly":
            wp = wing_pose(side, sh, R_sh, "spread", ph)
        else:
            flut = 0.0
            if mode == "sleep":
                wp = wing_pose(side, sh, Quaternion(), "tight")   # лёжа: крылья прижаты к спине, без наклона груди
            else:
                wp = wing_pose(side, sh, R_sh, "fold", open_k=flut)
        J[f"w_sh{sf}"] = sh
        J[f"w_el{sf}"], J[f"w_wr{sf}"] = wp[0], wp[1]
        for k in range(4):
            J[f"w_t{k}{sf}"] = wp[2 + k]
    return J


def apply_pose(arm, J):
    for nm, a, b in bone_list():
        pb = arm.pose.bones[nm]
        bone = arm.data.bones[nm]
        rest = bone.matrix_local
        d0 = (J0[b] - J0[a])
        d1 = (J[b] - J[a])
        R = d0.normalized().rotation_difference(d1.normalized())
        M = Matrix.Translation(J[a]) @ R.to_matrix().to_4x4() @ rest.to_3x3().to_4x4()
        pb.matrix = M


def make_actions(arm):
    arm.animation_data_create()
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
    scn = bpy.context.scene
    N = 24
    # FlyOpen — планирование с раскрытой пастью (огонь в полёте): крылья раскинуты посередине взмаха
    specs = [("Stand", "stand", 1, 0.0, 0.0), ("StandOpen", "stand", 1, 1.0, 0.0), ("Walk", "walk", N, 0.0, 0.0),
             ("Fly", "fly", N, 0.0, 0.0), ("FlyOpen", "fly", 1, 1.0, 0.25), ("Sleep", "sleep", 1, 0.0, 0.0)]
    for name, mode, nf, jaw, ph0 in specs:
        act = bpy.data.actions.new(name)
        arm.animation_data.action = act
        frames = range(nf + 1) if nf > 1 else (0, 1)
        for f in frames:
            ph = (f % nf) / nf if nf > 1 else ph0
            apply_pose(arm, pose_joints(mode, ph, jaw))
            bpy.context.view_layer.update()
            for pb in arm.pose.bones:
                pb.keyframe_insert("location", frame=f)
                pb.keyframe_insert("rotation_quaternion", frame=f)
        act.use_fake_user = True
    arm.animation_data.action = bpy.data.actions["Stand"]
    scn.frame_start, scn.frame_end = 0, N - 1
    scn.frame_set(0)


# ---------------------------------------------------------------- сборка
def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    imgs = make_scale_images()
    mats = dict(
        scale=mat_scales_tex("Scales", imgs),
        scale_h=mat_scales_tex("ScalesHead", imgs, bump=0.55),
        mouth=mat_plain("Mouth", "#4a1c1a", 0.45, 0.4),
        eye=mat_eye("Eye"),
        tooth=mat_plain("Tooth", "#d8d0bc", 0.3, 0.5, 0.3),
        horn=mat_horn("Horn", "#3a3733"),
        horn_plain=mat_plain("Spike", "#2e2c2a", 0.45, 0.4, 0.2),
        claw=mat_plain("Claw", "#1d1b1a", 0.28, 0.5, 0.5),
        wingbone=mat_scales("WingBone", 30.0 / K, col_attr=False),
        membrane=mat_membrane("Membrane"),
    )
    body_src, legs, cs, secs = build_body_parts(mats["scale"])
    body = remesh_union([body_src] + legs, 0.02 * K)
    paint_body(body, cs, secs)
    head = build_head(mats)
    spines = dorsal_spines(cs, secs, mats["horn_plain"])
    # когти на пальцах лап
    claws = []
    for o in legs:
        pass
    for side in (1, -1):
        for kind, L in LEGS.items():
            ball = V(L["pts"][-1][0], side * L["pts"][-1][1], L["pts"][-1][2])
            for k, (dx, dy) in enumerate(L["toes"]):
                d = V(dx, side * dy, 0)
                tip = ball + d * K + V(0, 0, -0.02)
                dn = d.normalized()
                claws.append(cone(f"Claw{kind}{side}{k}", tip - dn * 0.02, tip + dn * 0.09 * K + V(0, 0, -0.035),
                                  0.028 * K, mats["claw"], NA=8, n=8, bend=V(0, 0, 0.02 * K)))
    wings = {}
    for side in (1, -1):
        wings[side] = build_wing(side, mats)
    global J0
    J0 = rest_joints()
    spurs = []
    for side, sf in SIDES.items():
        el = J0[f"fore_knee{sf}"]
        for k in range(2):
            b_ = el + V(-0.06 - 0.06 * k, side * 0.05, 0.06 - 0.1 * k)
            spurs.append((cone(f"ElbowSpike{side}{k}", b_, b_ + V(-0.20 + 0.05 * k, side * 0.05, 0.08) * K, 0.035 * K,
                               mats["horn_plain"], NA=8, n=6), f"uarm{sf}"))
        an = J0[f"hind_ankle{sf}"]
        spurs.append((cone(f"HeelSpur{side}", an + V(-0.04, 0, 0.02), an + V(-0.20, side * 0.03, 0.06) * K, 0.03 * K,
                           mats["horn_plain"], NA=8, n=6), f"foot{sf}"))
        kn = J0[f"hind_knee{sf}"]
        spurs.append((cone(f"KneeSpike{side}", kn + V(0.04, side * 0.06, 0.02), kn + V(0.08, side * 0.12, 0.16) * K, 0.03 * K,
                           mats["horn_plain"], NA=8, n=6), f"thigh{sf}"))
    arm = build_rig()
    skin_body(body, arm, cs, secs)
    for side, (wp, memb, wts, fingers) in wings.items():
        sf = SIDES[side]
        skin_membrane(memb, wts, side, arm, cs)
        for o in wp:
            if o is memb:
                continue
            nm = o.name
            if nm.startswith("WArm"):
                attach(o, arm, f"warm{sf}")
            elif nm.startswith(("WFore", "WElbow")):
                attach(o, arm, f"wfore{sf}" if nm.startswith("WFore") else f"warm{sf}")
            elif nm.startswith(("WWrist", "WThumb")):
                attach(o, arm, f"wfore{sf}")
            elif nm.startswith("WFinger"):
                attach(o, arm, f"wf{nm[-1]}{sf}")
    for o, bn in spurs:
        attach(o, arm, bn)
    for nm_, o in head.items():
        if nm_ in ("teeth_up", "teeth_lo", "horns", "beard"):
            for t in o:
                attach(t, arm, "jaw" if nm_ in ("teeth_lo", "beard") else "head")
        else:
            attach(o, arm, "jaw" if nm_ == "Jaw" else "head")
    for o in spines:
        attach(o, arm, f"sp{min(NSP - 1, int(o['s'] * NSP))}")
    for o in claws:
        nm = o.name     # Claw<kind><side><k>
        kind = "hind" if "hind" in nm else "fore"
        sf = "L" if nm[len("Claw") + len(kind):].startswith("1") else "R"
        attach(o, arm, f"{LEG_BONES[kind][3]}{sf}")
    make_actions(arm)
    c = bpy.data.objects.new("Center", None)
    bpy.context.scene.collection.objects.link(c)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, f"{STAGE}_drg.blend"))
    tris = sum(len(o.data.polygons) for o in bpy.context.scene.objects if o.type == "MESH")
    print(f"[drg] {STAGE}: saved, polys {tris}")


if __name__ == "__main__":
    main()
