"""Гоблин «Хибары»: одна параметрическая модель на все касты (GOB_CASTE), по листу ChatGPT и бестиарию.

Морда на +X, Z вверх, 1 = 1 метр. Сейчас — воин: тощий, сутулый, длинные узловатые руки, большие ступни,
крупная голова с длинным крючковатым носом и ушами в стороны, оскал мелких острых зубов, жёлтые глаза;
котелок вместо шлема с ремешком под подбородком; рваная туника и лохмотья на плечах, верёвочный пояс,
ремень через грудь; дубина в правой руке.
"""
import math
import os
import random
import sys

import bpy
import bmesh
import numpy as np
from mathutils import Matrix, Quaternion, Vector, noise

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hib3d import (V, smooth, srgb, lin, catmull, interp, mesh_obj, frames_along, sweep, tube, cone, join, remesh,
                   set_col, mat_attr, mat_plain)

HERE = os.path.dirname(os.path.abspath(__file__))
CASTE = os.environ.get("GOB_CASTE", "war")
OUT = os.environ.get("GOB_OUT", HERE)
RNG = random.Random(11)

C = dict(skin="#6c7060", skin2="#4f5344", tunic="#4c433b", tunic2="#5a5555", mantle="#6a5b4a", pot="#58595e",
         rust="#6b4127", rope="#94845f", strap="#45301f", wood="#3e2f24", hair="#1e1b18")

# ---------------------------------------------------------------- скелет покоя
SPINE = [("pelvis", (0.0, 0.46)), ("belly", (0.006, 0.55)), ("chest", (0.004, 0.635)), ("upper", (0.0, 0.715)),
         ("neck0", (0.03, 0.775)), ("neck1", (0.05, 0.81)), ("head", (0.058, 0.83))]
# полуширина (y), полутолщина, сдвиг к спине (+) / к животу (−)
TSEC = [(0.085, 0.058, 0.0), (0.072, 0.054, -0.004), (0.098, 0.062, 0.0), (0.122, 0.058, 0.004), (0.06, 0.04, 0.0),
        (0.022, 0.022, 0.0), (0.022, 0.022, 0.0)]
LEG = [(0.0, 0.062, 0.445), (0.022, 0.085, 0.262), (-0.02, 0.095, 0.065), (0.07, 0.116, 0.018)]
LEG_R = [0.046, 0.029, 0.019]
ARM = [(-0.01, 0.135, 0.715), (-0.035, 0.17, 0.55), (0.005, 0.178, 0.405)]
ARM_R = [0.03, 0.024, 0.018]
HEAD0 = V(0.058, 0.0, 0.83)            # шея входит в голову
SKC = V(0.072, 0, 0.885)               # центр черепа
SKR = (0.068, 0.064, 0.074)


# ---------------------------------------------------------------- касты: отличия от воина
CASTES = {
    "war": dict(scale=1.0),
    "gath": dict(scale=0.8, hunch=0.42, head_k=0.75, knee=0.05, head="hood", outfit="gath", props=["sack", "knife", "trinkets"],
                 arms={-1: ((-0.04, 0.17, 0.53), (0.115, 0.17, 0.468))}, grip={-1: (-0.62, 0.0)}, hand_dir={-1: True},
                 colors=dict(skin="#6e7162"), hair=None,
                 style=dict(mantle_on=True, strap=False, apron=("#6f6153", "#5a4e43"), shirt=("#4a464c", "#3d3a40"),
                            mantle=("#76695a", "#5f5448"), mantle2=("#7f7262", "#685b4f"))),
    "sling": dict(scale=0.98, hunch=0.14, head_k=0.6, head="band", hair="wild", props=["sling", "stones", "wraps_arm", "trinkets"],
                  arms={1: ((-0.03, 0.175, 0.55), (0.03, 0.19, 0.41))}, grip={1: (0.0, 0.0)},
                  style=dict(strap=False, apron=("#6a5c4f", "#57493e"), mantle=("#6e604f", "#5a4d42"))),
    "guard": dict(scale=1.06, musc=1.45, torso=1.3, shoulder=0.03, head="helm", teeth="tusks", mouth=(0.849, -5.0, 0.036),
                  props=["shield", "spear", "toothneck"], hand_dir={-1: True, 1: True},
                  arms={-1: ((-0.035, 0.19, 0.55), (0.1, 0.2, 0.5)), 1: ((0.0, 0.22, 0.55), (0.14, 0.085, 0.52))},
                  grip={-1: (0.0, 0.0), 1: (0.0, 0.25)},
                  style=dict(strap=True, apron=("#5f5347", "#4d4339"), mantle=("#6a5a48", "#55483a"), mantle2=("#73624f", "#5e5040"),
                             shirt=("#45434a", "#38363d"), shag=2.2)),
    "scout": dict(scale=0.86, hunch=0.5, head_k=0.85, knee=0.085, head="hood", eye="green", hair=None,
                  hood_kw=dict(cols=("#4a4038", "#3b332d"), tip=True, cape=True),
                  props=["needle", "wraps_arm", "wraps_leg", "pouches"], hand_dir={-1: True},
                  arms={-1: ((-0.05, 0.16, 0.56), (0.1, 0.12, 0.6))}, grip={-1: (-0.55, -0.2)},
                  colors=dict(skin="#5d6152", skin2="#43463a"),
                  style=dict(strap=False, apron=("#4e443c", "#3f3731"), shirt=("#3b3836", "#302d2b"),
                             mantle=("#4f453c", "#40382f"), mantle2=("#564b41", "#463d35"))),
    "shaman": dict(scale=0.9, hunch=0.22, head_k=0.7, knee=0.03, eye="white", hair="white", head=None,
                   props=["staff", "boneneck", "pouches", "wraps_arm"], hand_dir={-1: True},
                   arms={-1: ((-0.02, 0.19, 0.56), (0.11, 0.2, 0.6))}, grip={-1: (0.05, 0.05)},
                   style=dict(strap=False, cloak=True, apron=("#66594c", "#544840"), mantle=("#6f6355", "#5a5046"),
                              mantle2=("#786a5b", "#62564a"), shirt=("#4a4540", "#3d3934"))),
}
CFG = CASTES.get(CASTE, CASTES["war"])
MUSC = CFG.get("musc", 1.0)
if CFG.get("torso"):
    TSEC = [(w * CFG["torso"], h * (1 + (CFG["torso"] - 1) * 0.8), sh) for w, h, sh in TSEC]
if CFG.get("shoulder"):
    ARM = [(x, y + CFG["shoulder"], z) for x, y, z in ARM]
    LEG = [(x, y + CFG["shoulder"] * 0.5, z) for x, y, z in LEG]
ARM_POSE = CFG.get("arms", {})
if "grip" in CFG:
    pass
if CFG.get("knee"):
    LEG[1] = (CFG["knee"], LEG[1][1], LEG[1][2] - 0.008)
    LEG[0] = (LEG[0][0], LEG[0][1], LEG[0][2] - 0.012)
C.update(CFG.get("colors", {}))


def spine_pts():
    return [V(x, 0, z) for _, (x, z) in SPINE]


# ---------------------------------------------------------------- тело: туловище, ноги, руки, стопы — одной сеткой
TOES = []


def muscle(name, a, b, r, mat, prof=(0.25, 0.8, 1.0, 0.8, 0.25), NA=14):
    """Мышца-веретено от a до b (толще к середине): сливается с телом через ремеш."""
    n = len(prof)
    pts = [a + (b - a) * (i / (n - 1)) for i in range(n)]
    return tube(name, pts, [r * MUSC * k for k in prof], mat, n=16, NA=NA)


def ball(name, c, r, mat, sc=(1, 1, 1)):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=c, segments=16, ring_count=10)
    o = bpy.context.object
    o.name = name
    o.scale = sc
    bpy.ops.object.transform_apply(location=True, scale=True)
    if mat is not None and not o.data.materials:
        o.data.materials.append(mat)
    for f_ in o.data.polygons:
        f_.use_smooth = True
    return o


def lframe(a, b, side):
    """Рамка сегмента: ось вдоль, вперёд, наружу."""
    t = (b - a).normalized()
    f = V(1, 0, 0) - t * t.x
    f.normalize()
    o = t.cross(f) * (-1 if side > 0 else 1)
    if o.y * side < 0:
        o = -o
    return t, f, o


HAND_S = 1.2
ARM_OUT = {-1: (0.02, 0.022)} if CASTE == "war" else {}      # правая рука с дубиной висит чуть в стороне
GRIP = CFG.get("grip", {-1: (0.5, 0.04)})                      # кулак на рукояти: наклон рукояти (вперёд, наружу)
GRIP_F = {}
HAND_DIR = CFG.get("hand_dir", {})


def arm_pts(side):
    if side in ARM_POSE:
        (ex, ey, ez), (wx, wy, wz) = ARM_POSE[side]
        return [V(ARM[0][0], side * ARM[0][1], ARM[0][2]), V(ex, side * ey, ez), V(wx, side * wy, wz)]
    eo, wo = ARM_OUT.get(side, (0, 0))
    return [V(ARM[0][0], side * ARM[0][1], ARM[0][2]), V(ARM[1][0], side * (ARM[1][1] + eo), ARM[1][2]),
            V(ARM[2][0], side * (ARM[2][1] + wo), ARM[2][2])]


def body_sources(mat):
    sp = spine_pts()
    cs = catmull(sp, 90)
    fr = frames_along(cs)
    n = len(cs)
    secs = [interp([(i / (len(TSEC) - 1), s) for i, s in enumerate(TSEC)], k / (n - 1)) for k in range(n)]

    def sec(i, th):
        w, h, sh = secs[i]
        s, c = math.sin(th), math.cos(th)
        ex = 2 / 2.2
        y = w * math.copysign(abs(s) ** ex, s)
        z = h * math.copysign(abs(c) ** ex, c) + sh
        t = i / (n - 1)
        # лопатки и ключицы — бугры; рёбра под тонкой кожей
        z += 0.008 * math.exp(-((t - 0.62) / 0.06) ** 2) * math.exp(-((abs(s) - 0.5) / 0.2) ** 2) * (c > 0)
        y += math.copysign(0.004 * math.sin(t * 60) * math.exp(-((t - 0.45) / 0.1) ** 2) * (c < 0.3), s)
        return y, z
    parts = [sweep("Torso", cs, fr, sec, 48, mat)]
    # шея: жилы от-за ушей к ямке, кадык; ключицы
    for side in (1, -1):
        mast = SKC + skull_point(V(-0.22, side * 0.84, -0.5).normalized()) - V(0.0, side * 0.012, 0)
        notch = V(0.066, side * 0.01, 0.758)
        parts.append(tube(f"NeckTendon{side}", [mast, (mast + notch) / 2 + V(0.006, -side * 0.006, 0), notch],
                          [0.0065, 0.005, 0.0055], mat, n=20, NA=12))
        parts.append(tube(f"Clavicle{side}", [V(0.066, side * 0.012, 0.758), V(0.064, side * 0.05, 0.77),
                                               V(0.04, side * 0.09, 0.772), V(0.008, side * 0.124, 0.76)],
                          [0.0062, 0.0058, 0.0055, 0.0065], mat, n=20, NA=12))
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.0075, location=(0.074, 0, 0.8), segments=16, ring_count=10)
    adam = bpy.context.object
    adam.name = "Adam"
    for side in (1, -1):                       # грудные мышцы и грудина в вырезе рубахи
        parts.append(ball(f"Pec{side}", V(0.046, side * 0.046, 0.688), 0.036, mat, (0.5, 1.0, 0.72)))
    parts.append(muscle("Sternum", V(0.066, 0, 0.752), V(0.062, 0, 0.66), 0.007, mat, prof=(0.8, 1.0, 1.0, 1.0, 0.8)))
    adam.scale = (1, 0.8, 1.4)
    bpy.ops.object.transform_apply(scale=True)
    parts.append(adam)
    for side in (1, -1):
        lp = [V(x, side * y, z) for x, y, z in LEG]

        # нога: кости тонкие, мышцы отдельными веретёнами — бедро, надколенник, икры, голень, ахилл, лодыжки
        H, K, A = lp[0], lp[1], lp[2]
        tu, fu, ou = lframe(H, K, side)
        tl, fl, ol = lframe(K, A, side)
        parts.append(tube(f"Leg{side}", [H + V(0, 0, 0.02), H, (H + K) / 2, K, (K + A) / 2, A, V(A.x + 0.006, A.y, 0.036)],
                          [r_ * MUSC for r_ in (0.04, 0.038, 0.03, 0.022, 0.019, 0.0155, 0.018)], mat, n=70, NA=20,
                          ref_side=V(0, 1, 0)))
        L1, L2 = (K - H).length, (A - K).length
        parts += [
            muscle(f"Quad{side}", H + fu * 0.02 + tu * 0.02, K - tu * 0.045 + fu * 0.014, 0.031, mat),
            muscle(f"VastL{side}", H + ou * 0.022 + tu * 0.04, K - tu * 0.05 + ou * 0.016, 0.027, mat),
            muscle(f"VastM{side}", K - tu * 0.11 - ou * 0.012 + fu * 0.006, K - tu * 0.025 - ou * 0.014 + fu * 0.01, 0.021, mat),
            muscle(f"Ham{side}", H - fu * 0.018 + tu * 0.03, K - tu * 0.04 - fu * 0.016, 0.029, mat),
            ball(f"Patella{side}", K + fu * 0.02 + tu * 0.004, 0.011, mat, (1, 1, 1.25)),
            ball(f"CondO{side}", K + ou * 0.016 - fu * 0.002, 0.0115, mat),
            ball(f"CondI{side}", K - ou * 0.016 - fu * 0.002, 0.0115, mat),
            ball(f"Tub{side}", K + tl * 0.03 + fl * 0.014, 0.0075, mat),
            muscle(f"Tibia{side}", K + tl * 0.04 + fl * 0.012, A - tl * 0.03 + fl * 0.008 - ol * 0.004, 0.0095, mat,
                   prof=(0.6, 1.0, 1.0, 0.9, 0.6)),
            muscle(f"GastM{side}", K + tl * 0.03 - fl * 0.012 - ol * 0.009, K + tl * (L2 * 0.55) - fl * 0.01 - ol * 0.007, 0.027, mat),
            muscle(f"GastL{side}", K + tl * 0.03 - fl * 0.012 + ol * 0.009, K + tl * (L2 * 0.46) - fl * 0.01 + ol * 0.007, 0.024, mat),
            muscle(f"Soleus{side}", K + tl * (L2 * 0.3) - fl * 0.004, K + tl * (L2 * 0.78) - fl * 0.008, 0.021, mat),
            muscle(f"Achil{side}", K + tl * (L2 * 0.62) - fl * 0.012, A - fl * 0.026 + V(0, 0, -0.03), 0.0062, mat,
                   prof=(0.8, 1.0, 1.0, 1.0, 1.1)),
            ball(f"MalO{side}", A + ol * 0.013 - fl * 0.002 + V(0, 0, -0.004), 0.0072, mat),
            ball(f"MalI{side}", A - ol * 0.012 + fl * 0.002 + V(0, 0, 0.004), 0.0072, mat),
        ]
        # стопа: длинная, костлявая, подъём, широкая к пальцам; пятка торчит назад; концы скруглены (без срезов)
        ft = lp[3]
        an = lp[2]
        fpts = [V(an.x - 0.062, an.y, 0.02), V(an.x - 0.04, an.y, 0.022), V(an.x + 0.004, an.y + side * 0.002, 0.03),
                V((an.x + ft.x) / 2 + 0.008, (an.y + ft.y) / 2, 0.024), V(ft.x - 0.004, ft.y, 0.017), V(ft.x + 0.014, ft.y + side * 0.003, 0.014)]
        fc = catmull(fpts, 44)
        ffr = frames_along(fc, V(0, 0, 1))
        fw = [interp([(0, 0.004), (0.1, 0.017), (0.3, 0.021), (0.72, 0.03), (0.9, 0.028), (1, 0.008)], k / 43) for k in range(44)]
        fh = [interp([(0, 0.004), (0.1, 0.018), (0.32, 0.03), (0.6, 0.022), (0.9, 0.013), (1, 0.005)], k / 43) for k in range(44)]

        def fsec(i, th, fw=fw, fh=fh, fc=fc):
            s_, c_ = math.sin(th), math.cos(th)
            y = fw[i] * c_
            z = fh[i] * s_
            u = i / 43
            z += 0.003 * math.exp(-((u - 0.62) / 0.15) ** 2) * max(0, math.cos(4 * th)) * (s_ > 0)   # косточки плюсны
            zmin = -fc[i].z + 0.002                      # подошва на земле
            return y, max(z, zmin)
        parts.append(sweep(f"Foot{side}", fc, ffr, fsec, 24, mat))
        # пальцы: пять, толстые, с узлами суставов, чуть врозь
        for k in range(5):
            off = (k - 2) * 0.0136
            ang = side * (off * 4.0 + 0.12)
            ln = [0.056, 0.06, 0.056, 0.05, 0.042][k] if side > 0 else [0.042, 0.05, 0.056, 0.06, 0.056][k]
            r0 = [0.0148, 0.0128, 0.012, 0.0112, 0.0102][k] if side > 0 else [0.0102, 0.0112, 0.012, 0.0128, 0.0148][k]
            a0 = V(ft.x - 0.008, ft.y + off, 0.013)
            d = V(math.cos(ang), math.sin(ang), 0)
            p1 = a0 + d * ln * 0.35 + V(0, 0, 0.004)
            p2 = a0 + d * ln * 0.68 + V(0, 0, 0.003)
            tip = a0 + d * ln + V(0, 0, -0.006)
            parts.append(tube(f"Toe{side}{k}", [a0, p1, p2, tip], [r0, r0 * 0.92, r0 * 0.84, r0 * 0.6], mat, n=18, NA=12,
                              bulge=lambda t, th: 0.16 * math.exp(-((t - 0.36) / 0.08) ** 2) + 0.12 * math.exp(-((t - 0.68) / 0.07) ** 2)))
            TOES.append((tip, d, r0))
        ap = arm_pts(side)

        # рука: тонкая кость, дельта, бицепс, трицепс, локоть, плечелучевая, сгибатели, разгибатели, головка локтевой
        Sh, El, Wr = ap
        tu, fu, ou = lframe(Sh, El, side)
        tf, ff, of = lframe(El, Wr, side)
        parts.append(tube(f"Arm{side}", [Sh + V(-0.004, -side * 0.035, 0.008), Sh, (Sh + El) / 2, El, (El + Wr) / 2, Wr],
                          [r_ * MUSC for r_ in (0.03, 0.025, 0.02, 0.018, 0.0185 if side in GRIP else 0.017,
                                                0.0158 if side in GRIP else 0.0138)],
                          mat, n=70, NA=18, ref_side=V(0, 1, 0)))
        LA = (Wr - El).length
        parts += [
            muscle(f"Delt{side}", Sh + V(0, 0, 0.012) + ou * 0.006 - tu * 0.01, Sh + tu * 0.085 + ou * 0.012, 0.027, mat,
                   prof=(0.6, 1.0, 0.95, 0.7, 0.25)),
            muscle(f"Bicep{side}", Sh + tu * 0.035 + fu * 0.01, El - tu * 0.022 + fu * 0.009, 0.018, mat),
            muscle(f"Tricep{side}", Sh + tu * 0.02 - fu * 0.011, El - tu * 0.026 - fu * 0.01, 0.02, mat),
            ball(f"Olec{side}", El - fu * 0.015 + tu * 0.004, 0.0095, mat),
            ball(f"EpiO{side}", El + ou * 0.015, 0.0075, mat),
            ball(f"EpiI{side}", El - ou * 0.015, 0.0075, mat),
            muscle(f"Brach{side}", El - tu * 0.03 + ou * 0.012 + fu * 0.004, El + tf * (LA * 0.55) + of * 0.004 + ff * 0.007,
                   0.023, mat, prof=(0.3, 0.9, 1.0, 0.7, 0.25)),
            muscle(f"Flex{side}", El + tf * 0.01 - of * 0.012 + ff * 0.003, El + tf * (LA * 0.62) - of * 0.007 + ff * 0.004,
                   0.02, mat),
            muscle(f"Ext{side}", El + tf * 0.02 + of * 0.008 - ff * 0.009, El + tf * (LA * 0.6) + of * 0.002 - ff * 0.007,
                   0.018, mat),
            ball(f"Ulna{side}", Wr + of * 0.009 - ff * 0.005, 0.0062, mat),
        ]
        for k in range(3):                       # сухожилия к кисти
            o_ = (k - 1) * 0.006
            parts.append(muscle(f"Tend{side}{k}", El + tf * (LA * 0.6) + ff * 0.012 + of * o_, Wr + ff * 0.01 + of * o_ * 0.8,
                                0.0032, mat, prof=(0.6, 1.0, 1.0, 1.0, 0.8)))
        # вены на предплечье
        el, wr = ap[1], ap[2]
        for vk, (o1, o2) in enumerate(((0.6, 0.2), (-0.3, -0.7))):
            def fpt(u, o):
                c = el + (wr - el) * u
                a = o + side * 0.0
                return c + V(math.cos(a), side * math.sin(a), 0) * (0.019 - 0.006 * u)
            pts = [fpt(0.2, o1), fpt(0.5, (o1 + o2) / 2 + 0.15), fpt(0.85, o2)]
            parts.append(tube(f"Vein{side}{vk}", pts, [0.0026, 0.0026, 0.0022], mat, n=16, NA=8))
    return parts, cs, secs


def finger(name, pts, r0, mat):
    """Палец с узлами суставов: pts — основание, костяшка, средний сустав, верхний сустав, кончик."""
    return tube(name, pts, [r0, r0 * 1.02, r0 * 0.9, r0 * 0.8, r0 * 0.62], mat, n=24, NA=12,
                bulge=lambda t, th: 0.2 * math.exp(-((t - 0.25) / 0.06) ** 2) + 0.17 * math.exp(-((t - 0.5) / 0.05) ** 2)
                + 0.13 * math.exp(-((t - 0.75) / 0.05) ** 2))


def hand(side, mat, claw_m):
    """Кисть: широкая костлявая ладонь, четыре длинных узловатых пальца с когтями, большой палец; полусогнута к бедру."""
    w = arm_pts(side)[2]
    out = []
    grip = side in GRIP
    pts = [w + V(-0.004, 0, 0.022), w + V(0.0, 0, 0.0), w + V(0.006, side * 0.003, -0.028), w + V(0.012, side * 0.005, -0.056)]
    if not grip:
        out.append(tube(f"Palm{side}", pts, [0.013, 0.015, 0.022, 0.023], mat, n=18, NA=18, ref_side=V(1, 0, 0),
                        bulge=lambda t, th: -0.38 * abs(math.cos(th)) + 0.08 * smooth(0.6, 1.0, t)))
    inner = V(0, -side, 0)
    cv = (V(0.25, 0, 0) + inner).normalized()          # куда гнутся пальцы
    knuck = w + V(0.012, side * 0.005, -0.06)
    for k in range(0 if grip else 4):
        o = (k - 1.5) * 0.0124
        a = knuck + V(o + 0.004 * (1 - abs(k - 1.5) / 2), side * o * 0.15, 0.006)
        L = [0.05, 0.056, 0.054, 0.044][k]
        d0 = (V(o * 0.6, 0, -1)).normalized()
        k1 = a + d0 * 0.008
        b = math.radians(18 + 6 * k)
        p1 = k1 + d0 * L * 0.44
        d1 = (d0 * math.cos(b) + cv * math.sin(b)).normalized()
        p2 = p1 + d1 * L * 0.31
        d2 = (d0 * math.cos(b * 2.2) + cv * math.sin(b * 2.2)).normalized()
        p3 = p2 + d2 * L * 0.25
        out.append(finger(f"Finger{side}{k}", [a, k1, p1, p2, p3], 0.0068, mat))
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.0072, location=k1 + V(0, -inner.y * 0.004, 0), segments=12, ring_count=8)
        kn = bpy.context.object
        kn.name = f"Knuckle{side}{k}"
        bpy.ops.object.transform_apply(location=True)
        out.append(kn)
        out.append(cone(f"Nail{side}{k}", p3 - d2 * 0.004, p3 + d2 * 0.016 + cv * 0.004, 0.0048, claw_m, NA=8, n=6,
                        bend=cv * 0.002))
        out.append(tube(f"KnuckleT{side}{k}", [w + V(0.004 + o * 0.3, side * 0.009, -0.006), (w + a) / 2 + V(0, side * 0.012, 0),
                                                a + V(0, side * 0.007, 0.004)], [0.0024, 0.0026, 0.0024], mat, n=12, NA=8))
    th = w + V(0.012, -side * 0.008, -0.022)
    t1 = th + V(0.012, -side * 0.009, -0.016)
    t2 = t1 + V(0.006, -side * 0.006, -0.016)
    t3 = t2 + V(0.002, -side * 0.005, -0.012)
    if not grip:
        out.append(tube(f"Thumb{side}", [th, t1, t2, t3], [0.009, 0.0078, 0.0068, 0.005], mat, n=16, NA=10,
                        bulge=lambda t, th_: 0.16 * math.exp(-((t - 0.36) / 0.08) ** 2) + 0.12 * math.exp(-((t - 0.68) / 0.07) ** 2)))
        dd = (t3 - t2).normalized()
        out.append(cone(f"NailT{side}", t3 - dd * 0.003, t3 + dd * 0.011, 0.0044, claw_m, NA=8, n=6))
    for o in out:            # крупные кисти, как на листе
        me = o.data
        for v in me.vertices:
            v.co = w + (v.co - w) * HAND_S
    if grip:
        out += fist(side, w, mat, claw_m)
    return out


def fist(side, w, mat, claw_m):
    """Кулак по листу. Тыл кисти — плоская пластина от запястья к костяшкам, смотрит вперёд-наружу, с сухожилиями.
    Четыре тонких пальца с узлами суставов кольцами вокруг рукояти (щели между ними), большой палец отдельно поверх
    указательного; конец рукояти торчит над кулаком на ширину пальца, позади запястья."""
    fwd, outw = GRIP[side]
    ax = (V(fwd, 0, -1) + V(0, side, 0) * outw).normalized()
    inner = V(0, -side, 0)
    e1 = (V(1, 0, 0) - ax * ax.x).normalized()
    e2 = inner - ax * ax.dot(inner) - e1 * e1.dot(inner)
    e2.normalize()
    if HAND_DIR.get(side):                        # кисть продолжает предплечье (рука поднята)
        hd = (w - arm_pts(side)[1]).normalized()
        F = w + hd * 0.06 + inner * 0.022 + V(0, 0, -0.012)
    else:
        F = w + V(0.006, 0, -0.064) + inner * 0.026
    GRIP_F[side] = (F, ax)
    RH = 0.015
    out = []

    def dirp(ph):
        a = math.radians(ph)
        return e1 * math.cos(a) + e2 * math.sin(a)

    def ring(ph, rad, h):
        return F + dirp(ph) * rad + ax * h
    RK = [0.0079, 0.0083, 0.0079, 0.007]
    HK = [-0.029 + k * 0.0194 for k in range(4)]
    PK = -78                                          # костяшки снаружи: тыл кисти смотрит наружу-вперёд
    # тыл кисти: пластина от запястья к линии костяшек
    k0 = ring(PK, RH + 0.016, sum(HK) / 4)
    path = [w + (w - k0).normalized() * 0.012, w, w + (k0 - w) * 0.5 + dirp(PK) * 0.003, k0]
    cs = catmull(path, 24)
    frs = []
    for i in range(len(cs)):
        t_ = (cs[min(i + 1, len(cs) - 1)] - cs[max(i - 1, 0)]).normalized()
        sd = ax - t_ * ax.dot(t_)
        sd.normalize()
        up = t_.cross(sd)
        if up.dot(dirp(PK)) < 0:
            up = -up
        frs.append((sd, up))
    WD = [interp([(0, 0.017), (0.3, 0.021), (0.75, 0.031), (1, 0.033)], i / 23) for i in range(24)]
    TH = [interp([(0, 0.016), (0.3, 0.015), (0.75, 0.0125), (1, 0.0115)], i / 23) for i in range(24)]

    def psec(i, th, WD=WD, TH=TH):
        s_, c_ = math.sin(th), math.cos(th)
        y = WD[i] * math.copysign(abs(s_) ** 0.75, s_)
        z = TH[i] * math.copysign(abs(c_) ** 0.9, c_)
        u = i / 23
        if c_ > 0:                                   # сухожилия на тыле
            for yi in (-0.62, -0.2, 0.2, 0.62):
                z += 0.0016 * math.exp(-((y / max(WD[i], 1e-4) - yi) / 0.1) ** 2) * smooth(0.25, 0.5, u) * smooth(1.0, 0.8, u)
        return y, z
    out.append(sweep(f"Palm{side}", cs, frs, psec, 20, mat))
    for k in range(4):
        rk, h = RK[k], HK[k]
        R = RH + rk * 0.95
        out.append(ball(f"Knuckle{side}{k}", ring(PK, R + 0.006, h), rk * 1.25, mat))
        phis = [PK - 4, PK + 22, PK + 55, PK + 92, PK + 128, PK + 165, PK + 196]
        pts = [ring(ph, R + (0.006 if i == 0 else 0.0012 if i < 3 else 0.0), h) for i, ph in enumerate(phis)]
        out.append(tube(f"Finger{side}{k}", pts, [rk * 1.1, rk, rk * 0.95, rk * 0.9, rk * 0.84, rk * 0.75, rk * 0.58],
                        mat, n=40, NA=12, bulge=lambda t, th: 0.16 * math.exp(-((t - 0.36) / 0.05) ** 2)
                        + 0.13 * math.exp(-((t - 0.66) / 0.05) ** 2) - 0.06 * math.exp(-((t - 0.51) / 0.05) ** 2)))
        dd = (pts[-1] - pts[-2]).normalized()
        out.append(cone(f"Nail{side}{k}", pts[-1] - dd * 0.003, pts[-1] + dd * 0.011 - dirp(PK + 196) * 0.002, rk * 0.52,
                        claw_m, NA=8, n=6))
    # большой палец: от основания у запястья изнутри, через верх, поверх указательного
    pts = [w + inner * 0.013 + V(0.004, 0, -0.03), ring(78, RH + 0.012, HK[0] - 0.008),
           ring(48, RH + 0.014, HK[0] - 0.002), ring(18, RH + 0.016, HK[0] + 0.002),
           ring(-10, RH + 0.017, HK[0] + 0.004)]
    out.append(tube(f"GThumb{side}", pts, [0.011, 0.0095, 0.0085, 0.0075, 0.0058], mat, n=30, NA=12,
                    bulge=lambda t, th: 0.14 * math.exp(-((t - 0.5) / 0.08) ** 2)))
    dd = (pts[-1] - pts[-2]).normalized()
    out.append(cone(f"NailT{side}", pts[-1] - dd * 0.003, pts[-1] + dd * 0.011, 0.0048, claw_m, NA=8, n=6))
    return out


# ---------------------------------------------------------------- голова
def _bump(d, c, w, a):
    return a * math.exp(-((d - c).length / w) ** 2)


MOUTH_C = -0.524     # высота линии рта (в «широте» направления от центра черепа)


def mouth_line(lat):
    return MOUTH_C + 0.37 * lat * lat     # оскал: уголки вверх


# голова — лофт по уровням z, снятым с листа (сбоку и спереди): z, затылок x, лицо x, полуширина, «плоскость» лица
HEAD_TAB = [(0.958, 0.04, 0.085, 0.018, 2.0), (0.95, 0.018, 0.105, 0.038, 2.0), (0.938, 0.006, 0.117, 0.05, 2.2),
            (0.92, 0.0, 0.13, 0.056, 2.4), (0.905, -0.002, 0.139, 0.058, 2.6), (0.892, -0.002, 0.146, 0.059, 2.8),
            (0.878, 0.0, 0.144, 0.059, 2.8), (0.865, 0.004, 0.143, 0.062, 2.5), (0.85, 0.012, 0.147, 0.058, 2.2),
            (0.838, 0.028, 0.147, 0.05, 2.0), (0.826, 0.054, 0.148, 0.038, 1.8), (0.815, 0.084, 0.149, 0.021, 1.6),
            (0.807, 0.11, 0.146, 0.011, 1.5), (0.802, 0.128, 0.145, 0.004, 1.6)]
HEAD_C = V(0.072, 0, 0.885)


def G2(dy, dz, sy, sz):
    return math.exp(-(dy / sy) ** 2 - (dz / sz) ** 2)


def seg2(py, pz, pts):
    best = 9.0
    for (y0, z0), (y1, z1) in zip(pts, pts[1:]):
        vy, vz = y1 - y0, z1 - z0
        t = max(0.0, min(1.0, ((py - y0) * vy + (pz - z0) * vz) / (vy * vy + vz * vz)))
        best = min(best, math.hypot(py - (y0 + vy * t), pz - (z0 + vz * t)))
    return best


MOUTH_Z0, MOUTH_K, MOUTH_W = CFG.get("mouth", (0.846, 9.0, 0.046))
NASO = [(0.014, 0.868), (0.034, 0.869), (0.05, 0.859), (0.056, 0.846)]
CROWS = [[(0.047, 0.882), (0.06, 0.888)], [(0.048, 0.878), (0.062, 0.879)], [(0.048, 0.875), (0.061, 0.871)],
         [(0.047, 0.872), (0.057, 0.864)]]
BAGS = [(0.017, 0.868), (0.03, 0.865), (0.043, 0.869)]
SCAR2 = [(-0.014, 0.918), (-0.024, 0.898), (-0.035, 0.874), (-0.045, 0.856)]
WARTS2 = [(0.051, 0.842, 0.0032), (-0.047, 0.836, 0.003), (0.011, 0.815, 0.0026), (-0.056, 0.872, 0.0028),
          (0.031, 0.83, 0.0024)]


def mouth_z(y):
    return MOUTH_Z0 + MOUTH_K * y * y


def face_feat(y, z):
    """Рельеф лица в координатах (y, z): смещение по нормали, тёмная щель рта, шрам, бородавка."""
    ay = abs(y)
    d = 0.0
    d -= 0.016 * G2(ay - 0.029, z - 0.879, 0.016, 0.0105)                            # глубокие глазницы
    zb = 0.888 + 0.24 * (ay - 0.012)                                                  # злые брови: к носу ниже
    d += 0.012 * math.exp(-((z - zb) / 0.0065) ** 2) * smooth(0.002, 0.014, ay) * smooth(0.064, 0.046, ay)
    for fy in (0.006, 0.011):                                                          # складки между бровей
        dfz = seg2(ay, z, [(fy, 0.884), (fy + 0.002, 0.9)])
        d -= 0.0016 * math.exp(-(dfz / 0.0013) ** 2)
    d += 0.0035 * G2(y, z - 0.884, 0.008, 0.008)                                      # переносица
    d += 0.0105 * G2(ay - 0.047, z - 0.865, 0.014, 0.009)                             # скулы
    d -= 0.0045 * G2(ay - 0.05, z - 0.846, 0.012, 0.011)                              # впалые щёки
    d += 0.005 * G2(y, z - 0.849, 0.036, 0.012)                                       # морда вокруг рта
    d += 0.006 * G2(y, z - 0.817, 0.0085, 0.008)                                      # острый подбородок
    dark = 0.0
    if ay < MOUTH_W + 0.004:
        zm = mouth_z(y)
        slit = math.exp(-((z - zm) / 0.0028) ** 2) * smooth(MOUTH_W, MOUTH_W - 0.01, ay)
        d -= 0.0065 * slit
        d += 0.0012 * math.exp(-((z - zm - 0.0045) / 0.0018) ** 2) * smooth(MOUTH_W, MOUTH_W - 0.014, ay)
        d += 0.001 * math.exp(-((z - zm + 0.0048) / 0.002) ** 2) * smooth(MOUTH_W - 0.002, MOUTH_W - 0.016, ay)
        dark = slit
    crease = 0.0
    for fy in (0.006, 0.011):
        crease += 0.6 * math.exp(-(seg2(ay, z, [(fy, 0.884), (fy + 0.002, 0.9)]) / 0.0013) ** 2)
    dn = seg2(ay, z, NASO)
    crease += math.exp(-(dn / 0.0028) ** 2)
    d -= 0.0038 * math.exp(-(dn / 0.0026) ** 2)
    d += 0.0026 * math.exp(-((dn - 0.0048) / 0.0028) ** 2) * (z > 0.85)
    for cl in CROWS:
        dc = seg2(ay, z, cl)
        d -= 0.0017 * math.exp(-(dc / 0.0014) ** 2)
        crease += 0.6 * math.exp(-(dc / 0.0015) ** 2)
    db = seg2(ay, z, BAGS)
    d -= 0.0026 * math.exp(-(db / 0.002) ** 2)
    d += 0.0014 * math.exp(-((db + 0.0) / 0.0045) ** 2) * (z > 0.866)
    crease += 0.6 * math.exp(-(db / 0.0022) ** 2)
    for zz in (0.898, 0.903, 0.908):                                                  # морщины на лбу
        d -= 0.0012 * math.exp(-((z - zz - 0.6 * ay * ay) / 0.0011) ** 2) * smooth(0.05, 0.02, ay)
        crease += 0.5 * math.exp(-((z - zz - 0.6 * ay * ay) / 0.0011) ** 2) * smooth(0.05, 0.02, ay)
    for yy, z0, z1 in ((0.054, 0.862, 0.836), (0.05, 0.852, 0.83)):                   # складки на щеках
        dk_ = seg2(ay, z, [(yy, z0), (yy - 0.004, z1)])
        d -= 0.0014 * math.exp(-(dk_ / 0.0016) ** 2)
        crease += 0.5 * math.exp(-(dk_ / 0.0016) ** 2)
    sc = 0.0
    ds = seg2(y, z, SCAR2)
    sc = math.exp(-(ds / 0.0028) ** 2)
    d -= 0.0012 * sc
    d += 0.001 * math.exp(-((ds - 0.0035) / 0.0016) ** 2)
    wt = 0.0
    for wy, wz, wr in WARTS2:
        b_ = G2(y - wy, z - wz, wr, wr)
        d += wr * 0.8 * b_
        wt = max(wt, b_)
    return d, dark, crease, sc, wt


def head_loft():
    NZ, NA = 140, 176
    tab = HEAD_TAB
    zs = [r[0] for r in tab]
    def par(u, i):
        return interp([(k / (len(tab) - 1), tab[k][i]) for k in range(len(tab))], u)
    verts, cols, front = [], [], []
    skin = np.array(lin(C["skin"]))
    dark2 = np.array(lin(C["skin2"]))
    for k in range(NZ + 1):
        u = k / NZ
        z = interp([(i / (len(tab) - 1), zs[i]) for i in range(len(tab))], u)
        xb, xf, w, nf = par(u, 1), par(u, 2), par(u, 3), par(u, 4)
        cx, a = (xb + xf) / 2, (xf - xb) / 2
        for j in range(NA):
            ph = 2 * math.pi * j / NA
            c_, s_ = math.cos(ph), math.sin(ph)
            n = nf if c_ >= 0 else 2.1
            x = cx + a * math.copysign(abs(c_) ** (2 / n), c_)
            y = w * math.copysign(abs(s_) ** (2 / n), s_)
            nrm = V(x - cx, y / max(w, 1e-4) * a, 0)
            nrm = nrm.normalized() if nrm.length > 1e-6 else V(1, 0, 0)
            fw = smooth(-0.15, 0.45, c_)
            d, dk, cr, sc, wt = face_feat(y, z)
            p = V(x, y, z) + nrm * (d * fw)
            p += nrm * 0.0007 * noise.noise(V(x, y, z) * 90)
            col = skin * (0.92 + 0.14 * noise.noise(V(x, y, z) * 40))
            col = col * (1 - 0.12 * smooth(0.3, 0.6, noise.noise(V(x, y, z) * 60 + V(4, 1, 7))))
            col = col * (1 - 0.5 * min(1.0, cr) * fw)
            col = col * (1 - 0.25 * smooth(-0.002, -0.012, d) * fw)               # тени в глубине глазниц и складок
            col = col * (1 - 0.35 * wt * fw) + np.array(lin("#5a5238")) * 0.35 * wt * fw
            col = col * (1 - 0.75 * sc * fw) + np.array(lin("#bd8a84")) * 0.75 * sc * fw
            col = col * (1 - 0.9 * dk * fw) + np.array([0.05, 0.012, 0.01]) * 0.9 * dk * fw
            verts.append(p)
            cols.append(col)
    faces = []
    for k in range(NZ):
        for j in range(NA):
            a0, b0 = k * NA + j, k * NA + (j + 1) % NA
            faces.append((a0, b0, b0 + NA, a0 + NA))
    top = len(verts)
    verts.append(V((tab[0][1] + tab[0][2]) / 2, 0, tab[0][0] + 0.003))
    cols.append(skin)
    bot = len(verts)
    verts.append(V((tab[-1][1] + tab[-1][2]) / 2, 0, tab[-1][0] - 0.002))
    cols.append(skin)
    faces += [(top, (j + 1) % NA, j) for j in range(NA)]
    last = NZ * NA
    faces += [(bot, last + j, last + (j + 1) % NA) for j in range(NA)]
    return verts, faces, cols


from mathutils.bvhtree import BVHTree
_HL = head_loft()
HEAD_BVH = BVHTree.FromPolygons([tuple(v) for v in _HL[0]], _HL[1])


def skull_point(d):
    """Точка поверхности головы по направлению d от SKC (лучом по лофту)."""
    d = d.normalized()
    hit = HEAD_BVH.ray_cast(SKC, d)
    if hit[0] is None:
        return V(d.x * SKR[0], d.y * SKR[1], d.z * SKR[2])
    return hit[0] - SKC


def front_point(y, z, inset=0.0):
    """Точка лица спереди при (y, z): луч с +X."""
    hit = HEAD_BVH.ray_cast(V(1.0, y, z), V(-1, 0, 0))
    return (hit[0] if hit[0] is not None else V(0.14, y, z)) - V(inset, 0, 0)


def sphere_cap(name, c, r, nrm, h, mat, NU=48, NV=14):
    """Шапочка сферы над плоскостью (нормаль nrm, отступ h·r от центра): ровный край — веко."""
    q = nrm.to_track_quat("Z", "Y")
    pmax = math.acos(max(-1.0, min(1.0, h)))
    vs, fs = [c + q @ V(0, 0, r)], []
    for j in range(1, NV + 1):
        ph = pmax * j / NV
        for i in range(NU):
            a = 2 * math.pi * i / NU
            vs.append(c + q @ V(r * math.sin(ph) * math.cos(a), r * math.sin(ph) * math.sin(a), r * math.cos(ph)))
    fs += [(0, 1 + i, 1 + (i + 1) % NU) for i in range(NU)]
    for j in range(NV - 1):
        for i in range(NU):
            a0 = 1 + j * NU + i
            b0 = 1 + j * NU + (i + 1) % NU
            fs.append((a0, a0 + NU, b0 + NU, b0))
    return mesh_obj(name, vs, fs, mat)


def dirv(az, el):
    az, el = math.radians(az), math.radians(el)
    return V(math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el))


def pl_dist(d, pts):
    best = 9.0
    for a, b in zip(pts, pts[1:]):
        ab = b - a
        t = max(0.0, min(1.0, (d - a).dot(ab) / ab.length_squared))
        best = min(best, (d - (a + ab * t)).length)
    return best


# морщины: (полилиния в (аз, эл), глубина, ширина, валик)
FACE_LINES = []
for _s in (1, -1):
    FACE_LINES += [
        ([dirv(_s * a, e) for a, e in ((14, -14), (26, -12), (38, -18), (46, -28))], 0.0028, 0.04, 0.0018),   # носогубная
        ([dirv(_s * a, e) for a, e in ((53, -3), (63, 2))], 0.0012, 0.024, 0.0),                       # «гусиные лапки»
        ([dirv(_s * a, e) for a, e in ((54, -7), (64, -7))], 0.0012, 0.024, 0.0),
        ([dirv(_s * a, e) for a, e in ((53, -11), (61, -16))], 0.0012, 0.024, 0.0),
        ([dirv(_s * a, e) for a, e in ((28, -19), (39, -22), (50, -17))], 0.0018, 0.03, 0.002),        # мешки под глазами
        ([dirv(_s * a, e) for a, e in ((6, 3), (7, 10))], 0.0013, 0.022, 0.0),                          # складка над носом
    ]
SCAR = [dirv(a, e) for a, e in ((-20, 18), (-28, 8), (-35, -4), (-41, -16))]
WARTS = [(dirv(58, -34), 0.0038), (dirv(-54, -40), 0.0034), (dirv(10, -66), 0.0028), (dirv(-66, -10), 0.003),
         (dirv(34, -50), 0.0026)]


def face_detail(d, p, col):
    for pts, depth, w, rid in FACE_LINES:
        dist = pl_dist(d, pts)
        if dist > w * 4:
            continue
        p = p - d * depth * math.exp(-(dist / w) ** 2)
        if rid:
            p = p + d * rid * math.exp(-((dist - w * 1.7) / w) ** 2)
        col = col * (1 - 0.18 * math.exp(-(dist / w) ** 2))
    dist = pl_dist(d, SCAR)
    if dist < 0.1:
        sc = math.exp(-(dist / 0.024) ** 2)
        p = p - d * 0.0018 * sc + d * 0.0016 * math.exp(-((dist - 0.03) / 0.014) ** 2)
        col = col * (1 - 0.7 * sc) + np.array(lin("#a08c7c")) * 0.7 * sc
    for wd, r in WARTS:
        dist = (d - wd).length
        if dist < 0.12:
            b = math.exp(-(dist / (r / 0.09)) ** 2)
            p = p + d * r * 0.9 * b
            col = col * (1 - 0.35 * b) + np.array(lin("#5a5238")) * 0.35 * b
    return p, col


def build_head(mats):
    parts = {}
    verts, faces, cols = _HL
    sk = mesh_obj("Skull", verts, faces, mats["skin_head"])
    ca = sk.data.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    for k, c in enumerate(cols):
        ca.data[k].color = (*c, 1)
    parts["Skull"] = sk

    def surf(d, inset=0.0):
        d = d.normalized()
        return SKC + skull_point(d) - d * inset
    # нос — длинный, острый, вперёд-вниз, кончик чуть загнут книзу; корень между глаз
    nr = front_point(0.0, 0.876, 0.006)
    nose = tube("Nose", [nr, nr + V(0.017, 0, -0.006), nr + V(0.032, 0, -0.015), nr + V(0.043, 0, -0.027),
                         nr + V(0.047, 0, -0.04)],
                [0.0112, 0.0102, 0.0092, 0.0072, 0.0028], mats["skin_head"], n=40, NA=20, ref_side=V(0, 1, 0),
                bulge=lambda t, th: 0.12 * math.exp(-((t - 0.0) / 0.15) ** 2) * abs(math.sin(th))
                + 0.14 * math.exp(-((t - 0.38) / 0.14) ** 2) * max(0.0, math.cos(th)) ** 2
                + 0.12 * math.exp(-((t - 0.8) / 0.14) ** 2))
    set_col(nose, lambda co: tuple(np.array(lin(C["skin"])) * 1.02))
    parts["Nose"] = nose
    for side in (1, -1):        # крылья носа
        wp = front_point(side * 0.011, 0.865, 0.0)
        wing = tube(f"NoseWing{side}", [wp + V(-0.004, 0, 0.003), wp + V(0.005, -side * 0.001, 0.0),
                                         wp + V(0.01, -side * 0.005, -0.002)], [0.003, 0.0038, 0.002],
                    mats["skin_head"], n=12, NA=10)
        set_col(wing, lambda co: lin(C["skin"]))
        ns = ball(f"Nostril{side}", wp + V(0.009, -side * 0.003, -0.0035), 0.0028, mats["mouth"], (1.4, 0.8, 0.6))
        ns.data.materials.append(mats["mouth"])
    # глаза — жёлтые, зрачок рисует материал по локальной оси Z; злой прищур веками
    for side in (1, -1):
        r = 0.0112
        c = front_point(side * 0.029, 0.879, r * 0.62)
        bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=c, segments=64, ring_count=32)
        e = bpy.context.object
        e.name = f"Eye{side}"
        e.data.materials.append(mats["eye"])
        out = V(0.96, side * 0.22, -0.04).normalized()
        e.rotation_euler = out.to_track_quat("Z", "Y").to_euler()
        for p_ in e.data.polygons:
            p_.use_smooth = True
        parts[f"Eye{side}"] = e
        for lid_up, nrm, h in ((True, V(0.15, -side * 0.38, 1.0), 0.28), (False, V(0.15, side * 0.1, -1.0), 0.62)):
            lo_ = sphere_cap(f"Lid{'U' if lid_up else 'L'}{side}", c, r * 1.13, nrm.normalized(), h, mats["skin_head"])
            so = lo_.modifiers.new("Thick", "SOLIDIFY")
            so.thickness = 0.002
            set_col(lo_, lambda co: tuple(np.array(lin(C["skin2"])) * 1.0))
    # зубы: мелкие, острые, плотно по оскалу (или только клыки-бивни у стража)
    teeth = []
    if CFG.get("teeth") == "tusks":
        for side in (1, -1):
            y = side * 0.024
            base = front_point(y, mouth_z(y) - 0.004, 0.003)
            teeth.append(cone(f"Tusk{side}", base, base + V(0.006, side * 0.002, 0.017), 0.0045, mats["tooth"], NA=10, n=8,
                              bend=V(0.002, 0, 0)))
    for row, sgn in ((("U", 1), ("L", -1)) if CFG.get("teeth", "grin") == "grin" else ()):
        n = 18
        for k in range(n):
            y = -0.039 + 0.078 * k / (n - 1) + RNG.uniform(-0.0008, 0.0008)
            zm = mouth_z(y) + sgn * 0.0026
            base = front_point(y, zm, 0.004)
            ln = (0.0082 + 0.003 * RNG.random()) * (1.3 if abs(abs(y) - 0.017) < 0.003 else 1.0) * (1 - 3.5 * abs(y))
            tip = base + V(0.003, RNG.uniform(-0.0012, 0.0012), -sgn * ln)
            teeth.append(cone(f"Tooth{row}{k}", base, tip, 0.0033, mats["tooth"], NA=8, n=6))
    parts["teeth"] = teeth
    # уши по листу: толстый треугольный лист, широкое основание, в стороны и назад, кончик чуть вверх;
    # сверху завёрнутый валик, у корня глубокая чаша, внутри светлее и теплее
    for side in (1, -1):
        root = surf(V(-0.18, side * 0.97, -0.62), 0.006)
        ax = V(-0.58, side * 0.8, 0.12).normalized()
        upv = V(0, 0, 1) - ax * ax.z
        upv.normalize()
        nrm = ax.cross(upv) * side
        tq = math.radians(28)                      # внутренняя сторона уха смотрит вперёд-вверх
        upv, nrm = upv * math.cos(tq) - nrm * math.sin(tq), nrm * math.cos(tq) + upv * math.sin(tq)
        L = 0.18
        NUe, NVe = 64, 30
        warm = np.array(lin("#a89f7f"))
        skin_e = np.array(lin(C["skin"]))
        vs, fs, cl = [], [], []

        def hw(u):
            return 0.023 * (1 - u) ** 0.85 * (1 + 0.22 * math.sin(math.pi * u ** 0.8)) + 0.0012

        for i in range(NUe + 1):
            u = i / NUe
            for j in range(NVe + 1):
                v = -1 + 2 * j / NVe
                w_ = hw(u)
                cup = (-0.013 * math.exp(-((u - 0.14) / 0.13) ** 2) - 0.006 * (1 - u)) * (1 - v * v)
                anti = 0.003 * math.exp(-((v - 0.15) / 0.16) ** 2) * smooth(0.18, 0.32, u) * smooth(0.75, 0.45, u)
                rim = 0.005 * smooth(0.55, 1.0, v) * (1 - u) ** 0.5
                lift = 0.004 * math.sin(math.pi * u) + 0.014 * u ** 2.2           # край выгнут, кончик вверх
                p = root + ax * (u * L) + upv * (v * w_ + lift) + nrm * (cup + anti + rim)
                p += nrm * 0.001 * noise.noise(V(u * 10, v * 4, side))
                vs.append(p)
                inner = smooth(0.9, 0.2, abs(v)) * smooth(0.9, 0.05, u)
                c = skin_e * (1 - 0.65 * inner) + warm * 0.65 * inner
                c = c * (1 - 0.18 * smooth(0.75, 1.0, v))
                vein = math.exp(-((v + 0.1 - 0.25 * math.sin(u * 8)) / 0.04) ** 2) * smooth(0.6, 0.15, u)
                cl.append(c * (1 - 0.12 * vein))
        for i in range(NUe):
            for j in range(NVe):
                a_ = i * (NVe + 1) + j
                fs.append((a_, a_ + 1, a_ + NVe + 2, a_ + NVe + 1))
        ear = mesh_obj(f"Ear{side}", vs, fs, mats["ear"])
        ca = ear.data.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
        for k, c in enumerate(cl):
            ca.data[k].color = (*c, 1)
        so = ear.modifiers.new("Thick", "SOLIDIFY")
        so.thickness = 0.0055
        so.offset = -1.0
        # завёрнутый валик по верхнему краю
        hel = [root + ax * (u * L) + upv * (0.93 * hw(u) + 0.004 * math.sin(math.pi * u) + 0.014 * u ** 2.2) + nrm * 0.0035
               for u in (0.03, 0.2, 0.4, 0.6, 0.8, 0.95)]
        ho = tube(f"EarRim{side}", hel, [0.0042, 0.0045, 0.0038, 0.003, 0.002, 0.0008], mats["ear"], n=40, NA=10)
        set_col(ho, lambda co: tuple(skin_e * 0.92))
        trag = ball(f"Tragus{side}", root + ax * 0.012 - upv * 0.006 + nrm * 0.004, 0.0055, mats["ear"], (1, 1, 1))
        trag.data.materials.append(mats["ear"])
        set_col(trag, lambda co: tuple(skin_e))
        parts[f"Ear{side}"] = ear
    # волосы — тёмная шапка под котелком сзади и с боков, рваные пряди
    if CFG.get("hair", "messy") != "messy":
        return parts
    hc = np.array(lin(C["hair"]))
    NAh, NZh = 64, 18
    vs, fs, cl = [], [], []
    a0, a1 = math.radians(74), math.radians(286)
    for k in range(NZh + 1):
        t = k / NZh
        for j in range(NAh + 1):
            az = a0 + (a1 - a0) * j / NAh
            back = 0.5 - 0.5 * math.cos(az)                 # 0 спереди, 1 сзади
            el_top = 0.45
            el_bot = -0.12 - 0.5 * back - 0.25 * jag(az * 2.2, 7.7, 13, 0.5)
            el = el_top + (el_bot - el_top) * t
            d = V(math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el))
            p = SKC + skull_point(d) + d * (0.006 + 0.012 * (1 - t) * smooth(0.0, 0.5, el) + 0.01 * t * t)
            p.z -= 0.0 * t
            vs.append(p)
            cl.append(hc * (0.8 + 0.4 * noise.noise(V(az * 9, t * 3, 0.3))))
    for k in range(NZh):
        for j in range(NAh):
            a_ = k * (NAh + 1) + j
            fs.append((a_, a_ + 1, a_ + NAh + 2, a_ + NAh + 1))
    hm = mesh_obj("HairCap", vs, fs, mats["hair_c"], recalc=False)
    ca = hm.data.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    for k, c in enumerate(cl):
        ca.data[k].color = (*c, 1)
    so = hm.modifiers.new("Thick", "SOLIDIFY")
    so.thickness = 0.003
    hair = [hm]
    hrng = random.Random(5)
    for k in range(150):                      # редкие спутанные пряди: у висков короткие, сзади до шеи
        temple = k < 7
        az = math.radians(hrng.uniform(52, 76) * hrng.choice((1, -1))) if temple else hrng.uniform(math.radians(78), math.radians(282))
        back = 0.5 - 0.5 * math.cos(az)
        el = hrng.uniform(0.0, 0.32) if not temple else hrng.uniform(0.1, 0.3)
        d = V(math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el))
        r0 = SKC + skull_point(d) + d * 0.005
        ln = ((0.025 if temple else 0.045) + 0.05 * back) * hrng.uniform(0.6, 1.4)
        outw = V(d.x, d.y, 0).normalized()
        tang = V(-outw.y, outw.x, 0)
        pts = [r0]
        for i in range(1, 6):
            u = i / 5
            pts.append(r0 + outw * (0.006 + 0.014 * u * (0.6 + back)) + tang * (0.006 * math.sin(u * 5 + k)
                       + hrng.uniform(-0.004, 0.004)) + V(0, 0, -ln * u))
        hair.append(tube(f"Hair{k}", pts, [0.0022, 0.002, 0.0017, 0.0013, 0.0009, 0.0004], mats["hair"], n=16, NA=5))
    parts["hair"] = hair
    return parts


# ---------------------------------------------------------------- котелок
def build_pot(mats):
    out = []
    c0 = SKC + V(-0.022, 0, 0.004)        # низ котелка — по лбу, над бровями, наклонён назад
    tilt = Matrix.Rotation(math.radians(-9), 4, "Y")
    global POT_FRAME
    POT_FRAME = (c0, tilt)
    H_, NA = 0.104, 128
    verts, faces, cols = [], [], []
    rings = 30
    scr = np.array(lin("#8c8b8a"))
    dk = np.array(lin("#3b2a20"))
    DENTS = [(0.6, 0.55, 0.007), (2.4, 0.3, 0.006), (4.1, 0.7, 0.008), (5.3, 0.4, 0.005)]
    rust = np.array(lin(C["rust"]))
    metal = np.array(lin(C["pot"]))
    for k in range(rings + 1):
        t = k / rings
        r = 0.1 - 0.018 * t - 0.007 * smooth(0.82, 1.0, t) ** 2
        for j in range(NA):
            a = 2 * math.pi * j / NA
            p = V(r * math.cos(a), r * math.sin(a), t * H_)
            dent = 0.004 * noise.noise(V(math.cos(a) * 3, math.sin(a) * 3, t * 3) + V(2, 7, 1))
            for da, dt, dd in DENTS:
                dent -= dd * math.exp(-(((a - da + math.pi) % (2 * math.pi) - math.pi) / 0.22) ** 2 - ((t - dt) / 0.18) ** 2)
            p += V(math.cos(a), math.sin(a), 0) * dent
            verts.append(c0 + tilt @ p)
            rm = 0.85 * smooth(0.2, 0.62, noise.noise(V(math.cos(a) * 4, math.sin(a) * 4, t * 5) + V(9, 1, 3))
                               + 0.35 * noise.noise(V(math.cos(a) * 18, math.sin(a) * 18, t * 20)) + 0.35 * smooth(0.8, 1.0, 1 - t))
            drip = smooth(0.55, 0.8, noise.noise(V(math.cos(a) * 40, math.sin(a) * 40, 0.3))) * smooth(0.5, 0.0, t)
            rm = max(rm, 0.7 * drip)
            c = metal * (0.85 + 0.25 * noise.noise(V(math.cos(a) * 9, math.sin(a) * 9, t * 9)))
            sc = smooth(0.985, 0.999, abs(math.sin(a * 31 + t * 3 + 1.5 * noise.noise(V(a * 0.5, t * 2, 1)))))
            sc *= 0.5 * smooth(0.2, 0.5, noise.noise(V(math.cos(a) * 6, math.sin(a) * 6, t * 4) + V(3, 3, 3)))
            c = c * (1 - sc) + scr * sc
            c = c * (1 - rm) + (rust * (1 - 0.5 * rm) + dk * 0.5 * rm) * rm
            cols.append(c)
    for k in range(rings):
        for j in range(NA):
            a, b = k * NA + j, k * NA + (j + 1) % NA
            faces.append((a, b, b + NA, a + NA))
    # дно (верх) — слегка выпуклое, с вмятиной
    top0 = len(verts)
    for k in range(1, 8):
        t = k / 8
        for j in range(NA):
            a = 2 * math.pi * j / NA
            r = 0.075 * (1 - t)
            p = V(r * math.cos(a), r * math.sin(a), H_ + 0.004 + 0.006 * math.sin(math.pi * 0.5 * t))
            p += V(0, 0, -0.008 * math.exp(-((math.cos(a) * r - 0.03) ** 2 + (math.sin(a) * r + 0.02) ** 2) / 0.0008))
            verts.append(c0 + tilt @ p)
            rm = smooth(0.2, 0.5, noise.noise(V(math.cos(a) * r * 30, math.sin(a) * r * 30, 4)))
            cols.append(metal * (1 - rm) + rust * rm)
    for k in range(7):
        base = top0 + (k - 1) * NA if k > 0 else rings * NA
        for j in range(NA):
            a, b = base + j, base + (j + 1) % NA
            a2, b2 = top0 + k * NA + j, top0 + k * NA + (j + 1) % NA
            faces.append((a, b, b2, a2))
    verts.append(c0 + tilt @ V(0, 0, H_ + 0.008))
    cols.append(metal)
    ci = len(verts) - 1
    last = top0 + 6 * NA
    faces += [(last + j, last + (j + 1) % NA, ci) for j in range(NA)]
    pot = mesh_obj("Pot", verts, faces, mats["pot"])
    ca = pot.data.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    for k, c in enumerate(cols):
        ca.data[k].color = (*c, 1)
    so = pot.modifiers.new("Thick", "SOLIDIFY")
    so.thickness = 0.004
    out.append(pot)
    # закатанный край
    rim = [c0 + tilt @ V(0.1015 * math.cos(2 * math.pi * j / 48), 0.1015 * math.sin(2 * math.pi * j / 48), 0.001) for j in range(49)]
    rr = tube("PotRim", rim, [0.0022] * 3, mats["pot_plain"], n=128, NA=8, cap0=False, cap1=False)
    out.append(rr)
    # ручки-ушки по бокам у верха
    for side in (1, -1):
        cpt = c0 + tilt @ V(0.0, side * 0.087, H_ * 0.72)
        pts = [cpt + V(-0.016, 0, 0), cpt + V(-0.017, side * 0.013, 0.002), cpt + V(-0.009, side * 0.026, 0.004),
               cpt + V(0.009, side * 0.026, 0.004), cpt + V(0.017, side * 0.013, 0.002), cpt + V(0.016, 0, 0)]
        out.append(tube(f"PotHandle{side}", pts, [0.0034] * 3, mats["pot_plain"], n=30, NA=10))
        for dx in (-0.016, 0.016):
            rv = ball(f"Rivet{side}{dx}", cpt + V(dx, side * 0.002, 0), 0.0042, mats["pot_plain"], (1, 0.6, 1))
            rv.data.materials.append(mats["pot_plain"])
            out.append(rv)
    # ремешок под подбородком — по щеке, с пряжкой
    def onface(az, el, off=0.005):
        az, el = math.radians(az), math.radians(el)
        d = V(math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el))
        return SKC + skull_point(d) + d * off
    for side in (1, -1):
        pts = [onface(side * 82, 10, 0.014), onface(side * 78, -8), onface(side * 68, -30), onface(side * 50, -48),
               onface(side * 26, -60), onface(side * 2, -66)]
        out.append(tube(f"Strap{side}", pts, [0.0034] * 6, mats["strap"], n=30, NA=8, ref_side=V(0, 0, 1),
                        bulge=lambda t, th: 0.8 * abs(math.cos(th))))
    bk = onface(68, -30, 0.009)
    bpy.ops.mesh.primitive_torus_add(major_radius=0.007, minor_radius=0.0016, location=bk)
    bko = bpy.context.object
    bko.name = "Buckle"
    bko.rotation_euler = (0, math.radians(90), math.radians(66))
    bko.data.materials.append(mats["pot_plain"])
    out.append(bko)
    return out


# ---------------------------------------------------------------- одежда
def jag(th, seed, n=13, amp=0.03):
    """Рваный край: лоскуты разной ширины и длины, острые концы."""
    x = th / (2 * math.pi) * n + 0.45 * noise.noise(V(th * 1.3, seed, 0.5))
    i = math.floor(x)
    u = x - i
    ln = 0.25 + 0.75 * (0.5 + 0.5 * noise.noise(V(i * 1.71, seed, 2.3)))
    shape = min(1.0, (1 - abs(u - 0.5) * 2) * 2.2)
    shape = shape ** (0.5 + 1.2 * (0.5 + 0.5 * noise.noise(V(i * 0.9, seed, 7.1))))
    shape = shape * (0.85 + 0.15 * math.sin(x * 17.0))
    return amp * ln * shape


def garment(name, z_top, hem_base, table, mat, colfn, seed, NA=72, NZ=40, amp=0.035, jn=13, neck_v=0.0,
            holes=0.0, fold_a=0.045, amp_front=0.0):
    """Одежда вокруг оси тела: table — (z, полуширина, полутолщина, сдвиг x); низ рваный, вырез, складки, дыры.
    Возвращает (объект, вершины, NA, NZ) — сетку для бахромы."""
    verts, faces, cols, ts = [], [], [], []
    tab = [(r[0], (r[1], r[2], r[3])) for r in sorted(table)]
    for k in range(NZ + 1):
        t = k / NZ
        for j in range(NA):
            th = 2 * math.pi * j / NA
            hem = hem_base - jag(th, seed, jn, amp * (1 + amp_front * max(0.0, math.cos(th)) ** 2))
            zt = z_top - neck_v * max(0.0, math.cos(th)) ** 6
            z = zt + (hem - zt) * t
            w, h, sx = interp(tab, z)
            s_, c_ = math.sin(th), math.cos(th)
            x0 = AX(z)
            grow = smooth(z_top - 0.04, hem_base, z)
            fold = 1 + (fold_a * math.sin(th * 7 + seed + 2.5 * noise.noise(V(th, seed, 1)))
                        + fold_a * 0.5 * math.sin(th * 13 + z * 30)) * grow
            p = V(x0 + sx + h * c_ * fold, w * s_ * fold, z)
            p += V(c_, s_, 0) * 0.002 * noise.noise(V(th * 3, z * 30, seed))
            verts.append(p)
            cols.append(colfn(th, z, t, hem))
            ts.append(t)
    for k in range(NZ):
        for j in range(NA):
            a, b = k * NA + j, k * NA + (j + 1) % NA
            faces.append((a, b, b + NA, a + NA))
    o = mesh_obj(name, verts, faces, mat, recalc=False)
    ca = o.data.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    for k, c in enumerate(cols):
        ca.data[k].color = (*c, 1)
    if holes:
        bm = bmesh.new()
        bm.from_mesh(o.data)
        dead = []
        for f in bm.faces:
            c = f.calc_center_median()
            tt = sum(ts[v.index] for v in f.verts) / len(f.verts)
            if 0.16 < tt < 0.9 and noise.noise(c * 17 + V(seed, seed * 2, 0)) + 0.3 * noise.noise(c * 70) > holes:
                dead.append(f)
        bmesh.ops.delete(bm, geom=dead, context="FACES_ONLY")
        bm.to_mesh(o.data)
        bm.free()
    so = o.modifiers.new("Thick", "SOLIDIFY")
    so.thickness = 0.004
    so.offset = 1.0
    return o, verts, NA, NZ


def fringe(name, grid, mat, colfn, seed, count, trange, lrange, wrange, out_k=0.25):
    """Бахрома и лохмотья: узкие рваные ленты, свисающие с поверхности одежды."""
    _, verts, NA, NZ = grid
    rng = random.Random(seed)
    vs, fs, cl = [], [], []
    for _ in range(count):
        j = rng.randrange(NA)
        k = rng.randint(int(trange[0] * NZ), int(trange[1] * NZ))
        p0 = verts[k * NA + j]
        th = 2 * math.pi * j / NA
        n = V(p0.x - AX(p0.z), p0.y, 0)
        n = n.normalized() if n.length > 1e-6 else V(1, 0, 0)
        tang = V(-n.y, n.x, 0)
        L = rng.uniform(*lrange)
        W = rng.uniform(*wrange)
        dr = (V(0, 0, -1) + n * out_k).normalized()
        sw = rng.uniform(-0.3, 0.3)
        col = np.array(colfn(th, p0.z, k / NZ, p0.z)) * rng.uniform(0.75, 1.1)
        base = len(vs)
        SEG = 6
        for i in range(SEG + 1):
            u = i / SEG
            c = p0 + dr * L * u + n * (0.0025 + 0.005 * u * u) + tang * (sw * L * u * u)
            ww = W * (1 - 0.85 * u ** 1.3) * (1 + 0.25 * math.sin(u * 9 + seed))
            vs += [c - tang * ww / 2, c + tang * ww / 2]
            cl += [col * (1 - 0.3 * u), col * (1 - 0.3 * u)]
        for i in range(SEG):
            a = base + 2 * i
            fs.append((a, a + 1, a + 3, a + 2))
    o = mesh_obj(name, vs, fs, mat, recalc=False)
    ca = o.data.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    for k, c in enumerate(cl):
        ca.data[k].color = (*c, 1)
    so = o.modifiers.new("Thick", "SOLIDIFY")
    so.thickness = 0.0015
    return o


def rope(name, path, r, mat, closed=False, twist=110.0):
    """Кручёная верёвка: три пряди по спирали вокруг пути."""
    cs = catmull(path, max(24, int(sum((b - a).length for a, b in zip(path, path[1:])) * 900)))
    fr = frames_along(cs, V(0, 0, 1))
    L = 0.0
    strands = []
    acc = [0.0]
    for a, b in zip(cs, cs[1:]):
        acc.append(acc[-1] + (b - a).length)
    for k in range(3):
        pts = []
        for i, c in enumerate(cs):
            side, up = fr[i]
            ph = acc[i] * twist + k * 2 * math.pi / 3
            pts.append(c + (side * math.cos(ph) + up * math.sin(ph)) * r * 0.55)
        strands.append(pts)
    objs = []
    for k, pts in enumerate(strands):
        n = len(pts)
        vs, fs = [], []
        NA = 8
        frs = frames_along(pts, V(0, 0, 1))
        for i, c in enumerate(pts):
            sd, up = frs[i]
            for j in range(NA):
                th = 2 * math.pi * j / NA
                vs.append(c + (sd * math.cos(th) + up * math.sin(th)) * r * 0.55)
        for i in range(n - 1):
            for j in range(NA):
                a_, b_ = i * NA + j, i * NA + (j + 1) % NA
                fs.append((a_, b_, b_ + NA, a_ + NA))
        objs.append(mesh_obj(f"{name}_s{k}", vs, fs, mat))
    return join(objs, name)


def AX(z):
    return interp([(p[1], p[0]) for _, p in SPINE], z)


def build_clothes(mats, style=None):
    st = dict(shirt=("#46444b", "#3a393f"), apron=("#74665a", "#5e5247"), mantle=("#7d6e60", "#62564b"),
              mantle2=("#857565", "#6a5d51"), strap=True, mantle_on=True, shirt_hem=0.335, apron_hem=0.425)
    st.update(style or {})
    out = []

    def cloth_col(c1, c2, seed):
        c1, c2 = np.array(lin(c1)), np.array(lin(c2))

        def f(th, z, t, hem):
            m = smooth(-0.25, 0.35, noise.noise(V(math.cos(th) * 2.5, math.sin(th) * 2.5, z * 9 + seed)))
            c = c1 * (1 - m) + c2 * m
            c = c * (0.8 + 0.25 * noise.noise(V(th * 6, z * 35, seed)))
            c = c * (1 - 0.15 * smooth(0.6, 0.0, noise.noise(V(th * 3, z * 14, seed + 5)) + 0.6))   # пятна грязи
            return c * (1 - 0.35 * smooth(0.8, 1.0, t))
        return f
    # рубаха — тёмно-серая, по телу, без рукавов, до колен, рваная, с дырами
    tun = [(0.775, 0.066, 0.046, 0.032), (0.745, 0.124, 0.06, 0.012), (0.70, 0.12, 0.066, 0.002), (0.635, 0.104, 0.068, 0.006),
           (0.58, 0.082, 0.06, 0.01), (0.545, 0.078, 0.058, 0.01), (0.48, 0.094, 0.064, 0.004), (0.42, 0.116, 0.076, 0.006),
           (0.34, 0.134, 0.088, 0.01), (0.24, 0.146, 0.096, 0.014)]
    inner = [(z, w + 0.004, h + 0.004, sx) for z, w, h, sx in tun]
    c_shirt = cloth_col(*st["shirt"], 1)
    g = garment("Shirt", 0.775, st["shirt_hem"], inner, mats["cloth"], c_shirt, 1.3, NA=110, NZ=56, amp=0.085, jn=11, neck_v=0.085,
                holes=0.52)
    out += [g[0], fringe("ShirtFringe", g, mats["cloth"], c_shirt, 21, 24, (0.97, 1.0), (0.025, 0.07), (0.012, 0.022), 0.06),
            fringe("ShirtThreads", g, mats["cloth"], c_shirt, 22, 170, (0.98, 1.0), (0.008, 0.03), (0.0016, 0.0035), 0.05)]
    # бурый передник-лохмотья от пояса: длинные острые полосы
    apr = [(0.555, 0.09, 0.068, 0.01), (0.48, 0.106, 0.076, 0.004), (0.4, 0.128, 0.088, 0.006), (0.3, 0.148, 0.1, 0.01),
           (0.2, 0.154, 0.104, 0.012)]
    c_apr = cloth_col(*st["apron"], 7)
    g = garment("Apron", 0.555, st["apron_hem"], apr, mats["cloth"], c_apr, 2.9, NA=110, NZ=40, amp=0.17, jn=6, holes=0.47,
                fold_a=0.05)
    out += [g[0], fringe("ApronFringe", g, mats["cloth"], c_apr, 33, 22, (0.95, 1.0), (0.03, 0.09), (0.014, 0.026), 0.06),
            fringe("ApronThreads", g, mats["cloth"], c_apr, 34, 160, (0.98, 1.0), (0.008, 0.03), (0.0016, 0.0035), 0.05)]
    # бурые лохмотья на плечах: открыты спереди, длинные рваные концы на грудь, спину и плечи
    if st["mantle_on"]:
        man = [(0.795, 0.05, 0.042, 0.034), (0.77, 0.12, 0.062, 0.01), (0.735, 0.158, 0.068, 0.0), (0.69, 0.168, 0.072, -0.004),
               (0.62, 0.172, 0.075, -0.006), (0.54, 0.17, 0.077, -0.008)]
        c_m1 = cloth_col(*st["mantle"], 4)
        g = garment("Mantle", 0.795, 0.665, man, mats["cloth"], c_m1, 4.1, NA=120, NZ=34, amp=0.13, jn=9, fold_a=0.035,
                    neck_v=0.075, holes=0.5, amp_front=0.6)
        out += [g[0], fringe("MantleShag", g, mats["cloth"], c_m1, 44, 55, (0.5, 1.0), (0.03, 0.08), (0.016, 0.03), 0.1),
                fringe("MantleThreads", g, mats["cloth"], c_m1, 45, 220, (0.96, 1.0), (0.008, 0.028), (0.0016, 0.0035), 0.08)]
        man2 = [(z - 0.012, w + 0.007, h + 0.007, sx) for z, w, h, sx in man]
        c_m2 = cloth_col(*st["mantle2"], 9)
        g = garment("Mantle2", 0.785, 0.705, man2, mats["cloth"], c_m2, 6.6, NA=120, NZ=28, amp=0.1, jn=11, fold_a=0.035,
                    neck_v=0.075, holes=0.55)
        out += [g[0], fringe("MantleShag2", g, mats["cloth"], c_m2, 55, 30, (0.7, 1.0), (0.03, 0.07), (0.014, 0.026), 0.1)]
    if st.get("cloak"):                       # длинный многослойный плащ шамана до земли
        clk = [(0.8, 0.08, 0.06, 0.02), (0.75, 0.165, 0.08, 0.0), (0.6, 0.17, 0.092, -0.01), (0.4, 0.155, 0.1, -0.005),
               (0.2, 0.16, 0.108, 0.0), (0.04, 0.17, 0.115, 0.0)]
        c_cl = cloth_col("#6a5d4f", "#564b40", 12)
        g = garment("Cloak", 0.8, 0.14, clk, mats["cloth"], c_cl, 8.8, NA=130, NZ=70, amp=0.13, jn=15, fold_a=0.06,
                    neck_v=0.42, holes=0.55)
        out += [g[0], fringe("CloakShag", g, mats["cloth"], c_cl, 81, 110, (0.3, 1.0), (0.05, 0.14), (0.016, 0.032), 0.05)]
        clk2 = [(z - 0.01, w + 0.012, h + 0.012, sx) for z, w, h, sx in clk[:4]]
        c_c2 = cloth_col("#76685a", "#5f544a", 13)
        g = garment("Cloak2", 0.79, 0.42, clk2, mats["cloth"], c_c2, 9.9, NA=130, NZ=40, amp=0.14, jn=13, fold_a=0.05,
                    neck_v=0.4)
        out += [g[0], fringe("Cloak2Shag", g, mats["cloth"], c_c2, 82, 80, (0.3, 1.0), (0.04, 0.12), (0.016, 0.03), 0.05)]
    if st.get("shag"):                        # тяжёлая мохнатая накидка стража
        g = garment("Pelt", 0.8, 0.56, [(0.8, 0.07, 0.05, 0.03), (0.75, 0.19, 0.088, 0.0), (0.66, 0.2, 0.095, -0.01),
                                         (0.55, 0.2, 0.1, -0.012)], mats["fur"], cloth_col("#6e5d4a", "#584a3a", 21), 7.7,
                    NA=130, NZ=36, amp=0.09, jn=19, neck_v=0.12)
        out += [g[0], fringe("PeltShag", g, mats["fur"], cloth_col("#6e5d4a", "#584a3a", 21), 83, int(220 * st["shag"]),
                             (0.0, 1.0), (0.02, 0.06), (0.006, 0.014), 0.3)]
    # верёвочный пояс в два оборота, узел спереди, длинные концы
    zb = 0.548
    ax = AX(zb)
    ring = [V(ax + 0.01 + 0.074 * math.cos(2 * math.pi * j / 40), 0.094 * math.sin(2 * math.pi * j / 40),
              zb + 0.006 * math.sin(4 * math.pi * j / 40)) for j in range(41)]
    out.append(rope("Belt", ring, 0.0085, mats["rope"], closed=True))
    ring2 = [p_ + V(0.002, 0, -0.017) for p_ in ring]
    out.append(rope("Belt2", ring2, 0.008, mats["rope"], closed=True))
    kn = V(ax + 0.088, -0.016, zb - 0.009)
    # большой узел: обмотка и две петли, длинные концы с растрёпанными кистями
    wrap = [kn + V(0.006 * math.cos(2 * math.pi * j / 16) + 0.004, 0.014 * math.sin(2 * math.pi * j / 16), 0.012 * math.cos(2 * math.pi * j / 16 + 1))
            for j in range(17)]
    out.append(rope("BeltKnot", wrap, 0.0075, mats["rope"], closed=True))
    for s_, dy in enumerate((-1, 1)):
        lp = [kn + V(0.006, 0, 0.004), kn + V(0.016, dy * 0.022, 0.016), kn + V(0.014, dy * 0.04, -0.002),
              kn + V(0.01, dy * 0.024, -0.014), kn + V(0.006, 0, -0.006)]
        out.append(rope(f"BeltLoop{s_}", lp, 0.0068, mats["rope"]))
    for s_, (dy, ln) in enumerate(((-0.012, 0.17), (0.01, 0.14))):
        pts = [kn + V(0.004, 0, -0.004), kn + V(0.01, dy, -ln * 0.4), kn + V(0.012, dy * 1.3, -ln * 0.75), kn + V(0.011, dy * 1.5, -ln)]
        out.append(rope(f"BeltEnd{s_}", pts, 0.0066, mats["rope"]))
        tip = pts[-1]
        for q in range(6):
            a_ = q / 6 * 2 * math.pi
            out.append(tube(f"BeltTuft{s_}{q}", [tip, tip + V(0.004 * math.cos(a_), 0.004 * math.sin(a_), -0.018 - 0.006 * (q % 2))],
                            [0.0016, 0.0007], mats["rope"], n=6, NA=5))
    if st["strap"]:
        # ремень через грудь: с левого плеча к правому бедру
        pts = [V(0.03, 0.105, 0.782), V(0.074, 0.065, 0.72), V(0.084, 0.0, 0.648), V(0.08, -0.05, 0.592), V(0.054, -0.092, 0.548)]
        out.append(tube("ChestStrap", pts, [0.0055] * 5, mats["strap_flat"], n=40, NA=8, ref_side=V(1, 0, 0),
                        bulge=lambda t, th: 1.1 * abs(math.sin(th))))
        bk = V(0.088, 0.03, 0.676)
        bpy.ops.mesh.primitive_torus_add(major_radius=0.009, minor_radius=0.0022, location=bk)
        bo = bpy.context.object
        bo.name = "StrapBuckle"
        bo.rotation_euler = (0, math.radians(90), math.radians(35))
        bo.scale = (1.0, 1.4, 1.0)
        bo.data.materials.append(mats["pot_plain"])
        out.append(bo)
        sk = V(0.086, -0.04, 0.596)                 # узел с хвостиками на ремне
        out.append(ball("StrapKnot", sk, 0.008, mats["strap_flat"], (0.8, 1.2, 1.0)))
        for q, dd in enumerate((V(0.006, -0.008, -0.04), V(0.008, 0.004, -0.032))):
            out.append(tube(f"StrapTail{q}", [sk, sk + dd * 0.5 + V(0.003, 0, 0), sk + dd], [0.0042, 0.0038, 0.003],
                            mats["strap_flat"], n=12, NA=8, ref_side=V(1, 0, 0), bulge=lambda t, th: 0.9 * abs(math.sin(th))))
    rope_c = np.array(lin(C["rope"]))
    for o in out:
        if not o.data.color_attributes.get("Col"):
            if o.name.startswith("Belt"):
                set_col(o, lambda co: tuple(rope_c * (0.8 + 0.3 * noise.noise(co * 200))))
            else:
                set_col(o, lambda co: lin(C["strap"]))
    return out


# ---------------------------------------------------------------- дубина
def build_club(mats):
    """Сучковатая дубина: ствол с изгибом, наплывы, обрубки сучьев — одной сеткой; кора полосами, рукоять залощена."""
    F, ax = GRIP_F[-1]                     # хват в правой руке
    top = F - ax * 0.058
    bot = F + ax * 0.37
    side = ax.cross(V(0, 0, 1)).normalized()
    up = ax.cross(side)
    pts = [top, F, F + ax * 0.1 + side * 0.003, F + ax * 0.2 - side * 0.004, F + ax * 0.29 + up * 0.004, bot]
    crng = random.Random(3)
    parts = [tube("Club", pts, [0.014, 0.015, 0.019, 0.03, 0.043, 0.036], mats["wood"], n=70, NA=22,
                  bulge=lambda t, th: 0.16 * smooth(0.4, 1.0, t) * math.sin(th * 3 + t * 11) + 0.12 * noise.noise(V(t * 9, th, 1)))]
    for k in range(22):
        t = crng.uniform(0.44, 0.97)
        a = crng.uniform(0, 2 * math.pi)
        c = top + (bot - top) * t
        rr = 0.016 + 0.03 * smooth(0.3, 0.85, t)
        dv = side * math.cos(a) + up * math.sin(a)
        if k % 5 == 0:                 # обрубок сучка
            parts.append(tube(f"ClubStub{k}", [c + dv * rr * 0.5, c + dv * (rr + 0.012) + ax * 0.004],
                              [0.008, 0.007], mats["wood"], n=6, NA=10))
        else:
            parts.append(ball(f"ClubKnot{k}", c + dv * rr * 0.72, 0.008 + 0.01 * crng.random() * smooth(0.3, 0.8, t) + 0.003, mats["wood"]))
    club = join(parts, "Club")
    remesh(club, 0.0026, smooth_iter=3, factor=0.5)
    club.data.materials.clear()
    club.data.materials.append(mats["wood"])
    wd, dkw, light = np.array(lin(C["wood"])), np.array(lin("#2a1f18")), np.array(lin("#6e5a46"))

    def ccol(co):
        q = co - top
        along = q.dot(ax)
        ang = math.atan2(q.dot(up), q.dot(side))
        bark = 0.5 + 0.5 * noise.noise(V(math.cos(ang) * 6, math.sin(ang) * 6, along * 40))
        c = wd * (0.75 + 0.45 * bark)
        c = c * (1 - 0.4 * smooth(0.55, 0.8, bark)) + dkw * 0.4 * smooth(0.55, 0.8, bark)
        worn = smooth(0.12, 0.04, abs(along - 0.06))
        return tuple(c * (1 - 0.5 * worn) + light * 0.5 * worn)
    set_col(club, ccol)
    return [club]


# ---------------------------------------------------------------- сборка
EYE_COLS = dict(yellow=("#6b5d2a", "#8a7426", "#5a3e0c", "#d8a81f", "#f0cc48", "#c9861a", "#0c0805"),
                green=("#3b5a2a", "#4e7a2a", "#24400c", "#9ad84a", "#c8f06a", "#6ab02a", "#0c0805"),
                white=("#b8b4a8", "#c8c4b8", "#a8a498", "#dcd8cc", "#e8e4d8", "#d0ccc0", "#bdb9ad"),
                black=("#050505", "#080808", "#050505", "#0c0c0c", "#121212", "#0a0a0a", "#000000"))


def mat_eye():
    ec = EYE_COLS[CFG.get("eye", "yellow")]
    m = bpy.data.materials.new("Eye")
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nm = nt.nodes.new("ShaderNodeVectorMath")
    nm.operation = "NORMALIZE"
    sp = nt.nodes.new("ShaderNodeSeparateXYZ")
    cr = nt.nodes.new("ShaderNodeValToRGB")
    els = cr.color_ramp.elements
    els[0].position, els[0].color = 0.0, srgb(ec[0])
    els[1].position, els[1].color = 0.6, srgb(ec[1])
    for pos, col in ((0.66, ec[2]), (0.69, ec[3]), (0.86, ec[4]), (0.95, ec[5]), (0.958, ec[6]),
                     (1.0, ec[6])):
        e_ = els.new(pos)
        e_.color = srgb(col)
    nt.links.new(tc.outputs["Object"], nm.inputs[0])
    nt.links.new(nm.outputs["Vector"], sp.inputs[0])
    nt.links.new(sp.outputs["Z"], cr.inputs["Fac"])
    nt.links.new(cr.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.08
    b.inputs["Specular IOR Level"].default_value = 0.5
    b.inputs["Coat Weight"].default_value = 1.0
    return m


def skin_col(o):
    base, dark = np.array(lin(C["skin"])), np.array(lin(C["skin2"]))

    def f(co):
        n1 = noise.noise(co * 18)
        c = base * (0.86 + 0.2 * n1)
        m = smooth(0.1, 0.5, noise.noise(co * 5 + V(3, 3, 3)))
        c = c * (1 - 0.3 * m) + dark * 0.3 * m
        sp = smooth(0.3, 0.55, noise.noise(co * 55 + V(1, 7, 2)))          # мелкие пятна
        c = c * (1 - 0.22 * sp) + np.array(lin("#5d5a3e")) * 0.12 * sp
        return tuple(c)
    set_col(o, f)


# ---------------------------------------------------------------- поза: сутулость (изгиб корпуса), руки за плечом
ARM_PFX = ("Arm", "Delt", "Bicep", "Tricep", "Olec", "EpiO", "EpiI", "Brach", "Flex", "Ext", "Ulna", "Tend", "Vein",
           "Palm", "Thumb", "Knuckle", "KnuckleT", "Finger", "Nail", "NailT", "GThumb")
PZ0, PZ1 = 0.46, 0.8


def arm_side(name):
    for pf in ARM_PFX:
        for sd in (-1, 1):
            if name.startswith(pf + str(sd)) and not (sd == 1 and name.startswith(pf + "1") and False):
                return sd
    return 0


def bend(p):
    A = CFG.get("hunch", 0.0)
    if A == 0 or p.z <= PZ0:
        return p.copy()
    th = A * smooth(PZ0, PZ1, p.z)
    dx, dz = p.x, p.z - PZ0
    return V(dx * math.cos(th) + dz * math.sin(th), p.y, PZ0 - dx * math.sin(th) + dz * math.cos(th))


def headf(p):
    A = CFG.get("hunch", 0.0)
    q = bend(p)
    if A == 0:
        return q
    n1 = bend(HEAD0)
    a = -CFG.get("head_k", 0.7) * A
    d = q - n1
    return n1 + V(d.x * math.cos(a) + d.z * math.sin(a), d.y, -d.x * math.sin(a) + d.z * math.cos(a))


def armf(side):
    S = arm_pts(side)[0]
    t = bend(S) - S
    return lambda p: p + t


def deform(o, f):
    if o.type != "MESH":
        return
    M = o.matrix_world.copy()
    if M == Matrix.Identity(4):
        for v in o.data.vertices:
            v.co = f(v.co)
    else:
        Mi = M.inverted()
        for v in o.data.vertices:
            v.co = Mi @ f(M @ v.co)


def new_objs(before):
    return [o for o in bpy.context.scene.objects if o.name not in before]


# ---------------------------------------------------------------- касты: уборы, одежда, вещи
def build_hood(mats, cols=("#6f6356", "#5a5046"), tip=True, cape=False):
    """Тряпичный капюшон: облегает голову, открыт лицом, сзади спускается на шею; уши сквозь прорези."""
    c1, c2 = np.array(lin(cols[0])), np.array(lin(cols[1]))
    NA, NZ = 96, 40
    vs, fs, cl = [], [], []
    for k in range(NZ + 1):
        t = k / NZ
        for j in range(NA + 1):
            az = -math.pi + 2 * math.pi * j / NA
            aa = abs(az)
            el_bot = interp([(0.0, 0.32), (0.75, 0.22), (1.25, -0.45), (2.0, -0.95), (math.pi, -1.08)], aa)
            el_bot -= 0.5 * jag(az + math.pi, 3.3, 15, 0.35) * smooth(0.9, 1.4, aa)
            el = 1.45 + (el_bot - 1.45) * t
            d = V(math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el))
            p = SKC + skull_point(d) + d * (0.009 + 0.004 * t + 0.003 * noise.noise(d * 9))
            back = smooth(0.8, 2.6, aa)
            p += V(-0.012, 0, -0.03) * smooth(-0.3, -1.0, el) * back
            p += V(0, 0, 0.004) * math.sin(az * 7 + t * 9) * smooth(0.2, 0.9, t)
            vs.append(p)
            m = smooth(-0.2, 0.3, noise.noise(d * 5 + V(2, 2, 2)))
            c = (c1 * (1 - m) + c2 * m) * (0.85 + 0.25 * noise.noise(d * 30))
            cl.append(c * (1 - 0.3 * smooth(0.85, 1.0, t)) * (1 - 0.25 * smooth(0.25, 0.0, el) * smooth(0.9, 0.5, aa)))
    for k in range(NZ):
        for j in range(NA):
            a_ = k * (NA + 1) + j
            fs.append((a_, a_ + 1, a_ + NA + 2, a_ + NA + 1))
    o = mesh_obj("Hood", vs, fs, mats["cloth"], recalc=False)
    ca = o.data.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    for k, c in enumerate(cl):
        ca.data[k].color = (*c, 1)
    so = o.modifiers.new("Thick", "SOLIDIFY")
    so.thickness = 0.004
    out = [o]
    if tip:                                     # обвисший кончик капюшона сзади
        base = SKC + skull_point(dirv(180, 50)) + dirv(180, 50) * 0.01
        pts = [base, base + V(-0.03, 0, 0.012), base + V(-0.058, 0.006, -0.006), base + V(-0.07, 0.01, -0.03)]
        tt = tube("HoodTip", pts, [0.02, 0.014, 0.008, 0.004], mats["cloth"], n=24, NA=14)
        set_col(tt, lambda co: tuple(c1 * 0.9))
        out.append(tt)
        out.append(ball("HoodKnot", pts[-1] + V(0, 0, -0.004), 0.006, mats["cloth"]))
        set_col(out[-1], lambda co: tuple(c2))
    return out


def build_sack(mats):
    """Огромный мешок за спиной: бугристый, с заплатами, горловина перевязана, из неё торчат бутылки; лямки через плечи."""
    cen = V(-0.155, 0.0, 0.6)
    srng = random.Random(4)
    lumps = [(V(srng.uniform(-1, 1), srng.uniform(-1, 1), srng.uniform(-1, 1)).normalized(), srng.uniform(0.04, 0.1))
             for _ in range(9)]
    NU, NV = 96, 48
    vs, fs, cl = [], [], []
    c1, c2, cp = np.array(lin("#7a6b5a")), np.array(lin("#655748")), np.array(lin("#8a7a62"))
    for j in range(NV + 1):
        ph = math.pi * j / NV
        for i in range(NU):
            th = 2 * math.pi * i / NU
            d = V(math.sin(ph) * math.cos(th), math.sin(ph) * math.sin(th), math.cos(ph))
            rr = V(0.12 * d.x, 0.13 * d.y, 0.165 * d.z)
            bulge = 1 + sum(a * math.exp(-((d - ld).length / 0.5) ** 2) for ld, a in lumps)
            bulge *= 1 + 0.15 * smooth(-0.1, -0.8, d.z)                  # оседает книзу
            bulge *= 1 - 0.55 * smooth(0.75, 0.98, d.z)                  # горловина
            p = cen + rr * bulge
            p += d * (0.004 * math.sin(th * 9 + d.z * 6) + 0.003 * noise.noise(d * 7))
            if d.x > 0.3:
                p.x -= 0.03 * (d.x - 0.3)                                # прижат к спине
            vs.append(p)
            patch = smooth(0.45, 0.5, noise.noise(d * 2.5 + V(5, 1, 1)))
            c = (c1 * (1 - smooth(-0.2, 0.3, noise.noise(d * 4))) + c2 * smooth(-0.2, 0.3, noise.noise(d * 4)))
            c = c * (1 - patch) + cp * patch
            cl.append(c * (0.8 + 0.3 * noise.noise(d * 25)))
    for j in range(NV):
        for i in range(NU):
            a_, b_ = j * NU + i, j * NU + (i + 1) % NU
            fs.append((a_, b_, b_ + NU, a_ + NU))
    sk = mesh_obj("Sack", vs, fs, mats["cloth"])
    ca = sk.data.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    for k, c in enumerate(cl):
        ca.data[k].color = (*c, 1)
    out = [sk]
    top = cen + V(0.0, 0, 0.165 * 0.45 + 0.02)
    neck = [top + V(0.012 * math.cos(2 * math.pi * k / 20), 0.026 * math.sin(2 * math.pi * k / 20), 0.004 * math.sin(4 * math.pi * k / 20))
            for k in range(21)]
    out.append(rope("SackTie", neck, 0.006, mats["rope"], closed=True))
    # горловина-раструб и бутылки
    out.append(tube("SackMouth", [top + V(0, 0, -0.01), top + V(0.0, 0, 0.02), top + V(0, 0, 0.032)], [0.03, 0.036, 0.042],
                    mats["cloth"], n=10, NA=20, cap1=False))
    set_col(out[-1], lambda co: tuple(c2))
    for k, (dx, dy, h, r_) in enumerate(((0.01, 0.012, 0.11, 0.019), (-0.012, -0.016, 0.08, 0.013))):
        b0 = top + V(dx, dy, -0.02)
        bt = tube(f"Bottle{k}", [b0, b0 + V(0, 0, h * 0.6), b0 + V(0.004, 0, h * 0.78), b0 + V(0.006, 0, h)],
                  [r_, r_, r_ * 0.45, r_ * 0.42], mats["glass"], n=20, NA=16)
        out.append(bt)
        out.append(tube(f"Cork{k}", [b0 + V(0.006, 0, h - 0.004), b0 + V(0.007, 0, h + 0.012)], [r_ * 0.45, r_ * 0.4],
                        mats["wood"], n=4, NA=10))
        set_col(out[-1], lambda co: lin("#8a6a48"))
    # лямки: от горловины через плечи на грудь и под мышки к низу мешка
    for side in (1, -1):
        pts = [top + V(0.02, side * 0.03, -0.01), V(-0.02, side * 0.1, 0.8), V(0.05, side * 0.1, 0.77), V(0.075, side * 0.08, 0.7),
               V(0.06, side * 0.115, 0.62), V(-0.03, side * 0.125, 0.56), cen + V(0.06, side * 0.08, -0.12)]
        out.append(rope(f"SackStrap{side}", pts, 0.0055, mats["rope"]))
    rc = np.array(lin(C["rope"]))
    for o in out:
        if not o.data.color_attributes.get("Col"):
            set_col(o, lambda co: tuple(rc * (0.8 + 0.3 * noise.noise(co * 200))))
    return out


def build_knife(mats, side=-1, length=0.085):
    """Нож в кулаке: рукоять обмотана, клинок вверх-вперёд, чуть изогнут."""
    F, ax = GRIP_F[side]
    up = -ax
    h0, h1 = F + ax * 0.034, F - ax * 0.034
    hd = tube("KnifeHandle", [h0, (h0 + h1) / 2, h1], [0.011, 0.0115, 0.011], mats["wood"], n=10, NA=12)
    set_col(hd, lambda co: lin("#4a3a2c"))
    side_v = up.cross(V(0, 1, 0)).normalized()
    if side_v.length < 0.1:
        side_v = V(1, 0, 0)
    vs, fs = [], []
    N = 14
    for i in range(N + 1):
        u = i / N
        c = h1 + up * (u * length) + side_v * (0.012 * u * u)
        w_ = 0.017 * (1 - u ** 1.8) * (0.7 + 0.3 * math.sin(math.pi * min(1, u * 1.4))) + 0.0008
        edge = side_v * w_
        vs += [c - edge * 0.25 + V(0, 0.0022, 0), c + edge, c - edge * 0.25 - V(0, 0.0022, 0)]
    for i in range(N):
        a_ = i * 3
        fs += [(a_, a_ + 1, a_ + 4, a_ + 3), (a_ + 1, a_ + 2, a_ + 5, a_ + 4), (a_ + 2, a_, a_ + 3, a_ + 5)]
    bl = mesh_obj("KnifeBlade", vs, fs, mats["blade"])
    gd = tube("KnifeGuard", [h1 - side_v * 0.016, h1 + side_v * 0.016], [0.004, 0.004], mats["blade"], n=4, NA=8)
    return [hd, bl, gd]


def build_trinkets(mats):
    """Шнурок через грудь с побрякушками: деревянная ложка, кольца, косточки, мешочек."""
    out = []
    pts = [V(0.03, 0.06, 0.785), V(0.07, 0.05, 0.73), V(0.088, 0.0, 0.69), V(0.08, -0.05, 0.705), V(0.04, -0.07, 0.775)]
    out.append(rope("Necklace", pts, 0.0028, mats["rope"]))
    cs = catmull(pts, 30)
    items = [(0.3, "bone"), (0.42, "ring"), (0.52, "spoon"), (0.62, "bone"), (0.72, "ring"), (0.82, "pouch")]
    for k, (u, kind) in enumerate(items):
        c = cs[int(u * 29)] + V(0.006, 0, -0.006)
        if kind == "bone":
            out.append(tube(f"TrBone{k}", [c, c + V(0.004, 0, -0.03)], [0.0035, 0.0035], mats["bone"], n=6, NA=8))
            out.append(ball(f"TrBoneE{k}", c + V(0.004, 0, -0.03), 0.0048, mats["bone"]))
        elif kind == "ring":
            bpy.ops.mesh.primitive_torus_add(major_radius=0.009, minor_radius=0.0022, location=c + V(0.004, 0, -0.01))
            t_ = bpy.context.object
            t_.name = f"TrRing{k}"
            t_.rotation_euler = (0, math.radians(90), 0)
            t_.data.materials.append(mats["pot_plain"])
            out.append(t_)
        elif kind == "spoon":
            out.append(tube(f"TrSpoon{k}", [c, c + V(0.003, 0, -0.045)], [0.0025, 0.003], mats["wood"], n=6, NA=8))
            out.append(ball(f"TrSpoonB{k}", c + V(0.005, 0, -0.06), 0.011, mats["wood"], (0.45, 1.0, 1.4)))
        else:
            out.append(ball(f"TrPouch{k}", c + V(0.006, 0, -0.022), 0.014, mats["leather"], (0.8, 1, 1.1)))
    for o in out:
        if not o.data.color_attributes.get("Col"):
            n = o.name
            col = lin("#cfc3a0") if "Bone" in n else lin("#7a5a3a") if "Spoon" in n else lin("#5a4232") if "Pouch" in n else lin(C["rope"])
            set_col(o, lambda co, col=col: col)
    for o in out:
        if not o.data.materials:
            o.data.materials.append(mats["bone"])
    return out


def build_band(mats):
    """Повязка на лбу (пращник): тряпичная лента вокруг головы, узел сзади, два хвоста."""
    c1 = np.array(lin("#6b5a4a"))
    pts = []
    for k in range(41):
        az = -math.pi + 2 * math.pi * k / 40
        el = 0.2 - 0.12 * smooth(0.0, math.pi, abs(az))
        d = dirv(math.degrees(az), math.degrees(el))
        pts.append(SKC + skull_point(d) + d * 0.004)
    band = tube("Band", pts, [0.0055] * 3, mats["cloth"], n=120, NA=10, ref_side=V(0, 0, 1), cap0=False, cap1=False,
                bulge=lambda t, th: 1.7 * abs(math.cos(th)) * (0.9 + 0.2 * math.sin(t * 40)) - 0.3)
    set_col(band, lambda co: tuple(c1 * (0.8 + 0.3 * noise.noise(co * 80))))
    out = [band]
    kn = SKC + skull_point(dirv(180, 6)) + dirv(180, 6) * 0.01
    out.append(ball("BandKnot", kn, 0.009, mats["cloth"]))
    for q, (dy, ln) in enumerate(((0.012, 0.07), (-0.01, 0.06))):
        tl = tube(f"BandTail{q}", [kn, kn + V(-0.016, dy * 0.5, -ln * 0.4), kn + V(-0.022, dy, -ln)], [0.005, 0.0045, 0.002],
                  mats["cloth"], n=16, NA=8, ref_side=V(0, 1, 0), bulge=lambda t, th: 0.8 * abs(math.sin(th)))
        out.append(tl)
    for o in out[1:]:
        set_col(o, lambda co: tuple(c1 * 0.9))
    return out


def build_helm(mats):
    """Железная шапка стража: купол по черепу до бровей, обод с заклёпками, гребень, подбородочный ремень."""
    iron, rust = np.array(lin("#57565a")), np.array(lin("#6b4127"))
    NA, NZ = 96, 30
    vs, fs, cl = [], [], []
    for k in range(NZ + 1):
        t = k / NZ
        for j in range(NA):
            az = 2 * math.pi * j / NA
            aa = abs(((az + math.pi) % (2 * math.pi)) - math.pi)
            el_bot = interp([(0.0, 0.2), (1.2, 0.02), (math.pi, -0.25)], aa)
            el = 1.5 + (el_bot - 1.5) * t
            d = V(math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el))
            p = SKC + skull_point(d) + d * (0.009 + 0.0015 * noise.noise(d * 6))
            vs.append(p)
            rm = 0.7 * smooth(0.2, 0.6, noise.noise(d * 5 + V(4, 4, 4)) + 0.3 * noise.noise(d * 20))
            cl.append((iron * (0.85 + 0.25 * noise.noise(d * 12))) * (1 - rm) + rust * rm)
    for k in range(NZ):
        for j in range(NA):
            a_, b_ = k * NA + j, k * NA + (j + 1) % NA
            fs.append((a_, b_, b_ + NA, a_ + NA))
    vs.append(SKC + skull_point(V(0, 0, 1)) + V(0, 0, 0.009))
    cl.append(iron)
    top = len(vs) - 1
    fs += [(top, (j + 1) % NA, j) for j in range(NA)]
    o = mesh_obj("Helm", vs, fs, mats["pot"])
    ca = o.data.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    for k, c in enumerate(cl):
        ca.data[k].color = (*c, 1)
    so = o.modifiers.new("Thick", "SOLIDIFY")
    so.thickness = 0.004
    out = [o]
    rim = []
    for j in range(65):
        az = 2 * math.pi * j / 64
        aa = abs(((az + math.pi) % (2 * math.pi)) - math.pi)
        el = interp([(0.0, 0.2), (1.2, 0.02), (math.pi, -0.25)], aa) + 0.02
        d = V(math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el))
        rim.append(SKC + skull_point(d) + d * 0.012)
    out.append(tube("HelmRim", rim, [0.0045] * 3, mats["pot_plain"], n=128, NA=10, cap0=False, cap1=False,
                    bulge=lambda t, th: 0.6 * abs(math.sin(th))))
    for j in range(0, 64, 5):
        out.append(ball(f"HelmRivet{j}", rim[j] + (rim[j] - SKC).normalized() * 0.003, 0.003, mats["pot_plain"]))
    ridge = [SKC + skull_point(dirv(0, e)) + dirv(0, e) * 0.013 for e in (22, 45, 70, 90)]
    ridge += [SKC + skull_point(dirv(180, e)) + dirv(180, e) * 0.013 for e in (70, 40, 0)]
    out.append(tube("HelmRidge", ridge, [0.004, 0.005, 0.005, 0.005, 0.005, 0.004, 0.003], mats["pot_plain"], n=60, NA=10))
    for side in (1, -1):
        pts = [SKC + skull_point(dirv(side * 85, 4)) + dirv(side * 85, 4) * 0.012, front_point(side * 0.05, 0.84, -0.004),
               front_point(side * 0.03, 0.815, -0.004), front_point(0.0, 0.806, -0.004)]
        out.append(tube(f"HelmStrap{side}", pts, [0.003] * 4, mats["strap"], n=24, NA=8, ref_side=V(0, 0, 1),
                        bulge=lambda t, th: 0.9 * abs(math.cos(th))))
        set_col(out[-1], lambda co: lin(C["strap"]))
    return out


def build_hair_style(mats, style):
    """Особые причёски: wild — торчащие космы над повязкой; white — длинные белые пряди с перьями."""
    hrng = random.Random(9)
    out = []
    hc = np.array(lin(C["hair"] if style != "white" else "#cfcbc0"))
    hm = mats["hair"] if style != "white" else mats["hair_w"]
    # скальп целиком
    NAh, NZh = 72, 26
    vs, fs, cl = [], [], []
    for k in range(NZh + 1):
        t = k / NZh
        for j in range(NAh + 1):
            az = -math.pi + 2 * math.pi * j / NAh
            aa = abs(az)
            el_bot = interp([(0.0, 0.32 if style == "white" else 0.26), (1.0, 0.0), (1.6, -0.3), (math.pi, -0.6)], aa)
            el = 1.52 + (el_bot - 1.52) * t
            d = V(math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el))
            p = SKC + skull_point(d) + d * (0.006 + 0.004 * noise.noise(d * 8))
            vs.append(p)
            cl.append(hc * (0.8 + 0.35 * noise.noise(V(az * 9, t * 3, 0.3))))
    for k in range(NZh):
        for j in range(NAh):
            a_ = k * (NAh + 1) + j
            fs.append((a_, a_ + 1, a_ + NAh + 2, a_ + NAh + 1))
    cap = mesh_obj("HairScalp", vs, fs, mats["hair_c"] if style != "white" else mats["hair_cw"], recalc=False)
    ca = cap.data.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    for k, c in enumerate(cl):
        ca.data[k].color = (*c, 1)
    out.append(cap)
    n = 130 if style == "wild" else 220
    for k in range(n):
        az = hrng.uniform(-math.pi, math.pi)
        aa = abs(az)
        if style == "white" and aa < 0.8:
            az = math.copysign(hrng.uniform(0.8, 1.4), az)      # пробор: лицо открыто
            aa = abs(az)
        el = hrng.uniform(0.25 if aa < 1.0 else -0.2, 1.45)
        d = V(math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el))
        r0 = SKC + skull_point(d) + d * 0.005
        outw = V(d.x, d.y, 0)
        outw = outw.normalized() if outw.length > 1e-4 else V(-1, 0, 0)
        tang = V(-outw.y, outw.x, 0)
        pts = [r0]
        if style == "wild":
            ln = hrng.uniform(0.02, 0.045) * (1 + 0.6 * smooth(1.2, 2.8, aa))
            dirn = (d * 0.55 + V(-0.6, 0, 0.05) + V(hrng.uniform(-0.3, 0.3), hrng.uniform(-0.3, 0.3), hrng.uniform(-0.1, 0.2))).normalized()
            for i in range(1, 5):
                u = i / 4
                pts.append(r0 + dirn * ln * u + V(0, 0, -0.012 * u * u) + tang * 0.004 * math.sin(u * 4 + k))
            rad = [0.0032, 0.0028, 0.0022, 0.0014, 0.0004]
        else:
            ln = hrng.uniform(0.12, 0.24) * (0.6 + 0.4 * smooth(0.5, 2.5, aa))
            for i in range(1, 7):
                u = i / 6
                pts.append(r0 + outw * (0.012 + 0.02 * u ** 0.5) + tang * (0.004 * math.sin(u * 5 + k))
                           + V(0, 0, -ln * u) + V(-0.01 * u, 0, 0) * smooth(1.5, 2.8, aa))
            rad = [0.0024, 0.0022, 0.002, 0.0017, 0.0014, 0.001, 0.0004]
        out.append(tube(f"Hair{k}", pts, rad, hm, n=16, NA=5))
    if style == "white":                        # перья в волосах
        for q, (az, el) in enumerate(((60, 40), (75, 20), (-70, 35))):
            base = SKC + skull_point(dirv(az, el)) + dirv(az, el) * 0.008
            out += build_feather(mats, f"HairFeather{q}", base, (dirv(az, el) * 0.6 + V(-0.5, 0, 0.6)).normalized(), 0.07)
    return out


def build_feather(mats, name, base, dirn, ln):
    """Перо: стержень и плоское опахало с зубчатым краем."""
    side = dirn.cross(V(0, 0, 1))
    side = side.normalized() if side.length > 1e-4 else V(0, 1, 0)
    vs, fs, cl = [], [], []
    N = 16
    dk, lt = np.array(lin("#3a342c")), np.array(lin("#bfb3a0"))
    for i in range(N + 1):
        u = i / N
        c = base + dirn * ln * u + V(0, 0, -0.01 * u * u)
        w = 0.011 * math.sin(math.pi * min(1, u * 1.15)) * (0.8 + 0.2 * math.sin(u * 30))
        vs += [c - side * w, c, c + side * w]
        band = 0.5 + 0.5 * math.sin(u * 14)
        cc = lt * (1 - 0.6 * band) + dk * 0.6 * band
        cl += [cc, cc * 0.8, cc]
    for i in range(N):
        a_ = i * 3
        fs += [(a_, a_ + 1, a_ + 4, a_ + 3), (a_ + 1, a_ + 2, a_ + 5, a_ + 4)]
    o = mesh_obj(name, vs, fs, mats["cloth"], recalc=False)
    ca = o.data.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    for k, c in enumerate(cl):
        ca.data[k].color = (*c, 1)
    so = o.modifiers.new("Thick", "SOLIDIFY")
    so.thickness = 0.001
    return [o]


def wraps(mats, name, a, b, r, turns=6, w=0.006, col="#6e5e4c"):
    """Обмотка-бинт по сегменту конечности: спираль плоской ленты."""
    ax_ = (b - a)
    L = ax_.length
    ax_.normalize()
    s1 = ax_.cross(V(0, 0, 1))
    if s1.length < 0.1:
        s1 = ax_.cross(V(1, 0, 0))
    s1.normalize()
    s2 = ax_.cross(s1)
    pts = []
    N = int(turns * 16)
    for i in range(N + 1):
        u = i / N
        ph = 2 * math.pi * turns * u
        pts.append(a + ax_ * (L * u) + (s1 * math.cos(ph) + s2 * math.sin(ph)) * r)
    o = tube(name, pts, [w * 0.5] * 3, mats["cloth"], n=N * 2, NA=6, ref_side=ax_,
             bulge=lambda t, th: 1.4 * abs(math.cos(th)) - 0.3)
    c = np.array(lin(col))
    set_col(o, lambda co: tuple(c * (0.75 + 0.35 * noise.noise(co * 120))))
    return o


def build_wraps(mats, arms=True, legs=False):
    out = []
    if arms:
        for side in (1, -1):
            S, E, W = arm_pts(side)
            a, b = W + (E - W).normalized() * 0.004, W + (E - W).normalized() * 0.065
            o = wraps(mats, f"WrapA{side}", a, b, 0.018 * MUSC, turns=5, w=0.014)
            deform(o, armf(side))
            out.append(o)
    if legs:
        for side in (1, -1):
            K, A = V(LEG[1][0], side * LEG[1][1], LEG[1][2]), V(LEG[2][0], side * LEG[2][1], LEG[2][2])
            out.append(wraps(mats, f"WrapL{side}", A + V(0, 0, -0.02), A + (K - A) * 0.55, 0.026 * MUSC, turns=8, w=0.016))
            out.append(wraps(mats, f"WrapF{side}", A + V(0.045, side * 0.012, -0.03), A + V(0.06, side * 0.014, -0.03), 0.026, turns=1.5,
                             w=0.012))
    return out


def build_sling(mats, side=1):
    """Праща: из кулака свисают два шнура петлёй, внизу кожаный кармашек с камнем."""
    F, ax = GRIP_F[side]
    out = []
    p0 = F + ax * 0.03
    pouch = p0 + V(0.02, 0.0, -0.2)
    for q, dy in enumerate((-0.012, 0.012)):
        pts = [p0, p0 + V(0.006, dy, -0.06), pouch + V(-0.004, dy * 1.6, 0.06), pouch + V(0, dy * 1.6, 0.008)]
        out.append(rope(f"SlingCord{q}", pts, 0.0024, mats["rope"]))
    out.append(ball("SlingPouch", pouch, 0.024, mats["leather"], (0.7, 1.0, 0.5)))
    set_col(out[-1], lambda co: lin("#6a4a36"))
    out.append(ball("SlingStone", pouch + V(0, 0, 0.007), 0.011, mats["stone"]))
    # петля на запястье
    w = arm_pts(side)[2]
    out.append(rope("SlingLoop", [w + V(0.018 * math.cos(a), side * 0.003 + 0.018 * math.sin(a), -0.012) for a in
                                  [2 * math.pi * k / 12 for k in range(13)]], 0.0022, mats["rope"], closed=True))
    return out


def build_stones(mats):
    """Сумка с камнями для пращи — спереди слева на поясе, открытая."""
    c = V(AX(0.5) + 0.085, 0.06, 0.49)
    out = [ball("StoneBag", c, 0.04, mats["leather"], (0.55, 1.0, 0.8))]
    srng = random.Random(2)
    for k in range(7):
        out.append(ball(f"Stone{k}", c + V(srng.uniform(-0.008, 0.012), srng.uniform(-0.025, 0.025), 0.022 + srng.uniform(-0.004, 0.006)),
                        srng.uniform(0.008, 0.012), mats["stone"]))
    out.append(tube("StoneBagStrap", [c + V(-0.01, -0.03, 0.028), V(AX(0.548) + 0.07, 0.02, 0.548), c + V(-0.01, 0.034, 0.026)],
                    [0.003] * 3, mats["strap"], n=12, NA=6))
    for o in out:
        col = lin("#5e4635") if o.name.startswith("StoneBag") else lin("#8a8580")
        set_col(o, lambda co, col=col: tuple(np.array(col) * (0.8 + 0.3 * noise.noise(co * 90))))
    return out


def build_shield(mats, side=1):
    """Круглый щит из досок: железный обод, две полосы, заклёпки; на левом предплечье."""
    S, E, W = arm_pts(side)
    nrm = V(0.93, side * 0.3, 0.1).normalized()
    hd_ = (W - E).normalized()
    cen = W + hd_ * 0.03 + nrm * 0.075 + V(0, 0, -0.04)
    R = 0.2
    u = V(0, 0, 1) - nrm * nrm.z
    u.normalize()
    v = nrm.cross(u)
    wood, dk = np.array(lin("#6a5644")), np.array(lin("#4a3c30"))
    NR, NA = 20, 96
    vs, fs, cl = [], [], []
    for i in range(NR + 1):
        rr = R * i / NR
        for j in range(NA):
            a = 2 * math.pi * j / NA
            x, y = rr * math.cos(a), rr * math.sin(a)
            plank = (y / R + 1) * 3.5
            gap = smooth(0.14, 0.0, abs(plank - round(plank)))
            p = cen + u * x + v * y + nrm * (0.012 * (1 - (rr / R) ** 2) - 0.003 * gap)
            vs.append(p)
            c = wood * (0.8 + 0.3 * noise.noise(V(x * 10, round(plank) * 3.1, x * 40)))
            cl.append(c * (1 - 0.85 * gap) + dk * 0.5 * gap)
    for i in range(NR):
        for j in range(NA):
            a_, b_ = i * NA + j, i * NA + (j + 1) % NA
            fs.append((a_, b_, b_ + NA, a_ + NA))
    o = mesh_obj("Shield", vs, fs, mats["wood"], recalc=False)
    ca = o.data.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    for k, c in enumerate(cl):
        ca.data[k].color = (*c, 1)
    so = o.modifiers.new("Thick", "SOLIDIFY")
    so.thickness = 0.014
    so.offset = 0.0
    out = [o]
    rim = [cen + (u * math.cos(2 * math.pi * k / 64) + v * math.sin(2 * math.pi * k / 64)) * R + nrm * 0.001 for k in range(65)]
    out.append(tube("ShieldRim", rim, [0.008] * 3, mats["pot_plain"], n=128, NA=10, cap0=False, cap1=False))
    for q, yy in enumerate((0.07, -0.07)):
        w_ = math.sqrt(max(0.0, R * R - yy * yy))
        pts = [cen + u * yy - v * w_ + nrm * 0.008, cen + u * yy + nrm * 0.012, cen + u * yy + v * w_ + nrm * 0.008]
        out.append(tube(f"ShieldBand{q}", pts, [0.0055] * 3, mats["pot_plain"], n=30, NA=6, ref_side=nrm,
                        bulge=lambda t, th: 1.3 * abs(math.sin(th)) - 0.4))
        for k in range(-3, 4):
            x = k / 3.5 * w_ * 0.95
            out.append(ball(f"ShieldRivet{q}{k}", cen + u * yy + v * x + nrm * (0.013 * (1 - (x * x + yy * yy) / R / R) + 0.004),
                            0.0042, mats["pot_plain"]))
    for k in range(16):
        a = 2 * math.pi * k / 16
        out.append(ball(f"ShieldRimRivet{k}", cen + (u * math.cos(a) + v * math.sin(a)) * (R - 0.01) + nrm * 0.006,
                        0.0035, mats["pot_plain"]))
    return out


def build_spear(mats, side=-1):
    """Копьё: длинное древко сквозь кулак, обмотки, листовидный железный наконечник, ленты и перья под ним."""
    F, ax = GRIP_F[side]
    up = -ax
    b0 = F + ax * ((F.z - 0.02) / max(ax.dot(V(0, 0, -1)), 0.3))
    t0 = F + up * 0.78
    out = [tube("SpearShaft", [b0, F, t0], [0.0145, 0.015, 0.0135], mats["wood"], n=40, NA=12,
                bulge=lambda t, th: 0.08 * noise.noise(V(t * 20, th, 3)))]
    set_col(out[0], lambda co: tuple(np.array(lin("#5a4636")) * (0.8 + 0.3 * noise.noise(co * 60))))
    head = [t0 - up * 0.01, t0 + up * 0.03, t0 + up * 0.07, t0 + up * 0.11]
    side_v = up.cross(V(1, 0, 0)).normalized()
    vs, fs = [], []
    N = 16
    for i in range(N + 1):
        u = i / N
        c = t0 + up * (u * 0.12)
        w_ = 0.028 * math.sin(math.pi * min(1.0, u * 1.25)) ** 0.8 * (1 - u) ** 0.4 + 0.001
        f_ = V(1, 0, 0) * 0.0035 * (1 - u)
        vs += [c - side_v * w_, c + f_, c + side_v * w_, c - f_]
    for i in range(N):
        a_ = i * 4
        for q in range(4):
            fs.append((a_ + q, a_ + (q + 1) % 4, a_ + 4 + (q + 1) % 4, a_ + 4 + q))
    out.append(mesh_obj("SpearHead", vs, fs, mats["blade"]))
    out.append(tube("SpearSocket", [t0 - up * 0.02, t0 + up * 0.012], [0.009, 0.007], mats["blade"], n=4, NA=10))
    for q, hh in enumerate((0.0, -0.18, -0.62)):
        o = wraps(mats, f"SpearWrap{q}", t0 + up * (hh - 0.035), t0 + up * (hh - 0.005), 0.0125, turns=5, w=0.004, col="#8a7a5c")
        out.append(o)
    for q in range(2):
        out += build_feather(mats, f"SpearFeather{q}", t0 - up * 0.03 + side_v * (0.01 * (q * 2 - 1)),
                             (-up + side_v * (0.4 * (q * 2 - 1))).normalized(), 0.06)
    return out


def build_toothneck(mats):
    pts = [V(0.03, 0.065, 0.785), V(0.072, 0.04, 0.735), V(0.082, 0.0, 0.712), V(0.072, -0.04, 0.735), V(0.03, -0.065, 0.785)]
    out = [rope("ToothCord", pts, 0.0022, mats["rope"])]
    c = V(0.088, 0.0, 0.705)
    out.append(cone("ToothFang", c, c + V(0.006, 0, -0.04), 0.008, mats["bone"], NA=10, n=8, bend=V(0.006, 0, 0)))
    set_col(out[-1], lambda co: lin("#d8ccb0"))
    for q, dy in enumerate((-0.022, 0.022)):
        cc = V(0.084, dy, 0.715)
        out.append(cone(f"ToothSmall{q}", cc, cc + V(0.004, 0, -0.022), 0.005, mats["bone"], NA=8, n=6))
        set_col(out[-1], lambda co: lin("#d8ccb0"))
    return out


def build_needle(mats, side=-1):
    """Костяная игла-нож лазутчика: длинное тонкое костяное лезвие из кулака."""
    F, ax = GRIP_F[side]
    up = -ax
    h0, h1 = F + ax * 0.03, F - ax * 0.032
    out = [tube("NeedleGrip", [h0, h1], [0.0095, 0.0095], mats["leather"], n=6, NA=12)]
    set_col(out[0], lambda co: lin("#3e3026"))
    out.append(cone("NeedleBlade", h1, h1 + up * 0.11, 0.0055, mats["bone"], NA=10, n=10, bend=up.cross(V(0, 1, 0)) * 0.004))
    set_col(out[-1], lambda co: lin("#d4c8a8"))
    return out


def build_staff(mats, side=-1):
    """Посох шамана: кривая палка до земли, сверху птичий череп, ниже малый череп, перья, обмотки."""
    F, ax = GRIP_F[side]
    up = -ax
    b0 = F + ax * ((F.z - 0.015) / max(ax.dot(V(0, 0, -1)), 0.3))
    t0 = F + up * 0.56
    srng = random.Random(6)
    pts = [b0, (b0 + F) / 2 + V(0.006, 0.004, 0), F, F + up * 0.2 + V(-0.008, 0, 0), F + up * 0.38 + V(0.006, 0, 0), t0]
    st = tube("Staff", pts, [0.012, 0.012, 0.0125, 0.012, 0.013, 0.014], mats["wood"], n=60, NA=12,
              bulge=lambda t, th: 0.15 * noise.noise(V(t * 30, th, 7)))
    set_col(st, lambda co: tuple(np.array(lin("#5a4636")) * (0.75 + 0.35 * noise.noise(co * 50))))
    out = [st]
    for k in range(9):
        t = srng.uniform(0.05, 0.95)
        c = b0 + (t0 - b0) * t
        out.append(ball(f"StaffKnot{k}", c + V(srng.uniform(-1, 1), srng.uniform(-1, 1), 0).normalized() * 0.011, 0.006, mats["wood"]))
        set_col(out[-1], lambda co: lin("#4a3a2c"))
    # птичий череп на верхушке, клювом вперёд
    sk = t0 + up * 0.035
    out.append(ball("BirdSkull", sk, 0.028, mats["bone"], (1.25, 0.85, 0.8)))
    out.append(cone("BirdBeak", sk + V(0.03, 0, -0.004), sk + V(0.085, 0, -0.022), 0.012, mats["bone"], NA=10, n=8,
                    bend=V(0.004, 0, 0.006)))
    for q in (1, -1):
        out.append(ball(f"BirdEye{q}", sk + V(0.012, q * 0.018, 0.004), 0.008, mats["mouth"]))
    # малый череп ниже
    s2 = t0 - up * 0.07 + V(0.014, 0, 0)
    out.append(ball("SmallSkull", s2, 0.02, mats["bone"], (1.0, 0.9, 1.1)))
    out.append(ball("SmallJaw", s2 + V(0.008, 0, -0.018), 0.012, mats["bone"], (1.0, 0.9, 0.6)))
    for q in (1, -1):
        out.append(ball(f"SkullEye{q}", s2 + V(0.016, q * 0.008, 0.003), 0.0055, mats["mouth"]))
    for k in range(5):
        a = 2 * math.pi * k / 5 + 0.3
        base = t0 + V(0.012 * math.cos(a), 0.012 * math.sin(a), -0.005)
        out += build_feather(mats, f"StaffFeather{k}", base, V(0.4 * math.cos(a), 0.4 * math.sin(a), -1).normalized(),
                             srng.uniform(0.06, 0.09))
    out.append(wraps(mats, "StaffWrap", t0 - up * 0.03, t0 + up * 0.01, 0.015, turns=5, w=0.004, col="#7a6a50"))
    for o in out:
        if o.name.startswith(("BirdSkull", "BirdBeak", "SmallSkull", "SmallJaw")):
            set_col(o, lambda co: tuple(np.array(lin("#d6cbb0")) * (0.85 + 0.2 * noise.noise(co * 90))))
    return out


def build_boneneck(mats):
    pts = [V(0.03, 0.07, 0.785), V(0.074, 0.045, 0.72), V(0.088, 0.0, 0.69), V(0.074, -0.045, 0.72), V(0.03, -0.07, 0.785)]
    out = [rope("BoneCord", pts, 0.0024, mats["rope"])]
    cs = catmull(pts, 40)
    for k in range(9):
        c = cs[5 + k * 3] + V(0.004, 0, -0.004)
        ln = 0.03 + 0.012 * (k % 3)
        out.append(tube(f"NBone{k}", [c, c + V(0.004, 0, -ln)], [0.0032, 0.0032], mats["bone"], n=6, NA=8))
        out.append(ball(f"NBoneE{k}", c + V(0.004, 0, -ln), 0.0045, mats["bone"], (1.3, 1, 0.8)))
    for o in out[1:]:
        set_col(o, lambda co: lin("#d4c8aa"))
    return out


def build_pouches(mats, n=2):
    out = []
    for k, (dy, dz) in enumerate(((-0.07, 0.505), (0.075, 0.5), (-0.02, 0.495))[:n]):
        c = V(AX(0.5) + 0.075 - 0.02 * abs(dy) / 0.07, dy, dz)
        out.append(ball(f"Pouch{k}", c, 0.022, mats["leather"], (0.6, 0.9, 1.15)))
        out.append(ball(f"PouchFlap{k}", c + V(0.004, 0, 0.016), 0.016, mats["leather"], (0.5, 1.0, 0.45)))
        for o in out[-2:]:
            set_col(o, lambda co: tuple(np.array(lin("#5a4232")) * (0.8 + 0.3 * noise.noise(co * 80))))
    return out


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mats = dict(
        skin=mat_attr("Skin", rough=0.66, spec=0.25, sss=0.05, sss_scale=0.006, bump_scale=140, bump=0.25),
        skin_head=mat_attr("SkinHead", rough=0.68, spec=0.24, sss=0.05, sss_scale=0.006, bump_scale=160, bump=0.22),
        ear=mat_attr("Ear", rough=0.55, spec=0.35, sss=0.04, sss_scale=0.004, bump_scale=160, bump=0.3),
        eye=mat_eye(),
        tooth=mat_plain("Tooth", "#d9cba0", 0.4, 0.4),
        mouth=mat_plain("Mouth", "#140806", 0.7, 0.2),
        claw=mat_plain("Claw", "#1e1915", 0.4, 0.45, 0.2),
        hair=mat_plain("Hair", C["hair"], 0.6, 0.3),
        hair_c=mat_attr("HairC", rough=0.65, spec=0.3, bump_scale=600, bump=0.5, bump_kind="wave"),
        pot=mat_attr("Pot", rough=0.62, spec=0.4, metal=0.45, bump_scale=60, bump=0.35),
        pot_plain=mat_plain("PotRim", "#4a4a4d", 0.5, 0.45, metal=0.6),
        strap=mat_plain("Strap", C["strap"], 0.6, 0.3),
        strap_flat=mat_attr("StrapF", rough=0.6, spec=0.3, bump=0),
        cloth=mat_attr("Cloth", rough=0.92, spec=0.2, bump_scale=500, bump=0.3),
        fur=mat_attr("Fur", rough=0.95, spec=0.15, bump_scale=700, bump=0.4),
        rope=mat_attr("Rope", rough=0.85, spec=0.2, bump_scale=300, bump=0.5, bump_kind="wave"),
        wood=mat_attr("Wood", rough=0.75, spec=0.25, bump_scale=90, bump=0.4, bump_kind="wave"),
        glass=mat_plain("Glass", "#4a3018", 0.15, 0.6, coat=0.6),
        blade=mat_plain("Blade", "#8c8a86", 0.35, 0.5, metal=0.7),
        bone=mat_attr("Bone", rough=0.6, spec=0.3, bump_scale=200, bump=0.2),
        leather=mat_attr("Leather", rough=0.7, spec=0.3, bump_scale=300, bump=0.25),
        stone=mat_plain("Stone", "#7a7670", 0.8, 0.2),
        hair_w=mat_plain("HairW", "#cfcbc0", 0.55, 0.35),
        hair_cw=mat_attr("HairCW", rough=0.6, spec=0.3, bump_scale=600, bump=0.5, bump_kind="wave"),
    )
    parts, cs, secs = body_sources(mats["skin"])
    loose = []
    for side in (1, -1):
        hs = hand(side, mats["skin"], mats["claw"])
        parts += [o for o in hs if o.name.startswith(("Palm", "Thumb", "Knuckle"))]
        for o in hs:
            if o.name.startswith(("Finger", "GThumb")):
                skin_col(o)
            if not o.name.startswith(("Palm", "Thumb", "Knuckle")):
                loose.append(o)
    # поза до сшивки: корпус гнётся вперёд, руки переезжают за плечом
    for o in parts + loose:
        sd = arm_side(o.name)
        deform(o, armf(sd) if sd else bend)
    body = join(parts, "Body")
    remesh(body, 0.0034, smooth_iter=9, factor=0.5)
    skin_col(body)
    # бородавки на руках и ногах
    wr = random.Random(8)
    me = body.data
    cand = [v for v in me.vertices if (abs(v.co.y) > 0.13 and 0.38 < v.co.z < 0.72) or (v.co.z < 0.3 and abs(v.co.y) > 0.05)]
    for k in range(26):
        v = cand[wr.randrange(len(cand))]
        rr = wr.uniform(0.0022, 0.0042)
        wb = ball(f"Wart{k}", v.co + v.normal * rr * 0.3, rr, mats["skin"])
        wb.data.materials.append(mats["skin"])
        set_col(wb, lambda co: tuple(np.array(lin(C["skin2"])) * 0.9))
    before = {o.name for o in bpy.context.scene.objects}
    build_head(mats)
    hg = CFG.get("head", "pot")
    if hg == "pot":
        pot = build_pot(mats)
        # уши не должны входить под котелок выше края: прижимаем к краю снизу
        c0, tilt = POT_FRAME
        ti = tilt.inverted()
        for o in bpy.context.scene.objects:
            if o.type == "MESH" and o.name.startswith(("Ear", "Tragus")):
                for v in o.data.vertices:
                    q = ti @ (o.matrix_world @ v.co - c0)
                    if q.z > -0.0045 and math.hypot(q.x, q.y) < 0.108:
                        q.z = -0.0045 - 0.002 * smooth(0.108, 0.09, math.hypot(q.x, q.y))
                        v.co = o.matrix_world.inverted() @ (c0 + tilt @ q)
        for o in pot:
            if not o.data.color_attributes.get("Col"):
                set_col(o, lambda co: lin(C["strap"]))
    elif hg == "hood":
        build_hood(mats, **CFG.get("hood_kw", {}))
    elif hg == "band":
        build_band(mats)
    elif hg == "helm":
        build_helm(mats)
    if CFG.get("hair") in ("wild", "white"):
        build_hair_style(mats, CFG["hair"])
    for o in new_objs(before):
        deform(o, headf)
    before = {o.name for o in bpy.context.scene.objects}
    build_clothes(mats, CFG.get("style"))
    props = CFG.get("props", ["club"])
    if "sack" in props:
        build_sack(mats)
    if "trinkets" in props:
        build_trinkets(mats)
    if "stones" in props:
        build_stones(mats)
    if "toothneck" in props:
        build_toothneck(mats)
    if "boneneck" in props:
        build_boneneck(mats)
    if "pouches" in props:
        build_pouches(mats, 2)
    for o in new_objs(before):
        deform(o, bend)
    before = {o.name for o in bpy.context.scene.objects}
    if "club" in props:
        build_club(mats)
    if "knife" in props:
        build_knife(mats, -1)
    if "spear" in props:
        build_spear(mats, -1)
    if "needle" in props:
        build_needle(mats, -1)
    if "staff" in props:
        build_staff(mats, -1)
    for o in new_objs(before):
        deform(o, armf(-1))
    before = {o.name for o in bpy.context.scene.objects}
    if "sling" in props:
        build_sling(mats, 1)
    if "shield" in props:
        build_shield(mats, 1)
    for o in new_objs(before):
        deform(o, armf(1))
    if "wraps_arm" in props or "wraps_leg" in props:
        build_wraps(mats, "wraps_arm" in props, "wraps_leg" in props)
    # когти на пальцах ног
    for k, (tip, d, r0) in enumerate(TOES):
        cone(f"ToeClaw{k}", tip - d * 0.005, tip + d * 0.02 + V(0, 0, -0.009), r0 * 0.68, mats["claw"], NA=8, n=6,
             bend=V(0, 0, 0.002))
    S = CFG.get("scale", 1.0)
    if S != 1.0:
        for o in bpy.context.scene.objects:
            deform(o, lambda p: p * S)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, f"gob_{CASTE}_geo.blend"))
    print(f"[gob] {CASTE}: geometry saved, polys {sum(len(o.data.polygons) for o in bpy.context.scene.objects if o.type == 'MESH')}")


if __name__ == "__main__":
    main()
