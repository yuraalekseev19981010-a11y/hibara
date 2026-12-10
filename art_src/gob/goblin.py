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
    "hunter": dict(scale=0.88, hunch=0.34, head_k=0.75, knee=0.055, head="wolfhood", hair="messy",
                   props=["fangneck", "ropecoil", "cknife", "baton"], grip={-1: (0.35, 0.05), 1: (0.6, 0.0)},
                   style=dict(strap=False, mantle_on=False, apron=("#6b5b4a", "#584a3d"), shirt=("#3f3c3c", "#343131"))),
    "doped": dict(scale=0.92, hunch=0.46, head_k=0.6, knee=0.08, teeth="open", eye="black", hair="mane_long", head=None, eye_r=0.019,
                  wraps_fit=True,
                  mouth=(0.84, 4.0, 0.04), colors=dict(skin="#8a7c64", skin2="#6a5e4a"),
                  props=["xstraps", "drool", "wraps_leg", "claws"],
                  arms={-1: ((-0.04, 0.2, 0.56), (0.13, 0.21, 0.5)), 1: ((-0.03, 0.21, 0.55), (0.11, 0.24, 0.47))},
                  style=dict(strap=False, mantle_on=False, shirt_on=False, apron=("#6b5d4e", "#55483c"), apron_hem=0.33)),
    "orcbase": dict(orc=True, teeth="tusks", eye="orange", hair=None, head=None, mouth=(0.846, -4.0, 0.046), tusk_s=2.7,
                    tusk_y=0.03, ear_L=0.08, ear_ax=(-0.8, 0.5, 0.34), nose_k=0.6, nose_w=1.5, eye_r=0.0142, lid_lo=0.44, eye_glow=1.8,
                    colors=dict(skin="#84816d", skin2="#605d4e", hair="#141210")),
    "hob": dict(scale=1.5, musc=2.05, torso=1.6, shoulder=0.055, hunch=0.14, head_k=0.6, head_drop=0.016, knee=0.03, orc=True,
                teeth="tusks", mouth=(0.846, -4.0, 0.046), hair="mane", head=None, hand_s=1.55, fist_s=1.5,
                colors=dict(skin="#6e6d55", skin2="#4f4e3d", hair="#1e1a16"), props=["club_spiked", "orc_gear", "boots"],
                grip={-1: (0.9, 0.06)}, arms={-1: ((-0.03, 0.215, 0.55), (0.035, 0.225, 0.42))},
                style=dict(strap=False, mantle_on=False, rope_belt=False, shirt=("#4a4038", "#3e3530"), apron=("#5c4838", "#4a3a2e"),
                           shirt_hem=0.36, apron_hem=0.4)),
    "chief": dict(scale=1.7, musc=2.25, torso=1.7, shoulder=0.065, hunch=0.04, head_k=0.5, head_drop=0.014, knee=0.02, orc=True,
                  teeth="tusks", mouth=(0.846, -4.0, 0.046), hair="mane_long", head="crown", hand_s=1.6, fist_s=1.55,
                  colors=dict(skin="#686852", skin2="#4b4a3a", hair="#1c1814"),
                  props=["club_spiked", "orc_gear", "boots", "lamellar", "bearcloak"],
                  grip={-1: (0.9, 0.06)}, arms={-1: ((-0.03, 0.225, 0.55), (0.035, 0.235, 0.42))},
                  style=dict(strap=False, mantle_on=False, rope_belt=False, shirt=("#463c35", "#3a322c"), apron=("#58463a", "#46382e"),
                             shirt_hem=0.36, apron_hem=0.4)),
    "rider": dict(scale=0.86, hunch=0.24, head_k=0.75, knee=0.03, head="hood", hair=None, rider=True, wraps_fit=True,
                  hood_kw=dict(cols=("#6e5646", "#58463a"), tip=False, cape=False),
                  props=["rspear", "pouches", "wraps_leg", "wraps_arm", "wolf"],
                  colors=dict(skin="#7c7a5a", skin2="#5a583f"),
                  style=dict(strap=True, mantle_on=False, shag=1.2, shirt=("#3e3b38", "#33302e"), apron=("#5e4c3c", "#4c3e32"),
                             shirt_hem=0.42, apron_hem=0.44)),
    "torch": dict(scale=0.95, hunch=0.16, head_k=0.6, knee=0.03, hair=None, burn=True, head=None, wraps_fit=True,
                  colors=dict(skin="#93705f", skin2="#6a4a3c"), props=["torch", "gourds", "wraps_leg", "wraps_arm"],
                  arms={-1: ((0.0, 0.2, 0.56), (0.07, 0.2, 0.71))}, grip={-1: (0.15, 0.0)}, hand_dir={-1: True},
                  style=dict(strap=True, mantle_on=False, apron=("#6a5c4d", "#54483c"), shirt=("#3e3a38", "#33302e"),
                             shirt_hem=0.42)),
}
CFG = CASTES.get(CASTE, CASTES["war"])
MUSC = CFG.get("musc", 1.0)
TSW = CFG.get("torso", 1.0)
TSD = 1 + (TSW - 1) * 0.8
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


HAND_S = CFG.get("hand_s", 1.2) if "CFG" in globals() else 1.2
ARM_OUT = {-1: (0.02, 0.022)} if CASTE == "war" else {}      # правая рука с дубиной висит чуть в стороне
GRIP = CFG.get("grip", {-1: (0.5, 0.04)} if CASTE == "war" else {})                      # кулак на рукояти: наклон рукояти (вперёд, наружу)
GRIP_F = {}
HAND_DIR = CFG.get("hand_dir", {})


def ik_elbow(S, W, L1, L2, pole):
    d = W - S
    D = min(d.length, L1 + L2 - 1e-4)
    dn = d.normalized()
    a = (L1 * L1 - L2 * L2 + D * D) / (2 * D)
    h = math.sqrt(max(L1 * L1 - a * a, 0.0))
    pv = pole - dn * pole.dot(dn)
    pv.normalize()
    return S + dn * a + pv * h


if CFG.get("rider"):
    # наездник: обе руки на одном древке копья (правая ниже у бедра, левая выше перед грудью)
    WT = {-1: V(0.105, -0.095, 0.5), 1: V(0.2, -0.035, 0.6)}
    POLE = {-1: V(-0.3, -1.0, -0.6), 1: V(0.1, 1.0, -0.7)}
    Fs = {}
    for sd_ in (-1, 1):
        S_ = V(ARM[0][0], sd_ * ARM[0][1], ARM[0][2])
        E_ = ik_elbow(S_, WT[sd_], 0.175, 0.16, POLE[sd_])
        W_ = WT[sd_]
        ARM_POSE[sd_] = ((E_.x, E_.y * sd_, E_.z), (W_.x, W_.y * sd_, W_.z))
        hd_ = (W_ - E_).normalized()
        Fs[sd_] = W_ + hd_ * 0.06 + V(0, -sd_, 0) * 0.022 + V(0, 0, -0.012)
        HAND_DIR[sd_] = True
    SPEAR_AX = (Fs[-1] - Fs[1]).normalized()
    for sd_ in (-1, 1):
        GRIP[sd_] = (SPEAR_AX.x / -SPEAR_AX.z, sd_ * SPEAR_AX.y / -SPEAR_AX.z)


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
    FS = CFG.get("fist_s", 1.0)
    if FS != 1.0:
        for o in out:
            for v in o.data.vertices:
                v.co = w + (v.co - w) * FS
        GRIP_F[side] = (w + (F - w) * FS, ax)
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
if CFG.get("orc"):       # широкая морда, тяжёлая квадратная челюсть
    HEAD_TAB = [(0.958, 0.04, 0.085, 0.022, 2.0), (0.95, 0.016, 0.106, 0.046, 2.0), (0.938, 0.004, 0.12, 0.058, 2.2),
                (0.92, -0.002, 0.132, 0.064, 2.4), (0.905, -0.004, 0.142, 0.066, 2.6), (0.892, -0.004, 0.152, 0.068, 2.8),
                (0.878, -0.002, 0.148, 0.069, 2.8), (0.865, 0.002, 0.148, 0.073, 2.7), (0.85, 0.008, 0.153, 0.074, 2.7),
                (0.838, 0.02, 0.154, 0.072, 2.7), (0.826, 0.04, 0.153, 0.066, 2.6), (0.815, 0.07, 0.151, 0.055, 2.4),
                (0.807, 0.1, 0.147, 0.038, 2.1), (0.802, 0.12, 0.141, 0.016, 1.8)]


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
        sw = 0.0028 if CFG.get("teeth") != "open" else 0.0085 * (1 - (ay / MOUTH_W) ** 2) + 0.002
        slit = math.exp(-((z - zm + (0.004 if CFG.get("teeth") == "open" else 0)) / sw) ** 2) * smooth(MOUTH_W, MOUTH_W - 0.01, ay)
        d -= (0.0065 if CFG.get("teeth") != "open" else 0.014) * slit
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
    NK = CFG.get("nose_k", 0.55) if CFG.get("orc") else 1.0
    NW = CFG.get("nose_w", 1.0)
    nose = tube("Nose", [nr, nr + V(0.017, 0, -0.006) * NK, nr + V(0.032, 0, -0.015) * NK, nr + V(0.043, 0, -0.027) * NK,
                         nr + V(0.047, 0, -0.04) * NK],
                [0.0112 * NW, 0.0102 * NW, 0.0092 * NW, 0.0072 * NW, 0.0028 * NW], mats["skin_head"], n=40, NA=20, ref_side=V(0, 1, 0),
                bulge=lambda t, th: 0.12 * math.exp(-((t - 0.0) / 0.15) ** 2) * abs(math.sin(th))
                + 0.14 * math.exp(-((t - 0.38) / 0.14) ** 2) * max(0.0, math.cos(th)) ** 2
                + 0.12 * math.exp(-((t - 0.8) / 0.14) ** 2))
    set_col(nose, lambda co: tuple(np.array(lin(C["skin"])) * 1.02))
    parts["Nose"] = nose
    for side in (1, -1):        # крылья носа
        wp = front_point(side * 0.011 * (1 + (NW - 1) * 0.6), 0.865, 0.0)
        wing = tube(f"NoseWing{side}", [wp + V(-0.004, 0, 0.003), wp + V(0.005, -side * 0.001, 0.0),
                                         wp + V(0.01, -side * 0.005, -0.002)], [0.003, 0.0038, 0.002],
                    mats["skin_head"], n=12, NA=10)
        set_col(wing, lambda co: lin(C["skin"]))
        ns = ball(f"Nostril{side}", wp + V(0.009, -side * 0.003, -0.0035), 0.0028, mats["mouth"], (1.4, 0.8, 0.6))
        ns.data.materials.append(mats["mouth"])
    # глаза — жёлтые, зрачок рисует материал по локальной оси Z; злой прищур веками
    for side in (1, -1):
        r = CFG.get("eye_r", 0.0112)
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
        for lid_up, nrm, h in ((True, V(0.15, -side * 0.38, 1.0), 0.28), (False, V(0.15, side * 0.1, -1.0), CFG.get("lid_lo", 0.62))):
            lo_ = sphere_cap(f"Lid{'U' if lid_up else 'L'}{side}", c, r * 1.13, nrm.normalized(), h, mats["skin_head"])
            so = lo_.modifiers.new("Thick", "SOLIDIFY")
            so.thickness = 0.002
            set_col(lo_, lambda co: tuple(np.array(lin(C["skin2"])) * 1.0))
    # зубы: мелкие, острые, плотно по оскалу (или только клыки-бивни у стража)
    teeth = []
    if CFG.get("teeth") == "tusks":
        for side in (1, -1):
            y = side * CFG.get("tusk_y", 0.024)
            base = front_point(y, mouth_z(y) - 0.004, 0.003)
            TK = CFG.get("tusk_s", 1.6) if CFG.get("orc") else 1.0
            teeth.append(cone(f"Tusk{side}", base, base + V(0.006, side * 0.004, 0.017) * TK, 0.0045 * TK, mats["tooth"], NA=10, n=8,
                              bend=V(0.002, 0, 0) * TK))
    for row, sgn in ((("U", 1), ("L", -1)) if CFG.get("teeth", "grin") in ("grin", "open") else ()):
        n = 18
        for k in range(n):
            y = -0.039 + 0.078 * k / (n - 1) + RNG.uniform(-0.0008, 0.0008)
            zm = mouth_z(y) + sgn * (0.0026 if CFG.get("teeth") != "open" else (0.006 if sgn > 0 else 0.013) * (1 - (y / 0.04) ** 2) + 0.002)
            base = front_point(y, zm, 0.004)
            ln = (0.0082 + 0.003 * RNG.random()) * (1.3 if abs(abs(y) - 0.017) < 0.003 else 1.0) * (1 - 3.5 * abs(y))
            tip = base + V(0.003, RNG.uniform(-0.0012, 0.0012), -sgn * ln)
            teeth.append(cone(f"Tooth{row}{k}", base, tip, 0.0033, mats["tooth"], NA=8, n=6))
    parts["teeth"] = teeth
    # уши по листу: толстый треугольный лист, широкое основание, в стороны и назад, кончик чуть вверх;
    # сверху завёрнутый валик, у корня глубокая чаша, внутри светлее и теплее
    for side in (1, -1):
        root = surf(V(-0.18, side * 0.97, -0.62), 0.006)
        ea = CFG.get("ear_ax", (-0.58, 0.8, 0.12))
        ax = V(ea[0], side * ea[1], ea[2]).normalized()
        upv = V(0, 0, 1) - ax * ax.z
        upv.normalize()
        nrm = ax.cross(upv) * side
        tq = math.radians(28)                      # внутренняя сторона уха смотрит вперёд-вверх
        upv, nrm = upv * math.cos(tq) - nrm * math.sin(tq), nrm * math.cos(tq) + upv * math.sin(tq)
        L = CFG.get("ear_L", 0.13) if CFG.get("orc") else 0.18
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
            holes=0.0, fold_a=0.045, amp_front=0.0, arc=None):
    """Одежда вокруг оси тела: table — (z, полуширина, полутолщина, сдвиг x); низ рваный, вырез, складки, дыры.
    Возвращает (объект, вершины, NA, NZ) — сетку для бахромы."""
    verts, faces, cols, ts = [], [], [], []
    tab = [(r[0], (r[1], r[2], r[3])) for r in sorted(table)]
    for k in range(NZ + 1):
        t = k / NZ
        for j in range(NA):
            th = 2 * math.pi * j / NA
            if arc:                                   # открытый спереди плащ: края расходятся книзу
                op = arc[0] + (arc[1] - arc[0]) * t ** 0.7
                th = op + (2 * math.pi - 2 * op) * j / (NA - 1)
            hem = hem_base - jag(th, seed, jn, amp * (1 + amp_front * max(0.0, math.cos(th)) ** 2))
            zt = z_top - neck_v * max(0.0, math.cos(th)) ** 6
            z = zt + (hem - zt) * t
            w, h, sx = interp(tab, z)
            w, h = w * TSW, h * TSD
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
        for j in range(NA - (1 if arc else 0)):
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
    if st.get("shirt_on", True):
        g = garment("Shirt", 0.775, st["shirt_hem"], inner, mats["cloth"], c_shirt, 1.3, NA=110, NZ=56, amp=0.085, jn=11,
                    neck_v=0.085, holes=0.52)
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
    if not st.get("rope_belt", True):
        for o in out:
            if not o.data.color_attributes.get("Col"):
                set_col(o, lambda co: lin(C["strap"]))
        return out
    ax = AX(zb)
    ring = [V(ax + 0.01 + 0.074 * TSD * math.cos(2 * math.pi * j / 40), 0.094 * TSW * math.sin(2 * math.pi * j / 40),
              zb + 0.006 * math.sin(4 * math.pi * j / 40)) for j in range(41)]
    out.append(rope("Belt", ring, 0.0085, mats["rope"], closed=True))
    ring2 = [p_ + V(0.002, 0, -0.017) for p_ in ring]
    out.append(rope("Belt2", ring2, 0.008, mats["rope"], closed=True))
    kn = V(ax + 0.01 + 0.078 * TSD, -0.016, zb - 0.009)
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
EYE_COLS = dict(orange=("#5e2a14", "#7a3416", "#4a1608", "#d8501c", "#f07a30", "#b03810", "#0c0605"),
                yellow=("#6b5d2a", "#8a7426", "#5a3e0c", "#d8a81f", "#f0cc48", "#c9861a", "#0c0805"),
                green=("#3b5a2a", "#4e7a2a", "#24400c", "#9ad84a", "#c8f06a", "#6ab02a", "#0c0805"),
                white=("#b8b4a8", "#c8c4b8", "#a8a498", "#dcd8cc", "#e8e4d8", "#d0ccc0", "#bdb9ad"),
                black=("#050505", "#080808", "#050505", "#0c0c0c", "#121212", "#0a0a0a", "#000000"))


def mat_emit(name, col, strength):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = srgb(col)
    b.inputs["Emission Color"].default_value = srgb(col)
    at = nt.nodes.new("ShaderNodeAttribute")
    at.attribute_name = "Col"
    nt.links.new(at.outputs["Color"], b.inputs["Emission Color"])
    nt.links.new(at.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Emission Strength"].default_value = strength
    b.inputs["Alpha"].default_value = 0.92
    return m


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
    if CFG.get("eye_glow"):
        nt.links.new(cr.outputs["Color"], b.inputs["Emission Color"])
        b.inputs["Emission Strength"].default_value = CFG["eye_glow"]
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
        if CFG.get("burn"):                                                  # ожоги: красные разводы и светлые рубцы
            b1 = smooth(0.0, 0.4, noise.noise(co * 14 + V(2, 9, 4)))
            b2 = smooth(0.82, 0.95, abs(math.sin(noise.noise(co * 9) * 9 + co.z * 40)))
            c = c * (1 - 0.4 * b1) + np.array(lin("#6e3428")) * 0.4 * b1
            c = c * (1 - 0.35 * b2) + np.array(lin("#c09080")) * 0.35 * b2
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
    dr = V(0, 0, -CFG.get("head_drop", 0.0))
    if A == 0:
        return q + dr
    n1 = bend(HEAD0)
    a = -CFG.get("head_k", 0.7) * A
    d = q - n1
    return n1 + V(d.x * math.cos(a) + d.z * math.sin(a), d.y, -d.x * math.sin(a) + d.z * math.cos(a)) + dr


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
    long_ = style in ("white", "long")
    mane = style in ("mane", "mane_long")
    # скальп целиком
    NAh, NZh = 72, 26
    vs, fs, cl = [], [], []
    for k in range(NZh + 1):
        t = k / NZh
        for j in range(NAh + 1):
            az = -math.pi + 2 * math.pi * j / NAh
            aa = abs(az)
            if mane:
                el_bot = interp([(0.0, 0.8), (1.0, 0.62), (1.6, 0.2), (2.2, -0.2), (math.pi, -0.5)], aa)
            else:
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
    n = 130 if style == "wild" else (170 if style == "mane" else (300 if mane else 220))
    for k in range(n):
        az = hrng.uniform(-math.pi, math.pi)
        aa = abs(az)
        if mane:                                    # грива назад: лоб, виски и лицо открыты
            el = hrng.uniform(interp([(0.0, 0.85), (1.0, 0.68), (1.6, 0.25), (2.2, -0.15), (math.pi, -0.45)], aa), 1.5)
            d = V(math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el))
            r0 = SKC + skull_point(d) + d * 0.004
            outw = V(d.x, d.y, 0)
            outw = outw.normalized() if outw.length > 1e-4 else V(-1, 0, 0)
            tang = V(-outw.y, outw.x, 0)
            back = smooth(0.4, 2.6, aa) * 0.6 + smooth(1.5, 0.2, el) * 0.4
            jit = V(hrng.uniform(-0.25, 0.25), hrng.uniform(-0.25, 0.25), hrng.uniform(-0.15, 0.25))
            if style == "mane":
                ln = (0.05 + 0.07 * back) * hrng.uniform(0.75, 1.2)
                dirn = (V(-1, 0, 0.12) + outw * 0.3 + d * 0.22 + jit * 0.7).normalized()
                pts = [r0 + d * 0.002 * i + dirn * ln * (i / 5) + V(0, 0, -(0.015 + 0.045 * back) * (i / 5) ** 2)
                       + tang * 0.005 * math.sin(i * 1.3 + k) for i in range(6)]
                rad = [0.0085, 0.0075, 0.006, 0.004, 0.0018, 0.0004]
            else:
                ln = (0.09 + 0.14 * back) * hrng.uniform(0.8, 1.15)
                B = (V(-1, 0, 0) * 0.8 + outw * 0.5).normalized()
                pts = []
                for i in range(8):
                    u = i / 7
                    pts.append(r0 + B * (0.075 * min(1.0, u * 2.5)) + V(0, 0, -ln * max(0.0, u - 0.15) / 0.85)
                               + tang * 0.006 * math.sin(i * 1.1 + k) + outw * 0.012 * u)
                rad = [0.0055, 0.005, 0.0045, 0.004, 0.0034, 0.0026, 0.0014, 0.0003]
            for i in range(1, len(pts)):          # пряди не входят в череп
                dd_ = pts[i] - SKC
                if dd_.length > 1e-5:
                    rs = skull_point(dd_.normalized()).length + 0.007
                    if dd_.length < rs:
                        pts[i] = SKC + dd_.normalized() * rs
            o_ = tube(f"Hair{k}", pts, rad, hm, n=14, NA=6)
            hcol = hc * hrng.uniform(0.75, 1.25)
            set_col(o_, lambda co, c_=hcol: tuple(c_))
            out.append(o_)
            continue
        if long_ and aa < 0.8:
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
            pass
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
    if style == "white" and False:
        pass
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
    o = tube(name, pts, [w * 0.5] * 3, mats["cloth"], n=N * 2, NA=8, ref_side=ax_,
             bulge=lambda t, th: 0.9 * abs(math.sin(th)) - 0.55)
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
    if legs and CFG.get("wraps_fit"):
        cast = leg_caster()
        for side in (1, -1):
            K, A = V(LEG[1][0], side * LEG[1][1], LEG[1][2]), V(LEG[2][0], side * LEG[2][1], LEG[2][2])
            a, b = A + (K - A) * 0.02, A + (K - A) * 0.5
            out.append(wraps_fit(mats, f"WrapL{side}", a, b, cast, turns=6, w=0.015, hand=1, off=0.002, col="#6e5e4c"))
            out.append(wraps_fit(mats, f"WrapLX{side}", a, b, cast, turns=2.5, w=0.011, hand=-1, off=0.005, ph0=1.3, col="#5e5040"))
        return out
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


def build_rider_spear(mats, side=-1):
    """Копьё наездника: держат двумя руками, древко наискось вперёд-вверх над головой волка."""
    F, ax = GRIP_F[side]
    up = -ax
    b0 = F + ax * 0.3
    t0 = F + up * 0.66
    out = [tube("SpearShaft", [b0, F, t0], [0.0125, 0.013, 0.012], mats["wood"], n=40, NA=12,
                bulge=lambda t, th: 0.08 * noise.noise(V(t * 20, th, 3)))]
    set_col(out[0], lambda co: tuple(np.array(lin("#5a4636")) * (0.8 + 0.3 * noise.noise(co * 60))))
    side_v = up.cross(V(0, 1, 0)).normalized()
    vs, fs = [], []
    N = 16
    for i in range(N + 1):
        u = i / N
        c = t0 + up * (u * 0.13)
        w_ = 0.026 * math.sin(math.pi * min(1.0, u * 1.25)) ** 0.8 * (1 - u) ** 0.4 + 0.001
        f_ = V(0, 1, 0) * 0.0035 * (1 - u)
        vs += [c - side_v * w_, c + f_, c + side_v * w_, c - f_]
    for i in range(N):
        a_ = i * 4
        for q in range(4):
            fs.append((a_ + q, a_ + (q + 1) % 4, a_ + 4 + (q + 1) % 4, a_ + 4 + q))
    out.append(mesh_obj("SpearHead", vs, fs, mats["blade"]))
    out.append(tube("SpearSocket", [t0 - up * 0.02, t0 + up * 0.012], [0.009, 0.007], mats["blade"], n=4, NA=10))
    for q, hh in enumerate((0.0, -0.2)):
        out.append(wraps(mats, f"SpearWrap{q}", t0 + up * (hh - 0.035), t0 + up * (hh - 0.005), 0.0115, turns=5, w=0.004,
                         col="#8a7a5c"))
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


def fur_col(seed, c1="#8a7a66", c2="#5e5244", c3="#b8a88e"):
    a, b, c = np.array(lin(c1)), np.array(lin(c2)), np.array(lin(c3))

    def f(th, z, t, hem):
        m = smooth(-0.3, 0.3, noise.noise(V(math.cos(th) * 3, math.sin(th) * 3, z * 10 + seed)))
        col = a * (1 - m) + b * m
        col = col * (0.8 + 0.3 * noise.noise(V(th * 9, z * 50, seed)))
        lt = smooth(0.4, 0.8, noise.noise(V(math.cos(th) * 5, math.sin(th) * 5, z * 6 + seed + 3)))
        return col * (1 - 0.4 * lt) + c * 0.4 * lt
    return f


def build_wolfhead(mats, base, fwd, scale=1.0, name="Wolf", open_jaw=0.0, cols=("#8a7d6e", "#5a5048", "#c8bca8"), kind="wolf"):
    """Голова волка (для капюшона ловчего и для волка наездника): череп, морда, нос, клыки, уши, глаза, мех."""
    fwd = fwd.normalized()
    side = fwd.cross(V(0, 0, 1)).normalized()
    up = side.cross(fwd).normalized()
    S = scale
    c1, c2, c3 = np.array(lin(cols[0])), np.array(lin(cols[1])), np.array(lin(cols[2]))
    out = []
    # череп + морда одним лофтом вдоль fwd
    prof = [(-0.075, 0.035, 0.03, 0.0), (-0.055, 0.058, 0.046, 0.0), (-0.02, 0.066, 0.052, 0.004), (0.015, 0.06, 0.047, 0.002),
            (0.045, 0.044, 0.038, -0.008), (0.075, 0.032, 0.03, -0.014), (0.1, 0.026, 0.025, -0.018), (0.122, 0.02, 0.02, -0.02),
            (0.134, 0.01, 0.012, -0.02)]
    if kind == "bear":
        prof = [(-0.075, 0.04, 0.035, 0.0), (-0.05, 0.068, 0.058, 0.0), (-0.01, 0.074, 0.062, 0.004), (0.025, 0.066, 0.055, 0.0),
                (0.05, 0.046, 0.042, -0.01), (0.075, 0.036, 0.034, -0.016), (0.095, 0.03, 0.028, -0.018), (0.104, 0.016, 0.016, -0.018)]
    NA, NZ = 40, 60
    vs, fs, cl = [], [], []
    for k in range(NZ + 1):
        u = k / NZ
        x, w, h, dz = interp([(i / (len(prof) - 1), p_) for i, p_ in enumerate(prof)], u)
        for j in range(NA):
            a = 2 * math.pi * j / NA
            ca, sa = math.cos(a), math.sin(a)
            hh = h * (1.0 if sa > 0 else 0.8)
            p = base + (fwd * x + side * (w * ca) + up * (hh * sa + dz)) * S
            p += (side * ca + up * sa) * 0.0012 * S * noise.noise(V(x * 60, a * 3, 1))
            vs.append(p)
            muzzle = smooth(0.35, 0.7, u)
            col = c1 * (1 - 0.6 * smooth(0.2, 0.9, sa)) + c2 * 0.6 * smooth(0.2, 0.9, sa)
            col = col * (1 - 0.5 * muzzle * smooth(0.2, -0.6, sa)) + c3 * 0.5 * muzzle * smooth(0.2, -0.6, sa)
            cl.append(col * (0.8 + 0.3 * noise.noise(V(x * 90, a * 5, 2))))
    for k in range(NZ):
        for j in range(NA):
            a_, b_ = k * NA + j, k * NA + (j + 1) % NA
            fs.append((a_, b_, b_ + NA, a_ + NA))
    hd = mesh_obj(name + "Head", vs, fs, mats["fur"])
    ca_ = hd.data.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    for k, c in enumerate(cl):
        ca_.data[k].color = (*c, 1)
    out.append(hd)
    tip = base + (fwd * (0.135 if kind == "wolf" else 0.1) + up * -0.02) * S
    out.append(ball(name + "Nose", tip + (fwd * 0.004 + up * 0.004) * S, 0.012 * S, mats["mouth"], (1.0, 1.2, 0.8)))
    # клыки верхней челюсти
    for q in (1, -1):
        b0 = base + (fwd * (0.105 if kind == "wolf" else 0.075) + side * (q * 0.016) + up * -0.034) * S
        out.append(cone(name + f"Fang{q}", b0, b0 + (up * -0.022 + fwd * 0.004) * S, 0.0045 * S, mats["tooth"], NA=8, n=6,
                        bend=fwd * 0.002 * S))
        for k in range(3):
            b1 = base + (fwd * (0.06 + 0.012 * k) + side * (q * 0.02) + up * -0.03) * S
            out.append(cone(name + f"Tooth{q}{k}", b1, b1 + up * -0.01 * S, 0.0025 * S, mats["tooth"], NA=6, n=4))
    # уши
    for q in (1, -1):
        e0 = base + (fwd * -0.035 + side * (q * 0.035) + up * 0.04) * S
        if kind == "bear":
            e0 = base + (fwd * -0.03 + side * (q * 0.05) + up * 0.045) * S
            ear = ball(name + f"Ear{q}", e0, 0.018 * S, mats["fur"], (0.6, 1.0, 1.0))
        else:
            ear = cone(name + f"Ear{q}", e0, e0 + (up * 0.055 + fwd * -0.012 + side * q * 0.012) * S, 0.022 * S, mats["fur"], NA=12, n=8)
        for v in ear.data.vertices:                      # сплющить ухо
            d = v.co - e0
            v.co = e0 + d - fwd * d.dot(fwd) * 0.55
        set_col(ear, lambda co: tuple(c2 * 0.9))
        out.append(ear)
        out.append(ball(name + f"Eye{q}", base + (fwd * 0.035 + side * (q * 0.033) + up * 0.016) * S, 0.0085 * S, mats["eyewolf"]))
    # мех: короткие пряди по черепу и шее
    hrng = random.Random(31)
    for k in range(90):
        u = hrng.uniform(-0.07, 0.03)
        a = hrng.uniform(0.0, math.pi)
        p0 = base + (fwd * u + side * (0.055 * math.cos(a)) + up * (0.045 * math.sin(a))) * S
        dn = (-fwd * 0.6 + (side * math.cos(a) + up * math.sin(a)) * 0.6).normalized()
        out.append(tube(name + f"Fur{k}", [p0, p0 + dn * 0.018 * S, p0 + dn * 0.034 * S + V(0, 0, -0.006) * S],
                        [0.004 * S, 0.003 * S, 0.0006 * S], mats["fur"], n=6, NA=5))
        set_col(out[-1], lambda co, c=c1 * hrng.uniform(0.75, 1.15): tuple(c))
    for o in out:
        if not o.data.color_attributes.get("Col"):
            set_col(o, lambda co: tuple(c2))
    return out


def build_wolfhood(mats):
    """Капюшон ловчего: волчья голова на макушке мордой вперёд, клыки над бровями; шкура спадает на спину."""
    base = SKC + V(0.0, 0, 0.06)
    out = build_mount_head(mats, SKC + V(-0.016, 0, 0.074), V(1, 0, -0.2).normalized(), S=0.8,
                           cols=("#a08466", "#6e5a46", "#d8cab0"), hood=True, name="Hood")
    out += build_hood(mats, cols=("#8e765c", "#6e5a46"), tip=False)
    return out


def build_pelt_cape(mats, top=0.86, hem=0.47, seed=5.5, cols=("#9a826a", "#6a5644", "#cdbca0")):
    """Шкура-плащ: на плечах и по спине, спереди открыта, с бахромой меха."""
    tab = [(top, 0.07, 0.055, 0.0), (0.8, 0.17, 0.085, -0.01), (0.7, 0.2, 0.1, -0.02), (0.55, 0.2, 0.11, -0.03), (0.4, 0.19, 0.11, -0.03)]
    f = fur_col(seed, *cols)
    g = garment("Pelt", top, hem, tab, mats["fur"], f, seed, NA=130, NZ=40, amp=0.08, jn=21, neck_v=0.33, fold_a=0.03)
    return [g[0], fringe("PeltShag", g, mats["fur"], f, int(seed * 10), 420, (0.0, 1.0), (0.02, 0.06), (0.006, 0.013), 0.32)]


def build_fangneck(mats):
    pts = [V(0.03, 0.07, 0.785), V(0.074, 0.045, 0.725), V(0.09, 0.0, 0.7), V(0.074, -0.045, 0.725), V(0.03, -0.07, 0.785)]
    out = [rope("FangCord", pts, 0.0026, mats["rope"])]
    cs = catmull(pts, 40)
    for k in range(5):
        c = cs[10 + k * 5] + V(0.004, 0, -0.004)
        ln = 0.032 + 0.012 * (k == 2)
        out.append(cone(f"BigFang{k}", c, c + V(0.012, 0, -ln), 0.0068, mats["bone"], NA=10, n=8, bend=V(0.008, 0, 0)))
        set_col(out[-1], lambda co: lin("#ddd2b6"))
    return out


def build_ropecoil(mats, side=1):
    cen = V(AX(0.46) - 0.01, side * 0.13 * TSW, 0.44)
    out = []
    for k in range(4):
        rr = 0.05 + 0.004 * k
        pts = [cen + V(0.008 * k, side * 0.008 * k, 0) + V(0.012 * math.sin(a), 0, rr * 0.9 * math.cos(a)) +
               V(0, side * rr * 0.35 * math.sin(a), 0) for a in [2 * math.pi * q / 20 for q in range(21)]]
        out.append(rope(f"Coil{k}", pts, 0.0045, mats["rope"], closed=True))
    out.append(tube("CoilTie", [cen + V(-0.004, -side * 0.01, 0.06), V(AX(0.548) + 0.0, side * 0.105 * TSW, 0.55)], [0.004, 0.004],
                    mats["strap"], n=6, NA=6))
    set_col(out[-1], lambda co: lin(C["strap"]))
    return out


def build_cknife(mats, side=-1):
    """Кривой нож клинком вниз-вперёд из кулака."""
    F, ax = GRIP_F[side]
    h0, h1 = F - ax * 0.036, F + ax * 0.034
    hd = tube("CKnifeHandle", [h0, h1], [0.0105, 0.011], mats["wood"], n=8, NA=12)
    set_col(hd, lambda co: lin("#4a3a2c"))
    fw = V(1, 0, 0) - ax * ax.x
    fw.normalize()
    vs, fs = [], []
    N = 16
    for i in range(N + 1):
        u = i / N
        c = h1 + ax * (u * 0.1) + fw * (0.03 * u * u)
        w_ = 0.016 * (1 - u ** 1.5) + 0.0008
        edge = fw * w_
        vs += [c - edge * 0.2 + V(0, 0.0022, 0), c + edge, c - edge * 0.2 - V(0, 0.0022, 0)]
    for i in range(N):
        a_ = i * 3
        fs += [(a_, a_ + 1, a_ + 4, a_ + 3), (a_ + 1, a_ + 2, a_ + 5, a_ + 4), (a_ + 2, a_, a_ + 3, a_ + 5)]
    return [hd, mesh_obj("CKnifeBlade", vs, fs, mats["blade"])]


def build_baton(mats, side=1):
    F, ax = GRIP_F[side]
    st = tube("Baton", [F - ax * 0.04, F + ax * 0.08, F + ax * 0.2], [0.013, 0.016, 0.022], mats["wood"], n=20, NA=14,
              bulge=lambda t, th: 0.1 * noise.noise(V(t * 12, th, 4)))
    set_col(st, lambda co: tuple(np.array(lin("#6a5038")) * (0.8 + 0.3 * noise.noise(co * 70))))
    return [st]


def build_xstraps(mats):
    """Ремни крест-накрест на голой груди дурманщика, кольцо на перекрестье, пряжка."""
    out = []
    ring = V(0.074 * TSD, 0.0, 0.66)
    for q in (1, -1):
        pts = [V(0.0, q * 0.11, 0.765), V(0.06, q * 0.07, 0.72), ring + V(0.004, 0, 0), V(0.07, -q * 0.07, 0.6),
               V(0.04, -q * 0.1, 0.548)]
        out.append(tube(f"XStrap{q}", pts, [0.0055] * 5, mats["strap_flat"], n=40, NA=8, ref_side=V(1, 0, 0),
                        bulge=lambda t, th: 1.1 * abs(math.sin(th))))
        set_col(out[-1], lambda co: lin(C["strap"]))
    bpy.ops.mesh.primitive_torus_add(major_radius=0.011, minor_radius=0.0025, location=ring + V(0.008, 0, 0))
    t_ = bpy.context.object
    t_.name = "XRing"
    t_.rotation_euler = (0, math.radians(90), 0)
    t_.data.materials.append(mats["pot_plain"])
    out.append(t_)
    return out


def build_drool(mats):
    out = []
    for k, (y, ln) in enumerate(((-0.012, 0.03), (0.004, 0.05), (0.018, 0.022))):
        b0 = front_point(y, mouth_z(y) - 0.012, 0.002)
        pts = [b0, b0 + V(0.002, 0, -ln * 0.5), b0 + V(0.003, 0.001, -ln)]
        out.append(tube(f"Drool{k}", pts, [0.0022, 0.0014, 0.0012], mats["slime"], n=10, NA=8))
        out.append(ball(f"DroolDrop{k}", pts[-1] + V(0, 0, -0.003), 0.0032, mats["slime"], (1, 1, 1.3)))
    return out


def build_torch(mats, side=-1):
    """Факел в поднятой руке: палка, просмолённая обмотка, пламя (светящееся)."""
    F, ax = GRIP_F[side]
    up = -ax
    b0, t0 = F + ax * 0.09, F + up * 0.3
    out = [tube("TorchStick", [b0, F, t0], [0.012, 0.013, 0.014], mats["wood"], n=24, NA=12,
                bulge=lambda t, th: 0.08 * noise.noise(V(t * 20, th, 2)))]
    set_col(out[0], lambda co: tuple(np.array(lin("#5a4232")) * (0.8 + 0.3 * noise.noise(co * 60))))
    out.append(wraps(mats, "TorchWrap", t0 - up * 0.06, t0 + up * 0.005, 0.016, turns=6, w=0.012, col="#2e2620"))
    out.append(ball("TorchTar", t0 + up * 0.0, 0.022, mats["cloth"], (1.0, 1.0, 1.2)))
    set_col(out[-1], lambda co: lin("#221a14"))
    frng = random.Random(12)
    flames = []
    cA, cB, cC = np.array(lin("#e84800")), np.array(lin("#ff9a18")), np.array(lin("#ffe070"))
    for k in range(12):                                    # языки пламени: кольцом, извиваются, кверху тоньше
        a = 2 * math.pi * k / 12 + frng.uniform(-0.2, 0.2)
        rr = 0.016 if k % 3 else 0.008
        b = t0 + up * 0.012 + V(rr * math.cos(a), rr * math.sin(a), 0)
        h = frng.uniform(0.1, 0.19) * (1.35 if k % 4 == 0 else 1.0)
        lean = V(math.cos(a), math.sin(a), 0) * frng.uniform(0.01, 0.03)
        pts = [b]
        for i in range(1, 6):
            u = i / 5
            pts.append(b + up * h * u + lean * math.sin(u * 2.6) + V(0.012 * math.sin(u * 7 + k), 0.012 * math.cos(u * 6 + k * 2), 0) * u)
        fo = tube(f"Flame{k}", pts, [0.019, 0.017, 0.013, 0.008, 0.004, 0.0004], mats["flame"], n=24, NA=10,
                  bulge=lambda t, th, k=k: 0.18 * math.sin(th * 2 + t * 11 + k))
        set_col(fo, lambda co, b=b, h=h: tuple(cA * (1 - smooth(0.0, 1.0, (co - b).dot(up) / h)) + cB * smooth(0.0, 1.0, (co - b).dot(up) / h)))
        flames.append(fo)
    core = tube("FlameCore", [t0 + up * 0.005, t0 + up * 0.04, t0 + up * 0.08, t0 + up * 0.11], [0.02, 0.017, 0.009, 0.0008],
                mats["flame_core"], n=14, NA=12)
    set_col(core, lambda co: tuple(cC))
    flames.append(core)
    coll = bpy.data.collections.get("NoLine") or bpy.data.collections.new("NoLine")
    if coll.name not in bpy.context.scene.collection.children:
        bpy.context.scene.collection.children.link(coll)
    for fo in flames:
        coll.objects.link(fo)
        bpy.context.scene.collection.objects.unlink(fo)
    out += flames
    return out


def build_gourds(mats):
    """Горшочки со смолой на поясе: круглые, с горлышком и затычкой, на шнурках."""
    out = []
    zb = 0.548
    for k, (a, rr, drop) in enumerate(((0.45, 0.03, 0.06), (0.95, 0.034, 0.075), (-0.2, 0.028, 0.055), (-0.75, 0.032, 0.07),
                                       (1.5, 0.026, 0.05))):
        att = V(AX(zb) + 0.01 + 0.078 * TSD * math.cos(a), 0.094 * TSW * math.sin(a), zb - 0.012)
        outv = V(math.cos(a), math.sin(a), 0)
        c = att + outv * (rr + 0.006) + V(0, 0, -drop)
        out.append(ball(f"Gourd{k}", c, rr, mats["clay"], (1, 1, 1.05)))
        out.append(tube(f"GourdNeck{k}", [c + V(0, 0, rr * 0.8), c + V(0, 0, rr * 1.35)], [rr * 0.35, rr * 0.28], mats["clay"], n=4, NA=10))
        out.append(tube(f"GourdPlug{k}", [c + V(0, 0, rr * 1.3), c + V(0, 0, rr * 1.55)], [rr * 0.25, rr * 0.2], mats["wood"], n=4, NA=8))
        out.append(tube(f"GourdCord{k}", [att, c + V(0, 0, rr * 1.4)], [0.0018, 0.0018], mats["rope"], n=4, NA=5))
        col = np.array(lin("#7a4a32")) * frng_u(k)
        out[-4].data.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
        set_col(out[-4], lambda co, col=col: tuple(col * (0.8 + 0.3 * noise.noise(co * 60))))
        set_col(out[-3], lambda co, col=col: tuple(col * 0.85))
        set_col(out[-2], lambda co: lin("#5a4636"))
        set_col(out[-1], lambda co: lin(C["rope"]))
    return out


def build_spiked_club(mats, side=-1):
    """Тяжёлая палица хобгоблина: толстое дерево к круглой голове, железный обруч, шипы и шляпки гвоздей."""
    F, ax = GRIP_F[side]
    FS = CFG.get("fist_s", 1.0)
    sd = ax.cross(V(0, 0, 1)).normalized()
    up = ax.cross(sd)
    L = 0.3
    pts = [F - ax * 0.05 * FS, F, F + ax * 0.1, F + ax * 0.18, F + ax * 0.25, F + ax * L, F + ax * (L + 0.012)]
    rads = [0.0115 * FS, 0.012 * FS, 0.015 * FS, 0.024 * FS, 0.031 * FS, 0.029 * FS, 0.014 * FS]
    club = tube("Club", pts, rads, mats["wood"], n=60, NA=28,
                bulge=lambda t, th: 0.07 * noise.noise(V(t * 9, th, 1)) + 0.04 * math.sin(th * 5 + t * 20))
    out = [club]
    wd = np.array(lin("#6a4c36"))
    set_col(club, lambda co: tuple(wd * (0.7 + 0.4 * noise.noise(V(co.x * 30, co.y * 30, co.z * 160)))))
    def rad_at(u):
        return interp([(0.0, rads[1]), (0.1, rads[2]), (0.18, rads[3]), (0.25, rads[4]), (L, rads[5])], u)
    from mathutils.bvhtree import BVHTree
    ctree = BVHTree.FromPolygons([club.matrix_world @ v.co for v in club.data.vertices], [tuple(p_.vertices) for p_ in club.data.polygons])
    vs, fs = [], []
    NB = 40
    for k, u in enumerate((0.118, 0.123, 0.137, 0.142)):
        c = F + ax * u
        for j in range(NB):
            a_ = 2 * math.pi * j / NB
            dv = sd * math.cos(a_) + up * math.sin(a_)
            loc, nrm, idx, dist = ctree.ray_cast(c, dv, 0.2)
            vs.append(c + dv * ((dist if loc is not None else rad_at(u)) + (0.0012 if k in (0, 3) else 0.0032)))
    for k in range(3):
        for j in range(NB):
            a_, b_ = k * NB + j, k * NB + (j + 1) % NB
            fs.append((a_, b_, b_ + NB, a_ + NB))
    bnd = mesh_obj("ClubBand", vs, fs, mats["pot_plain"])
    so = bnd.modifiers.new("Thick", "SOLIDIFY")
    so.thickness = 0.002
    out.append(bnd)
    for j in range(8):
        a_ = 2 * math.pi * j / 8
        dv = sd * math.cos(a_) + up * math.sin(a_)
        c = F + ax * 0.13
        loc, nrm, idx, dist = ctree.ray_cast(c, dv, 0.2)
        out.append(ball(f"ClubBandRivet{j}", c + dv * ((dist if loc is not None else 0.03) + 0.0035), 0.0028 * FS, mats["pot_plain"]))
    crng = random.Random(14)
    for k in range(30):
        u = crng.uniform(0.15, L - 0.01)
        a_ = crng.uniform(0, 2 * math.pi)
        dv = sd * math.cos(a_) + up * math.sin(a_)
        loc, nrm, idx, dist = ctree.ray_cast(F + ax * u, dv, 0.2)
        c = F + ax * u + dv * ((dist if loc is not None else rad_at(u)) - 0.001)
        if k % 3 == 0:
            out.append(cone(f"ClubSpike{k}", c - dv * 0.002, c + dv * 0.022 * FS, 0.005 * FS, mats["pot_plain"], NA=8, n=6))
        else:
            out.append(ball(f"ClubStud{k}", c, 0.0045 * FS, mats["pot_plain"], (1, 1, 1)))
    e = F + ax * (L + 0.008)
    for k in range(5):
        a_ = 2 * math.pi * k / 5
        dv = (ax * 0.8 + (sd * math.cos(a_) + up * math.sin(a_)) * 0.6).normalized()
        out.append(cone(f"ClubSpikeE{k}", e + dv * 0.005, e + dv * 0.03 * FS, 0.005 * FS, mats["pot_plain"], NA=8, n=6))
    lo = min((o.matrix_world @ v.co).z for o in out for v in o.data.vertices)
    print(f"[gob] club lowest z {lo:.3f}")
    return out


def build_bracers(mats, sides=(1, -1)):
    """Наручи по форме предплечья: толстая кожа, две железные полосы с заклёпками."""
    out = []
    cast = leg_caster()
    for side in sides:
        S, E, W = arm_pts(side)
        f = armf(side)
        t0 = f(V(0, 0, 0))
        ax_ = (W - E).normalized()
        a, b = W - ax_ * 0.014, W - ax_ * 0.1
        s1 = ax_.cross(V(0, 0, 1))
        s1 = s1.normalized() if s1.length > 0.1 else V(1, 0, 0)
        s2 = ax_.cross(s1)
        NAb, NZb = 32, 10
        vs, fs = [], []
        for k in range(NZb + 1):
            u = k / NZb
            q = a + (b - a) * u
            for j in range(NAb):
                ph = 2 * math.pi * j / NAb
                dv = s1 * math.cos(ph) + s2 * math.sin(ph)
                vs.append(q + dv * (cast(q + t0, dv) + 0.003 + 0.002 * math.sin(u * math.pi)))
        for k in range(NZb):
            for j in range(NAb):
                a_, b_ = k * NAb + j, k * NAb + (j + 1) % NAb
                fs.append((a_, b_, b_ + NAb, a_ + NAb))
        br = mesh_obj(f"Bracer{side}", vs, fs, mats["leather"])
        so = br.modifiers.new("Thick", "SOLIDIFY")
        so.thickness = 0.005
        so.offset = 1.0
        set_col(br, lambda co: tuple(np.array(lin("#5a4030")) * (0.8 + 0.3 * noise.noise(co * 70))))
        objs = [br]
        for q_, u in enumerate((0.12, 0.88)):
            c = a + (b - a) * u
            ring = []
            for j in range(33):
                ph = 2 * math.pi * j / 32
                dv = s1 * math.cos(ph) + s2 * math.sin(ph)
                ring.append(c + dv * (cast(c + t0, dv) + 0.0095))
            objs.append(tube(f"BracerBand{side}{q_}", ring, [0.0032] * 3, mats["pot_plain"], n=64, NA=8, cap0=False, cap1=False,
                             ref_side=ax_, bulge=lambda t, th: 0.9 * abs(math.cos(th)) - 0.3))
            for k in range(6):
                ph = 2 * math.pi * k / 6 + 0.3
                dv = s1 * math.cos(ph) + s2 * math.sin(ph)
                objs.append(ball(f"BracerRivet{side}{q_}{k}", c + dv * (cast(c + t0, dv) + 0.013), 0.0028, mats["pot_plain"]))
        for o in objs:
            deform(o, f)
        out += objs
    return out


def build_orc_gear(mats):
    """Доспех хобгоблина: кожаная безрукавка с заклёпками, перевязь с кольцами, широкий ремень с пряжкой, меховые наплечья."""
    out = []
    vest = [(0.775, 0.07, 0.048, 0.03), (0.745, 0.126, 0.062, 0.012), (0.70, 0.122, 0.068, 0.002), (0.635, 0.106, 0.07, 0.006),
            (0.58, 0.086, 0.062, 0.01), (0.53, 0.084, 0.062, 0.01)]
    vest = [(z, w + 0.009, h + 0.009, sx) for z, w, h, sx in vest]
    lc = cloth_col_fn("#4e3c2e", "#3e3026", 3)
    g = garment("Vest", 0.775, 0.53, vest, mats["leather"], lc, 2.2, NA=110, NZ=30, amp=0.02, jn=9, neck_v=0.1, fold_a=0.02)
    out.append(g[0])
    vs, NA_, NZ_ = g[1], g[2], g[3]
    for k in range(3, NZ_ - 2, 3):
        for j in range(0, NA_, 6):
            p_ = vs[k * NA_ + j]
            n_ = V(p_.x - AX(p_.z), p_.y, 0).normalized()
            out.append(ball(f"VestStud{k}_{j}", p_ + n_ * 0.003, 0.0032, mats["pot_plain"]))
    # перевязь с кольцами
    heavy = "lamellar" in CFG.get("props", [])
    for q, (y0, y1) in enumerate(((0.12, -0.09), (-0.12, 0.09)) if not heavy else ()):
        pts = [V(0.0, y0 * TSW, 0.77), V(0.07 * TSD, y0 * 0.6 * TSW, 0.72), V(0.085 * TSD, 0.0, 0.655), V(0.075 * TSD, y1 * 0.7 * TSW, 0.59),
               V(0.04 * TSD, y1 * TSW, 0.54)]
        st = tube(f"Bando{q}", pts, [0.008] * 5, mats["strap_flat"], n=40, NA=8, ref_side=V(1, 0, 0),
                  bulge=lambda t, th: 1.1 * abs(math.sin(th)))
        set_col(st, lambda co: lin("#3c2a1e"))
        out.append(st)
    for q, (y, z) in enumerate(((0.05, 0.7), (-0.05, 0.62)) if not heavy else ()):
        bpy.ops.mesh.primitive_torus_add(major_radius=0.014, minor_radius=0.0035, location=(0.088 * TSD, y * TSW, z))
        t_ = bpy.context.object
        t_.name = f"BandoRing{q}"
        t_.rotation_euler = (0, math.radians(90), 0)
        t_.data.materials.append(mats["pot_plain"])
        out.append(t_)
    # широкий ремень с железной пряжкой — поверх рубахи и передника
    zb = 0.545
    cast = surface_caster(("Body", "Shirt", "Apron", "Vest"))
    NAb = 72
    vs, fs = [], []
    for j in range(NAb):
        th = 2 * math.pi * j / NAb
        rr = max(cast(z_, th)[0] for z_ in (zb - 0.02, zb, zb + 0.02)) + 0.004
        for z_ in (zb - 0.019, zb + 0.019):
            vs.append(V(AX(z_) + rr * math.cos(th), rr * math.sin(th), z_ + 0.003 * math.sin(th * 3)))
    for j in range(NAb):
        a_, b_ = 2 * j, 2 * ((j + 1) % NAb)
        fs.append((a_, b_, b_ + 1, a_ + 1))
    bt = mesh_obj("WideBelt", vs, fs, mats["leather"])
    so = bt.modifiers.new("Thick", "SOLIDIFY")
    so.thickness = 0.005
    so.offset = 1.0
    set_col(bt, lambda co: tuple(np.array(lin("#4a3426")) * (0.85 + 0.2 * noise.noise(co * 90))))
    out.append(bt)
    rb = cast(zb, 0.0)[0] + 0.004
    bk = V(AX(zb) + rb + 0.008, 0.0, zb)
    bpy.ops.mesh.primitive_torus_add(major_radius=0.022, minor_radius=0.004, major_segments=4, minor_segments=8, location=bk)
    bo = bpy.context.object
    bo.name = "BeltBuckle"
    bo.rotation_euler = (math.radians(45), math.radians(90), 0)
    bo.scale = (1.0, 1.0, 0.75)
    bo.data.materials.append(mats["pot_plain"])
    out.append(bo)
    if heavy:
        return out
    # меховые наплечья
    f = fur_col(3.3, "#6a5a48", "#4a3e32", "#8a7a66")
    sh = [(0.79, 0.07, 0.05, 0.03), (0.765, 0.14, 0.075, 0.01), (0.73, 0.163, 0.085, 0.0), (0.66, 0.168, 0.09, -0.004)]
    g = garment("Pauldron", 0.79, 0.665, sh, mats["fur"], f, 3.3, NA=120, NZ=20, amp=0.07, jn=17, neck_v=0.06, fold_a=0.03)
    out += [g[0], fringe("PauldronShag", g, mats["fur"], f, 33, 700, (0.0, 1.0), (0.015, 0.045), (0.004, 0.009), 0.12)]
    return out


def cloth_col_fn(c1, c2, seed):
    c1, c2 = np.array(lin(c1)), np.array(lin(c2))

    def f(th, z, t, hem):
        m = smooth(-0.25, 0.35, noise.noise(V(math.cos(th) * 2.5, math.sin(th) * 2.5, z * 9 + seed)))
        c = c1 * (1 - m) + c2 * m
        return c * (0.8 + 0.25 * noise.noise(V(th * 6, z * 35, seed)))
    return f


def build_boots(mats):
    """Обмотки по голени крест-накрест, ремни через стопу и меховой отворот под коленом."""
    out = []
    cast = leg_caster()
    big = CFG.get("scale", 1.0) > 1.6
    for side in (1, -1):
        K, A = V(LEG[1][0], side * LEG[1][1], LEG[1][2]), V(LEG[2][0], side * LEG[2][1], LEG[2][2])
        a, b = A + (K - A) * 0.02, A + (K - A) * 0.74
        out.append(wraps_fit(mats, f"BootWrap{side}", a, b, cast, turns=7, w=0.017, hand=1, off=0.002))
        out.append(wraps_fit(mats, f"BootWrapX{side}", a, b, cast, turns=3.5, w=0.013, hand=-1, off=0.006, ph0=1.0,
                             col="#4a382a"))
        c = A + (K - A) * 0.76
        axl = (K - A).normalized()
        hrng = random.Random(40 + side)
        nf = 160 if big else 110
        for k in range(nf):
            ang = 2 * math.pi * k / nf + hrng.uniform(-0.03, 0.03)
            dv = V(math.cos(ang), math.sin(ang), 0)
            q = c + axl * hrng.uniform(-0.012, 0.012)
            p0 = q + dv * (cast(q, dv) + 0.004)
            ln = hrng.uniform(0.014, 0.03) * (1.35 if big else 1.0)
            dn = (dv * hrng.uniform(0.8, 1.4) + V(0, 0, hrng.uniform(-0.9, 0.3)) + V(hrng.uniform(-0.4, 0.4), hrng.uniform(-0.4, 0.4), 0)).normalized()
            st = tube(f"BootFur{side}{k}", [p0 - dv * 0.004, p0 + dv * 0.006 + dn * ln * 0.45, p0 + dn * ln + V(0, 0, -0.006)],
                      [0.008, 0.006, 0.0008], mats["fur"], n=7, NA=6)
            set_col(st, lambda co, c_=np.array(lin("#c9b898")) * hrng.uniform(0.65, 1.1): tuple(c_))
            out.append(st)
    return out


def build_crown(mats):
    """Корона вождя: ремённый обод вокруг головы и бивни-шипы вверх."""
    out = []
    pts = []
    for k in range(41):
        az = -math.pi + 2 * math.pi * k / 40
        el = 0.17 - 0.12 * smooth(0.0, math.pi, abs(az))
        d = dirv(math.degrees(az), math.degrees(el))
        pts.append(SKC + skull_point(d) + d * 0.009)
    band = tube("CrownBand", pts, [0.0065] * 3, mats["leather"], n=120, NA=10, ref_side=V(0, 0, 1), cap0=False, cap1=False,
                bulge=lambda t, th: 0.9 * abs(math.sin(th)) - 0.35)
    set_col(band, lambda co: lin("#4a3628"))
    out.append(band)
    for k in range(9):
        az = -100 + 200 * k / 8
        el = 0.17 - 0.12 * smooth(0.0, math.pi, abs(math.radians(az)))
        d = dirv(az, math.degrees(el))
        b0 = SKC + skull_point(d) + d * 0.012
        ln = 0.05 + 0.025 * (1 - abs(k - 4) / 4)
        tip = b0 + (V(0, 0, 1) * 0.8 + d * 0.35).normalized() * ln
        out.append(cone(f"CrownTusk{k}", b0, tip, 0.009, mats["bone"], NA=10, n=8, bend=d * 0.006))
        set_col(out[-1], lambda co: lin("#d8ccb0"))
        out.append(ball(f"CrownStud{k}", b0 + d * 0.002, 0.005, mats["pot_plain"]))
    return out


def surface_caster(prefixes):
    """Луч снаружи к оси тела: самая внешняя поверхность из заданных объектов. Возвращает (радиус от оси, точка)."""
    from mathutils.bvhtree import BVHTree
    dg = bpy.context.evaluated_depsgraph_get()
    trees = []
    for o in bpy.context.scene.objects:
        if o.type == "MESH" and o.name.startswith(prefixes) and not o.name.startswith(("ShirtFringe", "ShirtThreads",
                                                                                         "ApronFringe", "ApronThreads")):
            eo = o.evaluated_get(dg)
            me = eo.to_mesh()
            vs = [eo.matrix_world @ v.co for v in me.vertices]
            trees.append(BVHTree.FromPolygons(vs, [tuple(p.vertices) for p in me.polygons]))
            eo.to_mesh_clear()

    def cast(z, th, R=0.8, gap=0.03):
        # изнутри наружу: слои тела и одежды до первого большого зазора (дальше — рука)
        dv = V(math.cos(th), math.sin(th), 0)
        ax0 = V(AX(z), 0, z)
        o_ = ax0.copy()
        last, pl = None, None
        for _ in range(16):
            best = None
            for t in trees:
                loc, nrm, idx, dist = t.ray_cast(o_, dv, R)
                if loc is not None and (best is None or dist < best[1]):
                    best = (loc, dist)
            if best is None:
                break
            r_ = (best[0] - ax0).length
            if last is not None and r_ - last > gap:
                break
            last, pl = r_, best[0]
            o_ = best[0] + dv * 1e-4
        if last is None:
            return 0.05, ax0 + dv * 0.05
        return last, pl
    return cast


def leg_caster():
    """Расстояние от точки внутри ноги до кожи по направлению (первое пересечение с телом)."""
    from mathutils.bvhtree import BVHTree
    o = bpy.data.objects["Body"]
    tree = BVHTree.FromPolygons([o.matrix_world @ v.co for v in o.data.vertices], [tuple(p.vertices) for p in o.data.polygons])

    def cast(q, dv):
        loc, nrm, idx, dist = tree.ray_cast(q, dv, 0.3)
        return dist if loc is not None else 0.03
    return cast


def wraps_fit(mats, name, a, b, cast, turns=6, w=0.014, col="#5a4434", hand=1, off=0.003, ph0=0.0):
    """Обмотка по коже: спираль плоской ленты, радиус берётся лучом от оси конечности."""
    ax_ = (b - a)
    L = ax_.length
    ax_.normalize()
    s1 = ax_.cross(V(0, 0, 1))
    if s1.length < 0.1:
        s1 = ax_.cross(V(1, 0, 0))
    s1.normalize()
    s2 = ax_.cross(s1)
    pts = []
    N = int(turns * 18)
    for i in range(N + 1):
        u = i / N
        ph = ph0 + hand * 2 * math.pi * turns * u
        dv = s1 * math.cos(ph) + s2 * math.sin(ph)
        q = a + ax_ * (L * u)
        pts.append(q + dv * (cast(q, dv) + off))
    o = tube(name, pts, [w * 0.5] * 3, mats["cloth"], n=N * 2, NA=8, ref_side=ax_,
             bulge=lambda t, th: 0.9 * abs(math.sin(th)) - 0.55)
    c = np.array(lin(col))
    set_col(o, lambda co: tuple(c * (0.7 + 0.4 * noise.noise(co * 120))))
    return o


def plate_obj(name, c, n, tg, w, h, th, mat):
    upv = n.cross(tg).normalized()
    if upv.z < 0:
        upv = -upv
    vs = []
    for a in (-1, 1):
        for b in (-1, 1):
            for e in (-1, 1):
                vs.append(c + tg * (a * w / 2) + upv * (b * h / 2) + n * (e * th / 2))
    fs = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    o = mesh_obj(name, vs, fs, mat, smooth_=False)
    bv = o.modifiers.new("Bev", "BEVEL")
    bv.width = 0.0014
    bv.segments = 2
    return o, upv


def build_lamellar(mats):
    """Пластинчатый доспех вождя: ряды железных пластин на груди и животе, юбка из висячих полос до середины бедра."""
    out = []
    cast = surface_caster(("Body", "Shirt", "Apron", "Vest", "WideBelt"))
    iron, rust = np.array(lin("#6c6b70")), np.array(lin("#6e4a30"))
    rows = [(0.705, 0.62, 4, 0.06, 0.05, 0.0), (0.645, 0.62, 4, 0.06, 0.05, 0.004), (0.592, 0.55, 4, 0.056, 0.04, 0.007),
            (0.49, 1.0, 6, 0.046, 0.075, 0.0), (0.415, 1.0, 6, 0.046, 0.075, 0.005)]
    prng = random.Random(77)
    for ri, (z, span, n, wpl, hpl, lift) in enumerate(rows):
        for k in range(n):
            th = -span + 2 * span * k / (n - 1) + prng.uniform(-0.03, 0.03)
            dv = V(math.cos(th), math.sin(th), 0)
            r0, p0 = cast(z, th)
            n_ = V(math.cos(th) * 0.8, math.sin(th), 0).normalized()
            tg = V(-n_.y, n_.x, 0)
            upv = V(0, 0, 1)
            # плоскость пластины должна лежать снаружи ткани по всем углам
            dmax = 0.0
            for a in (-0.5, 0, 0.5):
                for b in (-0.5, 0, 0.5):
                    q = p0 + tg * (a * wpl) + upv * (b * hpl)
                    thq = math.atan2(q.y, q.x - AX(q.z))
                    rq, pq = cast(q.z, thq)
                    dmax = max(dmax, (pq - p0).dot(n_))
            c = p0 + n_ * (dmax + 0.004 + lift)
            tilt = 0.12 if ri >= 3 else 0.06
            nn = (n_ * math.cos(tilt) - upv * math.sin(tilt)).normalized()
            pl, up2 = plate_obj(f"Plate{ri}_{k}", c, nn, tg, wpl * prng.uniform(0.9, 1.05), hpl * prng.uniform(0.92, 1.05), 0.004,
                                mats["pot"])
            sd_ = V(prng.random(), prng.random(), prng.random()) * 10
            set_col(pl, lambda co, sd_=sd_: tuple(iron * (0.75 + 0.3 * noise.noise(co * 60 + sd_)) * (
                1 - smooth(0.15, 0.5, noise.noise(co * 25 + sd_))) + rust * smooth(0.15, 0.5, noise.noise(co * 25 + sd_))))
            out.append(pl)
            for qx in (-1, 1):
                out.append(ball(f"PlateRivet{ri}_{k}{qx}", c + nn * 0.0025 + tg * (qx * wpl * 0.3) + up2 * (hpl * 0.34), 0.0026,
                                mats["pot_plain"]))
            # шнуровка: тёмные ремешки между рядами
            if ri in (0, 3):
                out.append(tube(f"PlateLace{ri}_{k}", [c + up2 * (hpl * 0.5 + 0.004) + nn * 0.001,
                                                       c + up2 * (hpl * 0.5 + 0.012) - nn * 0.002], [0.0025, 0.0025],
                                mats["strap_flat"], n=4, NA=6))
                set_col(out[-1], lambda co: lin("#3a2a20"))
    return out


def fur_cloak_col(seed, c1, c2, c3, lining, arc):
    f = fur_col(seed, c1, c2, c3)
    ln = np.array(lin(lining))

    def g(th, z, t, hem):
        c = np.array(f(th, z, t, hem))
        op = arc[0] + (arc[1] - arc[0]) * t ** 0.7
        e = min(abs(th - op), abs(2 * math.pi - op - th))
        m = smooth(0.32, 0.12, e + 0.06 * noise.noise(V(z * 30, th, seed)))
        return tuple(c * (1 - m) + ln * (0.85 + 0.25 * noise.noise(V(z * 60, th * 9, seed))) * m)
    return g


def build_bearcloak(mats):
    """Медвежья шкура вождя: на плечах и спине, спереди открыта, светлая опушка по краям, голова медведя на правом плече."""
    arc = (0.42, 1.62)
    f = fur_cloak_col(9.1, "#7a6450", "#55453a", "#9a8670", "#cbbb9e", arc)
    fp = fur_col(9.1, "#7a6450", "#55453a", "#9a8670")
    tab = [(0.8, 0.07, 0.058, 0.0), (0.775, 0.15, 0.085, -0.01), (0.74, 0.178, 0.094, -0.02), (0.66, 0.188, 0.1, -0.03),
           (0.5, 0.186, 0.106, -0.035), (0.3, 0.19, 0.112, -0.04)]
    g = garment("BearCloak", 0.805, 0.24, tab, mats["fur"], f, 9.1, NA=150, NZ=64, amp=0.08, jn=23, fold_a=0.05, arc=arc)
    out = [g[0], fringe("BearShag", g, mats["fur"], fp, 91, 2200, (0.0, 1.0), (0.014, 0.04), (0.004, 0.008), 0.08)]
    # пышный воротник
    tab2 = [(z - 0.01, w + 0.014, h + 0.014, sx) for z, w, h, sx in tab[:4]]
    g2 = garment("BearCollar", 0.81, 0.66, tab2, mats["fur"], f, 9.7, NA=150, NZ=24, amp=0.06, jn=29, fold_a=0.05,
                 arc=(0.38, 0.9))
    out += [g2[0], fringe("BearCollarShag", g2, mats["fur"], fp, 97, 1200, (0.0, 1.0), (0.014, 0.036), (0.004, 0.008), 0.12)]
    # застёжка: два кольца и цепь между ними
    cast = surface_caster(("Body", "Shirt", "Vest", "Plate"))
    rings = []
    for q in (1, -1):
        th = q * 0.62
        rr, p = cast(0.735, th)
        c = p + V(math.cos(th), math.sin(th), 0) * 0.016
        bpy.ops.mesh.primitive_torus_add(major_radius=0.017, minor_radius=0.0038, location=c)
        t_ = bpy.context.object
        t_.name = f"CloakRing{q}"
        t_.rotation_euler = (0, math.radians(90), th)
        t_.data.materials.append(mats["pot_plain"])
        out.append(t_)
        rings.append(c + V(0, 0, -0.017))
    a, b = rings
    for k in range(13):
        u = k / 12
        c = a + (b - a) * u + V(0.01, 0, -0.04 * math.sin(math.pi * u))
        bpy.ops.mesh.primitive_torus_add(major_radius=0.0055, minor_radius=0.0016, location=c)
        t_ = bpy.context.object
        t_.name = f"CloakChain{k}"
        t_.rotation_euler = (math.radians(90 if k % 2 else 0), math.radians(90), 0)
        t_.data.materials.append(mats["pot_plain"])
        out.append(t_)
    bb, bf = V(0.02, -0.215, 0.812), V(0.95, -0.22, -0.18).normalized()
    out += build_bearhead(mats, bb, bf, 1.0)
    # мех плаща не лезет в морду: поверхность отжимаем, космы внутри убираем
    cen = bb + bf * 0.05 + V(0, 0, -0.022)
    R = 0.095
    for o in out:
        if o.name in ("BearCloak", "BearCollar"):
            for v in o.data.vertices:
                d = v.co - cen
                if d.length < R:
                    v.co = cen + (d.normalized() if d.length > 1e-6 else V(0, 0, -1)) * R
        elif o.name in ("BearShag", "BearCollarShag"):
            bm = bmesh.new()
            bm.from_mesh(o.data)
            dead = [v for v in bm.verts if (v.co - cen).length < R + 0.01]
            bmesh.ops.delete(bm, geom=dead, context="VERTS")
            bm.to_mesh(o.data)
            bm.free()
    return out


def build_bearhead(mats, base, fwd, S=1.0):
    """Голова медведя: широкий лоб, короткая светлая морда, круглые уши, приоткрытая пасть с клыками, мех."""
    upv = V(0, 0, 1)
    side = fwd.cross(upv).normalized()
    upv = side.cross(fwd).normalized()

    def P(f_, s_, u_):
        return base + (fwd * f_ + side * s_ + upv * u_) * S
    fur = mats["fur"]
    parts = [ball("BearSkull", P(0, 0, 0.008), 0.062 * S, fur, (1.0, 1.08, 0.9))]
    for q in (1, -1):                          # нахмуренные надбровья: внутренние концы ниже
        parts.append(tube(f"BearBrow{q}", [P(0.058, q * 0.008, 0.016), P(0.052, q * 0.03, 0.03), P(0.034, q * 0.052, 0.036)],
                          [0.016 * S, 0.018 * S, 0.014 * S], fur, n=10, NA=12))
        parts.append(tube(f"BearWrinkle{q}", [P(0.085, q * 0.004, 0.002), P(0.075, q * 0.014, 0.006)], [0.005 * S, 0.004 * S],
                          fur, n=6, NA=8))
    parts += [
             tube("BearSnout", [P(0.03, 0, -0.008), P(0.075, 0, -0.02), P(0.11, 0, -0.026), P(0.122, 0, -0.026)],
                  [0.036 * S, 0.03 * S, 0.024 * S, 0.014 * S], fur, n=16, NA=18)]
    for q in (1, -1):
        parts.append(ball(f"BearCheek{q}", P(0.018, q * 0.042, -0.018), 0.036 * S, fur))
    head = join(parts, "BearHead")
    remesh(head, 0.0035, smooth_iter=6, factor=0.5)
    c1, c2, cm = np.array(lin("#76604c")), np.array(lin("#4e3e32")), np.array(lin("#b8a68a"))

    def col(co):
        d = co - base
        f_ = d.dot(fwd) / S
        m = smooth(0.06, 0.09, f_)
        c = c1 * (0.8 + 0.3 * noise.noise(co * 80)) * (1 - 0.3 * smooth(0.2, 0.7, noise.noise(co * 20)))
        c = c * (1 - m) + cm * (0.85 + 0.2 * noise.noise(co * 120)) * m
        c = c * (1 - 0.35 * smooth(0.02, -0.04, d.dot(upv) / S) * (1 - m))
        return tuple(c)
    set_col(head, col)
    out = [head]
    # нос, глаза, уши
    nz = ball("BearNose", P(0.124, 0, -0.014), 0.013 * S, mats["eyewolf"], (1.0, 1.25, 0.8))
    set_col(nz, lambda co: lin("#1a1512"))
    out.append(nz)
    for q in (1, -1):
        out.append(ball(f"BearEye{q}", P(0.064, q * 0.03, 0.018), 0.0065 * S, mats["eyewolf"]))
        out.append(ball(f"BearEyeLid{q}", P(0.064, q * 0.031, 0.022), 0.0085 * S, fur, (1.0, 1.35, 0.55)))
        set_col(out[-1], lambda co: tuple(c2))
        e = ball(f"BearEar{q}", P(-0.018, q * 0.052, 0.046), 0.017 * S, fur, (0.55, 1.0, 1.0))
        set_col(e, lambda co: tuple(c1 * 0.9))
        out.append(e)
        ei = ball(f"BearEarIn{q}", P(-0.011, q * 0.052, 0.046), 0.011 * S, fur, (0.35, 0.8, 0.8))
        set_col(ei, lambda co: lin("#3a2c24"))
        out.append(ei)
    # нижняя челюсть, пасть и клыки
    jaw = tube("BearJaw", [P(0.03, 0, -0.04), P(0.07, 0, -0.056), P(0.1, 0, -0.066)], [0.022 * S, 0.018 * S, 0.012 * S],
               fur, n=12, NA=14)
    set_col(jaw, lambda co: tuple(cm * 0.85))
    out.append(jaw)
    mo = ball("BearMouth", P(0.08, 0, -0.044), 0.019 * S, mats["slime"], (1.7, 0.9, 0.7))
    set_col(mo, lambda co: lin("#5a2a26"))
    out.append(mo)
    for q in (1, -1):
        out.append(cone(f"BearFangU{q}", P(0.106, q * 0.013, -0.03), P(0.108, q * 0.012, -0.052), 0.0042 * S, mats["tooth"], NA=8, n=6))
        out.append(cone(f"BearFangL{q}", P(0.093, q * 0.012, -0.06), P(0.096, q * 0.011, -0.042), 0.0038 * S, mats["tooth"], NA=8, n=6))
        for k in range(3):                     # мелкие резцы и коренные
            f_ = 0.098 - k * 0.012
            out.append(cone(f"BearToothU{q}{k}", P(f_, q * (0.016 + 0.004 * k), -0.03), P(f_, q * (0.016 + 0.004 * k), -0.04),
                            0.0028 * S, mats["tooth"], NA=6, n=4))
    # мех: космы по черепу, щекам и шее
    hrng = random.Random(55)
    for k in range(260):
        az = hrng.uniform(-math.pi, math.pi)
        el = hrng.uniform(-0.6, 1.3)
        dd = fwd * (math.cos(el) * math.cos(az)) + side * (math.cos(el) * math.sin(az)) + upv * math.sin(el)
        if dd.dot(fwd) > 0.35:
            continue
        r0 = P(0, 0, 0.008) + dd * 0.056 * S
        dr = (dd * 0.25 - fwd * 0.85 - upv * 0.15).normalized()
        ln = hrng.uniform(0.012, 0.024) * S * (1 + 0.6 * smooth(0.0, -0.8, dd.dot(fwd)))
        st = tube(f"BearFur{k}", [r0 - dd * 0.004, r0 + dr * ln * 0.5 + dd * 0.002, r0 + dr * ln], [0.0045, 0.0032, 0.0005],
                  fur, n=6, NA=5)
        set_col(st, lambda co, c_=c1 * hrng.uniform(0.7, 1.2): tuple(c_))
        out.append(st)
    return out


def rotm(axis, ang):
    return Matrix.Rotation(ang, 3, axis)


def sitf_make():
    """Посадка верхом: бедро вперёд-вниз и врозь, голень назад под колено. Скиннинг двумя костями на ногу."""
    fl, ab, kn = math.radians(-38), math.radians(50), math.radians(70)
    T = {}
    for sd_ in (1, -1):
        H = V(LEG[0][0], sd_ * LEG[0][1], LEG[0][2])
        K = V(LEG[1][0], sd_ * LEG[1][1], LEG[1][2])
        Rh = rotm("X", sd_ * ab) @ rotm("Y", fl)
        Rt = rotm("X", sd_ * math.radians(10)) @ rotm("Y", math.radians(24))     # голень висит вдоль бока волка
        T[sd_] = (H, K, Rh, Rt)

    def f(p):
        H0 = T[1][0]
        wl = smooth(H0.z + 0.03, H0.z - 0.045, p.z)
        if wl <= 0:
            return p.copy()
        ws = smooth(-0.035, 0.035, p.y)
        acc = V(0, 0, 0)
        for sd_, wgt in ((1, ws), (-1, 1 - ws)):
            if wgt <= 0:
                continue
            H, K, Rh, Rt = T[sd_]
            wk = smooth(K.z + 0.035, K.z - 0.035, p.z)
            ph = H + Rh @ (p - H)
            pk = H + Rh @ (K - H) + Rt @ (p - K)
            acc += (ph * (1 - wk) + pk * wk) * wgt
        return p * (1 - wl) + acc * wl
    return f


def seat_on_wolf(mats):
    """Сажает гоблина на волка: поза ног, подгонка седла по высоте, сам волк со сбруей."""
    f = sitf_make()
    gob = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    for o in gob:
        if not o.name.startswith("Spear"):
            deform(o, f)
    body = bpy.data.objects["Body"]
    zs = [v.co.z for v in body.data.vertices if abs(v.co.y) < 0.06 and -0.13 < v.co.x < -0.01 and v.co.z > 0.3]
    seat = min(zs)
    wolf = build_mount_wolf(mats)
    sad = SADDLE_TOP[0]
    d = V(sad.x - 0.06, 0, sad.z - seat + 0.004)
    for o in gob:
        deform(o, lambda p: p + d)
    bpy.context.scene["seat_d"] = [d.x, d.y, d.z]
    print(f"[gob] seat {seat:.3f} -> saddle {sad.z:.3f}")


SADDLE_TOP = [V(-0.06, 0, 0.64)]


def loft_x(name, stations, mat, NA=40, NZ=60):
    """Туловище зверя: эллипсы вдоль оси x (x, полуширина, полувысота, центр z)."""
    vs, fs = [], []
    xs = [s_[0] for s_ in stations]
    for k in range(NZ + 1):
        x = xs[0] + (xs[-1] - xs[0]) * k / NZ
        w, h, cz = interp([(s_[0], s_[1:]) for s_ in stations], x)
        for j in range(NA):
            a = 2 * math.pi * j / NA
            ca, sa = math.cos(a), math.sin(a)
            yy = w * math.copysign(abs(ca) ** 0.85, ca)
            zz = cz + h * math.copysign(abs(sa) ** 0.9, sa) * (1.0 if sa > 0 else 1.06)
            vs.append(V(x, yy, zz))
    for k in range(NZ):
        for j in range(NA):
            a_, b_ = k * NA + j, k * NA + (j + 1) % NA
            fs.append((a_, b_, b_ + NA, a_ + NA))
    cap0 = len(vs)
    vs.append(V(xs[0] - 0.01, 0, interp([(s_[0], s_[3]) for s_ in stations], xs[0])))
    vs.append(V(xs[-1] + 0.01, 0, interp([(s_[0], s_[3]) for s_ in stations], xs[-1])))
    for j in range(NA):
        fs.append((cap0, (j + 1) % NA, j))
        fs.append((cap0 + 1, NZ * NA + j, NZ * NA + (j + 1) % NA))
    return mesh_obj(name, vs, fs, mat)


def body_tree(o):
    from mathutils.bvhtree import BVHTree
    return BVHTree.FromPolygons([o.matrix_world @ v.co for v in o.data.vertices], [tuple(p_.vertices) for p_ in o.data.polygons])


def build_mount_wolf(mats):
    """Боевой волк наездника: крупный, серый, со шрамами; оскал; седельная шкура, подпруга, нагрудник, уздечка, скатка, сума."""
    fur = mats["fur"]
    out = []
    parts = [loft_x("WolfTorso", [(-0.52, 0.05, 0.06, 0.51), (-0.47, 0.095, 0.1, 0.495), (-0.38, 0.122, 0.13, 0.49),
                                  (-0.25, 0.12, 0.135, 0.485), (-0.1, 0.116, 0.14, 0.48), (0.05, 0.128, 0.158, 0.48),
                                  (0.16, 0.136, 0.176, 0.49), (0.26, 0.116, 0.16, 0.51), (0.33, 0.085, 0.12, 0.555)], fur)]
    parts.append(tube("WolfNeck", [V(0.24, 0, 0.56), V(0.32, 0, 0.61), V(0.39, 0, 0.66), V(0.43, 0, 0.69)],
                      [0.11, 0.1, 0.085, 0.07], fur, n=20, NA=24, ref_side=V(0, 1, 0),
                      bulge=lambda t, th: 0.18 * abs(math.cos(th))))
    LEGS = []
    for q in (1, -1):
        parts += [ball(f"WolfScap{q}", V(0.17, q * 0.1, 0.56), 0.07, fur, (1.0, 0.7, 1.4)),
                  tube(f"WolfFA{q}", [V(0.18, q * 0.1, 0.53), V(0.15, q * 0.102, 0.4), V(0.13, q * 0.096, 0.31)],
                       [0.075, 0.062, 0.052], fur, n=14, NA=16),
                  tube(f"WolfFB{q}", [V(0.13, q * 0.096, 0.31), V(0.145, q * 0.09, 0.19), V(0.162, q * 0.088, 0.085)],
                       [0.05, 0.038, 0.03], fur, n=14, NA=14),
                  tube(f"WolfFC{q}", [V(0.162, q * 0.088, 0.085), V(0.178, q * 0.088, 0.05), V(0.19, q * 0.088, 0.032)],
                       [0.03, 0.032, 0.036], fur, n=8, NA=14),
                  ball(f"WolfFPaw{q}", V(0.205, q * 0.088, 0.03), 0.05, fur, (1.25, 1.0, 0.7)),
                  ball(f"WolfThigh{q}", V(-0.36, q * 0.098, 0.45), 0.09, fur, (1.1, 0.62, 1.25)),
                  tube(f"WolfHA{q}", [V(-0.35, q * 0.1, 0.5), V(-0.3, q * 0.108, 0.39), V(-0.27, q * 0.108, 0.31)],
                       [0.085, 0.07, 0.054], fur, n=14, NA=16),
                  tube(f"WolfHB{q}", [V(-0.27, q * 0.108, 0.31), V(-0.33, q * 0.1, 0.21), V(-0.385, q * 0.096, 0.13)],
                       [0.05, 0.038, 0.03], fur, n=14, NA=14),
                  tube(f"WolfHC{q}", [V(-0.385, q * 0.096, 0.13), V(-0.37, q * 0.095, 0.07), V(-0.35, q * 0.095, 0.035)],
                       [0.03, 0.032, 0.036], fur, n=8, NA=14),
                  ball(f"WolfHPaw{q}", V(-0.33, q * 0.095, 0.03), 0.048, fur, (1.25, 1.0, 0.7))]
        LEGS += [(V(0.205, q * 0.088, 0.03), 0.05), (V(-0.33, q * 0.095, 0.03), 0.048)]
    body = join(parts, "WolfBody")
    remesh(body, 0.0045, smooth_iter=8, factor=0.5)
    g1, g2, g3, scar = (np.array(lin(c)) for c in ("#76726c", "#4e4b48", "#a29d95", "#8a4038"))

    def wcol(co):
        top = smooth(0.45, 0.62, co.z) * smooth(-0.55, 0.0, co.x)
        c = g1 * (0.85 + 0.25 * noise.noise(co * 25)) * (1 - 0.45 * top) + g2 * 0.45 * top
        light = smooth(0.42, 0.3, co.z) + smooth(0.2, 0.05, co.z) * 0.5
        c = c * (1 - 0.5 * min(1, light)) + g3 * 0.5 * min(1, light)
        sc = smooth(0.93, 0.99, abs(math.sin(noise.noise(co * V(6, 6, 3)) * 7 + co.x * 30)))
        sc *= smooth(0.1, 0.4, noise.noise(co * 4 + V(7, 1, 3)))
        return tuple(c * (1 - 0.6 * sc) + scar * 0.6 * sc)
    set_col(body, wcol)
    out.append(body)
    # когти и пальцы
    for k, (pc, pr) in enumerate(LEGS):
        for t in range(4):
            yy = (t - 1.5) * pr * 0.42
            tc = pc + V(pr * 1.1, yy, -0.008)
            out.append(ball(f"WolfToe{k}{t}", tc, pr * 0.32, fur, (1.2, 1.0, 0.85)))
            set_col(out[-1], lambda co: tuple(g1 * 0.9))
            out.append(cone(f"WolfClaw{k}{t}", tc + V(pr * 0.25, 0, 0), tc + V(pr * 0.65, 0, -0.016), pr * 0.14, mats["claw"], NA=8, n=6,
                            bend=V(0, 0, -0.003)))
    # хвост
    tail = tube("WolfTail", [V(-0.48, 0, 0.56), V(-0.56, 0, 0.53), V(-0.62, 0, 0.44), V(-0.64, 0, 0.33)],
                [0.04, 0.045, 0.04, 0.012], fur, n=20, NA=14)
    set_col(tail, lambda co: tuple(g1 * (0.8 + 0.3 * noise.noise(co * 30))))
    out.append(tail)
    # голова
    out += build_mount_head(mats, V(0.42, 0, 0.7), V(1, 0, -0.28).normalized(), cols=("#77736d", "#4a4744", "#a8a399"))
    # мех: космы по хребту, воротник на шее, грудь, брюхо, задняя сторона лап, хвост
    tree = body_tree(body)
    hr = random.Random(321)

    def strand(name, p, n, ln, wid, col, droop=0.6):
        flow = V(-1.0, 0, -0.55) - n * n.dot(V(-1.0, 0, -0.55))
        flow = flow.normalized() if flow.length > 1e-4 else V(0, 0, -1)
        dr = (n * (1 - droop) + flow * droop).normalized()
        g_ = V(0, 0, -ln * 0.25)
        o = tube(name, [p - n * 0.004, p + dr * ln * 0.35 + n * 0.005, p + dr * ln * 0.7 + g_ * 0.5, p + dr * ln + g_],
                 [wid, wid * 0.8, wid * 0.5, wid * 0.08], fur, n=8, NA=5)
        set_col(o, lambda co, c_=col: tuple(c_))
        return o
    nst = 0
    for k in range(2600):
        x = hr.uniform(-0.55, 0.45)
        a = hr.uniform(0, 2 * math.pi)
        cz = 0.5 + 0.12 * smooth(0.2, 0.45, x)
        dv = V(0, math.cos(a), math.sin(a))
        org = V(x, 0, cz)
        loc, nrm, idx, dist = tree.ray_cast(org + dv * 0.4, -dv, 0.5)
        if loc is None:
            continue
        zone = 0.0
        if x > 0.2:
            zone = 1.0                                      # грива на шее
        elif loc.z < 0.4:
            zone = 0.8                                      # брюхо
        elif loc.z > 0.6:
            zone = 0.3
        if hr.random() > 0.05 + 0.95 * zone:
            continue
        ln = hr.uniform(0.022, 0.045) * (1 + 0.9 * zone)
        top = smooth(0.45, 0.62, loc.z) * smooth(-0.55, 0.0, loc.x)
        col = (g1 * (1 - 0.45 * top) + g2 * 0.45 * top) * hr.uniform(0.75, 1.2)
        if loc.z < 0.4:
            col = g3 * hr.uniform(0.75, 1.05)
        out.append(strand(f"WolfFur{nst}", loc, nrm, ln * 1.2, hr.uniform(0.007, 0.012), col, droop=0.85 if loc.z > 0.4 else 0.92))
        nst += 1
    for k in range(160):                                   # хвост пушистый
        u = hr.uniform(0.0, 1.0)
        c = interp([(0, V(-0.48, 0, 0.56)), (0.33, V(-0.56, 0, 0.53)), (0.66, V(-0.62, 0, 0.44)), (1.0, V(-0.64, 0, 0.33))], u)
        a = hr.uniform(0, 2 * math.pi)
        n = V(hr.uniform(-0.4, 0.4), math.cos(a), math.sin(a)).normalized()
        out.append(strand(f"WolfTailFur{k}", c + n * 0.035, n, hr.uniform(0.04, 0.07), 0.01, g1 * hr.uniform(0.7, 1.15), 0.5))
    out += build_wolf_harness(mats, body, tree)
    coll = bpy.data.collections.get("NoLine") or bpy.data.collections.new("NoLine")
    if coll.name not in bpy.context.scene.collection.children:
        bpy.context.scene.collection.children.link(coll)
    for o in out:                                         # мех без чернильного контура, иначе ёж
        if o.name.startswith(("WolfFur", "WolfTailFur", "WolfRuff", "PadFur")):
            coll.objects.link(o)
            bpy.context.scene.collection.objects.unlink(o)
    return out


def build_mount_head(mats, base, fwd, S=1.0, cols=("#8e8b87", "#5a5754", "#c4bfb6"), hood=False, name="Wolf"):
    """Голова волка: широкий лоб, нахмуренные надбровья, длинная морда, оскал с рядами зубов, жёлтые глаза, острые уши.
    hood=True — для капюшона: без нижней челюсти, только верхние клыки."""
    before = {o.name for o in bpy.context.scene.objects}
    out = _mount_head(mats, base, fwd, cols, hood, name)
    if S != 1.0:
        for o in new_objs(before):
            deform(o, lambda p: base + (p - base) * S)
    return out


def _mount_head(mats, base, fwd, cols, hood, name):
    fur = mats["fur"]
    upv = V(0, 0, 1)
    side = fwd.cross(upv).normalized()
    upv = side.cross(fwd).normalized()

    def P(f_, s_, u_):
        return base + fwd * f_ + side * s_ + upv * u_
    parts = [ball("WHSkull", P(0, 0, 0.01), 0.07, fur, (1.15, 1.0, 0.85))]
    for q in (1, -1):
        parts += [ball(f"WHCheek{q}", P(0.02, q * 0.05, -0.022), 0.045, fur),
                  tube(f"WHBrow{q}", [P(0.07, q * 0.01, 0.022), P(0.062, q * 0.032, 0.038), P(0.045, q * 0.055, 0.04)],
                       [0.013, 0.016, 0.013], fur, n=10, NA=12),
                  tube(f"WHLip{q}", [P(0.06, q * 0.038, -0.045), P(0.12, q * 0.03, -0.05), P(0.175, q * 0.018, -0.05)],
                       [0.014, 0.012, 0.009], fur, n=10, NA=10)]
    parts.append(tube("WHSnout", [P(0.04, 0, -0.004), P(0.1, 0, -0.018), P(0.16, 0, -0.026), P(0.195, 0, -0.03)],
                      [0.045, 0.034, 0.025, 0.017], fur, n=20, NA=20))
    for k in range(3):                                     # складки оскала на переносице
        x = 0.085 + 0.016 * k
        parts.append(tube(f"WHWrinkle{k}", [P(x, -0.022, 0.0), P(x + 0.004, 0, 0.006 - 0.002 * k), P(x, 0.022, 0.0)],
                          [0.004, 0.005, 0.004], fur, n=8, NA=8))
    head = join(parts, name + "Head")
    remesh(head, 0.003, smooth_iter=6, factor=0.5)
    g1, g2, g3 = (np.array(lin(c_)) for c_ in cols)
    scar = np.array(lin("#9a4a40"))

    def col(co):
        d = co - base
        f_, s_, u_ = d.dot(fwd), d.dot(side), d.dot(upv)
        c = g1 * (0.82 + 0.28 * noise.noise(co * 60))
        c = c * (1 - 0.4 * smooth(0.0, 0.05, u_) * smooth(0.12, 0.0, f_)) + g2 * 0.4 * smooth(0.0, 0.05, u_) * smooth(0.12, 0.0, f_)
        lt = smooth(-0.015, -0.04, u_)
        c = c * (1 - 0.6 * lt) + g3 * 0.6 * lt
        lip = smooth(0.012, 0.0, abs(u_ + 0.052)) * smooth(0.05, 0.08, f_)
        c = c * (1 - 0.8 * lip) + np.array(lin("#2a2220")) * 0.8 * lip
        sc = smooth(0.004, 0.0, abs(s_ - 0.02 - 0.3 * (f_ - 0.03))) * smooth(-0.01, 0.0, f_) * smooth(0.09, 0.06, f_) * smooth(0.0, 0.02, u_)
        return tuple(c * (1 - 0.7 * sc) + scar * 0.7 * sc)
    set_col(head, col)
    out = [head]
    if hood:
        for q in (1, -1):
            b0 = P(0.165, q * 0.02, -0.048)
            out.append(cone(f"{name}FangU{q}", b0, b0 - upv * 0.034 + fwd * 0.004, 0.0055, mats["tooth"], NA=8, n=6))
            for k in range(4):
                b0 = P(0.08 + 0.02 * k, q * (0.03 - 0.003 * k), -0.05)
                out.append(cone(f"{name}Tooth{q}{k}", b0, b0 - upv * 0.013, 0.0035, mats["tooth"], NA=6, n=4))
    jaw = None if hood else tube("WolfJaw", [P(0.03, 0, -0.058), P(0.1, 0, -0.082), P(0.165, 0, -0.092), P(0.18, 0, -0.092)],
               [0.03, 0.022, 0.014, 0.008], fur, n=16, NA=14)
    if jaw is not None:
        set_col(jaw, lambda co: tuple(g3 * 0.85))
        out.append(jaw)
    mo = None if hood else ball("WolfMouth", P(0.105, 0, -0.068), 0.06, mats["slime"], (1.0, 0.42, 0.28))
    if mo is not None:
        for v in mo.data.vertices:                              # пасть вдоль морды
            d = v.co - P(0.105, 0, -0.068)
            v.co = P(0.105, 0, -0.068) + fwd * d.x + side * d.y + upv * d.z
        set_col(mo, lambda co: lin("#5a2424"))
        out.append(mo)
    for q in ((1, -1) if not hood else ()):
        for k in range(6):                                 # верхний ряд
            f_ = 0.08 + 0.018 * k
            ln = 0.03 if k == 5 else 0.012
            b0 = P(f_, q * (0.03 - 0.0025 * k), -0.05)
            out.append(cone(f"WolfToothU{q}{k}", b0, b0 - upv * ln + fwd * 0.003, 0.0045 if k == 5 else 0.003, mats["tooth"], NA=8, n=6))
        for k in range(5):                                 # нижний ряд
            f_ = 0.08 + 0.018 * k
            ln = 0.022 if k == 4 else 0.01
            b0 = P(f_, q * (0.026 - 0.0025 * k), -0.08 - 0.002 * k)
            out.append(cone(f"WolfToothL{q}{k}", b0, b0 + upv * ln, 0.004 if k == 4 else 0.0028, mats["tooth"], NA=8, n=6))
        out.append(tube(f"WolfGumU{q}", [P(0.07, q * 0.031, -0.048), P(0.18, q * 0.016, -0.05)], [0.006, 0.005], mats["slime"],
                        n=8, NA=8))
        set_col(out[-1], lambda co: lin("#7a3434"))
    nz = ball(name + "Nose", P(0.198, 0, -0.022), 0.02, mats["eyewolf"], (1.0, 1.2, 0.8))
    set_col(nz, lambda co: lin("#141212"))
    out.append(nz)
    for q in (1, -1):
        ey = ball(f"{name}Eye{q}", P(0.068, q * 0.042, 0.016), 0.0095, mats["eyewolf"])
        set_col(ey, lambda co: lin("#d8a830" if not hood else "#2a2018"))
        out.append(ey)
        pu = ball(f"{name}Pupil{q}", P(0.0765, q * 0.045, 0.016), 0.0042, mats["eyewolf"], (0.6, 1.0, 1.0))
        set_col(pu, lambda co: lin("#100c08"))
        out.append(pu)
        lid = tube(f"WolfLid{q}", [P(0.07, q * 0.03, 0.026), P(0.068, q * 0.052, 0.022)], [0.006, 0.005], fur, n=6, NA=8)
        set_col(lid, lambda co: tuple(g2))
        out.append(lid)
        e0 = P(-0.025, q * 0.045, 0.048)
        ear = cone(f"WolfEar{q}", e0, e0 + (upv * 0.075 - fwd * 0.02 + side * q * 0.018), 0.03, fur, NA=12, n=8)
        for v in ear.data.vertices:
            d = v.co - e0
            v.co = e0 + d - fwd * d.dot(fwd) * 0.55
        set_col(ear, lambda co: tuple(g1 * 0.85))
        out.append(ear)
        ein = cone(f"WolfEarIn{q}", e0 + fwd * 0.007, e0 + fwd * 0.007 + (upv * 0.06 - fwd * 0.016 + side * q * 0.015), 0.018, fur, NA=10, n=6)
        for v in ein.data.vertices:
            d = v.co - e0
            v.co = e0 + d - fwd * d.dot(fwd) * 0.7
        set_col(ein, lambda co: lin("#3a3030"))
        out.append(ein)
    hr = random.Random(77)
    for k in range(240):                                    # воротник на щеках и затылке
        az = hr.uniform(-math.pi, math.pi)
        el = hr.uniform(-0.9, 1.2)
        dd = fwd * (math.cos(el) * math.cos(az)) + side * (math.cos(el) * math.sin(az)) + upv * math.sin(el)
        if dd.dot(fwd) > 0.25:
            continue
        r0 = P(0, 0, 0.0) + dd * 0.066
        dr = (dd * 0.4 - fwd * 0.8 - upv * 0.2).normalized()
        ln = hr.uniform(0.02, 0.045) * (1 + 0.6 * smooth(0.0, -0.7, dd.dot(fwd)))
        st = tube(f"{name}Ruff{k}", [r0 - dd * 0.004, r0 + dr * ln * 0.5 + dd * 0.004, r0 + dr * ln], [0.007, 0.005, 0.0008], fur, n=6, NA=5)
        set_col(st, lambda co, c_=g1 * hr.uniform(0.75, 1.2): tuple(c_))
        out.append(st)
    return out


def surf_ring(tree, center, e1, e2, n=48, off=0.006, R=0.5):
    pts = []
    for j in range(n + 1):
        a = 2 * math.pi * j / n
        dv = e1 * math.cos(a) + e2 * math.sin(a)
        loc, nrm, idx, dist = tree.ray_cast(center + dv * R, -dv, R)
        pts.append((loc if loc is not None else center + dv * 0.1) + dv * off)
    return pts


def flat_band(name, pts, width, normal_fn, mat, col):
    vs, fs = [], []
    for i, p in enumerate(pts):
        a = pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]
        nrm = normal_fn(p)
        bi = a.cross(nrm).normalized()
        vs += [p - bi * width / 2, p + bi * width / 2]
    for i in range(len(pts) - 1):
        fs.append((2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2))
    o = mesh_obj(name, vs, fs, mat)
    so = o.modifiers.new("Thick", "SOLIDIFY")
    so.thickness = 0.004
    so.offset = 1.0
    c = np.array(lin(col))
    set_col(o, lambda co: tuple(c * (0.8 + 0.3 * noise.noise(co * 80))))
    return o


def build_wolf_harness(mats, body, tree):
    out = []
    lea = "#5a4030"
    # седельная шкура: светлая, с бахромой, по спине
    NXs, NYs = 26, 22
    vs, fs, cl = [], [], []
    pc1, pc2 = np.array(lin("#9a8a74")), np.array(lin("#6e604e"))
    for i in range(NXs + 1):
        x = -0.24 + 0.32 * i / NXs
        for j in range(NYs + 1):
            yy = -0.2 + 0.4 * j / NYs
            org = V(x, yy * 0.4, 0.9)
            dv = (V(0, yy, -0.45)).normalized()
            loc, nrm, idx, dist = tree.ray_cast(org, dv, 1.0)
            if loc is None:
                loc, nrm = V(x, yy, 0.5), V(0, 0, 1)
            edge = max(abs(yy) / 0.2, abs(x + 0.08) / 0.16)
            vs.append(loc + nrm * (0.012 + 0.004 * noise.noise(loc * 40)))
            cl.append(pc1 * (1 - 0.5 * smooth(0.6, 1.0, edge)) * (0.8 + 0.3 * noise.noise(loc * 50)) + pc2 * 0.5 * smooth(0.6, 1.0, edge))
    for i in range(NXs):
        for j in range(NYs):
            a_ = i * (NYs + 1) + j
            fs.append((a_, a_ + NYs + 1, a_ + NYs + 2, a_ + 1))
    pad = mesh_obj("SaddlePad", vs, fs, mats["fur"])
    ca = pad.data.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    for k, c in enumerate(cl):
        ca.data[k].color = (*c, 1)
    so = pad.modifiers.new("Thick", "SOLIDIFY")
    so.thickness = 0.012
    so.offset = -1.0
    out.append(pad)
    top = max((v.co for v in pad.data.vertices if abs(v.co.y) < 0.03 and -0.1 < v.co.x < -0.02), key=lambda v: v.z)
    SADDLE_TOP[0] = V(-0.06, 0, top.z)
    hr = random.Random(5)
    for k in range(260):                                  # бахрома шкуры
        i = hr.choice((0, NXs)) if hr.random() < 0.3 else hr.randrange(NXs + 1)
        j = hr.choice((0, NYs)) if i not in (0, NXs) else hr.randrange(NYs + 1)
        p = vs[i * (NYs + 1) + j]
        dn = V(hr.uniform(-0.3, 0.3), math.copysign(0.5, p.y), -1).normalized()
        st = tube(f"PadFur{k}", [p, p + dn * 0.02, p + dn * 0.04 + V(0, 0, -0.01)], [0.007, 0.005, 0.0008], mats["fur"], n=6, NA=5)
        set_col(st, lambda co, c_=pc1 * hr.uniform(0.65, 1.1): tuple(c_))
        out.append(st)
    # подпруга и нагрудник
    rng_ = surf_ring(tree, V(0.04, 0, 0.47), V(0, 1, 0), V(0, 0, 1), n=64, off=0.017)
    out.append(flat_band("Girth", rng_, 0.032, lambda p: (p - V(0.04, 0, 0.47)).normalized(), mats["leather"], lea))
    br = []
    for j in range(41):
        a = math.radians(-115 + 230 * j / 40)
        dv = V(math.cos(a), math.sin(a), -0.25).normalized()
        c0 = V(0.06, 0, 0.53)
        loc, nrm, idx, dist = tree.ray_cast(c0 + dv * 0.6, -dv, 0.6)
        br.append((loc if loc is not None else c0 + dv * 0.15) + dv * 0.012)
    out.append(flat_band("Breast", br, 0.028, lambda p: (p - V(0.06, 0, 0.5)).normalized(), mats["leather"], lea))
    for q in (1, -1):                                      # кольца на стыке нагрудника и подпруги
        p = br[0] if q < 0 else br[-1]
        bpy.ops.mesh.primitive_torus_add(major_radius=0.016, minor_radius=0.004, location=p + V(0, q * 0.006, 0))
        t_ = bpy.context.object
        t_.name = f"HarnessRing{q}"
        t_.rotation_euler = (math.radians(90), 0, 0)
        t_.data.materials.append(mats["pot_plain"])
        out.append(t_)
    # уздечка: ремень вокруг морды, нащёчные к затылку, поводья
    hb, hf = V(0.42, 0, 0.7), V(1, 0, -0.28).normalized()
    hs = hf.cross(V(0, 0, 1)).normalized()
    hu = hs.cross(hf).normalized()
    htree = body_tree(bpy.data.objects["WolfHead"])  # голова скакуна
    nb_c = hb + hf * 0.13 + hu * -0.02
    nb = surf_ring(htree, nb_c, hs, hu, n=40, off=0.006, R=0.2)
    out.append(flat_band("Noseband", nb, 0.016, lambda p: (p - nb_c).normalized(), mats["leather"], lea))
    for q in (1, -1):
        a = hb + hf * 0.13 + hs * (q * 0.034) + hu * -0.02
        b_ = hb + hf * -0.035 + hs * (q * 0.062) + hu * 0.01
        c_ = hb + hf * -0.04 + hu * 0.07
        pts = []
        for k in range(21):
            u = k / 20
            p = (a * (1 - u) + b_ * u) if u < 1 else b_
            pts.append(p)
        pts += [b_ + (c_ - b_) * (k / 10) for k in range(1, 11)]
        proj = []
        for p in pts:
            dv = (p - (hb + hf * 0.03)).normalized()
            loc, nrm, idx, dist = htree.ray_cast(hb + hf * 0.03 + dv * 0.3, -dv, 0.3)
            proj.append((loc if loc is not None else p) + dv * 0.007)
        out.append(flat_band(f"Cheek{q}", proj, 0.014, lambda p: (p - (hb + hf * 0.03)).normalized(), mats["leather"], lea))
        ring_c = proj[0]
        bpy.ops.mesh.primitive_torus_add(major_radius=0.012, minor_radius=0.003, location=ring_c)
        t_ = bpy.context.object
        t_.name = f"BitRing{q}"
        t_.rotation_euler = (math.radians(90), 0, 0)
        t_.data.materials.append(mats["pot_plain"])
        out.append(t_)
        # повод висит дугой к седлу
        e = V(-0.02, q * 0.13, 0.6)
        rein = [ring_c + (e - ring_c) * u + V(0, 0, -0.09 * math.sin(math.pi * u)) for u in [k / 24 for k in range(25)]]
        o = tube(f"Rein{q}", rein, [0.0045] * 3, mats["leather"], n=48, NA=8)
        set_col(o, lambda co: lin(lea))
        out.append(o)
    # скатка за седлом и сума сбоку
    z0 = max((v.co.z for v in pad.data.vertices if v.co.x < -0.2 and abs(v.co.y) < 0.03), default=0.62)
    rc = V(-0.27, 0, z0 + 0.04)
    roll = tube("Bedroll", [rc + V(0, -0.15, 0), rc + V(0, 0.15, 0)], [0.042, 0.042], mats["cloth"], n=12, NA=28, ref_side=V(1, 0, 0))
    set_col(roll, lambda co: tuple(np.array(lin("#7a5a44")) * (0.75 + 0.35 * abs(math.sin(math.atan2(co.z - rc.z, co.x - rc.x) * 3
                                                                                              + math.hypot(co.z - rc.z, co.x - rc.x) * 160)))))
    out.append(roll)
    for q in (-0.09, 0.09):
        ring = [rc + V(0.045 * math.cos(a), q, 0.045 * math.sin(a)) for a in [2 * math.pi * k / 24 for k in range(25)]]
        o = tube(f"RollStrap{q}", ring, [0.005] * 3, mats["strap_flat"], n=48, NA=8, ref_side=V(0, 1, 0),
                 bulge=lambda t, th: 0.9 * abs(math.cos(th)))
        set_col(o, lambda co: lin(lea))
        out.append(o)
    sb = ball("SaddleBag", V(-0.13, 0.145, 0.5), 0.07, mats["leather"], (1.0, 0.45, 0.85))
    set_col(sb, lambda co: tuple(np.array(lin("#6a4e3a")) * (0.8 + 0.3 * noise.noise(co * 40))))
    out.append(sb)
    fl = tube("SaddleBagFlap", [V(-0.18, 0.17, 0.56), V(-0.13, 0.178, 0.565), V(-0.08, 0.17, 0.56)], [0.012, 0.014, 0.012],
              mats["leather"], n=10, NA=10)
    set_col(fl, lambda co: lin("#5a4030"))
    out.append(fl)
    return out


def frng_u(k):
    return 0.85 + 0.3 * ((k * 0.37) % 1.0)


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
        eyewolf=mat_plain("EyeWolf", "#2a2014", 0.1, 0.6, coat=1.0),
        slime=mat_plain("Slime", "#d8dccf", 0.05, 0.6, coat=1.0),
        flame=mat_emit("Flame", "#ff6a10", 0.75),
        flame_core=mat_emit("FlameCore", "#ffc040", 1.0),
        clay=mat_attr("Clay", rough=0.8, spec=0.2, bump_scale=200, bump=0.3),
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
    elif hg == "wolfhood":
        build_wolfhood(mats)
    elif hg == "crown":
        build_crown(mats)
    if "drool" in CFG.get("props", []):
        build_drool(mats)
    if CFG.get("hair") in ("wild", "white", "long", "mane", "mane_long"):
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
    if "fangneck" in props:
        build_fangneck(mats)
    if "ropecoil" in props:
        build_ropecoil(mats, 1)
    if "xstraps" in props:
        build_xstraps(mats)
    if "gourds" in props:
        build_gourds(mats)
    if CFG.get("head") == "wolfhood":
        build_pelt_cape(mats)
    if "orc_gear" in props:
        build_orc_gear(mats)
    if "lamellar" in props:
        build_lamellar(mats)
    if "bearcloak" in props:
        build_bearcloak(mats)
    for o in new_objs(before):
        deform(o, bend)
    before = {o.name for o in bpy.context.scene.objects}
    if "club" in props:
        build_club(mats)
    if "knife" in props:
        build_knife(mats, -1)
    if "spear" in props:
        build_spear(mats, -1)
    if "rspear" in props:
        build_rider_spear(mats, -1)
    if "needle" in props:
        build_needle(mats, -1)
    if "staff" in props:
        build_staff(mats, -1)
    if "cknife" in props:
        build_cknife(mats, -1)
    if "torch" in props:
        build_torch(mats, -1)
    if "club_spiked" in props:
        build_spiked_club(mats, -1)
    for o in new_objs(before):
        deform(o, armf(-1))
    before = {o.name for o in bpy.context.scene.objects}
    if "sling" in props:
        build_sling(mats, 1)
    if "shield" in props:
        build_shield(mats, 1)
    if "baton" in props:
        build_baton(mats, 1)
    for o in new_objs(before):
        deform(o, armf(1))
    if "orc_gear" in props:
        build_bracers(mats)
    if "boots" in props:
        build_boots(mats)
    if "wraps_arm" in props or "wraps_leg" in props:
        build_wraps(mats, "wraps_arm" in props, "wraps_leg" in props)
    # когти на пальцах ног
    for k, (tip, d, r0) in enumerate(TOES):
        cone(f"ToeClaw{k}", tip - d * 0.005, tip + d * 0.02 + V(0, 0, -0.009), r0 * 0.68, mats["claw"], NA=8, n=6,
             bend=V(0, 0, 0.002))
    if CFG.get("rider"):
        seat_on_wolf(mats)
    S = CFG.get("scale", 1.0)
    if S != 1.0:
        for o in bpy.context.scene.objects:
            deform(o, lambda p: p * S)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, f"gob_{CASTE}_geo.blend"))
    print(f"[gob] {CASTE}: geometry saved, polys {sum(len(o.data.polygons) for o in bpy.context.scene.objects if o.type == 'MESH')}")


if __name__ == "__main__":
    main()
