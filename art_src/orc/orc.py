"""Орк-рубака по мастер-листу ChatGPT (art_src/orc/ref/master_rubaka.png).

Строится в единицах «рост = 1» (подошва 0, макушка 1), в конце масштаб ORC_SCALE (по умолчанию 2.0 —
на голову выше человека в единицах гоблинов). Помощники, голова (череп, глаза, клыки, уши) и одежда-оболочки
берутся из goblin.py (каста orcbase): голова лепится в пространстве гоблина и переносится на шею орка.

python3 -I orc.py            → orc_rub_geo.blend
"""
import math
import os
import random
import sys

os.environ["GOB_CASTE"] = os.environ.get("GOB_CASTE", "orcbase")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "gob"))
import goblin as G  # noqa: E402

import bpy  # noqa: E402
import bmesh  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Matrix, Vector, noise  # noqa: E402
from mathutils.bvhtree import BVHTree  # noqa: E402

V, tube, sweep, ball, muscle, join, remesh = G.V, G.tube, G.sweep, G.ball, G.muscle, G.join, G.remesh
set_col, lin, interp, smooth, catmull, frames_along, cone, mesh_obj = (G.set_col, G.lin, G.interp, G.smooth, G.catmull,
                                                                      G.frames_along, G.cone, G.mesh_obj)
OUT = os.environ.get("ORC_OUT", os.path.join(HERE, "orc_rub_geo.blend"))
SCALE = float(os.environ.get("ORC_SCALE", "2.0"))

# ---------------------------------------------------------------- пропорции по листу (рост = 1)
SPINE = [("pelvis", (0.0, 0.52)), ("belly", (0.006, 0.62)), ("waist", (0.004, 0.70)), ("chest", (-0.002, 0.785)),
         ("upper", (-0.008, 0.835)), ("neck0", (0.012, 0.872)), ("neck1", (0.02, 0.91)), ("neck2", (0.028, 0.95))]
TSEC = [(0.094, 0.072, 0.0), (0.085, 0.07, 0.004), (0.084, 0.068, 0.002), (0.114, 0.074, -0.004), (0.104, 0.062, -0.004),
        (0.043, 0.045, 0.0), (0.037, 0.041, 0.0), (0.028, 0.03, 0.0)]
LEG = [(0.0, 0.072, 0.52), (0.014, 0.088, 0.3), (0.004, 0.104, 0.078), (0.1, 0.12, 0.02)]
ARM = {s: [V(-0.004, s * 0.124, 0.822), V(0.0, s * 0.15, 0.70), V(0.042, s * 0.172, 0.585)] for s in (1, -1)}
FIST_S = 0.86
CASTE = os.environ.get("ORC_CASTE", "rubaka")
CC = dict(
    rubaka=dict(vest="vest", straps="x", bosses=True, paul=[(-1, 1.0)], skirt="strips", cloth=True, weapon="cleaver", pose="hang",
                hair="topknot", boots="wrap", necklace=True, bracers=True),
    latnik=dict(vest="vest", straps=None, bosses=False, paul=[(-1, 1.32), (1, 1.32)], skirt="strips", cloth=True, weapon="hammer",
                pose="hammer", hair="topknot", boots="greave", necklace=False, bracers=False, armor=True, helm=True, shield=True),
    berserk=dict(vest=None, straps=None, bosses=False, paul=[], skirt="fur", cloth=True, weapon="axes", pose="hang", hair="mohawk",
                 boots="low", necklace=True, bracers=True, paint=True),
    metatel=dict(vest="vest", straps="one", bosses=False, paul=[(1, 1.0)], skirt="strips", cloth=True, weapon="javelin", pose="spear",
                 hair="topknot", boots="wrap", necklace=True, bracers=True, quiver=True, belt_axes=True),
    psar=dict(vest="apron", straps=None, bosses=True, paul=[], skirt="strips", cloth=False, weapon="whip", pose="leash",
              hair="topknot", boots="wrap", necklace=True, bracers=True, chains=True, hounds=2),
    nadsmotr=dict(vest="vest", straps="one", bosses=True, paul=[], skirt="strips", cloth=True, weapon="whip", pose="hang",
                  hair="topknot", boots="wrap", necklace=False, bracers=True, collar_spikes=True, shackles=True, goblins=2),
    baraban=dict(vest="vest", straps="one", bosses=True, paul=[], skirt="fur", cloth=True, weapon="sticks", pose="drum",
                 hair="long", hair_col="#1a1714", boots="wrap", necklace=True, bracers=True, drum=True, headdress=True,
                 cloak=dict(z_top=0.885, hem=0.55, arc=(0.8, 2.0), wide=0.95, strands=500)),
    shaman=dict(vest=None, straps=None, bosses=False, paul=[], skirt="fur", skirt_len=(0.05, 0.12), cloth=False, weapon="staff",
                pose="staff", hair="long", hair_col="#8a8478", full_cap=True, boots="low", necklace=False, skulls_neck=True, bracers=False, paint=True,
                face_paint=True, cloak=dict(z_top=0.885, hem=0.42, arc=(0.65, 1.75), wide=1.0, col=("#6a5a48", "#4a3e32"), strands=800),
                hunch=0.56),
    vozhd=dict(vest="vest", straps="x", bosses=True, paul=[], skirt="strips", cloth=True, weapon="greatcleaver", pose="hang",
               hair="long", boots="wrap", necklace=False, bracers=True, skull_helm=True, belt_trophies=True, scale=2.36,
               cloak=dict(z_top=0.885, hem=0.4, arc=(0.55, 1.9), wide=1.08, strands=1100)),
)
KC = CC[CASTE]
if "ORC_SCALE" not in os.environ:
    SCALE = KC.get("scale", 2.0)
RUST_S = 55.0 if KC.get("armor") else 22.0
if "ORC_OUT" not in os.environ and CASTE != "rubaka":
    OUT = os.path.join(HERE, f"orc_{CASTE}_geo.blend")
_SH = {s: ARM[s][0] for s in (1, -1)}
POSE = {"hammer": {1: [_SH[1], V(0.064, 0.138, 0.70), V(0.152, 0.05, 0.635)],
                   -1: [_SH[-1], V(0.064, -0.138, 0.712), V(0.156, -0.046, 0.672)]},
        "spear": {-1: [_SH[-1], V(0.006, -0.162, 0.702), V(0.104, -0.17, 0.668)]},
        "leash": {1: [_SH[1], V(0.04, 0.158, 0.70), V(0.112, 0.178, 0.605)]},
        "drum": {-1: [_SH[-1], V(0.05, -0.152, 0.712), V(0.13, -0.115, 0.79)], 1: [_SH[1], V(0.03, 0.166, 0.70), V(0.092, 0.198, 0.79)]},
        "staff": {1: [_SH[1], V(0.006, 0.162, 0.702), V(0.104, 0.17, 0.668)]}}
for s_, pts_ in POSE.get(KC["pose"], {}).items():
    ARM[s_] = pts_
CHIN, TOP = 0.902, 1.0
SKULL_BACK_X = -0.013
HEAD_NARROW = 0.96                 # голова у орка длиннее и уже гоблинской

# пространство гоблина живёт своими глобалами: подменяем ось тела для оболочек одежды
G.SPINE = SPINE
G.TSEC = TSEC
G.TSW = G.TSD = 1.0
G.MUSC = 1.0
G.CFG["fist_s"] = FIST_S
G.GRIP.clear()
G.GRIP.update({-1: (0.4, -0.28), 1: (0.18, 0.02)})
G.HAND_DIR.clear()
if KC["pose"] == "hammer":
    G.GRIP.update({1: (0.0, 0.0), -1: (0.0, 0.0)})
    G.HAND_DIR.update({1: True, -1: True})
elif KC["pose"] == "spear":
    G.GRIP.update({-1: (0.0, 0.0)})
    G.HAND_DIR.update({-1: True})
elif KC["pose"] == "drum":
    G.GRIP.update({1: (0.0, 0.0), -1: (0.0, 0.0)})
    G.HAND_DIR.update({1: True, -1: True})
elif KC["pose"] == "staff":
    G.GRIP.update({1: (0.0, 0.0)})
    G.HAND_DIR.update({1: True})
elif KC["pose"] == "leash":
    G.GRIP.update({1: (0.25, 0.0)})
    G.HAND_DIR.update({1: True})
if KC["weapon"] == "axes":
    G.GRIP.update({1: (0.35, 0.18), -1: (0.35, 0.18)})
G.arm_pts = lambda side: ARM[side]

COL = dict(vest=("#4c3c31", "#3b2e26"), strap="#35271e", belt="#47332a", iron="#5a595c", rust="#6a4530",
           pants=("#34302e", "#282422"), skirt=("#52412f", "#3e3127"), cloth="#5c4033", boot=("#5b4737", "#493a2d"),
           wrap="#4c3b2e", sole="#3a2e26", bracer="#4e3a2e", tooth="#ddd0b2", cord="#2e2620", hair="#141210")


if KC.get("armor"):
    COL["iron"] = "#6c6966"


def C(h):
    return np.array(lin(h))


def solid(o, t, off=1.0):
    m = o.modifiers.new("Thick", "SOLIDIFY")
    m.thickness = t
    m.offset = off
    return o


def tree_of(objs):
    vs, fs = [], []
    for o in objs:
        dg = bpy.context.evaluated_depsgraph_get()
        eo = o.evaluated_get(dg)
        me = eo.to_mesh()
        b = len(vs)
        vs += [eo.matrix_world @ v.co for v in me.vertices]
        fs += [tuple(b + i for i in p.vertices) for p in me.polygons]
        eo.to_mesh_clear()
    return BVHTree.FromPolygons(vs, fs)


def push_out(o, tree, margin, keep=lambda p: True):
    """Вершины, ушедшие под поверхность (или ближе margin), выталкиваются наружу по нормали ближайшей точки."""
    mw, mi = o.matrix_world, o.matrix_world.inverted()
    n = 0
    for v in o.data.vertices:
        p = mw @ v.co
        if not keep(p):
            continue
        loc, nrm, idx, d = tree.find_nearest(p)
        if loc is None:
            continue
        s = (p - loc).dot(nrm)
        if s < margin:
            v.co = mi @ (loc + nrm * margin)
            n += 1
    return n


def caster(objs):
    t = tree_of(objs)

    def cast(q, dv, R=0.4):
        """Из точки q внутри — наружу по dv: последняя поверхность до зазора 0.03."""
        o_, last = q.copy(), None
        for _ in range(12):
            loc, nrm, idx, dist = t.ray_cast(o_, dv, R)
            if loc is None:
                break
            r_ = (loc - q).length
            if last is not None and r_ - last > 0.03:
                break
            last = r_
            o_ = loc + dv * 1e-4
        return last if last is not None else 0.03
    return cast


def AX(z):
    return interp([(p[1], p[0]) for _, p in SPINE], z)


# ---------------------------------------------------------------- тело
def torso_parts(mat, tag=""):
    sp = [V(x, 0, z) for _, (x, z) in SPINE]
    cs = catmull(sp, 90)
    fr = frames_along(cs)
    n = len(cs)
    secs = [interp([(i / (len(TSEC) - 1), s) for i, s in enumerate(TSEC)], k / (n - 1)) for k in range(n)]

    def sec(i, th):
        w, h, sh = secs[i]
        s, c = math.sin(th), math.cos(th)
        ex = 2 / 2.3
        return w * math.copysign(abs(s) ** ex, s), h * math.copysign(abs(c) ** ex, c) + sh
    parts = [sweep("Torso" + tag, cs, fr, sec, 56, mat)]
    for s in (1, -1):
        parts += [muscle(f"Trap{tag}{s}", V(-0.006, s * 0.034, 0.892), V(-0.014, s * 0.12, 0.838), 0.028, mat,
                         prof=(0.7, 1.0, 1.0, 0.85, 0.5)),
                  ball(f"Pec{tag}{s}", V(0.054, s * 0.058, 0.792), 0.054, mat, (0.36, 1.0, 0.62)),
                  ball(f"Lat{tag}{s}", V(-0.036, s * 0.09, 0.8), 0.06, mat, (0.52, 0.5, 0.95)),
                  muscle(f"SCM{tag}{s}", V(0.004, s * 0.036, 0.902), V(0.046, s * 0.012, 0.852), 0.013, mat,
                         prof=(0.5, 1.0, 1.0, 0.9, 0.6)),
                  ball(f"Obl{tag}{s}", V(0.01, s * 0.068, 0.67), 0.044, mat, (1.0, 0.42, 1.4))]
        if KC.get("paint") and not tag:
            for q, z in enumerate((0.712, 0.682, 0.652)):
                parts.append(ball(f"Abs{s}{q}", V(0.06 + 0.002 * q, s * 0.023, z), 0.021, mat, (0.42, 1.0, 0.72)))
    return parts


def orc_body(mats):
    mat = mats["skin"]
    parts = torso_parts(mat)
    for s in (1, -1):
        Sh, El, Wr = ARM[s]
        tu, fu, ou = G.lframe(Sh, El, s)
        tf, ff, of = G.lframe(El, Wr, s)
        parts += [tube(f"Arm{s}", [Sh + V(0, -s * 0.03, 0.01), Sh, (Sh + El) / 2, El, (El + Wr) / 2, Wr],
                       [0.044, 0.042, 0.036, 0.031, 0.029, 0.023], mat, n=60, NA=20, ref_side=V(0, 1, 0)),
                  muscle(f"Delt{s}", Sh + V(0, 0, 0.014) + ou * 0.002, Sh + tu * 0.11 + ou * 0.008, 0.042, mat,
                         prof=(0.55, 1.0, 0.95, 0.7, 0.3)),
                  muscle(f"DeltF{s}", Sh + V(0.02, 0, 0.01), Sh + tu * 0.085 + fu * 0.022, 0.028, mat, prof=(0.5, 1.0, 0.9, 0.6, 0.3)),
                  muscle(f"DeltR{s}", Sh + V(-0.022, 0, 0.01), Sh + tu * 0.085 - fu * 0.022, 0.028, mat, prof=(0.5, 1.0, 0.9, 0.6, 0.3)),
                  muscle(f"Bicep{s}", Sh + tu * 0.055 + fu * 0.014, El - tu * 0.028 + fu * 0.012, 0.036, mat,
                         prof=(0.3, 0.8, 1.0, 0.85, 0.4)),
                  muscle(f"Tricep{s}", Sh + tu * 0.03 - fu * 0.014, El - tu * 0.03 - fu * 0.013, 0.033, mat),
                  ball(f"Olec{s}", El - fu * 0.02, 0.015, mat),
                  muscle(f"Brach{s}", El - tu * 0.035 + ou * 0.009 + fu * 0.008, El + tf * 0.07 + of * 0.004 + ff * 0.011,
                         0.034, mat, prof=(0.3, 0.9, 1.0, 0.7, 0.3)),
                  muscle(f"Flex{s}", El + tf * 0.01 - of * 0.014 + ff * 0.004, El + tf * 0.08 - of * 0.009 + ff * 0.006,
                         0.029, mat),
                  muscle(f"Ext{s}", El + tf * 0.02 + of * 0.011 - ff * 0.011, El + tf * 0.08 + of * 0.004 - ff * 0.009,
                         0.027, mat)]
        for vk, (o1, o2) in enumerate(((0.6, 0.2), (-0.3, -0.7))):          # вены на предплечье
            def fpt(u, o):
                c = El + (Wr - El) * u
                return c + V(math.cos(o), s * math.sin(o), 0) * (0.031 - 0.009 * u)
            parts.append(tube(f"Vein{s}{vk}", [fpt(0.15, o1), fpt(0.45, (o1 + o2) / 2 + 0.15), fpt(0.8, o2)],
                              [0.0032, 0.0032, 0.0027], mat, n=16, NA=8))
        Hh, K, A = [V(x, s * y, z) for x, y, z in LEG[:3]]
        parts.append(tube(f"Leg{s}", [Hh + V(0, 0, 0.03), Hh, (Hh + K) / 2, K, (K + A) / 2, A],
                          [0.072, 0.07, 0.06, 0.049, 0.036, 0.029], mat, n=50, NA=20, ref_side=V(0, 1, 0)))
    loose = []
    for s in (1, -1):
        fo = G.fist(s, ARM[s][2], mat, mats["claw"])
        for o in fo:
            if o.name.startswith(("Palm", "Knuckle")):
                parts.append(o)
            else:
                if o.name.startswith(("Finger", "GThumb")):
                    G.skin_col(o)
                loose.append(o)
    body = join(parts, "Body")
    remesh(body, 0.0042, smooth_iter=8, factor=0.5)
    G.skin_col(body)
    return body, loose


def torso_proxy():
    """Торс без рук и ног (грубый ремеш) — опора для жилета, ремней, пояса: лучи и ближайшие точки не цепляют руки."""
    m = bpy.data.materials.get("Proxy") or bpy.data.materials.new("Proxy")
    pr = join(torso_parts(m, "P"), "TorsoProxy")
    remesh(pr, 0.007, smooth_iter=4, factor=0.5)
    t = tree_of([pr])
    bpy.data.objects.remove(pr, do_unlink=True)
    return t


def conform(o, tree, off_fn):
    """Каждая вершина — на ближайшую точку поверхности + нормаль * off_fn(p)."""
    mw, mi = o.matrix_world, o.matrix_world.inverted()
    for v in o.data.vertices:
        p = mw @ v.co
        loc, nrm, idx, d = tree.find_nearest(p)
        if loc is not None:
            v.co = mi @ (loc + nrm * off_fn(p))


# ---------------------------------------------------------------- голова: из гоблинской лепки, на шею орка
def interp_smooth(table, s):
    """Как interp, но с касательными по соседям (кубический Эрмит): без площадок на строках таблицы."""
    n = len(table)
    if s <= table[0][0]:
        return table[0][1]
    if s >= table[-1][0]:
        return table[-1][1]
    tup = isinstance(table[0][1], tuple)

    def val(i):
        v = table[i][1]
        return np.array(v, dtype=float) if tup else float(v)

    def tan(i):
        a, b = max(0, i - 1), min(n - 1, i + 1)
        return (val(b) - val(a)) / (table[b][0] - table[a][0])
    for i in range(n - 1):
        s0, s1 = table[i][0], table[i + 1][0]
        if s <= s1:
            h = s1 - s0
            t = (s - s0) / h
            h00, h10, h01, h11 = 2 * t ** 3 - 3 * t ** 2 + 1, t ** 3 - 2 * t ** 2 + t, -2 * t ** 3 + 3 * t ** 2, t ** 3 - t ** 2
            r = h00 * val(i) + h10 * h * tan(i) + h01 * val(i + 1) + h11 * h * tan(i + 1)
            return tuple(r) if tup else float(r)
    return table[-1][1]


_FF0 = G.face_feat
# голова орка — своя таблица лофта в пространстве гоблина (z, затылок x, лицо x, полуширина, показатель формы):
# метки те же (глаза 0.879, рот 0.846, подбородок 0.80, макушка 0.961), форма — по листу: высокий свод, тяжёлое надбровье,
# широкие скулы, толстая нижняя губа, широкая квадратная челюсть с плоским низом
HEAD_TAB_ORC = [(0.961, 0.045, 0.080, 0.015, 2.0), (0.955, 0.022, 0.100, 0.036, 2.0), (0.945, 0.008, 0.113, 0.050, 2.2),
                (0.930, 0.000, 0.124, 0.058, 2.4), (0.915, -0.003, 0.132, 0.061, 2.6), (0.902, -0.004, 0.142, 0.062, 2.8),
                (0.892, -0.004, 0.148, 0.062, 3.0), (0.880, -0.002, 0.141, 0.062, 3.0), (0.868, 0.003, 0.142, 0.064, 2.8),
                (0.856, 0.010, 0.144, 0.064, 2.6), (0.846, 0.018, 0.147, 0.063, 2.5), (0.836, 0.026, 0.149, 0.062, 2.6),
                (0.826, 0.034, 0.146, 0.060, 2.8), (0.816, 0.044, 0.143, 0.056, 3.0), (0.808, 0.058, 0.140, 0.046, 3.2),
                (0.800, 0.085, 0.130, 0.022, 2.6)]


def orc_face_feat(y, z):
    """Рельеф лица орка поверх гоблинского: тяжёлое надбровье, скулы, толстая нижняя губа, выдвинутая челюсть."""
    d, dk, cr, sc, wt = _FF0(y, z)
    ay = abs(y)
    d += 0.007 * G.G2(ay - 0.026, z - 0.897 - 0.2 * ay, 0.032, 0.0055)
    d += 0.005 * G.G2(ay - 0.05, z - 0.869, 0.012, 0.007)
    zm = G.mouth_z(y)
    d += 0.0055 * G.G2(y, z - (zm - 0.0065), 0.03, 0.0042) * smooth(0.045, 0.03, ay)
    d += 0.004 * G.G2(y, z - 0.824, 0.032, 0.011)
    cr += 0.5 * math.exp(-((z - (zm - 0.012)) / 0.0014) ** 2) * smooth(0.035, 0.02, ay)      # тень под губой
    return d, dk, cr, sc, wt


def orc_head(mats):
    before = {o.name for o in bpy.context.scene.objects}
    old_interp = G.interp
    G.interp = interp_smooth
    G.face_feat = orc_face_feat
    tab0 = G.HEAD_TAB
    G.HEAD_TAB = HEAD_TAB_ORC
    G._HL = G.head_loft()
    G.HEAD_TAB = tab0
    G.face_feat = _FF0
    G.HEAD_BVH = BVHTree.FromPolygons([tuple(v) for v in G._HL[0]], G._HL[1])
    G.interp = old_interp
    G.build_head(mats)
    objs = [bpy.data.objects[n] for n in {o.name for o in bpy.context.scene.objects} - before]
    sk = bpy.data.objects["Skull"]
    NZ, NA = 140, 176                                   # лофт черепа: сгладить изломы между строками таблицы
    co = [v.co.copy() for v in sk.data.vertices]
    for _ in range(2):
        new = co[:]
        for k in range(1, NZ):
            for j in range(NA):
                i = k * NA + j
                new[i] = co[i] * 0.5 + (co[i - NA] + co[i + NA]) * 0.25
        co = new
    for v, c in zip(sk.data.vertices, co):
        v.co = c
    for o in objs:                                       # лофт черепа без граней-ступенек
        if o.type == "MESH" and o.name in ("Skull", "Jaw", "Chin") or o.name.startswith(("Skull", "Brow", "Cheek", "Lip")):
            for p_ in o.data.polygons:
                p_.use_smooth = True
    ca = sk.data.color_attributes["Col"]                    # складки от крыльев носа к углам рта
    for v in sk.data.vertices:
        if v.co.x < 0.1:
            continue
        for sd in (1, -1):
            a0, a1 = V(0, sd * 0.024, 0.858), V(0, sd * 0.038, 0.834)
            q = V(0, v.co.y, v.co.z)
            t = max(0.0, min(1.0, (q - a0).dot(a1 - a0) / (a1 - a0).length_squared))
            d = (q - (a0 + (a1 - a0) * t)).length
            w = smooth(0.0045, 0.0, d) * math.sin(math.pi * min(1.0, t * 1.1 + 0.05))
            if w > 0:
                c = ca.data[v.index].color
                ca.data[v.index].color = (c[0] * (1 - 0.35 * w), c[1] * (1 - 0.35 * w), c[2] * (1 - 0.35 * w), 1)
                v.co -= (v.co - G.SKC).normalized() * 0.0016 * w
    hair = orc_hair(mats)
    objs += hair
    for o in objs:                                        # тяжелее и угловатее: квадратная челюсть, подбородок вперёд, бровь
        G.deform(o, head_field)
    zs = [(sk.matrix_world @ v.co) for v in sk.data.vertices]
    top = max(p.z for p in zs)
    chin = min(p.z for p in zs if abs(p.y) < 0.02 and p.x > G.SKC.x)
    k = (TOP - CHIN) / (top - chin)
    mid = [p for p in zs if abs(p.z - G.SKC.z) < 0.01]
    back = min(p.x for p in mid)
    tx = SKULL_BACK_X - back * k
    tz = CHIN - chin * k
    for o in objs:
        G.deform(o, lambda p: V(p.x * k + tx, p.y * k * HEAD_NARROW, p.z * k + tz))
    print(f"[orc] head k={k:.3f}")
    return objs, k, (tx, tz)


def head_field(p):
    """Поле деформации головы в пространстве гоблина (подбородок z 0.80, макушка 0.96, лицо смотрит в +x)."""
    x, y, z = p.x, p.y, p.z
    ay = abs(y)

    def bump(v, a, b):
        t = (v - a) / (b - a)
        return math.sin(math.pi * t) ** 2 if 0.0 < t < 1.0 else 0.0
    sy = 1.0
    fx = smooth(0.09, 0.13, x)
    eye_w = bump(z, 0.852, 0.902) * smooth(0.006, 0.02, ay) * smooth(0.075, 0.035, ay) * smooth(0.08, 0.11, x)
    y = y + math.copysign(0.0045, y) * eye_w                                                          # глаза шире
    dx = (-0.004 * eye_w                                                                             # и глубже
          + 0.006 * bump(z - 0.22 * ay, 0.874, 0.922) * smooth(0.11, 0.14, x)
          + 0.003 * bump(z, 0.87, 0.89) * smooth(0.012, 0.0, ay) * fx)                          # горбинка переносицы
    dz = -0.004 * bump(z, 0.882, 0.914) * smooth(0.026, 0.0, ay) * fx                              # брови сведены
    return V(x + dx, y * sy, z + dz)


def orc_hair(mats):
    """Виски выбриты (щетина), полоса волос по темени шапкой с прядями, узел на макушке, хвост вниз на загривок."""
    SKC, sp = G.SKC, G.skull_point
    sk = bpy.data.objects["Skull"]
    ca = sk.data.color_attributes["Col"]
    stub = C("#2f3129")
    hc = C(KC.get("hair_col", COL["hair"]))
    W = []
    for i, v in enumerate(sk.data.vertices):
        d = (v.co - SKC)
        if d.length < 1e-6:
            W.append(0.0)
            continue
        d.normalize()
        el = math.asin(max(-1, min(1, d.z)))
        strip = smooth(0.52, 0.38, abs(d.y)) * smooth(0.3, 0.55, el) * smooth(-0.95, -0.7, d.x if el < 0.9 else 0.0)
        side = smooth(0.0, 0.35, el) * (1 - strip) * smooth(0.85, 0.5, d.x)
        if KC.get("full_cap"):                              # волосы по всей голове, без выбритых висков
            strip = smooth(-0.15, 0.2, el) * smooth(0.72, 0.45, d.x)
            side = 0.0
        c = np.array(ca.data[i].color[:3])
        c = c * (1 - 0.78 * side) + stub * 0.78 * side * (0.8 + 0.4 * noise.noise(v.co * 900))
        ca.data[i].color = (*c, 1)
        W.append(strip)
    # шапка волос: копия черепа по полосе, приподнята
    bm = bmesh.new()
    bm.from_mesh(sk.data)
    dead = [f for f in bm.faces if min(W[v.index] for v in f.verts) < 0.35]
    bmesh.ops.delete(bm, geom=dead, context="FACES_ONLY")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    bnd = [v for v in bm.verts if v.is_boundary]
    for _ in range(12):                                    # край шапки без лесенки
        new = {}
        for v in bnd:
            nb = [e.other_vert(v) for e in v.link_edges if e.is_boundary]
            if len(nb) == 2:
                new[v] = (nb[0].co + nb[1].co) * 0.25 + v.co * 0.5
        for v, c in new.items():
            v.co = SKC + (c - SKC).normalized() * sp((c - SKC).normalized()).length
    for v in bm.verts:
        d = (v.co - SKC).normalized()
        v.co = v.co + d * (0.002 + 0.0025 * W[v.index])
    me = bpy.data.meshes.new("HairCap")
    bm.to_mesh(me)
    bm.free()
    cap = bpy.data.objects.new("HairCap", me)
    bpy.context.scene.collection.objects.link(cap)
    cap.data.materials.append(mats["hair_c"])
    for p_ in cap.data.polygons:
        p_.use_smooth = True
    solid(cap, 0.004, -1.0)
    set_col(cap, lambda co: tuple(hc * (0.8 + 0.4 * noise.noise(co * 300))))
    out = [cap]
    knot = SKC + sp(G.dirv(180, 50)) + G.dirv(180, 50) * 0.014
    rng = random.Random(31)
    hm = mats["hair_c"]
    if KC.get("full_cap"):                                    # космы с темени и висков свисают на плечи и вдоль лица
        for k in range(280):
            az = rng.uniform(48, 312)
            el = rng.uniform(-8, 60) if abs(az - 180) > 50 else rng.uniform(5, 75)
            d = G.dirv(az, el)
            r0 = SKC + sp(d) + d * 0.004
            ln = rng.uniform(0.2, 0.32) * (0.8 if abs(az - 180) > 110 else 1.0)
            outw = V(d.x, d.y, 0).normalized()
            pts = [r0 + outw * (0.005 * min(i, 2) + 0.0015 * i) + V(0, 0, -ln * (i / 7) ** 1.15) + V(-0.006 * (i / 7), 0, 0)
                   + V(rng.uniform(-0.003, 0.003), rng.uniform(-0.003, 0.003), 0) * (i > 2) for i in range(8)]
            o = tube(f"HairLong{k}", pts, [0.0055, 0.0055, 0.005, 0.0045, 0.004, 0.0033, 0.0022, 0.0006], hm, n=26, NA=6)
            set_col(o, lambda co, c_=hc * rng.uniform(0.65, 1.45): tuple(c_))
            out.append(o)
        return out
    if KC["hair"] == "mohawk":                                # ирокез торчком назад + две косы за ушами
        for k in range(260):
            y = rng.uniform(-0.03, 0.03)
            el = rng.uniform(0.35, 2.3)
            d = V(math.cos(el), y / 0.07, math.sin(el)).normalized()
            r0 = SKC + sp(d) + d * 0.003
            back = V(-1, 0, 0.35).normalized()
            dr = (d * 0.75 + back * 0.55).normalized()
            ln = rng.uniform(0.035, 0.07) * (0.6 + 0.6 * math.sin(min(math.pi, el)))
            pts = [r0, r0 + dr * ln * 0.4, r0 + dr * ln * 0.75 + back * ln * 0.1, r0 + dr * ln + back * ln * 0.25]
            o = tube(f"HairTop{k}", pts, [0.005, 0.0045, 0.003, 0.0008], hm, n=12, NA=6)
            set_col(o, lambda co, c_=hc * rng.uniform(0.7, 1.5): tuple(c_))
            out.append(o)
        for sd in (1, -1):
            b0 = SKC + sp(V(-0.35, sd * 0.85, 0.35).normalized()) + V(-0.004, sd * 0.004, 0)
            path = [b0 + V(0, sd * 0.004, -0.03 * i) + V(-0.004 * i, 0, 0) for i in range(8)]
            for q in range(3):
                ph = 2 * math.pi * q / 3
                pts = [pp + V(0.004 * math.cos(ph + i * 1.6), sd * 0.004 * math.sin(ph + i * 1.6), 0) for i, pp in enumerate(path)]
                o = tube(f"HairBraid{sd}{q}", pts, [0.0045] * 7 + [0.003], hm, n=60, NA=6)
                set_col(o, lambda co: tuple(hc))
                out.append(o)
            tie = ball(f"BraidTie{sd}", path[-1] + V(0, 0, 0.006), 0.007, mats["bone"], (1, 1, 1.6))
            set_col(tie, lambda co: lin("#cfc2a2"))
            out.append(tie)
        return out
    for k in range(110):                                      # пряди по шапке к узлу
        y = rng.uniform(-0.034, 0.034)
        el = rng.uniform(0.5, 1.3)
        d = V(math.cos(el), y / 0.07, math.sin(el)).normalized()
        r0 = SKC + sp(d) + d * 0.0035
        pts = []
        for i in range(7):
            u = i / 6
            p = r0 + (knot - r0) * u
            dd = (p - SKC)
            rs = sp(dd.normalized()).length + 0.005 + 0.0015 * math.sin(math.pi * u)
            pts.append(SKC + dd.normalized() * max(dd.length, rs))
        o = tube(f"HairTop{k}", pts, [0.0045, 0.005, 0.005, 0.0048, 0.0045, 0.0042, 0.004], hm, n=18, NA=6)
        set_col(o, lambda co, c_=hc * rng.uniform(0.7, 1.5): tuple(c_))
        out.append(o)
    for q, (a0, a1) in enumerate(((0.0, 0.24), (0.3, 0.52), (0.58, 0.78))):           # узел в кожаной обмотке
        p0 = knot + (V(-0.03, 0, 0.022) - V(0.012, 0, -0.008)) * a0 + V(0.012, 0, -0.008)
        p1 = knot + (V(-0.03, 0, 0.022) - V(0.012, 0, -0.008)) * a1 + V(0.012, 0, -0.008)
        tie = tube(f"HairTie{q}", [p0, p1], [0.0185 - 0.0015 * q, 0.018 - 0.0015 * q], mats["leather"], n=6, NA=16)
        set_col(tie, lambda co: lin("#3e2c20"))
        out.append(tie)
    for k in range(5):                                       # пряди на лбу
        y0 = (-0.02 + 0.01 * k) + rng.uniform(-0.003, 0.003)
        side = 1 if y0 > 0 else -1
        pts = []
        for i in range(9):
            u = i / 8
            el = 1.05 - 0.75 * u
            yy = y0 + side * 0.03 * u * u + rng.uniform(-0.002, 0.002)
            d = V(math.cos(el), yy / 0.07, math.sin(el)).normalized()
            pts.append(SKC + d * (sp(d).length + 0.004 + 0.002 * math.sin(math.pi * u)))
        o = tube(f"HairLoose{k}", pts, [0.0035, 0.0032, 0.0028, 0.002, 0.0008], hm, n=30, NA=6)
        set_col(o, lambda co: tuple(hc * 1.1))
        out.append(o)
    # хвост: из узла вверх-назад, дугой вниз до загривка; пучок плотный у узла, к концам разлетается
    main_c = [knot + V(0.0, 0, 0.006), knot + V(-0.028, 0, 0.012), knot + V(-0.062, 0, 0.0), knot + V(-0.09, 0, -0.045),
              knot + V(-0.102, 0, -0.11), knot + V(-0.098, 0, -0.18)]
    mc = catmull(main_c, 24)
    for k in range(80):
        a = rng.uniform(0, 2 * math.pi)
        rr = math.sqrt(rng.random())
        ln = rng.uniform(0.7, 1.0)
        n_ = int(len(mc) * ln)
        pts = []
        for i in range(0, n_, 2):
            u = i / (len(mc) - 1)
            spread = 0.011 + 0.03 * u ** 1.5
            off = V(0, math.cos(a), math.sin(a)) * rr * spread
            off.x += 0.012 * math.sin(u * 6 + k) * u
            pts.append(mc[i] + off)
        o = tube(f"HairTail{k}", pts, [0.0065] + [0.006] * (len(pts) - 3) + [0.004, 0.0008], hm, n=len(pts) * 3, NA=6)
        set_col(o, lambda co, c_=hc * rng.uniform(0.7, 1.5): tuple(c_))
        out.append(o)
    if KC["hair"] == "long":                                  # длинные пряди по затылку на плечи и спину + косы у висков
        for k in range(150):
            az = rng.uniform(100, 260)
            el = rng.uniform(-5, 45)
            d = G.dirv(az, el)
            r0 = SKC + sp(d) + d * 0.004
            ln = rng.uniform(0.16, 0.26)
            outw = V(d.x, d.y, 0).normalized()
            pts = [r0 + outw * 0.004 * i + V(0, 0, -ln * (i / 6) ** 1.2) + V(-0.01 * (i / 6), 0, 0) for i in range(7)]
            o = tube(f"HairLong{k}", pts, [0.0055, 0.0055, 0.005, 0.0045, 0.004, 0.003, 0.0008], hm, n=24, NA=6)
            set_col(o, lambda co, c_=hc * rng.uniform(0.7, 1.6): tuple(c_))
            out.append(o)
        for sd in (1, -1):
            b0 = SKC + sp(V(0.1, sd * 0.9, 0.3).normalized()) + V(0.0, sd * 0.006, 0)
            path = [b0 + V(0.002 * i, sd * 0.005, -0.03 * i) for i in range(9)]
            for q in range(3):
                ph = 2 * math.pi * q / 3
                pts = [pp + V(0.004 * math.cos(ph + i * 1.6), sd * 0.004 * math.sin(ph + i * 1.6), 0) for i, pp in enumerate(path)]
                o = tube(f"HairBraid{sd}{q}", pts, [0.0045] * 8 + [0.003], hm, n=60, NA=6)
                set_col(o, lambda co: tuple(hc))
                out.append(o)
            tie = ball(f"BraidTie{sd}", path[-1] + V(0, 0, 0.006), 0.007, mats["bone"], (1, 1, 1.6))
            set_col(tie, lambda co: lin("#cfc2a2"))
            out.append(tie)
    return out


# ---------------------------------------------------------------- одежда
def vest(mats, ptree, body_tree):
    cA, cB = C(COL["vest"][0]), C(COL["vest"][1])

    def col(th, z, t, hem):
        m = smooth(-0.2, 0.4, noise.noise(V(math.cos(th) * 3, math.sin(th) * 3, z * 12)))
        c = cA * (1 - m) + cB * m
        return tuple(c * (0.78 + 0.3 * noise.noise(V(th * 8, z * 50, 2))))
    tab = [(0.9, 0.06, 0.055, 0.0), (0.86, 0.11, 0.07, -0.006), (0.8, 0.125, 0.085, -0.004), (0.74, 0.11, 0.085, 0.0),
           (0.68, 0.105, 0.085, 0.004)]
    o = G.garment("Vest", 0.9, 0.685, tab, mats["leather"], col, 4.4, NA=140, NZ=48, amp=0.008, jn=9, neck_v=0.07,
                  fold_a=0.0)[0]
    bm = bmesh.new()
    bm.from_mesh(o.data)
    dead = []
    for f in bm.faces:
        c = f.calc_center_median()
        s = 1 if c.y > 0 else -1
        Sh, El, _ = ARM[s]
        a_, b_ = Sh + V(0, s * 0.005, 0.0), El
        t = max(0.0, min(1.0, (c - a_).dot(b_ - a_) / (b_ - a_).length_squared))
        if c.z > 0.893 - 1.2 * c.y * c.y or (c - (a_ + (b_ - a_) * t)).length < 0.056 or (c.z > 0.77 and abs(c.y) > 0.112 - 0.3 * max(0.0, c.z - 0.84)):
            dead.append(f)
    bmesh.ops.delete(bm, geom=dead, context="FACES_ONLY")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    for _ in range(3):                                      # пройма и ворот без лесенки
        bmesh.ops.delete(bm, geom=[f for f in bm.faces if sum(1 for e in f.edges if e.is_boundary) >= 2], context="FACES_ONLY")
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    bnd = [v for v in bm.verts if v.is_boundary]
    for _ in range(10):
        new = {}
        for v in bnd:
            nb = [e.other_vert(v) for e in v.link_edges if e.is_boundary]
            if len(nb) == 2:
                new[v] = (nb[0].co + nb[1].co) * 0.25 + v.co * 0.5
        for v, c in new.items():
            v.co = c
    bm.to_mesh(o.data)
    bm.free()
    conform(o, ptree, lambda p: 0.006 + 0.01 * smooth(0.75, 0.69, p.z))
    bm = bmesh.new()
    bm.from_mesh(o.data)
    for _ in range(12):                                     # кожа жилета не повторяет рельеф груди
        bmesh.ops.smooth_vert(bm, verts=[v for v in bm.verts if not v.is_boundary], factor=0.5, use_axis_x=True,
                              use_axis_y=True, use_axis_z=True)
    bm.to_mesh(o.data)
    bm.free()
    push_out(o, body_tree, 0.007)
    push_out(o, ptree, 0.007)
    o.modifiers["Thick"].thickness = 0.005
    # кромка: валик по краям проймы и ворота
    return [o]


def flat_band(name, pts, width, nrm_fn, mat, col, th=0.004):
    o = G.flat_band(name, pts, width, nrm_fn, mat, col)
    o.modifiers["Thick"].thickness = th
    return o


def surf_path(tree, ctrl, off, n=60, closed=False):
    """Путь по поверхности: off — число или функция точки (например, под жилетом сзади)."""
    of = off if callable(off) else (lambda p: off)
    pts = catmull(ctrl + ([ctrl[0]] if closed else []), n)

    def proj(p):
        loc, nrm, idx, d = tree.find_nearest(p)
        return loc + nrm * of(loc)
    out = [proj(p) for p in pts]
    for _ in range(3):                                      # сгладить
        out = [out[0]] + [(out[i - 1] + out[i] * 2 + out[i + 1]) / 4 for i in range(1, len(out) - 1)] + [out[-1]]
        out = [proj(p) for p in out]
    return out


def tree_normal(tree):
    return lambda p: tree.find_nearest(p)[1]


def iron_col(sd, rk=0.45, rs=None, base=None):
    rs = rs or RUST_S
    if KC.get("armor"):
        rk = min(rk, 0.34)
    iron, rust = C(base or COL["iron"]), C(COL["rust"])
    return lambda co: tuple(iron * (0.78 + 0.32 * noise.noise(co * 50 + sd)) * (1 - rk * smooth(0.15, 0.5, noise.noise(co * rs + sd)))
                            + rust * rk * smooth(0.15, 0.5, noise.noise(co * rs + sd)))


def buckle(name, p, n_, t_, mats, size=0.016):
    bpy.ops.mesh.primitive_torus_add(major_radius=size, minor_radius=size * 0.2, major_segments=4, minor_segments=8,
                                     location=p + n_ * 0.004)
    b = bpy.context.object
    b.name = name
    q = n_.to_track_quat("Z", "Y")
    b.rotation_euler = (q @ __import__("mathutils").Quaternion((0, 0, 1), math.radians(45))).to_euler()
    b.data.materials.append(mats["pot_plain"])
    return b


def straps_and_plates(mats, ptree):
    out = []
    nf = tree_normal(ptree)
    # перевязь 1: через правое плечо, кольцом — грудь к левому бедру, спина к левому бедру
    c1 = [V(-0.05, 0.075, 0.725), V(-0.07, 0.0, 0.775), V(-0.055, -0.07, 0.835), V(0.01, -0.09, 0.872), V(0.07, -0.045, 0.825),
          V(0.075, 0.03, 0.765), V(0.055, 0.082, 0.725)]
    p1 = surf_path(ptree, c1, 0.014, 80)
    out.append(flat_band("Strap1", p1, 0.026, nf, mats["leather"], COL["strap"]))
    # перевязь 2: через левое плечо, спереди к правому бедру (сзади уходит под жилет)
    c2 = [V(0.055, -0.082, 0.725), V(0.075, -0.03, 0.765), V(0.07, 0.045, 0.825), V(0.01, 0.09, 0.872), V(-0.055, 0.07, 0.835),
          V(-0.07, 0.0, 0.775), V(-0.05, -0.075, 0.725)]
    bl = [("Buckle1", p1, 0.82), ("BuckleB", p1, 0.3)]
    if KC["straps"] == "x":
        p2 = surf_path(ptree, c2, lambda p: 0.019 if p.x > -0.01 else 0.0035, 80)      # сзади под жилетом
        out.append(flat_band("Strap2", p2, 0.024, nf, mats["leather"], COL["strap"]))
        bl.append(("Buckle2", p2, 0.2))
    for nm, pts, u in bl:
        i = int(u * (len(pts) - 1))
        p = pts[i]
        out.append(buckle(nm, p, nf(p), (pts[i + 1] - pts[i - 1]).normalized(), mats))
    return out


def chest_bosses(mats, ptree):
    out = []
    for k, (y, z, r) in enumerate(((-0.07, 0.832, 0.02), (-0.08, 0.79, 0.019), (0.074, 0.815, 0.02), (0.045, 0.75, 0.017))):
        q = V(0.12, y, z)
        loc, n_, idx, d = ptree.find_nearest(q)
        c = loc + n_ * 0.016
        bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=0.006, vertices=28, location=c)
        dd = bpy.context.object
        dd.name = f"Boss{k}"
        dd.rotation_euler = n_.to_track_quat("Z", "Y").to_euler()
        bev = dd.modifiers.new("Bev", "BEVEL")
        bev.width = 0.002
        bev.segments = 2
        dd.data.materials.append(mats["pot"])
        set_col(dd, iron_col(V(k, k * 2, 3), 0.4))
        out.append(dd)
        out.append(ball(f"BossRivet{k}", c + n_ * 0.004, 0.0035, mats["pot_plain"]))
    return out


def belt_and_skirt(mats, body_tree, ptree):
    out = []
    pc = caster_tree(ptree)
    # штаны: широкие, тёмные — бёдра и две штанины до голенища
    pA, pB = C(COL["pants"][0]), C(COL["pants"][1])

    def pcol(th, z, t, hem):
        m = smooth(-0.3, 0.4, noise.noise(V(math.cos(th) * 3, math.sin(th) * 3, z * 9)))
        return tuple((pA * (1 - m) + pB * m) * (0.8 + 0.25 * noise.noise(V(th * 7, z * 40, 5))))
    hip = [(0.72, 0.1, 0.082, 0.004), (0.62, 0.112, 0.085, 0.002), (0.55, 0.116, 0.085, 0.0)]
    g = G.garment("PantsHip", 0.72, 0.54, hip, mats["cloth"], pcol, 2.2, NA=96, NZ=24, amp=0.004, jn=7, fold_a=0.02)
    push_out(g[0], body_tree, 0.008)
    out.append(g[0])
    for s in (1, -1):
        Hh, K, A = [V(x, s * y, z) for x, y, z in LEG[:3]]
        pts = [V(Hh.x, s * 0.076, 0.59), V(Hh.x + 0.004, s * 0.08, 0.48), V(K.x + 0.006, s * 0.086, 0.385), V(K.x + 0.006, s * 0.09, 0.345),
               V(K.x + 0.004, s * 0.094, 0.318), V(A.x + 0.004, s * 0.098, 0.285)]
        leg = tube(f"PantLeg{s}", pts, [0.075, 0.072, 0.07, 0.068, 0.06, 0.04], mats["cloth"], n=48, NA=40, ref_side=V(1, 0, 0),
                   bulge=lambda t, th: 0.06 * math.sin(th * 5 + t * 9) * smooth(0.3, 0.8, t) + 0.04 * noise.noise(V(t * 8, th * 2, 1))
                   + 0.05 * math.sin(th * 3 + 1.3) * smooth(0.5, 0.85, t))
        set_col(leg, lambda co: tuple((pA * 0.9 + pB * 0.1) * (0.75 + 0.3 * noise.noise(co * 40)) * (0.8 + 0.25 * smooth(0.3, 0.36, co.z) * smooth(0.45, 0.36, co.z))))
        push_out(leg, body_tree, 0.008)
        out.append(leg)
    pant_tree = tree_of([body_objs for body_objs in out])
    # широкий ремень с квадратной пряжкой — поверх жилета
    zb = 0.728
    NAb = 96
    vs, fs = [], []
    for j in range(NAb):
        th = 2 * math.pi * j / NAb
        dv = V(math.cos(th), math.sin(th), 0)
        rm = pc(V(AX(zb), 0, zb), dv)
        for z_ in (zb - 0.024, zb + 0.024):
            r = max(pc(V(AX(z_), 0, z_), dv), rm) * 0.5 + rm * 0.5 + 0.025
            vs.append(V(AX(z_), 0, z_) + dv * r)
    for j in range(NAb):
        a_, b_ = 2 * j, 2 * ((j + 1) % NAb)
        fs.append((a_, b_, b_ + 1, a_ + 1))
    bt = solid(mesh_obj("Belt", vs, fs, mats["leather"]), 0.006)
    set_col(bt, lambda co: tuple(C(COL["belt"]) * (0.8 + 0.3 * noise.noise(co * 90))))
    out.append(bt)
    for k in range(14):                                     # заклёпки по ремню
        th = -1.3 + 2.6 * k / 13
        dv = V(math.cos(th), math.sin(th), 0)
        if abs(th) < 0.25:
            continue
        for dz in (-0.014, 0.014):
            r = pc(V(AX(zb), 0, zb), dv) + 0.031
            out.append(ball(f"BeltRivet{k}{dz > 0}", V(AX(zb), 0, zb + dz) + dv * r, 0.003, mats["pot_plain"]))
    rb = pc(V(AX(zb), 0, zb), V(1, 0, 0)) + 0.036
    bk = buckle("BeltBuckle", V(AX(zb) + rb - 0.004, 0, zb), V(1, 0, 0), V(0, 1, 0), mats, 0.03)
    bk.scale = (1.0, 1.0, 1.0)
    out.append(bk)
    out.append(tube("BeltTongue", [V(AX(zb) + rb + 0.003, -0.034, zb), V(AX(zb) + rb + 0.003, 0.004, zb)], [0.0035, 0.0035],
                    mats["pot_plain"], n=4, NA=8))
    # юбка: отдельные широкие кожаные полосы внахлёст, разной длины, с рваными концами; пластины на заклёпках
    sA, sB = C(COL["skirt"][0]), C(COL["skirt"][1])
    inner = [bpy.data.objects["Body"]] + [o for o in out if o.name.startswith("Pant")]
    icast = caster(inner)
    rng = random.Random(12)
    FUR = KC["skirt"] == "fur"
    NS = 18 if FUR else 14
    if FUR:
        sA, sB = (C("#4a4034"), C("#2e2822")) if KC.get("skirt_len") else (C("#5c4b3a"), C("#3a3027"))
    strips = []
    for i in range(NS):
        th0 = 2 * math.pi * (i + 0.5) / NS + rng.uniform(-0.05, 0.05)
        thc = (th0 + math.pi) % (2 * math.pi) - math.pi
        if abs(thc) < 0.3:
            continue                                     # спереди — тканевый клапан
        span = 2 * math.pi / NS * rng.uniform(1.05, 1.3)
        zb = rng.uniform(0.44, 0.5) if abs(thc) > 0.5 else rng.uniform(0.47, 0.52)
        if KC.get("skirt_len"):
            zb = rng.uniform(*KC["skirt_len"])
        layer = 0.0045 * (i % 2)
        NU, NV = 8, 22
        vs, fs = [], []
        rprev = [0.0] * (NU + 1)
        cuts = [rng.uniform(0.0, 0.06 if FUR else 0.035) for _ in range(NU + 1)]
        for v in range(NV + 1):
            t = v / NV
            z = 0.708 - (0.708 - zb) * t
            for u in range(NU + 1):
                th = th0 - span / 2 + span * u / NU
                dv = V(math.cos(th), math.sin(th), 0)
                c0 = V(AX(z), 0, z)
                r = max(icast(c0, dv) + 0.008 + layer, rprev[u] - 0.0012)
                rprev[u] = r
                p = c0 + dv * (r + 0.003 * math.sin(math.pi * u / NU))
                if t > 0.8:
                    p.z += cuts[u] * (t - 0.8) / 0.2
                vs.append(p)
        for v in range(NV):
            for u in range(NU):
                a_ = v * (NU + 1) + u
                fs.append((a_, a_ + 1, a_ + NU + 2, a_ + NU + 1))
        st = solid(mesh_obj(f"SkirtStrip{i}", vs, fs, mats["fur"] if FUR else mats["leather"]), 0.005 if FUR else 0.004)
        cc = sA * (1 - (i * 0.37) % 1.0) + sB * ((i * 0.37) % 1.0)
        set_col(st, lambda co, cc=cc: tuple(cc * (0.72 + 0.32 * noise.noise(co * 55)) * (0.85 + 0.15 * smooth(0.45, 0.6, co.z))))
        out.append(st)
        strips.append(st)
        if FUR:                                              # мех: космы по нижнему краю полосы
            base_row = NV * (NU + 1)
            for u in range(NU + 1):
                for q_ in range(3):
                    p0 = vs[base_row + u] + V(0, 0, 0.004 * q_)
                    dv = V(p0.x - AX(p0.z), p0.y, 0).normalized()
                    ln = rng.uniform(0.02, 0.045)
                    pts = [p0 + V(0, 0, 0.012), p0 + dv * 0.006, p0 + dv * 0.01 + V(0, 0, -ln * 0.6),
                           p0 + dv * 0.012 + V(rng.uniform(-0.006, 0.006), rng.uniform(-0.006, 0.006), -ln)]
                    fo = tube(f"FurFringe{i}_{u}_{q_}", pts, [0.006, 0.005, 0.003, 0.0008], mats["fur"], n=8, NA=5)
                    set_col(fo, lambda co, c_=cc * rng.uniform(0.7, 1.25): tuple(c_))
                    out.append(fo)
    pcast = caster(inner + strips)
    prng = random.Random(4)
    for ri, (z, ths) in enumerate([] if FUR else ((0.632, [-0.62, 0.62, -1.3, 1.3, math.pi, math.pi - 0.34, math.pi + 0.34, math.pi - 0.68, math.pi + 0.68]),
                                   (0.55, [-0.95, 0.95, -1.9, 1.9]))):
        for k, th in enumerate(ths):
            dv = V(math.cos(th), math.sin(th), 0)
            c0 = V(AX(z), 0, z)
            c = c0 + dv * (pcast(c0, dv) + 0.004)
            tg = V(-dv.y, dv.x, 0)
            w_, h_ = 0.044 * prng.uniform(0.9, 1.1), 0.05 * prng.uniform(0.9, 1.1)
            pl, up = G.plate_obj(f"SkirtPlate{ri}_{k}", c, dv, tg, w_, h_, 0.004, mats["pot"])
            set_col(pl, iron_col(V(prng.random(), prng.random(), prng.random()) * 9, 0.55))
            out.append(pl)
            for qx in (-1, 1):
                for qz in (-1, 1):
                    out.append(ball(f"SkirtRivet{ri}_{k}{qx}{qz}", c + dv * 0.0025 + tg * (qx * w_ * 0.36) + up * (qz * h_ * 0.38),
                                    0.0026, mats["pot_plain"]))
    # передний клапан из ткани до колен
    if not KC["cloth"]:
        return out
    vs, fs = [], []
    NX, NZp = 10, 24
    rprev = [0.0] * (NX + 1)
    for i in range(NZp + 1):
        u = i / NZp
        z = 0.705 - (0.705 - 0.40) * u
        for j in range(NX + 1):
            yy = (-0.5 + j / NX) * (0.11 + 0.02 * u)
            dv = V(math.cos(yy / 0.1), math.sin(yy / 0.1), 0)
            c0 = V(AX(z), 0, z)
            r = max(pcast(c0, dv) + 0.006, rprev[j]) + 0.0006 * (i > 0)     # клапан висит отвесно, не уходит между ног
            rprev[j] = r
            p = c0 + dv * (r + 0.004 * u)
            if u > 0.78:
                p.z += (0.012 + 0.03 * abs(noise.noise(V(yy * 55, 3, 1)))) * (u - 0.78) / 0.22
            vs.append(p)
    trng = random.Random(7)
    slits = {2: 17, 6: 19, 8: 20}                          # колонка -> с какой строки идёт разрыв до низа
    for i in range(NZp):
        for j in range(NX):
            if j in slits and i >= slits[j]:
                continue                                    # разрывы от рваного края вверх
            a_ = i * (NX + 1) + j
            fs.append((a_, a_ + 1, a_ + NX + 2, a_ + NX + 1))
    fl = solid(mesh_obj("FrontCloth", vs, fs, mats["cloth"]), 0.004)
    set_col(fl, lambda co: tuple(C(COL["cloth"]) * (0.7 + 0.35 * noise.noise(co * 50)) * (1 - 0.3 * smooth(0.5, 0.42, co.z))))
    out.append(fl)
    return out


def caster_tree(t):
    def cast(q, dv, R=0.4):
        loc, nrm, idx, dist = t.ray_cast(q, dv, R)
        return dist if loc is not None else 0.05
    return cast


def boots(mats):
    out = []
    bA, bB = C(COL["boot"][0]), C(COL["boot"][1])
    shafts = {}
    for s in (1, -1):
        A = V(LEG[2][0], s * LEG[2][1], LEG[2][2])
        K = V(LEG[1][0], s * LEG[1][1], LEG[1][2])

        def LA(z, A=A, K=K):
            return A + (K - A) * ((z - A.z) / (K.z - A.z))
        LOW = KC["boots"] == "low"
        zt = [0.06, 0.1, 0.14, 0.17, 0.18] if LOW else [0.06, 0.14, 0.25, 0.328, 0.34]
        shaft = tube(f"BootShaft{s}", [LA(z_) for z_ in zt],
                     [0.043, 0.041, 0.04, 0.043, 0.04] if LOW else [0.043, 0.042, 0.046, 0.051, 0.048], mats["leather"], n=30, NA=32,
                     bulge=lambda t, th: 0.05 * noise.noise(V(t * 6, th * 2, s)))
        set_col(shaft, lambda co: tuple((bA * 0.7 + bB * 0.3) * (0.75 + 0.3 * noise.noise(co * 40))))
        out.append(shaft)
        shafts[s] = shaft
        fd = V(1, s * 0.2, 0).normalized()                  # носки чуть врозь
        fy = V(-fd.y, fd.x, 0)

        def P(x, y, z, A=A, fd=fd, fy=fy):
            return V(A.x, A.y, 0) + fd * x + fy * y + V(0, 0, z)
        NF = 44
        fc = [P(-0.056 + 0.17 * k / (NF - 1), 0, 0.022) for k in range(NF)]
        ffr = frames_along(fc, V(0, 0, 1))
        FT = [(0, 0.03), (0.06, 0.05), (0.25, 0.056), (0.45, 0.044), (0.7, 0.026), (0.88, 0.022), (0.97, 0.013), (1, 0.004)]
        FW = [(0, 0.014), (0.05, 0.036), (0.25, 0.044), (0.55, 0.054), (0.8, 0.056), (0.93, 0.045), (1, 0.014)]

        def fsec(i, th):
            u = i / (NF - 1)
            s_, c_ = math.sin(th), math.cos(th)
            w = interp(FW, u)
            if s_ >= 0:
                z = interp(FT, u) * s_ ** 0.8
            else:
                z = max(-0.004, 0.03 * s_)
            return z, w * math.copysign(abs(c_) ** 0.8, c_)
        ft = sweep(f"BootFoot{s}", fc, ffr, fsec, 40, mats["leather"])
        sole = C(COL["sole"])
        set_col(ft, lambda co: tuple(bA * (0.75 + 0.3 * noise.noise(co * 45)) * (0.7 + 0.3 * smooth(0.02, 0.03, co.z))))
        out.append(ft)
        # подошва толстая, каблук выше
        fcs = [P(-0.06 + 0.178 * k / (NF - 1), 0, 0.0) for k in range(NF)]
        sfr = frames_along(fcs, V(0, 0, 1))

        def ssec(i, th):
            u = i / (NF - 1)
            h = 0.016 + 0.01 * smooth(0.3, 0.25, u)
            w = interp(FW, min(1.0, u * 1.02)) + 0.003
            s_, c_ = math.sin(th), math.cos(th)
            return h / 2 + h / 2 * math.copysign(abs(s_) ** 0.3, s_), w * math.copysign(abs(c_) ** 0.3, c_)
        so = sweep(f"BootSole{s}", fcs, sfr, ssec, 32, mats["leather"])
        set_col(so, lambda co: tuple(sole * (0.85 + 0.3 * noise.noise(co * 60))))
        out.append(so)
        # отворот голенища
        if KC["boots"] == "low":
            continue
        cf = tube(f"BootCuff{s}", [LA(0.296), LA(0.32), LA(0.345), LA(0.352)], [0.054, 0.057, 0.059, 0.054], mats["leather"], n=12, NA=36,
                  bulge=lambda t, th: 0.04 * noise.noise(V(th * 2, s, 3)) - 0.06 * smooth(0.25, 0.0, t) * (0.5 + 0.5 * math.sin(th * 7)))
        set_col(cf, lambda co: tuple(C("#6b5441") * (0.72 + 0.35 * noise.noise(co * 50))))
        out.append(cf)
    for s in (1, -1):
        A = V(LEG[2][0], s * LEG[2][1], LEG[2][2])
        bt = tree_of([shafts[s]] + ([bpy.data.objects["Body"]] + [o for o in bpy.context.scene.objects if o.name.startswith("PantLeg")]
                                    if KC["boots"] == "low" else []))

        def cast(q, dv, bt=bt):
            loc, nrm, idx, d = bt.ray_cast(q + dv * 0.12, -dv, 0.12)
            return 0.12 - d if loc is not None else 0.04
        K = V(LEG[1][0], s * LEG[1][1], LEG[1][2])
        a, b = A + (K - A) * ((0.075 - A.z) / (K.z - A.z)), A + (K - A) * ((0.295 - A.z) / (K.z - A.z))
        out.append(G.wraps_fit(mats, f"BootWrap{s}", a, b, cast, turns=4, w=0.024, hand=1, off=0.002, col=COL["wrap"]))
        out.append(G.wraps_fit(mats, f"BootWrapX{s}", a, b, cast, turns=2.5, w=0.018, hand=-1, off=0.004, ph0=1.1, col="#3e3026"))
        for q, z0 in enumerate((0.11, 0.215)):                 # ремни с пряжками снаружи
            ring = []
            for j in range(49):
                ph = 2 * math.pi * j / 48
                dv = V(math.cos(ph), math.sin(ph), 0)
                z = z0 + 0.012 * math.sin(ph) * s
                c = A + (K - A) * ((z - A.z) / (K.z - A.z))
                ring.append(c + dv * (cast(c, dv) + 0.009))
            o = flat_band(f"BootStrap{s}{q}", ring, 0.014, lambda p_, A=A: V(p_.x - A.x, p_.y - A.y, 0).normalized(), mats["leather"], COL["strap"])
            out.append(o)
            pb = ring[12 if s > 0 else 36]
            out.append(buckle(f"BootBuckle{s}{q}", pb, V(0, s, 0), V(0, 0, 1), mats, 0.011))
    return out


def bracers(mats, body_tree):
    out = []
    for s in (1, -1):
        Sh, El, Wr = ARM[s]
        ax_ = (Wr - El).normalized()
        a, b = Wr - ax_ * 0.012, Wr - ax_ * 0.098
        s1 = ax_.cross(V(0, 0, 1)).normalized()
        s2 = ax_.cross(s1)

        def cast(q, dv):
            loc, nrm, idx, d = body_tree.ray_cast(q, dv, 0.2)
            return d if loc is not None else 0.03
        NA_, NZ_ = 40, 12
        vs, fs = [], []
        rs = []
        for k in range(NZ_ + 1):
            u = k / NZ_
            q = a + (b - a) * u
            row = [cast(q, s1 * math.cos(2 * math.pi * j / NA_) + s2 * math.sin(2 * math.pi * j / NA_)) for j in range(NA_)]
            row = [min(r_, 0.045) for r_ in row]
            row = [(row[j - 1] + row[j] * 2 + row[(j + 1) % NA_]) / 4 for j in range(NA_)]
            rs.append(row)
        for k in range(NZ_ + 1):
            u = k / NZ_
            q = a + (b - a) * u
            for j in range(NA_):
                ph = 2 * math.pi * j / NA_
                dv = s1 * math.cos(ph) + s2 * math.sin(ph)
                vs.append(q + dv * (rs[k][j] + 0.004 + 0.002 * math.sin(u * math.pi)))
        for k in range(NZ_):
            for j in range(NA_):
                a_, b_ = k * NA_ + j, k * NA_ + (j + 1) % NA_
                fs.append((a_, b_, b_ + NA_, a_ + NA_))
        br = solid(mesh_obj(f"Bracer{s}", vs, fs, mats["leather"]), 0.005)
        set_col(br, lambda co: tuple(C(COL["bracer"]) * (0.78 + 0.3 * noise.noise(co * 70))))
        out.append(br)
        for q_, u in enumerate((0.2, 0.55, 0.88)):              # ремешки с пряжками
            k = int(u * NZ_)
            c = a + (b - a) * (k / NZ_)
            ring = []
            for j in range(NA_ + 1):
                ph = 2 * math.pi * j / NA_
                dv = s1 * math.cos(ph) + s2 * math.sin(ph)
                ring.append(c + dv * (rs[k][j % NA_] + 0.0085))
            o = tube(f"BracerStrap{s}{q_}", ring, [0.0052] * 3, mats["strap_flat"], n=NA_ * 2, NA=8, cap0=False, cap1=False,
                     ref_side=ax_, bulge=lambda t, th: 0.9 * abs(math.cos(th)) - 0.45)
            set_col(o, lambda co: lin(COL["strap"]))
            out.append(o)
            dv = V(0, s, 0)
            dv = (dv - ax_ * dv.dot(ax_)).normalized()
            j = min(range(NA_), key=lambda j: -(s1 * math.cos(2 * math.pi * j / NA_) + s2 * math.sin(2 * math.pi * j / NA_)).dot(dv))
            out.append(buckle(f"BracerBuckle{s}{q_}", c + dv * (rs[k][j] + 0.012), dv, ax_, mats, 0.008))
        # обмотка у запястья, из-под наруча
        def wcast(q, dv):
            loc, nrm, idx, d = body_tree.ray_cast(q, dv, 0.2)
            return min(d, 0.04) if loc is not None else 0.03
        out.append(G.wraps_fit(mats, f"WristWrap{s}", Wr + ax_ * 0.004, Wr - ax_ * 0.02, wcast, turns=3, w=0.012, hand=1, off=0.001,
                               col="#6a5a48"))
    return out


def pauldron(mats, body_tree, s=-1, S=1.0):
    """Наплечник: четыре внахлёст изогнутые пластины с бортиком, заклёпки, ремень под мышку. s — сторона, S — размер."""
    out = []
    Sh = ARM[s][0]
    C0 = Sh + V(0.0, s * 0.008, -0.024)
    outv, X, Z = V(0, s, 0), V(1, 0, 0), V(0, 0, 1)

    def cast(q, dv):
        loc, nrm, idx, d = body_tree.ray_cast(q, dv, 0.3)
        return d if loc is not None else 0.05
    for k, (b0, b1) in enumerate(((40, 110), (14, 48), (-12, 20), (-38, -6))):
        NU, NV = 30, 8
        vs, fs = [], []
        for i in range(NV + 1):
            b = math.radians(b0 + (b1 - b0) * i / NV)
            for j in range(NU + 1):
                a = math.radians(-62 + 124 * j / NU)
                d = (outv * math.cos(b) + Z * math.sin(b)) * math.cos(a) + X * math.sin(a)
                e = V(d.x * 0.078 * S, d.y * 0.06 * S, d.z * 0.068 * S)
                r = max(e.length, min(cast(C0, d), e.length * 1.12) + 0.012) + 0.006 * (3 - k)
                vs.append(C0 + d * r)
        for i in range(NV):
            for j in range(NU):
                a_ = i * (NU + 1) + j
                fs.append((a_, a_ + 1, a_ + NU + 2, a_ + NU + 1))
        pl = solid(mesh_obj(f"Pauldron{s}_{k}", vs, fs, mats["pot"]), 0.006, off=1.0)
        bev = pl.modifiers.new("Bev", "BEVEL")
        bev.width = 0.0015
        set_col(pl, iron_col(V(k * 3, 1, 2), 0.55))
        out.append(pl)
        rim = []
        b = math.radians(b0)
        for j in range(NU + 1):
            a = math.radians(-62 + 124 * j / NU)
            d = (outv * math.cos(b) + Z * math.sin(b)) * math.cos(a) + X * math.sin(a)
            e = V(d.x * 0.078 * S, d.y * 0.06 * S, d.z * 0.068 * S)
            r = max(e.length, min(cast(C0, d), e.length * 1.12) + 0.012) + 0.006 * (3 - k) + 0.004
            rim.append(C0 + d * r)
        rm = tube(f"PaulRim{s}_{k}", rim, [0.0042] * 3, mats["pot"], n=60, NA=8)
        set_col(rm, iron_col(V(k, 5, 2), 0.4))
        out.append(rm)
        b = math.radians(b0 + 4)
        for j in range(7):                                     # заклёпки по нижнему краю
            a = math.radians(-52 + 104 * j / 6)
            d = (outv * math.cos(b) + Z * math.sin(b)) * math.cos(a) + X * math.sin(a)
            e = V(d.x * 0.078 * S, d.y * 0.06 * S, d.z * 0.068 * S)
            r = max(e.length, min(cast(C0, d), e.length * 1.12) + 0.012) + 0.006 * (3 - k) + 0.008
            out.append(ball(f"PaulRivet{s}_{k}{j}", C0 + d * r, 0.0035, mats["pot_plain"]))
    # ремень: от переднего края наплечника под мышкой к заднему
    ctrl = [Sh + V(0.07, -s * 0.0, -0.035), Sh + V(0.045, -s * 0.03, -0.06), Sh + V(0.0, -s * 0.045, -0.068),
            Sh + V(-0.045, -s * 0.03, -0.06), Sh + V(-0.07, 0.0, -0.035)]
    pts = []
    for p in catmull(ctrl, 30):
        loc, nrm, idx, d = body_tree.find_nearest(p)
        pts.append(loc + nrm * 0.006)
    out.append(flat_band(f"PaulStrap{s}", pts, 0.018, lambda p_: body_tree.find_nearest(p_)[1], mats["leather"], COL["strap"]))
    return out


def necklace(mats, ptree):
    out = []
    pts = []
    for k in range(49):
        a = 2 * math.pi * k / 48
        z = 0.872 - 0.04 * max(0.0, math.cos(a)) ** 2
        q = V(AX(z) + 0.004 + 0.06 * math.cos(a), 0.058 * math.sin(a), z)
        loc, n_, idx, d = ptree.find_nearest(q)
        pts.append(loc + n_ * 0.01)
    cord = tube("Cord", pts, [0.003] * 3, mats["rope"], n=96, NA=8, cap0=False, cap1=False)
    set_col(cord, lambda co: lin(COL["cord"]))
    out.append(cord)
    for k in range(7):
        i = 48 - 3 + k if k < 3 else k - 3
        b = pts[i % 48]
        n_ = ptree.find_nearest(b)[1]
        ln = 0.032 - 0.005 * abs(k - 3)
        t = cone(f"Fang{k}", b + n_ * 0.004, b + n_ * 0.012 + V(0, 0, -ln), 0.0058, mats["tooth"], NA=10, n=8, bend=n_ * 0.004)
        set_col(t, lambda co: lin(COL["tooth"]))
        out.append(t)
    return out


def cleaver(mats):
    """Мясницкий тесак: рукоять в кулаке, широкое лезвие висит вниз-вперёд, обух снаружи, лезвие к ноге."""
    F, ax = G.GRIP_F[-1]
    out = []
    side = V(0.3, 1, 0)
    side = (side - ax * side.dot(ax)).normalized()            # внутрь-вперёд, поперёк рукояти
    nrm = ax.cross(side).normalized()
    h0 = F - ax * 0.042
    out.append(tube("CleaverGrip", [h0, F, F + ax * 0.048], [0.0115, 0.012, 0.012], mats["leather"], n=12, NA=14))
    set_col(out[-1], lambda co: lin("#3a2a20"))
    g1 = ax.cross(V(0, 0, 1)).normalized()
    g2 = ax.cross(g1)
    wr = [h0 + ax * (0.09 * t) + (g1 * math.cos(t * 2 * math.pi * 7) + g2 * math.sin(t * 2 * math.pi * 7)) * 0.0128 for t in
          [i / 160 for i in range(161)]]
    o = tube("CleaverWrap", wr, [0.0032] * 3, mats["rope"], n=320, NA=6)
    set_col(o, lambda co: lin("#5a4632"))
    out.append(o)
    out.append(ball("CleaverPommel", h0 - ax * 0.006, 0.014, mats["pot_plain"], (1, 1, 1)))
    top = F + ax * 0.048
    L, W = 0.26, 0.11
    rng = random.Random(9)
    NU, NV = 40, 10
    vs = []
    for i in range(NU + 1):
        u = i / NU
        for j in range(NV + 1):
            v = j / NV
            uu = u * L - 0.03 * v * smooth(0.85, 1.0, u)            # скошенный конец
            w = W * (0.9 + 0.1 * u)
            off = side * (-0.012 + w * v) + ax * uu
            th = 0.011 * (1 - v) ** 1.3 + 0.0015
            if j == NV and 0.05 < u < 0.97 and rng.random() < 0.18:
                off -= side * rng.uniform(0.002, 0.007)          # щербины
            vs.append((top + off, th))
    verts = [p + nrm * (t / 2) for p, t in vs] + [p - nrm * (t / 2) for p, t in vs]
    N = len(vs)
    fs = []
    for i in range(NU):
        for j in range(NV):
            a_ = i * (NV + 1) + j
            q = (a_, a_ + 1, a_ + NV + 2, a_ + NV + 1)
            fs.append(q)
            fs.append(tuple(N + x for x in reversed(q)))
    for i in range(NU):
        for j in (0, NV):
            a_, b_ = i * (NV + 1) + j, (i + 1) * (NV + 1) + j
            fs.append((a_, b_, N + b_, N + a_) if j == 0 else (b_, a_, N + a_, N + b_))
    for j in range(NV):
        for i in (0, NU):
            a_, b_ = i * (NV + 1) + j, i * (NV + 1) + j + 1
            fs.append((b_, a_, N + a_, N + b_) if i == 0 else (a_, b_, N + b_, N + a_))
    bl = mesh_obj("CleaverBlade", verts, fs, mats["pot"])
    st, rs = C("#8a8a8c"), C(COL["rust"])
    set_col(bl, lambda co: tuple(st * (0.72 + 0.3 * noise.noise(co * 60)) * (1 - 0.4 * smooth(0.2, 0.55, noise.noise(co * 18)))
                                 + rs * 0.4 * smooth(0.2, 0.55, noise.noise(co * 18))))
    out.append(bl)
    for k, u in enumerate((0.34, 0.5)):                   # отверстия у обуха
        c = top + ax * (L * u) + side * (-0.012 + W * 0.18)
        bpy.ops.mesh.primitive_cylinder_add(radius=0.0075, depth=0.016, vertices=20, location=c)
        hl = bpy.context.object
        hl.name = f"CleaverHole{k}"
        hl.rotation_euler = nrm.to_track_quat("Z", "Y").to_euler()
        hl.data.materials.append(mats["mouth"])
        out.append(hl)
    for k in range(3):
        out.append(ball(f"CleaverRivet{k}", top + ax * (0.012 + 0.02 * k) - side * 0.004 + nrm * 0.007, 0.0035, mats["pot_plain"]))
    return out



# ================================================================ касты: доспех, шлем, щит, оружие, фартук, гончие
def ring_around(axis_a, axis_b, u, tree, off, n=48):
    """Кольцо вокруг оси конечности на доле u, по поверхности дерева + off."""
    ax_ = (axis_b - axis_a).normalized()
    c = axis_a + (axis_b - axis_a) * u
    s1 = ax_.cross(V(0, 0, 1))
    s1 = (s1 if s1.length > 1e-4 else ax_.cross(V(1, 0, 0))).normalized()
    s2 = ax_.cross(s1)
    pts = []
    for j in range(n + 1):
        ph = 2 * math.pi * j / n
        dv = s1 * math.cos(ph) + s2 * math.sin(ph)
        loc, nrm, idx, d = tree.ray_cast(c, dv, 0.25)
        pts.append(c + dv * ((d if loc is not None else 0.04) + off))
    return pts, ax_


def plate_band(name, pts_a, pts_b, mats, col_sd, th=0.005):
    """Пластина между двумя линиями точек (полоса), металл с бортиком."""
    vs = pts_a + pts_b
    n = len(pts_a)
    fs = [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)]
    o = solid(mesh_obj(name, vs, fs, mats["pot"]), th)
    bev = o.modifiers.new("Bev", "BEVEL")
    bev.width = 0.0015
    set_col(o, iron_col(col_sd, 0.32, 55.0, "#6c6966"))
    return o


def armor_latnik(mats, btree, ptree):
    """Латы: ламели на груди и спине, наручи и налокотники, набедренные пластины, наколенники и поножи."""
    out = []
    pc = caster_tree(ptree)
    # ламели корпуса: перёд и спина отдельно (не лезут под мышки)
    for k in range(7):
        z0 = 0.712 + k * 0.022
        zt = z0 + 0.03
        for side, (t0, t1) in (("F", (-1.15, 1.15)), ("B", (math.pi - 1.2, math.pi + 1.2))):
            if z0 > 0.82 and side == "F":
                t0, t1 = -0.95, 0.95
            ra, rb = [], []
            for j in range(37):
                th = t0 + (t1 - t0) * j / 36
                dv = V(math.cos(th), math.sin(th), 0)
                for z_, lst in ((z0, ra), (zt, rb)):
                    r = pc(V(AX(z_), 0, z_), dv) + 0.02 + 0.004 * (6 - k) * 0.3
                    lst.append(V(AX(z_), 0, z_) + dv * r + V(0, 0, 0))
            out.append(plate_band(f"Lame{side}{k}", ra, rb, mats, V(k, 3, 1)))
            for j in (6, 18, 30):
                out.append(ball(f"LameRivet{side}{k}{j}", (ra[j] + rb[j]) / 2 + (ra[j] - V(AX(z0), 0, z0)).normalized() * 0.005,
                                0.0032, mats["pot_plain"]))
    # горжет: кольцо у шеи
    gz = 0.866
    g = []
    for j in range(49):
        th = 2 * math.pi * j / 48
        dv = V(math.cos(th), math.sin(th), 0)
        g.append(V(AX(gz), 0, gz) + dv * (pc(V(AX(gz), 0, gz), dv) + 0.016))
    out.append(tube("Gorget", g, [0.012] * 3, mats["pot"], n=96, NA=12, cap0=False, cap1=False,
                    bulge=lambda t, th: 0.6 * abs(math.cos(th)) - 0.3))
    set_col(out[-1], iron_col(V(4, 4, 4), 0.45))
    # руки: кольца на плече, налокотник, наруч из пластин
    for s in (1, -1):
        Sh, El, Wr = ARM[s]
        for q, u in enumerate((0.42, 0.62)):
            pa, ax_ = ring_around(Sh, El, u, btree, 0.008)
            pb = [p_ + ax_ * 0.026 for p_ in pa]
            out.append(plate_band(f"Rere{s}{q}", pa, pb, mats, V(s, q, 5)))
        ou = (El - (Sh + Wr) / 2)
        ou = ou.normalized() if ou.length > 1e-4 else V(0, s, 0)
        cop = ball(f"Couter{s}", El + ou * 0.032, 0.03, mats["pot"], (1.0, 1.0, 0.7))
        set_col(cop, iron_col(V(s, 7, 1), 0.45))
        out.append(cop)
        for q, u in enumerate((0.12, 0.38, 0.64)):
            pa, ax_ = ring_around(El, Wr, u, btree, 0.008)
            pb = [p_ + ax_ * 0.032 for p_ in pa]
            out.append(plate_band(f"Vamb{s}{q}", pa, pb, mats, V(s, q, 9)))
    # набедренники: широкие пластины от пояса над бёдрами, два ряда
    for s in (1, -1):
        for q, (z0, z1, th0, th1) in enumerate(((0.70, 0.6, 0.15, 0.95), (0.62, 0.52, 0.2, 1.0))):
            ra, rb = [], []
            for j in range(17):
                th = s * (th0 + (th1 - th0) * j / 16)
                dv = V(math.cos(th), math.sin(th), 0)
                for z_, lst in ((z0, ra), (z1, rb)):
                    r = 0.135 + 0.012 * q + (0.7 - z_) * 0.25
                    lst.append(V(AX(z_), 0, z_) + dv * r)
            out.append(plate_band(f"Tasset{s}{q}", ra, rb, mats, V(s, q, 2)))
    # наколенники и поножи поверх сапог
    for s in (1, -1):
        K_ = V(LEG[1][0], s * LEG[1][1], LEG[1][2])
        A_ = V(LEG[2][0], s * LEG[2][1], LEG[2][2])
        kc = ball(f"KneeCop{s}", K_ + V(0.055, 0, 0.012), 0.036, mats["pot"], (0.6, 1.0, 1.0))
        set_col(kc, iron_col(V(s, 2, 8), 0.45))
        out.append(kc)
        gv, gf = [], []
        for i in range(9):
            u = i / 8
            c = A_ + (K_ - A_) * (0.12 + 0.75 * u)
            for j in range(11):
                th = -1.1 + 2.2 * j / 10
                gv.append(c + V(math.cos(th), math.sin(th), 0) * (0.06 + 0.004 * math.sin(math.pi * u)))
        for i in range(8):
            for j in range(10):
                a_ = i * 11 + j
                gf.append((a_, a_ + 1, a_ + 12, a_ + 11))
        gr = solid(mesh_obj(f"Greave{s}", gv, gf, mats["pot"]), 0.005)
        set_col(gr, iron_col(V(s, 5, 5), 0.5))
        out.append(gr)
    return out


def great_helm(mats):
    """Топхельм: колпак по голове с плоской макушкой, смотровая щель, дыхательные отверстия, гребень спереди; хвост выходит сверху."""
    sk = bpy.data.objects["Skull"]
    P = [sk.matrix_world @ v.co for v in sk.data.vertices]
    xs = [p.x for p in P]
    ys = [p.y for p in P]
    cx, cy = (min(xs) + max(xs)) / 2, 0.0
    a, b = (max(xs) - min(xs)) / 2 + 0.018, (max(ys) - min(ys)) / 2 + 0.024
    z0, z1 = 0.884, 1.006
    NA, NZ = 64, 26
    vs, fs, cols = [], [], []
    for k in range(NZ + 1):
        u = k / NZ
        z = z0 + (z1 - z0) * u
        sc = 1.0 - 0.1 * smooth(0.82, 1.0, u) - 0.02 * smooth(0.3, 0.0, u)
        for j in range(NA):
            th = 2 * math.pi * j / NA
            c_, s_ = math.cos(th), math.sin(th)
            ex = 2 / 3.0
            x = cx + a * sc * math.copysign(abs(c_) ** ex, c_) + 0.006 * max(0.0, c_) ** 8
            y = cy + b * sc * math.copysign(abs(s_) ** ex, s_)
            vs.append(V(x, y, z))
    for k in range(NZ):
        for j in range(NA):
            a0, b0 = k * NA + j, k * NA + (j + 1) % NA
            fs.append((a0, b0, b0 + NA, a0 + NA))
    top = len(vs)
    vs.append(V(cx, cy, z1 + 0.004))
    fs += [(top, (NZ * NA) + (j + 1) % NA, NZ * NA + j)[::-1] for j in range(NA)]
    h = solid(mesh_obj("GreatHelm", vs, fs, mats["pot"]), 0.006, off=1.0)
    bev = h.modifiers.new("Bev", "BEVEL")
    bev.width = 0.0015
    zs = 0.952                                            # щель на уровне глаз

    def hcol(co):
        c = iron_col(V(2, 9, 4), 0.4)(co)
        th = math.atan2(co.y, co.x - cx)
        slit = smooth(0.006, 0.003, abs(co.z - zs)) * smooth(1.0, 0.85, abs(th)) * smooth(0.06, 0.12, abs(th))
        holes = 0.0
        for hy in (-0.03, -0.042, -0.054):
            for hz in (0.924, 0.912, 0.9):
                d = math.hypot(co.y - hy, co.z - hz)
                holes = max(holes, smooth(0.0035, 0.002, d) * (co.x > cx))
        k = max(slit, holes)
        return tuple(np.array(c) * (1 - 0.95 * k))
    set_col(h, hcol)
    out = [h]
    out.append(tube("HelmRidge", [V(cx + a + 0.002, 0, z0 + 0.004), V(cx + a + 0.008, 0, 0.95), V(cx + a * 0.88, 0, z1 - 0.004)],
                    [0.006, 0.007, 0.005], mats["pot"], n=24, NA=10))
    set_col(out[-1], iron_col(V(1, 1, 1), 0.4))
    for zz in (z0 + 0.008, 0.975):                        # обручи с заклёпками
        ring = []
        for j in range(65):
            th = 2 * math.pi * j / 64
            c_, s_ = math.cos(th), math.sin(th)
            ring.append(V(cx + (a + 0.005) * math.copysign(abs(c_) ** (2 / 3), c_), (b + 0.005) * math.copysign(abs(s_) ** (2 / 3), s_), zz))
        out.append(tube(f"HelmBand{zz:.3f}", ring, [0.0045] * 3, mats["pot"], n=128, NA=8, cap0=False, cap1=False))
        set_col(out[-1], iron_col(V(3, 3, zz * 10), 0.5))
        for j in range(0, 64, 6):
            out.append(ball(f"HelmRivet{zz:.3f}_{j}", ring[j] + (ring[j] - V(cx, 0, zz)).normalized() * 0.004, 0.003, mats["pot_plain"]))
    # прячем под шлемом лицо и уши, оставляем хвост и узел
    for o in list(bpy.context.scene.objects):
        if o.name.startswith(("Ear", "Tragus", "HairTop", "HairLoose", "HairCap", "Eye", "Lid", "Nose", "Nostril", "Tusk", "Fang")):
            if not o.name.startswith("Fang"):
                bpy.data.objects.remove(o, do_unlink=True)
    return out


def shield(mats):
    """Круглый щит из досок: железный обод, умбон с ромбом, заклёпки; висит за спиной, выглядывает над правым плечом."""
    out = []
    R = 0.15
    c = V(-0.105, -0.06, 0.8)
    nrm = V(-0.85, -0.35, 0.25).normalized()
    u_ = nrm.cross(V(0, 0, 1)).normalized()
    v_ = nrm.cross(u_).normalized()
    bpy.ops.mesh.primitive_cylinder_add(radius=R, depth=0.018, vertices=64, location=c)
    d = bpy.context.object
    d.name = "Shield"
    d.rotation_euler = nrm.to_track_quat("Z", "Y").to_euler()
    d.data.materials.append(mats["wood"])
    w1, w2 = C("#6a4a32"), C("#4c3424")
    Mi = d.matrix_world.inverted()

    def scol(co):
        k = int((co.x + R) / (2 * R / 7))
        m = (k * 0.41) % 1.0
        c_ = w1 * (1 - m) + w2 * m
        return tuple(c_ * (0.75 + 0.3 * noise.noise(V(co.x * 80, co.y * 6, 1))) * (1 - 0.5 * smooth(0.012, 0.004, abs(((co.x + R) % (2 * R / 7)) - 0.0))))
    set_col(d, scol)
    out.append(d)
    rim = [c + (u_ * math.cos(2 * math.pi * j / 64) + v_ * math.sin(2 * math.pi * j / 64)) * R - nrm * 0.0 for j in range(65)]
    out.append(tube("ShieldRim", rim, [0.011] * 3, mats["pot"], n=128, NA=10, cap0=False, cap1=False))
    set_col(out[-1], iron_col(V(6, 6, 6), 0.5))
    boss = ball("ShieldBoss", c - nrm * 0.004, 0.036, mats["pot"])
    set_col(boss, iron_col(V(7, 2, 2), 0.45))
    out.append(boss)
    for j in range(16):
        a = 2 * math.pi * j / 16
        out.append(ball(f"ShieldRivet{j}", c + (u_ * math.cos(a) + v_ * math.sin(a)) * (R - 0.018) - nrm * 0.011, 0.0045, mats["pot_plain"]))
    return out


def weapon_hammer(mats):
    """Боевой молот стоит бойком на земле, руки лежат на конце рукояти."""
    out = []
    F1, F2 = G.GRIP_F[1][0], G.GRIP_F[-1][0]
    hx, hy = (F1.x + F2.x) / 2, (F1.y + F2.y) / 2
    ztop = max(F1.z, F2.z) + 0.05
    out.append(tube("HammerShaft", [V(hx, hy, 0.09), V(hx, hy, ztop)], [0.014, 0.013], mats["wood"], n=24, NA=16))
    set_col(out[-1], lambda co: tuple(C("#5a4030") * (0.75 + 0.3 * noise.noise(V(co.x * 30, co.y * 30, co.z * 200)))))
    wr = [V(hx, hy, ztop - 0.12 + 0.11 * t) + V(math.cos(t * 2 * math.pi * 6), math.sin(t * 2 * math.pi * 6), 0) * 0.0155
          for t in [i / 150 for i in range(151)]]
    out.append(tube("HammerWrap", wr, [0.0034] * 3, mats["leather"], n=300, NA=6))
    set_col(out[-1], lambda co: lin("#3a2a20"))
    out.append(ball("HammerPommel", V(hx, hy, ztop + 0.008), 0.02, mats["pot"], (1, 1, 0.8)))
    set_col(out[-1], iron_col(V(1, 2, 3), 0.4))
    bpy.ops.mesh.primitive_cube_add(size=1, location=(hx, hy, 0.05))
    hd = bpy.context.object
    hd.name = "HammerHead"
    hd.scale = (0.085, 0.16, 0.095)
    bev = hd.modifiers.new("Bev", "BEVEL")
    bev.width = 0.008
    bev.segments = 2
    hd.data.materials.append(mats["pot"])
    bpy.ops.object.transform_apply(scale=True)
    set_col(hd, iron_col(V(5, 5, 1), 0.5))
    out.append(hd)
    out.append(cone("HammerSpike", V(hx, hy, 0.0), V(hx, hy, -0.03), 0.02, mats["pot"], NA=12, n=6))
    return out


def axe(mats, side, name, size=1.0):
    """Боевой топор: рукоять в кулаке, бородатое лезвие вниз-наружу."""
    F, ax = G.GRIP_F[side]
    out = []
    top = F - ax * 0.05
    bot = F + ax * 0.22 * size
    out.append(tube(f"{name}Haft", [top, F, bot], [0.012, 0.012, 0.011], mats["wood"], n=20, NA=14))
    set_col(out[-1], lambda co: tuple(C("#5c4130") * (0.75 + 0.3 * noise.noise(co * 120))))
    hd = top - ax * 0.0
    out_ = V(0, side, 0)
    out_ = (out_ - ax * out_.dot(ax)).normalized()
    nrm = ax.cross(out_).normalized()
    # голова топора у верхнего конца рукояти (рукоять держат за низ — топор висит лезвием вверх-наружу)
    hd = bot
    pts = []
    L = 0.095 * size
    for i in range(13):
        u = i / 12
        ww = 0.026 + 0.085 * u ** 1.8                       # широкое лезвие полумесяцем
        pts.append((hd + ax * (0.008 * u * u) - out_ * 0.0 + out_ * (L * u - 0.012 * (1 - abs(2 * u - 1)) * 0), ww))
    vs = []
    for (c, ww) in pts:
        for j in range(5):
            v = j / 4
            p_ = c + ax * (-ww * 0.6 + ww * 1.1 * v)
            th = (0.012 * (1 - smooth(0.6, 1.0, (c - hd).length / L)) + 0.0015)
            vs.append((p_, th))
    verts = [p_ + nrm * (t / 2) for p_, t in vs] + [p_ - nrm * (t / 2) for p_, t in vs]
    N = len(vs)
    fs = []
    for i in range(12):
        for j in range(4):
            a_ = i * 5 + j
            q = (a_, a_ + 1, a_ + 6, a_ + 5)
            fs.append(q)
            fs.append(tuple(N + x for x in reversed(q)))
    for i in range(12):
        for j in (0, 4):
            a_, b_ = i * 5 + j, (i + 1) * 5 + j
            fs.append((a_, b_, N + b_, N + a_) if j == 0 else (b_, a_, N + a_, N + b_))
    for j in range(4):
        a_, b_ = 12 * 5 + j, 12 * 5 + j + 1
        fs.append((a_, b_, N + b_, N + a_))
    bl = mesh_obj(f"{name}Head", verts, fs, mats["pot"])
    set_col(bl, iron_col(V(side, 4, 2), 0.45))
    out.append(bl)
    return out


def weapon_javelin(mats):
    F, ax = G.GRIP_F[-1]
    out = []
    a, b = F + V(0, 0, -0.26), F + V(0, 0, 0.3)
    out.append(tube("JavShaft", [a, F, b], [0.009, 0.0095, 0.009], mats["wood"], n=24, NA=12))
    set_col(out[-1], lambda co: tuple(C("#6a5038") * (0.75 + 0.3 * noise.noise(V(co.x * 40, co.y * 40, co.z * 300)))))
    out.append(cone("JavHead", b - V(0, 0, 0.01), b + V(0, 0, 0.09), 0.02, mats["pot"], NA=4, n=10, bend=V(0, 0, 0)))
    set_col(out[-1], iron_col(V(2, 2, 2), 0.4))
    out.append(cone("JavButt", a + V(0, 0, 0.01), a - V(0, 0, 0.03), 0.01, mats["pot"], NA=8, n=4))
    return out


def quiver(mats):
    """Колчан за спиной наискось (правое плечо — левое бедро) с пятью дротиками, наконечники над плечом."""
    out = []
    top, bot = V(-0.105, -0.07, 0.9), V(-0.1, 0.06, 0.62)
    out.append(tube("Quiver", [bot, (bot + top) / 2, top], [0.032, 0.036, 0.04], mats["leather"], n=24, NA=24))
    set_col(out[-1], lambda co: tuple(C("#5a4130") * (0.75 + 0.3 * noise.noise(co * 60))))
    ax_ = (top - bot).normalized()
    for q, u in enumerate((0.15, 0.85)):
        c = bot + (top - bot) * u
        ring = [c + (V(0, 0, 1).cross(ax_).normalized() * math.cos(t) + ax_.cross(V(0, 0, 1).cross(ax_).normalized()) * math.sin(t)) * 0.041
                for t in [2 * math.pi * j / 32 for j in range(33)]]
        out.append(tube(f"QuiverBand{q}", ring, [0.005] * 3, mats["leather"], n=64, NA=6, cap0=False, cap1=False))
        set_col(out[-1], lambda co: lin(COL["strap"]))
    rng = random.Random(5)
    for k in range(5):
        off = V(0, rng.uniform(-0.018, 0.018), rng.uniform(-0.012, 0.012)) + V(rng.uniform(-0.012, 0.012), 0, 0)
        a = top - ax_ * 0.12 + off
        b = top + ax_ * rng.uniform(0.09, 0.14) + off
        out.append(tube(f"QJav{k}", [a, b], [0.008, 0.008], mats["wood"], n=6, NA=8))
        set_col(out[-1], lambda co: lin("#6a5038"))
        out.append(cone(f"QJavHead{k}", b, b + ax_ * 0.07, 0.016, mats["pot"], NA=4, n=8))
        set_col(out[-1], iron_col(V(k, 1, 1), 0.4))
    return out


def belt_axes(mats):
    out = []
    for q, y in enumerate((0.105, 0.123)):
        c = V(0.07 - 0.012 * q, y, 0.70)
        F = c + V(0, 0, 0.0)
        a, b = c + V(0.004, 0, -0.1), c + V(0, 0, 0.07)
        out.append(tube(f"BeltAxeHaft{q}", [a, b], [0.008, 0.008], mats["wood"], n=6, NA=10))
        set_col(out[-1], lambda co: lin("#5c4130"))
        vs = [b + V(0.004, 0, -0.012), b + V(0.004, 0.045, -0.03), b + V(0.004, 0.05, 0.03), b + V(0.004, 0, 0.012)]
        bl = solid(mesh_obj(f"BeltAxeHead{q}", vs, [(0, 1, 2, 3)], mats["pot"]), 0.005, off=0.0)
        set_col(bl, iron_col(V(q, 2, 7), 0.4))
        out.append(bl)
    return out


def apron(mats, ptree, btree):
    """Кожаный фартук псаря: нагрудник от груди, широкий подол до колен, лямки через плечи крест-накрест на спине."""
    out = []
    pc = caster_tree(ptree)
    vs, fs = [], []
    NX, NZp = 14, 34
    rprev = [0.0] * (NX + 1)
    for i in range(NZp + 1):
        u = i / NZp
        z = 0.86 - (0.86 - 0.43) * u
        half = interp([(0.86, 0.07), (0.8, 0.09), (0.72, 0.11), (0.6, 0.13), (0.43, 0.14)], z)
        for j in range(NX + 1):
            yy = (-1 + 2 * j / NX) * half
            th = yy / 0.11
            dv = V(math.cos(th), math.sin(th), 0)
            c0 = V(AX(z), 0, z)
            r = pc(c0, dv) + 0.012 if z > 0.62 else 0.0
            if z <= 0.62:
                cst = caster([bpy.data.objects["Body"]] + [o for o in bpy.context.scene.objects if o.name.startswith("Pant")])
                r = cst(c0, dv) + 0.014
            r = max(r, rprev[j]) if z < 0.7 else r
            rprev[j] = r
            p = c0 + dv * r
            if u > 0.9:
                p.z += 0.015 * abs(noise.noise(V(yy * 50, 2, 3))) * (u - 0.9) / 0.1
            vs.append(p)
    for i in range(NZp):
        for j in range(NX):
            a_ = i * (NX + 1) + j
            fs.append((a_, a_ + 1, a_ + NX + 2, a_ + NX + 1))
    ap = solid(mesh_obj("Apron", vs, fs, mats["leather"]), 0.005)
    aA, aB = C("#4e3a2c"), C("#3a2b21")
    set_col(ap, lambda co: tuple((aA * 0.6 + aB * 0.4) * (0.72 + 0.35 * noise.noise(co * 35)) * (1 - 0.25 * smooth(0.5, 0.44, co.z))))
    out.append(ap)
    nf = tree_normal(ptree)
    for s in (1, -1):                                       # лямки: от верхних углов нагрудника через плечо на спину крест-накрест
        ctrl = [V(0.07, s * 0.06, 0.855), V(0.03, s * 0.088, 0.88), V(-0.04, s * 0.07, 0.86), V(-0.07, s * 0.0, 0.79),
                V(-0.06, -s * 0.08, 0.72)]
        pts = surf_path(ptree, ctrl, 0.008, 60)
        out.append(flat_band(f"ApronStrap{s}", pts, 0.026, nf, mats["leather"], "#3e2e22"))
        out.append(buckle(f"ApronBuckle{s}", pts[3], nf(pts[3]), V(0, 0, 1), mats, 0.012))
    return out


def chain_links(name, pts, mats, link=0.016, rad=0.0032):
    """Цепь по точкам: звенья-кольца, через одно повёрнуты на 90°."""
    out = []
    cps = catmull(pts, 200)
    L = sum((cps[i + 1] - cps[i]).length for i in range(len(cps) - 1))
    n = max(2, int(L / (link * 0.78)))
    acc = [0.0]
    for i in range(len(cps) - 1):
        acc.append(acc[-1] + (cps[i + 1] - cps[i]).length)
    vs_all, fs_all = [], []
    for k in range(n):
        t = L * k / n
        i = max(0, min(len(cps) - 2, next((j for j in range(len(acc) - 1) if acc[j + 1] >= t), len(cps) - 2)))
        c = cps[i]
        d = (cps[i + 1] - cps[i]).normalized()
        u = d.cross(V(0, 0, 1))
        u = (u if u.length > 1e-4 else d.cross(V(1, 0, 0))).normalized()
        w = d.cross(u)
        if k % 2:
            u, w = w, u
        base = len(vs_all)
        NU, NV = 12, 6
        for a in range(NU):
            th = 2 * math.pi * a / NU
            rc = d * (math.cos(th) * link * 0.5) + u * (math.sin(th) * link * 0.3)
            for b in range(NV):
                ph = 2 * math.pi * b / NV
                rn = (rc.normalized() * math.cos(ph) + w * math.sin(ph)) * rad
                vs_all.append(c + rc + rn)
        for a in range(NU):
            for b in range(NV):
                fs_all.append((base + a * NV + b, base + ((a + 1) % NU) * NV + b, base + ((a + 1) % NU) * NV + (b + 1) % NV,
                               base + a * NV + (b + 1) % NV))
    o = mesh_obj(name, vs_all, fs_all, mats["pot"])
    for p_ in o.data.polygons:
        p_.use_smooth = True
    set_col(o, iron_col(V(len(name), 1, 1), 0.5))
    out.append(o)
    return out


def whip_rope(mats):
    """Свёрнутая верёвка с крюком в правой руке."""
    F, ax = G.GRIP_F[-1]
    out = []
    pts = []
    c0 = F + V(0.0, 0.0, -0.04)
    for k in range(5):                                     # кольца бухты, свисают из кулака
        for j in range(33):
            th = 2 * math.pi * j / 32
            r = 0.055 + 0.004 * k
            pts.append(c0 + V(math.sin(th) * r * 0.35 + 0.004 * k, math.sin(th) * r * 0.15, -r + math.cos(th) * r) + V(0, 0.004 * k, 0))
    o = tube("RopeCoil", pts, [0.0055] * 3, mats["rope"], n=len(pts) * 2, NA=8)
    set_col(o, lambda co: tuple(C("#7a6448") * (0.8 + 0.3 * noise.noise(co * 200))))
    out.append(o)
    tail = [c0 + V(0.01, 0.0, -0.11), c0 + V(0.04, -0.02, -0.2), c0 + V(0.05, -0.02, -0.32), c0 + V(0.045, -0.02, -0.4)]
    o = tube("RopeTail", tail, [0.0055] * 3, mats["rope"], n=40, NA=8)
    set_col(o, lambda co: tuple(C("#7a6448") * (0.8 + 0.3 * noise.noise(co * 200))))
    out.append(o)
    h0 = tail[-1]
    hook = [h0, h0 + V(0, 0, -0.03), h0 + V(0.012, 0, -0.05), h0 + V(0.03, 0, -0.045), h0 + V(0.034, 0, -0.03)]
    out.append(tube("RopeHook", hook, [0.006, 0.006, 0.0055, 0.005, 0.003], mats["pot"], n=30, NA=10))
    set_col(out[-1], iron_col(V(1, 9, 3), 0.5))
    return out


def belt_chains(mats):
    out = []
    for q, (y0, y1, sag) in enumerate(((0.09, 0.03, 0.09), (0.11, 0.05, 0.13), (-0.08, -0.11, 0.08))):
        a, b = V(0.105, y0, 0.71), V(0.11, y1, 0.71)
        if y0 < 0:
            a, b = V(0.07, -0.1, 0.71), V(0.0, -0.125, 0.71)
        mid = (a + b) / 2 + V(0.012, 0, -sag)
        out += chain_links(f"BeltChain{q}", [a, mid, b], mats, link=0.016, rad=0.003)
    return out


def hellhounds(mats, n=2):
    """Адские гончие: чёрные собаки с телёнка, глаза-угли, дымящаяся пасть, ошейники с шипами; сидят на цепи у левой руки."""
    out = []
    harness0 = G.build_wolf_harness
    G.build_wolf_harness = lambda *a, **k_: []
    eye = bpy.data.materials.new("HoundEye")
    eye.use_nodes = True
    b = eye.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (0.9, 0.12, 0.03, 1)
    b.inputs["Emission Color"].default_value = (1.0, 0.18, 0.04, 1)
    b.inputs["Emission Strength"].default_value = 6.0
    mats["eyewolf"] = eye
    mats.setdefault("slime", G.mat_plain("Slime", "#3a1410", 0.2, 0.6))
    smoke = bpy.data.materials.new("Smoke")
    smoke.use_nodes = True
    nt = smoke.node_tree
    for nd in list(nt.nodes):
        if nd.type == "BSDF_PRINCIPLED":
            nt.nodes.remove(nd)
    vol = nt.nodes.new("ShaderNodeVolumePrincipled")
    vol.inputs["Color"].default_value = (0.55, 0.53, 0.5, 1)
    vol.inputs["Density"].default_value = 1.6
    nt.links.new(vol.outputs["Volume"], nt.nodes["Material Output"].inputs["Volume"])
    SPOT = [(V(0.3, 0.4, 0.0), 0.0), (V(0.16, 0.64, 0.0), 0.12)][:n]
    collars = []
    for q, (pos, yaw) in enumerate(SPOT):
        before = {o.name for o in bpy.context.scene.objects}
        G.build_mount_wolf(mats)
        objs = [o for o in bpy.context.scene.objects if o.name not in before]
        frng = random.Random(40 + q)                       # мех реже: сцена с обводкой иначе не влезает в память
        keep = []
        for o in objs:
            if o.name.startswith(("WolfFur", "WolfTailFur")) and frng.random() > 0.4:
                bpy.data.objects.remove(o, do_unlink=True)
            else:
                keep.append(o)
        objs = keep
        for o in objs:                                     # нос тёмный, светятся только глаза
            if "Nose" in o.name and o.type == "MESH":
                o.data.materials.clear()
                o.data.materials.append(mats["claw"])
        for o in objs:                                     # тело зверя проще — без потери формы на витрине
            if o.name.startswith(("WolfBody", "WolfHead")) and o.type == "MESH":
                dm = o.modifiers.new("Dec", "DECIMATE")
                dm.ratio = 0.25 if o.name.startswith("WolfBody") else 0.5
                bpy.context.view_layer.objects.active = o
                bpy.ops.object.modifier_apply(modifier=dm.name)
        S_ = 0.76
        R = Matrix.Rotation(yaw, 3, "Z")
        for o in objs:
            G.deform(o, lambda p, pos=pos, R=R: pos + (R @ (p * S_)))
            o.name = f"Hound{q}_{o.name}"
            ca = o.data.color_attributes.get("Col") if o.type == "MESH" else None
            if ca:
                cols = np.empty(len(ca.data) * 4)
                ca.data.foreach_get("color", cols)
                cols = cols.reshape(-1, 4)
                lum = cols[:, :3].mean(1, keepdims=True)
                cols[:, :3] = (lum * 0.32 + cols[:, :3] * 0.08) * np.array([1.0, 0.92, 0.88])
                ca.data.foreach_set("color", cols.ravel())
        out += objs
        # ошейник с шипами
        nc = pos + R @ (V(0.36, 0, 0.635) * S_)
        nd = (R @ V(0.6, 0, 0.6)).normalized()
        u_ = nd.cross(V(0, 0, 1)).normalized()
        w_ = nd.cross(u_).normalized()
        ring = [nc + (u_ * math.cos(t) + w_ * math.sin(t)) * 0.07 for t in [2 * math.pi * j / 40 for j in range(41)]]
        col_ = tube(f"Hound{q}_Collar", ring, [0.012] * 3, mats["leather"], n=80, NA=8, cap0=False, cap1=False,
                    bulge=lambda t, th: 0.6 * abs(math.cos(th)) - 0.3)
        set_col(col_, lambda co: lin("#3a2a20"))
        out.append(col_)
        for j in range(0, 40, 4):
            p_ = ring[j]
            dn = (p_ - nc).normalized()
            out.append(cone(f"Hound{q}_Spike{j}", p_ + dn * 0.008, p_ + dn * 0.034, 0.006, mats["pot"], NA=8, n=4))
            set_col(out[-1], iron_col(V(q, j, 1), 0.4))
        collars.append(ring[30])
        # дым из пасти
        mouth = pos + R @ (V(0.6, 0, 0.6) * S_)
        rng = random.Random(q + 3)
        for k in range(6):
            p_ = mouth + R @ V(0.015 + 0.022 * k, rng.uniform(-0.012, 0.012), 0.014 * k + rng.uniform(-0.006, 0.006))
            sm = ball(f"Hound{q}_Smoke{k}", p_, 0.01 + 0.005 * k, smoke)
            out.append(sm)
    G.build_wolf_harness = harness0
    nl = bpy.data.collections.get("NoLine") or bpy.data.collections.new("NoLine")
    if nl.name not in bpy.context.scene.collection.children:
        bpy.context.scene.collection.children.link(nl)
    for o in out:
        if "Smoke" in o.name or "Fur" in o.name:
            if o.name not in nl.objects:
                nl.objects.link(o)
    # цепи от левой руки к ошейникам
    F = G.GRIP_F[1][0]
    for q, cpt in enumerate(collars):
        mid = (F + cpt) / 2 + V(0, 0, -0.08)
        out += chain_links(f"Leash{q}", [F + V(0, 0, -0.02), mid, cpt], mats, link=0.017, rad=0.0032)
    return out


def berserk_paint(body):
    """Боевая раскраска: широкие красные полосы-когти — три наискось через грудь, две на левой груди, кольца на руках."""
    ca = body.data.color_attributes["Col"]
    red = C("#8e2a1e")
    for v in body.data.vertices:
        p = v.co
        if p.z < 0.6 or p.z > 0.88:
            continue
        w = noise.noise(p * 14) * 0.006
        k = 0.0
        if abs(p.y) < 0.125 and p.x > -0.02:                 # грудь и живот спереди
            t = p.z + 0.75 * p.y + w
            for t0 in (0.79, 0.825, 0.86):
                k = max(k, smooth(0.011, 0.006, abs(t - t0)) * smooth(-0.11, -0.07, p.y) * smooth(0.11, 0.05, p.y + 0.05))
            if p.y > 0.0:
                t2 = p.z - 0.6 * p.y + w
                for t0 in (0.745, 0.775):
                    k = max(k, smooth(0.01, 0.005, abs(t2 - t0)) * smooth(0.02, 0.05, p.y))
        else:                                                # руки: кольца на плече и предплечье
            for z0 in (0.8, 0.775, 0.655, 0.632):
                k = max(k, smooth(0.009, 0.005, abs(p.z + 0.25 * p.x - z0 + w)))
            if p.y < 0 and p.x > 0.0:
                t3 = p.z + 0.5 * p.x + w
                k = max(k, smooth(0.01, 0.005, abs(t3 - 0.72)))
        if k > 0.01:
            c = np.array(ca.data[v.index].color[:3])
            c = c * (1 - 0.85 * k) + red * 0.85 * k
            ca.data[v.index].color = (*c, 1)



# ================================================================ партия 2: надсмотрщик, барабанщик, шаман, вождь
def head_frame():
    """Габарит головы после переноса: центр, полуоси, верх, подбородок."""
    sk = bpy.data.objects.get("Skull")
    P = [sk.matrix_world @ v.co for v in sk.data.vertices]
    xs, ys, zs = [p.x for p in P], [p.y for p in P], [p.z for p in P]
    return V((min(xs) + max(xs)) / 2, 0, (min(zs) + max(zs)) / 2), (max(xs) - min(xs)) / 2, (max(ys) - min(ys)) / 2, max(zs), min(zs)


def skull_prop(name, c, r, fwd, mats, horns=0.0, jaw=True, col="#bfae8c", horn_style="ram"):
    """Череп: свод, лицо с глазницами и носовой ямой, челюсть с зубами; horns > 0 — рога звериного черепа."""
    out = []
    fwd = fwd.normalized()
    side = fwd.cross(V(0, 0, 1))
    side = (side if side.length > 1e-4 else V(0, 1, 0)).normalized()
    up = side.cross(fwd).normalized()
    bm = mats["bone"]
    bc = C(col)

    def P(f, s_, u):
        return c + fwd * (f * r) + side * (s_ * r) + up * (u * r)
    cr = ball(f"{name}Cran", P(-0.1, 0, 0.15), r, bm, (1.0, 0.92, 0.9))
    out.append(cr)
    face = ball(f"{name}Face", P(0.45, 0, -0.25), r * 0.68, bm, (1.0, 0.95, 0.85))
    out.append(face)
    for q in (1, -1):
        out.append(ball(f"{name}Socket{q}", P(0.74, q * 0.34, 0.02), r * 0.2, mats["mouth"], (0.6, 1.0, 0.85)))
    out.append(ball(f"{name}NoseHole", P(1.0, 0, -0.32), r * 0.12, mats["mouth"]))
    if jaw:
        out.append(ball(f"{name}Jaw", P(0.5, 0, -0.72), r * 0.5, bm, (1.0, 0.9, 0.45)))
        for t in range(6):
            yy = (t - 2.5) * 0.12
            out.append(cone(f"{name}Tooth{t}", P(0.82, yy, -0.48), P(0.86, yy, -0.62), r * 0.06, mats["tooth"], NA=6, n=4))
    for o in out:
        if o.data.materials and o.data.materials[0] == bm:
            set_col(o, lambda co: tuple(bc * (0.62 + 0.3 * noise.noise(co * 120)) * (1 - 0.3 * smooth(0.1, 0.5, noise.noise(co * 45)))))
    if horns:
        for q in (1, -1):
            pts = [P(-0.05, q * 0.6, 0.55)]
            for i in range(1, 9):
                t = i / 8
                if horn_style == "bull":                      # в стороны, потом вверх и чуть вперёд, кончики внутрь
                    pts.append(P(-0.1 - 0.3 * t * horns + 0.75 * t ** 3 * horns, q * (0.6 + 1.7 * t * horns - 0.55 * t ** 3 * horns),
                                 0.4 + 0.05 * t * horns + 1.25 * t * t * horns))
                else:
                    pts.append(P(-0.05 - 0.6 * t * horns + 0.9 * t * t * horns, q * (0.6 + 1.4 * t * horns), 0.55 + 0.4 * t * horns + 1.2 * t * t * horns))
            o = tube(f"{name}Horn{q}", pts, [r * 0.32 * (1 - 0.9 * i / 8) + r * 0.02 for i in range(9)], bm, n=40, NA=12)
            set_col(o, lambda co: tuple(C("#b8a888") * (0.7 + 0.35 * noise.noise(co * 80))))
            out.append(o)
    return out


def fur_cloak(mats, btree, z_top=0.885, hem=0.42, arc=(0.55, 1.9), wide=1.0, col=("#5e4c3c", "#3c3027"), name="Cloak", strands=700):
    """Меховой плащ-мантия: на плечах и спине, спереди открыт, края за руками; космы по низу и воротник."""
    fA, fB = C(col[0]), C(col[1])

    def fcol(th, z, t, h_):
        m = smooth(-0.3, 0.4, noise.noise(V(math.cos(th) * 4, math.sin(th) * 4, z * 14)))
        return tuple((fA * (1 - m) + fB * m) * (0.7 + 0.35 * noise.noise(V(th * 11, z * 70, 3))))
    tab = [(z_top, 0.1 * wide, 0.08, -0.01), (0.86, 0.2 * wide, 0.1, -0.012), (0.8, 0.215 * wide, 0.115, -0.012),
           (0.7, 0.2 * wide, 0.12, -0.008), (hem, 0.2 * wide + (0.6 - hem) * 0.08, 0.125 + (0.6 - hem) * 0.05, -0.006)]
    g = G.garment(name, z_top, hem, tab, mats["fur"], fcol, 7.7, NA=150, NZ=48, amp=0.04, jn=30, fold_a=0.02, arc=arc)
    o = g[0]
    push_out(o, btree, 0.016)
    o.modifiers["Thick"].thickness = 0.008
    out = [o]
    rng = random.Random(77)
    me = o.data
    mw = o.matrix_world
    tree = tree_of([o])
    for k in range(strands):                                 # космы: на воротнике и по всему низу
        zr = rng.random()
        z = z_top - 0.02 - rng.uniform(0, 0.05) if zr < 0.35 else rng.uniform(hem, z_top - 0.05)
        th = rng.uniform(arc[0], 2 * math.pi - arc[0])
        dv = V(math.cos(th), math.sin(th), 0)
        q0 = V(AX(z), 0, z)
        loc, nrm, idx, d = tree.ray_cast(q0 + dv * 0.5, -dv, 0.6)
        if loc is None:
            continue
        ln = rng.uniform(0.025, 0.05) * (1.6 if zr < 0.35 else 1.0)
        dr = (nrm * 0.45 + V(0, 0, -1) * 0.75).normalized()
        pts = [loc - nrm * 0.002, loc + dr * ln * 0.4 + nrm * 0.004, loc + dr * ln]
        fo = tube(f"CloakFur{name}{k}", pts, [0.007, 0.005, 0.0008], mats["fur"], n=6, NA=5)
        set_col(fo, lambda co, c_=(fA if rng.random() < 0.6 else fB) * rng.uniform(0.7, 1.3): tuple(c_))
        out.append(fo)
    for j in range(60):                                      # бахрома по низу
        th = arc[1] + (2 * math.pi - 2 * arc[1]) * j / 59
        dv = V(math.cos(th), math.sin(th), 0)
        q0 = V(AX(hem + 0.02), 0, hem + 0.02)
        loc, nrm, idx, d = tree.ray_cast(q0 + dv * 0.5, -dv, 0.6)
        if loc is None:
            continue
        for q in range(2):
            ln = rng.uniform(0.03, 0.06)
            p0 = loc + V(0, 0, -0.01)
            pts = [p0 + V(0, 0, 0.012), p0, p0 + V(rng.uniform(-0.01, 0.01), rng.uniform(-0.01, 0.01), -ln)]
            fo = tube(f"CloakFur{name}H{j}_{q}", pts, [0.008, 0.006, 0.0008], mats["fur"], n=6, NA=5)
            set_col(fo, lambda co, c_=fB * rng.uniform(0.7, 1.3): tuple(c_))
            out.append(fo)
    return out


def spiked_collar(mats, ptree):
    """Железный ошейник надсмотрщика с шипами."""
    out = []
    pc = caster_tree(ptree)
    z = 0.882
    ring = []
    for j in range(49):
        th = 2 * math.pi * j / 48
        dv = V(math.cos(th), math.sin(th), 0)
        ring.append(V(AX(z), 0, z) + dv * (pc(V(AX(z), 0, z), dv) + 0.012))
    out.append(tube("SpikeCollar", ring, [0.014] * 3, mats["pot"], n=96, NA=12, cap0=False, cap1=False,
                    bulge=lambda t, th: 0.7 * abs(math.cos(th)) - 0.35))
    set_col(out[-1], iron_col(V(3, 1, 4), 0.45))
    for j in range(0, 48, 4):
        p_ = ring[j]
        dn = V(p_.x - AX(z), p_.y, 0).normalized()
        out.append(cone(f"CollarSpike{j}", p_ + dn * 0.008, p_ + dn * 0.045 + V(0, 0, 0.004), 0.008, mats["pot"], NA=8, n=4))
        set_col(out[-1], iron_col(V(j, 3, 1), 0.4))
    return out


def shackles(mats):
    """Кандалы и кольца на поясе спереди."""
    out = []
    for q, (y, sag) in enumerate(((0.06, 0.05), (0.095, 0.07))):
        c = V(0.112, y, 0.69)
        ring = [c + V(0.004, 0.022 * math.sin(t), -0.022 - 0.022 * math.cos(t)) for t in [2 * math.pi * j / 24 for j in range(25)]]
        out.append(tube(f"Shackle{q}", ring, [0.0045] * 3, mats["pot"], n=48, NA=8, cap0=False, cap1=False))
        set_col(out[-1], iron_col(V(q, 5, 5), 0.5))
        out += chain_links(f"ShackleChain{q}", [c + V(0.006, 0, -0.044), c + V(0.02, 0.01, -0.044 - sag), c + V(0.012, 0.03, -0.05)],
                           mats, link=0.014, rad=0.0028)
    return out


def goblins_on_chain(mats, n=2):
    """Гоблины на цепи у надсмотрщика: обдолбанные (каста doped) из своей модели, в железных ошейниках."""
    out = []
    src = os.path.join(HERE, "..", "gob", "gob_doped_geo.blend")
    SPOT = [(V(0.34, 0.36, 0.0), 0.15), (V(0.2, 0.66, 0.0), -0.1)][:n]
    collars = []
    for q, (pos, yaw) in enumerate(SPOT):
        with bpy.data.libraries.load(src, link=False) as (df, dt):
            dt.objects = list(df.objects)
        objs = [o for o in dt.objects if o is not None and o.type == "MESH" and not o.name.startswith(("Hair", "Wart", "DroolDrop"))]
        R = Matrix.Rotation(yaw, 3, "Z")
        S_ = 0.53
        for o in objs:
            bpy.context.scene.collection.objects.link(o)
        bpy.context.view_layer.update()                       # матрицы глаз и пр. — актуальные до переноса
        for o in objs:
            o.name = f"Gob{q}_{o.name}"
            if len(o.data.polygons) > 3000:                  # проще: запекаем модификаторы вместе с прореживанием
                dm = o.modifiers.new("Dec", "DECIMATE")
                dm.ratio = 0.2
                bpy.context.view_layer.update()
                eo = o.evaluated_get(bpy.context.evaluated_depsgraph_get())
                me = bpy.data.meshes.new_from_object(eo)
                o.modifiers.clear()
                o.data = me
            G.deform(o, lambda p, pos=pos, R=R: pos + (R @ (p * S_)))
            for m_ in o.modifiers:
                if m_.type == "SOLIDIFY":
                    m_.thickness *= S_
            out.append(o)
        sk = next(o for o in objs if o.name.startswith(f"Gob{q}_Skull"))
        P = [sk.matrix_world @ v.co for v in sk.data.vertices]
        nc = V(sum(p.x for p in P) / len(P) - 0.02, sum(p.y for p in P) / len(P), min(p.z for p in P) - 0.012)
        ring = [nc + V(0.024 * math.cos(t), 0.024 * math.sin(t), 0.004 * math.sin(t)) for t in [2 * math.pi * j / 24 for j in range(25)]]
        o = tube(f"Gob{q}_IronCollar", ring, [0.006] * 3, mats["pot"], n=48, NA=8, cap0=False, cap1=False)
        set_col(o, iron_col(V(q, 2, 2), 0.5))
        out.append(o)
        collars.append(ring[0])
    F = G.GRIP_F[1][0]
    for q, cpt in enumerate(collars):
        mid = (F + cpt) / 2 + V(0, 0, -0.1)
        out += chain_links(f"GobLeash{q}", [F + V(0, 0, -0.02), mid, cpt], mats, link=0.017, rad=0.0032)
    return out


def bone_headdress(mats):
    """Убор барабанщика: кожаный обруч, кости веером назад-вверх, клыки, череп спереди, несколько вороньих перьев."""
    out = []
    hc_, a, b, top, chin = head_frame()
    zb = top - 0.03
    ring = []
    for j in range(49):
        th = 2 * math.pi * j / 48
        ring.append(V(hc_.x + (a + 0.004) * math.cos(th), (b + 0.004) * math.sin(th), zb + 0.006 * math.cos(th)))
    out.append(tube("HeadBand", ring, [0.007] * 3, mats["leather"], n=96, NA=8, cap0=False, cap1=False))
    set_col(out[-1], lambda co: lin("#4a3426"))
    rng = random.Random(21)
    for k in range(13):                                       # кости веером
        th = math.radians(-120 + 240 * k / 12)
        p0 = V(hc_.x + (a + 0.006) * math.cos(th), (b + 0.006) * math.sin(th), zb + 0.004)
        outw = V(math.cos(th), math.sin(th), 0)
        dr = (outw * 0.45 + V(-1.0, 0, 0.75)).normalized()
        ln = (0.05 + 0.04 * (1 - abs(math.cos(th))) + rng.uniform(0, 0.02)) * (0.7 if abs(th) < 0.7 else 1.0)
        e = p0 + dr * ln
        o = tube(f"HeadBone{k}", [p0, p0 + dr * ln * 0.5, e], [0.0042, 0.003, 0.0036], mats["bone"], n=10, NA=8)
        set_col(o, lambda co: tuple(C("#a8997a") * (0.7 + 0.3 * noise.noise(co * 150)) * (1 - 0.25 * smooth(0.1, 0.5, noise.noise(co * 60)))))
        out.append(o)
        for q in (1, -1):                                     # суставные головки кости, а не шарик на палке
            sd_ = dr.cross(V(0, 0, 1))
            sd_ = sd_.normalized() if sd_.length > 1e-4 else V(0, 1, 0)
            out.append(ball(f"HeadBoneKnob{k}{q}", e + sd_ * q * 0.0028, 0.0034, mats["bone"]))
            set_col(out[-1], lambda co: lin("#a8997a"))
    for k, th in enumerate((-0.5, 0.5, -0.9, 0.9)):         # клыки на обруче
        th = th
        p0 = V(hc_.x + (a + 0.008) * math.cos(th), (b + 0.008) * math.sin(th), zb - 0.004)
        out.append(cone(f"HeadFang{k}", p0, p0 + V(0.004, 0, -0.03), 0.006, mats["tooth"], NA=8, n=6, bend=V(0.004, 0, 0)))
        set_col(out[-1], lambda co: lin(COL["tooth"]))
    out += skull_prop("HeadSkull", V(hc_.x + a + 0.01, 0, zb + 0.01), 0.022, V(1, 0, 0.15), mats, jaw=False, col="#a8997a")
    for k in range(9):                                        # вороньи перья
        th = math.radians(180 + 17 * (k - 4))
        p0 = V(hc_.x + (a + 0.006) * math.cos(th), (b + 0.006) * math.sin(th), zb + 0.008)
        dr = (V(math.cos(th), math.sin(th), 0) * 0.3 + V(-0.4, 0, 1.0)).normalized()
        ln = rng.uniform(0.1, 0.14)
        L_ = [p0 + dr * ln * t + V(-0.02 * t * t, 0, 0) for t in (0, 0.3, 0.6, 0.85, 1.0)]
        o = tube(f"Feather{k}", L_, [0.003, 0.012, 0.012, 0.008, 0.001], mats["hair_c"], n=20, NA=6,
                 bulge=lambda t, th_: -0.8 * abs(math.sin(th_)))
        red = k in (1, 4, 7)
        set_col(o, lambda co, red=red: tuple(C("#151417") * (0.8 + 0.4 * noise.noise(co * 200)) if not red or co.z < max(L_[3].z, 0) else C("#6a1c16")))
        out.append(o)
    return out


def drum(mats, ptree):
    """Барабан на ремне через правое плечо: обечайка из досок, обручи, шнуровка зигзагом, кожа мембран."""
    out = []
    c = V(0.165, 0.11, 0.565)
    ax_ = V(0.35, 0.9, -0.22).normalized()
    R, L = 0.105, 0.17
    u_ = ax_.cross(V(0, 0, 1)).normalized()
    w_ = ax_.cross(u_).normalized()
    a_, b_ = c - ax_ * L / 2, c + ax_ * L / 2
    sh = tube("DrumShell", [a_, c, b_], [R, R * 1.06, R], mats["wood"], n=24, NA=48, cap0=False, cap1=False)
    w1, w2 = C("#6a4a32"), C("#523826")

    def dcol(co):
        d = co - c
        ang = math.atan2(d.dot(w_), d.dot(u_))
        k = int((ang + math.pi) / (2 * math.pi) * 16)
        return tuple((w1 if k % 2 else w2) * (0.75 + 0.3 * noise.noise(co * 60)))
    set_col(sh, dcol)
    out.append(sh)
    for q, e in enumerate((a_, b_)):
        rim = [e + (u_ * math.cos(t) + w_ * math.sin(t)) * (R + 0.004) for t in [2 * math.pi * j / 48 for j in range(49)]]
        out.append(tube(f"DrumHoop{q}", rim, [0.008] * 3, mats["wood"], n=96, NA=8, cap0=False, cap1=False))
        set_col(out[-1], lambda co: lin("#3e2a1e"))
        hv, hf = [], []
        for i in range(9):
            r_ = R * i / 8
            for j in range(32):
                t = 2 * math.pi * j / 32
                dz = 0.006 * (1 - (i / 8) ** 2) * (1 if q else -1)
                hv.append(e + (u_ * math.cos(t) + w_ * math.sin(t)) * r_ + ax_ * dz)
        for i in range(8):
            for j in range(32):
                a0 = i * 32 + j
                hf.append((a0, i * 32 + (j + 1) % 32, (i + 1) * 32 + (j + 1) % 32, (i + 1) * 32 + j))
        hd = mesh_obj(f"DrumHead{q}", hv, hf, mats["leather"])
        set_col(hd, lambda co: tuple(C("#c9b48e") * (0.8 + 0.25 * noise.noise(co * 40))))
        out.append(hd)
    lace = []
    for j in range(25):                                       # шнуровка зигзагом
        t = 2 * math.pi * j / 24
        e = a_ if j % 2 == 0 else b_
        lace.append(e + (u_ * math.cos(t) + w_ * math.sin(t)) * (R + 0.008) + (ax_ * (0.01 if j % 2 == 0 else -0.01)))
    out.append(tube("DrumLace", lace, [0.0035] * 3, mats["rope"], n=200, NA=6))
    set_col(out[-1], lambda co: lin("#b89c70"))
    nf = tree_normal(ptree)
    st = surf_path(ptree, [c + V(-0.06, -0.02, 0.06), V(0.07, -0.04, 0.8), V(0.02, -0.095, 0.872), V(-0.06, -0.06, 0.82),
                           V(-0.08, 0.06, 0.66)], 0.02, 70)
    out.append(flat_band("DrumStrap", st, 0.026, nf, mats["leather"], "#3e2e22"))
    return out


def drum_sticks(mats):
    """Колотушки: бедренные кости, на конце — маленький череп."""
    out = []
    for s in (1, -1):
        F, ax = G.GRIP_F[s]
        top = F - ax * 0.18
        bot = F + ax * 0.05
        o = tube(f"Stick{s}", [bot, F, top], [0.009, 0.0095, 0.008], mats["bone"], n=20, NA=10)
        set_col(o, lambda co: tuple(C("#ad9e7e") * (0.8 + 0.25 * noise.noise(co * 120))))
        out.append(o)
        out.append(ball(f"StickKnob{s}", bot, 0.013, mats["bone"]))
        set_col(out[-1], lambda co: lin("#ad9e7e"))
        out += skull_prop(f"StickSkull{s}", top - ax * 0.02, 0.022, V(1, 0, 0.2), mats)
    return out


def staff(mats, F):
    """Посох шамана: кривая жердь до земли, на верху звериный рогатый череп, свисают кости и перья на шнурках."""
    out = []
    pts = [V(F.x + 0.01, F.y + 0.005, 0.0), V(F.x - 0.004, F.y, 0.3), V(F.x + 0.006, F.y - 0.004, 0.6), F + V(0, 0, 0.0),
           F + V(-0.006, 0.004, 0.25), F + V(0.004, 0.0, 0.44)]
    o = tube("Staff", pts, [0.011, 0.012, 0.012, 0.013, 0.012, 0.014], mats["wood"], n=80, NA=12,
             bulge=lambda t, th: 0.18 * noise.noise(V(t * 40, th, 2)) + 0.12 * abs(math.sin(t * 60)))
    set_col(o, lambda co: tuple(C("#6a5238") * (0.65 + 0.4 * noise.noise(V(co.x * 60, co.y * 60, co.z * 15)))))
    out.append(o)
    topc = pts[-1] + V(0.01, 0, 0.04)
    out += skull_prop("StaffSkull", topc, 0.04, V(1, 0.15, -0.35), mats, horns=0.9, jaw=False)
    rng = random.Random(9)
    for k in range(6):                                        # подвески
        a0 = topc + V(rng.uniform(-0.03, 0.03), rng.uniform(-0.03, 0.03), -0.03)
        ln = rng.uniform(0.06, 0.12)
        o = tube(f"StaffCord{k}", [a0, a0 + V(0.004, 0, -ln)], [0.0018, 0.0018], mats["rope"], n=6, NA=5)
        set_col(o, lambda co: lin("#5a4632"))
        out.append(o)
        e = a0 + V(0.004, 0, -ln)
        if k % 2:
            b_ = tube(f"StaffBone{k}", [e, e + V(0, 0, -0.035)], [0.004, 0.004], mats["bone"], n=6, NA=8)
            set_col(b_, lambda co: lin("#ad9e7e"))
        else:
            b_ = cone(f"Feather{k}", e, e + V(0.006, 0, -0.06), 0.008, mats["hair_c"], NA=6, n=6)
            set_col(b_, lambda co: lin("#18171a"))
        out.append(b_)
    return out


def belt_trophies(mats):
    """Трофеи вождя на поясе: черепа и гоблинские шлемы, клыки."""
    out = []
    zb = 0.70
    for k, (th, kind) in enumerate(((0.45, "skull"), (0.85, "helm"), (-0.55, "helm"), (-0.95, "skull"), (1.2, "fang"), (-1.25, "fang"))):
        dv = V(math.cos(th), math.sin(th), 0)
        c = V(AX(zb), 0, zb) + dv * 0.142 + V(0, 0, -0.05)
        if kind == "skull":
            out += skull_prop(f"Troph{k}", c, 0.026, dv + V(0, 0, -0.1), mats)
        elif kind == "helm":
            h = ball(f"TrophHelm{k}", c, 0.035, mats["pot"], (1.0, 1.0, 0.85))
            set_col(h, iron_col(V(k, 1, 1), 0.5, base="#7a7876"))
            out.append(h)
            out.append(tube(f"TrophHelmRim{k}", [c + dv * 0.0 + V(0, 0, -0.01) + (V(-dv.y, dv.x, 0) * math.cos(t) + dv * math.sin(t)) * 0.036
                                                 for t in [2 * math.pi * j / 24 for j in range(25)]], [0.004] * 3, mats["pot"], n=48, NA=6,
                            cap0=False, cap1=False))
            out.append(tube(f"TrophHelmNasal{k}", [c + dv * 0.036 + V(0, 0, 0.01), c + dv * 0.036 + V(0, 0, -0.04)], [0.004, 0.003],
                            mats["pot"], n=4, NA=6))
        else:
            out.append(cone(f"TrophFang{k}", c + V(0, 0, 0.03), c + V(0.01, 0, -0.06), 0.012, mats["tooth"], NA=10, n=8, bend=dv * 0.01))
            set_col(out[-1], lambda co: lin(COL["tooth"]))
        out.append(tube(f"TrophCord{k}", [V(AX(zb), 0, zb) + dv * 0.13, c + V(0, 0, 0.03)], [0.002, 0.002], mats["rope"], n=4, NA=5))
    return out


def hunch(objs, ang=0.26, z0=0.62, z1=0.95, piv=V(0.0, 0, 0.62)):
    """Сутулость: всё выше пояса наклоняется вперёд, сильнее к голове."""
    neck = V(0.025, 0, 0.885)

    def f(p):
        if p.z <= z0:
            return p
        if p.z > 0.86:                                        # голова поднята обратно: лицо смотрит вперёд, а не в землю
            an = -0.7 * ang * smooth(0.86, 0.92, p.z)
            p = neck + Matrix.Rotation(an, 3, "Y") @ (p - neck)
        a = ang * smooth(z0, z1, p.z)
        R = Matrix.Rotation(a, 3, "Y")
        return piv + R @ (p - piv)
    for o in objs:
        if o.type == "MESH":
            G.deform(o, f)
    return f


def great_cleaver(mats):
    """Огромный тесак вождя: широкое прямоугольное лезвие с зубцами по обуху, висит вниз от правой руки."""
    F, ax = G.GRIP_F[-1]
    out = []
    side = V(0.3, 1, 0)
    side = (side - ax * side.dot(ax)).normalized()
    nrm = ax.cross(side).normalized()
    out.append(tube("BigGrip", [F - ax * 0.06, F, F + ax * 0.06], [0.013, 0.014, 0.014], mats["leather"], n=12, NA=14))
    set_col(out[-1], lambda co: lin("#3a2a20"))
    top = F + ax * 0.06
    L, W = 0.36, 0.15
    NU, NV = 48, 10
    vs = []
    rng = random.Random(3)
    for i in range(NU + 1):
        u = i / NU
        for j in range(NV + 1):
            v = j / NV
            off = side * (-0.015 + W * v) + ax * (u * L - 0.04 * v * smooth(0.88, 1.0, u))
            th = 0.014 * (1 - v) ** 1.3 + 0.002
            if j == NV and 0.05 < u < 0.97 and rng.random() < 0.2:
                off -= side * rng.uniform(0.003, 0.01)
            if j == 0 and i % 6 == 3:
                off -= side * 0.012                                   # зубцы по обуху
            vs.append((top + off, th))
    verts = [p + nrm * (t / 2) for p, t in vs] + [p - nrm * (t / 2) for p, t in vs]
    N = len(vs)
    fs = []
    for i in range(NU):
        for j in range(NV):
            a_ = i * (NV + 1) + j
            q = (a_, a_ + 1, a_ + NV + 2, a_ + NV + 1)
            fs.append(q)
            fs.append(tuple(N + x for x in reversed(q)))
    for i in range(NU):
        for j in (0, NV):
            a_, b_ = i * (NV + 1) + j, (i + 1) * (NV + 1) + j
            fs.append((a_, b_, N + b_, N + a_) if j == 0 else (b_, a_, N + a_, N + b_))
    bl = mesh_obj("BigBlade", verts, fs, mats["pot"])
    set_col(bl, iron_col(V(9, 9, 9), 0.4, base="#8a8a8c"))
    out.append(bl)
    for k in range(4):
        out.append(ball(f"BigRivet{k}", top + ax * (0.015 + 0.025 * k) + side * 0.006 + nrm * 0.009, 0.004, mats["pot_plain"]))
    return out


def bull_skull(name, c, r, fwd, mats, horns=1.6, col="#b3a283"):
    """Бычий череп для шлема: плоский широкий свод, длинная морда с носовым гребнем, глазницы с ободом по бокам,
    ноздри, валик затылка и ребристые рога — в стороны, вверх и кончиками внутрь."""
    out = []
    fwd = fwd.normalized()
    side = fwd.cross(V(0, 0, 1)).normalized()
    up = side.cross(fwd).normalized()
    bm, dk = mats["bone"], mats["mouth"]
    bc = C(col)

    def P(f, s_, u):
        return c + fwd * (f * r) + side * (s_ * r) + up * (u * r)

    def flat(o, org, k):
        for v in o.data.vertices:
            d = v.co - org
            v.co = v.co - up * (d.dot(up) * (1 - k))
    out.append(ball(f"{name}Cran", P(-0.12, 0, 0.12), r * 0.95, bm))
    flat(out[-1], P(-0.12, 0, 0.12), 0.7)
    for v in out[-1].data.vertices:
        d = v.co - P(-0.12, 0, 0.12)
        v.co = v.co + side * (d.dot(side) * 0.18)
    out.append(tube(f"{name}Poll", [P(-0.42, -0.85, 0.32), P(-0.5, 0, 0.42), P(-0.42, 0.85, 0.32)], [0.26 * r] * 3, bm, n=16, NA=12))
    sn = tube(f"{name}Snout", [P(0.15, 0, 0.1), P(0.6, 0, -0.02), P(1.05, 0, -0.14), P(1.42, 0, -0.22)],
              [0.62 * r, 0.52 * r, 0.4 * r, 0.32 * r], bm, n=24, NA=16)
    flat(sn, P(0.8, 0, -0.08), 0.62)
    out.append(sn)
    out.append(tube(f"{name}Ridge", [P(0.1, 0, 0.42), P(0.7, 0, 0.27), P(1.4, 0, 0.02)], [0.13 * r, 0.11 * r, 0.09 * r], bm, n=16, NA=8))
    for q in (1, -1):
        e = P(0.6, q * 0.66, 0.14)                            # глазницы на стыке свода и морды, тёмные, с ободом
        nrm = (side * q * 0.75 + fwd * 0.6 + up * 0.2).normalized()
        a1 = nrm.cross(up).normalized()
        a2 = nrm.cross(a1).normalized()
        out.append(ball(f"{name}Orbit{q}", e + nrm * 0.02 * r, r * 0.25, dk, (1.0, 1.0, 0.8)))
        ring = [e + (a1 * math.cos(2 * math.pi * j / 12) + a2 * math.sin(2 * math.pi * j / 12)) * r * 0.27 + nrm * 0.08 * r for j in range(13)]
        out.append(tube(f"{name}Rim{q}", ring, [0.075 * r] * 3, bm, n=26, NA=8, cap0=False, cap1=False))
        out.append(tube(f"{name}Cheek{q}", [P(0.7, q * 0.6, -0.12), P(1.05, q * 0.42, -0.28)], [0.12 * r, 0.08 * r], bm, n=8, NA=8))
        for k in range(4):                                    # зубы верхней челюсти
            b_ = P(0.72 + 0.2 * k, q * (0.34 - 0.03 * k), -0.3 - 0.02 * k)
            out.append(cone(f"{name}Tooth{q}{k}", b_, b_ - up * 0.16 * r + fwd * 0.02 * r, 0.075 * r, mats["tooth"], NA=8, n=5))
            set_col(out[-1], lambda co: tuple(C("#a39373") * (0.7 + 0.3 * noise.noise(co * 200))))
    out.append(ball(f"{name}Nasal", P(1.5, 0, -0.17), r * 0.2, dk, (1, 1, 1)))
    flat(out[-1], P(1.5, 0, -0.17), 0.6)
    for o in out:
        if o.data.materials and o.data.materials[0] == bm:
            set_col(o, lambda co: tuple(bc * (0.62 + 0.3 * noise.noise(co * 140)) * (1 - 0.45 * smooth(0.0, 0.45, noise.noise(co * 38)))
                                       * (1 - 0.5 * smooth(0.55, 0.7, abs(noise.noise(co * 260 + V(3, 1, 0)))))))
    for q in (1, -1):                                         # рога: кольцевые наросты у основания, к кончику темнеют
        pts = []
        NS = 16
        for i in range(NS + 1):
            t = i / NS
            pts.append(P(-0.22 - 0.3 * t * horns + 0.8 * t ** 3 * horns, q * (0.78 + 1.75 * t * horns - 0.6 * t ** 3 * horns),
                         0.28 + 0.05 * t * horns + 1.25 * t * t * horns))
        rad = [r * (0.36 * (1 - 0.9 * (i / NS)) + 0.015) * (1 + (0.07 * math.sin(i * 2.6) if i < NS * 0.55 else 0)) for i in range(NS + 1)]
        o = tube(f"{name}Horn{q}", pts, rad, bm, n=64, NA=14)
        b0, t0 = pts[0], pts[-1]
        L_ = (t0 - b0).length
        set_col(o, lambda co, b0=b0, L_=L_: tuple((C("#c2b08c") * (1 - smooth(0.35, 1.0, (co - b0).length / L_)) +
                                                   C("#3a3026") * smooth(0.35, 1.0, (co - b0).length / L_)) *
                                                  (0.72 + 0.3 * noise.noise(co * 90 + V(0, 0, (co - b0).length * 400)))))
        out.append(o)
    return out


def skull_helm(mats):
    """Шлем вождя — череп зверя с большими рогами поверх головы."""
    hc_, a, b, top, chin = head_frame()
    out = bull_skull("ChiefHelm", V(hc_.x - 0.006, 0, top + 0.004), 0.04, V(1, 0, -0.18), mats, horns=1.55)
    for o in list(bpy.context.scene.objects):                # уши и хвост под шлемом остаются, макушка — под черепом
        if o.name.startswith(("HairTop", "HairCap", "HairTie", "HairTail", "HairLoose")):
            bpy.data.objects.remove(o, do_unlink=True)
    return out


def skull_necklace(mats, ptree):
    out = []
    for k, a in enumerate((-0.45, 0.0, 0.45)):
        z = 0.84 - 0.02 * math.cos(a)
        q = V(0.12, 0.06 * math.sin(a), z)
        loc, n_, idx, d = ptree.find_nearest(q)
        out += skull_prop(f"NeckSkull{k}", loc + n_ * 0.03, 0.02, n_ + V(0, 0, -0.2), mats)
    return out


def face_paint(color="#8c2a1e"):
    """Красные полосы под глазами на лице шамана."""
    sk = bpy.data.objects["Skull"]
    ca = sk.data.color_attributes["Col"]
    red = C(color)
    hc_, a, b, top, chin = head_frame()
    for v in sk.data.vertices:
        p = sk.matrix_world @ v.co
        if p.x < hc_.x + a * 0.4:
            continue
        k = 0.0
        for yy in (0.016, 0.026):
            for sd in (1, -1):
                k = max(k, smooth(0.0035, 0.002, abs(p.y - sd * yy)) * smooth(0.958, 0.95, p.z) * smooth(0.925, 0.935, p.z))
        if k > 0:
            c = np.array(ca.data[v.index].color[:3])
            ca.data[v.index].color = (*(c * (1 - 0.85 * k) + red * 0.85 * k), 1)


# ---------------------------------------------------------------- потёртости: грязь во впадинах, затёртые края
WEAR = {"Skin": (0.32, 0.1, 0.0), "SkinHead": (0.3, 0.08, 0.0), "Ear": (0.3, 0.08, 0.0), "Leather": (0.45, 0.22, 0.3),
        "StrapF": (0.35, 0.2, 0.3), "Cloth": (0.35, 0.12, 0.2), "Pot": (0.5, 0.35, 0.45), "PotRim": (0.3, 0.3, 0.3),
        "Rope": (0.3, 0.1, 0.0), "Tooth": (0.35, 0.05, 0.0)}


def wear_pass(o):
    """Цвет по кривизне: впадины темнее (грязь, ржавчина), выпуклости и края светлее (затёрто)."""
    if o.type != "MESH" or not o.data.materials or "Col" not in o.data.color_attributes:
        return
    k = WEAR.get(o.data.materials[0].name.split(".")[0])
    if not k or len(o.data.vertices) < 8:
        return
    dark, light, edge = k
    me = o.data
    n = len(me.vertices)
    co = np.empty(n * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(n, 3)
    nr = np.empty(n * 3)
    me.vertices.foreach_get("normal", nr)
    nr = nr.reshape(n, 3)
    ed = np.empty(len(me.edges) * 2, dtype=np.int64)
    me.edges.foreach_get("vertices", ed)
    ed = ed.reshape(-1, 2)
    if not len(ed):
        return
    acc = np.zeros((n, 3))
    cnt = np.zeros(n)
    np.add.at(acc, ed[:, 0], co[ed[:, 1]])
    np.add.at(acc, ed[:, 1], co[ed[:, 0]])
    np.add.at(cnt, ed[:, 0], 1)
    np.add.at(cnt, ed[:, 1], 1)
    cnt = np.maximum(cnt, 1)
    el = np.linalg.norm(co[ed[:, 0]] - co[ed[:, 1]], axis=1).mean() + 1e-9
    L = acc / cnt[:, None] - co
    c = (L * nr).sum(1) / el
    for _ in range(2):
        a2 = np.zeros(n)
        np.add.at(a2, ed[:, 0], c[ed[:, 1]])
        np.add.at(a2, ed[:, 1], c[ed[:, 0]])
        c = 0.5 * c + 0.5 * a2 / cnt
    sd = c.std() + 1e-9
    c = np.clip(c / (2.2 * sd), -1, 1)
    bnd = np.zeros(n)
    if edge:
        fe = {}
        for p in me.polygons:
            vs = p.vertices
            for i in range(len(vs)):
                e = tuple(sorted((vs[i], vs[(i + 1) % len(vs)])))
                fe[e] = fe.get(e, 0) + 1
        for (a, b), m in fe.items():
            if m == 1:
                bnd[a] = bnd[b] = 1.0
    ca = me.color_attributes["Col"]
    cols = np.empty(n * 4)
    ca.data.foreach_get("color", cols)
    cols = cols.reshape(n, 4)
    f = 1 - dark * np.clip(c, 0, 1) + light * np.clip(-c, 0, 1) + edge * bnd
    cols[:, :3] = cols[:, :3] * f[:, None]
    ca.data.foreach_set("color", cols.ravel())


# ---------------------------------------------------------------- сборка
def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mats = make_mats()
    body, loose = orc_body(mats)
    if KC.get("paint"):
        berserk_paint(body)
    btree = tree_of([body])
    ptree = torso_proxy()
    orc_head(mats)
    if KC["vest"] == "vest":
        vest(mats, ptree, btree)
    if KC["straps"]:
        straps_and_plates(mats, ptree)
    if KC["bosses"]:
        chest_bosses(mats, ptree)
    belt_and_skirt(mats, btree, ptree)
    if KC["vest"] == "apron":
        apron(mats, ptree, btree)
    boots(mats)
    if KC["bracers"]:
        bracers(mats, btree)
    for s_, S_ in KC["paul"]:
        pauldron(mats, btree, s_, S_)
    if KC["necklace"]:
        necklace(mats, ptree)
    w = KC["weapon"]
    if w == "cleaver":
        cleaver(mats)
    elif w == "hammer":
        weapon_hammer(mats)
    elif w == "axes":
        axe(mats, -1, "AxeR")
        axe(mats, 1, "AxeL")
    elif w == "javelin":
        weapon_javelin(mats)
    elif w == "whip":
        whip_rope(mats)
    if KC.get("armor"):
        armor_latnik(mats, btree, ptree)
    if KC.get("helm"):
        great_helm(mats)
    if KC.get("shield"):
        shield(mats)
    if KC.get("quiver"):
        quiver(mats)
    if KC.get("belt_axes"):
        belt_axes(mats)
    if KC.get("chains"):
        belt_chains(mats)
    if KC.get("hounds"):
        hellhounds(mats, KC["hounds"])
    if w == "sticks":
        drum_sticks(mats)
    elif w == "greatcleaver":
        great_cleaver(mats)
    if KC.get("collar_spikes"):
        spiked_collar(mats, ptree)
    if KC.get("shackles"):
        shackles(mats)
    if KC.get("goblins"):
        goblins_on_chain(mats, KC["goblins"])
    if KC.get("drum"):
        drum(mats, ptree)
    if KC.get("headdress"):
        bone_headdress(mats)
    if KC.get("cloak"):
        fur_cloak(mats, btree, **KC["cloak"])
    if KC.get("skull_helm"):
        skull_helm(mats)
    if KC.get("belt_trophies"):
        belt_trophies(mats)
    if KC.get("skulls_neck"):
        skull_necklace(mats, ptree)
    if KC.get("face_paint"):
        face_paint()
    if KC.get("hunch"):
        f = hunch(list(bpy.context.scene.objects), KC["hunch"])
        if w == "staff":
            staff(mats, f(G.GRIP_F[1][0]))
    DEF = {"Tooth": COL["tooth"], "Skin": "#84816d", "SkinHead": "#84816d", "Ear": "#84816d", "Leather": COL["belt"],
           "StrapF": COL["strap"], "Cloth": COL["cloth"], "Pot": COL["iron"], "Rope": COL["cord"], "HairC": COL["hair"], "Bone": "#d8ccb0"}
    for o in bpy.context.scene.objects:                     # у кого нет цвета-атрибута — цвет материала по умолчанию
        if o.type == "MESH" and o.data.materials and "Col" not in o.data.color_attributes:
            nm = o.data.materials[0].name.split(".")[0]
            if nm in DEF:
                c = lin(DEF[nm])
                set_col(o, lambda co, c=c: c)
    for o in bpy.context.scene.objects:
        wear_pass(o)
    if SCALE != 1.0:
        for o in bpy.context.scene.objects:
            if o.type == "MESH":
                G.deform(o, lambda p: p * SCALE)
                for m in o.modifiers:
                    if m.type == "SOLIDIFY":
                        m.thickness *= SCALE
                    if m.type == "BEVEL":
                        m.width *= SCALE
    nl = bpy.data.collections.new("NoLine")                 # пряди без тушевой обводки
    bpy.context.scene.collection.children.link(nl)
    for o in bpy.context.scene.objects:
        if o.name.startswith(("HairTop", "HairTail", "HairLoose", "Vein", "FurFringe", "HairBraid", "HairLong", "CloakFur", "Feather")):
            nl.objects.link(o)
    polys = sum(len(o.data.polygons) for o in bpy.context.scene.objects if o.type == "MESH")
    bpy.ops.wm.save_as_mainfile(filepath=OUT)
    print(f"[orc] geometry saved, polys {polys} -> {OUT}")


def mat_pro(name, kind, rough=0.6):
    """Материалы витринного уровня: цвет из атрибута Col + процедурный рельеф и шероховатость по виду материала."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    N, L = nt.nodes, nt.links
    b = N["Principled BSDF"]
    at = N.new("ShaderNodeAttribute")
    at.attribute_name = "Col"
    L.new(at.outputs["Color"], b.inputs["Base Color"])
    tc = N.new("ShaderNodeTexCoord")

    def noise(scale, detail=6.0, rough_=0.55, vec=None):
        t = N.new("ShaderNodeTexNoise")
        t.inputs["Scale"].default_value = scale
        t.inputs["Detail"].default_value = detail
        t.inputs["Roughness"].default_value = rough_
        L.new(vec if vec is not None else tc.outputs["Object"], t.inputs["Vector"])
        return t.outputs["Fac"]

    def stretch(sx, sy, sz):
        mp = N.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (sx, sy, sz)
        L.new(tc.outputs["Object"], mp.inputs["Vector"])
        return mp.outputs["Vector"]

    def ramp(src, pts):
        r = N.new("ShaderNodeMapRange")
        r.inputs["From Min"].default_value, r.inputs["From Max"].default_value = pts[0], pts[1]
        r.inputs["To Min"].default_value, r.inputs["To Max"].default_value = pts[2], pts[3]
        L.new(src, r.inputs["Value"])
        return r.outputs["Result"]

    def bump(src, strength, dist, nrm=None):
        bp = N.new("ShaderNodeBump")
        bp.inputs["Strength"].default_value = strength
        bp.inputs["Distance"].default_value = dist
        L.new(src, bp.inputs["Height"])
        if nrm is not None:
            L.new(nrm, bp.inputs["Normal"])
        return bp.outputs["Normal"]

    def scratches(scale=60.0, k=0.03):
        w = N.new("ShaderNodeTexWave")
        w.inputs["Scale"].default_value = scale
        w.inputs["Distortion"].default_value = 14.0
        w.inputs["Detail"].default_value = 4.0
        L.new(stretch(1.0, 1.0, 0.25), w.inputs["Vector"])
        r = N.new("ShaderNodeMapRange")
        r.inputs["From Min"].default_value, r.inputs["From Max"].default_value = 0.5 - k, 0.5
        r.inputs["To Min"].default_value, r.inputs["To Max"].default_value = 1.0, 0.0
        r.clamp = True
        L.new(w.outputs["Fac"], r.inputs["Value"])
        return r.outputs["Result"]

    if kind == "skin":
        b.inputs["Subsurface Weight"].default_value = 0.14
        b.inputs["Subsurface Scale"].default_value = 0.012
        b.inputs["Subsurface Radius"].default_value = (1.0, 0.4, 0.25)
        b.inputs["Specular IOR Level"].default_value = 0.32
        L.new(ramp(noise(40), (0.3, 0.7, 0.5, 0.68)), b.inputs["Roughness"])
        n1 = bump(noise(650, 8, 0.7), 0.12, 0.0015)
        L.new(bump(noise(110, 5), 0.18, 0.004, n1), b.inputs["Normal"])
    elif kind == "leather":
        b.inputs["Specular IOR Level"].default_value = 0.35
        L.new(ramp(noise(25), (0.3, 0.7, 0.55, 0.85)), b.inputs["Roughness"])
        vor = N.new("ShaderNodeTexVoronoi")
        vor.inputs["Scale"].default_value = 260
        L.new(tc.outputs["Object"], vor.inputs["Vector"])
        sc = scratches(140, 0.015)
        n1 = bump(vor.outputs["Distance"], 0.14, 0.002)
        n2 = bump(noise(80, 4), 0.15, 0.004, n1)
        L.new(bump(sc, -0.12, 0.001, n2), b.inputs["Normal"])
    elif kind == "cloth":
        b.inputs["Roughness"].default_value = 0.92
        b.inputs["Sheen Weight"].default_value = 0.35
        b.inputs["Specular IOR Level"].default_value = 0.2
        w1 = N.new("ShaderNodeTexWave")
        w1.inputs["Scale"].default_value = 420
        w1.bands_direction = "X"
        L.new(tc.outputs["Object"], w1.inputs["Vector"])
        w2 = N.new("ShaderNodeTexWave")
        w2.inputs["Scale"].default_value = 420
        w2.bands_direction = "Z"
        L.new(tc.outputs["Object"], w2.inputs["Vector"])
        mx = N.new("ShaderNodeMath")
        mx.operation = "MULTIPLY"
        L.new(w1.outputs["Fac"], mx.inputs[0])
        L.new(w2.outputs["Fac"], mx.inputs[1])
        n1 = bump(mx.outputs["Value"], 0.12, 0.001)
        L.new(bump(noise(60, 3), 0.25, 0.006, n1), b.inputs["Normal"])
    elif kind == "metal":
        sp = N.new("ShaderNodeSeparateColor")
        L.new(at.outputs["Color"], sp.inputs["Color"])
        rs = N.new("ShaderNodeMath")
        rs.operation = "SUBTRACT"
        L.new(sp.outputs["Red"], rs.inputs[0])
        L.new(sp.outputs["Blue"], rs.inputs[1])
        rust = ramp(rs.outputs["Value"], (0.01, 0.05, 0.0, 1.0))
        met = N.new("ShaderNodeMath")
        met.operation = "MULTIPLY_ADD"
        met.inputs[1].default_value = -0.75
        met.inputs[2].default_value = 0.85
        L.new(rust, met.inputs[0])
        L.new(met.outputs["Value"], b.inputs["Metallic"])
        sc = scratches(240, 0.01)
        rg = N.new("ShaderNodeMix")
        rg.data_type = "FLOAT"
        L.new(rust, rg.inputs["Factor"])
        L.new(ramp(noise(30), (0.3, 0.7, 0.32, 0.55)), rg.inputs["A"])
        rg.inputs["B"].default_value = 0.85
        r2 = N.new("ShaderNodeMath")
        r2.operation = "MULTIPLY_ADD"
        r2.inputs[1].default_value = -0.12
        L.new(sc, r2.inputs[0])
        L.new(rg.outputs["Result"], r2.inputs[2])
        L.new(r2.outputs["Value"], b.inputs["Roughness"])
        n1 = bump(noise(220, 6), 0.12, 0.002)
        L.new(bump(sc, -0.05, 0.0006, n1), b.inputs["Normal"])
    elif kind == "hair":
        b.inputs["Roughness"].default_value = 0.38
        b.inputs["Specular IOR Level"].default_value = 0.55
        b.inputs["Anisotropic"].default_value = 0.6
        w = N.new("ShaderNodeTexWave")
        w.inputs["Scale"].default_value = 900
        w.inputs["Distortion"].default_value = 3.0
        L.new(tc.outputs["Object"], w.inputs["Vector"])
        L.new(bump(w.outputs["Fac"], 0.3, 0.001), b.inputs["Normal"])
    elif kind == "bone":
        b.inputs["Subsurface Weight"].default_value = 0.1
        b.inputs["Subsurface Scale"].default_value = 0.004
        b.inputs["Roughness"].default_value = 0.45
        L.new(bump(noise(300, 6), 0.1, 0.001), b.inputs["Normal"])
    else:
        b.inputs["Roughness"].default_value = rough
    return m


def make_mats():
    mp = G.mat_plain
    return dict(
        skin=mat_pro("Skin", "skin"),
        skin_head=mat_pro("SkinHead", "skin"),
        ear=mat_pro("Ear", "skin"),
        eye=G.mat_eye(),
        tooth=mat_pro("Tooth", "bone"),
        mouth=mp("Mouth", "#140806", 0.7, 0.2),
        claw=mp("Claw", "#2a2420", 0.45, 0.4, 0.2),
        hair=mp("Hair", COL["hair"], 0.6, 0.3),
        hair_c=mat_pro("HairC", "hair"),
        pot=mat_pro("Pot", "metal"),
        pot_plain=mp("PotRim", "#4e4e52", 0.4, 0.45, metal=0.75),
        strap=mp("Strap", COL["strap"], 0.6, 0.3),
        strap_flat=mat_pro("StrapF", "leather"),
        cloth=mat_pro("Cloth", "cloth"),
        rope=mat_pro("Rope", "cloth"),
        leather=mat_pro("Leather", "leather"),
        fur=G.mat_attr("Fur", rough=0.95, spec=0.15, bump_scale=700, bump=0.4),
        bone=mat_pro("Bone", "bone"),
        wood=G.mat_attr("Wood", rough=0.75, spec=0.25, bump_scale=90, bump=0.4, bump_kind="wave"),
    )


if __name__ == "__main__":
    main()
