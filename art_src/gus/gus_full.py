"""Серая пустотная гусеница — полноценная модель (метры, X — вперёд, голова на +X).

Канон (бестиарий): плотоядная гусеница ~1 м, тело мягкое без панциря, пепельно-серое,
толстые складчатые кольца, к хвосту светлее и тоньше, много коротких мягких ножек,
голова темнее и плотнее, мощные челюсти с рядом мелких острых зубов, маленькие тусклые
чёрные глазки; снизу — круглое ротовое отверстие с кольцом зубов.

python3 -I gus_full.py  ->  gus_full.blend (модель, скелет, действия Crawl и Bite)
"""
import math
import os

import bpy  # first: makes bmesh / mathutils importable
import bmesh
import numpy as np
from mathutils import Matrix, Vector, noise

OUT = os.path.dirname(os.path.abspath(__file__))
ZC = 0.078                 # высота оси тела над землёй

# виды гусениц: малая (gus), взрослая (adult), огромная (giant), мутант (mut)
VARIANT = os.environ.get("GUS_VARIANT", "gus")
CFG = {
    "gus":   dict(rk=1.00, hk=1.00, jk=1.00, saw=1.00, lump=1.0, hair=1.0, back=(0.150, 0.156, 0.166), belly=(0.40, 0.405, 0.40),
                  head="#34363a", jaw="#1a1716", leg="#4a4440", pro="#7d7f80"),
    "adult": dict(rk=1.10, hk=1.12, jk=1.15, saw=1.15, lump=1.2, hair=0.8, back=(0.118, 0.098, 0.078), belly=(0.33, 0.30, 0.262),
                  head="#2c2722", jaw="#15110e", leg="#3d352e", pro="#776d61"),
    "giant": dict(rk=1.25, hk=1.28, jk=1.35, saw=1.45, lump=2.6, hair=1.4, back=(0.060, 0.062, 0.066), belly=(0.20, 0.20, 0.198),
                  head="#222326", jaw="#110f0e", leg="#2e2a27", pro="#5b5d5e"),
    "adultm": dict(rk=1.10, hk=1.12, jk=1.15, saw=1.15, lump=1.2, hair=0.8, back=(0.106, 0.099, 0.094), belly=(0.31, 0.30, 0.287),
                  head="#2a2726", jaw="#15110e", leg="#3b3531", pro="#706d68"),
    "queen": dict(rk=1.25, hk=1.35, jk=1.45, saw=1.5, lump=2.2, hair=1.2, back=(0.060, 0.062, 0.066), belly=(0.20, 0.20, 0.198),
                  head="#1f2023", jaw="#100e0d", leg="#2b2724", pro="#5b5d5e"),
    "mut":   dict(rk=1.00, hk=1.00, jk=1.00, saw=1.00, lump=1.0, hair=0.9, back=(0.138, 0.150, 0.170), belly=(0.39, 0.41, 0.43),
                  head="#30343a", jaw="#1a1716", leg="#4a4440", pro="#7b8086"),
}[VARIANT]
HAIRS = {"gus": 200, "adult": 190, "adultm": 190, "giant": 560, "queen": 480, "mut": 180}[VARIANT]
QUEEN = VARIANT == "queen"                 # матка гнезда: огромная с раздутым брюхом-мешком
GIANT = VARIANT in ("giant", "queen")      # тяжёлая голова с наростами, бугры и рубцы
MUT = VARIANT in ("mut", "adultm")        # мутанты: мана-кристаллы и светящиеся прожилки
ADULT = VARIANT in ("adult", "adultm")    # взрослые: хитиновые щитки на спине
ZC = 0.078 + (CFG["rk"] - 1.0) * 0.06   # толще тело — выше ось, брюхо не уходит в землю

# сегменты от хвоста к шее: (имя, длина)
SEGS = [("A10", 0.085)] + [(f"A{i}", 0.084) for i in range(8, 0, -1)] + [("T3", 0.072), ("T2", 0.066), ("T1", 0.060)]
BOUNDS = [0.0]
for _, l in SEGS:
    BOUNDS.append(BOUNDS[-1] + l)
L = BOUNDS[-1]             # ~0.95 м тело + голова ≈ 1.05 м
SEG_OF = {n: (BOUNDS[i], BOUNDS[i + 1]) for i, (n, _) in enumerate(SEGS)}


def srgb(h, a=1.0):
    h = h.lstrip("#")
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c) + (a,)


def smooth(e0, e1, x):
    t = min(max((x - e0) / (e1 - e0), 0.0), 1.0)
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------- materials
def mat_skin():
    m = bpy.data.materials.new("Skin")
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "Col"
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.inputs["Distance"].default_value = 0.02
    dark = nt.nodes.new("ShaderNodeMix")
    dark.data_type = "RGBA"
    dark.blend_type = "MULTIPLY"
    dark.inputs["B"].default_value = srgb("#3a3c40")
    inv = nt.nodes.new("ShaderNodeMath")
    inv.operation = "SUBTRACT"
    inv.inputs[0].default_value = 1.0
    nt.links.new(ao.outputs["AO"], inv.inputs[1])
    nt.links.new(inv.outputs[0], dark.inputs["Factor"])
    tc0 = nt.nodes.new("ShaderNodeTexCoord")
    mot = nt.nodes.new("ShaderNodeTexNoise")
    mot.inputs["Scale"].default_value = 18.0
    mot.inputs["Detail"].default_value = 3.0
    nt.links.new(tc0.outputs["Object"], mot.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeMapRange")
    ramp.inputs["From Min"].default_value = 0.3
    ramp.inputs["From Max"].default_value = 0.7
    ramp.inputs["To Min"].default_value = 0.84
    ramp.inputs["To Max"].default_value = 1.08
    nt.links.new(mot.outputs["Fac"], ramp.inputs["Value"])
    mott = nt.nodes.new("ShaderNodeMix")
    mott.data_type = "RGBA"
    mott.blend_type = "MULTIPLY"
    mott.inputs["Factor"].default_value = 1.0
    comb = nt.nodes.new("ShaderNodeCombineColor")
    for i in range(3):
        nt.links.new(ramp.outputs["Result"], comb.inputs[i])
    nt.links.new(attr.outputs["Color"], mott.inputs["A"])
    nt.links.new(comb.outputs["Color"], mott.inputs["B"])
    nt.links.new(mott.outputs["Result"], dark.inputs["A"])
    nt.links.new(dark.outputs["Result"], b.inputs["Base Color"])
    # мелкие морщины кожи
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 160.0
    nz.inputs["Detail"].default_value = 6.0
    nz.inputs["Roughness"].default_value = 0.6
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.feature = "DISTANCE_TO_EDGE"
    vor.inputs["Scale"].default_value = 90.0
    add = nt.nodes.new("ShaderNodeMath")
    add.operation = "MULTIPLY_ADD"
    add.inputs[1].default_value = 0.6
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    nt.links.new(tc.outputs["Object"], vor.inputs["Vector"])
    nt.links.new(nz.outputs["Fac"], add.inputs[0])
    nt.links.new(vor.outputs["Distance"], add.inputs[2])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.6
    bump.inputs["Distance"].default_value = 0.002
    nt.links.new(add.outputs[0], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
    b.inputs["Roughness"].default_value = 0.5
    b.inputs["Specular IOR Level"].default_value = 0.35
    b.inputs["Subsurface Weight"].default_value = 0.35 if not QUEEN else 0.45
    b.inputs["Subsurface Radius"].default_value = (1.0, 0.55, 0.45)
    b.inputs["Subsurface Scale"].default_value = 0.012
    b.inputs["Coat Weight"].default_value = 0.18 if not QUEEN else 0.42
    b.inputs["Coat Roughness"].default_value = 0.35
    gl = nt.nodes.new("ShaderNodeAttribute")
    gl.attribute_name = "Glow"
    gm = nt.nodes.new("ShaderNodeMath")
    gm.operation = "MULTIPLY"
    gm.inputs[1].default_value = 2.2
    nt.links.new(gl.outputs["Fac"], gm.inputs[0])
    b.inputs["Emission Color"].default_value = srgb("#7fdcff")
    nt.links.new(gm.outputs[0], b.inputs["Emission Strength"])
    return m


def mat_chitin(name, col, rough=0.32, coat=0.5, attr=False):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    if attr:
        a = nt.nodes.new("ShaderNodeAttribute")
        a.attribute_name = "Col"
        nt.links.new(a.outputs["Color"], b.inputs["Base Color"])
    else:
        b.inputs["Base Color"].default_value = srgb(col)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Specular IOR Level"].default_value = 0.32
    b.inputs["Coat Weight"].default_value = coat * 0.4
    b.inputs["Coat Roughness"].default_value = 0.3
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 220.0
    nz.inputs["Detail"].default_value = 4.0
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.12
    bump.inputs["Distance"].default_value = 0.0006
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    nt.links.new(nz.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
    return m


def mat_plain(name, col, rough=0.5, spec=0.4, emit=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = srgb(col)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Specular IOR Level"].default_value = spec
    return m


# ---------------------------------------------------------------- body
def sac_at(x):
    """Доля «мешка» у матки: 0 у хвоста и груди, 1 посреди брюха."""
    if not QUEEN:
        return 0.0
    s = x / L
    return smooth(0.0, 0.14, s) * (1.0 - smooth(0.50, 0.66, s))


def radius_at(x):
    r = radius_plain(x)
    if QUEEN:
        r *= 1.0 + 1.0 * sac_at(x) * (0.80 + 0.20 * math.sin(math.pi * min(1.0, x / L / 0.62)))
    return r


def lift_at(x):
    """Раздутое брюхо растёт вверх: центр сечения выше оси."""
    return 0.55 * (radius_at(x) - radius_plain(x)) if QUEEN else 0.0


def radius_plain(x):
    """Радиус тела вдоль оси: толще в начале брюшка, тоньше к хвосту, скругление концов."""
    s = x / L
    base = 0.056 + 0.028 * math.sin(math.pi * min(1.0, 0.25 + s * 0.95)) ** 0.8
    base *= 1.0 - 0.22 * (1 - smooth(0.0, 0.45, s))          # к хвосту тоньше
    base *= 1.0 - 0.36 * smooth(0.82, 1.0, s)                # шея сужается к голове
    base *= CFG["rk"]
    tail = math.sqrt(max(0.0, min(1.0, x / 0.055)) * (2 - min(1.0, x / 0.055)))
    return base * max(tail, 0.0)


def fold_factor(x, ang):
    """Перетяжки между кольцами и складки на кольцах; сверху глубже, на брюхе мягче."""
    tight = 1.0 - 0.88 * sac_at(x)                 # на мешке матки кожа натянута, складки почти разглажены
    dorsal = (0.55 + 0.45 * max(0.0, math.cos(ang))) * tight
    k = 1.0
    for b in BOUNDS[1:-1]:
        k -= 0.21 * dorsal * math.exp(-((x - b) / 0.0095) ** 2)
    for i in range(len(SEGS)):
        a0, a1 = BOUNDS[i], BOUNDS[i + 1]
        ln = a1 - a0
        for f, d in ((0.30, 0.035), (0.66, 0.028)):
            k -= d * dorsal * math.exp(-((x - (a0 + f * ln)) / 0.0045) ** 2)
        # кольцо вздувается к своей передней трети
        k += 0.06 * tight * math.exp(-((x - (a0 + 0.48 * ln)) / (0.28 * ln)) ** 2)
    return k


def _rng(seed):
    import random
    return random.Random(seed)


SCARS = []
if GIANT:
    r_ = _rng(5)
    for _ in range(14 if not QUEEN else 7):
        x0_ = r_.uniform(0.10, 0.90) if not QUEEN else r_.uniform(0.68, 0.92)
        SCARS.append((x0_ * 0.955, r_.uniform(-1.9, 1.9), r_.uniform(0.05, 0.14), r_.uniform(-0.9, 0.9)))
LARVAE, QSTONES = [], []
if QUEEN:
    r_ = _rng(17)
    while len(LARVAE) < 54:              # свёрнутые личинки, просвечивают сквозь кожу мешка
        x_ = r_.uniform(0.10, 0.55)
        if sac_at(x_) < 0.55:
            continue
        LARVAE.append((x_, r_.uniform(-1.75, 1.75), r_.uniform(0, 2 * math.pi), r_.uniform(0.010, 0.016)))
    # мана-камни внутри: один большой и три малых (за матку игра даёт 3 камня и 1 большой)
    QSTONES = [(0.300, 0.05, 0.050, 1.0), (0.185, 0.62, 0.026, 0.75), (0.405, -0.55, 0.026, 0.75), (0.235, -0.30, 0.024, 0.7)]


def larva_dark(x, ang, R):
    """Тёмный силуэт свёрнутой личинки: дуга с утолщением-головой."""
    best = 0.0
    for x0, a0, rot, rr in LARVAE:
        dx = x - x0
        if abs(dx) > rr * 2:
            continue
        dy = ((ang - a0 + math.pi) % (2 * math.pi) - math.pi) * R
        u = dx * math.cos(rot) + dy * math.sin(rot)
        v = -dx * math.sin(rot) + dy * math.cos(rot)
        th = math.atan2(v, u)
        hx, hy = rr * math.cos(3.0), rr * math.sin(3.0)              # голова на конце дуги
        head = math.exp(-(math.hypot(u - hx, v - hy) / (0.42 * rr)) ** 2)
        if th < -1.3:                               # разрыв дуги — свернулась не до конца
            best = max(best, head)
            continue
        d = abs(math.hypot(u, v) - rr)
        w = 0.36 * rr * (0.65 + 0.5 * (th + 1.3) / 4.44)   # к голове толще
        band = 0.82 + 0.18 * math.cos(th * 9)               # кольца личинки
        best = max(best, band * math.exp(-(d / w) ** 2), head)
    return best


def stone_glow(x, ang, R):
    g = 0.0
    for x0, a0, rad, k in QSTONES:
        dy = ((ang - a0 + math.pi) % (2 * math.pi) - math.pi) * R
        d = math.hypot(x - x0, dy)
        g = max(g, k * (math.exp(-(d / rad) ** 2) * 0.75 + 0.35 * math.exp(-(d / (rad * 0.35)) ** 2)))
    return min(g, 1.0)
CRYSTALS = []
if MUT:
    r_ = _rng(9)
    for i, seg in enumerate(("A1", "A2", "A3", "A4", "A5", "A6")):
        a0, a1 = SEG_OF[seg]
        u_ = r_.uniform(0.35, 0.65)
        if ADULT:                 # у взрослой камни растут в щелях между щитками
            u_ = 0.02
        CRYSTALS.append((a0 + u_ * (a1 - a0), r_.uniform(-0.45, 0.45)))


def mana_field(x, ang, R):
    """Около камней: синеватый отлив кожи (tint) и светящиеся прожилки от камня (vein)."""
    sy, cz = math.sin(ang), math.cos(ang)
    best = None
    for k_, (cx_, ca_) in enumerate(CRYSTALS):
        dx_, dy_ = x - cx_, ((ang - ca_ + math.pi) % (2 * math.pi) - math.pi) * R
        dd = math.hypot(dx_, dy_)
        if best is None or dd < best[0]:
            best = (dd, dx_, dy_, k_)
    d, dx_, dy_, k_ = best
    tint = math.exp(-(d / 0.030) ** 2)
    th = math.atan2(dy_, dx_) + 0.30 * noise.noise(Vector((x * 28, sy * 2.8, cz * 2.8 + k_)))
    line = math.exp(-(math.sin(3 * th + k_)) ** 2 / (0.035 + 0.9 * d))
    vein = line * smooth(0.013, 0.020, d) * math.exp(-(d / 0.060) ** 2.0)
    return tint, vein, d


def scar_at(x, ang, R):
    """Шрамы: тёмная середина и светлый рубец по краям."""
    core = rim = 0.0
    for x0, a0, ln, tilt in SCARS:
        # отрезок в развёртке (x, дуга)
        px, py = x - x0, (ang if ang <= math.pi else ang - 2 * math.pi) * R - a0 * R
        ux, uy = math.cos(tilt), math.sin(tilt)
        t = max(-ln / 2, min(ln / 2, px * ux + py * uy))
        d = math.hypot(px - ux * t, py - uy * t)
        fade = 1.0 - (abs(t) / (ln / 2)) ** 4                 # концы рубца тоньше
        core = max(core, fade * math.exp(-(d / 0.0030) ** 2))
        rim = max(rim, fade * math.exp(-((d - 0.0058) / 0.0022) ** 2))
    return core, rim


def build_body(skin):
    NX, NA = 560, (256 if QUEEN else 144)
    xs = np.linspace(0.0, L + 0.006, NX)
    verts, cols, glows = [], [], []
    for x in xs:
        R = radius_at(min(x, L))
        for j in range(NA):
            ang = 2 * math.pi * j / NA          # 0 = верх, pi = низ
            sy, cz = math.sin(ang), math.cos(ang)
            r = R * fold_factor(x, ang)
            # сечение: шире, чем выше; плоское брюхо; продольный валик над ножками
            y = r * 1.06 * sy
            z = r * 0.92 * cz
            ridge = 0.06 * R * math.exp(-((abs(ang - math.pi) - 0.95) / 0.22) ** 2)
            y += math.copysign(ridge, sy) if abs(sy) > 1e-6 else 0
            z = max(z, -0.70 * R - 0.02 * R * (1 - math.cos(ang - math.pi)))
            p = Vector((x, y, z))
            nrm = Vector((0, sy, cz))
            p += nrm * (0.0016 * CFG["lump"] * noise.noise(Vector((x * 30, sy * 3, cz * 3))))
            sac = sac_at(x)
            if GIANT:                                    # старая кожа в буграх (на мешке матки — гладкая)
                p += nrm * 0.0035 * (1 - 0.85 * sac) * noise.noise(Vector((x * 9, sy * 1.6, cz * 1.6)) + Vector((3, 1, 7)))
            lv = larva_dark(x, ang, R) if QUEEN and sac > 0.3 else 0.0
            p += nrm * 0.0020 * lv                        # личинки чуть выпирают изнутри
            sc_core, sc_rim = scar_at(x, ang, R)
            p -= nrm * 0.0038 * sc_core
            p += nrm * 0.0014 * sc_rim
            if MUT:                                       # кожа вздута валиком вокруг каждого камня
                dmin = min(math.hypot(x - cx_, ((ang - ca_ + math.pi) % (2 * math.pi) - math.pi) * R) for cx_, ca_ in CRYSTALS)
                p += nrm * 0.0036 * math.exp(-((dmin - 0.017) / 0.007) ** 2)
            verts.append((p.x, p.y, max(ZC + lift_at(x) + p.z, 0.002)))
            # цвет: спина пепельная, бока светлее, брюхо бледное, к хвосту светлее, тёмная спинная линия
            up = cz
            t = x / L
            back = np.array(CFG["back"]) * (1.0 + 0.45 * (1 - t))
            belly = np.array(CFG["belly"])
            mixv = smooth(-0.2, -0.9, up)
            c = back * (1 - mixv) + belly * mixv
            c *= 1.0 - 0.28 * math.exp(-(ang if ang < math.pi else 2 * math.pi - ang) ** 2 / 0.006)
            c = c * (1 - 0.55 * sc_core) * (1 + 0.9 * sc_rim) + np.array([0.035, 0.018, 0.016]) * sc_rim
            g = 0.0
            if QUEEN and sac > 0.0:                        # мешок: бледная натянутая кожа, жилки, личинки, свет камней
                pale = np.array([0.235, 0.215, 0.160]) * (1 - mixv) + np.array([0.30, 0.28, 0.22]) * mixv
                c = c * (1 - sac) + pale * sac
                Rn = R * 26
                rid = (1 - abs(noise.noise(Vector((x * 24, sy * Rn, cz * Rn)) + Vector((2, 9, 4))))) ** 14
                c = c * (1 - 0.35 * rid * sac) + np.array([0.30, 0.17, 0.18]) * 0.35 * rid * sac
                c = c * (1 - 0.72 * lv) + np.array([0.075, 0.062, 0.050]) * 0.72 * lv
                sg = stone_glow(x, ang, R) * sac
                c = c * (1 - 0.7 * sg) + np.array([0.12, 0.62, 0.95]) * 0.7 * sg
                g = 1.05 * sg
            if MUT:                                       # синеватая кожа и светлые прожилки у камней
                tint, vein, _ = mana_field(x, ang, R)
                c = c * (1 - 0.45 * tint) + np.array([0.12, 0.27, 0.40]) * 0.45 * tint
                c = c * (1 - 0.75 * vein) + np.array([0.42, 0.80, 0.95]) * 0.75 * vein
                g = 0.85 * vein + 0.10 * tint
            cols.append((*c, 1.0))
            glows.append((g, g, g, 1.0))
    faces = []
    for i in range(NX - 1):
        for j in range(NA):
            a = i * NA + j
            b = i * NA + (j + 1) % NA
            faces.append((a, b, b + NA, a + NA))
    # хвостовая и передняя крышки
    tip0 = len(verts)
    verts.append((0.0, 0.0, ZC))
    cols.append((0.32, 0.33, 0.34, 1.0))
    glows.append((0, 0, 0, 1))
    faces += [(tip0, (j + 1) % NA, j) for j in range(NA)]
    tip1 = len(verts)
    verts.append((xs[-1] + 0.004, 0.0, ZC))
    cols.append((0.30, 0.31, 0.32, 1.0))
    glows.append((0, 0, 0, 1))
    last = (NX - 1) * NA
    faces += [(tip1, last + j, last + (j + 1) % NA) for j in range(NA)]
    me = bpy.data.meshes.new("Body")
    me.from_pydata(verts, [], [f[::-1] for f in faces])   # нормали наружу
    me.update()
    ca = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    for i, c in enumerate(cols):
        ca.data[i].color = c
    ga = me.color_attributes.new("Glow", "FLOAT_COLOR", "POINT")
    for i, c in enumerate(glows):
        ga.data[i].color = c
    for p in me.polygons:
        p.use_smooth = True
    ob = bpy.data.objects.new("Body", me)
    bpy.context.scene.collection.objects.link(ob)
    me.materials.append(skin)
    return ob


def surface_point(x, ang, out=0.0):
    """Точка на поверхности тела и нормаль (без шума)."""
    R = radius_at(x) * fold_factor(x, ang) + out
    sy, cz = math.sin(ang), math.cos(ang)
    p = Vector((x, R * 1.06 * sy, max(ZC + lift_at(x) + max(R * 0.92 * cz, -0.70 * R), 0.002)))
    n = Vector((0, sy, cz)).normalized()
    return p, n


# ---------------------------------------------------------------- helpers
def ico(name, loc, scale, mat, sub=3):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=sub, location=loc)
    o = bpy.context.object
    o.name = name
    o.scale = scale
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    bpy.ops.object.shade_smooth()
    o.data.materials.append(mat)
    return o


def tube(name, pts, radii, mat, res=10, caps=True):
    cd = bpy.data.curves.new(name, "CURVE")
    cd.dimensions = "3D"
    cd.bevel_depth = 1.0
    cd.bevel_resolution = 5
    cd.use_fill_caps = caps
    sp = cd.splines.new("NURBS")
    sp.points.add(len(pts) - 1)
    for p, c, r in zip(sp.points, pts, radii):
        p.co = (c[0], c[1], c[2], 1.0)
        p.radius = r
    sp.use_endpoint_u = True
    sp.order_u = min(4, len(pts))
    sp.resolution_u = res
    o = bpy.data.objects.new(name, cd)
    bpy.context.scene.collection.objects.link(o)
    o.data.materials.append(mat)
    return o


def cone(name, loc, direction, r, depth, mat, verts=12):
    bpy.ops.mesh.primitive_cone_add(vertices=verts, radius1=r, radius2=0.0, depth=depth, location=(0, 0, 0))
    o = bpy.context.object
    o.name = name
    d = Vector(direction).normalized()
    o.rotation_euler = d.to_track_quat("Z", "Y").to_euler()
    o.location = Vector(loc) + d * depth / 2
    bpy.ops.object.shade_smooth()
    o.data.materials.append(mat)
    return o


# ---------------------------------------------------------------- legs
def thoracic_legs(mat_leg, mat_claw):
    parts = []
    for seg in ("T1", "T2", "T3"):
        a0, a1 = SEG_OF[seg]
        x = (a0 + a1) / 2
        for s in (-1, 1):
            base, n = surface_point(x, math.pi - s * 0.62)
            base = base - n * 0.004
            # коготь чуть впереди, нога согнута в двух суставах
            knee = base + Vector((0.006, s * 0.016, -0.016))
            ank = knee + Vector((0.012, s * 0.006, -0.022))
            foot = Vector((ank.x + 0.008, ank.y + s * 0.002, 0.004))
            pts = [base, base.lerp(knee, .5), knee, knee.lerp(ank, .5), ank, ank.lerp(foot, .6), foot]
            rad = [0.010, 0.0085, 0.0062, 0.0068, 0.0046, 0.004, 0.0022]
            parts.append((seg, tube(f"Leg{seg}{s}", pts, rad, mat_leg, res=8)))
            # суставные кольца
            for j, (pp, rr) in enumerate([(knee, 0.0072), (ank, 0.0055)]):
                parts.append((seg, ico(f"Joint{seg}{s}{j}", pp, (rr, rr, rr), mat_leg, 2)))
            # коготь: изогнутый вниз-назад
            c0 = foot + Vector((0.0, 0, 0.001))
            cpts = [c0, c0 + Vector((0.006, 0, -0.0015)), c0 + Vector((0.010, 0, -0.0045))]
            parts.append((seg, tube(f"Claw{seg}{s}", cpts, [0.0024, 0.0016, 0.0002], mat_claw, res=6)))
    return parts


def prolegs(mat_pro, mat_hook):
    parts = []
    for seg in ("A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8", "A10"):
        a0, a1 = SEG_OF[seg]
        x = (a0 + a1) / 2 if seg != "A10" else a0 + 0.030
        if sac_at(x) > 0.2:                         # у матки под мешком ног нет — брюхо волочится
            continue
        for s in (-1, 1):
            base, n = surface_point(x, math.pi - s * 0.55)
            base = base - n * 0.006
            back = -0.012 if seg == "A10" else 0.0
            sole = Vector((x + back, base.y + s * 0.008, 0.006))
            mid = base.lerp(sole, 0.5) + Vector((0, s * 0.006, 0))
            pts = [base, mid, sole]
            parts.append((seg, tube(f"Pro{seg}{s}", pts, [0.020, 0.017, 0.0145], mat_pro, res=8)))
            # подошва
            parts.append((seg, ico(f"Sole{seg}{s}", sole + Vector((0, 0, -0.001)), (0.0145, 0.0145, 0.004), mat_pro, 3)))
            # венчик крючков: дуга по внутреннему краю подошвы
            for k in range(11):           # полукругом по внутренней (к оси тела) стороне подошвы
                a = math.radians(15 + k * 15)
                dxy = Vector((math.cos(a), -s * math.sin(a), 0))
                hp = sole + dxy * 0.0118 + Vector((0, 0, -0.002))
                parts.append((seg, cone(f"Hook{seg}{s}{k}", hp, (dxy.x * 0.35, dxy.y * 0.35, -1), 0.0011, 0.0035, mat_hook, 6)))
    return parts


def spiracles(mat_sp, mat_rim):
    parts = []
    for seg in ["T1"] + [f"A{i}" for i in range(1, 9)]:
        a0, a1 = SEG_OF[seg]
        x = a0 + 0.42 * (a1 - a0)
        for s in (-1, 1):
            ang = math.pi / 2 + 0.32
            p, n = surface_point(x, ang if s > 0 else 2 * math.pi - ang)
            o = ico(f"Spir{seg}{s}", p, (0.0065, 0.0016, 0.0042), mat_rim, 3)
            o.rotation_euler = n.to_track_quat("Y", "Z").to_euler()
            bpy.ops.object.transform_apply(location=False, rotation=True, scale=False)
            i = ico(f"SpirIn{seg}{s}", p + n * 0.0009, (0.0042, 0.0012, 0.0024), mat_sp, 3)
            i.rotation_euler = n.to_track_quat("Y", "Z").to_euler()
            bpy.ops.object.transform_apply(location=False, rotation=True, scale=False)
            parts += [(seg, o), (seg, i)]
    return parts


# ---------------------------------------------------------------- head
HX = L + 0.022 * CFG["hk"]   # центр головной капсулы
HZ = ZC + 0.006


GIANT_TUBERCLES = []
if GIANT:
    r_ = _rng(13)
    while len(GIANT_TUBERCLES) < 18:
        d_ = Vector((r_.uniform(-0.7, 0.8), r_.uniform(-1, 1), r_.uniform(-0.05, 1))).normalized()
        if abs(d_.y) < 0.14 or d_.z < 0.0:
            continue
        GIANT_TUBERCLES.append((d_, r_.uniform(0.0022, 0.0042), r_.uniform(0.10, 0.17)))


def head_capsule(mat_head):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=6, location=(0, 0, 0))
    o = bpy.context.object
    o.name = "HeadCapsule"
    bm = bmesh.new()
    bm.from_mesh(o.data)
    for v in bm.verts:
        p = v.co.copy()
        # размеры: длина 0.105, ширина 0.122, высота 0.112
        q = Vector((p.x * HEAD_SIZE[0], p.y * HEAD_SIZE[1], p.z * HEAD_SIZE[2]))
        # две доли: шов по темени (y=0) сверху и сзади
        top = max(0.0, p.z + 0.25)
        groove = 0.0032 * math.exp(-(p.y / 0.09) ** 2) * top * (1 if p.x < 0.55 else 0.0)
        # лобный треугольник: перевёрнутая «Y», швы расходятся к челюстям
        for sgn in (-1, 1):
            ly = sgn * (0.06 + 0.55 * max(0.0, p.x - 0.35))
            if p.x > 0.30 and p.z > -0.3:
                groove += 0.0022 * math.exp(-((p.y - ly) / 0.06) ** 2)
        # чуть приплюснута снизу, морда опущена
        if p.z < -0.55:
            q.z = -HEAD_SIZE[2] * 0.55 + (p.z + 0.55) * 0.018
        q -= p.normalized() * groove
        q += p.normalized() * 0.0008 * noise.noise(p * 6)
        if GIANT:                                     # тяжёлая голова: бугры и наросты, вросшие в хитин
            pn = p.normalized()
            bump = 0.0016 * noise.noise(p * 3.2 + Vector((5, 2, 9)))
            for bd, amp, wid in GIANT_TUBERCLES:
                bump += amp * math.exp(-((pn - bd).length / wid) ** 2)
            brow = 0.0026 * math.exp(-((pn.z - 0.38) / 0.16) ** 2) * smooth(0.15, 0.55, pn.x) * smooth(0.05, 0.25, abs(pn.y))
            q += pn * (bump + brow)
        v.co = q
    bm.to_mesh(o.data)
    bm.free()
    for f in o.data.polygons:
        f.use_smooth = True
    o.rotation_euler = (0, HEAD_TILT, 0)            # голова наклонена мордой вниз
    o.location = (HX, 0, HZ)
    o.data.materials.append(mat_head)
    return o


def mandible(side, mat_jaw):
    """Серп с рядом зубов по внутреннему краю; локально: u — вперёд, v — внутрь (к оси)."""
    outer, inner = [], []
    n = 26
    for i in range(n + 1):
        t = i / n
        # центральная линия серпа: вперёд и загиб внутрь
        cx = 0.075 * t
        cy = 0.028 * (t ** 1.8)
        w = 0.026 * (1 - t) ** 0.85 + 0.0012
        outer.append((cx - 0.002 * t, cy - w * 0.55))
        tooth = 0.0
        if 0.18 < t < 0.88:
            ph = (t - 0.18) / 0.70 * 6
            tooth = 0.0055 * max(0.0, 1 - abs((ph % 1) - 0.5) * 2) ** 1.2 * (1.1 - t)
        inner.append((cx, cy + w * 0.45 + tooth))
    outline = outer + inner[::-1]
    bm = bmesh.new()
    vs = [bm.verts.new((x, y, 0.0)) for x, y in outline]
    face = bm.faces.new(vs)
    ext = bmesh.ops.extrude_face_region(bm, geom=[face])
    top = [e for e in ext["geom"] if isinstance(e, bmesh.types.BMVert)]
    for v in top:
        v.co.z = 0.016
    # толщина сходит на нет к острию
    for v in bm.verts:
        t = min(1.0, max(0.0, v.co.x / 0.075))
        th = 0.016 * (1 - 0.75 * t)
        v.co.z = (v.co.z / 0.016) * th if v.co.z > 0 else 0.0
        v.co.z -= th / 2
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(f"Jaw{side}")
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(f"Jaw{side}", me)
    bpy.context.scene.collection.objects.link(ob)
    bev = ob.modifiers.new("Bevel", "BEVEL")
    bev.width = 0.0018
    bev.segments = 3
    bev.limit_method = "ANGLE"
    sub = ob.modifiers.new("Sub", "SUBSURF")
    sub.levels = sub.render_levels = 1
    # цвет: тёмный хитин, зубы и острие светлее (слоновая кость)
    ca = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    for i, v in enumerate(me.vertices):
        t = v.co.x / 0.075
        inner_edge = v.co.y > (0.028 * max(t, 0) ** 1.8 + 0.026 * (1 - max(min(t, 1), 0)) ** 0.85 * 0.30)
        c = np.array(srgb("#1d1a18")[:3])
        ivory = np.array(srgb("#cfc6b0")[:3])
        k = 0.85 if inner_edge and 0.18 < t < 0.9 else smooth(0.82, 1.0, t) * 0.7
        ca.data[i].color = (*(c * (1 - k) + ivory * k), 1.0)
    for p in me.polygons:
        p.use_smooth = True
    me.materials.append(mat_jaw)
    return ob


HEAD_TILT = math.radians(14)
HEAD_SIZE = tuple(v * CFG["hk"] for v in (0.031, 0.036, 0.030))


def cap_surface(dx, dy, dz, out=0.0):
    """Точка на капсуле головы (мир) по направлению в её локальных осях и нормаль."""
    d = Vector((dx, dy, dz)).normalized()
    q = Vector((d.x * HEAD_SIZE[0], d.y * HEAD_SIZE[1], d.z * HEAD_SIZE[2]))
    n = Vector((d.x / HEAD_SIZE[0], d.y / HEAD_SIZE[1], d.z / HEAD_SIZE[2])).normalized()
    q += n * out
    rot = Matrix.Rotation(HEAD_TILT, 3, "Y")
    return Vector((HX, 0, HZ)) + rot @ q, rot @ n


def sickle(name, side, mat_jaw):
    """Серповидная жвала-клинок: плоское сечение, пила по внутреннему краю, крючок на конце.
    Локально: x — вперёд, внутрь — к оси головы (y = -side * v), z — вверх."""
    def bez(t):
        p0, p1, p2, p3 = (Vector((0, 0)), Vector((0.052, -0.010)), Vector((0.098, 0.006)), Vector((0.090, 0.052)))
        a = (1 - t) ** 3
        b = 3 * (1 - t) ** 2 * t
        c = 3 * (1 - t) * t ** 2
        d = t ** 3
        return p0 * a + p1 * b + p2 * c + p3 * d
    NT, NC = 90, 28
    verts, cols = [], []
    ivory = np.array(srgb("#d8cfb8")[:3])
    dark = np.array(srgb("#1a1716")[:3])
    for i in range(NT):
        t = i / (NT - 1)
        c = bez(t)
        tg = (bez(min(1, t + 1e-3)) - bez(max(0, t - 1e-3))).normalized()
        nrm = Vector((-tg.y, tg.x))                    # внутрь (к +v)
        w = 0.021 * (1 - t) ** 0.75 + 0.0010
        h = 0.0125 * (1 - t) ** 0.85 + 0.0009
        # пила: 8 зубьев, острая грань смотрит к основанию (держит добычу)
        saw = 0.0
        if 0.12 < t < 0.86:
            ph = (t - 0.12) / 0.74 * 8
            saw = 0.0075 * CFG["saw"] * (1 - (ph % 1)) ** 1.6 * (1.15 - t * 0.6)
        for j in range(NC):
            phi = 2 * math.pi * j / NC
            cn, sn = math.cos(phi), math.sin(phi)
            edge = math.exp(-(min(phi, 2 * math.pi - phi) / 0.30) ** 2)
            off_n = w * math.copysign(abs(cn) ** 0.55, cn) + saw * edge
            off_z = h * math.copysign(abs(sn) ** 1.35, sn)
            q = c + nrm * off_n
            verts.append((q.x, -side * q.y, off_z))
            k = min(1.0, edge * (1.6 if saw > 0.001 else 0.0) + 0.85 * smooth(0.80, 1.0, t))
            cols.append((*(dark * (1 - k) + ivory * k), 1.0))
    tip = bez(1.0) + (bez(1.0) - bez(0.985)).normalized() * 0.004
    verts.append((tip.x, -side * tip.y, 0.0))
    cols.append((*ivory, 1.0))
    base_c = len(verts)
    verts.append((0.0, 0.0, 0.0))
    cols.append((*dark, 1.0))
    faces = []
    for i in range(NT - 1):
        for j in range(NC):
            a = i * NC + j
            b = i * NC + (j + 1) % NC
            f = (a, b, b + NC, a + NC)
            faces.append(f if side > 0 else f[::-1])
    last = (NT - 1) * NC
    for j in range(NC):
        f = (last + j, last + (j + 1) % NC, base_c - 1)
        faces.append(f if side > 0 else f[::-1])
        g = (base_c, (j + 1) % NC, j)
        faces.append(g if side > 0 else g[::-1])
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    me.validate()
    me.normals_split_custom_set_from_vertices if False else None
    ca = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    for i, cc in enumerate(cols):
        ca.data[i].color = cc
    for p in me.polygons:
        p.use_smooth = True
    me.materials.append(mat_jaw)
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def head_parts(mat_head, mat_jaw, mat_eye, mat_tooth, mat_mouth, mat_ant):
    parts = []
    cap = head_capsule(mat_head)
    parts.append(cap)
    # верхняя губа: одна плоская пластина с вырезом посередине, вровень с лицом
    lp, ln_ = cap_surface(0.95, 0.0, -0.42, -0.0025)
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=4, location=(0, 0, 0))
    lab = bpy.context.object
    lab.name = "Labrum"
    bm = bmesh.new()
    bm.from_mesh(lab.data)
    for v in bm.verts:
        p = v.co.copy()
        q = Vector((p.x * 0.0065, p.y * 0.0125, p.z * 0.0035))
        if p.x > 0:                                   # вырез посередине переднего края
            q.x -= 0.0045 * math.exp(-(p.y / 0.22) ** 2) * p.x
        v.co = q
    bm.to_mesh(lab.data)
    bm.free()
    for f in lab.data.polygons:
        f.use_smooth = True
    lab.rotation_euler = (0, HEAD_TILT + math.radians(25), 0)
    lab.location = lp
    lab.data.materials.append(mat_head)
    parts.append(lab)
    # жвалы-серпы на опорах (раскрываются вокруг вертикали опоры)
    for s in (-1, 1):
        base, _ = cap_surface(0.62, s * 0.50, -0.62, -0.006)
        piv = bpy.data.objects.new(f"JawPivot{s}", None)
        bpy.context.scene.collection.objects.link(piv)
        piv.location = base
        piv.rotation_euler = (0, math.radians(12), 0)
        bpy.context.view_layer.update()
        jaw = sickle(f"Jaw{s}", s, mat_jaw)
        jaw.parent = piv
        jaw.matrix_parent_inverse.identity()
        jaw.scale = (0.74 * CFG["jk"],) * 3
        parts.append(piv)
    # усики: короткие, у основания челюстей снаружи
    for s in (-1, 1):
        b, n = cap_surface(0.55, s * 0.78, -0.45, -0.0015)
        pts = [b, b + Vector((0.003, s * 0.003, -0.0015)), b + Vector((0.006, s * 0.005, -0.002)), b + Vector((0.008, s * 0.006, -0.002))]
        parts.append(tube(f"Antenna{s}", pts, [0.0019, 0.0015, 0.0012, 0.0007], mat_ant, res=6))
    # глазки: тёмные блестящие точки вровень с капсулой, тесным полукругом
    for s in (-1, 1):
        for k in range(6):
            a = math.radians(-75 + k * 30)
            p, n = cap_surface(0.52 + 0.09 * math.cos(a), s * 0.82, -0.16 + 0.11 * math.sin(a), -0.0007)
            r = 0.0020 if k in (1, 2, 3) else 0.0017
            e = ico(f"Ocellus{s}{k}", p, (r, r, r * 0.45), mat_eye, 3)
            e.rotation_euler = n.to_track_quat("Z", "Y").to_euler()
            parts.append(e)
    # снизу: круглая пасть, утопленная в капсулу, с кольцом зубов внутрь
    mc, mn = cap_surface(0.30, 0.0, -1.0, -0.0025)
    parts.append(ico("Mouth", mc, (0.0095, 0.0095, 0.0022), mat_mouth, 4))
    for k in range(14):
        a = 2 * math.pi * k / 14
        p = mc + Vector((math.cos(a) * 0.009, math.sin(a) * 0.009, -0.0006))
        parts.append(cone(f"MouthTooth{k}", p, (-math.cos(a), -math.sin(a), -0.35), 0.0013, 0.0050, mat_tooth, 8))
    return parts


# ---------------------------------------------------------------- setae
def setae(body, mat_hair):
    try:
        md = body.modifiers.new("Setae", "PARTICLE_SYSTEM")
        ps = md.particle_system.settings
        ps.type = "HAIR"
        ps.count = HAIRS
        ps.hair_length = 0.010 * CFG["hair"]
        ps.use_advanced_hair = True
        ps.emit_from = "FACE"
        ps.use_emit_random = True
        ps.render_type = "PATH"
        ps.root_radius = 0.0009
        ps.tip_radius = 0.0
        ps.radius_scale = 1.0
        ps.length_random = 0.6 if hasattr(ps, "length_random") else 0
        ps.child_type = "NONE"
        ps.normal_factor = 0.010 * CFG["hair"]
        ps.factor_random = 0.0006
        if QUEEN:                                   # на натянутом мешке щетина редкая
            vg = body.vertex_groups.new(name="HairDensity")
            for v in body.data.vertices:
                vg.add([v.index], 1.0 - 0.85 * sac_at(v.co.x), "REPLACE")
            md.particle_system.vertex_group_density = "HairDensity"
        body.data.materials.append(mat_hair)
        ps.material = len(body.data.materials)
        md.particle_system.seed = 11
        return True
    except Exception as e:  # pragma: no cover
        print("[gus] setae skipped:", e)
        return False


# ---------------------------------------------------------------- rig
def rig(body, seg_parts, head_objs):
    """Отдельные кости без иерархии (их матрицы ставит анимация); кожа — гладкие веса по оси."""
    ad = bpy.data.armatures.new("GusRig")
    arm = bpy.data.objects.new("GusRig", ad)
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    names = []
    for i, (n, _) in enumerate(SEGS):
        b = ad.edit_bones.new(n)
        b.head = (BOUNDS[i], 0, ZC)
        b.tail = (BOUNDS[i + 1], 0, ZC)
        b.roll = 0.0
        names.append(n)
    hb = ad.edit_bones.new("Head")
    hb.head = (L, 0, ZC)
    hb.tail = (L + 0.07, 0, ZC)
    names.append("Head")
    bpy.ops.object.mode_set(mode="OBJECT")
    # веса кожи: гаусс вокруг середины каждой кости
    centres = [(BOUNDS[i] + BOUNDS[i + 1]) / 2 for i in range(len(SEGS))] + [L + 0.035]
    groups = {n: body.vertex_groups.new(name=n) for n in names}
    for v in body.data.vertices:
        x = v.co.x
        ws = [math.exp(-((x - c) / 0.045) ** 2) for c in centres]
        tot = sum(ws) or 1.0
        for n, w in zip(names, ws):
            w /= tot
            if w > 0.01:
                groups[n].add([v.index], w, "REPLACE")
    md = body.modifiers.new("Armature", "ARMATURE")
    md.object = arm
    # части тела и головы — на кости
    bpy.context.view_layer.update()

    def attach(o, bone):
        mw = o.matrix_world.copy()
        o.parent = arm
        o.parent_type = "BONE"
        o.parent_bone = bone
        bpy.context.view_layer.update()
        o.matrix_world = mw
    for seg, o in seg_parts:
        if o.parent is None:
            attach(o, seg)
    for o in head_objs:
        if o.parent is None:
            attach(o, "Head")
    return arm, names


def order_modifiers(body):
    """Armature должен стоять раньше системы частиц, чтобы щетинки ехали с кожей."""
    mods = [m.name for m in body.modifiers]
    if "Setae" in mods and "Armature" in mods and mods.index("Armature") > mods.index("Setae"):
        with bpy.context.temp_override(object=body, active_object=body):
            bpy.ops.object.modifier_move_to_index(modifier="Armature", index=0)


def spine_points(t, hump=True):
    """Ось тела в момент t (0..1 цикла): горб бежит от хвоста к голове; тело на месте."""
    pts = []
    xs = BOUNDS + [L + 0.07]
    c = -0.16 + (L + 0.07 + 0.32) * t           # центр горба: от «до хвоста» до «за головой»
    w = 0.30
    for i, x in enumerate(xs):
        dz = 0.0
        dx = 0.0
        if hump:
            d = (x - c) / w
            if abs(d) < 0.5:
                dz = 0.030 * math.cos(math.pi * d) ** 2
            # кольца позади горба поджимаются, перед ним — тянутся
            dx = -0.010 * math.sin(2 * math.pi * min(max(d + 0.5, 0), 1)) * (abs(d) < 0.5)
        sway = 0.010 * math.sin(2 * math.pi * t - x / L * 2.0 * math.pi * 0.7)
        pts.append(Vector((x + dx, sway, ZC + dz)))
    return pts


def pose_from_spine(arm, names, pts):
    for i, n in enumerate(names):
        pb = arm.pose.bones[n]
        head = pts[i]
        tail = pts[i + 1]
        y = (tail - head).normalized()
        z = Vector((0, 0, 1))
        x = y.cross(z).normalized()
        z = x.cross(y).normalized()
        m = Matrix((x, y, z)).transposed().to_4x4()
        m.translation = head
        pb.matrix = m


def animate(arm, names, jaw_pivots):
    bpy.context.view_layer.objects.active = arm
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
    scn = bpy.context.scene
    scn.render.fps = 24
    crawl = bpy.data.actions.new("Crawl")
    arm.animation_data_create()
    arm.animation_data.action = crawl
    N = 24
    for f in range(N + 1):
        pose_from_spine(arm, names, spine_points((f % N) / N))
        for pb in arm.pose.bones:
            pb.keyframe_insert("location", frame=f)
            pb.keyframe_insert("rotation_quaternion", frame=f)
    crawl.use_fake_user = True
    # укус: жвалы раскрываются и смыкаются
    for piv in jaw_pivots:
        s = 1 if piv.name.endswith("1") and not piv.name.endswith("-1") else -1
        piv.animation_data_create()
        bite = bpy.data.actions.new(f"Bite{s}")
        piv.animation_data.action = bite
        z0 = piv.rotation_euler.z
        for f, open_ in ((0, 0.0), (6, 1.0), (10, 1.0), (13, -0.1), (18, 0.0)):
            piv.rotation_euler.z = z0 + s * math.radians(28) * open_
            piv.keyframe_insert("rotation_euler", index=2, frame=f)
        bite.use_fake_user = True
        piv.animation_data.action = None
        piv.rotation_euler.z = z0
    # стойка: тело ровное
    arm.animation_data.action = crawl
    scn.frame_start, scn.frame_end = 0, N - 1


def _mesh_obj(name, verts, faces, mat):
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    for f in me.polygons:
        f.use_smooth = True
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    me.materials.append(mat)
    return o


def dorsal_plate(seg, mat):
    """Хитиновый щиток на спине кольца: повторяет кожу, толще к середине, продольный гребень."""
    a0, a1 = SEG_OF[seg]
    ln = a1 - a0
    x0, x1 = a0 + 0.13 * ln, a1 - 0.09 * ln
    NU, NV = (44, 96) if MUT else (22, 44)      # у мутанта мельче сетка — тонкие прожилки на щитке
    top, bot, glw = [], [], []
    for i in range(NU + 1):
        u = i / NU
        x = x0 + (x1 - x0) * u
        vmax = 1.12 * (0.80 + 0.20 * math.sin(math.pi * u))       # скруглённые углы
        for j in range(NV + 1):
            v = -1 + 2 * j / NV
            ang = v * vmax
            e = min(1.0, min(u, 1 - u) / 0.22) ** 0.7 * min(1.0, (1 - abs(v)) / 0.22) ** 0.7
            th = 0.0007 + 0.0040 * e + 0.0032 * math.exp(-(v / 0.11) ** 2) * e ** 0.5 + 0.0012 * (1 - u) * e
            th += 0.0004 * noise.noise(Vector((x * 90, v * 6, 0.5)))
            pt, _ = surface_point(x, ang % (2 * math.pi), th)
            pb, _ = surface_point(x, ang % (2 * math.pi), -0.0030)
            top.append(tuple(pt))
            bot.append(tuple(pb))
            if MUT:                                   # прожилки просвечивают сквозь щиток
                _, vein, _ = mana_field(x, ang % (2 * math.pi), radius_at(x))
                glw.append(0.9 * vein ** 2.2)
    W = NV + 1
    n = len(top)
    verts = top + bot
    faces = []
    for i in range(NU):
        for j in range(NV):
            a = i * W + j
            faces.append((a, a + 1, a + W + 1, a + W))
            faces.append((n + a, n + a + W, n + a + W + 1, n + a + 1))
    border = [i * W for i in range(NU + 1)] + [NU * W + j for j in range(1, NV + 1)] + \
             [i * W + NV for i in range(NU - 1, -1, -1)] + [j for j in range(NV - 1, 0, -1)]
    for k in range(len(border)):
        a, b = border[k], border[(k + 1) % len(border)]
        faces.append((a, b, n + b, n + a))
    o = _mesh_obj(f"Plate{seg}", verts, faces, mat)
    if MUT:
        ga = o.data.color_attributes.new("Glow", "FLOAT_COLOR", "POINT")
        for i, g in enumerate(glw + [0.0] * len(bot)):
            ga.data[i].color = (g, g, g, 1.0)
    return o


def crystal(name, base, d, rad, h, mat, rot):
    """Шестигранный кристалл: призма с острой верхушкой, основание утоплено в кожу."""
    q = d.to_track_quat("Z", "Y")
    verts = []
    for z, r in ((-0.35 * h, rad * 0.9), (0.70 * h, rad)):
        for k in range(6):
            a = rot + k * math.pi / 3
            verts.append(tuple(base + q @ Vector((r * math.cos(a), r * math.sin(a), z))))
    verts.append(tuple(base + q @ Vector((0, 0, h))))
    faces = [(k, (k + 1) % 6, 6 + (k + 1) % 6, 6 + k) for k in range(6)]
    faces += [(6 + k, 6 + (k + 1) % 6, 12) for k in range(6)]
    faces.append(tuple(range(5, -1, -1)))
    o = _mesh_obj(name, verts, faces, mat)
    for f in o.data.polygons:
        f.use_smooth = False
    return o


def variant_extras():
    """Части, вливаемые в кожу: щитки взрослой, мана-кристаллы мутанта."""
    out = []
    if ADULT:
        pm = mat_chitin("Plate", "#3a2f26" if not MUT else "#2f2a27", rough=0.34, coat=0.6)
        if MUT:                                       # свечение прожилок на щитке
            nt = pm.node_tree
            b = nt.nodes["Principled BSDF"]
            gl = nt.nodes.new("ShaderNodeAttribute")
            gl.attribute_name = "Glow"
            gm = nt.nodes.new("ShaderNodeMath")
            gm.operation = "MULTIPLY"
            gm.inputs[1].default_value = 2.2
            nt.links.new(gl.outputs["Fac"], gm.inputs[0])
            b.inputs["Emission Color"].default_value = srgb("#7fdcff")
            nt.links.new(gm.outputs[0], b.inputs["Emission Strength"])
        for seg in ("T2", "T3", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8", "A9"):
            if seg in SEG_OF:
                out.append(dorsal_plate(seg, pm))
    if MUT:
        cm = bpy.data.materials.new("ManaCrystal")
        cm.use_nodes = True
        cb = cm.node_tree.nodes["Principled BSDF"]
        cb.inputs["Base Color"].default_value = srgb("#22bfff")
        cb.inputs["Roughness"].default_value = 0.10
        cb.inputs["Emission Color"].default_value = srgb("#0fb2ff")
        cb.inputs["Emission Strength"].default_value = 1.7
        cb.inputs["Transmission Weight"].default_value = 0.30
        cb.inputs["Coat Weight"].default_value = 0.5
        r_ = _rng(21)
        for k, (xc, ac) in enumerate(CRYSTALS):
            base, n = surface_point(xc, ac % (2 * math.pi), -0.0055)
            lean = Vector((r_.uniform(-0.18, 0.18), 0, 0))
            out.append(crystal(f"Crystal{k}_0", base, (n + lean).normalized(), r_.uniform(0.0125, 0.0145),
                               r_.uniform(0.044, 0.054), cm, r_.uniform(0, 1)))
            for j in (1, 2):
                side = 1 if j == 1 else -1
                ang = ac + side * r_.uniform(0.17, 0.26)
                b2, n2 = surface_point(xc + r_.uniform(-0.008, 0.008), ang % (2 * math.pi), -0.0045)
                tilt = Vector((r_.uniform(-0.3, 0.3), 0, 0)) + n2.cross(Vector((1, 0, 0))) * (-side * 0.35)
                out.append(crystal(f"Crystal{k}_{j}", b2, (n2 + tilt).normalized(), r_.uniform(0.0065, 0.0085),
                                   r_.uniform(0.020, 0.030), cm, r_.uniform(0, 1)))
    return out


def giant_horns(mat):
    """Четыре тупых нароста-рога на темени и над глазами — растут из капсулы."""
    out = []
    horns = [(0.20, 0.42, 0.80, 0.013, 0.0068), (0.55, 0.62, 0.42, 0.010, 0.0056),
             (0.20, -0.42, 0.80, 0.013, 0.0068), (0.55, -0.62, 0.42, 0.010, 0.0056)]
    if QUEEN:                                    # венец: восемь рогов по темени и затылку
        horns = []
        for sgn in (1, -1):
            horns += [(0.32, sgn * 0.26, 0.90, 0.019, 0.0074), (0.02, sgn * 0.55, 0.78, 0.017, 0.0070),
                      (-0.30, sgn * 0.72, 0.50, 0.014, 0.0062), (0.58, sgn * 0.62, 0.42, 0.011, 0.0056)]
    for k, (dx, dy, dz, ln, rr) in enumerate(horns):
        p, n = cap_surface(dx, dy, dz, -0.0035)
        d = (n + Vector((-0.55, 0, 0.25))).normalized()        # загнуты назад
        pts = [p, p + d * ln * 0.5 + Vector((0, 0, 0.0008)), p + d * ln + Vector((-0.001, 0, 0.0016))]
        out.append(tube(f"HeadHorn{k}", pts, [rr * CFG["hk"], rr * 0.62 * CFG["hk"], rr * 0.22 * CFG["hk"]], mat, res=10))
    return out


def queen_tail():
    """Родовое кольцо на кончике хвоста матки."""
    if not QUEEN:
        return []
    fm = bpy.data.materials.new("Flesh")
    fm.use_nodes = True
    fb = fm.node_tree.nodes["Principled BSDF"]
    fb.inputs["Base Color"].default_value = srgb("#6e5552")
    fb.inputs["Roughness"].default_value = 0.35
    fb.inputs["Subsurface Weight"].default_value = 0.5
    fb.inputs["Subsurface Scale"].default_value = 0.01
    fb.inputs["Coat Weight"].default_value = 0.5
    hm = mat_plain("BirthHole", "#160b0a", 0.5, 0.3)
    bpy.ops.mesh.primitive_torus_add(major_radius=0.021, minor_radius=0.0095, major_segments=40, minor_segments=16,
                                     location=(0.004, 0, ZC + lift_at(0.004)), rotation=(0, math.radians(90), 0))
    ring = bpy.context.object
    ring.name = "TailRing"
    bm = bmesh.new()
    bm.from_mesh(ring.data)
    for v in bm.verts:                                  # неровные мясистые складки по кольцу
        a = math.atan2(v.co.y, v.co.x)
        v.co *= 1.0 + 0.10 * math.sin(a * 7) * (1 if v.co.length > 0.021 else 0.4)
    bm.to_mesh(ring.data)
    bm.free()
    bpy.context.view_layer.objects.active = ring
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    ring.data.materials.append(fm)
    for f in ring.data.polygons:
        f.use_smooth = True
    hole = ico("TailHole", (0.0045, 0, ZC + lift_at(0.004)), (0.004, 0.015, 0.015), hm, 3)
    return [ring, hole]


def queen_breath(body):
    """Ключ формы «Вдох»: мешок раздувается; один вдох за цикл ползания."""
    me = body.data
    body.shape_key_add(name="Basis", from_mix=False)
    kb = body.shape_key_add(name="Breath", from_mix=False)
    for i, v in enumerate(me.vertices):
        sac = sac_at(v.co.x)
        if sac <= 0.0:
            continue
        c = Vector((v.co.x, 0.0, ZC + lift_at(v.co.x)))
        d = v.co - c
        d.x = 0.0
        if d.length < 1e-6:
            continue
        up = 1.0 if v.co.z > 0.01 else 0.3              # к земле почти не растёт
        kb.data[i].co = v.co + d.normalized() * 0.010 * sac * up
    key = me.shape_keys
    key.animation_data_create()
    act = bpy.data.actions.new("Breath")
    key.animation_data.action = act
    for f, val in ((0, 0.0), (6, 0.55), (12, 1.0), (18, 0.55), (24, 0.0)):
        kb.value = val
        kb.keyframe_insert("value", frame=f)
    act.use_fake_user = True
    kb.value = 0.0


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    skin = mat_skin()
    head_m = mat_chitin("HeadChitin", CFG["head"], rough=0.45, coat=0.45)
    jaw_m = mat_chitin("Jaw", CFG["jaw"], rough=0.32, coat=0.7, attr=True)
    leg_m = mat_chitin("Leg", CFG["leg"], rough=0.5, coat=0.4)
    claw_m = mat_plain("Claw", "#1b1715", 0.3, 0.5)
    pro_m = bpy.data.materials.new("Proleg")
    pro_m.use_nodes = True
    pb_ = pro_m.node_tree.nodes["Principled BSDF"]
    pb_.inputs["Base Color"].default_value = srgb(CFG["pro"])
    pb_.inputs["Roughness"].default_value = 0.55
    pb_.inputs["Subsurface Weight"].default_value = 0.4
    pb_.inputs["Subsurface Scale"].default_value = 0.008
    hook_m = mat_plain("Hook", "#2a2420", 0.35, 0.4)
    sp_m = mat_plain("Spiracle", "#141414", 0.6, 0.2)
    rim_m = mat_plain("SpiracleRim", "#2e2b29", 0.45, 0.4)
    eye_m = mat_plain("Ocellus", "#050506", 0.12, 0.8)
    tooth_m = mat_plain("Tooth", "#d6cdb6", 0.3, 0.5)
    mouth_m = mat_plain("Mouth", "#2a1513", 0.6, 0.3)
    ant_m = mat_chitin("Antenna", "#4a4540", rough=0.4, coat=0.3)
    hair_m = mat_plain("Setae", "#3a3a3a", 0.5, 0.3)

    body = build_body(skin)
    seg_parts = thoracic_legs(leg_m, claw_m) + prolegs(pro_m, hook_m)
    spir = [o for _, o in spiracles(sp_m, rim_m)] + variant_extras() + queen_tail()
    # дыхальца лежат на коже — вливаю их в тело, чтобы они гнулись вместе с ним
    bpy.ops.object.select_all(action="DESELECT")
    for o in spir:
        o.select_set(True)
    body.select_set(True)
    bpy.context.view_layer.objects.active = body
    bpy.ops.object.join()
    if QUEEN:
        queen_breath(body)
    hparts = head_parts(head_m, jaw_m, eye_m, tooth_m, mouth_m, ant_m)
    if GIANT:
        hparts += giant_horns(head_m)
    setae(body, hair_m)
    arm, names = rig(body, seg_parts, hparts)
    order_modifiers(body)
    jaw_pivots = [o for o in bpy.context.scene.objects if o.name.startswith("JawPivot")]
    animate(arm, names, jaw_pivots)
    # опора для спрайтов: центр тела на земле
    c = bpy.data.objects.new("Center", None)
    bpy.context.scene.collection.objects.link(c)
    c.location = (L * 0.5, 0, 0)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, f"{VARIANT}_full.blend"))
    tris = sum(len(o.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.polygons)
               for o in bpy.context.scene.objects if o.type == "MESH")
    print(f"[gus] saved {VARIANT}_full.blend; length {L + 0.095:.3f} m; mesh polys ~{tris}; parts {len(seg_parts) + len(hparts)}")


if __name__ == "__main__":
    main()
