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
    b.inputs["Subsurface Weight"].default_value = 0.35
    b.inputs["Subsurface Radius"].default_value = (1.0, 0.55, 0.45)
    b.inputs["Subsurface Scale"].default_value = 0.012
    b.inputs["Coat Weight"].default_value = 0.18
    b.inputs["Coat Roughness"].default_value = 0.35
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
def radius_at(x):
    """Радиус тела вдоль оси: толще в начале брюшка, тоньше к хвосту, скругление концов."""
    s = x / L
    base = 0.056 + 0.028 * math.sin(math.pi * min(1.0, 0.25 + s * 0.95)) ** 0.8
    base *= 1.0 - 0.22 * (1 - smooth(0.0, 0.45, s))          # к хвосту тоньше
    base *= 1.0 - 0.36 * smooth(0.82, 1.0, s)                # шея сужается к голове
    tail = math.sqrt(max(0.0, min(1.0, x / 0.055)) * (2 - min(1.0, x / 0.055)))
    return base * max(tail, 0.0)


def fold_factor(x, ang):
    """Перетяжки между кольцами и складки на кольцах; сверху глубже, на брюхе мягче."""
    dorsal = 0.55 + 0.45 * max(0.0, math.cos(ang))
    k = 1.0
    for b in BOUNDS[1:-1]:
        k -= 0.21 * dorsal * math.exp(-((x - b) / 0.0095) ** 2)
    for i in range(len(SEGS)):
        a0, a1 = BOUNDS[i], BOUNDS[i + 1]
        ln = a1 - a0
        for f, d in ((0.30, 0.035), (0.66, 0.028)):
            k -= d * dorsal * math.exp(-((x - (a0 + f * ln)) / 0.0045) ** 2)
        # кольцо вздувается к своей передней трети
        k += 0.06 * math.exp(-((x - (a0 + 0.48 * ln)) / (0.28 * ln)) ** 2)
    return k


def build_body(skin):
    NX, NA = 560, 144
    xs = np.linspace(0.0, L + 0.006, NX)
    verts, cols = [], []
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
            p += Vector((0, sy, cz)) * (0.0016 * noise.noise(Vector((x * 30, sy * 3, cz * 3))))
            verts.append((p.x, p.y, ZC + p.z))
            # цвет: спина пепельная, бока светлее, брюхо бледное, к хвосту светлее, тёмная спинная линия
            up = cz
            t = x / L
            back = np.array([0.150, 0.156, 0.166]) * (1.0 + 0.45 * (1 - t))
            belly = np.array([0.40, 0.405, 0.40])
            mixv = smooth(-0.2, -0.9, up)
            c = back * (1 - mixv) + belly * mixv
            c *= 1.0 - 0.28 * math.exp(-(ang if ang < math.pi else 2 * math.pi - ang) ** 2 / 0.006)
            cols.append((*c, 1.0))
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
    faces += [(tip0, (j + 1) % NA, j) for j in range(NA)]
    tip1 = len(verts)
    verts.append((xs[-1] + 0.004, 0.0, ZC))
    cols.append((0.30, 0.31, 0.32, 1.0))
    last = (NX - 1) * NA
    faces += [(tip1, last + j, last + (j + 1) % NA) for j in range(NA)]
    me = bpy.data.meshes.new("Body")
    me.from_pydata(verts, [], faces)
    me.update()
    ca = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    for i, c in enumerate(cols):
        ca.data[i].color = c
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
    p = Vector((x, R * 1.06 * sy, ZC + max(R * 0.92 * cz, -0.70 * R)))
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
HX = L + 0.022            # центр головной капсулы
HZ = ZC + 0.006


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
HEAD_SIZE = (0.031, 0.036, 0.030)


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
            saw = 0.0075 * (1 - (ph % 1)) ** 1.6 * (1.15 - t * 0.6)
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
        jaw.scale = (0.74, 0.74, 0.74)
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
        ps.count = 1100
        ps.hair_length = 0.010
        ps.use_advanced_hair = True
        ps.emit_from = "FACE"
        ps.use_emit_random = True
        ps.render_type = "PATH"
        ps.root_radius = 0.0009
        ps.tip_radius = 0.0
        ps.radius_scale = 1.0
        ps.length_random = 0.6 if hasattr(ps, "length_random") else 0
        ps.child_type = "NONE"
        ps.normal_factor = 0.010
        ps.factor_random = 0.0006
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


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    skin = mat_skin()
    head_m = mat_chitin("HeadChitin", "#34363a", rough=0.45, coat=0.45)
    jaw_m = mat_chitin("Jaw", "#1a1716", rough=0.32, coat=0.7, attr=True)
    leg_m = mat_chitin("Leg", "#4a4440", rough=0.5, coat=0.4)
    claw_m = mat_plain("Claw", "#1b1715", 0.3, 0.5)
    pro_m = bpy.data.materials.new("Proleg")
    pro_m.use_nodes = True
    pb_ = pro_m.node_tree.nodes["Principled BSDF"]
    pb_.inputs["Base Color"].default_value = srgb("#7d7f80")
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
    spir = [o for _, o in spiracles(sp_m, rim_m)]
    # дыхальца лежат на коже — вливаю их в тело, чтобы они гнулись вместе с ним
    bpy.ops.object.select_all(action="DESELECT")
    for o in spir:
        o.select_set(True)
    body.select_set(True)
    bpy.context.view_layer.objects.active = body
    bpy.ops.object.join()
    hparts = head_parts(head_m, jaw_m, eye_m, tooth_m, mouth_m, ant_m)
    setae(body, hair_m)
    arm, names = rig(body, seg_parts, hparts)
    order_modifiers(body)
    jaw_pivots = [o for o in bpy.context.scene.objects if o.name.startswith("JawPivot")]
    animate(arm, names, jaw_pivots)
    # опора для спрайтов: центр тела на земле
    c = bpy.data.objects.new("Center", None)
    bpy.context.scene.collection.objects.link(c)
    c.location = (L * 0.5, 0, 0)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "gus_full.blend"))
    tris = sum(len(o.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.polygons)
               for o in bpy.context.scene.objects if o.type == "MESH")
    print(f"[gus] saved gus_full.blend; length {L + 0.095:.3f} m; mesh polys ~{tris}; parts {len(seg_parts) + len(hparts)}")


if __name__ == "__main__":
    main()
