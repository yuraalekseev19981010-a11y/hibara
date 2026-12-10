"""Общие помощники для моделей «Хибары» в bpy: кривые, трубы, лофты, материалы, цвет по вершинам."""
import math

import bpy
import bmesh
from mathutils import Vector, noise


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


def lin(h):
    return srgb(h)[:3]


def catmull(pts, n):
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


def mesh_obj(name, verts, faces, mat=None, smooth_=True, recalc=True):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], faces)
    me.validate()
    if recalc:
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


def frames_along(pts, ref_side=V(0, 1, 0)):
    out = []
    for i in range(len(pts)):
        a = pts[max(0, i - 1)]
        b = pts[min(len(pts) - 1, i + 1)]
        t = (b - a).normalized()
        side = (ref_side - t * ref_side.dot(t))
        if side.length < 1e-3:
            side = V(0, 0, 1) - t * t.z
        if side.length < 1e-3:
            side = V(1, 0, 0) - t * t.x
        side.normalize()
        up = t.cross(side).normalized()
        out.append((side, up))
    return out


def sweep(name, centers, frames, section, NA, mat=None, cap0=True, cap1=True):
    """Труба по центрам; section(i, th) -> (y, z) в рамке (side, up)."""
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
        verts.append(centers[0] - (centers[1] - centers[0]).normalized() * 0.001)
        t = len(verts) - 1
        faces += [(t, (j + 1) % NA, j) for j in range(NA)]
    if cap1:
        verts.append(centers[-1] + (centers[-1] - centers[-2]).normalized() * 0.001)
        t = len(verts) - 1
        last = (n - 1) * NA
        faces += [(t, last + j, last + (j + 1) % NA) for j in range(NA)]
    return mesh_obj(name, verts, faces, mat)


def tube(name, pts, radii, mat, n=40, NA=16, ref_side=V(0, 0, 1), bulge=None, cap0=True, cap1=True):
    cs = catmull(pts, n)
    rs = [interp([(i / (len(radii) - 1), r) for i, r in enumerate(radii)], k / (n - 1)) for k in range(n)]
    fr = frames_along(cs, ref_side)

    def sec(i, th):
        r = rs[i] * (1 + (bulge(i / (n - 1), th) if bulge else 0))
        return r * math.sin(th), r * math.cos(th)
    return sweep(name, cs, fr, sec, NA, mat, cap0, cap1)


def cone(name, base, tip, r, mat, NA=10, bend=None, rtip=0.0, n=8):
    mid = (base + tip) / 2 + (bend if bend is not None else V(0, 0, 0))
    side = (tip - base).cross(V(0, 0, 1))
    if side.length < 1e-6:
        side = V(0, 1, 0)
    return tube(name, [base, mid, tip], [r, r * 0.55 + rtip * 0.45, rtip + 1e-4], mat, n=n, NA=NA,
                ref_side=side.normalized())


def join(objs, name):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.join()
    o = bpy.context.object
    o.name = name
    o.data.name = name
    return o


def remesh(o, voxel, smooth_iter=8, factor=0.6):
    bpy.context.view_layer.objects.active = o
    md = o.modifiers.new("Remesh", "REMESH")
    md.mode = "VOXEL"
    md.voxel_size = voxel
    md.adaptivity = 0.0
    bpy.ops.object.modifier_apply(modifier=md.name)
    if smooth_iter:
        sm = o.modifiers.new("Smooth", "SMOOTH")
        sm.factor = factor
        sm.iterations = smooth_iter
        bpy.ops.object.modifier_apply(modifier=sm.name)
    for f in o.data.polygons:
        f.use_smooth = True
    return o


def set_col(o, fn, name="Col"):
    me = o.data
    ca = me.color_attributes.get(name) or me.color_attributes.new(name, "FLOAT_COLOR", "POINT")
    for v in me.vertices:
        c = fn(v.co)
        ca.data[v.index].color = (*c, 1.0)


# ---------------------------------------------------------------- материалы
def node_mat(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    return m, m.node_tree, m.node_tree.nodes["Principled BSDF"]


def mat_attr(name, rough=0.6, spec=0.35, sss=0.0, sss_scale=0.01, coat=0.0, bump_scale=80.0, bump=0.25,
             metal=0.0, bump_kind="noise"):
    """Цвет — атрибут Col; рельеф — шум или вороной по объекту."""
    m, nt, b = node_mat(name)
    at = nt.nodes.new("ShaderNodeAttribute")
    at.attribute_name = "Col"
    nt.links.new(at.outputs["Color"], b.inputs["Base Color"])
    if sss:
        nt.links.new(at.outputs["Color"], b.inputs["Subsurface Radius"]) if False else None
        b.inputs["Subsurface Weight"].default_value = sss
        b.inputs["Subsurface Scale"].default_value = sss_scale
    b.inputs["Roughness"].default_value = rough
    b.inputs["Specular IOR Level"].default_value = spec
    b.inputs["Coat Weight"].default_value = coat
    b.inputs["Metallic"].default_value = metal
    if bump:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        if bump_kind == "voronoi":
            tx = nt.nodes.new("ShaderNodeTexVoronoi")
            tx.inputs["Scale"].default_value = bump_scale
            out = tx.outputs["Distance"]
        elif bump_kind == "wave":
            tx = nt.nodes.new("ShaderNodeTexWave")
            tx.inputs["Scale"].default_value = bump_scale
            tx.inputs["Distortion"].default_value = 6.0
            out = tx.outputs["Fac"]
        else:
            tx = nt.nodes.new("ShaderNodeTexNoise")
            tx.inputs["Scale"].default_value = bump_scale
            tx.inputs["Detail"].default_value = 6.0
            out = tx.outputs["Fac"]
        nt.links.new(tc.outputs["Object"], tx.inputs["Vector"])
        bp = nt.nodes.new("ShaderNodeBump")
        bp.inputs["Strength"].default_value = bump
        bp.inputs["Distance"].default_value = 0.004
        nt.links.new(out, bp.inputs["Height"])
        nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])
    return m


def mat_plain(name, col, rough=0.5, spec=0.4, coat=0.0, metal=0.0):
    m, nt, b = node_mat(name)
    b.inputs["Base Color"].default_value = srgb(col)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Specular IOR Level"].default_value = spec
    b.inputs["Coat Weight"].default_value = coat
    b.inputs["Metallic"].default_value = metal
    return m
