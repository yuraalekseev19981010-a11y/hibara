#!/usr/bin/env python3
"""Кадры гоблина для игры «Хибара»: строго сверху, морда на восток (+X), 1 единица = 1 клетка, D = 128.

Имена (на касту, префикс P — см. KIND):
  P_b0 … P_b7 — шаг по кругу, P_b8 — стойка (опора — центр поворота, точка (0, 0) модели);
  P_a0 … P_a5 — удар: замах, удар, возврат (кадры одного размера, опора та же).
Позы — скиннинг готовой геометрии gob_<каста>_geo.blend: бедро и колено на ногу, рука от плеча, корпус крутится;
у наездника — рысь волка (диагональные пары лап), хвост и голова волка, копьё вперёд.

Запуск:  GOB_CASTE=war python3 -I gob_sprites.py /tmp/spr/gob [--samples 24] [--draft]
Пишет PNG и sprites.json в папку (формат render_sprites.py), превью — /tmp/sprite_previews/gob_<каста>.png
"""
import argparse
import json
import math
import os
import re
import sys
import time

import numpy as np
from PIL import Image

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
SK = os.environ.get("HIB_SPRITES", "/root/.claude/skills/synced/02fb22f7-4aef-4a8f-884d-d170b84d4a65_478af045-23cd-4835-8628-6fa96c345ea7/blender-hibara/scripts")
sys.path.insert(0, SK)
sys.path.insert(0, HERE)
import render_sprites as RS  # noqa: E402
import goblin as G           # noqa: E402  (только настройки касты: кости, позы, масштаб)

CASTE = G.CASTE
KIND = dict(war="gob_war", gath="gob_gath", sling="gob_sling", guard="gob_guard", scout="gob_scout", shaman="gob_shaman",
            hunter="gob_hunter", rider="gob_rider", doped="gob_doped", torch="gob_torch", hob="hob", chief="gob_chief")
ATK = dict(war="club", hob="club", chief="club", torch="torch", gath="stab", scout="stab", hunter="stab", guard="spear",
           rider="lance", sling="sling", shaman="staff", doped="claws")
RIGHT = ("Club", "Knife", "Spear", "Needle", "Staff", "Bird", "SmallSkull", "SmallJaw", "SkullEye", "CKnife", "Torch", "Flame")
LEFT = ("Sling", "Shield", "Baton")
HAND = ("Finger", "GThumb", "Nail")
ARMACC = ("WrapA", "Bracer")
WOLF = ("Wolf", "Saddle", "Pad", "Girth", "Breast", "Harness", "Noseband", "Cheek", "BitRing", "Rein", "Bedroll", "RollStrap")
WHEAD = ("WolfHead", "WolfJaw", "WolfMouth", "WolfTooth", "WolfGum", "WolfNose", "WolfEye", "WolfPupil", "WolfLid", "WolfEar",
         "WolfRuff", "Noseband", "Cheek", "BitRing")
D = 128.0
SC = G.CFG.get("scale", 1.0)
RIDER = bool(G.CFG.get("rider"))


def sm(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def rotY(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rotZ(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def seg_dist(P, A, B):
    ab = B - A
    t = np.clip(((P - A) @ ab) / max(ab @ ab, 1e-12), 0, 1)
    return np.linalg.norm(P - (A + t[:, None] * ab), axis=1)


def vec(v):
    return np.array([v[0], v[1], v[2]], dtype=float)


# ---------------------------------------------------------------- кости касты (в координатах готовой модели)
def bones(scene):
    seat = vec(scene.get("seat_d", (0, 0, 0))) if RIDER else np.zeros(3)
    B = {"leg": {}, "arm": {}}
    for s in (1, -1):
        H = vec((G.LEG[0][0], s * G.LEG[0][1], G.LEG[0][2]))
        K = vec((G.LEG[1][0], s * G.LEG[1][1], G.LEG[1][2]))
        B["leg"][s] = (H * SC, K * SC)
        S, E, W = G.arm_pts(s)
        t = G.bend(S) - S
        S2, E2, W2 = S + t, E + t, W + t
        Hd = W2 + (W2 - E2).normalized() * 0.07
        B["arm"][s] = [(vec(p) + seat) * SC for p in (S2, E2, W2, Hd)]
    B["hipz"] = G.LEG[0][2] * SC
    B["kneez"] = G.LEG[1][2] * SC
    B["sy"] = abs(G.ARM[0][1]) * SC
    B["r"] = 0.03 * G.MUSC * SC
    if RIDER:
        F, ax = G.GRIP_F.get(-1, (None, None)) if G.GRIP_F else (None, None)
        B["spear_up"] = -vec(G.SPEAR_AX)
    return B


def classify(o):
    n = o.name
    if RIDER and n.startswith(WOLF):
        if n.startswith(WHEAD):
            return "whead"
        if n.startswith("WolfTail"):
            return "wtail"
        if n.startswith(("WolfBody", "WolfFur", "WolfToe", "WolfClaw")):
            return "wbody"
        return "wrigid"
    if n == "Body":
        return "body"
    if n.startswith(RIGHT):
        return "p-1"
    if n.startswith(LEFT):
        return "p1"
    if n.startswith(HAND):
        return "h"
    if n.startswith(ARMACC):
        return "acc"
    return "cloth"


# ---------------------------------------------------------------- позы
def walk_poses():
    out = []
    hold = {s: any(classify(o) == f"p{s}" for o in bpy.context.scene.objects) for s in (1, -1)}
    A_leg, K_leg, A_arm, A_tw = math.radians(24), math.radians(42), math.radians(22), math.radians(4)
    for i in range(8):
        f = 2 * math.pi * i / 8
        P = {"legs": {}, "arms": {}, "twist": A_tw * math.sin(f)}
        for s in (1, -1):
            ph = f + (0 if s == 1 else math.pi)
            P["legs"][s] = (A_leg * math.sin(ph), K_leg * max(0.0, math.cos(ph)))
            al = -A_arm * math.sin(ph) * (0.35 if hold[s] else 1.0)
            P["arms"][s] = (rotY(-al), np.zeros(3))
        out.append(P)
    out.append({"legs": {}, "arms": {}, "twist": 0.0})
    return out


def rider_walk_poses():
    out = []
    A, T = math.radians(30), math.radians(22)
    for i in range(8):
        f = 2 * math.pi * i / 8
        out.append({"wolf": {"F1": A * math.sin(f), "H-1": A * math.sin(f), "F-1": -A * math.sin(f), "H1": -A * math.sin(f),
                             "lift": f, "tail": T * math.sin(f + 1.2), "nod": math.radians(3) * math.sin(2 * f)},
                    "arms": {}, "twist": 0.0})
    out.append({"wolf": {}, "arms": {}, "twist": 0.0})
    return out


def attack_poses(B):
    kind = ATK[CASTE]
    d2r = math.radians
    seq = []
    if kind in ("club", "torch", "stab", "staff"):
        if kind == "club":
            be, tw, dx = [0, 130, 165, -30, -62, -20], [0, -.1, -.16, .12, .18, .05], [0] * 6
        elif kind == "torch":
            be, tw, dx = [0, -25, -45, 55, 85, 25], [0, -.08, -.12, .1, .14, .04], [0] * 6
        elif kind == "stab":
            be, tw, dx = [0, 20, 30, -55, -70, -20], [0, -.08, -.1, .14, .18, .05], [0, -.01, -.02, .04, .06, .02]
        else:
            be, tw, dx = [0, -15, -30, -40, -35, -15], [0, 0, .04, .08, .06, .02], [0] * 6
        ga = [0, 30, 70, 105, 95, 40] if kind == "staff" else [0] * 6
        for k in range(6):
            seq.append({"arms": {-1: (rotY(d2r(be[k])), np.array([dx[k] * SC, 0, 0])),
                                 1: (rotY(d2r(-be[k] * 0.15)), np.zeros(3))}, "twist": tw[k], "legs": {},
                        "prop": {-1: rotY(d2r(ga[k]))}})
    elif kind == "spear":
        be, ga = [0, -15, -35, -60, -65, -25], [0, 60, 110, 150, 155, 80]
        dx, sh = [0, -.02, -.03, .08, .12, .03], [0, -10, -20, -30, -30, -15]
        tw = [0, .04, .06, .1, .12, .04]
        for k in range(6):
            seq.append({"arms": {-1: (rotY(d2r(be[k])), np.array([dx[k] * SC, 0, 0])), 1: (rotY(d2r(sh[k])), np.zeros(3))},
                        "twist": tw[k], "legs": {}, "prop": {-1: rotY(d2r(ga[k]))}})
    elif kind == "sling":
        be, tw = [0, 60, 120, 150, -35, -10], [0, .06, .1, .1, -.14, -.04]
        for k in range(6):
            seq.append({"arms": {1: (rotY(d2r(be[k])), np.zeros(3)), -1: (rotY(d2r(-be[k] * 0.15)), np.zeros(3))},
                        "twist": tw[k], "legs": {}})
    elif kind == "claws":
        bR, bL, tw = [0, 40, -65, -35, 15, 0], [0, 15, 30, -70, -55, -10], [0, -.1, .14, -.06, -.12, 0]
        for k in range(6):
            seq.append({"arms": {-1: (rotY(d2r(bR[k])), np.zeros(3)), 1: (rotY(d2r(bL[k])), np.zeros(3))},
                        "twist": tw[k], "legs": {}})
    elif kind == "lance":
        u = B["spear_up"]
        dd, lunge = [0, -.05, -.07, .11, .15, .05], [0, 0, .01, .04, .05, .02]
        for k in range(6):
            dv = u * dd[k] * SC
            seq.append({"arms": {-1: (np.eye(3), dv), 1: (np.eye(3), dv)}, "twist": 0.0, "legs": {},
                        "wolf": {"head_dx": lunge[k] * SC, "nod": d2r(-6) * (lunge[k] / .05)}})
    return seq


# ---------------------------------------------------------------- скиннинг
class Skin:
    def __init__(self, scene, B):
        self.B = B
        self.items = []
        for o in scene.objects:
            if o.type != "MESH" or len(o.data.vertices) == 0:
                continue
            n = len(o.data.vertices)
            co = np.empty(n * 3)
            o.data.vertices.foreach_get("co", co)
            co = co.reshape(n, 3)
            M = np.array(o.matrix_world)
            P = co @ M[:3, :3].T + M[:3, 3]
            cat = classify(o)
            it = {"o": o, "M": M, "Mi": np.linalg.inv(M), "P": P, "cat": cat}
            self.weights(it)
            self.items.append(it)

    def weights(self, it):
        P, cat, B = it["P"], it["cat"], self.B
        z, y = P[:, 2], P[:, 1]
        n = len(P)
        it["wa"] = {1: np.zeros(n), -1: np.zeros(n)}
        it["wl"] = np.zeros(n)
        it["wt"] = sm(0.47 * SC, 0.62 * SC, z)
        if cat == "body":
            for s in (1, -1):
                ch = B["arm"][s]
                d = np.min([seg_dist(P, ch[i], ch[i + 1]) for i in range(3)], axis=0)
                w = sm(2.2 * B["r"], 1.3 * B["r"], d) * sm(0.72 * B["sy"], 0.95 * B["sy"], s * y)
                it["wa"][s] = w
        elif cat in ("p-1", "p1"):
            s = -1 if cat == "p-1" else 1
            it["wa"][s] = np.ones(n)
            it["wt"] = np.ones(n)
        elif cat in ("h", "acc"):
            s = 1 if P[:, 1].mean() > 0 else -1
            it["side"] = s
            it["wa"][s] = np.ones(n)
            it["wt"] = np.ones(n)
        if not RIDER and cat in ("body", "cloth"):
            wl = sm(B["hipz"] + 0.03 * SC, B["hipz"] - 0.045 * SC, z)
            it["wl"] = wl * (1 - np.clip(it["wa"][1] + it["wa"][-1], 0, 1))
            it["ws"] = sm(-0.035 * SC, 0.035 * SC, y)
            it["wk"] = sm(B["kneez"] + 0.035 * SC, B["kneez"] - 0.035 * SC, z)
        if RIDER:
            it["wt"] = np.zeros(n)
            if cat == "wbody":
                q = P / SC
                it["wleg"] = {}
                for key, x0, x1, xa, xb in (("F", 0.04, 0.09, 0.32, 0.27), ("H", -0.52, -0.47, -0.18, -0.23)):
                    wx = sm(x0, x1, q[:, 0]) * sm(xa, xb, q[:, 0]) * sm(0.48, 0.38, q[:, 2])
                    for s in (1, -1):
                        it["wleg"][key + str(s)] = wx * sm(0.0, 0.04, s * q[:, 1])
                it["wtail"] = sm(-0.47, -0.53, q[:, 0]) * sm(0.38, 0.45, q[:, 2])
                it["whead"] = sm(0.36, 0.42, q[:, 0]) * sm(0.55, 0.62, q[:, 2])

    def pose(self, P_):
        B = self.B
        out = []
        for it in self.items:
            P = it["P"].copy()
            cat = it["cat"]
            for s, R in P_.get("prop", {}).items():       # кисть с оружием поворачивается у кулака
                if cat == f"p{s}" or (cat == "h" and it.get("side") == s):
                    piv = B["arm"][s][3]
                    P = (P - piv) @ R.T + piv
            dP = np.zeros_like(P)
            # руки: поворот от плеча + сдвиг
            for s, (R, dv) in P_.get("arms", {}).items():
                w = it["wa"][s]
                if not w.any():
                    continue
                S0 = B["arm"][s][0]
                T = (P - S0) @ R.T + S0 + dv
                dP += w[:, None] * (T - P)
            # ноги: бедро и колено
            if P_.get("legs") and it["wl"].any():
                acc = np.zeros_like(P)
                for s in (1, -1):
                    th, ka = P_["legs"].get(s, (0.0, 0.0))
                    H, K = B["leg"][s]
                    Rh, Rk = rotY(-th), rotY(ka)
                    ph = (P - H) @ Rh.T + H
                    pk = ((K - H) + (P - K) @ Rk.T) @ Rh.T + H
                    T = ph * (1 - it["wk"][:, None]) + pk * it["wk"][:, None]
                    ws = it["ws"] if s == 1 else 1 - it["ws"]
                    acc += ws[:, None] * T
                dP += it["wl"][:, None] * (acc - P)
            P = P + dP
            tw = P_.get("twist", 0.0)
            if tw:
                Q = P @ rotZ(tw).T
                P = P + it["wt"][:, None] * (Q - P)
            wf = P_.get("wolf")
            if RIDER and wf and cat.startswith("w"):
                P = self.wolf(it, P, wf)
            out.append(P)
        return out

    def wolf(self, it, P, wf):
        cat = it["cat"]
        S = SC
        if cat == "wbody":
            dP = np.zeros_like(P)
            for key, piv in (("F", (0.17, 0.1, 0.5)), ("H", (-0.36, 0.1, 0.5))):
                for s in (1, -1):
                    k = key + str(s)
                    th = wf.get(k, 0.0)
                    if not th:
                        continue
                    pv = np.array([piv[0], s * piv[1], piv[2]]) * S
                    T = (P - pv) @ rotY(-th).T + pv
                    ph = wf["lift"] + (0 if (key == "F") == (s == 1) else math.pi)
                    T[:, 2] += 0.025 * S * max(0.0, math.cos(ph)) * sm(0.3 * S, 0.0, P[:, 2] - 0.0)
                    dP += it["wleg"][k][:, None] * (T - P)
            P = P + dP
            if wf.get("tail"):
                pv = np.array([-0.48, 0, 0.56]) * S
                T = (P - pv) @ rotZ(wf["tail"]).T + pv
                P = P + it["wtail"][:, None] * (T - P)
            if wf.get("nod") or wf.get("head_dx"):
                pv = np.array([0.4, 0, 0.66]) * S
                T = (P - pv) @ rotY(wf.get("nod", 0.0)).T + pv + np.array([wf.get("head_dx", 0.0), 0, 0])
                P = P + it["whead"][:, None] * (T - P)
        elif cat == "wtail" and wf.get("tail"):
            pv = np.array([-0.48, 0, 0.56]) * S
            P = (P - pv) @ rotZ(wf["tail"]).T + pv
        elif cat == "whead" and (wf.get("nod") or wf.get("head_dx")):
            pv = np.array([0.4, 0, 0.66]) * S
            P = (P - pv) @ rotY(wf.get("nod", 0.0)).T + pv + np.array([wf.get("head_dx", 0.0), 0, 0])
        return P

    def apply(self, Ps):
        for it, P in zip(self.items, Ps):
            Mi = it["Mi"]
            co = P @ Mi[:3, :3].T + Mi[:3, 3]
            it["o"].data.vertices.foreach_set("co", co.ravel())
            it["o"].data.update()


# ---------------------------------------------------------------- рендер
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--samples", type=int, default=24)
    ap.add_argument("--draft", action="store_true")
    ap.add_argument("--look", default="standard")
    ap.add_argument("--only", default="", help="b|a — только шаг или только удар")
    a = ap.parse_args()
    t0 = time.time()
    src = os.path.join(HERE, f"gob_{CASTE}_geo.blend")
    scene = RS.load_input(src)
    B = bones(scene)
    skin = Skin(scene, B)
    P0 = KIND[CASTE]
    groups = []
    if a.only in ("", "b"):
        groups.append(("b", rider_walk_poses() if RIDER else walk_poses()))
    if a.only in ("", "a"):
        groups.append(("a", attack_poses(B)))
    frames = [(f"{P0}_{g}{i}", g, p) for g, ps in groups for i, p in enumerate(ps)]
    posed = {}
    lo, hi = np.full(3, 1e9), np.full(3, -1e9)
    for name, g, p in frames:
        Ps = skin.pose(p)
        posed[name] = Ps
        allp = np.concatenate(Ps)
        lo, hi = np.minimum(lo, allp.min(0)), np.maximum(hi, allp.max(0))
    RS.stylize_materials("keep" if a.draft else "matte")
    RS.light_rig(scene, a.draft, RS.SUN_DEFAULT, a.look)
    RS.setup_render(scene, a.samples, a.draft)
    cam, rx, ry = RS.setup_camera(scene, Vector(lo), Vector(hi), "topdown", D)
    bpy.context.view_layer.update()                  # иначе камера ещё в нуле и опора уезжает
    u, v, _ = world_to_camera_view(scene, cam, Vector((0, 0, 0)))
    anc = (u * rx, (1 - v) * ry)
    print(f"[gobspr] {CASTE}: {len(frames)} frames, {rx}x{ry}px, model {hi[0]-lo[0]:.2f} x {hi[1]-lo[1]:.2f} cells", flush=True)
    tmp = f"/tmp/sprite_frames/{P0}"
    os.makedirs(tmp, exist_ok=True)
    os.makedirs(a.out, exist_ok=True)
    imgs = {}
    for name, g, p in frames:
        skin.apply(posed[name])
        fp = os.path.join(tmp, name + ".png")
        scene.render.filepath = fp
        bpy.ops.render.render(write_still=True)
        imgs[name] = np.asarray(Image.open(fp).convert("RGBA"))
    meta_path = os.path.join(a.out, "sprites.json")
    meta = {"D": D, "view": "topdown", "spr": {}}
    if os.path.exists(meta_path):
        meta = json.load(open(meta_path, encoding="utf-8"))
    for g, _ in groups:
        names = [n for n, gg, _ in frames if gg == g]
        bx = []
        for n in names:
            ys, xs = np.nonzero(imgs[n][..., 3] > 4)
            bx.append((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
        x0, y0 = max(0, min(b[0] for b in bx) - 2), max(0, min(b[1] for b in bx) - 2)
        x1, y1 = min(rx, max(b[2] for b in bx) + 2), min(ry, max(b[3] for b in bx) + 2)
        for n in names:
            im = imgs[n][y0:y1, x0:x1]
            Image.fromarray(np.ascontiguousarray(im), "RGBA").save(os.path.join(a.out, n + ".png"))
            meta["spr"][n] = [int(x1 - x0), int(y1 - y0), round(anc[0] - x0, 1), round(anc[1] - y0, 1)]
    json.dump(meta, open(meta_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    # превью: кадры на светлой земле, крестик — опора
    tiles = []
    for name, g, p in frames:
        im = Image.open(os.path.join(a.out, name + ".png"))
        w, h, ax, ay = meta["spr"][name]
        bg = Image.new("RGBA", (w, h), (214, 210, 192, 255))
        bg.alpha_composite(im)
        px = bg.load()
        for dd in range(-3, 4):
            for (x, y) in ((int(ax) + dd, int(ay)), (int(ax), int(ay) + dd)):
                if 0 <= x < w and 0 <= y < h:
                    px[x, y] = (220, 30, 30, 255)
        tiles.append(bg.resize((w * 2, h * 2), Image.NEAREST))
    W = sum(t.width for t in tiles) + 4 * len(tiles)
    H = max(t.height for t in tiles)
    sheet = Image.new("RGB", (W, H), (255, 255, 255))
    x = 0
    for t in tiles:
        sheet.paste(t.convert("RGB"), (x, 0))
        x += t.width + 4
    os.makedirs("/tmp/sprite_previews", exist_ok=True)
    sheet.save(f"/tmp/sprite_previews/{P0}.png")
    print(f"[gobspr] {CASTE} done in {time.time() - t0:.0f}s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
