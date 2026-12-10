"""Лист (серым) и модель рядом + наложение контура, масштаб по высоте фигуры."""
import sys
import numpy as np
from PIL import Image, ImageFilter
ours, out = sys.argv[1], sys.argv[2]
REF = "/home/claude/art_src/orc/ref"
rows = []
for v in ("front", "side", "back"):
    o = Image.open(f"{ours}/{v}.png").convert("RGBA")
    a = np.array(o)[:, :, 3] > 20
    ys = np.where(a.any(1))[0]; xs = np.where(a.any(0))[0]
    top, bot = ys.min(), ys.max()
    # центр по ногам/тазу: середина ширины на уровне 75 % роста
    band = a[int(top + (bot - top) * 0.18):int(top + (bot - top) * 0.34)].any(0)
    rx = np.where(band)[0]; ocx = (rx.min() + rx.max()) / 2
    r = Image.open(f"{REF}/{v}.png").convert("RGB")
    rm = np.array(r.convert("L")) < 238
    rys = np.where(rm.any(1))[0]; rtop, rbot = rys.min(), rys.max()
    band = rm[int(rtop + (rbot - rtop) * 0.18):int(rtop + (rbot - rtop) * 0.34)].any(0)
    rrx = np.where(band)[0]; rcx = (rrx.min() + rrx.max()) / 2
    s = (bot - top) / (rbot - rtop)
    rr = r.resize((int(r.width * s), int(r.height * s)))
    canvas = Image.new("RGB", o.size, "white")
    canvas.paste(rr, (int(ocx - rcx * s), int(top - rtop * s)))
    edge = Image.fromarray((a * 255).astype(np.uint8)).filter(ImageFilter.FIND_EDGES).filter(ImageFilter.MaxFilter(3))
    ov = canvas.copy()
    ov.paste(Image.new("RGB", o.size, (230, 20, 20)), (0, 0), Image.fromarray((a * 70).astype(np.uint8)))
    ov.paste(Image.new("RGB", o.size, (160, 0, 0)), (0, 0), edge)
    bg = Image.new("RGB", o.size, "white"); bg.paste(o, (0, 0), o)
    rows.append((canvas, bg, ov))
W, H = rows[0][0].size
sheet = Image.new("RGB", (W * 3, H * 2), "white")
for i, (cv, bg, ov) in enumerate(rows):
    sheet.paste(cv, (i * W, 0)); sheet.paste(bg, (i * W, H))
sheet.save(out + "_pairs.png")
ovs = Image.new("RGB", (W * 3, H), "white")
for i, (cv, bg, ov) in enumerate(rows):
    ovs.paste(ov, (i * W, 0))
ovs.save(out + "_overlay.png")
