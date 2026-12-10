"""Лист сверки партии каст: в каждой строке — вырезка из линейки, 3D спереди и 3D 3/4.
python3 orc_batch_sheet.py <lineup.png> <out.png> caste:x0:x1:renderdir ..."""
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
LIN, OUT = sys.argv[1], sys.argv[2]
rows = [a.split(":") for a in sys.argv[3:]]
font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 30)
RH = 640
BG = (246, 244, 240)


def flat(p):
    im = Image.open(p).convert("RGBA")
    a = np.array(im)[:, :, 3] > 160
    ys, xs = np.where(a.any(1))[0], np.where(a.any(0))[0]
    im = im.crop((max(0, xs.min() - 15), max(0, ys.min() - 15), min(im.width, xs.max() + 15), min(im.height, ys.max() + 15)))
    bg = Image.new("RGB", im.size, BG)
    bg.paste(im, (0, 0), im)
    return bg


def fit(im, h):
    return im.resize((max(1, int(im.width * h / im.height)), h), Image.LANCZOS)


lin = Image.open(LIN).convert("RGB")
blocks = []
for name, x0, x1, rd in rows:
    import os
    ref = fit(lin.crop((int(x0), int(os.environ.get("Y0", 170)), int(x1), int(os.environ.get("Y1", 905)))), RH)
    fr = fit(flat(f"{rd}/front.png"), RH)
    tq = fit(flat(f"{rd}/tql.png"), RH)
    w = 300 + ref.width + fr.width + tq.width + 80
    b = Image.new("RGB", (w, RH + 20), "white")
    d = ImageDraw.Draw(b)
    d.text((20, RH // 2 - 20), name, fill=(50, 50, 50), font=font)
    x = 300
    for im in (ref, fr, tq):
        b.paste(im, (x, 10))
        x += im.width + 40
    blocks.append(b)
W = max(b.width for b in blocks)
sheet = Image.new("RGB", (W, sum(b.height for b in blocks) + 20), "white")
y = 10
for b in blocks:
    sheet.paste(b, (0, y))
    y += b.height
sheet.save(OUT)
print(sheet.size)
