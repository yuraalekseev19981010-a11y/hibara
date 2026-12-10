"""Лист сверки: сверху мастер-лист ChatGPT, снизу 3D (Cycles). python3 orc_sheet.py <renders> <heads> <out>"""
import os, sys, numpy as np
from PIL import Image, ImageDraw, ImageFont
REF = "/home/claude/art_src/orc/ref"
R, HD, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
CH = 760
font = None
for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans.ttf"):
    try:
        font = ImageFont.truetype(f, 30); break
    except Exception:
        pass
def trim(im, pad=12):
    a = np.array(im.convert("RGBA"))
    if im.mode == "RGBA":
        m = a[:, :, 3] > 160
    else:
        m = np.array(im.convert("L")) < 240
    ys, xs = np.where(m.any(1))[0], np.where(m.any(0))[0]
    return im.crop((max(0, xs.min() - pad), max(0, ys.min() - pad), xs.max() + pad, ys.max() + pad))
def flat(im):
    if im.mode != "RGBA":
        return im.convert("RGB")
    bg = Image.new("RGB", im.size, (246, 244, 240)); bg.paste(im, (0, 0), im); return bg
def fit(im, h):
    s = h / im.height
    return im.resize((max(1, int(im.width * s)), h), Image.LANCZOS)
cols = [("спереди", "front.png", f"{R}/front.png"), ("сбоку", "side.png", f"{R}/side.png"), ("сзади", "back.png", f"{R}/back.png"),
        ("3/4", "tq.png", os.environ.get("TQ", f"{R}/tq.png")), ("голова", "head.png", os.environ.get("HEAD", f"{HD}/tql.png"))]
ref_imgs, our_imgs = [], []
def vtrim(im, b=8):
    im = im.convert("RGB")
    im = im.crop((b, b, im.width - b, im.height - b))
    m = np.array(im.convert("L")) < 235
    ys = np.where(m.any(1))[0]
    return im.crop((0, max(0, ys.min() - 10), im.width, min(im.height, ys.max() + 10)))
for name, rf, of in cols:
    r = vtrim(Image.open(f"{REF}/{rf}"))
    o = Image.open(of)
    if name in ("спереди", "сбоку", "сзади"):
        ref_imgs.append(fit(flat(r), CH)); our_imgs.append(fit(flat(trim(o)), CH))
    else:
        ref_imgs.append(fit(flat(trim(r)), CH)); our_imgs.append(fit(flat(trim(o)), CH))
W = [max(a.width, b.width) for a, b in zip(ref_imgs, our_imgs)]
gap, top = 30, 60
sheet = Image.new("RGB", (sum(W) + gap * (len(W) + 1) + 140, top + CH * 2 + gap * 3), "white")
d = ImageDraw.Draw(sheet)
d.text((20, top + CH // 2), "лист", fill=(90, 90, 90), font=font)
d.text((20, top + CH + gap + CH // 2), "3D", fill=(90, 90, 90), font=font)
x = 140 + gap
for (name, _, _), w, a, b in zip(cols, W, ref_imgs, our_imgs):
    d.text((x + w // 2 - 40, 15), name, fill=(60, 60, 60), font=font)
    sheet.paste(a, (x + (w - a.width) // 2, top))
    sheet.paste(b, (x + (w - b.width) // 2, top + CH + gap))
    x += w + gap
sheet.save(OUT)
print(sheet.size)
