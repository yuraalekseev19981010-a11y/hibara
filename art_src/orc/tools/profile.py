"""Профиль силуэта: лист против модели (вид спереди/сбоку), в долях роста от подошвы. Модель: рендер ortho."""
import sys, numpy as np
from PIL import Image
REF="/home/claude/art_src/orc/ref"
def prof(mask, top, bot, cx, zs):
    out=[]
    for z in zs:
        y=int(round(bot-(bot-top)*z))
        r=np.where(mask[y])[0]
        out.append(((r.min()-cx)/(bot-top), (r.max()-cx)/(bot-top)) if len(r) else (0,0))
    return out
zs=[0.99,0.96,0.93,0.91,0.89,0.87,0.85,0.83,0.81,0.79,0.76,0.73,0.7,0.65,0.6,0.55,0.5,0.45,0.4,0.35,0.3,0.25,0.2,0.15,0.1,0.05,0.02]
import json
ours=sys.argv[1]
M=json.load(open(f"{ours}/meta.json"))
ppu=M["R"]/M["scale"]
for v in sys.argv[2].split(","):
    r=np.array(Image.open(f"{REF}/{v}.png").convert("L"))<238
    ys=np.where(r.any(1))[0]; rb=ys.max(); rt=rb-815
    # верх черепа на листе: по замеру 1.0 = макушка без волос; волосы выше — берём top как 1.0 приблизительно
    o=np.array(Image.open(f"{ours}/{v}.png"))[:,:,3]>20
    ob=M["R"]/2+M["ZC"]*ppu; ot=ob-M["S"]*ppu
    def cxof(m,t,b):
        if v=="side":
            band=m[int(b-(b-t)*0.15):int(b-(b-t)*0.10)].any(0)
        else:
            band=m[int(t+(b-t)*0.035):int(t+(b-t)*0.05)].any(0)
        x=np.where(band)[0]; return (x.min()+x.max())/2
    pr=prof(r,rt,rb,cxof(r,rt,rb),zs); po=prof(o,ot,ob,cxof(o,ot,ob),zs)
    print(v, "ref h px",rb-rt,"ours",ob-ot)
    for z,a,b in zip(zs,pr,po):
        print("  z %.3f  ref %+.3f %+.3f   ours %+.3f %+.3f   d %+.3f %+.3f"%(z,a[0],a[1],b[0],b[1],b[0]-a[0],b[1]-a[1]))
