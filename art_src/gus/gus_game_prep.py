"""<kind>_full.blend -> <kind>_game.blend (+ <kind>_game_open.blend):
adds a Neck empty on the Head bone (pivot of the head sprite), sets frame 0;
the _open copy has the jaws statically opened (as at the peak of the bite)."""
import math
import os
import sys
import bpy
from mathutils import Matrix

HERE = os.path.dirname(os.path.abspath(__file__))
v = os.environ.get("GUS_VARIANT", "gus")
for opened in (False, True):
    bpy.ops.wm.open_mainfile(filepath=os.path.join(HERE, f"{v}_full.blend"), load_ui=False, use_scripts=False)
    arm = bpy.data.objects["GusRig"]
    hb = arm.data.bones["Head"]
    neck = bpy.data.objects.new("Neck", None)
    bpy.context.scene.collection.objects.link(neck)
    neck.parent = arm
    neck.parent_type = "BONE"
    neck.parent_bone = "Head"
    bpy.context.scene.frame_set(0)
    bpy.context.view_layer.update()
    neck.matrix_world = arm.matrix_world @ Matrix.Translation(hb.head_local)
    if opened:
        for piv in [o for o in bpy.data.objects if o.name.startswith("JawPivot")]:
            s = 1 if piv.name.endswith("1") and not piv.name.endswith("-1") else -1
            if piv.animation_data:
                piv.animation_data.action = None
            piv.rotation_euler.z += s * math.radians(28)
    bpy.context.scene.frame_set(0)
    out = os.path.join(HERE, f"{v}_game{'_open' if opened else ''}.blend")
    bpy.ops.wm.save_as_mainfile(filepath=out)
    print("[prep]", os.path.basename(out), "neck at", tuple(round(c, 3) for c in hb.head_local))
