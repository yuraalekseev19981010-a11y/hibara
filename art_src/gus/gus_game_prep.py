"""gus_full.blend -> gus_game.blend: adds a Neck empty on the Head bone (pivot of the head sprite)."""
import bpy
from mathutils import Matrix
bpy.ops.wm.open_mainfile(filepath="/home/claude/art_src/gus_full.blend", load_ui=False, use_scripts=False)
arm = bpy.data.objects["GusRig"]
hb = arm.data.bones["Head"]
neck = bpy.data.objects.new("Neck", None)
bpy.context.scene.collection.objects.link(neck)
neck.location = hb.head_local.copy()
mw = neck.matrix_world.copy()
neck.parent = arm
neck.parent_type = "BONE"
neck.parent_bone = "Head"
bpy.context.view_layer.update()
neck.matrix_world = Matrix.Translation(hb.head_local)
bpy.ops.wm.save_as_mainfile(filepath="/home/claude/art_src/gus_game.blend")
print("[prep] neck at", tuple(round(v, 3) for v in hb.head_local))
