"""Blender: dump every bone's world head/tail and world rotation per frame from an FBX clip, plus non-armature objects.
usage: blender -b --factory-startup -P dump_bones.py -- <fbx> <out.npz>"""
import bpy, sys
import numpy as np
argv = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=argv[0], use_anim=True)
print("OBJECTS", [(o.name, o.type) for o in bpy.data.objects])
arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
sc = bpy.context.scene
act = arm.animation_data.action if arm.animation_data else None
f0, f1 = (int(act.frame_range[0]), int(act.frame_range[1])) if act else (sc.frame_start, sc.frame_end)
print("RANGE", f0, f1, "fps", sc.render.fps, sc.render.fps_base)
names = [b.name for b in arm.pose.bones]
parents = [b.parent.name if b.parent else "" for b in arm.pose.bones]
H, T, Rm = [], [], []
for f in range(f0, f1 + 1):
    sc.frame_set(f)
    M = arm.matrix_world
    H.append([tuple(M @ b.head) for b in arm.pose.bones]); T.append([tuple(M @ b.tail) for b in arm.pose.bones])
    Rm.append([np.array((M @ b.matrix).to_3x3().normalized()) for b in arm.pose.bones])
others = {o.name: np.array([tuple(o.matrix_world.translation)]) for o in bpy.data.objects if o.type != "ARMATURE"}
np.savez_compressed(argv[1], names=np.array(names), parents=np.array(parents), head=np.array(H), tail=np.array(T), rot=np.array(Rm),
                    fps=sc.render.fps / sc.render.fps_base, frames=np.arange(f0, f1 + 1))
print("BONES", names)
