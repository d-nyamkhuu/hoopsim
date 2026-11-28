"""Blender: build a clip's people and export, per player, every bone's rest matrix_local / length / parent and its
posed armature-space matrix (pose_bone.matrix, includes scale) at the given frames.
usage: blender -b -P export_bones.py -- <clip_dir> <out.npz> <frame> [<frame> ...]   (0-based sim indices)"""
import sys
import numpy as np
import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
sys.path.insert(0, ".")
if len(argv) > 3 and argv[-1].endswith(".py"):  # alternative rig_pose implementation (e.g. the committed one)
    import importlib.util
    spec = importlib.util.spec_from_file_location("hoopsim.render.rig_pose", argv[-1])
    mod = importlib.util.module_from_spec(spec); sys.modules["hoopsim.render.rig_pose"] = mod; spec.loader.exec_module(mod)
    argv = argv[:-1]
clip, out, frames = argv[0], argv[1], [int(x) for x in argv[2:]]
from hoopsim.render.blender_main import RenderContext, build_people, setup_render  # noqa: E402

ctx = RenderContext.from_argv(["x", "--", clip, "--stage", "rgb"])
bpy.ops.wm.read_factory_settings(use_empty=True)
setup_render(ctx)
col = bpy.data.collections.new("people")
bpy.context.scene.collection.children.link(col)
people = build_people(ctx, col)
res = {}
arms = []
for person in people:
    pid = person["pid"]
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE" and o.name == f"p{pid}_rig")
    arms.append((pid, arm))
    bones = list(arm.data.bones)
    res[f"p{pid}_names"] = np.array([b.name for b in bones])
    res[f"p{pid}_parents"] = np.array([b.parent.name if b.parent else "" for b in bones])
    res[f"p{pid}_rest"] = np.array([np.array(b.matrix_local) for b in bones])
    res[f"p{pid}_len"] = np.array([b.length for b in bones])
    res[f"p{pid}_mw"] = np.array(arm.matrix_world)
for f in frames:
    bpy.context.scene.frame_set(f + 1)
    for pid, arm in arms:
        res[f"p{pid}_f{f}"] = np.array([np.array(pb.matrix) for pb in arm.pose.bones])
np.savez_compressed(out, frames=np.array(frames), pids=np.array([p for p, _ in arms]), **res)
print("exported", len(arms), "rigs", len(frames), "frames")
