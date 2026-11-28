"""Blender: build a clip's people and export, per player, the body mesh rest coords, posed (evaluated) coords at the
given frames, the vertex weights of trunk bones and each vertex's dominant bone (`p<pid>_dom`, indexing
`p<pid>_bones`; -1 = unweighted) and the armature's posed bone heads / tails (`p<pid>_bonepos_f<frame>` [bone, 2, 3],
bone names in `p<pid>_posebones`; armature-space rotations in `p<pid>_bonemat_f<frame>`; vertex normals `p<pid>_n<frame>`). usage:
blender -b -P export_bodies.py -- <clip_dir> <out.npz> <frame> [<frame> ...]   (frames are 0-based sim indices)"""
import sys
import numpy as np
import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
clip, out, frames = argv[0], argv[1], [int(x) for x in argv[2:]]
sys.path.insert(0, ".")
from hoopsim.render.blender_main import RenderContext, build_people, setup_render  # noqa: E402

ctx = RenderContext.from_argv(["x", "--", clip, "--stage", "rgb"])
bpy.ops.wm.read_factory_settings(use_empty=True)
setup_render(ctx)
col = bpy.data.collections.new("people")
bpy.context.scene.collection.children.link(col)
people = build_people(ctx, col)
GROUPS = ("pelvis", "spine_01", "spine_02", "spine_03", "thigh_l", "thigh_r")
res = {}
for person in people:
    pid = person["pid"]
    body = person["objs"][0]
    me = body.data
    rest = np.array([v.co[:] for v in me.vertices])
    W = np.zeros((len(rest), len(GROUPS)))
    gi = {g.index: GROUPS.index(g.name) for g in body.vertex_groups if g.name in GROUPS}
    for v in me.vertices:
        for g in v.groups:
            if g.group in gi:
                W[v.index, gi[g.group]] = g.weight
    res[f"p{pid}_rest"], res[f"p{pid}_w"] = rest, W
    dom, best = np.full(len(rest), -1), np.zeros(len(rest))
    for v in me.vertices:
        for g in v.groups:
            if g.weight > best[v.index]:
                dom[v.index], best[v.index] = g.group, g.weight
    res[f"p{pid}_dom"], res[f"p{pid}_bones"] = dom, np.array([g.name for g in body.vertex_groups])
    arm = body.find_armature()
    if arm is not None:
        res[f"p{pid}_posebones"] = np.array([pb.name for pb in arm.pose.bones])
    res[f"p{pid}_name"] = np.array(body.name)
for f in frames:
    bpy.context.scene.frame_set(f + 1)
    dg = bpy.context.evaluated_depsgraph_get()
    for person in people:
        pid = person["pid"]
        body = person["objs"][0]
        ev = body.evaluated_get(dg)
        m = ev.to_mesh()
        mw = np.array(body.matrix_world)
        co = np.array([v.co[:] for v in m.vertices])
        res[f"p{pid}_f{f}"] = co @ mw[:3, :3].T + mw[:3, 3]
        nr = np.array([v.normal[:] for v in m.vertices]) @ np.linalg.inv(mw[:3, :3])
        res[f"p{pid}_n{f}"] = (nr / np.maximum(np.linalg.norm(nr, axis=1, keepdims=True), 1e-9)).astype(np.float32)
        ev.to_mesh_clear()
        arm = body.find_armature()
        if arm is not None:
            aw = np.array(arm.matrix_world)
            ht = np.array([[pb.head[:], pb.tail[:]] for pb in arm.pose.bones])
            res[f"p{pid}_bonepos_f{f}"] = ht @ aw[:3, :3].T + aw[:3, 3]
            res[f"p{pid}_bonemat_f{f}"] = np.array([np.array(pb.matrix)[:3, :3] for pb in arm.pose.bones])
np.savez_compressed(out, groups=np.array(GROUPS), frames=np.array(frames), **res)
print("exported", len(people), "people", frames)
