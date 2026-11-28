import bpy, sys, os, json

argv = sys.argv[sys.argv.index("--") + 1:]
src_dir = argv[0]
results = {}

for fn in sorted(os.listdir(src_dir)):
    if not fn.lower().endswith(".fbx"):
        continue
    bpy.ops.wm.read_factory_settings(use_empty=True)
    r = {"file": fn}
    try:
        bpy.ops.import_scene.fbx(filepath=os.path.join(src_dir, fn), use_anim=True)
        r["ok"] = True
    except Exception as e:
        r["ok"] = False
        r["error"] = str(e)[:300]
        results[fn] = r
        continue
    objs = list(bpy.data.objects)
    r["objects"] = {t: sum(1 for o in objs if o.type == t) for t in {o.type for o in objs}}
    arms = [o for o in objs if o.type == "ARMATURE"]
    if arms:
        a = arms[0]
        r["armature"] = a.name
        r["bones"] = len(a.data.bones)
        r["bone_sample"] = [b.name for b in a.data.bones][:12]
        r["root_bones"] = [b.name for b in a.data.bones if b.parent is None]
    meshes = [o for o in objs if o.type == "MESH"]
    r["verts"] = sum(len(m.data.vertices) for m in meshes)
    r["materials"] = [m.name for m in bpy.data.materials][:8]
    r["images"] = [i.name for i in bpy.data.images][:8]
    acts = []
    for act in bpy.data.actions:
        fr = act.frame_range
        n_curves = 0
        try:
            n_curves = len(act.fcurves)
        except AttributeError:
            # Blender 4.4+ layered actions
            for layer in act.layers:
                for strip in layer.strips:
                    for cb in strip.channelbags:
                        n_curves += len(cb.fcurves)
        acts.append({"name": act.name, "frames": [round(fr[0], 1), round(fr[1], 1)], "fcurves": n_curves})
    r["actions"] = acts
    r["fps"] = bpy.context.scene.render.fps
    # root motion check: armature object or root bone translation range
    if arms and bpy.data.actions:
        a = arms[0]
        sc = bpy.context.scene
        f0, f1 = int(bpy.data.actions[0].frame_range[0]), int(bpy.data.actions[0].frame_range[1])
        def wpos(f):
            sc.frame_set(f)
            pb = a.pose.bones[r["root_bones"][0]]
            return list((a.matrix_world @ pb.matrix).translation)
        p0, p1 = wpos(f0), wpos(f1)
        r["root_world_start"] = [round(v, 3) for v in p0]
        r["root_world_end"] = [round(v, 3) for v in p1]
    results[fn] = r

print("PROBE_JSON_BEGIN")
print(json.dumps(results, indent=1))
print("PROBE_JSON_END")
