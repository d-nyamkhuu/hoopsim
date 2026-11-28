import bpy, sys, os, json

argv = sys.argv[sys.argv.index("--") + 1:]
src, out = argv[0], argv[1]
clip = argv[2] if len(argv) > 2 else "gen_1205_DunkRA.fbx"

bpy.ops.wm.read_factory_settings(use_empty=True)
info = {}

# 1) clip: inspect empties and bones
bpy.ops.import_scene.fbx(filepath=os.path.join(src, clip), use_anim=True)
clip_objs = set(bpy.data.objects)
clip_arm = next(o for o in clip_objs if o.type == "ARMATURE")
info["clip_empties"] = [(o.name, o.parent.name if o.parent else None,
                         bool(o.animation_data and o.animation_data.action)) for o in clip_objs if o.type == "EMPTY"]
info["clip_mesh"] = [o.name for o in clip_objs if o.type == "MESH"]
clip_bones = {b.name for b in clip_arm.data.bones}
clip_action = clip_arm.animation_data.action
f0, f1 = map(int, clip_action.frame_range)

# 2) player model
bpy.ops.import_scene.fbx(filepath=os.path.join(src, "player.fbx"), use_anim=False)
player_objs = set(bpy.data.objects) - clip_objs
p_arm = next(o for o in player_objs if o.type == "ARMATURE")
p_bones = {b.name for b in p_arm.data.bones}
info["bones_only_in_player"] = sorted(p_bones - clip_bones)
info["bones_only_in_clip"] = sorted(clip_bones - p_bones)
info["player_meshes"] = [o.name for o in player_objs if o.type == "MESH"]

# 3) assign clip action to player armature (same rig -> direct assignment)
p_arm.animation_data_create()
p_arm.animation_data.action = clip_action
try:
    slot = clip_arm.animation_data.action_slot
    if slot is not None:
        p_arm.animation_data.action_slot = slot
except AttributeError:
    pass

# delete clip objects entirely (action survives: player armature uses it)
for o in list(clip_objs):
    bpy.data.objects.remove(o, do_unlink=True)
dg = bpy.context.evaluated_depsgraph_get()
def mesh_facts():
    out = []
    for o in bpy.data.objects:
        if o.type != "MESH": continue
        mods = [m.object.name for m in o.modifiers if m.type == "ARMATURE" and m.object]
        out.append({"name": o.name, "hide_render": o.hide_render, "dims": [round(v,3) for v in o.dimensions], "armature_mod": mods})
    return out
info["meshes_after_delete"] = mesh_facts()
def skin_v(f):
    bpy.context.scene.frame_set(f)
    dg = bpy.context.evaluated_depsgraph_get()
    ob = bpy.data.objects["skin"].evaluated_get(dg)
    me = ob.to_mesh()
    vs = [tuple(round(c,3) for c in (ob.matrix_world @ me.vertices[i].co)) for i in (0, len(me.vertices)//2)]
    ob.to_mesh_clear()
    return vs
info["skin_verts_f0"] = skin_v(f0)
info["skin_verts_mid"] = skin_v((f0+f1)//2)

# 4) render 4 frames with workbench
sc = bpy.context.scene
sc.render.engine = "BLENDER_WORKBENCH"
sc.render.resolution_x, sc.render.resolution_y = 480, 480
sc.display.shading.light = "STUDIO"
sc.display.shading.color_type = "RANDOM"
sc.world = bpy.data.worlds.new("w") if not sc.world else sc.world

cam_data = bpy.data.cameras.new("cam")
cam = bpy.data.objects.new("cam", cam_data)
sc.collection.objects.link(cam)
sc.camera = cam
import mathutils
# floor
bpy.ops.mesh.primitive_plane_add(size=12)

frames = [f0, f0 + (f1 - f0) // 3, f0 + 2 * (f1 - f0) // 3, f1]
pelvis = p_arm.pose.bones["Bip001 Pelvis"]
info["frames"] = frames
for i, f in enumerate(frames):
    sc.frame_set(f)
    target = (p_arm.matrix_world @ pelvis.matrix).translation
    cam.location = target + mathutils.Vector((4.5, -4.5, 0.6))
    d = target - cam.location
    cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    sc.render.filepath = os.path.join(out, f"frame_{i}_{f:03d}.png")
    bpy.ops.render.render(write_still=True)

print("TRANSFER_JSON", json.dumps(info))
