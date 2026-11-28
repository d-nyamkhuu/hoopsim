"""Per clip: duration, pelvis travel/speed, net heading turn, first-vs-last pose difference."""
import bpy, sys, os, json, math
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
src = argv[0]
KEYB = ["Bip001 Head", "Bip001 L Hand", "Bip001 R Hand", "Bip001 L Foot", "Bip001 R Foot",
        "Bip001 L Forearm", "Bip001 R Forearm", "Bip001 L Calf", "Bip001 R Calf"]
out = {}
for fn in sorted(os.listdir(src)):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=os.path.join(src, fn), use_anim=True)
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    act = arm.animation_data.action
    f0, f1 = map(int, act.frame_range)
    sc = bpy.context.scene
    P, H, K = [], [], []
    for f in range(f0, f1 + 1):
        sc.frame_set(f)
        M = arm.matrix_world
        pel = M @ arm.pose.bones["Bip001 Pelvis"].matrix
        P.append(list(pel.translation))
        l = (M @ arm.pose.bones["Bip001 L Thigh"].head)
        r = (M @ arm.pose.bones["Bip001 R Thigh"].head)
        side = np.array(l - r)[:2]
        H.append(math.atan2(side[1], side[0]))
        root = np.array(pel.translation)
        K.append([list(np.array(M @ arm.pose.bones[b].head) - root) for b in KEYB])
    P, K = np.array(P), np.array(K)
    hdg = np.unwrap(np.array(H))
    n = len(P)
    disp = P[-1, :2] - P[0, :2]
    dur = (n - 1) / sc.render.fps
    # rotate last pose into first frame's heading to compare shape independent of turning
    dth = hdg[-1] - hdg[0]
    c, s = math.cos(-dth), math.sin(-dth)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    loop_err = float(np.mean(np.linalg.norm(K[0] - K[-1] @ R.T, axis=1)))
    out[fn] = dict(frames=n, dur=round(dur, 2), travel=round(float(np.linalg.norm(disp)), 2),
                   speed=round(float(np.linalg.norm(disp)) / max(dur, 1e-6), 2),
                   path=round(float(np.sum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1))), 2),
                   turn_deg=round(math.degrees(dth)), z_range=round(float(P[:, 2].max() - P[:, 2].min()), 2),
                   loop_err_m=round(loop_err, 3))
print("LOCO_JSON", json.dumps(out))
