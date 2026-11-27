"""Convert Studio33 (3ds Max Biped) FBX clips to hoopsim 29-joint world tracks.

    blender -b --factory-startup -P tools/studio33_to_joints.py -- <fbx_dir> <out_dir>

Writes <out_dir>/<clip>.npz: joints [T,29,3] (metres, z up, Biped scale), fps, height (standing height, m).
Face points and heels, which Biped lacks, use the same offsets as hoopsim.core.skeleton.assemble().
"""
import bpy, sys, os, json
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
src, dst = argv[0], argv[1]
os.makedirs(dst, exist_ok=True)

JOINTS = [
    "pelvis", "spine", "chest", "neck", "head", "head_top", "nose",
    "l_eye", "r_eye", "l_ear", "r_ear",
    "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist", "l_hand", "r_hand",
    "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle", "l_heel", "r_heel", "l_toe", "r_toe",
]
J = {n: i for i, n in enumerate(JOINTS)}
B = "Bip001 "


def unit(v):
    return v / max(np.linalg.norm(v), 1e-9)


summary = {}
for fn in sorted(os.listdir(src)):
    if not fn.lower().endswith(".fbx"):
        continue
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=os.path.join(src, fn), use_anim=True)
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    pb, M = arm.pose.bones, arm.matrix_world
    names = {b.name for b in arm.data.bones}
    sc = bpy.context.scene

    def head(b): return np.array(M @ pb[B + b].head)
    def tail(b): return np.array(M @ pb[B + b].tail)
    def axes(b):
        R = np.array((M @ pb[B + b].matrix).to_3x3().normalized())
        return R  # columns = bone local x, y, z in world

    # rest-pose height and local-axis choices
    arm.data.pose_position = "REST"
    sc.frame_set(sc.frame_start)
    bpy.context.view_layer.update()
    top = tail("Head")
    # Biped rest pose is crouched: measure standing height along the chain, matching
    # hoopsim Body ratios (ankle_h + thigh + shank + pelvis->neck + neck->head_top = 0.995 H).
    mid_hip = 0.5 * (head("L Thigh") + head("R Thigh"))
    chain = (head("L Foot")[2] - float(min(tail("L Toe0")[2], tail("R Toe0")[2]))
             + np.linalg.norm(head("L Calf") - head("L Thigh")) + np.linalg.norm(head("L Foot") - head("L Calf"))
             + np.linalg.norm(head("Neck") - mid_hip) + np.linalg.norm(top - head("Neck")))
    H = float(chain / 0.995)
    left_w = unit(head("L UpperArm") - head("R UpperArm"))
    up_w = np.array([0.0, 0.0, 1.0])

    def pick(b, ref):
        R = axes(b)
        dots = R.T @ ref
        i = int(np.argmax(np.abs(dots)))
        return i, float(np.sign(dots[i]))

    head_left = pick("Head", left_w)
    foot_up = {s: pick(f"{s} Foot", up_w) for s in "LR"}
    toe_tip = {s: (f"{s} Toe0Nub" if B + f"{s} Toe0Nub" in names else None) for s in "LR"}
    rest_ankle_h = float(head("L Foot")[2])
    arm.data.pose_position = "POSE"

    act = arm.animation_data.action
    f0, f1 = map(int, act.frame_range)
    T = f1 - f0 + 1
    out = np.zeros((T, 29, 3))
    for k, f in enumerate(range(f0, f1 + 1)):
        sc.frame_set(f)
        o = out[k]
        lh, rh = head("L Thigh"), head("R Thigh")
        o[J["l_hip"]], o[J["r_hip"]] = lh, rh
        o[J["pelvis"]] = 0.5 * (lh + rh)
        o[J["spine"]] = head("Spine1")
        o[J["chest"]] = head("Spine2")
        o[J["neck"]] = head("Neck")
        hb, ht = head("Head"), tail("Head")
        hu = unit(ht - hb)
        i, s = head_left
        hl = unit(axes("Head")[:, i] * s)
        hl = unit(hl - hu * (hl @ hu))
        hf = np.cross(hl, hu)
        o[J["head_top"]] = ht
        hd = o[J["neck"]] + (ht - o[J["neck"]]) * (0.080 / 0.145) + hf * 0.01 * H
        o[J["head"]] = hd
        o[J["nose"]] = hd + hf * (0.058 * H) - hu * (0.008 * H)
        eb = hd + hf * (0.045 * H) + hu * (0.012 * H)
        o[J["l_eye"]], o[J["r_eye"]] = eb + hl * 0.018 * H, eb - hl * 0.018 * H
        ea = hd - hf * (0.005 * H)
        o[J["l_ear"]], o[J["r_ear"]] = ea + hl * 0.040 * H, ea - hl * 0.040 * H
        for s, sd in (("L", "l"), ("R", "r")):
            o[J[sd + "_shoulder"]] = head(f"{s} UpperArm")
            o[J[sd + "_elbow"]] = head(f"{s} Forearm")
            o[J[sd + "_wrist"]] = head(f"{s} Hand")
            o[J[sd + "_hand"]] = head(f"{s} Finger2") if B + f"{s} Finger2" in names else tail(f"{s} Hand")
            o[J[sd + "_hip"]] = head(f"{s} Thigh")
            o[J[sd + "_knee"]] = head(f"{s} Calf")
            ank = head(f"{s} Foot")
            o[J[sd + "_ankle"]] = ank
            toe = head(toe_tip[s]) if toe_tip[s] else tail(f"{s} Toe0")
            o[J[sd + "_toe"]] = toe
            i, sg = foot_up[s]
            fu = unit(axes(f"{s} Foot")[:, i] * sg)
            ff = toe - ank
            ff = unit(ff - fu * (ff @ fu))
            o[J[sd + "_heel"]] = ank - ff * (0.030 * H) - fu * (0.85 * rest_ankle_h)
    name = os.path.splitext(fn)[0]
    np.savez_compressed(os.path.join(dst, name + ".npz"), joints=out.astype(np.float32),
                        fps=sc.render.fps, height=H, source=fn)
    summary[name] = dict(frames=T, height=round(H, 3), fps=sc.render.fps,
                         toe_nub=bool(toe_tip["L"]), ankle_h=round(rest_ankle_h, 3))
print("B2J_JSON", json.dumps(summary))
