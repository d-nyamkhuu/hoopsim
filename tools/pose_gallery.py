"""Pose gallery: every animator action on the real skinned body, as one contact sheet.

  1) python tools/pose_gallery.py prep <template_clip> <out_dir> [person_index]
        builds <out_dir>/clip (scene.json + gt.npz with ONE person running through all actions, standing /
        walking / running / sliding / backpedalling first) and <out_dir>/frames.json (which frames to shoot)
  2) blender -b --factory-startup -P tools/pose_gallery.py -- render <out_dir>
        Workbench stills of those frames (front-3/4 and side) -> <out_dir>/shots/*.png
  3) python tools/pose_gallery.py sheet <out_dir>      -> <out_dir>/gallery.jpg
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
mode = argv[0]

if mode == "prep":
    from sim2rim.sim.motion import A, ActionState, Animator
    from sim2rim.core.skeleton import Body
    tpl, out = argv[1], argv[2]
    k = int(argv[3]) if len(argv) > 3 else 0
    cfg = json.load(open(os.path.join(tpl, "scene.json")))
    person = cfg["people"][k]
    H = float(person["height"])
    fps = 30.0
    dt = 1 / fps
    an = Animator(Body(H), np.random.default_rng(3))
    joints, shots, balls = [], [], []
    pos, vel, yaw, t = np.zeros(2), np.zeros(2), 0.0, 0.0

    def run(name, sec, v=(0, 0), act="idle", shoot=(0.5,), aim=None, ball=None):
        global pos, vel, t
        n = int(sec * fps)
        a = ActionState(act, t0=t, aim=None if aim is None else pos.tolist() + [0] and np.array([pos[0] + aim[0], pos[1] + aim[1], aim[2]]))
        for i in range(n):
            tv = np.array(v, float)
            vel = vel + np.clip(tv - vel, -6 * dt, 6 * dt)
            pos = pos + vel * dt
            bw = None if ball is None else np.array([pos[0] + ball[0], pos[1] + ball[1], ball[2]])
            j, ob, _ = an.update(t, dt, pos, vel, yaw, a, ball_world=bw)
            joints.append(j)
            balls.append(ob if ob is not None else (bw if bw is not None else np.array([0, 0, -10.0])))
            t += dt
        for s in shoot:
            shots.append((name + (f"@{s:.2f}" if len(shoot) > 1 else ""), len(joints) - n + int(s * (n - 1)) + 1))

    run("stand", 2.0, shoot=(0.3, 0.9))
    run("walk", 2.0, v=(1.4, 0), shoot=(0.6, 0.8))
    run("jog", 1.5, v=(3.2, 0), shoot=(0.7, 0.85))
    run("sprint", 1.5, v=(7.0, 0), shoot=(0.75, 0.9))
    run("stop", 1.0, shoot=(0.9,))
    run("slide_defense", 1.5, v=(0, 2.2), act="defense", shoot=(0.6, 0.8))
    run("backpedal", 1.5, v=(-2.2, 0), act="defense", shoot=(0.7,))
    run("settle", 0.8, shoot=())
    for name, ad in A.items():
        if name in ("idle",):
            continue
        dur = max(ad.duration, 1.0) if ad.loop else ad.duration
        sh = (0.6,) if ad.loop else tuple(sorted({0.25, float(ad.release or ad.catch or 0.5), 0.8}))
        ball = (0.25, -0.15, 0.6) if name.startswith("dribble") else None
        run(name, dur, act=name, shoot=sh, aim=(0.35, -0.1, 0.95 * H * 1.25 if ad.jump else 1.0), ball=ball)
        run("rest", 0.5, shoot=())
    Jt = np.stack(joints)[:, None].astype(np.float32)
    T = len(Jt)
    clip = os.path.join(out, "clip")
    os.makedirs(clip, exist_ok=True)
    g = dict(np.load(os.path.join(tpl, "gt.npz")))
    g2 = {}
    for key, v in g.items():
        if key == "joints":
            g2[key] = Jt
        elif key == "ball_pos":
            g2[key] = np.stack(balls).astype(np.float32)
        elif v.ndim >= 2 and v.shape[1] == len(cfg["people"]) and key in ("pos", "vel", "yaw", "airborne"):
            g2[key] = np.zeros((T, 1) + v.shape[2:], v.dtype)
        else:
            g2[key] = np.repeat(v[:1], T, axis=0)
    np.savez_compressed(os.path.join(clip, "gt.npz"), **g2)
    cfg["people"] = [person]
    cfg["n_frames"] = T
    json.dump(cfg, open(os.path.join(clip, "scene.json"), "w"))
    json.dump(shots, open(os.path.join(out, "frames.json"), "w"))
    print("frames", T, "shots", len(shots))
    # numeric hand checks
    from sim2rim.core.skeleton import J
    Bp = np.stack(balls)
    for nm, fr in shots:
        j = Jt[fr - 1, 0]
        if nm.startswith("hands_on_knees"):
            d = [float(np.linalg.norm(j[J[f"{q}_wrist"]] - j[J[f"{q}_knee"]])) for q in "lr"]
            print(f"  hands_on_knees wrist-knee {d[0]:.2f} / {d[1]:.2f} m")
        if Bp[fr - 1, 2] > 0 and not nm.startswith("dribble"):
            d = [float(np.linalg.norm(j[J[f"{q}_hand"]] - Bp[fr - 1])) - 0.12 for q in "lr"]
            print(f"  {nm:22s} hand-to-ball-surface {d[0]:+.2f} / {d[1]:+.2f} m")
        if nm.startswith("stand"):
            for q, sg in (("l", 1), ("r", -1)):
                w = j[J[f"{q}_wrist"]] - j[J["pelvis"]]
                print(f"  stand {q} wrist: lateral {abs(w[1]):.2f} m (hip half-width {abs(j[J[q + '_hip']][1] - j[J['pelvis']][1]):.2f}, shoulder {abs(j[J[q + '_shoulder']][1] - j[J['pelvis']][1]):.2f})")

elif mode == "render":
    import bpy
    from mathutils import Vector
    out = os.path.abspath(argv[1])
    clip = os.path.join(out, "clip")
    from sim2rim.core.skeleton import J
    from sim2rim.render import blender_main as bm
    from sim2rim.render.context import RenderContext
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ctx = RenderContext.from_dir(clip)
    ctx.cuts = []
    sc = bpy.context.scene
    sc.frame_start, sc.frame_end = 1, ctx.n_frames
    col = bpy.data.collections.new("people")
    sc.collection.children.link(col)
    bm.build_people(ctx, col)
    bm.build_ball(ctx, sc.collection)
    cam = bpy.data.cameras.new("c")
    cam.type = "ORTHO"
    cam.ortho_scale = 2.9
    co = bpy.data.objects.new("c", cam)
    sc.collection.objects.link(co)
    sc.camera = co
    sc.render.engine = "BLENDER_WORKBENCH"
    sc.display.shading.light = "STUDIO"
    sc.display.shading.color_type = "MATERIAL"
    sc.display.shading.show_shadows = False
    sc.render.resolution_x, sc.render.resolution_y = 300, 420
    sc.render.film_transparent = False
    sc.world = bpy.data.worlds.new("w")
    sc.world.color = (0.5, 0.5, 0.52)
    os.makedirs(os.path.join(out, "shots"), exist_ok=True)
    only = [x for x in os.environ.get("GALLERY_ONLY", "").split(",") if x]
    if only:
        sc.render.resolution_x, sc.render.resolution_y = 600, 840
    for i, (name, fr) in enumerate(json.load(open(os.path.join(out, "frames.json")))):
        if only and not any(name.startswith(o) for o in only):
            continue
        sc.frame_set(int(fr))
        p = ctx.gt["joints"][int(fr) - 1, 0, J["pelvis"]]
        for tag, ang in (("f", math.radians(-55)), ("s", math.radians(-90 + 180))):
            d = Vector((math.cos(ang), math.sin(ang), 0.12))
            tgt = Vector((float(p[0]), float(p[1]), float(p[2]) + 0.15))
            co.location = tgt + d * 8
            co.rotation_euler = (tgt - co.location).to_track_quat("-Z", "Y").to_euler()
            sc.render.filepath = os.path.join(out, "shots", f"{i:03d}_{tag}.png")
            bpy.ops.render.render(write_still=True)
    print("GALLERY_DONE")

elif mode == "sheet":
    from PIL import Image, ImageDraw
    out = argv[1]
    shots = json.load(open(os.path.join(out, "frames.json")))
    cols = 12
    w, h = 300, 420
    only = [x for x in os.environ.get("GALLERY_ONLY", "").split(",") if x]
    sel = [i for i in range(len(shots)) if not only or any(shots[i][0].startswith(o) for o in only)]
    if only:
        w, h = 600, 840
    sheet = Image.new("RGB", (cols * w // 2, ((len(sel) * 2 + cols - 1) // cols) * h // 2 + 4))
    k = 0
    for i in sel:
        for tag in ("f", "s"):
            im = Image.open(os.path.join(out, "shots", f"{i:03d}_{tag}.png")).convert("RGB").resize((w // 2, h // 2))
            ImageDraw.Draw(im).text((3, 3), shots[i][0][:22], fill=(255, 255, 0))
            sheet.paste(im, ((k % cols) * w // 2, (k // cols) * h // 2))
            k += 1
    sheet.save(os.path.join(out, "gallery.jpg"), quality=88)
    print("sheet", os.path.join(out, "gallery.jpg"), sheet.size)
