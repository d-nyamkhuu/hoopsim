"""Rendered arms vs the ball: from an export_bodies.py dump (posed body meshes with dominant bones) and the clip's
gt.npz, report per frame and player how deep upper arm, forearm, hand and finger vertices sit inside the ball.
usage: python ball_mesh_check.py <clip_dir> <bodies.npz> [--radius 0.1194] [--min-cm 0.5]"""
import argparse
import json
import os

import numpy as np

PARTS = {"upperarm": ("upperarm",), "forearm": ("lowerarm",), "hand": ("hand",),
         "fingers": ("thumb", "index", "middle", "ring", "pinky")}


def part_of(name):
    for part, keys in PARTS.items():
        if name.startswith(keys):
            return part
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip"); ap.add_argument("bodies")
    ap.add_argument("--radius", type=float, default=None)
    ap.add_argument("--min-cm", type=float, default=0.5)
    a = ap.parse_args()
    z = np.load(a.bodies)
    g = np.load(os.path.join(a.clip, "gt.npz"))
    scene = json.load(open(os.path.join(a.clip, "scene.json")))
    R = a.radius or scene.get("court", {}).get("ball_radius", 0.1194) if isinstance(scene.get("court"), dict) else (a.radius or 0.1194)
    pids = sorted({int(k[1:].split("_")[0]) for k in z.files if k.startswith("p") and k.endswith("_dom")})
    worst = {}
    for f in z["frames"]:
        ball = g["ball_pos"][f].astype(float)
        row = []
        for pid in pids:
            co = z[f"p{pid}_f{f}"]
            dom, bones = z[f"p{pid}_dom"], z[f"p{pid}_bones"]
            depth = R - np.linalg.norm(co - ball, axis=-1)
            for part in PARTS:
                for side in "lr":
                    idx = [i for i, n in enumerate(bones) if part_of(str(n)) == part and str(n).endswith("_" + side)]
                    m = np.isin(dom, idx)
                    d = depth[m].max() if m.any() else -1
                    if d * 100 >= a.min_cm:
                        row.append(f"p{pid} {side} {part} {d*100:.1f}cm")
                        key = (pid, side, part)
                        worst[key] = max(worst.get(key, 0), d)
        if row:
            print(f"frame {f}: " + ", ".join(row))
    print("worst:", {f"p{k[0]} {k[1]} {k[2]}": round(v * 100, 1) for k, v in sorted(worst.items(), key=lambda kv: -kv[1])})


if __name__ == "__main__":
    main()


def hand_steps(bodies, pid, side):
    """Per-frame rotation (deg) of the rendered hand relative to its forearm bone, from export_bodies bone rotations."""
    z = np.load(bodies)
    names = [str(n) for n in z[f"p{pid}_posebones"]]
    h, lo = names.index(f"hand_{side}"), names.index(f"lowerarm_{side}")
    frames = [int(f) for f in z["frames"]]
    mats = [z[f"p{pid}_bonemat_f{f}"][lo].T @ z[f"p{pid}_bonemat_f{f}"][h] for f in frames]
    steps = [np.degrees(np.arccos(np.clip((np.trace(mats[i - 1].T @ mats[i]) - 1) / 2, -1, 1))) for i in range(1, len(mats))]
    return frames[1:], np.array(steps)
