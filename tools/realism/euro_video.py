"""Compose a gather-aligned before/after euro step video: full frames on top, shooter close-ups below.

usage: python euro_video.py <off_clip> <on_clip> <out_dir> <off_gather> <on_gather>
Writes <out_dir>/compose/%04d.png; encode with ffmpeg afterwards.
"""
import json, os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.getcwd())
from hoopsim.core.skeleton import J  # noqa: E402
FEET = [J[n] for n in ("l_ankle", "r_ankle", "l_toe", "r_toe", "l_heel", "r_heel")]

off_dir, on_dir, out_dir = sys.argv[1:4]
gathers = {"off": int(sys.argv[4]), "on": int(sys.argv[5])}
FPS = 30
PRE = int(os.getenv("PRE", "14"))  # frames shown before the gather
W2, H2 = 960, 540  # each tile
HEAD = 64
INK, INK2, SURF = (11, 11, 11), (82, 81, 78), (252, 252, 251)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONTB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
f_title, f_txt, f_big = ImageFont.truetype(FONTB, 26), ImageFont.truetype(FONT, 22), ImageFont.truetype(FONTB, 30)


UPPER = os.getenv("CROP") == "upper"
from hoopsim.core.skeleton import J as _J  # noqa: E402
UPPER_J = [_J[n] for n in ("l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist", "neck", "head_top")]


def load(clip, key):
    g = np.load(f"{clip}/gt.npz"); s = json.load(open(f"{clip}/scene.json"))
    st = next(e for e in s["events"] if e["type"] == "shot_start"); h = st["player"]
    rel = next(e["frame"] for e in s["events"] if e["type"] == "shot" and e["player"] == h)
    frames = sorted(int(n[4:8]) - 1 for n in os.listdir(f"{clip}/frames") if n.startswith("rgb_"))
    # shooter box per frame from the camera projection, smoothed
    cen, hgt = {}, []
    for f in frames:
        X = g["joints"][f, h].astype(float); c = (g["cam_R"][f] @ X.T).T + g["cam_t"][f]
        u = (g["cam_K"][f] @ c.T).T; u = u[:, :2] / u[:, 2:]
        if UPPER:
            fu = u[UPPER_J]; cen[f] = np.array([fu[:, 0].mean(), fu[:, 1].mean()])
        else:
            fu = u[FEET]; cen[f] = np.array([fu[:, 0].mean(), fu[:, 1].mean() - 0.02 * s["height"]])
        hgt.append(np.ptp(u[:, 1]))
    keys = sorted(cen); arr = np.array([cen[k] for k in keys])
    k = 3; pad = np.pad(arr, ((k, k), (0, 0)), mode="edge"); sm = np.array([pad[i:i + 2 * k + 1].mean(0) for i in range(len(arr))])
    cen = dict(zip(keys, sm))
    ch = float(np.clip(np.median(hgt) * (1.1 if UPPER else 0.75), 160, 720)); cw = ch * 16 / 9  # close-up
    air = g["airborne"][:, h].astype(bool)
    gf = gathers[key]; toff = gf + int(np.argmax(air[gf:]))
    fc = g["foot_contact"][:, h].astype(bool)
    plants = [(("L" if i == 0 else "R") + " plant", k) for k in range(gf - 3, toff + 1) for i in range(2) if fc[k, i] and not fc[k - 1, i]]
    return dict(frames=frames, cen=cen, cw=cw, ch=ch, rel=rel, toff=toff, W=s["width"], H=s["height"], plants=sorted(plants, key=lambda e: e[1]))


# foot plants (frame offsets from gather), measured from gt.npz with the same detector as footsteps_topdown.png
PLANTS = {"off": [("L plant", -2), ("R plant", 4), ("L plant", 12)], "on": [("L plant", -2), ("R plant", 10), ("L plant", 21)]}
clips = {"off": load(off_dir, "off"), "on": load(on_dir, "on")}
for key, c in clips.items():
    g = gathers[key]
    c["events"] = c["plants"] + [("takeoff", c["toff"]), ("release", c["rel"])]
    print(key, "frames", c["frames"][0], "-", c["frames"][-1], "| crop", round(c["cw"]), "x", round(c["ch"]), "| events", c["events"])

n_post = 48  # ~0.2 s past the later landing; after that a defender crosses in front of the pilot shooter
n = PRE + n_post + 1 + 8  # hold the end
os.makedirs(f"{out_dir}/compose", exist_ok=True)
import os as _os
TITLES = {"off": _os.getenv("TITLE_LEFT", "Current: scripted euro step"), "on": _os.getenv("TITLE_RIGHT", "Pilot: Studio33 move template")}


def tile(key, i):
    c = clips[key]; f = gathers[key] - PRE + i
    f = min(max(f, c["frames"][0]), c["frames"][-1])
    im = Image.open(f"{(off_dir if key == 'off' else on_dir)}/frames/rgb_{f + 1:04d}.jpg").convert("RGB")
    full = im.resize((W2, H2), Image.LANCZOS)
    cx, cy = c["cen"][f]; cw, ch = c["cw"], c["ch"]
    x0 = float(np.clip(cx - cw / 2, 0, c["W"] - cw)); y0 = float(np.clip(cy - ch / 2, 0, c["H"] - ch))
    crop = im.crop((round(x0), round(y0), round(x0 + cw), round(y0 + ch))).resize((W2, H2), Image.LANCZOS)
    t = (f - gathers[key]) / FPS
    # most recent event within 10 frames
    ev = [lab for lab, ef in c["events"] if 0 <= f - ef < 10]
    return full, crop, t, (ev[-1] if ev else None)


def badge(d, xy, text, font, fg, bg):
    x, y = xy; b = d.textbbox((x, y), text, font=font)
    d.rounded_rectangle((b[0] - 10, b[1] - 6, b[2] + 10, b[3] + 6), radius=8, fill=bg); d.text((x, y), text, font=font, fill=fg)


for i in range(n):
    canvas = Image.new("RGB", (2 * W2 + 8, HEAD + 2 * H2 + 8), SURF)
    d = ImageDraw.Draw(canvas)
    for col, key in enumerate(("off", "on")):
        full, crop, t, ev = tile(key, min(i, PRE + n_post))
        x = col * (W2 + 8)
        canvas.paste(full, (x, HEAD)); canvas.paste(crop, (x, HEAD + H2 + 8))
        d.text((x + 16, 18), TITLES[key], font=f_title, fill=INK)
        badge(d, (x + W2 - 200, HEAD + H2 + 8 + 18), ("arms close-up" if UPPER else "feet close-up"), f_txt, SURF, (11, 11, 11))
        badge(d, (x + 18, HEAD + H2 + 8 + 18), f"{t:+.2f} s from gather", f_txt, SURF, (11, 11, 11))
        if ev:
            badge(d, (x + 18, HEAD + H2 + 8 + 62), ev, f_big, INK, (255, 214, 10))
    d.text((2 * W2 + 8 - 16, 22), "same seed · 0.5x speed", font=f_txt, fill=INK2, anchor="ra")
    canvas.save(f"{out_dir}/compose/{i:04d}.png")
print("wrote", n, "frames")
