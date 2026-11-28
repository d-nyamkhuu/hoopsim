"""Prepare (simulate + scene, no render) a showcase clip (QA_START, default euro_step) for before/after QA renders.

usage: QA_START=onehand_dunk | QA_START= QA_EVENT=shot_start:hook_shot [QA_OUTCOMES=make_hook] [QA_NOPASS=1] [QA_DUR=4.6] HOOPSIM_MOVE_TEMPLATES=0|1 python qa_prepare.py <repo> <out_dir> <seed> <cam1,cam2,...> [width height]
Prints, per camera view, the shooter's on-screen height (px) and visibility over the move window.
"""
import json, os, sys
import numpy as np

repo, out, seed, cams = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4].split(",")
if os.environ.get("QA_NOPASS") == "1":                 # original arms: no elbow / wrist post-passes
    sys.path.insert(0, repo); import hoopsim.sim.runner as _r; _r.steady_elbows = _r.steady_wrists = lambda *a, **k: None
W, H = (int(sys.argv[5]), int(sys.argv[6])) if len(sys.argv) > 6 else (1280, 720)
sys.path.insert(0, repo)
from hoopsim.pipeline import ClipConfig, prepare_clip  # noqa: E402
from hoopsim.core.skeleton import J  # noqa: E402

cfg = ClipConfig(seed=seed, duration=float(os.environ.get("QA_DUR", "3.6")), start=os.environ.get("QA_START", "euro_step") or None, camera=cams[0],
                 required_event=os.environ.get("QA_EVENT") or None, outcomes=(os.environ["QA_OUTCOMES"].split(",") if os.environ.get("QA_OUTCOMES") else None), cameras=cams if len(cams) > 1 else None,
                 quality="preview", width=W, height=H, overlay=False, video_only=True, formats=[], motion_blur=False)
if not os.path.exists(os.path.join(out, "multiview.json" if len(cams) > 1 else "gt.npz")):
    prepare_clip(cfg, out, progress=lambda *a: None)
views = [out] if len(cams) == 1 else [os.path.join(out, "views", c) for c in cams]
for v in views:
    g = np.load(os.path.join(v, "gt.npz")); s = json.load(open(os.path.join(v, "scene.json")))
    ev = s["events"]
    st = next(e for e in ev if e["type"] == "shot_start")
    h, f0 = st["player"], st["frame"]
    w = range(max(f0 - 12, 0), min(f0 + 48, len(g["joints"])))
    hs, vis = [], 0
    for f in w:
        X = g["joints"][f, h]; c = (g["cam_R"][f] @ X.T).T + g["cam_t"][f]
        if (c[:, 2] <= 0).any():
            continue
        u = (g["cam_K"][f] @ c.T).T; u = u[:, :2] / u[:, 2:]
        if (u[:, 0].min() > 0 and u[:, 0].max() < s["width"] and u[:, 1].min() > 0 and u[:, 1].max() < s["height"]):
            vis += 1
        hs.append(u[:, 1].max() - u[:, 1].min())
    print(f"{os.path.basename(v)}: camera {s['camera']} shooter pid {h} gather f{f0} | on-screen height median {np.median(hs):.0f}px | fully visible {vis}/{len(w)} frames"
          f" | env {s['env']} floor {s.get('floor', {}).get('tone') if isinstance(s.get('floor'), dict) else s.get('floor')} lefty {s['people_meta'][h]['left_handed']}")
# range-of-motion flags (rom_check.py) for every player of the clip -> <view>/rom_flags.json; the shooter's printed
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rom_check  # noqa: E402
if rom_check.available():
    env = rom_check.Envelope()
    for v in views:
        s = json.load(open(os.path.join(v, "scene.json")))
        h = next(e for e in s["events"] if e["type"] == "shot_start")["player"]
        fl = rom_check.clip_flags(v, os.path.join(v, "rom_flags.json"), env)
        mine = [f for f in fl if f["pid"] == h]
        print(f"{os.path.basename(v)}: range-of-motion flags {len(fl)} runs ({len(mine)} on the shooter) -> rom_flags.json")
        for f in mine[:8]:
            print("   ", f["text"])
else:
    print("range-of-motion check skipped: no envelope (python tools/realism/rom_check.py build ...)")

