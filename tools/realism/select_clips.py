"""Rank converted Studio33 clips (tools/studio33_to_joints.py output) as footwork-template sources for each move.

    python tools/realism/select_clips.py <converted_dir> [--top 5] [--json out.json]

Per clip (vectorised, all cores): ground contacts, takeoff frame (last ground contact before a sustained flight),
plants before takeoff, approach speed over the last 0.3 s, planted-foot slide, foot snaps, one/two-hand finish
(wrist gap at the highest hand after takeoff). The score prefers a clean run-up with >= 2 plants, little sliding,
no snaps and a takeoff inside the clip (or within 2 frames of its end, which the builder extends).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sim2rim.core.skeleton import J  # noqa: E402

CONTACT_H, CONTACT_V = 0.04, 0.9          # same thresholds as tools/build_move_templates.py
# move -> clip-name pattern (after the numeric prefix). finger_roll shares the layup run-up.
CANDIDATES = {
    "layup": r"(Layup(CA|RA)|QuicklayupCA|RrulayupCA|RstalayupCA|ThlayupCA)$",
    "finger_roll": r"(Layup(CA|RA)|QuicklayupCA)$",
    "floater": r"Floater",
    "dunk": r"Dunk(CA|RA|CB|RB|CAC|RAC)$",
    "dunk_onehand": r"Dunk(CA|RA|CB|RB|CAC|RAC)$",
    "reverse_layup": r"LayupRev(CA|RA)$",
}
HANDS = {"dunk": 2, "dunk_onehand": 1}


def features(path):
    d = np.load(path)
    jt, fps = d["joints"].astype(float), float(d["fps"])
    T = len(jt)
    if T < 8:
        return None
    floor = jt[:, [J["l_toe"], J["r_toe"], J["l_heel"], J["r_heel"]], 2].min()
    con, slide, snap = [], 0.0, 0.0
    for sd in "lr":
        toe, heel = jt[:, J[sd + "_toe"]], jt[:, J[sd + "_heel"]]
        sole = np.minimum(toe[:, 2], heel[:, 2]) - floor
        mid = 0.5 * (toe + heel)
        v = np.r_[0.0, np.linalg.norm(np.diff(mid[:, :2], axis=0), axis=1) * fps]
        c = (sole < CONTACT_H) & (v < CONTACT_V)
        con.append(c)
        lowest = np.minimum(np.r_[0.0, np.linalg.norm(np.diff(toe[:, :2], axis=0), axis=1)],
                            np.r_[0.0, np.linalg.norm(np.diff(heel[:, :2], axis=0), axis=1)]) * fps
        slide = max(slide, float(np.percentile(lowest[(sole < CONTACT_H)], 90)) if (sole < CONTACT_H).any() else 0.0)
        snap = max(snap, float(v.max()))
    con = np.stack(con, 1)
    any_c = con.any(1)
    pel = jt[:, J["pelvis"]]
    # takeoff: the frame before the airborne run (>= 5 frames) with the largest pelvis rise; a clip that ends
    # grounded with no flight (euro step source) takes off just after its end (the builder extends it)
    take, ext, best = None, 0.0, 0.05
    k = 0
    while k < T:
        if not any_c[k]:
            j = k
            while j + 1 < T and not any_c[j + 1]:
                j += 1
            if k > 0 and j - k + 1 >= 5:
                rise = float(pel[k:j + 1, 2].max() - pel[k - 1, 2])
                if rise > 0.08:
                    take, best = k - 1, rise                         # the last real jump in the clip is the shot
            k = j + 1
        else:
            k += 1
    if take is None:
        if any_c[-1]:
            take, ext = T - 1, 1.5
        else:
            return None
    # crop: start at the touchdown of the gather plant (2nd-last plant before takeoff), as the sim's finishes do
    tds = sorted(int(k) + 1 for i in range(2) for k in np.flatnonzero((~con[:-1, i]) & con[1:, i]) if k + 1 <= take)
    start = tds[-2] if len(tds) >= 2 else (tds[-1] if tds else 0)
    if take - start < 4:
        start = max(0, take - 9)
    pre = (take - start) / fps
    plants = len([t for t in tds if t >= start])
    v_app = float(np.linalg.norm(pel[take, :2] - pel[start, :2]) / max(pre, 1e-6))
    travel = float(np.linalg.norm(pel[take, :2] - pel[start, :2]))
    win = slice(start, take + 1)
    slide = 0.0
    for i, sd in enumerate("lr"):
        toe, heel = jt[win, J[sd + "_toe"]], jt[win, J[sd + "_heel"]]
        sp = np.minimum(np.linalg.norm(np.diff(toe[:, :2], axis=0), axis=1), np.linalg.norm(np.diff(heel[:, :2], axis=0), axis=1)) * fps
        c = con[win, i][1:] & con[win, i][:-1]
        if c.any():
            slide = max(slide, float(sp[c].max()))
    off = ~any_c[start:take + 1]
    run = best_run = 0
    for x in off:
        run = run + 1 if x else 0
        best_run = max(best_run, run)
    float_s = best_run / fps                                         # longest both-feet-off stretch before takeoff
    mid = 0.5 * (jt[win, [J["l_toe"], J["r_toe"]]] + jt[win, [J["l_heel"], J["r_heel"]]])
    snap = float(np.linalg.norm(np.diff(mid[..., :2], axis=0), axis=-1).max() * fps) if take > start else 0.0
    hands = None
    if take + 2 < T:
        wl, wr = jt[take:, J["l_wrist"]], jt[take:, J["r_wrist"]]
        top = int(np.argmax(np.maximum(wl[:, 2], wr[:, 2])))
        hands = 1 if np.linalg.norm(wl[top] - wr[top]) > 0.40 else 2
    last_foot = "l" if con[take, 0] and not con[take, 1] else "r" if con[take, 1] and not con[take, 0] else "both"
    return dict(clip=Path(path).stem, frames=T, fps=fps, height=float(d["height"]), takeoff=take, start=start, extend=ext, pre_s=round(pre, 3),
                plants=plants, float_s=round(float_s, 3), v_app=round(v_app, 2), travel=round(travel, 2), slide=round(slide, 2), snap=round(snap, 1),
                hands=hands, takeoff_foot=last_foot, start_grounded=bool(any_c[0]))


TARGET_V = {"layup": 4.2, "finger_roll": 4.0, "floater": 3.4, "dunk": 4.4, "dunk_onehand": 4.6, "reverse_layup": 3.8}


def score(f, move):
    """Lower is better: a gather + takeoff step at a game-like speed with planted feet that stay put."""
    s = 3.0 * max(0, 2 - f["plants"])
    s += 6.0 * max(0.0, 0.22 - f["pre_s"]) + 3.0 * max(0.0, f["pre_s"] - 0.60)
    s += 1.5 * abs(f["v_app"] - TARGET_V.get(move, 4.2)) / TARGET_V.get(move, 4.2)
    s += 1.0 * max(0.0, f["slide"] - 0.3)
    s += 0.25 * max(0.0, f["snap"] - 9.0)
    s += 2.0 * (f["extend"] > 0)
    s += 20.0 * max(0.0, f["float_s"] - 0.13)                          # real final strides are in the air ~0.1 s
    if move in HANDS and f["hands"] is not None and f["hands"] != HANDS[move]:
        s += 10.0
    if f["takeoff_foot"] == "both" and move != "dunk":
        s += 1.5
    return round(s, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--json")
    a = ap.parse_args()
    files = sorted(Path(a.src).glob("*.npz"))
    names = {f: re.sub(r"^\d+_", "", f.stem) for f in files}
    wanted = [f for f in files if any(re.search(p, names[f]) for p in CANDIDATES.values())]
    with Pool(max(1, (os.cpu_count() or 2) - 2)) as pool:
        feats = dict(zip(wanted, pool.map(features, wanted, chunksize=8)))
    out = {}
    for move, pat in CANDIDATES.items():
        rows = [dict(f, score=score(f, move)) for p, f in feats.items() if f and re.search(pat, names[p])]
        rows.sort(key=lambda r: r["score"])
        out[move] = rows[:a.top]
        print(f"\n{move}: {len(rows)} candidates")
        for r in rows[:a.top]:
            print(f"  {r['score']:5.2f} {r['clip']:34s} pre {r['pre_s']:.2f}s float {r['float_s']:.2f} plants {r['plants']} v {r['v_app']:.1f} travel {r['travel']:.1f} "
                  f"slide {r['slide']:.2f} snap {r['snap']:4.1f} hands {r['hands']} foot {r['takeoff_foot']} ext {r['extend']}")
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
