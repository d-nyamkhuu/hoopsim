"""Elbow and hand-rotation comparison (3D, rig-independent landmarks): Studio33 mocap vs sim pilot vs sim scripted.

Landmarks per arm: shoulder (upper-arm head), elbow (forearm head), wrist (hand head), index/middle/pinky knuckles.
Angles, all from landmarks so both rigs are measured the same way:
  flex      elbow flexion, 0 = straight
  abd/flexF upper arm: abduction (out to the side) and forward flexion, from the trunk frame (deg)
  swivel    elbow rotation about the shoulder->wrist axis; 0 = elbow points straight down along the trunk,
            + = elbow out (away from the body), 90 = elbow pointing straight out sideways
  pron      forearm rotation: palm normal about the forearm axis, measured from the elbow-plane normal
            (0 = palm faces the body midline with thumb up, + = pronated / palm down)  -- valid when flex > 25
  wflex     wrist flexion (+ = palm side) and wdev (radial + / ulnar -) of the hand vs the forearm
  ratio     upper-arm length / forearm length (proportion check; stretched bones show here)
usage: python arms3d.py <repo> <s33_bones.npz> <pilot_clip> <pilot_bones.npz> <pg> <scripted_clip> <scripted_bones.npz> <sg> <out_dir>
"""
import json, os, sys
import numpy as np

repo, s33_p, pilot, pilot_b, pg, scripted, scripted_b, sg, out = sys.argv[1:10]
FPS, TS = 30, 1.12


def nrm(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def s33():
    d = np.load(s33_p); names = [str(n).replace("Bip001 ", "") for n in d["names"]]; H = d["head"].astype(float)
    g = lambda n: H[:, names.index(n)]
    lm = {"pelvis": g("Pelvis"), "neck": g("Neck"), "chest": g("Spine2")}
    for sd, S in (("l", "L"), ("r", "R")):
        lm[sd] = dict(sh=g(f"{S} UpperArm"), el=g(f"{S} Forearm"), wr=g(f"{S} Hand"), ind=g(f"{S} Finger1"),
                      mid=g(f"{S} Finger2"), pin=g(f"{S} Finger4"), thb=g(f"{S} Finger0"), tipm=g(f"{S} Finger22"))
    return lm, np.arange(len(H)) / FPS * TS, None


def sim(clip, bones_p, f0):
    s = json.load(open(f"{clip}/scene.json")); g = np.load(f"{clip}/gt.npz")
    pid = next(e for e in s["events"] if e["type"] == "shot_start")["player"]
    b = np.load(bones_p); bn = [str(n) for n in b[f"p{pid}_names"]]; mw = b[f"p{pid}_mw"]
    M = np.einsum("ij,tbjk->tbik", mw, np.stack([b[f"p{pid}_f{f}"] for f in b["frames"]]))
    H = M[..., :3, 3]; G = lambda n: H[:, bn.index(n)]
    lm = {"pelvis": G("pelvis"), "neck": G("neck_01"), "chest": G("spine_03")}
    for sd in "lr":
        lm[sd] = dict(sh=G(f"upperarm_{sd}"), el=G(f"lowerarm_{sd}"), wr=G(f"hand_{sd}"), ind=G(f"index_01_{sd}"),
                      mid=G(f"middle_01_{sd}"), pin=G(f"pinky_01_{sd}"), thb=G(f"thumb_01_{sd}"), tipm=G(f"middle_03_{sd}"))
    ev = {e["type"]: (e["frame"] - f0) / FPS for e in s["events"] if e.get("player") == pid and "frame" in e}
    k = [p["pid"] for p in s["people"]].index(pid)
    air = g["airborne"][:, k].astype(bool); ev["takeoff"] = (f0 + int(np.argmax(air[f0:])) - f0) / FPS
    return lm, (np.arange(len(H)) - f0) / FPS, ev


def trunk(lm):
    up = nrm(lm["neck"] - lm["pelvis"])
    left = lm["l"]["sh"] - lm["r"]["sh"]; left = nrm(left - up * np.sum(left * up, -1, keepdims=True))
    return np.cross(left, up), left, up


def signed(a, b, axis):
    return np.degrees(np.arctan2(np.sum(np.cross(a, b) * axis, -1), np.sum(a * b, -1)))


def arm_metrics(lm, sd):
    fwd, left, up = trunk(lm); A = lm[sd]; out_dir = left if sd == "l" else -left
    ua, fa = A["el"] - A["sh"], A["wr"] - A["el"]
    m = {}
    m["flex"] = np.degrees(np.arccos(np.clip(np.sum(nrm(ua) * nrm(fa), -1), -1, 1)))
    u = nrm(ua)
    m["abd"] = np.degrees(np.arctan2(np.sum(u * out_dir, -1), -np.sum(u * up, -1)))      # 0 = hanging, 90 = out sideways
    m["flexF"] = np.degrees(np.arctan2(np.sum(u * fwd, -1), -np.sum(u * up, -1)))       # 0 = hanging, 90 = forward
    sw_axis = nrm(A["wr"] - A["sh"])
    e = A["el"] - A["sh"]; e = nrm(e - sw_axis * np.sum(e * sw_axis, -1, keepdims=True))   # elbow direction off the sh-wr line
    ref = -up - sw_axis * np.sum(-up * sw_axis, -1, keepdims=True)
    deg = np.linalg.norm(ref, axis=-1) < 0.2                                              # arm along the vertical: use backward
    ref = np.where(deg[:, None], -fwd - sw_axis * np.sum(-fwd * sw_axis, -1, keepdims=True), ref); ref = nrm(ref)
    m["swivel"] = np.degrees(np.arccos(np.clip(np.sum(ref * e, -1), -1, 1))) * np.where(np.sum(e * out_dir, -1) >= 0, 1, -1)
    # hand frame from knuckles; palm normal points out of the palm (anatomical sign: left +, right -)
    hy = nrm(A["mid"] - A["wr"])
    across = nrm(A["ind"] - A["pin"])                                   # toward the thumb side
    palm = nrm(np.cross(hy, across)) * (1 if sd == "l" else -1)
    m["palm_check"] = np.sum(palm * (A["tipm"] - A["mid"]), -1)         # curled middle finger lies on the palm side (> 0)
    fa_n = nrm(fa)
    elbow_n = nrm(np.cross(nrm(ua), fa_n))
    n0 = elbow_n if sd == "l" else -elbow_n                              # neutral: palm faces the midline, thumb up
    p_perp = nrm(palm - fa_n * np.sum(palm * fa_n, -1, keepdims=True))
    m["pron"] = (1 if sd == "l" else -1) * signed(n0, p_perp, fa_n)
    m["pron"][m["flex"] < 25] = np.nan
    m["wflex"] = np.degrees(np.arctan2(-np.sum(fa_n * palm, -1), np.sum(fa_n * hy, -1)))
    m["wdev"] = np.degrees(np.arctan2(-np.sum(fa_n * across, -1), np.sum(fa_n * hy, -1)))
    m["ratio"] = np.linalg.norm(ua, axis=-1) / np.linalg.norm(fa, axis=-1)
    m["palm_t"] = np.stack([np.sum(palm * fwd, -1), np.sum(palm * left, -1), np.sum(palm * up, -1)], -1)
    m["elbow_t"] = np.stack([np.sum((A["el"] - lm["chest"]) * v, -1) for v in (fwd, left, up)], -1)
    # angular speed of the hand frame (deg per frame at 30 fps, mocap converted to sim timing)
    Rh = np.stack([across, hy, palm], -1)
    dR = np.einsum("tji,tjk->tik", Rh[:-1], Rh[1:])
    ang = np.degrees(np.arccos(np.clip((np.trace(dR, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    m["hand_speed"] = np.r_[ang, np.nan]
    fan = np.degrees(np.arccos(np.clip(np.sum(fa_n[:-1] * fa_n[1:], -1), -1, 1)))
    m["fore_speed"] = np.r_[fan, np.nan]
    return m


actors = {"mocap": s33(), "pilot": sim(pilot, pilot_b, int(pg)), "scripted": sim(scripted, scripted_b, int(sg))}
R = {}
for k, (lm, t, ev) in actors.items():
    R[k] = {"t": t, "ev": ev, **{sd: arm_metrics(lm, sd) for sd in "lr"}}
    if k == "mocap":
        for sd in "lr":                                                 # per-frame speeds -> per sim frame (clip is played 1.12x slower)
            R[k][sd]["hand_speed"] /= TS; R[k][sd]["fore_speed"] /= TS
for k in R:
    print(k, "palm-side check (median, should be > 0):", *(f"{sd} {np.median(R[k][sd]['palm_check'])*100:+.1f}cm" for sd in "lr"))
os.makedirs(out, exist_ok=True)
np.save(f"{out}/arms_metrics.npy", R, allow_pickle=True)


def row(k, t):
    tt = R[k]["t"]; i = int(np.argmin(np.abs(tt - t)))
    return i if abs(tt[i] - t) < 0.02 else None


print("deg; L | R.  flex 0=straight; abd/fwd = upper arm out to the side / forward (0 = hanging); swivel 0 = elbow down, + = out;")
print("pron = forearm rotation (+ = palm turning down); wflex + = toward palm; ratio = upper arm / forearm length\n")
cols = ("flex", "abd", "flexF", "swivel", "pron", "wflex", "wdev", "ratio")
print(f"{'t':>5} {'actor':9} " + " ".join(f"{c:>13}" for c in cols))
for t in np.round(np.arange(0.0, 1.21, 0.1), 2):
    for k in ("mocap", "pilot", "scripted"):
        i = row(k, t)
        if i is None or (k == "mocap" and t > 0.83):
            continue
        cells = []
        for c in cols:
            a, b = R[k]["l"][c][i], R[k]["r"][c][i]
            cells.append(f"{a:5.2f}|{b:<5.2f}" if c == "ratio" else f"{a:+5.0f}|{b:<+5.0f}")
        print(f"{t:5.2f} {k:9} " + " ".join(f"{c:>13}" for c in cells))
    print()
print("smoothness (gather .. release, deg per frame at 30 fps): hand-frame rotation speed p50 / p95 / max | forearm direction p95 / max")
for k in ("mocap", "pilot", "scripted"):
    t = R[k]["t"]; end = 0.82 if k == "mocap" else R[k]["ev"].get("shot", 1.2)
    m = (t >= 0) & (t <= end)
    for sd in "lr":
        hs, fs = R[k][sd]["hand_speed"][m], R[k][sd]["fore_speed"][m]
        hs, fs = hs[~np.isnan(hs)], fs[~np.isnan(fs)]
        big = np.flatnonzero(R[k][sd]["hand_speed"] > 12)
        jumps = [f"{R[k]['t'][j]:+.2f}" for j in big if m[j]][:8]
        print(f"  {k:9} {sd}: hand {np.percentile(hs, 50):4.1f} / {np.percentile(hs, 95):4.1f} / {hs.max():5.1f}   forearm {np.percentile(fs, 95):4.1f} / {fs.max():5.1f}   "
              f"hand jumps >12 deg/frame at t = {', '.join(jumps) or '-'}")
