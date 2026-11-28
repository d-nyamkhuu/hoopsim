"""2D comparison figures for any move: Studio33 clip vs one or more sim runs (e.g. current vs new).

Replaces the euro-only arms3d.py + arms_chart.py, hands3d_prep.py + hands3d_peek.py and euro_skeletons.py.

  # 1. save sim runs (shooter only, ~4 s each, parallel over seeds)
  python tools/realism/movefigs.py capture --kind layup --seeds 3,7 --templates 0 --out out/_dev/movefigs/layup/cur
  # 2. figures (Studio33 clip defaults to the move template's source clip, retimed like the template)
  python tools/realism/movefigs.py figs --move layup --sim "Current=out/.../cur_s3.npz" --sim "New=out/.../new_s3.npz" \
      --out out/_dev/movefigs/layup [--legs] [--snap 0,0.2,0.4,0.6] [--at 0.3,0.5] [--frames]

Inputs per series:
  joint mode (default, no Blender): Studio33 converted npz (29 joints) / sim capture npz or clip dir (gt.npz).
  bone mode (optional, finer hands): --s33-bones <s33_dump_bones npz>, and "Label=<clip or capture>@<export_bones npz>"
    for a sim series. Only bone mode gives the wrist side bend and fingers; everything else works in both.
Alignment: t = 0 at the gather (sim: shot_start of the kind; Studio33: the template builder's crop start). The Studio33
clip is played at the template's retime (RETIME override, else the template json's retime.time). Each body is drawn in
its own drive frame (origin = pelvis at the gather on the floor, +x toward the pelvis at takeoff, z up). Series whose
finishing hand is the left are mirrored to right-handed (--no-mirror to keep them), so "right" = finishing arm.
Studio33-derived output: keep it under out/ (gitignored), never publish it.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "realism"))
from hoopsim.core.skeleton import BONES, J  # noqa: E402

FPS = 30.0
NAMES = list(J)
SURF, INK, INK2, MUTED, GRID, BAND = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#efeee9"
SERIES_COL = ["#2a78d6", "#eb6834", "#1baf7a", "#8a56c9", "#c9a227"]
SIDE_COL = {"l": "#2a78d6", "r": "#eb6834"}
SKEL_BONES = list(BONES) + [("l_ankle", "l_heel"), ("l_heel", "l_toe"), ("r_ankle", "r_heel"), ("r_heel", "r_toe")]
R_BALL = 0.1194


def nrm(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def ang(a, b):
    return np.degrees(np.arccos(np.clip(dot(nrm(a), nrm(b)), -1, 1)))


# ======================================================================================================================
# capture
# ======================================================================================================================
def _capture_one(job):
    kind, seed, out = job
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from hoopsim.sim.runner import simulate
    oc = {"layup": ["make_layup"], "floater": ["make_floater"], "dunk": ["dunk"], "hook_shot": ["make_hook"],
          "jump_shot": ["make_jumper"]}.get(kind)
    try:
        r = simulate(required_event=f"shot_start:{kind}", duration=8 if oc else 7, seed=seed, fps=FPS,
                     max_event_attempts=10 if oc else 3, outcomes=oc)
    except Exception as e:  # keep the batch going
        return f"{kind} seed {seed}: failed ({type(e).__name__}: {str(e)[:80]})"
    fs, ev, g = r["frames"], r["events"], r["game"]
    st = next(e for e in ev if e["type"] == "shot_start" and e["attrs"].get("kind") == kind)
    h = st["player"]
    p = g.people[h]
    path = f"{out}_s{seed}.npz"
    np.savez_compressed(
        path, joints=np.stack([f["joints"][h] for f in fs]).astype(np.float32),
        ball=np.stack([f["ball_pos"] for f in fs]).astype(np.float32),
        air=np.array([f["airborne"][h] for f in fs], bool), contact=np.stack([f["foot_contact"][h] for f in fs]).astype(bool),
        holder=np.array([f["ball_holder"] == h for f in fs], bool), events=json.dumps([e for e in ev if e.get("player") == h]),
        gather=st["frame"], kind=kind, seed=seed, left_handed=bool(p.left_handed),
        height=float(getattr(p.body, "height", np.nan)), fps=FPS)
    return f"{kind} seed {seed}: pid {h} gather f{st['frame']} -> {path}"


def cmd_capture(a):
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    jobs = [(a.kind, int(s), a.out) for s in a.seeds.split(",")]
    with get_context("spawn").Pool(min(len(jobs), max(1, (os.cpu_count() or 2) - 1))) as pool:
        for line in pool.imap(_capture_one, jobs):
            print(line, flush=True)


# ======================================================================================================================
# loading: every series becomes a dict with t (s from gather), joints [T,29,3] in its drive frame, events, contact,
# air, ball, optional bone-mode hands
# ======================================================================================================================
def drive_frame(o_xy, x_dir):
    x = nrm(np.asarray(x_dir, float)); y = np.array([-x[1], x[0]])

    def T(P):
        q = P[..., :2] - o_xy
        return np.stack([q @ x, q @ y, P[..., 2]], -1)
    return T


# Default offline Studio33 reference clips for 2D visual comparison (clip stem, extra_frames, time_scale).
REF_CLIPS = {
    "euro_step": ("366_CrossEurostepLongA", 1.5, 1.12),
    "layup": ("1557_LayupCA", None, 1.0),
    "finger_roll": ("1557_LayupCA", None, 1.0),
    "floater": ("1555_FloaterF", None, 1.0),
    "dunk": ("1443_DunkRA", None, 1.0),
    "dunk_onehand": ("1466_DunkCA", None, 1.0),
    "reverse_layup": ("1229_LayupRevCA", None, 1.0),
}


def ref_info(move):
    clip, extra, ts = REF_CLIPS.get(move, (None, None, 1.0))
    return dict(source=clip), dict(time=ts, space=1.0), (clip, extra) if clip else None


def mocap_window(npz_path, extra):
    """(gather frame, takeoff frame as float = last grounded frame or extended end) like the template builder."""
    from select_clips import features
    if extra is not None:                      # builder kept the whole clip and extended it to the takeoff
        n = len(np.load(npz_path)["joints"])
        return 0, n - 1 + extra
    f = features(Path(npz_path))
    return f["start"], float(f["takeoff"])


def load_mocap(clip, conv_dir, move, retime, bones_p, label):
    p = Path(clip) if str(clip).endswith(".npz") else Path(conv_dir) / f"{clip}.npz"
    d = np.load(p); jt = d["joints"].astype(float); fps = float(d["fps"])
    extra = None
    if move:
        _, rt, mv = ref_info(move)
        extra = mv[1] if mv and mv[0] == p.stem else None
        ts = rt["time"] if retime is None else retime
    else:
        ts = 1.0 if retime is None else retime
    g0, take = mocap_window(p, extra)
    floor = np.percentile(np.minimum(jt[:, J["l_toe"], 2], jt[:, J["r_toe"], 2]), 2)
    jt[..., 2] -= floor
    k_to = min(int(round(take)), len(jt) - 1)
    T = drive_frame(jt[g0, J["pelvis"], :2], jt[k_to, J["pelvis"], :2] - jt[g0, J["pelvis"], :2])
    P = T(jt)
    t = (np.arange(len(jt)) - g0) / fps * ts
    con = _contacts(jt, fps)
    ev = {"gather": 0.0, "takeoff": (take - g0) / fps * ts}
    if take > len(jt) - 1:
        ev["clip end"] = (len(jt) - 1 - g0) / fps * ts
    # hand peak after takeoff (no ball in the clip)
    w = np.maximum(jt[:, J["l_wrist"], 2], jt[:, J["r_wrist"], 2])
    if k_to + 2 < len(jt):
        ev["hand peak"] = (k_to + int(np.argmax(w[k_to:])) - g0) / fps * ts
    air = ~con.any(1); air[: max(k_to + 1, 0)] = False
    S = dict(name=label, kind="mocap", t=t, P=P, contact=con, air=air, ball=None, holder=np.zeros(len(t), bool),
             events=ev, retime=ts, height=float(d["height"]), source=p.stem, bones=None, rawfps=fps)
    if bones_p:
        S["bones"] = _s33_bones(bones_p, T, floor, g0, fps, ts)
    return S


def _contacts(jt, fps, h=0.04, v=0.9):
    floor = jt[:, [J["l_toe"], J["r_toe"], J["l_heel"], J["r_heel"]], 2].min()
    out = []
    for sd in "lr":
        toe, heel = jt[:, J[sd + "_toe"]], jt[:, J[sd + "_heel"]]
        sole = np.minimum(toe[:, 2], heel[:, 2]) - floor
        mid = 0.5 * (toe + heel)
        sp = np.r_[0.0, np.linalg.norm(np.diff(mid[:, :2], axis=0), axis=1) * fps]
        out.append((sole < h) & (sp < v))
    return np.stack(out, 1)


def _s33_bones(path, T, floor, g0, fps, ts):
    d = np.load(path)
    names = [str(n).replace("Bip001 ", "") for n in d["names"]]
    parents = [str(p).replace("Bip001 ", "") for p in d["parents"]]
    H = d["head"].astype(float).copy(); H[..., 2] -= floor
    frames = np.asarray(d["frames"]) if "frames" in d.files else np.arange(len(H))
    frames = frames - frames[0]          # dump frame k = clip frame frames[k] (dumps start at the clip's first frame)
    Hm = T(H)
    g = lambda n: Hm[:, names.index(n)]
    lm = {}
    for sd, S in (("l", "L"), ("r", "R")):
        lm[sd] = dict(sh=g(f"{S} UpperArm"), el=g(f"{S} Forearm"), wr=g(f"{S} Hand"), ind=g(f"{S} Finger1"),
                      mid=g(f"{S} Finger2"), pin=g(f"{S} Finger4"), thb=g(f"{S} Finger0"), tipm=g(f"{S} Finger22"))
        lm[sd]["fingers"] = np.stack([np.stack([g(c) for c in (f"{S} Finger{k}", f"{S} Finger{k}1", f"{S} Finger{k}2", f"{S} Finger{k}Nub")], -2)
                                      for k in range(5)], -3)
    lm["pelvis"], lm["neck"], lm["chest"] = g("Pelvis"), g("Neck"), g("Spine2")
    segs = [(names.index(p), i) for i, p in enumerate(parents) if p in names]
    hand = [("Finger" in n or "Hand" in n) for n in names]
    side = ["l" if n.startswith("L ") else "r" if n.startswith("R ") else "c" for n in names]
    return dict(t=(frames - g0) / fps * ts, lm=lm, pts=Hm, segs=segs, hand=hand, side=side)


def _sim_arrays(src):
    """Capture npz or clip dir -> dict(joints [T,29,3], ball, air, contact, holder, events, gather, left_handed, height)."""
    if os.path.isdir(src):
        g = np.load(f"{src}/gt.npz"); s = json.load(open(f"{src}/scene.json"))
        kind = os.environ.get("MOVEFIGS_KIND")
        st = next(e for e in s["events"] if e["type"] == "shot_start" and (kind is None or e["attrs"].get("kind") == kind))
        pid = st["player"]; k = [p["pid"] for p in s["people"]].index(pid)
        meta = s["people_meta"][k] if isinstance(s["people_meta"], list) else s["people_meta"][str(pid)]
        return dict(joints=g["joints"][:, k].astype(float), ball=g["ball_pos"].astype(float), air=g["airborne"][:, k].astype(bool),
                    contact=g["foot_contact"][:, k].astype(bool), holder=g["ball_holder"] == pid,
                    events=[e for e in s["events"] if e.get("player") == pid], gather=st["frame"], pid=pid,
                    left_handed=bool(meta.get("left_handed")), height=float(meta.get("height", np.nan)), kind=st["attrs"].get("kind"))
    d = np.load(src)
    return dict(joints=d["joints"].astype(float), ball=d["ball"].astype(float), air=d["air"], contact=d["contact"], holder=d["holder"],
                events=json.loads(str(d["events"])), gather=int(d["gather"]), pid=None, left_handed=bool(d["left_handed"]),
                height=float(d["height"]), kind=str(d["kind"]))


def load_sim(spec, label):
    src, _, bones_p = spec.partition("@")
    A = _sim_arrays(src)
    jt, f0 = A["joints"], A["gather"]
    air = A["air"]
    toff = f0 + int(np.argmax(air[f0:])) if air[f0:].any() else len(jt) - 1     # first airborne frame
    take = max(toff - 1, f0)                                                      # last grounded frame (= builder)
    T = drive_frame(jt[f0, J["pelvis"], :2], jt[toff, J["pelvis"], :2] - jt[f0, J["pelvis"], :2])
    t = (np.arange(len(jt)) - f0) / FPS
    ev = {"gather": 0.0, "takeoff": (take - f0) / FPS}
    shot = next((e for e in A["events"] if e["type"] == "shot" and e["frame"] >= f0), None)
    if shot:
        ev["release"] = (shot["frame"] - f0) / FPS
    land = toff + int(np.argmax(~air[toff:])) if (~air[toff:]).any() else None
    if land and land > toff:
        ev["landing"] = (land - f0) / FPS
    S = dict(name=label, kind="sim", t=t, P=T(jt), contact=A["contact"] & ~air[:, None], air=air, ball=T(A["ball"]), holder=A["holder"],
             events=ev, height=A["height"], left_handed=A["left_handed"], bones=None, release_f=shot["frame"] if shot else None)
    if bones_p:
        S["bones"] = _sim_bones(bones_p, A["pid"] if A["pid"] is not None else 0, T, f0)
    return S


def _sim_bones(path, pid, T, f0):
    b = np.load(path); bn = [str(n) for n in b[f"p{pid}_names"]]; L = b[f"p{pid}_len"]; mw = b[f"p{pid}_mw"]
    frames = np.asarray(b["frames"])
    M = np.einsum("ij,tbjk->tbik", mw, np.stack([b[f"p{pid}_f{f}"] for f in frames]))
    head = T(M[..., :3, 3]); tail = T(M[..., :3, 3] + M[..., :3, 1] * L[None, :, None])
    G = lambda n: head[:, bn.index(n)]
    lm = {"pelvis": G("pelvis"), "neck": G("neck_01"), "chest": G("spine_03")}
    for sd in "lr":
        lm[sd] = dict(sh=G(f"upperarm_{sd}"), el=G(f"lowerarm_{sd}"), wr=G(f"hand_{sd}"), ind=G(f"index_01_{sd}"),
                      mid=G(f"middle_01_{sd}"), pin=G(f"pinky_01_{sd}"), thb=G(f"thumb_01_{sd}"), tipm=G(f"middle_03_{sd}"))
        lm[sd]["fingers"] = np.stack([np.stack([G(f"{f}_01_{sd}"), G(f"{f}_02_{sd}"), G(f"{f}_03_{sd}"), tail[:, bn.index(f"{f}_03_{sd}")]], -2)
                                      for f in ("thumb", "index", "middle", "ring", "pinky")], -3)
    nb = len(bn)
    segs = [(i, nb + i) for i, n in enumerate(bn) if n != "Root"]
    hand = [n.startswith(("hand_", "thumb", "index", "middle", "ring", "pinky")) for n in bn] * 2
    side = ["l" if n.endswith("_l") else "r" if n.endswith("_r") else "c" for n in bn] * 2
    return dict(t=(frames - f0) / FPS, lm=lm, pts=np.concatenate([head, tail], 1), segs=segs, hand=hand, side=side)


# ---------------- handedness ------------------------------------------------------------------------------------------
def finishing_hand(S):
    P, t = S["P"], S["t"]
    if S["kind"] == "sim" and S["release_f"] is not None and S["ball"] is not None:
        i = S["release_f"]
        dl, dr = (np.linalg.norm(P[i, J[f"{s}_hand"]] - S["ball"][i]) for s in "lr")
        if abs(dl - dr) > 0.04:
            return "l" if dl < dr else "r"
    after = t >= S["events"]["takeoff"]
    if after.sum() < 2:
        after = t >= 0
    zl, zr = P[after, J["l_wrist"], 2], P[after, J["r_wrist"], 2]
    k = int(np.argmax(np.maximum(zl, zr)))
    if abs(zl[k] - zr[k]) < 0.10:
        return None                                    # two hands
    return "l" if zl[k] > zr[k] else "r"


SWAP = [J[n.replace("l_", "r_", 1)] if n.startswith("l_") else J[n.replace("r_", "l_", 1)] if n.startswith("r_") else J[n] for n in NAMES]


def mirror(S):
    flip = lambda X: X * np.array([1.0, -1.0, 1.0])
    S["P"] = flip(S["P"][:, SWAP]); S["contact"] = S["contact"][:, ::-1]
    if S["ball"] is not None:
        S["ball"] = flip(S["ball"])
    B = S["bones"]
    if B:
        lm = B["lm"]
        for k in ("pelvis", "neck", "chest"):
            lm[k] = flip(lm[k])
        l, r = lm["l"], lm["r"]
        lm["l"], lm["r"] = {k: flip(v) for k, v in r.items()}, {k: flip(v) for k, v in l.items()}
        B["pts"] = flip(B["pts"]); B["side"] = [{"l": "r", "r": "l"}.get(s, s) for s in B["side"]]
    S["mirrored"] = True


# ======================================================================================================================
# metrics
# ======================================================================================================================
def arm_landmarks(S):
    """Per side dict(sh, el, wr, hd[, ind, mid, pin, tipm]) + trunk landmarks, on the series' own time base."""
    if S["bones"]:
        B = S["bones"]; return B["lm"], B["t"]
    P = S["P"]; g = lambda n: P[:, J[n]]
    lm = {"pelvis": g("pelvis"), "neck": g("neck"), "chest": g("chest")}
    for sd in "lr":
        lm[sd] = dict(sh=g(f"{sd}_shoulder"), el=g(f"{sd}_elbow"), wr=g(f"{sd}_wrist"), hd=g(f"{sd}_hand"))
    return lm, S["t"]


def trunk(lm):
    up = nrm(lm["neck"] - lm["pelvis"])
    left = lm["l"]["sh"] - lm["r"]["sh"]; left = nrm(left - up * dot(left, up)[..., None])
    return np.cross(left, up), left, up


def signed(a, b, axis):
    return np.degrees(np.arctan2(dot(np.cross(a, b), axis), dot(a, b)))


def arm_metrics(lm, sd):
    fwd, left, up = trunk(lm); A = lm[sd]; out_dir = left if sd == "l" else -left
    ua, fa = A["el"] - A["sh"], A["wr"] - A["el"]
    m = {"flex": ang(ua, fa)}
    u = nrm(ua)
    m["abd"] = np.degrees(np.arctan2(dot(u, out_dir), -dot(u, up)))
    m["flexF"] = np.degrees(np.arctan2(dot(u, fwd), -dot(u, up)))
    axis = nrm(A["wr"] - A["sh"])
    e = nrm(ua - axis * dot(ua, axis)[..., None])
    # old euro-pilot swivel: 0 = elbow down along the trunk, 90 = straight out sideways (sign: + out)
    ref = -up - axis * dot(-up, axis)[..., None]
    deg = np.linalg.norm(ref, axis=-1) < 0.2
    ref = np.where(deg[:, None], -fwd - axis * dot(-fwd, axis)[..., None], ref); ref = nrm(ref)
    m["swivel"] = np.degrees(np.arccos(np.clip(dot(ref, e), -1, 1))) * np.where(dot(e, out_dir) >= 0, 1, -1)
    # scorecard / steady_elbows flare: asin(elbow dir . outward); undefined for a straight arm
    m["flare"] = np.where(m["flex"] < 12, np.nan, np.degrees(np.arcsin(np.clip(dot(e, out_dir), -1, 1))))
    m["ratio"] = np.linalg.norm(ua, axis=-1) / np.linalg.norm(fa, axis=-1)
    m["hand_up"] = dot(A["wr"] - lm["chest"], up)
    if "mid" in A:                                     # bone mode: palm frame from the knuckles
        hy = nrm(A["mid"] - A["wr"]); across = nrm(A["ind"] - A["pin"])
        palm = nrm(np.cross(hy, across)) * (1 if sd == "l" else -1)
        fa_n = nrm(fa)
        m["wbend"] = ang(fa, A["mid"] - A["wr"])
        m["wflex"] = np.degrees(np.arctan2(-dot(fa_n, palm), dot(fa_n, hy)))
        m["wdev"] = np.degrees(np.arctan2(-dot(fa_n, across), dot(fa_n, hy)))
        elbow_n = nrm(np.cross(nrm(ua), fa_n)); n0 = elbow_n if sd == "l" else -elbow_n
        p_perp = nrm(palm - fa_n * dot(palm, fa_n)[..., None])
        m["pron"] = (1 if sd == "l" else -1) * signed(n0, p_perp, fa_n); m["pron"][m["flex"] < 25] = np.nan
    else:
        m["wbend"] = ang(fa, A["hd"] - A["wr"])
        m["wflex"] = m["wdev"] = m["pron"] = np.full(len(fa), np.nan)
    return m


def body_metrics(S):
    P = S["P"]; g = lambda n: P[:, J[n]]
    up = nrm(g("neck") - g("pelvis"))
    m = {"knee_l": ang(g("l_knee") - g("l_hip"), g("l_ankle") - g("l_knee")),
         "knee_r": ang(g("r_knee") - g("r_hip"), g("r_ankle") - g("r_knee")),
         "trunk": np.degrees(np.arctan2(up[:, 0], up[:, 2])),             # + = leaning forward along the drive
         "trunk_side": np.degrees(np.arctan2(up[:, 1], up[:, 2])),
         "pelvis_z": g("pelvis")[:, 2]}
    ax = g("head_top") - (g("l_ankle") + g("r_ankle")) / 2
    m["tilt"] = np.degrees(np.arctan2(np.linalg.norm(ax[:, :2], axis=-1), ax[:, 2]))
    hip = g("l_hip") - g("r_hip")
    m["hip_tilt"] = np.degrees(np.arctan2(hip[:, 2], np.linalg.norm(hip[:, :2], axis=-1)))   # + = left hip higher
    return m


def series_metrics(S):
    lm, t = arm_landmarks(S)
    return dict(t_arm=t, l=arm_metrics(lm, "l"), r=arm_metrics(lm, "r"), body=body_metrics(S))


# ======================================================================================================================
# figures
# ======================================================================================================================
def style(ax):
    ax.set_facecolor(SURF); ax.grid(axis="y", color=GRID, lw=0.7); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8.5)


ARM_COLS = [("flex", "elbow bend", None), ("flexF", "upper arm raised forward", None),
            ("flare", "elbow out-angle", (-90, 60, "overhead cap")), ("wdev", "wrist side bend", (-35, 20, "normal range")),
            ("wbend", "hand vs forearm bend", (0, 85, "joint limit")), ("ratio", "upper arm / forearm", (1.15, 1.30, "human range"))]
BODY_COLS = [("knee_l", "Left knee bend", None), ("knee_r", "Right knee bend", None),
             ("trunk", "Trunk lean (+ forward)", None), ("pelvis_z", "Pelvis height (m)", None),
             ("tilt", "Body tilt, ankles to head", (0, 18, "flight gate")), ("hip_tilt", "Hip tilt (+ left hip up)", (-10, 10, "level"))]


def _end(S):
    ev = S["events"]
    return max(ev.get("landing", ev.get("release", 0)) + 0.1, ev.get("hand peak", 0) + 0.1, ev["takeoff"] + 0.4)


def chart_arms(series, M, out, title, legs, swivel=False):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    arm_cols = [("swivel", "elbow direction (swivel)", None) if c[0] == "flare" and swivel else c for c in ARM_COLS]
    cols = [c for c in arm_cols if any(np.isfinite(M[i]["r"][c[0]]).any() for i in range(len(series)))]
    rows = [("l", "Left "), ("r", "Right ")] + ([("body", "")] if legs else [])
    xmax = min(max(_end(S) for S in series), 2.5)
    ncol = max(len(cols), len(BODY_COLS) if legs else 0)
    fig, axes = plt.subplots(len(rows), ncol, figsize=(3.6 * ncol + 1, 3.9 * len(rows) + 1.2), dpi=100, facecolor=SURF, squeeze=False)
    fig.subplots_adjust(left=0.04, right=0.97, top=1 - 1.25 / (3.9 * len(rows) + 1.2), bottom=0.07, hspace=0.5, wspace=0.32)
    for r, (sd, pre) in enumerate(rows):
        spec = BODY_COLS if sd == "body" else cols
        for c in range(ncol):
            ax = axes[r, c]
            if c >= len(spec):
                ax.axis("off"); continue
            key, name, band = spec[c]
            style(ax); ax.set_title(pre + name, loc="left", color=INK, fontsize=10, pad=7)
            if band:
                ax.axhspan(band[0], band[1], color=BAND, zorder=0)
                ax.text(-0.22, band[1], band[2], color=INK2, fontsize=8, va="top")
            ax.axvline(0, color=MUTED, lw=0.8, ls=":")
            for i, S in enumerate(series):
                col = SERIES_COL[i % len(SERIES_COL)]
                if sd == "body":
                    t, y = S["t"], M[i]["body"][key].copy()
                else:
                    t, y = M[i]["t_arm"], M[i][sd][key].copy()
                    if key == "swivel":
                        ok = np.isfinite(y); y[ok] = np.degrees(np.unwrap(np.radians(y[ok])))
                    elif key == "flexF":
                        y = np.where(y < -90, y + 360, y)          # past overhead reads 180-270, not -180
                m = (t >= -0.25) & (t <= _end(S) + 2e-3) & np.isfinite(y)
                if not m.any():
                    continue
                ax.plot(t[m], y[m], color=col, lw=1.8)
                for evn, mk in (("takeoff", "o"), ("release", "s")):
                    if evn in S["events"]:
                        j = int(np.argmin(np.abs(t - S["events"][evn])))
                        if m[j]:
                            ax.plot([t[j]], [y[j]], mk, ms=5, color=col, mec=SURF, mew=1.3, zorder=4)
            ax.set_xlim(-0.25, xmax); ax.set_xlabel("seconds from the gather", color=MUTED, fontsize=8.5)
    fig.suptitle(title, x=0.04, ha="left", color=INK, fontsize=15, y=0.995)
    notes = []
    for S in series:
        bits = [S["name"] + ":"]
        if S["kind"] == "mocap":
            bits.append(f"clip {S['source']} played {S['retime']:.2f}x slower" if abs(S["retime"] - 1) > 1e-3 else f"clip {S['source']} at clip speed")
        bits.append("bone landmarks" if S["bones"] else "29 joints")
        if S.get("mirrored"):
            bits.append("mirrored to right-handed")
        notes.append(" ".join(bits))
    fig.text(0.04, 1 - 0.85 / (3.9 * len(rows) + 1.2),
             "Degrees. Elbow bend 0 = straight. Upper arm raised: 0 = hanging, 90 = forward, 180 = overhead. "
             + ("Elbow direction (swivel): 0 = down, 90 = straight out sideways (+ out; undefined for a vertical arm). " if swivel else
                "Elbow out-angle: 0 = elbow in the body's front-back plane (down or forward), 90 = straight out sideways, - = in; scorecard / steady_elbows measure. ")
             + "Wrist side bend: + thumb side (bone mode only).\nDot = takeoff (last grounded frame), square = release. Right = finishing arm. Shaded = typical human range / gate.  "
             + " · ".join(notes), color=INK2, fontsize=9.5)
    fig.legend([Line2D([], [], color=SERIES_COL[i % 5], lw=2) for i in range(len(series))], [S["name"] for S in series],
               loc="upper right", bbox_to_anchor=(0.97, 0.998), ncol=len(series), frameon=False, fontsize=10, labelcolor=INK2)
    fig.savefig(out, facecolor=SURF); plt.close(fig); print("saved", out)


def sample(t_arr, X, t, hold=False):
    """Linear interpolation of X[T,...] at time t; None outside the series (hold=True clamps)."""
    if X is None:
        return None
    if not hold and (t < t_arr[0] - 1e-6 or t > t_arr[-1] + 1e-6):
        return None
    k = np.clip(np.searchsorted(t_arr, t) - 1, 0, len(t_arr) - 2)
    a = np.clip((t - t_arr[k]) / max(t_arr[k + 1] - t_arr[k], 1e-9), 0, 1)
    return X[k] * (1 - a) + X[k + 1] * a


def implied_ball(pts, r=R_BALL):
    c = pts.mean(0)
    for _ in range(30):
        d = pts - c; dist = np.linalg.norm(d, axis=-1, keepdims=True)
        c = c + (d / np.maximum(dist, 1e-9) * (dist - r)).mean(0)
    return c


def snapshots(series, times, out, title):
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(4.6 * len(times), 4.6 * len(series) + 0.6), dpi=80, facecolor=SURF)
    u, w = np.mgrid[0:2 * np.pi:20j, 0:np.pi:10j]
    for r, S in enumerate(series):
        for c, t in enumerate(times):
            ax = fig.add_subplot(len(series), len(times), r * len(times) + c + 1, projection="3d")
            ax.set_facecolor(SURF)
            B = S["bones"]
            ball, implied = None, False
            if B:
                P = sample(B["t"], B["pts"], t)
                if P is not None:
                    for s0, s1 in B["segs"]:
                        hd = B["hand"][s1]
                        ax.plot(*P[[s0, s1]].T, color=SIDE_COL.get(B["side"][s1], "#333") if hd else "#333", lw=1.2 if hd else 2.3)
                    if S["kind"] == "mocap":
                        F = np.concatenate([sample(B["t"], B["lm"][sd]["fingers"], t)[:, 1:].reshape(-1, 3) for sd in "lr"])
                        ball, implied = implied_ball(F), True
            else:
                P = sample(S["t"], S["P"], t)
                if P is not None:
                    for a, b in SKEL_BONES:
                        sd = "l" if a.startswith("l_") or b.startswith("l_") else "r" if a.startswith("r_") or b.startswith("r_") else None
                        hd = b.endswith("_hand")
                        ax.plot(*P[[J[a], J[b]]].T, color=SIDE_COL[sd] if sd else "#333", lw=4 if hd else 2.3, alpha=1.0)
            if S["ball"] is not None and P is not None:
                ball = sample(S["t"], S["ball"], t)
            if P is None:
                ax.text2D(0.5, 0.5, "no data", transform=ax.transAxes, ha="center", color=MUTED)
                ax.set_axis_off(); ax.set_title(f"{S['name'][:28]}  t={t:+.2f}", fontsize=11); continue
            if ball is not None:
                ax.plot_wireframe(ball[0] + R_BALL * np.cos(u) * np.sin(w), ball[1] + R_BALL * np.sin(u) * np.sin(w),
                                  ball[2] + R_BALL * np.cos(w), color="#8a56c9", lw=0.4, linestyles="--" if implied else "-")
            top = P[:, 2] > np.percentile(P[:, 2], 40)
            ctr = P[top].mean(0)
            if ball is not None and np.linalg.norm(ball - ctr) < 1.2:
                ctr = 0.75 * ctr + 0.25 * ball
            ax.set_xlim(ctr[0] - 0.7, ctr[0] + 0.7); ax.set_ylim(ctr[1] - 0.7, ctr[1] + 0.7); ax.set_zlim(ctr[2] - 0.7, ctr[2] + 0.7)
            ax.set_box_aspect((1, 1, 1)); ax.view_init(elev=15, azim=-35)
            ax.tick_params(labelsize=7, colors=MUTED)
            phase = "airborne" if (S["kind"] == "sim" and sample(S["t"], S["air"].astype(float), t, True) > 0.5) else ""
            ax.set_title(f"{S['name'][:28]}  t={t:+.2f} {phase}", fontsize=11, color=INK)
    fig.suptitle(title + "  ·  left blue, right orange; purple sphere = ball (dashed = fitted to the mocap fingers; the mocap has no ball)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    plt.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(out, facecolor=SURF); plt.close(fig); print("saved", out)


def skeleton_frame(series, t, out, title, t0=-0.2):
    import matplotlib.pyplot as plt
    n = len(series)
    fig, axes = plt.subplots(2, n, figsize=(6.4 * n, 10.8), dpi=100, facecolor=SURF, squeeze=False,
                             gridspec_kw=dict(hspace=0.22, wspace=0.10))
    fig.subplots_adjust(left=0.03, right=0.99, top=0.91, bottom=0.07)
    for c, S in enumerate(series):
        tt = S["t"]
        P = sample(tt, S["P"], t)
        con = sample(tt, S["contact"].astype(float), t, True) > 0.5 if P is not None else None
        for r, view in enumerate(("side", "rim")):
            ax = axes[r, c]; ai = 0 if view == "side" else 1
            ax.set_facecolor(SURF); ax.set_aspect("equal"); ax.grid(color=GRID, lw=0.6)
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.tick_params(colors=MUTED, labelsize=8); ax.axhline(0, color=INK2, lw=1.2, zorder=1)
            Pc = P if P is not None else sample(tt, S["P"], t, True)
            cx = Pc[J["pelvis"], ai]
            ax.set_xlim(cx - 1.6, cx + 1.6); ax.set_ylim(-0.05, 2.75)
            if P is not None:
                m = (tt >= t0) & (tt <= t + 1e-6)
                for jn, col in (("pelvis", INK2), ("l_ankle", SIDE_COL["l"]), ("r_ankle", SIDE_COL["r"]), ("l_wrist", SIDE_COL["l"]), ("r_wrist", SIDE_COL["r"])):
                    tr = S["P"][m, J[jn]]
                    ax.plot(tr[:, ai], tr[:, 2], color=col, lw=1, alpha=0.35 if "wrist" not in jn else 0.2, zorder=1, ls="-" if "wrist" not in jn else "--")
                for a, b in SKEL_BONES:
                    sd = "l" if a.startswith("l_") or b.startswith("l_") else "r" if a.startswith("r_") or b.startswith("r_") else None
                    p, q = P[J[a]], P[J[b]]
                    ax.plot([p[ai], q[ai]], [p[2], q[2]], color=SIDE_COL[sd] if sd else INK, lw=3 if sd else 3.5, solid_capstyle="round", zorder=3)
                hd = P[J["head_top"]] * 0.35 + P[J["neck"]] * 0.65
                ax.add_patch(plt.Circle((hd[ai], hd[2]), 0.11, fc=SURF, ec=INK, lw=2.5, zorder=4))
                for i, sd in enumerate("lr"):
                    if con[i]:
                        toe, heel = P[J[sd + "_toe"]], P[J[sd + "_heel"]]
                        ax.plot([heel[ai], toe[ai]], [0, 0], color=SIDE_COL[sd], lw=9, alpha=0.45, solid_capstyle="round", zorder=2)
                if S["ball"] is not None:
                    bl = sample(tt, S["ball"], t)
                    ax.add_patch(plt.Circle((bl[ai], bl[2]), R_BALL, fc="none", ec="#8a56c9", lw=1.6, zorder=5))
            if r == 0:
                ax.set_title(S["name"], color=INK, fontsize=15, loc="left")
                ev = S["events"]
                if P is None:
                    status = "before the clip" if t < tt[0] else "clip ended"
                elif t >= ev.get("landing", 9e9):
                    status = "landed"
                elif t > ev["takeoff"] + 1e-6:
                    status = "airborne"
                else:
                    status = "grounded"
                ax.text(0.98, 0.95, status, transform=ax.transAxes, ha="right", va="top", color=INK2, fontsize=11)
                ax.set_xlabel("along the drive (m)", color=MUTED, fontsize=9)
            else:
                ax.set_xlabel("across the drive (m), seen from the rim", color=MUTED, fontsize=9)
    fig.suptitle(f"{title}  ·  t = {t:+.2f} s from gather  ·  same scale, own drive frame; left limbs blue, right orange; floor bars = planted foot; dashed = wrist paths",
                 color=INK, fontsize=13, x=0.01, ha="left", y=0.985)
    notes = []
    for S in series:
        s = f"{S['name']}: takeoff {S['events']['takeoff']:+.2f} s"
        if "release" in S["events"]:
            s += f", release {S['events']['release']:+.2f} s"
        if S["kind"] == "mocap":
            s += f" (clip {S['source']}, x{S['retime']:.2f} time)"
        if S.get("mirrored"):
            s += ", mirrored"
        notes.append(s)
    fig.text(0.01, 0.012, " · ".join(notes), color=INK2, fontsize=10)
    fig.savefig(out, facecolor=SURF); plt.close(fig)


def print_table(series, M, times):
    print("\nper time (deg; L|R): elbow bend, upper arm fwd, elbow dir (swivel), flare, hand bend | knee L|R, trunk, pelvis z, tilt")
    for t in times:
        for i, S in enumerate(series):
            ta = M[i]["t_arm"]; k = int(np.argmin(np.abs(ta - t)))
            kb = int(np.argmin(np.abs(S["t"] - t)))
            if abs(ta[k] - t) > 0.03 or abs(S["t"][kb] - t) > 0.03:
                continue
            a = lambda c: f"{M[i]['l'][c][k]:+5.0f}|{M[i]['r'][c][k]:<+5.0f}"
            b = M[i]["body"]
            print(f"{t:+5.2f} {S['name'][:14]:14} {a('flex')} {a('flexF')} {a('swivel')} {a('flare')} {a('wbend')} | "
                  f"{b['knee_l'][kb]:4.0f}|{b['knee_r'][kb]:<4.0f} {b['trunk'][kb]:+4.0f} {b['pelvis_z'][kb]:.2f} {b['tilt'][kb]:4.0f}")
        print()


def cmd_figs(a):
    import matplotlib
    matplotlib.use("Agg")
    os.makedirs(a.out, exist_ok=True)
    series = []
    if not a.no_mocap:
        clip = a.s33
        if clip is None:
            data, _, _ = ref_info(a.move)
            clip = data["source"]
        series.append(load_mocap(clip, a.conv, a.move, a.retime, a.s33_bones, a.s33_label))
    for spec in a.sim:
        label, _, src = spec.partition("=")
        series.append(load_sim(src, label))
    for S in series:
        S["hand"] = finishing_hand(S)
        if not a.no_mirror and S["hand"] == "l":
            mirror(S)
        print(f"{S['name']}: finishing hand {S['hand']}{' (mirrored)' if S.get('mirrored') else ''}, events "
              + ", ".join(f"{k} {v:+.2f}" for k, v in S["events"].items()))
    M = [series_metrics(S) for S in series]
    name = a.title or (a.move or "move").replace("_", " ").capitalize()
    tag = a.tag or (a.move or "move")
    np.save(f"{a.out}/{tag}_metrics.npy", dict(series=[{k: v for k, v in S.items() if k not in ("bones",)} for S in series], metrics=M), allow_pickle=True)
    chart_arms(series, M, f"{a.out}/{tag}_arms.png", f"{name}: arms{' and legs' if a.legs else ''} vs Studio33", a.legs, a.swivel)
    snaps = [float(x) for x in a.snap.split(",")]
    snapshots(series, snaps, f"{a.out}/{tag}_snap3d.png", f"{name}: skeleton, hands and ball")
    for t in [float(x) for x in a.at.split(",")] if a.at else []:
        p = f"{a.out}/{tag}_skel_{t:+.2f}.png"; skeleton_frame(series, t, p, f"{name}, skeletons"); print("saved", p)
    if a.frames:
        os.makedirs(f"{a.out}/{tag}_skel", exist_ok=True)
        t1 = max(_end(S) for S in series)
        times = np.arange(round(-0.2 * FPS), round(t1 * FPS) + 1) / FPS
        for k, t in enumerate(times):
            skeleton_frame(series, t, f"{a.out}/{tag}_skel/{k:04d}.png", f"{name}, skeletons")
        print("wrote", len(times), "frames to", f"{a.out}/{tag}_skel")
    print_table(series, M, np.round(np.arange(0.0, 1.21, 0.1), 2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--kind", required=True); c.add_argument("--seeds", required=True)
    c.add_argument("--out", required=True, help="path prefix; writes <out>_s<seed>.npz")
    f = sub.add_parser("figs")
    f.add_argument("--move", help="template name: Studio33 source clip + retime")
    f.add_argument("--s33", help="converted clip name or npz (default: the template's source)")
    f.add_argument("--s33-bones", help="s33_dump_bones npz for bone mode")
    f.add_argument("--s33-label", default="Studio33")
    f.add_argument("--conv", default=str(ROOT / "out/_dev/studio33/converted"))
    f.add_argument("--retime", type=float, help="override the Studio33 time scale")
    f.add_argument("--no-mocap", action="store_true")
    f.add_argument("--sim", action="append", default=[], help="Label=<capture.npz | clip dir>[@<export_bones.npz>]")
    f.add_argument("--out", required=True); f.add_argument("--tag"); f.add_argument("--title")
    f.add_argument("--legs", action="store_true", help="add knee / trunk / pelvis / tilt panels")
    f.add_argument("--snap", default="0,0.2,0.4,0.6"); f.add_argument("--at", default="")
    f.add_argument("--frames", action="store_true", help="skeleton frame per 1/30 s for a video")
    f.add_argument("--no-mirror", action="store_true")
    f.add_argument("--swivel", action="store_true", help="old euro-pilot elbow swivel panel instead of the flare")
    a = ap.parse_args()
    (cmd_capture if a.cmd == "capture" else cmd_figs)(a)


if __name__ == "__main__":
    main()
