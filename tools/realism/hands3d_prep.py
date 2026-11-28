"""3D euro step comparison data incl. hands/fingers: Studio33 mocap (all Biped bones) vs sim render rigs (all MPFB bones).

Each body goes into its own drive frame (origin = pelvis at the gather on the floor, +x toward the pelvis at takeoff,
z up), t = 0 at the gather; the mocap is retimed x1.12 like the pilot. Writes <out>/hands3d.json (viewer data) and
<out>/hands3d_metrics.npz, and prints a hand/finger metric table.
usage: python hands3d_prep.py <repo> <s33_bones.npz> <pilot_clip> <pilot_bones.npz> <pg> <scripted_clip> <scripted_bones.npz> <sg> <out_dir>
"""
import json, os, sys
import numpy as np

repo, s33_p, pilot, pilot_b, pg, scripted, scripted_b, sg, out = sys.argv[1:10]
sys.path.insert(0, repo)
FPS, TS = 30, 1.12
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
T0, T1 = -0.25, 1.45
times = np.round(np.arange(round(T0 * FPS), round(T1 * FPS) + 1) / FPS, 4)


def drive_T(pelvis_xy0, pelvis_xy1):
    x = pelvis_xy1 - pelvis_xy0; x = x / np.linalg.norm(x); y = np.array([-x[1], x[0]])
    return lambda P: np.stack([(P[..., :2] - pelvis_xy0) @ x, (P[..., :2] - pelvis_xy0) @ y, P[..., 2]], -1)


# ---------------- Studio33: bones -> segments, hands -------------------------------------------------------------------
d = np.load(s33_p); names = [str(n).replace("Bip001 ", "") for n in d["names"]]; parents = [str(p).replace("Bip001 ", "") for p in d["parents"]]
H = d["head"].astype(float)
floor = np.percentile(H[:, [names.index("L Toe0Nub"), names.index("R Toe0Nub")], 2].min(1), 2)
H[..., 2] -= floor
pel = H[:, names.index("Pelvis")]
Tm = drive_T(pel[0, :2], pel[-1, :2]); Hm = Tm(H)
src_t = np.arange(len(Hm)) / FPS
m_t = src_t * TS                                   # mocap frame k plays at t = k/30*1.12


def s33_hand(P, sd):
    S = "L" if sd == "l" else "R"
    w = P[..., names.index(f"{S} Hand"), :]
    fing = []
    for k in range(5):
        ch = [f"{S} Finger{k}", f"{S} Finger{k}1", f"{S} Finger{k}2", f"{S} Finger{k}Nub"]
        fing.append(np.stack([P[..., names.index(c), :] for c in ch], -2))
    return w, np.stack(fing, -3)                   # [..,3], [..,5,4,3]


SKIP = {"Pelvis"}  # pelvis->spine drawn via parent links
m_segs = [(names.index(p), i) for i, p in enumerate(parents) if p and p in names and not names[i].startswith(("Bip001",))]


# ---------------- sim: posed MPFB bones -> segments, hands ------------------------------------------------------------
def sim_actor(clip, bones_p, f0):
    g = np.load(f"{clip}/gt.npz"); s = json.load(open(f"{clip}/scene.json"))
    pid = next(e for e in s["events"] if e["type"] == "shot_start")["player"]
    k = [p["pid"] for p in s["people"]].index(pid)
    air = g["airborne"][:, k].astype(bool); toff = f0 + int(np.argmax(air[f0:]))
    b = np.load(bones_p); bn = [str(n) for n in b[f"p{pid}_names"]]; L = b[f"p{pid}_len"]; mw = b[f"p{pid}_mw"]
    frames = list(b["frames"])
    M = np.stack([b[f"p{pid}_f{f}"] for f in frames])            # [T,nb,4,4] armature space
    M = np.einsum("ij,tbjk->tbik", mw, M)
    head = M[..., :3, 3]; tail = head + M[..., :3, 1] * L[None, :, None]   # column 1 already carries the y stretch
    jt = g["joints"][:, k].astype(float)
    Tr = drive_T(jt[f0, 0, :2], jt[toff, 0, :2])
    head, tail = Tr(head), Tr(tail)
    ball = Tr(g["ball_pos"].astype(float))
    holder = g["ball_holder"] == pid

    def hand(sd):
        w = head[:, bn.index(f"hand_{sd}")]
        fing = [np.stack([head[:, bn.index(f"{f}_01_{sd}")], head[:, bn.index(f"{f}_02_{sd}")],
                          head[:, bn.index(f"{f}_03_{sd}")], tail[:, bn.index(f"{f}_03_{sd}")]], -2) for f in FINGERS]
        return w, np.stack(fing, -3)
    segs = [i for i, n in enumerate(bn) if n != "Root"]
    ev = {e["type"]: e["frame"] for e in s["events"] if e.get("player") == pid and "frame" in e}
    return dict(head=head, tail=tail, segs=segs, names=bn, hand=hand, ball=ball, holder=holder, f0=f0, toff=toff,
                n=len(frames), events=ev, contact=g["foot_contact"][:, k].astype(bool), air=air)


P = sim_actor(pilot, pilot_b, int(pg)); Sx = sim_actor(scripted, scripted_b, int(sg))


# ---------------- metrics ---------------------------------------------------------------------------------------------
def trunk_frame(pelvis, neck, l_sh, r_sh):
    up = neck - pelvis; up /= np.linalg.norm(up, axis=-1, keepdims=True)
    left = l_sh - r_sh; left = left - up * np.sum(left * up, -1, keepdims=True); left /= np.linalg.norm(left, axis=-1, keepdims=True)
    fwd = np.cross(left, up)
    return np.stack([fwd, left, up], -2)            # rows: fwd, left, up


def angle(a, b):
    a = a / np.linalg.norm(a, axis=-1, keepdims=True); b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.degrees(np.arccos(np.clip(np.sum(a * b, -1), -1, 1)))


def hand_metrics(w, F, chest, Rt):
    """w [T,3], F [T,5,4,3]. Returns dict of per-frame metrics."""
    rel = np.einsum("tij,tj->ti", Rt, w - chest)                       # wrist in trunk frame (fwd, left, up)
    seg = np.diff(np.concatenate([w[:, None, None, :].repeat(5, 1), F], 2), axis=2)   # wrist->base, base->mid, mid->dist, dist->tip
    curl = angle(seg[:, :, :-1], seg[:, :, 1:]).sum(-1)                # total flexion per finger [T,5]
    spread = angle(F[:, 1, 1] - F[:, 1, 0], F[:, 4, 1] - F[:, 4, 0])
    # palm normal: (index base - wrist) x (pinky base - wrist), oriented to the palm side by the middle finger's curl
    a, b = F[:, 1, 0] - w, F[:, 4, 0] - w
    nrm = np.cross(a, b); nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    tipdir = F[:, 2, 3] - F[:, 2, 0]
    nrm *= np.sign(np.sum(nrm * tipdir, -1, keepdims=True) + 1e-9)     # palm faces where the fingers curl to
    nrm_t = np.einsum("tij,tj->ti", Rt, nrm)
    tip = np.einsum("tij,tj->ti", Rt, F[:, 2, 3] - chest)
    return dict(rel=rel, curl=curl, spread=spread, palm=nrm_t, palm_w=nrm, tip=tip,
                span=np.linalg.norm(F[:, 0, 3] - F[:, 4, 3], axis=-1))


def implied_ball(pts, r=0.1194):
    """Least-squares sphere centre with fixed radius through the given points [T,n,3]."""
    c = pts.mean(1)
    for _ in range(30):
        d = pts - c[:, None]; dist = np.linalg.norm(d, axis=-1, keepdims=True)
        res = dist - r
        c = c + (d / np.maximum(dist, 1e-9) * res).mean(1)
    return c, np.abs(np.linalg.norm(pts - c[:, None], axis=-1) - r).mean(1)


def actor_metrics(get, n):
    out = {}
    for sd in "lr":
        w, F = get(sd)
        out[sd] = (w, F)
    return out


res = {}
# mocap
mw_ = {sd: s33_hand(Hm, sd) for sd in "lr"}
chest_m = Hm[:, names.index("Spine2")]; Rt_m = trunk_frame(Hm[:, names.index("Pelvis")], Hm[:, names.index("Neck")],
                                                            Hm[:, names.index("L UpperArm")], Hm[:, names.index("R UpperArm")])
res["mocap"] = {sd: hand_metrics(*mw_[sd], chest_m, Rt_m) for sd in "lr"}
pts_m = np.concatenate([mw_["l"][1][:, :, 1:].reshape(len(Hm), -1, 3), mw_["r"][1][:, :, 1:].reshape(len(Hm), -1, 3)], 1)
res["mocap"]["ball"], res["mocap"]["ball_res"] = implied_ball(pts_m)
res["mocap"]["t"] = m_t
for key, A in (("pilot", P), ("scripted", Sx)):
    bn = A["names"]; h = A["head"]
    chest = h[:, bn.index("spine_03")]
    Rt = trunk_frame(h[:, bn.index("pelvis")], h[:, bn.index("neck_01")], h[:, bn.index("upperarm_l")], h[:, bn.index("upperarm_r")])
    res[key] = {sd: hand_metrics(*A["hand"](sd), chest, Rt) for sd in "lr"}
    res[key]["t"] = (np.arange(A["n"]) - A["f0"]) / FPS
    res[key]["ball_rel"] = np.einsum("tij,tj->ti", Rt, A["ball"] - chest)
    res[key]["Rt"], res[key]["chest"] = Rt, chest
res["mocap"]["ball_rel"] = np.einsum("tij,tj->ti", Rt_m, res["mocap"]["ball"] - chest_m)


def at(key, t):
    tt = res[key]["t"]; i = int(np.argmin(np.abs(tt - t)))
    return i if abs(tt[i] - t) < 0.02 else None


print("Hand metrics in the trunk frame (cm; fwd = in front of chest, left = toward the left shoulder, up = above chest bone)")
print("curl = total finger flexion summed over 3 joints incl. knuckle (deg, mean of index..pinky); thumb separate\n")
hdr = f"{'t':>5} {'actor':9} | {'L wrist fwd/left/up':>20} | {'R wrist fwd/left/up':>20} | {'wrist gap':>9} | {'curl L/R':>9} | {'thumb L/R':>9} | {'palms angle':>11} | {'ball fwd/left/up':>18}"
print(hdr); print("-" * len(hdr))
for t in np.round(np.arange(0.0, 0.81, 0.1), 2):
    for key in ("mocap", "pilot", "scripted"):
        i = at(key, t)
        if i is None:
            continue
        r = res[key]; L, R = r["l"], r["r"]
        gap = np.linalg.norm(L["rel"][i] - R["rel"][i]) * 100
        pa = angle(L["palm_w"][i], R["palm_w"][i])
        b = r["ball_rel"][i] * 100
        print(f"{t:5.2f} {key:9} | {L['rel'][i][0]*100:+6.1f} {L['rel'][i][1]*100:+6.1f} {L['rel'][i][2]*100:+6.1f} | "
              f"{R['rel'][i][0]*100:+6.1f} {R['rel'][i][1]*100:+6.1f} {R['rel'][i][2]*100:+6.1f} | {gap:9.1f} | "
              f"{L['curl'][i, 1:].mean():4.0f}/{R['curl'][i, 1:].mean():<4.0f} | {L['curl'][i, 0]:4.0f}/{R['curl'][i, 0]:<4.0f} | {pa:11.0f} | "
              f"{b[0]:+5.1f} {b[1]:+5.1f} {b[2]:+5.1f}")
    print()
print("mocap implied-ball fit residual (cm) mean", np.round(res["mocap"]["ball_res"].mean() * 100, 2), "max", np.round(res["mocap"]["ball_res"].max() * 100, 2))
for key in ("mocap", "pilot", "scripted"):
    r = res[key]
    print(f"{key:9} finger spread L/R mean {r['l']['spread'].mean():.0f}/{r['r']['spread'].mean():.0f} deg | thumb-pinky tip span {r['l']['span'].mean()*100:.1f}/{r['r']['span'].mean()*100:.1f} cm")

# ---------------- viewer JSON -----------------------------------------------------------------------------------------
def rnd(a):
    return np.round(np.asarray(a, float), 3).tolist()


def mocap_frame(t):
    k = np.clip(t / TS * FPS, 0, len(Hm) - 1); i0 = int(np.floor(k)); i1 = min(i0 + 1, len(Hm) - 1); a = k - i0
    return Hm[i0] * (1 - a) + Hm[i1] * a, (t / TS * FPS) > len(Hm) - 1 or t < 0


view = dict(times=times.tolist(), actors=[])
segs_m = [(names.index(p), i) for i, p in enumerate(parents) if p in names]
fr, ghost = [], []
for t in times:
    Pm, gh = mocap_frame(max(t, 0.0))
    fr.append(rnd(Pm)); ghost.append(bool(gh))
ball_m = []
for t in times:
    tt = max(t, 0.0); k = np.clip(tt / TS * FPS, 0, len(Hm) - 1); i0 = int(np.floor(k)); i1 = min(i0 + 1, len(Hm) - 1); a = k - i0
    ball_m.append(rnd(res["mocap"]["ball"][i0] * (1 - a) + res["mocap"]["ball"][i1] * a))
is_hand_m = [("Finger" in names[i] or "Hand" in names[i]) for i in range(len(names))]
side_m = ["l" if n.startswith("L ") else "r" if n.startswith("R ") else "c" for n in names]
mc = None
try:
    tpl = json.load(open(os.path.join(repo, "assets/move_templates/euro_step.json")))
    mc = np.stack([np.asarray(tpl["feet"][sd]["contact"], bool)[:len(Hm)] for sd in "lr"], 1)
except Exception:
    pass
ev_m = {"gather": 0.0, "clip ends (takeoff)": round((len(Hm) - 1) / FPS * TS, 3)}
if mc is not None:
    for i, sd in enumerate("LR"):
        on = np.flatnonzero(mc[1:, i] & ~mc[:-1, i]) + 1
        for k in on:
            ev_m[f"{sd} plant"] = round(k / FPS * TS, 3)
palm_m = {sd: [names.index(f"{S} Hand"), names.index(f"{S} Finger1"), names.index(f"{S} Finger2"), names.index(f"{S} Finger4")] for sd, S in (("l", "L"), ("r", "R"))}
view["actors"].append(dict(name="Studio33 mocap (retimed x1.12)", palm=palm_m, pts=fr, segs=segs_m, ghost=ghost, ball=ball_m, implied=True,
                           hand=is_hand_m, side=side_m, events=ev_m))
for key, A, nm in (("pilot", P, "Sim: pilot template"), ("scripted", Sx, "Sim: scripted")):
    pts, ball, gh = [], [], []
    for t in times:
        f = int(np.clip(A["f0"] + round(t * FPS), 0, A["n"] - 1))
        pts.append(rnd(np.concatenate([A["head"][f], A["tail"][f]], 0))); ball.append(rnd(A["ball"][f])); gh.append(False)
    nb = len(A["names"])
    segs = [(i, nb + i) for i in A["segs"]]
    hand = [False] * (2 * nb)
    for i, n in enumerate(A["names"]):
        if n.startswith(("hand_", "thumb", "index", "middle", "ring", "pinky")):
            hand[i] = hand[nb + i] = True
    side = ["l" if n.endswith("_l") else "r" if n.endswith("_r") else "c" for n in A["names"]] * 2
    fc = A["contact"] & ~A["air"][:, None]; ev = {"gather": 0.0}
    for i, sd in enumerate("LR"):
        on = np.flatnonzero(fc[A["f0"] + 1:, i] & ~fc[A["f0"]:-1, i]) + A["f0"] + 1
        if len(on):
            ev[f"{sd} plant"] = round((on[0] - A["f0"]) / FPS, 3)
    ev["takeoff"] = round((A["toff"] - A["f0"]) / FPS, 3)
    if "shot" in A["events"]:
        ev["release"] = round((A["events"]["shot"] - A["f0"]) / FPS, 3)
    palm = {sd: [A["names"].index(f"hand_{sd}"), A["names"].index(f"index_01_{sd}"), A["names"].index(f"middle_01_{sd}"), A["names"].index(f"pinky_01_{sd}")] for sd in "lr"}
    view["actors"].append(dict(name=nm, palm=palm, pts=pts, segs=segs, ghost=gh, ball=ball, implied=False, hand=hand, side=side, events=ev))
os.makedirs(out, exist_ok=True)
json.dump(view, open(f"{out}/hands3d.json", "w"), separators=(",", ":"))
np.save(f"{out}/hands3d_metrics.npy", res, allow_pickle=True)
print("wrote", f"{out}/hands3d.json", os.path.getsize(f"{out}/hands3d.json") // 1024, "KB")
