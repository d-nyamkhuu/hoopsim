"""Skeleton-only, one-to-one euro step comparison: Studio33 mocap actor vs sim (template) vs sim (scripted).

Each body is drawn in its own drive frame (origin = pelvis at the gather projected to the floor, +x = toward the
pelvis at takeoff), side view (along drive vs height) and rim view (across drive vs height). t = 0 at the gather.
usage: python euro_skeletons.py <repo> <mocap.npz> <template.json> <pilot_clip> <pilot_gather> <scripted_clip> <scripted_gather> <out_dir>
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

repo, mocap_p, tpl_p, pilot, pg, scripted, sg, out = sys.argv[1:9]
sys.path.insert(0, repo)
from sim2rim.core.skeleton import BONES, J  # noqa: E402
from sim2rim.core.court import get_court  # noqa: E402

SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
COL = {"l": "#2a78d6", "r": "#eb6834"}
FPS = 30
bones = list(BONES) + [("l_ankle", "l_heel"), ("l_heel", "l_toe"), ("r_ankle", "r_heel"), ("r_heel", "r_toe")]
side_of = lambda a, b: "l" if a.startswith("l_") or b.startswith("l_") else "r" if a.startswith("r_") or b.startswith("r_") else None


def frame_of(jt, f0, f_end, target=None):
    o = jt[f0, J["pelvis"], :2].copy()
    d = (target - o) if target is not None else (jt[f_end, J["pelvis"], :2] - o)
    x = d / np.linalg.norm(d); y = np.array([-x[1], x[0]])
    def T(P):
        q = P[..., :2] - o
        return np.stack([q @ x, q @ y, P[..., 2]], -1)
    return T


def sim_clip(clip, f0):
    g = np.load(f"{clip}/gt.npz"); s = json.load(open(f"{clip}/scene.json"))
    h = next(e for e in s["events"] if e["type"] == "shot_start")["player"]
    jt = g["joints"][:, h].astype(float); air = g["airborne"][:, h].astype(bool)
    toff = f0 + int(np.argmax(air[f0:]))
    T = frame_of(jt, f0, toff)
    fc = g["foot_contact"][:, h].astype(bool)
    return dict(P=T(jt), f0=f0, contact=fc, air=air, toff=toff, n=len(jt), height=s["people_meta"][h]["height"])


m = np.load(mocap_p); mj = m["joints"].astype(float); floor = np.percentile(np.minimum(mj[:, J["l_toe"], 2], mj[:, J["r_toe"], 2]), 2)
mj[..., 2] -= floor
tpl = json.load(open(tpl_p))
mc = np.stack([np.asarray(tpl["feet"][sd]["contact"], bool)[:len(mj)] for sd in "lr"], 1)
Tm = frame_of(mj, 0, len(mj) - 1)
TS = 1.12  # the pilot's retime
src_t = np.arange(len(mj)) / FPS; dst_t = np.arange(int(src_t[-1] * TS * FPS) + 1) / FPS
Pm = Tm(mj); Pm = np.stack([np.stack([np.interp(dst_t / TS, src_t, Pm[:, j, c]) for c in range(3)], -1) for j in range(Pm.shape[1])], 1)
mc = np.stack([np.interp(dst_t / TS, src_t, mc[:, i].astype(float)) > 0.5 for i in range(2)], 1)
clips = [("Studio33 mocap (played 1.12x slower = pilot timing)", dict(P=Pm, f0=0, contact=mc, air=np.zeros(len(Pm), bool), toff=len(Pm) - 1, n=len(Pm), height=float(m["height"]))),
         ("Sim: pilot template", sim_clip(pilot, int(pg))),
         ("Sim: current scripted", sim_clip(scripted, int(sg)))]

T0, T1 = -0.2, 1.5
times = np.arange(round(T0 * FPS), round(T1 * FPS) + 1) / FPS
os.makedirs(f"{out}/skel", exist_ok=True)
XL, YL = (-1.2, 3.6), (-1.2, 1.2)


def draw(ax, P, view, alpha, contact):
    a_ix = 0 if view == "side" else 1
    for a, b in bones:
        sd = side_of(a, b)
        p, q = P[J[a]], P[J[b]]
        ax.plot([p[a_ix], q[a_ix]], [p[2], q[2]], color=COL[sd] if sd else INK, lw=3 if sd else 3.5, alpha=alpha, solid_capstyle="round", zorder=3)
    hd = P[J["head_top"]] * 0.35 + P[J["neck"]] * 0.65
    ax.add_patch(plt.Circle((hd[a_ix], hd[2]), 0.11, fc=SURF, ec=INK, lw=2.5, alpha=alpha, zorder=4))
    for i, sd in enumerate("lr"):
        if contact[i]:
            toe, heel = P[J[sd + "_toe"]], P[J[sd + "_heel"]]
            ax.plot([heel[a_ix], toe[a_ix]], [0, 0], color=COL[sd], lw=9, alpha=0.45 * alpha, solid_capstyle="round", zorder=2)


for k, t in enumerate(times):
    fig, axes = plt.subplots(2, 3, figsize=(19.2, 10.8), dpi=100, facecolor=SURF,
                             gridspec_kw=dict(height_ratios=[1.0, 1.0], hspace=0.22, wspace=0.10))
    fig.subplots_adjust(left=0.03, right=0.99, top=0.91, bottom=0.07)
    for c, (title, d) in enumerate(clips):
        f = d["f0"] + int(round(t * FPS))
        ended = f >= d["n"] - 1 or f > d["toff"] + (0 if c == 0 else 10 ** 6)
        valid = 0 <= f
        for r, view in enumerate(("side", "rim")):
            ax = axes[r, c]
            ax.set_facecolor(SURF); ax.set_aspect("equal"); ax.grid(color=GRID, lw=0.6)
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.tick_params(colors=MUTED, labelsize=8)
            ax.axhline(0, color=INK2, lw=1.2, zorder=1)
            fe_c = min(max(f, 0), d["n"] - 1)
            cx = d["P"][fe_c, J["pelvis"], 0 if view == "side" else 1]  # camera follows the pelvis
            ax.set_xlim(cx - 1.6, cx + 1.6); ax.set_ylim(-0.05, 2.35)
            if valid:
                fe = min(f, d["n"] - 1)
                # motion trail of the pelvis and ankles (side view only)
                if view == "side":
                    a0 = max(d["f0"] + int(round(T0 * FPS)), 0)
                    for jn, col in (("pelvis", INK2), ("l_ankle", COL["l"]), ("r_ankle", COL["r"])):
                        tr = d["P"][a0:fe + 1, J[jn]]
                        ax.plot(tr[:, 0], tr[:, 2], color=col, lw=1, alpha=0.35, zorder=1)
                draw(ax, d["P"][fe], view, 0.35 if (c == 0 and f > d["n"] - 1) else 1.0, d["contact"][fe] & ~d["air"][fe])
            if r == 0:
                ax.set_title(title, color=INK, fontsize=15, loc="left")
                status = ("clip ended at takeoff" if c == 0 and f > d["n"] - 1 else "airborne" if valid and d["air"][min(f, d["n"] - 1)] else "")
                if c == 0 and f < 0:
                    status = "clip starts at the gather"
                ax.text(0.98, 0.95, status, transform=ax.transAxes, ha="right", va="top", color=INK2, fontsize=11)
                ax.set_xlabel("along the drive (m)", color=MUTED, fontsize=9)
            else:
                ax.set_xlabel("across the drive (m), seen from the rim", color=MUTED, fontsize=9)
    fig.suptitle(f"Euro step, skeletons only  ·  t = {t:+.2f} s from gather  ·  same scale; left limbs blue, right orange; "
                 f"floor bars = planted foot", color=INK, fontsize=14, x=0.01, ha="left", y=0.985)
    fig.text(0.01, 0.012, "Pilot = Studio33 clip retimed on purpose: x1.12 slower (mocap panel shown at that timing), x0.81 shorter steps (raw clip moves ~5.8 m/s; "
             "players reach ~3.8 m/s in running jumps); hip height follows the clip scaled by leg length. Flight after takeoff is the sim's. Actor 1.90 m, sim 1.88 m.",
             color=INK2, fontsize=10)
    fig.savefig(f"{out}/skel/{k:04d}.png", facecolor=SURF)
    plt.close(fig)
print("wrote", len(times), "frames")
