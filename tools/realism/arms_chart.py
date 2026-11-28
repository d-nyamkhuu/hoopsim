import json, sys
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = np.load(sys.argv[1], allow_pickle=True).item(); out = sys.argv[2]
SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
SER = [("mocap", "Studio33", "#2a78d6"), ("pilot", "Pilot", "#eb6834"), ("scripted", "Scripted", "#1baf7a")]
end = {"mocap": 0.822, "pilot": R["pilot"]["ev"]["shot"], "scripted": R["scripted"]["ev"]["shot"]}
toff = {"mocap": 0.822, "pilot": R["pilot"]["ev"]["takeoff"], "scripted": R["scripted"]["ev"]["takeoff"]}
COLS = [("flex", "elbow bend", None), ("flexF", "upper arm raised forward", None),
        ("swivel", "elbow points out", None), ("wdev", "wrist side bend", None), ("ratio", "upper arm / forearm", None)]
fig, axes = plt.subplots(2, 5, figsize=(21, 8.4), dpi=100, facecolor=SURF)
fig.subplots_adjust(left=0.04, right=0.97, top=0.83, bottom=0.08, hspace=0.45, wspace=0.3)
for r, sd in enumerate("lr"):
    for c, (key, title, yl) in enumerate(COLS):
        ax = axes[r, c]; ax.set_facecolor(SURF); ax.grid(axis="y", color=GRID, lw=0.7); ax.set_axisbelow(True)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"): ax.spines[sp].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=8.5)
        ax.set_title(("Left " if sd == "l" else "Right ") + title, loc="left", color=INK, fontsize=10, pad=7)
        if key == "wdev":
            ax.axhspan(-35, 20, color="#efeee9", zorder=0); ax.text(-0.22, 17, "normal range", color=INK2, fontsize=8, va="top")
        if key == "ratio":
            ax.axhspan(1.15, 1.30, color="#efeee9", zorder=0); ax.text(-0.22, 1.29, "human range", color=INK2, fontsize=8, va="top")
        ax.axvline(0, color=MUTED, lw=0.8, ls=":")
        for k, name, col in SER:
            t = R[k]["t"]; y = R[k][sd][key].copy()
            if key == "swivel":
                ok = ~np.isnan(y); y[ok] = np.degrees(np.unwrap(np.radians(y[ok])))
            m = (t >= -0.25) & (t <= end[k] + 2e-3)
            ax.plot(t[m], y[m], color=col, lw=1.8)
            i = int(np.argmin(np.abs(t - toff[k]))); ax.plot([t[i]], [y[i]], "o", ms=5, color=col, mec=SURF, mew=1.3, zorder=4)
            j = np.flatnonzero(m)[-1]; ax.text(t[j] + 0.04, y[j], name, color=INK2, fontsize=8, va="center")
        if yl: ax.set_ylim(*yl)
        ax.set_xlim(-0.25, 1.5); ax.set_xlabel("seconds from the gather", color=MUTED, fontsize=8.5)
fig.suptitle("Euro step arms: elbow and wrist vs Studio33", x=0.04, ha="left", color=INK, fontsize=15, y=0.975)
fig.text(0.04, 0.885, "Degrees. Elbow bend: 0 = straight. Upper arm raised: 0 = hanging, 90 = forward, 180 = overhead. Elbow points out: 0 = down, 90 = straight out sideways. "
         "Wrist side bend: + thumb side, - pinky side.\nSame joint-based measurement for both rigs. Dot = takeoff (Studio33: end of clip); sim lines stop at release. Studio33 played 1.12x slower. Shaded = typical human range.", color=INK2, fontsize=10)
from matplotlib.lines import Line2D
fig.legend([Line2D([], [], color=c, lw=2) for _, _, c in SER], [n for _, n, _ in SER], loc="upper right", bbox_to_anchor=(0.97, 0.985), ncol=3, frameon=False, fontsize=10, labelcolor=INK2)
fig.savefig(out, facecolor=SURF); print("saved", out)
