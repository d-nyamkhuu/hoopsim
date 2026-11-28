import json, sys
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
v = json.load(open(sys.argv[1])); out = sys.argv[2]; ts = [float(x) for x in sys.argv[3].split(",")]
times = np.array(v["times"])
fig = plt.figure(figsize=(6 * len(ts), 12), dpi=80)
for c, t in enumerate(ts):
    i = int(np.argmin(np.abs(times - t)))
    for r, a in enumerate(v["actors"][:2]):
        ax = fig.add_subplot(2, len(ts), r * len(ts) + c + 1, projection="3d")
        P = np.array(a["pts"][i]); hand = a["hand"]
        for s0, s1 in a["segs"]:
            col = "#eb6834" if hand[s1] else "#333"
            ax.plot(*P[[s0, s1]].T, color=col, lw=1.5 if hand[s1] else 2.5)
        b = np.array(a["ball"][i]); u, w = np.mgrid[0:2 * np.pi:20j, 0:np.pi:10j]
        ax.plot_wireframe(b[0] + 0.12 * np.cos(u) * np.sin(w), b[1] + 0.12 * np.sin(u) * np.sin(w), b[2] + 0.12 * np.cos(w), color="#2a78d6", lw=0.4)
        ctr = P.mean(0); ctr[2] = 1.2
        ax.set_xlim(ctr[0] - 0.6, ctr[0] + 0.6); ax.set_ylim(ctr[1] - 0.6, ctr[1] + 0.6); ax.set_zlim(0.7, 1.9)
        ax.set_box_aspect((1, 1, 1)); ax.view_init(elev=15, azim=-35); ax.set_title(f"{a['name'][:22]}  t={times[i]:+.2f}", fontsize=11)
plt.tight_layout(); plt.savefig(out)
