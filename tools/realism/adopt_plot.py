"""Plot adopt_survey.py curves for one action: wrist forward / lateral / height (x body height, from the pelvis) and
trunk twist / lean over the action phase, Studio33 medoid clip vs one or more survey runs (e.g. before / after).

Studio33-derived figures: keep them in out/_dev (gitignored); do not commit or publish.
usage: python adopt_plot.py <action> <out.png> label=survey.npz [label=survey.npz ...]"""
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COL = ["#eb6834", "#1baf7a", "#8a56c9"]


def main():
    action, out = sys.argv[1], sys.argv[2]
    runs = [a.split("=", 1) for a in sys.argv[3:]]
    data = [(lab, np.load(p)) for lab, p in runs]
    fig, axs = plt.subplots(2, 4, figsize=(17, 7.5))
    tn = None
    for r, hand in enumerate(("rw", "lw")):
        for c, (k, name) in enumerate(((0, "forward"), (1, "lateral (+ left)"), (2, "height"))):
            ax = axs[r, c]
            clip = data[0][1][f"{action}|clip|{hand}"]
            tn = np.linspace(0, 1, len(clip))
            ax.plot(tn, clip[:, k], color="#2a78d6", lw=2.2, label="Studio33")
            for i, (lab, z) in enumerate(data):
                ax.plot(tn, z[f"{action}|ours|{hand}"][:, k], color=COL[i % 3], lw=1.8, label=lab)
            ax.set_title(f"{'Right' if hand == 'rw' else 'Left'} wrist {name}", fontsize=10)
            ax.grid(alpha=0.3)
            if r == 1:
                ax.set_xlabel("action phase")
    for r, (k, name) in enumerate((("twist", "Trunk twist (deg, + chest left)"), ("lean", "Trunk lean (deg, + forward)"))):
        ax = axs[r, 3]
        ax.plot(tn, np.degrees(data[0][1][f"{action}|clip|{k}"]), color="#2a78d6", lw=2.2, label="Studio33")
        for i, (lab, z) in enumerate(data):
            ax.plot(tn, np.degrees(z[f"{action}|ours|{k}"]), color=COL[i % 3], lw=1.8, label=lab)
        ax.set_title(name, fontsize=10)
        ax.grid(alpha=0.3)
    axs[0, 0].legend(fontsize=9)
    fig.suptitle(f"{action}: wrists in the body frame (x body height, from the pelvis), Studio33 medoid vs sim mean", fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=90)
    print("saved", out)


if __name__ == "__main__":
    main()
