"""Build contact-aligned CMU arm curves. Usage: python tools/build_mocap_actions.py <ASF/AMC directory>."""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mocap_extract as mocap
from hoopsim.sim.motion import A

# Zero-based CMU frames: preparation, wrist extension/contact landmark, recovery.
# 143_20 throws left-handed. 141_11 has a right-handed throw.
SEGMENTS = {
    "set_shot": ("124_03", 383, 480, 568, False),
    "free_throw": ("124_04", 403, 516, 626, False),
    "jump_shot": ("124_05", 319, 393, 473, False),
    "layup": ("124_06", 321, 393, 475, False),
    "dribble": ("06_02", 392, 442, 499, False),
    "catch": ("143_20", 328, 383, 424, False),
    "pass_onehand": ("141_11", 221, 270, 329, False),
    "pass_chest": ("143_20", 425, 491, 538, True),
}


def build(raw):
    curves = {}
    for name, (clip, start, anchor, end, mirror) in SEGMENTS.items():
        data = mocap.load_clip(raw / (clip.split("_")[0] + ".asf"), raw / (clip + ".amc"))
        channels, _, _ = mocap.features(data, start, end)
        if mirror:
            channels = mocap.mirror_curves(channels)
        phase = A[name].release or A[name].catch or 0.42
        sample = np.interp(np.linspace(0, 1, 97), [0, phase, 1], [0, anchor-start, end-start])
        directions = np.array([np.interp(sample, np.arange(len(axis)), axis)
                               for axis in channels[mocap.CH["l_ua_x"]:]]).T.reshape(-1, 2, 2, 3)
        if name == "dribble":
            # Close the cycle gradually to avoid a jump when the next bounce begins.
            directions += np.linspace(0, 1, len(sample))[:, None, None, None] * (directions[0] - directions[-1])
        curves[name] = mocap._unit(directions).astype(np.float32)
    np.savez_compressed(ROOT / "assets/mocap/actions.npz", **curves)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
