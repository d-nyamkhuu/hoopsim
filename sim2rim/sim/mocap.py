"""Runtime motion-capture locomotion library loader (pure NumPy).

Offline CMU ASF/AMC parsing and cycle extraction live in `tools/mocap_extract.py`.
"""
from __future__ import annotations

import os
import warnings

import numpy as np

from ..core.geom import unit
from ..core.paths import ASSETS_DIR, ROOT

LIB_DIRS = [d for d in (os.environ.get("SIM2RIM_MOCAP_DIR"),
                        os.path.join(ASSETS_DIR, "mocap"),
                        os.path.join(ROOT, "assets", "mocap"),
                        os.path.join(ROOT, "assets_mocap")) if d]
LIB_FILE, LIB_VERSION = "locomotion.npz", 2
N_PHASE, N_SWING = 64, 32
CH = {n: i for i, n in enumerate([
    "pelvis_rot", "twist", "side_lean", "lean", "bob", "head_yaw", "head_pitch",
    "l_ua_x", "l_ua_y", "l_ua_z", "l_fa_x", "l_fa_y", "l_fa_z",
    "r_ua_x", "r_ua_y", "r_ua_z", "r_fa_x", "r_fa_y", "r_fa_z",
])}
N_CH = len(CH)
_MIRROR_SIGN = np.array([-1, -1, -1, 1, 1, -1, 1] + [1, -1, 1] * 4, float)
_MIRROR_PERM = np.array(list(range(7)) + list(range(13, 19)) + list(range(7, 13)))
FWD_GAITS = ["walk", "jog", "run", "sprint"]


def mirror_curves(c: np.ndarray) -> np.ndarray:
    """Left-right mirror of a `[N_CH, ...]` channel block (no phase shift)."""
    return c[_MIRROR_PERM] * _MIRROR_SIGN.reshape((-1,) + (1,) * (c.ndim - 1))


def shift_phase(c: np.ndarray, frac: float) -> np.ndarray:
    """Shift a periodic `[..., N]` curve along its last axis by `frac` of a cycle."""
    n = c.shape[-1]
    x = (np.arange(n) + frac * n) % n
    i0 = np.floor(x).astype(int)
    f = x - i0
    return c[..., i0] * (1.0 - f) + c[..., (i0 + 1) % n] * f


def chest_frame(l_sh: np.ndarray, r_sh: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Heading frame of the shoulders (z = world up, y = shoulder line in xy, x = y × z)."""
    y = (l_sh - r_sh).copy()
    y[..., 2] = 0.0
    y = unit(y)
    z = np.zeros_like(y)
    z[..., 2] = 1.0
    x = np.stack([y[..., 1], -y[..., 0], np.zeros_like(y[..., 0])], -1)
    return x, y, z


class Library:
    """Phase-indexed locomotion curves blended by speed and travel direction."""

    def __init__(self, path: str):
        with np.load(path, allow_pickle=False) as z:
            ver = int(z["version"])
            if ver not in (1, LIB_VERSION):
                raise ValueError(f"mocap library version mismatch ({ver})")
            self.names = [str(n) for n in z["names"]]
            self.idx = {n: i for i, n in enumerate(self.names)}
            self.curves = np.ascontiguousarray(z["curves"], float)
            for k in ("swing_h", "swing_x", "swing_pitch", "speed", "duty", "cadence"):
                setattr(self, k, np.asarray(z[k], float))
            self.sources = [str(s) for s in z["sources"]]
            if "v_curves" in z.files:
                self.v_gait = np.asarray(z["v_gait"], int)
                self.v_curves = np.ascontiguousarray(z["v_curves"], float)
                for k in ("swing_h", "swing_x", "swing_pitch", "speed", "duty", "cadence"):
                    setattr(self, f"v_{k}", np.asarray(z[f"v_{k}"], float))
                self.v_sources = [str(s) for s in z["v_sources"]]
            else:
                self.v_gait = np.arange(len(self.names), dtype=int)
                self.v_curves = self.curves
                for k in ("swing_h", "swing_x", "swing_pitch", "speed", "duty", "cadence"):
                    setattr(self, f"v_{k}", getattr(self, k))
                self.v_sources = list(self.sources)
        self.fwd = [self.idx[n] for n in FWD_GAITS if n in self.idx]
        if not self.fwd:
            raise ValueError("mocap library has no forward gait")
        self.i_lat = self.idx.get("shuffle")
        self.i_back = self.idx.get("backpedal")
        self.i_walk = self.idx.get("walk", self.fwd[0])
        self.curves_m = np.stack([shift_phase(mirror_curves(c), 0.5) for c in self.curves])
        self.mean, self.mean_m = self.curves.mean(-1), self.curves_m.mean(-1)
        self.lean_rel = self.mean[:, CH["lean"]] - self.mean[self.i_walk, CH["lean"]]
        self.v_curves_m = np.stack([shift_phase(mirror_curves(c), 0.5) for c in self.v_curves])
        self.v_mean, self.v_mean_m = self.v_curves.mean(-1), self.v_curves_m.mean(-1)
        self.v_lean_rel = np.clip(self.v_mean[:, CH["lean"]] - self.mean[self.i_walk, CH["lean"]], 0.0, 0.30)
        self.variants_by_gait = [[i for i, g in enumerate(self.v_gait) if g == gi] for gi in range(len(self.names))]

    def pick_variants(self, rng: np.random.Generator) -> tuple[int, ...]:
        """Choose one variant index per gait for a player so different players use different CMU subjects."""
        return tuple(int(vs[int(rng.integers(len(vs)))]) for vs in self.variants_by_gait)

    def lean_rel_of(self, gait_idx: int, variants: tuple[int, ...] | None = None) -> float:
        return float(self.v_lean_rel[variants[gait_idx]]) if variants is not None else float(self.lean_rel[gait_idx])

    def forward_weights(self, v_dimless: float) -> list[tuple[int, float]]:
        f, sp = self.fwd, self.speed[self.fwd]
        if len(f) == 1 or v_dimless <= sp[0]:
            return [(f[0], 1.0)]
        if v_dimless >= sp[-1]:
            return [(f[-1], 1.0)]
        k = int(np.searchsorted(sp, v_dimless) - 1)
        u = (v_dimless - sp[k]) / max(sp[k + 1] - sp[k], 1e-6)
        if self.names[f[k]] == "walk":
            u = float(np.clip((u - 0.3) / 0.4, 0.0, 1.0))
        u = u * u * (3.0 - 2.0 * u)
        return [(f[k], 1.0 - u), (f[k + 1], u)]

    def sample(self, weights, phase: float, variants: tuple[int, ...] | None = None) -> np.ndarray:
        n = self.curves.shape[-1]
        x = (phase % 1.0) * n
        i0, fr = int(x) % n, x - int(x)
        i1, omf = (i0 + 1) % n, 1.0 - fr
        out = np.zeros(N_CH)
        cm, c0 = (self.v_curves_m, self.v_curves) if variants is not None else (self.curves_m, self.curves)
        for g, w, mir in weights:
            gi = variants[g] if variants is not None else g
            c = cm[gi] if mir else c0[gi]
            out += (w * omf) * c[:, i0] + (w * fr) * c[:, i1]
        return out

    def sample_mean(self, weights, variants: tuple[int, ...] | None = None) -> np.ndarray:
        out = np.zeros(N_CH)
        mm, m0 = (self.v_mean_m, self.v_mean) if variants is not None else (self.mean_m, self.mean)
        for g, w, mir in weights:
            gi = variants[g] if variants is not None else g
            out += w * (mm[gi] if mir else m0[gi])
        return out

    def swing(self, weights, s: float, variants: tuple[int, ...] | None = None) -> tuple[float, float, float]:
        n = self.swing_h.shape[-1]
        x = min(max(s, 0.0), 1.0) * (n - 1)
        i0 = min(int(x), n - 2)
        fr, omf = x - i0, 1.0 - (x - i0)
        h = xx = p = 0.0
        sh, sx, sp = ((self.v_swing_h, self.v_swing_x, self.v_swing_pitch) if variants is not None
                      else (self.swing_h, self.swing_x, self.swing_pitch))
        for g, w, _ in weights:
            gi = variants[g] if variants is not None else g
            h += w * (sh[gi, i0] * omf + sh[gi, i0 + 1] * fr)
            xx += w * (sx[gi, i0] * omf + sx[gi, i0 + 1] * fr)
            p += w * (sp[gi, i0] * omf + sp[gi, i0 + 1] * fr)
        return h, xx, p


_LIB: Library | None = None
_LIB_TRIED = False


def find_library() -> str | None:
    return next((os.path.join(d, LIB_FILE) for d in LIB_DIRS if os.path.isfile(os.path.join(d, LIB_FILE))), None)


def get_library() -> Library | None:
    global _LIB, _LIB_TRIED
    if not _LIB_TRIED:
        _LIB_TRIED = True
        if (p := find_library()) is not None:
            try:
                _LIB = Library(p)
            except Exception as e:  # noqa: BLE001
                warnings.warn(f"mocap library {p} not usable ({e}); using procedural motion")
    return _LIB
