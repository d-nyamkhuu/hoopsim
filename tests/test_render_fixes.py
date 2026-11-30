"""Pure-NumPy checks for render-side fixes (decal compaction, lens overscan warp, card alpha, shot smoothing, fonts)."""
from __future__ import annotations

import glob
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from sim2rim.camera import _inverse_radial_scale, intrinsics, overscan_margin, overscan_padding, warp_radial
from sim2rim.render.card_alpha import face_alpha_coverage, polygon_uv_at, sample_alpha
from sim2rim.render.context import STAGES, smooth_within_shots, validate_stage
from sim2rim.render.garment_geom import _compact_vertices, _dominant_bone

ROOT = Path(__file__).resolve().parents[1]


def _reference_warp(pixels, K, coeffs, *, nearest=False):
    """`warp_radial` before overscan support (verbatim), for bit-exactness on unpadded input."""
    if coeffs is None or not np.any(coeffs):
        return pixels
    import cv2
    height, width = pixels.shape[:2]
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    x = (np.arange(width, dtype=np.float64) + 0.5 - cx) / fx
    y = (np.arange(height, dtype=np.float64)[:, None] + 0.5 - cy) / fy
    rd_max = math.hypot(max(abs(x[0]), abs(x[-1])), max(abs(float(y[0, 0])), abs(float(y[-1, 0])))) * 1.001
    rd_lut = np.linspace(0.0, rd_max, 2048)
    ratio = np.interp(np.hypot(x, y), rd_lut, _inverse_radial_scale(rd_lut, coeffs))
    u, v = cx + fx * x * ratio, cy + fy * y * ratio
    valid = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    if nearest:
        mx, my = np.where(valid, np.floor(u), -1.0).astype(np.float32), np.where(valid, np.floor(v), -1.0).astype(np.float32)
        return cv2.remap(pixels, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    mx = np.where(valid, np.clip(u - 0.5, 0.0, width - 1.0), -1.0).astype(np.float32)
    my = np.where(valid, np.clip(v - 0.5, 0.0, height - 1.0), -1.0).astype(np.float32)
    return cv2.remap(pixels, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


class DecalCompaction(unittest.TestCase):
    def test_loose_vertices_dropped_and_remapped(self):
        # 3x2 grid of vertices; vertex 2 and 5 belong to no face (the ray missed the cloth there).
        verts = [(0, 0, 0), (1, 0, 0), (9, 9, 9), (0, 1, 0), (1, 1, 0), (9, 9, 9)]
        uvs = [(0, 0), (1, 0), (5, 5), (0, 1), (1, 1), (5, 5)]
        wts = [{"a": 1.0}, {"a": 0.5}, {}, {"b": 1.0}, {"b": 0.5}, {}]
        faces = [(0, 1, 4, 3)]
        keep, new_faces = _compact_vertices(len(verts), faces)
        np.testing.assert_array_equal(keep, [0, 1, 3, 4])
        self.assertEqual(new_faces, [(0, 1, 3, 2)])
        v2, uv2, w2 = ([seq[i] for i in keep] for seq in (verts, uvs, wts))
        for old_f, new_f in zip(faces, new_faces):  # every corner keeps its position, UV and weights
            for o, n in zip(old_f, new_f):
                self.assertEqual((verts[o], uvs[o], wts[o]), (v2[n], uv2[n], w2[n]))
        self.assertNotIn({}, w2)

    def test_clean_mesh_untouched(self):
        faces = [(0, 1, 2), (2, 1, 3)]
        keep, new_faces = _compact_vertices(4, faces)
        np.testing.assert_array_equal(keep, np.arange(4))
        self.assertEqual(new_faces, faces)


class DominantBone(unittest.TestCase):
    @staticmethod
    def _old(n, w_vert, w_bone, w_val):
        order = np.argsort(w_val, kind="stable")
        dom = np.full(n, -1)
        dom[w_vert[order]] = w_bone[order]
        return dom

    def test_ties_go_to_later_entry(self):
        w_vert, w_bone = np.array([0, 0, 1, 1, 1, 2]), np.array([3, 4, 5, 6, 7, 8])
        w_val = np.array([0.5, 0.5, 0.2, 0.7, 0.7, 0.1])
        np.testing.assert_array_equal(_dominant_bone(4, w_vert, w_bone, w_val), [4, 7, 8, -1])
        np.testing.assert_array_equal(_dominant_bone(4, w_vert, w_bone, w_val), self._old(4, w_vert, w_bone, w_val))

    def test_matches_previous_output_on_real_humans(self):
        files = sorted(glob.glob(str(ROOT / "assets" / "humans" / "*.npz")))[::25]
        if not files:
            self.skipTest("no MPFB human bakes in assets/humans")
        for f in files:
            with np.load(f) as d:
                n = int(d["w_vert"].max()) + 1
                np.testing.assert_array_equal(_dominant_bone(n, d["w_vert"], d["w_bone"], d["w_val"]),
                                              self._old(n, d["w_vert"], d["w_bone"], d["w_val"]), err_msg=f)


class LensOverscan(unittest.TestCase):
    W, H = 320, 180

    def setUp(self):
        self.K = intrinsics(16.0, 36.0, self.W, self.H)  # courtside_handheld-like wide lens
        self.c = np.array([-0.18, 0.8 * 0.18 ** 2, 0.0, 0.0, 0.0])

    def test_unpadded_is_bit_identical(self):
        rng = np.random.default_rng(0)
        img = rng.integers(0, 255, (self.H, self.W, 3), np.uint8)
        ids = rng.integers(0, 6, (self.H, self.W), np.uint8)
        np.testing.assert_array_equal(warp_radial(img, self.K, self.c), _reference_warp(img, self.K, self.c))
        np.testing.assert_array_equal(warp_radial(ids, self.K, self.c, nearest=True), _reference_warp(ids, self.K, self.c, nearest=True))
        self.assertIs(warp_radial(img, self.K, np.zeros(5)), img)
        self.assertEqual(overscan_padding(img.shape, self.K), (0, 0))

    def test_margin_removes_black_border(self):
        mx, my = overscan_margin([self.K, self.K], [self.c, np.zeros(5)], self.W, self.H)
        self.assertGreater(mx, 0)
        self.assertGreater(my, 0)
        self.assertTrue((_reference_warp(np.full((self.H, self.W), 255, np.uint8), self.K, self.c) == 0).any())
        full = np.full((self.H + 2 * my, self.W + 2 * mx), 255, np.uint8)
        for nearest in (False, True):
            out = warp_radial(full, self.K, self.c, nearest=nearest)
            self.assertEqual(out.shape, (self.H, self.W))
            self.assertTrue((out == 255).all())
        self.assertEqual(overscan_margin([self.K], [np.zeros(5)], self.W, self.H), (0, 0))

    def test_padded_matches_unpadded_inside_and_ids_stay_exact(self):
        mx, my = overscan_margin([self.K], [self.c], self.W, self.H)
        rng = np.random.default_rng(1)
        ids = rng.integers(1, 9, (self.H + 2 * my, self.W + 2 * mx), np.uint8)
        centre = ids[my:my + self.H, mx:mx + self.W]
        padded, plain = warp_radial(ids, self.K, self.c, nearest=True), _reference_warp(centre, self.K, self.c, nearest=True)
        inside = plain > 0  # where the pinhole-only raster could be sampled, results must agree exactly
        np.testing.assert_array_equal(padded[inside], plain[inside])
        self.assertTrue(np.isin(padded, np.unique(ids)).all())  # nearest: only existing ids, no blends, no zeros
        np.testing.assert_array_equal(warp_radial(ids, self.K, None), centre)  # zero lens: plain centre crop

    def test_postprocess_crops_overscanned_frames(self):
        from sim2rim.export import post
        mx, my = overscan_margin([self.K], [self.c], self.W, self.H)
        with tempfile.TemporaryDirectory() as tmp:
            clip = Path(tmp)
            (clip / "frames").mkdir()
            (clip / "scene.json").write_text(json.dumps(dict(width=self.W, height=self.H, seed=0, camera="courtside_handheld",
                                                            render=dict(camera_look=False, jpeg_quality=100),
                                                            clip_config=dict(lens_distortion=True))))
            np.savez(clip / "gt.npz", cam_K=self.K[None], dist_coeffs=self.c[None])
            Image.new("RGB", (self.W + 2 * mx, self.H + 2 * my), (200, 120, 40)).save(clip / "frames" / "rgb_0001.jpg", quality=100)
            self.assertTrue(post.postprocess_frames(str(clip)))
            with Image.open(clip / "frames" / "rgb_0001.jpg") as out:
                self.assertEqual(out.size, (self.W, self.H))
                self.assertGreater(np.asarray(out).min(axis=(0, 1))[0], 150)


class CardAlpha(unittest.TestCase):
    def test_coverage_and_hit_uv(self):
        alpha = np.zeros((64, 64))
        alpha[:, :32] = 1.0  # left half of the texture opaque
        counts = np.array([4, 4])
        uv = np.array([[0, 0], [0.5, 0], [0.5, 1], [0, 1], [0.5, 0], [1, 0], [1, 1], [0.5, 1]], float)
        np.testing.assert_allclose(face_alpha_coverage(alpha, counts, uv), [1.0, 0.0])
        P = np.array([[0, 0, 0], [2, 0, 0], [2, 0, 1], [0, 0, 1]], float)
        quad_uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
        np.testing.assert_allclose(polygon_uv_at(P, quad_uv, (0.5, 0.0, 0.75)), [0.25, 0.75])
        self.assertEqual(sample_alpha(alpha, polygon_uv_at(P, quad_uv, (0.5, 0, 0.75))), 1.0)
        self.assertEqual(sample_alpha(alpha, polygon_uv_at(P, quad_uv, (1.5, 0, 0.25))), 0.0)


class ShotSmoothing(unittest.TestCase):
    def test_no_cuts_identical_and_cuts_do_not_leak(self):
        x = np.random.default_rng(2).uniform(2, 30, 120)
        old = np.convolve(np.pad(x, 4, mode="edge"), np.ones(9) / 9, mode="valid")
        np.testing.assert_array_equal(smooth_within_shots(x, []), old)
        y = np.r_[np.full(50, 5.0), np.full(70, 40.0)]
        out = smooth_within_shots(y, [50])
        np.testing.assert_allclose(out[:50], 5.0)
        np.testing.assert_allclose(out[50:], 40.0)


class Stages(unittest.TestCase):
    def test_unknown_stage_rejected(self):
        for st in STAGES:
            self.assertEqual(validate_stage(st), st)
        with self.assertRaises(ValueError):
            validate_stage("rbg")


class VendoredFont(unittest.TestCase):
    def test_vendored_font_preferred_and_pinned(self):
        from sim2rim.assets import gfx
        self.assertTrue(os.path.isfile(gfx.VENDORED_FONT))
        self.assertTrue(os.path.isfile(os.path.join(os.path.dirname(gfx.VENDORED_FONT), "LICENSE")))
        self.assertEqual(gfx.FONT_CANDIDATES[0], gfx.VENDORED_FONT)
        self.assertEqual(gfx.load_font(40).path, gfx.VENDORED_FONT)
        # Pin the vendored file itself (DejaVu 2.37 from Debian fonts-dejavu-core), not the host's copy:
        # distro builds of the same DejaVu release differ byte-for-byte (e.g. FontForge FFTM timestamps).
        digest = hashlib.sha256(Path(gfx.VENDORED_FONT).read_bytes()).hexdigest()
        self.assertEqual(digest, "aa2ebed70cf6a389400a49feeb976c785de411f387d0cff998472590760cc2b6")


if __name__ == "__main__":
    unittest.main()
