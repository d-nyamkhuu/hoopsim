"""Focused regression tests for simulation fixes: shot clock, 3-point geometry, input validation, step-rate
independent chances, referee placement, ball velocity after post-passes, rim contact after a make, and small guards."""
import math
import unittest
from unittest.mock import patch

import numpy as np

from hoopsim.core.court import COURTS, FT, get_court
from hoopsim.core.skeleton import J
from hoopsim.sim.action_capture import _sync_ball_vel, steady_wrists, WRIST_MAX_BEND
from hoopsim.sim.game import Ball, Director, Game
from hoopsim.sim.physics import Contact
from hoopsim.sim.runner import build_script, simulate
from hoopsim.sim.tactics import step_chance


def _live_game(court="nba", seed=3, fps=30.0):
    rng = np.random.default_rng(seed)
    g = Game(get_court(court), rng, fps=fps, director=Director(rng, pace=1.5), start="halfcourt")
    g.script = build_script(g)
    for _ in range(6 * g.k):
        g.step()
    return g


class ShotClockTest(unittest.TestCase):
    def test_counts_down_in_snapshot(self):
        g = _live_game()
        a = g.snapshot()["shot_clock"]
        for _ in range(30 * g.k):
            g.step()
        b = g.snapshot()["shot_clock"]
        self.assertAlmostEqual(a - b, 1.0, places=6)
        self.assertLess(b, g.c.shot_clock)

    def test_rim_contact_resets_on_possession(self):
        for court, reset in (("nba", 14.0), ("wnba", 14.0), ("fiba", 14.0), ("ncaa", 20.0)):
            with self.subTest(court=court):
                g = _live_game(court)
                self.assertEqual(g.c.shot_clock_reset, reset)
                h = g.holder()
                g.shot_clock, g.shot_clock_hold, g.shot_clock_rim_team = 3.0, "rim", h.team
                g._update_shot_clock()     # (then one step of countdown)
                self.assertAlmostEqual(g.shot_clock + g.dt, reset)                        # offensive rebound after rim contact
                g.shot_clock, g.shot_clock_hold, g.shot_clock_rim_team = 3.0, "rim", 1 - h.team
                g._update_shot_clock()
                self.assertAlmostEqual(g.shot_clock + g.dt, g.c.shot_clock)   # the other team gains control
                g.shot_clock, g.shot_clock_hold, g.shot_clock_rim_team = 25.0, "rim", h.team
                g._update_shot_clock()
                self.assertAlmostEqual(g.shot_clock + g.dt, reset)            # whatever the clock showed
                h.pos[0] = -g.side(h.team) * abs(h.pos[0] or 1.0)              # rebound in the shooting team's backcourt
                g.shot_clock, g.shot_clock_hold, g.shot_clock_rim_team = 3.0, "rim", h.team
                g._update_shot_clock()
                self.assertAlmostEqual(g.shot_clock + g.dt, g.c.shot_clock if court == "ncaa" else reset)
                g.shot_clock, g.shot_clock_team = 9.0, 1 - h.team
                g._update_shot_clock()
                self.assertAlmostEqual(g.shot_clock + g.dt, g.c.shot_clock)   # change of possession

    def test_expiry_calls_shot_clock_violation(self):
        g = _live_game()
        g.shot_clock = 0.3
        for _ in range(60 * g.k):
            g.step()
        kinds = [(e.type, e.attrs.get("kind")) for e in g.events]
        self.assertIn(("violation", "shot_clock"), kinds)
        self.assertIn(("whistle", "shot_clock"), kinds)
        self.assertIn(("turnover", "shot_clock"), kinds)


class ThreePointTest(unittest.TestCase):
    def test_is_three_matches_line_distance(self):
        for name, c in COURTS.items():
            for side in (-1, 1):
                L = c.half_length
                for x in np.linspace(side * (L - 0.05), side * (L - c.three_corner_x_len - 1.0), 80):
                    for y in c.three_corner_dist + c.line_width / 2 + np.linspace(-0.0605, 0.0595, 25):    # off the edge itself
                        for yy in (y, -y):
                            with self.subTest(court=name, x=float(x), y=float(yy)):
                                self.assertEqual(c.is_three((x, yy), side), c.three_line_distance((x, yy), side) > 0)


class ValidationTest(unittest.TestCase):
    def test_unknown_inputs_raise(self):
        for kw in (dict(start="halfcort"), dict(outcomes=["make_tree"]), dict(weights={"make_tree": 1.0}),
                   dict(defense="zones")):
            with self.subTest(**{k: str(v) for k, v in kw.items()}):
                with self.assertRaises(ValueError):
                    simulate(duration=0.1, warmup=0.0, **kw)
        with self.assertRaisesRegex(ValueError, "halfcourt"):
            simulate(duration=0.1, warmup=0.0, start="halfcort")

    def test_accepted_aliases(self):
        r = simulate(duration=0.1, warmup=0.0, defense="zone", start="halfcourt", outcomes=["dunk"], weights={"dunk": 2.})
        self.assertEqual(r["game"].defense_scheme, "zone_23")
        for start in ("shot_clock_violation", "pnr", "stepback_three", "tipoff"):
            self.assertEqual(len(simulate(duration=0.1, warmup=0.0, start=start)["frames"]), 3)


class StepChanceTest(unittest.TestCase):
    def test_exact_at_60hz_and_rate_preserving(self):
        for p in (0.002, 0.02, 0.05):
            for fps in (30.0, 60.0):
                g = Game(get_court("nba"), np.random.default_rng(0), fps=fps, n_refs=0)
                self.assertEqual(step_chance(p, g.dt), p)
            for fps in (24.0, 25.0, 50.0):
                dt = Game(get_court("nba"), np.random.default_rng(0), fps=fps, n_refs=0).dt
                self.assertAlmostEqual((1 - step_chance(p, dt)) ** round(1 / dt), (1 - p) ** 60, places=12)


class RefereeTest(unittest.TestCase):
    def test_extra_referees_are_positioned(self):
        g = Game(get_court("nba"), np.random.default_rng(1), n_refs=5)
        g.place_halfcourt(0)
        pos = np.array([r.pos for r in g.refs])
        self.assertTrue(all(np.linalg.norm(p) > 3 for p in pos))
        self.assertGreater(min(np.linalg.norm(a - b) for i, a in enumerate(pos) for b in pos[i + 1:]), 0.5)
        for r in g.refs:
            r.move_locked = False
        g._refs_update(0)
        self.assertTrue(all(r.target is not None and np.linalg.norm(r.target) > 3 for r in g.refs))


class BallVelocityTest(unittest.TestCase):
    def test_offset_derivative_added(self):
        fps, T = 30.0, 6
        frames = [dict(ball_pos=np.zeros(3, np.float32), ball_vel=np.ones(3, np.float32), cut=(i == 4)) for i in range(T)]
        before = np.zeros((T, 3))
        after = np.zeros((T, 3))
        after[2:4, 0] = (0.1, 0.3)
        _sync_ball_vel(frames, before, after, fps)
        vx = [float(f["ball_vel"][0]) for f in frames]
        self.assertAlmostEqual(vx[0], 1.0)
        self.assertAlmostEqual(vx[2], 1.0 + 0.1 * fps, places=4)
        self.assertAlmostEqual(vx[3], 1.0 + 0.2 * fps, places=4)
        self.assertAlmostEqual(vx[4], 1.0, places=4)          # camera cut: no difference across it
        self.assertAlmostEqual(vx[5], 1.0, places=4)
        self.assertTrue(all(float(f["ball_pos"][0]) == 0.0 for f in frames))   # positions untouched


class RimAfterMadeTest(unittest.TestCase):
    def test_no_rim_hit_after_make(self):
        g = Game(get_court("nba"), np.random.default_rng(2), n_refs=0)
        g.place_halfcourt(0)
        b, rim = g.ball, g.c.rim_center(g.side(0))
        b.state, b.flight_kind, b.shooter, b.live, b.made_flag = Ball.FLIGHT, "shot", 0, True, False
        b.shot_info = dict(shooter=0, team=0, points=2, kind="jump_shot", side=g.side(0), t=0.0, xy=np.zeros(2))
        b.st.pos = rim.copy()
        contacts = [Contact(0.0, "rim", rim, 1, 1.0), Contact(0.0, "made", rim, 1, 3.0), Contact(0.0, "rim", rim, 1, 1.0)]
        with patch.object(g.phys, "step", side_effect=[contacts, [Contact(0.0, "rim", rim, 1, 1.0)]]):
            g.step()
            g.step()
        kinds = [e.type for e in g.events]
        self.assertEqual(kinds.count("made"), 1)
        self.assertEqual(kinds.count("rim_hit"), 1)
        self.assertLess(kinds.index("rim_hit"), kinds.index("made"))


class SmallGuardsTest(unittest.TestCase):
    def test_wrist_folded_back_keeps_length(self):
        joints = np.zeros((1, 29, 3), np.float32)
        joints[0, J["r_elbow"]], joints[0, J["r_wrist"]], joints[0, J["r_hand"]] = (0, 0, 1.0), (0.25, 0, 1.0), (0.17, 0, 1.0)
        joints[0, J["l_elbow"]], joints[0, J["l_wrist"]], joints[0, J["l_hand"]] = (0, 0, 1.0), (0, 0.25, 1.0), (0, 0.33, 1.0)
        frames = [dict(joints=joints.copy())]
        steady_wrists(frames)
        out = frames[0]["joints"][0]
        h = out[J["r_hand"]] - out[J["r_wrist"]]
        self.assertAlmostEqual(float(np.linalg.norm(h)), 0.08, places=5)
        self.assertAlmostEqual(math.degrees(math.acos(float(h[0]) / 0.08)), math.degrees(WRIST_MAX_BEND), places=3)
        np.testing.assert_array_equal(out[J["l_hand"]], joints[0, J["l_hand"]])     # in range: untouched

    def test_protect_out_reset(self):
        g = Game(get_court("nba"), np.random.default_rng(0), n_refs=0)
        self.assertEqual(g.ball.protect_out, 0.0)
        g.ball.protect_out = 0.7
        g._reset_dribble(g.players[0])
        self.assertEqual(g.ball.protect_out, 0.0)

    def test_lane_marks(self):
        def marks(court):
            c = get_court(court)
            return sorted({round(float(c.half_length - pts[0, 0]), 4) for name, pts, *_ in c.line_polylines() if name.startswith("lane_mark_R")})
        self.assertEqual(marks("nba"), [round(d * FT, 4) for d in (7, 8, 11, 14)])
        self.assertEqual(marks("fiba"), [1.75, 2.6, 3.0, 3.85, 4.7])


if __name__ == "__main__":
    unittest.main()
