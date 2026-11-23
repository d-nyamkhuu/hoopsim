"""Offensive sets, defensive schemes, and tactical analytics tests."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from hoopsim.sim.action_capture import ALIASES, apply_capture, library, retarget
from hoopsim.core.ball_surface import panel_height
from hoopsim.assets.textures import BALL_DESIGNS, ball_texture
from hoopsim.sim.motion import A, ActionState, Animator
from hoopsim.broadcast import display_timeline
from hoopsim.camera import CameraOperator, camera_arrays, project
from hoopsim.core.court import get_court
from hoopsim.sim.events import SHOWCASES, EventNotFound, event_selector, matching_event, preferred_start
from hoopsim.sim.game import DRIBBLE_IMPACT, Ball, Game, PossessionPlan
from hoopsim.export import ACTION_MAP, _decode_instance, _instance_palette
from hoopsim.sim.physics import BallPhysics, BallState, plan_shot
from hoopsim.sim.plays import _strip_direction, assign_marks, dead_ball, finish, free_throws, jump_ball, pick_and_roll, inbound_after_make
from hoopsim.sim.scenarios import REST, timeout
from hoopsim.pipeline import ClipConfig, generate_clip, human_variant
from hoopsim.render.faces import gaze_angles
from hoopsim.sim.runner import simulate
from hoopsim.core.skeleton import Body, J, PoseParams, assemble
from tests.metrics import contact_skate, continuity, showcase_metrics




class TacticalTests(unittest.TestCase):
    def test_seven_showcases_at_video_rate(self):
        from tests.metrics import TACTIC_SECONDS, tactical_metrics
        from hoopsim.sim.scenarios import TACTICAL_STARTS

        for start, seconds in TACTIC_SECONDS.items():
            with self.subTest(start=start):
                result = simulate(start=start, seed=15, fps=24, duration=seconds, environment="gym")
                events, frames = result["events"], result["frames"]
                m = tactical_metrics(result)
                self.assertGreater(m["running_samples"], 0)
                self.assertEqual(m["both_high"], 0)
                self.assertLessEqual(m["max_foot_twist_deg"], 45.)
                self.assertLessEqual(m["max_elbow_angle_deg"], 172.)
                self.assertLess(m["max_head_yaw_step_deg"], 25.)
                self.assertLess(m["max_world_head_yaw_step_deg"], 25.)
                self.assertLess(m["max_rel_hand_step_m"], 0.38)
                self.assertLess(m["max_all_hand_step_m"], 0.38)
                self.assertLessEqual(m["max_held_spin_rad_s"], 8.)
                self.assertGreaterEqual(m["min_pelvis_sep_m"], 0.45)
                self.assertGreater(m["min_wall_clearance_m"], 0.)
                self.assertEqual(m["player_oob_samples"] + m["ball_oob_samples"] + m["out_of_bounds_events"], 0)
                def by_type(kind):
                    return next(e for e in events if e["type"] == kind)

                opening, shot, made = map(by_type, ("possession_start", "shot", "made"))
                attrs = opening["attrs"]
                self.assertEqual(attrs["play_type"], TACTICAL_STARTS[start])
                scheme = attrs["defense_scheme"]
                if start == "zone_offense":
                    self.assertIn(scheme, ("zone_23", "zone_32"))
                else:
                    self.assertEqual(scheme, "press" if start == "fullcourt_press" else "man")
                self.assertIsNone(attrs["pnr_coverage"])
                self.assertEqual((shot["team"], shot["player"]), (opening["team"], made["player"]))
                self.assertLess(shot["frame"], made["frame"])
                self.assertEqual(shot["attrs"]["points"], 2 if start in ("dho", "horns_split", "fullcourt_press") else 3)
                self.assertEqual(shot["attrs"]["foot_to_3pt_line_m"] > 0, made["attrs"]["points"] == 3)
                passes = [e for e in events if e["type"] == "pass" and e["frame"] < shot["frame"]]
                self.assertEqual(passes[-1]["other"], shot["player"])
                if start == "dho":
                    exchange = by_type("handoff")
                    self.assertEqual(exchange["player"], passes[0]["other"])
                    self.assertEqual(exchange["other"], shot["player"])
                    sample = frames[exchange["frame"]]
                    self.assertEqual(sample["ball_holder"], exchange["other"])
                    self.assertLess(np.linalg.norm(sample["pos"][exchange["player"]] - sample["pos"][exchange["other"]]), 1.25)
                elif start == "pindown":
                    screen = by_type("screen")
                    self.assertEqual(screen["other"], shot["player"])
                    self.assertLess(screen["frame"], passes[0]["frame"])
                    route = np.linalg.norm(frames[passes[0]["frame"]]["pos"][shot["player"]] -
                                           frames[screen["frame"]]["pos"][shot["player"]])
                    self.assertGreater(route, 3.)
                elif start == "horns_split":
                    cut = by_type("backdoor_cut")
                    self.assertEqual((cut["player"], cut["other"]), (shot["player"], passes[0]["other"]))
                    self.assertEqual(passes[-1]["attrs"]["kind"], "bounce")
                    self.assertEqual(shot["attrs"]["kind"], "layup")
                elif start == "post_iso":
                    trap = by_type("double_team")
                    self.assertEqual(trap["other"], passes[-1]["player"])
                    self.assertNotEqual(trap["player"], trap["attrs"]["on_ball_defender"])
                    self.assertTrue(any(f["action"][trap["other"]] == "post_up" for f in frames[:passes[0]["frame"]]))
                    self.assertEqual(passes[-1]["attrs"]["kind"], "skip")
                    self.assertLess(trap["frame"], passes[-1]["frame"])
                    self.assertGreater(abs(passes[-1]["xy"][1] - shot["xy"][1]), 6.)
                elif start == "fullcourt_press":
                    self.assertLess(by_type("inbound")["frame"], opening["frame"])
                    self.assertLess(opening["xy"][0] * frames[0]["attack_side"], 0.)
                    advance = passes[1]
                    marker = frames[advance["frame"]]["guarding_pid"]
                    defender = np.flatnonzero(marker == advance["player"])[0]
                    pos = frames[advance["frame"]]["pos"]
                    self.assertLess(np.linalg.norm(pos[defender] - pos[advance["player"]]), 2.)
                    self.assertGreater(by_type("screen")["xy"][0] * frames[0]["attack_side"], 0.)
                else:
                    drive = by_type("drive")
                    kick = next(e for e in passes if e["attrs"]["kind"] == "skip")
                    self.assertLess(drive["frame"], kick["frame"])
                    if start == "zone_offense":
                        self.assertEqual([p["attrs"]["kind"] for p in passes], ["chest", "skip", "chest"])
                        self.assertEqual(passes[-1]["player"], kick["other"])
                        changes = np.diff([f["guarding_pid"] for f in frames[:shot["frame"]]], axis=0)
                        self.assertTrue(changes.any())

    def test_pnr_coverages_and_three_reads(self):
        from hoopsim.sim import plays

        depth, pressure = {}, {}
        for coverage, outcome, read in (("drop", "make_jumper", "handler"), ("hedge", "make_three", "kickout"),
                                        ("switch", "make_layup", "roller")):
            # Run identical starting geometry and identical outcome RNG up to the screen.
            possession = plays.possession
            def opening(game, plan=None, **kwargs):
                if plan is not None:
                    plan.outcome = outcome
                    kwargs["coverage"] = coverage
                return possession(game, plan, **kwargs)
            with self.subTest(coverage=coverage), patch.object(plays, "possession", opening):
                result = simulate(start="pnr", seed=15, fps=24, duration=9)
                events, frames = result["events"], result["frames"]
                start, screen, shot = (next(e for e in events if e["type"] == kind)
                                       for kind in ("possession_start", "screen", "shot"))
                self.assertEqual(start["attrs"]["pnr_coverage"], coverage)
                self.assertEqual(screen["attrs"]["read"], read)
                handler, big = screen["other"], screen["player"]
                before = frames[screen["frame"]]["guarding_pid"]
                big_def = np.flatnonzero(before == big)[0]
                guard = np.flatnonzero(before == handler)[0]
                frame = frames[screen["frame"] + 36]
                marks, pos = frame["guarding_pid"], frame["pos"]
                depth[coverage] = np.linalg.norm(pos[big_def] - result["game"].basket_xy(screen["team"]))
                pressure[coverage] = np.linalg.norm(pos[big_def] - pos[handler])
                switches = [e for e in events if e["type"] == "switch" and e["frame"] < shot["frame"]]
                if coverage == "switch":
                    self.assertEqual((switches[0]["player"], switches[0]["other"]), (guard, big_def))
                    self.assertEqual((marks[guard], marks[big_def]), (big, handler))
                    np.testing.assert_array_equal(np.sort(before), np.sort(marks))
                else:
                    self.assertFalse(switches)
                    np.testing.assert_array_equal(before, marks)
                if read == "handler":
                    self.assertEqual(shot["player"], handler)
                else:
                    feed = next(e for e in events if e["type"] == "pass")
                    self.assertEqual(feed["attrs"]["kind"], "bounce" if read == "roller" else "skip")
                    self.assertEqual(shot["player"], feed["other"])
                    self.assertEqual(shot["player"] == big, read == "roller")
        self.assertGreater(depth["hedge"] - depth["drop"], 1.5)
        self.assertGreater(pressure["drop"] - pressure["hedge"], 1.)
        self.assertGreater(pressure["hedge"] - pressure["switch"], 0.4)

    def test_live_set_selection_and_single_coverage_post_finishes(self):
        from hoopsim.sim.game import OUTCOMES
        from hoopsim.sim.plays import SET_SPOTS

        starts = set()
        for seed in (2, 6, 10, 13, 21, 44):
            weights = {name: float(name == "make_hook") for name in OUTCOMES} if seed == 44 else None
            result = simulate(seed=seed, weights=weights, fps=24, duration=0.25, warmup=0.1)
            event = next(e for e in result["events"] if e["type"] == "possession_start")
            starts.add(event["attrs"]["play_type"])
        self.assertEqual(starts, set(SET_SPOTS))
        for outcome in ("make_hook", "make_jumper"):
            with self.subTest(outcome=outcome):
                result = simulate(start="post_iso", outcomes=[outcome], duration=7, fps=24, seed=15)
                events = result["events"]
                shot = next(e for e in events if e["type"] == "shot")
                entry = next(e for e in events if e["type"] == "pass")
                self.assertEqual(shot["player"], entry["other"])
                self.assertFalse(any(e["type"] == "double_team" for e in events[:events.index(shot)]))
                self.assertEqual(shot["attrs"]["points"], 2)
                self.assertEqual(shot["attrs"]["kind"], "hook_shot" if outcome == "make_hook" else "jump_shot")
                self.assertEqual(shot["attrs"].get("fadeaway", False), outcome == "make_jumper")

    def test_zone_shift_press_depth_and_seeded_selection(self):
        def targets(scheme, backcourt=False):
            game = Game(get_court("nba"), np.random.default_rng(7), defense=scheme, attack_side0=1)
            assign_marks(game)
            game.place_halfcourt(0)
            h = game.team(0)[0]
            if backcourt:
                h.pos = np.array([-8., 2.])
            game.give_ball(h)
            game.ball.st.pos[:2] = h.pos
            game.tactics_update()
            return np.stack([d.target for d in game.team(1)]), game
        z23, g = targets("zone_23")
        z32, _ = targets("zone_32")
        np.testing.assert_allclose(targets("zone")[0], z23)
        self.assertGreater(np.linalg.norm(z23 - z32), 4.)
        for scheme in ("zone_23", "zone_32"):
            before, game = targets(scheme)
            game.ball.st.pos[:2] = game.spots(0)["corner_r"]
            game.tactics_update()
            after = np.stack([d.target for d in game.team(1)])
            self.assertGreater(np.linalg.norm(after - before, axis=1).max(), 2.)
            self.assertLess(np.linalg.norm(after - game.ball.st.pos[:2], axis=1).min(), 2.5)
        man, _ = targets("man", True)
        press, game = targets("press", True)
        h = game.team(0)[0]
        self.assertLess(np.linalg.norm(press[0] - h.pos), 1.)
        self.assertGreater(np.linalg.norm(man[0] - h.pos), 1.8)
        np.testing.assert_allclose(targets("press")[0], targets("man")[0])
        def draw(seed):
            return Game(g.c, np.random.default_rng(seed), defense=None).defense_scheme
        self.assertEqual({draw(i) for i in range(48)}, {"man", "zone_23", "zone_32", "press"})
        self.assertEqual(draw(13), draw(13))

    def test_analytics_export_round_trip(self):
        import json

        with tempfile.TemporaryDirectory() as tmp:
            cfg = ClipConfig(start="post_iso", seed=15, fps=24, duration=7, court="nba", defense="man",
                             environment="outdoor", mpfb=False, render=False, formats=["events"], pace=1.)
            root = Path(generate_clip(cfg, str(Path(tmp) / "clip"), progress=lambda _: None))
            scene = json.loads((root / "scene.json").read_text())
            clip = json.loads((root / "labels/clip.json").read_text())
            frames = [json.loads(line) for line in (root / "labels/master.jsonl").read_text().splitlines()]
            self.assertEqual(scene["events"], clip["events"])
            self.assertEqual([e for row in frames for e in row["events"]], clip["events"])
            shot = next(e for e in clip["events"] if e["type"] == "shot")
            a = shot["attrs"]
            self.assertTrue(0 < a["entry_angle_deg"] <= 90)
            self.assertTrue(3.05 < a["apex_m"] < 9.)
            self.assertTrue(0 < a["release_speed_mps"] < 20)
            self.assertTrue(0 < a["backspin_rpm"] < 300)
            self.assertTrue(0 <= a["shooter_speed_mps"] < 10)
            self.assertTrue(0 < a["closest_defender_dist_m"] < 15)
            self.assertTrue(0 < a["contest_hand_to_ball_m"] < 15)
            self.assertGreater(a["foot_to_3pt_line_m"], 0)
            self.assertEqual(a["points"], 3)
            opening = next(e["attrs"] for e in clip["events"] if e["type"] == "possession_start")
            self.assertEqual((opening["play_type"], opening["defense_scheme"]), ("post_iso", "man"))
            with np.load(root / "gt.npz") as gt:
                contact, guarding = gt["foot_contact"], gt["guarding_pid"]
                self.assertEqual(contact.shape, (len(frames), len(clip["people"]), 2))
                self.assertEqual(contact.dtype, np.bool_)
                self.assertTrue(gt["airborne"].any())
                self.assertFalse(contact[gt["airborne"]].any())
                self.assertTrue(np.logical_xor(contact[..., 0], contact[..., 1]).any())
                self.assertTrue(contact.all(axis=-1).any())
                for fi, row in enumerate(frames):
                    for p in row["objects"]:
                        pid = p["track_id"]
                        self.assertEqual(p["foot_contact"], contact[fi, pid].tolist())
                        self.assertEqual(p["guarding_pid"], None if guarding[fi, pid] < 0 else guarding[fi, pid])
                        if p["team"] == 1 - row["game"]["possession_team"]:
                            self.assertEqual(clip["people"][p["guarding_pid"]]["team"], row["game"]["possession_team"])
                        else:
                            self.assertIsNone(p["guarding_pid"])

    def test_blocked_shot_arc_and_corner_geometry(self):
        result = simulate(seed=1, duration=3.3, required_event="block", max_event_attempts=1, pace=1.5)
        shot = next(e for e in result["events"] if e["type"] == "shot")
        block = next(e for e in result["events"] if e["type"] == "block")
        self.assertIsNone(shot["attrs"]["entry_angle_deg"])
        heights = [f["ball_pos"][2] for f in result["frames"][shot["frame"]:block["frame"]+1]]
        self.assertLess(abs(shot["attrs"]["apex_m"] - max(heights)), 0.25)
        for court in ("nba", "fiba", "wnba", "ncaa"):
            c = get_court(court)
            for side in (-1, 1):
                for delta in (-0.3, 0., 0.3):
                    corner = [side * (c.half_length - 0.5), c.three_corner_dist + delta]
                    top = [c.basket_x(side) - side * (c.three_radius + delta), 0.]
                    for point in (corner, top):
                        self.assertAlmostEqual(c.three_line_distance(point, side), delta - c.line_width/2)


if __name__ == "__main__":
    unittest.main()
