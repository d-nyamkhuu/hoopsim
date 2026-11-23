"""Motion repertoire, dribble moves, finishes, and action capture tests."""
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




class MotionRepertoireTests(unittest.TestCase):
    def test_shooting_profiles_use_private_rng_and_change_the_motion(self):
        forms = {}
        for seed in range(30):
            rng, baseline = (np.random.default_rng(seed) for _ in range(2))
            anim = Animator(Body(1.96), rng)
            baseline.random(5)  # the original gait phase and four locomotion style draws
            self.assertEqual(rng.random(), baseline.random())
            if anim.shot_form in forms:
                continue
            action = ActionState("jump_shot")
            samples = []
            for i in range(80):
                pose, ball, info = anim.update(i/60, 1/60, [0, 0], [0, 0], 0., action)
                samples.append((pose[J["r_hand"], 2], pose[J["pelvis"], 2], info["air"]))
                if ball is not None:
                    self.assertLess(np.linalg.norm(Game._hand_pads(pose)-ball, axis=1).min(), 0.139)
            samples = np.array(samples)
            self.assertTrue(0.82 <= anim.shot.jump[1] / A["jump_shot"].jump[1] <= 1.18)
            forms[anim.shot_form] = (action.definition.duration * action.definition.release,
                                     samples[:19, 1].min(), samples[:, 2].max(), samples[24, 0])
        self.assertEqual(set(forms), {"high_two_motion", "quick_one_motion", "classic", "set_push"})
        self.assertGreater(forms["high_two_motion"][0] - forms["quick_one_motion"][0], 0.10)
        self.assertTrue((np.ptp(list(forms.values()), axis=0) > [0.10, 0.05, 0.03, 0.20]).all())

    def test_fadeaway_turn_lean_and_counterbalance(self):
        def sample(fade):
            anim = Animator(Body(1.96), np.random.default_rng(8))
            action = ActionState("jump_shot", fadeaway=fade)
            poses = []
            for i in range(80):
                j, _, _ = anim.update(i/60, 1/60, [0, 0], [0, 0], 0., action)
                poses.append([anim.lean, anim.twist, j[J["r_ankle"], 0]-j[J["l_ankle"], 0],
                              max(j[J["r_ankle"], 2], j[J["l_ankle"], 2])])
            return np.array(poses), round(60*anim.shot.duration*anim.shot.release)
        base, release = sample(False)
        fade, _ = sample(True)
        self.assertLess(fade[release, 0], base[release, 0]-0.12)
        self.assertLess(fade[release, 1], base[release, 1]-0.16)
        self.assertGreater(fade[release+3, 2]-base[release+3, 2], 0.12)
        self.assertLess(fade[-1, 3], 0.11)

    def test_finishes_have_distinct_hand_paths_and_ava_labels(self):
        def path(name, mirrored):
            anim = Animator(Body(2.02), np.random.default_rng(2), mirrored)
            action = ActionState(name, aim=np.array([0.55, 0., 3.20]))
            frames = []
            for i in range(61):
                j, _, _ = anim.update(i*A[name].duration/60, A[name].duration/60, [0, 0], [0, 0], 0., action)
                frames.append(j[[J["r_hand"], J["l_hand"]]] - j[J["pelvis"]])
            return np.array(frames)
        for left in (False, True):
            for name, parent in (("dunk_onehand", "dunk"), ("finger_roll", "layup"),
                                 ("reverse_layup", "layup"), ("euro_step", "layup"),
                                 ("pass_skip", "pass_overhead"), ("pass_handoff", "pass_chest")):
                with self.subTest(name=name, left=left):
                    delta = np.linalg.norm(path(name, left)-path(parent, left), axis=-1)
                    self.assertGreater(delta[10:42].mean(), 0.10)
                    self.assertEqual(ACTION_MAP[name], ACTION_MAP[parent])
        for name in ("behind_back", "spin_move", "hesitation"):
            self.assertEqual(ACTION_MAP[name], "dribble")
        self.assertEqual(ACTION_MAP["pump_fake"], "hold_ball")

    def test_showcase_kinematics_ball_contact_and_results(self):
        for start in SHOWCASES:
            with self.subTest(start=start):
                result = simulate(required_event=start, duration=7, seed=15, fps=24, max_event_attempts=1)
                fs, events = result["frames"], result["events"]
                m = showcase_metrics(result)
                self.assertGreater(m["running_samples"], 0)
                self.assertEqual(m["both_high"], 0)
                self.assertLessEqual(m["max_foot_twist_deg"], 45.)
                self.assertLessEqual(m["max_elbow_angle_deg"], 172.)
                self.assertLess(m["max_head_yaw_step_deg"], 25.)
                self.assertLess(m["max_world_head_yaw_step_deg"], 25.)
                self.assertLess(m["max_rel_hand_step_m"], 0.38)
                self.assertLessEqual(m["max_held_spin_rad_s"], 8.)
                self.assertLess(m["max_held_yaw_error_rad_s"], 1e-4)
                self.assertGreater(m["moving_impacts"], 0)
                self.assertGreaterEqual(m["min_bounce_ratio"], 0.70)
                np.testing.assert_allclose([m["min_rise_g"], m["max_rise_g"]], 1., atol=1e-5)

                gather, shot, made = (next(e for e in events if e["type"] == typ)
                                      for typ in ("shot_start", "shot", "made"))
                h, release = shot["player"], shot["frame"]
                kind = gather["attrs"]["kind"]
                self.assertEqual((made["player"], made["attrs"]["kind"], made["attrs"]["points"]), (h, kind, 2))
                self.assertLess(release, made["frame"])
                self.assertTrue(shot["attrs"]["planned_make"])
                lift = fs[gather["frame"]:release]
                for f in lift:
                    self.assertEqual(f["ball_holder"], h)
                    gap = np.linalg.norm(Game._hand_pads(f["joints"][h]) - f["ball_pos"], axis=1).min()
                    self.assertLessEqual(gap, result["court"].ball_radius + 0.018)
                rim = result["game"].basket_xy(shot["team"])
                if start == "onehand_dunk":
                    # 48% through the action, scaled by gather -> release (a footwork template time-stretches it)
                    f = lift[round(len(lift) * 0.48 / A[kind].release)]
                    fw = np.array([np.cos(f["yaw"][h]), np.sin(f["yaw"][h])])
                    self.assertLess((f["ball_pos"][:2]-f["pos"][h]) @ fw, -0.09)
                    offhand = "r_hand" if result["game"].people[h].left_handed else "l_hand"
                    self.assertGreater(np.linalg.norm(f["joints"][h, J[offhand]]-f["ball_pos"]), 0.8)
                    self.assertGreater(lift[-1]["ball_pos"][2], result["court"].rim_height + 0.06)
                    self.assertLess(fs[release]["ball_vel"][2], 0.)
                elif start == "reverse_layup":
                    self.assertLess(fs[0]["pos"][h, 1] * lift[-1]["pos"][h, 1], 0)
                    self.assertTrue(any(e["type"] == "backboard_hit" and release <= e["frame"] < made["frame"]
                                        for e in events))
                elif start == "euro_step":
                    drive = rim-np.array(gather["xy"])
                    across = np.array([-drive[1], drive[0]]) / np.linalg.norm(drive)
                    speeds = [f["vel"][h] @ across for f in lift]
                    self.assertLess(min(speeds), -1.0)
                    self.assertGreater(max(speeds), 1.0)
                elif start == "pump_fake_drive":
                    fake = [f for f in fs if f["action"][h] == "pump_fake"]
                    heights = [f["ball_pos"][2] for f in fake]
                    self.assertGreater(max(heights)-max(heights[0], heights[-1]), 0.60)
                    ankles = np.stack([f["joints"][h, [J["r_ankle"], J["l_ankle"]]] for f in fake])
                    self.assertLess(np.ptp(ankles, axis=0).max(), 0.035)
                    self.assertTrue(any("contest" in f["action"] for f in fake))
                    self.assertLess(next(e["frame"] for e in events if e["type"] == "contest"),
                                    next(e["frame"] for e in events if e["type"] == "drive"))
                elif start == "spin_move":
                    turns = np.unwrap([f["yaw"][h] for f in fs if f["action"][h] == "spin_move"])
                    self.assertAlmostEqual(np.ptp(turns), 2*np.pi, delta=0.12)
                    self.assertLess(np.abs(np.diff(turns)).max()*24, 7.)
                elif start == "behind_back_drive":
                    rear = []
                    for f in fs:
                        if f["action"][h] != "behind_back" or not f["dribble_phase"] > 0.92:
                            continue
                        yaw = f["yaw"][h]
                        fw = np.array([np.cos(yaw), np.sin(yaw)])
                        d = f["ball_pos"][:2]-f["pos"][h]
                        if d @ fw < -0.12:
                            rear.append(d @ [-fw[1], fw[0]])
                            self.assertLess(np.linalg.norm(Game._hand_pads(f["joints"][h])-f["ball_pos"],
                                                           axis=1).min(), 0.14)
                    self.assertLess(min(rear), -0.18)
                    self.assertGreater(max(rear), 0.18)
                if kind == "finger_roll":
                    self.assertLess(max(f["ball_pos"][2] for f in fs[release:made["frame"]+1]),
                                    result["court"].rim_height + 0.90)

    def test_move_impacts_keep_horizontal_velocity_and_gravity(self):
        for kind in ("behind_back", "hesitation", "spin_move"):
            for left in (False, True):
                with self.subTest(kind=kind, left=left):
                    game = Game(get_court("nba"), np.random.default_rng(17), fps=24)
                    p, b = game.players[0], game.ball
                    p.left_handed = p.anim.left_handed = left
                    p.pos, p.vel = np.zeros(2), np.array([3., 0.])
                    game.give_ball(p, "dribble")
                    p.set_action(kind, 0.)
                    game.t = 0.5
                    b.behind_pocket = float(kind == "behind_back")
                    b.dribble_cross = kind == "behind_back"
                    game.dribble_ball_pos(p, 0.)
                    samples = []
                    for phase in (0.41, DRIBBLE_IMPACT, 0.43, 0.60, 0.75, 0.90):
                        p.pos = p.vel * phase * b.dribble_period
                        b.dribble_phase = phase
                        samples.append(game.dribble_ball_pos(p, 0.))
                    pre, floor, post, a, mid, end = samples
                    np.testing.assert_allclose(floor[:2]-pre[:2], post[:2]-floor[:2], atol=1e-10)
                    self.assertAlmostEqual(floor[2], game.c.ball_radius)
                    self.assertGreaterEqual(np.linalg.norm(post[:2]-floor[:2]) /
                                            (0.01*b.dribble_period*np.linalg.norm(p.vel)), 0.70)
                    self.assertAlmostEqual((2*mid[2]-a[2]-end[2])/(0.15*b.dribble_period)**2, 9.81)

    def test_hesitation_rebound_deceleration_and_burst(self):
        g = Game(get_court("nba"), np.random.default_rng(31), fps=24, n_refs=0)
        g.place_halfcourt(0)
        p = g.players[0]
        # Keep the lane open while measuring the commanded braking and burst.
        for other in g.players[1:]:
            other.pos = np.array([-10.+2*other.pid, 5.])
            g.move(other, other.pos.copy(), 0.)
        p.pos, p.vel = np.array([-7., 0.]), np.array([2.8, 0.])
        g.give_ball(p, "dribble")
        g.start_dribble(p)
        g.move(p, [9., 0.], 3., face=[10., 0.])
        g.script = g.dribble_move(p, "hesitation")
        frames, slow = [], []
        for _ in range(56):
            for _ in range(g.k):
                g.step()
                if p.speed_cap < 1:
                    slow.append(g.t)
            frames.append(g.snapshot())
        self.assertTrue(any(e.type == "hesitation" for e in g.events))
        self.assertTrue(0.16 <= len(slow)*g.dt <= 0.22)
        fake = [f for f in frames if f["action"][p.pid] == "hesitation"]
        self.assertGreater(max(f["ball_pos"][2] for f in fake)-frames[0]["ball_pos"][2], 0.10)
        low = min(np.linalg.norm(f["vel"][p.pid]) for f in fake)
        self.assertLess(low, 1.6)
        self.assertGreater(np.linalg.norm(frames[-1]["vel"][p.pid]), low + 2.0)
        stats = showcase_metrics(dict(frames=frames, fps=24, game=g))
        # Three float32 heights contribute up to two ULPs of second-difference error.
        gravity_atol = 2 * np.spacing(np.float32(1.1)) * g.fps**2 / 9.81
        np.testing.assert_allclose([stats["min_rise_g"], stats["max_rise_g"]], 1., atol=gravity_atol)
        self.assertGreaterEqual(stats["min_bounce_ratio"], 0.70)
        for f in fake:
            if f["dribble_phase"] > 0.92:
                palms = f["joints"][p.pid, [J["r_hand"], J["l_hand"]]]
                self.assertLess(abs(np.linalg.norm(palms-f["ball_pos"], axis=1).min()-g.c.ball_radius), 0.025)

    def test_handoff_contact_and_cross_court_skip_arc(self):
        heights = {}
        for kind, distance in (("handoff", 1.7), ("skip", 10.), ("overhead", 10.)):
            g = Game(get_court("nba"), np.random.default_rng(15), fps=24, n_refs=0)
            g.place_halfcourt(0)
            assign_marks(g)
            p, q = g.team(0)[:2]
            for who in g.players:
                g.move(who, who.pos.copy(), 0.)
            p.pos, q.pos = np.array([-1., -distance/2]), np.array([-1., distance/2])
            g.move(p, p.pos, 0., face=q.pos)
            g.move(q, q.pos, 0., face=p.pos)
            p.yaw, q.yaw = np.pi/2, -np.pi/2
            g.give_ball(p)
            p.set_action("hold", 0.)
            g.step()
            g.script = g.do_pass(p, q, "pass_"+kind)
            frames = []
            for _ in range(54):
                for _ in range(g.k):
                    g.step()
                fr = g.snapshot()
                fr["_capture"] = [(a.info["tn"], a.act.t0, a.left_handed ^ a.act.mirror, g.ball.dribble_hand)
                                  for a in g.people]
                frames.append(fr)
            apply_capture(frames, g.people, 24)
            self.assertEqual(next(e.attrs["kind"] for e in g.events if e.type == "pass"), kind)
            self.assertEqual(next(e.player for e in g.events if e.type == "catch"), q.pid)
            self.assertLess(continuity(frames, [p.pid, q.pid], 24)["max_rel_hand_step_m"], 0.38)
            heights[kind] = max(f["ball_pos"][2] for f in frames)
            if kind == "handoff":
                idx = next(i for i, f in enumerate(frames) if f["ball_holder"] == q.pid)
                self.assertTrue(all(f["ball_state"] == Ball.HELD for f in frames[:idx+1]))
                for f, pid in ((frames[idx-1], p.pid), (frames[idx], q.pid)):
                    self.assertLess(np.linalg.norm(Game._hand_pads(f["joints"][pid])-f["ball_pos"],
                                                   axis=1).min(), 0.14)
                self.assertLess(np.linalg.norm(frames[idx]["ball_pos"]-frames[idx-1]["ball_pos"]), 0.13)
                self.assertGreater(np.linalg.norm(frames[idx+5]["vel"][q.pid]), 0.6)
        self.assertGreater(heights["skip"]-heights["overhead"], 0.35)


if __name__ == "__main__":
    unittest.main()
