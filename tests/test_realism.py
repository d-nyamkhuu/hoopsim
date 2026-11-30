"""Core physics, motion continuity, shot arc, and simulation realism tests."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from sim2rim.sim.action_capture import _KEYED_ELBOW, ALIASES, apply_capture, library, retarget
from sim2rim.core.ball_surface import panel_height
from sim2rim.assets.textures import BALL_DESIGNS, ball_texture
from sim2rim.sim.motion import A, ActionState, Animator
from sim2rim.broadcast import display_timeline
from sim2rim.camera import CameraOperator, camera_arrays, project
from sim2rim.core.court import get_court
from sim2rim.sim.events import SHOWCASES, EventNotFound, event_selector, matching_event, preferred_start
from sim2rim.sim.game import DRIBBLE_IMPACT, Ball, Game, PossessionPlan
from sim2rim.export import ACTION_MAP, _decode_instance, _instance_palette
from sim2rim.sim.physics import BallPhysics, BallState, plan_shot
from sim2rim.sim.plays import _strip_direction, assign_marks, dead_ball, finish, free_throws, jump_ball, pick_and_roll, inbound_after_make
from sim2rim.sim.scenarios import REST, timeout
from sim2rim.pipeline import ClipConfig, generate_clip, human_variant
from sim2rim.render.faces import gaze_angles
from sim2rim.sim.runner import simulate
from sim2rim.core.skeleton import Body, J, PoseParams, assemble
from tests.metrics import contact_skate, continuity, showcase_metrics




class RealismTests(unittest.TestCase):
    def test_video_rate_grip_gaze_and_receiving_continuity(self):
        cases = (
            # 9 s: the forward layup release goes in without the backboard, so the next possession (and its first catch) comes later
            ("transition", 13, "wnba", "make_layup", 1.8, 9., "gym", "make_layup"),
            ("alley_oop", 16, "nba", "alley_oop", 1.5, 9.5, "arena", "alley_oop"),
            ("inbound", 12, "wnba", None, 1.5, 5.5, "gym", "inbound"),
            ("outlet_break", 23, "nba", None, 1.5, 7.5, "arena", "made"),
            # 9 s: the first catch after the bank shot (the receiving check) comes at ~8.4 s
            ("running_bank", 22, "nba", None, 1.5, 9., "arena", "made"),
            # seeds re-picked when per-step chances became step-rate independent (24 fps steps at 72 Hz)
            ("putback", 13, "fiba", "putback", 1.8, 12., "gym", "putback"),
            ("free_throw", 14, "nba", None, 1.0, 6., "arena", "shot:free_throw"),
        )
        for name, seed, court, outcome, pace, duration, environment, target in cases:
            with self.subTest(name=name):
                start = "halfcourt" if name in ("alley_oop", "putback") else name
                result = simulate(start=start, seed=seed, court=court, pace=pace, duration=duration, fps=24,
                                  outcomes=[outcome] if outcome else None, environment=environment,
                                  required_event=target, max_event_attempts=1)
                stats = continuity(result["frames"], [p.pid for p in result["game"].players], 24)
                self.assertLessEqual(stats["max_held_spin_rad_s"], 8.)
                self.assertLess(stats["max_held_yaw_error_rad_s"], 1e-4)
                self.assertLess(stats["max_head_yaw_step_deg"], 25.)
                self.assertLess(stats["max_rel_head_step_m"], 0.14)
                self.assertIsNotNone(stats["max_rel_hand_step_m"])
                self.assertLess(stats["max_rel_hand_step_m"], 0.38)
                if name == "alley_oop":
                    self.assertTrue(any(f["action"][9] == "pickup" for f in result["frames"]))
                if name == "free_throw":
                    self.assertEqual(result["frames"][87]["action"][4], "free_throw")
                    self.assertLessEqual(stats["max_rel_hand_step_m"], 0.30)

    def test_grip_resets_on_cut_and_dribble_spin_eases_at_the_palm(self):
        game = Game(get_court("nba"), np.random.default_rng(9), fps=24)
        game.place_halfcourt(0)
        handler = game.players[0]
        game.give_ball(handler)
        handler.set_action("hold", game.t)
        game.step()
        orientation = game.ball.quat.copy()
        handler.yaw += 2.
        handler.anim.feet = None
        game.cut_flag = True
        game.step()
        np.testing.assert_array_equal(game.ball.quat, orientation)
        game.cut_flag = False

        game.start_dribble(handler)
        game.move(handler, handler.pos + np.array([6., 0.]), 4.)
        ratios = []
        for _ in range(100):
            before = game.ball.quat.copy()
            game.step()
            speed = np.linalg.norm(game.ball.st.vel[:2])
            if speed > 1.:
                spin = 2 * np.arccos(np.clip(abs(before @ game.ball.quat), 0., 1.)) / game.dt
                ratios.append((game.ball.dribble_phase, spin * game.c.ball_radius / speed))
        phase, ratio = np.array(ratios).T
        palm = (phase < 0.05) | (phase > 0.95)
        airborne = (phase > 0.25) & (phase < 0.75)
        self.assertTrue(palm.any() and airborne.any())
        self.assertLess(ratio[palm].max(), 0.08)
        np.testing.assert_allclose(ratio[airborne], 0.35, atol=1e-6)

    def test_gaze_settles_behind_and_reacquires_forward_target(self):
        animator = Animator(Body(), np.random.default_rng(9))
        dt = 1 / 24
        angles = []
        for i, degrees in enumerate([64] * 12 + [179, -179] * 12 + [20] * 6):
            bearing = np.radians(degrees)
            target = np.array([10 * np.cos(bearing), 10 * np.sin(bearing), 2.])
            animator.update(i * dt, dt, np.zeros(2), np.zeros(2), 0., ActionState("hold", look_at=target))
            angles.append(animator.head_yaw)
        self.assertGreater(angles[11], 0.65)
        self.assertLess(max(abs(a) for a in angles[24:36]), 0.08)
        self.assertGreater(angles[-1], 0.20)
        self.assertLessEqual(np.abs(np.diff(angles)).max(), 6.5 * dt + 1e-8)
        animator.feet = None
        animator.update(len(angles) * dt, dt, np.zeros(2), np.zeros(2), 0.,
                        ActionState("hold", look_at=np.array([4., -8., 2.])))
        self.assertLess(animator.head_yaw, -0.65)

    def test_reaches_arrive_at_contact_at_video_rate(self):
        for name, height in (("catch", 1.45), ("pickup", 0.12), ("rebound", 2.38)):
            with self.subTest(name=name):
                anim = Animator(Body(1.96), np.random.default_rng(3))
                aim = np.array([0.40, 0., height])
                action = ActionState(name, t0=1., aim=aim)
                # Sample the exact authored contact instant, with adjacent samples 1/24 s apart.
                contact = action.t0 + A[name].duration * A[name].catch
                hands = []
                for i in range(-24, 1):
                    t = contact + i / 24
                    pose = action if t >= action.t0 else ActionState("idle")
                    j, _, _ = anim.update(t, 1/24, np.zeros(2), np.zeros(2), 0., pose)
                    hands.append(j[[J["l_hand"], J["r_hand"]]] - j[J["pelvis"]])
                self.assertLess(np.linalg.norm(np.diff(hands, axis=0), axis=-1).max(), 0.30)
                self.assertLessEqual(np.linalg.norm(Game._hand_pads(j) - aim, axis=-1).min(), 0.12 + 0.018)

    def test_running_support_arm_coordination_and_joint_limits(self):
        for scenario, seed in (("transition", 13), ("outlet_break", 23), ("running_bank", 22)):
            with self.subTest(scenario=scenario):
                result = simulate(start=scenario, seed=seed, duration=6, fps=30, pace=1.5)
                frames = [f for f in result["frames"] if not f["cut"]]
                players = [p.pid for p in result["game"].players]
                joints = np.stack([f["joints"][players] for f in frames])
                vel = np.stack([f["vel"][players] for f in frames])
                yaw = np.stack([f["yaw"][players] for f in frames])
                fwd = np.stack((np.cos(yaw), np.sin(yaw)), axis=-1)
                running = (np.linalg.norm(vel, axis=-1) > 2) & ~np.stack([f["airborne"][players] for f in frames])
                self.assertGreater(running.sum(), 100)

                def fore_aft_split(part):
                    delta = joints[:, :, J["l_" + part], :2] - joints[:, :, J["r_" + part], :2]
                    return (delta * fwd).sum(-1)

                ankles, wrists = fore_aft_split("ankle"), fore_aft_split("wrist")
                high = joints[:, :, [J["l_ankle"], J["r_ankle"]], 2].min(-1) > 0.16
                self.assertLess(high[running].mean(), 0.015)
                self.assertLess((high & (abs(ankles) < 0.35))[running].mean(), 0.005)
                actions = np.array([f["action"] for f in frames])[:, players]
                samples = (running & ((vel * fwd).sum(-1) > 2.5) & np.isin(actions, ("idle", "ready", "defense"))
                           & (abs(ankles) > 0.25) & (abs(wrists) > 0.12))
                self.assertGreater(samples.sum(), 10)
                self.assertLess((ankles[samples] * wrists[samples] > 0).mean(), 0.15)

                for side in ("l", "r"):
                    foot = joints[:, :, J[side + "_toe"], :2] - joints[:, :, J[side + "_heel"], :2]
                    twist = (np.arctan2(foot[..., 1], foot[..., 0]) - yaw + np.pi) % (2 * np.pi) - np.pi
                    self.assertLessEqual(np.abs(np.degrees(twist)).max(), 55)
                    shoulder, elbow, wrist = [joints[:, :, J[side + "_" + k]] for k in ("shoulder", "elbow", "wrist")]
                    upper, lower = shoulder - elbow, wrist - elbow
                    cos_angle = (upper * lower).sum(-1) / (np.linalg.norm(upper, axis=-1) * np.linalg.norm(lower, axis=-1))
                    self.assertLess(np.degrees(np.arccos(cos_angle.min())), 170)

    def test_jog_keeps_support_and_sprint_has_brief_flight(self):
        for speed, min_flight, max_flight in ((3.8, 0., 0.), (5.5, 0.06, 0.14), (7.5, 0.12, 0.20)):
            with self.subTest(speed=speed):
                anim = Animator(Body(1.96), np.random.default_rng(6))
                velocity = np.array([speed, 0.])
                flight = []
                for i in range(360):
                    t = i / 90
                    anim.update(t, 1 / 90, t * velocity, velocity, 0., ActionState("idle"))
                    if i >= 90:
                        flight.append(all(f["swing"] for f in anim.feet))
                self.assertGreaterEqual(np.mean(flight), min_flight)
                self.assertLessEqual(np.mean(flight), max_flight)

    def test_running_wrists_move_continuously_with_and_without_capture(self):
        body = Body(1.96)
        for capture in (True, False):
            with self.subTest(capture=capture), patch("sim2rim.sim.motion.USE_MOCAP", capture):
                anim = Animator(body, np.random.default_rng(35))
                pos, hands, splits = np.zeros(2), [], []
                for i in range(240):
                    vel = np.array([min(6., 4 * i / 60), 0.])
                    pos += vel / 60
                    action = ActionState(("ready", "idle", "defense")[i // 80])
                    j, _, _ = anim.update(i / 60, 1 / 60, pos, vel, 0., action)
                    hands.append(j[[J["l_wrist"], J["r_wrist"]]] - j[J["pelvis"]])
                    if vel[0] > 2.5:
                        splits.append([j[J["l_" + part], 0] - j[J["r_" + part], 0] for part in ("ankle", "wrist")])
                self.assertLess(np.linalg.norm(np.diff(hands, axis=0), axis=-1).max(), 7.0 / 60)
                foot, hand = np.array(splits).T
                samples = (abs(foot) > 0.25) & (abs(hand) > 0.12)
                self.assertGreater(samples.sum(), 60)
                self.assertLess((foot[samples] * hand[samples] > 0).mean(), 0.10)

    def test_cut_pivots_the_support_shoe_about_its_toe(self):
        anim = Animator(Body(1.96), np.random.default_rng(7))
        pos = np.zeros(2)
        pose, _, _ = anim.update(0., 1/60, pos, pos, 0., ActionState("idle"))
        anim.phase = 0.55  # left shoe supporting, right shoe swinging
        turned, _, _ = anim.update(1/60, 1/60, pos + [0.035, 0.], np.array([2.1, 0.]), -0.9, ActionState("idle"))
        self.assertFalse(anim.feet[0]["swing"])
        self.assertLess(abs(anim.feet[0]["yaw"] + 0.9), np.pi / 4 + 1e-8)
        np.testing.assert_allclose(turned[J["l_toe"], :2], pose[J["l_toe"], :2], atol=1e-6)

    def test_athletic_variants_and_partial_mpfb_cache(self):
        rng = np.random.default_rng(4)
        with tempfile.TemporaryDirectory() as folder, patch("sim2rim.assets.humans.LIB_DIR", folder), \
                patch("sim2rim.assets.humans.make_variant") as bake:
            for kind, roles, weights in (("player", ("PG", "SG", "SF"), {0.4, 0.5}),
                                         ("player", ("PF", "C"), {0.45, 0.5}), ("referee", ("REF",), {0.5, 0.55})):
                for role in roles:
                    sampled = set()
                    for _ in range(32):
                        human_variant(rng, kind=kind, role=role)
                        sampled.add(bake.call_args.kwargs["weight"])
                    self.assertEqual(sampled, weights, role)
            # Same sex, race, height and musculature, with only the alternate weight baked.
            name = "v5x_f_mixed_mu55_w50_h100_a50.npz"
            cached = Path(folder, name)
            cached.touch()
            bake.reset_mock()
            first = Mock()
            first.choice.side_effect = lambda values: values[0]
            self.assertEqual(human_variant(first, female=True, role="C", blender_cmd="blender"), str(cached))
            bake.assert_not_called()

    def test_transition_sideline_referee_lane(self):
        from sim2rim.sim.plays import game_script
        g = Game(get_court("nba"), np.random.default_rng(4), start="transition", environment="gym")
        g.script = game_script(g)
        g.step()
        far = g.refs[2]
        # A runner cuts toward the far official during the break.
        g.players[-1].pos = far.pos - [0., 0.45]
        g.players[-1].vel[:] = [0., 2.]
        for _ in range(120):
            g.step()
            for ref in g.refs[1:]:
                self.assertLessEqual(abs(ref.target[1]), g.c.half_width + 0.90)
                self.assertLessEqual(abs(ref.pos[1]), g.c.half_width + 0.90)

    def test_period_end_gym_wall_recovery(self):
        from sim2rim.sim.scenarios import period_end
        g = Game(get_court("nba"), np.random.default_rng(2), start="period_end", environment="gym")
        g.scenario_t = 0.1
        g.script = period_end(g)
        for _ in range(180):
            g.step()
            if g.dead_ball:
                break
        self.assertEqual(g.phase, "period_end")
        L, W = g.c.half_length, g.c.half_width
        ref = g.refs[0]
        side = np.sign(ref.pos[0])
        ball = g.ball
        ball.state, ball.holder = Ball.LOOSE, None
        ball.st.pos[:] = [side * (L + 2.10), ref.pos[1], g.phys.r]
        ball.st.vel[:] = [side * 1.4, 0., 0.]
        bounced = False
        for _ in range(300):
            g.step()
            self.assertLessEqual(abs(ref.target[0]), L + 1.85)
            self.assertLessEqual(abs(ref.target[1]), W + 0.95)
            self.assertLessEqual(abs(ref.pos[0]), L + 2.)
            if g.holder() is ref:
                break
            self.assertLessEqual(abs(ball.st.pos[0]) + g.phys.r, L + 2.25)
            bounced |= ball.st.vel[0] * side < 0
        self.assertTrue(bounced)
        self.assertIs(g.holder(), ref)

    def test_high_jumps_fold_then_extend_the_legs(self):
        for name in ("dunk", "rebound", "block", "jump_ball"):
            with self.subTest(action=name):
                anim = Animator(Body(1.96), np.random.default_rng(6))
                act = ActionState(name, aim=np.array([0.3, 0., 3.1]))
                apex = round((act.takeoff + act.landing) * 30)
                touchdown = round(act.landing * 60)
                poses, leans, air = [], [], []
                for i in range(touchdown + 9):
                    j, _, info = anim.update(i / 60, 1 / 60, np.zeros(2), np.zeros(2), 0., act)
                    poses.append(j)
                    leans.append(anim.lean)
                    air.append(info["air"])
                j = poses[apex]
                for side in "lr":
                    hip, knee, ankle = [j[J[f"{side}_{part}"]] for part in ("hip", "knee", "ankle")]
                    cosine = (knee - hip) @ (ankle - knee) / (anim.b.thigh * anim.b.shank)
                    self.assertLess(cosine, np.cos(np.radians(65)))
                    self.assertLess(ankle[2], knee[2])
                    # Remove the jump trajectory to isolate the foot tuck from the landing crouch.
                    shoe = np.array([pose[J[f"{side}_ankle"]] for pose in poses])
                    tuck = shoe[:, 2] - air - anim.b.ankle_h
                    self.assertGreater(tuck[apex], 0.12)
                    self.assertLess(abs(tuck[touchdown - 2]), 0.05)
                    self.assertLess(np.linalg.norm(np.diff(shoe, axis=0), axis=1).max(), 0.15)
                if name == "dunk":
                    self.assertGreater(j[J["r_knee"], 0] - j[J["l_knee"], 0], 0.20)
                    self.assertLess(j[J["l_ankle"], 0] - j[J["l_hip"], 0], -0.18)
                    self.assertGreater(leans[round(A[name].duration * A[name].release * 60)], 0.13)
                self.assertLess(poses[touchdown + 5][J["pelvis"], 2], poses[touchdown][J["pelvis"], 2] - 0.04)

    def test_floor_pickup_reaches_ball_without_sitting(self):
        for height, left in ((1.80, False), (1.96, True), (2.15, False)):
            with self.subTest(height=height):
                anim = Animator(Body(height), np.random.default_rng(12), left_handed=left)
                target = np.array([0.40, 0., 0.1194])
                act = ActionState("pickup", aim=target)
                gaps, hips = [], []
                for i in range(44):
                    j, _, _ = anim.update(i / 60, 1 / 60, np.zeros(2), np.zeros(2), 0., act)
                    hips.append(j[J["pelvis"], 2])
                    if abs(i / 60 - A["pickup"].duration * A["pickup"].catch) < 0.05:
                        palms = j[[J["l_hand"], J["r_hand"]]]
                        gaps.append(np.linalg.norm(palms - target, axis=1).min())
                    for side in "lr":
                        self.assertAlmostEqual(np.linalg.norm(j[J[f"{side}_elbow"]] - j[J[f"{side}_wrist"]]),
                                               anim.b.forearm, places=5)
                self.assertGreaterEqual(min(hips), 0.62)
                self.assertLessEqual(min(gaps), target[2] + 0.018)

    def test_deny_gives_way_on_drive_and_shot(self):
        game = Game(get_court("nba"), np.random.default_rng(6))
        game.place_halfcourt(0)
        assign_marks(game)
        handler = game.team(0)[0]
        defender = game.team(1)[3]
        rim = game.basket_xy(0)
        handler.pos = rim + [3., 0.]
        game.give_ball(handler, "dribble")
        for driving in (True, False):
            defender.set_action("deny", game.t, lock=False)
            if driving:
                handler.vel = np.array([-2., 0.])
            else:
                game.ball.state = Ball.FLIGHT
                game.ball.holder = None
                game.ball.flight_kind = "shot"
            game.tactics_update()
            self.assertIn(defender.act.name, ("ready", "defense"))

    def test_ready_shifts_weight_and_varies_between_teammates(self):
        hand_heights = []
        for seed in range(1, 5):
            anim = Animator(Body(1.96), np.random.default_rng(seed))
            poses = [anim.update(i / 60, 1 / 60, np.zeros(2), np.zeros(2), 0., ActionState("ready"))[0]
                     for i in range(140)]
            poses = np.array(poses)[30:]
            self.assertGreater(np.ptp(poses[:, J["pelvis"], 1]), 0.015)
            self.assertLess(np.ptp(poses[:, J["l_ankle"], 1]), 0.005)
            hand_heights.append(np.mean(poses[:, J["r_wrist"], 2] - poses[:, J["l_wrist"], 2]))
        self.assertGreater(np.ptp(hand_heights), 0.12)

    def test_rim_helper_jumps_on_dunk_and_alley_oop_release(self):
        for kind in ("dunk", "alley_oop"):
            with self.subTest(kind=kind):
                result = simulate(seed=1, duration=5, court="fiba", outcomes=[kind], pace=1.5)
                shot = next(e for e in result["events"] if e["type"] == "shot")
                self.assertIn(shot["attrs"]["kind"], ("dunk", "alley_oop_dunk"))
                frame = result["frames"][shot["frame"]]
                defenders = result["game"].team(1 - shot["team"])
                helpers = [d.pid for d in defenders if frame["action"][d.pid] == "contest" and frame["airborne"][d.pid]]
                self.assertEqual(len(helpers), 1)
                rim = result["game"].basket_xy(shot["team"])
                self.assertLess(np.linalg.norm(frame["pos"][helpers[0]] - rim), 2.8)
                self.assertTrue(any(f["action"][helpers[0]] == "closeout" for f in result["frames"][:shot["frame"]]))
                self.assertTrue(any(e["type"] == "made" and e["player"] == shot["player"] for e in result["events"]))
                court = result["game"].c
                for f in result["frames"][shot["frame"]-1:]:
                    if f["ball_pos"][2] < court.rim_height - 0.42:
                        break
                    joints = f["joints"][shot["player"]]
                    self.assertGreaterEqual(np.linalg.norm(joints[J["pelvis"], :2] - rim), 0.45)
                    for side in ("l", "r"):
                        arm = np.linspace(joints[J[side+"_elbow"]], joints[J[side+"_wrist"]], 41)
                        row = (court.rim_height - arm[:, 2]) / 0.42
                        inside = (row >= 0) & (row <= 1)
                        net = 0.102 + (court.rim_radius + court.rim_tube - 0.102) * (1-row[inside])**1.25
                        self.assertTrue(np.all(np.linalg.norm(arm[inside, :2] - rim, axis=1) > net + 0.04))

    def test_pass_arrival_after_drag_and_floor_impulse(self):
        game = Game(get_court("nba"), np.random.default_rng(5))
        for kind in ("bounce", "chest", "overhead", "onehand", "inbound", "lob"):
            with self.subTest(kind=kind):
                src = np.array([-3., -1., 1.05 if kind == "bounce" else 1.65])
                dst = (game.c.rim_center(1) - [0.55, 0, -0.16] if kind == "lob"
                       else src + [7.5, 1.8, 1.35 - src[2]])
                vel, duration = game.plan_pass_velocity(src, dst, kind)
                path, _, contacts, _ = game.phys.simulate(game.pass_state(src, vel), duration, game.dt)
                self.assertLess(np.linalg.norm(path[round(duration / game.dt)] - dst), 0.025)
                self.assertEqual([c.kind for c in contacts], ["floor"] if kind == "bounce" else [])
                if kind == "bounce":
                    self.assertLess(vel[2], 0)

    def test_alley_oop_lob_connects_above_rim(self):
        result = simulate(seed=1, duration=5, pace=1.5, outcomes=["alley_oop"])
        catch = next(e for e in result["events"] if e["attrs"].get("kind") == "alley_oop" and e["type"] == "catch")
        frame = result["frames"][catch["frame"]]
        self.assertTrue(frame["airborne"][catch["player"]])
        self.assertGreater(frame["ball_pos"][2], result["court"].rim_height)
        self.assertTrue(any(e["type"] == "made" and e["attrs"]["kind"] == "alley_oop_dunk"
                            for e in result["events"]))

    def test_timeout_whistle_completes_current_bounce(self):
        # Stage the whistle at a floor contact regardless of the sampled
        # possession or the cadence of this particular player.
        def live_until_bounce(game, _):
            game.place_halfcourt(0)
            handler = game.team(0)[0]
            game.give_ball(handler, "dribble")
            game.start_dribble(handler)
            yield from game.wait(1.5)
            yield from game.wait_until(lambda: abs(game.ball.dribble_phase - DRIBBLE_IMPACT) < 0.012)

        with patch("sim2rim.sim.scenarios._live_then", live_until_bounce):
            result = simulate(seed=3, start="timeout", duration=2.6, pace=1.5)
        timeout = next(e for e in result["events"] if e["type"] == "timeout")
        gather = next(e for e in result["events"] if e["type"] == "dribble_end" and e["t"] > timeout["t"])
        frames = result["frames"][timeout["frame"] - 1:gather["frame"] + 2]
        self.assertLess(frames[0]["ball_pos"][2], 0.25)
        self.assertLess(np.linalg.norm(np.diff([f["ball_pos"] for f in frames], axis=0), axis=1).max(), 0.5)

    def test_whistle_relaxes_grounded_offball_players_immediately(self):
        game = Game(get_court("nba"), np.random.default_rng(2))
        holder, jumper, *others = game.players
        game.give_ball(holder)
        holder.set_action("hold", game.t)
        jumper.set_action("ready", game.t)
        jumper.info["airborne"] = True
        for p, action in zip(others, ("defense", "deny", "box_out", "ready", "screen", "post_up", "call_for_ball")):
            p.set_action(action, game.t)
        game.whistle("timeout")
        self.assertTrue(all(p.act.name == "idle" for p in others))
        self.assertEqual((holder.act.name, jumper.act.name), ("hold", "ready"))

    def test_whistled_defenders_relax_through_signal(self):
        for name, reason in (("timeout", "timeout"), ("tov_travel", "travel"), ("foul_reach", "personal_foul")):
            with self.subTest(scenario=name):
                game = Game(get_court("nba"), np.random.default_rng(3), start=name)
                game.place_halfcourt(0)
                assign_marks(game)
                h = game.team(0)[0]
                game.give_ball(h, "dribble")
                game.start_dribble(h)

                def violation():
                    res = yield from finish(game, h, PossessionPlan(name), "", False)
                    yield from dead_ball(game, res)

                game.script = timeout(game) if name == "timeout" else violation()
                while game.whistle_t is None and game.t < 6:
                    game.step()
                self.assertIn(reason, [e.attrs["kind"] for e in game.events if e.type == "whistle"])
                defenders = game.team(1 - game.possession)
                for _ in range(40):
                    for d in defenders:
                        if not d.airborne and not d.act_locked:
                            self.assertEqual(d.act.name, "idle")
                    game.step()
                self.assertTrue(any(e.type == "referee_signal" for e in game.events))

    def test_rest_poses_during_huddle_and_handshake_walks(self):
        self.assertNotIn("call_for_ball", REST)
        for mode, duration in (("break", 6), ("game_end", 18)):
            result = simulate(seed=1, start=mode, duration=duration, pace=1.5)
            start = next(e["frame"] for e in result["events"] if e["type"] == mode)
            if mode == "game_end":
                self.assertTrue(any(e["type"] == "handshake" for e in result["events"]))
            moving = 0
            for f in result["frames"][start:]:
                for i in np.flatnonzero(np.linalg.norm(f["vel"][:10], axis=1) > 0.5):
                    moving += 1
                    self.assertNotIn(f["action"][i], ("hands_on_knees", "clap", "call_for_ball"))
            self.assertGreater(moving, 0)

    def test_starting_to_walk_releases_knee_rest(self):
        game = Game(get_court("nba"), np.random.default_rng(3))
        game.place_halfcourt(0)
        game.dead_ball = True
        p = game.players[0]
        game.give_ball(game.refs[0])
        p.set_action("hands_on_knees", game.t)
        game.move(p, p.pos.copy(), 0.)
        for _ in range(25):
            game.step()
        self.assertEqual(p.act.name, "hands_on_knees")
        game.move(p, p.pos + [2., 0.], 1.8)
        while game.t < 1.5 and np.linalg.norm(p.vel) <= 0.45:
            game.step()
        self.assertGreater(np.linalg.norm(p.vel), 0.45)
        self.assertEqual(p.act.name, "idle")

    def test_overhead_ball_limits_upward_gaze(self):
        anim = Animator(Body(1.95), np.random.default_rng(3))
        act = ActionState("idle", look_at=np.array([0., 0., 8.]))
        for tick in range(60):
            j, _, _ = anim.update(tick / 60, 1 / 60, np.zeros(2), np.zeros(2), 0., act)
        forward = np.cross(j[J["l_ear"]] - j[J["r_ear"]], j[J["head_top"]] - j[J["head"]])
        pitch = np.arctan2(forward[2], np.linalg.norm(forward[:2]))
        self.assertTrue(0.20 < pitch < 0.45, pitch)

    def test_catch_window_uses_swept_contact_early_on_time_and_late(self):
        game = Game(get_court("nba"), np.random.default_rng(7))
        game.place_halfcourt(0)
        game.step()
        receiver = game.players[0]
        joints = receiver.joints.copy()
        touch = joints[J["r_hand"]]
        for offset, miss in ((-0.05, 0), (0, 0), (0.075, 0), (-0.05, 0.65)):
            with self.subTest(offset=offset, miss=miss):
                arrival = game.t + 0.30
                game.schedule_catch(receiver, arrival)
                game.t = arrival + offset
                game.ball.state = Ball.FLIGHT
                game.ball.holder = None
                game.ball.st = BallState(touch + [-0.28, 0, miss], np.array([32., 0, 0]))
                with patch.object(receiver.anim, "update", return_value=(joints, None, receiver.info)):
                    game.step()
                self.assertEqual(game.holder() is receiver, miss == 0)

    def test_jump_ball_toss_tip_and_recovery_contact(self):
        game = Game(get_court("nba"), np.random.default_rng(1))
        game.script = jump_ball(game)
        previous = None
        recorded = []
        toss_y = None
        circle_players = game.team(0)[:4] + game.team(1)[:4]
        ref = game.refs[0]
        for i in range(240):
            game.step()
            if not any(e.type == "jump_ball" for e in game.events):
                self.assertTrue(all(p.act.name == "ready" and np.dot(p.face - p.pos, -p.pos) > 0
                                    for p in circle_players))
            elif toss_y is None:
                toss_y = ref.pos[1]
            elif game.ball.flight_kind == "toss":
                self.assertLess(ref.vel[1], 0.)
                self.assertGreater(np.sin(ref.yaw), 0.9)
            elif any(e.type == "tip" for e in game.events):
                self.assertLess(ref.pos[1], -game.c.center_circle_radius)
            if i % game.k == game.k - 1:
                recorded.append(game.ball.st.pos.copy())
            for p in game.people:
                if p.act.name in ("catch", "pass_overhead"):
                    self.assertGreaterEqual(p.info["tn"], 0)
                    if previous is not None and previous[p.pid] != p.act.name:
                        self.assertLess(p.info["tn"], game.dt)
            previous = [p.act.name for p in game.people]
            if game.script is None:
                break
        self.assertLess(np.linalg.norm(np.diff(recorded, axis=0), axis=1).max(), 0.35)
        tip = next(e for e in game.events if e.type == "tip")
        self.assertLessEqual(tip.attrs["hand_ball_distance"], game.c.ball_radius + 0.018)
        self.assertTrue(any(e.type == "recovery" and e.player == tip.other and e.attrs.get("kind") == "tip"
                            for e in game.events))
        self.assertEqual(game.holder().pid, tip.other)
        self.assertGreater(toss_y - ref.pos[1], 1.5)

    def test_broadcast_resets_pan_zoom_and_pass_interest_on_frame_cut(self):
        xy = np.tile([10., 1.], (10, 1))
        old = dict(pos=-xy, vel=xy * 0, ball_pos=np.array([-10., -1., 1.4]), ball_state="flight")
        new = dict(old, pos=xy, ball_pos=np.array([10., 1., 1.4]), cut=True)
        frames = [old] * 12 + [new, dict(new, cut=False)]
        camera = CameraOperator(get_court("nba"), np.random.default_rng(4))
        track = camera.track(frames, events=[dict(type="pass", frame=11, other=1)])
        self.assertEqual([f.shot_id for f in track[-3:]], [0, 1, 1])
        arrays = camera_arrays(track, 1280, 720)
        for i in (12, 13):
            uv, z = project(arrays["K"][i], arrays["R"][i], arrays["t"][i], new["ball_pos"])
            self.assertGreater(z[0], 0)
            np.testing.assert_allclose(uv[0], [640, 360], atol=10)

    def test_capture_phase_advances_and_authored_twist_keeps_priority(self):
        animator = Animator(Body(1.96), np.random.default_rng(14))
        p = np.zeros(2)
        phases = []
        for i, speed in enumerate([0.5, 1., 2., 4., 6., 7.] * 5):
            vel = np.array([speed, 0.])
            p += vel / 60
            animator.update(i / 60, 1 / 60, p, vel, 0., ActionState("ready"))
            phases.append(animator.mocap_phase)
        self.assertTrue(np.all(np.diff(phases) > 0))
        self.assertLess(max(np.diff(phases)), 0.06)
        for name in ("dribble_protect", "hook_shot", "pass_onehand"):
            with self.subTest(action=name):
                anims = [Animator(Body(1.96), np.random.default_rng(8)) for _ in range(2)]
                for i in range(32):
                    for anim, target in zip(anims, (None, np.array([0., 5., 2.]))):
                        anim.update(i / 60, 1 / 60, np.zeros(2), np.zeros(2), 0., ActionState(name, look_at=target))
                    self.assertAlmostEqual(anims[0].twist, anims[1].twist)

    def test_yaw_accelerates_for_handler_and_locked_actions(self):
        game = Game(get_court("nba"), np.random.default_rng(4))
        game.place_halfcourt(0)
        handler, passer = game.players[:2]
        game.give_ball(handler)
        passer.set_action("pass_chest", game.t)
        for p in (handler, passer):
            p.yaw = 0
            game.move(p, p.pos.copy(), 0, face=p.pos + [0, 3])
        rates = []
        for _ in range(60):
            game.move_people()
            rates.append([p.turn_rate for p in (handler, passer)])
        self.assertGreater(np.max(rates), 2)
        self.assertLessEqual(np.abs(np.diff(rates, axis=0, prepend=[[0, 0]])).max(), 24 * game.dt + 1e-8)
        self.assertLess(np.abs(rates[-1]).max(), 0.1)

    def test_screen_tracks_defender_and_abandons_unreachable_spot(self):
        game = Game(get_court("nba"), np.random.default_rng(7))
        game.place_halfcourt(0)
        assign_marks(game)
        h = game.team(0)[0]
        screener = game.team(0)[3]
        defender = game.people[h.mark]
        screener.pos = np.array([0., 0.])
        defender.pos = np.array([5., 0.])
        game.give_ball(h)
        screen = pick_and_roll(game, h)
        next(screen)
        initial = screener.target.copy()
        defender.pos += [0, 2.]
        next(screen)
        np.testing.assert_allclose(screener.target - initial, [0, 2.])
        game.t += 4.
        with self.assertRaises(StopIteration):
            next(screen)
        self.assertFalse(any(e.type == "screen" for e in game.events))
        self.assertFalse(h.move_locked or screener.move_locked)

    def test_failed_inbound_retrieval_marks_cut_on_handoff(self):
        game = Game(get_court("nba"), np.random.default_rng(5))
        game.place_halfcourt(0)
        game.ball.state = Ball.DEAD
        game.script = inbound_after_make(game, 0)
        for _ in range(60):
            game.step()
            if game.holder() is not None:
                break
        self.assertIsNotNone(game.holder())
        self.assertTrue(game.snapshot()["cut"])
        self.assertEqual(game.events[-1].attrs["kind"], "inbound_retrieval")

    def test_free_throw_return_without_retrieval_is_a_cut(self):
        game = Game(get_court("nba"), np.random.default_rng(5), n_refs=0)
        shooter = game.team(0)[0]
        game.script = free_throws(game, shooter, 2, [True, True], cut=False)
        for _ in range(600):
            game.step()
            if game.cut_flag:
                break
        self.assertIs(game.holder(), shooter)
        self.assertTrue(game.cut_flag)
        self.assertEqual(game.events[-1].attrs.get("kind"), "free_throw_reset")

    def test_layup_block_closes_during_drive(self):
        game = Game(get_court("nba"), np.random.default_rng(0), attack_side0=1)
        game.place_halfcourt(0)
        assign_marks(game)
        handler = game.team(0)[0]
        handler.pos = game.basket_xy(0) + [-4., -0.25]
        handler.yaw = 0.
        defender = game.people[handler.mark]
        defender.pos = handler.pos + [1.8, 0.65]
        game.give_ball(handler, "dribble")
        game.start_dribble(handler)
        game.script = finish(game, handler, PossessionPlan("block"), "layup", False)
        for _ in range(240):
            game.step()
            if game.ball.flight_kind == "deflect":
                break
        block = next(e for e in game.events if e.type == "block")
        self.assertEqual(block.player, defender.pid)
        self.assertTrue(defender.airborne)
        self.assertLess(game.dist(handler.pos, defender.pos), 1.2)
        self.assertLessEqual(block.attrs["hand_ball_distance"], game.c.ball_radius + 0.018001)

    def test_strip_direction_keeps_a_chase_lane_inside_the_lines(self):
        game = Game(get_court("nba"), np.random.default_rng(36))
        handler, defender = game.team(0)[0], game.team(1)[0]
        for sx, sy in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            corner = np.array([sx * game.c.half_length, sy * game.c.half_width])
            inward = -np.array([sx, sy]) / np.sqrt(2)
            game.ball.st.pos[:2] = corner + 0.45 * inward
            handler.pos = corner + 0.9 * inward
            defender.pos = corner + 0.15 * inward
            direction = _strip_direction(game, handler, defender)
            self.assertAlmostEqual(np.linalg.norm(direction), 1.)
            self.assertLess(direction @ inward, 0.9)
            self.assertTrue(game.c.in_bounds(game.ball.st.pos[:2] + 3.6 * direction, margin=0.6))

    def test_strip_sends_defender_into_open_floor(self):
        # The gallery selector for seed 36 records this possession on its second attempt.
        result = simulate(seed=3078146444, court="nba", environment="arena", fps=24, duration=2.5,
                          outcomes=["steal_dribble"], pace=1.8)
        strip = next(e for e in result["events"] if e["type"] == "deflection" and e["attrs"]["kind"] == "strip")
        recovery = next(e for e in result["events"] if e["type"] == "recovery" and e["t"] >= strip["t"])
        defender, handler = strip["player"], strip["other"]
        self.assertEqual((recovery["team"], recovery["player"]), (strip["team"], defender))
        self.assertLessEqual(recovery["t"] - strip["t"], 1.25)
        frames = result["frames"][strip["frame"]:recovery["frame"] + 1]
        release_speed = np.linalg.norm(frames[0]["ball_vel"][:2])
        self.assertTrue(2.4 <= release_speed <= 3.8)
        for f in frames:
            self.assertTrue(result["court"].in_bounds(f["ball_pos"][:2]))
            self.assertNotEqual(f["action"][handler], "pickup")
            self.assertGreaterEqual(np.linalg.norm(f["pos"][defender] - f["pos"][handler]), Game.MIN_SEP - 0.001)
        catch = np.array(recovery["xy"])
        approach = [np.linalg.norm(f["pos"][defender] - catch) for f in frames if f["t"] <= recovery["t"]]
        self.assertGreater(approach[0], 0.25)
        self.assertTrue(np.all(np.diff(approach) <= 0.02))
        loose = [f for f in frames if f["ball_holder"] == -1]
        self.assertGreater(np.linalg.norm(loose[-1]["ball_pos"][:2] - loose[-1]["pos"][handler]), 1.0)
        self.assertGreater(np.linalg.norm(frames[-1]["pos"][handler] - catch), 1.0)

    def test_block_immediately_starts_a_live_ball_chase(self):
        starts = []
        chase = Game.chase_loose_ball

        def track_chase(game, *args, **kwargs):
            if kwargs.get("kind") == "recovery":
                starts.append(game.t)
            return (yield from chase(game, *args, **kwargs))

        # Actual selected possession for the FIBA block gallery (initial seed 1).
        with patch.object(Game, "chase_loose_ball", track_chase):
            result = simulate(seed=15081070, court="fiba", environment="gym", fps=24, duration=5.,
                              outcomes=["block"], pace=1.8)
        block = next(e for e in result["events"] if e["type"] == "block")
        recovery = next(e for e in result["events"] if e["type"] == "recovery" and e["t"] > block["t"])
        delay = min(t - result["t0"] - block["t"] for t in starts if t >= block["t"] + result["t0"] - 1e-9)
        self.assertLessEqual(delay, result["game"].dt + 1e-9)
        self.assertLessEqual(recovery["t"] - block["t"], 1.5)
        # Shooter and blocker are still airborne. A nearby grounded teammate
        # accelerates toward the loose ball before either jumper can land.
        def closing_speed(frame, pid):
            to_ball = frame["ball_pos"][:2] - frame["pos"][pid]
            return frame["vel"][pid] @ to_ball / np.linalg.norm(to_ball)

        before = result["frames"][block["frame"] - 1]
        early = [f for f in result["frames"] if block["t"] < f["t"] <= block["t"] + 0.15]
        self.assertTrue(any(not f["airborne"][p.pid] and
                            np.linalg.norm(f["pos"][p.pid] - f["ball_pos"][:2]) < 4.5 and
                            closing_speed(f, p.pid) > max(0.45, closing_speed(before, p.pid) + 0.4)
                            for f in early for p in result["game"].players))

    def test_gallery_putback_scores_on_a_short_arc(self):
        # seed 13: the first shot misses and the putback comes at ~3.7 s (re-picked when per-step chances became
        # step-rate independent; 24 fps steps at 72 Hz)
        result = simulate(seed=13, court="fiba", environment="gym", duration=12., fps=24,
                          outcomes=["putback"], pace=1.8)
        events = result["events"]
        attempt = next(e for e in events if e["type"] == "putback_attempt")
        shot = next(e for e in events if e["type"] == "shot" and e["t"] > attempt["t"])
        made = next(e for e in events if e["type"] == "made" and e["t"] >= shot["t"])
        self.assertEqual((shot["player"], made["player"], made["attrs"]["points"]),
                         (attempt["player"], attempt["player"], 2))
        glass = next(e for e in events if e["type"] == "backboard_hit" and shot["t"] < e["t"] < made["t"])
        self.assertLessEqual(abs(glass["xy"][1]), 0.295)
        arc = result["frames"][shot["frame"]:made["frame"] + 1]
        rim = result["game"].basket_xy(attempt["team"])
        self.assertLess(np.linalg.norm(arc[0]["ball_pos"][:2] - rim), 1.2)
        self.assertLessEqual(max(f["ball_pos"][2] for f in arc), result["court"].rim_height + 0.90)
        self.assertLessEqual(made["t"] - shot["t"], 0.95)
        self.assertLessEqual(made["t"] - attempt["t"], 1.8)

    def test_rebound_spacing_and_movement_ownership(self):
        game = Game(get_court("nba"), np.random.default_rng(11))
        game.place_halfcourt(0)
        assign_marks(game)
        rim = game.basket_xy(0)
        for i, (attacker, defender) in enumerate(zip(game.team(0), game.team(1))):
            attacker.pos = rim + [2.5, (i - 2) * 1.3]
            defender.pos = attacker.pos - [0.9, 0.]
        prior = game.players[0]
        game.move(prior, prior.pos + [0, 2], 2.0)
        target = prior.target.copy()
        for end in ("close", "whistle", "timeout", "caught"):
            with self.subTest(end=end):
                game.ball.state = Ball.FLIGHT
                game.ball.st = BallState(np.r_[rim, 5.0], np.array([0., 0., -0.5]))
                chase = game.chase_loose_ball(timeout=0.5)
                next(chase)
                stable = {p: p.target.copy() for p in game.players if p.target is not None}
                boxing = [p for p in game.players if p.act.name == "box_out"]
                self.assertTrue(0 < len(boxing) <= 2)
                for p in boxing:
                    man = game.people[p.mark]
                    self.assertLess(game.dist(p.target, rim), game.dist(man.pos, rim))
                    np.testing.assert_allclose(p.face, rim)
                self.assertGreaterEqual(len(stable), 9)
                self.assertGreaterEqual(len({tuple(t.round(2)) for t in stable.values()}), 8)
                game.step()
                next(chase)
                self.assertGreaterEqual(sum(np.array_equal(p.target, t) for p, t in stable.items()), 8)
                if end == "close":
                    chase.close()
                else:
                    if end == "whistle":
                        game.ball.state = Ball.DEAD
                    elif end == "caught":
                        game.give_ball(game.players[1])
                    else:
                        game.t += 0.6
                    with self.assertRaises(StopIteration):
                        next(chase)
                self.assertEqual([p for p in game.players if p.move_locked], [prior])
                np.testing.assert_array_equal(prior.target, target)
                self.assertFalse(any(p.act.name == "box_out" for p in game.players))

    def test_putback_draws_an_airborne_defender(self):
        result = simulate(seed=1, duration=7, pace=1.5, outcomes=["putback"])
        attempt = next(e for e in result["events"] if e["type"] == "putback_attempt")
        release = next(e for e in result["events"] if e["type"] == "shot" and e["t"] > attempt["t"])
        defenders = result["game"].team(1 - attempt["team"])
        frames = result["frames"][attempt["frame"]:release["frame"] + 2]
        self.assertTrue(any(f["action"][d.pid] == "contest" and f["airborne"][d.pid]
                            for f in frames for d in defenders))

    def test_live_ready_and_compact_box_out(self):
        game = Game(get_court("nba"), np.random.default_rng(7))
        game.place_halfcourt(0)
        game.give_ball(game.players[0])
        for p in game.people:
            game.move(p, p.pos.copy(), 0)
        player = game.players[3]
        for _ in range(30):
            game.step()
        self.assertEqual(player.act.name, "ready")
        self.assertIsNone(ACTION_MAP[player.act.name])
        self.assertTrue(all(r.act.name == "idle" for r in game.refs))
        forward = np.array([np.cos(player.yaw), np.sin(player.yaw)])
        root = player.joints[J["pelvis"]]
        ready_height = root[2]
        self.assertTrue(0.04 < player.anim.lean < 0.10)
        wrists = player.joints[[J["l_wrist"], J["r_wrist"]]] - root
        reach = wrists[:, :2] @ forward
        self.assertGreater(reach.min(), 0.08)
        self.assertGreater(reach.max(), 0.18)
        self.assertGreater(np.ptp(wrists[:, 2]), 0.09)
        for act in ("box_out", "defense", "deny"):
            player.set_action(act, game.t)
            for _ in range(24):
                game.step()
            j = player.joints
            self.assertLess(np.linalg.norm(j[J["r_wrist"]] - j[J["l_wrist"]]), 0.48 * player.body.height)
            for side in "lr":
                sh, el, wr = [j[J[f"{side}_{k}"]] for k in ("shoulder", "elbow", "wrist")]
                self.assertLess((el - sh) @ (wr - el), 0.8 * player.body.upper_arm * player.body.forearm)
        game.dead_ball = True
        for _ in range(40):
            game.step()
        self.assertEqual(player.act.name, "idle")
        self.assertGreater(player.joints[J["pelvis"], 2], ready_height + 0.025)
        self.assertLess(player.anim.lean, 0.05)

    def test_ready_hands_and_standing_foot_stagger_vary_by_player(self):
        zero, yaw = np.zeros(2), 0.83
        forward = np.array([np.cos(yaw), np.sin(yaw)])
        high_hands, leading_feet = set(), set()
        for seed in range(5):
            for name in ("idle", "ready"):
                anim = Animator(Body(1.96), np.random.default_rng(seed))
                # Start from a parallel-foot hold so the stagger needs a settle step.
                anim.update(0, 1/60, zero, zero, yaw, ActionState("hold"))
                for i in range(1, 121):
                    joints, _, _ = anim.update(i/60, 1/60, zero, zero, yaw, ActionState(name))
                    self.assertLessEqual(sum(f["swing"] for f in anim.feet), 1)
                feet = joints[[J["l_ankle"], J["r_ankle"]], :2]
                stagger = (feet[0] - feet[1]) @ forward
                self.assertTrue(0.079 < abs(stagger) < 0.141, (name, seed, stagger))
                leading_feet.add(np.sign(stagger))
                if name == "ready":
                    hands = joints[[J["l_wrist"], J["r_wrist"]]] - joints[J["pelvis"]]
                    self.assertTrue(0.018 <= anim.crouch <= 0.028)
                    self.assertTrue(0.04 < anim.lean < 0.10)
                    self.assertLess(hands[:, 2].min(), 0.02)
                    self.assertGreater(np.ptp(hands[:, 2]), 0.09)
                    high_hands.add(hands[:, 2].argmax())
        self.assertEqual(high_hands, {0, 1})
        self.assertEqual(leading_feet, {-1, 1})

    def test_overhead_ball_clears_head_through_raise_and_release(self):
        radius = get_court("nba").ball_radius
        for name in ("pass_overhead", "inbound_pass"):
            for height in (1.72, 1.96, 2.20):
                anim = Animator(Body(height), np.random.default_rng(3))
                action = ActionState(name)
                for frame in range(35):
                    joints, ball, _ = anim.update(frame/100, 0.01, np.zeros(2), np.zeros(2), 0., action)
                    if ball is None:
                        continue
                    head, scalp = joints[[J["head"], J["head_top"]]]
                    self.assertGreater(np.linalg.norm(ball-head), radius + 0.07*height + 0.02)
                    self.assertGreater(np.linalg.norm(ball-scalp), radius + 0.02)
                    if frame == 19:  # overhead set point on the way to release
                        self.assertGreater(ball[2] - scalp[2] - radius, 0.06)

    def test_dunk_gather_carries_ball_past_face_with_hand_contact(self):
        result = simulate(seed=1, court="fiba", duration=4., pace=1.5, outcomes=["dunk"])
        shot = next(e for e in result["events"] if e["type"] == "shot")
        scorer = shot["player"]
        height = result["game"].players[scorer].body.height
        radius = result["court"].ball_radius
        gather = [f for f in result["frames"][:shot["frame"]] if f["action"][scorer] == "dunk"]
        self.assertGreater(len(gather), 10)
        for frame in gather:
            ball, joints = frame["ball_pos"], frame["joints"][scorer]
            self.assertGreater(np.linalg.norm(ball - joints[J["head"]]), radius + 0.07*height + 0.025)
            self.assertGreater(np.linalg.norm(ball - joints[J["head_top"]]), radius + 0.025)
            hands = joints[[J["l_hand"], J["r_hand"]]]
            self.assertLess(np.linalg.norm(hands - ball, axis=1).min(), radius + 0.045)

    def test_made_alley_oop_scorer_clears_baseline_inbounder(self):
        result = simulate(seed=1, duration=5.8, pace=1.5, outcomes=["alley_oop"])
        events = result["events"]
        made = next(e for e in events if e["type"] == "made")
        recovery = next(e for e in events if e["type"] == "recovery" and e["frame"] > made["frame"])
        inbound = next(e for e in events if e["type"] == "inbound")
        self.assertEqual(recovery["player"], inbound["player"])
        scorer, receiver = made["player"], inbound["player"]
        frames = result["frames"][made["frame"]:inbound["frame"] + 1]
        gap = np.array([np.linalg.norm(f["pos"][scorer] - f["pos"][receiver]) for f in frames])
        self.assertGreater(gap.min(), 0.8)
        self.assertGreater(gap[recovery["frame"] - made["frame"]], 1.3)
        self.assertGreater(gap[-1], 5.0)
        team = [p.pid for p in result["game"].team(made["team"])]
        start, end = (f["pos"][team, 0] for f in (frames[0], frames[-1]))
        direction = -np.sign(start[team.index(scorer)])
        self.assertTrue(np.all((end - start) * direction > 2.0))

    def test_free_throw_lane_holds_until_release_then_boxes_out(self):
        for makes in ([True], [True, False]):
            with self.subTest(makes=makes):
                game = Game(get_court("nba"), np.random.default_rng(6), n_refs=0)
                game.place_halfcourt(0)
                shooter = game.team(0)[0]
                rim = game.c.rim_center(game.side(0))
                game.script = free_throws(game, shooter, len(makes), makes)
                game.step()
                lane = [p for p in game.players if abs(abs(p.pos[1]) - game.c.lane_width / 2 - 0.45) < 0.01]
                self.assertEqual(len(lane), 6)
                positions = np.stack([p.pos for p in lane])
                while game.t < 18:
                    released = sum(e.type == "shot" for e in game.events)
                    if released == len(makes):
                        if any(e.type in ("made", "missed") and e.t >= game.ball.shot_info["t"] for e in game.events):
                            break
                        self.assertTrue(all(p.move_locked and p.act.name in ("ready", "box_out") for p in lane))
                        for p, slot in zip(lane, positions):
                            self.assertLess(game.dist(p.target, rim[:2]), game.dist(slot, rim[:2]))
                            self.assertLess(game.dist(p.target, slot), 1.5)
                            self.assertLess(game.dist(p.pos, slot), 1.5)
                    else:
                        np.testing.assert_allclose([p.pos for p in lane], positions, atol=0.002)
                        self.assertTrue(all(p.act.name == "ready" for p in lane))
                    if shooter.act.name == "free_throw" or (game.ball.flight_kind == "shot" and game.ball.state == Ball.FLIGHT):
                        np.testing.assert_allclose(shooter.act.look_at, rim)
                        j = shooter.joints
                        forward = np.cross(j[J["l_ear"]] - j[J["r_ear"]], j[J["head_top"]] - j[J["head"]])
                        self.assertLess(np.arctan2(forward[2], np.linalg.norm(forward[:2])), 0.45)
                    game.step()
                self.assertLess(game.t, 18)
                gained = np.linalg.norm(positions - rim[:2], axis=1) - np.linalg.norm([p.pos - rim[:2] for p in lane], axis=1)
                self.assertTrue(np.all(gained > 0.20), gained)

    def test_stopped_referee_and_player_settle_one_shoe_at_a_time(self):
        game = Game(get_court("nba"), np.random.default_rng(1))
        for p, action in ((game.refs[0], "ref_point"), (game.players[0], "ready"), (game.players[1], "hold")):
            with self.subTest(action=action):
                anim = p.anim
                act = ActionState(action)
                zero = np.zeros(2)
                anim.update(0, 1 / 60, zero, zero, 0, act)
                anim.phase = 0.44
                anim.feet[0]["pos"][:2] = [-0.32, 0.56]
                anim.feet[1]["pos"][:2] = [0.18, -0.49]
                prev = None
                for tick in range(1, 91):
                    j, _, _ = anim.update(tick / 60, 1 / 60, zero, zero, 0, act)
                    swinging = [f["swing"] for f in anim.feet]
                    self.assertLessEqual(sum(swinging), 1)
                    if tick == 1:
                        self.assertEqual(swinging, [True, False])
                    contacts = j[[J["l_toe"], J["r_toe"]], :2]
                    if prev is not None:
                        self.assertLess(np.linalg.norm(contacts - prev, axis=1).min(), 0.001)
                    prev = contacts
                width = np.linalg.norm(j[J["l_ankle"], :2] - j[J["r_ankle"], :2])
                self.assertLess(width, 0.65)
                self.assertTrue(0.15 * p.body.height < width < 0.23 * p.body.height)
                self.assertFalse(any(swinging))

    def test_hook_releases_from_low_block_on_either_end(self):
        for side in (1, -1):
            game = Game(get_court("nba"), np.random.default_rng(4), attack_side0=side)
            game.place_halfcourt(0)
            assign_marks(game)
            h = game.team(0)[0]
            rim = game.basket_xy(0)
            h.pos = rim + [-side * 5, side * 2.5]
            game.give_ball(h, "dribble")
            game.script = finish(game, h, PossessionPlan("make_hook"), "hook_shot", True)
            while game.t < 8 and not any(e.type == "shot" for e in game.events):
                game.step()
            shot = next(e for e in game.events if e.type == "shot")
            self.assertEqual(shot.attrs["kind"], "hook_shot")
            self.assertTrue(1.5 <= shot.attrs["distance"] < 2.8, shot.attrs)
            self.assertLess(abs(shot.xy[1]), game.c.lane_width / 2)
            self.assertLess(game.dist(game.ball.st.pos[:2], rim), 2.8)

    def test_step_out_gathers_and_brakes_on_open_sideline(self):
        game = Game(get_court("nba"), np.random.default_rng(8))
        game.place_halfcourt(0)
        h = game.team(0)[0]
        h.pos = np.array([6., game.c.half_width - 1.0])  # start next to a team bench
        game.give_ball(h, "dribble")

        def play():
            res = yield from finish(game, h, PossessionPlan("tov_step_out"), "", False)
            yield from dead_ball(game, res)

        game.script = play()
        while game.t < 10 and not game.dead_ball:
            game.step()
        event = next(e for e in game.events if e.type == "turnover")
        self.assertLess(event.xy[1], -game.c.half_width - 0.05)
        for _ in range(80):
            self.assertIs(game.holder(), h)
            self.assertGreater(h.pos[1], -game.c.half_width - 0.20)
            game.step()
        self.assertEqual(game.ball.state, Ball.HELD)
        self.assertLess(np.linalg.norm(h.vel), 0.15)

    def test_errant_pass_crosses_the_open_sideline(self):
        game = Game(get_court("nba"), np.random.default_rng(4))
        game.place_halfcourt(0)
        passer, receiver = game.players[:2]
        passer.pos = np.array([5., 2.])
        receiver.pos = np.array([7., 5.])  # the original overthrow would head towards the bench
        game.give_ball(passer)
        passer.set_action("hold", game.t)
        game.script = game.do_pass(passer, receiver, "chest", outcome="oob")
        while game.t < 4 and not game.dead_ball:
            game.step()
            self.assertLess(game.ball.st.pos[1], game.c.half_width)
        oob = next(e for e in game.events if e.type == "out_of_bounds")
        self.assertLess(oob.xy[1], -game.c.half_width)

    def test_guard_settles_and_overlap_velocity_matches_travel(self):
        game = Game(get_court("nba"), np.random.default_rng(3), n_refs=0)
        game.place_halfcourt(0)
        assign_marks(game)
        h, d = game.team(0)[0], game.team(1)[0]
        rim = game.basket_xy(0)
        direction = np.array([game.side(0), 0.])
        h.pos = rim - direction * 4.5
        d.pos = h.pos + direction * 1.6
        game.give_ball(h)
        for i, p in enumerate(game.people):
            if p not in (h, d):
                p.pos = np.array([0., (i - 5) * 1.4])
            if p is not d:
                game.move(p, p.pos.copy(), 0)
        gaps = []
        for _ in range(130):
            game.tactics_update()
            game.move_people()
            gaps.append(game.dist(h.pos, d.pos))
        self.assertTrue(0.80 <= gaps[-1] <= 0.91)
        self.assertLess(np.ptp(gaps[-20:]), 0.01)
        d.pos = h.pos + direction * (game.MIN_SEP + 0.02)
        d.anim.update(game.t, game.dt, d.pos, d.vel, d.yaw, d.act)
        before = d.pos.copy()
        d.vel = -direction * 2.4
        game.move(d, h.pos.copy(), 3.0)
        game.move_people()
        self.assertAlmostEqual(game.dist(d.pos, h.pos), game.MIN_SEP, places=5)
        np.testing.assert_allclose(d.vel, (d.pos - before) / game.dt)

    def test_charge_requires_observed_contact(self):
        game = Game(get_court("nba"), np.random.default_rng(1))
        game.place_halfcourt(0)
        assign_marks(game)
        h = game.team(0)[0]
        game.give_ball(h, "dribble")
        play = finish(game, h, PossessionPlan("tov_charge"), "", False)
        # Let the deadline expire while the two players are still apart.
        for _ in play:
            game.t += game.dt
        self.assertFalse(any(e.type == "foul" for e in game.events))
        game.script = finish(game, h, PossessionPlan("tov_charge"), "", False)
        deadline = game.t + 6
        while game.script is not None and not game.dead_ball and game.t < deadline:
            game.step()
        foul = next(e for e in game.events if e.type == "foul")
        self.assertEqual(foul.attrs["kind"], "offensive_charge")
        self.assertLessEqual(foul.attrs["body_distance"], 0.75)

    def test_dribble_apex_and_fixed_floor_contact(self):
        game = Game(get_court("nba"), np.random.default_rng(2))
        p = game.players[0]
        for protect in (False, True):
            for left in (False, True):
                p.left_handed = p.anim.left_handed = left
                p.pos, p.vel = np.zeros(2), np.array([6.5, 0.])
                p.yaw = 0.0
                game.give_ball(p, "dribble")
                game.start_dribble(p, protect=protect)
                game.ball.dribble_load = float(protect)
                apex = game.dribble_ball_pos(p, 0)
                for i in range(45):
                    joints, _, _ = p.anim.update(i / 60, 1 / 60, p.pos, np.zeros(2), 0, p.act, ball_world=apex)
                hand = joints[J["l_hand" if left else "r_hand"]]
                np.testing.assert_allclose(hand, apex + [0, 0, game.c.ball_radius], atol=0.012)
                period = game.ball.dribble_period
                self.assertGreaterEqual(period, 0.50)
                self.assertAlmostEqual(2 * (apex[2] - game.c.ball_radius) /
                                       ((1 - DRIBBLE_IMPACT) * period)**2, 9.81)
                around_impact = []
                for phase in (0.41, 0.42, 0.43, 0.998):
                    p.pos = p.vel * phase * period
                    game.ball.dribble_phase = phase
                    around_impact.append(game.dribble_ball_pos(p, 0))
                before, floor, after, pickup = around_impact
                self.assertAlmostEqual(floor[2], game.c.ball_radius)
                for sample in (before, after):
                    vxy = np.linalg.norm(sample[:2] - floor[:2]) / (0.01 * period)
                    self.assertAlmostEqual(vxy / np.linalg.norm(p.vel), 1.0)
                    self.assertGreater(sample[2], floor[2])
                np.testing.assert_allclose(pickup[:2] - p.pos, apex[:2], atol=0.005)
                # A cut after push-off cannot move the impact point.
                game.ball.dribble_phase = 0.42
                p.pos += [0.05, 0.16]
                p.yaw += 0.25
                np.testing.assert_allclose(game.dribble_ball_pos(p, 0), floor)

    def test_sprint_dribble_at_video_rate(self):
        game = Game(get_court("nba"), np.random.default_rng(4))
        p = game.players[0]
        p.pos, p.vel, p.yaw = np.zeros(2), np.array([6.2, 0.0]), 0.
        game.give_ball(p, "dribble")
        game.start_dribble(p)
        phases, balls, hands = [], [], []
        for i in range(96):
            dt = 1/24
            p.pos += p.vel * dt
            ball = game.dribble_ball_pos(p, dt)
            joints, _, _ = p.anim.update(i * dt, dt, p.pos, p.vel, p.yaw, p.act, ball_world=ball)
            hands.append(joints[J[game.ball.dribble_hand + "_hand"]])
            phases.append(game.ball.dribble_phase)
            balls.append(ball)
        phases, balls = np.array(phases), np.array(balls)
        impact = (phases[:-1] < DRIBBLE_IMPACT) & (phases[1:] >= DRIBBLE_IMPACT)
        bounce_frames = np.flatnonzero(impact)
        self.assertGreater(len(bounce_frames), 4)
        self.assertGreaterEqual(np.diff(bounce_frames).min() / 24, 0.50)
        ratio = np.linalg.norm(np.diff(balls[:, :2], axis=0)[impact], axis=1) * 24 / np.linalg.norm(p.vel)
        self.assertGreaterEqual(ratio.min(), 0.65)
        rising = (phases[:-1] >= DRIBBLE_IMPACT) & (phases[1:] > phases[:-1])
        acceleration = np.diff(balls[:, 2], n=2) * 24**2
        np.testing.assert_allclose(acceleration[rising[1:] & rising[:-1]], -9.81, atol=1e-8)
        contact = (np.arange(96) > 8) & ((phases > 0.90) | (phases < 0.08))
        np.testing.assert_allclose((hands - balls)[contact], np.tile([0., 0., game.c.ball_radius],
                                   (contact.sum(), 1)), atol=0.018)

    def test_moving_dribble_gathers_at_video_rate(self):
        for start, seed, court, outcomes in (("running_bank", 22, "nba", None),
                                             ("transition", 13, "wnba", ["make_layup"])):
            with self.subTest(start=start):
                result = simulate(start=start, seed=seed, court=court, outcomes=outcomes, fps=24,
                                  duration=5.5, pace=1.5, environment="gym" if start == "transition" else "arena")
                frames = result["frames"]
                pickups = [i for i in range(1, len(frames)) if frames[i-1]["ball_state"] == Ball.DRIBBLE
                           and frames[i]["ball_state"] == Ball.HELD and not frames[i]["cut"]]
                self.assertTrue(pickups)
                for i in pickups:
                    sample = frames[i-1:i+4]
                    self.assertEqual(len({f["ball_holder"] for f in sample}), 1)
                    steps = np.diff([f["ball_pos"] for f in sample], axis=0)
                    self.assertLessEqual(np.linalg.norm(steps, axis=1).max(), 0.25)

    def test_controlled_recovery_preserves_swing_origin(self):
        body = Body(1.98)
        for name in ("dribble", "dribble_protect", "running_catch"):
            anim = Animator(body, np.random.default_rng(5))
            act = ActionState(name)
            pos, vel = np.zeros(2), np.array([4., 0.])
            anim.update(0, 1 / 60, pos, np.zeros(2), 0, act)
            anim.phase = 0.68  # left would normally still be planted
            anim.feet[0]["pos"][0] = -0.69 * body.leg_len
            with patch("sim2rim.sim.motion.FOOT_DRAG_LIMIT", 0.48):
                pos += vel / 60
                anim.update(1 / 60, 1 / 60, pos, vel, 0, act)
                foot = anim.feet[0]
                self.assertTrue(foot["swing"])
                self.assertAlmostEqual(foot["start"][0], -0.69 * body.leg_len)
                origin = foot["start"].copy()
                for i in range(2, 7):
                    pos += vel / 60
                    anim.update(i / 60, 1 / 60, pos, vel, 0, act)
                    self.assertTrue(foot["swing"])
                    np.testing.assert_array_equal(foot["start"], origin)
                    self.assertGreater(foot["pos"][1], anim.feet[1]["pos"][1])

    def test_dribble_gather_turn_keeps_feet_uncrossed(self):
        anim = Animator(Body(1.96), np.random.default_rng(9))
        pos = np.zeros(2)
        for i in range(76):
            turn_time = max(0, (i - 36) / 60)
            yaw = min(1.55, 7 * turn_time)
            vel = np.array([max(1.5, 3.9 - 8 * turn_time), 0.])
            pos += vel / 60
            action = ActionState("dribble" if i < 36 else "hold")
            joints, _, _ = anim.update(i / 60, 1 / 60, pos, vel, yaw, action)
            if yaw > 0.9:
                ankles = joints[J["l_ankle"], :2] - joints[J["r_ankle"], :2]
                self.assertGreater(ankles @ [-np.sin(yaw), np.cos(yaw)], 0.05)

    def test_jump_completion_includes_unscaled_flight(self):
        for name, action in A.items():
            if action.jump is None:
                continue
            for speed in (1.0, 1.6):
                with self.subTest(name=name, speed=speed):
                    act = ActionState(name, t0=2.0, speed=speed)
                    takeoff = act.t0 + action.duration * action.jump[0] / speed
                    landing = takeoff + 2 * np.sqrt(2 * action.jump[1] / 9.81)
                    self.assertFalse(act.done(landing - 1e-5))
                    self.assertTrue(act.done(max(landing, act.t0 + action.duration / speed) + 1e-5))

    def test_interrupted_dunk_finishes_ballistic_arc(self):
        animator = Animator(Body(), np.random.default_rng(43))
        dunk, hold = ActionState("dunk"), ActionState("hold", t0=0.8)
        heights = []
        for i in range(85):
            t = i / 60
            joints, _, info = animator.update(t, 1 / 60, np.zeros(2), np.zeros(2), 0,
                                              dunk if t < hold.t0 else hold)
            ta = max(0, t - 0.33)
            expected = max(0, np.sqrt(2 * 9.81 * 0.95) * ta - 0.5 * 9.81 * ta**2)
            self.assertAlmostEqual(info["air"], expected)
            heights.append(joints[J["pelvis"], 2])
        self.assertLess(np.max(-np.diff(heights[::2])), 0.15)

    def test_dunk_scores_in_flight_and_celebrates_after_landing(self):
        game = Game(get_court("nba"), np.random.default_rng(5))
        game.place_halfcourt(0)
        assign_marks(game)
        shooter = game.team(0)[4]
        rim = game.basket_xy(0)
        shooter.pos = rim - np.array([game.side(0) * 2.3, 0.])
        shooter.yaw = 0 if game.side(0) > 0 else np.pi
        game.give_ball(shooter, "dribble")
        # Exercise the optional celebration on every run, irrespective of
        # random draws consumed by spacing or the approach.
        draw = game.rng.random
        game.rng = Mock(wraps=game.rng)
        game.rng.random.side_effect = lambda: 0.0 if game.ball.made_flag else draw()
        game.script = finish(game, shooter, PossessionPlan("dunk"), "dunk", True)
        frames = []
        for _ in range(100):
            for _ in range(game.k):
                game.step()
            frames.append(game.snapshot())
        shot = next(e for e in game.events if e.type == "shot")
        made = next(e for e in game.events if e.type == "made")
        self.assertEqual((shot.attrs["kind"], made.attrs["points"]), ("dunk", 2))
        p = shooter.pid
        release = frames[int(shot.t * game.fps + 1e-6)]
        self.assertGreater(release["vel"][p] @ (rim - release["pos"][p]), 0)
        self.assertGreaterEqual(np.linalg.norm(release["joints"][p, J["pelvis"], :2] - rim), 0.45)
        self.assertGreater(release["ball_pos"][2], game.c.rim_height)
        self.assertLess(release["ball_vel"][2], 0)
        flight = [f["vel"][p] for f in frames if f["action"][p] == "dunk" and f["airborne"][p]]
        np.testing.assert_allclose(np.diff(flight, axis=0), 0, atol=1e-5)
        made_frame = int(made.t * game.fps + 1e-6)
        self.assertTrue(frames[made_frame]["airborne"][p])
        celebration = next(i for i, f in enumerate(frames) if f["action"][p] == "celebrate")
        self.assertGreater(celebration, made_frame)
        self.assertFalse(any(f["airborne"][p] for f in frames[celebration:] if f["action"][p] == "celebrate"))
        height = np.stack([f["joints"][:, J["pelvis"], 2] for f in frames])
        uncut = [not f["cut"] for f in frames[1:]]
        self.assertLess((-np.diff(height, axis=0))[uncut].max(), 0.15)

    def test_elbows_turn_continuously_through_overhead_reach(self):
        body = Body()
        pose = PoseParams(np.array([0., 0., body.hip_h]), yaw=0)
        rest = assemble(body, pose)
        for side in ("l", "r"):
            shoulder = rest[J[f"{side}_shoulder"]]
            for azimuth in np.radians([0, 52, -52]):
                horizontal = np.array([np.cos(azimuth), np.sin(azimuth), 0])
                elbows = []
                for angle in np.radians(np.linspace(5, 80, 76)):
                    wrist = shoulder + 0.48 * (np.cos(angle) * horizontal + [0, 0, np.sin(angle)])
                    setattr(pose, f"{side}_wrist", wrist)
                    joints = assemble(body, pose)
                    elbow = joints[J[f"{side}_elbow"]]
                    np.testing.assert_allclose(joints[J[f"{side}_wrist"]], wrist)
                    self.assertAlmostEqual(np.linalg.norm(elbow - shoulder), body.upper_arm)
                    self.assertAlmostEqual(np.linalg.norm(wrist - elbow), body.forearm)
                    elbows.append(elbow)
                self.assertLess(np.linalg.norm(np.diff(elbows, axis=0), axis=1).max(), 0.02)

    def test_rim_contact_and_clean_downward_crossing(self):
        court = get_court("nba")
        phys = BallPhysics(court)
        for side in (-1, 1):
            rim = court.rim_center(side)
            # Just above the steel, with outward momentum: the rebound exits the hoop.
            state = BallState(rim + [0., court.rim_radius, 0.16], np.array([0., 1., -3.]))
            _, _, contacts, final = phys.simulate(state, 0.45, 1 / 60)
            self.assertIn("rim", [c.kind for c in contacts])
            self.assertFalse(any(c.kind == "made" for c in contacts))
            self.assertGreater(final.pos[1], court.rim_radius)
            # A grazing substep crosses the plane inside the old scoring radius.
            state = BallState(rim + [0., 0.18, 0.001], np.array([0., 1., -3.]))
            self.assertFalse(any(c.kind == "made" for c in phys.step(state, phys.h)))
            state = BallState(rim + [0., 0., -0.04], np.array([0., 0., 2.]))
            _, _, contacts, _ = phys.simulate(state, 0.6, 1 / 60)
            self.assertEqual([(c.kind, c.side) for c in contacts], [("made", side)])

    def test_in_and_out_prefers_rim_contact_and_keeps_valid_miss(self):
        phys = BallPhysics(get_court("nba"))
        rim = phys.c.rim_center(1)
        release = rim + [-4.0, 0., -0.6]
        kwargs = dict(shot_kind="jumper", miss_type="in_and_out")
        with patch("sim2rim.sim.physics.launch_velocity", return_value=np.array([0., 0., 1.])):
            fallback = plan_shot(phys, release, 1, False, np.random.default_rng(1), max_tries=1, **kwargs)
            self.assertFalse(fallback["made"])
            self.assertFalse(any(c.kind == "rim" for c in fallback["contacts"]))
        rim_out = plan_shot(phys, release, 1, False, np.random.default_rng(1), **kwargs)
        self.assertFalse(rim_out["made"])
        self.assertTrue(any(c.kind == "rim" for c in rim_out["contacts"]))

    def test_close_layup_clears_front_rim_and_tip_can_rim_out(self):
        phys = BallPhysics(get_court("nba"))
        rim = phys.c.rim_center(-1)
        for kind, offset, make in (("layup", [0.42, -0.28, -0.425], True),
                                   ("tip", [0.8, 0.2, 3.12 - rim[2]], False)):
            with self.subTest(kind=kind):
                src = rim + offset
                shot = plan_shot(phys, src, -1, make, np.random.default_rng(2), shot_kind=kind,
                                 miss_type=None if make else "in_and_out")
                self.assertIsNotNone(shot)
                state = BallState(src, shot["vel"], shot["spin"])
                path, _, contacts, _ = phys.simulate(state, 1.5, 1 / 60)
                self.assertEqual(any(c.kind == "made" and c.side == -1 for c in contacts), make)
                self.assertLessEqual(path[:, 2].max(), rim[2] + 0.90)
                if make:
                    self.assertLessEqual(next(c.t for c in contacts if c.kind == "made"), 0.95)
                else:
                    self.assertTrue(any(c.kind == "rim" for c in contacts))

    def test_crossover_capture_fades_on_both_sides_of_hand_switch(self):
        body = Body()
        person = SimpleNamespace(pid=0, body=body)
        frames = []
        for i in range(60):
            mirror = 20 <= i < 40
            frames.append(dict(t=i / 30, action=["dribble"], cut=False, joints=[None],
                               _capture=[(0.5, 0., mirror, "l" if mirror else "r")]))
        with patch("sim2rim.sim.action_capture.library", return_value={"dribble": True}), \
                patch("sim2rim.sim.action_capture.retarget", side_effect=lambda *args: args[-1]):
            apply_capture(frames, [person], 30)
        weights = np.array([f["joints"][0] for f in frames])
        for switch in (20, 40):
            self.assertLess(weights[switch - 1], 0.05)
            self.assertEqual(weights[switch], 0)
            self.assertAlmostEqual(weights[switch + 9], 1)
        self.assertLess(np.abs(np.diff(weights)).max(), 0.18)

    def test_capture_reorients_free_palm_along_forearm(self):
        body = Body()
        joints = assemble(body, PoseParams(np.array([0., 0., body.hip_h]), yaw=0))
        for hand, free in (("r", "l"), ("l", "r")):
            posed = retarget(joints, body, "dribble", 0.3, hand == "l", hand, 0.75)
            el, wr, palm = (J[f"{free}_{key}"] for key in ("elbow", "wrist", "hand"))
            self.assertGreater(np.linalg.norm(posed[wr] - joints[wr]), 0.001)
            axis = posed[wr] - posed[el]
            length = np.linalg.norm(joints[palm] - joints[wr])
            np.testing.assert_allclose(posed[palm] - posed[wr], length * axis / np.linalg.norm(axis))

    def test_accelerating_shuffle_reverses_without_crossing_or_dragging(self):
        animator = Animator(Body(1.94), np.random.default_rng(43))
        pos, velocity = np.zeros(2), np.zeros(2)
        action = ActionState("defense")
        poses = []
        fps = 60
        for frame in range(4 * fps):
            t = frame / fps
            target = 4 if 0.2 < t < 1.6 else (-4 if 1.6 <= t < 3 else 0)
            velocity[1] += np.clip(target - velocity[1], -9 / fps, 9 / fps)
            pos += velocity / fps
            joints, _, _ = animator.update(t, 1 / fps, pos, velocity, 0, action)
            poses.append(joints)
        jt = np.array(poses)[:, None]
        separation = jt[:, 0, J["l_ankle"], 1] - jt[:, 0, J["r_ankle"], 1]
        self.assertGreater(separation.min(), 0.08)
        cuts = np.zeros(len(poses), bool)
        self.assertLess(contact_skate(jt, cuts[:, None], cuts, fps).mean(), 0.025)

    def test_ball_relief_matches_printed_channels(self):
        for style in ("classic", "orange_black"):
            image, info = ball_texture(np.random.default_rng(12), style, size=512, brand=False, wear=0)
            color = (np.array(BALL_DESIGNS[style][1]) * 255).astype(np.uint8)
            printed = np.all(np.asarray(image) == color, axis=-1)
            h = panel_height(*image.size, info["seam_width"])[::-1]
            self.assertTrue((h == 0).any() and (h == 1).any())
            self.assertTrue(printed[h == 0].all())
            self.assertFalse(printed[h == 1].any())

    def test_gaze_uses_head_axes_and_resets_at_cut(self):
        joints = np.zeros((4, len(J), 3))
        joints[:, J["l_ear"], 0] = 0.08
        joints[:, J["r_ear"], 0] = -0.08
        joints[:, J["nose"], 1] = -0.10
        ball = np.array([[0, -2, 0], [2, -1, 2], [-2, -1, -2], [0, 0, 0.]])
        angles = gaze_angles(joints, J, ball, 30, [False, False, True, True])
        np.testing.assert_array_equal(angles[[0, 3]], np.zeros((2, 2)))
        self.assertTrue(np.all(angles[1] > 0))
        self.assertTrue(np.all(angles[1] < [0.24, 0.14]))
        np.testing.assert_allclose(angles[2], [-0.24, -0.16])

    def test_block_records_defender_contact(self):
        result = simulate(duration=3.3, seed=1, required_event="block", max_event_attempts=1, pace=1.5)
        block = next(e for e in result["events"] if e["type"] == "block")
        self.assertLessEqual(block["attrs"]["hand_ball_distance"], result["court"].ball_radius + 0.018001)
        defender, shooter = block["player"], block["other"]
        frames = result["frames"][:block["frame"] + 1]
        takeoff = next(f for f in frames if f["action"][defender] == "block" and f["airborne"][defender])
        self.assertLess(np.linalg.norm(takeoff["pos"][defender] - takeoff["pos"][shooter]), 1.55)
        self.assertTrue(frames[-1]["airborne"][defender])
        self.assertEqual(result["selection"]["frame"], block["frame"])

    def test_main_camera_leads_receiver_during_pass(self):
        pos = np.zeros((10, 2))
        pos[4, 0] = 9.0
        frame = dict(pos=pos, vel=np.zeros_like(pos), ball_pos=np.array([0., 0., 1.2]), ball_state="flight")
        event = dict(frame=0, type="pass", other=4)
        def direction(events):
            camera = CameraOperator(get_court("nba"), np.random.default_rng(9))
            return camera.track([frame] * 15, events=events)[-1].fwd
        baseline = direction([])
        self.assertGreater(direction([event])[0], baseline[0])
        np.testing.assert_array_equal(direction([dict(event, attrs=dict(intended_outcome="intercepted"))]), baseline)

    def test_selector_observes_release_kind_and_points(self):
        events = [dict(type="shot", attrs=dict(kind="jump_shot", points=3, planned_make=True)),
                  dict(type="made", attrs=dict(kind="jump_shot", points=2)),
                  dict(type="made", attrs=dict(kind="alley_oop_layup", points=2))]
        self.assertIsNone(matching_event(events, event_selector("make_three")))
        self.assertIsNone(matching_event(events, event_selector("dunk")))
        self.assertIs(matching_event(events, event_selector("make_jumper")), events[1])
        self.assertIs(matching_event(events, event_selector("made:jump_shot")), events[1])
        self.assertIs(matching_event(events, event_selector("alley_oop")), events[2])
        self.assertEqual(preferred_start("handshake", "halfcourt"), "game_end")

    def test_retries_are_reproducible(self):
        def candidate(duration, fps, seed, *args):
            events = [] if seed == 23 else [dict(type="rebound", frame=3, attrs={})]
            return dict(events=events, frames=[], game=SimpleNamespace(people=[]), t0=0)
        with patch("sim2rim.sim.runner._simulate_once", side_effect=candidate) as run:
            first = simulate(seed=23, required_event="rebound")["selection"]
            second = simulate(seed=23, required_event="rebound")["selection"]
            self.assertEqual(run.call_count, 4)
        self.assertEqual(first, second)
        self.assertEqual((first["attempts"], first["frame"]), (2, 3))
        self.assertNotEqual(first["simulation_seed"], 23)

    def test_exhaustion_precedes_scene_and_render(self):
        with tempfile.TemporaryDirectory() as tmp, patch("sim2rim.pipeline.run_blender") as render, \
                patch("sim2rim.pipeline.randomize_scene") as build:
            output = Path(tmp) / "clip"
            cfg = ClipConfig(duration=0.1, start="timeout", required_event="make_three", max_event_attempts=2)
            with self.assertRaisesRegex(EventNotFound, "2 simulation attempt"):
                generate_clip(cfg, output, progress=lambda msg: None)
            self.assertFalse(output.exists())
            build.assert_not_called()
            render.assert_not_called()

    def test_palette_preserves_tolerance_priority_and_alpha(self):
        palette = _instance_palette({"person_0": [255, 0, 1], "person_1": [251, 2, 1]})
        pixels = np.array([[[255, 0, 1, 128], [255, 0, 1, 129], [255, 0, 7, 255],
                            [255, 0, 8, 255], [245, 2, 1, 255]]], np.uint8)
        np.testing.assert_array_equal(_decode_instance(pixels, palette), [[0, 2, 1, 0, 2]])

    def test_first_dribble_starts_at_catch(self):
        game = Game(get_court("nba"), np.random.default_rng(6))
        player = game.people[0]
        origin = np.r_[player.pos + [0.42, 0.18], 2.10]
        game.ball.st.pos = origin.copy()
        game.give_ball(player)
        game.start_dribble(player)
        np.testing.assert_allclose(game.dribble_ball_pos(player, 0), origin)
        game.ball.dribble_phase = 0.42
        self.assertAlmostEqual(game.dribble_ball_pos(player, 0)[2], game.c.ball_radius)
        game.ball.dribble_phase = 0.99
        game.dribble_ball_pos(player, 0.02)
        self.assertIsNone(game.ball.dribble_origin)

    def test_crossover_receiver_prepares_on_the_rebound(self):
        game = Game(get_court("nba"), np.random.default_rng(3))
        player = game.players[0]
        game.give_ball(player, "dribble")
        game.start_dribble(player)
        ball = game.ball
        for hand, receiving in (("r", "l"), ("l", "r")):
            ball.dribble_cross, ball.dribble_phase, ball.dribble_hand = True, 0.41, hand
            bounce = game.dribble_ball_pos(player, 0.01)
            self.assertEqual(ball.dribble_hand, receiving)
            self.assertEqual(player.left_handed ^ player.act.mirror, receiving == "l")
            self.assertLess(bounce[2], 0.22)
            ball.dribble_phase = 0.99
            game.dribble_ball_pos(player, 0.01)
            self.assertEqual(ball.dribble_hand, receiving)
            self.assertFalse(ball.dribble_cross)

    def test_fast_catch_requires_swept_hand_contact(self):
        game = Game(get_court("nba"), np.random.default_rng(4))
        player = game.players[0]
        player.joints = np.zeros((len(J), 3))
        player.joints[[J["l_hand"], J["r_hand"]], 1] = 0.10
        pads = game._hand_pads(player.joints)
        game.ball.st.pos = np.array([0.32, 0.05, 0.0])
        contact = game._catch_contact(np.array([-0.32, 0.05, 0.0]), pads, player)
        self.assertAlmostEqual(contact[0], -(game.c.ball_radius + 0.018))
        game.ball.st.pos[2] = 0.20
        self.assertIsNone(game._catch_contact(np.array([-0.32, 0.05, 0.20]), pads, player))

    def test_backboard_profile(self):
        for side in (-1, 1):
            for shape in ("fan", "rect"):
                court = get_court("ncaa", shape)
                phys = BallPhysics(court)
                for y, z, expected in [(0, 3.35, True), (0.80, 3.85, shape == "rect")]:
                    state = BallState(np.array([court.backboard_x(side) - side * 0.04, y, z]),
                                      np.array([side * 4., 0, 0]))
                    hits = []
                    phys._board_collide(state, side, hits, 0)
                    self.assertEqual(any(c.kind == "backboard" for c in hits), expected)
                if shape == "fan":
                    for key, xyz in court.keypoints():
                        if key.startswith("backboard_"):
                            self.assertLess(np.linalg.norm(court.fan_profile() - xyz[1:], axis=1).min(), 1e-8)

    def test_clock_and_scores(self):
        frames = [dict(dead=2 <= i < 5, score=(0, 0) if i < 2 else (0, 2)) for i in range(8)]
        events = [dict(type="whistle", frame=2, attrs={}), dict(type="catch", frame=5, attrs={})]
        states = display_timeline(get_court("ncaa"), "halfcourt", frames, events, 1)
        self.assertEqual([s["clock"] for s in states], ["20:00", "19:59", "19:58", "19:58",
                                                       "19:58", "19:58", "19:57", "19:56"])
        self.assertEqual(states[2]["scores"], [0, 2])
        self.assertEqual(states[2]["period"], "H1")

    def test_stepback_creates_space_before_three(self):
        game = simulate(start="stepback_three", seed=43, fps=24, duration=4.5)
        retreat = next(e for e in game["events"] if e["type"] == "stepback")
        shot = next(e for e in game["events"] if e["type"] == "shot")
        self.assertGreater(retreat["attrs"]["retreat_m"], 0.65)
        self.assertLess(retreat["t"], shot["t"])
        self.assertEqual(shot["attrs"]["points"], 3)
        gather = next(e["frame"] for e in game["events"] if e["type"] == "shot_start")
        lift = game["frames"][gather:shot["frame"]]
        self.assertGreater(min(np.linalg.norm(f["ball_pos"] - f["joints"][shot["player"], J["head"]])
                               for f in lift), game["court"].ball_radius + 0.10)
        first = game["frames"][gather]
        parked = [p.pid for p in game["game"].team(shot["team"]) if p.pid != shot["player"]
                  and np.linalg.norm(first["vel"][p.pid]) < 0.05]
        self.assertTrue(parked)
        for pid in parked:
            movement = [np.linalg.norm(f["pos"][pid] - first["pos"][pid])
                        for f in game["frames"][gather:shot["frame"]]]
            self.assertLess(max(movement), 0.15)
        self.assertTrue(any("contest" in fr["action"] for fr in game["frames"][:shot["frame"]+1]))
        shooter = shot["player"]
        fr = game["frames"][shot["frame"]]
        outward = fr["pos"][shooter] - game["game"].basket_xy(shot["team"])
        outward /= np.linalg.norm(outward)
        self.assertGreater(fr["vel"][shooter] @ outward, 0.8)
        self.assertLess(np.dot([np.cos(fr["yaw"][shooter]), np.sin(fr["yaw"][shooter])], outward), -0.9)
        landing = next(i for i in range(shot["frame"]+1, len(game["frames"]))
                       if not game["frames"][i]["airborne"][shooter])
        ankles = [J["l_ankle"], J["r_ankle"]]
        before, after = [game["frames"][i]["joints"][shooter, ankles] for i in (landing-1, landing)]
        self.assertLess(np.linalg.norm((after-before)[:, :2], axis=1).max(), 0.18)

        def rearward_lean(frame):
            joints = frame["joints"][shooter]
            trunk = (joints[[J["l_shoulder"], J["r_shoulder"]]].mean(axis=0)
                     - joints[[J["l_hip"], J["r_hip"]]].mean(axis=0))
            yaw = frame["yaw"][shooter]
            forward = np.array([np.cos(yaw), np.sin(yaw)])
            return np.degrees(np.arctan2(-trunk[:2] @ forward, trunk[2]))

        # Keep a stable release before the body leans farther back on descent.
        release = shot["frame"]
        early = [rearward_lean(f) for f in game["frames"][release:release + 4]]
        self.assertLess(np.ptp(early), 3.0)
        self.assertGreater(rearward_lean(game["frames"][landing]), max(early) + 6.0)
        recovery = rearward_lean(game["frames"][release + round(0.85 * 24)])
        self.assertGreater(recovery, max(early) + 3.0)

    def test_running_bank_contacts_glass_with_ballistic_takeoff(self):
        game = simulate(start="running_bank", seed=17, fps=24, duration=6.4)
        shot = next(e for e in game["events"] if e["type"] == "shot")
        glass = next(e for e in game["events"] if e["type"] == "backboard_hit")
        score = next(e for e in game["events"] if e["type"] == "made")
        self.assertLess(shot["t"], glass["t"])
        self.assertLess(glass["t"], score["t"])
        p = shot["player"]
        dribble = [f for f in game["frames"] if f["action"][p].startswith("dribble")]
        soles = [J[f"{side}_{part}"] for side in ("l", "r") for part in ("heel", "toe")]
        self.assertTrue(dribble)
        self.assertLess(max(f["joints"][p, soles, 2].min() for f in dribble), 0.025)
        release = game["frames"][shot["frame"]]
        helper = release["action"].index("contest")
        to_shooter = release["pos"][p] - release["pos"][helper]
        self.assertGreater(release["vel"][helper] @ to_shooter / np.linalg.norm(to_shooter), 0.5)
        flight = [f["vel"][p] for f in game["frames"][shot["frame"]:score["frame"]] if f["airborne"][p]]
        self.assertGreater(len(flight), 2)
        self.assertGreater(np.linalg.norm(flight[0]), 3)
        self.assertGreater(abs(shot["xy"][1]), game["court"].lane_width / 2 + 1)
        self.assertGreater(abs(flight[0][0]), 2 * abs(flight[0][1]))
        np.testing.assert_allclose(np.diff(flight, axis=0), 0, atol=1e-5)

    def test_outlet_reaches_a_running_receiver(self):
        game = simulate(start="outlet_break", seed=17, fps=24, duration=3.1)
        throw = next(e for e in game["events"] if e["type"] == "pass")
        catch = next(e for e in game["events"] if e["type"] == "catch")
        self.assertEqual(throw["other"], catch["player"])
        self.assertEqual(throw["attrs"]["kind"], "outlet")
        self.assertGreater(np.linalg.norm(np.subtract(catch["xy"], throw["xy"])), 18)
        self.assertGreater(np.linalg.norm(game["frames"][catch["frame"]]["vel"][catch["player"]]), 4)
        at_catch = game["frames"][catch["frame"]]
        self.assertGreater(at_catch["ball_pos"][2], at_catch["joints"][catch["player"], J["neck"], 2])
        shot = next(e for e in game["events"] if e["type"] == "shot")
        self.assertTrue(1.05 < shot["t"] - catch["t"] < 1.18)
        gather = game["frames"][catch["frame"]:shot["frame"]]
        self.assertTrue(all(f["ball_holder"] == catch["player"] for f in gather))
        self.assertLess(min(f["ball_pos"][2] for f in gather), at_catch["ball_pos"][2] - 0.4)
        receiving = [f for f in gather if f["action"][catch["player"]] == "running_catch"]
        self.assertTrue(receiving)
        for f in receiving:
            player = catch["player"]
            joints = f["joints"][player]
            relative = f["ball_pos"] - joints[J["head"]]
            self.assertGreater(np.linalg.norm(relative), game["court"].ball_radius + 0.09)
        takeoff = next(f for f in gather if f["airborne"][catch["player"]])
        self.assertLess(np.linalg.norm(takeoff["vel"][catch["player"]]), 0.5)
        # A chaser takes the outside shoulder and keeps their takeoff velocity.
        defender = game["frames"][shot["frame"]]["action"].index("contest")
        contest = [f for f in game["frames"][catch["frame"]:]
                   if f["action"][defender] == "contest" and f["airborne"][defender]]
        self.assertGreater(len(contest), 2)
        self.assertGreater(np.linalg.norm(contest[0]["vel"][defender]), 2.0)
        np.testing.assert_allclose(np.diff([f["vel"][defender] for f in contest], axis=0), 0, atol=1e-5)
        self.assertGreater(min(np.linalg.norm(f["pos"][defender] - f["pos"][catch["player"]]) for f in contest), 0.9)
        flight = game["frames"][throw["frame"]+1:catch["frame"]]
        self.assertGreater(min(f["ball_pos"][2] for f in flight), 0.7)
        court = game["game"].c
        clock = display_timeline(court, "outlet_break", game["frames"], game["events"], 24)
        self.assertEqual(clock[catch["frame"]]["clock"], clock[0]["clock"])
        cam = CameraOperator(court, np.random.default_rng(17), width=640, height=360, fps=24)
        track = camera_arrays(cam.track(game["frames"], events=game["events"]), 640, 360)
        for i in range(throw["frame"], catch["frame"] + 1):
            uv, _ = project(track["K"][i], track["R"][i], track["t"][i], game["frames"][i]["ball_pos"])
            self.assertTrue(0.12 < uv[0, 0] / 640 < 0.88)

    def test_capture_preserves_contact(self):
        game = Game(get_court("nba"), np.random.default_rng(9))
        player = game.people[0]
        for left in (False, True):
            player.left_handed = left
            for name in ("jump_shot", "layup", "free_throw", "set_shot", "pass_chest", "pass_onehand",
                         "dribble", "catch", "running_catch"):
                self.assertIn(ALIASES.get(name, name), library())
                player.set_action(name, 0)
                t = 0.24
                ball = SimpleNamespace(dribble_phase=0.25, dribble_hand="l" if left else "r")
                player.joints, _, player.info = player.anim.update(t, game.dt, player.pos, player.vel, 0, player.act)
                phase = ball.dribble_phase if name == "dribble" else player.info["tn"]
                posed = retarget(player.joints, player.body, name, phase, left, ball.dribble_hand, 1.0)
                if name in _KEYED_ELBOW:     # keyed elbows until the release: the capture leaves the arm alone
                    np.testing.assert_allclose(posed, player.joints, atol=1e-6)
                else:
                    self.assertGreater(np.linalg.norm(posed - player.joints), 0.001)
                for side in "lr":
                    if name != "dribble" or side == ball.dribble_hand:
                        for key in ("hand", "wrist"):
                            i = J[f"{side}_{key}"]
                            np.testing.assert_array_equal(posed[i], player.joints[i])
                    sh, el, wr = [posed[J[f"{side}_{k}"]] for k in ("shoulder", "elbow", "wrist")]
                    self.assertAlmostEqual(np.linalg.norm(sh - el), player.body.upper_arm, places=5)
                    self.assertAlmostEqual(np.linalg.norm(wr - el), player.body.forearm, places=5)


if __name__ == "__main__":
    unittest.main()
