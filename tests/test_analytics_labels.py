"""Canonical label export, scorebug OCR, and interaction graph tests."""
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




class AnalyticsLabelTests(unittest.TestCase):
    @staticmethod
    def make_clip(root, start, seconds, **options):
        # Exercise the real simulation, camera, serialization and converters. Only
        # replace texture baking; these tests supply their own known raster inputs.
        def scene(cfg, game, rng, folder, env):
            return dict(env=dict(type=env), teams=[dict(team=0, home=False, abbr="VIS"),
                                                  dict(team=1, home=True, abbr="HME")],
                        people=[], ball={}, court_style={}, hoop={})
        cfg = ClipConfig(start=start, seed=15, fps=24, duration=seconds, court="nba", defense="man",
                         camera="tactical_wide", width=640, height=360, environment="gym",
                         mpfb=False, render=False, formats=["events"], **options)
        with patch("hoopsim.pipeline.randomize_scene", side_effect=scene), patch("hoopsim.broadcast.venue_displays"):
            return Path(generate_clip(cfg, str(root / start), progress=lambda _: None))

    @staticmethod
    def rows(path):
        return [json.loads(line) for line in (path / "labels/master.jsonl").read_text().splitlines()]

    def test_gather_transitions_and_travel_whistle(self):
        from hoopsim.sim.game import GatherTracker
        tracker = GatherTracker()
        for frame, contact in enumerate(((0, 0), (0, 1), (1, 0), (0, 1), (1, 0))):
            tracker.update(3, contact, frame)
        self.assertEqual((tracker.start, tracker.pivot, tracker.steps), (0, 1, 3))
        tracker.update(None, (), 5)
        self.assertEqual((tracker.start, tracker.pivot, tracker.steps), (-1, -1, 0))
        tracker.update(4, (1, 1), 6)
        for i in range(7, 17):
            tracker.update(4, (1, 1), i)
        self.assertEqual((tracker.start, tracker.pivot, tracker.steps), (6, 0, 0))
        with tempfile.TemporaryDirectory() as tmp:
            path = self.make_clip(Path(tmp), "halfcourt", 4, outcomes=["tov_travel"], pace=2.)
            rows = self.rows(path)
            whistle = next(e for r in rows for e in r["events"] if e["type"] == "whistle" and e["attrs"]["kind"] == "travel")
            player = rows[whistle["frame"]-1]["objects"][whistle["player"]]
            self.assertGreaterEqual(player["steps_since_gather"], 3)
            self.assertIn(player["pivot_foot"], ("l", "r"))
            gather = player["gather_frame"]
            self.assertLess(gather, whistle["frame"])
            self.assertTrue(rows[gather]["objects"][whistle["player"]]["has_ball"])
            for row in rows:
                for o in row["objects"]:
                    if not o["has_ball"] or row["game"]["ball_state"] != "held":
                        self.assertEqual((o["gather_frame"], o["pivot_foot"], o["steps_since_gather"]), (None, None, 0))
            qa = json.loads((path / "labels/play_by_play.json").read_text())["qa_pairs"]
            self.assertTrue(any(q["category"] == "officiating" and q["answer"] == "travel"
                                and q["evidence_frames"] == [whistle["frame"]] for q in qa))

    def test_tactical_edges_legal_gathers_and_narration(self):
        from hoopsim.export import export_all
        with tempfile.TemporaryDirectory() as tmp:
            kinds = set()
            for start in ("post_iso", "pindown", "dho"):
                with self.subTest(start=start):
                    path = self.make_clip(Path(tmp), start, 7, pace=1.)
                    rows = self.rows(path)
                    events = [e for row in rows for e in row["events"]]
                    for row in rows:
                        edges = [(e["kind"], e["src"], e["dst"]) for e in row["interactions"]]
                        self.assertEqual(len(edges), len(set(edges)))
                        for kind, src, dst in edges:
                            kinds.add(kind)
                            a, b = row["objects"][src], row["objects"][dst]
                            self.assertNotEqual(src, dst)
                            self.assertEqual(a["category"], b["category"])
                            self.assertEqual(a["team"] == b["team"], kind in ("passing", "screening"))
                            if kind == "guarding":
                                self.assertEqual(a["guarding_pid"], dst)
                    shot = next(e for e in events if e["type"] == "shot")
                    shooter = shot["player"]
                    release = shot["frame"]
                    before = rows[release-1]["objects"][shooter]
                    self.assertLessEqual(before["steps_since_gather"], 2)
                    self.assertIsNotNone(before["gather_frame"])
                    for e in events:
                        kind = {"screen": "screening", "pass": "passing", "handoff": "passing",
                                "double_team": "double_teaming"}.get(e["type"])
                        if kind:
                            edge = dict(kind=kind, src=e["player"], dst=e["other"])
                            fi = e["frame"]
                            self.assertIn(edge, rows[fi]["interactions"])
                            adjacent = fi-1 if e["type"] in ("pass", "handoff") else fi+1
                            self.assertIn(edge, rows[adjacent]["interactions"])
                            if kind == "double_teaming":
                                self.assertLessEqual(rows[fi]["objects"][e["other"]]["steps_since_gather"], 2)
                            if e["type"] == "pass" and e["attrs"]["kind"] != "handoff":
                                self.assertIn(edge, rows[fi+1]["interactions"])
                    if start != "post_iso":
                        self.assertTrue(any(e["kind"] == "contesting" and e["dst"] == shooter
                                            for e in rows[release]["interactions"]))
                    pbp = path / "labels/play_by_play.json"
                    original = pbp.read_bytes()
                    data = json.loads(original)
                    self.assertEqual([n["frame"] for n in data["narration"]], sorted(n["frame"] for n in data["narration"]))
                    for line in data["narration"]:
                        self.assertIn(line["event"], [e["type"] for e in rows[line["frame"]]["events"]])
                    shot_text = next(n["text"] for n in data["narration"] if n["event"] == "shot")
                    self.assertIn(str(rows[release]["objects"][shooter]["jersey_number"]), shot_text)
                    self.assertIn(f"{shot['attrs']['points']}-pointer", shot_text)
                    pressure = "open" if shot["attrs"]["closest_defender_dist_m"] >= 1.83 else "contested"
                    self.assertIn(pressure, shot_text)
                    qa = data["qa_pairs"]
                    self.assertTrue({"tactics", "defense", "action", "shot_analytics", "identity"} <= {q["category"] for q in qa})
                    self.assertTrue(any(q["category"] == "tactics" and q["answer"] in
                                        ("post isolation", "pin-down", "dribble handoff") for q in qa))
                    self.assertTrue(all(rows[f]["events"] for q in qa for f in q["evidence_frames"]))
                    export_all(path, formats=["play_by_play"], rendered=False)
                    self.assertEqual(original, pbp.read_bytes())
            self.assertEqual(kinds, {"guarding", "passing", "screening", "contesting", "double_teaming"})

    def test_narration_coverage_finishes_and_observed_glass(self):
        from hoopsim.export import write_play_by_play

        def event(event_type, frame, pid, dst=None, **attrs):
            return dict(type=event_type, frame=frame, player=pid, other=dst, team=0, attrs=attrs)
        events = [[event("possession_start", 0, 2, play_type="pnr", defense_scheme="man", pnr_coverage="switch")],
                  [event("switch", 1, 6, 8), event("pump_fake", 1, 2)],
                  [event("shot", 2, 2, kind="jump_shot", points=3, closest_defender_dist_m=1.2, fadeaway=True)],
                  [event("backboard_hit", 3, None)], [event("made", 4, 2, points=3)]]
        frames = [dict(frame=i, time=i/24, events=ev) for i, ev in enumerate(events)]
        players = [dict(pid=i, number=i+10, team=i//5, kind="player", role="SG") for i in (2,6,8)]
        clip = dict(teams=[dict(team=0,abbr="HME"),dict(team=1,abbr="VIS")], people=players)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp)/"labels").mkdir()
            write_play_by_play(tmp, clip, frames)
            data = json.loads((Path(tmp)/"labels/play_by_play.json").read_text())
        captions = " ".join(n["text"] for n in data["narration"])
        for term in ("pick-and-roll", "switch coverage", "HME SG #12", "VIS SG #16",
                     "pump fakes", "fadeaway", "contested", "3-pointer", "banks"):
            self.assertIn(term, captions)
        self.assertTrue(any(q["category"] == "defense" and q["answer"] == "switch"
                            and q["evidence_frames"] == [0] for q in data["qa_pairs"]))
        self.assertTrue(any(q["answer"] == "backboard" and q["evidence_frames"] == [2,3] for q in data["qa_pairs"]))

    def test_scorebug_ink_occlusion_and_crowd_export(self):
        from PIL import Image
        from hoopsim.export import post
        from hoopsim.export import export_all
        with tempfile.TemporaryDirectory() as tmp:
            path = self.make_clip(Path(tmp), "inbound", 2/24)
            scene = json.loads((path / "scene.json").read_text())
            scene["display"] = [dict(scores=[8, 12+i], period="H2", clock=f"3:0{5-i}", shot=24-i) for i in range(2)]
            scene["render"]["scorebug_shot_clock"] = True
            (path / "scene.json").write_text(json.dumps(scene))
            for folder in ("frames", "frames_id"):
                (path / folder).mkdir()
            for i in (1, 2):
                Image.new("RGB", (640,360)).save(path / f"frames/rgb_{i:04d}.jpg")
            params = dict(post.look_params(15), scorebug=True, bug_corner=0, bug_style="box")
            for style in ("box", "strip"):
                graphic, rect, fields = post.scorebug((640,360), dict(params, bug_style=style), scene, return_fields=True)
                self.assertEqual(list(graphic.getbbox()), rect)
                self.assertEqual(len(fields), 6)
                for field in fields:
                    x, y, u, v = field["bbox"]
                    self.assertTrue(rect[0] <= x < u <= rect[2] and rect[1] <= y < v <= rect[3])
                # Independently isolate each score glyph by drawing the identical panel without that score.
                for team, prefix in ((0, "away"), (1, "home")):
                    scores = list(params["bug_scores"])
                    scores[team] = ""
                    blank, _ = post.scorebug((640,360), dict(params, bug_style=style, bug_scores=scores), scene)
                    yy, xx = np.where(np.any(np.asarray(blank) != np.asarray(graphic), axis=2))
                    box = next(f["bbox"] for f in fields if f["name"] == prefix+"_score")
                    self.assertEqual(box, [xx.min(), yy.min(), xx.max()+1, yy.max()+1])
            with patch("hoopsim.export.post.look_params", return_value=params.copy()):
                self.assertTrue(post.postprocess_frames(path))
            marker = json.loads((path / "frames/.post.json").read_text())
            x, y, u, v = marker["scorebug_rect"]
            bx, by = x+12, y+10
            with np.load(path / "gt.npz") as archive:
                gt = dict(archive)
            K = np.array([[500.,0,320],[0,500.,180],[0,0,1.]])
            # Put court centre and ball under the graphic using an explicit pinhole camera.
            R = np.diag([1.,-1.,-1.])
            t = np.array([(bx-320)/50, (by-180)/50, 10.])
            def world(px, py, depth=10.):
                return (np.array([(px-320)/500*depth, (py-180)/500*depth, depth])-t) @ R
            gt["cam_K"][:] = K
            gt["cam_R"][:] = R
            gt["cam_t"][:] = t
            gt["cam_pos"][:] = -t @ R
            gt["joints"][:] = world(300,200)
            gt["joints"][:, :2] = world(bx,by)
            gt["joints"][:, 0, 0] = world(u+4,by+4)
            gt["ball_pos"][:] = world(bx,by)
            np.savez(path / "gt.npz", **gt)
            colors = dict(person_0=[222,0,0], person_1=[0,222,0], ball=[0,0,222], floor=[222,222,222])
            def person(category, px, py):
                return dict(category=category, corners=[world(px+a, py+b, z).tolist()
                            for a in (0,10) for b in (0,20) for z in (9.8,10.)])
            bench = [person("coach", 480,80), person("bench_player", 510,105),
                     person("coach", -30,100), person("bench_player", bx,by)]
            raw = dict(objects={"person_0": dict(in_view=True, bbox_amodal=[bx,by,u+5,by+5]),
                                "person_1": dict(in_view=True, bbox_amodal=[x+3,y+3,x+8,y+8])},
                       sideline_people=bench+[person("coach", 298,198)])
            # A third active player's box excludes a coach independent of the TV graphic.
            raw["objects"]["person_2"] = dict(in_view=True, bbox_amodal=[295,190,310,210])
            (path / "render_labels.json").write_text(json.dumps(dict(frames=[raw,raw], id_colors=colors)))
            ids = np.zeros((360,640,4), np.uint8)
            ids[:] = [222,222,222,255]
            ids[by:by+5,bx:u+5,:3] = colors["person_0"]
            ids[y+3:y+8,x+3:x+8,:3] = colors["person_1"]
            ids[by-4:by,bx:bx+5,:3] = colors["ball"]
            for i in (1,2):
                Image.fromarray(ids).save(path / f"frames_id/id_{i:04d}.png")
            _, rows = export_all(path, formats=["coco","yolo","court"])
            anns = json.loads((path / "labels/coco/instances_keypoints.json").read_text())["annotations"]
            for i, row in enumerate(rows):
                bug = row["scorebug"]
                self.assertEqual(bug["fields"], marker["scorebug_fields"][str(i)])
                self.assertEqual({f["name"]: f["text"] for f in bug["fields"]},
                                 dict(home_abbr="HME", away_abbr="VIS", home_score=str(12+i), away_score="8",
                                      game_clock=f"3:0{5-i}", period="H2", shot_clock=str(24-i)))
                player = row["objects"][0]
                self.assertEqual((player["visible_pixels"],player["bbox_visible"]), (25,[u,by,u+5,by+5]))
                self.assertEqual(player["keypoints_vis"][0], 2)
                self.assertTrue(all(k == 1 for k in player["keypoints_vis"][1:]))
                self.assertEqual(row["objects"][1]["visible_pixels"], 0)
                self.assertEqual((row["ball"]["visible_fraction"],row["ball"]["visibility"]), (0,0))
                centre = np.asarray(row["court_kp_extended"]["xy"]).reshape(-1,2)
                ci = np.argmin(np.linalg.norm(centre-[bx,by],axis=1))
                self.assertEqual(row["court_kp_extended"]["vis"][ci], 1)
                inst = np.asarray(Image.open(path / f"labels/masks/inst_{i+1:04d}.png"))
                self.assertFalse(inst[y:v,x:u].any())
                frame_anns = [a for a in anns if a["image_id"] == i+1]
                self.assertFalse(any(a.get("track_id") in (1,100) for a in frame_anns))
                crowd = [a for a in frame_anns if a["iscrowd"]]
                self.assertEqual({r["category"] for r in row["ignore_regions"]}, {"coach","bench_player"})
                self.assertEqual(len(crowd), 2)
                for a, region in zip(crowd,row["ignore_regions"]):
                    self.assertEqual((a["category_id"],a["num_keypoints"]), (1,0))
                    l,t,r,b = region["bbox"]
                    self.assertEqual(a["bbox"], [l,t,r-l,b-t])
                    self.assertEqual(sum(a["segmentation"]["counts"][1::2]), (r-l)*(b-t))
                    self.assertEqual(sum(a["segmentation"]["counts"]), 640*360)
                    self.assertGreater(l, 470)

            (path / "frames/.post.json").write_text(json.dumps(dict(scorebug=True, scorebug_rect=[x,y,u-1,v-1])))
            (path / "frames_id/id_0001.png").unlink()
            gt.pop("held_footwork")
            gt.pop("contest_targets")
            gt.pop("pass_target")
            np.savez(path / "gt.npz", **gt)
            from hoopsim.export import build_master
            _, legacy = build_master(path)
            self.assertEqual(legacy[0]["scorebug"], dict(rect=[x,y,u,v], fields=[]))
            self.assertEqual(legacy[0]["ball"]["visible_fraction"], 0.)
            self.assertEqual(legacy[0]["objects"][1]["visible_pixels"], 0)

    def test_radial_round_trip_and_pinhole_identity(self):
        from PIL import Image
        from hoopsim.export import post
        from hoopsim.camera import sample_distortion, warp_radial
        from hoopsim.export import export_all, write_court_masks
        cam = dict(kind=["broadcast_main","broadcast_main","bleacher_phone"],shot_id=[0,0,1])
        lens = sample_distortion(cam,15)
        np.testing.assert_array_equal(lens[0],lens[1])
        self.assertTrue(-0.06 <= lens[0,0] <= -0.01 and -0.18 <= lens[2,0] <= -0.05)
        np.testing.assert_array_equal(lens[:,2:], 0)
        with tempfile.TemporaryDirectory() as tmp:
            for enabled in (False,True):
                path = self.make_clip(Path(tmp), "inbound", 1/24, lens_distortion=enabled)
                row = self.rows(path)[0]
                camera = json.loads((path / "labels/camera/cameras.json").read_text())["cameras"][0]
                self.assertEqual(row["camera"], {k:v for k,v in camera.items() if k != "frame"})
                coeffs = camera["dist_coeffs"]
                with np.load(path / "gt.npz") as gt:
                    K,R,t = [gt[k][0] for k in ("cam_K","cam_R","cam_t")]
                    joints = gt["joints"][0]
                    ball = gt["ball_pos"][0]
                pin, _ = project(K,R,t,ball)
                if not enabled:
                    self.assertEqual(coeffs,[0]*5)
                    np.testing.assert_array_equal(pin, project(K,R,t,ball,coeffs)[0])
                    source = np.ones((3,4),np.uint8)
                    self.assertIs(warp_radial(source,K,coeffs), source)
                    continue
                self.assertTrue(-0.18 <= coeffs[0] <= -0.05)
                clip = json.loads((path / "labels/clip.json").read_text())
                xyz = np.array(clip["court_kp_extended_xyz"]).reshape(-1,3)
                for points, xy in ((xyz,row["court_kp_extended"]["xy"]), (ball,row["ball"]["uv"]),
                                   (joints[3],row["objects"][3]["keypoints_2d"])):
                    xc = np.atleast_2d(points) @ R.T + t
                    norm = xc[:,:2] / xc[:,2:]
                    r2 = np.sum(norm**2,axis=1)
                    expected = K[:2,2] + norm * (1+coeffs[0]*r2+coeffs[1]*r2**2)[:,None] * np.diag(K)[:2]
                    np.testing.assert_allclose(np.array(xy).reshape(-1,2),expected,atol=0.025)
                W,H = clip["width"],clip["height"]
                yy,xx = np.mgrid[:H,:W] + 0.5
                point = np.array([92.25, 80.25])
                values = np.uint8(np.rint(250*np.exp(-((xx-point[0])**2+(yy-point[1])**2)/18)))
                def centroid(im):
                    return np.array([(im*xx).sum(),(im*yy).sum()])/im.sum()
                world = ((np.linalg.inv(K) @ [*point,1.])*8-t) @ R
                uv = project(K,R,t,world,coeffs)[0][0]
                self.assertLess(np.linalg.norm(centroid(warp_radial(values,K,coeffs))-uv),0.5)
                disk = (values > 45).astype(np.uint8)
                self.assertLess(np.linalg.norm(centroid(warp_radial(disk,K,coeffs,nearest=True))-uv),0.5)
                scene = json.loads((path / "scene.json").read_text())
                scene["render"].update(camera_look=False, jpeg_quality=100)
                (path/"scene.json").write_text(json.dumps(scene))
                (path/"frames").mkdir()
                Image.fromarray(values).convert("RGB").save(path/"frames/rgb_0001.jpg",quality=100)
                self.assertTrue(post.postprocess_frames(path))
                warped = np.asarray(Image.open(path/"frames/rgb_0001.jpg"))[:,:,0]
                self.assertLess(np.linalg.norm(centroid(warped)-uv),0.5)
                self.assertFalse(post.postprocess_frames(path))
                (path/"frames_id").mkdir()
                ids = np.zeros((H,W,4),np.uint8)
                ids[disk>0] = [220,0,0,255]
                Image.fromarray(ids).save(path/"frames_id/id_0001.png")
                (path/"render_labels.json").write_text(json.dumps(dict(frames=[dict(objects={})],
                                                                           id_colors=dict(person_0=[220,0,0]))))
                export_all(path,formats=["coco"])
                inst = np.asarray(Image.open(path/"labels/masks/inst_0001.png"))
                np.testing.assert_array_equal(inst,warp_radial(disk,K,coeffs,nearest=True))
                (path/"labels/masks/inst_0001.png").unlink()
                row["camera"]["dist_coeffs"] = [0]*5
                write_court_masks(path,clip,[row])
                lines_path = path/"labels/court_lines/lines_0001.png"
                native = np.asarray(Image.open(lines_path))
                row["camera"]["dist_coeffs"] = coeffs
                write_court_masks(path,clip,[row])
                lines = np.asarray(Image.open(lines_path))
                self.assertTrue(np.any(lines != native))
                np.testing.assert_array_equal(lines,warp_radial(native,np.array(camera["K"]).reshape(3,3),
                                                                coeffs,nearest=True))


if __name__ == "__main__":
    unittest.main()
