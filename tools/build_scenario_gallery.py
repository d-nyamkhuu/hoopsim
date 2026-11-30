"""Deterministic Scenario Gallery builder, verifier, and publisher for all 37 clips.

Stages:
  .venv/bin/python tools/build_scenario_gallery.py search
  .venv/bin/python tools/build_scenario_gallery.py render
  .venv/bin/python tools/build_scenario_gallery.py publish
  .venv/bin/python tools/build_scenario_gallery.py all
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sim2rim.broadcast import display_timeline
from sim2rim.camera import CameraOperator, Spring, camera_arrays, intrinsics, look_rotation, opencv_extrinsics, project
from sim2rim.core.court import get_court
from sim2rim.sim.events import event_selector
from sim2rim.sim.game import OUTCOMES
from sim2rim.pipeline import ClipConfig
from sim2rim.sim.runner import simulate
from sim2rim.core.skeleton import J

GALLERY_DIR = ROOT / "out" / "scenario_gallery"
WORK_DIR = ROOT / "out" / "_dev" / "scenario_gallery_v3"
MANIFEST_PATH = WORK_DIR / "manifest.json"

GALLERY_STARTS = [
    "halfcourt", "jump_ball", "inbound", "transition", "free_throw",
    "pregame_warmup", "tipoff", "timeout", "break", "period_end", "game_end",
    "stepback_three", "running_bank", "outlet_break",
]
GALLERY_OUTCOMES = list(OUTCOMES.keys())
ALL_CLIPS = GALLERY_STARTS + GALLERY_OUTCOMES

# Primary moment type and concise description for out/scenario_gallery/README.md
TABLE: dict[str, tuple[str, str]] = {
    "halfcourt": ("catch", "Two passes move the ball against a set half-court defense."),
    "jump_ball": ("tip", "The centers contest the toss and a teammate recovers the tip."),
    "inbound": ("catch", "The inbounder bounce-passes from the sideline to a teammate on the floor."),
    "transition": ("made", "The fast break reaches the basket and finishes with a layup."),
    "free_throw": ("made", "The shooter sets at the line, releases and scores one point."),
    "pregame_warmup": ("shot", "A warmup shot comes off the glass, followed by a rebound and pass."),
    "tipoff": ("tip", "Players walk to center court. The official tosses the ball, a jumper tips it and a teammate takes possession."),
    "timeout": ("timeout", "Play stops and the teams head toward the sideline."),
    "break": ("break", "Players gather at the sideline during halftime."),
    "period_end": ("period_end", "The clock reaches zero, play stops and the players turn toward the benches."),
    "game_end": ("game_end", "The final whistle ends the possession. Players meet for postgame handshakes."),
    "stepback_three": ("made", "The shooter steps back, releases from beyond the arc and scores three."),
    "running_bank": ("backboard_hit", "A running floater banks off the glass and drops through."),
    "outlet_break": ("catch", "A long outlet reaches the receiver, who finishes with a made jumper."),
    "make_jumper": ("made", "The shooter catches a pass and makes a two-point jumper."),
    "miss_jumper": ("missed", "A contested two-point jumper comes off the glass and misses."),
    "make_three": ("made", "A three-point jumper drops through."),
    "miss_three": ("missed", "The long jumper hits the rim and comes back into play."),
    "make_layup": ("made", "The shooter finishes a driving layup."),
    "miss_layup": ("missed", "The layup misses and the offense rebounds the ball."),
    "dunk": ("made", "The finisher rises and puts the ball down through the rim."),
    "make_floater": ("made", "The runner goes high off the glass and in."),
    "miss_floater": ("missed", "The floater comes off the rim."),
    "make_hook": ("made", "A one-handed hook drops through."),
    "block": ("block", "The defender meets the released jumper and redirects the ball."),
    "steal_pass": ("steal", "A defender intercepts the pass and starts the other way."),
    "steal_dribble": ("steal", "A defender pokes the dribble loose and the defense recovers it."),
    "deflection": ("deflection", "A defender tips a pass away from its intended receiver."),
    "tov_bad_pass_oob": ("out_of_bounds", "The pass crosses the sideline without a catch."),
    "tov_travel": ("violation", "The ball handler continues stepping with the ball held and play stops."),
    "tov_charge": ("foul", "The ball handler drives into the defender and is called for an offensive foul."),
    "tov_step_out": ("turnover", "The dribbler steps over the sideline while still controlling the ball."),
    "foul_shooting": ("foul", "A defender contests the release. The shooter misses and the official signals a foul."),
    "foul_reach": ("foul", "The defender reaches across the ball handler and play stops."),
    "and_one": ("and_one", "The shooter scores through a shooting foul, then makes the awarded free throw."),
    "putback": ("putback_attempt", "A missed jumper leads to an offensive rebound and a made second-chance layup."),
    "alley_oop": ("made", "The cutter catches the lob in the air and finishes with a dunk."),
}

SEQS: dict[str, list[str]] = {
    "halfcourt": ["pass", "catch", "pass", "catch"],
    "jump_ball": ["jump_ball", "tip", "recovery"],
    "inbound": ["inbound", "pass", "floor_bounce", "catch"],
    "transition": ["fast_break", "shot", "made"],
    "free_throw": ["free_throw_setup", "shot", "made"],
    "pregame_warmup": ["warmup", "shot", "backboard_hit", "rebound", "pass", "catch"],
    "tipoff": ["period_start", "jump_ball", "tip", "recovery"],
    "timeout": ["timeout", "referee_signal"],
    "break": ["break"],
    "period_end": ["whistle", "period_end"],
    "game_end": ["game_end", "handshake"],
    "stepback_three": ["stepback", "shot", "made"],
    "running_bank": ["drive", "shot", "backboard_hit", "made"],
    "outlet_break": ["pass", "catch", "shot", "made"],
    "make_jumper": ["pass", "catch", "shot", "made"],
    "miss_jumper": ["shot", "backboard_hit", "missed", "rebound"],
    "make_three": ["shot", "made"],
    "miss_three": ["shot", "rim_hit", "missed", "rebound"],
    "make_layup": ["shot", "made"],
    "miss_layup": ["shot", "missed", "rebound"],
    "dunk": ["shot", "made"],
    "make_floater": ["shot", "backboard_hit", "made"],
    "miss_floater": ["shot", "rim_hit", "missed", "rebound"],
    "make_hook": ["shot", "made"],
    "block": ["shot_start", "shot", "block"],
    "steal_pass": ["pass", "steal", "dribble_start"],
    "steal_dribble": ["deflection", "recovery", "steal"],
    "deflection": ["pass", "deflection"],
    "tov_bad_pass_oob": ["pass", "out_of_bounds", "turnover"],
    "tov_travel": ["whistle", "violation", "turnover", "referee_signal"],
    "tov_charge": ["drive", "foul", "turnover", "referee_signal"],
    "tov_step_out": ["whistle", "turnover", "referee_signal"],
    "foul_shooting": ["shot", "foul", "referee_signal", "missed"],
    "foul_reach": ["whistle", "foul", "referee_signal"],
    "and_one": ["shot", "foul", "made", "and_one", "free_throw", "made"],
    "putback": ["shot", "missed", "rebound", "putback_attempt", "shot", "made"],
    "alley_oop": ["pass", "catch", "shot", "made"],
}

# Environment assignment across all 37 clips (arena / gym / outdoor)
CLIP_ENV: dict[str, str] = {
    "halfcourt": "arena",
    "jump_ball": "arena",
    "inbound": "gym",
    "transition": "gym",
    "free_throw": "arena",
    "pregame_warmup": "arena",
    "tipoff": "arena",
    "timeout": "arena",
    "break": "gym",
    "period_end": "arena",
    "game_end": "arena",
    "stepback_three": "outdoor",
    "running_bank": "arena",
    "outlet_break": "arena",
    "make_jumper": "gym",
    "miss_jumper": "arena",
    "make_three": "arena",
    "miss_three": "outdoor",
    "make_layup": "outdoor",
    "miss_layup": "gym",
    "dunk": "outdoor",
    "make_floater": "gym",
    "miss_floater": "gym",
    "make_hook": "outdoor",
    "block": "arena",
    "steal_pass": "gym",
    "steal_dribble": "gym",
    "deflection": "arena",
    "tov_bad_pass_oob": "gym",
    "tov_travel": "arena",
    "tov_charge": "gym",
    "tov_step_out": "gym",
    "foul_shooting": "arena",
    "foul_reach": "gym",
    "and_one": "arena",
    "putback": "gym",
    "alley_oop": "arena",
}

COURTS = ("nba", "nba", "fiba", "ncaa", "wnba")


def clip_spec(name: str, seed: int) -> dict:
    env = CLIP_ENV[name]
    if name in ("tipoff", "timeout", "break", "period_end", "game_end", "free_throw", "and_one"):
        court = "nba"
    else:
        court = COURTS[seed % len(COURTS)]
    start = name if name in GALLERY_STARTS else "halfcourt"
    outcomes = None if name in GALLERY_STARTS else [name]
    durations = {
        "tipoff": 15.0,
        "game_end": 16.0,
        "timeout": 10.0,
        "period_end": 9.5,
        "break": 6.0,
        "pregame_warmup": 9.0,
        "free_throw": 7.5,
        "inbound": 7.5,
        "jump_ball": 7.5,
        "and_one": 14.0,
        "putback": 12.0,
    }
    duration = durations.get(name, 11.0)
    pace = 1.0 if name in ("free_throw", "tipoff", "break", "timeout", "period_end", "game_end") else 1.15
    return dict(
        seed=int(seed),
        duration=duration,
        fps=24.0,
        court=court,
        start=start,
        outcomes=outcomes,
        defense="man",
        camera="broadcast_main",
        environment=env,
        renderer="eevee",
        width=1280,
        height=720,
        samples=4,
        motion_blur=False,
        pace=pace,
        video_only=True,
        required_event=None,
        max_event_attempts=1,
    )


def _board_shape_for_seed(seed: int, env_type: str) -> str:
    from sim2rim.pipeline import sample_board_shape
    return sample_board_shape(seed, env_type)


def _match_subsequence(events: list[dict], seq: list[str]) -> list[dict] | None:
    selected = []
    idx = 0
    for typ in seq:
        found = None
        while idx < len(events):
            ev = events[idx]
            idx += 1
            if ev["type"] == typ:
                found = ev
                break
        if found is None:
            return None
        selected.append(found)
    return selected


def _propose_window(name: str, events: list[dict], frames: list[dict], fps: float) -> tuple[int, int, list[int]] | None:
    n = len(frames)
    cuts = [i for i, f in enumerate(frames) if f["cut"]]

    def cut_before(fr: int) -> int:
        prev = [c for c in cuts if 0 < c <= fr]
        return max(prev) if prev else 0

    def cut_after(fr: int) -> int:
        nxt = [c for c in cuts if c > fr]
        return min(nxt) - 1 if nxt else n - 1

    if name == "break":
        ev_b = next((e for e in events if e["type"] == "break" and e.get("attrs", {}).get("kind") == "halftime"), None)
        if ev_b is None:
            return None
        last = min(cut_after(0), int(round(4.5 * fps)))
        if last < int(3.8 * fps):
            return None
        return 0, last, [0, last // 2, last - 6]

    if name == "tipoff":
        seq = _match_subsequence(events, SEQS[name])
        if seq is None:
            return None
        first = 0
        last = min(cut_after(seq[-1]["frame"]), seq[-1]["frame"] + int(round(1.15 * fps)))
        if last - seq[-1]["frame"] < int(0.65 * fps):
            return None
        return first, last, [e["frame"] for e in seq]

    if name == "pregame_warmup":
        # Find a missed warmup shot off the glass followed by rebound -> pass -> catch
        shots = [e for e in events if e["type"] == "shot"]
        for sh in shots:
            if sh["frame"] > int(round(2.4 * fps)):
                continue
            sub = [e for e in events if e["frame"] >= sh["frame"]]
            tail = _match_subsequence(sub, ["shot", "backboard_hit", "rebound", "pass", "catch"])
            if tail is not None and tail[0]["frame"] == sh["frame"]:
                if any(e["type"] == "made" and sh["frame"] <= e["frame"] <= tail[2]["frame"] for e in sub):
                    continue
                wm = events[0]
                first = 0
                last = min(n - 1, tail[-1]["frame"] + int(round(0.75 * fps)))
                if last - tail[-1]["frame"] >= int(0.45 * fps) and not any(frames[i]["cut"] for i in range(first + 1, last + 1)):
                    return first, last, [wm["frame"]] + [e["frame"] for e in tail]
        return None

    if name == "inbound":
        inb = next((e for e in events if e["type"] == "inbound"), None)
        if inb is None:
            return None
        ps = next((e for e in events if e["type"] == "pass" and e["frame"] >= inb["frame"]), None)
        if ps is None or ps.get("attrs", {}).get("kind") != "bounce":
            return None
        fb = next((e for e in events if e["type"] == "floor_bounce" and ps["frame"] <= e["frame"] <= ps["frame"] + 25), None)
        ct = next((e for e in events if e["type"] == "catch" and e["frame"] >= ps["frame"] and e["player"] == ps["other"]), None)
        if fb is None or ct is None:
            return None
        first = max(0, inb["frame"] - int(round(0.65 * fps)))
        last = min(cut_after(ct["frame"]), ct["frame"] + int(round(1.45 * fps)))
        if last - ct["frame"] < int(0.75 * fps):
            return None
        return first, last, [inb["frame"], ps["frame"], fb["frame"], ct["frame"]]

    if name == "jump_ball":
        seq = _match_subsequence(events, SEQS[name])
        if seq is None:
            return None
        first = max(0, seq[0]["frame"] - int(round(1.1 * fps)))
        last = min(cut_after(seq[-1]["frame"]), seq[-1]["frame"] + int(round(1.25 * fps)))
        if last - seq[-1]["frame"] < int(0.70 * fps):
            return None
        return first, last, [e["frame"] for e in seq]

    if name == "free_throw":
        # Pick a made first free throw starting at free_throw_setup (frame 0) with no cut inside the window
        fts = [e for e in events if e["type"] == "shot" and e.get("attrs", {}).get("kind") == "free_throw"]
        for sh in fts:
            setup = next((e for e in reversed(events) if e["type"] == "free_throw_setup" and e["frame"] <= sh["frame"]), None)
            md = next((e for e in events if e["type"] in ("made", "missed") and e["frame"] > sh["frame"] and e["player"] == sh["player"]), None)
            if setup is None or md is None or md["type"] != "made":
                continue
            first = setup["frame"]
            if any(frames[k]["cut"] for k in range(first + 1, md["frame"] + 1)):
                continue
            last = min(cut_after(md["frame"]), md["frame"] + int(round(1.05 * fps)))
            if sh["frame"] - first >= int(1.0 * fps) and sh["frame"] - first <= int(3.8 * fps) and last - md["frame"] >= int(0.65 * fps):
                return first, last, [setup["frame"], sh["frame"], md["frame"]]
        return None

    if name == "timeout":
        seq = _match_subsequence(events, SEQS[name])
        if seq is None:
            return None
        f_to = seq[0]["frame"]
        first = max(cut_before(f_to), f_to - int(round(1.6 * fps)))
        last = min(cut_after(seq[-1]["frame"]), f_to + int(round(3.6 * fps)))
        if f_to - first < int(1.1 * fps) or last - f_to < int(2.6 * fps):
            return None
        return first, last, [e["frame"] for e in seq]

    if name == "period_end":
        seq = _match_subsequence(events, SEQS[name])
        if seq is None:
            return None
        f_pe = seq[1]["frame"]
        first = max(cut_before(f_pe), f_pe - int(round(1.8 * fps)))
        last = min(cut_after(f_pe), f_pe + int(round(2.8 * fps)))
        if f_pe - first < int(1.2 * fps) or last - f_pe < int(2.0 * fps):
            return None
        return first, last, [e["frame"] for e in seq]

    if name == "game_end":
        ge = next((e for e in events if e["type"] == "game_end"), None)
        hs = [e for e in events if e["type"] == "handshake" and ge is not None and e["frame"] > ge["frame"]]
        if ge is None or len(hs) < 3:
            return None
        first = max(cut_before(ge["frame"]), ge["frame"] - int(round(1.8 * fps)))
        last_hs = hs[-1]["frame"]
        last = min(cut_after(last_hs), last_hs + int(round(1.15 * fps)))
        if ge["frame"] - first < int(1.2 * fps) or last - hs[0]["frame"] < int(0.85 * fps):
            return None
        return first, last, [ge["frame"], hs[0]["frame"]]

    if name == "halfcourt":
        # Find two consecutive completed passes in the same halfcourt possession without cuts
        passes = [e for e in events if e["type"] == "pass"]
        for i in range(len(passes) - 1):
            p1 = passes[i]
            c1 = next((e for e in events if e["type"] == "catch" and e["frame"] > p1["frame"] and e["player"] == p1["other"]), None)
            if c1 is None:
                continue
            p2 = next((e for e in events if e["type"] == "pass" and e["frame"] > c1["frame"] and e["team"] == p1["team"]), None)
            if p2 is None:
                continue
            c2 = next((e for e in events if e["type"] == "catch" and e["frame"] > p2["frame"] and e["player"] == p2["other"]), None)
            if c2 is None:
                continue
            first = max(cut_before(p1["frame"]), p1["frame"] - int(round(0.75 * fps)))
            last = min(cut_after(c2["frame"]), c2["frame"] + int(round(0.95 * fps)))
            if not any(frames[k]["cut"] for k in range(first + 1, last + 1)) and last - c2["frame"] >= int(0.55 * fps):
                return first, last, [p1["frame"], c1["frame"], p2["frame"], c2["frame"]]
        return None

    if name == "and_one":
        ao = next((e for e in events if e["type"] == "and_one"), None)
        if ao is None:
            return None
        pid = ao["player"]
        sh = next((e for e in reversed(events) if e["type"] == "shot" and e["player"] == pid and e["frame"] <= ao["frame"]), None)
        fl = next((e for e in reversed(events) if e["type"] == "foul" and e.get("attrs", {}).get("kind") == "shooting" and e["frame"] <= ao["frame"]), None)
        md1 = next((e for e in reversed(events) if e["type"] == "made" and e["player"] == pid and e["frame"] <= ao["frame"]), None)
        ft = next((e for e in events if e["type"] == "free_throw" and e["player"] == pid and e["frame"] > ao["frame"]), None)
        if sh is None or fl is None or md1 is None or ft is None:
            return None
        md2 = next((e for e in events if e["type"] in ("made", "missed") and e["player"] == pid and e["frame"] > ft["frame"]), None)
        if md2 is None or md2["type"] != "made":
            return None
        first = max(cut_before(sh["frame"]), sh["frame"] - int(round(1.15 * fps)))
        last = min(cut_after(md2["frame"]), md2["frame"] + int(round(0.95 * fps)))
        # Exactly 1 cut (to free_throws) allowed inside [first+1, last]
        if sum(bool(frames[k]["cut"]) for k in range(first + 1, last + 1)) != 1:
            return None
        if last - md2["frame"] < int(0.55 * fps):
            return None
        return first, last, [sh["frame"], fl["frame"], md1["frame"], ao["frame"], ft["frame"], md2["frame"]]

    if name == "putback":
        pa = next((e for e in events if e["type"] == "putback_attempt"), None)
        if pa is None:
            return None
        pid = pa["player"]
        rb = next((e for e in reversed(events) if e["type"] == "rebound" and e["player"] == pid and e["frame"] <= pa["frame"] and e.get("attrs", {}).get("kind") == "offensive"), None)
        if rb is None:
            return None
        ms = next((e for e in reversed(events) if e["type"] == "missed" and e["frame"] <= rb["frame"]), None)
        sh1 = next((e for e in reversed(events) if e["type"] == "shot" and e["frame"] <= (ms["frame"] if ms else rb["frame"])), None)
        sh2 = next((e for e in events if e["type"] == "shot" and e["player"] == pid and e["frame"] >= pa["frame"]), None)
        md2 = next((e for e in events if e["type"] in ("made", "missed") and e["player"] == pid and sh2 is not None and e["frame"] > sh2["frame"]), None)
        if ms is None or sh1 is None or sh2 is None or md2 is None or md2["type"] != "made":
            return None
        sh1_start = next((e["frame"] for e in reversed(events) if e["type"] == "shot_start" and e["frame"] <= sh1["frame"]), sh1["frame"] - 12)
        first = max(cut_before(sh1_start), sh1_start - int(round(0.65 * fps)))
        last = min(cut_after(md2["frame"]), md2["frame"] + int(round(0.95 * fps)))
        if any(frames[k]["cut"] for k in range(first + 1, last + 1)) or last - md2["frame"] < int(0.55 * fps):
            return None
        return first, last, [sh1["frame"], ms["frame"], rb["frame"], pa["frame"], sh2["frame"], md2["frame"]]

    if name == "alley_oop":
        ct = next((e for e in events if e["type"] == "catch" and e.get("attrs", {}).get("kind") == "alley_oop"), None)
        if ct is None:
            return None
        pid = ct["player"]
        ps = next((e for e in reversed(events) if e["type"] == "pass" and e.get("attrs", {}).get("kind") == "lob" and e["frame"] <= ct["frame"]), None)
        sh = next((e for e in events if e["type"] == "shot" and e["player"] == pid and e["frame"] >= ct["frame"]), None)
        md = next((e for e in events if e["type"] == "made" and e["player"] == pid and sh is not None and e["frame"] > sh["frame"]), None)
        if ps is None or sh is None or md is None:
            return None
        if sh.get("attrs", {}).get("kind") != "alley_oop_dunk":
            return None
        # Zero rim or backboard hits between lob release and catch!
        if any(e["type"] in ("rim_hit", "backboard_hit") and ps["frame"] <= e["frame"] <= ct["frame"] for e in events):
            return None
        first = max(cut_before(ps["frame"]), ps["frame"] - int(round(1.05 * fps)))
        last = min(cut_after(md["frame"]), md["frame"] + int(round(1.05 * fps)))
        if any(frames[k]["cut"] for k in range(first + 1, last + 1)) or last - md["frame"] < int(0.60 * fps):
            return None
        return first, last, [ps["frame"], ct["frame"], sh["frame"], md["frame"]]

    if name in ("transition", "stepback_three", "running_bank", "outlet_break"):
        seq = _match_subsequence(events, SEQS[name])
        if seq is None:
            return None
        if name == "stepback_three" and seq[-1].get("attrs", {}).get("points") != 3:
            return None
        if name == "running_bank" and seq[1].get("attrs", {}).get("points") != 2:
            return None
        if name == "outlet_break":
            if seq[0].get("attrs", {}).get("kind") != "outlet" or seq[-1].get("attrs", {}).get("points") != 2:
                return None
        first = 0 if name == "outlet_break" else max(cut_before(seq[0]["frame"]), seq[0]["frame"] - int(round(0.95 * fps)))
        last = min(cut_after(seq[-1]["frame"]), seq[-1]["frame"] + int(round(1.05 * fps)))
        if any(frames[k]["cut"] for k in range(first + 1, last + 1)) or last - seq[-1]["frame"] < int(0.60 * fps):
            return None
        return first, last, [e["frame"] for e in seq]

    # Remaining possession outcomes
    label, kind, points = event_selector(name)
    kinds = kind if isinstance(kind, tuple) else (kind,)
    candidates = [
        e for e in events
        if e["type"] == label
        and (kind is None or e.get("attrs", {}).get("kind") in kinds)
        and (points is None or e.get("attrs", {}).get("points") == points)
    ]
    for hit in candidates:
        f_hit = hit["frame"]
        pid = hit["player"]
        c0 = cut_before(f_hit)
        c1 = cut_after(f_hit)
        win_ev = [e for e in events if c0 <= e["frame"] <= c1]
        seq = _match_subsequence(win_ev, SEQS[name])
        if seq is None:
            continue
        # Ensure our matched subsequence actually contains this hit
        if not any(e["frame"] == f_hit and e["type"] == label for e in seq):
            # Try matching around f_hit specifically
            near_ev = [e for e in win_ev if e["frame"] >= max(c0, f_hit - int(3.2 * fps))]
            seq = _match_subsequence(near_ev, SEQS[name])
            if seq is None or not any(e["frame"] == f_hit and e["type"] == label for e in seq):
                continue

        # Outcome-specific physics/narrative checks
        if name == "make_jumper":
            # Catch -> shot -> made by same player, 2 points
            if seq[1]["player"] != seq[2]["player"] or seq[-1].get("attrs", {}).get("points") != 2:
                continue
        elif name == "miss_jumper":
            if seq[0].get("attrs", {}).get("points") != 2:
                continue
        elif name == "make_three":
            if seq[-1].get("attrs", {}).get("points") != 3:
                continue
        elif name == "miss_three":
            if seq[0].get("attrs", {}).get("points") != 3:
                continue
        elif name == "miss_layup":
            if seq[-1].get("attrs", {}).get("kind") != "offensive":
                continue
        elif name == "dunk":
            sh_kind = seq[0].get("attrs", {}).get("kind")
            if sh_kind not in ("dunk", "dunk_onehand"):
                continue
            if float(frames[seq[0]["frame"]]["ball_pos"][2]) < 3.09:
                continue
        elif name == "make_floater":
            if seq[0].get("attrs", {}).get("kind") != "floater" or seq[-1].get("attrs", {}).get("points") != 2:
                continue
        elif name == "miss_floater":
            # Clean rim miss without awkward prior backboard-edge graze
            if any(e["type"] == "backboard_hit" and seq[0]["frame"] <= e["frame"] <= seq[1]["frame"] for e in win_ev):
                continue
        elif name == "steal_dribble":
            if seq[0].get("attrs", {}).get("kind") != "strip" or seq[1]["team"] != seq[2]["team"]:
                continue
        elif name == "deflection":
            if seq[1].get("attrs", {}).get("kind") == "strip":
                continue

        pre_s = 1.25 if name in ("tov_travel", "tov_step_out", "foul_reach", "steal_dribble") else 1.05
        post_s = 1.05
        anchor_first = seq[0]["frame"]
        if name in ("make_three", "miss_jumper", "miss_three", "make_layup", "miss_layup", "dunk", "make_floater", "miss_floater", "make_hook", "foul_shooting"):
            sh_st = next((e["frame"] for e in reversed(win_ev) if e["type"] == "shot_start" and e["frame"] <= seq[0]["frame"]), seq[0]["frame"] - 10)
            anchor_first = sh_st
        first = max(c0, anchor_first - int(round(pre_s * fps)))
        if c0 > 0 and first <= c0 + 1:
            first = c0 + 2
        last = min(c1, seq[-1]["frame"] + int(round(post_s * fps)))
        if last - seq[-1]["frame"] < int(0.55 * fps):
            continue
        if anchor_first - first < int(0.45 * fps):
            continue
        if any(frames[k]["cut"] for k in range(first + 1, last + 1)):
            continue
        return first, last, [e["frame"] for e in seq]
    return None


def _steer_phase_camera(name: str, court, frames_slice: list[dict], events_slice: list[dict], cam: dict, width: int, height: int, fps: float):
    """For dead-ball/phase clips where action moves away from the ball (break, timeout, period_end, game_end, pregame_warmup),
    smoothly steer look-at and focal length from the EXISTING broadcast camera rig (preserving cam_pos 100%)."""
    if name not in ("break", "timeout", "period_end", "game_end", "pregame_warmup"):
        return
    dt = 1.0 / fps
    pos0 = cam["pos"][0].copy()
    sp_t = None
    sp_f = None
    f_whistle = next((e["frame"] for e in events_slice if e["type"] in ("timeout", "period_end", "game_end", "break")), 0)

    for i, fr in enumerate(frames_slice):
        P = np.asarray(fr["pos"], float)[:10]
        bp = np.asarray(fr["ball_pos"], float)
        if name == "pregame_warmup":
            # Frame the 5 warmup shooters and their basket cleanly without pulling in idle players at the other end
            side_x = -1.0 if float(bp[0]) < 0 else 1.0
            rim_xy = np.array([court.basket_x(int(side_x)), 0.0])
            d_rim = np.linalg.norm(P - rim_xy, axis=1)
            pts_xy = np.vstack([P[np.argsort(d_rim)[:5]], rim_xy[None]])
            cen_s = pts_xy.mean(0)
            tgt = np.array([0.55 * cen_s[0] + 0.45 * rim_xy[0], 0.65 * cen_s[1], 1.45])
            pad = 1.38
        elif name == "break":
            pts_xy = P
            tgt = np.array([float(P[:, 0].mean()) * 0.5, float(P[:, 1].mean()) * 0.75, 1.15])
            pad = 1.22
        elif i < f_whistle:
            d = np.linalg.norm(P - bp[:2], axis=1)
            w = np.exp(-d / 6.0)
            cen = (P * w[:, None]).sum(0) / w.sum()
            tgt = np.array([0.6 * bp[0] + 0.4 * cen[0], 0.6 * bp[1] + 0.4 * cen[1], 1.1])
            pts_xy = P[np.argsort(d)[:7]]
            pad = 1.32
        else:
            alpha = min(1.0, (i - f_whistle) / (1.8 * fps))
            cen_all = P.mean(0)
            d = np.linalg.norm(P - bp[:2], axis=1)
            w = np.exp(-d / 6.0)
            cen_b = (P * w[:, None]).sum(0) / w.sum()
            live_tgt = np.array([0.6 * bp[0] + 0.4 * cen_b[0], 0.6 * bp[1] + 0.4 * cen_b[1], 1.1])
            phase_tgt = np.array([cen_all[0] * (0.35 if name == "game_end" else 0.6), cen_all[1] * (0.35 if name == "game_end" else 0.75), 1.1])
            tgt = (1.0 - alpha) * live_tgt + alpha * phase_tgt
            pts_xy = P
            pad = 1.25

        if sp_t is None:
            sp_t = Spring(tgt, 1.8)
        foc = sp_t(tgt, dt)
        r, u, fw = look_rotation(pos0, foc)
        pts = np.concatenate([np.c_[pts_xy, np.zeros(len(pts_xy))], np.c_[pts_xy, np.full(len(pts_xy), 2.1)], foc[None]])
        if i <= f_whistle + int(0.5 * fps) and name != "break":
            pts = np.vstack([pts, bp[None]])
        rel = pts - pos0
        z = rel @ fw
        ok = z > 1.0
        tan_x = max(float(np.max(np.abs(rel[ok] @ r) / z[ok])) * pad, 1e-3)
        tan_y = max(float(np.max(np.abs(rel[ok] @ u) / z[ok])) * pad, 1e-3)
        need = max(tan_x, tan_y * (width / height))
        fmm = float(np.clip(36.0 / (2.0 * need), 22.0, 95.0))
        if sp_f is None:
            sp_f = Spring(np.array([fmm]), 1.2)
        fmm = float(sp_f(np.array([fmm]), dt)[0])
        R, t_vec = opencv_extrinsics(pos0, r, u, fw)
        cam["K"][i] = intrinsics(fmm, 36.0, width, height)
        cam["R"][i] = R
        cam["t"][i] = t_vec
        cam["pos"][i] = pos0
        cam["R_blender"][i] = np.stack([r, u, -fw], 1)
        cam["f_mm"][i] = fmm


def _validate_candidate(name: str, cfg: dict, res: dict, first: int, last: int, p_frames: list[int]) -> tuple[bool, str]:
    g = res["game"]
    c = g.c
    frames = res["frames"]
    events = res["events"]
    fps = cfg["fps"]
    L, W = c.half_length, c.half_width

    # 1) Camera simulation (exact match to pipeline.prepare_clip)
    rng = np.random.default_rng(cfg["seed"])
    # Consume court & defense draws if cfg had None (ours are explicit strings, so zero draws!)
    cut_frames = [i for i, f in enumerate(frames) if f["cut"]]
    op = CameraOperator(c, rng, kind="broadcast_main", width=cfg["width"], height=cfg["height"], fps=fps)
    cam = camera_arrays(op.track(frames, cut_frames=cut_frames, events=events), cfg["width"], cfg["height"])

    # Comfortable broadcast camera elevation and distance
    cam_slice_pos = cam["pos"][first : last + 1]
    if np.any(cam_slice_pos[:, 2] < 7.0) or np.any(cam_slice_pos[:, 2] > 11.8):
        return False, "cam_z_out_of_sweet_spot"
    if np.any(cam_slice_pos[:, 1] > -(W + 10.0)) or np.any(cam_slice_pos[:, 1] < -(W + 20.5)):
        return False, "cam_y_out_of_sweet_spot"

    # Apply phase camera steering on slice copy to verify framing
    ev_slice = [dict(e, frame=e["frame"] - first) for e in events if first <= e["frame"] <= last]
    cam_s = {k: (v[first : last + 1].copy() if isinstance(v, np.ndarray) else v[first : last + 1]) for k, v in cam.items()}
    _steer_phase_camera(name, c, frames[first : last + 1], ev_slice, cam_s, cfg["width"], cfg["height"], fps)

    # 2) Physics, spacing, OOB, and referee checks across [first, last]
    allow_oob_names = {"inbound", "outlet_break", "tov_step_out", "pregame_warmup", "tipoff", "timeout", "break", "period_end", "game_end", "and_one"}
    for idx in range(first, last + 1):
        fr = frames[idx]
        P = fr["pos"]
        # Pelvis separation check among players (no torso/neck clipping)
        pl_pos = P[:10]
        diff = pl_pos[:, None, :] - pl_pos[None, :, :]
        dist = np.linalg.norm(diff, axis=-1) + np.eye(10) * 9.0
        min_sep = float(dist.min())
        sep_floor = 0.56 if name == "tov_charge" else 0.64
        if min_sep < sep_floor:
            return False, f"pelvis_overlap_{min_sep:.2f}"

        # Off-ball out-of-bounds check during live play
        if name not in allow_oob_names and not fr["dead"]:
            if np.any(np.abs(pl_pos[:, 0]) > L + 0.12) or np.any(np.abs(pl_pos[:, 1]) > W + 0.12):
                return False, "live_player_oob"

        # Referee lane intrusion check (never inside the painted lane during live play or FT)
        if name not in ("jump_ball", "tipoff", "pregame_warmup", "timeout", "break", "period_end", "game_end") and len(P) > 10:
            for r_xy in P[10:]:
                if abs(r_xy[0]) > L - 5.6 and abs(r_xy[0]) < L - 0.1 and abs(r_xy[1]) < 2.3:
                    return False, "ref_in_paint"

    # 3) Scenario-specific geometric assertions (matching publish/README requirements)
    ev_in = [e for e in events if first <= e["frame"] <= last]
    seq = _match_subsequence(ev_in, SEQS[name])
    if seq is None:
        return False, "missing_seq_in_slice"

    prim_type, _ = TABLE[name]
    prim_ev = next((e for e in seq if e["type"] == prim_type), None)
    if prim_ev is None:
        return False, "missing_primary_event"

    if name == "inbound":
        inb_ev, pass_ev, fb_ev, _ = seq
        if abs(inb_ev["xy"][1]) <= W:
            return False, "inbound_not_sideline"
        if not c.in_bounds(fb_ev["xy"], margin=0.25):
            return False, "bounce_not_in_bounds"
    elif name == "tov_step_out":
        tov_ev = seq[1]
        if abs(frames[tov_ev["frame"]]["pos"][tov_ev["player"], 1]) <= W:
            return False, "step_out_not_over_sideline"
    elif name == "tov_bad_pass_oob":
        oob_ev = seq[1]
        bp = frames[oob_ev["frame"]]["ball_pos"]
        if abs(bp[1]) <= W or abs(bp[0]) > L - 0.8:
            return False, "bad_pass_not_sideline"
    elif name == "tov_travel":
        viol_ev = seq[1]
        kf = viol_ev["frame"]
        idx = kf
        while idx > first and frames[idx - 1]["ball_state"] == "held" and frames[idx - 1]["ball_holder"] == viol_ev["player"]:
            idx -= 1
        if np.linalg.norm(frames[idx]["pos"][viol_ev["player"]] - frames[kf]["pos"][viol_ev["player"]]) <= 1.18:
            return False, "travel_distance_short"
    elif name == "tov_charge":
        foul_ev = seq[1]
        d_contact = np.linalg.norm(frames[foul_ev["frame"]]["pos"][foul_ev["player"]] - frames[foul_ev["frame"]]["pos"][foul_ev["other"]])
        if d_contact > 0.92:
            return False, "charge_gap_wide"
        if not any("charge_fall" in frames[k]["action"] for k in range(foul_ev["frame"], min(last + 1, foul_ev["frame"] + 20))):
            return False, "no_charge_fall"
    elif name == "foul_reach":
        foul_ev = seq[1]
        d_contact = np.linalg.norm(frames[foul_ev["frame"]]["pos"][foul_ev["player"]] - frames[foul_ev["frame"]]["pos"][foul_ev["other"]])
        if d_contact > 1.38:
            return False, "reach_gap_wide"
    elif name == "period_end":
        disp = display_timeline(c, cfg["start"], frames, events, fps)
        if disp[prim_ev["frame"]]["clock"] != "0:00":
            return False, "period_end_clock_nonzero"
    elif name == "game_end":
        hs_frame = seq[-1]["frame"]
        if frames[hs_frame]["ball_holder"] >= 0 and frames[hs_frame]["ball_holder"] < 10:
            return False, "player_holding_ball_at_handshake"

    # 4) Verify 2D framing at every representative moment in `seq`
    for ev in seq:
        kf = ev["frame"] - first
        if name == "break":
            pt3 = frames[ev["frame"]]["joints"][7, J["chest"]]
        elif name == "game_end" and ev["type"] == "handshake":
            pt3 = frames[ev["frame"]]["joints"][ev["player"], J["chest"]]
        else:
            pt3 = frames[ev["frame"]]["ball_pos"]
        uv, depth = project(cam_s["K"][kf], cam_s["R"][kf], cam_s["t"][kf], pt3)
        mx, my = (30, 22) if ev["type"] in ("out_of_bounds", "turnover") else (90, 65)
        if depth[0] <= 1.0 or not (mx <= uv[0, 0] <= cfg["width"] - mx and my <= uv[0, 1] <= cfg["height"] - my):
            return False, f"poor_2d_framing_at_{ev['type']}"

    return True, "ok"


def search_one_clip(args_tuple: tuple[int, str]) -> tuple[str, dict]:
    clip_idx, name = args_tuple
    base_seed = 200 + clip_idx * 97
    reasons: dict[str, int] = {}
    for attempt in range(180):
        seed = base_seed + attempt
        cfg = clip_spec(name, seed)
        board_shape = _board_shape_for_seed(seed, cfg["environment"])
        try:
            res = simulate(
                duration=cfg["duration"],
                fps=cfg["fps"],
                seed=cfg["seed"],
                court=cfg["court"],
                start=cfg["start"],
                outcomes=cfg["outcomes"],
                defense=cfg["defense"],
                pace=cfg["pace"],
                board_shape=board_shape,
                environment=cfg["environment"],
                required_event=None,
                max_event_attempts=1,
            )
        except Exception as exc:  # noqa: BLE001
            reasons[f"sim_err:{type(exc).__name__}"] = reasons.get(f"sim_err:{type(exc).__name__}", 0) + 1
            continue

        win = _propose_window(name, res["events"], res["frames"], cfg["fps"])
        if win is None:
            reasons["no_window"] = reasons.get("no_window", 0) + 1
            continue
        first, last, p_frames = win
        ok, why = _validate_candidate(name, cfg, res, first, last, p_frames)
        if not ok:
            reasons[why] = reasons.get(why, 0) + 1
            continue
        return name, dict(
            name=name,
            cfg=cfg,
            first=int(first),
            last=int(last),
            p_frames=[int(x) for x in p_frames],
            attempts=attempt + 1,
        )
    raise RuntimeError(f"Failed to find valid candidate for {name!r} after 180 seeds; reasons={reasons}")


def run_search(only: list[str] | None = None, force: bool = False) -> dict[str, dict]:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    existing = json.loads(MANIFEST_PATH.read_text()) if MANIFEST_PATH.exists() else {}
    raw_names = only or ALL_CLIPS
    targets = [(ALL_CLIPS.index(n), n) for n in raw_names if force or n not in existing]
    if not targets:
        print(f"[search] all {len(raw_names)} requested clip(s) already in {MANIFEST_PATH}", flush=True)
        return existing
    t0 = time.time()
    print(f"[search] searching {len(targets)} clip(s) across 8 CPU workers...", flush=True)
    with ProcessPoolExecutor(max_workers=min(8, max(1, len(targets)))) as pool:
        futs = {pool.submit(search_one_clip, item): item[1] for item in targets}
        for fut in as_completed(futs):
            nm = futs[fut]
            name, entry = fut.result()
            existing[name] = entry
            MANIFEST_PATH.write_text(json.dumps({n: existing[n] for n in ALL_CLIPS if n in existing}, indent=2))
            dur = (entry["last"] - entry["first"] + 1) / entry["cfg"]["fps"]
            print(
                f"  [ok] {name:<18s} seed={entry['cfg']['seed']:<5d} env={entry['cfg']['environment']:<7s} "
                f"court={entry['cfg']['court']:<4s} slice=[{entry['first']}, {entry['last']}] ({dur:.2f}s, {entry['attempts']} tries)",
                flush=True,
            )
    ordered = {n: existing[n] for n in ALL_CLIPS if n in existing}
    MANIFEST_PATH.write_text(json.dumps(ordered, indent=2))
    print(f"[search] wrote {len(ordered)} plans to {MANIFEST_PATH} in {time.time() - t0:.1f}s", flush=True)
    return ordered


def _slice_scene_and_gt(name: str, prep_dir: Path, edit_dir: Path, first: int, last: int):
    from sim2rim.clip import slice_clip

    def _hook(scene, gt, events, count, fps):
        if name not in ("break", "timeout", "period_end", "game_end", "pregame_warmup"):
            return
        c = get_court(scene["court"])
        fr_tmp = [dict(pos=gt["pos"][i], ball_pos=gt["ball_pos"][i]) for i in range(count)]
        cam_tmp = dict(K=gt["cam_K"], R=gt["cam_R"], t=gt["cam_t"],
                       pos=gt["cam_pos"], R_blender=gt["cam_R_blender"], f_mm=gt["cam_f"])
        _steer_phase_camera(name, c, fr_tmp, events, cam_tmp, int(scene["width"]), int(scene["height"]), fps)

    slice_clip(prep_dir, edit_dir, first, last, camera_hook=_hook)


def run_render(only: list[str] | None = None, force: bool = False,
               gpus: str | None = None, workers: int | None = None):
    from sim2rim.backends.local import parse_gpus
    from sim2rim.export.post import postprocess_frames
    from sim2rim.pipeline import prepare_clip, run_blender

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Missing {MANIFEST_PATH}; run `search` first.")
    manifest = json.loads(MANIFEST_PATH.read_text())
    GALLERY_DIR.mkdir(parents=True, exist_ok=True)
    targets = only or ALL_CLIPS
    gpu_ids = parse_gpus(gpus)
    max_workers = max(1, workers if workers is not None else (len(gpu_ids) or 1))

    def process_one(idx: int, name: str):
        entry = manifest[name]
        cfg_dict = dict(entry["cfg"])
        cfg_dict["blender_cmd"] = None
        cfg = ClipConfig(**cfg_dict)
        first, last = int(entry["first"]), int(entry["last"])
        count = last - first + 1

        clip_work = WORK_DIR / name
        prep_dir = clip_work / "prep"
        edit_dir = clip_work / "edit"
        done_flag = clip_work / "done.ok"
        out_mp4 = GALLERY_DIR / f"{name}.mp4"

        if not force and done_flag.exists() and out_mp4.exists():
            meta = json.loads(done_flag.read_text())
            if meta.get("seed") == cfg_dict["seed"] and meta.get("first") == first and meta.get("last") == last:
                print(f"  [cached] {name}", flush=True)
                return name

        t0 = time.time()
        clip_work.mkdir(parents=True, exist_ok=True)

        # 1) Reuse already rendered & postprocessed frames when present (unless --force)
        have_post = (
            not force
            and (edit_dir / "frames" / ".post.json").exists()
            and len(list((edit_dir / "frames").glob("rgb_*.jpg"))) == count
        )
        if not have_post:
            # Prepare locally (simulate + camera + scene randomization)
            if force or not (prep_dir / "scene.json").exists():
                if prep_dir.exists():
                    shutil.rmtree(prep_dir)
                prepare_clip(cfg, str(prep_dir), progress=lambda *_: None)

            # 2) Slice [first : last + 1] cleanly into edit_dir
            _slice_scene_and_gt(name, prep_dir, edit_dir, first, last)
            (clip_work / "plan.json").write_text(json.dumps([first, last, entry["p_frames"]]))

            # 3) Render RGB in local Blender (EEVEE 1280x720 @ 24fps)
            env = None
            if gpu_ids:
                gpu_id = gpu_ids[idx % len(gpu_ids)]
                env = {
                    "CUDA_VISIBLE_DEVICES": gpu_id,
                    "EGL_VISIBLE_DEVICES": gpu_id,
                    "HIP_VISIBLE_DEVICES": gpu_id,
                    "SIM2RIM_DEVICE": "gpu",
                }
            run_blender(cfg, str(edit_dir), stage="rgb", env=env)

            jpgs = sorted((edit_dir / "frames").glob("rgb_*.jpg"))
            if len(jpgs) != count:
                raise RuntimeError(f"{name}: expected {count} rendered frames, got {len(jpgs)}")

            # 4) Run broadcast post-processing (scorebug, vignette, grain, grade)
            postprocess_frames(str(edit_dir))

        # 5) Encode H.264 MP4 into out/scenario_gallery/<name>.mp4
        tmp_mp4 = GALLERY_DIR / f".{name}.tmp.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-framerate", str(int(cfg_dict["fps"])),
                "-start_number", "1",
                "-i", str(edit_dir / "frames" / "rgb_%04d.jpg"),
                "-frames:v", str(count),
                "-c:v", "libx264", "-threads", "3", "-crf", "17",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                "-f", "mp4",
                str(tmp_mp4),
            ],
            check=True,
        )
        os.replace(tmp_mp4, out_mp4)
        done_flag.write_text(json.dumps(dict(seed=cfg_dict["seed"], first=first, last=last)))
        print(f"  [rendered] {name:<18s} {count:3d}f ({count / cfg_dict['fps']:.2f}s) in {time.time() - t0:.1f}s -> {out_mp4.name}", flush=True)
        return name

    t_all = time.time()
    print(f"[render] processing {len(targets)} clip(s) with {max_workers} worker(s)...", flush=True)
    failures = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(process_one, idx, nm): nm for idx, nm in enumerate(targets)}
        for fut in as_completed(futs):
            nm = futs[fut]
            try:
                fut.result()
            except Exception:  # noqa: BLE001
                err = traceback.format_exc()
                print(f"  [ERROR] {nm}:\n{err}", flush=True)
                failures.append((nm, err))
    if failures:
        raise RuntimeError(f"{len(failures)} clip(s) failed to render: {[x[0] for x in failures]}")
    print(f"[render] all {len(targets)} clip(s) rendered & encoded in {time.time() - t_all:.1f}s", flush=True)


def verify_and_publish() -> list[tuple[str, float, float, str]]:
    manifest = json.loads(MANIFEST_PATH.read_text())
    assert set(TABLE) == set(ALL_CLIPS), "TABLE keys mismatch ALL_CLIPS"
    mp4s = {p.stem for p in GALLERY_DIR.glob("*.mp4")}
    missing = set(ALL_CLIPS) - mp4s
    if missing:
        raise RuntimeError(f"Missing MP4s in {GALLERY_DIR}: {sorted(missing)}")

    rows_by_name: dict[str, tuple[float, float, str]] = {}
    for name in ALL_CLIPS:
        edit_dir = WORK_DIR / name / "edit"
        mp4_path = GALLERY_DIR / f"{name}.mp4"
        j = json.loads((edit_dir / "scene.json").read_text())
        with np.load(edit_dir / "gt.npz") as npz:
            g = {k: npz[k] for k in npz.files}

        fps = float(j["fps"])
        count = int(j["n_frames"])
        duration = count / fps

        # Verify ffprobe stream metadata
        probe = json.loads(
            subprocess.check_output(
                [
                    "ffprobe", "-v", "error", "-select_streams", "v:0",
                    "-show_entries", "stream=width,height,nb_frames,r_frame_rate",
                    "-of", "json", str(mp4_path),
                ]
            )
        )["streams"][0]
        assert int(probe["width"]) == 1280 and int(probe["height"]) == 720, (name, probe)
        assert int(probe["nb_frames"]) == count, (name, probe["nb_frames"], count)
        num, den = map(int, probe["r_frame_rate"].split("/"))
        assert abs(num / den - fps) < 1e-6, (name, probe["r_frame_rate"], fps)

        # Verify zero unexpected cuts
        n_cuts = int(np.sum(g["cut"][1:]))
        if name == "and_one":
            assert n_cuts == 1, (name, n_cuts)
        else:
            assert n_cuts == 0, (name, n_cuts)

        # Match event sequence on sliced clip events (0-indexed from clip frame 0!)
        seq = _match_subsequence(j["events"], SEQS[name])
        assert seq is not None, f"{name}: sequence {SEQS[name]} not found in edit/scene.json"

        prim_type, desc = TABLE[name]
        if name == "alley_oop":
            sh_ev = next(e for e in seq if e["type"] == "shot")
            fin_word = "dunk" if "dunk" in sh_ev.get("attrs", {}).get("kind", "") else "layup"
            desc = f"The cutter catches the lob in the air and finishes with a {fin_word}."

        prim_ev = next(e for e in seq if e["type"] == prim_type)
        t_event = prim_ev["frame"] / fps
        assert 0.0 <= t_event <= duration, (name, t_event, duration)
        assert count - 1 - seq[-1]["frame"] >= int(0.45 * fps), (name, seq[-1]["frame"], count)

        if name in ("and_one", "putback", "tipoff", "game_end"):
            extra_spec = {
                "and_one": [("foul", "Foul"), ("free_throw", "Free throw"), ("made", "Free throw scored")],
                "putback": [("missed", "Miss"), ("rebound", "Rebound"), ("made", "Putback scored")],
                "tipoff": [("jump_ball", "Toss"), ("recovery", "Possession secured")],
                "game_end": [("handshake", "Handshake")],
            }[name]
            marks = []
            for ev_type, label in extra_spec:
                moment = next(q for q in reversed(seq) if q["type"] == ev_type)
                tm = moment["frame"] / fps
                assert 0.0 <= tm <= duration, (name, label, tm, duration)
                marks.append(f"{label} at {tm:.2f} s")
            desc = f"{desc} {', '.join(marks)}."

        rows_by_name[name] = (t_event, duration, desc)

    lines = [
        "# Basketball scenario clips",
        "",
        "Each MP4 plays at its original frame rate. Times are in seconds from the start of that clip.",
        "",
    ]
    for title, group in (("Game starts and phases", GALLERY_STARTS), ("Possession outcomes", GALLERY_OUTCOMES)):
        lines.extend([f"## {title}", "", "| Clip | Event | Length | What to watch |", "| --- | ---: | ---: | --- |"])
        for nm in group:
            t_ev, dur, desc = rows_by_name[nm]
            lines.append(f"| [{nm}]({nm}.mp4) | {t_ev:.2f} s | {dur:.2f} s | {desc} |")
        lines.append("")

    readme_path = GALLERY_DIR / "README.md"
    readme_path.write_text("\n".join(lines))
    print(f"[publish] verified all {len(ALL_CLIPS)} MP4s and updated {readme_path}", flush=True)
    return [(nm, *rows_by_name[nm]) for nm in ALL_CLIPS]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["search", "render", "publish", "all"])
    ap.add_argument("--clips", nargs="*", help="optional subset of clip names")
    ap.add_argument("--force", action="store_true", help="re-render even if cached done.ok exists")
    ap.add_argument("--gpus", default=None, help="local GPU IDs (`auto` or comma list like `0,1`)")
    ap.add_argument("--workers", type=int, default=None, help="parallel render workers (default: GPU count or 1)")
    args = ap.parse_args()

    if args.stage in ("search", "all"):
        run_search(args.clips, force=args.force)
    if args.stage in ("render", "all"):
        run_render(args.clips, force=args.force, gpus=args.gpus, workers=args.workers)
    if args.stage in ("publish", "all"):
        verify_and_publish()


if __name__ == "__main__":
    main()
