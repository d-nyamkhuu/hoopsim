"""Game-phase scenarios beyond live play: pregame, breaks, period/game end, and showcases."""
from __future__ import annotations

import math

import numpy as np

from .events import OFFICIATING_STARTS, SHOWCASES
from .game import _u, ang as _ang
from .tactics import step_chance

PHASE_STARTS = ["pregame_warmup", "tipoff", "timeout", "break", "period_end", "game_end"]
TACTICAL_STARTS = {"pnr": "pnr", "dho": "dho", "pindown": "pindown", "horns_split": "horns",
                   "post_iso": "post_iso", "drive_kick": "drive_kick", "zone_offense": "drive_kick", "fullcourt_press": "pnr"}
SCENARIO_STARTS = [*PHASE_STARTS, *OFFICIATING_STARTS, *SHOWCASES, *TACTICAL_STARTS]
REST = ["idle", "idle", "idle", "hands_on_knees", "clap"]

bench_x = lambda g, team: -1.0 if team == 0 else 1.0


def _with_bg(gen, tick_fn):
    for _ in gen:
        tick_fn()
        yield


def _wait_bg(g, sec, tick_fn):
    t_end = g.t + sec
    while g.t < t_end:
        tick_fn()
        yield


def huddle_spots(g, team, r=1.05):
    W, cen, a0 = g.c.half_width, np.array([bench_x(g, team) * 6.0, g.c.half_width + 0.35]), g.rng.uniform(0, 6.28)
    return cen, [np.array([cen[0] + r * math.cos(a0 + k * 2 * math.pi / 5), min(cen[1] + r * math.sin(a0 + k * 2 * math.pi / 5), W + 1.15)]) for k in range(5)]


def _dead(g, phase):
    g.phase, g.dead_ball, g.ball.live, g.oob_check = phase, True, False, False


def _walk(g, p, spot, speed, face=None):
    if p.act.name in ("hands_on_knees", "clap", "celebrate", "fist_pump"):
        p.set_action("idle", g.t, lock=False)
    g.move(p, spot, speed, face=face)


def _drop_dead_ball(g, h, vel):
    yield from g.gather(h, "hold")
    g.ball.state, g.ball.holder, g.ball.st.vel = g.ball.LOOSE, None, vel
    h.set_action("idle", g.t, lock=False)


def refs_to_table(g, teleport=False):
    W = g.c.half_width
    spots = [np.array([0.0, W - 0.6]), np.array([-1.6, W - 0.9]), np.array([1.5, W - 1.0])]
    g.place_refs_at(spots, face=np.zeros(2), speed=1.0 if teleport else 1.6, teleport=teleport)
    if teleport:
        for r in g.refs:
            r.set_action("idle", g.t, lock=False)
    return spots


def to_benches(g, speed=(1.5, 2.4), teleport=False):
    rng, cens = g.rng, []
    for team in (0, 1):
        cen, spots = huddle_spots(g, team)
        cens.append(cen)
        for p, s in zip(g.team(team), spots):
            if teleport:
                g.setup_person(p, s + rng.normal(0, 0.12, 2), face=cen, speed=1.0, action=str(rng.choice(REST)))
            else:
                _walk(g, p, s, float(rng.uniform(*speed)))
                p._huddle = (s, cen)
    return cens


def settle_huddles(g, sec):
    rng, t_end, nxt = g.rng, g.t + sec, {}
    while g.t < t_end:
        tend_ball(g)
        for p in g.players:
            if (h := getattr(p, "_huddle", None)) is not None and np.linalg.norm(p.pos - h[0]) < 0.45:
                g.move(p, h[0], 1.0, face=h[1])
                p._huddle, nxt[p.pid] = None, g.t
            if (p.pid in nxt and g.t >= nxt[p.pid] and not p.act_locked and g.holder() is not p
                    and g.dist(p.pos, p.target) < 0.45 and np.linalg.norm(p.vel) <= 0.35):
                p.set_action(str(rng.choice(REST)), g.t, lock=False)
                nxt[p.pid] = g.t + rng.uniform(1.5, 5.0)
        yield


def _benches_and_settle(g, speed, sec):
    to_benches(g, speed=speed)
    refs_to_table(g)
    yield from settle_huddles(g, sec)


def ball_to_ref(g):
    if not g.refs:
        return None
    r = min(g.refs, key=lambda q: np.linalg.norm(q.pos - g.ball.st.pos[:2]))
    g.give_hold(r)
    return r


def tend_ball(g):
    if g.holder() is not None or not g.refs:
        return
    bp = g.ball.st.pos
    r = min(g.refs, key=lambda q: np.linalg.norm(q.pos - bp[:2]))
    d = float(np.linalg.norm(r.pos - bp[:2]))
    if (t_pick := getattr(r, "_pick_t", None)) is not None:
        if g.t >= t_pick:
            r._pick_t = None
            if d < 1.1:
                g.give_hold(r)
                g.move(r, r.pos.copy(), 1.0, face=np.zeros(2))
        return
    lim = np.array([g.phys.wall_x - 0.65, g.phys.wall_y - 0.65])
    if g.gym_apron:
        lim = np.minimum(lim, np.array([g.c.half_length + 1.65, g.c.half_width + 0.95]))
    target = np.clip(bp[:2], -lim, lim)
    g.move(r, target, 3.2 if d > 2 else 1.6, face=bp[:2])
    if np.linalg.norm(r.pos - target) < (0.75 if g.gym_apron else 0.65) and float(np.linalg.norm(g.ball.st.vel)) < 2.5 and bp[2] < 0.6:
        r.set_action("pickup", g.t, aim=bp.copy())
        r._pick_t = g.t + 0.30


# ----------------------------------------------------------------------------- scenarios
def pregame_warmup(g):
    rng, L, W = g.rng, g.c.half_length, g.c.half_width
    g.phase, shooters, g.oob_check = "pregame", int(rng.integers(2)), False
    g.possession, s, basket = shooters, g.side(shooters), g.basket_xy(shooters)
    arc = [basket + np.array([-s * r * math.cos(a), r * math.sin(a)]) for a, r in zip(np.radians([-70, -35, 0, 35, 70]), rng.uniform(4.5, 7.4, 5))]
    for p, sp in zip(g.team(shooters), arc):
        g.setup_person(p, sp + rng.normal(0, 0.3, 2), face=basket, action="idle")
        g.release(p)
    others = g.team(1 - shooters)
    for p in others:
        home = np.array([-s * rng.uniform(2.0, L - 2.0), rng.uniform(-W + 1.5, W - 1.5)])
        g.setup_person(p, home, face=home + rng.normal(0, 1, 2), speed=1.0, action=str(rng.choice(REST)))
    refs_to_table(g, teleport=True)
    g.event("warmup", shooters, None, xy=basket)
    g.give_hold(g.team(shooters)[int(rng.integers(5))])
    nxt = {p.pid: g.t + rng.uniform(0.5, 4) for p in others}

    def idle_team():
        for p in others:
            if g.t >= nxt[p.pid]:
                if rng.random() < 0.6:
                    _walk(g, p, np.array([-s * rng.uniform(1.5, L - 1.5), rng.uniform(-W + 1.2, W - 1.2)]), float(rng.choice([1.4, 2.6, 3.6])))
                else:
                    g.move(p, p.pos, 1.0)
                    if not p.act_locked and np.linalg.norm(p.vel) <= 0.35:
                        p.set_action(str(rng.choice(REST)), g.t, lock=False)
                nxt[p.pid] = g.t + rng.uniform(2.0, 6.0)

    while True:
        for p in g.team(shooters):
            g.move(p, p.pos, 1.0, face=basket)
        yield from _wait_bg(g, rng.uniform(0.4, 1.2), idle_team)
        if (h := g.holder()) is None or h.kind != "player":
            yield from _with_bg(g.chase_loose_ball(prefer_team=shooters, timeout=6.0, kind="recovery", candidates=g.team(shooters)), idle_team)
            if (h := g.holder()) is None or h.kind != "player":
                return
        yield from _with_bg(g.do_shot(h, kind="jump_shot", make=bool(rng.random() < 0.55)), idle_team)
        g.release_all(g.team(shooters))
        yield from _with_bg(g.chase_loose_ball(prefer_team=shooters, timeout=5.0, kind="rebound", candidates=g.team(shooters)), idle_team)
        for _ in range(4):
            if (h := g.holder()) is not None and h.kind == "player":
                break
            yield from _with_bg(g.chase_loose_ball(prefer_team=shooters, timeout=6.0, kind="recovery", candidates=g.team(shooters)), idle_team)
        if (h := g.holder()) is None or h.kind != "player":
            return
        mates = [p for p in g.team(shooters) if p is not h]
        tgt = mates[int(rng.integers(len(mates)))]
        g.move(tgt, arc[int(rng.integers(5))] + rng.normal(0, 0.4, 2), 3.0, face=h.pos)
        yield from _wait_bg(g, rng.uniform(0.6, 1.4), idle_team)
        yield from _with_bg(g.do_pass(h, tgt), idle_team)


def tipoff(g):
    from .plays import jump_ball, jump_ball_positions, play_loop
    rng = g.rng
    _dead(g, "pregame")
    to_benches(g, teleport=True)
    refs_to_table(g, teleport=True)
    ref = g.refs[0] if g.refs else None
    if ref is not None:
        g.give_hold(ref)
    yield from g.wait(rng.uniform(0.4, 1.0))
    g.event("period_start", None, None, xy=(0, 0), period=1)
    tgt = jump_ball_positions(g)
    for p in g.players:
        _walk(g, p, tgt[p.pid], float(rng.uniform(1.6, 2.4)), face=np.zeros(2))
    if ref is not None:
        g.move(ref, np.array([0.0, -1.0]), 1.8, face=np.zeros(2))
    t_end, greeted = g.t + 14.0, set()
    while g.t < t_end:
        left = [p for p in g.players if np.linalg.norm(p.pos - tgt[p.pid]) > 0.5] + (
            [ref] if ref is not None and np.linalg.norm(ref.pos - np.array([0.0, -1.0])) > 0.35 else [])
        for p in g.players:
            if p.pid not in greeted and not p.act_locked and np.linalg.norm(p.vel) <= 0.35:
                for q in g.players:
                    if q.team != p.team and np.linalg.norm(q.pos - p.pos) < 1.2 and rng.random() < step_chance(0.05, g.dt):
                        p.set_action("clap", g.t)
                        greeted.add(p.pid)
                        g.event("handshake", p.team, p.pid, q.pid, xy=p.pos)
                        break
        if not left:
            break
        yield
    for p in g.team(0)[:4] + g.team(1)[:4]:
        p.set_action("ready", g.t, lock=False)
    yield from g.wait(rng.uniform(0.3, 0.8))
    g.phase, g.dead_ball, g.ball.live = None, False, True
    yield from jump_ball(g, place=False)
    yield from play_loop(g, fast=False)


def _live_then(g, sec):
    from .plays import play_loop
    team = int(g.rng.integers(2))
    g.place_halfcourt(team)
    g.give_dribble(g.team(team)[0], opening_return=getattr(g, "warmup", 0))
    t_end = g.t + getattr(g, "warmup", 0.0) + sec
    if g.start in ("period_end", "game_end"):
        g.buzzer_deadline = t_end
    gen = play_loop(g, fast=False, hold=getattr(g, "warmup", 0.0))
    for _ in gen:
        if g.t >= t_end and not any(p.airborne for p in g.players):
            break
        yield
    gen.close()
    for p in g.people:
        g.release(p)
        p.act_locked = False


def _resume_from_break(g, team):
    from .plays import play_loop, sideline_inbound
    g.phase = None
    g.release_all(g.people)
    yield from sideline_inbound(g, team, cut=True)
    yield from play_loop(g, fast=False)


def timeout(g):
    rng = g.rng
    yield from _live_then(g, float(getattr(g, "scenario_t", None) or rng.uniform(1.0, 2.5)))
    team = g.possession
    g.whistle("timeout", team)
    _dead(g, "timeout")
    g.event("timeout", team, None, xy=g.ball.st.pos[:2])
    if g.refs:
        r = g.refs[int(rng.integers(len(g.refs)))]
        r.set_action("ref_whistle", g.t)
        g.event("referee_signal", None, r.pid, xy=r.pos, kind="timeout")
    if (h := g.holder()) is not None and h.kind == "player":
        ref_near = g.nearest(h.pos, g.refs)[0] if g.refs else None
        yield from _drop_dead_ball(g, h, np.r_[_u((ref_near.pos if ref_near is not None else np.zeros(2)) - h.pos) * 1.6, -1.2])
    yield from g.wait(rng.uniform(0.35, 0.7))
    yield from _benches_and_settle(g, (2.5, 3.4), float(rng.uniform(14.0, 24.0)))
    g.event("timeout_end", team, None, xy=(0, 0))
    yield from _resume_from_break(g, team)


def mid_break(g):
    rng = g.rng
    _dead(g, "break")
    to_benches(g, teleport=True)
    refs_to_table(g, teleport=True)
    ball_to_ref(g)
    g.event("break", None, None, xy=(0, 0), kind=str(rng.choice(["timeout", "quarter_break", "halftime"])))
    for p in rng.choice(g.players, int(rng.integers(0, 4)), replace=False):
        cen, spots = huddle_spots(g, p.team)
        p.pos, p.anim.feet = np.array([rng.uniform(-6, 6), rng.uniform(-3, g.c.half_width - 3)]), None
        _walk(g, p, spots[int(rng.integers(5))], float(rng.uniform(1.3, 2.0)))
        p._huddle = (p.target.copy(), cen)
    yield from settle_huddles(g, float(getattr(g, "scenario_t", None) or rng.uniform(10.0, 20.0)))
    team = int(rng.integers(2))
    g.event("period_start", team, None, xy=(0, 0))
    yield from _resume_from_break(g, team)


def period_end(g, final=False):
    rng, kind = g.rng, ("game_end" if final else "period_end")
    yield from _live_then(g, float(getattr(g, "scenario_t", None) or rng.uniform(2.0, 4.0)))
    g.whistle(kind, None, keep_ball_live=True)
    g.phase, g.dead_ball, g.oob_check = kind, True, False
    g.event(kind, None, None, xy=g.ball.st.pos[:2], buzzer=True)
    if (h := g.holder()) is not None and h.kind == "player":
        yield from _drop_dead_ball(g, h, np.r_[h.vel * 0.3, -1.0])
        h = None
    winner = int(rng.integers(2))
    if final:
        for p in g.players:
            g.move(p, p.pos + p.vel * 0.3, 1.5)
            if p is not h:
                if p.team == winner:
                    p.set_action(str(rng.choice(["celebrate", "fist_pump"] + (["clap"] if np.linalg.norm(p.vel) <= 0.35 else []))), g.t + rng.uniform(0, 0.5))
                elif np.linalg.norm(p.vel) <= 0.35:
                    p.set_action(str(rng.choice(["hands_on_knees", "idle", "idle"])), g.t + rng.uniform(0.2, 0.8), lock=False)
        yield from _wait_bg(g, rng.uniform(1.6, 2.4), lambda: tend_ball(g))
        for p in g.team(winner):
            _walk(g, p, np.array([rng.normal(0, 1.2), rng.normal(0, 1.2)]) + g.team(winner)[0].pos * 0.5, 2.6)
        yield from _wait_bg(g, rng.uniform(1.5, 2.5), lambda: tend_ball(g))
        ys = np.linspace(-3.8, 3.8, 5)
        left_team = 0 if float(np.mean([p.pos[0] for p in g.team(0)])) <= float(np.mean([p.pos[0] for p in g.team(1)])) else 1
        col_l, col_r = sorted(g.team(left_team), key=lambda q: q.pos[1]), sorted(g.team(1 - left_team), key=lambda q: q.pos[1])
        for i, (a, b) in enumerate(zip(col_l, col_r)):
            _walk(g, a, np.array([-0.46, ys[i]]), 2.2, face=np.array([0.46, ys[i]]))
            _walk(g, b, np.array([0.46, ys[i]]), 2.2, face=np.array([-0.46, ys[i]]))
        t_end, done = g.t + 9.0, set()
        while g.t < t_end and len(done) < 5:
            for i, (a, b) in enumerate(zip(col_l, col_r)):
                if i not in done and np.linalg.norm(a.pos - b.pos) < 1.25 and max(np.linalg.norm(a.vel), np.linalg.norm(b.vel)) <= 0.35:
                    for p in (a, b):
                        if p is not g.holder():
                            p.set_action("handshake", g.t)
                    g.event("handshake", a.team, a.pid, b.pid, xy=a.pos)
                    done.add(i)
            tend_ball(g)
            yield
        yield from _wait_bg(g, rng.uniform(0.8, 1.4), lambda: tend_ball(g))
    else:
        for p in g.players:
            g.move(p, p.pos + p.vel * 0.3, 1.4)
        yield from _wait_bg(g, rng.uniform(0.6, 1.0), lambda: tend_ball(g))
    yield from _benches_and_settle(g, (2.2, 3.1), 60.0)


def motion_showcase(g, start):
    from .game import PossessionPlan
    from .plays import _resume_after, finish
    off = int(g.rng.integers(2))
    g.place_halfcourt(off)
    rim, side, lane = g.basket_xy(off), g.side(off), float(g.rng.choice((-1, 1)))
    h, outside = g.team(off)[-1 if start == "onehand_dunk" else 0], start in ("pump_fake_drive", "spin_move", "behind_back_drive")
    h.pos = rim + (np.array([-side * 1.2, lane * 4.5]) if start == "reverse_layup" else np.array([-side * (7.8 if outside else 4.0), lane * 2.4]))
    h.yaw = _ang(rim - h.pos)
    g.people[h.mark].pos = h.pos + np.array([side * 1.55, -lane * 0.6])
    g.move(h, h.pos.copy(), 0, face=rim)
    if start == "pump_fake_drive":
        g.give_ball(h)
        h.set_action("triple_threat", g.t, lock=False)
    else:
        g.give_dribble(h)
    yield from g.wait_until_t(getattr(g, "warmup", 0.) + 0.15)
    if start == "pump_fake_drive":
        yield from g.pump_fake(h)
    if start in ("spin_move", "behind_back_drive"):
        g.move(h, rim + np.array([-2.0 * side, lane * 2.0]), 3.5, face=rim)
        yield from g.wait_until(lambda: np.linalg.norm(h.vel) > 1.8, 1.)
        yield from g.dribble_move(h, "spin_move" if start == "spin_move" else "behind_back")
    kind = "finger_roll" if outside else ("dunk_onehand" if start == "onehand_dunk" else start)
    yield from _resume_after(g, (yield from finish(g, h, PossessionPlan(start), kind, True)))


def tactical_showcase(g, start):
    from .game import PossessionPlan
    from .plays import SET_SPOTS, _resume_after, possession, set_pass
    off, play = int(g.rng.integers(2)), TACTICAL_STARTS[start]
    if start == "zone_offense" and g.defense_scheme not in ("zone_23", "zone_32"):
        g.defense_scheme = str(g.tactics_rng.choice(("zone_23", "zone_32")))
    if start == "fullcourt_press":
        g.defense_scheme = "press"
    g.place_halfcourt(off)
    players, defense, spots, rim, L = g.team(off), g.team(1 - off), g.spots(off), g.basket_xy(off), g.c.length
    locs = ([g.to_court(off, u, v) for u, v in ((L - 4, 2.6), (L - 7, -3.8), (L - 10, 4.4), (L - 13, -2.), (L + 0.55, -1.2))]
            if start == "fullcourt_press" else [spots[name] for name in SET_SPOTS[play]])
    for p, d, xy in zip(players, defense, locs):
        p.pos, d.pos = xy.copy(), xy + _u(rim - xy) * 1.55
        p.yaw, d.yaw = _ang(rim - p.pos), _ang(p.pos - d.pos)
        g.move(p, xy, 0., face=rim)
    h = players[0]
    if start == "fullcourt_press":
        big = players[-1]
        g.give_hold(big, lock=True)
        g.event("inbound_setup", off, big.pid, xy=big.pos)
    else:
        g.give_dribble(h, opening_return=g.warmup)
    yield from g.wait_until_t(g.warmup + 0.12, g.warmup + 0.2)
    if start == "fullcourt_press":
        g.event("inbound", off, big.pid, h.pid, xy=big.pos)
        yield from set_pass(g, big, h, "chest")
    plan = g.director.next_plan() if g.director.forced else PossessionPlan({"dho": "make_jumper", "horns": "make_layup", "pnr": "make_layup"}.get(play, "make_three"))
    yield from _resume_after(g, (yield from possession(g, plan, play_type=play, reversal=start == "zone_offense")))


def scenario_script(g):
    s = g.start
    if s in OFFICIATING_STARTS:
        from .plays import officiating_showcase
        yield from officiating_showcase(g, s)
    elif s in TACTICAL_STARTS:
        yield from tactical_showcase(g, s)
    elif s in SHOWCASES:
        yield from motion_showcase(g, s)
    elif fn := {"pregame_warmup": pregame_warmup, "tipoff": tipoff, "timeout": timeout, "break": mid_break,
                "period_end": lambda g_: period_end(g_, False), "game_end": lambda g_: period_end(g_, True)}.get(s):
        yield from fn(g)
