"""Command line interface.

  python -m hoopsim generate --out out/clip1 --seed 1 --duration 8 --quality draft --outcomes make_three,block
  python -m hoopsim dataset  --out datasets/run1 --n 20 --duration 6 --quality preview
  python -m hoopsim bulk     --out datasets/hoops_10h --hours 10 --tasks detect,pose,track --env-mix arena=0.5,gym=0.3,outdoor=0.2
  python -m hoopsim simulate --out out/sim1 --duration 20          (engine only: 3D ground truth, no render)
  python -m hoopsim overlay  out/clip1 | verify | relabel | slice | list
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import sys

from .camera import CAMERA_TYPES
from .export.bulk import ALL_FORMATS, TASKS, BulkSpec, parse_mix, parse_splits, run_bulk
from .pipeline import ClipConfig, ENVIRONMENTS, QUALITY, generate_clip
from .sim.events import EVENT_LABELS, EventNotFound, event_selector
from .sim.game import OUTCOMES
from .sim.plays import PLAY_STARTS
from .sim.scenarios import SCENARIO_STARTS

STARTS = ["halfcourt", "jump_ball", "inbound", "transition", "free_throw", *SCENARIO_STARTS, *PLAY_STARTS]
_CAM_CHOICES = CAMERA_TYPES + ["director"]
_COMMON_ARGS = [
    ("--seed", dict(type=int, default=0)), ("--duration", dict(type=float, default=8.0)),
    ("--fps", dict(type=float, default=30.0)), ("--court", dict(choices=["nba", "wnba", "ncaa", "fiba"])),
    ("--start", dict(choices=STARTS)), ("--outcomes", dict(help="comma list of forced possession outcomes (see `list`)")),
    ("--weights", dict(help='JSON dict of outcome weights, e.g. \'{"block": 0.3}\'')),
    ("--defense", dict(choices=["man", "zone", "zone_23", "zone_32", "press"])),
    ("--camera", dict(choices=_CAM_CHOICES)),
    ("--cameras", dict(type=lambda s: [v.strip() for v in s.split(",")], help="comma-separated synchronized camera views")),
    ("--env", dict(choices=sorted(set(ENVIRONMENTS)))),
    ("--require-event", dict(help="accept only a clip containing this observed event or outcome")),
    ("--max-event-attempts", dict(type=int, default=8, help="maximum simulation candidates per clip")),
    ("--renderer", dict(choices=["cycles", "eevee"], default="cycles", help="RGB render engine")),
    ("--quality", dict(choices=list(QUALITY), default="draft")),
    ("--width", dict(type=int)), ("--height", dict(type=int)), ("--samples", dict(type=int)),
    ("--motion-blur", dict(type=int, choices=[0, 1])),
    ("--lens-distortion", dict(action="store_true")), ("--save-blend", dict(action="store_true")),
    ("--no-overlay", dict(action="store_true")),
    ("--prune-intermediates", dict(action="store_true", help="delete frames_id, assets, and logs after export")),
    ("--drop-frames", dict(action="store_true", help="delete frames/rgb_*.jpg after video.mp4 and labels are written")),
    ("--blender", dict(help="blender command (default: $HOOPSIM_BLENDER or `blender` on PATH)")),
    ("--formats", dict(default=None, help=f"comma list of export formats ({','.join(ALL_FORMATS)})")),
    ("--pace", dict(type=float, default=1.5, help="event density (1.0 ≈ real pace)")),
    ("--gpus", dict(default=None, help="local GPU IDs (`auto` or comma list like `0,1,2,3`)")),
    ("--workers", dict(type=int, default=None, help="local parallel worker processes (default: GPU count or 1)")),
    ("--no-mpfb", dict(action="store_true", help="build bodies without the MPFB extension")),
]
_BULK_ARGS = [
    ("--spec", dict(help="path to a JSON BulkSpec recipe (overridden by explicit CLI flags)")),
    ("--hours", dict(type=float, help="target total video hours across all views (e.g. 10.0)")),
    ("--n", dict(type=int, help="explicit total number of clips")),
    ("--splits", dict(help="explicit split seed ranges, e.g. train=0:3600,val=100000:450,test=200000:450")),
    ("--split-ratios", dict(default=None, help="split ratios when using --hours/--n (default train=0.8,val=0.1,test=0.1)")),
    ("--split-seed-stride", dict(type=int, default=1_000_000, help="seed offset between splits")),
    ("--env-mix", dict(help="stratified venue mix, e.g. arena=0.5,gym=0.3,outdoor=0.2")),
    ("--camera-mix", dict(help="stratified camera mix, e.g. broadcast_main=0.45,tactical_wide=0.2,baseline_low=0.2")),
    ("--event-mix", dict(help="guaranteed rare-event shares (sum <= 1), e.g. block=0.08,charge=0.05,dunk=0.10")),
    ("--court-mix", dict(help="stratified court mix, e.g. nba=0.6,fiba=0.25,ncaa=0.15")),
    ("--defense-mix", dict(help="stratified defense mix, e.g. man=0.7,zone=0.2,press=0.1")),
    ("--tasks", dict(help=f"comma-separated ML tasks ({','.join(TASKS)})")),
    ("--shard-size", dict(type=int, default=100, help="clips per COCO/YOLO/WebDataset shard")),
    ("--webdataset", dict(action="store_true", help="pack streaming WebDataset .tar shards per split")),
    ("--no-merge", dict(action="store_true", help="skip sharded dataset export after rendering")),
    ("--keep-intermediates", dict(action="store_true", help="keep frames_id, assets, and logs (pruned by default in bulk)")),
    ("--overlay", dict(action="store_true", help="render overlay.mp4 per clip (disabled by default in bulk)")),
    ("--no-resume", dict(action="store_true", help="re-render all clips even if _DONE.json already exists")),
    ("--retries", dict(type=int, default=2, help="retries per failed clip")),
    ("--dry-run", dict(action="store_true", help="write manifest.jsonl and print plan without rendering")),
    ("--shards-only", dict(action="store_true", help="export shards from already-completed clips without rendering")),
    ("--no-render", dict(action="store_true", help="simulate + export 3D ground truth only (no Blender)")),
    ("--video-only", dict(action="store_true", help="skip label rendering, export, and overlay")),
]


def _cfg(a, **over):
    default_formats = ["coco", "yolo", "mot", "tracknet", "events", "ava", "court", "crops"]
    fmts = a.formats.split(",") if a.formats else default_formats
    kw = dict(
        seed=a.seed, duration=a.duration, fps=a.fps, court=a.court, start=a.start,
        outcomes=a.outcomes.split(",") if a.outcomes else None,
        outcome_weights=json.loads(a.weights) if a.weights else None, defense=a.defense,
        camera=a.camera, cameras=a.cameras, environment=a.env, quality=a.quality, width=a.width, height=a.height,
        samples=a.samples, motion_blur=None if a.motion_blur is None else bool(a.motion_blur),
        save_blend=a.save_blend, keep_frames=not a.drop_frames, prune_intermediates=a.prune_intermediates,
        overlay=not a.no_overlay, blender_cmd=a.blender, formats=fmts, pace=a.pace,
        mpfb=not a.no_mpfb and a.cmd != "simulate", renderer=a.renderer, lens_distortion=a.lens_distortion,
        video_only=getattr(a, "video_only", False), required_event=a.require_event,
        max_event_attempts=a.max_event_attempts,
    )
    kw.update(over)
    return ClipConfig(**kw)


def _backend_opts(a) -> dict:
    return dict(workers=a.workers, gpus=a.gpus)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="hoopsim", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, hlp, extra in (
        ("generate", "render one clip + labels", [("--video-only", dict(action="store_true", help="skip label rendering, export and overlay"))]),
        ("dataset", "render N randomized clips and merge labels", [
            ("--video-only", dict(action="store_true", help="write videos and dataset index, skip label passes")),
            ("--n", dict(type=int, default=10)),
            ("--resume", dict(action="store_true", help="skip clips that already have _DONE.json")),
        ]),
        ("bulk", "plan & run stratified multi-hour batch generation with resume and sharded exports", _BULK_ARGS),
        ("simulate", "engine only (3D ground truth + events, no rendering)", []),
    ):
        p = sub.add_parser(name, help=hlp)
        p.add_argument("--out", required=True)
        for flag, kw in extra + _COMMON_ARGS:
            p.add_argument(flag, **kw)
    for name, hlp, args in (
        ("overlay", "(re)draw the label overlay video for a clip", [("clip_dir", {})]),
        ("verify", "verify exported labels (COCO/YOLO/MOT/TrackNet/Events) and redraw QA frame",
         [("clip_dir", {}), ("--frame", dict(type=int, default=None)), ("--no-redraw", dict(action="store_true"))]),
        ("relabel", "re-run Blender labels pass, exporters, and overlay for an existing clip",
         [("clip_dir", {}), ("--formats", dict(default=None)), ("--no-overlay", dict(action="store_true")), ("--blender", dict(default=None))]),
        ("slice", "slice a prepared clip's gt.npz and scene.json to an inclusive frame window",
         [("clip_dir", {}), ("--start-frame", dict(type=int, required=True)), ("--end-frame", dict(type=int, required=True)), ("--out", dict(required=True))]),
        ("list", "list outcomes, cameras, environments, starts, tasks, and formats", []),
    ):
        p = sub.add_parser(name, help=hlp)
        for flag, kw in args:
            p.add_argument(flag, **kw)
    a = ap.parse_args(argv)

    if a.cmd in ("generate", "simulate", "dataset", "bulk"):
        if a.cameras and (len(set(a.cameras)) != len(a.cameras) or any(v not in _CAM_CHOICES for v in a.cameras)):
            ap.error("--cameras requires distinct supported camera names")
        if a.max_event_attempts < 1:
            ap.error("--max-event-attempts must be positive")
        if a.require_event is not None:
            try:
                event_selector(a.require_event)
            except ValueError as exc:
                ap.error(str(exc))

    if a.cmd == "list":
        for k, vals in (
            ("outcomes    ", OUTCOMES), ("events      ", EVENT_LABELS), ("cameras     ", _CAM_CHOICES),
            ("environments", sorted(set(ENVIRONMENTS))), ("starts      ", STARTS),
            ("tasks       ", [f"{t} -> {','.join(f) or 'video_only'}" for t, f in TASKS.items()]),
            ("formats     ", ALL_FORMATS),
            ("quality     ", [f"{k} {v['width']}x{v['height']} {v['samples']}spp" for k, v in QUALITY.items()]),
        ):
            print(f"{k}: {', '.join(vals)}")
        return 0
    if a.cmd == "overlay":
        from .export.viz import overlay_video
        print(overlay_video(a.clip_dir))
        return 0
    if a.cmd == "verify":
        from .export.verify import verify_clip
        return 0 if verify_clip(a.clip_dir, redraw_frame=a.frame, redraw=not a.no_redraw).ok else 1
    if a.cmd == "relabel":
        from .clip import relabel_clip
        relabel_clip(a.clip_dir, formats=a.formats.split(",") if a.formats else None,
                     overlay=False if a.no_overlay else None, blender_cmd=a.blender)
        return 0
    if a.cmd == "slice":
        from .clip import slice_clip
        print(slice_clip(a.clip_dir, a.out, a.start_frame, a.end_frame))
        return 0
    if a.cmd in ("generate", "simulate"):
        cfg = _cfg(a, render=a.cmd == "generate")
        try:
            generate_clip(cfg, a.out)
        except EventNotFound as exc:
            print(f"[hoopsim] {exc}", file=sys.stderr)
            return 1
        return 0
    if a.cmd == "dataset":
        from .export.dataset import generate_dataset
        clips = generate_dataset(a.out, a.n, seed0=a.seed, base=_cfg(a), backend="local",
                                 resume=a.resume, backend_opts=_backend_opts(a))
        return 0 if len(clips) == a.n else 1
    if a.cmd == "bulk":
        try:
            if a.spec:
                spec = BulkSpec.from_json(a.spec, out_dir=a.out)
                base = spec.base
            else:
                base = _cfg(a, render=not a.no_render, overlay=a.overlay,
                            prune_intermediates=not a.keep_intermediates,
                            mpfb=not a.no_mpfb and not a.no_render)
                spec = BulkSpec(out_dir=a.out, base=base)
            # Apply explicit CLI overrides onto either fresh or JSON-loaded spec.
            over = {}
            if a.hours is not None:
                over["hours"] = a.hours
            if a.n is not None:
                over["n_clips"] = a.n
            if a.seed:
                over["seed0"] = a.seed
            if a.splits is not None:
                over["splits"] = parse_splits(a.splits)
            if a.split_ratios is not None:
                over["split_ratios"] = parse_mix(a.split_ratios)
            if a.split_seed_stride != 1_000_000:
                over["split_seed_stride"] = a.split_seed_stride
            if a.env_mix is not None:
                over["env_mix"] = parse_mix(a.env_mix)
            if a.camera_mix is not None:
                over["camera_mix"] = parse_mix(a.camera_mix)
            if a.event_mix is not None:
                over["event_mix"] = parse_mix(a.event_mix)
            if a.court_mix is not None:
                over["court_mix"] = parse_mix(a.court_mix)
            if a.defense_mix is not None:
                over["defense_mix"] = parse_mix(a.defense_mix)
            if a.tasks is not None:
                over["tasks"] = [t.strip() for t in a.tasks.split(",") if t.strip()]
            if a.formats is not None:
                over["formats"] = [f.strip() for f in a.formats.split(",") if f.strip()]
            if a.spec:
                base_over = {}
                if a.no_render:
                    base_over["render"] = False
                if a.video_only:
                    base_over["video_only"] = True
                if a.drop_frames:
                    base_over["keep_frames"] = False
                if a.keep_intermediates:
                    base_over["prune_intermediates"] = False
                if a.overlay:
                    base_over["overlay"] = True
                if a.cameras is not None:
                    base_over["cameras"] = a.cameras
                if base_over:
                    over["base"] = replace(base, **base_over)
            over.update(shard_size=a.shard_size, webdataset=a.webdataset, merge=not a.no_merge,
                        resume=not a.no_resume, retries=a.retries)
            spec = replace(spec, **over)
            res = run_bulk(spec, backend="local", backend_opts=_backend_opts(a),
                           dry_run=a.dry_run, shards_only=a.shards_only)
        except ValueError as exc:
            ap.error(str(exc))
        return 0 if res.get("failed", 0) == 0 else 1
    return 1


if __name__ == "__main__":
    sys.exit(main())
