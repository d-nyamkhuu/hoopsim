"""Bulk dataset generation layer: declarative recipes, stratification, resume, and sharded export.

Designed for multi-hour training runs (e.g. 10+ hours / 1M+ frames) across
local multi-GPU workstations and servers without local RAM/inode bottlenecks.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tarfile

import numpy as np

from ..backends import get_backend
from ..camera import CAMERA_TYPES
from ..clip import view_dirs
from ..pipeline import ClipConfig, ENVIRONMENTS, is_clip_done
from ..sim.events import event_selector

ALL_FORMATS = ("coco", "yolo", "mot", "tracknet", "events", "ava", "court", "crops", "play_by_play")
TASKS: dict[str, tuple[str, ...]] = {
    "detect": ("coco", "yolo"),
    "pose": ("coco", "yolo"),
    "seg": ("coco", "court"),
    "track": ("mot", "tracknet"),
    "ball": ("tracknet",),
    "court": ("coco", "yolo", "court"),
    "events": ("events",),
    "action": ("ava", "events"),
    "reid": ("crops",),
    "video": (),
    "all": ("coco", "yolo", "mot", "tracknet", "events", "ava", "court", "crops"),
}
_VALID_ENVS = sorted(set(ENVIRONMENTS))
_VALID_CAMS = tuple(CAMERA_TYPES) + ("director",)
_VALID_COURTS = ("nba", "wnba", "ncaa", "fiba")
_VALID_DEFENSES = ("man", "zone", "zone_23", "zone_32", "press")


def resolve_formats(tasks: list[str] | tuple[str, ...] | None = None,
                    formats: list[str] | tuple[str, ...] | None = None) -> tuple[list[str], bool]:
    """Resolve high-level ML `--tasks` and explicit `--formats` into `(formats_list, video_only)`."""
    chosen: set[str] = set()
    video_only_only = False
    if tasks:
        bad = [t for t in tasks if t not in TASKS]
        if bad:
            raise ValueError(f"Unknown task(s) {bad}. Valid: {', '.join(TASKS)}")
        for t in tasks:
            chosen.update(TASKS[t])
        video_only_only = set(tasks) == {"video"} and not formats
    if formats:
        bad = [f for f in formats if f not in ALL_FORMATS]
        if bad:
            raise ValueError(f"Unknown format(s) {bad}. Valid: {', '.join(ALL_FORMATS)}")
        chosen.update(formats)
    if video_only_only:
        return [], True
    if not tasks and not formats:
        return list(ClipConfig().formats), False
    return [f for f in ALL_FORMATS if f in chosen], False


def parse_mix(spec: str | dict | None) -> dict[str, float] | None:
    """Parse `'arena=0.5,gym=0.3,outdoor=0.2'` or a `{key: weight}` dict."""
    if spec is None or spec == "":
        return None
    if isinstance(spec, dict):
        out = {str(k).strip(): float(v) for k, v in spec.items()}
    else:
        out = {}
        for part in str(spec).split(","):
            part = part.strip()
            if not part:
                continue
            if "=" not in part:
                raise ValueError(f"Mix entry {part!r} must be 'key=weight'")
            k, v = part.split("=", 1)
            out[k.strip()] = float(v.strip())
    if not out or any(v <= 0 for v in out.values()):
        raise ValueError(f"Mix weights must be positive: {spec!r}")
    return out


def parse_splits(spec: str | dict | None) -> dict[str, tuple[int, int]] | None:
    """Parse explicit split seed ranges: `'train=0:3600,val=100000:450,test=200000:450'`."""
    if spec is None or spec == "":
        return None
    if isinstance(spec, dict):
        out = {str(k).strip(): (int(v[0]), int(v[1])) for k, v in spec.items()}
    else:
        out = {}
        for part in str(spec).split(","):
            part = part.strip()
            if not part:
                continue
            if "=" not in part or ":" not in part:
                raise ValueError(f"Split entry {part!r} must be 'name=seed0:count'")
            name, rng_s = part.split("=", 1)
            s0, cnt = rng_s.split(":", 1)
            out[name.strip()] = (int(s0.strip()), int(cnt.strip()))
    check_split_ranges(out)
    return out


def check_split_ranges(splits: dict[str, tuple[int, int]]) -> None:
    """Reject empty splits and overlapping seed ranges (identical clips would leak across splits)."""
    if not splits or any(int(cnt) <= 0 for _, cnt in splits.values()):
        raise ValueError(f"Split counts must be positive: {splits!r}")
    ranges = sorted((int(s0), int(s0) + int(cnt), name) for name, (s0, cnt) in splits.items())
    for (_, a1, na), (b0, _, nb) in zip(ranges, ranges[1:]):
        if a1 > b0:
            raise ValueError(f"Splits {na!r} and {nb!r} overlap in seed range")


def allocate_counts(n: int, weights: dict[str, float], *, allow_remainder: bool = False) -> dict[str, int]:
    """Deterministic largest-remainder apportionment summing to `n` (or `<= n` if `allow_remainder`)."""
    if n <= 0 or not weights:
        return {}
    total_w = sum(weights.values())
    if allow_remainder:
        if total_w > 1.0 + 1e-9:
            raise ValueError(f"Event mix shares must sum to <= 1.0 (got {total_w:.3f})")
        exact = {k: v * n for k, v in weights.items()}
        floors = {k: int(math.floor(x)) for k, x in exact.items()}
        target = min(n, int(round(total_w * n)))
    else:
        exact = {k: (v / total_w) * n for k, v in weights.items()}
        floors = {k: int(math.floor(x)) for k, x in exact.items()}
        target = n
    rem = target - sum(floors.values())
    order = sorted(weights, key=lambda k: (exact[k] - floors[k], k), reverse=True)
    for k in order[:max(0, rem)]:
        floors[k] += 1
    return floors


def _stratified_column(n: int, weights: dict[str, float] | None, *, seed_key: tuple,
                       allow_remainder: bool = False) -> list:
    if not weights:
        return [None] * n
    counts = allocate_counts(n, weights, allow_remainder=allow_remainder)
    col = [k for k, c in counts.items() for _ in range(c)]
    if allow_remainder:
        col.extend([None] * (n - len(col)))
    h = int(hashlib.blake2b(repr(seed_key).encode(), digest_size=8).hexdigest(), 16)
    rng = np.random.default_rng(h)
    idx = rng.permutation(len(col))
    return [col[i] for i in idx]


@dataclass
class BulkSpec:
    """Declarative specification for a bulk synthetic dataset run."""
    out_dir: str
    hours: float | None = None
    n_clips: int | None = None
    seed0: int = 0
    splits: dict[str, tuple[int, int]] | None = None
    split_ratios: dict[str, float] = field(default_factory=lambda: {"train": 0.8, "val": 0.1, "test": 0.1})
    split_seed_stride: int = 1_000_000
    env_mix: dict[str, float] | None = None
    camera_mix: dict[str, float] | None = None
    event_mix: dict[str, float] | None = None
    court_mix: dict[str, float] | None = None
    defense_mix: dict[str, float] | None = None
    tasks: list[str] | None = None
    formats: list[str] | None = None
    base: ClipConfig = field(default_factory=lambda: ClipConfig(overlay=False, prune_intermediates=True))
    shard_size: int = 100
    webdataset: bool = False
    merge: bool = True
    resume: bool = True
    retries: int = 2

    def validate(self) -> None:
        if self.env_mix and (bad := [k for k in self.env_mix if k not in _VALID_ENVS]):
            raise ValueError(f"Unknown environment(s) in env_mix: {bad}. Valid: {_VALID_ENVS}")
        if self.camera_mix and (bad := [k for k in self.camera_mix if k not in _VALID_CAMS]):
            raise ValueError(f"Unknown camera(s) in camera_mix: {bad}. Valid: {list(_VALID_CAMS)}")
        if self.court_mix and (bad := [k for k in self.court_mix if k not in _VALID_COURTS]):
            raise ValueError(f"Unknown court(s) in court_mix: {bad}. Valid: {list(_VALID_COURTS)}")
        if self.defense_mix and (bad := [k for k in self.defense_mix if k not in _VALID_DEFENSES]):
            raise ValueError(f"Unknown defense(s) in defense_mix: {bad}. Valid: {list(_VALID_DEFENSES)}")
        if self.event_mix:
            if sum(self.event_mix.values()) > 1.0 + 1e-9:
                raise ValueError(f"event_mix shares must sum to <= 1.0 (got {sum(self.event_mix.values()):.3f})")
            for ev in self.event_mix:
                event_selector(ev)
        if self.splits is None and self.n_clips is None and self.hours is None:
            raise ValueError("BulkSpec requires one of `hours`, `n_clips`, or `splits`")
        if self.shard_size < 1:
            raise ValueError("shard_size must be >= 1")
        if self.splits is not None:
            check_split_ranges(self.splits)
        else:
            counts = allocate_counts(int(self._total_clips()), self.split_ratios)
            if counts and max(counts.values()) > self.split_seed_stride:
                raise ValueError(f"A split needs {max(counts.values())} seeds but split_seed_stride is "
                                 f"{self.split_seed_stride}; splits would overlap. Raise split_seed_stride.")
        resolve_formats(self.tasks, self.formats)

    def _total_clips(self) -> int:
        if self.n_clips is not None:
            return self.n_clips
        return math.ceil(self.hours * 3600.0 / (self.base.duration * max(1, len(self.base.cameras or ()))))

    def to_dict(self) -> dict:
        d = asdict(self)
        if d["splits"] is not None:
            d["splits"] = {k: list(v) for k, v in d["splits"].items()}
        return d

    @classmethod
    def from_json(cls, path: str | Path, **overrides) -> BulkSpec:
        raw = json.loads(Path(path).read_text())
        if isinstance(raw.get("base"), dict):
            raw["base"] = ClipConfig(**raw["base"])
        if isinstance(raw.get("splits"), dict):
            raw["splits"] = {k: (int(v[0]), int(v[1])) for k, v in raw["splits"].items()}
        raw.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**raw)


def plan_bulk(spec: BulkSpec) -> list[dict]:
    """Deterministically materialize every clip job in a `BulkSpec` into manifest rows."""
    spec.validate()
    formats, video_only = resolve_formats(spec.tasks, spec.formats)
    base = replace(spec.base, formats=formats, video_only=spec.base.video_only or video_only)

    if spec.splits is not None:
        schedule = [(name, s0, cnt) for name, (s0, cnt) in spec.splits.items()]
    else:
        counts = allocate_counts(int(spec._total_clips()), spec.split_ratios)
        schedule = [(name, spec.seed0 + i * spec.split_seed_stride, cnt)
                    for i, (name, cnt) in enumerate(counts.items()) if cnt > 0]

    rows: list[dict] = []
    for split, s0, cnt in schedule:
        envs = _stratified_column(cnt, spec.env_mix, seed_key=(split, s0, "env"))
        cams = [None] * cnt if base.cameras else _stratified_column(cnt, spec.camera_mix, seed_key=(split, s0, "cam"))
        events = _stratified_column(cnt, spec.event_mix, seed_key=(split, s0, "event"), allow_remainder=True)
        courts = _stratified_column(cnt, spec.court_mix, seed_key=(split, s0, "court"))
        defenses = _stratified_column(cnt, spec.defense_mix, seed_key=(split, s0, "defense"))
        for i in range(cnt):
            seed = s0 + i
            over = {"seed": seed}
            if envs[i] is not None:
                over["environment"] = envs[i]
            if cams[i] is not None:
                over["camera"] = cams[i]
            if events[i] is not None:
                over["required_event"] = events[i]
            if courts[i] is not None:
                over["court"] = courts[i]
            if defenses[i] is not None:
                over["defense"] = defenses[i]
            cfg = replace(base, **over)
            rows.append(dict(
                clip_id=f"{split}_{seed:07d}",
                split=split,
                seed=seed,
                rel_dir=f"clips/{split}/clip_{seed:07d}",
                config=asdict(cfg),
            ))
    return rows


def summarize_plan(rows: list[dict]) -> dict:
    """Compute aggregate clip/frame/hour and stratification summaries for a manifest."""
    if not rows:
        return dict(total_clips=0, total_views=0, total_hours=0.0, total_frames=0, splits={})
    splits: dict[str, dict] = {}
    envs, cams, events, courts = Counter(), Counter(), Counter(), Counter()
    total_sec = total_frames = total_views = 0
    for r in rows:
        c = r["config"]
        nv = max(1, len(c.get("cameras") or ()))
        dur, fps = float(c["duration"]), float(c["fps"])
        total_views += nv
        total_sec += dur * nv
        total_frames += int(round(dur * fps)) * nv
        sp = splits.setdefault(r["split"], dict(clips=0, views=0, seed_min=r["seed"], seed_max=r["seed"], _sec=0.0))
        sp["clips"] += 1
        sp["views"] += nv
        sp["seed_min"] = min(sp["seed_min"], r["seed"])
        sp["seed_max"] = max(sp["seed_max"], r["seed"])
        sp["_sec"] += dur * nv
        envs[c.get("environment") or "random"] += 1
        cams[",".join(c["cameras"]) if c.get("cameras") else (c.get("camera") or "random")] += 1
        events[c.get("required_event") or "any"] += 1
        courts[c.get("court") or "random"] += 1
    for sp in splits.values():
        sp["hours"] = round(sp.pop("_sec") / 3600.0, 4)
    return dict(
        total_clips=len(rows),
        total_views=total_views,
        total_hours=round(total_sec / 3600.0, 4),
        total_frames=total_frames,
        formats=rows[0]["config"].get("formats", []),
        video_only=bool(rows[0]["config"].get("video_only", False)),
        splits=splits,
        environments=dict(envs),
        cameras=dict(cams),
        required_events=dict(events),
        courts=dict(courts),
    )


def _write_jsonl_atomic(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    with tmp.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    os.replace(tmp, path)


def _merge_coco_shard(out_dir: Path, shard_path: Path, clip_views: list[str], name: str,
                      img_off: int = 0, ann_off: int = 0) -> tuple[bool, int, int]:
    """Merge per-clip COCO files into one shard, offsetting ids by `img_off` / `ann_off`.

    Returns `(written, img_off, ann_off)` advanced past this shard, so ids stay unique across all shards of a split."""
    merged = None
    for cd in clip_views:
        p = Path(cd) / "labels" / "coco" / name
        if not p.is_file():
            continue
        js, rel = json.loads(p.read_text()), os.path.relpath(cd, out_dir)
        merged = merged or dict(info=dict(description="hoopsim bulk shard"), images=[], annotations=[], categories=js["categories"])
        idmap = {im["id"]: im["id"] + img_off for im in js["images"]}
        merged["images"].extend(dict(im, id=idmap[im["id"]], file_name=os.path.join(rel, im["file_name"])) for im in js["images"])
        merged["annotations"].extend(dict(a, id=a["id"] + ann_off, image_id=idmap[a["image_id"]]) for a in js["annotations"])
        img_off += max((im["id"] for im in js["images"]), default=0)
        ann_off += max((a["id"] for a in js["annotations"]), default=0)
        del js
    if merged is None:
        return False, img_off, ann_off
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = shard_path.with_suffix(shard_path.suffix + ".tmp")
    tmp.write_text(json.dumps(merged))
    os.replace(tmp, shard_path)
    return True, img_off, ann_off


def _yolo_yaml(base_yaml: str | None, entries: dict[str, list[str]]) -> str:
    """Ultralytics data.yaml with `train`/`val`(/`test`) lists. No `path:` key: Ultralytics then resolves entries
    against the YAML's own folder (a relative `path:` would resolve against the working directory)."""
    lines = [ln for ln in (base_yaml or "").splitlines() if not ln.startswith(("path:", "train:", "val:", "test:", "  - "))]
    out = []
    for key in ("train", "val", "test"):
        if entries.get(key):
            out.append(f"{key}:\n" + "".join(f"  - {d}\n" for d in entries[key]))
    return "".join(out) + "\n".join(lines) + "\n"


def _seq_id(folder: str, split: str) -> str:
    p = Path(folder)
    base = f"{p.parent.parent.name}_{p.name}" if p.parent.name == "views" and (p.parent.parent / "multiview.json").is_file() else p.name
    return f"{split}_{base}"


def _write_webdataset_shard(tar_path: Path, views_meta: list[tuple[str, dict]]) -> int:
    """Pack clips into a sequential WebDataset `.tar` shard (`<key>.<ext>`)."""
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tar_path.with_suffix(".tar.tmp")
    files_map = (
        ("video.mp4", "mp4"),
        ("scene.json", "scene.json"),
        ("labels/clip.json", "clip.json"),
        ("labels/master.jsonl", "master.jsonl"),
        ("labels/camera/cameras.json", "cameras.json"),
        ("labels/events/Labels-v2.json", "events.json"),
        ("labels/play_by_play.json", "play_by_play.json"),
    )
    n_written = 0
    with tarfile.open(tmp, "w") as tf:
        for vdir, row in views_meta:
            key = _seq_id(vdir, row["split"])
            added = False
            for rel, ext in files_map:
                src = os.path.join(vdir, rel)
                if os.path.isfile(src):
                    tf.add(src, arcname=f"{key}.{ext}")
                    added = True
            if added:
                n_written += 1
    os.replace(tmp, tar_path)
    return n_written


def export_shards(out_dir: str | Path, manifest_rows: list[dict], *, shard_size: int = 100,
                  formats: list[str] | tuple[str, ...] = (), webdataset: bool = False,
                  video_only: bool = False) -> dict:
    """Memory-safe sharded dataset export organized by split (`train`/`val`/`test`).

    Bounds RAM to `shard_size` clips at a time (no monolithic multi-GB COCO dict) and
    avoids flat directories with millions of files.
    """
    root = Path(out_dir)
    by_split: dict[str, list[tuple[str, dict]]] = {}
    for row in manifest_rows:
        cdir = root / row["rel_dir"]
        if not cdir.is_dir():
            continue
        for v in view_dirs(str(cdir)):
            if video_only and not os.path.isfile(os.path.join(v, "video.mp4")):
                continue
            if not video_only and not os.path.isfile(os.path.join(v, "labels", "clip.json")):
                continue
            by_split.setdefault(row["split"], []).append((v, row))

    summary: dict[str, dict] = {}
    fmt_set = set(formats)
    all_yolo: dict[str, dict[str, list[str]]] = {"detect": {}, "pose": {}, "court": {}}
    all_yolo_yaml: dict[str, str | None] = {"detect": None, "pose": None, "court": None}
    for split, items in by_split.items():
        sroot = root / "splits" / split
        # Shard membership depends on which clips are complete, so a resumed run re-shards from scratch: stale
        # shards from an earlier run would otherwise repeat clips that moved to another shard.
        for sub in ("coco", "yolo", "mot", "webdataset"):
            if (sroot / sub).is_dir():
                shutil.rmtree(sroot / sub)
        sroot.mkdir(parents=True, exist_ok=True)
        index_rows = [
            dict(
                clip_id=_seq_id(v, row["split"]),
                split=split,
                seed=row["seed"],
                path=os.path.relpath(v, root),
                video=os.path.relpath(os.path.join(v, "video.mp4"), root) if os.path.isfile(os.path.join(v, "video.mp4")) else None,
                master=os.path.relpath(os.path.join(v, "labels", "master.jsonl"), root) if os.path.isfile(os.path.join(v, "labels", "master.jsonl")) else None,
                environment=row["config"].get("environment"),
                camera=row["config"].get("camera"),
                required_event=row["config"].get("required_event"),
            )
            for v, row in items
        ]
        _write_jsonl_atomic(sroot / "clips.jsonl", index_rows)

        n_shards = max(1, math.ceil(len(items) / shard_size))
        coco_shards: dict[str, list[str]] = {"instances_keypoints.json": [], "court_keypoints.json": []}
        yolo_shards: dict[str, list[str]] = {"detect": [], "pose": [], "court": []}
        yolo_yaml: dict[str, str | None] = {"detect": None, "pose": None, "court": None}
        wds_shards: list[str] = []
        coco_off = {name: (0, 0) for name in coco_shards}

        for si in range(n_shards):
            chunk = items[si * shard_size:(si + 1) * shard_size]
            cdirs = [v for v, _ in chunk]
            if not video_only and "coco" in fmt_set:
                for name in ("instances_keypoints.json", "court_keypoints.json"):
                    sp = sroot / "coco" / f"{name[:-5]}_shard_{si:04d}.json"
                    ok, *coco_off[name] = _merge_coco_shard(root, sp, cdirs, name, *coco_off[name])
                    if ok:
                        coco_shards[name].append(os.path.relpath(sp, root))
            if not video_only and "yolo" in fmt_set:
                for sub in ("detect", "pose", "court"):
                    img_dir = sroot / "yolo" / sub / f"shard_{si:04d}" / "images"
                    lbl_dir = sroot / "yolo" / sub / f"shard_{si:04d}" / "labels"
                    wrote_any = False
                    for cd, row in chunk:
                        src = Path(cd) / "labels" / "yolo" / sub
                        if not src.is_dir():
                            continue
                        if yolo_yaml[sub] is None and (src / "data.yaml").is_file():
                            yolo_yaml[sub] = (src / "data.yaml").read_text()
                        cid = _seq_id(cd, row["split"])
                        for f in sorted(os.listdir(src / "labels")):
                            stem = f[:-4]
                            img = Path(cd) / "frames" / f"{stem}.jpg"
                            if img.is_file():
                                img_dir.mkdir(parents=True, exist_ok=True)
                                lbl_dir.mkdir(parents=True, exist_ok=True)
                                dst_img = img_dir / f"{cid}_{stem}.jpg"
                                if not dst_img.exists() and not dst_img.is_symlink():
                                    dst_img.symlink_to(os.path.relpath(img, img_dir))
                                shutil.copy(src / "labels" / f, lbl_dir / f"{cid}_{stem}.txt")
                                wrote_any = True
                    if wrote_any:
                        yolo_shards[sub].append(os.path.relpath(img_dir, sroot / "yolo" / sub))
            if webdataset:
                tp = sroot / "webdataset" / f"shard-{si:06d}.tar"
                if _write_webdataset_shard(tp, chunk):
                    wds_shards.append(os.path.relpath(tp, root))

        if not video_only and "coco" in fmt_set and any(coco_shards.values()):
            (sroot / "coco" / "shards.json").write_text(json.dumps(coco_shards, indent=2))
        if not video_only and "yolo" in fmt_set:
            for sub, dirs in yolo_shards.items():
                if dirs:
                    # Per-split YAML (val mirrors train so Ultralytics accepts it); the cross-split YAML is below.
                    (sroot / "yolo" / sub / "data.yaml").write_text(_yolo_yaml(yolo_yaml[sub], dict(train=dirs, val=dirs)))
                    all_yolo[sub][split] = [os.path.relpath(sroot / "yolo" / sub / d, root / "splits") for d in dirs]
                    all_yolo_yaml[sub] = all_yolo_yaml[sub] or yolo_yaml[sub]
        if not video_only and "mot" in fmt_set:
            mdir, seqs = sroot / "mot" / split, []
            for cd, row in items:
                p = Path(cd)
                orig_cid = f"{p.parent.parent.name}_{p.name}" if p.parent.name == "views" and (p.parent.parent / "multiview.json").is_file() else p.name
                src = p / "labels" / "mot" / orig_cid
                if src.is_dir():
                    mdir.mkdir(parents=True, exist_ok=True)
                    cid = _seq_id(cd, row["split"])
                    dst = mdir / cid
                    if not dst.exists() and not dst.is_symlink():
                        dst.symlink_to(os.path.relpath(src, mdir))
                    seqs.append(cid)
            if seqs:
                sp_txt = sroot / "mot" / "splits_txt" / f"{split}.txt"
                sp_txt.parent.mkdir(parents=True, exist_ok=True)
                sp_txt.write_text("\n".join(seqs) + "\n")

        summary[split] = dict(
            views=len(items),
            shards=n_shards,
            coco_shards={k: len(v) for k, v in coco_shards.items() if v},
            yolo_shards={k: len(v) for k, v in yolo_shards.items() if v},
            webdataset_shards=len(wds_shards),
        )
    # Dataset-level YAML per YOLO task (splits/yolo_<task>.yaml) wiring train/val/test splits together.
    for sub, per_split in all_yolo.items():
        if per_split.get("train"):
            entries = dict(train=per_split["train"], val=per_split.get("val") or per_split["train"],
                           test=per_split.get("test") or [])
            (root / "splits" / f"yolo_{sub}.yaml").write_text(_yolo_yaml(all_yolo_yaml[sub], entries))
    return summary


def run_bulk(spec: BulkSpec, *, backend: str = "local", backend_opts: dict | None = None,
             dry_run: bool = False, shards_only: bool = False, progress=print) -> dict:
    """Plan, execute (with resume + retries), and shard-export a bulk dataset run."""
    root = Path(spec.out_dir)
    root.mkdir(parents=True, exist_ok=True)
    rows = plan_bulk(spec)
    plan_summary = summarize_plan(rows)

    manifest_path = root / "manifest.jsonl"
    _write_jsonl_atomic(manifest_path, rows)
    (root / "bulk_spec.json").write_text(json.dumps(spec.to_dict(), indent=2))

    progress(
        f"[hoopsim/bulk] planned {plan_summary['total_clips']} clips "
        f"({plan_summary['total_views']} views, {plan_summary['total_hours']:.2f}h, "
        f"{plan_summary['total_frames']:,} frames) → {root}"
    )
    for sp, info in plan_summary["splits"].items():
        progress(f"  split={sp:<5s} clips={info['clips']:<5d} hours={info['hours']:<6.2f} seeds=[{info['seed_min']}..{info['seed_max']}]")

    if dry_run:
        return dict(dry_run=True, manifest=str(manifest_path), summary=plan_summary,
                    planned=len(rows), skipped=0, succeeded=0, failed=0)

    skipped, pending, failed = [], [], []
    if not shards_only:
        for row in rows:
            cfg = ClipConfig(**row["config"])
            cdir = str(root / row["rel_dir"])
            if spec.resume and is_clip_done(cdir, cfg):
                skipped.append(row)
            else:
                pending.append((row, cfg, cdir))
        if skipped:
            progress(f"[hoopsim/bulk] resume: skipping {len(skipped)} already-completed clip(s), running {len(pending)}")
        if pending:
            opts = dict(backend_opts or {})
            opts.setdefault("retries", spec.retries)
            runner = backend if hasattr(backend, "run_clips") else get_backend(backend, **opts)
            results = runner.run_clips([(cfg, cdir) for _, cfg, cdir in pending], progress=progress)
            # A stratified rare-event clip whose candidate search ran dry would silently shrink its event quota:
            # retry those once with a 4x deeper search (a matched clip is identical whatever the attempt budget).
            starved = [(i, replace(cfg, max_event_attempts=cfg.max_event_attempts * 4))
                       for i, ((_, cfg, _), (_, err)) in enumerate(zip(pending, results))
                       if err is not None and err.startswith("EventNotFound") and cfg.required_event]
            if starved:
                progress(f"[hoopsim/bulk] retrying {len(starved)} rare-event clip(s) with a deeper candidate search")
                retry = runner.run_clips([(cfg, pending[i][2]) for i, cfg in starved], progress=progress)
                for (i, _), res in zip(starved, retry):
                    results[i] = res
            fail_path = root / "failures.jsonl"
            for (row, _, _), (cdir, err) in zip(pending, results):
                if err is not None:
                    failed.append(dict(clip_id=row["clip_id"], split=row["split"], seed=row["seed"], dir=cdir, error=err))
            if failed:
                with fail_path.open("a") as f:
                    for item in failed:
                        f.write(json.dumps(item) + "\n")

    completed_rows = [r for r in rows if is_clip_done(str(root / r["rel_dir"]), ClipConfig(**r["config"]))]
    shard_summary = {}
    if (spec.merge or shards_only) and completed_rows:
        formats, video_only = resolve_formats(spec.tasks, spec.formats)
        shard_summary = export_shards(
            root, completed_rows, shard_size=spec.shard_size,
            formats=formats, webdataset=spec.webdataset,
            video_only=spec.base.video_only or video_only,
        )

    stats = dict(
        plan=plan_summary,
        planned=len(rows),
        skipped=len(skipped),
        succeeded=len(completed_rows),
        failed=len(failed),
        shards=shard_summary,
    )
    (root / "dataset_stats.json").write_text(json.dumps(stats, indent=2))
    progress(f"[hoopsim/bulk] finished: {len(completed_rows)}/{len(rows)} clips ready ({len(failed)} failed)")
    return dict(dry_run=False, manifest=str(manifest_path), **stats)
