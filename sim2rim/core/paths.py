"""Repository / asset / clip path resolution and portable relative-path helpers."""
from __future__ import annotations

import json
import os
from pathlib import Path

PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(PKG_DIR)
ASSETS_DIR = os.path.abspath(os.environ["SIM2RIM_ASSETS_DIR"]) if os.environ.get("SIM2RIM_ASSETS_DIR") else os.path.join(ROOT, "assets")

_ASSETS_PREFIX = "@assets/"


def resolve_asset_tex(tex: str | os.PathLike | None) -> str:
    """Resolve a stored asset texture path (absolute, `assets/...`, or relative to `ASSETS_DIR`)."""
    if not tex:
        return ""
    s = str(tex)
    if os.path.isabs(s):
        return s
    norm = s.replace("\\", "/")
    if norm.startswith("assets/"):
        cand = os.path.join(ASSETS_DIR, norm[len("assets/"):])
        if os.path.exists(cand):
            return cand
    cand = os.path.join(ASSETS_DIR, s)
    return cand if os.path.exists(cand) else os.path.join(ROOT, s)


def to_portable_path(path: str | os.PathLike | None, clip_dir: str | os.PathLike,
                     assets_dir: str | os.PathLike = ASSETS_DIR) -> str | None:
    """Convert an absolute clip or shared-asset path into a portable relative token."""
    if not path:
        return path
    p = os.path.abspath(str(path))
    cdir = os.path.abspath(str(clip_dir))
    adir = os.path.abspath(str(assets_dir))
    try:
        if os.path.commonpath((p, cdir)) == cdir:
            return os.path.relpath(p, cdir).replace(os.sep, "/")
    except ValueError:
        pass
    try:
        if os.path.commonpath((p, adir)) == adir:
            return _ASSETS_PREFIX + os.path.relpath(p, adir).replace(os.sep, "/")
    except ValueError:
        pass
    return str(path)


def resolve_path(path: str | os.PathLike | None, clip_dir: str | os.PathLike,
                 assets_dir: str | os.PathLike = ASSETS_DIR) -> str | None:
    """Resolve a portable clip-relative or `@assets/` token back to an absolute path."""
    if not path:
        return path
    s = str(path)
    if s.startswith(_ASSETS_PREFIX):
        return os.path.join(str(assets_dir), s[len(_ASSETS_PREFIX):])
    if os.path.isabs(s):
        return s
    return os.path.join(str(clip_dir), s)


def relocate_paths(json_path: str | os.PathLike, source: str | os.PathLike,
                   destination: str | os.PathLike) -> None:
    """Rewrite absolute path prefixes inside a JSON file (preserved for staged/remote clip moves)."""
    src_s = str(source)
    prefixes = (src_s + "/", src_s + os.sep)

    def _replace(value):
        if isinstance(value, dict):
            return {k: _replace(v) for k, v in value.items()}
        if isinstance(value, list):
            return [_replace(v) for v in value]
        if isinstance(value, str) and value.startswith(prefixes):
            return str(Path(destination) / value[len(src_s) + 1:])
        return value

    p = Path(json_path)
    data = _replace(json.loads(p.read_text()))
    p.write_text(json.dumps(data))
