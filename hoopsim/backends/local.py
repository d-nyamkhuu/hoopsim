"""Local / multi-GPU workstation / Docker Blender execution backend."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import os
import subprocess
import time


def detect_gpus() -> list[str]:
    """Detect available GPU indices from `CUDA_VISIBLE_DEVICES` or `nvidia-smi`."""
    if env := os.environ.get("CUDA_VISIBLE_DEVICES", "").strip():
        return [g.strip() for g in env.split(",") if g.strip() and g.strip() != "-1"]
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL, text=True, timeout=5,
        )
        return [line.strip() for line in out.splitlines() if line.strip()]
    except (OSError, subprocess.SubprocessError):
        return []


def parse_gpus(gpus: str | list | tuple | None) -> list[str]:
    """Normalize GPU spec (`None`, `'auto'`, `'0,1,2'`, or `[0, 1]`) into string IDs."""
    if gpus is None or gpus == "":
        return []
    if isinstance(gpus, str):
        return detect_gpus() if gpus.strip().lower() == "auto" else [g.strip() for g in gpus.split(",") if g.strip()]
    return [str(g).strip() for g in gpus if str(g).strip()]


def _run_one_worker(args: tuple) -> tuple[str, str | None]:
    cfg, out_dir, gpu_id, retries = args
    os.environ.setdefault("HOOPSIM_BLENDER_DAEMON", "1")
    if gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
        os.environ["EGL_VISIBLE_DEVICES"] = gpu_id
        os.environ["HIP_VISIBLE_DEVICES"] = gpu_id
        os.environ["HOOPSIM_DEVICE"] = "gpu"
    from ..pipeline import generate_clip
    from ..sim.events import EventNotFound

    for attempt in range(retries + 1):
        try:
            generate_clip(cfg, out_dir, progress=lambda *_a, **_k: None)
            return out_dir, None
        except (EventNotFound, ValueError) as exc:
            return out_dir, str(exc)
        except Exception as exc:  # noqa: BLE001
            if attempt >= retries:
                return out_dir, str(exc)
            time.sleep(min(10.0, 1.5 * (attempt + 1)))
    return out_dir, "unknown error"


class LocalBackend:
    """Runs `generate_clip` sequentially or across parallel multi-GPU worker processes."""

    def __init__(self, *, workers: int | None = None, gpus: str | list | tuple | None = None,
                 retries: int = 0, use_threads: bool = False):
        self.gpu_ids = parse_gpus(gpus)
        self.workers = max(1, workers if workers is not None else (len(self.gpu_ids) or 1))
        self.retries = max(0, int(retries))
        self.use_threads = use_threads

    def run_clips(self, jobs: list[tuple], *, progress=print) -> list[tuple[str, str | None]]:
        if not jobs:
            return []
        if self.workers == 1 and not self.gpu_ids:
            from ..pipeline import close_blender_daemons, generate_clip
            from ..sim.events import EventNotFound
            prev_daemon = os.environ.get("HOOPSIM_BLENDER_DAEMON")
            if len(jobs) > 1:
                os.environ.setdefault("HOOPSIM_BLENDER_DAEMON", "1")
            results = []
            try:
                for cfg, out_dir in jobs:
                    err = None
                    for attempt in range(self.retries + 1):
                        try:
                            generate_clip(cfg, out_dir, progress=progress)
                            err = None
                            break
                        except (EventNotFound, ValueError) as exc:
                            err = str(exc)
                            break
                        except Exception as exc:  # noqa: BLE001
                            err = str(exc)
                            if attempt < self.retries:
                                progress(f"[hoopsim] clip {cfg.seed} retry {attempt + 1}/{self.retries}: {exc}")
                                time.sleep(min(10.0, 1.5 * (attempt + 1)))
                    if err is not None:
                        progress(f"[hoopsim] clip {cfg.seed} failed: {err}")
                    results.append((out_dir, err))
            finally:
                if len(jobs) > 1:
                    close_blender_daemons()
                    if prev_daemon is None:
                        os.environ.pop("HOOPSIM_BLENDER_DAEMON", None)
            return results

        if self.gpu_ids:
            progress(f"[hoopsim/local] launching {self.workers} worker(s) across GPUs {','.join(self.gpu_ids)} for {len(jobs)} clip(s)")
        else:
            progress(f"[hoopsim/local] launching {self.workers} parallel worker(s) for {len(jobs)} clip(s)")

        pool_cls = ThreadPoolExecutor if self.use_threads else ProcessPoolExecutor
        tasks = [
            (cfg, out_dir, self.gpu_ids[i % len(self.gpu_ids)] if self.gpu_ids else None, self.retries)
            for i, (cfg, out_dir) in enumerate(jobs)
        ]
        by_dir: dict[str, str | None] = {}
        with pool_cls(max_workers=self.workers) as pool:
            futs = {pool.submit(_run_one_worker, t): (t[0].seed, t[1], t[2]) for t in tasks}
            done = 0
            for fut in as_completed(futs):
                seed, out_dir, gpu_id = futs[fut]
                done += 1
                try:
                    _, err = fut.result()
                except Exception as exc:  # noqa: BLE001
                    err = str(exc)
                by_dir[out_dir] = err
                tag = f" gpu={gpu_id}" if gpu_id is not None else ""
                if err is None:
                    progress(f"[hoopsim/local] [{done}/{len(jobs)}] seed={seed}{tag} done → {out_dir}")
                else:
                    progress(f"[hoopsim/local] [{done}/{len(jobs)}] seed={seed}{tag} failed: {err}")
        return [(out_dir, by_dir[out_dir]) for _, out_dir in jobs]
