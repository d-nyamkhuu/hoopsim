# Rendering on Google Colab

hoopsim renders well on a Colab GPU VM (no Docker needed). All numbers below were measured on a Colab **L4**
(23 GB, 12 vCPU, 52 GB RAM, driver 580.82, Blender 5.3.0) on 2026-11-30.

## 1. Pick the GPU

| GPU | Use it for |
| :--- | :--- |
| **L4** (recommended) | Best value: RT cores for Cycles OptiX, fast EEVEE via Vulkan, 12 vCPUs for the CPU-side work. |
| T4 | Works; slower and only 15 GB, so fewer concurrent clips. |
| A100 / H100 | Avoid for rendering: no RT cores, Cycles is ~8× slower than on RT-core GPUs. |

## 2. Set up the VM (once per session)

```bash
git clone https://github.com/d-nyamkhuu/hoopsim.git /content/repo && cd /content/repo
bash tools/colab/setup.sh        # Blender 5.3, deps in Blender's Python, MPFB, MakeHuman CC0 packs, NVIDIA EGL/Vulkan
```

The last line it prints should read `HOOPSIM_COLAB_OK 0.2.0 NVIDIA L4 VULKAN`.

**Why the script registers NVIDIA EGL/Vulkan:** Colab ships the NVIDIA GL/EGL libraries in `/usr/lib64-nvidia`
but does not register them, so Blender's EEVEE silently falls back to the `llvmpipe` software renderer and
hoopsim stops with `EEVEE needs a hardware graphics context on this worker; found llvmpipe`. Cycles (CUDA/OptiX)
works either way. If you set the VM up by hand, add the two ICD files exactly as `tools/colab/setup.sh` does.

## 3. Make it fast

| Tip | Effect (measured on the L4) |
| :--- | :--- |
| **Run 3 clips per GPU**: `hoopsim bulk ... --gpus 0 --workers 3` | One clip at a time leaves the GPU mostly idle (17 % mean utilisation): a large share of each clip is CPU work (building rigged bodies, per-frame rig evaluation, label ray casts). Concurrent clips overlap that with other clips' GPU frames. Throughput for 3 s / 720p EEVEE clips with all labels: **1 worker 55 clips/h → 2 workers 92 → 3 workers 113 (2.0×)**; 4 workers gave no further gain (the 12 vCPUs are saturated). |
| **Use EEVEE for volume**, Cycles for hero shots | RGB pass per frame: 1080p EEVEE (4 spp) ~0.5 s; 720p Cycles (20 spp, OptiX + GPU denoise) ~1.1 s. |
| **Bring your own MakeHuman packs** | `files.makehumancommunity.org` sometimes serves at ~20 KB/s (an hour for the packs). Upload `assets/mh_packs/*.zip` from a previous session or Google Drive first; `setup.sh` verifies their sha256 and skips the download. |
| **Keep `assets/humans/` between sessions** | Each body variant is baked once with MPFB (tens of seconds) and cached there; copy the folder to Drive at the end and back at the start. |
| **Keep the session busy** | A VM with no Colab activity can be reclaimed mid-run; write outputs to Drive or copy them back as you go. |

## 4. Where the time goes (one clip)

600-frame 1080p EEVEE clip, one worker:

| Stage | Time | Device |
| :--- | :--- | :--- |
| Simulation + scene randomisation (host Python) | ~10 s | CPU |
| Blender scene build (bodies, hand poses, garments, crowd) | ~68 s (was ~110 s before the hand-pose skinning speedup); shorter clips build faster because hand poses are solved per frame. | CPU |
| ID pass (Workbench, flat instance colours) | ~0.25 s / frame | mostly CPU (per-frame rig evaluation) |
| RGB pass (EEVEE) | ~0.5 s / frame | GPU + CPU |
| Label ray casts (`HOOPSIM_SPLIT_LABELS`, parallel CPU process) | ~0.3 s / frame, overlaps the RGB/ID passes | CPU |
| Label export (COCO, YOLO, MOT, masks, …) | ~27 s, peak RAM 0.77 GB | CPU |

Because most of a clip is CPU-bound Blender work, concurrency (tip 1) is the lever that raises GPU utilisation.
