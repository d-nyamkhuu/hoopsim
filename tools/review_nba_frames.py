"""Build the offline, frame-steppable comparison from the saved broadcasts and renders.

Usage: python tools/review_nba_frames.py out/_dev/nba_reference
The 'native' runs must use the source frame rates listed in docs/nba-references.md.
"""

import argparse
import csv
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hoopsim.camera import project
from hoopsim.core.skeleton import J

# The release frame is an observational anchor. The knots track the shooter in
# a 320x180 view and guide only the magnifier. They never steer the simulation.
PLAYS = [
    dict(
        key="doncic",
        title="Dončić · Step-back three",
        old="stepback_final",
        new="stepback_three",
        release=223,
        rate="30000/1001",
        source="NBA",
        url="https://www.youtube.com/watch?v=Um7BqBdelcc",
        knots=[
            (150, 66, 108),
            (165, 62, 101),
            (180, 70, 103),
            (187, 79, 103),
            (195, 82, 110),
            (202, 78, 111),
            (210, 72, 108),
            (217, 72, 106),
            (225, 72, 99),
            (232, 73, 99),
            (240, 72, 104),
            (247, 66, 111),
            (255, 61, 112),
            (268, 49, 112),
            (283, 34, 112),
        ],
        cues=[
            (150, "Probe and change hands"),
            (192, "Plant and step back across the arc"),
            (208, "Gather and lift"),
            (223, "Release and drift away from the defender"),
            (239, "Land and recover balance"),
        ],
    ),
    dict(
        key="james",
        title="James · Running bank shot",
        old="running_bank",
        new="running_bank",
        release=230,
        rate="30000/1001",
        source="ESPN",
        url="https://www.youtube.com/watch?v=Rfsj8zHNfls",
        knots=[
            (165, 75, 65),
            (172, 87, 67),
            (180, 93, 67),
            (187, 100, 70),
            (195, 116, 68),
            (202, 128, 67),
            (210, 134, 69),
            (217, 148, 68),
            (222, 150, 67),
            (226, 145, 66),
            (230, 143, 66),
            (234, 139, 75),
            (239, 139, 80),
            (244, 140, 87),
            (250, 140, 84),
            (255, 141, 85),
            (262, 137, 89),
            (269, 146, 96),
        ],
        cues=[
            (0, "Advance up the far side"),
            (195, "Carry the ball down the far wing"),
            (215, "Running gather outside the far edge of the paint"),
            (230, "High, one-handed release"),
            (244, "Continue toward the baseline as the ball approaches the glass"),
        ],
    ),
    dict(
        key="jokic",
        title="Jokić to Murray · Outlet and jumper",
        old="outlet_final",
        new="outlet_break",
        release=241,
        rate="60000/1001",
        source="Dunk Game",
        url="https://www.youtube.com/watch?v=7q6G6RG9IZY",
        knots=[
            (150, 239, 94),
            (165, 216, 96),
            (174, 215, 93),
            (182, 217, 93),
            (190, 219, 94),
            (199, 220, 94),
            (208, 218, 94),
            (216, 200, 87),
            (225, 184, 79),
            (234, 167, 73),
            (240, 161, 78),
            (246, 151, 77),
            (253, 149, 82),
            (260, 144, 85),
            (270, 147, 89),
            (285, 146, 88),
            (300, 137, 88),
        ],
        cues=[
            (0, "Throw downcourt to the sprinting receiver"),
            (173, "Reach high for the outlet"),
            (183, "Turn and lower the ball into the shooting pocket"),
            (208, "Lift from the gather"),
            (241, "Release over the closing defender"),
            (260, "Land near the baseline"),
        ],
    ),
]


def font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


TITLE, LABEL = font(20), font(16)


class Render:
    def __init__(self, directory):
        self.directory = directory
        self.scene = json.loads((directory / "scene.json").read_text())
        self.shot = next(e for e in self.scene["events"] if e["type"] == "shot")
        self.pid = self.shot["player"]
        self.height = self.scene["people_meta"][self.pid]["height"]
        with np.load(directory / "gt.npz") as gt:
            self.positions = gt["pos"][:, self.pid]
            self.joints = gt["joints"][:, self.pid]
            self.lens = gt["dist_coeffs"] if "dist_coeffs" in gt else [None] * len(self.joints)
            self.K, self.R, self.t = (gt[name] for name in ("cam_K", "cam_R", "cam_t"))

    def torso_inclination(self, i):
        landmarks = [J[name] for name in ("l_shoulder", "r_shoulder", "l_hip", "r_hip")]
        uv, _ = project(self.K[i], self.R[i], self.t[i], self.joints[i, landmarks], self.lens[i])
        axis = uv[:2].mean(axis=0) - uv[2:].mean(axis=0)
        return np.degrees(np.arctan2(abs(axis[0]), -axis[1]))

    def read(self, i):
        with Image.open(self.directory / "frames" / f"rgb_{i + 1:04d}.jpg") as f:
            im = f.convert("RGB")
        pos = self.positions[i]
        points = [(*pos, 0), (*pos, self.height), self.joints[i, 1]]
        uv, _ = project(self.K[i], self.R[i], self.t[i], points, self.lens[i])
        span = max(16, np.linalg.norm(uv[1] - uv[0])) * 1.64
        detail = crop(im, uv[2], span)
        return im, detail


def crop(im, center, span):
    w, h = 340, 204
    half = np.array([w / h, 1.0]) * span / 2
    bounds = tuple(np.r_[center - half, center + half].round().astype(int))
    return im.crop(bounds).resize((w, h), Image.Resampling.LANCZOS)


def source_timestamps(path):
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-threads",
            "1",
            "-select_streams",
            "v:0",
            "-show_frames",
            "-show_entries",
            "frame=best_effort_timestamp_time",
            "-of",
            "json",
            str(path),
        ]
    )
    return [float(f["best_effort_timestamp_time"]) for f in json.loads(raw)["frames"]]


def build(base, play):
    work = base / "frame_study"
    old, new = Render(base / play["old"]), Render(work / "native" / play["new"])
    path = base / "sources" / (play["key"] + ".mp4")
    times = source_timestamps(path)
    fps = float(Fraction(play["rate"]))
    count = new.scene["n_frames"]
    first = play["release"] - new.shot["frame"]
    last = first + count - 1
    if first < 0 or last >= len(times) or abs(new.scene["fps"] - fps) > 1e-5:
        raise ValueError("The source does not cover a full native-rate recreation")
    ts = np.array(times[first : last + 1])
    if not np.allclose(np.diff(ts), 1 / fps, rtol=0, atol=2e-5):
        raise ValueError("Source cadence changed within the play")
    dest = work / "review" / play["key"]
    dest.mkdir(parents=True, exist_ok=True)
    guide = np.array(play["knots"])
    inclinations = {}
    angle_file = work / "stepback-lean.csv"
    if play["key"] == "doncic" and angle_file.is_file():
        with angle_file.open(newline="") as table:
            inclinations = {int(row["source_frame"]): row for row in csv.DictReader(table)}
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-threads",
        "2",
        "-i",
        str(path),
        "-vf",
        f"select=between(n\\,{first}\\,{last}),scale=1280:720",
        "-vsync",
        "0",
        "-frames:v",
        str(count),
        "-an",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-threads",
        "1",
        "pipe:1",
    ]
    with (
        subprocess.Popen(cmd, stdout=subprocess.PIPE) as reader,
        (dest / "frames.csv").open("w", newline="") as table,
    ):
        writer = csv.writer(table)
        writer.writerow(
            [
                "source_frame",
                "source_pts_s",
                "relative_to_release_s",
                "previous_frame",
                "updated_frame",
                "reference_cue",
            ]
        )
        for i, t in enumerate(ts):
            buf = reader.stdout.read(1280 * 720 * 3)
            if len(buf) != 1280 * 720 * 3:
                raise IOError(f"Missing source frame {first + i}")
            ref = Image.frombytes("RGB", (1280, 720), buf)
            n = first + i
            delta = t - times[play["release"]]
            b = old.shot["frame"] + round(delta * old.scene["fps"])
            has_old = 0 <= b < old.scene["n_frames"]
            full, detail = new.read(i)
            board = Image.new("RGB", (1040, 590), "#151a20")
            d = ImageDraw.Draw(board)
            cue = next((c for lower, c in reversed(play["cues"]) if n >= lower), play["cues"][0][1])
            d.text((10, 5), play["title"], font=TITLE, fill="white")
            d.text(
                (460, 9),
                f"Source {n}    •    {t:.3f} s    •    Release {delta:+.3f} s",
                font=LABEL,
                fill="#cbd7df",
            )
            for x, img in ((0, ref), (520, full)):
                board.paste(img.resize((520, 292), Image.Resampling.LANCZOS), (x, 35))
            if guide[0, 0] <= n <= guide[-1, 0]:
                center = 4 * np.array([np.interp(n, guide[:, 0], guide[:, j]) for j in (1, 2)])
                span = {"doncic": 275, "james": 325, "jokic": 365}[play["key"]]
                board.paste(crop(ref, center, span), (0, 354))
            else:
                d.text((18, 431), "See broadcast wide view above", font=LABEL, fill="#aab7bf")
            if has_old:
                board.paste(old.read(b)[1], (350, 354))
            else:
                d.text((366, 431), "Outside previous clip", font=LABEL, fill="#aab7bf")
            board.paste(detail, (700, 354))
            for x, caption in [
                (5, play["source"] + " · shooter"),
                (355, f"Previous · frame {b}" if has_old else "Previous"),
                (705, f"Updated · frame {i}"),
            ]:
                d.text((x, 330), caption, font=LABEL, fill="#e4edf4")
            d.text((10, 563), cue, font=LABEL, fill="white")
            if n in inclinations:
                row = inclinations[n]
                previous = f"{old.torso_inclination(b):.0f}°" if has_old else "—"
                d.text(
                    (520, 563),
                    f"Torso tilt   NBA {float(row['broadcast_deg']):.0f}°   ·   "
                    f"Previous {previous}   ·   Updated {new.torso_inclination(i):.0f}°",
                    font=LABEL,
                    fill="#a9dbd9",
                )
            board.save(dest / f"{i:04d}.jpg", quality=85, subsampling=0)
            writer.writerow([n, f"{t:.6f}", f"{delta:.6f}", b if has_old else "", i, cue])
        if reader.wait() != 0:
            raise RuntimeError("Failed to decode the source")
    return dict(
        key=play["key"],
        title=play["title"],
        count=count,
        rate=fps,
        first=first,
        shot=new.shot["frame"],
        url=play["url"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    args = parser.parse_args()
    catalogue = [build(args.base, p) for p in PLAYS]
    template = Path(__file__).with_name("nba_frame_review.html").read_text()
    (args.base / "frame_study" / "review" / "index.html").write_text(
        template.replace("__PLAYS__", json.dumps(catalogue))
    )
    review = args.base / "frame_study" / "review"
    inputs, filters = [], []
    for i, (play, clip) in enumerate(zip(PLAYS, catalogue)):
        inputs.extend(
            ["-threads", "1", "-framerate", play["rate"], "-i", str(review / play["key"] / "%04d.jpg")]
        )
        filters.append(f"[{i}:v]trim=end_frame={clip['count']},fps=60000/1001,setsar=1[v{i}]")
    streams = "".join(f"[v{i}]" for i in range(len(catalogue)))
    filters.append(f"{streams}concat=n={len(catalogue)}:v=1:a=0[out]")
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            *inputs,
            "-filter_complex_threads",
            "2",
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[out]",
            "-an",
            "-threads",
            "4",
            "-r",
            "60000/1001",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "19",
            "-preset",
            "veryfast",
            "-movflags",
            "+faststart",
            str(review / "comparison.mp4"),
        ],
        check=True,
    )
