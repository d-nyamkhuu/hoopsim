"""Build the native-cadence defender and off-ball comparison from the saved NBA reference study."""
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
from sim2rim.camera import project
from sim2rim.core.skeleton import J
from tools.review_nba_frames import PLAYS, source_timestamps

# Pairs match basketball roles across the two camera views. Both simulations
# keep their player IDs from the original seeded possession.
ROLES = {
    "doncic": [(0, "Primary defender · white in the broadcast"), (6, "Perimeter spacer · dark jersey")],
    "james": [(6, "Paint helper · red #7"), (3, "Off-ball lane runner · dark jersey")],
    "jokic": [(5, "Chasing defender · black #31"), (7, "Weak-side defender · black #24")],
}
CUES = {
    "doncic": [(182, "Watch the defender slide with the drive."),
               (198, "Watch the outside plant as the shooter steps back."),
               (211, "The defender closes with a high hand. The spacer holds the perimeter."),
               (224, "Watch the defender land and the spacer react to the release.")],
    "james": [(190, "The helper retreats while the off-ball runner enters the lane."),
              (206, "The helper plants and turns to the drive. The runner continues inside."),
              (222, "Bodies overlap at the rim. Follow the hips where the feet disappear.")],
    "jokic": [(173, "Both defenders sprint back as the outlet arrives."),
              (203, "The nearer defender closes. The second defender takes the inside lane."),
              (219, "The chaser rises for the contest. The second defender checks his stride.")],
}
INSTRUCTIONS = ("The left column is the broadcast. The middle and right columns follow the same "
                "simulated players before and after the changes. Crop motion follows each player. "
                "Use court markings to judge a plant. Arrow keys step one native frame at a time.")
FONT = ImageFont.truetype("DejaVuSans.ttf", 17)


class Run:
    def __init__(self, path):
        self.path = path
        self.scene = json.loads((path / "scene.json").read_text())
        self.shot = next(e for e in self.scene["events"] if e["type"] == "shot")
        with np.load(path / "gt.npz") as z:
            for name in ("cam_K", "cam_R", "cam_t", "pos", "vel", "joints", "airborne", "cut"):
                setattr(self, name, z[name])
        self.floor_z = np.percentile(self.joints[..., 2], 1, axis=0)

    def subject(self, frame, pid, image):
        xy = self.pos[frame, pid]
        xyz = [(*xy, 0), (*xy, self.scene["people_meta"][pid]["height"]), self.joints[frame, pid, J["spine"]]]
        uv, _ = project(self.cam_K[frame], self.cam_R[frame], self.cam_t[frame], xyz)
        height = max(20, np.linalg.norm(uv[1] - uv[0]))
        return crop(image, uv[2], height * 1.6)

    def motion(self, frame, pid):
        relative = self.pos[frame, self.shot["player"]] - self.pos[frame, pid]
        gap = np.linalg.norm(relative)
        velocity = self.vel[frame, pid]
        values = [gap, np.linalg.norm(velocity), velocity @ relative / max(gap, 1e-6)]
        for side in ("l", "r"):
            ends = [J[f"{side}_heel"], J[f"{side}_toe"]]
            shoe = self.joints[max(0, frame-1):frame+1, pid][:, ends]
            down = shoe[..., 2].max(axis=0) <= self.floor_z[pid, ends] + 0.004
            planted = (frame > 0 and not self.cut[frame] and not self.airborne[frame-1:frame+1, pid].any())
            travel = np.linalg.norm(shoe[-1, :, :2] - shoe[0, :, :2], axis=1)
            values.append(travel[down].min() if planted and down.any() else None)
        return values


def reference_ankles(key, role, row, registration):
    """Pixels in the first source view. Suppress occlusions even for confident detections."""
    n = row["frame"]
    hidden = ((key == "doncic" and role == 1)
              or (key == "james" and n >= (221 if role == 0 else 227))
              or (key == "jokic" and role == 0 and n >= 219))
    joints = row["actors"][role]["joints"]
    result = []
    for index in (15, 16):
        if hidden or joints is None or joints[index][2] < 0.80:
            result.extend(["", ""])
        else:
            xy = registration @ [*joints[index][:2], 1.0]
            result.extend(np.round(xy[:2] / xy[2], 2))
    return result


def crop(image, center, span):
    half = np.array([340 / 202, 1.0]) * span / 2
    bounds = tuple(np.r_[center - half, center + half].round().astype(int))
    return image.crop(bounds).resize((340, 202), Image.Resampling.LANCZOS)


def build(base, play):
    key = play["key"]
    work = base / "offball_study"
    rows = json.loads((work / f"{key}-tracks.json").read_text())
    registration = np.array(json.loads((work / f"{key}-court.json").read_text())["to_first_frame"])
    runs = [Run(base / folder / "native" / play["new"]) for folder in ("frame_study", "offball_study")]
    first, last = rows[0]["frame"], rows[-1]["frame"]
    fps = float(Fraction(play["rate"]))
    path = base / "sources" / f"{key}.mp4"
    stamps = source_timestamps(path)
    if ([r["frame"] for r in rows] != list(range(first, last + 1))
            or not np.allclose(np.diff(stamps[first:last+1]), 1 / fps, rtol=0, atol=2e-5)
            or any(abs(r.scene["fps"] - fps) > 1e-5 for r in runs)):
        raise ValueError(f"Source or render cadence mismatch in {key}")
    dest = work / "review" / key
    dest.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-threads", "1", "-i", str(path), "-vf",
           f"select=between(n\\,{first}\\,{last}),scale=1280:720", "-vsync", "0", "-frames:v", str(len(rows)),
           "-threads", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as reader, (dest / "frames.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        columns = []
        for role in ("defender", "off_ball"):
            columns.extend(f"broadcast_{role}_{foot}_ankle_{axis}_px" for foot in ("l", "r") for axis in ("x", "y"))
            columns.extend(f"{stage}_{role}_{field}" for stage in ("previous", "updated")
                           for field in ("shooter_gap_m", "speed_mps", "velocity_toward_shooter_mps",
                                         "l_contact_travel_m", "r_contact_travel_m"))
        writer.writerow(["source_frame", "source_pts_s", "previous_frame", "updated_frame", *columns])
        for index, row in enumerate(rows):
            n = row["frame"]
            buf = reader.stdout.read(1280 * 720 * 3)
            if len(buf) != 1280 * 720 * 3 or abs(row["t"] - stamps[n]) > 2e-5:
                raise ValueError(f"Missing or misaligned source frame {n}")
            ref = Image.frombytes("RGB", (1280, 720), buf)
            ids = [r.shot["frame"] + n - play["release"] for r in runs]
            images = []
            for r, i in zip(runs, ids):
                with Image.open(r.path / "frames" / f"rgb_{i + 1:04d}.jpg") as im:
                    images.append(im.convert("RGB"))
            board = Image.new("RGB", (1040, 590), "#151a20")
            d = ImageDraw.Draw(board)
            d.text((8, 4), play["title"], font=FONT)
            d.text((580, 4), f"Broadcast frame {n}     Release {(n-play['release'])/fps:+.3f} s", font=FONT)
            for col, label in enumerate(("Broadcast", "Previous simulation", "Updated simulation")):
                d.text((8 + col*347, 32), label, font=FONT, fill="#b8d7df")
            values = []
            for role, (pid, label) in enumerate(ROLES[key]):
                y = 66 + role*243
                d.text((8, y-10), label, font=FONT)
                guide = np.array(row["actors"][role]["guide"])
                tiles = [crop(ref, guide, 320 if key != "james" else 265)]
                values.extend(reference_ankles(key, role, row, registration[index]))
                for r, i, im in zip(runs, ids, images):
                    tiles.append(r.subject(i, pid, im))
                    values.extend("" if v is None else round(float(v), 4) for v in r.motion(i, pid))
                for col, im in enumerate(tiles):
                    board.paste(im, (4 + col*347, y + 14))
            cue = next(c for start, c in reversed(CUES[key]) if start <= n)
            d.text((8, 552), cue, font=FONT, fill="#dce8ea")
            board.save(dest / f"{index:04d}.jpg", quality=90, subsampling=0)
            writer.writerow([n, f"{stamps[n]:.6f}", *ids, *values])
        if reader.wait():
            raise RuntimeError(f"Failed to decode {path}")
    return dict(key=key, title=play["title"], first=first, count=len(rows), shot=play["release"]-first,
                rate=fps, url=play["url"], simStart=runs[1].shot["frame"]+first-play["release"],
                instructions=INSTRUCTIONS, alt="Broadcast, previous and updated simulations of a defender and an off-ball player")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    base = p.parse_args().base
    catalogue = [build(base, play) for play in PLAYS]
    dest = base / "offball_study" / "review"
    template = Path(__file__).with_name("nba_frame_review.html").read_text()
    (dest / "index.html").write_text(template.replace("__PLAYS__", json.dumps(catalogue)))
    args, filters = [], []
    for i, (play, item) in enumerate(zip(PLAYS, catalogue)):
        args.extend(["-threads", "1", "-framerate", play["rate"], "-i", str(dest / play["key"] / "%04d.jpg")])
        filters.append(f"[{i}:v]trim=end_frame={item['count']},setpts=2*PTS,fps=60000/1001,setsar=1[v{i}]")
    filters.append("[v0][v1][v2]concat=n=3:v=1:a=0[out]")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args, "-filter_complex_threads", "2", "-filter_complex",
                    ";".join(filters), "-map", "[out]", "-an", "-threads", "4", "-c:v", "libx264", "-crf", "18",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dest / "defenders-and-off-ball.mp4")], check=True)


if __name__ == "__main__":
    main()
