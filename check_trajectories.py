"""Offline diagnostic on previously measured 3-frame trajectories, without re-inference.

Inputs are benchmark run exports. Reference centres are used only after fitting.
This never assigns DRS verdicts or replaces the original benchmark results.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
from zipfile import ZipFile

import cv2
import numpy as np
from imageio_ffmpeg import get_ffmpeg_exe

from drs_core.elevated import turns
from drs_core.flight_recovery import continuous
from drs_core.physics_drs import RK4DragPhysicsDRS, compute_true_frame_timing
from drs_core.recovery_video import draw_trajectory, label, INK, TEAL, WHITE
from drs_core.trajectory_2d import build_trajectory


def retry(bundle, timing, calibration):
    from drs_core.observed_velocity import retry_visual_fit
    visual = bundle["recovery"]["visual"]
    if bundle.get("drs"):
        return "already accepted"
    if visual["outgoing"] < 3:
        return "short departure"
    cal = dict(calibration)
    for name in ("K", "dist", "rvecs", "tvecs", "valid_pose"):
        cal[name] = np.asarray(cal[name])
    # The compact export retains centres and confidence but omits box sizes.
    chain = [dict(p, conf=p["confidence"], sigma=2.) for p in visual["points"]]
    solver = RK4DragPhysicsDRS(pitch_length_m=cal["pitch_length_m"])
    options = [t for t in turns(chain, cal, timing, solver.pitch_length_m)
               if abs(t[0] - visual["incoming"]) <= 1]
    for split, hit, bounce, _ in sorted(options, key=lambda t: t[3]):
        fit = retry_visual_fit(chain, split, hit, bounce, cal, timing, solver)
        if fit is not None:
            return "retry passed"
    if not continuous(cal, chain[0]["frame"], chain[-1]["frame"]):
        return "camera discontinuity"
    return "retry rejected" if options else "no supported turn"


def write_segment(proc, i, frames, fps, track, visual):
    h, w = frames[0].shape[:2]
    # Letterbox to a common output canvas without changing the aspect ratio.
    scale = min(540/w, 960/h)
    width, height = round(w*scale), round(h*scale)
    x, y = (540-width)//2, 68+(960-height)//2
    points = {p["frame"]: p for p in track["points"]}
    frames_seen = [p["frame"] for p in visual["points"]]
    first = max(0, min(frames_seen)-round(.15*fps))
    last = min(len(frames)-1, max(frames_seen)+round(.1*fps))
    titles = {"incoming":"Incoming only", "rebound":"Possible bounce", "insufficient":"Insufficient evidence"}
    for f in range(first, last+1):
        canvas = np.full((1080,540,3), INK, np.uint8)
        img = canvas[y:y+height,x:x+width]
        img[:] = cv2.resize(frames[f],(width,height),interpolation=cv2.INTER_AREA)
        draw_trajectory(img, f, points, scale, track["bounce_frame"])
        label(canvas, f"Clip {i:02}    /    {titles[track['status']]}", (16,29), 508, TEAL, .73)
        label(canvas, f"26s    /    Three frames    /    2D only    /    Frame {f}", (16,53),508,WHITE,.48)
        label(canvas, "Teal   fitted path      Gold   interpolation      White   possible bounce",
              (16,1059),508,WHITE,.5)
        copies = max(1, round(90/fps)) + (24 if f == last else 0)
        proc.stdin.write(canvas.tobytes()*copies)


def evaluate(args, z, proc):
    rows = []
    selected = sorted(int(r["clip"]) for r in csv.DictReader(z.read("results/clips.csv").decode().splitlines())
                      if r["model"] == "26s" and int(r["clip"]) not in args.exclude)
    for i in selected:
        bundle = json.loads(z.read(f"results/clip_{i:02}/26s/raw_{i}_bundle.json"))
        report = bundle["recovery"]
        assert report["ball_input"] == "3frame" and not report.get("lens")
        cap = cv2.VideoCapture(str(args.videos / f"raw_{i}.mp4"))
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = [cap.read()[1] for _ in range(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))]
        cap.release()
        timing = compute_true_frame_timing(frames, fps, None)
        h, w = frames[0].shape[:2]
        visual = report["visual"]
        if args.retry:
            cal = bundle.get("calibration") or json.loads((args.out/f"raw_{i}_calibration.json").read_text())
            outcome = retry(bundle, timing, cal)
            rows.append(dict(clip=i, original=bundle["tracking_result"], physics=outcome))
            print(i, outcome, flush=True)
            continue
        track = build_trajectory(visual, timing, w, h)
        if proc:
            write_segment(proc, i, frames, fps, track, visual)
        (args.out/f"track_{i}.json").write_text(json.dumps(track, allow_nan=False))
        rows.append(dict(clip=i, original=bundle["tracking_result"], path=track["status"],
                         turn=track["bounce_frame"], fitted=len(track["points"]),
                         interpolated=sum(p["interpolated"] for p in track["points"])))
        print(i, track["status"], flush=True)

    labels = list(csv.DictReader(z.read("labels.csv").decode().splitlines()))
    for row in rows if not args.retry else []:
        i = row["clip"]
        refs = {int(p["frame"]):(float(p["x"]),float(p["y"])) for p in labels if int(p["clip"]) == i}
        points = json.loads((args.out/f"track_{i}.json").read_text())["points"]
        row["references"] = len(refs)
        row["within_5px"] = sum(p["frame"] in refs and math.dist((p["u"],p["v"]),refs[p["frame"]]) <= 5
                                for p in points)
    if rows:
        with (args.out/("retry.csv" if args.retry else "paths.csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("videos", type=Path)
    parser.add_argument("--exclude", type=int, nargs="*", default=[])
    parser.add_argument("--out", type=Path, default=Path("output/trajectory-check"))
    parser.add_argument("--retry", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with ZipFile(args.archive) as z:
        if args.retry:
            evaluate(args, z, None)
        else:
            cmd = [get_ffmpeg_exe(), "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                   "-s", "540x1080", "-r", "30", "-i", "-", "-an", "-c:v", "libx264", "-threads", "2",
                   "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                   str(args.out / "trajectories.mp4")]
            with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
                evaluate(args, z, proc)
            if proc.returncode:
                raise RuntimeError("Trajectory encoding failed")
