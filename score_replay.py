"""Score the estimator separately from the detector and original physics verdict."""
import csv
import json
import math
import subprocess

import cv2

from drs_core.replay_estimate import estimate_replay
from run_small_replay import DATA, OUT, clips, video


def render(i, observed, result, status, fps, size, count):
    """Show only the trail available by each frame, then hold for review."""
    cap = cv2.VideoCapture(str(video(i)))
    dest = OUT / str(i) / "replay.mp4"
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt",
           "bgr24", "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-",
           "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dest)]
    points = {p["frame"]: p for p in observed}
    estimates = {p["frame"]: p for p in result["estimated"]}
    assert not points.keys() & estimates.keys()
    trail = points | estimates
    label = {
        "no_bounce_candidate": "No rebound seen",
        "rebound": "Possible rebound",
        "insufficient_evidence": "Inconclusive",
    }[result["mode"]]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for frame in range(count):
            ok, img = cap.read()
            if not ok:
                raise IOError(f"Cannot decode clip {i}, frame {frame}")
            cv2.rectangle(img, (0, 0), (size[0], 124), (26, 24, 20), -1)
            lines = [f"Clip {i}   /   26s   /   frame {frame}   /   DRS {status}",
                     f"2D replay   /   {label}   /   unverified",
                     "Solid teal = detector     Dashed gold = estimate"]
            for n, line in enumerate(lines):
                cv2.putText(img, line, (16, 33 + 36*n), cv2.FONT_HERSHEY_SIMPLEX,
                            .68, (245, 245, 245), 2, cv2.LINE_AA)
            prev = None
            for t in sorted(trail):
                if t > frame:
                    break
                p = trail[t]
                xy = (round(p["u"]), round(p["v"]))
                gold, teal = (0, 195, 255), (170, 225, 15)
                if prev is not None and t-1 in trail:
                    if t in estimates or t-1 in estimates:
                        mid = tuple(round((a+b)/2) for a, b in zip(prev, xy))
                        cv2.line(img, prev, mid, gold, 4, cv2.LINE_AA)
                    else:
                        cv2.line(img, prev, xy, teal, 4, cv2.LINE_AA)
                cv2.circle(img, xy, 4, gold if t in estimates else teal, 1 if t in estimates else -1)
                prev = xy
            proc.stdin.write(img.tobytes())
            if trail and frame == max(trail):
                for _ in range(round(fps)):
                    proc.stdin.write(img.tobytes())
        proc.stdin.close()
    cap.release()
    if proc.returncode:
        raise RuntimeError(f"Could not encode {dest}")
    check = cv2.VideoCapture(str(dest))
    assert int(check.get(cv2.CAP_PROP_FRAME_COUNT)) == count + (round(fps) if trail else 0)
    check.release()


def evaluate(i):
    folder = OUT / str(i)
    bundle = json.loads((folder / f"raw_{i}_bundle.json").read_text())
    recovery = bundle["recovery"]
    assert recovery["ball_input"] == "3frame"
    points = recovery.get("visual", {}).get("points", [])
    cap = cv2.VideoCapture(str(video(i)))
    fps = cap.get(cv2.CAP_PROP_FPS)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    size = tuple(int(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    replay = estimate_replay(points, fps, count)
    status = bundle["tracking_result"]
    render(i, points, replay, status, fps, size, count)

    # Only score after generating the actual replay. This tests the estimator
    # on a truncated offline track, not the detector on an unseen video.
    with (DATA / "labels.csv").open(newline="") as f:
        refs = {int(r["frame"]): (float(r["x"]), float(r["y"]))
                for r in csv.DictReader(f) if int(r["clip"]) == i}
    hidden = sorted(refs)[-3:]
    prefix = [p for p in points if p["frame"] < hidden[0]]
    trial = estimate_replay(prefix, fps, count)

    def errors(samples, frames):
        xy = {p["frame"]: (p["u"], p["v"]) for p in samples}
        return {t: math.dist(xy[t], refs[t]) if t in xy else None for t in frames}

    measured = errors(points, refs)
    predicted = errors(trial["estimated"], hidden)
    details = dict(observations=points, replay=replay, reference_errors_px=measured,
                   masked_replay=trial, masked_errors_px=predicted, drs=status)
    (folder / "review.json").write_text(json.dumps(details, indent=2, allow_nan=False))
    def hits(d):
        return sum(v is not None and v <= 5 for v in d.values())

    return dict(clip=i, drs=status, mode=replay["mode"], turn=replay["bounce_frame"],
                observed=len(points), estimated=len(replay["estimated"]),
                visual_hits=hits(measured), references=len(refs), masked_hits=hits(predicted),
                predicted=sum(v is not None for v in predicted.values()), masked=len(hidden))


if __name__ == "__main__":
    rows = []
    for clip in clips():
        rows.append(evaluate(clip))
        print(rows[-1], flush=True)
    with (OUT / "scores.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
