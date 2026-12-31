"""Render only measured 26s observations and compare them with the benchmark fit."""
import csv
import json
import math
import subprocess
import sys
from zipfile import ZipFile

import cv2
import numpy as np

from visible_check import CLIPS, OUT, raw


def records(z):
    rows = {int(r["clip"]): r for r in csv.DictReader(z.read("results/clips.csv").decode().splitlines())
            if r["model"] == "26s" and int(r["clip"]) in CLIPS}
    assert sorted(rows) == CLIPS
    for i in CLIPS:
        bundle = json.loads(z.read(f"results/clip_{i:02}/26s/raw_{i}_bundle.json"))
        assert bundle["tracking_result"] == rows[i]["pipeline"]
        assert bundle["recovery"]["ball_input"] == "3frame"
        yield i, rows[i], bundle


def dots(img, points, t, color):
    previous = None
    for p in sorted(points, key=lambda p:p["frame"]):
        f = p["frame"]
        if f > t:
            break
        xy = (round(p["u"])-104, round(p["v"])-304)
        if previous and previous[0]+1 == f:
            cv2.line(img, previous[1], xy, color, 3, cv2.LINE_AA)
        cv2.circle(img, xy, 4, color, -1, cv2.LINE_AA)
        if f == t:
            cv2.circle(img, xy, 12, color, 2, cv2.LINE_AA)
        previous = f, xy


def reel(z, local=False):
    path = OUT / ("local-vs-gpu.mp4" if local else "visible-vs-fit.mp4")
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", "1040x640", "-r", "12", "-i", "-", "-an", "-c:v", "libx264", "-threads", "2",
           "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    total = 0
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i, row, bundle in records(z):
            r = bundle["recovery"]
            assert not r.get("lens")
            pts = r["visual"]["points"]
            fit = (bundle.get("drs") or {}).get("inliers", r.get("incoming_pixels", []))
            if local:
                fit = pts
                pts = json.loads((OUT / f"{i}.json").read_text())["visual"]["points"]
            window = pts + fit if local else pts
            cap = cv2.VideoCapture(str(raw(i)))
            start = max(0, min(p["frame"] for p in window)-4)
            end = min(int(cap.get(7))-1, max(p["frame"] for p in window)+4)
            cap.set(1, start)
            for t in range(start, end+1):
                ok, img = cap.read()
                if not ok:
                    raise IOError(i)
                view = np.full((640,1040,3), (30,24,20), np.uint8)
                for x, points, color in ((4, pts, (168,231,33)), (524, fit, (60,185,255))):
                    panel = view[80:592, x:x+512]
                    panel[:] = img[304:816,104:616]
                    dots(panel, points, t, color)
                title = "Accepted 3D inliers" if bundle.get("drs") else "Incoming fit only"
                if local:
                    title = "GPU visual track"
                for x,y,msg,c in [(16,31,f"CLIP {i:02}     26s  /  3 frames     GPU {row['pipeline']}     F{t}",(250,250,250)),
                                  (16,66,"Local 26s visual track" if local else "Visual track",(168,231,33)), (536,66,title,(60,185,255)),
                                  (16,624,"Observations only   /   Gaps left open   /   No LBW decision",(195,195,195))]:
                    cv2.putText(view,msg,(x,y),0,.7,c,2,cv2.LINE_AA)
                copies = 12 if t == end else 1
                proc.stdin.write(view.tobytes()*copies)
                total += copies
            cap.release()
        proc.stdin.close()
    assert proc.returncode == 0
    check = cv2.VideoCapture(str(path))
    assert int(check.get(7)) == total
    check.release()
    print(path, total)


def report(z):
    labels = list(csv.DictReader(z.read("labels.csv").decode().splitlines()))
    tests = json.loads((OUT/"probe.json").read_text())
    trims = json.loads((OUT/"trim.json").read_text())
    result = []
    for i, row, bundle in records(z):
        local = json.loads((OUT/f"{i}.json").read_text())
        r = bundle["recovery"]
        v = r["visual"]
        refs = {int(p["frame"]):(float(p["x"]),float(p["y"])) for p in labels if int(p["clip"]) == i}

        def hits(points):
            return len({p["frame"] for p in points if p["frame"] in refs
                        and math.dist((p["u"], p["v"]),refs[p["frame"]]) <= 5})

        assert hits(v["points"]) == int(row["visual_hits"])
        result.append(dict(clip=i, status=row["pipeline"], refs=len(refs),
            gpu_visual=hits(v["points"]), gpu_fit=int(row["track_hits"]),
            gpu_post=v["outgoing"], visual_turn=v.get("bounce_frame"),
            first_physics_turn=r.get("initial_bounce_frame"),
            local_detector=hits([p for ps in local["candidates"].values() for p in ps]),
            local_visual=hits(local["visual"].get("points", [])),
            local_post=local["visual"].get("outgoing",0),
            final_reason=row["reason"], visual_retry_error=r.get("turn_fit_failure"),
            replay=tests[str(i)], trim_retry=trims.get(str(i))))
    with (OUT/"visible.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f,fieldnames=result[0])
        writer.writeheader()
        writer.writerows(result)
    for k in ("refs","gpu_visual","gpu_fit","local_detector","local_visual"):
        print(k,sum(r[k] for r in result))


if __name__ == "__main__":
    with ZipFile(sys.argv[1]) as archive:
        if "--reel" in sys.argv:
            reel(archive, local="--local" in sys.argv)
        else:
            report(archive)
