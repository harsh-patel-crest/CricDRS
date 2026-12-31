"""Check visible deliveries with the local small checkpoint and audit the archived full run."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile

import cv2
from drs_core.ball_input import ball_crop
from drs_core.visual_flight import visual_flight
from drs_core.visual_recovery import record_visual
from drs_core.physics_drs import compute_true_frame_timing

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "result" / "FullTrack30-v2"
WEIGHT = ROOT / "new-models" / "cricket-ball-yolo26s-p2-3frame.pt"
OUT = ROOT / "output" / "visible-26s"
CLIPS = sorted(set(range(1, 31)) - {3, 8, 13, 22})


def raw(i):
    return DATA / "data" / "raw-video" / f"raw_{i}.mp4"


def detect(model, i, earlier):
    cap = cv2.VideoCapture(str(raw(i)))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = [cap.read()[1] for _ in range(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))]
    cap.release()
    timing = compute_true_frame_timing(frames, fps, None)
    # Reuse only the approximate time window. Same central crop on all raw videos.
    start = max(0, min(p["frame"] for p in earlier)-5)
    stop = min(len(frames), max(p["frame"] for p in earlier)+6)
    first = {}
    for idx in range(start, stop, 4):
        batch = range(idx, min(idx+4, stop))
        crops = [ball_crop(frames, t, (104, 304, 616, 816), "3frame") for t in batch]
        results = model.predict(crops, device="cpu", imgsz=512, conf=.04, max_det=5, verbose=False)
        for t, result in zip(batch, results):
            for (x, y, w, h), conf in zip(result.boxes.xywh.tolist(), result.boxes.conf.tolist()):
                first.setdefault(t, []).append(dict(frame=t, u=x+104, v=y+304, conf=conf,
                    bw=w, bh=h, source="winA", sigma=max(1., .25*max(w, h)), t=t/fps))
    report = {}
    record_visual(visual_flight(first, timing), report)
    return dict(start=start, stop=stop, visual=report.get("visual", {}), candidates=first)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    from ultralytics import YOLO
    assert WEIGHT.read_bytes() == (DATA / "models" / WEIGHT.name).read_bytes()
    model = YOLO(str(WEIGHT))
    OUT.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.archive) as z:
        for i in CLIPS:
            name = f"results/clip_{i:02}/26s/raw_{i}_bundle.json"
            b = json.loads(z.read(name))
            assert b["recovery"]["ball_input"] == "3frame"
            dest = OUT / f"{i}.json"
            if args.resume and dest.exists():
                continue
            result = detect(model, i, b["recovery"]["visual"]["points"])
            result["weight_sha256"] = hashlib.sha256(WEIGHT.read_bytes()).hexdigest()
            dest.write_text(json.dumps(result, allow_nan=False))
            print(i, result["visual"].get("status"), len(result["visual"].get("points", [])), flush=True)


if __name__ == "__main__":
    main()
