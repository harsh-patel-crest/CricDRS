"""Local CPU experiment. Run this first, then score_replay.py with the same clip IDs."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "result" / "FullTrack30-v2"
OUT = ROOT / "output" / "small-replay"
WEIGHT = ROOT / "new-models" / "cricket-ball-yolo26s-p2-3frame.pt"


def clips():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clips", nargs="*", type=int, default=[3, 8, 13, 22, 1])
    return parser.parse_args().clips


def video(i):
    return DATA / "data" / "raw-video" / f"raw_{i}.mp4"


def infer(i):
    folder = OUT / str(i)
    folder.mkdir(exist_ok=True, parents=True)
    bundle = folder / f"raw_{i}_bundle.json"
    bundle.unlink(missing_ok=True)
    cmd = [sys.executable, "-u", "run_drs_poc.py", "--video", str(video(i)),
           "--out-dir", str(folder), "--device", "cpu", "--ball-model", str(WEIGHT),
           "--ball-input", "3frame", "--cal-model", str(DATA / "models/calibration.tflite"),
           "--pose-model", str(DATA / "models/yolov8n-pose.pt"), "--allow-estimated", "--check"]
    print(f"Running clip {i}", flush=True)
    with (folder / "pipeline.log").open("w") as log:
        rc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
    if rc not in (0, 2) or not bundle.exists():
        raise RuntimeError(f"See {folder}/pipeline.log")
    result = json.loads(bundle.read_text())
    print(i, result["tracking_result"], result["recovery"].get("visual", {}).get("status"), flush=True)


if __name__ == "__main__":
    for clip in clips():
        infer(clip)
