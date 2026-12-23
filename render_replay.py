"""Re-encode an analyzed delivery using the original clip and its saved pose."""
import argparse
import json
from pathlib import Path

import cv2

from drs_core.portrait import render_broadcast_drs_video
from drs_core.bundle import check_bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width", type=int, default=1080)
    args = parser.parse_args()
    try:
        data = json.loads(args.bundle.read_text(encoding="utf8"))
        check_bundle(data, args.video)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))
    cal = data["calibration"]
    drs = data["drs"]
    if args.width < 180 or args.width % 18:
        parser.error("Width must be a multiple of 18 and at least 180")
    if args.output.resolve() in (args.video.resolve(), args.bundle.resolve()):
        parser.error("Use a separate path for the replay.")
    cap = cv2.VideoCapture(str(args.video))
    frames = []
    try:
        if not cap.isOpened():
            raise FileNotFoundError(args.video)
        if abs(cap.get(cv2.CAP_PROP_FPS) - data["timing"]["nominal_fps"]) > .05:
            parser.error("Frame rate differs from the analyzed video.")
        for _ in range(drs["impact_frame"] + 1):
            ok, frame = cap.read()
            if not ok:
                parser.error("Video ended before the saved impact frame.")
            if frame.shape[:2] != (cal["H"], cal["W"]):
                parser.error("Video dimensions differ from the analyzed video.")
            frames.append(frame)
    finally:
        cap.release()
    render_broadcast_drs_video(frames, cal, data["timing"], drs, args.output, out_width=args.width)
    print(args.output)


if __name__ == "__main__":
    main()
