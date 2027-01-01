"""Calibrate a fixed, full-pitch side camera from one reference image."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from detect import DEFAULT_MODEL, detect
from geometry import DEFAULT_PITCH_LENGTH, landmarks, solve

HERE = Path(__file__).resolve().parent
INK, MINT, AMBER, WHITE = (36, 28, 14), (190, 251, 46), (55, 155, 255), (255, 255, 255)


def draw_points(image, points, *, projected=False):
    """Draw small observed markers or an amber outline for the diagnostic fit."""
    width = image.shape[1]
    radius = max(2, round(width/540))
    stroke = max(1, round(width/1400))

    def color(key):
        if projected:
            return AMBER
        return WHITE if key.startswith(("bowling_", "popping_")) else MINT

    for end in ("left.", "right."):
        for a, b in [("base", "top"), ("bowling_front", "bowling_back"),
                     ("popping_front", "popping_back"), ("bowling_back", "popping_back"),
                     ("bowling_front", "popping_front")]:
            if end+a in points and end+b in points:
                pair = [tuple(np.rint(points[end+k]).astype(int)) for k in (a, b)]
                tint = color(a)
                thickness = 2*stroke if tint == WHITE else stroke
                cv2.line(image, *pair, INK, thickness+1, cv2.LINE_AA)
                cv2.line(image, *pair, tint, thickness, cv2.LINE_AA)
    for name, p in points.items():
        xy = tuple(np.rint(p).astype(int))
        cv2.circle(image, xy, radius+stroke, INK, -1, cv2.LINE_AA)
        cv2.circle(image, xy, radius, color(name.split(".")[-1]),
                   stroke if projected else -1, cv2.LINE_AA)


def _redistort(pred, lens):
    if lens is None or lens["K"] is None:
        return pred
    k = np.array(lens["K"], float)
    rays = np.column_stack([list(pred.values()), np.ones(len(pred))]) @ np.linalg.inv(k).T
    raw = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), k,
                            np.array(lens.get("dist", [0.]*5), float))[0][:, 0]
    return dict(zip(pred, raw))


def overlay(frame, points, result, report, trial=False):
    out = frame.copy()
    w = out.shape[1]
    scale = w/1400
    draw_points(out, points)
    title = "SIDE CAMERA    /    " + result["status"].upper().replace("_", " ")
    legend = f"{len(points)} observed landmarks"
    if trial and "trial_undistorted_px" in report:
        # Redistort the diagnostic projection before comparing against original clicks.
        pred = _redistort(report["trial_undistorted_px"], report.get("intrinsics"))
        draw_points(out, pred, projected=True)
        legend += "    /    Orange rings show the fitted camera"
        legend += f"    /    RMS {report['camera_fit']['rms_px']:.1f} px"
    elif trial and result["ground"]:
        # Project measured ground landmarks without inventing a vertical scale.
        plane = result["ground"]
        transform = np.array(plane["world_to_undistorted_px"])
        ref = landmarks(result["pitch_length_m"], result["origin"])
        pred = {n: transform @ [x, y, 1.] for n, (x, y, z) in ref.items() if not z}
        pred = {n: p[:2]/p[2] for n, p in pred.items()}
        pred = _redistort(pred, plane)
        draw_points(out, pred, projected=True)
        legend += "    /    Orange rings show the ground fit"
    elif result["status"] == "unavailable":
        legend += "    /    Metric calibration withheld"
    cv2.rectangle(out, (0, 0), (w, round(74*scale)), INK, -1)
    for y, label, size, color in [(30, title, .72, WHITE), (57, legend, .55, MINT)]:
        cv2.putText(out, label, (round(22*scale), round(y*scale)), cv2.FONT_HERSHEY_SIMPLEX,
                    size*scale, color, max(1, round(scale)), cv2.LINE_AA)
    return out


def pick(frame):
    """Click on an unmodified reference shot. Esc cancels without writing output."""
    window = "Side camera landmarks"
    scale = min(1., 1400/frame.shape[1], 800/frame.shape[0])
    display = cv2.resize(frame, None, fx=scale, fy=scale)
    keys = list(landmarks())
    clicks = []
    cv2.namedWindow(window)

    def mouse(event, x, y, flags, data):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < len(keys):
            clicks.append((x, y))

    cv2.setMouseCallback(window, mouse)
    try:
        while True:
            out = display.copy()
            draw_points(out, {k: p for k, p in zip(keys, clicks) if p})
            next_key = keys[len(clicks)] if len(clicks) < len(keys) else "Enter to save"
            text = next_key + "     |     Space skip    U undo    Esc cancel"
            cv2.putText(out, text, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, .64, INK, 4, cv2.LINE_AA)
            cv2.putText(out, text, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, .64, WHITE, 1, cv2.LINE_AA)
            cv2.imshow(window, out)
            key = cv2.waitKey(30) & 255
            if key == 27 or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                raise SystemExit("Cancelled")
            if key == ord("u") and clicks:
                clicks.pop()
            if key == 32 and len(clicks) < len(keys):
                clicks.append(None)
            if key in (10, 13) and len(clicks) == len(keys):
                return {k: np.array(p)/scale for k, p in zip(keys, clicks) if p}
    finally:
        cv2.destroyAllWindows()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--pitch-length", type=float, default=DEFAULT_PITCH_LENGTH)
    parser.add_argument("--origin", choices=["left", "right"], default="left",
                        help="Bowler end in the image")
    parser.add_argument("--intrinsics", type=Path, help="JSON with size, K and optional dist")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--mode", choices=["auto", "creases", "stumps"], default="auto")
    mode.add_argument("--manual", type=Path, help="JSON object of landmark names to [x,y]")
    mode.add_argument("--pick", action="store_true")
    args = parser.parse_args(argv)
    frame = cv2.imread(str(args.image))
    if frame is None:
        parser.error(f"Cannot read {args.image}")
    directory = args.out_dir or HERE/"output"/args.image.stem
    notes = []
    try:
        lens = json.loads(args.intrinsics.read_text(encoding="utf-8-sig")) if args.intrinsics else None
        if args.manual:
            points = json.loads(args.manual.read_text(encoding="utf-8-sig"))
        elif args.pick:
            points = pick(frame)
        else:
            points, notes = detect(frame, None if args.mode == "creases" else args.model,
                                   use_paint=args.mode != "stumps")
        if not isinstance(points, dict):
            raise ValueError("Landmark input must be a JSON object")
        result, report = solve(points, frame.shape[1::-1], args.pitch_length, args.origin, lens)
    except (KeyError, ValueError, OSError, TypeError, cv2.error) as exc:
        parser.error(f"Calibration input error: {exc}")
    if lens:
        report["intrinsics"] = lens
    mode = "manual" if args.manual or args.pick else args.mode
    report.update(source=args.image.name, mode=mode, notes=notes, status=result["status"],
                  model=args.model.name if mode in ("auto", "stumps") else None)
    directory.mkdir(parents=True, exist_ok=True)
    for name, data in [("side_calibration", result), ("side_calibration_report", report),
                       ("landmarks", {n: np.asarray(p).tolist() for n, p in points.items()})]:
        (directory/(name+".json")).write_text(json.dumps(data, indent=2, allow_nan=False)+"\n",
                                              encoding="utf-8")
    for trial, name in enumerate(("side_calibration_overlay", "side_pitch_projection")):
        img = overlay(frame, points, result, report, trial)
        if not cv2.imwrite(str(directory/(name+".png")), img, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
            raise OSError(f"Cannot save {name}")
    print(result["status"], "-", len(points), "landmarks -", directory)
    for reason in notes+report["reasons"]:
        print(reason)
    return 2 if result["status"] == "unavailable" else 0


if __name__ == "__main__":
    raise SystemExit(main())
