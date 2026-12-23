"""Assess one delivery or a folder of clips, with independent DRS and zoom results."""
import argparse
import json
from pathlib import Path
from tempfile import mkdtemp

import run_drs_poc
import run_zoom
from drs_core.metrology import DEFAULT_PITCH_LENGTH

EXTENSIONS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}


def inputs(path):
    if path.is_file():
        return [path]
    if not path.is_dir():
        return []
    return sorted((p for p in path.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS),
                  key=lambda p: p.name.casefold())


def advice(stage):
    return {
        "decode": "Use a decodable, constant-frame-rate clip with one delivery.",
        "calibration": "Keep both ends in view, including stumps or both crease intersections on each side. Avoid cuts and changing zoom.",
        "incoming flight": "Include release through bounce and a few clear frames after it. Use the original recording if possible.",
        "post-bounce flight": "Keep the ball visible from bounce to the batter. A 2D trail cannot establish impact.",
        "ball detection": "Check the local ball model and use a clear full-resolution delivery.",
    }.get(stage, "Inspect the reported error and the local model files.")


def assess(video, directory, args):
    stem = video.stem
    result = {"video": str(video), "folder": str(directory), "drs": "ERROR", "zoom": "ERROR"}
    bundle = directory / f"{stem}_bundle.json"
    models = args.model_dir
    cal, ball = models / "calibration.tflite", models / "best.pt"
    missing = [str(p) for p in (cal,ball) if not p.is_file()]
    if missing:
        result["reason"] = "Missing model files " + ", ".join(missing)
        result["advice"] = "Select the folder containing the checkpoints with --model-dir."
        return result
    command = ["--video", str(video), "--out-dir", str(directory), "--cal-model", str(cal),
               "--ball-model", str(ball), "--batter-hand", args.batter_hand,
               "--pitch-length", str(args.pitch_length), "--save-calibration",
               "--allow-estimated", "--width", str(args.width)]
    if args.check:
        command.append("--check")
    else:
        command.append("--calibration-replay")
    try:
        run_drs_poc.main(command)
        data = json.loads(bundle.read_text(encoding="utf8"))
        info = data["recovery"]
        if "measured_frames" in info:
            result["measured_frames"] = info["measured_frames"]
            result["tracked_frames"] = len(info.get("tracked_from", {}))
            result["sparse_calibration"] = info.get("sparse_calibration", False)
            alignment = directory / f"{stem}_alignment.mp4"
            if alignment.is_file():
                result["alignment_replay"] = str(alignment)
        result.update(drs=data["tracking_result"], stage=info["stage"])
        for key in ("total_frames","duplicates","effective_fps","width","height","valid_frames",
                    "camera_profile","median_rmse_px","candidate_frames","initial_bounce_frame"):
            if key in info:
                result[key] = info[key]
        if data.get("drs"):
            result["impact_frame"] = data["drs"]["impact_frame"]
        else:
            result.update(reason=info["failure"], advice=advice(info["stage"]))
    except Exception as exc:
        # Isolate a faulty codec, model, or renderer from other files in a batch.
        result.update(reason=f"{type(exc).__name__} {exc}", advice=advice("error"))

    zoom = ["--video", str(video), "--model-dir", str(models), "--pitch-length", str(args.pitch_length),
            "--output", str(directory / f"{stem}_zoom.mp4")]
    if result["drs"] in ("TRACKED","RECOVERED"):
        zoom += ["--bundle", str(bundle)]
    try:
        target = run_zoom.run(run_zoom.parser().parse_args(zoom), check=args.check)
        zoom_status = "APPROXIMATE" if target.partial_approach else "READY"
        result.update(zoom=zoom_status, zoom_frame=int(target.frame), zoom_method=target.method)
    except ValueError as exc:
        result.update(zoom="UNAVAILABLE", zoom_reason=str(exc))
    except Exception as exc:
        result.update(zoom_reason=f"{type(exc).__name__} {exc}")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="One video or a directory of individual deliveries")
    parser.add_argument("--check", action="store_true", help="Run inference without encoding MP4s")
    parser.add_argument("--out-dir", type=Path, default=Path("output"))
    parser.add_argument("--model-dir", type=Path, default=Path(__file__).resolve().parent/"downloads")
    parser.add_argument("--pitch-length", type=float, default=DEFAULT_PITCH_LENGTH)
    parser.add_argument("--batter-hand", choices=("RHB","LHB"), default="RHB")
    parser.add_argument("--width", type=int, default=720)
    args = parser.parse_args(argv)
    if not 0 < args.pitch_length < float("inf") or args.width < 180 or args.width % 18:
        parser.error("Use a positive pitch length and a width divisible by 18 of at least 180.")
    clips = inputs(args.source.resolve())
    if not clips:
        parser.error("No input videos found. Supply a file or a folder containing delivery clips.")
    args.out_dir.mkdir(parents=True,exist_ok=True)
    root = Path(mkdtemp(prefix="review-", dir=args.out_dir.resolve()))
    report = root/"results.json"
    results = []
    for i,video in enumerate(clips,1):
        directory = root/f"{i:03d}-{video.stem}"
        directory.mkdir()
        print(f"\n[{i}/{len(clips)}] {video.name}",flush=True)
        result = assess(video,directory,args)
        results.append(result)
        report.write_text(json.dumps(dict(check_only=args.check, batter_hand=args.batter_hand,
                                          pitch_length_m=args.pitch_length, clips=results),
                                     indent=2,allow_nan=False), encoding="utf8")
        print(f"[Result] {video.name} | DRS {result['drs']} | Zoom {result['zoom']}",flush=True)
        if "camera_profile" in result:
            print(f"Camera {result['camera_profile']} | supported poses {result['valid_frames']}/{result['total_frames']} | "
                  f"median error {result['median_rmse_px']:.2f} px")
        if result["zoom"] == "APPROXIMATE":
            print("The zoom follows batting movement after a partial approach. Contact is unconfirmed.")
        for key in ("reason","advice","zoom_reason"):
            if key in result:
                print(result[key])
    print(f"\nReport saved in {report}")
    if any("ERROR" in (r["drs"],r["zoom"]) for r in results):
        return 1
    return 0 if all(r["drs"] in ("TRACKED","RECOVERED") and r["zoom"]=="READY" for r in results) else 2


if __name__ == "__main__":
    raise SystemExit(main())

