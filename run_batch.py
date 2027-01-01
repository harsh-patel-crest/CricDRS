"""Run the CricDRS FastAPI pipeline directly from the Git checkout on a video or folder.

No zip packaging or manifest checks are needed. Uses the server handler with
default per-delivery settings and writes flat outputs plus summary.csv and
send_back.zip under the chosen output folder.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import zipfile

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

EXTENSIONS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}
FOLDERS = ("3d_videos", "overlay_videos", "zoom_videos", "camera_videos", "previews", "data")


def load(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def save(path, data):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf8")
    tmp.replace(path)


def git_info():
    def run(*args):
        try:
            proc = subprocess.run(["git", "-C", str(ROOT), *args],
                                  capture_output=True, text=True, check=True)
            return proc.stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return ""

    return {
        "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
        "commit": run("rev-parse", "--short", "HEAD"),
        "dirty": bool(run("status", "--short", "--untracked-files=no")),
    }


def collect_videos(source, only=None):
    source = source.resolve()
    if source.is_file():
        if source.suffix.lower() not in EXTENSIONS:
            raise SystemExit(f"Unsupported video file: {source}")
        videos = [source]
    elif source.is_dir():
        videos = sorted(
            (p for p in source.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS),
            key=lambda p: p.name.casefold(),
        )
    else:
        raise SystemExit(f"Input path not found: {source}")
    if only:
        wanted = {Path(name).stem.casefold() for name in only}
        videos = [v for v in videos if v.stem.casefold() in wanted]
    if not videos:
        raise SystemExit(f"No video files found in: {source}")
    return videos


def describe(bundle):
    """FULL needs real detections on both sides of the bounce."""
    drs = bundle.get("drs")
    recovery = bundle.get("recovery", {})
    estimate = recovery.get("estimate") or {}
    whole = estimate.get("whole_flight")
    row = dict(result="NO_3D", method="", balls_before_bounce="", balls_after_bounce="",
               bounce_y_m="", bounce_seen="", bounce_error_m="", fit_error_px="",
               last_ball_frame="", path_end_frame="", estimated_arrival_frame="",
               arrival_clamped="", unseen_before_batter_s="", max_wicket_sigma_px="", reason="")
    cal_q = recovery.get("calibration_quality") or {}
    if cal_q.get("max_wicket_sigma_px") is not None:
        row["max_wicket_sigma_px"] = round(cal_q["max_wicket_sigma_px"], 2)
    if drs:
        row.update(result="FULL", method="strict tracker", balls_before_bounce=drs["n_pre_inliers"],
                   balls_after_bounce=drs["n_post_inliers"], bounce_y_m=round(drs["r_bounce"][1], 2),
                   bounce_seen="yes", fit_error_px=round(drs["rmse_px"], 2),
                   last_ball_frame=drs["impact_frame"], path_end_frame=drs["impact_frame"])
        if recovery.get("second_look"):
            row["method"] = "strict tracker, " + recovery["second_look"].get("result", "")
    elif whole:
        row.update(result="FULL" if whole["status"] == "full" else "PART_ESTIMATED",
                   method="whole flight", balls_before_bounce=estimate["incoming_count"],
                   balls_after_bounce=estimate["outgoing_count"],
                   bounce_y_m=round(estimate["r_bounce"][1], 2) if whole["bounced"] else "no bounce",
                   bounce_seen="yes" if whole["status"] == "full" or whole.get("bounce_seen") else "no",
                   bounce_error_m=round(whole["bounce_sigma_y_m"], 2),
                   fit_error_px=round(whole["rmse_px"], 2),
                   last_ball_frame=estimate["last_observation_frame"],
                   path_end_frame=estimate["arrival_frame"],
                   estimated_arrival_frame=whole.get("estimated_arrival_frame", estimate["arrival_frame"]),
                   arrival_clamped="yes" if whole.get("arrival_clamped") else "no",
                   unseen_before_batter_s=round(whole.get("unseen_before_batter_s", 0.), 3),
                   reason=recovery.get("failure", ""))
    else:
        row["reason"] = bundle.get("reason") or recovery.get("failure", "")
        if "curves_3d" in estimate:
            row.update(result="PART_ESTIMATED", method="short track")
    return row


def preview(name, video, bundle, out):
    """Still picture of the computed path over the source video."""
    import cv2
    import numpy as np
    recovery = bundle.get("recovery", {})
    flight = bundle.get("drs") or recovery.get("estimate") or {}
    points = (recovery.get("visual") or {}).get("points") or []
    curves = flight.get("curves_3d") or {}
    path = list(curves.get("pre_bounce", [])) + list(curves.get("post_to_impact") or curves.get("post_bounce") or [])
    cal = bundle.get("calibration") or {}
    end = flight.get("arrival_frame", flight.get("impact_frame", points[-1]["frame"] if points else 0))
    wanted = sorted({int(points[0]["frame"]), int(points[len(points) // 2]["frame"]), int(end)}) if points else [0]
    capture = cv2.VideoCapture(str(video))
    images, index = [], 0
    while index <= wanted[-1]:
        ok, frame = capture.read()
        if not ok:
            break
        if index in wanted:
            if path and cal and index == wanted[-1] and cal.get("valid_pose") and index < len(cal["rvecs"]):
                if cal["valid_pose"][index]:
                    uv = cv2.projectPoints(np.array(path, float), np.array(cal["rvecs"][index]),
                                           np.array(cal["tvecs"][index]), np.array(cal["K"]),
                                           np.array(cal["dist"]))[0]
                    cv2.polylines(frame, [np.clip(uv, -5000, 5000).round().astype(np.int32)],
                                  False, (0, 0, 255), 3, cv2.LINE_AA)
            for p in points:
                if index == wanted[-1] or p["frame"] == index:
                    cv2.circle(frame, (round(p["u"]), round(p["v"])), 3 if index == wanted[-1] else 10,
                               (0, 255, 0), -1 if index == wanted[-1] else 2, cv2.LINE_AA)
            cv2.putText(frame, f"frame {index}", (20, 60), 0, 1.6, (255, 255, 255), 3, cv2.LINE_AA)
            images.append(cv2.resize(frame, (450, round(450 * frame.shape[0] / frame.shape[1]))))
        index += 1
    capture.release()
    if images:
        cv2.imwrite(str(out / "previews" / f"{name}.jpg"), np.hstack(images), [cv2.IMWRITE_JPEG_QUALITY, 82])


def run_job(video, work_dir, model_dir, device, ball_input, check):
    from fastapi.testclient import TestClient
    import api

    work_dir.mkdir(parents=True, exist_ok=False)
    app = api.create_app(output_dir=work_dir, model_dir=model_dir, device=device)
    ext = video.suffix.lower() or ".mp4"
    with TestClient(app) as client, video.open("rb") as source:
        response = client.post(
            "/jobs",
            params={"check": check, "ball_input": ball_input},
            files={"video": (f"delivery{ext}", source, "video/mp4")},
        )
        response.raise_for_status()
        url = response.json()["status_url"]
        while True:
            response = client.get(url)
            response.raise_for_status()
            job = response.json()
            if job["status"] in ("completed", "failed"):
                break
            time.sleep(1)
    if job["status"] != "completed":
        raise RuntimeError(str(job.get("error")))
    artifacts = work_dir / job["job_id"] / "artifacts"
    bundle = load(next(artifacts.glob("*_bundle.json")))
    return artifacts, bundle, job["result"]


def run_video(video, out, model_dir, device, ball_input, check):
    name = video.stem
    work = out / ("_working_" + name)
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    log = out / "data" / f"{name}_log.txt"
    start = time.monotonic()
    cmd = [
        sys.executable, "-u", str(Path(__file__).resolve()),
        "--_worker", str(video),
        "--_work-dir", str(work / "jobs"),
        "--model-dir", str(model_dir),
        "--device", device,
        "--ball-input", ball_input,
    ]
    if check:
        cmd.append("--check")
    with log.open("w", encoding="utf8") as handle:
        code = subprocess.run(cmd, stdout=handle, stderr=subprocess.STDOUT).returncode
    seconds = round(time.monotonic() - start, 1)
    found = list(work.rglob("*_bundle.json"))
    if code or not found:
        raise RuntimeError(f"No result file (exit {code}). See {log}")
    bundle = load(found[0])
    if device != "cpu" and bundle.get("recovery", {}).get("inference", {}).get("fallback"):
        raise RuntimeError("The GPU failed and the CPU was used. Check CUDA setup and re-run.")
    run_dir = found[0].parent
    clip_result = load(next(work.rglob("job.json")))["result"]
    if clip_result.get("drs") == "ERROR":
        raise RuntimeError(clip_result.get("reason", "Pipeline error"))
    row = dict(video=name, **describe(bundle))
    row["independent_view"] = str(bundle.get("recovery", {}).get("independent_view", ""))
    row["stump_corrections"] = bundle.get("recovery", {}).get("stump_corrections", 0)
    if row["result"] != "NO_3D" and bundle.get("settings", {}).get("ball_input") != ball_input:
        raise RuntimeError(f"Unexpected ball input mode: {bundle.get('settings', {}).get('ball_input')}")
    for old in (out / "3d_videos").glob(f"{name}__*.mp4"):
        old.unlink()
    row["3d_video"] = ""
    if not check:
        for suffix, folder, new in (
            ("fulltrack_replay", "3d_videos", f"{name}__{row['result']}"),
            ("estimated_3d", "3d_videos", f"{name}__{row['result']}"),
            ("overlay", "overlay_videos", name),
            ("zoom", "zoom_videos", name),
            ("alignment", "camera_videos", name),
        ):
            source = run_dir / f"delivery_{suffix}.mp4"
            if source.is_file():
                target = out / folder / f"{new}.mp4"
                shutil.move(str(source), str(target))
                if folder == "3d_videos":
                    row["3d_video"] = target.name
        if row["result"] != "NO_3D" and not row["3d_video"]:
            row["reason"] = bundle.get("recovery", {}).get("estimated_3d_skipped", "") or "3D video was not rendered"
            row["result"] = "NO_3D"
    row["zoom"] = clip_result.get("zoom", "")
    row["seconds"] = seconds
    shutil.copy2(found[0], out / "data" / f"{name}_bundle.json")
    for calibration in run_dir.glob("*_calibration.json"):
        shutil.copy2(calibration, out / "data" / f"{name}_calibration.json")
    try:
        preview(name, video, bundle, out)
    except Exception as exc:
        row["reason"] += f" | preview failed: {exc}"
    save(out / "data" / f"{name}_done.json", row)
    shutil.rmtree(work, ignore_errors=True)
    return row


def write_report(videos, out, make_zip=True):
    rows = [load(p) for v in videos if (p := out / "data" / f"{v.stem}_done.json").is_file()]
    if rows:
        with (out / "summary.csv").open("w", newline="", encoding="utf8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if make_zip:
        tmp = out / "send_back.tmp"
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in [*out.glob("*.*"), *(out / "data").glob("*"), *(out / "previews").glob("*")]:
                if path.is_file() and path.suffix in (".csv", ".json", ".txt", ".jpg"):
                    archive.write(path, path.relative_to(out))
        tmp.replace(out / "send_back.zip")
    return rows


def resolve_model_dir(explicit):
    """Find calibration.tflite in downloads/ or a neighboring extracted GPU bundle's models/."""
    if explicit is not None:
        return explicit.resolve()
    local = ROOT / "downloads"
    if (local / "calibration.tflite").is_file():
        return local.resolve()
    candidates = []
    seen = set()

    def add(path):
        try:
            full = path.resolve()
        except OSError:
            return
        key = str(full).casefold()
        if key not in seen:
            seen.add(key)
            candidates.append(full)

    parent = ROOT.parent
    skip = {".git", "__pycache__", "videos", "results", "logs"}
    known = (
        "FullTrack100-v8", "FullTrack100-v7", "FullTrack50-v7", "FullTrack50-v6",
        "FullTrack50-v5", "FullTrack36-v4", "FullTrack30-v2", "FullTrack30",
        "FullTrack26-v4", "FullTrack26-v3", "CricDRS",
    )
    add(parent / "models")
    add(parent / "downloads")
    for name in known:
        add(parent / name / "models")
        add(parent / name / "downloads")
    if parent.is_dir():
        try:
            children = sorted(p for p in parent.iterdir() if p.is_dir() and p != ROOT and p.name not in skip)
        except OSError:
            children = []
        for child in children:
            add(child / "models")
            add(child / "downloads")
            if not (child / "models" / "calibration.tflite").is_file():
                try:
                    subs = sorted(p for p in child.iterdir() if p.is_dir() and p != ROOT and p.name not in skip)
                except OSError:
                    subs = []
                for sub in subs:
                    add(sub / "models")
                    add(sub / "downloads")
    home = os.environ.get("USERPROFILE")
    if home:
        for name in known:
            add(Path(home) / "Desktop" / name / "models")
            add(Path(home) / "Desktop" / name / "downloads")

    fallback = None
    for cand in candidates:
        if (cand / "calibration.tflite").is_file():
            if (cand / "yolov8n-pose.pt").is_file():
                return cand
            if fallback is None:
                fallback = cand
    return fallback if fallback is not None else local.resolve()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "videos",
                        help="Input folder of clips or a single video file (default: videos/)")
    parser.add_argument("--output", type=Path, default=ROOT / "results",
                        help="Output folder for results (default: results/)")
    parser.add_argument("--model-dir", type=Path, default=None,
                        help="Model directory containing calibration.tflite (default: auto-detect downloads/ or sibling models/)")
    parser.add_argument("--ball-input", choices=("3frame", "rgb"), default="3frame",
                        help="Ball detector input mode (default: 3frame)")
    parser.add_argument("--device", default="cuda:0", help="Compute device (default: cuda:0)")
    parser.add_argument("--only", nargs="*", help="Only run videos matching these names/stems")
    parser.add_argument("--check", action="store_true", help="Run inference without encoding MP4s")
    parser.add_argument("--no-resume", action="store_true", help="Re-run videos even if _done.json exists")
    parser.add_argument("--no-zip", action="store_true", help="Skip creating send_back.zip")
    parser.add_argument("--_worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--_work-dir", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args._worker:
        run_job(args._worker.resolve(), args._work_dir.resolve(),
                args.model_dir.resolve(), args.device, args.ball_input, args.check)
        return 0

    import torch
    from drs_core.ball_input import resolve_ball_model

    if args.device != "cpu" and not torch.cuda.is_available():
        raise SystemExit("No working NVIDIA GPU found. Pass --device cpu to run on CPU.")

    model_dir = resolve_model_dir(args.model_dir)
    cal_path = model_dir / "calibration.tflite"
    ball_path, ball_mode = resolve_ball_model(mode=args.ball_input, model_dir=model_dir)
    missing = [str(p) for p in (cal_path, ball_path) if not p.is_file()]
    if missing:
        raise SystemExit("Missing model file(s): " + ", ".join(missing))

    input_path = args.input.resolve()
    output_path = args.output.resolve()
    videos = collect_videos(input_path, args.only)
    for folder in FOLDERS:
        (output_path / folder).mkdir(parents=True, exist_ok=True)

    env = dict(
        git=git_info(),
        input=str(input_path),
        output=str(output_path),
        model_dir=str(model_dir),
        ball_model=str(ball_path),
        ball_input=ball_mode,
        device=args.device,
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(0) if args.device != "cpu" else "cpu",
        check=args.check,
    )
    save(output_path / "environment.json", env)
    print(f"Input   : {input_path} ({len(videos)} video(s))", flush=True)
    print(f"Output  : {output_path}", flush=True)
    print(f"Models  : {cal_path.name}, {ball_path.name} ({ball_mode})", flush=True)
    print(f"Device  : {args.device} ({env['gpu']})", flush=True)
    if env["git"]["commit"]:
        dirty = " (modified)" if env["git"]["dirty"] else ""
        print(f"Git     : {env['git']['branch']} @ {env['git']['commit']}{dirty}", flush=True)

    failed = []
    for i, video in enumerate(videos, 1):
        done = output_path / "data" / f"{video.stem}_done.json"
        if done.is_file() and not args.no_resume:
            print(f"[{i}/{len(videos)}] {video.stem} (skipped, already done)", flush=True)
            continue
        print(f"[{i}/{len(videos)}] {video.stem} ...", flush=True)
        try:
            row = run_video(video, output_path, model_dir, args.device, ball_mode, args.check)
            print(f"      {row['result']}  {row['method']}  ({row['seconds']:.0f}s)", flush=True)
        except Exception as exc:
            failed.append(video.stem)
            print(f"      ERROR {exc}", flush=True)
            with (output_path / "errors.txt").open("a", encoding="utf8") as handle:
                handle.write(f"{video.stem}\n{traceback.format_exc()}\n")
        write_report(videos, output_path, make_zip=not args.no_zip)

    rows = write_report(videos, output_path, make_zip=not args.no_zip)
    counts = {k: sum(r["result"] == k for r in rows) for k in ("FULL", "PART_ESTIMATED", "NO_3D")}
    print(f"\nDone {len(rows)}/{len(videos)}  {counts}")
    print(f"Summary : {output_path / 'summary.csv'}")
    if not args.no_zip:
        print(f"Archive : {output_path / 'send_back.zip'}")
    if failed:
        raise SystemExit(f"{len(failed)} video(s) had errors: {', '.join(failed)}. Re-run run.bat to retry them.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
