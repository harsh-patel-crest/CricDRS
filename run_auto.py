"""Assess one delivery or a folder of clips, with independent DRS and zoom results."""
import argparse
import json
from pathlib import Path
from tempfile import mkdtemp

import run_drs_poc
import run_zoom
from drs_core.ball_input import add_ball_args, resolve_ball_model
from drs_core.inference import add_device_argument, InferenceError
from drs_core.lbw import add_review_args
from drs_core.reviews import add_delivery_args, validate_delivery_args, WideOptions
from drs_core.metrology import DEFAULT_PITCH_LENGTH
from drs_core.lens import source_pixels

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
        "calibration": "Include identifiable stumps or crease markings at each end during a continuous shot. Avoid cuts and changing zoom.",
        "incoming flight": "Include release through bounce and a few clear frames after it. Use the original recording if possible.",
        "post-bounce flight": "Keep the ball visible from bounce to the batter. A 2D trail cannot establish impact.",
        "ball detection": "Check the local ball model and use a clear full-resolution delivery.",
    }.get(stage, "Inspect the reported error and the local model files.")


def assess(video, directory, args):
    stem = video.stem
    if getattr(args, "review_mode", "lbw") == "ball":
        from drs_core.ball_tracking import review_clip
        return review_clip(video, directory, stem, args)
    if getattr(args, "review_mode", "lbw") == "noball":
        from drs_core.noball import review_clip
        return review_clip(video, directory, stem, args)
    if getattr(args, "review_mode", "lbw") == "runout":
        from drs_core.runout import review_clip
        return review_clip(video, directory, stem, args)
    result = {"video": str(video), "folder": str(directory), "drs": "ERROR", "zoom": "ERROR"}
    bundle = directory / f"{stem}_bundle.json"
    overlay = directory / f"{stem}_overlay.mp4"
    models = Path(args.model_dir)
    cal = Path(args.cal_model) if getattr(args, "cal_model", None) else models / "calibration.tflite"
    ball, ball_input = resolve_ball_model(getattr(args, "ball_model", None),
                                          getattr(args, "ball_input", None), models)
    missing = [str(p) for p in (cal,ball) if not p.is_file()]
    if missing:
        result["reason"] = "Missing model files " + ", ".join(missing)
        result["advice"] = "Check --model-dir for calibration and RGB weights, or specify --ball-model."
        return result
    device = getattr(args, "device", "auto")
    result.update(ball_input=ball_input, ball_model=ball.name)
    command = ["--device", device, "--video", str(video), "--out-dir", str(directory), "--cal-model", str(cal),
               "--ball-model", str(ball),
               "--ball-input", ball_input,
               "--pitch-length", str(args.pitch_length), "--save-calibration",
               "--allow-estimated", "--width", str(args.width), "--lens", args.lens]
    if args.batter_hand:
        command += ["--batter-hand", args.batter_hand]
    if getattr(args, "review_mode", "lbw") != "lbw":
        command += ["--review", args.review_mode]
        for key in ("wide_guide_m", "wide_reach", "wicket_event", *WideOptions.__annotations__):
            value = getattr(args, key, None)
            if value is not None and value is not False:
                command.append("--" + key.replace("_", "-"))
                if value is not True:
                    command.extend(map(str, value if isinstance(value, (list,tuple)) else [value]))
    for key in ("delivery","shot","first_contact","contact_frame","capture_fps",
                "contact_depth_m","contact_depth_sigma_m"):
        if getattr(args,key,None) is not None:
            command += ["--"+key.replace("_","-"),str(getattr(args,key))]
    if getattr(args,"project_estimated",False):
        command.append("--project-estimated")
    if args.check:
        command.append("--check")
    else:
        command.append("--calibration-replay")
    try:
        run_drs_poc.main(command)
        data = json.loads(bundle.read_text(encoding="utf8"))
        info = data["recovery"]
        for key in ("reviews", "delivery_evidence", "review_inputs"):
            if key in data:
                result[key] = data[key]
        if "replay" in info:
            result["replay"] = info["replay"]
        if "overlay_trajectory" in info:
            trajectory = info["overlay_trajectory"]
            result["overlay_trajectory"] = dict(source=trajectory["source"],
                                                bounce_frame=trajectory["bounce_frame"],
                                                recovered_frames=[p["frame"] for p in info.get("recovered_observations", [])])
        elif "replay_estimate" in info:
            re_info = info["replay_estimate"]
            result["replay_estimate"] = {
                "mode": re_info.get("mode"),
                "bounce_frame": re_info.get("bounce_frame"),
                "estimated_count": len(re_info.get("estimated", [])),
                "reason": re_info.get("reason", ""),
            }
        if "inference" in info:
            result["inference"] = info["inference"]
        if "lbw" in data:
            result["lbw"] = data["lbw"]
            flight = data.get("drs") or info.get("estimate") or {}
            result["contact"] = flight.get("contact")
            for key in ("bounce_review","projection_check"):
                if key in flight:
                    result[key] = flight[key]
        result["lens"] = info.get("lens")
        if "lens_retry" in info:
            result["lens_retry"] = info["lens_retry"]
        if "bounce_recovery" in info:
            result["bounce_recovery"] = info["bounce_recovery"]
        if "measured_frames" in info:
            result["measured_frames"] = info["measured_frames"]
            result["tracked_frames"] = len(info.get("tracked_from", {}))
            result["sparse_calibration"] = info.get("sparse_calibration", False)
            alignment = directory / f"{stem}_alignment.mp4"
            if alignment.is_file():
                result["alignment_replay"] = str(alignment)
        result.update(drs=data["tracking_result"], stage=info["stage"])
        for key in ("calibration_quality","total_frames","duplicates","effective_fps","width","height","valid_frames",
                    "camera_profile","median_rmse_px","candidate_frames","initial_bounce_frame",
                    "cadence","bounce_trials","time_source","batter_region","delivery_window",
                    "incoming_span","disjoint_paths_rejected","zoom_window","whole_flight_check","second_look",
                    "events"):
            if key in info:
                result[key] = info[key]
        if data.get("drs"):
            result["impact_frame"] = data["drs"]["impact_frame"]
            result["impact_source"] = data["drs"].get("impact_source")
        else:
            result.update(reason=info["failure"], advice=advice(info["stage"]))
            estimate = info.get("estimate", {})
            if "curves_3d" in estimate:
                result.update(incoming_count=estimate["incoming_count"],
                              outgoing_count=estimate["outgoing_count"])
                est_video = directory / f"{stem}_estimated_3d.mp4"
                if not args.check and est_video.is_file():
                    result["estimated_3d"] = str(est_video)
                elif info.get("estimated_3d_skipped"):
                    result["estimated_3d_skipped"] = info["estimated_3d_skipped"]
    except InferenceError as exc:
        result.update(reason=str(exc), zoom="UNAVAILABLE")
        return result
    except Exception as exc:
        # Isolate a faulty codec, model, or renderer from other files in a batch.
        result.update(reason=f"{type(exc).__name__} {exc}", advice=advice("error"))
    finally:
        if overlay.is_file():
            result["overlay"] = str(overlay)

    zoom = ["--device", device, "--video", str(video), "--model-dir", str(models), "--pitch-length", str(args.pitch_length),
            "--output", str(directory / f"{stem}_zoom.mp4"),
            "--ball-input", ball_input, "--cal-model", str(cal), "--ball-model", str(ball)]
    image_only = False
    wide = result.get("reviews", {}).get("wide", {})
    wide_zoom = False
    if result["drs"] in ("TRACKED","RECOVERED"):
        zoom += ["--bundle", str(bundle)]
    elif result["drs"] == "ESTIMATED" and result.get("replay", {}).get("contact_m") is not None:
        i = result["replay"]["freeze_frame"]
        row = next(r for r in result["contact"]["window"] if r["frame"] == i)
        w,h = info["width"],info["height"]
        x,y = source_pixels(row["projected_pixel"], info.get("lens"), w, h)
        if 0 <= x < w and 0 <= y < h:
            zoom += ["--impact-frame", str(i), "--center", str(x), str(y)]
            image_only = True
    elif (result["drs"] == "ESTIMATED" and wide.get("image_track") and not wide.get("full_toss")
          and (wide.get("status") == "candidate" or wide.get("zoom_crossing"))):
        w,h = info["width"],info["height"]
        x,y = source_pixels(wide["image_track"]["pixel"], info.get("lens"), w, h)
        if 0 <= x < w and 0 <= y < h:
            zoom += ["--impact-frame", str(wide["frame"]), "--center", str(x), str(y)]
            image_only = wide_zoom = True
    if result["drs"] == "ESTIMATED" and not image_only:
        # Avoid jumping to a separate approach, swing or later delivery.
        path = info.get("estimate", {})
        observed = [p for p in path.get("points", ()) if p.get("source") != "prediction"]
        if observed:
            end = observed[-1]
            w, h = info["width"], info["height"]
            x, y = source_pixels([end["u"], end["v"]], info.get("lens"), w, h)
            if 0 <= x < w and 0 <= y < h:
                zoom += ["--impact-frame", str(end["frame"]), "--center", str(x), str(y)]
                image_only = True
            else:
                result.update(zoom="UNAVAILABLE", zoom_reason="Last observation outside source image")
                return result
        if "detector_gap" in path:
            result.update(image_turn_frame=path["image_turn_frame"], detector_gap=path["detector_gap"])
    target = None
    try:
        options = run_zoom.parser().parse_args(zoom)
        options.delivery_window = result.get("delivery_window") or result.get("zoom_window")
        options.batter_region = result.get("batter_region") if not result.get("lens") else None
        target = run_zoom.run(options, check=args.check)
        zoom_status = "APPROXIMATE" if image_only or target.partial_approach else "READY"
        method = target.method
        if wide_zoom:
            method = "provisional Wide crossing"
        elif image_only:
            method = ("estimated deflection" if result.get("replay", {}).get("contact_m") is not None
                      else "last measured point of 2D path")
        result.update(zoom=zoom_status, zoom_frame=int(target.frame), zoom_method=method)
    except ValueError as exc:
        result.update(zoom="UNAVAILABLE", zoom_reason=str(exc))
    except Exception as exc:
        result.update(zoom_reason=f"{type(exc).__name__} {exc}")
    if (getattr(args, "review_mode", None) == "auto" and result.get("stage") == "calibration"
            and result["drs"] == "UNAVAILABLE" and result.get("zoom") == "READY"
            and getattr(target, "wicket_heights", None) is not None):
        # Limit the independent 2D search to the approach. Later motion can
        # dominate the longest chain after the ball has passed the striker.
        from drs_core.ball_tracking import review_clip
        end = result["zoom_frame"]
        options = argparse.Namespace(**dict(vars(args), frame_range=f"0:{end}", approach_target=target))
        fallback = review_clip(video, directory, stem, options)
        result["ball_only"] = dict(fallback.get("reviews", {}).get("ball", {}),
                                   bundle=fallback.get("bundle"), decision=None,
                                   tracked_frames=fallback.get("tracked_frames", 0))
        if "error" in fallback:
            result["ball_only"].update(status="error", reason=fallback["error"])
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="One video or a directory of individual deliveries")
    parser.add_argument("--check", action="store_true", help="Run inference without encoding MP4s")
    parser.add_argument("--lens", default="auto", help="auto, off, or a matching lens profile JSON")
    parser.add_argument("--out-dir", type=Path, default=Path("output"),
                        help="Folder for the new review-* report and output files")
    parser.add_argument("--model-dir", type=Path, default=Path(__file__).resolve().parent/"downloads",
                        help="Folder containing calibration, pose and optional legacy RGB models")
    add_ball_args(parser)
    parser.add_argument("--cal-model", type=Path, default=None,
                        help="Stump/crease calibration model file. Default: <model-dir>/calibration.tflite")
    parser.add_argument("--limit", type=int, default=None,
                        help="Process at most this many clips from a folder, in sorted filename order")
    parser.add_argument("--pitch-length", type=float, default=DEFAULT_PITCH_LENGTH)
    parser.add_argument("--batter-hand", choices=("RHB","LHB"))
    add_review_args(parser)
    add_delivery_args(parser)
    add_device_argument(parser)
    parser.add_argument("--project-estimated", action=argparse.BooleanOptionalAction, default=True,
                        help="Draw supported illustrative projections on short 3D tracks")
    parser.add_argument("--width", type=int, default=720, help="Short edge in pixels")
    args = parser.parse_args(argv)
    try:
        args.ball_model, args.ball_input = resolve_ball_model(args.ball_model, args.ball_input, args.model_dir)
    except ValueError as exc:
        parser.error(str(exc))
    validate_delivery_args(parser, args)
    if args.capture_fps is not None and not 0 < args.capture_fps < float("inf"):
        parser.error("--capture-fps must be finite and positive")
    if not 0 < args.pitch_length < float("inf") or args.width < 180 or args.width % 18:
        parser.error("Use a positive pitch length and a width divisible by 18 of at least 180.")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1.")
    clips = inputs(args.source.resolve())
    if args.limit is not None:
        clips = clips[:args.limit]
    if len(clips)>1 and (args.break_frame is not None or args.wicket_box or args.crease_point
                         or args.wide_match is not None or args.wide_guard_m is not None
                         or args.wide_start_frame is not None or args.waist_height_m is not None
                         or args.wide_passed or args.wide_body_contact or args.release_legs_m
                         or args.crossing_legs_m or args.wide_release_frame is not None
                         or args.short_balls_before is not None or args.batter_height_m or args.shoulder_height_m
                         or args.wide_reach != "unknown" or args.wicket_event != "unknown"
                         or args.contact_frame is not None or args.first_contact!="unknown"
                         or args.delivery!="unknown" or args.shot!="unknown"):
        parser.error("Apply reviewed facts to a single delivery")
    if not clips:
        parser.error("No input videos found. Supply a file or a folder containing delivery clips.")
    args.out_dir.mkdir(parents=True,exist_ok=True)
    print(f"[Auto] Ball input mode: {args.ball_input}", flush=True)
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
                                          ball_input=args.ball_input,
                                          pitch_length_m=args.pitch_length, clips=results),
                                     indent=2,allow_nan=False), encoding="utf8")
        if args.review_mode in ("runout", "noball", "ball"):
            continue
        print(f"[Result] {video.name} | DRS {result['drs']} | Zoom {result['zoom']}",flush=True)
        if "lbw" in result:
            print("LBW", result["lbw"]["decision"] or "NO CALL", " | ".join(result["lbw"]["reasons"]))
        if "camera_profile" in result:
            print(f"Camera {result['camera_profile']} | supported poses {result['valid_frames']}/{result['total_frames']} | "
                  f"median error {result['median_rmse_px']:.2f} px")
        if result["zoom"] == "APPROXIMATE":
            print("Approximate zoom timing. Contact is unconfirmed.")
        if "overlay" in result:
            print(f"Overlay {result['overlay']}")
        if "replay_estimate" in result:
            re_info = result["replay_estimate"]
            print(f"Replay 2D {re_info['mode']} | {re_info['estimated_count']} estimated frame(s)")
        for key in ("reason","advice","zoom_reason"):
            if key in result:
                print(result[key])
    print(f"\nReport saved in {report}")
    if args.review_mode in ("runout", "noball", "ball"):
        if args.review_mode == "ball":
            from drs_core.ball_tracking import exit_code
        elif args.review_mode == "noball":
            from drs_core.noball import exit_code
        else:
            from drs_core.runout import exit_code
        codes = [exit_code(result) for result in results]
        return 1 if 1 in codes else max(codes)
    if any("ERROR" in (r["drs"],r["zoom"]) for r in results):
        return 1
    return 0 if all(r["drs"] in ("TRACKED","RECOVERED") and r["zoom"]=="READY" for r in results) else 2


if __name__ == "__main__":
    raise SystemExit(main())

