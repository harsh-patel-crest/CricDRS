"""Retry only a rejected analysis. Keep estimated image trails outside DRS."""
from time import perf_counter

import cv2
import numpy as np

from .ball_recovery import collect_recovery, refit
from .bounce_retry import alternative_pre
from .camera_recovery import repair_poses
from .elevated import fit_elevated, measure_gaps, release_cue
from .metrology import BALL_RADIUS_M, TrackingUnavailable
from .physics_drs import DETECTOR_SOURCES, MAX_OBSERVATION_GAP, integrate_rk4_drag


def select_joint(pre, candidates, cal, timing, solver, pad, report):
    """Compare physically validated full flights before committing to a bounce."""
    if not pre.get("alternatives"):
        return solver.fit_joint_drs(pre, candidates, cal, timing, batter_pad_info=pad)
    trials = []
    failures = []
    results = []
    for seed in [pre, *pre["alternatives"]]:
        if seed["f0"] == pre["f0"] and pre.get("release_cue"):
            seed = dict(seed, release_cue=pre["release_cue"])
        trial = dict(seed_s=float(seed["observed_turn"]))
        trials.append(trial)
        try:
            fit = solver.fit_joint_drs(seed, candidates, cal, timing, batter_pad_info=pad)
        except TrackingUnavailable as exc:
            trial["rejected"] = str(exc)
            failures.append(exc)
            continue
        observed = [p for p in fit["inliers"] if p["source"] in DETECTOR_SOURCES
                    and p["err_px"] <= 7. and p["frame"] <= fit["impact_frame"]]
        after = sum(p["t_true"] > fit["t_bounce_abs"] for p in observed)
        # Reward coverage on both sides. An isolated extra pixel cannot
        # justify a large increase in the reprojection error of the flight.
        score = len(observed) + .5*after - fit["rmse_px"]
        trial.update(bounce_s=fit["t_bounce_abs"], bounce_m=fit["r_bounce"],
                     post=after, rmse_px=fit["rmse_px"])
        results.append((score,fit,trial))
    report["bounce_trials"] = trials
    if not results:
        raise failures[0]
    _, fit, winner = max(results, key=lambda row: row[0])
    winner["selected"] = True
    fit["bounce_samples_m"] = [r["bounce_m"] for r in trials if "bounce_m" in r]
    return fit


def retry_joint(frames, cal, timing, pre, candidates, perc, solver, pad, mode, report, repair):
    """Try the measured flights before requesting additional image searches."""
    try:
        return select_joint(pre, candidates, cal, timing, solver, pad, report)
    except TrackingUnavailable as exc:
        if mode == "off":
            raise
        report.setdefault("initial_failure", str(exc))
        report["joint_failure"] = str(exc)
        print(f"[Recovery] {exc}", flush=True)

    start = perf_counter()
    try:
        horizon = pre["t_bounce_abs"] + (.60 if mode == "aggressive" else .45)
        hi = int(np.searchsorted(timing["t_true"], horizon))
        if repair(pre["f0"], hi):
            try:
                return select_joint(pre, candidates, cal, timing, solver, pad, report)
            except TrackingUnavailable as exc:
                report["after_pose_retry"] = str(exc)
        data = collect_recovery(frames, cal, timing, pre, candidates, perc, solver, mode, report)
        try:
            return refit(pre, candidates, data, solver, cal, timing, pad, mode, report)
        except TrackingUnavailable as exc:
            # If the original bounce is at the wickets, magnifying the same
            # empty region cannot help. Test another depth against the pixels.
            if "observed_turn" in pre or (len(data[-1]) >= 3 and mode != "aggressive"):
                raise
            alt = alternative_pre(pre, cal, timing, solver)
            if alt is None:
                raise
            report["first_search_failure"] = str(exc)
            report["alternative_bounce_frame"] = int(np.argmin(abs(timing["t_true"]-alt["t_bounce_abs"])))
            report["first_search"] = {key:report.pop(key) for key in
                                      ("search", "crop_inferences", "rejected_fits")}
            data = collect_recovery(frames, cal, timing, alt, candidates, perc, solver, mode, report)
            return refit(alt, candidates, data, solver, cal, timing, pad, mode, report)
    finally:
        report["joint_retry_seconds"] = round(perf_counter()-start, 3)


def analyze(args, met, frames, cal, fps, timing, perc, solver, first, window, report):
    from .flight_recovery import recover_flight
    from .delivery_window import locate, off_lane
    from .visual_recovery import needs_zoom, record_visual, visual_flight, zoom_turn

    # Keep the original mapping for downstream contact/deflection and Wide
    # reviews. Only the delivery fit and its retries use this restricted copy.
    if (window is None and getattr(args, "contact_frame", None) is None
            and report.get("camera_profile") == "close"
            and not getattr(args, "no_delivery_window", False)):
        bound = locate(frames, cal, timing, first)
        if bound:
            report["delivery_window"] = bound
            # Keep earlier observations. An apparently strong late descent
            # can itself be a shot returning off the net.
            window = 0, bound["end"]
            first = {i: row for i, row in first.items() if i <= bound["end"]}
            timing = dict(timing, delivery_end=bound["end"])

    visual = visual_flight(first, timing)
    record_visual(visual, report, timing, cal)
    try:
        fit, pad = _standard_analysis(args, met, frames, cal, fps, timing, perc, solver,
                                      first, window, report)
        if fit is not None or args.recovery == "off":
            return fit, pad
    except TrackingUnavailable as exc:
        if args.recovery == "off":
            raise
        report["failure"] = str(exc)

    report.setdefault("initial_failure", report["failure"])
    if needs_zoom(visual, timing, cal=cal, window=window):
        visual = zoom_turn(frames, cal, timing, first, perc, visual, report, window)
    fit, review = recover_flight(frames, cal, timing, first, perc, solver, report,
                                 args.allow_estimated, visual=visual)
    if fit is not None:
        report.pop("failure", None)
        report.pop("estimate", None)
        return fit, None
    if report.get("turn_fit_failure"):
        report["failure"] = report["turn_fit_failure"]
    if review is not None:
        report["estimate"] = review
        report["image_turn_frame"] = review["image_turn_frame"]
    if args.allow_estimated and "estimate" in report:
        if report.get("camera_profile") == "close" and off_lane(report["estimate"]["points"], cal):
            report.pop("estimate")
            report["failure"] = "Estimated track stays outside the active batting lane"
            raise TrackingUnavailable(report["failure"])
        return None, None
    raise TrackingUnavailable(report["failure"])


def _standard_analysis(args, met, frames, cal, fps, timing, perc, solver, first, window, report):
    elevated = report.get("camera_profile") == "elevated"

    def incoming():
        if elevated:
            try:
                return fit_elevated(first,cal,timing,solver)
            except TrackingUnavailable as exc:
                if args.recovery == "off":
                    raise
                from .bounce_recovery import recover_turn
                recovered = recover_turn(frames,cal,timing,first,solver,report)
                if recovered is None:
                    raise
                report.setdefault("initial_failure", str(exc))
                print(f"[Recovery] Rejoined ball track {report['bounce_recovery']}", flush=True)
                return recovered
        return solver.fit_pre_bounce_ransac(first,cal,timing)

    def repair(lo, hi):
        if window is not None:
            lo, hi = max(lo, window[0]), min(hi, window[1])
        return repair_poses(met, frames, cal, fps, lo, hi, args.cal_fallback, report)

    try:
        pre = incoming()
    except TrackingUnavailable as exc:
        if args.recovery == "off":
            raise
        report.setdefault("initial_failure", str(exc))
        lo, hi = window or (0, len(frames)-1)
        fixed = repair(lo, hi)
        if not fixed:
            if elevated and args.allow_estimated:
                from .bounce_recovery import image_arc
                estimate = image_arc(frames, cal, timing, first, solver.pitch_length_m)
                if estimate is not None:
                    report.update(estimate=estimate, failure=str(exc),
                                  image_turn_frame=estimate["image_turn_frame"])
                    return None, None
            raise
        for i in fixed:
            first.update(perc.detect_pass1_topk(frames, cal, fps, conf_thresh=.04, top_k=5,
                                                frame_range=(i, i)))
        if args.filter_static:
            from .gating import filter_static_candidates
            first, _ = filter_static_candidates(frames, first, step=args.frame_stride)
        pre = incoming()

    times = timing["t_true"]
    report["stage"] = "post-bounce flight"
    bounce = pre["t_bounce_abs"]
    report["initial_bounce_frame"] = int(np.argmin(abs(times-bounce)))
    # Retain measured pixels even if the subsequent joint fit is rejected.
    report["incoming_pixels"] = [
        dict(frame=int(p["frame"]), u=float(p["u"]), v=float(p["v"]))
        for p in pre["pre_inliers"]
    ]
    if len(pre["pre_inliers"]) >= 5 and report.get("camera_profile") == "close":
        report["incoming_span"] = [int(pre["pre_inliers"][0]["frame"]),
                                   int(pre["pre_inliers"][-1]["frame"])]
        bound = report.get("delivery_window")
        if bound and times[bound["approach_start"]] > bounce+.15:
            report["conflicting_approach"] = report.pop("delivery_window")
            timing.pop("delivery_end", None)
        if "delivery_window" not in report and times[0] <= bounce <= times[-1]:
            # A measured descent alone can veto an unrelated zoom. It
            # cannot supply a swing frame when the zoom detector has none.
            report["zoom_window"] = dict(
                start=int(np.searchsorted(times, times[report["incoming_span"][0]]-.2)),
                zoom_start=int(np.searchsorted(times, bounce-.12)),
                end=int(np.searchsorted(times, bounce+.55, side="right")-1))
    if "delivery_end" in timing and bounce > times[timing["delivery_end"]]:
        raise TrackingUnavailable("Fitted bounce occurs after the delivery window")
    print(f"[Pre-Bounce] f0={pre['f0']} | {len(pre['pre_inliers'])} inliers | "
          f"RMSE={pre['rmse_px']:.2f}px | bounce Y={pre['r_bounce'][1]:.2f}m")
    candidates = perc.harvest_pass2_postbounce_cone(frames, cal, fps, pre, first, timing=timing)
    if elevated:
        cue = release_cue(frames,cal,timing,pre,perc.pose_model) if args.pose_model else None
        if cue is not None:
            pre["release_cue"] = cue
        found = measure_gaps(frames,cal,timing,pre,candidates) if args.recovery != "off" else []
        report["elevated_fit"] = dict(turn_seconds=pre["observed_turn"],
                                      anchor_m=pre["bounce_anchor"].tolist(),
                                      release_cue=cue, motion_candidates=found)
        print(f"[Elevated] Turn {pre['observed_turn']:.4f}s | Release cue {cue is not None} | Motion frames {found}")
    arrival = int(np.argmin(abs(times-(bounce+.14))))
    pad = (perc.detect_batter_pad_box(frames, cal, arrival)
           if args.pose_model and cal["valid_pose"][arrival] else None)
    try:
        fit = retry_joint(frames, cal, timing, pre, candidates, perc, solver, pad,
                          args.recovery, report, repair)
        return fit, pad
    except TrackingUnavailable as exc:
        report["failure"] = str(exc)
        estimate = image_estimate(pre, cal, timing, solver, report)
        if args.allow_estimated and args.recovery != "off" and (
                estimate is None or estimate.get("predicted_frames")):
            from .short_flight import incoming_review
            estimate = incoming_review(pre, cal, timing, solver) or estimate
        if not args.allow_estimated or estimate is None:
            raise
        report["estimate"] = estimate
        return None, None


def image_estimate(pre, cal, timing, solver, report):
    """Conservative 2D review only. Never manufacture an impact or a verdict."""
    times = timing["t_true"]
    rb, v = pre["r_bounce"], pre["v_at_bounce"]
    speed = 3.6*np.linalg.norm(pre["v0"])
    tb = pre["t_bounce_abs"]
    anchors = [p for p in pre["pre_inliers"] if times[p["frame"]] <= tb
               and p["source"] in DETECTOR_SOURCES and not timing["is_dup"][p["frame"]]]
    if (len({times[p["frame"]] for p in anchors}) < 5 or not 40 <= speed <= 170
            or not 0 <= pre["rmse_px"] <= 6. or not 3 <= rb[1] <= solver.pitch_length_m-.3
            or abs(rb[0]) > 2 or abs(rb[2]-BALL_RADIUS_M) > .02 or v[2] >= 0
            or tb > times[-1] or tb-times[anchors[-1]["frame"]] > MAX_OBSERVATION_GAP):
        return None
    start = anchors[0]["frame"]
    chain = []
    last = times[start]
    for p in pre["full_chain"]:
        i = p["frame"]
        if i < start or timing["is_dup"][i] or p["source"] not in DETECTOR_SOURCES:
            continue
        if times[i]-last > MAX_OBSERVATION_GAP+1e-6 or times[i] > tb+.7:
            break
        chain.append(dict(frame=int(i), u=float(p["u"]), v=float(p["v"]), source=p["source"]))
        last = times[i]
    if len(chain) < 5:
        return None
    # Look for a downward-then-upward turn. This is an image cue only.
    k = int(np.argmax([p["v"] for p in chain]))
    if (k >= 3 and k+2 < len(chain) and chain[k]["v"]-chain[k-3]["v"] > 12
            and chain[k]["v"]-chain[k+2]["v"] > 8):
        turn = chain[k]["frame"]
        report["image_turn_frame"] = turn
        if abs(times[turn]-tb) > max(.06, 2/timing["effective_fps"]):
            report["bounce_warning"] = "Image turn and fitted bounce disagree"
    future = []
    if last <= tb+.005:
        # Only project a short, unobstructed segment after a well-supported descent.
        v1 = np.array([v[0]*.90, v[1]*.86, max(1., -v[2]*.56)])
        ids = np.flatnonzero((times > tb+.005) & (times <= tb+.25) & ~timing["is_dup"])
        if "delivery_end" in timing:
            ids = ids[ids <= timing["delivery_end"]]
        xyz = integrate_rk4_drag(rb, v1, times[ids]-tb, k_d=solver.k_d)[0]
        for i, pos in zip(ids, xyz):
            if pos[1] >= solver.pitch_length_m-.65 or pos[2] < BALL_RADIUS_M:
                break
            u, w = cv2.projectPoints(pos, cal["rvecs"][i], cal["tvecs"][i],
                                     cal["K"], cal["dist"])[0].ravel()
            if not (0 <= u < cal["W"] and 0 <= w < cal["H"]):
                break
            future.append(dict(frame=int(i), u=float(u), v=float(w), source="prediction"))
    trail = chain + future
    if not all(cal["valid_pose"][start:trail[-1]["frame"]+1]):
        return None
    if any(start < i <= trail[-1]["frame"] for i in cal.get("motion_breaks", ())):
        return None
    if not future and last <= tb+.005:
        return None
    return dict(points=trail, predicted_frames=len(future), decision_basis="estimated_only")
