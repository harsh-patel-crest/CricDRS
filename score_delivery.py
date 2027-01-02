"""Score one saved delivery against held-out, independently measured labels."""
import argparse
import json
import math
from pathlib import Path
from statistics import median


def score(bundle, labels):
    if not labels.get("video_sha256") or labels["video_sha256"] != bundle.get("video_sha256"):
        raise ValueError("Labels must identify the same source video by SHA-256")
    info = bundle.get("recovery", {})
    fit = bundle.get("drs") or {}
    ball_only = bundle.get("reviews", {}).get("ball")
    if ball_only and "points" in bundle:
        overlay = dict(source="ball_only", bounce_frame=ball_only.get("possible_bounce_frame"),
                       points=[dict(p, interpolated=False) for p in bundle["points"]])
    else:
        overlay = info.get("overlay_trajectory") if fit else info.get("trajectory_2d")
    overlay = overlay or {}
    points = {p["frame"]: p for p in overlay.get("points", []) if not p["interpolated"]}
    result = dict(tracking=ball_only["status"] if ball_only else bundle["tracking_result"],
                  overlay_source=overlay.get("source", "2d") if overlay else None)
    if "centres_px" in labels:
        refs = labels["centres_px"]
        if any(int(i) < 0 or str(int(i)) != i or len(xy) != 2 or not all(map(math.isfinite, xy))
               for i, xy in refs.items()):
            raise ValueError("Use zero-based frame keys and finite [u, v] centres")
        errors = {i: math.dist(xy, [points[int(i)]["u"], points[int(i)]["v"]])
                  for i, xy in refs.items() if int(i) in points}
        result["overlay"] = dict(labelled=len(refs), matched=len(errors),
                                 within_5px=sum(v <= 5 for v in errors.values()),
                                 median_px=median(errors.values()) if errors else None,
                                 max_px=max(errors.values(), default=None), error_px=errors)
    if "bounce_frame" in labels:
        marker = overlay.get("bounce_frame")
        result["bounce_frame_delta"] = None if marker is None else marker - labels["bounce_frame"]
    if "bounce_xy_m" in labels:
        result["bounce_error_m"] = math.dist(fit["r_bounce"][:2], labels["bounce_xy_m"]) if fit else None
    if "wicket_xz_m" in labels:
        result["wicket_error_m"] = math.dist(fit["r_stumps"][::2], labels["wicket_xz_m"]) if fit else None
    if "contact_frame" in labels:
        events = info.get("events", {})
        candidate = events.get("deflection_candidate_frame")
        # A supplied frame is an input. Only score autonomous candidates.
        result["candidate_delta_frames"] = (candidate-labels["contact_frame"]
                                            if candidate is not None and fit.get("impact_source") != "reviewed_frame"
                                            else None)
    if "contact_xyz_m" in labels:
        # Compare reconstructed position at the independently reviewed exposure.
        # Never score the same depth measurement that constrained the solver.
        eligible = (fit.get("impact_source") == "reviewed_frame" and "measured_depth" not in fit
                    and fit["impact_frame"] == labels.get("contact_frame"))
        result["reviewed_position_error_m"] = (math.dist(fit["r_impact"], labels["contact_xyz_m"])
                                               if eligible else None)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("labels", type=Path)
    args = parser.parse_args()
    data, refs = (json.loads(path.read_text(encoding="utf8")) for path in (args.bundle, args.labels))
    try:
        print(json.dumps(score(data, refs), indent=2, allow_nan=False))
    except (ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))
