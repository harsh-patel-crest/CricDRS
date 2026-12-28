"""Replay input checks shared by the command line and regression tests."""
import hashlib
import json

from .physics_drs import tracking_issues


DEMO_DIGESTS = {
    "45d1f9ae3528bf5992b9a8230d9e14a5bc7384e6dfc0de5d4be343f360a712c6",
    "9dcd18fdf33f093f7faa814497bc72323db717bf42f5f7bbbcda6ca3a1957a86",
}


def video_digest(path):
    sha = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def check_estimated_review(data, video):
    """A separate reader for limited, labelled trajectories. Never used by DRS."""
    import numpy as np
    est = data["recovery"]["estimate"]
    cal = data["calibration"]
    if (data.get("tracking_status") != "estimated" or data.get("drs") is not None
            or data.get("lbw",{}).get("decision") is not None or "verdict" in est
            or est.get("decision_basis") != "estimated_only" or est.get("predicted_frames") != 0
            or "curves_3d" not in est or set(est["curves_3d"]) != {"pre_bounce","post_bounce"}):
        raise ValueError("A separate, decision-free 3D estimate is required")
    if data.get("video_sha256") != video_digest(video):
        raise ValueError("Estimated review video SHA-256 mismatch")
    ids = [p["frame"] for p in est["points"]]
    n = est["incoming_count"]
    if (n < 5 or est["outgoing_count"] < 0 or len(ids) != n+est["outgoing_count"]
            or sorted(set(ids)) != ids or ids[-1] != est["last_observation_frame"]
            or ids[0]<0 or ids[-1]>=len(cal["valid_pose"])
            or not all(cal["valid_pose"][ids[0]:ids[-1]+1])
            or any(ids[0]<j<=ids[-1] for j in cal.get("motion_breaks",[]))):
        raise ValueError("Inconsistent review frames or camera support")
    curves = est["curves_3d"]
    for k,curve in curves.items():
        if k=="post_bounce" and not est["outgoing_count"] and not curve:
            continue
        if np.shape(curve) != (len(curve),3) or len(curve)<2 or not np.isfinite(curve).all():
            raise ValueError("Invalid review curve")
    if bool(est["outgoing_count"]) != bool(curves["post_bounce"]):
        raise ValueError("Inconsistent departure")
    projection = est.get("projection_review")
    if projection:
        arc = np.asarray(projection["path"])
        targets = np.asarray(projection["wicket_targets_m"])
        if (est["outgoing_count"]<2 or projection.get("eligible_for_lbw") is not False
                or len(arc)<2 or arc.shape!=(len(arc),3) or not np.isfinite(arc).all()
                or len(targets)<2 or targets.shape!=(len(targets),3) or not np.isfinite(targets).all()
                or not np.allclose(arc[0],curves["post_bounce"][-1],atol=.0001)
                or not np.isclose(arc[-1,1],cal["pitch_length_m"])
                or not np.allclose(targets[:,1],cal["pitch_length_m"])
                or not np.allclose(np.ptp(targets,axis=0),projection["span_m"])):
            raise ValueError("Invalid illustrative projection")
    return est


def check_bundle(data, video):
    if data.get("tracking_status") == "estimated":
        raise ValueError("Estimated review only. No validated DRS replay exists.")
    if data.get("tracking_status") == "unavailable" or not data.get("drs"):
        raise ValueError("Tracking unavailable. " + data.get("reason", "Reanalyze the delivery."))
    cal = data["calibration"]
    drs = data["drs"]
    if "rvecs" not in cal or "tvecs" not in cal:
        raise ValueError("Missing camera poses. Reanalyze this video.")
    if not 0 <= drs["impact_frame"] < min(len(cal["rvecs"]), len(cal["tvecs"])):
        raise ValueError("No pose at impact.")
    if data.get("video_sha256") and video_digest(video) != data["video_sha256"]:
        raise ValueError("This video differs from the analyzed file (SHA-256 mismatch).")
    if data.get("review"):
        # Only the two shipped demonstrations may skip automatic evidence checks.
        canonical = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
        if hashlib.sha256(canonical).hexdigest() in DEMO_DIGESTS:
            return
        raise ValueError("Unrecognized review. Use an automatic bundle or a supplied demo.")
    if "lbw" in data or "lbw" in drs or drs.get("decision_basis") in ("reviewed_inputs","unverified_geometry"):
        from .lbw import validate_lbw
        review = drs.get("lbw") or {}
        if not review or data.get("lbw") != review:
            raise ValueError("Missing or inconsistent LBW evidence")
        checked = validate_lbw(drs,cal,review["inputs"],drs.get("contact",{}))
        if (checked["decision"] or "NO CALL") != drs["verdict"]["decision"] or checked != review:
            raise ValueError("LBW result differs from the supplied evidence")
    issues = tracking_issues(drs, cal)
    if issues:
        raise ValueError("Tracking unavailable. " + " | ".join(issues))
