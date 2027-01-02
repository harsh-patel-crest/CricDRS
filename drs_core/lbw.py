"""Evidence gates for a single-camera model review of a bounced delivery."""
import numpy as np
import cv2

from .metrology import BALL_RADIUS_M, WICKET_OUTER_HALF_W, STUMP_HEIGHT
from .physics_drs import DETECTOR_SOURCES, tracking_issues


def add_review_args(parser):
    parser.add_argument("--capture-fps", type=float,
                        help="Physical frame rate before slow-motion encoding. Default uses video FPS (fallback 30).")
    parser.add_argument("--delivery", choices=("legal","no-ball","unknown"), default="unknown")
    parser.add_argument("--first-contact", choices=("pad","bat","simultaneous","none","unknown"),
                        default="unknown", help="First interception established by external review")
    parser.add_argument("--shot", choices=("played","no-shot","unknown"), default="unknown")
    parser.add_argument("--contact-frame", type=int, help="Zero-based externally reviewed interception frame")
    parser.add_argument("--contact-depth-m", type=float,
                        help="Independently measured distance in front of striker's stumps at reviewed contact")
    parser.add_argument("--contact-depth-sigma-m", type=float,
                        help="Standard uncertainty of the independent contact distance in metres")


def evidence(args):
    return dict(delivery=args.delivery, first_contact=args.first_contact, shot=args.shot,
                frame=args.contact_frame, hand=getattr(args,"batter_hand",None))


def calibration_error(cal, track, frame):
    """Convert a local pixel error to metres transverse to the viewing ray."""
    quality = cal.get("quality") or {}
    wicket = quality.get("max_wicket_sigma_px")
    if wicket is None or "K" not in cal:
        return None
    depth = (cv2.Rodrigues(np.asarray(cal["rvecs"][frame],float))[0]@
             np.array(track["r_stumps"])+np.asarray(cal["tvecs"][frame]).reshape(3))[2]
    f = np.asarray(cal["K"])[0,0]
    if not np.isfinite([depth, f, wicket]).all() or depth <= 0 or f <= 0 or wicket < 0:
        return None
    pixel_error = np.hypot(wicket, max(1.,cal.get("median_rmse_px",0.)))
    if "interpolation_error_px" in cal:
        errors = cal["interpolation_error_px"]
        if not 0 <= frame < len(errors) or not 0 <= errors[frame] < np.inf:
            return None
        pixel_error = np.hypot(pixel_error, errors[frame])
    return float(pixel_error*depth/f)


def validate_lbw(track, cal, facts, contact):
    """Return a conditional model result only when the required facts are known."""
    reasons = []
    outcome = dict(status="withheld", decision=None, reasons=reasons, inputs=facts)
    if not track or track.get("decision_basis")=="estimated_only":
        reasons.append("No validated full flight")
        return outcome
    issues = tracking_issues(track,cal)
    if issues:
        reasons.extend(issues)
        return outcome
    if facts.get("delivery")=="no-ball" or facts.get("first_contact") in ("bat","simultaneous","none"):
        return dict(outcome,status="excluded",decision="NOT OUT",
                    reasons=["Reviewed delivery or first interception excludes LBW"])
    if facts.get("delivery")!="legal":
        reasons.append("Delivery legality unknown")
    if facts.get("first_contact")!="pad":
        reasons.append("Pad-first contact unconfirmed")
    if facts.get("hand")!=track["batter_hand"]:
        reasons.append("Batter hand unconfirmed")
    i = track["impact_frame"]
    if track["impact_source"]!="reviewed_frame" or facts.get("frame")!=i:
        reasons.append("First interception frame unconfirmed")
    if contact.get("deflection") and abs(contact["nearest_frame"]-i)>1:
        reasons.append("Reviewed frame conflicts with detected deflection")
    if contact.get("status")=="bat_candidate" or contact.get("classification")=="bat_candidate":
        reasons.append("Check conflicting blade evidence")
    if facts.get("first_contact")=="pad" and contact.get("classification") in ("ambiguous","wicket_candidate"):
        reasons.append("Review conflicting contact evidence")
    post = {p["frame"] for p in track["inliers"] if p["phase"]=="post" and p["frame"]<=i
            and p["source"] in DETECTOR_SOURCES and p["err_px"]<=7. and p["t_true"]>track["t_bounce_abs"]}
    if len(post)<3 or max(post,default=-10)<i-1:
        reasons.append("Insufficient detector support up to interception")
    quality = cal.get("quality") or {}
    camera = calibration_error(cal,track,i)
    focal = quality.get("max_focal_relative_sigma")
    if (camera is None or quality.get("grade") not in ("measured","recovered")
            or focal is None or not 0 <= focal <= .15):
        reasons.append("Camera uncertainty unresolved")
    if reasons:
        return outcome

    # Propagate a camera error floor and the fit covariance separately.
    # These margins are conservative screening heuristics, not ICC tolerances.
    unc = track["uncertainty"]
    if any(not 0 <= unc.get(key,-1.) < np.inf for key in
           ("pitch_sigma_x_m","impact_sigma_x_m","half_frame_x_m")):
        reasons.append("Missing line or exposure uncertainty")
        return outcome
    dx,dz = [float(2*np.hypot(camera,unc["stumps_sigma_"+axis+"_m"])) for axis in "xz"]
    pitch_margin = float(2*np.hypot(camera,unc["pitch_sigma_x_m"]))
    bounce = track.get("bounce_review")
    if bounce:
        if bounce["status"] != "estimated":
            reasons.append("Bounce uncertainty unresolved")
            return outcome
        pitch_margin = max(pitch_margin,bounce["margin_xy_m"][0])
    impact_margin = float(2*np.hypot(camera,unc["impact_sigma_x_m"])+unc["half_frame_x_m"])
    if not np.isfinite([dx,dz,pitch_margin,impact_margin]).all():
        reasons.append("Unresolved uncertainty")
        return outcome
    side = -1 if track["batter_hand"]=="RHB" else 1
    pitch = side*track["r_bounce"][0]
    impact = side*track["r_impact"][0]
    x,_,z = track["r_stumps"]
    w,r,h = WICKET_OUTER_HALF_W,BALL_RADIUS_M,STUMP_HEIGHT
    outcome["margins_m"] = dict(camera=camera, pitch=pitch_margin, impact=impact_margin,
                                wicket_x=dx, wicket_z=dz)
    depth_fields = ("impact_sigma_y_m", "impact_sigma_z_m", "half_frame_y_m", "half_frame_z_m")
    if "measured_depth" in track or any(key in unc for key in depth_fields):
        if any(not 0 <= unc.get(key, -1.) < np.inf for key in depth_fields):
            reasons.append("Missing depth or height uncertainty")
            return outcome
        # Local sensitivity to focal scale around the anchored wicket plane.
        depth = track["impact_dist_from_stumps_m"]
        depth_sigma = max(unc["impact_sigma_y_m"], track.get("measured_depth", {}).get("depth_sigma_m", 0.))
        dy = 2*float(np.hypot(depth_sigma, focal*depth)) + unc["half_frame_y_m"]
        height = 2*float(np.hypot(camera, unc["impact_sigma_z_m"])) + unc["half_frame_z_m"]
        if not np.isfinite([dy, height]).all() or min(dy, height) < 0:
            reasons.append("Unresolved contact depth or height")
            return outcome
        outcome["margins_m"].update(impact_depth=dy, impact_height=height)
        if depth <= dy or track["r_impact"][2] - height <= r:
            reasons.append("Contact uncertainty overlaps wicket plane or ground")
            return outcome
    shot = facts.get("shot")
    if (pitch+pitch_margin < -w or impact+impact_margin < -w-r
            or (impact-impact_margin > w+r and shot=="played")
            or abs(x)-dx > w+r or z-dz > h+r):
        return dict(outcome,status="model",decision="NOT OUT",reasons=["Clear exclusion outside uncertainty margins"])
    if pitch-pitch_margin <= -w:
        reasons.append("Pitching overlaps leg boundary")
    if impact-impact_margin < -w or (impact+impact_margin>w and shot!="no-shot"):
        reasons.append("Shot intent required outside off" if shot=="unknown" and impact>w
                       else "Impact overlaps line boundary")
    if abs(x)+dx>w or z+dz>h or z-dz<0:
        reasons.append("Wicket projection overlaps a boundary")
    if reasons:
        return outcome
    return dict(outcome,status="model",decision="OUT")


def review_delivery(track, estimate, frames, first, cal, timing, solver, detector, facts, project=False, perception=None):
    from .refinement import refine_short
    from .contact import assess_contact, check_stance, classify_contact
    from .wicket import wicket_motion
    from .uncertainty import bounce_review
    if track is None and estimate and facts.get("frame") is not None:
        if any(p["frame"] > facts["frame"] for p in estimate["points"]):
            from .metrology import TrackingUnavailable
            raise TrackingUnavailable("Estimated flight extends beyond reviewed contact")
    original = None
    if track is None and estimate and "curves_3d" in estimate:
        for key in ("projection_review","wicket_targets_m","projection_check"):
            estimate.pop(key,None)
        original = dict(estimate)
        # The whole-delivery fit already solved both legs together.
        if "whole_flight" not in estimate:
            estimate.update(refine_short(original,cal,timing,solver))
        estimate.setdefault("projection_check",dict(status="withheld",reason="No supported joint departure"))
        estimate["batter_hand"] = facts.get("hand")
    flight = track or estimate
    poses = {}
    def cached_pose(images, camera, i):
        if i not in poses:
            poses[i] = detector(images,camera,i) if detector else None
        return poses[i]

    contact = assess_contact(flight or {},first,frames,cal,timing,solver,cached_pose,perception)
    if (flight and (contact.get("pad_candidate") or contact.get("bat_candidate"))
            and facts.get("frame") is None
            and flight.get("impact_source") != "reviewed_frame"
            and facts.get("first_contact","unknown") in ("unknown","pad")):
        contact = check_stance(flight,original,contact,frames,cal,timing,solver,cached_pose)
    if flight and "curves_3d" in flight:
        classify_contact(contact,wicket_motion(flight,frames,cal,timing))
        # Report the strength of the visual cue separately from track quality
        # and reviewed facts. The last inlier is never evidence of contact.
        joint = contact.get("interception", {})
        contact["visual_support"] = (
            "conflicting" if contact["classification"] == "ambiguous" or
            any(contact.get(key, {}).get("status") == "conflict" for key in ("stance","interception"))
            else "corroborated" if joint.get("status") in ("supported","refined") and
            contact["classification"] in ("bat_candidate","pad_candidate")
            else "deflection_only" if contact.get("deflection")
            else "unresolved")
        flight["bounce_review"] = bounce_review(flight,cal,timing,facts.get("hand"))
        if "projection_check" in flight:
            flight["projection_check"]["displayed"] = bool(project and "projection_review" in flight)
    if original is not None and not project and "projection_review" in estimate:
        estimate["wicket_targets_m"] = estimate.pop("projection_review")["wicket_targets_m"]
    result = validate_lbw(track,cal,facts,contact)
    if flight is not None:
        flight["contact"] = contact
    if track:
        track.update(lbw=result, decision_basis="reviewed_inputs" if result["decision"] else "unverified_geometry")
        track["verdict"]["pitching"] = track["bounce_review"]["line"]
        if track["impact_source"] != "reviewed_frame" or facts.get("first_contact") != "pad":
            track["verdict"]["impact"] = "UNKNOWN"
        track["verdict"]["decision"] = result["decision"] or "NO CALL"
    return result
