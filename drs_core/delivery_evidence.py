"""Read-only adapter from one validated flight to reusable delivery observations."""
from dataclasses import dataclass
from math import hypot, isfinite

import numpy as np

from .creases import OFFSET
from .lbw import calibration_error
from .metrology import BALL_RADIUS_M, STUMP_HEIGHT, WICKET_OUTER_HALF_W
from .physics_drs import DETECTOR_SOURCES, tracking_issues


@dataclass(frozen=True)
class Passage:
    frame: int  # nearest supporting exposure, not necessarily the instant of crossing
    time_s: float
    xyz_m: tuple[float, float, float]
    margin_x_m: float
    bracket: tuple[int, int]
    margin_z_m: float | None = None


@dataclass(frozen=True)
class Wicket:
    target_m: tuple[float, float, float]
    arrival_s: float
    intersects: bool
    motion_frame: int | None
    confirmation_frame: int | None
    changed_rods: tuple[int, ...]
    detector_frames: tuple[int, ...]


@dataclass(frozen=True)
class DeliveryEvidence:
    issues: tuple[str, ...] = ()
    contact: str = "unresolved"
    deflection: bool = False
    passage: Passage | None = None
    passage_issue: str | None = None
    wicket: Wicket | None = None


def event_summary(track, estimate, facts):
    """Keep legacy fit endpoints separate from externally confirmed contact."""
    flight = track or estimate or {}
    source = flight.get("impact_source")
    reviewed = bool(track and source == "reviewed_frame" and facts.get("frame") is not None
                    and facts["frame"] == track["impact_frame"]
                    and facts.get("first_contact") in ("pad", "bat", "simultaneous"))
    contact = flight.get("contact") or {}
    last = flight.get("last_observation_frame")
    if last is None and estimate and not track:
        last = max((p["frame"] for p in estimate.get("points", ())
                    if p.get("source") != "prediction"), default=None)
    arrival = None
    if track:
        last = max((p["frame"] for p in track["inliers"] if p["frame"] <= track["impact_frame"]
                    and 0 <= p["err_px"] <= 7), default=None)
        arrival = track["t0_abs"] + track["t_stumps_rel"]
    return dict(last_observation_frame=last, impact_source=source,
                contact_frame=facts["frame"] if reviewed else None,
                contact_type=facts.get("first_contact", "unknown"),
                contact_status="reviewed" if reviewed else "unconfirmed",
                deflection_candidate_frame=contact.get("nearest_frame") if contact.get("deflection") else None,
                projected_wicket_time_s=arrival)


def _passage(track, cal, observations):
    # post_to_impact is sampled uniformly in physical time. Never use the
    # uninterrupted extension past the last observation for a Wide.
    curve = np.asarray(track["curves_3d"]["post_to_impact"], dtype=float)
    y = cal["pitch_length_m"] - OFFSET
    if (len(curve) < 2 or not np.isfinite(curve).all() or
            not np.all(np.diff(curve[:, 1]) > 0) or not curve[0, 1] <= y <= curve[-1, 1]):
        return None, "Measured post-bounce path does not cross the popping crease"
    start = track["t_bounce_abs"]
    end = track["t0_abs"] + track["t_impact_rel"]
    when = float(np.interp(y, curve[:, 1], np.linspace(start, end, len(curve))))
    pairs = [(a, b) for a, b in zip(observations, observations[1:])
             if a[0] <= when <= b[0] and 0 < b[0] - a[0] <= .08]
    if not pairs:
        return None, "No close detector observations on both sides of the crease crossing"
    a, b = min(pairs, key=lambda pair: pair[1][0] - pair[0][0])
    frame = min((a, b), key=lambda p: abs(p[0] - when))[1]
    quality = cal.get("quality") or {}
    camera = calibration_error(cal, track, frame)
    unc = track["uncertainty"]
    errors = [unc.get(k, -1) for k in ("impact_sigma_x_m", "stumps_sigma_x_m", "half_frame_x_m")]
    focal = quality.get("max_focal_relative_sigma")
    if (quality.get("grade") not in ("measured", "recovered") or
            focal is None or not 0 <= focal <= .15 or
            not all(v is not None and isfinite(v) and v >= 0 for v in [camera, *errors])):
        return None, "Camera or lateral uncertainty unresolved"
    # Conservative screening allowance, not a calibrated probability.
    margin = 2 * hypot(camera, max(errors[:2])) + errors[2]
    xyz = tuple(float(np.interp(y, curve[:, 1], col)) for col in curve.T)
    if xyz[2] < BALL_RADIUS_M:
        return None, "Possible second bounce before the crease"
    # Use the local vertical speed and the actual bracketing exposure gap.
    times = np.linspace(start, end, len(curve))
    vz = np.interp(when, times, np.gradient(curve[:, 2], times))
    sigma_z = unc.get("impact_sigma_z_m", unc["stumps_sigma_z_m"])
    if not isfinite(sigma_z) or sigma_z < 0:
        return None, "Unresolved vertical uncertainty"
    vertical = 2 * hypot(camera, max(sigma_z, unc["stumps_sigma_z_m"])) + abs(float(vz)) * (b[0]-a[0])/2
    return Passage(frame, when, xyz, margin, (a[1], b[1]), vertical), None


def collect_evidence(track, cal, timing, failure=None):
    """Snapshot scalars only. Never rewrite the track, its LBW verdict or replay."""
    if not track or track.get("decision_basis") == "estimated_only":
        return DeliveryEvidence(issues=(failure or "No validated full flight",))
    issues = tracking_issues(track, cal)
    if issues:
        return DeliveryEvidence(issues=tuple(issues))
    contact = track.get("contact", {})
    kind = contact.get("classification", contact.get("status", "unresolved"))
    deflection = bool(contact.get("deflection") or track["impact_source"] == "trajectory_change")
    observed = sorted({(p["t_true"], p["frame"]) for p in track["inliers"]
                       if p["phase"] == "post" and p["source"] in DETECTOR_SOURCES
                       and p["t_true"] > track["t_bounce_abs"] and 0 <= p["err_px"] <= 7
                       and track["f0"] <= p["frame"] <= track["impact_frame"]
                       and not timing["is_dup"][p["frame"]]})
    passage, reason = _passage(track, cal, observed)
    x, y, z = track["r_stumps"]
    hit = abs(x) <= WICKET_OUTER_HALF_W + BALL_RADIUS_M and BALL_RADIUS_M <= z <= STUMP_HEIGHT + BALL_RADIUS_M
    arrival = track["t0_abs"] + track["t_stumps_rel"]
    # wicket_motion already verifies exposure support, camera continuity,
    # persistent tilt and temporal agreement. It cannot verify bail removal.
    motion = contact.get("wicket_motion") or {}
    # Recheck the saved motion evidence when a bundle is reviewed again.
    # Duplicated pictures and detector frames outside this fit cannot confirm a break.
    if not motion:
        return DeliveryEvidence(contact=kind, deflection=deflection, passage=passage,
                                passage_issue=reason, wicket=Wicket((x, y, z), arrival, hit, None, None, (), ()))
    times, fps = timing["t_true"], timing["effective_fps"]
    near = tuple(i for t, i in observed if i in motion.get("detector_frames", ())
                 and abs(t-times[i]) <= 1e-5 and 0 <= arrival-times[i] <= .10)
    if near and arrival-times[max(near)] > min(.07, 1.6/fps):
        near = ()
    changes = []
    for change in motion.get("changes", ()):
        pair = change.get("frames", ())[:2]
        if len(pair) != 2:
            continue
        a, b = pair
        if (near and 0 <= a < b < len(times) and not timing["is_dup"][a] and not timing["is_dup"][b]
                and -.6/fps <= times[a]-arrival <= 1.6/fps and 0 < times[b]-times[a] <= .08
                and all(cal["valid_pose"][min(near[0], a):b+1])
                and not any(min(near[0], a) < i <= b for i in cal.get("motion_breaks", ()))):
            changes.append(change)
    confirmation = min((c["frames"][1] for c in changes if c["frames"][0] == motion.get("frame")), default=None)
    wicket = Wicket((x, y, z), arrival, hit, motion.get("frame"), confirmation,
                    tuple(c["rod"] for c in changes), near)
    return DeliveryEvidence(contact=kind, deflection=deflection, passage=passage,
                            passage_issue=reason, wicket=wicket)
