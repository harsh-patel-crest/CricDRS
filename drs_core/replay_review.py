"""Derive the four broadcast cards and the visible contact without altering evidence."""
from dataclasses import dataclass

import numpy as np

from .metrology import BALL_RADIUS_M, DEFAULT_PITCH_LENGTH, STUMP_HEIGHT, WICKET_OUTER_HALF_W
from .physics_drs import DETECTOR_SOURCES, MAX_IMPACT_DISTANCE, integrate_rk4_drag

UMPIRE = "UMPIRE'S CALL"


@dataclass
class ReplayReview:
    frame: int
    marker: np.ndarray | None
    post: np.ndarray
    future: np.ndarray
    cards: dict
    basis: str
    video_frame: int | None = None

    @property
    def display_frame(self):
        return int(self.frame if self.video_frame is None else self.video_frame)

    @property
    def display_cards(self):
        """Keep the legacy model categories separate from the published decision."""
        if self.basis in ("estimated", "unverified", "conditional"):
            return dict(self.cards, decision="NO DECISION")
        return self.cards


def _line(x, hand, radius=0.):
    if abs(x) <= WICKET_OUTER_HALF_W:
        return "IN LINE"
    if abs(x) <= WICKET_OUTER_HALF_W+radius:
        return UMPIRE
    if hand not in ("RHB", "LHB"):
        return "OUTSIDE"
    return "OUTSIDE OFF" if (x < 0) == (hand == "RHB") else "OUTSIDE LEG"


def _wickets(targets, dx=0., dz=0.):
    if not len(targets):
        return "UNKNOWN"
    w, h, r = WICKET_OUTER_HALF_W, STUMP_HEIGHT, BALL_RADIUS_M
    x, _, z = np.asarray(targets, float).T
    if np.all((abs(x)+dx <= w) & (z+dz <= h) & (z-dz >= 0)):
        return "HITTING"
    if np.all((abs(x)-dx > w+r) | (z-dz > h+r) | (z+dz < -r)):
        return "MISSING"
    return UMPIRE


def _deflection(drs, cal):
    contact = drs.get("contact", {})
    kink = contact.get("deflection")
    if any(contact.get(k,{}).get("status") == "conflict" for k in ("stance","interception")):
        return None
    if not kink or drs.get("impact_source") == "reviewed_frame":
        return None
    if contact.get("status") not in ("pad_candidate", "bat_candidate", "ambiguous"):
        return None
    i, a = contact["nearest_frame"], contact["anchor_frame"]
    point = np.asarray(kink["position_m"], float)
    length = cal.get("pitch_length_m", DEFAULT_PITCH_LENGTH)
    poses = cal["valid_pose"]
    lo, hi = sorted((a,i))
    if (not 0 <= lo <= hi < len(poses) or not all(poses[lo:hi+1])
            or any(lo < j <= hi for j in cal.get("motion_breaks", ()))
            or len(set(kink["frames"])) < 3 or min(kink["frames"]) <= a
            or not any(row["frame"] == i for row in contact["window"])
            or point.shape != (3,) or not np.isfinite(point).all()
            or not drs["r_bounce"][1] < point[1] < length
            or length-point[1] > MAX_IMPACT_DISTANCE or point[2] < BALL_RADIUS_M):
        return None
    dt = (kink["time_s"]-drs["t_bounce_abs"])*drs.get("time_scale", 1.)
    if not 0 < dt <= 2.:
        return None
    # Re-sample the incoming flight up to the continuous event, even when it
    # falls between two exposures. Never append a deflected ball to this fit.
    post = integrate_rk4_drag(np.array(drs["r_bounce"]), np.array(drs["v1"]),
                              np.linspace(0.,dt,36))[0]
    if np.linalg.norm(post[-1]-point) > .005:
        return None
    post[-1] = point
    return i, point, post


def _automatic_call(drs, cal, cards, frame, point):
    """Conditional model only. Require positive evidence for both object locations."""
    from .lbw import calibration_error

    contact = drs.get("contact", {})
    facts = drs.get("lbw", {}).get("inputs", {})
    if contact.get("classification") in ("ambiguous","unresolved","wicket_candidate"):
        return UMPIRE
    joint = contact.get("interception")
    if joint and (joint.get("order") != contact.get("status")
                  or joint.get("status") not in ("supported","refined")):
        return UMPIRE
    if (point is None or contact.get("status") not in ("pad_candidate", "bat_candidate")
            or facts.get("first_contact","unknown") != "unknown"
            or facts.get("delivery") == "no-ball" or drs.get("impact_source")=="reviewed_frame"):
        return UMPIRE
    row = next(r for r in contact["window"] if r["frame"] == frame)
    # A missing blade detector is not evidence that the blade was clear.
    if "pad_near" not in row or "bat_near" not in row or row["pad_near"] == row["bat_near"]:
        return UMPIRE
    if any(r.get("bat_near" if row["pad_near"] else "pad_near") for r in contact["window"]):
        return UMPIRE
    quality = cal.get("quality", {})
    camera = calibration_error(cal, drs, frame)
    if (camera is None or quality.get("grade") not in ("measured","recovered")
            or not 0 <= quality.get("max_focal_relative_sigma", 1.) <= .15):
        return UMPIRE
    times = {p["t_true"] for p in drs["inliers"] if p["phase"] == "post"
             and p["source"] in DETECTOR_SOURCES and p["err_px"] <= 7.
             and drs["t_bounce_abs"] < p["t_true"] <= contact["deflection"]["time_s"]}
    if len(times) < 3 or contact["deflection"]["time_s"]-max(times) > .1:
        return UMPIRE
    if row["bat_near"] or cards["wickets"] == "MISSING":
        return "NOT OUT"
    unc = drs["uncertainty"]
    pitch = 2*np.hypot(camera,unc.get("pitch_sigma_x_m",np.inf))
    impact = 2*np.hypot(camera,unc.get("impact_sigma_x_m",np.inf))+unc.get("half_frame_x_m",np.inf)
    w = WICKET_OUTER_HALF_W
    if cards["pitching"]=="OUTSIDE LEG" and abs(drs["r_bounce"][0])-pitch > w:
        return "NOT OUT"
    if (cards["wickets"] == "HITTING" and abs(point[0])+impact <= w
            and (abs(drs["r_bounce"][0])+pitch <= w or cards["pitching"]=="OUTSIDE OFF")):
        return "OUT"
    return UMPIRE


def _observed_post(drs, post, timing):
    """Whole-flight fits sample uniformly to the estimated arrival, beyond the data."""
    last = drs["last_observation_frame"]
    if not drs.get("outgoing_count"):
        return []
    end = drs.get("last_observation_time_s")
    arrival = drs.get("arrival_time_s")
    timing = timing or {}
    if end is None:
        times = timing.get("t_true")
        if times is not None:
            end = float(times[last])
        elif timing.get("effective_fps") and not timing.get("n_duplicates") and not timing.get("cadence"):
            end = last / timing["effective_fps"]
    if arrival is None and end is not None:
        # Older bundles saved the remaining flight time, but no absolute end.
        arrival = end + drs["whole_flight"].get("unseen_before_batter_s", 0.)
    if end is None:
        return [] if drs["whole_flight"].get("unseen_before_batter_s", 0.) > 0 else post
    if end >= arrival:
        return post
    start = drs["t_bounce_abs"]
    if end <= start or len(post) < 2:
        return []
    u = (end-start) / (arrival-start) * (len(post)-1)
    j = min(int(u), len(post)-2)
    path = np.asarray(post, float)
    return np.vstack((path[:j+1], path[j] + (u-j)*(path[j+1]-path[j])))


def replay_review(drs, cal, timing=None):
    """The on-screen fallback is not a verified OUT or NOT OUT."""
    estimated = drs.get("decision_basis") == "estimated_only"
    curves = drs["curves_3d"]
    projection = drs.get("projection_review") or {}
    contact = _deflection(drs,cal)
    video_frame = None
    if estimated:
        frame = drs["last_observation_frame"]
        post = curves["post_bounce"]
        future = projection.get("path", [])
        targets = projection.get("wicket_targets_m", drs.get("wicket_targets_m", []))
        pitching = _line(drs["r_bounce"][0],drs.get("batter_hand")) if len(post) else "UNKNOWN"
        sensitivity = drs.get("sensitivity", {})
        wickets = "UNKNOWN"
        if len(targets):
            samples = (list(targets) + sensitivity.get("pixel_test_targets_m", [])
                       + sensitivity.get("unconstrained_pixel_targets_m", []))
            if projection.get("path"):
                samples.append(projection["path"][-1])
            camera = drs.get("projection_check",{}).get("camera_sigma_m") or 0.
            wickets = UMPIRE if sensitivity.get("pixel_test_incomplete") else _wickets(samples,2*camera,2*camera)
        cards = dict(pitching=pitching,impact="UNKNOWN",wickets=wickets,decision=UMPIRE)
        marker = None
        basis = "estimated"
        if contact is None:
            # An estimated arrival may be well into the batter's follow-through.
            video_frame = int(frame)
            if drs.get("whole_flight") and len(post):
                post = _observed_post(drs, post, timing)
    else:
        frame = drs["impact_frame"]
        post, future = curves["post_to_impact"], curves["projected_to_stumps"]
        marker = np.array(drs["r_impact"])
        cards = dict(drs["verdict"])
        basis = "reviewed" if drs.get("lbw",{}).get("decision") else "unverified"
        if drs.get("decision_basis") == "reviewed_demo":
            basis = "demo"
        else:
            # A reviewed exclusion (for example a no-ball) can establish a
            # decision without establishing any physical interception.
            if drs.get("impact_source") != "reviewed_frame":
                marker = None
                cards["impact"] = "UNKNOWN"
        if basis == "unverified":
            cards["decision"] = UMPIRE
            from .lbw import calibration_error
            camera = calibration_error(cal,drs,contact[0] if contact else frame)
            if camera is not None:
                unc = drs["uncertainty"]
                stance = drs.get("contact",{}).get("stance",{})
                prior = stance.get("unconstrained_uncertainty",unc)
                targets = [drs["r_stumps"],stance.get("unconstrained_wicket_m",drs["r_stumps"])]
                cards["wickets"] = _wickets(targets,
                    2*np.hypot(camera,max(unc["stumps_sigma_x_m"],prior["stumps_sigma_x_m"])),
                    2*np.hypot(camera,max(unc["stumps_sigma_z_m"],prior["stumps_sigma_z_m"])))
    if "bounce_review" in drs:
        cards["pitching"] = drs["bounce_review"]["line"]
    if contact and basis not in ("reviewed","demo"):
        frame, marker, new_post = contact
        if len(future):
            # Split the same uninterrupted curve, never shift the wicket endpoint.
            arc = np.vstack((post,future))
            future = np.vstack((marker,arc[arc[:,1] > marker[1]+1e-6]))
        post = new_post
        hand = drs.get("batter_hand") if estimated else drs.get("lbw",{}).get("inputs",{}).get("hand")
        cards["impact"] = _line(marker[0],hand,BALL_RADIUS_M)
        if not estimated:
            cards["decision"] = _automatic_call(drs,cal,cards,frame,marker)
            if cards["decision"] != UMPIRE:
                basis = "conditional"
    return ReplayReview(frame,marker,np.asarray(post,float),np.asarray(future,float),cards,basis,video_frame)
