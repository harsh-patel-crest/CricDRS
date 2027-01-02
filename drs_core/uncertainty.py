"""Conservative single-camera screening margins. These are not calibrated probabilities."""
import cv2
import numpy as np

from .metrology import WICKET_OUTER_HALF_W, STUMP_HEIGHT


def screen_projection(track, targets, nominal, duration, detectors, cal, frame):
    """Limit the illustrative horizon using speed, pixel and camera sensitivity."""
    from .lbw import calibration_error
    sensitivity = track["sensitivity"]
    samples = np.asarray([*targets,*sensitivity.get("pixel_test_targets_m",[]),
                          *sensitivity.get("unconstrained_pixel_targets_m",[])])
    spread = np.max(abs(samples-nominal),axis=0)[[0,2]]
    camera = calibration_error(cal,dict(r_stumps=nominal),frame)
    margin = spread + (2*camera if camera is not None else 0.)
    if (sensitivity.get("pixel_test_incomplete") or not np.isfinite(margin).all()
            or len(sensitivity.get("pixel_test_targets_m",[])) != 4):
        return dict(status="withheld",reason="Incomplete sensitivity checks")
    # Express uncertainty relative to half a wicket's width and half its height.
    risk = max(margin[0]/WICKET_OUTER_HALF_W, margin[1]/(.5*STUMP_HEIGHT))
    limit = .35 if (detectors >= 3 and camera is not None and risk <= 1.
                    and track["outgoing_rmse_px"] <= 3.
                    and (cal.get("quality") or {}).get("grade") in ("measured","recovered")) else .25
    info = dict(duration_s=float(duration),limit_s=limit,detector_count=detectors,
                margin_xz_m=margin.tolist(),camera_sigma_m=camera)
    if risk > 1.75 or not 0 < duration <= limit:
        return dict(info,status="withheld",reason="Projection exceeds uncertainty or time limit")
    return dict(info,status="illustrative",reliability="limited" if risk > 1. or
                camera is None or detectors < 3 else "supported")


def bounce_review(track, cal, timing, hand):
    """Map camera and ball localisation error onto the ground at ball-centre height."""
    unavailable = dict(line="UNKNOWN", status="unavailable")
    if ("r_bounce" not in track or not track.get("outgoing_count", 1)
            or "t_bounce_abs" not in track):
        return unavailable
    quality = cal.get("quality") or {}
    wicket = quality.get("max_wicket_sigma_px")
    times = np.asarray(timing["t_true"])
    valid = np.flatnonzero(~np.asarray(timing.get("is_dup", np.zeros(len(times))), bool))
    if not len(valid):
        return unavailable
    i = int(valid[np.argmin(abs(times[valid]-track["t_bounce_abs"]))])
    from .physics_drs import MAX_OBSERVATION_GAP
    if abs(times[i]-track["t_bounce_abs"]) > MAX_OBSERVATION_GAP/2:
        return unavailable
    if (wicket is None or not 0 <= wicket < np.inf or not cal["valid_pose"][i] or cal.get("alignment_only")
            or quality.get("grade") not in ("measured","recovered")):
        return unavailable
    rb = np.asarray(track["r_bounce"],float)
    # Invert the local 2D projection derivative. The same vertical pixel error
    # can imply very different depth errors on high and low camera views.
    offsets = np.eye(3)[:2]*.001
    xyz = np.vstack([rb+offsets,rb-offsets])
    pixels = cv2.projectPoints(xyz,cal["rvecs"][i],cal["tvecs"][i],
                               cal["K"],cal["dist"])[0].reshape(-1,2)
    jac = (pixels[:2]-pixels[2:]).T/.002
    if not np.isfinite(jac).all() or np.linalg.cond(jac) > 1e4:
        return unavailable
    fit = track.get("uncertainty",{})
    sigma = np.array([fit.get("pitch_sigma_x_m",0.),fit.get("pitch_sigma_y_m",0.)])
    image_error = np.linalg.norm([wicket,max(1.,cal.get("median_rmse_px",0.)),
                                  max(1.,track.get("rmse_px",track.get("incoming_rmse_px",2.)))])
    if "interpolation_error_px" in cal:
        errors = cal["interpolation_error_px"]
        if i >= len(errors) or not 0 <= errors[i] < np.inf:
            return unavailable
        image_error = np.hypot(image_error, errors[i])
    camera = image_error*np.linalg.norm(np.linalg.inv(jac),axis=1)
    samples = np.unique(np.array([rb,*track.get("bounce_samples_m",[])]),axis=0)
    spread = np.max(abs(samples[:,:2]-rb[:2]),axis=0)
    radius = 2*np.hypot(camera,sigma) + spread
    if not np.isfinite(radius).all():
        return unavailable
    x = rb[0]
    if abs(abs(x)-WICKET_OUTER_HALF_W) <= radius[0]:
        line = "UNCERTAIN"
    elif abs(x) < WICKET_OUTER_HALF_W:
        line = "IN LINE"
    elif hand in ("RHB","LHB"):
        line = "OUTSIDE OFF" if (x < 0)==(hand=="RHB") else "OUTSIDE LEG"
    else:
        line = "OUTSIDE"
    return dict(status="estimated", line=line, frame=i, margin_xy_m=radius.tolist(),
                x_range_m=[float(x-radius[0]),float(x+radius[0])],
                y_range_m=[float(rb[1]-radius[1]),float(rb[1]+radius[1])],
                fit_count=len(samples))
