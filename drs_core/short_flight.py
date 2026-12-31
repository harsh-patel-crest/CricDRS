"""Constrained 3D review of a short track. Results never carry a DRS decision."""
import numpy as np
from scipy.optimize import least_squares

from .metrology import BALL_RADIUS_M
from .physics_drs import (DETECTOR_SOURCES, MAX_OBSERVATION_GAP,
                          integrate_rk4_drag, project_per_frame)


def _measurements(points, timing):
    ids = np.array([p["frame"] for p in points], dtype=int)
    uv = np.array([[p["u"], p["v"]] for p in points])
    return ids, timing["t_true"][ids], uv


def _approach(points, hit, bounce, cal, timing, solver):
    ids, times, pixels = _measurements(points, timing)
    elapsed = hit-times
    if not .12 <= elapsed[0] <= 1.1 or elapsed[-1] > MAX_OBSERVATION_GAP:
        return None

    def backward(params, seconds):
        # Reversing time reverses velocity and drag, but preserves gravity.
        return integrate_rk4_drag(bounce, -params[:3], seconds*params[4], k_d=-solver.k_d,
                                  a_swing_x=params[3])

    def residual(params):
        positions, _ = backward(params, elapsed)
        errors = project_per_frame(positions, ids, cal)-pixels
        # Retimed footage can preserve the apparent turn but distort elapsed
        # time. This bounded nuisance parameter is exclusive to the review fit.
        return np.r_[errors.ravel()/3., params[3]/2., (params[4]-1.)/.045,
                     (positions[0, 1]-2.)/1.75, (positions[0, 2]-1.95)/.45]

    initial = [0., np.clip((bounce[1]-2)/elapsed[0], 11., 43.), -6., 0., 1.]
    fit = least_squares(residual, initial, bounds=([-6., 10., -16., -3.5, .84],
                                                   [6., 44., -2.5, 3.5, 1.16]),
                        max_nfev=60, loss="soft_l1", x_scale="jac")
    curve, speed = backward(fit.x, np.linspace(elapsed[0], 0., 90))
    error = np.linalg.norm(project_per_frame(backward(fit.x, elapsed)[0], ids, cal)-pixels, axis=1)
    rms = float(np.sqrt(np.mean(error**2)))
    x, y, z = curve[0]
    if (not fit.success or not np.isfinite(curve).all() or not .2 <= y <= 8.5
            or not 1.05 <= z <= 2.85 or abs(x) > 1.9 or not 40 <= np.linalg.norm(speed[0])*3.6 <= 170
            or rms > 8. or error.max() > 16. or np.min(curve[:, 2]) < BALL_RADIUS_M-.001):
        return None
    return curve, fit.x[:3], rms, float(fit.x[4]), float(fit.x[3])


def _departure(points, hit, bounce, incoming, cal, timing, solver, time_scale):
    """Bound depth using several speed retentions. Fit direction and restitution to pixels."""
    ids, times, pixels = _measurements(points, timing)
    elapsed = (times-hit)*time_scale
    heading = np.arctan2(incoming[0], incoming[1])
    horizontal = np.linalg.norm(incoming[:2])
    solutions = []
    for retention in (.74, .80, .86, .91, .96):
        def project(params, seconds):
            angle = heading+np.deg2rad(params[0])
            velocity = np.array([retention*horizontal*np.sin(angle),
                                 retention*horizontal*np.cos(angle), -incoming[2]*params[1]])
            return integrate_rk4_drag(bounce, velocity, seconds, k_d=solver.k_d)[0]

        def residual(params):
            errors = project_per_frame(project(params, elapsed), ids, cal)-pixels
            return np.r_[errors.ravel()/3., params[0]/5., (params[1]-.56)/.18]

        fit = least_squares(residual, [0., .56], bounds=([-8., .32], [8., .85]), max_nfev=30)
        errors = np.linalg.norm(project_per_frame(project(fit.x, elapsed), ids, cal)-pixels, axis=1)
        curve = project(fit.x, np.linspace(0., elapsed[-1], 36))
        rms = float(np.sqrt(np.mean(errors**2)))
        if (not fit.success or not np.isfinite(curve).all() or errors.max() > 7.
                or curve[-1, 1] >= solver.pitch_length_m or curve[-1, 2] <= BALL_RADIUS_M):
            continue
        score = float(np.sum(fit.fun**2)+((retention-.86)/.10)**2)
        solutions.append((score, curve, rms, retention))
    if not solutions:
        return None
    score, curve, rms, retention = min(solutions, key=lambda item: item[0])
    ends = np.array([s[1][-1] for s in solutions if s[0] <= score+4.])
    return curve, rms, dict(speed_retention=retention, plausible_fits=len(ends),
                            endpoint_span_m=np.ptp(ends, axis=0).tolist())


def estimate_flight(lead, post, hit, bounce, cal, timing, solver):
    """Stop at the last supported position. Never extrapolate an impact or wicket call."""
    times = timing["t_true"]
    lead = [p for p in lead if times[p["frame"]] <= hit+1e-6]
    if (not lead or not post or cal.get("alignment_only") or
            sum(p["source"] in DETECTOR_SOURCES for p in lead) < 5 or
            not any(p["source"] in DETECTOR_SOURCES for p in post) or
            not 3 <= bounce[1] < solver.pitch_length_m-.3 or abs(bounce[0]) > 2 or
            abs(bounce[2]-BALL_RADIUS_M) > .001):
        return None
    ids = [p["frame"] for p in lead+post]
    if (not all(cal["valid_pose"][ids[0]:ids[-1]+1]) or
            any(ids[0] < j <= ids[-1] for j in cal.get("motion_breaks", ())) or
            any(timing["is_dup"][i] for i in ids) or np.any(np.diff(times[ids]) <= 0)
            or np.max(np.diff(times[ids])) > MAX_OBSERVATION_GAP+1e-6
            or times[post[0]["frame"]] <= hit+.005):
        return None
    approach = _approach(lead, hit, bounce, cal, timing, solver)
    if approach is None:
        return None
    curve, incoming, pre_rms, time_scale, swing = approach
    departure = _departure(post, hit, bounce, incoming, cal, timing, solver, time_scale)
    if departure is None:
        return None
    rising, post_rms, sensitivity = departure
    observations = [dict(frame=int(p["frame"]), u=float(p["u"]), v=float(p["v"]),
                         source=p["source"], confidence=float(p["conf"]),
                         scale=p.get("scale"), motion_confirmed=bool(p.get("motion_confirmed", False)),
                         flow_verified=bool(p.get("flow_verified", False))) for p in lead+post]
    return dict(decision_basis="estimated_only", points=observations, predicted_frames=0,
                image_turn_frame=int(np.argmin(abs(times-hit))), t_bounce_abs=float(hit),
                r_bounce=bounce.tolist(), last_observation_frame=int(ids[-1]),
                incoming_count=len(lead), outgoing_count=len(post), time_scale=time_scale,
                v_at_bounce=incoming.tolist(), a_swing_x=swing,
                incoming_rmse_px=pre_rms, outgoing_rmse_px=post_rms,
                sensitivity=sensitivity, curves_3d=dict(pre_bounce=curve.tolist(),
                                                        post_bounce=rising.tolist()))


def incoming_review(pre, cal, timing, solver):
    """Retain a supported approach even if every departure is occluded."""
    times = timing["t_true"]
    start, end = pre["t0_abs"], pre["t_bounce_abs"]
    points = sorted((p for p in pre["pre_inliers"] if p["source"] in DETECTOR_SOURCES
                     and not timing["is_dup"][p["frame"]] and start <= times[p["frame"]] <= end),
                    key=lambda p: p["frame"])
    ids = [p["frame"] for p in points]
    if (len(set(ids)) < 5 or end <= start or pre["rmse_px"] > 6. or
            not 40 <= 3.6*np.linalg.norm(pre["v0"]) <= 170 or pre["v_at_bounce"][2] >= 0
            or not 3 <= pre["r_bounce"][1] < solver.pitch_length_m-.3
            or abs(pre["r_bounce"][2]-BALL_RADIUS_M) > .02 or abs(pre["r_bounce"][0]) > 2
            or not all(cal["valid_pose"][ids[0]:ids[-1]+1])
            or any(ids[0] < j <= ids[-1] for j in cal.get("motion_breaks", ()))
            or np.any(np.diff(times[ids]) <= 0)
            or max(np.diff(np.r_[times[ids], end])) > MAX_OBSERVATION_GAP+1e-6):
        return None
    curve = integrate_rk4_drag(pre["r0"], pre["v0"], np.linspace(times[ids[0]]-start,
                              times[ids[-1]]-start, 90), k_d=solver.k_d,
                              a_swing_x=pre.get("a_swing_x", 0.))[0]
    if not np.isfinite(curve).all():
        return None
    return dict(decision_basis="estimated_only", incoming_count=len(points), outgoing_count=0,
                points=[dict(frame=int(p["frame"]), u=float(p["u"]), v=float(p["v"]),
                             source=p["source"]) for p in points],
                predicted_frames=0, last_observation_frame=int(ids[-1]),
                r_bounce=pre["r_bounce"].tolist(), t_bounce_abs=float(end),
                curves_3d=dict(pre_bounce=curve.tolist(), post_bounce=[]))
