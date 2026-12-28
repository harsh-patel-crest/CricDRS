"""Fit both short arcs together and expose a separate, conditional continuation."""
import numpy as np
from scipy.optimize import least_squares

from .metrology import BALL_RADIUS_M
from .physics_drs import DETECTOR_SOURCES, integrate_rk4_drag, project_per_frame
from .uncertainty import screen_projection


def refine_short(track, cal, timing, solver, stance=None):
    """Return a new review on success. Never promote a short fit to a full track."""
    n = track["incoming_count"]
    if track["outgoing_count"] < 2 or "v_at_bounce" not in track:
        return track
    points = track["points"]
    ids = np.array([p["frame"] for p in points])
    times = timing["t_true"][ids]
    uv = np.array([[p["u"], p["v"]] for p in points])
    sigma = np.array([2. if p["source"] in DETECTOR_SOURCES else 4. for p in points])
    hit = track["t_bounce_abs"]
    base = np.array(track["r_bounce"])
    interval = 1./timing["effective_fps"]
    lower = max(times[n-1], hit-.45*interval)
    upper = min(times[n]-.005, hit+.45*interval)
    if upper <= lower:
        return track
    # The two segments share the same ground point, contact time and clock.
    # The last two parameters describe heading change and restitution.
    start = np.r_[base[:2], hit, track["v_at_bounce"], track["a_swing_x"], track["time_scale"], 0., .56]
    bounds = (np.r_[base[:2]-[.05,.4], lower,-6.,10.,-16.,-3.5,.84,-8.,.32],
              np.r_[base[:2]+[.05,.4], upper, 6.,44.,-2.5,3.5,1.16,8.,.85])

    def flights(p, retention, ts):
        rb = np.r_[p[:2], BALL_RADIUS_M]
        v = p[3:6]
        theta = np.arctan2(v[0], v[1])+np.deg2rad(p[8])
        pace = np.linalg.norm(v[:2])*retention
        v1 = np.array([pace*np.sin(theta), pace*np.cos(theta), -v[2]*p[9]])
        before, after = ts
        approach, speed = integrate_rk4_drag(rb, -v, (p[2]-before)*p[7], -solver.k_d, p[6])
        rise = integrate_rk4_drag(rb, v1, (after-p[2])*p[7], solver.k_d)[0]
        return approach, rise, v1, speed[0]

    def residual(p, retention, observations=uv):
        a, b, _, _ = flights(p, retention, (times[:n], times[n:]))
        error = project_per_frame(np.vstack((a,b)), ids, cal)-observations
        return np.r_[(error/sigma[:,None]).ravel(), (p[:2]-base[:2])/[.02,.16],
                     (p[2]-hit)/(.18*interval), p[6]/2., (p[7]-1.)/.045,
                     (a[0,1]-2.)/1.75, (a[0,2]-1.95)/.45, p[8]/5., (p[9]-.56)/.18]

    def trial_result(fit, p, retention):
        a, b, v1, speed = flights(p, retention, (times[:n], times[n:]))
        err = np.linalg.norm(fit.fun[:2*len(ids)].reshape(-1,2)*sigma[:,None], axis=1)
        rms = [float(np.sqrt(np.mean(part**2))) for part in (err[:n],err[n:])]
        if (not fit.success or not np.isfinite(p).all() or abs(p[0]) > 2
                or not 3 <= p[1] < solver.pitch_length_m-.3
                or not .2 <= a[0,1] <= 8.5 or abs(a[0,0]) > 1.9 or not 1.05 <= a[0,2] <= 2.65
                or not 40 <= np.linalg.norm(speed)*3.6 <= 170 or rms[0] > 8.
                or err[:n].max() > 16. or err[n:].max() > 7. or b[-1,1] >= solver.pitch_length_m
                or b[-1,2] <= BALL_RADIUS_M or min(a[:,2]) < BALL_RADIUS_M-.001):
            return None
        score = float(2*fit.cost+((retention-.86)/.10)**2)
        return score, retention, p, rms, v1, b[-1]

    trials = []
    for retention in (.74,.80,.86,.91,.96):
        fit = least_squares(residual, np.clip(start, *bounds), args=(retention,), bounds=bounds,
                            loss="soft_l1", x_scale="jac", max_nfev=45)
        trial = trial_result(fit,fit.x,retention)
        if trial is not None:
            trials.append(trial)
    if not trials:
        return track
    score, retention, p, rms, v1, end = min(trials, key=lambda r:r[0])
    plausible = [r for r in trials if r[0] <= score+4.]
    if stance is not None:
        # Retain the original plausible solutions for uncertainty screening.
        # Let horizontal speed vary continuously within their supported range.
        minimum,maximum = min(r[1] for r in plausible),max(r[1] for r in plausible)
        when = stance["time_s"]
        if minimum == maximum or not times[-1] < when <= times[-1]+.1:
            return track

        def constrained(q):
            params,ratio = q[:-1],q[-1]
            _,loc,_,_ = flights(params,ratio,(times[:1],np.array([when])))
            distance = solver.pitch_length_m-loc[0,1]
            return np.r_[residual(params,ratio), (ratio-.86)/.10,
                         (distance-stance["target_from_stumps_m"])/stance["depth_sigma_m"]]

        constrained_bounds = (np.r_[bounds[0],minimum],np.r_[bounds[1],maximum])
        fit = least_squares(constrained,np.r_[p,retention],bounds=constrained_bounds,
                            loss="soft_l1",x_scale="jac",max_nfev=45)
        candidate = trial_result(fit,fit.x[:-1],float(fit.x[-1]))
        if candidate is None or candidate[3][1] > rms[1]+.75 or candidate[3][0] > rms[0]+.35:
            return track
        _,retention,p,rms,v1,end = candidate
    a, b, _, _ = flights(p, retention, (np.linspace(times[0],p[2],90),np.linspace(p[2], times[-1],36)))
    sensitivity = dict(speed_retention=retention, plausible_fits=len(plausible),
                       endpoint_span_m=np.ptp([r[-1] for r in plausible],axis=0).tolist())
    result = dict(track, refinement="joint_rk4", t_bounce_abs=float(p[2]),
                  bounce_samples_m=[[*trial[2][:2].tolist(),BALL_RADIUS_M] for trial in plausible],
                  image_turn_frame=int(ids[np.argmin(abs(times-p[2]))]),
                  r_bounce=a[-1].tolist(), v_at_bounce=p[3:6].tolist(), v1=v1.tolist(),
                  a_swing_x=float(p[6]), time_scale=float(p[7]), incoming_rmse_px=rms[0],
                  outgoing_rmse_px=rms[1], sensitivity=sensitivity,
                  curves_3d=dict(pre_bounce=a.tolist(), post_bounce=b.tolist()))
    # A projection is illustrative only. Keep it separate from measured flight.
    result.pop("projection_review",None)
    result.pop("wicket_targets_m",None)
    detectors = len({q["frame"] for q in points[n:] if q["source"] in DETECTOR_SOURCES})
    result["projection_check"] = dict(status="withheld",reason="Insufficient supported flight alternatives")
    if len(plausible) < 2 or detectors < 2:
        return result
    targets = []
    for _, _, trial, _, velocity, _ in plausible:
        rb = np.r_[trial[:2],BALL_RADIUS_M]
        _, target, _ = solver._propagate_to_y(rb, velocity, solver.pitch_length_m)
        if abs(target[1]-solver.pitch_length_m) > .001 or target[2] < BALL_RADIUS_M:
            return result
        targets.append(target)
    duration, target, _ = solver._propagate_to_y(a[-1], v1, solver.pitch_length_m)
    elapsed = (times[-1]-p[2])*p[7]
    if not 0 < duration-elapsed <= .35:
        result["projection_check"] = dict(status="withheld", reason="Outside projection horizon",
                                          duration_s=float(duration-elapsed))
        return result
    path = integrate_rk4_drag(a[-1], v1, np.linspace(elapsed,duration,40),solver.k_d)[0]
    path[0], path[-1] = end, target
    # Is the wicket result stable to local ball-centre error? Refit the selected
    # speed with one perturbed coordinate. Keep these probes out of the real fit.
    samples = []
    for coordinate in (0,1):
        for delta in (-3.,3.):
            shifted = uv.astype(float,copy=True)
            shifted[-1,coordinate] += delta
            probe = least_squares(residual, p, args=(retention,shifted), bounds=bounds,
                                  loss="soft_l1", x_scale="jac", max_nfev=30)
            if not probe.success or not np.isfinite(probe.x).all():
                sensitivity["pixel_test_incomplete"] = True
                continue
            q = probe.x
            _, _, velocity, _ = flights(q,retention,(times[:n],times[n:]))
            _, crossing, _ = solver._propagate_to_y(np.r_[q[:2],BALL_RADIUS_M],
                                                      velocity,solver.pitch_length_m)
            if abs(crossing[1]-solver.pitch_length_m) > .001 or crossing[2] < BALL_RADIUS_M:
                sensitivity["pixel_test_incomplete"] = True
                continue
            samples.append(crossing.tolist())
    sensitivity.update(pixel_test_offset_px=3., pixel_test_targets_m=samples)
    check = screen_projection(result, targets, target, duration-elapsed, detectors, cal, int(ids[-1]))
    result["projection_check"] = check
    if check["status"] != "illustrative":
        return result
    result["projection_review"] = dict(basis="uninterrupted_flight", path=path.tolist(),
        wicket_targets_m=np.array(targets).tolist(), span_m=np.ptp(targets,axis=0).tolist(),
        duration_s=float(duration-elapsed), eligible_for_lbw=False)
    return result
