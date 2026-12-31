"""Select measured points against a family of plausible post-bounce flights."""
from itertools import product

import cv2
import numpy as np

from .physics_drs import integrate_rk4_drag, MAX_OBSERVATION_GAP, DETECTOR_SOURCES
from .metrology import BALL_RADIUS_M


def adaptive_track(rows, times, bounce, striker_y):
    """Beam search over observed positions relative to the projected RK4 arc.

    Each branch learns its own residual velocity. A skipped exposure costs
    support but generates no point. Keep completed branches across occlusions.
    """
    # score, observations, last time, offset, drift, previous uncertainty
    beam = [(0., [], bounce, np.zeros(2), np.zeros(2), 2.)]
    completed = []
    projected_y = {}
    for i, pixel, diameter, depth_y, options in rows:
        projected_y[i] = depth_y
        following = []
        for score, points, last, offset, drift, sigma in beam:
            dt = times[i] - last
            if not 0 < dt <= MAX_OBSERVATION_GAP + 1e-6:
                continue
            following.append((score-.35, points, last, offset, drift, sigma))
            predicted = offset + drift*dt
            matched = False
            for p in options:
                detector = p["source"] in DETECTOR_SOURCES
                unc = np.clip(p["sigma"], 1., max(3., .45*diameter))
                # Early drift is unknown. Once measured, grow uncertainty
                # with elapsed time, including any missed exposures.
                growth = (24. if len(points) < 2 else 10.) * diameter * dt
                gate = np.clip(.45*diameter + 1.6*np.hypot(sigma, unc) + growth, 6., 36.)
                if not detector:
                    gate *= .7
                residual = np.array([p["u"], p["v"]]) - pixel
                error = np.linalg.norm(residual - predicted)
                if error > gate:
                    continue
                matched = True
                merit = (1.25 if detector else .35) + min(.8, p["conf"]) - 1.5*(error/gate)**2
                velocity = (residual-offset)/dt
                weight = min(.75, dt/(dt+.025))
                new_drift = drift + weight*(velocity-drift)
                branch = points + [p]
                following.append((score+merit, branch, times[i], residual, new_drift, unc))
                completed.append((score+merit, branch, None))
            if (not matched and len(points) >= 3 and depth_y >= striker_y
                    and any(p["source"] in DETECTOR_SOURCES for p in options)):
                # Only mark a terminal change when the last *measured* point
                # was already in the striker zone and no better branch resumes.
                if projected_y[points[-1]["frame"]] >= striker_y:
                    completed.append((score+.01, points, points[-1]["frame"]))
        beam = sorted(following, key=lambda state: -state[0])[:6]
        if not beam:
            break
    if not completed:
        return [], None
    _, selected, split = max(completed, key=lambda item: item[0])
    return selected, split


def flights(pre, cal, timing, solver, aggressive):
    """[hypothesis, frame, xy] projection table, with NaN outside the search interval."""
    t = timing["t_true"] - pre["t_bounce_abs"]
    ids = np.flatnonzero((t > .005) & (t <= (.60 if aggressive else .45))
                         & ~timing["is_dup"] & cal["valid_pose"])
    if "delivery_end" in timing:
        ids = ids[ids <= timing["delivery_end"]]
    vx, vy, vz = pre["v_at_bounce"]
    angles = [-8, -4, 0, 4, 8] if aggressive else [-8, 0, 8]
    velocities = []
    paths = []
    for e, friction, angle in product([.35, .56, .8], [.74, .86, .96], angles):
        c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
        v = np.array([(vx*c-vy*s)*friction, (vx*s+vy*c)*friction, max(.5, -vz*e)])
        xyz = integrate_rk4_drag(pre["r_bounce"], v, t[ids], k_d=solver.k_d)[0]
        paths.append(xyz)
        velocities.append(v)
    paths = np.array(paths)
    projections = np.full((len(paths),len(t),2), np.nan)
    diameters = {}
    for j, i in enumerate(ids):
        xyz = paths[:,j]
        valid = (xyz[:,1] <= solver.pitch_length_m+.25) & (xyz[:,2] >= 0.)
        if not valid.any():
            continue
        rv, tv = cal["rvecs"][i], cal["tvecs"][i]
        depth = xyz @ cv2.Rodrigues(rv)[0][2] + tv.ravel()[2]
        valid &= depth > .1
        if not valid.any():
            continue
        projections[valid,i] = cv2.projectPoints(xyz[valid],rv,tv,cal["K"],cal["dist"])[0][:,0]
        diameters[int(i)] = max(2., float(2*BALL_RADIUS_M*cal["K"][0,0]/np.median(depth[valid])))
    return velocities, projections, diameters


def direction_ok(axis, vector, tolerance=.72):
    """Blur is unoriented. Motion parallel or antiparallel to its long axis is plausible."""
    norm = np.linalg.norm(vector)*np.linalg.norm(axis)
    return norm > 1e-6 and abs(float(np.dot(axis, vector))) >= tolerance*norm


def smooth_support(points, times, path):
    """Forward/backward constant-velocity Kalman checks on projection residuals.

    Predictions only veto inconsistent pixels. Never emit filtered coordinates
    or fill an unobserved frame.
    """
    def scan(seq):
        good = set()
        state, covariance, prev = np.zeros(4), np.diag([36.,36.,900.,900.]), None
        for p in seq:
            i = p["frame"]
            dt = 0. if prev is None else times[i]-times[prev]
            F = np.eye(4)
            F[0,2] = F[1,3] = dt
            state = F @ state
            covariance = F @ covariance @ F.T + np.diag([1.,1.,25.,25.])
            residual = np.array([p["u"],p["v"]])-path[i]-state[:2]
            S = covariance[:2,:2] + np.eye(2)*max(2.,p["sigma"])**2
            prev = i
            if residual @ np.linalg.solve(S, residual) > 12.:
                continue
            K = np.linalg.solve(S, covariance[:2]).T
            state += K @ residual
            covariance -= K @ covariance[:2]
            good.add(i)
        return good
    supported = scan(points) & scan(reversed(points))
    return [p for p in points if p["frame"] in supported]


def bracketed(point, points, times, diameter):
    """Accept colour-ambiguous motion only between nearby detector observations."""
    i = point["frame"]
    anchors = [p for p in points if p["source"] in DETECTOR_SOURCES]
    a = next((p for p in reversed(anchors) if 0 < i-p["frame"] <= 2), None)
    b = next((p for p in anchors if 0 < p["frame"]-i <= 2), None)
    if a is None or b is None:
        return False
    t0, t1 = times[a["frame"]], times[b["frame"]]
    if not t0 < times[i] < t1 or t1-t0 > MAX_OBSERVATION_GAP+1e-6:
        return False
    alpha = (times[i]-t0)/(t1-t0)
    delta = [point[k]-((1-alpha)*a[k]+alpha*b[k]) for k in ("u","v")]
    return np.linalg.norm(delta) <= max(2.,.5*diameter)


def supported_options(rows, path, times, diameters):
    """Also test a branch selected from both sides of each cluttered exposure.

    Compare residuals relative to the same physical hypothesis. Predictions
    only rank raw candidates. No extrapolated coordinates enter the fit.
    """
    greedy = [max(options, key=lambda item: item[0])[1] for _, options in rows]
    yield greedy
    if len(rows) < 3 or all(len(options) == 1 for _, options in rows):
        return
    selected = list(greedy)
    for k in range(1, len(rows)-1):
        i, options = rows[k]
        if len(options) == 1:
            continue
        a, b = rows[k-1][0], rows[k+1][0]
        if not times[a] < times[i] < times[b] or times[b]-times[a] > MAX_OBSERVATION_GAP+1e-6:
            continue
        left, right = greedy[k-1], greedy[k+1]
        if any(p["source"] not in DETECTOR_SOURCES for p in (left, right)):
            continue
        ratio = (times[i]-times[a])/(times[b]-times[a])
        expected = (path[i] + (1-ratio)*([left["u"], left["v"]]-path[a])
                    + ratio*([right["u"], right["v"]]-path[b]))
        def merit(option):
            score, p = option
            distance = np.linalg.norm([p["u"], p["v"]]-expected)
            return score - distance/max(1.5, .35*diameters[i])
        selected[k] = max(options, key=merit)[1]
    if any(a is not b for a,b in zip(selected,greedy)):
        yield selected


def rank_tracks(candidates, velocities, paths, diameters, timing, bounce, limit=4):
    """One raw observation per timestamp. Compare competing bounce hypotheses."""
    times = timing["t_true"]
    ranked = []
    for vel, path in zip(velocities, paths):
        rows = []
        for i, diameter in diameters.items():
            if not np.isfinite(path[i]).all():
                continue
            options = []
            for p in candidates.get(i, []):
                dx, dy = p["u"]-path[i,0], p["v"]-path[i,1]
                error = np.hypot(dx,dy)
                if error > np.clip(1.7*diameter, 8., 23.):
                    continue
                if p.get("axis") is not None:
                    neighbor = next((k for k in (i-1,i+1,i-2,i+2)
                                     if 0 <= k < len(path) and np.isfinite(path[k]).all()), None)
                    if neighbor is None or not direction_ok(p["axis"], path[neighbor]-path[i]):
                        continue
                reliable = p["source"] in DETECTOR_SOURCES
                merit = (1.25 if reliable else .45) + min(.75,p["conf"]) - error/max(6., diameter)
                if merit > 0:
                    options.append((merit,p))
            if options:
                rows.append((i, options))
        if len(rows) < 3:
            continue
        for points in supported_options(rows, path, times, diameters):
            run = _supported_run(points, path, times, diameters, bounce)
            if run:
                coords = np.array([[p["u"],p["v"]] for p in run])
                predicted = path[[p["frame"] for p in run]]
                errors = coords-predicted
                rms = np.sqrt(np.mean(np.sum(errors**2,axis=1)))
                score = sum((1. if p["source"] in DETECTOR_SOURCES else .4)+p["conf"] for p in run)-.23*rms
                ranked.append((float(score),vel,run))
    seen = set()
    for score, vel, run in sorted(ranked, key=lambda item:item[0], reverse=True):
        key = tuple((p["frame"],round(p["u"]),round(p["v"])) for p in run)
        if key in seen:
            continue
        seen.add(key)
        yield vel, run
        if len(seen) >= limit:
            return


def _supported_run(points, path, times, diameters, bounce):
    points = smooth_support(points, times, path)
    points = [p for p in points if p["source"] != "recovery_bracketed_motion"
              or bracketed(p, points, times, diameters[p["frame"]])]
    run, last = [], bounce
    for p in points:
        now = times[p["frame"]]
        if now <= last:
            continue
        if now-last > MAX_OBSERVATION_GAP + 1e-6:
            break
        run.append(p)
        last = now
    if len(run) < 3 or not any(p["source"] in DETECTOR_SOURCES for p in run):
        return []
    coords = np.array([[p["u"],p["v"]] for p in run])
    if np.max(np.linalg.norm(coords-coords[0],axis=1)) < 3.:
        return []
    return run

