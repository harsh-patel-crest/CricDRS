"""Fit one release-to-batter flight through every reliable observation.

Cross-check accepted tracks or estimate a path after strict tracking declines.
Fit both legs together with the same gravity and drag model to bridge gaps
in the observations. This never supplies a wicket projection or an LBW decision.
"""
import cv2
import numpy as np
from scipy.optimize import least_squares

from .metrology import BALL_RADIUS_M, DEFAULT_PITCH_LENGTH
from .physics_drs import DEFAULT_KD_LEATHER

# bounce x, y, time | velocity at bounce | swing | speed kept, turn (deg), restitution
SCALE = np.array([.3, 1., .05, 1., 5., 2., 1., .1, 3., .1])
LOWER = np.array([-2.2, 3., 0., -6., 10., -16., -3.5, .70, -8., .32])
UPPER = np.array([2.2, 27., 9., 6., 44., -1.5, 3.5, .98, 8., .85])
PIXEL_SIGMA = 3.
MAX_ERROR_PX = 9.
BATTING_ZONE_M = 4.     # the ball can only leave its flight this close to the wicket
BATTER_PLANE_M = .37    # drawn path ends just in front of the batter's stumps
RELEASE_Y_M = 1.8
MIN_POINTS = 8
MAX_UNSEEN_S = .7       # beyond this the drawn path is mostly a guess


def _arc(start, velocity, duration, drag, swing, steps=14):
    """RK4 for a batch of flights. Returns node positions and velocities."""
    h = (duration/steps)[:, None]
    force = np.zeros_like(velocity)
    force[:, 0], force[:, 2] = swing, -9.81

    def acc(v):
        return force-drag*np.linalg.norm(v, axis=1, keepdims=True)*v

    r, v = start, velocity
    positions, speeds = [r], [v]
    for _ in range(steps):
        a = acc(v)
        b = acc(v+h/2*a)
        c = acc(v+h/2*b)
        d = acc(v+h*c)
        r = r+h*v+h*h/6*(a+b+c)
        v = v+h/6*(a+2*b+2*c+d)
        positions.append(r)
        speeds.append(v)
    return np.array(positions), np.array(speeds)


def _sample(arc, duration, seconds):
    """Cubic Hermite interpolation between integration nodes."""
    r, v = arc
    n, m = len(r)-1, len(duration)
    h = duration/n
    x = np.clip(seconds/h[:, None], 0, n-1e-9)
    i = x.astype(int)
    u = (x-i)[..., None]
    j = np.arange(m)[:, None]
    h = h[:, None, None]
    a, b, va, vb = r[i, j], r[i+1, j], v[i, j]*h, v[i+1, j]*h
    return (a*(1+2*u)*(1-u)**2 + va*u*(1-u)**2 + b*u*u*(3-2*u) + vb*u*u*(u-1))


def _curves(params, times):
    p = np.atleast_2d(params)
    m = len(p)
    times = np.broadcast_to(times, (m, len(times)))
    bounce = np.c_[p[:, :2], np.full(m, BALL_RADIUS_M)]
    v = p[:, 3:6]
    dt = times-p[:, 2:3]
    before = np.maximum(-dt.min(1), 1e-3)
    # Reversing time reverses velocity and drag, but preserves gravity.
    lead = _sample(_arc(bounce, -v, before, -DEFAULT_KD_LEATHER, p[:, 6]), before, np.maximum(-dt, 0))
    heading = np.arctan2(v[:, 0], v[:, 1])+np.deg2rad(p[:, 8])
    speed = p[:, 7]*np.hypot(v[:, 0], v[:, 1])
    out = np.c_[speed*np.sin(heading), speed*np.cos(heading), -v[:, 2]*p[:, 9]]
    after = np.maximum(dt.max(1), 1e-3)
    rise = _sample(_arc(bounce, out, after, DEFAULT_KD_LEATHER, 0.), after, np.maximum(dt, 0))
    return np.where((dt <= 0)[..., None], lead, rise)


def flight(params, times):
    return _curves(params, np.asarray(times, float))[0]


def _release_height(params):
    p = np.atleast_2d(params)
    m = len(p)
    seconds = np.linspace(1.3, 0, 40)
    span = np.full(m, 1.3)
    bounce = np.c_[p[:, :2], np.full(m, BALL_RADIUS_M)]
    path = _sample(_arc(bounce, -p[:, 3:6], span, -DEFAULT_KD_LEATHER, p[:, 6]), span,
                   np.broadcast_to(seconds, (m, 40)))
    y = path[..., 1]
    i = np.clip((y < RELEASE_Y_M).sum(1), 1, 39)
    j = np.arange(m)
    u = np.clip((RELEASE_Y_M-y[j, i-1])/(y[j, i]-y[j, i-1]), 0, 1.5)
    return path[j, i-1, 2]*(1-u)+path[j, i, 2]*u


def _prior(params):
    p = np.atleast_2d(params)
    return np.c_[p[:, 6]/2, (p[:, 7]-.86)/.08, p[:, 8]/5, (p[:, 9]-.56)/.15,
                 (_release_height(p)-2.3)/.4]


class _Camera:
    def __init__(self, cal, frames):
        self.K = np.asarray(cal["K"], float)
        self.R = np.array([cv2.Rodrigues(np.asarray(cal["rvecs"][i], float))[0] for i in frames])
        self.t = np.array([np.asarray(cal["tvecs"][i], float).reshape(3) for i in frames])

    def project(self, xyz, keep):
        q = (np.einsum("nij,mnj->mni", self.R[keep], xyz)+self.t[keep]) @ self.K.T
        return q[..., :2]/np.maximum(q[..., 2:], .1)

    def ground(self, uv, i):
        ray = self.R[i].T @ np.linalg.solve(self.K, [uv[0], uv[1], 1.])
        eye = -self.R[i].T @ self.t[i]
        if ray[2] >= -1e-6:
            return None
        return eye+ray*((BALL_RADIUS_M-eye[2])/ray[2])


def _residuals(params, camera, times, pixels, keep):
    error = (camera.project(_curves(params, times[keep]), keep)-pixels[keep])/PIXEL_SIGMA
    return np.c_[np.clip(error, -60, 60).reshape(len(error), -1), _prior(params)]


def _jacobian(p, *data):
    step = 1e-4*SCALE
    r = _residuals(np.vstack([p, p+np.diag(step)]), *data)
    return ((r[1:]-r[0])/step[:, None]).T


def _fit(camera, times, pixels, seed, zone):
    n = len(times)
    keep = np.arange(n)
    low, high = LOWER.copy(), UPPER.copy()
    low[2], high[2] = times[0]+.10, times[-1]+.9
    best = None
    p = seed
    for _ in range(5):
        data = camera, times, pixels, keep
        p = least_squares(lambda q: _residuals(q, *data)[0], np.clip(p, low+1e-3, high-1e-3),
                          jac=lambda q: _jacobian(q, *data), bounds=(low, high), loss="soft_l1",
                          x_scale=SCALE, max_nfev=30).x
        path = _curves(p, times)
        error = np.linalg.norm(camera.project(path, np.arange(n))[0]-pixels, axis=1)
        cost = np.minimum((error/PIXEL_SIGMA)**2, 9.)
        # A shot may end the flight, but only within the batter's reach.
        ends = [cost[:k].sum()+(n-k) if k == n or path[0, k, 1] >= zone else np.inf
                for k in range(5, n+1)]
        cut = 5+int(np.argmin(ends))
        new = np.flatnonzero((np.arange(n) < cut) & (error < MAX_ERROR_PX))
        total = min(ends)+float((_prior(p)**2).sum())
        if best is None or total < best["cost"]:
            best = dict(params=p, cost=total, keep=new, error=error)
        if len(new) < 5 or np.array_equal(new, keep):
            break
        keep = new
    return best


def _solve(camera, times, pixels, length):
    k = int(np.argmax(pixels[:, 1]))
    seeds = []
    for j in sorted({min(len(times)-1, max(3, k-1)), k, min(len(times)-1, k+1)}):
        point = camera.ground(pixels[j], j)
        if point is not None and 3 <= point[1] <= 26:
            seeds.append((point[0], point[1], times[j]))
    point = camera.ground(pixels[k], k)
    x = 0. if point is None else float(np.clip(point[0], -1.5, 1.5))
    # Yorkers and full tosses have their lowest visible point above the ground.
    seeds += [(x, 19., times[k]+.03), (x, 21.5, times[k]+.08), (x, 24., times[k]+.2)]
    fits = []
    for x, y, t in seeds:
        speed = np.clip((y-2)/max(.2, t-times[0]), 12, 40)
        fits.append(_fit(camera, times, pixels, np.array([x, y, t, 0, speed, -6, 0, .86, 0, .56]),
                         length-BATTING_ZONE_M))
    return min(fits, key=lambda f: f["cost"])


def whole_flight(points, cal, timing):
    """Return (estimate, None), or (None, reason) when no real delivery fits."""
    length = float(cal.get("pitch_length_m", DEFAULT_PITCH_LENGTH))
    clock = timing["t_true"]
    valid, dup = cal["valid_pose"], timing["is_dup"]
    unique = {int(p["frame"]): p for p in points if valid[int(p["frame"])] and not dup[int(p["frame"])]}
    points = [unique[i] for i in sorted(unique)]
    if len(points) < MIN_POINTS or cal.get("alignment_only"):
        return None, "too few observations"
    ids = np.array([int(p["frame"]) for p in points])
    if any(ids[0] < j <= ids[-1] for j in cal.get("motion_breaks", ())):
        return None, "camera cut inside the delivery"
    times = np.asarray(clock, float)[ids]
    origin = times[0]
    times = times-origin
    raw = np.array([[p["u"], p["v"]] for p in points], float)
    K = np.asarray(cal["K"], float)
    pixels = cv2.undistortPoints(raw[:, None], K, np.asarray(cal["dist"], float), P=K)[:, 0]
    camera = _Camera(cal, ids)
    flight_data = points, ids, times, origin, pixels, camera, length, clock, valid
    estimate, reason = _describe(_solve(camera, times, pixels, length), *flight_data)
    if estimate is not None and estimate["whole_flight"]["status"] == "full":
        return estimate, reason
    # When few balls were used after the bounce, or a short-pitched ball bowled
    # from behind the popping crease dropped below 1.5 m by y=1.8 m, let the
    # visible turn in the picture place the bounce before giving up.
    if estimate is None and (reason is None or not reason.startswith("release height")):
        return None, reason
    from .seen_bounce import solve
    fit, note = solve(camera, times, pixels, length)
    if fit:
        seen, seen_reason = _describe(fit, *flight_data, allow_crease_release=estimate is None)
        if seen and seen["whole_flight"]["bounced"]:
            # One later ball can be a false detection. Two make the bounce observed.
            extra = dict(turn_refit=True, bounce_seen=seen["outgoing_count"] >= 2)
            if estimate is not None:
                extra["previous_bounce_y_m"] = estimate["r_bounce"][1]
            seen["whole_flight"].update(extra)
            return seen, None
        note = seen_reason or note
    if estimate is None:
        return None, reason
    estimate["whole_flight"]["turn_note"] = note
    return estimate, None


def _describe(fit, points, ids, times, origin, pixels, camera, length, clock, valid, *,
              allow_crease_release=False):
    """Check that a fit is a real delivery and describe it. Returns (estimate, reason)."""
    p, keep = fit["params"], fit["keep"]
    if len(keep) < MIN_POINTS:
        return None, "too few observations follow one flight"
    rms = float(np.sqrt(np.mean(fit["error"][keep]**2)))
    release = float(_release_height(p)[0])
    release_ok = 1.5 <= release <= 3.1
    if not release_ok and allow_crease_release and release < 1.5:
        first_pt = flight(p, [times[keep[0]]])[0]
        if 0. <= first_pt[1] < RELEASE_Y_M and 1.5 <= first_pt[2] <= 3.1:
            release_ok = True
            release = float(first_pt[2])
    speed = float(np.linalg.norm(p[3:6])*3.6)
    checks = [(release_ok, f"release height {release:.2f} m is not a bowler's"),
              (35 <= speed <= 165, f"speed {speed:.0f} km/h is not a delivery"),
              (rms <= PIXEL_SIGMA, f"flight misses the ball by {rms:.1f} px"),
              ("turn" in fit or len(keep) >= .6*len(points), "most observations do not follow one flight")]
    for ok, reason in checks:
        if not ok:
            return None, reason

    grid = np.arange(0., max(p[2], times[-1])+1.2, .002)
    arrived = np.flatnonzero(flight(p, grid)[:, 1] >= length-BATTER_PLANE_M)
    if not len(arrived):
        return None, "flight does not reach the batter"
    arrival = float(grid[arrived[0]])
    unseen = arrival-float(times[keep[-1]])
    if unseen > MAX_UNSEEN_S:
        return None, f"ball unseen for the last {unseen:.2f} s before the batter"
    bounce_time = float(p[2])
    bounced = bounce_time < arrival-.01
    split = bounce_time if bounced else arrival
    lead = keep[times[keep] <= split]
    rise = keep[times[keep] > split] if bounced else keep[:0]
    if len(lead) < 5:
        return None, "too few observations before the bounce"
    jac = fit["jac"] if "jac" in fit else _jacobian(p, camera, times, pixels, keep)
    try:
        sigma = np.sqrt(np.diag(np.linalg.inv(jac.T @ jac)))[:2]
    except np.linalg.LinAlgError:
        sigma = np.array([np.inf, np.inf])
    sigma = np.where(np.isfinite(sigma), sigma, 99.)
    measured = bool(bounced and len(rise) >= 3 and sigma[1] <= 1.)
    pre = flight(p, np.linspace(0., split, 90))
    post = flight(p, np.linspace(split, arrival, 36)) if bounced else np.zeros((0, 3))
    last = int(ids[keep[-1]])
    estimated_arrival = int(np.clip(np.searchsorted(clock, origin+arrival), 0, len(clock)-1))
    arrival_frame = estimated_arrival
    while arrival_frame > last and not valid[arrival_frame]:
        arrival_frame -= 1
    arrival_clamped = bool(arrival_frame < estimated_arrival)

    def error(rows):
        return float(np.sqrt(np.mean(fit["error"][rows]**2))) if len(rows) else 0.

    kept = [dict(frame=int(points[i]["frame"]), u=float(points[i]["u"]), v=float(points[i]["v"]),
                 source=points[i]["source"], confidence=float(points[i].get("confidence", 0.)))
            for i in keep]
    return dict(
        decision_basis="estimated_only", points=kept, predicted_frames=0,
        image_turn_frame=int(np.argmin(abs(np.asarray(clock)-(origin+split)))),
        t_bounce_abs=float(origin+split), r_bounce=pre[-1].tolist(),
        last_observation_frame=last, arrival_frame=arrival_frame,
        incoming_count=len(lead), outgoing_count=len(rise), time_scale=1.,
        v_at_bounce=p[3:6].tolist(), a_swing_x=float(p[6]),
        incoming_rmse_px=error(lead), outgoing_rmse_px=error(rise),
        uncertainty=dict(pitch_sigma_x_m=float(sigma[0]), pitch_sigma_y_m=float(sigma[1])),
        whole_flight=dict(status="full" if measured else "completed", bounced=bool(bounced), bounce_seen=False,
                          rmse_px=rms, release_height_m=release, speed_at_bounce_kmh=speed,
                          bounce_sigma_y_m=float(sigma[1]), rejected=int(len(points)-len(keep)),
                          longest_gap_s=float(np.max(np.diff(times[keep]))),
                          unseen_before_batter_s=max(0., unseen),
                          estimated_arrival_frame=estimated_arrival,
                          arrival_clamped=arrival_clamped),
        curves_3d=dict(pre_bounce=pre.tolist(), post_bounce=post.tolist())), None
