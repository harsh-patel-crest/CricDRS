"""Refit a delivery through the bounce that is visible in the picture.

The whole-delivery fit weighs every ball equally. Twenty early balls can then
outvote the two that show the turn, and the bounce slides by metres. Here the
turn is found in the image first. The bounce must fall between its two
neighbouring balls, and the flight must pass through the balls at the turn.
Gravity and drag are those of whole_flight.
"""
import numpy as np
from scipy.optimize import least_squares

from . import whole_flight as wf

MAX_GAP_S = .14         # a longer gap around the turn could hide the real bounce
MAX_RELEASE_BALLS = 4   # first detections may still be in the bowler's hand
PIXEL_SIGMA = 2.
TURN_WEIGHT = 2.
MAX_ERROR_PX = 7.
MAX_TURN_ERROR_PX = 2.
MIN_TO_WICKET_M = 1.    # closer than this, a turn is more likely bat or pad


def find_turn(times, v):
    """Index of the first lowest ball that is followed by a rise, or None."""
    n = len(times)
    for m in range(5, n-1):
        if v[m] < v[:m].max() or times[m+1]-times[m] > MAX_GAP_S or times[m]-times[m-1] > MAX_GAP_S:
            continue
        j = m-5
        down = (v[m-1]-v[j])/(times[m-1]-times[j])
        if down <= 0 or v[m+1]-v[m] >= .25*down*(times[m+1]-times[m]):
            continue
        # One misplaced ball is not a turn. The next must not be lower again.
        if m+2 < n and times[m+2]-times[m] < MAX_GAP_S and v[m+2] > v[m]:
            continue
        return m
    return None


def _residuals(params, camera, times, pixels, keep, turn):
    error = (camera.project(wf._curves(params, times[keep]), keep)-pixels[keep])/PIXEL_SIGMA
    size2 = (error**2).sum(2, keepdims=True)
    robust = np.sqrt(4*np.log1p(size2/4)/np.maximum(size2, 1e-9))
    at_turn = np.isin(keep, (turn, turn+1))[None, :, None]
    error = np.where(at_turn, TURN_WEIGHT*error, robust*error)
    return np.c_[np.clip(error, -90, 90).reshape(len(error), -1), wf._prior(params)]


def _jacobian(p, *data):
    step = 1e-4*wf.SCALE
    r = _residuals(np.vstack([p, p+np.diag(step)]), *data)
    return ((r[1:]-r[0])/step[:, None]).T


def _fit(camera, times, pixels, turn, seed):
    n = len(times)
    index = np.arange(n)
    low, high = wf.LOWER.copy(), wf.UPPER.copy()
    low[2], high[2] = times[turn-1], times[turn+1]
    low[9], high[9] = .25, .95
    keep, p = np.arange(turn+2), seed
    for _ in range(4):
        data = camera, times, pixels, keep, turn
        p = least_squares(lambda q: _residuals(q, *data)[0], np.clip(p, low+1e-6, high-1e-6),
                          jac=lambda q: _jacobian(q, *data), bounds=(low, high),
                          x_scale=wf.SCALE, max_nfev=25).x
        error = np.linalg.norm(camera.project(wf._curves(p, times), index)[0]-pixels, axis=1)
        ok = error < MAX_ERROR_PX
        first = 0
        while first < MAX_RELEASE_BALLS and not ok[first]:
            first += 1
        end = turn+2        # follow the rise until the ball leaves the flight
        while end < n and ok[end]:
            end += 1
        new = np.flatnonzero((index >= first) & (index < end) & (ok | np.isin(index, (turn, turn+1))))
        if np.array_equal(new, keep):
            break
        keep = new
    data = camera, times, pixels, keep, turn
    return dict(params=p, keep=keep, error=error, jac=_jacobian(p, *data),
                cost=float((_residuals(p, *data)[0]**2).sum()), turn=turn, first=first)


def solve(camera, times, pixels, length):
    """Return (fit, None), or (None, reason) when the picture does not settle the bounce."""
    if (np.diff(times) <= 0).any():
        return None, "frame times do not increase"
    turn = find_turn(times, pixels[:, 1])
    if turn is None:
        return None, "no visible turn"
    ground = camera.ground(pixels[turn], turn)
    if ground is None:
        return None, "turn is above the horizon"
    x, y = np.clip(ground[:2], [-2, 4], [2, 21])
    fits = []
    for t in ((times[turn-1]+times[turn])/2, (times[turn]+times[turn+1])/2):
        speed = np.clip((y-2)/max(.2, t-times[0]), 12, 40)
        fits.append(_fit(camera, times, pixels, turn, np.array([x, y, t, 0, speed, -6, 0, .86, 0, .6])))
    fit = min(fits, key=lambda f: f["cost"])
    keep, p = fit["keep"], fit["params"]
    at_turn = float(np.sqrt(np.mean(fit["error"][[turn, turn+1]]**2)))
    if at_turn > MAX_TURN_ERROR_PX:
        return None, f"flight misses the visible turn by {at_turn:.1f} px"
    # Balls before the turn must support this flight, not only the turn itself.
    if (keep <= turn).sum() < .6*(turn+1-fit["first"]):
        return None, "the approach does not lead to the visible turn"
    if not (times[keep] > p[2]).any():
        return None, "no ball follows the bounce"
    if p[1] > length-MIN_TO_WICKET_M:
        return None, "turn is at the batter"
    if abs(p[8]) > .95*wf.UPPER[8]:
        return None, "ball leaves too far sideways for a clean bounce"
    if p[9] > .94:
        return None, "rise is too steep for a bounce"
    return fit, None
