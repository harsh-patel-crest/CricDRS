"""Alternative depth hypothesis for a monocular pre-fit with no search horizon."""
import numpy as np

from .physics_drs import find_bounce_rk4, integrate_rk4_drag, project_per_frame


def alternative_pre(pre, cal, timing, solver):
    """Test a nearer release when depth is ambiguous. The joint fit remains free."""
    times = timing["t_true"]
    observations = pre["pre_inliers"]
    if len(observations) < 5:
        return None
    frames = np.array([p["frame"] for p in observations], dtype=int)
    ts = times[frames]-pre["t0_abs"]
    uv = np.array([[p["u"],p["v"]] for p in observations])
    weights = np.array([np.sqrt(max(.15,p["conf"]))/max(.8,p["sigma"]) for p in observations])
    # The first detection need not be at release. These bounds generate a
    # competing search window only, never a fixed speed, bounce or verdict.
    r, v, ax = solver._fit_pre_subset(ts, frames, uv, weights, cal, (.45,1.65))
    tb, rb, vb = find_bounce_rk4(r,v,k_d=solver.k_d,a_swing_x=ax)
    bounce = tb+pre["t0_abs"]
    if (not 3. <= rb[1] < solver.pitch_length_m-1.5 or not abs(rb[0]) <= 2.
            or vb[2] >= -2.5 or bounce >= times[-1]
            or tb < ts[-1]-.5/timing["effective_fps"] or tb-ts[-1] > .16
            or np.linalg.norm(rb-pre["r_bounce"]) < .5):
        return None
    xyz = integrate_rk4_drag(r,v,ts,k_d=solver.k_d,a_swing_x=ax)[0]
    error = np.linalg.norm(project_per_frame(xyz, frames, cal)-uv, axis=1)
    rmse = float(np.sqrt(np.mean(error**2)))
    if rmse > min(6.,pre["rmse_px"]+1.5) or (error <= 6.).sum() < 5:
        return None
    return dict(pre, r0=r, v0=v, a_swing_x=ax, t_bounce_rel=tb, t_bounce_abs=bounce,
                r_bounce=rb, v_at_bounce=vb, rmse_px=rmse,
                pre_inliers=[p for p,e in zip(observations,error) if e <= 6.])
