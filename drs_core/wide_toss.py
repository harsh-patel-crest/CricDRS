"""Provisional airborne crossings from a continuous sequence of real ball detections."""
import numpy as np
from scipy.optimize import least_squares

from .creases import OFFSET
from .delivery_evidence import Passage
from .metrology import BALL_RADIUS_M
from .physics_drs import integrate_rk4_drag, project_per_frame


def _chains(rows, times):
    # Extend short, smooth image tracks without filling missed exposures.
    active, finished = [], []
    for i in sorted(rows):
        keep, used = [], set()
        for path in sorted(active, key=len, reverse=True):
            j, last = path[-1]
            dt = times[i]-times[j]
            if not 0 < dt <= .075:
                finished.append(path)
                continue
            expected = np.array(last)
            if len(path) > 1:
                k, prev = path[-2]
                expected += np.subtract(last,prev)*dt/(times[j]-times[k])
            candidates = [(np.linalg.norm(expected-p),p) for p in rows[i] if p not in used]
            if candidates:
                error, pixel = min(candidates)
                if error < (max(12.,dt*800) if len(path)>1 else dt*5000):
                    used.add(pixel)
                    path.append((i,pixel))
            keep.append(path)
        active = keep + [[(i,p)] for p in rows[i] if p not in used]
    return sorted(finished+active,key=len,reverse=True)


def airborne_crossing(rows, cal, timing):
    """Fit an independent, unbroken flight. Never change the shared bounce or projection."""
    if (len(rows)<10 or cal.get("alignment_only") or
            (cal.get("quality") or {}).get("grade") not in ("measured","recovered")):
        return None
    times = timing["t_true"]
    depth = cal["pitch_length_m"]-OFFSET
    fits = []
    for path in _chains(rows,times)[:4]:
        if len(path)<10:
            break
        ids = np.array([i for i,_ in path])
        pixels = np.array([p for _,p in path],float)
        t = times[ids]-times[ids[0]]
        if (not .28 <= t[-1] <= 1.2 or np.linalg.norm(pixels[-1]-pixels[0]) < 45
                or not all(cal["valid_pose"][ids[0]:ids[-1]+1])
                or any(ids[0]<cut<=ids[-1] for cut in cal.get("motion_breaks",()))):
            continue
        def curve(params):
            return integrate_rk4_drag(params[:3], params[3:], t, dt_step=.01)[0]
        def residual(params):
            return (project_per_frame(curve(params), ids, cal)-pixels).ravel()
        initial = [0.,2.,2.,0.,np.clip((depth-1.)/t[-1],13.,44.),0.]
        fit = least_squares(residual, initial, bounds=([-2,-.5,1.,-8,10,-7],[2,5.,3.,8,48,6]),
                            loss="soft_l1",f_scale=2.,max_nfev=40)
        xyz = curve(fit.x)
        errors = np.linalg.norm(fit.fun.reshape(-1,2),axis=1)
        if (not fit.success or errors.max()>6 or np.mean(errors**2)>6.25
                or np.linalg.cond(fit.jac)>5000 or np.any(np.diff(xyz[:,1])<=0)):
            continue
        k = int(np.searchsorted(xyz[:,1],depth))
        if not 7 <= k < len(ids) or t[k]-t[k-1]>.06 or xyz[:k+1,2].min() <= BALL_RADIUS_M+.12:
            continue
        at = [float(np.interp(depth,xyz[:,1],col)) for col in xyz.T]
        if abs(at[0]) > 2.5 or at[2] > 2.8:
            continue
        when = float(np.interp(depth,xyz[:,1],times[ids]))
        index = int(np.argmin(abs(times[ids]-when)))
        i = int(ids[index])
        point = Passage(i,when,tuple(at),.15,(int(ids[k-1]),int(ids[k])),.20)
        info = dict(method="airborne_fit", anchor=i, pixel=pixels[index].tolist(),
                    transform=np.eye(2,3).tolist(), frames=ids.tolist(),
                    observations=[dict(frame=int(j),pixel=list(p)) for j,p in path],
                    rmse_px=float(np.sqrt(np.mean(errors**2))))
        source = dict(f0=int(ids[0]), t0_abs=float(times[ids[0]]),
                      r0=fit.x[:3].tolist(), v0=fit.x[3:].tolist())
        fits.append((point,info,source))
    return fits[0] if len(fits)==1 else None
