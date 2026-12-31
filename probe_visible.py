"""Replay the visible seed through the unchanged physics gates, then vary only the velocity prior."""
import sys
import numpy as np
from visible_check import CLIPS, OUT, ZipFile, raw, json, cv2, compute_true_frame_timing
from drs_core.elevated import turns, anchored_fit
from drs_core.physics_drs import RK4DragPhysicsDRS, TrackingUnavailable
from drs_core.temporal_tracking import flights


def probe(i, bundle):
    v = bundle["recovery"]["visual"]
    if v["outgoing"] < 3:
        return "short departure"
    if not bundle.get("calibration"):
        return "no exported calibration"
    cal = bundle["calibration"].copy()
    for key in ("K", "dist", "rvecs", "tvecs", "valid_pose"):
        cal[key] = np.asarray(cal[key])
    cap = cv2.VideoCapture(str(raw(i)))
    frames = [cap.read()[1] for _ in range(int(cap.get(7)))]
    timing = compute_true_frame_timing(frames, cap.get(5), None)
    cap.release()
    del frames
    chain = [dict(p, conf=p["confidence"], sigma=2.) for p in v["points"]]
    solver = RK4DragPhysicsDRS(pitch_length_m=cal["pitch_length_m"])
    trial = {p["frame"]: [p] for p in chain}
    result = "no turn"
    trimmed = "--trim" in sys.argv
    for split, hit, rb, err in sorted(turns(chain, cal, timing, solver.pitch_length_m), key=lambda t:t[3]):
        if abs(split-v["incoming"]) > 1:
            continue
        post = [p for p in chain[v["incoming"]:] if timing["t_true"][p["frame"]] > hit+.005]
        if len(post) < 3:
            result = "short departure"
            continue
        pre = anchored_fit(chain[:split], hit, rb, cal, timing, solver)
        dropped = 0
        if trimmed and pre is None:
            for dropped in range(1, min(4, split-4)):
                pre = anchored_fit(chain[dropped:split], hit, rb, cal, timing, solver)
                if pre is not None:
                    break
        if pre is None:
            result = "incoming fit rejected"
            continue
        try:
            solver.fit_joint_drs(pre, trial, cal, timing)
            return f"trim {dropped} passed" if dropped else "default passed"
        except TrackingUnavailable as exc:
            result = str(exc)
        velocities, paths, _ = flights(pre, cal, timing, solver, False)
        ids = [p["frame"] for p in post]
        error = np.linalg.norm(paths[:, ids] - [[p["u"],p["v"]] for p in post], axis=2)
        for idx in np.argsort(np.nan_to_num(error, nan=50.).clip(max=50).mean(axis=1))[:3]:
            if (error[idx] < 12).sum() < 3:
                continue
            try:
                solver.fit_joint_drs(pre, trial, cal, timing, recovery_velocity=velocities[idx])
                return "velocity retry passed"
            except TrackingUnavailable:
                pass
    return result


if __name__ == "__main__":
    out = {}
    with ZipFile(sys.argv[1]) as archive:
        for i in CLIPS:
            bundle = json.loads(archive.read(f"results/clip_{i:02}/26s/raw_{i}_bundle.json"))
            if "--trim" in sys.argv and bundle["tracking_result"] != "ESTIMATED":
                continue
            out[i] = probe(i, bundle)
            print(i, bundle["tracking_result"], out[i], flush=True)
            (OUT / ("trim.json" if "--trim" in sys.argv else "probe.json")).write_text(json.dumps(out, indent=2))
