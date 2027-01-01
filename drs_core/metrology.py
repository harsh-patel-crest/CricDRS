"""
Layer 1: Camera Metrology, 12-Keypoint Stump Calibration (with k1 Radial Distortion),
Two-End Stump Visibility Gating, Behind-Bowler PnP Initialization,
Per-Frame 6-DOF Pose Interpolation, and Dual Native-Resolution Pitch ROI Projection.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import cv2
from scipy.optimize import least_squares

# Official ICC Pitch & Wicket Geometry (meters)
DEFAULT_PITCH_LENGTH = 20.1168   # 22 yards (stump-to-stump)
STUMP_HEIGHT = 0.7112            # 28 inches
WICKET_OUTER_HALF_W = 0.1143     # 4.5 inches (9-inch outer wicket width)
STUMP_CENTER_HALF_W = 0.0968     # Center-to-center spacing accounting for ~3.5 cm stump diameter
BALL_RADIUS_M = 0.036            # 7.2 cm leather cricket ball


def icc_stump_world_points(pitch_length_m: float = DEFAULT_PITCH_LENGTH) -> np.ndarray:
    """
    12 ICC 3D stump landmarks in world meters (Origin = Near Middle-Stump Base):
      +X: right from bowler's view (Leg-side for RHB; -X is Off-side for RHB)
      +Y: down the pitch toward batter's stumps
      +Z: vertical up
    Channel order matches calibration.tflite:
      0..5 : Far-end stumps (L base/top, M base/top, R base/top)
      6..11: Near-end stumps (L base/top, M base/top, R base/top)
    """
    x_l, x_m, x_r = -STUMP_CENTER_HALF_W, 0.0, STUMP_CENTER_HALF_W
    h = STUMP_HEIGHT
    L = pitch_length_m
    return np.array([
        [x_l, L, 0.0], [x_l, L, h],
        [x_m, L, 0.0], [x_m, L, h],
        [x_r, L, 0.0], [x_r, L, h],
        [x_l, 0.0, 0.0], [x_l, 0.0, h],
        [x_m, 0.0, 0.0], [x_m, 0.0, h],
        [x_r, 0.0, 0.0], [x_r, 0.0, h],
    ], dtype=np.float64)


def _soft_argmax_2d(hmap: np.ndarray, radius: int = 5) -> tuple[float, float, float]:
    """Sub-pixel squared-weight soft-argmax around the global heatmap peak."""
    H, W = hmap.shape
    flat_idx = int(np.argmax(hmap))
    py, px = divmod(flat_idx, W)
    peak_val = float(hmap[py, px])
    x0, x1 = max(0, px - radius), min(W, px + radius + 1)
    y0, y1 = max(0, py - radius), min(H, py + radius + 1)
    patch = np.maximum(hmap[y0:y1, x0:x1], 0.0) ** 2
    s = float(patch.sum())
    if s <= 1e-12:
        return float(px), float(py), peak_val
    ys, xs = np.mgrid[y0:y1, x0:x1]
    ux = float((patch * xs).sum() / s)
    uy = float((patch * ys).sum() / s)
    return ux, uy, peak_val


def _behind_bowler_init(cam_y: float = -4.5, cam_z: float = 1.6) -> tuple[np.ndarray, np.ndarray]:
    """Canonical behind-the-bowler extrinsic guess: camera at (0, cam_y, cam_z) looking along +Y."""
    R0 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    rv0, _ = cv2.Rodrigues(R0)
    tv0 = -R0 @ np.array([[0.0], [cam_y], [cam_z]], dtype=np.float64)
    return rv0, tv0


class TrackingUnavailable(RuntimeError):
    """The video does not support a reliable trajectory or verdict."""


def _frame_motion(frames):
    """Estimate previous-to-current background motion in original image pixels."""
    h, w = frames[0].shape[:2]
    scale = min(1., 640. / max(w, h))
    transforms = [None]
    prev = None
    for frame in frames:
        small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if prev is not None:
            mat = None
            points = cv2.goodFeaturesToTrack(prev, 350, .008, 9)
            if points is not None and len(points) >= 12:
                nxt, status, err = cv2.calcOpticalFlowPyrLK(prev, gray, points, None)
                keep = (status[:, 0] == 1) & (err[:, 0] < 25)
                p, q = points[keep, 0], nxt[keep, 0]
                if len(p) >= 12:
                    fit, mask = cv2.estimateAffinePartial2D(p, q, ransacReprojThreshold=1.6)
                    if fit is not None and mask.sum() >= max(12, .5 * len(p)):
                        spread = np.ptp(p[mask.ravel() > 0], axis=0)
                        # A moving player in one small patch is not camera motion.
                        if (spread > np.array([w, h]) * scale * [.35, .12]).all() and (
                            .94 < np.linalg.norm(fit[:, 0]) < 1.06
                        ):
                            fit[:, 2] /= scale
                            mat = fit
            transforms.append(mat)
        prev = gray
    return transforms


def transport(points, motion, a, b):
    """Carry landmarks between frames only across supported, near-rigid motion."""
    xy = np.array(points, dtype=float, copy=True)
    direction = 1 if b >= a else -1
    for f in range(a, b, direction):
        matrix = motion[f+1 if direction > 0 else f]
        if matrix is None or not np.isfinite(matrix).all():
            return None
        if not .965 <= np.linalg.norm(matrix[:, 0]) <= 1.035:
            return None
        if direction < 0:
            matrix = cv2.invertAffineTransform(matrix)
        xy = xy @ matrix[:, :2].T + matrix[:, 2]
    return xy


def _pose_consensus(poses, image_size):
    """Compare camera position and near-to-far wicket vector independently of pan."""
    if not poses:
        return {}
    def features(s):
        xy = s["reproj_2d"]
        return np.r_[s["cam_pos"][[0, 2]], xy[2] - xy[8]]

    values = np.array([features(s) for s in poses.values()])
    median = np.median(values, axis=0)
    limits = np.array([.40, .35, .045 * image_size, .045 * image_size])
    return {i: s for i, s in poses.items() if np.all(np.abs(features(s) - median) <= limits)}


class StumpMetrology:
    batter_region = None

    def __init__(self, tflite_path: str, pitch_length_m: float = DEFAULT_PITCH_LENGTH):
        from ai_edge_litert.interpreter import Interpreter
        self.model_path = Path(tflite_path)
        self.interp = Interpreter(model_path=tflite_path, num_threads=4)
        self.interp.allocate_tensors()
        self.in_det = self.interp.get_input_details()[0]
        self.out_det = self.interp.get_output_details()[0]
        # Expected shape [1, 3, 1280, 720] NCHW float32 (RGB 0..255)
        self.in_h = int(self.in_det["shape"][2])
        self.in_w = int(self.in_det["shape"][3])
        self.pitch_length_m = pitch_length_m
        self.world_pts = icc_stump_world_points(pitch_length_m)

    def _preprocess(self, frame_bgr: np.ndarray):
        """Aspect-preserving letterbox (or centered pitch_roi for 16:9 wide video) -> NCHW RGB 0..255."""
        H, W = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        aspect = W / float(H)

        if aspect > 1.5:
            # 16:9 wide landscape: centered pitch crop before letterboxing
            crop_w = min(W, int(round(H * 0.90)))
            x_off = (W - crop_w) // 2
            sub = rgb[:, x_off:x_off + crop_w]
            y_off = 0
        else:
            sub = rgb
            x_off, y_off = 0, 0

        sh, sw = sub.shape[:2]
        scale = min(self.in_w / float(sw), self.in_h / float(sh))
        nw, nh = int(round(sw * scale)), int(round(sh * scale))
        resized = cv2.resize(sub, (nw, nh), interpolation=cv2.INTER_LINEAR)
        pad_l = (self.in_w - nw) // 2
        pad_r = self.in_w - nw - pad_l
        pad_t = (self.in_h - nh) // 2
        pad_b = self.in_h - nh - pad_t
        canvas = cv2.copyMakeBorder(
            resized, pad_t, pad_b, pad_l, pad_r, borderType=cv2.BORDER_REPLICATE
        )
        inp = np.transpose(canvas.astype(np.float32), (2, 0, 1))[None, ...]
        meta = (scale, pad_l, pad_t, x_off, y_off)
        return inp, meta

    def detect_keypoints(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns pts_2d (12, 2) in original image pixels and confs (12,)."""
        inp, (scale, pad_l, pad_t, x_off, y_off) = self._preprocess(frame_bgr)
        self.interp.set_tensor(self.in_det["index"], inp)
        self.interp.invoke()
        out = self.interp.get_tensor(self.out_det["index"])[0]  # [12, H, W]
        from .active_pitch import restrict_peaks
        restrict_peaks(out, frame_bgr, (scale, pad_l, pad_t, x_off, y_off), self.batter_region)

        pts = np.zeros((12, 2), dtype=np.float64)
        confs = np.zeros((12,), dtype=np.float64)
        for c in range(12):
            ux, uy, val = _soft_argmax_2d(out[c], radius=5)
            pts[c, 0] = (ux - pad_l) / scale + x_off
            pts[c, 1] = (uy - pad_t) / scale + y_off
            confs[c] = val
        return pts, confs

    def solve_camera(
        self,
        pts_2d: np.ndarray,
        confs: np.ndarray,
        W: int,
        H: int,
        locked_f: float | None = None,
        locked_k1: float | None = None,
        fit_k1: bool = True,
        min_conf: float = 0.25,
        min_end_kpts: int = 3,
    ) -> dict:
        """
        Solve [f, k1, rvec(3), tvec(3)] (or 6-DOF when f, k1 locked) with two-end
        stump visibility gating, behind-the-bowler PnP initialization, and soft_l1 LM.
        """
        mask = confs >= min_conf
        if getattr(self, "require_vertical", False):
            # A distant player's feet can produce three confident bases.
            # Require a measured upright at each end on wide-angle retries.
            for end, points in zip(confs.reshape(2,3,2), pts_2d.reshape(2,3,2,2)):
                dx, dy = (points[:,0] - points[:,1]).T
                upright = (dy >= 5.) & (np.abs(dx) <= .5*dy)
                if not np.any((np.min(end,axis=1) >= .35) & upright):
                    raise ValueError("No complete stump on one end of the wide-angle view")
        n_far = int(mask[:6].sum())
        n_near = int(mask[6:].sum())
        n_far_hi = int((confs[:6] >= 0.35).sum())
        n_near_hi = int((confs[6:] >= 0.35).sum())
        if mask.sum() < 6 or n_far < min_end_kpts or n_near < min_end_kpts:
            raise RuntimeError(
                f"Insufficient two-end stump visibility (far={n_far}/6, near={n_near}/6 at conf>={min_conf})"
            )

        obj = self.world_pts[mask]
        img = pts_2d[mask]
        wts = np.sqrt(np.clip(confs[mask], 0.05, 1.0))
        cx, cy = W / 2.0, H / 2.0
        rv_guess, tv_guess = _behind_bowler_init()

        # Grid-search initial focal length (wide GoPro to broadcast telephoto)
        f_grid = (
            [locked_f]
            if locked_f is not None
            else [0.48 * max(W, H), 0.72 * max(W, H), 1.05 * max(W, H), 1.45 * max(W, H), 2.0 * max(W, H)]
        )
        best_init = None
        best_err = 1e9
        for f0 in f_grid:
            K0 = np.array([[f0, 0.0, cx], [0.0, f0, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
            # Try both standard PnP and explicit behind-the-bowler initialization
            for use_guess in (True, False):
                if use_guess:
                    ok, rv, tv = cv2.solvePnP(
                        obj, img, K0, None,
                        rvec=rv_guess.copy(), tvec=tv_guess.copy(),
                        useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE,
                    )
                else:
                    ok, rv, tv = cv2.solvePnP(obj, img, K0, None, flags=cv2.SOLVEPNP_ITERATIVE)
                if not ok:
                    continue
                R, _ = cv2.Rodrigues(rv)
                cam_pos = (-R.T @ tv).ravel()
                if not (-18.0 < cam_pos[1] < -0.4 and 0.25 < cam_pos[2] < 7.5 and abs(cam_pos[0]) < 7.5):
                    continue
                pr, _ = cv2.projectPoints(obj, rv, tv, K0, None)
                err = float(np.median(np.linalg.norm(pr.reshape(-1, 2) - img, axis=1)))
                if err < best_err:
                    best_err = err
                    best_init = (float(f0), rv.ravel(), tv.ravel())

        if best_init is None:
            raise RuntimeError("PnP failed physical behind-the-bowler sanity check")

        f0, rv0, tv0 = best_init
        k1_0 = 0.0 if locked_k1 is None else float(locked_k1)

        if locked_f is not None:
            def res_fn(p):
                K = np.array([[locked_f, 0.0, cx], [0.0, locked_f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
                dist = np.array([k1_0, 0.0, 0.0, 0.0], dtype=np.float64)
                pr, _ = cv2.projectPoints(obj, p[:3], p[3:6], K, dist)
                return ((pr.reshape(-1, 2) - img) * wts[:, None]).ravel()

            sol = least_squares(res_fn, np.concatenate([rv0, tv0]), loss="soft_l1", f_scale=2.0)
            f_sol, k1_sol = float(locked_f), k1_0
            rv_sol, tv_sol = sol.x[:3], sol.x[3:6]
        else:
            if fit_k1:
                def res_fn(p):
                    f_val, k1_val = p[0], p[1]
                    K = np.array([[f_val, 0.0, cx], [0.0, f_val, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
                    dist = np.array([k1_val, 0.0, 0.0, 0.0], dtype=np.float64)
                    pr, _ = cv2.projectPoints(obj, p[2:5], p[5:8], K, dist)
                    return np.concatenate([((pr.reshape(-1, 2) - img) * wts[:, None]).ravel(), [k1_val * 2.0]])

                x0 = np.concatenate([[f0, 0.0], rv0, tv0])
                lb = np.array([0.35 * max(W, H), -0.35, -np.pi, -np.pi, -np.pi, -15.0, -15.0, -5.0])
                ub = np.array([3.2 * max(W, H),   0.35,  np.pi,  np.pi,  np.pi,  15.0,  15.0, 35.0])
                sol = least_squares(res_fn, np.clip(x0, lb + 1e-4, ub - 1e-4), bounds=(lb, ub), loss="soft_l1", f_scale=2.0)
                f_sol, k1_sol = float(sol.x[0]), float(sol.x[1])
                rv_sol, tv_sol = sol.x[2:5], sol.x[5:8]
            else:
                def res_fn(p):
                    f_val = p[0]
                    K = np.array([[f_val, 0.0, cx], [0.0, f_val, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
                    pr, _ = cv2.projectPoints(obj, p[1:4], p[4:7], K, None)
                    return ((pr.reshape(-1, 2) - img) * wts[:, None]).ravel()

                x0 = np.concatenate([[f0], rv0, tv0])
                lb = np.array([0.35 * max(W, H), -np.pi, -np.pi, -np.pi, -15.0, -15.0, -5.0])
                ub = np.array([3.2 * max(W, H),   np.pi,  np.pi,  np.pi,  15.0,  15.0, 35.0])
                sol = least_squares(res_fn, np.clip(x0, lb + 1e-4, ub - 1e-4), bounds=(lb, ub), loss="soft_l1", f_scale=2.0)
                f_sol, k1_sol = float(sol.x[0]), 0.0
                rv_sol, tv_sol = sol.x[1:4], sol.x[4:7]

        K_sol = np.array([[f_sol, 0.0, cx], [0.0, f_sol, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        dist_sol = np.array([k1_sol, 0.0, 0.0, 0.0], dtype=np.float64)
        pr_all, _ = cv2.projectPoints(self.world_pts, rv_sol, tv_sol, K_sol, dist_sol)
        pr_all = pr_all.reshape(-1, 2)
        errs = np.linalg.norm(pr_all - pts_2d, axis=1)
        R_sol, _ = cv2.Rodrigues(rv_sol)
        cam_pos = (-R_sol.T @ tv_sol.reshape(3, 1)).ravel()

        # Post-LM physical camera pose sanity check
        if not (-18.0 < cam_pos[1] < -0.4 and 0.25 < cam_pos[2] < 7.5 and abs(cam_pos[0]) < 7.5):
            raise RuntimeError(f"Post-LM camera pose out of physical bounds: {np.round(cam_pos, 2)}")

        return {
            "f": f_sol,
            "k1": k1_sol,
            "K": K_sol,
            "dist": dist_sol,
            "rvec": rv_sol,
            "tvec": tv_sol,
            "R": R_sol,
            "cam_pos": cam_pos,
            "pts_2d": pts_2d,
            "reproj_2d": pr_all,
            "confs": confs,
            "n_far": n_far,
            "n_near": n_near,
            "n_far_hi": n_far_hi,
            "n_near_hi": n_near_hi,
            "rmse_px": float(np.sqrt(np.mean(errs[mask] ** 2))),
            "median_err_px": float(np.median(errs[mask])),
            "max_err_px": float(np.max(errs[mask])),
            "vfov_deg": float(np.degrees(2.0 * np.arctan(H / (2.0 * f_sol)))),
        }

    def calibrate_video(
        self,
        frames: list[np.ndarray],
        keyframe_step: int | None = None,
        fit_k1: bool = True,
        fallback_model: str | None = None,
        fps: float = 30.,
        landmarks: str = "stumps",
        recover_sparse: bool = False,
        _cache: dict | None = None,
    ) -> dict:
        """
        Calibrate across video keyframes with two-end stump visibility gating,
        RMSE/pose outlier rejection, locked median (f, k1), and smooth per-frame
        6-DOF pose interpolation.
        """
        H, W = frames[0].shape[:2]
        n = len(frames)
        if keyframe_step is None:
            keyframe_step = max(3, min(10, n // 24))
        kf_indices = list(range(0, n, keyframe_step))
        if (n - 1) not in kf_indices:
            kf_indices.append(n - 1)

        from .creases import consistent_ends, solve_ends, relock
        corners = {}
        # One clip only. Reuse model results on the progressively denser grids.
        cache = {} if _cache is None else _cache

        def measure(model, idx):
            key = (model.model_path, idx)
            if key not in cache:
                cache[key] = model.detect_keypoints(frames[idx])
            pts, confs = cache[key]
            def with_creases():
                if not corners:
                    corners.update(consistent_ends(frames,kf_indices,self.pitch_length_m,motion,keyframe_step))
                alternate_pose = solve_ends((H,W), self.pitch_length_m, corners[idx], pts, confs,
                                            prefer=landmarks == "creases")
                if alternate_pose is not None:
                    return dict(alternate_pose, frame=idx)
            if landmarks == "creases":
                preferred = with_creases()
                if preferred is not None:
                    return preferred
            try:
                s = self.solve_camera(pts, confs, W, H, fit_k1=fit_k1)
            except (RuntimeError, ValueError, cv2.error):
                return with_creases() if landmarks == "auto" else None
            if s["rmse_px"] >= 9.5 or s["median_err_px"] >= 4.5:
                return with_creases() if landmarks == "auto" else None
            s["frame"] = idx
            return s

        def lock(measurements):
            candidates = _pose_consensus(measurements, max(W, H))
            if not candidates:
                return {}
            f = float(np.median([s["f"] for s in candidates.values()]))
            k1 = float(np.median([s["k1"] for s in candidates.values()]))
            locked = {}
            for idx, r in candidates.items():
                if "sources" in r:
                    if abs(r["f"]/f-1) > .08:
                        continue
                    s = relock(r, (H,W), self.pitch_length_m, f)
                    if s is not None:
                        locked[idx] = dict(s,frame=idx)
                    continue
                try:
                    s = self.solve_camera(r["pts_2d"], r["confs"], W, H, locked_f=f, locked_k1=k1)
                except (RuntimeError, ValueError, cv2.error):
                    continue
                if s["rmse_px"] < 12.:
                    s["frame"] = idx
                    locked[idx] = s
            return _pose_consensus(locked, max(W, H))

        if "motion" not in cache:
            cache["motion"] = _frame_motion(frames)
        motion = cache["motion"]
        tolerance = max(10., .018 * max(W, H))

        def check_flow(poses):
            # Transport both wicket bases with background flow. Reject an isolated
            # jump at one end even if the six points on a bat fit PnP perfectly.
            accepted = {}
            ids = sorted(poses)
            for j, idx in enumerate(ids):
                votes = []
                for other in ids[max(0, j-2):j+3]:
                    if other == idx or abs(other - idx) > 5 * keyframe_step:
                        continue
                    a, b = sorted((idx, other))
                    estimate = poses[a]["reproj_2d"][[2, 8]]
                    for mat in motion[a+1:b+1]:
                        if mat is None:
                            break
                        estimate = estimate @ mat[:, :2].T + mat[:, 2]
                    else:
                        errors = np.linalg.norm(estimate - poses[b]["reproj_2d"][[2, 8]], axis=1)
                        votes.append(errors.max() <= tolerance)
                if not votes or any(votes):
                    accepted[idx] = poses[idx]
            return accepted

        raw = {}
        for idx in kf_indices:
            result = measure(self, idx)
            if result is not None:
                raw[idx] = result
        primary = check_flow(lock(raw))
        locked_kfs = primary
        alternate = Path(fallback_model) if fallback_model else self.model_path.with_name("calibrationLarge.tflite")
        missing = [idx for idx in kf_indices if idx not in primary]
        if missing and alternate.is_file() and alternate.resolve() != self.model_path.resolve():
            backup = StumpMetrology(str(alternate), self.pitch_length_m)
            backup.batter_region = self.batter_region
            combined = {i: raw[i] for i in primary}
            for idx in missing:
                result = measure(backup, idx)
                if result is not None:
                    combined[idx] = result
            # Revalidate the backup using the same geometry and flow checks.
            retry = check_flow(lock(combined))
            if primary.keys() <= retry.keys():
                locked_kfs = retry

        from .pose_tracking import strong_measurement
        minimum = 3 if any("sources" in k for k in locked_kfs.values()) else 2
        sparse = len(locked_kfs) < minimum
        if sparse and recover_sparse and keyframe_step > 1:
            # An isolated usable frame may fall between every sampled pair.
            return self.calibrate_video(frames, keyframe_step=1, fit_k1=fit_k1,
                                        fallback_model=fallback_model, fps=fps, landmarks=landmarks,
                                        recover_sparse=True, _cache=cache)
        if sparse:
            if recover_sparse:
                locked_kfs = {i:s for i,s in locked_kfs.items() if strong_measurement(s,max(H,W))}
            if not recover_sparse or not locked_kfs:
                raise TrackingUnavailable("No consistent two-end calibration or reliable isolated measurement")
        return self._assemble(frames, motion, locked_kfs, fps, keyframe_step, sparse,
                              kf_indices, primary)

    def calibrate_partial(self, frames, fps, fallback, landmarks, cache):
        """Dense mixed recovery, reusing any heatmaps from the original passes."""
        from .landmarks import observe, recover, recover_popping_creases
        if "motion" not in cache:
            cache["motion"] = _frame_motion(frames)
        motion = cache["motion"]
        models = [self]
        alternate = Path(fallback) if fallback else self.model_path.with_name("calibrationLarge.tflite")
        if alternate.is_file() and alternate.resolve() != self.model_path.resolve():
            models.append(StumpMetrology(str(alternate), self.pitch_length_m))
            models[-1].batter_region = self.batter_region
        observations = []
        raw_detections = []
        use_paint = landmarks != "stumps"
        for i, frame in enumerate(frames):
            detections = []
            for model in models:
                key = (model.model_path, i)
                if key not in cache:
                    cache[key] = model.detect_keypoints(frame)
                detections.append(cache[key])
            raw_detections.append(detections)
            observations.append(observe(frame, i, detections, use_paint=use_paint))
        poses = recover(frames, observations, motion, self.pitch_length_m, fps)
        # Retry with physically impossible stump detections filtered out only
        # when the unfiltered partial solution failed, was weak, or implausible.
        from .camera_repair import FOCAL_RANGE
        h, w = frames[0].shape[:2]
        def _weak_partial(group):
            if not group:
                return True
            if any(s["alignment_only"] for s in group.values()):
                return True
            if h > w:
                ratio = float(np.median([s["f"] for s in group.values()])) / max(w, h)
                if not FOCAL_RANGE[0] <= ratio <= FOCAL_RANGE[1]:
                    return True
            return False
        alt_poses = None
        if _weak_partial(poses) or len(poses) < 3:
            clean_obs = [observe(frame, i, detections, use_paint=use_paint, sanitize_stumps=True)
                         for i, (frame, detections) in enumerate(zip(frames, raw_detections))]
            sanitized = recover(frames, clean_obs, motion, self.pitch_length_m, fps)
            if sanitized and (
                not poses
                or (_weak_partial(poses) and not _weak_partial(sanitized))
                or (not _weak_partial(sanitized) and len(sanitized) > len(poses))
            ):
                alt_poses = poses
                poses = sanitized
        if not poses and use_paint:
            poses = recover_popping_creases(frames, motion, self.pitch_length_m, fps)
        if not poses:
            raise TrackingUnavailable("No stable partial landmark solution")

        def _finish(group):
            sparse = len(group) < 2
            if sparse:
                single = next(iter(group.values()))
                if (len(single["landmark_ids"]) < 7 or single["rmse_px"] > max(1.5, .0018*max(frames[0].shape))):
                    raise TrackingUnavailable("Insufficient support for isolated partial calibration")
            cal = self._assemble(frames, motion, group, fps, 1, sparse, range(len(frames)), group)
            cal["alignment_only"] = any(s["alignment_only"] for s in group.values())
            return cal

        try:
            return _finish(poses)
        except TrackingUnavailable:
            if alt_poses:
                return _finish(alt_poses)
            raise

    def _assemble(self, frames, motion, locked_kfs, fps, keyframe_step, sparse, kf_indices, primary):
        from .pose_tracking import extend_poses
        H, W = frames[0].shape[:2]
        n = len(frames)
        tolerance = max(10., .018 * max(W, H))
        kf_ids = sorted(locked_kfs)
        if self.batter_region is not None:
            # Mixed crease/stump recovery must agree with the same batting end.
            x, y, u, v = self.batter_region
            for pose in locked_kfs.values():
                px, py = pose["reproj_2d"][2]
                if not (x <= px <= u and y <= py <= v):
                    raise TrackingUnavailable("Projected wicket conflicts with the active batter")
        first = locked_kfs[kf_ids[0]]
        K_locked, dist_locked = first["K"], first["dist"]
        f_locked, k1_locked = first["f"], first["k1"]
        rvecs = np.zeros((n, 3))
        tvecs = np.zeros((n, 3))
        valid = np.zeros(n, dtype=bool)
        for idx in kf_ids:
            rvecs[idx], tvecs[idx] = locked_kfs[idx]["rvec"], locked_kfs[idx]["tvec"]
            valid[idx] = True

        # Do not blend anchors across a missing transform or changing zoom.
        breaks = [i for i, mat in enumerate(motion) if i and
                  (mat is None or abs(np.linalg.norm(mat[:, 0])-1.) > .015)]
        for a, b in zip(kf_ids, kf_ids[1:]):
            if b - a > max(2 * keyframe_step, round(.32 * fps)):
                continue
            if any(a < i <= b for i in breaks):
                continue
            scales = [np.linalg.norm(m[:, 0]) for m in motion[a+1:b+1]]
            if np.max(np.abs(np.cumprod(scales)-1.)) > .02:
                continue
            estimate = locked_kfs[a]["reproj_2d"][[2, 8]]
            for i in range(a + 1, b):
                alpha = (i - a) / (b - a)
                rvecs[i] = (1-alpha) * rvecs[a] + alpha * rvecs[b]
                tvecs[i] = (1-alpha) * tvecs[a] + alpha * tvecs[b]
                mat = motion[i]
                estimate = estimate @ mat[:, :2].T + mat[:, 2]
                projected, _ = cv2.projectPoints(self.world_pts[[2, 8]], rvecs[i], tvecs[i], K_locked, dist_locked)
                valid[i] = np.max(np.linalg.norm(projected[:, 0] - estimate, axis=1)) <= tolerance

        tracked = extend_poses(frames, motion, locked_kfs, self.world_pts, valid, rvecs, tvecs)
        if sparse and len(tracked) < 2:
            raise TrackingUnavailable("Isolated calibration could not be verified against nearby frames")
        supported = np.flatnonzero(valid)
        # Keep poses finite for diagnostics, but never count unsupported frames as observations.
        for i in np.flatnonzero(~valid):
            nearest = min(kf_ids, key=lambda idx: abs(idx - i))
            rvecs[i], tvecs[i] = rvecs[nearest], tvecs[nearest]

        mid_kf = locked_kfs[kf_ids[len(kf_ids) // 2]]
        return {
            "W": W, "H": H, "n_frames": n,
            "pitch_length_m": self.pitch_length_m,
            "f_locked": f_locked,
            "k1_locked": k1_locked,
            "K": K_locked,
            "dist": dist_locked,
            "rvecs": rvecs,
            "tvecs": tvecs,
            "keyframes": locked_kfs,
            "frame_motion": motion,
            "valid_pose": valid,
            "fallback_frames": sorted(set(kf_ids) - set(primary)),
            "rejected_frames": sorted(set(kf_indices) - set(kf_ids)),
            "mid_kf": mid_kf,
            "n_valid_keyframes": len(locked_kfs),
            "valid_frame_span": [int(supported[0]), int(supported[-1])],
            "tracked_from": tracked,
            "motion_breaks": breaks,
            "sparse_calibration": sparse,
            "median_rmse_px": float(np.median([k["rmse_px"] for k in locked_kfs.values()])),
            "median_cam_pos": np.median([k["cam_pos"] for k in locked_kfs.values()], axis=0),
        }


def project_box_roi(
    K: np.ndarray,
    dist: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    W: int,
    H: int,
    x_lim: tuple[float, float],
    y_lim: tuple[float, float],
    z_lim: tuple[float, float],
    pad_px: int = 40,
) -> tuple[int, int, int, int]:
    """Project a 3D pitch volume into a clamped 2D pixel bounding box (x0, y0, x1, y1)."""
    corners = np.array([
        [x, y, z]
        for x in x_lim for y in y_lim for z in z_lim
    ], dtype=np.float64)
    pr, _ = cv2.projectPoints(corners, rvec, tvec, K, dist)
    pr = pr.reshape(-1, 2)
    x0 = max(0, int(np.floor(pr[:, 0].min())) - pad_px)
    y0 = max(0, int(np.floor(pr[:, 1].min())) - pad_px)
    x1 = min(W, int(np.ceil(pr[:, 0].max())) + pad_px)
    y1 = min(H, int(np.ceil(pr[:, 1].max())) + pad_px)
    return x0, y0, x1, y1
