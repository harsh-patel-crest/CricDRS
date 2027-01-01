"""
Layer 2: Two-Pass Multi-Hypothesis 2D Ball Perception + Batter Pose/Pad Localization.
- Supports both pretrained COCO models (e.g. yolo26x.pt, auto-filtered to class 32 'sports ball')
  and custom single-class cricket ball models.
- Pass 1: Dual native-resolution pitch crops (Window A: Full Pitch, Window B: 1:1 Far-Half Zoom)
          emitting Top-K (K=5) low-threshold candidates per frame.
- Pass 2: Physics-guided post-bounce cone harvesting inside Window B (low-conf YOLO + temporal motion).
- Batter Pose: YOLOv8n-pose on the batter's crease crop to localize knee/ankle/pad box for LBW impact.
"""
from __future__ import annotations
import numpy as np
import cv2
from .inference import InferenceDevice, YoloDetector
from .ball_input import ball_crop
from .metrology import BALL_RADIUS_M, DEFAULT_PITCH_LENGTH, STUMP_HEIGHT, project_box_roi


def _aligned_motion(frames, transforms, idx, rect):
    """Difference both neighbours in the current crop's coordinate system."""
    if not transforms or transforms[idx] is None or transforms[idx+1] is None:
        return None
    x0, y0, x1, y1 = rect
    crop = frames[idx][y0:y1, x0:x1]
    diffs = []
    for frame, mat in ((frames[idx-1], transforms[idx]),
                       (frames[idx+1], cv2.invertAffineTransform(transforms[idx+1]))):
        local = mat.copy()
        local[:, 2] -= (x0, y0)
        aligned = cv2.warpAffine(frame, local, (x1-x0, y1-y0), borderMode=cv2.BORDER_REPLICATE)
        diffs.append(cv2.absdiff(crop, aligned))
    return cv2.cvtColor(np.minimum(*diffs), cv2.COLOR_BGR2GRAY)


class TwoPassBallPerception:
    def __init__(
        self,
        ball_weights: str | None = None,
        pose_weights: str = "yolov8n-pose.pt",
        classes: list[int] | None = None,
        imgsz_a: int | None = None,
        imgsz_b: int = 640,
        runtime: InferenceDevice | None = None,
        ball_input: str = "rgb",
        pose_detector=None,
    ):
        # Before three-frame support, the argument after runtime was the pose detector.
        if not isinstance(ball_input, str) and pose_detector is None:
            pose_detector, ball_input = ball_input, "rgb"
        self.ball_input = ball_input
        if ball_weights is None:
            from huggingface_hub import hf_hub_download
            ball_weights = hf_hub_download("ashishgimekar/cricket-ball-yolo", "best.pt")
        self.ball_weights = ball_weights
        self.runtime = runtime or InferenceDevice()
        self.ball_model = YoloDetector(ball_weights, self.runtime, "ball")
        self.pose_weights = pose_weights
        self._pose_model = pose_detector

        # Auto-filter COCO 80-class models (e.g. yolo26x.pt) to class 32 ('sports ball')
        names = getattr(self.ball_model, "names", {})
        is_coco = isinstance(names, dict) and len(names) >= 80 and str(names.get(32, "")).lower() == "sports ball"
        if classes is not None:
            self.classes = classes
        elif is_coco:
            self.classes = [32]
        else:
            self.classes = None

        self.imgsz_a = imgsz_a if imgsz_a is not None else (640 if is_coco else 960)
        self.imgsz_b = imgsz_b

    @property
    def pose_model(self):
        if self._pose_model is None:
            self._pose_model = YoloDetector(self.pose_weights, self.runtime, "pose")
        return self._pose_model

    def detect_pass1_topk(
        self,
        frames: list[np.ndarray],
        cal: dict,
        fps: float,
        conf_thresh: float = 0.04,
        top_k: int = 5,
        frame_range: tuple[int, int] | None = None,
        frame_stride: int = 1,
    ) -> dict[int, list[dict]]:
        """
        Pass 1: Run ball detector on Dual Native-Res ROIs (Window A + 1:1 Far-Half Window B).
        Returns {frame_idx: [candidate_dict, ...]} sorted by confidence descending (up to top_k).
        """
        K, dist = cal["K"], cal["dist"]
        W, H = cal["W"], cal["H"]
        L = float(cal.get("pitch_length_m", DEFAULT_PITCH_LENGTH))
        n = len(frames)
        f_start, f_end = (0, n - 1) if frame_range is None else frame_range
        f_start, f_end = max(0, f_start), min(n - 1, f_end)
        stride = max(1, int(frame_stride))

        candidates: dict[int, list[dict]] = {}
        ball_input = getattr(self, "ball_input", "rgb")
        for fidx in range(f_start, f_end + 1, stride):
            if "valid_pose" in cal and not cal["valid_pose"][fidx]:
                continue
            if (fidx - f_start) % (10 * stride) == 0:
                print(f"[Pass 1] frame {fidx} of range {f_start}..{f_end}", flush=True)
            rv, tv = cal["rvecs"][fidx], cal["tvecs"][fidx]

            # Window A: Full pitch corridor
            ax0, ay0, ax1, ay1 = project_box_roi(
                K, dist, rv, tv, W, H,
                x_lim=(-1.8, 1.8), y_lim=(0.0, L + 1.8), z_lim=(0.0, 2.8), pad_px=45
            )
            # Window B: 1:1 native-res Far-Half zoom (post-bounce & batter zone)
            bx0, by0, bx1, by1 = project_box_roi(
                K, dist, rv, tv, W, H,
                x_lim=(-1.4, 1.4), y_lim=(0.48 * L, L + 1.8), z_lim=(0.0, 1.9), pad_px=35
            )

            raw_dets = []
            # Run Window A
            if (ax1 - ax0) > 60 and (ay1 - ay0) > 60:
                crop_a = ball_crop(frames, fidx, (ax0, ay0, ax1, ay1), ball_input)
                res_a = self.ball_model.predict(
                    crop_a, imgsz=self.imgsz_a, conf=conf_thresh,
                    classes=self.classes, verbose=False
                )[0]
                if res_a.boxes is not None and len(res_a.boxes) > 0:
                    xywh = res_a.boxes.xywh.cpu().numpy()
                    confs = res_a.boxes.conf.cpu().numpy()
                    for (cx, cy, bw, bh), cf in zip(xywh, confs):
                        raw_dets.append({
                            "frame": fidx, "t": fidx / fps,
                            "u": float(ax0 + cx), "v": float(ay0 + cy),
                            "conf": float(cf), "bw": float(bw), "bh": float(bh),
                            "sigma": float(max(1.0, 0.25 * max(bw, bh))),
                            "source": "winA",
                        })

            # Run Window B (zero downscaling for 4-6 px far-end ball)
            if (bx1 - bx0) > 40 and (by1 - by0) > 40:
                crop_b = ball_crop(frames, fidx, (bx0, by0, bx1, by1), ball_input)
                res_b = self.ball_model.predict(
                    crop_b, imgsz=self.imgsz_b, conf=conf_thresh,
                    classes=self.classes, verbose=False
                )[0]
                if res_b.boxes is not None and len(res_b.boxes) > 0:
                    xywh = res_b.boxes.xywh.cpu().numpy()
                    confs = res_b.boxes.conf.cpu().numpy()
                    for (cx, cy, bw, bh), cf in zip(xywh, confs):
                        raw_dets.append({
                            "frame": fidx, "t": fidx / fps,
                            "u": float(bx0 + cx), "v": float(by0 + cy),
                            "conf": float(cf), "bw": float(bw), "bh": float(bh),
                            "sigma": float(max(0.8, 0.22 * max(bw, bh))),
                            "source": "winB",
                        })

            # Do not merge a tiny ball into a shoe or a nearby stationary ball.
            raw_dets.sort(key=lambda d: d["conf"], reverse=True)
            merged = []
            for d in raw_dets:
                if all(np.hypot(d["u"] - m["u"], d["v"] - m["v"]) >
                       np.clip(.55*min(max(d["bw"],d["bh"]),max(m["bw"],m["bh"])), 2., 10.)
                       for m in merged):
                    merged.append(d)
                if len(merged) >= top_k:
                    break
            if merged:
                candidates[fidx] = merged
        return candidates

    def harvest_pass2_postbounce_cone(
        self,
        frames: list[np.ndarray],
        cal: dict,
        fps: float,
        pre_fit: dict,
        existing_cands: dict[int, list[dict]],
        max_post_sec: float = 0.45,
        timing: dict | None = None,
    ) -> dict[int, list[dict]]:
        """
        Pass 2: Project feasible post-bounce 3D cone (COR 0.35-0.80, friction 0.72-0.96,
        seam/spin +-8 deg) into 2D image space and harvest faint YOLO + temporal motion candidates.
        """
        K, dist = cal["K"], cal["dist"]
        W, H = cal["W"], cal["H"]
        L = float(cal.get("pitch_length_m", DEFAULT_PITCH_LENGTH))
        n = len(frames)
        t_b = pre_fit["t_bounce_abs"]
        r_b = np.array(pre_fit["r_bounce"], dtype=np.float64)
        v_imp = np.array(pre_fit["v_at_bounce"], dtype=np.float64)

        times = timing["t_true"] if timing is not None else np.arange(n) / fps
        f_start = max(1, int(np.searchsorted(times, t_b)))
        f_end = min(n - 2, int(np.searchsorted(times, t_b + max_post_sec)))
        if timing is not None:
            f_end = min(f_end, timing.get("delivery_end", f_end))
        merged_cands = {k: list(v) for k, v in existing_cands.items()}
        ball_input = getattr(self, "ball_input", "rgb")

        ez_vals = [0.35, 0.58, 0.80]
        fric_vals = [0.74, 0.86, 0.96]
        dev_degs = [-8.0, 0.0, 8.0]

        for fidx in range(f_start, f_end + 1):
            dt = times[fidx] - t_b
            if (dt < 0.0 or (timing is not None and timing["is_dup"][fidx])
                    or ("valid_pose" in cal and not cal["valid_pose"][fidx])):
                continue
            pts_3d = []
            for ez in ez_vals:
                for fric in fric_vals:
                    for deg in dev_degs:
                        rad = np.radians(deg)
                        vx_base, vy_base = v_imp[0] * fric, v_imp[1] * fric
                        vx = vx_base * np.cos(rad) - vy_base * np.sin(rad)
                        vy = vx_base * np.sin(rad) + vy_base * np.cos(rad)
                        vz = max(0.3, -v_imp[2] * ez)
                        p = r_b + np.array([vx, vy, vz]) * dt + 0.5 * np.array([0.0, 0.0, -9.81]) * (dt ** 2)
                        if p[1] <= L + 1.4:
                            pts_3d.append(p)
            if not pts_3d:
                continue
            rv, tv = cal["rvecs"][fidx], cal["tvecs"][fidx]
            pr, _ = cv2.projectPoints(np.array(pts_3d), rv, tv, K, dist)
            depth = np.median(np.asarray(pts_3d) @ cv2.Rodrigues(rv)[0][2]) + tv.ravel()[2]
            diameter = max(2., 2 * BALL_RADIUS_M * K[0, 0] / max(depth, .1))
            pr = pr.reshape(-1, 2)
            x0 = max(0, int(np.floor(pr[:, 0].min())) - 28)
            y0 = max(0, int(np.floor(pr[:, 1].min())) - 28)
            x1 = min(W, int(np.ceil(pr[:, 0].max())) + 28)
            y1 = min(H, int(np.ceil(pr[:, 1].max())) + 28)
            if (x1 - x0) < 20 or (y1 - y0) < 20:
                continue

            crop = ball_crop(frames, fidx, (x0, y0, x1, y1), ball_input)
            # 1) Super-low-threshold YOLO on tight cone crop
            res = self.ball_model.predict(
                crop, imgsz=320, conf=0.015, classes=self.classes, verbose=False
            )[0]
            new_dets = []
            if res.boxes is not None and len(res.boxes) > 0:
                xywh = res.boxes.xywh.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                for (cx, cy, bw, bh), cf in zip(xywh, confs):
                    if not .32 * diameter <= max(bw, bh) <= 2.8 * diameter:
                        continue
                    if max(bw, bh) > 2.8 * min(bw, bh):
                        continue
                    new_dets.append({
                        "frame": fidx, "t": fidx / fps,
                        "u": float(x0 + cx), "v": float(y0 + cy),
                        "conf": float(cf), "bw": float(bw), "bh": float(bh),
                        "sigma": float(max(1.0, 0.25 * max(bw, bh))),
                        "source": "pass2_yolo",
                    })

            # 2) Temporal 3-frame motion blob inside the tight cone crop
            gray = _aligned_motion(frames, cal.get("frame_motion"), fidx, (x0,y0,x1,y1))
            cnts = []
            if gray is not None:
                _, bw_mask = cv2.threshold(gray, 14, 255, cv2.THRESH_BINARY)
                cnts, _ = cv2.findContours(bw_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts:
                area = cv2.contourArea(c)
                short, long = sorted(cv2.minAreaRect(c)[1])
                if short < 1 or long > 2.2 * short or long > 2.1 * diameter:
                    continue
                if max(3., .08 * diameter**2) <= area <= 2. * diameter**2:
                    M = cv2.moments(c)
                    if M["m00"] > 0:
                        cx, cy = M["m10"] / M["m00"], M["m01"] / M["m00"]
                        new_dets.append({
                            "frame": fidx, "t": fidx / fps,
                            "u": float(x0 + cx), "v": float(y0 + cy),
                            "conf": 0.04, "bw": float(short), "bh": float(long),
                            "sigma": max(2.5, .45 * diameter),
                            "source": "pass2_motion",
                        })

            cur = list(merged_cands.get(fidx, []))
            for nd in new_dets:
                if all(np.hypot(nd["u"] - m["u"], nd["v"] - m["v"]) >
                       np.clip(.55*diameter, 2., 7.) for m in cur):
                    cur.append(nd)
            if cur:
                cur.sort(key=lambda d: ("motion" in d["source"], -d["conf"]))
                merged_cands[fidx] = cur[:8]
        return merged_cands

    def detect_batter_pad_box(
        self,
        frames: list[np.ndarray],
        cal: dict,
        target_frame: int,
    ) -> dict | None:
        """
        Run YOLOv8n-pose on the batter's crease crop around target_frame to locate
        the batter's hip/knee/ankle pad box in full-frame 2D coordinates.
        """
        K, dist = cal["K"], cal["dist"]
        W, H = cal["W"], cal["H"]
        L = float(cal.get("pitch_length_m", DEFAULT_PITCH_LENGTH))
        fidx = int(np.clip(target_frame, 0, len(frames) - 1))
        rv, tv = cal["rvecs"][fidx], cal["tvecs"][fidx]

        x0, y0, x1, y1 = project_box_roi(
            K, dist, rv, tv, W, H,
            x_lim=(-1.4, 1.4), y_lim=(L - 2.6, L + 0.9), z_lim=(0.0, 2.0), pad_px=45
        )
        crop = frames[fidx][y0:y1, x0:x1]
        if crop.size == 0:
            return None

        res = self.pose_model.predict(crop, imgsz=320, conf=0.20, verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0:
            return None

        stump_pr, _ = cv2.projectPoints(np.array([[0.0, L, 0.35]]), rv, tv, K, dist)
        sx, sy = stump_pr.reshape(-1, 2)[0]
        ends = cv2.projectPoints(np.array([[0., L, 0.], [0., L, STUMP_HEIGHT]]), rv, tv, K, dist)[0][:,0]
        wicket_height = np.linalg.norm(ends[0]-ends[1])
        boxes = res.boxes.xyxy.cpu().numpy()
        kpts = res.keypoints.xy.cpu().numpy() if res.keypoints is not None else None

        best_i, best_d = None, float("inf")
        for i, (bx0, by0, bx1, by1) in enumerate(boxes):
            cx, cy = x0 + 0.5 * (bx0 + bx1), y0 + 0.5 * (by0 + by1)
            # Check ground and scale before proximity. A foreground bowler
            # crossing the projected wicket is not a batter pose.
            height = by1-by0
            if (not .85*wicket_height <= height <= 3.8*wicket_height or
                    abs(y0+by1-ends[0,1]) > 1.15*wicket_height or abs(cx-sx) > 2.4*wicket_height):
                continue
            d = float(np.hypot(cx - sx, cy - sy) + .5*abs(y0+by1-ends[0,1]))
            if d < best_d:
                best_d = d
                best_i = i

        if best_i is None:
            return None
        bx0, by0, bx1, by1 = boxes[best_i]
        full_box = [float(x0 + bx0), float(y0 + by0), float(x0 + bx1), float(y0 + by1)]
        pad_box = [
            full_box[0] - 8.0,
            full_box[1] + 0.45 * (full_box[3] - full_box[1]),
            full_box[2] + 8.0,
            full_box[3] + 6.0,
        ]
        kpt_full = scores = None
        if kpts is not None and len(kpts) > best_i:
            kp = kpts[best_i].copy()
            kp[:, 0] += x0
            kp[:, 1] += y0
            kpt_full = kp.tolist()
            if res.keypoints.conf is not None:
                scores = res.keypoints.conf[best_i].cpu().numpy().tolist()

        return {
            "frame": fidx,
            "batter_box": full_box,
            "pad_box": pad_box,
            "keypoints": kpt_full, "keypoint_conf": scores,
        }
