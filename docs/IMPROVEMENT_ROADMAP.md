# CricDRS Improvement Analysis & Roadmap

Technical review of the `drs_core/` pipeline, runners, and recent sample outputs under `output/`, covering ball tracking, trajectory physics, bat/pad impact detection, camera calibration, and prioritized implementation steps.

---

## Baseline Findings from `output/`

- **`new-v2.mp4` and `surat-v2.mp4` calibrate accurately** (`0.71 px` and `0.85 px` median RMSE), yet **both fail during `incoming flight`** with `"No supported elevated-view bounce and incoming trajectory"` (`output/review-hc0fvmk_/results.json`, `output/review-1k4_6kwr/results.json`).
- **`v5.mp4` succeeds, but with weak post-bounce evidence and higher calibration error** (`median_rmse_px: 5.27`, `n_post_inliers: 3`, `impact_source: "trajectory_change"`, `stumps_sigma_z_m: 0.093 m` in `output/review-mo7iv6ll/001-v5/v5_bundle.json`).
- **`new-v1.mp4` hits near-bound lateral swing** (`a_swing_x: +3.16 m/s²` against the `±3.5 m/s²` bound) and high vertical projection uncertainty (`stumps_sigma_z_m: 0.122 m` in `output/review-r200td41/001-new-v1/new-v1_bundle.json`), indicating the swing term is compensating for unmodeled vertical forces, calibration/depth error, or both.
- **`downloads/TrackNet_best.pt` is present but unused**, and passing it to Ultralytics `YOLO()` crashed `run_auto.py` (`output/review-0umz8b4q/results.json`, `output/review-98sperc4/results.json`).

---

## 1. Ball Tracking & Trajectory Association

| Issue in Current Code | Location | Recommended Improvement |
|---|---|---|
| **Single-frame YOLO misses fast, blurred, or tiny balls** | `drs_core/perception.py` (`detect_pass1_topk`, L69–157) | Add a native **TrackNet backend** for `downloads/TrackNet_best.pt` (3-frame temporal heatmap model). Multi-frame heatmaps handle motion-blurred streaks and 3–5 px far-end balls far better than single-frame bounding boxes. Fuse TrackNet peaks and YOLO detections as weighted hypotheses per frame using sub-pixel soft-argmax centroids (reusing `_soft_argmax_2d`). |
| **Hardcoded pixel thresholds break across resolutions & FPS** | `drs_core/physics_drs.py` (L317–328, L565–640) | Replace fixed `7.0 px`, `6.0 px`, `18.0 px`, `36.0 px`, and `static_rad=10.0` gates with **projected ball-diameter / focal-length-normalized** and `dt`-normalized Mahalanobis gates using `ball_diameter_px = 2 * R * f / depth`. |
| **Pass 2 cone uses vacuum physics (no drag)** | `drs_core/perception.py` (`harvest_pass2_postbounce_cone`, L194–200) | Replace `r_b + v*dt + 0.5*g*dt^2` with `integrate_rk4_drag(...)` so the search crop matches `drs_core/temporal_tracking.py` (L25). Also avoid downscaling crops larger than 320 px (`imgsz=320` at L217). |
| **Elevated bounce detector is overly brittle** | `drs_core/elevated.py` (`turns`, L42–73; `anchored_fit`, L114; `fit_elevated`, L135) | (1) `turns()` models post-bounce motion as **linear** (`max(t, 0)`) with no gravity term; add a quadratic term or fit a 2-segment RK4 kink. (2) Relax `min_chain_len=7` and the hardcoded `change[1] > -50 * diameter` threshold for 25–30 fps clips (`new-v2` and `surat-v2` only have 31–47 frames). (3) Relax `abs(tb - dt) > 0.6 / effective_fps` when motion blur introduces ±1-frame timing uncertainty. |
| **Greedy DP chain extraction drops fragmented arcs** | `drs_core/physics_drs.py` (`_extract_candidate_chains`, L283–353) | Upgrade from constant-velocity 2D DP to **quadratic (parabolic) or 3D-aware hypothesis linking** with Hungarian/JPDA assignment or an **IMM (Interacting Multiple Model)** filter supporting separate pre-bounce and post-bounce modes. This bridges 2–3 frame occlusions behind the bowler's arm or batter without switching onto clutter. |
| **Duplicate-frame detector can drop real ball frames** | `drs_core/physics_drs.py` (`compute_true_frame_timing`, L76–105) | Checking global `mean(abs(diff[::8, ::8])) < 0.5` can falsely flag tripod frames where only a 4 px ball moved. Combine **container PTS timestamps** (PyAV/`ffprobe`) with a **high-percentile motion check inside the pitch ROI**, and pass true non-uniform `t_true` timestamps rather than collapsing into a single constant `effective_fps`. |
| **Motion-blur centroid bias** | `drs_core/ball_recovery.py` (`detector_hits`, L120–125) | For elongated streaks (`long > 1.6 * short`), emit an **anisotropic measurement covariance** aligned with the streak axis (tight perpendicular to motion, wide along motion) instead of a scalar isotropic `sigma`. This locks lateral line tightly without letting streak endpoints pull the fit along the path. |

---

## 2. Physics Concepts for Accurate Trajectory Modeling

The current integrator (`drs_core/physics_drs.py`, L113–165) integrates:

$$\frac{d\mathbf{v}}{dt} = \mathbf{g} - k_d \|\mathbf{v}\| \mathbf{v} + [a_{\text{swing},x},\, 0,\, 0]$$

Recommended upgrades, ordered by impact:

1. **Speed-dependent aerodynamic swing (instead of constant `a_swing_x`)**
   - Currently `a_swing_x` is constant along world `X` and set to `0.0` after bounce (`drs_core/physics_drs.py`, L553 & L653).
   - Real aerodynamic side force scales with **$v^2$** and acts **perpendicular** to the velocity vector:
     $$\mathbf{a}_{\text{swing}} = k_{\text{swing}} \|\mathbf{v}\| (\hat{\mathbf{z}} \times \mathbf{v})$$
   - Retain a small regularized lateral term post-bounce so continuing swing/seam drift is modeled.

2. **Magnus force ($\mathbf{a}_M = k_M (\boldsymbol{\omega} \times \mathbf{v})$) — critical for stump height**
   - There is currently **no vertical aerodynamic force**.
   - **Backspin** (fast/medium bowlers) produces vertical lift (flatter carry, higher at stumps).
   - **Topspin** (spinners) produces dip (steeper drop, shorter bounce, higher steep bounce).
   - **Sidespin** produces lateral drift distinct from seam swing.
   - Even when full 3D $\boldsymbol{\omega}$ is underdetermined from a single camera, adding a **weakly regularized vertical lift/dip parameter** (`k_magnus_z * |v| * v_y`) prevents systematic vertical bias at the stumps and keeps `a_swing_x` from absorbing unmodeled lift/dip.

3. **Ball-type and air-density-aware drag ($k_d$) & radius ($R$)**
   - `DEFAULT_KD_LEATHER = 0.0072` (`drs_core/physics_drs.py`, L18) is hardcoded for a sea-level 156 g, 7.2 cm leather ball.
   - Parameterize `ball_type` (`leather`, `white_leather`, `tennis`, `hard_tennis`) with matching mass, radius $R$ (used in bounce plane $z = R$ and LBW umpire's-call margins), and $k_d = \frac{\rho C_d(Re) A}{2m}$. Optionally adjust $\rho$ for altitude/temperature.
   - Account for the smooth Reynolds drag transition ($C_d \approx 0.45\text{–}0.55$ for cricket balls) or let `k_d` vary inside a tight Gaussian prior instead of locking it rigidly.

4. **Spin-coupled bounce mechanics (instead of independent `e_z`, `fric`, `dev_rad`)**
   - Currently `drs_core/physics_drs.py` (L663–671) regularizes `ez ≈ 0.56`, `fric ≈ 0.86`, and `dev_rad ≈ 0` as uncoupled scalars. The strong `dev_rad * 3.5 * reg_scale` prior actively suppresses legitimate spin turn.
   - Upgrade to a **rigid-body oblique impact model** (sliding vs. rolling regimes, e.g., Cross/Nathan model):
     - Outgoing vertical velocity: $v_{1z} = -e_z v_{0z}$ (with mild incidence-angle/speed dependence).
     - Tangential impulse couples friction $\mu$ and surface spin ($\omega_x, \omega_y$) into outgoing forward pace $v_{1y}$ (skidding vs. holding up) and lateral turn $v_{1x}$.
   - Reduce the `dev_rad` regularization when ≥4 post-bounce observations exist so real leg-spin/off-spin turn is preserved.
   - Allow small **pitch-surface unevenness** ($\sigma_{z,\text{pitch}} \approx 5\text{–}10\text{ mm}$) rather than enforcing exact `r_bounce[2] == BALL_RADIUS_M`.

5. **Continuous-time bounce & plane root-finding**
   - Replace the fixed 4 ms RK4 grid + linear interpolation (`find_bounce_rk4`, L168–202) with `scipy.integrate.solve_ivp` event detection (RK45/DOP853) or Brent's method for the bounce and stump-plane crossings. This also yields smooth, accurate Jacobians for covariance propagation.

6. **End-to-end uncertainty propagation (including calibration error)**
   - In `_compute_stump_covariance` (`drs_core/physics_drs.py`, L813–843):
     - Compute `sigma2` from **data residuals only** (excluding prior penalty rows).
     - Remove the arbitrary `1e-3 * I` ridge and hard clipping on `sx`, `sz`, `rho`.
     - Propagate **camera calibration covariance** ($\Sigma_{\text{cal}}$ from `solve_camera` / bundle adjustment) alongside trajectory parameter covariance using central differences, the **Unscented Transform**, or Monte Carlo sampling.

7. **Exact RK4 back-propagation for release speed**
   - Replace the gravity-free approximation `v0_mag * exp(k_d * dy_back)` (`drs_core/physics_drs.py`, L708–710) with backward RK4 integration to the popping crease / release plane.

---

## 3. Accurate Bat & Pad Impact Detection

Current limitations in `drs_core/perception.py`, `drs_core/recovery.py`, and `drs_core/physics_drs.py`:

1. **`pad_box` ignores pose keypoints** — `detect_batter_pad_box` (`drs_core/perception.py`, L318–323) uses the bottom 55% of the full person bounding box (`±8 px` horizontally, `+6 px` vertically) instead of the actual hip/knee/ankle keypoints already computed.
2. **Single-frame pose lookup** — `drs_core/recovery.py` (L101–103) runs pose only once at a guessed frame (`bounce + 0.14 s`).
3. **2D overlap triggers false pad impacts** — `in_pad` (`drs_core/physics_drs.py`, L626–640) truncates on the first frame the 2D ball center enters the 2D rectangle, so a ball passing *in front of* the pads (or striking the bat first) false-triggers `pad_region`.
4. **Integer-frame quantization** — `t_imp_post = t_true[impact_frame] - (t0_abs + tb)` (`drs_core/physics_drs.py`, L694–696) snaps impact to a captured frame. At 25–30 fps, a ~26 m/s post-bounce ball moves **0.85–1.0 m per frame**, introducing up to **±0.4–0.5 m** of longitudinal error that directly shifts impact line and height calls.

### Recommended Architecture

1. **Multi-frame articulated pad & bat geometry**
   - Track batter pose across the entire post-bounce arrival window (`bounce` → `bounce + 0.35 s`).
   - Build separate oriented **front-pad** and **back-pad** capsules/polygons from `(hip → knee → ankle)` keypoints with width scaled by depth and body height.
   - Add a lightweight **cricket bat detector / 2-keypoint bat model** (handle + toe), anchored near the midpoint of the wrists, or track the blade edge via oriented contour/segmentation (e.g., SAM2 for offline review).

2. **Piecewise-flight deflection test (overlap ≠ impact)**
   - Require **kinematic evidence of physical contact**, not 2D rectangle overlap alone.
   - Fit a **two-piece 3D trajectory** (pre-impact RK4 arc + post-impact RK4 arc sharing a continuous sub-frame impact point $\mathbf{r}_{\text{imp}}$ at $t_{\text{imp}} \in [t_k, t_{k+1}]$):
     - Sharp speed/direction discontinuity or high restitution → strong **bat** signature.
     - Soft deflection / deadening in proximity to a shin capsule → **pad** signature.
     - No deflection when crossing the pad polygon → ball passed past/above/in front of the pad (do not truncate).
   - Use **BIC / residual drop** comparing a single unbroken post-bounce arc against a broken two-piece arc to confirm whether an impact occurred.

3. **Sub-frame impact localization**
   - Estimate $t_{\text{imp}}$ continuously by intersecting the fitted post-bounce 3D curve with the **batter's pad depth plane** (obtained by grounding the batter's ankles on $Z = 0$ via camera calibration, similar to `release_cue` in `drs_core/elevated.py`, L254–263) and/or the fitted two-piece kink time.

4. **Optional audio transient fusion (software UltraEdge / Snicko)**
   - Smartphone/broadcast audio (44.1/48 kHz) contains millisecond-scale contact transients invisible at 30 fps:
     - **Bandpass (2–10 kHz) sharp high-frequency spike** → bat edge (even faint edges with negligible visible deflection).
     - **Lower-frequency dull thud** → pad impact.
   - Compensate for **speed-of-sound delay**:
     $$t_{\text{audio}} - t_{\text{video}} \approx \frac{d_{\text{cam} \to \text{batter}}}{343\text{ m/s}}$$
     (~60–90 ms at 20–30 m behind the bowler, using the already calibrated `cam_pos`).

5. **Explicit contact state & confidence**
   - Emit `impact_type` ∈ `{bat, pad, both_uncertain, none}` alongside a confidence score, rather than relying solely on `pad_region`, `trajectory_change`, or `predicted`.

---

## 4. Camera Calibration & Pose Improvements

| Issue in Current Code | Location | Recommended Improvement |
|---|---|---|
| **Radial distortion `k1` hardcoded off** | `drs_core/camera_recovery.py` (L15, L25, L102), `drs_core/creases.py` (L258) | Enable `fit_k1=True` with mild regularization and fit **one shared `k1`** during focal-length locking (especially for wide smartphone/action cameras). Add optional `k1` to `creases._fit`. This directly helps high-RMSE clips like `v5.mp4` (`5.27 px`). |
| **Linear interpolation of Rodrigues `rvecs`** | `drs_core/metrology.py` (L422) | Replace `(1 - alpha) * rvecs[a] + alpha * rvecs[b]` with **SO(3) quaternion SLERP**. Linear blending of axis-angle vectors distorts intermediate frames during pans and tilts. |
| **Stump vs. crease camera-bound mismatch** | `drs_core/metrology.py` (L249) vs. `drs_core/creases.py` (L293) | `solve_camera()` rejects cameras beyond `y = -18 m` or `z = 7.5 m`, while `creases._fit()` permits `-175 m` and `45 m`. Unify these physical bounds so elevated/broadcast stump-only clips calibrate on the first pass. |
| **No joint multi-frame bundle adjustment** | `drs_core/metrology.py` (L345–364) | Replace independent per-frame fits + median `f` relock with a **global multi-frame bundle adjustment** sharing `(f, k1, cx, cy)` across all keyframes. This stabilizes focal length/camera height and produces an exact $\Sigma_{\text{cal}}$ covariance matrix for stump uncertainty propagation. |
| **Fixed centered principal point `(W/2, H/2)`** | `drs_core/metrology.py` (L228), `drs_core/creases.py` (L265) | Reframed/cropped 9:16 clips from wider video often have a shifted principal point. Allow a weakly regularized `(cx, cy)` offset (or flag potential cropping via vanishing-point inconsistency) to prevent systematic height tilt. |
| **Hardcoded center crop for 16:9 inputs** | `drs_core/metrology.py` (`_preprocess`, L160–165) | `crop_w = H * 0.90` centered at `W // 2` cuts off off-center pitches. Run a coarse full-frame pass first to locate the pitch center, then center the high-res crop there. |
| **4-DOF affine motion tracking & integer crease peaks** | `drs_core/metrology.py` (`_frame_motion`, L90), `drs_core/creases.py` (`_cross`, L64) | Replace `estimateAffinePartial2D` with a **RANSAC homography / pure-rotation estimator** (`K^-1 H K`, matching `pan_pose` in `drs_core/pose_tracking.py`, L43). In `creases.py`, use **sub-pixel parabolic/Gaussian ridge fitting** instead of integer `argmax`. |
| **Stumps and creases solved separately** | `drs_core/metrology.py` (`calibrate_video`, L292+) | Fuse **both stumps (vertical height reference) AND crease intersections (2.64 m lateral baseline vs. 0.23 m wicket width — ~11× wider)** in a single joint optimization whenever both are visible. This sharply reduces roll, focal-length, and camera-height ambiguity. |

---

## 5. Prioritized Implementation Roadmap

### Phase 1 — Quick Wins (low effort, immediate accuracy & recall gains)
- [ ] Enable shared `fit_k1=True` in `drs_core/camera_recovery.py` and unify `cam_pos` bounds between `drs_core/metrology.py` and `drs_core/creases.py`.
- [ ] Replace linear `rvecs` interpolation in `drs_core/metrology.py` with quaternion SLERP.
- [ ] Jointly optimize visible **stump keypoints + crease intersections** on the same frame instead of fallback-only creases.
- [ ] Fix `drs_core/elevated.py`: add post-bounce gravity term to `turns()`, soften `min_chain_len` / bounce-turn thresholds, and re-test `new-v2.mp4` and `surat-v2.mp4`.
- [ ] Fix Pass 2 cone in `drs_core/perception.py` to use `integrate_rk4_drag(...)`, remove `imgsz=320` downscaling on larger crops, and normalize pixel gates by projected ball diameter and `dt`.
- [ ] Improve `compute_true_frame_timing` using container PTS timestamps + ROI-localized high-percentile duplicate checks.
- [ ] Guard `run_auto.py` / `TwoPassBallPerception` against accidentally loading non-Ultralytics `TrackNet_best.pt`.

### Phase 2 — High-Impact Tracking & Physics Upgrades
- [ ] Add a native **TrackNet backend** for `downloads/TrackNet_best.pt` and fuse its multi-frame heatmaps with YOLO detections.
- [ ] Emit **anisotropic streak covariances** for motion-blurred ball detections in `drs_core/ball_recovery.py`.
- [ ] Upgrade `drs_core/physics_drs.py` with:
  - Speed-dependent perpendicular swing (`k_swing * |v| * (z_hat × v)`) + small post-bounce lateral term.
  - Regularized vertical Magnus/lift term (`k_magnus_z * |v| * v_y`).
  - Configurable `ball_type` (`leather`, `white_leather`, `tennis`, `hard_tennis`) for mass, radius $R$, and $k_d$.
  - Spin-coupled bounce model with lighter `dev_rad` regularization when ≥4 post-bounce points exist.
  - Continuous-time event root-finding (`solve_ivp` / Brent) and exact backward RK4 release speed propagation.
- [ ] Compute **sub-frame impact time** by intersecting the fitted post-bounce 3D curve with the calibrated batter-foot depth plane.

### Phase 3 — Bat vs. Pad Detection & Production Reliability
- [ ] Multi-frame **articulated pad capsules** from pose keypoints (front/back pad separately) + **bat blade detector/tracker**.
- [ ] **Piecewise 3D trajectory-break test** (BIC / residual comparison) to separate genuine impact from ball-past-pad overlap.
- [ ] **Audio transient fusion** (2–10 kHz onset detector with calibrated speed-of-sound delay compensation) for sub-frame bat-vs-pad timing.
- [ ] **Global multi-frame camera bundle adjustment** propagating $\Sigma_{\text{cal}}$ into the stump probability ellipse, removing ad-hoc ridge/clipping in `_compute_stump_covariance`.
- [ ] Build a **labelled validation harness** tracking bounce error (cm), impact frame/sub-frame error (ms), stump projection error, and hit/miss stability across the sample clip suite.
