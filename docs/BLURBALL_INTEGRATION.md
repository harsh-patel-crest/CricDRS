# Integrating BlurBall into CricDRS

Technical guide for reusing [`blurball`](../../blurball) inside [`CricDRS`](..) to improve ball detection recall, motion-blur localization, and 3D trajectory accuracy.

**Core principle:** graft `blurball`'s **multi-frame, blur-aware detector and heatmap representation** into `CricDRS`'s perception layer, and feed its blur orientation/extent into `CricDRS`'s existing tracker and RK4 physics optimizer. Do **not** replace `CricDRS`'s camera metrology, temporal tracker, or 3D solver with `blurball`'s standalone CLI or greedy tracker.

---

## 1. What to Reuse from `blurball` (and What to Skip)

### Reuse / Adapt

| Component | Source in `blurball` | Why it helps CricDRS |
|---|---|---|
| **Multi-frame SE-HRNet architecture** | `src/models/blurball.py` (plus baselines `HRNet`/WASB, `TrackNetV2`, `ResTrackNetV2`, `MonoTrack`, `DeepBall`, `BallSeg` in `src/models/__init__.py`) | Extends WASB's `HRNet` with Squeeze-and-Excitation (`SEBlock`) inside `BasicBlock`. Takes `frames_in=3` stacked RGB frames (9 channels) and outputs `frames_out=3` full-resolution heatmaps (`512×288` by default in `src/configs/model/blurball.yaml`). Handles faint, tiny (3–6 px), and streaked balls better than single-frame YOLO bounding boxes. |
| **Blur-aware heatmap targets** | `src/utils/heatmap.py` (`gen_line_binary_map`, `gen_line_heatmap`) | Models motion blur as an oriented line segment centered on the ball, which produces cleaner supervision for fast cricket deliveries than point gaussians. |
| **PCA blur postprocessor** | `src/detectors/blurball_postprocessor.py` (`BlurBallPostprocessor`) | Extracts connected components from sigmoid heatmaps and returns **heatmap-weighted sub-pixel `(x, y)`**, **PCA blur orientation `angle`**, **major-axis extent `length`**, and **mass `score`**. |
| **1-step sliding-window inference** | `src/runners/inference.py` (`step=1`) | Generates up to 3 overlapping heatmap predictions per frame across different temporal contexts (`[i-2, i-1, i]`, `[i-1, i, i+1]`, `[i, i+1, i+2]`). |
| **Losses, GT refinement & metrics** | `src/losses/heatmap.py` (`WBCE`, `BinaryFocalLoss`, `QualityFocalLoss`, `ComboLoss`, `DiceLoss`, `MSELoss`), `src/utils/refine_gt.py`, `src/utils/blur_evaluator.py` | Ready-to-use training loss options for extreme foreground/background imbalance, patch-based GT refinement, and blur length/angle evaluation metrics. |

### Do Not Copy As-Is (Domain Gaps & Bugs)

1. **Table-tennis domain gap:** Pretrained `blurball` weights are trained on indoor table tennis (small white/orange ball, fixed camera). Outdoor cricket (red/white/tennis ball, sunlit turf, crowds, panning cameras) requires **fine-tuning on cricket pitch crops**.
2. **Weaker tracker:** `src/trackers/online_blur.py` (`OnlineTrackerBlur`) is a greedy `max_disp=300` nearest-neighbor picker with `xy_pred = None`. Keep `CricDRS`'s `drs_core/temporal_tracking.py`, `drs_core/elevated.py`, and `drs_core/physics_drs.py`.
3. **CUDA-only & `DataParallel` lock-in:** `src/detectors/blurball_detector.py` (L54–57) asserts `device == "cuda"` and wraps the model in `nn.DataParallel`. `CricDRS` needs CPU/CUDA auto-selection without `DataParallel`.
4. **Unbound variable bug:** `BlurBallPostprocessor._detect_blob_concomp` (`src/detectors/blurball_postprocessor.py`, L65–73) leaves `l` and `angle_degrees` unbound when `use_hm_weight=False`.
5. **Sub-pixel precision discarded & disk I/O overhead:** `src/runners/inference.py` (L139–140) casts `(x_pred, y_pred)` to `int(...)` and dumps every frame to PNG files on disk.
6. **Duplicate filtering disabled by default:** `src/utils/preprocess.py` (`process_video`, L14) defaults to `filter=False`, so 25→30 fps pulldown duplicates are not actually removed unless enabled. `CricDRS` already solves this in memory via `compute_true_frame_timing()`.
7. **Landscape full-frame resize:** Hardcoded `512×288` with `s = max(h, w)` wastes resolution on `CricDRS`'s portrait (9:16) smartphone clips and tiny far-end cricket balls.

---

## 2. Integration Architecture in `CricDRS`

```mermaid
flowchart LR
    A["Frames + timing['is_dup']"] --> B["Unique 3-frame ROI stack<br/>(camera-aligned via frame_motion)"]
    B --> C["BlurBallBackend<br/>(step=1 heatmap averaging)"]
    B --> D["YOLO best.pt<br/>(Pass 1 Win A/B + Pass 2 Cone)"]
    C --> E["Float (u, v), conf,<br/>blur_angle_deg, blur_len, axis"]
    D --> F["Box (u, v), conf, bw, bh"]
    E --> G["Candidate Fusion & Dedup<br/>(perception.py)"]
    F --> G
    G --> H["Blur-Direction Gating<br/>(temporal_tracking.py: direction_ok)"]
    H --> I["Anisotropic Blur Residuals<br/>(physics_drs.py & elevated.py)"]
```

### Step 1: Standalone `drs_core/heatmap_detector.py`

Port `BlurBall` (`blurball/src/models/blurball.py`) and a fixed `BlurBallPostprocessor` into a lightweight module inside `CricDRS`:

- **No Hydra / no `DataParallel` / no PNG frame dumps.**
- **Device handling:** auto-select `cuda` if available, else `cpu` (with optional `eval()` + `torch.inference_mode()`).
- **Preserve float sub-pixel centroids `(u, v)`** and always compute PCA `angle` and `length` safely (fixing the `use_hm_weight=False` bug and zero-moment/single-pixel edge cases).
- **Unique frames only:** build each 3-frame input stack strictly from non-duplicate frame indices (`~timing["is_dup"]` from `drs_core/physics_drs.py`, L76–105), since MIMO temporal detectors degrade on duplicated frames.
- **Calibrated, camera-aligned ROI crops:** instead of resizing the full frame, crop `Window A` / `Window B` via `project_box_roi` (and Pass 2 cone crops in `harvest_pass2_postbounce_cone`), and warp `f_{i-1}` and `f_{i+1}` into frame `f_i`'s coordinate frame using `cal["frame_motion"]` (matching `_aligned_motion` in `drs_core/perception.py`, L17–30). This prevents camera pan from masquerading as ball motion and preserves pixel resolution on far-end balls.
- **Overlap heatmap averaging (`step=1`):** for each unique frame `i`, average up to 3 sigmoid heatmaps predicted across sliding windows before running connected-component extraction. This suppresses single-window false positives and stabilizes centroid localization.
- **Multi-model compatibility:** use the same backend interface to also load the unused `downloads/TrackNet_best.pt` referenced in `docs/IMPROVEMENT_ROADMAP.md`, as well as `WASB` (`hrnet`) checkpoints from `blurball`.

#### Target Candidate Schema

Emit dicts directly compatible with `CricDRS`'s pipeline:

```python
{
    "frame": fidx,
    "t": float(timing["t_true"][fidx]),
    "u": float(u),                        # sub-pixel float, never int()
    "v": float(v),
    "conf": float(score_norm),
    "blur_len": float(length),
    "blur_angle_deg": float(angle_deg),
    "axis": [float(np.cos(rad)), float(np.sin(rad))],  # unit vector along streak
    "sigma": float(max(0.8, 0.25 * max(length, 2.0))),
    "source": "blurball",
}
```

### Step 2: Hybrid Fusion with YOLO (`drs_core/perception.py`)

Keep both detectors active across Pass 1 (`detect_pass1_topk`) and Pass 2 (`harvest_pass2_postbounce_cone`):

- **YOLO (`best.pt`)** excels on sharp, slow, large near-camera balls.
- **BlurBall** excels on faint, small (3–6 px far-end), and heavily motion-blurred streaks where bounding boxes drop out.
- Deduplicate detections within `max(4.0, 0.6 * diameter)` px:
  - When **both agree**, boost confidence and tighten `sigma`.
  - When **only BlurBall fires**, keep the candidate to bridge fast mid-flight and post-bounce gaps.
- Only add `"blurball"` to `DETECTOR_SOURCES` in `drs_core/physics_drs.py` (L21) after verifying precision on cricket clips; until then, either treat solo predictions as a lower-trust source (like `"blurball_weak"`) or promote them when confirmed by neighboring YOLO detections.

### Step 3: Blur-Direction Gating (`drs_core/temporal_tracking.py`)

`CricDRS` already supports unoriented streak-direction gating:

- `direction_ok(axis, vector, tolerance=0.72)` (`drs_core/temporal_tracking.py`, L41–44)
- Used inside `rank_tracks()` (L94–99)

Today, only `motion_blobs` and long `detector_hits` populate `p["axis"]`. Populating `axis` from BlurBall's PCA orientation activates blur-direction gating on **every fast frame**, immediately rejecting stray clutter (white shoes, stumps, crowd highlights, bat edges) whose orientation disagrees with the projected 3D flight direction.

### Step 4: Anisotropic Blur Residuals (`drs_core/physics_drs.py` & `drs_core/elevated.py`)

Currently `_fit_pre_subset` (`drs_core/physics_drs.py`, L368–375) and `fit_joint_drs` (L648–654) apply scalar isotropic weighting:

```python
wts = np.sqrt(max(0.15, d["conf"])) / max(0.8, d["sigma"])
```

For a motion-blurred ball, position error is **tight perpendicular to the streak** (line/height) and **wide along the streak** (exposure start/end uncertainty).

When a candidate has `axis` and significant elongation (`blur_len > 2 * sigma_perp`), decompose the 2D reprojection residual $\mathbf{e} = (u_{\text{fit}} - u,\; v_{\text{fit}} - v)$ onto the unit tangent $\mathbf{t} = \text{axis}$ and normal $\mathbf{n} = (-t_y, t_x)$:

$$r_\perp = \frac{\sqrt{\text{conf}}}{\sigma_\perp}\, (\mathbf{e} \cdot \mathbf{n}), \qquad r_\parallel = \frac{\sqrt{\text{conf}}}{\sigma_\parallel}\, (\mathbf{e} \cdot \mathbf{t})$$

- Typical starting values: $\sigma_\perp \approx 1.0\text{–}1.5\text{ px}$ and $\sigma_\parallel \approx \max(1.5,\; 0.25 \times \text{blur\_len})$.
- **Effect:** locks lateral line, swing, and stump-plane accuracy without letting elongated streak endpoints bias depth, bounce time, or speed.
- This also improves existing `recovery_motion` / `recovery_yolo` streaks immediately—even before fine-tuning BlurBall.
- Reuse the same decomposition in `drs_core/elevated.py` (`anchored_fit`) and optionally use `axis` during `turns()`.

### Step 5: Blur-Extent Cues for Bounce & Impact Timing

At 25–30 fps, abrupt discontinuities in `blur_angle_deg` or `blur_len` between consecutive exposures provide an extra cue for sub-frame **bounce** or **bat/pad impact** events:

- Feed abrupt orientation flips into candidate kink scoring in `drs_core/elevated.py` (`turns`, L42–73).
- Pair with kinematic kink checks in `drs_core/physics_drs.py` (L616–645) when checking for post-bounce deflection.
- Optionally, if shutter/exposure time $\tau$ is known or weakly regularized, `blur_len` constrains image-plane speed ($\|\mathbf{v}_{\text{img}}\| \approx \text{blur\_len} / \tau$).

---

## 3. Fine-Tuning BlurBall for Cricket

1. **Extract cricket training crops** using `CricDRS`'s calibrated `Window A` / `Window B` pitch ROIs so the network trains on realistic ball sizes, lighting, turf, and crowd clutter. Cover red leather, white leather, and tennis balls.
2. **Auto-bootstrap `(L, theta)` blur labels** (no manual blur-length annotation needed):
   - From existing `(x, y)` tracks or a fitted `CricDRS` 3D trajectory projected back to pixels, estimate image-plane velocity:
     $$\mathbf{v}_{\text{img}} = \frac{\mathbf{p}_{i+1} - \mathbf{p}_{i-1}}{t_{i+1} - t_{i-1}}$$
   - Derive `theta = atan2(v_y, v_x)` and approximate half-length `L ≈ 0.5 * duty_cycle * ||v_img|| * dt`.
   - Spot-check/refine centroids using `blurball/src/utils/refine_gt.py` or a visual overlay.
3. **Train from pretrained weights:**
   - Start from the published BlurBall table-tennis checkpoint using `blurball/src/configs/train_blur.yaml`.
   - Use `gen_line_heatmap` (`blurball/src/utils/heatmap.py`) with `WBCE` or `ComboLoss` (`blurball/src/losses/heatmap.py`) to handle the tiny ball foreground ratio in `512×288` crops.
   - Track position RMSE, blur length MAE, and angle MAE with `blurball/src/utils/blur_evaluator.py`.

---

## 4. Recommended Implementation Order

1. **Add anisotropic normal/tangent residual weighting** in `drs_core/physics_drs.py` and `drs_core/elevated.py` (immediate improvement for existing `recovery_*` streaks, zero new model dependencies).
2. **Build `drs_core/heatmap_detector.py`** wrapping `BlurBall` + fixed `BlurBallPostprocessor` (CPU/CUDA, in-memory, float sub-pixel, `~timing["is_dup"]`, camera-aligned ROI crops, `step=1` heatmap averaging). Support `TrackNet_best.pt` / `WASB` through the same interface.
3. **Fuse BlurBall candidates with YOLO** inside `drs_core/perception.py` (`detect_pass1_topk` and `harvest_pass2_postbounce_cone`), emitting `axis`, `blur_len`, and `blur_angle_deg` into `temporal_tracking.py`.
4. **Fine-tune BlurBall on cricket pitch crops** using auto-bootstrapped `(L, theta)` labels and benchmark against `CricDRS/samples/` (especially `new-v2.mp4`, `surat-v2.mp4`, `v5.mp4`, and `new-v1.mp4`), tracking pre/post inlier counts, bounce error, reprojection RMSE, and stump uncertainty (`stumps_sigma_x_m`, `stumps_sigma_z_m`).
