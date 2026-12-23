# CricDRS • merged development edition

Use this folder as the single development tree. It combines Astra's camera, detection, fitting and portrait replay with selected Claude checks and visual cues. Both originals remain separate. This is a single-camera prototype for reviewing cricket deliveries. A plausible curve cannot establish a legal delivery, pad contact, bat order or shot intent.

## Start with one file or a folder

Put the trusted model files in the project's `downloads` folder. The automatic runner requires `calibration.tflite` and `best.pt`. Keep `calibrationLarge.tflite` and `yolov8n-pose.pt` there too if available. Supply `--model-dir "D:\models"` to use an existing folder. Use Python with the packages in requirements.txt installed.

From the project directory, run one of these commands.

~~~powershell
python run_auto.py "$HOME\Downloads\new-v2.mp4"
python run_auto.py "$HOME\Downloads\new-v2.mp4" --check
python run_auto.py samples --check
python run_auto.py samples
~~~

The first command runs the delivery and saves supported outputs. The second runs the camera, ball, trajectory and zoom checks without encoding videos. It still performs inference, which can take several minutes per clip on CPU. For a faster camera-only test, use `run_drs_poc.py --calibration-only` as described below. A camera-only pass says nothing about whether the ball can be tracked.

Folder mode examines direct children with MP4, MOV, M4V, AVI, MKV or WebM extensions. Use a folder of short, single-delivery clips with constant frame rates. The full tracker holds each decoded clip in memory. Long match recordings, edits spanning camera cuts, and side-on views are outside the intended use. Use `--pitch-length` in metres for a different pitch and `--batter-hand LHB` for a left-handed batter. Defaults are 20.1168 m and RHB.

Each invocation gets a fresh `output/review-*` directory. The runner writes `results.json` after each clip, with its folder, camera coverage, effective frame rate, DRS status, zoom timing method and any failure advice. If a clip fails, the next one is still processed. A new folder prevents stale replays from being attributed to a failed run.

| Result | Meaning |
|---|---|
| DRS TRACKED or RECOVERED | The trajectory passed the current evidence checks, directly or after recovery. A full replay is available in render mode. |
| DRS ESTIMATED | A 2D path is available for review. There is no LBW call. |
| DRS UNAVAILABLE | The camera or track lacks support. See the stage, reason and advice in the report. |
| Zoom READY | The lens can use a checked bundle or a separately tracked approach. The timing remains an estimate. |
| Zoom APPROXIMATE | Only a partial approach and later batting movement were found. This zoom is for visual review. |
| Zoom UNAVAILABLE | No supported automatic timing or framing. The separate manual controls remain available. |
| ERROR | A setup, decoding, inference or rendering error occurred. Check the reported message. |

Exit codes for `run_auto.py` are 0 for full DRS and zoom on all inputs, 1 for a processing error and 2 for partial or unavailable results or invalid arguments. The other runners retain their own exit codes. Only the DRS bundle with `tracking_status` equal to `available` contains a conditional model call. Neither workflow can establish bat-first or pad-first contact.

### How the automatic checks work

- The detector considers competing orientations of the painted rectangles. Two distinct ends must be ordered correctly, with the farther end narrower. The expected positions of the popping creases follow from their known distance to each wicket, the pitch length and the perspective change in width. Both ends are fitted to a single camera and checked for reprojection error.
- If paint is hard to see, the detector can try other image scales and line widths. It converts the measured pixel centres back to the source resolution before fitting the camera. It can still combine one visible wicket with crease measurements at the opposite end.
- For ambiguous pairs, agreement with at least two nearby independent observations can resolve the choice. Background motion transports the reference points. A tie stays unresolved. A missing frame supplies no new measured corners. The existing camera, temporal and trajectory checks still apply.
- If the full track passes, zoom reuses the saved analysis. Otherwise the zoom runner searches independently. If its normal approach checks fail but the batting end is locked, a wider region below the wicket is checked for a sustained sequence of compact moving objects followed by movement near the batter. This last method can trigger an approximate zoom only. Those points never enter the physics fit.

## Camera alignment replay

Run `python run_auto.py samples/surat-v2.mp4` for normal processing. When the camera calibrates, the runner also saves `<stem>_alignment.mp4`. To inspect alignment without running the ball detector, use the following command.

~~~powershell
python run_drs_poc.py --video samples/surat-v2.mp4 --calibration-only --calibration-replay
~~~

The silent slow-motion overlay shows projected crease corners in teal and projected stumps in gold. It labels directly measured frames, interpolated frames and frames tracked from another measurement. Unsupported frames have no overlay. The alignment replay can be available even if the delivery has insufficient ball observations for DRS.

The return-line detector measures paint thickness across inclined lines and uses the two sides to estimate camera roll. If sparse sampling misses the calibration, automatic recovery checks the intervening frames too. An isolated solution needs a low projection error, strong evidence from both ends and at least two verified frames of background motion. The camera can pan or rotate about a fixed centre. Tracked poses must match both consecutive background motion and the original measured frame. Lost motion, large scale changes and projection mismatches stop propagation. A later measurement can start another segment.

Inspect `keyframes`, `tracked_from`, `valid_pose`, `motion_breaks` and `sparse_calibration` in the calibration JSON. Frame numbers start at zero. A low error on one plane does not verify camera height or ball contact. Use a single continuous behind-the-bowler shot with a stable focal length. Side views, large rolls, moving camera positions, blank backgrounds and zoom changes may still prevent reliable analysis.

## Calibration with hidden wickets

Run these examples from the project folder with your trusted model files in downloads. The input can stay in your Downloads folder.

~~~powershell
$clip = "$HOME\Downloads\new-v1.mp4"
python run_drs_poc.py --video $clip --calibration-only
python run_drs_poc.py --video $clip --landmarks creases --recovery-debug
python run_zoom.py --video $clip --landmarks auto
~~~

The default `--landmarks auto` keeps successful wicket calibration. If it fails, the camera retry can substitute crease markings at either end or both. `--landmarks creases` prefers the painted lines first, falling back to usable wicket points. `--landmarks stumps` disables the crease detector. With `--recovery off` the DRS runner skips its second calibration attempt. For zoom only, these settings control framing at the batter's end. A lone batting crease can guide the lens. DRS needs support at both ends.

For each substituted end the detector looks for two return lines crossing both the popping and bowling creases. It approximates the markings using paint centrelines and assumes standard spacing from [MCC Law 7](https://www.lords.org/getattachment/MCC/All-Laws/2nd-Edition-of-the-2017-code-2019.pdf?lang=en-US#page=14). Use behind-the-bowler footage with little roll, full-width crease markings and a stable zoom. Cropping, lens distortion, nonstandard lines and fast camera changes can invalidate the estimate. Camera fitting assumes a centred principal point and square pixels. A small reprojection error on the pitch plane cannot establish the accuracy of the projected wicket height or contact.

`--calibration-only` saves `<stem>_calibration.json` and exits before ball inference. For crease-based fits a PNG shows the measured corners in cyan and inferred wickets in gold. `--recovery-debug` also saves these camera files during a full analysis. The JSON identifies each keyframe's source at each end. Use only poses flagged valid. A supported pose can be interpolated between keyframes. The images, model weights and calibration outputs are outside this source archive.

## Close and elevated cameras

~~~powershell
python run_drs_poc.py --video "$HOME\Downloads\new-v1.mp4" --camera auto --recovery-debug --width 720
python run_drs_poc.py --video samples/v5.mp4 --camera close --pose-model downloads/yolov8n-pose.pt
~~~

`--camera auto` selects the elevated solver when the median calibrated camera centre is more than 18 m behind the bowler’s wicket and over 4 m high. These are project heuristics. Use `--camera elevated` or `--camera close` to override the selection. The `--landmarks` setting independently controls how the camera is calibrated. A camera override still requires supported camera measurements. The zoom-only command is unchanged.

The close profile uses the original incoming-flight solver. The elevated profile compensates for camera motion and looks for a change in the ball’s velocity, even when its incoming path looks nearly level. It estimates a time between frames and intersects that image ray with the plane one ball radius above the pitch. It uses this estimate to initialize the drag and swing fit. The final bounce must agree within 0.75 effective frames and 0.5 m. The existing observation, continuity, uncertainty and camera gates still apply.

For elevated shots only, the program looks for a trusted yolov8n-pose.pt next to the calibration model unless you supply `--pose-model`. When it can associate a descending wrist and stable ankle with release, the ankle location provides a soft constraint on starting depth. The assumed ankle height is 10 cm, with at least 1 m uncertainty in release depth. This cue never counts as a ball detection. If the checkpoint or cue is absent, the trajectory must pass without it. The ball tracker can search a single missing exposure between detector readings for a compact moving patch. It uses the measured centre only if the surrounding positions still support it.

Inspect `settings.camera_profile`, `recovery.elevated_fit` and the individual sources in `drs.inliers`. The optional pose cue and the estimated turn are modelling assumptions. Model uncertainty is conditional on calibration and those assumptions. The replay cannot identify the first object touched by the ball. A camera cut, missing bounce, inaccurate camera pose or insufficient observations can still cause a rejection.

## Zoom-only delivery replay

Run these commands in PowerShell from this directory. The first command uses automatic timing. The new command is independent of the DRS renderer and saves only the finished MP4. It has no added text, cards, pitch graphics or trajectory. Existing text in the source remains visible.

~~~powershell
$base = "$HOME\Desktop\astra-codebase\CricDRS-portrait-code"
python run_zoom.py --video "$base\samples\v5.mp4"
python run_zoom.py --video "$base\samples\video.mp4" --output output/red-ball.mp4
~~~

The default file is `output/<input-stem>_zoom.mp4`. Use one short, constant-frame-rate delivery per clip, with even dimensions and the camera behind the bowler. Width, height and frame rate stay the same. Outside the magnifier, the picture comes from the same frame at the same playback speed. The original audio follows the same time curve with natural lower pitch in slow motion. Silent clips stay silent.

### Four ways to set timing

| Mode | How it chooses the zoom |
|---|---|
| Automatic | Estimates the batting end from sparse wicket keypoints, follows camera movement, then searches a small crop for a descending ball track. Looks for the approach to the pads or estimates arrival from the last downward movement and local swing motion. |
| Forced | Skips ball detection. Uses the strongest motion around the striker, falling back to the middle of a still clip. Use a manual time when the wrong movement triggers it. |
| Manual | Accepts a zero-based frame number or source time in seconds. Optionally supply a fixed centre in original pixels. |
| Saved analysis | Checks the original video against the bundle and uses the saved impact frame and camera poses. Avoids detector inference. |

~~~powershell
python run_zoom.py --video "$base\samples\v5.mp4" --force-zoom --output output/forced.mp4
python run_zoom.py --video "$base\samples\v5.mp4" --impact-frame 59 --zoom-factor 2.5 --slow-speed 0.2 --output output/manual.mp4
python run_zoom.py --video "$base\samples\video.mp4" --impact-time 2.58 --center 341 357 --output output/fixed.mp4
python run_zoom.py --video "$base\samples\v1.mp4" --bundle samples/videoplayback-2.json --output output/landscape.mp4
~~~

**Models.** Install `python -m pip install -r requirements.txt` for automatic mode. Place trusted calibration.tflite and best.pt in a models or downloads directory inside the project or beside the samples folder. Optionally add yolov8n-pose.pt to refine the framing with hip, knee and ankle locations. You can specify a folder with `--model-dir` or pass individual `--cal-model`, `--ball-model` and `--pose-model` paths. The model search also checks the working directory, the input directory and the project parent for these subdirectories. Only use trusted local model folders. For a model-free run use a matching bundle, or manual time with `--center X Y` and `requirements-render.txt`. The executable uses FFmpeg on PATH or the imageio-ffmpeg binary.

**Visual controls.** The 2× circular magnifier occupies 90% of the shorter side. Use `--zoom-factor` above 1 through 4 and `--diameter` from 0.1 to 1. The default source window starts 0.58 seconds before and ends up to 0.56 seconds after the target. Use `--before` and `--after` in source seconds. The end can shorten on a pan. The lens ramps over 0.15 seconds of output time with a thin white rim. Set `--fade 0` for instant switching. The minimum speed defaults to 0.2× and can be changed with `--slow-speed` from 0.1 to 1. At 1, playback duration is unchanged. Use `--mute` for silent output.

**Limits.** Only captured frames are shown. Slow footage can look stepped at low input frame rates. The zoom time is a visual cue, never proof of contact. An ambiguous approach in automatic mode exits 2. Choose a forced or manual run to override timing. A failed run keeps any older output with the same name. On a successful run the new file replaces it.


## Full DRS replay on this PC

Use PowerShell from the extracted CricDRS directory. Python 3.14.10 with the dependencies already installed was used for testing. The model files and source videos stay outside this package.

~~~powershell
python -B -m unittest discover -v
$base = "$HOME\Desktop\astra-codebase\CricDRS-portrait-code"
$models = "$base\downloads"
python run_drs_poc.py --video "$base\samples\v5.mp4" --cal-model "$models\calibration.tflite" --ball-model "$models\best.pt" --pose-model "$models\yolov8n-pose.pt" --frame-range 22:61 --out-dir output --width 720 --extras
~~~

The frame range is inclusive and specific to the v5 test. Omit it for a different short clip. Record from behind the bowler with both wickets visible. The runner loads the whole clip into memory. Use trusted model files. The default batter is right-handed and the default pitch is 20.1168 m. Use `--batter-hand LHB` and `--pitch-length` when needed. Without an explicit ball checkpoint the upstream detector may download one. The optional pose model supplies a rough lower-body region. It cannot confirm pad contact. The camera solver looks for calibrationLarge.tflite beside the main model if poses fail.

For a fresh environment, install `python -m pip install -r requirements.txt`. For saved replays and unit tests only, use `python -m pip install -r requirements-render.txt`.

## Post-bounce recovery

From this folder with trusted calibration.tflite and best.pt under downloads, run

~~~powershell
python run_drs_poc.py --video samples/v5.mp4 --recovery-debug
python run_drs_poc.py --video samples/v5.mp4 --recovery aggressive --allow-estimated --recovery-debug --prefix review
python run_drs_poc.py --video samples/v5.mp4 --recovery off --prefix baseline
~~~

Substitute your own delivery path. Use the same models and range across comparisons. The supplied ZIP excludes weights and footage. The default is `--recovery auto`. It leaves successful fits alone. `off` disables all extra attempts. `aggressive` retries camera calibration at every frame on failure, samples additional deflection angles, extends the search limit from 0.45 to 0.60 s and considers up to seven candidate tracks. It can be considerably slower. Both retry modes use the same final evidence checks.

| JSON tracking_result | What to use |
|---|---|
| TRACKED | Original analysis passed. Read the fulltrack replay with the limitations below. |
| RECOVERED | The first attempt failed. Inspect the initial failure, camera repairs, search boxes and selected frames in recovery. The same validation checks passed after a retry. |
| ESTIMATED | Only with `--allow-estimated`. The separate estimated MP4 shows a 2D trail with no verdict or measured contact. Teal connects detector positions, gold dots are optional short predictions. No DRS object is emitted. |
| UNAVAILABLE | No validated track or permitted estimate. The program writes a reason and exits 2. |

Only TRACKED and RECOVERED set tracking_status to available. When consuming output automatically, check this field even after exit 0. A previous run's video can remain on disk. The separate recovery_debug MP4, enabled by `--recovery-debug`, shows slow source frames with search rectangles and candidate centres. The colours identify the processing stage. A candidate circle alone is insufficient evidence of a ball. Review individual points in the JSON using zero-based source frame indices. The visual zoom-only command is independent.

Recovery searches original frames at 1× through 4×, skipping scales that exceed 1024 pixels on the long side of the crop. It maps detections back to source pixels and combines overlapping detections. The motion check aligns neighbouring frames using background optical flow. White and red streaks must agree with the direction of travel. Forward and backward Kalman checks reject inconsistent positions. The fit uses raw observations, at most one per exposure. If the initial projection leaves fewer than three search frames, it can retry a nearer release hypothesis. The joint fit re-estimates the parameters.

Camera retries use wicket keypoints, the optional sibling calibrationLarge.tflite and optical flow. A short interior gap can be bridged only when both endpoints and reprojected landmarks agree. The ball cannot establish camera position. Keep both sets of wickets visible, avoid camera cuts, and use original footage with a short exposure where possible. Digital magnification cannot restore pixels lost to motion blur or occlusion. The project does not infer bat versus pad contact.

## Rerender without inference

~~~powershell
python render_replay.py --video "$base\samples\v5.mp4" --bundle output/v5_bundle.json --output output/v5_again.mp4 --width 720
.\render_samples.ps1 -VideoDir "$HOME\Downloads" -OutputDir ".\output" -Width 720
~~~

The helper reads the original video names in the two sample JSON files. The reviewed examples retain their historical model calls and have different evidence from an automatic run. Only those exact bundled records qualify for the demo exemption. New bundles bind the source video by SHA-256. Older automatic JSON without a source hash still needs matching frame rate, dimensions, poses and credible observations. An old Claude summary without poses cannot be re-encoded alone.

## Reading the full DRS output

- The replay is a silent H.264 MP4, 30 fps, 13 seconds. Choose a width divisible by 18, at least 180. The default is 1080.
- Red shows fitted flight, a white ring marks inferred impact, and gold shows extrapolation towards the wicket plane. Virtual views use a dimmed still from the original clip.
- The model call assumes a legal delivery, pad first and a genuine shot attempt. The simplified margins and covariance are experimental. A displayed call is conditional. Check the source footage.
- In the JSON, `impact_source` is `pad_region`, `trajectory_change` or `predicted`. None independently confirms contact. `post_bounce_tracked` concerns the observed flight, not the contact event.
- An unavailable track writes a JSON reason and exits 2. Previous MP4s with the same prefix may remain. Require process success and an available bundle before publishing. Use unique prefixes for separate attempts.
- Optional `--filter-static` and `--trim-tail` apply Claude's image-motion and trajectory-tail filters. They may remove faint or fast-changing tracks. They were off in the automatic comparison.
- `--extras` writes diagnostics and an HTML viewer. The latter loads Three.js from a CDN.

## Development map

The runner connects metrology, perception, physics, and portrait rendering. Shared evidence checks are in drs_core/gating.py and physics_drs.tracking_issues. Source checks are in drs_core/bundle.py. Keep the renderer independent of detector imports. Run the test suite after edits and validate contact timing against labelled videos before treating the model call as a decision.
