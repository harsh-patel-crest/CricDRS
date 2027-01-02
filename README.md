# CricDRS • merged development edition

Use this folder as the single development tree. It combines Astra's camera, detection, fitting and replay with selected Claude checks and visual cues. Both originals remain separate. This is a single-camera prototype for reviewing cricket deliveries. A plausible curve cannot establish a legal delivery, pad contact, bat order or shot intent.

Replay videos follow the decoded clip's aspect ratio, rounded to even pixel dimensions.
For Wide, Fulltrack/LBW, estimated 3D, No Ball, Run Out and Ball Tracking, `--width`
sets the short edge. At 720, a 16:9 clip exports at 1280 × 720, a 9:16 clip at
720 × 1280 and a 4:3 clip at 960 × 720. Zoom retains the source resolution.
Wide and Fulltrack start with the full frame. Close-ups still focus on the evidence.
The 3D side view focuses on the striker's wicket and scales with the bounce distance.
To include both wickets, add `--full-pitch` when re-encoding with `render_replay.py`.
No Ball and Caught Behind place their synchronized views side by side in landscape
and stack them in portrait. These layout choices affect rendering only.

## FastAPI server

Run these commands in the project folder using the Python environment for the pipeline. For the GPU setup below, replace `python` with `.\.venv-gpu\Scripts\python.exe`.

~~~powershell
python -m pip install -r requirements-api.txt
python -m uvicorn api:app --host 127.0.0.1 --port 8000 --workers 1
~~~

Open [interactive API docs](http://127.0.0.1:8000/docs) to upload a clip, or use the following in a second PowerShell window. This example runs LBW, Wide, Bowled and zoom checks without rendering MP4s. Remove `&check=true` to render supported replays.

~~~powershell
$base = "http://127.0.0.1:8000"
Invoke-RestMethod "$base/health"
$job = curl.exe -fsS -F "video=@samples/match-v4.mp4" "$base/jobs?review=auto&check=true&batter_hand=RHB" | ConvertFrom-Json
do {
    Start-Sleep -Seconds 2
    $job = Invoke-RestMethod "$base$($job.status_url)"
    $job.status
} while ($job.status -in "queued", "running")
$job.error
$job.result | ConvertTo-Json -Depth 12
foreach ($file in $job.artifacts.PSObject.Properties) {
    Invoke-WebRequest "$base$($file.Value)" -OutFile $file.Name
}
~~~

To try a side-on run-out review, use this upload and the same polling loop.

~~~powershell
$job = curl.exe -fsS -F "video=@samples/runout-v1.mp4" "$base/jobs?review=runout" | ConvertFrom-Json
~~~

| Request | Response |
|---|---|
| `GET /health` | Server availability, configured device, missing required checkpoint filenames and queue usage. This does not run inference. |
| `POST /jobs` | Multipart field `video` with one delivery. Returns HTTP 202 with `job_id`, `status_url` and a matching `Location` header. |
| `GET /jobs/{job_id}` | Poll until `completed` or `failed`. Inspect `error`, `result` and the `artifacts` filename-to-URL map. |
| `GET /jobs/{job_id}/artifacts/{filename}` | Download a listed JSON bundle, PNG image or MP4 replay. |

Pass review settings in the query string using underscores. The default is `review=lbw`. Other modes are `ball`, `auto`, `wide`, `bowled`, `runout` and `noball`. Use zero-based frame numbers. Repeat a parameter for each coordinate, for example `?review=runout&break_frame=83&crease_point=1269&crease_point=722`. Only supply a reviewed fact such as `runout_decision` if independently established. A completed job can still have unavailable tracking or a withheld call. Read `result.lbw`, `result.reviews`, `result.drs` and `result.zoom` as applicable.

Use short MP4, MOV, M4V, AVI, MKV or WebM files up to 128 MiB. The worker decodes the clip one frame at a time to enforce a 2 GiB limit on total frame data before analysis. The API returns 413 for oversized uploads, 415 for unsupported extensions, 422 for invalid options and 503 for missing required models or a full queue. Decoding and processing errors appear on the job after submission.

Use **one Uvicorn worker** for this local service. It accepts up to five active jobs and processes them one at a time. The queue is in memory. Resubmit interrupted jobs after a crash. Finished reports and artifacts persist in `output/api/<job_id>` until you remove the directory. The worker deletes its uploaded copy after processing. Set `DRS_OUTPUT_DIR`, `DRS_MODEL_DIR` (default `downloads`) and `DRS_DEVICE` (`auto`, `cpu`, `cuda:0`) before startup to override defaults. The server has no authentication. Keep it on localhost with trusted clips. For shared deployment, add access control, request body limits before multipart parsing, and isolated processing with resource limits.

### Ball model selection

Existing uploads use the small 3-frame model automatically. The server selects the local checkpoint from `ball_input`. Client-supplied `ball_model` paths are rejected. Check `GET /health` for the default checkpoint, input mode and files missing for LBW.

| API query | CLI option | Checkpoint |
|---|---|---|
| Omit or use `ball_input=3frame` | Omit or use `--ball-input 3frame` | `new-models/cricket-ball-yolo26s-p2-3frame.pt` |
| `ball_input=rgb` | `--ball-input rgb` | `downloads/best.pt` |

`DRS_MODEL_DIR` sets the API folder for calibration, pose and legacy RGB weights. The default temporal checkpoint is relative to the project root. A missing required checkpoint returns HTTP 503. There is no automatic switch to RGB.

~~~powershell
curl.exe -fsS -F "video=@samples/match-v4.mp4" "$base/jobs?review=lbw&batter_hand=RHB"
curl.exe -fsS -F "video=@samples/match-v4.mp4" "$base/jobs?review=ball&ball_input=rgb"
~~~

## Windows GPU setup

Install 64-bit Python 3.12. From the project folder in PowerShell, run the following once with internet access.

~~~powershell
.\setup_gpu.cmd
~~~

The script creates `.venv-gpu`, installs PyTorch 2.9.1 and torchvision 0.24.1 for CUDA 12.6, and runs both local YOLO models on GPU 0. Look for `GPU checks passed`. Use the environment's Python executable for each run.

~~~powershell
.\.venv-gpu\Scripts\python.exe run_auto.py "D:\videos\delivery.mp4" --device cuda:0 --project-estimated
~~~

The three analysis runners accept `--device auto` (default), `--device cuda:0` or `--device cpu`. Automatic selection prefers CUDA and retries a failed CUDA inference on CPU. Explicit CUDA mode requires GPU inference. The console prints the actual YOLO device on first use. The saved analysis bundle includes `recovery.inference` with the requested device, model devices, GPU name when available and any fallback reason.

GPU inference covers ball detection, recovery crops, pose and automatic zoom detection. Calibration, trajectory fitting, LBW review and video encoding use the CPU. Replaying a saved bundle or using manual zoom coordinates can skip YOLO entirely.

## Ball tracking only

Use a short, continuous clip of one delivery and the selected ball model. This mode runs full-frame detection and follows the strongest consistent moving track in 2D. It skips camera calibration, pose models, 3D fitting, umpiring decisions and zoom.

~~~powershell
python run_auto.py samples/match-v4.mp4 --ball-only
python run_auto.py samples --ball-only --check
python run_drs_poc.py --video samples/match-v4.mp4 --ball-only --ball-input rgb
~~~

Both runners also accept `--review ball`. Open `output/review-*/001-match-v4/match-v4_ball.mp4` for the first example. The silent replay keeps the video frame rate. A gold ring marks the current ball and a mint trail shows recent positions. Gaps stay unconnected. Camera movement and small or blurred balls can disrupt tracking.

The `*_ball_bundle.json` file lists `points` with zero-based frame numbers, source-pixel centres (`u`, `v`), box dimensions (`bw`, `bh`) and confidence (`conf`). Use `--check` for JSON only. Exit codes are 0 for a track, 1 for a processing error and 2 for unavailable tracking or invalid arguments. An unavailable track produces no replay.

For the API, use the polling loop above with this upload. Check `result.reviews.ball.status` for `tracked` or `unavailable`. Only the selected ball checkpoint is required even if `/health` lists a missing calibration model for the default LBW review.

~~~powershell
$job = curl.exe -fsS -F "video=@samples/match-v4.mp4" "$base/jobs?review=ball" | ConvertFrom-Json
~~~

## Start with one file or a folder

The default LBW review uses the bundled small 3-frame checkpoint and `downloads/calibration.tflite`. Keep `calibrationLarge.tflite` and `yolov8n-pose.pt` in `downloads` too if available. Use `--model-dir` for an alternate calibration, pose and RGB folder, or pass trusted local files with `--cal-model` and `--ball-model`. Install the packages in requirements.txt.

From the project directory, run one of these commands.

~~~powershell
python run_auto.py "$HOME\Downloads\new-v2.mp4"
python run_auto.py "$HOME\Downloads\new-v2.mp4" --check
python run_auto.py samples --check
python run_auto.py samples
~~~

The first command runs the delivery and saves supported outputs. The second runs the camera, ball, trajectory and zoom checks without encoding videos. It still performs inference, which can take several minutes per clip on CPU. For a faster camera-only test, use `run_drs_poc.py --calibration-only` as described below. A camera-only pass says nothing about whether the ball can be tracked.

To pass your own video or folder, give its path as the first argument. To store results somewhere else, add `--out-dir "D:\reviews"`; each run still creates a new `review-*` folder inside it. To process only the first ten sorted clips in a folder, add `--limit 10`. For example:

~~~powershell
python run_auto.py "D:\videos\my-delivery.mp4" --out-dir "D:\reviews" --ball-model "D:\models\custom-best.pt"
python run_auto.py "D:\videos\match-clips" --limit 10 --out-dir "D:\reviews" --check
~~~

The default detector receives previous, current and next grayscale frames stacked in B, G, R order. `run_auto.py` forwards the selected checkpoint and input mode to both DRS and zoom. The same options work on `run_drs_poc.py`, `run_zoom.py` and the separate `run_caught_behind.py` tool. For custom CLI weights, filenames ending in `-3frame.pt` select temporal input. Other filenames default to RGB for compatibility. Specify `--ball-input 3frame` for a renamed temporal checkpoint. Conflicting input modes for `best.pt` or `*-3frame.pt` are rejected.

~~~powershell
python run_auto.py samples --limit 10 --ball-model "new-models\cricket-ball-yolo26s-p2-3frame.pt" --ball-input 3frame
python run_auto.py samples/match-v4.mp4 --ball-only --ball-model "new-models\cricket-ball-yolo26s-p2-3frame.pt" --ball-input 3frame
~~~

Folder mode examines direct children with MP4, MOV, M4V, AVI, MKV or WebM extensions. Use a folder of short, single-delivery clips with constant frame rates. The full tracker holds each decoded clip in memory. Long match recordings, edits spanning camera cuts, and side-on views are outside the intended use. Use `--pitch-length` in metres for a different pitch and `--batter-hand LHB` for a left-handed batter. The default pitch length is 20.1168 m. Supply the batter hand explicitly for line decisions.

Each invocation gets a fresh `output/review-*` directory. The runner writes `results.json` after each clip, with its folder, camera coverage, effective frame rate, DRS status, zoom timing method and any failure advice. If a clip fails, the next one is still processed. A new folder prevents stale replays from being attributed to a failed run.

If the estimated bounce-length uncertainty exceeds 2.5 m, the automatic pipeline skips the estimated 3D video and records the reason in `estimated_3d_skipped`. The 2D overlay remains available.

After the first ball detection pass, a normal review also saves `<video>_overlay.mp4` and prints its path. Open this slow 2D replay even when DRS is unavailable. Teal marks show the independent visual track and a white ring marks a possible bounce. If no independent track is found, the replay uses fitted observations where available. Gold rings mark unverified candidates on frames without a selected observation. Gold segments distinguish interpolation or replay estimates from observations. Unsupported gaps remain open. The overlay cannot establish impact or an LBW decision. Runs with `--check` and clips that fail before ball detection do not produce it.

| Result | Meaning |
|---|---|
| DRS TRACKED or RECOVERED | The trajectory passed the current evidence checks, directly or after recovery. A full replay is available in render mode. |
| DRS ESTIMATED | A measured 2D trail or constrained 3D review is available without an LBW call. |
| DRS UNAVAILABLE | The camera or track lacks support. See the stage, reason and advice in the report. |
| Zoom READY | The lens can use a checked bundle or a separately tracked approach. The timing remains an estimate. |
| Zoom APPROXIMATE | Only a partial approach and later batting movement were found. This zoom is for visual review. |
| Zoom UNAVAILABLE | No supported automatic timing or framing. The separate manual controls remain available. |
| ERROR | A setup, decoding, inference or rendering error occurred. Check the reported message. |

Exit codes for `run_auto.py` are 0 for full DRS and zoom on all inputs, 1 for a processing error and 2 for partial or unavailable results or invalid arguments. The other runners retain their own exit codes. An available track can still have a withheld LBW decision. Read `lbw.status`, `lbw.decision` and `lbw.reasons` independently of tracking success.

### Automatic front-foot review

Use a short continuous shot of one delivery. For the main umpire view, film from behind the bowler with both wickets and the full delivery stride visible. Keep the bowler's arms and shoes clear of the near stumps, captions and watermarks. Supply the actual wicket-to-wicket length in metres with `--pitch-length` (default 20.1168). A fixed side-on or moderately oblique view with a visible painted crease is also supported.

~~~powershell
python run_auto.py test-fulltrack-video-clips/original-clips/SavedVideo_1798462990525.mp4 --review noball --pitch-length 20.1168
python run_auto.py samples/frontfoot-noball-v1.mp4 --review noball
python run_auto.py samples/frontfoot-ball-v2.mp4 --review noball --check
python run_auto.py samples/frontfoot-noball-v3.mp4 --review noball
curl.exe -fsS -F "video=@samples/frontfoot-noball-v1.mp4" "http://127.0.0.1:8000/jobs?review=noball"
~~~

This mode requires `downloads/yolov8n-pose.pt`. Keep `calibration.tflite` alongside it for rear-view identification and projection. The review works independently of ball tracking for tennis and leather balls. No manual coordinates, landing frame or delivery verdict are needed. The existing `auto` mode is unchanged.

Inspect `reviews.noball` in the JSON bundle or `result.reviews.noball` on a completed API job. The first landing candidate and its next distinct picture are reported in `landing_window`, using zero-based source frames. Repeated exposures in slow-motion video may be skipped. `--check` or `check=true` skips the seven-second MP4 and PNG freeze.

The detector can also locate the delivery stride from the bowling wrist's overhead arc and the trailing leg lifting into follow-through. `stride.window` gives the search interval in source frames. `stride.candidate_frame` is the timing estimate from the ankle transition or the wrist arc. It may differ from the measured shoe contact frame. A `replay.kind` of `stride` means only this interval was identified. The preview shows **CONTACT UNCONFIRMED** and leaves `frame` and `decision` null. `replay.freeze_frame` identifies the picture shown. A `landing` replay uses the shoe review's candidate and can still be inconclusive.

| Status | Meaning |
|---|---|
| estimated | Both sampled frames support NO BALL or FAIR FRONT FOOT. This is a provisional overstep estimate only. |
| withheld | A candidate exists but the shoe, line or margin is uncertain. Decision is null. |
| unavailable | No landing could be measured. A stride preview may still be available. Decision is null. |

Exit code 0 indicates an estimate, 2 an inconclusive review and 1 a processing error.

The main view uses the existing stump model and camera tracker to project the back edge of the popping crease 1.2192 m down the pitch from the near stumps. Two nearby reliable camera fits are required. An incorrect pitch length or nonstandard crease placement can bias the result.

| Crease source | Evidence |
|---|---|
| `projected` | The camera model supplies the back edge without clear paint. |
| `paint_confirmed` | The measured back edge agrees with the projection within its tolerance. |
| `paint_tracked` | A narrow stripe spans both sides of the wicket and has a consistent slope and offset in at least three distinct pictures, including the review pair. A correction may cover up to 12% of the projected gap from wicket to crease. The ground margin still includes both possible edges. |

The replay labels the line source. A local paint measurement that conflicts with calibration and lacks a supported correction blocks the decision. The line's `residual_px` measures the back-edge offset near the foot. `support_frames` counts the pictures supporting a tracked fit.

When the arm is foreshortened, the detector can combine elbow motion, wrist position and weight transfer to locate a stride (`stride.cue = elbow_wrist_arc`). For a bowler entering at the edge of the image, it can follow a bright sole patch through descent and three steady pictures before a full-body pose is available (`sole_descent`). Both are preview cues only. If the ankles overlap during the stride, a later visible stop can be too late to identify first contact.

The overhead wrist and subsequent trailing-leg lift identify a likely bowling arm and opposite front foot. `foot_trace` records left and right ankle coordinates and pose confidence. The detector looks for a connected lower shoe edge, including coloured footwear. When the single picture is ambiguous it can compare the ankle area with two earlier views of the pitch aligned by the camera model. A component already present at the same screen coordinates before the stride can be a watermark and is rejected.

The main-camera review reports how it selected the landing in `plant_method`. The [front-foot dataset](datasets/frontfoot/README.md) documents the visual labels and export command.

| Method | Evidence |
|---|---|
| `ankle_stop` | Ankle deceleration near release, refined backwards to the first visible stationary heel. A stable shoe boundary needs corroboration from ankle braking or a third stable picture. |
| `stationary_sole` | When the ankle sequence is ambiguous or the bowler crouches, the review looks for a wrist arc, a lifting trailing foot and a visible heel descending into three consecutive stable pictures. An earlier ambiguous stop limits the search. |

`heel_contact.ankle_speed_px_per_frame` reports camera-compensated speeds approaching and leaving the candidate, accounting for held frames. On sufficiently wide shoe masks, `sole_end_motion_px` measures vertical motion at the left and right ends of the lower silhouette. This can detect a rotating forefoot even when the heel appears stationary. A rear view can hide the toe, in which case this measurement may be absent.

For a visible shoe pair, `heel_contact` reports camera-compensated motion, the preceding drop when available, and whether a third picture supports the estimate. This timing can miss first contact. Even a stationary shoe can have a raised heel, so `heel_height_resolved` remains false.

For a stable main-camera measurement, `margin_range_cm` combines both frames. Positive values mean behind the back edge and negative values mean over. The camera rays are intersected with the pitch and a possible raised heel up to 16 cm, allowing for camera and shoe-boundary error. This height is an assumption. The range is a heuristic estimate and can be wide on low cameras. A range touching or crossing zero is inconclusive. The side view uses image pixels only, with local paint detection and pan compensation. Validate against independently labelled deliveries before match use.

This check covers only the popping-crease component of [Law 21.5](https://www.lords.org/mcc/the-laws/no-ball). It does not certify a legal delivery, assess bowling side or back foot, or override other reviews. Existing reviewed `--delivery no-ball` handling remains available in those modes.

### Run-out review

Use `--review runout` for a short, continuous side-on shot of one end. Keep the
wicket, crease, bat and runner's feet visible before and after the break.
This mode runs independently of LBW and Zoom. Install `requirements.txt` and
use local `calibration.tflite` and the selected ball checkpoint. The existing `--review auto`
continues to handle behind-bowler deliveries.

~~~powershell
python run_auto.py samples/runout-v1.mp4 --review runout
python run_auto.py samples/runout-v1.mp4 --review runout --wicket-mode bails
python run_auto.py samples/runout-v2.mp4 --review runout --wicket-mode contact
python run_auto.py samples/runout-v3.mp4 --review runout
~~~

Use `--wicket-mode auto` (default) for all three cues. Use `bails` for visible
separation, `led` for flash timing or `contact` for first visible ball contact
with a plastic wicket without bails. The API accepts the same values as `wicket_mode`.

OpenCV matches uprights across four distinct pictures, compensating for
camera motion when background features support it. The existing TFLite
model retries missed detections on crops scaled to the wicket height.
If it misses the impact, the same wicket must be detected in two earlier
pictures and reacquired in the next distinct picture at the predicted location.
Crops affect inference only. The replay retains the full frame.

A separating bail needs a changed seat and an increasing gap. A sustained
red or pink flash with nearby separation selects the flash frame. For plastic
stumps, the ball detector must show the ball outside then overlapping the
shaft, followed by the tops spreading apart. This is a local timing convention.
Without TFLite weights, only manual or appearance-based replay timing is
available. Inspect `reviews.runout.evidence` for model points, tracked boxes,
camera motion, recovery status and cue timing.

The 13-second silent replay shows the full source picture throughout. It starts
with four seconds of slow motion, steps forward and backward for seven seconds
around the wicket event, then holds the selected frame for two seconds with
an OUT, NOT OUT or INCONCLUSIVE badge. The PNG stays free of added graphics.
The replay and freeze image preserve the source aspect ratio. With the default
`--width 720`, a 9:16 clip exports at 720 × 1280 and a 16:9 clip at 1280 × 720.
The JSON records zero-based source frames and playback times. Frame stepping
skips repeated pictures and uses only the original exposures.

Automatic timing works best with a clear background above the bails. A hidden,
very small or sideways-falling bail may leave too little visible separation.
An automatic call is marked `estimated`. It compares a moving, bright bat toe
with the estimated wicket-side edge of the paint and uses a dark band under
the bat as an approximate ground cue. It assumes a leading held bat. Check
the original frames for body position, earlier grounding and a fair break.
If the evidence is insufficient, the decision stays null. See the
[run-out model roadmap](docs/RUNOUT_IMPROVEMENTS.md) for limits and next steps.

For a fixed camera, supply `--wicket-box X Y W H` around the shafts to scan
that area automatically. Use `--break-frame` for manual timing. With that
option the box specifies the wicket at the selected frame. The box and
optional `--crease-point X Y` use original pixels from the top left. To record
manual coordinates in the sample's review data, run

~~~powershell
python run_auto.py samples/runout-v1.mp4 --review runout --break-frame 83 --wicket-box 814 496 22 226 --crease-point 1269 722
~~~

After review, append `--runout-decision out` or `--runout-decision not-out`
to a command with `--break-frame`. These overrides apply to one clip only.
The lower-level runner accepts the same flags with `--video`.

Outputs are `<clip>_runout_replay.mp4`, `<clip>_runout_freeze.png` and
`<clip>_runout_bundle.json`. Read `reviews.runout` in the bundle or the
clip's entry in `results.json`. Use `--check` for JSON only. Exit 0 indicates
a selected review frame (candidate, estimated or reviewed), 2 means no unique event
was found, and 1 indicates a processing error.

### Wide Ball and Bowled reviews

Existing commands default to `--review lbw`. Use `--review auto` to add both reviews, or `--review wide` or `--review bowled` to add just one. Both analysis runners accept these flags. They keep the existing LBW calculation, replay, zoom and exit codes. Use a short, continuous delivery filmed behind the bowler. Include the striker's crease, wicket and several frames after the ball passes. The 20.1168 m default remains in effect. Set `--pitch-length` for a measured shorter pitch, including box cricket.

~~~powershell
python run_auto.py samples/match-v4.mp4 --review auto --batter-hand RHB
python run_auto.py samples --review auto --check
~~~

The bundle and each clip in `results.json` gain three fields. `delivery_evidence` contains the fitted crease crossing, detector bracket, contact cues, projected wicket intersection and observed stump motion. Frame numbers are zero-based and times use the physical capture clock. `review_inputs` records the supplied facts. `reviews.wide` and `reviews.bowled` contain the status, nullable decision, reasons and optional still image path. Read the original `lbw` separately. `--check` skips image and video generation.

| Status | Meaning |
|---|---|
| candidate | Automatic evidence warrants inspection. No call. |
| withheld | Missing, marginal or conflicting evidence. No call. |
| unavailable | No validated full flight. No call. |
| reviewed | The supplied facts and evidence support the indicated outcome. |
| excluded | A supplied fact rules out this outcome. |

**Wide** checks the ball's lateral position and height at the striker's popping crease. The ring marks the ball. Yellow guides show the off-side reference and, where applicable, the protected-area marker. The two short bars show estimated leg edges at release and when the ball crosses the crease. The review is for one delivery. It does not infer over history from filenames.

~~~powershell
python run_auto.py samples/wide-v1.mp4 --review wide --wide-profile t20i
~~~

### Wide replay

Video runs with `--review wide` or `--review auto` create a separate
`<clip>_wide_replay.mp4` alongside the existing outputs. Use `--check` on the
analysis commands to skip encoding. Each 12-second replay starts with
the original footage. At the crossing it freezes the video and overlays the
pitch, wickets, guides, ball and review cards in the LBW broadcast style. The
camera zooms in, moves through the front and overhead views, measures the gap
and returns to the footage. Only the calibrated view uses the sharp video
background. The other angles use a reconstruction.

- **Tracked crossing** shows the fitted flight up to the striker's popping crease.
- **Estimated crossing** draws the red trace from observed ball positions
  registered to the frozen video frame. That trace fades with the footage.
  Only the crossing has an estimated 3D position.
- **Source only** keeps the footage when there is no supported crossing. The
  replay never invents a ball position or changes the review decision.

The front and overhead views use the same ball centre at the popping crease,
1.2192 m in front of the striker's stumps. White lines depict pitch markings.
Dashed yellow lines show the fixed reference and applicable leg marker.
The blue line shows the adjusted reach when it differs. On the approach the
off-side line uses only samples up to the displayed frame. The still and
clearance view compare the near edge against both lines in centimetres.
The gap card uses the adjusted line when present. A positive value indicates clearance. It does not establish a Wide
on its own. For height reviews, the gap uses the bottom of the ball and upright
head height. The displayed margins come from the crossing estimate and do not
include uncertainty in batter measurements. Blue and green leg shapes show
approximate lateral spans at delivery and crossing. Missing spans are omitted.

To render a new replay from a checked bundle without repeating ball detection,
run the following command using the original single-delivery video.

~~~powershell
python review_bundle.py --video delivery.mp4 --bundle delivery_bundle.json --review wide --wide-pose-model downloads/yolov8n-pose.pt --width 720
~~~

Use `--no-wide-replay` on the saved-bundle command for just the report and stills.
See `reviews.wide.replay` for mode, clip-local crossing frame and output path.
An optional encoding failure is reported in `reviews.wide.replay_error`.

### Wide profiles

| `--wide-profile` | Leg-side interpretation | Fast short deliveries allowed per over |
|---|---|---|
| `t20i` (default) | Protected area and leg position at delivery | 1 |
| `odi` | Protected area and leg position at delivery | 2 |
| `test` | Ordinary reach. Specify `--test-strict-leg` when the umpire applies the strict interpretation for negative tactics or use of the rough | 2 |
| `mcc` | Normal reach and all relevant positions since the ball came into play | No fixed quota in this profile |

- **Off side.** The default 0.89 m guide is a screening aid. Change it with `--wide-guide-m`. The review considers normal guard and sampled lateral movement. Movement away cannot narrow the guide. Moving toward the ball can put it within reach. A normal stroke remains an umpire judgement.
- **Leg side.** In the strict profiles, a lateral candidate needs clearance of the 0.3048 m marker from middle stump. The review compares the outer leg edges at delivery and passage. Moving across later cannot create a Wide. A missing reference or a borderline crossing requires review. An above-head Wide is checked independently first.
- **Height.** A bounced delivery clearing upright head height can be a Wide even over middle stump. An over-quota fast short ball triggers a no-ball check first. Use `--batter-height-m` and `--shoulder-height-m` for measured upright heights, `--short-balls-before` for the number already bowled this over (including qualifying Wides), and `--short-ball-limit` for a local quota. Use `--wide-passed` to confirm passage beyond the wicket. A positive height call needs verified height, passage, contact, legality and applicable quota history.
- **Pose evidence.** With the local pose model, the tracker samples distinct frames from before estimated release to the crease. A side-on guard can suggest handedness for screening. Supply `--batter-hand RHB` or `LHB` to confirm it. Use `--wide-release-frame` for a reviewed zero-based release frame. `--release-legs-m -0.10 0.16` and `--crossing-legs-m -0.30 0.08` override estimated leg edges. Values run from left to right in metres from middle stump, positive to the right in the bowler's view. Pose estimates can miss an occluded foot, advance, switch hit or crouch. Check the original clip.
- **Automatic stance.** Omit `--batter-hand` for screening. Wide samples up to 24 distinct calibrated views in the 0.7 seconds ending at estimated release or first detection. If tracking fails entirely, it samples the opening 0.35 seconds of the shot. Three or more consistent side-on poses are required. Check `reviews.wide.batter.hand_estimate`, `hand_frames` and `reviews.wide.hand_source` even when the ball track is unavailable. A reviewed hand takes precedence. Automatic estimates never set the LBW hand.
- **Limited footage.** For a light ball at 40 effective fps or higher, Wide can use a separate image track when the fitted crossing is unavailable. It aligns the background, follows moving highlights across short gaps and checks the observed path on both sides of the estimated crossing. With only incoming detections it also looks for a visible bounce and checks the timing against the observed rise. Predicted pixels never count as observations. Overlapping pads, gloves, changing zoom and poor calibration can still cause misses or false candidates.
- **Checking a candidate.** `reviews.wide.provisional` marks approximate timing and distances. Inspect `image_track.observations` and `passage` under `reviews.wide`. The new fallback records diagnostics in `image_tracking`. A candidate requires umpire review. The fallback cannot award a Wide, upgrade the original flight, or supply LBW or Bowled evidence. The lower-level `run_drs_poc.py` needs `--allow-estimated` to keep short tracks. `run_auto.py` already enables it.
- **Overrides.** Use `--wide-body-contact` for a verified body touch before the first fielder. A reviewed no-ball overrides a Wide. No new Wide flag changes the LBW or Bowled verdict. Review any indicated no-ball before scoring. A confirmed Wide reports the one-run penalty, live ball and over-count treatment. To include the rest of the delivery, supply the optional innings record below.

#### Wide measurements

All new evidence stays under `reviews.wide`. The shared delivery evidence, flight, LBW and Bowled inputs remain independent. A fresh analysis can use the original detector candidates beyond the end of the fitted track. A saved bundle may lack these observations. Older cached poses also lack the new guard and contact samples. Use a fresh run for the most complete evidence.

- **Release.** A reviewed frame takes precedence. Otherwise, when the bowler is visible, the code looks for a raised wrist near the ball followed by two progressively separated ball detections on the same arm with a stable foot at the bowling end. `batter.release_bracket` gives the last close and first separated frames. The last close frame is the estimate. The previous wrist cue, flight estimate and unknown state remain fallbacks. A camera cannot establish the exact instant between exposures.
- **Guard.** The tracker samples up to 0.8 seconds before release for ICC profiles. A stable early stance requires at least three supported observations spanning 80 ms. `--wide-guard-m` supplies a reviewed normal stance centre in metres from middle stump, positive right in the bowler's view. The adjustment is the largest of zero, the sampled centre toward the ball from middle, and its shift toward the ball from guard. This estimate cannot narrow the fixed guide. Without a stable guard only the middle-stump reference is used. `release_shift_m` measures guard to release, `movement_x_m` measures release to crossing, and `guide_history` lists sampled frame and running limit. For MCC supply `--wide-start-frame` to mark the first in-play exposure. Otherwise sampling starts at the beginning of the continuous shot.
- **Contact and passage.** Measured ball pixels near the crease are compared with bat, glove, leg, arm, head and torso cues. Image overlap prompts review. No overlap cannot prove a miss. `wicket_passage` requires a clear projected wicket and three matching detector observations, including two beyond the estimated wicket time. This can support passage for a height review. A lateral decision still requires normal stroke reach confirmation. An estimated hand cannot establish a leg-side exclusion.
- **Full toss.** If there is no validated bounced flight or recovered crossing, Wide can fit a continuous airborne trajectory to at least ten detections spanning the popping crease. Supply measured upright `--waist-height-m`. A possible high full toss triggers a no-ball check. An airborne fit is provisional and cannot score or populate the LBW flight. Inspect `full_toss`, `height.waist` and `image_track.method`.
- **Uncertainty.** A ball whose upper edge including uncertainty is below stump height is screened as low. Otherwise unclear head height blocks an exclusion based only on reach. A known short ball needs quota history for a positive call in quota formats. The guard, pose and trajectory tolerances are engineering estimates and need validation for each camera setup.

#### Optional innings scoring

Pass a JSON string to `--wide-match` or the URL-encoded `wide_match` API query parameter. Use one record per delivery with `wide` or `auto`. The following example starts from an innings checkpoint, adds one previously scored delivery and supplies the scorer's observed outcome for the current ball.

~~~json
{
  "before": {"runs": 67, "wickets": 2, "legal_balls": 43, "wides": 2,
             "short_balls": 0, "free_hit": false, "bowlers": {"A": 12}, "target": 143},
  "history": [{"bowler": "A", "kind": "legal", "runs": 1, "debit": 1, "short": false}],
  "bowler": "A",
  "outcome": {"boundary": 4, "short": false}
}
~~~

If saved as `innings.json`, use the following PowerShell command. Add verified hand, reach, contact and legality flags only when established.

~~~powershell
$match = Get-Content -Raw innings.json
python run_auto.py delivery.mp4 --review wide --wide-match $match
~~~

- Omit `before` only when starting at the beginning of the innings. Each history entry includes bowler, kind (`legal`, `wide`, `no-ball`), team runs and bowler debit. Optional `wicket` and `short` flags are booleans. Unknown short history stays unknown until confirmed with `--short-balls-before` or reset at six legal balls. Qualifying Wides count toward the short-ball limit. Prior short counts must agree.
- Omit `outcome` for review only. An empty object confirms the one-run Wide with no other events. Supported fields include `completed`, `boundary` (0 or 4), `overthrow`, `penalty` (separate five-run awards), `short` and `dismissal`. For an overthrow include runs already crossed at the throw in the scorer's count. Normal boundaries use the larger of the running and boundary awards. Overthrow boundaries add the two. Separate penalties never increase the bowler debit.
- Dismissals may be `run-out`, `obstructing-field`, `hit-wicket` or `stumped`. Only the first two apply on a free hit. A Wide carries the limited-overs free hit forward. A supplied winning target ends the chase when reached, including a win on the automatic run. The reducer assumes six-ball overs and ten wickets.
- Only a confirmed Wide with an outcome advances this record. Read `reviews.wide.match.applied` and pass `match.after` as the next `before` exactly once. Supply intervening deliveries through `history`. This is a stateless calculation. Keep a separate record per innings, and replace a corrected delivery at its original checkpoint to avoid double counting. No shared scoreboard is written on the server.

Rules checked against the [ICC October 2026 playing conditions](https://www.icc-cricket.com/about/cricket/rules-and-regulations/playing-conditions), clauses 22 and 41.6, the [leg-side marker guidance](https://www.icc-cricket.com/news/several-changes-made-to-icc-playing-conditions) and [permanent ODI/T20I change](https://www.icc-cricket.com/news/key-changes-across-formats-with-new-icc-playing-conditions). Local box-cricket rules may differ.

**Bowled** needs a plausible ball arrival and persistent visible stump displacement. The three-frame image shows an approach exposure and two exposures with movement. A projection alone cannot prove a break. Bail-only dislodgements, hidden stumps and deflections away from the fitted line can be missed. No motion does not imply NOT BOWLED.

#### Assisted review without rerunning detection

Use the original clip and a checked bundle. Wide also accepts a limited 3D estimate or a video-linked image estimate with a measured detector sequence. To measure poses again, supply `--wide-pose-model downloads/yolov8n-pose.pt`. Otherwise the command uses saved pose evidence when available. Each command creates a new directory containing `reviews.json` and supported PNGs. It leaves the source bundle and LBW result unchanged. Replace the example paths and supply only facts actually verified by an umpire.

~~~powershell
python review_bundle.py --video delivery.mp4 --bundle delivery_bundle.json --review wide --batter-hand RHB --delivery legal --first-contact none --wide-reach beyond
python review_bundle.py --video delivery.mp4 --bundle delivery_bundle.json --review wide --delivery legal --first-contact none --wide-passed --batter-height-m 1.78 --shoulder-height-m 1.46 --short-balls-before 0
python review_bundle.py --video delivery.mp4 --bundle delivery_bundle.json --review bowled --delivery legal --wicket-event delivered-ball
~~~

- Use `--delivery legal` to confirm the delivery was not a no-ball. A reviewed `--delivery no-ball` excludes both outcomes.
- For Wide, `--first-contact none` confirms no striker contact before a fielder touched the ball. `--wide-reach beyond` confirms passage past the wicket beyond normal stroke reach in the normal position and all relevant positions occupied during the delivery, accounting for movement. Use `within` for a reachable delivery. Bat or body contact excludes Wide.
- For Bowled, `--wicket-event delivered-ball` confirms the striker's wicket was fairly broken by this delivery, without intervening contact with another player, umpire or the other wicket. A prior touch by the striker's bat or body is allowed. Use `intact` or `other` to exclude Bowled. Resolve competing contact cues with `--first-contact`.
- Leave unverified facts unknown. The saved-bundle command inherits known LBW inputs and rejects conflicting replacements. Use a fresh analysis if the video or the original evidence has changed. Reviewed facts apply to one delivery only. When supplied during fresh analysis, existing shared flags such as `--first-contact` retain their original LBW meaning.

See [MCC Law 22](https://www.lords.org/getmedia/a4ef9f77-2a25-4f5b-a286-4601f08e6334/Laws-of-Cricket-2017-Code-4th-Edition-%282026%29_5.pdf#page=38) and [Law 32](https://www.lords.org/getmedia/a4ef9f77-2a25-4f5b-a286-4601f08e6334/Laws-of-Cricket-2017-Code-4th-Edition-%282026%29_5.pdf#page=52). Check local playing conditions before using the review.

### Automatic single-camera contact review

~~~powershell
python run_auto.py samples/surat-v3-full.mp4 --width 1080
~~~

No contact frame, training data or segmentation checkpoint is required. The existing ball detector, local pose checkpoint and blade edges provide separate cues. The detector can retry high-resolution crops after the last approach observation to recover a departing track. A change in direction must have support on at least three distinct exposures. The system keeps those observations separate from the incoming fit.

Both analysis runners read the video frame rate, fall back to 30 fps and account for repeated exposures. For 120 fps footage exported at 30 fps in slow motion, pass `--capture-fps 120` to restore physical timing. Leave it off for ordinary real-time clips, including real-time 60 or 120 fps video. This setting cannot recover discarded exposures. Playback and re-encoding still use the file clock.

The tracker checks every pixel before discarding an apparent duplicate. It uses increasing presentation timestamps when available, unless the capture rate is specified. For uniform exports without repeated images or a capture override, it also checks optical flow for a repeating exposure cadence. At least two regions must agree over six or more cycles. The bundle records `timing.time_source` and any detected `timing.cadence`.

During portrait delivery analysis, the optional pose model checks several early frames for a persistent batter. When the checks agree, the calibration model searches for the far wicket in that region. The pose never supplies stump coordinates. A separate visual check masks the recognized Fulltrack logo in 9:16 footage. Camera-only runs skip the pose step.

For close views, a descending ball track followed by local batting activity can bound the trajectory search and automatic zoom. An approximate zoom based on activity does not verify contact. The report records `delivery_window` when supported, `incoming_span` for supported incoming fits and `disjoint_paths_rejected` when recovery excludes a separate event. A reviewed contact frame or explicit search range takes precedence over automatic window selection.

Elevated views test bounce seeds using two and four outgoing observations when available. The joint solver compares up to three distinct seeds using supported observations on both sides and the full reprojection error. See `recovery.bounce_trials` when multiple fits are compared. After the bounce, the tracker evaluates competing paths using the ball's apparent diameter, measurement uncertainty and elapsed time. It can skip detections within the existing 0.10 s gap limit. Predictions never count as observed ball positions. A trajectory endpoint alone cannot confirm contact.

The four broadcast cards appear on every final 3D replay. Read `recovery.replay` in a new bundle or `replay` in a batch result for the displayed cards, basis, freeze frame and estimated contact in metres. `OUTSIDE` leaves the side unspecified when the batter hand is unknown. `UNKNOWN` indicates missing evidence. The automatic runner shows a supported gold continuation by default. Use `--no-project-estimated` to hide that optional continuation.

- A supported deflection near the shin or blade selects the nearest non-duplicate source exposure. The red curve ends at the continuous-time estimate. The last measured position remains separate in the analysis. If there is no supported contact, the automatic replay omits the impact ring.
- On a full track a conditional model call assumes a legal delivery. It requires distinct detector support and localized shin and blade cues without conflicting proximity. A missing blade measurement cannot establish pad first. The result remains a model estimate.
- Estimated, unverified and conditional replays display `NO DECISION` on the Model Call card. A reviewed result takes precedence. The separate `lbw.decision` remains null when the validated call is withheld.
- For eligible short flights the Wickets card compares the plausible speed-retention fits and refits the final observation at ±3 pixels horizontally and vertically. Those stress tests are stored in `sensitivity.pixel_test_targets_m`. A boundary disagreement gives `UMPIRE'S CALL`. These are sensitivity checks, not a calibrated probability.

### Contact evidence and uncertainty

Use `recovery.events` in a bundle or `events` in a batch report. The legacy `drs.impact_frame` can be a track endpoint. Only `contact_frame` with `contact_status=reviewed` identifies an externally reviewed interception. Compare `last_observation_frame`, `deflection_candidate_frame` and `projected_wicket_time_s` separately. Estimated replays without supported deflection freeze at the last observation.

For a reviewed contact, both runners accept `--contact-depth-m` and `--contact-depth-sigma-m` together with `--contact-frame` and `--first-contact`. Supply an independent measurement of the ball centre's distance in front of the striker's wicket at that exposure and its standard uncertainty in metres. Omit both if the only source is the replay. Check the residual in `drs.measured_depth`. Interpolated camera poses are checked against both adjacent measurements. Their disagreement in pixels contributes to the uncertainty margins.

For validated flights, `recovery.overlay_trajectory` contains the displayed observations. The separate `trajectory_2d` is a diagnostic fit. The display can fill short gaps between observations with a unique detector match that also shows local motion. These retries appear in `recovery.recovered_observations` and cannot change the verdict. Gold projections are display-only.

If calibration fails and a supported zoom identifies the striker's region, `run_auto.py --review auto` searches for a single image track reaching that region near the zoom time. The fallback uses presentation timestamps when available, respects capture-rate overrides and excludes repeated images. Its `ball_only.possible_bounce_frame` is a visual turn candidate. An approximate zoom based only on activity cannot trigger this fallback.

For airborne Wide reviews, `reviews.wide.high_full_toss` compares passage height against the reviewed upright waist with an uncertainty allowance. This is a review cue separate from front-foot adjudication.

### Scoring against held-out measurements

Run `python score_delivery.py path/to/clip_bundle.json path/to/labels.json` on a new analysis bundle. In the labels JSON, include `video_sha256` for the source video. Optional fields are `centres_px` (an object keyed by zero-based frame numbers with [u, v] pairs in the overlay's original-resolution coordinate system), `bounce_frame`, `bounce_xy_m`, `contact_frame`, `contact_xyz_m` and `wicket_xz_m`. For lens-corrected footage use corrected pixel labels. X runs to the bowler's right, Y from the bowler's wicket toward the striker and Z upward from ground. Measure the ball centre. For a projected wicket target use a delivery with an uninterrupted path or an independent reference trajectory.

The scorer reports coverage and pixel error separately, excludes interpolated centres and leaves missing results null. For the uncalibrated fallback, score its separate `*_ball_bundle.json`. A bounce marker may represent a projected turn even if there is no detector observation at that frame. The scorer compares contact position only at a matching reviewed frame without a supplied depth constraint. Supplied contact frames do not count as automatic detections. Keep clips used for tuning separate from the evaluation set.

### Reading the review

Use the usual `python run_auto.py samples/match-v4.mp4` command. For each clip, inspect `contact.classification`, `bounce_review` and, for short 3D fits, `projection_check` in `results.json`. The analysis bundle stores the same fields under `drs` or `recovery.estimate`.

- **Contact.** After a measured deflection the tracker checks a moving blade or the same shin across exposures up to 80 ms apart. A supported 3D interception can resolve the order. Overlap or conflicting depth evidence can leave it ambiguous or unresolved. On a full track, a possible wicket contact requires at least two recent ball detections, a plausible crossing and a visible change in stump angle on two distinct exposures. The tracker compares the stump against its earlier upright position in a camera-corrected view. Look in `contact.wicket_motion` for the frames. Occlusion, weak contrast and movement by a player can obscure or mimic a strike. These estimates leave `first_contact` unverified and cannot establish a dismissal.
- **Pitching.** The analysis stores estimated lateral and length margins in `bounce_review.margin_xy_m`. The replay shows the pitching classification without drawing the margins on the pitch. These estimates combine the local camera scale, pixel error, flight covariance when available and the spread of alternative fits. `UNCERTAIN` means the lateral range crosses a wicket edge. `UNKNOWN` means there is insufficient evidence. The margins are screening estimates and carry no statistical coverage guarantee.
- **Short tracks.** The gold path illustrates uninterrupted flight. The tracker checks plausible speed changes, four ball-centre perturbations and available camera error. With two detector observations the maximum extension is 0.25 s. Up to 0.35 s is allowed with three or more, reliable calibration, at most 3 px outgoing RMS error and endpoint margins within half the wicket width and height. Excessive spread or incomplete probes suppress the path. The gold section contributes no detections or LBW evidence. Use `--no-project-estimated` to hide it.

### Crease-relative contact and wicket projection

Automatic review uses the existing pose model and ball detections. Look under `recovery.estimate.contact` for estimates or `drs.contact` for full tracks. Reanalyse old clips to collect the new evidence. Re-encoding an old bundle keeps its existing measurements.

1. The camera projects the striker's popping crease. Visible chalk away from the batter corrects its local alignment. Each shin can supply a separate pad and shoe candidate. A near-vertical blade can supply a toe candidate when the visible strip below the wrists ends in a coherent edge against the ground.
2. A sole or toe must remain stable on at least two distinct exposures including the one nearest the deflection. The ground distance is measured from the stumps. Positive `ground_beyond_crease_m` points towards the bowler. Front and back labels require separated foot depths. A single identifiable foot stays unlabelled.
3. The system estimates pad and blade orientation from the image, using a vertical plane through each ground anchor. It samples the incoming ball against moving segments expanded by the ball radius. Width, thickness and forward lean allowances are modelling assumptions. A single camera can confuse a hovering bat with a grounded bat. Dark kit, blur and occlusion can prevent measurement.
4. `interception.objects` stores the estimated axes, first nominal entry times and possible time windows. The earliest supported surface supplies a soft depth constraint. `interception.order` stays ambiguous when the windows overlap and unresolved when a nearby object lacks support. A candidate is never verified first contact. `toe_ground_hypotheses` records what the apparent toe depths would be if grounded. Unstable hypotheses cannot set impact depth.
5. Short tracks retain their range of plausible speeds. Full tracks repeat the coupled flight fit with the original pixels, weights and bounce evidence. The update must preserve tracking support, exposure and contact classification, remain consistent with the departing pixels and improve depth agreement. Explicitly reviewed frames take precedence.
6. `stance` records the constraint and whether it changed the fit or wicket projection. Conflicting depth evidence suppresses the automatic marker. Missing anchors leave the original trajectory available. Unverified results display `NO DECISION`. The original wicket estimate remains in the uncertainty check.

### How the automatic checks work

- The detector considers competing orientations of the painted rectangles. Two distinct ends must be ordered correctly, with the farther end narrower. The expected positions of the popping creases follow from their known distance to each wicket, the pitch length and the perspective change in width. Both ends are fitted to a single camera and checked for reprojection error.
- If paint is hard to see, the detector can try other image scales and line widths. It converts the measured pixel centres back to the source resolution before fitting the camera. It can still combine one visible wicket with crease measurements at the opposite end.
- In landscape footage, if the standard and mixed fits fail, the camera solver can recover from both popping creases even when the umpire and score graphic hide the near wicket and bowling line. It requires four visible intersections with return creases, consistent line directions and at least three matching camera measurements. A single visible end or isolated frame is insufficient. Stump-only mode skips this fallback. Check the projected wickets in the alignment video before relying on the result.
- For ambiguous pairs, agreement with at least two nearby independent observations can resolve the choice. Background motion transports the reference points. A tie stays unresolved. A missing frame supplies no new measured corners. The existing camera, temporal and trajectory checks still apply.
- If the full track passes, zoom reuses the saved analysis. A supported estimated deflection can also aim an approximate zoom. Otherwise the zoom runner searches independently. If its normal approach checks fail but the batting end is locked, a wider region below the wicket is checked for a sustained sequence of compact moving objects followed by movement near the batter. This last method can trigger an approximate zoom only. Those points never enter the physics fit.

## Recovering a partially hidden bounce

For an elevated camera, automatic recovery runs after the normal incoming fit fails. It searches for a descending ball followed by three detector readings moving away from the ground. For a gap before the bounce, the program can measure a compact moving patch on up to two missing exposures between detector readings. The search uses the original pixels with camera motion compensated. A predicted position alone does not count as a measurement.

Inspect `bounce_recovery` in the run report for the zero-based frame numbers before and after the bounce and any additional motion measurements. The bundle records each observation's source and error. A recovered call requires at least five distinct detector times before the bounce, three after it, and a trajectory that passes the camera, continuity, physics and uncertainty checks. The bounce time between observations is an estimate. The camera cannot establish bat or pad contact. Use `--recovery off` on the DRS runner to disable the second search.

For a longer gap, the automatic runner can save an estimated 2D path and an approximate zoom. It checks separated detector sequences against a curve in the stabilized image and searches the video for moving objects near that curve. Blue dots show measured motion and teal dots show detector positions. This fallback never supplies points to a 3D fit. The zoom uses the last measured position as a viewing cue. Use `--allow-estimated` to enable these paths in the DRS runner.

## Wide-angle lenses

Both runners default to `--lens auto`. The program looks for similar barrel curvature along long edges in different orientations and regions across multiple frames. If there is enough evidence, it straightens the clip before measuring the pitch and ball. Automatic mode retries with the original frames when corrected calibration fails. Inspect `lens` and `lens_retry` in the report. A null lens means that the analysis used the source pixels.

~~~powershell
python run_auto.py samples/surat-v2.mp4 --lens auto
python run_drs_poc.py --video samples/test-01.mp4 --lens off --calibration-only
python run_auto.py samples/test-01.mp4 --lens camera.json
~~~

For a known lens, supply a JSON file with the camera's actual calibration for that recording mode. Use `size` as [width, height], `model` as `pinhole` or `fisheye`, `K` as the 3 by 3 OpenCV intrinsic matrix, and `D` as a flat list of distortion coefficients. Fisheye takes four coefficients. Pinhole takes four, five or eight. The alternative `division` model takes a negative `k` between -0.65 and zero with radius normalized by the half-diagonal. An explicit profile must match the video resolution. Use `off` for footage already corrected by the camera.

The DRS replay uses corrected coordinates. Re-rendering applies the same correction from the bundle, and zoom from a saved analysis maps its focus back to the original video. Independent zoom runs use the original clip. The correction can crop the edges. Curved architecture, digital stabilization, very wide fields of view and obscured wickets can still prevent a reliable result.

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
python run_drs_poc.py --video $clip --landmarks mixed --calibration-only --calibration-replay
python run_zoom.py --video $clip --landmarks auto
~~~

The default `--landmarks auto` first tries wicket keypoints, then complete crease rectangles if needed. With recovery enabled it also scans the full clip for partial landmarks when calibration fails, covers under 90% of frames, exceeds 5 px median keyframe RMSE or has high uncertainty. Use `--landmarks mixed` to run that full scan directly, even with recovery disabled. This option applies to the DRS runner.

The mixed fit assigns each measured point to one of 12 stump endpoints or eight intersections where a return meets a popping or bowling crease. It can combine unequal numbers of stump points, individual corners and visible return directions. A partially covered bowling-end middle stump can be located between paired short paint marks when both shaft edges and the base are visible. The fit uses standard dimensions and a fixed focal length, including long-lens views. It always requires evidence from both ends. Identical point counts can give very different precision depending on their distribution.

The scan fits individual frames and combines complementary measurements in local windows around selected frames. It checks background motion in both directions before combining pixels and uses one consensus position per landmark. It avoids carrying measurements through motion breaks. The calibration JSON records each fitted landmark's ID, source, contributing frame numbers and coordinates in the reference frame. `quality` gives the grade and coverage. `uncertainty` estimates local sensitivity to pixel errors using the projection Jacobian with a one-pixel noise floor. These values exclude systematic errors such as incorrect pitch dimensions. A fit with weak geometry may be restricted to `alignment_only`. The DRS runner stops before ball inference for that grade.

`--landmarks creases` prefers the painted lines first, falling back to usable wicket points. `--landmarks stumps` disables the crease detector. With `--recovery off` the DRS runner skips its second calibration attempt. For zoom only, these settings control framing at the batter's end. A lone batting crease can guide the lens. DRS needs support at both ends.

For each substituted end the detector looks for two return lines crossing both the popping and bowling creases. It approximates the markings using paint centrelines and assumes standard spacing from [MCC Law 7](https://www.lords.org/getattachment/MCC/All-Laws/2nd-Edition-of-the-2017-code-2019.pdf?lang=en-US#page=14). Use behind-the-bowler footage with little roll, full-width crease markings and a stable zoom. Cropping, lens distortion, nonstandard lines and fast camera changes can invalidate the estimate. Camera fitting assumes a centred principal point and square pixels. A small reprojection error on the pitch plane cannot establish the accuracy of the projected wicket height or contact.

`--calibration-only` saves `<stem>_calibration.json` and exits before ball inference. For crease-based fits a PNG shows the landmarks used in cyan and projected wickets in gold. `--recovery-debug` also saves these camera files during a full analysis. The JSON identifies each keyframe's source at each end. Use only poses flagged valid. A supported pose can be interpolated between keyframes. The images, model weights and calibration outputs are outside this source archive.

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

**Models.** Install `python -m pip install -r requirements.txt` for automatic mode. Use the bundled small model and place trusted calibration.tflite in a models or downloads directory inside the project or beside the samples folder. Optionally add yolov8n-pose.pt to refine the framing with hip, knee and ankle locations. You can specify a folder with `--model-dir` or pass individual `--cal-model`, `--ball-model` and `--pose-model` paths. The model search also checks the working directory, the input directory and the project parent for these subdirectories. Only use trusted local model folders. For a model-free run use a matching bundle, or manual time with `--center X Y` and `requirements-render.txt`. The executable uses FFmpeg on PATH or the imageio-ffmpeg binary.

**Visual controls.** The 2× circular magnifier occupies 90% of the shorter side. Use `--zoom-factor` above 1 through 4 and `--diameter` from 0.1 to 1. The default source window starts 0.58 seconds before and ends up to 0.56 seconds after the target. Use `--before` and `--after` in source seconds. The end can shorten on a pan. The lens ramps over 0.15 seconds of output time with a thin white rim. Set `--fade 0` for instant switching. The minimum speed defaults to 0.2× and can be changed with `--slow-speed` from 0.1 to 1. At 1, playback duration is unchanged. Use `--mute` for silent output.

**Limits.** Only captured frames are shown. Slow footage can look stepped at low input frame rates. The zoom time is a visual cue, never proof of contact. An ambiguous approach in automatic mode exits 2. Choose a forced or manual run to override timing. A failed run keeps any older output with the same name. On a successful run the new file replaces it.


## Full DRS replay on this PC

Use PowerShell from the extracted CricDRS directory. Python 3.14.10 with the dependencies already installed was used for testing. The three-frame checkpoints are in `new-models/`. The optional RGB, pose and calibration models belong in `downloads/`.

~~~powershell
python -m pip install -r requirements-api.txt pytest httpx
python -B -m pytest -q -rs tests side-umpire-calibration/tests
$base = "$HOME\Desktop\astra-codebase\CricDRS-portrait-code"
$models = "$base\downloads"
python run_drs_poc.py --video "$base\samples\v5.mp4" --cal-model "$models\calibration.tflite" --pose-model "$models\yolov8n-pose.pt" --frame-range 22:61 --out-dir output --width 720 --extras
~~~

The frame range is inclusive and specific to the v5 test. Omit it for a different short clip. Record from behind the bowler with both wickets visible. The runner loads the whole clip into memory. Use trusted model files. Geometry defaults to RHB and a 20.1168 m pitch. An omitted batter hand remains unconfirmed for LBW. Use `--batter-hand LHB` and `--pitch-length` when needed. Without an explicit ball checkpoint the upstream detector may download one. The optional pose model supplies a rough lower-body region. It cannot confirm pad contact. The camera solver looks for calibrationLarge.tflite beside the main model if poses fail.

For a fresh environment, install `python -m pip install -r requirements.txt`. For saved replays only, use `python -m pip install -r requirements-render.txt`.

## Short flights and missed bounces

For close-camera deliveries, the pipeline fits both sides of the bounce together using at least eight observations. It can use the visible change of direction to refine the bounce and bridge gaps in the detections. An accepted track stays in place. If the two bounce lengths differ by more than 1 m, `whole_flight_check.review_required` flags the discrepancy in the API result and `results.json`.

If tracking fails, the automatic runner can retry without an early cutoff, recheck implausible phone zoom or extend camera tracking. The `second_look` field records the outcome. Only supported retries update the calibration. The direct runner needs `--allow-estimated` for these retries. A reviewed contact frame or `--recovery off` bypasses this stage.

When only an estimate is available, inspect `recovery.estimate.whole_flight` in the bundle. A `completed` path includes an estimated segment. Even a `full` path cannot establish contact or an LBW decision. The 2.5 m bounce-length uncertainty limit still applies to automatic 3D rendering.

For a delivery with only a few exposures between bounce and contact, run the following from the project folder.

~~~powershell
python run_drs_poc.py --video "$HOME\Downloads\surat-v3.mp4" --landmarks mixed --pose-model downloads/yolov8n-pose.pt --allow-estimated --width 720
~~~

The automatic runner enables estimates by default. With `--recovery auto` or `aggressive`, a failed fit triggers an independent search for plausible pitch contacts among the original detections. The search tracks backward from each candidate, checks rising branches forward, and uses the calibrated ball diameter to choose crops and magnification. It verifies short gaps in the incoming track against measured pixels with round-trip optical flow. It counts a repeated exposure or a detection at several scales only once. It stops at invalid camera poses and motion breaks.

The normal DRS checks still apply to recovered trajectories. With `--allow-estimated`, a short flight can instead produce `<stem>_estimated_3d.mp4`. A single rising observation uses a provisional ground contact. Two or more observations allow a change of direction to be fitted between exposures. When no departure can be recovered, the review can show a previously supported incoming flight alone. The stored 3D measurements end at the last supported observation. The replay can show a separate inferred contact. An optional gold continuation visualizes a hypothetical path. Estimates never produce a verdict. The older 2D review remains available when only image tracking succeeds.

Inspect `recovery.turn_search` for crop coordinates, scales and detections. For a 3D review, `recovery.estimate` records the measured points and fitted curves. The short-flight fit varies elapsed time by up to 16% with a preference for the measured cadence. `time_scale` records the fitted multiplier. The recording speed remains unverified. The fit compares horizontal speed retention from 0.74 to 0.96, vertical restitution from 0.32 to 0.85 and heading changes up to 8 degrees. `sensitivity.endpoint_span_m` describes the spread across plausible retention values. It excludes camera and contact uncertainty and cannot establish an LBW decision.

## Contact, trajectory refinement and LBW review (phases 12–16)

To see the conditional projection on a short flight, run this from the project directory.

~~~powershell
python run_drs_poc.py --video "$HOME\Downloads\surat-v3-full.mp4" --landmarks mixed --allow-estimated --project-estimated --width 720
~~~

- **12. Contact window.** The code searches for a change in direction near the batter. It compares a continuous path against a fitted change in image velocity across at least three later distinct exposures. It can skip the first cluttered exposure. The optional local pose model locates shin segments and wrists. Parallel lines near the wrists provide a possible blade cue. A box overlap cannot stop the fit. The status can be `unresolved`, `deflection`, `pad_candidate`, `bat_candidate` or `ambiguous`. Examine `contact.window` and `contact.deflection` in `drs` or `recovery.estimate`. These cues cannot verify interception order.
- **13. Joint trajectory.** A short flight with two rising observations is refitted using shared bounce time, position and time scale, incoming swing, outgoing direction and restitution. Five speed-retention hypotheses are tested. Unsupported refinements fall back to the earlier measured-section review. A reviewed contact frame truncates the full fit and any earlier detected deflection can veto it.
- **14. Uncertainty.** The full solver propagates weighted data residuals through the fitted trajectory using central differences. Screening margins combine lateral and height error with camera uncertainty and add half an exposure of lateral travel at impact. These are engineering thresholds. They have no official DRS certification.
- **15. LBW.** The review logic uses [MCC Law 36](https://www.lords.org/getmedia/a4ef9f77-2a25-4f5b-a286-4601f08e6334/Laws-of-Cricket-2017-Code-4th-Edition-%282026%29_5.pdf#page=56) for a bounced ball. Missing essential facts and marginal projections give `NO CALL`. A supported full track and explicit review of a no-ball, bat first, simultaneous bat and body contact, or no interception can exclude LBW. A positive call requires a legal ball, known hand, reviewed pad-first frame, at least three detector observations following the bounce, supported poses and clear geometry. Shot intent matters for impact outside off. All results remain experimental.
- **16. Replay.** The calibrated freeze and red path use the estimated deflection when supported by contact cues. The optional gold continuation requires at least two post-bounce detector observations and multiple plausible solutions. The tested endpoints remain in JSON only. The replay omits the square contact inset and spread circles. To re-encode a 3D estimate, supply `--allow-estimated` to `render_replay.py` with the matching source, bundle and output. Historical bundles without projection data need reanalysis to generate that continuation.


### Reviewed facts

Both runners accept these options for a single delivery. Leave facts unset unless independently verified. A zero-based frame index refers to the input clip, including repeated exposures. Select a unique exposure for the reviewed frame.

| Option | Values |
|---|---|
| `--delivery` | `legal`, `no-ball`, `unknown` |
| `--first-contact` | `bat`, `pad`, `simultaneous`, `none`, `unknown` |
| `--contact-frame` | zero-based integer with the reviewed interception type |
| `--shot` | `played`, `no-shot`, `unknown` |
| `--batter-hand` | `RHB` or `LHB` |

The applicable result is `lbw.decision`. A null decision means withheld. Tracking status refers only to flight support. Visual cues and a plausible projected crossing cannot establish an LBW result by themselves. Re-encoding checks the stored inputs and decision again.

### Trimmed recordings

When the only useful landmarks fall outside a trim, supply the longer video and its matching analysis bundle to the DRS runner. This mode checks the source digest, cadence, framing, lens, pitch length, unique offset and per-frame pixel agreement. It uses the corresponding poses and preserves invalid frames and camera breaks. Ball detection and timing run on the trim itself. Use the same recording at the same resolution. Cropped, retimed, edited or ambiguous sequences can fail. The two paths are always explicit.

~~~powershell
python run_drs_poc.py --video "$HOME\Downloads\surat-v3.mp4" --reference-video "$HOME\Downloads\surat-v3-full.mp4" --reference-bundle "output\surat-v3-full_bundle.json" --allow-estimated --project-estimated --width 720
~~~

## Post-bounce recovery

From this folder with the bundled small ball model and `downloads/calibration.tflite`, run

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
| ESTIMATED | Enable with `--allow-estimated`. The runner saves a labelled 3D review or a 2D trail. The bundle has a null `drs` field and no verdict. |
| UNAVAILABLE | No validated track or permitted estimate. The program writes a reason and exits 2. |

Only TRACKED and RECOVERED set tracking_status to available. When consuming output automatically, check this field even after exit 0. A previous run's video can remain on disk. The separate recovery_debug MP4, enabled by `--recovery-debug`, shows slow source frames with search rectangles and candidate centres. The colours identify the processing stage. A candidate circle alone is insufficient evidence of a ball. Review individual points in the JSON using zero-based source frame indices. The visual zoom-only command is independent.

Recovery searches original frames at 1× through 4×, skipping scales that exceed 1024 pixels on the long side of the crop. It maps detections back to source pixels and combines overlapping detections. The motion check aligns neighbouring frames using background optical flow. White and red streaks must agree with the direction of travel. Forward and backward Kalman checks reject inconsistent positions. The fit uses raw observations, at most one per exposure. If the initial projection leaves fewer than three search frames, it can retry a nearer release hypothesis. The joint fit re-estimates the parameters.

Camera retries use wicket keypoints, the optional sibling calibrationLarge.tflite and optical flow. A short interior gap can be bridged only when both endpoints and reprojected landmarks agree. The ball cannot establish camera position. Keep both sets of wickets visible, avoid camera cuts, and use original footage with a short exposure where possible. Digital magnification cannot restore pixels lost to motion blur or occlusion. The project reports candidate bat and pad cues. A reviewer must establish first contact.

## Rerender without inference

~~~powershell
python render_replay.py --video "$base\samples\v5.mp4" --bundle output/v5_bundle.json --output output/v5_again.mp4 --width 720
.\render_samples.ps1 -VideoDir "$HOME\Downloads" -OutputDir ".\output" -Width 720
~~~

The helper reads the original video names in the two sample JSON files. The reviewed examples retain their historical model calls and have different evidence from an automatic run. Only those exact bundled records qualify for the demo exemption. New bundles bind the source video by SHA-256. Older automatic JSON without a source hash still needs matching frame rate, dimensions, poses and credible observations. An old Claude summary without poses cannot be re-encoded alone.

## Reading the full DRS output

- The replay is a silent H.264 MP4, 30 fps, 13 seconds. Choose a short edge divisible by 18, at least 180. The default is 1080.
- Red shows fitted flight, a white ring marks inferred impact, and gold shows extrapolation towards the wicket plane. Rotated virtual views use a diffuse background so the original batter does not appear displaced.
- New runs withhold the LBW result when essential evidence is missing. The margins and covariance are experimental. Review every model call against the source footage.
- In new bundles, `impact_source` is `reviewed_frame`, `trajectory_change` or `last_observation`. Only the first uses an external observation. Older bundles may include `predicted` or `pad_region`. Use `recovery.replay.freeze_frame` for the displayed frame. `post_bounce_tracked` concerns the observed flight, not the contact event.
- An unavailable track writes a JSON reason and exits 2. Previous MP4s with the same prefix may remain. Require process success and an available bundle before publishing. Use unique prefixes for separate attempts.
- Optional `--filter-static` and `--trim-tail` apply Claude's image-motion and trajectory-tail filters. They may remove faint or fast-changing tracks. They were off in the automatic comparison.
- `--extras` writes diagnostics and an HTML viewer. The latter loads Three.js from a CDN.

## Development map

The runner connects metrology, perception, physics, and replay rendering. Shared evidence checks are in drs_core/gating.py and physics_drs.tracking_issues. Source checks are in drs_core/bundle.py. Keep the renderer independent of detector imports. Run the test suite after edits and validate contact timing against labelled videos before treating the model call as a decision.
