# Full-pitch side camera

This standalone Python tool calibrates a fixed side camera from one still image. It uses the existing CricDRS stump model on local crops and a separate paint detector and camera solver. It does not modify the main camera, API or mobile app.

## Run

From the CricDRS root in PowerShell, using the project's Python environment, run

```powershell
.\.venv-api\Scripts\python.exe side-umpire-calibration/calibrate.py samples/side-umpire-view.png
.\.venv-api\Scripts\python.exe -m unittest discover -s side-umpire-calibration/tests -v
```

For a new environment use `python -m pip install -r side-umpire-calibration/requirements.txt`. Keep this folder alongside `drs_core` and `downloads`. Default model weights are in `downloads/calibration.tflite`. Use `--model downloads/calibrationLarge.tflite` to compare the larger model.

- Use an empty-pitch frame from the actual recording mode. Frame both wickets in opposite halves, keep the camera close to level and include the four crease corners at each end. Keep focus, zoom, orientation, lens, crop and resolution fixed. Check the overlay again if the tripod or framing changes.
- Set `--origin left` (default) or `--origin right` to the bowler's end as seen in the image. Update the end mapping when bowling switches. Set `--pitch-length 20.1168` to the measured wicket-to-wicket distance in metres.
- Default `--mode auto` attempts both detectors. Use `--mode creases` to isolate the ground fit when stumps are missing or `--mode stumps` with a measured lens calibration when paint is absent.
- For a manual run, add `--pick`. Click the requested location, press Space to skip or U to undo. Press Enter after the last point or Esc to cancel. Alternatively, copy an output `landmarks.json`, correct the coordinates and pass `--manual corrected.json`. Manual inputs replace automatic detections and undergo the same checks.
- Pass `--intrinsics lens.json` to use measured camera parameters. The JSON has the form `{"size":[1920,1080],"K":[[1510,0,960],[0,1510,540],[0,0,1]],"dist":[0,0,0,0,0]}`. These values are illustrative. Use the OpenCV camera matrix and 4, 5 or 8 distortion coefficients for the same image mode. Otherwise the solver assumes centred square pixels, estimates focal length when it can and assumes zero distortion.

## Landmarks and coordinates

Keys start with `left.` or `right.` as viewed in the image. Each value is a native-resolution [pixel x, pixel y] pair, measured from the top left. Omit missing points.

| Suffix | Where to click |
| --- | --- |
| base, top | Middle stump at ground level and top of the shaft |
| bowling_front, bowling_back | Bowling crease through the wicket intersecting the closer and farther return creases |
| popping_front, popping_back | Popping crease toward pitch centre intersecting the closer and farther returns |

The detector uses central estimates of the visible stump shafts and painted stripes. The fit assumes 0.7112 m stumps, a 1.2192 m popping offset and returns 1.3208 m either side of the centre line. The origin is the bowler's middle stump base, +Y points toward the striker, +Z upward and +X right in the bowler's view. Camera coordinates follow OpenCV with `camera_xyz = R @ world_xyz + tvec`.

## Read the results

Each run writes to `side-umpire-calibration/output/<image-stem>/`. Use `--out-dir` for separate experiments because a rerun replaces the previous outputs in that directory.

| File | Meaning |
| --- | --- |
| side_calibration.json | Check status before using any parameters. Rejected parameters are null. |
| side_calibration_report.json | Observed spacing ratios, fit errors, assumptions and reasons for rejection. Trial pixels are diagnostic only. |
| landmarks.json | Measured image points for inspection and manual reruns |
| side_calibration_overlay.png | Small green wicket markers and white crease points and lines, also used during manual selection |
| side_pitch_projection.png | Orange rings compare a trial camera or accepted plane with observations when available |

- **camera_3d** exports a candidate camera pose and ground mapping. Both complete wickets are required, plus either a measured lens or enough additional ground landmarks. A single camera observation gives a ray for an airborne ball.
- **ground_only** exports a ground homography. Undistort pixels first with the supplied K and distortion coefficients, preserving K as the output matrix. Apply the inverse plane mapping to [u,v,1] and divide by the third component. Only use this for points on the ground.
- **unavailable** withholds both mappings. Review the overlay, dimensions and lens settings. Missing information cannot be recovered by relaxing the error threshold.

Exit code 0 means at least the ground mapping passed. Code 2 indicates unavailable calibration or a command-line input error. In automation check the exit code and the JSON status. The fit limits are experimental, with RMS up to the larger of 3 px and 0.25% of image width, and maximum error twice that. A low residual on fitted points does not establish field accuracy. Verify independent measured ground marks and height targets before using any pose for match decisions. Very low views, shadows, occlusion, unmarked pitches or other painted lines can require manual input.

## Supplied example

The 2688 × 1512 image in `samples/side-umpire-view.png` produced 12 observations but failed both fits with default dimensions. Camera RMS was 65.14 px and ground RMS was 56.44 px against a 6.72 px limit. The four intersections along each return give perspective-invariant length-to-offset ratios of about 9.10 and 9.30 under the pinhole assumption. The configured ratio is 16.50. This diagnostic assumes correctly identified, collinear marks and negligible or corrected lens distortion. It does not measure the actual pitch length.

The tests include independent synthetic camera projections, reversed ends, lens correction, painted pitches at several heights, missing and inconsistent landmarks, the manual JSON path and the supplied example when available. Real tripod footage and independent survey references are still needed for field validation.
