# Caught Behind

Run this review after the on-field umpire has established an edge. The runner
examines carry and keeper control. It also reports visual evidence of ball
deflection without changing the umpire's edge decision. It never requests
edge confirmation, reads audio, consults a webpage or invokes another review.
A catch estimate does not establish delivery legality or the match decision.

From the project directory with the existing Python dependencies installed, run

```powershell
.\.venv-api\Scripts\python.exe run_caught_behind.py samples/caught-behind-v1.mp4
```

Use a single continuous, constant-frame-rate mobile recording from behind the
bowler. Keep the striker, keeper, hands, feet and ground in view. Start before
the delivery and include at least two seconds after the take. Prefer 60 fps
in good light. Avoid pans, edits and digital zoom. The analysis runs in the
existing Python environment. The phone supplies the footage.

The default weights are `new-models/cricket-ball-yolo26s-p2-3frame.pt`
and `downloads/yolov8n-pose.pt`. Use `--ball-input rgb` for `downloads/best.pt`. The moving-object search
accepts light and dark balls. Performance across ball types, camera positions
and lighting has not yet been established.

## Results

Each invocation prints the path to a new `output/caught-*` directory.
Choose a different parent with `--output`, select weights with `--model-dir`
or set `--device cpu` or `--device cuda:0`. Use `--check` for JSON only.

| File | Contents |
| --- | --- |
| review.json | Frame numbers starting at zero, source FPS, evidence, catch estimate and reasons |
| caught_replay.mp4 | Silent split view with automatic 2× bat zoom and synchronized keeper detail |
| keeper_sequence.png | Six keeper crops with source frame numbers and times |

Exit 0 means the review window is available. The estimate may still be
inconclusive. If localization fails, exit 2 and the JSON give the reason
without generating a misleading replay. Invalid CLI inputs also exit 2.

The approach window is timed by compact moving objects and checked against
the ball detector. The last approach frame is a replay cue, not the instant
of bat or glove contact. In the JSON, `layout` stores the striker and keeper
as two consecutive triples of horizontal centre, bottom and height in pixels.
`approach` contains candidate [frame, x, y] points. `detections` contains
confirming [frame, x, y, confidence] samples. Each keeper observation includes
the body base, wrist points and ball candidates [x, y, confidence].

## Bat close-up and visual deflection

The replay follows the source aspect ratio with a 720-pixel short edge.
The left view (top in portrait) magnifies the estimated bat passage. A nearby blade candidate
helps position the lens when available. Otherwise the runner uses ball
position and the batter's wrists, with stance as a fallback. The right view (bottom in portrait)
stays on the keeper. Both views slow from quarter speed to one eighth and
return together, repeating actual source frames. The report keeps the timing,
measurements and findings off the video.

- `bat_zoom.frame` is the estimated passage frame. `window` lists the start
  of the zoom, full magnification, start of release and end in source frames.
- `visual_edge.observations` records local ball detections, wrist and equipment
  cues where available, and background displacement. A `patch_candidate` is
  a short visual match used for framing. It cannot count as a ball detection.
- `visual_edge.deflection` compares a continuous two-line path to smooth
  curvature. It needs at least four distinct approach detections including
  the passage frame, plus three after it. Camera movement, gaps, jitter and
  ambiguous fits can all lead to an inconclusive result. The signed angle and
  lateral deviation, when available, describe the 2D image only.
- `visual_edge.assessment` can be `possible_edge` when a directional change
  coincides with a nearby blade and a separate shin estimate away from the
  ball. A nearby pad or unclear equipment yields `possible_pad_contact` or
  `unattributed_deflection`. Neither `no_clear_deflection` nor `inconclusive`
  rules out an edge. These experimental cues never override `edge` or
  `decision`.

## Keeper review

| Catch estimate | Image evidence |
| --- | --- |
| LIKELY CLEAN | A visible ball approaches both wrists, moves with them above foot level and settles while the keeper remains stable. |
| LIKELY GROUNDED | The ball appears to rebound near the feet before reaching the hands. |
| POSSIBLE DROP | The ball appears to fall from the hands and rebound near the feet. |
| INCONCLUSIVE | An essential part of the sequence is missing, ambiguous or unsupported. |

These are experimental two-dimensional estimates. The keeper's glove can hide
a held ball. The striker can hide a bounce. Wrist positions cannot establish
possession, and the apparent foot line is only a proxy for ground height.
Treat diving catches, bobbles, one-handed takes and low catches with particular
care. Do not treat a lost track as a drop or a catch.

## Validation

```powershell
.\.venv-api\Scripts\python.exe -m unittest discover -s tests -p test_caught_behind.py -v
```

The synthetic tracks test the decision rules and the portrait clip tests
rendering. To measure real performance, collect independently labelled clean
takes, pre-take bounces, spills and obstructed views across different ball
types. Count incorrect estimates and inconclusive reviews separately.
