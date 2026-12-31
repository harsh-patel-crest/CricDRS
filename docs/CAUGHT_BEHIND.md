# Caught Behind

Run this review after the on-field umpire has established an edge. The runner
examines carry and keeper control only. It never requests edge confirmation,
reads audio, consults a webpage or invokes another review. A catch estimate
does not establish delivery legality or the match decision.

From the project directory with the existing Python dependencies installed, run

```powershell
.\.venv-api\Scripts\python.exe run_caught_behind.py samples/caught-behind-v1.mp4
```

Use a single continuous, constant-frame-rate mobile recording from behind the
bowler. Keep the striker, keeper, hands, feet and ground in view. Start before
the delivery and include at least two seconds after the take. Prefer 60 fps
in good light. Avoid pans, edits and digital zoom. The analysis runs in the
existing Python environment. The phone supplies the footage.

The default weights are the local `downloads/best.pt` cricket-ball detector
and `downloads/yolov8n-pose.pt` person pose model. The moving-object search
accepts light and dark balls. Performance across ball types, camera positions
and lighting has not yet been established.

## Results

Each invocation prints the path to a new `output/caught-*` directory.
Choose a different parent with `--output`, select weights with `--model-dir`
or set `--device cpu` or `--device cuda:0`. Use `--check` for JSON only.

| File | Contents |
| --- | --- |
| review.json | Frame numbers starting at zero, source FPS, evidence, catch estimate and reasons |
| caught_replay.mp4 | Silent quarter-speed synchronized overview and keeper crop |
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
